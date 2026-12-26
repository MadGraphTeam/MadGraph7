# Copyright (C) 2020-2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
# Created originally by: O. Mattelaer (Sep 2021) for the MadGraph7 CUDACPP plugin.
# Further modified by: O. Mattelaer, J. Teig, A. Valassi, Z. Wettersten (2021-2025).
# Integrated with the MadGraph7 project in Feb 2026.

import os
import sys

import glob
import bisect
import cmath
import math
import contextlib
import re
import hashlib
import json

# AV - create a plugin-specific logger
import logging
PLUGIN_NAME = __name__.rsplit('.',1)[0]
logger = logging.getLogger('madgraph.%s.model_handling'%PLUGIN_NAME)
_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0] + '/'

from madgraph import MadGraph5Error, InvalidCmd
from madgraph.iolibs import export_cpp, export_mg7
from madgraph.iolibs import file_writers as writers
from madgraph.iolibs import jamp_optimiser
from . import gpu_diagram_chunks
from madgraph.iolibs import ufo_expression_parsers

import aloha
from aloha import aloha_writers

# name suffix of the cIPD slot that holds the imaginary part of a complex
# parameter (the complex masses of the complex-mass scheme)
IMAG_SLOT = '__imag'

# FD gauge check — if set on second output
class _FdGaugeFlag:
    __slots__ = ()
    def __bool__(self):
        return aloha.unitary_gauge == 3
fd_gauge = _FdGaugeFlag()

from collections import defaultdict, namedtuple
from fractions import Fraction

from io import StringIO

def strip_banner(file_text, banner_mark):
    # skip leading lines that start with '!'
    start = 0
    file_lines = file_text.split('\n')
    for i, line in enumerate(file_lines):
        if line.startswith(banner_mark):
            start = i + 1
        else:
            break
    return '\n'.join(file_lines[start:])


def model_parameter_name(name):
    """Match the UFO importer's parameters that deliberately keep their names."""
    if name.startswith(aloha.aloha_prefix) or name.lower() in ('as', 'g', 'mu_r', 'aewm1', 'zero'):
        return name
    return aloha.aloha_prefix + name


def running_propagator_parameters(model):
    """Running UFO parameters referenced by each custom propagator.

    Use the same ordered arguments in the ALOHA routines and their callers,
    including parameters that algebraic simplification might cancel out.
    """
    # aS is an external UFO parameter, but is supplied event by event as G.
    dependent = {p.name: p for key, params in model['parameters'].items()
                 for p in params if 'aS' in key or p.name == 'aS'}
    names = sorted({p.get('propagator') for p in model['particles']
                    if isinstance(p.get('propagator'), str) and p.get('propagator')})
    key = (aloha.aloha_prefix, tuple(names),
           tuple((name, id(parameter)) for name, parameter in dependent.items()))
    cached = getattr(model, '_madmatrix_propagator_parameters', None)
    if cached and cached[0] == key:
        return cached[1]
    if not dependent or not names:
        return {}
    from aloha.create_aloha import AbstractALOHAModel
    ufo = AbstractALOHAModel.from_model(model).model
    result = {}
    for propagator_name in names:
        propagator = getattr(ufo.propagators, propagator_name)
        identifiers = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b',
                                     propagator.numerator + ' ' + propagator.denominator))
        result['P' + propagator_name] = [(ident, dependent[model_parameter_name(ident)])
                                         for ident in sorted(identifiers)
                                         if model_parameter_name(ident) in dependent]
    model._madmatrix_propagator_parameters = (key, result)
    return result


def custom_propagator_parameters(ufo_model):
    """The model parameters each custom propagator of a UFO model reads, by
    propagator name, in the order the HelAmps routine takes them as arguments
    after its mass and width (the call writer passes them from cIPD)."""
    parameter_names = {param.name for param in ufo_model.all_parameters}
    result = {}
    for propagator in getattr(ufo_model, 'all_propagators', []):
        names = set(re.findall(r'[A-Za-z_]\w*', '%s %s' % (propagator.numerator, propagator.denominator)))
        used = sorted(names & parameter_names)
        if used:
            result[propagator.name] = used
    return result


_amplitude_definition = re.compile(r'\n  (\w+_0)\(([^)]*)\)\n  \{\n(.*?)\n  \}\n', re.S)


def by_value_amplitude(name, params, body):
    """Declaration and definitions (by-value __noinline__ core, inlined wrapper
    with the original signature) that call the amplitude routine renamed
    <name>_inl, or None when an argument cannot be passed by value."""
    params = [' '.join(p.split()) for p in params.split(',')]
    if params[-1] != 'fptype_amp allvertexes[]':
        return None
    core_params, core_args, core_locals, inl_args = [], [], [], []
    for param in params[:-1]:
        if m := re.fullmatch(r'const ALOHAOBJ ?& ?(\w+)', param):
            wf = m.group(1)
            core_params.append('ALOHAVAL_W %sw' % wf)
            core_args.append('alohaval_w<W_ACCESS>( %s )' % wf)
            pvec, flv = 'nullptr', '-1'
            if '%s.pvec' % wf in body:
                core_params.append('const ALOHAVAL_P %sp' % wf)
                core_args.append('alohaval_p( %s )' % wf)
                core_locals.append('fptype_momenta_sv %(wf)spv[ALOHAOBJ::np4] = { %(wf)sp.p[0], %(wf)sp.p[1], %(wf)sp.p[2], %(wf)sp.p[3] };' % {'wf': wf})
                pvec = '%spv' % wf
            if '%s.flv_index' % wf in body:
                core_params.append('const int %sf' % wf)
                core_args.append('%s.flv_index' % wf)
                flv = '%sf' % wf
            core_locals.append('const ALOHAOBJ %s( %s, %sw.w, %s );' % (wf, pvec, wf, flv))
            inl_args.append(wf)
        elif m := re.fullmatch(r'const fptype (allCOUP\d*)\[\]', param):
            coup = m.group(1)
            core_params.append('const cxtype_sv %sv' % coup)
            core_args.append('C_ACCESS::kernelAccessConst( %s )' % coup)
            core_locals.append('const fptype %(c)s[2] = { cxreal( %(c)sv ), cximag( %(c)sv ) };' % {'c': coup})
            inl_args.append(coup)
        elif m := re.fullmatch(r'const (?:fptype|fptype_sv|cxtype_sv) (\w+)', param):
            core_params.append(param)
            core_args.append(m.group(1))
            inl_args.append(m.group(1))
        else:
            return None
    signature = '\n  template<class W_ACCESS, class A_ACCESS, class C_ACCESS>\n  __device__%s void\n  %s( %s )' % ('%s', name, ', '.join(params))
    declaration = signature % ' INLINE' + ' ALWAYS_INLINE;\n'
    definitions = '''
#ifdef MADMATRIX_AMPS_OUT_OF_LINE
  template<class W_ACCESS, class A_ACCESS>
  __device__ __noinline__ cxtype_amp_sv
  %(name)s_byval( %(core_params)s )
  {
    %(core_locals)s
    cxtype_amp_sv amp;
    %(name)s_inl<W_ACCESS, A_ACCESS, ALOHAVAL_COUPLING>( %(inl_args)s, reinterpret_cast<fptype_amp*>( &amp ) );
    return amp;
  }
#endif
%(signature)s
  {
#ifdef MADMATRIX_AMPS_OUT_OF_LINE
    *A_ACCESS::kernelAccess( allvertexes ) = %(name)s_byval<W_ACCESS, A_ACCESS>( %(core_args)s );
#else
    %(name)s_inl<W_ACCESS, A_ACCESS, C_ACCESS>( %(inl_args)s, allvertexes );
#endif
  }
''' % {'name': name, 'signature': signature % '',
       'core_params': ', '.join(core_params), 'core_args': ', '.join(core_args),
       'core_locals': '\n    '.join(core_locals), 'inl_args': ', '.join(inl_args)}
    return declaration, definitions


def out_of_line_amplitudes(h_text, cc_text):
    """Rename each amplitude routine X_0 to X_0_inl and add an X_0 that calls it
    out of line by value under MADMATRIX_AMPS_OUT_OF_LINE (see ALOHAVAL_W and
    madmatrix.mk), inline otherwise, so call sites are unchanged."""
    added_h, added_cc = [], []
    for match in list(_amplitude_definition.finditer(cc_text)):
        name = match.group(1)
        routine = by_value_amplitude(name, match.group(2), match.group(3))
        if routine is None:
            continue
        h_text, n_h = re.subn(r'\n  %s\(' % name, '\n  %s_inl(' % name, h_text)
        cc_text, n_cc = re.subn(r'\n  %s\(' % name, '\n  %s_inl(' % name, cc_text)
        assert n_h == 1 and n_cc == 1, (name, n_h, n_cc)
        added_h.append(routine[0])
        added_cc.append(routine[1])
    # Before the trailing separator: write_aloha_routines drops the header's last lines.
    separator = h_text.rfind('\n\n  //---')
    if separator < 0:
        separator = len(h_text)
    return h_text[:separator] + ''.join(added_h) + h_text[separator:], cc_text + ''.join(added_cc)


# A block of the parameters that running.py evolves with the strong coupling
# (running_blocks)
RunningBlock = namedtuple('RunningBlock', ['parameters', 'scale_block', 'm1', 'm2'])


def used_coupling_names(matrix_element):
    """The names, without sign, of the couplings a matrix element uses, those
    its flavored couplings stand for included."""
    names = set()
    for entry in matrix_element.get_used_couplings():
        for coup in (entry if isinstance(entry, list) else [entry]):
            if isinstance(coup, str):
                names.add(coup.lstrip('-'))
            else:
                names.add(coup.get('name'))
                names.update(str(c).lstrip('-') for c in coup.get('flavors').values())
    return names


#: The prefix of the event-by-event copy of a member of a flavored coupling
#: that does not depend on the event scale, while another member does
#: (flavor_member_slot)
FLAVOR_MEMBER_COPY = 'DC_'


def flavor_coupling_runs(model, flv_coupling):
    """Whether a flavored coupling is evaluated event by event: when any of
    its members depends on the event scale (model.is_running_coupling). A
    merged lepton can couple through a running parameter for one flavor
    only (cZe of the electron, not of the muon)."""
    return any(model.is_running_coupling(str(c))
               for c in flv_coupling.get_all_couplings())


def flavor_member_copies(model, flv_coupling):
    """The members of a flavored coupling evaluated event by event that do
    not depend on the event scale themselves: the dependent couplings hold
    a copy of each (FLAVOR_MEMBER_COPY), which the flavor table of the
    coupling points to (flavor_member_slot)."""
    if not flavor_coupling_runs(model, flv_coupling):
        return []
    return [str(c).lstrip('-') for c in flv_coupling.get_all_couplings()
            if not model.is_running_coupling(str(c))]


def flavor_member_slot(model, coupling):
    """The name, among the dependent couplings, of the member coupling of a
    flavored coupling evaluated event by event: its own, or that of its
    copy (flavor_member_copies)."""
    if model.is_running_coupling(coupling):
        return coupling
    return FLAVOR_MEMBER_COPY + coupling


def running_blocks(model, couplings):
    """The blocks of the parameters that running.py evolves with the strong
    coupling on which one of these couplings (names) depends, each in full,
    with every parameter that mixes with them. The parameters C of a block
    evolve from the scale Q of their param_card block, where the strong
    coupling is g0, to the extra scale mu', where it is g, as
        C(mu') = exp( M1 r1 + M2 r2 ) C(Q),
        r1 = ( 1/g - 1/g0 ) / beta0,  r2 = log( g0/g ) / beta0,
    with beta0 = 11 - 2/3 nf, as in the Fortran output (write_one_running_block
    of export_v4). A RunningBlock holds the model parameters of a block, the
    param_card block (lower case) whose scale mdl__<block>__scale is Q, and M1
    and M2 as lists of rows: floats, or Python expressions of the parameters of
    the model for the entries that depend on them. Raises InvalidCmd for a
    block that MadMatrix does not evaluate."""
    used = model.get_rge_parameters_used(couplings)
    if not used:
        return []
    external = dict(((p.lhablock.lower(), tuple(p.lhacode)), p.name)
                    for p in model['parameters'][('external',)])
    terms = [(element.value, objects) for element in model['running_elements']
             for objects in element.run_objects]
    ufo = dict((p.name, p) for _, objects in terms for p in objects)
    blocks = []
    for names in model.get_running(used):
        # get_running keeps G, the coupling of the M1 terms, among the parameters
        names = [name for name in names if name != 'G']
        entries = [(str(getattr(ufo[name], 'lhablock', None)).lower(),
                    tuple(getattr(ufo[name], 'lhacode', None) or ())) for name in names]
        missing = [name for name, entry in zip(names, entries) if entry not in external]
        if missing:
            raise InvalidCmd('running.py evolves %s, which the param_card does not '
                             'set: MadMatrix does not evaluate its running.'
                             % ', '.join(missing))
        scales = set(entry[0] for entry in entries) - set(['sminputs'])
        if len(scales) != 1:
            raise InvalidCmd('running.py evolves %s together, from the scales of the '
                             'param_card blocks %s: MadMatrix evolves a block from '
                             'the scale of a single block.'
                             % (', '.join(names), ', '.join(sorted(scales)) or 'SMINPUTS'))
        index = dict((name, i) for i, name in enumerate(names))
        m1 = [[0.] * len(names) for _ in names]
        m2 = [[0.] * len(names) for _ in names]
        for value, objects in terms:
            sparams = [p.name for p in objects]
            if not any(name in index for name in sparams):
                continue
            # [row, column, G], [row, column, G, G] or [row, column, aS]
            rest = [name for name in sparams if name not in ('aS', 'G')]
            power = 2 * sparams.count('aS') + sparams.count('G')
            if len(rest) != 2 or power not in (1, 2):
                raise InvalidCmd('running.py evolves %s with a term of the form %s, '
                                 'which MadMatrix does not evaluate: it evaluates a '
                                 'parameter times G, G**2 or aS.' % (', '.join(names), sparams))
            # dX/dlog(mu) = value * (the other run_objects) * Y (UFO 2.0,
            # arXiv:2304.09883, eq. 13). The log(mu) derivatives of r1 and r2
            # are g/(16 pi**2) and g**2/(16 pi**2) = aS/(4 pi) at one loop.
            if power == 1:
                matrix, prefactor = m1, 16 * math.pi ** 2
            elif 'aS' in sparams:
                matrix, prefactor = m2, 4 * math.pi
            else:
                matrix, prefactor = m2, 16 * math.pi ** 2
            row, column = index[rest[0]], index[rest[1]]
            if matrix[row][column] != 0.:
                # as the Fortran writer (UFO_model_to_mg4.write_one_running_block)
                raise InvalidCmd('running.py has two terms evolving %s with %s and the '
                                 'same power of the strong coupling: MadMatrix evaluates '
                                 'one.' % (rest[0], rest[1]))
            try:
                matrix[row][column] = eval(value, {'cmath': cmath, 'math': math}) * prefactor
            except NameError:
                # a function of the parameters of the model
                matrix[row][column] = '%r * (%s)' % (prefactor, value)
        blocks.append(RunningBlock([external[entry] for entry in entries],
                                   scales.pop(), m1, m2))
    return blocks


def running_term_parameters(model, couplings):
    """The names of the model parameters that the terms of the running_blocks
    of these couplings depend on: RunningBlocks.h reads them from Parameters
    (running_matrix_entry). Empty for a block that MadMatrix does not evaluate:
    a library that evolves the parameters refuses it (process_running_blocks),
    the others do without its terms."""
    try:
        blocks = running_blocks(model, couplings)
    except InvalidCmd:
        return []
    return [model_parameter_name(name)
            for block in blocks for row in block.m1 + block.m2
            for entry in row if isinstance(entry, str)
            for name in re.findall(r'(?<![\w.])[A-Za-z_]\w*', entry)]


def event_scales(model):
    """The scales besides alpha_s that the Fortran output sets for each
    event, as the dependence keys of the couplings and parameters name them
    (as the UFO model does): MU_R and, in a model with running elements, the
    extra scale mu' of running.py (the parameter of block LOOP, code 2). The
    MadMatrix libraries keep them at their param-card values."""
    scales = set(['MU_R'])
    if model['running_elements']:
        prefix = aloha.aloha_prefix
        scales.update(p.name[len(prefix):] if p.name.startswith(prefix) else p.name
                      for p in model['parameters'][('external',)]
                      if p.lhablock.lower() == 'loop' and tuple(p.lhacode) == (2,))
    return scales


def process_running_blocks(matrix_element):
    """running_blocks of the couplings of a matrix element (RunningBlocks.h).
    Raises InvalidCmd for a matrix element that depends on the parameters that
    running.py evolves in a way MadMatrix does not follow event by event: through
    masses or widths, or along with couplings, masses or widths that depend on
    the event_scales. A matrix element that does not depend on them is not
    checked."""
    process = matrix_element.get('processes')[0]
    model = process.get('model')
    couplings = used_coupling_names(matrix_element)
    blocks = running_blocks(model, couplings)

    def depending_on(names, objects):
        # the dependence keys name the parameters as the UFO model does
        return set(obj.name for key, objs in objects.items()
                   if names.intersection(key) for obj in objs)

    scales = event_scales(model)
    evolved = set(model.get_scale_dependent_parameters()) - set(['aS'])
    masses = set(name for wf in matrix_element.get_all_wavefunctions()
                 for name in (wf.get('mass'), wf.get('width')))
    if not blocks and not masses & depending_on(evolved, model['parameters']):
        return []
    reasons = (couplings & depending_on(scales, model['couplings'])) | \
        (masses & depending_on(scales | evolved, model['parameters']))
    if reasons:
        raise InvalidCmd('%s depends on the parameters that running.py evolves, and '
                         'on the scale through %s, which the MadMatrix matrix elements '
                         'do not follow event by event.'
                         % (process.base_string(), ', '.join(sorted(reasons))))
    return blocks


def running_matrix_entry(model, entry):
    """An entry of M1 or M2 of running_blocks as a C++ expression, in which
    the parameters of the model are those of a Parameters object `parameters`
    (RunningBlocks::setMatrices)."""
    if not isinstance(entry, str):
        return repr(entry)
    dependent = dict((param.name, model.depends_on_scale(key))
                     for key, params in model['parameters'].items() for param in params)

    def member(match):
        name = model_parameter_name(match.group(0))
        if name not in dependent:
            return match.group(0)
        if dependent[name]:
            raise InvalidCmd('running.py evolves parameters with the term %s, which '
                             'depends on the event scale through %s: MadMatrix does '
                             'not evaluate it.' % (entry, match.group(0)))
        return 'parameters.' + name
    return re.sub(r'(?<![\w.])[A-Za-z_]\w*', member,
                  ufo_expression_parsers.UFOExpressionParserCPP().parse(entry))


# AV - define a custom ALOHAWriter
# (NB: enable this via MadMatrixUFOModelConverter.aloha_writer)
def double_double(value):
    """(hi, lo): hi the double nearest to value (a Fraction), lo the double
    nearest to the remainder, so that hi + lo holds value to about 1e-32. The
    C++ writers write a constant that a double does not hold as
    fpconstant( hi, lo ) (MadMatrixFptypes.h)."""
    hi = float(value)
    return hi, float(value - Fraction(hi))


class MadMatrixALOHAWriter(aloha_writers.ALOHAWriterForGPU):
    # Class structure information
    #  - object
    #  - WriteALOHA(object) [in aloha/aloha_writers.py]
    #  - ALOHAWriterForCPP(WriteALOHA) [in aloha/aloha_writers.py]
    #  - ALOHAWriterForGPU(ALOHAWriterForCPP) [in aloha/aloha_writers.py]
    #  - MadMatrixALOHAWriter(ALOHAWriterForGPU)
    #      This class

    # AV - keep defaults from aloha_writers.ALOHAWriterForGPU
    ###extension = '.cu'
    ###prefix ='__device__'
    type2def = aloha_writers.ALOHAWriterForGPU.type2def

    # AV - modify C++ code from aloha_writers.ALOHAWriterForGPU
    ###ci_definition = 'cxtype cI = cxtype(0., 1.);\n'
    ci_definition = 'const cxtype_amp_sv cI = cxmake( fptype_amp( 0 ), fptype_amp( 1 ) );\n'
    ###realoperator = '.real()'
    ###imagoperator = '.imag()'
    realoperator = 'cxreal' # NB now a function
    imagoperator = 'cximag' # NB now a function

    # AV - improve formatting
    ###type2def['int'] = 'int '
    type2def['int'] = 'int'
    type2def['int_v'] = 'int'
    ###type2def['double'] = 'fptype '
    type2def['double'] = 'fptype'
    ###type2def['complex'] = 'cxtype '
    type2def['complex'] = 'cxtype'

    # AV - add vector types
    type2def['double_v'] = 'fptype_sv'
    type2def['complex_v'] = 'cxtype_sv'
    type2def['vertex_sv'] = 'fptype_amp_sv'
    type2def['vertex_v'] = 'fptype_amp_sv'

    type2def['aloha_ref'] = '&'

    # AV - modify C++ code from aloha_writers.ALOHAWriterForGPU
    # AV new option: declare C++ variable type only when they are defined?
    ###nodeclare = False # old behaviour (separate declaration with no initialization)
    nodeclare = True # new behaviour (delayed declaration with initialisation)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # a combined routine written as a wrapper needs a scratch wavefunction
        # as an extra argument (see write_combined_cc)
        self.combined_needs_tmp = True
        self.outname = 'w%s%s' % (self.particles[self.outgoing-1], self.outgoing)
        self.momentum_size = 0 # for ALOHAOBJ implementation the momentum is separated from the wavefunctions

    propagator_parameters = {}

    @staticmethod
    def is_denom_mass(format, name):
        """Real mass/width argument: d<name> at denominator precision, <name> in the body."""
        # FP32 M in P^2 - M^2 shifts a zero-width pole (v: vbs_wwjj_fd 1.5e-2).
        return format == 'double' and re.fullmatch(r'[MW]\d+', name) is not None

    def write(self, **opt):
        return out_of_line_amplitudes(*super().write(**opt))

    def write_combined(self, lor_names, mode='', offshell=None, **opt):
        return out_of_line_amplitudes(*super().write_combined(lor_names, mode=mode, offshell=offshell, **opt))

    def define_argument_list(self, couplings=None):
        args = super().define_argument_list(couplings)
        args.extend(('double', name) for name in self.model_parameter_args())
        for tag in self.tag:
            for name, parameter in self.propagator_parameters.get(tag, ()):
                args.append(('double_v' if parameter.type == 'real' else 'complex_v', name))
        self.call_arg = args
        return args

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting)
    def change_number_format(self, number):
        """Formatting the number"""
        def isinteger(x):
            try:
                return int(x) == x
            except TypeError:
                return False
        if isinteger(number):
            if number == 1: out = 'one' # AV
            elif number == -1: out = '-one' # AV
            elif number == 2: out = 'two' # AV
            elif number == -2: out = '-two' # AV
            else: out = '%s.' % (str(int(number))) # This prints -1 as '-1.'
        elif isinstance(number, complex):
            if number.imag:
                if number.real:
                    out = '( %s + %s * cI )' % (self.change_number_format(number.real), \
                                    self.change_number_format(number.imag))
                else:
                    if number.imag == 1:
                        out = 'cI'
                    elif number.imag == -1:
                        out = '-cI'
                    else:
                        out = '( %s * cI )' % self.change_number_format(number.imag)
            else:
                out = '%s' % (self.change_number_format(number.real))
        else:
            tmp = Fraction(str(number))
            tmp = tmp.limit_denominator(100)
            # not a rational of small denominator: every digit of the double,
            # as the Fortran writer (no more is known of it)
            if not abs(tmp - number) / abs(tmp + number) < 1e-8: out = repr(float(number))
            elif tmp.numerator == 1 and tmp.denominator == 2 : out = 'half' # AV
            elif tmp.numerator == -1 and tmp.denominator == 2 : out = '-half' # AV
            elif tmp.numerator == 1 and tmp.denominator == 4 : out = 'quarter' # AV
            elif tmp.numerator == -1 and tmp.denominator == 4 : out = '-quarter' # AV
            elif double_double(tmp)[1] == 0: out = '%s./%s.' % (tmp.numerator, tmp.denominator)
            # a quotient of literals is folded in double: 93./17. would hold
            # 93/17 to 1e-17 only under FPTYPE=dd
            else: out = 'fpconstant( %r, %r )' % double_double(tmp)
        return out

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting)
    # [NB: this exists in ALOHAWriterForGPU but essentially falls back to ALOHAWriterForCPP]
    # [NB: no, actually this exists twice(!) in ForGPU and the 2nd version is not trivial! but I keep the ForCPP version]
    # This affects HelAmps_sm.h and HelAmps_sm.cc
    def get_header_txt(self, name=None, couplings=None,mode='', combined=False):
        """Define the Header of the fortran file. This include
            - function tag
            - definition of variable
        """
        if name is None:
            name = self.name
        if not self.combined_needs_tmp:
            # assembled combined routine: it needs no scratch wavefunction
            combined = False
        elif fd_gauge and name.count("_") > 1:  # FIXME ugly hack to get right header
            combined = True
        if mode=='':
            mode = self.mode
        out = StringIO()
        # define the type of function and argument
        if not 'no_include' in mode:
            out.write('#include \"%s.h\"\n\n' % self.name)
        args = []
        comment_inputs = [] # AV
        for format, argname in self.define_argument_list(couplings):
            if format.startswith('list'):
                type = self.type2def[format[5:]] # double or complex (instead of list_double or list_complex)
                comment_inputs.append('%s[6]'%argname) # AV (wavefuncsize=6 is hardcoded also in export_cpp...)
                ###if not argname.startswith('COUP'): type = self.type2def[format[5:]+'_v'] # AV vectorize (double_v or complex_v)
                if not argname.startswith('COUP'):
                    type = self.type2def['double'] # AV from cxtype_sv to fptype
                    argname = 'all'+argname
                list_arg = '[]'
            else:
                type = self.type2def[format] + ' ' + self.type2def['aloha_ref']
                list_arg = ''
                if self.is_denom_mass(format, argname):
                    type = 'fptype_denom ' + self.type2def['aloha_ref']
                    argname = 'd' + argname
            if argname.startswith('COUP'):
                type = self.type2def['double'] # AV from cxtype_sv to fptype array (running alphas #373)
                if 'M' in self.tag:
                    type = 'FLV_COUPLING_VIEW'
                    argname = argname.replace('COUP','MCOUP')
                    list_arg = ""
                    point = self.type2def['aloha_ref']
                else:
                    argname = 'all'+argname # AV from cxtype_sv to fptype array (running alphas #373)
                    list_arg = '[]' # AV from cxtype_sv to fptype array (running alphas #373)
                    point = self.type2def['pointer_coup']
                args.append('%s %s%s%s'% (type, point, argname, list_arg))
                coeff_n = re.search(r"\d*$", argname).group()
                args.append('fptype Ccoeff%s'% coeff_n) # OM for 'unary minus' #628
            else:
                args.append('%s %s%s'% (type, argname, list_arg))

        indent = ' ' * len( '  %s( ' % name )
        if not self.offshell:
            ###output = '%(doublec)s%(pointer_vertex)s allvertexes' % {
            ###    'doublec': self.type2def['double'],
            ###    'pointer_vertex': self.type2def['pointer_vertex']}
            output = 'fptype_amp allvertexes[]'
            if combined:
                output = output + ', ' + '\n%(indent)sfptype_amp alltmp[]' % {'indent': indent}
            comment_output = 'amplitude \'vertex\''
            template = 'template<class W_ACCESS, class A_ACCESS, class C_ACCESS>'
        else:
            alohatype = 'aloha%s' % self.particles[self.outgoing -1]
            output = '%(doublec)s %(aloha_ref)s %(spin)s%(id)d' % {
                     'doublec': self.type2def[alohatype],
                     'spin': self.particles[self.outgoing -1],
                     'aloha_ref': self.type2def['aloha_ref'], 
                     'id': self.outgoing}
            if combined:
                    output = output + ', ' + '\n{indent}{doublec} {aloha_ref} {spin}tmp'.format(
                        doublec=self.type2def[alohatype],
                        aloha_ref= self.type2def['aloha_ref'],
                        spin=self.particles[self.outgoing -1],
                        indent=indent,
                    )
            ###self.declaration.add(('list_complex', output)) # AV BUG FIX - THIS IS NOT NEEDED AND IS WRONG (adds name 'cxtype_sv V3[]')
            comment_output = 'wavefunction \'%s%d[6]\'' % ( self.particles[self.outgoing -1], self.outgoing ) # AV (wavefuncsize=6)
            template = 'template<class W_ACCESS, class C_ACCESS>'
        comment = '// Compute the output %s from the input wavefunctions %s' % ( comment_output, ', '.join(comment_inputs) ) # AV
        out.write('  %(comment)s\n  %(template)s\n  %(prefix)s void\n  %(name)s( const %(args)s,\n%(indent)s%(output)s )%(suffix)s' %
                  {'comment': comment, # AV - add comment
                   'template': template, # AV - add template
                   'prefix': self.prefix + ( ' INLINE' if 'is_h' in mode else '' ), # AV - add INLINE
                   'suffix': ( ' ALWAYS_INLINE' if 'is_h' in mode else '' ), # AV - add ALWAYS_INLINE
                   'indent':indent, 'output':output, 'name': name,
                   'args': (',\n' + indent + 'const ').join(args)}) # AV - add const, add indent
        if 'is_h' in mode:
            out.write(';\n')
            out.write('\n  //--------------------------------------------------------------------------\n') # AV add footer
        else:
            ###out.write('\n{\n')
            out.write('\n  {\n') # AV
        return out.getvalue()

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting)
    # This affects HelAmps_sm.cc
    def get_foot_txt(self, combined=False):
        """Prototype for language specific footer"""
        text = ''
        # the lane mask of a page of several flavours (get_coupling_def): set
        # by this routine's own coupling definition only, so the wrapper form,
        # whose sub-routines apply their own, never applies one
        mask = self.__dict__.pop('flv_mask_apply', None)
        if mask:
            text += '    if( flv_mix ) { %s }\n' % mask
        text += ' '
        text +='   mgDebug( 1, __FUNCTION__ );\n'
        text +='    return;\n'
        text += '  }\n\n  //--------------------------------------------------------------------------' # AV
        return text

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting)
    # This affects HelAmps_sm.cc
    def get_declaration_txt(self, add_i=True, combined=False):
        """ Prototype for how to write the declaration of variable
            Include the symmetry line (entry FFV_2)
        """
        out = StringIO()
        out.write('    mgDebug( 0, __FUNCTION__ );\n') # AV
        ###argument_var = [name for type,name in self.call_arg] # UNUSED
        for type, name in self.call_arg:
            ###out.write('    %s %s;\n' % ( type, name ) ) # FOR DEBUGGING
            if type.startswith('aloha'):
                out.write('    const cxtype_amp_sv* w%s = W_ACCESS::kernelAccessConst( %s.w );\n' % ( name, name ) )
            if name.startswith('COUP'): # AV from cxtype_sv to fptype array (running alphas #373)
                if 'M' in self.tag:
                    out.write('    cxtype_sv %s;\n' % name )
                else:
                    out.write('    const cxtype_sv %s = C_ACCESS::kernelAccessConst( all%s );\n' % ( name, name ) )
            if self.is_denom_mass(type, name):
                out.write('    [[maybe_unused]] const fptype %s = static_cast<fptype>( d%s );\n' % ( name, name ) )
        if not self.offshell:
            vname = 'vertex'
            access = 'A_ACCESS'
            allvname = 'allvertexes'
        else:
            vname = '%(spin)s%(id)d' % { 'spin': self.particles[self.outgoing -1], 'id': self.outgoing }
            access = 'W_ACCESS'
            allvname = vname+".w"
            vname = "w" + vname
        if not self.offshell:
            out.write('    cxtype_amp_sv* %s = %s::kernelAccess( %s );\n' % ( vname, access, allvname ) )
        else:
            out.write('    cxtype_amp_sv* %s = %s::kernelAccess( %s );\n' % ( vname, access, allvname ) )
        if combined:
            if not self.offshell:
                vname = 'tmp'
                allvname = 'alltmp'
                access = 'A_ACCESS'
            else:
                vname = '%(spin)stmp' % { 'spin': self.particles[self.outgoing -1]}
                access = 'W_ACCESS'
                allvname = vname+".w"
                vname = "w" + vname
            if not self.offshell:
                out.write('    cxtype_amp_sv* %s = %s::kernelAccess( %s );\n' % ( vname, access, allvname ) )
            else:
                out.write('    cxtype_amp_sv* %s = %s::kernelAccess( %s );\n' % ( vname, access, allvname ) )
        if fd_gauge:
            out.write('    cxtype_amp_sv CZERO = cxzero_sv<cxtype_amp_sv>(); \n')
        # define the complex number CI = 0+1j
        if add_i:
            ###out.write(self.ci_definition)
            out.write('    ' + self.ci_definition) # AV
        codedict = {} # AV allow delayed declaration with initialisation
        for type, name in self.declaration.tolist():
            ###print(name) # FOR DEBUGGING
            ###out.write('    %s %s;\n' % ( type, name ) ) # FOR DEBUGGING
            if type == 'fct':
                continue # OM an external function name (e.g. 'pow'): nothing to declare in C++
            if type == 'parameter':
                out.write(self.get_model_parameter_txt(name)) # OM a model parameter used in the body (custom propagators)
                continue
            if type.startswith('list'):
                type = type[5:]
                if name.startswith('P'):
                    size = 4
                elif not 'tmp' in name:
                    continue # should be defined in the header
                elif name[0] in ['F','V']:
                    if aloha.loop_mode:
                        size = 8
                    elif fd_gauge and name[0]=='V':
                        size = 7
                    else:
                        size = 6
                elif name[0] == 'S':
                    if aloha.loop_mode:
                        size = 5
                    elif fd_gauge:
                        size = 7
                    else:
                        size = 3
                elif name[0] in ['R','T']:
                    if aloha.loop_mode:
                        size = 20
                    else:
                        size = 18
                fullname = '%s[%s]'%(name, size) # AV
            elif (type, name) not in self.call_arg:
                fullname = name # AV
            else:
                continue # AV no need to declare the variable
            if fullname.startswith('OM') :
                # 1/M^2, complex in the complex-mass scheme
                codedict[fullname] = '%s %s' % ('cxtype_amp' if aloha.complex_mass else 'fptype_amp',
                                                fullname) # multiple of scalars 
            else:
                codedict[fullname] = '%s %s' % (self.type2def[type+'_v'], fullname) # AV vectorize, add to codedict
            ###print(fullname, codedict[fullname]) # FOR DEBUGGING
            if self.nodeclare:
                self.declaration.codedict = codedict # AV new behaviour (delayed declaration with initialisation)
            else:
                out.write('    %s;\n' % codedict[fullname] ) # AV old behaviour (separate declaration with no initialization)
        ###out.write('    // END DECLARATION\n') # FOR DEBUGGING
        return out.getvalue()

    # Running custom-propagator parameters arrive as explicit per-event arguments.
    dependent_params = ()
    model_parameter_types = {}

    # custom_propagator_parameters() of the model, filled by write_aloha_routines
    propagator_params = {}

    # OM - the body of a routine may refer to a model parameter: this happens for
    # the custom propagators of a UFO model, whose numerator/denominator are
    # written in terms of model parameters (e.g. the width corrections dWT, dWZ,
    # dWW and dWH of SMEFTsim). The routine takes them as arguments after its mass
    # and width: alphaS-independent ones from cIPD, running ones per event from the
    # HP_ couplings buffer (see define_argument_list), so every backend reads them
    # at runtime.
    def model_parameter_args(self):
        """The alphaS-independent model parameters this routine takes as arguments (UFO names)"""
        for tag in self.tag:
            if not tag.startswith('P') or tag[1:] not in self.propagator_params:
                continue
            running = {name for name, _ in self.propagator_parameters.get(tag, ())}
            names = [name for name in self.propagator_params[tag[1:]] if name not in running]
            complex_names = [model_parameter_name(name) for name in names
                             if self.model_parameter_types.get(model_parameter_name(name)) == 'complex']
            if complex_names:
                raise MadGraph5Error('The custom propagator used by routine %s reads the complex '
                                     'alphaS-independent model parameters %s: only real ones can be '
                                     'passed to a HelAmps routine' % (self.name, ', '.join(complex_names)))
            return names
        return []

    def get_model_parameter_txt(self, name):
        """Define a model parameter which the routine body uses"""
        if name == 'PI':
            return '    constexpr fptype_amp PI = M_PI;\n'
        if any(argname == name for _, argname in self.call_arg):
            return ''
        raise MadGraph5Error('Routine %s reads the model parameter %s, which is not among its arguments'
                             % (self.name, model_parameter_name(name)))

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting)
    # This affects 'V1[0] = ' in HelAmps_sm.cc
    def get_momenta_txt(self):
        """Define the Header of the C++ file. This include
            - momentum conservation
            - definition of the impulsion"""
        out = StringIO()
        # Define all the required momenta
        p = [] # a list for keeping track how to write the momentum
        signs = self.get_momentum_conservation_sign()
        for i, type in enumerate(self.particles):
            if self.declaration.is_used( 'OM%s' % (i+1) ):
                declname = 'OM%s' % (i+1)
                if self.nodeclare: declname = 'const ' + self.declaration.codedict[declname]
                if aloha.complex_mass:
                    # M is a cxtype, which has no comparison with a double
                    out.write('    {1} = ( M{0}.real() != 0. || M{0}.imag() != 0. ? '
                              'static_cast<cxtype_amp>( cxtype( 1. ) / ( M{0} * M{0} ) ) : cxtype_amp( 0. ) );\n'.format(
                                  i+1, declname))
                else:
                    out.write('    {3} = ( M{0} != {1} ? {2} / ( M{0} * M{0} ) : {1} );\n'.format( # AV use ternary in OM3
                        i+1, '0.', '1.', declname)) # AV force scalar "1." instead of vector "one", add declaration
            if i+1 == self.outgoing:
                out_type = type
                out_size = self.type_to_size[type]
                continue
            elif self.offshell:
                if len(p) == 0 :
                    p.append('{0}{1}{2}.pvec[%(i)s]'.format(signs[i],type,i+1,type)) # AV for clang-format (ugly!)
                else:
                    p.append(' ')
                    p.append('{0} {1}{2}.pvec[%(i)s]'.format(signs[i],type,i+1,type))
            if self.declaration.is_used('P%s' % (i+1)):
                self.get_one_momenta_def(i+1, out)
        # Define the resulting momenta
        if self.offshell:
            energy_pos = out_size -2
            type = self.particles[self.outgoing-1]
            if aloha.loop_mode:
                size_p = 4
            else:
                size_p = 4
            for i in range(size_p):
                dict_energy = {'i':i}
                out.write( '    %s%s.pvec[%s] = %s;\n' % ( type, self.outgoing, i, ''.join(p) % dict_energy ) )
            if self.declaration.is_used( 'P%s' % self.outgoing ):
                self.get_one_momenta_def( self.outgoing, out )
            if self.declaration.is_used( 'PSN%s' % self.outgoing ):
                out.write( self.get_ps_gauge_txt( self.outgoing ) )
        if self.offshell and fd_gauge:
            type = self.particles[self.outgoing-1]
            if type in ['S','V']:
                for i in range(1,6):
                    cppindex = i -1
                    out.write("    w%(type)s%(out)s[%(ind)s] = CZERO ;\n" % {'type': type, 'out':self.outgoing, 'ind':cppindex})
            if self.has_fd_propagator():
                out.write(self.get_fd_gauge_txt())
        # Returning result
        ###print('."' + out.getvalue() + '"') # AV - FOR DEBUGGING
        return out.getvalue()

    # OM - parton-shower gauge (`set gauge axial`): the reference vector of the
    # massless vector propagator (1PS) is built from the momentum.
    def get_ps_gauge_txt(self, i):
        """Parton-shower gauge: PSN<i> = n/(n.P<i>), n the light-like reference
        vector (sgn(P0), -vec P/|vec P|), or (sgn(P0), 0, 0, -sgn(P0)) when
        vec P = 0, so that n.P = |P0| + |vec P| (see
        aloha_writers.ALOHAWriterForFortran.get_ps_gauge_txt). Lane by lane
        with fpternary; the divisions use a non-zero |vec P| in every lane. The
        helpers live in their own block, so that they shadow nothing."""

        return ('    fptype_amp_sv PSN{0}[4];\n'
                '    {{\n'
                '      const fptype_amp_sv psnOne = 1. + fptype_amp_sv{{ 0 }};\n'
                '      const fptype_amp_sv psnZero = fptype_amp_sv{{ 0 }};\n'
                '      const fptype_amp_sv psnQ = fpsqrt( P{0}[1] * P{0}[1] + P{0}[2] * P{0}[2] + P{0}[3] * P{0}[3] );\n'
                '      const fptype_amp_sv psnQsafe = fpternary( psnQ > 0.f, psnQ, psnOne );\n'
                '      PSN{0}[0] = fpternary( P{0}[0] >= 0.f, psnOne, -psnOne );\n'
                '      PSN{0}[1] = fpternary( psnQ > 0.f, -P{0}[1] / psnQsafe, psnZero );\n'
                '      PSN{0}[2] = fpternary( psnQ > 0.f, -P{0}[2] / psnQsafe, psnZero );\n'
                '      PSN{0}[3] = fpternary( psnQ > 0.f, -P{0}[3] / psnQsafe, -PSN{0}[0] );\n'
                '      const fptype_amp_sv psnNQ = PSN{0}[0] * P{0}[0] + psnQ;\n'
                '      PSN{0}[0] = PSN{0}[0] / psnNQ;\n'
                '      PSN{0}[1] = PSN{0}[1] / psnNQ;\n'
                '      PSN{0}[2] = PSN{0}[2] / psnNQ;\n'
                '      PSN{0}[3] = PSN{0}[3] / psnNQ;\n'
                '    }}\n').format(i)

    # OM - FD gauge: the propagator factor is written in the routine (it used to
    # be a call to multiply_propagator_factor), split in a part that only
    # depends on the momentum and one that is linear in the wavefunction.
    def get_fd_gauge_txt(self):
        """FD gauge: the 5-momentum q (its 5th component carries the mass) and
        the gauge direction n. Written with the momenta: it does not depend on
        the wavefunction the routine builds."""

        out = StringIO()
        wf = '%s%s' % (self.particles[self.outgoing-1], self.outgoing)
        # the 5th component is -i * m: built from broadcast reals, since a
        # scalar complex has no conversion to the vector type (cxtype_sv).
        # In the complex-mass scheme m is complex: -i * m = ( Im m, -Re m ).
        if aloha.complex_mass:
            fdq4 = 'cxmake( M%(i)s.imag() + fptype_sv{ 0 }, -M%(i)s.real() + fptype_sv{ 0 } )'
        else:
            fdq4 = 'cxmake( fptype_sv{ 0 }, -M%(i)s + fptype_sv{ 0 } )'
        out.write('    cxtype_sv FDQ[5] = { %s, %s };\n' %
                  (', '.join('cxmake( fpamp_of_mom( -%s.pvec[%d] ), 0. )' % (wf, i) for i in range(4)),
                   fdq4 % {'i': self.outgoing}))
        if self.fd_polarization() is not None:
            # a polarised line at rest (|q| below 1e-10 q0, rounding): pin the
            # axis of the helicities to +z, lane by lane, as the unitary-gauge
            # polarised routines and the FD library (fd_polarized_propagator)
            # do. The 'f' literals and the 0* keep the type of FDQ's parts in
            # every precision and backend.
            for i, pinned in ((1, '1e-30f'), (2, '0.f'), (3, '1e-15f')):
                out.write('    FDQ[%(i)d] = cxmake( fpternary( FDQ[%(i)d].real() * FDQ[%(i)d].real() * 1e20f'
                          ' < FDQ[0].real() * FDQ[0].real(), FDQ[0].real() * 0 + %(v)s,'
                          ' FDQ[%(i)d].real() ), FDQ[%(i)d].imag() );\n' % {'i': i, 'v': pinned})
        out.write('    fptype_sv FDN[5];\n')
        out.write('    define_gauge_dir( FDQ, FDN );\n')
        out.write('    const fptype_sv FDNQ = %s;\n' %
                  ' - '.join('FDN[%d] * FDQ[%d].real()' % (i, i) for i in range(4)))
        return out.getvalue()

    def get_fd_propagator_txt(self):
        """FD gauge: the part of the propagator factor that is linear in the
        wavefunction, w -> w - q * js1 - n * js2, written after the components
        have been built."""

        out = StringIO()
        w = self.outname
        pol = self.fd_polarization()
        if pol is not None:
            out.write(self.get_fd_polarized_propagator_txt(pol))
            return out.getvalue()
        size = self.type_to_size[self.particles[self.outgoing-1]] - 2
        out.write('    const cxtype_sv FDJS1 = ( %s ) / FDNQ;\n' %
                  ' - '.join('FDN[%d] * %s[%d]' % (i, w, i) for i in range(4)))
        # FDQ[4] = -i*m enters as +i*m = -FDQ[4]. For a real mass that is also
        # cxconj( FDQ[4] ), the form kept outside the complex-mass scheme; for
        # a complex mass the conjugate is wrong (not analytic in m).
        out.write('    const cxtype_sv FDJS2 = ( %s %s * %s[4] ) / FDNQ;\n' %
                  (' - '.join('FDQ[%d] * %s[%d]' % (i, w, i) for i in range(4)),
                   '+ FDQ[4]' if aloha.complex_mass else '- cxconj( FDQ[4] )', w))
        for i in range(size):
            out.write('    %(w)s[%(i)d] = %(w)s[%(i)d] - FDQ[%(i)d] * FDJS1 - FDN[%(i)d] * FDJS2;\n'
                      % {'w': w, 'i': i})
        return out.getvalue()

    def get_fd_polarized_propagator_txt(self, pol):
        """FD gauge, polarised propagator: the wavefunction built with the
        ordinary FD numerator is projected on one piece of it instead of the
        full projector (aloha_writers.FD_POLARIZED_PROPAGATORS, and
        fd_polarized_propagator in aloha_functions_fd.f for the formulas):
        eps0 (eps0*.w) for {0}, the transverse components (and their helicity
        projections) for {T}/{+}/{-}, -(q^2-M^2) n (n.w)/(n.q)^2 for {A},
        the same with q^2-M^2+iM*Gamma for {S}. The unit vector along the
        momentum is -n (n = (+-1, -q/|q|)). Only the temporaries a piece reads
        are written."""

        out = StringIO()
        w = self.outname
        m = 'M%s' % self.outgoing
        width = 'W%s' % self.outgoing
        if pol in (0, 2, 3, 6):
            out.write('    const cxtype_sv FDI = cxmake( fptype_sv{ 0 }, fptype_sv{ 0 } + 1. );\n')
        if pol in (1, 2, 3):
            out.write('    const cxtype_sv FDNV = %s;\n' % ' + '.join(
                'FDN[%d] * %s[%d]' % (i, w, i) for i in (1, 2, 3)))
            for i in (1, 2, 3):
                out.write('    const cxtype_sv FDT%d = %s[%d] - FDN[%d] * FDNV;\n'
                          % (i, w, i, i))
            if pol != 1:
                # (n x w), n being minus the unit vector along the momentum
                for i, j, k in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):
                    out.write('    const cxtype_sv FDX%d = FDN[%d] * %s[%d] - FDN[%d] * %s[%d];\n'
                              % (i, j, w, k, k, w, j))
            out.write('    %s[0] = cxzero_sv();\n' % w)
            for i in (1, 2, 3):
                if pol == 1:
                    out.write('    %s[%d] = FDT%d;\n' % (w, i, i))
                else:
                    # helicity +1: (T - i qh x w)/2 = (T + i n x w)/2
                    out.write('    %s[%d] = ( FDT%d %s FDI * FDX%d ) * ( fptype_sv{ 0 } + 0.5 );\n'
                              % (w, i, i, '+' if pol == 2 else '-', i))
            out.write('    %s[4] = cxzero_sv();\n' % w)
            return out.getvalue()
        # {0}, {A}, {S}, {0S}: all read n.w
        out.write('    const cxtype_sv FDNW = %s;\n' % ' - '.join(
            'FDN[%d] * %s[%d]' % (i, w, i) for i in range(4)))
        if pol in (4, 5, 6):
            # M^2-q^2 in denominator precision: FP32 q0^2-|q|^2 loses eps*q0^2, {A} -> 0 on shell
            out.write('    const fptype_sv FDM2Q2 = fpamp_of_mom( d%s * d%s - ( %s ) );\n' % (m, m, ' - '.join(
                'dP%d[%d] * dP%d[%d]' % (self.outgoing, i, self.outgoing, i) for i in range(4))))
        terms = []
        if pol in (0, 6):
            out.write('    const cxtype_sv FDC = FDNW * ( %s / FDNQ ) - FDI * %s[4];\n' % (m, w))
            terms.append('( FDN[%%(i)d] * ( -%s / FDNQ ) ) * FDC' % m)
        if pol == 4:
            out.write('    const fptype_sv FDA = FDM2Q2 / ( FDNQ * FDNQ );\n')
            terms.append('( FDN[%(i)d] * FDA ) * FDNW')
        if pol in (5, 6):
            out.write('    const cxtype_sv FDS = cxmake( FDM2Q2 / ( FDNQ * FDNQ ), '
                      '-%s * %s / ( FDNQ * FDNQ ) );\n' % (m, width))
            terms.append('( FDN[%(i)d] * FDNW ) * FDS')
        for i in range(4):
            out.write('    %s[%d] = %s;\n' % (w, i, ' + '.join(t % {'i': i} for t in terms)))
        if pol in (0, 6):
            out.write('    %s[4] = FDI * FDC;\n' % w)
        else:
            out.write('    %s[4] = cxzero_sv();\n' % w)
        return out.getvalue()

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting, add delayed declaration with initialisation)
    # This affects 'P1[0] = ' in HelAmps_sm.cc
    def get_one_momenta_def(self, i, strfile):
        type = self.particles[i-1]
        if aloha.loop_mode:
            ptype = 'complex_v'
        else:
            ptype = 'double_v'
        templateval ='%(sign)s%(type)s%(i)d.pvec[%(j)d]'
        if self.nodeclare:
            if ptype == 'double_v':
                # narrow momenta
                strfile.write('    const fptype_amp_sv P%d[4] = { ' % i )
                for j in range(4):
                    sign = self.get_P_sign(i) if self.get_P_sign(i) else '+'
                    element = 'fpamp_of_mom(%(sign)s%(type)s%(i)d.pvec[%(j)d])' % {'j':j,'type': type, 'i': i, 'sign': sign}
                    strfile.write(element + (', ' if j<3 else ''))
                strfile.write(' };\n')
                # dP array in denom precision: for the outgoing particle (its
                # propagator denominator) and for every leg a momenta-only TMP uses
                if i == self.outgoing or i in getattr(self, 'dp_needed', ()):
                    strfile.write('    const fptype_denom_sv dP%d[4] = { ' % i )
                    for j in range(4):
                        sign = self.get_P_sign(i) if self.get_P_sign(i) else '+'
                        element = '%(sign)s%(type)s%(i)d.pvec[%(j)d]' % {'j':j,'type': type, 'i': i, 'sign': sign}
                        strfile.write(element + (', ' if j<3 else ''))
                    strfile.write(' };\n')
            else:
                mom_type = self.type2def[ptype]
                strfile.write('    const %s P%d[4] = { ' % ( mom_type, i ) )
                for j in range(4):
                    sign = self.get_P_sign(i) if self.get_P_sign(i) else '+'
                    strfile.write( (templateval + ( ', ' if j<3 else '' )) % {'j':j,'type': type, 'i': i, 'sign': sign} )
                strfile.write(' };\n')
        else:
            for j in range(4):
                sign = self.get_P_sign(i) if self.get_P_sign(i) else '+'
                template ='    P%(i)d[%(j)d] = ' + templateval + ';\n'
                strfile.write(template % {'j':j,'type': type, 'i': i, 'sign': sign})

    def get_coupling_def(self):
        """Define the coupling constant, with the flavour checks of the
        fermions: the scalar checks of _scalar_coupling_def for a SIMD page
        whose lanes share one flavour (and on the GPU and the scalar backend),
        and a branch that reads each lane for a page of several flavours
        (flv_mixed, cpp_hel_amps_h.inc). That branch leaves a 0/1 lane mask
        for get_foot_txt to apply where the scalar code would have zeroed the
        output and returned, unless the output is linear in couplings that
        are already 0 on those lanes (an amplitude or current through flavour
        matrix couplings)."""
        scalar = self._scalar_coupling_def()
        if not scalar:
            return scalar
        fermion_out = self.outgoing and self.particles[self.outgoing-1] == 'F'
        if 'M' not in self.tag and fermion_out:
            # the flavour passes through (gluon, photon, Z of an unmerged line)
            return scalar
        inner = ''.join('  ' + line if line.strip() else line
                        for line in scalar.splitlines(True))
        out = StringIO()
        if 'M' not in self.tag:
            if not self.outgoing:
                self.flv_mask_apply = '( *vertex ) = ( *vertex ) * flv_keep;'
            else:
                wf = '%s%d' % (self.particles[self.outgoing-1], self.outgoing)
                self.flv_mask_apply = ('for( int i = 0; i < %s.np4; i++ ) w%s[i] = w%s[i] * flv_keep;'
                                       % (wf, wf, wf))
            out.write('    const bool flv_mix = flv_mixed( F1, F2 );\n')
            out.write('    const fptype_amp_sv flv_keep = flv_mix ? flv_diag_keep( F1, F2 ) : fptype_amp_sv{};\n')
            out.write('    if( !flv_mix )\n    {\n')
            out.write(inner)
            out.write('    }\n')
            return out.getvalue()
        couplings = sorted(name for ftype, name in self.declaration
                           if name.startswith('COUP'))
        if not fermion_out:
            out.write('    if( flv_mixed( F1, F2 ) )\n    {\n')
            for name in couplings:
                out.write('      %s = flv_lane_coupling<C_ACCESS>( M%s, F1, F2 );\n' % (name, name))
            out.write('    }\n    else\n    {\n')
            out.write(inner)
            out.write('    }\n')
            return out.getvalue()
        incoming = [i+1 for i in range(len(self.particles)) if i+1 != self.outgoing][0]
        check = 'true' if len(couplings) > 1 and incoming in (1, 2) else 'false'
        self.flv_mask_apply = ('for( int i = 0; i < F%d.nw6; i++ ) wF%d[i] = wF%d[i] * flv_keep;'
                               % (self.outgoing, self.outgoing, self.outgoing))
        out.write('    const bool flv_mix = flv_mixed( F%d, F%d );\n' % (incoming, incoming))
        out.write('    fptype_amp_sv flv_keep{};\n')
        out.write('    if( flv_mix )\n    {\n')
        out.write('      const FLV_COUPLING_VIEW* const flv_m[] = { %s };\n'
                  % ', '.join('&M%s' % name for name in couplings))
        out.write('      cxtype_sv* const flv_c[] = { %s };\n'
                  % ', '.join('&%s' % name for name in couplings))
        out.write('      flv_keep = flv_lane_current<C_ACCESS, %d>( flv_m, flv_c, %s, F%d, %s, F%d );\n'
                  % (len(couplings), check, incoming,
                     'true' if incoming % 2 == 1 else 'false', self.outgoing))
        out.write('    }\n    else\n    {\n')
        out.write(inner)
        out.write('    }\n')
        return out.getvalue()

    def _scalar_coupling_def(self):
        """The coupling constant and the flavour checks of a page whose lanes
        share one flavour"""
        # This is the same as the parent class method, but adapted for madmatrix types

        nb_coupling = 0 
        for ftype, name in self.declaration:
            if name.startswith('COUP'):
                nb_coupling += 1

        out = StringIO()
        if 'M' not in self.tag:
            if self.particles[0] != 'F':
                return ''
            # no matrix coupling, so a single coupling, so this is diagonal in flavor space
            # but still need to check !
            elif self.outgoing == 0  or self.particles[self.outgoing-1] not in ['F']:
                if not self.outgoing:
                    fail = "*vertex = cxzero_sv();"
                else:
                    fail = 'for(int i=0; i<%s%d.np4; i++) { w%s%d[i] = cxzero_sv(); }' % (self.particles[self.outgoing-1], self.outgoing, self.particles[self.outgoing-1], self.outgoing)

                out.write('    const int & flv_index1 = F1.flv_index;\n')
                out.write('    const int & flv_index2 = F2.flv_index;\n')
                out.write('    if(flv_index1 != flv_index2 || flv_index1 == -1) {\n')
                out.write('      %s\n' % fail)
                out.write('      return;\n')
                out.write('    }\n')
            else:
                incoming = [i+1 for i in range(len(self.particles)) if i+1 != self.outgoing and self.particles[self.outgoing-1] == 'F'][0]
                outgoing = self.outgoing
                out.write('    flv_copy( F%i, F%i );\n' % (outgoing, incoming))

            return out.getvalue()

        if self.outgoing == 0  or self.particles[self.outgoing-1] not in ['F']:
            if not self.outgoing:
                fail = "*vertex = cxzero_sv();"
            else:
                fail = 'for(int i=0; i<%s%d.np4; i++) { w%s%d[i] = cxzero_sv(); }' % (self.particles[self.outgoing-1], self.outgoing, self.particles[self.outgoing-1], self.outgoing)

            out.write('    const int & flv_index1 = F1.flv_index;\n')
            out.write('    const int & flv_index2 = F2.flv_index;\n')
            out.write('    if(flv_index1 == -1 || flv_index2 == -1) {\n')
            out.write('      %s\n' % fail)
            out.write('      return;\n')
            out.write('    }\n')
            if nb_coupling == 1:
                # One orientation only, as the Fortran routine: the table is
                # filled F1 -> F2 (partner1[k1] = k2, value at k1, see
                # FLV_Coupling.get_partner_indices, also for a single merged
                # leg, whose unmerged partner is flavor index 0), and F1 / F2
                # are the arguments of the call. The other orientation,
                # partner1[flv2] == flv1, is another vertex: for the two
                # merged quarks of a W coupling it is the W of the opposite
                # charge. Accepting it (as this routine once did, for the
                # single-merged-leg tables of the running couplings, then
                # filled with the merged leg first wherever it sat) made the
                # amplitudes of a merged subprocess non-zero at flavours they
                # do not have: a W current of the wrong charge closed by a
                # VVV vertex (d d~ > w+ w- u u~ of p p > w+ w- j j QCD=0,
                # |M|^2 x55 with --mask=False, which has no flavor guard).
                out.write('    if(MCOUP.partner1[flv_index1] != flv_index2) {\n')
                out.write('      %s\n' % fail)
                out.write('      return;\n')
                out.write('    }\n')
            else:
                # Several merged couplings summed in one routine (e.g. the
                # FD-gauge vector+Goldstone FFV2_FFS3M_3 of a W+ -> l+ vl line).
                # Each coupling has its own partner table, so check the pair
                # in each one as in the single-coupling case above, in the
                # same single orientation (F1 -> F2, value at flv_index1): a
                # diagonal check (flv_index1 == flv_index2) zeroes an
                # off-diagonal vertex such as an unmerged vt (flavour 0) and a
                # merged tau (flavour 2), and a coupling whose table has no
                # entry for this pair (the Goldstone coupling of a massless
                # lepton) contributes zero while the other ones are kept.
                for i in range(1,nb_coupling+1):
                    out.write('    const int flv_sel%i = MCOUP%i.partner1[flv_index1] == flv_index2 ? flv_index1 : -1;\n' % (i,i))
                out.write('    if(%s) {\n' % ' && '.join('flv_sel%i == -1' % i for i in range(1,nb_coupling+1)))
                out.write('      %s\n' % fail)
                out.write('      return;\n')
                out.write('    }\n')
            if nb_coupling ==1:
                # the coupling is a complex number but in this case it is represented as a sequence of real numbers
                # so, when we need to shift within the array, we need to double the shift width to account for
                # both real and imaginary parts
                # the per-flavor stride is C_ACCESS::flv_stride (nx2 for independent
                # couplings = scalar broadcast; nx2*neppC for dependent ones = AOSOA
                # SIMD record), so the same routine body works for both instantiations
                out.write('    COUP = C_ACCESS::kernelAccessConst( MCOUP.value + C_ACCESS::flv_stride*flv_index1 );\n')
            else:
                for i in range(1,nb_coupling+1):
                    # the coupling is a complex number but in this case it is represented as a sequence of real numbers
                    # so, when we need to shift within the array, we need to double the shift width to account for
                    # both real and imaginary parts
                    out.write('    if(flv_sel%i == -1) { COUP%i = cxzero_sv(); }\n' % (i,i))
                    out.write('    else { COUP%i = C_ACCESS::kernelAccessConst( MCOUP%i.value + C_ACCESS::flv_stride*flv_sel%i ); }\n' % (i,i,i))
        else:
            incoming = [i+1 for i in range(len(self.particles)) if i+1 != self.outgoing and self.particles[self.outgoing-1] == 'F'][0]
            # One orientation, as _0 / _3 above and the Fortran routines: the
            # table is filled F1 -> F2 (FLV_Coupling.get_partner_indices), so
            # the partner of an F1 input is partner1[flv1], that of an F2
            # input partner2[flv2], and the value sits at slot flv_index1.
            # This holds for the P1N currents of --hel_recycling too (the
            # vertex with one external fermion left off): they once fell back
            # on the other orientation, because the tables of the running
            # couplings (ProcessTables.h) were filled with the merged leg
            # first wherever it sat (the gluino-squark-quark vertex of
            # MSSM_SLHA2, with the merged antiquark as F2); those tables are
            # oriented now, and the fallback gave the opposite-charge W
            # current of a two-leg table.
            if incoming %2 == 1:
                outgoing = self.outgoing
                out.write('    int flv_index%i = F%i.flv_index;\n' % (incoming, incoming))
                out.write('    if(flv_index%i == -1) {\n' %(incoming))
                out.write('      for(int i=0; i<F%i.nw6; i++) { wF%i[i] = cxzero_sv(); }\n' % (outgoing, outgoing))
                out.write('      F%i.flv_index = -1;\n' % outgoing)
                out.write('      return;\n')
                out.write('    }\n')
                if nb_coupling == 1:
                    out.write('    int flv_index2 = MCOUP.partner1[flv_index%i];\n' %(incoming))
                else:
                    out.write('    int flv_index2 = MCOUP1.partner1[flv_index%i];\n' %(incoming))
                    for i in range(2,nb_coupling+1):
                        out.write('    if(flv_index2 == -1){flv_index2 = MCOUP%i.partner1[flv_index%i];}' %(i, incoming)) 
                out.write('    if(flv_index2 == -1){\n')
                out.write('      for(int i=0; i<F%i.nw6; i++) { wF%i[i] = cxzero_sv(); }\n' % (outgoing, outgoing))
                out.write('      F%i.flv_index = -1;\n' % outgoing)
                out.write('      return;\n')
                out.write('    }\n')
                out.write('    F%i.flv_index = flv_index2;\n' % outgoing)
            else:
                outgoing = self.outgoing
                out.write('    int flv_index%i = F%i.flv_index;\n' % (incoming,incoming))
                out.write('    if(flv_index%i == -1){\n' %(incoming))
                out.write('      for(int i=0; i<F%i.nw6; i++) { wF%i[i] = cxzero_sv(); }\n' % (outgoing, outgoing))
                out.write('      F%i.flv_index = -1;\n' % outgoing)
                out.write('      return;\n')
                out.write('    }\n')
                if nb_coupling == 1:
                    out.write('    int flv_index1 = MCOUP.partner2[flv_index%i];\n' %(incoming))
                else:
                    out.write('    int flv_index1 = MCOUP1.partner2[flv_index%i];\n' %(incoming))
                    for i in range(2,nb_coupling+1):
                        out.write('    if(flv_index1 == -1) { flv_index1 = MCOUP%i.partner2[flv_index%i]; }' %(i, incoming))
                out.write('    if(flv_index1 == -1){\n')
                out.write('      for(int i=0; i<F%i.nw6; i++) { wF%i[i] = cxzero_sv(); }\n' % (outgoing, outgoing))
                out.write('      F%i.flv_index = -1;\n' % outgoing)
                out.write('      return;\n')
                out.write('    }\n')
                out.write('    F%i.flv_index = flv_index1;\n' % outgoing)
 
            for ftype, name in self.declaration:
                if name.startswith('COUP'):
                    # the coupling is a complex number but in this case it is represented as a sequence of real numbers
                    # so, when we need to shift within the array, we need to double the shift width to account for
                    # both real and imaginary parts
                    load = '%s = C_ACCESS::kernelAccessConst( M%s.value + C_ACCESS::flv_stride*flv_index1 );' % (name, name)
                    if nb_coupling > 1 and incoming in (1, 2):
                        # the outgoing flavour was taken from the first coupling
                        # with an entry; a coupling whose table pairs flv_index1
                        # with another partner (or none) does not connect these
                        # two flavours and contributes zero
                        out.write('    if(M%s.partner1[flv_index1] != flv_index2) { %s = cxzero_sv(); }\n' % (name, name))
                        out.write('    else { %s }\n' % load)
                    else:
                        out.write('    %s\n' % load)
        return out.getvalue()

    # OM - add the formats which aloha_writers.ALOHAWriterForCPP is missing.
    # Without this 'pow' falls back to std::pow, which has no overload for the
    # (possibly SIMD) complex types: cxpow in HelAmps expands the integer power.
    def get_fct_format(self, fct):
        """Put the function in the correct format"""
        if not hasattr(self, 'fct_format'):
            super().get_fct_format('sqrt') # a known key: builds self.fct_format with no side effect
            self.fct_format['pow'] = 'cxpow( %s, %s )'
        return super().get_fct_format(fct)

    # OM - momenta-only expressions in denominator precision (FPTYPE=v: double)
    _momentum_ref = re.compile(r'(?<![A-Za-z_0-9])P(\d+)\[(\d)\]')
    _tmp_ref = re.compile(r'(?<![A-Za-z_0-9])(TMP\d+)(?![A-Za-z_0-9])')
    _fp_constant = re.compile(r'(?<![A-Za-z_0-9])(one|two|half|quarter)(?![A-Za-z_0-9])')
    _arithmetic_only = re.compile(r'^[\s()+\-*/.0-9eE]*$')

    def momenta_in_denom_precision(self, expr):
        """If the C++ expression *expr* only involves momenta (P1[0], ...),
        numbers and the fptype constants, return it written with the momenta
        and the constants in denominator precision (dP1[0], oned, ...), and
        record the legs whose dP array it needs. Return None otherwise."""
        legs = self._momenta_only(expr)
        if not legs:
            return None
        self.dp_needed.update(legs)
        dexpr = self._momentum_ref.sub(lambda m: 'dP%s[%s]' % m.groups(), expr)
        return self._fp_constant.sub(r'\1d', dexpr)

    def polarised_momentum_tmps(self):
        """The momenta-only TMPs of a polarised propagator routine (P1A, P1L,
        ...), computed in denominator precision: its numerator takes q^2-M^2
        or |q|^2, which FP32 q0^2-|q|^2 loses to cancellation at high energy."""
        if not self.offshell or 'L' in self.tag or aloha.complex_mass or \
                not self.routine.contracted or \
                not any(t.startswith('P1') for t in self.tag):
            return set()
        return set(name for name, obj in self.routine.contracted.items()
                   if self._momenta_only(self.write_obj(obj)))

    def denominator_momentum_tmps(self):
        """The TMPs of this routine's custom propagator denominator (e.g.
        the q^2 of the axial gauge) when that denominator is made only of
        momenta-only TMPs: those, and only those, are computed in denominator
        precision. An empty set when there is no such denominator."""
        denominator = getattr(self.routine, 'denominator', None)
        if not self.offshell or 'L' in self.tag or aloha.complex_mass or \
                denominator is None or str(denominator) == '1' or \
                not self.routine.contracted:
            return set()
        denominator = str(denominator)
        tmps = set(self._tmp_ref.findall(denominator))
        rest = self._fp_constant.sub(' ', self._tmp_ref.sub(' ', denominator))
        if not tmps or not self._arithmetic_only.match(rest):
            return set()
        for tmp in tmps:
            obj = self.routine.contracted.get(tmp)
            if obj is None or not self._momenta_only(self.write_obj(obj)):
                return set()
        return tmps

    def _momenta_only(self, expr):
        """The legs whose momenta *expr* uses, if it only involves momenta,
        numbers and the fptype constants; an empty set otherwise."""
        if aloha.loop_mode:
            return set()
        legs = set(int(leg) for leg, _ in self._momentum_ref.findall(expr))
        rest = self._fp_constant.sub(' ', self._momentum_ref.sub(' ', expr))
        if not legs or not self._arithmetic_only.match(rest):
            return set()
        return legs

    def denominator_in_denom_precision(self, denominator):
        """A custom propagator denominator (e.g. the q^2 of the axial gauge)
        made only of momenta-only TMPs is evaluated in denominator precision,
        from their dTMP versions. Anything else is returned unchanged."""
        tmps = self._tmp_ref.findall(denominator)
        if not tmps or not all(tmp in self.pure_momentum_tmps for tmp in tmps):
            return denominator
        rest = self._fp_constant.sub(' ', self._tmp_ref.sub(' ', denominator))
        if not self._arithmetic_only.match(rest):
            return denominator
        return self._fp_constant.sub(r'\1d', self._tmp_ref.sub(r'd\1', denominator))

    def running_denominator_in_denom_precision(self):
        """Evaluate a running custom denominator before narrowing any operand.

        Its TMP/FCT expressions also feed numerator code at vertex precision.
        Expand those references here so cancellation and powers use the original
        momenta, while leaving the numerator's temporary definitions unchanged.
        """
        temporary = re.compile(r'\b(?:TMP|FCT)\d+\b')
        expanded = {}

        def expand(match):
            name = match.group()
            if name not in expanded:
                if name in self.routine.contracted:
                    expression = self.write_obj(self.routine.contracted[name])
                else:
                    function, objects = self.routine.fct[name]
                    args = [self.write_obj(obj) for obj in objects]
                    format = self.get_fct_format(function)
                    try:
                        expression = format % ','.join(args)
                    except TypeError:
                        expression = format % tuple(args)
                expanded[name] = '(' + temporary.sub(expand, expression) + ')'
            return expanded[name]

        expression = temporary.sub(expand, self.write_obj(self.routine.denominator))
        self.dp_needed.update(int(match[0]) for match in self._momentum_ref.findall(expression))
        expression = self._momentum_ref.sub(lambda match: 'dP%s[%s]' % match.groups(), expression)
        running = {name for tag in self.tag
                   for name, _ in self.propagator_parameters.get(tag, ())}

        def promote(match):
            name = match.group()
            if name == 'cI':
                return 'static_cast<cxtype_denom_sv>(cxsmpl<fptype_denom>(0., 1.))'
            if name == 'PI':
                return 'static_cast<fptype_denom>(M_PI)'
            if name in ('one', 'two', 'half', 'quarter'):
                return name + 'd'
            if name in running:
                return 'static_cast<cxtype_denom_sv>(static_cast<cxtype_sv>(%s))' % name
            if re.fullmatch(r'[MW]\d+', name):
                if aloha.complex_mass and name.startswith('M'):
                    return 'static_cast<cxtype_denom_sv>(%s)' % name
                return 'd' + name
            parameter_type = self.model_parameter_types.get(model_parameter_name(name))
            if parameter_type:
                return 'static_cast<%s>(%s)' % (
                    'cxtype_denom_sv' if parameter_type == 'complex' else 'fptype_denom', name)
            return name

        return re.sub(r'\b[A-Za-z_][A-Za-z0-9_]*\b', promote, expression)

    # AV - modify aloha_writers.ALOHAWriterForCPP method (improve formatting)
    # This is called once per FFV function, i.e. once per WriteALOHA instance?
    def stable_vector_denominator(self):
        """Standard real-mass three-vector virtuality from its signed parents.

        The common denominator helper preserves the backend's amplitude-precision
        division and keeps the usual expression outside cancelling binary64 lanes.
        """
        parents = [i for i in range(1, 4) if i != self.outgoing]
        signs = self.get_momentum_conservation_sign()
        arguments = ['%s%d.pvec' % (self.particles[i-1], i) for i in parents]
        arguments += ['dM%d' % self.outgoing, 'dW%d' % self.outgoing]
        arguments += ['-1.' if signs[i-1] == '-' else '1.' for i in parents]
        return 'madmatrix::virtuality_sum2( dP%d, %s )' % (
            self.outgoing, ', '.join(arguments))

    # It is called by WriteALOHA.write, after get_header_txt, get_declaration_txt, get_momenta_txt, before get_foot_txt
    # This affects 'denom = COUP' in HelAmps_sm.cc
    # This affects 'V1[2] = ' and 'F1[2] = ' in HelAmps_sm.cc
    # This affects 'TMP0 = ' in HelAmps_sm.cc
    # This affects '( *vertex ) = ' in HelAmps_sm.cc
    def define_expression(self):
        """Write the helicity amplitude in C++ format"""
        out = StringIO()
        ###out.write('    mgDebug( 0, __FUNCTION__ );\n') # AV - NO! move to get_declaration.txt
        # OM the TMPn computed in denominator precision (those of a custom
        # propagator denominator), and the legs whose momenta they need in that
        # precision (read by get_one_momenta_def, which WriteALOHA.write calls
        # after this method)
        self.pure_momentum_tmps = set()
        self.dp_needed = set()
        denominator_tmps = self.denominator_momentum_tmps() | self.polarised_momentum_tmps() \
            if self.nodeclare else set()
        if self.routine.contracted:
            keys = sorted(self.routine.contracted.keys())
            for name in keys:
                obj = self.routine.contracted[name]
                # This affects 'TMP0 = ' in HelAmps_sm.cc
                ###out.write(' %s = %s;\n' % (name, self.write_obj(obj)))
                if self.nodeclare:
                    expr = self.write_obj(obj)
                    dexpr = None
                    if name in denominator_tmps:
                        dexpr = self.momenta_in_denom_precision(expr)
                    if dexpr is not None:
                        # tmp variable build from pure momenta
                        #   - single precision is used only in the numerator
                        #   - double precision is used in the denominator
                        self.pure_momentum_tmps.add(name)
                        out.write('    const fptype_denom_sv d%s = %s;\n' % (name, dexpr))
                        out.write('    const cxtype_amp_sv %s = fpamp_of_mom( d%s );\n' % (name, name))
                    else:
                        out.write('    const cxtype_amp_sv %s = %s;\n' %
                                  (name, expr)) # AV
                else:
                    out.write('    %s = %s;\n' % (name, self.write_obj(obj))) # AV
                    self.declaration.add(('complex', name))
        # FCTn are numbered in creation order and a later one can use an
        # earlier one (the $ propagator's theta function takes FCT0/FCT1), so
        # define them in that order -- the dict order puts FCT0 last there.
        cms_names = self.complex_mass_fct_width()
        if cms_names:
            # complex-mass scheme: the real pole mass and the width of the $
            # window, from the complex mass (complex_mass_fct_width)
            out.write('    const fptype %(mr)s = sqrt( ( M%(i)d * M%(i)d ).real() );\n'
                      '    const fptype %(w)s = -( M%(i)d * M%(i)d ).imag() / %(mr)s;\n'
                      % {'mr': cms_names[0], 'w': cms_names[1], 'i': self.outgoing})
        for name in sorted(self.routine.fct, key=lambda n: (len(n), n)):
            fct, objs = self.routine.fct[name]
            # OM the FCTn variable needs to be defined, not only assigned (and
            # write_combined_parts_cc looks for exactly this 'const <type> FCTn ='
            # form when it merges the structures of an assembled routine)
            if self.nodeclare:
                format = '    const %s %s = %s;\n' % (self.type2def['complex_v'], name, self.get_fct_format(fct))
            else:
                format = '    %s = %s;\n' % (name, self.get_fct_format(fct))
                self.declaration.add(('complex', name))
            args = [self.write_obj(obj) for obj in objs]
            try:
                text = format % ','.join(args) # single-argument formats
            except TypeError:
                text = format % tuple(args) # e.g. 'pow', which takes two
            out.write(self.fct_with_pole_mass(text, cms_names))
        numerator = self.routine.expr
        if self.coup_name:
            # one term of an assembled routine: its own coupling among COUP1, ...
            coup_name = self.coup_name
        elif not 'Coup(1)' in self.routine.infostr:
            coup_name = 'COUP'
        else:
            coup_name = '%s' % self.change_number_format(1)
        has_coup = coup_name != self.change_number_format(1)
        # OM the Ccoeff sign carrier goes with the coupling it multiplies
        ccoeff = 'Ccoeff%s' % coup_name[4:]
        if not self.offshell:
            if has_coup:
                mydict = {'num': self.write_obj(numerator.get_rep([0]))} # '...(TMP4)-cI...' comes from here
                for c in ['coup', 'vertex']:
                    if self.type2def['pointer_%s' %c] in ['*']:
                        mydict['pre_%s' %c] = '( *'
                        mydict['post_%s' %c] = ' )'
                    else:
                        mydict['pre_%s' %c] = ''
                        mydict['post_%s'%c] = ''
                # This affects '( *vertex ) = ' in HelAmps_sm.cc
                mydict['coup'] = coup_name
                mydict['ccoeff'] = ccoeff
                mydict['add'] = '%(pre_vertex)svertex%(post_vertex)s + ' % mydict if self.combined_part else ''
                out.write('    %(pre_vertex)svertex%(post_vertex)s = (cxtype_amp_sv)( %(add)s%(ccoeff)s * %(pre_coup)s%(coup)s%(post_coup)s * %(num)s );\n' % mydict) # OM add Ccoeff (fix #825)
            else:
                mydict= {}
                if self.type2def['pointer_vertex'] in ['*']:
                    mydict['pre_vertex'] = '( *'
                    mydict['post_vertex'] = ' )'
                else:
                    mydict['pre_vertex'] = ''
                    mydict['post_vertex'] = ''
                mydict['data'] = self.write_obj(numerator.get_rep([0]))
                mydict['add'] = '%(pre_vertex)svertex%(post_vertex)s + ' % mydict if self.combined_part else ''
                # This affects '( *vertex ) = ' in HelAmps_sm.cc
                out.write('    %(pre_vertex)svertex%(post_vertex)s = (cxtype_amp_sv)%(add)s%(data)s;\n' % mydict)
        else:
            OffShellParticle = '%s%d' % (self.particles[self.offshell-1],\
                                                                  self.offshell)
            if 'L' not in self.tag:
                # each term of an assembled routine has its own denominator
                # (they are 'const' declarations in the same scope): 'denomname'
                # is already at vertex precision, so the wavefunction formulas
                # below use it as it is
                denomsuffix = coup_name[4:] if self.combined_part else ''
                denomname = 'denom%s' % denomsuffix
                coeff = denomname
                mydict = {}
                if self.type2def['pointer_coup'] in ['*']:
                    mydict['pre_coup'] = '(*'
                    mydict['post_coup'] = ')'
                else:
                    mydict['pre_coup'] = ''
                    mydict['post_coup'] = ''
                mydict['coup'] = coup_name
                mydict['i'] = self.outgoing
                if self.nodeclare:
                    mydict['declnamedenom'] = 'const cxtype_amp_sv %s' % denomname
                else:
                    mydict['declnamedenom'] = denomname # AV
                    self.declaration.add(('complex', denomname))
                # Need to add the unary operator before the coupling (OM fix for #825).
                # pre_coup/post_coup wrap %(coup)s, so open the cast in pre_coup and
                # close it in post_coup (the Ccoeff sign carrier multiplies from outside).
                coup_vertex = '%s%s%s' % (mydict['pre_coup'], coup_name, mydict['post_coup'])
                if has_coup: # but in case where the coupling is not used (one)
                    mydict['pre_coup'] = 'static_cast<fptype_denom>(%s) * static_cast<cxtype_denom_sv>(%s' % (ccoeff, mydict['pre_coup'])
                    mydict['post_coup'] = '%s)' % mydict['post_coup']
                else:
                    mydict['pre_coup'] = 'static_cast<fptype_denom>(%s' % mydict['pre_coup']
                    mydict['post_coup'] = '%s)' % mydict['post_coup']
                # Custom denominator: evaluated at denom precision, divided at vertex precision (as madmatrix::denom).
                prop_coup = 'static_cast<fptype_amp>( %s ) * %s' % (ccoeff, coup_vertex) if has_coup else 'fptype_amp( 1 )'
                # Standard propagator: madmatrix::denom keeps only P^2 - Re(m^2) at denom precision.
                # Qualified: the local variable is also called denom. Without coupling (one): 1 / ( P^2 - m^2 ).
                coup_args = '%s, %s, ' % (ccoeff, coup_vertex) if has_coup else ''
                propagator = lambda mass, fn='denom': 'madmatrix::%s( %sdP%s, %s )' % (fn, coup_args, self.outgoing, mass)
                # a propagator is the same with a complex mass, as long as it
                # does not use the width
                if aloha.complex_mass:
                    self.check_complex_mass_propagator()
                # This affects 'denom = COUP' in HelAmps_sm.cc
                if self.routine.denominator:
                    # the P1N routines of the amplitude split carry the
                    # identity propagator, as the integer 1
                    if str(self.routine.denominator) == '1':
                        out.write('    %s = static_cast<cxtype_amp_sv>( %s%s%s );\n' % (mydict['declnamedenom'], mydict['pre_coup'], coup_name, mydict['post_coup']))
                    else:
                        # written by write_obj, as every other expression:
                        # str() prints a complex coefficient as a Python
                        # literal ('(-0+1j)'), which does not compile
                        denominator = self.write_obj(self.routine.denominator)
                        promoted = self.denominator_in_denom_precision(denominator)
                        # Not momenta only (M, W, FCTs: polarised, SMEFTsim top): expand all in denom precision.
                        if (promoted == denominator
                                or any(self.propagator_parameters.get(tag) for tag in self.tag)):
                            narrowed = 'static_cast<cxtype_amp_sv>( %s )' % self.running_denominator_in_denom_precision()
                        else:
                            narrowed = 'fpamp_of_mom( %s )' % promoted
                        out.write('    %s = %s / %s;\n' % (mydict['declnamedenom'], prop_coup, narrowed))
                else:
                    # complex-mass scheme: M is complex and carries the width
                    mass = 'M%(i)s' % mydict if aloha.complex_mass else 'dM%(i)s, dW%(i)s' % mydict
                    if (not aloha.loop_mode and not fd_gauge and not aloha.complex_mass
                            and tuple(self.routine.spins) == (3, 3, 3)):
                        expression = self.stable_vector_denominator()
                        expression = expression.replace('virtuality_sum2( ', 'denom_sum2( ' + coup_args, 1)
                        if not aloha.t_channel_width:
                            expression = expression[:-2] + ', true )'
                        out.write('    %s = %s;\n' % (mydict['declnamedenom'], expression))
                    elif aloha.complex_mass or aloha.t_channel_width:
                        out.write('    %s = %s;\n' % (mydict['declnamedenom'], propagator(mass)))
                    else:
                        # spacelike (t-channel) propagator: no pole to
                        # regulate, so its width is dropped, lane by
                        # lane, as in the Fortran ALOHA routines
                        # (aloha.t_channel_width False)
                        out.write('    %s = %s;\n' % (mydict['declnamedenom'], propagator(mass, 'denom_timelike')))
                ###self.declaration.add(('complex','denom')) # AV moved earlier (or simply removed)
                if aloha.loop_mode: ptype = 'list_complex'
                else: ptype = 'list_double'
                self.declaration.add((ptype,'P%s' % self.outgoing))
            else:
                coeff = 'COUP'
            shift = 1 - 1 #to correspond to the shift in fortran indices with -1 for C++
            if fd_gauge and "S" in self.outname:
                shift = 5 - 1 #to correspond to the shift in fortran indices with -1 for C++
            for ind in numerator.listindices():
                # This affects 'V1[2] = ' and 'F1[2] = ' in HelAmps_sm.cc
                # the slot is fixed by the spin of this structure, the name by
                # the routine the code is written in; a term of an assembled
                # routine adds up into a slot several structures can feed
                # outname carries the 'w' accessor prefix, rename_wf works on
                # the wavefunction name itself
                slot = 'w%s[%d]' % (self.rename_wf(self.outname[1:]),
                                    self.pass_to_HELAS(ind) + shift)
                out.write('    %s = %s%s * %s;\n' % (slot, # AV
                                        '%s + ' % slot if self.combined_part else '',
                                        coeff,
                                        self.write_obj(numerator.get_rep(ind))))
        if self.has_fd_propagator() and not self.combined_part:
            # the FD gauge propagator factor is part of the wavefunction this
            # routine builds, not a post-treatment (a term of an assembled
            # routine gets it once, from the assembler, on the total)
            out.write(self.get_fd_propagator_txt())
        ###return out.getvalue() # AV
        # AV check if one, two, half or quarter are used and need to be defined (ugly hack for #291: can this be done better?)
        out2 = StringIO()
        if 'one' in out.getvalue(): out2.write('    constexpr fptype_amp one( 1. );\n    constexpr fptype_denom oned( 1. );\n')
        if 'two' in out.getvalue(): out2.write('    constexpr fptype_amp two( 2. );\n    constexpr fptype_denom twod( 2. );\n')
        if 'half' in out.getvalue(): out2.write('    constexpr fptype_amp half( 1. / 2. );\n    constexpr fptype_denom halfd( 1. / 2. );\n')
        if 'quarter' in out.getvalue(): out2.write('    constexpr fptype_amp quarter( 1. / 4. );\n    constexpr fptype_denom quarterd( 1. / 4. );\n')
        out2.write( out.getvalue() )
        return out2.getvalue()

    # AV - modify aloha_writers.WriteALOHA method (improve formatting)
    def write_MultVariable(self, obj, prefactor=True):
        """Turn a multvariable into a string"""
        mult_list = [self.write_variable_id(id) for id in obj]
        ###data = {'factors': '*'.join(mult_list)}
        data = {'factors': ' * '.join(mult_list)}
        if prefactor and obj.prefactor != 1:
            if obj.prefactor != -1:
                text = '%(prefactor)s * %(factors)s'
                data['prefactor'] = self.change_number_format(obj.prefactor)
            else:
                text = '-%(factors)s' # AV keep default (this is not used in eemumu)
        else:
            text = '%(factors)s'
        return text % data

    # AV - modify aloha_writers.WriteALOHA method (improve formatting)
    def write_MultContainer(self, obj, prefactor=True):
        """Turn a multvariable into a string"""
        mult_list = [self.write_obj(id) for id in obj]
        ###data = {'factors': '*'.join(mult_list)}
        data = {'factors': ' * '.join(mult_list)} # AV
        if prefactor and obj.prefactor != 1:
            if obj.prefactor != -1:
                text = '%(prefactor)s * %(factors)s'
                data['prefactor'] = self.change_number_format(obj.prefactor)
            else:
                text = '-%(factors)s' # AV keep default (this is not used in eemumu)
        else:
            text = '%(factors)s'
        return text % data

    def shift_indices(self, match):
        """shift the indices for non impulsion object"""
        if match.group('var').startswith('P'):
            shift = 0
            return '%s[%s]' % (match.group('var'), int(match.group('num')) + shift) 
        else:
            shift =  -1
            if fd_gauge and match.group('var').startswith('S'):
                shift += 4
            # the slot is fixed by the spin this structure sees on the leg, the
            # name by the routine the code is written in (rename_wf)
            return 'w%s[%s]' % (self.rename_wf(match.group('var')),
                                int(match.group('num')) + shift)

    # OM - overload aloha_writers.WriteALOHA and ALOHAWriterForCPP methods (handle 'unary minus' #628)
    # also wrap momentum references in non-denominator expressions with vertex-precision cast
    def change_var_format(self, obj):
        """ """
        if obj.startswith('COUP'):
            out = super().change_var_format(obj)
            postfix = out[4:]
            return "Ccoeff%s * static_cast<cxtype_amp_sv>( %s )" % (postfix, out) # OM for 'unary minus' #628, AV cast down for non-denom formulas
        else:
            out = super().change_var_format(obj)
            if out == 'denom':
                out = 'static_cast<cxtype_amp_sv>(%s)' % out
            return out

    # AV - new method (based on implementation of write_obj and write_MultVariable)
    def objIsSimpleVariable(self, obj) :
        ###print ( obj.vartype, obj.prefactor, len( obj ), obj ) # AV - FOR DEBUGGING
        return ( obj.vartype == 0 ) or ( obj.vartype == 2 and len( obj ) == 1 )

    # AV - modify aloha_writers.WriteALOHA method (improve formatting)
    # This affects 'V1[2] = ' and 'F1[2] = ' in HelAmps_sm.cc
    def write_obj_Add(self, obj, prefactor=True):
        """Turns addvariable into a string"""
        data = defaultdict(list)
        number = []
        [data[p.prefactor].append(p) if hasattr(p, 'prefactor') else number.append(p) for p in obj]
        file_str = StringIO()
        if prefactor and obj.prefactor != 1:
            formatted = self.change_number_format(obj.prefactor)
            if formatted.startswith(('+','-')):
                file_str.write('( %s )' % formatted)
            else:
                file_str.write(formatted)
            file_str.write(' * ( ')
        else:
            file_str.write('( ')
        ###print('."'+file_str.getvalue()+'"') # AV - FOR DEBUGGING
        first=True
        for value, obj_list in data.items():
            ###print('.."' + str(value) + '" "' + str(obj_list) + '"') # AV - FOR DEBUGGING
            add= ' + '
            if value not in  [-1,1]:
                nb_str = self.change_number_format(value)
                ###print('.>"' + nb_str + '"') # AV - FOR DEBUGGING
                if nb_str[0] in ['+', '-']:
                    if first: file_str.write(nb_str)
                    else : file_str.write(' ' + nb_str[0] + ' ' + nb_str[1:])
                elif first and nb_str == '( half * cI )':
                    file_str.write('half * cI')
                elif not first and nb_str == '( -half * cI )':
                    file_str.write(' - half * cI')
                else:
                    file_str.write('+' if first else ' + ')
                    file_str.write(nb_str)
                file_str.write(' * ')
                if len( obj_list ) > 1 or not self.objIsSimpleVariable( obj_list[0] ) : file_str.write('( ')
            elif value == -1:
                add = ' - '
                file_str.write('-' if first else ' - ')
            elif not first:
                file_str.write(' + ')
            else:
                file_str.write('')
            first = False
            # AV comment: write_obj here also adds calls declaration_add (via change_var_format) - example: OM3
            ###print('..."'+file_str.getvalue()+'"') # AV - FOR DEBUGGING
            file_str.write( add.join( [self.write_obj(obj, prefactor=False) for obj in obj_list] ) ) # NB: RECURSIVE! (write_obj_Add calls write_obj...)
            ###print('...."'+file_str.getvalue()+'"') # AV - FOR DEBUGGING
            if value not in [1,-1]:
                if len( obj_list ) > 1 or not self.objIsSimpleVariable( obj_list[0] ) : file_str.write(' )')
        if number:
            total = sum(number)
            file_str.write('+ %s' % self.change_number_format(total))
        file_str.write(' )')
        ###print('....."'+file_str.getvalue()+'"') # AV - FOR DEBUGGING
        return file_str.getvalue()

#------------------------------------------------------------------------------------


    # FS overload of upstream function
    # used mainly for FD gauge
    def write_combined_cc(self, lor_names, offshell=None, sym=True, mode=''):
        """Return the content of the .cc file linked to multiple lorentz call."""
        # Set some useful command
        if offshell is None:
            offshell = self.offshell

        # structures acting on different spins (FD gauge: a leg is a vector in
        # one structure and its Goldstone in the next one) can not share a
        # single ALOHA expression, but they can still be assembled into a
        # single routine instead of a wrapper calling each of them
        self.combined_needs_tmp = True
        if hasattr(self.routine, 'get_combined_routines') and \
                       not os.environ.get('MG_ALOHA_COMBINE_WRAPPER'):
            routines = self.routine.get_combined_routines(lor_names)
            if routines:
                self.combined_needs_tmp = False
                return self.write_combined_parts_cc(routines, lor_names, offshell, mode)

        name = combine_name(self.routine.name, lor_names, offshell, self.tag)
        self.name = name
        # write head - momenta - body - foot
        text = StringIO()
        routine = StringIO()
        data = {}  # for the formatting of the line


        # write header
        new_couplings = ['COUP%s' % (i + 1) for i in range(len(lor_names) + 1)]
        text.write(self.get_header_txt(name=name, couplings=new_couplings, mode=mode, combined=True))
        # Define which part of the routine should be called
        data['addon'] = ''.join(self.tag) + '_%s' % self.offshell

        # how to call the routine
        argument = ['d' + name if self.is_denom_mass(format, name) else name
                    for format, name in self.define_argument_list(new_couplings)]
        index = argument.index('COUP1')
        data['before_coup'] = ','.join(' ' + arg for arg in argument[:index])
        data['after_coup'] = ','.join(argument[index + len(lor_names) + 1:])
        if data['after_coup']:
            data['after_coup'] = ',' + data['after_coup']

        # to define accesses
        if name.endswith('_0'):
            data['access'] = '<W_ACCESS,A_ACCESS,C_ACCESS>'
        else:
            data['access'] = '<W_ACCESS,C_ACCESS>'

        # names of functions to be combined
        lor_list = (self.routine.name,) + lor_names
        line = "    %(name)s%(addon)s%(access)s(%(before_coup)s,%(coup)s,%(ccoef)s%(after_coup)s,%(out)s);\n"
        main = '%(spin)s%(id)d' % {'spin': self.particles[self.offshell - 1],
                                   'id': self.outgoing}
        for i, name in enumerate(lor_list):
            data['name'] = name
            if 'M' in data['addon']:
                data['coup'] = 'MCOUP%d' % (i + 1)
            else:
                data['coup'] = 'allCOUP%d' % (1+i)

            if i == 0:
                if not offshell:
                    data['out'] = 'allvertexes'
                else:
                    data['out'] = main
            elif i == 1:
                if self.offshell:
                    type = self.particles[self.offshell - 1]
                    self.declaration.add(('list_complex', '%stmp' % type))
                    data['out'] = '%stmp' % type
                else:
                    type = ''
                    self.declaration.add(('complex', '%stmp' % type))
                    data['out'] = 'all%stmp' % type
            data['ccoef'] = 'Ccoeff%d' % (i + 1)
            routine.write(line % data)
            if i:
                if not offshell:
                    routine.write('    (*vertex) = (*vertex) + (*tmp);\n')
                else:
                    size = self.type_to_size[self.particles[offshell - 1]] - 2
                    # routine.write(""" i= %s;\nwhile (i < %s)\n{\n""" % (self.momentum_size, self.momentum_size + size))
                    # routine.write(" %(main)s[i] = %(main)s[i] + %(tmp)s[i];\n i++;\n" % \
                    # {'main': main, 'tmp': data['out']})
                    # routine.write('}\n')
                    routine.write('   //unrolled upstream while\n')
                    for index in range(self.momentum_size,
                                       self.momentum_size + size):  # unrolling the upstream loop -1 for cpp
                        routine.write('    w%(main)s[%(index)d] = w%(main)s[%(index)d] + w%(tmp)s[%(index)d];\n' % \
                                      {'main': main, 'tmp': data['out'], 'index': index})
                    self.declaration.add(('int', 'i'))
        self.declaration.discard(('complex', 'COUP'))
        self.declaration.discard(('complex', 'denom'))
        if self.outgoing:
            self.declaration.discard(('list_double', 'P%s' % self.outgoing))
            self.declaration.discard(('double', 'OM%s' % self.outgoing))

        tmtmt = aloha.aloha_lib.KERNEL.reduced_expr2

        for name in aloha.aloha_lib.KERNEL.reduced_expr2:
            self.declaration.discard(('complex', name))

        # clean pointless declaration
        # self.declaration.discard
        text.write(self.get_declaration_txt(add_i=False, combined=True))
        text.write(routine.getvalue())
        text.write(self.get_foot_txt(combined=True))

        text = text.getvalue()
        return text

    # OM - a combined routine whose structures do not act on the same spins is
    # assembled term by term instead of calling each of them (see
    # AbstractRoutine.get_combined_routines and the fortran writer)
    def write_combined_parts_cc(self, routines, lor_names, offshell, mode=''):
        """Assemble the structures of a combined call into a single routine:
        one set of momenta, one set of declarations, one FD propagator factor,
        and each structure adding its own coupling times its own expression
        into the slots it feeds."""

        name = combine_name(self.routine.name, lor_names, offshell, self.tag)
        self.name = name
        writers_l = [self.__class__(routine, None, options=self.options)
                                                        for routine in routines]
        main = writers_l[0]
        main.name = name
        main.mode = mode if mode else self.mode
        # assembled: no scratch wavefunction in the signature (the .h header is
        # written from self, which write_combined_cc already flagged)
        main.combined_needs_tmp = False
        # one name per leg -- the one the first structure gives it
        legs = ['%s%d' % (spin, i+1) for i, spin in enumerate(main.particles)]

        bodies = []
        for i, writer in enumerate(writers_l):
            writer.name = name
            writer.mode = main.mode
            writer.coup_name = 'COUP%s' % (i+1)
            writer.combined_part = True
            for j, spin in enumerate(writer.particles):
                wf = '%s%d' % (spin, j+1)
                if wf != legs[j]:
                    writer.wf_rename[wf] = legs[j]
            bodies.append(writer.define_expression())

        new_couplings = ['COUP%s' % (i+1) for i in range(len(lor_names)+1)]
        for writer in writers_l[1:]:
            for entry in writer.declaration:
                main.declaration.add(entry)
            # the momenta are declared once for all the structures
            main.dp_needed |= writer.dp_needed

        text = StringIO()
        text.write(main.get_header_txt(name=name, couplings=new_couplings,
                                       mode=main.mode))
        # unlike the wrapper form, the assembled body needs cI
        text.write(main.get_declaration_txt())
        text.write(main.get_momenta_txt())
        text.write(main.get_coupling_def())
        # the terms add up into the output, so it has to start from zero (in FD
        # gauge the momenta already reset the wavefunction)
        if not offshell:
            text.write('    ( *vertex ) = cxzero_sv();\n')
        elif not (fd_gauge and main.particles[main.outgoing-1] in ['S', 'V']):
            for i in range(self.type_to_size[main.particles[main.outgoing-1]] - 2):
                text.write('    %s[%d] = cxzero_sv();\n' % (main.outname, i))
        # the structures share the contraction cache, so the same TMP/FCT (and
        # the same constexpr fptype) is built by several of them: a given name
        # always stands for the same value, keep the first definition only
        declared = re.compile(r'^(?:const|constexpr)\s+\S+\s+'
                              r'((?:d?TMP|FCT)\d+|(?:one|two|half|quarter)d?|cId)\s*[=(]')
        seen = set()
        for body in bodies:
            for line in body.splitlines(True):
                found = declared.match(line.strip())
                if found:
                    if found.group(1) in seen:
                        continue
                    seen.add(found.group(1))
                text.write(line)
        if main.has_fd_propagator():
            text.write(main.get_fd_propagator_txt())
        text.write(main.get_foot_txt())
        return text.getvalue()


from os.path import join as pjoin

# --derivatives=True: the output can also be built with DUAL=1, where every number that
# depends on the model parameters carries its derivative along one direction in them
# (Arithmetics/MadMatrixDual.h, dev/notes/madmatrix_dual_numbers.md). The generated
# code only differs in the type of the model parameters: fpmodel (MadMatrixConfig.h),
# which is a double in every other build, instead of a literal double.
def derivatives_requested(output_options):
    """Whether --derivatives=True was given on the output line."""
    return helas_call_writers._output_flag(output_options, 'derivatives', False)


#------------------------------------------------------------------------------------

# AV - define a custom UFOModelConverter
# (NB: enable this via ProcessExporterMadMatrix.create_model_class in output.py)
class MadMatrixUFOModelConverter(export_cpp.UFOModelConverterGPU):
    # Class structure information
    #  - object
    #  - UFOModelConverterCPP(object) [in madgraph/iolibs/export_cpp.py]
    #  - UFOModelConverterGPU(UFOModelConverterCPP) [in madgraph/iolibs/export_cpp.py]
    #  - MadMatrixUFOModelConverter(UFOModelConverterGPU)
    #      This class

    # AV - change defaults from export_cpp.UFOModelConverterCPP
    # (custom tag to appear in 'This file has been automatically generated for')
    output_name = 'CUDA/C++ standalone'

    # AV - change defaults from export_cpp.UFOModelConverterGPU
    ###cc_ext = 'cu' # create HelAmps_sm.cu
    cc_ext = 'cc' # create HelAmps_sm.cc

    # Update defaults from export_cpp.UFOModelConverterGPU
    ###cc_ext = 'cu'
    # The following are defined in OneProcessExporterMadMatrix
    # _template_path = pjoin(_file_path, "aloha", "template_files") # this one is used specifying classpath in read_template_file
    # template_path = pjoin(_file_path, "madgraph", "iolibs", "template_files")

    aloha_template_h = pjoin('madmatrix','cpp_hel_amps_h.inc')
    aloha_template_cc = pjoin('madmatrix','cpp_hel_amps_cc.inc')
    helas_h = pjoin('madmatrix', 'helas.h') # _template_path
    helas_cc = pjoin('madmatrix', 'helas.cu') # _template_path
    param_template_h = pjoin('madmatrix', 'cpp_model_parameters_h.inc')
    param_template_cc = pjoin('madmatrix', 'cpp_model_parameters_cc.inc')

    # AV - use a custom ALOHAWriter (NB: this is an argument to WriterFactory.__new__, either a string or a class!)
    ###aloha_writer = 'cudac' # WriterFactory will use ALOHAWriterForGPU
    aloha_writer = MadMatrixALOHAWriter # WriterFactory will use ALOHAWriterForGPU

    # --derivatives=True (see derivatives_requested), set by the exporter
    derivatives = False

    # The additions of --derivatives=True to the Parameters class
    derivative_methods = """

    // The derivative of the parameters and couplings along the direction in the
    // settable parameters that is given by setDerivativeByName: one number for each of
    // them, 0 by default, kept like the overrides above and set by the same names. Only
    // in a build with derivatives (DUAL=1): false in any other one.
    bool setDerivativeByName( std::string name, double derivative );
    // The derivative of any parameter or coupling getParameterByName knows
    bool getDerivativeByName( std::string name, double* real, double* imag );"""
    derivative_members = """
    std::map<std::string, double> m_param_derivatives;
    void seedDerivative( const std::string& name, fpmodel& parameter ) const;"""
    derivative_functions = """
#ifdef MADMATRIX_DUAL
void
Parameters::seedDerivative( const std::string& name, fpmodel& parameter ) const
{
  const std::map<std::string, double>::const_iterator it = m_param_derivatives.find( name );
  parameter.set_tan( it != m_param_derivatives.end() ? it->second : 0. );
}

bool
Parameters::setDerivativeByName( std::string name, double derivative )
{
  std::string resolved;
  if( resolveSlhaKey( name, resolved ) ) name = resolved;
  if( m_settable_params.find( name ) == m_settable_params.end() )
    return false;
  m_param_derivatives[name] = derivative;
  setIndependentParameters( m_slha );
  setIndependentCouplings();
  return true;
}

bool
Parameters::getDerivativeByName( std::string name, double* real, double* imag )
{
  std::string resolved;
  if( resolveSlhaKey( name, resolved ) ) name = resolved;
  const std::map<std::string, fpmodel*>::iterator real_it = m_real_params.find( name );
  const std::map<std::string, cxtype*>::iterator complex_it = m_complex_params.find( name );
  const std::map<std::string, cxsmpl<fpmodel>*>::iterator model_it = m_complex_model_params.find( name );
  double re = 0., im = 0.;
  if( real_it != m_real_params.end() )
    re = real_it->second->tan();
  else if( complex_it != m_complex_params.end() )
  {
    re = complex_it->second->real().tan();
    im = complex_it->second->imag().tan();
  }
  else if( model_it != m_complex_model_params.end() )
  {
    re = model_it->second->real().tan();
    im = model_it->second->imag().tan();
  }
  else
    return false;
  *real = re;
  if( imag ) *imag = im;
  return true;
}
#else
void
Parameters::seedDerivative( const std::string&, fpmodel& ) const {}

bool
Parameters::setDerivativeByName( std::string, double )
{
  return false;
}

bool
Parameters::getDerivativeByName( std::string, double*, double* )
{
  return false;
}
#endif
"""

    # Whether the libraries of the output evolve the parameters of running.py
    # (ProcessExporterMadMatrix.evolves_running sets it): G2COUP then takes
    # them event by event. Otherwise they keep their param card values, and
    # running.py terms that MadMatrix cannot evolve (running_blocks) do not
    # stop the output.
    evolves_running = True

    # use template files from MG5DIR; strip leading copyright lines
    def read_aloha_template_files(self, ext):
        """Read all ALOHA template files with extension ext, strip them of
        compiler options and namespace options, and return in a list"""
        out = []        
        if not fd_gauge:
            helas_temp_file = self.helas_h
        else:
            helas_temp_file = self.helas_h.replace('.h', '_fd.h')
 
        if ext == 'h':
            file = self.read_template_file(helas_temp_file, classpath=True)
        else:
            file = self.read_template_file(self.helas_cc, classpath=True)
        file = strip_banner(file, banner_mark = "!") # skip first 9 lines in helas.h/cu (copyright including ALOHA)
        out.append( file )
        return out

    # AV - use the plugin's OneProcessExporterMadMatrix template_path and _template_path (for aloha_template_h/cc)
    @classmethod
    def read_template_file(cls, filename, classpath=False):
        """Open a template file and return the contents."""
        return OneProcessExporterMadMatrix.read_template_file(filename, classpath)

    # AV - overload export_cpp.UFOModelConverterCPP method (improve formatting)
    def write_parameters(self, params):
        res = super().write_parameters(params)
        res = res.replace('std::complex<','cxsmpl<') # custom simplex complex class (with constexpr arithmetics)
        res = res.replace('\n','\n    ')
        res = res.replace(',',', ')
        if res == '' : res = '    // (none)'
        else : res = '    ' + res # add leading '  ' after the '// Model' line
        return res

    def write_flv_couplings(self, params):
        """Write out the lines of independent parameters"""

        # Refuse merged-flavor structures this backend cannot yet generate
        # correctly (single-merged-leg vertices, e.g. MSSM
        # gluino/chargino-squark-quark; event-by-event flavored couplings) with
        # a clear message rather than crashing or emitting wrong/uncompilable
        # code.
        self._assert_flv_couplings_supported(params)

        from madgraph.core import base_objects
        def_flv = []
        # For each parameter, write name = expr;
        for coupl in params:
            for key, c in coupl.flavors.items():
                # Same (k1, k2) derivation as the Fortran/C++/Python backends:
                # for a single merged leg the unmerged partner is flavor index 1
                # and the PARTNER/PARTNER2 direction depends on which fermion
                # carries the merged leg (see FLV_Coupling.get_partner_indices).
                # Using this shared helper keeps mg7 consistent with the others
                # -- previously it always used (k, 1), which transposed the
                # table for a single merged leg not in the first position (e.g.
                # the merged neutrino of `w+ ta+ vt~`).
                k1, k2 = base_objects.FLV_Coupling.get_partner_indices(key)
                def_flv.append('%(name)s.partner1[%(in)i] = %(out)i;' % {'name': coupl.name,'in': k1-1, 'out': k2-1})
                def_flv.append('%(name)s.partner2[%(out)i] = %(in)i;' % {'name': coupl.name,'in': k1-1, 'out': k2-1})
                def_flv.append('%(name)s.value[%(in)i] = &%(coupl)s;' % {'name': coupl.name,'in': k1-1, 'coupl': c})

        return "\n  ".join(def_flv)

    # AV - overload export_cpp.UFOModelConverterCPP method (improve formatting)
    def write_set_parameters(self, params):
        # Independent, SLHA-card-level parameters (self.params_ext_names) get
        # an inline check for a runtime override (e.g. set by name via the
        # UMAMI set_parameter interface) ahead of their normal SLHA-driven
        # assignment; every other parameter/coupling is unaffected.
        res_strings = []
        for param in params:
            # 'aS' is excluded here even though it is SLHA-card-level: its
            # assignment is entirely commented out below (by name-matching on
            # a plain "  aS = ..." line), since this backend always retrieves
            # alphaS event-by-event (as G) rather than from the param card.
            # Wrapping it in an override check would break that name-match.
            if param.name in self.params_ext_names and param.name != 'aS':
                res_strings.append(
                    'if (m_param_overrides.find("%s") != m_param_overrides.end())\n'
                    '%s = m_param_overrides["%s"];\nelse\n%s' %
                    (param.name, param.name, param.name, param.expr))
                if self.derivatives:
                    # before any parameter derived from it is computed
                    res_strings.append('seedDerivative("%s", %s);' %
                                       (param.name, param.name))
            else:
                res_strings.append(param.expr)
        res = "\n".join(res_strings)
        res = res.replace('ABS(','std::abs(') # for SMEFT #614 and #616
        res = res.replace('(','( ')
        res = res.replace(')',' )')
        res = res.replace('+',' + ')
        res = res.replace('-',' - ')
        res = res.replace('e + ','e+') # fix exponents
        res = res.replace('e - ','e-') # fix exponents
        res = res.replace('=  + ','= +') # fix leading + in assignmments
        res = res.replace('=  - ','= -') # fix leading - in assignmments
        res = res.replace('*',' * ')
        res = res.replace('/',' / ')
        res = res.replace(',',', ')
        res = res.replace(',  ',', ')
        res = res.replace('std::complex<','cxsmpl<') # custom simplex complex class (with constexpr arithmetics)
        if res == '' : res = '// (none)'
        res = res.replace('\n','\n  ')
        res = res.replace('(  - ','( -') # post-fix for susy
        res = res.replace(',  - ',', -') # post-fix for susy
        res = res.replace('Re+mdl','Re + mdl') # post-fix for smeft
        res = res.replace('Re+0','Re + 0') # post-fix for smeft
        res = res.replace('He-2','He - 2') # post-fix for smeft
        res = res.replace(', - ',', -') # post-fix for smeft
        ###misc.sprint( "'"+res+"'" )
        return res

    def write_dependent_assignments(self, params):
        """'name = expr;' per aS-dependent parameter or coupling, as written in
        computeDependentCouplings_fromG (the caller prepends the declaration)."""
        res = '\n'.join(param.expr for param in params)
        res = res.replace('ABS(','std::abs(') # for SMEFT #614 and #616
        res = res.replace('std::complex<','cxsmpl<') # custom simplex complex class (with constexpr arithmetics)
        res = res.replace('sqrt(','constexpr_sqrt(') # constexpr sqrt (based on iterative Newton-Raphson approximation)
        res = res.replace('pow(','constexpr_pow(') # constexpr pow
        res = res.replace('atan(','constexpr_atan(') # constexpr atan for BSM #627
        res = res.replace('sin(','constexpr_sin(') # constexpr sin for BSM #627
        res = res.replace('cos(','constexpr_cos(') # constexpr cos for BSM #627
        res = res.replace('tan(','constexpr_tan(').replace('aconstexpr_tan(','atan(') # constexpr tan for BSM #627
        res = res.replace('(','( ')
        res = res.replace(')',' )')
        res = res.replace('+',' + ')
        res = res.replace('-',' - ')
        res = res.replace('e + ','e+') # fix exponents
        res = res.replace('e - ','e-') # fix exponents
        res = res.replace('=  + ','= +') # fix leading + in assignmments
        res = res.replace('=  - ','= -') # fix leading - in assignmments
        res = res.replace('*',' * ')
        res = res.replace('/',' / ')
        res = res.replace(',',', ')
        res = res.replace(' ;',';')
        res = res.replace('= - ','= -') # post-fix for susy
        res = res.replace('(  - ','( -') # post-fix for susy
        res = res.replace('Re+mdl','Re + mdl') # better post-fix for smeft #633
        res = res.replace('Re+0','Re + 0') # better post-fix for smeft #633
        res = res.replace('He-2','He - 2') # better post-fix for smeft #633
        res = res.replace(',  - ',', -') # post-fix for smeft
        return res.split('\n') if res else []

    # AV - replace export_cpp.UFOModelConverterCPP method (eventually split writing of parameters and fixes for Majorana particles #622)
    def super_write_set_parameters_onlyfixMajorana(self):
        """Write out the lines of independent parameters"""
        res_strings = []
        # Correct width sign for Majorana particles (where the width and mass need to have the same sign)
        for particle in self.model.get('particles'):
            if particle.is_fermion() and particle.get('self_antipart') and \
                   particle.get('width').lower() != 'zero':
                res_strings.append( "  if( %s < 0 )" % particle.get('mass'))
                res_strings.append( "    %(width)s = -std::abs( %(width)s );" % {"width": particle.get('width')})
        if len( res_strings ) != 0 : res_strings = [ "  // Fixes for Majorana particles" ] + res_strings
        return '\n' + '\n'.join(res_strings) if res_strings else ''

    def used_dependent_parameters(self):
        """The names of the aS-dependent parameters the dependent couplings of
        the process need, directly or through one another.

        computeDependentCouplings_fromG recomputes them event by event from G,
        so writing every aS-dependent parameter of the model there costs work
        per event, and breaks the build when an unused one calls a UFO
        function the generated code does not define: loop_sm's R2/UV
        counterterm parameters use COND, reglog and mdl_complexi, while the
        tree-level couplings need only G."""
        identifier = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
        by_name = dict((param.name, param) for param in self.params_dep)
        todo = [name for coup in self.coups_dep.values()
                for name in identifier.findall(coup.expr) if name in by_name]
        used = set()
        while todo:
            name = todo.pop()
            if name in used:
                continue
            used.add(name)
            todo.extend(other for other in identifier.findall(by_name[name].expr)
                        if other in by_name)
        return used

    def super_generate_parameters_class_files(self):
        """Create the content of the Parameters_model.h and .cc files"""
        params_dep_used = self.used_dependent_parameters()
        # First of all, identify which extra independent parameters must be made available through CPU static and GPU constant memory in BSM models
        # because they are used in the event by event calculation of alphaS-dependent couplings
        bsmparam_indep_real_used = []
        bsmparam_indep_complex_used = []
        referenced = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', ' '.join(
            [coup.expr for coup in self.coups_dep.values()] +
            [param.expr for param in self.params_dep if param.name in params_dep_used])))
        for param in self.params_indep: # NB this is now done also for 'sm' processes (no check on model name, see PR #824)
            if param.name == 'mdl_complexi' : continue
            if param.name == 'aS' : continue
            if param.name in referenced:
                if param.type == 'real':
                    bsmparam_indep_real_used.append(param.name)
                elif param.type == 'complex':
                    bsmparam_indep_complex_used.append(param.name)
        # Use dict.fromkeys() instead of set() to ensure a reproducible ordering of parameters (see https://stackoverflow.com/a/53657523)
        bsmparam_indep_real_used = dict.fromkeys( bsmparam_indep_real_used ) 
        bsmparam_indep_complex_used = dict.fromkeys( bsmparam_indep_complex_used ) 
        # The parameters that running.py evolves, of the blocks the dependent couplings
        # use: G2COUP takes them event by event (backend/common/RunningEvolution.h)
        running = [name for block in running_blocks(self.model, list(self.coups_dep))
                   for name in block.parameters] if self.evolves_running else []
        running_read = [name for name in running if name in bsmparam_indep_real_used]
        # Then do everything else
        replace_dict = self.default_replace_dict
        replace_dict['info_lines'] = self.get_mg5_info_lines()
        params_indep = [ line.replace('aS, ','')
                         for line in self.write_parameters(self.params_indep).split('\n') ]
        replace_dict['independent_parameters'] = '// Model parameters independent of aS\n    //double aS; // now retrieved event-by-event (as G) from Fortran (running alphas #373)\n' + '\n'.join( params_indep )
        replace_dict['independent_couplings'] = '// Model couplings independent of aS\n' + self.write_parameters(self.coups_indep).replace('cxsmpl<double>', 'cxtype')
        params_dep = [ '    //' + line[4:] + ' // now computed event-by-event (running alphas #373)' for line in self.write_parameters(self.params_dep).split('\n') ]
        replace_dict['dependent_parameters'] = '// Model parameters dependent on aS\n' + '\n'.join( params_dep )
        coups_dep = [ '    //' + line[4:] + ' // now computed event-by-event (running alphas #373)' for line in self.write_parameters(list(self.coups_dep.values())).replace('cxsmpl<double>', 'cxtype').split('\n') ]
        replace_dict['dependent_couplings'] = '// Model couplings dependent on aS\n' + '\n'.join( coups_dep )
        replace_dict['flavor_independent_couplings'] = \
                                    "// Model flavor couplings independent of aS\n" + \
                                    self.write_parameters([c for c in self.coups_flv_indep])
        replace_dict['flavor_dependent_couplings'] = \
                                    "// Model flavor couplings dependent of aS\n" + \
                                    self.write_parameters([c for c in self.coups_flv_dep])                                    
        set_params_indep = [ line.replace('aS','//aS') + ' // now retrieved event-by-event (as G) from Fortran (running alphas #373)'
                             if line.startswith( '  aS =' ) else
                             line for line in self.write_set_parameters(self.params_indep).split('\n') ]
        replace_dict['set_independent_parameters'] = '\n'.join( set_params_indep )
        replace_dict['set_independent_parameters'] += self.super_write_set_parameters_onlyfixMajorana() # add fixes for Majorana particles only in the aS-indep parameters #622
        replace_dict['set_independent_parameters'] += '\n  // BSM parameters that do not depend on alphaS but are needed in the computation of alphaS-dependent couplings;' # NB this is now done also for 'sm' processes (no check on model name, see PR #824)
        # Only the independent flavored couplings are serialized via the FLV_COUPLING
        # value[] pointer mechanism in setIndependentCouplings: a dependent (running-alphas)
        # coupling is not addressable as a fixed pointer here (it is computed event-by-event).
        # Dependent flavored couplings are handled separately via cDPF_* + the per-event
        # gather in calculate_jamps (see get_process_function_definitions / Step 3).
        replace_dict['set_flv_couplings'] = self.write_flv_couplings(self.coups_flv_indep)
        if len(bsmparam_indep_real_used) + len(bsmparam_indep_complex_used) > 0:
            for ipar, par in enumerate( bsmparam_indep_real_used ):
                replace_dict['set_independent_parameters'] += '\n  mdl_bsmIndepParam[%i] = %s;' % ( ipar, par )
            for ipar, par in enumerate( bsmparam_indep_complex_used ):
                replace_dict['set_independent_parameters'] += '\n  mdl_bsmIndepParam[%i] = %s.real();' % ( len(bsmparam_indep_real_used) + 2 * ipar, par )
                replace_dict['set_independent_parameters'] += '\n  mdl_bsmIndepParam[%i] = %s.imag();' % ( len(bsmparam_indep_real_used) + 2 * ipar + 1, par )
        else:
            replace_dict['set_independent_parameters'] += '\n  // (none)'
        replace_dict['set_independent_couplings'] = self.write_set_parameters(self.coups_indep)
        # NB: unlike the plain (mg7_v5) backend, dependent (aS-dependent) parameters
        # and couplings are NOT persistent members of this Parameters class at all
        # (their declarations are commented out above): they are recomputed fresh
        # every event batch by computeDependentCouplings(), bypassing the Parameters
        # class entirely. Only independent parameters/couplings (and never 'aS',
        # whose declaration is likewise commented out) can be registered here.
        # Two separate calls/maps, not one combined list into one map: model
        # parameters (mdl_*) always stay plain cxsmpl<double> (registered
        # into m_complex_model_params below), while independent couplings
        # (GC_*) are cxtype -- FPTYPE-templated, so possibly cxsmpl<float>
        # -- and go into m_complex_params instead. A single combined
        # registration into one map only compiled by accident at FPTYPE=m/d
        # (where cxtype happens to also be cxsmpl<double>) and failed to
        # compile at FPTYPE=f -- see write_register_parameters()'s own doc
        # comment.
        replace_dict['register_parameters'] = \
                               self.write_register_parameters(
                                   [p for p in self.params_indep if p.name != 'aS'],
                                   [n for n in self.params_ext_names if n != 'aS'],
                                   complex_map_name='m_complex_model_params') + \
                               '\n' + \
                               self.write_register_parameters(self.coups_indep, [])
        # Normalize only the explicit QED power. The card's masses, widths
        # and mixing parameters remain in the amplitudes at their card values.
        # Use the same positive charge convention as Fortran's GAL(1).
        names = {p.name.lower(): p.name for p in self.params_indep}
        if 'aewm1' in names:
            reference = 'sqrt(4. * M_PI / std::abs(%s))' % names['aewm1']
        elif 'mdl_ee' in names:
            reference = 'std::abs(%s)' % names['mdl_ee']
        else:
            reference = '0.'   # No defined electric charge in this model.
        if self.derivatives:
            reference = 'static_cast<double>( %s )' % reference
        replace_dict['ew_reference'] = reference
        replace_dict['register_slha_keys'] = \
                               self.write_register_slha_keys(
                                   [e for e in self.params_ext_slha if e[0] != 'aS'])
        print_params_indep = [ line.replace('std::cout','//std::cout') + ' // now retrieved event-by-event (as G) from Fortran (running alphas #373)'
                               if '"aS =' in line else
                               line for line in self.write_print_parameters(self.params_indep).split('\n') ]
        replace_dict['print_independent_parameters'] = '\n'.join( print_params_indep )
        replace_dict['print_independent_couplings'] = self.write_print_parameters(self.coups_indep)
        if 'include_prefix' not in replace_dict:
            replace_dict['include_prefix'] = ''
        replace_dict['nicoup'] = len( self.coups_indep )
        if len( self.coups_indep ) > 0 :
            iicoup = [ '    //constexpr size_t ixcoup_%s = %d + Parameters_dependentCouplings::ndcoup; // out of ndcoup+nicoup' % (par.name, id) for (id, par) in enumerate(self.coups_indep) ]
            replace_dict['iicoup'] = '\n'.join( iicoup )
        else:
            replace_dict['iicoup'] = '    // NB: there are no aS-independent couplings in this physics process'
        replace_dict['ndcoup'] = len( self.coups_dep )
        if len( self.coups_dep ) > 0 :
            idcoup = [ '    constexpr size_t idcoup_%s = %d;' % (name, id) for (id, name) in enumerate(self.coups_dep) ]
            if running:
                idcoup += [ '    // The parameters that running.py evolves, of the blocks the couplings above use:',
                            '    // G2COUP takes their values for one page of events as running[nrunning][neppV],',
                            '    // or nullptr for their param card values',
                            '    constexpr int nrunning = %d;' % len( running ) ]
                idcoup += [ '    constexpr int irunning_%s = %d;' % (name, id) for (id, name) in enumerate(running) ]
            replace_dict['idcoup'] = '\n'.join( idcoup )
            dcoupdecl = [ '      cxtype_sv %s;' % name for name in self.coups_dep ]
            replace_dict['dcoupdecl'] = '\n'.join( dcoupdecl )
            dcoupsetdpar = []
            # Special handling of G and aS parameters (madmatrix starts from G, while UFO starts from aS)
            # For simplicity, compute these parameters directly from G, rather than from another such parameter
            # (e.g. do not compute mdl_sqrt__aS as sqrt of aS, which would require defining aS first)
            gparameters = { 'aS' : 'G * G / 4. / M_PI',
                            'mdl_sqrt__aS' : 'G / 2. / static_cast<fptype>(constexpr_sqrt( M_PI ))' }
            gparamcoded = set()
            foundG = False
            for pdep in self.params_dep:
                ###misc.sprint(pdep.type, pdep.name) 
                if foundG and pdep.name not in params_dep_used:
                    # not needed by any dependent coupling of the process
                    continue
                line = self.write_dependent_assignments([pdep])[0]
                if not foundG:
                    # Comment out the default UFO assignment of mdl_sqrt__aS (from aS) and of G (from mdl_sqrt__aS), but keep them for reference
                    # (WARNING! This Python CODEGEN code essentially assumes that this refers precisely and only to mdl_sqrt__aS and G)
                    # (complex-mass scheme: both are complex there)
                    dcoupsetdpar.append( '        //const fptype_sv ' + line )
                ###elif pdep.name == 'mdl_G__exp__2' : # added for UFO mg5amcnlo#89 (complex in susy, should be double as in heft/smeft), now fixed
                ###    # Hardcode a custom assignment (valid for both SUSY and SMEFT) instead of replacing double or complex by fptype in 'line'
                ###    dcoupsetdpar.append('        const fptype_sv ' + pdep.name + ' = G * G;' )
                ###elif pdep.name == 'mdl_G__exp__3' : # added for UFO mg5amcnlo#89 (complex in smeft, should be double), now fixed, may be removed
                ###    # Hardcode a custom assignment (valid for both SUSY and SMEFT) instead of replacing double or complex by fptype in 'line'
                ###    dcoupsetdpar.append('        const fptype_sv ' + pdep.name + ' = G * G * G;' )
                elif pdep.name in gparameters:
                    # Skip the default UFO assignment from aS (if any?!) of aS and mdl_sqrt__aS, as these are now derived from G
                    # (WARNING! no path to this statement! aS is not in params_dep, while mdl_sqrt__aS is handled in 'if not foundG' above)
                    ###misc.sprint('Skip gparameter:', pdep.name)
                    continue
                else:
                    for gpar in gparameters:
                        if ' ' + gpar + ' ' in line and not gpar in gparamcoded:
                            gparamcoded.add(gpar)
                            dcoupsetdpar.append('        const fptype_sv ' + gpar + ' = ' + gparameters[gpar] + ';' )
                    # Complex parameters (including the complex-mass scheme)
                    # retain the backend complex type and imaginary unit.
                    dcoupsetdpar.append( '        const %s ' % ( 'fptype_sv' if pdep.type == 'real' else 'cxtype_sv' )
                                         + line.replace('mdl_complexi', 'cI') )
                if pdep.name == 'G':
                    foundG = True
                    dcoupsetdpar.append('        // *** NB Compute all dependent parameters, including aS, in terms of G rather than in terms of aS ***')
            # A propagator may use aS directly, without any intermediate
            # dependent parameter causing the definition above to be emitted.
            direct_references = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b',
                                    ' '.join(coup.expr for coup in self.coups_dep.values())))
            for gpar, expression in gparameters.items():
                if gpar in direct_references and gpar not in gparamcoded:
                    dcoupsetdpar.append('        const fptype_sv %s = %s;' % (gpar, expression))
            replace_dict['dcoupsetdpar'] = '\n'.join( dcoupsetdpar )
            dcoupassign = [ line.replace('mdl_complexi', 'cI') for line in self.write_dependent_assignments(list(self.coups_dep.values())) ]
            replace_dict['dcoupsetdcoup'] = '\n'.join( '        out.' + line for line in dcoupassign )
            dcoupaccessbuffer = [ '    fptype* %ss = C_ACCESS::idcoupAccessBuffer( couplings, idcoup_%s );'%( name, name ) for name in self.coups_dep ]
            replace_dict['dcoupaccessbuffer'] = '\n'.join( dcoupaccessbuffer ) + '\n'
            dcoupkernelaccess = [ '    cxtype_sv_ref %ss_sv = C_ACCESS::kernelAccess( %ss );'%( name, name ) for name in self.coups_dep ]
            replace_dict['dcoupkernelaccess'] = '\n'.join( dcoupkernelaccess ) + '\n'
            dcoupcompute = [ '    %ss_sv = couplings_sv.%s;'%( name, name ) for name in self.coups_dep ]
            replace_dict['dcoupcompute'] = '\n'.join( dcoupcompute )
            # Special handling in EFT for fptype=float using SIMD
            dcoupoutfptypev2 = [ '      fptype_v %sr_v;\n      fptype_v %si_v;'%(name,name) for name in self.coups_dep ]
            replace_dict['dcoupoutfptypev2'] = ( '\n' if len(self.coups_dep) > 0 else '' ) + '\n'.join( dcoupoutfptypev2 )
            replace_dict['dcoupsetdpar2'] = replace_dict['dcoupsetdpar'].replace('fptype_sv','fptype').replace('cxtype_sv', 'cxtype')
            bsmindex = list( bsmparam_indep_real_used )
            replace_dict['dcoupsetdpar'] = '\n'.join(
                [ '        const fptype_sv %s = running_sv ? running_sv[irunning_%s] : fptype_sv( fptype_sv() + (fptype)bsmIndepParamPtr[%i] );'
                  % ( par, par, bsmindex.index( par ) ) for par in running_read ] + [ replace_dict['dcoupsetdpar'] ] )
            replace_dict['dcoupsetdpar2'] = '\n'.join(
                [ '        const fptype %s = running_sv ? running_sv[irunning_%s][i] : (fptype)bsmIndepParamPtr[%i];'
                  % ( par, par, bsmindex.index( par ) ) for par in running_read ] + [ replace_dict['dcoupsetdpar2'] ] )
            dcoupsetdcoup2 = [ '        const cxtype ' + line for line in dcoupassign ]
            dcoupsetdcoup2 += [ '        %sr_v[i] = cxreal( %s );\n        %si_v[i] = cximag( %s );'%(name,name,name,name) for name in self.coups_dep ]
            replace_dict['dcoupsetdcoup2'] = '\n'.join( dcoupsetdcoup2 )
            dcoupoutdcoup2 = [ '      out.%s = cxtype_v( %sr_v, %si_v );'%(name,name,name) for name in self.coups_dep ]
            replace_dict['dcoupoutdcoup2'] = '\n' + '\n'.join( dcoupoutdcoup2 )
            for par in bsmparam_indep_complex_used:
                identifier = re.compile(r'\b%s\b' % re.escape(par))
                for key in ('dcoupsetdpar', 'dcoupsetdpar2', 'dcoupsetdcoup', 'dcoupsetdcoup2'):
                    replace_dict[key] = identifier.sub('(cxtype)' + par, replace_dict[key])
        else:
            replace_dict['idcoup'] = '    // NB: there are no aS-dependent couplings in this physics process'
            replace_dict['dcoupdecl'] = '      // (none)'
            replace_dict['dcoupsetdpar'] = '        // (none)'
            replace_dict['dcoupsetdcoup'] = '        // (none)'
            replace_dict['dcoupaccessbuffer'] = ''
            replace_dict['dcoupkernelaccess'] = ''
            replace_dict['dcoupcompute'] = '    // NB: there are no aS-dependent couplings in this physics process'
            # Special handling in EFT for fptype=float using SIMD
            replace_dict['dcoupoutfptypev2'] = ''
            replace_dict['dcoupsetdpar2'] = '        // (none)'
            replace_dict['dcoupsetdcoup2'] = '        // (none)'
            replace_dict['dcoupoutdcoup2'] = ''
        # Special handling in EFT for fptype=float using SIMD
        nbsmparam_indep_all_used = len( bsmparam_indep_real_used ) + 2 * len( bsmparam_indep_complex_used )
        replace_dict['max_flavor'] = max((len(ids) for ids in self.model['merged_particles'].values()), default=1)
        replace_dict['bsmdefine'] = '#define MADMATRIX_NBSMINDEPPARAM_GT_0 1' if nbsmparam_indep_all_used > 0 else '#undef MADMATRIX_NBSMINDEPPARAM_GT_0'
        replace_dict['nbsmip'] = nbsmparam_indep_all_used # NB this is now done also for 'sm' processes (no check on model name, see PR #824)
        replace_dict['hasbsmip'] = '' if nbsmparam_indep_all_used > 0 else '//'
        # BSM params for aS-dependent couplings as fptype/cxtype
        replace_dict['eftspecial0'] = ''
        if len( bsmparam_indep_real_used ) + len( bsmparam_indep_complex_used ) == 0:
            replace_dict['eftspecial0'] = '\n      // No special handling of BSM parameters (no additional BSM parameters needed in constant memory)'
        for ipar, par in enumerate( bsmparam_indep_real_used ):
            if par not in running_read:
                replace_dict['eftspecial0'] += '\n      const fptype %s = bsmIndepParamPtr[%i];' % ( par, ipar )
        for ipar, par in enumerate( bsmparam_indep_complex_used ):
            ire = len( bsmparam_indep_real_used ) + 2 * ipar
            replace_dict['eftspecial0'] += '\n      const cxtype %s = cxtype( bsmIndepParamPtr[%i], bsmIndepParamPtr[%i] );' % ( par, ire, ire + 1 )
        replace_dict['fpmodel'] = 'fpmodel' if self.derivatives else 'double'
        replace_dict['to_double'] = '(double)' if self.derivatives else ''
        for key in ('derivative_methods', 'derivative_members', 'derivative_functions'):
            replace_dict[key] = getattr(self, key) if self.derivatives else ''
        replace_dict['derivative_reset'] = \
                '\n  m_param_derivatives.clear();' if self.derivatives else ''
        if self.derivatives:
            for key in ('independent_parameters', 'set_independent_parameters',
                        'set_independent_couplings'):
                replace_dict[key] = re.sub(r'\bdouble\b', 'fpmodel', replace_dict[key])
        replace_dict['fromg_running'] = ', const fptype_sv* running_sv' if running else ''
        replace_dict['g2coup_running'] = ',\n          const fptype running[] = nullptr' if running else ''
        replace_dict['running_arg'] = ', reinterpret_cast<const fptype_sv*>( running )' if running else ''
        file_h = self.read_template_file(self.param_template_h) % replace_dict
        file_cc = self.read_template_file(self.param_template_cc) % replace_dict
        return file_h, file_cc

    def write_parameter_class_files(self):
        # Rename Parameters_%(model_name).h/cc to Parameters.h/cc
        super().write_parameter_class_files()

        # compute the paths the legacy method wrote
        h_dir = os.path.join(self.dir_path, self.include_dir)
        cc_dir = os.path.join(self.dir_path, self.cc_file_dir)

        src_h = os.path.join(h_dir, "Parameters_%s.h" % self.model_name)
        src_cc = os.path.join(cc_dir, "Parameters_%s.cc" % self.model_name)

        dst_h = os.path.join(h_dir, "Parameters.h")
        dst_cc = os.path.join(cc_dir, "Parameters.cc")

        if os.path.exists(src_h):
            os.replace(src_h, dst_h)
        if os.path.exists(src_cc):
            os.replace(src_cc, dst_cc)

        logger.info("Rename files %s->%s, %s->%s" % (
            os.path.split(src_h)[-1], os.path.split(dst_h)[-1],
            os.path.split(src_cc)[-1], os.path.split(dst_cc)[-1]
        ))

    # AV - overload export_cpp.UFOModelConverterCPP method (improve formatting)
    def generate_parameters_class_files(self):
        ###file_h, file_cc = super().generate_parameters_class_files()
        file_h, file_cc = self.super_generate_parameters_class_files()
        file_h = file_h[:-1] # remove extra trailing '\n'
        file_cc = file_cc[:-1] # remove extra trailing '\n'
        # [NB: there is a minor bug in export_cpp.UFOModelConverterCPP.generate_parameters_class_files
        # ['independent_couplings' contains dependent parameters, 'dependent parameters' contains independent_couplings]
        # [This only affects the order in which they are printed out - which is now reversed in the templates]
        # [This has been reported as bug https://bugs.launchpad.net/mg5amcnlo/+bug/1959192]
        return file_h, file_cc

    # AV - replace export_cpp.UFOModelConverterCPP method (add explicit std namespace)
    def write_print_parameters(self, params):
        """Write out the lines of independent parameters"""
        # For each parameter, write name = expr;
        res_strings = []
        for param in params:
            res_strings.append('std::cout << std::setw( 20 ) << \"%s = \" << std::setiosflags( std::ios::scientific ) << std::setw( 10 ) << %s << std::endl;' % (param.name, param.name)) # AV
        if len(res_strings) == 0 : res_strings.append('// (none)')
        ##return '\n'.join(res_strings)
        return '\n  '.join(res_strings) # AV (why was this not necessary before?)

    # AV - replace export_cpp.UFOModelConverterCPP method (add debug printouts)
    # (This is where the loop over FFV functions takes place - I had a hard time to understand it)
    # (Note also that write_combined_cc seems to never be called for our eemumu and ggttgg examples)
    # The calling sequence is the following (understood via MG5_debug after forcing an error by renaming 'write')
    # - madgraph_interface.py 8369 in finalize => self._curr_exporter.convert_model(self._curr_model
    # - output.py 127 in convert_model => super().convert_model(model, wanted_lorentz, wanted_coupling)
    # - export_cpp.py 2503 in convert_model => model_builder.write_files()
    # - export_cpp.py 128 in write_files => self.write_aloha_routines()
    # - export_cpp.py 392 in write_aloha_routines => h_rout, cc_rout = abstracthelas.write(output_dir=None,
    # - create_aloha.py 97 in write => text = writer.write(mode=mode, **opt)
    #   [this is MadMatrixALOHAWriter.write which defaults to ALOHAWriterForCPP.write]
    #   [therein, cc_text comes from WriteALOHA.write, while h_text comes from get_h_text]
    def write_aloha_routines(self):
        """Generate the hel_amps_model.h and hel_amps_model.cc files, which
        have the complete set of generalized Helas routines for the model"""
        import aloha.create_aloha as create_aloha
        if not os.path.isdir(os.path.join(self.dir_path, self.include_dir)):
            os.makedirs(os.path.join(self.dir_path, self.include_dir))
        if not os.path.isdir(os.path.join(self.dir_path, self.cc_file_dir)):
            os.makedirs(os.path.join(self.dir_path, self.cc_file_dir))
        # helamps_suffix: the header of the other gauge of an output whose
        # processes are in two gauges (HelAmps_sm_fd.h, see below)
        suffix = getattr(self, 'helamps_suffix', '')
        model_h_file = os.path.join(self.dir_path, self.include_dir,
                                    'HelAmps_%s%s.h' % (self.model_name, suffix))
        model_cc_file = os.path.join(self.dir_path, self.cc_file_dir,
                                     'HelAmps_%s.%s' % (self.model_name, self.cc_ext))
        replace_dict = {}
        replace_dict['output_name'] = self.output_name
        replace_dict['info_lines'] = self.get_mg5_info_lines()
        replace_dict['namespace'] = self.namespace
        replace_dict['model_name'] = self.model_name
        # Read in the template .h and .cc files, stripped of compiler commands and namespaces
        template_h_files = self.read_aloha_template_files(ext = 'h')
        template_cc_files = self.read_aloha_template_files(ext = 'cc')
        if(fd_gauge):
            aloha_model = create_aloha.AbstractALOHAModel.from_model(self.model, explicit_combine=False)
        else:
            aloha_model = create_aloha.AbstractALOHAModel.from_model(self.model, explicit_combine=True)
        self.aloha_writer.propagator_params = custom_propagator_parameters(aloha_model.model)
        aloha_model.add_Lorentz_object(self.model.get('lorentz'))
        if self.wanted_lorentz:
            aloha_model.compute_subset(self.wanted_lorentz)
        else:
            aloha_model.compute_all(save=False, custom_propa=True)
        for abstracthelas in dict(aloha_model).values():
            # print(type(abstracthelas), abstracthelas.name) # AV this is the loop on FFV functions
            h_rout, cc_rout = abstracthelas.write(output_dir=None, language=self.aloha_writer, mode='no_include')
            template_h_files.append(h_rout)
            template_cc_files.append(cc_rout)
        replace_dict['function_declarations'] = '\n'.join(template_h_files)
        replace_dict['function_definitions'] = '\n'.join(template_cc_files)
        replace_dict['nwave'] = 4
        if (fd_gauge): replace_dict['nwave'] += 1
        file_h = self.read_template_file(self.aloha_template_h) % replace_dict
        file_cc = self.read_template_file(self.aloha_template_cc) % replace_dict
        file_cc = strip_banner(file_cc, banner_mark = "!") # skip first 9 lines in cpp_hel_amps_cc.inc (copyright including ALOHA)
        # Write the HelAmps_sm.h and HelAmps_sm.cc files
        ###MadMatrixwriters.CPPWriter(model_h_file).writelines(file_h)
        ###MadMatrixwriters.CPPWriter(model_cc_file).writelines(file_cc)
        ###logger.info('Created files %s and %s in directory' \
        ###            % (os.path.split(model_h_file)[-1],
        ###               os.path.split(model_cc_file)[-1]))
        ###logger.info('%s and %s' % \
        ###            (os.path.split(model_h_file)[0],
        ###             os.path.split(model_cc_file)[0]))
        # Write only the HelAmps_sm.h file
        file_h_lines = file_h.split('\n')
        file_h = '\n'.join( file_h_lines[:-3]) # skip the trailing '//---'
        file_h += file_cc # append the contents of HelAmps_sm.cc directly to HelAmps_sm.h!
        file_h = file_h[:-1] # skip the trailing empty line
        if suffix:
            # its own include guard, and its own namespace inside madmatrix:
            # the routines and ALOHAOBJ differ from those of the session
            # gauge under the same names, and both end up in one process
            name = 'HelAmps_%s' % self.model_name
            file_h = file_h.replace('%s_H' % name, '%s%s_H' % (name, suffix))
            file_h = file_h.replace('namespace madmatrix\n{',
                'namespace madmatrix\n{\ninline namespace gauge%s\n{' % suffix, 1)
            head, sep, tail = file_h.rpartition('} // end namespace')
            file_h = head + '} // end inline namespace gauge%s\n' % suffix + \
                     sep + tail
        writers.CPPWriter(model_h_file).writelines(file_h, formatting=False)
        logger.info('Created file %s in directory %s' \
                    % (os.path.split(model_h_file)[-1], os.path.split(model_h_file)[0] ) )

    def is_event_dependent(self, key):
        # also those depending on the parameters that running.py evolves
        # (backend/common/RunningEvolution.h)
        return self.model.depends_on_scale(key)

    def prepare_couplings(self, wanted_couplings = []):
        super().prepare_couplings(wanted_couplings)
        # the two lines below fix #748, i.e. they re-order the dictionary keys following the order in wanted_couplings

        def all_str(wanted_couplings):
            str_repr = []
            for coup in wanted_couplings:
                if isinstance(coup, base_objects.FLV_Coupling):
                    str_repr.append(coup.name)
                else:
                    str_repr.append(coup)
            return str_repr

        running_wanted_couplings = [value for value in all_str(wanted_couplings) if value in self.coups_dep]
        ordered_dict = [(k, self.coups_dep[k]) for k in running_wanted_couplings]
        self.coups_dep = dict((x, y) for x, y in ordered_dict)
        # The members of a flavored coupling evaluated event by event that do
        # not depend on the event scale themselves get an event-by-event copy,
        # which its flavor table points to (edit_processtables)
        independent = dict((coup.name, coup) for coup in self.coups_indep)
        for flv_coup in wanted_couplings:
            if not isinstance(flv_coup, base_objects.FLV_Coupling):
                continue
            for name in flavor_member_copies(self.model, flv_coup):
                copy = FLAVOR_MEMBER_COPY + name
                if copy in self.coups_dep:
                    continue
                # coups_indep holds 'name = <C++ expression>;'
                expr = independent[name].expr
                assert expr.startswith(name + ' = '), expr
                self.coups_dep[copy] = base_objects.ModelVariable(
                    copy, copy + expr[len(name):], 'complex', independent[name].depend)
        # Append HELAS inputs after the vertex couplings, preserving their indices.
        # Reuse the complex per-event coupling buffer for both real and complex
        # parameters; callers extract the real part for a real UFO parameter.
        parameters = running_propagator_parameters(self.model)
        self.aloha_writer = type('ProcessALOHAWriter', (type(self).aloha_writer,), {
            'dependent_params': frozenset(p.name for p in self.params_dep) | {'aS'},
            'model_parameter_types': {p.name: p.type for values in self.model['parameters'].values()
                                      for p in values},
            'propagator_parameters': parameters})
        tags = {tag for _, tags, _ in self.wanted_lorentz for tag in tags} \
               if self.wanted_lorentz else set(parameters)
        needed = {p.name for tag in tags for _, p in parameters.get(tag, ())}
        for name in sorted(needed):
            buffer_name = 'HP_' + name
            self.coups_dep[buffer_name] = base_objects.ModelVariable(
                buffer_name, '%s = %s;' % (buffer_name, name), 'complex', ('aS',))

        # Loop-capable UFO models place every alpha_s-dependent UV/R2 helper in
        # the same dependency bucket as ordinary tree couplings. The generic
        # converter historically emitted every parameter in that bucket even
        # when ``wanted_couplings`` selected only (say) GC_5 = i*G. Apart from
        # bloating a tree library, loop-only helpers use functions such as COND
        # and reglog which are intentionally absent from MadMatrix device code.
        # Retain the transitive parameter closure of the selected couplings.
        # Always keep the parameters up to and including G (mdl_sqrt__aS, G):
        # super_generate_parameters_class_files writes those as comments and
        # only writes the later parameters for real once it has reached G.
        # Without G, every running parameter (e.g. one read only by a running
        # propagator, b b~ > h > ta+ ta-) would be commented out.
        if wanted_couplings:
            expressions = [coupling.expr
                           for coupling in self.coups_dep.values()]
            names = [parameter.name for parameter in self.params_dep]
            selected = set(names[:names.index('G') + 1]) if 'G' in names else set()
            changed = True
            while changed:
                changed = False
                text = '\n'.join(expressions)
                for parameter in self.params_dep:
                    if parameter.name in selected:
                        continue
                    if re.search(r'(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])' %
                                 re.escape(parameter.name), text):
                        selected.add(parameter.name)
                        expressions.append(parameter.expr)
                        changed = True
            self.params_dep = [parameter for parameter in self.params_dep
                               if parameter.name in selected]
            used = self.used_independent_parameters()
            self.params_indep = [parameter for parameter in self.params_indep
                                 if parameter.name in used]

    def used_independent_parameters(self):
        """The names of the aS-independent parameters to write: those of the
        param card, which are set and read by name at run time, and those that
        the couplings, the aS-dependent parameters, the masses, the widths, the
        custom propagators and the terms of running.py need, directly or through
        one another.

        The others would only be computed for nothing, and break the build when
        they call a UFO function that the generated code does not define: a
        model with EW loops computes counterterms here with recms, reglog or
        grreglog, which no tree-level amplitude reads."""
        identifier = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
        by_name = dict((param.name, param) for param in self.params_indep)
        # the electric charge that UMAMI_IN_G_EW is relative to (ew_reference)
        todo = [name for name in by_name if name.lower() in ('aewm1', 'mdl_ee')]
        todo += self.params_ext_names
        for param in (self.coups_indep + list(self.coups_dep.values()) +
                      self.params_dep):
            todo += identifier.findall(param.expr)
        todo += running_term_parameters(self.model, list(self.coups_dep))
        propagators = set()
        for particle in self.model['particles']:
            mass = particle.get('mass')
            # CMASS_*: the complex-mass scheme (Model.change_mass_to_complex_scheme)
            todo += [mass, 'CMASS_' + mass, particle.get('width')]
            if isinstance(particle.get('propagator'), str) and particle.get('propagator'):
                propagators.add(particle.get('propagator'))
        if propagators:
            from aloha.create_aloha import AbstractALOHAModel
            ufo = AbstractALOHAModel.from_model(self.model).model
            parameters = custom_propagator_parameters(ufo)
            todo += [model_parameter_name(name) for propagator in propagators
                     for name in parameters.get(propagator, [])]
        used = set()
        while todo:
            name = todo.pop()
            if name in used or name not in by_name:
                continue
            used.add(name)
            todo += identifier.findall(by_name[name].expr)
        return used

    def get_mg5_info_lines(self):
        return super().get_mg5_info_lines().replace('# ', '//')

#------------------------------------------------------------------------------------

import madgraph.iolibs.files as files
import madgraph.various.misc as misc
import madgraph.iolibs.export_v4 as export_v4
import madgraph.core.base_objects as base_objects
# AV - define a custom OneProcessExporter
# (NB: enable this via ProcessExporterMadMatrix.oneprocessclass in output.py)
# (NB: use this directly also in MadMatrixUFOModelConverter.read_template_file)
# (NB: use this directly also in MadMatrixGPUFOHelasCallWriter.super_get_matrix_element_calls)
class OneProcessExporterMadMatrix(export_mg7.OneProcessExporterMG7):
    # Class structure information
    #  - object
    #  - OneProcessExporterCPP(object) [in madgraph/iolibs/export_cpp.py]
    #  - OneProcessExporterMG7(OneProcessExporterCPP) [in madgraph/iolibs/export_mg7.py]
    #  - OneProcessExporterMadMatrix(OneProcessExporterCPP)
    #      This class

    # AV - change defaults from export_cpp.OneProcessExporterCPP
    cc_ext = 'cc' # create CPPProcess.cc
    process_dir = '.'
    include_dir = '.'
    _template_path = pjoin(_file_path, "aloha", "template_files") # this one is used specifying classpath in read_template_file
    template_path = pjoin(_file_path, "madgraph", "iolibs", "template_files")
    process_template_h = pjoin('madmatrix', 'process_h.inc')
    process_template_cc = pjoin('madmatrix', 'process_cc.inc')
    process_class_template = pjoin('madmatrix', 'process_class.inc')
    process_definition_template = pjoin('madmatrix', 'process_function_definitions.inc')
    process_wavefunction_template = pjoin('madmatrix', 'cpp_process_wavefunctions.inc')
    # Below this many colors the SYMM call is not worth setting up and the
    # scalar sum wins (see cpp_blas_wanted_for)
    blas_min_ncolor = 100
    support_multichannel = False
    multichannel_var = ',fptype& multi_chanel_num, fptype& multi_chanel_denom'
    imaginary_unit = "cxtype_amp(0,1)"

    # Build rules (in SubProcesses/) that this P* directory links as its 'makefile'
    p_makefile = 'madmatrix.mk'

    # Whether the library evolves the parameters that running.py evolves to the
    # extra scale of each event (edit_runningblocks), which it then requires as
    # UMAMI_IN_G_STRONG_EXTRA_SCALE: only for the callers that give it (the NLO
    # real bridge, and those of a standalone output). Otherwise they keep their
    # param card values, as madspace evaluates the libraries of an mg7 output.
    evolves_running = False

    # AV - overload export_cpp.OneProcessExporterCPP constructor (rename gCPPProcess to CPPProcess)
    def __init__(self, *args, **kwargs):
        ###misc.sprint('Entering OneProcessExporterMadMatrix.__init__')
        physical_flavor_indices = kwargs.pop('physical_flavor_indices', False)
        self.nlo_real_order_blocks = kwargs.pop('nlo_real_order_blocks', False)
        self.evolves_running = kwargs.pop('evolves_running', self.evolves_running)
        # The library of an NLO Born (madmatrix/nlo_born.py): the text of its
        # NloBornData.h, None for any other library
        self.nlo_born_data = kwargs.pop('nlo_born_data', None)
        # The same for EWSudakovData.h (madmatrix/nlo_ewsudakov.py), of an NLO Born
        # with the EW Sudakov approximation of its corrections
        self.nlo_ewsudakov_data = kwargs.pop('nlo_ewsudakov_data', None)
        # Whether the process is compiled into the library of another one, whose
        # directory holds the one of this process (backend/common/EWSudakovUnit.cc)
        self.library_unit = kwargs.pop('library_unit', False)
        super().__init__(*args, **kwargs)
        self.physical_flavor_indices = physical_flavor_indices
        if physical_flavor_indices:
            # Ordinary MG7 groups physically distinct rows which have the same
            # generated coupling class behind one runtime flavour index. FKS
            # already owns a one-based physical local index and its adapter ABI
            # requires the exact 1 -> 0 conversion, so expose every physical row
            # as one singleton runtime group for NLO real libraries.
            physical_flavors, physical_pdgs = \
                self.matrix_element.get_external_flavors(return_pdgs=True)
            self.all_flavors = [[flavor] for flavor in physical_flavors]
            self.all_flavors_pdgs = [[pdgs] for pdgs in physical_pdgs]
            self.set_flavor_indices()
            self.set_active_flavors()
            self.set_channels_colors_map()
        self.process_class = 'CPPProcess'
        ###if self.in_madevent_mode: proc_id = kwargs['prefix']+1 # madevent+madmatrix (NB: HERE SELF.IN_MADEVENT_MODE DOES NOT WORK!)
        if 'prefix' in kwargs: proc_id = kwargs['prefix']+1 # madevent+madmatrix (ime+1 from ProcessExporterFortranMEGroup.generate_subprocess_directory)
        else: proc_id = 0 # standalone
        ###misc.sprint(proc_id)
        self.proc_id = proc_id

    # AV - overload export_cpp.OneProcessExporterCPP method (indent comments in process_lines)
    def get_process_class_definitions(self, write=True):
        replace_dict = super().get_process_class_definitions(write=False)
        replace_dict['fpmodel'] = self.fpmodel
        replace_dict['process_lines'] = replace_dict['process_lines'].replace('\n','\n  ')
        # ncolor_flow sits next to ncolor in the class, so it has to be known
        # here as well as in get_process_function_definitions
        self.set_color_flow_lines_cpp(self.matrix_elements[0], replace_dict)
        ###misc.sprint( replace_dict['nwavefuncs'] ) # NB: this (from export_cpp) is the WRONG value of nwf, e.g. 6 for gg_tt (#644)
        ###misc.sprint( self.matrix_elements[0].get_number_of_wavefunctions() ) # NB: this is a different WRONG value of nwf, e.g. 7 for gg_tt (#644)
        ###replace_dict['nwavefunc'] = self.matrix_elements[0].get_number_of_wavefunctions() # how do I get HERE the right value of nwf, e.g. 5 for gg_tt?
        nexternal, nincoming = self.matrix_elements[0].get_nexternal_ninitial()
        replace_dict['nincoming'] = nincoming
        replace_dict['noutcoming'] = nexternal - nincoming
        replace_dict['nbhel'] = self.matrix_elements[0].get_helicity_combinations() # number of helicity combinations
        replace_dict['ndiagrams'] = len(self.matrix_elements[0].get('diagrams')) # AV FIXME #910: elsewhere matrix_element.get('diagrams') and max(config[0]...
        replace_dict['nmaxflavor'] = len(self.runtime_flavor_groups()) # number of flavor combinations
        # Only written when the jamps are actually split, so that a process
        # without squared split orders keeps the header it always had
        replace_dict['split_order_constants'] = '' if not self.split_orders_active() else (
            '\n    // Squared split orders (see ProcessData.h, and color_sum_cpu_splitorders'
            '\n    // in backend/<variant>/color_sum.cc for how the jamps are paired)'
            '\n    static constexpr int nampso = ProcessData::nampso;'
            '\n    static constexpr int njampso = ProcessData::njampso; // the jamps of every amplitude order, end to end'
            '\n    static constexpr int nsqampso = ProcessData::nsqampso;')
        replace_dict['nwave'] = 4
        if (fd_gauge): replace_dict['nwave'] += 1

        replace_dict['namp'] = len(self.amplitudes.get_all_amplitudes())
        replace_dict['model'] = self.model_name
        
        replace_dict['sizew'] = self.matrix_elements[0].get_number_of_wavefunctions()
        replace_dict['nexternal'], _ = self.matrix_elements[0].get_nexternal_ninitial()
        replace_dict['ncomb'] = len([x for x in self.matrix_elements[0].get_helicity_matrix()])
        
        if( write ): # ZW: added dict return for uses in child exporters. Default argument is True so no need to modify other calls to this function
            file = self.read_template_file(self.process_class_template) % replace_dict 
            file = strip_banner(file, banner_mark = "!") # skip first 8 lines in process_class.inc (copyright)
            return file
        else:
            return replace_dict

    # AV - replace export_cpp.OneProcessExporterCPP method (fix CPPProcess.cc)
    # backend_separation: cIPD/cIPC/cIPF/bsmIndepParam storage now lives in
    # backend/{cpu,simd,gpu}/SigmaKin.cc. This method still computes the local
    # tIPD/tIPC/tIPF assignment text (genuinely process-specific: which SM
    # parameters/couplings this process uses), but ends each with a call to
    # the corresponding backend setter instead of a storage-declaration
    # variant + direct memcpy/gpuMemcpyToSymbol.
    def get_process_function_definitions(self, write=True):
        """The complete class definition for the process"""
        replace_dict = super().get_process_function_definitions(write=False) # defines replace_dict['initProc_lines']
        replace_dict['fpmodel'] = self.fpmodel
        # Cached for edit_processtables(): calculate_jamps' jampTmp_sv shared
        # sub-expression scratch is backend-owned storage now, sized from this
        # process-specific count (ProcessTables::nb_tmp_jamp) rather than
        # hardcoded per-process like the rest of calculate_jamps.
        self._nb_tmp_jamp = getattr(self.helas_call_writer, 'nb_tmp_jamp', 0)
        replace_dict['refreshExternalMasses_lines'] = \
                               self.get_refresh_external_masses_lines(self.matrix_elements[0])
        replace_dict['nparams'] = len(self.params2order)
        replace_dict['coupling_list'] = ' '
        replace_dict['hel_amps_cc'] = '#include \"HelAmps_%s.cc\"' % self.model_name # AV
        coupling = [''] * len(self.couplings2order)
        params = [''] * len(self.params2order)
        flv_couplings = [''] * len(self.couporderflv)
        for coup, pos in self.couplings2order.items():
            coupling[pos] = coup
        for para, pos in self.params2order.items():
            params[pos] = para
        coupling_indep = [] # AV keep only the alphas-independent couplings #434
        for coup in coupling:
            keep = True
            # Use the same implementation as in MadMatrixUFOModelConverter.is_event_dependent (assume self.model is the same)
            for key, coup_list in self.model['couplings'].items():
                if self.model.depends_on_scale(key) and coup in coup_list: keep = False
            if keep: coupling_indep.append( coup ) # AV only indep!
        replace_dict['ncouplings'] = len(coupling_indep) # AV only indep!

        # dependent (running-alphas, event-by-event) flavor couplings -> for ProcessTables.h (Step 3).
        flv_couplings_dep = [''] * len(self.couporderflv_dep)
        for flv_coup, pos in self.couporderflv_dep.items():
            flv_couplings_dep[pos] = flv_coup

        # Cache counts for edit_processdata()/edit_processtables(), which run
        # after generate_process_files() has populated couplings2order etc.
        self._nipc = len(coupling_indep)
        self._nipd = len(params)
        self._nipf = len(flv_couplings)
        self._ndpf = len(flv_couplings_dep)

        if len(coupling_indep) > 0:
            replace_dict['cipcassign'] = ('static constexpr cxtype Parameters::* const cIPC_members[nIPC] = {\n'
                                           '      &Parameters::' + ',\n      &Parameters::'.join(coupling_indep) + '\n'
                                           '    };\n'
                                           '    cxtype tIPC[nIPC];\n'
                                           '    gatherCxtype( m_pars.get(), cIPC_members, tIPC );\n'
                                           '    setIndependentCouplings( tIPC );')
        else:
            replace_dict['cipcassign'] = '//const cxtype tIPC[0] = { ... }; // nIPC=0'

        if any(p.endswith(IMAG_SLOT) for p in params):
            # complex-mass scheme: a complex mass fills two slots of the real
            # cIPD (see format_coupling), which a table of pointers to double
            # members cannot express
            def slot(param, prefix):
                if param.endswith(IMAG_SLOT):
                    return '(fptype_denom)%s%s.imag()' % (prefix, param[:-len(IMAG_SLOT)])
                if param + IMAG_SLOT in params:
                    return '(fptype_denom)%s%s.real()' % (prefix, param)
                return '(fptype_denom)%s%s' % (prefix, param)
            replace_dict['cipdassign'] = 'const fptype_denom tIPD[nIPD] = { %s };\n    setIndependentParams( tIPD );' \
                                         % ', '.join(slot(p, 'm_pars->') for p in params)
        elif len(params) > 0:
            replace_dict['cipdassign'] = ('static constexpr ' + self.fpmodel + ' Parameters::* const cIPD_members[nIPD] = {\n'
                                           '      &Parameters::' + ',\n      &Parameters::'.join(params) + '\n'
                                           '    };\n'
                                           '    fptype_denom tIPD[nIPD];\n'
                                           '    gatherFptype( m_pars.get(), cIPD_members, tIPD );\n'
                                           '    setIndependentParams( tIPD );')
        else:
            replace_dict['cipdassign'] = '//const fptype tIPD[0] = { ... }; // nIPD=0'

        # flavor couplings
        for flv_coup, pos in self.couporderflv.items():
            flv_couplings[pos] = flv_coup
        if len(flv_couplings):
            nMF = max(len(ids) for ids in self.model['merged_particles'].values())
            # we have 3 arrays: all partner1/partner2/value arrays combined
            replace_dict['cipfassign'] = """int tIPF_partner1[nMF * nIPF];
    int tIPF_partner2[nMF * nIPF];
    cxtype tIPF_value[nMF * nIPF];
    const FLV_COUPLING tFLV[nIPF] = { m_pars->%s };
    for (int i = 0; i < nIPF; ++i) {
      memcpy( tIPF_partner1 + i * nMF, tFLV[i].partner1, nMF * sizeof( int ) );
      memcpy( tIPF_partner2 + i * nMF, tFLV[i].partner2, nMF * sizeof( int ) );
      for (int j = 0; j < nMF; ++j)
        tIPF_value[i * nMF + j] = tFLV[i].value[j] ? *tFLV[i].value[j] : cxtype{}; // guard from null pointers
    }
    setFlavorCouplings( tIPF_partner1, tIPF_partner2, tIPF_value );""" % ( ', m_pars->'.join(flv_couplings) )
        else:
            replace_dict['cipfassign'] = ''

        # mdl_bsmIndepParam only exists as a symbol at all when the model has
        # BSM params (see MADMATRIX_NBSMINDEPPARAM_GT_0, PR #625) - this is a
        # pre-existing macro, not new, and must stay a #ifdef (not a runtime
        # check) since the symbol itself may not exist to name-lookup.
        replace_dict['bsmassign'] = '''#ifdef MADMATRIX_NBSMINDEPPARAM_GT_0
    if( Parameters::nBsmIndepParam > 0 ) setBsmIndepParam( m_pars->mdl_bsmIndepParam, Parameters::nBsmIndepParam );
#endif'''

        # Crossed CPPProcess::flavorPDG (the plain table lookup when crossing
        # is off). See get_madmatrix_crossing_tables.
        replace_dict['flavorpdg_body'] = \
            self.get_madmatrix_crossing_tables(self.matrix_elements[0])['flavorpdg_body']

        # ncolor_flow is set by set_color_flow_lines_cpp in
        # get_process_class_definitions (process_class.inc), and the color flow
        # lines go to ColorFlows.inc (edit_colorflows); the broken-symmetry data
        # broken_symmetry_factor reads is in ProcessTables.h (edit_processtables).

        file = self.read_template_file(self.process_definition_template) % replace_dict # HACK! ignore write=False case
        if len(params) == 0: # remove cIPD from OpenMP pragma (issue #349)
            file_lines = file.split('\n')
            file_lines = [l.replace('cIPC, cIPD','cIPC') for l in file_lines] # remove cIPD from OpenMP pragma
            file = '\n'.join( file_lines )
        file = strip_banner(file, banner_mark = "!") # skip first 8 lines in process_function_definitions.inc (copyright)
        return file

    # backend_separation: sigmaKin and everything it calls are backend-owned
    # (backend/<variant>/SigmaKin.cc), so there is no sigmaKin text to render
    # into CPPProcess.cc any more; export_cpp still asks for it.
    def get_sigmaKin_lines(self, color_amplitudes, write=True):
        """Nothing process-specific left to write for sigmaKin (see above)."""
        if self.include_multi_channel and not self.support_multichannel:
            raise Exception("This standalone format does not support madevent interface")
        return ('', {}) if write else {}

    #===========================================================================
    # helicity recycling (--hel_recycling)
    #===========================================================================
    # A wavefunction only depends on the helicities of the external legs it
    # descends from, so every helicity row that agrees on those legs can share
    # it. calculate_jamps rebuilds everything once per row; the recycled build
    # (calculate_all_jamps in backend/{cpu,simd}/SigmaKin.cc) makes each
    # wavefunction once per COPY, skips the amplitudes that vanish at a row and
    # folds the others into per-row tables. The unfolding is madevent's own
    # hel_recycle, through its C++ dialect.
    #
    # Two passes. At generation, the calls are written once more in the form the
    # recycler reads (hr_orig_calls) and the ordinary ones carry a probe hook.
    # Once the directory is buildable, the standalone exporter's finalize builds a
    # probe (BACKEND=scalar FPTYPE=d -DMG_HR_PROBE), which prints the good
    # helicities and, per helicity, the amplitudes that are only a cancellation
    # zero; write_recycled then runs the recycler for those and writes
    # HelRecycling.inc / HelRecyclingCalls.inc, whose presence is what switches
    # SigmaKin.cc over. Any failure leaves the ordinary code in place.
    _hr_warmups = []
    HR_CALLS_MARK = '//HR_CALLS'

    # One function holding the whole unrolled block is what makes a big process
    # unbuildable: the compiler's per-function cost is superlinear, so the
    # recycled block of g g > g g g g in one body takes longer to compile than any
    # build should. It is cut into ordinary functions of about this many
    # statements that calculate_all_jamps calls in order (the fix the fortran
    # recycler applies too); --hel_recycling_chunk=<n> overrides it, 0 keeps the
    # block in one piece. Below HR_INLINE_MAX statements it stays inline: the
    # chunks cost about 9% at run time (g g > g g g: 239k -> 218k events/s, the
    # same with 8 chunks or 38), while its 8148 statements build in 6 s inline.
    # Above, chunks of 200 build fastest for the same run time (g g > g g g g,
    # 136510 statements: 29 s, 52 s and 76 s with chunks of 200, 1000 and 3000
    # for the same run time, against 808 s inline for a run 13% faster).
    HR_CHUNK_STMTS = 200
    HR_INLINE_MAX = 15000
    # The chunks are written into translation units of about this many
    # statements (HelRecyclingChunks_<k>.cc), which the build compiles in
    # parallel: in one SigmaKin.cc, g g > t t~ g g g (2.8M statements) is a
    # single compiler process for the best part of an hour.
    HR_FILE_STMTS = 20000
    # What the recycled calls read of calculate_all_jamps and of SigmaKin.cc: the
    # chunks live in translation units of their own, so the run-time tables of
    # SigmaKin.cc (cIPD, cFlavors, cBWCUTOFF) are passed along too.
    HR_CHUNK_STATE = [
        ('const fptype_momenta* momenta', 'momenta'),
        ('const fptype* const* COUPs', 'COUPs'),
        ('const unsigned int iflavor', 'iflavor'),
        ('ALOHAOBJ* aloha_obj', 'aloha_obj'),
        ('cxtype_amp_sv* amp_sv', 'amp_sv'),
        ('fptype_amp* amp_fp', 'amp_fp'),
        ('ALOHAOBJ& _p1n', '_p1n'),
        ('cxtype_amp_sv* jampAll_sv', 'jampAll_sv'),
        ('cxtype_amp_sv* jampTmpAll_sv', 'jampTmpAll_sv'),
        ('cxtype_amp_sv* ampAll_sv', 'ampAll_sv'),
        ('fptype_amp_sv* numAll_sv', 'numAll_sv'),
        ('const int iParity', 'iParity'),
        ('const bool storeChannelWeights', 'storeChannelWeights'),
        ('const FLV_COUPLING_ARRAY<nIPF, nMF>& flvCOUPs', 'flvCOUPs'),
        # (CDPF_ACCESS is HostAccessCouplings on the CPU, see calculate_jamps)
        ('const FLV_COUPLING_ARRAY<nDPF, nMF, HostAccessCouplings::flv_stride>&'
         ' flvCOUPs_dep', 'flvCOUPs_dep'),
        ('const fptype_denom* cIPD', 'cIPD'),
        ('const short ( *cFlavors )[npar]', 'cFlavors'),
        ('const fptype cBWCUTOFF', 'cBWCUTOFF'),
    ]
    # hidden: every P* library has its own hr_unit_<k>, which must never bind
    # to another one's; noinline: one call per unit is the point
    HR_CHUNK_ATTR = '__attribute__( ( noinline, visibility( "hidden" ) ) )'
    HR_CHUNK_FILE = 'HelRecyclingChunks_%d.cc'
    HR_CHUNK_USING = (
        '    using M_ACCESS [[maybe_unused]] = HostAccessMomenta;\n'
        '    using W_ACCESS [[maybe_unused]] = HostAccessWavefunctions;\n'
        '    using A_ACCESS [[maybe_unused]] = HostAccessAmplitudes;\n'
        '    using CD_ACCESS [[maybe_unused]] = HostAccessCouplings;\n'
        '    using CI_ACCESS [[maybe_unused]] = HostAccessCouplingsFixed;\n'
        '    using CDPF_ACCESS [[maybe_unused]] = HostAccessCouplings;\n'
        '    using F_ACCESS [[maybe_unused]] = HostAccessIflavorVec;\n')

    # With crossing, the recycled calls also read the per-lane permuted momenta
    # and NSF signs of the crossing preamble (see crossing_preamble_recycled)
    HR_CHUNK_STATE_CROSSING = [
        ('const fptype_momenta* xmom', 'xmom'),
        ('const fptype_sv* icsign', 'icsign'),
    ]

    def hr_chunk_state(self):
        """The (declaration, name) pairs a recycled chunk function takes."""
        if getattr(self, 'use_crossing', False):
            return self.HR_CHUNK_STATE + self.HR_CHUNK_STATE_CROSSING
        return self.HR_CHUNK_STATE

    # Above this many statements of code (hr_count_statements: the tables of
    # the tabulated P1N groups do not count) the recycled block is declined and
    # the directory keeps the plain code. Recycling makes each wavefunction once
    # per copy instead of once per row, so it executes fewer instructions, but
    # as ONE straight run of code per event page, where the plain build loops
    # over the rows through the same few hundred kB. Once that run no longer
    # fits in the caches, every page fetches it from memory again and the
    # instructions per cycle collapse. Measured on an Apple M5 Pro (16 MB L2),
    # check_sa simd_128, recycled over plain, with the amplitudes as
    # straight-line code: 1.4x-2.2x up to 183k statements (6 MB of code),
    # 0.47x at 610k (22 MB), 0.31x at 1.29M (48 MB, g g > t t~ g g g, IPC 0.73
    # against 5.1). The tables (--hel_recycling_tables, on by default) take
    # g g > t t~ g g g down to ~100k statements of code, 3.4 MB, and 1.7x
    # faster than plain; the limit is for what is still bigger than that.
    # --hel_recycling_max=<n> overrides it, 0 for no limit.
    HR_MAX_STMTS = 300000

    def hel_recycling_max_stmts(self):
        """Statements above which the recycled block is declined (0: never),
        from --hel_recycling_max if given."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        if 'hel_recycling_max' in options:
            try:
                return int(options['hel_recycling_max'])
            except (TypeError, ValueError):
                logger.warning('--hel_recycling_max must be an integer; '
                               'using the default')
        return self.HR_MAX_STMTS

    def hel_recycling_tables(self):
        """--hel_recycling_tables: write the P1N groups of the recycled block as
        tables (default) or as straight-line code (see CppDialect._p1n_table)."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        return str(options.get('hel_recycling_tables', True)).lower() \
                                            not in ('false', '0', 'no')

    @staticmethod
    def hr_count_statements(calls):
        """Statements of code in a recycled call block: the lines hr_chunk_calls
        counts, but for the tables of the tabulated P1N groups, which are data
        and not code (see HelRecyclingTables.h)."""
        return sum(1 for line in calls.split('\n')
                   if line.split('//')[0].strip()
                   and not line.lstrip().startswith('static constexpr'))
    def hel_recycling_chunk_size(self, nstmt):
        """Statements per chunk for a block of `nstmt` statements (0: inline),
        from --hel_recycling_chunk if given."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        return self.hr_chunk_size(options.get('hel_recycling_chunk'), nstmt)

    @classmethod
    def hr_chunk_size(cls, option, nstmt):
        """hel_recycling_chunk_size for the value of --hel_recycling_chunk
        (None: not given)."""
        if option is not None:
            try:
                return int(option)
            except (TypeError, ValueError):
                logger.warning('--hel_recycling_chunk must be an integer; '
                               'using the default')
        return cls.HR_CHUNK_STMTS if nstmt > cls.HR_INLINE_MAX else 0

    @staticmethod
    def hr_split_statements(lines, per_chunk):
        """Cut the calls into groups of about `per_chunk` statements.

        A cut may only fall where nothing is open. Brace depth is not enough to
        say that: `if( storeChannelWeights )` leaves the depth at zero and its
        body opens on the NEXT line, so a cut after it would hand the body to
        another function. The line has to have finished a statement too -- ended
        with a ';' or a '}'."""
        chunks, current, depth, count = [], [], 0, 0
        for line in lines:
            current.append(line)
            code = line.split('//')[0].rstrip()
            depth += code.count('{') - code.count('}')
            if code.strip():
                count += 1
            complete = code.endswith(';') or code.endswith('}')
            if depth == 0 and complete and count >= per_chunk:
                chunks.append(current)
                current, count = [], 0
        if current:
            chunks.append(current)
        return chunks

    def hr_chunk_calls(self, calls):
        """(declarations, translation units, calls) for the recycled call block,
        or ('', [], calls) when it is small enough to stay inline.

        Each unit holds its chunks (static, hr_chunk_<i>) and one function,
        hr_unit_<k>, that calls them in order: calculate_all_jamps calls the
        units, so that its own body stays a handful of calls -- with one call
        per chunk (10570 for g g > t t~ g g g), SigmaKin.cc alone took longer
        to build than all the chunks together."""
        return self.hr_chunk_calls_sized(self, calls, self.hel_recycling_chunk_size,
                                         self.hr_chunk_state())

    @staticmethod
    def hr_chunk_calls_sized(owner, calls, chunk_size, state):
        """hr_chunk_calls, with chunk_size(nstmt) the statements per chunk and
        state the (declaration, name) pairs a chunk takes (hr_chunk_state);
        owner (the exporter, or its class) has the HR_* settings."""
        lines = calls.rstrip('\n').split('\n')
        nstmt = sum(1 for line in lines if line.split('//')[0].strip())
        per_chunk = chunk_size(nstmt)
        if per_chunk <= 0 or nstmt <= per_chunk:
            return '', [], calls
        params = ',\n              '.join('[[maybe_unused]] ' + decl
                                          for decl, _ in state)
        # the declarations SigmaKin.cc sees leave the names out: there, cIPD &co
        # are its own tables
        types = ', '.join(re.sub(r'\b%s\b' % name, '', decl).strip()
                          for decl, name in state)
        args = ', '.join(name for _, name in state)
        units, unit, unit_stmts, nchunks = [], [], 0, 0
        for chunk in owner.hr_split_statements(lines, per_chunk):
            unit.append(chunk)
            unit_stmts += sum(1 for line in chunk if line.split('//')[0].strip())
            if unit_stmts >= owner.HR_FILE_STMTS:
                units.append(unit)
                unit, unit_stmts = [], 0
        if unit:
            units.append(unit)
        decls, texts, body = [], [], []
        for k, chunks in enumerate(units):
            defs, calls_k = [], []
            for chunk in chunks:
                # noinline: folding the chunks back into one body is what they avoid
                defs.append('  __attribute__( ( noinline ) ) static void\n'
                            '  hr_chunk_%d( %s )\n  {\n%s%s\n  }\n'
                            % (nchunks, params, owner.HR_CHUNK_USING, '\n'.join(chunk)))
                calls_k.append('    hr_chunk_%d( %s );' % (nchunks, args))
                nchunks += 1
            defs.append('  %s void\n  hr_unit_%d( %s )\n  {\n%s\n  }\n'
                        % (owner.HR_CHUNK_ATTR, k, params, '\n'.join(calls_k)))
            texts.append('// --hel_recycling: recycled chunks of calculate_all_jamps, generated by\n'
                         '// madgraph/madevent/hel_recycle.py (see HelRecycling.inc)\n\n'
                         '#include "HelRecyclingChunks.h"\n\n'
                         'namespace madmatrix\n{\n%s}\n' % '\n'.join(defs))
            decls.append('  %s void hr_unit_%d( %s );' % (owner.HR_CHUNK_ATTR, k, types))
            body.append('      hr_unit_%d( %s );' % (k, args))
        logger.debug('hel_recycling: %d statements in %d chunks, %d files',
                     nstmt, nchunks, len(texts))
        return '\n'.join(decls) + '\n', texts, '\n'.join(body) + '\n'

    @property
    def fpmodel(self):
        """The type of the model parameters (see derivatives_requested)."""
        options = getattr(self.helas_call_writer, 'cmd_options', None)
        return 'fpmodel' if derivatives_requested(options) else 'double'

    @property
    def hel_recycling(self):
        """Whether the output is recycled: --hel_recycling=True, or 'auto', the
        default `output standalone|mg7` sets when the option is not given.
        An exporter built without the output command (check, tests) has no
        P1N routines and stays plain; madevent's own option of the same name
        is separate."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        return str(options.get('hel_recycling', False)).lower() \
                                        in ('true', '1', 'yes', 'auto')

    @property
    def hel_recycling_explicit(self):
        """Whether --hel_recycling=True was asked for on the command line
        (rather than the 'auto' default)."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        return str(options.get('hel_recycling', False)).lower() \
                                                in ('true', '1', 'yes')

    def hel_recycling_refusal(self):
        """Why this process cannot be recycled, or None."""
        so = export_v4.split_order_tables(self.matrix_elements[0])
        if so and so['nampso'] > 1:
            return 'split amplitude orders'
        # an amplitude that vanishes at their param card values need not
        # vanish at the extra scale of an event, where the blocks mix
        if self.evolves_running and process_running_blocks(self.matrix_elements[0]):
            return 'parameters that running.py evolves'
        # A crossing that moves a massive leg into a slot of another mass is
        # scanned by the filter's probe (at launch for an mg7 output, at
        # generation for a standalone one) on points of its own masses. One
        # with no phase space there (a crossed decay lighter than its
        # products) is never evaluated on shell and is not scanned, as in the
        # fortran warm-up. When RAMBO finds no point for one that has phase
        # space, the probe says so and the directory is built without
        # recycling (hel_recycling_filter.ProbeTree.run).
        return None

    @staticmethod
    def hr_jamps_inc(post):
        """HelRecyclingJamps.inc: the color flows of one row (slot), with
        jamp_sv the row's color flows -- in the rows mode inside hr_row, once
        per good helicity, in the others at the end of calculate_all_jamps."""
        head = ['// --hel_recycling (%s): the color flows of one row (slot), once every'
                % post['mode'],
                '// amplitude is made (see calculate_all_jamps)']
        if post['mode'] == 'fold':
            head.append('cxtype_amp_sv* jampTmp_sv = jampTmpAll_sv + (size_t)slot * %d;'
                        % max(post['ntmp'], 1))
        elif post['mode'] == 'rows':
            # inside hr_row: numerators_sv is the event's own (nullptr unless
            # storeChannelWeights), jamp_sv the helicity's color flows
            head += ['const cxtype_amp_sv* ampRow = ampAll_sv + slot * %d;'
                     % max(post['namp'], 1)]
            if post['ntmp'] > 0:
                head.append('cxtype_amp_sv jampTmp_sv[%d];' % post['ntmp'])
        return ''.join('      %s\n' % line for line in head + list(post['lines']))

    def hr_orig_calls(self, color_amplitudes):
        """The calls of the matrix element in the form the recycler reads.

        Written before the ordinary calls: the ordinary pass renumbers every
        amplitude to the one scratch it writes, and the number is what an
        hr_orig amplitude is tagged with (and what the color flows and the
        quartic current sums are keyed on). Restored afterwards, so that the
        ordinary pass sees what it always saw."""
        matrix_element = self.matrix_elements[0]
        writer = self.helas_call_writer
        amplitudes = matrix_element.get_all_amplitudes()
        numbers = [(amp, amp.get('number')) for amp in amplitudes]
        writer.hr_orig = True
        writer.hr_jamp_post = dict(writer.HR_POST_EMPTY)
        try:
            calls = writer.get_matrix_element_calls(
                matrix_element, color_amplitudes,
                multi_channel_map=self.multi_channel_map)
            self._hr_jamp_post = writer.hr_jamp_post
            return calls
        finally:
            writer.hr_orig = False
            for amp, number in numbers:
                amp.set('number', number)

    # The recycled build is written from a recipe: what the exporter knows of
    # the matrix element at generation (the calls in the form the recycler
    # reads, the helicity table, the color-flow post-processing, the options).
    # It is kept in the P* directory (HR_RECIPE), so that the good helicities
    # and the vanishing amplitudes can be measured again, and the recycled
    # build rewritten, at the param_card a run is launched with
    # (madmatrix/hel_recycling_filter.py) -- long after this exporter is gone.
    HR_RECIPE = 'HelRecyclingRecipe.json'

    def hr_recipe(self):
        """The recipe of this directory's recycled build (see HR_RECIPE)."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        post = dict(getattr(self, '_hr_jamp_post', None) or
                    MadMatrixUFOHelasCallWriter.HR_POST_EMPTY)
        post['lines'] = list(post['lines'])
        # version 2: an amplitude only some merged flavours have carries
        # their mask on its //HRAMP tag (flv=0x...), and the rows-mode color
        # flows are guarded with it (hr_row reads iflavor)
        return {'version': 2,
                'calls': list(self._hr_calls),
                'helicities': [list(hel) for hel in self.matrix_elements[0]
                               .get_helicity_matrix(allow_reverse=True)],
                'post': post,
                'gauge': getattr(self, '_hr_gauge', 'U'),
                'tables': self.hel_recycling_tables(),
                # set on hel_recycle.CppDialect as they are
                'dialect': {'p1n_flavour_tables': self.hr_flavour_tables()},
                'max_stmts': self.hel_recycling_max_stmts(),
                # --hel_recycling=True asked for: say loudly why it is declined
                'explicit': self.hel_recycling_explicit,
                'chunk': options.get('hel_recycling_chunk'),
                # --axial_gauge: the reference-vector zeros are a rounding
                # residual the collinear limit needs, so the probe drops exact
                # zeros only (MG_HR_EXACT_ZERO, hel_recycling_filter.ProbeTree.run)
                'exact_zero': bool(helas_call_writers.axial_gauge_requested(options)),
                # crossing folded in: the per-lane gather that opens the
                # recycled block (crossing_preamble_recycled), '' otherwise
                'crossing_preamble':
                    self.helas_call_writer.crossing_preamble_recycled()
                    if getattr(self, 'use_crossing', False) else ''}

    def write_hr_recipe(self):
        """Write the recipe into the P* directory; returns it."""
        import json
        recipe = self.hr_recipe()
        with open(pjoin(self.path, self.HR_RECIPE), 'w') as fsock:
            json.dump(recipe, fsock)
        return recipe

    @staticmethod
    def flv_partner_pairs(coupl, dependent=False):
        """The (k1, k2) pairs (0-based) of a flavoured coupling, k1 the flavour
        of the vertex's first fermion (F1), whose slot holds the value, as its
        table is filled: by FLV_Coupling.get_partner_indices, for a fixed
        coupling (the model's FLV_COUPLING) as for a running one
        (cDPF_partner1/2 of ProcessTables.h, see edit_processtables).
        `dependent` is kept for the callers: both are filled the same way."""
        from madgraph.core import base_objects
        pairs = []
        for key in coupl.flavors:
            k1, k2 = base_objects.FLV_Coupling.get_partner_indices(key)
            pairs.append((k1 - 1, k2 - 1))
        return pairs

    def hr_flavour_tables(self):
        """{argument: (k1, k2) pairs} of every flavoured coupling of the
        process, by the argument the vertex calls pass (flvCOUPs[i],
        flvCOUPs_dep[i]); None for one whose table is not known. The recycler
        does not split the amplitudes of a vertex whose table a P1N current with
        a fermion output cannot follow (hel_recycle.CppDialect.p1n_flavour_safe)."""
        writer = self.helas_call_writer
        flv_map = getattr(writer, 'flv_couplings_map', {})
        tables = {}
        for name, order, dependent in (
                ('flvCOUPs', getattr(writer, 'couporderflv', {}), False),
                ('flvCOUPs_dep', getattr(writer, 'couporderflv_dep', {}), True)):
            for coup, pos in order.items():
                coupl = flv_map.get(coup)
                tables['%s[%d]' % (name, pos)] = None if coupl is None else \
                    self.flv_partner_pairs(coupl, dependent)
        return tables

    def write_recycled(self, good_hels, zero_perhel):
        """write_recycled_recipe for this exporter's directory and recipe."""
        return self.write_recycled_recipe(self.path, self.write_hr_recipe(),
                                          good_hels, zero_perhel)

    # 1/n of the helicity rows, evenly spread, with nothing vanishing: what the
    # recycled block is sized at before the probe. Rows set its size, vanishing
    # pairs barely (g g > t t~ g g g g, 128 rows: 1.64M statements without, 1.58M
    # with). At 1/16 g g > t t~ g g g g is already past the default cap, while
    # g g > t t~ g g g stays under it with all of its rows (107k).
    HR_PREPROBE_ROW_FRACTION = 16

    @classmethod
    def hr_statements_before_probe(cls, recipe):
        """(statements, rows): the recycled block of `recipe` at
        1/HR_PREPROBE_ROW_FRACTION of its helicity rows, below what a filter of
        an ordinary process builds, so that one over the cap here skips the probe."""
        import tempfile
        import shutil
        ncomb = len(recipe['helicities'])
        nrows = max(1, ncomb // cls.HR_PREPROBE_ROW_FRACTION)
        rows = [1 + i * ncomb // nrows for i in range(nrows)]
        scratch = tempfile.mkdtemp()
        try:
            _header, calls = cls.recycled_block(scratch, recipe, rows, [])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return cls.hr_count_statements(calls), nrows

    @classmethod
    def write_recycled_recipe(cls, path, recipe, good_hels, zero_perhel):
        """Run the recycler over the hr_orig calls of `recipe` (see hr_recipe)
        for the good helicities (1-based rows of cHel) and the (row, amplitude)
        pairs that vanish, and write HelRecycling.inc and HelRecyclingCalls.inc
        into the P* directory `path`. Returns the number of rows built, or None
        when the recycled block is declined for its size (hel_recycling_max_stmts):
        then nothing is written."""
        kept = sorted(int(hel) for hel in good_hels)
        post = recipe.get('post') or MadMatrixUFOHelasCallWriter.HR_POST_EMPTY
        header, calls = cls.recycled_block(path, recipe, good_hels, zero_perhel)
        nstmt = cls.hr_count_statements(calls)
        limit = recipe['max_stmts']
        if limit > 0 and nstmt > limit:
            (logger.warning if recipe.get('explicit', True) else
             logger.info)('hel_recycling: %s is written WITHOUT recycling: its '
                'recycled block would be %d statements (%d helicity rows), more '
                'than --hel_recycling_max=%d. Code that size no longer runs from the '
                'caches and is slower than the plain build (2x at 22 MB of code). '
                'Pass --hel_recycling_max=0 to build it anyway.',
                os.path.basename(path), nstmt, len(kept), limit)
            return None
        decls, units, calls = cls.hr_chunk_calls_sized(
            cls, calls.lstrip('\n'), lambda n: cls.hr_chunk_size(recipe.get('chunk'), n),
            cls.HR_CHUNK_STATE + (cls.HR_CHUNK_STATE_CROSSING
                                  if recipe.get('crossing_preamble') else []))
        if recipe.get('crossing_preamble'):
            # after the cut, so that it stays in calculate_all_jamps and the
            # chunks get its arrays as arguments
            calls = recipe['crossing_preamble'] + calls
        for stale in glob.glob(pjoin(path, cls.HR_CHUNK_FILE.replace('%d', '*'))):
            os.remove(stale)
        for k, unit in enumerate(units):
            with open(pjoin(path, cls.HR_CHUNK_FILE % k), 'w') as fsock:
                fsock.write(unit)
        with open(pjoin(path, 'HelRecycling.inc'), 'w') as fsock:
            fsock.write(header + '\n' + decls)
        with open(pjoin(path, 'HelRecyclingCalls.inc'), 'w') as fsock:
            fsock.write(calls)
        with open(pjoin(path, 'HelRecyclingJamps.inc'), 'w') as fsock:
            fsock.write(cls.hr_jamps_inc(post))
        return len(kept)

    @classmethod
    def recycled_block(cls, path, recipe, good_hels, zero_perhel):
        """(header, calls) of the recycled block of `recipe` for the filter
        (good_hels, zero_perhel), with the recycler's scratch files in `path`."""
        import madgraph.madevent.hel_recycle as hel_recycle
        all_hel = [tuple(hel) for hel in recipe['helicities']]
        ncomb = len(all_hel)
        kept = sorted(int(hel) for hel in good_hels)
        row_of_hel = [-1] * ncomb
        for compact, full in enumerate(kept):
            row_of_hel[full - 1] = compact
        post = recipe.get('post') or MadMatrixUFOHelasCallWriter.HR_POST_EMPTY
        dropped = sorted((int(h), int(a)) for h, a in zero_perhel)
        ntmp = post['ntmp'] if post['mode'] == 'fold' else 0
        namp = post['namp'] if post['mode'] == 'rows' else 0
        orig_path = pjoin(path, 'HelRecycling_orig.cc')
        tmpl_path = pjoin(path, 'HelRecycling_template.cc')
        out_path = pjoin(path, 'HelRecycling_out.cc')
        with open(orig_path, 'w') as fsock:
            fsock.write('\n'.join(recipe['calls']) + '\n')
        with open(tmpl_path, 'w') as fsock:
            fsock.write(
                '  // --hel_recycling: generated by madgraph/madevent/hel_recycle.py\n'
                '  constexpr int nHrRows = ${ncomb}; // helicity rows built\n'
                '  constexpr int hrNwf = ${nwavefuncs}; // wavefunction slots of the recycled build\n'
                '  constexpr int hrNtmp = %d; // shared color-flow sub-expressions of one row (fold)\n'
                '  constexpr int hrNamp = %d; // amplitude slots of one row (rows)\n'
                '  static constexpr int cHrRow[ncomb] = { %s }; // row of each helicity (-1: not built)\n'
                '  // the (helicity, amplitude) pairs this build skips, as the warm-up\n'
                '  // printed them (1-based row of cHel, MG_HR_PROBE_AMP number): checked\n'
                '  // at run time against the parameters in use (hr_check_stale)\n'
                '  constexpr int nHrDropped = %d;\n'
                '  static constexpr int cHrDropped[%d][2] = { %s };\n'
                '%s'
                '${helicity_lines}\n%s\n${helas_calls}\n'
                % (ntmp, namp, ', '.join(str(row) for row in row_of_hel),
                   len(dropped), max(len(dropped), 1),
                   ', '.join('{ %d, %d }' % pair for pair in dropped) or '{ 0, 0 }',
                   '#define MADMATRIX_HR_ROWS 1 // the color flows are made row by row in hr_row\n'
                   if post['mode'] == 'rows' else '',
                   cls.HR_CALLS_MARK))
        dialect = hel_recycle.CppDialect()
        dialect.TABLES = recipe['tables']
        # what else the exporter hands the dialect (see hr_recipe)
        for name, value in recipe.get('dialect', {}).items():
            setattr(dialect, name, value)
        recycler = hel_recycle.HelicityRecycler(
                        [str(hel) for hel in kept], [],
                        sorted((int(h), int(a)) for h, a in zero_perhel),
                        gauge=recipe.get('gauge', 'U'), dialect=dialect)
        recycler.hel_filt = True
        recycler.amp_splt = True
        recycler.amp_filt = True
        try:
            recycler.set_input(orig_path)
            recycler.set_output(out_path)
            recycler.set_template(tmpl_path)
            recycler.set_helicity_table(all_hel)
            recycler.generate_output_file()
            with open(out_path) as fsock:
                text = fsock.read()
        finally:
            for scratch in (orig_path, tmpl_path, out_path):
                try:
                    os.remove(scratch)
                except OSError:
                    pass
        return text.split(cls.HR_CALLS_MARK, 1)

    def gpu_chunk_size(self):
        """The size of code per GPU diagram function (--gpu_chunk_size), or 0 when
        calculate_jamps keeps the diagrams inline (--gpu_chunk)."""
        options = getattr(self.helas_call_writer, 'cmd_options', None) or {}
        try:
            threshold, size = gpu_diagram_chunks.options(options)
        except ValueError as error:
            raise MadGraph5Error(str(error))
        namp = self.matrix_elements[0].get_number_of_amplitudes()
        return size if gpu_diagram_chunks.wanted(namp, threshold) else 0

    HR_GPU_FILE = 'HelZeroAmps.inc'
    # Guarded calls above which no zero table is written: one inlined kernel per
    # pattern kept cicc busy >1.5 h on g g > t t~ g g g (2282 calls); 502 build in
    # minutes. Limit between the two is a guess.
    HR_GPU_MAX_CALLS = 1000

    @staticmethod
    def hr_gpu_dead_nodes(graph, dead_amps):
        """The nodes of hr_gpu_graph that nothing computed reads when the
        amplitudes dead_amps are skipped: the graph is in code order, so one
        backward pass carries the liveness of the amplitudes up to every node
        they read, however indirectly (hr_set_masks in backend/gpu/SigmaKin.cc
        does the same at run time)."""
        alive = [False] * len(graph['wf'])
        for namp, reads in graph['amp'].items():
            if namp not in dead_amps:
                for node in reads:
                    alive[node] = True
        for node in range(len(alive) - 1, -1, -1):
            if alive[node]:
                for mother in graph['wf'][node]:
                    alive[mother] = True
        return set(node for node, keep in enumerate(alive) if not keep)

    def hr_gpu_table_fits(self):
        """Whether write_gpu_zero_amps can write a table: a guarded call graph
        within HR_GPU_MAX_CALLS."""
        graph = getattr(self, '_hr_gpu_graph', None)
        return bool(graph and graph['amp']) and \
            len(graph['wf']) + len(graph['amp']) <= self.HR_GPU_MAX_CALLS

    def write_gpu_zero_amps(self, good_hels, zero_perhel):
        """--hel_recycling, GPU: write HelZeroAmps.inc, from which the GPU backend
        skips at each helicity the amplitudes that vanish there and the
        wavefunctions that only those amplitudes read (backend/gpu/SigmaKin.cc).
        It holds the warm-up's (row, amplitude) zero list, the graph of the
        guarded calls and, for each call, its bit in the per-helicity masks, or
        -1 for one that never vanishes, whose guard the compiler drops: the run
        time can only find fewer zeros than the warm-up (getGoodHel checks them
        at the parameters of the run), never more. Returns the number of zero
        pairs written, or None when there is nothing to skip with or the graph is too big
        (HR_GPU_MAX_CALLS) (then any old file is removed and the GPU build is
        plain)."""
        path = pjoin(self.path, self.HR_GPU_FILE)
        if os.path.exists(path):
            os.remove(path)
        graph = getattr(self, '_hr_gpu_graph', None)
        if not graph or not graph['amp']:
            return None
        if not self.hr_gpu_table_fits():
            logger.info('hel_recycling: %s has %d guarded GPU calls, above %d: plain GPU build',
                        os.path.basename(self.path), len(graph['wf']) + len(graph['amp']),
                        self.HR_GPU_MAX_CALLS)
            return None
        ncomb = self.matrix_elements[0].get_helicity_combinations()
        namp = max(graph['amp']) + 1
        good = set(int(hel) for hel in good_hels)
        zeros = sorted(set((int(hel) - 1, int(amp)) for hel, amp in zero_perhel
                           if int(hel) in good and int(amp) in graph['amp']))
        if not zeros:
            return None
        nwf = len(graph['wf'])
        dead_amps = {}
        for ihel, amp in zeros:
            dead_amps.setdefault(ihel, set()).add(amp)
        skip_wf, skip_amp = set(), set()
        for ihel, amps in dead_amps.items():
            skip_amp |= amps
            skip_wf |= self.hr_gpu_dead_nodes(graph, amps)
        wf_bit = [-1] * nwf
        amp_bit = [-1] * namp
        nbits = 0
        for node in sorted(skip_wf):
            wf_bit[node] = nbits
            nbits += 1
        for amp in sorted(skip_amp):
            amp_bit[amp] = nbits
            nbits += 1
        # the helicities with the same zeros share a kernel with only their live
        # calls compiled in (pattern 0: nothing vanishes), most helicities first
        by_zeros = {}
        for ihel, amps in dead_amps.items():
            by_zeros.setdefault(frozenset(amps), []).append(ihel)
        patterns = sorted(by_zeros, key=lambda amps: (-len(by_zeros[amps]), sorted(amps)))
        hel_pat = [0] * ncomb
        nwords = (nbits + 31) // 32
        pat_alive = [[0xffffffff] * nwords]
        for ipat, amps in enumerate(patterns, 1):
            for ihel in by_zeros[amps]:
                hel_pat[ihel] = ipat
            words = [0xffffffff] * nwords
            for bit in [wf_bit[k] for k in self.hr_gpu_dead_nodes(graph, amps)] + [amp_bit[a] for a in amps]:
                words[bit >> 5] &= ~(1 << (bit & 31))
            pat_alive.append(words)

        def csr(lists):
            offsets, flat = [0], []
            for one in lists:
                flat.extend(one)
                offsets.append(len(flat))
            return offsets, flat or [0]

        def table(values, per_line=16):
            values = [str(v) for v in values]
            return ',\n'.join('    ' + ', '.join(values[i:i + per_line])
                               for i in range(0, len(values), per_line))

        wf_off, wf_flat = csr(graph['wf'])
        amp_off, amp_flat = csr([graph['amp'].get(n, []) for n in range(namp)])
        lines = [
            '// --hel_recycling, GPU: the amplitudes that vanish at each helicity, as the',
            '// warm-up measured them at the param_card of the output, and the graph of the',
            '// MG_HR_WF/MG_HR_AMP guarded calls of EvaluateDiagrams.inc (see',
            '// backend/gpu/SigmaKin.cc). Generated by madmatrix/model_handling.py.',
            '// the size of the device masks, one bit per call that can be skipped per helicity row',
            '#define MADMATRIX_HR_MASK_BYTES %d' % (4 * ncomb * ((nbits + 31) // 32)),
            'namespace hrgpu',
            '{',
            '  constexpr int ncomb = %d;' % ncomb,
            '  constexpr int nwf = %d; // guarded wavefunctions and current sums, in code order' % nwf,
            '  constexpr int namp = %d; // amplitude numbers [0, namp)' % namp,
            '  constexpr int nzero = %d;' % len(zeros),
            '  constexpr int nbits = %d; // calls that vanish at one helicity at least: %d nodes, %d amplitudes'
            % (nbits, len(skip_wf), len(skip_amp)),
            '  // the bit of each node and amplitude in the masks, -1 if it is never skipped',
            '  constexpr short wfBit[nwf] = {', table(wf_bit), '  };',
            '  constexpr short ampBit[namp] = {', table(amp_bit), '  };',
            '  // as constants of device code (MG_HR_WF/MG_HR_AMP, for literal K and N)',
            '  template<int K>',
            '  struct WfBit { static constexpr int value = wfBit[K]; };',
            '  template<int N>',
            '  struct AmpBit { static constexpr int value = ampBit[N]; };',
            '  // the zero pattern of each helicity row at the warm-up (0: nothing vanishes),',
            '  // and the calls alive in each pattern, one bit per call that can be skipped',
            '  constexpr int npat = %d;' % len(pat_alive),
            '  constexpr signed char helPat[ncomb] = {', table(hel_pat), '  };',
            '  constexpr unsigned int patAlive[npat][%d] = {' % nwords,
            table(['{ %s }' % ', '.join('0x%08xu' % w for w in words) for words in pat_alive], 1),
            '  };',
            '  template<int P, int B>',
            '  struct PatAlive { static constexpr bool value = B < 0 || ( ( patAlive[P][( B < 0 ? 0 : B ) >> 5] >> ( ( B < 0 ? 0 : B ) & 31 ) ) & 1u ); };',
            '  // (helicity row of cHel [0, ncomb), amplitude number) pairs that vanish',
            '  static const short zeroAmp[nzero][2] = {',
            table(['{ %d, %d }' % pair for pair in zeros], 8),
            '  };',
            '  // the nodes each node reads: wfMother[wfOffset[k], wfOffset[k + 1])',
            '  static const int wfOffset[nwf + 1] = {', table(wf_off), '  };',
            '  static const int wfMother[] = {', table(wf_flat), '  };',
            '  // the nodes each amplitude reads: ampMother[ampOffset[n], ampOffset[n + 1])',
            '  static const int ampOffset[namp + 1] = {', table(amp_off), '  };',
            '  static const int ampMother[] = {', table(amp_flat), '  };',
            '}',
            '']
        with open(path, 'w') as fsock:
            fsock.write('\n'.join(lines))
        return len(zeros)

    # AV - modify export_cpp.OneProcessExporterCPP method (fix CPPProcess.cc)
    # backend_separation: calculate_jamps' prologue (signature, memory-access
    # typedefs) and epilogue (color-choice bookkeeping, jamp output copy) are
    # backend-conditional but process-independent, so they live in
    # backend/{cpu,simd,gpu}/SigmaKin.cc. Only the diagram/vertex-call sequence
    # (helas_calls) is process-specific; it is written here to
    # EvaluateDiagrams.inc, which SigmaKin.cc #includes (as it does the color
    # flows of ColorFlows.inc, see edit_colorflows).
    def get_all_sigmaKin_lines(self, color_amplitudes, class_name):
        """Write EvaluateDiagrams.inc, the diagram calls backend/<variant>/SigmaKin.cc
        #includes, and for a large subprocess its GPU diagram chunks (--gpu_chunk)"""
        chunk_size = self.gpu_chunk_size()
        recycle = False
        if self.hel_recycling:
            refusal = self.hel_recycling_refusal()
            if refusal:
                (logger.warning if self.hel_recycling_explicit else
                 logger.debug)('--hel_recycling is not supported with %s: %s '
                               'is written without it.', refusal,
                               os.path.basename(self.path))
            else:
                recycle = True
                # FD: a vector's current has a fifth (Goldstone) component and
                # a scalar's value is that fifth one, which the amplitude split
                # has to know (CppDialect.peel_components)
                self._hr_gauge = 'FD' if aloha.unitary_gauge == 3 else 'U'
                if self not in OneProcessExporterMadMatrix._hr_warmups:
                    OneProcessExporterMadMatrix._hr_warmups.append(self)
        # Crossing symmetry: tell the helas writer to emit the per-event
        # momentum-permutation preamble + NSF-blended external calls. Read at
        # emission time and reset afterwards (the writer is reused across
        # outputs, per the fortran/standalone_cpp lesson). The calls the
        # recycler reads need it as much as the ordinary ones: without it
        # every crossed lane of the recycled build would be the base process.
        self.helas_call_writer.use_crossing_ic = getattr(self, 'use_crossing', False)
        self.helas_call_writer.hr_probe = recycle
        self.helas_call_writer.hr_gpu_graph = None
        self.helas_call_writer.jamp_direct = chunk_size > 0
        try:
            if recycle:
                self._hr_calls = self.hr_orig_calls(color_amplitudes[0])
            # chunked: the ordinary calls are already direct (jamp_direct)
            direct = None if chunk_size else self.direct_jamp_calls(color_amplitudes[0])
            helas_calls = self.helas_call_writer.get_matrix_element_calls(\
                                                self.matrix_elements[0],
                                                color_amplitudes[0],
                                                multi_channel_map = self.multi_channel_map
                                                )
            self._hr_gpu_graph = self.helas_call_writer.hr_gpu_graph
        finally:
            self.helas_call_writer.use_crossing_ic = False
            self.helas_call_writer.hr_probe = False
            self.helas_call_writer.hr_gpu_graph = None
            self.helas_call_writer.jamp_direct = False
        self.couplings2order = self.helas_call_writer.couplings2order
        self.couporderflv = self.helas_call_writer.couporderflv
        self.couporderflv_dep = self.helas_call_writer.couporderflv_dep
        self.params2order = self.helas_call_writer.params2order
        text = '\n'.join(helas_calls)
        with open(pjoin(self.path, 'EvaluateDiagrams.inc'), 'w') as fsock:
            fsock.write(text)
        self.edit_sharedwavefunctions(helas_calls, self.helas_call_writer.shared_wf_order(), 'SharedWavefunctions.inc')
        if direct and direct[0] != helas_calls:
            with open(pjoin(self.path, 'EvaluateDiagramsDirect.inc'), 'w') as ff:
                ff.write('\n'.join(direct[0]))
            self.edit_sharedwavefunctions(*direct, 'SharedWavefunctionsDirect.inc')
        gpu_diagram_chunks.remove(self.path)
        if chunk_size:
            try:
                nchunk = gpu_diagram_chunks.write(self.path, text, chunk_size)
            except ValueError as error:
                gpu_diagram_chunks.remove(self.path)
                raise MadGraph5Error('%s: cannot cut the GPU diagrams (--gpu_chunk): %s'
                                     % (os.path.basename(self.path), error))
            logger.info('%s: %d amplitudes, GPU diagrams in %d device functions (--gpu_chunk)',
                        os.path.basename(self.path),
                        self.matrix_elements[0].get_number_of_amplitudes(), nchunk)
        return ''

    # Subprocesses with more amplitudes than this also get EvaluateDiagramsDirect.inc, which
    # madmatrix.mk builds for CUDA f/v: no jampTmp, half the calculate_jamps stack of
    # g g > t t~ g g g, faster on L40S/H100 (V100 tt~ +3j -1.4%/-3.1%, accepted).
    direct_jamps_above = 150

    def direct_jamp_calls(self, color_amplitudes):
        """(calls, shared wavefunction order) with every amplitude added straight into its
        color flows, or None. Run before the ordinary calls, whose writer state the
        other files read; amplitude numbers restored as in hr_orig_calls."""
        amplitudes = self.matrix_elements[0].get_all_amplitudes()
        if len(amplitudes) <= self.direct_jamps_above:
            return None
        numbers = [(amp, amp.get('number')) for amp in amplitudes]
        writer = self.helas_call_writer
        writer.jamps_direct = True
        try:
            calls = writer.get_matrix_element_calls(self.matrix_elements[0], color_amplitudes,
                                                    multi_channel_map=self.multi_channel_map)
            return calls, writer.shared_wf_order()
        finally:
            writer.jamps_direct = False
            for amp, number in numbers:
                amp.set('number', number)

    def edit_sharedwavefunctions(self, helas_calls, order, filename):
        """Generate SharedWavefunctions.inc: the wavefunction slots of EvaluateDiagrams.inc in the
        order the GPU calculate_jamps moves them to shared memory, as many as fit (see
        backend/gpu/SigmaKin.cc)."""
        # nwf counts wavefunction calls, slots are reused: size the GPU arrays by the slots indexed
        nslots = 1 + max((int(i) for line in helas_calls for i in re.findall(r'aloha_obj\[(\d+)\]', line)), default=0)
        lines = ['// Wavefunction slots, most worth keeping out of registers first (generated).',
                 '// #included by backend/gpu/SigmaKin.cc: the first nSharedWf live in shared memory.',
                 '  constexpr int nWfSlots = %d; // highest aloha_obj index of EvaluateDiagrams.inc + 1' % nslots,
                 '  constexpr int nSharedWfSlots = %d; // the slots EvaluateDiagrams.inc writes' % len(order),
                 '  __device__ constexpr int sharedWfSlots[nSharedWfSlots > 0 ? nSharedWfSlots : 1] = { %s };'
                 % ', '.join(map(str, order or [0])),
                 '']
        ff = open(pjoin(self.path, filename), 'w')
        ff.write('\n'.join(lines))
        ff.close()

    # AV - modify export_cpp.OneProcessExporterCPP method (replace '# Process' by '// Process')
    def get_process_info_lines(self, matrix_element):
        """Return info lines describing the processes for this matrix element"""
        ###return'\n'.join([ '# ' + process.nice_string().replace('\n', '\n# * ') \
        ###                 for process in matrix_element.get('processes')])
        return'\n'.join([ '// ' + process.nice_string().replace('\n', '\n// * ') \
                         for process in matrix_element.get('processes')])

    # AV - replace the export_cpp.OneProcessExporterCPP method (invert .cc/.cu, add debug printouts)
    def generate_process_files(self):
        """Generate CPPProcess.cc, CPPProcess.h, check_sa.cc, gXXX.cu links"""
        ###misc.sprint('Entering OneProcessExporterMadMatrix.generate_process_files')
        self.edit_colordata() # AV new file (NB this is Sigma-specific, should not be a symlink to Subprocesses)
        self.edit_colorflows()
        super().generate_process_files()
        # needs to be after get_matrix_element_calls to have nwf ready
        self.edit_processdata()
        self.edit_processtables()
        self.edit_process_fingerprint()
        if self.evolves_running:
            self.edit_runningblocks()
        self.edit_crossing_demo() # per-process folded-crossing flavor ids for check_sa
        if self.nlo_born_data:
            with open(pjoin(self.path, 'NloBornData.h'), 'w') as stream:
                stream.write(self.nlo_born_data)
        if self.nlo_ewsudakov_data:
            with open(pjoin(self.path, 'EWSudakovData.h'), 'w') as stream:
                stream.write(self.nlo_ewsudakov_data)
        if self.library_unit:
            return # built by the makefile of its library
        # The build rules live in SubProcesses/<p_makefile>; SubProcesses/makefile
        # itself is the dispatcher that fans out over all the P* directories.
        # NB: this symlink is overwritten by the madevent makefile if this exists (#480)
        # NB: this relies on the assumption that madmatrix code is generated before madevent code
        files.ln(pjoin(self.path, "..", self.p_makefile), self.path, "makefile")

    def edit_runningblocks(self):
        """Generate RunningBlocks.h, for a process whose couplings use the
        parameters that running.py evolves (process_running_blocks)"""
        me = self.matrix_elements[0]
        blocks = process_running_blocks(me)
        if not blocks:
            return
        if self.fpmodel != 'double':
            # RunningEvolution.h evolves plain doubles: the couplings would lose
            # their dependence on the card values of these parameters
            raise InvalidCmd(
                '--derivatives=True cannot be used for %s: its couplings use '
                'parameters that running.py evolves (%s), whose derivatives '
                'MadMatrix does not evaluate.' % (
                    me.get('processes')[0].nice_string(print_weighted=False, prefix=False),
                    ', '.join(name for block in blocks for name in block.parameters)))
        model = me.get('processes')[0].get('model')
        scales = list(dict.fromkeys(block.scale_block for block in blocks))
        parameters = [name for block in blocks for name in block.parameters]
        entries, first = [], 0
        for block in blocks:
            size = len(block.parameters)
            for matrix in ('m1', 'm2'):
                entries += ['      %s[%d] = %s;' % (matrix, first + size * row + column,
                                                    running_matrix_entry(model, value))
                            for row, values in enumerate(getattr(block, matrix))
                            for column, value in enumerate(values) if value]
            first += size * size
        replace_dict = {
            'nscale': len(scales),
            'scale_blocks': ', '.join('"%s"' % scale for scale in scales),
            'nblock': len(blocks),
            'block_size': ', '.join(str(len(block.parameters)) for block in blocks),
            'block_scale': ', '.join(str(scales.index(block.scale_block)) for block in blocks),
            'nparam': len(parameters),
            'card_value': ', '.join('&Parameters::%s' % name for name in parameters),
            'irunning': ', '.join('Parameters_dependentCouplings::irunning_%s' % name
                                  for name in parameters),
            'nentry': first,
            'entries': '\n'.join(entries),
        }
        template = open(pjoin(self.template_path, 'madmatrix', 'RunningBlocks.h')).read()
        with open(pjoin(self.path, 'RunningBlocks.h'), 'w') as fsock:
            fsock.write(template % replace_dict)

    def edit_colorflows(self):
        """Generate ColorFlows.inc: the process-specific amplitudes the color
        choice in calculate_jamps picks a color flow among.

        These are not always jamp_sv. When the color sum runs on the (n-2)! DDM
        basis the ncolor_flow trace flows are rebuilt from it (Kleiss-Kuijf),
        and when the jamps are split by amplitude order the flow is taken from
        their sum (see set_color_flow_lines_cpp). backend/<variant>/SigmaKin.cc
        #includes this right after EvaluateDiagrams.inc, in the same scope, and
        reads the result through jampflow_sv[0..ncolor_flow)."""
        replace_dict = {'ncolor': len(self.matrix_elements[0].get_color_amplitudes())}
        self.set_color_flow_lines_cpp(self.matrix_elements[0], replace_dict)
        lines = ['// Color flows for the color choice in calculate_jamps (generated).',
                 '// #included by backend/<variant>/SigmaKin.cc right after EvaluateDiagrams.inc.',
                 replace_dict['jampflow_lines'],
                 '      const auto* jampflow_sv = %s; // the ncolor_flow color flow amplitudes'
                 % replace_dict['jamp_flow'],
                 '']
        ff = open(pjoin(self.path, 'ColorFlows.inc'), 'w')
        ff.write('\n'.join(lines))
        ff.close()

    # separate process constants to one truth file
    def edit_processdata(self):
        """Generate ProcessData.h"""
        template = open(pjoin(self.template_path, 'madmatrix', 'ProcessData.h'), 'r').read()
        me = self.matrix_elements[0]
        replace_dict = {}
        nexternal, nincoming = me.get_nexternal_ninitial()
        replace_dict['nincoming'] = nincoming
        replace_dict['noutcoming'] = nexternal - nincoming
        replace_dict['nbhel'] = me.get_helicity_combinations()
        replace_dict['ndiagrams'] = len(me.get('diagrams'))
        replace_dict['nmaxflavor'] = len(self.runtime_flavor_groups(me))
        replace_dict['nwave'] = 4 + (1 if fd_gauge else 0)
        replace_dict['ncolor'] = len(me.get_color_amplitudes())
        so = self.split_orders_info() if self.split_orders_active() else None
        replace_dict['nampso'] = so['nampso'] if so else 1
        replace_dict['nsqampso'] = so['nsqampso'] if so else 1
        replace_dict['nwf'] = me.get_number_of_wavefunctions()
        replace_dict['nproc'] = 2 if me.get('has_mirror_process') else 1
        replace_dict['proc_id'] = self.proc_id if self.proc_id > 0 else 1
        replace_dict['den_factor'] = me.get_denominator_factor()
        # cached by get_process_function_definitions(), which runs earlier in
        # super().generate_process_files()
        replace_dict['nipd'] = self._nipd
        replace_dict['nipc'] = self._nipc
        replace_dict['nipf'] = self._nipf
        replace_dict['ndpf'] = self._ndpf
        replace_dict['processid'] = self.name
        replace_dict['processid_uppercase'] = self.name.upper()
        replace_dict['thel_lines'] = self.get_helicity_matrix(me).replace('helicities', 'tHel')
        replace_dict['tflavors_lines'] = self.get_flavor_matrix(me).replace('flavors', 'tFlavors')
        ff = open(pjoin(self.path, 'ProcessData.h'), 'w')
        ff.write(template % replace_dict)
        ff.close()

    # backend_separation: process-specific compile-time DATA (arrays, not
    # scalars) that backend-owned code needs but can't take as a runtime
    # parameter without losing constexpr-ness (see ProcessTables.h).
    def edit_processtables(self):
        """Generate ProcessTables.h"""
        template = open(pjoin(self.template_path, 'madmatrix', 'ProcessTables.h'), 'r').read()
        replace_dict = {}

        # jampTmp_sv scratch size for calculate_jamps' shared sub-expressions
        # (cached by get_process_function_definitions(), see there).
        replace_dict['nb_tmp_jamp'] = self._nb_tmp_jamp

        # Dependent (event-by-event, running-alphas) flavor couplings: partner
        # indices and the per-flavor idcoup are pure compile-time constants
        # (the complex values are gathered per event page in calculate_jamps).
        flv_couplings_dep = [''] * len(self.couporderflv_dep)
        for flv_coup, pos in self.couporderflv_dep.items():
            flv_couplings_dep[pos] = flv_coup
        if len(flv_couplings_dep):
            nMF = max(len(ids) for ids in self.model['merged_particles'].values())
            flv_map = self.helas_call_writer.flv_couplings_map
            partner1_vals, partner2_vals, idcoup_vals = [], [], []
            for name in flv_couplings_dep:
                coupl = flv_map[name]
                coupl.assert_table_representable()
                p1 = [-1] * nMF
                p2 = [-1] * nMF
                idc = ['-1'] * nMF
                for key, gc in coupl.flavors.items():
                    # F1 -> F2, as the fixed couplings (write_flv_couplings)
                    # and the Fortran tables: for a single merged leg the
                    # unmerged partner is flavor index 1, on the side of the
                    # vertex it sits on. The routines read the table in that
                    # one orientation (MadMatrixALOHAWriter.get_coupling_def);
                    # it used to put the merged leg first wherever it sat,
                    # and the routines then accepted both orientations.
                    k1, k2 = base_objects.FLV_Coupling.get_partner_indices(key)
                    p1[k1-1] = k2-1
                    p2[k2-1] = k1-1
                    # symbolic idcoup: resolves to the position of this dependent coupling
                    # (or of the event-by-event copy of a member that does not depend on
                    # the event scale, flavor_member_slot) in the event-by-event
                    # allcouplings buffer (== COUPs index), defined in
                    # Parameters_dependentCouplings (Parameters_<model>.h)
                    idc[k1-1] = '(int)Parameters_dependentCouplings::idcoup_%s' % \
                        flavor_member_slot(self.model, gc)
                partner1_vals += [str(v) for v in p1]
                partner2_vals += [str(v) for v in p2]
                idcoup_vals += idc
            cdpfdecl = '__device__ constexpr int cDPF_partner1[nMF * nDPF] = { %s };\n' % ', '.join(partner1_vals)
            cdpfdecl += '  __device__ constexpr int cDPF_partner2[nMF * nDPF] = { %s };\n' % ', '.join(partner2_vals)
            cdpfdecl += '  __device__ constexpr int cDPF_idcoup[nMF * nDPF] = { %s };' % ', '.join(idcoup_vals)
            replace_dict['cdpfdecl'] = cdpfdecl
        else:
            replace_dict['cdpfdecl'] = """__device__ constexpr const int* cDPF_partner1 = nullptr; // unused as nDPF=0
  __device__ constexpr const int* cDPF_partner2 = nullptr; // unused as nDPF=0
  __device__ constexpr const int* cDPF_idcoup = nullptr; // unused as nDPF=0"""

        # broken_symmetry_factor data: same shared decay-aware symmetry data
        # as the Fortran / standalone_cpp exporters.
        _, nincoming = self.matrix_elements[0].get_nexternal_ninitial()
        process = self.matrix_elements[0].get('processes')[0]
        sym_data = export_v4.ProcessExporterFortran._get_broken_symmetry_data(
            process, nincoming)
        export_v4.ProcessExporterFortran._fill_broken_sym_replace_dict(
            replace_dict, sym_data)

        # Crossing-symmetry data read by backend/{cpu,simd}/SigmaKin.cc
        # (zero placeholders and use_crossing=false when crossing is off).
        replace_dict['crossing_tables'] = \
            self.get_madmatrix_crossing_tables(self.matrix_elements[0])['crossing_tables']
        replace_dict.update(self.get_good_helicity_tables(self.matrix_elements[0]))

        ff = open(pjoin(self.path, 'ProcessTables.h'), 'w')
        ff.write(template % replace_dict)
        ff.close()

    @staticmethod
    def get_good_helicity_tables(matrix_element):
        """ProcessTables.h 'hel_massive' and 'hel_frame_leg', read by the
        good-helicity scan (sigmaKin_getGoodHel). The scan points sit at a
        fixed sqrt(s) (rambo::helicity_scan_points), where a row suppressed by
        powers of m/E -- a helicity flip on a b quark at 1500 GeV -- looks
        negligible, while near threshold it carries several % of |M|^2. So a
        process with a massive external leg only drops exact zeros
        (hel_massive), and the list is closed over the legs whose helicity
        states mix under a boost (the C++ twin of the fortran warm-up's HMV,
        export_v4 frame_dependent_helicity_legs). A crossing keeps the mass of
        every base slot, so the base legs decide for every crossing."""
        legs = export_v4.ProcessExporterFortranSA.frame_dependent_helicity_legs(
            matrix_element)
        ncol = len(next(iter(matrix_element.get_helicity_matrix())))
        if len(legs) != ncol:
            # a helicity table of another shape: close over every leg
            legs = [True] * ncol
        massive = any(str(wf.get('mass')).lower() != 'zero'
                      for wf in matrix_element.get_external_wavefunctions())
        return {'hel_massive': 'true' if massive else 'false',
                'hel_frame_leg': ', '.join('1' if leg else '0' for leg in legs)}

    def _folded_crossing_flavorids(self, matrix_element):
        """Extended flavor ids (0-based, K*nmaxflavor + flav0) of the crossed
        subprocesses folded into this base ME (merge_crossing='record'): one
        per recorded crossed process, mirror pairs collapsed -- the same
        selection check_sa.f's crossing demo uses. The index IS the mg7 flavor
        id, so flavorPDG(id, k) gives the crossed PDG at runtime."""
        if not matrix_element.get('crossed_processes'):
            return []
        nflav = len(matrix_element.get_external_flavors_with_iden())
        return self.get_crossing_table(matrix_element).demo_ids(nflav)

    def edit_crossing_demo(self):
        """Write crossing_demo.dat (the folded-crossing flavor ids) into the P*
        directory so the shared check_sa.exe can demonstrate each crossed
        subprocess at its own RAMBO point. Nothing is written when the ME has no
        folded crossings (check_sa then just shows the base flavors)."""
        if not getattr(self, 'use_crossing', False):
            return
        ids = self._folded_crossing_flavorids(self.matrix_elements[0])
        if not ids:
            return
        with open(pjoin(self.path, 'crossing_demo.dat'), 'w') as fsock:
            fsock.write(' '.join(str(i) for i in ids) + '\n')

    def process_fingerprint(self):
        """Stable identity of the generated numerical process contract."""
        me = self.matrix_elements[0]
        process = me.get('processes')[0]
        squared_orders, unused = me.get_split_orders_mapping()
        payload = {
            'process': process.nice_string().strip(),
            'nexternal': me.get_nexternal_ninitial()[0],
            'umami_minor': 5,
            'flavours': [[list(row) for row in group]
                         for group in self.runtime_flavor_groups(me)],
            'split_orders': list(process.get('split_orders') or []),
            'squared_orders': [list(order) for order in squared_orders],
        }
        if self.nlo_real_order_blocks:
            payload['order_block_contract'] = 'nlo-real-all-local-umami15-v2'
        if self.nlo_born_data:
            # The outputs of an NLO Born (UMAMI 1.6 draft, v2: the keys of
            # madspace-fks first) and the colour data they are made of; the
            # real libraries keep their identity
            payload['umami_minor'] = 6
            payload['nlo_born_contract'] = 'nlo-born-umami16-draft-v2'
            payload['nlo_born_data'] = hashlib.sha256(
                self.nlo_born_data.encode('utf-8')).hexdigest()
        if self.nlo_ewsudakov_data:
            payload['nlo_ewsudakov_data'] = hashlib.sha256(
                self.nlo_ewsudakov_data.encode('utf-8')).hexdigest()
        encoded = json.dumps(payload, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(encoded).hexdigest()

    def edit_process_fingerprint(self):
        """Write the per-library identity and the UMAMI order and external-leg tables."""
        me = self.matrix_elements[0]
        process = me.get('processes')[0]
        model = process.get('model')
        orders, _ = me.get_split_orders_mapping()
        names = list(process.get('split_orders'))
        selected = self.split_orders_info()
        powers = [order[i] for i in range(len(names)) for order in orders]
        qed = [order[names.index('QED')] for order in orders] if 'QED' in names else []
        legs = process.get('legs_with_decays')
        particles = [model.get_particle(leg.get('id')) for leg in legs]
        charges = [particle.get_charge() for particle in particles]
        # get_meta has no flavour argument. Only expose unambiguous leg data.
        physical_legs = (len(self.physical_flavor_rows()) == 1
                         and not getattr(self, 'use_crossing', False)
                         and not any(isinstance(charge, tuple) for charge in charges))
        ew_resolved = orders and ('QED' in names or 'QED' not in model.get('coupling_orders'))
        tagged = sum(leg.get('id') == 22 and dict.get(leg, 'is_tagged', False) for leg in legs)
        scheme = ''
        if model.get('startfromalpha0'):
            scheme = 'alpha(0)'
        elif model.get('name').lower().startswith('loop_qcd_qed_sm_gmu'):
            scheme = 'G_mu'
        arrays = {
            'int powers': powers or [0],
            'int qed': qed or [0] * max(1, len(orders)),
            'bool selected': ['true' if keep else 'false' for keep in
                              (selected['chosen'] if selected else [True])],
            'int colors': [particle.get_color() for particle in particles],
            'double charges': [0 if isinstance(q, tuple) else float(q) for q in charges],
        }
        lines = ['#pragma once', '#define MADMATRIX_PROCESS_FINGERPRINT "%s"' %
                 self.process_fingerprint(), 'namespace UmamiOrders {',
                 'constexpr char names[] = %s;' % json.dumps(','.join(names)),
                 'constexpr char alphaScheme[] = %s;' % json.dumps(scheme),
                 'constexpr bool resolved = %s;' % ('true' if orders else 'false'),
                 'constexpr bool hasQED = %s;' % ('true' if any(qed) else 'false'),
                 'constexpr bool ewResolved = %s;' % ('true' if ew_resolved else 'false'),
                 'constexpr bool physicalLegs = %s;' % ('true' if physical_legs else 'false'),
                 'constexpr int taggedPhotons = %d;' % tagged]
        for decl, values in arrays.items():
            lines.append('constexpr %s[] = { %s };' %
                         (decl, ', '.join(map(str, values))))
        lines.append('}')
        with open(pjoin(self.path, 'process_fingerprint.h'), 'w') as stream:
            stream.write('\n'.join(lines) + '\n')
    _blas_available = None
    _blas_flags = ''

    @classmethod
    def blas_is_available(cls):
        """Whether a BLAS carrying SYMM can be linked, asked once. The probe
        goes through gfortran, which is the compiler MG5 already knows it has;
        the flags it settles on are the ones the C++ link line needs too."""

        if cls._blas_available is None:
            import subprocess, tempfile, shutil
            probe = ("      PROGRAM P\n"
                     "      DOUBLE PRECISION A(1,1),B(1,1),C(1,1)\n"
                     "      A=1D0\n      B=1D0\n      C=0D0\n"
                     "      CALL DSYMM('L','U',1,1,1D0,A,1,B,1,0D0,C,1)\n"
                     "      END\n")
            work = tempfile.mkdtemp()
            cls._blas_available = False
            cls._blas_flags = ''
            try:
                src = os.path.join(work, 'p.f')
                open(src, 'w').write(probe)
                for flags in ('-framework Accelerate', '-lblas'):
                    try:
                        out = subprocess.call(
                            ['gfortran', src, '-o', os.path.join(work, 'p')]
                            + flags.split(),
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
                    except OSError:
                        break
                    if out == 0:
                        cls._blas_available = True
                        cls._blas_flags = flags
                        break
            finally:
                shutil.rmtree(work, ignore_errors=True)
        return cls._blas_available

    @classmethod
    def blas_available_flags(cls):
        """What a BLAS carrying SYMM needs on the link line, empty when there
        is none. This only asks whether one is there; whether a given process
        takes it is cpp_blas_wanted_for."""

        if not cls.blas_is_available():
            return ''
        return cls._blas_flags

    # AV - new method
    def split_orders_info(self):
        """The squared split-order tables for this process, or None.

        None means the process has no '^2' constraint, and then every hole this
        fills reproduces the code that was written before split orders existed
        -- which is how the default path stays byte-for-byte what it was.
        """
        if not hasattr(self, '_split_orders_info'):
            from madgraph.iolibs.export_v4 import split_order_tables
            self._split_orders_info = split_order_tables(self.matrix_elements[0])
            if self.nlo_real_order_blocks and self._split_orders_info:
                # NLO libraries supply every local order. Only the FKS caller
                # selects physical NLO contributions; ordinary LO keeps its mask.
                self._split_orders_info = dict(self._split_orders_info,
                    chosen=[True] * len(self._split_orders_info['chosen']))
        return self._split_orders_info

    def split_orders_active(self):
        """Whether the jamps carry an amplitude-order index at all.

        A single amplitude order is the same code as none: the pair loop of the
        color sum has one term, so it is left switched off rather than writing
        a 1x1 interference matrix."""
        so = self.split_orders_info()
        return bool(so) and so['nampso'] > 1

    # AV - new method
    @classmethod
    def cpp_blas_wanted_for(cls, ncolor):
        """Whether the C++ color sum goes through a host BLAS: only when one
        carrying SYMM can be linked, and when the color matrix is big enough
        that the call is worth setting up. With BLAS off nothing is written
        out, so color_sum.cc and CPPProcess.cc are character for character the
        files written before any of this existed."""
        if not cls.blas_is_available():
            return False
        return ncolor >= cls.blas_min_ncolor

    def cpp_blas_wanted(self):
        # The BLAS color sum multiplies a single jamp vector per helicity by the
        # color matrix. With the jamps split by amplitude order the sum is a
        # pair loop instead, so the scalar color sum is used for those.
        if self.split_orders_active():
            return False
        return self.cpp_blas_wanted_for(
            max(1, len(self.matrix_elements[0].get('color_basis'))))

    # AV - new method
    def get_sqso_table_lines(self):
        """The interference matrix and the squared-order mask, as C++ tables.

        sqSoIndex[m][n] is the Fortran SQSOINDEX: the squared order a pair of
        amplitude orders lands in. It is symmetric because a squared order is
        the SUM of the two amplitude orders, which is what lets color_sum_cpu
        mask on it and still get a real answer."""
        so = self.split_orders_info()
        lines = []
        lines.append('  // The squared order each pair of amplitude orders'
                     ' contributes to (symmetric)')
        # __device__: the GPU color sum reads them in a kernel (an empty macro
        # on the CPU backends), as for madmatrix::icolamp
        lines.append('  __device__ constexpr int sqSoIndex[nampso][nampso] = {')
        lines.append(',\n'.join('    { %s }' % ', '.join(str(i) for i in row)
                                for row in so['sqsoindex']))
        lines.append('  };')
        lines.append('  // The squared orders the process asked for:')
        for k, (name, keep) in enumerate(zip(so['names'], so['chosen'])):
            lines.append('  //   %d) %s%s' % (k, name,
                                              '' if keep else '   [dropped]'))
        lines.append('  __device__ constexpr bool chosenSqso[nsqampso] = { %s };'
                     % ', '.join('true' if k else 'false'
                                 for k in so['chosen']))
        return '\n'.join(lines)

    # generate process specific color matrix + channel/config maps - algo is backend owned
    def edit_colordata(self):
        """Generate ColorData.h"""
        ###misc.sprint('Entering OneProcessExporterMadMatrix.edit_colordata')
        template = open(pjoin(self.template_path,'madmatrix','ColorData.h'),'r').read()
        replace_dict = {}
        # Extract the color matrix
        replace_dict['color_matrix_lines'] = self.get_color_matrix_lines(self.matrix_elements[0])
        # backend/{cpu,simd}/color_sum.cc always compiles the BLAS path (it is
        # only ever built, never process-specific); this constexpr, not this
        # file's %-substitution, is what picks it at compile time per process.
        replace_dict['should_use_blas'] = 'true' if self.cpp_blas_wanted() else 'false'
        # A process whose '^2' constraint leaves more than one amplitude split
        # order pairs its jamps in the color sum instead (color_sum_cpu_splitorders
        # in backend/{cpu,simd}/color_sum.cc, selected at compile time from
        # ProcessData::nampso: those files are compiled once per P* directory).
        if self.split_orders_active():
            replace_dict['sqso_tables'] = self.get_sqso_table_lines()
        else:
            replace_dict['sqso_tables'] = '\n'.join([
                '  __device__ constexpr int sqSoIndex[nampso][nampso] = { { 0 } };',
                '  __device__ constexpr bool chosenSqso[nsqampso] = { true };'])

        # we don't sort self.multi_channel_map, and we rely on MadSpace sorting
        # so, diagrams there may be unsorted
        config_subproc_map_C = self.multi_channel_map.values() # this has C-indexing
        config_subproc_map = [] # this has Fortran indexing
        for config in config_subproc_map_C:
            config_subproc_map.append([c+1 for c in config])

        # The following five lines from OneProcessExporterCPP.get_sigmaKin_lines (using OneProcessExporterCPP.get_icolamp_lines)
        iconfig_to_diag = {}
        diag_to_iconfig = {}
        iconfig = 0
        for config in config_subproc_map:
            if set(config) == set([0]):
                continue
            iconfig += 1
            iconfig_to_diag[iconfig] = config[0] 
            diag_to_iconfig[config[0]] = iconfig


        # Note that if the last diagram is/are not mapped to a channel nb_diag 
        # will be smaller than the true number of diagram. This is fine for color
        # but maybe not for something else.
        nb_diag = max(config[0] for config in config_subproc_map)
        ndigits = str(int(math.log10(nb_diag))+1+1) # the additional +1 is for the -sign
        # Output which diagrams correspond to a channel to get information for valid color
        lines = []
        for diag in range(1, nb_diag+1):
            if diag in diag_to_iconfig:
                iconfigf = diag_to_iconfig[diag]
                iconfigftxt = '%i'%iconfigf
            else:
                iconfigf = -1
                iconfigftxt = '-1 (diagram with no associated iconfig for single-diagram enhancement)'
            text = '    %(iconfigf){0}i, // DIAGRAM=%(diag)-{0}i --> ICONFIG=%(iconfigftxt)s'.format(ndigits)
            lines.append(text % {'diag':diag-1, 'iconfigf':iconfigf, 'iconfigftxt':iconfigftxt}) # diag - 1 is to follow MadSpace indexing
        replace_dict['channelc2iconfig_lines'] = '\n'.join(lines)

        replace_dict['nb_channel'] = len(self.active_color_map)
        # here I can do the conversion in between the active color map and true, false, and obtain a C++ compatible thing immediately
        replace_dict['nb_diag'] = nb_diag
        # icolamp is the mask of the color flows allowed for a config, and the
        # selection walks it over ncolor_flow entries, so it is dimensioned on
        # the flow basis -- which is larger than the color basis itself when
        # the color sum runs on the DDM one
        nb_color = max(1, len(self.color_flow_basis))
        replace_dict['nb_color'] = nb_color
        # AV extra formatting (e.g. gg_tt was "{{true,true};,{true,false};,{false,true};};")
        ###misc.sprint(replace_dict['is_LC'])
        text=', // ICONFIG=%-{0}i <-- DIAGRAM=%i'.format(ndigits)
        icolamp = []
        for iconfigc, active in enumerate(self.active_color_map):
            icolamp_text = "    { " + ", ".join(["true" if i in active else "false" for i in range(nb_color)]) + "}"
            icolamp_text += text % (iconfigc+1, iconfig_to_diag[iconfigc+1]-1) # diag - 1 is to follow MadSpace indexing
            icolamp.append(icolamp_text)
        replace_dict['is_LC'] = '\n'.join(icolamp)

        # Canonical colour-flow code of each colour flow -- baked so the ME can
        # return the self-describing code (the MG7 colour encoding) instead of a
        # raw flow index. Same encoding as the fortran output / subprocesses.json
        # (get_color_code_tables); valid==false leaves the flows to the fallback.
        codes = None
        if self.color_basis:
            n_initial = self.matrix_element.get_nexternal_ninitial()[1]
            legs = self.process.get_legs_with_decays()
            repr_dict = {leg.get("number"):
                         self.model.get_particle(leg.get("id")).get_color()
                         * (-1) ** (1 + leg.get("state")) for leg in legs}
            # This is about colour FLOWS, so always the trace basis: with the
            # DDM basis the elements are products of f's and have no single
            # flow each (color_flow_decomposition raises on it). get_flow_basis
            # returns the basis itself when the colour sum is not on DDM.
            color_flow_dicts = self.color_flow_basis.color_flow_decomposition(
                repr_dict, n_initial)
            codes, _slots = self.get_color_code_tables(color_flow_dicts, legs)
        if codes is None:
            replace_dict['colorflowcode_valid'] = 'false'
            replace_dict['colorflowcode_lines'] = '\n'.join(
                '    0, // colour flow %d (no usable code -- use the tag table)'
                % i for i in range(nb_color))
        else:
            replace_dict['colorflowcode_valid'] = 'true'
            replace_dict['colorflowcode_lines'] = '\n'.join(
                '    %d, // colour flow %d' % (c, i)
                for i, c in enumerate(codes))
        # NB: ColorData.h is opened only once the whole content is built, so a
        # failure above cannot leave a truncated (0 byte) header behind -- which
        # then looks like a silently skipped process at build time.
        ff = open(pjoin(self.path, 'ColorData.h'),'w')
        ff.write(template % replace_dict)
        ff.close()

    def helamps_header(self):
        """HelAmps_<model>.h, or HelAmps_<model>_fd.h for the FD processes of
        an output whose processes are in two gauges."""

        gauge = self.matrix_elements[0].get('processes')[0].get_gauge()
        return 'HelAmps_%s%s.h' % (self.model_name,
                                   '_' + gauge.lower() if gauge else '')

    # AV - overload the export_cpp.OneProcessExporterCPP method (add debug printout and truncate last \n)
    # [*NB export_cpp.UFOModelConverterGPU.write_process_h_file is not called!*]
    def write_process_h_file(self, writer):
        """Generate final CPPProcess.h"""
        ###misc.sprint('Entering OneProcessExporterMadMatrix.write_process_h_file')
        replace_dict = super().write_process_h_file(False)
        try:
            replace_dict['helamps_h'] = open(pjoin(self.path, os.pardir, os.pardir,'src',self.helamps_header())).read()
        except FileNotFoundError:
            replace_dict['helamps_h'] = "\n#include \"../../src/%s\"" % self.helamps_header()

        replace_dict['process_file_name'] = self.name.upper()

        if writer:
            file = self.read_template_file(self.process_template_h) % replace_dict
            # Write the file
            writer.writelines(file, formatting=False)
        else:
            return replace_dict

    # AV - replace the export_cpp.OneProcessExporterCPP method (replace HelAmps.cu by HelAmps.cc)
    def write_process_cc_file(self, writer):
        """Write the class member definition (.cc) file for the process described by matrix_element"""
        replace_dict = super().write_process_cc_file(False)
        ###replace_dict['hel_amps_def'] = '\n#include \"../../src/HelAmps_%s.cu\"' % self.model_name
        replace_dict['hel_amps_h'] = '#include \"%s\"' % self.helamps_header() # AV
        if writer:
            file = self.read_template_file(self.process_template_cc) % replace_dict
            # Write the file
            writer.writelines(file, formatting=False)
        else:
            return replace_dict

    # AV - replace the export_cpp.OneProcessExporterCPP method (fix fptype and improve formatting)
    def set_color_flow_lines_cpp(self, matrix_element, replace_dict):
        """Fill in replace_dict everything the process template needs to know
        about the color flow basis.

        For a fully adjoint (multi-gluon) process the color sum can be done on
        the (n-2)! Del Duca-Dixon-Maltoni basis, but a color flow still has to
        be picked among the (n-1)! trace structures. The trace jamps are then
        not built from the amplitudes but obtained from the DDM ones through
        the Kleiss-Kuijf relations, which is (n-1) times cheaper."""

        color_basis = matrix_element.get('color_basis')
        flow_basis = color_basis.get_flow_basis() if color_basis else None

        # A color flow is picked from the WHOLE amplitude, so when the jamps are
        # split by amplitude order the flow is built from their sum: the color
        # flow amplitude of flow i is sum_M jamp_M[i], and squaring that gives
        # back exactly today's jamp2 when there is a single amplitude order.
        # (The squared-order mask is deliberately not applied here: this weight
        # only chooses which color flow to write out, it is not an observable.)
        so = self.split_orders_info()
        split = bool(so) and so['nampso'] > 1
        jamp_src = 'jamp_sv'
        so_lines = []
        if split:
            jamp_src = 'jampso_sv'
            so_lines = ['',
                        '      // The color flows of the whole amplitude: the'
                        ' jamps of every',
                        '      // amplitude split order summed back together'
                        ' (see color_sum.cc,',
                        '      // which instead keeps them apart and pairs'
                        ' them)',
                        '      cxtype_sv jampso_sv[ncolor] = {};',
                        '      for( int icol = 0; icol < ncolor; icol++ )',
                        '        for( int iao = 0; iao < nampso; iao++ )',
                        '          jampso_sv[icol] += jamp_sv[iao * ncolor +'
                        ' icol];']

        if flow_basis is None or flow_basis is color_basis:
            replace_dict['ncolor_flow'] = replace_dict['ncolor']
            replace_dict['jampflow_lines'] = '\n'.join(so_lines)
            replace_dict['jamp_flow'] = jamp_src
            replace_dict['jamp_flow_col'] = '%s[icol]' % jamp_src
            return

        projection = color_basis.get_flow_projection()
        lines = so_lines + ['',
                 '      // The color flow jamps, rebuilt from the ones entering',
                 '      // the color sum through the Kleiss-Kuijf relations',
                 '      cxtype_sv jampf_sv[ncolor_flow] = {};']
        for i, coeff_list in enumerate(projection):
            terms = ''.join('%s%s[%d]' % (self.coeff(coefficient[0],
                                                     coefficient[1],
                                                     coefficient[2],
                                                     coefficient[3]),
                                          jamp_src,
                                          number - 1)
                            for coefficient, number in coeff_list)
            lines.append('      jampf_sv[%d] = %s;' % (i, terms if terms
                                                       else 'cxzero_sv()'))

        replace_dict['ncolor_flow'] = max(1, len(flow_basis))
        replace_dict['jampflow_lines'] = '\n'.join(lines)
        replace_dict['jamp_flow'] = 'jampf_sv'
        replace_dict['jamp_flow_col'] = 'jampf_sv[icol]'

        logger.debug('Color sum on %d DDM structures, color flow on %d trace '
                     'structures (%d Kleiss-Kuijf terms)',
                     replace_dict['ncolor'], replace_dict['ncolor_flow'],
                     sum(len(row) for row in projection))

    def get_color_matrix_lines(self, matrix_element):
        """Return the color matrix definition lines for this matrix element. Split rows in chunks of size n."""
        if not matrix_element.get('color_matrix'):
            return '\n'.join([
                '  static constexpr fptype_colour colorDenom[1] = {1.};',
                '  static constexpr fptype_colour colorMatrix[1][1] = {1.};'])
        else:
            color_denominators = matrix_element.get('color_matrix').\
                                                 get_line_denominators()
            num_lists = [matrix_element.get('color_matrix').
                             get_line_numerators(index, denominator)
                         for index, denominator
                         in enumerate(color_denominators)]
            ncolor = len(color_denominators)
            denom_string = '  static constexpr fptype_colour colorDenom[ncolor] = { %s }; // 1-D array[%i]' \
                           % ( ', '.join(['%i' % denom for denom in color_denominators]), ncolor )
            matrix_strings = ['{ %s }' % ', '.join(['%d' % i for i in num_list])
                              for num_list in num_lists]
            matrix_string = '  static constexpr fptype_colour colorMatrix[ncolor][ncolor] = '
            if len( matrix_strings ) > 1:
                matrix_string += '{\n    ' + ',\n    '.join(matrix_strings) + ' };'
            else:
                matrix_string += '{ ' + matrix_strings[0] + ' };'
            matrix_string += ' // 2-D array[%i][%i]' % ( ncolor, ncolor )
            denom_comment = '\n  // The color denominators (initialize all array elements, with ncolor=%i)\n  // [NB do keep \'static\' for these constexpr arrays, see issue #283]\n' % ncolor
            matrix_comment = '\n  // The color matrix (initialize all array elements, with ncolor=%i)\n  // [NB do keep \'static\' for these constexpr arrays, see issue #283]\n' % ncolor
            denom_string = denom_comment + denom_string
            matrix_string = matrix_comment + matrix_string
            return '\n'.join([denom_string, matrix_string])

    # AV - replace the export_cpp.OneProcessExporterCPP method (improve formatting)
    def get_initProc_lines(self, matrix_element, color_amplitudes):
        """initProc_lines for CPPProcess::initProc: a generated pointer-to-member table read by gatherFptype() (see Parameters.h)."""
        masses = [part.get('mass') for part in matrix_element.get_external_wavefunctions()]
        return ('// Set external particle masses for this matrix element\n'
                '    static constexpr ' + self.fpmodel + ' Parameters::* const massMembers[npar] = {\n'
                '      &Parameters::' + ',\n      &Parameters::'.join(masses) + '\n'
                '    };\n'
                '    fptype tMasses[npar];\n'
                '    gatherFptype( m_pars.get(), massMembers, tMasses );\n'
                '    m_masses.assign( tMasses, tMasses + npar );')

    # Companion to get_initProc_lines: the same external-mass list, but pushed into an
    # arbitrary "masses" vector instead of m_masses, for CPPProcess::refreshExternalMasses()
    # (called after umami_set_parameter() overrides a mass so UMAMI_META_MASSES stays in sync;
    # see madgraph/iolibs/template_files/madmatrix/umami.cc).
    def get_refresh_external_masses_lines(self, matrix_element):
        """Get refreshExternalMasses_lines for function definition for CPPProcess::refreshExternalMasses"""
        lines = ['    // Set external particle masses for this matrix element']
        for part in matrix_element.get_external_wavefunctions():
            lines.append('    masses.push_back( m_pars->%s );' % part.get('mass'))
        return '\n'.join(lines)

    # AV - replace the export_cpp.OneProcessExporterCPP method (fix helicity order and improve formatting)
    def get_helicity_matrix(self, matrix_element):
        """Return the Helicity matrix definition lines for this matrix element"""
        helicity_line = '  static constexpr short helicities[ncomb][npar] = {\n    '; # AV (this is tHel)
        helicity_line_list = []
        for helicities in matrix_element.get_helicity_matrix(allow_reverse=True): # AV was False: different order in Fortran and madmatrix! #569
            helicity_line_list.append( '{ ' + ', '.join(['%d'] * len(helicities)) % tuple(helicities) + ' }' ) # AV
        return helicity_line + ',\n    '.join(helicity_line_list) + ' };' # AV

    def get_flavor_matrix(self, matrix_element):
        """Return the flavor matrix definition lines for this matrix element"""
        # Emitted at namespace scope (file-local linkage), so the host-side table
        # is visible to both the CPPProcess constructor and CPPProcess::flavorPDG.
        model = matrix_element.get('processes')[0].get('model')
        merged = model.get('merged_particles') or {}
        all_pdgs = [l.get('id') for l in
                    matrix_element.get('processes')[0].get('legs_with_decays')]

        flavor_line = '  static constexpr short flavors[nmaxflavor][npar] = {\n    '; # (this is tFlavors)
        flavor_line_list = []
        for flavors in self.runtime_flavor_groups(matrix_element):
            # get only the index 0 one because the other ones have same matrix element.
            # These values are used at runtime as 0-based indices into the per-flavor
            # FLV_COUPLING arrays (partner1/partner2/value, size max_flavor).  A
            # merged leg's entry is the *physical PDG* of its flavor, so convert it
            # to the 0-based position inside the merged group; an unmerged leg maps
            # to 0.  Subtracting 1 directly only worked for the light quarks, whose
            # PDG (1..4) equals the position; for a merged lepton/neutrino it gave an
            # out-of-range index (e.g. 15 for nu_tau) -> out-of-bounds read (segfault).
            cpp_flavors = []
            for j, flv in enumerate(flavors[0]):
                raw = all_pdgs[j]
                if abs(raw) in merged:
                    cpp_flavors.append(list(merged[abs(raw)]).index(abs(flv)))
                else:
                    cpp_flavors.append(0)
            flavor_line_list.append( '{ ' + ', '.join('%d' % v for v in cpp_flavors) + ' }' )
        out = flavor_line + ',\n    '.join(flavor_line_list) + ' };'
        # Companion table with the true signed PDG ids of each flavor
        # combination (same convention as the PDG lines printed by the
        # Fortran/C++ standalone 'check' drivers); used by CPPProcess::flavorPDG.
        pdg_line_list = [
            '{ ' + ', '.join('%d' % value for value in row) + ' }'
            for row in self.physical_flavor_rows()]
        out += ('\n  static constexpr int flavorPDGs[nmaxflavor][npar] = {\n    ' +
                ',\n    '.join(pdg_line_list) + ' };')
        return out

    def physical_flavor_rows(self):
        """Signed PDG rows in exactly the order of UMAMI flavour indices."""
        matrix_element = self.matrix_elements[0]
        model = matrix_element.get('processes')[0].get('model')
        merged = model.get('merged_particles') or {}
        all_pdgs = [leg.get('id') for leg in
                    matrix_element.get('processes')[0].get(
                        'legs_with_decays')]
        rows = []
        for flavors in self.runtime_flavor_groups(matrix_element):
            row = []
            for index, flavor in enumerate(flavors[0]):
                raw = all_pdgs[index]
                if abs(raw) in merged:
                    row.append(flavor if raw >= 0 else -flavor)
                else:
                    row.append(raw)
            rows.append(row)
        return rows

    def runtime_flavor_groups(self, matrix_element=None):
        """Flavour groups represented by generated zero-based ABI indices."""
        matrix_element = matrix_element or self.matrix_elements[0]
        if getattr(self, 'physical_flavor_indices', False):
            return [[flavor] for flavor in
                    matrix_element.get_external_flavors()]
        groups = [list(group) for group in
                  matrix_element.get_external_flavors_with_iden()]
        return groups

    def get_reset_jamp_lines(self, color_amplitudes):
        """Get lines to reset jamps"""
        ret_lines = ""
        return ret_lines

    # ------------------------------------------------------------------
    # Crossing symmetry (extended flavor id) for the madmatrix
    # CPU-SIMD backend. Mirrors export_cpp.get_crossing_replace_dict and the
    # fortran path but adapted to the SIMD structure of this backend: the
    # per-event momentum permutation lives in calculate_jamps (emitted into
    # EvaluateDiagrams.inc by the helas writer, gated by use_crossing_ic), while
    # the crossing-aware good-helicity scan, the per-lane helicity loop, the
    # per-event denominator and the crossed selected helicity are generic code
    # in backend/{cpu,simd}/SigmaKin.cc. Only the per-process DATA they read is
    # written here, into ProcessTables.h, plus the crossed CPPProcess::flavorPDG
    # body. With self.use_crossing False, ProcessTables::use_crossing is false,
    # the tables are zero placeholders and every crossing branch of SigmaKin.cc
    # is discarded at compile time. That is --use_crossing=False, a process
    # pinning an s-channel, and a matrix element that records no crossed
    # subprocess (see ProcessExporterMG7.generate_subprocess_directory): only
    # the identity could be asked for, and the plain path computes it.
    # ------------------------------------------------------------------
    def crossing_rows_on_shell(self, matrix_element):
        """Per crossing-table row, 1 when the points of the base process (its
        masses, slot by slot: RAMBO in umami_initialize, check_sa) are on shell
        for that crossing, i.e. input slot k and the base leg it is fed to
        (D[k]) carry the same mass; 0 when a massive leg moves into a slot of
        another mass. That happens with the recorded crossings of the default
        mode too, whenever one process definition puts the massive particle on
        both sides: `define q = g t t~; generate q q > q q` records g t > g t
        on g g > t t~, and `define q = u u~; define x = g z; generate
        q x > q x QED=1 QCD=1` records u z > u g on u g > u z.
        --crossing_table=all adds more (p p > z j with the z moved into the
        initial state). Such a row gets scan points of its own masses
        (xmass_slot_tab, scan_points in umami.cc)."""
        masses = [wf.get('mass') for wf in matrix_element.get_external_wavefunctions()]
        return [int(all(masses[k] == masses[row.D[k]] for k in range(len(masses))))
                for row in self.get_crossing_table(matrix_element)]

    def get_madmatrix_crossing_tables(self, matrix_element):
        """ProcessTables.h 'crossing_tables' and CPPProcess.cc 'flavorpdg_body'."""

        header = (
            "    // ---- Crossing symmetry (extended id = K*nmaxflavor + flav) ----\n"
            "    // K is a row of this matrix element's crossing table (row 0 the\n"
            "    // identity), written by the exporter from the crossings it records\n"
            "    // (export_v4 get_crossing_table): a slot permutation stored in both\n"
            "    // views (cross_gather / cross_pinv below) plus the initial-state\n"
            "    // spin*colour average of the process each row crosses into. The\n"
            "    // per-leg tables let backend/<variant>/SigmaKin.cc rebuild the\n"
            "    // crossed denominator and the crossed helicity code.\n")
        nexternal = matrix_element.get_nexternal_ninitial()[0]

        def arr(vals):
            return '{ ' + ', '.join(str(v) for v in vals) + ' }'

        if not getattr(self, 'use_crossing', False):
            identity = arr(range(nexternal))
            ones = arr([1] * nexternal)
            tables = header + (
                "    constexpr bool use_crossing = false; // no crossing folded in: the identity only\n"
                "    constexpr int ncross = 1;\n"
                "    __device__ constexpr int xperm_tab[ProcessData::npar] = %(identity)s;\n"
                "    __device__ constexpr int xsgn_tab[ProcessData::npar] = %(ones)s;\n"
                "    __device__ constexpr int xpinv_tab[ProcessData::npar] = %(identity)s;\n"
                "    __device__ constexpr int xsgni_tab[ProcessData::npar] = %(ones)s;\n"
                "    __device__ constexpr int xspincol_tab[ncross] = {};\n"
                "    constexpr int xspincol_host_tab[ncross] = {};\n"
                "    constexpr int xonshell_tab[ncross] = { 1 };\n"
                "    constexpr int xmass_slot_tab[ProcessData::npar] = %(identity)s;\n"
                "    __device__ constexpr int ids_base[ProcessData::npar] = {};\n"
                "    __device__ constexpr int antipid_base[ProcessData::npar] = {};\n"
                "    __device__ constexpr int countable_tab[ProcessData::npar] = {};\n"
                "    __device__ constexpr int ident_resonance_tab[ProcessData::nmaxflavor] = {};\n"
                "    constexpr int xhel_maxhel = 1;\n"
                "    __device__ constexpr int xhel_nhstate[ProcessData::npar] = {};\n"
                "    __device__ constexpr int xhel_states[ProcessData::npar * xhel_maxhel] = {};\n"
            ) % {'identity': identity, 'ones': ones}
            return {'crossing_tables': tables,
                    'flavorpdg_body': '    return flavorPDGs[iflavor][ipar];'}

        import madgraph.iolibs.export_v4 as export_v4
        import madgraph.iolibs.crossing_table as crossing_table
        Fort = export_v4.ProcessExporterFortran
        me = matrix_element
        tables = Fort.compute_crossing_tables(self, me)
        table = self.get_crossing_table(me)

        # Per-leg helicity states used to re-encode a crossed helicity config
        # into its canonical code: the lists the cHel/tHel table itself is
        # built from (get_helicity_matrix, allow_reverse=True), which are also
        # the ones the fortran ENCODE_HEL STATES table uses
        # (ProcessExporterFortran._helstate_data), so that the code IS the row
        # of that table. allow_reverse=True is NOT optional:
        # get_helicity_states reverses the list for an ANTIparticle leg, so
        # with allow_reverse=False every such leg's digit lookup is off by one
        # state and the code comes out wrong: for u u~ > t t~ legs 1 and 4 give
        # (+1,-1) not (-1,+1), and all 16 rows mis-encode. A polarized leg
        # never gets here (it breaks crossing symmetry), but its list would be
        # the restricted one, exactly as in the table.
        hstates = [list(s) for s in me.get_helicity_per_particle()]
        hnstate = [len(s) for s in hstates]
        maxhel = max(hnstate) if hnstate else 1
        # Per crossing row K and crossed slot k, the states its code digit runs
        # over: those of the CROSSED process itself, so that the reported code
        # is the crossed process's own canonical code -- the one its expanded
        # output reports, and the one the madevent output writes for a routed
        # event (export_v4 _crossed_helicity_relabel, its XDST table). Slot k
        # carries base leg D[k], and an external wavefunction's PDG is the
        # all-outgoing one, which a crossing leaves alone (a leg changing side
        # is conjugated twice), so slot k's own states are hstates[D[k]], in
        # that order. Row 0 is the base's own table.
        xnhstate, states_flat = [], []
        for row in table:
            for k in range(nexternal):
                use = hstates[row.D[k]]
                xnhstate.append(len(use))
                states_flat.extend(use[i] if i < len(use) else 0
                                   for i in range(maxhel))

        tables_text = header + (
            "    constexpr bool use_crossing = true;\n"
            "    constexpr int ncross = %(ncross)d;\n"
            "    // base-slot view: base slot b takes the momentum of input slot\n"
            "    // xperm_tab[K*npar+b], NSF sign xsgn_tab[K*npar+b]\n"
            "    __device__ constexpr int xperm_tab[ncross * ProcessData::npar] = %(xperm)s;\n"
            "    __device__ constexpr int xsgn_tab[ncross * ProcessData::npar] = %(xsgn)s;\n"
            "    // input-slot view: input slot k is fed to base slot\n"
            "    // xpinv_tab[K*npar+k], charge conjugated when xsgni_tab is -1\n"
            "    __device__ constexpr int xpinv_tab[ncross * ProcessData::npar] = %(xpinv)s;\n"
            "    __device__ constexpr int xsgni_tab[ncross * ProcessData::npar] = %(xsgni)s;\n"
            "    // initial-state spin*colour average of the crossed process\n"
            "    __device__ constexpr int xspincol_tab[ncross] = %(xspincol)s;\n"
            "    // host copy of xspincol_tab: the GPU good-helicity scan skips a row\n"
            "    // of 0 (a placeholder naming no process), as backend/cpu does\n"
            "    constexpr int xspincol_host_tab[ncross] = %(xspincol)s;\n"
            "    // 1 when the points of the base process are on shell for the row: no\n"
            "    // massive leg moves into a slot of another mass (host only: picks the\n"
            "    // good-helicity scan points of the row, scan_points in umami.cc, and\n"
            "    // the --hel_recycling probe's off-shell list in SigmaKin.cc)\n"
            "    constexpr int xonshell_tab[ncross] = %(xonshell)s;\n"
            "    // host copy of xpinv_tab: input slot k of row K carries the mass of\n"
            "    // base slot xmass_slot_tab[K*npar+k], the masses the good-helicity\n"
            "    // scan makes the row's own points at (choose_good_helicities, umami.cc)\n"
            "    constexpr int xmass_slot_tab[ncross * ProcessData::npar] = %(xpinv)s;\n"
            "    // per-leg flavor-group representative PDG, and its charge conjugate\n"
            "    __device__ constexpr int ids_base[ProcessData::npar] = %(ids_base)s;\n"
            "    __device__ constexpr int antipid_base[ProcessData::npar] = %(antipid_base)s;\n"
            "    // 1 for a single external leg, 0 for a decay-block leaf (whose symmetry\n"
            "    // is resonance-level: ident_resonance_tab, see ident_cross)\n"
            "    __device__ constexpr int countable_tab[ProcessData::npar] = %(countable)s;\n"
            "    // identical-particle factor of the decays, for each flavor: a crossing\n"
            "    // does not change it\n"
            "    __device__ constexpr int ident_resonance_tab[ProcessData::nmaxflavor] = %(ident_resonance)s;\n"
            "    // per crossing row and slot, the helicity states of the reported\n"
            "    // (crossed) code: xhel_states[(K*npar+k)*xhel_maxhel + d] is digit d of\n"
            "    // slot k, the slot's first digit the most significant (allow_reverse=True\n"
            "    // order, see the exporter). Row 0 is the base helicity table.\n"
            "    constexpr int xhel_maxhel = %(maxhel)d;\n"
            "    __device__ constexpr int xhel_nhstate[ncross * ProcessData::npar] = %(xnhstate)s;\n"
            "    __device__ constexpr int xhel_states[ncross * ProcessData::npar * xhel_maxhel] = %(xstates)s;\n"
        ) % {'ncross': len(table),
             'xperm': arr(table.flat('B')), 'xsgn': arr(table.flat('SB')),
             'xpinv': arr(table.flat('D')), 'xsgni': arr(table.flat('SD')),
             'xspincol': arr(table.spincol(tables['spincol_part'])),
             'xonshell': arr(self.crossing_rows_on_shell(me)),
             'ids_base': arr(tables['ids_base']),
             'antipid_base': arr(tables['antipid_base']),
             'countable': arr(tables['countable']),
             'ident_resonance': arr(
                 me.get_identical_flavor_factor(flavors[0], decays_only=True)
                 for flavors in self.runtime_flavor_groups(me)),
             'maxhel': maxhel, 'xnhstate': arr(xnhstate),
             'xstates': arr(states_flat)}

        # Crossed physical signed PDG per (extended id, leg), like the fortran
        # GET_PDG_FOR_FLAVOR: the PDG of the base leg input slot ipar is fed to,
        # charge conjugated when that leg changes side. The base PDGs are the
        # class REPRESENTATIVES -- the rows cFlavors / flavorPDGs are built from
        # (get_external_flavors_with_iden, members[0]) -- not the leading rows
        # of the physical flavor table, which name another process from three
        # merged flavors on.
        anti = crossing_table.make_anti(me.get('processes')[0].get('model'))
        reps = []
        for flav0, pdgs in Fort.crossing_base_entries(self, me, 'classes'):
            if flav0 == len(reps):
                reps.append(pdgs)
        base_pdg = [p for row in reps for p in row]
        # Host copies of the input-slot view: flavorPDG runs on the host, so
        # it must not read the __device__ tables of ProcessTables.h (a GPU
        # build only has their device copy).
        flavorpdg_body = (
            "    if ( iflavor < 0 || iflavor >= ncross * nmaxflavor ) return 0;\n"
            "    static const int base_pdg[nmaxflavor * npar] = %(base_pdg)s;\n"
            "    static const int base_antipdg[nmaxflavor * npar] = %(base_antipdg)s;\n"
            "    static const int pinv_h[ncross * npar] = %(pinv)s;\n"
            "    static const int sgn_h[ncross * npar] = %(sgn)s;\n"
            "    const int cross = iflavor / nmaxflavor;\n"
            "    const int flav0 = iflavor %% nmaxflavor;\n"
            "    const int src = pinv_h[cross * npar + ipar];\n"
            "    return ( sgn_h[cross * npar + ipar] == 1 ) ? base_pdg[flav0 * npar + src]\n"
            "                                               : base_antipdg[flav0 * npar + src];"
        ) % {'base_pdg': arr(base_pdg),
             'base_antipdg': arr([anti(p) for p in base_pdg]),
             'pinv': arr(table.flat('D')), 'sgn': arr(table.flat('SD'))}

        return {'crossing_tables': tables_text,
                'flavorpdg_body': flavorpdg_body}


# Standalone mode: P*/makefile points at the wrapper that also builds check_sa.exe
# (see ProcessExporterMadMatrixStandalone in output.py)
class OneProcessExporterMadMatrixStandalone(OneProcessExporterMadMatrix):

    p_makefile = 'madmatrix_standalone.mk'
    # madmatrix.density gives the extra scale (MadSpin), and check_sa.exe that of
    # the param card blocks
    evolves_running = True

#------------------------------------------------------------------------------------

import madgraph.core.helas_objects as helas_objects
import madgraph.iolibs.helas_call_writers as helas_call_writers

# AV - define a custom HelasCallWriter
# (NB: enable this via ProcessExporterMadMatrix.helas_exporter in output.py - this fixes #341)
class MadMatrixUFOHelasCallWriter(helas_call_writers.GPUFOHelasCallWriter,
                                  jamp_optimiser.JampOptimiser):
    """ A Custom HelasCallWriter """

    # Flavor-mask optimization: skip wavefunction/amplitude calls that vanish
    # for the selected flavor (see super_get_matrix_element_calls). Toggled by
    # the output command's --mask=True|False; default on.
    use_flavor_mask = True
    # Write the color flows through the shared sub-expressions the color-flow
    # optimisation finds, instead of one line per (color flow, amplitude) pair
    # (see build_jamp_plan). Toggled by --jamp_optim=True|False.
    jamp_optim = True
    # Set by the exporter for a subprocess whose GPU diagrams are cut into device
    # functions (--gpu_chunk): the shared sub-expressions span all the diagrams,
    # so its color flows are written one amplitude at a time
    jamp_direct = False
    # Look for those sub-expressions by whole orbits of the permutations
    # leaving the color basis invariant (see JampOptimiser). Toggled by
    # --jamp_orbit=True|False.
    jamp_orbit = True
    # Set by OneProcessExporterMadMatrix.direct_jamp_calls: every amplitude
    # straight into its color flows, as with --jamp_optim=False.
    jamps_direct = False
    # --hel_recycling. hr_orig: write the calls the way madevent's hel_recycle
    # reads them back (one call per line, every amplitude tagged //HRAMP with its
    # number and its legs' spins, and followed by what it adds to the per-row tables, with a ${row}
    # hole); see OneProcessExporterMadMatrix.hr_orig_calls. hr_probe: follow every
    # amplitude of the ordinary calls with MG_HR_PROBE_AMP, which only a warm-up
    # build (-DMG_HR_PROBE) compiles to anything, and put every wavefunction and
    # amplitude call under an MG_HR_WF/MG_HR_AMP guard, which only the GPU backend
    # compiles to anything: the per-helicity skipping of the amplitudes that
    # vanish (see backend/gpu/SigmaKin.cc). hr_gpu_graph is what that skipping
    # needs besides the warm-up's zero list: for each guarded wavefunction (code
    # order) and amplitude, the wavefunctions it reads.
    hr_orig = False
    hr_probe = False
    hr_gpu_graph = None
    # Class structure information
    #  - object
    #  - dict(object) [built-in]
    #  - PhysicsObject(dict) [in madgraph/core/base_objects.py]
    #  - HelasCallWriter(base_objects.PhysicsObject) [in madgraph/iolibs/helas_call_writers.py]
    #  - UFOHelasCallWriter(HelasCallWriter) [in madgraph/iolibs/helas_call_writers.py]
    #  - CPPUFOHelasCallWriter(UFOHelasCallWriter) [in madgraph/iolibs/helas_call_writers.py]
    #  - GPUFOHelasCallWriter(CPPUFOHelasCallWriter) [in madgraph/iolibs/helas_call_writers.py]
    #  - MadMatrixUFOHelasCallWriter(GPUFOHelasCallWriter, JampOptimiser)
    #      This class (JampOptimiser is in madgraph/iolibs/jamp_optimiser.py and
    #      brings the color-flow optimisation shared with the fortran exporter)


    def __init__(self, *args, **opts):

        self.wanted_ordered_dep_couplings = []
        self.wanted_ordered_indep_couplings = []
        self.wanted_ordered_flv_couplings = []

        # the following is based on the fact that model = args[0]
        # builds a map FLV_Coupling name : value to be used when writing
        # the HELAS
        model = args[0]
        self.propagator_parameters = running_propagator_parameters(model)
        self.flv_couplings_map = {}
        for interaction in model.interactions:
            all_couplings = interaction["couplings"]
            for coupling in all_couplings.values():
                if not isinstance(coupling, base_objects.FLV_Coupling):
                    continue
                self.flv_couplings_map[coupling.name] = coupling

        super().__init__(*args,**opts)

    def get_wavefunction_call(self, wavefunction):
        """Apply FKS's stable-external-particle width convention when asked.

        NLO output materialises external-particle widths as zero in its
        generated ``param_card.inc``. Internal propagators of the same species
        therefore also use zero (for example a radiating top in ``tt~g``).
        MadMatrix normally reads the physical width from the user card; the
        NLO-real lifecycle sets ``zero_width_parameters`` so its generated
        HELAS calls reproduce the authoritative FKS convention without
        changing ordinary LO output.
        """
        width = wavefunction.get('width')
        if width not in getattr(self, 'zero_width_parameters', set()):
            return super().get_wavefunction_call(wavefunction)
        particle = wavefunction.get('particle')
        particle.set('width', 'ZERO')
        try:
            return super().get_wavefunction_call(wavefunction)
        finally:
            particle.set('width', width)


    @contextlib.contextmanager
    def gauge_cache(self, gauge, model):
        """helas_call_writers.HelasCallWriter.gauge_cache, with the flavored
        couplings of that model known, and the ordered coupling list (which
        format_coupling leaves on the model it writes with) handed back to
        the session model for its Parameters."""

        session = self['model']
        for interaction in model.get('interactions'):
            for coupling in interaction['couplings'].values():
                if isinstance(coupling, base_objects.FLV_Coupling):
                    self.flv_couplings_map[coupling.name] = coupling
        with super().gauge_cache(gauge, model):
            yield self
        if hasattr(model, 'madmatrix_wanted_ordered_couplings'):
            session.madmatrix_wanted_ordered_couplings = \
                                        model.madmatrix_wanted_ordered_couplings
            del model.madmatrix_wanted_ordered_couplings

    # AV - replace helas_call_writers.GPUFOHelasCallWriter method (improve formatting of CPPProcess.cc)
    # [GPUFOHelasCallWriter.format_coupling is called by GPUFOHelasCallWriter.get_external_line/generate_helas_call]
    # [GPUFOHelasCallWriter.get_external_line is called by GPUFOHelasCallWriter.get_external]
    # [GPUFOHelasCallWriter.get_external (adding #ifdef CUDA) is called by GPUFOHelasCallWriter.generate_helas_call]
    # [GPUFOHelasCallWriter.generate_helas_call is called by UFOHelasCallWriter.get_wavefunction_call/get_amplitude_call]
    ###findcoupling = re.compile('pars->([-]*[\d\w_]+)\s*,')
    def format_coupling(self, call):
        """Format the coupling so any minus signs are put in front"""
        import re
        ###print(call) # FOR DEBUGGING
        model = self.get('model')
        newcoup = False
        if not hasattr(self, 'couplings2order'):
            self.couplings2order = {}
            self.params2order = {}
        if not hasattr(self, 'couporderdep'):
            self.couporderdep = {}
            self.couporderindep = {}
            self.couporderflv = {}      # independent (fixed) flavored couplings -> flvCOUPs
            self.couporderflv_dep = {}  # dependent (running-alphas) flavored couplings -> flvCOUPs_dep
        for coup in re.findall(self.findcoupling, call):
            if coup == 'ZERO':
                ###call = call.replace('pars->ZERO', '0.')
                call = call.replace('m_pars->ZERO', '0.') # AV
                continue
            sign = ''
            if coup.startswith('-'):
                sign = '-'
                coup = coup[1:]
            try:
                param = model.get_parameter(coup)
            except KeyError:
                param = False
            if param:
                alias = self.params2order
                aliastxt = 'PARAM'
                name = 'cIPD'
            elif model.is_running_coupling(coup):
                if coup not in self.wanted_ordered_dep_couplings: 
                    self.wanted_ordered_dep_couplings.append(coup)
                alias = self.couporderdep
                aliastxt = 'COUPD'
                name = 'cIPC'
            elif coup.startswith("FLV"):
                flv_coup = self.flv_couplings_map[coup]
                # Classify the whole flavored coupling as dependent (running-alphas,
                # event-by-event) or independent, mirroring export_cpp.prepare_couplings
                # (which buckets it into coups_flv_dep/coups_flv_indep using one of its
                # underlying couplings).
                is_flv_dep = flavor_coupling_runs(model, flv_coup)
                if coup not in [c.name for c in self.wanted_ordered_flv_couplings]:
                    self.wanted_ordered_flv_couplings.append(flv_coup)
                    # NB: the underlying couplings are added to the *independent* wanted
                    # list even when they are running. prepare_couplings still routes the
                    # running ones into coups_dep (by the 'aS' model key), but keeping
                    # them out of wanted_ordered_dep_couplings preserves the alignment
                    # between couporderdep and the coups_dep/idcoup ordering used by the
                    # ordinary (non-flavored) dependent couplings.
                    for ud_coup in set(flv_coup.flavors.values()):
                        if ud_coup not in self.wanted_ordered_indep_couplings:
                            self.wanted_ordered_indep_couplings.append(ud_coup)
                if is_flv_dep:
                    alias = self.couporderflv_dep
                    aliastxt = 'flvCOUPdep'
                    name = 'flvCOUPs_dep'
                else:
                    alias = self.couporderflv
                    aliastxt = 'flvCOUP'
                    name = 'flvCOUPs'
            else:
                if coup not in self.wanted_ordered_indep_couplings: 
                    self.wanted_ordered_indep_couplings.append(coup)
                alias = self.couporderindep
                aliastxt = 'COUPI'
                name = 'cIPC'
            if coup not in alias:
                ###if alias == self.couporderindep: # bug #821! this is incorrectly true when both dictionaries are empty!
                if aliastxt == 'COUPI':
                    if not len(alias):
                        alias[coup] = len(self.couporderdep)
                    else:
                        alias[coup] = alias[list(alias)[-1]]+1
                else:
                    alias[coup] = len(alias) # this works perfectly also for FLV couplings
                ###if alias == self.couporderdep: # bug #821! this is incorrectly true when both dictionaries are empty!
                if aliastxt == 'COUPD':
                    for k in self.couporderindep:
                        self.couporderindep[k] += 1
                newcoup = True
            if name == 'cIPD' and param.type == 'complex':
                # complex-mass scheme: the mass CMASS_* of a propagator is
                # complex; cIPD is real, so it takes two slots (real, imaginary)
                imag = coup + IMAG_SLOT
                if imag not in alias:
                    alias[imag] = len(alias)
                call = call.replace('m_pars->%s%s' % (sign, coup),
                                    '%scxmake( (fptype)%s[%s], (fptype)%s[%s] )' % (sign, name, alias[coup],
                                                                                   name, alias[imag]))
            elif name == 'cIPD':
                call = call.replace('m_pars->%s%s' % (sign, coup),
                                    '%s%s[%s]' % (sign, name, alias[coup]))                        
            elif model.is_running_coupling(coup):
                ###call = call.replace('m_pars->%s%s' % (sign, coup),
                ###                    '%scxmake( cIPC[%s], cIPC[%s] )' %
                ###                    (sign, 2*alias[coup],2*alias[coup]+1))
                ###misc.sprint(name, alias[coup])
                # AV from cIPCs to COUP array (running alphas #373)
                # OM fix handling of 'unary minus' #628
                call = call.replace('CI_ACCESS>', 'CD_ACCESS>')
                call = call.replace('m_pars->%s%s' % (sign, coup),
                                    'COUPs[%s], %s' % (alias[coup], '1.0' if not sign else '-1.0')) 
            elif name == 'flvCOUPs_dep':
                # dependent (running-alphas) flavored coupling: instantiate the vertex
                # routine with CDPF_ACCESS, the access to the values gathered into
                # flvCOUPs_dep (each backend's SigmaKin.cc defines it: CD_ACCESS on the
                # CPU, a one-event buffer on the GPU, where a thread is one event), so
                # get_coupling_def reads them with the right per-flavor stride.
                call = call.replace('CI_ACCESS>', 'CDPF_ACCESS>')
                call = call.replace('m_pars->%s%s' % (sign, coup),
                                    '%s[%s], %s' % (name, alias[coup], '1.0' if not sign else '-1.0'))
            elif name == 'flvCOUPs':
                call = call.replace('CD_ACCESS>', 'CI_ACCESS>')
                call = call.replace('m_pars->%s%s' % (sign, coup),
                                    '%s[%s], %s' % (name, alias[coup], '1.0' if not sign else '-1.0'))
            else:
                call = call.replace('CD_ACCESS>', 'CI_ACCESS>')
                call = call.replace('m_pars->%s%s' % (sign, coup),
                                    'COUPs[ndcoup + %s], %s' % (alias[coup]-len(self.couporderdep), '1.0' if not sign else '-1.0'))

            if newcoup:
                self.couplings2order = self.couporderdep | self.couporderindep
        if 'flvCOUPs_dep[' in call and ('CDPF_ACCESS' not in call or re.search(
                r'\bCOUPs\[(?!Parameters_dependentCouplings::idcoup_HP_)|flvCOUPs\[', call)):
            # one access type per vertex routine: CDPF_ACCESS cannot also read the
            # all-events buffer of an ordinary running coupling (on the GPU)
            raise Exception('a vertex mixing a running flavored coupling with another running coupling is not supported: %s' % call)
        model.madmatrix_wanted_ordered_couplings = self.wanted_ordered_dep_couplings + self.wanted_ordered_indep_couplings + self.wanted_ordered_flv_couplings
        return call

    # AV - new method for formatting wavefunction/amplitude calls
    # [It would be too complex to modify them in helas_objects.HelasWavefunction/Amplitude.get_call_key]
    @staticmethod
    def format_call(call):
        return call.replace('(','( ').replace(')',' )').replace(',',', ')

    def running_parameter_arguments(self, wavefunction):
        """Resolve the propagator on each call, not when caching its HELAS key.

        Different particles can share a call key and use different propagators.
        """
        if not isinstance(wavefunction, helas_objects.HelasWavefunction):
            return ''
        tag = 'P%s' % wavefunction.get('particle').get('propagator')
        arguments = []
        for _, parameter in self.propagator_parameters.get(tag, ()):
            value = ('CD_ACCESS::kernelAccessConst( COUPs['
                     'Parameters_dependentCouplings::idcoup_HP_%s] )' % parameter.name)
            if parameter.type == 'real':
                value = 'cxreal( %s )' % value
            arguments.append(value + ', ')
        return ''.join(arguments)

    # --- Color flows through shared sub-expressions --------------------------
    #
    # Written out as it stands, a color flow is one 'jamp_sv[i] += c*amp_sv[0]'
    # per (color flow, amplitude) pair: eight thousand of them for g g > g g g
    # g. The optimisation in jamp_optimiser finds the partial sums that several
    # flows have in common and returns them as definitions
    #
    #     TMP(i) = <operand> + frac * <operand>
    #
    # where an operand is either an amplitude or an earlier definition, leaving
    # the color flows as a much shorter combination of those definitions.
    #
    # The fortran output has AMP(NGRAPHS) to read the amplitudes back from, so
    # it prints the definitions as they come. Here every amplitude passes
    # through the single slot amp_sv[0] and is gone by the next diagram, so the
    # definitions are accumulated instead: each amplitude is added into the one
    # definition that uses it while it is still there, and the definitions of
    # definitions follow as soon as everything they need has been seen (see
    # jamp_definition_order).

    @staticmethod
    def jamp_number(value):
        """A C++ literal for a real coefficient, kept exact where it can be
        (an integer, or a ratio the compiler divides out itself)."""

        frac = Fraction(value).limit_denominator(10**9)
        if float(frac) == float(value):
            if frac.denominator == 1:
                return '%d.' % frac.numerator
            return '%d. / %d.' % (frac.numerator, frac.denominator)
        text = '%.17g' % value
        if '.' not in text and 'e' not in text and 'n' not in text:
            text += '.'
        return text

    @classmethod
    def jamp_factor(cls, value):
        """(sign, factor) of a JAMP coefficient, the factor being the C++ text
        multiplying the operand (empty when the coefficient is +-1)."""

        number = complex(value)
        if number.imag == 0:
            magnitude, imaginary = number.real, False
        elif number.real == 0:
            magnitude, imaginary = number.imag, True
        else:
            # never seen in practice: a color coefficient is real or imaginary
            return 1, 'cxtype( %s, %s ) * ' % (cls.jamp_number(number.real),
                                               cls.jamp_number(number.imag))
        sign = -1 if magnitude < 0 else 1
        magnitude = abs(magnitude)
        if magnitude == 1:
            return sign, ('cxtype( 0, 1 ) * ' if imaginary else '')
        if imaginary:
            return sign, '%s * cxtype( 0, 1 ) * ' % cls.jamp_number(magnitude)
        return sign, '%s * ' % cls.jamp_number(magnitude)

    @classmethod
    def jamp_statement(cls, target, terms, assign):
        """'target = t1 - t2;' (assign) or 'target += t1 - t2;', from a list of
        (coefficient, operand) terms."""

        pieces = []
        for pos, (value, name) in enumerate(terms):
            sign, factor = cls.jamp_factor(value)
            if pos == 0 and not assign and len(terms) == 1:
                # the common case: keep the sign on the operator, as the
                # expanded output does
                return '%s %s= %s%s;' % (target, '-' if sign < 0 else '+',
                                         factor, name)
            if pos == 0:
                pieces.append('%s%s%s' % ('-' if sign < 0 else '', factor, name))
            else:
                pieces.append('%s %s%s' % ('-' if sign < 0 else '+', factor, name))
        return '%s %s %s;' % (target, '=' if assign else '+=', ' '.join(pieces))

    def split_order_index(self, matrix_element):
        """{amplitude number -> amplitude-order index}, or None.

        None whenever the jamps are a single vector, i.e. no '^2' constraint or
        only one amplitude order, in which case every jamp index below is the
        plain color index it always was."""
        key = id(matrix_element)
        if getattr(self, '_so_key', None) != key:
            from madgraph.iolibs.export_v4 import split_order_tables
            so = split_order_tables(matrix_element)
            self._so_key = key
            self._so_index = so['amp_so'] if so and so['nampso'] > 1 else None
        return self._so_index

    def build_jamp_plan(self, matrix_element, color_amplitudes):
        """Work out how the color flows are built from shared sub-expressions,
        and return (ntmp, captures, combines, final):
          - captures[n] are the lines to write while amplitude n sits in
            amp_sv[0], as (line, target, is_first_write) so that a masked
            amplitude can be told to zero its target first;
          - combines[n] are the definitions ready once amplitude n has been
            added, to write just after it;
          - final are the lines assembling jamp_sv out of the definitions.
        Returns None when there is nothing to share, so that the caller keeps
        the expanded output."""

        if not self.jamp_optim_enabled():
            return None
        # A shared sub-expression is a partial sum of amplitudes. With the jamps
        # split by amplitude order, two amplitudes of different orders must not
        # end up in the same partial sum -- it would be added to one jamp vector
        # and the order information lost. Write the flows out one amplitude at a
        # time instead.
        if self.split_order_index(matrix_element) is not None:
            return None
        all_element = self.jamp_matrix(color_amplitudes)
        if not all_element:
            return None
        new_mat, defs = self.optimise_jamp_matrix(all_element,
                                                  matrix_element=matrix_element)
        if not defs:
            return None
        order, ready = self.jamp_definition_order(defs)
        definition = {i: (amp1, amp2, frac) for i, amp1, amp2, frac, _nb in defs}

        # what each amplitude has to be added into while it is still in amp_sv
        captures = defaultdict(list)      # amplitude -> [(target, coefficient)]
        for i, amp1, amp2, frac, _nb in defs:
            for amp, coefficient in ((amp1, 1), (amp2, frac)):
                if amp > 0:
                    captures[amp].append(('jampTmp_sv[%d]' % (i - 1), coefficient))
        for (jamp, var), factor in sorted(new_mat.items()):
            if var > 0 and factor:
                captures[var].append(('jamp_sv[%d]' % (jamp - 1), factor))

        # the definitions in the order they become available, grouped by the
        # amplitude they are ready after
        ready_after = defaultdict(list)
        for i in order:
            ready_after[ready[i]].append(i)

        started = set()                   # definitions already assigned to
        done = set()                      # definitions holding their full value
        capture_lines = defaultdict(list)
        combine_lines = defaultdict(list)
        for amp in sorted(set(list(captures) + list(ready_after))):
            for target, coefficient in captures.get(amp, []):
                # jamp_sv is zeroed at the top of the event page, so it is only
                # the definitions that have to start with an assignment
                first = target.startswith('jampTmp_sv') and target not in started
                if first:
                    started.add(target)
                capture_lines[amp].append(
                    (self.jamp_statement(target, [(coefficient, 'amp_sv[0]')],
                                         first), target, first))
            for i in ready_after.get(amp, []):
                amp1, amp2, frac = definition[i]
                operands = [operand for operand in (amp1, amp2) if operand < 0]
                assert all(-operand in done for operand in operands), \
                       'a color-flow definition is used before it is complete'
                done.add(i)
                if not operands:
                    continue      # both operands were amplitudes, already added
                terms = [(coefficient, 'jampTmp_sv[%d]' % (-operand - 1))
                         for operand, coefficient in ((amp1, 1), (amp2, frac))
                         if operand < 0]
                target = 'jampTmp_sv[%d]' % (i - 1)
                first = target not in started
                started.add(target)
                combine_lines[amp].append(
                                self.jamp_statement(target, terms, first))
        assert len(started) == len(defs) == len(done), \
               'a color-flow definition is never written'

        # what is left of the color flows: a combination of the definitions
        final = []
        by_jamp = defaultdict(list)
        for (jamp, var), factor in sorted(new_mat.items()):
            if var < 0 and factor:
                by_jamp[jamp].append((factor, 'jampTmp_sv[%d]' % (-var - 1)))
        for jamp in sorted(by_jamp):
            final.append(self.jamp_statement('jamp_sv[%d]' % (jamp - 1),
                                             by_jamp[jamp], False))
        return len(defs), capture_lines, combine_lines, final

    # AV - replace helas_call_writers.GPUFOHelasCallWriter method (improve formatting)
    def super_get_matrix_element_calls(self, matrix_element, color_amplitudes, multi_channel_map):
        """Return a list of strings, corresponding to the Helas calls for the matrix element"""
        import madgraph.core.helas_objects as helas_objects
        import madgraph.loop.loop_helas_objects as loop_helas_objects
        assert isinstance(matrix_element, helas_objects.HelasMatrixElement), \
               '%s not valid argument for get_matrix_element_calls' % \
               type(matrix_element)
        self.nb_tmp_jamp = 0
        # (line, slots read, slot written or None) of every call, in order: see shared_wf_order
        self.wf_events = []
        # len(wf_events) at each SHWF_RELOAD: see barrier_masks
        self.barrier_events = []
        # Do not reuse the wavefunctions for loop matrix elements
        if isinstance(matrix_element, loop_helas_objects.LoopHelasMatrixElement):
            return self.get_loop_matrix_element_calls(matrix_element)
        # Restructure data for easier handling
        color = {}
        for njamp, coeff_list in enumerate(color_amplitudes):
            for coeff, namp in coeff_list:
                if namp not in color:
                    color[namp] = {}
                color[namp][njamp] = coeff
        # Color flows through shared sub-expressions (None to write them out
        # one (color flow, amplitude) pair at a time, as before)
        # In hr_orig mode they are kept too (hr_jamp_mode): either the color
        # code below runs as it is once per helicity row on a table of that
        # row's amplitudes (rows), or every amplitude is folded into its row's
        # sub-expressions and the rest is done once per row (fold). Without
        # them (expanded) each amplitude goes into every color flow of every
        # row it survives in -- 3.4x the plain build's color updates for
        # g g > t t~ g g g, where no row drops.
        jamp_plan = self.cached_jamp_plan(matrix_element, color_amplitudes)
        self.nb_tmp_jamp = jamp_plan[0] if jamp_plan else 0
        hr_mode = self.hr_jamp_mode() if self.hr_orig else None
        if hr_mode == 'fold':
            self.hr_jamp_post = dict(self.HR_POST_EMPTY, mode='fold',
                                     **dict(zip(('ntmp', 'lines'),
                                                self.hr_post_lines(jamp_plan))))
        elif hr_mode == 'rows':
            # the row loop: what calculate_jamps does with each amplitude, read
            # from the row's table instead of amp_sv[0], and in the same order
            hr_rows = []
            hr_namp = max([a.get('number') for a in
                           matrix_element.get_all_amplitudes()] or [1])
            self.hr_jamp_post = dict(self.HR_POST_EMPTY, mode='rows',
                                     ntmp=self.nb_tmp_jamp, namp=hr_namp,
                                     lines=hr_rows)
        elif hr_mode == 'expanded':
            self.hr_jamp_post = dict(self.HR_POST_EMPTY, mode='expanded')
        so_index = self.split_order_index(matrix_element)
        ncolor_jamp = len(color_amplitudes)
        if jamp_plan is not None:
            _ntmp, jamp_captures, jamp_combines, jamp_final = jamp_plan
        me = matrix_element.get('diagrams')
        matrix_element.reuse_outdated_wavefunctions(me)
        ###misc.sprint(multi_channel_map)
        res = []
        ###res.append('for(int i=0;i<%s;i++){jamp[i] = cxtype(0.,0.);}' % len(color_amplitudes))
        # Crossing symmetry: the per-event momentum permutation opens
        # EvaluateDiagrams.inc, i.e. it runs inside calculate_jamps right after
        # backend/<variant>/SigmaKin.cc has set up momenta/iflavor for the page
        # (not in the calls the recycler reads: it keeps calls only, and
        # write_recycled opens the recycled block with its own copy)
        if getattr(self, 'use_crossing_ic', False) and not self.hr_orig:
            res.append(self._crossing_preamble(matrix_element))
        diagrams = matrix_element.get('diagrams')
        diag_to_config = {}
        for config in sorted(multi_channel_map.keys()):
            amp = [a.get('number') for a in \
                              sum([diagrams[idiag].get('amplitudes') for \
                                   idiag in multi_channel_map[config]], [])]
            diag_to_config[amp[0]] = config
        ###misc.sprint(diag_to_config)

        # Flavor masking (--mask): when merged-particle flavors give some
        # diagrams that vanish for some flavor combinations, guard the
        # corresponding wavefunction / amplitude calls with a runtime test on
        # the scalar iflavor so they are skipped entirely (rather than computed
        # and multiplied by a zero coupling). The runtime iflavor indexes the
        # grouped flavors (get_external_flavors_with_iden), so the per-flavor
        # masks set by compute_flavor_masks() are compressed onto those groups.
        # NB: this relies on iflavor being constant across a SIMD vector.
        # The amplitude guards are NOT only an optimisation: one physical
        # diagram can come several times in the diagram list (the same
        # topology through couplings that do not vanish for the flavour,
        # e.g. the W exchange of _quark _quark > Z _quark _quark QCD=0 at
        # d c > Z u s), and the mask keeps one copy per flavour. --mask=False
        # (every flavour ordering, no guard) gives the same |M|^2 as the
        # masked build for that process, provided the flavoured routines
        # check each fermion pair in the one orientation its coupling table
        # is filled in (F1 -> F2, see MadMatrixALOHAWriter.get_coupling_def),
        # as the Fortran ones do. They once accepted the other orientation
        # too, which for the two merged quarks of a W coupling is the W of
        # the opposite charge: a diagram closed by a bosonic vertex (VVV1_0
        # of a W and two such currents) was then non-zero at flavours it is
        # masked for (d d~ > w+ w- u u~ of p p > w+ w- j j QCD=0: |M|^2 x55
        # with --mask=False).
        # The hr_orig calls cannot carry the if/{} themselves (the recycler
        # reads one call per line and keeps nothing else), so there the mask
        # of each amplitude goes on its //HRAMP tag, the recycler guards every
        # copy of the amplitude with it (hel_recycle.CppDialect), and in the
        # rows mode the color flows of hr_row read the amplitude under the
        # same guard (its table is not cleared between pages: once an
        # amplitude is skipped, its stale entry must not be read). The
        # wavefunction masks go on a //HRWF tag after the call, and the recycler
        # puts all the copies of the wavefunction under one guard with it
        # (hel_recycle.CppDialect.internal_guard): without them the recycled
        # block computed every wavefunction of the union at every flavour.
        diag_group_mask, wf_group_mask = self._compute_group_masks(matrix_element)

        def _guard_open(group_mask):
            # Emit the opening of an `if` guard for a non-full grouped mask:
            # the flavours of the page (several on a SIMD page, see
            # page_flavour_guard), the recycler's own test in its calls.
            if self.hr_orig:
                return self.flavour_guard(group_mask)
            return self.page_flavour_guard(group_mask)

        # --hel_recycling, GPU: every wavefunction (and current sum) of the
        # ordinary calls is a node, numbered in code order, guarded by
        # MG_HR_WF( node ), and every amplitude is guarded by MG_HR_AMP( number ).
        # The graph records what each node and amplitude reads, so that the GPU
        # can skip, at a helicity, the amplitudes that vanish there and the
        # wavefunctions only those amplitudes need.
        hr_guard = self.hr_probe and not self.hr_orig
        hr_wf_node = {}         # wavefunction number -> node
        hr_wf_mothers = []      # node -> the nodes it reads
        hr_amp_mothers = {}     # amplitude number -> the nodes it reads
        hr_sum_node = {}        # current sum -> node
        hr_graph_ok = True

        def _hr_node(mothers):
            nonlocal hr_graph_ok
            nodes = []
            for mother in mothers:
                node = hr_wf_node.get(mother)
                if node is None:
                    hr_graph_ok = False # a wavefunction that is not one of the calls
                else:
                    nodes.append(node)
            hr_wf_mothers.append(sorted(set(nodes)))
            return len(hr_wf_mothers) - 1

        # OM - the four gluon optimisation (set merge_quartic_vertices). A quartic
        # current and the cubic current carrying the same colour factor are
        # summed into a third one, which the amplitude reads instead, so that
        # one call gets both contributions and the quartic amplitude is never
        # computed. The sum is written as soon as the later of the two
        # currents is made. Unlike Fortran there is no AMP array here, so the
        # amplitudes which cannot be reached this way are simply left alone:
        # their own colour coefficients put them in the right JAMPs, which is
        # why get_color_amplitudes is asked not to drop them.
        sums, sum_uses, sum_folded = matrix_element.get_quartic_current_sums()
        sum_slots = matrix_element.get_quartic_sum_me_ids()
        sum_written = set()
        sum_after = {}
        for isum, (cubic, quartic, coeff) in enumerate(sums):
            sum_after.setdefault(max(cubic.get('number'),
                                     quartic.get('number')), []).append(isum)

        id_amp = 0
        for diagram in matrix_element.get('diagrams'):
            ###print('DIAGRAM %3d: #wavefunctions=%3d, #diagrams=%3d' %
            ###      (diagram.get('number'), len(diagram.get('wavefunctions')), len(diagram.get('amplitudes')) )) # AV - FOR DEBUGGING
            res.append('\n      // *** DIAGRAM %d OF %d ***' % (diagram.get('number'), len(matrix_element.get('diagrams'))) ) # AV
            res.append('\n      // Wavefunction(s) for diagram number %d' % diagram.get('number')) # AV
            for wf in diagram.get('wavefunctions'):
                call = self.get_wavefunction_call(wf)
                if call and call[-1] == '\n': call = call[:-1]
                gmask = wf_group_mask.get(id(wf))
                if hr_guard:
                    node = _hr_node([m.get('number') for m in wf.get('mothers')])
                    hr_wf_node[wf.get('number')] = node
                    if '\n' in call.strip():
                        # crossing blends the external calls under #ifdef: the braces go on lines of their own
                        call = 'if( MG_HR_WF( %d ) )\n      {\n%s\n      }' % (node, call.rstrip())
                    else:
                        call = 'if( MG_HR_WF( %d ) ) { %s }' % (node, call.strip())
                if gmask is not None and self.hr_orig:
                    import madgraph.madevent.hel_recycle as hel_recycle
                    res.append('%s //HRWF flv=%s' % (
                        call, hel_recycle.CppDialect.flavour_mask_text(
                            gmask, self.flavour_mask_nwords)))
                elif gmask is not None:
                    res.append(_guard_open(gmask))
                    res.append(call)
                    res.append('}')
                else:
                    res.append(call)
                self.wf_events.append((len(res), [m.get('me_id') - 1 for m in wf.get('mothers')], wf.get('me_id') - 1))
                for isum in sum_after.get(wf.get('number'), []):
                    # a wavefunction number can be listed by more than one
                    # diagram here, and the sum must only be written once
                    if isum in sum_written:
                        continue
                    sum_written.add(isum)
                    cubic, quartic, coeff = sums[isum]
                    call = ('%s<W_ACCESS>( aloha_obj[%d], aloha_obj[%d],'
                            ' aloha_obj[%d] );'
                            % ('SUMW_1' if coeff == 1 else 'SUBW_1',
                               cubic.get('me_id') - 1,
                               quartic.get('me_id') - 1,
                               sum_slots[isum] - 1))
                    if hr_guard:
                        node = _hr_node([cubic.get('number'), quartic.get('number')])
                        hr_sum_node[isum] = node
                        call = 'if( MG_HR_WF( %d ) ) { %s }' % (node, call)
                    res.append(call)
                    self.wf_events.append((len(res), [cubic.get('me_id') - 1, quartic.get('me_id') - 1], sum_slots[isum] - 1))
            if len(diagram.get('wavefunctions')) == 0 : res.append('// (none)') # AV
            res.append('\n      // Amplitude(s) for diagram number %d' % diagram.get('number'))
            for amplitude in diagram.get('amplitudes'):
                id_amp +=1
                if amplitude.get('number') in sum_folded:
                    continue    # summed into another amplitude as a current
                namp = amplitude.get('number')
                amplitude.set('number', 1)
                # OM - read the current sum in place of the cubic current it
                # was built from, the same way the Fortran writer does
                sum_original = []
                for mother in amplitude.get('mothers'):
                    isum = sum_uses.get(namp, {}).get(mother.get('number'))
                    if isum is None:
                        continue
                    sum_original.append((mother, mother.get('me_id')))
                    mother.set('me_id', sum_slots[isum])
                amp_block = [ self.get_amplitude_call(amplitude) ] # AV new: avoid format_call
                self.wf_events.append((len(res), [m.get('me_id') - 1 for m in amplitude.get('mothers')], None))
                for mother, me_id in sum_original:
                    mother.set('me_id', me_id)
                # the flavours this amplitude contributes to (None: all of them)
                gmask = diag_group_mask.get(id(diagram))
                if hr_guard:
                    # what this amplitude reads: a current sum in place of the
                    # cubic current it was built from
                    reads = set()
                    for mother in amplitude.get('mothers'):
                        isum = sum_uses.get(namp, {}).get(mother.get('number'))
                        if isum is not None and isum in hr_sum_node:
                            reads.add(hr_sum_node[isum])
                        elif mother.get('number') in hr_wf_node:
                            reads.add(hr_wf_node[mother.get('number')])
                        else:
                            hr_graph_ok = False
                    hr_amp_mothers[namp] = sorted(reads)
                if hr_mode == 'rows':
                    res.extend(self._hr_orig_store(amp_block[0], namp, hr_namp,
                                                   amplitude, gmask))
                    hr_rows.extend(self._hr_row_lines(
                        namp, diagram, id_amp in diag_to_config, color,
                        jamp_captures.get(namp, []) if jamp_plan is not None else None,
                        jamp_combines.get(namp, []) if jamp_plan is not None else [],
                        gmask))
                    continue
                if self.hr_orig:
                    res.extend(self._hr_orig_amplitude(
                        amp_block[0], namp, amplitude, diagram, id_amp in diag_to_config,
                        color,
                        jamp_captures.get(namp, []) if hr_mode == 'fold'
                                                 and jamp_plan is not None else None,
                        gmask))
                    continue
                if self.hr_probe:
                    amp_block.append('MG_HR_PROBE_AMP( %d );' % namp)
                amp_block.append('SHWF_RELOAD();')
                self.barrier_events.append(len(self.wf_events))
                if id_amp in diag_to_config:
                    ###res.append("if( channelId == %i ) numerators_sv += cxabs2( amp_sv[0] );" % diag_to_config[id_amp]) # BUG #472
                    ###res.append("if( channelId == %i ) numerators_sv += cxabs2( amp_sv[0] );" % id_amp) # wrong fix for BUG #472
                    diagnum = diagram.get('number')
                    amp_block.append("if( storeChannelWeights )")
                    amp_block.append("{")
                    amp_block.append("  NUM_ATOMIC_ADD( numerators_sv[%i], cxabs2( amp_sv[0] ) );" % (diagnum-1))
                    amp_block.append("}")
                # The amplitude (and the jamp/channel contributions that read its
                # amp_sv[0]) only contributes for the flavors in the diagram's
                # mask, so guard the whole block as a unit.
                before_guard = []
                if_skipped = [] # what the hr guard does instead of the amplitude
                if jamp_plan is None:
                    # With split orders the jamps are nampso vectors end to end
                    # and this amplitude belongs to exactly one of them, so its
                    # color flows are offset onto that vector. so_index is None
                    # otherwise and the index is the plain color index.
                    jamp_offset = 0
                    if so_index is not None:
                        jamp_offset = so_index.get(namp, 0) * ncolor_jamp
                    for njamp, coeff in color[namp].items():
                        scoeff = OneProcessExporterMadMatrix.coeff(*coeff) # AV
                        if scoeff[0] == '+' : scoeff = scoeff[1:]
                        scoeff = scoeff.replace('(','( ')
                        scoeff = scoeff.replace(')',' )')
                        scoeff = scoeff.replace(',',', ')
                        scoeff = scoeff.replace('*',' * ')
                        scoeff = scoeff.replace('/',' / ')
                        njamp = njamp + jamp_offset
                        if scoeff.startswith('-'): amp_block.append('jamp_sv[%s] -= %samp_sv[0];' % (njamp, scoeff[1:])) # AV
                        else: amp_block.append('jamp_sv[%s] += %samp_sv[0];' % (njamp, scoeff)) # AV
                else:
                    for line, target, first in jamp_captures.get(namp, []):
                        if first and gmask is not None:
                            # the guard can skip the line that opens this
                            # sub-expression, so it has to start from zero
                            before_guard.append('%s = cxzero_sv();' % target)
                            line = line.replace(' = ', ' += ', 1)
                        elif first and hr_guard:
                            # the same, in an else that the compiler drops
                            # with the guard when the amplitude never vanishes
                            if_skipped.append('%s = cxzero_sv<cxtype_amp_sv>();' % target)
                        amp_block.append(line)
                res.extend(before_guard)
                if hr_guard:
                    amp_block = ['if( MG_HR_AMP( %d ) )' % namp, '{'] + \
                                ['  ' + line for line in amp_block] + ['}']
                    if if_skipped:
                        amp_block += ['else', '{'] + \
                                     ['  ' + line for line in if_skipped] + ['}']
                if gmask is not None:
                    res.append(_guard_open(gmask))
                    res.extend(amp_block)
                    res.append('}')
                else:
                    res.extend(amp_block)
                if jamp_plan is not None:
                    # sub-expressions that have now seen every amplitude they
                    # need: they always run, whatever the flavor
                    res.extend(jamp_combines.get(namp, []))
            if len(diagram.get('amplitudes')) == 0 : res.append('// (none)') # AV
        if hr_mode == 'rows' and jamp_plan is not None:
            hr_rows.extend(jamp_final)
        if jamp_plan is not None and not self.hr_orig:
            res.append('\n      // *** COLOR FLOWS FROM THE SHARED SUB-EXPRESSIONS ***')
            res.extend(jamp_final)
        if hr_guard:
            self.hr_gpu_graph = {'wf': hr_wf_mothers, 'amp': hr_amp_mothers} \
                                if hr_graph_ok else None
        ###res.append('\n    // *** END OF DIAGRAMS ***' ) # AV - no longer needed ('COLOR MATRIX BELOW')
        return res

    # the per-row tables the hr_orig folds write: the color flows and the shared
    # sub-expressions of the color flows, each [nHrRows][nParity][n]
    _HR_JAMP = re.compile(r'\bjamp_sv\[(\d+)\]')
    _HR_JAMP_TMP = re.compile(r'\bjampTmp_sv\[(\d+)\]')
    _HR_ASSIGN = re.compile(r'^(\s*jampTmp_sv\[\d+\]) = ')
    _HR_AMP = re.compile(r'\bamp_sv\[0\]')

    # What the recycled build does with the color flows (--hel_recycling_jamp):
    #  rows: as the fortran recycler does (AMP(NCOMB,NGRAPHS) and a loop over
    #        the rows) -- every amplitude of every row is stored in a per-row
    #        table (ampAll_sv), and the color flows of the plain build, shared
    #        sub-expressions and all, run once per row afterwards from it;
    #  fold: each amplitude is added into its row's shared sub-expressions
    #        (jampTmpAll_sv) as it is made, the rest is done per row after;
    #  expanded: each amplitude is added into every color flow of its row.
    # rows is the default: with the tabulated P1N groups it executes the fewest
    # instructions of the three on every process measured, is the fastest or
    # tied with fold on one thread, and is by far the quickest to build of the
    # two, since its color code is the plain build's, written once (g g > t t~
    # g g g, check_sa simd_128, cycles against plain: rows 1.67x, fold 1.46x,
    # expanded 1.01x; build 31 s / 114 s / 16 s, plain 13 s). With every core
    # busy (mg7, 18 threads) its gain on g g > t t~ g g g shrinks to ~5% while
    # g g > u u~ g g keeps 1.45x. fold and expanded are kept to compare.
    HR_JAMP_MODES = ('rows', 'fold', 'expanded')
    HR_POST_EMPTY = {'mode': 'expanded', 'ntmp': 0, 'namp': 0, 'lines': ()}

    def hr_jamp_mode(self):
        """--hel_recycling_jamp, rows by default."""
        options = getattr(self, 'cmd_options', None) or {}
        mode = str(options.get('hel_recycling_jamp', 'rows')).lower()
        if mode not in self.HR_JAMP_MODES:
            logger.warning('--hel_recycling_jamp must be one of %s; using rows',
                           ', '.join(self.HR_JAMP_MODES))
            mode = 'rows'
        return mode

    def _hr_amp_tag(self, call, namp, amplitude, flavour_mask=None):
        """The call of amplitude namp, tagged for the recycler: its number (all
        amplitudes write the one scratch amp_sv[0]) and the spin (2s+1) of the
        wavefunction each argument is, in argument order -- which the amplitude
        split needs (CppDialect.peel_components), and which the routine name
        only says by convention. With flavour_mask (the grouped flavours the
        amplitude contributes to, see _compute_group_masks), flv=0x<mask>:
        the recycler guards every copy of the amplitude, call and fold, with
        it, as EvaluateDiagrams.inc guards the plain call."""
        tag = '%s //HRAMP %d %s' % (call.rstrip('\n'), namp,
                                    ','.join(str(mother.get('spin'))
                                             for mother in amplitude.get('mothers')))
        if flavour_mask is not None:
            import madgraph.madevent.hel_recycle as hel_recycle
            tag += ' flv=%s' % hel_recycle.CppDialect.flavour_mask_text(
                flavour_mask, self.flavour_mask_nwords)
        return tag

    def _hr_orig_store(self, call, namp, nslot, amplitude, flavour_mask=None):
        """One amplitude in hr_orig form for the rows mode: the call, then its
        store into the row's amplitude table -- nothing else is done with it
        until the row loop (_hr_row_lines). A masked amplitude is not stored
        at the flavours it is masked for, and the row loop does not read it
        there either (the table is not cleared between pages)."""
        return [self._hr_amp_tag(call, namp, amplitude, flavour_mask),
                '//HRFOLD %d' % namp,
                'ampAll_sv[( ${row} * nParity + iParity ) * %d + %d] = amp_sv[0];'
                % (nslot, namp - 1), '//HRENDFOLD']

    def _hr_row_lines(self, namp, diagram, channel, color, captures, combines,
                      flavour_mask=None):
        """What calculate_jamps does with amplitude namp, for the row loop of
        the rows mode: amp_sv[0] is the row's ampRow[namp - 1]. With
        flavour_mask, under the same guard as in calculate_jamps (iflavor is
        hr_row's): the amplitude is neither made nor stored at the other
        flavours, so what the table holds there is another page's."""
        operand = 'ampRow[%d]' % (namp - 1)
        out, before_guard = [], []
        if channel:
            out.append('if( storeChannelWeights ) numerators_sv[%d] += cxabs2( %s );'
                       % (diagram.get('number') - 1, operand))
        if captures is not None:
            for line, target, first in captures:
                line = self._HR_AMP.sub(operand, line.strip())
                if first and flavour_mask is not None:
                    # the guard can skip the line that opens this
                    # sub-expression, so it has to start from zero (as in
                    # super_get_matrix_element_calls)
                    before_guard.append('%s = cxzero_sv();' % target.strip())
                    line = line.replace(' = ', ' += ', 1)
                out.append(line)
            return before_guard + self._hr_flavour_guarded(out, flavour_mask) \
                + [line.strip() for line in combines]
        for njamp, coeff in color[namp].items():
            scoeff = OneProcessExporterMadMatrix.coeff(*coeff)
            if scoeff[0] == '+': scoeff = scoeff[1:]
            for old_, new_ in (('(', '( '), (')', ' )'), (',', ', '),
                               ('*', ' * '), ('/', ' / ')):
                scoeff = scoeff.replace(old_, new_)
            if scoeff.startswith('-'):
                out.append('jamp_sv[%s] -= %s%s;' % (njamp, scoeff[1:], operand))
            else:
                out.append('jamp_sv[%s] += %s%s;' % (njamp, scoeff, operand))
        return self._hr_flavour_guarded(out, flavour_mask)

    # the number of 64-bit words of the grouped flavour masks of the matrix
    # element being written (set by _compute_group_masks)
    flavour_mask_nwords = 1

    def flavour_guard(self, flavour_mask):
        """The opening of the runtime test of a grouped flavour mask (iflavor
        is the grouped flavour index of the page, constant across a SIMD
        vector); the same text as the recycler writes, see
        hel_recycle.CppDialect.flavour_guard."""
        import madgraph.madevent.hel_recycle as hel_recycle
        return hel_recycle.CppDialect.flavour_guard(flavour_mask,
                                                    self.flavour_mask_nwords)

    def page_flavour_guard(self, flavour_mask):
        """The opening of the runtime test of a grouped flavour mask in the
        plain calls: whether the page has a flavour of the mask. page_flv_bits
        holds the grouped flavours of the page as bits, 64 a word (its lanes'
        on a SIMD page, which may hold several since the kernels read the
        flavour of each lane; see JampsPreamble.h, and the GPU SigmaKin.cc
        for its one event). A lane whose flavour is not in the mask computes
        the calls too, and their flavour checks give it 0, as with
        --mask=False. The recycled calls keep the test of iflavor
        (flavour_guard): their pages have one flavour."""
        words = [(flavour_mask >> (64 * i)) & 0xFFFFFFFFFFFFFFFF
                 for i in range(self.flavour_mask_nwords)]
        tests = ['( 0x%xULL & page_flv_bits[%d] )' % (word, i)
                 for i, word in enumerate(words) if word]
        return 'if( %s ) {' % (' || '.join(tests) if tests else 'false')

    def _hr_flavour_guarded(self, lines, flavour_mask):
        """lines under the guard of flavour_mask (as they are without one)."""
        if flavour_mask is None or not lines:
            return list(lines)
        return [self.flavour_guard(flavour_mask)] + \
            ['  ' + line for line in lines] + ['}']

    def jamp_optim_enabled(self):
        """JampOptimiser.jamp_optim_enabled, but never with jamp_direct."""
        return not self.jamp_direct and super().jamp_optim_enabled()

    def cached_jamp_plan(self, matrix_element, color_amplitudes):
        """build_jamp_plan, once per matrix element: the hr_orig pass and the
        ordinary one ask for the same plan, and at high multiplicity finding it
        is most of the generation time."""
        if self.jamps_direct:
            return None
        # the objects themselves, not their id(): the cache holds them alive,
        # so an id cannot come back for another matrix element
        flags = (self.jamp_optim_enabled(), self.jamp_orbit_allowed(matrix_element))
        cache = getattr(self, '_jamp_plan_cache', None)
        if cache is None or cache[0] is not matrix_element \
                or cache[1] is not color_amplitudes or cache[2] != flags:
            cache = (matrix_element, color_amplitudes, flags,
                     self.build_jamp_plan(matrix_element, color_amplitudes))
            self._jamp_plan_cache = cache
        return cache[3]

    @classmethod
    def hr_post_lines(cls, jamp_plan):
        """(ntmp, lines): what is left of the color flows of ONE recycled row once
        every amplitude has been folded into it -- the sub-expressions built out
        of other sub-expressions, in an order that has each complete before it
        is read, then the color flows that are combinations of them. They run
        in place on the row's tables, as jampTmp_sv / jamp_sv, which the folds
        have only ever added to (the tables start at zero and an amplitude that
        vanishes at a row is not folded in at all), so every assignment
        becomes an addition. (0, []) when the color flows share nothing."""
        if jamp_plan is None:
            return 0, []
        ntmp, _captures, combines, final = jamp_plan
        lines = [cls._HR_ASSIGN.sub(r'\1 += ', line)
                 for amp in sorted(combines) for line in combines[amp]]
        return ntmp, lines + list(final)

    def _hr_orig_amplitude(self, call, namp, amplitude, diagram, channel, color,
                           captures=None, flavour_mask=None):
        """One amplitude in hr_orig form: the call, tagged with its number and
        its legs' spins (_hr_amp_tag), then a //HRFOLD block of what it adds to its helicity row's
        tables -- the multichannel numerator and the color flows -- with a
        ${row} hole the recycler stamps out once per row it survives in.

        With captures (the build_jamp_plan lines of this amplitude) the color
        flows are added to as the plain build adds to them: into the row's
        shared sub-expressions (jampTmpAll_sv) and the few color flows it goes
        to directly; hr_post_lines finishes them per row.

        With flavour_mask the tag carries it, and the recycler guards the call
        and its folds together: the tables start every page at zero, so an
        amplitude skipped at a flavour is simply not added in."""
        out = [self._hr_amp_tag(call, namp, amplitude, flavour_mask),
               '//HRFOLD %d' % namp]
        slot = '( ${row} * nParity + iParity )'
        if channel:
            out += ['if( storeChannelWeights )', '{',
                    '  numAll_sv[%s * ndiagrams + %i] += cxabs2( amp_sv[0] );'
                    % (slot, diagram.get('number') - 1), '}']
        if captures is not None:
            for line, _target, first in captures:
                if first:
                    line = line.replace(' = ', ' += ', 1)
                # the count as a literal: the chunk translation units do not
                # see HelRecycling.inc, where it is hrNtmp
                line = self._HR_JAMP_TMP.sub(
                    r'jampTmpAll_sv[%s * %d + \1]' % (slot, self.nb_tmp_jamp),
                    line.strip())
                line = self._HR_JAMP.sub(
                    r'jampAll_sv[%s * njampso + \1]' % slot, line)
                out.append(line)
            out.append('//HRENDFOLD')
            return out
        for njamp, coeff in color[namp].items():
            scoeff = OneProcessExporterMadMatrix.coeff(*coeff)
            if scoeff[0] == '+': scoeff = scoeff[1:]
            for old_, new_ in (('(', '( '), (')', ' )'), (',', ', '),
                               ('*', ' * '), ('/', ' / ')):
                scoeff = scoeff.replace(old_, new_)
            target = 'jampAll_sv[%s * njampso + %s]' % (slot, njamp)
            if scoeff.startswith('-'):
                out.append('%s -= %samp_sv[0];' % (target, scoeff[1:]))
            else:
                out.append('%s += %samp_sv[0];' % (target, scoeff))
        out.append('//HRENDFOLD')
        return out

    # AV/OM - compute per-diagram and per-wavefunction flavor masks, projected
    # onto the grouped flavors used at runtime (iflavor). Returns two dicts
    # keyed by id(object) -> grouped bitmask, containing only objects whose mask
    # is NOT all-ones (i.e. that actually benefit from a guard). Both dicts are
    # empty when masking is disabled (use_flavor_mask False) or trivial. A
    # process of more than 64 flavor groups has masks of several 64-bit words
    # (flavour_mask_nwords, see hel_recycle.CppDialect.flavour_guard): p p >
    # j j j j QCD=0 has 116 groups in its q q~ > q q q~ q~, which used to get
    # no guard at all.
    def _compute_group_masks(self, matrix_element):
        self.flavour_mask_nwords = 1
        if not getattr(self, 'use_flavor_mask', True):
            return {}, {}
        try:
            allowed = matrix_element.compute_flavor_masks()
        except Exception:
            return {}, {}
        if not allowed or matrix_element.flavor_mask_is_trivial():
            return {}, {}
        if getattr(self, 'physical_flavor_indices', False):
            groups = [[flavor] for flavor in
                      matrix_element.get_external_flavors()]
        else:
            groups = [list(g) for g in
                      matrix_element.get_external_flavors_with_iden()]
        n_groups = len(groups)
        if n_groups == 0:
            return {}, {}
        self.flavour_mask_nwords = (n_groups + 63) // 64
        flavor_to_idx = {tuple(f): i for i, f in enumerate(allowed)}
        group_bits = []
        for g in groups:
            bits = 0
            for fl in g:
                bits |= (1 << flavor_to_idx[tuple(fl)])
            group_bits.append(bits)
        full = (1 << n_groups) - 1

        def to_group(perflavor_mask):
            gm = 0
            for gi, gb in enumerate(group_bits):
                if perflavor_mask & gb:
                    gm |= (1 << gi)
            return gm

        diag_group_mask = {}
        for diag in matrix_element.get('diagrams'):
            if 'flavor_mask' not in diag:
                continue
            gm = to_group(diag['flavor_mask'])
            if gm != full:
                diag_group_mask[id(diag)] = gm
        wf_group_mask = {}
        for wf in matrix_element.get_all_wavefunctions():
            if 'flavor_mask' not in wf:
                continue
            gm = to_group(wf['flavor_mask'])
            if gm != full:
                wf_group_mask[id(wf)] = gm
        return diag_group_mask, wf_group_mask

    def shared_wf_order(self):
        """The wavefunction slots of the last get_matrix_element_calls, by the sum over the values
        each one holds of reads x lines from the write to the last read, largest first: on GPUs
        the first slots of this list are kept in shared memory (SharedWavefunctions.inc), out of
        the registers that spill most."""
        score = defaultdict(int)
        live = {} # slot: (line written, last line read, reads)
        def close(slot):
            if slot in live:
                start, last, reads = live.pop(slot)
                score[slot] += reads * (last - start)
        for line, reads, write in self.wf_events:
            for slot in reads:
                if slot in live:  # a priority only: a slot read before any write here just scores 0
                    start, _, nreads = live[slot]
                    live[slot] = (start, line, nreads + 1)
            if write is not None:
                close(write)
                live[write] = (line, line, 0)
        for slot in list(live):
            close(slot)
        slots = sorted({write for _, _, write in self.wf_events if write is not None})
        return sorted(slots, key=lambda slot: -score[slot])

    def barrier_masks(self, nbits=32):
        """Per SHWF_RELOAD of the last get_matrix_element_calls, bit n-1 set when it is needed with the first n
        slots of shared_wf_order in shared memory: between two accesses of a shared slot, one barrier makes the
        second one reload it instead of keeping it in a register, and the one closest to that access is kept."""
        masks = [0] * len(self.barrier_events)
        order = self.shared_wf_order()
        for n in range(1, nbits + 1):
            shared, last, gaps = set(order[:n]), {}, []
            for i, (_, reads, write) in enumerate(self.wf_events):
                for slot in reads:
                    if slot not in shared:
                        continue
                    if slot in last:
                        first = bisect.bisect_right(self.barrier_events, last[slot])
                        closest = bisect.bisect_right(self.barrier_events, i) - 1
                        if first <= closest:
                            gaps.append((first, closest))
                    last[slot] = i
                if write in shared:
                    last[write] = i
            kept = -1
            for first, closest in sorted(gaps, key=lambda gap: gap[1]):
                if kept < first:
                    kept = closest
                    masks[closest] |= 1 << (n - 1)
        return masks

    # AV - overload helas_call_writers.GPUFOHelasCallWriter method (improve formatting)
    def get_matrix_element_calls(self, matrix_element, color_amplitudes, multi_channel_map):
        """Return a list of strings, corresponding to the Helas calls for the matrix element"""
        # --axial_gauge: the massless external vectors are written out as
        # vxxxxxr, in the axial gauge of the momentum of another external leg,
        # and the massive external fermions as ixxxxxr/oxxxxxr, with their
        # spin quantised along the momentum of a massless leg
        # (see helas_call_writers.get_axial_gauge_refs)
        self.axial_gauge = helas_call_writers.axial_gauge_requested(
                                            getattr(self, 'cmd_options', None))
        self.axial_gauge_refs = helas_call_writers.get_output_axial_gauge_refs(
                     matrix_element, getattr(self, 'cmd_options', None))
        try:
            res = self.super_get_matrix_element_calls(matrix_element, color_amplitudes, multi_channel_map)
        finally:
            self.axial_gauge_refs = {}
        masks = iter(self.barrier_masks())
        for i, item in enumerate(res):
            if item.strip() == 'SHWF_RELOAD();': item = res[i] = item.replace('SHWF_RELOAD();', 'SHWF_RELOAD( 0x%08x );' % next(masks))
            ###print(item) # FOR DEBUGGING
            if item.startswith('# Amplitude'): item='//'+item[1:] # AV replace '# Amplitude' by '// Amplitude'
            if not item.startswith('\n') and not item.startswith('#'): res[i]='      '+item
        assert next(masks, None) is None, 'SHWF_RELOAD count differs from barrier_events'
        return res

    # ------------------------------------------------------------------
    # Crossing-symmetry helpers (only active when self.use_crossing_ic).
    # When off, every path below is a no-op and the emitted code is
    # byte-identical to the historical (no-crossing) output.
    # ------------------------------------------------------------------
    def _crossing_tables(self, matrix_element):
        import madgraph.iolibs.export_v4 as export_v4
        return export_v4.ProcessExporterFortran.compute_crossing_tables(
            self, matrix_element)

    def _crossing_preamble(self, matrix_element):
        """Per-event momentum permutation for crossing symmetry (C++/SIMD).

        All events in a SIMD page share flav_use but may carry DIFFERENT
        crossings, so this gather is genuinely per-event (NOT vectorized): for
        each event we permute its momenta into the base slot order (xmom,
        positive energy preserved) and record the per-event NSF sign flips
        (icsign). The momentum sign flip of a leg changing side is applied
        through the NSF flag inside the HELAS routines (see
        _crossing_external_block).

        GPU: one event per thread, so the row is read once, and each external
        call reads its momentum straight from the input slot xperm[s] with the
        NSF sign times xic[s] -- no gather buffer, no blend."""
        return """#ifdef MADMATRIX_GPUIMPL
      // === CROSSING SYMMETRY (GPU): this event's crossing-table row ===
      // (cross_gather, the base-slot view): base slot s reads the momentum of
      // input slot xperm[s], NSF sign times xic[s]. A row out of range gathers
      // the identity; the event's |M|^2 is then 0 (normalise_output).
      int xperm[npar], xic[npar];
      cross_gather( (int)( iflavor_ext / (unsigned int)nmaxflavor ), xperm, xic );
#else
""" + self.CROSSING_GATHER_HEAD + """      // 2 scratch external wavefunctions for the per-event NSF-sign blend
      fptype_momenta_sv pvec_x[2][np4];
      cxtype_amp_sv w_x[2][nw6];
      ALOHAOBJ aloha_x[2];
      aloha_x[0] = ALOHAOBJ{ pvec_x[0], w_x[0] };
      aloha_x[1] = ALOHAOBJ{ pvec_x[1], w_x[1] };
""" + self.CROSSING_GATHER_LOOP + """#endif
"""

    # The per-lane gather of the crossing preamble (CPU/SIMD), in two pieces
    # so that the recycled block (crossing_preamble_recycled) shares them
    CROSSING_GATHER_HEAD = """      // === CROSSING SYMMETRY: per-event momentum permutation (NOT vectorized) ===
      // Each event's crossing-table row (cross_gather, the base-slot view):
      // base slot s takes the momentum of input slot xperm[s], NSF sign xic[s].
      // A row out of range gathers the identity; its denominator is 0.
      // (momenta precision: double for FPTYPE=v, see xblend)
      alignas( madmatrix::cppAlign ) fptype_momenta xmom[npar * np4 * neppV];
      fptype_sv icsign[npar];
"""
    CROSSING_GATHER_LOOP = """      for( int ieppV = 0; ieppV < neppV; ++ieppV )
      {
        const int xcr = (int)( iflavorVec[ievt0 + ieppV] / nmaxflavor );
        int xperm[npar], xic[npar];
        cross_gather( xcr, xperm, xic );
        for( int s = 0; s < npar; ++s )
        {
          const int src = xperm[s];
          for( int ip4 = 0; ip4 < np4; ++ip4 )
            xmom[s * np4 * neppV + ip4 * neppV + ieppV] =
              MemoryAccessMomenta::ieventAccessIp4IparConst( momenta, ieppV, ip4, src );
          reinterpret_cast<fptype*>( &icsign[s] )[ieppV] = (fptype)xic[s];
        }
      }
"""

    def crossing_preamble_recycled(self):
        """The crossing preamble of the recycled block (calculate_all_jamps,
        CPU only): the same per-lane gather, without the blend scratch, which
        each crossed external of the recycled calls declares for itself (see
        _crossing_external_block, hr_orig)."""
        return self.CROSSING_GATHER_HEAD + self.CROSSING_GATHER_LOOP

    def _crossing_external_block(self, wf, argument):
        """External HELAS call under crossing symmetry (C++/SIMD).

        Reads the per-event permuted momenta (xmom, in crossed slot order) and
        applies the per-event NSF sign flip by computing the wavefunction twice
        and blending lane-wise through icsign. Every lane evaluates the same
        base helicity row ihel: a lane whose leg changed side (icsign -1) is
        fed the opposite helicity together with the opposite NSF flag, which is
        the same all-outgoing configuration (see sigmaKin, and the Fortran
        APPLY_CROSSING_ROWS). So the two calls are (+nsf, +h) and (-nsf, -h),
        h = hel_sv[s] (the row's helicity of base leg s, per lane), and the one
        good-helicity list serves every lane.
        get_amp downstream stays fully SIMD. Scalars carry no helicity, so
        their two calls only differ by the NSF flag. GPU: one event per
        thread, a direct call on the input slot xperm[s] with the helicity and
        the NSF flag both times xic[s] (see _crossing_preamble).

        --axial_gauge: a vector with a reference leg is vxxxxxr, its gauge
        vector the momentum at the reference's base slot (xmom slot ref on
        the CPU, input slot xperm[ref] on the GPU), as the fortran writer
        passes P(0,ref) of the crossed call."""
        routine = helas_call_writers.HelasCallWriter.mother_dict[
            argument.get_spin_state_number()].lower()
        routine = routine + 'x' * (6 - len(routine))
        spin = argument.get('spin')
        axial = spin == 3 and self.has_axial_gauge_ref(wf)
        ref = self.get_axial_gauge_ref(wf) - 1 if axial else None
        if axial:
            routine = routine + 'r'
        routine = routine + '<M_ACCESS, W_ACCESS>'
        s = wf.get('number_external') - 1
        me = wf.get('me_id') - 1
        if spin == 1:
            nsf = (-1) ** (wf.get('state') == 'initial')
        elif argument.is_boson():
            nsf = (-1) ** (wf.get('state') == 'initial')
        else:
            nsf = - (-1) ** wf.get_with_flow('is_part')
        # A leg marked off-shell ('*') takes the invariant mass of the
        # momentum that lands in its base slot, as the uncrossed call
        # (get_external_line) takes that of its own: crossing keeps the
        # particle of a slot up to its antiparticle, and the mass of a
        # momentum does not see the side flip. The flag is the slot's own
        # (wf); a crossing records only partners whose '*' legs pair up
        # (crossing_flavor_pairing). CPU: the gathered xmom slot s; GPU: the
        # input slot xperm[s], whose momentum (the thread's own event) gives
        # the invariant mass there too (backend/gpu/SigmaKin.cc).
        offshell = spin != 1 and wf.get('offshell')
        if offshell:
            mass = 'offshell_mass<M_ACCESS>( m_pars->%s, xmom, %d )' % (wf.get('mass'), s)
            gpu_mass = 'offshell_mass<M_ACCESS>( m_pars->%s, momenta, xperm[%d] )' % (wf.get('mass'), s)
        else:
            mass = gpu_mass = 'm_pars->%s' % wf.get('mass')

        def one_call(sign, obj, hel=None):
            if spin == 1:
                call = '%s( xmom, %+d, cFlavors[iflavor][%d], %s, %d );' % \
                       (routine, sign, s, obj, s)
            else:
                call = '%s( xmom, %s, %s, %+d, cFlavors[iflavor][%d], %s, %d%s );' % \
                       (routine, mass, hel, sign, s, obj, s,
                        ', %d' % ref if axial else '')
            return self.format_coupling(call)

        if self.hr_orig:
            return self._crossing_external_orig(one_call, spin, s, me, nsf)

        hel = None if spin == 1 else 'hel_sv[%d]' % s
        lines = ['#ifndef MADMATRIX_GPUIMPL']
        lines.append('      ' + one_call(nsf, 'aloha_x[0]', hel))
        lines.append('      ' + one_call(-nsf, 'aloha_x[1]', hel and '-' + hel))
        lines.append('      { const fptype_sv _sp = ( icsign[%d] + (fptype)1. ) * (fptype)0.5;' % s)
        lines.append('        const fptype_sv _sm = ( (fptype)1. - icsign[%d] ) * (fptype)0.5;' % s)
        lines.append('        for( int _k = 0; _k < np4; _k++ ) pvec_sv[%d][_k] = xblend( _sp, _sm, pvec_x[0][_k], pvec_x[1][_k] );' % me)
        lines.append('        for( int _k = 0; _k < nw6; _k++ ) w_sv[%d][_k] = _sp * w_x[0][_k] + _sm * w_x[1][_k];' % me)
        lines.append('        flv_copy( aloha_obj[%d], aloha_x[0] ); MADMATRIX_FLV_LANES( aloha_obj[%d], %d ); }' % (me, me, s))
        lines.append('#else')
        # GPU: one event per thread. Its crossing-table row was read by the
        # preamble: base slot s takes the momentum of input slot xperm[s] (the
        # ipar argument), charge conjugated through the NSF sign when xic[s] is
        # -1, and fed the base row's helicity times the same sign.
        if spin == 1:
            gpu = '%s( momenta, %+d * xic[%d], cFlavors[iflavor][%d], aloha_obj[%d], xperm[%d] );' % \
                  (routine, nsf, s, s, me, s)
        else:
            gpu = '%s( momenta, %s, hel_sv[%d] * xic[%d], %+d * xic[%d], cFlavors[iflavor][%d], aloha_obj[%d], xperm[%d]%s );' % \
                  (routine, gpu_mass, s, s, nsf, s, s, me, s,
                   ', xperm[%d]' % ref if axial else '')
        lines.append('      ' + self.format_coupling(gpu))
        lines.append('#endif\n')
        return '\n'.join(lines)

    def _crossing_external_orig(self, one_call, spin, s, me, nsf):
        """The crossed external of _crossing_external_block in the form the
        helicity recycler reads (hr_orig, CPU only): a head call it unfolds
        like any external -- (+nsf, h) into the leg's own slot -- then a
        //HREXT tail that CppDialect.render_external stamps after every copy,
        ${hel} being the copy's helicity and ${out} its slot. The tail makes
        the (-nsf, -h) call and keeps it on the lanes whose leg changed side
        (icsign -1): the base row's all-outgoing configuration, so the one
        good-helicity table serves every lane. It reaches the slot only through
        aloha_obj (the chunk functions of a big block see nothing else) and
        declares its own scratch."""
        hel = None if spin == 1 else 'hel_sv[%d]' % s
        tail_hel = None if spin == 1 else '-( ${hel} )'
        out = 'aloha_obj[${out}]'
        return '\n'.join([
            one_call(nsf, 'aloha_obj[%d]' % me, hel),
            '//HREXT %d' % s,
            '      {',
            '        fptype_momenta_sv _px[np4];',
            '        cxtype_amp_sv _wx[nw6];',
            '        ALOHAOBJ _ax{ _px, _wx };',
            '        ' + one_call(-nsf, '_ax', tail_hel),
            '        const fptype_sv _sp = ( icsign[%d] + (fptype)1. ) * (fptype)0.5;' % s,
            '        const fptype_sv _sm = ( (fptype)1. - icsign[%d] ) * (fptype)0.5;' % s,
            '        cxtype_amp_sv* _w = reinterpret_cast<cxtype_amp_sv*>( %s.w );' % out,
            '        for( int _k = 0; _k < np4; _k++ ) %s.pvec[_k] = xblend( _sp, _sm, %s.pvec[_k], _px[_k] );' % (out, out),
            '        for( int _k = 0; _k < nw6; _k++ ) _w[_k] = _sp * _w[_k] + _sm * _wx[_k];',
            '      }',
            '//HRENDEXT'])

    # AV - replace helas_call_writers.GPUFOHelasCallWriter method (improve formatting)
    # [GPUFOHelasCallWriter.format_coupling is called by GPUFOHelasCallWriter.get_external_line/generate_helas_call]
    # [GPUFOHelasCallWriter.get_external_line is called by GPUFOHelasCallWriter.get_external]
    # [=> GPUFOHelasCallWriter.get_external is called by GPUFOHelasCallWriter.generate_helas_call]
    # [GPUFOHelasCallWriter.generate_helas_call is called by UFOHelasCallWriter.get_wavefunction_call/get_amplitude_call]
    # (the MADMATRIX_TEST_DIVERGENCE variant of the first ipzxxx/imzxxx/
    # ixzxxx call is gone with them: get_external_line never emits those)
    def get_external(self, wf, argument):
        if getattr(self, 'use_crossing_ic', False):
            return self._crossing_external_block(wf, argument)
        line = self.get_external_line(wf, argument)
        split_line = line.split(',')
        split_line = [ str.lstrip(' ').rstrip(' ') for str in split_line] # AV
        # (AV join using ',': no need to add a space as this is done by format_call later on)
        line = ', '.join(split_line)
        line = line.replace( 'xxx(', 'xxx<M_ACCESS, W_ACCESS>(' )
        line = line.replace( 'xxxr(', 'xxxr<M_ACCESS, W_ACCESS>(' )
        line = line.replace( 'w_sv', 'w_fp' )
        line = self.flv_lanes_hook(line)
        text = '%s\n' # AV
        return text % line

    _FLV_LEG = re.compile(r'cFlavors\[iflavor\]\[(\d+)\], aloha_obj\[(\d+)\]')

    def flv_lanes_hook(self, line):
        """Follow an external call with MADMATRIX_FLV_LANES, which gives the
        wavefunction the flavour of each lane on a SIMD page of several
        flavours (JampsPreamble.h) and is empty in the other backends. The
        calls of --hel_recycling are read back by the recycler and run on
        pages of one flavour (umami.cc keeps sorting them): they get none."""
        if self.hr_orig:
            return line
        found = self._FLV_LEG.search(line)
        if not found:
            return line
        return '%s MADMATRIX_FLV_LANES( aloha_obj[%s], %s );' % (line, found.group(2), found.group(1))

    # AV - replace helas_call_writers.GPUFOHelasCallWriter method (vectorize w_sv)
    # This is the method that creates the ixxx/oxxx function calls in calculate_wavefunctions
    # [GPUFOHelasCallWriter.get_external_line is called by GPUFOHelasCallWriter.get_external]
    # [GPUFOHelasCallWriter.get_external (adding #ifdef CUDA) is called by GPUFOHelasCallWriter.generate_helas_call]
    # [GPUFOHelasCallWriter.generate_helas_call is called by UFOHelasCallWriter.get_wavefunction_call/get_amplitude_call]
    def get_external_line(self, wf, argument):
        # NB: always the generic ixxxxx/oxxxxx/vxxxxx/sxxxxx, never the
        # z-axis-optimised ipzxxx/imzxxx/ixzxxx (and their o counterparts) that
        # the base GPUFOHelasCallWriter picks for a massless external fermion.
        # Those assume px == py == 0 and E == +-pz for legs 1 and 2, which only
        # holds in the frames where the beams run along z. The matrix element is
        # called on momenta boosted into the frame the run card's me_frame asks
        # for (madevent: boost_to_frame in genps.f; mg7: the boost_to_frame
        # instruction madspace applies before the call), and in e.g. the rest
        # frame of one final-state particle the incoming partons are not along z
        # at all. Do not reintroduce them without gating on me_frame.
        call = ''
        call = call + helas_call_writers.HelasCallWriter.mother_dict[\
            argument.get_spin_state_number()].lower()
        # Fill out with X up to 6 positions
        call = call + 'x' * (6 - len(call))
        # Axial gauge: a vector leg that got a reference (a massless one, see
        # helas_call_writers.get_axial_gauge_refs) is written out as vxxxxxr,
        # which takes the momentum of another external leg as its gauge
        # reference; any other leg keeps vxxxxx. A massive fermion that got a
        # reference is ixxxxxr/oxxxxxr in the same way: the reference fixes
        # the axis its spin is quantised along
        axial = argument.get('spin') in (2, 3) and self.has_axial_gauge_ref(wf)
        if axial:
            call = call + 'r'
        # Specify namespace for Helas calls
        call = call + '( momenta,'
        if argument.get('spin') != 1:
            # For non-scalars, need mass and helicity. A massive leg marked
            # off-shell ('*', MadSpin's decaying particles) takes the invariant
            # mass of its momentum, as the Fortran output does (offshell_mass in
            # backend/*/SigmaKin.cc, per event in every backend); a massless one
            # keeps its zero mass rather than a rounding error. 'offshell' is
            # part of the call key, but the leg number and the mass are wf's own:
            # argument is whichever wavefunction first had this key.
            if argument.get('offshell') and str(wf.get('mass')).upper() != 'ZERO':
                call = call + 'offshell_mass<M_ACCESS>( m_pars->%%s, momenta, %d ), hel_sv[%%d],' \
                    % (wf.get('number_external') - 1)
            else:
                call = call + 'm_pars->%s, hel_sv[%d],'
        else:
            # AV This seems to be for scalars (spin==1???), pass neither mass nor helicity (#351)
            ###call = call + 'm_pars->%s,'
            call = call
        # Add flavor and the related ALOHA object
        if axial:
            call = call + '%+d, cFlavors[iflavor][%d], aloha_obj[%d], %d, %d );'
        else:
            call = call + '%+d, cFlavors[iflavor][%d], aloha_obj[%d], %d );'
        if axial:
            return self.format_coupling(call % \
                            (wf.get('mass'),
                                wf.get('number_external')-1,
                                # For boson, need initial/final here; for
                                # fermions, particle/antiparticle
                                (-1) ** (wf.get('state') == 'initial')
                                if argument.is_boson() else
                                - (-1) ** wf.get_with_flow('is_part'),
                                wf.get('number_external')-1,
                                wf.get('me_id')-1,
                                wf.get('number_external')-1,
                                self.get_axial_gauge_ref(wf)-1))
        if argument.get('spin') == 1:
            # AV This seems to be for scalars (spin==1???), pass neither mass nor helicity (#351)
            return call % \
                            (
                                ###wf.get('mass'),
                                # For boson, need initial/final here
                                (-1) ** (wf.get('state') == 'initial'),
                                wf.get('me_id')-1,
                                wf.get('number_external')-1,
                                wf.get('number_external')-1)
        elif argument.is_boson():
            ###misc.sprint(call)
            ###misc.sprint( (wf.get('mass'),
            ###                     wf.get('number_external')-1,
            ###                     # For boson, need initial/final here
            ###                     (-1) ** (wf.get('state') == 'initial'),
            ###                     wf.get('me_id')-1,
            ###                     wf.get('number_external')-1))
            return  self.format_coupling(call % \
                            (wf.get('mass'),
                                wf.get('number_external')-1,
                                # For boson, need initial/final here
                                (-1) ** (wf.get('state') == 'initial'),
                                wf.get('number_external')-1,
                                wf.get('me_id')-1,
                                wf.get('number_external')-1))
        else:
            return self.format_coupling(call % \
                            (wf.get('mass'),
                                wf.get('number_external')-1,
                                # For fermions, need particle/antiparticle
                                - (-1) ** wf.get_with_flow('is_part'),
                                wf.get('number_external')-1,
                                wf.get('me_id')-1,
                                wf.get('number_external')-1))

    # AV - replace helas_call_writers.GPUFOHelasCallWriter method (vectorize w_sv and amp_sv)
    def helas_call_dict(self, wf):
        """wf.get_helas_call_dict(), plus the model parameters of its custom
        propagator: alphaS-independent ones from cIPD, running ones per event"""
        call_dict = wf.get_helas_call_dict(index=0)
        call_dict['helas_parameters'] = self.running_parameter_arguments(wf)
        if isinstance(wf, helas_objects.HelasWavefunction):
            if not hasattr(self, 'propagator_params'):
                import aloha.create_aloha as create_aloha
                self.propagator_params = custom_propagator_parameters(
                    create_aloha.AbstractALOHAModel.from_model(self.get('model')).model)
            propagator = str(wf.get('particle').get('propagator'))
            running = {name for name, _ in self.propagator_parameters.get('P' + propagator, ())}
            call_dict['propa_pars'] = ''.join('m_pars->%s, ' % model_parameter_name(name)
                                              for name in self.propagator_params.get(propagator, [])
                                              if name not in running)
        return call_dict

    def generate_helas_call(self, argument):
        """Routine for automatic generation of C++ Helas calls
        according to just the spin structure of the interaction.

        First the call string is generated, using a dictionary to go
        from the spin state of the calling wavefunction and its
        mothers, or the mothers of the amplitude, to differentiate which call is
        done.

        Then the call function is generated, as a lambda which fills
        the call string with the information of the calling
        wavefunction or amplitude. The call has different structure,
        depending on the spin of the wavefunction and the number of
        mothers (multiplicity of the vertex). The mother
        wavefunctions, when entering the call, must be sorted in the
        correct way - this is done by the sorted_mothers routine.

        Finally the call function is stored in the relevant
        dictionary, in order to be able to reuse the function the next
        time a wavefunction with the same Lorentz structure is needed.
        """
        if not isinstance(argument, helas_objects.HelasWavefunction) and \
           not isinstance(argument, helas_objects.HelasAmplitude):
            raise self.PhysicsObjectError('get_helas_call must be called with wavefunction or amplitude')
        call = ''
        call_function = None
        if isinstance(argument, helas_objects.HelasAmplitude) and \
           argument.get('interaction_id') == 0:
            call = '#'
            call_function = lambda amp: call
            self.add_amplitude(argument.get_call_key(), call_function)
            return
        if isinstance(argument, helas_objects.HelasWavefunction) and \
               not argument.get('mothers'):
            # String is just ixxxxx, oxxxxx, vxxxxx or sxxxxx
            call_function = lambda wf: self.get_external(wf, argument)
        else:
            if isinstance(argument, helas_objects.HelasWavefunction):
                outgoing = argument.find_outgoing_number()
            else:
                outgoing = 0
            # Check if we need to append a charge conjugation flag
            l = [str(l) for l in argument.get('lorentz')]
            flag = []
            if argument.needs_hermitian_conjugate():
                flag = ['C%d' % i for i in argument.get_conjugate_index()]
            if isinstance(argument, helas_objects.HelasWavefunction) and argument.get('onshell') is False:
                flag.append('P1D') # D is for $ syntax -> offshell propagator only
            # Creating line formatting:
            # (AV NB: in the default code these two branches were identical, use a single branch)
            ###if isinstance(argument, helas_objects.HelasWavefunction): # AV e.g. FFV1P0_3 (output is wavefunction)
            ###    call = '%(routine_name)s(%(wf)s%(coup)s%(mass)s%(out)s);'
            ###else: # AV e.g. FFV1_0 (output is amplitude)
            ###    call = '%(routine_name)s(%(wf)s%(coup)s%(mass)s%(out)s);'
            call = '%(routine_name)s( %(wf)s%(coup)s%(mass)s%(parameters)s%(out)s );'
            # compute wf
            arg = {'routine_name': aloha_writers.combine_name('%s' % l[0], l[1:], outgoing, flag, True),
                   'wf': ('aloha_obj[%%(%d)d], ' * len(argument.get('mothers'))) % tuple(range(len(argument.get('mothers')))),
                   'coup': ('m_pars->%%(coup%d)s, ' * len(argument.get('coupling'))) % tuple(range(len(argument.get('coupling'))))
                   }
            # AV FOR PR #434: determine if this call needs aS-dependent or aS-independent parameters
            usesdepcoupl = None
            for coup in argument.get('coupling'):
                if isinstance(coup, base_objects.FLV_Coupling):
                    if usesdepcoupl is None: usesdepcoupl = False
                    elif usesdepcoupl: raise Exception('PANIC! this call seems to use both aS-dependent and aS-independent couplings?')
                    continue
                if coup.startswith('-'): 
                    coup = coup[1:]
                # Use the same implementation as in MadMatrixUFOModelConverter.is_event_dependent (assume self.model is the same)
                for key, coup_list in self.get('model')['couplings'].items():
                    if coup in coup_list:
                        if self.get('model').depends_on_scale(key):
                            if usesdepcoupl is None: usesdepcoupl = True
                            elif not usesdepcoupl: raise Exception('PANIC! this call seems to use both aS-dependent and aS-independent couplings?')
                        else:
                            if usesdepcoupl is None: usesdepcoupl = False
                            elif usesdepcoupl: raise Exception('PANIC! this call seems to use both aS-dependent and aS-independent couplings?')
            # AV FOR PR #434: CI_ACCESS for independent couplings and CD_ACCESS for dependent couplings
            if usesdepcoupl is None: raise Exception('PANIC! could not determine if this call uses aS-dependent or aS-independent couplings?')
            elif usesdepcoupl: caccess = 'CD_ACCESS'
            else: caccess = 'CI_ACCESS'
            ###if arg['routine_name'].endswith( '_0' ) : arg['routine_name'] += '<W_ACCESS, A_ACCESS, C_ACCESS>'
            ###else : arg['routine_name'] += '<W_ACCESS, C_ACCESS>'
            if arg['routine_name'].endswith( '_0' ) : arg['routine_name'] += '<W_ACCESS, A_ACCESS, %s>'%caccess
            else : arg['routine_name'] += '<W_ACCESS, %s>'%caccess
            if isinstance(argument, helas_objects.HelasWavefunction):
                #arg['out'] = 'w_sv[%(out)d]'
                arg['out'] = 'aloha_obj[%(out)d]'
                if aloha.complex_mass:
                    arg['mass'] = 'm_pars->%(CM)s, '
                else:
                    arg['mass'] = 'm_pars->%(M)s, m_pars->%(W)s, '
                if argument.get('onshell') is False:
                    # $-excluded propagator: the run card bw_cutoff, set at run
                    # time through umami_set_parameter (see SigmaKin.cc)
                    arg['mass'] += 'cBWCUTOFF, '
                arg['mass'] += '%(propa_pars)s'
            else:
                #arg['out'] = '&amp_sv[%(out)d]'
                arg['out'] = '&amp_fp[%(out)d]'
                arg['out2'] = 'amp_sv[%(out)d]'
                arg['mass'] = ''
            arg['parameters'] = '%(helas_parameters)s'
            call = call % arg
            # Now we have a line correctly formatted
            call_function = lambda wf: self.format_coupling(
                                         call % self.helas_call_dict(wf))
        # Add the constructed function to wavefunction or amplitude dictionary
        if isinstance(argument, helas_objects.HelasWavefunction):
            self.add_wavefunction(argument.get_call_key(), call_function)
        else:
            self.add_amplitude(argument.get_call_key(), call_function)

def combine_name(name, other_names, outgoing, tag=None, unknown_propa=False):
    """ build the name for combined aloha function """

    def myHash(target_string):
        suffix = ''
        if '%(propa)s' in target_string:
            target_string = target_string.replace('%(propa)s', '')
            suffix = '%(propa)s'

        if len(target_string) < 50:
            return '%s%s' % (target_string, suffix)
        else:
            return 'ALOHA_%s%s' % (str(hash(target_string.lower())).replace('-', 'm'), suffix)

    if tag and any(t.startswith('P') for t in tag[:-1]):
        # propagator need to be the last entry for the tag
        for i, t in enumerate(tag):
            if t.startswith('P'):
                tag.pop(i)
                tag.append(t)
                break

    # Two possible scheme FFV1C1_2_X or FFV1__FFV2C1_X
    # If they are all in FFVX scheme then use the first
    p = re.compile(r'^(?P<type>[RFSVT]{2,})(?P<id>\d+)$')
    routine = ''
    if p.search(name):
        base, id = p.search(name).groups()
        routine = name
        for s in other_names:
            try:
                base2, id2 = p.search(s).groups()
            except Exception:
                routine = ''
                break  # one matching not good -> other scheme
            if base != base2:
                routine = ''
                break  # one matching not good -> other scheme
            else:
                routine += '_%s' % id2

    if routine:
        if tag is not None:
            routine += ''.join(tag)
        if unknown_propa and outgoing:
            routine += '%(propa)s'
        if outgoing is not None:
            return myHash(routine) + '_%s' % outgoing
        else:
            return myHash(routine)

    if tag is not None:
        addon = ''.join(tag)
    else:
        addon = ''
        if 'C' in name:
            short_name, addon = name.split('C', 1)
            try:
                addon = 'C' + str(int(addon))
            except Exception:
                addon = ''
            else:
                name = short_name
    if unknown_propa:
        addon += '%(propa)s'

    if outgoing is not None:
        return myHash('_'.join((name,) + tuple(other_names))) + addon + '_%s' % outgoing
    else:
        return myHash('_'.join((name,) + tuple(other_names))) + addon
#------------------------------------------------------------------------------------
