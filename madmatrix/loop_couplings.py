"""The couplings, masses and widths of a C++ virtual (dev/notes/nlo_madmatrix_virtual_phase3d.md,
the bridge): LoopCouplings.h, the model's parameters and couplings that the virtual's kernel
reads (its coupling_names and parameter_names, madmatrix/loop_numerator.py), computed in a real
type R (backend/common/LoopModel.h) from the external parameters of the param card, as MadLoop's
couplings.f and its quadruple-precision mp_couplings.f compute them: those that depend on neither
the strong coupling nor the renormalisation scale once per run (independent), the others for each
event from G and MU_R (event). The virtual's library takes them in double, its rescue in
double-double (the card's values promoted, as MadLoop's MP__ parameters).

The widths that an NLO run compiles as zero (output.py, zero_nlo_widths) are zero here too.

The parameters that running.py evolves (running_blocks, madmatrix/model_handling.py) are those of
each event too: event takes them at the extra scale of the event, which LoopModelValues.cc
evolves them to from their card values as RunningEvolution.h does for the tree matrix elements
(runningMatrices, runningCard), or at their card values. The extra scale mu' itself (the
parameter of block LOOP, code 2, of a model with running.py, which its UV counterterms read in
log(mu'^2/MU_R^2)) is an input of each event too, MU_EXTRA, as the model's UPDATE_AS_PARAM sets
it for MadLoop (mue_ref_fixed, or mue_over_ref times the scale of the event).
"""

import functools
import math
import re

from madgraph import MadMatrixRefusal
from madgraph.iolibs import ufo_expression_parsers


class LoopCouplingsError(MadMatrixRefusal):
    pass


IDENTIFIER = re.compile(r'(?<![\w.:])([A-Za-z_]\w*)')
LITERAL = re.compile(r'(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)(?![\w.])')
# what the C++ parser writes that LoopModel.h names otherwise
RENAMES = (('std::complex<double>', 'Cx<R>'), ('M_PI', 'pi<R>()'))
# the scales of an event: the strong coupling (aS from G) and the renormalisation scale
EVENT_INPUTS = ('aS', 'G', 'MU_R')
# the functions of LoopModel.h, for R and Cx<R>: an expression that calls another is refused
FUNCTIONS = frozenset((
    'R', 'Cx', 'toReal', 'toComplex', 'pow', 'sqrt', 'cbrt', 'exp', 'log', 'log10',
    'sin', 'cos', 'tan', 'cot', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh',
    'real', 'imag', 'conj', 'arg', 'phase', 'ABS', 'COND', 'condif', 'nonzero', 'RECMS',
    'reglog', 'reglogp', 'reglogm', 'regsqrt', 'grreglog'))
CALL = re.compile(r'(?<![\w.:])([A-Za-z_]\w*)\s*\(')
# a parameter of the kernel that is a part of a complex one: in the complex-mass scheme, the
# real and imaginary parts of MadLoop's CMASS_<mass> (loop_numerator.py, complex_mass_parts)
PART = re.compile(r'^(DBLE|DIMAG)\((\w+)\)$')


class LoopModelExpressionParser(ufo_expression_parsers.UFOExpressionParserCPP):
    """The C++ parser, whose conditional expressions LoopModel.h writes as MadLoop's Fortran
    parser does: condif (CONDIF), complex, rather than C++'s ?:, which a double-double
    condition cannot take and two branches of different types cannot give"""

    # ply would start from the rule of the lowest line, one of these
    start = 'statement'

    def p_expression_if(self, p):
        "expression :   expression IF boolexpression ELSE expression "
        p[0] = 'condif(%s,%s,%s)' % (p[3], p[1], p[5])

    def p_expression_ifimplicit(self, p):
        "expression :   expression IF expression ELSE expression "
        p[0] = 'condif(nonzero(%s),%s,%s)' % (p[3], p[1], p[5])

    def p_expression_func(self, p):
        '''expression : CSC group
                      | SEC group
                      | ACSC group
                      | ASEC group
                      | TAN group
                      | ATAN group
                      | RE group
                      | IM group
                      | ARG group
                      | SQRT group
                      | CONJ group
                      | REGLOG group
                      | REGLOGP group
                      | REGLOGM group
                      | BUILTIN group '''
        # cmath.sqrt, complexconjugate and arg of a complex argument, as MadLoop's Fortran
        # writes them (sqrt(dcmplx(x)), conjg(DCMPLX(x)), arg(DCMPLX(x))): the square root of a
        # negative real is imaginary, not NaN
        functions = {'cmath.sqrt': 'sqrt', 'sqrt': 'sqrt', 'complexconjugate': 'conj', 'arg': 'arg'}
        if p[1] in functions:
            p[0] = '%s(toComplex%s)' % (functions[p[1]], p[2])
        else:
            super().p_expression_func(p)


@functools.lru_cache(maxsize=None)
def _parser():
    """One parser for every expression: building ply's tables costs about 25 ms, as much as
    an output's whole C++ virtual otherwise"""
    return LoopModelExpressionParser()


@functools.lru_cache(maxsize=None)
def cpp(expression):
    """The C++ of a UFO expression for LoopModel.h: every constant an R"""
    text = _parser().parse(expression)
    for old, new in RENAMES:
        text = text.replace(old, new)
    # an integer as a double constant (the parser writes 65536 for 65536.)
    return LITERAL.sub(lambda m: 'R( %s )' % (m.group(1) if re.search(r'[.eE]', m.group(1)) else m.group(1) + '.'), text)


def running_entry(entry, variables):
    """An entry of M1 or M2 of a RunningBlock (a float, or a Python expression of the UFO
    parameters) as LoopModel.h's C++ of the model's variables"""
    if not isinstance(entry, str):
        return 'R( %r )' % float(entry)
    from madmatrix.model_handling import model_parameter_name

    def rename(match):
        renamed = model_parameter_name(match.group(1))
        return renamed if renamed in variables else match.group(1)
    return IDENTIFIER.sub(rename, cpp(entry))


def write_loop_couplings(model, name, coupling_names, parameter_names, zero_widths=(),
                         running=()):
    """LoopCouplings_<name>: (header text, the names of the external parameters it reads, the
    extra scale of running.py that its couplings read for each event or None). running: the
    RunningBlocks of the couplings (model_handling.running_blocks)."""
    variables = {}
    order = []
    for key, objects in list(model['parameters'].items()) + list(model['couplings'].items()):
        for obj in objects:
            if obj.name in variables:
                continue
            variables[obj.name] = obj
            order.append(obj.name)
    external = set(obj.name for obj in model['parameters'].get(('external',), []))
    # the kernel's parameters: (the model's variable, its part: None, 'real' or 'imag'); a
    # CMASS_<mass> that the model lacks (no width) is the mass, real
    parts = []
    for parameter in parameter_names:
        match = PART.match(parameter)
        if not match:
            parts.append((parameter, None))
            continue
        var, part = match.group(2), 'real' if match.group(1) == 'DBLE' else 'imag'
        if var not in variables and var.startswith('CMASS_') and var[len('CMASS_'):] in variables:
            var, part = var[len('CMASS_'):], part if part == 'real' else 'zero'
        parts.append((var, part))
    expressions = {}
    for var in order:
        if var not in external:
            expressions[var] = cpp(variables[var].expr)
    # the parameters that running.py evolves, block after block, and the C++ of the entries of
    # their matrices that are not zero: (matrix, index, text)
    running_names = [p for block in running for p in block.parameters]
    running_set = set(running_names)
    entries, first = [], 0
    for block in running:
        size = len(block.parameters)
        for matrix in ('m1', 'm2'):
            entries += [(matrix, first + size * row + column, running_entry(value, variables))
                        for row, values in enumerate(getattr(block, matrix))
                        for column, value in enumerate(values) if value]
        first += size * size
    nentry = first
    entry_reads = set(n for _, _, text in entries for n in IDENTIFIER.findall(text) if n in variables)
    # the extra scale mu' of running.py (block LOOP, code 2), which the Fortran sets for each event
    # (export_v4.py, UPDATE_AS_PARAM) whether or not the couplings use the parameters it evolves
    extra_scales = set(p.name for p in model['parameters'].get(('external',), [])
                       if model.get('running_elements') and p.lhablock.lower() == 'loop'
                       and tuple(p.lhacode) == (2,))
    # the closure of what the kernel reads
    needed = set()
    todo = list(coupling_names) + [var for var, _ in parts] + running_names + sorted(entry_reads)
    # the electric charge that UMAMI_IN_G_EW is relative to, as MadMatrix's ewReference
    # (model_handling.py): from aEWM1, else ee
    ew_name = next((n for n in ('aEWM1', 'mdl_ee') if n in variables), None)
    if ew_name:
        todo.append(ew_name)
    while todo:
        var = todo.pop()
        if var in needed:
            continue
        if var not in variables:
            raise LoopCouplingsError('%s is neither a parameter nor a coupling of the model' % var)
        needed.add(var)
        if var in expressions:
            todo += [n for n in IDENTIFIER.findall(expressions[var]) if n in variables]
            unknown = set(CALL.findall(expressions[var])) - FUNCTIONS - set(variables)
            if unknown:
                raise LoopCouplingsError('%s calls %s, which LoopModel.h does not have'
                                         % (var, ', '.join(sorted(unknown))))
    # the event inputs, whatever the model makes of them: aS from G
    needed.update(n for n in EVENT_INPUTS if n in variables)
    if 'aS' not in variables or 'G' not in variables or 'MU_R' not in variables:
        raise LoopCouplingsError('the model has no aS, G or MU_R')
    # the extra scale, an input of each event (MU_EXTRA) rather than a card value
    extra_scale = next(iter(sorted(needed & extra_scales)), None)
    inputs = set(EVENT_INPUTS) | (set([extra_scale]) if extra_scale else set())
    # those of each event: the inputs, the parameters that running.py evolves and what depends
    # on them
    event = inputs | running_set
    for var in order:
        if var in expressions and var in needed and \
                any(n in event for n in IDENTIFIER.findall(expressions[var])):
            event.add(var)
    running_dependent = set(running_set)
    for var in order:
        if var in expressions and var in needed and \
                any(n in running_dependent for n in IDENTIFIER.findall(expressions[var])):
            running_dependent.add(var)
    running_masses = sorted(set(var for var, _ in parts) & running_dependent)
    if running_masses:
        raise LoopCouplingsError('the masses or widths %s depend on the parameters that '
                                 'running.py evolves' % ', '.join(running_masses))
    if entry_reads & event:
        raise LoopCouplingsError('running.py evolves %s with terms that depend on %s'
                                 % (', '.join(running_names), ', '.join(sorted(entry_reads & event))))
    # in an order where each comes after what it reads
    done = set(n for n in needed if n in external)
    ordered = []
    pending = [v for v in order if v in needed and v not in external and v not in inputs]
    while pending:
        progress = False
        for var in list(pending):
            reads = set(n for n in IDENTIFIER.findall(expressions[var]) if n in variables)
            if reads <= done | inputs:
                ordered.append(var)
                done.add(var)
                pending.remove(var)
                progress = True
        if not progress:
            raise LoopCouplingsError('the parameters %s read one another' % ', '.join(sorted(pending)))
    externals = [v for v in order if v in needed and v in external and v not in inputs]
    widths = set(zero_widths) - set(['ZERO'])
    constants = externals + [v for v in ordered if v not in event]
    per_event = [v for v in ordered if v in event]

    def kind(var):
        if var in external:
            return 'R'
        return 'Cx<R>' if variables[var].type == 'complex' else 'R'

    def member(text):
        # the constants are members of the model, m.<name>, in the expressions of an event; the
        # parameters that running.py evolves are those of the event
        return IDENTIFIER.sub(lambda match: 'm.' + match.group(1)
                              if match.group(1) in constants and match.group(1) not in running_set
                              else match.group(1), text)

    def value(var, text):
        return '%s( %s )' % ('toComplex' if kind(var) == 'Cx<R>' else 'toReal', text)

    out = []
    out.append('// Generated by madmatrix/loop_couplings.py: the couplings, masses and widths of the virtual')
    out.append('// %s, from the external parameters of the param card (LoopModel.h)' % name)
    out.append('#ifndef LOOP_COUPLINGS_%s_H\n#define LOOP_COUPLINGS_%s_H 1' % (name, name))
    out.append('#include "LoopModel.h"')
    out.append('namespace madmatrix\n{\nnamespace loop\n{\nnamespace model\n{')
    out.append('struct LoopCouplings_%s' % name)
    out.append('{')
    out.append('  // the external parameters it reads by name (the strong coupling and the renormalisation')
    out.append('  // scale are those of each event)')
    out.append('  static constexpr int nexternal = %d;' % len(externals))
    out.append('  static constexpr const char* external_names[%d] = { %s };'
               % (max(1, len(externals)), ', '.join('"%s"' % v for v in externals) or 'nullptr'))
    # where the card has them: its block and the codes in it, with the strong coupling's and the
    # scale's (the values without an input of the event) after the others
    def card_entry(var):
        codes = list(variables[var].lhacode) + [0, 0]
        # the model's value, which a card without the entry gives (the events give aS and MU_R)
        fallback = 'std::numeric_limits<double>::quiet_NaN()'
        if var not in ('aS', 'MU_R') and math.isfinite(complex(variables[var].value).real):
            fallback = repr(complex(variables[var].value).real)
        return '{ "%s", %d, { %d, %d }, %s }' % (variables[var].lhablock.lower(), len(variables[var].lhacode),
                                                codes[0], codes[1], fallback)
    out.append('  static constexpr int ncard = %d; // external_names, aS, MU_R' % (len(externals) + 2))
    out.append('  static constexpr CardEntry card[%d] = { %s };'
               % (len(externals) + 2, ', '.join(card_entry(v) for v in externals + ['aS', 'MU_R'])))
    out.append('  static constexpr int ncouplings = %d, nparameters = %d;' % (len(coupling_names), len(parameter_names)))
    out.append('  // the couplings read the extra scale of running.py, MU_EXTRA of event (%s)'
               % (extra_scale or 'none'))
    out.append('  static constexpr bool reads_extra_scale = %s;' % ('true' if extra_scale else 'false'))
    out.append('  // the masses and widths do not depend on the strong coupling or the scale: one set for a run')
    out.append('  static constexpr bool parameters_per_event = %s;'
               % ('true' if any(v in event for v, _ in parts) else 'false'))
    out.append('  // the model\'s values that no event changes')
    out.append('  template<class R>')
    out.append('  struct Model')
    out.append('  {')
    out.append('    R ew_reference; // the electric charge of the card, 0 for a model without one')
    for var in constants:
        out.append('    %s %s;' % (kind(var), var))
    if not constants:
        out.append('    char unused = 0;')
    out.append('  };')
    out.append('  // the constants from the card\'s values external[nexternal] (the widths of the external')
    out.append('  // particles that the run compiles as zero, zero)')
    out.append('  template<class R>')
    out.append('  static void independent( [[maybe_unused]] const double* external, [[maybe_unused]] Model<R>& m )')
    out.append('  {')
    for i, var in enumerate(externals):
        if var in widths:
            out.append('    m.%s = R( 0. ); // compiled as zero' % var)
        else:
            out.append('    m.%s = R( external[%d] );' % (var, i))
    for var in constants[len(externals):]:
        out.append('    m.%s = %s;' % (var, value(var, member(expressions[var]))))
    if ew_name == 'aEWM1' and ew_name in constants:
        out.append('    m.ew_reference = sqrt( R( 4. ) * pi<R>() / fabs( toReal( m.aEWM1 ) ) );')
    elif ew_name == 'mdl_ee' and ew_name in constants:
        out.append('    m.ew_reference = fabs( toReal( m.mdl_ee ) );')
    else:
        out.append('    m.ew_reference = R( 0. );')
    out.append('  }')
    scales = list(dict.fromkeys(block.scale_block for block in running))
    out.append('  // the parameters that running.py evolves, block after block (running_blocks,')
    out.append('  // madmatrix/model_handling.py): C(mu\') = exp( M1 r1 + M2 r2 ) C(Q), from the scale Q of the')
    out.append('  // param card block running_scale_blocks[running_block_scale[b]] of their block b')
    out.append('  static constexpr int nrunning = %d, nrunning_scale = %d, nrunning_block = %d, nrunning_entry = %d;'
               % (len(running_names), len(scales), len(running), nentry))
    out.append('  static constexpr const char* running_scale_blocks[%d] = { %s };'
               % (max(1, len(scales)), ', '.join('"%s"' % s for s in scales) or 'nullptr'))
    out.append('  static constexpr int running_block_size[%d] = { %s };'
               % (max(1, len(running)), ', '.join(str(len(b.parameters)) for b in running) or '0'))
    out.append('  static constexpr int running_block_scale[%d] = { %s };'
               % (max(1, len(running)), ', '.join(str(scales.index(b.scale_block)) for b in running) or '0'))
    out.append('  // their card values C(Q), and M1 and M2 of their blocks, block after block, each row major')
    out.append('  static void runningCard( [[maybe_unused]] const Model<double>& m, [[maybe_unused]] double* c )')
    out.append('  {')
    for i, var in enumerate(running_names):
        out.append('    c[%d] = m.%s;' % (i, var))
    out.append('  }')
    out.append('  static void runningMatrices( [[maybe_unused]] const Model<double>& m, [[maybe_unused]] double* m1, '
               '[[maybe_unused]] double* m2 )')
    out.append('  {')
    if entries:
        out.append('    typedef double R;')
    for matrix, index, text in entries:
        out.append('    %s[%d] = toReal( %s );' % (matrix, index, member(text)))
    out.append('  }')
    out.append('  // the couplings[ncouplings] and parameters[nparameters] of one event: the kernel\'s')
    out.append('  // coupling_names and parameter_names at the strong coupling G, alpha_s aS, the scale MU_R')
    out.append('  // and the extra scale of running.py MU_EXTRA (reads_extra_scale)')
    out.append('  // (MadLoop\'s G and AS, which its quadruple-precision rescue promotes: MP__G = G, MP__AS = AS),')
    out.append('  // and the parameters that running.py evolves at running[nrunning] (their card values for null)')
    out.append('  template<class R>')
    out.append('  static void event( [[maybe_unused]] const Model<R>& m, [[maybe_unused]] const R& G, [[maybe_unused]] const R& aS, '
               '[[maybe_unused]] const R& MU_R, [[maybe_unused]] const R& MU_EXTRA, [[maybe_unused]] const double* running, '
               'Cx<R>* couplings, R* parameters )')
    out.append('  {')
    if extra_scale:
        out.append('    [[maybe_unused]] const R %s = MU_EXTRA;' % extra_scale)
    for i, var in enumerate(running_names):
        out.append('    [[maybe_unused]] const R %s = running ? R( running[%d] ) : m.%s;' % (var, i, var))
    for var in per_event:
        if var == 'G':
            continue
        out.append('    [[maybe_unused]] const %s %s = %s;' % (kind(var), var, value(var, member(expressions[var]))))
    for i, var in enumerate(coupling_names):
        out.append('    couplings[%d] = toComplex( %s );' % (i, 'm.' + var if var in constants else var))
    for i, (var, part) in enumerate(parts):
        text = 'm.' + var if var in constants else var
        if part == 'zero':
            text = 'R( 0. )'
        elif part:
            text = '%s( toComplex( %s ) )' % (part, text)
        out.append('    parameters[%d] = toReal( %s );' % (i, text))
    out.append('  }')
    out.append('};')
    out.append('// the process\'s, for LoopModelValues.cc')
    out.append('typedef LoopCouplings_%s LoopCouplingsOfProcess;' % name)
    out.append('}\n}\n}\n#endif')
    return '\n'.join(out) + '\n', externals, extra_scale
