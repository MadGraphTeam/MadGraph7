"""C++ loop-vertex routines for the MadMatrix port of MadLoop's numerator.

dev/notes/nlo_madmatrix_virtual_phase3d.md, pieces 1 and 2. A loop-vertex
routine (FFV1L1_2, VVV1L2P0_1, ...) gives the coefficients of the outgoing loop
line as a polynomial in the loop momentum q, for each component of the
incoming one: COEFF(j,m,k) of ALOHAWriterForFortranLoop, here COEFF[k][m][j]
(see LoopPolynomial.h). The routines are written from the same ALOHA
expressions as the Fortran ones, in terms of fptype and cxtype_sv, so the same
source builds for every backend and with FPTYPE=dd.

Each routine comes with two updaters of a loop wavefunction, which leave out
the coefficients that are zero whatever the inputs:
  <NAME>_UPDATE<RA, LCUT>: MadLoop's UPDATE_WL_<RA>_<RB> with this vertex;
  <NAME>_TERMINAL<RA>: the last update of a loop and its trace in one step
  (MadLoop's DP_TERMINAL_WL followed by the trace of MERGE_WL).
loop::update_wl and loop::terminal_wl of LoopPolynomial.h are the dense
versions they are checked against.

They are most of the code of a kernel, and the same for every kernel of an
output: the header declares the instantiations that the kernels call extern
templates, for units of their own to define (routine_units).
"""

from io import StringIO

import aloha
from aloha import aloha_writers
from madgraph import MadMatrixRefusal
import madgraph.various.q_polynomial as q_polynomial
from madmatrix.model_handling import MadMatrixALOHAWriter


class MadMatrixALOHALoopWriter(MadMatrixALOHAWriter):
    """Write one loop-vertex routine and its updaters in C++."""

    # WriterFactory hands the loop expressions (SplitCoefficient) to a writer
    # class only when it says it writes them
    loop_writer = True

    def __init__(self, abstract_routine, dirpath, options=None):
        super().__init__(abstract_routine, dirpath, options=options)
        # the incoming loop line, as in ALOHAWriterForFortranLoop
        self.l_id = [int(c[1:]) for c in abstract_routine.tag if c[0] == 'L'][0]
        self.l_helas_id = self.l_id
        if 'C%s' % ((self.l_id + 1) // 2) in abstract_routine.tag:
            self.l_helas_id += self.l_id % 2 - (self.l_id + 1) % 2
        self.rank = abstract_routine.expr.get_max_rank()
        self.ncoef = q_polynomial.get_number_of_coefs_for_rank(self.rank)
        self.in_size = self.type_to_size[self.particles[self.l_id - 1]] - 2
        self.out_size = None
        # (k, m, j) of the coefficients that are not identically zero
        self.nonzero = None

    # The coupling arrives as one complex number per event, resolved by the
    # caller (flavour, sign): no Ccoeff sign carrier as in the tree routines.
    def change_var_format(self, obj):
        return aloha_writers.ALOHAWriterForCPP.change_var_format(self, obj)

    def define_argument_list(self, couplings=None):
        """The loop momentum in, the tree wavefunctions, the couplings, the
        mass (and width) of the outgoing line: ALOHAWriterForFortranLoop's
        order, without the outgoing momentum and the coefficients."""
        call_arg = [('loop_momentum', 'P%d' % self.l_helas_id)]
        for index, spin in enumerate(self.particles):
            if index + 1 in (self.outgoing, self.l_helas_id):
                continue
            call_arg.append(('aloha%s' % spin, '%s%d' % (spin, index + 1)))
        if couplings is None:
            couplings = sorted((name for _, name in self.declaration if name.startswith('COUP')),
                               key=lambda name: int(name[4:]) if name[4:] else 0) or ['COUP']
        call_arg.extend(('coupling', name) for name in couplings)
        if aloha.complex_mass:
            call_arg.append(('complex_mass', 'M%d' % self.outgoing))
        else:
            call_arg.append(('mass', 'M%d' % self.outgoing))
            call_arg.append(('mass', 'W%d' % self.outgoing))
        self.call_arg = call_arg
        return call_arg

    def define_expression(self):
        """The coefficients COEFF[(k*NB+m)*OUT+j], zeros included, and the set
        of those that are not zero"""
        out = StringIO()
        for name in sorted(self.routine.contracted, key=lambda n: (len(n), n)):
            out.write('    const cxtype_sv %s = %s;\n' % (name, self.write_obj(self.routine.contracted[name])))
        for name in sorted(self.routine.fct, key=lambda n: (len(n), n)):
            fct, objs = self.routine.fct[name]
            args = [self.write_obj(obj) for obj in objs]
            fmt = self.get_fct_format(fct)
            try:
                value = fmt % ','.join(args)
            except TypeError:
                value = fmt % tuple(args)
            out.write('    const cxtype_sv %s = %s;\n' % (name, value))
        global_coupling = 'Coup(1)' not in self.routine.infostr
        polynomial = q_polynomial.Polynomial(self.rank)
        # listindices yields one list, updated in place: copy each value
        indices = [list(ind) for ind in list(self.routine.expr.values())[0].listindices()]
        self.out_size = len(indices)
        self.nonzero = set()
        for k in range(self.in_size):
            for m in range(self.ncoef):
                powers = polynomial.get_coef_at_position(m)
                key = tuple([powers.count(mu) for mu in range(4)] +
                            [0] * k + [1] + [0] * (self.in_size - 1 - k))
                expr = self.routine.expr.get(key)
                for ind in indices:
                    j = self.pass_to_HELAS(ind)
                    position = (k * self.ncoef + m) * self.out_size + j
                    data = expr.get_rep(ind) if expr else 0
                    if data:
                        value = self.write_obj(data)
                        if global_coupling:
                            value = 'COUP * %s' % value
                        out.write('    COEFF[%d] = %s;\n' % (position, value))
                        self.nonzero.add((k, m, j))
                    else:
                        out.write('    COEFF[%d] = cxzero_sv();\n' % position)
        text = out.getvalue()
        constants = StringIO()
        for name, value in (('one', '1.'), ('two', '2.'), ('half', '1. / 2.'), ('quarter', '1. / 4.')):
            if name in text:
                constants.write('    constexpr fptype %s( %s );\n' % (name, value))
        return constants.getvalue() + text

    def arguments(self):
        """The arguments of the routine, with their types"""
        args = []
        for kind, argname in self.call_arg:
            if kind == 'loop_momentum':
                args.append('const fptype_sv %s[4]' % argname)
            elif kind.startswith('aloha'):
                args.append('const ALOHAOBJ& %s' % argname)
            elif kind == 'coupling':
                args.append('const cxtype_sv& %s' % argname)
            elif kind == 'complex_mass':
                args.append('const cxtype %s' % argname)
            else:
                args.append('[[maybe_unused]] const fptype %s' % argname)
        args.append('fptype_sv P%d[4]' % self.outgoing)
        args.append('cxtype_sv COEFF[]')
        return args

    def instantiations(self, updaters):
        """The declarations of the routine and of its updaters among updaters
        ('<NAME>_UPDATE<RA, LCUT>', '<NAME>_TERMINAL<RA>') with the template
        arguments of a kernel"""
        args = ', '.join(self.arguments()).replace('[[maybe_unused]] ', '')
        return (['void %s<KernelAccessWavefunctions<false>>( %s )' % (self.name, args)] +
                ['void %s( const cxtype_sv* __restrict__ A, const cxtype_sv* __restrict__ B, '
                 'cxtype_sv* __restrict__ C )' % updater for updater in sorted(updaters)
                 if updater.startswith((self.name + '_UPDATE<', self.name + '_TERMINAL<'))])

    def get_header_txt(self, name=None, couplings=None, mode='', **opt):
        if name is None:
            name = self.name
        args = self.arguments()
        indent = ' ' * len('  %s( ' % name)
        return ('  // The coefficients of the loop line %(lin)d -> %(lout)d, rank %(rank)d:'
                ' COEFF[k][m][j], k < %(nin)d, m < %(nb)d, j < %(nout)d\n'
                '  template<class W_ACCESS>\n'
                '  __host__ __device__ MADMATRIX_LOOP_NOINLINE void\n'
                '  %(name)s( %(args)s )\n  {\n') % {
                    'lin': self.l_helas_id, 'lout': self.outgoing, 'rank': self.rank,
                    'nin': self.in_size, 'nb': self.ncoef, 'nout': self.out_size,
                    'name': name, 'args': (',\n' + indent).join(args)}

    def get_declaration_txt(self, add_i=True, **opt):
        out = StringIO()
        for kind, argname in self.call_arg:
            if kind.startswith('aloha'):
                out.write('    const cxtype_amp_sv* w%s = W_ACCESS::kernelAccessConst( %s.w );\n'
                          % (argname, argname))
        out.write('    [[maybe_unused]] const cxtype_sv cI = cxmake( fptype( 0 ), fptype( 1 ) );\n')
        return out.getvalue()

    def get_momenta_txt(self):
        """The momentum of the outgoing line, P_out = P_in + the tree momenta,
        and the tree momenta the expressions read"""
        out = StringIO()
        signs = self.get_momentum_conservation_sign()
        terms = []
        for i, spin in enumerate(self.particles):
            leg = i + 1
            if leg == self.outgoing:
                continue
            if leg == self.l_helas_id:
                terms.append('%sP%d[%%(j)d]' % (signs[i], leg))
                continue
            terms.append('%s%s%d.pvec[%%(j)d]' % (signs[i], spin, leg))
            if self.declaration.is_used('P%d' % leg):
                sign = self.get_P_sign(leg) or '+'
                out.write('    const fptype_sv P%d[4] = { %s };\n' % (
                    leg, ', '.join('%s%s%d.pvec[%d]' % (sign, spin, leg, j) for j in range(4))))
        for j in range(4):
            out.write('    P%d[%d] = %s;\n' % (self.outgoing, j, ''.join(terms) % {'j': j}))
        # 1/M^2 of the massive vector line out, of its propagator's P P / M^2, 0 for a massless
        # one: ALOHAWriterForFortranLoop's OM, complex in the complex-mass scheme
        name = 'OM%d' % self.outgoing
        if self.declaration.is_used(name):
            mass = 'M%d' % self.outgoing
            if aloha.complex_mass:
                out.write('    const cxtype %s = ( cxreal( %s ) == 0 && cximag( %s ) == 0 ) ? cxmake( fptype( 0 ), fptype( 0 ) ) '
                          ': fptype( 1 ) / ( %s * %s );\n' % (name, mass, mass, mass, mass))
            else:
                out.write('    const fptype %s = ( %s == 0 ) ? fptype( 0 ) : fptype( 1 ) / ( %s * %s );\n'
                          % (name, mass, mass, mass))
        return out.getvalue()

    def get_foot_txt(self, **opt):
        return '  }\n\n'

    def write(self, mode=None, **opt):
        """The routine and its two updaters, as one text"""
        self.mode = mode
        core = self.define_expression()
        # the axial gauge's PSN, and 1/M^2 of a line other than the one out (no mass of it here)
        unsupported = sorted(name for _, name in self.declaration
                             if name.startswith('PSN') or
                             (name.startswith('OM') and name != 'OM%d' % self.outgoing))
        if unsupported:
            raise MadMatrixRefusal('Loop routine %s reads %s, which its C++ writer does not define'
                                   % (self.name, ', '.join(unsupported)))
        self.define_argument_list()
        out = StringIO()
        out.write(self.get_header_txt())
        out.write(self.get_declaration_txt())
        out.write(self.get_momenta_txt())
        out.write(core)
        out.write(self.get_foot_txt())
        out.write(self.write_update())
        out.write(self.write_terminal())
        return out.getvalue()

    def _b(self, k, m, j):
        return 'B[%d]' % ((k * self.ncoef + m) * self.out_size + j)

    def write_update(self):
        """<NAME>_UPDATE<RA, LCUT>(A, B, W): W[i][pos(l,m)][j] = sum_k
        A[i][l][k] * B[k][m][j] over the nonzero B[k][m][j] only"""
        nin, nout, rb = self.in_size, self.out_size, self.rank
        out = StringIO()
        out.write('  // %s_UPDATE<RA, LCUT>: loop::update_wl<RA, %d, LCUT, %d, %d> without the zeros of %s\n'
                  % (self.name, rb, nin, nout, self.name))
        out.write('  template<int RA, int LCUT>\n  __host__ __device__ MADMATRIX_LOOP_NOINLINE void\n')
        out.write('  %s_UPDATE( const cxtype_sv* __restrict__ A, const cxtype_sv* __restrict__ B, '
                  'cxtype_sv* __restrict__ W )\n  {\n' % self.name)
        out.write('    constexpr int NA = loop::ncoef( RA ), NW = loop::ncoef( RA + %d );\n' % rb)
        out.write('    constexpr const loop::Product<RA, %d>& pos = loop::product<RA, %d>;\n' % (rb, rb))
        out.write('    for( int n = 0; n < LCUT * NW * %d; n++ ) W[n] = cxzero_sv();\n' % nout)
        out.write('    for( int i = 0; i < LCUT; i++ )\n      for( int l = 0; l < NA; l++ )\n      {\n')
        out.write('        const cxtype_sv* a = A + ( i * NA + l ) * %d;\n' % nin)
        out.write('        cxtype_sv* w = W + i * NW * %d;\n' % nout)
        for m in range(self.ncoef):
            lines = []
            for j in range(nout):
                terms = ['a[%d] * %s' % (k, self._b(k, m, j)) for k in range(nin)
                         if (k, m, j) in self.nonzero]
                if terms:
                    lines.append('          w%d[%d] += %s;\n' % (m, j, ' + '.join(terms)))
            if lines:
                out.write('        {\n          cxtype_sv* w%d = w + pos.pos[l][%d] * %d;\n' % (m, m, nout))
                out.write(''.join(lines))
                out.write('        }\n')
        out.write('      }\n  }\n\n')
        return out.getvalue()

    def write_terminal(self):
        """<NAME>_TERMINAL<RA>(A, B, T): T[pos(l,m)] = sum_i sum_k A[i][l][k] *
        B[k][m][i], the trace of the last update of a loop, which closes on the
        cut particle (LCUT = the size of the outgoing line)"""
        nin, nout, rb = self.in_size, self.out_size, self.rank
        out = StringIO()
        out.write('  // %s_TERMINAL<RA>: loop::terminal_wl<RA, %d, %d, %d> without the zeros of %s\n'
                  % (self.name, rb, nout, nin, self.name))
        out.write('  template<int RA>\n  __host__ __device__ MADMATRIX_LOOP_NOINLINE void\n')
        out.write('  %s_TERMINAL( const cxtype_sv* __restrict__ A, const cxtype_sv* __restrict__ B, '
                  'cxtype_sv* __restrict__ T )\n  {\n' % self.name)
        out.write('    constexpr int NA = loop::ncoef( RA ), NT = loop::ncoef( RA + %d );\n' % rb)
        out.write('    constexpr const loop::Product<RA, %d>& pos = loop::product<RA, %d>;\n' % (rb, rb))
        out.write('    for( int n = 0; n < NT; n++ ) T[n] = cxzero_sv();\n')
        out.write('    for( int l = 0; l < NA; l++ )\n    {\n')
        for i in range(nout):
            out.write('      const cxtype_sv* a%d = A + ( %d * NA + l ) * %d;\n' % (i, i, nin))
        for m in range(self.ncoef):
            terms = ['a%d[%d] * %s' % (i, k, self._b(k, m, i)) for i in range(nout) for k in range(nin)
                     if (k, m, i) in self.nonzero]
            if terms:
                out.write('      T[pos.pos[l][%d]] += %s;\n' % (m, ' + '.join(terms)))
        out.write('    }\n  }\n\n')
        return out.getvalue()


def write_loop_routines(abstract_routines, updaters=()):
    """The C++ loop-vertex routines and updaters of the given ALOHA loop
    routines (computed with explicit_combine, the MadMatrix default), the
    shape of each: {name: (rank, in_size, out_size, nonzero)}, and the
    instantiations (declarations) of the routines with those updaters"""
    saved = aloha.loop_mode
    texts, shapes, instantiations = [], {}, []
    try:
        aloha.loop_mode = True
        for routine in abstract_routines:
            writer = MadMatrixALOHALoopWriter(routine, None)
            texts.append(writer.write(mode='no_include'))
            shapes[writer.name] = (writer.rank, writer.in_size, writer.out_size,
                                   frozenset(writer.nonzero))
            instantiations += writer.instantiations(updaters)
    finally:
        aloha.loop_mode = saved
    return ''.join(texts), shapes, instantiations


LOOP_HELAMPS_HEADER = """// The C++ loop-vertex routines of model %(model)s and their updaters,
// generated by madmatrix/loop_aloha.py from the ALOHA expressions of MadLoop's
// loop routines (dev/notes/nlo_madmatrix_virtual_phase3d.md, pieces 1 and 2).

#ifndef LoopHelAmps_%(model)s_H
#define LoopHelAmps_%(model)s_H 1

#include "HelAmps_%(model)s.h"
#include "LoopFlavour.h"
#include "LoopPolynomial.h"

#include <type_traits>

namespace madmatrix
{
  static_assert( std::is_same_v<fptype_amp, fptype>, "the loop numerator is written for fptype_amp == fptype" );

  namespace loop
  {
    // The coupling access of the tree routines in the loop numerator: one
    // complex coupling per event or page (cxtype_sv), resolved by the caller,
    // as the loop routines take them
    struct CouplingAccess
    {
      // a flavour coupling holds one complex coupling per flavour (FLV_COUPLING_VIEW)
      static constexpr int flv_stride = sizeof( cxtype_sv ) / sizeof( fptype );
      static __host__ __device__ inline const cxtype_sv& kernelAccessConst( const fptype* buffer )
      {
        return *reinterpret_cast<const cxtype_sv*>( buffer );
      }
    };
  }

%(routines)s} // end namespace madmatrix

#endif // LoopHelAmps_%(model)s_H
"""


# The instantiations of the routines that the kernels call, in a header whose output defines them in units
# of their own (routine_units). A GPU build has no such units: it compiles them with each kernel.
LOOP_INSTANTIATIONS = """#if !defined( __CUDACC__ ) && !defined( __HIPCC__ )
#include "MemoryAccessWavefunctions.h"

namespace madmatrix
{
  // The instantiations that the kernels of this output call, compiled once for
  // all of them (LoopRoutines_<n>.cc)
%s} // end namespace madmatrix
#endif

"""
EXTERN_TEMPLATE = '  extern template %s;\n'

ROUTINE_UNIT = """// Generated by madmatrix/loop_aloha.py: some of the loop routines that the C++ virtuals of this
// output call, compiled once for all of them
#include "LoopHelAmps_%(model)s.h"

namespace madmatrix
{
%(instantiations)s}
"""

# The instantiations of one unit: enough for the units not to spend their time in the headers, few
# enough for a parallel build
INSTANTIATIONS_PER_UNIT = 10


def write_loop_helamps_header(abstract_routines, model_name, updaters=None):
    """The text of LoopHelAmps_<model>.h and the shapes of its routines. With
    updaters, those that the kernels of the output call ('<NAME>_UPDATE<RA,
    LCUT>', '<NAME>_TERMINAL<RA>'), their instantiations and those of the
    routines are extern templates, which the units of routine_units define."""
    routines, shapes, instantiations = write_loop_routines(abstract_routines, updaters or ())
    text = LOOP_HELAMPS_HEADER % {'model': model_name, 'routines': routines}
    if updaters is not None and instantiations:
        end = '#endif // LoopHelAmps_%s_H\n' % model_name
        text = text.replace(end, LOOP_INSTANTIATIONS % ''.join(
            EXTERN_TEMPLATE % name for name in instantiations) + end)
    return text, shapes


def routine_units(header, model_name):
    """The units that define the extern templates of header
    (write_loop_helamps_header with updaters), {file name: text}:
    LoopRoutines_<n>.cc, and LoopRoutines.cc, which is all of them in one
    unit, for the double-precision build, where they take less time than the
    headers. The double-double one takes longer."""
    prefix, suffix = EXTERN_TEMPLATE.split('%s')
    names = [line[len(prefix):-len(suffix)] for line in header.splitlines(True) if line.startswith(prefix)]
    count = -(-len(names) // INSTANTIATIONS_PER_UNIT)
    units = {'LoopRoutines_%d.cc' % (k + 1): ROUTINE_UNIT % {
        'model': model_name, 'instantiations': ''.join('  template %s;\n' % name for name in names[k::count])}
        for k in range(count)}
    units['LoopRoutines.cc'] = ('// Generated by madmatrix/loop_aloha.py: LoopRoutines_<n>.cc in one unit\n' +
                                ''.join('#include "%s"\n' % name for name in sorted(units)))
    return units
