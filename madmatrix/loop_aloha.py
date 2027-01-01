"""C++ loop-vertex routines for the MadMatrix port of MadLoop's numerator.

dev/notes/nlo_madmatrix_virtual_phase3d.md, pieces 1 and 2. A loop-vertex
routine (FFV1L1_2, VVV1L2P0_1, ...) gives the coefficients of the outgoing loop
line as a polynomial in the loop momentum q, for each component of the
incoming one: COEFF(j,m,k) of ALOHAWriterForFortranLoop, here COEFF[k][m][j]
(see LoopPolynomial.h). The routines are written from the same ALOHA
expressions as the Fortran ones, in terms of fptype and cxtype_sv, so the same
source builds for every backend and with FPTYPE=dd.

Each routine comes with two updaters of a loop wavefunction, which leave out
the coefficients that are zero whatever the inputs, and compute once the products
that several coefficients have in common (shared_sums):
  <NAME>_UPDATE<RA, LCUT>: MadLoop's UPDATE_WL_<RA>_<RB> with this vertex;
  <NAME>_TERMINAL<RA>: the last update of a loop and its trace in one step
  (MadLoop's DP_TERMINAL_WL followed by the trace of MERGE_WL).
loop::update_wl and loop::terminal_wl of LoopPolynomial.h are the dense
versions they are checked against.

They are most of the code of a kernel, and the same for every kernel of an
output: the header declares the instantiations that the kernels call extern
templates, for units of their own to define (routine_units).
"""

import collections
import logging
import random
import re
from io import StringIO

import aloha
from aloha import aloha_writers
from madgraph import MadMatrixRefusal
import madgraph.various.misc as misc
import madgraph.various.q_polynomial as q_polynomial
from madmatrix.model_handling import MadMatrixALOHAWriter

logger = logging.getLogger('madgraph.madmatrix.loop_aloha')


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
        # its text, and the values of the coefficients (coefficient_values)
        self.core, self.values = None, None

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
                ['void %s( %s )' % (updater, self.updater_arguments('C').replace('[[maybe_unused]] ', '')) for updater in sorted(updaters)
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
        core = self.core = self.define_expression()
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

    def coefficient(self, k, m, j):
        """The index of B[k][m][j]"""
        return (k * self.ncoef + m) * self.out_size + j

    def updater_arguments(self, result):
        """The arguments of an updater: the loop wavefunction, the coefficients of the vertex, the
        momentum and the mass of the line out, as the vertex has them, and the result"""
        mass = 'cxtype' if aloha.complex_mass else 'fptype'
        return ('const cxtype_sv* __restrict__ A, const cxtype_sv* __restrict__ B, '
                '[[maybe_unused]] const fptype_sv* P, [[maybe_unused]] const %s M, cxtype_sv* __restrict__ %s' % (mass, result))

    def write_update(self):
        """<NAME>_UPDATE<RA, LCUT>(A, B, P, M, W): W[i][pos(l,m)][j] = sum_k
        A[i][l][k] * B[k][m][j] over the nonzero B[k][m][j] only"""
        nin, nout, rb = self.in_size, self.out_size, self.rank
        out = StringIO()
        out.write('  // %s_UPDATE<RA, LCUT>: loop::update_wl<RA, %d, LCUT, %d, %d> without the zeros of %s\n'
                  % (self.name, rb, nin, nout, self.name))
        outputs = collections.OrderedDict()
        for m in range(self.ncoef):
            for j in range(nout):
                terms = [('a[%d]' % k, self.coefficient(k, m, j)) for k in range(nin) if (k, m, j) in self.nonzero]
                if terms:
                    outputs[m, j] = terms
        before, loop = self.vertex_sums(outputs, lambda m, j: 'w%d[%d]' % (m, j))
        out.write('  template<int RA, int LCUT>\n  __host__ __device__ MADMATRIX_LOOP_NOINLINE void\n')
        out.write('  %s_UPDATE( %s )\n  {\n' % (self.name, self.updater_arguments('W')))
        out.write('    constexpr int NA = loop::ncoef( RA ), NW = loop::ncoef( RA + %d );\n' % rb)
        out.write('    constexpr const loop::Product<RA, %d>& pos = loop::product<RA, %d>;\n' % (rb, rb))
        out.write(''.join('    %s\n' % line for line in before))
        out.write('    for( int n = 0; n < LCUT * NW * %d; n++ ) W[n] = cxzero_sv();\n' % nout)
        out.write('    for( int i = 0; i < LCUT; i++ )\n      for( int l = 0; l < NA; l++ )\n      {\n')
        out.write('        const cxtype_sv* a = A + ( i * NA + l ) * %d;\n' % nin)
        for m in misc.make_unique(m for m, _ in outputs):
            out.write('        cxtype_sv* w%d = W + ( i * NW + pos.pos[l][%d] ) * %d;\n' % (m, m, nout))
        out.write(''.join('        %s\n' % line for line in loop))
        out.write('      }\n  }\n\n')
        return out.getvalue()

    def write_terminal(self):
        """<NAME>_TERMINAL<RA>(A, B, P, M, T): T[pos(l,m)] = sum_i sum_k A[i][l][k] *
        B[k][m][i], the trace of the last update of a loop, which closes on the
        cut particle (LCUT = the size of the outgoing line)"""
        nin, nout, rb = self.in_size, self.out_size, self.rank
        out = StringIO()
        out.write('  // %s_TERMINAL<RA>: loop::terminal_wl<RA, %d, %d, %d> without the zeros of %s\n'
                  % (self.name, rb, nout, nin, self.name))
        outputs = collections.OrderedDict()
        for m in range(self.ncoef):
            terms = [('a%d[%d]' % (i, k), self.coefficient(k, m, i)) for i in range(nout) for k in range(nin)
                     if (k, m, i) in self.nonzero]
            if terms:
                outputs[m, 0] = terms
        before, loop = self.vertex_sums(outputs, lambda m, j: 'T[pos.pos[l][%d]]' % m)
        out.write('  template<int RA>\n  __host__ __device__ MADMATRIX_LOOP_NOINLINE void\n')
        out.write('  %s_TERMINAL( %s )\n  {\n' % (self.name, self.updater_arguments('T')))
        out.write('    constexpr int NA = loop::ncoef( RA ), NT = loop::ncoef( RA + %d );\n' % rb)
        out.write('    constexpr const loop::Product<RA, %d>& pos = loop::product<RA, %d>;\n' % (rb, rb))
        out.write(''.join('    %s\n' % line for line in before))
        out.write('    for( int n = 0; n < NT; n++ ) T[n] = cxzero_sv();\n')
        out.write('    for( int l = 0; l < NA; l++ )\n    {\n')
        for i in range(nout):
            out.write('      const cxtype_sv* a%d = A + ( %d * NA + l ) * %d;\n' % (i, i, nin))
        out.write(''.join('      %s\n' % line for line in loop))
        out.write('    }\n  }\n\n')
        return out.getvalue()

    #---------------------------------------------------------------------------
    # the sums of an updater: written out, or with their common products shared
    def vertex_sums(self, outputs, target):
        """(lines before the loops, lines of their body) that add to target(m, j) the sums
        outputs[m, j] = [(component of the loop wavefunction, index in B)] of an updater: as they are,
        or with what they have in common computed once (shared_sums) where that takes fewer operations"""
        plain = ['%s += %s;' % (target(*key), ' + '.join('%s * B[%d]' % term for term in terms))
                 for key, terms in outputs.items()]
        shared = self.shared_sums(outputs, target)
        if shared is None or shared[0] > 0.9 * sum(MULTIPLY_ADD * len(terms) for terms in outputs.values()):
            return [], plain
        return shared[1:]

    def coefficient_values(self):
        """The coefficients B at a few random values of what the vertex reads: [{index: value}]; None
        when its C++ expressions are not Python ones too (a function of a form factor, say)"""
        if self.values is not None:
            return self.values or None
        self.values = []
        for seed in range(3):
            values = VertexValues(seed, real=set() if aloha.complex_mass else {'M%d' % self.outgoing})
            try:
                for line in self.core.splitlines():
                    match = re.match(r'\s*(?:constexpr fptype (\w+)\( (.*) \)|const cxtype_sv (\w+) = (.*)|COEFF\[(\d+)\] = (.*));$', line)
                    constant, value, name, expression, index, coefficient = match.groups()
                    if index is not None:
                        if coefficient != 'cxzero_sv()':
                            values.coefficients[int(index)] = complex(eval(coefficient, {'__builtins__': {}}, values))
                    else:
                        values[constant or name] = eval(value or expression, {'__builtins__': {}}, values)
            except (AttributeError, NameError, SyntaxError, TypeError, ArithmeticError) as error:
                logger.debug('the updaters of %s as they are: %s', self.name, error)
                self.values = []
                return None
            self.values.append(values)
        return self.values

    def shared_sums(self, outputs, target):
        """(operations, lines before the loops, lines of their body) of vertex_sums with the products
        that the sums have in common computed once. Two things make them common:
          - coefficients of the vertex that are the same up to a factor 1, -1, i, -i (or twice it),
            found from their values: the gamma matrices, the metric;
          - for a fermion line out, rank 0 is rank 1 at the momentum of the line, plus the mass times
            more of the same: the numerator of its propagator is q-slash + P-slash + M.
        None when the coefficients have no values"""
        values = self.coefficient_values()
        if values is None:
            return None
        factors = CommonFactors([v.coefficients for v in values])
        propagator = self.propagator_rank0(values, factors, outputs)
        sums = SharedSums(factors)
        for key, terms in outputs.items():
            if key[0] > 0 or propagator is None:
                sums.add(key, [(a, index, 1) for a, index in terms])
        massive = None
        if propagator is not None:
            # the mass terms: with the others when they have the same products, else apart, and
            # skipped for a massless line
            mass = dict((key, terms) for key, terms in propagator.items() if terms)
            if all(sums.has(a, index) for terms in mass.values() for a, index, _ in terms):
                for key, terms in mass.items():
                    sums.add(('M',) + key, terms)
            else:
                massive = SharedSums(factors, prefix='m')
                for key, terms in mass.items():
                    massive.add(('M',) + key, terms)
        sums.share()
        before, rank0 = [], [key for key in outputs if key[0] == 0 and propagator is not None]
        momenta = MomentumFactors()
        # rank 0 from the terms of the sums of rank 1, or from these sums themselves
        from_terms = dict((key, self.momentum_terms(sums, key[1], momenta)) for key in rank0)
        from_sums = sum(cost for _, cost in from_terms.values()) > len(rank0) * 4 * REAL_MULTIPLY_ADD
        lines = sums.lines(keep=bool(rank0) and not from_sums)
        operations = sums.operations
        for key in outputs:
            if key in rank0:
                continue
            operations += ADD * len(sums.rows[key])
            if from_sums:
                lines.append('const cxtype_sv t%d%d = %s;' % (key + (sum_text(sums.row(key)),)))
                lines.append('%s += t%d%d;' % ((target(*key),) + key))
            else:
                lines += accumulate(target(*key), sums.row(key))
        for key in rank0:
            if from_sums:
                terms = [(1, 'P[%d] * t%d%d' % (mu, 1 + mu, key[1])) for mu in range(4) if (1 + mu, key[1]) in sums.rows]
                operations += REAL_MULTIPLY_ADD * len(terms)
            else:
                terms, cost = from_terms[key]
                operations += cost
            for factor, node in sums.row(('M',) + key) if ('M',) + key in sums.rows else ():
                terms.append((factor, 'M * %s' % node))
                operations += REAL_MULTIPLY_ADD
            lines += accumulate(target(*key), terms)
        if rank0 and not from_sums:
            before += momenta.lines
        if massive is not None:
            massive.share()
            before.append('const bool massive = %s;' % ('cxreal( M ) != 0 || cximag( M ) != 0' if aloha.complex_mass
                                                        else 'M != 0'))
            inner = massive.lines()
            for key in outputs:
                row = massive.rows.get(('M',) + key)
                if row:
                    # the mass multiplies the sum of the products
                    inner.append('const cxtype_sv mt = %s;' % sum_text(massive.row(('M',) + key)))
                    inner += accumulate(target(*key), [(1, 'M * mt')])
                    operations += ADD * len(row) + REAL_MULTIPLY_ADD
            operations += massive.operations
            lines += ['if( massive )', '{'] + ['  ' + line for line in inner] + ['}']
        return operations, before, lines

    def momentum_terms(self, sums, j, momenta):
        """([(factor, text)], operations) of sum_mu P[mu] (the sum of rank 1 (1 + mu, j)), by the terms
        that these sums share"""
        row, terms, operations = collections.OrderedDict(), [], 0
        for mu in range(4):
            for node, factor in sums.rows.get((1 + mu, j), {}).items():
                row.setdefault(node, [0] * 4)[mu] += factor
        for node, momentum in row.items():
            name, factor, cost = momenta.get(momentum)
            terms.append((factor, '%s * %s' % (name, node)))
            operations += cost
        return terms, operations

    def propagator_rank0(self, values, factors, outputs):
        """{(0, j): [(component of the loop wavefunction, index in B, factor)]}, the mass terms of the
        outputs of rank 0 over M, when rank 0 is rank 1 at the momentum of the line out plus M times
        multiples of coefficients of rank 1; None when it is not"""
        if self.rank != 1:
            return None
        nonzero = [index for index in values[0].coefficients]
        rank1 = [index for index in nonzero if index // self.out_size % self.ncoef]
        momentum, mass = 'P%d' % self.outgoing, 'M%d' % self.outgoing
        found = {}
        for k in range(self.in_size):
            for j in range(self.out_size):
                rest, scale = [], []
                for v in values:
                    terms = [v[momentum][mu] * v.coefficients.get(self.coefficient(k, 1 + mu, j), 0) for mu in range(4)]
                    terms.append(-v.coefficients.get(self.coefficient(k, 0, j), 0))
                    rest.append(-sum(terms))
                    scale.append(sum(abs(term) for term in terms))
                if all(abs(r) <= 1e-10 * s for r, s in zip(rest, scale)):
                    continue
                for index in rank1:
                    factor = factors.ratio([r / v[mass] for r, v in zip(rest, values)],
                                           [v.coefficients[index] for v in values])
                    if factor is not None:
                        found[k, j] = (index, factor)
                        break
                else:
                    return None
        if any((k, 0, j) not in self.nonzero for k, j in found):
            return None
        mass_terms = {}
        for key in outputs:
            if key[0] == 0:
                mass_terms[key] = []
                for a, index in outputs[key]:
                    k, j = index // self.out_size // self.ncoef, index % self.out_size
                    if (k, j) in found:
                        mass_terms[key].append((a,) + found[k, j])
        return mass_terms


# The cost of an operation on complex numbers, in real additions, multiplications or both in one
MULTIPLY_ADD, ADD, REAL_MULTIPLY_ADD = 4, 2, 2


class VertexValues(dict):
    """Random values of the names that the coefficients of a vertex read, for eval: complex numbers and
    arrays of them, real ones for the momenta and the names in real"""

    def __init__(self, seed, real):
        super().__init__(cI=1j)
        self.random = random.Random(seed)
        self.real = real
        self.coefficients = {}

    def __missing__(self, name):
        def number(is_real):
            return self.random.uniform(0.5, 2.) + (0 if is_real else 1j * self.random.uniform(0.5, 2.))
        if re.match(r'(w[A-Z]+|P)\d+$', name):
            self[name] = [number(name[0] == 'P') for _ in range(16)]
        elif re.match(r'(COUP|M|W|OM)\d*$', name):
            self[name] = number(name in self.real)
        else:
            raise NameError(name)
        return self[name]


class CommonFactors(object):
    """The coefficients of a vertex that are the same up to a factor, from their values at a few points"""
    FACTORS = [size * unit for size in (1, 2, 0.5) for unit in (1, -1, 1j, -1j)]

    def __init__(self, points):
        classes = []
        for index in sorted(points[0]):
            for members in classes:
                factor = self.ratio([p[index] for p in points], [p[members[0][0]] for p in points])
                if factor is not None:
                    members.append((index, factor))
                    break
            else:
                classes.append([(index, 1)])
        # {index: (the coefficient to read, factor)}, the smallest of a class so that the factors are
        # 1 or 2 in size
        self.of = {}
        for members in classes:
            first, size = min(members, key=lambda member: (abs(member[1]), member[0]))
            for index, factor in members:
                self.of[index] = (first, clean(factor / size))

    @classmethod
    def ratio(cls, a, b):
        """The factor of FACTORS with a = factor * b at every point, None for none"""
        for factor in cls.FACTORS:
            if all(abs(x - factor * y) <= 1e-10 * abs(factor * y) for x, y in zip(a, b)):
                return factor
        return None


def clean(factor):
    """A factor (1, -1, i, -i times a power of 2) without -0. and without rounding"""
    factor = complex(factor)
    return complex(factor.real + 0., factor.imag + 0.)


def signed(factor, text):
    """(sign, C++ text) of factor * text, for a factor of CommonFactors"""
    factor = clean(factor)
    size = factor.real or factor.imag
    if abs(size) != 1:
        text = 'fptype( %g ) * %s' % (abs(size), text) # exact: a power of 2
    return '-' if size < 0 else '+', 'loop::times_i( %s )' % text if factor.imag else text


def sum_text(terms):
    """The C++ sum of [(factor, text)], a positive term first"""
    parts = sorted((signed(factor, text) for factor, text in terms), key=lambda part: part[0] == '-')
    return ('-' if parts[0][0] == '-' else '') + parts[0][1] + ''.join(' %s %s' % part for part in parts[1:])


def accumulate(target, terms):
    """The statement target += terms, [(factor, text)]"""
    if not terms:
        return []
    if all(signed(*term)[0] == '-' for term in terms):
        return ['%s -= %s;' % (target, sum_text([(-factor, text) for factor, text in terms]))]
    return ['%s += %s;' % (target, sum_text(terms))]


class MomentumFactors(object):
    """The combinations of the components of P that multiply the shared sums of rank 0, each computed
    once before the loops"""

    def __init__(self):
        self.names, self.lines = {}, []

    def get(self, momentum):
        """(name, factor, operations) of the combination sum_mu momentum[mu] P[mu] = factor * name"""
        lead = clean([c for c in momentum if c][0])
        key = tuple(clean(c / lead) for c in momentum)
        is_real = all(c.imag == 0 for c in key)
        if key not in self.names:
            name = 'q%d' % len(self.names)
            parts = [[(part, 'P[%d]' % mu) for mu, part in enumerate(parts) if part]
                     for parts in ([c.real for c in key], [c.imag for c in key])]
            if is_real:
                self.lines.append('const fptype_sv %s = %s;' % (name, sum_text(parts[0])))
            else:
                self.lines.append('const cxtype_sv %s = cxmake( %s, %s );'
                                  % (name, sum_text(parts[0]), sum_text(parts[1])))
            self.names[key] = name
        return self.names[key], lead, REAL_MULTIPLY_ADD if is_real else MULTIPLY_ADD


class SharedSums(object):
    """Sums of products a * B[index], with the products and the partial sums that several of them have,
    up to a factor of CommonFactors, computed once.

    A product is (a sum of components of the loop wavefunction) * (a coefficient of the vertex). The
    partial sums are found greedily: the pair of terms that the most sums have becomes a term of its
    own, until no two sums have one in common."""

    def __init__(self, factors, prefix=''):
        self.factors, self.prefix = factors, prefix
        self.rows = collections.OrderedDict() # {sum: {node: factor}}
        self.products = collections.OrderedDict() # {(components and their factors, index): node}
        self.nodes = collections.OrderedDict() # {node: {node: factor}} of the partial sums
        self.texts = {} # {node: its text} of those without a definition
        self.operations = 0

    def split(self, terms):
        """{index of B: {a: factor}}"""
        split = collections.OrderedDict()
        for a, index, factor in terms:
            first, common = self.factors.of[index]
            components = split.setdefault(first, collections.OrderedDict())
            components[a] = components.get(a, 0) + factor * common
        return split

    def has(self, a, index):
        """Whether a product a * B[index] is in the sums"""
        first = self.factors.of[index][0]
        return any(first == other and any(a == name for name, _ in components)
                   for components, other in self.products)

    def add(self, key, terms):
        row = self.rows[key] = collections.OrderedDict()
        for index, components in self.split(terms).items():
            components = [(a, factor) for a, factor in components.items() if factor]
            if not components:
                continue
            first = components[0][1]
            lead = first / abs(first) * min(abs(factor) for _, factor in components)
            product = (tuple((a, clean(factor / lead)) for a, factor in components), index)
            node = self.products.setdefault(product, '%sp%d' % (self.prefix, len(self.products)))
            row[node] = clean(lead)

    def share(self):
        while True:
            counts = collections.OrderedDict()
            for row in self.rows.values():
                nodes = list(row)
                for i, first in enumerate(nodes):
                    for second in nodes[i + 1:]:
                        pair = (first, second) if first < second else (second, first)
                        pair += (clean(row[pair[1]] / row[pair[0]]),)
                        counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            (first, second, factor), count = max(counts.items(), key=lambda item: item[1])
            if count < 2:
                break
            node = '%ss%d' % (self.prefix, len(self.nodes))
            self.nodes[node] = collections.OrderedDict([(first, 1), (second, factor)])
            for key, row in self.rows.items():
                if first in row and second in row and clean(row[second] / row[first]) == factor:
                    lead = row[first]
                    self.rows[key] = collections.OrderedDict(
                        (node, lead) if name == first else (name, other) for name, other in row.items() if name != second)

    def lines(self, keep=False):
        """The definitions of the components' sums, the products and the partial sums, in order. A
        product that one sum reads is written there (texts: what to read for each node), a
        multiply-add, unless keep, for the callers that read the sums twice. Counts the operations of
        the definitions, and of the multiply-adds of the sums less than a product and a sum"""
        reads = collections.Counter(node for row in self.rows.values() for node in row)
        if keep:
            reads.update(reads.copy())
        reads.update(node for terms in self.nodes.values() for node in terms)
        lines, sums, inline = [], {}, set()
        for (components, index), node in self.products.items():
            text = components[0][0]
            if len(components) > 1:
                if components not in sums:
                    sums[components] = '%sa%d' % (self.prefix or 'x', len(sums))
                    lines.append('const cxtype_sv %s = %s;'
                                 % (sums[components], sum_text([(factor, a) for a, factor in components])))
                    self.operations += ADD * (len(components) - 1)
                text = sums[components]
            text = '%s * B[%d]' % (text, index)
            self.operations += MULTIPLY_ADD
            if reads[node] == 1:
                inline.add(node)
                self.texts[node] = text
            else:
                lines.append('const cxtype_sv %s = %s;' % (node, text))
        for node, terms in self.nodes.items():
            self.operations += ADD * (len(terms) - 1 - min(len(terms) - 1, len(inline.intersection(terms))))
            lines.append('const cxtype_sv %s = %s;'
                         % (node, sum_text([(factor, self.texts.get(name, name)) for name, factor in terms.items()])))
        for row in self.rows.values():
            self.operations -= ADD * len(inline.intersection(row))
        return lines

    def row(self, key):
        """[(factor, text)] of a sum"""
        return [(factor, self.texts.get(node, node)) for node, factor in self.rows[key].items()]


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
