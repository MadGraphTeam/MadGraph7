"""The C++ numerator kernel of a MadLoop virtual (Phase 3d, piece 3 of
dev/notes/nlo_madmatrix_virtual_phase3d.md).

From the LoopHelasMatrixElement of an optimized MadLoop output, this writes
the loop part of the numerator: the loop-wavefunction recursion and the
closing of each loop with the colour-weighted conjugate Born amplitudes,
accumulated into the coefficients of its loop group (MadLoop's LOOPCOEFS),
with the same vertices, monomial order and loop groups as MadLoop.

What changes with respect to the Fortran (coef_construction_<n>.f):
  - the evaluation order: depth first over the tree of loop wavefunctions
    (each loop wavefunction has one loop mother), so that only the path from
    the cut to the current vertex is alive;
  - the first update from the cut (the identity) is a copy: the vertex writes
    the new loop wavefunction itself;
  - a loop wavefunction read only by closings is not formed: its last update
    and the trace are one routine (<vertex>_TERMINAL), which writes the loop
    polynomial;
  - each vertex has its own updater, without its zero coefficients
    (madmatrix/loop_aloha.py).
These change the rounding only.

It also writes the tree part of one helicity, in MadLoop's order
(helas_calls_ampb_<n>.f and helas_calls_uvct_<n>.f): the external and Born
wavefunctions, the Born amplitudes, the R2 and UV counterterm amplitudes
(AMPL, one per order in epsilon), and the counterterm colour sum of
loop_matrix.f. The kernel takes one helicity per call, the same in every lane
(as MadLoop: the user's decision of 2026-12-22); a helicity sum calls it once
per helicity.

Flavour grouping (one virtual for several flavour rows) is ported as
MadLoop has it (helas_call_writers.FortranUFOHelasCallWriterOptimized):
  - a flavour coupling (FLV_xx) is a table over the flavour of the first
    fermion of its vertex: the partner flavour of the other fermion and the
    coupling; the tree vertices read it through MadMatrix's
    FLV_COUPLING_VIEW, the loop vertices through flv_value;
  - the flavour of a loop wavefunction is an expression of the flavours of
    the tree wavefunctions (and of the cut, LF0), written where a loop vertex
    reads it, instead of MadLoop's LOOP_FLAVOR array;
  - a loop prefix shared by loops whose cut is a merged fermion of different
    flavours (MadLoop's seeded rebuild of the chain) is evaluated once per
    seed from the first vertex that reads the cut's flavour, and once for all
    before it;
  - the row masks guard the same calls as MadLoop's, a loop wavefunction with
    its whole subtree (MadLoop guards its vertex; the update then reads stale
    coefficients that nothing uses, which the generator checks).
The flavour indices are 0-based, -1 for none (MadLoop: 1-based, 0). Each
lane of a page has its own flavour row (rows[lane]) and leg flavours
(flavors[lane * nexternal + leg]); every lane has the same helicity
(LoopFlavour.h): a row mask is evaluated once per call, a guarded call runs
when it keeps a lane, and its results are zeroed on the others. The kernel
does not check the rows and flavour indices, which index its tables: its
caller does (the note's plan change 15). Majorana conjugation is not ported.
"""

import collections
import fractions

import aloha.aloha_writers as aloha_writers
import madgraph.core.base_objects as base_objects
import madgraph.iolibs.helas_call_writers as helas_call_writers
import madgraph.various.misc as misc


class LoopNumeratorError(Exception):
    pass


def ncoef(rank):
    """The number of monomials of rank <= rank in four variables"""
    return sum((3 + r) * (2 + r) * (1 + r) // 6 for r in range(rank + 1))


def overall_split_order_basis(matrix_element, amps_orders, split_orders):
    """The split orders of the Born and loop amplitudes in MadLoop's order
    (loop_exporters.LoopProcessOptimizedExporterFortranSA.write_loopmatrix)"""
    basis = misc.make_unique([so[0] for so in amps_orders['born_amp_orders']] +
                             [so[0] for so in amps_orders['loop_amp_orders']])
    hierarchy = matrix_element.get('processes')[0].get('model').get('order_hierarchy')
    if set(hierarchy.keys()).union(set(split_orders)) == set(hierarchy.keys()):
        basis.sort(key=lambda so: sum(hierarchy[split_orders[i]] * power for i, power in enumerate(so)))
    return basis


def exact_constant(value):
    """A rational constant of the numerator (a Fraction) in C++, exact in every
    precision: fptype( x ) where it is a double x, else loop::constant( hi, lo )
    with hi the double nearest to it and lo the double nearest to the remainder
    (FPTYPE=dd takes both, double takes hi: no arithmetic at run time)"""
    hi = float(value)
    lo = float(value - fractions.Fraction(hi))
    if lo == 0:
        return 'fptype( %r )' % hi
    return 'loop::constant( %r, %r )' % (hi, lo)


def colour_term(factor, imaginary, born):
    """factor (a Fraction, times i where imaginary) times conj( AMP[born - 1] ),
    the constant written exactly (MadLoop's quadruple-precision colour sums take
    CF_N / CF_D exactly too)"""
    amp = 'cxconj( AMP[%d] )' % (born - 1)
    if imaginary:
        return 'cxmake( fptype( 0 ), %s ) * %s' % (exact_constant(factor), amp)
    if factor == 1:
        return amp
    return '%s * %s' % (amp, exact_constant(factor))


def loop_color_factors(matrix_element):
    """MadLoop's colour factors of each loop-type amplitude (counterterms and
    loops, by amplitude number) with each Born amplitude, as Fractions times
    1 or 1j (loop_exporters.LoopExporterFortran.get_color_matrix)"""
    import madgraph.loop.loop_exporters as loop_exporters
    import logging
    exporter = object.__new__(loop_exporters.LoopProcessOptimizedExporterFortranSA)
    logger = logging.getLogger('madgraph.loop_exporter')
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        numerators, denominators = exporter.get_color_matrix(matrix_element)
    finally:
        logger.setLevel(level)
    table = []
    for nums, dens in zip(numerators, denominators):
        table.append([(fractions.Fraction(n, abs(d)), d < 0) for n, d in zip(nums, dens)])
    return table


def loop_flavor_mother(wf):
    """The wavefunction a loop wavefunction takes its flavour from: its loop
    fermion mother, unless that is the cut, then its tree fermion mother, or
    the cut (helas_call_writers.FortranUFOHelasCallWriter._loop_flavor_mother)"""
    fermions = [m for m in wf.get('mothers') if m.get('spin') == 2]
    loop = [m for m in fermions if m.get('is_loop')]
    if loop and loop[0].get('mothers'):
        return loop[0]
    return next((m for m in fermions if not m.get('is_loop')), loop[0] if loop else None)


def loop_leg(tags):
    """The leg of a loop routine's loop wavefunction (its L tag), or None"""
    return next((int(tag[1:]) for tag in tags if tag.startswith('L') and tag[1:].isdigit()), None)


def mask_words(mask, nrows):
    """A row mask (bit r for row r, as MadLoop's direct guard) as the C++
    literals of its 64-bit words (LoopFlavour.h's rows_keep)"""
    return ['0x%xULL' % ((mask >> (64 * word)) & ((1 << 64) - 1)) for word in range((nrows + 63) // 64)]


def mask_contains(outer, inner):
    """Whether the rows of the mask inner are among those of outer (None: all)"""
    if outer is None:
        return True
    if inner is None:
        return False
    return inner & ~outer == 0


class LoopNode(object):
    """One loop wavefunction and what it needs to be computed"""

    def __init__(self, wf, model):
        info = wf.get_helas_call_dict(OptimizedOutput=True, specifyHel=False)
        self.number = wf.get('number')
        if self.number != wf.get('me_id'):
            raise LoopNeumeratorNumbering(self.number, wf.get('me_id'))
        self.mother = info['loop_mother_number']
        self.mother_rank = info['loop_mother_rank']
        self.vertex_rank = info['vertex_rank']
        self.rank = self.mother_rank + self.vertex_rank
        self.lcut = info['lcut_size']
        self.in_size = info['in_size']
        self.out_size = info['out_size']
        lorentz, tags, outgoing = wf.get_aloha_info(True)
        if any(tag.startswith('C') for tag in tags):
            raise LoopNumeratorError('loop wavefunction %d: Majorana conjugation (%s) is not ported yet'
                                     % (self.number, tags))
        # a loop routine with flavour couplings (M) is the routine without:
        # the caller resolves the coupling of the flavours
        self.routine = aloha_writers.combine_name(lorentz[0], list(lorentz[1:]), outgoing,
                                                  [t for t in tags if t != 'M'])
        self.wf = wf
        self.spin = wf.get('spin')
        self.outgoing = outgoing
        self.loop_leg = loop_leg(tags)
        self.tree_mothers = [m.get('me_id') for m in wf.get('mothers') if not m.get('is_loop')]
        self.couplings = split_couplings(info, 'loop wavefunction %d' % self.number)
        self.flavour_couplings = [c for c in wf.get('coupling') if isinstance(c, base_objects.FLV_Coupling)]
        self.mass, self.width = info['M'], info['W']
        self.children = []
        self.closings = []


def split_couplings(call_dict, what):
    """[(sign, name)] of the couplings of a HELAS call dictionary (a flavour
    coupling by its name, FLV_xx)"""
    couplings = []
    index = 0
    while 'coup%d' % index in call_dict:
        coupling = call_dict['coup%d' % index]
        if not isinstance(coupling, str):
            raise LoopNumeratorError('%s: coupling %s is not a name' % (what, coupling))
        couplings.append(('-', coupling[1:]) if coupling.startswith('-') else ('', coupling))
        index += 1
    return couplings


class TreeCall(object):
    """One Born or counterterm call of MadLoop's helas_calls_ampb/uvct"""

    def __init__(self, kind, obj):
        self.kind = kind  # 'external', 'wavefunction', 'born', 'counterterm'
        self.obj = obj
        self.number = obj.get('number')
        info = obj.get_helas_call_dict(OptimizedOutput=True, specifyHel=False)
        if kind == 'external':
            self.leg = obj.get('number_external')
            self.spin = obj.get('spin')
            if self.spin not in (1, 2, 3):
                raise LoopNumeratorError('external leg %d: spin %d is not ported yet' % (self.leg, self.spin))
            self.routine = helas_call_writers.HelasCallWriter.mother_dict[obj.get_spin_state_number()].lower()
            self.routine += 'x' * (6 - len(self.routine))
            # particle or antiparticle for fermions, incoming or outgoing for bosons
            self.nsf = (-1) ** (obj.get('state') == 'initial') if obj.is_boson() else - (-1) ** obj.get_with_flow('is_part')
            self.mass = obj.get('mass')
            self.width = 'ZERO'
            self.mothers, self.couplings, self.flavour_couplings = [], [], []
            return
        what = '%s %d' % (kind, self.number)
        lorentz, tags, outgoing = obj.get_aloha_info(True)
        if any(tag.startswith('C') for tag in tags):
            raise LoopNumeratorError('%s: Majorana conjugation (%s) is not ported yet' % (what, tags))
        self.routine = aloha_writers.combine_name(lorentz[0], list(lorentz[1:]), outgoing, list(tags))
        nmothers = len(obj.get('mothers'))
        self.mothers = [info['%d' % i] for i in range(nmothers)]
        self.couplings = split_couplings(info, what)
        # MadMatrix's tree routines with flavour couplings (M) take a
        # FLV_COUPLING_VIEW for each coupling
        self.flavour_couplings = [c for c in obj.get('coupling') if isinstance(c, base_objects.FLV_Coupling)]
        if self.flavour_couplings and ('M' not in tags or len(self.flavour_couplings) != len(self.couplings)):
            raise LoopNumeratorError('%s: flavour and plain couplings in one call (%s)' % (what, tags))
        self.mass, self.width = (info['M'], info['W']) if kind == 'wavefunction' else ('ZERO', 'ZERO')
        self.epsilon = obj.get_epsilon_order() if kind == 'counterterm' else 0
        # a UV counterterm's factor (LoopHelasUVCTAmplitude.get_UVCT_couplings):
        # each coupling as many times as it is listed, and the integers summed
        self.uv_factor = []
        if kind == 'counterterm' and 'UVCT_couplings' in obj and obj['UVCT_couplings']:
            counts = collections.Counter(c for c in obj['UVCT_couplings'] if not isinstance(c, int))
            integers = sum(c for c in obj['UVCT_couplings'] if isinstance(c, int))
            if counts or integers not in (0, 1):
                self.uv_factor = sorted(counts.items()) + ([(None, integers)] if integers else [])


class LoopNeumeratorNumbering(LoopNumeratorError):
    def __init__(self, number, me_id):
        LoopNumeratorError.__init__(self, 'loop wavefunction number %s differs from its me_id %s: '
                                    'the optimized output numbers them alike' % (number, me_id))


class LoopNumeratorWriter(object):
    """Writes the C++ loop-coefficient kernel of one LoopHelasMatrixElement"""

    def __init__(self, matrix_element, name, complex_mass=False):
        self.matrix_element = matrix_element
        self.name = name
        self.complex_mass = complex_mass
        process = matrix_element.get('processes')[0]
        if not process.get('has_born'):
            raise LoopNumeratorError('loop-induced processes are not ported')
        self.model = process.get('model')
        self.nodes = {}
        for diagram in matrix_element.get_loop_diagrams():
            for wf in diagram.get('loop_wavefunctions'):
                node = LoopNode(wf, self.model)
                if node.number in self.nodes:
                    raise LoopNumeratorError('loop wavefunction %d appears twice' % node.number)
                self.nodes[node.number] = node
        for node in self.nodes.values():
            if node.mother == 0:
                continue
            if node.mother not in self.nodes:
                raise LoopNumeratorError('loop wavefunction %d: unknown loop mother %d' % (node.number, node.mother))
            mother = self.nodes[node.mother]
            if mother.out_size != node.in_size or mother.lcut != node.lcut or mother.rank != node.mother_rank:
                raise LoopNumeratorError('loop wavefunction %d does not continue %d' % (node.number, node.mother))
            mother.children.append(node.number)
        self.roots = sorted(n.number for n in self.nodes.values() if n.mother == 0)
        for node in self.nodes.values():
            if node.mother == 0 and node.lcut != node.in_size:
                raise LoopNumeratorError('loop wavefunction %d: cut size %d, input size %d'
                                         % (node.number, node.lcut, node.in_size))
        # MadLoop guards a loop diagram's closings by the diagram's flavour
        # mask when the masks of the virtual are not trivial and this one
        # leaves rows out (loop_exporters.set_virtual_flavor_replace_dict_entries)
        allow_trimming = getattr(matrix_element, '_flavor_allow_trimming', False)
        matrix_element._flavor_allow_trimming = False
        try:
            masked_flavors = matrix_element.compute_flavor_masks()
            non_trivial = bool(masked_flavors) and not matrix_element.flavor_mask_is_trivial()
        finally:
            matrix_element._flavor_allow_trimming = allow_trimming
        self.n_mask = len(masked_flavors) if non_trivial else 0
        all_rows = (1 << self.n_mask) - 1
        def row_mask(obj):
            # MadLoop's guard: none without masks, nor for an object of every row
            if not self.n_mask or 'flavor_mask' not in obj or obj['flavor_mask'] == all_rows:
                return None
            return obj['flavor_mask']
        for node in self.nodes.values():
            node.mask = row_mask(node.wf)
        # the closings, in MadLoop's order of loop amplitudes
        self.closings = []
        lamps = []
        for diagram in matrix_element.get_loop_diagrams():
            mask = row_mask(diagram)
            for lamp in diagram.get_loop_amplitudes():
                lamps.append(lamp)
                final = lamp.get_final_loop_wavefunction().get('number')
                closing = dict(final=final, diagram=diagram.get('number'),
                               rank=lamp.get_analytic_info('wavefunction_rank'),
                               lcut=lamp.get_lcut_size(),
                               group=lamp.get('loop_group_id') + 1,
                               symfact=lamp.get('loopsymmetryfactor'),
                               multiplier=lamp.get('multiplier'),
                               color_id=lamp.get('amplitudes')[0].get('number'),
                               denominators=len(lamp.get('wavefunctions')) - 2,
                               mask=mask)
                node = self.nodes[final]
                if node.rank != closing['rank'] or node.out_size != node.lcut or closing['lcut'] != node.lcut:
                    raise LoopNumeratorError('loop amplitude closing %d: rank or sizes differ' % final)
                node.closings.append(len(self.closings))
                self.closings.append(closing)
        self.ngroups = len(matrix_element.get('loop_groups'))
        # the number of loop propagators of each group (its closings share them)
        self.group_denominators = [0] * self.ngroups
        for closing in self.closings:
            group = closing['group'] - 1
            if self.group_denominators[group] not in (0, closing['denominators']):
                raise LoopNumeratorError('loop group %d mixes loops of %d and %d propagators'
                                         % (closing['group'], self.group_denominators[group], closing['denominators']))
            self.group_denominators[group] = closing['denominators']
        self.max_rank = max(n.rank for n in self.nodes.values())
        self.loop_max_coefs = ncoef(matrix_element.get_max_loop_rank())
        # split orders, as MadLoop numbers them
        squared_orders, amps_orders = matrix_element.get_split_orders_mapping()
        self.sqso = [sqso[0] for sqso in squared_orders]
        split_orders = process.get('split_orders')
        basis = overall_split_order_basis(matrix_element, amps_orders, split_orders)
        self.amp_so_basis = basis
        self.born_so = {}
        for so, amps in amps_orders['born_amp_orders']:
            for number in amps:
                self.born_so[number] = basis.index(so) + 1
        self.loop_so = {}
        for so, amps in amps_orders['loop_amp_orders']:
            for number in amps:
                self.loop_so[number] = basis.index(so) + 1
        self.nborn = len(self.born_so)
        self.colors = loop_color_factors(matrix_element)
        # the tree part, in MadLoop's order (helas_call_writers.
        # HelasCallWriter.get_born_ct_helas_calls)
        self.tree_calls = []
        def add_wavefunctions(diagram):
            for wf in diagram.get('wavefunctions'):
                self.tree_calls.append(TreeCall('wavefunction' if wf.get('mothers') else 'external', wf))
        for diagram in matrix_element.get_born_diagrams():
            add_wavefunctions(diagram)
            self.tree_calls += [TreeCall('born', amp) for amp in diagram.get('amplitudes')]
        for diagram in matrix_element.get_loop_diagrams():
            add_wavefunctions(diagram)
            self.tree_calls += [TreeCall('counterterm', amp) for amp in diagram.get_ct_amplitudes()]
        for diagram in matrix_element.get_loop_UVCT_diagrams():
            add_wavefunctions(diagram)
            self.tree_calls += [TreeCall('counterterm', amp) for amp in diagram.get('amplitudes')]
        self.nctamps = matrix_element.get_number_of_CT_amplitudes()
        counterterms = sorted(c.number for c in self.tree_calls if c.kind == 'counterterm')
        if counterterms != list(range(1, self.nctamps + 1)):
            raise LoopNumeratorError('the counterterm amplitudes are not numbered 1 to %d' % self.nctamps)
        borns = sorted(c.number for c in self.tree_calls if c.kind == 'born')
        if borns != list(range(1, self.nborn + 1)):
            raise LoopNumeratorError('the Born amplitudes are not numbered 1 to %d' % self.nborn)
        self.nexternal = len([c for c in self.tree_calls if c.kind == 'external'])
        for call in self.tree_calls:
            call.mask = row_mask(call.obj)
        # the flavour couplings, by name, and the plain couplings they read
        self.flavour_couplings = {}
        for obj in list(self.nodes.values()) + self.tree_calls:
            for coupling in obj.flavour_couplings:
                known = self.flavour_couplings.setdefault(coupling.get('name'), coupling)
                if known.get_canonical_key() != coupling.get_canonical_key():
                    raise LoopNumeratorError('two flavour couplings named %s' % coupling.get('name'))
        self.flavour_names = sorted(self.flavour_couplings)
        merged = self.model.get('merged_particles')
        self.nmaxflavor = max([len(ids) for ids in merged.values()] + [1]) if merged else 1
        # MadLoop's forbidden_loop_flavors (loop_exporters.set_virtual_flavor_writer_state),
        # 0-based: the flavours of a merged particle that the process excludes
        forbidden = set(abs(pdg) for pdg in process.get('forbidden_particles'))
        self.forbidden_loop_flavors = {}
        for code, flavors in (merged or {}).items():
            excluded = tuple(index for index, pdg in enumerate(flavors) if abs(pdg) in forbidden)
            if excluded:
                self.forbidden_loop_flavors[abs(code)] = excluded
        # the inputs, by name
        couplings = set(name for n in self.nodes.values() for _, name in n.couplings)
        couplings |= set(name for c in self.tree_calls for _, name in c.couplings)
        couplings |= set(name for c in self.tree_calls if c.kind == 'counterterm' for name, _ in c.uv_factor
                         if name is not None)
        couplings -= set(self.flavour_names)
        couplings |= set(name for c in self.flavour_couplings.values() for name in c.get('flavors').values())
        self.coupling_names = sorted(couplings)
        # the cut flavour of each loop amplitude (MadLoop's seed, None when its
        # cut is not a merged fermion or a closed loop's)
        for closing, lamp in zip(self.closings, lamps):
            closing['seed'] = self.closing_seed(lamp)
        self.check_masks()
        # the distinct row masks: the kernels turn each into the lanes it keeps once per call
        self.masks = misc.make_unique([m for m in [c.mask for c in self.tree_calls] +
                                       [self.nodes[n].mask for n in sorted(self.nodes)] +
                                       [c['mask'] for c in self.closings] if m is not None])
        if self.complex_mass:
            # the complex mass of each massive loop line, as its real and
            # imaginary parts (Fortran expressions of MadLoop's CMASS_<mass>)
            parameters = set(part for n in self.nodes.values() if n.mass.upper() != 'ZERO'
                             for part in self.complex_mass_parts(n.mass))
            for call in self.tree_calls:
                if call.kind == 'wavefunction' and call.mass.upper() != 'ZERO':
                    raise LoopNumeratorError('complex-mass scheme: the massive tree propagator %s (%s) '
                                             'is not ported yet' % (call.routine, call.mass))
        else:
            parameters = set(p for n in self.nodes.values() for p in (n.mass, n.width))
        parameters |= set(p for c in self.tree_calls for p in (c.mass, c.width))
        self.parameter_names = sorted(p for p in parameters if p.upper() != 'ZERO')
        numbers = [c.number for c in self.tree_calls if c.kind in ('external', 'wavefunction')]
        if len(numbers) != len(set(numbers)):
            raise LoopNumeratorError('a Born wavefunction is written twice')
        self.nwavefuncs = max(numbers + [m for n in self.nodes.values() for m in n.tree_mothers] + [0])

    def sqso_index(self, so_a, so_b):
        """MadLoop's ML5SQSOINDEX, 1-based"""
        orders = tuple(a + b for a, b in zip(self.amp_so_basis[so_a - 1], self.amp_so_basis[so_b - 1]))
        if orders not in [tuple(o) for o in self.sqso]:
            raise LoopNumeratorError('squared orders %s are not among %s' % (orders, self.sqso))
        return [tuple(o) for o in self.sqso].index(orders) + 1

    #---------------------------------------------------------------------------
    # flavours
    def flv_index(self, name):
        return self.flavour_names.index(name)

    def flavour_tables(self):
        """partner1, partner2 and the coupling index of each flavour coupling
        and flavour of its first fermion, 0-based, -1 for none (the tables of
        MadMatrix's write_flv_couplings, FLV_Coupling.get_partner_indices)"""
        tables = []
        for name in self.flavour_names:
            p1, p2, cp = [-1] * self.nmaxflavor, [-1] * self.nmaxflavor, [-1] * self.nmaxflavor
            for key, coupling in self.flavour_couplings[name].get('flavors').items():
                k1, k2 = base_objects.FLV_Coupling.get_partner_indices(key)
                if not (0 < k1 <= self.nmaxflavor and 0 < k2 <= self.nmaxflavor):
                    raise LoopNumeratorError('%s: flavour index beyond %d' % (name, self.nmaxflavor))
                p1[k1 - 1] = k2 - 1
                p2[k2 - 1] = k1 - 1
                cp[k1 - 1] = self.coupling_names.index(coupling)
            tables.append((p1, p2, cp))
        return tables

    def fermion_flavour(self, wf):
        """The flavour of a fermion of a closing, traced from the tree side
        (FortranUFOHelasCallWriter._fermion_flavor_expression with the
        evaluated wavefunctions): None at the cut"""
        if wf.get('spin') != 2:
            return None
        if not wf.get('is_loop'):
            return 'loop::flv_of( W[%d] )' % (wf.get('number') - 1)
        if not wf.get('mothers'):
            return None
        mother = loop_flavor_mother(wf)
        if mother is None:
            return None
        source = self.fermion_flavour(mother)
        if source is None:
            return None
        lorentz, tags, outgoing = wf.get_aloha_info(True)
        source_leg = loop_leg(tags) if mother.get('is_loop') else 3 - outgoing
        flv = [c for c in wf.get('coupling') if isinstance(c, base_objects.FLV_Coupling)]
        if flv and source_leg != outgoing:
            if source_leg not in (1, 2) or outgoing not in (1, 2):
                raise LoopNumeratorError('loop wavefunction %d: cannot trace the fermion flavour' % wf.get('number'))
            return 'partner%d( %d, %s )' % (2 if source_leg == 2 else 1, self.flv_index(flv[0].get('name')), source)
        return source

    def closing_seed(self, lamp):
        """The flavour a loop amplitude gives its cut, when the cut is a merged
        fermion (FortranUFOHelasCallWriter._open_loop_flavor_seed)"""
        merged = self.model.get('merged_particles')
        if not merged:
            return None
        cut = lamp.get_starting_loop_wavefunction()
        if cut.get('spin') != 2 or abs(cut.get('pdg_code')) not in merged:
            return None
        return self.fermion_flavour(lamp.get_final_loop_wavefunction())

    def unmerged_cut_flavour(self, cut):
        """The flavour of a cut fermion that is not a merged particle: the
        first one in every flavour coupling (FLV_Coupling.get_partner_indices),
        so no loop amplitude has to give it (K19, FortranUFOHelasCallWriter.
        _loop_cut_flavor, whose index 1 is 0 here). None for a merged cut, and
        in a model without merged particles, where no coupling reads it"""
        merged = self.model.get('merged_particles')
        if not merged or cut.get('spin') != 2 or abs(cut.get('pdg_code')) in merged:
            return None
        return 'loop::flv_splat( 0 )'

    def node_flavours(self, node):
        """(k1, k2, output, reads the cut): the flavours of the first and the
        second fermion of a loop vertex, of the loop wavefunction it makes, as
        C++ expressions, -1 for none, and whether they read the cut's flavour
        LF0 (FortranUFOHelasCallWriterOptimized.get_wavefunction_call)"""
        memo = getattr(self, '_flavour_memo', None)
        if memo is None:
            memo = self._flavour_memo = {}
        if node.number in memo:
            return memo[node.number]
        source_wf = loop_flavor_mother(node.wf)
        source, leg, cut = None, None, False
        if source_wf is not None:
            if source_wf.get('is_loop'):
                if not source_wf.get('mothers'):
                    source = self.unmerged_cut_flavour(source_wf)
                    if source is None:
                        source, cut = 'LF0', True
                else:
                    unused, unused, source, cut = self.node_flavours(self.nodes[source_wf.get('number')])
                leg = node.loop_leg
            else:
                source = 'loop::flv_of( W[%d] )' % (source_wf.get('number') - 1)
                if node.outgoing in (1, 2):
                    leg = 3 - node.outgoing
                else:
                    leg = 1 if source_wf.get('state') == 'incoming' else 2
        k1 = k2 = source
        if node.flavour_couplings:
            if source is None or leg not in (1, 2):
                raise LoopNumeratorError('loop wavefunction %d: cannot resolve the flavour of %s'
                                         % (node.number, node.flavour_couplings[0].get('name')))
            main = self.flv_index(node.flavour_couplings[0].get('name'))
            if leg == 1:
                k2 = 'partner1( %d, %s )' % (main, source)
            else:
                k1 = 'partner2( %d, %s )' % (main, source)
            output = k1 if node.outgoing == 1 else (k2 if node.outgoing == 2 else '-1')
        elif node.spin == 2 and source is not None:
            output = source
        else:
            output = 'loop::flv_splat( -1 )'
        memo[node.number] = (k1, k2, output, cut)
        return memo[node.number]

    def loop_flavour_condition(self, node, k1, k2):
        """MadLoop's test that a loop fermion avoids the flavours the process
        forbids (FortranUFOHelasCallWriter._loop_flavor_condition)"""
        if not self.forbidden_loop_flavors:
            return ''
        slots = [(m, node.loop_leg) for m in node.wf.get('mothers') if m.get('is_loop') and m.get('spin') == 2]
        if node.spin == 2:
            slots.append((node.wf, node.outgoing))
        conditions = []
        for fermion, leg in slots:
            indices = self.forbidden_loop_flavors.get(abs(fermion.get('pdg_code')), ())
            if indices and leg in (1, 2):
                flavour = k1 if leg == 1 else k2
                if flavour is not None:
                    conditions.extend('( %s != %d )' % (flavour, index) for index in indices)
        # a mask of the lanes (flv_sv comparisons), an int on the scalar backend
        return ' & '.join(misc.make_unique(conditions))

    def node_reads_cut(self, node):
        """Whether the values of a loop vertex depend on the cut's flavour"""
        k1, k2, output, cut = self.node_flavours(node)
        return cut and bool(node.flavour_couplings or self.loop_flavour_condition(node, k1, k2))

    def subtree_closings(self, number):
        node = self.nodes[number]
        return list(node.closings) + [i for child in node.children for i in self.subtree_closings(child)]

    def check_masks(self):
        """A guarded call leaves stale values (MadLoop does not zero them): a
        call or closing must not read one that a row skips while it does not"""
        masks = dict((c.number, c.mask) for c in self.tree_calls if c.kind in ('external', 'wavefunction'))
        for call in self.tree_calls:
            for mother in call.mothers:
                if not mask_contains(masks.get(mother), call.mask):
                    raise LoopNumeratorError('%s %d reads wavefunction %d on rows it skips'
                                             % (call.kind, call.number, mother))
        # a loop amplitude runs on the rows of its mask: every vertex of its
        # chain, and the tree wavefunctions they read, must run on them (the
        # C++ skips a loop wavefunction with its subtree on the other rows)
        for closing in self.closings:
            number = closing['final']
            while number:
                node = self.nodes[number]
                if not mask_contains(node.mask, closing['mask']):
                    raise LoopNumeratorError('loop amplitude %d reads loop wavefunction %d on rows it skips'
                                             % (closing['color_id'], number))
                for mother in node.tree_mothers:
                    if not mask_contains(masks.get(mother), closing['mask']):
                        raise LoopNumeratorError('loop amplitude %d reads wavefunction %d on rows it skips'
                                                 % (closing['color_id'], mother))
                number = node.mother

    def mask_any(self, mask):
        """whether the mask keeps a lane of the page"""
        return 'row_any[%d]' % self.masks.index(mask)

    def mask_keep(self, mask):
        """the lanes of the page that the mask keeps"""
        return 'row_keep[%d]' % self.masks.index(mask)

    def guard(self, mask, lines, indent):
        """lines, run when a lane's row is in mask"""
        if mask is None:
            return [indent + line for line in lines]
        return ([indent + 'if( %s )' % self.mask_any(mask), indent + '{'] +
                [indent + '  ' + line for line in lines] + [indent + '}'])

    def mask_preamble(self, masks, indent):
        """the lanes that each row mask keeps, at the start of a kernel"""
        if not masks:
            return []
        lines = ['// the lanes that each row mask keeps (LoopFlavour.h)',
                 '[[maybe_unused]] bool_sv row_keep[nmasks];',
                 '[[maybe_unused]] bool row_any[nmasks];',
                 '{',
                 '  const loop::flv_sv R = loop::flv_load( rows );',
                 '  for( int m = 0; m < nmasks; m++ )',
                 '  {',
                 '    row_keep[m] = loop::rows_keep( R, row_masks[m] );',
                 '    row_any[m] = loop::any_lane( row_keep[m] );',
                 '  }',
                 '}']
        return [indent + line for line in lines]

    def used_routines(self):
        return sorted(set(n.routine for n in self.nodes.values()))

    def used_tree_routines(self):
        return sorted(set(c.routine for c in self.tree_calls if c.kind != 'external'))

    #---------------------------------------------------------------------------
    @staticmethod
    def complex_mass_parts(mass):
        return ('DBLE(CMASS_%s)' % mass, 'DIMAG(CMASS_%s)' % mass)

    def parameter(self, name):
        return '0.' if name.upper() == 'ZERO' else 'PARAM[%d]' % self.parameter_names.index(name)

    def coupling_arguments(self, couplings):
        args = []
        for sign, name in couplings:
            if name in self.flavour_couplings:
                args += ['FLV[%d]' % self.flv_index(name), '-1.' if sign else '1.']
            else:
                args += ['C( %d )' % self.coupling_names.index(name), '-1.' if sign else '1.']
        return args

    def tree_call_lines(self, call):
        if call.kind == 'external':
            args = ['momenta']
            if call.spin != 1:
                args += [self.parameter(call.mass), 'hel_sv[%d]' % (call.leg - 1)]
            args += ['%+d' % call.nsf, 'flavors[%d]' % (call.leg - 1), 'W[%d]' % (call.number - 1),
                     '%d' % (call.leg - 1)]
            return self.guard(call.mask, ['%s<M_ACCESS, W_ACCESS>( %s );' % (call.routine, ', '.join(args)),
                                          'loop::flv_external( W[%d], flavors, %d, nexternal );'
                                          % (call.number - 1, call.leg - 1)], '')
        args = ['W[%d]' % (m - 1) for m in call.mothers] + self.coupling_arguments(call.couplings)
        if call.kind == 'wavefunction':
            args += [self.parameter(call.mass), self.parameter(call.width), 'W[%d]' % (call.number - 1)]
            return self.guard(call.mask, ['%s<W_ACCESS, C_ACCESS>( %s );' % (call.routine, ', '.join(args))], '')
        if call.kind == 'born':
            target = 'AMP[%d]' % (call.number - 1)
        else:
            # AMPL[3 * (n - 1) + order in epsilon]: MadLoop's AMPL(order + 1, n)
            target = 'AMPL[%d]' % (3 * (call.number - 1) + call.epsilon)
        lines = ['%s<W_ACCESS, A_ACCESS, C_ACCESS>( %s );'
                 % (call.routine, ', '.join(args + ['A( %s )' % target]))]
        if call.uv_factor:
            terms = ['fptype( %d )' % n if name is None else
                     ('COUP[%d]' % self.coupling_names.index(name) if n == 1 else
                      'fptype( %d ) * COUP[%d]' % (n, self.coupling_names.index(name)))
                     for name, n in call.uv_factor]
            lines.append('%s = %s * ( %s );' % (target, target, ' + '.join(terms)))
        if call.mask is not None:
            # zero on the lanes whose row skips it, as MadLoop leaves it
            lines.append('%s = loop::flv_select( %s, %s );' % (target, self.mask_keep(call.mask), target))
        return self.guard(call.mask, lines, '')

    def counterterm_sum_lines(self, indent):
        """ANS[k][sqso] += 2 hel_mult Re( AMPL(k, I) sum_J CF(I, J) conj(AMP(J)) ),
        k the order in epsilon, sqso 0 the sum (loop_matrix.f)"""
        lines = []
        nsqso = len(self.sqso)
        for number in range(1, self.nctamps + 1):
            row = self.colors[number - 1]
            per_so = collections.defaultdict(list)
            for born in range(1, self.nborn + 1):
                factor, imaginary = row[born - 1]
                if factor != 0:
                    per_so[self.born_so[born]].append((born, factor, imaginary))
            for so, terms in sorted(per_so.items()):
                target = self.sqso_index(so, self.loop_so[number])
                expr = [colour_term(factor, imaginary, born) for born, factor, imaginary in terms]
                lines.append('{')
                lines.append('  const cxtype_sv cst = %s; // counterterm amplitude %d' % (' + '.join(expr), number))
                lines.append('  for( int k = 0; k < 3; k++ )')
                lines.append('  {')
                lines.append('    const fptype_sv v = two_mult * cxreal( AMPL[%d + k] * cst );' % (3 * (number - 1)))
                lines.append('    ANS[k * %d + %d] += v;' % (nsqso + 1, target))
                lines.append('    ANS[k * %d] += v;' % (nsqso + 1))
                lines.append('  }')
                lines.append('}')
        return [indent + line for line in lines]

    #---------------------------------------------------------------------------
    def closing_lines(self, index, T, NW, indent):
        """C += CONST * T for one loop amplitude"""
        closing = self.closings[index]
        row = self.colors[closing['color_id'] - 1]
        # CONST(SO of the Born amplitude) = sum_I CF(colour id, I) conj(AMP(I))
        per_so = collections.defaultdict(list)
        for born in range(1, self.nborn + 1):
            factor, imaginary = row[born - 1]
            if factor == 0:
                continue
            per_so[self.born_so[born]].append((born, factor, imaginary))
        lines = []
        for so, terms in sorted(per_so.items()):
            target = self.sqso_index(so, self.loop_so[closing['color_id']])
            # the loop's multiplier over its symmetry factor, folded into each colour factor
            weight = fractions.Fraction(closing['multiplier'], closing['symfact'])
            value = ' + '.join(colour_term(factor * weight, imaginary, born) for born, factor, imaginary in terms)
            if closing['mask'] is not None:
                # nothing on the lanes whose row skips the loop
                value = 'loop::flv_select( %s, %s )' % (self.mask_keep(closing['mask']), value)
            lines.append('{')
            lines.append('  const cxtype_sv cst = %s; // loop amplitude %d, group %d'
                         % (value, closing['color_id'], closing['group']))
            lines.append('  loop::add_coefs<%d>( LOOPCOEFS + %d, %s, cst );'
                         % (NW, ((closing['group'] - 1) * len(self.sqso) + target - 1) * self.loop_max_coefs, T))
            lines.append('}')
        return self.guard(closing['mask'], lines, indent)

    def vertex_call(self, node, momentum_in, B):
        args = [momentum_in]
        args += ['W[%d]' % (m - 1) for m in node.tree_mothers]
        k1, k2, output, cut = self.node_flavours(node)
        condition = self.loop_flavour_condition(node, k1, k2)
        for sign, name in node.couplings:
            if name in self.flavour_couplings:
                value = 'flv_value( COUP, %d, %s, %s )' % (self.flv_index(name), k1, k2)
            else:
                value = 'COUP[%d]' % self.coupling_names.index(name)
            if condition:
                value = 'loop::flv_select( %s, %s )' % (condition, value)
            args.append(('-' if sign else '') + value)
        if self.complex_mass:
            if node.mass.upper() == 'ZERO':
                args.append('cxmake( 0., 0. )')
            else:
                args.append('cxmake( %s )' % ', '.join('PARAM[%d]' % self.parameter_names.index(part)
                                                       for part in self.complex_mass_parts(node.mass)))
        else:
            args += ['%s' % ('0.' if p.upper() == 'ZERO' else 'PARAM[%d]' % self.parameter_names.index(p))
                     for p in (node.mass, node.width)]
        args += ['PL%d' % node.number, B]
        return '%s<W_ACCESS>( %s );' % (node.routine, ', '.join(args))

    def node_lines(self, number, indent, seed=None):
        """The block of one loop wavefunction and its subtree. seed: the cut
        flavour LF0 of this branch, for the loops whose cut has that flavour
        only; None before the first vertex that reads it"""
        node = self.nodes[number]
        if not node.children and not node.closings:
            raise LoopNumeratorError('loop wavefunction %d is read by nothing' % number)
        if seed is None and self.node_reads_cut(node):
            # MadLoop rebuilds such a chain for each loop amplitude with the
            # flavour its cut takes: here once per seed, for the loops with it
            seeds = misc.make_unique([self.closings[i]['seed'] for i in self.subtree_closings(number)])
            if None in seeds:
                raise LoopNumeratorError('loop wavefunction %d reads the flavour of a cut that no loop amplitude sets'
                                         % number)
            lines = []
            for value in seeds:
                lines += [indent + '{', indent + '  const loop::flv_sv LF0 = %s; // the flavour of the cut' % value]
                lines += self.node_lines(number, indent + '  ', value)
                lines.append(indent + '}')
            return lines
        closings = [i for i in node.closings if seed is None or self.closings[i]['seed'] == seed]
        children = [c for c in sorted(node.children)
                    if seed is None or seed in [self.closings[i]['seed'] for i in self.subtree_closings(c)]]
        if not closings and not children:
            return []
        nb = ncoef(node.vertex_rank)
        nw = ncoef(node.rank)
        lines = ['// loop wavefunction %d: %s, rank %d+%d' % (number, node.routine, node.mother_rank,
                                                                node.vertex_rank), '{']
        momentum_in = 'PL0' if node.mother == 0 else 'PL%d' % node.mother
        lines.append('  fptype_sv PL%d[4];' % number)
        terminal = node.mother != 0 and not children and closings
        if node.mother == 0:
            # the update from the cut is a copy: the vertex writes the wavefunction
            lines.append('  cxtype_sv WL%d[%d];' % (number, node.in_size * nb * node.out_size))
            lines.append('  ' + self.vertex_call(node, momentum_in, 'WL%d' % number))
        else:
            lines.append('  cxtype_sv B%d[%d];' % (number, node.in_size * nb * node.out_size))
            lines.append('  ' + self.vertex_call(node, momentum_in, 'B%d' % number))
            if not terminal:
                lines.append('  cxtype_sv WL%d[%d];' % (number, node.lcut * nw * node.out_size))
                lines.append('  %s_UPDATE<%d, %d>( WL%d, B%d, WL%d );' % (node.routine, node.mother_rank, node.lcut,
                                                                        node.mother, number, number))
        if closings:
            lines.append('  cxtype_sv T%d[%d];' % (number, nw))
            if terminal:
                lines.append('  %s_TERMINAL<%d>( WL%d, B%d, T%d );' % (node.routine, node.mother_rank, node.mother,
                                                                    number, number))
            else:
                lines.append('  loop::trace_wl<%d, %d>( WL%d, T%d );' % (node.rank, node.lcut, number, number))
            for index in closings:
                lines += self.closing_lines(index, 'T%d' % number, nw, '  ')
        for child in children:
            lines += self.node_lines(child, '  ', seed)
        lines.append('}')
        if node.mask is not None:
            # MadLoop guards the vertex; the rest of the block reads it only
            lines = ['if( %s )' % self.mask_any(node.mask)] + lines
        return [indent + line for line in lines]

    def write(self):
        """The C++ header text"""
        out = []
        out.append('// Loop numerator of %s, generated by madmatrix/loop_numerator.py' %
                   self.matrix_element.get('processes')[0].nice_string().replace('Process: ', ''))
        out.append('// (dev/notes/nlo_madmatrix_virtual_phase3d.md)')
        out.append('struct %s' % self.name)
        out.append('{')
        out.append('  static constexpr int nloopgroups = %d, nsqso = %d, loopmaxcoefs = %d, maxrank = %d;'
                   % (self.ngroups, len(self.sqso), self.loop_max_coefs, self.max_rank))
        out.append('  static constexpr int nbornamps = %d, nctamps = %d, nwavefuncs = %d, nloopwavefuncs = %d;'
                   % (self.nborn, self.nctamps, self.nwavefuncs, len(self.nodes)))
        out.append('  static constexpr int nexternal = %d;' % self.nexternal)
        out.append('  static constexpr int ncouplings = %d, nparameters = %d;'
                   % (len(self.coupling_names), len(self.parameter_names)))
        out.append('  static constexpr const char* coupling_names[%d] = { %s };'
                   % (max(1, len(self.coupling_names)), ', '.join('"%s"' % n for n in self.coupling_names) or 'nullptr'))
        out.append('  // the number of loop propagators of each group')
        out.append('  static constexpr int group_denominators[%d] = { %s };'
                   % (self.ngroups, ', '.join('%d' % n for n in self.group_denominators)))
        out.append('  static constexpr const char* parameter_names[%d] = { %s };'
                   % (max(1, len(self.parameter_names)),
                      ', '.join('"%s"' % n for n in self.parameter_names) or 'nullptr'))
        out.append('  // the flavour rows the masks below test (0: no masks)')
        out.append('  static constexpr int nrows = %d;' % self.n_mask)
        if self.masks:
            words = (self.n_mask + 63) // 64
            out.append('  // the row masks of the guarded calls and loops: bit r %% 64 of word r / 64 for row r')
            out.append('  static constexpr int nmasks = %d, nmaskwords = %d;' % (len(self.masks), words))
            out.append('  static constexpr unsigned long long row_masks[%d][%d] = { %s };'
                       % (len(self.masks), words,
                          ', '.join('{ %s }' % ', '.join(mask_words(m, self.n_mask)) for m in self.masks)))
        tables = self.flavour_tables()
        if tables:
            def table(index):
                return '{ %s }' % ', '.join('{ %s }' % ', '.join('%d' % v for v in t[index]) for t in tables)
            out.append('')
            out.append('  // The flavour couplings %s: for the flavour k of the first fermion of the vertex,'
                       % ', '.join(self.flavour_names))
            out.append('  // the flavour of the second (flv_partner1), conversely (flv_partner2), and the coupling')
            out.append('  // (an index of coupling_names); -1 for none')
            out.append('  static constexpr int nflvcouplings = %d, nmaxflavor = %d;' % (len(tables), self.nmaxflavor))
            out.append('  static constexpr int flv_partner1[%d][%d] = %s;' % (len(tables), self.nmaxflavor, table(0)))
            out.append('  static constexpr int flv_partner2[%d][%d] = %s;' % (len(tables), self.nmaxflavor, table(1)))
            out.append('  static constexpr int flv_coupling[%d][%d] = %s;' % (len(tables), self.nmaxflavor, table(2)))
            out.append('  // lane by lane (LoopFlavour.h)')
            out.append('  static inline loop::flv_sv partner1( const int i, const loop::flv_sv& k )')
            out.append('  {')
            out.append('    return loop::flv_lookup( flv_partner1[i], k );')
            out.append('  }')
            out.append('  static inline loop::flv_sv partner2( const int i, const loop::flv_sv& k )')
            out.append('  {')
            out.append('    return loop::flv_lookup( flv_partner2[i], k );')
            out.append('  }')
            out.append('  // the coupling of the flavours k1, k2 of the first and second fermion: 0 unless partners')
            out.append('  static inline cxtype_sv flv_value( const cxtype_sv* COUP, const int i, const loop::flv_sv& k1,')
            out.append('                                     const loop::flv_sv& k2 )')
            out.append('  {')
            out.append('    return loop::flv_coupling( COUP, flv_partner1[i], flv_coupling[i], k1, k2 );')
            out.append('  }')
        out.append('')
        out.append('  // The Born wavefunctions W[n-1] (MadLoop\'s W(n)), the Born amplitudes AMP and the counterterm')
        out.append('  // amplitudes AMPL[3 * (n - 1) + order in epsilon] (MadLoop\'s AMPL(order + 1, n)) of one helicity,')
        out.append('  // the same in every lane, and the flavour row of each lane: hel[i] the helicity of leg i,')
        out.append('  // flavors[l * nexternal + i] the 0-based flavour index of leg i in lane l, rows[l] the 0-based')
        out.append('  // flavour row of lane l, which the masks test (neither is checked: the caller keeps them in')
        out.append('  // range). W holds nwavefuncs objects with their storage (a')
        out.append('  // wavefunction that no lane\'s row needs keeps its value); AMP and AMPL, with nbornamps and')
        out.append('  // 3 * nctamps amplitudes, are zeroed here.')
        out.append('  template<class M_ACCESS, class W_ACCESS, class A_ACCESS>')
        out.append('  static void tree_amplitudes( const fptype_momenta* momenta, const int* hel, const int* flavors,')
        out.append('                               [[maybe_unused]] const int* rows, [[maybe_unused]] const cxtype_sv* COUP,')
        out.append('                               [[maybe_unused]] const fptype* PARAM, ALOHAOBJ* W, cxtype_sv* AMP,')
        out.append('                               cxtype_sv* AMPL )')
        out.append('  {')
        out += self.mask_preamble([c.mask for c in self.tree_calls if c.mask is not None], '    ')
        out.append('    using C_ACCESS = loop::CouplingAccess;')
        out.append('    [[maybe_unused]] const auto C = [COUP]( int i ) { return reinterpret_cast<const fptype*>( COUP + i ); };')
        out.append('    const auto A = []( cxtype_sv& a ) { return reinterpret_cast<fptype_amp*>( &a ); };')
        if any(c.flavour_couplings for c in self.tree_calls):
            out.append('    // the flavour couplings as MadMatrix\'s vertices read them')
            out.append('    cxtype_sv flv_values[nflvcouplings][nmaxflavor];')
            out.append('    for( int i = 0; i < nflvcouplings; i++ )')
            out.append('      for( int k = 0; k < nmaxflavor; k++ )')
            out.append('        flv_values[i][k] = flv_coupling[i][k] < 0 ? cxzero_sv() : COUP[flv_coupling[i][k]];')
            out.append('    const FLV_COUPLING_VIEW FLV[nflvcouplings] = {')
            out += ['      FLV_COUPLING_VIEW( flv_partner1[%d], flv_partner2[%d], reinterpret_cast<const fptype*>( flv_values[%d] ) ),'
                    % (i, i, i) for i in range(len(tables))]
            out.append('    };')
        out.append('    fptype_amp_sv hel_sv[%d];' % self.nexternal)
        out.append('    for( int i = 0; i < %d; i++ ) hel_sv[i] = fptype_amp_sv{} + fptype_amp( hel[i] );' % self.nexternal)
        out.append('    for( int i = 0; i < %d; i++ ) AMP[i] = cxzero_sv();' % self.nborn)
        out.append('    for( int i = 0; i < %d; i++ ) AMPL[i] = cxzero_sv();' % (3 * self.nctamps))
        for call in self.tree_calls:
            out += ['    ' + line for line in self.tree_call_lines(call)]
        out.append('  }')
        out.append('')
        out.append('  // ANS[k * (nsqso + 1) + s] += the counterterms of one helicity: k the order in epsilon,')
        out.append('  // s the squared split order (0: their sum), weighted by hel_mult (loop_matrix.f)')
        out.append('  static void counterterm_sum( const cxtype_sv* AMP, const cxtype_sv* AMPL, const fptype hel_mult, fptype_sv* ANS )')
        out.append('  {')
        out.append('    const fptype two_mult = 2 * hel_mult;')
        out += self.counterterm_sum_lines('    ')
        out.append('  }')
        out.append('')
        out.append('  // LOOPCOEFS[group][squared order][coefficient] += the coefficients of one helicity and row')
        out.append('  // W: the Born wavefunctions (W[n-1] is MadLoop\'s W(n), with their flavours), AMP: the Born')
        out.append('  // amplitudes, rows[l]: the 0-based flavour row of lane l, COUP: the couplings of coupling_names,')
        out.append('  // PARAM: the masses and widths of parameter_names')
        out.append('  template<class W_ACCESS>')
        out.append('  static void loop_coefficients( const ALOHAOBJ* W, const cxtype_sv* AMP, [[maybe_unused]] const int* rows,')
        out.append('                                 const cxtype_sv* COUP, [[maybe_unused]] const fptype* PARAM,')
        out.append('                                 cxtype_sv* LOOPCOEFS )')
        out.append('  {')
        out += self.mask_preamble([n.mask for n in self.nodes.values() if n.mask is not None] +
                                  [c['mask'] for c in self.closings if c['mask'] is not None], '    ')
        out.append('    const fptype_sv PL0[4] = { fptype_sv{}, fptype_sv{}, fptype_sv{}, fptype_sv{} };')
        for root in self.roots:
            out += self.node_lines(root, '    ')
        out.append('  }')
        out.append('};')
        return '\n'.join(out) + '\n'


def write_loop_numerator(matrix_element, name, complex_mass=False):
    """The C++ loop-coefficient kernel and the loop routines it calls:
    (kernel text, list of routine names). complex_mass: the complex-mass
    scheme, where a loop vertex takes the complex mass of its outgoing line,
    as MadLoop passes DCMPLX(CMASS_<mass>)"""
    writer = LoopNumeratorWriter(matrix_element, name, complex_mass)
    return writer.write(), writer
