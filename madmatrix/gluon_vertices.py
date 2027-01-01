# Copyright (C) 2020-2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).

"""The gluon vertices of the C++ matrix elements.

Two things are decided here for a process, both of them for the hand-written
routines of backend/common/GluonKernels.h:

 - whether the gluon vertices of its model are exactly those of QCD
   (qcd_gluon_vertices), which these routines assume;
 - with --gluon_tensor, which diagrams they make unnecessary (GluonTensor).
   There a gluon current made by a three-gluon vertex also carries the
   antisymmetric product X of the two currents it is made of, and the next
   three-gluon vertex adds X with the four-gluon coupling. That is the
   four-gluon vertex, with the color factor of the cubic diagram: the diagrams
   that have one are not computed any more.

See dev/plans/gluon-antisymmetric-cpp-plan.md.
"""

import collections
import re

import madgraph.core.color_algebra as color_algebra
import madgraph.core.helas_objects as helas_objects

GluonVertices = collections.namedtuple(
    'GluonVertices',
    ['gluon',      # pdg code
     'cubic',      # id of the three-gluon interaction
     'quartic',    # id of the four-gluon one, None when the model has none
     'lorentz',    # name of the Lorentz structure of the cubic one
     'coup3', 'coup4'])

# -- reading a Lorentz structure ----------------------------------------------

_FACTOR = r'(?:P|Metric)\(\d+,\d+\)'
_TERM = re.compile(r'([+-]?)(%s(?:\*%s)*)' % (_FACTOR, _FACTOR))


def lorentz_terms(structure):
    """{sorted factors: +1 or -1} of a Lorentz structure that is a sum of
    products of P(mu, leg) and Metric(mu, nu), None for anything else (a
    coefficient, a parenthesis, another object): the routines are only used
    for structures that are recognised term by term."""
    text = re.sub(r'\s', '', structure)
    terms, position = {}, 0
    while position < len(text):
        match = _TERM.match(text, position)
        if not match or (position > 0 and not match.group(1)):
            return None
        factors = []
        for name, one, two in re.findall(r'(P|Metric)\((\d+),(\d+)\)',
                                         match.group(2)):
            indices = (int(one), int(two))
            factors.append((name,) + (indices if name == 'P'
                                      else tuple(sorted(indices))))
        key = tuple(sorted(factors))
        if key in terms:
            return None
        terms[key] = -1 if match.group(1) == '-' else 1
        position = match.end()
    return terms or None


# f(1,2,3) times this one
_CUBIC = lorentz_terms(
    'P(3,1)*Metric(1,2) - P(3,2)*Metric(1,2) - P(2,1)*Metric(1,3)'
    ' + P(2,3)*Metric(1,3) + P(1,2)*Metric(2,3) - P(1,3)*Metric(2,3)')


def _structure_constant(color, summed):
    """The two other indices of a structure constant, in the order that puts
    its index `summed` first with the sign unchanged; None for another object."""
    if not isinstance(color, color_algebra.f) or summed not in color:
        return None
    indices = list(color)
    start = indices.index(summed)
    return indices[(start + 1) % 3], indices[(start + 2) % 3]


def _quartic_terms(color_string):
    """The Lorentz terms that go with f(a,b,e) f(c,d,e) in the QCD four-gluon
    vertex, g_ad g_bc - g_ac g_bd; None when the color is another one."""
    if len(color_string) != 2 or color_string.coeff != 1 or \
            color_string.is_imaginary or color_string.Nc_power != 0:
        return None
    if not all(isinstance(color, color_algebra.f) for color in color_string):
        return None
    shared = [i for i in color_string[0] if i in color_string[1]]
    if len(shared) != 1 or shared[0] >= 0:
        return None
    pairs = [_structure_constant(color, shared[0]) for color in color_string]
    # legs are counted from 0 in a color string and from 1 in a Lorentz one
    (a, b), (c, d) = [[i + 1 for i in pair] for pair in pairs]
    if sorted((a, b, c, d)) != [1, 2, 3, 4]:
        return None
    return lorentz_terms('Metric(%d,%d)*Metric(%d,%d) - Metric(%d,%d)*Metric(%d,%d)'
                         % (a, d, b, c, a, c, b, d))


def _is_plain_coupling(coupling):
    return isinstance(coupling, str) and re.match(r'^[A-Za-z]\w*$', coupling)


def qcd_gluon_vertices(model):
    """The GluonVertices of `model`, None when its three-gluon vertex is not
    the QCD one; quartic is None when only the four-gluon vertex is not."""
    structures = dict((lorentz.name, lorentz.structure)
                      for lorentz in model.get('lorentz') or [])
    # every interaction of nothing but three or four times one vector octet
    cubic, quartic = {}, {}
    for interaction in model.get('interactions'):
        if interaction.get('type') not in ('', 'base'):
            continue            # the R2 and UV counterterms of a loop model
        particles = interaction.get('particles')
        if len(particles) not in (3, 4):
            continue
        pdgs = set(particle.get_pdg_code() for particle in particles)
        gluon = particles[0]
        if len(pdgs) != 1 or not gluon.get('self_antipart') or \
                gluon.get('spin') != 3 or gluon.get('color') != 8:
            continue
        (cubic if len(particles) == 3 else quartic).setdefault(
            pdgs.pop(), []).append(interaction)

    found = []
    for pdg, interactions in cubic.items():
        gluon = model.get_particle(pdg)
        if gluon.get('mass') != 'ZERO' or gluon.get('width') != 'ZERO':
            continue
        # another interaction of three or four gluons, of any structure, is
        # another model than QCD
        if len(interactions) != 1 or len(quartic.get(pdg, [])) > 1:
            continue
        three = interactions[0]
        color = three.get('color')
        if len(color) != 1 or len(color[0]) != 1 or color[0].coeff != 1 or \
                color[0].is_imaginary or color[0].Nc_power != 0 or \
                _structure_constant(color[0][0], 0) != (1, 2):
            continue
        if list(three.get('couplings')) != [(0, 0)] or \
                len(three.get('lorentz')) != 1 or \
                lorentz_terms(structures.get(three.get('lorentz')[0], '')) != _CUBIC:
            continue
        coup3 = three.get('couplings')[(0, 0)]
        if not _is_plain_coupling(coup3):
            continue
        four_id = coup4 = None
        if pdg in quartic:
            four = quartic[pdg][0]
            coup4 = _quartic_coupling(four, structures)
            if coup4 and model.is_running_coupling(coup4) == \
                    model.is_running_coupling(coup3) and \
                    four.get('orders') == dict(
                        (name, 2 * order) for name, order in
                        three.get('orders').items()):
                four_id = four.get('id')
            else:
                coup4 = None
        found.append(GluonVertices(pdg, three.get('id'), four_id,
                                   three.get('lorentz')[0], coup3, coup4))
    return found[0] if len(found) == 1 else None


def _quartic_coupling(interaction, structures):
    """The one coupling of a four-gluon interaction that is exactly the QCD
    one: three color structures f f, each with its own Lorentz structure, None
    for anything else."""
    colors = interaction.get('color')
    couplings = interaction.get('couplings')
    if len(colors) != 3 or len(couplings) != 3 or \
            sorted(icolor for icolor, _ in couplings) != [0, 1, 2] or \
            len(set(couplings.values())) != 1:
        return None
    pairings = set()
    for (icolor, ilorentz) in couplings:
        wanted = _quartic_terms(colors[icolor])
        name = interaction.get('lorentz')[ilorentz]
        if not wanted or lorentz_terms(structures.get(name, '')) != wanted:
            return None
        pairings.add(tuple(sorted(wanted)))
    coupling = list(couplings.values())[0]
    if len(pairings) != 3 or not _is_plain_coupling(coupling):
        return None
    return coupling


def gluon_count(process, vertices):
    """The number of external gluons of `process`, a pair of quarks counting
    as one: how many gluon lines its diagrams have to share. The decay products
    do not count."""
    model = process.get('model')
    count = 0.
    for leg in process.get('legs'):
        if leg.get('id') == vertices.gluon:
            count += 1
        elif abs(model.get_particle(leg.get('id')).get_color()) == 3:
            count += 0.5
    return count


# -- the diagrams the tensor makes unnecessary ----------------------------------

class GluonTensor(object):
    """The matrix element without the amplitudes that contain a four-gluon
    vertex, from remove() to restore().

    The matrix element is changed in place, as the C++ exporters do for the
    numbering, because everything that is written refers to its objects. The
    diagrams stay in the list, without amplitudes and without wavefunctions,
    so that the number of a diagram does not change.
    """

    def __init__(self, matrix_element, vertices):
        self.matrix_element = matrix_element
        self.vertices = vertices
        self.original = None

    # The recursions go through the mothers of a wavefunction, which many
    # amplitudes share: one evaluation per wavefunction.
    def _has_quartic(self, node, known):
        key = id(node)
        if key not in known:
            known[key] = node.get('interaction_id') == self.vertices.quartic or \
                any([self._has_quartic(mother, known)
                     for mother in node.get('mothers')])
        return known[key]

    def _nterms(self, node, known):
        """(terms, terms where the vertex of `node` is not merged): the ways
        to replace pairs of three-gluon vertices joined by a gluon by one
        four-gluon vertex in the tree under `node`, no vertex being used twice."""
        key = id(node)
        if key not in known:
            mothers = node.get('mothers')
            below = [self._nterms(mother, known) for mother in mothers]
            free = 1
            for total, _ in below:
                free *= total
            merged = 0
            if node.get('interaction_id') == self.vertices.cubic:
                for i, mother in enumerate(mothers):
                    if mother.get('interaction_id') != self.vertices.cubic:
                        continue
                    term = below[i][1]
                    for j, (total, _) in enumerate(below):
                        if j != i:
                            term *= total
                    merged += term
            known[key] = (free + merged, free)
        return known[key]

    def missing_terms(self):
        """Why the three-gluon vertices cannot replace the four-gluon ones of
        this matrix element, None when they can: every amplitude with a
        four-gluon vertex has to be one of the terms its cubic amplitudes now
        contain, and the other way round. They are not when the process
        definition removes the ones but not the others (g g > g > g g,
        g g > g g / g, a user filter)."""
        quartic, terms = {}, {}
        ncubic = ntot = 0
        for diagram in self.matrix_element.get('diagrams'):
            kept = set(self._has_quartic(amplitude, quartic)
                       for amplitude in diagram.get('amplitudes'))
            if len(kept) > 1:
                return 'a diagram mixes amplitudes with and without ' \
                       'a four-gluon vertex'
            for amplitude in diagram.get('amplitudes'):
                ntot += 1
                if True not in kept:
                    ncubic += self._nterms(amplitude, terms)[0]
        if ncubic != ntot:
            return 'its diagrams are not all those of QCD (%d amplitudes, ' \
                   '%d expected)' % (ntot, ncubic)
        return None

    def quartic_diagrams(self):
        """The indices of the diagrams with a four-gluon vertex."""
        known = {}
        return set(index for index, diagram in
                   enumerate(self.matrix_element.get('diagrams'))
                   if any([self._has_quartic(amplitude, known)
                           for amplitude in diagram.get('amplitudes')]))

    def remove(self):
        """Take the amplitudes out. The remaining ones are renumbered from 1."""
        assert self.original is None
        diagrams = self.matrix_element.get('diagrams')
        self.original = [(diagram, diagram.get('amplitudes'),
                          diagram.get('wavefunctions')) for diagram in diagrams]
        needed, removed, number = set(), self.quartic_diagrams(), 0

        def need(wavefunction):
            pending = [wavefunction]
            while pending:
                one = pending.pop()
                if one.get('number') not in needed:
                    needed.add(one.get('number'))
                    pending.extend(one.get('mothers'))
        for index, diagram in enumerate(diagrams):
            if index in removed:
                diagram.set('amplitudes', helas_objects.HelasAmplitudeList())
            for amplitude in diagram.get('amplitudes'):
                number += 1
                amplitude.set('number', number)
                for mother in amplitude.get('mothers'):
                    need(mother)
        for diagram in diagrams:
            diagram.set('wavefunctions', helas_objects.HelasWavefunctionList(
                [wf for wf in diagram.get('wavefunctions')
                 if wf.get('number') in needed]))
        self.matrix_element.removed_diagrams = frozenset(removed)

    def restore(self):
        """Put everything back; the numbers of the amplitudes are the
        exporter's to restore (restore_original_numbering)."""
        if self.original is None:
            return
        for diagram, amplitudes, wavefunctions in self.original:
            diagram.set('amplitudes', amplitudes)
            diagram.set('wavefunctions', wavefunctions)
        self.matrix_element.removed_diagrams = frozenset()
        self.original = None


# -- the calls ------------------------------------------------------------------

class GluonCalls(object):
    """How the call writer writes the three-gluon vertices of one matrix
    element (MadMatrixUFOHelasCallWriter.gluon).

    In the calls the recycler reads they keep the form of the ALOHA ones, with
    a tag at the end: //HRGLUON - for the hand-written routine, or
    //HRGLUON <coup4> when it also makes the four-gluon vertex
    (hel_recycle.CppDialect writes the final calls). The plain code only
    changes when the four-gluon diagrams are gone (tensor)."""

    TAG = '//HRGLUON'
    _CALL = re.compile(r'^\s*(\w+)<\s*([^>]*?)\s*>\(\s*(.*?)\s*\);\s*$')

    def __init__(self, vertices, tensor):
        self.vertices = vertices
        self.tensor = tensor
        self.coup4 = None       # its C++ name, set by the writer
        self.x_slots = {}

    def makes_current(self, wavefunction):
        return wavefunction.get('interaction_id') == self.vertices.cubic and \
            bool(wavefunction.get('mothers'))

    def assign_slots(self, matrix_element):
        """Give a slot of x_sv to every wavefunction slot that holds a current
        whose X is read, and return how many there are. The two slots have the
        same life: from the current to the last call that reads it."""
        self.x_slots, slots = {}, {}
        for node in matrix_element.get_all_wavefunctions() + \
                matrix_element.get_all_amplitudes():
            if node.get('interaction_id') != self.vertices.cubic:
                continue
            for mother in node.get('mothers'):
                if self.makes_current(mother):
                    self.x_slots[mother.get('number')] = slots.setdefault(
                        mother.get('me_id'), len(slots))
        return len(slots)

    def x_argument(self, wavefunction):
        """(whether it carries an X that is read, the C++ argument for it)"""
        slot = self.x_slots.get(wavefunction.get('number'))
        return ('false', 'nullptr') if slot is None else \
               ('true', 'x_sv[%d]' % slot)

    def parse(self, call, amplitude):
        """(access classes, arguments) of the ALOHA call of a three-gluon
        vertex, None when it is not the call of the plain vertex with a
        massless propagator (another gauge)."""
        match = self._CALL.match(call)
        if not match:
            return None
        name, access, args = match.groups()
        access = [item.strip() for item in access.split(',')]
        args = [item.strip() for item in args.split(',')]
        if amplitude:       # legs, coupling, its sign, amplitude
            good = name == self.vertices.lorentz + '_0' and \
                   len(access) == 3 and len(args) == 6
        else:               # legs, coupling, its sign, mass, width, current
            if len(args) == 6:  # the complex-mass scheme: no width
                args.insert(5, '0.')
            good = name == self.vertices.lorentz + 'P0_1' and \
                   len(access) == 2 and len(args) == 7 and \
                   args[4:6] == ['0.', '0.']
        if not good or args[-2 if amplitude else 3] not in ('1.0', '-1.0'):
            return None
        return access, args

    def swapped(self, sign, one, two):
        """The two legs in the order that makes the coefficient +1: the
        vertex is antisymmetric, and so is the X it gives to its current."""
        return (one, two) if sign == '1.0' else (two, one)

    def write(self, call, node, amplitude, hr_orig):
        """The call of `node`, a wavefunction or an amplitude, for the plain
        code or (hr_orig) for the recycler; `call` itself when these routines
        do not apply to it."""
        if node.get('interaction_id') != self.vertices.cubic:
            return call
        parsed = self.parse(call, amplitude)
        if parsed is None:
            if self.tensor:
                # the four-gluon diagrams are gone: an ALOHA call here would
                # be a wrong matrix element
                raise helas_objects.HelasMatrixElement.PhysicsObjectError(
                    'three-gluon vertex not known to --gluon_tensor (use '
                    '--gluon_tensor=False): %s' % call)
            return call
        if hr_orig:
            return '%s %s %s' % (call.rstrip('\n'), self.TAG,
                                 self.coup4 if self.tensor else '-')
        if not self.tensor:
            return call
        access, args = parsed
        mothers = node.get('mothers')
        legs = [(args[i],) + self.x_argument(self.mother_at(args[i], mothers))
                for i in range(3 if amplitude else 2)]
        indent = re.match(r'\s*', call).group(0)
        if amplitude:
            one, two = self.swapped(args[4], *legs[:2])
            three = legs[2]
            return '%sgluon_vertex1<%s, %s, %s, %s>( %s, %s, %s, %s, %s, %s, %s, %s, %s );' % (
                indent, ', '.join(access), one[1], two[1], three[1],
                one[0], one[2], two[0], two[2], three[0], three[2],
                args[3], self.coup4, args[5])
        one, two = self.swapped(args[3], *legs)
        out = self.x_argument(node)
        return '%sgluon_current1<%s, %s, %s, %s>( %s, %s, %s, %s, %s, %s, %s, %s );' % (
            indent, ', '.join(access), one[1], two[1], out[0],
            one[0], one[2], two[0], two[2], args[2], self.coup4, args[6], out[1])

    @staticmethod
    def mother_at(argument, mothers):
        """The mother an argument aloha_obj[<slot>] is: the call can take them
        in another order than the wavefunction lists them."""
        slot = int(re.match(r'^aloha_obj\[(\d+)\]$', argument).group(1))
        found = [mother for mother in mothers if mother.get('me_id') - 1 == slot]
        assert len(found) == 1, 'no single gluon in %s' % argument
        return found[0]
