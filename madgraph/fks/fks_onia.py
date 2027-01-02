################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""FKS subtraction for processes with bound states (quarkonia, leptonia) at NLO
QCD, arXiv:2402.19221.

A bound state is generated as its two constituent legs, which carry the same
leg['onium'] dictionary (madgraph_interface.extract_process) and are projected
inside the matrix-element templates. For FKS the pair is ONE physical particle
of momentum K and mass m1+m2:
  - it is never the FKS parton i and never a collinear partner j;
  - it is a soft-only partner of the final-state gluons iff it is a quarkonium
    in a colour octet (it radiates as a massive octet) or in a P wave (the
    flavour-changing soft current of arXiv:2402.19221, sect. 3.1);
  - colour-singlet S-wave quarkonia and all leptonia (colourless constituents)
    are colourless massive particles.
In the Python FKS objects the constituent legs are kept (diagram generation
needs them), adjacent, with the FIRST constituent standing for the bound
state; the exporter maps constituent numbers onto physical ones
(physical_number) for everything written to Fortran.

Supported (arXiv:2402.19221 and its extension to several P-wave pairs,
JHEP_2Pwave): any number of P-wave quarkonia, of S-wave quarkonia, of S- and
P-wave leptonia and of elementary particles, final-state onia only, QCD
corrections only. Every pair of P-wave quarkonia adds its dipole-dipole terms:
the interference of the dipole emissions of the two pairs in the real emission
(cross class), the dipole-dipole exchange in the one-loop amplitude (parallel
class), and the MS-bar counterterms of the eight-quark operators that absorb
their poles.
"""

import copy
import fractions
import logging

import madgraph.various.misc as misc

logger = logging.getLogger('madgraph.fks_onia')


class OniaNLOError(Exception):
    """A process with bound states outside the NLO (FKS) category."""
    pass


def onium_of(leg):
    """The onium dictionary of a leg ({} for an elementary particle)."""
    try:
        onium = leg.get('onium')
    except Exception:
        onium = dict.get(leg, 'onium', {})
    return onium or {}


def has_onia(legs):
    return any(onium_of(l) for l in legs)


def onium_pairs(legs):
    """[(first, second)] positions (0-based) of the constituents of each onium,
    in the order of the legs. Raises if the two constituents of an onium are
    not adjacent."""
    seen = {}
    pairs = []
    for pos, leg in enumerate(legs):
        onium = onium_of(leg)
        if not onium:
            continue
        key = (onium['index'], leg.get('state'))
        if key in seen:
            first = seen.pop(key)
            if pos != first + 1:
                raise OniaNLOError('the constituents of a bound state are not adjacent '
                                   '(positions %d and %d)' % (first + 1, pos + 1))
            pairs.append((first, pos))
        else:
            seen[key] = pos
    if seen:
        raise OniaNLOError('a bound state without its second constituent')
    return pairs


def is_second_constituent(legs, pos):
    """True for the second constituent of an onium (hidden for FKS)."""
    return any(pos == b for _, b in onium_pairs(legs))


def physical_number(legs, number):
    """The physical (1-based) number of the leg with constituent number `number`:
    the second constituent of every onium before it is removed. The first
    constituent of an onium gets the number of the bound state."""
    pairs = onium_pairs(legs)
    pos = number - 1
    for a, b in pairs:
        if pos == b:
            raise OniaNLOError('leg %d is the second constituent of a bound state' % number)
    return number - sum(1 for _, b in pairs if b < pos)


def physical_legs(legs):
    """The legs as FKS sees them: the second constituent of each onium dropped."""
    pairs = onium_pairs(legs)
    hidden = set(b for _, b in pairs)
    return [l for pos, l in enumerate(legs) if pos not in hidden]


def onium_physical_number(legs, number):
    """physical_number for the number of any leg, either constituent of an
    onium giving the number of the bound state."""
    pairs = onium_pairs(legs)
    for a, b in pairs:
        if number - 1 == b:
            number = a + 1
    return physical_number(legs, number)


def octet_label(legs, leg, model):
    """The constituent number that labels the octet index of the onium of leg
    in the projected colour strings (color_amp.OniumColorString): its
    constituent of colour 3 once crossed, the quark of a produced onium and
    the antiquark of a decaying one (loop_onia.octet_leg). The first
    constituent for a leptonium."""
    onium = onium_of(leg)
    pair = [l for l in legs if onium_of(l) and onium_of(l)['index'] == onium['index']
            and l.get('state') == leg.get('state')]
    for l in pair:
        colour = model.get('particle_dict')[l.get('id')].get_color()
        if (colour if l.get('state') else -colour) == 3:
            return l.get('number')
    return pair[0].get('number')


def constituent_colour(leg, model):
    return model.get('particle_dict')[leg.get('id')].get_color()


def is_quarkonium(leg, model):
    """Coloured constituents (a leptonium has colourless ones)."""
    return abs(constituent_colour(leg, model)) == 3


def is_pwave(onium):
    return onium.get('L', 0) >= 1


def physical_colour(leg, model):
    """The QCD representation of the bound state for the colour links:
    8 for a colour octet, 1 otherwise (colour-singlet quarkonia, leptonia)."""
    onium = onium_of(leg)
    if not onium:
        return model.get('particle_dict')[leg.get('id')].get_color()
    if is_quarkonium(leg, model) and onium.get('C') == 8:
        return 8
    return 1


def onium_is_soft_partner(leg, model):
    """A final-state gluon becomes soft against the bound state iff it is a
    quarkonium in a colour octet or in a P wave (arXiv:2402.19221, sect. 3)."""
    onium = onium_of(leg)
    if not onium or not is_quarkonium(leg, model):
        return False
    return onium.get('C') == 8 or is_pwave(onium)


def is_onium_emitter(legs, leg, model):
    """True for the first constituent of a final-state onium that is a soft
    partner of the gluons (onium_is_soft_partner)."""
    if not leg.get('state') or not onium_is_soft_partner(leg, model):
        return False
    return any(leg.get('number') == legs[a].get('number') for a, _ in onium_pairs(legs))


def onium_emission_split(leg, model):
    """The 'splitting' onium -> onium + g of a soft-only sister: the first
    constituent unchanged as FKS parton j, a final-state gluon as i."""
    import copy
    import madgraph.fks.fks_common as fks_common
    j = copy.deepcopy(leg)
    j['fks'] = 'j'
    i = fks_common.to_fks_leg({'state': True, 'id': 21, 'fks': 'i'}, model)
    return [j, i]


def partition_nosector(is_onium, fks_infos, owns=None):
    """For each physical leg of a real emission (is_onium: list of booleans),
    whether fks_Sij leaves it out of the partition (FKS_ONIA_NOSECTOR): an
    onium, unless onia are the FKS sisters j of sectors of this real
    (onium_emission_split). Then every onium is in the partition, also one
    whose equivalent sector was dropped for identical onia (the kept sector
    counts it through its FKS_FAC_J_D).

    owns: whether an onium is the sister of a sector of this real under any of
    its Borns (FKSMultiProcess.set_onia_partition). The S functions of all
    sectors of a real must share one denominator, and a real reached from
    several Borns has the sector (gluon, onium) only under the Born without
    that gluon: q g > onium q g has it under q g > onium q, not under
    g g > onium g (reached through the quark). Only when owns is None do the
    sectors of one Born (fks_infos, physical numbering) decide."""
    if owns is None:
        owns = any(is_onium[i['j'] - 1] for i in fks_infos)
    return [x and not owns for x in is_onium]


def real_partition_key(legs):
    """A real emission as a physical process, the same under each of its
    Borns: the physical PDGs (the Fock state for an onium) of the initial
    state in order and of the final state as a multiset, since the order of
    the final legs depends on the Born the real was reached from."""
    phys = physical_legs(legs)
    pdg = lambda l: onium_of(l)['id'] if onium_of(l) else l.get('id')
    return (tuple(pdg(l) for l in phys if not l.get('state')),
            tuple(sorted(pdg(l) for l in phys if l.get('state'))))


def onium_owns_sector(legs, fks_infos):
    """True if an onium (its first constituent) is the FKS sister j of one of
    the sectors fks_infos (constituent numbering, legs of the real)."""
    return any(onium_of(legs[info['j'] - 1]) for info in fks_infos)


def aux_states(onium):
    """The S-wave states of the soft current of a P-wave quarkonium, as
    (colour of the S wave, effective generator): P[1] -> S[8] (Q_eff(18));
    P[8] -> S[1] (Q_eff(81)) and S[8] (Q_eff(88)). Empty for S waves."""
    if not is_pwave(onium):
        return []
    if onium.get('C') == 1:
        return [(8, '18')]
    return [(1, '81'), (8, '88')]


def check_nlo_onia(legs, perturbation_couplings, loop_option, model):
    """Refuse the processes with bound states outside the supported NLO category.

    legs: the MultiLegs of extract_process (constituents carry 'onium');
    perturbation_couplings: list of perturbed orders ([] at LO)."""
    onia = {}
    for leg in legs:
        onium = onium_of(leg)
        if onium:
            onia.setdefault((onium['index'], leg.get('state')), (leg, onium))
    if not onia or not perturbation_couplings:
        return
    if loop_option not in ('all', 'real', 'LOonly'):
        raise OniaNLOError(
            "Bound states at NLO are supported with [QCD], [real=QCD] and [LOonly=QCD] only, "
            "not with the '%s' mode." % loop_option)
    if [o for o in perturbation_couplings if o != 'QCD']:
        raise OniaNLOError(
            "Bound states at NLO are supported for QCD corrections only (arXiv:2402.19221), "
            "not for [%s]." % ' '.join(perturbation_couplings))
    initial = [leg for leg in legs if not leg.get('state')]
    for (index, state), (leg, onium) in onia.items():
        if state:
            continue
        # the decay of a bound state: its two constituents are the whole
        # initial state (1 -> N), as in onia_decay's tree level and MadLoop's
        # decays (loop_onia)
        if len(initial) != 2 or not all(onium_of(l) for l in initial):
            raise OniaNLOError(
                "Quarkonium and leptonium initial states are not supported in collider "
                "mode (2 > N): a bound state is no beam. A bound state in the initial "
                "state (%s) is supported at NLO for its decay only, the bound state alone "
                "in the initial state (1 > N)." % onium['name'])
    for leg in legs:
        pol = leg.get('polarization') if hasattr(leg, 'get') else None
        if pol:
            raise OniaNLOError(
                "Polarised particles are not supported at NLO in processes with bound states.")
    for leg in legs:
        if onium_of(leg):
            ids = leg.get('ids') if 'ids' in leg else [leg.get('id')]
            part = model.get('particle_dict')[ids[0]]
            if part.get('mass').lower() == 'zero':
                raise OniaNLOError(
                    "The constituents of %s are massless in this model (%s): at NLO a bound state "
                    "needs massive constituents (M = m1 + m2), e.g. 'import model "
                    "sm_onia-c_mass' for charmonia." % (onium_of(leg)['name'], part.get('name')))


def _multileg_is_quarkonium(leg, model):
    ids = leg.get('ids') if 'ids' in leg else [leg.get('id')]
    return abs(model.get('particle_dict')[ids[0]].get_color()) == 3


# ------------------------------------------------------------- colour links --
def physical_fks_legs(legs, model):
    """FKSLegs of a Born with bound states as FKS sees them: the second
    constituent of every onium dropped, the first one standing for the bound
    state (massive, colour 8 for a colour octet, 1 otherwise). Its number is
    the constituent number that labels the octet index in the projected
    colour strings (octet_label: the first constituent of a produced onium,
    the antiquark of a decaying one; color_amp.OniaColorProjection)."""
    import madgraph.fks.fks_common as fks_common
    fkslegs = fks_common.to_fks_legs(legs, model)
    out = fks_common.FKSLegList()
    hidden = set(b for _, b in onium_pairs(fkslegs))
    for pos, leg in enumerate(fkslegs):
        if pos in hidden:
            continue
        if onium_of(leg):
            label = octet_label(legs, leg, model)
            leg = fks_common.FKSLeg(leg)
            leg['number'] = label
            leg['color'] = physical_colour(leg, model)
            leg['massless'] = False
            leg['spin'] = 2 * onium_of(leg).get('J', 0) + 1
            leg['self_antipart'] = True
            leg['is_part'] = True
        out.append(leg)
    return out


def born_color_links(born_me, perturbation='QCD'):
    """The colour links of a Born with bound states, as matrices in the Born
    colour basis (fks_common.born_basis_link_matrices), with the linked legs
    given by their PHYSICAL numbers (one per onium). Only coloured physical
    legs are linked: colour-singlet onia and leptonia never, octet onia as a
    massive octet (self-link included).

    The links are inserted in the simplified (projected) Born colour basis,
    where the octet label of an onium is the number of one of its
    constituents (octet_label) and no fundamental index of its constituents
    survives."""
    import madgraph.fks.fks_common as fks_common
    process = born_me.get('base_amplitude').get('process')
    legs = process.get('legs')
    model = process.get('model')
    plegs = physical_fks_legs(legs, model)
    col_basis = born_me.get('color_basis')
    links_info = fks_common.find_color_links(plegs, symm=True, pert=perturbation)
    if not len(col_basis):
        # colourless, or colour forbidden (q q~ > chi_cJ, zero Born): zero links
        return [{'link': [onium_physical_number(legs, l['number']) for l in link['legs']],
                 'matrix': {}, 'ncolor': 1} for link in links_info]
    result = fks_common.born_basis_link_matrices(col_basis, links_info)
    for link in result:
        link['link'] = [onium_physical_number(legs, n) for n in link['link']]
    return result


# -------------------------------------------------------------- event record --
def leshouche_view(proc, color_basis, ninitial):
    """The physical particles of a process with bound states for the event
    record: (ids, flows), ids the PDG codes (one per onium, its Fock-state PDG),
    flows a list of colour flows, each a list of (colour, anticolour) per
    physical particle. An octet onium flows like a gluon (its index is its
    octet label in the projected colour basis: octet_label)."""
    legs = proc.get_legs_with_decays()
    model = proc.get('model')
    hidden = set(b for _, b in onium_pairs(legs))
    plegs = [l for pos, l in enumerate(legs) if pos not in hidden]
    ids = [onium_of(l)['id'] if onium_of(l) else l.get('id') for l in plegs]
    if not color_basis:
        return ids, []
    labels = [octet_label(legs, l, model) if onium_of(l) else l.get('number')
              for l in plegs]
    repr_dict = {}
    for l, n in zip(plegs, labels):
        repr_dict[n] = physical_colour(l, model) * (-1) ** (1 + l.get('state'))
    # the keys are constituent numbers: the initial legs whose (colour,
    # anticolour) take the LHE order are those of the constituent process
    # (the two of a decaying onium, labelled by its antiquark)
    ninitial = len([l for l in legs if not l.get('state')])
    flows = color_basis.get_flow_basis().color_flow_decomposition(repr_dict, ninitial)
    return ids, [[tuple(flow[n]) for n in labels] for flow in flows]


# ------------------------------------------------ physical FKS bookkeeping --
def physical_pdgs(legs):
    """PDG codes of the physical particles (the Fock-state PDG for an onium)."""
    return [onium_of(l)['id'] if onium_of(l) else l.get('id') for l in physical_legs(legs)]


def fock_signature(process):
    """The Fock states of the bound states of process (state, PDG, N, L, S,
    J, colour per onium, sorted), empty without onia. Matrix elements with
    different signatures are different: the Born amplitude that a
    HelasMatrixElement rebuilds from its diagrams has no Fock state on its
    legs, so its diagram tags are the same for e.g. g g > etac(1|1S08) g and
    g g > Jpsi(1|3S18) g, or g g > chic0(1|3P01) g and g g > Jpsi(1|3P08) g.
    Since onia_loop e6431d4903 IdentifyMETag.create_tag also holds
    Process.onium_signature (the Fock-state names of the process), so the
    tags differ too; this signature, by quantum numbers, is kept as the
    check of the FKS grouping (FKSHelasProcess.__eq__, born_support)."""
    states = {}
    for leg in process.get('legs'):
        onium = onium_of(leg)
        if onium:
            states[onium.get('index')] = (bool(leg.get('state')), onium.get('id'),
                                          onium.get('N'), onium.get('L'), onium.get('S'),
                                          onium.get('J'), onium.get('C'))
    return tuple(sorted(states.values()))


def to_physical_fks(real_legs, model, fks_infos, fks_j_from_i, colors, particle_tags, charges):
    """Translate the FKS information of a real-emission process with bound
    states from constituent numbering (the Python FKS objects) to physical
    numbering (everything written to Fortran, nexternal counting an onium once).
    Returns (fks_infos, fks_j_from_i, colors, particle_tags, charges)."""
    import copy
    legs = list(real_legs)
    pairs = onium_pairs(legs)
    hidden = set(b for _, b in pairs)
    constituents = hidden | set(a for a, _ in pairs)
    plegs = [l for pos, l in enumerate(legs) if pos not in hidden]
    new_infos = []
    for info in fks_infos:
        orig_i, orig_j = info['i'], info['j']
        # an onium (its first constituent) may be the soft-only sister j of
        # a gluon if it is a soft partner of the gluons
        # (onium_emission_split); a constituent is never i, and never j
        # otherwise
        if orig_i - 1 in constituents or orig_j - 1 in hidden or \
                (orig_j - 1 in constituents and
                 not is_onium_emitter(legs, legs[orig_j - 1], model)):
            raise OniaNLOError('a constituent of a bound state as FKS parton i or j')
        info = copy.copy(info)
        info['i'] = physical_number(legs, orig_i)
        info['j'] = physical_number(legs, orig_j)
        # ij is a number of the Born (the real with i removed): drop the second
        # constituents of the Born before it
        born = [l for l in legs if l.get('number') != orig_i]
        bhidden = set(b for _, b in onium_pairs(born))
        info['ij'] = info['ij'] - sum(1 for b in bhidden if b < info['ij'] - 1)
        ub = info.get('underlying_born')
        if ub is not None and len(ub) == len(born) and all(isinstance(x, int) for x in ub):
            info['underlying_born'] = physical_pdgs(born)
        new_infos.append(info)
    new_j = {}
    for k, js in fks_j_from_i.items():
        if k - 1 in hidden:
            continue
        new_j[physical_number(legs, k)] = sorted(
            set(physical_number(legs, j) for j in js if j - 1 not in hidden))
    new_colors = [physical_colour(l, model) for l in plegs]
    new_tags = [particle_tags[pos] for pos in range(len(legs)) if pos not in hidden]
    # the charge of a bound state is that of its two constituents together
    second = dict(pairs)
    new_charges = [charges[pos] + (charges[second[pos]] if pos in second else 0)
                   for pos in range(len(legs)) if pos not in hidden]
    return new_infos, new_j, new_colors, new_tags, new_charges


def physical_process(proc):
    """A copy of a process with bound states whose legs are the physical
    particles: one leg per onium (its Fock-state PDG, its onium dictionary),
    numbered 1..n. For the bookkeeping of the exporter (identities,
    statistical factors), never for diagram generation."""
    import copy
    import madgraph.core.base_objects as MG
    legs = proc.get_legs_with_decays()
    if not has_onia(legs):
        return proc
    new = copy.copy(proc)
    plegs = MG.LegList()
    for n, leg in enumerate(physical_legs(legs), 1):
        leg = copy.copy(leg)
        if onium_of(leg):
            dict.__setitem__(leg, 'id', onium_of(leg)['id'])
        dict.__setitem__(leg, 'number', n)
        plegs.append(leg)
    dict.__setitem__(new, 'legs', plegs)
    dict.__setitem__(new, 'legs_with_decays', plegs)
    return new


# ---------------------------------------------------------- output record --
class OniaRecord(object):
    """The bound states of one P* directory of an NLO output, as recorded in
    its onia_fks.json, with the interface of a matrix element that the LO
    onia exporter (export_v4.export_onia_files, get_onia_info) reads:
    get_nonia(), get('processes') -> processes -> get('legs') -> legs with
    get('onium'), get('state'), get('id'), get('number')."""

    class _Item(dict):
        def get(self, key, default=None):
            return dict.get(self, key, default)

    def __init__(self, legs):
        self.legs = [self._Item(l, onium=self._Item(l['onium']) if l['onium'] else {})
                     for l in legs]

    @staticmethod
    def write(born_me, path):
        import json
        legs = born_me.get('processes')[0].get('legs')
        rows = [dict(id=l.get('id'), state=l.get('state'), number=l.get('number'),
                     onium=dict(l.get('onium')) if l.get('onium') else {}) for l in legs]
        with open(path, 'w') as f:
            json.dump(rows, f)

    @classmethod
    def load_all(cls, subprocesses):
        import glob
        import json
        import os
        return [cls(json.load(open(p))) for p in
                sorted(glob.glob(os.path.join(subprocesses, 'P*', 'onia_fks.json')))]

    def get_nonia(self):
        return len(set(l['onium']['index'] for l in self.legs if l['onium']))

    def get(self, key):
        if key == 'processes':
            return [self._Item(legs=self.legs)]
        raise KeyError(key)

    def constituents(self):
        """{onium pdg: [constituent pdgs]}"""
        out = {}
        for l in self.legs:
            if l['onium']:
                out.setdefault(abs(l['onium']['id']), []).append(l['id'])
        return out


# ------------------------------------------- P-wave soft colour transitions --
# The soft current of a P-wave quarkonium (arXiv:2402.19221, sect. 3.1) links
# the P-wave Born to the S-wave Borns of the same diagrams with the onium in
# the colour C' of aux_states, through the effective generators
#   Q_eff(18)^a = (2+r+1/r)/sqrt(2 N_c) Delta^a     (P[1] -> S[8], Delta^a_ob = delta_ab)
#   Q_eff(81)^a = (2+r+1/r)/sqrt(2 N_c) Delta^aT    (P[8] -> S[1])
#   Q_eff(88)^a = (2+r+1/r) D^a/2 + (1/r-r) T^a/2   (P[8] -> S[8], D^a_bc = d_abc,
#                                                     T^a_bc = -i f_abc)
# r = m_Q/m_Qbar. The colour part of <P| T_k^a Q_eff^a |S'> is exact
# (transition_matrices, without the mass factors and 1/sqrt(2N_c), applied at
# run time). Colour charges (eq. 3.2): t^a for a final quark or an initial
# antiquark, -t^aT for a final antiquark or an initial quark, T^a for an octet.

def aux_color_basis(amplitude, onium_index, colour=None):
    """The colour basis of the diagrams of amplitude with onia projected onto
    other colours: onium_index and colour (1 or 8) for one onium, or a dict
    {onium index: colour} as onium_index (colour None) for several."""
    import copy
    import madgraph.core.color_amp as color_amp
    import madgraph.core.diagram_generation as diagram_generation
    swaps = onium_index if colour is None else {onium_index: colour}
    amp = diagram_generation.Amplitude()
    process = copy.copy(amplitude.get('process'))
    legs = copy.deepcopy(process.get('legs'))
    for leg in legs:
        onium = onium_of(leg)
        if onium and onium['index'] in swaps:
            onium = dict(onium)
            onium['C'] = swaps[onium['index']]
            leg.set('onium', onium)
    process.set('legs', legs)
    amp.set('process', process)
    amp.set('diagrams', amplitude.get('diagrams'))
    basis = color_amp.ColorBasis()
    basis.create_color_dict_list(amp)
    basis.build()
    return basis


def has_coloured_constituents(legs, model):
    """True when a leg of a process (legs: the constituent legs of its onia)
    is coloured, a constituent of a quarkonium included: its colour basis
    then has no flow only for a colour-forbidden state (an octet among
    colour singlets, e.g. 3S1[8] with e+ e- > J/psi), while one with only
    leptonia and colourless particles has the single flow of ColorOne."""
    return any(abs(model.get('particle_dict')[l.get('id')].get_color()) > 1 for l in legs)


def pwave_quarkonia(legs, model):
    """The P-wave quarkonia of a process, as the legs of their first
    constituents, in the order of the legs (leptonia have no soft current)."""
    return [l for l in physical_legs(legs) if onium_of(l) and is_pwave(onium_of(l))
            and is_quarkonium(l, model)]


def leg_colour_rep(leg, model):
    """The representation of the colour charge of a leg: 3 (t^a), -3 (-t^aT),
    8 (T^a = -i f), 0 colourless. An initial quark counts as an antiquark."""
    colour = physical_colour(leg, model) if onium_of(leg) else \
        model.get('particle_dict')[leg.get('id')].get_color()
    if colour in (1, 0):
        return 0
    if colour == 8:
        return 8
    return colour if leg.get('state') else -colour


def colour_charge_string(rep, num, a, fresh):
    """The colour charge Q^a of a leg of representation rep and colour index
    num, acting on a colour string whose index num is renamed fresh."""
    import fractions
    import madgraph.core.color_algebra as color_algebra
    if rep == 3:
        return color_algebra.ColorString([color_algebra.T(a, num, fresh)])
    if rep == -3:
        string = color_algebra.ColorString([color_algebra.T(a, fresh, num)])
        string.coeff = fractions.Fraction(-1)
        return string
    if rep == 8:
        string = color_algebra.ColorString([color_algebra.f(a, num, fresh)])
        string.coeff = fractions.Fraction(-1)
        string.is_imaginary = True
        return string
    raise OniaNLOError('no colour charge for representation %s' % rep)


def contract(struct_p, struct_s, repl_p, repl_s, insertion, Nc=3):
    """sum over colours of conj(c_p) [insertion] c_s, with the indices of the
    two immutable colour strings renamed by repl_p, repl_s first. Returns
    (re, im) as Fractions."""
    import fractions
    import madgraph.core.color_algebra as color_algebra
    import madgraph.core.color_amp as color_amp

    def rename(struct, repl):
        return tuple((elem[0], tuple(repl.get(i, i) for i in elem[1])) for elem in struct)

    linked = color_algebra.ColorString()
    linked.from_immutable(rename(struct_s, repl_s))
    if insertion is not None:
        linked.product(insertion.create_copy())
    other = color_algebra.ColorString()
    other.from_immutable(color_amp.ColorMatrix.fix_summed_indices(
        linked.to_immutable(), rename(struct_p, repl_p)))
    product = linked.create_copy()
    product.product(other.complex_conjugate())
    re, im = color_algebra.ColorFactor([product]).full_simplify().set_Nc(Nc)
    return fractions.Fraction(re), fractions.Fraction(im)


# indices of the colour algebra of the soft currents (below those of the bases)
_ADJ, _FRESH, _MNEW = -4001, -4002, -4004
_SIDX = (-4011, -4012)


def _qeff_kind_string(kind, a, row, col):
    """(Q_eff^a)_{row col} of [88] without its mass factor: d(a,row,col)
    (kind 'D') or -i f(a,row,col) (kind 'T')."""
    import madgraph.core.color_algebra as color_algebra
    if kind == 'D':
        return color_algebra.ColorString([color_algebra.d(a, row, col)])
    return colour_charge_string(8, row, a, col)      # -i f(a, row, col)


def qeff_kinds(label):
    """The colour kinds of Q_eff(label): Delta for [18] and [81], D (d_abc)
    and T (-i f_abc) for [88], each with its own mass factor."""
    return ['Delta'] if label in ('18', '81') else ['D', 'T']


def _apply_qeff(label, kind, o, sidx, s_repl, p_repl, conj=False):
    """Q_eff^a(label, kind) of the onium of octet label o (its first
    constituent number) mapping its S-wave daughter (the string renamed by
    s_repl) onto its P-wave state (the string renamed by p_repl), in a
    product sum conj(P side) [insertion] (S side) when conj is False. With
    conj True the roles are those of conj(Q_eff^a c_S) . c_P: the S side is
    the conjugated string and the insertion is the hermitian transpose,
    (Q_eff^a)_{S index, P index}. The adjoint index is _ADJ. Returns the
    insertion (None for the Delta of [18], [81])."""
    if label == '18':
        s_repl[o] = _ADJ              # Delta^a: the S-wave octet index is a
        return None
    if label == '81':
        p_repl[o] = _ADJ              # Delta^aT: the P-wave octet index is a
        return None
    s_repl[o] = sidx
    if conj:
        return _qeff_kind_string(kind, _ADJ, sidx, o)
    return _qeff_kind_string(kind, _ADJ, o, sidx)


def _product(*strings):
    out = None
    for s in strings:
        if s is None:
            continue
        if out is None:
            out = s.create_copy()
        else:
            out.product(s.create_copy())
    return out


def _sorted_keys(basis):
    return sorted(basis.keys())


def _matrix(keys_p, keys_s, repl_p, repl_s, insertion):
    mat = {}
    for ib, ks in enumerate(keys_s):
        for ia, kp in enumerate(keys_p):
            value = contract(kp, ks, repl_p, repl_s, insertion)
            if value != (0, 0):
                mat[(ia, ib)] = value
    return mat


def transition_matrices(born_amplitude, model, basis_p=None, pleg=None):
    """The colour transition matrices of the soft current of the P-wave
    quarkonium pleg of a Born (the first constituent leg; by default the only
    P-wave quarkonium): {'onium': physical number of the onium, 'index': its
    onium index, 'basis_p', 'keys_p', 'aux': [ {'colour': C', 'label':
    '18'|'81'|'88', 'basis', 'keys', 'matrices': {(k, kind): {(alpha, beta):
    (re, im)}}} ]} with
        X^(k)_{alpha beta} = sum_colours conj(c_P_alpha) Q_k^a Q_eff^a c_S_beta
    for every coloured physical leg k (the onium too when it is an octet:
    then Q_k = T^a acts on the P-wave index, after Q_eff; other onia, P waves
    included, are spectators in their own Fock states, octets linked as
    massive octets), kind 'Delta' for [18] and [81], 'D' (d_abc) and 'T'
    (-i f_abc) for [88]; the mass factors (2+r+1/r)/sqrt(2N_c), (2+r+1/r)/2
    and (1/r-r)/2 are left out. alpha (beta) runs over the sorted colour
    basis of the P (S) wave."""
    import madgraph.core.color_amp as color_amp
    process = born_amplitude.get('process')
    legs = process.get('legs')
    if pleg is None:
        pwaves = pwave_quarkonia(legs, model)
        if len(pwaves) != 1:
            raise OniaNLOError('transition_matrices: name the P-wave quarkonium (pleg) of a Born '
                               'with %d of them' % len(pwaves))
        pleg = pwaves[0]
    onium = onium_of(pleg)
    n_q = octet_label(legs, pleg, model)     # the octet label of the onium
    if basis_p is None:
        basis_p = color_amp.ColorBasis()
        basis_p.create_color_dict_list(born_amplitude)
        basis_p.build()
    keys_p = _sorted_keys(basis_p)
    result = {'onium': physical_number(legs, pleg.get('number')), 'index': onium['index'],
              'basis_p': basis_p, 'keys_p': keys_p, 'aux': []}
    for colour, label in aux_states(onium):
        basis_s = aux_color_basis(born_amplitude, onium['index'], colour)
        keys_s = _sorted_keys(basis_s)
        matrices = {}
        for leg in physical_legs(legs):
            rep = leg_colour_rep(leg, model)
            if rep == 0:
                continue
            num = octet_label(legs, leg, model) if onium_of(leg) else leg.get('number')
            k = physical_number(legs, leg.get('number'))
            for kind in qeff_kinds(label):
                repl_p, repl_s = {}, {}
                if num != n_q:
                    # Q_k^a on the index of leg k (of the S wave)
                    repl_s[num] = _FRESH
                    charge = colour_charge_string(rep, num, _ADJ, _FRESH)
                    insertion = _product(charge, _apply_qeff(label, kind, n_q, _SIDX[0],
                                                             repl_s, repl_p))
                else:
                    # the onium (a P-wave octet): T^a_{b' m} Q_eff^a_{m c}
                    if label == '81':
                        continue                 # T^a_{b' a} = -i f(a b' a) = 0
                    repl_s[n_q] = _SIDX[0]
                    insertion = colour_charge_string(8, n_q, _ADJ, _MNEW)
                    insertion.product(_qeff_kind_string(kind, _ADJ, _MNEW, _SIDX[0]))
                matrices[(k, kind)] = _matrix(keys_p, keys_s, repl_p, repl_s, insertion)
        result['aux'].append({'colour': colour, 'label': label, 'basis': basis_s,
                              'keys': keys_s, 'matrices': matrices})
    return result


def dipole_matrices(born_amplitude, model, pleg1, pleg2, tm1, tm2):
    """The colour matrices of the dipole-dipole terms of the P-wave quarkonia
    pleg1 and pleg2 (first constituent legs, pleg1 first), with tm1, tm2
    their transition_matrices:

    cross (real emission, eq. Mdipdip of JHEP_2Pwave), {(a1, a2, kind1,
    kind2): {(gamma, beta): (re, im)}},
        Y_{gamma beta} = sum_colours conj(Q_eff,2^a c^(2)_gamma) Q_eff,1^a c^(1)_beta
    with c^(1) (c^(2)) the colour basis of daughter a1 (a2) of onium 1 (2),
    the other onium in its own colour, both mapped onto the colour space of
    the Born by the effective generators;

    parallel (virtual, eq. MV), {(a1, a2, kind1, kind2): {(alpha, beta):
    (re, im)}},
        Z_{alpha beta} = sum_colours conj(c_P_alpha) Q_eff,1^a Q_eff,2^a c^(12)_beta
    with c^(12) the colour basis with both onia in their daughters, whose
    bases are returned too: 'double': {(a1, a2): (basis, keys)}.

    Mass factors are left out, as in transition_matrices."""
    legs = born_amplitude.get('process').get('legs')
    o1 = octet_label(legs, pleg1, model)
    o2 = octet_label(legs, pleg2, model)
    keys_p = tm1['keys_p']
    cross, parallel, double = {}, {}, {}
    for a1, aux1 in enumerate(tm1['aux']):
        for a2, aux2 in enumerate(tm2['aux']):
            basis12 = aux_color_basis(born_amplitude, {tm1['index']: aux1['colour'],
                                                       tm2['index']: aux2['colour']})
            keys12 = _sorted_keys(basis12)
            double[(a1, a2)] = (basis12, keys12)
            for kind1 in qeff_kinds(aux1['label']):
                for kind2 in qeff_kinds(aux2['label']):
                    # cross: struct_p = c^(2) (conjugated), struct_s = c^(1)
                    repl_p, repl_s = {}, {}
                    ins1 = _apply_qeff(aux1['label'], kind1, o1, _SIDX[0], repl_s, repl_p)
                    ins2 = _apply_qeff(aux2['label'], kind2, o2, _SIDX[1], repl_p, repl_s,
                                       conj=True)
                    mat = _matrix(aux2['keys'], aux1['keys'], repl_p, repl_s,
                                  _product(ins1, ins2))
                    if mat:
                        cross[(a1, a2, kind1, kind2)] = mat
                    # parallel: struct_p = c_P, struct_s = c^(12)
                    repl_p, repl_s = {}, {}
                    ins1 = _apply_qeff(aux1['label'], kind1, o1, _SIDX[0], repl_s, repl_p)
                    ins2 = _apply_qeff(aux2['label'], kind2, o2, _SIDX[1], repl_s, repl_p)
                    mat = _matrix(keys_p, keys12, repl_p, repl_s, _product(ins1, ins2))
                    if mat:
                        parallel[(a1, a2, kind1, kind2)] = mat
    return {'cross': cross, 'parallel': parallel, 'double': double}


def colour_matrix(basis):
    """The colour matrix sum_colours conj(c_i) c_j of a colour basis, on its
    sorted keys, as {(i, j): (re, im)} Fractions (zeros left out)."""
    import fractions
    import madgraph.core.color_amp as color_amp
    out = {}
    if not len(basis):
        return out
    matrix = color_amp.ColorMatrix(basis)
    n = len(basis.keys())
    for i in range(n):
        for j in range(n):
            re, im = matrix.col_matrix_fixed_Nc[(i, j)]
            value = (fractions.Fraction(re), fractions.Fraction(im))
            if value != (0, 0):
                out[(i, j)] = value
    return out


def soft_current_data(born_me):
    """What the generated born_onia.f needs for the soft currents of the
    P-wave quarkonia of a Born matrix element (None without one):
    {'ncolor_p', 'pwaves': [...], 'pairs': [...]}. Per P-wave quarkonium
    (in the order of the legs): its physical position, S, J, C and onium
    index, the constituent numbers of the quark and the antiquark, and per
    S-wave daughter of aux_states its colour, label, colour basis, colour
    matrix and transition matrices (transition_matrices, P basis = the colour
    basis of born_me). Per pair (h1 < h2, positions in 'pwaves'): the cross
    and parallel colour matrices and the double-daughter bases of
    dipole_matrices."""
    amplitude = born_me.get('base_amplitude')
    process = amplitude.get('process')
    model = process.get('model')
    legs = process.get('legs')
    pwaves = pwave_quarkonia(legs, model)
    if not pwaves:
        return None
    out = {'pwaves': [], 'pairs': []}
    tms = []
    for pleg in pwaves:
        tm = transition_matrices(amplitude, model, basis_p=born_me.get('color_basis'), pleg=pleg)
        tms.append(tm)
        onium = onium_of(pleg)
        constituents = [l for l in legs if onium_of(l) and onium_of(l)['index'] == onium['index']]
        quark = [l for l in constituents if l.get('id') > 0][0]
        antiquark = [l for l in constituents if l.get('id') < 0][0]
        for aux in tm['aux']:
            aux['cf'] = colour_matrix(aux['basis'])
        out['ncolor_p'] = len(tm['keys_p'])
        out['pwaves'].append(dict(onium=tm['onium'], index=onium['index'], S=onium['S'],
                                  J=onium['J'], C=onium['C'], quark=quark.get('number'),
                                  antiquark=antiquark.get('number'), aux=tm['aux'],
                                  incoming=not pleg.get('state')))
    for h1 in range(len(pwaves)):
        for h2 in range(h1 + 1, len(pwaves)):
            dm = dipole_matrices(amplitude, model, pwaves[h1], pwaves[h2], tms[h1], tms[h2])
            dm.update(h1=h1, h2=h2)
            out['pairs'].append(dm)
    return out


# ----------------------------------------------------- built-in virtuals ----
# One-loop virtuals of 2 -> 1 onium Borns, written to onia_virtual.inc and
# evaluated by Template/NLO/SubProcesses/BinothLHA_onia.f. Petrelli et al.,
# hep-ph/9707223 (NPB 514 (1998) 245), give the UV-unrenormalised virtual as
#   sigma_V = sigma_Born (alpha_s/pi) f_eps(M^2) [A/eps^2 + B/eps + b_0/eps_UV
#             + C pi^2/(2v) + B_n]
# with f_eps(M^2) = (4 pi mu^2/M^2)^eps Gamma(1+eps), the D-dimensional Born
# and n_f light flavours (eqs. 121-133). BinothLHA_onia converts to the FKS
# normalisation (alpha_s/2 pi) (4 pi)^eps/Gamma(1-eps) (mu^2/Q_ES^2)^eps at
# mu = Q_ES, MSbar coupling, Coulomb term dropped (absorbed into the LDME,
# Petrelli sect. 6). Cases:
#   1  g g -> 1S0, 3P0, 3P2 colour singlet: A = -C_A, B = -b_0
#   2  g g -> 1S0, 3P0, 3P2 colour octet:   A = -C_A, B = -b_0 - C_A/2
#   3  q qbar -> 3S1[8]: A = -C_F, B = -3/2 C_F - C_A/2, with the light-quark
#      bubble -10/9 n_f T_F (eq. 133) and the bound heavy-quark bubble in the
#      s-channel gluon, -16/9 T_F (decoupling scheme, Pi(4m^2) - Pi(0))
#   4  q qbar -> leptonium (one electroweak current): the light-quark form
#      factor, C_F (-2/eps^2 - 3/eps + pi^2 - 8) in FKS normalisation
#   5  a Born that vanishes identically (Landau-Yang, C or P parity): no
#      virtual at this order
#   6  g g -> 1P1[8]: A = -C_A, B = -b_0 - C_A/2 - C_A, the last term the
#      P -> S pole of appendix B of arXiv:2402.19221 (getpoles_onia)
#   0  no built-in virtual: BinothLHA_onia stops and points to the user hook
_CA, _CF = 3., 4. / 3.
_PI2 = 9.869604401089358618834490999876151135314
_LOG2 = 0.6931471805599453094172321214581765680755
# B_n of Petrelli et al., eqs. (125)-(129), by (L, S, J) and colour
PETRELLI_GG = {
    ((0, 0, 0), 1): _CF * (-5 + _PI2 / 4) + _CA * (1 + 5 * _PI2 / 12),
    ((1, 1, 0), 1): _CF * (-7. / 3 + _PI2 / 4) + _CA * (1. / 3 + 5 * _PI2 / 12),
    ((1, 1, 2), 1): -4 * _CF + _CA * (1. / 3 + 5. / 3 * _LOG2 + _PI2 / 6),
    ((0, 0, 0), 8): _CF * (-5 + _PI2 / 4) + _CA * (2 + 7 * _PI2 / 24),
}
# g g -> 3P0[8], 3P2[8]: B_n recomputed (FeynArts + FeynCalc + Package-X, 31
# one-loop diagrams, threshold derivative on the integrand, CDR with
# D-dimensional projectors, bare, n_f = 0, mu = M; docs/scripts/virt3pj in the
# onia_fks study). The same calculation reproduces Petrelli's colour singlets
# 3P0[1], 3P2[1] exactly, but not their octet eqs. (130), (131): the C_A parts
# differ by 19/54 - 35/27 log 2 (3P0[8]) and 5/18 + 5/9 log 2 (3P2[8]). The
# recomputed values are those of the ResumOnia notes and HELAC-Onia 2.8.9
# (pp_oniumX), whose total NLO cross sections they reproduce. Exactly,
# (87 pi^2 - 80)/72 and -31/12 + 5 pi^2/4 + 4 log 2 for N_c = 3.
RECOMPUTED_GG = {
    ((1, 1, 0), 8): _CF * (-7. / 3 + _PI2 / 4) + _CA * (2. / 3 + 7 * _PI2 / 24),
    ((1, 1, 2), 8): -4 * _CF + _CA * (11. / 12 + 4. / 3 * _LOG2 + 5 * _PI2 / 12),
}
# g g -> 1P1[8] (not in Petrelli et al.): recomputed in CDR with Larin's gamma5
# in the spin-singlet projector (no Z_5), threshold derivative on the integrand,
# 31 one-loop diagrams (docs/scripts/virt3pj in the onia_fks study); equal to
# the ResumOnia author's own one-loop result. Bare, n_f = 0, mu = M:
# -C_A/eps^2 - 3/2 C_A/eps + B_n. No s-channel gluon: g* -> QQbar[1S0, 1P1]
# vanishes, so there is no n_f bubble beyond b_0
ONIA_GG_1P18 = _CF * (_PI2 / 2 - 5 - 4 * _LOG2) + _CA * (1 + _LOG2 + _PI2 / 6)
# the n_f-independent part of eq. (133); BinothLHA_onia adds -10/9 n_f T_F
PETRELLI_QQ_3S18 = _CF * (-8 + 2 * _PI2 / 3) + _CA * (50. / 9 + 2. / 3 * _LOG2 - _PI2 / 4)
# Borns that vanish identically, by initial state and (L, S, J, colour);
# g g -> 1P1[8] does not (HELAC-Onia: an LO process; built-in virtual case 6).
# Those of a massless q qbar depend on the boson it exchanges with the
# constituents and on its channel (exchanged_bosons): the gluon and the photon
# couple to 3S1 only (C and P parity, J), the octet and the singlet; the Z also
# to 3P1[1] (its axial current); the W (t channel, or its Goldstone boson in
# the Feynman gauge) to every state except J = 0 (helicity) and 1P1. Any other
# boson of a model is not in the table: nothing is known to vanish.
_ZERO_GG = set([(0, 1, 1, 1), (0, 1, 1, 8), (1, 1, 1, 1), (1, 1, 1, 8), (1, 0, 1, 1)])
_ALL_SP = set((l, s, j, c) for c in (1, 8) for l, s, j in
              ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1), (1, 1, 2)))
_ZERO_QQ_W = set((l, s, j, c) for l, s, j, c in _ALL_SP if j == 0 or (l, s) == (1, 0))
_ZERO_QQ = {('s', 21): _ALL_SP - set([(0, 1, 1, 8)]),
            ('s', 22): _ALL_SP - set([(0, 1, 1, 1)]),
            ('s', 23): _ALL_SP - set([(0, 1, 1, 1), (1, 1, 1, 1)]),
            ('t', 24): _ZERO_QQ_W, ('t', 251): _ZERO_QQ_W}


def exchanged_bosons(amplitude):
    """The bosons that the two partons and the two constituents of a 2 -> 1
    Born (or 1 -> 2 decay) exchange, one (channel, |pdg|) per diagram of
    amplitude: channel 's' if the partons annihilate, else 't'. None stands
    for a diagram without such a boson (a contact interaction)."""
    partons = set(l.get('number') for l in amplitude.get('process').get('legs')
                  if not onium_of(l))
    bosons = set()
    for diagram in amplitude.get('diagrams'):
        vertices = [v for v in diagram.get('vertices') if v.get('id')]
        # the first vertex joins two external legs into the boson
        legs = vertices[0].get('legs')
        if len(legs) != 3 or len(vertices) != 2:
            bosons.add(None)
            continue
        ends = set(l.get('number') for l in legs[:2])
        bosons.add(('s' if ends == partons or not ends & partons else 't',
                    abs(legs[-1].get('id'))))
    return bosons


def vanishing_2to1(amplitude, state=None):
    """True when amplitude (of a Born, with its constituent legs) is a 2 -> 1
    production of a quarkonium from g g or a massless q qbar, or its time
    reverse, the decay of a quarkonium into g g or q qbar, that vanishes
    identically (_ZERO_GG, _ZERO_QQ: Landau-Yang, C and P parity, helicity,
    colour): for a q qbar, through every boson that its diagrams exchange.
    state = dict(L, S, J, C) replaces the quantum numbers
    of the quarkonium (the auxiliary S-wave Borns of a P-wave soft current).
    The projected amplitudes of such Borns are rounding noise, not zero
    (the P-wave derivative is numerical): the generated kernels test them
    against rounding (export_fks.get_onia_flush)."""
    model = amplitude.get('process').get('model')
    phys = physical_legs(amplitude.get('process').get('legs'))
    initial = [l for l in phys if not l.get('state')]
    final = [l for l in phys if l.get('state')]
    if len(initial) == 2 and len(final) == 1:
        onium_leg, partons = final[0], initial
    elif len(initial) == 1 and len(final) == 2:
        onium_leg, partons = initial[0], final
    else:
        return False
    if not onium_of(onium_leg) or not is_quarkonium(onium_leg, model) or \
            any(onium_of(l) for l in partons):
        return False
    onium = dict(onium_of(onium_leg))
    if state:
        onium.update(state)
    a, b = partons[0].get('id'), partons[1].get('id')
    pdict = model.get('particle_dict')
    key = (onium.get('L', 0), onium.get('S'), onium.get('J'), onium.get('C'))
    if a == b == 21:
        return key in _ZERO_GG
    massless = all(pdict[i].get('mass').lower() == 'zero' for i in (a, b))
    if massless and a == -b and 0 < abs(a) <= 6:
        bosons = exchanged_bosons(amplitude)
        return bool(bosons) and all(key in _ZERO_QQ.get(b, ()) for b in bosons)
    return False


def madloop_virtual(process):
    """(True, '') if MadLoop computes the one-loop virtual of this Born with
    bound states in the FKS output (the onia layer of MadLoop, loop_onia.py),
    else (False, why). The virtual then comes from the built-in 2 -> 1
    expressions (builtin_virtual) or the user hook (BinothLHA_user.f).
    MadLoop needs a model with QCD loops (loop_sm_onia, written by
    tools/make_onia_model.py). Its P-wave layer (one or two P-wave bound
    states) computes in dual numbers: the FKS output gives it the dual HELAS
    library under its own names, next to the plain one of the Borns and reals
    (fks_onia_loopdual). More than two P-wave states keep the built-in or
    user virtual."""
    return madloop_virtual_legs(process.get('legs'), process.get('model'))


def madloop_virtual_legs(legs, model):
    """madloop_virtual from the constituent legs (Legs or the MultiLegs of
    extract_process) and the model."""
    if 'QCD' not in (model.get('perturbation_couplings') or []):
        return False, ('the model %s has no QCD loops (MadLoop: a loop model, e.g. '
                       '"import model loop_sm_onia-c_mass")' % model.get('name'))
    pwaves = set()
    for pos, leg in enumerate(legs):
        onium = onium_of(leg)
        if onium and onium.get('L', 0) > 0:
            key = onium.get('index')
            if key is None:
                key = leg.get('number') if 'number' in leg else pos
            pwaves.add(key)
    if len(pwaves) > 2:
        return False, ('%d P-wave bound states (MadLoop: at most two)' % len(pwaves))
    return True, ''


def soft_current_vanishes(amplitude):
    """True when every P-wave quarkonium of a 2 -> 1 or 1 -> 2 Born
    (amplitude) has auxiliary S-wave Borns that all vanish
    identically (vanishing_2to1 with the daughters of aux_states), e.g.
    chi_c1 > g g, whose daughter 3S1[8] > g g vanishes too (Yang): its
    P-wave soft current is zero."""
    process = amplitude.get('process')
    for leg in physical_legs(process.get('legs')):
        onium = onium_of(leg)
        if not onium or not is_pwave(onium) or not is_quarkonium(leg, process.get('model')):
            continue
        for colour, _ in aux_states(onium):
            state = dict(L=0, S=onium['S'], J=onium['S'], C=colour)
            if not vanishing_2to1(amplitude, state):
                return False
    return True


def born_vanishes(born_me):
    """True when the Born matrix element (a HelasMatrixElement with bound
    states) vanishes identically: every colour amplitude is empty once the
    diagrams whose projection vanishes by colour or C parity are left out
    (HelasMatrixElement.get_color_amplitudes), e.g. u u~ > J/psi[3S1(1)] g or
    q q~ > eta_c, or that is one of the vanishing 2 -> 1 Borns (vanishing_2to1:
    Landau-Yang, e.g. g g > 3S1[8], parity, helicity). Its virtual,
    2 Re(B* V), is then zero as well (also for a P wave, whose soft current
    acts through the auxiliary S waves, not through B)."""
    try:
        process = born_me.get('processes')[0]
    except (IndexError, KeyError):
        return False
    if not has_onia(process.get('legs')):
        return False
    if vanishing_2to1(born_me.get('base_amplitude')):
        return True
    return all(not col_amp for col_amp in born_me.get_color_amplitudes())


def photon_born_vanishes(amplitude):
    """True when a Born with an incoming or outgoing photon vanishes: as in
    born_vanishes, and g a > 3P1[8] or its decay into g a, by Landau-Yang as
    a a > 3P1[1]."""
    import madgraph.core.helas_objects as helas_objects
    phys = physical_legs(amplitude.get('process').get('legs'))
    onia = [onium_of(l) for l in phys if onium_of(l)]
    if len(phys) == 3 and len(onia) == 1 and \
            sorted(l.get('id') for l in phys if not onium_of(l)) == [21, 22] and \
            (onia[0].get('L', 0), onia[0].get('S'), onia[0].get('J')) == (1, 1, 1):
        return True
    return born_vanishes(helas_objects.HelasMatrixElement(amplitude, gen_color=True))


def drop_zero_virtual(matrix_element):
    """Remove the virtual of an FKSHelasProcess whose Born vanishes identically
    (born_vanishes): it is zero. No MadLoop directory, whose every evaluation
    (all helicities, the threshold integrals) would return zero."""
    if matrix_element.virt_matrix_element and born_vanishes(matrix_element.born_me):
        logger.info('Bound states: the Born of P%s vanishes identically (colour or C '
                    'parity): no virtual, MadLoop not used.' %
                    matrix_element.born_me.get('processes')[0].shell_string())
        matrix_element.virt_matrix_element = None
        matrix_element.onia_virtual = True


def virtual_legs(legs):
    """The legs of the virtual process of a Born with bound states, as
    fks_common.to_legs, which leaves 'onium' out: MadLoop projects the
    constituent legs that carry it (loop_onia.py)."""
    import madgraph.core.base_objects as base_objects
    out = base_objects.LegList()
    for leg in legs:
        new = base_objects.Leg({'id': leg.get('id'), 'number': leg.get('number'),
                                'state': leg.get('state'),
                                'from_group': leg.get('from_group'),
                                'polarization': leg.get('polarization')})
        if onium_of(leg):
            new.set('onium', copy.deepcopy(onium_of(leg)))
        out.append(new)
    return out


def builtin_virtual(amplitude):
    """The built-in virtual of a Born with bound states (amplitude, with the
    constituent legs): dict(case, bconst, label), case 0 when there is
    none (see the table above). Those of a quarkonium are of its pure QCD
    Born: there is none if the Born has diagrams with other couplings, also
    if these vanish: u u~ > 3S1[8] through a photon is zero, but the loops and
    reals that interfere with the gluon diagram at g_s^4 e^2 are not."""
    model = amplitude.get('process').get('model')
    phys = physical_legs(amplitude.get('process').get('legs'))
    none = dict(case=0, bconst=0., label='no built-in virtual')
    initial = [l for l in phys if not l.get('state')]
    final = [l for l in phys if l.get('state')]
    if len(initial) != 2 or len(final) != 1 or not onium_of(final[0]):
        return none
    onium = onium_of(final[0])
    a, b = initial[0].get('id'), initial[1].get('id')
    pdict = model.get('particle_dict')
    massless = all(pdict[i].get('mass').lower() == 'zero' for i in (a, b))
    gg = a == b == 21
    qq = massless and a == -b and 0 < abs(a) <= 6
    key = (onium.get('L', 0), onium.get('S'), onium.get('J'))
    name = '%d%s%d' % (2 * onium.get('S') + 1, 'SPDF'[key[0]], key[2])
    if not is_quarkonium(final[0], model):
        if qq:
            return dict(case=4, bconst=0., label='q qbar -> leptonium %s (light-quark form factor)' % name)
        if not any(abs(pdict[i].get_color()) > 1 for i in (a, b)):
            return dict(case=5, bconst=0., label='no coloured parton: no QCD virtual')
        return none
    colour = onium.get('C')
    label = '%s -> %s[%d]' % ('g g' if gg else 'q qbar', name, colour)
    if vanishing_2to1(amplitude):
        return dict(case=5, bconst=0., label=label + ' (vanishing Born)')
    if any(value for diagram in amplitude.get('diagrams')
           for order, value in diagram.get('orders').items()
           if order not in ('QCD', 'WEIGHTED')):
        return none
    if gg and key == (1, 0, 1) and colour == 8:
        return dict(case=6, bconst=ONIA_GG_1P18, label=label + ' (recomputed in CDR, Larin gamma5)')
    if gg and (key, colour) in RECOMPUTED_GG:
        return dict(case=2, bconst=RECOMPUTED_GG[(key, colour)],
                    label=label + ' (recomputed; differs from Petrelli et al., eqs. 130-131)')
    if gg and (key, colour) in PETRELLI_GG:
        return dict(case=1 if colour == 1 else 2, bconst=PETRELLI_GG[(key, colour)],
                    label=label + ' (Petrelli et al., hep-ph/9707223)')
    if qq and key == (0, 1, 1) and colour == 8:
        return dict(case=3, bconst=PETRELLI_QQ_3S18, label=label + ' (Petrelli et al., eq. 133, + Q loop)')
    return none
