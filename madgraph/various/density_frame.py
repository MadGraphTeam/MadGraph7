################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The frame of the spin-density matrix of a fixed-order NLO run with
density_weights (output made with --density): the density options of
Cards/reweight_card.dat, read as the density mode of the reweight module
(DensityInterface) reads them, so that each weight carries the element of the
density matrix the reweight module computes at LO:

  particle_in_density_matrix  the density legs (those of --density), in the
                              order of the density matrix
  boost_choice                the single boost from the lab frame to the rest
                              frame of these legs ([0]: none, the lab frame)
  helicity_direction          the legs along whose momentum the frame is
                              rotated (REFCHOICEP + ROTATIONP; [0]: phi =
                              theta = 0)
  axis_referential            theta + pi when this beam moves along -z
  symmetrise_initial_state    the average of theta and theta + pi
  order_helicities            the order of the helicity combinations
  matrix_normalisation        the weights are the unnormalised elements; the
                              normalised matrix (a bin's elements divided by
                              its central value) is that of the reweight
                              module either way

A reweight_card is in density mode when it has 'change
particle_in_density_matrix' (as for 'reweight --mode=density'). A
fixed-order launch hides Cards/reweight_card.dat as Cards/.reweight_card.dat
(there is no event to reweight), and that copy is read then. The launch
writes, for each P directory with density_info.inc, density_frame.dat
(density_rw_frame_fks.inc of density_weights.f reads it), and updates
SubProcesses/density_basis.json to the order of the density matrix of the
reweight_card (a copy of the one of the output is kept in
density_basis_output.json).

What NLO subtraction forbids is refused here: a frame or a reference built
from a parton that radiates (a gluon, a massless quark, and with QED
splittings a photon or a massless charged lepton) moves by a finite amount in
a soft or collinear limit, so that the real emission and its counterterms
would be evaluated in different frames. The beams of a hadron collider are
partons, so axis_referential is refused there too.
"""

import itertools
import json
import logging
import os
import re
import shutil

pjoin = os.path.join
logger = logging.getLogger('madgraph.density_frame')

# the observables of lhe_parser.FourMomentum (properties) that rank identical
# particles, with their codes in density_rw_frame_fks.inc
OBSERVABLE_CODES = {'mass': 1, 'mass_sqr': 2, 'pt': 3, 'pseudorapidity': 4,
                    'rapidity': 5, 'pt2': 6, 'norm': 7, 'norm_sq': 8,
                    'theta': 9}

SELECTIONS = ['particle_in_density_matrix', 'boost_choice',
              'helicity_direction']
OPTIONS = SELECTIONS + ['order_helicities', 'axis_referential',
                        'symmetrise_initial_state', 'matrix_normalisation']


class DensityFrameError(Exception):
    """A density option of the reweight_card that the fixed-order NLO run
    cannot use"""


def find_arrays(text):
    """DensityInterface.find_arrays"""
    return re.compile(r"\[[^\]]*\]", re.IGNORECASE).findall(text)


def find_observable(text):
    """DensityInterface.find_observable"""
    pattern = re.compile(r"[A-Za-z]+", re.IGNORECASE)
    output = pattern.findall(text)
    if len(output) > 1:
        pattern = re.compile(r"[A-Za-z]+_[A-Za-z]+", re.IGNORECASE)
    return pattern.findall(text)


def parse_selection(text, name):
    """(pdg codes, observable, ranks) of a 'change <name> ...' line, as
    DensityInterface.do_change_<name> reads it; None if not used ([0])"""
    arrays = [[int(y) for y in a.strip('[]').split(',') if y.strip()]
              for a in find_arrays(text)]
    if not arrays:
        raise DensityFrameError('%s: no list of pdg codes in "%s"'
                                % (name, text))
    pdgs = arrays[0]
    ranks = arrays[1] if len(arrays) > 1 else []
    observables = find_observable(text)
    observable = observables[0] if observables else ''
    if 0 in pdgs:
        if name == 'particle_in_density_matrix':
            raise DensityFrameError('particle_in_density_matrix: pdg code 0')
        return None
    if ranks and not observable:
        raise DensityFrameError('%s: ranks %s without an observable to rank '
                                'with' % (name, ranks))
    if ranks and len(ranks) != len(pdgs):
        raise DensityFrameError('%s: %d ranks for %d pdg codes'
                                % (name, len(ranks), len(pdgs)))
    if observable and observable not in OBSERVABLE_CODES:
        raise DensityFrameError(
            '%s: the observable %s is not one of %s (lhe_parser.FourMomentum)'
            % (name, observable, ', '.join(sorted(OBSERVABLE_CODES))))
    if len(pdgs) > 10:
        raise DensityFrameError('%s: at most 10 pdg codes' % name)
    return (pdgs, observable, ranks)


def parse_flag(text, name, default):
    """True/False of symmetrise_initial_state or matrix_normalisation, as the
    reweight module reads them (its default, with a warning, otherwise)"""
    value = text.split()[0].strip('[],()') if text.split() else ''
    if value == 'True':
        return True
    if value == 'False':
        return False
    logger.warning('%s: "%s" not understood, %s is used (as the reweight '
                   'module does)' % (name, text, default))
    return default


def read_reweight_card(path):
    """The density options of a reweight_card: {option: text of its last
    'change <option> <text>' line}, or None if the card is not in density
    mode (no 'change particle_in_density_matrix', or no card)."""
    if not os.path.exists(path):
        return None
    options = {}
    for line in open(path):
        line = line.split('#')[0].split('!')[0].strip()
        tokens = line.split()
        if len(tokens) < 2 or tokens[0].lower() != 'change':
            continue
        if tokens[1] in OPTIONS:
            options[tokens[1]] = ' '.join(tokens[2:])
    if 'particle_in_density_matrix' not in options:
        return None
    return options


def radiating_pdgs(param_card_path, splitting_types):
    """The pdg codes (absolute values) of the partons that radiate under the
    perturbation: the gluon and the massless quarks, and with QED splittings
    the photon and the massless charged leptons."""
    masses = {}
    try:
        import models.check_param_card as check_param_card
        card = check_param_card.ParamCard(param_card_path)
        for param in card['mass']:
            masses[abs(param.lhacode[0])] = param.value
    except Exception as error:
        logger.debug('no masses from %s: %s' % (param_card_path, error))
    radiating = set([21] + [q for q in range(1, 6) if not masses.get(q, 0.)])
    if 'QED' in [s.upper() for s in splitting_types]:
        radiating.add(22)
        radiating.update(l for l in (11, 13, 15) if not masses.get(l, 0.))
    return radiating


def default_combinations(spins):
    """The default order of the helicity combinations of the reweight module:
    {+1,-1} for a spin 1/2, {+1,0,-1} for a spin 1, the first leg the
    slowest"""
    base = {2: [1, -1], 3: [1, 0, -1]}
    return [list(c) for c in itertools.product(*[base[s] for s in spins])]


def parse_order_helicities(text, spins):
    """The helicity combinations of 'change order_helicities', as
    DensityInterface.do_change_order_helicities reads it: the full list of
    combinations, or (two legs) the basis of each leg"""
    default = default_combinations(spins)
    tokens = [t.strip('[],()') for t in re.split(r'[\s,]+', text)]
    tokens = [t for t in tokens if t]
    if not tokens or tokens == ['0'] or 'None' in tokens:
        return default
    values = [int(t) for t in tokens]
    nleg = len(spins)
    if len(values) == nleg * len(default):
        combos = [values[i:i + nleg] for i in range(0, len(values), nleg)]
    elif nleg == 2 and len(values) == sum(spins):
        combos = [[a, b] for a in values[:spins[0]]
                  for b in values[spins[0]:]]
    else:
        raise DensityFrameError(
            'order_helicities %s: give the %d combinations of the helicities '
            'of the %d density legs, or the basis of each leg'
            % (text, len(default), nleg))
    if sorted(map(tuple, combos)) != sorted(map(tuple, default)) or \
       len(set(map(tuple, combos))) != len(combos):
        raise DensityFrameError(
            'order_helicities %s: the fixed-order run computes every '
            'combination of the helicities of the density legs, %s, '
            'each once, in any order' % (text, default))
    return combos


def build_frame(options, basis, radiating):
    """Check the density options of a reweight_card against the output and
    the NLO subtraction, and return the content of density_frame.dat and the
    density_basis.json of the frame. basis: the density_basis.json of the
    output (legs, pdg, combinations); radiating: radiating_pdgs."""
    sel = {}
    for name in SELECTIONS:
        sel[name] = parse_selection(options[name], name) \
            if name in options else None

    # the density legs, as the output computes them
    dens_pdgs, dens_obs, dens_ranks = sel['particle_in_density_matrix']
    if sorted(dens_pdgs) != sorted(basis['pdg']):
        raise DensityFrameError(
            'particle_in_density_matrix %s: the output computes the density '
            'matrix of %s (--density): the fixed-order run can only change '
            'their order' % (dens_pdgs, basis['pdg']))
    nleg = len(basis['pdg'])
    hels = [sorted(set(c[k] for c in basis['combinations']))
            for k in range(nleg)]
    unused = list(range(nleg))
    spins, legs = [], []
    for pdg in dens_pdgs:
        k = [k for k in unused if basis['pdg'][k] == pdg][0]
        unused.remove(k)
        spins.append(len(hels[k]))
        legs.append(basis['legs'][k])
    if any(s not in (2, 3) for s in spins):
        raise DensityFrameError('particle_in_density_matrix: only spin 1/2 '
                                'and massive spin 1 legs')

    # NLO subtraction: no radiating parton in a frame or a reference
    for name in ['boost_choice', 'helicity_direction']:
        if sel[name] is None:
            continue
        bad = [p for p in sel[name][0] if abs(p) in radiating]
        if bad:
            raise DensityFrameError(
                '%s %s: %s radiate%s at NLO, and a frame built from a parton '
                'that radiates is not infrared safe (the real emission and '
                'its counterterms would be in different frames). Use '
                'massive or colourless particles.'
                % (name, sel[name][0], bad, 's' if len(bad) == 1 else ''))
    axis = 0
    if 'axis_referential' in options:
        tokens = [t.strip('[],()') for t in
                  re.split(r'[\s,]+', options['axis_referential'])]
        tokens = [t for t in tokens if t]
        if tokens and 'None' not in tokens:
            values = [int(t) for t in tokens]
            if values != [0]:
                if len(values) != 1:
                    raise DensityFrameError('axis_referential %s: one pdg code'
                                            % values)
                axis = values[0]
                if abs(axis) in radiating:
                    raise DensityFrameError(
                        'axis_referential %d: the beams are partons that '
                        'radiate at NLO, so which one moves along -z is not '
                        'infrared safe (it changes between the real emission '
                        'and its counterterms)' % axis)

    combos = parse_order_helicities(options.get('order_helicities', '[0]'),
                                    spins)
    symmetrise = parse_flag(options['symmetrise_initial_state'],
                            'symmetrise_initial_state', False) \
        if 'symmetrise_initial_state' in options else False
    normalise = parse_flag(options['matrix_normalisation'],
                           'matrix_normalisation', True) \
        if 'matrix_normalisation' in options else True

    lines = ['# The frame of the density matrix: the density options of',
             '# Cards/reweight_card.dat, written by the launch',
             '# (madgraph/various/density_frame.py, read by',
             '# density_rw_frame_fks.inc of density_weights.f)',
             'ACTIVE T',
             'SYMMETRISE %s' % ('T' if symmetrise else 'F')]
    for isel, name in enumerate(SELECTIONS, 1):
        if sel[name] is None:
            lines.append('SELECT %d 0 0 0' % isel)
            continue
        pdgs, observable, ranks = sel[name]
        lines.append('SELECT %d %d %s %d %d %s' % (
            isel, len(pdgs), ' '.join('%d' % p for p in pdgs),
            OBSERVABLE_CODES.get(observable, 0), len(ranks),
            ' '.join('%d' % r for r in ranks)))
    lines.append('AXIS %d' % axis)
    lines.append('COMBOS %d %d %s' % (len(combos), nleg, ' '.join(
        '%d' % h for c in combos for h in c)))

    frame_basis = dict(basis)
    frame_basis['legs'] = legs
    frame_basis['pdg'] = list(dens_pdgs)
    frame_basis['combinations'] = combos
    frame_basis['frame'] = {
        'source': 'Cards/reweight_card.dat',
        'boost_choice': sel['boost_choice'] and list(sel['boost_choice']),
        'helicity_direction': sel['helicity_direction'] and
                              list(sel['helicity_direction']),
        'particle_in_density_matrix': list(sel['particle_in_density_matrix']),
        'axis_referential': axis,
        'symmetrise_initial_state': symmetrise,
        'matrix_normalisation': normalise}
    return '\n'.join(lines) + '\n', frame_basis, normalise


def setup_density_frame(me_dir, run_card, proc_characteristics):
    """At the launch of an output made with --density: write density_frame.dat
    in each P directory from the density options of Cards/reweight_card.dat
    when density_weights is on (ACTIVE F otherwise, or without such options:
    the density matrix is then in the frame of the matrix elements,
    me_frame), and density_basis.json to match."""
    subproc = pjoin(me_dir, 'SubProcesses')
    basis_path = pjoin(subproc, 'density_basis.json')
    pdirs = sorted(os.path.dirname(p) for p in
                   __import__('glob').glob(pjoin(subproc, 'P*',
                                                 'density_info.inc')))
    if not os.path.exists(basis_path) or not pdirs:
        return None
    output_basis_path = pjoin(subproc, 'density_basis_output.json')
    if not os.path.exists(output_basis_path):
        shutil.copy(basis_path, output_basis_path)
    with open(output_basis_path) as stream:
        basis = json.load(stream)

    options = None
    card_path = None
    if run_card.get('density_weights', False):
        # a fixed-order run has no event to reweight: the launch hides the
        # reweight_card as .reweight_card.dat (keep_cards), so read that one
        # when the card itself is not there
        for name in ['reweight_card.dat', '.reweight_card.dat']:
            if os.path.exists(pjoin(me_dir, 'Cards', name)):
                card_path = pjoin(me_dir, 'Cards', name)
                break
        if card_path:
            options = read_reweight_card(card_path)
    if options is None:
        content = '# no density options in Cards/reweight_card.dat: the ' \
                  'frame of the matrix elements (me_frame)\nACTIVE F\n'
        frame_basis = basis
        if run_card.get('density_weights', False):
            logger.info('Density matrix in the frame of the matrix elements '
                        '(me_frame%s): Cards/reweight_card.dat has no density '
                        'options.' % (', density_nrk' if
                                      run_card.get('density_nrk', False) else ''))
    else:
        if run_card.get('density_nrk', False):
            raise DensityFrameError(
                'density_nrk (run_card) and the density options of '
                'Cards/reweight_card.dat both set the frame of the density '
                'matrix: set density_nrk = False and use helicity_direction')
        splitting = proc_characteristics['splitting_types'] \
            if 'splitting_types' in proc_characteristics else ['QCD']
        radiating = radiating_pdgs(pjoin(me_dir, 'Cards', 'param_card.dat'),
                                   splitting)
        content, frame_basis, normalise = build_frame(options, basis,
                                                      radiating)
        frame = frame_basis['frame']
        frame['source'] = os.path.relpath(card_path, me_dir)
        logger.info('Density matrix in the frame of the density options of '
                    '%s, as the reweight module computes '
                    'it at LO: legs %s (pdg %s), boost_choice %s, '
                    'helicity_direction %s, axis_referential %s, '
                    'symmetrise_initial_state %s, combinations %s.'
                    % (frame['source'], frame_basis['legs'], frame_basis['pdg'],
                       frame['boost_choice'] or '[0] (lab frame)',
                       frame['helicity_direction'] or '[0]',
                       frame['axis_referential'] or '[0]',
                       frame['symmetrise_initial_state'],
                       frame_basis['combinations']))
        if normalise:
            logger.info('matrix_normalisation = True: the density weights '
                        'are unnormalised; dividing those of a bin by its '
                        'central value gives the normalised density matrix '
                        'of the reweight module, once the Re_rho_i_j and '
                        'Im_rho_i_j weights (2 Re and 2 Im of the element) '
                        'are halved, as histograms.py does.')
    for pdir in pdirs:
        with open(pjoin(pdir, 'density_frame.dat'), 'w') as stream:
            stream.write(content)
    with open(basis_path, 'w') as stream:
        json.dump(frame_basis, stream, indent=1)
    return frame_basis
