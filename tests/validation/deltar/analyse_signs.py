#!/usr/bin/env python3
"""Attribute signs in the trace of nominal Δr samples and their Δ controls.

Each row is already selected by hit-or-miss generation. Only count rows or
dimensionless fractions. Summing the raw integrands would weight them twice.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from analyse import integration, load_table, write
from analyse_histories import audit, conditional_shift, records
from analyse_paired import transfer_drop
from replay import coefficients, number
from trace_signs import CATEGORIES, CUT_FIELDS, FIELDS

# All three benchmark Born states have no final massless QCD partons.
# This restriction is needed only for the LHE kinematics cross-check.
CASES = [(proc, tag) for tag in ('kfoldsafe', 'ksafeaudit', 'combosafe')
         for proc in ('dy', 'higgs', 'top') if (proc, tag) != ('top', 'combosafe')]
PT_EDGES = (0., .025, .05, .075, .1, .15, .2, .3)
START_RUNS = ('startdown', 'repinspect', 'startup', 'repdirect')
ANGULAR_RUNS = ('angle05', 'angle025', 'joint05', 'joint025')
DIAGNOSTIC_RUNS = ('ksafeaudit', 'guardinspect', 'symminspect', 'startdown', 'repinspect', 'startup',
                   'angle05', 'angle025')


def read_kinematics(path, born_jets=0):
    """Identify the extra light parton from the LHE only when it is unique."""
    with path.open() as src:
        for line in src:
            if line.strip() != '<event>':
                continue
            head = next(src).split()
            legs = [next(src).split() for _ in range(int(head[0]))]
            tags = []
            for line in src:
                if line.strip() == '</event>':
                    break
                if line.lstrip().startswith('#aMCatNLO'):
                    tags.append(line)
            else:
                raise ValueError('unterminated event')
            keep, cap, seen = coefficients(tags)
            kind = int(tags[0].split()[1])
            if cap or kind not in (1, 2):
                raise ValueError('unexpected LHE history')
            light = [leg for leg in legs if leg[1] == '1' and abs(int(leg[0])) in (1, 2, 3, 4, 5, 21)]
            if len(light) != born_jets + kind - 1:
                raise ValueError('light-parton multiplicity differs from the S/H tag and Born')
            gluon, ratio, costheta = False, -1., -1.
            if not born_jets and light:
                gluon = int(light[0][0]) == 21
                px, py, pz, energy = (number(x) for x in light[0][6:10])
                incoming = [leg for leg in legs if leg[1] == '-1']
                total_e = sum(number(leg[9]) for leg in incoming)
                total_pz = sum(number(leg[8]) for leg in incoming)
                pt = np.hypot(px, py)
                mass = np.sqrt((total_e-energy)**2 - (total_pz-pz)**2 - pt**2)
                pz_cm = (total_e*pz-total_pz*energy)/np.sqrt(total_e**2-total_pz**2)
                ratio, costheta = pt/mass, abs(pz_cm)/np.hypot(pt, pz_cm)
            yield number(head[2]), kind, keep, seen, gluon, ratio, costheta


def ordered(data, keys):
    """Join the channel-ordered replay to the shuffled, collected file."""
    index = {x.tobytes(): i for i, x in enumerate(data['digest'])}
    if len(index) != len(data['digest']):
        raise ValueError('duplicate channel events')
    try:
        order = np.array([index.pop(key) for key in keys], dtype=int)
    except KeyError as exc:
        raise ValueError('unknown or duplicate collected event') from exc
    if index or not len(order):
        raise ValueError('missing collected events')
    fields = FIELDS + CUT_FIELDS if 'jet_loss' in data else FIELDS
    return {name: data[name][order] for name in fields}


def check_trace(d, observed, mode, born_jets=0):
    w, kind, keep, tagged, _, ratio, angle = observed
    h, v = d['kind'] == 2, d['stream'] == 1
    if (not all(np.isfinite(x).all() for x in [*d.values(), *observed])
            or not np.isin(d['stream'], [1, 2]).all() or (h & v).any()
            or not np.isin(kind, [1, 2]).all() or not np.all(kind == d['kind'])
            or not (d['mode'] == mode).all() or np.any((ratio >= 0) != (h & (born_jets == 0)))
            or np.any((angle >= 0) != (h & (born_jets == 0))) or (angle > 1).any()
            or (w == 0).any() or not (abs(w) == abs(w[0])).all()
            or not (np.sign(w) == np.sign(d['raw'])).all()):
        raise ValueError('trace disagrees with collected unweighted events')
    if mode == 1:
        if not tagged.any() or not np.allclose(d['keep'], keep, rtol=0, atol=2e-14):
            raise ValueError('retention differs from diagnostic DR1 coefficients')
    elif tagged.any() or (d['keep'] <= 0).any():
        raise ValueError('unexpected zero retention or tag in direct output')
    shares = np.array([d[key] for key in CATEGORIES])
    if ((shares < -1e-12).any() or (shares > 1+1e-12).any() or (d['virtual'] != v).any()
            or np.max(abs(shares.sum(axis=0)-1)) > 1e-11
            or np.max(abs(1-d['keep']-d['moved'])) > 1e-11):
        raise ValueError('inconsistent transfer budget')
    total, size = np.zeros_like(w), np.zeros_like(w)
    for i in range(1, 16):
        x = d[f'w{i}']
        allowed = h if i in (1, 8, 9, 10, 13) else v if i == 14 else (
            ~(h | v) if i in (2, 3, 4, 5, 6, 11, 12, 15) else False)
        if np.any((x != 0) & np.logical_not(allowed)):
            raise ValueError(f'wrong group for type {i}')
        total += x
        size += abs(x)
    # The Fortran observer also tests the original summation order exactly.
    if np.any(abs(total-d['raw']) > 1e-10*size):
        raise ValueError('group members do not reproduce selected weight')


def origins(proc, tag, d, obs):
    """Classify negative rows by strict sign tests on fixed, signed subtotals."""
    neg, h, v = d['raw'] < 0, d['kind'] == 2, d['stream'] == 1
    hn, sn = neg & h, neg & ~(h | v)
    r, m = d['w1'], d['w13']
    g = d['w8'] + d['w9'] + d['w10']
    initial = d['isr_real'] + d['isr_g'] + d['isr_mc']
    final = (r-d['isr_real']) + (g-d['isr_g']) + (m-d['isr_mc'])
    # Keep the entire grouped real contribution on each comparison.
    # The tests can overlap. Exclude rows without a positive real
    # contribution, in particular the generation-cut losses in DY+jet.
    active = hn & (r > 0)
    init_sub = d['isr_g'] + d['isr_mc']
    init_excess = r + init_sub < 0
    final_excess = r + (g + m - init_sub) < 0
    ratios = -d['raw'][hn & (r > 0)] / r[hn & (r > 0)]
    born = d['w2'] + d['w3'] + d['w15']
    diagonal = d['raw'] - born - d['offdiag']
    _, _, _, _, gluon, ratio, angle = obs
    low = h & (ratio >= 0) & (ratio < .1)
    # A zero-Delta history can have no rows. In that case we cannot
    # reconstruct even a fixed-point comparison without its damping.
    supported = hn & (d['censored'] == 0)
    reliable = supported & (abs(d['flat']) > 1e-10*d['flat_size'])
    count = np.count_nonzero
    return dict(process=proc, run=tag, mode=int(d['mode'][0]), n=len(neg),
                neg=count(neg), H=count(h), negH=count(hn), negS=count(neg & ~h),
                V=count(v), negV=count(v & neg), negOrdinaryS=count(sn),
                h_R_positive=count(hn & (r > 0)), h_M_negative=count(hn & (m < 0)),
                h_RM_negative=count(hn & (r+m < 0)), h_RG_negative=count(hn & (r+g < 0)),
                h_initial_negative=count(active & (initial < 0)),
                h_final_negative=count(active & (final < 0)),
                h_both_negative=count(active & (initial < 0) & (final < 0)),
                h_initial_excess=count(active & init_excess), h_final_excess=count(active & final_excess),
                h_either_alone=count(active & init_excess & final_excess),
                h_combined_only=count(active & ~init_excess & ~final_excess),
                median_H_deficit_over_R=np.median(ratios) if ratios.size else '',
                h_zero_delta=count(hn & ~supported), h_flat_tiny=count(supported & ~reliable),
                h_flat_negative=count(reliable & (d['flat'] < 0)),
                h_flat_positive=count(reliable & (d['flat'] > 0)),
                h_gluon=count(hn & (gluon == 1)), h_near_beam=count(hn & (angle > .9)),
                all_h_near_beam=count(h & (angle > .9)),
                H_low=count(low), negH_low=count(low & neg),
                H_low_gluon=count(low & (gluon == 1)), negH_low_gluon=count(low & neg & (gluon == 1)),
                s_born_sum_positive=count(sn & (born > 0)),
                s_diagonal_rad_negative=count(sn & (diagonal < 0)),
                s_changed_rad_negative=count(sn & (d['offdiag'] < 0)),
                s_without_diagonal_rad_nonnegative=count(sn & (born+d['offdiag'] >= 0)),
                s_mixed_folds=count(sn & (d['min_fold'] < 0) & (d['max_fold'] > 0)),
                s_without_changed_nonnegative=count(sn & (d['raw']-d['offdiag'] >= 0)),
                s_without_remnant_nonnegative=count(sn & (d['raw']-d['remnant'] >= 0)),
                s_without_changed_remnant_nonnegative=count(sn & (d['raw']-d['changed_remnant'] >= 0)),
                s_without_changed_rest_nonnegative=count(sn & (d['raw']-d['offdiag']+d['changed_remnant'] >= 0)))


def pure_jet_loss(d):
    """Only jet-cut counterterms remain, with no passing real or other loss."""
    return ((d['abs_jet_loss'] > 0) & (d['abs_real_only'] == 0) &
            (d['abs_both_pass'] == 0) & (d['abs_born_only'] == d['abs_jet_loss']))


def composition(proc, tag, d):
    """Disjoint sign tests within the two nonvirtual classes.

    Each H comparison uses the whole grouped real. For S retain the entire
    n-body subtotal and ask which radiation subtotal can reverse its sign.
    A history split is a diagnostic of the matching calculation.
    """
    neg, hard, virtual = d['raw'] < 0, d['kind'] == 2, d['stream'] == 1
    hn, sn = neg & hard, neg & ~(hard | virtual)
    nbody = d['w2'] + d['w3'] + d['w15']
    rad = d['raw'] - nbody
    n = np.count_nonzero
    # Check the generator's jet-cut decision before assigning signs to
    # histories. This avoids identifying a missing real term as excess
    # radiation from both the incoming and outgoing partons.
    cut = np.zeros_like(hn)
    if proc == 'jet':
        a = d['abs_born_only'] + d['abs_real_only'] + d['abs_both_pass']
        subtotal = d['born_only'] + d['real_only'] + d['both_pass']
        tolerance = 1e-10*(a+abs(nbody)+abs(d['raw']))
        if (np.any(abs(subtotal - np.where(virtual, 0., rad)) > tolerance)
                or np.any(d['abs_jet_loss'] - d['abs_born_only'] > tolerance)
                or np.any(d['real_when_cut'] != 0)):
            raise ValueError('cut decisions do not reconstruct the radiation contributions')
        cut = pure_jet_loss(d)
    real = d['w1']
    initial_sub = d['isr_g'] + d['isr_mc']
    final_sub = d['w8'] + d['w9'] + d['w10'] + d['w13'] - initial_sub
    use = hn & ~cut & (real > 0)
    isr, fsr = real + initial_sub < 0, real + final_sub < 0
    pos = sn & (nbody > 0)
    changed = nbody + d['offdiag'] < 0
    diagonal = d['raw'] - d['offdiag'] < 0
    h_parts = dict(h_jet_cut=n(hn & cut), h_other_nonpositive_real=n(hn & ~cut & (real <= 0)),
                   h_initial_only=n(use & isr & ~fsr), h_final_only=n(use & ~isr & fsr),
                   h_either=n(use & isr & fsr), h_needs_both=n(use & ~isr & ~fsr))
    s_parts = dict(s_nonpositive_nbody=n(sn & (nbody <= 0)),
                   s_changed_only=n(pos & changed & ~diagonal),
                   s_diagonal_only=n(pos & ~changed & diagonal),
                   s_either=n(pos & changed & diagonal), s_needs_both=n(pos & ~changed & ~diagonal))
    if sum(h_parts.values()) != n(hn) or sum(s_parts.values()) != n(sn):
        raise ValueError('incomplete sign classification')
    return dict(process=proc, run=tag, n=len(neg), neg=n(neg), negV=n(neg & virtual),
                **h_parts, **s_parts)


def jet_migration(tag, d):
    """Overlap diagnostics. No term is removed from generation."""
    neg, h, s = d['raw'] < 0, d['kind'] == 2, (d['kind'] == 1) & (d['stream'] != 1)
    jet, ordinary = d['abs_jet_loss'] > 0, d['abs_real_only'] + d['abs_both_pass'] > 0
    pivot = d['raw'] - d['jet_loss'] >= 0
    for label, mask in [('H', h), ('S', s)]:
        affected = mask & jet & neg
        yield dict(process='jet', run=tag, group=label, n=mask.sum(), neg=(mask & neg).sum(),
                   any_failed_jet=(mask & jet).sum(), neg_failed_jet=affected.sum(),
                   neg_mixed=(affected & ordinary).sum(),
                   neg_pivotal=(affected & pivot).sum() if label == 'S' else '',
                   neg_no_real=(affected & (d['w1'] == 0)).sum() if label == 'H' else '',
                   mean_no_opposite=d['no_opposite'][affected].mean()
                   if d['mode'][0] == 1 and affected.any() else '',
                   mean_moved=d['moved'][affected].mean()
                   if d['mode'][0] == 1 and affected.any() else '')


def hard_shares(proc, tag, d, symmetric=False, *, damped=True):
    """Resolve the overlap of the two suppressions on each negative H row.

    For allocated fraction B, profile D and mark P, only B D P moves.
    Divide the unmarked remainder B(1-P) between D and 1-D. The same
    identity holds for S only before summing its different partners.
    """
    h = (d['raw'] < 0) & (d['kind'] == 2)
    if not h.any():
        return []
    u = d['unmarked'][h]
    damping = d['damping'][h]
    moved = d['moved'][h]
    q = d['start'][h]
    profile = np.minimum(1., d['kt'][h] / np.where(q > 0, q, 1.))
    if not damped:
        profile = np.ones_like(profile)
        if np.any(abs(damping) > 1.e-12):
            raise ValueError('a disabled profile should have zero damping loss')
    elif symmetric:
        profile = 2*profile/(1+profile)
    if np.any((q <= 0) & (u + damping + moved > 1e-11)):
        raise ValueError('missing start on allocated event')
    unallocated = sum(d[key][h] for key in ('unsupported', 'no_opposite', 'above_start',
                                             'capacity', 'retry'))
    pieces = np.stack([unallocated, u*profile, u*(1-profile), damping, moved])
    if not np.allclose(pieces.sum(0), 1, rtol=0, atol=1e-11):
        raise ValueError('hard shares do not sum to unity')
    keys = ('unallocated', 'unmarked_only', 'both', 'damping_only', 'moved')
    keep = d['keep'][h]
    if d['mode'][0] == 1:
        yield dict(process=proc, run=tag, measure='before', n=len(keep),
                   **dict(zip(keys, pieces.mean(1))))
        # Predicted distribution of shares *among survivors* under Δr.
        remaining = pieces[:-1].sum(1)/keep.sum()
    else:
        # Direct unweighted rows already follow the reduced measure.
        remaining = (pieces[:-1]/keep).mean(1)
    yield dict(process=proc, run=tag, measure='after', n=len(keep),
               **dict(zip(keys, [*remaining, ''])))


def attribution(proc, tag, d):
    """On mode 1, apportion a unit per negative Δ event, then renormalize."""
    neg, h, v = d['raw'] < 0, d['kind'] == 2, d['stream'] == 1
    if (d['mode'] != 1).any():
        raise ValueError('a pre-transfer budget requires mode 1')
    drop, error = transfer_drop(neg.astype(float), d['keep'])
    for name, mask in [('all', neg), ('H', neg & h), ('S', neg & ~(h | v)), ('V', neg & v)]:
        shares = {key: d[key][mask].sum() for key in CATEGORIES}
        yield dict(process=proc, run=tag, group=name, n=np.count_nonzero(mask),
                   **shares, retained=d['keep'][mask].sum(), total_abs=d['keep'].sum(),
                   fraction_before=mask.mean(), fraction_after=d['keep'][mask].sum()/d['keep'].sum(),
                   drop=drop if name == 'all' else '', drop_error=error if name == 'all' else '')


def bins(proc, tag, obs):
    w, kind, _, _, gluon, x, _ = obs
    for lo, hi in zip(PT_EDGES, (*PT_EDGES[1:], np.inf)):
        for label, group in [('all', kind == 2), ('gluon', gluon == 1), ('quark', gluon == 0)]:
            mask = group & (kind == 2) & (x >= lo) & (x < hi)
            yield dict(process=proc, run=tag, channel=label, low=lo, high=hi,
                       H=mask.sum(), negH=(mask & (w < 0)).sum())


def read_run(trace, folder, proc, tag, mode, *, profile=None, damped=True):
    """Verify the event join and signed decomposition before any selection."""
    path = folder / f'{proc}_{tag}.lhe'
    with np.load(trace) as data:
        fingerprint = sha256(data['digest'].tobytes()).hexdigest()
        d = ordered(data, records(path))
    # With an extra Born jet both light legs are possible radiators. Keep
    # the exact history sums, and leave single-parton LHE diagnostics blank.
    born_jets = int(proc == 'jet')
    obs = np.array(list(read_kinematics(path, born_jets))).T
    check_trace(d, obs, mode, born_jets)
    csv = load_table(path.with_suffix('.csv'), ['ievt', 'isorh', 'w_lhe'])
    summary = path.with_suffix('.summary.txt').read_text()
    if (not np.array_equal(csv['ievt'], np.arange(len(obs[0])))
            or not np.array_equal(csv['isorh'], obs[1]) or not np.array_equal(csv['w_lhe'], obs[0])
            or f'deltar_mode={mode}' not in summary or f'deltar_damping={damped}' not in summary):
        raise ValueError(f'{path}: inconsistent hard and shower files')
    if profile is not None and (
            'deltar_guard=True' not in summary or f'deltar_profile={profile}' not in summary):
        raise ValueError('incorrect profile or disabled heavy-branch protection')
    return d, obs, fingerprint, summary


def regions(proc, tag, d, jets):
    """Condition the sign partition on the measured leading jet, never the Born cut."""
    n, pt = jets['nj'], jets['j1_pt']
    if (len(n) != len(d['raw']) or np.any(jets['status'] != 0) or not np.isfinite(n).all()
            or np.any((n < 0) | (n != np.floor(n))) or not np.array_equal(np.isnan(pt), n == 0)
            or not np.isfinite(pt[n > 0]).all() or (pt[n > 0] < 10).any()):
        raise ValueError('missing or inconsistent jets in output shower')
    masks = {'all': np.ones(len(n), dtype=bool), 'no_jet': n == 0,
             '10_30': (n > 0) & (pt < 30), '30_50': (pt >= 30) & (pt < 50),
             '50_inf': pt >= 50, '30_inf': pt >= 30}
    for label, mask in masks.items():
        selected = {key: values[mask] for key, values in d.items()}
        result = composition(proc, tag, selected)
        s = (selected['kind'] == 1) & (selected['stream'] != 1) & (selected['raw'] < 0.)
        pivotal = np.zeros_like(s)
        if proc == 'jet':
            pivotal = (s & (selected['abs_jet_loss'] > 0.)
                       & (selected['raw']-selected['jet_loss'] >= 0.))
        yield dict(**result, region=label, negH=np.count_nonzero(
                   (selected['kind'] == 2) & (selected['raw'] < 0.)),
                   negOrdinaryS=s.sum(), pivotalS=pivotal.sum())


def sign_audit(proc, tag, d, strata, ratios):
    """Estimate missed sign fractions from accepted events at fixed stratum counts.

    This checks sensitivity to sampled overflows. It cannot detect unsampled
    tails. The all-proposal study in analyse_proposals.py is more precise.
    """
    negative = d['raw'] < 0
    hard, residual = d['kind'] == 2, d['stream'] == 1
    masks = dict(all=negative, H=negative & hard,
                 ordinary_S=negative & ~(hard | residual), V=negative & residual)
    if not np.array_equal(sum(m.astype(int) for m in list(masks.values())[1:]), negative):
        raise ValueError('negative signs must have exactly one stream and event class')
    if proc == 'jet':
        masks['jet_cut_H'] = masks['H'] & pure_jet_loss(d)
        masks['pivotal_S'] = masks['ordinary_S'] & (d['abs_jet_loss'] > 0.) & (
            d['raw']-d['jet_loss'] >= 0.)
    values = np.column_stack(list(masks.values())).astype(float)
    diff, err = conditional_shift(values, strata, ratios)
    if not np.isclose(diff[1:4].sum(), diff[0], atol=1e-14, rtol=1e-12):
        raise ValueError('conditional sign sum failed')
    for (name, mask), shift, se in zip(masks.items(), diff, err, strict=True):
        yield dict(process=proc, run=tag, part=name, n=len(mask), negative=int(mask.sum()),
                   over=int((ratios > 1).sum()), over_in_part=int((mask & (ratios > 1)).sum()),
                   mean_excess=ratios.mean()-1., max_ratio=ratios.max(),
                   fraction=mask.mean(), estimate=mask.mean()+shift, shift=shift, shift_error=se)


def study(trace, folder, proc, tag, regional=None, audits=None):
    mode = 1 if tag in DIAGNOSTIC_RUNS else 2
    symmetric = tag in ('symmetric', 'symminspect', 'distributedrun', *START_RUNS, *ANGULAR_RUNS)
    guarded = symmetric or tag in ('guarded', 'guardinspect')
    damped = tag != 'kfold'
    d, obs, fingerprint, summary = read_run(trace, folder, proc, tag, mode,
                                             profile=int(symmetric) if guarded else None,
                                             damped=damped)
    if not damped and 'deltar_guard=False' not in summary:
        raise ValueError('undamped control must reproduce the original unguarded run')
    if regional is not None:
        if 'jets = anti-kT R=0.4 pTmin=10 |y|<5\n' not in summary:
            raise ValueError('unexpected output jet definition')
        jets = load_table(folder / f'{proc}_{tag}.csv', ['status', 'nj', 'j1_pt'])
        regional.extend(regions(proc, tag, d, jets))
    if audits is not None:
        export = folder.parent/(proc if tag == 'kfold' else f'{proc}_{tag}')
        info = integration(export/'Events'/tag)
        info['n'] = len(d['raw'])
        group, excess, vn = audit(export, folder/f'{proc}_{tag}.lhe', info,
                                  np.count_nonzero(d['stream'] == 1), with_stream=True)
        if not np.array_equal(vn, d['stream']):
            raise ValueError('stream mismatch between the trace and mint_audit.dat')
        audits.extend(sign_audit(proc, tag, d, group, excess))
    result = origins(proc, tag, d, obs)
    born_jets = proc == 'jet'
    if born_jets:
        for key in ('h_gluon', 'h_near_beam', 'all_h_near_beam', 'H_low', 'negH_low',
                    'H_low_gluon', 'negH_low_gluon'):
            result[key] = ''
    result['lhe_fnv1a64'] = re.search(r'lhe_fnv1a64 = (\w+)', summary)[1]
    result['channel_fingerprint'] = fingerprint
    budget = list(attribution(proc, tag, d)) if mode == 1 else []
    spectrum = [] if born_jets else list(bins(proc, tag, obs))
    cuts = list(jet_migration(tag, d)) if born_jets else []
    hard = list(hard_shares(proc, tag, d, symmetric, damped=damped))
    return result, spectrum, budget, hard, composition(proc, tag, d), cuts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, help='PROC_RUN/trace.npz from trace_signs.py')
    parser.add_argument('sources', type=Path, help='observables directory of kfoldsafe and combosafe')
    parser.add_argument('controls', type=Path, help='observables directory of ksafeaudit')
    parser.add_argument('out', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--guarded', action='store_true', help='trace the new guarded profiles')
    group.add_argument('--undamped', type=Path, metavar='ORIGINAL',
                       help='compare regenerated kfold events with the archived observables directory')
    group.add_argument('--combined', action='store_true',
                       help='trace the distributedrun samples with the loop in S and Born spreading')
    group.add_argument('--start', action='store_true',
                       help='trace top-pair confirmation and matching-scale samples')
    group.add_argument('--angular', action='store_const', const='pilot',
                       help='private top-pair pilots with fixed scale probabilities')
    group.add_argument('--angular-repeat', dest='angular', action='store_const', const='repeat',
                       help='two independent direct samples from the angular repeat')
    group.add_argument('--jet-confirm', action='store_true',
                       help='new DY+jet confirmation samples, larger ordinary bound')
    parser.add_argument('--include-jet', action='store_true', help='include the guarded DY+jet sample')
    parser.add_argument('--audit', action='store_true',
                        help='also check the mint_audit.dat files in the sibling exports')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, spectra, budgets, partners, composition_rows, cut_rows = [], [], [], [], [], []
    regional, audits = [], []
    cases = CASES
    if args.include_jet and not args.guarded:
        parser.error('--include-jet requires --guarded')
    if args.angular:
        tags = ANGULAR_RUNS if args.angular == 'pilot' else ('angle05', 'joint025')
        cases = [('top', tag) for tag in tags]
    elif args.jet_confirm:
        cases = [('jet', tag) for tag in ('repinspect', 'repdirect')]
    elif args.start:
        cases = [('top', tag) for tag in START_RUNS]
    elif args.combined:
        cases = [(proc, 'distributedrun') for proc in ('dy', 'higgs', 'top', 'jet')]
    elif args.guarded:
        processes = ['dy', 'higgs', 'top'] + (['jet'] if args.include_jet else [])
        cases = [(proc, tag) for tag in ('guarded', 'symmetric', 'guardinspect', 'symminspect')
                 for proc in processes]
    elif args.undamped:
        cases = [(proc, 'kfold') for proc in ('dy', 'higgs', 'top')]
    with_regions = (args.guarded or args.combined or args.undamped or args.start
                    or args.angular or args.jet_confirm)
    for proc, tag in cases:
        prefix = args.traces / f'{proc}_{tag}'
        folder = args.controls if tag in DIAGNOSTIC_RUNS else args.sources
        if args.undamped:
            # Initial archives lack the two new flags in the shower summary.
            # Require the same ordered LHE payload before using the new headers.
            from analyse_profiles import inspect_match
            filename = f'{proc}_{tag}.lhe'
            inspect_match(args.undamped/filename, folder/filename)
        row, hist, shares, hard, classes, cuts = study(
            prefix/'trace.npz', folder, proc, tag,
            regional if with_regions else None,
            audits if args.audit else None)
        if (args.combined or args.start or args.angular or args.jet_confirm) and row['V']:
            raise ValueError('expected the virtual in S, found a separate stream')
        rows.append(row)
        spectra.extend(hist)
        budgets.extend(shares)
        partners.extend(hard)
        composition_rows.append(classes)
        cut_rows.extend(cuts)
        print(proc, tag, row['negH'], row['negOrdinaryS'], row['negV'])
    write(args.out/'origins.csv', rows)
    # A jet-only study has two final partons in H. The single-emission
    # kinematic histograms are undefined for that sample.
    if spectra:
        write(args.out/'sign_kinematics.csv', spectra)
    if budgets:
        write(args.out/'sign_budget.csv', budgets)
    write(args.out/'hard_shares.csv', partners)
    write(args.out/'composition.csv', composition_rows)
    if cut_rows:
        write(args.out/'migration.csv', cut_rows)
    if regional:
        write(args.out/'regions.csv', regional)
    if audits:
        write(args.out/'sign_audit.csv', audits)


if __name__ == '__main__':
    main()
