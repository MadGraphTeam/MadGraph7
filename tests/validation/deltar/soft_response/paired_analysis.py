#!/usr/bin/env python3
"""Bounded same-event comparisons of unweighted top-pair predictions.

Read the artificial positive proposal ONLY with its per-channel sidecars.
Each prediction's sign rate is estimated under its own absolute density.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import matrix, moments, write
from analyse_guarded import get_run
from analyse_histories import conditional_shift, records
from analyse_sources import observables
from pilot import pilot
from replicas import ratios

# c = 0 is a sentinel for disabled (native), never a limit of the gate.
CUTS = (0., .025, .05, .1, .2)
VIEWS = [(c, transfer) for transfer in (False, True) for c in CUTS]


def weights(export, path, data):
    """Match the actual shuffled LHE by full event digest."""
    sub = export/'SubProcesses'
    loc = {digest: index for index, digest in enumerate(records(path))}
    n = len(data['w'])
    if len(loc) != n or np.any(data['w'] <= 0.):
        raise ValueError('need distinct events from a positive proposal')
    scores = np.zeros((n, len(VIEWS)))
    for line in (sub/'nevents_unweighted').read_text().splitlines():
        filename, count, *_ = line.split()
        if not int(count):
            continue
        source = sub/filename
        ids = np.array([loc.pop(h) for h in records(source)])
        side = np.loadtxt(source.with_name('angular.weights'), ndmin=2)
        if len(ids) != int(count) or side.shape != (len(ids), len(VIEWS)+1):
            raise ValueError(f'{source}: missing scores')
        np.testing.assert_array_equal(side[:, 0], data['isorh'][ids])
        scores[ids] = side[:, 1:]
    if loc:
        raise ValueError('extra events')
    check_scores(scores)
    return scores


def check_scores(scores):
    if scores.ndim != 2 or scores.shape[1] != len(VIEWS) or not np.isfinite(scores).all():
        raise ValueError('invalid coefficients')
    u, v = np.hsplit(scores, 2)
    if (np.any(np.max(np.abs(u), axis=1) != 1.)
            or np.any(np.abs(v) > np.abs(u)+1.e-13) or np.any(u*v < 0.)):
        raise ValueError('inconsistent bounds or sign change in the transfer')


def fraction(w):
    """Negative cross section divided by absolute cross section, with influence."""
    absolute = abs(w)
    neg = np.maximum(0., -w)
    if absolute.mean() <= 0.:
        raise ValueError('no mass')
    r = neg.sum()/absolute.sum()
    return r, (neg-r*absolute)/absolute.mean()


def se(x):
    return np.std(x, axis=0, ddof=1)/np.sqrt(len(x))


def totals(w, kinds, group, bound, rel):
    baseline, ref = fraction(w[:, 0])
    rows = []
    for (c, transfer), v in zip(VIEWS, w.T, strict=True):
        z = v-w[:, 0]
        f, infl = fraction(v)
        h = kinds == 2
        masses = np.column_stack((v, abs(v), z, z*h, z*(~h)))
        means, cov = moments(masses, rel)
        audit, err = conditional_shift(masses, group, bound, rel)
        adjust, _ = conditional_shift(infl[:, None], group, bound)
        row = dict(c=c, gate_active=int(c > 0), transfer=int(transfer), n=len(v), fraction=f, fraction_error=se(infl),
                   negH=np.maximum(-v[h], 0.).sum()/abs(v).sum(),
                   negS=np.maximum(-v[~h], 0.).sum()/abs(v).sum(),
                   drop=baseline-f, drop_error=se(ref-infl),
                   downstream_saving=1-((1-2*baseline)/(1-2*f))**2,
                   clip_fraction_linear=adjust[0], clip_change_pb=audit[2],
                   clip_error_pb=err[2])
        for k, label in enumerate(('I', 'J', 'delta', 'delta_H', 'delta_S')):
            row[label], row[label+'_error'] = means[k], np.sqrt(max(cov[k, k], 0.))
        rows.append(row)
    return rows


def distributions(data, scores, group, bound, rel):
    rows = []
    for var, edges in observables('top').items():
        matrix0 = matrix(data, var, edges)
        for cumulative in ([False, True] if var in ('tt_pt', 'j1_pt', 'j2_pt') else [False]):
            y = np.cumsum(matrix0, axis=1)[:, :-1] if cumulative else matrix0
            varname = var+'_below' if cumulative else var
            base = y * scores[:, :1]
            for k, (c, transfer) in enumerate(VIEWS):
                current = y * scores[:, k:k+1]
                change = current-base
                value, cov = moments(current, rel)
                delta, dcov = moments(change, rel)
                pct, err = ratios(base, change)
                clip, cliperr = conditional_shift(change, group, bound, rel)
                for i, edge in enumerate(edges[1:] if cumulative else edges):
                    rows.append(dict(c=c, gate_active=int(c > 0), transfer=int(transfer), observable=varname,
                                     edge=edge, pb=value[i], error_pb=np.sqrt(cov[i, i]),
                                     delta_pb=delta[i], delta_error_pb=np.sqrt(dcov[i, i]),
                                     percent=pct[i], percent_error=err[i],
                                     clip_change_pb=clip[i], clip_error_pb=cliperr[i]))
    return rows


def run(work, out, events):
    case = pilot('anglepaired', events)
    data, info, group, bound, path = get_run(work, 'top', case, list(observables('top')))
    if info['n'] != events or info['V'] or info['failed'] or info['flagged']:
        raise ValueError('incomplete proposal')
    scores = weights(work/'top_anglepaired', path, data)
    rel = info['dJ']/info['J']
    w = data['w_lhe'][:, None]*scores
    rows = totals(w, data['isorh'], group, bound, rel)
    # LHE all-positive weights normalize the proposal. Only I at integration
    # is a physical cross section, and is for the native prediction.
    meta = {k: info[k] for k in ('n', 'seed', 'hash', 'I', 'dI', 'J', 'dJ', 'attempts',
                                'over_novi', 'max_ratio', 'mean_excess', 'failed', 'flagged')}
    meta.update(native_owner=1, views_before_transfer=len(CUTS), native_c_sentinel=0)
    meta['proposal_bound'] = np.max(np.abs(scores))
    meta['missing_native_mass_rows'] = np.count_nonzero(scores[:, 0] == 0.)
    meta['control_pull'] = (rows[0]['I']-info['I'])/np.hypot(info['dI'], rows[0]['I_error'])
    if abs(meta['control_pull']) > 5:
        raise ValueError('inconsistent native normalization')
    out.mkdir(parents=True, exist_ok=True)
    write(out/'pilot_proposal.csv', [meta])
    write(out/'pilot_paired_rates.csv', rows)
    write(out/'pilot_paired_bins.csv', distributions(data, scores, group, bound, rel))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--events', type=int, default=400000)
    args = parser.parse_args()
    run(args.work, args.out, args.events)
