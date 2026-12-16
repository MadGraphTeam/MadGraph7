#!/usr/bin/env python3
"""A bounded conditional retry using the selected row's Born term.

No fitted coefficients. A second ordinary shower supplies the outcome
on a retry. Both ordered shower pairs in the common proposal contribute
to the conditional expectation. Direct runs also make a literal choice.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import moments, write
from analyse_guarded import get_run
from analyse_signs import read_run
from analyse_sources import compare, observables
from analyse_veto import CUTOFF, VARIABLES, first_probability, hist, shower
from balance import SEEDS, prepare_shaped
from born_share import NAME, read_scores
from paired_analysis import VIEWS
from pilot import pilot
from replicas import ratios
from restart import change, checks, profile_factors


def born_share(born, signed, is_s):
    """Never debit a nonpositive row. Return zero on absent support."""
    if not np.isfinite(born).all() or not np.isfinite(signed).all():
        raise ValueError('nonfinite row')
    if np.any(born[~is_s] != 0.):
        raise ValueError('unexpected Born term in a hard row')
    use = is_s & (signed > 0.) & (born > 0.)
    # Form min(B,S)/S without constructing a potentially very large ratio.
    share = np.divide(np.minimum(born, signed), signed, where=use,
                      out=np.zeros_like(signed, dtype=float))
    if np.any((share < 0.) | (share > 1.)):
        raise ValueError('invalid fraction')
    return share


def probability(log, c):
    soft, coupling = profile_factors(log)
    result = first_probability(log, c)*soft*coupling
    if np.any(~np.isfinite(result) | (result < 0.) | (result > 1.)
              | ((log['isorh'] == 2) & (result > 0.))):
        raise ValueError('invalid base probability')
    return result


def realised(p, u):
    if np.any(~np.isfinite(p) | (p < 0.) | (p > 1.)):
        raise ValueError('invalid retry probability')
    if np.any((p > 0.) & (~np.isfinite(u) | (u < 0.) | (u >= 1.))):
        raise ValueError('missing first candidate')
    return (p > 0.) & (u < p)


def direct(work, traces, checked, case_name, c):
    case = pilot(case_name)
    second, meta, _, _, _ = get_run(work, 'top', case, VARIABLES)
    if meta['n'] != 200000 or meta['V'] or case.seed+22000 == SEEDS[case_name]:
        raise ValueError('wrong direct sample or dependent shower streams')
    d, _, digest, _ = read_run(traces/('top_'+case_name)/'trace.npz',
                               work/'observables', 'top', case_name, case.mode, profile=1)
    first = shower(checked/('ref_'+case_name), second, meta, SEEDS[case_name])
    log, _ = checks(checked/('ref_'+case_name), first, 0., 2, False, shaped=True)
    row = d['raw'].copy()
    if case.mode == 2:
        row *= d['keep']
    np.testing.assert_array_equal(np.sign(row), np.sign(first['w']))
    np.testing.assert_array_equal(np.sign(first['w']), np.sign(second['w']))
    s = first['isorh'] == 1
    r = born_share(d['w2'], row, s)
    p = probability(log, c)*r
    take = realised(p, log['u1'])
    if np.any(take & (~s | (row <= 0.))):
        raise ValueError('unexpected retry')
    std = np.sqrt(np.sum(p*(1.-p)))
    summary = dict(sample=case_name, digest=digest, c=c, transfer=int(case.mode == 2),
                   n=len(p), neg=(row < 0.).sum(), n_s=s.sum(), neg_s=(s & (row < 0.)).sum(),
                   above=(s & (row > 0.) & (d['w2'] > row)).sum(),
                   mean_share=r[s].mean(), maximum=p.max(), expected=p.sum(),
                   retries=take.sum(), pull=(take.sum()-p.sum())/std)
    return first, second, p, take, meta['dJ']/meta['J'], summary


def direct_moments(pair, field, edges):
    first, second, p, take, rel, _ = pair
    x, y = (hist(d, field, edges) for d in (first, second))
    choose = np.where(take[:, None], y, x)
    np.testing.assert_allclose(choose.sum(axis=1), x.sum(axis=1), rtol=1.e-14)
    delta = (y-x)*p[:, None]
    return {'full': moments(choose, rel), 'retry': moments(choose-x, rel),
            'conditional_retry': moments(delta, rel)}


def changes(label, field, edges, a, b, pa, pb, native, same, target, rel):
    x, y = (hist(d, field, edges) for d in (a, b))
    avg, unit = change(x, y, pa, pb)
    base = avg*native[:, None]
    control = avg*same[:, None]
    hard = avg*target[:, None]
    delta = unit*target[:, None]
    final = hard+delta
    np.testing.assert_allclose(delta.sum(axis=1), 0., atol=2.e-12)
    stats = {tag: ratios(ref, obs-ref) for tag, ref, obs in (
        ('total', base, final), ('versus_same', control, final), ('hard_total', base, hard),
        ('hard_versus_same', control, hard), ('retry_only', hard, final))}
    result = []
    for i, edge in enumerate(edges):
        row = dict(**label, variable=field, edge=edge, reference_pb=base[:, i].mean(),
                   same_pb=control[:, i].mean(), prediction_pb=final[:, i].mean())
        for tag, (vals, err) in stats.items():
            row[tag+'_pct'], row[tag+'_err'] = vals[i], err[i]
        result.append(row)
    return result, moments(final, rel), moments(delta, rel)


def run(work, traces, scratch, checked, out, direct_only=False):
    out.mkdir(exist_ok=True, parents=True)
    bins, rates, audit, control = [], [], [], []
    if not direct_only:
        inputs, logs = prepare_shaped(work, checked.parent/'showers', checked)
        a, b, info, _, _, scores, _, _ = inputs
        rel = info['dJ']/info['J']
        path = work/'observables'/(NAME+'.lhe')
        born = read_scores(work, scratch, path, a, scores)
        s = a['isorh'] == 1
    for key, c in CUTOFF.items():
        for t, stem in enumerate(('angle', 'joint')):
            case = stem+key
            pair = direct(work, traces, checked, case, c)
            audit.append(pair[-1])
            print('checked', case, pair[-1]['retries'], 'retries', flush=True)
            if direct_only:
                continue
            label = dict(c=c, transfer=t)
            score = scores[:, VIEWS.index((c, bool(t)))]
            same = scores[:, VIEWS.index((0., bool(t)))]
            r = born_share(born, score, s)
            p1, p2 = (probability(log, c) for log in logs)
            pa, pb = p1*r, p2*r
            w = a['w']*score
            mass = .5*(pa+pb)*w
            change_h = a['w']*(score-same)*(~s)
            z = .5*(p1+p2)
            m, cov = moments(np.column_stack((mass, change_h, mass-change_h,
                                              z*a['w']*born)), rel)
            # All percentages describe separately unweighted model events.
            cap = s & (score > 0.) & (born > score)
            rates.append(dict(**label, retry_pb=m[0], retry_err=np.sqrt(cov[0, 0]),
                              angle_h_pb=m[1], angle_h_err=np.sqrt(cov[1, 1]),
                              gap_pb=m[2], gap_err=np.sqrt(cov[2, 2]),
                              born_unbounded_pb=m[3], max_p=max(pa.max(), pb.max()),
                              mean_share=np.dot(abs(w), r)/abs(w[s]).sum(),
                              fraction=mass.sum()/abs(w).sum(),
                              capped_s=abs(w[cap]).sum()/abs(w[s]).sum(),
                              nonpositive_s=abs(w[s & (w <= 0.)]).sum()/abs(w[s]).sum()))
            for name, edges in {**observables('top'), 'central': [0, 1]}.items():
                rows, full, delta = changes(label, name, edges, a, b, pa, pb, scores[:, 0],
                                            same, score, rel)
                bins.extend(rows)
                for kind, actual in direct_moments(pair, name, edges).items():
                    stat = compare(actual, full if kind == 'full' else delta)
                    control.append(dict(**label, test=kind, variable=name, **stat))
    write(out/'local_direct.csv', audit)
    if not direct_only:
        write(out/'local_rates.csv', rates)
        write(out/'local_bins.csv', bins)
        write(out/'local_checks.csv', control)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('work', 'traces', 'scratch', 'checked', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--direct-only', action='store_true')
    args = parser.parse_args()
    run(args.work, args.traces, args.scratch, args.checked, args.out, args.direct_only)
