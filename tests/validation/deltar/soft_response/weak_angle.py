#!/usr/bin/env python3
"""Count the extra power of the angular correction against a first-order control.

See weak_criteria.md. Never treat the positive envelope as a prediction.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import write
from analyse_guarded import get_run
from joint_scan.fits import linear
from joint_scan.response import check_couplings, ratio
from paired_analysis import weights
from pilot import weak_case, WEAK_LEVELS

# Indices in the special angular.weights used for this test. The last
# model in each group replaces the radiator by 1 instead of using c=0.2.
MODELS = {'c025': 1, 'c05': 2, 'c10': 3, 'first': 4, 'delta_r': 5,
          'c05_delta_r': 7}


def fit_power(x, y, err, expected):
    """Keep the same linear correction and point set for both hypotheses."""
    x, y, err = map(np.asarray, (x, y, err))
    if np.any(x <= 0) or len(x) < 3:
        raise ValueError('need at least three positive levels')
    result = dict(p=expected, n=len(x), ndf=len(x)-2, same_sign=int(np.all(y*y[0] > 0)))
    for p, key in ((expected, ''), (1 if expected in (0, 2) else 2, 'other_')):
        a, b, da, db, cost = linear(x, y/x**p, err/x**p)
        result.update({key+k: v for k, v in
                       dict(power=p, A=a, A_error=da, B=b, B_error=db,
                            chi2=cost, p_value=chi2.sf(cost, len(x)-2)).items()})
    return result


def measurements(scores, data, lam, correction):
    vals = scores[:, 0]
    masks = {'inclusive': np.ones(len(vals), bool), 'H': data['isorh'] == 2,
             'S': data['isorh'] == 1, 'pt30': data['tt_pt'] >= 30.,
             'jet30': data['j1_pt'] >= 30.}
    for name, mask in masks.items():
        changes = {k: (scores[:, i]-vals)*mask for k, i in MODELS.items()}
        for k, diff in changes.items():
            value, se = ratio(diff, vals)
            clip, _ = ratio(diff*correction, vals*correction)
            yield dict(observable=name, model=k, change=value, error=se,
                       clip_shift=clip-value, nonzero=np.count_nonzero(diff),
                       denom_significance='')
        if name == 'inclusive':
            continue
        a, b = changes['c05'], changes['first']
        # Use the common draws to estimate the ratio and its error.
        value, se = ratio(a, lam*b)
        clip, _ = ratio(a*correction, lam*b*correction)
        yield dict(observable=name, model='c05_over_first_over_lam',
                   change=value, error=se, clip_shift=clip-value,
                   nonzero=np.count_nonzero(b),
                   denom_significance=abs(b.mean())/b.std(ddof=1)*np.sqrt(len(b)))


def observe(work, level, n):
    case = weak_case(level, n)
    lam = 2.**(-level)
    key = 'top_'+case.name
    export = work/key
    alpha = .118*lam
    source = (export/'SubProcesses'/'fks_singular.f').read_text()
    if ('w(nmodel)=1d0-loss*x**2/(x**2+cuts(3)**2)' not in source
            or f'alpha={alpha:.16f}d0' not in source):
        raise ValueError(f'wrong angular coupling or positive control for {key}')
    data, info, group, bound, path = get_run(work, 'top', case, ['tt_pt', 'j1_pt'])
    if info['n'] != n or info['V'] or info['failed'] or info['flagged']:
        raise ValueError(f'incomplete proposal {key}')
    _, rejected = check_couplings(work/'observables'/key, export/'Events'/case.name,
                                  case, alpha, n, 1)
    scores = weights(export, path, data)
    audit = bound.copy()
    for g in np.unique(group):
        audit[group == g] /= audit[group == g].mean()
    meta = dict(level=level, lam=lam, alpha=alpha, seed=case.seed, n=n, hash=info['hash'],
                I=info['I'], dI=info['dI'], envelope=info['J'], attempts=info['attempts'],
                overshoots=info['over_novi'], mean_excess=info['mean_excess'],
                max_ratio=info['max_ratio'], rejected=sum(rejected),
                max_score=np.abs(scores).max(), avg_sign=scores[:, 0].mean())
    if not np.allclose(data['w_lhe'], info['J'], rtol=1e-6):
        raise ValueError('need constant proposal normalization')
    rows = [dict(level=level, lam=lam, **r) for r in measurements(scores, data, lam, audit)]
    return meta, rows


def fit(rows):
    """Fit the named weak window with both end-point omissions as checks."""
    for model in (*MODELS, 'c05_over_first_over_lam'):
        expected = 0 if model.endswith('_lam') else 1 if model == 'first' else 2
        for obs in ('H', 'S', 'pt30', 'jet30'):
            series = [r for r in rows if r['observable'] == obs and r['model'] == model]
            for lo, hi in [(4, 8), (4, 7), (5, 8)]:
                window = [r for r in series if lo <= r['level'] <= hi]
                if len(window) != hi-lo+1:
                    raise ValueError('missing or duplicate levels')
                x, y, err = (np.array([r[k] for r in window]) for k in ('lam', 'change', 'error'))
                yield dict(model=model, observable=obs, start=lo, end=hi,
                           **fit_power(x, y, err, expected))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--levels', type=int, nargs='+', choices=WEAK_LEVELS, default=WEAK_LEVELS)
    parser.add_argument('--events', type=int, default=100000)
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels):
        parser.error('duplicate levels')
    info, rows = [], []
    for k in sorted(args.levels):
        sample, data = observe(args.work, k, args.events)
        info.append(sample)
        rows.extend(data)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out/'angular_weak_samples.csv', info)
    write(args.out/'angular_weak_response.csv', rows)
    if set(range(4, 9)) <= set(args.levels):
        write(args.out/'angular_weak_fits.csv', list(fit(rows)))


if __name__ == '__main__':
    main()
