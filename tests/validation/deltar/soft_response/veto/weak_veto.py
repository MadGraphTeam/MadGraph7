#!/usr/bin/env python3
"""Supplement the hard angular weak scan with conditional S-shower changes."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import write
from analyse_repeats import read_replay, repeat_scores
from analyse_guarded import get_run
from analyse_veto import CUTOFF, LEDGER, equal_untouched, first_probability, ledger, shower
from restart import change
from joint_scan.response import check_couplings, ratio
from paired_analysis import VIEWS, weights
from pilot import weak_case, WEAK_LEVELS
from weak_angle import fit_power


def observe(work, showers, level, n, rates, repeats=None):
    case = weak_case(level, n)
    lam = 2.**(-level)
    alpha = .118*lam
    fields = ['tt_pt', 'j1_pt']
    key = 'top_' + case.name
    export = work/key
    original, info, group, bound, path = get_run(work, 'top', case, fields)
    if info['n'] != n or info['V']:
        raise ValueError('invalid weak generation')
    check_couplings(work/'observables'/key, export/'Events'/case.name, case, alpha, n, 1)
    source = (export/'SubProcesses'/'fks_singular.f').read_text()
    if f'alpha={alpha:.16f}d0' not in source:
        raise ValueError(f'wrong MG7 coupling for {key}')
    scores = weights(export, path, original)
    if repeats is not None:
        raw, _, _ = read_replay(repeats, level, export, path, original, scores)
        scores = repeat_scores(scores, raw)
    ref = scores[:, 0]
    audit = bound.copy()
    for g in np.unique(group):
        audit[group == g] /= audit[group == g].mean()
    counters, rows = [], []

    def load(tag, c):
        prefix = showers/f'weak{level}_{tag}'
        meta = prefix.with_suffix('.summary.txt').read_text()
        for sh in ('SpaceShower', 'TimeShower'):
            for name, value in [('alphaSorder', 0), ('alphaSvalue', alpha)]:
                setting, = re.findall(rf'{sh}:{name} = (\S+)\s+ok ', meta)
                if abs(float(setting)-value) > 1.e-13:
                    raise ValueError(f'wrong coupling in {prefix}')
        seed = 688001+level if tag == 'retry' else case.seed+22000
        data = shower(prefix, original, info, seed, fields)
        log, counts = ledger(prefix, data, c, bool(c), alpha)
        counters.append(dict(level=level, lam=lam, **counts))
        return data, log

    base, null = load('null', 0.)
    retry, passive = load('retry', 0.)
    for tag, c in CUTOFF.items():
        split, ls = load(tag, c)
        for name in LEDGER[:8]:
            np.testing.assert_array_equal(null[name], ls[name])
        p = ls['p']
        p_retry = first_probability(passive, c, alpha)
        equal_untouched(base, split, p == 0.)
        for transfer in (False, True):
            v = scores[:, VIEWS.index((c, transfer))]
            rate = rates[c, int(transfer)]
            # H increment and the first-candidate mass are both positive at
            # the benchmark. The latter is not the change of a spectrum.
            changes = {'h_gain': (v-ref)*(base['isorh'] == 2),
                       'first_mass': v*p,
                       'retry_mass': v*.5*(p+p_retry)*rate}
            for field, name in zip(fields, ('pt30', 'jet30')):
                base_pass = (base[field] >= 30.).astype(float)
                split_pass = (split[field] >= 30.).astype(float)
                hard = (v-ref)*base_pass
                veto = v*p*(split_pass-base_pass)
                changes[name+'_hard'] = hard
                changes[name+'_shower'] = veto
                changes[name+'_both'] = hard+veto
                # Compare two independent continuations. Both orders of
                # the retry have the same law and share the hard event.
                # Hold the pilot calibration fixed across the weak scan.
                retry_pass = (retry[field] >= 30.).astype(float)
                avg, unit = change(base_pass[:, None], retry_pass[:, None], p, p_retry)
                retry_hard = (v-ref)*avg[:, 0]
                retry_shift = rate*v*unit[:, 0]
                changes[name+'_retry_hard'] = retry_hard
                changes[name+'_retry_shower'] = retry_shift
                changes[name+'_retry_both'] = retry_hard+retry_shift
            for name, num in changes.items():
                value, se = ratio(num, ref)
                clip, _ = ratio(num*audit, ref*audit)
                rows.append(dict(level=level, lam=lam, c=c, transfer=int(transfer),
                                 observable=name, change=value, error=se, clip_shift=clip-value,
                                 nonzero=np.count_nonzero(num)))
    return counters, rows


def fits(rows):
    for c, t, name in sorted({(r['c'], r['transfer'], r['observable']) for r in rows}):
        obs = [r for r in rows if (r['c'], r['transfer'], r['observable']) == (c, t, name)]
        for lo, hi in [(4, 8), (4, 7), (5, 8)]:
            series = [r for r in obs if lo <= r['level'] <= hi]
            if len(series) != hi-lo+1:
                continue
            x, y, err = (np.array([r[k] for r in series]) for k in ('lam', 'change', 'error'))
            yield dict(c=c, transfer=t, observable=name, start=lo, end=hi,
                       **fit_power(x, y, err, 2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('showers', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--levels', type=int, nargs='+', choices=WEAK_LEVELS, default=WEAK_LEVELS)
    parser.add_argument('--rates', type=Path, help='pilot restart_rates.csv (default in out)')
    parser.add_argument('--repeats', type=Path,
                        help='validated repeat_mark replays for the requested levels')
    args = parser.parse_args()
    prefix = 'veto_weak_repeat' if args.repeats else 'veto_weak'
    with (args.rates or args.out/'restart_rates.csv').open() as f:
        rates = {(float(r['c']), int(r['transfer'])): float(r['rate']) for r in csv.DictReader(f)}
    if set(rates) != {(c, t) for c in CUTOFF.values() for t in (0, 1)} or not all(
            0 < value < 1 for value in rates.values()):
        raise ValueError('invalid reference probabilities')
    if len(set(args.levels)) != len(args.levels):
        parser.error('duplicate weak level')
    counters, rows = [], []
    for level in args.levels:
        audit, values = observe(args.work, args.showers, level, 100000, rates, args.repeats)
        counters.extend(audit)
        rows.extend(values)
        print('checked', level, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out/f'{prefix}_counters.csv', counters)
    write(args.out/f'{prefix}_values.csv', rows)
    fit = list(fits(rows))
    if fit:
        write(args.out/f'{prefix}_fits.csv', fit)


if __name__ == '__main__':
    main()
