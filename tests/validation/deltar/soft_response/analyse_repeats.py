#!/usr/bin/env python3
"""Resolve the one-mark tail in the fixed-coupling angular control."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import write
from analyse_guarded import get_run
from analyse_histories import records
from joint_scan.response import check_couplings, ratio
from paired_analysis import weights
from pilot import weak_case
from repeat_mark import jobs
from weak_angle import fit_power

MODELS = {'delta_r': 0, 'c025_delta_r': 1, 'c05_delta_r': 2, 'c10_delta_r': 3}


def join(source, replay, path, data, scores, ns, nh):
    """The original single trial is checked and excluded from the average."""
    loc = {key: i for i, key in enumerate(records(path))}
    output = np.zeros((len(scores), 19))
    if len(loc) != len(scores):
        raise ValueError('expected unique event digests')
    for d, n in jobs(source).items():
        if not (replay/d/'repeat_ok.txt').is_file():
            raise ValueError(f'unverified replay {d}')
        take = np.array([loc.pop(key) for key in records(source/d/'events.lhe')])
        rows = np.loadtxt(replay/d/'repeated.dat', ndmin=2)
        if rows.shape != (n, 19) or len(take) != n:
            raise ValueError(f'wrong repeated trial count {d}')
        output[take] = rows
    if loc or not np.all(np.isfinite(output)):
        raise ValueError('incomplete trial table')
    np.testing.assert_array_equal(output[:, 0], data['isorh'])
    np.testing.assert_array_equal(output[:, 2], np.where(
        output[:, 1] > 0., np.where(data['isorh'] == 1, ns, nh), 0))
    np.testing.assert_allclose(output[:, 4:9], scores[:, 5:]-scores[:, :5],
                               rtol=0., atol=2.e-13)
    return output


def read_replay(scratch, level, export, path, data, score):
    """Verify that the repeated marks describe this exact shuffled sample."""
    key = f'top_angleweak{level}'
    config = (scratch/key/'repeat_inputs.txt').read_text().splitlines()
    lev, ns, nh, digest = config[1].split()
    if int(lev) != level or len(digest) != 64:
        raise ValueError('wrong replay config')
    ns, nh = int(ns), int(nh)
    raw = join(export/'SubProcesses', (scratch/key/'SubProcesses').resolve(),
               path, data, score, ns, nh)
    return raw, ns, nh


def repeat_scores(score, raw):
    """Use the two fresh blocks for the Δr increment, excluding the original mark."""
    repeated = score.copy()
    repeated[:, 5:] = score[:, :5] + .5*(raw[:, 9:14]+raw[:, 14:])
    if (np.any(np.abs(repeated[:, 5:]) > np.abs(score[:, :5])+2.e-13)
            or np.any(score[:, :5]*repeated[:, 5:] < -2.e-13)):
        raise ValueError('mark changed the sign or increased the row magnitude')
    return repeated


def observe(work, scratch, level):
    key = f'top_angleweak{level}'
    case = weak_case(level, 100000)
    lam = 2.**-level
    data, info, group, bound, path = get_run(work, 'top', case, ['tt_pt', 'j1_pt'])
    export = (work/key).resolve()
    check_couplings(work/'observables'/key, export/'Events'/case.name, case, .118*lam, 100000, 1)
    score = weights(export, path, data)
    raw, ns, nh = read_replay(scratch, level, export, path, data, score)
    hits = info['n']
    ordinary = raw[:, 4:9]
    repeat_scores(score, raw)  # Independent magnitude and sign checks.
    extra = .5*(raw[:, 9:14]+raw[:, 14:])
    diff = raw[:, 9:14]-raw[:, 14:]
    h = data['isorh'] == 2
    summary = dict(level=level, lam=lam, hash=info['hash'], n=hits, ns=ns, nh=nh,
                   trials=int(raw[:, 2].sum()), declined=int(raw[:, 3].sum()),
                   S_active=int(np.sum((~h) & (raw[:, 2] > 0))),
                   H_active=int(np.sum(h & (raw[:, 2] > 0))),
                   max_error=np.max(abs(ordinary-score[:, 5:]+score[:, :5])))
    result = []
    base = score[:, 0]
    clip = bound.copy()
    for g in np.unique(group):
        clip[group == g] /= clip[group == g].mean()
    for model, k in MODELS.items():
        for obs, mask in dict(inclusive=np.ones(hits, bool), H=h, S=~h,
                              pt30=data['tt_pt'] >= 30., jet30=data['j1_pt'] >= 30.).items():
            hard = score[:, k]-base
            change = (hard+extra[:, k])*mask
            prev = (hard+ordinary[:, k])*mask
            old, old_err = ratio(prev, base)
            new, se = ratio(change, base)
            adjusted, _ = ratio(change*clip, base*clip)
            # The two blocks share all hard draws and output showers.
            gap, gap_err = ratio(diff[:, k]*mask, base)
            trial_sd = gap_err/2.
            result.append(dict(level=level, lam=lam, model=model, observable=obs,
                               change=new, error=se, clip_shift=adjusted-new,
                               single=old, single_error=old_err,
                               block_difference=gap, block_error=gap_err,
                               block_pull=gap/gap_err if gap_err else 0.,
                               mark_se=trial_sd, old_nonzero=np.count_nonzero(prev),
                               old_H=np.count_nonzero(h & (prev != 0.)),
                               new_nonzero=np.count_nonzero(change),
                               new_H=np.count_nonzero(h & (change != 0.)),
                               largest_abs_fraction=np.abs(change).max()/np.abs(change).sum()))
    return summary, result


def fit(rows):
    for key in MODELS:
        for obs in ('H', 'S', 'pt30', 'jet30'):
            selected = [r for r in rows if r['model'] == key and r['observable'] == obs]
            for lo, hi in ((4, 8), (5, 8), (4, 7)):
                window = [r for r in selected if lo <= r['level'] <= hi]
                if len(window) != hi-lo+1:
                    continue
                x, y, err = (np.array([r[k] for r in window]) for k in ('lam', 'change', 'error'))
                yield dict(model=key, observable=obs, start=lo, end=hi,
                           **fit_power(x, y, err, 2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--levels', type=int, nargs='+', choices=range(4, 9),
                        default=list(range(4, 9)))
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels):
        parser.error('duplicate level')
    args.out.mkdir(exist_ok=True, parents=True)
    info, rows = [], []
    for level in args.levels:
        summary, values = observe(args.work, args.scratch, level)
        info.append(summary)
        rows.extend(values)
        print('verified', level, summary['n'], 'events', summary['trials'], 'trials', flush=True)
    write(args.out/'repeat_samples.csv', info)
    write(args.out/'repeat_response.csv', rows)
    fits = list(fit(rows))
    if fits:
        write(args.out/'repeat_fits.csv', fits)
