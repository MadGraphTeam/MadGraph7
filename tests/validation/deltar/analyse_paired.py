#!/usr/bin/env python3
"""Isolate two separate changes at the same folded KL points.

The real-event grouping preserves the sign integral exactly, point by point.
The damped transfer changes the shower kernel and needs a separate bin test.
Neither measurement includes the other change.
"""
import argparse
from pathlib import Path

import numpy as np

from analyse import matrix, moments, sample, write
from analyse_histories import audit, conditional_shift
from analyse_sources import check_run, compare, marks, observables
from replicas import ratios
from sources import pairing_case, cases


def row_drop(sign, lost):
    """f_before - f_after with J_after/J_before = 1 - mean(lost)."""
    if (not np.isfinite([sign, lost]).all() or (abs(sign) + lost > 1 + 1e-10).any()
            or (lost < -1e-10).any() or lost.mean() >= 1):
        raise ValueError('inconsistent conditional history measures')
    s, l = sign.mean(), lost.mean()
    influence = (sign-s)*l/(1-l) + s*(lost-l)/(1-l)**2
    return s*l/(2*(1-l)), influence.std(ddof=1)/(2*np.sqrt(len(sign)))


def transfer_drop(negative, keep):
    """Direct signed-event estimate, including fluctuations of the denominator."""
    f0, f1 = negative.mean(), (negative*keep).sum()/keep.sum()
    influence = negative-f0 - keep*(negative-f1)/keep.mean()
    return f0-f1, influence.std(ddof=1)/np.sqrt(len(keep))


def study(work, sources, proc, results, bins, tests):
    case = pairing_case()
    export = work / f'{proc}_{case.name}'
    directory = export / 'Events' / case.name
    variables = observables(proc)
    data, info = sample(work, proc, case.name, list(variables), directory=directory)
    virt, _ = check_run(directory, case, info['n'])
    prefix = work / 'observables' / (proc + '_' + case.name)
    header = prefix.with_suffix('.summary.txt').read_text()
    if (f'deltar_mode={case.mode}' not in header or 'deltar_damping=True' not in header
            or f'seed = {case.seed + 22000}\n' not in header or info['failed'] or info['flagged']):
        raise ValueError(f'{prefix}: unmatched settings or failed showers')
    original = prefix.with_suffix('.lhe')
    group, r, vn, sign, lost = audit(export, original, info, virt, with_rows=True, with_stream=True)
    if np.any((vn == 1) & (data['isorh'] != 1)):
        raise ValueError('a residual virtual must be an S event')
    keep, _ = marks(original, data)
    row, row_err = row_drop(sign, lost)
    drop, drop_err = transfer_drop((data['w_lhe'] < 0).astype(float), keep)
    alt = next(c for c in cases(proc) if c.name == 'kfoldsafe')
    direct, other = sample(sources, proc, alt.name, list(variables))
    check_run(sources / proc / 'Events' / alt.name, alt, other['n'])
    results.append(dict(info, seed=case.seed, virt=virt,
                        negV=np.count_nonzero((vn == 1) & (data['w_lhe'] < 0)), row_loss=lost.mean(),
                        row_drop=row, row_error=row_err, transfer_drop=drop,
                        transfer_error=drop_err, mode2_fraction=other['fraction'],
                        max_ratio=r.max(), mean_excess=(r-1).mean()))
    rel = info['dJ']/info['J']
    for var, edges in variables.items():
        y = matrix(data, var, edges)
        change = (keep[:, None]-1)*y
        paired = moments(keep[:, None]*y, rel)
        observed = moments(matrix(direct, var, edges), other['dJ']/other['J'])
        diff, cov = moments(change, rel)
        percent, error = ratios(y, change)
        shift, uncertainty = conditional_shift(change, group, r, rel)
        tests.append(dict(process=proc, observable=var, **compare(observed, paired)))
        for i, low in enumerate(edges):
            bins.append(dict(process=proc, observable=var, low=low, pb=y[:, i].mean(),
                             shift_pb=diff[i], shift_error_pb=np.sqrt(cov[i, i]),
                             percent=percent[i], percent_error=error[i],
                             audit_pb=shift[i], audit_error_pb=uncertainty[i],
                             predicted_pb=paired[0][i], predicted_error_pb=np.sqrt(paired[1][i, i]),
                             direct_pb=observed[0][i], direct_error_pb=np.sqrt(observed[1][i, i])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('sources', type=Path, help='second study with independent kfoldsafe samples')
    p.add_argument('out', type=Path)
    p.add_argument('--process', nargs='+', default=['dy', 'higgs', 'top'])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results, bins, tests = [], [], []
    for proc in args.process:
        study(args.work, args.sources, proc, results, bins, tests)
    write(args.out / 'paired.csv', results)
    write(args.out / 'paired_bins.csv', bins)
    write(args.out / 'paired_checks.csv', tests)


if __name__ == '__main__':
    main()
