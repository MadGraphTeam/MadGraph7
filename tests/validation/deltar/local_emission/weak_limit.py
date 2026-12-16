#!/usr/bin/env python3
"""Extrapolate resolved rates at fixed cuts, before and after showering.

The limit for mode 3 is the independently integrated real density. The
reference Delta shower may have a residual first-order kernel mismatch.
These are fits at fixed PDF grids and fixed infrared cuts, not LL tests.
Each fit uses a single stage and threshold. Its errors use the independent
coupling samples. Fits to different cuts or stages are correlated.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIR = {'dy': 'll_pt', 'top': 'tt_pt'}


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def fit(points, real, real_error, degree=1):
    """Fit sigma/lambda^(b+1) with a free intercept and quoted errors."""
    samples = sorted(points, reverse=True)
    if len(set(samples)) < degree+1 or degree < 1:
        raise ValueError('not enough distinct coupling samples')
    y, se = np.asarray([points[x] for x in samples], dtype=float).T
    if (not np.all(np.isfinite([samples, y, se])) or np.any(se <= 0)
            or not all(0 < x <= 1 for x in samples)):
        raise ValueError('invalid rate, error or coupling')
    design = np.vander(samples, degree + 1, increasing=True)/se[:, None]
    a, _, rank, _ = np.linalg.lstsq(design, y/se, rcond=None)
    if rank != degree + 1:
        raise ValueError('singular fit')
    covariance = np.linalg.inv(design.T @ design)
    intercept_error = math.sqrt(covariance[0, 0])
    pull = (a[0] - real)/math.hypot(intercept_error, real_error)
    chi2 = np.sum((design @ a - y/se)**2)
    return dict(n=len(samples), lowest=min(samples), highest=max(samples), degree=degree,
                intercept_pb=a[0], error_pb=intercept_error, real_pb=real, real_error_pb=real_error,
                pull=pull, chi2=chi2, dof=len(samples)-rank, slope_pb=a[1])


def compare(inputs, summaries, resolved, benchmark):
    configs = {r['tag']: r for r in inputs}
    summary = {r['tag']: r for r in summaries}
    real = {(r['proc'], int(r['cut_GeV'])): r for r in benchmark}
    groups = defaultdict(dict)
    for row in resolved:
        tag = row['tag']
        cfg = configs[tag]
        proc = cfg['process']
        if proc not in PAIR or row['var'] != PAIR[proc]:
            continue
        stage, level = row['stage'], int(row['level'])
        if (stage not in {'LHE', 'PS'} or level < 0 or int(cfg['level']) != level
                or int(summary[tag]['level']) != level or int(summary[tag]['mode']) != int(cfg['mode'])):
            raise ValueError(f'{tag}: inconsistent fixed-coupling settings')
        if int(cfg['mode']) == 3:
            if (int(cfg['kernel']) != 1 or cfg['fixed_hard'] != 'True'
                    or cfg['sudakov_remnant'] != 'True' or float(cfg.get('pt0') or 0)
                    or float(cfg['cut']) != 1 or int(cfg['folds']) != 2):
                raise ValueError(f'{tag}: unexpected matching prescription')
        elif int(cfg['mode']) != 0 or cfg.get('standard') == 'True':
            raise ValueError(f'{tag}: unexpected control')
        cut = int(row['pt'])
        ref = real.get((proc, cut))
        if ref is None:
            raise ValueError(f'{tag}: missing fixed-order denominator for cut {cut}')
        lam = 2.**-level
        unit = lam**int(ref['lambda_power'])
        val, err = float(row['pb'])/unit, float(row['se_pb'])/unit
        if (not math.isclose(val, float(row['coefficient_pb']), rel_tol=1e-10)
                or not math.isclose(err, float(row['coefficient_se_pb']), rel_tol=1e-10)):
            raise ValueError(f'{tag}: wrong power of the coupling')
        key = proc, cfg['mode'], stage, cut
        if lam in groups[key]:
            raise ValueError(f'{tag}: duplicate coupling')
        groups[key][lam] = tag, val, err

    for (proc, mode, stage, cut), data in sorted(groups.items()):
        tags = [tag for tag, *_ in data.values()]
        for records, col in [(configs, 'lhe'), (configs, 'seed'), (summary, 'seed')]:
            if len({records[t][col] for t in tags}) != len(tags):
                raise ValueError('coupling samples have repeated files or seeds')
        # For the reference, compare the showered result only. Its LHE H
        # term does not include the first S emission and must not approach R.
        if mode == '0' and stage == 'LHE':
            continue
        ref = real[proc, cut]
        vals = {lam: (y, se) for lam, (_, y, se) in data.items()}
        for degree in (1, 2):
            if len(vals) < degree + 2:
                continue
            result = fit(vals, float(ref['sigma_fixed_pb']), float(ref['err_pb']), degree)
            yield dict(process=proc, mode=mode, stage=stage, cut_GeV=cut, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path, help='archive.py output directory')
    p.add_argument('--name', default='weak')
    args = p.parse_args()
    def records(kind):
        return read(args.data/f'{args.name}_{kind}.csv')
    rows = list(compare(records('inputs'), records('summary'), records('resolved'),
                        read(HERE/'real_control/results_prod.csv')))
    if not rows:
        raise ValueError('need three or more coupling levels for a free linear fit')
    with (args.data/f'{args.name}_limits.csv').open('w', newline='') as out:
        w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r['cut_GeV'] in (30, 50):
            print('{process} mode={mode} {stage} >{cut_GeV} degree={degree} '
                  '{intercept_pb:.2f} +/- {error_pb:.2f} pb vs {real_pb:.2f}, '
                  'pull={pull:.2f}, chi2={chi2:.2f}/{dof}'.format(**r))


if __name__ == '__main__':
    main()
