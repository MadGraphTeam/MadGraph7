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
RESOLVED = {'dy': 'll_pt', 'top': 'tt_pt', 'higgs': 'h_pt', 'jet': 'j2_pt'}
POWER = {'dy': 1, 'top': 3, 'higgs': 3, 'jet': 2}


# A missing switch in an older export can only mean its original value.
# In particular it cannot stand in for a new prescription.
DEFAULT_SCAN = dict(pt0=0, ratio=1.5, density=1, screen=1, ordering=0,
                    common_ceiling=False, no_pdf=False, project=False,
                    shared=0, ordered=False, fsr_ptmin=0, start=1,
                    isr_cover=False, isr_restore=False, hf_guard=False,
                    born_scales=False, evolution=0, isr_shape=0, standard=False, separate_loop=False,
                    kl=False, kernel=1)
PRESCRIPTIONS = dict(benchmark=DEFAULT_SCAN,
                     restored=dict(DEFAULT_SCAN, kernel=2, ordering=2,
                                   common_ceiling=True, pt0=2, isr_cover=True,
                                   isr_restore=True, hf_guard=True))
for shape in (1, 2):
    PRESCRIPTIONS[f"shape{shape}"] = dict(PRESCRIPTIONS["restored"], isr_shape=shape)


def variation(cfg, prescription="benchmark"):
    for name, target in PRESCRIPTIONS[prescription].items():
        value = cfg.get(name)
        if value in (None, ''):
            if name == "kernel" or (prescription != "benchmark" and name != "isr_shape"):
                return name
            value = DEFAULT_SCAN[name]
        if isinstance(target, bool):
            if str(value) != str(target):
                return name
        elif float(value) != target:
            return name
    return None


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


def compare(inputs, summaries, resolved, benchmark, prescription='benchmark'):
    if prescription not in PRESCRIPTIONS:
        raise ValueError('unknown matching prescription')
    configs = {r['tag']: r for r in inputs}
    summary = {r['tag']: r for r in summaries}
    real = {}
    for r in benchmark:
        key = r['proc'], int(r['cut_GeV'])
        if key in real:
            raise ValueError(f'duplicate fixed-order result for {key}')
        if int(r['lambda_power']) != POWER[key[0]]:
            raise ValueError(f'{key}: wrong power for fixed-order control')
        real[key] = r
    groups = defaultdict(dict)
    for row in resolved:
        tag = row['tag']
        cfg = configs[tag]
        proc = cfg['process']
        if row['var'] != RESOLVED[proc]:
            continue
        stage, level = row['stage'], int(row['level'])
        if (stage not in {'LHE', 'PS'} or level < 0 or int(cfg['level']) != level
                or int(summary[tag]['level']) != level or int(summary[tag]['mode']) != int(cfg['mode'])):
            raise ValueError(f'{tag}: inconsistent fixed-coupling settings')
        if int(cfg['mode']) == 3:
            if (cfg['fixed_hard'] != 'True'
                    or cfg['sudakov_remnant'] != 'True'
                    or variation(cfg, prescription) is not None
                    or float(cfg['cut']) != 1 or int(cfg['folds']) != 2):
                raise ValueError(f'{tag}: unexpected matching prescription')
        elif int(cfg['mode']) != 0 or cfg.get('standard') == 'True':
            raise ValueError(f'{tag}: unexpected control')
        cut = int(row['pt'])
        # The independent V+2-jet check requires both partons above
        # the generation cut. It is intentionally inclusive in dilepton pT.
        if proc == 'jet':
            if float(cfg['ptj']) != 30:
                raise ValueError(f'{tag}: jet generation cut mismatch')
            if cut < 30:
                continue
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
    p.add_argument('--benchmark', action='append', type=Path, default=[],
                   help='additional real-control CSV with the results_prod.csv schema')
    p.add_argument('--prescription', choices=PRESCRIPTIONS, default='benchmark')
    args = p.parse_args()
    def records(kind):
        return read(args.data/f'{args.name}_{kind}.csv')
    files = [HERE/'real_control/results_prod.csv', *args.benchmark]
    rows = list(compare(records('inputs'), records('summary'), records('resolved'),
                        (r for f in files for r in read(f)), args.prescription))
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
