#!/usr/bin/env python3
"""Vary the MG7 matching scale in the hard generation and the output shower.

Each export is a fresh integration of the same mode-1 top-pair process.
Compare the full Δ response to shower_scale_factor with the paired Δr
response on those same events. The two responses have different errors.
"""
import argparse
from pathlib import Path
import re

import numpy as np

from analyse import matrix, moments, write
from analyse_guarded import get_run
from analyse_histories import conditional_shift
from analyse_paired import transfer_drop
from analyse_sources import compare, marks, observables
from replicas import ratios
from sources import start_cases


def independent_ratio(numerator, reference):
    """Percent change vs an independent central sample, with both errors."""
    a, ca = numerator
    b, cb = reference
    if np.any(b == 0.):
        raise ValueError('undefined ratio for an empty central bin')
    r = a/b
    return 100*(r-1.), 100*np.sqrt(np.diag(ca) + r*r*np.diag(cb))/abs(b)


def start_value(lhe):
    with lhe.open() as stream:
        header = stream.read(262144).split('</header>', 1)[0]
    value, = re.findall(r'(?m)^\s*([\deEdD+.-]+)\s*=\s*shower_scale_factor\b', header)
    return float(value.lower().replace('d', 'e'))


def analyse(work, out):
    tables = compare_cases([(work, case) for case in start_cases()])
    out.mkdir(parents=True, exist_ok=True)
    for suffix, rows in tables.items():
        write(out / f'start_{suffix}.csv', rows)


def compare_cases(exports):
    """Compare independent mode-1 top runs and their paired Δr responses."""
    variables = observables('top')
    cases = [case for _, case in exports]
    if len({c.seed for c in cases}) != len(cases) or cases[0].start_factor != 1.:
        raise ValueError('need a central sample first and independent seeds')
    samples, checks, bins = [], [], []
    reference = {}
    for index, (work, case) in enumerate(exports):
        data, info, strata, overflow, lhe = get_run(work, 'top', case, [*variables, 'scalup'])
        if start_value(lhe) != case.start_factor:
            raise ValueError(f'{lhe}: mismatched shower starting scale factor')
        keep, _ = marks(lhe, data)
        if not np.all((keep >= 0) & (keep <= 1)):
            raise ValueError('invalid Δr coefficients')
        neg = (data['w'] < 0).astype(float)
        drop, err = transfer_drop(neg, keep)
        scales = data['scalup'][data['isorh'] == 1]
        if not len(scales) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError(f'{lhe}: missing or invalid S starting scales')
        samples.append(dict(**info, start_factor=case.start_factor, median_S_scalup=np.median(scales),
                            transferred=neg.mean()-drop, drop=drop, drop_error=err))
        rel = info['dJ']/info['J']
        for var, edges in variables.items():
            baseline = matrix(data, var, edges)
            for cumulative in (False, True):
                if cumulative and var not in ('tt_pt', 'j1_pt', 'j2_pt'):
                    continue
                if cumulative:
                    # The upper edge of each entry is excluded.
                    y = np.cumsum(baseline, axis=1)[:, :-1]
                    label, boundaries = var + '_below', edges[1:]
                else:
                    y = baseline
                    label, boundaries = var, edges
                removal = (keep[:, None]-1.)*y
                current = moments(y, rel)
                delta, cov = moments(removal, rel)
                change, change_err = ratios(y, removal)
                audit, audit_err = conditional_shift(y, strata, overflow, rel)
                if index == 0:
                    reference[label] = current
                    scale = scale_err = np.zeros(len(boundaries))
                else:
                    scale, scale_err = independent_ratio(current, reference[label])
                    if not cumulative:
                        checks.append(dict(run=case.name, observable=label,
                                           **compare(current, reference[label])))
                for i, edge in enumerate(boundaries):
                    bins.append(dict(run=case.name, start_factor=case.start_factor,
                                     observable=label, edge=edge, pb=current[0][i],
                                     error_pb=np.sqrt(current[1][i, i]),
                                     scale_percent=scale[i], scale_error=scale_err[i],
                                     paired_pb=delta[i], paired_error_pb=np.sqrt(cov[i, i]),
                                     paired_percent=change[i], paired_error=change_err[i],
                                     audit_pb=audit[i], audit_error_pb=audit_err[i]))
    return dict(samples=samples, bins=bins, checks=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    analyse(args.work, args.out)
