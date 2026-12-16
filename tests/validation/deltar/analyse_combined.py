#!/usr/bin/env python3
"""Measure cumulative changes and independent closure of guarded profile 1.

Two separate questions are tested. Are adjacent changes to the sampling or
starter law visible in the signed samples? And does direct unweighting agree
with the paired prediction for each of the two final configurations?
"""
import argparse
from pathlib import Path

import numpy as np

from analyse import matrix, moments, write
from analyse_guarded import compare_transfer, get_run
from analyse_histories import conditional_shift
from analyse_sources import compare, downstream, observables
from sources import combined_cases, confirmation_cases, profile_cases


def step_comparison(left, right, variables, steps, checks, bins):
    x, a, sa, ra, _ = left
    y, b, sb, rb, _ = right
    if a['seed'] == b['seed'] or a['mode'] != b['mode'] or a['process'] != b['process']:
        raise ValueError('adjacent controls require independent runs with the same mode and process')
    label = dict(process=a['process'], reference=a['run'], run=b['run'])
    steps.append(dict(**label, drop=a['fraction'] - b['fraction'],
                      drop_error=np.hypot(a['se'], b['se']),
                      saving=downstream(a['fraction'], b['fraction']),
                      I_pull=(b['I'] - a['I'])/np.hypot(a['dI'], b['dI'])))
    for var, edges in variables.items():
        left_y, right_y = matrix(x, var, edges), matrix(y, var, edges)
        left_rel, right_rel = a['dJ']/a['J'], b['dJ']/b['J']
        u = moments(left_y, left_rel)
        v = moments(right_y, right_rel)
        checks.append(dict(**label, observable=var, **compare(u, v)))
        ac, ae = conditional_shift(left_y, sa, ra, left_rel)
        bc, be = conditional_shift(right_y, sb, rb, right_rel)
        for j, lower in enumerate(edges):
            bins.append(dict(**label, observable=var, low=lower, reference_pb=u[0][j],
                             run_pb=v[0][j], difference_pb=v[0][j] - u[0][j],
                             error_pb=np.sqrt(v[1][j,j] + u[1][j,j]),
                             audit_reference_pb=ac[j], audit_reference_error_pb=ae[j],
                             audit_run_pb=bc[j], audit_run_error_pb=be[j]))


def study(work, controls, proc, out):
    variables = observables(proc)
    data = {}
    for case in list(profile_cases(proc)[1::2]) + combined_cases():
        base = controls if case.name in ('symminspect', 'symmetric') else work
        item = get_run(base, proc, case, variables)
        data[case.name] = item
        out['samples'].append(item[1])
    if len({d[1]['seed'] for d in data.values()}) != len(data):
        raise ValueError('reused a seed')
    for before, after in [('symminspect', 'hidden'), ('hidden', 'combined'),
                          ('combined', 'distributed'), ('symmetric', 'combinedrun'),
                          ('combinedrun', 'distributedrun')]:
        step_comparison(data[before], data[after], variables, out['steps'],
                        out['step_checks'], out['step_bins'])
    for name in ['combined', 'distributed']:
        compare_transfer(data[name], data[name + 'run'], variables,
                         dict(process=proc, control=name), out['fractions'],
                         out['bins'], out['checks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='sources.py --combined exports')
    parser.add_argument('controls', type=Path, help='sources.py --profile exports')
    parser.add_argument('out', type=Path)
    parser.add_argument('--confirm', type=Path, help='optional independent top confirmation exports')
    parser.add_argument('--confirm-jet', type=Path, help='optional independent jet confirmation exports')
    parser.add_argument('--process', nargs='+', choices=['dy', 'higgs', 'top', 'jet'],
                        default=['dy', 'higgs', 'top'])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {key: [] for key in ('samples', 'steps', 'step_checks', 'step_bins',
                                    'fractions', 'checks', 'bins')}
    for proc in args.process:
        study(args.work, args.controls, proc, results)
        print(proc, 'verified', flush=True)
    for name, rows in results.items():
        write(args.out/f'combined_{name}.csv', rows)
    for proc, directory, prefix in [('top', args.confirm, 'confirmation'),
                                    ('jet', args.confirm_jet, 'jet_confirmation')]:
        if directory is None:
            continue
        cases = confirmation_cases(proc)
        variables = observables(proc)
        pair = [get_run(directory, proc, c, variables) for c in cases]
        samples = [item[1] for item in pair]
        if (not all(info['n'] == c.n for c, info in zip(cases, samples))
                or {row['seed'] for row in results['samples']} & {row['seed'] for row in samples}):
            raise ValueError('expected independent confirmation runs of the declared size')
        checks, fractions, bins = [], [], []
        compare_transfer(*pair, variables, dict(process=proc, control='repinspect'),
                         fractions, bins, checks)
        for name, rows in [('samples', samples), ('fractions', fractions), ('bins', bins),
                           ('checks', checks)]:
            write(args.out/f'{prefix}_{name}.csv', rows)


if __name__ == '__main__':
    main()
