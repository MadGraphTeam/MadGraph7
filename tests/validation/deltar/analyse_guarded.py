#!/usr/bin/env python3
"""Check both guarded Δr profiles against independent mode-2 event files."""
import argparse
from pathlib import Path
import re

import numpy as np

from analyse import matrix, moments, sample, write
from analyse_histories import audit, conditional_shift
from analyse_profiles import inspect_match
from analyse_paired import transfer_drop
from analyse_sources import check_run, compare, downstream, marks, observables
from replicas import ratios
from sources import profile_cases


def get_run(work, proc, case, variables):
    prefix = work/'observables'/f'{proc}_{case.name}'
    export = work/f'{proc}_{case.name}'
    directory = export/'Events'/case.name
    data, info = sample(work, proc, case.name, list(variables), directory=directory)
    nvirtual, _ = check_run(directory, case, info['n'])
    summary = prefix.with_suffix('.summary.txt').read_text()
    conditions = [f'deltar_mode={case.mode}', 'deltar_damping=True', 'deltar_guard=True',
                  'deltar_cap=0.0', 'deltar_trials=1', f'deltar_profile={case.profile}',
                  'deltar_strength=1.0', 'deltar_qfactor=1.0', f'seed = {case.seed+22000}\n']
    if (any(item not in summary for item in conditions) or info['failed'] or info['flagged']):
        raise ValueError(f'{prefix}: failed showers or inconsistent settings')
    counters = re.findall(r'MG7_DELTAR guarded rows excluded trials\s+(\d+)\s+(\d+)',
                          (directory/'alllogs_2.html').read_text())
    if bool(counters) != bool(case.mode):
        raise ValueError('guard diagnostics inconsistent with mode')
    affected, excluded = np.array(counters, dtype=int).sum(axis=0) if counters else (0, 0)
    lhe = prefix.with_suffix('.lhe')
    with lhe.open() as events:
        card = events.read(262144).split('</header>', 1)[0]
    config = dict(iseed=str(case.seed), born_spreading=str(case.spread),
                  folding=case.folding.replace(' ', ''))
    for key, value in config.items():
        match = re.search(r'(?m)^([^#!\n=]+)=\s*' + key + r'\b', card)
        if not match or re.sub(r'[,\s]', '', match[1]).lower() != value.lower():
            raise ValueError(f'{lhe}: incorrect {key}')
    strata, ratio, stream = audit(export, lhe, info, nvirtual, with_stream=True)
    if np.any((stream == 1) & (data['isorh'] != 1)):
        raise ValueError('virtual residual not in S')
    info.update(seed=case.seed, mode=case.mode, profile=case.profile,
                V=nvirtual, negV=np.count_nonzero((stream == 1) & (data['w_lhe'] < 0)),
                max_ratio=ratio.max(), mean_excess=(ratio-1).mean(),
                guarded_rows=affected, excluded_trials=excluded)
    return data, info, strata, ratio, lhe


def study(proc, work, samples, totals, spectra, checks):
    variables = observables(proc)
    cases = profile_cases(proc)
    inputs = [get_run(work, proc, c, variables) for c in cases]
    # The profile changes DR1 and nothing in the actual event/shower.
    inspect_match(inputs[0][-1], inputs[1][-1])
    for key in inputs[0][0]:
        if not np.array_equal(inputs[0][0][key], inputs[1][0][key], equal_nan=True):
            raise AssertionError(f'paired showers differ in {key}')
    samples.extend(item[1] for item in inputs)
    for diagnostic, production in zip(inputs[:2], inputs[2:]):
        label = dict(process=proc, profile=production[1]['profile'])
        compare_transfer(diagnostic, production, variables, label, totals, spectra, checks)


def compare_transfer(diagnostic, production, variables, label, totals, spectra, checks):
    """Independent mode-2 events and the paired mode-1 prediction at fixed settings."""
    data, base, strata, ratio, path = diagnostic
    alt, direct, sa, ra, _ = production
    if base['seed'] == direct['seed'] or base['profile'] != direct['profile']:
        raise ValueError('expected an independent mode-2 sample for this profile')
    keep, _ = marks(path, data)
    if not np.all((keep >= 0) & (keep <= 1)):
        raise ValueError('bad retention')
    neg = (data['w_lhe'] < 0).astype(float)
    f = (neg @ keep)/keep.sum()
    error = (keep*(neg-f)/keep.mean()).std(ddof=1)/np.sqrt(len(keep))
    drop, drop_err = transfer_drop(neg, keep)
    totals.append(dict(**label, before=base['fraction'], after=f, after_error=error,
                       drop=drop, drop_error=drop_err, saving=downstream(neg.mean(), f),
                       direct=direct['fraction'], direct_error=direct['se'],
                       pull=(direct['fraction']-f)/np.hypot(direct['se'], error),
                       I_pull=(direct['I']-base['I'])/np.hypot(direct['dI'], base['dI'])))
    rel = base['dJ']/base['J']
    alt_rel = direct['dJ']/direct['J']
    for var, edges in variables.items():
        b, y = matrix(data, var, edges), matrix(alt, var, edges)
        prediction = moments(keep[:, None]*b, rel)
        measured = moments(y, alt_rel)
        shift = (keep[:, None]-1)*b
        delta, cov = moments(shift, rel)
        percent, err = ratios(b, shift)
        audit_delta, audit_error = conditional_shift(shift, strata, ratio, rel)
        audit_direct, audit_direct_err = conditional_shift(y, sa, ra, alt_rel)
        checks.append(dict(**label, observable=var, **compare(measured, prediction)))
        for i, low in enumerate(edges):
            spectra.append(dict(**label, observable=var, low=low, baseline_pb=b[:, i].mean(),
                                predicted_pb=prediction[0][i], error_pb=np.sqrt(prediction[1][i,i]),
                                direct_pb=measured[0][i], direct_error_pb=np.sqrt(measured[1][i,i]),
                                change_pb=delta[i], change_error_pb=np.sqrt(cov[i,i]),
                                percent=percent[i], percent_error=err[i],
                                audit_change_pb=audit_delta[i], audit_change_error_pb=audit_error[i],
                                audit_direct_pb=audit_direct[i], audit_direct_error_pb=audit_direct_err[i]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--process', nargs='+', default=['dy', 'higgs', 'top', 'jet'])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {key: [] for key in ('samples', 'fractions', 'bins', 'checks')}
    for proc in args.process:
        study(proc, args.runs, *results.values())
        print(proc, 'verified', flush=True)
    for name, rows in results.items():
        write(args.out/f'guarded_{name}.csv', rows)


if __name__ == '__main__':
    main()
