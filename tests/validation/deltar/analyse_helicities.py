#!/usr/bin/env python3
"""Compare sampled and summed loop helicities after the virtual training.

Each case of sources.helicity_cases has its own export <work>/<proc>_<case>,
with the jobs in Events/<case>, and all showers share <work>/observables.
Both cases use a common training seed. We verify the fit in every channel.
Later steps share randomness, so the differences are descriptive.
Uncertainties and conventions otherwise follow analyse.py.
"""
import argparse
from pathlib import Path
import re

import numpy as np

import analyse
from analyse import matrix, moments, write
from analyse_sources import check_run, observables
from sources import helicity_cases

SWITCH = 'Summing virtual helicities after training'
NO_MC = 'Not doing MC over helicities'


def switches(directory, case):
    """Training (step 0) keeps sampled helicities. Steps 1 and 2 switch."""
    row = {}
    for step in range(3):
        log = (directory / f'alllogs_{step}.html').read_text()
        jobs = re.split(r'>\s+MCSumVirtualHelicities\s*=\s*', log)[1:]
        summed, no_mc = log.count(SWITCH), log.count(NO_MC)
        on = case.hel_sum and step > 0
        # A step-2 job can finish without calling the loop provider.
        if not jobs or any((job[0] == 'T') != case.hel_sum or job.count(SWITCH) != int(on) or
                           (on and NO_MC not in job and
                            (step == 1 or 'events generated, virt' in job)) for job in jobs):
            raise ValueError(f'{directory}: helicity sum not as configured in step {step}')
        row.update({f'jobs{step}': len(jobs), f'switched{step}': summed,
                    f'no_mc_hel{step}': no_mc})
    return row


def grids(export):
    """Step-1 SUM, QSM, IDE and VSU rows of every unsplit channel."""
    channels = {}
    for path in sorted(export.glob('SubProcesses/P*/G*/mint_grids')):
        if '_' in path.parent.name:
            continue  # Step-2 split jobs copy their parent's grid.
        rows = [line.split() for line in path.read_text().splitlines()]
        pick = [[r[1:] for r in rows if r[:1] == [tag]] for tag in ('SUM', 'QSM', 'VSU')]
        channels[str(path.parent.relative_to(export))] = dict(
            sum=np.array(pick[0], float), qsm=np.array(pick[1], float), vsu=pick[2],
            ide={r[1] for r in rows if r[:1] == ['IDE']})
    if not channels:
        raise ValueError(f'{export}: no unsplit channel grids')
    return channels


def residual(channels, hel_sum):
    """Absolute virtual residual ans(5), and J = ans(1) + ans(5) as in res_1."""
    for name, grid in channels.items():
        if not len(grid['sum']) or ('14' in grid['ide']) != hel_sum:
            raise ValueError(f'{name}: helicity marker or SUM row missing')
    total = np.sum([g['sum'].sum(axis=0) for g in channels.values()], axis=0)
    error = np.sqrt(sum((g['qsm'][:, 4]**2).sum() for g in channels.values()))
    return dict(channels=len(channels), virt_residual_pb=total[4],
                virt_residual_error_pb=error, grid_J=total[0] + total[4],
                virt_residual_share=total[4]/(total[0] + total[4]))


def process(work, proc, rows, bins):
    variables = observables(proc)
    ref, alt = helicity_cases(proc)
    samples, stats = {}, {}
    reference = grids(work / f'{proc}_{ref.name}')
    for case in (ref, alt):
        directory = work / f'{proc}_{case.name}' / 'Events' / case.name
        data, row = analyse.sample(work, proc, case.name, list(variables), directory=directory)
        header = (work / 'observables' / f'{proc}_{case.name}.summary.txt').read_text()
        if f'deltar_mode={case.mode}' not in header or \
                f'seed = {case.seed + 22000}\n' not in header:
            raise ValueError(f'{proc}_{case.name}: wrong settings or shower seed')
        virt, cpu = check_run(directory, case, row['n'])
        channels = grids(work / f'{proc}_{case.name}')
        if channels.keys() != reference.keys() or \
                any(channels[k]['vsu'] != reference[k]['vsu'] for k in channels):
            raise ValueError(f'{proc}_{case.name}: virtual fit differs from {ref.name}')
        step0 = (directory / 'res_0.txt').read_text() == \
            (work / f'{proc}_{ref.name}' / 'Events' / ref.name / 'res_0.txt').read_text()
        rows.append(dict(row, seed=case.seed, hel_sum=int(case.hel_sum), virt=virt,
                         virt_cpu_s=round(cpu, 4), step0_identical=int(step0),
                         vsu_fitted=sum(int(v[1]) for g in channels.values() for v in g['vsu']),
                         **residual(channels, case.hel_sum), **switches(directory, case)))
        samples[case.name] = (data, row['dJ']/row['J'])
    for var, edges in variables.items():
        for name, (data, rel) in samples.items():
            stats[name] = moments(matrix(data, var, edges), rel)
            for i, low in enumerate(edges):
                bins.append(dict(process=proc, observable=var, run=name, low=low,
                                 pb=stats[name][0][i],
                                 error_pb=np.sqrt(max(0., stats[name][1][i, i]))))
        # Common seeds: report the difference without an independent error.
        for i, low in enumerate(edges):
            bins.append(dict(process=proc, observable=var, run=f'{alt.name}-{ref.name}',
                             low=low, pb=stats[alt.name][0][i] - stats[ref.name][0][i],
                             error_pb=''))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--process', nargs='+', choices=['top', 'jet'], default=['top', 'jet'])
    args = p.parse_args()
    rows, bins = [], []
    for proc in args.process:
        process(args.work, proc, rows, bins)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / 'helicities.csv', rows)
    write(args.out / 'helicity_bins.csv', bins)
    keys = ['process', 'run', 'n', 'fraction', 'se', 'J', 'dJ', 'I', 'dI', 'virt', 'virt_cpu_s',
            'cpu_s', 'cpu_ms_effective', 'virt_residual_pb', 'virt_residual_error_pb',
            'virt_residual_share', 'step0_identical']
    for row in rows:
        print(' '.join(f'{k}={row[k]:.6g}' if isinstance(row[k], float) else f'{k}={row[k]}'
                       for k in keys))


if __name__ == '__main__':
    main()
