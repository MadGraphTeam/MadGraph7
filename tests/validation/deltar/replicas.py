#!/usr/bin/env python3
"""Repeat the output shower. One independent unit remains one LHE event."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import shutil
import subprocess

import numpy as np

from analyse import load_table, matrix, moments, sample, write
from analyse_sources import marks, observables


SETS = {'top': (42000, ['closure', 'safeinspect', 'foldinspect']),
        'dy': (45000, ['reference', 'full', 'closure']),
        'jet': (47000, ['reference', 'full'])}


def shower(driver, lhe, prefix, seed):
    with prefix.with_suffix('.log').open('w') as log:
        subprocess.run([driver, '--lhe', lhe, '--out', prefix, '--event-seeds',
                        '--seed', str(seed)], stdout=log, stderr=subprocess.STDOUT, check=True)
    table = prefix.with_suffix('.csv')
    with table.open('rb') as src, gzip.open(str(table) + '.gz', 'wb', compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    table.unlink()


def ratios(base, change):
    """Paired change and standard error in percent, retaining denominator noise."""
    mean = base.mean(axis=0)
    ratio = np.divide(change.mean(axis=0), mean, out=np.full_like(mean, np.nan), where=mean != 0)
    err = (change - ratio*base).std(axis=0, ddof=1)/np.sqrt(len(base))
    return 100*ratio, 100*err/abs(mean)


def collect(proc, tag, original, info, replicas, k=None):
    edges = observables(proc)
    totals = {key: np.zeros((len(original['w']), len(bins))) for key, bins in edges.items()}
    for data in replicas:
        if data['status'].any() or any(not np.array_equal(original[key], data[key])
                                       for key in ('ievt', 'isorh', 'w_lhe')):
            raise ValueError('invalid shower, changed weight or wrong event order')
        data['w'] = data['w_lhe']
        for var, bounds in edges.items():
            totals[var] += matrix(data, var, bounds)
    rel = info['dJ']/info['J']
    for var, total in totals.items():
        avg = total / len(replicas)
        before = matrix(original, var, edges[var])
        central, cov = moments(avg, rel)
        delta, dcov = moments(avg-before, rel)
        if k is not None:
            change = (k-1)[:, None]*avg
            diff, ccov = moments(change, rel)
            percent, err = ratios(avg, change)
        for j, low in enumerate(edges[var]):
            yield dict(process=proc, run=tag, observable=var, low=low, replicas=len(replicas),
                       pb=central[j], error_pb=np.sqrt(cov[j,j]),
                       minus_original=delta[j], error_difference=np.sqrt(dcov[j,j]),
                       transfer_pb=diff[j] if k is not None else '',
                       transfer_err=np.sqrt(ccov[j,j]) if k is not None else '',
                       percent=percent[j] if k is not None else '',
                       error_percent=err[j] if k is not None else '')


def read(prefix, info, seed, variables):
    summary = prefix.with_suffix('.summary.txt').read_text()
    for part in ('exit_status = 0', 'lhe_fnv1a64 = ' + info['hash'],
                 f'seed = {seed}\n', 'event_seeds = on'):
        if part not in summary:
            raise ValueError(f'{prefix}: expected {part}')
    return load_table(prefix.with_suffix('.csv.gz'), ['ievt','status','isorh','w_lhe'] + variables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('replicas', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--generate', type=Path, metavar='DRIVER')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--process', choices=SETS)
    args = parser.parse_args()
    args.replicas.mkdir(parents=True, exist_ok=True)
    rows = []
    for proc in ([args.process] if args.process else SETS):
        start, tags = SETS[proc]
        variables = list(observables(proc))
        for group, tag in enumerate(tags):
            work = args.work if tag.endswith('inspect') else args.baseline
            original, info = sample(work, proc, tag, variables)
            lhe = work / 'observables' / f'{proc}_{tag}.lhe'
            k = None
            if tag.endswith('inspect') or tag == 'closure':
                k, _ = marks(lhe, original, allow_cap=tag == 'closure')
            jobs = [(args.replicas / f'{proc}_{tag}_{i}', start + group*100 + i)
                    for i in range(1, args.count+1)]
            if args.generate:
                with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    tasks = [pool.submit(shower, args.generate.resolve(), lhe, prefix, seed)
                             for prefix, seed in jobs]
                    for task in tasks:
                        task.result()
            replicas = [read(prefix, info, seed, variables) for prefix, seed in jobs]
            rows.extend(collect(proc, tag, original, info, replicas, k))
    write(args.out, rows)


if __name__ == '__main__':
    main()
