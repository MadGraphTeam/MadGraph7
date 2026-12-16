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
SCALES = {'half': .25, 'twice': 4., 'lower': .81, 'higher': 1.21}
JET_SEEDS = {'symminspect': 56100, 'symmetric': 56200, 'cut20': 56300,
             'radius4': 56400, 'cut10': 56500}


def shower(driver, lhe, prefix, seed, scale=None):
    extra = []
    if scale:
        for which in ('Time', 'Space'):
            extra += ['--set', f'{which}Shower:renormMultFac = {SCALES[scale]}']
    with prefix.with_suffix('.log').open('w') as log:
        subprocess.run([driver, '--lhe', lhe, '--out', prefix, '--event-seeds',
                        '--seed', str(seed), *extra], stdout=log, stderr=subprocess.STDOUT, check=True)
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
    parser.add_argument('--scale', choices=SCALES, help='vary only the output shower')
    parser.add_argument('--process', choices=[*SETS, 'higgs'])
    study = parser.add_mutually_exclusive_group()
    study.add_argument('--helicity', action='store_true',
                       help='use the separate top and jet exports of sources.py --helicity')
    study.add_argument('--kl', choices=['kfoldinspect', 'ksafeaudit'],
                       help='repeat the original or damped KL + folding diagnostic')
    study.add_argument('--jet-cut', choices=JET_SEEDS, help='repeat a DY + jet boundary study')
    args = parser.parse_args()
    if args.scale and args.kl != 'ksafeaudit' and not args.jet_cut:
        parser.error('--scale requires --kl ksafeaudit or --jet-cut')
    args.replicas.mkdir(parents=True, exist_ok=True)
    rows = []
    sets = ({'top': (49000, ['helref', 'helsum']), 'jet': (49200, ['helref', 'helsum'])}
            if args.helicity else SETS)
    if args.kl:
        start = 51000 if args.kl == 'kfoldinspect' else 52000
        sets = {proc: (start + 100*i, [args.kl]) for i, proc in enumerate(('dy', 'higgs', 'top'))}
    if args.jet_cut:
        sets = {'jet': (JET_SEEDS[args.jet_cut], [args.jet_cut])}
    if args.process and args.process not in sets:
        parser.error('no such process in this study')
    for proc in ([args.process] if args.process else sets):
        start, tags = sets[proc]
        variables = list(observables(proc))
        for group, tag in enumerate(tags):
            work = args.work if args.jet_cut or tag.endswith('inspect') or tag == 'ksafeaudit' else args.baseline
            separate = bool(args.jet_cut or args.helicity or tag == 'ksafeaudit')
            directory = work / f'{proc}_{tag}' / 'Events' / tag if separate else None
            original, info = sample(work, proc, tag, variables, directory=directory)
            lhe = work / 'observables' / f'{proc}_{tag}.lhe'
            k = None
            if tag.endswith('inspect') or tag in ('closure', 'ksafeaudit', 'cut10', 'cut20', 'radius4'):
                k, _ = marks(lhe, original, allow_cap=tag == 'closure')
            label = f'{tag}_{args.scale}' if args.scale else tag
            jobs = [(args.replicas / f'{proc}_{label}_{i}', start + group*100 + i)
                    for i in range(1, args.count+1)]
            if args.generate:
                with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                    tasks = [pool.submit(shower, args.generate.resolve(), lhe, prefix, seed, args.scale)
                             for prefix, seed in jobs]
                    for task in tasks:
                        task.result()
            replicas = [read(prefix, info, seed, variables) for prefix, seed in jobs]
            rows.extend(collect(proc, label, original, info, replicas, k))
    write(args.out, rows)


if __name__ == '__main__':
    main()
