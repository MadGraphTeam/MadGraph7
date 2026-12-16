#!/usr/bin/env python3
"""Stress-test virtual-stream clipping in a completed scalar MINT channel.

Keep the fitted function, grids, hard process and signed estimator fixed.
Set the nonvirtual absolute integral to zero in private input copies to
sample only vn=1. The hard file's mixed normalization is never used. Scale
signs by the original integrated |virtual residual| for this channel.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from analyse import load_table, matrix, moments, write
from analyse_sources import observables
from sources import edit_fks


def isolate(text, multiplier):
    lines = text.splitlines()
    s, = [i for i, line in enumerate(lines) if line.split()[:1] == ['SUM']]
    bound, sums = lines[s-1].split(), lines[s].split()
    if bound[0] != 'MAX' or len(bound) != 2 or multiplier < 1 or float(sums[5]) <= 0:
        raise ValueError('expected a virtual envelope and residual')
    lines[s-1] = f'MAX {float(bound[1])*multiplier:.17g}'
    sums[1] = '0'
    lines[s] = ' '.join(sums)
    return '\n'.join(lines)+'\n', float(sums[5])


def run(channel, prefix, multiplier, offset, events, via_card=False):
    # Keep relative references to the original matrix-element resources.
    with tempfile.TemporaryDirectory(dir=channel.parent, prefix='virtual_control_') as folder:
        scratch = Path(folder)
        for item in channel.iterdir():
            if item.is_file() and item.name not in ('events.lhe', 'mint_audit.dat', 'mint_grids',
                                                    'log.txt', 'moffset.dat', 'row_audit.dat'):
                shutil.copyfile(item, scratch / item.name)
        grid, _ = isolate((channel / 'mint_grids').read_text(), 1 if via_card else multiplier)
        (scratch / 'mint_grids').write_text(grid)
        card = scratch / 'FKS_params.dat'
        name = 'MCVirtualEnvelopeFactor'
        settings = card.read_text()
        if '#' + name in settings:
            card.write_text(edit_fks(settings, {name: str(multiplier if via_card else 1)}))
        elif via_card:
            card.write_text(f'#{name}\n{multiplier}\n' + settings)
        (scratch / 'moffset.dat').write_text(f'{offset}\n')
        request = (scratch / 'input_app.txt').read_text().splitlines()
        if [request[i].split()[0] for i in (7, 9, 10)] != ['2', 'all', '1']:
            raise ValueError('use scalar generation grids for the full calculation')
        request[11] = request[11].split()[0] + ' ' + str(events)
        with prefix.with_suffix('.log').open('w') as log:
            subprocess.run(['../madevent_mintMC'], cwd=scratch, input='\n'.join(request)+'\n',
                           text=True, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, MG7_MINT_AUDIT='1'), check=True)
        if via_card:
            match = re.search(name + r'\s*=\s*(\S+)', prefix.with_suffix('.log').read_text())
            if not match or float(match[1]) != multiplier:
                raise ValueError('virtual envelope setting was not applied')
        a = np.loadtxt(scratch / 'mint_audit.dat', ndmin=2)
        if a.shape != (events, 2) or not (a[:, 0] == 1).all():
            raise ValueError('wrong number of virtual events')
        for name, suffix in [('events.lhe', '.lhe'), ('mint_audit.dat', '.audit')]:
            shutil.copyfile(scratch / name, prefix.with_suffix(suffix))
        print(prefix.name, 'max ratio', max(a[:, 1]), flush=True)


def analyse(channel, header, driver, out, multiplier, prefixes, seed, process, seeds):
    grid, target = isolate((channel / 'mint_grids').read_text(), multiplier)
    rows = [line.split() for line in grid.splitlines()]
    qsm, = [row for row in rows if row[:1] == ['QSM']]
    bound, = [float(row[1]) for row in rows if row[:1] == ['MAX'] and len(row) == 2]
    prefix = out / f'bound{multiplier}'
    ratios, vetoed = [], 0
    # Use the nominal settings from the parent LHE for shower initialization.
    with prefix.with_suffix('.lhe').open('wb') as dst:
        with header.open('rb') as src:
            for line in src:
                if line.strip() == b'<event>':
                    break
                dst.write(line)
        for saved in prefixes:
            log = saved.with_suffix('.log').read_text()
            # Check the actual RANMAR state, even across multipliers.
            state = re.search(r'Ranmar initialization seeds\s+(\d+)\s+(\d+)', log).groups()
            if state in seeds:
                raise ValueError('repeated generation seed')
            seeds.add(state)
            vetoed += int(re.search(r'vetoed calls in inclusive cross section:\s+(\d+)', log)[1])
            audit = np.loadtxt(saved.with_suffix('.audit'), ndmin=2)
            if (not (audit[:, 0] == 1).all() or not np.isfinite(audit).all()
                    or (audit[:, 1] <= 0).any()):
                raise ValueError('invalid virtual stream')
            ratios.extend(audit[:, 1])
            payload = saved.with_suffix('.lhe').read_bytes()
            dst.write(payload[payload.index(b'<event>'):payload.rindex(b'</event>')+8] + b'\n')
        dst.write(b'</LesHouchesEvents>\n')
    with prefix.with_suffix('.log').open('w') as log:
        subprocess.run([driver, '--lhe', prefix.with_suffix('.lhe'), '--out', prefix,
                        '--seed', str(seed)], stdout=log, stderr=subprocess.STDOUT, check=True)
    variables = observables(process)
    data = load_table(prefix.with_suffix('.csv'), ['w_lhe', 'status', 'isorh'] + list(variables))
    if (len(data['status']) != len(ratios) or data['status'].any() or
            (data['isorh'] != 1).any() or (data['w_lhe'] == 0).any()):
        raise ValueError('invalid events in virtual control')
    ratio = np.maximum(1., ratios)
    w = ratio/ratio.mean()
    # Constant U and a fixed number of successes. For a negative binomial
    # stopping time T, (N-1)/(T-1) estimates the acceptance probability.
    # U times that probability integrates the clipped density. Multiplying
    # by mean(r) recovers a check on the unclipped step-1 absolute integral.
    n = len(ratio)
    probability = (n-1)/(n+vetoed-1)
    check = bound*probability*ratio.mean()
    check_err = check*np.sqrt((1-probability + ratio.var(ddof=1)/ratio.mean()**2)/n)
    data['w'] = np.sign(data['w_lhe'])*target
    for var, edges in {'inclusive': [0], **variables}.items():
        y = data['w'][:, None] if var == 'inclusive' else matrix(data, var, edges)
        raw, cov = moments(y, 0.)
        weighted = (w[:, None]*y).mean(axis=0)
        influence = w[:, None]*(y-weighted)
        for j, low in enumerate(edges):
            yield dict(multiplier=multiplier, n=n, target_pb=target,
                       target_error_pb=float(qsm[5]), attempts=n+vetoed,
                       check_pb=check, check_error_pb=check_err,
                       overshoots=int((ratio > 1.).sum()), max_ratio=max(ratios),
                       observable=var, low=low, pb=raw[j], error_pb=np.sqrt(cov[j,j]),
                       estimate_pb=weighted[j], estimate_error_pb=influence[:, j].std(ddof=1)/np.sqrt(len(w)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('channel', type=Path)
    p.add_argument('header', type=Path)
    p.add_argument('driver', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--multipliers', type=int, nargs='+', default=[1, 8, 64])
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--events', type=int, default=500)
    p.add_argument('--seed', type=int, default=53000)
    p.add_argument('--process', choices=['top','dy','higgs','jet'], default='top')
    p.add_argument('--reuse', action='store_true')
    p.add_argument('--check-card', action='store_true',
                   help='compare the FKS setting to direct grid scaling at a fixed seed')
    args = p.parse_args()
    if not (1 <= args.jobs <= 4 and args.events > 1 and len(set(args.multipliers)) ==
            len(args.multipliers) and all(1 <= k <= 64 for k in args.multipliers)):
        p.error('use 1–4 jobs, at least two events and unique multipliers in [1,64]')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check_card:
        # Use the same offset even across multipliers for this equivalence test.
        for mult in args.multipliers:
            grid, card = (args.out / f'{mode}{mult}' for mode in ('grid', 'card'))
            run(args.channel.resolve(), grid, mult, 46, args.events)
            run(args.channel.resolve(), card, mult, 46, args.events, via_card=True)
            for suffix in ['.lhe', '.audit']:
                if grid.with_suffix(suffix).read_bytes() != card.with_suffix(suffix).read_bytes():
                    raise ValueError('FKS and direct grid generation differ')
        return
    result, seeds = [], set()
    for mult in args.multipliers:
        prefixes = [args.out / f'v{mult}_{i}' for i in range(args.jobs)]
        if not args.reuse:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                tasks = [pool.submit(run, args.channel.resolve(), prefix, mult,
                                     56+4*mult+i, args.events) for i, prefix in enumerate(prefixes)]
                for task in tasks:
                    task.result()
        result.extend(analyse(args.channel, args.header, args.driver.resolve(), args.out,
                              mult, prefixes, args.seed+mult, args.process, seeds))
        write(args.out / 'virtual.csv', result)


if __name__ == '__main__':
    main()
