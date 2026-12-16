#!/usr/bin/env python3
"""Check the sign of the selected row on independent fixed-grid generations.

A scalar --totals-only observer gives the conditional probability of a
negative sign after accepting a point but before choosing one flavour row.
Use a disjoint generator offset for each job. Reuse only the integration
results, job sizes, physics parameters and instrumented binary.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import re
import shutil
import subprocess

import numpy as np

from analyse import write
from analyse_histories import records
from analyse_proposals import blocks, proposals, signs


def channels(export):
    lines = (export/'SubProcesses/nevents_unweighted').read_text().splitlines()
    jobs = {}
    for line in lines:
        name, n, *_ = line.split()
        if not int(n):
            continue
        path = Path(name)
        if (path.is_absolute() or '..' in path.parts or path.name != 'events.lhe'
                or len(path.parts) != 3 or path.parent in jobs):
            raise ValueError(f'unexpected generation job {name}')
        jobs[path.parent] = int(n)
    if not jobs:
        raise ValueError('no step-2 jobs')
    return jobs


def generate(replay, out, jobs, offset, cores, *, factor=None):
    """Private local equivalent of running one stage-2 job per split."""
    if offset is not None and (offset < 0 or offset+len(jobs) > 316):
        raise ValueError('use job offsets from 1 to 316 so the RANMAR log stays readable')
    if out.exists() or replay.resolve() in out.resolve().parents:
        raise ValueError('need a fresh directory outside the source replay')
    shutil.copytree(replay, out, symlinks=True)
    dest = (out/'SubProcesses').resolve()
    if not dest.is_relative_to(out.resolve()):
        raise ValueError('expected a private SubProcesses directory')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MG7_MINT_AUDIT='1')
    env.pop('MG7_MC_DECISIONS', None)

    def run(pair):
        index, channel = pair
        here = dest/channel
        if not here.resolve().is_relative_to(dest):
            raise ValueError('channel outside private copy')
        for file in ('events.lhe', 'mint_audit.dat', 'res.dat',
                     'log.txt', 'sign_proposals.dat', 'sign_proposals.dat.gz'):
            (here/file).unlink(missing_ok=True)
        if offset is not None:
            (here/'moffset.dat').unlink(missing_ok=True)
            (here/'moffset.dat').write_text(f'{offset+index}\n')
        if factor is not None:
            from sources import edit_fks
            path = here/'FKS_params.dat'
            updates = {f'MC{key}EnvelopeFactor': f'{factor}.0d0' for key in ('Ordinary', 'Virtual')}
            card = edit_fks(path.read_text(), updates)
            path.unlink()  # Never write through the shared card symlink.
            path.write_text(card)
        with (here/'input_app.txt').open() as request, (here/'log.txt').open('w') as log:
            subprocess.run(['../madevent_mintMC'], cwd=here, env=env, stdin=request,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=cores) as pool:
        list(pool.map(run, enumerate(jobs, 1)))


def summary(p, observed):
    """Mean and variance conditional on each point when its row is picked."""
    p = np.asarray(p, dtype=float)
    observed = np.asarray(observed)
    if (not len(p) or p.shape != observed.shape or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1+1.e-10)
            or not np.isin(observed, [0, 1]).all()):
        raise ValueError('invalid sign probability or observation')
    p = np.minimum(p, 1.)
    if np.any((p == 0) & (observed == 1)) or np.any((p == 1) & (observed == 0)):
        raise ValueError('impossible observed sign')
    se = np.sqrt(p @ (1-p))/len(p)
    return dict(n=len(p), negative=int(observed.sum()), fraction=observed.mean(),
                expectation=p.mean(), selection_se=se,
                pull=(observed.mean()-p.mean())/se if se else '')


def compare(export, replay, fresh):
    source = export/'SubProcesses'
    jobs = channels(export)
    seeds, events = set(), set()
    samples = []
    for run, root in enumerate([replay, *fresh]):
        attempts = violations = 0
        probabilities, written = [], []
        for path, n in jobs.items():
            original = source/path
            folder = root/'SubProcesses'/path
            # The observer on the original replay uses the source audit.
            inputs = folder if run else original
            for file in ('input_app.txt', 'mint_grids', 'grid.MC_integer', 'randinit'):
                if (folder/file).read_bytes() != (original/file).read_bytes():
                    raise ValueError(f'changed {path}/{file}')
            log = (inputs/'log.txt').read_text()
            seed, = re.findall(r'Ranmar initialization seeds\s+(\d+)\s+(\d+)', log)
            if seed in seeds:
                raise ValueError(f'repeated RANMAR seed {seed}')
            seeds.add(seed)
            data, hit = proposals(folder, inputs, n)
            for vn in (1, 2):
                stream = data[data[:, 0] == vn]
                if len(stream):
                    blocks(stream, bounds=(1,))
            count = sum(int(x) for x in re.findall(r'another call to the function:\s*(\d+)', log))
            excess = sum(int(x) for x in re.findall(r'upper bound failure, (?:virt|novi):\s*(\d+)', log))
            if count != len(data) or excess != np.sum(data[:, 2] > 1):
                raise ValueError(f'{path}: invalid counts in job log')
            attempts += count
            violations += excess
            fingerprints = list(records(folder/'events.lhe'))
            if len(set(fingerprints)) != n or len(fingerprints) != n or not events.isdisjoint(fingerprints):
                raise ValueError(f'{path}: duplicate or missing event')
            if not run and fingerprints != list(records(original/'events.lhe')):
                raise ValueError(f'{path}: observer changed original sample')
            events.update(fingerprints)
            probabilities.extend(data[hit, 5:10].sum(1)/data[hit, 2])
            written.extend(signs(folder/'events.lhe'))
        samples.append((probabilities, written, attempts, violations))

    def row(label, subset):
        p, observed, n, over = zip(*subset)
        return dict(sample=label, jobs=len(jobs)*len(subset), attempts=sum(n), overshoots=sum(over),
                    **summary(np.concatenate(p), np.concatenate(observed)))

    table = [row('original' if i == 0 else f'repeat{i}', [s]) for i, s in enumerate(samples)]
    return table+[row('new_only', samples[1:]), row('all', samples)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path, help='original generation directory')
    parser.add_argument('replay', type=Path, help='instrumented export, including SubProcesses')
    parser.add_argument('out', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate', nargs='+', type=int, metavar='OFFSET',
                      help='copy the instrumented export and use this offset plus the job number')
    mode.add_argument('--existing', nargs='+', type=Path, help='fresh copies with disjoint seeds')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    repeats = args.existing or []
    if args.generate:
        jobs = channels(args.export)
        for offset in args.generate:
            dest = args.out.parent/f'offset_{offset}'
            generate(args.replay, dest, jobs, offset, args.jobs)
            repeats.append(dest)
    write(args.out, compare(args.export, args.replay, repeats))
