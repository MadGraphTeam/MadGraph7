#!/usr/bin/env python3
"""Measure the local Born term of the scalar 400k top proposal."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from joint_scan.generate import change
from analyse_histories import records

NAME = 'top_anglepaired'


def channels(source):
    source = source.resolve()
    result = {}
    for line in (source/'nevents_unweighted').read_text().splitlines():
        file, count, *_ = line.split()
        p = Path(file).parent
        if (p.is_absolute() or '..' in p.parts or p in result or
                not (source/p).resolve().is_relative_to(source)):
            raise ValueError(f'bad channel {p}')
        if int(count):
            result[p] = int(count)
    if sum(result.values()) != 400000:
        raise ValueError('requires the full top joint proposal')
    return result


def instrument(sub):
    f = sub/'fks_singular.f'
    if f.is_symlink():
        raise ValueError('expected a private source file')
    anchor = "      if (unit.eq.0) open(newunit=unit,file='angular.weights',"
    call = '      call observe_born(i,j,unwgt(j,i),before(1,j,i))\n'
    probe = (HERE/'observe_born.f').read_text()
    f.write_text(change(f.read_text(), anchor, call+anchor)+'\n'+probe)


def verify(src, copy, n):
    for file in ('input_app.txt', 'mint_grids', 'angular.weights', 'mint_audit.dat'):
        if (src/file).read_bytes() != (copy/file).read_bytes():
            raise ValueError(f'{file} changed in {copy}')
    if list(records(src/'events.lhe')) != list(records(copy/'events.lhe')):
        raise ValueError(f'event replay failed in {copy}')
    rows = np.loadtxt(copy/'born.dat', ndmin=2)
    if rows.shape != (n, 3) or not np.isfinite(rows).all():
        raise ValueError(f'bad records in {copy}')
    np.testing.assert_array_equal(rows[:, :2], np.loadtxt(src/'angular.weights',
                                                        usecols=(0, 1), ndmin=2))
    if np.any(rows[rows[:, 0] == 2, 2] != 0.):
        raise ValueError('Born term in H')
    return rows


def replay(work, scratch, workers, resume=False, only=None, build_only=False):
    ref, dest = (work/NAME).resolve(), (scratch/NAME).resolve()
    if ref == dest or ref in dest.parents or dest in ref.parents:
        raise ValueError('choose a separate destination')
    src, copy = ref/'SubProcesses', dest/'SubProcesses'
    jobs = channels(src)
    digest = hashlib.sha256()
    for f in (Path(__file__), HERE/'observe_born.f', src/'fks_singular.f',
              src/'nevents_unweighted'):
        digest.update(f.read_bytes())
    signature = f'{ref}\n{digest.hexdigest()}\n'
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MG7_MINT_AUDIT='1')
    env.pop('MG7_MC_DECISIONS', None)
    if resume:
        if (dest/'born_inputs.txt').read_text() != signature:
            raise ValueError('changed replay inputs')
    else:
        shutil.copytree(ref, dest, symlinks=True)
        instrument(copy)
        for directory in sorted({p.parent for p in jobs}):
            sub = copy/directory
            if not sub.resolve().is_relative_to(copy):
                raise ValueError('process outside private copy')
            with (sub/'born_build.log').open('w') as output:
                subprocess.run(['make', '-j1', 'madevent_mintMC'], cwd=sub, env=env,
                               stdout=output, stderr=subprocess.STDOUT, check=True)
        (dest/'born_inputs.txt').write_text(signature)
    if build_only:
        return

    def run(p):
        folder = copy/p
        if not folder.resolve().is_relative_to(copy):
            raise ValueError('channel outside private copy')
        marker = folder/'born_ok.txt'
        if not (resume and marker.is_file()):
            for f in ('events.lhe', 'mint_audit.dat', 'angular.weights', 'born.dat'):
                (folder/f).unlink(missing_ok=True)
            req = (folder/'input_app.txt').read_text()
            if [req.splitlines()[j].split()[0] for j in (7, 9, 10)] != ['2', 'all', '1']:
                raise ValueError(f'expected scalar generation at {p}')
            with (folder/'born_run.log').open('w') as out:
                subprocess.run(['../madevent_mintMC'], cwd=folder, env=env, input=req,
                               text=True, stdout=out, stderr=subprocess.STDOUT, check=True)
        rows = verify(src/p, folder, jobs[p])
        marker.write_text(signature)
        print(p, 'checked', len(rows), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, jobs if not only else [Path(only)]))


def read_scores(work, scratch, path, data, scores):
    src = (work/NAME/'SubProcesses').resolve()
    copy = (scratch/NAME/'SubProcesses').resolve()
    mapping = {key: i for i, key in enumerate(records(path))}
    result = np.zeros((len(scores), 3))
    if len(mapping) != len(scores):
        raise ValueError('duplicate event keys')
    for p, n in channels(src).items():
        take = np.array([mapping.pop(key) for key in records(src/p/'events.lhe')])
        if not (copy/p/'born_ok.txt').is_file() or len(take) != n:
            raise ValueError(f'unverified channel {p}')
        result[take] = verify(src/p, copy/p, n)
    if mapping:
        raise ValueError('unmatched events')
    np.testing.assert_array_equal(result[:, 0], data['isorh'])
    np.testing.assert_array_equal(result[:, 1], scores[:, 0])
    return result[:, 2]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--channel', help='optional single-channel smoke test')
    args = parser.parse_args()
    replay(args.work, args.scratch, args.jobs, args.resume, args.channel, args.build_only)
