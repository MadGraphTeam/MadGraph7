#!/usr/bin/env python3
"""Extra trials on the selected proposal row without changing a hard draw."""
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
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse_histories import records
from paired_export import change


def instrument(private):
    """Hook the existing scalar paired export, leaving original marks alone."""
    master, adapter = (private/name for name in ('fks_singular.f', 'deltar_mint.f'))
    if any(p.is_symlink() for p in (master, adapter)):
        raise ValueError('expected local sources')
    text = master.read_text()
    for anchor, new in [
        ('      module angular_joint\n',
         '      module angular_joint\n      use repeat_mark\n'),
        ('      cached_rc=-1\n', '      cached_rc=-1\n      call reset_marks(m)\n'),
        ('      if (v.eq.1) return\n', '      mark_view=v\n      if (v.eq.1) return\n'),
        ("      if (unit.eq.0) open(newunit=unit,file='angular.weights',",
         "      call repeat_for_selected(i,j,H_event(i),unwgt(j,i),scores)\n"
         "      if (unit.eq.0) open(newunit=unit,file='angular.weights',")]:
        text = change(text, anchor, new)
    master.write_text((HERE/'repeat_mark.f').read_text()+'\n'+text)
    text = adapter.read_text()
    anchor = '      use angular_joint, only: fixed_owner,cached_rc,cached_pt,cached_max\n'
    text = change(text, anchor, '      use repeat_mark, only: record_set\n'+anchor)
    mark = """         call record_set(nb,is,js,s,n,owner(:n),row(:n),
     $        h(:n),q(:n),damping(:n),r,ids,col,p,ebeam,start,VALUE)
"""
    text = change(text, '         if (rc.eq.2) then\n',
                  '         if (rc.eq.2) then\n'+mark.replace('VALUE', '0d0'))
    anchor = '         if (maxval(pt).gt.minval(q(:n))) nmarked=nmarked+1\n'
    text = change(text, anchor, """         if (.not.deltar_guard.or.cap.ne.0d0)
     $      error stop 'expected guarded zero ceiling'
"""+mark.replace('VALUE', 'pt(1)')+anchor)
    adapter.write_text(text)


def jobs(sub):
    sub = sub.resolve()
    channels = {}
    for line in (sub/'nevents_unweighted').read_text().splitlines():
        filename, n, *_ = line.split()
        p = Path(filename).parent
        if p.is_absolute() or '..' in p.parts or not (sub/p).resolve().is_relative_to(sub):
            raise ValueError(f'unsafe channel {p}')
        if int(n):
            channels[p] = int(n)
    if sum(channels.values()) != 100000:
        raise ValueError('expected the complete 100k sample')
    return channels


def replay(work, scratch, level, workers, ns, nh, resume=False, only=None, build_only=False):
    case = f'top_angleweak{level}'
    reference = (work/case).resolve()
    copy = (scratch/case).resolve()
    if (copy == reference or reference in copy.parents or copy in reference.parents
            or min(ns, nh) < 2 or ns % 2 or nh % 2):
        raise ValueError('use separate directories and positive even counts')
    source, private = reference/'SubProcesses', copy/'SubProcesses'
    channels = jobs(source)
    if only is not None:
        channels = {Path(only): channels[Path(only)]}
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MG7_MINT_AUDIT='1')
    env.pop('MG7_MC_DECISIONS', None)
    # Never use a pre-existing directory unless its inputs match this run.
    digest = hashlib.sha256()
    for f in (Path(__file__), HERE/'repeat_mark.f', source/'fks_singular.f',
              source/'deltar_mint.f', source/'deltar_shower.cc', source/'nevents_unweighted'):
        digest.update(f.read_bytes())
    identifier = f'{reference}\n{level} {ns} {nh} {digest.hexdigest()}\n'
    if resume:
        if (copy/'repeat_inputs.txt').read_text() != identifier:
            raise ValueError('resume requires the original code and parameters')
    else:
        shutil.copytree(reference, copy, symlinks=True)
        instrument(private)
        for d in sorted({p.parent for p in jobs(source)}):
            folder = private/d
            if not folder.resolve().is_relative_to(private):
                raise ValueError('process outside private copy')
            with (folder/'repeat_build.log').open('w') as out:
                subprocess.run(['make', '-j1', '--eval=deltar_mint.o: fks_singular.o',
                                'madevent_mintMC'], cwd=folder, env=env, stdout=out,
                               stderr=subprocess.STDOUT, check=True)
        (copy/'repeat_inputs.txt').write_text(identifier)

    if build_only:
        return

    def job(p):
        folder, original = private/p, source/p
        if not folder.resolve().is_relative_to(private):
            raise ValueError('channel outside private copy')
        marker = folder/'repeat_ok.txt'
        if not (resume and marker.is_file()):
            for name in ('events.lhe', 'angular.weights', 'mint_audit.dat', 'repeated.dat'):
                (folder/name).unlink(missing_ok=True)
            seed = int.from_bytes(hashlib.sha256(f'aux-{level}-{p}'.encode()).digest()[:8],
                                  'big') % 2147483646 + 1
            (folder/'replicas.in').write_text(f'{seed} {ns} {nh}\n')
            request = (folder/'input_app.txt').read_text()
            if [request.splitlines()[j].split()[0] for j in (7, 9, 10)] != ['2', 'all', '1']:
                raise ValueError(f'not a scalar step-2 job {p}')
            with (folder/'repeat_run.log').open('w') as out:
                subprocess.run(['../madevent_mintMC'], env=env, cwd=folder, input=request,
                               text=True, stdout=out, stderr=subprocess.STDOUT, check=True)
        for name in ('angular.weights', 'mint_audit.dat'):
            if (folder/name).read_bytes() != (original/name).read_bytes():
                raise ValueError(f'changed {name} in {p}')
        if list(records(folder/'events.lhe')) != list(records(original/'events.lhe')):
            raise ValueError(f'changed events in {p}')
        obs = np.loadtxt(folder/'repeated.dat', ndmin=2)
        if obs.shape != (channels[p], 19) or not np.isfinite(obs).all():
            raise ValueError(f'missing extra marks in {p}')
        np.testing.assert_array_equal(obs[:, 2], np.where(
            obs[:, 1] > 0., np.where(obs[:, 0] == 1, ns, nh), 0))
        marker.write_text(identifier)
        print(level, p, len(obs), 'matched', int(obs[:, 2].sum()), 'trials',
              int(obs[:, 3].sum()), 'declined', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, channels))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('level', type=int, choices=range(4, 9))
    parser.add_argument('--ns', type=int, default=8)
    parser.add_argument('--nh', type=int, default=1024)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--channel', help='smoke test only, e.g. P0_gg_ttx/GF1.0_1')
    args = parser.parse_args()
    replay(args.work, args.scratch, args.level, args.jobs, args.ns, args.nh,
           args.resume, args.channel, args.build_only)
