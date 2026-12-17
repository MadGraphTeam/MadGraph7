#!/usr/bin/env python3
"""Recover the partonic scale on either side of the LHE mass adjustment.

Run only on a finished mode-3 export. Rebuild and replay in a fresh copy.
Check each assigned event and both unweighting audits against the originals.
Join jobs to the merged file by particle digest, not by channel order.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import filecmp
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
import lhe_audit
from analyse_histories import records
from signs import read_lhe

# Use the invariant definition after converting to shower masses. The
# production ISR shortcut assumes a massless emitted FKS parton. A large
# longitudinal boost can hide a nonzero beam mass in a relative tolerance
# on E - |pz|. The audit needs the actual on-shell four-vectors, including
# those mass terms. Keep generation and both pre-conversion checks intact.
POST_ISR = """      if (Hevents.and.orig_j.le.2) then
         block
         double precision total(0:3),ss,di,mij
         total=p(:,1)+p(:,2)
         ss=total(0)**2-sum(total(1:3)**2)
         di=total(0)*p(0,orig_i)-dot_product(total(1:3),p(1:3,orig_i))
         mij=2d0*(p(0,orig_i)*p(0,orig_j)-dot_product(p(1:3,orig_i),p(1:3,orig_j)))
         if (ss.le.0d0) error stop 'mass replay: nonpositive invariant'
         qafter=sqrt(max(0d0,2d0*di/ss*mij))
         end block
      endif
"""

EDITS = (
    ("      use mint_module\n      use process_module\n",
     """      use mint_module
      use process_module
      use deltar_first, only: resolution
      use weight_lines, only: first_scale,icontr_picked,momenta
"""),
    ("      type(fks_phase_space_point) phase_space\n",
     """      type(fks_phase_space_point) phase_space
      integer ii,jj,orig_i,orig_j
      common/fks_indices/ii,jj
      integer,save :: mr_unit=0
      double precision qm,qbefore,qafter,pdiff
"""),
    ("      call add_write_info(p_born,p,ybst_til_tolab,iconfig,Hevents,\n",
     """      if (.not.allocated(first_scale)) error stop 'mass audit: expected mode 3'
      orig_i=ii
      orig_j=jj
      qm=0d0
      qbefore=0d0
      qafter=0d0
      pdiff=0d0
      if (Hevents) then
         qm=resolution(momenta(:,:,icontr_picked),ii,jj)
         qbefore=resolution(p,ii,jj)
         pdiff=maxval(abs(p-momenta(:,1:nexternal,icontr_picked)))/max(1d0,maxval(abs(p)))
      endif
      call add_write_info(p_born,p,ybst_til_tolab,iconfig,Hevents,
"""),
    ("c Write-out the events\n",
     """      if (Hevents) qafter=resolution(p,orig_i,orig_j)
      if (mr_unit.eq.0) open(newunit=mr_unit,file='scale_after.dat',status='replace')
      write(mr_unit,*) merge(2,1,Hevents),orig_i,orig_j,first_scale(icontr_picked),qm,qbefore,qafter,pdiff
c Write-out the events
"""),
)


def instrument(source):
    text = source.read_text()
    card = (source.parent.parent / 'Source/run_card.inc').read_text()
    settings = re.findall(r'(?im)^\s*deltar_ordering\s*=\s*([^\s!]+)', card)
    if len(settings) > 1 or (settings and settings[0] not in ('0', '1', '2')):
        raise ValueError(f'unknown deltar_ordering in run_card.inc: {settings}')
    for before, after in EDITS:
        if settings in (['1'], ['2']):
            after = after.replace(',ii,jj)', ',ii,jj,1)').replace(',orig_i,orig_j)', ',orig_i,orig_j,1)')
            after = after.replace('      if (mr_unit.eq.0)', POST_ISR+'      if (mr_unit.eq.0)')
        if settings == ['2']:
            # Recompute the complement cap independently at each mass stage.
            # W and F share the same evolution ordering in the integrand.
            after = after.replace('first_scale,icontr_picked,momenta',
                                  'first_scale,icontr_picked,momenta,first_aux,ifold_cnt')
            after = after.replace('      integer ii,jj,orig_i,orig_j',
                                  '      logical cap_isr\n      integer ii,jj,orig_i,orig_j')
            after = after.replace('      orig_i=ii', """      cap_isr=.false.
      if (Hevents.and.jj.le.2) cap_isr=ifold_cnt(icontr_picked).le.first_aux
      orig_i=ii""")
            after = after.replace('         pdiff=maxval', """         if (cap_isr) then
            qm=min(qm,norm2(momenta(1:2,ii,icontr_picked)))
            qbefore=min(qbefore,norm2(p(1:2,ii)))
         endif
         pdiff=maxval""")
            after = after.replace('      if (mr_unit.eq.0)',
                                  '      if (cap_isr) qafter=min(qafter,norm2(p(1:2,orig_i)))\n'
                                  '      if (mr_unit.eq.0)')
        if text.count(before) != 1:
            raise ValueError(f'missing or repeated anchor {before!r}')
        text = text.replace(before, after)
    source.write_text(text)


def replay(export, dest, jobs, selected=None, batch=None):
    """Reproduce the physics points locally or with a synchronous batch runner.

    batch(private_export, channels) must finish generation in the private
    tree. Local and batch runs use identical byte and event checks.
    """
    original = export/'SubProcesses'
    info = [line.split() for line in (original/'nevents_unweighted').read_text().splitlines()]
    channels = {Path(path).parent: int(n) for path, n, *_ in info if int(n)}
    if selected:
        channels = {p: channels[p] for p in selected}
    if not channels or any(p.is_absolute() or '..' in p.parts for p in channels):
        raise ValueError('missing channels or unexpected layout')
    if export in dest.parents or dest.exists():
        raise ValueError('use a fresh output directory outside the original export')
    private = dest/'copy'/'SubProcesses'
    shutil.copytree(export, private.parent, symlinks=True)
    src = private/'write_event.f'
    if src.resolve().parent != private:
        raise ValueError('expected a local write_event.f')
    instrument(src)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MG7_MINT_AUDIT='1')
    env.pop('MG7_MC_DECISIONS', None)

    def build(proc):
        folder = private/proc
        if (folder/'write_event.f').resolve() != src or not folder.resolve().is_relative_to(private):
            raise ValueError('process outside private tree')
        (folder/'write_event.o').unlink(missing_ok=True)
        with (folder/'mass_build.log').open('w') as log:
            subprocess.run(['make', 'madevent_mintMC'], cwd=folder, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def prepare(path):
        folder = private/path
        if not folder.resolve().is_relative_to(private):
            raise ValueError('channel outside private tree')
        for f in ('events.lhe', 'mint_audit.dat', 'first_audit.dat', 'scale_after.dat'):
            (folder/f).unlink(missing_ok=True)
        request = (folder/'input_app.txt').read_text()
        if request.splitlines()[7].split()[0] != '2':
            raise ValueError('expected a step-2 request')
        if batch is None:
            with (folder/'mass_run.log').open('w') as log:
                subprocess.run(['../madevent_mintMC'], cwd=folder, env=env, input=request,
                               stdout=log, stderr=subprocess.STDOUT, check=True, text=True)

    def check_result(path):
        folder = private/path
        new = list(records(folder/'events.lhe'))
        old = list(records(original/path/'events.lhe'))
        if len(new) != channels[path] or new != old:
            raise ValueError(f'{path} replay changed event records')
        for f in ('mint_audit.dat', 'first_audit.dat'):
            if not filecmp.cmp(folder/f, original/path/f, shallow=False):
                raise ValueError(f'{path} {f} changed')
        data = np.loadtxt(folder/'scale_after.dat', ndmin=2)
        events = read_lhe(folder/'events.lhe')
        if (data.shape != (len(new), 8) or not np.isfinite(data).all()
                or not np.array_equal(data[:, 0], events.isorh)):
            raise ValueError(f'{path} invalid observer data')
        print(path, len(new), 'matched', flush=True)
        return list(zip(events.keys, data))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(build, sorted({p.parent for p in channels})))
        list(pool.map(prepare, channels))
        if batch is not None:
            batch(private.parent, channels)
        joined = {}
        for result in pool.map(check_result, channels):
            for key, row in result:
                if key in joined and not np.array_equal(joined[key], row):
                    raise ValueError('ambiguous particle digest')
                joined[key] = row
    path, = (export/'Events').glob('*/events.lhe.gz')
    merged = read_lhe(path)
    indices = [i for i, key in enumerate(merged.keys) if key in joined]
    if len(indices) != sum(channels.values()) or (not selected and len(indices) != len(merged.keys)):
        raise ValueError('event join failed')
    with (dest/'selected.csv').open('w') as f:
        out = csv.writer(f)
        out.writerow(('ievt', 'digest', 'kind', 'isorh', 'i', 'j', 'ceiling', 'selected',
                      'regenerated', 'shifted', 'momentum_error'))
        for i in indices:
            key = merged.keys[i]
            out.writerow((i, key.hex(), merged.kind[i], *joined[key]))
    print('jobs', len(channels), 'events', len(indices),
          hashlib.sha256(b''.join(merged.keys[i] for i in indices)).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--channel', type=Path, action='append', help='restrict a smoke test to this directory')
    arg = parser.parse_args()
    replay(arg.export.resolve(), arg.dest.resolve(), arg.jobs, arg.channel)
