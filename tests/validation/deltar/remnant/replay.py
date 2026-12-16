#!/usr/bin/env python3
"""Replay the scalar step-2 event generation of an export in a PRIVATE copy
with the read-only remnant hooks of rr_module.f, and assert that every
channel writes byte-identical LHE event records.

The export and the repository are never modified. With --trace, the current
sign observer of the parent directory (../trace_signs.py, ../sign_trace.f,
including its jet-cut fields) is applied on top, and its trace.npz is saved
for the changed_remnant cross-check and the native Δr bookkeeping.

Usage: python3 replay.py EXPORT OUT [--jobs 4] [--trace]
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from hashlib import blake2b
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCES = ('driver_mintMC.f', 'deltar_mint.f', 'fks_singular.f', 'mint_module.f90',
           'genps_fks_radiation.f', 'cuts.f')
OUTPUTS = ('rr_trials.dat', 'rr_events.dat', 'rr_info.dat', 'sign_borns.dat',
           'sign_pairs.dat', 'sign_trace.dat')

MINT_ACCESSOR = '''
  subroutine rr_mint_dim(kdim,xcur,vcur,base,r,nfold_out,nint_out,grid)
    ! remnant validation accessor: current fold coordinate and its MINT
    ! factor exactly as get_random_x_next_fold forms them. Read only.
    implicit none
    integer, intent(in) :: kdim
    double precision, intent(out) :: xcur,vcur,r
    integer, intent(out) :: base,nfold_out,nint_out
    double precision, intent(out) :: grid(0:)
    integer :: nintcurr
    double precision :: dx
    nintcurr=nint_used/ifold(kdim)
    dx=xgrid(icell(kdim),kdim,ichan)-xgrid(icell(kdim)-1,kdim,ichan)
    vcur=dx*nintcurr
    xcur=xgrid(icell(kdim)-1,kdim,ichan)+rand(kdim)*dx
    base=ncell(kdim)
    r=rand(kdim)
    nfold_out=ifold(kdim)
    nint_out=nint_used
    grid(0:nint_used)=xgrid(0:nint_used,kdim,ichan)
  end subroutine rr_mint_dim

'''


def records(path):
    """Event fingerprints (blake2b-24 of all rows between <event> tags, the
    same digest as ../analyse_histories.records) and XWGTUP of each event."""
    keys, weights = [], []
    with path.open('rb') as f:
        for line in f:
            if line.strip() != b'<event>':
                continue
            h = blake2b(digest_size=24)
            first = None
            for row in f:
                if row.strip() == b'</event>':
                    keys.append(h.digest())
                    weights.append(float(first.split()[2]))
                    break
                if first is None:
                    first = row
                h.update(row)
            else:
                raise ValueError(f'{path}: truncated event')
    return keys, weights


def insert(path, edits):
    text = path.read_text()
    for anchor, line, before in edits:
        if text.count(anchor) != 1:
            raise ValueError(f'{path.name}: incompatible source near {anchor!r}')
        text = text.replace(anchor, line + '\n' + anchor if before else anchor + '\n' + line)
    path.write_text(text)


def instrument(private, trace):
    insert(private / 'deltar_mint.f', [
        ('      subroutine deltar_apply(born,xbjrk,valid)', '      use remnant_rb, only: rr_point', False),
        ('      deltar_scale_owner=0', '      call rr_point()', False)])
    p = private / 'deltar_mint.f'
    p.write_text((HERE / 'rr_module.f').read_text() + '\n' + p.read_text())
    insert(private / 'driver_mintMC.f', [
        ('      use deltar_mint, only: deltar_check,deltar_report', '      use remnant_rb, only: rr_event', False),
        ('               call select_native_event(event_weight,x,weight)', '               call rr_event(vn)', False),
        ('      use deltar_mint, only: deltar_apply', '      use remnant_rb, only: rr_set_x', False),
        ('         call update_vegas_x(xx,x_local)', '         call rr_set_x(x_local(ndim-2:ndim))', False),
        ('            x_local=point%x_local', '            call rr_set_x(x_local(ndim-2:ndim))', False)])
    insert(private / 'fks_singular.f', [
        ('      subroutine compute_collinear_counter_term(replace_MC_subt)',
         '      use remnant_rb, only: rr_mark,rr_capture', False),
        ('      double precision one,s_c,fks_Sij,fx_c,deg_xi_c,deg_lxi_c,wgt1,wgt3,g22,replace_MC_subt',
         '      double precision rr_local', False),
        ('          wgt1=wgt1-amp_split(iamp)*s_c*f_c/g22', '          rr_local=wgt1', False),
        ('        if (wgt1.ne.0d0 .or. wgt3.ne.0d0) call add_wgt(5,orders,wgt1,0d0,wgt3)',
         '        call rr_mark()', True),
        ('        if (wgt1.ne.0d0 .or. wgt3.ne.0d0) call add_wgt(5,orders,wgt1,0d0,wgt3)',
         '        if (y_ij_fks_ev.gt.1d0-deltaS) call rr_capture(iamp,wgt1,wgt3,rr_local,g22)', False),
        ('      subroutine include_PDF_and_alphas', '      use remnant_rb, only: rr_pdf', False),
        ('            parton_iproc(j,i)=parton_iproc(j,i) * wgt_wo_pdf\n         enddo',
         '         if (itype(i)==5) call rr_pdf(i,mu2_r,mu2_f,mu2_q)', False)])
    insert(private / 'mint_module.f90', [
        ('  integer, public :: native_mc_capacity=1', '  public :: rr_mint_dim', False),
        ('  subroutine get_mint_wgt(x,vol)', MINT_ACCESSOR, True),
        ('       call compute_integrand(fun,x,vol)\n       call increase_gen_counters_middle(vn)',
         '       call rr_trial_hook(vn,upper_bound,f(1))', False),
        ('       new_point=.true.\n       if (vn.eq.1) then\n          call get_random_cell_flat(x,vol)',
         '       call rr_begin_hook()', True)])
    a = '     $     use_symmetric_isr_mapping,fsr_born_cutoff_factor'
    insert(private / 'genps_fks_radiation.f',
           [(a, '     $     ,get_isr_radiation_bounds,isr_xi_hat_log', False)])
    if trace:
        sys.path.insert(0, str(HERE.parent))
        import trace_signs  # current parent observer, jet-cut fields included
        trace_signs.instrument(private)
        return trace_signs.FIELDS + trace_signs.CUT_FIELDS
    return None


def run(export, out, jobs, trace):
    export, out = export.resolve(), out.resolve()
    original = export / 'SubProcesses'
    if export in out.parents or out == export or out.exists() or out.is_relative_to(REPO):
        raise ValueError('use a fresh destination outside the export and the repository')
    lines = [l.split() for l in (original / 'nevents_unweighted').read_text().splitlines()]
    channels = {Path(path).parent: int(n) for path, n, *_ in lines if int(n)}
    if not channels or any(p.is_absolute() or '..' in p.parts for p in channels):
        raise ValueError('unexpected channel layout')
    for p in channels:
        req = (original / p / 'input_app.txt').read_text().splitlines()
        if [req[i].split()[0] for i in (7, 9, 10)] != ['2', 'all', '1']:
            raise ValueError(f'{p}: expected scalar (vector size 1) step-2 generation of all')
    out.mkdir(parents=True)
    dest = out / 'replay'
    shutil.copytree(export, dest, symlinks=True)
    private = dest / 'SubProcesses'
    for name in SOURCES:
        if (private / name).resolve().parent != private.resolve():
            raise ValueError('expected local source files')
    fields = instrument(private, trace)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MG7_MINT_AUDIT='0')
    env.pop('MG7_MC_DECISIONS', None)

    def build(proc):
        with (private / proc / 'rr_build.log').open('w') as log:
            subprocess.run(['make', '-j1',
                            '--eval=fks_singular.o cuts.o: deltar_mint.o',
                            '--eval=deltar_mint.o: mint_module.o genps_fks_radiation.o '
                            'scale_module.o fks_phase_space_data.o',
                            'madevent_mintMC'], cwd=private / proc, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def generate(p):
        folder = private / p
        if not folder.resolve().is_relative_to(private.resolve()):
            raise ValueError('channel outside private copy')
        (folder / 'events.lhe').unlink()
        for f in OUTPUTS:
            (folder / f).unlink(missing_ok=True)
        salt = zlib.crc32(str(p).encode())
        with (folder / 'rr_run.log').open('w') as log:
            subprocess.run(['../madevent_mintMC'], cwd=folder, env=dict(env, RR_SALT=str(salt)),
                           input=(folder / 'input_app.txt').read_text(), stdout=log,
                           stderr=subprocess.STDOUT, text=True, check=True)
        old, _ = records(original / p / 'events.lhe')
        new, wgt = records(folder / 'events.lhe')
        if len(old) != channels[p] or old != new:
            raise AssertionError(f'{p}: changed LHE events or count')
        nev = len((folder / 'rr_events.dat').read_text().splitlines())
        if nev != len(new):
            raise AssertionError(f'{p}: {nev} rr event records for {len(new)} events')
        data = None
        if fields:
            data = np.loadtxt(folder / 'sign_trace.dat', ndmin=2)
            if data.shape != (len(new), len(fields)) or not np.isfinite(data).all():
                raise AssertionError(f'{p}: bad sign trace')
        print(p, len(new), 'identical', flush=True)
        return new, wgt, data

    with ThreadPoolExecutor(max_workers=jobs) as w:
        list(w.map(build, sorted({p.parent for p in channels})))
        results = list(w.map(generate, channels))
    keys = [k for r in results for k in r[0]]
    if len(set(keys)) != len(keys):
        raise AssertionError('ambiguous event fingerprints')
    fp = hashlib.sha256(b''.join(keys)).hexdigest()
    (out / 'channels.txt').write_text(''.join(f'{p} {n}\n' for p, n in channels.items()))
    (out / 'fingerprint.txt').write_text(fp + '\n')
    np.savez_compressed(out / 'lhe.npz', digest=np.array(keys, dtype='V24'),
                        xwgtup=np.concatenate([r[1] for r in results]))
    if fields:
        data = np.concatenate([r[2] for r in results])
        np.savez_compressed(out / 'trace.npz', digest=np.array(keys, dtype='V24'),
                            **dict(zip(fields, data.T, strict=True)))
    print('total', len(keys), 'events identical; fingerprint', fp, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('export', type=Path)
    a.add_argument('out', type=Path)
    a.add_argument('--jobs', type=int, default=4)
    a.add_argument('--trace', action='store_true',
                   help='also apply the parent sign observer (../trace_signs.py)')
    args = a.parse_args()
    run(args.export, args.out, args.jobs, args.trace)
