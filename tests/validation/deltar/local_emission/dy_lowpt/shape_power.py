#!/usr/bin/env python3
"""Paired fixed-coupling test of the actual DY endpoint modification.

Start with the recorded weak DY exports and their step-0 grids. Overwrite
only private copies with the current template. At every X and Y draw undo
the restoration profile using the *same* two lists and recombine. The
first three columns keep the independently sampled X-real and unshowered
F0, Y checks. Column six now contains the nine integral diagnostics below.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'integrand')]
from low_integrand import EDGES, driver, probe
from restoration_replay import execute, FILES, TEMPLATE, sha
from weighted_moments import read_moments

NAMES = ('credit_loss', 'empty_gain', 'emitted_gain', 'limit', 'raw_loss', 'changed_mass',
         'abs_gain', 'above', 'inactive')
DECLARE = """
      type(ordered_debit) :: undone
      double precision,allocatable :: before(:,:)
      double precision plain,removed,sub_shift,unit_credit,xgap,logx,ab_gain,w0_before,zero_tag
      double precision,parameter :: lambda=2d0**(-LEVEL)
"""
SAVE = """
         allocate(before(na,ny))
         call undone%reset(na,ny)
         removed=0d0
         sub_shift=0d0
"""
LOSS = """
                        if (projected(a).ne.plain) then
                           if (res(a).le.q0.or.res(a).ge.deltar_pt0.or.q0.ne.deltar_qcut)
     $                          error stop 'profile escaped its window'
                           if (abs(alpha/(0.118d0*lambda)-1d0).gt.1d-12) error stop 'coupling'
                           if (any(abs(parton_pdg_uborn(1:2,jb,is)).gt.6)) error stop 'DY beams'
                           xgap=(res(a)-q0)/(deltar_pt0-q0)
                           logx=-log(xgap)
                           zero_tag=logx**2
                           if (deltar_isr_shape.eq.2)
     $                          zero_tag=zero_tag+2d0*log(2d0*sqrt(momenta(0,1,is)*momenta(0,2,is))
     $                                 /(deltar_pt0-q0))*(logx+xgap-1d0)
                           zero_tag=0.118d0*(8d0/3d0)/pi*zero_tag
                           if (abs(exp(-lambda*zero_tag)-projected(a)/plain).gt.2d-12)
     $                          error stop 'independent profile check'
                           call undone%restore(t,ends(1),res(a),plain-projected(a),v1,v2,unit_credit,sub_shift)
                           removed=removed+unit_credit
                           drw(4,6)=drw(4,6)+plain*zero_tag/lambda
                           drw(5,6)=drw(5,6)+(plain-projected(a))/lambda**2
                           drw(6,6)=drw(6,6)+plain/lambda
                        else
                           drw(9,6)=drw(9,6)+abs(plain)/lambda
                        endif
"""
BASE = """
         undone%emission=undone%emission+ordered%emission
         undone%no_emission=undone%no_emission+ordered%no_emission
         call combine_first(born(ib),base-removed,ends,t,hazard,strength,before,w0_before,h,empty,debit,
     $                      half_diff+sub_shift,deltar_screen,neg_survival,undone)
"""
CHECK = """
         ab_gain=removed+abs(w0_before)-abs(w0)+sum(abs(before)-abs(radiative))
         before=radiative-before
         if (abs(sum(before)+w0-w0_before-removed).gt.1d-10*max(1d-24,abs(base),sum(abs(radiative)),abs(removed)))
     $        error stop 'paired restoration fails signed sum'
         if (ab_gain.lt.-1d-10*max(1d-24,abs(base),sum(abs(radiative)),abs(removed))) error stop 'larger unsigned mass'
         drw(1,6)=drw(1,6)+removed/lambda**2
         drw(2,6)=drw(2,6)+(w0-w0_before)/lambda**2
         drw(3,6)=drw(3,6)+sum(before)/lambda**3
         drw(7,6)=drw(7,6)+ab_gain/lambda**2
         drw(8,6)=drw(8,6)+sum(abs(before),mask=t.ge.deltar_pt0)/lambda
         deallocate(before)
"""


def prepare(root, level, k, shape):
    sp = root / 'SubProcesses'
    if any(sha(sp / name) != digest for name, digest in driver.PIN.items()):
        raise ValueError("unrecognized weak source")
    if level != min(k, 5):
        raise ValueError("unexpected training process")
    # Check before using replaceable files from the working tree.
    for name in FILES:
        shutil.copyfile(TEMPLATE / name, root / name)
    coupling = root / 'Source/alfas_functions.f'
    if k > 5:
        if coupling.is_symlink():
            raise ValueError('unexpected external coupling file')
        coupling.write_text(probe.replace(coupling.read_text(),
            'ALPHAS=0.0036875000000000d0 ! fixed coupling test',
            f'ALPHAS={0.118*2**-k:.19f}d0 ! fixed coupling test'))
    card = root / 'Source/run_card.inc'
    if 'DELTAR_ISR_SHAPE' in card.read_text():
        raise ValueError("expected pre-profile include")
    with card.open('a') as stream:
        stream.write(f"\n      DELTAR_ISR_SHAPE = {shape}\n")
    execute(root / 'Source', ['make', '-j1', '../lib/libgeneric.a'], 'rebuild.log')
    pins = {n: sha(root / n) for n in FILES}
    pins.update(measurement=sha(Path(__file__)), alphas=sha(coupling), card=sha(card),
                k=k, shape=shape)
    probe.instrument(sp, pins={n: sha(sp / n) for n in driver.PIN}, restored=True)
    source = sp / 'deltar_local.f'
    s = source.read_text()
    for anchor, value in [
        ('[10d0,20d0,30d0,50d0,75d0,100d0,150d0,200d0]', '['+','.join(f'{q:g}d0' for q in EDGES)+']'),
        ('      integer irbin', DECLARE.replace('LEVEL', str(k))+'      integer irbin'),
        ('         half_diff=0d0', SAVE+'         half_diff=0d0'),
        ('                  drw(irbin,1)=drw(irbin,1)+r(a)',
         '                  if (born(ib).le.0d0.or.res(a).gt.q0) drw(irbin,1)=drw(irbin,1)+r(a)'),
        ('                        if (deltar_isr_shape.ne.0',
         '                        plain=projected(a)\n                        if (deltar_isr_shape.ne.0'),
        ('                        call ordered%restore(', LOSS+'                        call ordered%restore('),
        ('         call combine_first(born(ib),base,', BASE+'         call combine_first(born(ib),base,'),
        ('         first_norms(16)=', CHECK+'         first_norms(16)='),
        ('                  drw(irbin,6)=drw(irbin,6)+0.5d0*h(a,p)', '')]:
        s = probe.replace(s, anchor, value)
    if max(map(len, s.splitlines())) > 132:
        raise ValueError("long fixed-form instrumentation")
    source.write_text(s)
    pins['instrumented'] = sha(source)
    return pins


def measure(work, dest, k, shape, points, iterations, seed):
    src = work / 'runs' / f'dy_w{min(k,5)}n'
    stage, = (work / 'workers').glob(f'lr_{src.name}_mint0_*')
    driver.run(src, stage/'real/SubProcesses', 'dy', dest, seed, points, iterations,
               prepare=lambda copy, level: prepare(copy, level, k, shape))


def analyse(path, used):
    meta = json.loads((path/'run.json').read_text())
    pins = meta['pins']
    k, shape = pins['k'], pins['shape']
    if (pins['measurement'] != sha(Path(__file__)) or meta['procedure'] != sha(probe.PROCEDURE)
            or len(meta['channels']) != 8 or len({c['name'] for c in meta['channels']}) != 8):
        raise ValueError('incompatible archive')
    obs = []
    for row in meta['channels']:
        f = path / row['data']
        if sha(f) != row['digest'] or f.with_suffix('').exists() or row['seed'] in used:
            raise ValueError('unverified or repeated input')
        used.add(row['seed'])
        obs.append(read_moments(f.with_suffix(''), meta['iterations']))
    n = sum(c.n for c in obs)
    mean, cov = sum(c.mean for c in obs), sum(c.covariance for c in obs)
    lam = 2.**-k
    stats = dict(shape=shape, k=k, lam=lam, n=n)
    for i, key in enumerate(NAMES):
        stats[key] = mean[45+i]
        stats[key+'_se'] = math.sqrt(max(0., cov[45+i, 45+i]))
    a = np.eye(63).reshape(7,9,63)
    xy = (a[2]+a[1]-a[0])[1:]/lam
    z, c = xy @ mean, xy @ cov @ xy.T
    stats['chi2_xy'] = z @ np.linalg.solve(c, z)
    stats['ndf'] = len(z)
    stats['balance'] = stats['credit_loss']-stats['empty_gain']-lam*stats['emitted_gain']
    # A nonnegative bounded profile gives a draw-wise inequality.
    if (abs(stats['balance']) > 1.e-6 or stats['above'] > 1.e-6 or
            not 0 <= stats['credit_loss'] <= stats['raw_loss'] <= stats['limit']+1.e-8):
        raise ValueError(f'failed support or rate check: {stats}')
    return stats


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--seed', type=int, default=892814)
    ap.add_argument('--points', type=int, default=3500)
    ap.add_argument('--iterations', type=int, default=3)
    ap.add_argument('--levels', type=int, nargs='+', choices=range(2, 10), default=[8, 6, 4, 2])
    ap.add_argument('--shape', type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    os.environ.update(MG7_MINT_AUDIT='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    args.out.mkdir(parents=True, exist_ok=False)
    used = set()
    for index, k in enumerate(args.levels):
        path = args.out / f'L{k}'
        measure(args.work, path, k, args.shape, args.points, args.iterations, args.seed+10*k)
        stats = analyse(path, used)
        with (args.out/'power.csv').open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=stats, lineterminator='\n')
            if not index:
                writer.writeheader()
            writer.writerow(stats)
        print(stats, flush=True)
