#!/usr/bin/env python3
"""Identify the signed terms reaching the Drell-Yan handoff at each Born point.

Use fresh private imode=1 draws. Query the fitted Delta probability only on
the ordinary folds and keep probne=1 for the actual mode-3 weights. The
counterfactual reference applies the same MG empty probability to S_Delta.
balance_events.py and balance_summary.py compare with the actual Delta shower.
The probe keeps signs, ordinary-fold and proposal weights, and correlations
within each MINT draw. Columns 1, 2, 3 and 6 hold the four Born categories.
Columns 4 and 5 retain the sums of F and W after packing the tail counters.
The independent total S0 resides in column 7. See project() for contrasts.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paired_transfer as pt
import same_grid
from compare_dy import save
from probe import replace
from weighted_moments import read_moments

GROUPS = ('central','middle','forward','heavy')
KEYS = ('N','H_Delta','N_empty','H_Delta_empty','hard_debit','remnant_debit',
        'C_debit','D2_C_debit','S0_D2')
BLOCK = """
      double precision p_native(fks_configs,4)
      common/dr_p_delta/p_native
"""
DELTA = """
      integer dr_sector, dr_fold, dr_if, bits, old_bits
      common/c_NFKSPROCESS/dr_sector
      common/cfl/dr_fold,dr_if
      common/c_MCcntcalled/bits
      include 'nFKSconfigs.inc'
"""+BLOCK
DELTA_CALL = """
         if (deltar_mode.eq.3.and.imode.eq.1.and..not.first_proposal) then
            if (dr_if.lt.1.or.dr_if.gt.4) error stop 'not four ordinary folds'
            old_bits=bits
            call compute_delta(p,p_native(dr_sector,dr_if))
            bits=old_bits
            if (probne.ne.1d0) error stop 'non-unit matching probability'
         endif
"""
DECLARE = BLOCK+"""
      double precision c_raw(2),c_paid(2),fixed_f(2),e0,h_ref,plain,yborn
      double precision v_h,v_f,v_c,v_old,ysum
      integer group,ig,kk,rr,col
      double precision,parameter :: highcuts(4)=[2d0,3d0,5d0,10d0]
      double precision high_c(2,4),part
"""
CLEAR = """
         high_c=0d0
         h_ref=0d0
         c_raw=0d0
         c_paid=0d0
         fixed_f=0d0
"""
X = """
               do a=1,na
                  h_ref=h_ref+(r(a)-m(a))*p_native(sec(a),f)
               enddo
"""
END = """
         e0=0.5d0*sum(empty)
         v_h=0.5d0*dot_product(empty,debit(2:1:-1))
         v_f=0.5d0*dot_product(empty,fixed_f(2:1:-1))
         v_c=0.5d0*dot_product(empty,c_paid(2:1:-1))
         v_old=0.5d0*dot_product(empty,c_raw(2:1:-1))
         ysum=e0*nlo(ib)-v_h-v_f-v_c
         if (abs(ysum-w0).gt.1d-10*max(1d-25,norm,abs(w0),abs(v_h),abs(v_f),abs(v_c)))
     $      error stop 'S0 balance failure'
c        The ordinary hard remnant can carry a signed real weight.
c        The extra C term uses only a positive target and unit cap.
         if (v_c.gt.v_old.or.v_c.lt.0d0) then
            write(*,*) 'Unexpected C term',v_c,v_old,v_f,norm
            error stop 'expected a positive transfer'
         endif
         if (v_f.lt.-1d-15*norm)
     $      write(*,*) 'Signed fixed remnant',v_f,norm,v_c,v_old
         group=6
         if (is.ne.0.and.q0.eq.1d0) then
            group=2
            yborn=0.5d0*abs(log(bjx(1,is)/bjx(2,is)))
            if (yborn.lt.0.5d0) group=1
            if (yborn.ge.3.5d0) group=3
         else if (is.eq.0.and.abs(nlo(ib))+abs(h_ref).gt.1d-10*norm) then
            error stop 'DY: input outside Born support'
         endif
         drw(:,group)=drw(:,group)+[nlo(ib),h_ref,e0*nlo(ib),e0*h_ref,v_h,v_f,v_old,v_c,w0]
c        Tail counters are zero-sum additions to the total F and W bins.
c        Separate groups let us reconstruct any inclusive combination.
         ig=min(4,group)
         do kk=1,4
            col=4+(kk-1)/2
            rr=1+ig+4*mod(kk-1,2)
            part=0.5d0*dot_product(empty,high_c(2:1:-1,kk))
            drw(rr,col)=drw(rr,col)+part
            drw(1,col)=drw(1,col)-part
         enddo
"""


def observe(sp, level=None):
    if level is not None:
        raise ValueError("physical settings required")
    card = pt.grid.run_card_settings((sp.parent/'Source/run_card.inc').read_text())
    if (card['ordered'] or card['qcut']!=1. or card['isr_shape']!=2 or not card['running']
            or card['run_hard'] or card['evolution'] not in (1,3)):
        raise ValueError('use the D2 physical sample')
    pins = {name:pt.sha(pt.TEMPLATE/'SubProcesses'/name) for name in pt.PIN}
    if not (card['pt0']==2. and card['screen']==1 and card['kernel']==2
            and card['isr_restore'] and card['shared']==0. and card['sudakov_remnant']):
        raise ValueError('expected positive, unshared physical prescription')
    native = pins.copy()
    if card['evolution']==1:
        if not card['born_scales']:
            raise ValueError('same-grid diagnostic requires the Born scale')
        local = pt.TEMPLATE/'SubProcesses/deltar_local.f'
        import hashlib
        pins['deltar_local.f']=hashlib.sha256(same_grid.change(local.read_text()).encode()).hexdigest()
    elif card['born_scales']:
        raise ValueError('nominal prescription uses real scales')
    pt.probe.instrument(sp,pins=pins)
    fks = sp/'fks_singular.f'
    if fks.is_symlink() or pt.sha(fks) != pt.sha(pt.TEMPLATE/'SubProcesses/fks_singular.f'):
        raise ValueError('unknown counterterm source')
    call = ("         if (deltar_mode.ne.3.or.imode.eq.0) call compute_delta(p,\n"
            "     $        probne,deltar_mode.eq.3.and.imode.eq.0)")
    source = replace(fks.read_text(), "      subroutine compute_MC_subt_term(p,p_cms,probne)",
                     "      subroutine compute_MC_subt_term(p,p_cms,probne)\n      use weight_lines, only: first_proposal")
    source = replace(source,"      if(timing_sampled)call timing_enter(timing_mc)",
                     DELTA+"      if(timing_sampled)call timing_enter(timing_mc)")
    fks.write_text(replace(source,call,call+DELTA_CALL))
    file = sp/'deltar_local.f'
    source = file.read_text()
    for old,new in [
        ('      subroutine local_reset()', "      subroutine local_reset()\n      include 'nFKSconfigs.inc'"+BLOCK+
         '      p_native=1d0'),
        ('      integer irbin',DECLARE+'      integer irbin'),
        ('         half_diff=0d0',CLEAR+'         half_diff=0d0'),
        (pt.probe.X,X), (pt.probe.Y,'               drw(1,5)=drw(1,5)+radiative(a,p)\n'),
        (pt.probe.F,'\n                  drw(1,4)=drw(1,4)+fin(a)\n'),
        ('                     fx2=fin(a)*v2','                     fx2=fin(a)*v2\n                     fixed_f=fixed_f+[fx1,fx2]'),
        ('                        if (deltar_isr_shape.ne.0',
         '                        plain=projected(a)\n                        if (deltar_isr_shape.ne.0'),
        ('                        call ordered%restore(', '''                        do kk=1,4
                           if (res(a).ge.highcuts(kk)) high_c(:,kk)=high_c(:,kk)+plain*[v1,v2]
                        enddo
                        c_raw=c_raw+plain*[v1,v2]
                        c_paid=c_paid+projected(a)*[v1,v2]
                        call ordered%restore('''),
        ('         first_norms(16)=',END+'         first_norms(16)=')]:
        source = replace(source,old,new)
    if max(map(len,source.splitlines()))>132:
        raise ValueError('fixed form line too long')
    file.write_text(source)
    return dict(native=native,input=pins,observer=pt.sha(file),delta=pt.sha(fks),
                procedure=pt.sha(pt.probe.PROCEDURE),script=pt.sha(Path(__file__)))


def project(means,cov):
    cells = np.eye(63).reshape(7,9,63)
    tails = cells[3:5,1:].reshape(4,4,63).transpose(1,0,2)
    mat = np.concatenate([cells[[0,1,2,5]], tails], axis=1)
    result=[]
    for group,row in [*zip(GROUPS,mat),('light',mat[:3].sum(axis=0)),('all',mat.sum(axis=0))]:
        n,h,ne,he,hd,fd,cd,sd,w,c2,c3,c5,c10=row
        terms = dict(zip(KEYS,row[:len(KEYS)]))
        terms.update(C_1_2=cd-c2, C_1_2_D2=sd-c2, C_ge2=c2, C_2_3=c2-c3,
                     C_3_5=c3-c5, C_5_10=c5-c10, C_ge10=c10, gap_full_IR=he-hd-fd-c2)
        terms.update(S_Delta=n-h, S_Delta_empty=ne-he,
                     S0_unprofiled=w+sd-cd, S0_projected=w+sd,
                     direct=he-hd-fd, gap_D2=w-ne+he,
                     gap_unprofiled=w+sd-cd-ne+he, C_return=cd-sd,
                     closure=ne-hd-fd-sd-w)
        for name,vec in terms.items():
            result.append(dict(group=group,term=name,pb=vec@means,
                               se_pb=math.sqrt(max(0.,vec@cov@vec))))
    if any(abs(r['pb'])>1.e-7 for r in result if r['term']=='closure'):
        raise ValueError('inconsistent rate balance')
    if abs((mat[:,8].sum(axis=0)-cells[6,0])@means)>1e-7:
        raise ValueError('S0 disagrees with instrumented MINT')
    return result


def analyze(out):
    m=json.loads((out/'manifest.json').read_text())
    if m['sources']['procedure']!=pt.sha(pt.probe.PROCEDURE) or len(m['records'])!=8:
        raise ValueError('incompatible observer')
    rows=[]
    seen=set()
    for i,r in enumerate(m['records']):
        src=out/f'c{i}.dat.gz'
        if (r['file']!=src.name or src.with_suffix('').exists() or pt.sha(src)!=r['sha256']
                or r['seed'] in seen):
            raise ValueError('unexpected channel')
        seen.add(r['seed'])
        rows.append(read_moments(src.with_suffix(''),m['iterations']))
    result=project(sum(z.mean for z in rows),sum(z.covariance for z in rows))
    save(out/'balance.csv',result)
    for r in result:
        if r['group']=='light':
            print(f"{r['term']:18} {r['pb']:9.3f} ± {r['se_pb']:6.3f}")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--points',type=int,default=5000)
    ap.add_argument('--iterations',type=int,default=4)
    args=ap.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    pt.train(args.source,args.out,args.seed,args.points,args.iterations,observer=observe)
    analyze(args.out)
