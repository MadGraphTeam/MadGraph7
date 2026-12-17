#!/usr/bin/env python3
"""Compare the empty-state integrals to fully signed, showered DY events.

Only original S or S0 records are attributed to incoming Born rapidities.
The reference reaches the floor if its first accepted ISR is below q_B.
Record its post-shower destinations separately from that criterion.
"""
import argparse
import gzip
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_dy import cov_signed, save
import recoil


def incoming(path, born, weights):
    n = 0
    rap = np.full(len(born),np.nan)
    fl = np.zeros(len(born),dtype=int)
    with gzip.open(path,"rb") as f:
        for line in f:
            if line.split(maxsplit=1)[:1] != [b'<event>']:
                continue
            header = next(f).split()
            if float(header[2])!=weights[n]:
                raise ValueError("event sign or normalization mismatch")
            if born[n]:
                a,b = next(f).split(),next(f).split()
                fl[n] = abs(int(a[0]))
                if int(a[0])!=-int(b[0]) or not 1<=fl[n]<=5 or a[1]!=b'-1' or b[1]!=b'-1':
                    raise ValueError("expected a Born quark pair")
                e = float(a[9])+float(b[9])
                pz = float(a[8])+float(b[8])
                rap[n] = .5*np.log((e+pz)/(e-pz))
            n += 1
    if n!=len(born) or not np.isfinite(rap[born]).all():
        raise ValueError("incomplete input")
    return fl,abs(rap)


def ancestry(work, tag, variant):
    info,h,c,cls = recoil.read(work,tag,variant)
    path, = (work/'runs'/tag/'Events').glob('*/events.lhe.gz')
    born = np.isin(cls,["S","S0"])
    if info['cfg'].get('cut',1.)!=1.:
        raise ValueError("expect light qcut = 1")
    fl,y = incoming(path,born,h['w_lhe'])
    floor = np.where(fl==5,4.8*2**.5,np.where(fl==4,1.5*2**.5,1.))
    if np.any(born & (c['n_isr']>0) & ((c['kind1']!=1) | ~np.isfinite(c['t1']))):
        raise ValueError("first ISR scale unavailable")
    low = born & ((c['n_isr']==0)|(c['t1']<=floor))
    if info["cfg"]["mode"]==3:
        if np.any(born!=low) or np.any(born & (np.abs(c['q']-floor)>1.e-6)):
            raise ValueError("unexpected S0 shower")
    zero = h["ll_pt"]==0
    if np.any(zero != (born & (c['n_isr']==0))):
        raise ValueError("zero atom does not close")
    light = born & (fl<4)
    rows=[]
    def add(group, outcome, mask):
        size, neg = int(mask.sum()),int((mask & (h['w_lhe']<0)).sum())
        v,cov = cov_signed(info['n'],info['J'],info['rel'],[size],[neg])
        rows.append(dict(tag=info["tag"],group=group,outcome=outcome,count=size,neg=neg,
                         pb=v[0],se_pb=cov[0,0]**.5))
    for group,b in [('light',light),('central',light&(y<.5)),('middle',light&(y>=.5)&(y<3.5)),
                    ('forward',light&(y>=3.5)),('heavy',born&~light),('all',born)]:
        add(group,"Born",b)
        add(group,"floor",b&low)
        add(group,"zero",b&zero)
        add(group,"floor_nonzero",b&low&~zero)
        add(group,"floor_below1",b&low&(h["ll_pt"]<1))
        add(group,"floor_below2",b&low&(h["ll_pt"]<2))
        add(group,"floor_above1",b&low&(h["ll_pt"]>=1))
        if info['cfg']['mode']==0:
            add(group,"resolved_below1",b&~low&(h["ll_pt"]<1))
    add("all","other",~born)
    add("all","rest_below1",~low&(h["ll_pt"]<1))
    add("all","rest_below2",~low&(h["ll_pt"]<2))
    add("all","total_below1",h["ll_pt"]<1)
    add("all","total_below2",h["ll_pt"]<2)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tags',nargs='+')
    p.add_argument('--variant',choices=('nominal','mggrid','pdf15'),default='nominal')
    args=p.parse_args()
    for t in args.tags:
        results=ancestry(args.work,'dy_'+t,args.variant)
        args.out.mkdir(exist_ok=True,parents=True)
        save(args.out/(t+'_'+args.variant+'.csv'),results)
        print(t,' '.join(f"{x['outcome']} {x['pb']:.3f} ({x['se_pb']:.3f})"
                         for x in results if x['group']=='all'),flush=True)
