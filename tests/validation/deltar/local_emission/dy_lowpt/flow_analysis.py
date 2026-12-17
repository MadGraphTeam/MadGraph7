#!/usr/bin/env python3
"""Measure the signed D2 change directly from the transfer-only shower.

The two sides of this artificial positive sample are equal as integrals.
After showering, count W and S0 positively and F negatively. Normalize
each side to J/2. Restore the audit factors *within* each MINT channel
before estimating the two conditional distributions.
"""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import recoil
import transfer_events
from compare_dy import Sample, save
from analyse_histories import audit


def estimate(channel, correction, values):
    """Channel mixture and within-channel importance ratios, with covariance.

    For each component x estimate sum_g n_g/N <r*x>_g / <r>_g.
    The first-order influence has a between-channel term (the random
    channel counts) plus the term from each self-normalized mean.
    """
    channel, r = np.asarray(channel), np.asarray(correction)
    data = np.asarray(values, dtype=float)
    if (r.ndim!=1 or len(r)<2 or data.ndim!=2 or data.shape[0]!=len(r)
            or channel.shape!=r.shape or not np.isfinite(data).all()
            or not np.isfinite(r).all() or np.any(r<1)):
        raise ValueError('bad proposal sample')
    influence = np.zeros_like(data)
    calibrated = np.zeros_like(r, dtype=float)
    for g in np.unique(channel):
        mask = channel == g
        t = r[mask]/r[mask].mean()
        calibrated[mask] = t
        avg = np.mean(data[mask]*t[:,None],axis=0)
        influence[mask] = avg + t[:,None]*(data[mask]-avg)
    return (influence.mean(axis=0), np.atleast_2d(np.cov(influence.T,ddof=1))/len(r),
            calibrated)


def contrast(m, cov, j, dj):
    """Differentiate J/2 times a difference of normalized means."""
    p, f = m[:2]
    if p<=0 or f<=0 or abs(p+f-1)>1.e-10 or j<=0 or dj<0:
        raise ValueError('both transfer sides must be populated')
    k=(len(m)-2)//2
    if k<1 or len(m)!=2+2*k:
        raise ValueError('unpaired columns')
    b = m[2:2+k]/p
    a = m[2+k:]/f
    d = b-a
    jac = np.column_stack((-b/p, a/f, np.eye(k)/p, -np.eye(k)/f))
    return j/2*d, (j/2)**2*(jac@cov@jac.T)+(dj/2)**2*np.outer(d,d)


def confirm(work, tag):
    run=work/'runs'/tag
    config=json.loads((run/'TRANSFER_ONLY.json').read_text())
    if not tag.startswith('dy_flow') or config.get('boost',1) not in (1,16):
        raise ValueError('only valid on a private transfer diagnostic')
    template=transfer_events.MG/'Template/NLO/SubProcesses'
    for filename,before,after in [('deltar_local.f','before','after'),
                                  ('mint_module.f90','mint_input','mint_observer')]:
        path=run/'SubProcesses'/filename
        original=template/filename
        if recoil.sha(path)!=config.get(after,recoil.sha(original)) or (
                recoil.sha(original)!=config.get(before,recoil.sha(original))):
            raise ValueError('unexpected input or diagnostic source')
        if filename=='mint_module.f90':
            expected=transfer_events.accelerate(original.read_text(),config.get('boost',1))
        else:
            expected=transfer_events.inject(original.read_text())
        if path.read_text()!=expected:
            raise ValueError('diagnostic changed')
    meta,h,c,cls=recoil.read(work,tag)
    cut=meta['cfg']['cut']
    if (meta['negative']!=0 or meta['cfg']['isr_shape'] not in (1,2)
            or not np.isclose(meta['J'],meta['mint']['I'])
            or np.any(abs(c['q'][cls=='S0']-cut)>1e-6)
            or np.any(c['q']>=2.+1e-6) or np.any(c['q']<cut-1e-6)):
        raise ValueError('not the positive compact transfer sample')
    event,=(run/'Events').glob('*/events.lhe.gz')
    with tempfile.TemporaryDirectory(dir=work) as d:
        target=Path(d)/'events.lhe'
        with gzip.open(event,'rb') as f, target.open('wb') as out:
            shutil.copyfileobj(f,out)
        group,r=audit(run,target,dict(meta['mint'],n=meta['n']),0)
    meta['boost']=config.get('boost',1)
    meta['source']['mint']=recoil.sha(run/'SubProcesses/mint_module.f90')
    return meta,group,r,h['ll_pt'],abs(h['ll_y']),cls


def transfer(meta, group, r, pt, y, cls, ref):
    q=meta['cfg']['cut']
    i=int(round(3*np.log2(q/.25)))
    lo,mid,hi=recoil.LOG[i:i+3]
    if mid!=q or meta['cfg']['seed']==ref.meta['cfg']['seed'] or meta['seed']==ref.meta['seed']:
        raise ValueError('independent reference and a supported boundary required')
    masks={'S0':cls=='S0','W':cls=='W','F':cls=='F',
           'zero':pt==0.,'nonzero_below1':(pt>0)&(pt<1.),
           'below1':pt<1.,'one_to_two':(pt>=1.)&(pt<2.),'below2':pt<2.,
           'two_to_five':(pt>=2.)&(pt<5.),'above5':pt>=5.,
           'forward_below2':(pt<2.)&(y>=3.5),'lower':(pt>=lo)&(pt<q),
           'upper':(pt>=q)&(pt<hi),'all':np.ones(len(pt),dtype=bool)}
    data=np.column_stack(list(masks.values()))
    minus=cls=='F'
    plus=~minus
    matrix=np.column_stack([plus,minus,plus[:,None]&data,minus[:,None]&data])
    m,c,w=estimate(group,r,matrix)
    j=meta['mint']['J']
    v,cov=contrast(m,c,j,meta['mint']['dJ'])
    if abs(v[-1])>1e-10 or abs(v[:3].sum())>1e-10:
        raise ValueError('net transfer should vanish')
    sigma,ref_cov=ref.disjoint([('all',lo,q),('all',q,hi)])
    sens=np.zeros(len(v))
    sens[-3:-1]=np.array([-1.,1.])/sigma
    jac=-sens[-3:-1]*v[-3:-1]/sigma
    panel = dict(plus=float(m[0]),plus_se=float(np.sqrt(c[0,0])),
                 corrected=int((r>1.).sum()),maximum=float(r.max()),
                 effective=float(w.sum()**2/(w@w)), reference=ref.meta['tag'],
                 step=float(sens@v),step_se=float(np.sqrt(sens@cov@sens+jac@ref_cov@jac)))
    weights = np.where(plus,w/m[0],-w/m[1])*j/(2*len(w))
    rows=[]
    for k,(name,mask) in enumerate(masks.items()):
        rows.append(dict(outcome=name,n=int(mask.sum()),gain=int((mask&plus).sum()),
                         lost=int((mask&minus).sum()),gain_pb=weights[mask&plus].sum(),
                         lost_pb=-weights[mask&minus].sum(),diff_pb=v[k],
                         se_pb=np.sqrt(max(0.,cov[k,k]))))
    return rows, panel, cov


def run(work, tag, core, out):
    meta,group,r,pt,y,cls=confirm(work,tag)
    ref=Sample.from_disk(core,'refdeep')
    rows,panel,cov=transfer(meta,group,r,pt,y,cls,ref)
    out.mkdir(parents=True,exist_ok=True)
    meta['cfg'].pop('export',None)
    save(out/(tag+'.csv'),rows)
    info=dict(meta=meta,result=panel,covariance=cov.tolist())
    (out/(tag+'.json')).write_text(json.dumps(
        info, indent=2, allow_nan=False, default=lambda scalar: scalar.item())+'\n')
    print(tag,panel)
    for row in rows:
        print('{outcome:18} {diff_pb:8.4f} +- {se_pb:.4f}'.format(**row))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('core',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tags',nargs='+')
    args=p.parse_args()
    for tag in args.tags:
        run(args.work,tag,args.core,args.out)
