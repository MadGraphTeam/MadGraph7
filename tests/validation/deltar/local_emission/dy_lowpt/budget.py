#!/usr/bin/env python3
"""How much signed cross section can an infrared-only change redistribute?

Condition on the recorded event ceiling, with no constraint on momenta
in that slice. Require its signed weight to stay fixed and the integral of
its absolute weight not to increase. All other histories are held fixed.
This intentionally generous bound does not constrain a new hardest-emission
law acting at larger scales or the softer descendants of those harder events.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_dy import Sample
from edge_test import check_independent
from recoil import sha, verified_pair


def capacity(q, p, w, upper, cut, rel=0.):
    """Sharp bounds for the signed rate below cut, in pb for LHE average."""
    if (not (len(q)==len(p)==len(w)>1) or not np.isfinite([q,p,w]).all()
            or np.any(q<=0) or np.any(p<0) or min(rel,upper,cut)<0):
        raise ValueError('invalid event data')
    # Enlarge the window to allow for rounding of SCALUP in the file.
    use = q <= upper*(1.+1.e-7)
    inside = w*use
    protected = w*(~use)*(p<cut)
    before = w*(p<cut)
    best = protected + np.maximum(inside,0.)
    worst = protected + np.minimum(inside,0.)
    rec = dict(ceiling=upper, cut=cut, available=int(use.sum()))
    for label, x in [('before',before), ('fixed', protected), ('signed',inside),
                     ('absolute',abs(inside)), ('min',worst), ('max',best),
                     ('gain',best-before), ('loss',before-worst)]:
        rec[label] = float(x.mean())
        rec[label+'_se'] = float(np.hypot(x.std(ddof=1)/np.sqrt(len(w)),rel*x.mean()))
    return rec


def measures(work, tag, ref):
    folder = work/'dy_deep/core'
    s = Sample.from_disk(folder, tag)
    d = Sample.from_disk(folder, ref)
    check_independent([s,d])
    variant = s.meta.get('variant','nominal')
    if (s.meta['cfg']['mode']!=3 or d.meta['cfg']['mode']!=0
            or d.meta.get('variant','nominal') != variant):
        raise ValueError('need Delta-r and an independent Delta with the same shower')

    def events(t):
        if variant == 'nominal':
            return work/'obs'/('dy_'+t)
        if variant != 'mggrid' or not t.endswith('_mggrid'):
            raise ValueError('expected nominal or common-grid events')
        return verified_pair(work,'dy_'+t.removesuffix('_mggrid'),variant)

    base = events(tag)
    inp, audit = base.with_suffix('.csv'), base.with_suffix('.ceiling.csv')
    if (sha(inp)!=s.meta['source']['obs'] or sha(audit)!=s.meta['source']['shower']
            or sha(events(ref).with_suffix('.csv'))!=d.meta['source']['obs']):
        raise ValueError('changed event inputs')
    i, status, q, w, p = np.loadtxt(inp,delimiter=',',skiprows=1,usecols=(0,1,6,7,10)).T
    a, code, recorded = np.loadtxt(audit,delimiter=',',skiprows=1,usecols=(0,1,4)).T
    if (not np.array_equal(i,np.arange(s.meta['n'])) or not np.array_equal(a,i)
            or status.any() or code.any() or not np.all(abs(w)==s.meta['J'])
            or not np.allclose(q,recorded,rtol=1.e-7,atol=1.e-10)):
        raise ValueError('invalid LHE ceiling or shower records')
    for upper, cut in ((.5,.5),(1.,1.),(1.,2.),(2.,1.),(2.,2.),(2.,5.),(5.,2.)):
        r = capacity(q,p,w,upper,cut,s.meta['rel'])
        key = [('all',0.,cut)]
        target, cov = d.disjoint(key)
        observed, sc = s.disjoint(key)
        if not np.allclose([r['before'],r['before_se']],[observed[0],np.sqrt(sc[0,0])]):
            raise ValueError('inconsistent cross section')
        yield dict(tag=tag, ref=ref, **r, delta=target[0], delta_se=np.sqrt(cov[0,0]),
                   shortfall=target[0]-r['max'], shortfall_se=np.hypot(np.sqrt(cov[0,0]),r['max_se']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('pairs',nargs='+',help='DeltaR/Delta, e.g. anchor/match')
    args = parser.parse_args()
    rows = [r for t in args.pairs for r in measures(args.work,*t.split('/'))]
    with args.out.open('w') as f:
        wr = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
