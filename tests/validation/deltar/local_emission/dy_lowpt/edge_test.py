#!/usr/bin/env python3
"""Window tests of low-recoil continuity based on disjoint, signed rates.

"step" is the difference of the ratios in two adjacent windows. A slope
can produce a nonzero step even for a smooth curve. "edge" estimates the
difference of the one-sided limits by extrapolating adjacent pairs of bins with
known centres separately. Neither presupposes equality to Delta.
"""
import argparse
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import compare_dy as cmp


def ratio(a, ca, b, cb):
    if np.any(b<=0):
        raise ValueError("nonpositive reference")
    r = a/b
    return r,(ca+cb*np.outer(r,r))/np.outer(b,b)


def observable(x,c,coeff):
    y=np.array(coeff,dtype=float)
    v = y@x
    return v,math.sqrt(max(0.,y@c@y))


def windows(q):
    if q == .5:
        return [.05,.1]
    if q == 1.:
        return [.05,.1,.2]
    if q == 2.:
        return [.1,.2]
    raise ValueError("unavailable edge")


def intervals(q,h):
    if h == "log":
        # These exact doubles are used by the reference histogram.
        i = {0.5: 3, 1.: 6, 2.: 9}[q]
        edges = [.25*2**(k/3) for k in range(i-2,i+3)]
        return list(zip(edges, edges[1:]))
    edges = [round(q+k*h,9) for k in range(-2,3)]
    if q==2. and h==.2:
        edges[-1]=2.5
    return list(zip(edges,edges[1:]))


def check_independent(samples):
    for keys in (("seed",),("cfg","seed"),("source","lhe")):
        vals=[]
        for s in samples:
            item=s.meta
            for k in keys:
                item=item[k]
            vals.append(item)
        if len(vals)!=len(set(vals)):
            raise ValueError("reused samples need a paired covariance")


def scan(sample, ref, other=None):
    """A second independent numerator is optional. Keep the common denominator."""
    check_independent([sample,ref]+([other] if other else []))
    for reg in ("all","central","forward"):
        for q in (.5,1.,2.):
            for h in [*windows(q), "log"]:
                keys=[(reg,x,y) for x,y in intervals(q,h)]
                a,ca=sample.disjoint(keys)
                b,cb=ref.disjoint(keys)
                if other:
                    v,c=other.disjoint(keys)
                    a,ca=a-v,ca+c
                r,g=ratio(a,ca,b,cb)
                vals={}
                centres=[(x+y)/2 for _,x,y in keys]
                l=(q-centres[1])/(centres[1]-centres[0])
                z=(centres[2]-q)/(centres[3]-centres[2])
                for name,u in (("step",[0,-1,1,0]),("edge",[l,-1-l,1+z,-z])):
                    vals[name],vals[name+"_se"]=observable(r,g,u)
                yield dict(tag=sample.meta["tag"],other=other.meta["tag"] if other else "",
                           ref=ref.meta["tag"],region=reg,q=q,width=h,
                           left=r[1],right=r[2],**vals)


def run(folder,out,ref,tags,base=None):
    raw=[]
    comp=[]
    cmp_sample=cmp.Sample.from_disk(folder,base) if base else None
    reference=cmp.Sample.from_disk(folder,ref)
    for tag in tags:
        sample=cmp.Sample.from_disk(folder,tag)
        raw.extend(scan(sample,reference))
        if base and tag!=base:
            comp.extend(scan(sample,reference,cmp_sample))
    out.mkdir(exist_ok=True,parents=True)
    cmp.save(out/"jumps.csv",raw)
    if comp:
        cmp.save(out/"changes.csv",comp)
    for line in raw:
        if line["region"]=="all" and line["q"]==1. and line["width"]=="log":
            print("{tag:20} {left:6.3f} -> {right:6.3f}   step {step:+.3f} ({step_se:.3f})  "
                  "edge {edge:+.3f} ({edge_se:.3f})".format(**line))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("ref")
    p.add_argument("tags",nargs="+")
    p.add_argument("--base")
    a=p.parse_args()
    run(a.folder,a.output,a.ref,a.tags,a.base)
