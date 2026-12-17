#!/usr/bin/env python3
"""Independent signed-sample tests of the DY recoil and rapidity dependence.

Input comes from recoil.py. All measurements are absolute integrals in pb.
Include the sampling covariance and the independently estimated common
MINT normalization error. Do not use this program on the same LHE sample
with two shower configurations. Those require paired event covariances.
"""
import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.stats import chi2

POS = float(np.nextafter(0., 1.))
RAPIDITIES = tuple(str(x/2) for x in range(7))+("forward",)
# Every edge is in the input histograms. The first two bins distinguish
# the strictly unrecoiled component from a finite sub-GeV momentum.
PLANS = {
    "recoil": (("all",), (0., POS, .25, .5, .8, 1., 1.25, 1.5, 2., 3., 5., 10., 20., 30., np.inf)),
    "peak": (("all",), (0., POS, .25, .5, .8, 1., 1.25, 1.5, 2., 3., 5.)),
    "joint": (RAPIDITIES, (0., POS, 1., 2., 5., 10., 30., np.inf)),
    "rapidity2": (RAPIDITIES, (0., 2.)),
    "rapidity1": (RAPIDITIES, (0., 1.)),
    "shoulder": (("all",), (.5, .7, .8, .9, .95, 1., 1.05, 1.1, 1.2, 1.4, 1.6, 1.8, 2., 2.2, 2.5, 3.)),
    "tails": (("all",), (5., 10., 15., 20., 25., 30., 40., 60., 100., np.inf)),
}
SUMMARY = [(a, b) for b in (POS,.5,1.,1.25,2.,3.,5.,10.,20.,30.,np.inf) for a in (0.,)]
SUMMARY += [(POS,.5), (POS,1.), (.5,1.), (1.,2.), (2.,5.), (5.,10.), (10.,20.), (20.,30.), (30.,np.inf)]


def cov_signed(n, j, rel, events, negative):
    """Means and covariance of mutually exclusive groups of signed records."""
    counts, neg = np.asarray(events), np.asarray(negative)
    if (n<2 or j<=0 or rel<0 or not math.isfinite(j+rel)
            or np.any(neg<0) or np.any(counts<neg) or counts.sum()>n
            or np.any(counts!=np.floor(counts)) or np.any(neg!=np.floor(neg))):
        raise ValueError("invalid disjoint counts or normalization")
    mean = j/n*(counts-2*neg)
    outer = np.outer(mean,mean)
    cov = (np.diag(j*j/n*counts)-outer)/(n-1)+rel**2*outer
    return mean, cov


def statistics(y,c):
    err = np.sqrt(np.diag(c))
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(c)) and np.all(err>0)):
        raise ValueError("undefined variance")
    score = float(y @ np.linalg.solve(c,y))
    return dict(chi2=score, ndf=len(y), p=float(chi2.sf(score,len(y))),
                max_abs_pull=float(max(abs(y/err))))


@dataclass
class Sample:
    meta: dict
    hist: dict

    @classmethod
    def from_disk(cls, folder, name):
        tag = "dy_"+name
        if not re.fullmatch("dy_[a-z0-9_]+",tag):
            raise ValueError("bad DY tag")
        info = json.loads((folder/(tag+".json")).read_text())
        if (tag!=info["tag"] or info["cfg"]["process"]!="dy"
                or info["cfg"].get("level") is not None):
            raise ValueError("metadata not for this physical DY run")
        hist = {}
        with (folder/(tag+".csv")).open() as stream:
            for row in csv.DictReader(stream):
                if row["part"]!="total":
                    continue
                reg, view = row["region"],row["view"]
                lo,hi = float(row["low"]),float(row["high"])
                key = reg,view,lo,hi
                n,m = int(row["n"]),int(row["neg"])
                p,c = cov_signed(info["n"],info["J"],info["rel"],[n],[m])
                if (row["tag"]!=tag or key in hist or not hi>lo or view not in ("cumul","spectrum","log")
                        or not np.isclose(p[0],float(row["pb"]),rtol=1.e-10,atol=1.e-10)
                        or not np.isclose(c[0,0],float(row["se_pb"])**2,rtol=1.e-9,atol=1.e-10)):
                    raise ValueError(f"bad bin {key} in {tag}")
                hist[key] = np.array([n,m],dtype=np.int64)
        s=cls(info,hist)
        if not np.array_equal(s.bin("all",0.,np.inf),[info["n"],info["negative"]]):
            raise ValueError("lost signed events")
        for edge in {b for (_,v,_,b) in hist if v=="cumul"}:
            all_counts = s.bin("all",0.,edge)
            if (not np.array_equal(all_counts,sum(s.bin(r,0.,edge) for r in RAPIDITIES))
                    or not np.array_equal(s.bin("central",0.,edge),s.bin(RAPIDITIES[0],0.,edge))):
                raise ValueError("rapidity partition mismatch")
        return s

    def bin(self, region, lo, hi):
        if hi<=lo:
            raise ValueError("empty interval")
        key = (region,"cumul",0.,hi)
        low = (region,"cumul",0.,lo)
        if key in self.hist and (lo==0. or low in self.hist):
            cnt=self.hist[key]-(self.hist[low] if lo else 0)
        else:
            cnt=None
        if region in ("all","central","forward"):
            parts = sorted((a,b,val) for (r,v,a,b),val in self.hist.items()
                           if v=="spectrum" and region==r and lo<=a and b<=hi)
            if (parts and parts[0][0]==lo and parts[-1][1]==hi
                    and all(a[1]==b[0] for a,b in zip(parts,parts[1:]))):
                alt = sum(x[2] for x in parts)
                if cnt is not None and not np.array_equal(cnt,alt):
                    raise ValueError("cumulative and disjoint measurements disagree")
                cnt=alt
        log_bin = self.hist.get((region,"log",lo,hi))
        if log_bin is not None:
            if cnt is not None and not np.array_equal(log_bin,cnt):
                raise ValueError("logarithmic and cumulative measurements disagree")
            cnt = log_bin
        if cnt is None:
            raise ValueError(f"unaligned bin {region} [{lo},{hi})")
        return cnt

    def disjoint(self, bins):
        if len({r for r,_,_ in bins})>1 and any(r not in RAPIDITIES for r,_,_ in bins):
            raise ValueError("overlapping rapidities")
        for i,(r,a,b) in enumerate(bins):
            if any(r==s and x<b and y>a for s,x,y in bins[:i]):
                raise ValueError("overlapping intervals")
        n,neg = np.array([self.bin(*key) for key in bins]).T
        return cov_signed(self.meta["n"],self.meta["J"],self.meta["rel"],n,neg)


def compare(a,b):
    """a minus b, independent samples. Keep the 0-pT atom in all cumulants."""
    if (a.meta["source"]["lhe"]==b.meta["source"]["lhe"]
            or a.meta["seed"]==b.meta["seed"]
            or a.meta["cfg"]["seed"]==b.meta["cfg"]["seed"]):
        raise ValueError("repeated input or seed requires a paired comparison")
    label=dict(tag=a.meta["tag"], ref=b.meta["tag"])
    rows, tests = [], []
    def record(group,keys):
        v,c=a.disjoint(keys)
        w,d=b.disjoint(keys)
        e = np.sqrt(np.diag(c+d))
        if group!="summary":
            tests.append(dict(label,section=group,**statistics(v-w,c+d)))
        for i,(r,x,y) in enumerate(keys):
            ratio=v[i]/w[i] if w[i] else None
            rows.append(dict(label,section=group,region=r,lo=x,hi=y,
                value_pb=v[i],err_pb=math.sqrt(c[i,i]),ref_pb=w[i],ref_err_pb=math.sqrt(d[i,i]),
                diff_pb=v[i]-w[i],diff_err_pb=e[i],pull=(v[i]-w[i])/e[i] if e[i] else None,
                ratio=ratio,ratio_err=math.sqrt(c[i,i]+ratio**2*d[i,i])/abs(w[i]) if w[i] else None))
    for name,(regs,edges) in PLANS.items():
        record(name,[(r,x,y) for r in regs for x,y in zip(edges,edges[1:])])
    for x,y in SUMMARY:
        for r in ("all","central","forward"):
            record("summary",[(r,x,y)])
    return rows, tests


def save(dest, records):
    with dest.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)


def run(folder,out,pairs):
    if len(set(pairs))!=len(pairs):
        raise ValueError("duplicate comparison")
    out.mkdir(parents=True, exist_ok=True)
    samples={}
    rows, tests, signatures = [],[],[]
    for p in pairs:
        tag,ref=p.split("/")
        for name in (tag,ref):
            if name not in samples:
                a=samples[name]=Sample.from_disk(folder,name)
                m=a.meta
                signatures.append(dict(tag=m["tag"],variant=m.get("variant","nominal"),
                    seed=m["cfg"]["seed"], shower_seed=m["seed"], n=m["n"], negative=m["negative"],
                    f_event=m["negative"]/m["n"],f_integral=m["mint"]["rate_neg"],
                    signed=m["signed"], **{k:m["mint"][k] for k in ("I","dI","J","dJ","over_novi","over_virt")},
                    **m["source"]))
        bins,checks = compare(samples[tag],samples[ref])
        rows.extend(bins)
        tests.extend(checks)
    save(out/"dy.csv",rows)
    save(out/"tests.csv",tests)
    save(out/"samples.csv",signatures)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("pairs",nargs="+",help="trial/reference omitting dy_ prefix")
    a=ap.parse_args()
    run(a.folder,a.out,a.pairs)
