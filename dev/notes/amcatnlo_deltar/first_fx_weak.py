#!/usr/bin/env python3
"""Signed rates for massive W configurations with soft weak quarks in FxFx.

Use the grouped signs and joint acceptance outcomes. The letters A, P, V
stand for acceptance, process veto and parton veto at Q=20, 30 and 45 GeV.
For each boundary the tags 0, 1, 2 denote outside, within 10 MeV on the low
side and more than 10 MeV on the low side. No private event files are used.
"""
from first_fxfx import METHODS,COUNT,CUTS,read,write,require,same,counts,file,unique
from collections import Counter
from pathlib import Path
import argparse,hashlib,math
def moments(r,values):
    n=int(r['events']); j=float(r['J_pb']); dj=float(r['dJ_pb'])
    require(set(values)<={-1,0,1} and sum(values.values())==n)
    a=values[1];b=values[-1]
    net=(a-b)/n
    var=sum(k*(v-net)**2 for v,k in values.items())/(n*(n-1))
    return dict(positive=a,negative=b,pb=j*net,se_pb=math.hypot(j*math.sqrt(var),net*dj) if a+b else '')
def reduce(cells,rates,physical=True):
    unique(cells,lambda r:tuple(v for k,v in r.items() if k!='events'))
    expect={(m,n,q) for m in METHODS for n in range(3) for q in CUTS}
    rate=unique(rates,lambda r:(r['method'],int(r['njets']),int(r['cut_GeV'])))
    require(set(rate)==expect and {(r['method'],int(r['njets'])) for r in cells}=={p[:2] for p in expect})
    output=[]
    for m in METHODS:
        for n in range(3):
            series=[r for r in cells if r['method']==m and int(r['njets'])==n]
            ref=rate[m,n,30];N=int(ref['events'])
            require(N>=2 and (not physical or N==COUNT[n]))
            values={}
            for r in series:
                count=int(r['events']);s=int(r['sign']);weak=int(r['weak']);a=r['outcomes']
                require(count>0 and s in {-1,1} and len(a)==3 and set(a)<={'A','P','V'})
                require(r['kind'] in (('S','H') if m=='df' else ('S0','W','F')))
                lo,soft=int(r['deficit']),int(r['soft'])
                require(lo in range(3) and soft in range(3) and (not soft or weak>0) and (n or not lo))
                require(0<=weak<=n+int(r['kind'] not in ('S','S0')))
                keep={0:True,**dict(zip(CUTS,[z=='A' for z in a]))}
                for window,selected in [('all',True),('below',lo>0),('soft_weak',soft>0),('selected',lo*soft>0),('margin',lo*soft==4)]:
                    for q in (0,*CUTS):
                        values.setdefault((window,q,0),Counter())[int(selected and keep[q])*s]+=count
                        if q in (20,45):
                            values.setdefault((window,q,30),Counter())[selected*(keep[q]-keep[30])*s]+=count
            for (window,q,sub),terms in sorted(values.items()):
                x=moments(ref,terms)
                if window=='all' and sub==0:
                    r=rate[m,n,q or 30]
                    require(counts(x)==counts(r,'accepted_' if q else ''))
                    for field in ('J_pb','dJ_pb','events','sha256'):require(r[field]==ref[field])
                output.append(dict(method=m,njets=n,window=window,q=q,subtract=sub,N=N,**x))
    return output
def checked(archive):
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    d=archive/'studies/fx-weak';f=archive/'studies/fxfx'
    pins={p:h for h,p in (v.split('  ',1) for v in (d/'SHA256SUMS').read_text().splitlines())}
    for p in ['cells.csv','windows.csv','changes.csv','parent.sha256','PLAN.md']:require(digest(d/p)==pins[p])
    require((d/'parent.sha256').read_text().strip()==digest(f/'MANIFEST.sha256'))
    require(pins['PLAN.md']=='5ccf3549202bd320c7a737cf62cdc9ae0a1895cb25a4e6ef70a8cba1f8e9e51b')
    cells=read(d/'cells.csv')
    official={}
    for label,sub in [('windows',0),('changes',30)]:
        for r in read(d/(label+'.csv')):
            key=(r['method'],int(r['njets']),r['window'],int(r['q']),sub)
            require(key not in official)
            official[key]=r
    require(len(official)==252)
    return cells,official
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--archive',type=Path)
    p=args.parse_args().archive
    if p:cells,source=checked(p)
    else:cells=read(file('weak_cells'))
    out=reduce(cells,read(file('rates')))
    if p:
        for r in out:
            s=source[tuple(r[k] for k in ['method','njets','window','q','subtract'])]
            require(counts(r)==counts(s) and int(s['N'])==r['N'])
            same(float(s['pb']),r['pb'])
            if s['se_pb']:same(float(s['se_pb']),r['se_pb'])
            else:require(r['se_pb']=='')
        write(file('weak_cells'),cells)
    write(file('weak'),out)
    print('Replayed',len(out),'rates and paired changes from',len(cells),'outcome groups')
if __name__=='__main__':main()
