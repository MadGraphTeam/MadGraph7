#!/usr/bin/env python3
"""Cross the DY generation prescription with the PDF used in continuation.

For a fixed LHE sample the two showers have identical weights and seeds.
Count the intersection of their *final* selections, allowing both rapidity
and transverse momentum to migrate. This determines the covariance of the
two signed rates. Different LHE files are independent. The generation change
also transports the spectator to Born scales and applies the support guard.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import study
import recoil
from compare_dy import Sample, save
from edge_test import check_independent

RUNS = ('refdeep','livedeep','mgexact','shape2','mgshaped')
REGIONS = ('all','central','forward')
BINS = ((0.,study.POS),(study.POS,1.),(0.,1.),(1.,2.),(0.,2.),(2.,5.),
        (5.,10.),(10.,30.),(30.,np.inf),(0.,np.inf),
        (study.LOG[5],1.),(1.,study.LOG[7]))


def mask(pt,y,region,a,b):
    valid = (pt>=a)&(pt<b)
    if region=='all':
        return valid
    if region=='central':
        return valid & (np.abs(y)<.5)
    if region=='forward':
        return valid & (np.abs(y)>=3.5)
    raise ValueError('unknown region')


def intersections(work, tag):
    nominal, altered = [work/folder/('dy_'+tag+'.csv') for folder in ('obs','dy_deep/external')]
    samples = [Sample.from_disk(work/'dy_deep/core',tag+ext) for ext in ('','_mggrid')]
    parts = []
    for path,s in zip((nominal,altered),samples):
        if recoil.sha(path)!=s.meta['source']['obs']:
            raise ValueError('changed event data')
        x=recoil.load_table(path,['ievt','status','w_lhe','ll_pt','ll_y'])
        if (not np.array_equal(x['ievt'],np.arange(s.meta['n'])) or x['status'].any()
                or not np.all(abs(x['w_lhe'])==s.meta['J'])):
            raise ValueError('invalid event list')
        parts.append(x)
    if not np.array_equal(parts[0]['w_lhe'],parts[1]['w_lhe']):
        raise ValueError('changed hard event weights')
    for region in REGIONS:
        for a,b in BINS:
            selections=[]
            for x,s in zip(parts,samples):
                keep=mask(x['ll_pt'],x['ll_y'],region,a,b)
                if not np.array_equal(s.bin(region,a,b),[keep.sum(),(x['w_lhe'][keep]<0).sum()]):
                    raise ValueError(f'inconsistent marginal in {tag}')
                selections.append(keep)
            both=selections[0]&selections[1]
            yield dict(tag=tag,region=region,lo=a,hi=b,both=int(both.sum()),
                       both_neg=int((parts[0]['w_lhe'][both]<0).sum()))


def paired(a,b,key,count,negative):
    x,y=a.meta,b.meta
    if (x['source']['lhe']!=y['source']['lhe'] or x.get('variant','nominal')!='nominal'
            or y['variant']!='mggrid' or x['cfg']!=y['cfg']
            or any(x[k]!=y[k] for k in ('n','negative','seed','J','rel'))):
        raise ValueError('unpaired showers')
    a1,e1 = a.disjoint([key])
    a2,e2 = b.disjoint([key])
    w = np.array([a1.item(),a2.item()])
    n,j,rel = x['n'],x['J'],x['rel']
    for sign in (1,-1):
        def events(t):
            all_n, neg=t.bin(*key)
            return all_n-neg if sign==1 else neg
        overlap=count-negative if sign==1 else negative
        total=n-x['negative'] if sign==1 else x['negative']
        if not max(0,events(a)+events(b)-total)<=overlap<=min(events(a),events(b)):
            raise ValueError('invalid overlap of signed events')
    cross=(j*j*count/n-w.prod())/(n-1)+rel**2*w.prod()
    cov=np.array([[e1.item(),cross],[cross,e2.item()]])
    if np.min(np.linalg.eigvalsh(cov)) < -1e-9:
        raise ValueError('non-positive covariance')
    return w,cov


def compare(pair, group, key):
    """Split the difference symmetrically over the two orders of switching."""
    # Paired rows are R and Rh, A and Ah, B and Bh.
    w = np.concatenate([p[0] for p in pair])
    cov = np.zeros((6,6))
    for i,(_,c) in enumerate(pair):
        cov[2*i:2*i+2,2*i:2*i+2]=c
    r,rh,a,ah,b,bh=np.eye(6)
    gen=((b-a)+(bh-ah))/2
    cont=((ah-a)+(bh-b))/2
    response=rh-r
    change=bh-rh-a+r
    if not np.array_equal(change,gen+cont-response):
        raise AssertionError('double difference failed')
    v=dict(nominal=a-r, generation_only=b-r, shower_only=ah-rh, common=bh-rh,
           change=change, generation=gen, continuation=cont, reference=response,
           interaction=bh-b-ah+a, continuation_a=ah-a, continuation_b=bh-b,
           generation_13=b-a, generation_grid=bh-ah)
    region,lo,hi=key
    for term,c in v.items():
        yield dict(profile=group,region=region,lo=lo,hi=hi,term=term,pb=c@w,
                   se_pb=np.sqrt(max(0,c@cov@c)))


def analyze(samples, table):
    keys = {(r['tag'],r['region'],float(r['lo']),float(r['hi'])):
            (int(r['both']),int(r['both_neg'])) for r in table}
    if len(keys)!=len(table) or len(keys)!=len(RUNS)*len(REGIONS)*len(BINS):
        raise ValueError('incomplete overlap table')
    check_independent([samples[t] for t in RUNS])
    for region in REGIONS:
        for a,b in BINS:
            key=(region,a,b)
            p = {t:paired(samples[t],samples[t+'_mggrid'],key,*keys[(t,*key)]) for t in RUNS}
            for profile,x,y in (('none','livedeep','mgexact'),('D2','shape2','mgshaped')):
                yield from compare([p['refdeep'],p[x],p[y]],profile,key)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--input',type=Path,default=HERE/'evidence')
    parser.add_argument('--extract',type=Path,help='raw validation workspace')
    args=parser.parse_args()
    overlaps=args.input/'intersections.csv'
    if args.extract:
        source=args.extract/'dy_deep/core'
        samples={t+e:Sample.from_disk(source,t+e) for t in RUNS for e in ('','_mggrid')}
        rows=[row for t in RUNS for row in intersections(args.extract,t)]
        save(overlaps,rows)
    else:
        samples=study.read(args.input)
        with overlaps.open() as f:
            rows=list(csv.DictReader(f))
    save(args.output,list(analyze(samples,rows)))
