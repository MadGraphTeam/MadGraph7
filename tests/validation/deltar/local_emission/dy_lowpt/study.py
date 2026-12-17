#!/usr/bin/env python3
"""Extract or replay the signed low-recoil tests using only count tables.

The compact archive stores all the bin counts, absolute integrals, seeds,
physics settings and input checksums. Recoil spectra and conditional tests
are derived at read time. No event file is required for the replay.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_dy as cmp
import edge_test

# For each group keep a single common Delta denominator. The fourth
# field identifies the no-profile control used for a difference of ratios.
PLANS = (
    ("original", "match", ("anchor",), None),
    ("nominal", "refdeep", ("igo", "igp", "igr", "igc", "live", "livedeep",
                            "shape1", "shape2", "psproj", "qhalf", "shapehalf", "qtwo", "qfive"),
     "livedeep"),
    ("controls", "refdeep", ("native", "coupling", "partons", "fullborn",
                             "double", "quad", "live1"), "livedeep"),
    ("primordial", "refdeep_primordial", ("livedeep_primordial", "shape2_primordial"),
     "livedeep_primordial"),
    ("smear_original", "match_primordial", ("anchor_primordial",), None),
    ("same_lo", "reflo13", ("both13",), None),
    ("set15", "refdeep_pdf15", ("sets_pdf15",), None),
    ("generation_grid", "refdeep", ("mgexact", "mgshaped"), "mgexact"),
    ("shower_grid", "refdeep_mggrid", ("livedeep_mggrid", "shape2_mggrid"), "livedeep_mggrid"),
    ("same_grid", "refdeep_mggrid", ("mgexact_mggrid", "mgshaped_mggrid", "mgproj_mggrid"), "mgexact_mggrid"),
)
POS = cmp.POS
LOG = tuple(.25*2**(k/3) for k in range(16))
FINE = (POS,.25,.5,.7,.8,.9,.95,1.,1.05,1.1,1.2,1.4,1.6,1.8,2.,2.2,2.5,3.,3.5,4.,5.)
WINDOWS = ((0.,POS),(0.,.5),(0.,1.),(0.,2.),(0.,5.),(POS,1.),(1.,2.),
           (2.,5.),(5.,10.),(10.,20.),(20.,30.),(30.,np.inf),(0.,np.inf))


def archive(core, out, plans=PLANS):
    """Build the common bin index and preserve raw counts, before division."""
    out.mkdir(parents=True, exist_ok=True)
    names = sorted({t for _,ref,tags,_ in plans for t in (ref,*tags)})
    metadata, table = {}, []
    for tag in names:
        s = cmp.Sample.from_disk(core, tag)
        s.meta['cfg'].pop('export', None)
        metadata[tag] = s.meta
        if not table:
            table = [dict(region=k[0],view=k[1],lo=k[2],hi=k[3]) for k in sorted(s.hist)]
        if len(s.hist) != len(table):
            raise ValueError(f'bin count changed in {tag}')
        for row in table:
            key = tuple(row[k] for k in ('region','view','lo','hi'))
            row[tag], row[tag+'_neg'] = s.hist[key]
    cmp.save(out/'counts.csv', table)
    (out/'inputs.json').write_text(json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False)+'\n')


def read(out, plans=PLANS):
    metadata = json.loads((out/'inputs.json').read_text())
    all_tags = sorted({t for _,ref,tags,_ in plans for t in (ref,*tags)})
    if sorted(metadata) != all_tags:
        raise ValueError('missing or extra samples')
    samples = {tag:cmp.Sample(metadata[tag], {}) for tag in all_tags}
    with (out/'counts.csv').open() as f:
        for r in csv.DictReader(f):
            key = r['region'],r['view'],float(r['lo']),float(r['hi'])
            for tag,s in samples.items():
                n,neg = int(r[tag]),int(r[tag+'_neg'])
                if (key in s.hist or key[2] < 0 or not key[2] < key[3] or not 0<=neg<=n<=s.meta['n']):
                    raise ValueError(f'invalid count in {tag} {key}')
                s.hist[key] = np.array([n,neg])
    for tag,s in samples.items():
        m = s.meta
        if (m['tag'] != 'dy_'+tag or m['cfg']['process']!='dy' or m['cfg'].get('level') is not None
                or not np.array_equal(s.bin('all',0,np.inf), [m['n'],m['negative']])
                or not math.isclose(m['signed'],m['J']*(1-2*m['negative']/m['n']),rel_tol=1e-10)):
            raise ValueError(f'bad inclusive rate in {tag}')
        for b in {k[3] for k in s.hist if k[1]=='cumul'}:
            if (not np.array_equal(sum(s.bin(r,0,b) for r in cmp.RAPIDITIES),s.bin('all',0,b))
                    or not np.array_equal(s.bin('central',0,b),s.bin('0.0',0,b))):
                raise ValueError(f'unbalanced rapidity regions in {tag}')
        for r in ('all','central','forward'):
            for v in ('spectrum','log'):
                if not np.array_equal(sum(x for k,x in s.hist.items() if k[:2]==(r,v)),s.bin(r,0,np.inf)):
                    raise ValueError(f'unbalanced {v} bins in {tag}')
    return samples


def rates(a, b, region, low, high):
    key = [(region,low,high)]
    x,c = a.disjoint(key)
    y,d = b.disjoint(key)
    out = dict(region=region,lo=low,hi=high,value_pb=x[0],se_pb=math.sqrt(c.item()),
               ref_pb=y[0],ref_se_pb=math.sqrt(d.item()),
               diff_pb=x[0]-y[0],diff_se_pb=math.sqrt((c+d).item()))
    if y[0]>0:
        q = x[0]/y[0]
        out.update(ratio=q, ratio_se=math.sqrt((c+d*q*q).item())/y[0])
    else:
        out.update(ratio='',ratio_se='')
    return out


def tests(samples, plans=PLANS):
    for group,ref,tags,base in plans:
        b = samples[ref]
        for tag in tags:
            a = samples[tag]
            edge_test.check_independent([a,b])
            # The zero atom vanishes with primordial kT. Drop that row
            # if it vanishes on both sides of the comparison.
            for section in ('peak','shoulder','tails','rapidity2','recoil'):
                regions,edges = cmp.PLANS[section]
                keys = [(r,x,y) for r in regions for x,y in zip(edges,edges[1:])
                        if a.bin(r,x,y)[0]+b.bin(r,x,y)[0]]
                v,c = a.disjoint(keys)
                w,d = b.disjoint(keys)
                yield dict(group=group,tag=tag,ref=ref,section=section,
                           **cmp.statistics(v-w,c+d))


def summarize(samples, dest, plans=PLANS):
    dest.mkdir(parents=True, exist_ok=True)
    rows, jumps = [], []
    for group,ref,tags,base in plans:
        for tag in tags:
            a,b = samples[tag],samples[ref]
            edge_test.check_independent([a,b])
            for reg in ('all','central','forward'):
                for x,y in WINDOWS:
                    rows.append(dict(group=group,tag=tag,ref=ref,**rates(a,b,reg,x,y)))
            other = 'qhalf' if tag=='shapehalf' else base
            for control in [None]+([other] if other and tag!=other else []):
                for line in edge_test.scan(a,b,samples.get(control)):
                    if line['region']=='all' or line['width']=='log':
                        jumps.append(dict(group=group,**line))
    cmp.save(dest/'rates.csv',rows)
    cmp.save(dest/'steps.csv',jumps)
    contrasts = list(tests(samples, plans))
    for group, ref, tags, base in plans:
        if group == 'controls':
            contrasts.extend(tests(samples, [('vs_regulated', base, tags, None)]))
    cmp.save(dest/'tests.csv', contrasts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--input',type=Path,default=HERE/'evidence')
    p.add_argument('--extract',type=Path,help='refresh the archive from the recoil.py output folder')
    args=p.parse_args()
    if args.extract:
        archive(args.extract,args.input)
    summarize(read(args.input),args.out)
