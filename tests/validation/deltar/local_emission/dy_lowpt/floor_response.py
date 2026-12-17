#!/usr/bin/env python3
"""Separate the weight reaching the DY floor from its conditional recoil.

This is an exact decomposition of signed samples. Changes of the conditional
fraction include changes of flavour mixture and Born kinematics. A paired
shower restart on identical Born inputs is a separate test.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from balance_summary import FILES
from compare_dy import cov_signed, save
import study

BINS = {'zero': (0,), 'positive_below1': (1,), 'below1': (0,1),
        'one_to_two': (2,), 'below2': (0,1,2)}
GROUPS = ('light', 'heavy')


def counts(meta, path):
    """Disjoint cells for light floor, heavy floor and all other histories."""
    vals = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            key = r['group'], r['outcome']
            if key in vals or r['tag'] != meta['tag'].removesuffix('_mggrid'):
                raise ValueError('inconsistent history table')
            vals[key] = np.array([int(r['count']), int(r['neg'])])
    all_count = np.array([meta['n'],meta['negative']])
    rows = []
    for g in GROUPS:
        rows.extend(np.diff([[0,0], vals[g,'zero'], vals[g,'floor_below1'],
                             vals[g,'floor_below2'], vals[g,'floor']],axis=0))
    rows.extend(np.diff([[0,0], [0,0], vals['all','rest_below1'],
                         vals['all','rest_below2'], all_count - vals['all','floor']],axis=0))
    if (not np.array_equal(np.sum(rows,axis=0),all_count)
            or not np.array_equal(vals['all','zero'], rows[0]+rows[4])):
        raise ValueError('inconsistent zero/floor counts')
    return cov_signed(meta['n'],meta['J'],meta['rel'],*np.asarray(rows).T)


def components(ref, alt, bins):
    """Decompose sigma * f and propagate the joint signed count errors."""
    v = np.concatenate((ref[0],alt[0]))
    cov = np.zeros((24,24))
    cov[:12,:12],cov[12:,12:] = ref[1],alt[1]
    cells = np.eye(24).reshape(2,3,4,24)
    unit = cells[:,:,list(bins),:].sum(axis=2)
    outcome = {}
    jac = {}

    def put(name, value, deriv):
        outcome[name], jac[name] = value, deriv

    for i, g in enumerate(GROUPS):
        a = cells[:,i].sum(axis=1)
        u = unit[:,i]
        s = a @ v
        if np.min(s) <= 0:
            raise ValueError('no positive signed weight reaching the floor')
        f = (u @ v)/s
        df = (u - f[:,None]*a)/s[:,None]
        # Average over the two orders of changing the normalization
        # and the fraction. This shares their interaction equally.
        ds = s[1]-s[0]
        change = f[1]-f[0]
        norm = f.mean()*ds
        reply = s.mean()*change
        put(g+'_arrival', norm, f.mean()*(a[1]-a[0]) + ds*df.mean(axis=0))
        put(g+'_conditional', reply, s.mean()*(df[1]-df[0]) + change*a.mean(axis=0))
        put(g+'_net', norm+reply, u[1]-u[0])
        put(g+'_ref_pct', 100*f[0],100*df[0])
        put(g+'_alt_pct', 100*f[1],100*df[1])
        put(g+'_change_pp', 100*change,100*(df[1]-df[0]))
    rest = unit[1,2]-unit[0,2]
    put('other',rest@v,rest)
    total = (unit[1]-unit[0]).sum(axis=0)
    put('total',total@v,total)
    parts = ['light_arrival','light_conditional','heavy_arrival','heavy_conditional','other']
    if (not np.allclose(sum(jac[k] for k in parts), total,atol=1e-11,rtol=0)
            or not np.isclose(sum(outcome[k] for k in parts), total@v,atol=1e-10,rtol=0)):
        raise ValueError('failed differential identity')
    return {k:(y,np.sqrt(max(0.,jac[k]@cov@jac[k]))) for k,y in outcome.items()}


def analyze(samples, folder, mode, tags):
    suffix = '' if mode=='nominal' else '_mggrid'
    def sample(tag):
        return counts(samples[tag+suffix].meta,folder/f'{tag}_{mode}.csv')
    ref = sample('refdeep')
    for tag in tags:
        alt = sample(tag)
        for name, cells in BINS.items():
            row = dict(mode=mode,tag=tag,bin=name)
            for key,(value,se) in components(ref,alt,cells).items():
                row[key],row[key+'_se'] = value,se
            yield row


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('--input',type=Path,default=HERE/'evidence')
    args=ap.parse_args()
    data=study.read(args.input)
    save(args.out, [row for mode,tags in FILES.items()
                    for row in analyze(data,args.input/'handoff',mode,tags)])
