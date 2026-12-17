#!/usr/bin/env python3
"""Measure how the native G functions change the signed no-emission proxy.

Only the private Y evaluation of the hazard is varied. Both the mode-3
projected NLO measure N and the ordinary Delta hard weight retain G.
Pair only equal draws, including equal ordinary-fold integrands. Results
are for a diagnostic e*(N-H_Delta), never a replacement generation law.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import floor_balance as b

VARIABLES = """
      double precision dr_alsf,dr_besf,dr_keep
      common/cgfunsfp/dr_alsf,dr_besf
"""
STORE = """
      if (dr_unit.eq.0) open(newunit=dr_unit,file='proxy.dat',form='unformatted',
     $     access='stream',status='new')
      write(dr_unit) drw(1:4,1:3),drw(1:4,6)
"""


def observe(sp, level=None, *, disable=False):
    pins = b.observe(sp, level)
    if disable:
        fks = sp/'fks_singular.f'
        anchor = '!     This history keeps its own G-functions and no-emission probability.'
        src = b.replace(fks.read_text(), b.DELTA, b.DELTA+VARIABLES)
        src = b.replace(src, anchor, anchor+"""
      dr_keep=dr_alsf
      if (first_proposal.and.imode.eq.1) dr_alsf=-1d0""")
        anchor = '     $     ,amp_split_xmcxsec)\n      if (mcatnlo_delta_mod) then'
        src = b.replace(src, anchor, anchor.replace('      if (mcatnlo_delta_mod)',
                                                   '      dr_alsf=dr_keep\n      if (mcatnlo_delta_mod)'))
        fks.write_text(src)
        pins['delta'] = b.pt.sha(fks)
    file = sp/'deltar_local.f'
    anchor = '      save total,sums,squares,largest'
    src = b.replace(file.read_text(), anchor, '      integer,save:: dr_unit=0\n'+anchor)
    anchor = '      total=total+[ab,sg]'
    file.write_text(b.replace(src, anchor, STORE+anchor))
    pins.update(observer=b.pt.sha(file), soft=b.pt.sha(Path(__file__)), disable=disable)
    return pins


def pairs(on, off):
    if on.shape != off.shape or on.shape[1:] != (4, 4):
        raise ValueError('need four Born groups and four components')
    if not (np.isfinite(on).all() and np.isfinite(off).all()):
        raise ValueError('invalid draw')
    if not np.array_equal(on[:, :, :2], off[:, :, :2]):
        bad = np.any(on[:, :, :2] != off[:, :, :2], axis=(1,2))
        raise ValueError(f'ordinary fold streams differ at draw {bad.argmax()} ({bad.sum()})')
    # The X part is frozen, both terms use the same Y probabilities.
    a, z = (x[:, :, 2] - x[:, :, 3] for x in (on, off))
    return np.stack((a, z, a-z), axis=-1)


def analyze(root):
    srcs = [root/k for k in ('reference','without')]
    meta = [json.loads((d/'manifest.json').read_text()) for d in srcs]
    draws = 0
    values, errors = [], []
    labels = ('proxy_native', 'proxy_no_G', 'change_due_to_G')
    cats = list(b.GROUPS) + ['light','all']
    if [m['sources']['disable'] for m in meta] != [False,True]:
        raise ValueError('missing G intervention')
    if any(len(m['records']) != 8 for m in meta):
        raise ValueError('incomplete channel set')
    for a, z in zip(*(m['records'] for m in meta)):
        for k in ('grid','training','channel','n','seed'):
            if a[k] != z[k]:
                raise ValueError(f'different {k}')
        x = pairs(*(np.fromfile(d/'copy/SubProcesses'/a['channel']/'proxy.dat',
                                np.float64).reshape(-1,4,4) for d in srcs))
        if len(x) != a['n']:
            raise ValueError('incomplete draw stream')
        draws += len(x)
        x = np.concatenate((x, x[:,:3].sum(axis=1,keepdims=True),
                            x.sum(axis=1,keepdims=True)), axis=1)
        values.append(x.mean(axis=0))
        errors.append(x.var(axis=0,ddof=1)/len(x))
    vals, se = np.sum(values,axis=0), np.sqrt(np.sum(errors,axis=0))
    rows = [dict(group=g,term=t,draws=draws,pb=vals[i,j],se_pb=se[i,j])
            for i,g in enumerate(cats) for j,t in enumerate(labels)]
    b.save(root/'soft.csv',rows)
    for row in rows:
        if row['term'] == labels[-1]:
            print(row['group'], row['pb'], row['se_pb'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--points',type=int,default=4000)
    parser.add_argument('--iterations',type=int,default=4)
    parser.add_argument('--read',action='store_true')
    args = parser.parse_args()
    if not args.read:
        for k, disable in (('reference',False),('without',True)):
            b.pt.train(args.src,args.out/k,args.seed,args.points,args.iterations,
                       observer=lambda sp,level: observe(sp,level,disable=disable))
    analyze(args.out)
