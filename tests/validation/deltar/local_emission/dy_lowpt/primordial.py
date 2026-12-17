#!/usr/bin/env python3
"""One-setting, common-event-seed DY replay with primordial transverse momentum.

Use the original audit driver, unmodified. Only the primordial-kT lock is
overridden. All other shower settings, events and normalizations are fixed.
This is a sensitivity check on the infrared endpoint, not a particle-level
prediction. Include retries in all histograms and report them separately.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'continuation'))
import handoff as hf


EXTRA = ['--allow-unsafe', '--set', 'BeamRemnants:primordialKT = on']


def headers(old, new):
    if hf.check_inputs(old, 'nominal') != hf.check_inputs(new, 'nominal'):
        raise ValueError('changed shower instances')
    for header, value in [(old, 'off'), (new, 'on')]:
        if not all(x in header.splitlines() for x in ('event_seeds = on', 'exit_status = 0')):
            raise ValueError('unsuccessful or unpaired replay')
        for k, v in [('BeamRemnants:primordialKT', value), ('PartonLevel:MPI', 'off'),
                     ('HadronLevel:all', 'off')]:
            rx = r'^[ \t]*'+re.escape(k)+r'[ \t]*=.*?(?:ok|OVERRIDDEN) \(([^)]+)\)'
            if set(re.findall(rx, header, re.M)) != {v}:
                raise ValueError(f'unexpected {k} for {value} control')
        if any('OVERRIDDEN (' in line and 'BeamRemnants:primordialKT' not in line
               for line in header.splitlines()):
            raise ValueError('unexpected tuning override')


def checked(work, tag):
    _, old, meta, _, _, params, header = hf.inputs(work, tag)
    start = work/'dy_deep/primordial'/tag
    proof = json.loads(start.with_suffix('.pair.json').read_text())
    headers(header, start.with_suffix('.summary.txt').read_text())
    actual = dict(tag=tag, params=params+EXTRA, n=int(meta['summary']['events_ok'].split()[0]),
                  driver_hash=hf.sha(work/'build/shower_deltar'), lhe_hash=meta['input_sha256'],
                  original=hf.sha(old.with_suffix('.csv')), altered=hf.sha(start.with_suffix('.csv')),
                  before_ceiling=hf.sha(old.with_suffix('.ceiling.csv')),
                  after_ceiling=hf.sha(start.with_suffix('.ceiling.csv')))
    if any(actual[k] != proof[k] for k in actual):
        raise ValueError('primordial replay hash mismatch')
    return start


def replay(work, tag):
    event, old, meta, mode, _, params, header = hf.inputs(work, tag)
    n = int(meta['summary']['events_ok'].split()[0])
    if not tag.startswith('dy_') or not n:
        raise ValueError('expected a DY sample')
    target = work/'dy_deep/primordial'/tag
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.with_suffix('.pair.json').exists():
        raise FileExistsError(target)
    driver = work/'build/shower_deltar'
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        lhe = Path(scratch)/'events.lhe'
        with gzip.open(event, 'rb') as binary, lhe.open('wb') as plain:
            shutil.copyfileobj(binary, plain)
        with target.with_suffix('.log').open('w') as log:
            subprocess.run([driver, '--lhe', lhe, '--out', target]+params+EXTRA,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    headers(header, target.with_suffix('.summary.txt').read_text())
    return summarize(work, tag, event, old, meta, mode, params, target, driver, n)


def summarize(work, tag, event, old, meta, mode, params, target, driver, n):
    info = hf.integration(event.parent)
    rel = info['dJ']/info['J']
    record = dict(tag=tag, n=n, params=params+EXTRA, driver_hash=hf.sha(driver),
                  lhe_hash=hf.sha(event), original=hf.sha(old.with_suffix('.csv')),
                  altered=hf.sha(target.with_suffix('.csv')),
                  before_ceiling=hf.sha(old.with_suffix('.ceiling.csv')),
                  after_ceiling=hf.sha(target.with_suffix('.ceiling.csv')))
    traces = []
    for path in [old, target]:
        table = np.loadtxt(path.with_suffix('.ceiling.csv'), delimiter=',', skiprows=1,
                           dtype=str, usecols=(0,1,2,4,14,16,17,18,19,20,21,22,24,25,26))
        if (len(table) != n or not np.array_equal(table[:,0].astype(int),np.arange(n))
                or table[:,1].astype(int).any() or (mode and table[:,12].astype(int).any())):
            raise ValueError('invalid shower event')
        traces.append(table)
    a, b = traces
    if not np.array_equal(a[:,:4],b[:,:4]):
        raise ValueError('changed classes or starts')
    changed = np.any(a[:,4:] != b[:,4:], axis=1)
    retries = (a[:,4].astype(int) != 1) | (b[:,4].astype(int) != 1)
    record.update(retries=int(retries.sum()), changed_trace=int(changed.sum()),
                  changed_single_try=int((changed & ~retries).sum()))
    del a, b, traces, table
    before, after = [np.loadtxt(path.with_suffix('.csv'),delimiter=',',skiprows=1,
                                usecols=(0,1,7,9,10,11)) for path in (old,target)]
    if (before.shape != (n,6) or not np.array_equal(before[:,:3],after[:,:3])
            or not np.array_equal(before[:,0],np.arange(n)) or before[:,1].any()
            or not np.all(np.isfinite(after)) or not np.all(np.isfinite(before))
            or not np.allclose(abs(before[:,2]),info['J'],rtol=1.e-6)
            or record['lhe_hash'] != meta['input_sha256']):
        raise ValueError('corrupt paired event weights or kinematics')
    record['max_dm'] = float(np.max(abs(before[:,3]-after[:,3])))
    data = list(moments(before[:,2],rel,before[:,4],before[:,5],after[:,4],after[:,5]))
    with target.with_suffix('.paired.csv').open('w') as stream:
        wr = csv.DictWriter(stream, fieldnames=data[0], lineterminator='\n')
        wr.writeheader()
        wr.writerows(data)
    target.with_suffix('.pair.json').write_text(json.dumps(record, indent=2)+'\n')
    checked(work,tag)
    print(tag,n,record['retries'],record['changed_trace'],record['max_dm'],flush=True)


def moments(w, rel, p, y, pk, yk):
    """Paired signed totals including the contribution from the zero bin."""
    pos = np.nextafter(0.,1.)
    bands = [(0.,pos), (0.,.5), (0.,1.), (0.,2.), (0.,5.), (0.,10.),
             (2**(-1/3),1.), (1.,2**(1/3)), (1.,2.), (2.,5.), (5.,10.), (10.,np.inf)]
    for region in ('all','central','forward'):
        def select(z):
            if region == 'all':
                return np.ones_like(z,dtype=bool)
            return abs(z)<.5 if region == 'central' else abs(z)>=3.5
        old, new = select(y), select(yk)
        for lo, hi in bands:
            before = w * old * (lo<=p) * (p<hi)
            after = w * new * (lo<=pk) * (pk<hi)
            sent = after * (p==0.)
            row = dict(region=region, low=lo, high=hi)
            for key, vec in [('before',before), ('after',after), ('migration',after-before),
                             ('from_zero',sent)]:
                row[key+'_pb'] = float(vec.mean())
                row[key+'_se'] = float(np.hypot(np.std(vec,ddof=1)/np.sqrt(len(w)),rel*vec.mean()))
            yield row


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('tags',nargs='+')
    args = ap.parse_args()
    for name in args.tags:
        replay(args.work.resolve(), name)
