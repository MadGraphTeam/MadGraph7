#!/usr/bin/env python3
"""Verify a paired order-1/order-2 channel run from cap_replay.py."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid(ch, order):
    raw = (ch / 'mint_grids').read_bytes().splitlines(keepends=True)
    i, = [i for i, row in enumerate(raw) if row.split()[:2] == [b'IDE', b'18']]
    words = [int(x) for x in raw[i].split()[2:]]
    check(len(words) == 30 and words[0] == 4 and words[24] == order, 'wrong IDE 18')
    words[24] = 0
    return raw[:i] + [words] + raw[i+1:]


def records(ch):
    blocks = re.findall(r'<event>\s*(.*?)\s*</event>', (ch / 'events.lhe').read_text(), re.S)
    table = np.loadtxt(ch / 'scale_after.dat', ndmin=2)
    check(table.shape == (len(blocks), 8) and np.isfinite(table).all(), 'bad mass audit size')
    for n, (block, (code, i, j, scale, pre, regen, post, err)) in enumerate(zip(blocks, table)):
        i, j = int(i), int(j)
        parts = block.splitlines()
        header = parts[0].split()
        cls, ceiling = re.findall(r' DR3 (\d) +(\S+)', block)[0]
        scalup = float(header[3])
        corr = [float(x) for x in re.findall(r"scalup_\d+_\d+='([^']+)'", block)]
        check(abs(float(ceiling)/scale-1) < 1e-12 and abs(scalup/scale-1) < 1e-7
              and all(abs(x/scale-1) < 1e-7 for x in corr if x > 0), 'wrong emitted start')
        check((code == 2 and cls in ('1', '2')) or (code == 1 and cls == '0'), 'wrong class')
        if code == 2:
            check(abs(pre-regen) < 1e-10*max(1., pre) and err < 1e-10 and
                  abs(scale/max(1., pre)-1) < 1e-12, 'wrong regenerated start')
        header[3] = 'Q'
        parts[0] = ' '.join(header)
        other = re.sub(r"scalup_(\d+_\d+)='[^']+'", r"scalup_\1='Q'", '\n'.join(parts))
        other = re.sub(r'( DR3 \d) +\S+', r'\1 Q', other)
        yield dict(cls=('S0', 'W', 'F')[int(cls)], n=n, i=i, j=j, scale=scale,
                   pre=pre, post=post, block=block, other=other)


def compare(path):
    meta = [json.loads((path / f'order{o}/rebuild.json').read_text()) for o in (1, 2)]
    for d in meta:
        del d['order'], d['sha256']['Source/run_card.inc']
    check(meta[0] == meta[1], 'different production inputs')
    m = meta[0]
    one, two = [path / f'order{o}/SubProcesses' / m['channel'] for o in (1, 2)]
    check(grid(one, 1) == grid(two, 2), 'training changed')
    hashes = {}
    for f in ('grid.MC_integer', 'res_1', 'first_audit.dat', 'mint_audit.dat'):
        check((one/f).stat().st_size > 0 and sha(one/f) == sha(two/f), f'different {f}')
        hashes[f] = sha(one / f)
    a, b = list(records(one)), list(records(two))
    check(len(a) == len(b) == m['events'], 'wrong number of events')
    out = []
    for cls, leg in (('S0', '-'), ('W', 'ISR'), ('W', 'FSR'), ('F', 'ISR'), ('F', 'FSR')):
        changes = []
        for x, y in zip(a, b):
            if x['cls'] != cls or (leg != '-' and (x['j'] <= 2) != (leg == 'ISR')):
                continue
            check((x['i'], x['j'], x['other']) == (y['i'], y['j'], y['other']),
                  f"changed row or history at event {x['n']}")
            if cls == 'F' and leg == 'ISR':
                check(y['pre'] <= x['pre']*(1+1e-12) and y['post'] <= x['post']*(1+1e-12),
                      'ceiling increased')
            else:
                check(x == y, 'unexpected change outside ISR complement')
            changes.append(y['scale']/x['scale'])
        out.append(dict(sample=m['export'], channel=m['channel'], cls=cls, leg=leg, n=len(changes),
                        lower=sum(int(r < 1.-1e-10) for r in changes),
                        median=np.median(changes) if changes else '',
                        minimum=min(changes) if changes else '', seed=m['seed'], **hashes))
    check(sum(r['n'] for r in out) == m['events'], 'incomplete class accounting')
    check(sum(r['lower'] for r in out) > 0, 'empty control')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('folders', nargs='+', type=Path)
    a = p.parse_args()
    rows = [r for path in a.folders for r in compare(path)]
    with a.out.open('w') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*(r[k] for k in ['sample', 'cls', 'leg', 'n', 'lower', 'median']))
