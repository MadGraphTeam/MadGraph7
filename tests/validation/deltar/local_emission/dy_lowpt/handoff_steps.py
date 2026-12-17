#!/usr/bin/env python3
"""Resolve a step in the recoil ratio into S0, W and F contributions.

Each contribution uses the same inclusive Delta denominator. The signed
sum and its error must match the direct calculation, both per sample and
for the profile-induced change. F includes the ordinary complement too.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_dy as cmp
import edge_test
import study

CASES = (
    *(('refdeep', name, None, 1.) for name in
      ('igo', 'igp', 'igr', 'igc', 'native', 'coupling', 'partons', 'psproj', 'double', 'quad')),
    ('refdeep', 'livedeep', 'shape2', 1.),
    ('refdeep', 'qhalf', 'shapehalf', .5),
    ('refdeep_mggrid', 'mgexact_mggrid', 'mgshaped_mggrid', 1.),
)
PARTS = {'empty': 'S0', 'soft': 'S0', 'one': 'W', 'more': 'W',
         'remnant': 'F', 'remnant_isr': 'F'}
CLASSES = ('S0', 'W', 'F')


def intervals(q):
    return [('all', a, b) for a, b in edge_test.intervals(q, 'log')[1:3]]


def extract(core):
    rows = []
    for _, base, shaped, q in CASES:
        for tag in filter(None, (base, shaped)):
            bins = intervals(q)
            with (core / ('dy_' + tag + '.csv')).open() as f:
                for row in csv.DictReader(f):
                    key = row['region'], float(row['low']), float(row['high'])
                    if row['view'] != 'log' or key not in bins or row['part'] == 'total':
                        continue
                    if row['tag'] != 'dy_' + tag:
                        raise ValueError('wrong class source')
                    if row['part'] not in PARTS:
                        if int(row['n']) or row['part'] not in ('real', 'real_isr'):
                            raise ValueError('unexpected class in a Delta-r file')
                        continue
                    rows.append(dict(tag=tag, side=bins.index(key), part=row['part'],
                                     n=int(row['n']), neg=int(row['neg'])))
    return rows


def weights(rows, tag, sample, bins):
    counts = np.zeros((3, 2, 2), dtype=int)
    seen = set()
    for x in rows:
        if x['tag'] != tag:
            continue
        key = int(x['side']), x['part']
        if key in seen or key[0] not in (0, 1):
            raise ValueError('duplicate or invalid group')
        seen.add(key)
        n, neg = int(x['n']), int(x['neg'])
        if not 0 <= neg <= n or (x['part'] == 'empty' and n):
            raise ValueError('invalid group or exact zero in a positive bin')
        counts[CLASSES.index(PARTS[key[1]]), key[0]] += [n, neg]
    if len(seen) != 2*len(PARTS) or not np.array_equal(
            counts.sum(axis=0), [sample.bin(*b) for b in bins]):
        raise ValueError('class counts do not reproduce inclusive bins')
    m = sample.meta
    return cmp.cov_signed(m['n'], m['J'], m['rel'], *counts.reshape(-1, 2).T)


def analyze(rows, samples):
    for ref, base, shaped, q in CASES:
        bins = intervals(q)
        tags = [base, shaped] if shaped else [base]
        edge_test.check_independent([samples[t] for t in [ref, *tags]])
        b, cb = samples[ref].disjoint(bins)
        if np.any(b <= 0):
            raise ValueError('nonpositive reference')
        for tag, other in [(t, None) for t in tags] + ([(shaped, base)] if shaped else []):
            x, cx = weights(rows, tag, samples[tag], bins)
            a, ca = samples[tag].disjoint(bins)
            if other:
                y, cy = weights(rows, other, samples[other], bins)
                a0, c0 = samples[other].disjoint(bins)
                x, cx, a, ca = x-y, cx+cy, a-a0, ca+c0
            # The two reference rates are common to all three classes and
            # both numerator samples in a profile difference.
            grad = np.kron(np.eye(3), [-1./b[0], 1./b[1]])
            ref_grad = x.reshape(3, 2) * [1./b[0]**2, -1./b[1]**2]
            step = grad @ x
            cov = grad @ cx @ grad.T + ref_grad @ cb @ ref_grad.T
            direct = edge_test.observable(*edge_test.ratio(a, ca, b, cb), [-1., 1.])
            if not np.allclose([step.sum(), np.sqrt(cov.sum())], direct, rtol=1e-10, atol=1e-12):
                raise ValueError('inclusive contrast or uncertainty does not close')
            for label, c in zip((*CLASSES, 'sum'), np.vstack([np.eye(3), np.ones(3)])):
                left, right = c @ x.reshape(3, 2) / b
                yield dict(q=q, ref=ref, tag=tag, minus=other or '', component=label,
                           left=left, right=right, step_pp=100*c@step,
                           se_pp=100*np.sqrt(max(0., c@cov@c)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--input', type=Path, default=HERE/'evidence')
    args = p.parse_args()
    with (args.input/'boundary/classes.csv').open() as f:
        rows = list(csv.DictReader(f))
    cmp.save(args.out, list(analyze(rows, study.read(args.input))))
