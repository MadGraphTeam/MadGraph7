#!/usr/bin/env python3
"""Measure the effect of the ISR angular boundary on the same Poisson draws."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

CUTS = (1., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10.)
EPS = 5.e-7
ECM = 13000.
NAMES = ('beam', 'evolution', 'damped')


def maximum(q, x):
    """Greatest evolution scale in the omitted strip, at z = x."""
    q, x = np.asarray(q), np.asarray(x)
    if not (np.isfinite(q).all() and (q > 0).all() and ((x > 0) & (x <= 1)).all()):
        raise ValueError('invalid Born support')
    return np.sqrt(EPS)*q*(1.-x)/np.sqrt(x)


def read_extra(path, ids, marks):
    """Verify the ordering relative to the independent parse of the original fields."""
    by_id = {s: i for i, s in enumerate(ids)}
    counts = np.bincount(marks[:, 0].astype(int), minlength=len(ids))
    offsets = np.cumsum(counts)-counts
    n = np.zeros(len(ids), dtype=int)
    coords = np.empty((len(marks), 3))
    seen = set()
    with gzip.open(path, 'rt') as src:
        for line in src:
            if line.startswith('EV '):
                k = by_id[line.split()[1]]
                if k in seen:
                    raise ValueError('duplicate event id')
                seen.add(k)
            elif line.startswith('MK '):
                _, v, l, p, leg, _, q, w, _, y, z, unbound = line.split()
                row = offsets[k]+n[k]
                if tuple(marks[row]) != (k, int(v), int(l), int(p), int(leg), float(q), float(w)):
                    raise ValueError('misaligned mark')
                coords[row] = float(y), float(z), float(unbound)
                n[k] += 1
    if len(seen) != len(ids) or not np.array_equal(n, counts) or not np.isfinite(coords).all():
        raise ValueError('incomplete mark stream')
    return coords


def validate(q, x, marks, coords):
    """Check ISR resolution against kinematics, independently of the binary."""
    mask = marks[:, 4] <= 2
    e, v = marks[mask, :2].T
    leg, t = marks[mask, 4:6].T
    e = e.astype(int)
    beam = leg.astype(int)-1
    y, z = coords[mask, :2].T
    if ((z < x[e, beam]-1.e-10).any() or (z >= 1.).any() or
            (y <= 0.).any() or (y >= 1.).any()):
        raise ValueError('mark outside radiation chart')
    formula = q[e]*(1.-z)*np.sqrt(y/z)
    formula[v == 1] *= np.sqrt(1.-y[v == 1])
    rel = np.abs(formula/t-1.)
    if not np.isfinite(rel).all() or np.max(rel, initial=0.) > 2.e-6:
        raise ValueError(f'wrong ISR coordinates or ordering (max {np.max(rel):g})')
    strip = y < EPS
    if np.any(t[strip] > maximum(q[e], x[e, beam])[strip]*(1.+2.e-6)):
        raise ValueError('ISR emission above endpoint bound')
    return float(np.max(rel, initial=0.))


def survival(n, row, site, k):
    """Apply the cut before summing competing marks at one site."""
    out = np.ones(2*n)
    if len(k):
        first = np.r_[0, np.flatnonzero((np.diff(row) != 0) | (np.diff(site) != 0))+1]
        mass = np.add.reduceat(k, first)
        if not np.isfinite(mass).all() or np.any(mass > 1.+1.e-10) or np.any(k < 0):
            raise ValueError('invalid site mass')
        np.multiply.at(out, row[first], np.maximum(0., 1.-mass))
    return out.reshape(n, 2)


def measure(n, marks, coord, grid, sv, ex):
    # Every event has two lists. All sectors of one site compete before
    # taking the product over sites. Average lists within a Born row first.
    r = 2*marks[:, 0].astype(int)+marks[:, 2].astype(int)-1
    p = marks[:, 3].astype(int)
    if (np.diff(r) < 0).any() or ((np.diff(r) == 0) & (np.diff(p) < 0)).any():
        raise ValueError('unexpected list ordering')
    in_strip = (marks[:, 4] <= 2) & (coord[:, 0] < EPS)
    if np.any(marks[in_strip, 5] > ECM*np.sqrt(EPS)):
        raise ValueError('global bound violated')
    for name, k in [('bounded', marks[:, 6]), ('positive', coord[:, 2])]:
        for cut in CUTS:
            idx, = np.flatnonzero(grid == cut)
            take = marks[:, 5] > cut
            keep = take & ~in_strip
            missing = take & in_strip
            new = survival(n, r[take], p[take], k[take])
            old = survival(n, r[keep], p[keep], k[keep])
            loss = np.bincount(r[missing], k[missing], minlength=2*n).reshape(n, 2)
            if name == 'bounded':
                np.testing.assert_allclose(new, sv[:, :, idx], atol=2.e-12, rtol=1.e-11)
                full = np.bincount(r[take], k[take], minlength=2*n).reshape(n, 2)
                np.testing.assert_allclose(full, ex[:, :, idx], atol=2.e-12, rtol=1.e-11)
            if np.any(new > old+1.e-12) or np.any(old-new > loss+1.e-12):
                raise ValueError('loss inequality')
            yield name, cut, int(missing.sum()), new.mean(1), old.mean(1), loss.mean(1)


def summarise(proc, base):
    meta = json.loads(base.with_suffix('.json').read_text())
    with np.load(base.with_suffix('.npz')) as z:
        n = len(z['ids'])
        if meta['process'] != proc or meta['n'] != n or not meta['isr_cover'] or n < 2:
            raise ValueError('invalid export')
        m = z['mk']
        path = base.with_suffix('.drp.gz')
        coords = read_extra(path, z['ids'], m)
        q = np.sqrt(z['shat'])
        x = q[:, None]*np.exp(z['yx'][:, None]*[1., -1.])/ECM
        upper = maximum(q[:, None], x).max(1)
        rel = validate(q, x, m, coords)
        with path.open('rb') as src:
            sha = hashlib.file_digest(src, 'sha256').hexdigest()
        for i, var in enumerate(NAMES):
            j = m[:, 1] == i+1
            for mode, cut, cnt, new, old, loss in measure(n, m[j], coords[j], z['tgrid'],
                                                       z['SV'][:, i], z['EX'][:, i]):
                row = dict(process=proc, variant=var, kernel=mode, cut=cut, n=n, seed=meta['seed'],
                           strip_marks=cnt, max_t=float(upper.max()), max_error=rel, drp_sha256=sha)
                for key, arr in [('possible', upper > np.maximum(z['q0'], cut)), ('adaptive', new),
                                 ('fixed', old), ('loss', loss), ('shift', new-old)]:
                    row[key] = np.mean(arr)
                    row[key+'_se'] = np.std(arr, ddof=1)/np.sqrt(n)
                yield row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('processes', choices=['dy', 'higgs', 'top', 'jet'], nargs='+')
    args = p.parse_args()
    if len(set(args.processes)) != len(args.processes):
        p.error('each process once')
    rows = []
    for process in args.processes:
        rows.extend(summarise(process, args.work/'data'/(process+'_probe')))
        print(process, 'validated', flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / 'first_strip.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
