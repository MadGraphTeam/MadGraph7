#!/usr/bin/env python3
"""Conditional, fixed-coupling test on the full set of eligible negative H rows.

One H event is one statistical unit. The auxiliary shower is varied, not
the output shower. The explicit hard power and S capacity are bookkeepers.
This is NOT a scan of a full QCD cross section or of the Delta tables.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from analyse import write

LAMBDA = 0.5 ** np.arange(7)


def response(lam, soft, born, d, p):
    """H -> lambda H, S -> B + lambda(S-B), pool -> lambda pool.

    Both soft and born are divided by the *original* eligible H pool.
    Count a sign-flipped or empty S as unavailable. The sampled support,
    kinematics, scales, PDFs, Sudakov factors and all other inputs are fixed.
    """
    capacity = np.clip(soft + (1/lam - 1) * born, 0., 1.)
    return lam * capacity * d * p


def power(large, small):
    """Log2 ratio and paired delta-method error at adjacent lambda values."""
    a, b = large.mean(), small.mean()
    if min(a, b) <= 0:
        return np.nan, np.nan
    return (np.log2(a/b), (large/a-small/b).std(ddof=1)/np.sqrt(len(large))/np.log(2))


def collect(proc, trace, paths, threshold_rows=None):
    with np.load(trace) as z:
        if not (z['mode'] == 1).all():
            raise ValueError('requires a diagnostic trace')
        eligible = (z['kind'] == 2) & (z['raw'] < 0) & (z['trial_pt'] >= 0)
        for name in ('unsupported', 'no_opposite', 'above_start', 'retry'):
            eligible &= z[name] == 0
        if np.any(z['moved'][(z['kind'] == 2) & (z['raw'] < 0) & ~eligible] > 1e-12):
            raise ValueError('unexpected movement outside support')
        index = {key.tobytes().hex(): i for i, key in enumerate(z['digest'][eligible])}
        reference = np.stack([z[name][eligible] for name in ('start', 'kt', 'trial_pt', 'moved')])
    keys = set()
    data = np.full((len(index), len(LAMBDA), 15), np.nan)
    for path in paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                if threshold_rows is not None and float(row['forced_pt_max']) > float(row['q']):
                    threshold_rows.append(dict(process=proc, **row))
                i, = np.flatnonzero(float(row['lambda']) == LAMBDA)
                pos = (index[row['hash']], i)
                if pos in keys:
                    raise ValueError('duplicate probe')
                keys.add(pos)
                data[pos] = [float(row[k]) for k in
                             ('start', 'k', 'q', 'nominal_pt', 'soft_ratio', 'born_ratio',
                              'n', 'marked', 'isr', 'fsr', 'empty', 'retries',
                              'forced_pt_max', 'above_isr', 'above_fsr')]
    if (not len(index) or not np.isfinite(data).all()
            or not (data[:, :, :7] == data[:, :1, :7]).all()):
        raise ValueError('missing or inconsistent probes')
    start, k, q, trial, soft, born = data[:, 0, :6].T
    n, marked, isr, fsr, empty, retries, limit, hi, hf = data[:, :, 6:].transpose(2, 0, 1)
    if ((data[:, :, 6:] < 0).any() or (n != n[0, 0]).any() or n[0, 0] == 0
            or np.any(data[:, :, 6:12] % 1) or not (marked == isr + fsr).all()
            or np.any(hi % 1) or np.any(hf % 1) or np.any(hi > isr) or np.any(hf > fsr)
            or np.any(limit != limit[:, :1])
            or np.any((limit <= q[:, None]) & (marked != hi+hf))
            or np.any(marked + empty + retries > n) or np.any((soft <= 0) | (k <= 0))
            or np.any(q != np.maximum(3., k)) or np.any(q >= start)):
        raise ValueError('bad mark counts or unsupported threshold')
    d = np.minimum(k/start, 1.)
    nominal = response(1., soft, born, d, trial > q)
    if not np.allclose(reference, [start, k, trial, nominal], atol=1.e-12, rtol=1.e-12):
        raise ValueError('Born probe does not reproduce the original transfer')
    for guard in (False, True):
        previous = None
        cut = np.maximum(q, limit[:, 0]) if guard else q
        native = response(1., soft, born, d, trial > cut)
        for j, lam in enumerate(LAMBDA):
            ni = (hi if guard else isr)[:, j]
            nf = (hf if guard else fsr)[:, j]
            p = (ni + nf)/n[:, j]
            val = response(lam, soft, born, d, p)
            exponent, error = power(previous, val) if j else ('', '')
            yield dict(process=proc, guard=int(guard), n=len(p), repeats=int(n[0, j]),
                       coupling_ratio=lam, marked=int((ni+nf).sum()), isr=int(ni.sum()),
                       fsr=int(nf.sum()), empty=int(empty[:, j].sum()),
                       retries=int(retries[:, j].sum()), probability=p.mean(),
                       probability_err=p.std(ddof=1)/np.sqrt(len(p)),
                       response=val.mean(), error=val.std(ddof=1)/np.sqrt(len(p)),
                       coefficient=val.mean()/lam**2, power=exponent, power_error=error,
                       nominal=native.mean(), zero_born=int(np.count_nonzero(born <= 0)),
                       affected=int(np.count_nonzero(q < limit[:, 0])),
                       peak_probability=np.max(p))
            previous = val


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces', type=Path, help='PROC_ksafeaudit/trace.npz')
    p.add_argument('shards', type=Path, help='PROC_*.csv from conditional_scaling.cc')
    p.add_argument('out', type=Path)
    p.add_argument('--threshold-rows', type=Path, help='save probes where the guard raises the cut')
    args = p.parse_args()
    rows, affected = [], []
    for proc in ('dy', 'higgs', 'top'):
        rows.extend(collect(proc, args.traces/f'{proc}_ksafeaudit/trace.npz',
                            sorted(args.shards.glob(proc+'_*.csv')), affected))
    write(args.out, rows)
    if args.threshold_rows:
        write(args.threshold_rows, affected)


if __name__ == '__main__':
    main()
