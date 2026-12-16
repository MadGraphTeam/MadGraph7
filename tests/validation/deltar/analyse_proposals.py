#!/usr/bin/env python3
"""Separate fluctuations in the unweighting decision and the final row choice.

Use all scalar generation attempts from trace_signs.py --proposals (or
--totals-only). The reference mixture is the observed number of hits per
channel and stream. No weights in the generated event file are changed.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import re

import numpy as np

from analyse import integration, write
from analyse_histories import records


BOUNDS = (1, 2, 4, 8, 16, np.inf)
PARTS = ('cut_H', 'other_H', 'cut_pivotal_S', 'other_S', 'V')


def blocks(a, bounds=BOUNDS):
    """Expected accepted negative masses for each bound, per renewal block.

    A proposal with r=f/U survives hit-or-miss with probability min(1,r/b)
    after multiplying the bound by b. Multiply numerator and denominator
    by b and take b -> infinity for the ideal estimate. Sampled stream and
    channel must stay fixed until the first hit, also in the last block.
    """
    if (not len(a) or a.shape[1] != 15 or not np.isfinite(a).all()
            or not np.isin(a[:, 1], [0, 1]).all() or a[-1, 1] != 1
            or len(np.unique(a[:, 0])) != 1):
        raise ValueError('invalid MINT proposal stratum')
    hit = a[:, 1] == 1
    starts = np.r_[0, np.flatnonzero(hit)[:-1]+1]
    r = a[:, 2]
    # For mode 1 the second mass vector is the prediction obtained by
    # applying keep to each row. For mode 2 both are already post-transfer.
    mass = np.concatenate((a[:, 5:].reshape((-1, 2, 5)),
                           a[:, (2, 4), None]), axis=2)
    if (np.any(mass < 0) or np.any(hit & (r == 0)) or np.any(~hit & (r >= 1))
            or np.any(a[:, 4] > r*(1+1e-10))
            or not np.allclose(mass[:, :, -1]-2*mass[:, :, :5].sum(2),
                               a[:, 3, None], atol=1e-10, rtol=1e-9)):
        raise ValueError('invalid acceptance or signed closure')
    if a[0, 0] == 1:
        if np.any(mass[:, :, :4]) or not np.array_equal(mass[:, 0], mass[:, 1]):
            raise ValueError('residual stream contains a transfer or ordinary row')
    elif a[0, 0] != 2 or np.any(mass[:, :, 4]):
        raise ValueError('invalid stream or virtual weight in ordinary stream')
    out = np.empty((len(starts), len(bounds), 2, 6))
    for k, b in enumerate(bounds):
        w = b/np.maximum(b, r) if np.isfinite(b) else np.ones_like(r)
        out[:, k] = np.add.reduceat(w[:, None, None]*mass, starts, axis=0)
    return out


def estimates(strata, *, class_shifts=False):
    """Fixed-mixture ratio estimates and covariance from independent blocks."""
    n = sum(len(x) for x in strata)
    if not n:
        raise ValueError('no sampled stratum')
    shape = strata[0].shape[1:]
    central = np.zeros(shape)
    covariance = np.zeros((central.size, central.size))
    for x in strata:
        denom = x[:, :, 0, 5, None, None]
        if np.any(denom <= 0):
            raise ValueError('empty renewal block')
        ratio = x.sum(0)/denom.sum(0)
        central += (len(x)/n)*ratio
        # Fix a single-block stratum at its point estimate, report its count.
        if len(x) > 1:
            influence = ((x-denom*ratio)/denom.mean(0)).reshape(len(x), -1)
            covariance += np.cov(influence, rowvar=False)*len(x)/n**2
    def fraction(b, p, columns=slice(5)):
        gradient = np.zeros_like(central)
        row = central[b, p]
        estimate = row[columns].sum()/row[-1]
        gradient[b, p, columns] = 1/row[-1]
        gradient[b, p, -1] = -estimate/row[-1]
        return estimate, gradient.ravel()

    def error(g):
        return np.sqrt(max(0., g @ covariance @ g))

    original, g0 = fraction(0, 0)
    for b, multiplier in enumerate(BOUNDS):
        f, g = fraction(b, 0)
        new, h = fraction(b, 1)
        row = dict(bound='ideal' if b == len(BOUNDS)-1 else multiplier,
                   neg=f, error=error(g), shift=f-original, shift_error=error(g-g0),
                   projected=new, projected_error=error(h), drop=f-new, drop_error=error(g-h))
        for j, part in enumerate(PARTS):
            value, z = fraction(b, 0, j)
            row[part] = value
            row[part+'_error'] = error(z)
            if class_shifts:
                base, z0 = fraction(0, 0, j)
                row[part+'_shift'] = value - base
                row[part+'_shift_error'] = error(z-z0)
        yield row


def signs(path):
    with path.open() as events:
        for line in events:
            if line.strip() == '<event>':
                yield float(next(events).split()[2].replace('D', 'E')) < 0


def proposals(folder, source, n):
    """Check accepted proposal indices before separating the two streams."""
    file = folder/'sign_proposals.dat'
    if not file.is_file():
        file = file.with_suffix('.dat.gz')
    data = np.loadtxt(file, ndmin=2)
    audit = np.loadtxt(source/'mint_audit.dat', ndmin=2)
    if not len(data) or data.shape[1] != 15:
        raise ValueError(f'{folder}: missing proposals or incompatible record')
    hit = data[:, 1] == 1
    if len(audit) != n or not np.array_equal(data[hit, :][:, (0, 2)], audit):
        raise ValueError(f'{folder}: MINT audit mismatch')
    if (not hit[-1] or np.any((data[:-1, 0] != data[1:, 0]) & ~hit[:-1])
            or not np.isin(data[:, 0], [1, 2]).all()):
        raise ValueError('MINT switched streams inside a renewal block')
    return data, hit


def study(export, replay, cuts, *, generation=None, factor=1):
    """Predict hits with nominal and enlarged bounds from one full sample.

    generation is the directory of a fresh rerun of the same channel jobs
    with both bounds multiplied by factor. Its recorded r is f/(factor*U),
    so a target b in units of the original U corresponds to b/factor.
    """
    if factor < 1 or not np.isfinite(factor) or (generation is None and factor != 1):
        raise ValueError('invalid envelope factor')
    proc, tag = export.name.split('_', 1)
    source = export/'SubProcesses'
    info = integration(export/'Events'/tag)
    groups = defaultdict(list)
    matched, grids = {}, {}
    raw_signs, probabilities = [], []
    excesses = [0, 0]
    logged_attempts = 0
    logged_excesses = [0, 0]
    attempts = 0
    for line in (source/'nevents_unweighted').read_text().splitlines():
        name, n, *_ = line.split()
        if not int(n):
            continue
        p = Path(name).parent
        base = re.sub(r'_\d+$', '', str(p))
        digest = hashlib.sha256((source/p/'mint_grids').read_bytes()).digest()
        if grids.setdefault(base, digest) != digest:
            raise ValueError(f'{base}: incompatible split grids')
        folder = (replay/'replay' if generation is None else generation)/'SubProcesses'/p
        inputs = source/p if generation is None else folder
        if generation is not None:
            log = (inputs/'log.txt').read_text()
            for key in ('Ordinary', 'Virtual'):
                values = re.findall(rf'MC{key}EnvelopeFactor\s*=\s*(\S+)', log)
                if len(values) != 1 or float(values[0]) != factor:
                    raise ValueError(f'{p}: incorrect {key} factor')
            logged_attempts += sum(map(int, re.findall(r'another call to the function:\s*(\d+)', log)))
            for k, name_v in enumerate(('virt', 'novi')):
                logged_excesses[k] += sum(map(int, re.findall(rf'upper bound failure, {name_v}:\s*(\d+)', log)))
            for key in ('input_app.txt', 'mint_grids', 'grid.MC_integer', 'randinit'):
                if (inputs/key).read_bytes() != (source/p/key).read_bytes():
                    raise ValueError(f'{p}: changed {key}')
        data, hit = proposals(folder, inputs, int(n))
        attempts += len(data)
        events = inputs/'events.lhe'
        fingerprint = list(records(events))
        if (len(fingerprint) != int(n)
                or (generation is None and fingerprint != list(records(folder/'events.lhe')))
                or len(set(fingerprint)) != int(n) or matched.keys() & set(fingerprint)):
            raise ValueError(f'{p}: missing, duplicate or changed event')
        matched.update(dict.fromkeys(fingerprint))
        raw_signs.extend(signs(events))
        probabilities.extend(data[hit, 5:10].sum(axis=1)/data[hit, 2])
        for vn in (1, 2):
            subset = data[data[:, 0] == vn]
            if len(subset):
                groups[base, vn].append(blocks(subset, np.asarray(BOUNDS)/factor))
                excesses[vn-1] += np.count_nonzero(subset[:, 2] > 1)
    if generation is None:
        logged_attempts = info['attempts']
        logged_excesses = [info['over_virt'], info['over_novi']]
    if attempts != logged_attempts or excesses != logged_excesses:
        raise ValueError(f'{tag}: attempt or overshoot count mismatch {attempts} {excesses}')
    strata = [np.concatenate(parts) for parts in groups.values()]
    p = np.array(probabilities)
    if np.any(p < 0) or np.any(p > 1+1e-10) or len(p) != len(raw_signs):
        raise ValueError('invalid negative-row probability')
    # The sign conditional on a hit is Bernoulli with known probability.
    # This tests row sampling independently of what caused the hit.
    se = np.sqrt(p @ (1-p))/len(p)
    summary = dict(process=proc, run=tag, cuts=int(cuts), n=len(p), attempts=attempts,
                   strata=len(strata), singletons=sum(len(s) == 1 for s in strata),
                   overshoots=sum(excesses), grid_neg=info['rate_neg'],
                   observed=np.mean(raw_signs), hit_mean=p.mean(), selection_se=se,
                   selection_pull=(np.mean(raw_signs)-p.mean())/se if se else '')
    for row in estimates(strata, class_shifts=cuts):
        if not cuts:
            for part, label in (('other_H', 'H'), ('other_S', 'S')):
                row[label] = row[part]
                row[label+'_error'] = row[part+'_error']
            for part in PARTS[:-1]:
                del row[part], row[part+'_error']
        yield dict(**summary, **row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='directory with generated process_run exports')
    parser.add_argument('traces', type=Path, help='directory with process_run/replay observers')
    parser.add_argument('out', type=Path)
    parser.add_argument('names', nargs='+')
    parser.add_argument('--cuts', action='store_true', help='observer included jet flags, not --totals-only')
    args = parser.parse_args()
    results = []
    for name in args.names:
        results.extend(study(args.work/name, args.traces/name, args.cuts))
        print(name, 'verified')
    write(args.out, results)
