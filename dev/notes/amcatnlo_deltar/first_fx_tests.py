#!/usr/bin/env python3
"""Absolute-spectrum tests in the three-sample W+ study.

Run first_fxfx.py --archive PATH first when updating the input data.
Use the signed counts at fixed Born multiplicity. Each event fills one
bin or one flow cell, so all diagonal second moments and off-diagonal
covariances follow from the positive and negative counts.
"""
import math
import numpy as np
from first_fxfx import CUTS, METHODS, PARTS, OBS, FORMAT, Exposure, file, read, write, require


def probability(t, rank):
    """Upper chi-squared probability via the incomplete-gamma recurrence."""
    if not rank:
        return None
    x = t / 2
    if not x:
        return 1.
    odd = rank % 2
    base = math.erfc(math.sqrt(x)) if odd else math.exp(-x)
    terms = (0.5 * k for k in range(1 if odd else 2, rank, 2))
    return min(1., math.fsum([base] + [
        math.exp(s * math.log(x) - x - math.lgamma(s + 1)) for s in terms
    ]))


def covariance(files, q, obs, ids):
    count = len(ids)
    mu, absolute, squares = np.zeros((3, count))
    cov = np.zeros((count, count))
    for f in files:
        positive, negative = np.array([f.samples[q, obs, i] for i in ids], float).T
        signed = positive - negative
        hits = positive + negative
        weight = f.J / f.N
        rate = weight * signed
        mu += rate
        absolute += weight * hits
        squares += weight ** 2 * hits
        cov += (weight ** 2 * f.N * np.diag(hits) - np.outer(rate, rate)) / (f.N - 1)
        cov += (f.dJ / f.J) ** 2 * np.outer(rate, rate)
    support = np.divide(absolute ** 2, squares, out=np.zeros(count), where=squares > 0)
    return mu, cov, support


def compare(src, q, obs):
    profile = src['df'][0].profile
    ids = sorted(i for (key, i), cell in profile.items() if key == obs and cell[0] == 'bin')
    ref, a, h = covariance(src['df'], q, obs, ids)
    alt, b, g = covariance(src['rb'], q, obs, ids)
    v = a + b
    mask = ((np.minimum(h, g) >= 20. - 1.e-12) &
            (ref > 2 * np.sqrt(np.maximum(0., a.diagonal()))) &
            (v.diagonal() > 0))
    row = dict(observable=obs, cut_GeV=q, regular_bins=len(ids),
               tested_bins=int(mask.sum()), rank=0, chi2=None, p=None, holm=None)
    if not mask.any():
        return row
    sd = np.sqrt(v.diagonal()[mask])
    u = (alt - ref)[mask] / sd
    r = v[np.ix_(mask, mask)] / np.outer(sd, sd)
    values, vectors = np.linalg.eigh(r)
    require(values[0] >= -1.e-10 * values[-1], 'indefinite covariance', obs, q)
    keep = values > max(1.e-10, 1.e-9 * values[-1])
    zero = values <= 100 * np.finfo(float).eps * len(sd) * values[-1]
    projections = vectors.T @ u
    t = float(np.sum(projections[keep] ** 2 / values[keep]))
    rank = int(keep.sum())
    significant_null = np.linalg.norm(projections[zero]) > 1.e-6 * max(1., np.linalg.norm(u))
    row.update(rank=rank, chi2=t, p=None if significant_null else probability(t, rank))
    return row


def compute(data, physical=True):
    src = {m: [Exposure(data, m, n, physical) for n in PARTS] for m in METHODS}
    require(all(f.profile == src['df'][0].profile for group in src.values() for f in group), 'bin edges')
    tests = [compare(src, q, obs) for obs in OBS for q in CUTS]
    require(len(tests) == 33)
    ordered = sorted((r for r in tests if r['p'] is not None), key=lambda r: r['p'])
    bound = 0.
    for i, row in enumerate(ordered):
        bound = max(bound, (len(tests) - i) * row['p'])
        row['holm'] = min(1., bound)
    for row in tests:
        for key in ('chi2', 'p', 'holm'):
            value = row[key]
            row[key] = '' if value is None else format(value, '.10g')
    return tests


if __name__ == '__main__':
    write(file('tests'), compute({key: read(file(key)) for key in FORMAT}))
    print('Checked 11 observables at three merging scales.')
