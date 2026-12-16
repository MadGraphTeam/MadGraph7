#!/usr/bin/env python3
"""Calibrate sign selection on fresh draws from the joint025 repeat grids."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import erfc, fsum, sqrt
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analyse import write
from analyse_histories import records
from analyse_proposals import blocks, proposals, signs


SEEDS = (7887, 8887, 9887, 10887, 11887)
FROZEN = ('input_app.txt', 'mint_grids', 'grid.MC_integer', 'moffset.dat',
          'FKS_params.dat', 'param_card.dat', 'initial_states_map.dat',
          'configs_and_props_info.dat', 'leshouche_info.dat', 'symfact.dat')


def log_info(job):
    log = job/'trace_run.log'
    if not log.exists():
        log = job/'log.txt'
    text = log.read_text()
    ijkl, = re.findall(r'Ranmar initialization seeds\s+(\d+)\s+(\d+)', text)
    seed, = re.findall(r'with seed\s+(\d+)', text)
    if (job/'randinit').read_text().strip() != 'r='+seed:
        raise ValueError(f'{job}: base seed mismatch')
    return int(seed), tuple(map(int, ijkl)), text


def probability_check(p, negative):
    if (p.shape != negative.shape or not len(p) or not np.isfinite(p).all()
            or np.any(p < 0.) or np.any(p > 1.+1.e-10)):
        raise ValueError('invalid conditional probabilities or event count')
    p = np.minimum(p, 1.)
    if np.any(negative & (p == 0.)) or np.any(~negative & (p == 1.)):
        raise ValueError('impossible sign for a deterministic hit')
    return dict(n=len(p), negative=int(negative.sum()), expected=p.sum(),
                variance=p @ (1.-p), deterministic=int(((p == 0.) | (p == 1.)).sum()))


def count_tail(probabilities, observed):
    """P(|K - E K| >= |observed - E K|) for independent Bernoulli choices.

    Multiply the generating polynomials (1 - p) + p*z. Short blocks use
    direct multiplication. Pairwise FFTs combine longer blocks with enough
    zero padding for the full convolution. Padding with p=0 is inert.
    """
    p = np.asarray(probabilities, dtype=float)
    n = len(p)
    if (p.ndim != 1 or not n or not 0 <= observed <= n or
            not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError('invalid sign distribution')
    mean = fsum(p)
    size = max(32, 1 << (n-1).bit_length())
    factors = np.pad(p, (0, size-n)).reshape(-1, 32)
    coeff = np.ones((len(factors), 1))
    for x in factors.T:
        new = np.zeros((len(coeff), coeff.shape[1]+1))
        new[:, :-1] = coeff * (1.-x[:, None])
        new[:, 1:] += coeff * x[:, None]
        coeff = new
    while len(coeff) > 1:
        degree = 2*(coeff.shape[1]-1)
        freq = np.fft.rfft(coeff, n=2*degree)
        coeff = np.fft.irfft(freq[::2]*freq[1::2])[:, :degree+1]
    mass = coeff[0]
    if (not np.isfinite(mass).all() or abs(mass.sum()-1.) > 1.e-8 or
            abs(mass[mass < 0.].sum()) > 1.e-8 or abs(mass[n+1:]).sum() > 1.e-8):
        raise ValueError('unstable count distribution')
    mass = np.maximum(0., mass[:n+1])
    tail = abs(np.arange(n+1)-mean) >= abs(observed-mean)
    return mass[tail].sum()/mass.sum()


def summarize(rows):
    n = sum(r['n'] for r in rows)
    negative = sum(r['negative'] for r in rows)
    mean = fsum(r['expected'] for r in rows)
    sd = sqrt(fsum(r['variance'] for r in rows))
    if sd == 0:
        raise ValueError('no stochastic sign choices')
    z = (negative-mean)/sd
    return dict(n=n, negative=negative, expected=mean, count_error=sd,
                difference=(negative-mean)/n, error=sd/n, pull=z,
                normal_two_sided=erfc(abs(z)/sqrt(2.)))


def channel(job, reference, used, seen):
    seed, (ij, kl), log = log_info(job)
    if (ij, kl) in used:
        raise ValueError(f'{job}: reused initial random state')
    used.add((ij, kl))
    for name in FROZEN:
        if (job/name).read_bytes() != (reference/name).read_bytes():
            raise ValueError(f'{job}: changed {name}')
    n = int((job/'input_app.txt').read_text().splitlines()[11].split()[1])
    data, hit = proposals(job, job, n)
    blocks(data, bounds=(1,))  # Check norms, signed closure and hit probabilities.
    if np.any(data[:, 0] != 2) or not np.array_equal(data[:, 5:10], data[:, 10:]):
        raise ValueError(f'{job}: expected mode 2 with the loop included in S')
    attempts = sum(map(int, re.findall(r'another call to the function:\s*(\d+)', log)))
    over = sum(map(int, re.findall(r'upper bound failure, novi:\s*(\d+)', log)))
    if len(data) != attempts or (data[:, 2] > 1.).sum() != over:
        raise ValueError(f'{job}: inconsistent MINT counts')
    path = job/'events.lhe'
    old = len(seen)
    seen.update(records(path))
    if len(seen)-old != n:
        raise ValueError(f'{job}: missing, extra or repeated events')
    p = data[hit, 5:10].sum(axis=1)/data[hit, 2]
    result = probability_check(p, np.fromiter(signs(path), dtype=bool))
    row = dict(seed=seed, channel=reference.parent.name+'/'+reference.name, ij=ij, kl=kl,
               grid_sha256=sha256((job/'mint_grids').read_bytes()).hexdigest(),
               attempts=attempts, overshoots=over, **result)
    return row, np.minimum(p, 1.)


def collect(splits, repeat, original):
    phases = sorted(repeat.glob('P*/GF*/sign_proposals.dat*'))
    references = [path.parent for path in phases]
    if len(references) != 42:
        raise ValueError('expected 42 split jobs in the hard repeat')
    # Both previous samples are excluded from the new statistic.
    used, seen = set(), set()
    for folder, base in ((original, 5887), (repeat, 6887)):
        for reference in references:
            job = folder/reference.relative_to(repeat)
            seed, state, _ = log_info(job)
            if seed != base or state in used:
                raise ValueError(f'{job}: inconsistent pilot state')
            used.add(state)
    rows, probabilities = [], []
    groups = defaultdict(list)
    totals = []
    for seed in SEEDS:
        start = len(probabilities)
        for ref in references:
            job = splits/ref.parent.name/f'RR{seed}_{ref.name}'
            r, p = channel(job, ref, used, seen)
            probabilities.append(p)
            if r['seed'] != seed:
                raise ValueError(f'{job}: wrong replica seed')
            groups[seed].append(r)
            rows.append(r)
        if sum(r['n'] for r in groups[seed]) != 200000:
            raise ValueError(f'{seed}: incomplete replica')
        result = summarize(groups[seed])
        tail = count_tail(np.concatenate(probabilities[start:]), result['negative'])
        totals.append(dict(seed=seed, **result, count_tail=tail))
    result = summarize(rows)
    tail = count_tail(np.concatenate(probabilities), result['negative'])
    totals.append(dict(seed='all', **result, count_tail=tail))
    return rows, totals


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('splits', 'repeat', 'original', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    details, summary = collect(args.splits, args.repeat, args.original)
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out/'fixed_row_channels.csv', details)
    write(args.out/'fixed_row_seeds.csv', summary)
    print(summary[-1])
