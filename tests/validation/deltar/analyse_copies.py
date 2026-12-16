#!/usr/bin/env python3
"""Validate conditional S folding with direct unweighted and all-trial checks.

The paired check uses every proposal, including rejects, separately for each
channel and stream. Quote ordinary-only and inclusive estimates conditional
on the trained grids and observed event counts per stratum. No shower or
sign is modified.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from analyse import write
from analyse_combined import step_comparison
from analyse_guarded import get_run
from analyse_sources import observables
from sources import copy_cases


def intervals(rows, accepted, stream=2):
    """One renewal block ends with each accepted draw of the requested stream."""
    if (rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all()
            or not np.isin(rows[:, 0], [1, 2]).all() or not np.isin(rows[:, 1], [0, 1]).all()
            or rows[-1, 1] != 1 or not np.array_equal(rows[rows[:, 1] == 1][:, [0, 2]], accepted)):
        raise ValueError('S-copy attempts and accepted draws disagree')
    # The stream is chosen once per block. Its sign distribution and
    # normalization can be very different from those of the other stream.
    if np.any((rows[:-1, 1] == 0) & (np.diff(rows[:, 0]) != 0)):
        raise ValueError('MINT stream changed within a block')
    _, hit, j, i, before, joint, collapsed, signed = rows[rows[:, 0] == stream].T
    if len(j) == 0:
        return np.empty((0, 5))
    tol = 1e-9 * np.maximum(1., before + j)
    if np.any((joint > before + tol) | (collapsed > joint + tol) | (abs(signed) > collapsed + tol)
              | (abs(i - signed) > j - joint + tol) | (j < 0.) | ((hit == 0) & (j > 1.))):
        raise ValueError('inconsistent signed masses or rejection')
    if stream == 1 and (np.any(abs(j-joint) > tol) or np.any(abs(i-signed) > tol)):
        raise ValueError('separate virtual stream contains hard contributions')
    starts = np.r_[0, np.flatnonzero(hit)[:-1]+1]
    return np.add.reduceat(np.column_stack([j, i, before-joint, joint-collapsed, (joint-signed)/2]),
                           starts, axis=0)


def pooled(groups):
    """Sums per fixed channel over copies and job splits. Propagate the denominators."""
    n = sum(len(rows) for rows in groups)
    if n < 2:
        raise ValueError('too few renewal blocks')
    mean, cov = np.zeros(4), np.zeros((4, 4))
    for x in groups:
        if not len(x) or np.any(x[:, 0] <= 0):
            raise ValueError('empty stratum or block')
        ratio = x[:, 1:].sum(axis=0)/x[:, 0].sum()
        mean += ratio * (len(x)/n)
        # One-block strata have a point estimate but no internal variance
        # estimate. Condition also on their measured values and flag them.
        if len(x) == 1:
            continue
        influence = (x[:, 1:] - x[:, :1]*ratio)/x[:, 0].mean()
        cov += np.cov(influence.T)*len(x)/n**2
    # Use the joint absolute normalization as the common unit.
    i, gain, cost, neg_s = mean
    f = (1-i)/2
    def se(*gradient):
        g = np.array(gradient)
        return np.sqrt(max(0., g @ cov @ g))

    return dict(n_blocks=n, strata=len(groups), singletons=sum(len(x)==1 for x in groups),
                before=(1-i/(1+gain))/2,
                before_se=se(-.5/(1+gain), i/2/(1+gain)**2, 0, 0),
                after=f, after_se=se(-.5, 0, 0, 0),
                drop=i*gain/2/(1+gain), drop_se=se(gain/2/(1+gain), i/2/(1+gain)**2, 0, 0),
                negH_after=f-neg_s, negS_after=neg_s, negS_before=(neg_s+gain/2)/(1+gain),
                abs_removed=gain, retained_for_labels=cost,
                folded_without_labels=(1-i/(1-cost))/2)


def trial_audit(root, case, info):
    groups, attempts, grids = defaultdict(list), {1: 0, 2: 0}, {}
    for line in (root/'nevents_unweighted').read_text().splitlines():
        name, n, *_ = line.split()
        if not int(n):
            continue
        ch = (root/name).parent
        base = re.sub(r'_\d+$', '', str(ch))
        grid = (ch/'mint_grids').read_text()
        if grid != grids.setdefault(base, grid):
            raise ValueError(f'{ch}: split uses different MINT grids')
        expected = f'IDE 17 {case.s_copies} {case.folding}'
        if [s.strip() for s in grid.splitlines() if s.lstrip().startswith('IDE 17')] != [expected]:
            raise ValueError(f'{ch}: inconsistent grid marker')
        rows = np.loadtxt(ch/'s_copy_audit.dat', ndmin=2)
        accepted = np.loadtxt(ch/'mint_audit.dat', ndmin=2)
        for stream in (1, 2):
            a = intervals(rows, accepted, stream)
            attempts[stream] += np.count_nonzero(rows[:, 0] == stream)
            if len(a):
                groups[base, stream].append(a)
    blocks = {key: np.concatenate(parts) for key, parts in groups.items()}
    for scope, streams, count in [('ordinary', (2,), info['n']-info['V']),
                                  ('all', (2, 1), info['n'])]:
        stats = pooled([v for (_, k), v in blocks.items() if k in streams])
        if stats['n_blocks'] != count:
            raise ValueError(f'incorrect {scope} event count')
        yield dict(process=info['process'], run=case.name, scope=scope,
                   attempts=sum(attempts[k] for k in streams), **stats)


def study(work, proc, labels, out):
    variables = observables(proc)
    data = {}
    for case in copy_cases(proc):
        if case.name not in labels:
            continue
        item = get_run(work, proc, case, variables)
        info = item[1]
        path = work/f'{proc}_{case.name}'
        rejected = []
        for step in range(3):
            txt = (path/'Events'/case.name/f'alllogs_{step}.html').read_text()
            rejected.append(sum(map(int, re.findall(
                r'Total phase-space points rejected for [^:\n]+:\s+(\d+)', txt))))
        info.update(copies=case.s_copies, energy_folds=case.xi_folds,
                    rejected0=rejected[0], rejected1=rejected[1], rejected2=rejected[2])
        out['samples'].append(info)
        data[case.name] = item
        if case.s_copies > 1:
            out['paired'].extend(trial_audit(path/'SubProcesses', case, info))
    for first, second in [('scbase', k) for k in data if k != 'scbase'] + [
            ('sc2', 'fold4'), ('sc4', 'fold8')]:
        if first in data and second in data:
            step_comparison(data[first], data[second], variables, out['steps'], out['checks'], out['bins'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--process', nargs='+', default=['dy', 'higgs', 'top'],
                   choices=['dy', 'higgs', 'top', 'jet'])
    p.add_argument('--cases', nargs='+', choices=[c.name for c in copy_cases('dy')])
    opt = p.parse_args()
    opt.out.mkdir(parents=True, exist_ok=True)
    data = dict(samples=[], paired=[], steps=[], checks=[], bins=[])
    for proc in opt.process:
        study(opt.work, proc, opt.cases or ([c.name for c in copy_cases(proc)]
              if proc == 'dy' else ['scbase', 'sc2']), data)
        print(proc, 'verified', flush=True)
    for name, rows in data.items():
        if rows:
            write(opt.out/f'copies_{name}.csv', rows)
