#!/usr/bin/env python3
"""Conditional recoil veto scan with the *same* hard events at every coupling.

Reuse the weak_response mark trials. Only the output shower has to run again.
The factor lambda on the transfer is inserted explicitly, with the original
capacity, signs, and hidden choices. This is distinct from response.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent/'weak_response')]
from analyse import load_table, write
from analyse_histories import records
from analyse_sources import marks
from weak_response import read_marks
from joint_scan.response import ratio

FIELDS = ['ievt', 'status', 'isorh', 'w_lhe', 'tt_pt']
LEVELS = range(9)


def align(lhe, src):
    ref = load_table(lhe.with_suffix('.csv'), FIELDS)
    with np.load(src/'trace/trace.npz') as data:
        lookup = {k.tobytes(): i for i, k in enumerate(data['digest'])}
        order = np.array([lookup.pop(key) for key in records(lhe)])
        if lookup or len(order) != len(data['digest']) or len(order) != len(ref['ievt']):
            raise ValueError('trace and LHE events differ')
        if not np.array_equal(data['kind'][order], ref['isorh']):
            raise ValueError('S/H identities differ')
        keep, _ = marks(lhe, {'w': ref['w_lhe']})
        if np.max(np.abs(1-keep-data['moved'][order])) > 2.e-14:
            raise ValueError('DR1 identity failed')
    trials, _ = read_marks(sorted((src/'marks').glob('marks_b*_*.csv')), len(order))
    if np.max(abs(trials[0]['g0'][order] - (1-keep))) > 1.e-12:
        raise ValueError('original-seed check failed')
    if any(abs(trials[k+1]['lam'] - 2.**-k) > 1.e-15 for k in LEVELS):
        raise ValueError('incorrect set of auxiliary couplings')
    return ref, [trials[k+1]['mean'][order] for k in LEVELS]


def shower(driver, lhe, out, k, seed):
    env = dict(os.environ, MG7_JOINT_ALPHA=f'{.118*2.**-k:.16f}')
    with out.with_suffix('.log').open('w') as log:
        subprocess.run([driver.resolve(), '--lhe', lhe, '--out', out, '--seed', str(seed),
                        '--event-seeds'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def read_shower(out, k, seed, ref):
    header = out.with_suffix('.summary.txt').read_text()
    if any(s not in header for s in ('exit_status = 0', 'event_seeds = on', f'seed = {seed}\n',
                                     'pythia_version = 8.318', 'events_failed = 0')):
        raise ValueError(f'incorrect shower settings in {out}')
    for which in ('TimeShower', 'SpaceShower'):
        alpha, = re.findall(rf'{which}:alphaSvalue = (\S+)\s+ok', header)
        power, = re.findall(rf'{which}:alphaSorder = (\S+)\s+ok', header)
        if abs(float(alpha)-.118*2.**-k) > 1.e-12 or int(power) != 0:
            raise ValueError('wrong output coupling')
    d = load_table(out.with_suffix('.csv'), FIELDS)
    if (np.any(d['status']) or not np.isfinite(d['tt_pt']).all() or (d['tt_pt'] < 0).any()
            or any(not np.array_equal(d[key], ref[key]) for key in ['ievt', 'isorh', 'w_lhe'])):
        raise ValueError('event order, weights, labels or recoil failed')
    return d['tt_pt']


def local_power(current, previous):
    """Power of lambda over a factor of two. Keep the covariance of the two samples."""
    if previous is None or previous.mean()*current.mean() <= 0:
        return '', ''
    r, se = ratio(previous, current)
    return np.log2(r), se/(r*np.log(2.))


def report(weights, is_s, marks_by_level, recoils):
    previous = {}
    for k, pt in enumerate(recoils):
        lam = 2.**-k
        reduced = weights*marks_by_level[k]*lam
        bound = .5*abs(reduced)
        signed, signed_err = ratio(-reduced, weights)
        for q in (200., 400.):
            specs = [('moving', c, q*np.exp(-c/np.sqrt(lam))) for c in (.4, .566, .8, 1.131, 1.6)]
            if q == 200:
                specs.extend([('fixed', v, v) for v in (10., 30.)])
            for mode, par, v in specs:
                if v < 8.:
                    continue
                accept = (pt < v).mean(0)
                change = -reduced*accept
                key = mode, q, par
                p, ep = local_power(change, previous.get(key))
                ps, eps = local_power(change*is_s, previous.get(key+('S',)))
                previous[key] = change
                previous[key+('S',)] = change*is_s
                r, e = ratio(change, bound)
                yield dict(level=k, lam=lam, Q=q, mode=mode, parameter=par, cut=v,
                           s_pass=accept[is_s].mean(), delta_pb=change.mean(),
                           error_pb=change.std(ddof=1)/np.sqrt(len(weights)),
                           bound_pb=bound.mean(), bound_share=r, share_error=e,
                           signed_closure=signed, signed_error=signed_err,
                           local_power=p, power_error=ep, s_power=ps, s_power_error=eps)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('lhe', type=Path, help='original top_symminspect.lhe, with its CSV alongside')
    cmd.add_argument('weak', type=Path, help='weak_response run directory with trace/ and marks/')
    cmd.add_argument('showers', type=Path, help='directory for repeated output showers')
    cmd.add_argument('out', type=Path, help='output table')
    cmd.add_argument('--driver', type=Path, help='generate fresh files with shower_fixed before analysing')
    cmd.add_argument('--jobs', type=int, default=3)
    a = cmd.parse_args()
    ref, by_level = align(a.lhe, a.weak)
    a.showers.mkdir(parents=True, exist_ok=True)

    def get(k, s):
        prefix = a.showers/f'k{k}_s{s}'
        if a.driver:
            if prefix.with_suffix('.csv').exists():
                raise ValueError('use a fresh directory to generate showers')
            shower(a.driver, a.lhe, prefix, k, s)
        return read_shower(prefix, k, s, ref)

    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        spectrum = (np.array(list(pool.map(lambda s: get(k, s), range(610001, 610009)))) for k in LEVELS)
        rows = list(report(ref['w_lhe'], ref['isorh'] == 1, by_level, spectrum))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, rows)


if __name__ == '__main__':
    main()
