#!/usr/bin/env python3
"""Estimate transfers and output-shower scale responses on one hard sample.

Input: an *unguarded mode-1* ksafeaudit run and a matching guardinspect
control. Match complete hard events modulo DR1. Reconstruct the weight of
each H/S allocation from partners.npz. Always average replicas by LHE index
before estimating a variance. No event is discarded or resampled here.
"""
import argparse
from pathlib import Path

import numpy as np

from analyse import matrix, moments, sample, write
from analyse_histories import records
from analyse_paired import transfer_drop
from analyse_sources import downstream, marks, observables
from replicas import read, ratios

PROCESSES = ('dy', 'higgs', 'top')
TAG = 'ksafeaudit'


def inspect_match(path0, path1):
    """Compare the entire, ordered event payload, ignoring only the DR1 suffix."""
    def payload(path):
        active = False
        with path.open('rb') as stream:
            for line in stream:
                if line.strip() == b'<event>':
                    active = True
                if active:
                    if line.lstrip().startswith(b'#aMCatNLO'):
                        line = line.partition(b' DR1 ')[0].rstrip()
                    yield line
                if line.strip() == b'</event>':
                    active = False
        if active:
            raise ValueError('incomplete event')
    from itertools import zip_longest
    if any(a != b for a, b in zip_longest(payload(path0), payload(path1))):
        raise ValueError(f'{path1} and {path0} have different hard events')


def profile_weights(n, row, kt, q, amount, start, pt, capacity, moved, guarded):
    """Return removed fractions on the diagnostic measure for every event.

    Any number of H partners can contribute to one S. The fraction of the
    selected row that is allocated is 1-capacity when partners are present.
    The guard rejects a *trial*, therefore the entire single-trial response
    on the selected row is zero or unchanged. It never reallocates capacity.
    """
    if (row.ndim != 1 or not np.issubdtype(row.dtype, np.integer)
            or (row < 0).any() or (row >= n).any()
            or not np.isfinite([kt, q, amount]).all() or np.any(kt <= 0)
            or np.any(amount <= 0) or np.any(q != np.maximum(3., kt))
            or np.any(q >= start[row]) or np.any(pt[row] < 0)
            or not np.isfinite([start, pt, capacity, moved, guarded]).all()
            or np.any((capacity < 0) | (capacity > 1))):
        raise ValueError('wrong trial, allocation or threshold')
    pool = np.bincount(row, amount, minlength=n)
    allocation = (1.-capacity[row])*amount/pool[row]
    x = np.minimum(1., kt/start[row])
    y = kt / np.maximum(kt, pt[row])
    def evaluated(profile):
        weight = allocation*(pt[row] > q)*profile
        return np.bincount(row, weight, minlength=n)
    before = evaluated(x)
    if (not np.allclose(before, moved, rtol=0, atol=2e-12)
            or np.any((abs(guarded) > 2e-13) & (abs(before-guarded) > 2e-12))):
        raise ValueError('guarded or original transfer failed closure')
    active = guarded > 0
    out = dict(legacy=before, linear=active*before,
               symmetric=active*evaluated(2*x/(1+x)),
               quadratic=active*evaluated(x*x/(x*x + .25**2)),
               root=active*evaluated(np.sqrt(x)),
               geometric=active*evaluated(np.sqrt(x*y)),
               local_window=active*evaluated(y), undamped=active*evaluated(1.))
    if not all(np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1+1e-12
               for w in out.values()):
        raise ValueError('unphysical retention')
    return out


def weights(proc, work, traces, runs, data, check_symmetric):
    name = f'{proc}_{TAG}'
    source = work/'observables'/(name+'.lhe')
    guarded = runs/'observables'/f'{proc}_guardinspect.lhe'
    inspect_match(source, guarded)
    keep, _ = marks(source, data)
    guard, _ = marks(guarded, data)
    with np.load(traces/name/'trace.npz') as tr, np.load(traces/name/'partners.npz') as p:
        keys = {item.tobytes(): i for i, item in enumerate(tr['digest'])}
        order = np.array([keys.pop(key) for key in records(source)])
        if keys or not np.all(tr['mode'] == 1) or not np.all(tr['kind'][order] == data['isorh']):
            raise ValueError('wrong reference events or mode')
        if not np.allclose(keep, tr['keep'][order], rtol=0, atol=2e-14):
            raise ValueError('different reference DR1')
        by_origin = np.empty_like(guard, dtype=float)
        by_origin[order] = 1.-guard
        fields = [tr[key] for key in ('start', 'trial_pt', 'capacity', 'moved')]
        result = profile_weights(len(keep), p['row'], p['kt'], p['q'], p['amount'],
                                 *fields, by_origin)
    result = {key: v[order] for key, v in result.items()}
    if not np.allclose(1.-guard, result['linear'], rtol=0, atol=2e-12):
        raise ValueError('guarded DR1 failed closure')
    if check_symmetric:
        path = runs/'observables'/f'{proc}_symminspect.lhe'
        inspect_match(source, path)
        other, _ = marks(path, data)
        if not np.allclose(1-other, result['symmetric'], rtol=0, atol=2e-12):
            raise ValueError('symmetric DR1 failed closure')
    return result


def average(prefix, count, first, scale, data, info, variables):
    """Verify the identity, ordering and settings of every repeated shower."""
    total = {key: np.zeros((len(data['w']), len(edges))) for key, edges in variables.items()}
    for i in range(1, count+1):
        name = Path(str(prefix) + '_' + str(i))
        header = name.with_suffix('.summary.txt').read_text()
        expected = [] if scale == 1 else [f'{which}Shower:renormMultFac = {scale}'
                                          for which in ('Time', 'Space')]
        values = header.split('extra_settings:\n')[1].split('locked_settings')[0]
        actual = [s.strip() for s in values.splitlines() if s.strip()]
        if (actual != expected or 'deltar_damping=True' not in header
                or 'deltar_mode=1' not in header or 'pythia_version = 8.318' not in header
                or 'locked_settings (74, verified after init)' not in header):
            raise ValueError(f'{name}: wrong shower settings')
        trial = read(name, info, first+i, list(variables))
        if trial['status'].any() or any(not np.array_equal(data[k], trial[k])
                                       for k in ('ievt', 'isorh', 'w_lhe')):
            raise ValueError('failed shower or changed events')
        trial['w'] = trial['w_lhe']
        for var, edges in variables.items():
            total[var] += matrix(trial, var, edges)
    return {key: values/count for key, values in total.items()}


def summarize(proc, data, info, choices):
    neg = (data['w_lhe'] < 0).astype(float)
    for key, moved in choices.items():
        keep = 1.-moved
        f = np.dot(neg, keep)/keep.sum()
        drop, error = transfer_drop(neg, keep)
        delta, cov = moments((-moved*data['w_lhe'])[:, None], info['dJ']/info['J'])
        yield dict(process=proc, profile=key, n=len(neg), reference=neg.mean(),
                   predicted=f, drop=drop, drop_error=error, saving=downstream(neg.mean(), f),
                   net_shift_pb=delta[0], net_error_pb=np.sqrt(cov[0, 0]),
                   moved_negative=np.dot(neg, moved), moved_positive=np.dot(1.-neg, moved),
                   touched=np.count_nonzero(moved > 1e-12))


def study(proc, args, sign_rows, bin_rows):
    tag = f'{proc}_{TAG}'
    observ = observables(proc)
    data, info = sample(args.work, proc, TAG, list(observ), directory=args.work/tag/'Events'/TAG)
    if info['failed'] or info['flagged']:
        raise ValueError('reference failures')
    choices = weights(proc, args.work, args.traces, args.runs, data, args.check_symmetric)
    sign_rows.extend(summarize(proc, data, info, choices))
    start = 52000 + 100*PROCESSES.index(proc)
    rel = info['dJ']/info['J']
    def avg(path, scale):
        return average(path, args.count, start, scale, data, info, observ)
    baseline = avg(args.nominal/tag, 1)
    scales = {choice: avg(args.scales/f'{tag}_{choice}', scale)
              for choice, scale in (('half', .25), ('twice', 4.0))}
    if args.small_scales:
        for choice, scale in (('lower', .81), ('higher', 1.21)):
            scales[choice] = avg(args.small_scales/f'{tag}_{choice}', scale)
    for var, edges in observ.items():
        base = baseline[var]
        central, cov = moments(base, rel)
        shifts = {k: -v[:, None]*base for k, v in choices.items()}
        shifts.update({k: v[var]-base for k, v in scales.items()})
        shifts['guard_only'] = shifts['linear'] - shifts['legacy']
        shifts['profile_only'] = shifts['symmetric'] - shifts['linear']
        for name, change in shifts.items():
            delta, dcov = moments(change, rel)
            percent, se = ratios(base, change)
            for j, low in enumerate(edges):
                bin_rows.append(dict(process=proc, profile=name, observable=var, low=low,
                                     replicas=args.count, pb=central[j], error_pb=np.sqrt(cov[j,j]),
                                     change_pb=delta[j], change_error=np.sqrt(max(0., dcov[j,j])),
                                     percent=percent[j], error_percent=se[j]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'traces', 'runs', 'nominal', 'scales', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--small-scales', type=Path, help='additional scale factors 0.9 and 1.1')
    p.add_argument('--check-symmetric', action='store_true')
    p.add_argument('--process', nargs='+', choices=PROCESSES, default=PROCESSES)
    args = p.parse_args()
    if args.count <= 0:
        p.error('positive replica count required')
    args.out.mkdir(exist_ok=True, parents=True)
    signs, bins = [], []
    for proc in args.process:
        study(proc, args, signs, bins)
        print(proc, 'verified', flush=True)
    write(args.out/'profiles.csv', signs)
    write(args.out/'profile_bins.csv', bins)


if __name__ == '__main__':
    main()
