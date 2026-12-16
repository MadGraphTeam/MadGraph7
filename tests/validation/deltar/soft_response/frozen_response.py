#!/usr/bin/env python3
"""Reweight recorded top rows at frozen shower settings, for sensitivity only."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from run_soft_response import VARIANTS, jobs_of, tag
from analyse_profiles import average, inspect_match
from analyse import sample, moments, write
from analyse_histories import records, audit, conditional_shift
from analyse_sources import observables
from replicas import ratios


def match(args, data):
    idx = {h: i for i, h in enumerate(records(args.guard))}
    if len(idx) != len(data['w']):
        raise ValueError('different or duplicate event records')
    weights = np.empty((len(VARIANTS), len(idx)))
    streams = np.empty(len(idx))
    for job in jobs_of(args.recorded):
        sub = args.recorded/'replay/SubProcesses'/job
        j = np.array([idx.pop(h) for h in records(sub/'events.lhe')])
        with np.load(args.work/'data'/(tag(job)+'.trials.npz')) as tab:
            if (tuple(tab['variants']) != VARIANTS
                    or not np.array_equal(tab['ev_kind'], data['isorh'][j])
                    or not np.array_equal(np.sign(tab['ev_raw']), np.sign(data['w'][j]))):
                raise ValueError(f'{job}: event labels or signs differ')
            streams[j] = tab['vn'][tab['ev_trial'].astype(int)-1]
            weights[:, j] = tab['ev_new']/tab['ev_raw']
    if (idx or not np.isfinite(weights).all() or np.any(weights[0] != 1)
            or not np.isin(streams, [1, 2]).all() or np.any(weights[:, streams == 1] != 1)):
        raise ValueError('missing rows, changed virtuals or invalid weight ratios')
    return weights, streams


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recorded', required=True, type=Path)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--guard', required=True, type=Path, help='observer source, uncompressed LHE')
    p.add_argument('--showers', required=True, type=Path, help='work directory with replicas')
    p.add_argument('--sample', default='ksafeaudit')
    p.add_argument('--first', type=int, default=52200, help='first seed minus one')
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.count < 1:
        p.error('need at least one output shower per event')
    name = 'top_' + a.sample
    merged = a.showers/'observables'/(name+'.lhe')
    inspect_match(a.guard, merged)
    bins = observables('top')
    export = a.showers/name
    data, info = sample(a.showers, 'top', a.sample, list(bins), directory=export/'Events'/a.sample)
    if info['failed'] or info['flagged']:
        raise ValueError('failed or flagged event')
    weights, streams = match(a, data)
    group, bound, vn = audit(export, merged, info, np.count_nonzero(streams == 1), with_stream=True)
    if not np.array_equal(vn, streams):
        raise ValueError('virtual stream identities differ')
    hist = average(a.showers/'replicas'/name, a.count, a.first, 1, data, info, bins)
    output = []
    rel = info['dJ']/info['J']
    for var, edges in bins.items():
        before = hist[var]
        mean, cov = moments(before, rel)
        for variant, weight in zip(VARIANTS, weights, strict=True):
            # The unit for the covariance is one hard event with averaged showers.
            change = before*(weight-1)[:, None]
            delta, dcov = moments(change, rel)
            percent, se = ratios(before, change)
            clip, clip_se = conditional_shift(change, group, bound, rel)
            for i, edge in enumerate(edges):
                output.append(dict(process='top', variant=variant, observable=var, low=edge,
                                   pb=mean[i], error_pb=np.sqrt(cov[i, i]), delta_pb=delta[i],
                                   delta_error_pb=np.sqrt(dcov[i, i]), percent=percent[i],
                                   percent_error=se[i], clip_change_pb=clip[i], clip_error_pb=clip_se[i],
                                   largest_abs_change_frac=abs(weight-1).max(),
                                   large_changes=np.sum(abs(weight-1) > 1)))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    write(a.out, output)


if __name__ == '__main__':
    main()
