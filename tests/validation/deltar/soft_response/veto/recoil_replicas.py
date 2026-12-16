#!/usr/bin/env python3
"""Recheck the outlying recoil bin on the same hard events with new shower seeds.

Fix c=0.05 with no transfer. Hold the integrated retry rate fixed. Test
ordinary spectra and the change due solely to the retry separately.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1])]
from analyse import matrix, moments, write
from analyse_guarded import get_run
from analyse_sources import compare, observables
from analyse_veto import equal_untouched, first_probability, shower
from balance import SEEDS
from paired_analysis import VIEWS, weights
from pilot import pilot
from restart import change, checks, profile_factors
from run_study import coefficients

C = .05
FIELD = 'tt_pt'
EDGES = observables('top')[FIELD]
FRESH = (0, 1, 2, 3)


def recipe(i, folder, checked, rate):
    """Two independent showers for each prediction and a paired direct control."""
    if i == -1:
        pa, pb, r, d = ('passive_a', 'passive_b', 'ref_angle05', 'shape_angle05')
        sa, sb, sr = 27888, 883432, SEEDS['angle05']
        folder = checked
    else:
        pa, pb, r, d = f'p{i}a', f'p{i}b', f'r{i}', f'd{i}'
        sa, sb, sr = (390001+3*i+k for k in range(3))
    return ((folder/pa, 'anglepaired', 0., 1., sa), (folder/pb, 'anglepaired', 0., 1., sb),
            (folder/r, 'angle05', 0., 1., sr), (folder/d, 'angle05', C, rate, sr))


def generate(binary, work, replicas, rate, indices=FRESH):
    replicas.mkdir(parents=True, exist_ok=True)
    for i in indices:
        for prefix, case, c, scale, seed in recipe(i, replicas, None, rate):
            lhe = work/'observables'/('top_'+case+'.lhe')
            config = dict(os.environ, MG7_ANGULAR_POLICY='restart', MG7_ANGULAR_C=str(c),
                          MG7_ANGULAR_RATE=str(scale), MG7_ANGULAR_SHAPE='soft_running',
                          MG7_ANGULAR_SPLIT='0')
            with prefix.with_suffix('.log').open('x') as log:
                subprocess.run([binary, '--lhe', lhe, '--out', prefix, '--event-seeds',
                                '--seed', str(seed)], env=config, stdout=log,
                               stderr=subprocess.STDOUT, check=True)


def stream(job, inputs):
    prefix, name, c, rate, seed = job
    original, info = inputs[name][:2]
    data = shower(prefix, original, info, seed, [FIELD])
    log, audit = checks(prefix, data, c, 2, False, rate, shaped=True)
    return data, log, audit


def draw_pair(i, jobs, inputs, scores, rate):
    # Align both proposal streams on each accepted hard record.
    paths, p = [], []
    for job in jobs[:2]:
        data, log, _ = stream(job, inputs)
        soft, running = profile_factors(log)
        paths.append(matrix(data, FIELD, EDGES))
        p.append(first_probability(log, C)*soft*running)
    avg, delta = change(*paths, *p)
    target = scores[:, VIEWS.index((C, False)), None]
    prediction = (target*avg, target*rate*delta)
    before, passive, _ = stream(jobs[2], inputs)
    after, trial, counts = stream(jobs[3], inputs)
    for key in ('u1', 'first_pt', 'x', 'scale', 'rho', 'xi', 'pt_evol', 'aqcd'):
        np.testing.assert_array_equal(passive[key], trial[key])
    equal_untouched(before, after, trial['discard'] == 0)
    raw = matrix(before, FIELD, EDGES)
    actual = (raw, matrix(after, FIELD, EDGES)-raw)
    for _, shift in (prediction, actual):
        np.testing.assert_allclose(shift.sum(axis=1), 0., atol=1.e-12)
    return (prediction, actual), dict(replica=i, **counts)


def summarize(label, estimates, errors):
    """For an averaged result, compute one vector per original hard event."""
    (x, dx), (y, dy) = estimates
    for source, left, right in [('hard', x, y), ('retry', dx, dy), ('full', x+dx, y+dy)]:
        a, b = moments(left, errors[0]), moments(right, errors[1])
        result = compare(a, b)
        pull = b[0]-a[0]
        err = np.sqrt(np.maximum(0., np.diag(a[1]+b[1])))
        pull = np.divide(pull, err, out=np.zeros_like(pull), where=err > 0)
        for j, edge in enumerate(EDGES):
            yield dict(series=label, component=source, edge=edge, prediction_pb=a[0][j],
                       direct_pb=b[0][j], residual_pb=b[0][j]-a[0][j],
                       residual_error=err[j], pull=pull[j], **result)


def analyse(work, checked, replicas, rate, out):
    inputs = {k: get_run(work, 'top', pilot(k), [FIELD]) for k in ('anglepaired', 'angle05')}
    ref, info, _, _, path = inputs['anglepaired']
    score = weights(work/'top_anglepaired', path, ref)
    rel = [d[1]['dJ']/d[1]['J'] for d in inputs.values()]
    if info['n'] != 400000 or inputs['angle05'][1]['n'] != 200000:
        raise ValueError('incorrect pilot samples')
    rows, counts = [], []
    original, average = None, None
    for i in (-1, *FRESH):
        x, audit = draw_pair(i, recipe(i, replicas, checked, rate), inputs, score, rate)
        rows += list(summarize('original' if i < 0 else 'seed'+str(i), x, rel))
        counts.append(audit)
        if i == -1:
            original = x
            average = [[np.zeros_like(v) for v in pair] for pair in x]
        else:
            for dst, src in zip(average, x):
                for a, b in zip(dst, src):
                    a += b/len(FRESH)
        print('recoil check', i, audit['discarded'], flush=True)
    # The paired difference is free of the hard-event fluctuation common
    # to the two estimates. Never count five replicas as five hard samples.
    contrast = [[a-b for a, b in zip(old, new)] for old, new in zip(original, average)]
    rows += list(summarize('fresh', average, rel))
    rows += list(summarize('original_minus_fresh', contrast, rel))
    out.mkdir(parents=True, exist_ok=True)
    write(out/'retry_replica_bins.csv', rows)
    write(out/'retry_replica_counters.csv', counts)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for arg in ('work', 'checked', 'replicas', 'out'):
        p.add_argument(arg, type=Path)
    p.add_argument('--generate', type=Path, help='hook executable to make new showers first')
    args = p.parse_args()
    r = coefficients(args.out/'balance_rates.csv', shaped=True)[C, 0]
    if args.generate:
        generate(args.generate.resolve(), args.work, args.replicas, r)
    analyse(args.work, args.checked, args.replicas, r, args.out)
