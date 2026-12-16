#!/usr/bin/env python3
"""Composition after output-jet selections, with each LHE event one statistical unit.

In mode 1, the same hard events and showers predict the symmetric transfer.
The prediction is for a fresh equal-magnitude sample of the same size. Its
equivalent selected counts include the change of absolute normalization.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import numpy as np

from analyse import write
from analyse_profiles import inspect_match
from analyse_signs import read_run, pure_jet_loss, composition
from replicas import JET_SEEDS, read, shower

PROCESSES = ('dy', 'higgs', 'top', 'jet')
SEEDS = {'symminspect': 52000, 'symmetric': 60000, 'distributedrun': 61000, 'kfold': 62000}
REGIONS = ('all', 'no_jet', '10_30', '30_50', '50_inf', '30_inf')


def memberships(pt):
    finite = np.isfinite(pt)
    if np.any((finite & (pt < 10)) | np.isinf(pt)):
        raise ValueError('invalid selected jet')
    return np.array([np.ones_like(finite), ~finite, pt < 30., (pt >= 30.) & (pt < 50.),
                     pt >= 50., pt >= 30.], dtype=float)


def parts(proc, d):
    """Give both signs and the negative subset for each disjoint class.

    The jet-cut H subset is defined without consulting the sign. The
    pivotal S test diagnoses a sign change within ordinary negative S.
    """
    negative = d['raw'] < 0
    h, v = d['kind'] == 2, d['stream'] == 1
    if np.any(h & v):
        raise ValueError('a hard event cannot belong to the virtual stream')
    s = ~(h | v)
    cut = pure_jet_loss(d) if proc == 'jet' else np.zeros_like(h)
    pivotal = ((d['abs_jet_loss'] > 0.) & (d['raw']-d['jet_loss'] >= 0.)) if proc == 'jet' else np.zeros_like(s)
    return dict(totalH=h, totalOrdinaryS=s, totalV=v, totalCutH=h & cut,
                neg=negative, negH=negative & h, negOrdinaryS=negative & s, negV=negative & v,
                cutH=negative & h & cut, pivotalS=negative & s & pivotal)


def fractions(classes, a, weight):
    """Selected sign fraction and effective yield with their paired influences."""
    if (not np.isfinite([weight, a]).all() or np.any((a < 0) | (a > 1))
            or np.any((weight < 0) | (weight > 1)) or weight.sum() == 0):
        raise ValueError('invalid retention or selection probability')
    w = weight/weight.mean()*a
    if w.sum() == 0:
        raise ValueError('empty selection')
    counts = {key: w[mask].sum() for key, mask in classes.items()}
    if not np.isclose(w.sum(), counts['totalH']+counts['totalOrdinaryS']+counts['totalV']):
        raise ValueError('selected events are not partitioned')
    if not np.isclose(counts['neg'], counts['negH']+counts['negOrdinaryS']+counts['negV']):
        raise ValueError('negative sign count is not partitioned')
    f = counts['neg']/w.sum()
    influence = (classes['neg']-f)*w/w.mean()
    # Effective yield = acceptance times the squared conditional mean sign.
    # The denominator of acceptance changes when the transfer is applied.
    sign = 1.-2.*f
    daccept = (a-w.mean())*weight/weight.mean()
    dyield = sign**2*daccept - 4.*w.mean()*sign*influence
    return (dict(selected=w.sum(), **counts, fraction=f, error=influence.std(ddof=1)/np.sqrt(len(w)),
                 acceptance=w.mean(), effective_per_generated=w.mean()*sign**2),
            influence, dyield)


def summarize(proc, tag, d, mean, repeat):
    classes = parts(proc, d)
    n = len(d['raw'])
    if (not np.array_equal(mean[0], np.ones(n))
            or not np.allclose(mean[1:5].sum(0), 1.) or not np.allclose(mean[3:5].sum(0), mean[5])):
        raise ValueError('invalid jet partition')
    for region, a in zip(REGIONS, mean, strict=True):
        if not a.any():
            continue
        given = dict(process=proc, run=tag, n=n, showers=repeat, region=region)
        raw, grad, d0 = fractions(classes, a, np.ones(n))
        yield dict(**given, prediction=0, **raw, drop='', drop_error='', saved='', saved_error='')
        if tag == 'symminspect':
            pred, alt, d1 = fractions(classes, a, d['keep'])
            saved = saved_error = ''
            # The ratio becomes unstable when a selected mean sign is compatible
            # with zero. Still report counts and sign fractions in such bins.
            if all(abs(x['fraction']-.5) > 3.*x['error'] for x in (raw, pred)):
                den = pred['effective_per_generated']
                ratio = raw['effective_per_generated']/den
                saved = 1.-ratio
                saved_error = ((ratio*d1-d0)/den).std(ddof=1)/np.sqrt(n)
            yield dict(**given, prediction=1, **pred, drop=raw['fraction']-pred['fraction'],
                       drop_error=(grad-alt).std(ddof=1)/np.sqrt(n),
                       saved=saved, saved_error=saved_error)


def analyse(proc, args):
    tag = args.run
    label = f'{proc}_{tag}'
    folder = args.work/'observables'
    source = folder/f'{label}.lhe'
    mode = 1 if tag == 'symminspect' else 2
    damped = tag != 'kfold'
    d, ref, _, header = read_run(args.traces/label/'trace.npz', folder, proc, tag,
                                  mode, profile=1 if damped else None, damped=damped)
    composition(proc, tag, d)
    prefix = args.replicas/label
    first = SEEDS[tag]+100*PROCESSES.index(proc)
    if proc == 'jet' and tag in JET_SEEDS:
        first = JET_SEEDS[tag]
    if args.reuse:
        # The two diagnostic LHE files differ only in the unused DR1 mark.
        prefix = args.reuse/'replicas'/f'{proc}_ksafeaudit'
        old = args.reuse/'observables'/f'{proc}_ksafeaudit'
        inspect_match(source, old.with_suffix('.lhe'))
        header = old.with_suffix('.summary.txt').read_text()
    info = {'hash': re.search(r'lhe_fnv1a64 = (\w+)', header)[1]}
    jobs = [(Path(f'{prefix}_{i}'), first+i) for i in range(1, args.count+1)]
    if args.generate:
        args.replicas.mkdir(parents=True, exist_ok=True)
        if any(p.with_suffix('.csv.gz').exists() or p.with_suffix('.summary.txt').exists() for p, _ in jobs):
            raise ValueError('use a new replica directory')
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            tasks = [pool.submit(shower, args.generate.resolve(), source, p, seed) for p, seed in jobs]
            for task in tasks:
                task.result()
    selected = np.zeros((len(REGIONS), len(d['raw'])))
    for path, seed in jobs:
        records = read(path, info, seed, ['j1_pt'])
        settings = path.with_suffix('.summary.txt').read_text()
        if ('jets = anti-kT R=0.4 pTmin=10 |y|<5\n' not in settings
                or 'pythia_version = 8.318' not in settings
                or 'locked_settings (74, verified after init)' not in settings
                or settings.split('extra_settings:\n')[1].split('locked_settings')[0].strip()
                or records['status'].any() or not np.array_equal(records['ievt'], np.arange(len(ref[0])))
                or not np.array_equal(records['w_lhe'], ref[0]) or not np.array_equal(records['isorh'], ref[1])):
            raise ValueError(f'{path}: failed shower or changed events or settings')
        selected += memberships(records['j1_pt'])
    yield from summarize(proc, tag, d, selected/len(jobs), len(jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'traces', 'replicas', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--run', choices=SEEDS, required=True)
    p.add_argument('--process', nargs='+', choices=PROCESSES, default=PROCESSES)
    p.add_argument('--count', type=int, default=12)
    p.add_argument('--jobs', type=int, default=3)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--generate', type=Path, metavar='DRIVER')
    source.add_argument('--reuse', type=Path, metavar='HISTORY_WORK',
                        help='reuse matching ksafeaudit repeats after hard-event identity check')
    args = p.parse_args()
    if args.reuse and (args.run != 'symminspect' or 'jet' in args.process):
        p.error('reuse requires symminspect for dy, higgs or top')
    if args.count < 1 or args.count >= 100 or args.jobs < 1:
        p.error('use a positive worker count and 1 to 99 repeats')
    if args.run == 'kfold' and 'jet' in args.process:
        p.error('no kfold jet run')
    rows = []
    for proc in args.process:
        rows.extend(analyse(proc, args))
        print(proc, args.run, 'verified')
    write(args.out, rows)


if __name__ == '__main__':
    main()
