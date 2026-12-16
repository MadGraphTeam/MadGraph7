#!/usr/bin/env python3
"""Absolute signed spectra, including an optional independent real coefficient.

WORK/runs/<tag> is the generated run. WORK/observables/<tag>.csv and its
sidecars are from continuation/run.py on the entire LHE file. Use one
reference and any number of independent test runs of the same process.
For the fixed-coupling study use --level and a different pair for each
level. No bin is normalized to the total rate. The MINT correction is
an estimate at fixed observed channel populations and is never applied.
"""
import argparse
import csv
import gzip
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyse import matrix, moments, sample, write, PT
from analyse_sources import observables, compare
from analyse_histories import audit, conditional_shift

CUTS = (10, 20, 30, 50, 75, 100, 150, 200)
BORN_POWER = dict(dy=0, higgs=2, top=2, jet=1)


def two_parton_j2(partons):
    """Second accepted anti-kT jet at LHE level for an unmerged V+jet run.

    There are at most two partons. They merge iff Delta R < R. Single-jet
    events, including those with only one jet in the acceptance, get -1.
    """
    if len(partons) not in (1, 2):
        raise ValueError('expected one or two final-state QCD partons')
    if len(partons) == 1:
        return -1.
    ys, phis = [], []
    subleading = math.inf
    for px, py, pz, energy in partons:
        pt = math.hypot(px, py)
        if pt < 10 or energy <= abs(pz):
            return -1.
        y = math.atanh(pz/energy)
        if abs(y) >= 5:
            return -1.
        ys.append(y)
        phis.append(math.atan2(py, px))
        subleading = min(pt, subleading)
    dphi = math.remainder(phis[1] - phis[0], math.tau)
    if math.hypot(ys[1] - ys[0], dphi) < .4:
        return -1.
    return subleading


def lhe_columns(path, proc):
    """Final heavy pair or boson four-vector in the event record."""
    pid = {'dy': 11, 'jet': 11, 'top': 6, 'higgs': 25}[proc]
    with path.open('rb') as f:
        for line in f:
            if line.strip() != b'<event>':
                continue
            head = next(f).split()
            px = py = pz = energy = 0.
            ids = []
            jets = []
            for _ in range(int(head[0])):
                fields = next(f).split()
                if int(fields[1]) != 1:
                    continue
                apid = abs(int(fields[0]))
                if proc == 'jet' and apid in (1, 2, 3, 4, 5, 21):
                    jets.append(tuple(map(float, fields[6:10])))
                if apid == pid:
                    ids.append(int(fields[0]))
                    px += float(fields[6])
                    py += float(fields[7])
                    pz += float(fields[8])
                    energy += float(fields[9])
            if sorted(ids) != ([pid] if pid == 25 else [-pid, pid]):
                raise ValueError(f'{path} has wrong outgoing particles {ids}')
            pt = math.hypot(px, py)
            mass = math.sqrt(max(0., (energy+pz)*(energy-pz)-pt**2))
            rapidity = .5*math.log((energy+pz)/(energy-pz))
            j2 = two_parton_j2(jets) if proc == 'jet' else -1.
            yield float(head[2]), float(head[5]), pt, mass, rapidity, j2


def histogram_settings(proc):
    axes = dict(observables(proc))
    if proc == 'jet':
        axes.update(ll_m=[60, 76, 84, 88, 90, 92, 94, 98, 106, 120],
                    ll_y=[-5, -3, -2, -1, 0, 1, 2, 3])
    axes['nj'] = [0, 1, 2, 3, 4]
    return axes


def class_labels(prefix, mode, data):
    with prefix.with_suffix('.ceiling.csv').open() as f:
        classes = []
        for i, row in enumerate(csv.DictReader(f)):
            if (int(row['ievt']) != i or int(row['status']) != 0 or
                    int(row['n_viol']) > 0 and mode == 3):
                raise ValueError(f'{prefix} event {i}: continuation check failed')
            classes.append(row['cls'])
    labels = np.array(classes)
    allowed = ['S0', 'W', 'F'] if mode == 3 else ['S', 'H']
    if (not np.isin(labels, allowed).all() or
            not np.array_equal(labels == allowed[0], data['isorh'] == 1)):
        raise ValueError(f'{prefix}: inconsistent record classes')
    return labels, allowed


def validate_scales(prefix, headers, alpha, level):
    if level is not None:
        expected = 0.118 * 2.**(-level)
        if not np.allclose(alpha, expected, rtol=1.e-7, atol=0.):
            raise ValueError(f'{prefix}: LHE alpha_s differs from {expected}')
    else:
        expected = .118
    for shower in ('TimeShower', 'SpaceShower'):
        for name, val in [('alphaSvalue', expected), ('alphaSorder', int(level is None))]:
            match = re.search(r'^\s*' + shower + ':' + name + r'\s*=\s*(\S+)\s+ok\s+\(([^)]+)\)',
                              headers, re.M)
            if not match or not all(math.isclose(float(x), val, rel_tol=1.e-6)
                                    for x in match.groups()):
                raise ValueError(f'{prefix}: failed {shower} {name} test')


def run(work, tag, level):
    proc, label = tag.split('_', 1)
    if proc not in BORN_POWER:
        raise ValueError('prefix each input with the name of the process')
    export = work/'runs'/tag
    events, = list((export/'Events').glob('*/events.lhe.gz'))
    prefix = work/'observables'/tag
    axes = histogram_settings(proc)
    d, meta = sample(work, proc, label, list(axes), directory=events.parent)
    header = prefix.with_suffix('.summary.txt').read_text()
    mode = int(re.search(r'\bdeltar_mode=(\d+)', header)[1])
    if mode not in (0, 3) or meta['failed'] or meta['flagged']:
        raise ValueError(f'{tag}: incomplete or unsupported run')
    classes, allowed = class_labels(prefix, mode, d)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        plain = Path(tmp)/'input.lhe'
        with gzip.open(events, 'rb') as src, plain.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        weights, alpha, pt, mass, rapidity, j2 = np.array(list(lhe_columns(plain, proc))).T
        # The benchmark integrates the exact loop into S in both modes.
        grp, bound = audit(export, plain, meta, virtual=0)
    if not np.array_equal(weights, d['w_lhe']):
        raise ValueError(f'{tag}: LHE weight or event order mismatch')
    validate_scales(prefix, header, alpha, level)
    rel = meta['dJ']/meta['J']
    key = PT[proc][0]
    base = key[:-2]
    hard = {key: pt, base+'m': mass, base+'y': rapidity, 'w': d['w']}
    if proc == 'jet':
        if 'jets = anti-kT R=0.4 pTmin=10 |y|<5' not in header.splitlines():
            raise ValueError('inconsistent LHE and shower jet definition')
        hard['j2_pt'] = j2
    meta.update(mode=mode, tag=tag, seed=int(re.search(r'^seed = (\d+)', header, re.M)[1]),
                level=level if level is not None else -1, max_over=float(bound.max()))
    # Save both raw and signed event numbers for every output class.
    split = []
    for c in allowed:
        sel = classes == c
        scores = weights * sel
        avg, cov = moments(scores[:, None], rel)
        split.append(dict(tag=tag, cls=c, n=int(sel.sum()), neg=int((sel & (weights < 0)).sum()),
                          pb=avg[0], se_pb=math.sqrt(cov[0, 0])))
    bins, covs = [], {}
    for stage, obs in (('LHE', hard), ('PS', d)):
        for variable, edges in axes.items():
            if variable not in obs:
                continue
            y = matrix(obs, variable, edges)
            avg, cov = moments(y, rel)
            if not np.isclose(avg.sum(), meta['shower_pb']):
                raise ValueError('signed bins do not reproduce inclusive normalization')
            shift, shift_err = conditional_shift(y, grp, bound, rel)
            covs[stage, variable] = (avg, cov)
            for b, low in enumerate(edges):
                bins.append(dict(tag=tag, stage=stage, var=variable, bin=b, low=low,
                                 high=edges[b+1] if b+1 < len(edges) else 'inf',
                                 pb=avg[b], se_pb=math.sqrt(cov[b, b]),
                                 mint_pb=shift[b], mint_se_pb=shift_err[b]))
    thresholds = []
    tails = [('LHE', key, pt), ('PS', key, d[key]), ('PS', 'j1_pt', d['j1_pt'])]
    if proc == 'jet':
        tails += [('LHE', 'j2_pt', j2), ('PS', 'j2_pt', d['j2_pt'])]
    for stage, name, a in tails:
        y = weights[:, None]*(a[:, None] > np.array(CUTS))
        avg, cov = moments(y, rel)
        shift, shift_err = conditional_shift(y, grp, bound, rel)
        power = BORN_POWER[proc]+1
        unit = 2.**(-level*power) if level is not None else None
        for j, cut in enumerate(CUTS):
            err = math.sqrt(cov[j, j])
            thresholds.append(dict(tag=tag, level=meta['level'], stage=stage, var=name, pt=cut,
                                   pb=avg[j], se_pb=err, mint_pb=shift[j], mint_se_pb=shift_err[j],
                                   resolved=int(np.sum(a > cut)),
                                   coefficient_pb=avg[j]/unit if unit else '',
                                   coefficient_se_pb=err/unit if unit else ''))
    return meta, split, bins, covs, thresholds


def compare_runs(ref, other):
    a, b = ref[0], other[0]
    if (a['process'] != b['process'] or a['level'] != b['level'] or a['hash'] == b['hash']
            or a['seed'] == b['seed']):
        raise ValueError('need independent runs of the same benchmark at the same coupling')
    shifts, checks = [], []
    for (stage, variable), means in other[3].items():
        control = ref[3][stage, variable]
        info = compare(means, control)
        checks.append(dict(reference=a['tag'], tag=b['tag'], stage=stage, var=variable, **info))
    for x, y in zip(ref[2], other[2], strict=True):
        row = {k: x[k] for k in ('stage', 'var', 'bin', 'low', 'high')}
        if any(x[k] != y[k] for k in row):
            raise ValueError('incompatible bins')
        delta, err = y['pb']-x['pb'], math.hypot(x['se_pb'], y['se_pb'])
        shifts.append(dict(reference=a['tag'], tag=b['tag'], **row, ref_pb=x['pb'], test_pb=y['pb'],
                           change_pb=delta, se_pb=err, pull=delta/err if err else 0.,
                           pct=100*delta/x['pb'] if x['pb'] else '',
                           mint_change_pb=y['mint_pb']-x['mint_pb']))
    return shifts, checks


def save(path, tables):
    path.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        if rows:
            write(path/(name+'.csv'), rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--level', type=int, choices=range(9))
    args = ap.parse_args()
    tables = {k: [] for k in ('summary', 'classes', 'bins', 'resolved', 'shifts', 'comparisons')}
    args.out.mkdir(parents=True, exist_ok=True)
    ref = None
    for tag in args.tags:
        r = run(args.work, tag, args.level)
        tables['summary'].append(r[0])
        tables['classes'].extend(r[1])
        tables['bins'].extend(r[2])
        tables['resolved'].extend(r[4])
        if ref is None:
            ref = r
        else:
            diffs, checks = compare_runs(ref, r)
            tables['shifts'].extend(diffs)
            tables['comparisons'].extend(checks)
        np.savez_compressed(args.out/(tag+'_cov.npz'),
                            **{k+'_'+v: stats[1] for (k, v), stats in r[3].items()})
        print(tag, 'signed integral', r[0]['I'], 'showered', r[0]['shower_pb'], flush=True)
    save(args.out, tables)


if __name__ == '__main__':
    main()
