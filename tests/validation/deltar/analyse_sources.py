#!/usr/bin/env python3
"""Check pre-shower signs, interference with MG7 options and post-shower bins.

Use the same observables, bin integrals and covariance model as analyse.py.
The comparisons deliberately retain negative, empty and overflow bins.
"""
import argparse
from pathlib import Path
import re

import numpy as np

from analyse import PT, OTHER, load_table, matrix, moments, sample, write
from replay import coefficients
from sources import cases


def downstream(old, new):
    """Saving at fixed inclusive N_eff with independent equal-|weight| events."""
    if new == .5:
        raise ValueError('zero effective sample size')
    return 1 - ((1 - 2*old)/(1 - 2*new))**2


def marks(path, data, allow_cap=False):
    with path.open() as stream:
        rows = [coefficients([line]) for line in stream if line.lstrip().startswith('#aMCatNLO')]
    keep, cap, tagged = np.asarray(rows).T
    if len(keep) != len(data['w']) or not tagged.any() or (not allow_cap and cap.any()):
        raise ValueError(f'inconsistent diagnostic file {path}')
    return keep, tagged == 0


def counter(log, key):
    return sum(float(v) for v in re.findall(key + r'\s*:\s*([0-9.eE+\-]+)', log))


def check_run(directory, case, n):
    log = (directory / 'alllogs_2.html').read_text()
    for key, val in case.fks().items():
        values = re.findall(r'>\s+' + key + r'\s*=\s*(\S+)', log)
        if not values and key in ('MCHistoryScaleFolds', 'MCSFoldCopies') and val == '1':
            continue
        if not values and key in ('MCVirtualInS', 'MCSumVirtualHelicities',
                                  'MCGroupHistoryRows', 'MCSumHistoryFlows') and val == '.false.':
            continue  # Older controls predate this option.
        if val in ('.true.', '.false.'):
            ok = all(v.lower().strip('.')[0] == val[1] for v in values)
        else:
            reference = float(val.lower().replace('d', 'e'))
            ok = all(np.isclose(float(v.lower().replace('d', 'e')), reference) for v in values)
        if not values or not ok:
            raise ValueError(f'{directory}: inconsistent {key}')
    virtual = int(counter(log, 'events generated, virt'))
    if virtual + counter(log, 'events generated, novi') != n or (case.in_s and virtual):
        raise ValueError(f'{directory}: inconsistent virtual event split')
    return virtual, counter(log, 'Time spent in Virtual_matrix_elements')


def compare(a, b):
    diff = a[0] - b[0]
    cov = a[1] + b[1]
    err = np.sqrt(np.maximum(0., np.diag(cov)))
    if np.any((err == 0) & (diff != 0)):
        raise ValueError('difference in a zero-variance bin')
    pull = np.divide(diff, err, out=np.zeros_like(diff), where=err > 0)
    return dict(chi2=diff @ np.linalg.pinv(cov, hermitian=True) @ diff,
                rank=np.linalg.matrix_rank(cov), max_pull=max(abs(pull)))


def observables(proc):
    name, edges = PT[proc]
    return {name: edges, **OTHER.get(proc, {}),
            'j1_pt': [-1, 10, 15, 20, 30, 40, 60, 100],
            'j2_pt': [-1, 10, 15, 20, 30, 40, 60]}


def read_scale(prefix, original, info, variables):
    summary = prefix.with_suffix('.summary.txt').read_text()
    for field in ['lhe_fnv1a64 = ' + info['hash'], 'exit_status = 0', 'event_seeds = on',
                  'seed = 30001']:
        if field not in summary:
            raise ValueError(f'{prefix}: missing {field}')
    data = load_table(prefix.with_suffix('.csv'), ['ievt', 'w_lhe', 'status'] + variables)
    for key in ('ievt', 'w_lhe'):
        if not np.array_equal(original[key], data[key]):
            raise ValueError(f'{prefix}: unmatched events')
    if data['status'].any():
        raise ValueError(f'{prefix}: check shower status')
    data['w'] = data['w_lhe']
    return data


def study(proc, baseline, work, counts, bins, checks, partial=False):
    variables = observables(proc)
    samples, result, weights, relatives = {}, {}, {}, {}
    for name in ['reference', 'full', 'closure']:
        samples[name], result[name] = sample(baseline, proc, name, list(variables))
    for name in ('half', 'twice'):
        prefix = work / 'scales' / f'{proc}_closure_{name}'
        samples['mu_' + name] = read_scale(prefix, samples['closure'], result['closure'],
                                          list(variables))
    for case in cases(proc):
        name = case.name
        prefix = work / 'observables' / (proc + '_' + name)
        if partial and not prefix.with_suffix('.summary.txt').exists():
            continue
        data, row = sample(work, proc, name, list(variables))
        directory = work / proc / 'Events' / name
        virt, cpu = check_run(directory, case, row['n'])
        header = prefix.with_suffix('.summary.txt').read_text()
        if (f'deltar_mode={case.mode}' not in header or
                ('deltar_damping=True' in header) != case.damping or
                f'seed = {case.seed + 22000}\n' not in header):
            raise ValueError(f'{prefix}: wrong settings or seed')
        predicted = off = offneg = ''
        if case.mode == 1:
            keep, untagged = marks(prefix.with_suffix('.lhe'), data)
            weights[name] = keep
            predicted = keep[data['w_lhe'] < 0].sum()/keep.sum()
            off = int(untagged.sum())
            offneg = np.count_nonzero(untagged & (data['w_lhe'] < 0))
        row.update(seed=case.seed, mode=case.mode, fold=int(case.fold), spread=int(case.spread),
                   kl=int(case.kl), damping=int(case.damping), **case.fks(), virt=virt,
                   virt_cpu_s=round(cpu, 4), untagged=off, negative_untagged=offneg,
                   predicted=predicted, saved=downstream(result['reference']['fraction'],
                                                        row['fraction']))
        counts.append(row)
        samples[name], result[name] = data, row
    for name, row in result.items():
        relatives[name] = row['dJ']/row['J']
    for var, edges in variables.items():
        stats = {}
        nominal = matrix(samples['closure'], var, edges)
        for name, data in samples.items():
            values = matrix(data, var, edges)
            if name.startswith('mu_'):
                stats[name] = moments(values - nominal, relatives['closure'])
                continue
            stats[name] = moments(values, relatives[name])
            if name in weights:
                k = weights[name][:, None]
                base = name.removesuffix('inspect')
                stats['pred_' + base] = moments(k*values, relatives[name])
                stats['shift_' + base] = moments((k-1)*values, relatives[name])
        for name, (values, cov) in stats.items():
            for i, low in enumerate(edges):
                bins.append(dict(process=proc, observable=var, run=name, low=low,
                                 pb=values[i], error_pb=np.sqrt(max(0., cov[i, i]))))
        # Every independent comparison has disjoint events on its two sides.
        # The diagnostic predictions and their baseline are *paired* instead.
        pairs = [(k, 'reference') for k in result if k not in ('reference', 'closure')]
        pairs.extend((k, 'pred_' + k) for k in result if 'pred_' + k in stats)
        pairs.extend((k, 'full') for k in ('v100', 'exact', 'grid') if k in stats)
        for repeat in ('check', 'mass'):
            if repeat in stats and repeat + '0' in stats:
                pairs.extend([(repeat, repeat + '0'), (repeat, 'full')])
        if 'kfoldsafe' in stats:
            target = 'kfold0' if 'kfold0' in stats else 'kfoldinspect'
            if target in stats:
                pairs.append(('kfoldsafe', target))
        pairs.extend((k + 'inspect', k + '0') for k in ('spr', 'fold', 'kfold')
                     if k + '0' in stats and k + 'inspect' in stats)
        for a, b in pairs:
            checks.append(dict(process=proc, observable=var, run=a, target=b,
                               **compare(stats[a], stats[b])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--partial', action='store_true', help='allow unfinished new samples')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    counts, bins, checks = [], [], []
    for proc in ('dy', 'higgs', 'top'):
        study(proc, args.baseline, args.work, counts, bins, checks, args.partial)
    write(args.out / 'strategies.csv', counts)
    write(args.out / 'strategy_bins.csv', bins)
    write(args.out / 'strategy_checks.csv', checks)


if __name__ == '__main__':
    main()
