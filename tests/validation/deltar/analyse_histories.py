#!/usr/bin/env python3
"""Check hidden-history sums and estimate MINT clipping effects on signed bins.

Keep channel-level LHEs and mint_audit.dat. Join on the event contents, never
on shuffled position. No correction below is applied to generated samples.
"""
import argparse
from hashlib import blake2b
from pathlib import Path
import re

import numpy as np

from analyse import sample, matrix, moments, write
from analyse_sources import check_run, compare, observables
from sources import history_cases


def records(path):
    """Fingerprint the event header, particle rows and scales, including signs."""
    with path.open('rb') as f:
        for line in f:
            if line.strip() != b'<event>':
                continue
            h = blake2b(digest_size=24)
            for row in f:
                if row.strip() == b'</event>':
                    yield h.digest()
                    break
                h.update(row)
            else:
                raise ValueError(f'{path}: truncated event')


def audit(export, merged, info, virtual, with_rows=False, with_stream=False):
    """Pool job splits of one process/channel and separate the two MINT streams."""
    directory = export / 'SubProcesses'
    events, grids, groups, extra = {}, {}, {}, {}
    for line in (directory / 'nevents_unweighted').read_text().splitlines():
        path, n, *_ = line.split()
        if int(n) == 0:
            continue
        channel = directory / path
        base = re.sub(r'_\d+$', '', str(channel.parent))
        digest = blake2b((channel.parent / 'mint_grids').read_bytes()).digest()
        if digest != grids.setdefault(base, digest):
            raise ValueError(f'{base}: split grids differ')
        ratios = np.loadtxt(channel.parent / 'mint_audit.dat', ndmin=2)
        if (ratios.shape != (int(n), 2) or not np.isfinite(ratios).all()
                or not np.isin(ratios[:, 0], [1, 2]).all() or (ratios[:, 1] <= 0).any()):
            raise ValueError(f'{channel}: invalid MINT audit')
        rows = (np.loadtxt(channel.parent / 'row_audit.dat', ndmin=2) if with_rows
                else [()] * len(ratios))
        for key, (vn, ratio), row in zip(records(channel), ratios, rows, strict=True):
            # Distinct one-particle Born events can have identical LHE text.
            # A shuffled join is unique for this audit iff all returned
            # quantities coincide, including the effective clipping correction.
            record = groups.setdefault((base, vn), len(groups)), vn, max(1., ratio), *row
            if key in events:
                if events[key] != record:
                    raise ValueError(f'{channel}: ambiguous duplicate event')
                extra[key] = extra.get(key, 0) + 1
            else:
                events[key] = record
    if len(events) + sum(extra.values()) != info['n']:
        raise ValueError('missing channel events')

    def take(key):
        if key not in events:
            raise ValueError('unmatched or excess merged event')
        if extra.get(key, 0):
            extra[key] -= 1
            return events[key]
        return events.pop(key)

    group, vn, ratio, *rows = np.array([take(k) for k in records(merged)]).T
    if (events or np.count_nonzero(vn == 1) != virtual or
            np.count_nonzero((vn == 1) & (ratio > 1)) != info['over_virt'] or
            np.count_nonzero((vn == 2) & (ratio > 1)) != info['over_novi']):
        raise ValueError('channel audit does not reproduce generation counters')
    if with_stream:
        return group, ratio, vn, *rows
    return group, ratio, *rows


def conditional_shift(y, group, ratio, relative_norm=0.):
    """Shift at fixed observed stratum counts. Include the random denominators."""
    shift = np.zeros(y.shape[1])
    variance = np.zeros_like(shift)
    for k in np.unique(group):
        mask = group == k
        values, r = y[mask], ratio[mask]
        if len(r) == 1 or r.max() == 1:
            continue
        w = (r / r.mean())[:, None]
        average = values.mean(axis=0)
        weighted = (w*values).mean(axis=0)
        shift += len(r)*(weighted-average)
        influence = w*(values-weighted) - (values-average)
        variance += len(r)*influence.var(axis=0, ddof=1)
    shift /= len(y)
    return shift, np.sqrt(variance/len(y)**2 + (relative_norm*shift)**2)


def examine(work, proc, case, summary, bins):
    name = case.name
    export = work / (proc + '_' + name)
    directory = export / 'Events' / name
    variables = observables(proc)
    data, info = sample(work, proc, name, list(variables), directory=directory)
    prefix = work / 'observables' / (proc + '_' + name)
    header = prefix.with_suffix('.summary.txt').read_text()
    if (f'deltar_mode={case.mode}' not in header or f'seed = {case.seed + 22000}\n' not in header
            or ('deltar_damping=True' in header) != case.damping or info['failed'] or info['flagged']):
        raise ValueError(f'{prefix}: check sample or shower settings')
    virtual, _ = check_run(directory, case, info['n'])
    log = (directory / 'alllogs_2.html').read_text()
    matches = re.findall(r'MG7_HIST matches opposite\s+(\d+)\s+(\d+)', log)
    if bool(matches) != case.group_rows:
        raise ValueError(f'{prefix}: unexpected history counters')
    counts = np.array(matches, dtype=int).reshape(-1, 2).sum(axis=0)
    group, r, vn = audit(export, prefix.with_suffix('.lhe'), info, virtual, with_stream=True)
    if np.any((vn == 1) & (data['isorh'] != 1)):
        raise ValueError('a residual virtual must be an S event')
    stats, ratios = {}, []
    for k in np.unique(group):
        a = r[group == k]
        ratios.append((len(a), a.sum()**2/(a@a), a.max(), a.mean()))
    neg = (data['w_lhe'] < 0).astype(float)
    sign_change, sign_error = conditional_shift(neg[:, None], group, r)
    summary.append(dict(info, seed=case.seed, mode=case.mode, virt=virtual,
                        negV=np.count_nonzero((vn == 1) & (neg == 1)),
                        group_rows=int(case.group_rows), sum_flows=int(case.sum_flows),
                        scale_folds=case.scale_folds,
                        matched=counts[0], opposite=counts[1], strata=len(ratios),
                        min_size=min(a[0] for a in ratios), max_ratio=r.max(),
                        min_eff_fraction=min(a[1]/a[0] for a in ratios),
                        mean_excess=np.mean(r-1), neg_shift=sign_change[0], neg_error=sign_error[0]))
    rel = info['dJ']/info['J']
    for var, edges in variables.items():
        y = matrix(data, var, edges)
        shift, error = conditional_shift(y, group, r, rel)
        stats[var] = moments(y, rel)
        values, cov = stats[var]
        for i, low in enumerate(edges):
            bins.append(dict(process=proc, run=name, observable=var, low=low,
                             pb=values[i], error_pb=np.sqrt(cov[i, i]),
                             audit_shift_pb=shift[i], audit_error_pb=error[i]))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--process', nargs='+', choices=['top', 'dy'], default=['top', 'dy'])
    p.add_argument('--partial', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary, bins, checks = [], [], []
    for proc in args.process:
        hist = {}
        for case in history_cases(proc):
            prefix = args.work / 'observables' / (proc + '_' + case.name)
            if args.partial and not prefix.with_suffix('.summary.txt').exists():
                continue
            hist[case.name] = examine(args.work, proc, case, summary, bins)
            print(proc, case.name, {k: summary[-1][k] for k in
                                   ['fraction', 'matched', 'opposite', 'max_ratio', 'neg_shift']})
        if proc == 'dy':
            # Identical seeds. Compare complete event records in order.
            if 'kref' in hist and 'row' in hist:
                reference, switched = [records(args.work / 'observables' / f'dy_{k}.lhe')
                                       for k in ('kref', 'row')]
                if not all(a == b for a, b in zip(reference, switched, strict=True)):
                    raise ValueError('DY null test changed events')
        for a, b in [('row', 'kref'), ('flow', 'kref'), ('rowflow', 'kref'),
                     ('rowflow', 'row'), ('rowflowsafe', 'rowflow'),
                     ('rowflowslice', 'rowflow'), ('slice', 'kref')]:
            if proc == 'dy' and a == 'row':
                continue
            if a in hist and b in hist:
                for var in hist[a]:
                    checks.append(dict(process=proc, run=a, target=b, observable=var,
                                       **compare(hist[a][var], hist[b][var])))
    for name, data in [('histories', summary), ('history_bins', bins), ('history_checks', checks)]:
        if data:
            write(args.out / (name + '.csv'), data)


if __name__ == '__main__':
    main()
