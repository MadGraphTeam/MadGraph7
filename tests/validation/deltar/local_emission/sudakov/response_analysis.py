#!/usr/bin/env python3
"""Pair alternate first-emission kernels at identical, unweighted Born points.

The three replicas already stored by parse_probe are negative controls. We
require equality for both lists separately at every cut before taking means.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from competition import shower
from response_probe import NAMES, records
from survival import average, read_trials, selections, sha, validate


def parse(lines, expected, grid, use):
    """Yield one (variants, lists, cuts, ISR/FSR probability and rate) per record."""
    nl = len(grid)
    block = None
    found_grid = False
    count = 0
    for line in lines:
        if line.startswith('TGRID '):
            if found_grid or not np.array_equal(np.fromstring(line[6:], sep=' '), grid):
                raise ValueError('wrong probe scale grid')
            found_grid = True
        elif line.startswith('EV '):
            if (not found_grid or block is not None or count >= len(expected)
                    or line.split()[1] != expected[count]):
                raise ValueError('missing or unexpected event id')
            block = []
        elif line.startswith('CP '):
            if block is None:
                raise ValueError('unbound CP line')
            row = np.fromstring(line[3:], sep=' ')
            if (len(row) != 2+4*nl or not np.isfinite(row).all()
                    or row[0] != len(block)//2+1 or row[1] != len(block)%2+1):
                raise ValueError('missing mark, variant or list')
            block.append(row[2:].reshape(nl, 4)[use])
        elif line.strip() == 'END':
            if block is None or len(block) != 2*len(NAMES):
                raise ValueError('truncated record')
            values = np.stack(block).reshape(len(NAMES), 2, -1, 4)
            if (np.min(values) < -1.e-13 or np.max(values[..., :2].sum(axis=-1)) > 1.+1.e-12
                    or (values[..., :2] > values[..., 2:]+1.e-12).any()
                    or np.max(np.diff(values, axis=-2), initial=0.) > 1.e-12):
                raise ValueError('invalid probability or intensity')
            yield values
            block = None
            count += 1
    if block is not None or not count or count != len(expected):
        raise ValueError('record count changed')


def read_replay(folder, ids, grid, use, off, sv, ex, partial=False):
    dest = folder/'SubProcesses'
    seen = np.zeros(len(ids), dtype=bool)
    pos = {k: j for j, k in enumerate(ids)}
    out = np.full((len(ids), len(NAMES), use.sum(), 4), np.nan)
    digest = sha256()
    maxerr = np.zeros(2)
    for row in json.loads((folder/'checks.json').read_text()):
        gp = dest / row['group']
        raw = gp / row['name']
        if (row['off'] is not off or len(row['local']) != len(row['ids'])
                or sha(raw) != row['drp'] or sha(gp/'events.lhe') != row['events']
                or records(gp/'events.lhe')[0] != row['local']):
            raise ValueError('event log and data differ')
        digest.update((row['group']+' '+row['source']+' '+row['drp']+'\n').encode())
        with raw.open() as stream:
            for name, array in zip(row['ids'], parse(stream, row['local'], grid, use), strict=True):
                if name not in pos or seen[pos[name]]:
                    raise ValueError(f'new or duplicated id {name}')
                i = pos[name]
                seen[i] = True
                if not off:
                    err1 = np.abs(array[:3, ..., :2].sum(axis=-1)+sv[i][:, :, use]-1.).max()
                    err2 = np.abs(array[:3, ..., 2:].sum(axis=-1)-ex[i][:, :, use]).max()
                    maxerr = np.maximum(maxerr, (err1, err2))
                out[i] = array.mean(axis=1)
    if np.max(maxerr) > 1.e-11 or not np.any(seen) or not (partial or np.all(seen)):
        raise ValueError(f'missing events or inconsistent lists: {seen.sum()}/{len(ids)} {maxerr}')
    info = dict(sha=digest.hexdigest(), events=int(seen.sum()),
                prob_error=maxerr[0] if not off else '', rate_error=maxerr[1] if not off else '')
    return out, seen, info


def contrasts(m, p):
    """Absolute differences on the same Born draw. Sum of path increments = final gap."""
    yield 'initial', m['damped'] - p['ref']
    for left, right in (('damped', 'unbound'), ('damped', 'born_alpha'),
                        ('damped', 'spectator'), ('damped', 'both'), ('damped', 'one'),
                        ('unbound', 'both_unbound'), ('both', 'both_unbound'),
                        ('both_unbound', 'one_both_unbound'), ('both', 'one_both')):
        yield left+'_to_'+right, m[right] - m[left]
    yield 'pdf15_to_ref', p['ref'] - p['pdf15']
    yield 'pdf15_to_nlo', p['nlo'] - p['pdf15']
    yield 'damping_py', p['p05'] - p['ref']
    yield 'matched', m['both_unbound'] - p['nlo']
    yield 'matched_one', m['one_both_unbound'] - p['pdf15']
    yield 'uncapped_gap', m['unbound'] - p['ref']
    if 'noG_damped' not in m:
        return
    for key in ('damped', 'unbound', 'both_unbound', 'one_both_unbound'):
        yield 'remove_G_'+key, m['noG_'+key] - m[key]
    yield 'matched_noG', m['noG_both_unbound'] - p['nlo']
    yield 'one_noG', m['noG_one_both_unbound'] - p['pdf15']


def summarise(proc, sample, mask, cuts, arrays, label):
    for key, values in arrays.items():
        x = values[mask]
        mean, sd = average(np.concatenate((x, x.sum(axis=2, keepdims=True)), axis=2))
        for q, (a, s) in enumerate(zip(mean, sd)):
            yield dict(process=proc, subset=sample, n=len(x), cut=cuts[q], measure=label,
                       variant=key, isr=a[0], isr_se=s[0], fsr=a[1], fsr_se=s[1],
                       total=a[2], total_se=s[2])


def analyse(root, proc, replay, alt, nref, ncontrol, partial=False):
    tag = proc+'_probe'
    base = root/'data'/tag
    checks = json.loads(base.with_name(tag+'_checks.json').read_text())
    with np.load(base.with_suffix('.npz')) as z:
        grid, sv, q0, ids, fl, ex = [z[k] for k in ('tgrid', 'SV', 'q0', 'ids', 'idin', 'EX')]
        validate(checks, sv, q0, z['empty'], grid, ids)
    use = (grid >= 10) & (grid <= 300)
    cuts = grid[use]
    if max(q0) > min(cuts):
        raise ValueError('a restart could cross this cut')
    log = dict(process=proc, nref=nref, ncontrol=ncontrol, npz=sha(base.with_suffix('.npz')))
    pr, rates = {}, {}
    for folder, off in [(replay, False)] + ([(alt, True)] if alt else []):
        table, selected, info = read_replay(folder, ids, grid, use, off, sv, ex, partial)
        prefix = 'noG_' if off else ''
        log.update({prefix+k: v for k, v in info.items()})
        if off and not np.array_equal(keep, selected):
            raise ValueError('wrong control sample')
        keep = selected
        for k, name in enumerate(NAMES):
            pr[prefix+name] = table[:, k, :, :2]
            rates[prefix+name] = table[:, k, :, 2:]
    py = {}
    thresholds = np.broadcast_to(cuts, (len(q0), len(cuts)))
    for key, start in (('ref', 1001), ('pdf15', 4001), ('nlo', 5001), ('p05', 6001)):
        n = nref if key == 'ref' else ncontrol
        t, _, _, digest, kind = read_trials(root/'work'/tag/'py', key, len(ids), start, n,
                                            with_kind=True)
        py[key] = shower(t, kind, thresholds)
        log[key] = digest
    diff = dict(contrasts(pr, py))
    if alt:
        path = sum(diff[k] for k in ('initial', 'damped_to_unbound', 'unbound_to_both_unbound',
                   'remove_G_both_unbound', 'pdf15_to_ref')) - diff['pdf15_to_nlo']
        if not np.allclose(path[keep], diff['matched_noG'][keep], atol=2.e-15, rtol=0):
            raise ValueError('decomposition does not close')
    rows = []
    for sample, mask in selections(proc, fl):
        mask = mask & keep
        if mask.sum() < 2:
            continue
        for kind, arrays in (('probability', pr | py), ('intensity', rates), ('shift', diff)):
            rows.extend(summarise(proc, sample, mask, cuts, arrays, kind))
    return rows, log


def write(path, rows):
    with path.open('w') as dest:
        w = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('proc', choices=['top', 'dy', 'higgs', 'jet'])
    parser.add_argument('replay', type=Path)
    parser.add_argument('--off', type=Path)
    parser.add_argument('--ref', type=int, default=120)
    parser.add_argument('--controls', type=int, default=48)
    parser.add_argument('--partial', action='store_true', help='test a named subset of channels')
    a = parser.parse_args()
    data, meta = analyse(a.work, a.proc, a.replay, a.off, a.ref, a.controls, a.partial)
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out/(a.proc+'_response.csv'), data)
    write(a.out/(a.proc+'_inputs.csv'), [meta])
    print(json.dumps(meta))
