#!/usr/bin/env python3
"""Paired changes to shower starting conditions on *fixed* signed records.

All controls keep the selected, signed LHE sample fixed. The H recoil
control acts on the reference. Starting-scale changes act on radiative
Delta-r records. The PDF and coupling controls act on every shower,
including S and S0, leaving the MG7 first-emission law unchanged.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import lhe_audit
from spectra import histogram_settings, PT
from analyse import integration, load_table, matrix, moments

LINE = re.compile(r"""(\bscalup_\d+_\d+\s*=\s*['"])([-.0-9eEdD+]+)(?=['"])""")
TAG = re.compile(r"(\bDR3\s+[12]\s+)([-.0-9eEdD+]+)")
HEAD = re.compile(r"^(\s*\S+\s+\S+\s+\S+\s+)\S+")


def capped_scale(lines, row, floor):
    """Match the emitted parton after mass reshuffling by its shower scale.

    'resol_q' was identified by the mass replay. No LHE particle numbering
    convention is needed. This is a diagnostic on the written state.
    """
    e = lhe_audit.parse_event(lines)
    if row['resol_kind'] != 'isr' or row['cls'] not in ('F', 'W'):
        raise ValueError('expected ISR in a real record')
    t = float(row['resol_q'])
    match = [(abs(q-t), i) for kind, i, _, q in lhe_audit.resolution_candidates(e, 1)
             if kind == 'isr']
    if not match or min(match)[0] > 2e-10 * max(1., t):
        raise ValueError('cannot reconstruct ISR leg')
    indices = {i for delta, i in match if delta <= 2e-10 * max(1., t)}
    if len(indices) != 1:
        raise ValueError('ambiguous ISR leg')
    p = e['parts'][indices.pop()-1]['p']
    return min(float(row['q']), max(floor, math.hypot(p[0], p[1])))


def change(lines, row, variant, floor):
    """Return the new record and whether its shower is allowed to change."""
    if row['flags']:
        raise ValueError(f"failed LHE audit at event {row['ievt']}")
    if variant == 'identity':
        return lines, False
    if variant in ('pdf15', 'nlo15'):
        return lines, True
    if variant == 'recoil':
        return lines, row['cls'] == 'H'
    if row['cls'] == 'S0':
        return lines, False
    if row['cls'] not in ('W', 'F'):
        raise ValueError('scale controls require mode 3')
    q = float(row['q'])
    if variant == 'beam':
        if row['resol_kind'] != 'isr':
            return lines, False
        new = capped_scale(lines, row, floor)
        if not new < q * (1-1e-7):
            return lines, False
    elif variant == 'lines':
        if int(row['n_tight']) == 0:
            return lines, False
        new = q
    else:
        raise ValueError(variant)

    def direct(m):
        scale = lhe_audit.fdouble(m[2])
        if scale <= 0 or (variant == 'beam' and scale <= new):
            return m[0]
        return m[1] + format(new, '.14e')

    body = ''.join(lines)
    if variant == 'beam':
        body, h = HEAD.subn(lambda m: m[1] + format(new, '.14e'), body, count=1)
        body, t = TAG.subn(lambda m: m[1] + format(new, '.14e'), body)
        if (h, t) != (1, 1):
            raise ValueError('missing LHE header or Delta-r tag')
    body, d = LINE.subn(direct, body)
    if d != int(row['n_scales']) or (variant == 'lines' and d == 0):
        raise ValueError('wrong number of directed scales')
    return body.splitlines(keepends=True), True


def rewrite(src, dest, audit, variant, floor):
    touched = []
    with gzip.open(src, 'rt') as f, dest.open('w') as out, audit.open() as a:
        rows = csv.DictReader(a)
        for line in f:
            out.write(line)
            if line.strip() != '<event>':
                continue
            body = []
            for line in f:
                if line.strip() == '</event>':
                    break
                body.append(line)
            else:
                raise ValueError('unterminated event')
            row = next(rows, None)
            if row is None or int(row['ievt']) != len(touched):
                raise ValueError('misaligned audit')
            edited, ok = change(body, row, variant, floor)
            out.writelines(edited)
            out.write(line)
            touched.append(ok)
        if not touched or next(rows, None) is not None:
            raise ValueError('incomplete LHE input')
    return np.array(touched)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(old, new, mask, mode):
    """Check the event join and require exact replay of unchanged events."""
    classes = []
    for suffix in ('.csv', '.ceiling.csv'):
        with old.with_suffix(suffix).open() as a, new.with_suffix(suffix).open() as b:
            if next(a) != next(b):
                raise ValueError('incompatible shower tables')
            n = 0
            for i, (before, after) in enumerate(itertools.zip_longest(a, b)):
                if before is None or after is None or i >= len(mask):
                    raise ValueError('unequal event counts')
                if not mask[i] and before != after:
                    raise ValueError(f'unchanged event {i} did not pair in {suffix}')
                n += 1
            if n != len(mask):
                raise ValueError('wrong row count')
    with old.with_suffix('.ceiling.csv').open() as a, new.with_suffix('.ceiling.csv').open() as b:
        for i, (r, s) in enumerate(zip(csv.DictReader(a), csv.DictReader(b))):
            for z in (r, s):
                if (int(z['ievt']) != i or int(z['status']) or r['cls'] != s['cls']
                        or (mode == 3 and int(z['n_viol']))):
                    raise ValueError(f'invalid shower at {i}')
            classes.append(r['cls'])
    return np.asarray(classes)


def paired_rows(tag, variant, old, new, mask, rel, mode):
    proc = tag.split('_', 1)[0]
    key = PT[proc][0]
    primary = [key, 'j1_pt', 'j2_pt', 'nj']
    axes = histogram_settings(proc)
    classes = verify(old, new, mask, mode)
    tables = []
    for path in (old, new):
        data = load_table(path.with_suffix('.csv'), ['ievt', 'w_lhe', 'status'] + primary)
        if np.any(data['status'] != 0) or not np.array_equal(data['ievt'], np.arange(len(mask))):
            raise ValueError(f'{path}: failed or out-of-order shower')
        data['w'] = data['w_lhe']
        tables.append(data)
    if not np.array_equal(tables[0]['w'], tables[1]['w']):
        raise ValueError('different initial event weights')
    for var in primary:
        edges = list(axes[var])
        nominal, trial = (matrix(d, var, edges) for d in tables)
        for cls in ['all'] + sorted(set(classes)):
            active = np.ones(len(mask), dtype=bool) if cls == 'all' else classes == cls
            a, b = (v * active[:, None] for v in (nominal, trial))
            if not np.array_equal(a.sum(axis=1), b.sum(axis=1)):
                raise ValueError(f'{var}: inclusive rate changed')
            val_a, cov_a = moments(a, rel)
            val_b, cov_b = moments(b, rel)
            diff, cov = moments(b-a, rel)
            for k, low in enumerate(edges):
                high = edges[k+1] if k+1 < len(edges) else 'inf'
                yield dict(tag=tag, variant=variant, cls=cls, n=int(active.sum()),
                           targeted=int((active & mask).sum()), var=var, low=low, high=high,
                           before_pb=val_a[k], before_se_pb=math.sqrt(max(0., cov_a[k, k])),
                           after_pb=val_b[k], after_se_pb=math.sqrt(max(0., cov_b[k, k])),
                           change_pb=diff[k], paired_se_pb=math.sqrt(max(0., cov[k, k])),
                           moved=int(np.count_nonzero(b[:, k]-a[:, k])))


def inputs(work, tag):
    src, = (work/'runs'/tag/'Events').glob('*/events.lhe.gz')
    old = work/'observables'/tag
    meta = json.loads(old.with_suffix('.report.json').read_text())
    if (not meta['checks'] or not all(c['ok'] for c in meta['checks'])
            or sha(src) != meta['input_sha256']):
        raise ValueError(f'{tag}: missing audit or source mismatch')
    header = old.with_suffix('.summary.txt').read_text()
    mode = int(re.search(r'\bdeltar_mode=(\d+)', header)[1])
    floor = float(re.search(r'\bdeltar_qcut=([.Ee+\-\d]+)', header)[1])
    seed = int(re.search(r'^seed = (\d+)', header, re.M)[1])
    if mode not in (0, 3) or 'event_seeds = on\n' not in header or floor <= 0:
        raise ValueError('expected seeded Delta(-r) sample')
    params = ['--seed', str(seed), '--ceiling', 'audit' if mode == 0 else 'clamp',
              '--h-global-recoil', 'on' if mode == 0 else 'off']
    nominal = meta['command'][5:]
    if '--n-born' in nominal:
        params.extend(['--n-born', str(int(nominal[nominal.index('--n-born')+1]))])
    params.append('--event-seeds')
    if nominal != params:
        raise ValueError(f'unexpected settings in original shower {nominal}')
    return src, old, meta, mode, floor, params, header


def coupling_control(variant):
    if variant not in ('pdf15', 'nlo15'):
        raise ValueError('unknown shower input control')
    args = ['--pdf', '15']
    if variant == 'nlo15':
        args.append('--allow-unsafe')
        for sh in ('SpaceShower', 'TimeShower'):
            for setting in ('alphaSvalue = 0.119', 'alphaSorder = 2'):
                args.extend(['--set', sh+':'+setting])
    return args


def check_inputs(header, variant):
    """Check the values after init of each Pythia instance."""
    target = variant == 'nlo15'
    labels = {'PDF:pSet': '15' if variant in ('pdf15', 'nlo15') else '13'}
    for sh in ('SpaceShower', 'TimeShower'):
        labels[sh+':alphaSvalue'] = '0.119' if target else '0.118'
        labels[sh+':alphaSorder'] = '2' if target else '1'
    # The second instance lists changed or mismatched settings only.
    blocks = header.split('optin_h_instance_settings (')
    if len(blocks) > 2:
        raise ValueError('duplicate H instance')
    for index, block in enumerate(blocks):
        for key, value in labels.items():
            rx = r'^[ \t]*'+re.escape(key)+r'[ \t]*=.*?(?:ok|OVERRIDDEN) \(([^)]+)\)'
            got = re.findall(rx, block, re.M)
            required = index == 0 or (target and key != 'PDF:pSet')
            if got != ([value] if required else []):
                raise ValueError(f'unexpected {key} in {variant} instance {index}: {got}')
    return len(blocks)


def run(work, tag, variant, out, driver):
    src, old, meta, mode, floor, params, header = inputs(work, tag)
    end = out/f"{tag}_{variant}"
    audit = old.with_suffix('.lhe_audit.csv')
    if variant == 'beam' and ('deltar_ordering=1 ' not in header or mode != 3):
        raise ValueError('the beam control requires evolution ordering')
    if (variant == 'recoil' and mode != 0) or (variant == 'lines' and mode != 3):
        raise ValueError('wrong class of event file')
    if variant == 'recoil':
        params[params.index('--h-global-recoil')+1] = 'off'
    if variant in ('pdf15', 'nlo15'):
        instances = check_inputs(header, 'nominal')
        params.extend(coupling_control(variant))
    out.mkdir(parents=True, exist_ok=True)
    info = integration(src.parent)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)/'edit.lhe'
        mask = rewrite(src, temp, audit, variant, floor)
        cmd = [str(driver), '--lhe', str(temp), '--out', str(end)] + params
        if not mask.any() and variant != 'identity':
            for suffix in ('.csv', '.ceiling.csv', '.summary.txt'):
                shutil.copyfile(old.with_suffix(suffix), end.with_suffix(suffix))
        else:
            with end.with_suffix('.log').open('w') as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        if 'exit_status = 0' not in end.with_suffix('.summary.txt').read_text():
            raise ValueError('shower run failed')
        if variant in ('pdf15', 'nlo15'):
            record = end.with_suffix('.summary.txt').read_text()
            if check_inputs(record, variant) != instances:
                raise ValueError('shower instance count changed')
        rows = list(paired_rows(tag, variant, old, end, mask, info['dJ']/info['J'], mode))
        if sha(src) != meta['input_sha256']:
            raise ValueError('input changed during test')
        detail = dict(tag=tag, variant=variant, n=len(mask), targeted=int(mask.sum()),
                      params=params, driver_hash=sha(driver), lhe_hash=meta['input_sha256'],
                      original=sha(old.with_suffix('.csv')), altered=sha(end.with_suffix('.csv')))
        end.with_suffix('.pair.json').write_text(json.dumps(detail, indent=2)+'\n')
    with end.with_suffix('.paired.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    print(tag, variant, 'eligible', mask.sum(), '/', len(mask), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('variant', choices=('identity', 'recoil', 'beam', 'lines', 'pdf15', 'nlo15'))
    parser.add_argument('tags', nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--driver', type=Path, required=True)
    args = parser.parse_args()
    for name in args.tags:
        run(args.work, name, args.variant, args.out, args.driver.resolve())
