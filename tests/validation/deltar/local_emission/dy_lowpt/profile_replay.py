#!/usr/bin/env python3
"""Exercise the ISR restoration profile on a fresh copy of a real DY channel.

Use an unprofiled schema-7 export with both shower inputs and the matching
step-0 grids. Check the legacy card, both profiles and the same phase space
with an empty window. No event, grid or source file is written to the input.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'integrand'))
from restoration_replay import FILES, TEMPLATE, copy_channel, execute, sha


def generate(a, label, shape, closed):
    root = a.out / label
    gf = copy_channel(a.export, a.grid, root, a.group)
    card = root / 'Source/run_card.inc'
    text = card.read_text()
    if ('DELTAR_ISR_SHAPE' in text or 'DELTAR_ISR_RESTORE = .TRUE.' not in text or
            'DELTAR_EVOLUTION = 3' not in text):
        raise ValueError('expected schema 7 with restored ISR and both shower inputs')
    if shape is not None:
        for name in FILES:
            shutil.copyfile(a.template / name, root / name)
        # Leave the control include untouched to exercise the setrun.f default.
        if shape:
            text += f'\n      DELTAR_ISR_SHAPE = {shape}\n'
        if closed:
            text += '\n      DELTAR_QCUT = DELTAR_PT0\n'
        card.write_text(text)
        execute(root / 'Source', ['make', '-j1', '../lib/libgeneric.a'], 'rebuild.log')
    execute(gf.parent, ['make', '-j1', 'madevent_mintMC'], 'rebuild.log')
    lines = (a.grid / a.group / 'input_app.txt').read_text().splitlines()
    if lines[7].split()[0] != '0' or lines[8].split()[:3] != ['1', '1', '1']:
        raise ValueError('use step-0 training grids')
    lines[:2] = [f"{a.points} 2", '0.00000001']
    lines[7:9] = ['1 ! MINT imode', '2 2 1 ! Folding parameters']
    for step in (1, 2):
        (gf/'randinit').write_text(f"r={a.seed+step-1}\n")
        (gf/'input_app.txt').write_text('\n'.join(lines)+'\n')
        execute(gf, ['../madevent_mintMC'], f'step{step}.log', '\n'.join(lines)+'\n')
        if step == 1:
            env = (gf/'mint_grids').read_text().splitlines()
            marker, = [r.split()[2:] for r in env if r.startswith("IDE 18 ")]
            if shape is None:
                if marker[0] != '7' or len(marker) != 35 or marker[34] != '3':
                    raise ValueError('unexpected baseline marker')
            elif marker[0] != '8' or len(marker) != 36 or marker[34:] != ['3', str(shape)]:
                raise ValueError('invalid grid marker')
            stats = (gf/'res.dat').read_text().split()[:4]
            lines[7] = '2 ! MINT imode'
            lines += [f'0 {a.events} ! process label and number of events requested', f"{a.events} {' '.join(stats)}", '1', f"0 {' '.join(stats)}"]
    files = {k: sha(gf/k) for k in ('events.lhe', 'mint_audit.dat', 'first_audit.dat')}
    if len(re.findall(r'(?m)^\s*<event>', (gf/'events.lhe').read_text())) != a.events:
        raise ValueError('wrong event count')
    print(label, *stats, files['events.lhe'][:12], flush=True)
    return dict(files=files, integral=stats, marker=marker,
                source={k: sha(root/k) for k in FILES}, card=sha(card))


def check(records):
    for a, b in [('v7', 'off'), ('empty0', 'empty2')]:
        for field in ('integral', 'files'):
            if records[a][field] != records[b][field]:
                raise ValueError(f'{a} and {b} differ in {field}')
    for key in ('shape1', 'shape2'):
        ref = records['off']['integral']
        current = records[key]['integral']
        if not math.isclose(float(ref[2]), float(current[2]), rel_tol=5.e-11):
            raise ValueError('signed cross section changed')
        if float(current[0]) > float(ref[0])*(1+5.e-11):
            raise ValueError('absolute integral increased')
    if len({records[x]['files']['first_audit.dat'] for x in ('off', 'shape1', 'shape2')}) != 3:
        raise ValueError('insufficient sensitivity to the two profiles')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ('export', 'grid', 'out'):
        ap.add_argument(k, type=Path)
    ap.add_argument('--group', default='P0_uux_emep/GF1.0')
    ap.add_argument('--template', type=Path, default=TEMPLATE)
    ap.add_argument('--seed', type=int, default=813892)
    ap.add_argument('--points', type=int, default=3000)
    ap.add_argument('--events', type=int, default=500)
    a = ap.parse_args()
    for name in ('export', 'grid', 'out', 'template'):
        setattr(a, name, getattr(a, name).resolve())
    if (not re.fullmatch(r'P\w+/GF\d+\.\d+', a.group) or a.out.exists() or
            any(a.out.is_relative_to(p) for p in (a.grid, a.export, a.template))):
        ap.error('use a new output directory and a single channel')
    a.out.mkdir(parents=True)
    os.environ.update(MG7_MINT_AUDIT='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    records = {}
    for label, shape in [('v7', None), ('off', 0), ('shape2', 2), ('shape1', 1),
                         ('empty0', 0), ('empty2', 2)]:
        records[label] = generate(a, label, shape, label.startswith('empty'))
    check(records)
    provenance = dict(grid=sha(a.grid/a.group/'mint_grids'), export=a.export.name,
                      group=a.group, seed=a.seed, points=a.points, events=a.events, records=records)
    (a.out/'verified.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    main()
