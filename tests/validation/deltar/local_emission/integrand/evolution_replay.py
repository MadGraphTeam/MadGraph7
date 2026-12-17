#!/usr/bin/env python3
"""Validate the shower-input switches on a private copy of a real channel.

From identical training grids, rerun a native v6 sample with its original
sources and with the current template, then rebuild and generate with each input
separately and together. No input samples or saved grids are modified.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restoration_replay import FILES, TEMPLATE, copy_channel, execute, sha

SOURCES = FILES


def replay(a, key, mode):
    d = a.out / key
    gf = copy_channel(a.src, a.grid, d, a.group)
    inc = d/'Source/run_card.inc'
    code = inc.read_text()
    if 'DELTAR_EVOLUTION' in code or 'DELTAR_HF_GUARD' not in code:
        raise ValueError('use a v6 export')
    if mode is not None:
        for name in SOURCES:
            if (d/name).is_symlink():
                raise ValueError(f'expected regular file: {name}')
            shutil.copyfile(TEMPLATE/name, d/name)
        if mode:
            inc.write_text(code + f'\n      DELTAR_EVOLUTION = {mode}\n')
        execute(d/'Source', ['make', '-j1', '../lib/libgeneric.a'], 'rebuild.log')
    execute(gf.parent, ['make', '-j1', 'madevent_mintMC'], 'rebuild.log')
    lines = (a.grid/a.group/'input_app.txt').read_text().splitlines()
    if lines[7].split()[0] != '0':
        raise ValueError('use the training grids')
    lines[:2] = [f"{a.points} 2", "0.00000001"]
    lines[7:9] = ["1", "2 2 1"]
    cmd = ["../madevent_mintMC"]
    (gf/"randinit").write_text(f"r={a.seed}\n")
    execute(gf, cmd, "step1.log", "\n".join(lines)+"\n")
    env = (gf/"mint_grids").read_text().splitlines()
    marker, = [r.split()[2:] for r in env if r.startswith("IDE 18 ")]
    if mode is None:
        if marker[0] != '6' or len(marker) != 34:
            raise ValueError('need a native schema-6 grid')
    elif marker[0] != '8' or len(marker) != 36 or marker[34:] != [str(mode), '0']:
        raise ValueError('wrong evolution setting in grid')
    stats = (gf/"res.dat").read_text().split()
    lines[7] = "2"
    lines += [f"0 {a.events}", f"{a.events} {' '.join(stats[:4])}", "1",
              f"0 {' '.join(stats[:4])}"]
    (gf/"randinit").write_text(f"r={a.seed+1}\n")
    execute(gf, cmd, "step2.log", "\n".join(lines)+"\n")
    if len(re.findall(r"(?m)^\s*<event>", (gf/"events.lhe").read_text())) != a.events:
        raise ValueError("wrong event count")
    for step in (1, 2):
        if bool(mode) != ('MG7_DR3 evolution' in (gf/f'step{step}.log').read_text()):
            raise ValueError('evolution backend not selected as requested')
    files = {k: sha(gf/k) for k in ("events.lhe", "mint_audit.dat", "first_audit.dat")}
    trials = len((gf/"first_audit.dat").read_text().splitlines())
    if trials < a.events:
        raise ValueError('incomplete audit')
    print(key, stats[:4], trials, flush=True)
    return dict(files=files, integral=stats[:4], trials=trials, marker=marker,
                source={n: sha(d/n) for n in SOURCES}, include=sha(inc))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("grid", type=Path)
    ap.add_argument("group", help="relative channel directory, including GF")
    ap.add_argument("out", type=Path)
    ap.add_argument("--points", type=int, default=900)
    ap.add_argument("--seed", type=int, default=731027)
    ap.add_argument("--events", type=int, default=200)
    a = ap.parse_args()
    a.src, a.grid, a.out = [p.resolve() for p in (a.src, a.grid, a.out)]
    if (a.out.exists() or a.out.is_relative_to(a.src) or a.out.is_relative_to(a.grid)
            or not re.fullmatch(r"P\w+/GF\d+\.\d+", a.group)):
        raise ValueError("provide a fresh output directory and a single channel")
    a.out.mkdir(parents=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MG7_MINT_AUDIT="1")
    records = {}
    for key, mode in [('coupling', 1), ('pdf', 2), ('both', 3), ('native', 0), ('v6', None)]:
        records[key] = replay(a, key, mode)
    for field in ('files', 'trials', 'integral'):
        if records['v6'][field] != records['native'][field]:
            raise ValueError('switch-off mismatch in ' + field)
    # res.dat contains J, err(J), I, err(I). Only the signed integral
    # I is protected. Its quoted error can change at roundoff level.
    for record in records.values():
        if not math.isclose(float(record['integral'][2]), float(records['v6']['integral'][2]),
                            rel_tol=5.e-11):
            raise ValueError('signed integrals changed')
    if len({r['files']['events.lhe'] for r in records.values()}) != 4:
        raise ValueError('one or more controls had no effect')
    result = dict(export=a.src.name, channel=a.group, events=a.events, seed=a.seed,
                  points=a.points, grid=sha(a.grid/a.group/'mint_grids'), results=records)
    (a.out/'replay.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
