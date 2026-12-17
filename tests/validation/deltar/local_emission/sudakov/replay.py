#!/usr/bin/env python3
"""Repeat the paired Born probe with recorded inputs and Pythia settings."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import sha

CASES = {'ref': (1000, 'ref', 'base'), 'cont_min': (2000, 'cont_min', 'base'),
         'cont_common': (3000, 'cont_common', 'base'),
         'pdf15': (4000, 'ref', 'pdf15'), 'nlo': (5000, 'ref', 'nlo'), 'p05': (6000, 'ref', 'p05')}


def replay(work, proc, run, exe, counts):
    if any(n < 1 or n >= 1000 for n in counts.values()):
        raise ValueError('require 1–999 independent seeds per case')
    tag = proc + '_' + run
    dest = work/'work'/tag
    base = work/'data'/tag
    subprocess.run([sys.executable, '-I', str(Path(__file__).with_name('make_lhe.py')),
                    str(base), str(dest)], check=True)
    directory = dest/'py'
    directory.mkdir(exist_ok=True)
    binary = sha(exe)
    for key, n in counts.items():
        start, src, variant = CASES[key]
        lhe = dest/(src+'.lhe')
        meta = dict(lhe=sha(lhe), variant=variant, binary=binary)
        for seed in range(start+1, start+1+n):
            output = directory/f'{key}_{seed}.csv'
            record = output.with_suffix('.json')
            params = dict(meta, seed=seed)
            if record.exists():
                if not output.is_file() or json.loads(record.read_text()) != dict(params, csv=sha(output)):
                    raise ValueError(f'{record}: stale data')
                continue
            tmp = output.with_suffix('.part')
            if output.exists():
                raise ValueError(f'{output}: missing run record')
            with output.with_suffix('.log').open('w') as f:
                subprocess.run([str(exe), str(lhe), str(tmp), str(seed), '0', variant],
                               stdout=f, stderr=subprocess.STDOUT, check=True)
            tmp.replace(output)
            record.write_text(json.dumps(dict(params, csv=sha(output)), sort_keys=True)+'\n')
        print(proc, key, n, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('exe', type=Path)
    parser.add_argument('processes', nargs='+', choices=['dy', 'top', 'higgs', 'jet'])
    parser.add_argument('--run', default='probe')
    parser.add_argument('--ref', type=int, default=12)
    parser.add_argument('--cont', type=int, default=6)
    parser.add_argument('--controls', type=int, default=0)
    args = parser.parse_args()
    ns = dict(ref=args.ref, cont_min=args.cont, cont_common=args.cont)
    if args.controls:
        ns.update(pdf15=args.controls, nlo=args.controls, p05=args.controls)
    for proc in args.processes:
        replay(args.work, proc, args.run, args.exe.resolve(), ns)
