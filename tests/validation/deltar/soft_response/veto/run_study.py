#!/usr/bin/env python3
"""Run the private stable-top shower checks on completed pilot exports."""
from argparse import ArgumentParser
import csv
from itertools import islice
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CUTS = {'025': .025, '05': .05}
LEVELS = (0, 2, 4, 5, 6, 7, 8)


def coefficients(path, shaped=False):
    with path.open() as table:
        rows = [r for r in csv.DictReader(table)
                if not shaped or r['balance'] == 'same']
    result = {(float(r['c']), int(r['transfer'])): float(r['rate']) for r in rows}
    if (len(rows) != 4 or set(result) != {(c, t) for c in CUTS.values() for t in (0, 1)}
            or not all(0 < r <= 1 for r in result.values())):
        raise ValueError(f'bad calibration table {path}')
    return result


def check_null(showers, n=10000):
    """Compare the full CSV records of the uninstrumented and passive showers."""
    with (showers/'plain.csv').open('rb') as ref, (showers/'null.csv').open('rb') as test:
        if sum(1 for _ in test) != n+1:
            raise ValueError('missing passive rows')
        test.seek(0)
        if list(islice(ref, n+1)) != list(test):
            raise ValueError('passive hook changed observables')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='running-coupling top pilot directory')
    parser.add_argument('dest', type=Path, help='private work directory')
    parser.add_argument('--driver', type=Path, help='ordinary shower_deltar binary')
    parser.add_argument('--weak', type=Path, help='fixed-coupling top pilot directory')
    parser.add_argument('--repeats', type=Path, help='verified repeated marks at levels 4 to 8')
    parser.add_argument('--stage', choices=('all', 'physical', 'weak'), default='all')
    parser.add_argument('--analyse-only', action='store_true',
                        help='use existing shower records, write new tables')
    args = parser.parse_args()
    physical = args.stage != 'weak'
    weak = args.stage == 'weak' or (args.stage == 'all' and args.weak is not None)
    if (weak and not args.weak) or (args.repeats and not weak):
        parser.error('a weak scan requires --weak')
    if physical and not args.analyse_only and not args.driver:
        parser.error('specify the ordinary --driver')
    dest = args.dest.resolve()
    work = args.work.resolve()
    showers, checked, build, out = [dest/d for d in ('showers', 'checked', 'build', 'out')]
    for folder in (showers, checked, build, out):
        folder.mkdir(exist_ok=True, parents=True)

    def execute(module, *options):
        print(module, *options, flush=True)
        subprocess.run([sys.executable, '-I', HERE/(module+'.py'), *options], check=True)

    def run(name, c, seed, *, case='anglepaired', mode='continue', force=False,
            rate=1., shape=False, audit=False, level=None, n=None):
        prefix = (checked if audit else showers)/name
        if args.analyse_only:
            return
        # Avoid accepting stale settings from another run or a partial CSV.
        if any(prefix.parent.glob(prefix.name+'.*')):
            raise FileExistsError(f'expected fresh destination for {prefix}')
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('MG7_ANGULAR_') and k != 'MG7_JOINT_ALPHA'}
        env.update(MG7_ANGULAR_C=str(c), MG7_ANGULAR_SPLIT=str(int(force)),
                   MG7_ANGULAR_POLICY=mode, MG7_ANGULAR_RATE=str(rate),
                   MG7_ANGULAR_SHAPE='soft_running' if shape else 'raw')
        binary, root = build/'shower_veto', work
        if level is not None:
            binary, root = build/'shower_veto_fixed', args.weak.resolve()
            env['MG7_JOINT_ALPHA'] = f'{.118*2.**-level:.16f}'
        if name == 'plain':
            binary = args.driver.resolve()
        lhe = root/'observables'/f'top_{case}.lhe'
        cmd = [binary, '--lhe', lhe, '--out', prefix, '--event-seeds', '--seed', str(seed)]
        if n:
            cmd += ['--nevents', str(n)]
        print(name, lhe, 'seed', seed, 'rate', rate, flush=True)
        with prefix.with_suffix('.log').open('x') as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    if physical:
        if not args.analyse_only:
            execute('build_veto', build)
        run('plain', 0., 27888)
        run('null', 0., 27888, n=10000)
        check_null(showers)
        run('retry', 0., 883432)
        for key, c in CUTS.items():
            run('draw'+key, c, 27888)
            run('split'+key, c, 27888, force=True)
            run('joint'+key, c, {'025': 31237, '05': 31236}[key], case='joint'+key)
            for mode in ('continue', 'global', 'restart'):
                run(mode+key, c, 27888, mode=mode, force=True, audit=True)
        execute('analyse_veto', work, showers, out)
        execute('compare_recoil', work, showers, checked, out)
        for name, seed in [('passive_a', 27888), ('passive_b', 883432)]:
            run(name, 0., seed, mode='restart', shape=True, audit=True)
        if not args.analyse_only:
            execute('restart', work, showers, checked, out, '--only-fit')
            execute('balance', work, showers, checked, out, '--fit-only')
            joint = coefficients(out/'restart_rates.csv')
            same = coefficients(out/'balance_rates.csv', shaped=True)
            for i, (key, c) in enumerate(CUTS.items()):
                run('retry_joint'+key, c, 39812+i, case='joint'+key, mode='restart',
                    rate=joint[c, 1], audit=True)
                for t, sample in enumerate(('angle', 'joint')):
                    case = sample+key
                    seed = 39814+i-2*t
                    run('ref_'+case, 0., seed, case=case, mode='restart', shape=True, audit=True)
                    run('shape_'+case, c, seed, case=case, mode='restart',
                        rate=same[c, t], shape=True, audit=True)
        execute('restart', work, showers, checked, out)
        execute('balance', work, showers, checked, out)

    if weak:
        coefficients(out/'restart_rates.csv')
        if not args.analyse_only:
            execute('build_veto', build, '--fixed')
        for level in LEVELS:
            for tag, c in {'null': 0., 'retry': 0., **CUTS}.items():
                seed = (688001 if tag == 'retry' else 28800) + level
                run(f'weak{level}_{tag}', c, seed, case=f'angleweak{level}',
                    force=bool(c), level=level)
        execute('weak_veto', args.weak, showers, out)
        if args.repeats:
            execute('weak_veto', args.weak, showers, out, '--repeats', args.repeats,
                    '--levels', '4', '5', '6', '7', '8')


if __name__ == '__main__':
    main()
