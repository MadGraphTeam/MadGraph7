#!/usr/bin/env python3
"""Private S/H crossing check of the angular multiplier on a trained export.

  crossing.py prepare SOURCE WORK   copy SOURCE (an active angular export with
                                    trained step-1 grids, e.g. top_angle05)
                                    to WORK/export, add the passive loggers, build
  crossing.py run WORK [--events N CHANNEL ...]
                                    short imode-2 replays in WORK/export
  crossing.py verify SOURCE WORK    check that SOURCE still matches the manifest
                                    written by prepare

SOURCE is only read. Its content manifest (paths, sizes, modes, sha256,
link targets) is stored in WORK/source_manifest.txt before the copy.
"""
import argparse
import hashlib
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDIRS = ('P0_gg_ttx', 'P0_uux_ttx', 'P0_uxu_ttx')
DEFAULT = [(300, f'P0_gg_ttx/GF{i}.0_1') for i in (1, 2, 3)] + \
          [(500, 'P0_uux_ttx/GF1.0_1'), (500, 'P0_uxu_ttx/GF1.0_1')]
COPY = ('mint_grids', 'grid.MC_integer', 'symfact.dat', 'randinit', 'FKS_params.dat',
        'param_card.dat', 'configs_and_props_info.dat', 'initial_states_map.dat',
        'leshouche_info.dat', 'moffset.dat')


def manifest(root):
    h, n = hashlib.sha256(), 0
    for d, ds, fs in os.walk(root, followlinks=False):
        ds.sort()
        for name in sorted(fs + [x for x in ds if os.path.islink(os.path.join(d, x))]):
            p = os.path.join(d, name)
            st, rel = os.lstat(p), os.path.relpath(p, root)
            if stat.S_ISLNK(st.st_mode):
                rec = f'L {rel} {os.readlink(p)}'
            else:
                fh = hashlib.sha256()
                with open(p, 'rb') as f:
                    for b in iter(lambda: f.read(1 << 20), b''):
                        fh.update(b)
                rec = f'F {rel} {st.st_size} {oct(st.st_mode)} {fh.hexdigest()}'
            h.update(rec.encode() + b'\n')
            n += 1
    return f'{n} {h.hexdigest()}'


def env():
    e = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for k in ('MG7_MC_DECISIONS', 'MG7_MC_DECISION_FILE', 'MG7_MC_BATCH_TRACE',
              'MG7_MC_BATCH_PROFILE'):
        e.pop(k, None)
    return e


def prepare(src, work, jobs):
    src, work = src.resolve(), work.resolve()
    if work.is_relative_to(src) or src.is_relative_to(work):
        sys.exit('WORK and SOURCE must be disjoint')
    sub = src/'SubProcesses'
    if 'module angular_test' not in (sub/'fks_singular.f').read_text():
        sys.exit('SOURCE has no active angular insertion')
    exp = work/'export'
    if exp.exists():
        sys.exit(f'{exp} exists: use a fresh WORK')
    work.mkdir(parents=True, exist_ok=True)
    (work/'source_manifest.txt').write_text(manifest(src) + '\n')
    shutil.copytree(src, exp, symlinks=True,
                    ignore=shutil.ignore_patterns('Events', 'HTML'))
    # Library links into the MG7 vendor tree are read only. Anything the
    # loggers or the jobs write must resolve inside the private copy.
    for link in (exp/'SubProcesses').rglob('*'):
        if link.is_symlink() and link.suffix not in ('.mod', '.a', '.so') \
                and not link.resolve().is_relative_to(exp.resolve()):
            sys.exit(f'link out of the private copy: {link}')
    subprocess.run([sys.executable, '-I', str(HERE/'instrument.py'), str(exp/'SubProcesses')],
                   check=True)
    for d in PDIRS:
        with open(work/f'build_{d}.log', 'w') as log:
            subprocess.run(['nice', '-n', '18', 'make', f'-j{jobs}', 'madevent_mintMC'],
                           cwd=exp/'SubProcesses'/d, stdout=log, stderr=subprocess.STDOUT,
                           env=env(), check=True)
    print('prepared', exp)


def run(work, events, channels):
    sub = work.resolve()/'export'/'SubProcesses'
    todo = [(events, c) for c in channels] if channels else \
        [(events or n, c) for n, c in DEFAULT]
    for n, ch in todo:
        src = sub/ch
        dst = src.parent/f'XC_{src.name}'
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir()
        for f in COPY:
            if os.path.lexists(src/f):
                shutil.copy2(src/f, dst/f, follow_symlinks=False)
        text = (src/'input_app.txt').read_text().splitlines()
        text = [f'0 {n} ! process label and number of events requested for this job'
                if 'process label and number of events' in l else l for l in text]
        (dst/'input_app.txt').write_text('\n'.join(text) + '\n')
        with open(dst/'input_app.txt') as fin, open(dst/'xc_run.log', 'w') as log:
            r = subprocess.run(['nice', '-n', '18', '../madevent_mintMC'], cwd=dst, stdin=fin,
                               stdout=log, stderr=subprocess.STDOUT, env=env())
        print(ch, n, 'ok' if r.returncode == 0 else f'FAILED ({r.returncode})')


def verify(src, work):
    before = (work/'source_manifest.txt').read_text().strip()
    after = manifest(src.resolve())
    print('source manifest before', before)
    print('source manifest after ', after)
    if before != after:
        sys.exit('SOURCE CHANGED')
    print('source unchanged')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='action', required=True)
    a = s.add_parser('prepare')
    a.add_argument('source', type=Path)
    a.add_argument('work', type=Path)
    a.add_argument('--jobs', type=int, default=2)
    a = s.add_parser('run')
    a.add_argument('work', type=Path)
    a.add_argument('--events', type=int, help='events per channel (default 300 gg, 500 qq)')
    a.add_argument('channels', nargs='*', help='e.g. P0_gg_ttx/GF1.0_1 (default: the five above)')
    a = s.add_parser('verify')
    a.add_argument('source', type=Path)
    a.add_argument('work', type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        prepare(a.source, a.work, a.jobs)
    elif a.action == 'run':
        run(a.work, a.events, a.channels)
    else:
        verify(a.source, a.work)


if __name__ == '__main__':
    main()
