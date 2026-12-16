#!/usr/bin/env python3
"""Record every step-2 MINT trial of a DY+jet scalar export (read-only observer).

DY+jet counterpart of ../replay_observer.py with the same insertion anchors.
Copies EXPORT (without Events/, HTML/, *.tar.gz) to OUT/replay, inserts
jet_obs.f (no random numbers, no physics state written), rebuilds the private
copy and regenerates every job with events. Each job must write LHE records
identical to the export, and mint_audit.dat/row_audit.dat must be
byte-identical. The export is fingerprinted before and after. Output:
OUT/channels.txt, OUT/fingerprint.txt and
OUT/replay/SubProcesses/<job>/so_{calls,rows,trials,events}.dat.

  python3 -I record.py EXPORT OUT [--jobs 2] [--nice 18] [--only JOB ...] [--resume]
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]
import replay_observer as ro              # noqa: E402  (insertion anchors)
from analyse_histories import records     # noqa: E402

AUDITS = ('mint_audit.dat', 'row_audit.dat')
OUTPUTS = ('events.lhe', 'so_calls.dat', 'so_rows.dat', 'so_trials.dat', 'so_events.dat', 'so_debug.dat', *AUDITS)


def instrument(private):
    """The soft_response hooks, with jet_obs.f in place of soft_obs.f."""
    p = private / 'deltar_mint.f'
    original = p.read_text()
    ro.instrument(private)
    p.write_text((HERE / 'jet_obs.f').read_text() + '\n' + original)


def tree_digest(root):
    """Cheap fingerprint (path, size, mtime) of a tree, to show it is unchanged."""
    h = hashlib.sha256()
    for d, dirs, files in sorted(os.walk(root)):
        dirs.sort()
        for f in sorted(files):
            q = Path(d) / f
            st = q.lstat()
            h.update(f'{q.relative_to(root)} {st.st_size} {st.st_mtime_ns}\n'.encode())
    return h.hexdigest()


def channels_of(export):
    lines = (export / 'SubProcesses' / 'nevents_unweighted').read_text().splitlines()
    return {str(Path(l.split()[0]).parent): int(l.split()[1]) for l in lines if int(l.split()[1])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('export', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--nice', type=int, default=18)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--resume', action='store_true', help='reuse OUT/replay and skip verified jobs')
    a = ap.parse_args()
    export, out = a.export.resolve(), a.out.resolve()
    if out.exists() and not a.resume:
        sys.exit(f'{out} exists: fresh destination required')
    original = export / 'SubProcesses'
    channels = channels_of(export)
    if a.only:
        channels = {k: v for k, v in channels.items() if k in a.only}
    private = out / 'replay' / 'SubProcesses'
    if not a.resume:
        out.mkdir(parents=True)
        (out / 'export_digest_before.txt').write_text(tree_digest(export) + '\n')
        shutil.copytree(export, out / 'replay', symlinks=True,
                        ignore=shutil.ignore_patterns('Events', 'HTML', '*.tar.gz'))
        if any((private / s).is_symlink() for s in ro.SOURCES):
            sys.exit('expected local generator sources in the export')
        instrument(private)
    tmp = out / 'tmp'
    tmp.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MG7_MINT_AUDIT='1',
               TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE='1')
    for k in ('MG7_MC_DECISIONS', 'MG7_MC_DECISION_FILE', 'MG7_MC_BATCH_TRACE', 'MG7_MC_BATCH_PROFILE',
              'MG7_MC_REAL_ORACLE_PERIOD', 'MG7_MC_REAL_ORACLE_RECORD_ONLY'):
        env.pop(k, None)
    nice = ['nice', '-n', str(a.nice)]

    def build(proc):
        d = private / proc
        if (d / 'so_build.ok').exists():
            return
        dry = subprocess.run(['make', '-n', 'madevent_mintMC'], cwd=d, env=env, capture_output=True,
                             text=True, check=True).stdout
        for bad in ('CutTools', 'IREGI', 'cd ../../lib', 'cd ../lib'):
            if bad in dry:
                raise RuntimeError(f'{proc}: make would touch vendored or shared libraries ({bad})')
        with (d / 'so_build.log').open('w') as log:
            subprocess.run(nice + ['make', '-j1', 'madevent_mintMC'], cwd=d, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        (d / 'so_build.ok').write_text('ok\n')

    def generate(job):
        d = private / job
        if a.resume and (d / 'so_verified.txt').exists():
            return job, list(records(d / 'events.lhe'))
        for f in OUTPUTS:
            (d / f).unlink(missing_ok=True)
        with (d / 'so_run.log').open('w') as log:
            subprocess.run(nice + ['../madevent_mintMC'], cwd=d, env=env, input=(d / 'input_app.txt').read_text(),
                           stdout=log, stderr=subprocess.STDOUT, text=True, check=True)
        old, new = list(records(original / job / 'events.lhe')), list(records(d / 'events.lhe'))
        if len(old) != channels[job] or old != new:
            raise AssertionError(f'{job}: LHE events differ from the export')
        for f in AUDITS:
            if (original / job / f).read_bytes() != (d / f).read_bytes():
                raise AssertionError(f'{job}: {f} differs')
        (d / 'so_verified.txt').write_text(f'{len(new)} events identical, audits identical\n')
        print(job, len(new), 'events identical, audits identical', flush=True)
        return job, new

    procs = sorted({p.split('/')[0] for p in channels})
    with ThreadPoolExecutor(max_workers=max(1, min(a.jobs, len(procs)))) as w:
        list(w.map(build, procs))
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as w:
        res = dict(w.map(generate, sorted(channels, key=lambda c: -channels[c])))
    fp = hashlib.sha256(b''.join(h for j in channels for h in res[j])).hexdigest()
    (out / 'fingerprint.txt').write_text(fp + '\n')
    (out / 'channels.txt').write_text(''.join(f'{j} {channels[j]}\n' for j in channels))
    after = tree_digest(export)
    (out / 'export_digest_after.txt').write_text(after + '\n')
    same = after == (out / 'export_digest_before.txt').read_text().split()[0]
    print('event fingerprint', fp, '; export unchanged' if same else '; EXPORT CHANGED')
    if not same:
        sys.exit(1)


if __name__ == '__main__':
    main()
