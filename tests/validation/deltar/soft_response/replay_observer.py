#!/usr/bin/env python3
"""Record every step-2 MINT trial of a scalar export with the read-only observer.

Copies EXPORT to OUT/replay, inserts soft_obs.f (no random numbers, no physics
state written) and regenerates every job. Each job must write LHE records
identical to the export, and the generator's own mint_audit.dat/row_audit.dat
must be byte-identical. Output: OUT/channels.txt, OUT/fingerprint.txt and
OUT/replay/SubProcesses/<job>/so_{calls,rows,trials,events}.dat, the input of
run_soft_response.py --recorded OUT.

  python -I replay_observer.py EXPORT OUT [--jobs 4] [--only P0_uux_ttx/GF1.0]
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
sys.path.insert(0, str(HERE.parent))
from analyse_histories import records    # noqa: E402
from trace_signs import insert_once       # noqa: E402

SOURCES = ('driver_mintMC.f', 'deltar_mint.f', 'fks_singular.f', 'mint_module.f90')


def instrument(private):
    p = private / 'deltar_mint.f'
    p.write_text((HERE / 'soft_obs.f').read_text() + '\n' + p.read_text())
    p = private / 'fks_singular.f'
    t = insert_once(p.read_text(), '      do iconnect=1,n_connect\n'
                    '         if (all(amp_split_xmcxsec(:,iconnect).eq.0d0)) cycle',
                    '      call so_mc_begin_hook()', before=True)
    t = insert_once(t, '            call add_wgt(13,orders,-wgt1,0d0,0d0)\n         enddo\n      enddo',
                    '      call so_mc_end_hook(p,p_born,xi,y,i_fks,j_fks)')
    p.write_text(t)
    p = private / 'driver_mintMC.f'
    t = insert_once(p.read_text(), '         call fill_mint_function_NLOPS(f,n1body_wgt)\n'
                    '         if(nonfinite_contribution)goto 900',
                    '         call so_capture_hook()', before=True)
    t = insert_once(t, '               call select_native_event(event_weight,x,weight)',
                    '               call so_event_hook()')
    p.write_text(t)
    p = private / 'mint_module.f90'
    t = insert_once(p.read_text(),
                    '       call compute_integrand(fun,x,vol)\n       call increase_gen_counters_middle(vn)',
                    '       call so_begin_hook()', before=True)
    t = insert_once(t, '       bound=upper_bound\n       call check_upper_bound(vn,found_point)',
                    '       call so_trial_hook(vn,bound,f(1),found_point)')
    p.write_text(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('export', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--nice', type=int, default=16)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    export, out = a.export.resolve(), a.out.resolve()
    if out.exists():
        sys.exit(f'{out} exists: fresh destination required')
    original = export / 'SubProcesses'
    channels = {Path(l.split()[0]).parent: int(l.split()[1])
                for l in (original / 'nevents_unweighted').read_text().splitlines() if int(l.split()[1])}
    if a.only:
        channels = {k: v for k, v in channels.items() if str(k) in a.only}
    private = out / 'replay' / 'SubProcesses'
    out.mkdir(parents=True)
    shutil.copytree(export, out / 'replay', symlinks=True, ignore=shutil.ignore_patterns('Events', 'HTML'))
    if any((private / s).is_symlink() for s in SOURCES):
        sys.exit('expected local generator sources in the export')
    instrument(private)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MG7_MINT_AUDIT='1')
    for k in ('MG7_MC_DECISIONS', 'MG7_MC_DECISION_FILE', 'MG7_MC_BATCH_TRACE', 'MG7_MC_BATCH_PROFILE',
              'MG7_MC_REAL_ORACLE_PERIOD', 'MG7_MC_REAL_ORACLE_RECORD_ONLY'):
        env.pop(k, None)
    nice = ['nice', '-n', str(a.nice)]

    def build(proc):
        with (private / proc / 'so_build.log').open('w') as log:
            subprocess.run(nice + ['make', '-j1', 'madevent_mintMC'], cwd=private / proc, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def generate(job):
        d = private / job
        for f in ('events.lhe', 'so_calls.dat', 'so_rows.dat', 'so_trials.dat', 'so_events.dat',
                  'so_debug.dat', 'mint_audit.dat', 'row_audit.dat'):
            (d / f).unlink(missing_ok=True)
        with (d / 'so_run.log').open('w') as log:
            subprocess.run(nice + ['../madevent_mintMC'], cwd=d, env=env, input=(d / 'input_app.txt').read_text(),
                           stdout=log, stderr=subprocess.STDOUT, text=True, check=True)
        old, new = list(records(original / job / 'events.lhe')), list(records(d / 'events.lhe'))
        if len(old) != channels[job] or old != new:
            raise AssertionError(f'{job}: LHE events differ from the export')
        for f in ('mint_audit.dat', 'row_audit.dat'):
            if (original / job / f).read_bytes() != (d / f).read_bytes():
                raise AssertionError(f'{job}: {f} differs')
        print(job, len(new), 'events identical, audits identical', flush=True)
        return job, new

    procs = sorted({p.parent for p in channels})
    with ThreadPoolExecutor(max_workers=min(a.jobs, 4, len(procs))) as w:
        list(w.map(build, procs))
    with ThreadPoolExecutor(max_workers=min(a.jobs, 4)) as w:
        res = dict(w.map(generate, sorted(channels, key=lambda c: -channels[c])))
    fp = hashlib.sha256(b''.join(h for j in channels for h in res[j])).hexdigest()
    (out / 'fingerprint.txt').write_text(fp + '\n')
    (out / 'channels.txt').write_text(''.join(f'{j} {channels[j]}\n' for j in channels))
    print('event fingerprint', fp)


if __name__ == '__main__':
    main()
