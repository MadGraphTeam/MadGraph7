#!/usr/bin/env python3
"""Generate Born-only probe events with an instrumented private export.

Usage: python3 run_mg.py <work> <proc> <run_name> <nevents> [seed]

<proc> in dy, higgs, top, jet (directories <work>/procs/<proc>, patched with
patch_probe.py).  Uses the export's OWN bin/aMCatNLO with two cores and single
threaded BLAS/OpenMP. The probe uses the unfolded card (folded for jets).
For top use
deltar_ordering = 1, so that the DRAWN massive-leg proposal has the larger
(ordering-1) support; the ordering-0 variant is evaluated on its own
(smaller) support of the same sites (checked in the Fortran probe).
"""
import os
import subprocess
import sys
from pathlib import Path

COMMON = """set run_card ebeam1 6500
set run_card ebeam2 6500
set run_card pdlabel nn23nlo
set run_card parton_shower PYTHIA8
set run_card mcatnlo_delta True
set run_card ickkw 0
set run_card reweight_scale False
set run_card reweight_pdf False
set run_card born_spreading False
set run_card deltar_mode 3
set run_card deltar_strength 1
set run_card deltar_cap 0
set run_card deltar_trials 1
set run_card deltar_damping True
set run_card deltar_guard True
set run_card deltar_profile 0
set run_card deltar_qfactor 1.0
set run_card deltar_qcut 1.0
set run_card deltar_ratio 1.5
set run_card deltar_density 1.0
set run_card deltar_kernel 1
set run_card deltar_sudakov_remnant True
set run_card deltar_run_hard False
set run_card deltar_screen 1
set run_card deltar_pt0 0.0
set run_card deltar_project False
set run_card deltar_dipoles True
set run_card deltar_pdf True
set run_card deltar_running True"""

PER = {
    'dy': ['set run_card folding 1 1 1', 'set run_card mll_sf 60',
           'set run_card deltar_ordering 0'],
    'higgs': ['set run_card folding 1 1 1', 'set run_card deltar_ordering 0'],
    'top': ['set run_card folding 1 1 1', 'set run_card deltar_ordering 1'],
    'jet': ['set run_card folding 2 2 1', 'set run_card mll_sf 60', 'set run_card ptj 30',
            'set run_card deltar_ordering 0', 'set run_card deltar_shared 0.0',
            'set run_card deltar_ordered False', 'set run_card deltar_fsr_ptmin 0.0'],
}
SEED = {'dy': 61001, 'higgs': 61002, 'top': 61003, 'jet': 61004}


def main():
    root = Path(sys.argv[1]).resolve()
    proc, name, nev = sys.argv[2], sys.argv[3], int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else SEED[proc]
    out = root / 'procs' / proc
    if not name.isalnum() or nev < 1 or (out / 'Events' / name).exists():
        raise SystemExit('expected a new run with a simple label')
    if not (out / 'SubProcesses/deltar_local.f.orig_probe').is_file():
        raise SystemExit('run patch_probe.py on a fresh private export first')
    if any((out / 'SubProcesses').rglob('drprobe_*.dat')):
        raise SystemExit('found probe records from a previous run')
    njob = max(200, min(4000, nev // 4))
    lines = ['set run_mode 2 --no_save', 'set nb_core 2 --no_save',
             'launch -n %s' % name, 'order=NLO', 'fixed_order=OFF', 'shower=OFF',
             'madspin=OFF', 'reweight=OFF', 'done',
             'set run_card nevents %d' % nev, 'set run_card iseed %d' % seed,
             'set run_card nevt_job %d' % njob] + COMMON.splitlines() + PER[proc] + ['done']
    card = root / 'logs' / ('%s_%s.cmd' % (proc, name))
    card.parent.mkdir(exist_ok=True)
    card.write_text('\n'.join(lines) + '\n')
    env = dict(os.environ)
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[k] = '1'
    log = card.with_suffix('.log')
    with log.open('w') as f:
        r = subprocess.run(['nice', '-n', '18', 'python3', str(out / 'bin' / 'aMCatNLO'), str(card)],
                           cwd=out, stdout=f, stderr=subprocess.STDOUT, env=env)
    ev = out / 'Events' / name / 'events.lhe.gz'
    print(proc, name, 'rc', r.returncode, 'events', ev.exists(), log)
    if r.returncode or not ev.exists():
        raise SystemExit(1)
    import gzip
    import shutil
    dest = root / 'data' / (proc + '_' + name)
    dest.parent.mkdir(exist_ok=True)
    rows = sorted((out / 'SubProcesses').rglob('drprobe_*.dat'))
    if not rows:
        raise SystemExit('no records found, check the probe build')
    with gzip.open(dest.with_suffix('.drp.gz'), 'xb') as all_rows:
        for row in rows:
            with row.open('rb') as part:
                shutil.copyfileobj(part, all_rows)
    with ev.open('rb') as stream, dest.with_suffix('.lhe.gz').open('xb') as target:
        shutil.copyfileobj(stream, target)


if __name__ == '__main__':
    main()
