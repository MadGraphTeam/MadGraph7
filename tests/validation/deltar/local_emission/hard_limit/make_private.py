#!/usr/bin/env python3
"""Instrument a PRIVATE copy of an MG7 mode-0 (MC@NLO-Delta) export with hl_probe.

usage: make_private.py COPY_DIR [--build]

COPY_DIR must be a fresh `cp -a` of a generated export (e.g. runs/top_d4).
Only these private files are changed (exact, unique-anchor replacements;
any mismatch aborts):
  montecarlocounter.f  compute_delta: probne**lambda  -> call hl_delta(probne)
  fks_singular.f       prepare_native_NLOPS_weights: reset the zero tag
                       add_wgt: tag every new line with its history's tag
                       compute_nbody_noborn: optional skip (HL_NOVIRT=1)
  driver_mintMC.f      after fill_mint_function_NLOPS: call hl_point(f(2))
  mint_module.f90      before update_accumulated_results: hl_end_iter
  P*/makefile          link hl_probe.o into madevent_mintMC
The physics code paths are otherwise untouched; HL_PROBNE=native reproduces
the original export (checked by the C runs against the level-4 LHE, see checks.csv).
"""
import argparse, hashlib, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

PATCHES = {
    'montecarlocounter.f': [(
        "      probne = wgt_sudakov\n      if (probne.gt.0d0.and.probne.lt.1d0)\n"
        "     $   probne=probne**0.062500000d0\n",
        "      probne = wgt_sudakov\n      call hl_delta(probne)\n")],
    'fks_singular.f': [
        ("      probne=1d0\n      gfactsf=1d0\n      gfactcl=1d0\n      gfactazi=0d0\n",
         "      probne=1d0\n      call hl_reset_zero()\n      gfactsf=1d0\n      gfactcl=1d0\n      gfactazi=0d0\n"),
        ("      itype(icontr)=type\n",
         "      itype(icontr)=type\n      call hl_note(icontr)\n"),
        ("      integer iamp_test\n",
         "      integer iamp_test\n      logical hl_skipvirt\n      external hl_skipvirt\n"),
        ("      if (f_nb.eq.0d0) goto 9909\n",
         "      if (hl_skipvirt()) goto 9909\n      if (f_nb.eq.0d0) goto 9909\n"),
    ],
    'driver_mintMC.f': [(
        "         call fill_mint_function_NLOPS(f,n1body_wgt)\n"
        "         if(nonfinite_contribution)goto 900\n",
        "         call fill_mint_function_NLOPS(f,n1body_wgt)\n"
        "         if(nonfinite_contribution)goto 900\n         call hl_point(f(2))\n")],
}


def patch(path, pairs):
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f'{path}: anchor found {text.count(old)} times:\n{old}')
        text = text.replace(old, new)
    path.write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('copy', type=Path)
    ap.add_argument('--build', action='store_true')
    a = ap.parse_args()
    d = a.copy.resolve()
    if 'runs' in d.parts or 'MadGraph7' in d.parts:
        sys.exit('refusing to instrument a shared export or the MG7 tree')
    sub = d / 'SubProcesses'
    if (sub / 'hl_probe.f90').exists():
        sys.exit('already instrumented')
    if 'probne**0.062500000d0' not in (sub / 'montecarlocounter.f').read_text():
        sys.exit('expected a level-4 weak-limit export (probne**0.0625)')
    for name, pairs in PATCHES.items():
        p = sub / name
        if p.is_symlink():
            sys.exit(f'{p} is a symlink')
        patch(p, pairs)
    mm = sub / 'mint_module.f90'
    t = mm.read_text()
    old = '       call update_accumulated_results\n'
    if t.count(old) != 2:
        sys.exit('mint_module anchor')
    mm.write_text(t.replace(old, '       call hl_end_iter(kpoint_iter,ncalls)\n' + old))
    shutil.copy(HERE / 'hl_probe.f90', sub / 'hl_probe.f90')
    pdirs = sorted(sub.glob('P*_*'))
    for pd in pdirs:
        os.symlink('../hl_probe.f90', pd / 'hl_probe.f90')
    # P*/makefile are symlinks to the shared private SubProcesses/makefile_fks_dir
    for mk in sorted({(pd / 'makefile').resolve() for pd in pdirs}):
        if sub not in mk.parents:
            sys.exit(f'{mk} outside the private copy')
        t = mk.read_text()
        old = 'MINTMC= $(RUN) native_mc_point.o'
        if t.count(old) != 1:
            sys.exit(f'{mk}: MINTMC anchor')
        mk.write_text(t.replace(old, 'MINTMC= $(RUN) hl_probe.o native_mc_point.o'))
    (d / 'HL_PROVENANCE.txt').write_text(
        'hl_probe.f90 sha256 ' + hashlib.sha256((HERE / 'hl_probe.f90').read_bytes()).hexdigest() + '\n')
    if a.build:
        for pd in pdirs:
            r = subprocess.run(['make', 'madevent_mintMC'], cwd=pd, capture_output=True, text=True)
            (pd / 'hl_build.log').write_text(r.stdout + r.stderr)
            print(pd.name, 'build', 'OK' if r.returncode == 0 else 'FAILED')
            if r.returncode:
                sys.exit(1)


if __name__ == '__main__':
    main()
