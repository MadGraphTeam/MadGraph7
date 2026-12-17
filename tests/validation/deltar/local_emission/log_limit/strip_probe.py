#!/usr/bin/env python3
"""Measure angular losses at 13 TeV using one physical QCD sample per process.

Run in a new directory. Only the positive Born projection of the audited
Sudakov probe writes events. Additional fields on each MK line record
the angular coordinate, the longitudinal fraction and the intensity
without the upper bound on the positive native counterterm.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SUD = HERE.parent / "sudakov"
sys.path.insert(0, str(SUD))
import patch_probe as patch
import run_mg


def instrument(src):
    def change(a, b):
        nonlocal src
        src = patch.once(src, a, b, "angular probe")
    change("      public probe_write", """      double precision,allocatable :: probe_coord(:,:),probe_raw(:,:,:,:)
      public probe_write""")
    change("      probe_k=0d0", """      if (allocated(probe_coord)) deallocate(probe_coord,probe_raw)
      allocate(probe_coord(2,max(1,ny)))
      allocate(probe_raw,mold=probe_k)
      probe_coord=0d0
      probe_raw=0d0
      probe_k=0d0""")
    # The additional evaluation only touches scratch arrays after the
    # normal call. Per-site normalisation and the sum over flavours matter.
    lo = src.index("                  call split_real(flat,r(lo:hi),m(lo:hi),res(lo:hi),q0,\n"
                   "     $                 hard,deltar_ratio,fac(lo:hi),gv,")
    hi = src.index("               enddo\n               probe_k(", lo)
    alternative = patch.once(src[lo:hi], "k(lo:hi),y(lo:hi),fin(lo:hi),deltar_kernel,",
                             "probe_raw(v,lo:hi,p,ib),y(lo:hi),fin(lo:hi),2,", "positive kernel")
    insert = """                  if (leg.le.nincoming) then
                     probe_coord(1,p)=plaw%angle_min+(1d0-plaw%angle_min)*sites(2,f)**2
                     probe_coord(2,p)=exp(-plaw%beam_log*(plaw%xi_min+(1d0-plaw%xi_min)*sites(1,f)**2))
                  endif
"""
    src = src[:hi]+insert+alternative+src[hi:]
    change("                  if (probe_k(v,a,p,ib).eq.0d0) cycle",
           """                  if (probe_k(v,a,p,ib).eq.0d0) then
                     if (probe_raw(v,a,p,ib).ne.0d0) error stop 'strip: inconsistent support'
                     cycle
                  endif""")
    change("i0,3(1x,es23.15e3))')\n     $                 'MK'", "i0,6(1x,es23.15e3))')\n     $                 'MK'")
    change("     $                 probe_g(v,p)\n",
           "     $                 probe_g(v,p),probe_coord(:,p),probe_raw(v,a,p,ib)\n")
    if max(map(len, src.splitlines())) > 132:
        raise ValueError("fixed-format Fortran line too long")
    return src


def launch(root, proc, events, seed, model):
    root = root.resolve()
    export = root / "procs" / proc
    if not Path("bin/madgraph").is_file() or export.exists():
        raise ValueError("use the MG root and a fresh private export")
    if (proc == "higgs") != (model is not None):
        raise ValueError("supply the EFT model for Higgs only")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [sys.executable, "-I", HERE.parent/"generate.py", export, proc,
           "--prepare-only", "--mode", "3", "--ordering", "1", "--jobs", "2",
           "--isr-cover", "--seed", str(seed), "--events", str(events)]
    if model:
        cmd += ["--model", model]
    subprocess.run(cmd, check=True)
    sys.argv = ["patch_probe", str(export)]
    patch.main()
    target = export / "SubProcesses" / "deltar_local.f"
    target.write_text(instrument(target.read_text()))
    run_mg.PER[proc] = [s.replace("deltar_ordering 0", "deltar_ordering 1")
                        for s in run_mg.PER[proc]] + ["set run_card deltar_isr_cover True"]
    sys.argv = ["run_mg", str(root), proc, "probe", str(events), str(seed)]
    run_mg.main()
    base = root / "data" / (proc+"_probe")
    base.with_suffix(".json").write_text(json.dumps(dict(process=proc, n=events, seed=seed,
                                                       isr_cover=True), indent=2)+"\n")
    subprocess.run([sys.executable, "-I", SUD/"parse_probe.py", base, "2"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("proc", choices=sorted(run_mg.PER))
    p.add_argument("--events", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    launch(a.root, a.proc, a.events, a.seed, a.model)
