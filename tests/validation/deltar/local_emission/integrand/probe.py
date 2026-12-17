#!/usr/bin/env python3
"""Replay fixed-alpha H production with a per-draw, covariance-preserving ledger."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

PIN = {
    "deltar_local.f": "338557099f907f80a03119fa75fbede74e67cbbeb5c3090ea6204bbccae37acb",
    "deltar_first.f90": "a7c402bdb69dabb0d13ecedbcf87533e0f97b6d5f637ce3da7780382741a79de",
    "mint_module.f90": "cb78ec7d553e94e3b3067aa73cb48048a612b4fee5a49bea275b52cd7a148324",
    "driver_mintMC.f": "9c7422978aa5bdd412aee99849c8018b9c0b1f1ecc2af51986768b39d156306f",
}
PROCEDURE = Path(__file__).with_name("moments.f")
SUBPROCESS = "P0_gg_x0_no_ta"
GROUP = "GF1.0"
X = """
               do a=1,na
                  i=leader(sec(a),f)
                  if (i.eq.0) cycle
                  ptcheck=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                  irbin=1+count(ptcheck.ge.drw_edges)
                  drw(irbin,1)=drw(irbin,1)+r(a)
                  drw(irbin,2)=drw(irbin,2)+fin(a)
               enddo
"""
F = """
                  ptcheck=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                  irbin=1+count(ptcheck.ge.drw_edges)
                  drw(irbin,4)=drw(irbin,4)+fin(a)
"""
Y = """
               i=leader(sec(a),p+naux)
               if (i.ne.0) then
                  ptcheck=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                  irbin=1+count(ptcheck.ge.drw_edges)
                  drw(irbin,3)=drw(irbin,3)+0.5d0*born(ib)*strength(a,p)
                  drw(irbin,5)=drw(irbin,5)+radiative(a,p)
                  drw(irbin,6)=drw(irbin,6)+0.5d0*h(a,p)
               endif
"""
DECLARE = """
      double precision,parameter :: drw_edges(8)=[10d0,20d0,30d0,50d0,75d0,100d0,150d0,200d0]
      double precision drw(9,7),ptcheck
      integer irbin
      common/drw_obs/drw
      drw=0d0
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(body, anchor, value):
    if body.count(anchor) != 1:
        raise ValueError("bad source anchor " + anchor)
    return body.replace(anchor, value)


def instrument(proc, *, pins=PIN, restored=False):
    for name, expected in pins.items():
        file = proc / name
        if file.is_symlink() or digest(file) != expected:
            raise ValueError(f"unexpected export at {file}")
    file = proc / "deltar_local.f"
    src = file.read_text()
    marker = "      if (icontr.eq.0) return"
    src = replace(src, marker, DECLARE + marker)
    marker = "! Integrate F in the native MINT measure."
    x_probe = X
    if restored:
        # The recovered ISR part enters the undressed first-order
        # complement at its original real kinematics, with both
        # no-emission factors set to unity.
        x_probe = replace(X, "+fin(a)", "+fin(a)+projected(a)")
    src = replace(src, marker, x_probe + marker)
    marker = "                  unwgt(row(a),i)=fin(a)"
    src = replace(src, marker, marker + F)
    marker = "               if (radiative(a,p).eq.0d0) cycle"
    src = replace(src, marker, Y + marker)
    marker = "         first_norms(1)=first_norms(1)+w0"
    src = replace(src, marker, "         drw(1,7)=drw(1,7)+w0\n" + marker)
    file.write_text(src + "\n" + PROCEDURE.read_text())
    file = proc / "driver_mintMC.f"
    mark = "         call fill_mint_function_NLOPS(f,n1body_wgt)\n         if(nonfinite_contribution)goto 900"
    file.write_text(replace(file.read_text(), mark, mark +
                            "\n         if(local_enabled.and.imode.eq.1)call drw_record(f(1),f(2))"))
    file = proc / "mint_module.f90"
    mark = "    call compute_fractional_uncertainty(efrac)"
    file.write_text(replace(file.read_text(), mark,
                            "    if (imode.eq.1) call drw_end(ntotcalls(1),vtot(1,0),vtot(2,0))\n" + mark))


def prepare(src, dest, seed, count, iterations, grid):
    if dest.exists() or dest.is_relative_to(src):
        raise ValueError("a fresh output directory outside the source export is required")
    proc = src / "SubProcesses" / SUBPROCESS
    if not proc.is_dir():
        raise ValueError("expected a gg -> H weak-coupling export")
    coupling = re.findall(r"^ +ALPHAS=([\d.]+)d0 ! fixed coupling test",
                          (src / "Source/alfas_functions.f").read_text(), re.M)
    if len(coupling) != 1:
        raise ValueError("fixed-coupling export required")
    level = next(k for k in range(1, 12) if abs(float(coupling[0]) - .118 * 2**-k) < 1e-13)
    card = (src / "Cards/run_card.dat").read_text()
    for key, val in [("deltar_running", "False"), ("deltar_mode", "3"), ("deltar_kernel", "1"),
                     ("deltar_pt0", "0.0"), ("deltar_sudakov_remnant", "True"),
                     ("deltar_run_hard", "False"), ("deltar_ordering", "0"), ("deltar_shared", "0.0")]:
        if not re.search(rf"^\s*{re.escape(val)}\s*=\s*{key}\s", card, re.M):
            raise ValueError("unexpected " + key)
    shutil.copytree(src, dest, symlinks=True,
                    ignore=shutil.ignore_patterns("Events", "HTML", "GF*", "RunWeb"))
    ch = dest / "SubProcesses" / SUBPROCESS
    gf = ch / GROUP
    gf.mkdir()
    for path in (proc / GROUP).iterdir():
        if path.is_symlink() and path.name != "randinit":
            (gf / path.name).symlink_to(path.readlink())
    (gf / "randinit").write_text(f"r={seed}\n")
    initial = grid or proc / GROUP
    for name in ["mint_grids", "grid.MC_integer"]:
        shutil.copyfile(initial / name, gf / name)
    lines = (proc / GROUP / "input_app.txt").read_text().splitlines()
    if lines[7].split()[0] != "1" or lines[8].split()[:3] != ["2", "2", "1"]:
        raise ValueError("need imode=1 with 221 folds")
    lines[:2] = [f"{count} {iterations}", "0.00000001"]
    (gf / "input_app.txt").write_text("\n".join(lines) + "\n")
    instrument(dest / "SubProcesses")
    meta = dict(seed=seed, level=level, points=count, iterations=iterations, export=src.name,
                sha256={**PIN, **{str(path.relative_to(dest)): digest(path) for path in
                         [gf / "mint_grids", gf / "grid.MC_integer", gf / "input_app.txt",
                          dest / "Cards/run_card.dat", dest / "Cards/param_card.dat",
                          dest / "Source/alfas_functions.f"]}})
    (dest / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    return ch, gf


def run(src, dest, seed, count, iterations, grid):
    ch, gf = prepare(src.resolve(), dest.resolve(), seed, count, iterations, grid)
    with (dest / "compile.log").open("w") as out:
        subprocess.run(["make", "-j1", "madevent_mintMC"], cwd=ch, stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    with (gf / "input_app.txt").open("r") as inp, (dest / "integrate.log").open("w") as out:
        subprocess.run(["../madevent_mintMC"], cwd=gf, stdin=inp, stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    if not (gf / "res_1").exists() and not (gf / "res_1.dat").exists():
        raise ValueError("integration incomplete")
    shutil.copyfile(gf / "integrands.dat", dest / "integrands.dat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--count", type=int, default=30000)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--grid", type=Path, help="optional matching step-0 GF1.0 directory")
    opt = parser.parse_args()
    run(opt.source, opt.dest, opt.seed, opt.count, opt.iterations, opt.grid)
