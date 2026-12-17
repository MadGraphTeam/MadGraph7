#!/usr/bin/env python3
"""Measure the first resolved coefficient on all channels of a restored export.

Use saved step-0 grids and fresh integration seeds. Derive the signed X, Y,
W, F covariance from complete MINT draws before unweighting. These controls
have zero Born transverse momentum and one real radiated parton.
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe
from restoration_replay import copy_channel, execute, sha

PIN = {
    "deltar_local.f": "aaf28a0391558f1d8324aca1b1060806953725214f72bad2c6b37bf39130496a",
    "deltar_first.f90": "0118b505f0e5c219341aef1428a2ff149418cca81634648f533d4ac4c0e52897",
    "mint_module.f90": "8b5397a190cab3bb5df3d01562c48bb65df85befc19256237da8130cb3ae88df",
    "driver_mintMC.f": probe.PIN["driver_mintMC.f"],
}
KINDS = {"dy": ("P0_ddx_emep", "P0_dxd_emep", "P0_uux_emep", "P0_uxu_emep"),
         "top": ("P0_gg_ttx", "P0_uux_ttx", "P0_uxu_ttx"),
         "higgs": ("P0_gg_x0_no_ta",)}


def check_inputs(src, proc, grid):
    if any((src/"SubProcesses"/name).is_symlink() for name in PIN):
        raise ValueError("external source")
    coup = (src/"Source/alfas_functions.f").read_text()
    val, = re.findall(r"^ +ALPHAS=([\d.]+)d0 ! fixed coupling test", coup, re.M)
    level, = (k for k in range(1, 12) if math.isclose(float(val), .118*2**-k, rel_tol=1.e-12))
    inc = (src/"Source/run_card.inc").read_text()
    required = dict(MODE=3, RUNNING=0, KERNEL=2, RUN_HARD=0, SUDAKOV_REMNANT=1,
                    SCREEN=1, DENSITY=1, ORDERING=2, PT0=2, RATIO=1.5, QCUT=1,
                    PROJECT=0, ISR_COVER=1, HF_GUARD=1, BORN_SCALES=0,
                    SHARED=0, ISR_RESTORE=1, ORDERED=0, FSR_PTMIN=0)
    if "DELTAR_EVOLUTION" in inc:
        required["EVOLUTION"] = 0
    for key, target in required.items():
        value, = re.findall(rf"^ +DELTAR_{key}\s*=\s*(\S+)", inc, re.M)
        if float(value.replace('.TRUE.', '1').replace('.FALSE.', '0').replace('D', 'E')) != target:
            raise ValueError(f"{key}={value} differs from {target}")
    groups = sorted(path.parent.relative_to(grid) for path in grid.glob("P*/GF*/input_app.txt"))
    if set(group.parent.name for group in groups) != set(KINDS[proc]):
        raise ValueError(f"wrong Born subprocesses for {proc}: {groups}")
    step1 = {path.parent.relative_to(src/"SubProcesses")
             for path in (src/"SubProcesses").glob("P*/GF*/res.dat") if '_' not in path.parent.name}
    if set(groups) != step1:
        raise ValueError("training grids differ from generation channels")
    return level, groups


def run(src, grid, proc, out, seed, points, iterations, *, prepare=None):
    src, grid, out = (p.resolve() for p in (src, grid, out))
    if (out.exists() or out.is_relative_to(src) or out.is_relative_to(grid)
            or points < 100 or iterations < 2 or seed <= 0):
        raise ValueError("fresh output and positive, independent integration required")
    level, groups = check_inputs(src, proc, grid)
    meta = dict(process=proc, source=src.name, level=level, seed=seed, points=points,
                iterations=iterations, pins=PIN, procedure=sha(probe.PROCEDURE),
                input_card=sha(src/"Source/run_card.inc"), channels=[])
    out.mkdir(parents=True)
    dst = out/"copy"
    copy_channel(src, grid, dst, groups[0])
    sp = dst/"SubProcesses"
    if prepare is None:
        probe.instrument(sp, pins=PIN, restored=True)
    else:
        # Alternative measurements must identify their own sources and
        # observable layout. Keep the original archive reader fail-closed.
        meta['pins'] = prepare(dst, level)
        if not meta['pins'] or meta['pins'] == PIN:
            raise ValueError("missing distinct measurement identifier")
    for i, ch in enumerate(groups):
        gf = sp/ch
        if i:
            gf.mkdir()
            for item in (src/"SubProcesses"/ch).iterdir():
                if item.is_symlink() and item.name != "randinit":
                    target = gf/item.name
                    target.symlink_to(item.readlink())
                    if not target.resolve().is_relative_to(dst):
                        raise ValueError(f"external channel link: {target}")
            for name in ("mint_grids", "grid.MC_integer"):
                shutil.copyfile(grid/ch/name, gf/name)
        if not (gf.parent/"madevent_mintMC").exists():
            execute(gf.parent, ["make", "-j1", "madevent_mintMC"], "rebuild.log")
        lines = (grid/ch/"input_app.txt").read_text().splitlines()
        if lines[7].split()[0] != '0' or not re.fullmatch(r"P\w+/GF\d+\.\d+", str(ch)):
            raise ValueError("expected untouched training channel")
        lines[:2] = [f"{points} {iterations}", "0.00000001"]
        lines[7:9] = ["1", "2 2 1"]
        (gf/"randinit").write_text(f"r={seed+i}\n")
        execute(gf, ["../madevent_mintMC"], "step1.log", "\n".join(lines)+"\n")
        raw = gf/"integrands.dat"
        if len(raw.read_text().splitlines()) != 66 * iterations:
            raise ValueError(f"{ch}: incomplete sample")
        archive = out/f"c{i}.dat.gz"
        archive.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
        meta["channels"].append(dict(name=str(ch), seed=seed+i,
            data=archive.name, digest=sha(archive), grid=sha(grid/ch/"mint_grids"),
            integer=sha(grid/ch/"grid.MC_integer")))
        print(src.name, ch, (gf/"res.dat").read_text().split()[:4], flush=True)
    (out/"run.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("grid", type=Path)
    ap.add_argument("process", choices=KINDS)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--points", type=int, default=6000)
    ap.add_argument("--iterations", type=int, default=3)
    a = ap.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    run(a.source, a.grid, a.process, a.out, a.seed, a.points, a.iterations)
