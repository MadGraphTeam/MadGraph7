#!/usr/bin/env python3
"""Reintegrate one private channel at ordering 1 and 2 from one step-0 grid.

The two builds share no adapted grids or event files. Only the three edited
Fortran sources are overlaid on a mode-3 export with v4 grid support.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mass_replay

SOURCES = ("deltar_first.f90", "deltar_local.f", "mint_module.f90")
TEMPLATE = HERE.parents[4] / "Template/NLO/SubProcesses"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(export, step0, channel, scratch, order, seed, points, events):
    """Reuse initialized channel links and settings in a new private directory."""
    src = export / "SubProcesses" / channel
    split = src.with_name(src.name + "_1")
    if not (split / "input_app.txt").is_file() or channel.count("/") != 1:
        raise ValueError("need a channel with a split generation job")
    dst = scratch / f"order{order}"
    if dst.exists() or dst.is_relative_to(export):
        raise ValueError("need a fresh scratch path outside the export")
    shutil.copytree(export, dst, symlinks=True,
                    ignore=shutil.ignore_patterns("GF*", "Events", "HTML", "RunWeb"))
    proc = dst / "SubProcesses"
    ch = proc / channel
    job = ch.parent
    for p in (*[proc / f for f in (*SOURCES, "write_event.f")], dst / "Source/run_card.inc"):
        if p.is_symlink() or not p.resolve().is_relative_to(dst):
            raise ValueError(f"unsafe link {p}")
    for name in SOURCES:
        shutil.copyfile(TEMPLATE / name, proc / name)
    incl = dst / "Source/run_card.inc"
    original = incl.read_text()
    if not re.search(r"(?im)^\s*DELTAR_SHARED\s*=", original):
        raise ValueError("need a v4 export")
    edited, n = re.subn(r"(?im)^([ \t]*DELTAR_ORDERING\s*=\s*)1\b", rf"\g<1>{order}", original)
    if n != 1:
        raise ValueError("expected an evolution-ordered source channel")
    incl.write_text(edited)
    mass_replay.instrument(proc / "write_event.f")
    ch.mkdir()
    for p in src.iterdir():
        if p.is_symlink() and p.name not in ("randinit", "mint_grids", "grid.MC_integer"):
            target = ch / p.name
            target.symlink_to(p.readlink())
            if not target.resolve().is_relative_to(dst):
                raise ValueError(f"external channel link {target}")
    (ch / "randinit").write_text(f"r={seed}\n")
    grid = step0 / "SubProcesses" / channel
    for name in ["mint_grids", "grid.MC_integer"]:
        shutil.copyfile(grid / name, ch / name)
    if re.search(r"(?m)^\s*IDE\s+18\s", (ch / "mint_grids").read_text()):
        raise ValueError("expected a step-0 grid")
    meta = dict(export=export.name, channel=channel, seed=seed, order=order, events=events,
                points=points, sha256={str(p.relative_to(dst)): digest(p) for p in
                [incl, *[proc / f for f in SOURCES], ch / "mint_grids", ch / "grid.MC_integer",
                 dst / "Cards/param_card.dat"]})
    (dst / "rebuild.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (dst / "compile.log").open("w") as out:
        for path, target in [(dst / "Source", "../lib/libgeneric.a"), (job, "madevent_mintMC")]:
            subprocess.run(["make", "-j1", target], cwd=path,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
    for mode, old, log in ((1, src, "integration"), (2, split, "generation")):
        lines = (old / "input_app.txt").read_text().splitlines()
        if int(lines[7].split()[0]) != mode:
            raise ValueError(f"wrong imode in {old}")
        if mode == 1:
            lines[:2] = [f"{points} 2", "0.00000001"]
        else:
            lines[11] = f"{lines[11].split()[0]} {events}"
        data = "\n".join(lines) + "\n"
        (dst / f"{log}.input").write_text(data)
        (ch / "input_app.txt").write_text(data)
        with (dst / f"{log}.log").open("w") as out:
            subprocess.run(["../madevent_mintMC"], cwd=ch,
                           env={**os.environ, "MG7_MINT_AUDIT": "1"}, input=data,
                           text=True, stdout=out, stderr=subprocess.STDOUT, check=True)
        result = ch / ("res_1" if mode == 1 else "scale_after.dat")
        if not result.is_file() or not result.stat().st_size:
            raise ValueError(f"missing {result}, see {log}.log")
        print(export.name, order, log, flush=True)
    return ch


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("step0", type=Path)
    p.add_argument("channel")
    p.add_argument("scratch", type=Path)
    p.add_argument("--events", type=int, default=500)
    p.add_argument("--points", type=int, default=3000)
    p.add_argument("--seed", type=int, default=531701)
    a = p.parse_args()
    for value in (1, 2):
        run(a.export.resolve(), a.step0.resolve(), a.channel, a.scratch.resolve(),
            value, a.seed, a.points, a.events)
