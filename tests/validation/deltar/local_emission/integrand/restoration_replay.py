#!/usr/bin/env python3
"""Compare the native ISR restoration to the original instrument on identical draws.

Start at the *training* grids. Each binary builds its own envelope and then
writes the requested events, with no edits to the recorded grid settings.
Only private copies are built. Input exports and grids are read-only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

FILES = ("Source/run.inc", "Source/setrun.f", "SubProcesses/deltar_local.f",
         "SubProcesses/deltar_first.f90", "SubProcesses/mint_module.f90",
         "SubProcesses/deltar_shower.cc", "SubProcesses/deltar_off.f90",
         "SubProcesses/makefile_fks_dir")
TEMPLATE = Path(__file__).resolve().parents[5] / "Template/NLO"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(folder, cmd, log, inp=None):
    with (folder/log).open("w") as out:
        subprocess.run(cmd, input=inp, stdout=out, stderr=subprocess.STDOUT,
                       cwd=folder, text=True, check=True)


def copy_channel(src, seed_grid, dest, group):
    shutil.copytree(src, dest, symlinks=True,
                    ignore=shutil.ignore_patterns("Events", "HTML", "GF*", "RunWeb", "madevent_mintMC"))
    gf = dest/"SubProcesses"/group
    gf.mkdir()
    for f in (src/"SubProcesses"/group).iterdir():
        if f.is_symlink() and f.name != "randinit":
            (gf/f.name).symlink_to(f.readlink())
    for name in ("mint_grids", "grid.MC_integer"):
        shutil.copyfile(seed_grid/group/name, gf/name)
    for folder in (dest/"Source", dest/"lib", gf.parent.parent, gf.parent, gf):
        for f in folder.iterdir():
            if f.is_symlink() and not f.resolve().is_relative_to(dest):
                if folder != dest/"lib" or f.name not in ("mpmodule.mod", "libiregi.a", "libcts.a"):
                    raise ValueError(f"external link in private copy: {f}")
                vendor = f.resolve(strict=True)
                f.unlink()
                shutil.copyfile(vendor, f)
    for f in FILES+("Source/run_card.inc",):
        if (dest/f).is_symlink():
            raise ValueError(f"expected regular file: {f}")
    return gf


def generate(a, current):
    d = a.out/("native" if current else "control")
    gf = copy_channel(a.src, a.grid, d, a.group)
    inc = d/"Source/run_card.inc"
    code = inc.read_text()
    if "DELTAR_ISR_RESTORE" in code or "DELTAR_ISR_COVER" not in code:
        raise ValueError("use a schema 5 export")
    restored = (d/"recovery.json").is_file()
    if restored:
        prev = json.loads((d/"recovery.json").read_text())
        if prev["restored"] != sha(d/"SubProcesses/deltar_local.f"):
            raise ValueError("the restoration control changed")
    elif "call recover_double(" in (d/"SubProcesses/deltar_local.f").read_text():
        raise ValueError("missing recovery record")
    if current:
        for name in FILES:
            shutil.copyfile(TEMPLATE/name, d/name)
        if restored:
            if code.count("DELTAR_PROJECT = .TRUE.") != 1:
                raise ValueError("expected smooth projection in the instrumented sample")
            code = code.replace("DELTAR_PROJECT = .TRUE.", "DELTAR_PROJECT = .FALSE.")
            code += "\n      DELTAR_ISR_RESTORE = .TRUE.\n"
        # No new lines at all in the switch-off check. Exercise setrun.f.
        inc.write_text(code)
        execute(d/"Source", ["make", "-j1", "../lib/libgeneric.a"], "rebuild.log")
    execute(gf.parent, ["make", "-j1", "madevent_mintMC"], "rebuild.log")
    lines = (a.grid/a.group/"input_app.txt").read_text().splitlines()
    if lines[7].split()[0] != "0" or lines[8].split()[:3] != ["1", "1", "1"]:
        raise ValueError("expected unmodified training inputs")
    lines[:2] = [f"{a.points} 2", "0.00000001"]
    lines[7:9] = ["1", "2 2 1"]
    cmd = ["../madevent_mintMC"]
    (gf/"randinit").write_text(f"r={a.seed}\n")
    execute(gf, cmd, "step1.log", "\n".join(lines)+"\n")
    envelope = (gf/"mint_grids").read_text().splitlines()
    marker, = [r.split()[2:] for r in envelope if r.startswith("IDE 18 ")]
    if marker[0] != ("8" if current else "5"):
        raise ValueError("unexpected grid schema")
    if current and marker[31:] != [str(int(restored)), "0", "0", "0", "0"]:
        raise ValueError("wrong native settings")
    stats = (gf/"res.dat").read_text().split()
    lines[7] = "2"
    lines += [f"0 {a.events}", f"{a.events} {' '.join(stats[:4])}", "1",
              f"0 {' '.join(stats[:4])}"]
    (gf/"randinit").write_text(f"r={a.seed+1}\n")
    execute(gf, cmd, "step2.log", "\n".join(lines)+"\n")
    if len(re.findall(r"(?m)^\s*<event>", (gf/"events.lhe").read_text())) != a.events:
        raise ValueError("not all events were generated")
    files = {k: sha(gf/k) for k in ("events.lhe", "mint_audit.dat")}
    # Field 21 also monitors the scale-local empty debit in the new build.
    # This diagnostic is the only permitted change in the 21 norms.
    rec = [r.split() for r in (gf/"first_audit.dat").read_text().splitlines()]
    if not rec or any(len(r) != 25 for r in rec):
        raise ValueError("incomplete class audit")
    if not restored or not current:
        if any(float(r[-1]) != 0. for r in rec):
            raise ValueError("control has an ordered debit")
    files["first_audit"] = hashlib.sha256("\n".join(" ".join(r[:-1]) for r in rec).encode()).hexdigest()
    files["grid"] = hashlib.sha256("\n".join(r for r in envelope if not r.startswith("IDE 18 ")).encode()).hexdigest()
    return dict(restored=restored, files=files, points=int(stats[4])*int(stats[5]), integral=stats[:4], trials=len(rec),
                marker=marker, source={n: sha(d/n) for n in FILES}, include=sha(inc))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("grid", type=Path, help="path to the training SubProcesses tree")
    ap.add_argument("group", help="one relative channel directory, including GF")
    ap.add_argument("out", type=Path)
    ap.add_argument("--points", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=300471)
    ap.add_argument("--events", type=int, default=300)
    a = ap.parse_args()
    a.src, a.grid, a.out = [p.resolve() for p in (a.src, a.grid, a.out)]
    if (a.out.exists() or a.out.is_relative_to(a.src) or a.out.is_relative_to(a.grid)
            or not re.fullmatch(r"P\w+/GF\d+\.\d+", a.group)):
        raise ValueError("provide a fresh output directory and a single channel")
    a.out.mkdir(parents=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MG7_MINT_AUDIT="1")
    a0, a1 = generate(a, False), generate(a, True)
    diff = [key for key in ("points", "integral", "trials") if a0[key] != a1[key]]
    diff += [key for key in a0["files"] if a0["files"][key] != a1["files"][key]]
    result = dict(export=a.src.name, channel=a.group, events=a.events, seed=a.seed,
                  grid=sha(a.grid/a.group/"mint_grids"), control=a0, native=a1, differences=diff)
    (a.out/"comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    if diff:
        raise ValueError(f"replay mismatch in {diff}")
    print(a.src.name, a.group, a.events, "events and", a1["trials"], "trials match")


if __name__ == "__main__":
    main()
