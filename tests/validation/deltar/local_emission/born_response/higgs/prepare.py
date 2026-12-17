#!/usr/bin/env python3
"""Make fresh HEFT checks with the same input card as the level-4 reference."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def change(text, a, b):
    if text.count(a) != 1:
        raise ValueError("failed to locate " + a)
    return text.replace(a, b)


def copy(src, dest):
    if dest.is_relative_to(src) or dest.exists():
        raise ValueError("choose a fresh destination outside the original export")
    shutil.copytree(src, dest, symlinks=True, ignore=shutil.ignore_patterns(
        "GF*", "Events", "HTML", "RunWeb", "amcatnlo.tar.gz"))
    for name in ("Events", "HTML"):
        (dest / name).mkdir()
    for name in ("Source/alfas_functions.f", "SubProcesses/montecarlocounter.f",
                 "Cards/FKS_params.dat"):
        if (dest/name).resolve() != dest/name:
            raise ValueError("unexpected link to " + name)


def run(src, work, kind, n, seed):
    src, work = src.resolve(), work.resolve()
    if not (src / "SubProcesses/P0_gg_x0_no_ta").is_dir():
        raise ValueError("Higgs export required")
    if "ALPHAS=0.0073750000000000d0 ! fixed coupling test" not in (
            src / "Source/alfas_functions.f").read_text():
        raise ValueError("need generation at level 4")
    dest = work / kind
    copy(src, dest)
    if kind == "hard":
        return direct(dest, work)
    born = kind == "born"
    runname = "born" if born else "delta8"
    if born:
        path = dest / "Cards/FKS_params.dat"
        text = path.read_text()
        for k in ("MCVirtualInS", "MCSumVirtualHelicities"):
            text = change(text, "#"+k+"\n.true.", "#"+k+"\n.false.")
        path.write_text(text)
    else:
        subprocess.run([sys.executable, "-I", HERE.parent/"mg/deform_d8.py", dest], check=True)
    txt = (src.parent / (src.name + "_run.mg7")).read_text()
    txt = re.sub(r"^set (ninja|collier) [^\n]*\n", "", txt, flags=re.M)
    txt = re.sub(r"^launch .+$", "launch -n "+runname, txt, flags=re.M)
    if born:
        txt = change(txt, "order=NLO", "order=LO")
    for name, x in (("nevents", n), ("iseed", seed), ("nevt_job", 8000)):
        txt, count = re.subn(rf"^set run_card {name} \d+$", f"set run_card {name} {x}", txt, flags=re.M)
        if count != 1:
            raise ValueError("ambiguous launch card " + name)
    if "launch -n " + runname not in txt or "set run_card mcatnlo_delta True" not in txt:
        raise ValueError("unexpected launch")
    cmd = work / f"{kind}.mg7"
    cmd.write_text(txt)
    with (work / f"{kind}.log").open("w") as out:
        subprocess.run([sys.executable, "bin/aMCatNLO", cmd], cwd=dest, stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    path = dest/"Events"/runname/"events.lhe.gz"
    if not path.is_file():
        raise ValueError("no event file")
    print(path)


def direct(dest, work):
    # Copy only the instrumentation. The two real final-state particles have
    # opposite transverse momenta. In particular pT(3+4) vanishes for H+j.
    tools = work / "hard_tools"
    tools.mkdir()
    base = HERE.parents[1] / "hard_limit"
    for name in ("hl_probe.f90", "make_private.py", "campaign.sh", "run_hl.sh"):
        shutil.copy2(base / name, tools / name)
    path = tools / "hl_probe.f90"
    src = path.read_text()
    for a in (1, 2):
        src = change(src, f"+momenta_m({a},4,2,i)", "")
    path.write_text(src)
    subprocess.run([sys.executable, "-I", tools/"make_private.py", dest, "--build"], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("kind", choices=("born", "delta8", "hard"))
    ap.add_argument("--count", type=int, default=400000)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    run(args.export, args.work, args.kind, args.count, args.seed or (9249 if args.kind == "born" else 9259))
