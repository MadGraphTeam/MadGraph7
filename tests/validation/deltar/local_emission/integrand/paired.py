#!/usr/bin/env python3
"""Measure the paired response to lifting the native MC upper bound on identical MINT draws."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import digest, replace, PROCEDURE

TEMPLATE = Path(__file__).with_name("paired.inc")
PIN = {
    "deltar_local.f": "5fa553e7c99cbba238e91934dcb1b54835ef6f12ef1147ec25e85a825a9105a4",
    "deltar_first.f90": "34601472d6f99ae82a382b309d5a2dc4c4ee7b64c1e0a04dbb9a9ae79d828fe7",
    "driver_mintMC.f": "9c7422978aa5bdd412aee99849c8018b9c0b1f1ecc2af51986768b39d156306f",
    "mint_module.f90": "d6affd04123d1e83d9fc46cd188c2257b15996f2e85816a61b73b84417fc5367",
}
CHOICES = dict(deltar_mode=3, deltar_qcut=1.0, deltar_running=True, deltar_pdf=True,
               deltar_kernel=2, deltar_ratio=1.5, deltar_sudakov_remnant=True,
               deltar_run_hard=False, deltar_screen=1, deltar_pt0=2.0, deltar_project=True,
               deltar_ordering=2, deltar_fsr_ptmin=0.5, deltar_dipoles=False,
               deltar_ordered=False, deltar_shared=0.0)


def instrument(proc):
    pieces = re.split(r"^! ([A-Z]+)\n", TEMPLATE.read_text(), flags=re.M)
    part = dict(zip(pieces[1::2], pieces[2::2]))
    file = proc / "deltar_local.f"
    src = file.read_text()
    for name, mark, keep in [
        ("DECLARATIONS", "      if (icontr.eq.0) return", True),
        ("BEGIN", "         base=nlo(ib)\n", False),
        ("CACHE", "               r(a)=rw(j,s,f)\n               m(a)=mc(j,s,f)\n", False),
        ("FACTOR", "            flat=0d0", True),
        ("X", "! Integrate F in the native MINT measure.", True),
        ("FINITE", "                  unwgt(row(a),i)=fin(a)\n", False),
        ("DERIVATIVE", "         call combine_first(born(ib),base,ends,t,hazard", True),
        ("RADIATIVE", "               unwgt(row(a),i)=radiative(a,p)\n", False),
        ("END", "         deallocate(sec,row,r,m,res,fac,k,y,fin,radiative,hazard,strength,t,h)", True),
    ]:
        src = replace(src, mark, part[name] + (mark if keep else ""))
    src = replace(src, "fin(lo:hi),deltar_kernel,deltar_run_hard,", "fin(lo:hi),dr_kernel,deltar_run_hard,")
    src = replace(src, "deltar_screen,pt0,deltar_project,shortfall)", "dr_screen,pt0,deltar_project,shortfall)")
    src = replace(src, "               if (deltar_sudakov_remnant) then\n                  do a=1,na",
                  "               if (deltar_sudakov_remnant.and..not.dr_analytic) then\n                  do a=1,na")
    src = replace(src, "            unwgt(ib,is)=w0", "            if (dr_prod) unwgt(ib,is)=w0")
    # The massive-FSR rejection mass was accumulated during the first PDF evaluation.
    src = replace(src, "         if (dr_analytic) then\n            dr_b=born(ib)",
                  "         if (dr_analytic) then\n            if (dr_initial) dr_norm(20)=first_norms(20)\n"
                  "            dr_b=born(ib)")
    obs = PROCEDURE.read_text().replace("nvar=63", "nvar=160").replace("drw(9,7)", "drw(8,20)")
    obs = obs.replace("(63es", "(160es")
    obs = replace(obs, "sum(drw(:,4:5))+sum(drw(:,7))", "sum(drw(:,18:19))")
    file.write_text(src + "\n" + obs)
    recording(proc)


def projection_probe(proc):
    """Measure what goes to the Born state at leading order, without a model for L."""
    pieces = re.split(r"^! ([A-Z]+)\n", TEMPLATE.with_name("projection.inc").read_text(), flags=re.M)
    part = dict(zip(pieces[1::2], pieces[2::2]))
    file = proc / "deltar_local.f"
    src = file.read_text()
    for name, mark in [
        ("DECLARATIONS", "      if (icontr.eq.0) return"),
        ("LEG", "               call split_real(flat,r(lo:hi)"),
        ("EMPTY", "         first_norms(1)=first_norms(1)+w0"),
        ("RADIATIVE", "               unwgt(row(a),i)=radiative(a,p)"),
        ("FINITE", "                  unwgt(row(a),i)=fin(a)"),
    ]:
        src = replace(src, mark, part[name] + mark)
    obs = PROCEDURE.read_text().replace("nvar=63", "nvar=128").replace("drw(9,7)", "drw(8,16)")
    obs = obs.replace("(63es", "(128es")
    obs = replace(obs, "sum(drw(:,4:5))+sum(drw(:,7))", "sum(drw(:,13:15))")
    file.write_text(src + "\n" + obs)
    recording(proc)


def recording(proc):
    file = proc / "driver_mintMC.f"
    mark = "         call fill_mint_function_NLOPS(f,n1body_wgt)\n         if(nonfinite_contribution)goto 900"
    file.write_text(replace(file.read_text(), mark, mark +
                            "\n         if(local_enabled.and.imode.eq.1)call drw_record(f(1),f(2))"))
    file = proc / "mint_module.f90"
    mark = "    call compute_fractional_uncertainty(efrac)"
    file.write_text(replace(file.read_text(), mark,
                            "    if (imode.eq.1) call drw_end(ntotcalls(1),vtot(1,0),vtot(2,0))\n" + mark))


def initialise(src, dest, grids, seed, count, iterations, select=None, plain=False, projection=False,
               support=False, trace=False):
    if (plain or projection) and (support or trace):
        raise ValueError("the support test needs the paired derivative")
    if dest.exists() or dest.is_relative_to(src) or dest.is_relative_to(grids):
        raise ValueError("output must be a fresh private path")
    for name, expected in PIN.items():
        file = src / "SubProcesses" / name
        if file.is_symlink() or digest(file) != expected:
            raise ValueError(f"unexpected export at {file}")
    card = (src / "Cards/run_card.dat").read_text()
    for key, val in CHOICES.items():
        if not re.search(rf"^\s*{re.escape(str(val))}\s*=\s*{key}\s", card, re.M):
            raise ValueError(f"expected {key} = {val}")
    groups = sorted(grids.glob("P*/GF*.0/input_app.txt"))
    if select:
        groups = [p for p in groups if str(p.parent.relative_to(grids)) in select]
        if len(groups) != len(select):
            raise ValueError("incomplete group selection")
    if not groups:
        raise ValueError("need input integration grids and job cards, one per channel")
    shutil.copytree(src, dest, symlinks=True,
                    ignore=shutil.ignore_patterns("Events", "HTML", "GF*", "RunWeb", "madevent_mintMC"))
    proc = dest / "SubProcesses"
    if not plain:
        (projection_probe if projection else instrument)(proc)
    if support or trace:
        from support import change
        file = proc/"deltar_local.f"
        file.write_text(change(file.read_text(), support, trace))
    for folder in (proc, *[p for p in proc.glob("P*") if p.is_dir()]):
        for link in folder.iterdir():
            if link.is_symlink() and not link.resolve().is_relative_to(dest):
                raise ValueError(f"external link in private copy {link}")
    jobs = []
    for off, path in enumerate(groups):
        group = path.parent.relative_to(grids)
        gf = proc / group
        gf.mkdir()
        for link in (src / "SubProcesses" / group).iterdir():
            if link.is_symlink() and link.name != "randinit":
                (gf / link.name).symlink_to(link.readlink())
                if not (gf / link.name).resolve().is_relative_to(dest):
                    raise ValueError("external GF link")
        (gf / "randinit").write_text(f"r={seed+off}\n")
        for name in ["mint_grids", "grid.MC_integer"]:
            shutil.copyfile(path.parent / name, gf / name)
        lines = path.read_text().splitlines()
        if lines[7].split()[0] != "0" or lines[8].split()[:3] != ["1", "1", "1"]:
            raise ValueError("need intact step-0 grids, before MINT has written an envelope")
        lines[7:9] = ["1", "2 2 1"]
        lines[:2] = [f"{count} {iterations}", "0.00000001"]
        (gf / "input_app.txt").write_text("\n".join(lines) + "\n")
        jobs.append(gf)
    files = [dest / name for name in ("Cards/run_card.dat", "Cards/param_card.dat", "Source/alfas_functions.f")]
    files += [gf / name for gf in jobs for name in ["mint_grids", "grid.MC_integer", "input_app.txt", "randinit"]]
    meta = dict(seed=seed, iterations=iterations, points=count, export=src.name, plain=plain,
                projection=projection, support=support, trace=trace,
                groups=[str(g.relative_to(proc)) for g in jobs], source=PIN,
                hashes={str(p.relative_to(dest)): digest(p) for p in files})
    (dest / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    return jobs


def run_stage(job, plain):
    start = time.monotonic()
    with (job / "input_app.txt").open() as inp, (job / "paired.log").open("w") as out:
        subprocess.run(["../madevent_mintMC"], cwd=job, stdin=inp, stdout=out, stderr=subprocess.STDOUT, check=True)
    if not list(job.glob("res_1*")) or (not plain and not (job / "integrands.dat").exists()):
        raise RuntimeError(f"no completed integration in {job}")
    print(job.parent.name, job.name, round(time.monotonic() - start, 1), "seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("grids", type=Path, help="step-0 worker real/SubProcesses output snapshot")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--select", nargs="+")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--points", type=int, default=6000)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--support", action="store_true", help="move ordinary evolution below the heavy threshold into F")
    parser.add_argument("--trace", action="store_true", help="log up to 15000 derivative marks with k > 1e5 per channel")
    setting = parser.add_mutually_exclusive_group()
    setting.add_argument("--plain", action="store_true")
    setting.add_argument("--projection", action="store_true", help="separate projected real terms on the same points")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    jobs = initialise(args.src.resolve(), args.dest.resolve(), args.grids.resolve(), args.seed,
                      args.points, args.iterations, args.select, args.plain, args.projection,
                      args.support, args.trace)
    for folder in sorted(set(job.parent for job in jobs)):
        with (folder / "paired_make.log").open("w") as out:
            subprocess.run(["make", "-j1", "madevent_mintMC"], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda job: run_stage(job, args.plain), jobs))


if __name__ == "__main__":
    main()
