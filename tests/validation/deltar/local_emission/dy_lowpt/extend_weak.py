#!/usr/bin/env python3
"""Take the DY weak scan beyond the last available full event sample.

Reuse only the importance grid of the 1/32 export. The coupling in the
private library is checked inside the actual integration at every draw.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import low_integrand as low

driver = low.driver


def fixed_source(text, k):
    if not 6 <= k <= 11:
        raise ValueError("expected 1/64 to 1/2048")
    val = f"{0.118 * 2**-k:.19f}d0"
    return low.probe.replace(text, "ALPHAS=0.0036875000000000d0 ! fixed coupling test",
                             f"ALPHAS={val} ! fixed coupling test"), val


def run(work, out, k, seed, points, iterations):
    src = (work/"runs/dy_w5n").resolve()
    start, = (work/"workers").glob("lr_dy_w5n_mint0_*")
    grid = (start/"real/SubProcesses").resolve()
    level, groups = driver.check_inputs(src, "dy", grid)
    if level != 5 or len(groups) != 8:
        raise ValueError("unexpected input channel set")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as d:
        dst = (Path(d)/f"dy_from_w5n_L{k}").resolve()
        driver.copy_channel(src, grid, dst, groups[0])
        for g in groups:
            ch = dst/"SubProcesses"/g
            ch.mkdir(exist_ok=True)
            for f in (src/"SubProcesses"/g).iterdir():
                if f.is_symlink() and f.name != "randinit" and not (ch/f.name).is_symlink():
                    (ch/f.name).symlink_to(f.readlink())
                    if not (ch/f.name).resolve().is_relative_to(dst):
                        raise ValueError("external file in private channel")
            shutil.copyfile(src/"SubProcesses"/g/"res.dat", ch/"res.dat")
        al = dst/"Source/alfas_functions.f"
        if al.is_symlink():
            raise ValueError("external coupling file")
        new, val = fixed_source(al.read_text(), k)
        al.write_text(new)
        driver.execute(dst/"Source", ["make", "-j1", "../lib/libgeneric.a"], "recouple.log")
        low.configure()
        low.probe.DECLARE += f"""      if(abs(alphas(91d0)/{val}-1d0).gt.1d-13) error stop 'wrong alpha_s'
"""
        driver.run(dst, grid, "dy", out, seed, points, iterations)
        meta = dict(edges=low.EDGES, driver=driver.sha(HERE/"low_integrand.py"),
                    code=driver.sha(out/"copy/SubProcesses/deltar_local.f"),
                    extension=driver.sha(Path(__file__)), grid_source=src.name,
                    alpha_source=driver.sha(al), alpha_literal=val)
        (out/"axis.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("k", type=int)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--points", type=int, default=7500)
    p.add_argument("--iterations", type=int, default=3)
    a = p.parse_args()
    run(a.work, a.output, a.k, a.seed, a.points, a.iterations)
