#!/usr/bin/env python3
"""Remove the G interpolation in M at the Born PDF scale, in a private probe."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure import BORN_POWER, CUTS, NORM_SE, blocks, hl, matrix_rows, write_csv
from reference_limit import matrices, read, table

CHANNELS = {
    "top": ["P0_gg_ttx_1", "P0_gg_ttx_2", "P0_gg_ttx_3", "P0_uux_ttx_1", "P0_uxu_ttx_1"],
    "dy": [f"P0_{a}_emep_{i}" for a in ("ddx", "dxd", "uux", "uxu") for i in (1, 2)],
    "higgs": ["P0_gg_x0_no_ta_1"],
}


def check(it):
    if len(it) != 8 or [a["it"] for a in it] != list(range(1, 9)):
        raise ValueError("missing or duplicated iteration")
    for row in it:
        low, high, _, _, bad = row["as"]
        if (bad or not np.allclose([low, high], .118/16., rtol=1.e-10, atol=0.) or
                row["nmis"] or row["nother"]):
            raise ValueError("wrong coupling or invalid hard record")
        if (row["kp"] <= 0 or row["ncalls"] < 2):
            raise ValueError("invalid integration size")
        for mom in ("s1", "s2"):
            x = row[mom]
            if not np.isfinite(x).all():
                raise ValueError("nonfinite hard record")
            if (any(np.any(x[hl.CATS.index(k)]) for k in ("Gs", "Gc", "Gsc", "MG")) or
                    not np.array_equal(x[hl.CATS.index("M_muB")], x[hl.CATS.index("MC_muB")])):
                raise ValueError("G replacement is active")


def measure(work, proc, seeds):
    root = work / "common_scale" / proc
    paths = defaultdict(list)
    for i in seeds:
        key = f"ng{i}"
        entries = [v.split("=", 1) for v in (root / f"HL_{key}.files").read_text().split()]
        if sorted(x for x, _ in entries) != sorted(CHANNELS[proc]):
            raise ValueError(f"wrong channel set for {proc}/{key}")
        for j, (channel, raw) in enumerate(entries, start=1):
            path = Path(raw)
            sub, c = channel.rsplit("_", 1)
            want = root / "SubProcesses" / sub / f"HL_{key}_c{c}" / "hl_iter.dat"
            if not want.samefile(path):
                raise ValueError("wrong seed or channel")
            init = (path.parent / "randinit").read_text().split()
            start = {"dy": 61200, "top": 62200, "higgs": 63200}[proc]
            if init != [f"r={start+20*i+j}", "0"]:
                raise ValueError("unexpected seed")
            card = (path.parent / "input_app.txt").read_text().splitlines()
            if card[0].split()[:2] != ["60000", "8"]:
                raise ValueError("wrong integration budget")
            if float(card[2].split()[0]) >= 0:
                raise ValueError("expected G disabled")
            check(hl.read(path))
            paths[channel].append(path)
    return matrix_rows(proc, "M_B_noG", *blocks(paths, "M_B", 16**(BORN_POWER[proc]+1)))


def select(rows, proc):
    data = [x for x in rows if x["process"] == proc]
    if [int(x["cut"]) for x in data] != list(CUTS):
        raise ValueError("missing or duplicate thresholds")
    return data


def compare(controls, measurements, regulator, reference, proc):
    """The same ISR recorder enters both gaps. Estimate the G shift without it."""
    v = select([x for x in controls if x["term"] != "BK_zero"], proc)
    if any(x["term"] != "M_B_noG" for x in v):
        raise ValueError("wrong control")
    m, c = table(measurements, proc)["M_B"]
    for i, (a, s, r) in enumerate(zip(v, select(regulator, proc), select(reference, proc))):
        plain, e = float(a["pb"]), float(a["se_pb"])
        rate, ds = float(s["to_zero"]), float(s["to_zero_se"])
        tree, dt = float(r["tree"]), float(r["tree_se"])
        if not np.isclose(100*(rate-m[i])/tree, float(s["to_zero_gap"]), atol=1.e-8):
            raise ValueError("inconsistent production subtraction")
        shift = plain - m[i]
        gap = rate - plain
        err = np.hypot(ds, rate*NORM_SE[proc])
        if not np.isfinite([plain, e, rate, err, shift, tree]).all() or tree <= 0 or e < 0:
            raise ValueError("invalid measurement")
        yield dict(process=proc, cut=a["cut"], M_B=m[i], M_B_se=np.sqrt(c[i, i]),
                   noG=plain, noG_se=e, tree=tree, tree_se=dt,
                   to_zero=rate, to_zero_se=err,
                   before_pct=100*(rate-m[i])/tree, before_se=float(s["to_zero_gap_se"]),
                   shift_pct=100*shift/tree,
                   shift_se=100*np.sqrt(c[i, i]+e**2+(shift*dt/tree)**2)/tree,
                   after_pct=100*gap/tree,
                   after_se=100*np.sqrt(err**2+e**2+(gap*dt/tree)**2)/tree)


def statistic(test, cov):
    """Chi-square on the estimable subspace, excluding exact zeros."""
    if not np.isfinite(test).all() or not np.isfinite(cov).all():
        raise ValueError("nonfinite rate or covariance")
    if cov.shape != (len(test), len(test)) or not np.allclose(cov, cov.T):
        raise ValueError("bad covariance")
    denominator = np.sqrt(np.maximum(0., cov.diagonal()))
    nz = denominator > 0.
    if np.any(test[~nz] != 0) or not nz.any():
        raise ValueError("nonzero difference without uncertainty or empty test")
    scale = denominator[nz]
    r = cov[np.ix_(nz, nz)]/np.outer(scale, scale)
    eig, vec = np.linalg.eigh(r)
    if eig.min() < -1.e-9:
        raise ValueError("indefinite correlation matrix")
    good = eig > 1.e-10
    pull = (vec.T @ (test[nz]/scale))
    if np.max(np.abs(pull[~good]), initial=0.) > 1.e-6:
        raise ValueError("nonzero null component")
    return np.sum(pull[good]**2/eig[good]), int(good.sum())


def joint(controls, measurements, regulator, proc, splits=()):
    """Test the rate difference in pb. Tree normalisation drops out."""
    controls = matrices(controls, proc)
    ref, cr = controls["BK_zero"]
    before, cb = table(measurements, proc)["M_B"]
    after, ca = controls["M_B_noG"]
    s = select(regulator, proc)
    if not np.allclose(ref, [float(a['to_zero']) for a in s]) or not np.allclose(
            cr.diagonal(), [float(a['to_zero_se'])**2 for a in s], rtol=1.e-8, atol=1.e-20):
        raise ValueError("regulator moments disagree")
    cr = cr+np.outer(ref, ref)*NORM_SE[proc]**2
    cases = [("with_G", ref-before, cr+cb), ("without_G", ref-after, cr+ca),
             ("change_in_M", after-before, ca+cb)]
    if splits:
        (first, cf), (repeat, crep) = [
            matrices([r for r in splits if r["group"] == name], proc)["M_B_noG"]
            for name in ("first", "repeat")]
        cases.append(("independent_repeats", first-repeat, cf+crep))
    for name, v, c in cases:
        for start in (10, 20, 30):
            ix = np.asarray(CUTS) >= start
            value, rank = statistic(v[ix], c[np.ix_(ix, ix)])
            yield dict(process=proc, test=name, first_cut=start, chi2=value, rank=rank)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("processes", nargs="+", choices=sorted(CHANNELS))
    p.add_argument("--work", type=Path, help="read raw G-off runs and write their moments")
    opt = p.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    if len(set(opt.processes)) != len(opt.processes):
        p.error("specify each process only once")
    name = "first_response_nog_moments.csv"
    if opt.work:
        count = {"top": 12, "dy": 3, "higgs": 3}
        runs = [r for proc in opt.processes for r in measure(opt.work, proc, range(1, 1+count[proc]))]
        import regulator
        for proc in opt.processes:
            list(regulator.study(opt.work, proc, opt.data, moments_out=runs))
        if "top" in opt.processes:
            pairs = []
            for tag, seeds in (("first", range(1, 4)), ("repeat", range(4, 13))):
                for row in measure(opt.work, "top", seeds):
                    pairs.append(dict(group=tag, **row))
            write_csv(opt.out / "first_response_nog_split.csv", pairs)
        write_csv(opt.out / name, runs)
    else:
        runs = read(opt.data / name)
        if "top" in opt.processes:
            pairs = read(opt.data / "first_response_nog_split.csv")
    source = [read(opt.data / f"first_response_{k}.csv") for k in ("moments", "regulator", "cuts")]
    tests, output = [], []
    for proc in opt.processes:
        rows = list(compare(runs, *source, proc))
        output.extend(rows)
        tests.extend(joint(runs, source[0], source[1], proc, pairs if proc == "top" else ()))
        print(proc, [(x["cut"], *[round(x[y], 3) for y in ("before_pct", "after_pct", "after_se")])
                     for x in rows])
    write_csv(opt.out / "first_response_nog.csv", output)
    write_csv(opt.out / "first_response_nog_tests.csv", tests)
