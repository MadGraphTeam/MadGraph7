"""Direct integration of real MG7 QCD coefficients in logarithmic wedges.

No folded event weight, phase-space integral or unweighting efficiency can be
inferred from this file. Each accepted underlying Born configuration gets one
vote; flavours are averaged at fixed Born with their positive Born weights.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ALPHA = 0.118
SIZES = (2, 4, 6, 8)
AX = np.array([1.0, 3.25, 6.50, 9.50])
AY = np.array([1.0, 2.45, 4.00, 4.18])
STEP = 3 / 8
NAMES = ("real", "native", "free", "capped", "showered_real", "combined",
         "mismatch", "absolute_remnant", "missing")
COLS = ("point", "flavour", "leg", "pdg", "window", "ix", "iy", "born",
        "x", "y", "jac", "proposal", "qlead", "q", *NAMES)


def one_loop(r):
    """Mean of 1/(1-r*s) with density 2*s on [0,1]."""
    if r == 0:
        return 1.0
    if not 0 < r < 1:
        raise ValueError("running profile needs 0 < r < 1")
    return -2 * (math.log1p(-r) + r) / r**2


def integrate_wedge(values, ix, iy, n):
    """dx dy means d log(1/x) d log(1/sqrt(y)) here.

    Integrate constant and one-loop-dressed coefficients. Integrate
    the latter analytically within each clipped square by conditioning
    on the sum of the logarithms. The measured coefficient itself is
    held at its midpoint. The diagonal cells are half squares.
    """
    s = ix + iy
    if n < 1:
        raise ValueError("positive wedge width required")
    fixed = (s < n - 1).astype(float) + 0.5 * (s == n - 1)
    if not np.all(np.sum(fixed, axis=-1) == n*n/2):
        raise ValueError("incomplete wedge")
    r = 0.5
    # Each square at offset j contributes a tent on [j,j+2] in cell units.
    # The area below n is a second difference of integrated ramps.
    j = np.arange(n+2, dtype=float)
    d = np.clip(n-j, 0, None)
    a = 1-r*j/n
    a[d == 0] = 1
    ramp = -a*(n/r)**2*np.log1p(-r*d/(a*n)) - d*n/r
    tents = np.diff(ramp, n=2)
    running = np.r_[tents, 0][np.minimum(s, n)]
    if not np.allclose(running.sum(axis=-1), n*n/2*one_loop(r), rtol=1.e-11):
        raise ValueError("running quadrature does not integrate a unit coefficient")
    return np.stack((np.sum(values*fixed[..., None], axis=-2),
                     np.sum(values*running[..., None], axis=-2)), axis=-2)*STEP**2


def read_grid(path):
    meta = json.loads((path/"source.json").read_text())
    profile = meta["profile"]
    if profile not in {"both", "soft", "coll"}:
        raise ValueError("unknown probe profile")
    count = 4
    ax = np.full(4, .1) if profile == "coll" else AX
    ay = (np.full(4, .1) if profile == "soft" else
          np.array([1., 2., 3., 4.18]) if profile == "coll" else AY)
    raw = path/"limit.dat"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != meta["raw"]:
        raise ValueError("probe checksum changed")
    points = np.loadtxt(raw, ndmin=2)
    if points.shape[1] != len(COLS) or not np.isfinite(points).all():
        raise ValueError("invalid diagnostic row")
    ids = points[:, :7].astype(int)
    if not np.array_equal(ids, points[:, :7]) or np.min(ids[:, :3]) < 1:
        raise ValueError("invalid probe index")
    if not np.array_equal(np.unique(ids[:, 0]), np.arange(1, meta["sample"]+1)):
        raise ValueError("missing underlying Born points")
    if not np.all((abs(ids[:, 3]) == 21) | np.isin(abs(ids[:, 3]), range(1, 6))):
        raise ValueError("unexpected colour charge")
    if np.min(points[:, 7]) <= 0 or not np.all(np.isin(ids[:, 4], range(1, count+1))):
        raise ValueError("invalid Born weight or window")
    # Preserve one row per proposal mark of one Born flavour and leg,
    # including all zero contributions. Never select a surviving real.
    perm = np.lexsort(tuple(ids[:, i] for i in (6, 5, 4, 2, 1, 0)))
    points = points[perm].reshape(-1, 36, len(COLS))
    if not (np.all(points[:, :, :5] == points[:, :1, :5]) and
            np.all(points[:, :, 7] == points[:, :1, 7])):
        raise ValueError("incomplete fixed-Born block")
    key = points[:, 0, :5].astype(int)
    if len(np.unique(key, axis=0)) != len(key):
        raise ValueError("duplicate fixed-Born block")
    if not np.array_equal(key[:, 4], np.tile(np.arange(1, count+1), len(key)//count)):
        raise ValueError("missing logarithmic window")
    if not np.all(key[:, :4].reshape(-1, count, 4) == key[::count, None, :4]):
        raise ValueError("flavour or leg changed between windows")
    if not np.array_equal(points[:, :, 5:7], np.tile(
            [(i, j) for i in range(8) for j in range(8-i)], (len(key), 1, 1))):
        raise ValueError("misplaced quadrature cell")
    grid = {name: points[:, :, i] for i, name in enumerate(COLS)}
    for coord, axis, index, factor in (("x", ax, "ix", 1), ("y", ay, "iy", 2)):
        reference = np.exp(-factor * (axis[key[:, 4]-1, None]+STEP*(grid[index]+.5)))
        if not np.allclose(grid[coord], reference, atol=0, rtol=2.e-12):
            raise ValueError("inconsistent FKS chart")
    x, y = grid["x"], grid["y"]
    jac = x*y/(2*np.sqrt((1-1e-6)*(x-1e-6)*(1-5e-7)*(y-5e-7)))
    if not np.allclose(jac, grid["jac"], atol=0, rtol=2.e-12):
        raise ValueError("incorrect change of variables")
    if not np.allclose(grid["real"], grid["combined"], rtol=2.e-12, atol=1.e-16):
        raise ValueError("combined coefficient does not reproduce the real")
    if np.any(grid["missing"] != 0):
        raise ValueError("resolved coefficients without proposal support")
    return key, grid, profile


def stats(v):
    return float(v.mean()), float(v.std(ddof=1)/math.sqrt(len(v))) if len(v) > 1 else 0.


def analyse(path):
    key, grid, profile = read_grid(path)
    point, flavour, leg, pdg, window = key.T
    charge = np.where(abs(pdg) == 21, 3, 4/3)
    coefficient = charge * ALPHA / math.pi
    if not np.allclose(grid["proposal"]*grid["jac"], (2*.4/math.pi*charge)[:, None],
                       atol=0, rtol=2.e-12):
        raise ValueError("proposal does not carry the Born Casimir")
    if not np.allclose(grid["capped"], np.minimum(grid["free"], grid["proposal"]),
                       rtol=2.e-12, atol=1.e-16):
        raise ValueError("inconsistent hazard screen")
    values = np.stack([grid[k]*grid["jac"] for k in NAMES], axis=-1)
    # Integrate separately for each physical Born emitter. Sum the leg
    # exponents before exponentiation. No grid data enter the denominator.
    out = []
    for n in SIZES:
        width = n * STEP
        integ = integrate_wedge(values, grid["ix"].astype(int), grid["iy"].astype(int), n)
        for w in np.unique(window):
            use = window == w
            ids = np.column_stack((point[use], flavour[use]))
            ids, inv = np.unique(ids, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            flat = grid["born"][use, 0]
            base = np.zeros(len(ids))
            np.maximum.at(base, inv, flat)
            if not np.allclose(flat, base[inv], atol=0, rtol=1.e-12):
                raise ValueError("leg-dependent Born measure")
            masks = {"all": np.ones(len(inv), dtype=bool)}
            for number in np.unique(leg[use]):
                select = leg[use] == number
                reps = np.unique(charge[use][select])
                if len(reps) != 1 or not np.all(np.bincount(inv[select], minlength=len(ids)) == 1):
                    raise ValueError("inconsistent emitter content")
                masks[f"{'ISR' if number <= 2 else 'FSR'}{number}{'g' if reps[0]==3 else 'q'}"] = select
            for label, select in masks.items():
                union = np.zeros((len(ids), 2, len(NAMES)))
                np.add.at(union, inv[select], integ[use][select])
                ref = np.bincount(inv[select], weights=coefficient[use][select])*width**2
                if np.any(ref <= 0):
                    raise ValueError("missing logarithmic support")
                if not np.allclose(ref, ref[0]):
                    raise ValueError("changing emitter representation within one channel")
                ratio = union/ref[:, None, None]/np.array([1., one_loop(.5)])[:, None]
                p = ids[:, 0] - 1
                norm = np.bincount(p, weights=base)
                weight = base/norm[p]
                grouped = np.zeros((len(norm), 2, len(NAMES)))
                np.add.at(grouped, p, weight[:, None, None]*ratio)
                row = dict(channel=path.name.split("_")[0], profile=profile, emitter=label, window=w,
                           width=width, points=len(norm), flavours=len(ids),
                           nodes=len(inv[select])*n*(n+1)//2, exponent_ref=ref[0])
                for j, name in enumerate(NAMES):
                    row[name], row[name+"_se"] = stats(grouped[:, 0, j])
                row["dressed"], row["dressed_se"] = stats(grouped[:, 1, 3])
                row["anchored_over_real"] = row["free"]/row["real"]
                row["l1_over_real"] = row["mismatch"]/row["real"]
                row["remnant_over_real"] = row["absolute_remnant"]/row["real"]
                row["survival"] = float(np.mean(np.bincount(
                    p, weights=weight*np.exp(-union[:, 0, 3]))))
                row["survival_ref"] = math.exp(-ref[0])
                row["qratio_median"] = float(np.median(
                    (grid["q"][use][select]/grid["qlead"][use][select])[
                        grid["ix"][use][select]+grid["iy"][use][select] < n]))
                out.append(row)
    return out


def write(rows, out):
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for d in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in d.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    opt = parser.parse_args()
    rows = [r for folder in opt.directories for r in analyse(folder)]
    write(rows, opt.output)
    for row in rows:
        if row["emitter"] == "all" and row["width"] == 3:
            print("{channel:<6} {window} real {real:.5f} native {native:.5f} "
                  "capped {capped:.5f} ({capped_se:.5f}) running test {dressed:.5f} "
                  "survival {survival:.5f} vs {survival_ref:.5f}".format(**row))
