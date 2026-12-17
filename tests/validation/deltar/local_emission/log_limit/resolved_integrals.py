"""Separate finite-scale screening from the asymptotic angular coefficient.

Input from resolved.py. Report ratios of mean intensities. The independent
statistical unit is a sampled Born coordinate, including all its flavours
and legs. These are conditional diagnostics, not pp cross sections.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


COLUMNS = ("point flavour leg pdg massive ix iy mark born x y jac energy floor "
           "g free q real fixed coupling running bounded twice complement alpha").split()
FLOOR_X = 1.e-6
FLOOR_Y = 5.e-7


def check(a, b, what):
    if not np.allclose(a, b, rtol=2e-10, atol=1.e-20):
        raise ValueError("inconsistent " + what)


def load(directory):
    meta = json.loads((directory / "source.json").read_text())
    path = directory / "limit.dat"
    if meta["profile"] != "physical" or "new_seed" not in meta:
        raise ValueError("expected a resolved probe with an explicit seed")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["raw"]:
            raise ValueError("probe checksum changed")
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != len(COLUMNS) or not np.isfinite(a).all():
        raise ValueError("invalid resolved probe")
    if (not np.all(a[:, :8] == a[:, :8].astype(int)) or np.min(a[:, :3]) <= 0
            or np.min(a[:, 7]) < 0):
        raise ValueError("invalid probe indices")
    fields = dict(zip(COLUMNS, a.T))
    head = np.flatnonzero(fields["mark"] == 0)
    if len(head) % 120 or not len(head) or head[0]:
        raise ValueError("incomplete leg")
    p = {k: v[head] for k, v in fields.items()}
    if not np.array_equal(np.unique(p["point"]), np.arange(1, meta["sample"]+1)):
        raise ValueError("missing Born points")
    for k in ("point", "flavour", "leg", "pdg", "massive", "born", "floor"):
        v = p[k].reshape(-1, 120)
        if not np.all(v == v[:, :1]):
            raise ValueError("mixed " + k)
    ids = np.array([p[x][::120] for x in ("point", "flavour", "leg")]).T
    if len(np.unique(ids, axis=0)) != len(ids):
        raise ValueError("duplicate leg")
    if not np.all((10*p["ix"]+p["iy"]).reshape(-1, 120) == np.arange(120)):
        raise ValueError("incomplete rectangle")
    for k, label, floor, n in (("x", "ix", FLOOR_X, 12), ("y", "iy", FLOOR_Y, 10)):
        if (p[k] <= floor).any() or (p[k] >= 1).any():
            raise ValueError("escaped chart")
        check(np.floor(n*np.log(p[k])/math.log(floor)), p[label], label)
    x, y = p["x"], p["y"]
    measure = x*y/(2*np.sqrt((1-FLOOR_X)*(x-FLOOR_X)*(1-FLOOR_Y)*(y-FLOOR_Y)))
    check(p["jac"], measure * math.log(FLOOR_X)*math.log(FLOOR_Y)/240., "Jacobian")
    owners = np.cumsum(fields["mark"] == 0)-1
    for k in COLUMNS[:7]+COLUMNS[8:16]:
        check(fields[k], p[k][owners], "mark "+k)
    if np.any((fields["mark"] > 0) & (fields["q"] <= fields["floor"])):
        raise ValueError("unresolved mark")
    if np.any((fields["mark"] > 0) & (fields["real"] <= 0)):
        raise ValueError("nonpositive real in hazard")
    # A scale bin can own a whole site only when its marks agree.
    marks = fields["mark"] > 0
    check(fields["q"][marks], p["q"][owners[marks]], "scale within a site")
    p["alpha"] = np.maximum.reduceat(fields["alpha"], head)
    check(fields["alpha"][fields["mark"] > 0],
          (p["alpha"][owners])[fields["mark"] > 0], "coupling")
    for k in COLUMNS[17:-1]:
        p[k] = np.add.reduceat(fields[k], head)
    if np.any(p["born"] <= 0) or np.any(p["g"] < 0) or np.any(p["free"] < 0):
        raise ValueError("invalid normalization")
    check(p["running"], p["free"], "unscreened intensity")
    check(p["bounded"], np.minimum(p["free"], p["g"]), "screen")
    check(p["twice"], np.minimum(p["free"], 2*p["g"]), "double intensity")
    if np.any((p["g"] <= 0) & (p["free"] > 0)):
        raise ValueError("uncovered rate")
    # Normalize the positive Born flavours once per point, not per leg.
    unique, idx, inv = np.unique(ids[:, :2], axis=0, return_index=True, return_inverse=True)
    b = p["born"][::120][idx]
    check(p["born"], np.repeat(b[inv.ravel()], 120), "Born value across sites")
    sums = np.bincount(unique[:, 0].astype(int), weights=b)
    p["weight"] = p["born"]/sums[p["point"].astype(int)]
    return p, meta


def ratio(a, b):
    """Ratio of means with the covariance of the two estimates included."""
    if b.sum() == 0:
        return "", ""
    r = a.sum()/b.sum()
    se = ((a-r*b).std(ddof=1)/math.sqrt(len(b))/b.mean() if len(b) > 1 else 0.)
    return r, se


def analyse(paths):
    pairs = [load(p) for p in paths]
    keys = [(m["process"], m["channel"], m["export"], m["mint_grids"], m["deltar_local.f"],
             m["deltar_first.f90"]) for _, m in pairs]
    if len(set(keys)) != 1 or len({m["new_seed"] for _, m in pairs}) != len(pairs):
        raise ValueError("mixed channels or repeated seed")
    n = 0
    for p, m in pairs:
        p["point"] += n
        n += m["sample"]
    p = {k: np.concatenate([d[k] for d, _ in pairs]) for k in pairs[0][0]}
    groups = p["point"].astype(int)-1
    weights = p["weight"]*p["jac"]
    c = np.where(abs(p["pdg"]) == 21, 3., 4/3)
    isr, mass = p["leg"] <= 2, p["massive"].astype(bool)
    heavy = np.isin(abs(p["pdg"]), [4, 5])
    soft, coll = p["energy"] < .1, p["y"] < .01
    active = p["q"] > p["floor"]
    # Only a local check of the eikonal on positive, resolved massless
    # real-emission sites. Do not use this to fill any missing region.
    ll = 2*c*p["alpha"]/math.pi*math.log(FLOOR_X)*math.log(FLOOR_Y)/240.
    parts = {"all": active, "ISR": isr, "ISR light": isr & ~heavy,
             "ISR charm": isr & (abs(p["pdg"]) == 4), "ISR bottom": isr & (abs(p["pdg"]) == 5),
             "FSR": ~isr, "massive FSR": mass, "massless FSR": ~isr & ~mass}
    sectors = {"all": active, "double": soft & coll & ~mass,
               "soft": soft & ~coll, "collinear": ~soft & coll, "finite": ~soft & ~coll}
    edges = [1, 2, 2.5, 3, 5, 7, 10, 20, 50, math.inf]
    ranges = [(0., math.inf), (1., 3.), (1., 10.), *zip(edges, edges[1:])]
    out = []
    for side, mask in parts.items():
        if not np.any(active & mask):
            continue
        for sector, window in sectors.items():
            select = np.flatnonzero(active & mask & window)
            if not select.size:
                continue
            for lo, hi in ranges:
                # The per-flavour resolution floor is strict. Report q
                # intervals open on the left and closed on the right.
                use = select[(p["q"][select] > lo) & (p["q"][select] <= hi)]
                if not use.size:
                    continue
                idx = groups[use]

                def collect(a):
                    return np.bincount(idx, weights=a, minlength=n)

                sums = {k: collect(weights[use]*p[k][use])
                        for k in ("real", "fixed", "coupling", "free", "bounded", "twice", "complement")}
                free, kept = sums["free"], sums["bounded"]
                if not free.sum():
                    continue
                info = dict(channel=paths[0].name.split("_")[0], leg=side, region=sector,
                            low=lo, high=hi, points=n, hit=int(np.sum(free > 0)),
                            nodes=use.size, saturated=int((p["free"][use] > p["g"][use]).sum()))
                for k, v in sums.items():
                    info[k] = v.mean()
                    info[k+"_se"] = v.std(ddof=1)/math.sqrt(n) if n > 1 else 0.
                # Accumulate the pointwise positive part. Subtracting two
                # large integrated rates can give negative roundoff for a
                # leg where the bound was never reached.
                for factor, key in ((1, "lost"), (2, "lost2")):
                    excess = np.maximum(p["free"][use]-factor*p["g"][use], 0.)
                    info[key], info[key+"_se"] = ratio(collect(weights[use]*excess), free)
                info["vs_soft"], info["vs_soft_se"] = ("", "")
                if sector == "double":
                    info["vs_soft"], info["vs_soft_se"] = ratio(kept, collect(p["weight"][use]*ll[use]))
                info["max_rate_ratio"] = (p["free"][use]/np.maximum(p["g"][use], 1.e-300)).max()
                out.append(info)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+", help="independent probe directories")
    args = parser.parse_args()
    channels = sorted({path.name for path in args.runs[0].glob("*_physical")})
    if not channels or any(sorted(p.name for p in d.glob("*_physical")) != channels for d in args.runs):
        parser.error("all seed sets must contain the same nonempty channel list")
    rows = [row for tag in channels for row in analyse([p/tag for p in args.runs])]
    with args.out.open("w", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "resolved integrals in", len(channels), "channels")


if __name__ == "__main__":
    main()
