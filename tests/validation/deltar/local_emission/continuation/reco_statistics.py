#!/usr/bin/env python3
"""Paired estimates of the change in a hard recoil cut after showering.

The unit of observation is one signed hard event with all of its shower
replicas. The coupling scan on fixed LHE events also shares random seeds
between coupling values. Its fits require the full covariance.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
from analyse import moments
from distributions import write_csv
from migrations import CUTS
from weak_limit import POWER

NSEED = 900000000
SEED_STRIDE = 104729
KINDS = ("net", "absolute", "regular", "forced", "regular_abs", "forced_abs",
         "S0", "F", "W", "isr", "fsr", "both", "neither")


def unique_streams(series):
    """Prove disjoint seed windows using the invertible event stride."""
    inv = pow(SEED_STRIDE, -1, NSEED)
    starts = []
    for seed, n, replicas in series:
        if seed < 1 or seed+replicas-1 > NSEED or not 0 < n <= NSEED:
            raise ValueError("bad event seed or length")
        for i in range(replicas):
            a = (seed-1+i)*inv % NSEED
            starts.append((a, a+n))
    starts.sort()
    for (_, b), (c, _) in zip(starts, starts[1:]+[(starts[0][0]+NSEED, 0)]):
        if b > c:
            raise ValueError("event seed streams overlap")


def components(hard, trial, cut):
    x, y = hard["x"], trial["bin"]
    if x.shape != y.shape or not (np.all(x <= len(CUTS)) and np.all(y <= len(CUTS))):
        raise ValueError("kinematic bin mismatch")
    d = (y > cut).astype("i1")-(x > cut)
    f = trial["forced"]
    a, b = trial["isr"], trial["fsr"]
    if np.any(f & ~a):
        raise ValueError("impossible forced conversion")
    cls = hard["cls"]
    out = np.column_stack([d, abs(d), d*~f, d*f, abs(d)*~f, abs(d)*f,
                           *(d*(cls == n) for n in ("S0", "F", "W")),
                           d*a*~b, d*b*~a, d*a*b, d*~a*~b])
    if (np.any(out[:, 2]+out[:, 3] != d) or np.any(out[:, 4]+out[:, 5] != abs(d))
            or np.any(out[:, 6:9].sum(1) != d) or np.any(out[:, 9:].sum(1) != d)):
        raise ValueError("lost displacement")
    return out


def uncertainty(averages, second, replicas, rel):
    """The total already includes the variance of each mean of R showers.
    Estimate the conditional part separately, without adding it twice.
    """
    if replicas < 2:
        raise ValueError("at least two replicas required")
    val, cov = moments(averages, rel)
    variance = np.maximum(0., np.diag(cov))
    noise = (second - np.square(averages).sum(axis=0))/((replicas-1)*len(averages)**2)
    hard = variance-rel**2*val**2-noise
    return val, np.sqrt(variance), np.sqrt(np.maximum(0., noise)), np.sqrt(np.maximum(0., hard))


def identifiable(cov):
    """No extrapolation if two paired samples are effectively identical."""
    eig = np.linalg.eigvalsh(cov)
    return eig[-1] > 0 and eig[0] > 1e-12*eig[-1]


def gls(levels, measured, covariance, degree):
    """Fit in the *shower* coupling including reuse of the same hard events."""
    if len(set(levels)) != len(levels) or len(levels) < degree+2:
        raise ValueError("too few independent powers")
    x = np.exp2(-np.array(levels, dtype=float))
    l = np.linalg.cholesky(covariance)
    a = np.linalg.solve(l, np.vander(x, degree+1, increasing=True))
    z = np.linalg.solve(l, measured)
    theta = np.linalg.lstsq(a, z, rcond=None)[0]
    resid = z-a @ theta
    return dict(degree=degree, n=len(x), min_beta=min(x), max_beta=max(x),
                intercept=theta[0], se=np.sqrt(np.linalg.inv(a.T @ a)[0, 0]),
                slope=theta[1], chi2=resid@resid, dof=len(x)-len(theta))


def load(path):
    with np.load(path, allow_pickle=False) as src:
        return {k: src[k] for k in src}


def read_one(base, replicas, levels):
    m = json.loads((base/"settings.json").read_text())
    if m["cuts"] != list(CUTS) or m["tag"] != base.name or "--event-seeds" not in m["params"]:
        raise ValueError(f"invalid input {base}")
    hard = load(base/"events.npz")
    if len(hard["w"]) != m["n"] or not np.allclose(abs(hard["w"]), m["j"], rtol=1.e-6):
        raise ValueError("event normalisation mismatch")
    if len(levels) != len(set(levels)) or m["hard"] not in levels:
        raise ValueError("missing or repeated nominal replay")
    samples = {l: [load(base/f"ps{l}_{i}.npz") for i in range(replicas)] for l in levels}
    scales = hard["w"]*2.**(m["hard"]*POWER[m["proc"]])
    weights = np.repeat(scales[:, None], len(KINDS), axis=1)
    weights[:, [1, 4, 5]] = abs(weights[:, [1, 4, 5]])
    common = dict(process=m["proc"], tag=m["tag"], level=m["hard"], n=m["n"],
                  replicas=replicas, seed=m["seed"], driver=m["driver"], lhe=m["lhe"])
    rel = m["dj"]/m["j"]
    records, fits, matrices = [], [], []
    for k, cut in enumerate(CUTS):
        # Include the original sample only as a paired validation, never in
        # the new estimate. Averages over R use independent new seeds.
        orig = weights*components(hard, hard, k)
        full = {j: [] for j in range(6)}
        for l in levels:
            first = np.zeros_like(weights)
            second = np.zeros(len(KINDS))
            moved = np.zeros(len(KINDS), dtype=int)
            for s in samples[l]:
                raw = components(hard, s, k)
                first += raw
                moved += np.count_nonzero(raw, axis=0)
                second += np.sum((weights*raw)**2, axis=0)
            avg = first*weights/replicas
            value, se, cond, born = uncertainty(avg, second/replicas, replicas, rel)
            delta, cov = moments(orig-avg, rel)
            for j, name in enumerate(KINDS):
                if j in full:
                    full[j].append(avg[:, j].copy())
                records.append(dict(common, cut=cut, shower_level=l, beta=2.**-l, measure=name,
                                    transitions=moved[j], value=value[j], se=se[j], shower_se=cond[j],
                                    hard_se=born[j], original=orig[:, j].mean(), change=delta[j],
                                    change_se=np.sqrt(max(0., cov[j, j]))))
        if len(levels) < 4:
            continue
        for j, columns in full.items():
            val, cov = moments(np.column_stack(columns), rel)
            spec = dict(common, cut=cut, measure=KINDS[j], scan="fixed")
            for i, ref in enumerate(levels):
                for d in range(i, len(levels)):
                    matrices.append(dict(spec, beta_i=2.**-ref, beta_j=2.**-levels[d], cov=cov[i, d]))
            if not identifiable(cov):
                print('singular covariance, keeping finite points only', m['tag'], cut, KINDS[j])
                continue
            for degree in (1, 2):
                fits.append(dict(spec, **gls(levels, val, cov, degree)))
    return records, fits, matrices


def run(work, plans, out):
    rows, fixed, matrices = [], [], []
    stages = defaultdict(list)
    streams = []
    for tag, replicas, levels in plans:
        base = work/tag
        info = json.loads((base/"settings.json").read_text())
        streams.append((info["seed"], info["n"], replicas))
        streams.append((int(info["params"][1]), info["n"], 1))
    unique_streams(streams)
    for tag, replicas, levels in plans:
        data, ff, cov = read_one(work/tag, replicas, levels)
        rows.extend(data)
        matrices.extend(cov)
        fixed.extend(ff)
        for r in data:
            if r["level"] == r["shower_level"] and r["transitions"] >= 25:
                stages[r["process"], r["cut"], r["measure"]].append(r)
        print("analysed", tag, replicas, levels, flush=True)
    combined = []
    for (proc, cut, name), points in sorted(stages.items()):
        levels = [r["level"] for r in points]
        if len(levels) < 3:
            continue
        values = np.array([r["value"] for r in points])
        cov = np.diag([r["se"]**2 for r in points])
        for degree in (1, 2):
            if len(levels) >= degree+2:
                combined.append(dict(process=proc, cut=cut, measure=name, scan="joint",
                                     **gls(levels, values, cov, degree)))
    out.mkdir(exist_ok=True, parents=True)
    for key, vals in (("rates", rows), ("fixed", fixed), ("joint", combined), ("cov", matrices)):
        if vals:
            write_csv(out/f"first_replay_{key}.csv", vals)


def arg(text):
    tag, r, ks = text.split(":")
    return tag, int(r), list(map(int, ks.split(",")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("series", nargs="+", type=arg, help="LHE_tag:nrep:shower_levels")
    a = parser.parse_args()
    run(a.work, a.series, a.out)
