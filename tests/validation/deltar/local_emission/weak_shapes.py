#!/usr/bin/env python3
"""Fit the resolved spectrum as the emission coupling is decreased.

Use absolute signed rates in disjoint bins. A common normalization error
and the anticorrelation from a fixed event count affect the entire fit.
LHE and shower samples are deliberately fitted separately. No independent
error is assigned to the difference between these paired measurements.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import weak_limit as weak

# Merge the sparsely populated hard tail. The two low bins diagnose
# logarithmic curvature and are excluded from the primary hard-region fit.
HARD = (30, 50, 75, 100)
FULL = (10, 20) + HARD


def difference(n):
    """D converts cumulative above-cut cross sections to disjoint intervals."""
    return np.eye(n) - np.eye(n, k=1)


def spectrum(rows, summary, cuts, power):
    """Recover the signed covariance exactly for uniform absolute LHE weights."""
    if len({int(r['pt']) for r in rows}) != len(rows):
        raise ValueError("repeated recoil threshold")
    selected = {int(r["pt"]): r for r in rows}
    if not set(cuts).issubset(selected):
        raise ValueError("missing recoil threshold")
    data = [selected[c] for c in cuts]
    col = lambda k: np.array([float(r[k]) for r in data])
    n, j, dj = int(summary["n"]), float(summary["J"]), float(summary["dJ"])
    lam = 2.**(-int(summary["level"]))
    unit = lam**power
    counts = col("resolved")
    means = col("pb")/unit
    if (n <= 1 or j <= 0 or dj < 0 or not np.isfinite([j, dj]).all() or
            counts[0] > n or counts[-1] < 0 or (counts != counts.astype(int)).any() or
            (np.diff(counts) > 0).any() or not 0 < lam <= 1):
        raise ValueError("invalid absolute rate, count or coupling")
    # s_i s_j = 1 when both thresholds pass, even for a negative event.
    second = (j/unit)**2 * np.minimum.outer(counts, counts)/n
    mean2 = np.outer(means, means)
    cov = (second-mean2)/(n-1) + (dj/j)**2 * mean2
    if not np.allclose(np.diag(cov), (col("se_pb")/unit)**2, rtol=2.e-6, atol=1.e-15):
        raise ValueError("inconsistent signed normalization or event variance")
    d = difference(len(cuts))
    bins, signed = d@counts, d@means
    if (bins < 1).any() or (np.abs(signed) > bins*j/n/unit*(1+1.e-6)).any():
        raise ValueError("empty or inconsistent differential bin")
    return lam, signed, d@cov@d.T, d@col("mint_pb")/unit, bins


def fit(samples, tree, tree_cov, degree):
    """Generalized least squares, including correlations between recoil bins."""
    n = len(tree)
    if len(samples) < degree+2 or degree not in (1, 2):
        raise ValueError("need at least one lack-of-fit degree of freedom per bin")
    if len({s[0] for s in samples}) != len(samples):
        raise ValueError("repeated coupling")
    designs, values, shifts = [], [], []
    for x, y, cov, shift, _ in samples:
        if not np.isfinite([y, shift]).all() or not np.isfinite(cov).all():
            raise ValueError("nonfinite differential sample")
        root = np.linalg.cholesky(cov)
        design = np.hstack([x**i*np.eye(n) for i in range(degree+1)])
        designs.append(np.linalg.solve(root, design))
        values.append(np.linalg.solve(root, y))
        shifts.append(np.linalg.solve(root, shift))
    mat, vec = np.vstack(designs), np.concatenate(values)
    cov = np.linalg.inv(mat.T@mat)
    invert = cov@mat.T
    coeff = invert@vec
    change = (invert@np.concatenate(shifts))[:n]
    residual = vec - mat@coeff
    delta = coeff[:n]-tree
    total = cov[:n, :n]+tree_cov
    chi = lambda u: float(u@np.linalg.solve(total, u))
    info = dict(n=len(samples), degree=degree, lowest=min(s[0] for s in samples),
                highest=max(s[0] for s in samples), fit_chi2=float(residual@residual),
                fit_dof=len(vec)-len(coeff), test_chi2=chi(delta), test_dof=n,
                mint_test_chi2=chi(delta+change))
    bins = [dict(real_pb=tree[i], real_se_pb=np.sqrt(tree_cov[i, i]),
                 intercept_pb=coeff[i], se_pb=np.sqrt(cov[i, i]), slope_pb=coeff[i+n],
                 mint_change_pb=change[i], pull=delta[i]/np.sqrt(total[i, i]),
                 min_events=int(min(s[4][i] for s in samples))) for i in range(n)]
    return info, bins, cov[:n, :n]


def analyse(inputs, summaries, resolved, benchmarks, prescription='benchmark'):
    # Perform the same settings, power, sample identity and seed checks as
    # the cumulative measurement before interpreting an extrapolation.
    list(weak.compare(inputs, summaries, resolved, benchmarks, prescription))
    tree = {(r["proc"], int(r["cut_GeV"])): r for r in benchmarks}
    meta = {r["tag"]: r for r in summaries}
    group = defaultdict(lambda: defaultdict(list))
    for row in resolved:
        tag = row["tag"]
        m = meta[tag]
        proc, mode, stage = m["process"], m["mode"], row["stage"]
        if row["var"] == weak.RESOLVED[proc] and (mode == "3" or stage == "PS"):
            group[proc, mode, stage][tag].append(row)
    stats, bins, covariances = [], [], []
    for (proc, mode, stage), tags in sorted(group.items()):
        for cuts in ([HARD] if proc == "jet" else [HARD, FULL]):
            d = difference(len(cuts))
            # The independent real-emission integrations use a separate
            # random stream for each cut. Differencing correlates neighbours.
            exact = d@np.array([float(tree[proc, t]["sigma_fixed_pb"]) for t in cuts])
            tree_cov = d@np.diag([float(tree[proc, t]["err_pb"])**2 for t in cuts])@d.T
            samples = sorted((spectrum(rows, meta[tag], cuts, weak.POWER[proc])
                              for tag, rows in tags.items()), key=lambda s: s[0])
            for degree, data in ((1, samples), (2, samples), (1, samples[:-1])):
                if len(data) < degree+2:
                    continue
                fields, points, cov = fit(data, exact, tree_cov, degree)
                key = dict(process=proc, mode=mode, stage=stage, start=cuts[0])
                stats.append(dict(**key, **fields))
                common = dict(**key, degree=degree, highest=fields["highest"])
                for i, point in enumerate(points):
                    bins.append(dict(**common, low=cuts[i],
                                     high=cuts[i+1] if i+1 < len(cuts) else "inf", **point))
                    for j in range(i, len(cuts)):
                        covariances.append(dict(**common, low_i=cuts[i], low_j=cuts[j],
                                                fit_cov_pb2=cov[i, j], tree_cov_pb2=tree_cov[i, j]))
    return stats, bins, covariances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="archive.py output directory")
    parser.add_argument("--name", default="first_weak")
    parser.add_argument("--benchmark", action="append", type=Path, default=[])
    parser.add_argument('--prescription', choices=weak.PRESCRIPTIONS, default='benchmark')
    args = parser.parse_args()
    tables = [list(weak.read(args.data/f"{args.name}_{k}.csv"))
              for k in ("inputs", "summary", "resolved")]
    files = [HERE/"real_control/results_prod.csv", *args.benchmark]
    out = analyse(*tables, [r for f in files for r in weak.read(f)], args.prescription)
    if not out[0]:
        parser.error("at least three coupling levels are needed")
    for part, rows in zip(("shape_tests", "shape_bins", "shape_cov"), out):
        with (args.data/f"{args.name}_{part}.csv").open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for s in out[0]:
        if s["start"] == HARD[0] and s["highest"] == .25:
            print(("{process} mode {mode} {stage} polynomial {degree}, "
                   "fit {fit_chi2:.2f}/{fit_dof}, intercept vs real {test_chi2:.2f}/{test_dof}, "
                   "bound-adjusted {mint_test_chi2:.2f}").format(**s))


if __name__ == "__main__":
    main()
