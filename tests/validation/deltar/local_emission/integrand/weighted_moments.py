#!/usr/bin/env python3
"""Separate tree, integration noise and the matching correction at fixed coupling.

Run on independent imode-1 replays. Each statistical observation consists of
one complete MINT draw. All bins, all X folds and both lists are correlated.
"""
import argparse
import csv
import gzip
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import weak_shapes as shapes

CUTS = (10, 20, 30, 50, 75, 100, 150, 200)
N = 9 * 7
# R_X, F_X before survival, leading Y real, F after survival, W, H*, S0
VECTORS = {
    "rx":      (1, 0, 0, 0, 0, 0, 0),
    "f0":      (0, 1, 0, 0, 0, 0, 0),
    "y":       (0, 0, 1, 0, 0, 0, 0),
    "f":       (0, 0, 0, 1, 0, 0, 0),
    "w":       (0, 0, 0, 0, 1, 0, 0),
    "h":       (0, 0, 0, 0, 0, 1, 0),
    "first":   (0, 1, 1, 0, 0, 0, 0),
    "xy":      (-1, 1, 1, 0, 0, 0, 0),
    "full":    (0, 0, 0, 1, 1, 0, 0),
    "rem":     (0, -1, -1, 1, 1, 0, 0),
    "rem_f":   (0, -1, 0, 1, 0, 0, 0),
    "rem_w":   (0, 0, -1, 0, 1, 0, 0),
}


@dataclass
class Moments:
    n: int
    mean: np.ndarray
    covariance: np.ndarray
    largest: np.ndarray

    def projection(self, matrix, lam):
        x = matrix / lam**3
        return x @ self.mean, x @ self.covariance @ x.T


def read_iteration(rows):
    n, ab, sg = rows[0].split()
    n, ab, sg = int(n), float(ab), float(sg)
    payload = np.array([[float(x) for x in row.split()] for row in rows[1:]])
    if payload.shape != (N + 2, N) or n <= 1 or not np.isfinite(payload).all():
        raise ValueError("invalid draw moments")
    if not np.isfinite([ab, sg]).all() or ab <= 0 or abs(sg) > ab * (1 + 1e-10):
        raise ValueError("invalid integral")
    sums, largest, second = payload[0], payload[1], payload[2:]
    mean = sums / n
    cov = (second / n - np.outer(mean, mean)) / (n - 1)
    atol = 1e-11 * max(abs(np.diag(cov)).max(), 1e-50)
    if (not np.array_equal(second, second.T) or np.linalg.eigvalsh(cov)[0] < -atol
            or np.any(np.abs(mean) > largest * (1 + 1e-12)) or np.any(largest < 0)):
        raise ValueError("inconsistent second moments")
    vectors = mean.reshape(7, 9)
    if abs(vectors[[3, 4, 6]].sum() - sg) > 1e-8 * ab or np.any(vectors[6, 1:]):
        raise ValueError("W + F + S0 or empty-state support")
    return Moments(n, mean, cov, largest)


def read_moments(path, expected):
    if path.exists():
        raw = path.read_text().splitlines()
    else:
        with gzip.open(str(path)+".gz", "rt") as f:
            raw = f.read().splitlines()
    stride = N + 3
    if len(raw) != stride * expected or not raw:
        raise ValueError("incomplete MINT replay")
    chunks = [read_iteration(raw[i:i + stride]) for i in range(0, len(raw), stride)]
    # Average with predetermined draw counts. No error-based iteration selection.
    n = sum(c.n for c in chunks)
    return Moments(n, sum(c.n * c.mean for c in chunks) / n,
                   sum(c.n**2 * c.covariance for c in chunks) / n**2,
                   np.maximum.reduce([c.largest for c in chunks]))


def matrices(cuts, cumulative):
    rows = np.array([[float(j > CUTS.index(c)) for j in range(9)] for c in cuts])
    if not cumulative:
        rows = shapes.difference(len(cuts)) @ rows
    return {key: np.kron(vector, rows) for key, vector in VECTORS.items()}


def chi(x, cov):
    lower = np.linalg.cholesky(cov)
    v = np.linalg.solve(lower, x)
    return float(v @ v)


def csvrows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        raise ValueError("empty " + str(path))
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def tree(path, cuts, cumulative):
    selected = [r for r in csvrows(path) if r["proc"] == "higgs" and int(r["cut_GeV"]) in cuts]
    if tuple(int(r["cut_GeV"]) for r in selected) != cuts or any(r["lambda_power"] != "3" for r in selected):
        raise ValueError("wrong independent real-emission input")
    t = np.array([float(r["sigma_fixed_pb"]) for r in selected])
    cov = np.diag([float(r["err_pb"])**2 for r in selected])
    d = np.eye(len(cuts)) if cumulative else shapes.difference(len(cuts))
    return d @ t, d @ cov @ d.T


def event_sample(folder, tag, cuts, stage, cumulative, k):
    summ, = (r for r in csvrows(folder / "first_weak_summary.csv") if r["tag"] == tag)
    if summ["process"] != "higgs" or summ["mode"] != "3" or int(summ["level"]) != k:
        raise ValueError("wrong matched sample")
    rows = [r for r in csvrows(folder / "first_weak_resolved.csv")
            if r["tag"] == tag and r["stage"] == stage and r["var"] == "h_pt"]
    _, y, c, shift, _ = shapes.spectrum(rows, summ, cuts, 3)
    if np.any(shift):
        raise ValueError("event sample needs a separate bound correction")
    a = np.triu(np.ones_like(c)) if cumulative else np.eye(len(cuts))
    return a @ y, a @ c @ a.T


def analyse(paths, benchmark, events=None):
    bins, stats, moments = [], [], []
    used = set()
    for src in paths:
        m = json.loads((src / "provenance.json").read_text())
        k, tag = m["level"], m["export"]
        if m["seed"] in used or not 1 <= k <= 11:
            raise ValueError("repeated seed or invalid level")
        used.add(m["seed"])
        obs = read_moments(src / "integrands.dat", m["iterations"])
        if obs.n != m["points"] * m["iterations"]:
            raise ValueError("unexpected MINT statistics")
        lam = 2.**-k
        common = dict(tag=tag, level=k, lam=lam, seed=m["seed"], draws=obs.n)
        for name, cuts, cumul in [("hard", shapes.HARD, False), ("cuts", CUTS, True)]:
            key = dict(common, spectrum=name)
            truth, err = tree(benchmark, cuts, cumul)
            projs = {col: obs.projection(mat, lam) for col, mat in matrices(cuts, cumul).items()}
            rem, rem_cov = projs["rem"]
            projs["tree"] = (truth, err)
            projs["control"] = (truth + rem, err + rem_cov)
            if events:
                for stage in ("LHE", "PS"):
                    projs[stage] = event_sample(events, tag, cuts, stage, cumul, k)
            for i, cut in enumerate(cuts):
                row = dict(key, low=cut, high="inf" if cumul or cut == cuts[-1] else cuts[i+1])
                for col, (x, cov) in projs.items():
                    row[col] = x[i]
                    row[col+"_se"] = np.sqrt(max(0., cov[i, i]))
                if events:
                    for target in ("full", "control"):
                        row["lhe_vs_"+target] = (row["LHE"]-row[target])/np.hypot(row["LHE_se"], row[target+"_se"])
                row.update(coef=rem[i]/lam, coef_se=row["rem_se"]/lam)
                bins.append(row)
            if cumul:
                continue
            checks = [("rx", "tree"), ("first", "tree"), ("xy", "zero")]
            if events:
                checks += [("LHE", "full"), ("LHE", "control")]
            for a, b in checks:
                x, cov = projs[a]
                if b != "zero":
                    x, cov = x - projs[b][0], cov + projs[b][1]
                stats.append(dict(key, left=a, right=b, chi2=chi(x, cov), dof=len(x)))
            for left, (x, cov) in projs.items():
                for i, threshold in enumerate(cuts):
                    for j, other in enumerate(cuts):
                        moments.append(dict(key, quantity=left, low=threshold, low2=other, pb2=cov[i, j]))
    return bins, stats, moments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=HERE.parent/"real_control/higgs/results_prod.csv")
    parser.add_argument("--events", type=Path, help="optional archive with first_weak_* tables")
    opts = parser.parse_args()
    bins, stats, cov = analyse(opts.directories, opts.benchmark, opts.events)
    opts.out.mkdir(parents=True, exist_ok=True)
    for suffix, rows in [("bins", bins), ("tests", stats), ("cov", cov)]:
        write(opts.out / f"first_weighted_{suffix}.csv", rows)
    for r in bins:
        if r["spectrum"] == "cuts" and r["low"] == 30:
            print("{tag}  R={rx:.5g} ± {rx_se:.2g}  XY={xy:.4g} ± {xy_se:.2g}  "
                  "D/lambda={coef:.4g} ± {coef_se:.2g}  R+D={control:.5g} ± {control_se:.2g}".format(**r))
    for r in stats:
        print("{tag} {left} vs {right}  {chi2:.2f}/{dof}".format(**r))


if __name__ == "__main__":
    main()
