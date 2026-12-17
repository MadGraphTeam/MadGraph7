#!/usr/bin/env python3
"""Repeat the Higgs intercept tests on independent hard and shower seeds."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from weighted_moments import chi, csvrows, tree, write
import weak_shapes as shapes
import weak_limit as weak


def campaign(folder, benchmark):
    def read(key):
        return [r for r in csvrows(folder/f"first_weak_{key}.csv")
                if r["tag"] in tags]
    tags = {r["tag"] for r in csvrows(folder/"first_weak_inputs.csv")
            if r["process"] == "higgs" and r["mode"] == "3"}
    cfg, meta, rows = read("inputs"), read("summary"), read("resolved")
    if not all(len(part) == len(tags) for part in [cfg, meta]) or not tags:
        raise ValueError("missing or repeated inputs")
    list(weak.compare(cfg, meta, rows, csvrows(benchmark)))
    samples = {}
    for c in cfg:
        t = c["tag"]
        m, = (v for v in meta if v["tag"] == t)
        if int(c["events"]) != int(m["n"]) or int(m["failed"]) or int(m["flagged"]):
            raise ValueError("incomplete archive")
        for stage in ("LHE", "PS"):
            values = [r for r in rows if r["tag"] == t and r["stage"] == stage and r["var"] == "h_pt"]
            x = shapes.spectrum(values, m, shapes.HARD, 3)
            if np.any(x[3]):
                raise ValueError("bound correction needs a separate test")
            samples[int(c["level"]), stage] = int(m["n"]), x
    return cfg, meta, samples


def independent(runs):
    for index, col in ((0, "seed"), (0, "lhe"), (0, "tag"), (1, "seed")):
        ids = [r[col] for run in runs for r in run[index]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"non-independent {col}")


def pool(estimates):
    """Fixed weights from run sizes, never the measured errors or signs."""
    if len({s[0] for n, s in estimates}) != 1 or any(n <= 0 for n, s in estimates):
        raise ValueError("different coupling levels or empty sample")
    total = sum(n for n, _ in estimates)
    def combine(i, power):
        return sum((n/total)**power*s[i] for n, s in estimates)
    return (estimates[0][1][0], combine(1, 1), combine(2, 2), combine(3, 1), combine(4, 0))


def integrals(folder):
    bins = [r for r in csvrows(folder/"first_weighted_bins.csv") if r["spectrum"] == "hard"]
    matrices = csvrows(folder/"first_weighted_cov.csv")
    out = {}
    for k in set(r["level"] for r in bins):
        b = {int(r["low"]): r for r in bins if r["level"] == k}
        c = {(int(r["low"]), int(r["low2"])): float(r["pb2"]) for r in matrices
             if r["level"] == k and r["quantity"] == "control"}
        cuts = shapes.HARD
        cov = np.array([[c[i, j] for j in cuts] for i in cuts])
        ctrl = np.array([float(b[t]["control"]) for t in cuts])
        errors = np.array([float(b[t]["control_se"]) for t in cuts])
        if not np.allclose(np.diag(cov), errors**2, rtol=1e-8, atol=1e-14):
            raise ValueError("inconsistent control moment")
        out[int(k)] = ctrl, cov
    return out


def analyse(original, repeat, weighted, benchmark):
    runs = [campaign(f, benchmark) for f in [original, repeat]]
    independent(runs)
    controls = integrals(weighted)
    real, rcov = tree(benchmark, shapes.HARD, False)
    tests, shapes_out, rates = [], [], []
    for stage in ["LHE", "PS"]:
        first, second = [r[2] for r in runs]
        if set(second) != {(k, s) for k in [4, 5, 6] for s in ["LHE", "PS"]}:
            raise ValueError("repeat levels must cover 4, 5 and 6")
        for k in [4, 5, 6]:
            x1, x2 = [v[k, stage][1] for v in [first, second]]
            tests.append(dict(stage=stage, level=k, sample="replica", target="first",
                              chi2=chi(x2[1]-x1[1], x1[2]+x2[2]), dof=len(real)))
        for sample in ["first", "replacement", "both"]:
            series = []
            offsets, variances = [], []
            for k in range(6, 1, -1):
                entries = [first[k, stage]]
                if k >= 4 and sample != "first":
                    entries = ([] if sample == "replacement" else entries)+[second[k, stage]]
                point = pool(entries)
                series.append(point)
                _, val, cov, _, _ = point
                ctrl, ccov = controls[k]
                if stage == "LHE":
                    offsets.append(val-ctrl)
                    variances.append(cov+ccov-rcov)
                    tests.append(dict(stage=stage, level=k, sample=sample, target="control",
                                      chi2=chi(val-ctrl, cov+ccov), dof=len(real)))
                for i, low in enumerate(shapes.HARD):
                    rates.append(dict(stage=stage, level=k, sample=sample, n=sum(x[0] for x in entries),
                                      low=low, pb=val[i], se_pb=np.sqrt(cov[i, i]),
                                      control=ctrl[i], control_se=np.sqrt(ccov[i, i])))
            if offsets:
                # The independent real input is reused at every coupling.
                full = np.tile(rcov, (len(offsets), len(offsets)))
                for i, var in enumerate(variances):
                    sl = slice(i*len(real), (i+1)*len(real))
                    full[sl, sl] += var
                tests.append(dict(stage=stage, level="all", sample=sample, target="control",
                                  chi2=chi(np.concatenate(offsets), full), dof=len(full)))
            for degree, data in ((1, series), (2, series), (1, series[:-1]), (2, series[:-1])):
                stats, _, _ = shapes.fit(data, real, rcov, degree)
                shapes_out.append(dict(stage=stage, sample=sample, **stats))
    return tests, shapes_out, rates


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ["original", "repeat", "integrands", "out"]:
        p.add_argument(option, type=Path)
    p.add_argument("--benchmark", type=Path, default=HERE.parent/"real_control/higgs/results_prod.csv")
    a = p.parse_args()
    results = analyse(a.original, a.repeat, a.integrands, a.benchmark)
    a.out.mkdir(exist_ok=True, parents=True)
    for key, rows in zip(["tests", "fits", "bins"], results):
        write(a.out/f"first_replica_{key}.csv", rows)
