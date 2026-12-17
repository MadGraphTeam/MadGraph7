#!/usr/bin/env python3
"""Test the Δ weak-shower limit against separately measured H and B K.

Use signed, absolute rates. Do not estimate H by subtracting a fitted
counterterm from the same R used to test the extrapolation.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from br_analyse import CUTS
from distributions import write_csv
from weak_limit import read as stream


def read(path):
    return list(stream(path))


def matrices(rows, proc):
    result = defaultdict(list)
    for r in rows:
        if r["process"] == proc:
            result[r["term"]].append(r)
    out = {}
    for key, v in result.items():
        if not np.array_equal([int(x["cut"]) for x in v], CUTS):
            raise ValueError(f"{key} cut mismatch or duplicate")
        m = np.array([float(x["pb"]) for x in v])
        c = np.array([[float(x[f"cov_{int(k)}"]) for k in CUTS] for x in v])
        se = np.array([float(x["se_pb"]) for x in v])
        if (not np.isfinite(m).all() or not np.allclose(c, c.T) or
                not np.allclose(np.diag(c), se**2) or np.linalg.eigvalsh(c).min() < -1.e-9):
            raise ValueError(f"{key} invalid covariance")
        out[key] = m, c
    return out


def table(rows, proc):
    out = matrices(rows, proc)
    if not np.allclose(out["H"][0]+out["M"][0]+out["H_zero"][0], out["R"][0],
                       atol=1e-9, rtol=1e-10):
        raise ValueError("H + M does not give the recorded real")
    return out


def combine(a, b, sign=1):
    """Independent experiments only."""
    return a[0]+sign*b[0], a[1]+b[1]


def chi(delta, cov):
    np.linalg.cholesky(cov)
    return delta @ np.linalg.solve(cov, delta)


def transition(edges):
    """Transform from cumulative rates to adjacent bins plus overflow."""
    edges = np.asarray(edges)
    if not np.isin(edges, CUTS).all() or not np.all(np.diff(edges) > 0):
        raise ValueError("bad thresholds")
    a = np.eye(len(CUTS))[np.searchsorted(CUTS, edges)]
    a[:-1] -= a[1:].copy()
    return a


def ratio(num, den):
    """Percent difference in units of an independent real-emission rate."""
    v, c = num
    r, e = den
    if not np.all(r > 0):
        raise ValueError("positive benchmark required")
    a, b = 100./r, 100.*v/r**2
    return v*a, c*np.outer(a, a)+e*np.outer(b, b)


def read_fit(rows, matrix):
    order = sorted(rows, key=lambda r: int(r["low"]))
    edges = [int(r["low"]) for r in order]
    if not np.array_equal([float(x["high"]) for x in order], edges[1:]+[float("inf")]):
        raise ValueError("non-contiguous bins")
    m = np.array([float(r["intercept_pb"]) for r in order])
    lookup = {(int(r["low_i"]), int(r["low_j"])): float(r["fit_cov_pb2"]) for r in matrix}
    if len(matrix) != len(lookup) or len(matrix) != len(edges)*(len(edges)+1)//2:
        raise ValueError("fit covariance has wrong dimension")
    c = np.array([[lookup[min(i, j), max(i, j)] for j in edges] for i in edges])
    if not np.allclose(np.diag(c), np.square([float(r["se_pb"]) for r in order])) or not np.allclose(c, c.T):
        raise ValueError("fit covariance mismatch")
    return edges, m, c


def shape_checks(proc, exp, bins, matrix):
    """Both methods, plus the difference using independent event sets."""
    def key(r):
        return (int(r["start"]), int(r["degree"]), float(r["highest"]))
    def relevant(r):
        return r["process"] == proc and r["stage"] == "PS"
    def select(rows, k, mode):
        return [r for r in rows if relevant(r) and key(r) == k and int(r["mode"]) == mode]
    tests, detail = [], []
    for k in sorted(set(key(x) for x in bins if relevant(x))):
        spec = dict(process=proc, start=k[0], degree=k[1], highest=k[2])
        results = {}
        for mode in (0, 3):
            group = select(bins, k, mode)
            if not group:
                continue
            edges, m, cov = read_fit(group, select(matrix, k, mode))
            results[mode] = edges, m, cov
        if 3 in results and 0 in results:
            a, b = results[3], results[0]
            if a[0] != b[0]:
                raise ValueError("different thresholds for the two methods")
            results["3-0"] = a[0], a[1]-b[1], a[2]+b[2]
        for mode, (edges, measured, cov) in results.items():
            a = transition(edges)
            tests_here = {0: ["ref", "tree"], 3: ["tree"], "3-0": ["diff", "null"]}[mode]
            for target in tests_here:
                m, c = exp[target]
                v, e = a @ m, a @ c @ a.T
                d, t = measured-v, cov+e
                names = dict(spec, mode=mode, target=target)
                tests.append(dict(names, chi2=chi(d, t), dof=len(v)))
                for i, edge in enumerate(edges):
                    detail.append(dict(names, low=edge, high=(edges+["inf"])[i+1],
                                       intercept=measured[i], se=np.sqrt(cov[i, i]),
                                       prediction=v[i], error=np.sqrt(max(e[i, i], 0.)),
                                       pull=d[i]/np.sqrt(t[i, i])))
    return tests, detail


def predictions(coef, benchmark):
    m = np.array([float(r["sigma_fixed_pb"]) for r in benchmark])
    e = np.array([float(r["err_pb"]) for r in benchmark])
    if not np.array_equal([float(r["cut_GeV"]) for r in benchmark], CUTS):
        raise ValueError("reordered or missing reference")
    tree = m, np.diag(e*e)
    ref = combine(coef["H"], coef["p13"])
    exp = dict(coef, tree=tree, ref=ref, diff=combine(tree, ref, -1),
               null=(0.*m, np.zeros_like(tree[1])))
    for name in ("p13", "p15", "p13fz", "p15fz", "actual"):
        exp[name+"_gap"] = ratio(combine(coef[name], coef["M"], -1), tree)
    exp["common_gap"] = ratio(combine(coef["p15fz"], coef["M_B"], -1), tree)
    exp["uniform_gap"] = ratio(combine(coef["uniform_p15fz"], coef["M_B"], -1), tree)
    return exp


def run(measurements, archive, out, procs):
    real = HERE.parent/"real_control"
    tree = read(real/"results_prod.csv")+read(real/"higgs/results_prod.csv")
    fits, bins, cov = [read(archive/("first_weak_"+name+".csv"))
                       for name in ("limits", "shape_bins", "shape_cov")]
    all_rows, cumulative, checks, detail = [], [], [], []
    for proc in procs:
        if measurements.is_file():
            rows = [r for r in read(measurements) if r["process"] == proc]
        else:
            rows = read(measurements/(proc+".csv"))
        all_rows.extend(rows)
        pred = predictions(table(rows, proc), [r for r in tree if r["proc"] == proc])
        tests, points = shape_checks(proc, pred, bins, cov)
        if not tests:
            raise ValueError(f"no {proc} tests")
        checks.extend(tests)
        detail.extend(points)
        for i, cut in enumerate(CUTS):
            rec = dict(process=proc, cut=int(cut))
            for name, (m, c) in pred.items():
                if name == "null":
                    continue
                rec[name], rec[name+"_se"] = m[i], np.sqrt(max(c[i, i], 0.))
            for mode, target in ((0, "ref"), (3, "tree")):
                for degree in (1, 2):
                    f, = [r for r in fits if r["process"] == proc and r["stage"] == "PS"
                          and int(r["mode"]) == mode and int(r["degree"]) == degree
                          and int(r["cut_GeV"]) == cut]
                    name = ("delta" if mode == 0 else "local")+str(degree)
                    m, err = float(f["intercept_pb"]), float(f["error_pb"])
                    rec[name], rec[name+"_se"] = m, err
                    rec[name+"_pull"] = (m-rec[target])/np.hypot(err, rec[target+"_se"])
            cumulative.append(rec)
            if cut == 30:
                print(proc, *(f"{k}={rec[k]:.4g}({rec[k+'_se']:.3g})"
                          for k in ("ref", "delta1", "tree", "local1", "p13_gap", "common_gap")))
    out.mkdir(exist_ok=True, parents=True)
    for name, data in (("moments", all_rows), ("cuts", cumulative), ("tests", checks), ("bins", detail)):
        write_csv(out/f"first_response_{name}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("processes", nargs="+", choices=["dy", "higgs", "top"])
    a = p.parse_args()
    run(a.measurements, a.archive, a.out, a.processes)
