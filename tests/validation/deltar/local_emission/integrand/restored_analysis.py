#!/usr/bin/env python3
"""Compare the restored real coefficient before and after unweighting.

Each draw includes all real and projected X folds and both Poisson lists.
Use the same random points in W+F and its leading real estimator. Their
difference D has small variance. Compare against an independent tree result
only after the separate Y+F0 and R_X tests. Input energies and rates in GeV
and pb. No parton-shower observable enters these pre-shower checks.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import restored_moments as driver
import weighted_moments as mw
from weak_shapes import HARD, difference, spectrum, weak


def channel_moments(src, used):
    meta = json.loads((src / "run.json").read_text())
    proc, k = meta["process"], meta["level"]
    channels = meta["channels"]
    if (proc not in driver.KINDS or not 1 <= k <= 11
            or meta["pins"] != driver.PIN or meta["procedure"] != driver.sha(driver.probe.PROCEDURE)
            or meta["points"] < 100 or meta["iterations"] < 2):
        raise ValueError("wrong export or sampling procedure")
    names = [row["name"] for row in channels]
    if (len(names) != len(set(names))
            or {str(Path(name).parent) for name in names} != set(driver.KINDS[proc])):
        raise ValueError("unexpected subprocesses")
    estimates = []
    for i, row in enumerate(channels):
        if row["seed"] in used or row["seed"] != meta["seed"] + i:
            raise ValueError("reused or inconsistent integration seed")
        used.add(row["seed"])
        path = src / row["data"]
        if (row["data"] != f"c{i}.dat.gz" or driver.sha(path) != row["digest"]
                or path.with_suffix("").exists()):
            raise ValueError("unverified MINT moments")
        obs = mw.read_moments(path.with_suffix(""), meta["iterations"])
        if obs.n != meta["points"] * meta["iterations"]:
            raise ValueError("unexpected draw count")
        estimates.append(obs)
    # GF channels are disjoint integrals, not replications of the same one.
    norm = (2.**-k)**weak.POWER[proc]
    return (meta, sum(o.n for o in estimates), sum(o.mean for o in estimates)/norm,
            sum(o.covariance for o in estimates)/norm**2)


def tree(proc, cuts):
    base = HERE.parent / "real_control"
    if proc in ("jet", "higgs"):
        base /= proc
    rows = [r for r in mw.csvrows(base/"results_prod.csv")
            if r["proc"] == proc and int(r["cut_GeV"]) in cuts]
    if (tuple(int(r["cut_GeV"]) for r in rows) != tuple(cuts)
            or any(int(r["lambda_power"]) != weak.POWER[proc] for r in rows)):
        raise ValueError("different real benchmark")
    return (np.array([float(r["sigma_fixed_pb"]) for r in rows]),
            np.diag([float(r["err_pb"])**2 for r in rows]))


def sample(folder, proc, level, cuts, used):
    cfg, = (r for r in mw.csvrows(folder/"first_fixed_inputs.csv") if
            (r["process"], r["mode"], r["level"]) == (proc, "3", str(level)))
    tag = cfg["tag"]
    if (weak.variation(cfg, "restored") or cfg["lhe"] in used or int(cfg["seed"]) in used
            or int(cfg["folds"]) != 2 or cfg["fixed_scales"] != "False"
            or (proc == "jet" and float(cfg["ptj"]) != 30)):
        raise ValueError("event input mismatch or duplicate sample")
    used.update((cfg["lhe"], int(cfg["seed"])))
    summ, = (r for r in mw.csvrows(folder/"first_fixed_summary.csv") if r["tag"] == tag)
    if ((summ["process"], summ["level"], summ["mode"], summ["n"])
            != (proc, str(level), "3", cfg["events"])):
        raise ValueError("wrong matched sample")
    rows = [r for r in mw.csvrows(folder/"first_fixed_resolved.csv")
            if r["tag"] == tag and r["stage"] == "LHE" and r["var"] == weak.RESOLVED[proc]]
    _, signed, cov, shift, counts = spectrum(rows, summ, cuts, weak.POWER[proc])
    return tag, int(summ["n"]), signed, cov, shift, counts


def stack(estimates, common):
    """Independent level errors plus the same reference error at every level."""
    n, d = len(estimates), len(common)
    cov = np.kron(np.ones((n, n)), common)
    for i, (_, c) in enumerate(estimates):
        sl = slice(i*d, (i+1)*d)
        cov[sl, sl] += c
    return np.concatenate([x for x, _ in estimates]), cov


def intercept(levels, values, cov, degree):
    design = np.vander(2.**-np.asarray(levels, dtype=float), degree+1, increasing=True)
    coef_cov = np.linalg.inv(design.T @ np.linalg.solve(cov, design))
    coeff = coef_cov @ design.T @ np.linalg.solve(cov, values)
    return coeff[0], np.sqrt(coef_cov[0, 0]), mw.chi(values-design @ coeff, cov)


def project(m, c, cuts, cumulative):
    return {name: (mat@m, mat@c@mat.T)
            for name, mat in mw.matrices(cuts, cumulative).items()}


def analyse(paths, events=()):
    used, rows, tests, fits, checks = set(), [], [], [], {}
    scans = [channel_moments(p, used) for p in paths]
    proc, = {m["process"] for m, *_ in scans}
    scans.sort(key=lambda scan: scan[0]["level"])
    levels = [meta["level"] for meta, *_ in scans]
    if (len(set(levels)) != len(levels) or
            len({tuple(r["name"] for r in m["channels"]) for m, *_ in scans}) != 1):
        raise ValueError("duplicate level or differing channel lists")
    for kind, cuts, cumul in (("hard", HARD, False), ("cuts", mw.CUTS, True)):
        tr, terr = tree(proc, cuts)
        d = np.eye(len(cuts)) if cumul else difference(len(cuts))
        tr, terr = d@tr, d@terr@d.T
        common = dict(process=proc, spectrum=kind)
        checks, samples = {}, []
        event_id = set(used)
        for meta, n, mean, cov in scans:
            k = meta["level"]
            pred = project(mean, cov, cuts, cumul)
            rem, cr = pred["rem"]
            pred.update(tree=(tr, terr), predicted=(tr+rem, terr+cr))
            key = dict(common, tag=meta["source"], level=k, lam=2.**-k,
                       channels=len(meta["channels"]), draws=n)
            for name in ("rx", "first", "xy", "full"):
                x, c = pred[name]
                checks.setdefault(name, []).append((x if name == "xy" else x-tr, c))
            for label, path in events:
                if label in pred:
                    raise ValueError("duplicate or reserved sample name")
                tag, nn, x, c, shift, counts = sample(path, proc, k, cuts, event_id)
                a = np.triu(np.ones_like(c)) if cumul else np.eye(len(cuts))
                x, c, shift, counts = a@x, a@c@a.T, a@shift, a@counts
                key[label+"_tag"], key[label+"_events"] = tag, nn
                pred[label] = x, c
                pred[label+"_shift"] = shift, np.zeros_like(c)
                pred[label+"_count"] = counts, np.zeros_like(c)
                checks.setdefault(label, []).append((x-tr-rem, c+cr))
                checks.setdefault(label+"_corrected", []).append((x+shift-tr-rem, c+cr))
            samples.append(pred)
            for i, cut in enumerate(cuts):
                row = dict(key, cut=cut, end=cuts[i+1] if not cumul and i+1 < len(cuts) else "")
                for name, (x, c) in pred.items():
                    row[name] = float(x[i])
                    if not name.endswith(("_shift", "_count")):
                        row[name+"_se"] = float(np.sqrt(c[i, i]))
                for name in checks:
                    x, c = checks[name][-1]
                    var = c[i, i] + (0 if name == "xy" else terr[i, i])
                    if var <= 0 and abs(x[i]) > 1.e-13:
                        raise ValueError("finite discrepancy without fluctuations")
                    row[name+"_pull"] = float(x[i]/np.sqrt(var)) if var > 0 else ""
                rows.append(row)
        if kind == "hard":
            for name, estimates in checks.items():
                y, c = stack(estimates, 0*terr if name == "xy" else terr)
                tests.append(dict(common, test=name, levels=" ".join(map(str, levels)),
                                  chi2=mw.chi(y, c), df=len(y),
                                  max_pull=np.max(np.abs(y/np.sqrt(np.diag(c))))))
        elif len(scans) >= 3:
            for i, cut in enumerate(cuts):
                for name in ("rem", "first", "full") + tuple(label for label, _ in events):
                    estimates = [(p[name][0][i:i+1], p[name][1][i:i+1, i:i+1]) for p in samples]
                    y, c = stack(estimates, np.zeros((1, 1)))
                    if np.any(np.diag(c) <= 0):
                        continue  # outside the sampled hazard support
                    for degree in (1, 2):
                        if len(scans) <= degree+1:
                            continue
                        val, se, chi = intercept(levels, y, c, degree)
                        target = 0 if name == "rem" else tr[i]
                        err = 0 if name == "rem" else terr[i, i]
                        fits.append(dict(common, cut=cut, test=name, degree=degree, value=val,
                                         se=se, target=target, pull=(val-target)/np.hypot(se, np.sqrt(err)),
                                         chi2=chi, df=len(levels)-degree-1))
    return rows, tests, fits


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("scans", nargs="+", type=Path)
    ap.add_argument("--events", nargs=2, action="append", default=[], metavar=("LABEL", "PATH"))
    a = ap.parse_args()
    bins, checks, fits = analyse(a.scans, [(n, Path(p)) for n, p in a.events])
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("bins", bins), ("tests", checks), ("fits", fits)):
        if data:
            mw.write(a.out/f"first_moments_{name}.csv", data)
