#!/usr/bin/env python3
"""Scale the coupling at fixed PDFs and inspect the low-recoil coefficient.

All estimates are before unweighting at lepton-pair recoil equal to emitted
parton kT. R_res includes every real with no Born and every real above the
underlying Born resolution floor. It can differ from R even at kT above
1 GeV for a heavy incoming Born flavour. F0 includes the ISR restoration.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"integrand")]
from low_integrand import EDGES
import restored_analysis as ra


def maps(cumulative):
    r, f0, y, f, w, c, _ = np.eye(63).reshape(7, 9, 63)[:, 1:]
    # At fixed scales the full target (before multiplying by survival)
    # includes the mass removed by the soft ISR regulator. C measures it.
    vectors = dict(R_res=r, C=c, F0=f0, Y=y, first=y+f0, xy=y+f0-r,
                   no_restore=y+f0-c, W=w, F=f, full=w+f,
                   rem_w=w-y, rem_f=f-f0, rem=w+f-y-f0)
    if cumulative:
        return {n: np.cumsum(a[::-1], axis=0)[::-1] for n, a in vectors.items()}
    return vectors


def inspect(folder, seen):
    cfg = json.loads((folder/"axis.json").read_text())
    if (tuple(cfg["edges"]) != EDGES
            or cfg["driver"] != ra.driver.sha(HERE/"low_integrand.py")):
        raise ValueError("incompatible axis or measurement")
    src = folder/"copy/SubProcesses/deltar_local.f"
    if src.exists() and cfg["code"] != ra.driver.sha(src):
        raise ValueError("changed instrumented source")
    m, n, mean, cov = ra.channel_moments(folder, seen)
    if m["process"] != "dy" or len(m["channels"]) != 8:
        raise ValueError("missing DY channel")
    return m["level"], n, mean, cov


def write(out, name, rows):
    if not rows:
        return
    out.mkdir(exist_ok=True, parents=True)
    with (out/f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyse(folders, out):
    by_level, used = {}, set()
    for folder in folders:
        k, n, y, c = inspect(folder, used)
        by_level.setdefault(k, []).append((n, y, c))
    levels = sorted(by_level, reverse=True)
    values, fits, tests = [], [], []
    series = {}
    for kind, cumul in (("threshold", True), ("bin", False)):
        for k in levels:
            scans = by_level[k]
            count = sum(n for n, *_ in scans)
            y = sum(n*a for n,a,_ in scans)/count
            cov = sum(n*n*c for n,_,c in scans)/count**2
            pred = {name: (a@y, a@cov@a.T) for name,a in maps(cumul).items()}
            x,c = pred["xy"]
            tests.append(dict(kind=kind, level=k, draws=count, test="Y+F0-R_res",
                              chi2=float(x@np.linalg.solve(c,x)), df=len(x)))
            for i, edge in enumerate(EDGES):
                meta = dict(kind=kind, lo=edge, hi=EDGES[i+1] if not cumul and i+1<len(EDGES) else "")
                row = dict(meta, level=k, draws=count)
                for name, (a, b) in pred.items():
                    val, err = a[i], np.sqrt(max(0., b[i, i]))
                    row[name] = val
                    row[name+"_se"] = err
                    if name in ("rem", "rem_w", "rem_f", "xy"):
                        series.setdefault((kind, i, name), []).append((val, err))
                values.append(row)
    for (kind, i, name), vals in series.items():
        y, e = np.array(vals).T
        if np.min(e) <= 0:
            continue
        for degree, n in ((1, 3), (2, 4), (2, 5), (3, 6)):
            if len(y) < n:
                continue
            x, se, chi = ra.intercept(levels[:n], y[:n], np.diag(e[:n]**2), degree)
            fits.append(dict(kind=kind, lo=EDGES[i], term=name,
                             levels=" ".join(map(str, levels[:n])), degree=degree,
                             intercept=x, error=se, pull=x/se, chi2=chi, df=n-degree-1))
    write(out, "values", values)
    write(out, "fits", fits)
    write(out, "checks", tests)
    for test in tests:
        if test["kind"] == "bin":
            print(test)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    analyse(args.folders, args.output)
