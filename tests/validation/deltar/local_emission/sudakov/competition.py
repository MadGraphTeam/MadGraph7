#!/usr/bin/env python3
"""Attribute the probability of the first emission to initial and final legs.

One observation is a Born state with both MG lists and all shower starts.
No sample of winners is needed for the MG estimate. Marks of a shared site
are mutually exclusive, including when their ordering scales differ.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import average, read_trials, selections, sha, validate


def winners(site, leg, q, k):
    """Return the first-emission probability at each mark, in original order."""
    if (not len(k) == len(q) == len(leg) == len(site) or
            not np.isfinite(k).all() or np.any(k < 0) or
            not np.isfinite(q).all() or np.any(q <= 0)):
        raise ValueError("invalid mark")
    if not len(k):
        return k.copy()
    # Sort by site and decreasing scale. The conditional chance of passing
    # this mark is k divided by the mass left at that site, not by the
    # survival probability of the other sites.
    order = np.lexsort((-q, site))
    starts = np.r_[True, np.diff(site[order]) != 0]
    if np.any((np.diff(leg[order]) != 0) & ~starts[1:]):
        raise ValueError("one site attached to two legs")
    sums = np.cumsum(k[order])
    prior = np.r_[0., sums[:-1]]
    spent = prior - prior[starts][np.cumsum(starts)-1]
    eps = 2.e-12
    if np.any(k[order]+spent > 1.+eps):
        raise ValueError("signed hazards are outside this test")
    condition = np.zeros_like(k)
    available = 1.-spent
    condition[order] = np.clip(np.divide(k[order], available, where=available > 0,
                                        out=np.zeros_like(k)), 0., 1.)
    # Compete in decreasing q, with the lower site index winning a tie.
    order = np.lexsort((site, -q))
    before = np.r_[1., np.cumprod(1.-condition[order])[:-1]]
    result = np.empty_like(k)
    result[order] = before * condition[order]
    return result


def scan_lists(marks, variant, thresholds):
    """Per event, give P(first > cut), sum k above cut, separately for ISR/FSR."""
    if (thresholds.ndim != 2 or not np.isfinite(thresholds).all() or np.any(thresholds < 0)
            or marks.ndim != 2 or marks.shape[1] != 7 or variant not in (1, 2, 3)):
        raise ValueError("invalid mark or threshold layout")
    n, nc = thresholds.shape
    for start in range(0, len(marks), 65536):
        part = marks[start:start+65536]
        if (not np.isfinite(part).all() or np.any(part[:, :5] != np.floor(part[:, :5]))
                or np.any(part[:, 1:5] < 1) or np.any(part[:, 1] > 3) or np.any(part[:, 2] > 2)
                or np.any(part[:, 6] < 0)):
            raise ValueError("invalid proposal marks")
    # Split the full array before copying or sorting its smaller blocks.
    e = marks[:, 0]
    if np.any(e[1:] < e[:-1]) or np.any((e < 0) | (e >= n)):
        raise ValueError("invalid Born index")
    begin = np.searchsorted(e, np.arange(n+1))
    p = np.zeros((n, 2, nc, 2))
    rates = np.zeros_like(p)
    for j in range(n):
        rows = marks[begin[j]:begin[j+1]]
        rows = rows[(rows[:, 1] == variant) & (rows[:, 6] > 0)]
        for l in (0, 1):
            row = rows[rows[:, 2] == l+1]
            site, leg, q, k = row[:, 3:].T
            if not len(k):
                continue
            w = winners(site, leg, q, k)
            above = q[:, None] > thresholds[j]
            for f in (0, 1):
                mask = (leg > 2) == f
                p[j, l, :, f] = w[mask] @ above[mask]
                rates[j, l, :, f] = k[mask] @ above[mask]
    return p, rates


def shower(t, kind, thresholds):
    if (t.shape != kind.shape or len(thresholds) != len(t)
            or t.ndim != 2 or not t.shape[1] or not np.isfinite(t).all() or np.any(t < 0)
            or not np.isin(kind, (0, 1, 2)).all() or not np.array_equal(t == 0, kind == 0)):
        raise ValueError("wrong shower size")
    out = np.zeros((*thresholds.shape, 2))
    for j, cut in enumerate(thresholds.T):
        passed = t > cut[:, None]
        for i in (0, 1):
            out[:, j, i] = np.mean(passed & (kind == i+1), axis=1)
    return out


def edges(proc, label, cuts, mask, p, r, py):
    if mask.sum() < 2:
        return
    a, b = p[mask].mean(axis=1), py[mask]
    g = r[mask].mean(axis=1)
    fields = {}
    for i, leg in enumerate(("ISR", "FSR", "total")):
        values = [v[:, :, i] if i < 2 else v.sum(axis=2) for v in (a, b, g)]
        m, s, est = values
        for key, x in zip(("MG", "PY", "rate", "difference"), (m, s, est, m-s)):
            fields[leg+"_"+key], fields[leg+"_"+key+"_se"] = average(x)
    for j, q in enumerate(cuts):
        yield dict(process=proc, subset=label, n=mask.sum(), cut=q,
                   **{name: x[j] for name, x in fields.items()})


def scan(work, proc, nref):
    prefix = proc+"_probe"
    base = work/"data"/prefix
    checks = json.loads(base.with_name(prefix+"_checks.json").read_text())
    with np.load(base.with_suffix(".npz")) as z:
        t, sv, q0, ids = [z[k] for k in ("tgrid", "SV", "q0", "idin")]
        validate(checks, sv, q0, z["empty"], t, z["ids"])
        use = (t >= 10) & (t <= 300)
        cuts = t[use]
        if np.any(q0 > cuts.min()):
            raise ValueError("a restart could cross this cut")
        thresholds = np.broadcast_to(cuts, (len(q0), len(cuts)))
        p, r = scan_lists(z["mk"], 3, thresholds)
        if not np.allclose(p.sum(axis=3)+sv[:, 2][:, :, use], 1., atol=1.e-11, rtol=0):
            raise ValueError("per-list survival or competition differs from Fortran")
        if not np.allclose(r.sum(axis=3), z["EX"][:, 2][:, :, use], atol=1.e-11, rtol=0):
            raise ValueError("integrated hazard differs from Fortran")
    tp, _, _, digest, kind = read_trials(work/"work"/prefix/"py", "ref", len(q0), 1001,
                                        nref, with_kind=True)
    py = shower(tp, kind, thresholds)
    source = sha(base.with_suffix(".drp.gz"))
    for label, mask in selections(proc, ids):
        for item in edges(proc, label, cuts, mask, p, r, py):
            yield dict(item, nref=nref, ref_sha256=digest, marks_sha256=source)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("process", choices=("top", "jet", "dy", "higgs"))
    ap.add_argument("--ref", type=int, default=120)
    args = ap.parse_args()
    rows = list(scan(args.work, args.process, args.ref))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["subset"] == "all" and row["cut"] in (10, 30, 50, 100):
            print(row["cut"], " ".join("%s %.3f ± %.3f" %
                  (k, 100*row[k+"_difference"], 100*row[k+"_difference_se"])
                  for k in ("ISR", "FSR", "total")))
