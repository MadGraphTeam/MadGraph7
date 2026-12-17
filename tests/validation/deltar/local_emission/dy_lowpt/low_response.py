#!/usr/bin/env python3
"""Drell--Yan recoil. Compare the raw linear response in the Delta reference.

A hard run of the private hl_probe measures R, M, H and support at fixed
alpha_s=.118 lambda. A veto-all shower on a separate Born run measures BK.
Only ordinary ISR is included. An incoming heavy flavour can instead force
a conversion with finite probability even at formally zero coupling. This
test excludes that non-perturbative response, and has no multiple emissions.
Values are coefficients above a recoil threshold, in pb per lambda.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "born_response"))
import measure as br
from regulator import ratio

EDGES = (.5, 1., 1.25, 2., 3., 5., 7., 10., 20., 30.)


def setup():
    br.CUTS = np.array(EDGES)
    br.hl.CUTS = [0.] + list(EDGES)


def collect(x):
    return x.mean(axis=0), np.cov(x.T, ddof=1) / len(x)


def emit(path, vals):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["term", "threshold", "pb", "se_pb"] + [f"cov_{v:g}" for v in EDGES])
        for tag, (x, c) in vals.items():
            if (len(x) != len(EDGES) or c.shape != (len(x), len(x))
                    or not np.isfinite(x).all() or not np.isfinite(c).all()
                    or not np.allclose(c, c.T) or np.linalg.eigvalsh(c)[0] < -1.e-8):
                raise ValueError(f"bad moments for {tag}")
            for i, v in enumerate(EDGES):
                w.writerow([tag, v, x[i], np.sqrt(max(0., c[i, i])), *c[i]])


def read(path):
    rows = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            rows[r["term"]].append(r)
    data = {}
    for key, records in rows.items():
        if tuple(float(r["threshold"]) for r in records) != EDGES:
            raise ValueError("changed edge selection")
        data[key] = (np.array([float(r["pb"]) for r in records]),
                     np.array([[float(r[f"cov_{v:g}"]) for v in EDGES] for r in records]))
    return data


def hard(base, n):
    setup()
    batches = [base/f"HL_L{i+1}.files" for i in range(n)]
    files = defaultdict(list)
    seeds = set()
    for batch in batches:
        for line in batch.read_text().split():
            key, raw = line.split("=")
            p = Path(raw)
            seed = (p.parent/"randinit").read_text().strip()
            if p in files[key] or seed in seeds:
                raise ValueError("reused integrator seed or sample")
            seeds.add(seed)
            if (tuple(map(float, next(l for l in p.read_text().splitlines()
                                      if l.startswith("# cuts")).split()[2:])) != tuple(br.hl.CUTS)
                    or len(br.hl.read(p)) != 8
                    or "Time in seconds" not in (p.parent/"log.txt").read_text()):
                raise ValueError(f"different hard response {raw}")
            files[key].append(p)
    if len(files) != 8 or set(map(len, files.values())) != {n}:
        raise ValueError("incomplete DY hard channels")
    br.HARD.update(Hall=("H", "all"), Rzero=("R", "zero"), Mzero=("M", "zero"),
                   H16=("H_l1/16", "all"), Hphys=("H_l1", "all"))
    values = {key: br.blocks(files, key, 16.) for key in br.HARD}
    for x, y, z in (("R", "M", "Hall"), ("Hall", "H", "H_zero"), ("Rzero", "Mzero", "H_zero")):
        if not np.allclose(values[x][0] - values[y][0], values[z][0], atol=1e-8):
            raise ValueError(f"{x} - {y} != {z}")
    return values


def ordinary(directory, name, level):
    """Drop all records after a possible forced heavy conversion.

    For a heavy pair the first emission above sqrt(2)*m_Q is guaranteed
    ordinary. For lighter incoming states keep all ISR down to pTmin.
    The threshold can be applied on the original Born flavours because
    vetoed ordinary trials leave those unchanged.
    """
    s = br.Sample(directory, name, "dy", level, .118)
    if np.min(s.rec["t"]) >= .5 or np.min(s.pt) >= .5:
        raise ValueError("hard-tail recorder or truncated output")
    quark = np.maximum(abs(s.evt["id1"]), abs(s.evt["id2"]))
    threshold = np.sqrt(2.)*np.where(quark == 4, 1.5, np.where(quark == 5, 4.8, 0.))
    mask = ((s.rec["t"] > threshold[s.ie]) & (s.w[s.ie] != 0))
    if not np.all(s.rec["kind"][mask] == 1) or not np.allclose(
            s.pt[mask], s.rec["ptpair"][mask], atol=2e-6, rtol=2e-5):
        raise ValueError("secondary emission above ordinary threshold")
    s.rec = {k: v[mask] for k, v in s.rec.items()}
    s.ie, s.pt, s.omega, s.realch = (v[mask] for v in (s.ie, s.pt, s.omega, s.realch))
    return s


def shower(work):
    setup()
    w = work/"born_response"
    fit = br.scale_fit(*br.measure(w/"data/dy_d8.lhe", "dy"))
    directory = work/"dy_deep/lowborn"
    vals = {}
    for tag in br.SCENARIOS:
        name = "dy_max_"+tag
        summary = (directory/f"{name}.summary.txt").read_text()
        if ("exit_status = 0" not in summary or f"PDF:pSet = {tag[1:3]}" not in summary
                or ("frozen" in summary) != tag.endswith("fz")):
            raise ValueError("shower input mismatch "+tag)
        s = ordinary(directory, name, 4)
        if not s.rb or s.n != 400000 or not (s.rec["kind"] == 1).all():
            raise ValueError("expected true DY Born input, vetoed ISR")
        m, cov, tilt, cal, _, ucov = br.response(s, "dy", fit)
        vals[tag] = m, cov
        vals[tag+"_uniform"] = m-tilt, ucov
        vals[tag+"_tilt"] = tilt, cal
        subcut = br.eventwise(s, s.omega*(s.rec["t"] <= 1.))
        vals[tag+"_subcut"] = collect(subcut)
        for key, mask in (("all_light", abs(s.evt["id1"]) <= 3),
                          ("charm", abs(s.evt["id1"]) == 4), ("bottom", s.bornb)):
            vals[tag+"_"+key] = collect(br.eventwise(s, s.omega*mask[s.ie]))
        print(tag, "ordinary", len(s.ie), "forced excluded", s.nforced, flush=True)
        if tag == "p13":
            act = ordinary(directory, "dy_d8keep_p13", 8)
            vals["actual"] = br.actual_starts(s, act)
            del act
        if tag == "p15fz":
            high = br.eventwise(s, s.omega)
            high_half = br.eventwise(s, s.omega*ratio(s.rec["t"], s.rec["kind"] == 1, 2., .5))
    # These three shower streams share the Born points. Average per event.
    half = np.zeros_like(high)
    zero = np.zeros_like(high)
    for i in range(1, 4):
        trial = f"dy-low{i}"
        out = directory
        summary = (out/f"{trial}.summary.txt").read_text()
        for mark in ("SpaceShower:pT0Ref=0.5", "PDF wrapper pSet 15 frozen", "exit_status = 0"):
            if mark not in summary:
                raise ValueError(f"{trial} missing setting {mark}")
        t = ordinary(out, trial, 4)
        if (any(not np.array_equal(t.evt[k], s.evt[k]) for k in ("id1", "id2", "mpair", "ypair", "muf", "q"))
                or not np.array_equal(t.w, s.w) or not t.rb):
            raise ValueError("different Born input")
        half += br.eventwise(t, t.omega)/3.
        zero += br.eventwise(t, t.omega*ratio(t.rec["t"], t.rec["kind"] == 1, .5, 0.))/3.
    for name, arr in (("matched_half", half), ("matched_zero", zero),
                      ("check_half", high_half-half), ("damping", high-zero)):
        x, c = collect(arr)
        vals[name] = x, c + np.outer(x, x)*br.NORM_SE["dy"]**2
    return vals


def compare(h, s):
    # Only linear combinations of independently sampled quantities.
    def add(a, b, sign=1):
        return a[0]+sign*b[0], a[1]+b[1]
    # M and H_zero share hard draws. Use a conservative bound per cut.
    hard_error = np.sqrt(np.diag(h["M"][1])) + np.sqrt(np.diag(h["H_zero"][1]))
    return {
        "Delta_ordinary": add(h["H"], s["p13"]),
        "Delta_minus_R": add(s["p13"], (h["M"][0]+h["H_zero"][0],
                                         np.diag(hard_error**2)), -1),
        "shower_minus_M": add(s["p13"], h["M"], -1),
        "matched_minus_M_B": add(s["p15fz_uniform"], h["M_B"], -1),
        "zero_minus_M_B": add(s["matched_zero"], h["M_B"], -1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--hard", type=int, help="number of consecutive 8-channel seeds")
    p.add_argument("--shower", action="store_true")
    a = p.parse_args()
    hf, sf = a.output/"h.csv", a.output/"k.csv"
    if a.shower:
        emit(sf, shower(a.work))
    if a.hard:
        emit(hf, hard(a.work/"dy_deep/lowhard/export", a.hard))
    if hf.is_file() and sf.is_file():
        emit(a.output/"compare.csv", compare(read(hf), read(sf)))


if __name__ == "__main__":
    main()
