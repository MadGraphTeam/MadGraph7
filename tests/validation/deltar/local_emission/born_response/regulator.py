#!/usr/bin/env python3
"""Change only the ISR regulator in the matched, uniform-start Born test."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from measure import CUTS, NORM_SE, Sample, eventwise
from reference_limit import read, table, write_csv


def ratio(t, isr, original, new):
    if np.any(t <= 0) or min(original, new) < 0:
        raise ValueError("invalid infrared scale")
    return np.where(isr, (t*t+original**2)/(t*t+new**2), 1.)


def study(work, proc, data, moments_out=None):
    base = work/"response_pt0"
    dest = (work/"heft_response" if proc == "higgs" else work/"born_response")/"out"
    tag = ("%s_" % proc if proc != "higgs" else "")+"max_p15fz"
    high = Sample(dest, tag, proc, 4, .118)
    original = eventwise(high, high.omega)
    isr, t = high.rec["kind"] == 1, high.rec["t"]
    high_to_low = eventwise(high, high.omega*ratio(t, isr, 2., .5))
    low, low_to_zero = np.zeros_like(original), np.zeros_like(original)
    for i in range(1, 4):
        trial = f"{proc}-low{i}"
        summary = (base/f"{trial}.summary.txt").read_text()
        for mark in ("SpaceShower:pT0Ref=0.5", "PDF wrapper pSet 15 frozen", "exit_status = 0"):
            if mark not in summary:
                raise ValueError(f"{trial}: missing setting {mark}")
        s = Sample(base, trial, proc, 4, .118)
        if not all(np.array_equal(s.evt[k], high.evt[k]) for k in ("id1", "id2", "mpair", "ypair", "muf", "q")):
            raise ValueError("changed Born kinematics")
        if not np.array_equal(s.w, high.w) or not s.rb:
            raise ValueError("changed weights or starts")
        low += eventwise(s, s.omega)/3.
        low_to_zero += eventwise(s, s.omega*ratio(s.rec["t"], s.rec["kind"] == 1, .5, 0.))/3.
    if moments_out is not None:
        from measure import matrix_rows
        moments_out.extend(matrix_rows(proc, "BK_zero", low_to_zero.mean(0),
                                      np.cov(low_to_zero.T)/len(low_to_zero)))
    moments = data / "first_response_moments.csv"
    coeff = table(read(moments if moments.is_file() else data/(proc+".csv")), proc)
    cuts = {int(r["cut"]): r for r in read(data/"first_response_cuts.csv") if r["process"] == proc}
    if not np.allclose(original.mean(axis=0), coeff["uniform_p15fz"][0]):
        raise ValueError("baseline mismatch")
    mean = lambda x: x.mean(axis=0)
    err = lambda x: x.std(axis=0, ddof=1)/np.sqrt(len(x))
    points = {}
    for key, value in (("original", original), ("to_half", high_to_low),
                       ("direct", low), ("to_zero", low_to_zero),
                       ("change", low-original), ("residual", low-high_to_low)):
        points[key] = mean(value)
        points[key+"_se"] = err(value)
    points["pull"] = points["residual"]/np.maximum(points["residual_se"], 1e-99)
    for k, cut in enumerate(CUTS):
        r, e = (float(cuts[cut][key]) for key in ("tree", "tree_se"))
        details = {key: v[k] for key, v in points.items()}
        for name in ("direct", "to_zero"):
            gap = details[name]-coeff["M_B"][0][k]
            var = (details[name+"_se"]**2+(NORM_SE[proc]*details[name])**2+
                   coeff["M_B"][1][k, k]+(gap*e/r)**2)
            details[name+"_gap"] = 100*gap/r
            details[name+"_gap_se"] = 100*np.sqrt(var)/r
        yield dict(process=proc, cut=int(cut), n=high.n, replicas=3, **details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("processes", nargs="+", choices=sorted(NORM_SE))
    a = p.parse_args()
    rows = []
    for process in a.processes:
        rec = list(study(a.work, process, a.data))
        rows.extend(rec)
        print(process, "max check pull", max(abs(r["pull"]) for r in rec),
              "gaps as pT0 goes to zero", [(r["cut"], round(r["to_zero_gap"], 3)) for r in rec], flush=True)
    write_csv(a.data/"first_response_regulator.csv", rows)
