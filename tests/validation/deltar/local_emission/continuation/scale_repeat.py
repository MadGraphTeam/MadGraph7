#!/usr/bin/env python3
"""Compare the absolute signed Delta-r shifts in two independent generations.

The interaction is (candidate minus reference) in the second pair minus the
same quantity in the first. Pool each method with fixed event-count weights.
Propagate the integration component independently for every generation.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scale_spectra import compare, samples, write

SUFFIXES = {"higgs": ("match", "pscale", "refcheck", "psrep"),
            "top": ("match", "rawmc", "refcheck", "check")}


def independent(x, y, a, b):
    """Linear combination of estimates with independent random draws."""
    return (a*x[0] + b*y[0], a*a*x[1] + b*b*y[1])


def contrasts(measures, counts):
    if len(counts) != 4 or len(measures) != 4 or min(counts) < 2:
        raise ValueError("need two independent pairs")
    ref, cand, ref2, cand2 = measures
    u, v = (counts[i]/(counts[i]+counts[i+2]) for i in range(2))
    entries = dict(first=(ref, cand), second=(ref2, cand2),
                   ref_repeat=(ref, ref2), cand_repeat=(cand, cand2),
                   change=(independent(cand, ref, 1., -1.),
                           independent(cand2, ref2, 1., -1.)),
                   pooled=(independent(ref, ref2, u, 1.-u),
                           independent(cand, cand2, v, 1.-v)))
    for test, (x, y) in entries.items():
        columns, score = compare(x, y, (1,))
        if test == "change":
            # The first difference can have either sign or cross zero.
            for k in ("ratio", "ratio_se"):
                columns[k] = [""]*len(columns[k])
        yield test, columns, score


def run(work, out):
    logs, rows, scores = [], [], []
    for process, suffixes in SUFFIXES.items():
        snapshot = list(samples(work, process, suffixes))
        data = [v for stamp, v in snapshot]
        counts = [stamp["n"] for stamp, _ in snapshot]
        logs.extend(stamp for stamp, _ in snapshot)
        for var, (bins, _) in data[0].items():
            if not all(np.array_equal(values[var][0], bins) for values in data[1:]):
                raise ValueError("bins changed between generations")
            measures = [values[var][1] for values in data]
            for test, columns, score in contrasts(measures, counts):
                meta = dict(process=process, var=var, test=test)
                scores.append(dict(meta, **score))
                for i, low in enumerate(bins):
                    high = bins[i+1] if i+1 < len(bins) else "inf"
                    rows.append(dict(meta, low=low, high=high,
                                     **{k: v[i] for k, v in columns.items()}))
    for key in ("generation_seed", "seed", "lhe"):
        if len({row[key] for row in logs}) != len(logs):
            raise ValueError(f"duplicate {key}")
    out.mkdir(exist_ok=True, parents=True)
    write(out/"first_repeat_bins.csv", rows)
    write(out/"first_repeat_tests.csv", scores)
    (out/"first_repeat_samples.json").write_text(json.dumps(logs, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.work, args.out)
