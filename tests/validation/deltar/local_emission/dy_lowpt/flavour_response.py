#!/usr/bin/env python3
"""Split the linear DY reference by Born flavour and ordinary ISR support.

Uses independently adapted MINT jobs. Rows above a recoil cut are also split
at t=max(1,sqrt(2)m_Q) on each underlying Born. The critical quantities
are the full resolved R and the M terms at the Born scale with/without the
ISR damping, including the G terms. All entries in pb per lambda.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from low_response import EDGES, br, read, setup

CATS = dict(R=1, H=6, G=7, M=8, Rxrho=9, Mrho=10, MBrho=11, MB_ir=12,
            MB13rho=13, MBGrho=14, scales=15, MB=19, MB13=20)
GROUP = ("ud", "s", "c", "b", "all")
KIND = ("resolved", "below", "all")


def analyse(work, n):
    setup()
    src = work/"dy_deep/lh_support/export"
    files = []
    for k in range(1,n+1):
        f = (src/f"HL_L{k}.files").read_text().splitlines()
        if len(f) != 8:
            raise ValueError("expected 8 channels")
        files.extend(x.split("=") for x in f)
    seen = set()
    for key, path in files:
        path = Path(path)
        txt = path.read_text().splitlines()
        seed = (path.parent/"randinit").read_text()
        if (not path.is_relative_to(src.resolve()) or seed in seen or
                not txt[0].startswith("# hl_probe mode 1 ") or
                tuple(map(float, txt[2].split()[2:])) != (0.,) + EDGES or
                sum(row.startswith("IT ") for row in txt) != 8 or
                "Time in seconds" not in (path.parent/"log.txt").read_text()):
            raise ValueError("incomplete or duplicated MINT job")
        seen.add(seed)
    terms, se, ss, info = br.hl.combine(files, skip=2, scale=16.)
    if any(d.get("nmis",0) or d.get("nother",0) for d in info.values()):
        raise ValueError("wrong signed MINT sum")
    if (not np.allclose(terms[10]+terms[11], terms[18]) or
            not np.allclose(terms[12]+terms[13], terms[10]) or
            not np.allclose(terms[:,0]+terms[:,1], terms[:,2]) or
            not np.allclose(terms[:,:,:4].sum(2), terms[:,:,4])):
        raise ValueError("failure of flavour, resolution or rate sum")
    err = np.maximum(se, ss)
    rows=[]
    for i, ki in enumerate(KIND):
        for j, group in enumerate(GROUP):
            for k, threshold in enumerate(EDGES,1):
                row = dict(group=group, kind=ki, cut=threshold)
                for label, c in CATS.items():
                    row[label] = terms[c-1,i,j,k]
                    row[label+"_se"] = err[c-1,i,j,k]
                rows.append(row)
    target = work/"dy_deep/linear/flavours.csv"
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def check(work, rows):
    """Combine independent hard and ordinary response errors, threshold by threshold."""
    d = work/"dy_deep/linear"
    y = read(d/"k.csv")
    neutral = read(d/"h.csv")
    checks = []
    for r in rows:
        if r["group"] != "all":
            continue
        v = r["cut"]
        j = EDGES.index(v)
        if r["kind"] == "all":
            for f, g in (("R","R"),("M","M"),("MB","M_B"),("G","G")):
                val = r[f]-neutral[g][0][j]
                err = np.hypot(r[f+"_se"],np.sqrt(neutral[g][1][j,j]))
                checks.append(dict(lo=v, test=f+" full hard vs other seed", pb=val,
                                   se=err, pull=val/err if err else 0.))
        if r["kind"] != "resolved":
            continue
        for tag, t in (("p15fz_uniform","MBrho"),("matched_zero","MB")):
            # Below t=1 contributes only below 1 GeV of physical recoil.
            if v<1:
                continue
            val = y[tag][0][j] - r[t]
            err = np.hypot(np.sqrt(y[tag][1][j,j]),r[t+"_se"])
            checks.append(dict(lo=v,test=tag+" minus "+t,pb=val,se=err,pull=val/err))
            print(f"{v:>5g} {tag:16s} {val:8.2f} +- {err:6.2f} pb ({100*val/r['R']:+.2f}% of R)")
    with (d/"checks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=checks[0], lineterminator="\n")
        w.writeheader()
        w.writerows(checks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("n", type=int)
    args = p.parse_args()
    check(args.work, analyse(args.work,args.n))
