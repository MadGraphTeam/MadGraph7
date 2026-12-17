#!/usr/bin/env python3
"""Measure recoil migration on a given LHE record, before and after PYTHIA.

For mode 3 the difference must lose a power above the technical floor.
For the ordinary reference the S class starts at the first power and only
the H migration should lose a power. Use every event in all denominators.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import moments, sample
from analyse_histories import audit, conditional_shift
from distributions import sha, write_csv
from spectra import class_labels, lhe_columns, validate_scales
from weak_limit import POWER, RESOLVED, read, variation, fit

CUTS = (10, 20, 30, 50, 75, 100, 150, 200)


def accounting(before, after, weights, test, cut):
    """Return all weighted changes including entries and exits per event."""
    if not (before.shape == after.shape == weights.shape == test.shape) or before.ndim != 1:
        raise ValueError("unpaired events")
    if not np.isfinite(weights).all() or not np.isfinite(before).all() or np.isinf(after).any():
        raise ValueError("bad weights or observables")
    enter = test & (after > cut)
    leave = test & (before > cut)
    arriving, departing = enter & ~leave, leave & ~enter
    delta = np.where(arriving, weights, np.where(departing, -weights, 0.))
    if not np.array_equal(delta, weights*enter-weights*leave):
        raise ValueError("migration identity")
    return np.column_stack([weights*leave, weights*enter, delta, np.abs(delta),
                            weights*arriving, weights*departing]), int(arriving.sum()), int(departing.sum())


def measure(work, cfg, meta, rates):
    tag, proc = cfg["tag"], cfg["process"]
    level, mode = int(cfg["level"]), int(cfg["mode"])
    if (level != int(meta["level"]) or mode != int(meta["mode"]) or proc != meta["process"]
            or mode not in (0, 3) or cfg["standard"] == "True" or int(cfg["folds"]) != 2
            or (proc == "jet" and float(cfg["ptj"]) != 30) or
            (mode == 3 and (variation(cfg) or int(cfg["kernel"]) != 1 or
                            cfg["sudakov_remnant"] != "True" or cfg["fixed_hard"] != "True"))):
        raise ValueError(f"{tag} is not a central weak-scan run")
    export, var = work/"runs"/tag, RESOLVED[proc]
    src, = (export/"Events").glob("*/events.lhe.gz")
    out = work/"observables"/tag
    header = out.with_suffix(".summary.txt").read_text()
    report = json.loads(out.with_suffix(".report.json").read_text())
    data, info = sample(work, proc, tag.split("_", 1)[1], [var], directory=src.parent)
    if (not report["checks"] or not all(r["ok"] for r in report["checks"])
            or report["input_sha256"] != cfg["lhe"] or cfg["lhe"] != sha(src)
            or int(re.search(r"^seed = (\d+)", header, re.M)[1]) != int(meta["seed"])
            or "jets = anti-kT R=0.4 pTmin=10 |y|<5" not in header.splitlines()
            or int(meta["n"]) != info["n"] or info["failed"] or info["flagged"]
            or info["hash"] != meta["hash"]):
        raise ValueError(f"{tag} inconsistent source, shower or seed")
    classes, allowed = class_labels(out, mode, data)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        plain = Path(tmp)/"input.lhe"
        with gzip.open(src, "rb") as a, plain.open("wb") as b:
            shutil.copyfileobj(a, b)
        w, alpha, pt, _, _, second = np.array(list(lhe_columns(plain, proc))).T
        group, bound = audit(export, plain, info, virtual=0)
    validate_scales(out, header, alpha, level)
    if not np.array_equal(w, data["w_lhe"]):
        raise ValueError("changed LHE weights")
    before, after = second if proc == "jet" else pt, data[var]
    if proc != "jet" and not np.isfinite(after).all():
        raise ValueError("missing pair in shower")
    rel = info["dJ"]/info["J"]
    lam = 2.**-level
    scaled = data["w"]/lam**POWER[proc]
    common = dict(process=proc, mode=mode, tag=tag, level=level, lam=lam, n=len(w),
                  matrix_seed=cfg["seed"], shower_seed=meta["seed"], observable=var,
                  lhe_sha256=cfg["lhe"], shower_sha256=sha(out.with_suffix(".csv")))
    rows = []
    for cut in CUTS:
        subtotal, n_moved = 0., 0
        for name in ["all"] + allowed:
            mask = classes == name if name != "all" else np.ones_like(classes, dtype=bool)
            y, pos, neg = accounting(before, after, scaled, mask, cut)
            mu, cov = moments(y, rel)
            # The envelope diagnostic is a paired change too.
            shift, err = conditional_shift(y[:, 2:3], group, bound, rel)
            se = np.sqrt(np.maximum(np.diag(cov), 0.))
            if (not np.isclose(mu[2], mu[1]-mu[0], atol=1e-9, rtol=1e-9)
                    or not np.isclose(cov[2, 2], cov[0, 0]+cov[1, 1]-2*cov[0, 1], atol=1e-9, rtol=1e-9)):
                raise ValueError("lost a paired term")
            if name == "all":
                for j, stage in enumerate(["LHE", "PS"]):
                    row = rates[stage, var, cut]
                    if not np.allclose([mu[j], se[j]], [float(row["coefficient_pb"]),
                                       float(row["coefficient_se_pb"])], rtol=3e-6, atol=1.e-10):
                        raise ValueError(f"{tag}: archive threshold mismatch at {stage} {cut}")
                net, total = mu[2], pos + neg
            else:
                subtotal += mu[2]
                n_moved += pos + neg
            rows.append(dict(common, cut_GeV=cut, cls=name, count=int(mask.sum()), up=pos, down=neg,
                             before=mu[0], before_se=se[0], after=mu[1], after_se=se[1],
                             net=mu[2], net_se=se[2], abs_change=mu[3], abs_se=se[3],
                             arrivals=mu[4], departures=mu[5], cov= cov[0, 1],
                             bound_change=shift[0], bound_change_se=err[0]))
        if not np.isclose(subtotal, net, rtol=1.e-8, atol=1.e-9) or total != n_moved:
            raise ValueError("missing or repeated class")
    return rows


def combine(values):
    y, se = np.asarray(values).T
    if (se <= 0).any() or not np.isfinite([y, se]).all():
        raise ValueError("bad repeat uncertainty")
    weights = 1./se**2
    return np.average(y, weights=weights), 1./np.sqrt(weights.sum())


def limits(rows):
    """One power has already been removed by the common scaling."""
    found = defaultdict(lambda: defaultdict(list))
    for r in rows:
        proc, mode, name = r["process"], int(r["mode"]), r["cls"]
        if not ((mode == 3 and name == "all") or (mode == 0 and name in ("H", "S"))):
            continue
        if int(r["up"])+int(r["down"]) < 25:
            continue
        for column, se in (("net", "net_se"), ("abs_change", "abs_se")):
            key = proc, mode, name, r["cut_GeV"], column
            found[key][float(r["lam"])].append((float(r[column]), float(r[se])))
    for (proc, mode, name, cut, col), data in sorted(found.items()):
        points = {x: combine(y) for x, y in data.items()}
        for degree in (1, 2):
            if len(points) < degree + 2:
                continue
            info = fit(points, 0., 0., degree)
            yield dict(process=proc, mode=mode, cls=name, cut_GeV=cut, measure=col, **info)


def run(work, inputs, out, restrict):
    rows, seeds, tags = [], set(), set()
    for root in inputs:
        meta = {r["tag"]: r for r in read(root/"first_weak_summary.csv")}
        rates = defaultdict(dict)
        for r in read(root/"first_weak_resolved.csv"):
            rates[r["tag"]][r["stage"], r["var"], int(r["pt"])] = r
        for cfg in read(root/"first_weak_inputs.csv"):
            tag = cfg["tag"]
            if restrict and tag not in restrict:
                continue
            identifiers = {("MG", cfg["seed"]), ("PY", meta[tag]["seed"]), ("input", cfg["lhe"])}
            if tag in tags or seeds & identifiers:
                raise ValueError(f"duplicate input or seed at {tag}")
            seeds.update(identifiers)
            tags.add(tag)
            rows += measure(work, cfg, meta[tag], rates[tag])
            print(tag, len(rows), "records so far", flush=True)
    if restrict and tags != set(restrict):
        raise ValueError("missing sample")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"first_migration.csv", rows)
    fits = list(limits(rows))
    if fits:
        write_csv(out/"first_migration_fits.csv", fits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tags", nargs="+")
    args = parser.parse_args()
    run(args.work, args.archives, args.out, args.tags)
