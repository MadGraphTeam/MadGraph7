#!/usr/bin/env python3
"""Paired shower-input response of the absolute Delta-r minus Delta spectra."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
import handoff as hf
from analyse import integration, matrix, moments, load_table, PT
from distributions import axes

VARIANTS = ("nominal", "pdf15", "nlo15")
# Each comparison is made on both event samples. Increments therefore
# use the covariance between showers of an event, but not between samples.
CONTRASTS = dict(nominal=(1, 0, 0), pdf15=(0, 1, 0), nlo15=(0, 0, 1),
                 pdf_change=(-1, 1, 0), alpha_change=(0, -1, 1), total_change=(-1, 0, 1))


def check_headers(nominal, other, variant):
    if hf.check_inputs(nominal, "nominal") != hf.check_inputs(other, variant):
        raise ValueError("different shower instances")
    for key in ["lhe_fnv1a64", "seed", "event_seeds", "exit_status"]:
        pattern = "^" + key + r" = (\S+)$"
        a = re.findall(pattern, nominal, re.M)
        b = re.findall(pattern, other, re.M)
        if len(a) != 1 or a != b or (key == "exit_status" and a != ["0"]) or (key == "event_seeds" and a != ["on"]):
            raise ValueError(f"unpaired {key}")


def load(work, tag, names, variants=VARIANTS):
    if not variants or variants[0] != 'nominal' or not set(variants) <= set(VARIANTS):
        raise ValueError('paired inputs must start with the nominal sample')
    src, prefix, meta, mode, floor, params, header = hf.inputs(work, tag)
    if mode != (0 if tag.endswith(("_match", "_refcheck", "_refprod")) else 3):
        raise ValueError(f"unexpected matching mode for {tag}")
    hashes = dict(lhe=meta["input_sha256"], nominal=hf.sha(prefix.with_suffix(".csv")))
    tables = []
    for variant in variants:
        path = prefix if variant == "nominal" else work / "handoff" / (tag + "_" + variant)
        if variant != "nominal":
            detail = json.loads(path.with_suffix(".pair.json").read_text())
            digest = hf.sha(path.with_suffix(".csv"))
            expected = dict(tag=tag, variant=variant, lhe_hash=hashes["lhe"], original=hashes["nominal"],
                            params=params+hf.coupling_control(variant), altered=digest, n=len(tables[0]["w"]),
                            targeted=len(tables[0]["w"]))
            if any(detail[k] != v for k, v in expected.items()):
                raise ValueError(f"{tag}: mismatched sample or settings in {variant}")
            if detail["driver_hash"] != hashes.setdefault("driver", detail["driver_hash"]):
                raise ValueError("paired drivers differ")
            check_headers(header, path.with_suffix(".summary.txt").read_text(), variant)
            hashes[variant] = digest
        data = load_table(path.with_suffix(".csv"), ["ievt", "status", "w_lhe"] + list(names))
        data["w"] = data["w_lhe"]
        if (not np.array_equal(data["ievt"], np.arange(len(data["ievt"]))) or np.any(data["status"])
                or not np.isfinite(data["w"]).all()
                or (tables and not np.array_equal(data["w"], tables[0]["w"]))):
            raise ValueError("lost event, weight change or shower failure")
        tables.append(data)
    info = integration(src.parent)
    return tables, info["dJ"]/info["J"], dict(tag=tag, seed=int(params[1]), n=len(tables[0]["w"]), **hashes)


def contrast(sample, coefficients):
    """Apply a contrast to the full joint covariance, retaining all bin pairs."""
    mean, cov = sample
    nb = len(mean) // len(coefficients)
    transform = np.kron(np.asarray(coefficients, float)[None, :], np.eye(nb))
    return transform @ mean, transform @ cov @ transform.T


def measure(tables, var, edges, rel):
    observations = [matrix(t, var, edges) for t in tables]
    if not all(np.array_equal(x.sum(axis=1), observations[0].sum(axis=1)) for x in observations):
        raise ValueError("input change alters inclusive event weights")
    return moments(np.concatenate(observations, axis=1), rel)


def compare(ref, cand, coeff):
    x, v = contrast(ref, coeff)
    y, w = contrast(cand, coeff)
    delta, cov = y-x, v+w
    eigen, u = np.linalg.eigh(cov)
    scale = max(np.max(abs(ref[1])), np.max(abs(cand[1])), 1e-60)
    if np.min(eigen) < -1e-9 * scale:
        raise ValueError("indefinite covariance")
    use = eigen > 1e-10 * scale
    if not sum(coeff):
        if abs(delta.sum()) > 1e-9*max(abs(ref[0]).sum(), abs(cand[0]).sum(), 1e-30):
            raise ValueError("input response has nonzero total")
        # A pure migration has an exactly vanishing inclusive direction.
        if np.linalg.norm(cov.sum(axis=0)) > 1e-8*scale*len(x):
            raise ValueError("lost migration covariance")
    test = dict(chi2=float(np.sum((delta @ u[:, use])**2 / eigen[use])), rank=int(use.sum()))
    cols = dict(ref=x, ref_se=np.sqrt(v.diagonal().clip(min=0)), cand=y, cand_se=np.sqrt(w.diagonal().clip(min=0)),
                delta=delta, delta_se=np.sqrt(cov.diagonal().clip(min=0)))
    if sum(coeff):
        usable = x > 2*cols["ref_se"]
        ratio = np.divide(y, x, out=np.zeros_like(x), where=usable)
        error = np.sqrt((w.diagonal()+ratio**2*v.diagonal()).clip(min=0))
        cols.update(ratio=[a if ok else "" for a, ok in zip(ratio, usable)],
                    ratio_se=[a / b if ok else "" for a, b, ok in zip(error, x, usable)])
    else:
        cols.update(ratio=[""]*len(x), ratio_se=[""]*len(x))
    return cols, test


def write(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def run(work, out, processes, candidates=("anchor", "cap", "rawmc")):
    out.mkdir(exist_ok=True, parents=True)
    bins, tests, inputs = [], [], []
    for proc in processes:
        variables = axes(proc, False)
        names = [PT[proc][0], "j1_pt", "j2_pt", "nj"]
        if proc == "top":
            names += ["tt_m", "t_pt"]
        if proc in ("dy", "jet"):
            names += ["ll_m"]
        for suffix in ("match", *candidates):
            tag = f"{proc}_{suffix}"
            tables, rel, provenance = load(work, tag, names)
            if any(r["seed"] == provenance["seed"] or r["lhe"] == provenance["lhe"] for r in inputs):
                raise ValueError("samples are not independent")
            if inputs and provenance["driver"] != inputs[0]["driver"]:
                raise ValueError("driver mismatch")
            inputs.append(provenance)
            spectra = {name: measure(tables, name, variables[name], rel) for name in names}
            del tables
            if suffix == "match":
                reference = spectra
                continue
            for name in names:
                edges = variables[name]
                for what, coeff in CONTRASTS.items():
                    meta = dict(process=proc, tag=tag, var=name, test=what)
                    columns, test = compare(reference[name], spectra[name], coeff)
                    tests.append(dict(**meta, **test))
                    for i, low in enumerate(edges):
                        bins.append(dict(**meta, low=low, high=edges[i+1] if i+1 < len(edges) else "inf",
                                         **{k: v[i] for k, v in columns.items()}))
            print(tag, "paired response validated", flush=True)
    write(out/"first_input_bins.csv", bins)
    write(out/"first_input_tests.csv", tests)
    write(out/"first_input_samples.csv", inputs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--processes", nargs="+", choices=["dy", "higgs", "top", "jet"], default=["dy", "higgs", "top"])
    ap.add_argument("--candidates", nargs="+", default=["anchor", "cap", "rawmc"],
                    help="run suffixes, each compared with the folded Delta reference")
    a = ap.parse_args()
    if any(not v.isalnum() or v == "match" for v in a.candidates):
        ap.error("expected candidate names without path components")
    run(a.work, a.out, a.processes, a.candidates)
