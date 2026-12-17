#!/usr/bin/env python3
"""Attribute changes in absolute signed spectra to the first-emission options.

Use the nominal parton shower, with the same runs as response_inputs.py.
A rapidity or cut selection is a zero weight for unselected events. This
retains their contribution to the total draw count in the covariance.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
from analyse import moments, matrix, PT
from distributions import axes
from response_inputs import load, compare, write
from signs import run_settings

BASE = dict(mode=3, qcut=1., ratio=1.5, density=1., running=True,
            kernel=2, sudakov_remnant=True, run_hard=False, screen=1, pt0=2.,
            project=True, dipoles=False, pdf=True, ordering=2, shared=0.,
            ordered=False, fsr_ptmin=.5, isr_cover=False, isr_restore=False,
            hf_guard=False, born_scales=False, evolution=0, isr_shape=0)
RESTORED = dict(isr_cover=True, project=False, fsr_ptmin=0., isr_restore=True)
CONTROL = dict(rawmc={}, cap=dict(kernel=1), bscale={}, pscale={}, psrep={},
               retain=dict(isr_cover=True, project=False, fsr_ptmin=0.),
               keepord=dict(isr_cover=True, project=False, fsr_ptmin=0., ordered=True),
               restore=dict(isr_cover=True, fsr_ptmin=0.),
               psrestore=dict(isr_cover=True, fsr_ptmin=0.), check={},
               plainrest=RESTORED, native=dict(RESTORED, hf_guard=True),
               bornnative=dict(RESTORED, hf_guard=True, born_scales=True),
               nativex2=dict(RESTORED, hf_guard=True, density=2.),
               nativex4=dict(RESTORED, hf_guard=True, density=4.),
               live=dict(RESTORED, hf_guard=True, evolution=3),
               shape1=dict(RESTORED, hf_guard=True, evolution=3, isr_shape=1),
               shape2=dict(RESTORED, hf_guard=True, evolution=3, isr_shape=2),
               coupling=dict(RESTORED, hf_guard=True, evolution=1),
               partons=dict(RESTORED, hf_guard=True, evolution=2),
               fullborn=dict(RESTORED, hf_guard=True, evolution=3, born_scales=True),
               double=dict(RESTORED, hf_guard=True, evolution=3, density=2.),
               quad=dict(RESTORED, hf_guard=True, evolution=3, density=4.))
TRANSPORT = dict(bscale=(True, False, 0), pscale=(False, True, 13), psrep=(False, True, 13),
                 psrestore=(False, True, 13))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(run, suffix):
    event, = (run/"Events").glob("*/events.lhe.gz")
    banner, = event.parent.glob("*_banner.txt")
    seeds = re.findall(r"^\s*(\d+)\s*=\s*iseed\b", banner.read_text(), re.M|re.I)
    if (len(seeds) != 1 or int(seeds[0]) <= 0
            or not re.fullmatch(r"r\s*=\s*" + seeds[0], (run/"SubProcesses/randinit").read_text().strip())):
        raise ValueError("unverified hard-event seed")
    info = run_settings(run, event.parent)
    if (info["folding"] != "2 2 1" or info["mcatnlo_delta"] != "True"
            or info["settings_source"] != "RunMaterial"):
        raise ValueError(f"{run}: missing cards or wrong comparison")
    ref = suffix in ("match", "refcheck", "refprod")
    expected = dict(mode=0) if ref else dict(BASE, **CONTROL[suffix])
    for k, val in expected.items():
        legacy_off = k in ("isr_cover", "isr_restore", "hf_guard", "born_scales")
        fallback = "0" if k in ("evolution", "isr_shape") else ("False" if legacy_off else None)
        raw = info.get("deltar_"+k, fallback)
        if raw is None or (str(val) != raw if isinstance(val, bool) else float(raw) != val):
            raise ValueError(f"{run}: {k}={raw}, expected {val}")
    source = run/"SubProcesses"/"deltar_local.f"
    text = source.read_text()
    meta = dict(options=expected, source=sha(source), manifest="", generation_seed=int(seeds[0]))
    if expected.get("evolution"):
        if "mg7_deltar_init_inputs_v1" not in text:
            raise ValueError("missing shower input interface")
        meta["adapter"] = sha(source.with_name("deltar_shower.cc"))
    restored = suffix in ("restore", "psrestore")
    if ("call recover_double(" in text) != restored:
        raise ValueError("unknown restoration setting")
    if ("*spec_ratio(" in text) != (suffix == "bscale") or (
            "fac(a)=fac(a)*transport(" in text) != (suffix in ("pscale", "psrep", "psrestore")):
        raise ValueError("unknown evolution setting")
    if restored:
        f = run/"recovery.json"
        recovery = json.loads(f.read_text())
        if recovery["restored"] != meta["source"]:
            raise ValueError("restoration source mismatch")
        meta["recovery"] = sha(f)
    if suffix in TRANSPORT:
        f = run/"transport.json"
        d = json.loads(f.read_text())
        if tuple(d[k] for k in ("born","alpha","pdf")) != TRANSPORT[suffix]:
            raise ValueError("evolution controls mismatch")
        if "deltar_local.f" not in d["files"]:
            raise ValueError("unrecorded Fortran source")
        for name, digest in d["files"].items():
            p = run/"SubProcesses"/name
            if name == "libpythia8.a":
                p = HERE.parents[5]/"pythia8/lib"/name
            if name == "first_profile.txt":
                p = HERE.parents[4]/"dev/notes/amcatnlo_deltar/data"/name
            if name == "deltar_local.f" and restored:
                # The restoration was applied to the recorded transport export.
                value = recovery["source"]
            elif name == "transport_pdf.cc" and not p.exists():
                # The first exports compiled this exact source in the
                # validation tree. Later ones use an export-local copy.
                sys.path.insert(0, str(HERE.parent/"sudakov"))
                from transport_export import export_pdf_source
                value = hashlib.sha256(export_pdf_source().encode()).hexdigest()
            else:
                value = sha(p)
            if value != digest:
                raise ValueError(f"file digest mismatch {p}")
        meta.update(manifest=sha(f), options=dict(meta["options"], control=d))
    return meta


def selection(table, pt, cut, tail):
    above = table[pt] >= cut
    ok = np.isfinite(table[pt])
    if pt == "j2_pt":
        if np.any(np.isnan(table[pt]) != (table["nj"] < 2)) or np.isinf(table[pt]).any():
            raise ValueError("inconsistent second jet")
    elif not ok.all():
        raise ValueError("nonfinite recoil")
    return dict(table, w=table['w']*(above if tail else ~above))


def spectra(data, pt, rap, edges, rel, low):
    if (not np.isfinite(data[rap]).all() or np.any(data[pt] < 0)
            or not np.isfinite(data[pt]).all()):
        raise ValueError("invalid system kinematics")
    data["absy"] = np.abs(data[rap])
    selected = selection(data, pt, low, False)
    for name, bins in edges.items():
        table = selected if name == "absy" else data
        yield name, bins, moments(matrix(table, name, bins), rel)
    for name, var, cut, tail in [
            ("below", pt, low, False), ("above", pt, 30., True),
            ("hard", pt, 100., True), ("two_jets", "j2_pt", 30., True)]:
        sub = selection(data, var, cut, tail)
        yield name, [cut], moments(sub["w"][:, None], rel)


def samples(work, proc, suffixes):
    names = [PT[proc][0], "j1_pt", "j2_pt", "nj"]
    if proc == "top":
        names += ["tt_m", "t_pt"]
    if proc in ("dy", "jet"):
        names += ["ll_m"]
    pt = names[0]
    rap = pt[:-2]+"y"
    low = dict(dy=2., top=5., higgs=5., jet=30.)[proc]
    edges = {key: axes(proc, False)[key] for key in names}
    edges["absy"] = [0., .5, 1., 1.5, 2., 2.5, 3., 3.5]
    logs = []
    mg_seeds = set()
    for suffix in suffixes:
        tag = f"{proc}_{suffix}"
        manifest = settings(work/"runs"/tag, suffix)
        tables, rel, info = load(work, tag, names+[rap], ("nominal",))
        if any(a["seed"] == info["seed"] or a["lhe"] == info["lhe"] for a in logs):
            raise ValueError("dependent runs")
        if manifest["generation_seed"] in mg_seeds:
            raise ValueError("reused hard-event seed")
        mg_seeds.add(manifest["generation_seed"])
        logs.append(dict(info, **manifest))
        values = {key: (bins, est) for key, bins, est in spectra(tables[0], pt, rap, edges, rel, low)}
        del tables
        print(tag, info["n"], "events checked", flush=True)
        yield logs[-1], values


def analyse(work, proc, suffixes, base="match"):
    logs, output, tests = [], [], []
    for stamp, values in samples(work, proc, [base, *suffixes]):
        tag = stamp["tag"]
        logs.append(stamp)
        if tag == proc+"_"+base:
            ref = values
            continue
        for name, (bins, est) in values.items():
            cols, test = compare(ref[name][1], est, (1,))
            meta = dict(process=proc, ref_tag=f"{proc}_{base}", tag=tag, var=name)
            tests.append(dict(meta, **test))
            for i, x in enumerate(bins):
                output.append(dict(meta, low=x, high=bins[i+1] if i+1 < len(bins) else "inf",
                                   **{k: v[i] for k, v in cols.items()}))
    return logs, output, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("processes", nargs="+", choices=("dy", "higgs", "top", "jet"))
    ap.add_argument("--variants", nargs="+", choices=(*CONTROL, "match", "refcheck", "refprod"), required=True)
    ap.add_argument("--reference", choices=("match", "refcheck", "refprod"), default="match")
    ap.add_argument("--stem", choices=("transport", "restore", "replica", "scales", "native", "evolution",
                                       "density", "stability"), required=True)
    a = ap.parse_args()
    books, rows, tests = [], [], []
    for proc in a.processes:
        inputs, contents, chi = analyse(a.work, proc, a.variants, a.reference)
        books += inputs
        rows += contents
        tests += chi
    if len(set(row["tag"] for row in books)) != len(books):
        raise ValueError("duplicate input")
    a.out.mkdir(exist_ok=True, parents=True)
    write(a.out/f"first_{a.stem}_bins.csv", rows)
    write(a.out/f"first_{a.stem}_tests.csv", tests)
    (a.out/f"first_{a.stem}_samples.json").write_text(json.dumps(books, indent=2)+"\n")


if __name__ == "__main__":
    main()
