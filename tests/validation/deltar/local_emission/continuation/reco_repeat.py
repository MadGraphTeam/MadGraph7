#!/usr/bin/env python3
"""Repeat the continuation on fixed LHE events and vary only its coupling.

The statistical unit includes all replicas of a given LHE event. Store the
threshold changes compactly so plots can use paired errors across couplings.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
from handoff import inputs, sha
from analyse import integration, load_table
from spectra import class_labels, lhe_columns, validate_scales
from weak_limit import RESOLVED
from migrations import CUTS


def classify(x):
    return np.searchsorted(CUTS, np.nan_to_num(x, nan=-1.), side="left").astype("u1")


def validate(data, ceilings, weights):
    for v in (data, ceilings):
        if np.any(v["status"]) or not np.array_equal(v["ievt"], np.arange(len(weights))):
            raise ValueError("missing, failed or reordered shower")
    if np.any(ceilings["n_viol"]) or not np.array_equal(data["w_lhe"], weights):
        raise ValueError("ceiling violation or changed weights")


def run(work, tag, driver, dest, replicas, seed, targets, details=False):
    src, old, meta, mode, _, params, header = inputs(work, tag)
    if mode != 3:
        raise ValueError("need a mode-3 weak-coupling run")
    cfg = json.loads((work/"runs"/(tag+"_run.json")).read_text())
    proc, k = tag.split("_", 1)[0], int(cfg["level"])
    if min(k, seed, replicas) < 1 or max(targets or [k]) > 15 or min(targets or [k]) < 1:
        raise ValueError("invalid coupling, seed or replica count")
    if seed+replicas > 900000000:
        raise ValueError("seed out of range")
    levels = list(dict.fromkeys(targets or [k]))
    name = RESOLVED[proc]
    dest.mkdir(parents=True, exist_ok=True)
    root = dest/tag
    info = integration(src.parent)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        path = Path(folder)/"event.lhe"
        with gzip.open(src, "rb") as a, path.open("wb") as b:
            shutil.copyfileobj(a, b)
        w, alpha, pt, _, _, j2 = np.array(list(lhe_columns(path, proc))).T
        validate_scales(old, header, alpha, k)
        x0 = j2 if proc == "jet" else pt
        read = ["ievt", "status", "isorh", "w_lhe", name]
        obs = load_table(old.with_suffix(".csv"), read)
        labels, _ = class_labels(old, mode, obs)
        sh = Path(folder)/"replay"
        cols = ["ievt", "status", "n_viol", "n_forced", "n_isr", "n_fsr"]
        if details:
            cols.extend(("n_other", "tmax", "heavy1", "heavy2", "forced1_a", "forced1_b"))
        def arrays(prefix):
            a = load_table(prefix.with_suffix(".csv"), read)
            b = load_table(prefix.with_suffix(".ceiling.csv"), cols)
            validate(a, b, w)
            if proc != "jet" and not np.isfinite(a[name]).all():
                raise ValueError("lost hard system")
            result = dict(bin=classify(a[name]), forced=b["n_forced"]>0,
                          isr=b["n_isr"]>0, fsr=b["n_fsr"]>0)
            if details:
                result.update({c: b[c] for c in cols[3:]})
                result.update(pt=a[name])
            return result
        base = arrays(old)
        key = dict(lhe=meta["input_sha256"], driver=sha(driver), hard=k,
                   proc=proc, tag=tag, n=len(w), seed=seed, cuts=list(CUTS),
                   j=info["J"], dj=info["dJ"], params=params.copy())
        if not np.allclose(np.abs(w), info["J"], rtol=1.e-6):
            raise ValueError("expected uniform absolute weights")
        if details:
            key["details"] = True
            base["before_pt"] = x0
        if root.exists():
            if json.loads((root/"settings.json").read_text()) != key:
                raise ValueError("cannot mix incompatible series")
        else:
            root.mkdir()
            np.savez_compressed(root/"events.npz", x=classify(x0), w=w, cls=labels, **base)
            (root/"settings.json").write_text(json.dumps(key, indent=2)+"\n")
        for i in range(replicas):
            for m in levels:
                result = root/f"ps{m}_{i}.npz"
                if result.is_file():
                    continue
                params[1] = str(seed+i)
                env = dict(os.environ, MG7_JOINT_ALPHA=f"{.118*2.**-m:.16f}")
                cmd = [str(driver), "--lhe", str(path), "--out", str(sh)] + params
                with (root/"last.log").open("w") as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
                text = sh.with_suffix(".summary.txt").read_text()
                if "exit_status = 0" not in text:
                    raise ValueError("driver reported failure")
                # Validate the replay setting using a reference vector at the
                # new coupling. The generator file itself remains at k.
                validate_scales(sh, text, np.full_like(alpha, .118*2.**-m), m)
                values = arrays(sh)
                if i == 0:
                    (root/f"ps{m}.txt").write_text(text)
                np.savez_compressed(Path(folder)/"result.npz", **values)
                (Path(folder)/"result.npz").replace(result)
                print(tag, k, m, i+1, len(w), "events", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("tag")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--driver", type=Path)
    p.add_argument("--replicas", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--levels", nargs="+", type=int)
    p.add_argument("--details", action="store_true", help="retain per-leg threshold and recoil data")
    args = p.parse_args()
    run(args.work, args.tag, args.driver or args.work/"build/shower_fixed",
        args.out, args.replicas, args.seed, args.levels, args.details)
