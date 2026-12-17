#!/usr/bin/env python3
"""Measure H1 and the independent Born shower response on the same cuts.

The independent sampling units are MINT integration blocks, Born LHE events
and S events used to estimate the damping-scale law. Keep the full
cross-threshold covariance of each measurement. Units are pb per lambda^(b+1).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import legendre as leg

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent/"hard_limit")]
from br_analyse import Sample, CUTS, BORN_POWER
from distributions import write_csv
import hl_analyse as hl
from ulaw import measure

SCENARIOS = ["p13", "p15", "p13fz", "p15fz"]
NORM_SE = {"top": .0012, "dy": .0012, "higgs": .0013}
HARD = {"R": ("R", "all"), "H": ("H", "sup"), "H_zero": ("H", "zero"),
        "M": ("M", "all"), "G": ("MG", "all"), "M_B": ("M_muB", "all")}


def matrix_rows(proc, name, value, cov, **kw):
    if np.shape(value) != (len(CUTS),) or np.shape(cov) != (len(CUTS), len(CUTS)):
        raise ValueError("missing thresholds")
    if not np.isfinite(value).all() or not np.isfinite(cov).all() or not np.allclose(cov, cov.T):
        raise ValueError("invalid moment")
    if np.linalg.eigvalsh(cov).min() < -1e-9:
        raise ValueError("non-positive covariance")
    for j, cut in enumerate(CUTS):
        yield dict(process=proc, term=name, cut=int(cut), pb=value[j],
                   se_pb=np.sqrt(max(0., cov[j, j])), **kw,
                   **{f"cov_{int(c)}": cov[j, k] for k, c in enumerate(CUTS)})


def blocks(paths, name, factor):
    """Sum independent partonic channels. Each seed supplies new blocks."""
    means, internal, scatter = [], [], []
    cat, which = HARD[name]
    i, z = hl.CATS.index(cat), hl.ZS.index(which)
    use = [hl.CUTS.index(c) for c in CUTS]
    for channel, files in paths.items():
        points, variances = [], []
        for path in files:
            data = hl.read(path)
            if any(x["nmis"] or x["nother"] for x in data):
                raise ValueError(f"bad hard record in {path}")
            for x in data:
                if x["it"] <= 2:
                    continue
                n = x["ncalls"]*x["kp"]
                s = x["s1"][i, z, 4, use]
                q = x["s2"][i, z, 4, use]
                points.append(s/n)
                variances.append((q-s*s/n)/(n*(n-1)))
        if len(points) < 2:
            raise ValueError(f"{channel} has too few integration blocks")
        means.append(np.mean(points, axis=0))
        internal.append(np.sum(variances, axis=0)/len(points)**2)
        scatter.append(np.cov(np.array(points).T, ddof=1)/len(points))
    if not means:
        raise ValueError(f"missing input for {name}")
    cov = np.sum(scatter, axis=0)
    # Preserve the measured cross-cut scatter. Add independent noise where
    # within-block errors would imply a larger diagonal.
    cov += np.diag(np.maximum(np.sum(internal, axis=0)-np.diag(cov), 0.))
    return factor*np.sum(means, axis=0), factor**2*cov


def hard(work, proc):
    base = (work/"heft_response/hard" if proc == "higgs" else work/"hard_limit"/proc)
    cache = {}
    for name in HARD:
        prefix = "c[23]" if proc == "higgs" else ("E[1-4]" if name == "M_B" else "A[1-4]")
        if prefix not in cache:
            files = defaultdict(list)
            batches = sorted(base.glob(f"HL_{prefix}.files"))
            if len(batches) != (2 if proc == "higgs" else 4):
                raise ValueError(f"incomplete {proc}/{prefix}")
            for batch in batches:
                for line in batch.read_text().split():
                    key, raw = line.split("=", 1)
                    path = Path(raw)
                    if not path.is_file() or any(path in x for x in files.values()):
                        raise ValueError(f"missing or duplicate hard block {raw}")
                    files[key].append(path)
            if not all(len(v) == len(batches) for v in files.values()):
                raise ValueError("channel missing from a seed")
            cache[prefix] = files
        yield from matrix_rows(proc, name, *blocks(cache[prefix], name, 16**(BORN_POWER[proc]+1)))


def scale_fit(u, w, channel, order=4, minimum=2000):
    """Return fitted Legendre coefficients and their joint covariance.

    All small channels use the inclusive law. Include correlations between
    that law and the channel estimates made from the same input events.
    """
    if not (u.shape == w.shape == channel.shape) or u.ndim != 1 or len(w) < 2:
        raise ValueError("unaligned S weights")
    if not np.isfinite(w).all() or not np.all((u >= -1.e-8) & (u <= 1.+1.e-8)):
        raise ValueError("invalid S events")
    basis = leg.legvander(2*u-1, order)[:, 1:]*(2*np.arange(1, order+1)+1)
    names, c, influence = [], [], []
    for name in ["all"]+sorted(set(channel)):
        mask = np.ones(len(u), bool) if name == "all" else channel == name
        if name != "all" and mask.sum() < minimum:
            continue
        weights = mask*w
        if weights.sum() <= 0:
            raise ValueError("nonpositive calibration weight")
        z = weights/weights.sum()
        fit = z @ basis
        names.append(name)
        c.extend(fit)
        influence.append((basis-fit)*z[:, None])
    infl = np.hstack(influence)
    return names, np.array(c), infl.T @ infl


def projection(tail, ch, names, order, thresholds, weights):
    """Derivative wrt each start-scale coefficient, at all thresholds."""
    x = 1.-2.*np.clip(tail, 0., 1.)
    out = []
    for k in range(1, order+1):
        # Integral of P_k(2u-1) from the minimum allowed u to 1.
        basis = (leg.legval(x, [0.]*(k-1)+[1.])-leg.legval(x, [0.]*(k+1)+[1.]))/(4*k+2)
        for name in names:
            part = weights*basis*(ch == name)
            b = np.bincount(thresholds, part, minlength=len(CUTS)+1)
            out.append(np.cumsum(b[::-1])[-2::-1])
    return np.array(out).reshape(order, len(names), -1).transpose(2, 1, 0).reshape(len(CUTS), -1)


def eventwise(s, omega):
    """Sum over candidate emissions before forming the event covariance."""
    v = np.searchsorted(CUTS, s.pt, side="left")
    flat = s.ie*(len(CUTS)+1)+v
    bins = np.bincount(flat, weights=omega, minlength=s.n*(len(CUTS)+1)).reshape(s.n, -1)
    return np.cumsum(bins[:, :0:-1], axis=1)[:, ::-1]*s.w[:, None]*s.kscale


def response(s, proc, fit):
    names, c, cu = fit
    order = len(c)//len(names)
    ch = np.where(s.bornb, "bb", s.bornch)[s.ie]
    ch = np.where(np.isin(ch, names), ch, "all")
    jac = projection(s.omega, ch, names, order, np.searchsorted(CUTS, s.pt, side="left"),
                     s.w[s.ie]*s.kscale/s.n)
    om = s.omega_law(dict(zip(names, c.reshape(len(names), order))))
    x = eventwise(s, om)
    mean = x.mean(axis=0)
    shift = jac @ c
    uniform = eventwise(s, s.omega)
    if not np.allclose(mean-shift, uniform.mean(axis=0), rtol=2e-8, atol=2e-9):
        raise ValueError("integrated PDF and Legendre expansion disagree")
    cal = jac @ cu @ jac.T
    count = np.cov(x.T, ddof=1)/s.n
    norm = np.outer(mean, mean)*NORM_SE[proc]**2
    unorm = np.outer(mean-shift, mean-shift)*NORM_SE[proc]**2
    return mean, count+cal+norm, shift, cal, count, np.cov(uniform.T, ddof=1)/s.n+unorm


def actual_starts(born, s):
    """Use measured starts on the S sample and LO channel totals.

    Propagate the S/B normalisation as a ratio, conditional on the LO
    channel mixture. This check shares its S file with the scale fit.
    """
    y = eventwise(s, np.ones(len(s.ie)))
    mask = np.where(s.bornb, "bb", s.bornch)
    bmask = np.where(born.bornb, "bb", born.bornch)
    estimate, residual = np.zeros(len(CUTS)), np.zeros_like(y)
    for label in set(bmask):
        b = born.w[bmask == label].sum()/born.n
        take = mask == label
        weight = s.w[take].sum()
        if weight <= 0:
            raise ValueError("missing S channel")
        coef = y[take].sum(axis=0)/weight
        estimate += b*coef
        residual[take] = (y[take]-s.w[take, None]*coef)*(b*s.n/weight)
    return estimate, np.cov(residual.T, ddof=1)/s.n


def measured(work, proc):
    w = work/("heft_response" if proc == "higgs" else "born_response")
    prefix = "" if proc == "higgs" else proc+"_"
    scale_file = w/"delta8.lhe" if proc == "higgs" else w/"data"/f"{proc}_d8.lhe"
    names, c, cu = fit = scale_fit(*measure(scale_file, proc))
    law = json.loads((w/"ulaw.json").read_text())[proc+":d8"]
    target = [a for k in names for a in law[k]["c"]]
    if not np.allclose(c, target):
        raise ValueError("different start law")
    print(proc, names, c[:4], flush=True)
    out = w/"out"
    done = {r.split()[0] for r in (out/"status.txt").read_text().splitlines() if r.endswith(" 0")}
    def read(tag, level):
        if prefix+tag not in done:
            raise ValueError(f"missing recorder for {prefix+tag}")
        return Sample(out, prefix+tag, proc, level, .118)
    for config in SCENARIOS:
        s = read("max_"+config, 4)
        if not s.rb or s.n != 400000:
            raise ValueError("not the same Born campaign")
        val, cov, tilt, cal, fixed, uv = response(s, proc, fit)
        print(proc, config, "at 30 GeV", val[2], np.sqrt(cov[2, 2]), flush=True)
        yield from matrix_rows(proc, config, val, cov)
        yield from matrix_rows(proc, "tilt_"+config, tilt, cal)
        yield from matrix_rows(proc, "record_"+config, val, fixed)
        yield from matrix_rows(proc, "uniform_"+config, val-tilt, uv)
        if config == "p13":
            actual = read("d8keep_p13", 8)
            yield from matrix_rows(proc, "actual", *actual_starts(s, actual))
            del actual
        del s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("process", choices=sorted(BORN_POWER))
    p.add_argument("--hard-only", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rows = list(hard(a.work, a.process))
    if not a.hard_only:
        rows.extend(measured(a.work, a.process))
    write_csv(a.out/(a.process+".csv"), rows)


if __name__ == "__main__":
    main()
