#!/usr/bin/env python3
"""Use full per-draw covariances of the paired and projection integrations.

The first row contains soft radiation down to the generator cutoff. Keep
it for accounting only. Resolved cross sections start at 2 GeV.
"""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import PIN, digest

EDGES = (0, 2, 5, 10, 20, 30, 50, 100, np.inf)
WIDTH = len(EDGES)-1
GROUPS = {
    'top': [f'P0_gg_ttx/GF{i}.0' for i in (1, 2, 3)]+['P0_uux_ttx/GF1.0', 'P0_uxu_ttx/GF1.0'],
    'dy': [f'P0_{q}_emep/GF{i}.0' for q in ('ddx', 'dxd', 'uux', 'uxu') for i in (1, 2)],
    'higgs': ['P0_gg_x0_no_ta/GF1.0'],
}
BOUNDS = ('R', 'F1', 'W1', 'F_survival', 'W_survival', 'debit', 'running',
          *(f'D{2**k}' for k in range(8, -1, -1)), 'bounded', 'positive', 'empty', 'defect')
PROJECTION = ('R', 'floor', 'mass', 'regulator', 'proj_F', 'proj_X', 'proj_Y',
              'keep_F', 'keep_X', 'keep_Y', 'proj_defect', 'keep_defect', 'empty',
              'positive_W', 'positive_F', 'heavy_floor')


@dataclass
class Moments:
    n: int
    names: tuple
    mean: np.ndarray
    cov: np.ndarray

    def matrices(self, cumulative):
        masks = np.triu(np.ones((WIDTH, WIDTH))) if cumulative else np.eye(WIDTH)
        v = {k: np.kron(c, masks) for k, c in zip(self.names, np.eye(len(self.names)))}
        if self.names == BOUNDS:
            v["first"] = v["F1"] + v["W1"]
            v["first_shift"] = v["first"]-v["R"]
            v["analytic"] = sum(v[k] for k in BOUNDS[3:7])
            v["D0"] = v["analytic"]
            for i in range(8, -1, -1):
                den = 2**i
                v[f"resid{den}"] = v[f"D{den}"]-v["analytic"]
                if i < 8:
                    # Remove the first uncalculated (linear in lambda) term.
                    v[f"rich{den}"] = 2*v[f"resid{2*den}"]-v[f"resid{den}"]
        else:
            v["ordinary_floor"] = v["floor"] - v["heavy_floor"]
            v["loss"] = v["mass"] + v["regulator"]
            v["resolved"] = v["R"] - v["floor"]
            for label in ("proj", "keep"):
                v[label] = v[label+"_F"] + v[label+"_Y"]
                v[label+"_direct"] = v[label+"_F"] + v[label+"_X"]
                v[label+"_test"] = v[label+"_Y"] - v[label+"_X"]
                v[label+"_shift"] = v[label]-v["R"]
            v["sample_loss"] = v["keep"] - v["proj"]
            v["sample_test"] = v["sample_loss"] - v["loss"]
        return v

    def project(self, mat):
        x = mat@self.mean
        cov = mat@self.cov@mat.T
        return x, cov


def check_iteration(lines, projection):
    names = PROJECTION if projection else BOUNDS
    m = len(names)*WIDTH
    n, ab, sg = lines[0].split()
    n, ab, sg = int(n), float(ab), float(sg)
    if len(lines) != m+3 or n < 2 or not np.isfinite([ab, sg]).all() or ab <= 0 or abs(sg) > ab*(1+2.e-10):
        raise ValueError("incomplete or invalid MINT iteration")
    data = np.array([[float(x) for x in line.split()] for line in lines[1:]])
    if data.shape != (m+2, m) or not np.isfinite(data).all():
        raise ValueError("inconsistent size or nonfinite input")
    sums, largest, square = data[0], data[1], data[2:]
    mean = sums/n
    cov = (square/n-np.outer(mean, mean))/(n-1)
    if not np.array_equal(square, square.T) or np.any(largest < 0) or np.any(abs(mean) > largest*(1+1.e-11)):
        raise ValueError("inconsistent raw moments")
    # Detect corruption even when the first soft bin is much larger than
    # the measured bins. Offsets with effectively zero scale need a floor.
    scales = np.sqrt(np.maximum(square.diagonal(), 1.e-50))
    if np.linalg.eigvalsh(cov/np.outer(scales, scales)*(n*(n-1)))[0] < -5.e-8:
        raise ValueError("nonpositive second moments")
    rows = dict(zip(names, mean.reshape(-1, WIDTH)))
    total = sum(rows[k] for k in (("positive_F", "positive_W") if projection else ("positive",)))
    if np.any(rows["empty"][1:]) or abs(sum(total+rows['empty'])-sg) > 1.e-8*ab:
        raise ValueError("failed sum of signed weights")
    for k in names:
        if "defect" in k and (np.any(rows[k] < 0) or sum(rows[k]) > 1.e-9*ab):
            raise ValueError("local leading violation")
    if projection:
        for tag in ('proj', 'keep'):
            expected = rows["R"] - rows["floor"]
            if tag == 'proj':
                expected -= rows["mass"]+rows["regulator"]
            if not np.allclose(rows[tag+"_F"]+rows[tag+"_X"], expected, rtol=2.e-10, atol=1.e-9*ab):
                raise ValueError("wrong projected rate")
    elif not np.allclose(rows["positive"]-rows["bounded"], rows["D1"], rtol=1.e-10, atol=1.e-9*ab):
        raise ValueError("kernel contrast and endpoint disagree")
    return Moments(n, names, mean, cov)


def merge(blocks, subsamples):
    # Iterations estimate the same integral. Distinct integration groups add.
    if not blocks or any(m.names != blocks[0].names for m in blocks):
        raise ValueError("cannot merge moment sets")
    n = sum(m.n for m in blocks)
    c = [m.n/n if subsamples else 1. for m in blocks]
    return Moments(n, blocks[0].names, sum(w*m.mean for w, m in zip(c, blocks)),
                   sum(w**2*m.cov for w, m in zip(c, blocks)))


def integration(file, niter, npoint, projection):
    lines = file.read_text().splitlines()
    stride = WIDTH*len(PROJECTION if projection else BOUNDS)+3
    if niter < 1 or len(lines) != niter*stride:
        raise ValueError(f"incomplete integration in {file}")
    parts = [check_iteration(lines[i:i+stride], projection) for i in range(0, len(lines), stride)]
    if any(m.n != npoint for m in parts):
        raise ValueError("changed draw count")
    return merge(parts, True)


def validate_variant(code, book, projection, support):
    """Distinguish the unmodified probe and heavy-flavour support control."""
    guard = (Path(__file__).with_name("support.inc").read_text().strip() in code)
    trace = "if (dr_k.gt.1d5) then" in code
    if (book.get("support", False) != support or guard != support
            or book.get("trace", False) != trace or (projection and (trace or support))):
        raise ValueError("inconsistent support or trace in paired probe")
    book.update(support=support, trace=trace)


def read_source(path, proc, projection, groups=None, support=False):
    book = json.loads((path/"provenance.json").read_text())
    groups = GROUPS[proc] if groups is None else groups
    # The first exports predate the explicit switch in the run manifest.
    # Check the real size of the accumulator in the compiled source too.
    code = (path/"SubProcesses/deltar_local.f").read_text()
    size = WIDTH*len(PROJECTION if projection else BOUNDS)
    if code.count(f"integer,parameter :: nvar={size}\n") != 1:
        raise ValueError("unexpected probe in export")
    validate_variant(code, book, projection, support)
    book.setdefault("projection", projection)
    if (book["groups"] != groups or book["export"] != proc+"_rawmc" or book["source"] != PIN
            or book["plain"] or book.get("projection", False) != projection):
        raise ValueError(f"wrong channel inventory or generator in {path}")
    for name in ('Cards/run_card.dat', 'Cards/param_card.dat', 'Source/alfas_functions.f'):
        if digest(path/name) != book["hashes"][name]:
            raise ValueError("input changed since launch")
    blocks = []
    archive = {}
    for channel in groups:
        gf = path/"SubProcesses"/channel
        for name in ('randinit', 'input_app.txt'):
            if digest(gf/name) != book["hashes"][str((gf/name).relative_to(path))]:
                raise ValueError("seed or fold settings changed")
        src = gf/"integrands.dat"
        if not (gf/"res_1").is_file():
            raise ValueError("unfinished integration")
        blocks.append(integration(src, book["iterations"], book["points"], projection))
        archive[channel] = digest(src)
    book["moments"] = archive
    book["instrumented"] = {k: digest(path/"SubProcesses"/k) for k in PIN}
    return merge(blocks, False), book


def chi(x, cov, precision=0.):
    # Only use independent, nonempty bins. The disjoint bins do retain
    # statistical correlations from the same underlying Born draws.
    w, z = np.linalg.eigh(.5*(cov+cov.T))
    if w[0] < -max(precision, 1.e-8*max(w[-1], 1.e-20)):
        raise ValueError("bad covariance")
    ok = w > max(precision, 1.e-10*max(w[-1], 0.))
    return sum((x@z[:, ok])**2/w[ok]), int(sum(ok))


def report(proc, obs):
    rows, tests = [], []
    projected = obs.names == PROJECTION
    keys = ('proj_test', 'keep_test', 'sample_test') if projected else (
        'first_shift', 'resid256', 'rich128', 'rich64', 'rich32', 'rich16', 'D1')
    for cumulative in (False, True):
        m = obs.matrices(cumulative)
        bins = [dict(process=proc, cumulative=int(cumulative), low=x,
                     high=(np.inf if cumulative else y), n=obs.n)
                for x, y in zip(EDGES, EDGES[1:])]
        for name, mat in m.items():
            x, cov = obs.project(mat)
            for j, r in enumerate(bins):
                r[name] = x[j]
                r[name+"_se"] = np.sqrt(max(cov[j, j], 0.))
            if not cumulative and name in keys:
                for lo in (2, 10, 30):
                    i = EDGES.index(lo)
                    # A contrast can vanish exactly in a subset of bins.
                    # Bound the loss of precision relative to the original moments.
                    raw = abs(mat[i:]) @ abs(obs.cov) @ abs(mat[i:]).T
                    c, rank = chi(x[i:], cov[i:, i:], 1.e-12*raw.diagonal().max())
                    tests.append(dict(process=proc, name=name, min_pt=lo, chi2=c, rank=rank))
        if projected:
            for key in ("floor", "mass", "regulator", "loss", "sample_loss", "heavy_floor"):
                # Fractions of full R including the covariance with the denominator.
                for j, r in enumerate(bins):
                    denom = r["R"]
                    if denom <= 0:
                        raise ValueError("nonpositive real density")
                    ratio = r[key]/denom
                    grad = (m[key][j]-ratio*m["R"][j])/denom
                    r[key+"_pct"] = 100*ratio
                    r[key+"_pct_se"] = 100*np.sqrt(max(0., grad@obs.cov@grad))
        rows.extend(bins[1:])
    return rows, tests


def write(path, rows):
    with path.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def process(root, out, projection, processes, support=False):
    rows, tests, archive, seeds = [], [], {}, set()
    if projection and support:
        raise ValueError("support control requires derivative probe")
    label = "projection" if projection else ("support" if support else "derivative")
    for proc in processes:
        prefix = "projection_" if projection else ("guard_" if support else "")
        obs, info = read_source(root/(prefix+proc), proc, projection, support=support)
        used = set(range(info['seed'], info['seed']+len(info['groups'])))
        if used & seeds:
            raise ValueError("duplicate seeds")
        seeds |= used
        archive[proc] = info
        sample, joint = report(proc, obs)
        rows.extend(sample)
        tests.extend(joint)
        print(proc, label, obs.n, "draws")
    out.mkdir(parents=True, exist_ok=True)
    write(out/f"first_{label}.csv", rows)
    write(out/f"first_{label}_tests.csv", tests)
    (out/f"first_{label}.json").write_text(json.dumps(archive, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("processes", nargs="+", choices=GROUPS)
    switch = p.add_mutually_exclusive_group()
    switch.add_argument("--projection", action="store_true")
    switch.add_argument("--support", action="store_true")
    a = p.parse_args()
    process(a.root, a.dest, a.projection, a.processes, a.support)
