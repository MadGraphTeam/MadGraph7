#!/usr/bin/env python3
"""VEGAS integration of the pure real density of p p > e+ e- j j (the REAL
term of p p > e+ e- j [QCD]) above cuts on the second anti-kT jet pT.
Adapted from ../rc_vegas.py.

  jr_vegas.py WORK PTMIN [--points N --batches K --workers W ...]

WORK holds libjr.so and param_card.dat (jr_build.py). The grid is adapted on
the fixed-coupling integrand at the cut PTMIN, then frozen; the final numbers
come from K independent frozen-grid batches. Every batch also accumulates all
higher cuts of CUTS (pT(j2) = min(pT1, pT2) > cut), so overlapping runs
cross-check. Results (JSON) go to WORK/results/jet_ptPTMIN_TAG.json.
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

CUTS = [30, 50, 75, 100, 150, 200]
NOUT = 14
NDIM = 9
MASS = dict(mz=91.188, wz=2.441404, mll=60.0, ymax=5.0, rjet=0.4)
COMP = ['fixed', 'running', None, None, None, None, 'gg', 'qqbar', 'qg', 'qq', 'b_init', 'c_init']


class Integrand:
    def __init__(self, work, proc='jet'):
        work = Path(work).resolve()
        self.lib = ctypes.CDLL(str(work / 'libjr.so'))
        grid = Path(os.environ.get('RC_PDF_GRID', work / 'NNPDF23nlo_as_0119_qed_mem0.grid'))
        card = work / 'param_card.dat'
        self.lib.jr_init(ctypes.c_double(MASS['mz']), ctypes.c_double(MASS['wz']),
                         ctypes.c_double(MASS['mll']), ctypes.c_double(MASS['ymax']),
                         ctypes.c_double(MASS['rjet']), str(card).encode() + b'\0',
                         str(grid).encode() + b'\0')

    def __call__(self, x, ptmin):
        x = np.ascontiguousarray(x, dtype=np.float64)
        n = x.shape[0]
        out = np.zeros((n, NOUT))
        self.lib.jr_eval(ctypes.c_int(n), x.ctypes.data_as(ctypes.c_void_p),
                         ctypes.c_double(ptmin), ctypes.c_int(NOUT),
                         out.ctypes.data_as(ctypes.c_void_p))
        return out

    def alphas(self, q):
        a = ctypes.c_double()
        self.lib.jr_alphas(ctypes.c_double(q), ctypes.byref(a))
        return a.value


class Grid:
    """Plain VEGAS map: nb bins per dimension, piecewise linear."""

    def __init__(self, ndim, nb):
        self.edges = np.tile(np.linspace(0, 1, nb + 1), (ndim, 1))
        self.nb = nb

    def map(self, u):
        n, d = u.shape
        y = u * self.nb
        i = np.minimum(y.astype(int), self.nb - 1)
        f = y - i
        x = np.empty_like(u)
        jac = np.ones(n)
        for k in range(d):
            lo = self.edges[k, i[:, k]]
            w = self.edges[k, i[:, k] + 1] - lo
            x[:, k] = lo + f[:, k] * w
            jac *= w * self.nb
        return x, jac, i

    def refine(self, i, fj, alpha=1.5):
        d = np.zeros((self.edges.shape[0], self.nb))
        for k in range(self.edges.shape[0]):
            d[k] = np.bincount(i[:, k], weights=fj ** 2, minlength=self.nb)
        for k in range(self.edges.shape[0]):
            dk = d[k]
            if dk.sum() <= 0:
                continue
            # smoothing as in Lepage's VEGAS
            sm = dk.copy()
            sm[0] = (dk[0] + dk[1]) / 2
            sm[-1] = (dk[-2] + dk[-1]) / 2
            sm[1:-1] = (dk[:-2] + dk[1:-1] + dk[2:]) / 3
            sm /= sm.sum()
            r = np.where(sm > 0, ((sm - 1) / np.log(np.where(sm > 0, sm, 1))) ** alpha, 0)
            r = np.where(sm >= 1 - 1e-12, 1, r)
            r = np.nan_to_num(r)
            if r.sum() <= 0:
                continue
            cum = np.concatenate([[0], np.cumsum(r)])
            targets = np.linspace(0, cum[-1], self.nb + 1)
            old = self.edges[k]
            new = np.interp(targets, cum, old)
            new[0], new[-1] = 0.0, 1.0
            self.edges[k] = new


_F = None


def cut_key(c):
    """JSON key of a cut: '50' for 50.0, '37.5' otherwise."""
    return str(int(c)) if float(c).is_integer() else repr(float(c))


def _init_worker(work, proc):
    global _F
    os.nice(18 - os.nice(0)) if os.nice(0) < 18 else None
    _F = Integrand(work, proc)


def _batch(args):
    edges, nb, seed, npts, ptmin, chunk = args
    g = Grid(NDIM, nb)
    g.edges = edges
    rng = np.random.default_rng(seed)
    cuts = sorted({float(c) for c in CUTS if c >= ptmin - 1e-9} | {float(ptmin)})
    acc = {c: np.zeros((len(COMP), 2)) for c in cuts}
    done = 0
    while done < npts:
        m = min(chunk, npts - done)
        x, jac, _ = g.map(rng.random((m, NDIM)))
        out = _F(x, ptmin)
        pt = out[:, 2]
        for c in cuts:
            sel = pt > c
            for j, name in enumerate(COMP):
                if name is None:
                    continue
                v = out[:, j] * jac * sel
                acc[c][j, 0] += v.sum()
                acc[c][j, 1] += (v ** 2).sum()
        done += m
    return {cut_key(c): a.tolist() for c, a in acc.items()}


def adapt(F, ptmin, nb, iters, npts, seed, log):
    g = Grid(NDIM, nb)
    rng = np.random.default_rng(seed)
    for it in range(iters):
        x, jac, i = g.map(rng.random((npts, NDIM)))
        out = F(x, ptmin)
        fj = out[:, 0] * jac
        mean = fj.mean()
        err = fj.std() / np.sqrt(npts)
        log(f'adapt {it:2d}: {mean:.6e} +- {err:.2e} ({100 * err / mean:.3f}%), '
            f'rel. std/pt {fj.std() / mean:.3f}, zero frac {np.mean(fj == 0):.3f}')
        g.refine(i, fj)
    return g


def combine(results, npts):
    """Mean of batch means; error from the batch scatter and, for reference,
    from the pooled within-batch variance."""
    out = {}
    for c in results[0]:
        arr = np.array([r[c] for r in results])  # (K, ncomp, 2)
        k = arr.shape[0]
        means = arr[:, :, 0] / npts
        var_in = arr[:, :, 1] / npts - means ** 2
        mean = means.mean(axis=0)
        err_scatter = means.std(axis=0, ddof=1) / np.sqrt(k) if k > 1 else np.zeros_like(mean)
        err_within = np.sqrt(var_in.sum(axis=0) / (npts * k * k))
        out[str(c)] = {name: dict(value=mean[j], err_batches=err_scatter[j], err_within=err_within[j])
                       for j, name in enumerate(COMP) if name is not None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('ptmin', type=float)
    ap.add_argument('--bins', type=int, default=256)
    ap.add_argument('--adapt-iters', type=int, default=12)
    ap.add_argument('--adapt-points', type=int, default=200000)
    ap.add_argument('--points', type=int, default=1000000, help='points per batch')
    ap.add_argument('--batches', type=int, default=12)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--tag', default='a')
    a = ap.parse_args()
    if a.workers > 1:
        ap.error('at most 1 local worker (single-CPU budget)')
    a.proc = 'jet'
    work = a.work.resolve()
    (work / 'results').mkdir(exist_ok=True)
    stem = f'{a.proc}_pt{int(a.ptmin)}_{a.tag}'
    logf = (work / 'results' / f'{stem}.log').open('w')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    _init_worker(work, a.proc)
    g = adapt(_F, a.ptmin, a.bins, a.adapt_iters, a.adapt_points, a.seed * 1000003, log)
    log(f'adaptation done in {time.time() - t0:.0f} s')
    seeds = [a.seed * 1000003 + 17 + 7919 * b for b in range(a.batches)]
    jobs = [(g.edges, a.bins, s, a.points, a.ptmin, 50000) for s in seeds]
    t1 = time.time()
    results = []
    for j in jobs:   # sequential: one CPU
        results.append(_batch(j))
        log(f'batch {len(results)}/{len(jobs)} done at {time.time() - t1:.0f} s')
    log(f'{a.batches} batches x {a.points} points in {time.time() - t1:.0f} s')
    res = combine(results, a.points)
    for c, r in res.items():
        f, run = r['fixed'], r['running']
        log(f'pT>{c:>4}: fixed {f["value"]:.6e} +- {f["err_batches"]:.2e} '
            f'({100 * f["err_batches"] / f["value"]:.3f}%, within {100 * f["err_within"] / f["value"]:.3f}%)'
            f' | running {run["value"]:.6e} +- {run["err_batches"]:.2e}')
    meta = dict(proc=a.proc, ptmin=a.ptmin, bins=a.bins, adapt_iters=a.adapt_iters,
                adapt_points=a.adapt_points, points=a.points, batches=a.batches, seed=a.seed,
                seconds=time.time() - t0, edges=g.edges.tolist())
    (work / 'results' / f'{stem}.json').write_text(json.dumps(dict(meta=meta, results=res,
                                                                    batches=results), indent=1))


if __name__ == '__main__':
    main()
