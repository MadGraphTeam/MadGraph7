#!/usr/bin/env python3
"""VEGAS integration of the pure gg->H real-emission density above pT(H) cuts.

  hc_vegas.py WORK PTMIN [--points N --batches K ...]   (one process, nice 18)

WORK holds libhc_higgs.so and param_card_higgs.dat (hc_build.py). The grid is
adapted on the fixed-coupling integrand with the lower cut PTMIN, then frozen;
the final numbers come from K independent frozen-grid batches. Every batch
also accumulates all higher cuts of CUTS, so overlapping runs cross-check.
Results (JSON) go to WORK/results/higgs_ptPTMIN_TAG.json.
Uses the VEGAS map and batch combination of ../rc_vegas.py unchanged.
"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rc_vegas  # noqa: E402
from rc_vegas import Grid, cut_key, combine  # noqa: E402

CUTS = [10, 20, 30, 50, 75, 100, 150, 200]
NOUT = 13
NDIM = 3
MX0 = 125.0
CKAPPA = 1.0   # cosa * kHgg of the card (checked against the model at init)
# column -> name; 'mg7' = gg + qg (MG7's real set), 'full' adds q qbar -> H g
COMP = ['full', 'full_running', None, None, None, 'gg', 'qqbar', 'qg', 'b_init', 'c_init',
        'full_analytic', 'mg7', 'mg7_running']


class Integrand:
    def __init__(self, work, quiet=False):
        work = Path(work).resolve()
        self.lib = ctypes.CDLL(str(work / 'libhc_higgs.so'))
        grid = Path(os.environ.get('RC_PDF_GRID', work / 'NNPDF23nlo_as_0119_qed_mem0.grid'))
        card = work / 'param_card_higgs.dat'
        self.lib.hc_init(ctypes.c_double(MX0), ctypes.c_double(CKAPPA),
                         str(card).encode() + b'\0', str(grid).encode() + b'\0')
        par = self.params()
        if abs(par['MX0'] - MX0) > 1e-9 or abs(par['cosa'] * par['kHgg'] - CKAPPA) > 1e-12 \
                or abs(par['sina']) > 1e-12 or abs(par['alpha_s'] - 0.118) > 1e-12:
            raise RuntimeError(f'model parameters differ from the assumed card: {par}')

    def params(self):
        a = (ctypes.c_double * 8)()
        self.lib.hc_params(a)
        return dict(zip(['MX0', 'vev', 'cosa', 'kHgg', 'sina', 'kAgg', 'gHgg', 'alpha_s'], list(a)))

    def __call__(self, x, ptmin, ptmax=-1.0):
        x = np.ascontiguousarray(x, dtype=np.float64)
        n = x.shape[0]
        out = np.zeros((n, NOUT))
        self.lib.hc_eval(ctypes.c_int(n), x.ctypes.data_as(ctypes.c_void_p),
                         ctypes.c_double(ptmin), ctypes.c_double(ptmax), ctypes.c_int(NOUT),
                         out.ctypes.data_as(ctypes.c_void_p))
        return out

    def alphas(self, q):
        a = ctypes.c_double()
        self.lib.hc_alphas(ctypes.c_double(q), ctypes.byref(a))
        return a.value


_F = None


def _init_worker(work):
    global _F
    if os.nice(0) < 18:
        os.nice(18 - os.nice(0))
    _F = Integrand(work)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('ptmin', type=float)
    ap.add_argument('--bins', type=int, default=256)
    ap.add_argument('--adapt-iters', type=int, default=10)
    ap.add_argument('--adapt-points', type=int, default=100000)
    ap.add_argument('--points', type=int, default=500000, help='points per batch')
    ap.add_argument('--batches', type=int, default=12)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--tag', default='a')
    a = ap.parse_args()
    work = a.work.resolve()
    (work / 'results').mkdir(exist_ok=True)
    stem = f'higgs_pt{int(a.ptmin)}_{a.tag}'
    logf = (work / 'results' / f'{stem}.log').open('w')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    rc_vegas.COMP = COMP  # combine() iterates over rc_vegas.COMP
    t0 = time.time()
    _init_worker(work)
    log(f'model parameters: {_F.params()}')
    # adapt on the fixed-coupling MG7-set integrand (column 12), as rc_vegas.adapt
    g = Grid(NDIM, a.bins)
    rng = np.random.default_rng(a.seed * 1000003)
    for it in range(a.adapt_iters):
        x, jac, i = g.map(rng.random((a.adapt_points, NDIM)))
        fj = _F(x, a.ptmin)[:, 11] * jac
        mean, err = fj.mean(), fj.std() / np.sqrt(a.adapt_points)
        log(f'adapt {it:2d}: {mean:.6e} +- {err:.2e} ({100 * err / mean:.3f}%), '
            f'rel. std/pt {fj.std() / mean:.3f}, zero frac {np.mean(fj == 0):.3f}')
        g.refine(i, fj)
    log(f'adaptation done in {time.time() - t0:.0f} s')
    seeds = [a.seed * 1000003 + 17 + 7919 * b for b in range(a.batches)]
    jobs = [(g.edges, a.bins, s, a.points, a.ptmin, 50000) for s in seeds]
    t1 = time.time()
    results = [_batch(j) for j in jobs]
    log(f'{a.batches} batches x {a.points} points in {time.time() - t1:.0f} s')
    res = combine(results, a.points)
    for c, r in res.items():
        f, m, run = r['full'], r['mg7'], r['mg7_running']
        log(f'pT>{c:>4}: mg7set {m["value"]:.6e} +- {m["err_batches"]:.2e} '
            f'({100 * m["err_batches"] / m["value"]:.3f}%, within {100 * m["err_within"] / m["value"]:.3f}%)'
            f' | full {f["value"]:.6e} | running(mg7set) {run["value"]:.6e} +- {run["err_batches"]:.2e}'
            f' | analytic/MG5 {r["full_analytic"]["value"] / f["value"]:.12f}')
    meta = dict(proc='higgs', ptmin=a.ptmin, bins=a.bins, adapt_iters=a.adapt_iters,
                adapt_points=a.adapt_points, points=a.points, batches=a.batches, seed=a.seed,
                seconds=time.time() - t0, params=_F.params(), edges=g.edges.tolist())
    (work / 'results' / f'{stem}.json').write_text(json.dumps(dict(meta=meta, results=res,
                                                                    batches=results), indent=1))


if __name__ == '__main__':
    main()
