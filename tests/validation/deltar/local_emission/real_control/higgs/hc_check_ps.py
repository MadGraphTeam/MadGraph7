#!/usr/bin/env python3
"""Independent phase-space check of hc_eval.

  hc_check_ps.py WORK PTCUT [--points N --batches K]

Same MG5 matrix elements and PDFs (hc_me_batch), but kinematics written anew
in numpy with different variables: tau = x1 x2 and y, then the partonic c.m.
two-body split shat -> parton + H (cos theta over [-1,1], pT > PTCUT applied
as a cut). The H_T/2 scale is recomputed here.

  sigma = sum int dtau dy f f |M|^2/(2 shat) (1 - mH^2/shat)/(32 pi^2) dOmega  [x conv]
"""
import argparse
import ctypes
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from rc_vegas import Grid  # noqa: E402
from hc_vegas import Integrand, MX0  # noqa: E402

CONV = 389379660.0
S = 13000.0 ** 2


def kinematics(u, cut):
    n = u.shape[0]
    m2 = MX0 ** 2
    taumin = (np.sqrt(m2 + cut ** 2) + cut) ** 2 / S
    tau = taumin * (1 / taumin) ** u[:, 0]
    jac = tau * np.log(1 / taumin)
    ymax = -0.5 * np.log(tau)
    y = (2 * u[:, 1] - 1) * ymax
    jac = jac * 2 * ymax
    shat = tau * S
    rs = np.sqrt(shat)
    kk = (shat - m2) / (2 * rs)
    c = 2 * u[:, 2] - 1
    s = np.sqrt(np.clip(1 - c ** 2, 0, None))
    jac = jac * 2 * (2 * np.pi)  # dcos theta, trivial azimuth
    pt = kk * s
    ok = pt > cut
    ch, sh = np.cosh(y), np.sinh(y)
    p = np.zeros((n, 4, 4))
    x1 = np.sqrt(tau) * np.exp(y)
    x2 = np.sqrt(tau) * np.exp(-y)
    p[:, 0] = np.stack([x1 * 6500, 0 * x1, 0 * x1, x1 * 6500], 1)
    p[:, 1] = np.stack([x2 * 6500, 0 * x2, 0 * x2, -x2 * 6500], 1)
    ek, pzk = kk, kk * c
    eh, pzh = rs - kk, -kk * c
    p[:, 3] = np.stack([ch * ek + sh * pzk, kk * s, 0 * kk, sh * ek + ch * pzk], 1)
    p[:, 2] = np.stack([ch * eh + sh * pzh, -kk * s, 0 * kk, sh * eh + ch * pzh], 1)
    mth = np.sqrt(m2 + pt ** 2)
    mu = np.maximum(2.0, (mth + pt) / 2)
    w = jac * CONV / (2 * shat) * (1 - m2 / shat) / (32 * np.pi ** 2)
    return p, x1, x2, mu, np.where(ok, w, 0.0), ok


def evaluate(F, u, cut):
    p, x1, x2, mu, w, ok = kinematics(u, cut)
    n = u.shape[0]
    res = np.zeros((n, 6))
    idx = np.nonzero(ok)[0]
    if idx.size:
        pp = np.ascontiguousarray(p[idx])
        r = np.zeros((idx.size, 6))
        F.lib.hc_me_batch(ctypes.c_int(idx.size), pp.ctypes.data_as(ctypes.c_void_p),
                          np.ascontiguousarray(mu[idx]).ctypes.data_as(ctypes.c_void_p),
                          np.ascontiguousarray(x1[idx]).ctypes.data_as(ctypes.c_void_p),
                          np.ascontiguousarray(x2[idx]).ctypes.data_as(ctypes.c_void_p),
                          r.ctypes.data_as(ctypes.c_void_p))
        res[idx] = r
    full = w * res[:, 0]
    mg7 = w * (res[:, 1] + res[:, 3])
    return full, mg7


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('cut', type=float)
    ap.add_argument('--points', type=int, default=250000)
    ap.add_argument('--batches', type=int, default=16)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()
    if os.nice(0) < 18:
        os.nice(18 - os.nice(0))
    F = Integrand(a.work)
    g = Grid(3, 128)
    rng = np.random.default_rng(a.seed)
    for _ in range(8):
        x, jac, i = g.map(rng.random((100000, 3)))
        _, mg7 = evaluate(F, x, a.cut)
        g.refine(i, mg7 * jac)
    vals = []
    for _ in range(a.batches):
        x, jac, _ = g.map(rng.random((a.points, 3)))
        full, mg7 = evaluate(F, x, a.cut)
        vals.append([(full * jac).mean(), (mg7 * jac).mean()])
    v = np.array(vals)
    m, e = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
    print(f'check_ps higgs pT>{a.cut:g}: full {m[0]:.6f} +- {e[0]:.6f} | '
          f'mg7set {m[1]:.6f} +- {e[1]:.6f}  ({a.batches} x {a.points})')


if __name__ == '__main__':
    main()
