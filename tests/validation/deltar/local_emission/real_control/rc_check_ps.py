#!/usr/bin/env python3
"""Independent phase-space check of rc_eval.

  rc_check_ps.py WORK PROC PTCUT [--points N --batches K]

Same matrix elements and PDFs (rc_me_batch), but kinematics written anew in
numpy with different variables: tau = x1 x2 and y, then the partonic c.m.
two-body split shat -> parton + V (cos theta_j over [-1,1], pT > PTCUT applied
as a cut), dM^2/(2 pi), and V -> a b. The scale and the alpha_s choice are
recomputed here as well.

  sigma = sum int dtau dy f f |M|^2/(2 shat) (1-M^2/shat)/(32 pi^2) dOmega_j
              dM^2/(2 pi) beta/(32 pi^2) dOmega*        [x conv to pb]
"""
import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc_vegas import Grid, Integrand, MASS  # noqa: E402

CONV = 389379660.0
S = 13000.0 ** 2


def kinematics(u, proc, cut):
    n = u.shape[0]
    mmin2 = (2 * MASS['mt']) ** 2 if proc == 'top' else MASS['mll'] ** 2
    mdec = MASS['mt'] if proc == 'top' else 0.0
    taumin = (np.sqrt(mmin2 + cut ** 2) + cut) ** 2 / S
    tau = taumin * (1 / taumin) ** u[:, 0]
    jac = tau * np.log(1 / taumin)
    ymax = -0.5 * np.log(tau)
    y = (2 * u[:, 1] - 1) * ymax
    jac = jac * 2 * ymax
    shat = tau * S
    rs = np.sqrt(shat)
    m2max = shat - 2 * cut * rs
    ok = m2max > mmin2
    m2max = np.where(ok, m2max, mmin2 * (1 + 1e-12))
    if proc == 'dy':
        mz, wz = MASS['mz'], MASS['wz']
        t1 = np.arctan((mmin2 - mz ** 2) / (mz * wz))
        t2 = np.arctan((m2max - mz ** 2) / (mz * wz))
        th = t1 + u[:, 2] * (t2 - t1)
        m2 = mz ** 2 + mz * wz * np.tan(th)
        jac = jac * (t2 - t1) * ((m2 - mz ** 2) ** 2 + (mz * wz) ** 2) / (mz * wz)
    else:
        m2 = mmin2 * (m2max / mmin2) ** u[:, 2]
        jac = jac * m2 * np.log(m2max / mmin2)
    kk = (shat - m2) / (2 * rs)
    cj = 2 * u[:, 3] - 1
    sj = np.sqrt(np.clip(1 - cj ** 2, 0, None))
    jac = jac * 2 * (2 * np.pi)  # dcos, and the trivial azimuth
    pt = kk * sj
    ok &= pt > cut
    p = np.zeros((n, 5, 4))
    p[:, 0] = np.stack([rs / 2, 0 * rs, 0 * rs, rs / 2], axis=1)
    p[:, 1] = np.stack([rs / 2, 0 * rs, 0 * rs, -rs / 2], axis=1)
    p[:, 4] = np.stack([kk, kk * sj, 0 * kk, kk * cj], axis=1)
    pv = np.stack([rs - kk, -kk * sj, 0 * kk, -kk * cj], axis=1)
    m = np.sqrt(m2)
    beta = np.sqrt(np.clip(1 - 4 * mdec ** 2 / m2, 0, None))
    cth = 2 * u[:, 4] - 1
    sth = np.sqrt(np.clip(1 - cth ** 2, 0, None))
    ph = 2 * np.pi * u[:, 5]
    q = (m / 2) * beta
    qa = np.stack([m / 2, q * sth * np.cos(ph), q * sth * np.sin(ph), q * cth], axis=1)
    qb = qa * np.array([1, -1, -1, -1])
    for idx, qv in ((2, qa), (3, qb)):
        # boost from the V rest frame to the partonic c.m. frame
        e = (pv[:, 0] * qv[:, 0] + np.sum(pv[:, 1:] * qv[:, 1:], axis=1)) / m
        fac = (qv[:, 0] + e) / (pv[:, 0] + m)
        p[:, idx, 0] = e
        p[:, idx, 1:] = qv[:, 1:] + fac[:, None] * pv[:, 1:]
    jac = jac * beta / (32 * np.pi ** 2) * 4 * np.pi
    jac = jac * (1 - m2 / shat) / (32 * np.pi ** 2) / (2 * np.pi)
    # H_T/2 from transverse masses (z-boost invariant), max(2, .)
    mt = np.sqrt(np.clip((p[:, 2:, 0] + p[:, 2:, 3]) * (p[:, 2:, 0] - p[:, 2:, 3]), 0, None))
    mu = np.maximum(2.0, mt.sum(axis=1) / 2)
    x1 = np.sqrt(tau) * np.exp(y)
    x2 = np.sqrt(tau) * np.exp(-y)
    ok &= (x1 < 1) & (x2 < 1)
    return p, mu, x1, x2, shat, jac, ok, pt


def evaluate(F, u, proc, cut, running=True):
    p, mu, x1, x2, shat, jac, ok, pt = kinematics(u, proc, cut)
    n = u.shape[0]
    res = np.zeros((n, 6))
    idx = np.nonzero(ok)[0]
    if len(idx):
        pp = np.ascontiguousarray(p[idx])
        r = np.zeros((len(idx), 6))
        F.lib.rc_me_batch(ctypes.c_int(len(idx)), pp.ctypes.data_as(ctypes.c_void_p),
                          np.ascontiguousarray(mu[idx]).ctypes.data_as(ctypes.c_void_p),
                          np.ascontiguousarray(x1[idx]).ctypes.data_as(ctypes.c_void_p),
                          np.ascontiguousarray(x2[idx]).ctypes.data_as(ctypes.c_void_p),
                          r.ctypes.data_as(ctypes.c_void_p))
        res[idx] = r
    w = CONV * jac / (2 * shat) * res[:, 0] * ok
    if not running:
        return w, w
    nq = 3 if proc == 'top' else 1
    arun = np.array([F.alphas(m) if o else 0.118 for m, o in zip(mu, ok)])
    return w, w * (arun / 0.118) ** nq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('proc', choices=['top', 'dy'])
    ap.add_argument('cut', type=float)
    ap.add_argument('--points', type=int, default=250000)
    ap.add_argument('--batches', type=int, default=8)
    ap.add_argument('--adapt-iters', type=int, default=10)
    ap.add_argument('--adapt-points', type=int, default=100000)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--no-running', action='store_true', help='skip the (slow) running-coupling column')
    a = ap.parse_args()
    F = Integrand(a.work, a.proc)
    g = Grid(6, 256)
    rng = np.random.default_rng(a.seed)
    for it in range(a.adapt_iters):
        x, j, i = g.map(rng.random((a.adapt_points, 6)))
        w, _ = evaluate(F, x, a.proc, a.cut, running=False)
        fj = w * j
        print(f'adapt {it}: {fj.mean():.6e} +- {fj.std() / np.sqrt(len(fj)):.2e}', flush=True)
        g.refine(i, fj)
    est, run = [], []
    for b in range(a.batches):
        x, j, _ = g.map(rng.random((a.points, 6)))
        w, wr = evaluate(F, x, a.proc, a.cut, running=not a.no_running)
        est.append((w * j).mean())
        run.append((wr * j).mean())
    est, run = np.array(est), np.array(run)
    k = len(est)
    print('batch means', np.round(est, 4))
    print(f'CHECK {a.proc} pT>{a.cut:g}: fixed {est.mean():.6e} +- {est.std(ddof=1) / np.sqrt(k):.2e}'
          f' ({100 * est.std(ddof=1) / np.sqrt(k) / est.mean():.3f}%) running {run.mean():.6e}'
          f' +- {run.std(ddof=1) / np.sqrt(k):.2e}')


if __name__ == '__main__':
    main()
