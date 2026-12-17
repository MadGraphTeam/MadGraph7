#!/usr/bin/env python3
"""Independent phase-space check of the VEGAS reference (jr_integrand.f90).

  jr_check_ps.py WORK CUT [--adapt-iters N --adapt-points N --points N --batches K --seed S]

Same matrix elements, PDFs and scale (libjr.so: jr_me_batch), but a
completely different parametrisation and Jacobian, written separately in numpy:

  dx1 dx2 = dtau dy  (tau log-mapped on [tau_min, 1], tau_min = (60 + 2 CUT)^2/S,
                      since sqrt(shat) >= sum of transverse masses >= m_ll + pT1 + pT2)
  dPhi_4(shat) = dPhi_2(shat; k1, Q) dQ^2/2pi dPhi_2(Q; k2, V) dM^2/2pi dPhi_2(V; e+, e-)
  dPhi_2(s; a, b) = |p*| dOmega / (16 pi^2 sqrt(s))

with M^2 Breit-Wigner mapped on [60^2, shat], Q^2 flat on [M^2, shat], k1 polar
angle in the partonic frame (its azimuth integrated, 2 pi), k2 and e+ angles in
the Q and V rest frames. All acceptance cuts (pT > CUT and |y| < 5 for both
partons, Delta R > 0.4) are applied as cuts. VEGAS (the Grid class of
jr_vegas.py) adapts on 9 variables, then frozen-grid batches give the estimate.
"""
import argparse, ctypes, json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jr_vegas  # noqa: E402

RTS = 13000.0
S = RTS ** 2
CONV = 389379660.0
MZ, WZ, MLL, YMAX, RJ = 91.188, 2.441404, 60.0, 5.0, 0.4


def boost(p, b):
    """boost 4-vectors p (n,4) by velocity b (n,3)"""
    b2 = (b ** 2).sum(1)
    g = 1 / np.sqrt(1 - b2)
    bp = (b * p[:, 1:]).sum(1)
    g2 = np.where(b2 > 0, (g - 1) / np.where(b2 > 0, b2, 1), 0)
    out = np.empty_like(p)
    out[:, 0] = g * (p[:, 0] + bp)
    out[:, 1:] = p[:, 1:] + (g2 * bp + g * p[:, 0])[:, None] * b
    return out


def two_body(m, ma, mb, cth, phi):
    """momenta of a (massless or not) along (cth, phi) and b opposite, in the rest frame of m"""
    q = np.sqrt(np.maximum((m ** 2 - (ma + mb) ** 2) * (m ** 2 - (ma - mb) ** 2), 0)) / (2 * m)
    sth = np.sqrt(np.maximum(1 - cth ** 2, 0))
    n = np.stack([sth * np.cos(phi), sth * np.sin(phi), cth], 1)
    pa = np.concatenate([np.sqrt(q ** 2 + ma ** 2)[:, None], q[:, None] * n], 1)
    pb = np.concatenate([np.sqrt(q ** 2 + mb ** 2)[:, None], -q[:, None] * n], 1)
    return pa, pb, q


class PS:
    def __init__(self, work):
        work = Path(work).resolve()
        self.F = jr_vegas.Integrand(work)   # jr_init: PDFs, model, alpha_s = 0.118
        self.lib = self.F.lib

    def __call__(self, x, cut):
        n = len(x)
        w = np.zeros(n)
        tmin = (MLL + 2 * cut) ** 2 / S
        tau = tmin ** (1 - x[:, 0])
        jt = tau * math.log(1 / tmin)
        ymx = -0.5 * np.log(tau)
        yb = ymx * (2 * x[:, 1] - 1)
        jy = 2 * ymx
        sh = tau * S
        rs = np.sqrt(sh)
        th1 = math.atan((MLL ** 2 - MZ ** 2) / (MZ * WZ))
        th2 = np.arctan((sh - MZ ** 2) / (MZ * WZ))
        th = th1 + x[:, 2] * (th2 - th1)
        m2 = MZ ** 2 + MZ * WZ * np.tan(th)
        jm = (th2 - th1) * ((m2 - MZ ** 2) ** 2 + (MZ * WZ) ** 2) / (MZ * WZ)
        q2 = m2 + x[:, 3] * (sh - m2)
        jq = sh - m2
        ok = (m2 > MLL ** 2) & (m2 < sh) & (q2 > m2) & (q2 < sh)
        m, q = np.sqrt(np.where(ok, m2, 1)), np.sqrt(np.where(ok, q2, 1))
        z = np.zeros(n)
        k1, Q, p1 = two_body(rs, z, q, 2 * x[:, 4] - 1, z)
        k2r, Vr, p2 = two_body(q, z, m, 2 * x[:, 5] - 1, 2 * np.pi * x[:, 6])
        epr, emr, p3 = two_body(m, z, z, 2 * x[:, 7] - 1, 2 * np.pi * x[:, 8])
        bQ = Q[:, 1:] / Q[:, :1]
        k2, V = boost(k2r, bQ), boost(Vr, bQ)
        bV = V[:, 1:] / V[:, :1]
        ep, em = boost(epr, bV), boost(emr, bV)
        bz = np.stack([z, z, np.tanh(yb)], 1)
        k1, k2, ep, em = (boost(v, bz) for v in (k1, k2, ep, em))
        def pt(v): return np.hypot(v[:, 1], v[:, 2])
        def rap(v): return 0.5 * np.log(np.maximum(v[:, 0] + v[:, 3], 1e-300) / np.maximum(v[:, 0] - v[:, 3], 1e-300))
        pt1, pt2, y1, y2 = pt(k1), pt(k2), rap(k1), rap(k2)
        dphi = np.abs(np.arctan2(k1[:, 2], k1[:, 1]) - np.arctan2(k2[:, 2], k2[:, 1]))
        dphi = np.minimum(dphi, 2 * np.pi - dphi)
        dr = np.hypot(y1 - y2, dphi)
        ok &= (pt1 > cut) & (pt2 > cut) & (np.abs(y1) < YMAX) & (np.abs(y2) < YMAX) & (dr > RJ)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return w, None
        x1 = np.sqrt(tau[idx]) * np.exp(yb[idx])
        x2 = np.sqrt(tau[idx]) * np.exp(-yb[idx])
        P = np.zeros((len(idx), 6, 4))
        P[:, 0] = np.stack([x1 * RTS / 2, 0 * x1, 0 * x1, x1 * RTS / 2], 1)
        P[:, 1] = np.stack([x2 * RTS / 2, 0 * x2, 0 * x2, -x2 * RTS / 2], 1)
        P[:, 2], P[:, 3], P[:, 4], P[:, 5] = ep[idx], em[idx], k1[idx], k2[idx]
        ht = pt(ep[idx]) + pt(em[idx]) + pt1[idx] + pt2[idx]
        mu = np.maximum(2.0, ht / 2)
        res = np.zeros((len(idx), 7))
        P = np.ascontiguousarray(P)
        self.lib.jr_me_batch(ctypes.c_int(len(idx)), P.ctypes.data_as(ctypes.c_void_p),
                             np.ascontiguousarray(mu).ctypes.data_as(ctypes.c_void_p),
                             np.ascontiguousarray(x1).ctypes.data_as(ctypes.c_void_p),
                             np.ascontiguousarray(x2).ctypes.data_as(ctypes.c_void_p),
                             res.ctypes.data_as(ctypes.c_void_p))
        i = idx
        dphi4 = (p1[i] / (16 * np.pi ** 2 * rs[i]) * (2 * 2 * np.pi)) * (jq[i] / (2 * np.pi)) \
            * (p2[i] / (16 * np.pi ** 2 * q[i]) * (2 * 2 * np.pi)) * (jm[i] / (2 * np.pi)) \
            * (p3[i] / (16 * np.pi ** 2 * m[i]) * (2 * 2 * np.pi))
        w[i] = CONV * res[:, 0] / (2 * sh[i]) * jt[i] * jy[i] * dphi4
        return w, (i, np.minimum(pt1[i], pt2[i]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('cut', type=float)
    ap.add_argument('--bins', type=int, default=128)
    ap.add_argument('--adapt-iters', type=int, default=10)
    ap.add_argument('--adapt-points', type=int, default=100000)
    ap.add_argument('--points', type=int, default=200000)
    ap.add_argument('--batches', type=int, default=8)
    ap.add_argument('--seed', type=int, default=5)
    a = ap.parse_args()
    F = PS(a.work)
    g = jr_vegas.Grid(9, a.bins)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for it in range(a.adapt_iters):
        x, jac, i = g.map(rng.random((a.adapt_points, 9)))
        w, _ = F(x, a.cut)
        fj = w * jac
        print(f'adapt {it}: {fj.mean():.6e} +- {fj.std() / math.sqrt(len(fj)):.2e} pass {np.mean(fj > 0):.3f}', flush=True)
        g.refine(i, fj)
    cuts = [c for c in jr_vegas.CUTS if c >= a.cut]
    means = {c: [] for c in cuts}
    within = {c: [] for c in cuts}
    for b in range(a.batches):
        x, jac, _ = g.map(rng.random((a.points, 9)))
        w, extra = F(x, a.cut)
        fj = w * jac
        for c in cuts:
            v = np.zeros_like(fj)
            if extra is not None:
                i, ptj2 = extra
                v[i] = fj[i] * (ptj2 > c)
            means[c].append(v.mean())
            within[c].append(v.std() / math.sqrt(len(v)))
        print(f'batch {b}: {means[cuts[0]][-1]:.6e} ({time.time() - t0:.0f} s)', flush=True)
    res = {}
    for c in cuts:
        m = np.array(means[c])
        e_s = m.std(ddof=1) / math.sqrt(len(m))
        e_w = math.sqrt((np.array(within[c]) ** 2).sum()) / len(m)
        res[str(c)] = dict(value=float(m.mean()), err=float(max(e_s, e_w)), err_batches=float(e_s), err_within=float(e_w))
        print(f'pT(j2)>{c}: {m.mean():.6e} +- {max(e_s, e_w):.2e} ({100 * max(e_s, e_w) / m.mean():.3f}%)', flush=True)
    out = Path(a.work) / 'results' / f'checkps_pt{int(a.cut)}.json'
    out.write_text(json.dumps(dict(cut=a.cut, args=vars(a) | {'work': str(a.work)}, results=res), indent=1, default=str))


if __name__ == '__main__':
    main()
