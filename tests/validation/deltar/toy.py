#!/usr/bin/env python3
"""Deterministic quadrature validation of MC@NLO-Delta_r in the two-leg toy model.

References: MCatNLO_Delta_toy_model_v009.pdf (sects. 5, 6, 8) and
the common-real construction in dev/notes/amcatnlo_deltar.

Physical variables are the two ordering scales (t1, t2) = (x y, x (1-y)) on the
triangle t1 + t2 < 1, with dz = dx dy = dt1 dt2 / x.  At a resolved point
(t_i > t0) the hard density of sector i is h_i = H_i^(Delta) (continuation G_H:
legs start at t1 and t2) and the S density with a globally first emission on
leg i is s_i(z, z') = K_i Pi(t_i)^2 sum_k S_k^(Delta)(z') (continuation G_S,i:
both legs start at t_i), where z' is the independent auxiliary point.  The
design transfers

    d_i = 1[h_i s_i < 0] sgn(h_i) min(|h_i|, |s_i|),
    h_i -> h_i - r d_i,  s_i -> s_i + r d_i,

so that the prediction changes by exactly r * sum_i int d_i (G_S,i - G_H).  The
v009 sect. 8 prescription corresponds to d_i = h_i at r = 1 ("full transfer").
All integrals over z' use the exact law of sum_k S_k^(Delta)(z') sampled on
quadrature nodes, so min(|h|, |s|) is evaluated at fixed (z, z') before z' is
integrated, as required for the absolute weight.

Run ``python toy.py --out DIR`` to write machine-readable results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import spence

CHOICES = ("ordinary", "redistributed")
R_VALUES = (0.0, 0.5, 1.0)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Model:
    """Two independent radiating legs, eqs. (64)-(74) of v009."""

    def __init__(self, a, B=2.0, V=1.0, lam=0.8, t0=1e-6):
        self.a, self.B, self.V, self.lam, self.t0 = float(a), B, V, lam, t0
        self.aB = self.a * B
        self.sigma_tot = B + self.a * V
        self.p_empty = float(self.Pi(t0) ** 2)  # eq. (150)

    def L(self, t):
        return -np.log(np.maximum(t, self.t0))

    def Pi(self, t):
        """Pi(t, 1) of eq. (71), frozen at t0."""
        return np.exp(-0.5 * self.a * self.L(t) ** 2)

    def n(self, T, c):
        """Mean number of photons with v > 2c from a leg starting at T, eq. (102).

        Closed form: n = -a [F(U) - F(c)], F(t) = log c log t - Li2(-t/c),
        U = min(T, 1-c); zero for an empty interval.
        """
        T = np.asarray(T, dtype=float)
        U = np.minimum(T, 1.0 - c)
        Us = np.maximum(U, c)
        lc = math.log(c)
        F = lambda t: lc * np.log(t) - spence(1.0 + t / c)  # Li2(w) = spence(1-w)
        return np.where(U > c, -self.a * (F(Us) - F(c)), 0.0)

    def kin(self, t1, t2):
        """Sector weights at physical point (t1, t2); see eqs. (65)-(86), (153)."""
        a, B, V, lam, aB = self.a, self.B, self.V, self.lam, self.aB
        x = t1 + t2
        pi1, pi2 = self.Pi(t1), self.Pi(t2)
        dl = pi1 * pi2  # matching factor, eq. (84)
        S1 = t2 / x * (1.0 + lam * t1)  # FKS functions, eq. (66)
        S2 = t1 / x * (1.0 - lam * t2)
        e = 2.0 * x - 1.0
        H = {"ordinary": (aB * (S1 * e + lam), aB * (S2 * e - lam)),  # eq. (81)
             "redistributed": (aB * S1 * e, aB * S2 * e)}             # eq. (82)
        S = {"ordinary": (S1 * (B + a * V) - aB * lam, S2 * (B + a * V) + aB * lam),
             "redistributed": (S1 * (B + a * V), S2 * (B + a * V))}
        return dict(x=x, dl=dl, pi=(pi1, pi2), e=e, H=H, S=S,
                    k=(a / t1 * pi1 ** 2, a / t2 * pi2 ** 2),  # K_i Pi_1(t_i) Pi_2(t_i)
                    res=(t1 > self.t0, t2 > self.t0))


# ---------------------------------------------------------------------------
# Quadrature on the triangle t1 + t2 < 1
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _gl(n):
    return np.polynomial.legendre.leggauss(n)


def _map(lo, hi, n):
    """Gauss-Legendre nodes on segments [lo, hi] (arrays); log map when lo > 0."""
    xg, wg = _gl(n)
    lo, hi = np.asarray(lo, float)[:, None], np.asarray(hi, float)[:, None]
    lin = lo <= 0.0
    llo, lhi = np.log(np.where(lin, 1.0, lo)), np.log(np.where(lin, 2.0, hi))
    s = 0.5 * (lhi - llo) * xg + 0.5 * (lhi + llo)
    tl, wl = np.exp(s), 0.5 * (lhi - llo) * wg * np.exp(s)
    tn, wn = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo), 0.5 * (hi - lo) * wg + 0 * xg
    # segments in [1/2, 1]: 1 - t = u_lo + (u_hi - u_lo) xi^4 resolves log(1 - t) endpoints
    rev = (lo >= 0.5) & (hi <= 1.0)
    ulo, uhi = 1.0 - hi, 1.0 - lo
    xi, wxi = 0.5 * xg + 0.5, 0.5 * wg
    tr = 1.0 - (ulo + (uhi - ulo) * xi ** 4)
    wr = (uhi - ulo) * 4 * xi ** 3 * wxi
    return np.where(lin, tn, np.where(rev, tr, tl)), np.where(lin, wn, np.where(rev, wr, wl))


def _quad_roots(A, B, C):
    """Real roots of A u^2 + B u + C (scalar coefficients)."""
    if abs(A) < 1e-300:
        return [] if B == 0 else [-C / B]
    disc = B * B - 4 * A * C
    if disc < 0:
        return []
    sq = math.sqrt(disc)
    q = -0.5 * (B + math.copysign(sq, B))
    out = [q / A]
    if q != 0:
        out.append(C / q)
    return out


def _sign_roots(t1, lam):
    """Zeros in t2 of the ordinary hard coefficients of both sectors at fixed t1."""
    r = _quad_roots(2 * (1 + lam * t1), (1 + lam * t1) * (2 * t1 - 1) + lam, lam * t1)
    r += _quad_roots(-2 * lam * t1, 2 * t1 - lam * t1 * (2 * t1 - 1) - lam,
                     t1 * (2 * t1 - 1) - lam * t1)
    return r


def _outer_extra(lam):
    """t1 values where the sign-change curves start, end or touch the boundary."""
    pts = [(1 + lam) / 2, (-(1 - lam) + math.sqrt((1 - lam) ** 2 + 4 * lam ** 2)) / (2 * lam)]
    discs = [lambda t: ((1 + lam * t) * (2 * t - 1) + lam) ** 2 - 8 * (1 + lam * t) * lam * t,
             lambda t: (2 * t - lam * t * (2 * t - 1) - lam) ** 2 + 8 * lam * t * (t * (2 * t - 1) - lam * t)]
    grid = np.linspace(1e-9, 1 - 1e-9, 4001)
    for f in discs:
        v = np.array([f(t) for t in grid])
        for j in np.nonzero(np.sign(v[1:]) != np.sign(v[:-1]))[0]:
            pts.append(brentq(f, grid[j], grid[j + 1], xtol=1e-15))
    return pts


def _segments(lo, hi, pts, rel=1e-12):
    b = sorted({p for p in pts if lo * (1 + rel) < p < hi * (1 - rel)} | {lo, hi})
    return list(zip(b[:-1], b[1:]))


def build_nodes(m, c=None, n=48):
    """Nodes (t1, t2, w) with sum w f ~ int dt1 dt2 f over the triangle.

    Breaks at t0, the measurement scales c and 1-c, x = 1/2 and the sign changes
    of the ordinary hard coefficients.  The corner [0, t0]^2 uses a Duffy map.
    """
    t0, lam = m.t0, m.lam
    kap = m.aB * lam / m.sigma_tot  # ordinary S_1 sign change: t2 (1 + lam t1) = kap x
    s_ray = lambda t1: kap * t1 / (1 + lam * t1 - kap)
    s_top = brentq(lambda t1: t1 + s_ray(t1) - 1.0, 1e-12, 1.0)
    cuts = [t0, 0.5] + ([] if c is None else [c, 1.0 - c])
    T1, T2, W = [], [], []
    xg, wg = _gl(n)
    # Region A: Duffy corner [0, t0]^2, both triangles.
    for wbreak, swap in (([], False), ([1.0 / lam - 1.0], True)):
        tt, wt = _map([0.0], [t0], n)
        for wlo, whi in _segments(0.0, 1.0, wbreak):
            ww, www = _map([wlo], [whi], n)
            ta, wa = tt.ravel()[:, None], wt.ravel()[:, None]
            tb, wb = ta * ww.ravel()[None, :], wa * www.ravel()[None, :] * ta
            (T2 if swap else T1).append(np.broadcast_to(ta, tb.shape).ravel())
            (T1 if swap else T2).append(tb.ravel())
            W.append(wb.ravel())
    # Regions B (t1 < t0, t2 > t0) and C (t1 > t0, all t2).
    outer = [(0.0, t0)] + _segments(t0, 1.0, cuts + _outer_extra(lam) + [s_top])
    seg_t1, seg_lo, seg_hi, seg_w = [], [], [], []
    for olo, ohi in outer:
        to, wo = _map([olo], [ohi], n)
        for t1, w1 in zip(to.ravel(), wo.ravel()):
            top = 1.0 - t1
            start = t0 if t1 < t0 else 0.0
            pts = cuts + [0.5 - t1, t1, s_ray(t1)] + _sign_roots(t1, lam)
            for lo, hi in _segments(start, top, pts) if start < top else []:
                seg_t1.append(t1); seg_lo.append(lo); seg_hi.append(hi); seg_w.append(w1)
    tu, wu = _map(seg_lo, seg_hi, n)
    T1.append(np.repeat(seg_t1, n)); T2.append(tu.ravel())
    W.append((np.asarray(seg_w)[:, None] * wu).ravel())
    return np.concatenate(T1), np.concatenate(T2), np.concatenate(W)


class AuxLaw:
    """Law of sigma(z') = sum_k S_k^(Delta)(z') under the unit-square measure dz'."""

    def __init__(self, m, n=48):
        t1, t2, w = build_nodes(m, None, n)
        K = m.kin(t1, t2)
        sig = m.sigma_tot + m.aB * K["e"] * (1.0 - K["dl"])  # eq. (86)
        self.wt = w / K["x"]
        self.sig = sig
        self.norm = self.wt.sum()
        self.mean = float(np.dot(self.wt, sig))
        self.abs_mean = float(np.dot(self.wt, np.abs(sig)))
        self.neg_mean = float(np.dot(self.wt, np.maximum(-sig, 0.0)))
        self._p = self._prep(np.maximum(sig, 0.0))
        self._m = self._prep(np.maximum(-sig, 0.0))
        self._s = self._prep(sig)

    def _prep(self, v):
        o = np.argsort(v)
        s, w = v[o], self.wt[o]
        return s, np.concatenate([[0.0], np.cumsum(w)]), np.concatenate([[0.0], np.cumsum(w * s)])

    @staticmethod
    def _ramp(prep, m):
        """E[(m - X)^+]."""
        s, cw, cws = prep
        i = np.searchsorted(s, m, side="right")
        return m * cw[i] - cws[i]

    def min_pos(self, q):
        """E[min(q, sigma^+)] for q >= 0."""
        return q * self._p[1][-1] - self._ramp(self._p, q)

    def min_neg(self, q):
        """E[min(q, sigma^-)] for q >= 0."""
        return q * self._m[1][-1] - self._ramp(self._m, q)

    def neg_part_shift(self, q):
        """E[(sigma + q)^-] = E[(-q - sigma)^+]."""
        return self._ramp(self._s, -q)


def transfer(m, aux, K, choice, mode):
    """z'-integrated signed transfer D_i(z) = int dz' d_i(z, z') per leg (resolved only)."""
    out = []
    for i in (0, 1):
        h, k, res = m_h(K, choice, i), K["k"][i], K["res"][i]
        if mode == "full":
            D = h
        else:
            kk = np.where(res, k, 1.0)
            q = np.abs(h) / kk
            D = np.where(h < 0, -kk * aux.min_pos(q), kk * aux.min_neg(q))
        out.append(np.where(res, D, 0.0))
    return out


def m_h(K, choice, i):
    return K["dl"] * K["H"][choice][i]


# ---------------------------------------------------------------------------
# Observables: sigma(Y < v) and sigma_incl(Z > v), eqs. (99)-(104)
# ---------------------------------------------------------------------------
def cumulants(m, aux, c, n=48, rs=R_VALUES):
    """All prescriptions at one cut v = 2c.  Returns {name: {"Y": .., "Z": ..}}."""
    t1, t2, w = build_nodes(m, c, n)
    K = m.kin(t1, t2)
    W = w / K["x"]
    n1, n2, nB = m.n(t1, c), m.n(t2, c), float(m.n(1.0, c))
    below = np.minimum(t1, t2) < c
    GH = {"Y": below * np.exp(-n1 - n2), "Z": (~below) + n1 + n2}
    GS = ({"Y": below * np.exp(-2 * n1), "Z": (~below) + 2 * n1},
          {"Y": below * np.exp(-2 * n2), "Z": (~below) + 2 * n2})
    GB, GE = {"Y": math.exp(-2 * nB), "Z": 2 * nB}, {"Y": 1.0, "Z": 0.0}
    hsum = m.aB * K["e"]
    I_S_mc = m.sigma_tot  # int dz (2x-1) = 0 exactly
    out, parts = {}, {}
    trans = {(ch, md): transfer(m, aux, K, ch, md) for ch in CHOICES for md in ("min", "full")}
    for o in ("Y", "Z"):
        hH = float(np.dot(W, hsum * GH[o]))
        hHd = float(np.dot(W, hsum * K["dl"] * GH[o]))
        born_first = sum(float(np.dot(W, K["res"][i] * K["k"][i] * GS[i][o])) for i in (0, 1))
        born_dec = m.p_empty * GE[o] + born_first
        parts.setdefault("mcatnlo", {})[o] = {"S": I_S_mc * GB[o], "H": hH}
        parts.setdefault("delta", {})[o] = {"S": aux.mean * GB[o], "H": hHd}
        parts.setdefault("born_shower", {})[o] = {"direct": GB[o], "decomposed": born_dec,
                                                  "empty": m.p_empty * GE[o], "first": born_first}
        out.setdefault("mcatnlo", {})[o] = I_S_mc * GB[o] + hH
        out.setdefault("delta", {})[o] = aux.mean * GB[o] + hHd
        for ch in CHOICES:
            base = aux.mean * born_dec + hHd  # sum_i h_i = hsum * Delta for both choices
            for md, tag in (("min", "deltar"), ("full", "sec8_full")):
                D = trans[(ch, md)]
                dlt = sum(float(np.dot(W, D[i] * (GS[i][o] - GH[o]))) for i in (0, 1))
                # explicit event bookkeeping: residual H on G_H, residual S on G_S
                for r in (rs if md == "min" else (1.0,)):
                    pred = (aux.mean * born_dec
                            + sum(float(np.dot(W, (m_h(K, ch, i) - r * D[i]) * GH[o]
                                               + r * D[i] * GS[i][o])) for i in (0, 1)))
                    name = f"{tag}_{ch}_r{r:g}" if md == "min" else f"{tag}_{ch}"
                    out.setdefault(name, {})[o] = pred
                    parts.setdefault(name, {})[o] = {"delta_formula": r * dlt,
                                                     "decomposed_minus_delta_r0": pred - base}
            out.setdefault(f"delta_decomposed_{ch}", {})[o] = base
    return out, parts


def limit_coeffs(m, c, n=48):
    """a -> 0 coefficients of delta/a^2 at v = 2c from expanded integrands.

    Returns Y>v and Z>v coefficients for full transfer, opposite-sign-only
    transfer (d = min(h, 0), valid because s/|h| -> 1/(t_i |p_i|) > 1), and
    eq. (107) for MC@NLO-Delta minus MC@NLO.
    """
    m1 = Model(1.0, m.B, m.V, m.lam, m.t0)
    t1, t2, w = build_nodes(m, c, n)
    x = t1 + t2
    W = w / x
    S1, S2 = t2 / x * (1 + m.lam * t1), t1 / x * (1 - m.lam * t2)
    e = 2 * x - 1
    p = {"ordinary": (S1 * e + m.lam, S2 * e - m.lam), "redistributed": (S1 * e, S2 * e)}
    nh1, nh2 = m1.n(t1, c), m1.n(t2, c)
    below = np.minimum(t1, t2) < c
    res = (t1 > m.t0, t2 > m.t0)
    dn = (nh1 - nh2, nh2 - nh1)
    out = {}
    for ch in CHOICES:
        for md in ("full", "min"):
            q = [p[ch][i] if md == "full" else np.minimum(p[ch][i], 0.0) for i in (0, 1)]
            Y = m.B * sum(float(np.dot(W, res[i] * q[i] * below * dn[i])) for i in (0, 1))
            Z = m.B * sum(float(np.dot(W, res[i] * q[i] * dn[i])) for i in (0, 1))
            out[f"sec8_full_{ch}" if md == "full" else f"deltar_{ch}_r1"] = {"Y>v": Y, "Z>v": Z}
    L1, L2 = m.L(t1), m.L(t2)
    eq107 = -0.5 * m.B * float(np.dot(W, (~below) * e * (L1 ** 2 + L2 ** 2)))
    out["delta_minus_mcatnlo"] = {"Y>v": eq107, "Z>v": eq107}
    return out


# ---------------------------------------------------------------------------
# Signed/absolute integrals and negative fractions, f = (1 - I/J)/2
# ---------------------------------------------------------------------------
def _cls(rows, presc, choice, r, cls, I, N, note=""):
    J = I + 2.0 * N
    rows.append(dict(prescription=presc, choice=choice, r=r, cls=cls, I=I, J=J,
                     J_minus_I=2.0 * N, f=(N / J if J else 0.0), note=note))


def _add_totals(rows, start, presc, choice, r, groups):
    sel = rows[start:]
    for name, members in groups.items():
        I = sum(x["I"] for x in sel if x["cls"] in members)
        N = sum(0.5 * x["J_minus_I"] for x in sel if x["cls"] in members)
        _cls(rows, presc, choice, r, name, I, N, "sum of classes: " + "+".join(members))


def negative_fractions(m, aux, n=48, rs=R_VALUES):
    t1, t2, w = build_nodes(m, None, n)
    K = m.kin(t1, t2)
    W = w / K["x"]
    integ = lambda f: float(np.dot(W, f))
    neg = lambda f: integ(np.maximum(-f, 0.0))
    rows = []
    b1, b2 = ~K["res"][0], ~K["res"][1]
    for presc, dl in (("mcatnlo", 1.0), ("delta", K["dl"])):
        for ch in CHOICES:
            H = [dl * K["H"][ch][i] for i in (0, 1)]
            S = [K["S"][ch][i] + (1.0 - dl) * K["H"][ch][i] for i in (0, 1)]
            for sect in ("summed", "separate"):
                for cls, F in (("H", H), ("S", S)):
                    if sect == "summed":
                        _cls(rows, presc + "_summed", ch, None, cls, integ(F[0] + F[1]), neg(F[0] + F[1]))
                    else:
                        _cls(rows, presc + "_separate", ch, None, cls,
                             integ(F[0]) + integ(F[1]), neg(F[0]) + neg(F[1]))
    empty_I, empty_N = m.p_empty * aux.mean, m.p_empty * aux.neg_mean
    for ch in CHOICES:
        h = [m_h(K, ch, i) for i in (0, 1)]
        # below-cutoff hard events: legs separate unless both scales <= t0 (eq. (95))
        both = b1 & b2
        bel_I = integ(np.where(b1 & ~b2, h[0], 0) + np.where(b2 & ~b1, h[1], 0) + np.where(both, h[0] + h[1], 0))
        bel_N = (neg(np.where(b1 & ~b2, h[0], 0)) + neg(np.where(b2 & ~b1, h[1], 0))
                 + neg(np.where(both, h[0] + h[1], 0)))
        # v009 sect. 8: one resolved weight w_i = h_i + s_i on G_S,i  (eq. (153))
        s0 = len(rows)
        rI = sum(integ(np.where(K["res"][i], h[i] + K["k"][i] * aux.mean, 0)) for i in (0, 1))
        rN = 0.0
        for i in (0, 1):
            kk = np.where(K["res"][i], K["k"][i], 1.0)
            rN += integ(np.where(K["res"][i], kk * aux.neg_part_shift(h[i] / kk), 0))
        _cls(rows, "sec8_full", ch, 1.0, "resolved_H+S1", rI, rN)
        _cls(rows, "sec8_full", ch, 1.0, "below_cutoff_H", bel_I, bel_N)
        _cls(rows, "sec8_full", ch, 1.0, "empty_S", empty_I, empty_N)
        _add_totals(rows, s0, "sec8_full", ch, 1.0,
                    {"nonempty": ["resolved_H+S1", "below_cutoff_H"],
                     "all": ["resolved_H+S1", "below_cutoff_H", "empty_S"]})
        # design Delta_r: residual H (G_H) and residual S1 (G_S,i) unweighted separately
        D = transfer(m, aux, K, ch, "min")
        for r in rs:
            s0 = len(rows)
            hI = sum(integ(np.where(K["res"][i], h[i] - r * D[i], 0)) for i in (0, 1))
            hN = sum(integ(np.where(K["res"][i] & (h[i] < 0), np.abs(h[i]) - r * np.abs(D[i]), 0)) for i in (0, 1))
            sI = sum(integ(np.where(K["res"][i], K["k"][i] * aux.mean + r * D[i], 0)) for i in (0, 1))
            sN = sum(integ(np.where(K["res"][i], K["k"][i] * aux.neg_mean - r * np.where(h[i] > 0, D[i], 0), 0))
                     for i in (0, 1))
            _cls(rows, "deltar", ch, r, "resolved_H", hI, hN)
            _cls(rows, "deltar", ch, r, "resolved_S1", sI, sN)
            _cls(rows, "deltar", ch, r, "below_cutoff_H", bel_I, bel_N)
            _cls(rows, "deltar", ch, r, "empty_S", empty_I, empty_N)
            _add_totals(rows, s0, "deltar", ch, r,
                        {"nonempty": ["resolved_H", "resolved_S1", "below_cutoff_H"],
                         "all": ["resolved_H", "resolved_S1", "below_cutoff_H", "empty_S"]})
        # v009 sect. 5 joint prescription, eqs. (95)-(97); resolved W >= 0 is the
        # analytic bound of sect. 6.2 (not re-sampled here)
        s0 = len(rows)
        Hl = np.where(b1, h[0], 0) + np.where(b2, h[1], 0)
        _cls(rows, "v009_sec5_joint", ch, None, "resolved_W",
             m.sigma_tot - empty_I - integ(Hl), 0.0, "negative part 0 by the bound of v009 sect. 6.2")
        _cls(rows, "v009_sec5_joint", ch, None, "below_cutoff_H", integ(Hl), neg(Hl),
             "H_<(z) summed over legs at each point, eq. (92)")
        _cls(rows, "v009_sec5_joint", ch, None, "empty_S", empty_I, empty_N)
        _add_totals(rows, s0, "v009_sec5_joint", ch, None,
                    {"nonempty": ["resolved_W", "below_cutoff_H"],
                     "all": ["resolved_W", "below_cutoff_H", "empty_S"]})
    for x in rows:
        x["a"] = m.a
    return rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
PAPER = {  # values quoted in v009 and dev/notes/amcatnlo_deltar
    "table_8_3": {"Y>0.5": {0.3: -0.03146, 0.1: -0.05462, 0.03: -0.06908, 0.01: -0.07444,
                            0.001: -0.07710, 0.0: -0.07741},
                  "Z>0.5": {0.3: -0.03940, 0.1: -0.06370, 0.03: -0.07839, 0.01: -0.08377,
                            0.001: -0.08643, 0.0: -0.08673}},
    "table_6_6": {"Y>0.5": {0.3: -0.36924, 0.1: -0.34867, 0.03: -0.25916, 0.01: -0.20308,
                            0.001: -0.16867, 0.0: -0.16438},
                  "Z>0.5": {0.3: -0.41541, 0.1: -0.36367, 0.03: -0.26265, 0.01: -0.20403,
                            0.001: -0.16876, 0.0: -0.16438}},
    "design_a0.1": {"sec8_full": (-0.054616, -0.063703), "deltar_r1_ordinary": (-0.024316, -0.031695),
                    "deltar_r1_redistributed": (0.002523, 0.002537)},
}


def spectra_rows(m, aux, n, edges, low_edges):
    rows, cum_rows, closure = [], [], {}
    allv = sorted({round(float(v), 12) for v in np.concatenate([edges, low_edges])})
    cache = {}
    for v in allv:
        cache[v] = cumulants(m, aux, v / 2.0, n)
    names = list(cache[allv[0]][0])
    for v in allv:
        for nm in names:
            cum_rows.append(dict(a=m.a, v=float(v), prescription=nm, sigma_Y_lt_v=cache[v][0][nm]["Y"],
                                 sigma_Z_gt_v=cache[v][0][nm]["Z"]))
    nlo = lambda v: m.B * (2 * float(m.n(1.0, v / 2)) + m.a * (v * v - v - v * math.log(v)))  # eq. (105)
    E = [round(float(e), 12) for e in edges]
    for nm in names:
        rows.append(dict(a=m.a, observable="Y", prescription=nm, lo=0.0, hi=E[0],
                         integral=cache[E[0]][0][nm]["Y"], density=cache[E[0]][0][nm]["Y"] / E[0],
                         kind="underflow_including_empty"))
        for lo, hi in zip(E[:-1], E[1:]):
            yi = cache[hi][0][nm]["Y"] - cache[lo][0][nm]["Y"]
            zi = cache[lo][0][nm]["Z"] - cache[hi][0][nm]["Z"]
            rows.append(dict(a=m.a, observable="Y", prescription=nm, lo=lo, hi=hi, integral=yi,
                             density=yi / (hi - lo), kind="bin"))
            rows.append(dict(a=m.a, observable="Z", prescription=nm, lo=lo, hi=hi, integral=zi,
                             density=zi / (hi - lo), kind="bin"))
    for lo, hi in zip(E[:-1], E[1:]):
        val = nlo(lo) - nlo(hi)
        for obs in ("Y", "Z"):
            rows.append(dict(a=m.a, observable=obs, prescription="nlo_fixed_order", lo=lo, hi=hi,
                             integral=val, density=val / (hi - lo), kind="bin"))
    # closure: decomposed r=0 path vs direct Delta, and delta formula vs explicit events
    dmax = {"r0_vs_delta_abs": 0.0, "formula_vs_events_abs": 0.0, "born_decomposition_abs": 0.0}
    for v in allv:
        out, parts = cache[v]
        for o in ("Y", "Z"):
            for ch in CHOICES:
                dmax["r0_vs_delta_abs"] = max(dmax["r0_vs_delta_abs"],
                                              abs(out[f"deltar_{ch}_r0"][o] - out["delta"][o]),
                                              abs(out[f"delta_decomposed_{ch}"][o] - out["delta"][o]))
                for nm in parts:
                    if nm.startswith(("deltar_", "sec8_")):
                        p = parts[nm][o]
                        dmax["formula_vs_events_abs"] = max(dmax["formula_vs_events_abs"],
                                                            abs(p["delta_formula"] - p["decomposed_minus_delta_r0"]))
            b = parts["born_shower"][o]
            dmax["born_decomposition_abs"] = max(dmax["born_decomposition_abs"], abs(b["direct"] - b["decomposed"]))
    closure.update(dmax)
    closure["total_rate_Y_lt_1"] = {nm: cache[E[-1]][0][nm]["Y"] for nm in names}
    lin = 0.0
    for v in allv:
        for o in ("Y", "Z"):
            for ch in CHOICES:
                o0, o5, o1 = (cache[v][0][f"deltar_{ch}_r{r:g}"][o] for r in R_VALUES)
                lin = max(lin, abs(o5 - 0.5 * (o0 + o1)))
    closure["r_half_interpolation_abs"] = lin
    tab65 = {}
    for nm in ("mcatnlo", "delta"):
        p = cache[0.02][1][nm]["Y"]
        tab65[nm] = {"S": p["S"], "H": p["H"], "sigma_Y_lt_0.02": p["S"] + p["H"]}
    extra = {"table_6_5_Y_lt_0.02": tab65,
             "table_6_4": {nm: {"Y<0.02": cache[0.02][0][nm]["Y"], "Y<0.10": cache[0.1][0][nm]["Y"],
                                "Z>0.10": cache[0.1][0][nm]["Z"], "total": cache[1.0][0][nm]["Y"]}
                           for nm in names}}
    return rows, cum_rows, closure, extra


def shifts_at(m, aux, v, n):
    """delta(Y>v), delta(Z>v) relative to MC@NLO-Delta, for the transfer prescriptions.

    Uses the transfer formula r int d (G_S - G_H) (identical in exact arithmetic to the
    explicit-event difference, see closure); delta(Y>v) = -delta(Y<v) since G[1] = 1.
    """
    out, parts = cumulants(m, aux, v / 2, n)
    d = {}
    for nm in parts:
        if nm.startswith(("deltar_", "sec8_")):
            d[nm] = {"Y>v": -parts[nm]["Y"]["delta_formula"], "Z>v": parts[nm]["Z"]["delta_formula"]}
    d["delta_minus_mcatnlo"] = {"Y>v": out["delta"]["Y"] - out["mcatnlo"]["Y"],
                                "Z>v": out["delta"]["Z"] - out["mcatnlo"]["Z"]}
    d["delta_minus_mcatnlo"]["Y>v"] *= -1.0
    return d


def run(outdir, n=48, quick=False):
    t_start = time.time()
    os.makedirs(outdir, exist_ok=True)
    meta = dict(B=2.0, V=1.0, lam=0.8, t0=1e-6, quadrature_order=n,
                references=["MCatNLO_Delta_toy_model_v009.pdf", "dev/notes/amcatnlo_deltar"])
    summary = {"parameters": meta}
    edges = np.round(np.arange(0.02, 1.0 + 1e-9, 0.02), 12)
    low = np.round(np.arange(0.002, 0.05 + 1e-9, 0.002), 12)
    if quick:
        edges = np.array([0.02, 0.1, 0.5, 1.0]); low = np.array([0.01, 0.02])
    spec, cum, neg = [], [], []
    summary["spectra"] = {}
    for a in (0.1, 0.3):
        m = Model(a)
        aux = AuxLaw(m, n)
        r_, c_, cl, ex = spectra_rows(m, aux, n, edges, low)
        spec += r_; cum += c_
        summary["spectra"][str(a)] = {"closure": cl, **ex,
                                      "normalisation": {"P_empty": m.p_empty, "aux_norm_minus_1": aux.norm - 1,
                                                        "I_S_delta": aux.mean}}
    # Higher-order scaling at v = 0.5 (Table 8.3, design table, Table 6.6)
    scal = []
    couplings = (0.3, 0.1, 0.03, 0.01, 0.001)
    for a in couplings:
        m = Model(a)
        aux = AuxLaw(m, n)
        for nm, val in shifts_at(m, aux, 0.5, n).items():
            for obs in ("Y>v", "Z>v"):
                scal.append(dict(a=a, v=0.5, prescription=nm, observable=obs.replace("v", "0.5"),
                                 delta=val[obs], delta_over_a2=val[obs] / a ** 2))
        if a in (0.3, 0.1) or not quick:
            neg += negative_fractions(m, aux, n)
    lim = limit_coeffs(Model(0.1), 0.25, n)
    for nm, val in lim.items():
        for obs in ("Y>v", "Z>v"):
            scal.append(dict(a=0.0, v=0.5, prescription=nm, observable=obs.replace("v", "0.5"),
                             delta=0.0, delta_over_a2=val[obs]))
    for row in scal:  # local exponent from the previous coupling
        prev = [s for s in scal if s["prescription"] == row["prescription"] and s["observable"] == row["observable"]
                and s["a"] > row["a"] > 0]
        if prev:
            p = min(prev, key=lambda s: s["a"])
            row["local_power"] = (math.log(abs(row["delta"] / p["delta"])) / math.log(row["a"] / p["a"])
                                  if row["delta"] * p["delta"] > 0 else None)
    summary["scaling_v0.5"] = {}
    for row in scal:
        summary["scaling_v0.5"].setdefault(row["prescription"], {}).setdefault(row["observable"], {})[
            str(row["a"])] = row["delta_over_a2"]
    summary["paper_reference"] = {"table_8_3": PAPER["table_8_3"], "table_6_6": PAPER["table_6_6"],
                                  "design_a0.1": PAPER["design_a0.1"]}
    # Convergence of the v = 0.5 shifts at a = 0.1 and a = 0.3
    conv = {}
    for a in (0.1, 0.3):
        m = Model(a)
        conv[str(a)] = {}
        for nn in sorted({max(8, n // 3), max(8, 2 * n // 3), n}):
            aux = AuxLaw(m, nn)
            s = shifts_at(m, aux, 0.5, nn)
            conv[str(a)][str(nn)] = {k: s[k] for k in ("sec8_full_ordinary", "deltar_ordinary_r1",
                                                         "deltar_redistributed_r1", "delta_minus_mcatnlo")}
    summary["convergence_v0.5"] = conv
    # Convergence of the tiny resolved negative integrals at a = 0.3 (min() kink not split)
    m = Model(0.3)
    nc = {}
    for nn in (n, 2 * n):
        rows = negative_fractions(m, AuxLaw(m, nn), nn, rs=(1.0,))
        nc[str(nn)] = {f"{x['prescription']}_{x['choice']}_{x['cls']}": x["J_minus_I"] for x in rows
                       if x["prescription"] in ("sec8_full", "deltar") and x["cls"] == "nonempty"}
    summary["convergence_negative_a0.3"] = nc
    summary["runtime_s"] = time.time() - t_start

    def wcsv(name, rows):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(outdir, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})

    wcsv("spectra.csv", spec)
    wcsv("cumulative.csv", cum)
    wcsv("negative_fractions.csv", neg)
    wcsv("scaling.csv", scal)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="toy_validation")
    ap.add_argument("--order", type=int, default=48, help="Gauss-Legendre order per segment")
    ap.add_argument("--quick", action="store_true", help="few bins; for smoke tests")
    args = ap.parse_args()
    s = run(args.out, args.order, args.quick)
    print(json.dumps({"runtime_s": s["runtime_s"],
                      "closure_a0.1": s["spectra"]["0.1"]["closure"]["r0_vs_delta_abs"],
                      "scaling_v0.5": s["scaling_v0.5"]}, indent=1))


if __name__ == "__main__":
    main()
