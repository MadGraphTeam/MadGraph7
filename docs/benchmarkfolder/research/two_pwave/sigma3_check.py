#!/usr/bin/env python3
"""Check of the dipole-dipole soft kernel against He, Kniehl, Wang,
arXiv:1809.07993 eq. (5): the IR-singular real-emission cross sections of

    e+ e- -> cc~(3P_J1[8]) + cc~(3P_J2[1]) + g        (J1 summed, spin symmetry)

  sigma_1:  gluon from the 3P_J2[1] pair (x SDC of 3P_J1[8] + 3S1[8]),
  sigma_2:  gluon from the 3P_J1[8] pair (x SDC of 3S1[1] + 3P_J2[1]),
  sigma_3:  their interference, the dipole-dipole term.

The tree amplitudes e+e- -> gamma* -> c c~ c c~ (one gluon, 8 diagrams) are
computed here from scratch: Dirac traces with the spin projectors of
arXiv:2402.19221 sect. 2, normalised colour projectors, and the relative
momenta q1, q2 of the pairs carried by first-order Leibniz dual numbers
(components 1, d1, d2, d1 d2), the scheme of MadLoop's P-wave code.

Checks, in order:
- the SDCs of 3P_J1[8] + 3S1[8] and 3S1[1] + 3P_J2[1] (HKW's sigma_1, sigma_2
  factors), which test the amplitudes and the normalisation (BBL:
  1/(N_C (2J+1)) (m_Q+m_Qb)/(2 m_Q m_Qb) per state, N_1 = 2 N_c,
  N_8 = N_c^2-1);
- the self terms sigma_1, 9 sigma_2 with the w = 1 kernel (self_terms);
- sigma_3 with the dipole-dipole kernel of README.md (sigma3: coefficient of
  1/eps = -(alpha_s/pi)(8 F^2/(M1 M2)) 2 Re sum H_a.H_b^* [f1 eps1.eps2^* +
  f2 (v2.eps1)(v1.eps2^*)] x flux, phase space, normalisation), against HKW's
  closed forms in S = sqrt(1-4r^2), T = artanh(S), r = 2 m_c/sqrt(s);
- the whole soft real emission <|J_a + J_b|^2> by brute-force angular
  integration (brute_force_total) = sigma_1 + 9 sigma_2 + sigma_3;
- the dipole-dipole pole of the virtual of e+e- -> chic0(1|3P01) hc(1|1P11)
  (README sect. 6.1), PDD/Born at fixed points, from the README formula
  (chic0_hc_reference, with Im Z) and straight from the CDT operator on the
  constituent colours (virtual_direct_chic0_hc).

HKW's printed sigma_2(J2=1), sigma_3(J2=1) and the overall factor of sigma_3
differ from this script in the ways README sect. 8 lists; the checks test
those relations exactly.

Run: python3 sigma3_check.py   (exit code 0 if the checks pass)
"""

import math
import sys

import numpy as np
from sympy.physics.quantum.cg import CG
from sympy import S as Sym

from kernel_check import kernel_f1, kernel_f2

NC = 3
CF = (NC * NC - 1) / (2 * NC)
ETA = np.diag([1.0, -1.0, -1.0, -1.0])

# --------------------------------------------------------------------------
# Dirac algebra (Dirac representation)
# --------------------------------------------------------------------------
_s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
      np.array([[1, 0], [0, -1]], complex)]
_z = np.zeros((2, 2), complex)
_i = np.eye(2, dtype=complex)
GAM = [np.block([[_i, _z], [_z, -_i]])] + [np.block([[_z, si], [-si, _z]]) for si in _s]
G5 = 1j * GAM[0] @ GAM[1] @ GAM[2] @ GAM[3]
ONE = np.eye(4, dtype=complex)


class Dual:
    """first-order dual in two directions: c[0] + c[1] d1 + c[2] d2 + c[3] d1 d2"""

    def __init__(self, c):
        self.c = np.asarray(c, dtype=complex)

    @staticmethod
    def const(x):
        x = np.asarray(x, dtype=complex)
        c = np.zeros((4,) + x.shape, complex)
        c[0] = x
        return Dual(c)

    def _bil(self, o, op):
        a = self.c
        b = o.c if isinstance(o, Dual) else Dual.const(o).c
        return Dual(np.stack([op(a[0], b[0]),
                              op(a[0], b[1]) + op(a[1], b[0]),
                              op(a[0], b[2]) + op(a[2], b[0]),
                              op(a[0], b[3]) + op(a[1], b[2]) + op(a[2], b[1])
                              + op(a[3], b[0])]))

    def __add__(self, o):
        return Dual(self.c + (o.c if isinstance(o, Dual) else Dual.const(o).c))

    __radd__ = __add__

    def __sub__(self, o):
        return Dual(self.c - (o.c if isinstance(o, Dual) else Dual.const(o).c))

    def __neg__(self):
        return Dual(-self.c)

    def __mul__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.c * o)
        return self._bil(o, lambda x, y: x * y)

    __rmul__ = __mul__

    def __matmul__(self, o):
        return self._bil(o, lambda x, y: x @ y)

    def __rmatmul__(self, o):
        return Dual.const(o)._bil(self, lambda x, y: x @ y)

    def inv(self):
        a = self.c
        return Dual(np.stack([1 / a[0], -a[1] / a[0]**2, -a[2] / a[0]**2,
                              -a[3] / a[0]**2 + 2 * a[1] * a[2] / a[0]**3]))

    def tr(self):
        return Dual(np.trace(self.c, axis1=-2, axis2=-1))


def slash(p):
    """p: Dual 4-vector (upper index) -> Dual 4x4 matrix gamma^mu p_mu"""
    c = np.zeros((4, 4, 4), complex)
    for mu in range(4):
        c += ETA[mu, mu] * p.c[:, mu, None, None] * GAM[mu][None]
    return Dual(c)


def mdot(p, q):
    return p._bil(q, lambda x, y: x[0] * y[0] - x[1] * y[1] - x[2] * y[2] - x[3] * y[3])


def chain(*ms):
    out = ms[0] if isinstance(ms[0], Dual) else Dual.const(ms[0])
    for m in ms[1:]:
        out = out @ m
    return out


def prop(p, m):
    """(p-slash + m)/(p^2 - m^2)"""
    return (slash(p) + m * ONE) * (mdot(p, p) - m * m).inv()


# --------------------------------------------------------------------------
# kinematics and polarisations
# --------------------------------------------------------------------------

def pol_vectors(k, mass):
    """spherical polarisation vectors eps(m), m = -1, 0, 1, of a massive vector
    of momentum k along +z or -z (helicity frame, Condon-Shortley phases)"""
    e, pz = k[0], k[3]
    sgn = 1.0 if pz >= 0 else -1.0
    p = abs(pz)
    # along +z: eps(+-1) = -+(x + i y)/sqrt2 conventions: eps(+1) = -(x+iy)/sqrt2,
    # eps(-1) = (x-iy)/sqrt2, eps(0) = (p, 0, 0, E)/M; rotated by pi about y for -z
    ep = np.array([0, -1, -1j, 0], complex) / math.sqrt(2)
    em = np.array([0, 1, -1j, 0], complex) / math.sqrt(2)
    e0 = np.array([p, 0, 0, e], complex) / mass
    if sgn < 0:
        rot = np.diag([1.0, -1.0, 1.0, -1.0])
        ep, em, e0 = rot @ ep, rot @ em, rot @ e0
    return {-1: em, 0: e0, 1: ep}


def cg(j1, m1, j2, m2, j, m):
    if abs(m1) > j1 or abs(m2) > j2 or abs(m) > j or m1 + m2 != m:
        return 0.0
    return float(CG(Sym(j1), Sym(m1), Sym(j2), Sym(m2), Sym(j), Sym(m)).doit())


class Point:
    def __init__(self, sqrts, mc, beam_theta=None):
        self.s = sqrts**2
        self.m = mc
        self.M = 2 * mc
        e = sqrts / 2
        p = math.sqrt(e * e - self.M**2)
        self.p = p
        self.P1 = np.array([e, 0, 0, p])
        self.P2 = np.array([e, 0, 0, -p])
        # outgoing states: eps^* of the spherical vectors
        self.eps1 = {k: np.conj(v) for k, v in pol_vectors(self.P1, self.M).items()}
        self.eps2 = {k: np.conj(v) for k, v in pol_vectors(self.P2, self.M).items()}
        self.v1 = self.P1 / self.M
        self.v2 = self.P2 / self.M
        self.w = (e * e + p * p) / self.M**2
        if beam_theta is not None:
            ct, st = math.cos(beam_theta), math.sin(beam_theta)
            pm = np.array([e, e * st, 0, e * ct])
            pp = np.array([e, -e * st, 0, -e * ct])
            self.lepton = 4 * (np.outer(pm, pp) + np.outer(pp, pm)
                               - ETA * (pm @ ETA @ pp))     # upper indices
        else:
            self.lepton = None


# --------------------------------------------------------------------------
# the hadronic current e+e- -> gamma*(mu) -> c(p1) c~(p2) [pair 1] c(p3) c~(p4) [pair 2]
# --------------------------------------------------------------------------

def projector(kind, pol, m):
    """spin projector Pi (with 1/(2 sqrt(2 m m))): kind 1 (triplet, eps-slash of
    the outgoing pol), 0 (singlet, gamma5)"""
    if kind == 0:
        return G5 / (2 * math.sqrt(2) * m)
    sl = sum(ETA[mu, mu] * pol[mu] * GAM[mu] for mu in range(4))
    return sl / (2 * math.sqrt(2) * m)


def currents(pt, dir1, dir2, pi1, pi2):
    """Dual hadronic currents H^mu (upper index) of the direct and crossed
    colour structures, for relative momenta along dir1, dir2 (Dual components
    d1, d2), spin projectors pi1, pi2. Couplings and colour factors stripped;
    the crossed one includes the Fermi sign -1."""
    m = pt.m

    def vec(base, d1=None, d2=None, sgn=1.0):
        c = np.zeros((4, 4), complex)
        c[0] = base
        if d1 is not None:
            c[1] = sgn * d1
        if d2 is not None:
            c[2] = sgn * d2
        return Dual(c)

    p1 = vec(pt.P1 / 2, d1=dir1, sgn=+1)
    p2 = vec(pt.P1 / 2, d1=dir1, sgn=-1)
    p3 = vec(pt.P2 / 2, d2=dir2, sgn=+1)
    p4 = vec(pt.P2 / 2, d2=dir2, sgn=-1)
    P1 = p1 + p2
    P2 = p3 + p4
    sp1, sp2, sp3, sp4 = slash(p1), slash(p2), slash(p3), slash(p4)
    A1 = Dual.const(pi1) @ (sp1 + m * ONE)       # Pi1 (p1+m)
    B2 = sp2 - m * ONE                           # (p2-m)
    A2 = Dual.const(pi2) @ (sp3 + m * ONE)       # Pi2 (p3+m)
    B4 = sp4 - m * ONE
    S_1P2 = prop(p1 + P2, m)
    S_2P2 = prop(-(p2 + P2), m)
    S_3P1 = prop(p3 + P1, m)
    S_4P1 = prop(-(p4 + P1), m)
    kx = p3 + p2           # gluon of the crossed diagrams, photon on line (1,4)
    ky = p1 + p4           # photon on line (3,2)
    S_1kx = prop(p1 + kx, m)
    S_4kx = prop(-(p4 + kx), m)
    S_3ky = prop(p3 + ky, m)
    S_2ky = prop(-(p2 + ky), m)
    iP1 = mdot(P1, P1).inv()
    iP2 = mdot(P2, P2).inv()
    ikx = mdot(kx, kx).inv()
    iky = mdot(ky, ky).inv()
    hd = []
    hx = []
    for mu in range(4):
        gmu = GAM[mu]
        d = Dual.const(np.zeros(()))
        x = Dual.const(np.zeros(()))
        for al in range(4):
            ga = GAM[al]
            eta = ETA[al, al]
            # direct, photon on line (1,2), gluon P2 -> pair 2
            t12 = chain(A1, ga, S_1P2, gmu, B2) + chain(A1, gmu, S_2P2, ga, B2)
            t34 = chain(A2, ga, B4)
            d = d + eta * t12.tr() * t34.tr() * iP2
            # direct, photon on line (3,4), gluon P1 -> pair 1
            t12 = chain(A1, ga, B2)
            t34 = chain(A2, ga, S_3P1, gmu, B4) + chain(A2, gmu, S_4P1, ga, B4)
            d = d + eta * t12.tr() * t34.tr() * iP1
            # crossed, photon on line (1,4): Tr[Pi1(p1+m) X (p4-m) Pi2 (p3+m) ga (p2-m)]
            xx = chain(A1, ga, S_1kx, gmu, B4) + chain(A1, gmu, S_4kx, ga, B4)
            x = x - eta * chain(xx, A2, ga, B2).tr() * ikx
            # crossed, photon on line (3,2): Tr[Pi1(p1+m) ga (p4-m) Pi2 (p3+m) Y (p2-m)]
            yy = chain(A2, ga, S_3ky, gmu, B2) + chain(A2, gmu, S_2ky, ga, B2)
            x = x - eta * chain(A1, ga, B4, yy).tr() * iky
        hd.append(d.c)
        hx.append(x.c)
    # arrays (component, mu)
    return np.array(hd).T, np.array(hx).T


# colour factors between normalised colour states (sect. 2 of README)
COL_11_X = CF                 # singlet x singlet, crossed (direct: 0)
COL_88_D = 0.5                # octet x octet, coefficient of delta_{c1 c2}: direct
COL_88_X = -1.0 / (2 * NC)    #                                           crossed


def all_currents(pt, kind1, kind2):
    """H[(L1, S1, L2, S2)] = (direct, crossed) Dual currents, for the spin
    projectors kind1, kind2 (1 triplet, 0 singlet). S = None for a singlet."""
    out = {}
    s1s = [-1, 0, 1] if kind1 == 1 else [None]
    s2s = [-1, 0, 1] if kind2 == 1 else [None]
    for l1 in (-1, 0, 1):
        for l2 in (-1, 0, 1):
            for s1 in s1s:
                for s2 in s2s:
                    pi1 = projector(kind1, pt.eps1[s1] if s1 is not None else None, pt.m)
                    pi2 = projector(kind2, pt.eps2[s2] if s2 is not None else None, pt.m)
                    out[(l1, s1, l2, s2)] = currents(pt, pt.eps1[l1], pt.eps2[l2], pi1, pi2)
    return out


def lorentz(a, b):
    """a.b^* contraction of two currents (upper indices)"""
    return np.sum(ETA.diagonal() * a * np.conj(b))


# --------------------------------------------------------------------------
# cross sections (sigma-hat: per LDME product)
# --------------------------------------------------------------------------

def flux_ps_lepton(pt, alpha, alphas, hh):
    """sigma for a summed contraction hh = sum H_a . H_b^* (beam-averaged lepton
    tensor: -4 e^2/(3 s) H.H^*), flux 1/(2s), spin average 1/4, 2-body phase
    space |p|/(4 pi sqrt s)"""
    e2 = 4 * math.pi * alpha
    gs2 = 4 * math.pi * alphas
    coup = e2 * (2.0 / 3.0)**2 * gs2**2          # (e e_c g_s^2)^2
    return (1 / (2 * pt.s)) * 0.25 * (-4 * e2 / (3 * pt.s)) * coup * hh \
        * pt.p / (4 * math.pi * math.sqrt(pt.s))


def norm_state(pt, colour, j, spin_sym=False):
    n_c = 2 * NC if colour == 1 else NC * NC - 1
    f = (pt.M / (2 * pt.m * pt.m)) / n_c
    return f if spin_sym else f / (2 * j + 1)


def sdc_s1_pj(pt, h, j2, alpha=1.0, alphas=1.0):
    """SDC of e+e- -> 3S1[1] + 3P_J2[1] (HKW's sigma_2 factor)"""
    tot = 0.0
    for jz in range(-j2, j2 + 1):
        for s1 in (-1, 0, 1):
            amp = 0.0
            for l2 in (-1, 0, 1):
                for s2 in (-1, 0, 1):
                    c = cg(1, l2, 1, s2, j2, jz)
                    if c == 0.0:
                        continue
                    hd, hx = h[(0, s1, l2, s2)]
                    amp = amp + c * COL_11_X * hx[2]       # d2 component
            tot += lorentz(amp, amp).real
    return flux_ps_lepton(pt, alpha, alphas, tot) * norm_state(pt, 1, 1) \
        * norm_state(pt, 1, j2)


def sdc_p8_s8(pt, h, alpha=1.0, alphas=1.0):
    """SDC of e+e- -> 3P_J1[8] (summed over J1 by spin symmetry, per
    <O(3P0[8])>) + 3S1[8] (HKW's sigma_1 factor)"""
    tot = 0.0
    for l1 in (-1, 0, 1):
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                hd, hx = h[(l1, s1, 0, s2)]
                amp = COL_88_D * hd[1] + COL_88_X * hx[1]          # d1 component
                tot += 8 * lorentz(amp, amp).real                   # sum over delta_cc'
    return flux_ps_lepton(pt, alpha, alphas, tot) * norm_state(pt, 8, 0, spin_sym=True) \
        * norm_state(pt, 8, 1)


def sigma3(pt, h, j2, alpha=1.0, alphas=1.0):
    """coefficient of 1/eps of HKW's sigma_3(J2), from the soft kernel.

    Real amplitude, final state (P1: L1, S1 uncoupled; P2: J2, Jz2), colours
    (pair 1 octet b, gluon a):
      M_R = g [ (F/M1) delta_ab j1(eps1(L1)) H_a(S1; Jz2)
              + (F/M2) delta_ab sum_L2 CG2 j2(eps2(L2)) H_b(L1, S1; S2) ] . eps_g^*
    H_a: pair 1 3S1[1] (S1) at q1 = 0, pair 2 3P_J2[1] (d2);
    H_b: pair 1 3P[8] (d1 along eps1(L1), spin S1), pair 2 3S1[8] (S2 = Jz2-L2)
         at q2 = 0, coefficient of delta_{c1 c2}.
    The cross term of |M_R|^2, summed over colours (8 delta_ab delta_ab) and
    the soft gluon (polarisation sum -g, phase space; the pole is
    (alpha_s/pi)(-1/(2 eps)) < -j1.j2^* >), with
    < j1.j2^* > = -2 [f1 eps1.eps2^* + f2 (v2.eps1)(v1.eps2^*)], gives
    coefficient of 1/eps:
      -(alpha_s/pi) (8 F^2/(M1 M2)) 2 Re sum H_a.H_b^* [f1 eps1.eps2^* + f2 ...]
    """
    F = 4 / math.sqrt(2 * NC)
    f1, f2 = kernel_f1(pt.w), kernel_f2(pt.w)
    tot = 0.0 + 0.0j
    for jz in range(-j2, j2 + 1):
        for l1 in (-1, 0, 1):
            e1 = pt.eps1[l1]
            for s1 in (-1, 0, 1):
                # H_a(S1; Jz2): pair 2 P wave
                ha = 0.0
                for l2 in (-1, 0, 1):
                    for s2 in (-1, 0, 1):
                        c = cg(1, l2, 1, s2, j2, jz)
                        if c:
                            ha = ha + c * COL_11_X * h[(0, s1, l2, s2)][1][2]
                for l2 in (-1, 0, 1):
                    s2 = jz - l2
                    c = cg(1, l2, 1, s2, j2, jz)
                    if not c:
                        continue
                    hd, hx = h[(l1, s1, 0, s2)]
                    hb = COL_88_D * hd[1] + COL_88_X * hx[1]
                    e2c = np.conj(pt.eps2[l2])
                    kern = f1 * (e1 @ ETA @ e2c) + f2 * (pt.v2 @ ETA @ e1) * (pt.v1 @ ETA @ e2c)
                    tot += c * kern * lorentz(ha, hb)
    # cross term 2 Re[-J1.J2^*] Ha Hb^*, soft integral (alpha_s/pi)(-1/(2 eps)) < >,
    # < -j1.j2^* > = 2 [f1 eps1.eps2^* + f2 (v2.eps1)(v1.eps2^*)]:
    # coefficient of 1/eps = -(alpha_s/pi) (8 F^2/(M1 M2)) 2 Re sum [kern Ha.Hb^*]
    val = (alphas / math.pi) * (8 * F * F / (pt.M * pt.M)) * (-2.0) * tot.real
    return flux_ps_lepton(pt, alpha, alphas, val) * norm_state(pt, 8, 0, spin_sym=True) \
        * norm_state(pt, 1, j2)


# --------------------------------------------------------------------------
# HKW closed forms (eq. (5)), coefficients of 1/eps_IR
# --------------------------------------------------------------------------

def hkw(pt, alpha=1.0, alphas=1.0):
    s = pt.s
    r = 2 * pt.m / math.sqrt(s)
    S = math.sqrt(1 - 4 * r * r)
    T = math.atanh(S)
    pi = math.pi
    out = {}
    out['sdc1'] = 2**10 * pi**3 * alpha**2 * alphas**2 * S / (3**6 * s**5 * r**6) \
        * (864 * r**10 - 144 * r**8 - 1568 * r**6 + 1224 * r**4 - 130 * r**2 + 27)
    pre2 = 2**18 * pi**3 * alpha**2 * alphas**2 * S / (3**9 * s**5 * r**4)
    out['sdc2'] = {0: pre2 * (144 * r**8 + 152 * r**6 - 428 * r**4 + 182 * r**2 + 1),
                   1: pre2 * 8 * (18 * r**6 + 13 * r**4 - 12 * r**2 + 2),
                   2: pre2 * 0.4 * (360 * r**8 + 308 * r**6 - 188 * r**4 + 20 * r**2 + 1)}
    pre3 = 2**18 * pi**2 * alpha**2 * alphas**3 / (3**8 * s**6)
    out['sigma3'] = {
        0: pre3 / r**4 * ((144 * r**8 + 184 * r**6 - 504 * r**4 + 170 * r**2 + 33) * S
                          + 8 * (72 * r**10 + 56 * r**8 - 284 * r**6 + 149 * r**4 + r**2) * T),
        1: pre3 / r**2 * ((144 * r**6 + 28 * r**4 - 176 * r**2 + 43) * S
                          + (576 * r**10 - 176 * r**8 - 792 * r**6 + 424 * r**4 - 48 * r**2) * T),
        2: pre3 / (5 * r**4) * ((720 * r**8 + 452 * r**6 - 696 * r**4 + 7 * r**2 - 15) * S
                                + (2880 * r**10 + 368 * r**8 - 3560 * r**6 + 1856 * r**4
                                   - 56 * r**2) * T)}
    # J2 = 1 with the T polynomial divided by r^2 (README sect. 8)
    out['sigma3_j1_corr'] = pre3 / r**2 * (
        (144 * r**6 + 28 * r**4 - 176 * r**2 + 43) * S
        + (576 * r**8 - 176 * r**6 - 792 * r**4 + 424 * r**2 - 48) * T)
    return out


def self_terms(pt, h, j2, alpha=1.0, alphas=1.0):
    """coefficients of 1/eps of the squares of the two dipole terms of the real
    amplitude (HKW's sigma_1 and 9 sigma_2), with the w = 1 kernel
    < -j(eps).j(eps')^* > = -(2/3) eps.eps'^* (kernel_check.py)"""
    F = 4 / math.sqrt(2 * NC)
    soft = (alphas / math.pi) * (-0.5) * (8 * F * F / pt.M**2)
    s1_tot = 0.0
    s2_tot = 0.0
    for jz in range(-j2, j2 + 1):
        for l1 in (-1, 0, 1):
            for s1 in (-1, 0, 1):
                # |J1 Ha|^2: pair 1 dipole (3P[8] -> 3S1[1]), pair 2 P wave
                ha = 0.0
                for l2 in (-1, 0, 1):
                    for s2 in (-1, 0, 1):
                        c = cg(1, l2, 1, s2, j2, jz)
                        if c:
                            ha = ha + c * COL_11_X * h[(0, s1, l2, s2)][1][2]
                e1 = pt.eps1[l1]
                s2_tot += (-(2 / 3) * (e1 @ ETA @ np.conj(e1))).real * lorentz(ha, ha).real
                # |J2 Hb|^2: pair 2 dipole (3P_J2[1] -> 3S1[8]), pair 1 P wave
                terms = []
                for l2 in (-1, 0, 1):
                    s2 = jz - l2
                    c = cg(1, l2, 1, s2, j2, jz)
                    if c:
                        hd, hx = h[(l1, s1, 0, s2)]
                        terms.append((c, pt.eps2[l2], COL_88_D * hd[1] + COL_88_X * hx[1]))
                for ca, ea, ha_ in terms:
                    for cb, eb, hb_ in terms:
                        s1_tot += (ca * cb * (-(2 / 3)) * (ea @ ETA @ np.conj(eb))
                                   * lorentz(ha_, hb_)).real
    norm = norm_state(pt, 8, 0, spin_sym=True) * norm_state(pt, 1, j2)
    return (flux_ps_lepton(pt, alpha, alphas, soft * s1_tot) * norm,
            flux_ps_lepton(pt, alpha, alphas, soft * s2_tot) * norm)


def brute_force_total(pt, h, j2, alpha=1.0, alphas=1.0, ncos=400, nphi=8):
    """coefficient of 1/eps of the whole soft real emission,
    (alpha_s/pi)(-1/(2 eps)) < -(J_a + J_b).(J_a + J_b)^* >, with the dipole
    currents J(n) built explicitly and averaged over the gluon direction n in
    the centre-of-mass frame (no f1, f2, no w = 1 kernel): an independent
    check of sigma_1 + 9 sigma_2 + sigma_3."""
    F = 4 / math.sqrt(2 * NC)
    beta = pt.p / pt.P1[0]
    # Gauss-Legendre in cos(theta) on [-1, -beta], [-beta, beta], [beta, 1]
    # (the eikonals peak at cos(theta) = +-beta), trapezoid in phi (exact)
    xg, wg = np.polynomial.legendre.leggauss(ncos)
    nodes, weights = [], []
    for a, b in [(-1, -beta), (-beta, beta), (beta, 1)]:
        nodes.append(0.5 * (b - a) * xg + 0.5 * (a + b))
        weights.append(0.5 * (b - a) * wg)
    cts = np.concatenate(nodes)
    wts = np.concatenate(weights) / 2.0          # (1/4 pi) dOmega -> d(cos)/2 x dphi/2pi
    phis = 2 * math.pi * np.arange(nphi) / nphi
    # the configurations (jz, L1, S1): term a and the terms b (one per L2)
    configs = []
    for jz in range(-j2, j2 + 1):
        for l1 in (-1, 0, 1):
            for s1 in (-1, 0, 1):
                ha = 0.0
                for l2 in (-1, 0, 1):
                    for s2 in (-1, 0, 1):
                        c = cg(1, l2, 1, s2, j2, jz)
                        if c:
                            ha = ha + c * COL_11_X * h[(0, s1, l2, s2)][1][2]
                bs = []
                for l2 in (-1, 0, 1):
                    s2 = jz - l2
                    c = cg(1, l2, 1, s2, j2, jz)
                    if c:
                        hd, hx = h[(l1, s1, 0, s2)]
                        bs.append((c, pt.eps2[l2], COL_88_D * hd[1] + COL_88_X * hx[1]))
                configs.append((pt.eps1[l1], ha, bs))
    tot = 0.0
    for ct, wt in zip(cts, wts):
        st = math.sqrt(max(1 - ct * ct, 0.0))
        acc = 0.0
        for ph in phis:
            n = np.array([1.0, st * math.cos(ph), st * math.sin(ph), ct])
            v1n = n @ ETA @ pt.v1
            v2n = n @ ETA @ pt.v2
            for e1, ha, bs in configs:
                ja = (e1 * v1n - pt.v1 * (n @ ETA @ e1)) / v1n**2 * (F / pt.M)
                # V^{rho mu}: gluon index rho, photon index mu
                V = np.outer(ja, ha)
                for c, e2, hb in bs:
                    jb = (e2 * v2n - pt.v2 * (n @ ETA @ e2)) / v2n**2 * (F / pt.M)
                    V = V + c * np.outer(jb, hb)
                # -g_{rho sigma} V^rho V^sigma* , then the photon contraction H.H^*
                acc += -np.einsum('r,rm,m,rm->', ETA.diagonal(), V, ETA.diagonal(),
                                  np.conj(V)).real
        tot += wt * acc / nphi
    val = (alphas / math.pi) * (-0.5) * 8 * tot          # colour: 8 delta_ab delta_ab
    return flux_ps_lepton(pt, alpha, alphas, val) * norm_state(pt, 8, 0, spin_sym=True) \
        * norm_state(pt, 1, j2)


def fit_sigma3(j2, mc=1.5, npts=40):
    """fit (this sigma_3) / prefactor = sum_k a_k r^2k S + sum_k b_k r^2k T,
    with HKW's prefactors (1/r^4, 1/r^2, 1/(5 r^4) for J2 = 0, 1, 2)"""
    rows, rhs = [], []
    for i in range(npts):
        r = 0.04 + 0.42 * (0.5 - 0.5 * math.cos(math.pi * (i + 0.5) / npts))
        pt = Point(2 * mc / r, mc)
        h = all_currents(pt, 1, 1)
        val = sigma3(pt, h, j2)
        pre = 2**18 * math.pi**2 / (3**8 * pt.s**6)
        pre *= {0: r**-4, 1: r**-2, 2: r**-4 / 5}[j2]
        S = math.sqrt(1 - 4 * r * r)
        T = math.atanh(S)
        rows.append([r**(2 * k) * S for k in range(6)] + [r**(2 * k) * T for k in range(6)])
        rhs.append(val / pre)
    coef, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return coef


HKW_COEFS = {
    0: ([33, 170, -504, 184, 144, 0], [0, 8, 8 * 149, -8 * 284, 8 * 56, 8 * 72]),
    1: ([43, -176, 28, 144, 0, 0], [0, -48, 424, -792, -176, 576]),
    2: ([-15, 7, -696, 452, 720, 0], [0, -56, 1856, -3560, 368, 2880])}


def chic0_hc_reference():
    """dipole-dipole pole of the virtual of e+e- -> chic0(3P0[1]) hc(1P1[1]):
    PDD/Born (README sect. 6.1) at fixed points, and Im Z"""
    print('\ne+e- -> chic0(1|3P01) hc(1|1P11): PDD/Born, coefficient of '
          'alpha_s/(2 pi)/eps (term 3 only)')
    print('%8s %6s %10s %8s %22s %22s %10s' % ('sqrt(s)', 'm_c', 'w', 'theta',
                                                'PDD/Born', 'f1 part', '|ImZ/Z|'))
    res = []
    for sqrts, mc in [(10.6, 1.55), (7.0, 1.55), (30.0, 1.55), (10.6, 1.5)]:
        for theta in (None, 0.3, 1.2):
            pt = Point(sqrts, mc, beam_theta=theta)
            h = all_currents(pt, 1, 0)
            f1, f2 = kernel_f1(pt.w), kernel_f2(pt.w)
            lep = pt.lepton if pt.lepton is not None else \
                (4 / 3) * (np.outer(pt.P1 + pt.P2, pt.P1 + pt.P2) - pt.s * ETA)

            def contract(a, b):     # L_{mu nu} conj(a^mu) b^nu, indices lowered
                al = ETA @ np.conj(a)
                bl = ETA @ b
                return al @ lep @ bl
            zg = zv = born = 0.0
            for jz in (-1, 0, 1):
                hb = 0.0
                hg = 0.0
                hv = 0.0
                for l1 in (-1, 0, 1):
                    c = cg(1, l1, 1, -l1, 0, 0)
                    hd, hx = h[(l1, -l1, jz, None)]
                    hb = hb + c * COL_11_X * hx[3]                   # d1 d2
                    hd0, hx0 = h[(0, -l1, 0, None)]
                    a0 = COL_88_D * hd0[0] + COL_88_X * hx0[0]       # q = 0, delta_cc'
                    e1, e2 = pt.eps1[l1], pt.eps2[jz]
                    hg = hg + c * (e1 @ ETA @ e2) * a0
                    hv = hv + c * (pt.v2 @ ETA @ e1) * (pt.v1 @ ETA @ e2) * a0
                born += contract(hb, hb).real
                zg += contract(hb, hg)
                zv += contract(hb, hv)
            # <1,1|Qh1.Qh2|8c,8c'> = 2/(N_c m^2) delta_cc', sum_c delta_cc = 8
            col = 2 / (NC * mc * mc) * 8
            z = f1 * zg + f2 * zv
            ratio = 4 * col * z.real / born
            ratio_f1 = 4 * col * (f1 * zg).real / born
            imz = max(abs(zg.imag) / max(abs(zg), 1e-300), abs(zv.imag) / max(abs(zv), 1e-300))
            res.append(imz)
            print('%8g %6g %10.6f %8s %22.15e %22.15e %10.1e'
                  % (sqrts, mc, pt.w, 'avg' if theta is None else '%.2f' % theta,
                     ratio, ratio_f1, imz))
    return max(res)


def _gellmann():
    lam = np.zeros((8, 3, 3), complex)
    lam[0][0, 1] = lam[0][1, 0] = 1
    lam[1][0, 1], lam[1][1, 0] = -1j, 1j
    lam[2][0, 0], lam[2][1, 1] = 1, -1
    lam[3][0, 2] = lam[3][2, 0] = 1
    lam[4][0, 2], lam[4][2, 0] = -1j, 1j
    lam[5][1, 2] = lam[5][2, 1] = 1
    lam[6][1, 2], lam[6][2, 1] = -1j, 1j
    lam[7][0, 0] = lam[7][1, 1] = 1 / math.sqrt(3)
    lam[7][2, 2] = -2 / math.sqrt(3)
    return lam / 2


def W_monopole(w):
    s = math.sqrt(w * w - 1)
    L = math.log(w + s)
    return w * L / s, (w * s - L) / s**3, (3 * w * L - (w * w + 2) * s) / s**5


def virtual_direct_chic0_hc(pt):
    """PDD/Born of e+e- -> chic0 hc straight from the starting point of the
    derivation (README sect. 2.2, 3): the inter-pair CDT operator
       Gamma = - sum_{a in pair 1, b in pair 2} T_a.T_b W(w_ab(q1, q2))
    acting on the constituent colour indices of the dual amplitude, w_ab the
    dual p_a.p_b/(m_a m_b), and the d1 d2 component projected on
    chic0 (x) hc. No Qh, F, colour matrix elements or f1, f2 are used."""
    t = _gellmann()
    # colour tensors (i1, j2, i3, j4): direct t^a_{i1 j2} t^a_{i3 j4}, crossed t^a_{i1 j4} t^a_{i3 j2}
    cdir = np.einsum('aij,akl->ijkl', t, t)
    cx = np.einsum('ail,akj->ijkl', t, t)
    # colour operators: T_Q1 on i1 (t), T_Qb1 on j2 (-t^T), T_Q2 on i3, T_Qb2 on j4
    def act(tensor, leg, c):
        if leg == 0:
            return np.einsum('xy,...yjkl->...xjkl', t[c], tensor)
        if leg == 1:
            return -np.einsum('yx,...iykl->...ixkl', t[c], tensor)
        if leg == 2:
            return np.einsum('xy,...ijyl->...ijxl', t[c], tensor)
        return -np.einsum('yx,...ijky->...ijkx', t[c], tensor)
    sing = np.einsum('ij,kl->ijkl', np.eye(3), np.eye(3)) / NC     # delta/sqrt(Nc) twice
    m = pt.m
    lep = (4 / 3) * (np.outer(pt.P1 + pt.P2, pt.P1 + pt.P2) - pt.s * ETA)
    born = 0.0
    pole = 0.0
    for jz in (-1, 0, 1):
        bvec = 0.0
        gvec = 0.0
        for l1 in (-1, 0, 1):
            c = cg(1, l1, 1, -l1, 0, 0)
            pi1 = projector(1, pt.eps1[-l1], m)
            pi2 = projector(0, None, m)
            e1, e2 = pt.eps1[l1], pt.eps2[jz]
            hd, hx = currents(pt, e1, e2, pi1, pi2)
            # full colour amplitude: dual components x mu x colour
            amp = hd[:, :, None, None, None, None] * cdir + hx[:, :, None, None, None, None] * cx
            # constituent momenta (duals) and w_ab
            mom = [(pt.P1 / 2, e1, 1, +1), (pt.P1 / 2, e1, 1, -1),
                   (pt.P2 / 2, e2, 2, +1), (pt.P2 / 2, e2, 2, -1)]
            gam = np.zeros_like(amp)
            for a in (0, 1):
                for b in (2, 3):
                    pa, ea, _, sa = mom[a]
                    pb, eb, _, sb = mom[b]
                    x0 = pa @ ETA @ pb / (m * m)
                    x1 = sa * (ea @ ETA @ pb) / (m * m)          # d1
                    x2 = sb * (pa @ ETA @ eb) / (m * m)          # d2
                    x3 = sa * sb * (ea @ ETA @ eb) / (m * m)     # d1 d2
                    W0, W1, W2 = W_monopole(x0)
                    wd = np.array([W0, W1 * x1, W1 * x2, W1 * x3 + W2 * x1 * x2])
                    tt = sum(act(act(amp, a, cc), b, cc) for cc in range(8))
                    # Leibniz product of the dual scalar -W with the dual tensor T_a.T_b A
                    prod = np.zeros_like(amp)
                    prod[0] = wd[0] * tt[0]
                    prod[1] = wd[0] * tt[1] + wd[1] * tt[0]
                    prod[2] = wd[0] * tt[2] + wd[2] * tt[0]
                    prod[3] = wd[0] * tt[3] + wd[1] * tt[2] + wd[2] * tt[1] + wd[3] * tt[0]
                    gam -= prod
            bproj = np.einsum('cmijkl,ijkl->cm', amp, sing)
            gproj = np.einsum('cmijkl,ijkl->cm', gam, sing)
            bvec = bvec + c * bproj[3]
            gvec = gvec + c * gproj[3]
        al = ETA @ np.conj(bvec)
        born += (al @ lep @ (ETA @ bvec)).real
        pole += 2 * (al @ lep @ (ETA @ gvec)).real
    return pole / born


def main():
    ok = True
    print('HKW eq. (5): e+e- -> cc~(3P_J1[8]) + cc~(3P_J2[1]) + g, alpha = alpha_s = 1')
    for sqrts, mc in [(10.6, 1.5), (7.0, 1.5), (20.0, 1.5), (10.6, 1.0)]:
        pt = Point(sqrts, mc)
        r = 2 * mc / sqrts
        h = all_currents(pt, 1, 1)
        # current conservation (gauge invariance) as an internal check
        Q = pt.P1 + pt.P2
        hmax = max(np.abs(hh).max() for v in h.values() for hh in v)
        cons = max(abs(sum(ETA[m, m] * Q[m] * hh[k][m] for m in range(4)))
                   for v in h.values() for hh in v for k in range(4)) / (hmax * Q[0])
        ok &= cons < 1e-13
        ref = hkw(pt)
        print('\nsqrt(s) = %g, m_c = %g (r = %.4f, w = %.6f); max |Q.H|/(Q0 max|H|) = %.1e'
              % (sqrts, mc, r, pt.w, cons))
        a = sdc_p8_s8(pt, h)
        print('  SDC 3P_J1[8] + 3S1[8]   this %.10e   HKW %.10e   ratio %.12f'
              % (a, ref['sdc1'], a / ref['sdc1']))
        ok &= abs(a / ref['sdc1'] - 1) < 1e-10
        sdc2 = {}
        for j2 in (0, 1, 2):
            b = sdc_s1_pj(pt, h, j2)
            sdc2[j2] = b
            expect = r * r if j2 == 1 else 1.0
            print('  SDC 3S1[1] + 3P_%d[1]    this %.10e   HKW %.10e   ratio %.12f%s'
                  % (j2, b, ref['sdc2'][j2], b / ref['sdc2'][j2],
                     '  (= r^2 = %.12f)' % (r * r) if j2 == 1 else ''))
            ok &= abs(b / ref['sdc2'][j2] / expect - 1) < 1e-10
        for j2 in (0, 1, 2):
            s1, s2 = self_terms(pt, h, j2)
            r1 = s1 / (-8 / (27 * math.pi * mc * mc) * a)
            r2 = s2 / (9 * (-4 / (3 * math.pi * mc * mc)) * sdc2[j2])
            print('  J2=%d: sigma_1/HKW %.12f   9 sigma_2/HKW %.12f   '
                  '(HKW: -8 a_s/(27 pi m^2) SDC_1, 9 x -4 a_s/(3 pi m^2) SDC_2)'
                  % (j2, r1, r2))
            ok &= abs(r1 - 1) < 1e-10 and abs(r2 - 1) < 1e-10
        for j2 in (0, 1, 2):
            c = sigma3(pt, h, j2)
            hk = ref['sigma3'][j2]
            line = ('  sigma_3(J2=%d) x eps     this %+.10e  HKW %+.10e  ratio %.12f'
                    % (j2, c, hk, c / hk))
            if j2 == 1:
                hk = ref['sigma3_j1_corr']
                line += '   (T term / r^2: ratio %.12f)' % (c / hk)
            print(line)
            ok &= abs(c / hk / 4 - 1) < 1e-10
        if sqrts in (7.0, 10.6) and mc == 1.5:
            for j2 in (0, 1, 2):
                s1, s2 = self_terms(pt, h, j2)
                s3 = sigma3(pt, h, j2)
                bf = brute_force_total(pt, h, j2, ncos=200)
                print('  J2=%d: brute-force <|J_a+J_b|^2> %.12e   sigma_1+9 sigma_2+sigma_3 '
                      '%.12e   ratio %.13f' % (j2, bf, s1 + s2 + s3, bf / (s1 + s2 + s3)))
                ok &= abs(bf / (s1 + s2 + s3) - 1) < 1e-10

    print('\nFit of this sigma_3(J2=1) / (HKW prefactor) = sum a_k r^2k S + b_k r^2k T, '
          'divided by 4, vs HKW eq. (5)')
    for j2 in (1,):
        coef = fit_sigma3(j2) / 4
        ha, hb = HKW_COEFS[j2]
        print('  J2=%d  a_k: %s' % (j2, ' '.join('%10.4f' % x for x in coef[:6])))
        print('        HKW: %s' % ' '.join('%10d' % x for x in ha))
        print('        b_k: %s' % ' '.join('%10.4f' % x for x in coef[6:]))
        print('        HKW: %s' % ' '.join('%10d' % x for x in hb))

    imz = chic0_hc_reference()
    print('max |Im Z|/|Z| = %.1e (zero for 2 -> 2, README sect. 3.3)' % imz)
    ok &= imz < 1e-12
    print('\nThe same PDD/Born straight from d1 d2 [-sum T_a.T_b W(w_ab(q1,q2)) A] on the '
          'constituent colours (beam-averaged)')
    for sqrts, mc in [(10.6, 1.55), (7.0, 1.55), (30.0, 1.55)]:
        pt = Point(sqrts, mc)
        direct = virtual_direct_chic0_hc(pt)
        print('  sqrt(s) = %5g, m_c = %g: %.15e' % (sqrts, mc, direct))
        h = all_currents(pt, 1, 0)
        f1, f2 = kernel_f1(pt.w), kernel_f2(pt.w)
        lep = (4 / 3) * (np.outer(pt.P1 + pt.P2, pt.P1 + pt.P2) - pt.s * ETA)
        zg = zv = born = 0.0
        for jz in (-1, 0, 1):
            hb = hg = hv = 0.0
            for l1 in (-1, 0, 1):
                c = cg(1, l1, 1, -l1, 0, 0)
                hd, hx = h[(l1, -l1, jz, None)]
                hb = hb + c * COL_11_X * hx[3]
                hd0, hx0 = h[(0, -l1, 0, None)]
                a0 = COL_88_D * hd0[0] + COL_88_X * hx0[0]
                e1, e2 = pt.eps1[l1], pt.eps2[jz]
                hg = hg + c * (e1 @ ETA @ e2) * a0
                hv = hv + c * (pt.v2 @ ETA @ e1) * (pt.v1 @ ETA @ e2) * a0
            al = ETA @ np.conj(hb)
            born += (al @ lep @ (ETA @ hb)).real
            zg += al @ lep @ (ETA @ hg)
            zv += al @ lep @ (ETA @ hv)
        formula = 4 * (2 / (NC * mc * mc)) * 8 * (f1 * zg + f2 * zv).real / born
        print('                          README formula: %.15e   ratio %.13f'
              % (formula, direct / formula))
        ok &= abs(direct / formula - 1) < 1e-10
    print('\n%s' % ('ALL CHECKS PASSED (with the HKW misprints of README sect. 8)'
                    if ok else 'SOME CHECKS FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
