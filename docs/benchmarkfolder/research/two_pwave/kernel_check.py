#!/usr/bin/env python3
"""Numerical check of the dipole-dipole soft kernel of two P-wave pairs.

He, Kniehl and Wang (HKW, arXiv:1809.07993, eq. (8)) give the soft
dipole-dipole integral of two heavy-quark pairs of velocities v1, v2 and
relative momenta q1, q2 (q_i.v_i = 0) as

  I = alpha_s/(pi m1 m2) (1/eps_UV - 1/eps_IR)
      [ (q1.q2) f1(w) + (v1.q2)(v2.q1) f2(w) ],          w = v1.v2,

  f1 = [ln(w+s) - w s] / (2 s^3),
  f2 = [(w^2+2) s - 3 w ln(w+s)] / (2 s^5),          s = sqrt(w^2-1).

Its integrand is the product of the two chromo-electric dipole currents
(eq. (7)), with l the soft gluon momentum:

  j_i^mu(l) = [q_i^mu (v_i.l) - v_i^mu (q_i.l)] / (v_i.l)^2,

  I = -i g^2 mu^(4-D) / (m1 m2) Int d^Dl/(2 pi)^D  j_1(l).j_2(l) / l^2.

The integral is scaleless and logarithmic. Doing the l^0 integral by residues
(the eikonal poles of (v_i.l + i0) are in the lower half plane, so closing in
the upper one picks the gluon pole l = -|l| n, n = (1, n_hat)) gives

  -i Int d^Dl/(2 pi)^D N(l)/[(l^2+i0) (v1.l+i0)^a (v2.l+i0)^b]
      = -(1/(8 pi^2)) (1/eps_UV - 1/eps_IR) < N(n)/((v1.n)^a (v2.n)^b) >

for N homogeneous of degree a+b-2, with < > the average over the directions
n_hat. The coefficient of (1/eps_UV - 1/eps_IR) of I is therefore

  -alpha_s/(2 pi m1 m2) < j_1(n).j_2(n) >,

and HKW's eq. (8) is equivalent to

  < j_1(n).j_2(n) > = -2 [ (q1.q2) f1(w) + (v1.q2)(v2.q1) f2(w) ].   (*)

This script checks (*) three ways:

  A. direct two-dimensional angular average of j_1.j_2 (adaptive in cos(theta),
     exact trapezoid in phi), in the rest frame of v1 with v2 along z;
  B. Feynman parameters: 1/((v1.l)^a (v2.l)^b) combined into one eikonal of
     velocity v_x = x v1 + (1-x) v2, with the single-eikonal log coefficients
        <1/(v.n)^2> = 1/v^2,   <n^mu/(v.n)^3> = v^mu/v^4,
        <n^mu n^nu/(v.n)^4> = -g^{mu nu}/(3 v^4) + 4 v^mu v^nu/(3 v^6);
  C. the derivatives of the monopole kernel W(w) = < w/((v1.n)(v2.n)) >
     = w ln(w+s)/s: f1 = -W'/2, f2 = -W''/2 (finite differences of the
     numerical W of method A).

and the limit w -> 1 (f1 -> -1/3, f2 -> 1/5; at w = 1 the angular average is
the self term 2/3 of a single P-wave pair). It also prints the cancellation
of the closed forms near w = 1 and the series that replace them there.

Run: python3 kernel_check.py  (exit code 0 if every check passes)
"""

import math
import sys

import numpy as np
from scipy import integrate

METRIC = np.array([1.0, -1.0, -1.0, -1.0])

# Taylor series in t = w^2 - 1 = s^2 (radius of convergence |t| < 1):
#   f1 = -sum_k (-t)^k a_k/(2k+3),  a_k = binom(2k,k)/4^k,
#   f2 = df1/dw = 2 w df1/dt.
# The first coefficients, from sympy (exact rationals), check the generator.
F1_SYMPY = [-1/3, 1/10, -3/56, 5/144, -35/1408, 63/3328, -77/5120, 429/34816,
            -6435/622592, 12155/1376256, -46189/6029312, 88179/13107200]
F2_SYMPY = [1/5, -4/35, 8/105, -64/1155, 128/3003, -512/15015, 1024/36465,
            -16384/692835, 32768/1616615, -131072/7436429, 262144/16900975,
            -2097152/152108775]
NSERIES = 18
TSWITCH = 0.1


def f1_coefs(n=NSERIES):
    a, out = 1.0, []
    for k in range(n):
        if k:
            a *= (2 * k - 1) / (2 * k)
        out.append(-(-1)**k * a / (2 * k + 3))
    return out


def f1_series(w, n=NSERIES):
    t = w * w - 1.0
    return sum(c * t**k for k, c in enumerate(f1_coefs(n)))


def f2_series(w, n=NSERIES):
    t = w * w - 1.0
    c = f1_coefs(n + 1)
    return 2.0 * w * sum(k * c[k] * t**(k - 1) for k in range(1, n + 1))


def mdot(a, b):
    """Minkowski product (+,-,-,-), complex-safe, no conjugation."""
    return np.sum(METRIC * a * b)


# ---------------------------------------------------------------------------
# HKW closed forms, and the series near w = 1
# ---------------------------------------------------------------------------

def hkw_f1(w):
    s = math.sqrt(w * w - 1.0)
    return (math.log(w + s) - w * s) / (2.0 * s**3)


def hkw_f2(w):
    s = math.sqrt(w * w - 1.0)
    return ((w * w + 2.0) * s - 3.0 * w * math.log(w + s)) / (2.0 * s**5)


def kernel_f1(w, tswitch=TSWITCH):
    """f1 for implementation: series for w^2-1 < tswitch, closed form above."""
    return f1_series(w) if w * w - 1.0 < tswitch else hkw_f1(w)


def kernel_f2(w, tswitch=TSWITCH):
    return f2_series(w) if w * w - 1.0 < tswitch else hkw_f2(w)


def monopole_w(w):
    if w == 1.0:
        return 1.0
    s = math.sqrt(w * w - 1.0)
    return w * math.log(w + s) / s


# ---------------------------------------------------------------------------
# A. angular average
# ---------------------------------------------------------------------------

def frame(w):
    """v1 at rest, v2 boosted along z with v1.v2 = w."""
    s = math.sqrt(max(w * w - 1.0, 0.0))
    v1 = np.array([1.0, 0.0, 0.0, 0.0])
    v2 = np.array([w, 0.0, 0.0, s])
    return v1, v2


def angular_average(func, w, nphi=16):
    """(1/4 pi) Int dOmega func(n), n = (1, sin t cos p, sin t sin p, cos t).
    func is a polynomial of low degree in cos(p), sin(p) at fixed cos(t), so
    the trapezoid in phi is exact; cos(t) is adaptive (the integrand peaks at
    cos(t) -> 1 for large w)."""
    phis = 2.0 * math.pi * np.arange(nphi) / nphi

    def over_phi(c, part):
        st = math.sqrt(max(1.0 - c * c, 0.0))
        tot = 0.0
        for p in phis:
            n = np.array([1.0, st * math.cos(p), st * math.sin(p), c])
            val = func(n)
            tot += val.real if part == 0 else val.imag
        return tot / nphi

    s = math.sqrt(max(w * w - 1.0, 0.0))
    # the eikonal of v2 peaks at cos(t) = 1 with width ~ 1/(2 w^2)
    pts = [1.0 - 1.0 / (w * w)] if w > 1.5 else None
    res = []
    for part in (0, 1):
        val, err = integrate.quad(over_phi, -1.0, 1.0, args=(part,), points=pts,
                                  epsabs=0.0, epsrel=1e-13, limit=2000)
        res.append(val)
    del s
    return 0.5 * (res[0] + 1j * res[1])


def dipole_current(eps, v, n):
    vn = mdot(v, n)
    return (eps * vn - v * mdot(eps, n)) / vn**2


def angular_j1j2(w, eps1, eps2):
    v1, v2 = frame(w)
    return angular_average(
        lambda n: mdot(dipole_current(eps1, v1, n), dipole_current(eps2, v2, n)), w)


def angular_monopole(w):
    v1, v2 = frame(w)
    return angular_average(lambda n: w / (mdot(v1, n) * mdot(v2, n)), w).real


# ---------------------------------------------------------------------------
# B. Feynman parameters (the four terms of HKW eq. (7), second line)
# ---------------------------------------------------------------------------

def feynman_j1j2(w, eps1, eps2):
    v1, v2 = frame(w)
    q12 = mdot(eps1, eps2)
    v1q2 = mdot(v1, eps2)
    v2q1 = mdot(v2, eps1)

    def integrand(x, part):
        vx = x * v1 + (1.0 - x) * v2
        vx2 = mdot(vx, vx).real
        q1v = mdot(eps1, vx)
        q2v = mdot(eps2, vx)
        # q1.q2 / ((v1.l)(v2.l))         -> Int dx  <1/(vx.n)^2>
        t0 = q12 / vx2
        # (l.q1)(v1.q2)/((v1.l)^2(v2.l)) -> Int dx 2x <n.q1/(vx.n)^3>
        t1 = 2.0 * x * v1q2 * q1v / vx2**2
        # (l.q2)(v2.q1)/((v1.l)(v2.l)^2) -> Int dx 2(1-x) <n.q2/(vx.n)^3>
        t2 = 2.0 * (1.0 - x) * v2q1 * q2v / vx2**2
        # w (l.q1)(l.q2)/((v1.l)^2(v2.l)^2) -> Int dx 6x(1-x) <..>
        t3 = 6.0 * x * (1.0 - x) * w * (-q12 / (3.0 * vx2**2)
                                         + 4.0 * q1v * q2v / (3.0 * vx2**3))
        val = t0 - t1 - t2 + t3
        return val.real if part == 0 else val.imag

    re = integrate.quad(integrand, 0.0, 1.0, args=(0,), epsabs=1e-15, epsrel=1e-13,
                        limit=500)[0]
    im = integrate.quad(integrand, 0.0, 1.0, args=(1,), epsabs=1e-15, epsrel=1e-13,
                        limit=500)[0]
    return re + 1j * im


# ---------------------------------------------------------------------------
# polarisations: f1 and f2 separately, and random (complex) ones
# ---------------------------------------------------------------------------

def eps_f1(w):
    """eps1 = eps2 = x_hat: (v2.eps1) = 0, eps1.eps2 = -1 -> <j1.j2> = 2 f1."""
    e = np.array([0.0, 1.0, 0.0, 0.0], dtype=complex)
    return e, e.copy()


def eps_f2(w):
    """eps1 = z_hat (rest frame of v1), eps2 the unit vector of the t-z plane
    orthogonal to v2: eps1.eps2 = -w, (v1.eps2)(v2.eps1) = -(w^2-1)."""
    s = math.sqrt(w * w - 1.0)
    e1 = np.array([0.0, 0.0, 0.0, 1.0], dtype=complex)
    e2 = np.array([s, 0.0, 0.0, w], dtype=complex)
    return e1, e2


def eps_random(w, rng):
    """complex eps1 orthogonal to v1 and eps2 orthogonal to v2"""
    v1, v2 = frame(w)
    e1 = np.zeros(4, dtype=complex)
    e1[1:] = rng.normal(size=3) + 1j * rng.normal(size=3)
    e2 = np.zeros(4, dtype=complex)
    e2[0:4] = rng.normal(size=4) + 1j * rng.normal(size=4)
    e2 = e2 - mdot(e2, v2) * v2          # v2.v2 = 1
    return e1, e2


def predicted(w, eps1, eps2):
    v1, v2 = frame(w)
    return -2.0 * (mdot(eps1, eps2) * kernel_f1(w)
                   + mdot(v1, eps2) * mdot(v2, eps1) * kernel_f2(w))


def solve_f1_f2(avg_a, avg_b, w):
    """f1, f2 from <j1.j2> of the two configurations eps_f1, eps_f2"""
    f1 = avg_a.real / 2.0
    # avg_b = -2 [(-w) f1 + (-(w^2-1)) f2]
    f2 = (avg_b.real / 2.0 - w * f1) / (w * w - 1.0)
    return f1, f2


def main():
    ok = True
    tol = 1e-9
    rng = np.random.default_rng(20261122)
    omegas = [1.001, 1.01, 1.05, 1.1, 1.3, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0]

    print('Dipole-dipole soft kernel: HKW eq. (8) vs direct evaluation')
    print('f_i(HKW): closed form (series for w^2-1 < 1e-2); A: angular '
          'average; B: Feynman parameters; C: -W\'/2, -W\'\'/2 from the '
          'numerical monopole kernel')
    hdr = ('%8s %22s %22s %22s %10s | %22s %22s %22s %10s'
           % ('w', 'f1 HKW', 'f1 A', 'f1 B', 'rel', 'f2 HKW', 'f2 A', 'f2 B', 'rel'))
    print(hdr)
    worst = 0.0
    for w in omegas:
        e1a, e2a = eps_f1(w)
        e1b, e2b = eps_f2(w)
        fa = solve_f1_f2(angular_j1j2(w, e1a, e2a), angular_j1j2(w, e1b, e2b), w)
        fb = solve_f1_f2(feynman_j1j2(w, e1a, e2a), feynman_j1j2(w, e1b, e2b), w)
        f1, f2 = kernel_f1(w), kernel_f2(w)
        r1 = max(abs(fa[0] / f1 - 1), abs(fb[0] / f1 - 1))
        r2 = max(abs(fa[1] / f2 - 1), abs(fb[1] / f2 - 1))
        worst = max(worst, r1, r2)
        print('%8.4g %22.15e %22.15e %22.15e %10.2e | %22.15e %22.15e %22.15e %10.2e'
              % (w, f1, fa[0], fb[0], r1, f2, fa[1], fb[1], r2))
    print('worst relative difference: %.2e' % worst)
    ok &= worst < tol

    print('\nRandom complex polarisations (eps1.v1 = eps2.v2 = 0): <j1.j2> vs (*)')
    worst = 0.0
    for w in [1.02, 1.7, 4.0, 25.0]:
        for _ in range(3):
            e1, e2 = eps_random(w, rng)
            pa = angular_j1j2(w, e1, e2)
            pb = feynman_j1j2(w, e1, e2)
            pp = predicted(w, e1, e2)
            r = max(abs(pa - pp), abs(pb - pp)) / abs(pp)
            worst = max(worst, r)
            print('  w = %6.3g  (*) = %+.12e %+.12ei   A-(*) = %.1e   B-(*) = %.1e'
                  % (w, pp.real, pp.imag, abs(pa - pp), abs(pb - pp)))
    print('worst relative difference: %.2e' % worst)
    ok &= worst < tol

    print('\nC. monopole kernel W(w) = <w/((v1.n)(v2.n))> and its derivatives')
    print('%8s %22s %22s %10s %22s %22s %10s'
          % ('w', '-W\'/2 (num)', 'f1', 'rel', '-W\'\'/2 (num)', 'f2', 'rel'))
    worst_w = 0.0
    worst = 0.0
    for w in [1.1, 1.5, 2.0, 5.0, 20.0]:
        h = 1e-3 * (w - 1.0)
        # 5-point stencils on the numerical (angular) W
        wv = [angular_monopole(w + k * h) for k in (-2, -1, 0, 1, 2)]
        worst_w = max(worst_w, abs(wv[2] / monopole_w(w) - 1))
        d1 = (wv[0] - 8 * wv[1] + 8 * wv[3] - wv[4]) / (12 * h)
        d2 = (-wv[0] + 16 * wv[1] - 30 * wv[2] + 16 * wv[3] - wv[4]) / (12 * h * h)
        r1 = abs(-d1 / 2 / kernel_f1(w) - 1)
        r2 = abs(-d2 / 2 / kernel_f2(w) - 1)
        worst = max(worst, r1, r2)
        print('%8.4g %22.15e %22.15e %10.2e %22.15e %22.15e %10.2e'
              % (w, -d1 / 2, kernel_f1(w), r1, -d2 / 2, kernel_f2(w), r2))
    print('W numerical vs w ln(w+s)/s: worst relative difference %.2e' % worst_w)
    print('derivatives (finite differences, ~1e-8 expected): worst %.2e' % worst)
    ok &= worst_w < tol and worst < 1e-6

    print('\nLimit w -> 1: f1 -> -1/3, f2 -> 1/5')
    gen = max(abs(a - b) for a, b in zip(f1_coefs(len(F1_SYMPY)), F1_SYMPY))
    print('series generator vs sympy (f1 coefficients): %.1e' % gen)
    ok &= gen < 1e-16
    print('%12s %24s %24s %24s %24s' % ('w-1', 'f1 closed form', 'f1 series',
                                        'f2 closed form', 'f2 series'))
    for d in [1e-1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
        w = 1.0 + d
        print('%12.0e %24.16e %24.16e %24.16e %24.16e'
              % (d, hkw_f1(w), f1_series(w), hkw_f2(w), f2_series(w)))
    print('(the closed forms lose ~ 1/t and 1/t^2 relative digits, t = w^2-1: the '
          'series replace them below t = %g)' % TSWITCH)
    # series vs closed form at the switch, where both are accurate
    worst = 0.0
    for t in [0.8 * TSWITCH, TSWITCH, 1.2 * TSWITCH]:
        w = math.sqrt(1.0 + t)
        worst = max(worst, abs(f1_series(w) / hkw_f1(w) - 1),
                    abs(f2_series(w) / hkw_f2(w) - 1))
    print('series vs closed form at the switch t = %g: worst relative difference %.2e'
          % (TSWITCH, worst))
    ok &= worst < 1e-12
    # the sympy series of f2 (in t, with w = sqrt(1+t) expanded) at small t
    for t in [1e-3, 2e-2]:
        w = math.sqrt(1.0 + t)
        ref = sum(c * t**k for k, c in enumerate(F2_SYMPY))
        print('f2 series (2 w df1/dt) vs sympy series at t = %g: %.1e'
              % (t, abs(f2_series(w) - ref)))
        ok &= abs(f2_series(w) - ref) < 1e-14
    # angular average close to w = 1, and at w = 1 exactly (same velocity)
    w = 1.0 + 1e-6
    e1a, e2a = eps_f1(w)
    a = angular_j1j2(w, e1a, e2a).real / 2.0
    print('angular f1 at w-1 = 1e-6: %.15f (series %.15f)' % (a, f1_series(w)))
    ok &= abs(a - f1_series(w)) < 1e-12
    v = np.array([1.0, 0.0, 0.0, 0.0])
    ex = np.array([0.0, 1.0, 0.0, 0.0], dtype=complex)
    self_term = angular_average(lambda n: mdot(dipole_current(ex, v, n),
                                               dipole_current(ex, v, n)), 1.0).real
    print('w = 1, one pair: <j.j> = %.15f = (2/3) eps.eps for eps = x_hat '
          '(-(2/3) eps.eps* = 2/3 |eps|^2: the self term 2/(3 P^2) C_eff of '
          'ONIA_PW_SOFT_POLE)' % self_term)
    ok &= abs(self_term + 2 / 3) < 1e-12

    print('\nSeries in t = w^2-1 (for the Fortran implementation, t < %g):' % TSWITCH)
    print('  f1 = -sum_{k>=0} (-t)^k a_k/(2k+3),  a_0 = 1, a_k = a_{k-1} (2k-1)/(2k)')
    print('  f2 = 2 w df1/dt = 2 w sum_{k>=1} k (-1)^(k+1) a_k t^(k-1)/(2k+3)')
    print('  (%d terms: truncation < t^%d/(2 sqrt(pi %d)) ~ %.0e at t = %g)'
          % (NSERIES, NSERIES, NSERIES, TSWITCH**NSERIES / (2 * math.sqrt(math.pi * NSERIES)),
             TSWITCH))
    print('\n%s' % ('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
