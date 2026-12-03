#!/usr/bin/env python3
"""Full-precision references of the e+ e- rows of the onia validation.

- e+ e- > eta_c gamma: Sang and Chen, arXiv:0910.4071, eqs. (32), (64)
  (research/literature.md C.1): 2 Re(B* V)/|B|^2 = (alpha_s/pi) C(r),
  r = 4 m^2/s, so c0 = 2 C(r) in MadLoop's units (Born alpha_s/(2 pi)).
- e+ e- > J/psi eta_c: Gong and Wang, arXiv:0712.4220, appendix A,
  eqs. (11)-(12) (K_1; arXiv TeX source of the paper, the appendix
  transcribed below), with s = s_hat/(4 m_c^2):
  sigma_NLO = sigma_LO {1 + (alpha_s/pi) [-beta0 ln(2 m_c/mu) + K_1/6]}
  in their scheme: on-shell m_c and fields, MS-bar alpha_s with n_f = 4
  (charm not decoupled). MadLoop's scheme has n_l = 3 (decoupled charm,
  research/literature.md 0.4, C.4):
      a3 = K_1/6 + (2/3) ln 2 + 9 ln(mu/(2 m_c)),   c0 = 2 a3.

Run with any Python that has mpmath (40 digits): it prints the values and
checks them against the evaluations of research/literature.md and
MadLoop's quadruple-precision value of e+ e- > J/psi eta_c (24.536420973905
at 10.58 GeV, m_c = 1.5, mu = 2 m_c). The values go to values.json.
"""

import json
import os
import sys

import mpmath as mp

mp.mp.dps = 40


def aln(x):
    return mp.log(abs(x))


def li2r(x):
    return mp.re(mp.polylog(2, x))


def sang_chen_C(r):
    """C(r) of Sang and Chen, eqs. (32) and (64) with C_F = 4/3; r < 1."""
    r = mp.mpf(r)
    pi2 = mp.pi**2
    b = mp.sqrt(1 - r)
    lb = mp.log((1 - b)/(1 + b))
    return (-2*(30*r**2 - (84 + pi2)*r + 2*pi2 + 54)/(9*(2 - r)*(1 - r))
            + 8*(2*r - 3)/(3*(2 - r)**2)*mp.log(2/r - 2)
            - 4/b*lb
            + 2/(3*(r - 1))*((1 + r/2)*lb**2 - mp.log(2/r - 1)**2)
            + 4/(3*(1 - r))*mp.polylog(2, r/(2 - r)))


def sang_chen_C_small_r(r):
    """The r -> 0 limit, eq. (33)."""
    r = mp.mpf(r)
    l2 = mp.log(2)
    return -mp.mpf(2)/9*((9 - 6*l2)*mp.log(r) + 9*(3 + l2**2 - 3*l2) + mp.pi**2)


def gong_wang_K1(s):
    """K_1(s) of Gong and Wang, appendix A, s = s_hat/(4 m_c^2) > 4."""
    s = mp.mpf(s)
    z1 = mp.sqrt(s**2 - 4*s)
    z2 = mp.sqrt(s**2 - s)
    a = [None,
         aln(2),
         aln(s**2 - s*z1 - 2*z1),
         aln(s - z1 + 2),
         aln(s**2 - s*z1 + 2*s - z1),
         aln(2*s + 1),
         aln(s),
         aln(s + z1),
         aln(3*s**2 + s*z1 - s*z2 - 6*s - 3*z1*z2 - 2*z1 + 4*z2),
         aln(s - z2),
         aln(3*s**2 + s*z1 + s*z2 - 6*s + 3*z1*z2 - 2*z1 - 4*z2),
         aln(2*s**2 + 2*s*z1 - 5*s - z1),
         aln(s - z1 - 1),
         aln(3*s - z1),
         aln(s**2 - s*z1 - 3*s + z1),
         aln(s**2 - s*z1 - s - z1)]
    l = [None,
         li2r((s**2 + s*z1 - 4*s + 2*z1)/(8*s**2 + 4*s)),
         li2r((-s**2 - s*z1 + 4*s - 2*z1)/(4*s + 2)),
         li2r((-s**2 + s*z1 + 4*s + 2*z1)/(4*s)),
         li2r((-s - z1 + 4)/8),
         li2r((-s + z1 + 4)/8),
         li2r((s - z1 - 4)/(2*s)),
         li2r((s + z1 - 4)/(2*s)),
         li2r(z1/(2*s)),
         li2r((s**3 + s**2*z1 - 4*s**2 - 2*s*z1 - 2*z1)/(8*s + 4)),
         li2r((-s**4 - s**3*z1 + 4*s**3 + 2*s**2*z1 + 2*s*z1)/(4*s + 2)),
         li2r((-s**3 + s**2*z1 + 4*s**2 - 2*s*z1 - 2*z1)/4),
         li2r((-s**2 - s*z1 + 4*s + 2*z1)/2),
         li2r((-s**2 + s*z1 + 4*s - 2*z1)/2),
         li2r(z1/2),
         li2r(-z1/s),
         li2r((s**2 + s*z1 - 4*s - z1)/(2*s**2 + s)),
         li2r((-s**3 - s**2*z1 - s**2*z2 + 5*s**2 - s*z1*z2 + 2*s*z1 + 4*s*z2 - 4*s
               + 2*z1*z2)/s**2),
         li2r((-s**3 - s**2*z1 + s**2*z2 + 5*s**2 + s*z1*z2 + 2*s*z1 - 4*s*z2 - 4*s
               - 2*z1*z2)/s**2),
         li2r((-s**3 + s**2*z1 - s**2*z2 + 5*s**2 + s*z1*z2 - 2*s*z1 + 4*s*z2 - 4*s
               - 2*z1*z2)/s**2),
         li2r((-s**3 + s**2*z1 + s**2*z2 + 5*s**2 - s*z1*z2 - 2*s*z1 - 4*s*z2 - 4*s
               + 2*z1*z2)/s**2),
         li2r((-s**2 + s*z1 + 4*s - z1)/s),
         li2r((-2*s**2 - 2*s*z1 + 8*s + 2*z1)/(2*s + 1)),
         li2r((s**2 - s*z1 - 4*s + z1)/(2*s**2 + s)),
         li2r((-s**2 - s*z1 + 4*s + z1)/s),
         li2r((-2*s**2 + 2*s*z1 + 8*s - 2*z1)/(2*s + 1)),
         li2r((-s - z1 + 4)/2),
         li2r((-s + z1 + 4)/2),
         li2r(z1/s)]
    c4 = 4*z1/(s**2 - 4*s)
    c2 = 2*z1/(s**2 - 4*s)
    f1 = c4*(-2*a[1]**2 - a[1]*a[2] - a[1]*a[3] + a[1]*a[4] + 2*a[1]*a[6]
             + 4*a[1]*a[7] - a[2]*a[3] + a[3]**2 + a[3]*a[4] - a[3]*a[5]
             - 2*a[3]*a[6] + a[5]*a[6] + a[6]**2 - 2*a[6]*a[7] - l[1] + l[2] - l[3]
             - l[4] + l[5] - l[6] + l[7] + 2*l[8])
    f2 = c2*(6*a[1]**2 - 2*a[1]*a[3] + a[1]*a[5] - 4*a[1]*a[7] - 2*a[3]*a[6]
             + a[5]*a[6] - 2*a[6]**2 + 4*a[6]*a[7] + l[10] - l[11] - l[12] + l[13]
             + 2*l[14] - l[9])
    f3 = c2*(2*a[1]*a[12] - a[1]*a[5] + a[10]*a[6] - 2*a[10]*a[9] - 2*a[11]*a[12]
             - 2*a[12]**2 + 2*a[12]*a[5] + 2*a[12]*a[6] + 2*a[12]*a[7] - a[5]*a[6]
             - a[6]*a[8] + 2*a[8]*a[9] - 2*l[15] + l[16] + l[17] + l[18] - l[19]
             - l[20] + l[21] - l[22])
    f4 = c4*(-2*a[1]*a[12] + a[1]*a[5] - a[1]*a[6] - a[12]*a[6] + a[3]*a[6]
             - 2*l[15] + l[23] + l[24] - l[25] - l[26] + l[27])
    f5 = c4*(-2*a[1]*a[6] - a[6]**2 + 2*a[6]*a[7] - 2*l[15] + l[26] - l[27] + 2*l[28])
    f6 = c4*(-2*a[1]*a[13] + a[1]*a[5] + 2*a[1]*a[6] + 2*a[1]*a[7] - 2*a[13]*a[6]
             + a[5]*a[6] + a[6]**2 - l[16] - l[21] + l[22] - l[26] + l[27] + 2*l[28])
    f7 = c2*(-2*a[1]*a[14] + 2*a[1]*a[15] - a[1]*a[5] + a[12]**2 - a[12]*a[14]
             + a[12]*a[15] - a[12]*a[5] - 2*a[12]*a[6] + a[5]*a[6] - 2*l[15] - l[16]
             - l[21] + l[22] + 4*l[28])
    return ((-24 - 79*s - 68*s**2)/(3*s*(2*s + 1))
            + f1*(s**2 - 3*s + 16)/(2*(s - 4))
            - f2*3*s/(2*(s - 2))
            + f3*(-34*s**3 + 193*s**2 - 342*s + 160)/(4*(s - 4)*(s - 2))
            + f4*(-41*s**2 - 194*s + 64)/(32*(s - 4))
            + f5*(8*s**2 - 21*s - 8)/(2*(s - 4))
            + f6*(65*s**2 - 302*s + 64)/(32*(s - 4))
            + f7*(-3*s**2 - 4*s)/(2*(s - 4))
            + a[1]*(4*z1*(8 - 7*s)/(s**2*(s - 4))
                    + (-64*s**4 + 406*s**3 + 11*s**2 - 335*s - 120)/((s - 4)*(2*s + 1)**2))
            + a[6]*(2*z1*(8 - 7*s)/(s**2*(s - 4)) + z2*(-130 + 19*s + 8*s**2)/(s*(s - 4))
                    + (-32*s**4 - 110*s**3 + 639*s**2 + 696*s + 172)/((s - 4)*(2*s + 1)**2))
            + a[7]*4*z1*(7*s - 8)/(s**2*(s - 4))
            + a[9]*2*z2*(-8*s**2 - 19*s + 130)/(s*(s - 4)))


def gong_wang_a3(sqrt_s, m, mu):
    """The coefficient a3 of (alpha_s/pi) in sigma_NLO/sigma_LO in MadLoop's
    scheme (n_l = 3): K_1/6 + (2/3) ln 2 + 9 ln(mu/(2 m)) (literature.md C.4)."""
    sqrt_s, m, mu = mp.mpf(sqrt_s), mp.mpf(m), mp.mpf(mu)
    shat = sqrt_s**2/(4*m**2)
    return gong_wang_K1(shat)/6 + mp.mpf(2)/3*mp.log(2) + 9*mp.log(mu/(2*m))


def main():
    out = {}
    fails = []

    def check(name, value, ref, tol):
        dev = abs(value/ref - 1)
        ok = dev <= tol
        print('%-48s %s  ref %s  rel %.2e  %s' % (name, mp.nstr(value, 17), mp.nstr(ref, 12),
                                                   float(dev), 'ok' if ok else 'FAIL'))
        if not ok:
            fails.append(name)

    # Sang-Chen
    for sqrt_s, m, ref in ((10.58, 1.5, None), (10.6, 1.5, -2.568533), (10.6, 1.4, -2.404183)):
        r = 4*mp.mpf(m)**2/mp.mpf(sqrt_s)**2
        C = sang_chen_C(r)
        out['sang_chen_C(%s,%s)' % (sqrt_s, m)] = mp.nstr(C, 20)
        if ref is not None:
            check('Sang-Chen C, %s GeV, m %s (literature 7 digits)' % (sqrt_s, m),
                  C, mp.mpf(ref), 2e-6)
    r = 4*mp.mpf('1.5')**2/mp.mpf('10.58')**2
    C = sang_chen_C(r)
    out['ee_etac_a_c0'] = mp.nstr(2*C, 20)
    print('Sang-Chen C(10.58, 1.5) = %s, c0 = %s' % (mp.nstr(C, 20), mp.nstr(2*C, 20)))
    rs = mp.mpf('1e-8')
    check('Sang-Chen r -> 0 limit, eq. (33), r = 1e-8', sang_chen_C(rs), sang_chen_C_small_r(rs),
          1e-6)

    # Gong-Wang
    K1 = gong_wang_K1(mp.mpf('10.58')**2/(4*mp.mpf('1.5')**2))
    check('Gong-Wang K1/6 (literature eval., n_f = 4)', K1/6, mp.mpf('11.806107'), 1e-6)
    a3 = gong_wang_a3('10.58', '1.5', '3.0')
    check('Gong-Wang a3 (literature eval., n_l = 3)', a3, mp.mpf('12.268210'), 1e-6)
    check('Gong-Wang c0 = 2 a3 vs MadLoop QP', 2*a3, mp.mpf('24.536420973905'), 1e-10)
    out['ee_psi_etac_c0'] = mp.nstr(2*a3, 20)
    out['gong_wang_K1_over_6'] = mp.nstr(K1/6, 20)

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'values.json'), 'w') as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write('\n')
    print('ALL CHECKS PASSED' if not fails else 'FAILED: %s' % ', '.join(fails))
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
