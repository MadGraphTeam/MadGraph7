"""Vectorised per-map soft-angular factor for 2 -> (colour singlet) + 1 parton Borns.

Portable, numpy only. One call = one native MC map b, i.e. one
compute_MC_subt_term call (one S fold or one H history): its own projected
Born B_b and its real gluon k_b, both in the CM frame of B_b. Massless legs,
y = cos(gluon, leg) in that frame, strict soft limit with g^2 B / omega^2 removed:

  F_a (incoming)      = C_a * 2/(1 - y_a)
  F_q (final quark)   = C_F * 2/(1 - y_q)
  F_g (final gluon)   = C_A * 2/(1 - y_g) * (1 + y_g)/(1 + y_g + r (1 - y_g)),
                        r = (Q_B - p_g)^2 / s   (PYTHIA8 global-recoil weight)
  E_LCF               = sum over the two LC dipoles (gluon leg, each quark leg)
                        of C_end,i w_i + C_end,j w_j, C_end = C_F (quark), C_A/2 (gluon)
  rho                 = E_LCF / sum_legs F

rho is a ratio of per-leg formulae: no multiplicity factor enters. If rho is
built from native kernels instead it is sym * E_LCF / sum_b M_b with sym = 1/2
for identical-gluon reals (u u~ -> l l g g), otherwise wrong by a factor 2.

Gate (bounded analogue of ../angular.f) with one resolution for all legs:

  Q   = pT of the Born jet of B_b (relative to the beam; the Born CM differs
        from the lab by a z boost only)
  x   = min(kT_beam, Durham(k, Born jet)) / Q,  Durham = min(|k|, |p_j|) sqrt(2 (1 - cos))
  h   = x^2/(x^2 + c^2) * (1 - exp(-lam alpha_s(Q) (C_a + C_b)/pi ln^2 x))
  f   = 1 - h (1 - clip(rho, 0, 1)),   f = 1 outside 0 < x < 1 or off support.

alpha_s: one loop, nf = 5, alpha_s(mZ) = 0.118. lam = inf drops the radiator.
"""
import numpy as np

CF, CA = 4.0 / 3.0, 3.0
MZ = 91.1876
# status of a call
EVAL, QUARK, UNSUP = 0, 1, 2
STATUS = ('evaluated', 'quark_emission', 'unsupported_born')


def casimir(col):
    """C_A for a gluon (8), C_F for a quark (+-3), 0 otherwise."""
    col = np.asarray(col)
    return np.where(col == 8, CA, np.where(np.abs(col) == 3, CF, 0.))


def mdot(a, b):
    return a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1] - a[..., 2] * b[..., 2] - a[..., 3] * b[..., 3]


def born_colours(ptype, ifks, ijet):
    """Colour representation (1, +-3, 8) of the Born legs 1, 2 and the jet.

    ptype: (n, nexternal) real-leg PARTICLE_TYPE_D of the map; ifks, ijet 1-based.
    For gluon emission the remaining legs keep their colour (Born leg l is real
    leg l for l < i_fks, l + 1 otherwise)."""
    n = len(ifks)
    rows = np.arange(n)
    real = lambda l: np.where(l >= ifks, l + 1, l)
    jet = np.where(ijet > 0, ijet, 1)
    return ptype[rows, 0], ptype[rows, 1], ptype[rows, real(jet) - 1]


def soft_ratio(sq, k, pj, e1, pz1, cols):
    """Return rho, sum F, E_LCF, support mask for every call (vectorised).

    sq: Born sqrt(s); k (n,4) gluon in Born CM; pj (n,4) Born jet; beam 1 is
    (e1, 0, 0, pz1), beam 2 its mirror; cols: colours (c1, c2, cj)."""
    c1, c2, cj = (np.asarray(c) for c in cols)
    n = len(sq)
    p1 = np.column_stack([e1, np.zeros(n), np.zeros(n), pz1])
    p2 = np.column_stack([e1, np.zeros(n), np.zeros(n), -pz1])
    om = k[:, 0]
    kh = k / om[:, None]                                  # omega = 1
    legs = (p1, p2, pj)
    cs = (c1, c2, cj)
    col = np.column_stack(cs)
    ngl = (col == 8).sum(1)
    nq = (np.abs(col) == 3).sum(1)
    ok = (ngl == 1) & (nq == 2)
    pk = np.column_stack([mdot(p, kh) for p in legs])     # E (1 - y) for massless legs
    E = np.column_stack([p[:, 0] for p in legs])
    ok &= np.all(pk > 0, axis=1) & np.all(E > 0, axis=1)
    pkp = np.where(ok[:, None], pk, 1.)
    u = pkp / E                                           # 1 - y
    cas = casimir(col)
    endc = np.where(col == 8, CA / 2, np.where(np.abs(col) == 3, CF, 0.))
    F = cas * 2.0 / u                                      # incoming and massless final quark
    s = sq ** 2
    Q = np.column_stack([sq, np.zeros(n), np.zeros(n), np.zeros(n)])
    rec = Q - pj
    r = mdot(rec, rec) / s
    yj = 1.0 - u[:, 2]
    gfac = (1.0 + yj) / (1.0 + yj + r * (1.0 - yj))
    F[:, 2] = np.where(cj == 8, F[:, 2] * gfac, F[:, 2])
    sumF = F.sum(1)
    # leading-colour dipoles: the gluon leg with each quark leg (single flow)
    g = np.argmax(col == 8, axis=1)
    elcf = np.zeros(n)
    P = np.stack(legs, 1)                                 # (n, 3, 4)
    rows = np.arange(n)
    for qslot in range(3):
        use = ok & (g != qslot)
        pi, pjq = P[rows, g], P[rows, qslot]
        pik, pjk = pkp[rows, g], pkp[rows, qslot]
        pij = mdot(pi, pjq)
        wi = 2 * pij / (pik * (pik + pjk))
        wj = 2 * pij / (pjk * (pik + pjk))
        elcf += np.where(use, endc[rows, g] * wi + endc[rows, qslot] * wj, 0.)
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = np.where(ok, elcf / np.where(ok, sumF, 1.), 1.)
    ok &= np.isfinite(rho) & (sumF > 0)
    rho = np.where(ok, rho, 1.)
    return rho, sumF, elcf, ok


def resolution(k, pj):
    """min(beam pT, Durham distance to the Born jet) of the gluon, in the Born CM."""
    bpt = np.hypot(k[:, 1], k[:, 2])
    nk = np.linalg.norm(k[:, 1:], axis=1)
    nj = np.linalg.norm(pj[:, 1:], axis=1)
    cos = np.einsum('ij,ij->i', k[:, 1:], pj[:, 1:]) / np.maximum(nk * nj, 1e-300)
    dur = np.minimum(nk, nj) * np.sqrt(np.maximum(0., 2 * (1 - cos)))
    return np.minimum(bpt, dur)


def alpha_s(mu):
    """One-loop, nf = 5, alpha_s(mZ) = 0.118 (as ../run_soft_response.gated_factor)."""
    return .118 / (1 + .118 * 23 / (6 * np.pi) * np.log(mu / MZ))


def gate_factor(rho, x, colour, ptj, use, c, lam=1.0):
    """Bounded multiplicative factor f in (0, 1] on M_b; 1 where not used."""
    if not (np.isfinite(c) and c > 0 and lam >= 0):
        raise ValueError('invalid gate parameters')
    act = use & (x > 0) & (x < 1)
    xs = np.where(act, x, .5)
    rad = alpha_s(np.where(act, ptj, MZ)) * colour / np.pi * np.log(xs) ** 2
    h = xs ** 2 / (xs ** 2 + c ** 2) * (-np.expm1(-lam * rad))
    f = np.where(act, 1 - h * (1 - np.clip(rho, 0., 1.)), 1.)
    if not (np.all(np.isfinite(f)) and np.all((f > 0) & (f <= 1))):
        raise ValueError('invalid gated factor')
    return f
