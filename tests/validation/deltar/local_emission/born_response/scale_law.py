"""Python mirror of the MC@NLO-Delta S-event start-scale law used by
br_inject.cc (scale_module.f90 compute_shower_scale_nbody for PYTHIA8 scalar
S scales, and mcatnlo_delta_scales.f90 pythia8_starting_scales)."""
import numpy as np

FRAC_LOW, FRAC_UPP, SCALE_MC_LOW, SCALE_MC_DELTA, SCALE_MC_CUT = 0.1, 1.0, 0.0, 3.0, 3.0


def scale_bounds(ref, sqrt_s=13000., ssf=1.0):
    """(smin, smax) of the damped hard-scale distribution (get_scaleminmax)."""
    ref = np.asarray(ref, float)
    smin = np.maximum(ssf * FRAC_LOW * ref, SCALE_MC_LOW)
    smax = np.maximum(ssf * FRAC_UPP * ref, smin + SCALE_MC_DELTA)
    smax = np.minimum(smax, sqrt_s)
    smin = np.minimum(smin, smax)
    smin = np.maximum(smin, SCALE_MC_CUT)
    smax = np.maximum(smax, smin + SCALE_MC_DELTA)
    return smin, smax


def damping_inv(u):
    """r(u) = sqrt(u)/(sqrt(u)+sqrt(1-u)), the inverse of emscafun(x, 1)."""
    u = np.asarray(u, float)
    return np.sqrt(u) / (np.sqrt(u) + np.sqrt(1. - u))


def emscafun(x):
    x = np.asarray(x, float)
    return x * x / (x * x + (1. - x) ** 2)


def native_scale(u, smin, smax):
    return smin + damping_inv(u) * (smax - smin)


def damping_survival(t, smin, smax):
    """P(Q(u) > t) for uniform u: 1 - emscafun(x), x = (t-smin)/(smax-smin) in [0,1]."""
    x = np.clip((np.asarray(t, float) - smin) / (smax - smin), 0., 1.)
    return 1. - emscafun(x)


def recover_u(q, smin, smax):
    """u that reproduces a start scale q (inverse of native_scale)."""
    return emscafun((np.asarray(q, float) - smin) / (smax - smin))


def dipole_cap(p_i, p_j, m_i, m_j):
    """Pythia FSR dipole bound 0.5 sqrt((m_ij - m_j)^2 - m_i^2), m_ij = |p_i+p_j|,
    momenta (px, py, pz, E); m_i, m_j are on-shell (MG) masses."""
    t = np.asarray(p_i, float) + np.asarray(p_j, float)
    mdip = np.sqrt(max(0., t[3] ** 2 - t[0] ** 2 - t[1] ** 2 - t[2] ** 2))
    return 0.5 * np.sqrt(max(0., (mdip - m_j - m_i) * (mdip - m_j + m_i)))


# ---------------------------------------------------------------------------
# Non-uniform start-scale laws. The S events of ordinary MC@NLO-Delta do not
# carry a uniform damping variate u: fks_singular.f pick_S_scale_owner picks
# the FKS sector whose (independent) scale draw the S event carries with
# probability proportional to |its non-Born S weight|, which depends on that
# sector's u. The resulting density p(u) is lambda independent. It is
# represented by a Legendre series p(u) = 1 + sum_k c_k P_k(2u - 1).

def legendre_coefficients(u, w, kmax=4):
    """c_k = (2k+1) E_w[P_k(2u-1)] and their standard errors (event = unit)."""
    from numpy.polynomial import legendre as L
    u, w = np.asarray(u, float), np.asarray(w, float)
    z = 2. * u - 1.
    c, e = [], []
    for k in range(1, kmax + 1):
        pk = L.legval(z, [0] * k + [1])
        y = (2 * k + 1) * pk * w
        n = len(w)
        mean = y.sum() / w.sum()
        # ratio estimator error
        r = (y - mean * w) / (w.sum() / n)
        c.append(mean)
        e.append(np.sqrt((r ** 2).sum()) / n)
    return np.array(c), np.array(e)


def law_survival_u(v, coef):
    """P(u > v) for p(u) = 1 + sum_k c_k P_k(2u-1)."""
    from numpy.polynomial import legendre as L
    v = np.clip(np.asarray(v, float), 0., 1.)
    z = 2. * v - 1.
    s = 1. - v
    for k, ck in enumerate(coef, start=1):
        pkp = L.legval(z, [0] * (k + 1) + [1])
        pkm = L.legval(z, [0] * (k - 1) + [1])
        s = s - ck * (pkp - pkm) / (2. * (2 * k + 1))
    return s


def damping_survival_law(t, smin, smax, coef):
    """P(Q > t) when u has the Legendre density coef (uniform if coef is empty)."""
    x = np.clip((np.asarray(t, float) - smin) / (smax - smin), 0., 1.)
    return law_survival_u(emscafun(x), coef)
