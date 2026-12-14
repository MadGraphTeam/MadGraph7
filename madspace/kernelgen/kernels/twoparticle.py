"""Two-particle mappings, ported from the C++ kernels (formerly
src/kernels/twoparticle.hpp)."""

from ..dsl import (
    EPS,
    EPS2,
    PI,
    Float,
    SingleFloat,
    atan2,
    cos,
    fabs,
    kernel,
    log,
    max,
    min,
    sin,
    sqrt,
    tanh,
    where,
)
from .kinematics import (
    add_mom,
    boost,
    boost_two_body,
    esquare,
    lsquare,
    p1com_from_tabs_phi,
    phi_m1_m2_from_p1com,
    rotate,
    rotate_inverse,
)


def two_body_decay_values(r_phi, r_cos_theta, m0, m1, m2):
    phi = PI * (2.0 * r_phi - 1.0)
    cos_theta = 2.0 * r_cos_theta - 1.0
    m0_clip = max(m0, EPS)

    # this part is based on the mom2cx subroutine from HELAS
    # used in MG5 (aloha_functions.f)
    ed = (m1 - m2) * (m1 + m2) / m0_clip
    pp2 = ed * ed - 2.0 * (m1 * m1 + m2 * m2) + m0 * m0
    pp_open = 0.5 * where(m1 * m2 == 0.0, m0 - fabs(ed), sqrt(max(pp2, EPS)))
    e1_open = 0.5 * (m0 + ed)

    # Below threshold (m0 < m1 + m2) there is no phase space: substitute a massless
    # splitting to keep p1 physical (no NaNs in boost) and set det = 0. pp2 > 0 is
    # the threshold test; pp_open > 0 covers the massless shortcut going negative.
    is_open = (pp2 > 0.0) & (pp_open > 0.0)
    pp = where(is_open, pp_open, 0.5 * m0_clip)
    e1 = where(is_open, e1_open, 0.5 * m0_clip)
    sin_theta = sqrt((1.0 - cos_theta) * (1.0 + cos_theta))
    p1 = [
        max(e1, 0.0),
        pp * sin_theta * cos(phi),
        pp * sin_theta * sin(phi),
        pp * cos_theta,
    ]
    det = where(is_open, PI * pp_open / m0_clip, 0.0)
    return p1, det


def two_body_decay_inverse_values(p0, p1_com, p2):
    m0 = sqrt(max(EPS2, lsquare(p0)))
    m1 = sqrt(max(EPS2, lsquare(p1_com)))
    m2 = sqrt(max(EPS2, lsquare(p2)))
    pp1 = sqrt(max(EPS2, esquare(p1_com)))
    cos_theta = p1_com[3] / pp1
    phi = atan2(p1_com[2], p1_com[1])
    det_inv = PI * pp1 / max(m0, EPS)
    r_phi = (phi / PI + 1.0) / 2.0
    r_cos_theta = (cos_theta + 1.0) / 2.0
    det = 1.0 / det_inv
    return r_phi, r_cos_theta, m0, m1, m2, det


# The range of cos(theta) in a two-body decay generated in the partonic
# centre-of-mass frame that the cuts on the two products leave open. That frame
# differs from the lab by a boost along the beam with rapidity
# y = log(x1 / x2) / 2, so
#   * both products have the transverse momentum p sin(theta), and
#     p sin(theta) >= pt_min bounds |cos(theta)|,
#   * a product's lab rapidity is y + atanh(beta cos(theta)) (beta = p / E,
#     cos(theta) of the second product is minus that of the first), and
#     |rapidity| <= y_max bounds cos(theta) from both sides.
# A negative y_max stands for no bound. For the cuts these come from, y_max is
# a pseudorapidity cut, which bounds the rapidity because |y| <= |eta|. The
# returned interval can be empty (lower end above the upper one).
def com_cos_theta_window_values(m0, m1, m2, x1, x2, pt_min, y_max1, y_max2):
    # the momentum and energies of two_body_decay
    m0_clip = max(m0, EPS)
    ed = (m1 - m2) * (m1 + m2) / m0_clip
    pp2 = ed * ed - 2.0 * (m1 * m1 + m2 * m2) + m0 * m0
    pp = 0.5 * where(m1 * m2 == 0.0, m0 - fabs(ed), sqrt(max(pp2, EPS)))
    pp = max(pp, EPS)
    e1 = max(0.5 * (m0 + ed), pp)
    e2 = max(0.5 * (m0 - ed), pp)
    pt_ratio = pt_min / pp
    cos_pt = sqrt(max(1.0 - pt_ratio * pt_ratio, 0.0))
    cos_lo, cos_hi = -cos_pt, cos_pt
    y = 0.5 * log(x1 / x2)
    beta1, beta2 = pp / e1, pp / e2
    cos_lo = where(y_max1 >= 0.0, max(cos_lo, tanh(-y_max1 - y) / beta1), cos_lo)
    cos_hi = where(y_max1 >= 0.0, min(cos_hi, tanh(y_max1 - y) / beta1), cos_hi)
    cos_lo = where(y_max2 >= 0.0, max(cos_lo, tanh(y - y_max2) / beta2), cos_lo)
    cos_hi = where(y_max2 >= 0.0, min(cos_hi, tanh(y + y_max2) / beta2), cos_hi)
    return cos_lo, cos_hi


# Kernels


# Squeezes the cos(theta) random number of a two_body_decay_com into the range
# com_cos_theta_window leaves open. The Jacobian is the fraction of the
# cos(theta) range kept; it is zero when the cuts leave nothing.
@kernel
def com_cos_theta_window(
    r_cos_theta: Float, m0: Float, m1: Float, m2: Float, x1: Float, x2: Float, pt_min: SingleFloat, y_max1: SingleFloat,
    y_max2: SingleFloat,
) -> dict(r_out=Float, det=Float):  # fmt: skip
    lo, hi = com_cos_theta_window_values(m0, m1, m2, x1, x2, pt_min, y_max1, y_max2)
    width = max(hi - lo, 0.0)
    return 0.5 * (lo + 1.0) + 0.5 * width * r_cos_theta, 0.5 * width


@kernel
def com_cos_theta_window_inverse(
    r_out: Float,
    m0: Float,
    m1: Float,
    m2: Float,
    x1: Float,
    x2: Float,
    pt_min: SingleFloat,
    y_max1: SingleFloat,
    y_max2: SingleFloat,
) -> dict(r_cos_theta=Float, det=Float):
    lo, hi = com_cos_theta_window_values(m0, m1, m2, x1, x2, pt_min, y_max1, y_max2)
    width = max(hi - lo, EPS)
    return (r_out - 0.5 * (lo + 1.0)) / (0.5 * width), 2.0 / width


@kernel
def two_body_decay_com(
    r_phi: Float, r_cos_theta: Float, m0: Float, m1: Float, m2: Float
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    p1, det = two_body_decay_values(r_phi, r_cos_theta, m0, m1, m2)
    p2 = [max(m0 - p1[0], 0.0), -p1[1], -p1[2], -p1[3]]
    return p1, p2, det


@kernel
def two_body_decay_com_inverse(
    p1: Float[4], p2: Float[4]
) -> dict(r_phi=Float, r_cos_theta=Float, m0=Float, m1=Float, m2=Float, det=Float):
    return two_body_decay_inverse_values(add_mom(p1, p2), p1, p2)


@kernel
def two_body_decay(
    r_phi: Float, r_cos_theta: Float, m0: Float, m1: Float, m2: Float, p0: Float[4]
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    p1_com, det = two_body_decay_values(r_phi, r_cos_theta, m0, m1, m2)
    p1 = boost(p1_com, p0, 1.0)
    p2 = [max(p0[0] - p1[0], 0.0)] + [p0[i] - p1[i] for i in (1, 2, 3)]
    return p1, p2, det


@kernel
def two_body_decay_inverse(
    p1: Float[4], p2: Float[4]
) -> dict(
    r_phi=Float, r_cos_theta=Float, m0=Float, m1=Float, m2=Float, p0=Float[4], det=Float
):
    p0 = add_mom(p1, p2)
    p1_com = boost(p1, p0, -1.0)
    r_phi, r_cos_theta, m0, m1, m2, det = two_body_decay_inverse_values(p0, p1_com, p2)
    return r_phi, r_cos_theta, m0, m1, m2, p0, det


@kernel
def two_to_two_particle_scattering_com(
    r_phi: Float, pa: Float[4], pb: Float[4], t_abs: Float, m1: Float, m2: Float
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    p_tot = add_mom(pa, pb)
    s_tot = lsquare(p_tot)
    ma_2, mb_2 = lsquare(pa), lsquare(pb)
    phi = PI * (2.0 * r_phi - 1.0)
    p1_com, det = p1com_from_tabs_phi(pa, s_tot, phi, t_abs, m1, m2, ma_2, mb_2)
    p1 = rotate(p1_com, pa)
    p2 = [p_tot[i] - p1[i] for i in range(4)]
    return p1, p2, det


@kernel
def two_to_two_particle_scattering_com_inverse(
    p1: Float[4], p2: Float[4], pa: Float[4], pb: Float[4]
) -> dict(r_phi=Float, m1=Float, m2=Float, det=Float):
    p_tot = add_mom(pa, pb)
    s_tot = lsquare(p_tot)
    ma_2, mb_2 = lsquare(pa), lsquare(pb)
    p1_rot = rotate_inverse(p1, pa)
    phi, m1, m2, det = phi_m1_m2_from_p1com(p1_rot, p2, s_tot, ma_2, mb_2)
    return phi / PI / 2.0 + 0.5, m1, m2, det


@kernel
def two_to_two_particle_scattering(
    r_phi: Float, pa: Float[4], pb: Float[4], t_abs: Float, m1: Float, m2: Float
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    p_tot = add_mom(pa, pb)
    pa_com = boost(pa, p_tot, -1.0)
    s_tot = lsquare(p_tot)
    ma_2, mb_2 = lsquare(pa), lsquare(pb)
    phi = PI * (2.0 * r_phi - 1.0)
    p1_com, det = p1com_from_tabs_phi(pa_com, s_tot, phi, t_abs, m1, m2, ma_2, mb_2)
    p1_rot = rotate(p1_com, pa_com)
    # p1 and p2 back to back in the rest frame, the softer one boosted on its
    # mass shell and the other p_tot minus it; see boost_two_body.
    m_tot = sqrt(max(s_tot, EPS2))
    e2_com = 0.5 * (m_tot - (m1 - m2) * (m1 + m2) / m_tot)
    p2_rot = [max(e2_com, 0.0), -p1_rot[1], -p1_rot[2], -p1_rot[3]]
    p1, p2 = boost_two_body(p1_rot, m1 * m1, p2_rot, m2 * m2, p_tot, s_tot)
    return p1, p2, det


@kernel
def two_to_two_particle_scattering_inverse(
    p1: Float[4], p2: Float[4], pa: Float[4], pb: Float[4]
) -> dict(r_phi=Float, m1=Float, m2=Float, det=Float):
    p_tot = add_mom(pa, pb)
    p1_com = boost(p1, p_tot, -1.0)
    pa_com = boost(pa, p_tot, -1.0)
    p1_rot = rotate_inverse(p1_com, pa_com)
    s_tot = lsquare(p_tot)
    ma_2, mb_2 = lsquare(pa), lsquare(pb)
    phi, m1, m2, det = phi_m1_m2_from_p1com(p1_rot, p2, s_tot, ma_2, mb_2)
    return phi / PI / 2.0 + 0.5, m1, m2, det


@kernel
def double_t_scattering(
    r_phi: Float, pa: Float[4], pb: Float[4], t1_abs: Float, t2_abs: Float, m1: Float
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    # pa + pb -> p1 + p2 with |t1| = -(pa-p1)^2, |t2| = -(pb-p1)^2, phi.
    # Assumes pa, pb massless. m1 fixed; m2 derived.
    #
    # Canonical frame: (pa+pb) rest frame, with pa along +z. The formulas:
    #   E1   = (t1_abs + t2_abs + 2 m1^2) / (2 sqrt(s))
    #   pz1  = (t2_abs - t1_abs)          / (2 sqrt(s))
    #   pt^2 = (t1_abs t2_abs + (t1_abs + t2_abs) m1^2 + m1^4 - s m1^2) / s
    # Then rotate so canonical-z aligns with pa_com, boost back to lab.
    p_tot = add_mom(pa, pb)
    pa_com = boost(pa, p_tot, -1.0)
    s = lsquare(p_tot)
    sqrts = sqrt(max(s, EPS2))
    m1_2 = m1 * m1
    e1 = (t1_abs + t2_abs + 2.0 * m1_2) / (2.0 * sqrts)
    pz1 = (t2_abs - t1_abs) / (2.0 * sqrts)
    pt2_raw = (t1_abs * t2_abs + (t1_abs + t2_abs) * m1_2 + m1_2 * m1_2 - s * m1_2) / s
    pt = sqrt(max(pt2_raw, 0.0))
    phi = PI * (2.0 * r_phi - 1.0)
    p1_canon = [e1, pt * cos(phi), pt * sin(phi), pz1]
    p1 = boost(rotate(p1_canon, pa_com), p_tot, 1.0)
    p2 = [p_tot[i] - p1[i] for i in range(4)]
    return p1, p2, PI / (2.0 * max(s, EPS))


@kernel
def double_t_scattering_inverse(
    p1: Float[4], p2: Float[4], pa: Float[4], pb: Float[4]
) -> dict(r_phi=Float, det=Float):
    p_tot = add_mom(pa, pb)
    pa_com = boost(pa, p_tot, -1.0)
    p1_com = boost(p1, p_tot, -1.0)
    p1_canon = rotate_inverse(p1_com, pa_com)
    phi = atan2(p1_canon[2], p1_canon[1])
    s = lsquare(p_tot)
    return phi / PI / 2.0 + 0.5, 2.0 * max(s, EPS) / PI
