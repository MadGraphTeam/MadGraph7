"""Three-particle mappings, ported from the C++ kernels (formerly
src/kernels/threeparticle.hpp)."""

from ..dsl import (
    EPS,
    EPS2,
    PI,
    Float,
    Int,
    SingleFloat,
    atan2,
    cos,
    expm1,
    fabs,
    iconst,
    kernel,
    log,
    log1p,
    max,
    min,
    pow,
    sin,
    sqrt,
    where,
)
from .kinematics import (
    boost,
    boost_two_body,
    esquare,
    kaellen,
    lsquare,
    p1com_from_tabs_cs,
    p1com_from_tabs_phi,
    rotate_two_ref,
    rotate_two_ref_inverse,
)

# Helper functions


def three_body_decay_values(r_e1, r_e2, r_phi, r_cos_theta, r_beta, m0, m1, m2, m3):
    # this is based on section G.3 in
    # https://inspirehep.net/literature/1784296

    # define angles and determinants
    phi = PI * (2.0 * r_phi - 1.0)
    cos_theta = 2.0 * r_cos_theta - 1.0
    beta = PI * (2.0 * r_beta - 1.0)
    det_omega = 8 * PI * PI

    # Define mass squares
    m1sq = m1 * m1
    m2sq = m2 * m2
    m3sq = m3 * m3

    # define energy E1
    E1_max = m0 / 2 + (m1sq - (m2 + m3) * (m2 + m3)) / (2 * m0)
    E1 = m1 + (E1_max - m1) * r_e1
    det_E1 = E1_max - m1

    # get boundaries
    Delta = 2 * m0 * (m0 / 2 - E1) + m1sq
    Delta23 = m2sq - m3sq
    dE2 = (E1 * E1 - m1sq) * ((Delta + Delta23) * (Delta + Delta23) - 4 * m2sq * Delta)
    E2a = 1 / (2 * Delta) * ((m0 - E1) * (Delta + Delta23) - sqrt(dE2))
    E2b = 1 / (2 * Delta) * ((m0 - E1) * (Delta + Delta23) + sqrt(dE2))
    E2_min = min(E2a, E2b)
    E2_max = max(E2a, E2b)
    E2 = E2_min + (E2_max - E2_min) * r_e2
    det_E2 = E2_max - E2_min

    # calculate abs momentas
    pp1s = E1 * E1 - m1sq
    pp1 = where(m1sq == 0, E1, sqrt(max(pp1s, EPS)))
    pp2s = E2 * E2 - m2sq
    pp2 = where(m2sq == 0, E2, sqrt(max(pp2s, EPS)))

    # calculate cosalpha
    num_alpha_1 = 2 * m0 * (m0 / 2 - E1 - E2)
    num_alpha_2 = m1sq + m2sq + 2 * E1 * E2 - m3sq
    denom_alpha = 2 * pp1 * pp2
    cos_alpha = (num_alpha_1 + num_alpha_2) / denom_alpha

    # build momenta p1
    sin_theta = sqrt((1.0 - cos_theta) * (1 + cos_theta))
    p1 = [
        max(E1, 0.0),
        pp1 * sin_theta * cos(phi),
        pp1 * sin_theta * sin(phi),
        pp1 * cos_theta,
    ]

    # build momenta p2
    sin_alpha = sqrt((1.0 - cos_alpha) * (1 + cos_alpha))
    p2 = [
        max(E2, 0.0),
        pp2
        * (
            sin_alpha * cos(beta) * cos_theta * cos(phi)
            + cos_alpha * sin_theta * cos(phi)
            - sin_alpha * sin(beta) * sin(phi)
        ),
        pp2
        * (
            sin_alpha * sin(beta) * cos(phi)
            + sin_alpha * cos(beta) * cos_theta * sin(phi)
            + cos_alpha * sin_theta * sin(phi)
        ),
        pp2 * (cos_alpha * cos_theta - sin_alpha * cos(beta) * sin_theta),
    ]

    det = det_omega * det_E2 * det_E1 / 8
    return p1, p2, det


def three_body_decay_inverse_values(p1, p2, p3):
    # this is based on section G.3 in
    # https://inspirehep.net/literature/1784296

    # Define total momentum
    p0 = [p1[i] + p2[i] + p3[i] for i in range(4)]
    m0 = sqrt(max(EPS2, lsquare(p0)))
    m1 = sqrt(max(EPS2, lsquare(p1)))
    m2 = sqrt(max(EPS2, lsquare(p2)))
    m3 = sqrt(max(EPS2, lsquare(p3)))

    # Define mass squares
    m1sq = m1 * m1
    m2sq = m2 * m2
    m3sq = m3 * m3

    # define energy E1
    E1_max = m0 / 2 + (m1sq - (m2 + m3) * (m2 + m3)) / (2 * m0)
    E1 = p1[0]
    r_e1 = (p1[0] - m1) / (E1_max - m1)
    det_E1 = E1_max - m1

    # get boundaries
    Delta = 2 * m0 * (m0 / 2 - E1) + m1sq
    Delta23 = m2sq - m3sq
    dE2 = (E1 * E1 - m1sq) * ((Delta + Delta23) * (Delta + Delta23) - 4 * m2sq * Delta)
    E2a = 1 / (2 * Delta) * ((m0 - E1) * (Delta + Delta23) - sqrt(dE2))
    E2b = 1 / (2 * Delta) * ((m0 - E1) * (Delta + Delta23) + sqrt(dE2))
    E2_min = min(E2a, E2b)
    E2_max = max(E2a, E2b)
    E2 = p2[0]
    r_e2 = (p2[0] - E2_min) / (E2_max - E2_min)
    det_E2 = E2_max - E2_min

    # calculate abs momentas
    pp1s = E1 * E1 - m1sq
    pp1 = where(m1sq == 0, E1, sqrt(max(pp1s, EPS)))
    pp2s = E2 * E2 - m2sq
    pp2 = where(m2sq == 0, E2, sqrt(max(pp2s, EPS)))

    # calculate cosalpha
    num_alpha_1 = 2 * m0 * (m0 / 2 - E1 - E2)
    num_alpha_2 = m1sq + m2sq + 2 * E1 * E2 - m3sq
    denom_alpha = 2 * pp1 * pp2
    cos_alpha = (num_alpha_1 + num_alpha_2) / denom_alpha

    # calculate angles and determinants
    phi = atan2(p1[2], p1[1])
    cos_theta = p1[3] / pp1
    sin_theta = sqrt((1.0 - cos_theta) * (1 + cos_theta))

    r_phi = (phi / PI + 1.0) / 2.0
    r_cos_theta = (cos_theta + 1.0) / 2.0

    # calculate beta angle
    A = (cos_alpha * cos_theta - p2[3] / pp2) / sin_theta
    B = -p2[1] / pp2 * sin(phi) + p2[2] / pp2 * cos(phi)
    beta = atan2(B, A)

    r_beta = (beta / PI + 1.0) / 2.0
    det_omega = 8 * PI * PI

    det = det_omega * det_E1 * det_E2 / 8.0
    return r_e1, r_e2, r_phi, r_cos_theta, r_beta, m0, m1, m2, m3, 1.0 / det


# Width given to an empty s23 range, relative to s23, since an absolute EPS can be
# below one ulp of s23.
def s23_min_width(s):
    return max(EPS, 1e-10 * fabs(s))


def s23_min_max_values(pa, p3, p_12, s12, t1_abs, m1, m2):
    # Range of s23 = (p_12 + p3 - p1)^2 as p1 turns about pa at fixed s12 and t1.
    # In the p_12 rest frame, with z along pa and p3 in the phi = 0 half-plane
    # (the frame of rotate_two_ref),
    #   s23 = m0^2 + m1^2 - 2 [(sqrt(s12) + E3) E1 - p3_z p1_z]
    #         + 2 p3_x p1_t cos(phi),
    # so the range has width 4 p3_x p1_t. Every factor of the width is read off
    # momenta, which keeps its relative precision when a particle is soft.
    p_tot = [p_12[i] + p3[i] for i in range(4)]
    m0_2 = lsquare(p_tot)
    ma_2 = lsquare(pa)
    pa_com = boost(pa, p_12, -1.0)
    p3_com = boost(p3, p_12, -1.0)

    # p1 at phi = 0: energy, momentum along pa (p1_z) and across it (p1_t >= 0)
    p1_com, _ = p1com_from_tabs_phi(pa_com, s12, 0.0, t1_abs, m1, m2, ma_2, 0.0)

    # p3 along pa (p3_z) and across it (p3_x >= 0)
    pa_mag = sqrt(max(esquare(pa_com), EPS2))
    p3_z = (
        p3_com[1] * pa_com[1] + p3_com[2] * pa_com[2] + p3_com[3] * pa_com[3]
    ) / pa_mag
    cross_x = p3_com[2] * pa_com[3] - p3_com[3] * pa_com[2]
    cross_y = p3_com[3] * pa_com[1] - p3_com[1] * pa_com[3]
    cross_z = p3_com[1] * pa_com[2] - p3_com[2] * pa_com[1]
    p3_x = sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z) / pa_mag

    center = (
        m0_2
        + m1 * m1
        - 2.0 * ((sqrt(max(s12, 0.0)) + p3_com[0]) * p1_com[0] - p3_z * p1_com[3])
    )
    half_width = 2.0 * p3_x * p1_com[1]
    return center - half_width, center + half_width


# The range as handed to the s23 sampling. It is empty when p1 or p3 is along
# pa (t1 at an end of its range, or a collinear or vanishing p3): the azimuth
# is then undefined and the weight zero. A small width there keeps the
# sampling and its inverse finite; the Jacobian of the scattering kernel keeps
# using the true width and stays zero.
def s23_sampling_range(range_):
    lo, hi = range_
    return lo, where(hi - lo > s23_min_width(lo), hi, lo + s23_min_width(lo))


# Kernels


@kernel
def three_body_decay_com(
    r_e1: Float,
    r_e2: Float,
    r_phi: Float,
    r_cos_theta: Float,
    r_beta: Float,
    m0: Float,
    m1: Float,
    m2: Float,
    m3: Float,
) -> dict(p1=Float[4], p2=Float[4], p3=Float[4], det=Float):
    p1, p2, det = three_body_decay_values(
        r_e1, r_e2, r_phi, r_cos_theta, r_beta, m0, m1, m2, m3
    )
    e3 = m0 - p1[0] - p2[0]
    p3 = [max(e3, 0.0), -p1[1] - p2[1], -p1[2] - p2[2], -p1[3] - p2[3]]
    return p1, p2, p3, det


@kernel
def three_body_decay_com_inverse(p1: Float[4], p2: Float[4], p3: Float[4]) -> dict(
    r_e1=Float, r_e2=Float, r_phi=Float, r_cos_theta=Float, r_beta=Float, m0=Float, m1=Float, m2=Float, m3=Float, det=Float
):  # fmt: skip
    return three_body_decay_inverse_values(p1, p2, p3)


@kernel
def three_body_decay(
    r_e1: Float,
    r_e2: Float,
    r_phi: Float,
    r_cos_theta: Float,
    r_beta: Float,
    m0: Float,
    m1: Float,
    m2: Float,
    m3: Float,
    p0: Float[4],
) -> dict(p1=Float[4], p2=Float[4], p3=Float[4], det=Float):
    p1_tmp, p2_tmp, det = three_body_decay_values(
        r_e1, r_e2, r_phi, r_cos_theta, r_beta, m0, m1, m2, m3
    )
    p1 = boost(p1_tmp, p0, 1.0)
    p2 = boost(p2_tmp, p0, 1.0)
    e3 = p0[0] - p1[0] - p2[0]
    p3 = [
        max(e3, 0.0),
        p0[1] - p1[1] - p2[1],
        p0[2] - p1[2] - p2[2],
        p0[3] - p1[3] - p2[3],
    ]
    return p1, p2, p3, det


@kernel
def three_body_decay_inverse(p1: Float[4], p2: Float[4], p3: Float[4]) -> dict(
    r_e1=Float, r_e2=Float, r_phi=Float, r_cos_theta=Float, r_beta=Float, m0=Float, m1=Float, m2=Float, m3=Float,
    p0=Float[4], det=Float,
):  # fmt: skip
    # Define total momentum
    ptot = [p1[i] + p2[i] + p3[i] for i in range(4)]
    p1_com = boost(p1, ptot, -1.0)
    p2_com = boost(p2, ptot, -1.0)
    p3_com = boost(p3, ptot, -1.0)
    out = three_body_decay_inverse_values(p1_com, p2_com, p3_com)
    return (*out[:9], ptot, out[9])


# Kernels for 2->3 scattering


@kernel
def s23_min_max(
    pa: Float[4], p12: Float[4], p3: Float[4], t1_abs: Float, m1: Float, m2: Float
) -> dict(s23_min=Float, s23_max=Float):
    # this function is based on the sminmax subroutine from Rikkert
    # expects t1_abs (positive t invariant) as input
    return s23_sampling_range(
        s23_min_max_values(pa, p3, p12, lsquare(p12), t1_abs, m1, m2)
    )


@kernel
def s23_value_and_min_max(
    pa: Float[4], p3: Float[4], t1_abs: Float, p1: Float[4], p2: Float[4]
) -> dict(s_23=Float, s23_min=Float, s23_max=Float):
    # this function is based on the sminmax subroutine from Rikkert
    # expects t1_abs (positive t invariant) as input
    p_12 = [p1[i] + p2[i] for i in range(4)]
    p_23 = [p2[i] + p3[i] for i in range(4)]
    m1 = sqrt(max(lsquare(p1), 0.0))
    m2 = sqrt(max(lsquare(p2), 0.0))

    s23_min, s23_max = s23_sampling_range(
        s23_min_max_values(pa, p3, p_12, lsquare(p_12), t1_abs, m1, m2)
    )
    return lsquare(p_23), s23_min, s23_max


# AmpliCol block-B s-channel ETmin refinement (gen23 lines 745-762). Tightens
# the sampled s-channel mass s23 = (peeled + im1)^2 using the recoil's ETmin
# floor (upper bound, smax) and the peeled particle's ETmin + dR cut (lower
# bound, smin -- only for a massless peeled particle).
def s23_etmin_clamp(
    smn, smx, piir, pim1, pib, m1_2, m2_2, m3_2, t1_abs, etmin_1, etmin_2, drcut
):
    active = (etmin_2 > EPS) | (etmin_1 > EPS)
    # Block B works in the frame where pz(im1)=0 (z-boost by the IM1 rapidity),
    # with im1 rotated onto +x. mT(im1)=sqrt(E^2-pz^2)=sqrt(m3^2+pt(p3)^2).
    Eim1 = pim1[0]
    pzim1 = pim1[3]
    mT_im1 = sqrt(max(Eim1 * Eim1 - pzim1 * pzim1, EPS))
    # Boost p_12 (=piir, the i+ir system) and pa (=pib) into that frame; im1's
    # own energy there is mT(im1) and its x-momentum is pt(p3).
    piir_0 = (piir[0] * Eim1 - piir[3] * pzim1) / mT_im1
    pim1_0 = mT_im1
    pim1_1 = sqrt(pim1[1] * pim1[1] + pim1[2] * pim1[2])
    pib_0 = max((pib[0] * Eim1 - pib[3] * pzim1) / mT_im1, EPS)
    # Block-B recoil ET floor (t-dependent): invm(ir)-invm(ir+ib) = m1_2 + t1_abs.
    denom = max(m1_2 + t1_abs, EPS)
    etminir_b = max(etmin_1, pib_0 * etmin_1 * etmin_1 / denom + denom / (4.0 * pib_0))
    # smax: the recoil's ETmin caps the s-channel mass from above.
    e_eff = piir_0 - etminir_b
    disc = e_eff * e_eff - m2_2
    smax_b = m2_2 + m3_2 + 2.0 * e_eff * pim1_0 + 2.0 * sqrt(max(disc, 0.0)) * pim1_1
    smax_ok = active & (e_eff > 0.0) & (disc > 0.0) & (smax_b > smn)
    smx_new = where(smax_ok, min(smx, smax_b), smx)
    # smin: a massless peeled particle needs ET -> minimum s-channel mass. Masslessness
    # is judged relative to the energy scale, as m2_2 read off momenta is only ~1e-16
    # E^2.
    smin_b = 2.0 * etmin_2 * (pim1_0 - pim1_1 * cos(drcut))
    massless_2 = m2_2 < 1e-10 * piir_0 * piir_0
    smin_ok = active & massless_2 & (smin_b > smn) & (smin_b < smx_new)
    smn_new = where(smin_ok, max(smn, smin_b), smn)
    smx_new = where(smx_new > smn_new, smx_new, smn_new + s23_min_width(smn_new))
    return smn_new, smx_new


# Clamp the s23 range against the lower bound s23_min_cut (minimum mass^2 of the
# (2,3) system implied by the pt / m_inv_min / dR cuts, gen23's invm_min) and
# the ETmin refinement of s23_etmin_clamp.
@kernel
def s23_min_max_cut(
    pa: Float[4],
    p12: Float[4],
    p3: Float[4],
    t1_abs: Float,
    m1: Float,
    m2: Float,
    etmin_1: Float,
    etmin_2: Float,
    drcut: Float,
    s23_min_cut: Float,
) -> dict(s23_min=Float, s23_max=Float):
    m3_2 = lsquare(p3)
    m1_2 = m1 * m1
    m2_2 = m2 * m2

    smn, smx = s23_sampling_range(
        s23_min_max_values(pa, p3, p12, lsquare(p12), t1_abs, m1, m2)
    )

    smn = where(s23_min_cut > 0.0, max(smn, s23_min_cut), smn)
    smx = where(smx > smn, smx, smn + s23_min_width(smn))

    # Block-B ETmin refinement: piir = p_12 (recoil system), pim1 = p3, pib = pa.
    return s23_etmin_clamp(
        smn, smx, p12, p3, pa, m1_2, m2_2, m3_2, t1_abs, etmin_1, etmin_2, drcut
    )


@kernel
def s23_value_and_min_max_cut(
    pa: Float[4],
    p3: Float[4],
    t1_abs: Float,
    p1: Float[4],
    p2: Float[4],
    etmin_1: Float,
    etmin_2: Float,
    drcut: Float,
    s23_min_cut: Float,
) -> dict(s_23=Float, s23_min=Float, s23_max=Float):
    p_12 = [p1[i] + p2[i] for i in range(4)]
    p_23 = [p2[i] + p3[i] for i in range(4)]
    m3_2 = lsquare(p3)
    m1_2 = lsquare(p1)
    m2_2 = lsquare(p2)

    smn, smx = s23_sampling_range(
        s23_min_max_values(
            pa,
            p3,
            p_12,
            lsquare(p_12),
            t1_abs,
            sqrt(max(m1_2, 0.0)),
            sqrt(max(m2_2, 0.0)),
        )
    )

    smn = where(s23_min_cut > 0.0, max(smn, s23_min_cut), smn)
    smx = where(smx > smn, smx, smn + s23_min_width(smn))

    # Block-B ETmin refinement (must mirror the forward kernel exactly so the
    # sampled s23 range is identical and the round-trip stays invertible).
    s23_min, s23_max = s23_etmin_clamp(
        smn, smx, p_12, p3, pa, m1_2, m2_2, m3_2, t1_abs, etmin_1, etmin_2, drcut
    )
    return lsquare(p_23), s23_min, s23_max


# Arcsine map of the s23 sampling variable.
#
# At fixed s12, t1 and t2, s23 is linear in cos(phi) on its physical range
# [s_phys_min, s_phys_max] and the 2->3 measure is flat in phi. A sampling density
# that stays finite at the edges of that range thus leaves an integrable
# 1/|sin(phi)| in the weight with a log-divergent variance. With
#   u = (s23 - s_phys_min) / (s_phys_max - s_phys_min) = cos^2(phi / 2),
# the map is flat in theta = (pi - phi) / 2 on the part [theta_a, theta_b] of [0, pi/2]
# covered by the sampling range [s_min, s_max], and gives the position x in [0, 1]:
#   x = (sin^2 theta - sin^2 theta_a) / (sin^2 theta_b - sin^2 theta_a),
#   theta = theta_a + (theta_b - theta_a) r.
# dx/dr vanishes like |sin(phi)| at a physical edge, which cancels the 1/|sin(phi)|
# (not at an edge set by a cut). Differences of sin^2 are written as
# sin(B - A) sin(B + A) to keep relative precision. This function returns
# theta_a and theta_b; kernel_s23_arcsine_sample applies the map.
def s23_arcsine_angles(s_min, s_max, s_phys_min, s_phys_max):
    width = s_phys_max - s_phys_min
    width_safe = where(width > 0.0, width, 1.0)
    # u and 1 - u of both ends, each from its own difference
    ua = min(max((s_min - s_phys_min) / width_safe, 0.0), 1.0)
    ua_c = min(max((s_phys_max - s_min) / width_safe, 0.0), 1.0)
    ub = min(max((s_max - s_phys_min) / width_safe, 0.0), 1.0)
    ub_c = min(max((s_phys_max - s_max) / width_safe, 0.0), 1.0)
    theta_a = atan2(sqrt(ua), sqrt(ua_c))
    theta_b = atan2(sqrt(ub), sqrt(ub_c))
    # an empty physical range leaves nothing to map: theta_b = theta_a
    return theta_a, where(width > 0.0, theta_b, theta_a)


# Position of s23 in its kinematic range, u = (s23 - s_phys_min) / width and
# 1 - u = (s_phys_max - s23) / width, each from its own difference. Used when
# s23 itself is sampled; the arcsine sampling below gives u and 1 - u
# directly and keeps their relative precision at the edges of the range.
@kernel
def s23_position(
    s23: Float, s_phys_min: Float, s_phys_max: Float
) -> dict(u=Float, u_c=Float):
    lo, hi = s_phys_min, s_phys_max
    width = hi - lo
    width_safe = where(width > 0.0, width, 1.0)
    u = min(max((s23 - lo) / width_safe, 0.0), 1.0)
    u_c = min(max((hi - s23) / width_safe, 0.0), 1.0)
    return u, u_c


# Power-law s23 importance sampling (flat for power 0, logarithmic for power 1,
# 1/(s - m^2)^power otherwise, with m^2 -> m^2 - 1e-2) from x and 1 - x. Returns
# s23 - s_min, s_max - s23 and d s23 / d x. Both distances are computed through
# expm1 and log1p so that they keep relative precision at the range edges.
def s23_power_offsets(x, x_c, s_min, s_max, power, mass):
    m2 = mass * mass - 1e-2
    qa = max(s_min - m2, EPS2)
    qb = max(s_max - m2, EPS2)
    log_ratio = log(qb / qa)
    # flat
    width = s_max - s_min
    flat_lo = width * x
    flat_hi = width * x_c
    # logarithmic: q = qa exp(x L) = qb exp(-x_c L)
    log_lo = qa * expm1(x * log_ratio)
    log_hi = -qb * expm1(-x_c * log_ratio)
    log_det = (qa + log_lo) * log_ratio
    # power law: q^p = qa^p (1 + x R) = qb^p (1 - x_c R / (1 + R)), p = 1 - power
    p = 1.0 - power
    p_safe = where(fabs(p) > 0.0, p, 1.0)
    big_r = expm1(p_safe * log_ratio)
    pow_lo = qa * expm1(log1p(x * big_r) / p_safe)
    pow_hi = -qb * expm1(log1p(-x_c * big_r / (1.0 + big_r)) / p_safe)
    q = qa + pow_lo
    pow_det = pow(qa, p_safe) * big_r * pow(q, power) / p_safe

    is_flat = power == 0.0
    is_log = power == 1.0
    lo = where(is_flat, flat_lo, where(is_log, log_lo, pow_lo))
    hi = where(is_flat, flat_hi, where(is_log, log_hi, pow_hi))
    det = where(is_flat, width, where(is_log, log_det, pow_det))
    return max(lo, 0.0), max(hi, 0.0), det


# Arcsine map in phi (see s23_arcsine_angles) composed with the s23 importance
# sampling (s23_power_offsets) in one step, r -> x -> s23. It returns u and 1 - u
# of s23 in its physical range, from separate distances to both ends, since going
# through s23 itself would lose relative precision near the edges.
@kernel
def s23_arcsine_sample(
    r: Float,
    s_min: Float,
    s_max: Float,
    s_phys_min: Float,
    s_phys_max: Float,
    power: SingleFloat,
    mass: SingleFloat,
) -> dict(u=Float, u_c=Float, det=Float):
    theta_a, theta_b = s23_arcsine_angles(s_min, s_max, s_phys_min, s_phys_max)
    dtheta = theta_b - theta_a
    den = sin(dtheta) * sin(theta_a + theta_b)
    ok = (dtheta > 0.0) & (den > 0.0)
    den_safe = where(ok, den, 1.0)

    # x = (sin^2 theta - sin^2 theta_a) / den, 1 - x from the other end
    x_arc = sin(dtheta * r) * sin(2.0 * theta_a + dtheta * r) / den_safe
    x_c_arc = (
        sin(dtheta * (1.0 - r)) * sin(2.0 * theta_b - dtheta * (1.0 - r)) / den_safe
    )
    # dx/dr = dtheta sin(2 theta) / den, sin(2 theta) = 2 sqrt(v (1 - v))
    sin_a = sin(theta_a)
    cos_b = cos(theta_b)
    v = max(sin_a * sin_a + x_arc * den_safe, 0.0)
    v_c = max(cos_b * cos_b + x_c_arc * den_safe, 0.0)
    dx_dr = dtheta * 2.0 * sqrt(v * v_c) / den_safe
    x = where(ok, min(max(x_arc, 0.0), 1.0), r)
    x_c = where(ok, min(max(x_c_arc, 0.0), 1.0), 1.0 - r)
    dx_dr = where(ok, dx_dr, 1.0)

    lo_off, hi_off, det_off = s23_power_offsets(x, x_c, s_min, s_max, power, mass)
    lo, hi, a, b = s_phys_min, s_phys_max, s_min, s_max
    width = hi - lo
    width_safe = where(width > 0.0, width, 1.0)
    u = min(max(((a - lo) + lo_off) / width_safe, 0.0), 1.0)
    u_c = min(max(((hi - b) + hi_off) / width_safe, 0.0), 1.0)
    return u, u_c, dx_dr * det_off


@kernel
def s23_arcsine_sample_inverse(
    u: Float,
    u_c: Float,
    s_min: Float,
    s_max: Float,
    s_phys_min: Float,
    s_phys_max: Float,
    power: SingleFloat,
    mass: SingleFloat,
) -> dict(r=Float, det=Float):
    lo, hi, a, b, pw = s_phys_min, s_phys_max, s_min, s_max, power
    width = hi - lo
    # distances of s23 to both ends of the sampled range
    d_lo = max(width * u - (a - lo), 0.0)
    d_hi = max(width * u_c - (hi - b), 0.0)

    # invert the power map from both ends
    m2 = mass * mass - 1e-2
    qa = max(a - m2, EPS2)
    qb = max(b - m2, EPS2)
    log_ratio = log(qb / qa)
    range_ = b - a
    range_safe = where(range_ > 0.0, range_, 1.0)
    flat_x = d_lo / range_safe
    flat_x_c = d_hi / range_safe
    log_safe = where(fabs(log_ratio) > 0.0, log_ratio, 1.0)
    log_x = log1p(d_lo / qa) / log_safe
    log_x_c = -log1p(-d_hi / qb) / log_safe
    p = 1.0 - pw
    p_safe = where(fabs(p) > 0.0, p, 1.0)
    big_r = expm1(p_safe * log_ratio)
    big_r_safe = where(fabs(big_r) > 0.0, big_r, 1.0)
    pow_x = expm1(p_safe * log1p(d_lo / qa)) / big_r_safe
    pow_x_c = -expm1(p_safe * log1p(-d_hi / qb)) * (1.0 + big_r) / big_r_safe
    is_flat = pw == 0.0
    is_log = pw == 1.0
    x = min(max(where(is_flat, flat_x, where(is_log, log_x, pow_x)), 0.0), 1.0)
    x_c = min(max(where(is_flat, flat_x_c, where(is_log, log_x_c, pow_x_c)), 0.0), 1.0)
    _, _, det_off = s23_power_offsets(x, x_c, a, b, pw, mass)

    # invert the arcsine map from (x, 1 - x)
    theta_a, theta_b = s23_arcsine_angles(s_min, s_max, s_phys_min, s_phys_max)
    dtheta = theta_b - theta_a
    den = sin(dtheta) * sin(theta_a + theta_b)
    ok = (dtheta > 0.0) & (den > 0.0)
    den_safe = where(ok, den, 1.0)
    dtheta_safe = where(ok, dtheta, 1.0)
    sin_a = sin(theta_a)
    cos_b = cos(theta_b)
    v = max(sin_a * sin_a + x * den_safe, 0.0)
    v_c = max(cos_b * cos_b + x_c * den_safe, 0.0)
    theta = atan2(sqrt(v), sqrt(v_c))
    r_arc = (theta - theta_a) / dtheta_safe
    dr_dx = where(v * v_c > 0.0, den_safe / (dtheta_safe * 2.0 * sqrt(v * v_c)), 0.0)
    r = where(ok, min(max(r_arc, 0.0), 1.0), x)
    dr_dx = where(ok, dr_dx, 1.0)
    return r, where(det_off > 0.0, dr_dx / det_off, 0.0)


@kernel
def two_to_three_particle_scattering(
    phi_choice: Int,
    pa: Float[4],
    p12: Float[4],
    p3: Float[4],
    u: Float,
    u_c: Float,
    t1_abs: Float,
    m1: Float,
    m2: Float,
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    # p_12 is an input rather than pa + pb - p3, which would carry an absolute error
    # of order the beam energy when p_12 is soft.
    p_12 = p12
    p_c = [p_12[i] - pa[i] for i in range(4)]
    pa_com = boost(pa, p_12, -1.0)
    ma_2 = lsquare(pa)
    s12 = lsquare(p_12)
    t2 = lsquare(p_c)

    # On the s23 range, cos(phi) = 2 u - 1 with u = (s23 - s23_min) / (s23_max -
    # s23_min) and -G4 = lambda(s12, ma^2, t2) / 16 * (s23 - s23_min) * (s23_max -
    # s23). Both are evaluated through u and 1 - u (inputs) and a range from momenta
    # (s23_min_max), as forming G4 from the invariants cancels catastrophically for a
    # soft particle.
    s23_range = s23_min_max_values(pa, p3, p_12, s12, t1_abs, m1, m2)
    s23_width = s23_range[1] - s23_range[0]
    # cos(phi) = u - (1 - u), |sin(phi)| = 2 sqrt(u (1 - u)); dividing by u + (1 - u)
    # keeps cos^2 + sin^2 = 1 to rounding so that the rotation preserves |p1|.
    u_sum = u + u_c
    u_sum_safe = where(u_sum > 0.0, u_sum, 1.0)
    cos_phi = (u - u_c) / u_sum_safe
    sin_phi_abs = 2.0 * sqrt(max(u * u_c, 0.0)) / u_sum_safe
    sin_phi = where(phi_choice == 1, -sin_phi_abs, sin_phi_abs)
    # 8 sqrt(-G4) = sqrt(lambda) * (s23_max - s23_min) * |sin(phi)|
    sqrt_neg_gram4_x8 = sqrt(max(kaellen(s12, ma_2, t2), 0.0)) * s23_width * sin_phi_abs
    # zero weight at the edges of the range (sin(phi) = 0)
    det_2to3 = where(sqrt_neg_gram4_x8 > 0.0, 1.0 / sqrt_neg_gram4_x8, 0.0)

    p1_com, _ = p1com_from_tabs_cs(
        pa_com, s12, cos_phi, sin_phi, t1_abs, m1, m2, ma_2, t2
    )
    p3_p12 = boost(p3, p_12, -1.0)
    p1_rot = rotate_two_ref(p1_com, pa_com, p3_p12)
    # p1 and p2 back to back in the p_12 rest frame, boosted as in boost_two_body
    m12_rest = sqrt(max(s12, EPS2))
    e2_com = 0.5 * (m12_rest - (m1 - m2) * (m1 + m2) / m12_rest)
    p2_rot = [max(e2_com, 0.0), -p1_rot[1], -p1_rot[2], -p1_rot[3]]
    p1_out, p2_out = boost_two_body(p1_rot, m1 * m1, p2_rot, m2 * m2, p_12, s12)
    # factor 1/2 as acos allows for two choices of phi
    return p1_out, p2_out, det_2to3 / 2.0


@kernel
def two_to_three_particle_scattering_inverse(
    p1: Float[4], p2: Float[4], p3: Float[4], pa: Float[4], p12: Float[4], t1_abs: Float
) -> dict(m1=Float, m2=Float, phi_choice=Int, u=Float, u_c=Float, det=Float):
    # p_12 is an input rather than pa + pb - p3, which would carry an absolute error
    # of order the beam energy when p_12 is soft.
    p_12 = p12
    p_c = [p_12[i] - pa[i] for i in range(4)]
    ma_2 = lsquare(pa)
    s12 = lsquare(p_12)
    t2 = lsquare(p_c)

    pa_com = boost(pa, p_12, -1.0)
    p1_com = boost(p1, p_12, -1.0)
    p3_p12 = boost(p3, p_12, -1.0)
    p1_rot = rotate_two_ref_inverse(p1_com, pa_com, p3_p12)

    m1_2 = lsquare(p1)
    m2_2 = lsquare(p2)
    phi = atan2(p1_rot[2], p1_rot[1])
    # choose phi index based on the value of phi
    phi_choice = where(phi < 0.0, iconst(1), iconst(0))

    # 8 sqrt(-G4) = sqrt(lambda) * (s23_max - s23_min) * |sin(phi)|, see the
    # forward kernel; |sin(phi)| is read off the momenta directly.
    s23_range = s23_min_max_values(
        pa, p3, p_12, s12, t1_abs, sqrt(max(m1_2, 0.0)), sqrt(max(m2_2, 0.0))
    )
    pt2_rot = p1_rot[1] * p1_rot[1] + p1_rot[2] * p1_rot[2]
    sin_phi_abs = where(pt2_rot > 0.0, fabs(p1_rot[2]) / sqrt(pt2_rot), 0.0)
    # u = (1 + cos phi) / 2 and 1 - u read off the momentum, the one close to
    # zero as p_y^2 / (2 p_t (p_t -+ p_x)) rather than as a difference
    pt_rot = sqrt(pt2_rot)
    px, py2 = p1_rot[1], p1_rot[2] * p1_rot[2]
    pt_safe = where(pt2_rot > 0.0, pt_rot, 1.0)
    sum_pos = pt_safe + fabs(px)
    big = sum_pos / (2.0 * pt_safe)
    small = py2 / (2.0 * pt_safe * sum_pos)
    forward = px >= 0.0
    u = where(pt2_rot > 0.0, where(forward, big, small), 0.5)
    u_c = where(pt2_rot > 0.0, where(forward, small, big), 0.5)
    det_2to3 = (
        sqrt(max(kaellen(s12, ma_2, t2), 0.0))
        * (s23_range[1] - s23_range[0])
        * sin_phi_abs
    )
    m1 = sqrt(max(EPS2, m1_2))
    m2 = sqrt(max(EPS2, m2_2))
    return m1, m2, phi_choice, u, u_c, 2.0 * det_2to3


# Whether the solution of the 2->3 step with the given sign of sin(phi) passes
# the transverse-energy floors, E^2 - p_z^2 >= etmin^2, of p1 and p2. The
# momenta are formed as in kernel_two_to_three_particle_scattering.
def two_to_three_branch_passes(
    pa_com, p3_p12, p_12, s12, cos_phi, sin_phi, t1_abs, m1, m2, ma_2, t2,
    etmin_1, etmin_2,
):  # fmt: skip
    p1_com, _ = p1com_from_tabs_cs(
        pa_com, s12, cos_phi, sin_phi, t1_abs, m1, m2, ma_2, t2
    )
    p1 = boost(rotate_two_ref(p1_com, pa_com, p3_p12), p_12, 1.0)
    p2 = [p_12[i] - p1[i] for i in range(4)]
    mt2_1 = (p1[0] - p1[3]) * (p1[0] + p1[3])
    mt2_2 = (p2[0] - p2[3]) * (p2[0] + p2[3])
    return ((etmin_1 <= 0.0) | (mt2_1 >= etmin_1 * etmin_1)) & (
        (etmin_2 <= 0.0) | (mt2_2 >= etmin_2 * etmin_2)
    )


# Choice between the two azimuthal solutions of the 2->3 step as in AmpliCol's
# gen23_one_step: both are formed, and only those passing the
# transverse-energy floors of p1 and p2 are kept. If both pass, index_in picks
# one (factor 1); if one passes it is taken whatever index_in is, and the two
# values of index_in lead to the same point (factor 1/2); if none passes the
# weight is zero. The factor is that of a uniformly sampled index_in.
@kernel
def two_to_three_branch_choice(
    phi_choice_in: Int,
    pa: Float[4],
    p12: Float[4],
    p3: Float[4],
    u: Float,
    u_c: Float,
    t1_abs: Float,
    m1: Float,
    m2: Float,
    etmin_1: Float,
    etmin_2: Float,
) -> dict(phi_choice=Int, factor=Float, inv_factor=Float):
    p_12, p_a = p12, pa
    p_c = [p_12[i] - p_a[i] for i in range(4)]
    pa_com = boost(p_a, p_12, -1.0)
    p3_p12 = boost(p3, p_12, -1.0)
    ma_2 = lsquare(p_a)
    s12 = lsquare(p_12)
    t2 = lsquare(p_c)
    u_sum = u + u_c
    u_sum_safe = where(u_sum > 0.0, u_sum, 1.0)
    cos_phi = (u - u_c) / u_sum_safe
    sin_phi_abs = 2.0 * sqrt(max(u * u_c, 0.0)) / u_sum_safe
    # index 0: sin(phi) >= 0, index 1: sin(phi) < 0 (as the scattering kernel)
    args = (t1_abs, m1, m2, ma_2, t2, etmin_1, etmin_2)
    pass_0 = two_to_three_branch_passes(
        pa_com, p3_p12, p_12, s12, cos_phi, sin_phi_abs, *args
    )
    pass_1 = two_to_three_branch_passes(
        pa_com, p3_p12, p_12, s12, cos_phi, -sin_phi_abs, *args
    )
    index = phi_choice_in
    index_out = where(
        pass_0 & pass_1,
        index,
        where(pass_0, iconst(0), where(pass_1, iconst(1), index)),
    )
    factor = where(pass_0 & pass_1, 1.0, where(pass_0 | pass_1, 0.5, 0.0))
    inv_factor = where(pass_0 & pass_1, 1.0, where(pass_0 | pass_1, 2.0, 0.0))
    return index_out, factor, inv_factor
