"""Kinematics helpers and kernels, ported from src/kernels/kinematics.hpp.

Four-momenta are lists [E, px, py, pz]. The order of the operations follows
the C++ code so that both round the same way.
"""

from ..dsl import (
    EPS,
    EPS2,
    FS,
    PI,
    F,
    atan2,
    cos,
    fabs,
    kernel,
    log,
    max,
    min,
    pow,
    sin,
    sqrt,
    where,
)


def lsquare(p):
    return p[0] * p[0] - p[1] * p[1] - p[2] * p[2] - p[3] * p[3]


def esquare(p):
    return p[1] * p[1] + p[2] * p[2] + p[3] * p[3]


def add_mom(p, q):
    return [p[i] + q[i] for i in range(4)]


def kaellen(x, y, z):
    xyz = x - y - z
    return xyz * xyz - 4.0 * y * z


def t_inv_min_max_values(s, ma_2, mb_2, m1_2, m2_2):
    # |t| at cos(theta) = 1 and -1 in the rest frame of pa + pb is
    # (prod -+ yr) / (2 s) - ma^2 - m1^2, with prod = A B, A = s + ma^2 - mb^2,
    # B = s + m1^2 - m2^2 and yr = sqrt(lambda_a lambda_1). At the lower end
    # prod and yr cancel up to terms of order m^2, so for prod > 0 their
    # difference comes from prod^2 - yr^2 = 4 s (ma^2 B^2 + m1^2 A^2 -
    # 4 s ma^2 m1^2): rounding errors of order eps s, and squared masses of that
    # size that momenta give for massless particles, then do not shift t_min.
    a = s + ma_2 - mb_2
    b = s + m1_2 - m2_2
    ysqr = kaellen(s, ma_2, mb_2) * kaellen(s, m1_2, m2_2)
    yr = where(ysqr > EPS, sqrt(ysqr), EPS)
    m_sum = ma_2 + m1_2
    prod = a * b
    s_pos = max(s, EPS)
    t_lo = where(
        prod > 0.0,
        2.0 * (ma_2 * b * b + m1_2 * a * a - 4.0 * s * ma_2 * m1_2) / (prod + yr)
        - m_sum,
        0.5 * (prod - yr) / s_pos - m_sum,
    )
    t_hi = 0.5 * (prod + yr) / s_pos - m_sum
    t_min_tmp = min(t_lo, t_hi)
    t_max_tmp = max(t_lo, t_hi)
    t_min = max(t_min_tmp, 0.0)
    # an empty range gets a width of at least 1e-14 |t_min|, since EPS can be below one
    # ulp of t
    t_max = where(t_max_tmp > t_min, t_max_tmp, t_min + max(EPS, 1e-14 * fabs(t_min)))
    return t_min, t_max


# Rotation R(q) that takes the z axis onto the direction of q. For q in the upper
# hemisphere it is the minimal rotation about z x q,
#
#         [ 1 - a^2 h   -a b h     a ]
#   R_+ = [ -a b h     1 - b^2 h   b ],   (a, b, c) = q / |q|,  h = 1 / (1 + c),
#         [ -a         -b          c ]
#
# and in the lower one F R_+(F q) with F = diag(-1, 1, -1), the rotation by pi
# about y. Both are smooth across q parallel to the z axis, so the frame moves
# only at rounding level when q does and forward and inverse agree on the azimuth.
def rotate(p, q):
    qq = sqrt(max(esquare(q), 1e-300))
    neg = q[3] < 0.0
    a = where(neg, -q[1], q[1]) / qq
    b = q[2] / qq
    c = where(neg, -q[3], q[3]) / qq
    h = 1.0 / (1.0 + c)
    x = (1.0 - a * a * h) * p[1] - a * b * h * p[2] + a * p[3]
    y = -a * b * h * p[1] + (1.0 - b * b * h) * p[2] + b * p[3]
    z = -a * p[1] - b * p[2] + c * p[3]
    return [p[0], where(neg, -x, x), y, where(neg, -z, z)]


# Inverse of `rotate`: R(q)^T.
def rotate_inverse(p, q):
    qq = sqrt(max(esquare(q), 1e-300))
    neg = q[3] < 0.0
    a = where(neg, -q[1], q[1]) / qq
    b = q[2] / qq
    c = where(neg, -q[3], q[3]) / qq
    h = 1.0 / (1.0 + c)
    px = where(neg, -p[1], p[1])
    pz = where(neg, -p[3], p[3])
    return [
        p[0],
        (1.0 - a * a * h) * px - a * b * h * p[2] - a * pz,
        -a * b * h * px + (1.0 - b * b * h) * p[2] - b * pz,
        a * px + b * p[2] + c * pz,
    ]


def boost(k, p_boost, sign):
    # numerically more stable than the commonly used form
    p2_boost = lsquare(p_boost)
    rsq = sqrt(max(EPS2, p2_boost))
    k_dot_p = k[1] * p_boost[1] + k[2] * p_boost[2] + k[3] * p_boost[3]
    e = (k[0] * p_boost[0] + sign * k_dot_p) / rsq
    c1 = sign * (k[0] + e) / (rsq + p_boost[0])
    return [e, k[1] + c1 * p_boost[1], k[2] + c1 * p_boost[2], k[3] + c1 * p_boost[3]]


def boost_light_cone(k, k_mass2, p_boost, p_mass2, sign):
    # Same boost as `boost` for a momentum k of known mass^2 k_mass2, in light-cone
    # components along the boost axis n: k_+ -> e^{+y} k_+, k_- -> e^{-y} k_-,
    # k_perp unchanged, e^y = (p0 + |p|) / m. The smaller of k_+, k_- is taken from
    # the mass shell, k_+ k_- = k_mass2 + k_perp^2, so both boosted components are
    # products of positive numbers and k stays on shell to a few ulps even against
    # a boost with gamma >> 1. p_mass2 is the mass^2 of p_boost.
    # |p| only sets the direction n, hence a tiny floor.
    p_mag = sqrt(max(esquare(p_boost), 1e-300))
    m_p = sqrt(max(p_mass2, EPS2))
    e_plus = (p_boost[0] + p_mag) / m_p
    e_minus = m_p / (p_boost[0] + p_mag)
    # sign is a Python number in all callers
    exp_y, exp_my = (e_plus, e_minus) if sign > 0 else (e_minus, e_plus)
    nx, ny, nz = p_boost[1] / p_mag, p_boost[2] / p_mag, p_boost[3] / p_mag
    k_par = k[1] * nx + k[2] * ny + k[3] * nz
    kx, ky, kz = k[1] - k_par * nx, k[2] - k_par * ny, k[3] - k_par * nz
    trans2 = max(k_mass2 + kx * kx + ky * ky + kz * kz, 0.0)
    k_plus_direct = k[0] + k_par
    k_minus_direct = k[0] - k_par
    forward = k_par >= 0.0
    k_plus = where(forward, k_plus_direct, trans2 / max(k_minus_direct, EPS2))
    k_minus = where(forward, trans2 / max(k_plus_direct, EPS2), k_minus_direct)
    k_plus_new = exp_y * k_plus
    k_minus_new = exp_my * k_minus
    k_par_new = 0.5 * (k_plus_new - k_minus_new)
    return [
        0.5 * (k_plus_new + k_minus_new),
        kx + k_par_new * nx,
        ky + k_par_new * ny,
        kz + k_par_new * nz,
    ]


# Lab momenta of a two-body system p_tot -> k1 + k2 given back to back in its
# rest frame, with k1 + k2 = p_tot by construction. The softer one is boosted
# with boost_light_cone on its own mass shell and the harder one is p_tot minus
# it, so that the harder one (at least half the energy) keeps the precision of
# p_tot and the softer one stays on shell.
def boost_two_body(k1_rest, k1_mass2, k2_rest, k2_mass2, p_tot, p_tot_mass2):
    k1 = boost_light_cone(k1_rest, k1_mass2, p_tot, p_tot_mass2, 1.0)
    k2 = boost_light_cone(k2_rest, k2_mass2, p_tot, p_tot_mass2, 1.0)
    k1_soft = k1[0] <= k2[0]
    k1_out = [where(k1_soft, k1[i], p_tot[i] - k2[i]) for i in range(4)]
    k2_out = [where(k1_soft, p_tot[i] - k1[i], k2[i]) for i in range(4)]
    return k1_out, k2_out


def p1com_from_tabs_cs(pa_com, s_tot, cos_phi, sin_phi, t_abs, m1, m2, ma_2, mb_2):
    # this function is based on the gentcms subroutine in MG5 (genps.f)
    # Note: expects t_abs (positive t invariant)
    m_tot = sqrt(s_tot)
    ed = (m1 - m2) * (m1 + m2) / m_tot
    pp2 = ed * ed - 2.0 * (m1 * m1 + m2 * m2) + s_tot
    pp = 0.5 * where(m1 * m2 == 0.0, m_tot - fabs(ed), sqrt(max(pp2, EPS)))
    pa_com_mag = sqrt(
        pa_com[1] * pa_com[1] + pa_com[2] * pa_com[2] + pa_com[3] * pa_com[3]
    )
    e1_com = 0.5 * (m_tot + ed)
    p1_0 = max(e1_com, 0.0)
    # p1 along pa at |t| = t_lo, against it at t_lo + 4 |pa| pp. t_lo through
    # E - p = m^2 / (E + p), and p1_z, p1_t from the distances to the ends of
    # the range: pp^2 - p1_z^2 cancels near an end, and differently with FMA
    plus_a = pa_com[0] + pa_com_mag
    plus_1 = p1_0 + pp
    t_lo = (plus_a - plus_1) * (m1 * m1 / plus_1 - ma_2 / plus_a)
    pa_2 = 2.0 * pa_com_mag
    to_lo = (t_abs - t_lo) / pa_2
    to_hi = (t_lo + 2.0 * pa_2 * pp - t_abs) / pa_2
    p1_3 = 0.5 * (to_hi - to_lo)
    pt = sqrt(max(to_lo * to_hi, 0.0))
    p1_com = [p1_0, pt * cos_phi, pt * sin_phi, p1_3]
    det = PI / (2.0 * sqrt(kaellen(s_tot, ma_2, mb_2)))
    return p1_com, det


def p1com_from_tabs_phi(pa_com, s_tot, phi, t_abs, m1, m2, ma_2, mb_2):
    return p1com_from_tabs_cs(
        pa_com, s_tot, cos(phi), sin(phi), t_abs, m1, m2, ma_2, mb_2
    )


def phi_m1_m2_from_p1com(p1_com, p2, s_tot, ma_2, mb_2):
    phi = atan2(p1_com[2], p1_com[1])
    det = (2.0 * sqrt(kaellen(s_tot, ma_2, mb_2))) / PI
    m1 = sqrt(max(EPS2, lsquare(p1_com)))
    m2 = sqrt(max(EPS2, lsquare(p2)))
    return phi, m1, m2, det


# Kernels


@kernel
def com_p_in(e_cm: F) -> dict(p1=F[4], p2=F[4]):
    p_com = e_cm / 2.0
    return dict(p1=[p_com, 0.0, 0.0, p_com], p2=[p_com, 0.0, 0.0, -p_com])


@kernel
def r_to_x1x2(r: F, s_hat: F, s_lab: FS) -> dict(x1=F, x2=F, det=F):
    tau = s_hat / s_lab
    return pow(tau, r), pow(tau, 1.0 - r), fabs(log(tau)) / s_lab


@kernel
def x1x2_to_r(x1: F, x2: F, s_lab: FS) -> dict(r=F, det=F):
    tau = x1 * x2
    log_tau = log(tau)
    return log(x1) / log_tau, fabs(1.0 / log_tau) * s_lab


@kernel
def t_inv_min_max(pa: F[4], pb: F[4], m1: F, m2: F) -> dict(t_min=F, t_max=F):
    # this function is based on the yminmax subroutine in MG5 (genps.f)
    # returns the absolute value of the t invariant
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    ma_2 = lsquare(pa)
    mb_2 = lsquare(pb)
    return t_inv_min_max_values(s, ma_2, mb_2, m1 * m1, m2 * m2)
