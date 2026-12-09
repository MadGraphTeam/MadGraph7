"""Kinematics helpers and kernels, ported from src/kernels/kinematics.hpp.

Four-momenta are lists [E, px, py, pz]. The order of the operations follows
the C++ code so that both round the same way.
"""

from ..dsl import (
    EPS,
    EPS2,
    PI,
    SMALLEST_NORMAL,
    Dim,
    Float,
    Int,
    SingleFloat,
    SingleInt,
    atan2,
    atanh,
    concat,
    cos,
    exp,
    fabs,
    fold,
    generate,
    iconst,
    itof,
    kernel,
    log,
    max,
    min,
    positive_pow,
    pow,
    scan,
    sin,
    sqrt,
    where,
)

INV_GEV2_TO_PB = 0.38937937217186e9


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


def t1_inv_min_max_doublet_values(s, m1_2, mir_min_2):
    # |t1| bounds for pa+pb -> p_i + p_ir with massless pa,pb, fixed m_i,
    # and m_ir >= mir_min. Same shape as standard t bounds with
    # ma=mb=0, m2=mir_min.
    return t_inv_min_max_values(s, 0.0, 0.0, m1_2, mir_min_2)


def t2_inv_min_max_doublet_values(s, m1_2, mir_min_2, t1_abs):
    # |t2| bounds given fixed s, m_i, mir_min, |t1|.
    # Derivation (abs-value convention): from the signed-t formulas in the
    # Fortran double_t, flip both signs.
    denom = m1_2 + t1_abs + EPS
    t2_min_raw = m1_2 * (s - t1_abs - m1_2) / denom
    t2_max_raw = s - t1_abs - m1_2 - mir_min_2
    t2_min = max(t2_min_raw, 0.0)
    t2_max = where(t2_max_raw > t2_min, t2_max_raw, t2_min + EPS)
    return t2_min, t2_max


# ETmin floor on the double-t central single particle (mass^2 m1_2) and its recoil
# system, ported from AmpliCol double_t. AmpliCol writes signed-t (lines 605-608);
# we work in |t| = -t, so its tmin=max/tmax=min map to our |t|_min/|t|_max with both
# edges negated.
def doublet_t1_etmin_clamp(t_min, t_max, s, m1_2, etmin_i, etmin_ir):
    sqrt_s = sqrt(max(s, EPS))
    ei2 = etmin_i * etmin_i
    eir2 = etmin_ir * etmin_ir
    lam = (
        s * s + ei2 * ei2 + eir2 * eir2 - 2.0 * s * ei2 - 2.0 * ei2 * eir2
        - 2.0 * eir2 * s
    )  # fmt: skip
    pzmax = sqrt(max(lam, 0.0)) / (2.0 * sqrt_s)
    e_i_max = sqrt_s - sqrt(max(eir2 + pzmax * pzmax, 0.0))
    cut_min = sqrt_s * (e_i_max - pzmax) - m1_2
    cut_max = sqrt_s * (e_i_max + pzmax) - m1_2
    active = (etmin_i > EPS) | (etmin_ir > EPS)
    lo = where(active, max(t_min, cut_min), t_min)
    hi = where(active, min(t_max, cut_max), t_max)
    ok = hi > lo
    return where(ok, lo, t_min), where(ok, hi, t_max)


# ETmin floor on |t2| given the sampled |t1| (= t1_abs). AmpliCol double_t lines
# 625-626 (signed t).
def doublet_t2_etmin_clamp(t_min, t_max, s, m1_2, t1_abs, etmin_i, etmin_ir):
    ei2 = etmin_i * etmin_i
    eir2 = etmin_ir * etmin_ir
    denom2 = s - t1_abs - m1_2
    cut_min = s * ei2 / max(m1_2 + t1_abs, EPS) - m1_2
    cut_max = s * (1.0 - eir2 / max(denom2, EPS)) - m1_2
    active = (etmin_i > EPS) | (etmin_ir > EPS)
    lo = where(active, max(t_min, cut_min), t_min)
    hi = where(active & (denom2 > EPS), min(t_max, cut_max), t_max)
    ok = hi > lo
    return where(ok, lo, t_min), where(ok, hi, t_max)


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


# Orthonormal frame (x_hat, y_hat, z_hat), spatial components 1..3, with z_hat
# along q_z and x_hat along the part of q_x perpendicular to it. Shared by
# rotate_two_ref and its inverse so that both build the identical frame.
#
# Both vectors are normalised by their own length, so the frame does not depend
# on their scale. The perpendicular part of q_x gets a second Gram-Schmidt pass to
# keep the frame orthonormal when q_x is close to z_hat. If q_x has no usable
# perpendicular part (parallel to q_z to ~1e-14, or zero) a fixed axis
# perpendicular to z_hat is used.
def two_ref_frame(q_z, q_x):
    qz_n = sqrt(max(esquare(q_z), 1e-300))
    zx, zy, zz = q_z[1] / qz_n, q_z[2] / qz_n, q_z[3] / qz_n

    qx_n = sqrt(max(esquare(q_x), 1e-300))
    ux, uy, uz = q_x[1] / qx_n, q_x[2] / qx_n, q_x[3] / qx_n
    u_dot_z = ux * zx + uy * zy + uz * zz
    rx0 = ux - u_dot_z * zx
    ry0 = uy - u_dot_z * zy
    rz0 = uz - u_dot_z * zz
    r_dot_z = rx0 * zx + ry0 * zy + rz0 * zz
    rx = rx0 - r_dot_z * zx
    ry = ry0 - r_dot_z * zy
    rz = rz0 - r_dot_z * zz
    rn2 = rx * rx + ry * ry + rz * rz

    # fallback: the world x (or y, if z_hat is close to x) axis, made
    # perpendicular to z_hat
    use_y = fabs(zx) > 0.9
    ex = where(use_y, 0.0, 1.0)
    ey = where(use_y, 1.0, 0.0)
    e_dot_z = ex * zx + ey * zy
    fx = ex - e_dot_z * zx
    fy = ey - e_dot_z * zy
    fz = -e_dot_z * zz
    degenerate = rn2 < 1e-28
    rx = where(degenerate, fx, rx)
    ry = where(degenerate, fy, ry)
    rz = where(degenerate, fz, rz)
    rn = sqrt(max(rx * rx + ry * ry + rz * rz, 1e-300))
    xx, xy, xz = rx / rn, ry / rn, rz / rn

    # y_hat = z_hat x x_hat
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx
    return [0.0, xx, xy, xz], [0.0, yx, yy, yz], [0.0, zx, zy, zz]


def rotate_two_ref(p, q_z, q_x):
    # Forward rotation: take p from the canonical frame (e_z along q_z, e_x
    # along the part of q_x perpendicular to it, see two_ref_frame) into the
    # lab frame. Energy unchanged.
    #
    # Used by kernel_two_to_three_particle_scattering: q_z = pa_com,
    # q_x = p3 boosted into the p_12 rest frame. Picks a unique azimuth
    # so that the (q_z, q_x) plane is the phi=0 half-plane.
    x, y, z = two_ref_frame(q_z, q_x)
    # world spatial = p[1]*x_hat + p[2]*y_hat + p[3]*z_hat
    return [
        p[0],
        p[1] * x[1] + p[2] * y[1] + p[3] * z[1],
        p[1] * x[2] + p[2] * y[2] + p[3] * z[2],
        p[1] * x[3] + p[2] * y[3] + p[3] * z[3],
    ]


def rotate_two_ref_inverse(p, q_z, q_x):
    # Inverse of rotate_two_ref: take a vector p from the lab frame into the
    # canonical frame defined by (q_z, q_x). Energy unchanged.
    x, y, z = two_ref_frame(q_z, q_x)
    # canonical components = world spatial . (x_hat, y_hat, z_hat)
    return [
        p[0],
        p[1] * x[1] + p[2] * x[2] + p[3] * x[3],
        p[1] * y[1] + p[2] * y[2] + p[3] * y[3],
        p[1] * z[1] + p[2] * z[2] + p[3] * z[3],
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
def com_p_in(e_cm: Float) -> dict(p1=Float[4], p2=Float[4]):
    p_com = e_cm / 2.0
    return dict(p1=[p_com, 0.0, 0.0, p_com], p2=[p_com, 0.0, 0.0, -p_com])


@kernel
def r_to_x1x2(
    r: Float, s_hat: Float, s_lab: SingleFloat
) -> dict(x1=Float, x2=Float, det=Float):
    tau = s_hat / s_lab
    return pow(tau, r), pow(tau, 1.0 - r), fabs(log(tau)) / s_lab


@kernel
def x1x2_to_r(x1: Float, x2: Float, s_lab: SingleFloat) -> dict(r=Float, det=Float):
    tau = x1 * x2
    log_tau = log(tau)
    return log(x1) / log_tau, fabs(1.0 / log_tau) * s_lab


@kernel
def t_inv_min_max(
    pa: Float[4], pb: Float[4], m1: Float, m2: Float
) -> dict(t_min=Float, t_max=Float):
    # this function is based on the yminmax subroutine in MG5 (genps.f)
    # returns the absolute value of the t invariant
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    ma_2 = lsquare(pa)
    mb_2 = lsquare(pb)
    return t_inv_min_max_values(s, ma_2, mb_2, m1 * m1, m2 * m2)


# r_to_x1x2 with the rapidity of the partonic system, y = log(x1 / x2) / 2,
# restricted to |y| <= y_max. r_to_x1x2 has y = (1 - 2 r) L / 2 with
# L = -log(tau), uniform over |y| <= L / 2; here the same line is squeezed to
# |y| <= min(y_max, L / 2), and the Jacobian shrinks by the same factor.
# Where the window does not bind, this is r_to_x1x2 itself.
@kernel
def r_to_x1x2_window(
    r: Float, s_hat: Float, s_lab: SingleFloat, y_max: SingleFloat
) -> dict(x1=Float, x2=Float, det=Float):
    tau = s_hat / s_lab
    log_tau_abs = fabs(log(tau))
    squeeze = min(2.0 * y_max / max(log_tau_abs, EPS), 1.0)
    r_window = where(squeeze < 1.0, 0.5 + (r - 0.5) * squeeze, r)
    x1 = pow(tau, r_window)
    x2 = pow(tau, 1.0 - r_window)
    return x1, x2, squeeze * log_tau_abs / s_lab


@kernel
def x1x2_to_r_window(
    x1: Float, x2: Float, s_lab: SingleFloat, y_max: SingleFloat
) -> dict(r=Float, det=Float):
    tau = x1 * x2
    log_tau = log(tau)
    log_tau_abs = fabs(log_tau)
    squeeze = min(2.0 * y_max / max(log_tau_abs, EPS), 1.0)
    r_window = log(x1) / log_tau
    r = where(squeeze < 1.0, 0.5 + (r_window - 0.5) / squeeze, r_window)
    return r, s_lab / (squeeze * log_tau_abs)


# The momentum fraction of a lepton beam from a random number, as generate_x_ee
# of genps_fks.f samples it for a lepton density that behaves as (1 - x)^(-p)
# (lpp = +-3, +-4 of MadGraph): with a = 1 / (1 - p) and the width w = 1 -
# x_min of the range of x, which the caller passes so that it can keep digits
# that 1 - x_min would lose,
# x = x_min + w (1 - r^a) and 1 - x = w r^a, which
# stays exact for x close to 1, at least the smallest normal double, and x
# keeps its precision close to a small x_min. The Jacobian
# dx / dr = a w r^(a - 1) = a w^(1 - p) (1 - x)^p
# contains (1 - x)^p, which cancels the peak of the density. Here 1 - x
# enters the Jacobian to the power jacobian_power, p for a full density and
# 0 for one that carries (1 - x)^p itself (a reduced density). That factor
# is computed from 1 - x, which stays a normal double where r^(a - 1) does
# not. A range that is empty or not a number (w <= 0 or NaN) gives x = 1,
# 1 - x the smallest normal double and a zero Jacobian, the same on every
# backend. The raw pow sees no base that is not positive (see positive_pow).
@kernel
def lepton_x_sample(
    r: Float,
    x_min: Float,
    width: Float,
    power: SingleFloat,
    jacobian_power: SingleFloat,
) -> dict(x=Float, one_minus_x=Float, det=Float):
    omb = 1.0 - power
    a = 1.0 / omb
    valid = width > 0.0
    wv = where(valid, width, 1.0)
    ra = pow(r, a)
    omx = where(valid, max(wv * ra, SMALLEST_NORMAL), SMALLEST_NORMAL)
    x = where(valid, min((1.0 - ra) * wv + x_min, 1.0), 1.0)
    det = a * positive_pow(width, omb) * pow(omx, jacobian_power)
    return x, omx, det


# The inverse of kernel_lepton_x_sample, from 1 - x and the width w of the
# range, with the reciprocal of its Jacobian. A range that is empty or not a
# number gives r = 0 and a zero Jacobian.
@kernel
def lepton_x_sample_inverse(
    one_minus_x: Float, width: Float, power: SingleFloat, jacobian_power: SingleFloat
) -> dict(r=Float, det=Float):
    omx = max(one_minus_x, SMALLEST_NORMAL)
    omb = 1.0 - power
    valid = width > 0.0
    r = where(valid, pow(min(omx / where(valid, width, 1.0), 1.0), omb), 0.0)
    det = omb * positive_pow(width, -omb) * pow(omx, -jacobian_power)
    return r, det


@kernel
def diff_cross_section(
    x1: Float,
    x2: Float,
    pdf1: Float,
    pdf2: Float,
    matrix_element: Float,
    e_cm2: SingleFloat,
) -> dict(result=Float):
    return (
        INV_GEV2_TO_PB * matrix_element * pdf1 * pdf2
        / (2.0 * e_cm2 * x1 * x1 * x2 * x2)
    )  # fmt: skip


@kernel
def t_inv_value_and_min_max(
    pa: Float[4], pb: Float[4], p1: Float[4], p2: Float[4]
) -> dict(t_abs=Float, t_min=Float, t_max=Float):
    # returns the absolute value of the t invariant and its min/max
    pa1 = [pa[i] - p1[i] for i in range(4)]
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    t_temp = lsquare(pa1)
    ma_2 = lsquare(pa)
    mb_2 = lsquare(pb)
    m1_2 = lsquare(p1)
    m2_2 = lsquare(p2)
    t_min, t_max = t_inv_min_max_values(s, ma_2, mb_2, m1_2, m2_2)
    return -t_temp, t_min, t_max


# t = (q - p)^2 for an incoming q and an outgoing p with the squared masses
# mq2 and mp2, from their light-cone components along their own directions,
# q_+ = E + |q| and q_- = mq2 / q_+:
#   t = (p_+ - q_+) (mp2 / p_+ - mq2 / q_+) - 2 X,  X = |q| |p| - q.p,
# with X = |q x p|^2 / (|q| |p| + q.p) where the angle between them is below
# pi / 2. Near the collinear limit no terms of order E^2 cancel, so that t has
# the relative precision of the momenta where both masses vanish.
def t_light_cone(q, p, mq2, mp2):
    q_mag, p_mag = sqrt(esquare(q)), sqrt(esquare(p))
    q_plus, p_plus = q[0] + q_mag, p[0] + p_mag
    dot = q[1] * p[1] + q[2] * p[2] + q[3] * p[3]
    c1 = q[2] * p[3] - q[3] * p[2]
    c2 = q[3] * p[1] - q[1] * p[3]
    c3 = q[1] * p[2] - q[2] * p[1]
    qp = q_mag * p_mag
    x = where(dot > 0.0, (c1 * c1 + c2 * c2 + c3 * c3) / max(qp + dot, EPS2), qp - dot)
    valid = (q_plus > 0.0) & (p_plus > 0.0)
    safe_q, safe_p = where(valid, q_plus, 1.0), where(valid, p_plus, 1.0)
    light_cone = (safe_p - safe_q) * (mp2 / safe_p - mq2 / safe_q) - 2.0 * x
    direct = mq2 + mp2 - 2.0 * (q[0] * p[0] - dot)
    return where(valid, light_cone, direct)


@kernel
def t_inv_value(
    pa: Float[4], pb: Float[4], p1: Float[4], p2: Float[4], m1: Float, m2: Float
) -> dict(t_abs=Float):
    # t = (pa - p1)^2 = (pb - p2)^2, from the pair with the smaller masses, with
    # those of the outgoing particles given
    ma_2, mb_2 = lsquare(pa), lsquare(pb)
    m1_2, m2_2 = m1 * m1, m2 * m2
    t_a = t_light_cone(pa, p1, ma_2, m1_2)
    t_b = t_light_cone(pb, p2, mb_2, m2_2)
    return -where(fabs(ma_2) + m1_2 <= fabs(mb_2) + m2_2, t_a, t_b)


# Cut-derived |t| interval from the AmpliCol/gen23 ETmin construction
# (phase_space_gen23.f03, gen23_one_step, lines 698-727).
# Convention chosen to match the kernels' m1/m2 mass labels:
#   particle 1 == recoil system    "ir"  (mass^2 m1_2, ETmin floor etmin_1)
#   particle 2 == single peeled jet "i"  (mass^2 m2_2, ETmin floor etmin_2)
# t is measured w.r.t. beam a: t = (pa - p1)^2 = (pb - p2)^2, so the angle->|t|
# offset carries the recoil mass^2 (m1).
def t_cut_bounds_etmin(p_tot, pa, m1_2, m2_2, etmin_1, etmin_2):
    # squared masses recomputed from momenta (inverse direction) can be slightly
    # negative; clamp them so that the square roots below cannot give NaN
    m1_2 = max(m1_2, 0.0)
    m2_2 = max(m2_2, 0.0)
    pt_tot2 = p_tot[1] * p_tot[1] + p_tot[2] * p_tot[2]
    s = lsquare(p_tot)
    piir0 = sqrt(max(s, 0.0) + pt_tot2)
    ppa0 = (p_tot[0] * pa[0] - p_tot[3] * pa[3]) / piir0
    # peeled jet (2): pt floor^2 = etmin_2^2 - m2^2; recoil (1) floor corrected
    # for the system's own pt.
    pt2_floor = etmin_2 * etmin_2 - m2_2
    # |pT| without the infinite derivative of sqrt at pT = 0 (beams along z):
    # same value, derivative 0 there
    nonzero = pt_tot2 > 0.0
    pt_tot = where(nonzero, sqrt(where(nonzero, pt_tot2, 1.0)), 0.0)
    d = pt_tot - sqrt(max(pt2_floor, 0.0))
    et_corr = sqrt(m1_2 + d * d)
    eff_1 = max(etmin_1, where(pt_tot2 < pt2_floor, et_corr, sqrt(max(m1_2, 0.0))))
    eff_2 = max(etmin_2, sqrt(max(m2_2, 0.0)))
    base = piir0 * piir0 - eff_2 * eff_2 + eff_1 * eff_1
    root = (
        (piir0 - eff_2 - eff_1) * (piir0 + eff_2 - eff_1)
        * (piir0 - eff_2 + eff_1) * (piir0 + eff_2 + eff_1)
    )  # fmt: skip
    rootsq = sqrt(max(root, 0.0))
    ratio = ppa0 / piir0
    # signed-t -> |t|: min uses (base - root), max uses (base + root); the
    # angle->|t| offset carries the recoil mass^2 (m1).
    return ratio * (base - rootsq) - m1_2, ratio * (base + rootsq) - m1_2


def t_cut_clamp(pa, p_tot, tmn, tmx, m1_2, m2_2, etmin_1, etmin_2):
    # particle 1 = recoil (m1, etmin_1), particle 2 = peeled (m2, etmin_2)
    cut_min, cut_max = t_cut_bounds_etmin(p_tot, pa, m1_2, m2_2, etmin_1, etmin_2)

    # The ETmin bound is too tight if pa is not along the beam axis; then only the
    # kinematic bounds are used.
    proj_pt2 = pa[1] * pa[1] + pa[2] * pa[2]
    proj_along_z = proj_pt2 <= (pa[0] * pa[0]) * 1e-9
    tmn_c = where(proj_along_z, max(tmn, cut_min), tmn)
    tmx_c = where(proj_along_z, min(tmx, cut_max), tmx)
    ok = tmx_c > tmn_c
    return where(ok, tmn_c, tmn), where(ok, tmx_c, tmx)


# Clamp the kinematic |t| range against the ETmin cut interval. Returns the
# bounds on the absolute (positive) t invariant. The ETmin bound only improves
# sampling; the real cut is applied on the final momenta.
@kernel
def t_inv_min_max_cut(
    pa: Float[4], pb: Float[4], m1: Float, m2: Float, etmin_1: Float, etmin_2: Float
) -> dict(t_min=Float, t_max=Float):
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    ma_2 = lsquare(pa)
    mb_2 = lsquare(pb)
    m1_2 = m1 * m1
    m2_2 = m2 * m2
    tmn, tmx = t_inv_min_max_values(s, ma_2, mb_2, m1_2, m2_2)
    return t_cut_clamp(pa, p_tot, tmn, tmx, m1_2, m2_2, etmin_1, etmin_2)


def logistic(z):
    return 1.0 / (1.0 + exp(-z))


# exp with its argument kept where the result is finite, so that a product
# with a vanishing factor stays 0 instead of becoming 0 * inf = NaN
def bounded_exp(z):
    return exp(min(max(z, -700.0), 700.0))


# Whether a rapidity bound handed to the |t| clamps below is in use: negative
# means no bound, and so does one of 100 or more, which no momentum a collider
# event can hold gets near. Dropping it only widens the range, so it stays a
# consequence of the cuts, and it keeps every exponential below finite.
def rapidity_bound_on(y_max):
    return (y_max >= 0.0) & (y_max < 100.0)


# Narrows the |t| range of a 2 -> 2 scattering pa pb -> p1 p2 whose incoming
# momenta are the two (massless) beams in the partonic centre-of-mass frame,
# given bounds on the absolute lab rapidities of the outgoing p1 (y_max1, the
# recoil) and p2 (y_max2, the peeled particle); negative means no bound.
# With P = pa + pb and t = (pa - p1)^2 = (pb - p2)^2:
#   w = pb.p2 = (m2^2 + |t|) / 2,   pa.p2 = A - w,  A = P.p2 = (s + m2^2 - m1^2)/2,
# and the rapidity of a momentum q along pa is log(pb.q / pa.q) / 2, so
#   y_a(p2) = log(w / (A - w)) / 2,
#   y_a(p1) = log((s/2 - w) / (s/2 - A + w)) / 2,
# both monotonic in w. The lab rapidity along pa is y_a + y_boost, where
# y_boost = beam_sign * log(x1 / x2) / 2 (beam_sign = +1 if pa is beam 1), and
# |y_lab| <= y_max turns into an interval of w, hence of |t|. If the clamp
# would leave nothing, the input range is returned: the cuts then reject
# every point anyway, and the range stays a valid one to sample.
@kernel
def t_rapidity_clamp(
    t_min: Float, t_max: Float, pa: Float[4], pb: Float[4], m1: Float, m2: Float, x1: Float, x2: Float,
    beam_sign: SingleFloat, y_max1: SingleFloat, y_max2: SingleFloat,
) -> dict(t_min_out=Float, t_max_out=Float):  # fmt: skip
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2, m2_2 = m1 * m1, m2 * m2
    a = 0.5 * (s + m2_2 - m1_2)
    b = 0.5 * s - a
    y_boost = beam_sign * 0.5 * log(x1 / x2)

    on1, on2 = rapidity_bound_on(y_max1), rapidity_bound_on(y_max2)

    # Each bound on w is turned into one on |t| = 2 w - m2^2 and only then
    # compared with the input range, which an unused or looser bound therefore
    # leaves exactly as it was.
    lo, hi = t_min, t_max
    # peeled particle: w / (A - w) = exp(2 y_a), increasing in w
    w_lo2 = a * logistic(2.0 * (-y_max2 - y_boost))
    w_hi2 = a * logistic(2.0 * (y_max2 - y_boost))
    lo = where(on2, max(lo, 2.0 * w_lo2 - m2_2), lo)
    hi = where(on2, min(hi, 2.0 * w_hi2 - m2_2), hi)
    # recoil: (s/2 - w) / (B + w) = exp(z), z = 2 y_a, gives
    # w = (s/2) logistic(-z) - B logistic(z), decreasing in z
    z_hi, z_lo = 2.0 * (y_max1 - y_boost), 2.0 * (-y_max1 - y_boost)
    w_lo1 = 0.5 * s * logistic(-z_hi) - b * logistic(z_hi)
    w_hi1 = 0.5 * s * logistic(-z_lo) - b * logistic(z_lo)
    lo = where(on1, max(lo, 2.0 * w_lo1 - m2_2), lo)
    hi = where(on1, min(hi, 2.0 * w_hi1 - m2_2), hi)

    ok = hi > lo
    return where(ok, lo, t_min), where(ok, hi, t_max)


# Narrows |t1| of the double-t central block (see kernel_t2_rapidity_clamp_doublet) to
# the values that leave some |t2| for the rapidity bounds. At fixed |t1| every
# bound on |t2| is linear in |t1|:
#   p1 (bound y_max1): (m1^2 + |t1|) e^{2 lo1} - m1^2 <= |t2|
#                       <= (m1^2 + |t1|) e^{2 hi1} - m1^2,
#   p2 (bound y_max2): s - (s - m1^2 - |t1|) e^{2 hi2} - m1^2 <= |t2|
#                       <= s - (s - m1^2 - |t1|) e^{2 lo2} - m1^2,
#   kinematics:        0 <= |t2| <= s - |t1| - m1^2 - mir_min^2,
# (lo, hi = -+y_max - y_boost), so each lower <= upper pair is a half-line in
# |t1|. The kinematic lower end used here (0) is below the true one, so the
# interval contains every |t1| that has a passing |t2|.
# The transverse-energy floors add two more: for any momentum q,
# (2 pa.q)(2 pb.q) = s M_T(q)^2, with M_T of a system at least the sum of its
# members' m_T, and pb.q = pa.q e^{2 y_a(q)}. For p1, M_T >= etmin_1 and
# y_a <= hi1 give (m1^2 + |t1|) >= sqrt(s) etmin_1 e^{-hi1}; for p2
# (2 pa.p2 = s - m1^2 - |t1|), M_T >= etmin_2 and y_a(p2) <= hi2 give
# (s - m1^2 - |t1|) >= sqrt(s) etmin_2 e^{-hi2}. An empty result returns the
# input range.
@kernel
def t1_rapidity_clamp_doublet(
    t1_min: Float, t1_max: Float, pa: Float[4], pb: Float[4], m1: Float, mir_min: Float, etmin_1: Float,
    etmin_2: Float, x1: Float, x2: Float, beam_sign: SingleFloat, y_max1: SingleFloat, y_max2: SingleFloat,
) -> dict(t1_min_out=Float, t1_max_out=Float):  # fmt: skip
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2 = m1 * m1
    y_boost = beam_sign * 0.5 * log(x1 / x2)
    e1_lo = bounded_exp(2.0 * (-y_max1 - y_boost))
    e1_hi = bounded_exp(2.0 * (y_max1 - y_boost))
    e2_lo = bounded_exp(2.0 * (-y_max2 - y_boost))
    e2_hi = bounded_exp(2.0 * (y_max2 - y_boost))
    on1, on2 = rapidity_bound_on(y_max1), rapidity_bound_on(y_max2)

    # the bounds on |t2| as alpha + beta |t1|; an inactive one is replaced by
    # the kinematic bound of the same side
    lo_alpha = [
        0.0,
        where(on1, m1_2 * e1_lo - m1_2, 0.0),
        where(on2, s - (s - m1_2) * e2_hi - m1_2, 0.0),
    ]
    lo_beta = [0.0, where(on1, e1_lo, 0.0), where(on2, e2_hi, 0.0)]
    kin_alpha = s - m1_2 - mir_min * mir_min
    hi_alpha = [
        kin_alpha,
        where(on1, m1_2 * e1_hi - m1_2, kin_alpha),
        where(on2, s - (s - m1_2) * e2_lo - m1_2, kin_alpha),
    ]
    hi_beta = [-1.0, where(on1, e1_hi, -1.0), where(on2, e2_lo, -1.0)]

    lo, hi = t1_min, t1_max
    sqrt_s = sqrt(max(s, EPS))
    lo = where(
        on1, max(lo, sqrt_s * etmin_1 * bounded_exp(-(y_max1 - y_boost)) - m1_2), lo
    )
    hi = where(
        on2,
        min(hi, s - m1_2 - sqrt_s * etmin_2 * bounded_exp(-(y_max2 - y_boost))),
        hi,
    )
    feasible = lo <= hi
    for i in range(3):
        for j in range(3):
            # lo_alpha_i + lo_beta_i t <= hi_alpha_j + hi_beta_j t
            slope = lo_beta[i] - hi_beta[j]
            rhs = hi_alpha[j] - lo_alpha[i]
            bound = rhs / where(slope == 0.0, 1.0, slope)
            hi = where(slope > 0.0, min(hi, bound), hi)
            lo = where(slope < 0.0, max(lo, bound), lo)
            feasible = feasible & ((slope != 0.0) | (rhs >= 0.0))
    # with no bound in use, the input range stands as it is
    ok = (on1 | on2) & feasible & (hi > lo)
    return where(ok, lo, t1_min), where(ok, hi, t1_max)


# Narrows |t2| of the double-t central block pa pb -> p1 p2 (pa, pb the massless
# beams, |t1| = -(pa - p1)^2, |t2| = -(pb - p1)^2, see kernel_double_t_scattering)
# given |t1| and bounds on the absolute lab rapidities of p1 (y_max1) and p2
# (y_max2); negative means no bound. Here pa.p1 = (m1^2 + |t1|) / 2 and
# pb.p1 = (m1^2 + |t2|) / 2, and for p2 = pa + pb - p1, pa.p2 = s/2 - pa.p1 and
# pb.p2 = s/2 - pb.p1, so both rapidities along pa, log(pb.q / pa.q) / 2, are
# monotonic in |t2| at fixed |t1|. The lab rapidity is that plus y_boost =
# beam_sign * log(x1 / x2) / 2. An empty result returns the input range, as in
# kernel_t_rapidity_clamp.
@kernel
def t2_rapidity_clamp_doublet(
    t2_min: Float, t2_max: Float, pa: Float[4], pb: Float[4], m1: Float, t1_abs: Float, x1: Float, x2: Float,
    beam_sign: SingleFloat, y_max1: SingleFloat, y_max2: SingleFloat,
) -> dict(t2_min_out=Float, t2_max_out=Float):  # fmt: skip
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2 = m1 * m1
    y_boost = beam_sign * 0.5 * log(x1 / x2)
    # pa.p1, and pb.p1 as the variable w
    a1 = 0.5 * (m1_2 + t1_abs)
    a2 = 0.5 * s - a1

    on1, on2 = rapidity_bound_on(y_max1), rapidity_bound_on(y_max2)

    # bounds on w = pb.p1, turned into |t2| = 2 w - m1^2 before they meet the
    # input range (see kernel_t_rapidity_clamp)
    lo, hi = t2_min, t2_max
    # p1: w / a1 = exp(2 y_a), increasing in w
    w_lo1 = a1 * bounded_exp(2.0 * (-y_max1 - y_boost))
    w_hi1 = a1 * bounded_exp(2.0 * (y_max1 - y_boost))
    lo = where(on1, max(lo, 2.0 * w_lo1 - m1_2), lo)
    hi = where(on1, min(hi, 2.0 * w_hi1 - m1_2), hi)
    # p2: (s/2 - w) / a2 = exp(2 y_a), decreasing in w
    w_lo2 = 0.5 * s - a2 * bounded_exp(2.0 * (y_max2 - y_boost))
    w_hi2 = 0.5 * s - a2 * bounded_exp(2.0 * (-y_max2 - y_boost))
    lo = where(on2, max(lo, 2.0 * w_lo2 - m1_2), lo)
    hi = where(on2, min(hi, 2.0 * w_hi2 - m1_2), hi)

    ok = hi > lo
    return where(ok, lo, t2_min), where(ok, hi, t2_max)


@kernel
def t_inv_value_and_min_max_cut(
    pa: Float[4],
    pb: Float[4],
    p1: Float[4],
    p2: Float[4],
    etmin_1: Float,
    etmin_2: Float,
) -> dict(t_abs=Float, t_min=Float, t_max=Float):
    pa1 = [pa[i] - p1[i] for i in range(4)]
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    t_temp = lsquare(pa1)
    ma_2 = lsquare(pa)
    mb_2 = lsquare(pb)
    m1_2 = lsquare(p1)
    m2_2 = lsquare(p2)
    tmn, tmx = t_inv_min_max_values(s, ma_2, mb_2, m1_2, m2_2)
    t_min, t_max = t_cut_clamp(pa, p_tot, tmn, tmx, m1_2, m2_2, etmin_1, etmin_2)
    return -t_temp, t_min, t_max


@kernel
def t1_inv_min_max_doublet(
    pa: Float[4],
    pb: Float[4],
    m1: Float,
    mir_min: Float,
    etmin_i: Float,
    etmin_ir: Float,
) -> dict(t_min=Float, t_max=Float):
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2 = m1 * m1
    t_min, t_max = t1_inv_min_max_doublet_values(s, m1_2, mir_min * mir_min)
    return doublet_t1_etmin_clamp(t_min, t_max, s, m1_2, etmin_i, etmin_ir)


@kernel
def t1_inv_value_and_min_max_doublet(
    pa: Float[4],
    pb: Float[4],
    p1: Float[4],
    m1: Float,
    mir_min: Float,
    etmin_i: Float,
    etmin_ir: Float,
) -> dict(t_abs=Float, t_min=Float, t_max=Float):
    pa1 = [pa[i] - p1[i] for i in range(4)]
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2 = m1 * m1
    t_min, t_max = t1_inv_min_max_doublet_values(s, m1_2, mir_min * mir_min)
    t_min, t_max = doublet_t1_etmin_clamp(t_min, t_max, s, m1_2, etmin_i, etmin_ir)
    return -lsquare(pa1), t_min, t_max


@kernel
def t2_inv_min_max_doublet(
    pa: Float[4],
    pb: Float[4],
    m1: Float,
    mir_min: Float,
    t1_abs: Float,
    etmin_i: Float,
    etmin_ir: Float,
) -> dict(t_min=Float, t_max=Float):
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2 = m1 * m1
    t_min, t_max = t2_inv_min_max_doublet_values(s, m1_2, mir_min * mir_min, t1_abs)
    return doublet_t2_etmin_clamp(t_min, t_max, s, m1_2, t1_abs, etmin_i, etmin_ir)


@kernel
def t2_inv_value_and_min_max_doublet(
    pa: Float[4], pb: Float[4], p1: Float[4], m1: Float, mir_min: Float, t1_abs: Float, etmin_i: Float,
    etmin_ir: Float,
) -> dict(t_abs=Float, t_min=Float, t_max=Float):  # fmt: skip
    pb1 = [pb[i] - p1[i] for i in range(4)]
    p_tot = add_mom(pa, pb)
    s = lsquare(p_tot)
    m1_2 = m1 * m1
    t_min, t_max = t2_inv_min_max_doublet_values(s, m1_2, mir_min * mir_min, t1_abs)
    t_min, t_max = doublet_t2_etmin_clamp(
        t_min, t_max, s, m1_2, t1_abs, etmin_i, etmin_ir
    )
    return -lsquare(pb1), t_min, t_max


n = Dim("n")
m = Dim("m")
MOMENTA = Float[n, 4]


def boost_beam(q, masses, x1, x2, sign):
    # Boost along z with rapidity y = log(x1 / x2) / 2 (sign < 0: the inverse). The
    # first two momenta are the incoming ones.
    #
    # The linear form E cosh y + p_z sinh y loses up to e^{2|y|} of relative precision
    # for momenta moving against the boost. So q_+ = E + p_z -> e^{+y} q_+ and
    # q_- = E - p_z -> e^{-y} q_- are boosted instead, the smaller of q_+, q_- taken
    # from the mass shell q_+ q_- = m^2 + p_T^2 (a negative entry in masses means the
    # mass is read off the momentum). Momenta not on their mass shell to rounding
    # (e.g. degenerate points) keep the linear boost.
    exp_rap = sqrt(x1 / x2)
    exp_rap_inv = sqrt(x2 / x1)
    e_plus = exp_rap if sign > 0.0 else exp_rap_inv
    e_minus = exp_rap_inv if sign > 0.0 else exp_rap
    cosh_rap = 0.5 * (e_plus + e_minus)
    sinh_rap = 0.5 * (e_plus - e_minus)

    # light-cone components of the outgoing momenta, summed directly and from
    # the light-cone components the boost uses
    def step(i, sum_plus_direct, sum_minus_direct, sum_plus, sum_minus):
        q_i = q[i]
        mass = masses[i]
        q0, q1, q2, q3 = q_i[0], q_i[1], q_i[2], q_i[3]
        lin_0 = q0 * cosh_rap + q3 * sinh_rap
        lin_3 = q3 * cosh_rap + q0 * sinh_rap

        pt2 = q1 * q1 + q2 * q2
        m2 = where(mass >= 0.0, mass * mass, max(q0 * q0 - q3 * q3 - pt2, 0.0))
        trans2 = m2 + pt2
        q_plus_direct = q0 + q3
        q_minus_direct = q0 - q3
        on_shell = fabs(q_plus_direct * q_minus_direct - trans2) <= 1e-13 * q0 * q0
        light_cone = (q_plus_direct >= 0.0) & (q_minus_direct >= 0.0) & on_shell
        q_plus = where(
            light_cone & (q3 < 0.0), trans2 / max(q_minus_direct, EPS2), q_plus_direct
        )
        q_minus = where(
            light_cone & (q3 >= 0.0), trans2 / max(q_plus_direct, EPS2), q_minus_direct
        )
        p_plus = e_plus * q_plus
        p_minus = e_minus * q_minus
        p_out_i = [
            where(light_cone, 0.5 * (p_plus + p_minus), lin_0),
            q1,
            q2,
            where(light_cone, 0.5 * (p_plus - p_minus), lin_3),
        ]
        outgoing = i >= 2
        sums = (
            where(outgoing, sum_plus_direct + q_plus_direct, sum_plus_direct),
            where(outgoing, sum_minus_direct + q_minus_direct, sum_minus_direct),
            where(outgoing, sum_plus + q_plus, sum_plus),
            where(outgoing, sum_minus + q_minus, sum_minus),
        )
        return sums, p_out_i

    sums, p_out = scan(n, step, (0.0,) * 4, into="p_out")
    sum_plus_direct, sum_minus_direct, sum_plus, sum_minus = sums

    # The projection onto the mass shell moves a momentum by its mass-shell error
    # times e^{|y|}. To keep momentum conserved, the outgoing momentum with the largest
    # energy is set to the boosted total of the outgoing momenta minus all others. The
    # total is boosted in light-cone components, using the direct sums where precise
    # and the sums of the projected components where they cancel.
    # (only for more than three momenta, as `if (q.size() > 3)` in C++)
    correct = n.value() > 3
    energy = 0.5 * (sum_plus_direct + sum_minus_direct)
    total_plus = e_plus * where(
        sum_plus_direct >= 0.5 * energy, sum_plus_direct, sum_plus
    )
    total_minus = e_minus * where(
        sum_minus_direct >= 0.5 * energy, sum_minus_direct, sum_minus
    )

    # the first outgoing momentum starts the search, as best_e = p_out[2][0]
    def find_best(j, best_e, best_i):
        i = j + 2
        e_i = p_out[i][0]
        larger = (e_i > best_e) | (i == 2)
        return where(larger, e_i, best_e), where(larger, i, best_i)

    _, best_i = fold(n.value() - 2, find_best, 0.0, iconst(2))

    def others(j, others_plus, others_minus):
        i = j + 2
        is_best = best_i == i
        e_i, pz_i = p_out[i][0], p_out[i][3]
        return (
            others_plus + where(is_best, 0.0, e_i + pz_i),
            others_minus + where(is_best, 0.0, e_i - pz_i),
        )

    others_plus, others_minus = fold(n.value() - 2, others, 0.0, 0.0)
    best_plus = total_plus - others_plus
    best_minus = total_minus - others_minus

    def corrected(i):
        is_best = correct & (best_i == i)
        p_i = p_out[i]
        return [
            where(is_best, 0.5 * (best_plus + best_minus), p_i[0]),
            p_i[1],
            p_i[2],
            where(is_best, 0.5 * (best_plus - best_minus), p_i[3]),
        ]

    return generate(n, corrected)


# Kernels


@kernel(name="boost_beam")
def boost_beam_(
    p1: MOMENTA, masses: SingleFloat[n], x1: Float, x2: Float
) -> {"p_out": MOMENTA}:
    return boost_beam(p1, masses, x1, x2, 1.0)


@kernel
def boost_beam_inverse(
    p1: MOMENTA, masses: SingleFloat[n], x1: Float, x2: Float
) -> {"p_out": MOMENTA}:
    return boost_beam(p1, masses, x1, x2, -1.0)


@kernel
def pt_eta_phi_x(
    p_ext: Float[n + 2, 4], x1: Float, x2: Float
) -> {"output": Float[3 * n + 2]}:
    def particle(j):
        p_i = p_ext[j + 2]
        px, py, pz = p_i[1], p_i[2], p_i[3]
        pt2 = px * px + py * py + 1e-6
        return [0.5 * log(pt2), atan2(py, px), atanh(pz / sqrt(pt2 + pz * pz))]

    return concat(x1, x2, generate(n, particle))


@kernel
def mirror_momenta(p_ext: MOMENTA, mirror: Int) -> {"p_mirror": MOMENTA}:
    sign = 1.0 - 2.0 * itof(mirror)

    def mirrored(i):
        p_i = p_ext[i]
        return [p_i[0], p_i[1], sign * p_i[2], sign * p_i[3]]

    return generate(n, mirrored)


@kernel
def momenta_to_x1x2(p_ext: MOMENTA, e_cm: SingleFloat) -> {"x1": Float, "x2": Float}:
    return 2.0 * p_ext[0][0] / e_cm, 2.0 * p_ext[1][0] / e_cm


# Boost every external momentum along the beam axis into the frame where the
# sum of the momenta selected by frame_mask has zero rapidity. Followed by
# kernel_boost_to_frame on the same mask, which is then a transverse boost, it
# reaches the rest frame of the selection in a way that does not depend on the
# frame along the beam the momenta come in (lab, partonic CM, the frames of
# aMC@NLO). The single boost straight to the rest frame does: from two frames
# related by a boost along z it lands in two rest frames that differ by a
# (Wigner) rotation, which turns the spin axis of a single selected particle
# held at rest. For a single particle the composite is the Collins-Soper
# frame. Same as get_me_frame_boosts in
# Template/Common/Source/impose_frame_rest.f.
@kernel
def boost_to_zero_rapidity(
    p_ext: MOMENTA, frame_mask: SingleInt[n]
) -> {"p_frame": MOMENTA}:
    def select(i, long_0, long_3, selected_count):
        selected = frame_mask[i] != 0
        p_i = p_ext[i]
        return (
            where(selected, long_0 + p_i[0], long_0),
            where(selected, long_3 + p_i[3], long_3),
            where(selected, selected_count + 1, selected_count),
        )

    long_0, long_3, selected_count = fold(n, select, 0.0, 0.0, iconst(0))
    p_long = [long_0, 0.0, 0.0, long_3]
    # nothing defines a frame, see kernel_boost_to_frame
    none = selected_count == 0

    def boosted(i):
        p_i = p_ext[i]
        b = boost([p_i[k] for k in range(4)], p_long, -1.0)
        return [where(none, p_i[k], b[k]) for k in range(4)]

    return generate(n, boosted)


@kernel
def invariants_from_momenta(
    p_ext: MOMENTA, factors: SingleFloat[m, n]
) -> {"invariants": Float[m]}:
    def invariant(i):
        factors_i = factors[i]

        def step(j, s0, s1, s2, s3):
            p_j = p_ext[j]
            factor_ij = factors_i[j]
            return (
                s0 + factor_ij * p_j[0],
                s1 + factor_ij * p_j[1],
                s2 + factor_ij * p_j[2],
                s3 + factor_ij * p_j[3],
            )

        return lsquare(list(fold(n, step, 0.0, 0.0, 0.0, 0.0)))

    return generate(m, invariant)


# Boost every external momentum into the rest frame of the sum of the momenta
# selected by frame_mask (the frame the matrix element is evaluated in when
# me_frame is set). Only matters for amplitudes that are not Lorentz invariant,
# e.g. polarised ones. Follows madevent's boost_to_frame (genps.f).
@kernel
def boost_to_frame(p_ext: MOMENTA, frame_mask: SingleInt[n]) -> {"p_frame": MOMENTA}:
    def select(i, b0, b1, b2, b3, selected_count, selected_index):
        selected = frame_mask[i] != 0
        p_i = p_ext[i]
        p_boost = [
            where(selected, b + p_i[j], b) for j, b in enumerate((b0, b1, b2, b3))
        ]
        return (
            *p_boost,
            where(selected, selected_count + 1, selected_count),
            where(selected, i, selected_index),
        )

    *p_boost, selected_count, selected_index = fold(
        n, select, 0.0, 0.0, 0.0, 0.0, iconst(0), iconst(0)
    )
    # no frame is defined: pass the momenta through (boosting by a null vector
    # gives garbage)
    none = selected_count == 0

    def boosted(i):
        p_ext_i = p_ext[i]
        p_i = boost([p_ext_i[j] for j in range(4)], p_boost, -1.0)
        # A single defining particle must be exactly at rest: the rounding residue of
        # boost() would otherwise make polarisation vectors depend on noise.
        # The energy is left untouched.
        at_rest = (selected_count == 1) & (i == selected_index)
        p_i = [p_i[0]] + [where(at_rest, 0.0, p_i[j]) for j in (1, 2, 3)]
        return [where(none, p_ext_i[j], p_i[j]) for j in range(4)]

    return generate(n, boosted)
