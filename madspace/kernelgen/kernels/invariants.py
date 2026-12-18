"""Invariant mappings, ported from the C++ kernels (formerly
src/kernels/invariants.hpp)."""

from ..dsl import Float, SingleFloat, atan, kernel, log, pow, tan, where


@kernel
def uniform_invariant(r: Float, s_min: Float, s_max: Float) -> dict(s=Float, gs=Float):
    gs = s_max - s_min
    return s_min + gs * r, gs


@kernel
def uniform_invariant_inverse(
    s: Float, s_min: Float, s_max: Float
) -> dict(r=Float, gs=Float):
    gs = 1.0 / (s_max - s_min)
    return (s - s_min) * gs, gs


@kernel
def breit_wigner_invariant(
    r: Float, mass: SingleFloat, width: SingleFloat, s_min: Float, s_max: Float
) -> dict(s=Float, gs=Float):
    m2 = mass * mass
    gm = mass * width
    y1 = atan((s_min - m2) / gm)
    y2 = atan((s_max - m2) / gm)
    dy21 = y2 - y1
    s = gm * tan(y1 + dy21 * r) + m2
    s_sub_m2 = s - m2
    return s, dy21 * (s_sub_m2 * s_sub_m2 + gm * gm) / gm


@kernel
def breit_wigner_invariant_inverse(
    s: Float, mass: SingleFloat, width: SingleFloat, s_min: Float, s_max: Float
) -> dict(r=Float, gs=Float):
    m2 = mass * mass
    gm = mass * width
    y1 = atan((s_min - m2) / gm)
    y2 = atan((s_max - m2) / gm)
    dy21 = y2 - y1
    s_sub_m2 = s - m2
    r = (atan(s_sub_m2 / gm) - y1) / dy21
    return r, gm / (dy21 * (s_sub_m2 * s_sub_m2 + gm * gm))


# Breit-Wigner density with its peak flattened: 1/((s-m^2)^2+(m*w)^2) outside
# the window (m -+ window*w)^2, and inside it the constant average of the two
# edge values. Used for the $-excluded propagators, whose matrix element
# vanishes in that window: the channel keeps a (flat) coverage of it without
# piling its points up at the pole.
def flat_window_segments(mass, width, window, s_min, s_max):
    m2 = mass * mass
    gm = mass * width
    e_lo = mass - window * width
    lo = where(e_lo > 0.0, e_lo * e_lo, 0.0)
    e_hi = mass + window * width
    hi = e_hi * e_hi
    a = where(lo < s_min, s_min, where(lo > s_max, s_max, lo))
    b = where(hi < s_min, s_min, where(hi > s_max, s_max, hi))
    d_lo, d_hi = lo - m2, hi - m2
    c = 0.5 * (1.0 / (d_lo * d_lo + gm * gm) + 1.0 / (d_hi * d_hi + gm * gm))
    y_min = atan((s_min - m2) / gm)
    y_a = atan((a - m2) / gm)
    y_b = atan((b - m2) / gm)
    y_max = atan((s_max - m2) / gm)
    w1 = (y_a - y_min) / gm
    w2 = c * (b - a)
    w_tot = w1 + w2 + (y_max - y_b) / gm
    return m2, gm, a, b, c, y_min, y_b, w1, w2, w_tot


@kernel
def flat_window_breit_wigner_invariant(
    r: Float,
    mass: SingleFloat,
    width: SingleFloat,
    window: SingleFloat,
    s_min: Float,
    s_max: Float,
) -> dict(s=Float, gs=Float):
    m2, gm, a, b, c, y_min, y_b, w1, w2, w_tot = flat_window_segments(
        mass, width, window, s_min, s_max
    )
    t = r * w_tot
    s_bw_lo = gm * tan(y_min + t * gm) + m2
    s_flat = a + (t - w1) / c
    s_bw_hi = gm * tan(y_b + (t - w1 - w2) * gm) + m2
    in_lo = t < w1
    in_flat = t < w1 + w2
    s = where(in_lo, s_bw_lo, where(in_flat, s_flat, s_bw_hi))
    d = s - m2
    f = where(
        in_lo, 1.0 / (d * d + gm * gm), where(in_flat, c, 1.0 / (d * d + gm * gm))
    )
    return s, w_tot / f


@kernel
def flat_window_breit_wigner_invariant_inverse(
    s: Float,
    mass: SingleFloat,
    width: SingleFloat,
    window: SingleFloat,
    s_min: Float,
    s_max: Float,
) -> dict(r=Float, gs=Float):
    m2, gm, a, b, c, y_min, y_b, w1, w2, w_tot = flat_window_segments(
        mass, width, window, s_min, s_max
    )
    d = s - m2
    y = atan(d / gm)
    bw = 1.0 / (d * d + gm * gm)
    in_lo = s < a
    in_flat = s < b
    cdf = where(
        in_lo,
        (y - y_min) / gm,
        where(in_flat, w1 + c * (s - a), w1 + w2 + (y - y_b) / gm),
    )
    f = where(in_lo, bw, where(in_flat, c, bw))
    return cdf / w_tot, f / w_tot


@kernel
def stable_invariant(
    r: Float, mass: SingleFloat, s_min: Float, s_max: Float
) -> dict(s=Float, gs=Float):
    m2 = mass * mass - 1e-2
    q_max = s_max - m2
    q_min = s_min - m2
    s = pow(q_max, r) * pow(q_min, 1.0 - r) + m2
    return s, (s - m2) * log(q_max / q_min)


@kernel
def stable_invariant_inverse(
    s: Float, mass: SingleFloat, s_min: Float, s_max: Float
) -> dict(r=Float, gs=Float):
    m2 = mass * mass - 1e-2
    q_max = s_max - m2
    q_min = s_min - m2
    q = s - m2
    log_q_max_min = log(q_max / q_min)
    return log(q / q_min) / log_q_max_min, 1.0 / (q * log_q_max_min)


@kernel
def stable_invariant_nu(
    r: Float, mass: SingleFloat, nu: SingleFloat, s_min: Float, s_max: Float
) -> dict(s=Float, gs=Float):
    m2 = mass * mass - 1e-2
    q_max = s_max - m2
    q_min = s_min - m2
    power = 1.0 - nu
    qmaxpow = pow(q_max, power)
    qminpow = pow(q_min, power)
    s = pow(r * qmaxpow + (1.0 - r) * qminpow, 1.0 / power) + m2
    return s, (qmaxpow - qminpow) * pow(s - m2, nu) / power


@kernel
def stable_invariant_nu_inverse(
    s: Float, mass: SingleFloat, nu: SingleFloat, s_min: Float, s_max: Float
) -> dict(r=Float, gs=Float):
    m2 = mass * mass - 1e-2
    q = s - m2
    q_max = s_max - m2
    q_min = s_min - m2
    power = 1.0 - nu
    qpow = pow(q, power)
    qmaxpow = pow(q_max, power)
    qminpow = pow(q_min, power)
    dqpow = qmaxpow - qminpow
    return (qpow - qminpow) / dqpow, power / (dqpow * pow(q, nu))
