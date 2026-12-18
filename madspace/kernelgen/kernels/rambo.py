"""Rambo On Diet, ported from the C++ kernels (formerly src/kernels/rambo.hpp).

The C++ loops end with a step that differs (the last particle pair, cum_m = 0);
here that step is peeled off the loop, and the outputs are assembled with
concat. The inverse loops run backwards, as in C++.
"""

from ..dsl import (
    EPS,
    PI,
    Dim,
    Float,
    atan2,
    concat,
    cos,
    fold,
    itof,
    kernel,
    max,
    pow,
    scan,
    sin,
    sqrt,
    table,
)
from .kinematics import boost, lsquare

n = Dim("n")
R = Float[3 * n - 4]
MOMENTA = Float[n, 4]

# constants and helper functions

# fitted parameters of the rational quadratic function to approximate
# the flat Rambo On Diet transformation
A_FIT_VALS = [
    2.0,
    2.7120013510837317,
    3.0845206333631006,
    3.313073324958275,
    3.4675119658060622,
    3.57883262988432,
    3.662872056324554,
    3.7285606321733686,
    3.781315678863016,
    3.82461375901416,
]

# weight prefactors computed as (pi/2)^(index+2) / Gamma(index+2)
# with index = n_particles - 3 from 0 to 9
RAMBO_WEIGHT_FACTOR = [
    2.4674011002723395,
    1.9378922925187385,
    1.014678031604192,
    0.39846313123083515,
    0.12518088458011775,
    0.03277227894723081,
    0.00735408219871541,
    0.0014439706630862378,
    0.00025202042373060593,
    3.958727558733292e-05,
]


def get_p0_from_momenta(p_out):
    def step(i, p0_0, p0_1, p0_2, p0_3):
        p_i = p_out[i]
        return p0_0 + p_i[0], p0_1 + p_i[1], p0_2 + p_i[2], p0_3 + p_i[3]

    return list(fold(n, step, 0.0, 0.0, 0.0, 0.0))


def map_romega_to_fourvector(q0, r_cos_theta, r_phi):
    phi = PI * (2.0 * r_phi - 1.0)
    cos_theta = 2.0 * r_cos_theta - 1.0
    sin_theta = sqrt(1.0 - cos_theta * cos_theta)
    return [q0, q0 * sin_theta * cos(phi), q0 * sin_theta * sin(phi), q0 * cos_theta]


def map_fourvector_to_romega(p_rest):
    px, py, pz = p_rest[1], p_rest[2], p_rest[3]
    phi = atan2(py, px)
    r_phi = (phi / PI + 1.0) / 2.0
    pmag = sqrt(px * px + py * py + pz * pz)
    cos_theta = pz / max(pmag, EPS)
    r_cos_theta = (cos_theta + 1.0) / 2.0
    return r_cos_theta, r_phi


def two_body_decay_factor_massless(cum_m_prev, cum_m):
    cum_m_prev_square = cum_m_prev * cum_m_prev
    return 1.0 / (8.0 * cum_m_prev_square) * (cum_m_prev_square - cum_m * cum_m)


def two_body_decay_factor(cum_m_prev, cum_m, m_prev):
    cum_m_prev_square = cum_m_prev * cum_m_prev
    mass_sum = cum_m + m_prev
    mass_diff = cum_m - m_prev
    return (
        1.0
        / (8.0 * cum_m_prev_square)
        * sqrt(
            (cum_m_prev_square - mass_sum * mass_sum)
            * (cum_m_prev_square - mass_diff * mass_diff)
        )
    )


def fast_rambo_r_to_u(r, index):
    a = table(A_FIT_VALS, index)  # index = m-1, m = n_part-2, ... , 1
    b = a - r * (a - 2.0)
    x = 2.0 * r / (b + sqrt(b * b + 4.0 * r * (1.0 - b)))
    u = pow(x, 1.0 / itof(2 * index + 2))
    xr = 1.0 - x
    det_denom = 1.0 + (a - 2.0) * x * xr
    det_x = (2.0 * x * xr + a * xr * xr) / (det_denom * det_denom)
    det = (1.0 - u * u) / det_x
    return u, det


def fast_rambo_u_to_r(u, index):
    a = table(A_FIT_VALS, index)  # index = m-1, m = n_part-2, ... , 1
    x = pow(u, itof(2 * index + 2))
    xr = 1.0 - x
    det_denom = 1.0 + (a - 2.0) * x * xr
    det_x = (2.0 * x * xr + a * xr * xr) / (det_denom * det_denom)
    det_inv = det_x / max(1.0 - u * u, EPS)
    r = (x * x + a * x * xr) / det_denom
    return r, det_inv


def fast_rambo_massless_body(r, e_cm, q):
    n_particles = n.value()
    det_tmp = table(RAMBO_WEIGHT_FACTOR, n_particles - 3)

    def decay(i, cum_m_prev, cum_m, q, r_cos_theta, r_phi):
        e_massless = (
            4.0 * cum_m_prev * two_body_decay_factor_massless(cum_m_prev, cum_m)
        )
        p_i = map_romega_to_fourvector(e_massless, r_cos_theta, r_phi)
        q_i = [sqrt(e_massless * e_massless + cum_m * cum_m), -p_i[1], -p_i[2], -p_i[3]]
        return boost(p_i, q, 1.0), boost(q_i, q, 1.0)

    def step(i, det_tmp, cum_u, cum_m_prev, *q):
        u, det_u = fast_rambo_r_to_u(r[3 * i + 2], n_particles - 3 - i)
        det_tmp = det_tmp * det_u
        cum_u = cum_u * u
        cum_m = e_cm * cum_u
        p_out_i, q = decay(i, cum_m_prev, cum_m, q, r[3 * i], r[3 * i + 1])
        return (det_tmp, cum_u, cum_m, *q), p_out_i

    (det_tmp, _, cum_m_prev, *q), p_out = scan(n - 2, step, (det_tmp, 1.0, e_cm, *q))
    # i = n - 2: the last two particles, cum_m = 0
    i = n_particles - 2
    p_out_last, q = decay(i, cum_m_prev, 0.0, q, r[3 * i], r[3 * i + 1])
    det = det_tmp * pow(e_cm, 2.0 * itof(n_particles) - 4.0)
    return concat(p_out, p_out_last, q), det


def fast_rambo_massless_body_inverse(p_out, e_cm):
    n_particles = n.value()
    det_tmp = 1.0 / table(RAMBO_WEIGHT_FACTOR, n_particles - 3)

    def parent(ii, q):
        # Reconstruct the parent system in the lab by adding p_i back
        p_i_lab = p_out[ii]
        q_parent = [q[k] + p_i_lab[k] for k in range(4)]
        # Parent invariant mass before removing particle ii
        cum_m_prev = sqrt(max(lsquare(q_parent), 0.0))
        # Invert angles: boost p_i to parent rest frame and extract angles
        p_i = boost(p_i_lab, q_parent, -1.0)
        return q_parent, cum_m_prev, map_fourvector_to_romega(p_i)

    # ii = n - 2 (reverse order), no u
    q = p_out[n_particles - 1]
    q, cum_m, (r_cos_last, r_phi_last) = parent(n_particles - 2, q)

    def step(ii, det_tmp, cum_m, *q):
        q_parent, cum_m_prev, (r_cos_theta, r_phi) = parent(ii, q)
        u = cum_m / cum_m_prev
        ri, det_ri = fast_rambo_u_to_r(u, n_particles - 3 - ii)
        det_tmp = det_tmp * det_ri
        # Step outward
        return (det_tmp, cum_m_prev, *q_parent), [r_cos_theta, r_phi, ri]

    (det_tmp, _, *_), r = scan(n - 2, step, (det_tmp, cum_m, *q), reverse=True)
    det = det_tmp / pow(e_cm, 2.0 * itof(n_particles) - 4.0)
    return concat(r, r_cos_last, r_phi_last), det


def total_mass_of(masses):
    return fold(n, lambda i, total: total + masses[i], 0.0)


def fast_rambo_massive_body(r, e_cm, masses, q):
    total_mass = total_mass_of(masses)
    e_cm_massless = e_cm - total_mass

    n_particles = n.value()
    det_tmp = table(RAMBO_WEIGHT_FACTOR, n_particles - 3)

    def decay(det_tmp, cum_m_prev, cum_k_prev, cum_m, cum_k, mass, q, i):
        rho_k = two_body_decay_factor_massless(cum_k_prev, cum_k)
        rho_m = two_body_decay_factor(cum_m_prev, cum_m, mass)
        det_tmp = det_tmp * rho_m / rho_k
        e_massless = 4.0 * cum_m_prev * rho_m
        p_i = map_romega_to_fourvector(e_massless, r[3 * i], r[3 * i + 1])
        p_i[0] = sqrt(e_massless * e_massless + mass * mass)
        q_i = [sqrt(e_massless * e_massless + cum_m * cum_m), -p_i[1], -p_i[2], -p_i[3]]
        return det_tmp, boost(p_i, q, 1.0), boost(q_i, q, 1.0), rho_m

    def step(i, det_tmp, cum_u, cum_m_prev, cum_k_prev, total_mass, *q):
        mass = masses[i]
        u, det_u = fast_rambo_r_to_u(r[3 * i + 2], n_particles - 3 - i)
        det_tmp = det_tmp * det_u
        cum_u = cum_u * u
        cum_k = e_cm_massless * cum_u
        total_mass = max(total_mass - mass, 0.0)
        cum_m = cum_k + total_mass
        det_tmp, p_out_i, q, _ = decay(
            det_tmp, cum_m_prev, cum_k_prev, cum_m, cum_k, mass, q, i
        )
        # i < n_particles - 2
        det_tmp = det_tmp * cum_m / cum_k
        return (det_tmp, cum_u, cum_m, cum_k, total_mass, *q), p_out_i

    init = (det_tmp, 1.0, e_cm, e_cm_massless, total_mass, *q)
    (det_tmp, _, cum_m_prev, cum_k_prev, _, *q), p_out = scan(n - 2, step, init)
    # i = n - 2: cum_k = 0, cum_m the mass of the last particle
    i = n_particles - 2
    det_tmp, p_out_last, q, _ = decay(
        det_tmp, cum_m_prev, cum_k_prev, masses[i + 1], 0.0, masses[i], q, i
    )
    det = det_tmp * pow(e_cm_massless, itof(2 * n_particles - 4))
    return concat(p_out, p_out_last, q), det


def fast_rambo_massive_body_inverse(p_out, e_cm, masses):
    n_particles = n.value()
    det_tmp = 1.0 / table(RAMBO_WEIGHT_FACTOR, n_particles - 3)

    total_mass = total_mass_of(masses)
    e_cm_massless = e_cm - total_mass

    def parent(ii, q, cum_m, suffix_mass_after):
        mass = masses[ii]
        cum_k = cum_m - suffix_mass_after
        # Reconstruct the parent system in the lab by adding p_i back
        p_i_lab = p_out[ii]
        q_parent = [q[k] + p_i_lab[k] for k in range(4)]
        # Parent invariant mass before removing particle ii
        cum_m_prev = sqrt(max(lsquare(q_parent), 0.0))
        suffix_mass_before = suffix_mass_after + mass
        cum_k_prev = cum_m_prev - suffix_mass_before
        return (
            mass,
            cum_k,
            p_i_lab,
            q_parent,
            cum_m_prev,
            suffix_mass_before,
            cum_k_prev,
        )

    def angles_and_det(det_tmp, p_i_lab, q_parent, cum_m_prev, cum_m, cum_k_prev,
                       cum_k, mass):  # fmt: skip
        # Invert the angular part: boost p_i to the parent rest frame
        p_i = boost(p_i_lab, q_parent, -1.0)
        r_cos_theta, r_phi = map_fourvector_to_romega(p_i)
        rho_k = two_body_decay_factor_massless(cum_k_prev, cum_k)
        rho_m = two_body_decay_factor(cum_m_prev, cum_m, mass)
        det_tmp = det_tmp * (rho_k / rho_m)
        return det_tmp, r_cos_theta, r_phi

    # Invert the u-mapping for all but the very last step (ii == n-2 has cum_k = 0
    # by construction): that step comes first, outside the loop
    q = p_out[n_particles - 1]
    cum_m = suffix_mass_after = masses[n_particles - 1]
    mass, cum_k, p_i_lab, q_parent, cum_m_prev, suffix_mass_before, cum_k_prev = parent(
        n_particles - 2, q, cum_m, suffix_mass_after
    )
    det_tmp, r_cos_last, r_phi_last = angles_and_det(
        det_tmp, p_i_lab, q_parent, cum_m_prev, cum_m, cum_k_prev, cum_k, mass
    )

    def step(ii, det_tmp, cum_m, suffix_mass_after, *q):
        mass, cum_k, p_i_lab, q_parent, cum_m_prev, suffix_mass_before, cum_k_prev = (
            parent(ii, q, cum_m, suffix_mass_after)
        )
        u = cum_k / cum_k_prev
        ri, det_ri = fast_rambo_u_to_r(u, n_particles - 3 - ii)
        det_tmp = det_tmp * det_ri
        det_tmp, r_cos_theta, r_phi = angles_and_det(
            det_tmp, p_i_lab, q_parent, cum_m_prev, cum_m, cum_k_prev, cum_k, mass
        )
        # ii < n_particles - 2
        det_tmp = det_tmp * (cum_k / cum_m)
        new = (det_tmp, cum_m_prev, suffix_mass_before, *q_parent)
        return new, [r_cos_theta, r_phi, ri]

    init = (det_tmp, cum_m_prev, suffix_mass_before, *q_parent)
    (det_tmp, *_), r = scan(n - 2, step, init, reverse=True)
    det = det_tmp / pow(e_cm_massless, 2.0 * itof(n_particles) - 4.0)
    return concat(r, r_cos_last, r_phi_last), det


# Kernels

# massless


@kernel
def fast_rambo_massless(
    r: R, e_cm: Float, p0: Float[4]
) -> {"p_out": MOMENTA, "det": Float}:
    return fast_rambo_massless_body(r, e_cm, p0)


@kernel
def fast_rambo_massless_inverse(
    p_out: MOMENTA, e_cm: Float
) -> {"r": R, "p0": Float[4], "det": Float}:
    p0 = get_p0_from_momenta(p_out)
    r, det = fast_rambo_massless_body_inverse(p_out, e_cm)
    return r, p0, det


@kernel
def fast_rambo_massless_com(r: R, e_cm: Float) -> {"p_out": MOMENTA, "det": Float}:
    return fast_rambo_massless_body(r, e_cm, [e_cm, 0.0, 0.0, 0.0])


# massive


@kernel
def fast_rambo_massive(
    r: R, e_cm: Float, masses: Float[n], p0: Float[4]
) -> {"p_out": MOMENTA, "det": Float}:
    return fast_rambo_massive_body(r, e_cm, masses, p0)


@kernel
def fast_rambo_massive_com(
    r: R, e_cm: Float, masses: Float[n]
) -> {"p_out": MOMENTA, "det": Float}:
    return fast_rambo_massive_body(r, e_cm, masses, [e_cm, 0.0, 0.0, 0.0])


@kernel
def fast_rambo_massive_inverse(
    p_out: MOMENTA, e_cm: Float, masses: Float[n]
) -> {"r": R, "p0": Float[4], "det": Float}:
    p0 = get_p0_from_momenta(p_out)
    r, det = fast_rambo_massive_body_inverse(p_out, e_cm, masses)
    return r, p0, det
