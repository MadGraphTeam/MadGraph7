"""Observables, ported from the C++ kernels (formerly src/kernels/observables.hpp)."""

from ..dsl import (
    EPS,
    PI,
    Dim,
    Float,
    acos,
    atan2,
    fabs,
    kernel,
    log,
    max,
    min,
    sqrt,
    where,
)
from .kinematics import lsquare

P = Float[..., 4]
OBS = {"obs": Float[...]}

# Helper functions


def eta(p):
    px, py, pz = p[1], p[2], p[3]
    p_mag = sqrt(px * px + py * py + pz * pz)
    eta = 0.5 * log((p_mag + pz) / (p_mag - pz))
    return where(p_mag < EPS, 99.0, eta)


def delta_phi(p1, p2):
    dphi = atan2(p1[2], p1[1]) - atan2(p2[2], p2[1])
    dphi = where(dphi >= PI, dphi - 2 * PI, dphi)
    dphi = where(dphi < -PI, dphi + 2 * PI, dphi)
    return dphi


# Kernels


@kernel
def obs_e(p: P) -> OBS:
    return p[0]


@kernel
def obs_px(p: P) -> OBS:
    return p[1]


@kernel
def obs_py(p: P) -> OBS:
    return p[2]


@kernel
def obs_pz(p: P) -> OBS:
    return p[3]


@kernel
def obs_mass(p: P) -> OBS:
    return sqrt(max(lsquare(p), 0.0))


@kernel
def obs_pt(p: P) -> OBS:
    return sqrt(p[1] * p[1] + p[2] * p[2])


@kernel
def obs_p_mag(p: P) -> OBS:
    return sqrt(p[1] * p[1] + p[2] * p[2] + p[3] * p[3])


@kernel
def obs_phi(p: P) -> OBS:
    return atan2(p[2], p[1])


@kernel
def obs_theta(p: P) -> OBS:
    px, py, pz = p[1], p[2], p[3]
    return acos(min(1.0, max(-1.0, pz / sqrt(px * px + py * py + pz * pz))))


@kernel
def obs_y(p: P) -> OBS:
    e, pz = p[0], p[3]
    return 0.5 * log((e + pz) / (e - pz))


@kernel
def obs_y_abs(p: P) -> OBS:
    e, pz = p[0], p[3]
    return fabs(0.5 * log((e + pz) / (e - pz)))


@kernel
def obs_eta(p: P) -> OBS:
    return eta(p)


@kernel
def obs_eta_abs(p: P) -> OBS:
    return fabs(eta(p))


@kernel
def obs_delta_eta(p1: P, p2: P) -> OBS:
    return eta(p1) - eta(p2)


@kernel
def obs_delta_phi(p1: P, p2: P) -> OBS:
    return delta_phi(p1, p2)


@kernel
def obs_delta_r(p1: P, p2: P) -> OBS:
    deta = eta(p1) - eta(p2)
    dphi = delta_phi(p1, p2)
    return sqrt(deta * deta + dphi * dphi)


@kernel
def obs_pair_mass(p1: P, p2: P) -> OBS:
    p_sum = [p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2], p1[3] + p2[3]]
    return sqrt(max(lsquare(p_sum), 0.0))


@kernel
def obs_sqrt_s(p_ext: Float[Dim("n"), 4]) -> {"obs": Float}:
    p_tot = [p_ext[0][k] + p_ext[1][k] for k in range(4)]
    return sqrt(max(lsquare(p_tot), 0.0))
