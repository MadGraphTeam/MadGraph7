"""Scale choices, ported from the C++ kernels (formerly src/kernels/scale.hpp)."""

from ..dsl import Dim, Float, fold, kernel, max, sqrt

n = Dim("n")
MOMENTA = Float[n, 4]
SCALE = {"scale": Float}

# Helper functions


def transverse_mass(momenta):
    # Sum over final-state particles (index >= 2) of sqrt(E^2 - pz^2), not squared.
    def step(i, mt_sum):
        p = momenta[i + 2]
        return mt_sum + sqrt(max(0.0, p[0] * p[0] - p[3] * p[3]))

    return fold(n.value() - 2, step, 0.0)


# Kernels


@kernel
def scale_transverse_energy(momenta: MOMENTA) -> SCALE:
    def step(i, et_sum):
        p = momenta[i + 2]
        pt2 = p[1] * p[1] + p[2] * p[2]
        p2 = pt2 + p[3] * p[3]
        return et_sum + p[0] * sqrt(pt2 / p2)

    return fold(n.value() - 2, step, 0.0)


@kernel
def scale_transverse_mass(momenta: MOMENTA) -> SCALE:
    return transverse_mass(momenta)


@kernel
def scale_half_transverse_mass(momenta: MOMENTA) -> SCALE:
    return 0.5 * transverse_mass(momenta)


@kernel
def scale_partonic_energy(momenta: MOMENTA) -> SCALE:
    e_tot = momenta[0][0] + momenta[1][0]
    pz_tot = momenta[0][3] + momenta[1][3]
    return sqrt(e_tot * e_tot - pz_tot * pz_tot)
