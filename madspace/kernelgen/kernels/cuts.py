"""Cuts, ported from the C++ kernels (formerly src/kernels/cuts.hpp)."""

from ..dsl import Dim, Float, SingleFloat, fold, isnan, kernel, where

n = Dim("n")

# Kernels


# gcc vectorizes the loop over the momenta for unit strides, which the momenta
# of an event do not have in the batch-minor layout: the versioned loop costs
# about 30 instructions per event in the scalar code (15% slower)
@kernel(autovectorize=False)
def cut_unphysical(
    w_in: Float, p: Float[n, 4], x1: Float, x2: Float
) -> {"w_out": Float}:
    def step(i, w):
        p_i = p[i]
        for j in range(4):
            w = where(isnan(p_i[j]), 0.0, w)
        return w

    w = fold(n, step, where(isnan(w_in), 0.0, w_in))
    return where(
        (x1 < 0.0) | (x1 > 1.0) | isnan(x1) | (x2 < 0.0) | (x2 > 1.0) | isnan(x2),
        0.0,
        w,
    )


@kernel
def cut_one(obs: Float, min: SingleFloat, max: SingleFloat) -> {"w": Float}:
    return where((obs < min) | (obs > max), 0.0, 1.0)


# The window [min, max] is a single pair of scalars applied to every observable of
# the vector.
@kernel
def cut_all(obs: Float[n], min: SingleFloat, max: SingleFloat) -> {"w": Float}:
    def step(i, cut):
        obs_i = obs[i]
        return where((obs_i < min) | (obs_i > max), 0.0, cut)

    return fold(n, step, 1.0)


@kernel
def cut_any(obs: Float[n], min: SingleFloat, max: SingleFloat) -> {"w": Float}:
    def step(i, cut):
        obs_i = obs[i]
        return where((obs_i < min) | (obs_i > max), cut, 1.0)

    return fold(n, step, 0.0)
