"""Cuts, ported from src/kernels/cuts.hpp."""

from ..dsl import FS, Dim, F, fold, isnan, kernel, where

n = Dim("n")

# Kernels


@kernel
def cut_unphysical(w_in: F, p: F[n, 4], x1: F, x2: F) -> {"w_out": F}:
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
def cut_one(obs: F, min: FS, max: FS) -> {"w": F}:
    return where((obs < min) | (obs > max), 0.0, 1.0)


# The window [min, max] is a single pair of scalars applied to every observable of
# the vector.
@kernel
def cut_all(obs: F[n], min: FS, max: FS) -> {"w": F}:
    def step(i, cut):
        obs_i = obs[i]
        return where((obs_i < min) | (obs_i > max), 0.0, cut)

    return fold(n, step, 1.0)


@kernel
def cut_any(obs: F[n], min: FS, max: FS) -> {"w": F}:
    def step(i, cut):
        obs_i = obs[i]
        return where((obs_i < min) | (obs_i > max), cut, 1.0)

    return fold(n, step, 0.0)
