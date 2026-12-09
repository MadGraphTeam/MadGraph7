"""MadNIS loss kernels, ported from src/kernels/nn.hpp. Their backward kernels
are generated; stop_gradient reproduces the inputs the hand-written ones treat
as constants."""

from ..dsl import F, asinh, fabs, kernel, stop_gradient


@kernel
def madnis_abs_weight(f: F, q: F) -> dict(w=F):
    return fabs(f) / q


@kernel
def madnis_softclip(f: F, q: F, norm: F, threshold: F) -> dict(f_clip=F):
    factor = stop_gradient(q * norm * threshold)
    return factor * asinh(f / factor)


@kernel
def madnis_variance(f: F, g: F, q: F, mean: F) -> dict(w=F):
    diff = f / g - mean
    return g * diff * diff / q


@kernel
def madnis_single_channel_variance(var: F, abs_mean: F) -> dict(loss=F):
    return var / stop_gradient(abs_mean * abs_mean)
