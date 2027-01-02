"""MadNIS loss kernels, ported from the C++ kernels (formerly src/kernels/nn.hpp). Their
backward kernels are generated; stop_gradient reproduces the inputs the hand-written
ones treat as constants."""

from ..dsl import Dim, Float, asinh, fabs, fold, kernel, sqrt, stop_gradient


@kernel
def madnis_abs_weight(f: Float, q: Float) -> dict(w=Float):
    return fabs(f) / q


@kernel
def madnis_softclip(
    f: Float, q: Float, norm: Float, threshold: Float
) -> dict(f_clip=Float):
    factor = stop_gradient(q * norm * threshold)
    return factor * asinh(f / factor)


@kernel
def madnis_variance(f: Float, g: Float, q: Float, mean: Float) -> dict(w=Float):
    diff = f / g - mean
    return g * diff * diff / q


@kernel
def madnis_single_channel_variance(var: Float, abs_mean: Float) -> dict(loss=Float):
    return var / stop_gradient(abs_mean * abs_mean)


c = Dim("c")


@kernel
def madnis_multi_channel_variance(
    vars: Float[c], abs_means: Float[c]
) -> dict(loss=Float):
    std_sum, abs_mean_sum = fold(
        c,
        lambda i, s, a: (s + sqrt(vars[i] + 1e-15), a + abs_means[i]),
        0.0,
        0.0,
    )
    std_sum_norm = std_sum / stop_gradient(abs_mean_sum)
    return std_sum_norm * std_sum_norm
