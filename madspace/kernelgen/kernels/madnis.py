"""MadNIS loss kernels, ported from src/kernels/nn.hpp. Their backward kernels
are generated; stop_gradient reproduces the inputs the hand-written ones treat
as constants."""

from ..dsl import Dim, F, asinh, fabs, fold, kernel, sqrt, stop_gradient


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


c = Dim("c")


@kernel
def madnis_multi_channel_variance(vars: F[c], abs_means: F[c]) -> dict(loss=F):
    std_sum, abs_mean_sum = fold(
        c,
        lambda i, s, a: (s + sqrt(vars[i] + 1e-15), a + abs_means[i]),
        0.0,
        0.0,
    )
    std_sum_norm = std_sum / stop_gradient(abs_mean_sum)
    return std_sum_norm * std_sum_norm
