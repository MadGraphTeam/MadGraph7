"""Elementwise math, ported from src/kernels/math.hpp. The backward kernels are
generated."""

from ..dsl import F, I, fabs, kernel, log, max, min, positive_pow, sqrt, where

X = F[...]


@kernel(name="add")
def add_(in1: X, in2: X) -> {"out": X}:
    return in1 + in2


@kernel
def add_int(in1: I[...], in2: I[...]) -> {"out": I[...]}:
    return in1 + in2


@kernel(name="sub")
def sub_(in1: X, in2: X) -> {"out": X}:
    return in1 - in2


@kernel(name="div")
def div_(in1: X, in2: X) -> {"out": X}:
    return in1 / in2


@kernel(name="sqrt")
def sqrt_(in1: X) -> {"out": X}:
    return sqrt(where(in1 > 0.0, in1, 0.0))


@kernel(name="square")
def square_(in1: X) -> {"out": X}:
    return in1 * in1


@kernel(name="log")
def log_(in1: X) -> {"out": X}:
    return log(where(in1 > 0.0, in1, 1.0))


@kernel(name="pow")
def pow_(in1: X, in2: X) -> {"out": X}:
    # A non-positive base gives zero (see positive_pow). Same convention as
    # kernel_sqrt above.
    return positive_pow(in1, in2)


@kernel(name="min")
def min_(in1: X, in2: X) -> {"out": X}:
    return min(in1, in2)


@kernel(name="max")
def max_(in1: X, in2: X) -> {"out": X}:
    return max(in1, in2)


@kernel(name="abs")
def abs_(input: X) -> {"out": X}:
    return fabs(input)
