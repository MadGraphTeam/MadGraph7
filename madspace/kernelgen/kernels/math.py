"""Elementwise math, ported from the C++ kernels (formerly src/kernels/math.hpp). The
backward kernels are generated."""

from ..dsl import (
    Dim,
    Float,
    Int,
    fabs,
    fold,
    generate,
    iconst,
    kernel,
    log,
    max,
    min,
    positive_pow,
    sqrt,
    where,
)

X = Float[...]


@kernel(name="add")
def add_(in1: X, in2: X) -> {"out": X}:
    return in1 + in2


@kernel
def add_int(in1: Int[...], in2: Int[...]) -> {"out": Int[...]}:
    return in1 + in2


@kernel(name="sub")
def sub_(in1: X, in2: X) -> {"out": X}:
    return in1 - in2


@kernel(name="mul", precisions=("float32", "float64"))
def mul_(in1: X, in2: X) -> {"out": X}:
    return in1 * in2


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


n = Dim("n")
m = Dim("m")


@kernel
def reduce_sum(in1: Float[..., n]) -> {"out": Float[...]}:
    return fold(n, lambda i, s: s + in1[i], 0.0)


@kernel
def reduce_sum_vector(in1: Float[..., n, m]) -> {"out": Float[..., m]}:
    return generate(m, lambda i: fold(n, lambda j, s: s + in1[j][i], 0.0))


@kernel
def reduce_product(in1: Float[n]) -> {"out": Float}:
    return fold(n, lambda i, p: p * in1[i], 1.0)


@reduce_product.backward
def reduce_product_backward(in1, out_grad):
    # hand-written: a generated one would keep the partial products of the loop
    def step(i, product, zero_count):
        val = in1[i]
        zero_val = val == 0.0
        product = product * where(zero_val & (zero_count == 0), 1.0, val)
        zero_count = zero_count + where(zero_val, iconst(1), iconst(0))
        return product, zero_count

    product, zero_count = fold(n, step, 1.0, iconst(0))
    zero_product = where(zero_count == 0, product, 0.0)

    def grad(i):
        val = in1[i]
        return out_grad * where(val == 0.0, product, zero_product / val)

    return generate(n, grad)
