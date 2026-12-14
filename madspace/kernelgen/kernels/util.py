"""Gathers and selections, ported from the C++ kernels (formerly src/kernels/util.hpp).
Indices that differ per event are gathers in vector code; the generated backward kernels
add into the gathered entries (scatter_add in C++)."""

from ..dsl import (
    WRITTEN,
    Dim,
    Float,
    Float32,
    Int,
    Output,
    SingleInt,
    generate,
    kernel,
    loop,
    to_float32,
)

n, m, k = Dim("n"), Dim("m"), Dim("k")

# Kernels


@kernel
def gather(index: Int, choices: Float[n]) -> {"output": Float}:
    return choices[index]


@kernel
def gather_int(index: Int, choices: SingleInt[n]) -> {"output": Int}:
    return choices[index]


@kernel
def gather_vector(index: Int, choices: Float[n, m]) -> {"output": Float[m]}:
    choice_i = choices[index]
    return generate(m, lambda j: choice_i[j])


@kernel
def select_int(input: Int[n], indices: Int[m]) -> {"output": Int[m]}:
    return generate(m, lambda i: input[indices[i]])


@kernel
def select(input: Float[n], indices: SingleInt[m]) -> {"output": Float[m]}:
    return generate(m, lambda i: input[indices[i]])


# select with a single-precision copy of the gathered entries
@kernel
def select_with_float32(
    input: Float[n], indices: SingleInt[m]
) -> {"output": Float[m], "output32": Float32[m]}:
    output, output32 = Output("output"), Output("output32")

    def entry(i):
        value = input[indices[i]]
        output.set(i, value)
        output32.set(i, to_float32(value))

    loop(m, entry)
    return WRITTEN, WRITTEN


@kernel
def select_vector(input: Float[n, k], indices: Int[m]) -> {"output": Float[m, k]}:
    output = Output("output")

    def row(i):
        input_i = input[indices[i]]
        loop(k, lambda j: output.set((i, j), input_i[j]))

    loop(m, row)
    return WRITTEN
