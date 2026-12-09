"""Gathers and selections, ported from src/kernels/util.hpp. Indices that
differ per event are gathers in vector code; the generated backward kernels
add into the gathered entries (scatter_add in C++)."""

from ..dsl import (
    F32,
    IS,
    WRITTEN,
    Dim,
    F,
    I,
    Output,
    generate,
    kernel,
    loop,
    to_float32,
)

n, m, k = Dim("n"), Dim("m"), Dim("k")

# Kernels


@kernel
def gather(index: I, choices: F[n]) -> {"output": F}:
    return choices[index]


@kernel
def gather_int(index: I, choices: IS[n]) -> {"output": I}:
    return choices[index]


@kernel
def gather_vector(index: I, choices: F[n, m]) -> {"output": F[m]}:
    choice_i = choices[index]
    return generate(m, lambda j: choice_i[j])


@kernel
def select_int(input: I[n], indices: I[m]) -> {"output": I[m]}:
    return generate(m, lambda i: input[indices[i]])


@kernel
def select(input: F[n], indices: IS[m]) -> {"output": F[m]}:
    return generate(m, lambda i: input[indices[i]])


# select with a single-precision copy of the gathered entries
@kernel
def select_with_float32(
    input: F[n], indices: IS[m]
) -> {"output": F[m], "output32": F32[m]}:
    values = lambda i: input[indices[i]]  # noqa: E731
    return generate(m, values), generate(m, lambda i: to_float32(values(i)))


@kernel
def select_vector(input: F[n, k], indices: I[m]) -> {"output": F[m, k]}:
    output = Output("output")

    def row(i):
        input_i = input[indices[i]]
        loop(k, lambda j: output.set((i, j), input_i[j]))

    loop(m, row)
    return WRITTEN
