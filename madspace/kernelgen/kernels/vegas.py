"""VEGAS grids, ported from the C++ kernels (formerly src/kernels/vegas.hpp). The yaml
iterates over the dimensions of the grid like the batch (dims: 2); here the kernels loop
over them, in the scalar code outside the batch loop (batch_inner) as the hand-written
kernels did: per dimension, the bins of one row of the grid. gcc vectorizes the search
over the bins in vegas_inverse (a conditional reduction), which is slower for the few
bins of a grid: not in this kernel."""

from ..dsl import (
    Dim,
    Float,
    SingleFloat,
    fold,
    ftoi,
    iconst,
    itof,
    kernel,
    max,
    min,
    scan,
    where,
)

n, b = Dim("n"), Dim("b")


@kernel(batch_inner=True)
def vegas_forward(
    input: Float[n], grid: SingleFloat[n, b]
) -> {"output": Float[n], "det": Float[n]}:
    def dim(i):
        grid_i, input_i = grid[i], input[i]
        bin_count_f = itof(b.value() - 1)
        # clamped: input 1 (or NaN) must not read past the last bin
        bin_index_f = min(max(input_i * bin_count_f, 0.0), bin_count_f - 1.0)
        bin_index = ftoi(bin_index_f)
        bin_index_rounded = itof(bin_index)
        left_edge = grid_i[bin_index]
        right_edge = grid_i[bin_index + 1]
        bin_size = right_edge - left_edge
        output = left_edge + (input_i * bin_count_f - bin_index_rounded) * bin_size
        det = bin_count_f * bin_size
        return (), [output, det]

    _, seq = scan(n, dim)
    return seq.part(0), seq.part(1)


@kernel(batch_inner=True, autovectorize=False)
def vegas_inverse(
    input: Float[n], grid: SingleFloat[n, b]
) -> {"output": Float[n], "det": Float[n]}:
    def dim(i):
        grid_i, input_i = grid[i], input[i]
        bin_count = b.value() - 1
        bin_count_f = itof(bin_count)
        bin_index = fold(
            bin_count,
            lambda k, bin_index: where(input_i >= grid_i[k], k, bin_index),
            iconst(0),
        )
        left_edge = grid_i[bin_index]
        right_edge = grid_i[bin_index + 1]
        bin_size = right_edge - left_edge
        output = (itof(bin_index) + (input_i - left_edge) / bin_size) / bin_count_f
        det = 1.0 / (bin_count_f * bin_size)
        return (), [output, det]

    _, seq = scan(n, dim)
    return seq.part(0), seq.part(1)
