"""Multi-channel weights, ported from the C++ kernels (formerly
src/kernels/multichannel.hpp)."""

from ..dsl import (
    WRITTEN,
    Dim,
    Float,
    Int,
    Output,
    SingleFloat,
    SingleInt,
    Size,
    fold,
    generate,
    iconst,
    itof,
    kernel,
    loop,
    scan,
    when,
    where,
)

n, m, c, d, g, k = Dim("n"), Dim("m"), Dim("c"), Dim("d"), Dim("g"), Dim("k")


@kernel
def density_channel_weights(
    densities: Float[n], mask: Float[n]
) -> {"channel_weights": Float[n]}:
    # A density that is not a finite positive number (an inverse mapping that
    # failed) counts as zero: that channel cannot have produced the event.
    def step(i, norm, mask_count):
        density = densities[i]
        masked = mask[i] > 0.0
        valid = (density > 0.0) & (density < 1e300) & masked
        weight = where(valid, density, 0.0)
        norm = norm + weight
        mask_count = mask_count + where(masked, 1.0, 0.0)
        return (norm, mask_count), weight

    (norm, mask_count), weights = scan(n, step, (0.0, 0.0), into="channel_weights")
    # if all inverses failed numerically, uniform over the masked channels, so
    # that the weights stay a function of the event alone
    degenerate = norm == 0.0
    safe_norm = where(degenerate, 1.0, norm)
    uniform = 1.0 / where(mask_count > 0.0, mask_count, 1.0)
    return generate(
        n,
        lambda i: where(
            degenerate, where(mask[i] > 0.0, uniform, 0.0), weights[i] / safe_norm
        ),
    )


@kernel
def collect_channel_weights(
    amp2: Float[n], channel_indices: SingleInt[n], channel_count: Size[c]
) -> {"channel_weights": Float[c]}:
    channel_weights = Output("channel_weights")
    channel_count = c.value()
    loop(c, lambda i: channel_weights.set(i, 0.0))

    def add(i, norm):
        chan_index = channel_indices[i]
        amp2_val = amp2[i]

        def add_valid():
            channel_weights.add(chan_index, amp2_val)
            return norm + amp2_val

        # (indices that are not channels are skipped)
        valid = (chan_index >= 0) & (chan_index < channel_count)
        return when(valid, add_valid, norm)

    norm = fold(n, add, 0.0)
    # If all amplitudes vanish, norm == 0; use uniform weights instead of 0/0 = nan.
    degenerate = norm == 0.0
    safe_norm = where(degenerate, 1.0, norm)
    uniform_weight = 1.0 / itof(channel_count)
    loop(
        c,
        lambda i: channel_weights.set(
            i, where(degenerate, uniform_weight, channel_weights[i] / safe_norm)
        ),
    )
    return WRITTEN


@kernel
def sde2_channel_weights(
    invariants: Float[m],
    masses: SingleFloat[c, n],
    widths: SingleFloat[c, n],
    indices: SingleInt[c, n],
) -> {"channel_weights": Float[c]}:
    # TODO: MG has a special case here if tprid != 0. check what that is and if we need
    # it...
    def channel(i, channel_weights_norm):
        masses_i, widths_i, indices_i = masses[i], widths[i], indices[i]

        def propagator(j, prop_product):
            indices_ij = indices_i[j]
            mask = indices_ij == -1
            invar = invariants[where(mask, 0, indices_ij)]
            mass = masses_i[j]
            width = widths_i[j]
            tmp = invar - mass * mass
            tmp2 = mass * width
            return prop_product * where(mask, 1.0, tmp * tmp + tmp2 * tmp2)

        channel_weight = 1.0 / fold(n, propagator, 1.0)
        return (channel_weights_norm + channel_weight,), channel_weight

    (norm,), weights = scan(c, channel, (0.0,), into="channel_weights")
    return generate(c, lambda i: weights[i] / norm)


@kernel
def subchannel_weights(
    invariants: Float[m],
    masses: SingleFloat[c, n],
    widths: SingleFloat[c, n],
    indices: SingleInt[c, n],
    on_shell: SingleInt[c, n],
    group_sizes: SingleInt[g],
) -> {"channel_weights": Float[c]}:
    # the channels come in groups of group_sizes, each normalized to one
    channel_weights = Output("channel_weights")

    def group(group_index, start):
        group_size = group_sizes[group_index]

        def channel(j, channel_weights_norm):
            i = start + j

            def propagator(jj, channel_weight):
                mass = masses[i][jj]
                width = widths[i][jj]
                index = indices[i][jj]
                is_off_shell = on_shell[i][jj] == 0
                mask = (index == -1) | is_off_shell
                invar = invariants[where(mask, 0, index)]
                mass2 = mass * mass
                tmp = invar - mass2
                tmp2 = mass * width
                return channel_weight * where(
                    mask, 1.0, (mass2 * mass2 + tmp2 * tmp2) / (tmp * tmp + tmp2 * tmp2)
                )

            channel_weight = fold(n, propagator, 1.0)
            channel_weights.set(i, channel_weight)
            return channel_weights_norm + channel_weight

        channel_weights_norm = fold(group_size, channel, 0.0)
        loop(
            group_size,
            lambda j: channel_weights.set(
                start + j, channel_weights[start + j] / channel_weights_norm
            ),
        )
        return start + group_size

    fold(g, group, iconst(0))
    return WRITTEN


@kernel
def apply_subchannel_weights(
    channel_weights_in: Float[c],
    subchannel_weights: Float[n],
    channel_indices: SingleInt[d],
    subchannel_indices: SingleInt[d],
) -> {"channel_weights_out": Float[d]}:
    def weight(i):
        mask = subchannel_indices[i] == -1
        chan_weight = channel_weights_in[channel_indices[i]]
        subchan_weight = subchannel_weights[where(mask, 0, subchannel_indices[i])]
        return chan_weight * where(mask, 1.0, subchan_weight)

    return generate(d, weight)


@kernel
def compress_channel_weights(
    channel_index: Int, channel_weights: Float[n], keep_count: Size[k]
) -> {"chan_weight_values": Float[k], "chan_weight_indices": Int[k]}:
    chan_weight_values = Output("chan_weight_values")
    chan_weight_indices = Output("chan_weight_indices")
    keep_index = channel_index
    n_keep = k.value()

    def clear(i):
        chan_weight_values.set(i, 0.0)
        chan_weight_indices.set(i, -1)

    loop(n_keep - 1, clear)
    chan_weight_values.set(n_keep - 1, channel_weights[keep_index])
    chan_weight_indices.set(n_keep - 1, keep_index)

    # (no loop if n_keep == 1)
    def keep(i):
        value = where(i == keep_index, -1.0, channel_weights[i])
        low_mask = value > chan_weight_values[0]
        chan_weight_values.set(0, where(low_mask, value, chan_weight_values[0]))
        chan_weight_indices.set(0, where(low_mask, i, chan_weight_indices[0]))

        def swap(j):
            val1, val2 = chan_weight_values[j], chan_weight_values[j + 1]
            idx1, idx2 = chan_weight_indices[j], chan_weight_indices[j + 1]
            mask = val1 > val2
            chan_weight_values.set(j, where(mask, val2, val1))
            chan_weight_indices.set(j, where(mask, idx2, idx1))
            chan_weight_values.set(j + 1, where(mask, val1, val2))
            chan_weight_indices.set(j + 1, where(mask, idx1, idx2))

        loop(n_keep - 2, swap)

    loop(where(n_keep == 1, 0, n.value()), keep)
    return WRITTEN, WRITTEN


@kernel
def restore_channel_weights(
    chan_weight_values: Float[k], chan_weight_indices: Int[k], full_count: Size[n]
) -> {"channel_weights": Float[n]}:
    channel_weights = Output("channel_weights")
    epsilon = 1e-12
    loop(n, lambda i: channel_weights.set(i, epsilon))

    def add(i, sum):
        value = chan_weight_values[i]
        index = chan_weight_indices[i]
        channel_weights.add(where(index == -1, 0, index), value)
        return sum + value

    sum = fold(k, add, itof(n.value()) * epsilon)
    loop(n, lambda i: channel_weights.set(i, channel_weights[i] / sum))
    return WRITTEN


@kernel
def permute_momenta(
    momenta: Float[n, 4], permutations: SingleInt[m, n], index: Int
) -> {"output": Float[n, 4]}:
    perm = permutations[index]
    return generate(n, lambda i: momenta[perm[i]])
