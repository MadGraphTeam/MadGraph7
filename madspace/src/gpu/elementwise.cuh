#pragma once

// Element-wise kernels over whole tensors (copy, zero, add, the Adam step of
// the device), with plain typed pointers, one thread per element and the batch
// index the fastest, as in the usual layout.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "../kernels/elementwise.hpp"
#include "tensor.cuh"

namespace madspace {
namespace gpu {

namespace detail {

// ndim: the number of merged dimensions, known at compile time so that a
// contiguous tensor (one dimension) needs no division; I: the index type,
// 32 bits where the tensors are small enough (64-bit division is slow)
template <int ndim, typename I, typename Op, typename... T, std::size_t... J>
__device__ void elementwise_apply(
    const Op& op,
    const elementwise::Layout<sizeof...(T)>& l,
    I index,
    std::index_sequence<J...>
) {
    constexpr std::size_t n = sizeof...(T);
    I offset[n] = {};
#pragma unroll
    for (int d = 0; d < ndim; ++d) {
        I i = index;
        if (d < ndim - 1) {
            I shape = static_cast<I>(l.shape[d]);
            i = index % shape;
            index /= shape;
        }
#pragma unroll
        for (std::size_t t = 0; t < n; ++t) {
            offset[t] += i * static_cast<I>(l.stride[t][d]);
        }
    }
    op(static_cast<T*>(l.data[J])[offset[J]]...);
}

template <int ndim, typename I, typename Op, typename... T>
__global__ void elementwise_kernel(
    Op op, elementwise::Layout<sizeof...(T)> layout, std::size_t total_count
) {
    std::size_t index = std::size_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (index >= total_count) {
        return;
    }
    elementwise_apply<ndim, I, Op, T...>(
        op, layout, static_cast<I>(index), std::index_sequence_for<T...>{}
    );
}

template <int ndim, typename I, typename Op, typename... T>
void elementwise_launch(
    Op op,
    const elementwise::Layout<sizeof...(T)>& layout,
    std::size_t total_count,
    gpuStream_t stream
) {
    launch_kernel(
        elementwise_kernel<ndim, I, Op, T...>,
        total_count,
        stream,
        op,
        layout,
        total_count
    );
}

template <typename I, typename Op, typename... T>
void elementwise_dispatch(
    Op op,
    const elementwise::Layout<sizeof...(T)>& layout,
    std::size_t total_count,
    gpuStream_t stream
) {
    switch (layout.ndim) {
    case 1:
        elementwise_launch<1, I, Op, T...>(op, layout, total_count, stream);
        break;
    case 2:
        elementwise_launch<2, I, Op, T...>(op, layout, total_count, stream);
        break;
    case 3:
        elementwise_launch<3, I, Op, T...>(op, layout, total_count, stream);
        break;
    default:
        elementwise_launch<elementwise::max_dims, I, Op, T...>(
            op, layout, total_count, stream
        );
    }
}

} // namespace detail

// Calls op(element...) for every element of the tensors, which have the same
// shape up to a first dimension of size one (broadcast: only read). T: the
// element types of the tensors.
template <typename... T, typename Op>
void elementwise_foreach(
    std::array<const Tensor*, sizeof...(T)> tensors,
    std::size_t batch_size,
    gpuStream_t stream,
    Op op
) {
    if (batch_size == 0) {
        return;
    }
    auto layout = elementwise::layout(tensors, batch_size);
    std::size_t total_count = 1;
    for (std::size_t d = 0; d < layout.ndim; ++d) {
        total_count *= layout.shape[d];
    }
    if (total_count == 0) {
        return;
    }
    // the largest offset fits into 32 bits if every element offset does
    std::size_t max_offset = 0;
    for (std::size_t t = 0; t < sizeof...(T); ++t) {
        std::size_t offset = 0;
        for (std::size_t d = 0; d < layout.ndim; ++d) {
            offset += (layout.shape[d] - 1) * layout.stride[t][d];
        }
        max_offset = std::max(max_offset, offset);
    }
    if (total_count <= UINT32_MAX && max_offset <= UINT32_MAX) {
        detail::elementwise_dispatch<std::uint32_t, Op, T...>(
            op, layout, total_count, stream
        );
    } else {
        detail::elementwise_dispatch<std::size_t, Op, T...>(
            op, layout, total_count, stream
        );
    }
}

} // namespace gpu
} // namespace madspace
