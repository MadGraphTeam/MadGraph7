#pragma once

// Element-wise kernels over whole tensors (copy, zero, add, the Adam step of
// the device), with plain typed pointers, one thread per element and the batch
// index the fastest, as in the usual layout.

#include <array>
#include <cstddef>
#include <utility>

#include "../kernels/elementwise.hpp"
#include "tensor.cuh"

namespace madspace {
namespace gpu {

namespace detail {

template <typename Op, typename... T, std::size_t... I>
__device__ void elementwise_apply(
    const Op& op,
    const elementwise::Layout<sizeof...(T)>& l,
    std::size_t index,
    std::index_sequence<I...>
) {
    constexpr std::size_t n = sizeof...(T);
    std::size_t offset[n] = {};
    for (std::size_t d = 0; d < l.ndim; ++d) {
        std::size_t i = index % l.shape[d];
        index /= l.shape[d];
        for (std::size_t t = 0; t < n; ++t) {
            offset[t] += i * l.stride[t][d];
        }
    }
    op(static_cast<T*>(l.data[I])[offset[I]]...);
}

template <typename Op, typename... T>
__global__ void elementwise_kernel(
    Op op, elementwise::Layout<sizeof...(T)> layout, std::size_t total_count
) {
    std::size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= total_count) {
        return;
    }
    elementwise_apply<Op, T...>(op, layout, index, std::index_sequence_for<T...>{});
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
    launch_kernel(
        detail::elementwise_kernel<Op, T...>, total_count, stream, op, layout, total_count
    );
}

} // namespace gpu
} // namespace madspace
