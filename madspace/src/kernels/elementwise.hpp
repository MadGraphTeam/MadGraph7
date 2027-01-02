#pragma once

// The iteration space of the element-wise loops over whole tensors (copy,
// zero, add and the Adam step of the devices, cpu/elementwise.hpp and
// gpu/elementwise.cuh). Host code only.

#include <array>
#include <cstddef>
#include <stdexcept>

#include "madspace/driver/tensor.hpp"

namespace madspace {
namespace elementwise {

constexpr std::size_t max_dims = Sizes::max_size;

// Dimensions of the tensors, the first the batch dimension, which is the
// fastest in memory in the usual layout. A dimension is merged into the
// previous one where that is possible in every tensor, dimensions of size one
// are dropped. A tensor whose first dimension is not the batch size (a
// broadcast target) has stride zero there.
template <std::size_t N>
struct Layout {
    std::size_t ndim = 0;
    std::size_t shape[max_dims];
    std::size_t stride[N][max_dims];
    void* data[N];
};

template <std::size_t N>
Layout<N> layout(const std::array<const Tensor*, N>& tensors, std::size_t batch_size) {
    auto& shape = tensors[0]->shape();
    std::size_t ndim = shape.size();
    if (ndim == 0 || ndim > max_dims) {
        throw std::runtime_error("The number of dimensions must be between 1 and 4");
    }
    Layout<N> result;
    for (std::size_t t = 0; t < N; ++t) {
        result.data[t] = tensors[t]->data();
    }
    for (std::size_t d = 0; d < ndim; ++d) {
        std::size_t size = d == 0 ? batch_size : shape[d];
        std::size_t stride[N];
        for (std::size_t t = 0; t < N; ++t) {
            bool broadcast = d == 0 && tensors[t]->size(0) != batch_size;
            stride[t] = broadcast ? 0 : tensors[t]->stride()[d];
        }
        if (size == 1 && d != 0) {
            continue;
        }
        bool merge = result.ndim > 0;
        std::size_t last = result.ndim - 1;
        for (std::size_t t = 0; merge && t < N; ++t) {
            merge = stride[t] == result.stride[t][last] * result.shape[last];
        }
        if (merge) {
            result.shape[last] *= size;
        } else {
            result.shape[result.ndim] = size;
            for (std::size_t t = 0; t < N; ++t) {
                result.stride[t][result.ndim] = stride[t];
            }
            ++result.ndim;
        }
    }
    return result;
}

} // namespace elementwise
} // namespace madspace
