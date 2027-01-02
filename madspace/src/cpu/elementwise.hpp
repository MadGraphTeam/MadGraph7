#pragma once

// Element-wise loops over whole tensors (copy, zero, add, the Adam step of the
// device), with plain typed pointers. The batch dimension is the innermost
// loop, contiguous in the usual layout, which the compiler vectorizes.

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../kernels/elementwise.hpp"

namespace madspace {
namespace cpu {

namespace detail {

template <typename... T, typename Op, std::size_t... I>
void elementwise_run(
    const elementwise::Layout<sizeof...(T)>& l,
    Op& op,
    std::size_t begin,
    std::size_t end,
    std::index_sequence<I...>
) {
    // the dimensions after the batch, padded to three loops
    std::size_t shape[3] = {1, 1, 1};
    std::size_t stride[sizeof...(T)][3] = {};
    for (std::size_t d = 1; d < l.ndim; ++d) {
        shape[d - 1] = l.shape[d];
        for (std::size_t t = 0; t < sizeof...(T); ++t) {
            stride[t][d - 1] = l.stride[t][d];
        }
    }
    for (std::size_t i3 = 0; i3 < shape[2]; ++i3) {
        for (std::size_t i2 = 0; i2 < shape[1]; ++i2) {
            for (std::size_t i1 = 0; i1 < shape[0]; ++i1) {
                auto ptr = [&](auto index_const) {
                    constexpr std::size_t t = decltype(index_const)::value;
                    using P = std::tuple_element_t<t, std::tuple<T...>>;
                    return static_cast<P*>(l.data[t]) + i1 * stride[t][0] +
                        i2 * stride[t][1] + i3 * stride[t][2];
                };
                std::tuple<T*...> base{
                    ptr(std::integral_constant<std::size_t, I>{})...
                };
                for (std::size_t i0 = begin; i0 < end; ++i0) {
                    op(std::get<I>(base)[i0 * l.stride[I][0]]...);
                }
            }
        }
    }
}

} // namespace detail

// Calls op(element...) for every element of the tensors, which have the same
// shape up to a first dimension of size one (broadcast, which needs
// single_job when written). T: the element types of the tensors.
template <typename... T, typename Op, typename D>
void elementwise_foreach(
    std::array<const Tensor*, sizeof...(T)> tensors,
    std::size_t batch_size,
    const D& device,
    bool single_job,
    Op op
) {
    if (batch_size == 0) {
        return;
    }
    auto layout = elementwise::layout(tensors, batch_size);
    device.foreach (
        layout.shape[0],
        [layout, op](std::size_t count, std::size_t offset) mutable {
            detail::elementwise_run<T...>(
                layout, op, offset, offset + count, std::index_sequence_for<T...>{}
            );
        },
        single_job
    );
}

} // namespace cpu
} // namespace madspace
