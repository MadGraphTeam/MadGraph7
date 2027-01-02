#pragma once

#include "device.hpp"
#include "madspace/driver/tensor.hpp"

#include <tuple>

namespace madspace {
namespace cpu {

// Calls func for every entry of the views, over the batch range and the
// dimensions after the batch (batch_gather and batch_scatter)
template <auto func, int dims, typename... V>
inline void nested_for(std::size_t batch_size, std::size_t batch_offset, V... views) {
    std::size_t end_index = batch_offset + batch_size;
    auto& first_view = std::get<0>(std::tie(views...));
    if constexpr (dims == 0) {
        func(views...);
    } else if constexpr (dims == 1) {
        for (std::size_t i = batch_offset; i < end_index; ++i) {
            func(views[i]...);
        }
    } else if constexpr (dims == 2) {
        auto size1 = first_view.size(1);
        for (std::size_t j = 0; j < size1; ++j) {
            for (std::size_t i = batch_offset; i < end_index; ++i) {
                func(views.get(i, j)...);
            }
        }
    } else if constexpr (dims == 3) {
        auto size1 = first_view.size(1);
        auto size2 = first_view.size(2);
        for (std::size_t k = 0; k < size2; ++k) {
            for (std::size_t j = 0; j < size1; ++j) {
                for (std::size_t i = batch_offset; i < end_index; ++i) {
                    func(views.get(i, j, k)...);
                }
            }
        }
    } else if constexpr (dims == 4) {
        auto size1 = first_view.size(1);
        auto size2 = first_view.size(2);
        auto size3 = first_view.size(3);
        for (std::size_t l = 0; l < size3; ++l) {
            for (std::size_t k = 0; k < size2; ++k) {
                for (std::size_t j = 0; j < size1; ++j) {
                    for (std::size_t i = batch_offset; i < end_index; ++i) {
                        func(views.get(i, j, k, l)...);
                    }
                }
            }
        }
    }
}

template <auto func, int dims, typename... V>
inline void nested_for_nobatch(V... views) {
    if constexpr (dims == 0) {
        func(views...);
    } else {
        auto& first_view = std::get<0>(std::tie(views...));
        nested_for<func, dims>(first_view.size(0), 0, views...);
    }
}

} // namespace cpu
} // namespace madspace
