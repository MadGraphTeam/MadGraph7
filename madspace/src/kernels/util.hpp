#pragma once

#include "definitions.hpp"

namespace madspace {
namespace kernels {

template <typename T>
KERNELSPEC void kernel_argsort(FIn<T, 1> in, IOut<T, 1> out) {
    for (std::size_t i = 0; i < in.size(); ++i) {
        out[i] = i;
    }
    for (std::size_t i = 1; i < in.size(); ++i) {
        std::size_t index = out[i];
        FVal<T> ref = in[index];
        std::size_t j = i;
        for (; j > 0 && in[out[j - 1]] > ref; --j) {
            out[j] = out[j - 1];
        }
        out[j] = index;
    }
}

} // namespace kernels
} // namespace madspace
