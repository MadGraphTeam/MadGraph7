#pragma once

// The GPU kernels and launch functions of the hand-written kernels that the
// runtime calls through a KgSpec, as the generated ones (see
// kernels/kg_view.hpp): one thread per batch entry. The specs are written by
// generate_headers.py (handwritten_kernels.inc).

#include "../kernels/definitions.hpp"
#include "kernelgen_types.cuh"

namespace madspace {
namespace gpu {

// number of arguments of a hand-written kernel: only those are passed to it
template <auto kernel>
constexpr int kg_handwritten_n_args =
    kernels::detail::KgEventCall<decltype(kernel)>::n_params;

template <auto kernel>
__global__ void kg_handwritten_kernel(
    const KgArgsN<kg_handwritten_n_args<kernel>> args,
    std::size_t begin,
    std::size_t end
) {
    std::size_t b = begin + std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= end) {
        return;
    }
    kernels::kg_call_event<kernel>(args.args, b);
}

template <auto kernel>
void kg_handwritten_launch(
    const KgArgs& args, std::size_t batch_size, KgStream stream
) {
    kg_launch_kernel<kg_handwritten_n_args<kernel>>(
        kg_handwritten_kernel<kernel>, args, batch_size, 1, stream
    );
}

} // namespace gpu
} // namespace madspace
