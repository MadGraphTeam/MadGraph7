#pragma once

// The scalar functions of the hand-written kernels that the runtime calls
// through a KgSpec, as the generated ones (see kernels/kg_view.hpp). The specs
// are written by generate_headers.py (handwritten_kernels.inc).

#include "../kernels/definitions.hpp"
#include "kernelgen.hpp"

namespace madspace {
namespace cpu {

template <auto kernel>
std::size_t
kg_handwritten_scalar(const KgArg* args, std::size_t begin, std::size_t end) {
    for (std::size_t b = begin; b < end; ++b) {
        kernels::kg_call_event<kernel>(args, b);
    }
    return end;
}

} // namespace cpu
} // namespace madspace
