#pragma once

// The hand-written kernels: those that kernelgen/ does not generate, called
// through a KgSpec like the generated ones (kg_view.hpp), and the activations
// of the fused matmuls.

#include "merging.hpp"
#include "mlm.hpp"
#include "nn.hpp"
#include "util.hpp"
