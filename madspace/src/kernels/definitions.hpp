#pragma once

#include "madspace/constants.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "../gpu/kernel_definitions.cuh"
#else
#include "../cpu/kernel_definitions.hpp"
#endif

namespace madspace {
namespace kernels {

inline constexpr double EPS2 = 1e-24;

template <typename T, int dim>
using FIn = typename T::template FIn<dim>;
template <typename T, int dim>
using IIn = typename T::template IIn<dim>;
template <typename T, int dim>
using FOut = typename T::template FOut<dim>;
template <typename T, int dim>
using IOut = typename T::template IOut<dim>;
template <typename T>
using FVal = typename T::FVal;
template <typename T>
using IVal = typename T::IVal;

} // namespace kernels
} // namespace madspace

// the hand-written kernels with the interface of the generated ones
#include "kg_view.hpp"
