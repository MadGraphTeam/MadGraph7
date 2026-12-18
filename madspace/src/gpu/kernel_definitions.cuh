#pragma once

#include "gpu_abstraction.cuh"
#include "tensor.cuh"

#define KERNELSPEC __device__ //__forceinline__

namespace madspace {
namespace kernels {

inline __device__ double where(bool condition, double val_true, double val_false) {
    return condition ? val_true : val_false;
}
inline __device__ float where(bool condition, float val_true, float val_false) {
    return condition ? val_true : val_false;
}
inline __device__ double min(double arg1, double arg2) {
    return arg1 < arg2 ? arg1 : arg2;
}
inline __device__ double max(double arg1, double arg2) {
    return arg1 > arg2 ? arg1 : arg2;
}
inline __device__ float min(float arg1, float arg2) {
    return arg1 < arg2 ? arg1 : arg2;
}
inline __device__ float max(float arg1, float arg2) {
    return arg1 > arg2 ? arg1 : arg2;
}

using ::asinh;
using ::atan2;
using ::cosh;
using ::erf;
using ::exp;
using ::expm1;
using ::fabs;
using ::log;
using ::log1p;
using ::pow;
using ::sin;
using ::sinh;
using ::sqrt;

} // namespace kernels
} // namespace madspace
