#pragma once

#include "madspace/driver/tensor.hpp"

#include <cmath>

// The scalar helpers of the hand-written kernels and of the generated scalar
// code (kernelgen/), which calls them unqualified.

#define KERNELSPEC

namespace madspace {
namespace kernels {

inline double where(bool condition, double val_true, double val_false) {
    return condition ? val_true : val_false;
}
inline float where(bool condition, float val_true, float val_false) {
    return condition ? val_true : val_false;
}
inline me_int_t where(bool condition, me_int_t val_true, me_int_t val_false) {
    return condition ? val_true : val_false;
}
inline double min(double arg1, double arg2) { return arg1 < arg2 ? arg1 : arg2; }
inline double max(double arg1, double arg2) { return arg1 > arg2 ? arg1 : arg2; }
inline float min(float arg1, float arg2) { return arg1 < arg2 ? arg1 : arg2; }
inline float max(float arg1, float arg2) { return arg1 > arg2 ? arg1 : arg2; }
inline std::size_t single_index(me_int_t arg) { return arg; }

using std::acos;
using std::asinh;
using std::atan;
using std::atan2;
using std::atanh;
using std::cos;
using std::cosh;
using std::erf;
using std::exp;
using std::expm1;
using std::fabs;
using std::fma;
using std::log;
using std::log1p;
using std::pow;
using std::sin;
using std::sinh;
using std::sqrt;
using std::tan;
using std::tanh;

using std::isnan;


} // namespace kernels
} // namespace madspace
