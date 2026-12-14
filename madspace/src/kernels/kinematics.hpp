#pragma once

#include "definitions.hpp"

namespace madspace {
namespace kernels {

// The four-momentum helpers of the hand-written kernels (mlm.hpp, merging.hpp)

template <typename T>
struct FourMom {
    KERNELSPEC FVal<T>& operator[](int i) { return p[i]; }
    KERNELSPEC const FVal<T>& operator[](int i) const { return p[i]; }
    FVal<T> p[4];
};

template <typename T>
KERNELSPEC FourMom<T> load_mom(FIn<T, 1> p) {
    return {p[0], p[1], p[2], p[3]};
}

template <typename T>
KERNELSPEC FVal<T> lsquare(FourMom<T> p) {
    return p[0] * p[0] - p[1] * p[1] - p[2] * p[2] - p[3] * p[3];
}

template <typename T>
KERNELSPEC FVal<T> esquare(FourMom<T> p) {
    return p[1] * p[1] + p[2] * p[2] + p[3] * p[3];
}

template <typename T>
KERNELSPEC FVal<T> ldot(FourMom<T> p1, FourMom<T> p2) {
    return p1[0] * p2[0] - p1[1] * p2[1] - p1[2] * p2[2] - p1[3] * p2[3];
}

template <typename T>
KERNELSPEC FVal<T> edot(FourMom<T> p1, FourMom<T> p2) {
    return p1[1] * p2[1] + p1[2] * p2[2] + p1[3] * p2[3];
}

template <typename T>
KERNELSPEC FourMom<T> rotate_inverse(FourMom<T> p, FourMom<T> q) {
    auto qq = sqrt(max(esquare<T>(q), FVal<T>(1e-300)));
    auto neg = q[3] < 0.;
    auto a = where(neg, -q[1], q[1]) / qq;
    auto b = q[2] / qq;
    auto c = where(neg, -q[3], q[3]) / qq;
    auto h = 1. / (1. + c);
    auto px = where(neg, -p[1], p[1]);
    auto pz = where(neg, -p[3], p[3]);
    return {
        p[0],
        (1. - a * a * h) * px - a * b * h * p[2] - a * pz,
        -a * b * h * px + (1. - b * b * h) * p[2] - b * pz,
        a * px + b * p[2] + c * pz
    };
}

template <typename T>
KERNELSPEC FourMom<T> boost(FourMom<T> k, FourMom<T> p_boost, FVal<T> sign) {
    // numerically more stable than the commonly used form
    auto p2_boost = lsquare<T>(p_boost);
    auto rsq = sqrt(max(EPS2, p2_boost));
    auto k_dot_p = k[1] * p_boost[1] + k[2] * p_boost[2] + k[3] * p_boost[3];
    auto e = (k[0] * p_boost[0] + sign * k_dot_p) / rsq;
    auto c1 = sign * (k[0] + e) / (rsq + p_boost[0]);
    return FourMom<T>{
        e, k[1] + c1 * p_boost[1], k[2] + c1 * p_boost[2], k[3] + c1 * p_boost[3]
    };
}

} // namespace kernels
} // namespace madspace
