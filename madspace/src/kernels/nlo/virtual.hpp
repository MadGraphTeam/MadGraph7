#pragma once

#include "../kinematics.hpp"

namespace madspace {
namespace kernels {

// The approximation of the finite part of the virtual by the logarithms of the
// invariants of the Born, that of VirtTrickSurrogate = 2 of MadFKS
// (virtual_surrogate.f90), and by the Coulomb singularity of massive pairs at their
// threshold: per NLO order the sum of its coefficients times the features B (summed
// over the Born orders), the sums over the pairs k < l of B_kl L_kl, of B_kl L_kl^2
// and of B_kl (1 / beta_kl - 1) with the color-correlated Born B_kl, L_kl =
// log(|2 p_k.p_l| / mu_R^2) and the relative velocity beta_kl, one for a massless
// particle, and then B L_kl and B L_kl^2 of each pair.
template <typename T>
KERNELSPEC void kernel_virtual_approximation(
    FIn<T, 2> momenta,
    FIn<T, 1> born,
    FIn<T, 3> color_correlated,
    FIn<T, 0> ren_scale,
    FIn<T, 2> coefficients,
    FOut<T, 1> approximation,
    FOut<T, 1> features
) {
    std::size_t n = momenta.size();
    FVal<T> born_sum = 0., dipoles = 0., dipoles_squared = 0., coulomb = 0.;
    for (std::size_t b = 0; b < born.size(); ++b) {
        born_sum = born_sum + born[b];
    }
    // (scales and invariants vanish at points without a weight only)
    FVal<T> mu2 = max(FVal<T>(ren_scale) * FVal<T>(ren_scale), 1e-300);
    std::size_t feature = 4;
    for (std::size_t k = 0; k < n; ++k) {
        auto p_k = load_mom<T>(momenta[k]);
        for (std::size_t l = k + 1; l < n; ++l) {
            auto p_l = load_mom<T>(momenta[l]);
            FVal<T> invariant = max(fabs(2. * ldot<T>(p_k, p_l)), 1e-300);
            FVal<T> logarithm = log(invariant / mu2);
            // (rounding leaves masses of 1e-8 of the energies)
            FVal<T> mass_k = 2. * fabs(lsquare<T>(p_k)) / invariant;
            FVal<T> mass_l = 2. * fabs(lsquare<T>(p_l)) / invariant;
            FVal<T> beta = sqrt(max(1. - mass_k * mass_l, 1e-12));
            FVal<T> link = 0.;
            for (std::size_t b = 0; b < born.size(); ++b) {
                link = link + color_correlated[b][k][l];
            }
            dipoles = dipoles + link * logarithm;
            dipoles_squared = dipoles_squared + link * logarithm * logarithm;
            coulomb = coulomb + link * (1. / beta - 1.);
            features[feature] = born_sum * logarithm;
            features[feature + 1] = born_sum * logarithm * logarithm;
            feature += 2;
        }
    }
    features[0] = born_sum;
    features[1] = dipoles;
    features[2] = dipoles_squared;
    features[3] = coulomb;
    for (std::size_t o = 0; o < approximation.size(); ++o) {
        FVal<T> sum = 0.;
        for (std::size_t a = 0; a < features.size(); ++a) {
            sum = sum + coefficients[o][a] * features[a];
        }
        approximation[o] = sum;
    }
}

} // namespace kernels
} // namespace madspace
