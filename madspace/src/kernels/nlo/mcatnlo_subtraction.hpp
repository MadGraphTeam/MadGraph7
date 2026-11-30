#pragma once

#include "fks_subtraction.hpp"

namespace madspace {
namespace kernels {

// The no-emission probability of MC@NLO without the Sudakov of MC@NLO-Delta,
// bogus_probne_fun of montecarlocounter.f in its default mode 2: one minus
// emscafun((10 - q) / 9.5, 2), zero below q = 0.5 GeV and one above 10 GeV.
template <typename T>
KERNELSPEC FVal<T> mcatnlo_bogus_probne(FVal<T> q) {
    FVal<T> x = (10. - q) / 9.5;
    FVal<T> c = min(max(x, FVal<T>(0.)), FVal<T>(1.));
    FVal<T> u = c * c * c * c, v = (1. - c) * (1. - c) * (1. - c) * (1. - c);
    FVal<T> emsca =
        where(x <= 0., FVal<T>(0.), where(x >= 1., FVal<T>(1.), u / (u + v)));
    return 1. - emsca;
}

// One FKS history of MC@NLO split into its S and H parts, as
// compute_native_NLOPS_weights with compute_MC_subt_term and
// compute_real_emission of fks_singular.f: with the no-emission probability
// P (bogus_probne_fun of q_MC, or that of MC@NLO-Delta with options[2]), the
// real (types 1 and 11), the MC counterterm of each connection times
// the H function of fks_Hij, the symmetry factor, P and the luminosity factor
// of get_mc_lum (types 13 and 12) and the counterterms of the G replacement
// times (1 - G_s) P for the soft one and (1 - G_c) (1 - G_s) P for the
// collinear ones (types 8 to 10 and the MC parts of 4 to 6). The MC
// counterterm of an incoming emitter j takes the luminosity at x_j / z of
// the Born, with the factor (1 - xi) / z, zero above x = 1.
template <typename T>
KERNELSPEC void kernel_mcatnlo_subtraction(
    FIn<T, 2> p,
    FIn<T, 0> weight,
    FIn<T, 0> xi,
    FIn<T, 0> x1,
    FIn<T, 0> x2,
    FIn<T, 1> real,
    FIn<T, 1> soft,
    FIn<T, 1> collinear,
    FIn<T, 1> soft_collinear,
    FIn<T, 1> soft_mc,
    FIn<T, 1> collinear_mc,
    FIn<T, 1> soft_collinear_mc,
    FIn<T, 2> mc,
    FIn<T, 1> z,
    FIn<T, 1> g_factors,
    FIn<T, 0> q_mc,
    FIn<T, 0> probne_in,
    IIn<T, 0> index,
    ISIn<T, 1> fks_i,
    ISIn<T, 1> fks_j,
    ISIn<T, 1> h_function,
    ISIn<T, 1> beam,
    FSIn<T, 1> symmetry,
    FSIn<T, 1> options,
    FOut<T, 0> probne_out,
    FOut<T, 1> real_h,
    FOut<T, 1> real_s,
    FOut<T, 1> soft_h,
    FOut<T, 1> soft_s,
    FOut<T, 1> collinear_h,
    FOut<T, 1> collinear_s,
    FOut<T, 1> soft_collinear_h,
    FOut<T, 1> soft_collinear_s,
    FOut<T, 2> mc_out,
    FOut<T, 1> mc_x1,
    FOut<T, 1> mc_x2
) {
    double h_one = single_value(options[0]), h_a = single_value(options[1]);
    FVal<T> probne = single_value(options[2]) != 0.
        ? FVal<T>(probne_in)
        : mcatnlo_bogus_probne<T>(FVal<T>(q_mc));
    FVal<T> replace_s = (1. - FVal<T>(g_factors[0])) * probne;
    FVal<T> replace_c = (1. - FVal<T>(g_factors[1])) * replace_s;
    auto with_event = FVal<T>(weight) > 0.;
    auto total = fks_incoming_sum<T>(p, 2);
    probne_out = probne;
    for (std::size_t o = 0; o < real.size(); ++o) {
        FVal<T> r = real[o];
        real_h[o] = probne * r;
        real_s[o] = (1. - probne) * r;
        FVal<T> s = replace_s * FVal<T>(soft_mc[o]);
        soft_h[o] = -s;
        soft_s[o] = s + FVal<T>(soft[o]);
        FVal<T> c = replace_c * FVal<T>(collinear_mc[o]);
        collinear_h[o] = -c;
        collinear_s[o] = c + FVal<T>(collinear[o]);
        FVal<T> sc = replace_c * FVal<T>(soft_collinear_mc[o]);
        soft_collinear_h[o] = sc;
        soft_collinear_s[o] = FVal<T>(soft_collinear[o]) - sc;
    }
    for_each_value(IVal<T>(index), [&](std::size_t c, BVal<T> lanes) {
        double sym = single_value(symmetry[c]);
        me_int_t b = single_index(beam[c]);
        // fks_Hij: h_damp of E_i / (E_i + E_j) in the partonic frame for a
        // gluon i off a final-state gluon j, one otherwise
        FVal<T> h = 1.;
        if (single_index(h_function[c]) != 0) {
            auto pi = load_mom<T>(p[single_index(fks_i[c])]);
            auto pj = load_mom<T>(p[single_index(fks_j[c])]);
            FVal<T> e_i = ldot<T>(pi, total), e_j = ldot<T>(pj, total);
            h = fks_h_damp<T>(e_i / (e_i + e_j), h_one, h_a);
        }
        for (std::size_t k = 0; k < z.size(); ++k) {
            FVal<T> zk = z[k];
            auto connected = with_event & (zk > 0.);
            FVal<T> safe_z = where(connected, zk, FVal<T>(1.));
            // get_mc_lum: the event of the shower has x_j / z
            FVal<T> xa = x1, xb = x2, factor = 1.;
            if (b == 1 || b == 2) {
                FVal<T> x = (b == 1 ? xa : xb) / safe_z;
                factor = where(x > 1., FVal<T>(0.), (1. - FVal<T>(xi)) / safe_z);
                x = min(x, FVal<T>(1.));
                if (b == 1) {
                    xa = x;
                } else {
                    xb = x;
                }
            }
            masked_store(mc_x1[k], lanes, xa);
            masked_store(mc_x2[k], lanes, xb);
            FVal<T> f = where(connected, sym * h * factor * probne, FVal<T>(0.));
            for (std::size_t o = 0; o < real.size(); ++o) {
                masked_store(
                    mc_out[k][o],
                    lanes,
                    where(connected, f * FVal<T>(mc[k][o]), FVal<T>(0.))
                );
            }
        }
    });
}

} // namespace kernels
} // namespace madspace
