#pragma once

#include "../kinematics.hpp"

namespace madspace {
namespace kernels {

// The event of an MC@NLO point as MadFKS writes it: pick_unweight_contr of
// fks_singular.f picks one S event (one flavor of the Born) or one H event
// (one FKS configuration and real flavor) with the probability of its absolute
// value among all events of the point, and the event keeps the sign of the
// picked one. The S event takes the Born, its momentum fractions, the hard
// shower scale and the Born flow, the H event the event of its configuration,
// its shower scale and the colors of the Born flow on the side drawn for it.
// The scales and alpha_s are those of the Born for the S event and of the
// event of the configuration for the H event, and so are the starting scales
// of the color lines of MC@NLO-Delta.
template <typename T>
KERNELSPEC void kernel_mcatnlo_event(
    FIn<T, 1> s_weights,
    FIn<T, 2> h_weights,
    FIn<T, 0> r,
    FIn<T, 2> born_momenta,
    FIn<T, 0> born_x1,
    FIn<T, 0> born_x2,
    FIn<T, 3> momenta,
    FIn<T, 1> x1,
    FIn<T, 1> x2,
    IIn<T, 0> color_flow,
    IIn<T, 1> h_sides,
    FIn<T, 0> scale_hard,
    FIn<T, 1> h_scales,
    FIn<T, 1> born_scales,
    FIn<T, 2> event_scales,
    FIn<T, 0> born_alpha_s,
    FIn<T, 1> event_alpha_s,
    FIn<T, 2> born_lines,
    FIn<T, 3> h_lines,
    FOut<T, 0> sign_out,
    IOut<T, 0> type_out,
    IOut<T, 0> flavor_out,
    IOut<T, 0> color_out,
    FOut<T, 2> momenta_out,
    FOut<T, 0> x1_out,
    FOut<T, 0> x2_out,
    FOut<T, 0> shower_scale_out,
    FOut<T, 0> ren_scale_out,
    FOut<T, 0> fact_scale1_out,
    FOut<T, 0> fact_scale2_out,
    FOut<T, 0> alpha_s_out,
    FOut<T, 2> lines_out
) {
    const int f = static_cast<int>(s_weights.size());
    const int k = static_cast<int>(h_weights.size());
    const int rr = k > 0 ? static_cast<int>(h_weights[0].size()) : 0;
    const int n = static_cast<int>(born_momenta.size());
    const int m = static_cast<int>(momenta_out.size());

    auto weight_of = [&](int index) {
        return index < f
            ? FVal<T>(s_weights[index])
            : FVal<T>(h_weights[(index - f) / rr][(index - f) % rr]);
    };
    const int count = f + k * rr;
    FVal<T> total = 0.;
    for (int index = 0; index < count; ++index) {
        total = total + fabs(weight_of(index));
    }
    // the first event whose cumulative absolute weight exceeds r times the
    // total, the last nonzero one where rounding leaves none
    int picked = -1, last = -1;
    FVal<T> target = FVal<T>(r) * total, cumulative = 0.;
    for (int index = 0; index < count; ++index) {
        FVal<T> w = fabs(weight_of(index));
        if (w == 0.) {
            continue;
        }
        last = index;
        cumulative = cumulative + w;
        if (picked < 0 && cumulative > target) {
            picked = index;
        }
    }
    if (picked < 0) {
        picked = last;
    }
    FVal<T> sign = 0.;
    if (picked >= 0) {
        sign = weight_of(picked) > 0. ? 1. : -1.;
    }
    sign_out = sign;

    int flow = int(color_flow);
    if (picked < f) {
        // the S event, also where the point has no event
        int flavor = picked < 0 ? 0 : picked;
        type_out = 0;
        flavor_out = flavor;
        color_out = flow;
        for (int a = 0; a < m; ++a) {
            for (int i = 0; i < 4; ++i) {
                momenta_out[a][i] = a < n ? FVal<T>(born_momenta[a][i]) : FVal<T>(0.);
            }
            for (int s = 0; s < 2; ++s) {
                lines_out[a][s] = a < n ? FVal<T>(born_lines[a][s]) : FVal<T>(0.);
            }
        }
        x1_out = born_x1;
        x2_out = born_x2;
        shower_scale_out = scale_hard;
        ren_scale_out = born_scales[0];
        fact_scale1_out = born_scales[1];
        fact_scale2_out = born_scales[2];
        alpha_s_out = born_alpha_s;
        return;
    }
    int c = (picked - f) / rr, flavor = (picked - f) % rr;
    type_out = 1 + c;
    flavor_out = flavor;
    color_out = 2 * flow + int(h_sides[c]);
    for (int a = 0; a < m; ++a) {
        for (int i = 0; i < 4; ++i) {
            momenta_out[a][i] = momenta[c][a][i];
        }
        for (int s = 0; s < 2; ++s) {
            lines_out[a][s] = h_lines[c][a][s];
        }
    }
    x1_out = x1[c];
    x2_out = x2[c];
    shower_scale_out = h_scales[c];
    ren_scale_out = event_scales[c][0];
    fact_scale1_out = event_scales[c][1];
    fact_scale2_out = event_scales[c][2];
    alpha_s_out = event_alpha_s[c];
}

} // namespace kernels
} // namespace madspace
