#pragma once

#include "../kinematics.hpp"

namespace madspace {
namespace kernels {

// MC@NLO-Delta of MadFKS (compute_delta of montecarlocounter.f with
// mcatnlo_delta_scales.f90): the no-emission probability of the Born of an
// FKS configuration from the Sudakov form factors of PYTHIA8 between the
// starting scales of the S event and the stopping scales that the real
// emission gives, and the starting scales of the shower of the H event.

// the Sudakov types of the tables of pysudakov (setSudType): 1 for an
// initial-state emitter, 2 for a final-state one with a final-state partner,
// 4 with an initial-state partner
constexpr int MCATNLO_SUDAKOV_FLAVORS = 7;

// dot4 of mcatnlo_delta_scales.f90, in the order of the Vec4 of PYTHIA8
template <typename T>
KERNELSPEC FVal<T> mcatnlo_delta_dot(const FVal<T>* a, const FVal<T>* b) {
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
}

// pythia_pt_lund of mcatnlo_delta_scales.f90 (History::pTLund of PYTHIA8 in
// its runtimeAMCATNLOInterface mode): the evolution pT of the emission of e
// off the radiator r with the recoiler k, with PYTHIA's sentinel values.
// Returns 0, 1 for bad input or 2 where the kinematics give no value.
template <typename T>
KERNELSPEC int mcatnlo_pt_lund(
    const FVal<T>* pr,
    const FVal<T>* pe,
    const FVal<T>* pk,
    int id_rad,
    int id_emt,
    bool rad_final,
    bool rec_final,
    FVal<T> charm_mass,
    FVal<T> bottom_mass,
    FVal<T>& t
) {
    constexpr int ok = 0, numerical = 2;
    int a_rad = id_rad < 0 ? -id_rad : id_rad, a_emt = id_emt < 0 ? -id_emt : id_emt;
    FVal<T> q[4], r[4], total[4];
    t = 0.;
    FVal<T> qsq;
    if (rad_final) {
        for (int i = 0; i < 4; ++i) {
            q[i] = pr[i] + pe[i];
        }
        qsq = mcatnlo_delta_dot<T>(q, q);
    } else {
        for (int i = 0; i < 4; ++i) {
            q[i] = pr[i] - pe[i];
        }
        qsq = -mcatnlo_delta_dot<T>(q, q);
    }
    if (fabs(qsq) < 1e-6) {
        t = 1e-6;
        return ok;
    }
    FVal<T> mr2 = mcatnlo_delta_dot<T>(pr, pr), me2 = mcatnlo_delta_dot<T>(pe, pe);
    FVal<T> mb2 = 0.;
    if (a_rad != 21 && a_rad != 22 && a_emt != 24 && a_rad != a_emt) {
        mb2 = mr2;
    } else if (a_emt != 24 && !rad_final && a_rad == 21 && a_emt != 21) {
        mb2 = me2;
    }
    FVal<T> pt2;
    if (rad_final) {
        for (int i = 0; i < 4; ++i) {
            r[i] = pk[i];
        }
        if (!rec_final) {
            for (int i = 0; i < 4; ++i) {
                total[i] = pr[i] + pk[i] + pe[i];
            }
            FVal<T> mfinal2 = mcatnlo_delta_dot<T>(total, total);
            FVal<T> mar2 = mfinal2 - 2. * qsq + 2. * mb2;
            if (qsq > mar2) {
                t = 1e10;
                return ok;
            }
            if (mar2 - mb2 == 0.) {
                return numerical;
            }
            FVal<T> ratio = (qsq - mb2) / (mar2 - mb2);
            if (1. + ratio == 0.) {
                return numerical;
            }
            FVal<T> rescale = (1. - ratio) / (1. + ratio);
            for (int i = 0; i < 4; ++i) {
                r[i] = r[i] * rescale;
            }
        }
        for (int i = 0; i < 4; ++i) {
            total[i] = pr[i] + r[i] + pe[i];
        }
        FVal<T> mdip2 = mcatnlo_delta_dot<T>(total, total);
        FVal<T> discriminant = (qsq - mr2 - me2) * (qsq - mr2 - me2) - 4. * mr2 * me2;
        if (mdip2 == 0. || discriminant <= 0.) {
            return numerical;
        }
        FVal<T> x1 = 2. * mcatnlo_delta_dot<T>(total, pr) / mdip2;
        FVal<T> x2 = 2. * mcatnlo_delta_dot<T>(total, r) / mdip2;
        FVal<T> lambda13 = sqrt(discriminant);
        FVal<T> k1 = (qsq - lambda13 + (me2 - mr2)) / (2. * qsq);
        FVal<T> k3 = (qsq - lambda13 - (me2 - mr2)) / (2. * qsq);
        if (1. - k1 - k3 == 0. || 2. - x2 == 0.) {
            return numerical;
        }
        FVal<T> z = 1. / (1. - k1 - k3) * (x1 / (2. - x2) - k3);
        pt2 = z * (1. - z) * (qsq - mb2);
    } else {
        for (int i = 0; i < 4; ++i) {
            q[i] = pr[i] - pe[i] + pk[i];
        }
        FVal<T> qbr2 = mcatnlo_delta_dot<T>(q, q);
        for (int i = 0; i < 4; ++i) {
            q[i] = pr[i] + pk[i];
        }
        FVal<T> qar2 = mcatnlo_delta_dot<T>(q, q);
        if (qbr2 < 0.) {
            t = 1e-5;
            return ok;
        }
        if (qar2 == 0.) {
            return numerical;
        }
        FVal<T> z = qbr2 / qar2;
        pt2 = (1. - z) * qsq;
        FVal<T> mh2 = 0.;
        if ((a_rad == 4 || a_emt == 4) && a_rad != a_emt) {
            mh2 = charm_mass * charm_mass;
        } else if ((a_rad == 5 || a_emt == 5) && a_rad != a_emt) {
            mh2 = bottom_mass * bottom_mass;
        }
        if (pt2 < 2. * mh2) {
            pt2 = (qsq + mh2) * (1. - qbr2 / qar2);
        }
    }
    if (pt2 < 0.) {
        t = 1e-6;
    } else if (pt2 <= 1.7976931348623157e308) {
        t = sqrt(pt2);
    } else {
        return numerical;
    }
    return ok;
}

// dfint of CERNLIB in one of its dimensions: the knot below x (the first or
// the second to last outside of the knots, which extrapolates linearly) and
// the fraction of the interval up to x
template <typename T>
KERNELSPEC void
mcatnlo_dfint_knot(FVal<T> x, FIn<T, 1> knots, int& index, FVal<T>& eta) {
    int count = static_cast<int>(knots.size());
    int low = -1, high = count;
    while (high - low > 1) {
        int middle = (low + high) / 2;
        FVal<T> knot = knots[middle];
        if (x < knot) {
            high = middle;
        } else if (x > knot) {
            low = middle;
        } else {
            // on a knot dfint takes its value alone, which the linear
            // interpolation gives at eta = 0 (or 1 at the last knot)
            index = middle < count - 1 ? middle : count - 2;
            eta = middle < count - 1 ? 0. : 1.;
            return;
        }
    }
    index = low < 0 ? 0 : (low > count - 2 ? count - 2 : low);
    eta = (x - FVal<T>(knots[index])) /
        (FVal<T>(knots[index + 1]) - FVal<T>(knots[index]));
}

// pysudakov of the Sudakov tables of MC@NLO-Delta (vendor/SudGen/sudakov.f):
// dfint in the scale and the dipole mass of the table of the flavor and type,
// the square root for the two radiators of the final-state type and for the
// two color lines of a gluon. The tables per type and flavor (d, u, s, c, b,
// t, g) are stored mass by mass, each with the values at the scale knots.
template <typename T>
KERNELSPEC FVal<T> mcatnlo_pysudakov(
    FVal<T> scale,
    FVal<T> mass,
    int pdg,
    int type,
    FIn<T, 1> scale_knots,
    FIn<T, 1> mass_knots,
    FIn<T, 1> tables
) {
    int id = pdg < 0 ? -pdg : pdg;
    int flavor = id == 21 ? MCATNLO_SUDAKOV_FLAVORS - 1 : id - 1;
    int s, m;
    FVal<T> eta_s, eta_m;
    mcatnlo_dfint_knot<T>(scale, scale_knots, s, eta_s);
    mcatnlo_dfint_knot<T>(mass, mass_knots, m, eta_m);
    std::size_t ns = scale_knots.size(), nm = mass_knots.size();
    std::size_t base =
        (static_cast<std::size_t>(type - 1) * MCATNLO_SUDAKOV_FLAVORS +
         static_cast<std::size_t>(flavor)) *
        nm * ns;
    auto at = [&](int si, int mi) {
        return FVal<T>(tables[base + static_cast<std::size_t>(mi) * ns + si]);
    };
    // the weights and the sum in the order of dfint
    FVal<T> w2 = eta_s, w1 = 1. - w2;
    FVal<T> w3 = w1 * eta_m;
    w1 = w1 - w3;
    FVal<T> w4 = w2 * eta_m;
    w2 = w2 - w4;
    FVal<T> value = 0.;
    value = value + w1 * at(s, m);
    value = value + w2 * at(s + 1, m);
    value = value + w3 * at(s, m + 1);
    value = value + w4 * at(s + 1, m + 1);
    if (type == 2) {
        value = sqrt(max(value, FVal<T>(0.)));
    }
    if (id == 21) {
        value = sqrt(max(value, FVal<T>(0.)));
    }
    return value;
}

// pysudakov_safe of montecarlocounter.f: zero below 0.5 GeV and from there up
// to 1.01 GeV the value at 1.01 GeV times 1 - emscafun((1.01 - q) / 0.51, 2)
template <typename T>
KERNELSPEC FVal<T> mcatnlo_pysudakov_safe(
    FVal<T> scale,
    FVal<T> mass,
    int pdg,
    int type,
    FIn<T, 1> scale_knots,
    FIn<T, 1> mass_knots,
    FIn<T, 1> tables
) {
    constexpr double low = 0.5, high = 1.01;
    if (scale <= low) {
        return 0.;
    }
    if (scale > high) {
        return mcatnlo_pysudakov<T>(
            scale, mass, pdg, type, scale_knots, mass_knots, tables
        );
    }
    FVal<T> x = (high - scale) / (high - low);
    FVal<T> emsca = 1.;
    if (x <= 0.) {
        emsca = 0.;
    } else if (x < 1.) {
        FVal<T> u = x * x * x * x, v = (1. - x) * (1. - x) * (1. - x) * (1. - x);
        emsca = u / (u + v);
    }
    return mcatnlo_pysudakov<T>(
               FVal<T>(high), mass, pdg, type, scale_knots, mass_knots, tables
           ) *
        (1. - emsca);
}

// The scales of MC@NLO-Delta at the event of an FKS configuration (one row
// of a point): the stopping scales of the Born dipoles of the color flow of
// the point from the real emission (delta_scale_matrices and
// get_delta_stopping_scales), their dead zones with the veto against the
// starting scales of the S event (pythia8_starting_scales of the hard scale
// and the Born), the live connections of each Born leg with their Sudakov
// tables (get_delta_connections), the scales at which the PDFs of the
// incoming legs enter, and the starting scales of the shower per color line
// of each particle of the H event (get_Hevent_starting_scales with the
// II connection forced, or where the MC term is not computed those of
// compute_shower_scale_n1body) and of the S event.
//
// connections[leg][slot] holds the starting and stopping scale, the dipole
// mass and the Sudakov type of a connection, counts[leg] their number,
// pdf_scales[beam] the stopping and starting scale of the two connections
// of the incoming leg. options: charm and bottom mass of the model,
// maxjetflavor, shower_scale_factor and the collider energy.
template <typename T>
KERNELSPEC void kernel_mcatnlo_delta_scales(
    FIn<T, 2> p,
    FIn<T, 2> p_born,
    IIn<T, 0> index,
    IIn<T, 0> color_flow,
    IIn<T, 0> side,
    FIn<T, 0> gate,
    FIn<T, 0> has_event,
    FIn<T, 0> scale_hard,
    FIn<T, 0> reference,
    IIn<T, 1> fks_i,
    IIn<T, 1> fks_j,
    IIn<T, 2> real_pdgs,
    IIn<T, 3> event_colors,
    IIn<T, 3> born_colors,
    IIn<T, 2> special,
    FIn<T, 1> born_masses,
    FIn<T, 1> options,
    FOut<T, 3> connections_out,
    IOut<T, 1> counts_out,
    FOut<T, 2> pdf_scales_out,
    FOut<T, 2> h_lines_out,
    FOut<T, 2> s_lines_out,
    IOut<T, 0> status_out
) {
    constexpr int max_legs = 16;
    constexpr double scale_upper = 7000., scale_lower = 1.01, mass_upper = 7000.;
    const int m = static_cast<int>(p.size());
    const int n = m - 1;
    int config = int(index);
    int e = int(fks_i[config]), j_real = int(fks_j[config]);
    int flow = int(color_flow);
    int flows = static_cast<int>(born_colors.size());
    if (flow < 0 || flow >= flows) {
        flow = 0;
    }
    int status = 0;
    FVal<T> charm_mass = options[0], bottom_mass = options[1];
    int max_jet_flavor = static_cast<int>(FVal<T>(options[2]));
    FVal<T> factor = options[3], energy = options[4];

    // defaults: no connection, the PDFs at a harmless scale, no line scales
    for (int a = 0; a < n; ++a) {
        counts_out[a] = 0;
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < 4; ++k) {
                connections_out[a][s][k] = 0.;
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        for (int k = 0; k < 4; ++k) {
            pdf_scales_out[b][k] = 10.;
        }
    }
    for (int a = 0; a < m; ++a) {
        h_lines_out[a][0] = 0.;
        h_lines_out[a][1] = 0.;
    }

    auto born_color = [&](int leg, int k) { return int(born_colors[flow][leg][k]); };
    auto h_color = [&](int leg, int k) {
        return int(event_colors[config][2 * flow + int(side)][2 * leg + k]);
    };
    auto abs_int = [](int x) { return x < 0 ? -x : x; };
    // valid_dipole_n of the flow and valid_dipole_n1 of the H colors: legs
    // sharing a color line
    auto shares = [&](auto color, int a, int b) {
        if (a == b) {
            return false;
        }
        for (int s = 0; s < 2; ++s) {
            int ca = color(a, s);
            if (ca == 0) {
                continue;
            }
            for (int t = 0; t < 2; ++t) {
                int cb = color(b, t);
                if (cb != 0 && abs_int(ca) == abs_int(cb)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto born_dipole = [&](int a, int b) { return shares(born_color, a, b); };
    auto h_dipole = [&](int a, int b) { return shares(h_color, a, b); };
    auto momentum = [&](auto& source, int leg, FVal<T>* out) {
        for (int k = 0; k < 4; ++k) {
            out[k] = source[leg][k];
        }
    };
    auto pair_mass = [&](auto& source, int a, int b) {
        FVal<T> pa[4], pb[4], total[4];
        momentum(source, a, pa);
        momentum(source, b, pb);
        for (int k = 0; k < 4; ++k) {
            total[k] = pa[k] + pb[k];
        }
        return sqrt(max(mcatnlo_delta_dot<T>(total, total), FVal<T>(0.)));
    };

    // the starting scales of the S event (pythia8_starting_scales of the hard
    // scale, the FSR pT bound of the dipole), per color line of each Born leg
    FVal<T> starting[max_legs][max_legs];
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            starting[a][b] = -1.;
            if (!born_dipole(a, b)) {
                continue;
            }
            FVal<T> bound = 1.7976931348623157e308;
            if (a >= 2) {
                FVal<T> mdip = pair_mass(p_born, a, b);
                FVal<T> me = born_masses[a], mk = born_masses[b];
                FVal<T> bound2 = (mdip - mk - me) * (mdip - mk + me);
                bound = 0.5 * sqrt(max(bound2, FVal<T>(0.)));
            }
            starting[a][b] = min(FVal<T>(scale_hard), bound);
        }
    }
    // the scale of each color line of a leg, its color (0) and anticolor
    // (1), to the leg it shares the line with
    auto line_scales = [&](auto color, int legs, auto scale_of, auto& out) {
        for (int a = 0; a < legs; ++a) {
            for (int s = 0; s < 2; ++s) {
                out[a][s] = 0.;
                int ca = color(a, s);
                if (ca == 0) {
                    continue;
                }
                for (int b = 0; b < legs; ++b) {
                    if (b == a) {
                        continue;
                    }
                    if (abs_int(color(b, 0)) == abs_int(ca) ||
                        abs_int(color(b, 1)) == abs_int(ca)) {
                        out[a][s] = scale_of(a, b);
                        break;
                    }
                }
            }
        }
    };
    line_scales(
        born_color, n, [&](int a, int b) { return starting[a][b]; }, s_lines_out
    );
    if (!(FVal<T>(has_event) != 0.)) {
        status_out = 0;
        return;
    }

    // compute_shower_scale_n1body: the scale of each dipole of the H event
    auto n1_scale = [&](int a, int b) {
        FVal<T> ref = min(pair_mass(p, a, b), FVal<T>(reference));
        FVal<T> smin = max(FVal<T>(factor * 0.1 * ref), FVal<T>(0.));
        FVal<T> smax = max(FVal<T>(factor * ref), FVal<T>(smin + 3.));
        smax = min(smax, energy);
        return max(smax, FVal<T>(3.));
    };
    if (!(FVal<T>(gate) != 0.)) {
        line_scales(h_color, m, n1_scale, h_lines_out);
        status_out = 0;
        return;
    }

    // delta_scale_matrices: the stopping scale of each Born dipole of the
    // flow from the emission of e, with the colors of the flow joining
    // color to anticolor on the same side and the same slots across
    auto real_of = [&](int a) { return a < e ? a : a + 1; };
    bool connected[max_legs][max_legs];
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            connected[a][b] = false;
        }
    }
    auto qcd_parton = [&](int id) {
        int x = abs_int(id);
        return (x >= 1 && x <= 6) || id == 21;
    };
    int pdg_e = int(real_pdgs[config][e]);
    if (e <= 1 || !qcd_parton(pdg_e)) {
        status = 1;
    }
    for (int a = 0; a < n && status == 0; ++a) {
        if ((born_color(a, 0) != 0 || born_color(a, 1) != 0) &&
            !qcd_parton(int(real_pdgs[config][real_of(a)]))) {
            status = 1;
        }
        for (int c = 0; c < 2; ++c) {
            int tag = born_color(a, c);
            if (tag == 0) {
                continue;
            }
            if (tag < 0) {
                status = 1;
            }
            int count = 0;
            for (int b = 0; b < n; ++b) {
                if (b == a) {
                    continue;
                }
                int other = ((a <= 1) == (b <= 1)) ? 1 - c : c;
                if (born_color(b, other) != tag) {
                    continue;
                }
                connected[a][b] = true;
                ++count;
            }
            if (count != 1) {
                status = 1;
            }
        }
    }
    FVal<T> stopping[max_legs][max_legs], masses[max_legs][max_legs];
    bool dead[max_legs][max_legs];
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < n; ++b) {
            stopping[a][b] = -1.;
            masses[a][b] = -1.;
            dead[a][b] = true;
        }
    }
    FVal<T> pe[4], pr[4], pk[4];
    momentum(p, e, pe);
    for (int a = 0; a < n && status == 0; ++a) {
        int ar = real_of(a);
        momentum(p, ar, pr);
        for (int b = 0; b < n; ++b) {
            if (!connected[a][b]) {
                continue;
            }
            // ISR takes the other beam as recoiler (debugScales off)
            int kr = ar <= 1 ? 1 - ar : real_of(b);
            momentum(p, kr, pk);
            FVal<T> raw;
            int local = mcatnlo_pt_lund<T>(
                pr,
                pe,
                pk,
                int(real_pdgs[config][ar]),
                pdg_e,
                ar >= 2,
                kr >= 2,
                charm_mass,
                bottom_mass,
                raw
            );
            if (local != 0) {
                status = local;
            }
            // the dipole mass in the order of Merging::clusterAndStore
            FVal<T> qdip[4];
            for (int k = 0; k < 4; ++k) {
                qdip[k] = ar <= 1 ? -pr[k] : pr[k];
                qdip[k] = kr >= 2 ? qdip[k] + pk[k] : qdip[k] - pk[k];
                qdip[k] = qdip[k] + pe[k];
            }
            masses[a][b] =
                min(sqrt(fabs(mcatnlo_delta_dot<T>(qdip, qdip))), FVal<T>(mass_upper));
            stopping[a][b] = raw == 1e10 ? FVal<T>(0.) : raw;
            dead[a][b] = raw <= 0. || raw == 1e10 || raw == 1e-5 || local != 0;
            // the veto of get_delta_stopping_scales
            if (!dead[a][b] && stopping[a][b] > starting[a][b]) {
                dead[a][b] = true;
            }
        }
    }
    if (status != 0) {
        line_scales(h_color, m, n1_scale, h_lines_out);
        status_out = status;
        return;
    }

    // get_delta_connections: the live connections of the flow with their
    // scales bounded as eq. 3.33, two for a gluon of a special flow
    for (int a = 0; a < n; ++a) {
        int count = 0;
        for (int b = 0; b < n; ++b) {
            if (!born_dipole(a, b) || dead[a][b] || starting[a][b] < stopping[a][b]) {
                continue;
            }
            if (count == 2) {
                status = 3;
                break;
            }
            FVal<T> start =
                max(min(starting[a][b], FVal<T>(scale_upper)), FVal<T>(scale_lower));
            FVal<T> stop = min(stopping[a][b], FVal<T>(scale_upper));
            int type = a <= 1 ? 1 : (b >= 2 ? 2 : 4);
            connections_out[a][count][0] = start;
            connections_out[a][count][1] = stop;
            connections_out[a][count][2] = masses[a][b];
            connections_out[a][count][3] = static_cast<double>(type);
            ++count;
        }
        bool gluon = born_color(a, 0) != 0 && born_color(a, 1) != 0;
        if (count == 1 && gluon && int(special[config][flow]) != 0) {
            for (int k = 0; k < 4; ++k) {
                connections_out[a][1][k] = FVal<T>(connections_out[a][0][k]);
            }
            count = 2;
        }
        counts_out[a] = count;
        if (a <= 1) {
            for (int s = 0; s < count; ++s) {
                pdf_scales_out[a][2 * s] = FVal<T>(connections_out[a][s][1]);
                pdf_scales_out[a][2 * s + 1] = FVal<T>(connections_out[a][s][0]);
            }
        }
    }

    // get_Hevent_starting_scales in the MC picture: the lines of i and j
    // start at the smallest stopping scale of the mother, the others at the
    // stopping scale of their Born dipole, at pT of the partons (the first
    // kT clustering scale) in a dead zone
    int mother = j_real < e ? j_real : j_real - 1;
    bool have_parton_pt = false;
    FVal<T> parton_pt = 0.;
    auto pt_parton = [&]() {
        if (have_parton_pt) {
            return parton_pt;
        }
        have_parton_pt = true;
        FVal<T> pt2[max_legs + 1], y[max_legs + 1], phi[max_legs + 1];
        int count = 0;
        for (int a = 2; a < m; ++a) {
            int id = int(real_pdgs[config][a]);
            int x = abs_int(id);
            if (!(id == 21 || (x >= 1 && x <= max_jet_flavor))) {
                continue;
            }
            FVal<T> px = p[a][1], py = p[a][2], pz = p[a][3], en = p[a][0];
            pt2[count] = px * px + py * py;
            y[count] = 0.5 * log((en + pz) / (en - pz));
            phi[count] = atan2(py, px);
            ++count;
        }
        FVal<T> d = 1.7976931348623157e308;
        for (int a = 0; a < count; ++a) {
            d = min(d, pt2[a]);
            for (int b = a + 1; b < count; ++b) {
                FVal<T> dphi = fabs(phi[a] - phi[b]);
                if (dphi > M_PI) {
                    dphi = 2. * M_PI - dphi;
                }
                FVal<T> dy = y[a] - y[b];
                d = min(d, min(pt2[a], pt2[b]) * (dy * dy + dphi * dphi));
            }
        }
        parton_pt = count == 0 ? FVal<T>(0.) : sqrt(d);
        return parton_pt;
    };
    FVal<T> pt_mother = 1.7976931348623157e308;
    bool any_live = false;
    for (int b = 0; b < n; ++b) {
        if (born_dipole(mother, b) && !dead[mother][b]) {
            pt_mother = min(pt_mother, stopping[mother][b]);
            any_live = true;
        }
    }
    if (!any_live) {
        pt_mother = pt_parton();
    }
    auto born_of = [&](int a) { return a < e ? a : a - 1; };
    FVal<T> h_scales[max_legs][max_legs];
    for (int a = 0; a < m; ++a) {
        for (int b = 0; b < m; ++b) {
            h_scales[a][b] = -1.;
            if (!h_dipole(a, b)) {
                continue;
            }
            if (a == e || a == j_real) {
                h_scales[a][b] = pt_mother;
                continue;
            }
            int abar = born_of(a);
            int bbar = (b == e || b == j_real) ? mother : born_of(b);
            if (!born_dipole(abar, bbar)) {
                status = 4;
                continue;
            }
            h_scales[a][b] = dead[abar][bbar] ? pt_parton() : stopping[abar][bbar];
        }
    }
    // force_II_connection
    for (int a = 0; a < 2; ++a) {
        for (int b = 2; b < m; ++b) {
            if (h_dipole(a, b) && h_dipole(a, 1 - a)) {
                h_scales[a][b] = h_scales[a][1 - a];
            }
        }
    }
    line_scales(h_color, m, [&](int a, int b) { return h_scales[a][b]; }, h_lines_out);
    status_out = status;
}

// The no-emission probability of MC@NLO-Delta at the connections of
// kernel_mcatnlo_delta_scales (the product over the Born legs of
// delta_leg_probability of montecarlocounter.f, eqs. 3.31 and 3.34 of
// arXiv:2002.12716): per leg the sum over its connections of the weight g of
// the connection, the PDF ratio of an incoming leg and the product of the
// Sudakov ratios of all its connections from the stopping scale of the
// connection, bounded to [0, 1]. pdfs[beam] holds the sums of the PDFs of
// the Born flavors of the incoming leg at the scales of pdf_scales.
template <typename T>
KERNELSPEC void kernel_mcatnlo_delta_probability(
    FIn<T, 3> connections,
    IIn<T, 1> counts,
    FIn<T, 2> pdfs,
    IIn<T, 1> born_pdgs,
    FIn<T, 1> scale_knots,
    FIn<T, 1> mass_knots,
    FIn<T, 1> tables,
    FOut<T, 0> probability_out
) {
    const int n = static_cast<int>(counts.size());
    FVal<T> probability = 1.;
    auto sudakov = [&](FVal<T> scale, FVal<T> mass, int pdg, int type) {
        return mcatnlo_pysudakov_safe<T>(
            scale, mass, pdg, type, scale_knots, mass_knots, tables
        );
    };
    for (int a = 0; a < n; ++a) {
        int count = int(counts[a]);
        if (count == 0) {
            continue;
        }
        int pdg = int(born_pdgs[a]);
        FVal<T> start[2], stop[2], mass[2], g[2], f[2], delta[2][2];
        int type[2];
        for (int s = 0; s < count; ++s) {
            start[s] = connections[a][s][0];
            stop[s] = connections[a][s][1];
            mass[s] = connections[a][s][2];
            type[s] = static_cast<int>(FVal<T>(connections[a][s][3]));
        }
        for (int s = 0; s < count; ++s) {
            // gl_safe
            if (count == 1) {
                g[s] = 1.;
            } else {
                FVal<T> num = sudakov(stop[s], mass[s], pdg, type[s]);
                FVal<T> den = sudakov(start[s], mass[s], pdg, type[s]);
                if (den == 0.) {
                    g[s] = 0.;
                } else {
                    FVal<T> ratio = num / den;
                    g[s] = ratio <= 1e-20 ? FVal<T>(1e8)
                        : ratio >= 1.
                        ? FVal<T>(0.)
                        : -2. * log(ratio);
                }
            }
            if (a <= 1) {
                FVal<T> num = pdfs[a][2 * s], den = pdfs[a][2 * s + 1];
                f[s] = num / (den == 0. ? FVal<T>(1e-99) : den);
            } else {
                f[s] = 1.;
            }
            for (int t = 0; t < count; ++t) {
                if (stop[s] >= start[t]) {
                    delta[s][t] = 1.;
                    continue;
                }
                FVal<T> num = sudakov(stop[s], mass[t], pdg, type[t]);
                FVal<T> den = sudakov(start[t], mass[t], pdg, type[t]);
                delta[s][t] = den == 0. ? FVal<T>(0.) : num / den;
            }
        }
        FVal<T> g_sum = 0.;
        for (int s = 0; s < count; ++s) {
            g_sum = g_sum + g[s];
        }
        FVal<T> leg = 0.;
        for (int s = 0; s < count; ++s) {
            FVal<T> weight = g_sum > 0. ? g[s] / g_sum : FVal<T>(1. / count);
            FVal<T> product = 1.;
            for (int t = 0; t < count; ++t) {
                product = product * delta[s][t];
            }
            leg = leg + weight * f[s] * product;
        }
        probability = probability * min(max(leg, FVal<T>(0.)), FVal<T>(1.));
    }
    probability_out = probability;
}

} // namespace kernels
} // namespace madspace
