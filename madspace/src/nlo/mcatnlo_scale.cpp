#include "madspace/nlo/mcatnlo_scale.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace madspace;

namespace {

// the largest number of Born particles, MCATNLO_CLUSTER_MAX of the kernel
constexpr std::size_t max_particles = 12;

// a table of three indices as a constant, first index fastest as those of
// nested vectors
template <typename T>
Value table3(const nested_vector3<T>& values) {
    std::size_t a = values.size(), b = values.at(0).size();
    std::size_t c = values.at(0).at(0).size();
    std::vector<T> flat(a * b * c);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < b; ++j) {
            for (std::size_t k = 0; k < c; ++k) {
                flat.at(i + a * (j + b * k)) = values.at(i).at(j).at(k);
            }
        }
    }
    return Value(flat, {static_cast<int>(a), static_cast<int>(b), static_cast<int>(c)});
}

// set_particle_type of cluster.f: the bit of a particle of color and mass
// (0 massless octet, 1 massless triplet, 2 massive triplet, 3 external
// massless singlet, 4 other singlet, 5 massive octet)
me_int_t particle_type(me_int_t type, int color, double mass, bool external) {
    int bit;
    if (color == 8 && mass == 0.) {
        bit = 0;
    } else if (color == 3 && mass == 0.) {
        bit = 1;
    } else if (color == 3) {
        bit = 2;
    } else if (color == 8) {
        bit = 5;
    } else if (color == 1 && mass == 0. && external) {
        bit = 3;
    } else if (color == 1) {
        bit = 4;
    } else {
        throw std::invalid_argument(
            "MCatNLOShowerScale: the clustering takes singlets, triplets and octets, "
            "not color " +
            std::to_string(color)
        );
    }
    return type | (1 << bit);
}

} // namespace

MCatNLOShowerScale::MCatNLOShowerScale(
    const std::vector<int>& pdgs,
    const nested_vector3<int>& forests,
    const nested_vector3<double>& propagators,
    const std::unordered_map<int, double>& masses,
    const std::unordered_map<int, int>& colors,
    bool lepton_collider,
    double collider_energy,
    double shower_scale_factor,
    int max_jet_flavor,
    double bw_cutoff
) :
    FunctionGenerator(
        "MCatNLOShowerScale",
        [&] {
            if (pdgs.size() < 3 || pdgs.size() > max_particles) {
                throw std::invalid_argument(
                    "MCatNLOShowerScale: the clustering takes 3 to 12 particles"
                );
            }
            return NamedVector<Type>{
                {"momenta", batch_four_vec_array(static_cast<int>(pdgs.size()))},
                {"channel", batch_int},
                {"random", batch_float},
            };
        }(),
        {{"reference_scale", batch_float},
         {"scale_min", batch_float},
         {"scale_max", batch_float},
         {"scale_hard", batch_float}}
    ) {
    const int next = static_cast<int>(pdgs.size());
    const int nbr = next - 3;
    const int rows = 2 * nbr + 1;
    const int full = (1 << next) - 1;
    auto mass = [&](int pdg) {
        auto found = masses.find(std::abs(pdg));
        return found == masses.end() ? 0. : std::abs(found->second);
    };
    auto color = [&](int pdg) {
        auto found = colors.find(std::abs(pdg));
        if (found == colors.end()) {
            throw std::invalid_argument(
                "MCatNLOShowerScale: no color for the PDG code " + std::to_string(pdg)
            );
        }
        return std::abs(found->second);
    };
    if (forests.empty() || forests.size() != propagators.size()) {
        throw std::invalid_argument(
            "MCatNLOShowerScale: one forest and one list of propagators per "
            "configuration expected"
        );
    }
    _type.assign(full + 1, 0);
    for (std::size_t c = 0; c < forests.size(); ++c) {
        const auto& forest = forests.at(c);
        if (forest.size() != static_cast<std::size_t>(nbr) ||
            propagators.at(c).size() != forest.size()) {
            throw std::invalid_argument(
                "MCatNLOShowerScale: n - 3 propagators per configuration expected"
            );
        }
        // iforest_to_list
        std::vector<int> tmp(next + nbr + 1);
        auto mask = [&](int index) -> int& { return tmp.at(index + nbr); };
        for (int j = 1; j <= next; ++j) {
            mask(j) = 1 << (j - 1);
        }
        std::vector<me_int_t> list(rows, 0);
        nested_vector2<me_int_t> pdg(3, std::vector<me_int_t>(rows, 0));
        auto daughter_pdg = [&](int d) -> me_int_t {
            return d > 0 ? pdgs.at(d - 1) : pdg.at(0).at(-d);
        };
        int n_tchan = 0;
        bool s_chan = true;
        for (int b = 1; b <= nbr; ++b) {
            const auto& entry = forest.at(b - 1);
            if (entry.size() != 4) {
                throw std::invalid_argument(
                    "MCatNLOShowerScale: per propagator two daughters, sprop and tprid "
                    "expected"
                );
            }
            int d1 = entry.at(0), d2 = entry.at(1);
            for (int d : {d1, d2}) {
                if (d == 0 || d > next || d <= -b) {
                    throw std::invalid_argument(
                        "MCatNLOShowerScale: a daughter is no particle or earlier "
                        "propagator"
                    );
                }
            }
            mask(-b) = mask(d1) + mask(d2);
            if ((mask(-b) & 3) != 0) {
                s_chan = false;
            }
            if (s_chan) {
                pdg.at(0).at(b) = entry.at(2);
            } else {
                pdg.at(0).at(b) = entry.at(3);
                ++n_tchan;
            }
            pdg.at(1).at(b) = daughter_pdg(d1);
            pdg.at(2).at(b) = daughter_pdg(d2);
            if (s_chan && (mask(-b) & 3) != 0) {
                throw std::invalid_argument(
                    "MCatNLOShowerScale: s-channels follow the t-channels"
                );
            }
        }
        for (int b = 1; b <= nbr; ++b) {
            list.at(b) = mask(-b);
            list.at(b + nbr) = full - mask(-b);
            pdg.at(0).at(b + nbr) = pdg.at(0).at(b);
            if (b <= nbr - n_tchan) {
                pdg.at(1).at(b + nbr) = pdg.at(1).at(b);
                pdg.at(2).at(b + nbr) = pdg.at(2).at(b);
                continue;
            }
            // the reversed t-channel: the second daughter of the next
            // t-channel, for the last the particle or s-channel that no
            // propagator takes (the branching with the second beam)
            int second = 0;
            if (b < nbr) {
                second = forest.at(b).at(1);
            } else {
                std::vector<bool> used(next + nbr + 1, false);
                for (const auto& entry : forest) {
                    used.at(entry.at(0) + nbr) = true;
                    used.at(entry.at(1) + nbr) = true;
                }
                for (int d = 3; d <= next && second == 0; ++d) {
                    if (!used.at(d + nbr)) {
                        second = d;
                    }
                }
                for (int d = -1; d >= -(nbr - n_tchan) && second == 0; --d) {
                    if (!used.at(d + nbr)) {
                        second = d;
                    }
                }
            }
            if (second > 2 || (second < 0 && second >= -(nbr - n_tchan))) {
                pdg.at(2).at(b + nbr) = daughter_pdg(second);
            } else {
                throw std::invalid_argument(
                    "MCatNLOShowerScale: the second daughter of a t-channel is a "
                    "particle or an s-channel"
                );
            }
            pdg.at(1).at(b + nbr) = b == nbr ? pdgs.at(1) : pdg.at(0).at(b + 1);
        }
        nested_vector2<me_int_t> col(3, std::vector<me_int_t>(rows, 1));
        nested_vector2<double> mas(3, std::vector<double>(rows, 0.));
        std::vector<me_int_t> qcd(rows, 0);
        for (int b = 1; b < rows; ++b) {
            for (int k = 0; k < 3; ++k) {
                col.at(k).at(b) = color(pdg.at(k).at(b));
                mas.at(k).at(b) = mass(pdg.at(k).at(b));
                if (col.at(k).at(b) > 1) {
                    qcd.at(b) |= 1 << k;
                }
            }
            _type.at(list.at(b)) = particle_type(
                _type.at(list.at(b)), col.at(0).at(b), mas.at(0).at(b), false
            );
        }
        std::vector<me_int_t> has(full + 1, 0);
        for (int b = 1; b < rows; ++b) {
            has.at(list.at(b)) = 1;
        }
        // the forest of IsBreitWigner, at least one propagator in the table
        nested_vector2<me_int_t> tree;
        nested_vector2<double> props;
        for (int b = 0; b < nbr; ++b) {
            const auto& entry = forest.at(b);
            tree.push_back({entry.at(0), entry.at(1), entry.at(2)});
            const auto& prop = propagators.at(c).at(b);
            if (prop.size() != 2) {
                throw std::invalid_argument(
                    "MCatNLOShowerScale: a mass and a width per propagator expected"
                );
            }
            props.push_back({prop.at(0), prop.at(1)});
        }
        if (nbr == 0) {
            tree.push_back({0, 0, 0});
            props.push_back({0., 0.});
        }
        _list.push_back(list);
        _pdg.push_back(pdg);
        _color.push_back(col);
        _mass.push_back(mas);
        _qcd_mask.push_back(qcd);
        _has.push_back(has);
        _forest.push_back(tree);
        _props.push_back(props);
    }
    for (int pdg : pdgs) {
        double m = mass(pdg);
        int col = color(pdg);
        _ext_pdg.push_back(pdg);
        _ext_color.push_back(col);
        _ext_mass.push_back(m);
        _ext_type.push_back(particle_type(0, col, m, true));
    }
    _options = {
        lepton_collider ? 1. : 0.,
        static_cast<double>(max_jet_flavor),
        bw_cutoff,
        shower_scale_factor,
        collider_energy,
    };
}

NamedVector<Value> MCatNLOShowerScale::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto [reference, scale_min, scale_max, scale_hard] = fb.mcatnlo_shower_scale(
        args.at("momenta"),
        args.at("channel"),
        args.at("random"),
        _list,
        table3(_pdg),
        table3(_color),
        table3(_mass),
        _qcd_mask,
        _type,
        _has,
        table3(_forest),
        table3(_props),
        _ext_pdg,
        _ext_color,
        _ext_mass,
        _ext_type,
        _options
    );
    return {
        {"reference_scale", reference},
        {"scale_min", scale_min},
        {"scale_max", scale_max},
        {"scale_hard", scale_hard},
    };
}
