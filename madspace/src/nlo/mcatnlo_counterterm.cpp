#include "madspace/nlo/mcatnlo_counterterm.hpp"

#include <cstdlib>
#include <stdexcept>

using namespace madspace;

namespace {

// The color of the mother i + j of a QCD splitting, as get_mother_col_charge
int mother_color(int i_type, int j_type, bool initial) {
    if (std::abs(i_type) == std::abs(j_type) && std::abs(i_type) > 1) {
        return 8;
    }
    if (std::abs(i_type) == 3 && j_type == 8 && initial) {
        return -i_type;
    }
    if (i_type == 8 && std::abs(j_type) == 3) {
        return j_type;
    }
    throw std::invalid_argument(
        "MCatNLOCounterterm: i and j come from no QCD splitting"
    );
}

bool colored(int type) { return type == 8 || std::abs(type) == 3; }

// a table of three indices as a constant, first index fastest as those of
// nested vectors
Value int_table(const nested_vector3<int>& values) {
    std::size_t a = values.size(), b = values.at(0).size();
    std::size_t c = values.at(0).at(0).size();
    std::vector<me_int_t> flat(a * b * c);
    for (std::size_t i = 0; i < a; ++i) {
        for (std::size_t j = 0; j < b; ++j) {
            for (std::size_t k = 0; k < c; ++k) {
                flat.at(i + a * (j + b * k)) = values.at(i).at(j).at(k);
            }
        }
    }
    return Value(flat, {static_cast<int>(a), static_cast<int>(b), static_cast<int>(c)});
}

} // namespace

MCatNLOCounterterm::MCatNLOCounterterm(
    const std::vector<FKSConfiguration>& configurations,
    const nested_vector3<int>& born_color_flows,
    const std::vector<double>& born_masses,
    std::size_t nlo_order_count,
    const std::string& shower,
    double soft_alpha,
    double soft_beta,
    double azimuthal_alpha,
    double azimuthal_beta,
    double delta_initial,
    double delta_final
) :
    FunctionGenerator(
        "MCatNLOCounterterm",
        [&] {
            std::size_t n =
                check_fks_configurations(configurations, "MCatNLOCounterterm");
            if (nlo_order_count == 0) {
                throw std::invalid_argument("MCatNLOCounterterm needs an NLO order");
            }
            int o = static_cast<int>(nlo_order_count);
            return NamedVector<Type>{
                {"momenta", batch_four_vec_array(static_cast<int>(n))},
                {"born_momenta", batch_four_vec_array(static_cast<int>(n - 1))},
                {"xi", batch_float},
                {"y", batch_float},
                {"fks_index", batch_int},
                {"color_flow", batch_int},
                {"born", batch_float_array(o)},
                {"born_spin", batch_float_array(o)},
                {"scale_min", batch_float},
                {"scale_max", batch_float},
            };
        }(),
        [&] {
            int o = static_cast<int>(nlo_order_count);
            return NamedVector<Type>{
                {"mc_counterterm", Type{DataType::dt_float64, batch_size, {2, o}}},
                {"z", batch_float_array(2)},
                {"partners", batch_int_array(2)},
                {"in_zone", batch_float_array(2)},
                {"damping", batch_float_array(2)},
                {"kernels", Type{DataType::dt_float64, batch_size, {2, 2}}},
                {"shower_variables", batch_float_array(2)},
                {"g_factors", batch_float_array(3)},
                {"q_mc", batch_float},
            };
        }()
    ),
    _shower(shower),
    _born_colors(born_color_flows),
    _born_masses(born_masses) {
    int shower_index;
    if (shower == "PYTHIA8") {
        shower_index = 0;
    } else if (shower == "HERWIG7") {
        shower_index = 1;
    } else {
        throw std::invalid_argument(
            "MCatNLOCounterterm: the shower is PYTHIA8 or HERWIG7, not " + shower
        );
    }
    std::vector<int> born_pdgs = configurations.at(0).born_pdgs();
    std::size_t born_count = born_pdgs.size();
    for (int pdg : born_pdgs) {
        _born_pdgs.push_back(pdg);
    }
    for (const auto& config : configurations) {
        if (config.incoming != 2) {
            throw std::invalid_argument(
                "MCatNLOCounterterm needs two incoming particles, not a decay"
            );
        }
        if (config.qed_splitting()) {
            throw std::invalid_argument(
                "MCatNLOCounterterm supports the QCD splittings, not QED ones"
            );
        }
        if (config.born_pdgs() != born_pdgs) {
            throw std::invalid_argument(
                "MCatNLOCounterterm: the configurations have different Borns"
            );
        }
        std::size_t i = config.i_fks, j = config.j_fks;
        int i_type = config.colors.at(i), j_type = config.colors.at(j);
        if (!colored(i_type) || !colored(j_type)) {
            throw std::invalid_argument(
                "MCatNLOCounterterm: i and j of a QCD splitting are colored"
            );
        }
        int m_type = mother_color(i_type, j_type, config.initial_state());
        double mass = config.masses.at(j);
        if (shower_index == 1 && !config.initial_state() && mass != 0.) {
            throw std::invalid_argument(
                "MCatNLOCounterterm: HERWIG7 with a massive outgoing emitter is not "
                "supported, as in MadFKS (AP_reduced_massive)"
            );
        }
        _fks_i.push_back(static_cast<me_int_t>(i));
        _fks_j.push_back(static_cast<me_int_t>(j));
        _types.push_back({i_type, j_type, m_type, config.pdgs.at(j)});
        _masses.push_back(mass);
    }
    if (born_color_flows.empty()) {
        throw std::invalid_argument("MCatNLOCounterterm needs a Born color flow");
    }
    for (const auto& flow : born_color_flows) {
        if (flow.size() != born_count) {
            throw std::invalid_argument(
                "MCatNLOCounterterm: a color flow has another number of legs than "
                "the Born"
            );
        }
        for (const auto& leg : flow) {
            if (leg.size() != 2) {
                throw std::invalid_argument(
                    "MCatNLOCounterterm: a color flow gives the color and anticolor "
                    "of each leg"
                );
            }
        }
    }
    if (born_masses.size() != born_count) {
        throw std::invalid_argument(
            "MCatNLOCounterterm: one mass per Born leg expected"
        );
    }
    _options = {
        static_cast<double>(shower_index),
        soft_alpha,
        soft_beta,
        azimuthal_alpha,
        azimuthal_beta,
        delta_initial,
        delta_final,
    };
}

NamedVector<Value> MCatNLOCounterterm::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto [mc, z, partners, in_zone, damping, kernels, shower, g_factors, q_mc] =
        fb.mcatnlo_mc_counterterm(
            args.at("momenta"),
            args.at("born_momenta"),
            args.at("xi"),
            args.at("y"),
            args.at("fks_index"),
            args.at("color_flow"),
            args.at("born"),
            args.at("born_spin"),
            args.at("scale_min"),
            args.at("scale_max"),
            _fks_i,
            _fks_j,
            _types,
            _masses,
            int_table(_born_colors),
            _born_pdgs,
            _born_masses,
            _options
        );
    return {
        return_types().keys(),
        ValueVec{mc, z, partners, in_zone, damping, kernels, shower, g_factors, q_mc}
    };
}
