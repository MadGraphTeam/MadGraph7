#include "madspace/nlo/mcatnlo_subtraction.hpp"

#include <stdexcept>

#include "madspace/nlo/fks_limits.hpp"

using namespace madspace;

MCatNLOSubtraction::MCatNLOSubtraction(
    const std::vector<FKSConfiguration>& configurations,
    const FKSCouplingOrders& orders,
    double h_damp_one,
    double h_damp_power,
    bool delta
) :
    FunctionGenerator(
        "MCatNLOSubtraction",
        [&] {
            auto n = static_cast<int>(check_splitting_configurations(
                configurations, orders, "MCatNLOSubtraction"
            ));
            auto o = static_cast<int>(orders.nlo_count());
            NamedVector<Type> types{
                {"momenta", batch_four_vec_array(n)},
                {"weight", batch_float},
                {"xi", batch_float},
                {"born_x1", batch_float},
                {"born_x2", batch_float},
            };
            for (const auto& name :
                 {"real",
                  "soft",
                  "collinear",
                  "soft_collinear",
                  "soft_mc",
                  "collinear_mc",
                  "soft_collinear_mc"}) {
                types.push_back(name, batch_float_array(o));
            }
            types.push_back(
                "mc_counterterm", Type{DataType::dt_float64, batch_size, {2, o}}
            );
            types.push_back("z", batch_float_array(2));
            types.push_back("g_factors", batch_float_array(3));
            types.push_back("q_mc", batch_float);
            if (delta) {
                types.push_back("probne", batch_float);
            }
            types.push_back("fks_index", batch_int);
            return types;
        }(),
        [&] {
            auto o = static_cast<int>(orders.nlo_count());
            NamedVector<Type> types{{"probne", batch_float}};
            for (const auto& name :
                 {"real_h",
                  "real_s",
                  "soft_h",
                  "soft_s",
                  "collinear_h",
                  "collinear_s",
                  "soft_collinear_h",
                  "soft_collinear_s"}) {
                types.push_back(name, batch_float_array(o));
            }
            types.push_back(
                "mc_counterterm", Type{DataType::dt_float64, batch_size, {2, o}}
            );
            types.push_back("mc_x1", batch_float_array(2));
            types.push_back("mc_x2", batch_float_array(2));
            return types;
        }()
    ),
    _options{h_damp_one, h_damp_power, delta ? 1. : 0.},
    _delta(delta) {
    if (!(h_damp_one >= 0. && h_damp_one < 0.5 && h_damp_power > 0.)) {
        throw std::invalid_argument(
            "MCatNLOSubtraction: h_damp_one must be in [0, 0.5) and h_damp_power "
            "positive"
        );
    }
    for (const auto& config : configurations) {
        if (config.incoming != 2) {
            throw std::invalid_argument(
                "MCatNLOSubtraction needs two incoming particles, not a decay"
            );
        }
        if (config.qed_splitting()) {
            throw std::invalid_argument(
                "MCatNLOSubtraction supports the QCD splittings, not QED ones"
            );
        }
        std::size_t i = config.i_fks, j = config.j_fks;
        bool outgoing = j >= static_cast<std::size_t>(config.incoming);
        _fks_i.push_back(static_cast<me_int_t>(i));
        _fks_j.push_back(static_cast<me_int_t>(j));
        _h_function.push_back(
            outgoing && config.colors.at(i) == 8 && config.colors.at(j) == 8 ? 1 : 0
        );
        _beam.push_back(outgoing ? 0 : static_cast<me_int_t>(j + 1));
        _symmetry.push_back(config.symmetry_factor());
    }
}

NamedVector<Value> MCatNLOSubtraction::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto
        [probne,
         real_h,
         real_s,
         soft_h,
         soft_s,
         collinear_h,
         collinear_s,
         soft_collinear_h,
         soft_collinear_s,
         mc,
         mc_x1,
         mc_x2] =
            fb.mcatnlo_subtraction(
                args.at("momenta"),
                args.at("weight"),
                args.at("xi"),
                args.at("born_x1"),
                args.at("born_x2"),
                args.at("real"),
                args.at("soft"),
                args.at("collinear"),
                args.at("soft_collinear"),
                args.at("soft_mc"),
                args.at("collinear_mc"),
                args.at("soft_collinear_mc"),
                args.at("mc_counterterm"),
                args.at("z"),
                args.at("g_factors"),
                args.at("q_mc"),
                _delta ? args.at("probne") : args.at("q_mc"),
                args.at("fks_index"),
                _fks_i,
                _fks_j,
                _h_function,
                _beam,
                _symmetry,
                _options
            );
    return {
        {"probne", probne},
        {"real_h", real_h},
        {"real_s", real_s},
        {"soft_h", soft_h},
        {"soft_s", soft_s},
        {"collinear_h", collinear_h},
        {"collinear_s", collinear_s},
        {"soft_collinear_h", soft_collinear_h},
        {"soft_collinear_s", soft_collinear_s},
        {"mc_counterterm", mc},
        {"mc_x1", mc_x1},
        {"mc_x2", mc_x2},
    };
}
