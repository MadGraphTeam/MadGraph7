#include "madspace/nlo/mcatnlo_born.hpp"

#include <stdexcept>

#include "madspace/nlo/fks_limits.hpp"

using namespace madspace;

namespace {

// whether the Born of a configuration has an azimuthal part: a gluon or
// photon mother (get_mbar)
me_int_t azimuthal(const FKSConfiguration& config) {
    int mother = config.born_pdgs().at(config.born_j_fks());
    return mother == 21 || mother == 22 ? 1 : 0;
}

} // namespace

MCatNLOSpinVector::MCatNLOSpinVector(
    const std::vector<FKSConfiguration>& configurations
) :
    FunctionGenerator(
        "MCatNLOSpinVector",
        [&] {
            std::size_t n =
                check_fks_configurations(configurations, "MCatNLOSpinVector");
            return NamedVector<Type>{
                {"momenta", batch_four_vec_array(static_cast<int>(n))},
                {"born_momenta", batch_four_vec_array(static_cast<int>(n - 1))},
                {"p_i_hat", batch_four_vec},
                {"xi", batch_float},
                {"y", batch_float},
                {"k_perp", batch_four_vec},
                {"fks_index", batch_int},
            };
        }(),
        {{"spin_vector", batch_four_vec}}
    ) {
    for (const auto& config : configurations) {
        if (config.incoming != 2) {
            throw std::invalid_argument(
                "MCatNLOSpinVector needs two incoming particles, not a decay"
            );
        }
        _fks_i.push_back(static_cast<me_int_t>(config.i_fks));
        _fks_j.push_back(static_cast<me_int_t>(config.j_fks));
        _azimuthal.push_back(azimuthal(config));
    }
}

NamedVector<Value> MCatNLOSpinVector::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    Value v = fb.mcatnlo_spin_vector(
        args.at("momenta"),
        args.at("born_momenta"),
        args.at("p_i_hat"),
        args.at("xi"),
        args.at("y"),
        args.at("k_perp"),
        args.at("fks_index"),
        _fks_i,
        _fks_j,
        _azimuthal
    );
    return {{"spin_vector", v}};
}

MCatNLOBorn::MCatNLOBorn(
    const std::vector<FKSConfiguration>& configurations, const FKSCouplingOrders& orders
) :
    FunctionGenerator(
        "MCatNLOBorn",
        [&] {
            check_splitting_configurations(configurations, orders, "MCatNLOBorn");
            int b = static_cast<int>(orders.born_count());
            return NamedVector<Type>{
                {"born", batch_float_array(b)},
                {"spin_correlated", batch_float_array(b)},
                {"color_flow_factor", batch_float},
                {"fks_index", batch_int},
            };
        }(),
        [&] {
            int o = static_cast<int>(orders.nlo_count());
            return NamedVector<Type>{
                {"born", batch_float_array(o)},
                {"born_spin", batch_float_array(o)},
            };
        }()
    ) {
    for (const auto& config : configurations) {
        if (config.extra_counterterm >= 0) {
            throw std::invalid_argument(
                "MCatNLOBorn: MC@NLO does not take extra counterterms (MadFKS stops "
                "there too)"
            );
        }
        std::vector<me_int_t> sources(orders.nlo_count(), -1);
        for (std::size_t b = 0; b < orders.born_count(); ++b) {
            int o = orders.counterterm_order(b, config.splitting_types.at(0));
            if (o >= 0) {
                sources.at(o) = static_cast<me_int_t>(b);
            }
        }
        _born_index.push_back(sources);
        _factor.push_back(config.identical_particle_ratio(0));
        _azimuthal.push_back(azimuthal(config));
    }
}

NamedVector<Value> MCatNLOBorn::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    auto [born, born_spin] = fb.mcatnlo_born_weights(
        args.at("born"),
        args.at("spin_correlated"),
        args.at("color_flow_factor"),
        args.at("fks_index"),
        _born_index,
        _factor,
        _azimuthal
    );
    return {{"born", born}, {"born_spin", born_spin}};
}
