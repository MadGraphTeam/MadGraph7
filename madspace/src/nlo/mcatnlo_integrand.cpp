#include "madspace/nlo/mcatnlo_integrand.hpp"

#include <algorithm>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

#include "madspace/util.hpp"

using namespace madspace;

namespace {

using Input = MatrixElement::MatrixElementInput;
using Output = MatrixElement::MatrixElementOutput;

const char* WHO = "MCatNLOChannelIntegrand";

// the lower ends of xi_hat and of (1 - y) / 2 of the sampling of the
// radiation (FKS_STINY and FKS_CTINY of the kernels, genps_fks.f)
constexpr double FKS_SAMPLING_STINY = 1e-6;
constexpr double FKS_SAMPLING_CTINY = 5e-7;

bool has_output(const MatrixElement& element, Output output) {
    auto& outputs = element.outputs();
    return std::find(outputs.begin(), outputs.end(), output) != outputs.end();
}

void check_library(
    const MatrixElement& element,
    const std::vector<Input>& inputs,
    const std::vector<Output>& outputs,
    const std::string& what
) {
    bool fits = element.inputs() == inputs;
    for (auto output : outputs) {
        fits = fits && has_output(element, output);
    }
    if (!fits) {
        throw std::invalid_argument(
            std::format(
                "{}: the {} library does not have the inputs and outputs of the "
                "integrand",
                WHO,
                what
            )
        );
    }
}

// the powers of g_s of the orders, zero without a QCD split order
std::vector<me_int_t>
qcd_powers(const FKSCouplingOrders& orders, const nested_vector2<int>& order_powers) {
    auto split = std::find(
        orders.split_orders.begin(), orders.split_orders.end(), std::string("QCD")
    );
    std::vector<me_int_t> powers;
    for (const auto& order : order_powers) {
        powers.push_back(
            split == orders.split_orders.end()
                ? 0
                : order.at(split - orders.split_orders.begin())
        );
    }
    return powers;
}

std::size_t largest_size(const nested_vector2<me_int_t>& table) {
    std::size_t size = 0;
    for (auto& row : table) {
        size = std::max(size, row.size());
    }
    return size;
}

NamedVector<Type> integrand_args(const FKSKinematics& kinematics, std::size_t o) {
    auto features =
        virtual_feature_count(kinematics.return_types().at("momenta").shape.at(0) - 1);
    return {
        {"random", kinematics.arg_types().at("random")},
        {"flow_random", batch_float},
        {"scale_random", batch_float},
        {"event_random", batch_float},
        {"pick_random", batch_float},
        {"virtual_mask", batch_float},
        {"virtual_coefficients",
         Type(
             DataType::dt_float64,
             batch_size,
             {static_cast<int>(o), static_cast<int>(features)}
         )},
        {"virtual_fraction", batch_float},
    };
}

NamedVector<Type> integrand_returns(
    const FKSKinematics& kinematics,
    std::size_t k,
    std::size_t r,
    std::size_t f,
    std::size_t b,
    std::size_t o
) {
    int ik = static_cast<int>(k), ir = static_cast<int>(r), jf = static_cast<int>(f);
    auto kinematic_types = kinematics.return_types();
    auto momenta = kinematic_types.at("momenta").shape;
    std::vector<int> per_configuration{ik, momenta.at(0), momenta.at(1)};
    return {
        {"weight", batch_float},
        {"abs_weight", batch_float},
        {"s_weights", batch_float_array(jf)},
        {"h_weights", Type(DataType::dt_float64, batch_size, {ik, ir})},
        {"nbody_weights", batch_float_array(jf)},
        {"s_configuration_weights", Type(DataType::dt_float64, batch_size, {ik, ir})},
        {"lines",
         Type(
             DataType::dt_float64,
             batch_size,
             {ik, static_cast<int>(MCatNLOChannelIntegrand::line_types().size()), ir}
         )},
        {"nbody_lines", Type(DataType::dt_float64, batch_size, {3, jf})},
        {"probne", batch_float_array(ik)},
        {"color_flow", batch_int},
        {"color_flow_factor", batch_float},
        {"reference_scale", batch_float},
        {"scale_min", batch_float},
        {"scale_max", batch_float},
        {"scale_hard", batch_float},
        {"h_scales", batch_float_array(ik)},
        {"h_sides", batch_int_array(ik)},
        {"event_sign", batch_float},
        {"event_type", batch_int},
        {"event_flavor", batch_int},
        {"event_color", batch_int},
        {"event_momenta", kinematic_types.at("momenta")},
        {"event_x1", batch_float},
        {"event_x2", batch_float},
        {"event_shower_scale", batch_float},
        {"event_ren_scale", batch_float},
        {"event_fact_scale1", batch_float},
        {"event_fact_scale2", batch_float},
        {"event_alpha_s", batch_float},
        {"event_lines", Type(DataType::dt_float64, batch_size, {momenta.at(0), 2})},
        {"delta_status", batch_int_array(ik)},
        {"lo_weight", batch_float},
        {"virtual_residual", batch_float},
        {"virtual", batch_float_array(static_cast<int>(o))},
        {"virtual_features",
         batch_float_array(static_cast<int>(virtual_feature_count(momenta.at(0) - 1)))},
        {"born", batch_float_array(static_cast<int>(b))},
        {"evaluated", batch_float},
        {"momenta", Type(DataType::dt_float64, batch_size, per_configuration)},
        {"x1", batch_float_array(ik)},
        {"x2", batch_float_array(ik)},
        {"born_momenta", kinematic_types.at("born_momenta")},
        {"born_x1", batch_float},
        {"born_x2", batch_float},
    };
}

} // namespace

MCatNLOChannelIntegrand::MCatNLOChannelIntegrand(
    const FKSKinematics& kinematics,
    const FKSSplittingKernels& kernels,
    const FKSSubtraction& subtraction,
    const FKSSoftVirtual& soft_virtual,
    const FKSCouplingOrders& orders,
    const MCatNLOShowerScale& shower_scale,
    const std::vector<MCatNLOShowerScale>& real_shower_scales,
    const nested_vector2<me_int_t>& real_channels,
    const MCatNLOHEventScale& h_event_scale,
    const MCatNLOColorFlow& color_flow,
    const MCatNLOSpinVector& spin_vector,
    const MCatNLOBorn& mc_born,
    const MCatNLOCounterterm& counterterm,
    const MCatNLOSubtraction& split,
    const NLOCuts& cuts,
    const NLOScale& scale,
    const RunningCoupling& running_coupling,
    const NLOLuminosity& luminosity,
    const nested_vector2<me_int_t>& real_flavors,
    const std::vector<me_int_t>& born_flavors,
    const nested_vector2<me_int_t>& real_born_flavors,
    const MatrixElement& born,
    const std::vector<MatrixElement>& reals,
    const std::optional<MatrixElement>& loop,
    const std::vector<me_int_t>& real_indices,
    const std::vector<me_int_t>& spin_legs,
    const std::vector<int>& color_representations,
    std::size_t channel,
    std::size_t nbody_configuration,
    double g_ew,
    double alpha,
    const std::optional<MCatNLODelta>& delta
) :
    FunctionGenerator(
        WHO,
        integrand_args(kinematics, orders.nlo_count()),
        integrand_returns(
            kinematics,
            real_indices.size(),
            largest_size(real_flavors),
            born_flavors.size(),
            orders.born_count(),
            orders.nlo_count()
        )
    ),
    _kinematics(kinematics),
    _kernels(kernels),
    _subtraction(subtraction),
    _soft_virtual(soft_virtual),
    _shower_scale(shower_scale),
    _real_shower_scales(real_shower_scales),
    _h_event_scale(h_event_scale),
    _delta(delta),
    _color_flow(color_flow),
    _spin_vector(spin_vector),
    _mc_born(mc_born),
    _counterterm(counterterm),
    _split(split),
    _cuts(cuts),
    _scale(scale.with_particle_count(subtraction.particle_count())),
    _born_scale(scale.with_particle_count(subtraction.particle_count() - 1)),
    _running_coupling(running_coupling),
    _luminosity(luminosity),
    _born_flavors(born_flavors),
    _real_born_flavors(real_born_flavors),
    _born(born),
    _reals(reals),
    _loop(loop),
    _real_indices(real_indices),
    _spin_legs(spin_legs),
    _color(color_representations, WHO),
    _channel(channel),
    _nbody_configuration(nbody_configuration),
    _g_ew(g_ew),
    _alpha(alpha),
    _born_power(qcd_powers(orders, orders.born)),
    _nlo_power(qcd_powers(orders, orders.nlo)),
    _born_orders(orders.born_count()),
    _nlo_orders(orders.nlo_count()),
    _born_particles(born.particle_count()),
    _real_flavor_count(largest_size(real_flavors)),
    _incoming(cuts.incoming()) {
    std::size_t count = real_indices.size();
    if (count == 0 || spin_legs.size() != count || real_flavors.size() != count ||
        real_born_flavors.size() != count ||
        subtraction.configuration_count() != count ||
        counterterm.configuration_count() != count) {
        throw std::invalid_argument(
            std::format(
                "{}: a real matrix element, a spin leg, real flavors and their Borns "
                "per configuration of the subtraction and the MC counterterms",
                WHO
            )
        );
    }
    if (real_shower_scales.size() != count || real_channels.size() != count ||
        h_event_scale.configuration_count() != count) {
        throw std::invalid_argument(
            std::format(
                "{}: the shower scales of the real process and of the H events per "
                "configuration",
                WHO
            )
        );
    }
    if (split.delta() != delta.has_value()) {
        throw std::invalid_argument(
            std::format(
                "{}: the split takes the probability of MC@NLO-Delta where the "
                "integrand has it",
                WHO
            )
        );
    }
    if (!subtraction.mcatnlo()) {
        throw std::invalid_argument(
            std::format("{}: the subtraction needs the MC@NLO counterterms", WHO)
        );
    }
    if (nbody_configuration >= count) {
        throw std::invalid_argument(
            std::format("{}: no configuration {}", WHO, nbody_configuration)
        );
    }
    if (subtraction.particle_count() != _born_particles + 1 ||
        soft_virtual.particle_count() != _born_particles ||
        soft_virtual.born_order_count() != _born_orders ||
        soft_virtual.nlo_order_count() != _nlo_orders ||
        cuts.particle_count() != _born_particles + 1 || cuts.unresolved() != 1) {
        throw std::invalid_argument(
            std::format(
                "{}: the subtraction, the n-body part, the cuts and the Born need the "
                "same particles and orders, the cuts one unresolved parton",
                WHO
            )
        );
    }
    if (scale.user()) {
        throw std::invalid_argument(
            std::format("{}: the scale of the user is not supported", WHO)
        );
    }
    if (scale.incoming() != _incoming) {
        throw std::invalid_argument(
            std::format("{}: the scales need the incoming particles of the cuts", WHO)
        );
    }
    if (!luminosity.all_groups() || luminosity.lepton()) {
        throw std::invalid_argument(
            std::format(
                "{}: the luminosity is that of every group at once, without dressed "
                "leptons",
                WHO
            )
        );
    }
    std::size_t groups = luminosity.group_count();
    auto check_group = [&](me_int_t group) {
        if (group < 0 || std::cmp_greater_equal(group, groups)) {
            throw std::invalid_argument(
                std::format("{}: no flavor group {}", WHO, group)
            );
        }
    };
    for (auto group : born_flavors) {
        check_group(group);
    }
    _flavor_groups.assign(_real_flavor_count, std::vector<me_int_t>(count, 0));
    _flavor_present.assign(_real_flavor_count, std::vector<double>(count, 0.));
    for (std::size_t c = 0; c < count; ++c) {
        if (real_flavors.at(c).size() != real_born_flavors.at(c).size() ||
            real_flavors.at(c).empty()) {
            throw std::invalid_argument(
                std::format(
                    "{}: configuration {} needs real flavors and a Born flavor for "
                    "each",
                    WHO,
                    c
                )
            );
        }
        for (std::size_t r = 0; r < real_flavors.at(c).size(); ++r) {
            check_group(real_flavors.at(c).at(r));
            auto underlying = real_born_flavors.at(c).at(r);
            if (underlying < 0 ||
                std::cmp_greater_equal(underlying, born_flavors.size())) {
                throw std::invalid_argument(
                    std::format("{}: no flavor {} of the Born", WHO, underlying)
                );
            }
            _flavor_groups.at(r).at(c) = real_flavors.at(c).at(r);
            _flavor_present.at(r).at(c) = 1.;
        }
    }
    for (auto index : real_indices) {
        if (index < 0 || std::cmp_greater_equal(index, reals.size())) {
            throw std::invalid_argument(
                std::format("{}: no real matrix element {}", WHO, index)
            );
        }
    }
    for (auto leg : spin_legs) {
        if (leg < -1 || std::cmp_greater_equal(leg, _born_particles)) {
            throw std::invalid_argument(std::format("{}: no Born leg {}", WHO, leg));
        }
        _has_spin_leg.push_back(leg >= 0 ? 1. : 0.);
    }
    if (color_representations.size() != _born_particles) {
        throw std::invalid_argument(
            std::format("{}: a color representation per Born leg", WHO)
        );
    }
    std::vector<Output> born_outputs{
        MatrixElement::squared_orders_out,
        MatrixElement::diagram_amp2_out,
        MatrixElement::spin_correlated_out,
        MatrixElement::color_flow_weights_out,
    };
    if (_color.has_color()) {
        born_outputs.push_back(MatrixElement::color_correlated_out);
    }
    check_library(
        born,
        {MatrixElement::momenta_in,
         MatrixElement::alpha_s_in,
         MatrixElement::g_ew_in,
         MatrixElement::spin_legs_in,
         MatrixElement::spin_vectors_in},
        born_outputs,
        "Born"
    );
    if (born.squared_order_count() != _born_orders) {
        throw std::invalid_argument(
            std::format("{}: the Born library has other Born orders", WHO)
        );
    }
    if (_color.has_color() && born.color_pair_count() != _color.pair_count()) {
        throw std::invalid_argument(
            std::format(
                "{}: the Born library has another number of color pairs than the "
                "colored legs",
                WHO
            )
        );
    }
    if (born.color_flow_count() != color_flow.leading().size()) {
        throw std::invalid_argument(
            std::format(
                "{}: the Born library has another number of color flows than the "
                "draw",
                WHO
            )
        );
    }
    if (channel >= born.diagram_count()) {
        throw std::invalid_argument(
            std::format("{}: no Born diagram {}", WHO, channel)
        );
    }
    for (std::size_t c = 0; c < count; ++c) {
        const auto& channels = real_channels.at(c);
        if (channel >= channels.size() || channels.at(channel) < 0 ||
            std::cmp_greater_equal(
                channels.at(channel), real_shower_scales.at(c).channel_count()
            ) ||
            real_shower_scales.at(c).particle_count() != _born_particles + 1) {
            throw std::invalid_argument(
                std::format(
                    "{}: configuration {} needs a configuration of its real process "
                    "for channel {}",
                    WHO,
                    c,
                    channel
                )
            );
        }
        _real_channels.push_back(channels.at(channel));
    }
    if (reals.empty()) {
        throw std::invalid_argument(std::format("{}: no real matrix elements", WHO));
    }
    for (auto& real : reals) {
        check_library(
            real,
            {MatrixElement::momenta_in,
             MatrixElement::alpha_s_in,
             MatrixElement::g_ew_in},
            {MatrixElement::squared_orders_out},
            "real"
        );
        if (real.squared_order_count() != _nlo_orders ||
            real.particle_count() != _born_particles + 1) {
            throw std::invalid_argument(
                std::format(
                    "{}: the reals have the NLO orders and one particle more than the "
                    "Born",
                    WHO
                )
            );
        }
    }
    if (loop) {
        check_library(*loop, loop_inputs(*loop), {MatrixElement::loop_out}, "loop");
        if (loop->squared_order_count() != _nlo_orders ||
            loop->particle_count() != _born_particles) {
            throw std::invalid_argument(
                std::format(
                    "{}: the loop has the NLO orders and the particles of the Born", WHO
                )
            );
        }
    }
    if (!kinematics.shared_born()) {
        throw std::invalid_argument(
            std::format(
                "{}: the configurations need the same Born, without a floor of the "
                "Born mapping that depends on them",
                WHO
            )
        );
    }
    auto kinematic_args = kinematics.arg_types().keys();
    if (kinematic_args.size() != 2) {
        throw std::invalid_argument(
            std::format(
                "{}: the kinematics take the random numbers and fks_index alone, "
                "without dressed leptons",
                WHO
            )
        );
    }
}

NamedVector<Value> MCatNLOChannelIntegrand::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    std::size_t count = configuration_count();
    int b = static_cast<int>(_born_orders);
    int o = static_cast<int>(_nlo_orders);
    int n = static_cast<int>(_born_particles);
    Value point_random = args.at("random");
    Value points = fb.batch_size({point_random});

    // every point once per configuration, the rows of configuration c in
    // block c
    ValueVec copies, indices;
    for (std::size_t c = 0; c < count; ++c) {
        copies.push_back(point_random);
        indices.push_back(fb.full({static_cast<me_int_t>(c), points}));
    }
    auto random_rows = fb.batch_cat(copies);
    Value random = random_rows.at(0), blocks = random_rows.at(1);
    Value fks_index = fb.batch_cat(indices).at(0);
    auto repeat = [&](Value value) {
        return fb.batch_cat(ValueVec(count, value)).at(0);
    };
    auto split = [&](Value value) { return fb.batch_split(value, blocks); };
    Value batch_size = fb.batch_size({random});
    auto full = [&](double value) { return fb.full({value, batch_size}); };
    // a block of a subset of the rows, zero for the others
    auto scatter = [&](Value indices, Value source, const std::vector<int>& shape) {
        ValueVec full_args{0., batch_size};
        for (int size : shape) {
            full_args.push_back(static_cast<me_int_t>(size));
        }
        return fb.batch_scatter(indices, fb.full(full_args), source);
    };
    auto point_full = [&](double value) { return fb.full({value, points}); };
    auto point_scatter =
        [&](Value indices, Value source, const std::vector<int>& shape) {
            ValueVec full_args{0., points};
            for (int size : shape) {
                full_args.push_back(static_cast<me_int_t>(size));
            }
            return fb.batch_scatter(indices, fb.full(full_args), source);
        };
    // the block of the n-body configuration, and what every block has in common
    std::size_t nb = _nbody_configuration;
    auto nbody_of = [&](Value value) { return split(value).at(nb); };

    // the kinematics, k_perp of the collinear counter-event and the cuts
    std::map<std::string, Value> values;
    auto kinematics = _kinematics.build_function(fb, {random, fks_index});
    auto kinematics_keys = kinematics.keys();
    for (auto [value, name] : zip(kinematics, kinematics_keys)) {
        values[name] = value;
    }
    Value k_perp =
        _kernels
            .build_function(
                fb,
                {values.at("collinear_momenta"),
                 values.at("p_i_hat"),
                 values.at("born_momenta"),
                 fks_index}
            )
            .at("k_perp");
    auto passes = [&](const std::string& momenta) {
        return _cuts.build_function(fb, {values.at(momenta), fks_index}).at("mask");
    };
    Value event_cut = passes("momenta");
    // the soft counter-event only where it exists, at xi = 0, the Born cut of
    // the configuration (passcuts_nbody)
    Value soft_cut =
        fb.mul(passes("soft_momenta"), fb.cut_one(values.at("soft_xi"), 0., 0.));
    Value collinear_cut = passes("collinear_momenta");
    Value born_cut = fb.max(fb.max(event_cut, soft_cut), collinear_cut);

    // the reals where the event has a weight and passes the cuts
    Value real_points = fb.nonzero(fb.mul(values.at("weight"), event_cut));
    Value real_index =
        fb.gather_int(fb.batch_gather(real_points, fks_index), _real_indices);
    Value real_momenta = fb.batch_gather(real_points, values.at("momenta"));
    ValueVec real_split =
        fb.batch_split_by_index(real_index, static_cast<me_int_t>(_reals.size()));
    ValueVec merged;
    for (std::size_t r = 0; r < _reals.size(); ++r) {
        Value indices = real_split.at(r);
        Value momenta = fb.batch_gather(indices, real_momenta);
        Value real_batch = fb.batch_size({momenta});
        merged.push_back(
            _reals.at(r)
                .build_function(
                    fb,
                    {momenta,
                     fb.full({NLO_UNIT_ALPHA_S, real_batch}),
                     fb.full({_g_ew, real_batch})}
                )
                .at("squared_orders")
        );
        merged.push_back(indices);
    }
    Value matrix_element = scatter(real_points, fb.batch_merge_by_index(merged), {o});

    // the Born once per point, whose kinematics are the same in every block,
    // where it has a weight and one of the kinematics of a configuration passes
    // the cuts, with the weights of its color flows
    Value nbody_momenta = nbody_of(values.at("born_momenta"));
    Value nbody_weight = nbody_of(values.at("born_weight"));
    Value born_rows = fb.mul(values.at("born_weight"), born_cut);
    ValueVec born_blocks = split(fb.abs(born_rows));
    Value born_anywhere = born_blocks.at(0);
    for (std::size_t c = 1; c < count; ++c) {
        born_anywhere = fb.max(born_anywhere, born_blocks.at(c));
    }
    Value born_points = fb.nonzero(born_anywhere);
    Value born_momenta = fb.batch_gather(born_points, nbody_momenta);
    auto born_args = [&](Value momenta) {
        Value batch = fb.batch_size({momenta});
        return NamedVector<Value>{
            {"momenta", momenta},
            {"alpha_s", fb.full({NLO_UNIT_ALPHA_S, batch})},
            {"g_ew", fb.full({_g_ew, batch})}
        };
    };
    auto born_values = _born.build_without_spin(fb, born_args(born_momenta));
    Value point_born =
        point_scatter(born_points, born_values.at("squared_orders"), {b});
    Value amp2 = point_scatter(
        born_points,
        born_values.at("diagram_amp2"),
        {static_cast<int>(_born.diagram_count())}
    );
    Value flow_weights = point_scatter(
        born_points,
        born_values.at("color_flow_weights"),
        {static_cast<int>(_born.color_flow_count())}
    );
    Value point_color = fb.full({0., points, b, n, n});
    if (_color.has_color()) {
        point_color = point_scatter(
            born_points,
            _color.build(
                fb, born_values.at("squared_orders"), born_values.at("color_correlated")
            ),
            {b, n, n}
        );
    }
    Value point_channel_weight = fb.div(
        fb.unstack(amp2).at(_channel), fb.max(fb.reduce_sum(amp2), point_full(1e-300))
    );
    // its color flow, shower scales, scales and coupling
    auto flow = _color_flow.build_function(fb, {args.at("flow_random"), flow_weights});
    Value point_color_flow = flow.at("color_flow");
    Value point_flow_factor = flow.at("color_flow_factor");
    auto shower = _shower_scale.build_function(
        fb,
        {nbody_momenta,
         fb.full({static_cast<me_int_t>(_channel), points}),
         args.at("scale_random")}
    );
    auto coupling = [&](const NamedVector<Value>& scales) {
        return _running_coupling.build_function(fb, {scales.at("ren_scale")}).at(0);
    };
    auto born_scales = _born_scale.build_function(fb, {nbody_momenta});
    Value nbody_alpha_s = coupling(born_scales);

    // the Born in every block, its channel weight and its color flow where the
    // configuration has a use for it
    Value has_born = fb.cut_one(
        fb.abs(born_rows),
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::max()
    );
    Value born = repeat(point_born);
    Value channel_weight = fb.mul(repeat(point_channel_weight), has_born);
    Value color_flow = repeat(point_color_flow);
    Value flow_factor = repeat(point_flow_factor);
    Value has_flow = fb.mul(
        fb.cut_one(flow_factor, std::numeric_limits<double>::min(), 2.), has_born
    );
    Value inverse_flow = fb.div(has_flow, fb.max(flow_factor, full(1e-300)));
    Value born_alpha_s = repeat(nbody_alpha_s);

    // its spin correlation with a vector per row, at the mother of the
    // configuration
    Value has_spin_leg = fb.gather(fks_index, _has_spin_leg);
    int flips = static_cast<int>(_born.flip_count());
    std::optional<Value> helicity_flips;
    if (flips > 0) {
        helicity_flips = repeat(
            point_scatter(born_points, born_values.at("helicity_flip"), {b, flips, 2})
        );
    }
    auto spin_correlation = [&](Value weight, Value vectors) {
        Value rows = fb.nonzero(fb.mul(weight, has_spin_leg));
        auto at_rows = [&](Value value) { return fb.batch_gather(rows, value); };
        NamedVector<Value> without_spin;
        if (helicity_flips) {
            without_spin.push_back("squared_orders", at_rows(born));
            without_spin.push_back("helicity_flip", at_rows(*helicity_flips));
        }
        Value correlated = _born.build_spin_correlated(
            fb,
            born_args(at_rows(values.at("born_momenta"))),
            fb.gather_int(at_rows(fks_index), _spin_legs),
            at_rows(vectors),
            without_spin
        );
        return scatter(rows, correlated, {b});
    };
    // B / 2 for the mothers without a spin correlation
    Value no_spin_leg = fb.sub(full(1.), has_spin_leg);
    ValueVec spin_columns = fb.unstack(spin_correlation(born_rows, k_perp)),
             born_columns = fb.unstack(born);
    ValueVec spin_correlated;
    for (std::size_t k = 0; k < spin_columns.size(); ++k) {
        spin_correlated.push_back(fb.add(
            fb.mul(has_spin_leg, spin_columns.at(k)),
            fb.mul(no_spin_leg, fb.mul(full(0.5), born_columns.at(k)))
        ));
    }

    // the scales and couplings of the event and the collinear counter-event
    auto collinear_scales = _scale.build_function(fb, {values.at("collinear_momenta")});
    auto event_scales = _scale.build_function(fb, {values.at("momenta")});
    Value event_alpha_s = coupling(event_scales);
    Value collinear_alpha_s = coupling(collinear_scales);

    // the subtraction at g_s = 1 with the factorization scales of the
    // collinear counter-event for the remnants
    values["matrix_element"] = matrix_element;
    values["born"] = born;
    values["color_correlated"] = repeat(point_color);
    values["spin_correlated"] = fb.stack(spin_correlated);
    values["alpha_s"] = full(NLO_UNIT_ALPHA_S);
    values["alpha"] = full(_alpha);
    values["ren_scale"] = repeat(born_scales.at("ren_scale"));
    values["fact_scale1"] = collinear_scales.at("fact_scale1");
    values["fact_scale2"] = collinear_scales.at("fact_scale2");
    values["fks_index"] = fks_index;
    ValueVec subtraction_args;
    for (const auto& name : _subtraction.arg_types().keys()) {
        subtraction_args.push_back(values.at(name));
    }
    auto subtraction = _subtraction.build_function(fb, subtraction_args);

    // the MC counterterms where the soft counter-event passes the cuts and the
    // Born has a color flow: the spin vector, the Born of the counterterms
    // with B(v), the counterterms
    Value gate = fb.mul(soft_cut, has_flow);
    Value spin_vector =
        _spin_vector
            .build_function(
                fb,
                {values.at("momenta"),
                 values.at("born_momenta"),
                 values.at("p_i_hat"),
                 values.at("xi"),
                 values.at("y"),
                 k_perp,
                 fks_index}
            )
            .at("spin_vector");
    Value mc_spin =
        spin_correlation(fb.mul(values.at("born_weight"), gate), spin_vector);
    auto mc_born = _mc_born.build_function(fb, {born, mc_spin, flow_factor, fks_index});
    Value mc_points = fb.nonzero(fb.mul(values.at("weight"), gate));
    auto at_mc = [&](Value value) { return fb.batch_gather(mc_points, value); };
    auto mc = _counterterm.build_function(
        fb,
        {at_mc(values.at("momenta")),
         at_mc(values.at("born_momenta")),
         at_mc(values.at("xi")),
         at_mc(values.at("y")),
         at_mc(fks_index),
         at_mc(color_flow),
         at_mc(mc_born.at("born")),
         at_mc(mc_born.at("born_spin")),
         at_mc(repeat(shower.at("scale_min"))),
         at_mc(repeat(shower.at("scale_max")))}
    );
    Value mc_counterterm = scatter(mc_points, mc.at("mc_counterterm"), {2, o});
    Value mc_z = scatter(mc_points, mc.at("z"), {2});
    Value g_factors = scatter(mc_points, mc.at("g_factors"), {3});
    Value q_mc = scatter(mc_points, mc.at("q_mc"), {});

    // the shower scales of the H events where the event exists: the
    // reference scale of the real process of each configuration along its
    // configuration of the channel, at the event in the center-of-mass frame
    // of the Born where MadFKS clusters it (p_ev), then the scale of the H
    // event
    Value scale_hard = repeat(shower.at("scale_hard"));
    Value h_points = fb.nonzero(values.at("weight"));
    auto at_h = [&](Value value) { return fb.batch_gather(h_points, value); };
    Value h_index = at_h(fks_index);
    Value h_momenta = at_h(values.at("momenta"));
    Value h_x1 = at_h(values.at("born_x1")), h_x2 = at_h(values.at("born_x2"));
    ValueVec h_split = fb.batch_split_by_index(h_index, static_cast<me_int_t>(count));
    ValueVec h_references;
    for (std::size_t c = 0; c < count; ++c) {
        Value indices = h_split.at(c);
        Value momenta = fb.batch_gather(indices, h_momenta);
        Value block_size = fb.batch_size({momenta});
        Value framed = fb.boost_beam_light_cone(
            momenta,
            Value(_h_event_scale.real_masses().at(c)),
            fb.batch_gather(indices, h_x2),
            fb.batch_gather(indices, h_x1)
        );
        h_references.push_back(
            _real_shower_scales.at(c)
                .build_function(
                    fb,
                    {framed,
                     fb.full({_real_channels.at(c), block_size}),
                     fb.full({0.5, block_size})}
                )
                .at("reference_scale")
        );
        h_references.push_back(indices);
    }
    Value h_reference = fb.batch_merge_by_index(h_references);
    auto h_event = _h_event_scale.build_function(
        fb,
        {h_momenta,
         at_h(values.at("born_momenta")),
         h_index,
         at_h(color_flow),
         at_h(gate),
         at_h(scale_hard),
         h_reference,
         at_h(repeat(args.at("event_random")))}
    );
    Value h_scale = scatter(h_points, h_event.at("scale"), {});
    Value h_side = fb.batch_scatter(
        h_points, fb.full({static_cast<me_int_t>(0), batch_size}), h_event.at("side")
    );

    // MC@NLO-Delta: the no-emission probability where the MC term is
    // computed, the starting scales of the lines of the S and H events
    int m = n + 1;
    Value delta_probne = full(1.);
    Value h_line_scales = fb.full({0., batch_size, static_cast<me_int_t>(m), 2});
    Value s_line_scales = fb.full({0., batch_size, static_cast<me_int_t>(n), 2});
    Value delta_status = fb.full({static_cast<me_int_t>(0), batch_size});
    if (_delta) {
        auto delta = _delta->build_function(
            fb,
            {values.at("momenta"),
             values.at("born_momenta"),
             values.at("born_x1"),
             values.at("born_x2"),
             fks_index,
             color_flow,
             h_side,
             fb.mul(values.at("weight"), gate),
             values.at("weight"),
             scale_hard,
             scatter(h_points, h_reference, {})}
        );
        delta_probne = delta.at("probne");
        h_line_scales = delta.at("h_lines");
        s_line_scales = delta.at("s_lines");
        delta_status = delta.at("status");
    }

    // the split into the S and H events
    ValueVec split_args{
        values.at("momenta"),
        values.at("weight"),
        values.at("xi"),
        values.at("born_x1"),
        values.at("born_x2"),
        subtraction.at("real"),
        subtraction.at("soft"),
        subtraction.at("collinear"),
        subtraction.at("soft_collinear"),
        subtraction.at("soft_mc"),
        subtraction.at("collinear_mc"),
        subtraction.at("soft_collinear_mc"),
        mc_counterterm,
        mc_z,
        g_factors,
        q_mc
    };
    if (_delta) {
        split_args.push_back(delta_probne);
    }
    split_args.push_back(fks_index);
    auto parts = _split.build_function(fb, split_args);
    // P = 1 where the Born fails the cuts, the real all in the H event
    Value no_gate = fb.sub(full(1.), gate);
    auto gated = [&](Value value, Value mask) {
        ValueVec columns;
        for (Value column : fb.unstack(value)) {
            columns.push_back(fb.mul(column, mask));
        }
        return fb.stack(columns);
    };
    auto plus = [&](Value first, Value second) {
        ValueVec columns;
        for (auto [x, y] : zip(fb.unstack(first), fb.unstack(second))) {
            columns.push_back(fb.add(x, y));
        }
        return fb.stack(columns);
    };
    Value probne = fb.add(fb.mul(parts.at("probne"), gate), no_gate);
    Value real_h = plus(parts.at("real_h"), gated(parts.at("real_s"), no_gate));
    Value real_s = gated(parts.at("real_s"), gate);

    // the densities at each kinematics, those of the Born also at the soft and
    // the soft-collinear counter-event, whose momentum fractions are its own
    auto densities = [&](Value x1, Value x2, const NamedVector<Value>& scales) {
        return _luminosity.densities(
            fb,
            {{"x1", x1},
             {"x2", x2},
             {"fact_scale1", scales.at("fact_scale1")},
             {"fact_scale2", scales.at("fact_scale2")}}
        );
    };
    auto nbody_densities = densities(
        nbody_of(values.at("born_x1")), nbody_of(values.at("born_x2")), born_scales
    );
    auto born_densities = nbody_densities;
    for (std::size_t beam = 0; beam < 2; ++beam) {
        born_densities.pdfs.at(beam) = repeat(nbody_densities.pdfs.at(beam));
        born_densities.xs.at(beam) = repeat(nbody_densities.xs.at(beam));
    }
    // per real flavor of the configuration of the row its luminosity
    Value all_flavors = fb.full({static_cast<me_int_t>(-1), batch_size});
    ValueVec flavor_groups, flavor_present;
    for (std::size_t r = 0; r < _real_flavor_count; ++r) {
        flavor_groups.push_back(fb.gather_int(fks_index, _flavor_groups.at(r)));
        flavor_present.push_back(fb.gather(fks_index, _flavor_present.at(r)));
    }
    auto real_flavors = [&](const NLOLuminosity::Densities& at) {
        ValueVec per_flavor;
        for (std::size_t r = 0; r < _real_flavor_count; ++r) {
            per_flavor.push_back(fb.mul(
                _luminosity.group_luminosity(fb, at, flavor_groups.at(r), all_flavors),
                flavor_present.at(r)
            ));
        }
        return per_flavor;
    };
    ValueVec event_lum =
        real_flavors(densities(values.at("x1"), values.at("x2"), event_scales));
    ValueVec born_lum = real_flavors(born_densities);
    ValueVec collinear_lum = real_flavors(densities(
        values.at("collinear_x1"), values.at("collinear_x2"), collinear_scales
    ));
    ValueVec mc_x1 = fb.unstack(parts.at("mc_x1")),
             mc_x2 = fb.unstack(parts.at("mc_x2"));
    std::array<ValueVec, 2> mc_lum{
        real_flavors(densities(mc_x1.at(0), mc_x2.at(0), event_scales)),
        real_flavors(densities(mc_x1.at(1), mc_x2.at(1), event_scales)),
    };

    // the weights of the lines at unit luminosity
    auto weight =
        [&](Value coefficients,
            Value det,
            Value momenta,
            Value alpha_s,
            Value factor,
            const std::vector<me_int_t>& powers) {
            return fb.fks_contribution_weight(
                coefficients,
                det,
                momenta,
                alpha_s,
                full(1.),
                factor,
                powers,
                static_cast<me_int_t>(_incoming)
            );
        };
    // the real emission where the event passes the cuts, the counterterms
    // where the soft counter-event does
    Value event_factor = fb.mul(channel_weight, event_cut);
    Value counter_factor = fb.mul(channel_weight, gate);
    Value mc_factor = fb.mul(counter_factor, inverse_flow);
    struct Line {
        Value weight;
        // of each real flavor
        ValueVec luminosity;
    };
    auto event_line = [&](Value coefficients) {
        return Line{
            weight(
                coefficients,
                values.at("weight"),
                values.at("momenta"),
                event_alpha_s,
                event_factor,
                _nlo_power
            ),
            event_lum
        };
    };
    auto counter_line =
        [&](Value coefficients,
            const std::string& kinematics,
            Value alpha_s,
            const ValueVec& lum) {
            return Line{
                weight(
                    coefficients,
                    values.at(kinematics + "det"),
                    values.at(kinematics + "momenta"),
                    alpha_s,
                    counter_factor,
                    _nlo_power
                ),
                lum
            };
        };
    // the MC counterterm of each connection at the event, with the
    // luminosity of its momentum fractions and the factor of the flow
    ValueVec mc_columns = fb.unstack(parts.at("mc_counterterm"));
    std::vector<Line> mc_lines;
    for (std::size_t c = 0; c < 2; ++c) {
        mc_lines.push_back(
            Line{
                weight(
                    mc_columns.at(c),
                    values.at("weight"),
                    values.at("momenta"),
                    event_alpha_s,
                    mc_factor,
                    _nlo_power
                ),
                mc_lum.at(c)
            }
        );
    }
    std::vector<Line> s_lines{
        event_line(real_s),
        counter_line(parts.at("soft_s"), "soft_", born_alpha_s, born_lum),
        counter_line(
            parts.at("collinear_s"), "collinear_", collinear_alpha_s, collinear_lum
        ),
        counter_line(
            parts.at("soft_collinear_s"), "soft_collinear_", born_alpha_s, born_lum
        ),
        mc_lines.at(0),
        mc_lines.at(1),
    };
    std::vector<Line> h_lines{
        event_line(real_h),
        counter_line(parts.at("soft_h"), "soft_", born_alpha_s, born_lum),
        counter_line(
            parts.at("collinear_h"), "collinear_", collinear_alpha_s, collinear_lum
        ),
        counter_line(
            parts.at("soft_collinear_h"), "soft_collinear_", born_alpha_s, born_lum
        ),
    };
    // the H event takes minus the MC counterterms
    for (auto& line : mc_lines) {
        h_lines.push_back(Line{fb.mul(line.weight, full(-1.)), line.luminosity});
    }
    // per real flavor of the row the sum of the lines
    auto event = [&](const std::vector<Line>& lines) {
        ValueVec flavors(_real_flavor_count, full(0.));
        for (const auto& line : lines) {
            for (std::size_t r = 0; r < _real_flavor_count; ++r) {
                flavors.at(r) =
                    fb.add(flavors.at(r), fb.mul(line.weight, line.luminosity.at(r)));
            }
        }
        return fb.stack(flavors);
    };
    ValueVec s_blocks = split(event(s_lines));
    ValueVec h_blocks = split(event(h_lines));
    // the lines per real flavor in the order of LINE_TYPES, the MC
    // counterterms summed over the connections
    auto line_flavors = [&](const Line& line) {
        ValueVec columns;
        for (Value lum : line.luminosity) {
            columns.push_back(fb.mul(line.weight, lum));
        }
        return fb.stack(columns);
    };
    Value mc_s = fb.add(line_flavors(mc_lines.at(0)), line_flavors(mc_lines.at(1)));
    Value lines = fb.stack(
        {line_flavors(h_lines.at(0)),
         line_flavors(s_lines.at(0)),
         mc_s,
         fb.sub(
             fb.full({0., batch_size, static_cast<me_int_t>(_real_flavor_count)}), mc_s
         ),
         line_flavors(s_lines.at(1)),
         line_flavors(s_lines.at(2)),
         line_flavors(s_lines.at(3)),
         line_flavors(h_lines.at(1)),
         line_flavors(h_lines.at(2)),
         line_flavors(h_lines.at(3))}
    );

    // the n-body part at the n-body configuration: the Born, the soft-virtual
    // part and the virtual with the virtual trick, where its soft
    // counter-event passes the cuts
    Value nbody_cut = nbody_of(soft_cut);
    Value nbody_channel = nbody_of(channel_weight);
    Value nbody_ren = born_scales.at("ren_scale");
    Value evaluated_points =
        fb.nonzero(fb.mul(fb.mul(nbody_cut, nbody_weight), args.at("virtual_mask")));
    Value loop_momenta = fb.batch_gather(evaluated_points, nbody_momenta);
    Value loop_batch = fb.batch_size({loop_momenta});
    Value evaluated = point_scatter(evaluated_points, fb.full({1., loop_batch}), {});
    Value virtual_value = fb.full({0., points, static_cast<me_int_t>(o)});
    if (_loop) {
        auto loop = _loop->build_function(
            fb,
            {loop_momenta,
             fb.full({NLO_UNIT_ALPHA_S, loop_batch}),
             fb.full({_g_ew, loop_batch}),
             fb.batch_gather(evaluated_points, nbody_ren)}
        );
        ValueVec finite;
        for (Value loop_parts : fb.unstack(loop.at("loop"))) {
            finite.push_back(fb.unstack(loop_parts).at(0));
        }
        virtual_value = point_scatter(evaluated_points, fb.stack(finite), {o});
    }
    auto soft_virtual = _soft_virtual.build_function(
        fb,
        {nbody_momenta,
         point_born,
         point_color,
         point_full(NLO_UNIT_ALPHA_S),
         point_full(_alpha),
         nbody_ren,
         born_scales.at("fact_scale1"),
         born_scales.at("fact_scale2")}
    );
    auto [approximation, virtual_features] = fb.virtual_approximation(
        nbody_momenta,
        point_born,
        point_color,
        nbody_ren,
        args.at("virtual_coefficients")
    );
    auto [used, approximations] = virtual_trick(
        fb, virtual_value, approximation, args.at("virtual_fraction"), evaluated
    );
    // spread over the radiation as MadFKS does: by the soft counter-event of
    // the n-body configuration over its volume xi_max s_hat / (16 pi^2),
    // normalized by the cutoffs of the sampling of xi and y, so that it
    // integrates to one over the random numbers of the radiation, with the
    // quadratic sampling of xi where the real emission samples log(1 - xi)
    // (MadFKS keeps the measure of the Born quadratic)
    Value nbody_soft_det = nbody_of(values.at("soft_det"));
    if (values.contains("xi_jacobian")) {
        nbody_soft_det = fb.div(nbody_soft_det, nbody_of(values.at("xi_jacobian")));
    }
    Value s_born = fb.square(fb.obs_sqrt_s(nbody_momenta));
    Value volume = fb.mul(
        fb.mul(nbody_of(values.at("soft_xi_max")), s_born),
        point_full(
            (1. - FKS_SAMPLING_STINY) * (1. - FKS_SAMPLING_CTINY) /
            (16. * std::numbers::pi * std::numbers::pi)
        )
    );
    Value spread = fb.div(
        nbody_soft_det,
        fb.max(
            fb.mul(nbody_weight, volume), point_full(std::numeric_limits<double>::min())
        )
    );
    Value nbody_factor = fb.mul(fb.mul(nbody_channel, nbody_cut), spread);
    auto nbody_part = [&](const ValueVec& virtual_columns) {
        auto nbody_weight_of =
            [&](Value coefficients, const std::vector<me_int_t>& powers) {
                return fb.fks_contribution_weight(
                    coefficients,
                    nbody_weight,
                    nbody_momenta,
                    nbody_alpha_s,
                    point_full(1.),
                    nbody_factor,
                    powers,
                    static_cast<me_int_t>(_incoming)
                );
            };
        Value nlo = nbody_weight_of(
            plus(soft_virtual.at("soft_virtual"), fb.stack(virtual_columns)), _nlo_power
        );
        return fb.add(nbody_weight_of(point_born, _born_power), nlo);
    };
    Value nbody_with = nbody_part(used);
    Value nbody_without = nbody_part(approximations);
    ValueVec born_lums;
    for (auto group : _born_flavors) {
        born_lums.push_back(_luminosity.group_luminosity(
            fb,
            nbody_densities,
            fb.full({group, points}),
            fb.full({static_cast<me_int_t>(-1), points})
        ));
    }
    // the n-body lines: the Born, the soft-virtual part and the virtual
    auto nbody_line = [&](Value coefficients, const std::vector<me_int_t>& powers) {
        return fb.fks_contribution_weight(
            coefficients,
            nbody_weight,
            nbody_momenta,
            nbody_alpha_s,
            point_full(1.),
            nbody_factor,
            powers,
            static_cast<me_int_t>(_incoming)
        );
    };
    ValueVec nbody_parts{
        nbody_line(point_born, _born_power),
        nbody_line(soft_virtual.at("soft_virtual"), _nlo_power),
        nbody_line(fb.stack(used), _nlo_power),
    };
    ValueVec nbody_flavors, nbody_residuals, nbody_lines;
    for (Value lum : born_lums) {
        nbody_flavors.push_back(fb.mul(nbody_with, lum));
        nbody_residuals.push_back(fb.mul(fb.sub(nbody_with, nbody_without), lum));
    }
    for (Value part : nbody_parts) {
        ValueVec columns;
        for (Value lum : born_lums) {
            columns.push_back(fb.mul(part, lum));
        }
        nbody_lines.push_back(fb.stack(columns));
    }

    // the S events per flavor of the Born, the H events per configuration and
    // real flavor
    ValueVec s_flavors = nbody_flavors;
    for (std::size_t c = 0; c < count; ++c) {
        ValueVec columns = fb.unstack(s_blocks.at(c));
        for (std::size_t r = 0; r < _real_born_flavors.at(c).size(); ++r) {
            auto f = _real_born_flavors.at(c).at(r);
            s_flavors.at(f) = fb.add(s_flavors.at(f), columns.at(r));
        }
    }
    Value s_weights = fb.stack(s_flavors);
    Value weight_sum = fb.reduce_sum(s_weights);
    Value abs_sum = fb.reduce_sum(fb.abs(s_weights));
    for (Value block : h_blocks) {
        weight_sum = fb.add(weight_sum, fb.reduce_sum(block));
        abs_sum = fb.add(abs_sum, fb.reduce_sum(fb.abs(block)));
    }
    Value residual = fb.reduce_sum(fb.stack(nbody_residuals));

    // per configuration its value, the Born and the drawn flow of the point
    auto per_configuration = [&](Value value) { return fb.stack(split(value)); };
    NamedVector<Value> out;
    out.push_back("weight", weight_sum);
    out.push_back("abs_weight", abs_sum);
    out.push_back("s_weights", s_weights);
    out.push_back("h_weights", fb.stack(h_blocks));
    out.push_back("nbody_weights", fb.stack(nbody_flavors));
    out.push_back("s_configuration_weights", fb.stack(s_blocks));
    out.push_back("lines", per_configuration(lines));
    out.push_back("nbody_lines", fb.stack(nbody_lines));
    out.push_back("probne", per_configuration(probne));
    out.push_back("color_flow", point_color_flow);
    out.push_back("color_flow_factor", point_flow_factor);
    for (auto name : {"reference_scale", "scale_min", "scale_max", "scale_hard"}) {
        out.push_back(name, shower.at(name));
    }
    out.push_back("h_scales", per_configuration(h_scale));
    out.push_back("h_sides", per_configuration(h_side));
    // the event of the point (pick_unweight_contr): one S or H event with
    // the probability of its absolute value
    auto scale_columns = [&](const NamedVector<Value>& scales) {
        return fb.stack(
            {scales.at("ren_scale"), scales.at("fact_scale1"), scales.at("fact_scale2")}
        );
    };
    auto picked = fb.mcatnlo_event(
        s_weights,
        fb.stack(h_blocks),
        args.at("pick_random"),
        nbody_momenta,
        nbody_of(values.at("born_x1")),
        nbody_of(values.at("born_x2")),
        per_configuration(values.at("momenta")),
        per_configuration(values.at("x1")),
        per_configuration(values.at("x2")),
        point_color_flow,
        per_configuration(h_side),
        shower.at("scale_hard"),
        // MC@NLO-Delta gives the H events the scales of their lines alone
        per_configuration(_delta ? full(-1.) : h_scale),
        scale_columns(born_scales),
        per_configuration(scale_columns(event_scales)),
        nbody_alpha_s,
        per_configuration(event_alpha_s),
        nbody_of(s_line_scales),
        per_configuration(h_line_scales)
    );
    for (auto [name, value] : zip(
             std::vector<std::string>{
                 "event_sign",
                 "event_type",
                 "event_flavor",
                 "event_color",
                 "event_momenta",
                 "event_x1",
                 "event_x2",
                 "event_shower_scale",
                 "event_ren_scale",
                 "event_fact_scale1",
                 "event_fact_scale2",
                 "event_alpha_s",
                 "event_lines"
             },
             picked
         )) {
        out.push_back(name, value);
    }
    out.push_back("delta_status", per_configuration(delta_status));
    // the Born of the n-body part, the first of its lines
    out.push_back("lo_weight", fb.reduce_sum(nbody_lines.at(0)));
    out.push_back("virtual_residual", residual);
    out.push_back("virtual", virtual_value);
    out.push_back("virtual_features", virtual_features);
    out.push_back("born", point_born);
    out.push_back("evaluated", evaluated);
    out.push_back("momenta", per_configuration(values.at("momenta")));
    out.push_back("x1", per_configuration(values.at("x1")));
    out.push_back("x2", per_configuration(values.at("x2")));
    out.push_back("born_momenta", nbody_momenta);
    out.push_back("born_x1", nbody_of(values.at("born_x1")));
    out.push_back("born_x2", nbody_of(values.at("born_x2")));
    return out;
}

namespace {

NamedVector<Type> mcatnlo_event_types(
    const MCatNLOChannelIntegrand& integrand,
    bool events,
    bool madnis_training = false,
    bool masses = false
) {
    auto& types = integrand.return_types();
    NamedVector<Type> out;
    if (madnis_training) {
        // the quantities of the MadnisLoss
        out.push_back("full_weight", batch_float);
        out.push_back("weight", batch_float);
        out.push_back("latent", integrand.arg_types().at("random"));
        out.push_back("adaptive_prob", batch_float);
    } else if (events) {
        // the fields of an event of the event generator
        out.push_back("weight", batch_float);
        out.push_back("momenta", types.at("event_momenta"));
        out.push_back("x1", batch_float);
        out.push_back("fact_scale1", batch_float);
        out.push_back("x2", batch_float);
        out.push_back("fact_scale2", batch_float);
        out.push_back("color_index", batch_int);
        out.push_back("helicity_index", batch_int);
        out.push_back("diagram_index", batch_int);
        out.push_back("flavor_index", batch_int);
        out.push_back("ren_scale", batch_float);
        out.push_back("alpha_qcd", batch_float);
        out.push_back("subprocess_index", batch_int);
        out.push_back("shower_scale", batch_float);
        if (integrand.delta()) {
            // the starting scales of the lines of MC@NLO-Delta
            out.push_back("dipole_scales", types.at("event_lines"));
        }
        if (masses) {
            // on the masses of the shower
            int m = types.at("event_momenta").shape.at(0);
            out.push_back("masses", batch_float_array(m));
            out.push_back("mass_status", batch_int);
        }
    } else {
        out.push_back("weight", batch_float);
        out.push_back("signed_weight", batch_float);
        for (std::string name :
             {"virtual_residual", "virtual", "virtual_features", "born", "evaluated"}) {
            out.push_back(name, types.at(name));
        }
    }
    out.push_back("random", integrand.arg_types().at("random"));
    out.push_back("flow_random", batch_float);
    out.push_back("scale_random", batch_float);
    out.push_back("event_random", batch_float);
    out.push_back("pick_random", batch_float);
    return out;
}

NamedVector<Type> mcatnlo_channel_types(std::size_t random_dim) {
    auto dim = static_cast<int>(random_dim);
    return {
        {"random", batch_float_array(dim)},
        {"x", batch_float_array(dim)},
        {"map_det", batch_float},
        {"flow_random", batch_float},
        {"scale_random", batch_float},
        {"event_random", batch_float},
        {"pick_random", batch_float},
        {"virtual_random", batch_float},
        {"indices_acc", batch_int},
    };
}

} // namespace

namespace madspace {

// The channel part, the common part and the concatenation of MCatNLOIntegrand.
class MCatNLOIntegrandPart : public FunctionGenerator {
public:
    enum Part { channel, common, concat };

    MCatNLOIntegrandPart(const MCatNLOIntegrand& integrand, Part part) :
        FunctionGenerator(
            "MCatNLOIntegrandPart",
            [&] {
                if (part == channel) {
                    return NamedVector<Type>{{"batch_size", Type({batch_size})}};
                }
                if (part == common) {
                    return integrand._channel_types;
                }
                NamedVector<Type> args;
                auto keys = integrand._channel_types.keys();
                for (std::string prefix : {"arg1_", "arg2_"}) {
                    for (auto [key, type] : zip(keys, integrand._channel_types)) {
                        args.push_back(prefix + key, type);
                    }
                }
                return args;
            }(),
            part == common ? integrand.return_types() : integrand._channel_types
        ),
        _integrand(integrand),
        _part(part) {}

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override {
        if (_part == channel) {
            return _integrand.build_channel_part(fb, args);
        }
        if (_part == common) {
            return _integrand.build_common_part(fb, args);
        }
        auto keys = return_types().keys();
        std::size_t half = args.size() / 2;
        Value sizes = fb.stack_sizes(
            {fb.batch_size({args.at("arg1_random")}),
             fb.batch_size({args.at("arg2_random")})}
        );
        ValueVec outputs;
        for (std::size_t i = 0; i < half; ++i) {
            auto [cat, cat_sizes] = fb.batch_cat({args.at(i), args.at(half + i)});
            if (keys.at(i) == "indices_acc") {
                outputs.push_back(fb.add_int(fb.offset_indices(sizes, cat_sizes), cat));
            } else {
                outputs.push_back(cat);
            }
        }
        return {keys, outputs};
    }

    const MCatNLOIntegrand& _integrand;
    Part _part;
};

} // namespace madspace

MCatNLOIntegrand::MCatNLOIntegrand(
    const MCatNLOChannelIntegrand& integrand,
    const AdaptiveMapping& adaptive_map,
    const std::string& prefix,
    double virtual_fraction,
    double min_virtual_fraction,
    bool events,
    std::size_t subprocess_offset,
    bool madnis_training,
    const std::optional<MCatNLOMassShell>& mass_shell
) :
    FunctionGenerator(
        "MCatNLOIntegrand",
        {{"batch_size", Type({batch_size})}},
        mcatnlo_event_types(integrand, events, madnis_training, mass_shell.has_value())
    ),
    _integrand(integrand),
    _adaptive_map(adaptive_map),
    _fraction_name(prefixed_name(prefix, "virtual_fraction")),
    _coefficients_name(prefixed_name(prefix, "virtual_coefficients")),
    _virtual_fraction(virtual_fraction),
    _min_virtual_fraction(min_virtual_fraction),
    _events(events),
    _subprocess_offset(subprocess_offset),
    _madnis_training(madnis_training),
    _mass_shell(mass_shell),
    _random_dim(integrand.arg_types().at("random").shape.at(0)),
    _particle_count(integrand.born_particle_count() + 1),
    _nlo_orders(integrand.nlo_order_count()),
    _virtual_features(virtual_feature_count(integrand.born_particle_count())),
    _channel_types(mcatnlo_channel_types(_random_dim)) {
    std::size_t map_dim = std::visit(
        Overloaded{
            [&](std::monostate) { return _random_dim; },
            [](const VegasMapping& vegas) { return vegas.dimension(); },
            [](const Flow& flow) { return flow.input_dim(); }
        },
        adaptive_map
    );
    if (map_dim != _random_dim) {
        throw std::invalid_argument(
            "MCatNLOIntegrand: the adaptive mapping needs the dimension of the "
            "random numbers"
        );
    }
    if (auto flow = std::get_if<Flow>(&adaptive_map); flow && flow->condition_dim()) {
        throw std::invalid_argument("MCatNLOIntegrand: the flow takes no condition");
    }
    if (madnis_training && (events || !std::holds_alternative<Flow>(adaptive_map))) {
        throw std::invalid_argument(
            "MCatNLOIntegrand: the training needs a flow and no events"
        );
    }
    if (mass_shell &&
        (!events ||
         mass_shell->arg_types().at("random").shape.at(0) !=
             integrand.arg_types().at("random").shape.at(0) ||
         static_cast<int>(mass_shell->particle_count()) !=
             integrand.return_types().at("event_momenta").shape.at(0))) {
        throw std::invalid_argument(
            "MCatNLOIntegrand: the mass shell needs events and the random numbers "
            "and particles of the integrand"
        );
    }
    if (!(virtual_fraction > 0. && virtual_fraction <= 1.) ||
        !(min_virtual_fraction > 0. && min_virtual_fraction <= 1.)) {
        throw std::invalid_argument(
            "MCatNLOIntegrand: the fractions of the virtual are in (0, 1]"
        );
    }
}

void MCatNLOIntegrand::initialize_globals(ContextPtr context) const {
    // the events keep the grid of an integration before them
    if (auto vegas = std::get_if<VegasMapping>(&_adaptive_map);
        vegas && !(_events && context->global_exists(vegas->grid_name()))) {
        vegas->initialize_globals(context);
    }
    bool defined = context->global_exists(_coefficients_name) &&
        context->global_exists(_fraction_name);
    if (!context->global_exists(_coefficients_name)) {
        context->define_global(
            _coefficients_name, DataType::dt_float64, {_nlo_orders, _virtual_features}
        );
    }
    if (!context->global_exists(_fraction_name)) {
        context->define_global(_fraction_name, DataType::dt_float64, {});
    }
    // the events keep the virtual trick of an integration before them
    if (_events && defined) {
        return;
    }
    NLOIterationState(
        mcatnlo_event_types(_integrand, false),
        "",
        _fraction_name,
        _coefficients_name,
        1,
        _virtual_fraction,
        _min_virtual_fraction,
        0.
    )
        .write_globals(context);
}

Function MCatNLOIntegrand::channel_function() const {
    return MCatNLOIntegrandPart(*this, MCatNLOIntegrandPart::channel).function();
}

Function MCatNLOIntegrand::common_function() const {
    return MCatNLOIntegrandPart(*this, MCatNLOIntegrandPart::common).function();
}

Function MCatNLOIntegrand::concat_function() const {
    return MCatNLOIntegrandPart(*this, MCatNLOIntegrandPart::concat).function();
}

std::optional<std::string> MCatNLOIntegrand::vegas_grid_name() const {
    if (auto vegas = std::get_if<VegasMapping>(&_adaptive_map)) {
        return vegas->grid_name();
    }
    return std::nullopt;
}

std::size_t MCatNLOIntegrand::vegas_dimension() const {
    auto vegas = std::get_if<VegasMapping>(&_adaptive_map);
    return vegas ? vegas->dimension() : 0;
}

std::size_t MCatNLOIntegrand::vegas_bin_count() const {
    auto vegas = std::get_if<VegasMapping>(&_adaptive_map);
    return vegas ? vegas->bin_count() : 0;
}

std::shared_ptr<FunctionGenerator> MCatNLOIntegrand::probability() const {
    return std::make_shared<MCatNLOIntegrandProbability>(*this);
}

const std::vector<std::size_t>& MCatNLOIntegrand::active_flavors() const {
    static const std::vector<std::size_t> none;
    return none;
}

const std::vector<me_int_t>& MCatNLOIntegrand::channel_indices() const {
    static const std::vector<me_int_t> none;
    return none;
}

std::shared_ptr<IterationState> MCatNLOIntegrand::iteration_state() const {
    // the events take the virtual trick of the integration as it is, the
    // training no virtual
    if (_events || _madnis_training) {
        return nullptr;
    }
    return std::make_shared<NLOIterationState>(
        return_types(),
        "",
        _fraction_name,
        _coefficients_name,
        1,
        _virtual_fraction,
        _min_virtual_fraction,
        0.
    );
}

NamedVector<Value> MCatNLOIntegrand::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    return build_common_part(fb, build_channel_part(fb, args));
}

NamedVector<Value> MCatNLOIntegrand::build_channel_part(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    Value batch = args.at("batch_size");
    Value r = fb.random(batch, static_cast<me_int_t>(_random_dim + 5));
    auto [r_pick_rest, virtual_random] = fb.pop(r);
    auto [r_rest, pick_random] = fb.pop(r_pick_rest);
    auto [r_event_rest, event_random] = fb.pop(r_rest);
    auto [r_flow_rest, scale_random] = fb.pop(r_event_rest);
    auto [random, flow_random] = fb.pop(r_flow_rest);
    Value x = random;
    Value map_det = fb.full({1., batch});
    std::visit(
        Overloaded{
            [](std::monostate) {},
            [&](const auto& mapping) {
                auto result = mapping.build_forward(fb, {random}, {});
                x = result.at("data");
                map_det = result.at("det");
            }
        },
        _adaptive_map
    );
    Value indices = fb.nonzero(fb.full({1., batch}));
    return {
        _channel_types.keys(),
        {random,
         x,
         map_det,
         flow_random,
         scale_random,
         event_random,
         pick_random,
         virtual_random,
         indices}
    };
}

NamedVector<Value> MCatNLOIntegrand::build_common_part(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    Value x = args.at("x");
    Value det = args.at("map_det");
    Value batch = fb.batch_size({x});
    auto fraction = fb.global(_fraction_name, DataType::dt_float64, {});
    // the training takes no virtual
    Value virtual_mask = _madnis_training
        ? fb.full({0., batch})
        : fb.cut_one(args.at("virtual_random"), 0., fraction);
    Value virtual_fraction = fb.mul(fb.full({1., batch}), fraction);
    auto out = _integrand.build_function(
        fb,
        {x,
         args.at("flow_random"),
         args.at("scale_random"),
         args.at("event_random"),
         args.at("pick_random"),
         virtual_mask,
         virtual_coefficients(
             fb, batch, _coefficients_name, _nlo_orders, _virtual_features
         ),
         virtual_fraction}
    );
    NamedVector<Value> result;
    if (_madnis_training) {
        // the sum of the absolute values of the S and H events in the latent
        // space of the flow
        result.push_back("full_weight", fb.mul(out.at("abs_weight"), det));
        result.push_back("weight", out.at("abs_weight"));
        result.push_back("latent", x);
        result.push_back("adaptive_prob", fb.div(fb.full({1., batch}), det));
    } else if (_events) {
        // the picked event with the sign of its weight and the absolute
        // weight of the point, so that the events of the point average to its
        // weight
        result.push_back(
            "weight", fb.mul(fb.mul(out.at("abs_weight"), det), out.at("event_sign"))
        );
        Value momenta = out.at("event_momenta");
        NamedVector<Value> shell;
        if (_mass_shell) {
            shell = _mass_shell->build_function(
                fb,
                {x,
                 out.at("event_type"),
                 out.at("event_flavor"),
                 momenta,
                 out.at("born_x1"),
                 out.at("born_x2")}
            );
            momenta = shell.at("momenta");
        }
        result.push_back("momenta", momenta);
        result.push_back("x1", out.at("event_x1"));
        result.push_back("fact_scale1", out.at("event_fact_scale1"));
        result.push_back("x2", out.at("event_x2"));
        result.push_back("fact_scale2", out.at("event_fact_scale2"));
        result.push_back("color_index", out.at("event_color"));
        result.push_back("helicity_index", fb.full({static_cast<me_int_t>(0), batch}));
        result.push_back("diagram_index", fb.full({static_cast<me_int_t>(-1), batch}));
        result.push_back("flavor_index", out.at("event_flavor"));
        result.push_back("ren_scale", out.at("event_ren_scale"));
        result.push_back("alpha_qcd", out.at("event_alpha_s"));
        result.push_back(
            "subprocess_index",
            fb.add_int(
                out.at("event_type"),
                fb.full({static_cast<me_int_t>(_subprocess_offset), batch})
            )
        );
        result.push_back("shower_scale", out.at("event_shower_scale"));
        if (_integrand.delta()) {
            result.push_back("dipole_scales", out.at("event_lines"));
        }
        if (_mass_shell) {
            result.push_back("masses", shell.at("masses"));
            result.push_back("mass_status", shell.at("status"));
        }
    } else {
        result.push_back("weight", fb.mul(out.at("abs_weight"), det));
        result.push_back("signed_weight", fb.mul(out.at("weight"), det));
        result.push_back("virtual_residual", fb.mul(out.at("virtual_residual"), det));
        auto fit = weighted_virtual(fb, out, fb.mul(out.at("lo_weight"), det));
        auto names = fit.keys();
        for (auto [value, name] : zip(fit, names)) {
            result.push_back(name, value);
        }
        result.push_back("evaluated", out.at("evaluated"));
    }
    result.push_back("random", args.at("random"));
    result.push_back("flow_random", args.at("flow_random"));
    result.push_back("scale_random", args.at("scale_random"));
    result.push_back("event_random", args.at("event_random"));
    result.push_back("pick_random", args.at("pick_random"));
    return result;
}

MCatNLOIntegrandProbability::MCatNLOIntegrandProbability(
    const MCatNLOIntegrand& integrand
) :
    FunctionGenerator(
        "MCatNLOIntegrandProbability",
        {{"latent", batch_float_array(static_cast<int>(integrand._random_dim))}},
        {{"prob", batch_float}}
    ),
    _adaptive_map(integrand._adaptive_map) {}

NamedVector<Value> MCatNLOIntegrandProbability::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    Value latent = args.at("latent");
    Value prob = fb.full({1., fb.batch_size({latent})});
    std::visit(
        Overloaded{
            [](std::monostate) {},
            [&](const auto& mapping) {
                prob = mapping.build_inverse(fb, {latent}, {}).at("det");
            }
        },
        _adaptive_map
    );
    return {{"prob", prob}};
}
