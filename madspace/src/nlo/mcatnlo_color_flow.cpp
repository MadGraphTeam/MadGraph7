#include "madspace/nlo/mcatnlo_color_flow.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace madspace;

MCatNLOColorFlow::MCatNLOColorFlow(const std::vector<bool>& leading) :
    FunctionGenerator(
        "MCatNLOColorFlow",
        NamedVector<Type>{
            {"r", batch_float},
            {"color_flow_weights", batch_float_array(static_cast<int>(leading.size()))},
        },
        NamedVector<Type>{
            {"color_flow", batch_int},
            {"color_flow_factor", batch_float},
        }
    ),
    _leading(leading) {
    if (std::none_of(leading.begin(), leading.end(), [](bool l) { return l; })) {
        throw std::invalid_argument("MCatNLOColorFlow needs a leading color flow");
    }
}

NamedVector<Value> MCatNLOColorFlow::build_function_impl(
    FunctionBuilder& fb, const NamedVector<Value>& args
) const {
    Value r = args.at("r");
    Value batch_size = fb.batch_size({r});
    auto columns = fb.unstack(args.at("color_flow_weights"));
    ValueVec weights;
    for (std::size_t c = 0; c < _leading.size(); ++c) {
        weights.push_back(_leading.at(c) ? columns.at(c) : fb.full({0., batch_size}));
    }
    Value stacked = fb.stack(weights);
    // a point needs a positive weight of a leading flow, as get_born_flow_weights
    Value valid = fb.cut_one(
        fb.reduce_sum(stacked),
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::max()
    );
    auto [flow, det] = fb.sample_discrete_probs(r, stacked);
    Value factor = fb.mul(valid, fb.div(fb.full({1., batch_size}), det));
    return {return_types().keys(), ValueVec{flow, factor}};
}
