#include "madspace/phasespace/discrete_flavor_sequence.hpp"

#include "madspace/util.hpp"

#include <algorithm>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>

using namespace madspace;

namespace {

// colour types of the node states: free, source, sink, octet
constexpr std::size_t type_count = 4;
constexpr std::size_t leg_feature_count = 8;
// a clipped log invariant over s_hat, scaled for the networks
constexpr double log_floor = -27.6;
constexpr double log_scale = 0.1;

std::invalid_argument error(const std::string& message) {
    return std::invalid_argument("DiscreteFlavorSequence: " + message);
}

std::size_t label_count(const nested_vector2<me_int_t>& steps, std::size_t step) {
    me_int_t max_label = -1;
    for (auto& path : steps) {
        if (path.size() <= step) {
            throw error("every path needs the initial, line and pattern steps");
        }
        if (path[step] < 0) {
            throw error("negative step label");
        }
        max_label = std::max(max_label, path[step]);
    }
    return static_cast<std::size_t>(max_label + 1);
}

std::size_t outgoing_count(std::size_t legs, std::size_t incoming) {
    if (incoming != 2 || legs <= incoming) {
        throw error("needs two incoming and at least one outgoing leg");
    }
    return legs - incoming;
}

// ring segments of 3 or more legs, without the complements of shorter ones
std::vector<std::vector<me_int_t>> ring_segments(const std::vector<me_int_t>& ring) {
    std::size_t n = ring.size();
    std::vector<std::vector<me_int_t>> segments;
    for (std::size_t length = 3; 2 * length <= n; ++length) {
        std::size_t starts = 2 * length == n ? n / 2 : n;
        for (std::size_t start = 0; start < starts; ++start) {
            std::vector<me_int_t> segment;
            for (std::size_t k = 0; k < length; ++k) {
                segment.push_back(ring[(start + k) % n]);
            }
            segments.push_back(segment);
        }
    }
    return segments;
}

std::size_t global_feature_count(
    const DiscreteFlavorSequence::Options& options, const std::vector<me_int_t>& ring
) {
    if (options.features == DiscreteFlavorSequence::momenta) {
        return 5 + ring_segments(ring).size();
    }
    return 3;
}

std::size_t context_dim(
    const DiscreteFlavorSequence::Options& options, const std::vector<me_int_t>& ring
) {
    switch (options.features) {
    case DiscreteFlavorSequence::momenta:
        return global_feature_count(options, ring) + options.feature_dim;
    case DiscreteFlavorSequence::latent:
        if (options.condition_dim == 0) {
            throw error("the latent feature mode needs a condition");
        }
        return options.condition_dim;
    case DiscreteFlavorSequence::none:
        return 3;
    }
    throw error("unknown feature mode");
}

std::size_t tag_dim(std::size_t line_options) { return 2 + line_options + 3 + 1; }

NamedVector<Type> sequence_condition_types(
    std::size_t legs, std::size_t initials, const DiscreteFlavorSequence::Options& opts
) {
    NamedVector<Type> types{
        {"flavor_momenta", batch_four_vec_array(static_cast<int>(legs))},
        {"flavor_x", batch_float_array(2)},
        {"flavor_initial_prior", batch_float_array(static_cast<int>(initials))}
    };
    if (opts.features == DiscreteFlavorSequence::latent) {
        types.push_back(
            "condition", batch_float_array(static_cast<int>(opts.condition_dim))
        );
    }
    return types;
}

std::vector<me_int_t> iota_int(std::size_t count) {
    std::vector<me_int_t> values(count);
    std::iota(values.begin(), values.end(), 0);
    return values;
}

// matrix (rows x cols) with ones in the given column: expands one entry of a row
nested_vector2<double>
expand_column(std::size_t rows, std::size_t cols, std::size_t col) {
    nested_vector2<double> matrix(rows, std::vector<double>(cols, 0.));
    for (auto& row : matrix) {
        row[col] = 1.;
    }
    return matrix;
}

} // namespace

struct DiscreteFlavorSequence::Features {
    Value context;
    ValueVec leg_embeddings;
    // per outgoing leg: the scaled log invariants with every leg, then 0
    ValueVec pair_rows;
    Value batch_size;
};

DiscreteFlavorSequence::DiscreteFlavorSequence(
    const nested_vector2<me_int_t>& flavor_steps,
    const nested_vector2<me_int_t>& step_kinds,
    const nested_vector2<me_int_t>& step_types,
    const nested_vector2<me_int_t>& step_anchors,
    const std::vector<double>& flavor_weights,
    const nested_vector2<me_int_t>& initial_types,
    std::size_t token_count,
    const std::vector<me_int_t>& ring_order,
    std::size_t incoming_count,
    std::size_t leg_count,
    const std::string& prefix,
    const Options& options
) :
    Mapping(
        "DiscreteFlavorSequence",
        {{"random_0", batch_float}},
        {{"index_0", batch_int}},
        sequence_condition_types(leg_count, label_count(flavor_steps, 0), options)
    ),
    _options(options),
    _prefix(prefix),
    _flavor_count(flavor_steps.size()),
    _step_count(flavor_steps.empty() ? 0 : flavor_steps.at(0).size()),
    _initial_count(label_count(flavor_steps, 0)),
    _line_options(label_count(flavor_steps, 1)),
    _token_count(token_count),
    _incoming_count(incoming_count),
    _leg_count(leg_count),
    _width(0),
    _state_dim(
        type_count * 3 * outgoing_count(leg_count, incoming_count) +
        tag_dim(label_count(flavor_steps, 1))
    ),
    _ring_order(ring_order),
    _leg_net(
        leg_feature_count + leg_count,
        options.feature_dim,
        options.feature_dim,
        options.layers,
        options.activation,
        prefixed_name(prefix, "legs_"),
        options.precision
    ),
    _initial_net(
        context_dim(options, ring_order),
        label_count(flavor_steps, 0),
        options.hidden_dim,
        options.layers,
        options.activation,
        prefixed_name(prefix, "initial_"),
        options.precision
    ),
    _lines_net(
        context_dim(options, ring_order) + label_count(flavor_steps, 0),
        label_count(flavor_steps, 1),
        options.hidden_dim,
        options.layers,
        options.activation,
        prefixed_name(prefix, "lines_"),
        options.precision
    ),
    _pattern_net(
        context_dim(options, ring_order) + label_count(flavor_steps, 0) +
            label_count(flavor_steps, 1),
        std::max<std::size_t>(token_count, 1),
        options.hidden_dim,
        options.layers,
        options.activation,
        prefixed_name(prefix, "pattern_"),
        options.precision
    ),
    _pointer_net(
        (options.features == momenta ? options.feature_dim + 1 : 0) + type_count * 3 +
            tag_dim(label_count(flavor_steps, 1)) + context_dim(options, ring_order),
        1,
        options.hidden_dim,
        options.layers,
        options.activation,
        prefixed_name(prefix, "pointer_"),
        options.precision
    ) {
    std::size_t F = _flavor_count, S = _step_count;
    std::size_t n_out = leg_count - incoming_count;
    if (F < 2 || S < 3) {
        throw error("needs two or more flavours with three or more steps");
    }
    if (step_kinds.size() != F || step_types.size() != F || step_anchors.size() != F ||
        flavor_weights.size() != F) {
        throw error("one path of kinds, types, anchors and one weight per flavour");
    }
    if (initial_types.size() != _initial_count) {
        throw error("two leg types per initial state");
    }
    if (ring_order.size() != leg_count) {
        throw error("the ring order lists every leg once");
    }
    std::vector<bool> in_ring(leg_count, false);
    for (auto leg : ring_order) {
        if (leg < 0 || static_cast<std::size_t>(leg) >= leg_count || in_ring[leg]) {
            throw error("the ring order lists every leg once");
        }
        in_ring[leg] = true;
    }
    for (auto bound :
         {options.bound_initial,
          options.bound_pattern,
          options.bound_pointer,
          options.bound_pointer_3l}) {
        if (!(bound > 0.)) {
            throw error("logit bounds must be positive");
        }
    }
    if (options.floor_prior < 0. || options.floor_class < 0. ||
        options.floor_prior + options.floor_class >= 1.) {
        throw error("floors must be non-negative with a sum below 1");
    }
    if (options.train_temper < 0. || options.train_temper >= 1.) {
        throw error("train_temper in [0, 1)");
    }
    for (std::size_t f = 0; f < F; ++f) {
        auto &steps = flavor_steps[f], &kinds = step_kinds[f];
        if (steps.size() != S || kinds.size() != S || step_types[f].size() != S ||
            step_anchors[f].size() != S) {
            throw error("every path has the same number of steps");
        }
        if (kinds[0] != step_initial || kinds[1] != step_lines ||
            kinds[2] != step_pattern) {
            throw error("paths start with the initial, line and pattern steps");
        }
        bool padded = false;
        for (std::size_t s = 3; s < S; ++s) {
            if (kinds[s] == step_pad) {
                padded = true;
            } else if (padded || (kinds[s] != step_pointer && kinds[s] != step_rank)) {
                throw error("pointer and rank steps, then the padding");
            }
            if (kinds[s] == step_pointer &&
                (steps[s] < 0 || static_cast<std::size_t>(steps[s]) >= n_out ||
                 step_types[f][s] < 1 || step_types[f][s] > 6)) {
                throw error("a pointer step names an outgoing slot and a type");
            }
            if (step_anchors[f][s] < -1 ||
                step_anchors[f][s] >= static_cast<me_int_t>(leg_count)) {
                throw error("an anchor is a leg or -1");
            }
        }
        if (static_cast<std::size_t>(steps[2]) >= token_count) {
            throw error("a pattern label is beyond token_count");
        }
        if (!(flavor_weights[f] > 0.)) {
            throw error("weights must be positive");
        }
    }

    // prefix tree: the node at depth d + 1 is reached by the label of step d
    std::map<std::pair<me_int_t, me_int_t>, me_int_t> child_of;
    std::vector<double> node_weights;
    std::vector<me_int_t> node_labels, node_flavor;
    std::vector<std::vector<me_int_t>> path_nodes(F, std::vector<me_int_t>(S));
    for (std::size_t f = 0; f < F; ++f) {
        me_int_t parent = -1;
        for (std::size_t s = 0; s < S; ++s) {
            auto [it, inserted] = child_of.try_emplace(
                {parent, flavor_steps[f][s]}, static_cast<me_int_t>(_node_parent.size())
            );
            if (inserted) {
                _node_parent.push_back(parent);
                _node_depth.push_back(static_cast<me_int_t>(s + 1));
                node_labels.push_back(flavor_steps[f][s]);
                node_weights.push_back(0.);
                node_flavor.push_back(static_cast<me_int_t>(f));
            }
            me_int_t node = it->second;
            node_weights[node] += flavor_weights[f];
            path_nodes[f][s] = node;
            parent = node;
        }
    }
    std::size_t node_count = _node_parent.size();
    std::vector<std::vector<me_int_t>> children(node_count);
    _root_children.assign(_initial_count, -1);
    for (auto& [key, node] : child_of) {
        if (key.first == -1) {
            _root_children.at(key.second) = node;
        } else {
            children[key.first].push_back(node); // ordered by label
        }
    }
    _leaf_flavors.assign(node_count, 0);
    for (std::size_t f = 0; f < F; ++f) {
        auto leaf = path_nodes[f][S - 1];
        if (node_weights[leaf] != flavor_weights[f]) {
            throw error("two flavours share a path");
        }
        _leaf_flavors[leaf] = static_cast<me_int_t>(f);
    }
    for (std::size_t node = 0; node < node_count; ++node) {
        if (_node_depth[node] < static_cast<me_int_t>(S)) {
            if (children[node].empty()) {
                throw error("a path ends early");
            }
            _width = std::max(_width, children[node].size());
        }
    }
    for (std::size_t i = 0; i < _initial_count; ++i) {
        if (_root_children[i] < 0) {
            throw error("initial-state labels must be 0, 1, ...");
        }
    }

    // per node: the step it takes, from any flavour through it
    auto step_meta = [&](me_int_t node, const nested_vector2<me_int_t>& table) {
        return table[node_flavor[node]][_node_depth[node]];
    };
    auto node_lines = [&](me_int_t node) {
        while (_node_depth[node] > 2) {
            node = _node_parent[node];
        }
        return node_labels[node];
    };
    for (std::size_t f = 0; f < F; ++f) {
        for (std::size_t s = 1; s < S; ++s) {
            auto node = path_nodes[f][s - 1];
            if (step_meta(node, step_kinds) != step_kinds[f][s] ||
                step_meta(node, step_types) != step_types[f][s] ||
                step_meta(node, step_anchors) != step_anchors[f][s]) {
                throw error("flavours with a common prefix take different steps");
            }
        }
    }

    // rows of width _width: child node, label, prior and bound of each option
    std::size_t W = _width;
    _pointer_depths.assign(S, false);
    _row_offsets.resize(node_count);
    _child_nodes.assign(node_count * W, 0);
    _child_labels.assign(node_count * W, 0);
    _child_priors.assign(node_count, std::vector<double>(W, 0.));
    _child_bound_inv.assign(node_count, std::vector<double>(W, 0.));
    _child_bound_scale.assign(node_count, std::vector<double>(W, 0.));
    _anchors.assign(node_count, static_cast<me_int_t>(leg_count));
    // one row per distinct pointer-node state, row 0 (zeros) for the others
    _state_rows.assign(node_count, 0);
    _node_states.assign(1, std::vector<double>(_state_dim, 0.));
    std::map<std::vector<double>, me_int_t> state_index{{_node_states[0], 0}};
    for (std::size_t node = 0; node < node_count; ++node) {
        _row_offsets[node] = static_cast<me_int_t>(node * W);
        auto depth = static_cast<std::size_t>(_node_depth[node]);
        if (depth == S) {
            _child_priors[node][0] = 1.;
            continue;
        }
        me_int_t kind = step_meta(node, step_kinds);
        me_int_t pad_label = depth == 1 ? static_cast<me_int_t>(_line_options)
            : depth == 2
            ? static_cast<me_int_t>(_token_count)
            : static_cast<me_int_t>(n_out);
        double bound = depth <= 2 ? options.bound_pattern
            : node_lines(node) <= 2
            ? options.bound_pointer
            : options.bound_pointer_3l;
        for (std::size_t c = 0; c < W; ++c) {
            std::size_t flat = node * W + c;
            if (c >= children[node].size()) {
                _child_labels[flat] = pad_label;
                continue;
            }
            auto child = children[node][c];
            _child_nodes[flat] = child;
            _child_priors[node][c] = node_weights[child] / node_weights[node];
            bool learned = depth <= 2 || kind == step_pointer;
            _child_labels[flat] = learned ? node_labels[child] : pad_label;
            if (learned) {
                _child_bound_inv[node][c] = 4. / bound;
                _child_bound_scale[node][c] = bound / 4.;
            }
        }
        if (kind != step_pointer) {
            continue;
        }
        _pointer_depths[depth] = true;
        // the colour type of every leg at this prefix
        std::vector<me_int_t> leg_types(leg_count, 0);
        std::vector<me_int_t> ancestors;
        for (me_int_t a = static_cast<me_int_t>(node); a >= 0; a = _node_parent[a]) {
            ancestors.push_back(a);
        }
        for (auto a : ancestors) {
            auto parent = _node_parent[a];
            if (parent < 0) {
                auto& types = initial_types.at(node_labels[a]);
                if (types.size() != 2) {
                    throw error("two leg types per initial state");
                }
                leg_types[0] = types[0];
                leg_types[1] = types[1];
            } else if (_node_depth[parent] >= 3 &&
                       step_meta(parent, step_kinds) == step_pointer) {
                auto code = step_meta(parent, step_types);
                leg_types[incoming_count + node_labels[a]] = code % 2 == 1 ? 1 : 2;
            }
        }
        std::vector<std::size_t> position(leg_count);
        for (std::size_t k = 0; k < leg_count; ++k) {
            position[ring_order[k]] = k;
        }
        std::vector<double> state(_state_dim, 0.);
        for (std::size_t j = 0; j < n_out; ++j) {
            std::size_t leg = incoming_count + j, pos = position[leg];
            std::size_t prev = ring_order[(pos + leg_count - 1) % leg_count];
            std::size_t next = ring_order[(pos + 1) % leg_count];
            std::size_t base = j * 3 * type_count;
            state[base + leg_types[leg]] = 1.;
            state[base + type_count + leg_types[prev]] = 1.;
            state[base + 2 * type_count + leg_types[next]] = 1.;
        }
        auto code = step_meta(node, step_types);
        std::size_t tag = n_out * 3 * type_count;
        state[tag + (code - 1) % 2] = 1.;
        state[tag + 2 + node_lines(node)] = 1.;
        state[tag + 2 + _line_options + (code - 1) / 2] = 1.;
        auto anchor = step_meta(node, step_anchors);
        if (anchor >= 0) {
            _anchors[node] = anchor;
            state[tag + 2 + _line_options + 3] = 1.;
        }
        auto [found, inserted] =
            state_index.try_emplace(state, static_cast<me_int_t>(_node_states.size()));
        if (inserted) {
            _node_states.push_back(state);
        }
        _state_rows[node] = found->second;
    }

    // the choice of every step along each path, for the inverse
    _path_choices.assign(S * F, 0);
    for (std::size_t f = 0; f < F; ++f) {
        _path_choices[f] = flavor_steps[f][0];
        for (std::size_t s = 1; s < S; ++s) {
            auto& row = children[path_nodes[f][s - 1]];
            auto pos =
                std::find(row.begin(), row.end(), path_nodes[f][s]) - row.begin();
            _path_choices[s * F + f] = static_cast<me_int_t>(pos);
        }
    }

    // initial states: weight, a flavour, and the prior of their line counts
    _initial_weights.assign(_initial_count, 0.);
    _initial_flavors.assign(_initial_count, 0);
    _line_priors.assign(_line_options, std::vector<double>(_initial_count, 0.));
    for (std::size_t i = 0; i < _initial_count; ++i) {
        auto node = _root_children[i];
        _initial_weights[i] = node_weights[node];
        _initial_flavors[i] = node_flavor[node];
        for (auto child : children[node]) {
            _line_priors[node_labels[child]][i] =
                node_weights[child] / node_weights[node];
        }
    }

    // invariants of the momenta: every pair (incoming legs reversed), the segments
    std::size_t N = leg_count;
    auto factor_row = [&](const std::vector<me_int_t>& legs) {
        std::vector<double> row(N, 0.);
        for (auto leg : legs) {
            row[leg] = static_cast<std::size_t>(leg) < incoming_count ? -1. : 1.;
        }
        return row;
    };
    _pair_index.assign(N, std::vector<me_int_t>(N, -1));
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i + 1; j < N; ++j) {
            _pair_index[i][j] = _pair_index[j][i] =
                static_cast<me_int_t>(_invariant_factors.size());
            _invariant_factors.push_back(
                factor_row({static_cast<me_int_t>(i), static_cast<me_int_t>(j)})
            );
        }
    }
    for (auto& segment : ring_segments(ring_order)) {
        _segment_index.push_back(static_cast<me_int_t>(_invariant_factors.size()));
        _invariant_factors.push_back(factor_row(segment));
    }
}

Value DiscreteFlavorSequence::table(
    FunctionBuilder& fb, const std::string& name
) const {
    auto full_name = prefixed_name(_prefix, name);
    auto ints = [&](const std::vector<me_int_t>& values) {
        return fb.global(
            full_name, DataType::dt_int32, {static_cast<int>(values.size())}
        );
    };
    auto floats = [&](const nested_vector2<double>& values) {
        return fb.global(
            full_name,
            DataType::dt_float64,
            {static_cast<int>(values.size()), static_cast<int>(values.at(0).size())}
        );
    };
    if (name == "child_nodes") {
        return ints(_child_nodes);
    }
    if (name == "child_labels") {
        return ints(_child_labels);
    }
    if (name == "row_offsets") {
        return ints(_row_offsets);
    }
    if (name == "anchors") {
        return ints(_anchors);
    }
    if (name == "leaf_flavors") {
        return ints(_leaf_flavors);
    }
    if (name == "state_rows") {
        return ints(_state_rows);
    }
    if (name == "path_choices") {
        return ints(_path_choices);
    }
    if (name == "child_priors") {
        return floats(_child_priors);
    }
    if (name == "child_bound_inv") {
        return floats(_child_bound_inv);
    }
    if (name == "child_bound_scale") {
        return floats(_child_bound_scale);
    }
    if (name == "node_states") {
        return floats(_node_states);
    }
    throw std::logic_error("DiscreteFlavorSequence: unknown table " + name);
}

DiscreteFlavorSequence::Features DiscreteFlavorSequence::build_features(
    FunctionBuilder& fb, const NamedVector<Value>& conditions
) const {
    Features features;
    Value momenta = conditions.at(0);
    auto x = fb.unstack(conditions.at(1));
    features.batch_size = fb.batch_size({conditions.at(2)});
    auto batch = features.batch_size;
    auto full = [&](double value, std::size_t count) {
        return fb.full({value, batch, static_cast<me_int_t>(count)});
    };
    // x is at least tiny: cut events carry fill values
    Value log_x1 = fb.log(fb.max(x.at(0), Value(1e-300)));
    Value log_x2 = fb.log(fb.max(x.at(1), Value(1e-300)));
    Value boost = fb.mul(fb.sub(log_x1, log_x2), Value(0.5));
    if (_options.features == latent) {
        features.context = conditions.at(3);
        return features;
    }
    if (_options.features == none) {
        features.context = fb.stack({log_x1, log_x2, boost});
        return features;
    }

    std::size_t N = _leg_count, M = _invariant_factors.size();
    std::size_t n_out = N - _incoming_count;
    Value invariants = fb.invariants_from_momenta(momenta, _invariant_factors);
    Value logs = fb.log(fb.max(fb.abs(invariants), full(1e-8, M)));
    // minus log s_hat, the first pair: a constant linear map
    nested_vector2<double> relative(M, std::vector<double>(M, 0.));
    for (std::size_t m = 0; m < M; ++m) {
        relative[m][m] += log_scale;
        relative[m][0] -= log_scale;
    }
    Value scaled = fb.max(
        fb.matmul(logs, relative, std::vector<double>(M, 0.)),
        full(log_scale * log_floor, M)
    );
    Value log_s_hat = fb.unstack(logs).at(0);
    ValueVec scaled_values = fb.unstack(scaled);
    Value zero = fb.full({0., batch});
    auto pair = [&](std::size_t i, std::size_t j) {
        return i == j ? zero : scaled_values.at(_pair_index[i][j]);
    };
    std::vector<std::size_t> position(N);
    for (std::size_t k = 0; k < N; ++k) {
        position[_ring_order[k]] = k;
    }
    ValueVec kinematics = fb.unstack(fb.pt_eta_phi_x(momenta, x.at(0), x.at(1)));
    Value half_log_s_hat = fb.mul(log_s_hat, Value(0.5));
    ValueVec leg_rows;
    Value ring_min, pair_min;
    for (std::size_t i = 0; i < N; ++i) {
        bool incoming = i < _incoming_count;
        Value log_pt =
            incoming ? zero : fb.sub(kinematics.at(3 * i - 4), half_log_s_hat);
        Value rapidity = incoming ? zero : fb.sub(kinematics.at(3 * i - 2), boost);
        std::size_t prev = _ring_order[(position[i] + N - 1) % N];
        std::size_t next = _ring_order[(position[i] + 1) % N];
        Value leg_min;
        for (std::size_t j = 0; j < N; ++j) {
            if (j != i) {
                leg_min = leg_min ? fb.min(leg_min, pair(i, j)) : pair(i, j);
            }
        }
        ValueVec row{
            log_pt,
            rapidity,
            pair(i, prev),
            pair(i, next),
            pair(i, 0),
            pair(i, 1),
            leg_min,
            fb.full({incoming ? 1. : 0., batch})
        };
        Value position_one_hot = fb.one_hot(
            fb.full({static_cast<me_int_t>(i), batch}), static_cast<me_int_t>(N)
        );
        leg_rows.push_back(fb.cat({fb.stack(row), position_one_hot}));
        ring_min = ring_min ? fb.min(ring_min, pair(i, next)) : pair(i, next);
        pair_min = pair_min ? fb.min(pair_min, leg_min) : leg_min;
    }
    auto [all_rows, counts] = fb.batch_cat(leg_rows);
    features.leg_embeddings =
        fb.batch_split(_leg_net.build_function(fb, {all_rows}).at(0), counts);
    Value pool =
        fb.mul(fb.sum(features.leg_embeddings), full(1. / N, _options.feature_dim));
    ValueVec globals{log_x1, log_x2, boost, ring_min, pair_min};
    for (auto index : _segment_index) {
        globals.push_back(scaled_values.at(index));
    }
    features.context = fb.cat({fb.stack(globals), pool});
    // per outgoing leg its invariants with every leg, plus 0 for no anchor
    for (std::size_t j = 0; j < n_out; ++j) {
        ValueVec row;
        for (std::size_t k = 0; k < N; ++k) {
            row.push_back(pair(_incoming_count + j, k));
        }
        row.push_back(zero);
        features.pair_rows.push_back(fb.stack(row));
    }
    return features;
}

Value DiscreteFlavorSequence::pointer_scores(
    FunctionBuilder& fb, const Features& features, Value node
) const {
    std::size_t n_out = _leg_count - _incoming_count;
    std::size_t leg_dim = 3 * type_count, tags = tag_dim(_line_options);
    Value states = fb.gather_vector(
        fb.gather_int(node, table(fb, "state_rows")), table(fb, "node_states")
    );
    Value anchor = fb.gather_int(node, table(fb, "anchors"));
    ValueVec rows;
    for (std::size_t j = 0; j < n_out; ++j) {
        std::vector<me_int_t> columns;
        for (std::size_t k = 0; k < leg_dim; ++k) {
            columns.push_back(static_cast<me_int_t>(j * leg_dim + k));
        }
        for (std::size_t k = 0; k < tags; ++k) {
            columns.push_back(static_cast<me_int_t>(n_out * leg_dim + k));
        }
        ValueVec parts;
        if (_options.features == momenta) {
            parts.push_back(features.leg_embeddings.at(_incoming_count + j));
            parts.push_back(fb.stack({fb.gather(anchor, features.pair_rows.at(j))}));
        }
        parts.push_back(fb.select(states, columns));
        parts.push_back(features.context);
        rows.push_back(fb.cat(parts));
    }
    auto [all_rows, counts] = fb.batch_cat(rows);
    auto scores =
        fb.batch_split(_pointer_net.build_function(fb, {all_rows}).at(0), counts);
    return fb.cat(scores);
}

Mapping::Result DiscreteFlavorSequence::walk(
    FunctionBuilder& fb,
    const NamedVector<Value>& conditions,
    Value random,
    Value flavor,
    bool training
) const {
    bool forward = static_cast<bool>(random);
    std::size_t S = _step_count, W = _width, F = _flavor_count;
    std::size_t K = _line_options;
    auto features = build_features(fb, conditions);
    auto batch = features.batch_size;
    Value zero_int = fb.full({static_cast<me_int_t>(0), batch});
    auto full = [&](double value, std::size_t count) {
        return fb.full({value, batch, static_cast<me_int_t>(count)});
    };
    auto bounded = [&](Value logits, double bound, std::size_t count) {
        return fb.mul(
            fb.scaled_tanh(fb.mul(logits, full(4. / bound, count))),
            full(bound / 4., count)
        );
    };
    auto normalised = [&](Value weights, std::size_t count) {
        // uniform if all weights vanish
        return fb.collect_channel_weights(
            weights, iota_int(count), static_cast<me_int_t>(count)
        );
    };

    // the density mixes q_theta, the prior and the prior with uniform line counts
    double w_learned = 1. - _options.floor_prior - _options.floor_class;
    double w_prior = _options.floor_prior, w_class = _options.floor_class;
    double tau = forward && training ? _options.train_temper : 0.;
    w_learned *= 1. - tau;
    w_prior *= 1. - tau;
    w_class = (1. - tau) * w_class + tau;
    bool mixed = w_learned < 1.;
    bool use_class = w_class > 0.;

    Value pi_initial = normalised(
        fb.mul(
            conditions.at(2),
            fb.gather_vector(zero_int, nested_vector2<double>{_initial_weights})
        ),
        _initial_count
    );
    Value pi_lines, u_lines;
    if (use_class) {
        pi_lines = fb.matmul(pi_initial, _line_priors, std::vector<double>(K, 0.));
        // 1 where a line count is possible, 0 where it is not
        Value possible = fb.div(pi_lines, fb.add(pi_lines, full(1e-300, K)));
        u_lines = normalised(possible, K);
    }
    ValueVec uniforms;
    Value component_one_hot, class_lines;
    if (forward) {
        uniforms = fb.unstack(fb.random(batch, static_cast<me_int_t>(S + 1)));
        if (mixed) {
            auto component = fb.sample_discrete_probs(
                random,
                fb.gather_vector(
                    zero_int, nested_vector2<double>{{w_learned, w_prior, w_class}}
                )
            )[0];
            component_one_hot = fb.one_hot(component, static_cast<me_int_t>(3));
        }
        if (use_class) {
            class_lines = fb.sample_discrete_probs(uniforms.at(S), u_lines)[0];
        }
    }
    // the rows of the components, by masks of the drawn component
    auto mix = [&](Value learned, Value prior, Value cls, std::size_t count) {
        auto mask = [&](std::size_t col) {
            return fb.matmul(
                component_one_hot,
                expand_column(count, 3, col),
                std::vector<double>(count, 0.)
            );
        };
        Value row = fb.add(fb.mul(mask(0), learned), fb.mul(mask(1), prior));
        return cls
            ? fb.add(row, fb.mul(mask(2), cls))
            : fb.add(row, fb.mul(mask(2), prior));
    };

    ValueVec learned_probs, prior_probs;
    // step I: the parton densities times the weights
    Value initial_logits = _initial_net.build_function(fb, {features.context}).at(0);
    Value learned_row = fb.softmax_prior(
        bounded(initial_logits, _options.bound_initial, _initial_count), pi_initial
    );
    Value choice;
    if (forward) {
        Value row = learned_row;
        if (mixed) {
            Value cls;
            if (use_class) {
                cls = normalised(
                    fb.mul(pi_initial, fb.gather_vector(class_lines, _line_priors)),
                    _initial_count
                );
            }
            row = mix(learned_row, pi_initial, cls, _initial_count);
        }
        choice = fb.sample_discrete_probs(uniforms.at(0), row)[0];
    } else {
        choice = fb.gather_int(flavor, table(fb, "path_choices"));
    }
    learned_probs.push_back(fb.sample_discrete_probs_inverse(choice, learned_row)[1]);
    prior_probs.push_back(fb.sample_discrete_probs_inverse(choice, pi_initial)[1]);
    Value initial = choice;
    Value node = fb.gather_int(initial, _root_children);
    Value lines;

    for (std::size_t s = 1; s < S; ++s) {
        Value offset = fb.gather_int(node, table(fb, "row_offsets"));
        Value prior_row = fb.gather_vector(node, table(fb, "child_priors"));
        ValueVec labels;
        for (std::size_t c = 0; c < W; ++c) {
            labels.push_back(fb.gather_int(
                fb.add_int(offset, Value(static_cast<me_int_t>(c))),
                table(fb, "child_labels")
            ));
        }
        Value space;
        if (s == 1 && _options.learn_patterns) {
            space =
                _lines_net
                    .build_function(
                        fb,
                        {fb.cat(
                            {features.context,
                             fb.one_hot(initial, static_cast<me_int_t>(_initial_count))}
                        )}
                    )
                    .at(0);
        } else if (s == 2 && _options.learn_patterns) {
            space =
                _pattern_net
                    .build_function(
                        fb,
                        {fb.cat(
                            {features.context,
                             fb.one_hot(initial, static_cast<me_int_t>(_initial_count)),
                             fb.one_hot(lines, static_cast<me_int_t>(K))}
                        )}
                    )
                    .at(0);
        } else if (s >= 3 && _pointer_depths[s] && _options.learn_pointers) {
            space = pointer_scores(fb, features, node);
        }
        learned_row = prior_row;
        if (space) {
            space = fb.cat({space, fb.full({0., batch, static_cast<me_int_t>(1)})});
            ValueVec logits;
            for (auto& label : labels) {
                logits.push_back(fb.gather(label, space));
            }
            Value bounded_logits = fb.mul(
                fb.scaled_tanh(fb.mul(
                    fb.stack(logits),
                    fb.gather_vector(node, table(fb, "child_bound_inv"))
                )),
                fb.gather_vector(node, table(fb, "child_bound_scale"))
            );
            learned_row = fb.softmax_prior(bounded_logits, prior_row);
        }
        if (forward) {
            Value row = learned_row;
            if (mixed) {
                Value cls;
                if (s == 1 && use_class) {
                    // the drawn line count, forced
                    Value line_one_hot =
                        fb.one_hot(class_lines, static_cast<me_int_t>(K + 1));
                    ValueVec forced;
                    for (auto& label : labels) {
                        forced.push_back(fb.gather(label, line_one_hot));
                    }
                    cls = fb.stack(forced);
                }
                row = mix(learned_row, prior_row, cls, W);
            }
            choice = fb.sample_discrete_probs(uniforms.at(s), row)[0];
        } else {
            choice = fb.gather_int(
                fb.add_int(flavor, Value(static_cast<me_int_t>(s * F))),
                table(fb, "path_choices")
            );
        }
        Value prior_prob = fb.sample_discrete_probs_inverse(choice, prior_row)[1];
        prior_probs.push_back(prior_prob);
        learned_probs.push_back(
            space ? fb.sample_discrete_probs_inverse(choice, learned_row)[1]
                  : prior_prob
        );
        Value chosen = fb.add_int(offset, choice);
        if (s == 1) {
            lines = fb.gather_int(chosen, table(fb, "child_labels"));
        }
        node = fb.gather_int(chosen, table(fb, "child_nodes"));
    }

    Value learned_prob = fb.product(learned_probs);
    Value prob = learned_prob;
    if (mixed) {
        Value prior_prob = fb.product(prior_probs);
        Value floor = Value(w_prior);
        if (use_class) {
            // pi_cls / pi = u_L / pi(L | x)
            Value ratio = fb.div(
                fb.gather(lines, u_lines),
                fb.max(fb.gather(lines, pi_lines), Value(1e-300))
            );
            floor = fb.add(fb.mul(ratio, Value(w_class)), Value(w_prior));
        }
        prob =
            fb.add(fb.mul(learned_prob, Value(w_learned)), fb.mul(prior_prob, floor));
    }
    if (forward) {
        Value index = fb.gather_int(node, table(fb, "leaf_flavors"));
        return {{output_types().keys(), {index}}, fb.div(Value(1.), prob)};
    }
    // the input is not recovered: the steps draw their own random numbers
    return {{input_types().keys(), {fb.full({0.5, batch})}}, prob};
}

Mapping::Result DiscreteFlavorSequence::build_forward_impl(
    FunctionBuilder& fb,
    const NamedVector<Value>& inputs,
    const NamedVector<Value>& conditions
) const {
    return walk(fb, conditions, inputs.at(0), Value(), false);
}

Mapping::Result DiscreteFlavorSequence::build_inverse_impl(
    FunctionBuilder& fb,
    const NamedVector<Value>& inputs,
    const NamedVector<Value>& conditions
) const {
    return walk(fb, conditions, Value(), inputs.at(0), false);
}

NamedVector<Value> DiscreteFlavorSequence::build_forward_sample(
    FunctionBuilder& fb,
    const ValueVec& inputs,
    const ValueVec& conditions,
    bool training
) const {
    if (inputs.size() != 1 || conditions.size() != condition_types().size()) {
        throw error("one input and the conditions of the mapping");
    }
    auto [outputs, det] = walk(
        fb, {condition_types().keys(), conditions}, inputs.at(0), Value(), training
    );
    outputs.push_back("det", det);
    return outputs;
}

void DiscreteFlavorSequence::initialize_globals(
    ContextPtr context, std::optional<std::uint64_t> seed
) const {
    // the subprocess may be set up again in the same context
    for (auto net :
         {&_leg_net, &_initial_net, &_lines_net, &_pattern_net, &_pointer_net}) {
        for (auto& name : net->global_names()) {
            if (context->global_exists(name)) {
                context->delete_global(name);
            }
        }
    }
    if (_options.features == momenta) {
        _leg_net.initialize_globals(context, seed);
    }
    _initial_net.initialize_globals(context, seed);
    if (_options.learn_patterns) {
        _lines_net.initialize_globals(context, seed);
        _pattern_net.initialize_globals(context, seed);
    }
    if (_options.learn_pointers &&
        std::any_of(_pointer_depths.begin(), _pointer_depths.end(), std::identity{})) {
        _pointer_net.initialize_globals(context, seed);
    }
    bool is_cpu = context->device() == cpu_device();
    auto define = [&](const std::string& name, DataType dtype, const SizeVec& shape) {
        auto full_name = prefixed_name(_prefix, name);
        if (context->global_exists(full_name)) {
            context->delete_global(full_name);
        }
        auto global = context->define_global(full_name, dtype, shape, false);
        Tensor host = is_cpu ? global : Tensor(dtype, global.shape());
        return std::pair{global, host};
    };
    auto store_ints =
        [&](const std::string& name, const std::vector<me_int_t>& values) {
            auto [global, host] = define(name, DataType::dt_int32, {values.size()});
            auto view = host.view<me_int_t, 2>()[0];
            for (std::size_t i = 0; i < values.size(); ++i) {
                view[i] = values[i];
            }
            if (!is_cpu) {
                global.copy_from(host);
            }
        };
    auto store_floats =
        [&](const std::string& name, const nested_vector2<double>& values) {
            auto [global, host] = define(
                name, DataType::dt_float64, {values.size(), values.at(0).size()}
            );
            auto view = host.view<double, 3>()[0];
            for (std::size_t i = 0; i < values.size(); ++i) {
                for (std::size_t j = 0; j < values[i].size(); ++j) {
                    view[i][j] = values[i][j];
                }
            }
            if (!is_cpu) {
                global.copy_from(host);
            }
        };
    store_ints("child_nodes", _child_nodes);
    store_ints("child_labels", _child_labels);
    store_ints("row_offsets", _row_offsets);
    store_ints("anchors", _anchors);
    store_ints("leaf_flavors", _leaf_flavors);
    store_ints("path_choices", _path_choices);
    store_ints("state_rows", _state_rows);
    store_floats("child_priors", _child_priors);
    store_floats("child_bound_inv", _child_bound_inv);
    store_floats("child_bound_scale", _child_bound_scale);
    store_floats("node_states", _node_states);
}
