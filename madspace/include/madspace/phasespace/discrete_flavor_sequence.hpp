#pragma once

#include "madspace/phasespace/base.hpp"
#include "madspace/phasespace/mlp.hpp"

namespace madspace {

/**
 * Learned flavour sampling as a sequence of steps along a prefix tree: the
 * initial state @f$I@f$, the number of quark lines @f$L@f$, the flavour
 * pattern @f$C@f$, the final slot of each quark and antiquark @f$P_k@f$ and the
 * entry among those sharing all of these @f$R@f$,
 * @f$q_\theta(f) = q_I\, q_L\, q_C \prod_k q_{P_k}\, \pi_R@f$.
 *
 * Every step chooses among the children of its tree node. Its prior is the
 * ratio of the constant flavour weights below each child, except at the
 * initial state, whose prior is the parton-density product times the weights.
 * A learned step multiplies its prior by the softmax of bounded logits,
 * @f$c \tanh(s / c)@f$: of an @ref MLP of the context for @f$I@f$, @f$L@f$ and
 * @f$C@f$, and of a pointer network scoring each final leg for @f$P_k@f$. The
 * context is built from the invariants of the momenta (or the conditioning
 * input). @f$R@f$ is never learned. Untrained, the sampler gives the flat
 * flavour prior exactly. The density is the mixture
 * @f$q = (1-\epsilon_0-\epsilon_1) q_\theta + \epsilon_0 \pi + \epsilon_1
 * \pi_\mathrm{cls}@f$ with the prior @f$\pi@f$ and the prior with uniform line
 * counts @f$\pi_\mathrm{cls}@f$. In training mode the samples are drawn from
 * @f$(1-\tau) q + \tau \pi_\mathrm{cls}@f$ instead, the inverse still giving
 * @f$q@f$. The input picks the mixture component; the steps use random
 * numbers drawn in the graph.
 *
 * `batch` is the leading batch dimension, `n` the number of legs, `i` the
 * number of initial states.
 *
 * **Inputs**
 * - `random_0` – `float`, shape `(batch,)` – one uniform number.
 *
 * **Conditions**
 * - `flavor_momenta` – `float`, shape `(batch, n, 4)` – the momenta.
 * - `flavor_x` – `float`, shape `(batch, 2)` – the momentum fractions.
 * - `flavor_initial_prior` – `float`, shape `(batch, i)` – the parton-density
 *   product of each initial state.
 * - `condition` – `float`, shape `(batch, condition_dim)` – conditioning input,
 *   for the latent feature mode only.
 *
 * **Outputs**
 * - `index_0` – `int`, shape `(batch,)` – the chosen flavour.
 *
 * In addition every mapping returns a `weight` (`float`, shape `(batch,)`), the
 * Jacobian of the transformation.
 */
class DiscreteFlavorSequence : public Mapping {
public:
    /// The step kinds of a flavour path.
    enum StepKind {
        step_initial,
        step_lines,
        step_pattern,
        step_pointer,
        step_rank,
        step_pad
    };
    /// What the context of the learned steps is built from.
    enum FeatureMode { momenta, latent, none };

    /// Hyperparameters.
    struct Options {
        /// @f$\epsilon_0@f$, the mixture weight of the prior.
        double floor_prior = 0.03;
        /// @f$\epsilon_1@f$, the mixture weight of the prior with uniform line counts.
        double floor_class = 0.02;
        /// @f$\tau@f$, the training share of the prior with uniform line counts.
        double train_temper = 0.3;
        /// Logit bound of the initial state.
        double bound_initial = 2.5;
        /// Logit bound of the line count and pattern.
        double bound_pattern = 3.;
        /// Logit bound of the slots with at most two quark lines.
        double bound_pointer = 3.;
        /// Logit bound of the slots with three or more quark lines.
        double bound_pointer_3l = 2.;
        /// Width of the leg embedding.
        std::size_t feature_dim = 32;
        /// Hidden width of the networks.
        std::size_t hidden_dim = 64;
        /// Layers of the networks.
        std::size_t layers = 2;
        /// What the context is built from.
        FeatureMode features = momenta;
        /// Width of the conditioning input, for the latent mode.
        std::size_t condition_dim = 0;
        /// Whether the line count and pattern are learned.
        bool learn_patterns = true;
        /// Whether the slots are learned.
        bool learn_pointers = true;
        /// Activation of the networks.
        MLP::Activation activation = MLP::leaky_relu;
        /// Float type of the networks (see @ref MLP).
        DataType precision = DataType::dt_float64;
    };

    /**
     * @param flavor_steps    Per flavour, the label of each step: initial state,
     *                        line count, pattern, slots, rank, padding (0).
     * @param step_kinds      Per flavour, the @ref StepKind of each step; the
     *                        first three are initial, lines and pattern, the
     *                        padding comes last.
     * @param step_types      Per flavour and pointer step, 1 + antiquark +
     *                        2 class (A, B, new), 0 for other steps.
     * @param step_anchors    Per flavour and step, the leg at the other end of
     *                        the line being placed, -1 if none.
     * @param flavor_weights  The constant weight of each flavour, the factor of
     *                        its prior the parton densities do not give.
     * @param initial_types   Per initial state, the colour type of the two
     *                        incoming legs read outgoing: 0 other, 1 triplet,
     *                        2 antitriplet, 3 octet.
     * @param token_count     Number of pattern labels.
     * @param ring_order      Cyclic order of the legs (the colour order).
     * @param incoming_count  Number of incoming legs, 2.
     * @param leg_count       Number of legs.
     * @param prefix          Prefix for the global names.
     * @param options         Hyperparameters.
     */
    DiscreteFlavorSequence(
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
    );

    /**
     * The forward map, in training mode drawing from the tempered mixture; its
     * weight is then the inverse of the tempered density.
     *
     * @param fb          Function builder.
     * @param inputs      The inputs, as for `build_forward`.
     * @param conditions  The conditions, as for `build_forward`.
     * @param training    Whether to draw from the tempered mixture.
     */
    NamedVector<Value> build_forward_sample(
        FunctionBuilder& fb,
        const ValueVec& inputs,
        const ValueVec& conditions,
        bool training
    ) const;

    /// Number of flavours.
    std::size_t flavor_count() const { return _flavor_count; }
    /// Number of initial states.
    std::size_t initial_count() const { return _initial_count; }
    /// Number of steps of every path.
    std::size_t step_count() const { return _step_count; }
    /// Number of prefix-tree nodes, without the root.
    std::size_t node_count() const { return _node_parent.size(); }
    /// Number of options of the widest step after the initial state.
    std::size_t step_width() const { return _width; }
    /// Number of legs.
    std::size_t leg_count() const { return _leg_count; }
    /// What the context is built from.
    FeatureMode feature_mode() const { return _options.features; }
    /// A flavour of each initial state, for its parton densities.
    const std::vector<me_int_t>& initial_flavors() const { return _initial_flavors; }

    /**
     * @param context  Context receiving the globals.
     * @param seed     Seed for the random initialization.
     */
    void initialize_globals(
        ContextPtr context, std::optional<std::uint64_t> seed = std::nullopt
    ) const;

private:
    struct Features;
    Result build_forward_impl(
        FunctionBuilder& fb,
        const NamedVector<Value>& inputs,
        const NamedVector<Value>& conditions
    ) const override;
    Result build_inverse_impl(
        FunctionBuilder& fb,
        const NamedVector<Value>& inputs,
        const NamedVector<Value>& conditions
    ) const override;
    Result walk(
        FunctionBuilder& fb,
        const NamedVector<Value>& conditions,
        Value random,
        Value flavor,
        bool training
    ) const;
    Features
    build_features(FunctionBuilder& fb, const NamedVector<Value>& conditions) const;
    Value
    pointer_scores(FunctionBuilder& fb, const Features& features, Value node) const;
    Value table(FunctionBuilder& fb, const std::string& name) const;

    Options _options;
    std::string _prefix;
    std::size_t _flavor_count;
    std::size_t _step_count;
    std::size_t _initial_count;
    std::size_t _line_options;
    std::size_t _token_count;
    std::size_t _incoming_count;
    std::size_t _leg_count;
    std::size_t _width;
    std::size_t _state_dim;
    std::vector<me_int_t> _ring_order;
    std::vector<me_int_t> _initial_flavors;
    std::vector<double> _initial_weights;
    // per line count, the prior of each initial state's lines
    nested_vector2<double> _line_priors;
    std::vector<bool> _pointer_depths;
    // prefix tree, nodes 0.. at depths 1..S
    std::vector<me_int_t> _node_parent;
    std::vector<me_int_t> _node_depth;
    std::vector<me_int_t> _root_children;
    std::vector<me_int_t> _row_offsets;
    std::vector<me_int_t> _child_nodes;
    std::vector<me_int_t> _child_labels;
    std::vector<me_int_t> _anchors;
    std::vector<me_int_t> _leaf_flavors;
    std::vector<me_int_t> _path_choices;
    std::vector<me_int_t> _state_rows;
    nested_vector2<double> _child_priors;
    nested_vector2<double> _child_bound_inv;
    nested_vector2<double> _child_bound_scale;
    nested_vector2<double> _node_states;
    // invariants: legs pairs, then the ring segments
    nested_vector2<double> _invariant_factors;
    nested_vector2<me_int_t> _pair_index;
    std::vector<me_int_t> _segment_index;
    MLP _leg_net;
    MLP _initial_net;
    MLP _lines_net;
    MLP _pattern_net;
    MLP _pointer_net;
};

} // namespace madspace
