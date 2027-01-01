#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "madspace/nlo/common.hpp"
#include "madspace/nlo/cuts.hpp"
#include "madspace/nlo/fks_limits.hpp"
#include "madspace/nlo/fks_mapping.hpp"
#include "madspace/nlo/fks_subtraction.hpp"
#include "madspace/nlo/iteration_state.hpp"
#include "madspace/nlo/luminosity.hpp"
#include "madspace/nlo/mcatnlo_born.hpp"
#include "madspace/nlo/mcatnlo_color_flow.hpp"
#include "madspace/nlo/mcatnlo_counterterm.hpp"
#include "madspace/nlo/mcatnlo_delta.hpp"
#include "madspace/nlo/mcatnlo_mass_shell.hpp"
#include "madspace/nlo/mcatnlo_scale.hpp"
#include "madspace/nlo/mcatnlo_subtraction.hpp"
#include "madspace/nlo/scale.hpp"
#include "madspace/phasespace/base.hpp"
#include "madspace/phasespace/flow.hpp"
#include "madspace/phasespace/integrand.hpp"
#include "madspace/phasespace/matrix_element.hpp"
#include "madspace/phasespace/pdf.hpp"
#include "madspace/phasespace/vegas.hpp"

namespace madspace {

/**
 * The MC@NLO integrand of one Born channel [2], as sigintF of
 * driver_mintMC.f gives it for one point with the explicit sum over the FKS
 * configurations (FKSExplicitSum) and the MC counterterms at the sampled Born
 * color flow (MCSubtractionAtFixedFlow), without folding and without the
 * repartition of the H events.
 *
 * A point is a Born and the variables of the radiation, the random numbers of
 * @ref FKSKinematics, which every FKS configuration radiates from. The Born,
 * its scales and its luminosity are evaluated once per point. At the
 * Born the integrand draws a color flow (@ref MCatNLOColorFlow) and takes the
 * range of the shower scale (@ref MCatNLOShowerScale), whose hard scale is
 * that of the S events. Per configuration the
 * real emission and its counterterms (@ref FKSSubtraction with the MC@NLO
 * counterterms), the MC counterterms (@ref MCatNLOSpinVector,
 * @ref MCatNLOBorn, @ref MCatNLOCounterterm) and their split into the S and
 * H events (@ref MCatNLOSubtraction) follow, and the n-body part (the Born,
 * @ref FKSSoftVirtual and the virtual) once at the n-body configuration of
 * MadFKS. The MC counterterms, the G replacement and the FKS counterterms
 * count only where the soft counter-event of the configuration passes the
 * cuts (passcuts_nbody), the probability @f$P@f$ of no emission is one
 * elsewhere, and the real emission counts where the event passes them
 * (passcuts_n1body). The n-body part takes the cuts of the soft counter-event
 * of the n-body configuration and is spread over the random numbers of the
 * radiation as MadFKS spreads it (compute_prefactors_nbody), by the Jacobian
 * of that counter-event over its volume @f$\xi_\mathrm{max} \hat{s} /
 * (16 \pi^2)@f$ and over the cutoffs @f$(1 - \xi_\mathrm{tiny}) (1 -
 * y_\mathrm{tiny})@f$ of the sampling, so that the spread integrates to one
 * over the radiation (MadFKS divides by the cutoffs for a final-state emitter
 * only). The Jacobian is that of the quadratic sampling of @f$\xi@f$ also
 * where the kinematics sample @f$\log(1 - \xi)@f$ of an incoming emitter
 * (their `xi_jacobian` divided out), as MadFKS keeps the measure of the Born
 * quadratic.
 *
 * Each contribution is a weight line of MadFKS: its coefficients per NLO
 * order times @f$g_s^p@f$ at its own kinematics, the luminosity of each of
 * its flavors, the Jacobian of its kinematics, the flux and the channel
 * weight (see @ref FKSWeights). The real emission and the MC counterterms
 * take the scales and the coupling of the event, the MC counterterms the
 * luminosity at the momentum fractions of their connection and the factor
 * @f$1 / p_c@f$ of the drawn flow, the soft and soft-collinear counterterms
 * and the n-body part those of the Born and the collinear counterterm those
 * of its counter-event.
 *
 * The shower scale of the H event of a configuration is that of
 * @ref MCatNLOHEventScale, with the reference scale of its real process from
 * @ref MCatNLOShowerScale along the real configuration of the channel, at
 * the event in the center-of-mass frame of the Born, where MadFKS clusters
 * it (p_ev), and the S events where the soft counter-event of the
 * configuration passes the cuts and the Born has a color flow.
 *
 * The H event of a configuration and a real flavor sums its lines with that
 * flavor. The S event of a flavor of the Born sums the n-body part of that
 * flavor and the S lines of every configuration whose real flavor has it as
 * its underlying Born, as sum_identical_contributions of fks_singular.f. The
 * absolute weight is the sum of the absolute values of these events (the
 * integrand of fill_mint_function_NLOPS), the weight their sum, which equals
 * the fixed-order integrand where the MC counterterms cancel.
 *
 * The matrix elements come through @ref MatrixElement as in
 * @ref FKSChannelIntegrand, at @f$\alpha_s = 1 / (4 \pi)@f$ and the
 * electroweak coupling of the model, the Born also with the weights of its
 * color flows. Its spin correlations with the vectors of the collinear limit
 * and of the MC counterterms at the mother of every configuration come from its
 * helicity flips, or from one more call per configuration where the library
 * does not give them.
 * The virtual takes the virtual trick of @ref FKSChannelIntegrand.
 *
 * `batch` is the leading batch dimension, `n` the number of particles of the
 * Born, `k` that of FKS configurations, `r` the largest number of real
 * flavors of a configuration, `f` that of the flavors of the Born, `b` the
 * number of Born orders and `o` that of NLO orders.
 *
 * **Arguments**
 * - `random` – `float`, shape `(batch, d)` – the random numbers of
 *   @ref FKSKinematics.
 * - `flow_random` – `float`, shape `(batch,)` – the random number of the
 *   draw of the color flow.
 * - `scale_random` – `float`, shape `(batch,)` – that of the hard shower
 *   scale.
 * - `event_random` – `float`, shape `(batch,)` – that of the side of the
 *   color line of g > g g and of the color partner of the mother in the H
 *   events (`random` of @ref MCatNLOHEventScale).
 * - `pick_random` – `float`, shape `(batch,)` – that of the pick of the
 *   event of the point.
 * - `virtual_mask` – `float`, shape `(batch,)` – nonzero for the points that
 *   take the virtual.
 * - `virtual_coefficients` – `float`, shape `(batch, o, f)` – the coefficients
 *   @f$c_{oa}@f$ of the approximation of the virtual (see @ref virtual_trick),
 *   `f` = @ref virtual_feature_count of the Born.
 * - `virtual_fraction` – `float`, shape `(batch,)` – its fraction.
 *
 * **Returns**
 * - `weight` – `float`, shape `(batch,)` – the sum of the S and H events.
 * - `abs_weight` – `float`, shape `(batch,)` – the sum of their absolute
 *   values.
 * - `s_weights` – `float`, shape `(batch, f)` – the S event of each flavor of
 *   the Born.
 * - `h_weights` – `float`, shape `(batch, k, r)` – the H event of each
 *   configuration and real flavor, zero beyond its flavors.
 * - `nbody_weights` – `float`, shape `(batch, f)` – the n-body part of the S
 *   events.
 * - `s_configuration_weights` – `float`, shape `(batch, k, r)` – the S lines
 *   of each configuration and real flavor.
 * - `lines` – `float`, shape `(batch, k, 10, r)` – the lines of each
 *   configuration and real flavor, by the types of the weight lines of
 *   MadFKS of line_types(): 1 (the real of the H event), 11 (that of the S
 *   event), 12 and 13 (the MC counterterms of the S and H events, summed over
 *   the connections), 4, 5 and 6 (the soft, collinear and soft-collinear
 *   counterterms of the S event) and 8, 9 and 10 (those of the H event).
 * - `nbody_lines` – `float`, shape `(batch, 3, f)` – the n-body lines of each
 *   flavor of the Born: types 2 (the Born), 3 (the soft-virtual part) and 14
 *   (the virtual with the virtual trick).
 * - `probne` – `float`, shape `(batch, k)` – @f$P@f$ of each configuration.
 * - `color_flow` – `int`, shape `(batch,)` – the drawn color flow of the Born.
 * - `color_flow_factor` – `float`, shape `(batch,)` – its probability, zero
 *   where the Born is not evaluated.
 * - `reference_scale`, `scale_min`, `scale_max`, `scale_hard` – `float`,
 *   shape `(batch,)` – those of @ref MCatNLOShowerScale.
 * - `h_scales` – `float`, shape `(batch, k)` – the shower scale of the H
 *   event of each configuration, zero where it has no event.
 * - `h_sides` – `int`, shape `(batch, k)` – the side of its colors (see
 *   mcatnlo_event_colors of madspace.nlo.mcatnlo).
 * - `event_sign` – `float`, shape `(batch,)` – the sign of the event of the
 *   point, which pick_unweight_contr of MadFKS picks among its S and H
 *   events with the probability of their absolute values, zero without
 *   events.
 * - `event_type` – `int`, shape `(batch,)` – 0 for an S event, 1 + c for
 *   the H event of configuration c.
 * - `event_flavor` – `int`, shape `(batch,)` – the flavor of the Born of an
 *   S event, the real flavor of the configuration of an H event.
 * - `event_color` – `int`, shape `(batch,)` – the Born flow of an S event,
 *   2 flow + side of an H event.
 * - `event_momenta` – `float`, shape `(batch, n + 1, 4)`, `event_x1`,
 *   `event_x2` – `float`, shape `(batch,)` – its momenta in the lab frame,
 *   for an S event those of the Born and a zero slot last, and momentum
 *   fractions.
 * - `event_shower_scale`, `event_ren_scale`, `event_fact_scale1`,
 *   `event_fact_scale2`, `event_alpha_s` – `float`, shape `(batch,)` – its
 *   shower scale, the hard scale for an S event (-1 for an H event of
 *   MC@NLO-Delta, whose lines have their own), and the scales and alpha_s
 *   of its kinematics, those of the Born for an S event.
 * - `event_lines` – `float`, shape `(batch, n + 1, 2)` – with MC@NLO-Delta
 *   the starting scales of the color and anticolor line of each particle of
 *   the event (see @ref MCatNLODelta), zero without.
 * - `delta_status` – `int`, shape `(batch, k)` – the status of
 *   @ref MCatNLODelta of each configuration, zero without MC@NLO-Delta.
 * - `lo_weight` – `float`, shape `(batch,)` – the Born alone, part of the
 *   weight.
 * - `virtual_residual` – `float`, shape `(batch,)` – the part of the weight
 *   from the evaluated virtual (see @ref FKSChannelIntegrand).
 * - `virtual` – `float`, shape `(batch, o)` – the virtual where it is
 *   evaluated, zero elsewhere.
 * - `virtual_features` – `float`, shape `(batch, f)` – the features of the
 *   approximation of the virtual.
 * - `born` – `float`, shape `(batch, b)` – the Born of the n-body part where
 *   it is evaluated.
 * - `evaluated` – `float`, shape `(batch,)` – one where the virtual is
 *   evaluated.
 * - `momenta` – `float`, shape `(batch, k, n + 1, 4)`, `x1`, `x2` – `float`,
 *   shape `(batch, k)` – the event of each configuration.
 * - `born_momenta` – `float`, shape `(batch, n, 4)`, `born_x1`, `born_x2` –
 *   `float`, shape `(batch,)` – the Born.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] S. Frixione, B. R. Webber, "Matching NLO QCD computations and parton
 *   shower simulations", https://arxiv.org/abs/hep-ph/0204244
 * - [3] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 */
class MCatNLOChannelIntegrand : public FunctionGenerator {
public:
    /**
     * @param kinematics       The kinematics of the channel, a Born shared by
     *                         all configurations.
     * @param kernels          The splitting kernels, for @f$k_\perp@f$.
     * @param subtraction      The real emission and its counterterms, with
     *                         the MC@NLO counterterms.
     * @param soft_virtual     The n-body part without the Born and the
     *                         virtual.
     * @param orders           The coupling orders, for the powers of
     *                         @f$g_s@f$.
     * @param shower_scale     The shower scales of the Born.
     * @param real_shower_scales Per configuration the reference scale of its
     *                         real process along its configurations, without
     *                         the boost to the partonic frame.
     * @param real_channels    Per configuration and Born channel the
     *                         configuration of its real process that
     *                         @p real_shower_scales takes (real_from_born_conf,
     *                         from 0).
     * @param h_event_scale    The shower scales of the H events.
     * @param color_flow       The draw of the Born color flow.
     * @param spin_vector      The spin vector of the MC counterterms.
     * @param mc_born          The Born of the MC counterterms.
     * @param counterterm      The MC counterterms.
     * @param split            The split into the S and H events.
     * @param cuts             The generation cuts of the real processes,
     *                         with `fks_index` for the layout.
     * @param scale            The scales, of the real processes.
     * @param running_coupling @f$\alpha_s@f$ at the renormalization scale.
     * @param luminosity       The luminosity of every flavor that the
     *                         integrand takes, with `all_groups`, one group
     *                         per flavor.
     * @param real_flavors     Per configuration its real flavors, groups of
     *                         @p luminosity.
     * @param born_flavors     The flavors of the Born, groups of
     *                         @p luminosity.
     * @param real_born_flavors Per configuration the flavor of the Born under
     *                         each of its real flavors, a position in
     *                         @p born_flavors.
     * @param born             The Born library: inputs `momenta_in`,
     *                         `alpha_s_in`, `g_ew_in`, `spin_legs_in`,
     *                         `spin_vectors_in`, outputs `squared_orders_out`,
     *                         `diagram_amp2_out`, `spin_correlated_out`,
     *                         `color_flow_weights_out` and
     *                         `color_correlated_out` with at least two
     *                         colored legs.
     * @param reals            The real libraries, as for
     *                         @ref FKSChannelIntegrand.
     * @param loop             The loop library, as for
     *                         @ref FKSChannelIntegrand.
     * @param real_indices     Per configuration its real matrix element.
     * @param spin_legs        Per configuration the Born leg of a gluon or
     *                         photon mother, -1 for the others.
     * @param color_representations Per Born leg its color representation.
     * @param channel          The Born diagram of the channel.
     * @param nbody_configuration The configuration of the n-body part.
     * @param g_ew             The electroweak coupling of the libraries.
     * @param alpha            The QED coupling of the counterterms.
     * @param delta            MC@NLO-Delta: the no-emission probability and
     *                         the starting scales of the lines of the events,
     *                         with a split that takes the probability.
     * @throws std::invalid_argument if the pieces do not fit together, the
     *         subtraction has no MC@NLO counterterms, the Born of a point
     *         depends on the configuration, the scales take the
     *         scale of the user, the luminosity is not that of every group at
     *         once or takes dressed leptons, or a table has another length than
     *         the configurations or points to no flavor.
     */
    MCatNLOChannelIntegrand(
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
        const std::optional<MCatNLODelta>& delta = std::nullopt
    );
    /// Number of FKS configurations.
    std::size_t configuration_count() const { return _real_indices.size(); }
    /// Largest number of real flavors of a configuration.
    std::size_t real_flavor_count() const { return _real_flavor_count; }
    /// Number of flavors of the Born.
    std::size_t born_flavor_count() const { return _born_flavors.size(); }
    /// Number of Born orders.
    std::size_t born_order_count() const { return _born_orders; }
    /// Number of NLO orders.
    std::size_t nlo_order_count() const { return _nlo_orders; }
    /// Number of particles of the Born.
    std::size_t born_particle_count() const { return _born_particles; }
    /// The configuration of the n-body part.
    std::size_t nbody_configuration() const { return _nbody_configuration; }
    /// Whether the integrand is that of MC@NLO-Delta.
    bool delta() const { return _delta.has_value(); }
    /// The types of the weight lines of MadFKS of the output `lines`.
    static const std::vector<int>& line_types() {
        static const std::vector<int> types{1, 11, 12, 13, 4, 5, 6, 8, 9, 10};
        return types;
    }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    FKSKinematics _kinematics;
    FKSSplittingKernels _kernels;
    FKSSubtraction _subtraction;
    FKSSoftVirtual _soft_virtual;
    MCatNLOShowerScale _shower_scale;
    std::vector<MCatNLOShowerScale> _real_shower_scales;
    std::vector<me_int_t> _real_channels;
    MCatNLOHEventScale _h_event_scale;
    std::optional<MCatNLODelta> _delta;
    MCatNLOColorFlow _color_flow;
    MCatNLOSpinVector _spin_vector;
    MCatNLOBorn _mc_born;
    MCatNLOCounterterm _counterterm;
    MCatNLOSubtraction _split;
    NLOCuts _cuts;
    NLOScale _scale, _born_scale;
    RunningCoupling _running_coupling;
    NLOLuminosity _luminosity;
    // per real flavor r its group per configuration and one where the
    // configuration has it
    nested_vector2<me_int_t> _flavor_groups;
    nested_vector2<double> _flavor_present;
    std::vector<me_int_t> _born_flavors;
    nested_vector2<me_int_t> _real_born_flavors;
    MatrixElement _born;
    std::vector<MatrixElement> _reals;
    std::optional<MatrixElement> _loop;
    std::vector<me_int_t> _real_indices;
    std::vector<me_int_t> _spin_legs;
    std::vector<double> _has_spin_leg;
    ColorMatrix _color;
    std::size_t _channel, _nbody_configuration;
    double _g_ew, _alpha;
    std::vector<me_int_t> _born_power, _nlo_power;
    std::size_t _born_orders, _nlo_orders, _born_particles, _real_flavor_count;
    std::size_t _incoming;
};

/**
 * The MC@NLO integrand of a channel as a @ref ChannelEventGenerator runs it to
 * integrate (see @ref EventGenerator::integrate): @ref MCatNLOChannelIntegrand
 * at random numbers through an optional @ref VegasMapping or @ref Flow, with
 * the color flow of the Born and the hard shower scale drawn from two more
 * random numbers and the points with the virtual drawn per point from the
 * fraction and coefficients of the virtual trick that its @ref NLOIterationState
 * adapts.
 *
 * The weight that the adaptation and the error of the channel take is the sum
 * of the absolute values of the S and H events, as MINT integrates
 * fill_mint_function_NLOPS in MC@NLO runs of MadGraph7 (its ABS cross
 * section), the cross section is their sum (`signed_weight`), which
 * integrates to the fixed-order cross section.
 *
 * With events the integrand gives the event of each point instead, for
 * @ref EventGenerator::survey and @ref EventGenerator::generate: the event
 * picked among its S and H events with the probability of their absolute
 * values, as pick_unweight_contr of MadFKS, with the sum of the absolute
 * values as its weight and the sign of the picked one. Its weights average
 * to the cross section, their absolute values to the ABS cross section,
 * which the unweighting takes. The event has the fields that the event
 * generator writes: its momenta (an S event with a zero slot last), the
 * colors, flavor and subprocess as indices of an @ref LHECompleter whose
 * subprocess `subprocess_offset` holds the S events and `subprocess_offset +
 * 1 + c` the H events of configuration c (`color_index`, `flavor_index` and
 * `subprocess_index` as `event_color`, `event_flavor` and `event_type` of
 * @ref MCatNLOChannelIntegrand), and the shower scale for SCALUP, with
 * MC@NLO-Delta also the starting scales of the lines of its particles. The
 * virtual trick keeps the fraction and coefficients of the integration before.
 *
 * With @p madnis_training, the integrand gives the quantities of the
 * @ref MadnisLoss instead, without the virtual (the virtual trick then takes
 * @f$r_o@f$ times the Born at all points). The integrand of the training in
 * the latent space of the @ref Flow is the sum of the absolute values of the
 * S and H events, @f$f(x) = |S(x)| + |H(x)|@f$, the weight that VEGAS adapts
 * to and the unweighting takes. The random numbers of the color flow, the
 * hard shower scale and the event stay uniform, outside of the flow.
 *
 * `batch` is the leading batch dimension, `d` the number of random numbers of
 * @ref MCatNLOChannelIntegrand, `o` the number of NLO orders and `b` that of
 * the Born orders.
 *
 * **Arguments**
 * - `batch_size` – the number of points.
 *
 * **Returns** (without @p madnis_training)
 * - `weight` – `float`, shape `(batch,)` – the sum of the absolute values of
 *   the S and H events with the virtual trick, times the Jacobian of the
 *   adaptive mapping, as all weights here, with events times the sign of
 *   the event.
 * - `signed_weight` – `float`, shape `(batch,)` – without events: the sum of
 *   the events, the cross section.
 * - `virtual_residual` – `float`, shape `(batch,)` – without events: that of
 *   @ref MCatNLOChannelIntegrand.
 * - `virtual` – `float`, shape `(batch, o)`, `virtual_features` – `float`,
 *   shape `(batch, f)`, `born` – `float`, shape `(batch, b)` and `evaluated` –
 *   `float`, shape `(batch,)` – without events: those of
 *   @ref MCatNLOChannelIntegrand, for the virtual trick, the first three with
 *   the weight of the Born (see @ref weighted_virtual).
 * - `momenta` – `float`, shape `(batch, n + 1, 4)`, `x1`, `fact_scale1`,
 *   `x2`, `fact_scale2`, `ren_scale`, `alpha_qcd`, `shower_scale` – `float`,
 *   shape `(batch,)`, `color_index`, `helicity_index` (0), `diagram_index`
 *   (-1), `flavor_index`, `subprocess_index` – `int`, shape `(batch,)` –
 *   with events: the event.
 * - `dipole_scales` – `float`, shape `(batch, n + 1, 2)` – with events of
 *   MC@NLO-Delta: `event_lines` of @ref MCatNLOChannelIntegrand.
 * - `masses`, `mass_status` – with events and a mass shell: the masses and
 *   the status of @ref MCatNLOMassShell, whose momenta `momenta` then are.
 * - `random` – `float`, shape `(batch, d)` – the inputs of the adaptive
 *   mapping.
 * - `flow_random`, `scale_random`, `event_random`, `pick_random` – `float`,
 *   shape `(batch,)` – the random numbers of the color flow, the hard shower
 *   scale, the colors and partners of the H events and the pick of the
 *   event.
 *
 * **Returns** (with @p madnis_training)
 * - `full_weight` – `float`, shape `(batch,)` – the weight of the point,
 *   @f$f@f$ times the Jacobian of the flow.
 * - `weight` – `float`, shape `(batch,)` – @f$f(x)@f$.
 * - `latent` – `float`, shape `(batch, d)` – @f$x@f$, the random numbers of
 *   @ref MCatNLOChannelIntegrand.
 * - `adaptive_prob` – `float`, shape `(batch,)` – the density of the flow at
 *   the point.
 * - `random`, `flow_random`, `scale_random`, `event_random`, `pick_random` –
 *   as without @p madnis_training.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] S. Frixione, B. R. Webber, "Matching NLO QCD computations and parton
 *   shower simulations", https://arxiv.org/abs/hep-ph/0204244
 * - [3] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 */
class MCatNLOIntegrand : public FunctionGenerator, public GeneratorIntegrand {
public:
    /// The optional adaptive reparametrization of the random numbers.
    using AdaptiveMapping = std::variant<std::monostate, VegasMapping, Flow>;

    /**
     * @param integrand             The integrand of the channel.
     * @param adaptive_map          The adaptive mapping of its random numbers,
     *                              none for uniform ones.
     * @param prefix                Prefix of the globals of the virtual trick.
     * @param virtual_fraction      The fraction of the points with the virtual
     *                              in the first iteration.
     * @param min_virtual_fraction  The smallest fraction.
     * @param events                Whether the integrand gives events (see
     *                              the class) rather than the weights of an
     *                              integration.
     * @param subprocess_offset     The subprocess of the S events of the
     *                              events, the H events of configuration c
     *                              take the next ones.
     * @param madnis_training       Whether the integrand gives the quantities
     *                              of the @ref MadnisLoss.
     * @param mass_shell            With events, the events on the masses of
     *                              the shower (@ref MCatNLOMassShell).
     * @throws std::invalid_argument if the adaptive mapping has another
     *         dimension than the random numbers, the flow takes a condition,
     *         the fractions are not in (0, 1], the training has no flow or
     *         events, or the mass shell comes without events or does not fit
     *         the integrand.
     */
    MCatNLOIntegrand(
        const MCatNLOChannelIntegrand& integrand,
        const AdaptiveMapping& adaptive_map,
        const std::string& prefix,
        double virtual_fraction = 1.,
        double min_virtual_fraction = 0.005,
        bool events = false,
        std::size_t subprocess_offset = 0,
        bool madnis_training = false,
        const std::optional<MCatNLOMassShell>& mass_shell = std::nullopt
    );
    /// Define the globals of the virtual trick on @p context (the fraction of
    /// the first iteration and zero coefficients) and those of a VEGAS grid,
    /// uniform. With events, globals that exist keep their values, those of
    /// an integration before. The globals of a @ref Flow are left to it.
    void initialize_globals(ContextPtr context) const;
    /// The adaptive mapping.
    const AdaptiveMapping& adaptive_map() const { return _adaptive_map; }
    /// Number of random numbers of the channel integrand.
    std::size_t random_dim() const { return _random_dim; }
    /// Global of the fraction of the virtual.
    const std::string& fraction_name() const { return _fraction_name; }
    /// Global of the coefficients of the approximation of the virtual.
    const std::string& coefficients_name() const { return _coefficients_name; }
    /// Whether the integrand gives events.
    bool events() const { return _events; }

    std::size_t particle_count() const override { return _particle_count; }
    const NamedVector<Type>& event_types() const override { return return_types(); }
    Function channel_function() const override;
    Function common_function() const override;
    Function concat_function() const override;
    std::optional<std::string> vegas_grid_name() const override;
    std::size_t vegas_dimension() const override;
    std::size_t vegas_bin_count() const override;
    std::array<bool, 3> provided_indices() const override {
        return {false, false, false};
    }
    bool madnis_training() const override { return _madnis_training; }
    /// The integrand itself.
    const FunctionGenerator& function_generator() const override { return *this; }
    /// An @ref MCatNLOIntegrandProbability of the integrand.
    std::shared_ptr<FunctionGenerator> probability() const override;
    /// None, the integrand has no flavors to drop.
    const std::vector<std::size_t>& active_flavors() const override;
    /// None, the integrand has no channel weights.
    const std::vector<me_int_t>& channel_indices() const override;
    bool unweighted() const override { return _events; }
    /// None, the integrand has no histograms yet.
    std::optional<std::pair<std::shared_ptr<SharedFunction>, std::vector<Histogram>>>
    histograms() const override {
        return std::nullopt;
    }
    /// None, the integrand has no histograms yet.
    std::vector<std::string> histogram_inputs() const override { return {}; }
    std::shared_ptr<IterationState> iteration_state() const override;

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;
    NamedVector<Value>
    build_channel_part(FunctionBuilder& fb, const NamedVector<Value>& args) const;
    NamedVector<Value>
    build_common_part(FunctionBuilder& fb, const NamedVector<Value>& args) const;

    MCatNLOChannelIntegrand _integrand;
    AdaptiveMapping _adaptive_map;
    std::string _fraction_name, _coefficients_name;
    double _virtual_fraction, _min_virtual_fraction;
    bool _events;
    std::size_t _subprocess_offset;
    bool _madnis_training;
    std::optional<MCatNLOMassShell> _mass_shell;
    std::size_t _random_dim, _particle_count, _nlo_orders, _virtual_features;
    NamedVector<Type> _channel_types;

    friend class MCatNLOIntegrandPart;
    friend class MCatNLOIntegrandProbability;
};

/**
 * The density of the adaptive mapping of an @ref MCatNLOIntegrand at a point.
 *
 * `batch` is the leading batch dimension, `d` the number of random numbers of
 * @ref MCatNLOChannelIntegrand.
 *
 * **Arguments**
 * - `latent` – `float`, shape `(batch, d)` – the random numbers of
 *   @ref MCatNLOChannelIntegrand.
 *
 * **Returns**
 * - `prob` – `float`, shape `(batch,)` – the density of the adaptive mapping
 *   at `latent`, one without it.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 */
class MCatNLOIntegrandProbability : public FunctionGenerator {
public:
    /// @param integrand  The integrand to take the density of.
    MCatNLOIntegrandProbability(const MCatNLOIntegrand& integrand);

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    MCatNLOIntegrand::AdaptiveMapping _adaptive_map;
};

} // namespace madspace
