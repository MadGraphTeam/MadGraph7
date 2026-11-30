#pragma once

#include <array>
#include <optional>

#include "madspace/driver/context.hpp"
#include "madspace/nlo/fks_configuration.hpp"
#include "madspace/phasespace/base.hpp"
#include "madspace/phasespace/pdf.hpp"

namespace madspace {

/**
 * The Sudakov form factors of MC@NLO-Delta [2] that pysudakov of MadFKS [3]
 * interpolates (vendor/SudGen/sudakov.f, tables of the shower of PYTHIA8):
 * per Sudakov type (1 for an initial-state emitter, 2 for a final-state one
 * with a final-state partner, 3, 4 for a final-state one with an
 * initial-state partner) and flavor of the emitter (d, u, s, c, b, t, g) the
 * values at the knots of the scale and of the dipole mass.
 *
 * The values of a type and flavor follow each other mass knot by mass knot,
 * each with the values at all scale knots, the types and flavors in this
 * order. @ref MCatNLODelta takes the tables as globals of the context.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] R. Frederix, S. Frixione, S. Prestel, P. Torrielli, "On the
 *   reduction of negative weights in MC@NLO-type matching procedures",
 *   https://arxiv.org/abs/2002.12716
 * - [3] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 */
struct MCatNLOSudakov {
    /// The scale knots, in GeV, increasing.
    std::vector<double> scales;
    /// The dipole mass knots, in GeV, increasing.
    std::vector<double> masses;
    /// The values per type, flavor, mass knot and scale knot.
    std::vector<double> values;

    /**
     * @param scales  The scale knots.
     * @param masses  The dipole mass knots.
     * @param values  The tables, 4 types times 7 flavors times the knots of
     *                both.
     * @throws std::invalid_argument for fewer than two knots of either or
     *         tables of another size.
     */
    MCatNLOSudakov(
        const std::vector<double>& scales,
        const std::vector<double>& masses,
        const std::vector<double>& values
    );
    /// Upload the tables to @p context as globals under @p prefix.
    void initialize_globals(ContextPtr context, const std::string& prefix = "") const;
};

/**
 * The no-emission probability of MC@NLO-Delta [2] at the event of an FKS
 * configuration and the starting scales of the shower of its S and H events,
 * as compute_delta of MadFKS [3] (montecarlocounter.f with
 * mcatnlo_delta_scales.f90) for PYTHIA8.
 *
 * At the real emission of the event, with i emitted, each dipole of a Born
 * leg with its partner in the color flow of the point (joining color to
 * anticolor on the same side of the collision and the same slots across it)
 * gets the evolution pT of PYTHIA8 of the emission as its stopping scale
 * (History::pTLund, the radiator the real leg of the Born leg, the recoiler
 * the partner or for an initial-state radiator the other beam), and the mass
 * of the dipole with i. Without a pT, or above the starting scale of the S
 * event (pythia8_starting_scales: the hard scale of the S event, at most the
 * pT bound of a final-state dipole), the dipole is in a dead zone. The other
 * dipoles of the flow are its connections, at most two per leg, both lines
 * of a gluon to one partner for a flow that is special for the mother.
 * Their starting scales are kept between 1.01 and 7000 GeV and their
 * stopping scales below 7000 GeV.
 *
 * Per leg with connections @f$k@f$ the probability is
 *
 * @f[
 *   P_a = \sum_k g_k F_k \prod_l \Delta_l(t_k, Q_l), \quad
 *   \Delta_l(t, Q) = \frac{S_l(t)}{S_l(Q_l)},
 * @f]
 *
 * bounded to @f$[0, 1]@f$ (eqs. 3.31 and 3.34 of [2]), with the Sudakov form
 * factor @f$S_l@f$ of @ref MCatNLOSudakov of the flavor of the first Born
 * flavor of the leg, the type of the connection and its dipole mass (zero
 * below 0.5 GeV, faded to zero from 1.01 GeV), @f$\Delta = 1@f$ where the
 * stopping scale @f$t_k@f$ is not below the starting scale @f$Q_l@f$, the
 * ratio @f$F_k@f$ of the sums of the PDFs over the Born flavors of an
 * incoming leg at the momentum fraction of the Born at @f$t_k@f$ and at
 * @f$Q_k@f$ (one for an outgoing leg), and the weights
 * @f$g_k = -2 \log \Delta_k(t_k, Q_k)@f$ of two connections normalized to
 * one (equal where both vanish). The probability is the product over the
 * legs.
 *
 * The starting scale of the shower of each color line of each particle of
 * the H event (get_Hevent_starting_scales in its MC picture) is, for i and
 * j, the smallest stopping scale of the live dipoles of the mother (pT of
 * the partons without one), and for the others the stopping scale of their
 * Born dipole (pT of the partons in a dead zone), the lines of an incoming
 * parton to the final state starting at the scale of its line to the other
 * beam. pT of the partons is the smallest scale of the kT clustering of the
 * final-state partons of the jets (maxjetflavor). Where the MC term of the
 * event is not computed the lines start at the scales of
 * compute_shower_scale_n1body. The lines of the S event start at the
 * starting scales of the S event. A line is that of the color (0) or the
 * anticolor (1) of a particle, with the scale of its dipole with the
 * particle that shares the line.
 *
 * `batch` is the leading batch dimension, `n` the number of particles of
 * the Born.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n + 1, 4)` – the real process of
 *   the configuration of the event.
 * - `born_momenta` – `float`, shape `(batch, n, 4)` – the Born.
 * - `born_x1`, `born_x2` – `float`, shape `(batch,)` – the momentum
 *   fractions of the Born.
 * - `fks_index` – `int`, shape `(batch,)` – the FKS configuration.
 * - `color_flow` – `int`, shape `(batch,)` – the Born color flow of the
 *   point.
 * - `side` – `int`, shape `(batch,)` – the side of the colors of the H
 *   event (@ref MCatNLOHEventScale).
 * - `gate` – `float`, shape `(batch,)` – nonzero where the MC term of the
 *   event is computed.
 * - `has_event` – `float`, shape `(batch,)` – nonzero where the event
 *   exists.
 * - `scale_hard` – `float`, shape `(batch,)` – the hard scale of the S
 *   event (@ref MCatNLOShowerScale).
 * - `reference_scale` – `float`, shape `(batch,)` – the reference scale of
 *   the real process.
 *
 * **Returns**
 * - `probne` – `float`, shape `(batch,)` – the probability, one without
 *   connections.
 * - `h_lines` – `float`, shape `(batch, n + 1, 2)` – the starting scales of
 *   the lines of the H event, zero for none.
 * - `s_lines` – `float`, shape `(batch, n, 2)` – the starting scales of the
 *   lines of the S event, zero for none.
 * - `status` – `int`, shape `(batch,)` – 0, or where MadFKS stops 1 (bad
 *   input), 2 (no evolution pT), 3 (too many connections) or 4 (a line of
 *   the H event without a Born dipole).
 *
 * **Conditions**
 * - Two incoming particles, QCD splittings with i after j, beams with
 *   densities or uncolored incoming particles.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] R. Frederix, S. Frixione, S. Prestel, P. Torrielli, "On the
 *   reduction of negative weights in MC@NLO-type matching procedures",
 *   https://arxiv.org/abs/2002.12716
 * - [3] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 */
class MCatNLODelta : public FunctionGenerator {
public:
    /**
     * @param configurations       The FKS configurations.
     * @param event_colors         Per configuration, Born flow and side the
     *                             color and anticolor of each leg of the real
     *                             process, as for @ref MCatNLOHEventScale.
     * @param born_color_flows     Per Born flow the [color, anticolor] of each
     *                             Born leg (ICOLUP).
     * @param born_masses          The masses of the Born legs.
     * @param born_pdgs            The PDG codes of the first Born flavor.
     * @param beam_flavors         For each incoming leg the PDG codes of the
     *                             partons of all Born flavors, whose PDFs the
     *                             ratios sum.
     * @param sudakov              The Sudakov tables.
     * @param pdf_grid             The densities of the beams, none for beams
     *                             without.
     * @param pdf_grid2            The densities of the second beam where they
     *                             differ.
     * @param densities            Which beams take densities from the grids.
     * @param charm_mass           The mass of the charm quark of the model.
     * @param bottom_mass          The mass of the bottom quark of the model.
     * @param max_jet_flavor       The largest flavor of the jets.
     * @param shower_scale_factor  The shower_scale_factor of the run.
     * @param collider_energy      The sum of the beam energies.
     * @param pdf_prefix           Prefix of the global names of @p pdf_grid.
     * @param pdf2_prefix          Prefix of the global names of @p pdf_grid2.
     * @param sudakov_prefix       Prefix of the global names of the tables.
     * @throws std::invalid_argument for a decay, i not after j, a colored
     *         incoming leg of a beam without densities, or tables of other
     *         sizes.
     */
    MCatNLODelta(
        const std::vector<FKSConfiguration>& configurations,
        const nested_vector4<int>& event_colors,
        const nested_vector3<int>& born_color_flows,
        const std::vector<double>& born_masses,
        const std::vector<int>& born_pdgs,
        const nested_vector2<int>& beam_flavors,
        const MCatNLOSudakov& sudakov,
        const std::optional<PdfGrid>& pdf_grid,
        const std::optional<PdfGrid>& pdf_grid2 = std::nullopt,
        const std::array<bool, 2>& densities = {true, true},
        double charm_mass = 0.,
        double bottom_mass = 0.,
        int max_jet_flavor = 4,
        double shower_scale_factor = 1.,
        double collider_energy = 13000.,
        const std::string& pdf_prefix = "",
        const std::string& pdf2_prefix = "beam2",
        const std::string& sudakov_prefix = ""
    );

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::vector<me_int_t> _fks_i, _fks_j, _born_pdgs;
    nested_vector2<me_int_t> _real_pdgs, _special;
    nested_vector3<me_int_t> _event_colors, _born_colors;
    std::vector<double> _born_masses, _options;
    std::array<std::optional<PartonDensity>, 2> _pdfs;
    std::array<double, 2> _q_min, _q_max;
    std::size_t _scale_count, _mass_count;
    std::string _sudakov_prefix;
};

} // namespace madspace
