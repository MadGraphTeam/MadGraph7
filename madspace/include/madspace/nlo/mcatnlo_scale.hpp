#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "madspace/nlo/fks_configuration.hpp"
#include "madspace/phasespace/base.hpp"

namespace madspace {

/**
 * The shower scales of the S events of MC@NLO [3] with PYTHIA8 and HERWIG7,
 * as compute_shower_scale_nbody of MadFKS [2] gives them. The reference
 * scale @f$\mu_\mathrm{ref}@f$ is the smallest scale of the clustering of
 * cluster_and_reweight in cluster.f with for_mcatnlo_scale, which the FxFx
 * merging of MadFKS also takes [4]. The Born momenta are clustered pair by
 * pair along the branchings of the Born configurations of the process (its
 * diagrams with their s- and t-channels, born_conf.inc of MadFKS) at the
 * smallest scale of each step, a measure of @f$k_\mathrm{T}@f$ type for
 * massless pairs, the transverse mass for a clustering with a beam, the
 * invariant mass for a resonance of the channel within `bw_cutoff` widths
 * of its mass shell (IsBreitWigner). The QCD vertices of the history that
 * start from an IR-sensitive branching then give the scales of
 * cluster_and_reweight, and the reference scale is the smallest of these
 * and of the scale of the hard process. With the shower scale factor
 * @f$f@f$ and the collider energy @f$E@f$ the ends of the damping are
 *
 * @f[
 *   s_\mathrm{min} = \max\left(\min(0.1 f \mu_\mathrm{ref}, s), 3\right),
 *   \quad
 *   s_\mathrm{max} = \max(s, s_\mathrm{min} + 3),
 *   \quad
 *   s = \min\left(\max(f \mu_\mathrm{ref}, 0.1 f \mu_\mathrm{ref} + 3),
 *   E\right)
 * @f]
 *
 * (get_scaleminmax and the cut scaleMCcut = 3 GeV), the inputs `scale_min`
 * and `scale_max` of @ref MCatNLOCounterterm, and the hard shower scale of
 * the S event is drawn between them with the inverse damping,
 *
 * @f[
 *   s_\mathrm{hard} = s_\mathrm{min}
 *   + \frac{\sqrt{r}}{\sqrt{r} + \sqrt{1 - r}} (s_\mathrm{max} - s_\mathrm{min}).
 * @f]
 *
 * Where several configurations remain after the clustering and the channel
 * is not among them, the first is taken, where MadFKS cycles through them
 * with a counter. The reference scale is zero where no clustering is
 * found, where MadFKS stops. Built on the real process of an FKS
 * configuration with its configurations, its reference scale is that of
 * the H events (get_global_ref_scale at the n+1-body kinematics, with the
 * real configuration of the Born channel, real_from_born_conf), which
 * MadFKS clusters in the frame of the Born (`partonic_frame` false).
 *
 * `batch` is the leading batch dimension and `n` the number of particles of
 * the process.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n, 4)` – the momenta of the
 *   process, the incoming first. With `partonic_frame` the clustering takes
 *   them in their partonic center-of-mass frame from any frame boosted
 *   along the beams, as MadFKS clusters the Born (the sign of @f$p_z@f$ of
 *   a pair with a beam enters its scale), otherwise as they are.
 * - `channel` – `int`, shape `(batch,)` – the configuration of the
 *   integration channel of the event.
 * - `random` – `float`, shape `(batch,)` – @f$r@f$ in @f$[0, 1]@f$.
 *
 * **Returns**
 * - `reference_scale` – `float`, shape `(batch,)` – @f$\mu_\mathrm{ref}@f$.
 * - `scale_min`, `scale_max` – `float`, shape `(batch,)` – the ends of the
 *   damping.
 * - `scale_hard` – `float`, shape `(batch,)` – @f$s_\mathrm{hard}@f$.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 * - [3] S. Frixione, B. R. Webber, "Matching NLO QCD computations and parton
 *   shower simulations", https://arxiv.org/abs/hep-ph/0204244
 * - [4] R. Frederix, S. Frixione, "Merging meets matching in MC@NLO",
 *   https://arxiv.org/abs/1209.6215
 */
class MCatNLOShowerScale : public FunctionGenerator {
public:
    /**
     * @param pdgs                 The PDG codes of the process (the Born, or
     *                             the real process of the H events), the two
     *                             incoming first.
     * @param forests              Per Born configuration (in the order of
     *                             `channel`) and propagator (from -1) its
     *                             two daughters (a particle from 1 or a
     *                             propagator from -1), the PDG code of an
     *                             s-channel and that of a t-channel
     *                             (iforest, sprop and tprid of MadFKS), the
     *                             t-channels from the first beam, the
     *                             branching with the second beam left out.
     * @param propagators          Per configuration and propagator its mass
     *                             and width.
     * @param masses               The masses by the absolute PDG code, the
     *                             absent ones massless.
     * @param colors               The colors (1, 3 or 8) by the absolute PDG
     *                             code, for every particle of the Born and
     *                             the propagators.
     * @param lepton_collider      Whether neither beam has a parton density
     *                             (lpp of 0 for both).
     * @param collider_energy      The sum of the beam energies.
     * @param shower_scale_factor  @f$f@f$.
     * @param max_jet_flavor       maxjetflavor of the run.
     * @param bw_cutoff            bwcutoff of the run.
     * @param partonic_frame       Whether the clustering takes the momenta
     *                             in their partonic center-of-mass frame, as
     *                             MadFKS clusters the Born, or as they are,
     *                             as it clusters the real process of the H
     *                             events in the frame of the Born.
     * @throws std::invalid_argument for a decay, more than 12 particles or
     *         15872 configurations, inconsistent forests or a particle without
     *         color.
     */
    MCatNLOShowerScale(
        const std::vector<int>& pdgs,
        const nested_vector3<int>& forests,
        const nested_vector3<double>& propagators,
        const std::unordered_map<int, double>& masses,
        const std::unordered_map<int, int>& colors,
        bool lepton_collider,
        double collider_energy,
        double shower_scale_factor = 1.,
        int max_jet_flavor = 4,
        double bw_cutoff = 15.,
        bool partonic_frame = true
    );
    /// The number of configurations.
    std::size_t channel_count() const { return _list.size(); }
    /// The number of particles.
    std::size_t particle_count() const { return _ext_pdg.size(); }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    nested_vector2<me_int_t> _list, _qcd_mask, _sets;
    nested_vector3<me_int_t> _pdg, _color, _forest;
    nested_vector3<double> _mass, _props;
    std::vector<me_int_t> _type, _ext_pdg, _ext_color, _ext_type;
    std::vector<double> _ext_mass, _options;
};

/**
 * The shower scale of the H event of an FKS configuration in MC@NLO [3] with
 * PYTHIA8 and HERWIG7, as sigintF of MadFKS [2] sets it for its event file
 * (emsca_H without MC@NLO-Delta). With the colors of the H event the scale
 * of the pair of i and j of the configuration is that of
 * compute_shower_scale_n1body: from the reference scale
 * @f$\mu_\mathrm{ref}@f$ of the real process (@ref MCatNLOShowerScale on
 * its configurations) and the dipole scale
 *
 * @f[
 *   \mu_{ab} = \min\left(\sqrt{\max(0, (p_a + p_b)^2)}, \mu_\mathrm{ref}\right),
 * @f]
 *
 * @f$\mu = \mu_{ij}@f$ where i and j share a color line, otherwise the
 * smallest @f$\mu_{ai}@f$ of the color partners a of i and @f$\mu_{bj}@f$
 * of those of j that are no partners of i. With the shower scale factor
 * @f$f@f$ and the collider energy @f$E@f$ it is
 *
 * @f[
 *   s_{ij} = \max\left(\min\left(\max(f \mu, 0.1 f \mu + 3), E\right), 3\right),
 * @f]
 *
 * the upper end of the damping of get_scaleminmax and at least
 * scaleMCcut = 3 GeV. Where the Born of the point gives S events (`born_gate`),
 * the scale of the H event is the larger of @f$s_{ij}@f$ and the starting
 * scale of the shower of the S event for the dipole of the mother of i and
 * j (the Born leg of j) with its color partner in the Born flow of the
 * point: pythia8_starting_scales or herwig7_starting_scales of the hard
 * scale of the S event and the Born momenta, the hard scale for an
 * initial-state mother with PYTHIA8, its smaller pT bound otherwise. The
 * partner of a gluon mother, which has two, is drawn as determine_partner
 * does. Where the Born gives no S event, the scale is @f$s_{ij}@f$.
 *
 * The random number @f$r@f$ gives the side of the new color line of
 * g > g g (side 1 for @f$r \ge 1/2@f$, as fill_icolor_H takes its random
 * number) and the partner (the first for @f$2r - \mathrm{side} < 1/2@f$),
 * MadFKS draws both per configuration. The colors of the H events per
 * configuration, flow and side are those of mcatnlo_event_colors of
 * madspace.nlo.mcatnlo (fill_icolor_H).
 *
 * `batch` is the leading batch dimension, `n` the number of particles of
 * the Born.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n + 1, 4)` – the real process of
 *   the configuration of the event.
 * - `born_momenta` – `float`, shape `(batch, n, 4)` – the Born.
 * - `fks_index` – `int`, shape `(batch,)` – the FKS configuration.
 * - `color_flow` – `int`, shape `(batch,)` – the Born color flow of the
 *   point.
 * - `born_gate` – `float`, shape `(batch,)` – nonzero where the Born of
 *   the point gives S events.
 * - `scale_hard` – `float`, shape `(batch,)` – the hard scale of the S
 *   event (@ref MCatNLOShowerScale).
 * - `reference_scale` – `float`, shape `(batch,)` – @f$\mu_\mathrm{ref}@f$
 *   of the real process.
 * - `random` – `float`, shape `(batch,)` – @f$r@f$ in @f$[0, 1)@f$.
 *
 * **Returns**
 * - `scale` – `float`, shape `(batch,)` – the shower scale of the H event.
 * - `side` – `int`, shape `(batch,)` – the side of the new color line.
 * - `partner` – `int`, shape `(batch,)` – the color partner of the mother
 *   (a Born leg from 0), -1 where none enters.
 *
 * **Conditions**
 * - Two incoming particles, QCD splittings with i after j.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 * - [3] S. Frixione, B. R. Webber, "Matching NLO QCD computations and parton
 *   shower simulations", https://arxiv.org/abs/hep-ph/0204244
 * - [4] S. Gieseke, P. Stephens, B. Webber, "New formalism for QCD parton
 *   showers", https://arxiv.org/abs/hep-ph/0310083
 */
class MCatNLOHEventScale : public FunctionGenerator {
public:
    /**
     * @param configurations       The FKS configurations.
     * @param event_colors         Per configuration, Born flow and side the
     *                             color and anticolor of each leg of the real
     *                             process, [color, anticolor, color, ...].
     * @param born_color_flows     Per Born flow the [color, anticolor] of each
     *                             Born leg (ICOLUP).
     * @param born_masses          The masses of the Born legs.
     * @param shower               "PYTHIA8" or "HERWIG7".
     * @param shower_scale_factor  @f$f@f$.
     * @param collider_energy      @f$E@f$, the sum of the beam energies.
     * @throws std::invalid_argument for another shower, a decay, i not after
     *         j, or tables of other sizes.
     */
    MCatNLOHEventScale(
        const std::vector<FKSConfiguration>& configurations,
        const nested_vector4<int>& event_colors,
        const nested_vector3<int>& born_color_flows,
        const std::vector<double>& born_masses,
        const std::string& shower,
        double shower_scale_factor,
        double collider_energy
    );
    /// The number of FKS configurations.
    std::size_t configuration_count() const { return _fks_i.size(); }
    /// Per configuration the masses of its real process.
    const nested_vector2<double>& real_masses() const { return _real_masses; }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::vector<me_int_t> _fks_i, _fks_j;
    nested_vector3<me_int_t> _event_colors, _born_colors;
    nested_vector2<double> _real_masses;
    std::vector<double> _born_masses, _options;
};

} // namespace madspace
