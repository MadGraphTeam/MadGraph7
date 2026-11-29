#pragma once

#include <unordered_map>
#include <vector>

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
 * found, where MadFKS stops.
 *
 * `batch` is the leading batch dimension and `n` the number of particles of
 * the Born.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n, 4)` – the Born, the incoming
 *   first, in any frame boosted along the beams. The clustering takes them
 *   in their partonic center-of-mass frame, as MadFKS does (the sign of
 *   @f$p_z@f$ of a pair with a beam enters its scale).
 * - `channel` – `int`, shape `(batch,)` – the Born configuration of the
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
     * @param pdgs                 The PDG codes of the Born, the two incoming
     *                             first.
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
     * @throws std::invalid_argument for a decay, more than 12 particles,
     *         inconsistent forests or a particle without color.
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
        double bw_cutoff = 15.
    );

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    nested_vector2<me_int_t> _list, _qcd_mask, _has;
    nested_vector3<me_int_t> _pdg, _color, _forest;
    nested_vector3<double> _mass, _props;
    std::vector<me_int_t> _type, _ext_pdg, _ext_color, _ext_type;
    std::vector<double> _ext_mass, _options;
};

} // namespace madspace
