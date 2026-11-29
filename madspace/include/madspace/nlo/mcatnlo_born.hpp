#pragma once

#include <vector>

#include "madspace/nlo/fks_configuration.hpp"
#include "madspace/phasespace/base.hpp"

namespace madspace {

/**
 * The spin vector of the azimuthal part of the Born of the MC counterterms
 * of MC@NLO [3], as get_mbar of MadFKS [2] takes it with
 * mc_born_azimuth_phase. For a gluon or photon mother of i and j it is the
 * unit vector @f$v@f$ transverse to the mother in the Born partonic
 * center-of-mass frame whose phase @f$-e^{2 i (\psi + \phi)}@f$ (with
 * @f$\psi@f$ its azimuth in the helicity basis of the mother and @f$\phi@f$
 * the azimuth of the mother, zero along the beam, as xij_aor of the FKS map
 * is that of its @f$k_\perp@f$) is the spinor ratio
 *
 * @f[
 *   \frac{\langle i j \rangle}{[i j]}
 * @f]
 *
 * of @f$p_i@f$ and @f$p_j@f$ of the event (IXXXXX and OXXXXX of ALOHA, both
 * rotated about the y axis by @f$\pi@f$ for an incoming j on the right),
 * with the direction @f$\hat p_i@f$ for @f$\xi < 10^{-8}@f$ and the
 * @f$k_\perp@f$ of the collinear counter-event for @f$1 - y < 10^{-12}@f$.
 * With the spin-correlated Born @f$B(v)@f$ of @ref MatrixElement (the spin
 * tensor of the Born contracted with @f$v@f$) the azimuthal part of the Born
 * is then @f$B/2 - B(v)@f$ (@ref MCatNLOBorn). For a quark mother the vector
 * is zero.
 *
 * `batch` is the leading batch dimension and `n + 1` the number of particles
 * of the real process.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n + 1, 4)` – the real process of the
 *   configuration of the event, the incoming first, in the frame of the Born
 *   or boosted from it along the beam.
 * - `born_momenta` – `float`, shape `(batch, n, 4)` – the Born.
 * - `p_i_hat` – `float`, shape `(batch, 4)` – @f$p_i / \xi@f$ of the event.
 * - `xi`, `y` – `float`, shape `(batch,)` – the FKS variables of the event.
 * - `k_perp` – `float`, shape `(batch, 4)` – the transverse direction of
 *   the collinear counter-event (@ref FKSSplittingKernels).
 * - `fks_index` – `int`, shape `(batch,)` – the FKS configuration.
 *
 * **Returns**
 * - `spin_vector` – `float`, shape `(batch, 4)` – @f$v@f$ in the frame of
 *   the Born momenta, zero for a quark mother.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 * - [3] S. Frixione, B. R. Webber, "Matching NLO QCD computations and parton
 *   shower simulations", https://arxiv.org/abs/hep-ph/0204244
 */
class MCatNLOSpinVector : public FunctionGenerator {
public:
    /**
     * @param configurations  The FKS configurations of the Born, in the
     *                        order of `fks_index`.
     * @throws std::invalid_argument for invalid configurations or a decay.
     */
    MCatNLOSpinVector(const std::vector<FKSConfiguration>& configurations);

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::vector<me_int_t> _fks_i, _fks_j, _azimuthal;
};

/**
 * The Born of the MC counterterms of MC@NLO [3] per NLO order, born_weights
 * and born_spin_weights of get_mbar of MadFKS [2]: with the share @f$f@f$ of
 * the Born color flow of the event (@ref MCatNLOColorFlow), the
 * identical-particle ratio @f$r@f$ of the configuration
 * (FKSConfiguration::identical_particle_ratio) and the Born @f$B_b@f$ of the
 * order @f$b@f$ whose counterterm of the splitting type of the configuration
 * is the NLO order @f$o@f$,
 *
 * @f[
 *   B^\mathrm{MC}_o = f r B_b, \quad
 *   B^\mathrm{MC,azi}_o = f r \left(\frac{B_b}{2} - B_b(v)\right),
 * @f]
 *
 * with the spin-correlated Born @f$B_b(v)@f$ at the vector of @ref
 * MCatNLOSpinVector, zero for a quark mother and for the orders without a
 * Born. These are the inputs `born` and `born_spin` of @ref
 * MCatNLOCounterterm.
 *
 * `batch` is the leading batch dimension, `b` the number of Born orders and
 * `o` the number of NLO orders.
 *
 * **Arguments**
 * - `born` – `float`, shape `(batch, b)` – the Born.
 * - `spin_correlated` – `float`, shape `(batch, b)` – @f$B(v)@f$.
 * - `color_flow_factor` – `float`, shape `(batch,)` – @f$f@f$.
 * - `fks_index` – `int`, shape `(batch,)` – the FKS configuration.
 *
 * **Returns**
 * - `born` – `float`, shape `(batch, o)` – @f$B^\mathrm{MC}_o@f$.
 * - `born_spin` – `float`, shape `(batch, o)` –
 *   @f$B^\mathrm{MC,azi}_o@f$.
 *
 * **References**
 * - [1] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895
 * - [2] J. Alwall et al., "The automated computation of tree-level and
 *   next-to-leading order differential cross sections, and their matching
 *   to parton shower simulations", https://arxiv.org/abs/1405.0301
 * - [3] S. Frixione, B. R. Webber, "Matching NLO QCD computations and parton
 *   shower simulations", https://arxiv.org/abs/hep-ph/0204244
 */
class MCatNLOBorn : public FunctionGenerator {
public:
    /**
     * @param configurations  The FKS configurations of the Born, in the
     *                        order of `fks_index`.
     * @param orders          The coupling orders of the Born and the NLO.
     * @throws std::invalid_argument for invalid configurations or orders,
     *         or a configuration with an extra counterterm (MadFKS does not
     *         match those either).
     */
    MCatNLOBorn(
        const std::vector<FKSConfiguration>& configurations,
        const FKSCouplingOrders& orders
    );

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    nested_vector2<me_int_t> _born_index;
    std::vector<double> _factor;
    std::vector<me_int_t> _azimuthal;
};

} // namespace madspace
