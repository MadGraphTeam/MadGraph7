#pragma once

#include <vector>

#include "madspace/nlo/fks_configuration.hpp"
#include "madspace/phasespace/base.hpp"

namespace madspace {

/**
 * One FKS history of MC@NLO [3] split into its S and H parts, as
 * compute_native_NLOPS_weights of MadFKS [2] with compute_MC_subt_term and
 * compute_real_emission. It takes the real emission and the counterterms of
 * @ref FKSSubtraction (with `mcatnlo`, for the counterterms of the G
 * replacement) and the MC counterterms of @ref MCatNLOCounterterm, each
 * event in the configuration of its `fks_index`.
 *
 * With the shower scale @f$q@f$ of the event the no-emission probability is
 * that of bogus_probne_fun of MadFKS, without the Sudakov of MC@NLO-Delta,
 *
 * @f[
 *   P = 1 - F\left(\frac{10 - q}{9.5}\right), \quad
 *   F(x) = \frac{x^4}{x^4 + (1 - x)^4}
 * @f]
 *
 * for @f$x@f$ in @f$[0, 1]@f$ (@f$q@f$ in GeV), zero below 0.5 GeV and one
 * above 10 GeV. With `delta` it is the probability of MC@NLO-Delta of
 * @ref MCatNLODelta, an argument. With the G functions @f$G_s@f$ and @f$G_c@f$ of the
 * soft and collinear parts let @f$r_s = (1 - G_s) P@f$ and @f$r_c = (1 - G_c) r_s@f$.
 * With the real @f$R@f$, the FKS counterterms @f$C_s, C_c, C_{sc}@f$ and the
 * counterterms of the G replacement @f$C^\mathrm{MC}@f$ of
 * @ref FKSSubtraction, the H event takes
 *
 * @f[
 *   P R, \quad -\sum_k M_k, \quad -r_s C^\mathrm{MC}_s, \quad
 *   -r_c C^\mathrm{MC}_c, \quad r_c C^\mathrm{MC}_{sc}
 * @f]
 *
 * (the weights of the types 1, 13, 8, 9, 10 of MadFKS), the S event
 *
 * @f[
 *   (1 - P) R, \quad \sum_k M_k, \quad C_s + r_s C^\mathrm{MC}_s, \quad
 *   C_c + r_c C^\mathrm{MC}_c, \quad C_{sc} - r_c C^\mathrm{MC}_{sc}
 * @f]
 *
 * (types 11, 12, 4, 5, 6). The MC counterterm of a connection @f$k@f$ of the
 * shower is
 *
 * @f[
 *   M_k = \sigma H P \ell_k \, \mathrm{MC}_k,
 * @f]
 *
 * with the symmetry factor @f$\sigma@f$ of the configuration, the
 * counterterm @f$\mathrm{MC}_k@f$ of @ref MCatNLOCounterterm, the H function
 * @f$H = h(E_i / (E_i + E_j))@f$ of fks_Hij for a gluon i off an outgoing
 * gluon j (the h_damp of @ref FKSSectorFunction, energies in the partonic
 * center-of-mass frame of the event) and one otherwise, and the luminosity
 * factor of get_mc_lum: for an incoming j the luminosity is at
 * @f$x_j / z_k@f$ of the Born with @f$\ell_k = (1 - \xi) / z_k@f$, zero
 * where @f$x_j / z_k > 1@f$, for an outgoing j at the Born with
 * @f$\ell_k = 1@f$. The sum of the S and H events is the FKS subtraction of
 * fixed order. The cuts, the luminosities and the scales of each
 * contribution belong to the integrand.
 *
 * `batch` is the leading batch dimension, `n` the number of particles of
 * the real process and `o` the number of NLO orders.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n, 4)` – the real emission, the
 *   incoming first, in any frame.
 * - `weight` – `float`, shape `(batch,)` – the weight of the event, zero
 *   where it is not generated.
 * - `xi` – `float`, shape `(batch,)` – @f$\xi@f$ of the event.
 * - `born_x1`, `born_x2` – `float`, shape `(batch,)` – the momentum
 *   fractions of the Born.
 * - `real`, `soft`, `collinear`, `soft_collinear` – `float`, shape
 *   `(batch, o)` – @f$R@f$ and @f$C@f$ of @ref FKSSubtraction.
 * - `soft_mc`, `collinear_mc`, `soft_collinear_mc` – `float`, shape
 *   `(batch, o)` – @f$C^\mathrm{MC}@f$ of @ref FKSSubtraction.
 * - `mc_counterterm` – `float`, shape `(batch, 2, o)` –
 *   @f$\mathrm{MC}_k@f$ of @ref MCatNLOCounterterm.
 * - `z` – `float`, shape `(batch, 2)` – @f$z_k@f$, zero for a connection
 *   that is not there.
 * - `g_factors` – `float`, shape `(batch, 3)` – @f$G_s@f$, @f$G_c@f$ and the
 *   azimuthal one.
 * - `q_mc` – `float`, shape `(batch,)` – @f$q@f$.
 * - `probne` – `float`, shape `(batch,)` – @f$P@f$ of MC@NLO-Delta, with
 *   `delta` only.
 * - `fks_index` – `int`, shape `(batch,)` – the FKS configuration.
 *
 * **Returns**
 * - `probne` – `float`, shape `(batch,)` – @f$P@f$.
 * - `real_h`, `real_s` – `float`, shape `(batch, o)` – the real of the H and
 *   S events, per unit `weight` of the event.
 * - `soft_h`, `soft_s`, `collinear_h`, `collinear_s`, `soft_collinear_h`,
 *   `soft_collinear_s` – `float`, shape `(batch, o)` – the counterterms of
 *   the H and S events, per unit `det` of their counter-events.
 * - `mc_counterterm` – `float`, shape `(batch, 2, o)` – @f$M_k@f$ of the S
 *   event, minus that of the H event, per unit `weight` of the event.
 * - `mc_x1`, `mc_x2` – `float`, shape `(batch, 2)` – the momentum fractions
 *   of the luminosity of each @f$M_k@f$.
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
class MCatNLOSubtraction : public FunctionGenerator {
public:
    /**
     * @param configurations  The FKS configurations of the Born, in the
     *                        order of `fks_index`.
     * @param orders          The coupling orders of the Born and the NLO.
     * @param h_damp_one      h_damp is 1 below it and 0 above 1 minus it
     *                        (one_h_damp).
     * @param h_damp_power    Power of h_damp (a_h_damp).
     * @param delta           Whether @f$P@f$ is that of MC@NLO-Delta, an
     *                        argument.
     * @throws std::invalid_argument for invalid configurations or orders,
     *         QED splittings or a decay.
     */
    MCatNLOSubtraction(
        const std::vector<FKSConfiguration>& configurations,
        const FKSCouplingOrders& orders,
        double h_damp_one = 0.01,
        double h_damp_power = 1.,
        bool delta = false
    );

    /// Whether @f$P@f$ is that of MC@NLO-Delta, an argument.
    bool delta() const { return _delta; }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::vector<me_int_t> _fks_i, _fks_j, _h_function, _beam;
    std::vector<double> _symmetry, _options;
    bool _delta;
};

} // namespace madspace
