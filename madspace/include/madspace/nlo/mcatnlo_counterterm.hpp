#pragma once

#include <string>
#include <vector>

#include "madspace/nlo/fks_configuration.hpp"
#include "madspace/phasespace/base.hpp"
#include "madspace/util.hpp"

namespace madspace {

/**
 * The MC counterterms of MC@NLO [3] for one FKS history (the FKS
 * configuration of the event), as compute_MCsubtraction_kl of MadFKS [2]
 * computes them for the S and H events (compute_MC_subt_term), for QCD
 * splittings and the showers PYTHIA8 and HERWIG7. The mother of i and j in the
 * Born is connected to its color partners in the Born color flow of the event
 * (find_color_connectors): the Born legs that share a color line with it, a
 * single partner twice for a gluon mother connected to it by both lines. For
 * each connection the shower variables @f$z@f$, @f$\xi_\mathrm{sh}@f$ and the
 * Jacobian @f$J = |\partial(z, \xi_\mathrm{sh}) / \partial(x, y)|@f$ of the
 * shower in terms of the FKS variables @f$x = 1 - \xi@f$ and @f$y@f$, the
 * relative transverse momentum @f$q_\mathrm{MC}@f$ of the splitting and the
 * dead zone of the shower (get_dead_zone, with the support of the global
 * recoil of PYTHIA8) give the kernel @f$K@f$ and its azimuthal part
 * @f$K_\mathrm{azi}@f$ of compute_splitting_kernels, the collinear limit
 * analytic for @f$1 - y < 10^{-6}@f$ and zero in the soft limit @f$\xi <
 * 10^{-6}@f$, where the G functions take over. The counterterm of a
 * connection is
 *
 * @f[
 *   M_o = \frac{(G_\mathrm{soft} K B_o + G_\mathrm{soft} G_\mathrm{azi}
 *     K_\mathrm{azi} B^\mathrm{azi}_o) D}{\xi^2 (1 - y)},
 * @f]
 *
 * zero for all connections if none is inside the shower phase space, with
 * the Born @f$B_o@f$ and its azimuthal part @f$B^\mathrm{azi}_o@f$ per NLO
 * order @f$o@f$ (born_weights and born_spin_weights of get_mbar, the share of
 * the color flow and the identical-particle ratio included), the G functions
 * of compute_gfun at @f$x@f$ and @f$y@f$ and the damping of the shower scale
 *
 * @f[
 *   D = 1 - F\left(\frac{q_\mathrm{MC} - s_\mathrm{min}}{s_\mathrm{max} -
 *     s_\mathrm{min}}\right), \quad F(x) = \frac{x^2}{x^2 + (1 - x)^2}
 * @f]
 *
 * between 0 and 1. The returned @f$G_\mathrm{soft}@f$ is that of the G
 * replacement, @f$1 - (1 - G_\mathrm{soft}) D@f$. The counterterms are without
 * the coupling of the splitting (@f$g_s^2@f$), as the Born of a matrix element
 * at @f$\alpha_s = 1 / (4 \pi)@f$. HERWIG7 with a massive outgoing emitter is
 * not supported, as MadFKS stops there for quarks and leptons (the massive
 * kernel AP_reduced_massive is not provided), and neither are the
 * resonance-local recoil and the QED splittings.
 *
 * `batch` is the leading batch dimension, `n + 1` the number of particles of
 * the real process and `o` the number of NLO orders.
 *
 * **Arguments**
 * - `momenta` – `float`, shape `(batch, n + 1, 4)` – the real process of the
 *   configuration of the event, the incoming first, in any frame.
 * - `born_momenta` – `float`, shape `(batch, n, 4)` – the Born.
 * - `xi`, `y` – `float`, shape `(batch,)` – the FKS variables of the event.
 * - `fks_index` – `int`, shape `(batch,)` – the FKS configuration.
 * - `color_flow` – `int`, shape `(batch,)` – the Born color flow of the event
 *   (that of @ref MCatNLOColorFlow).
 * - `born`, `born_spin` – `float`, shape `(batch, o)` – @f$B_o@f$ and
 *   @f$B^\mathrm{azi}_o@f$.
 * - `scale_min`, `scale_max` – `float`, shape `(batch,)` –
 *   @f$s_\mathrm{min}@f$ and @f$s_\mathrm{max}@f$.
 *
 * **Returns**
 * - `mc_counterterm` – `float`, shape `(batch, 2, o)` – @f$M_o@f$ of each
 *   connection, zero for a missing second one.
 * - `z` – `float`, shape `(batch, 2)` – @f$z@f$ of each connection, as
 *   get_mc_lum takes it, zero without it.
 * - `partners` – `int`, shape `(batch, 2)` – the Born leg of each color
 *   partner, from 0, -1 for none.
 * - `in_zone` – `float`, shape `(batch, 2)` – one where the connection is
 *   inside the shower phase space, zero in its dead zone.
 * - `damping` – `float`, shape `(batch, 2)` – @f$D@f$ of each connection.
 * - `kernels` – `float`, shape `(batch, 2, 2)` – @f$G_\mathrm{soft} K@f$
 *   and @f$G_\mathrm{soft} G_\mathrm{azi} K_\mathrm{azi}@f$ of each
 *   connection, zero in its dead zone.
 * - `shower_variables` – `float`, shape `(batch, 2)` –
 *   @f$\xi_\mathrm{sh}@f$ and @f$J@f$, -1 and 0 outside of the shower phase
 *   space.
 * - `g_factors` – `float`, shape `(batch, 3)` – @f$1 - (1 - G_\mathrm{soft})
 *   D@f$, @f$G_\mathrm{coll}@f$ and @f$G_\mathrm{azi}@f$.
 * - `q_mc` – `float`, shape `(batch,)` – @f$q_\mathrm{MC}@f$.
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
class MCatNLOCounterterm : public FunctionGenerator {
public:
    /**
     * @param configurations   The FKS configurations of the Born, in the
     *                         order of `fks_index`, with QCD splittings.
     * @param born_color_flows The color flows of the Born: per flow the
     *                         color and anticolor of each Born leg (ICOLUP,
     *                         born_color_flows of fks_configurations.json).
     * @param born_masses      The masses of the Born legs.
     * @param nlo_order_count  The number of NLO orders.
     * @param shower           The shower, "PYTHIA8" or "HERWIG7".
     * @param soft_alpha       @f$\alpha@f$ of @f$G_\mathrm{soft}@f$ and
     *                         @f$G_\mathrm{coll}@f$ (alsf).
     * @param soft_beta        @f$\beta@f$ of @f$G_\mathrm{soft}@f$ (besf).
     * @param azimuthal_alpha  @f$\alpha@f$ of @f$G_\mathrm{azi}@f$ (alazi),
     *                         @f$G_\mathrm{azi} = 0@f$ unless it is negative.
     * @param azimuthal_beta   @f$\beta@f$ of @f$G_\mathrm{azi}@f$ (beazi).
     * @param delta_initial    deltaI, for an incoming emitter.
     * @param delta_final      deltaO, for an outgoing emitter.
     * @throws std::invalid_argument for invalid configurations, a decay, a
     *         splitting that is not of QCD, configurations of different Borns,
     *         color flows or masses that do not fit the Born, no NLO order,
     *         another shower or HERWIG7 with a massive outgoing emitter.
     */
    MCatNLOCounterterm(
        const std::vector<FKSConfiguration>& configurations,
        const nested_vector3<int>& born_color_flows,
        const std::vector<double>& born_masses,
        std::size_t nlo_order_count,
        const std::string& shower,
        double soft_alpha = 1.,
        double soft_beta = -0.1,
        double azimuthal_alpha = -1.,
        double azimuthal_beta = -0.1,
        double delta_initial = 1.,
        double delta_final = 1.
    );
    /// The number of FKS configurations.
    std::size_t configuration_count() const { return _fks_i.size(); }
    /// The shower, "PYTHIA8" or "HERWIG7".
    const std::string& shower() const { return _shower; }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::string _shower;
    std::vector<me_int_t> _fks_i, _fks_j;
    std::vector<std::vector<me_int_t>> _types;
    std::vector<double> _masses;
    nested_vector3<int> _born_colors;
    std::vector<me_int_t> _born_pdgs;
    std::vector<double> _born_masses;
    std::vector<double> _options;
};

} // namespace madspace
