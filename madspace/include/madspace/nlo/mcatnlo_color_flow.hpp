#pragma once

#include <vector>

#include "madspace/phasespace/base.hpp"

namespace madspace {

/**
 * The color flow of the Born of an MC@NLO [3] event, picked among the leading
 * color flows with their weights, as get_born_flow of MadFKS [2] does with
 * the flow weights of its Born (MCSubtractionAtFixedFlow). The weights
 * @f$w_c@f$ are the squared color-flow amplitudes of the matrix element at
 * leading color (`color_flow_weights` of @ref MatrixElement), and the
 * leading flows are those with a contribution of a Born diagram at leading
 * color (born_color_flows of fks_configurations.json). The flow @f$c@f$
 * comes with the probability
 *
 * @f[
 *   p_c = \frac{w_c}{\sum_{c'\ \mathrm{leading}} w_{c'}},
 * @f]
 *
 * which the MC counterterms of the event take as the fraction of the Born in
 * that flow. A point without a positive weight of a leading flow, which
 * MadFKS rejects, gets the factor zero.
 *
 * `batch` is the leading batch dimension and `n` the number of color flows.
 *
 * **Arguments**
 * - `r` – `float`, shape `(batch,)` – random number in [0, 1].
 * - `color_flow_weights` – `float`, shape `(batch, n)` – the non-negative
 *   weight of each color flow.
 *
 * **Returns**
 * - `color_flow` – `int`, shape `(batch,)` – the picked color flow,
 *   0-based, never one that is not leading or has a zero weight.
 * - `color_flow_factor` – `float`, shape `(batch,)` – its probability
 *   @f$p_c@f$, zero for a point without a positive weight.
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
class MCatNLOColorFlow : public FunctionGenerator {
public:
    /**
     * @param leading  Whether each color flow is leading, in the order of
     *                 the color flows of the process.
     * @throws std::invalid_argument without a leading color flow.
     */
    MCatNLOColorFlow(const std::vector<bool>& leading);
    /// Whether each color flow is leading.
    const std::vector<bool>& leading() const { return _leading; }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;

    std::vector<bool> _leading;
};

} // namespace madspace
