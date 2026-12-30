#pragma once

#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "madspace/phasespace/base.hpp"
#include "madspace/phasespace/matrix_element.hpp"
#include "madspace/phasespace/phasespace.hpp"

namespace madspace {

/// The color factors C_A, C_F and T_R of QCD.
inline constexpr double QCD_CA = 3., QCD_CF = 4. / 3., QCD_TR = 0.5;

/**
 * The light-cone components (up to a common factor) whose ratio is
 * @f$e^{2y}@f$ for the rapidity @f$y@f$ in the lab frame of the
 * center-of-mass frame of the momentum fractions @p x1 and @p x2 of @p born,
 * with its beam rapidity and, with `mirror_beams`, its `mirror_index`
 * condition. The instruction `boost_beam_light_cone` with the arguments `minus`,
 * `plus` boosts the lab frame into that frame, with `plus`, `minus` back.
 *
 * @param fb          The function builder.
 * @param born        The Born mapping.
 * @param x1, x2      The momentum fractions of the first and second incoming
 *                    parton, those of the Born or of a real emission.
 * @param conditions  The conditions of the Born mapping.
 */
std::pair<Value, Value> born_frame_light_cone(
    FunctionBuilder& fb,
    const PhaseSpaceMapping& born,
    Value x1,
    Value x2,
    const NamedVector<Value>& conditions
);

/// The strong coupling at which the NLO libraries give their blocks,
/// @f$\alpha_s = 1 / (4 \pi)@f$, that is @f$g_s = 1@f$.
inline constexpr double NLO_UNIT_ALPHA_S = 1. / (4. * std::numbers::pi);

/// The inputs an NLO integrand expects of its loop library @p loop: the momenta, the
/// couplings and the renormalization scale, and the random number of the helicity
/// where @p loop draws it itself (`sample_random_inputs`), whose virtual is then that
/// of one helicity divided by its probability.
std::vector<MatrixElement::MatrixElementInput> loop_inputs(const MatrixElement& loop);

/**
 * The color-correlated Born @f$\langle T_m \cdot T_n \rangle B@f$ of all
 * legs of a Born from the output `color_correlated` of a UMAMI library, its
 * pairs @f$m < n@f$ of the colored legs: the pairs off the diagonal,
 * @f$C_m B@f$ with the Casimir of the representation of the leg on it and
 * zero for the colorless legs.
 */
class ColorMatrix {
public:
    /// @param color_representations Per Born leg its color representation
    ///                     as UMAMI_META_COLOR_REPRESENTATIONS gives it, 1
    ///                     for a colorless leg.
    /// @param who          The class whose errors name it.
    /// @throws std::invalid_argument if a leg has a representation without a
    ///         Casimir here (but 1, 3, -3 and 8).
    ColorMatrix(const std::vector<int>& color_representations, const std::string& who);
    /// Whether the Born has two colored legs, so that the library has the
    /// output.
    bool has_color() const { return _has_color; }
    /// Number of legs of the Born.
    std::size_t particle_count() const { return _rows.size(); }
    /// Number of pairs of colored legs, the length of the output of the
    /// library per order.
    std::size_t pair_count() const { return _pair_count; }
    /// The matrices, shape `(batch, b, n, n)`, from the Born orders @p born,
    /// shape `(batch, b)`, and the pairs @p pairs, shape `(batch, b, pairs)`.
    Value build(FunctionBuilder& fb, Value born, Value pairs) const;

private:
    // per leg the indices of its row in the pairs of one order followed by
    // the Casimirs times the Born and a zero
    nested_vector2<me_int_t> _rows;
    std::vector<double> _casimirs;
    std::size_t _pair_count;
    bool _has_color;
};

/// Number of features of the approximation of the virtual of a Born with
/// @p particles legs (the instruction `virtual_approximation`): the Born, three sums
/// over the color-correlated Borns and two powers of a logarithm per pair of legs.
inline std::size_t virtual_feature_count(std::size_t particles) {
    return 4 + particles * (particles - 1);
}

/**
 * The virtual of the virtual trick of MadFKS: with an approximation
 * @f$A_o = \sum_a c_{oa} F_a@f$ of the virtual @f$V_o@f$ per NLO order (the
 * instruction `virtual_approximation`) and the fraction @f$f@f$ of the points with
 * the virtual, @f$A_o + (V_o - A_o) / f@f$ where the virtual is evaluated and
 * @f$A_o@f$ elsewhere. Exact for any coefficients, which @ref NLOIterationState
 * fits.
 *
 * @param fb          The function builder.
 * @param virtual_value The virtual, shape `(batch, o)`, zero where it is not
 *                    evaluated.
 * @param approximation @f$A_o@f$, shape `(batch, o)`.
 * @param fraction    @f$f@f$, shape `(batch,)`.
 * @param evaluated   One where the virtual is evaluated, zero elsewhere.
 * @return The columns of the virtual of the trick and those of its
 *         approximation.
 */
std::pair<ValueVec, ValueVec> virtual_trick(
    FunctionBuilder& fb,
    Value virtual_value,
    Value approximation,
    Value fraction,
    Value evaluated
);

/// The coefficients of the approximation of the virtual at @p batch points from the
/// global @p name, shape `(batch, orders, features)`.
Value virtual_coefficients(
    FunctionBuilder& fb,
    Value batch,
    const std::string& name,
    std::size_t orders,
    std::size_t features
);

/**
 * The virtual, the features of its approximation and the Born of a point for the fit
 * of the coefficients, times the weight of the Born of the point: with them the fit
 * averages over the LO cross section, as in MINT of MadFKS, whatever the grid the
 * points are drawn from. The bare matrix elements would give an average over the
 * density of the points, which changes with the grid and is far from the coefficients
 * of least residuals on a flat one.
 *
 * @param fb          The function builder.
 * @param out         The outputs `virtual`, `virtual_features` and `born` of a channel
 *                    integrand.
 * @param lo_weight   The LO part of the weight of the point, shape `(batch,)`.
 * @return The three outputs times the LO weight over the sum of the Born orders, zero
 *         without a Born.
 */
NamedVector<Value>
weighted_virtual(FunctionBuilder& fb, const NamedVector<Value>& out, Value lo_weight);

} // namespace madspace
