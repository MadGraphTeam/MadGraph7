#pragma once

#include <algorithm>

#include "madspace/driver/context.hpp"
#include "madspace/phasespace/base.hpp"

namespace madspace {

/**
 * Calls a matrix element through the UMAMI interface.
 *
 * UMAMI (Unified MAtrix eleMent Interface) is `madspace`'s uniform way of
 * calling matrix-element code — currently the madmatrix backend — for both
 * integration and event generation [1] (Sec. 3.3 of [2]). Which quantities are
 * passed and returned is chosen by @p inputs and @p outputs, given as integer
 * keys so the interface can be extended without breaking binary compatibility.
 *
 * `batch` is the leading batch dimension.
 *
 * **Arguments** (a subset, selected by @p inputs)
 * - `momenta` – `float`, shape `(batch, particle_count, 4)`.
 * - `alpha_s` – `float`, shape `(batch,)`.
 * - `flavor`, `helicity`, `diagram`, `channel` – `int`, shape `(batch,)`
 *   (`channel` is omitted for a fixed @p channel). Further inputs are named as
 *   in MatrixElementInput.
 * - `random_color`, `random_helicity`, `random_diagram` – `float`, shape
 *   `(batch,)` (omitted when @p sample_random_inputs draws them internally).
 * - `spin_legs` – `int`, shape `(batch, 2)` – the 0-based legs whose
 *   polarization `spin_correlated` replaces, -1 for an unused slot.
 * - `spin_vectors` – `float`, shape `(batch, 2, 4)` – the real vectors that
 *   replace them, in the frame of the momenta.
 * - `g_strong` – `float`, shape `(batch,)` – the strong coupling g_s, in
 *   place of `alpha_s`.
 * - `g_ew` – `float`, shape `(batch,)` – the electroweak coupling e of the
 *   outputs per squared coupling order, 1 for them without powers of e.
 *
 * **Returns** (a subset, selected by @p outputs)
 * - `matrix_element` – `float`, shape `(batch,)` – the squared matrix element.
 * - `diagram_amp2` – `float`, shape `(batch, diagram_count)` – per-diagram
 *   squared amplitudes.
 * - `color_index`, `helicity_index`, `diagram_index` – `int`, shape `(batch,)` –
 *   the sampled color, helicity and diagram.
 * - the custom outputs `cut`, `ren_scale`, `fact_scale1`, `fact_scale2`, `pdf`,
 *   `bias`, `matrix_element_ratio` – `float`, shape `(batch,)`.
 * - the NLO outputs per squared coupling order `o` (see umami.h, all but
 *   `squared_orders` provisional): `squared_orders` – `float`, shape
 *   `(batch, o)` – the matrix element per order; `color_correlated` – `float`, shape
 *   `(batch, o, color_pair_count)` – the colour-correlated matrix element of
 *   every pair i < j of the coloured legs, flattened as in umami.h, without
 *   the diagonal; `spin_correlated` – `float`, shape
 *   `(batch, o)` – the matrix element with the polarizations of `spin_legs`
 *   replaced by `spin_vectors`; `loop` – `float`, shape `(batch, o, 3)` – the
 *   finite part and the coefficients of 1/eps and 1/eps^2 of the one-loop
 *   matrix element at the scale `scale`, summed over helicities or with
 *   `random_helicity` of one of them, divided by its probability.
 * - the blocks of the Sudakov approximation of the EW corrections per
 *   helicity combination `h` of the Born (provisional UMAMI keys, see
 *   umami.h): `ew_sudakov_diagonal` and `ew_sudakov_lo2` – `float`, shape
 *   `(batch, h)` – the base amplitude squared at the LO1 and the LO2;
 *   `ew_sudakov_derivatives` – `float`, shape `(batch, h, 6)` – the
 *   derivatives of the first with respect to the parameters of its parameter
 *   renormalization; `ew_sudakov_interference` – `float`, shape
 *   `(batch, h, interference_count, 2)` – the interferences with the
 *   interference amplitudes, real and imaginary part.
 * - `color_flow_weights` – `float`, shape `(batch, color_flow_count)` – the
 *   weight of each color flow, the squared color-flow amplitude at leading
 *   color with which MC@NLO picks the color flow of the Born (provisional
 *   UMAMI key, see umami.h).
 * - `loop_return_code` – `int`, shape `(batch,)` – the return code of the one-loop
 *   provider for the point, that of MadLoop with its stability, precision and
 *   reduction library, negative if it failed; `loop_accuracy` – `float`, shape
 *   `(batch, squared_order_count + 1)` – its estimated relative accuracy for the sum
 *   over the squared coupling orders and for each of them (provisional UMAMI keys,
 *   see umami.h).
 *
 * **References**
 * - [1] S. Hageböck et al., "Data-parallel leading-order event generation in
 *   MadGraph5_aMC@NLO", https://arxiv.org/abs/2507.21039
 * - [2] T. Heimel, O. Mattelaer, R. Winterhalder, "MadSpace",
 *   https://arxiv.org/abs/2602.06895 (Sec. 3.3)
 */
class MatrixElement : public FunctionGenerator {
public:
    /// A quantity the matrix element can be asked to consume.
    enum MatrixElementInput {
        momenta_in,           ///< Momenta of all external particles.
        alpha_s_in,           ///< Strong coupling.
        flavor_in,            ///< Flavour assignment.
        random_color_in,      ///< Random number for the color draw.
        random_helicity_in,   ///< Random number for the helicity draw.
        random_diagram_in,    ///< Random number for the diagram draw.
        helicity_in,          ///< Fixed helicity.
        channel_in,           ///< Multi-channel index.
        diagram_in,           ///< Fixed diagram.
        particle_count_in,    ///< Number of external particles (custom functions).
        pdg_ids_in,           ///< PDG ids of the external particles.
        momentum_fraction_in, ///< Momentum fraction of an incoming parton.
        scale_in,             ///< Energy scale, e.g. the factorization scale.
        pdg_id_in,            ///< PDG id of a single parton.
        beam_index_in,        ///< Index of the beam (0 or 1).
        random_flavor_in,     ///< Random number for the flavour draw.
        /// x f(x, mu_F) of both incoming legs for the PDG ids -6..6 (6: gluon).
        parton_densities_in,
        g_strong_in,    ///< Direct strong coupling.
        g_ew_in,        ///< Electroweak coupling.
        spin_legs_in,   ///< Legs of the spin correlation (provisional).
        spin_vectors_in ///< Vectors of the spin correlation (provisional).
    };

    /// A quantity the matrix element can be asked to produce.
    enum MatrixElementOutput {
        matrix_element_out, ///< Squared matrix element.
        diagram_amp2_out,   ///< Per-diagram squared amplitudes.
        color_index_out,    ///< Sampled color.
        helicity_index_out, ///< Sampled helicity.
        diagram_index_out,  ///< Sampled diagram.
        cut_out,            ///< Custom cut value, 0 rejects the event.
        ren_scale_out,      ///< Custom renormalization scale.
        fact_scale1_out,    ///< Custom factorization scale, first incoming.
        fact_scale2_out,    ///< Custom factorization scale, second incoming.
        pdf_out,            ///< Custom parton density x f(x, Q).
        bias_out,           ///< Custom event bias.
        /// Ratio of the matrix element to a reference matrix element, for a
        /// @ref WeightingStep.
        matrix_element_ratio_out,
        flavor_index_out,     ///< Selected flavour, -1 if unchanged.
        squared_orders_out,   ///< Real components per local squared coupling order.
        color_correlated_out, ///< Colour-correlated matrix element (provisional).
        spin_correlated_out,  ///< Spin-correlated matrix element (provisional).
        loop_out,             ///< One-loop matrix element (provisional).
        /// Base amplitudes squared of the EW Sudakov approximation at the LO1
        /// per helicity combination (provisional).
        ew_sudakov_diagonal_out,
        /// The same at the LO2 (provisional).
        ew_sudakov_lo2_out,
        /// Their derivatives with respect to the six parameters of the
        /// parameter renormalization (provisional).
        ew_sudakov_derivatives_out,
        /// Their interferences with the interference amplitudes
        /// (provisional).
        ew_sudakov_interference_out,
        /// Weights of the color flows with which MC@NLO picks the color flow
        /// of the Born (provisional).
        color_flow_weights_out,
        /// Return code of the one-loop provider (that of MadLoop), negative if it
        /// failed (provisional).
        loop_return_code_out,
        /// Estimated relative accuracy of the one-loop matrix element, negative
        /// if unknown (provisional).
        loop_accuracy_out
    };

    /**
     * @param matrix_element_index  Index of the matrix element in the plugin.
     * @param particle_count         Number of external particles.
     * @param inputs                 Quantities to pass in (default: just
     *                               `momenta_in`; required in Python).
     * @param outputs                Quantities to return (default: just
     *                               `matrix_element_out`; required in Python).
     * @param diagram_count          Number of Feynman diagrams.
     * @param sample_random_inputs   If true, the `random_*` inputs are drawn
     *                               internally instead of being passed in.
     * @param me_frame               One-based indices of the external particles
     *                               whose momentum sum defines the rest frame
     *                               the matrix element is evaluated in (the run
     *                               card's me_frame). Empty means no boost.
     * @param incoming_count         How many of the external particles are
     *                               incoming (the first ones). With me_frame
     *                               it fixes the frame the boost starts from,
     *                               see reference_mask() and along_beam(), to
     *                               avoid a Wigner rotation as in madevent.
     * @param channel                If non-negative, `channel_in` is passed this
     *                               fixed value instead of being an input.
     * @param squared_order_count    Number of squared coupling orders of the
     *                               NLO outputs, zero without them.
     * @param color_pair_count       Number of pairs i < j of the coloured legs,
     *                               n_c (n_c - 1) / 2, the size of
     *                               `color_correlated_out` per order.
     * @param helicity_count         Number of helicity combinations of the
     *                               outputs of the EW Sudakov approximation.
     * @param interference_count     Number of interference amplitudes of
     *                               `ew_sudakov_interference_out`.
     * @param color_flow_count       Number of color flows of
     *                               `color_flow_weights_out`.
     * @param spin_from_flips        Whether `spin_correlated_out` comes from the
     *                               helicity-flip interferences of the library
     *                               (`UMAMI_OUT_HELICITY_FLIP`), for the first leg of
     *                               `spin_legs_in` at each point, zero for a leg
     *                               without one.
     * @param flip_legs              The legs of these interferences, from zero.
     * @param flip_references        Their helicity in the conjugate amplitude.
     * @param diagrams               The diagrams of `diagram_amp2_out`, from zero, all
     *                               if empty.
     * @param flavor                 If non-negative, the library takes this flavor
     *                               index at every point, not an input of the
     *                               function (a matrix element of an NLO output with
     *                               merged flavors for one of them).
     * @throws std::invalid_argument for `spin_vectors_in` with @p me_frame, as
     *         the vectors would need the boost of the momenta, for an output
     *         per squared order without squared orders, for
     *         `color_correlated_out` without colour pairs, for the outputs
     *         of the EW Sudakov approximation without helicity combinations
     *         or `ew_sudakov_interference_out` without interferences, and for
     *         `color_flow_weights_out` without color flows.
     */
    MatrixElement(
        std::size_t matrix_element_index,
        std::size_t particle_count,
        const std::vector<MatrixElementInput>& inputs = {momenta_in},
        const std::vector<MatrixElementOutput>& outputs = {matrix_element_out},
        std::size_t diagram_count = 1,
        bool sample_random_inputs = false,
        const std::vector<me_int_t>& me_frame = {},
        std::size_t incoming_count = 2,
        me_int_t channel = -1,
        std::size_t squared_order_count = 0,
        std::size_t color_pair_count = 0,
        std::size_t helicity_count = 0,
        std::size_t interference_count = 0,
        std::size_t color_flow_count = 0,
        bool spin_from_flips = false,
        const std::vector<me_int_t>& flip_legs = {},
        const std::vector<me_int_t>& flip_references = {},
        const std::vector<me_int_t>& diagrams = {},
        me_int_t flavor = -1
    );
    /**
     * Take @p matrix_element_index, @p particle_count, @p diagram_count (only
     * with `diagram_amp2_out`, one otherwise), @p squared_order_count (only
     * with an output per squared order),
     * @p color_pair_count (only with `color_correlated_out`, from the colour
     * representations of the legs), @p helicity_count (only with the outputs
     * of the EW Sudakov approximation), @p interference_count (only with
     * `ew_sudakov_interference_out`) and @p color_flow_count (only with
     * `color_flow_weights_out`) from an already-loaded matrix element. For a
     * library with helicity-flip interferences and no spin correlation, as the Born of
     * MadMatrix, @p spin_from_flips, @p flip_legs and @p flip_references are those of
     * the library.
     * @param matrix_element_api    The loaded matrix element.
     * @param inputs                Quantities to pass in.
     * @param outputs               Quantities to return.
     * @param sample_random_inputs  See the other constructor.
     * @param me_frame              See the other constructor.
     * @param incoming_count        See the other constructor.
     * @param channel               See the other constructor.
     * @param diagrams              See the other constructor.
     * @param flavor                See the other constructor.
     */
    MatrixElement(
        const MatrixElementApi& matrix_element_api,
        const std::vector<MatrixElementInput>& inputs = {momenta_in},
        const std::vector<MatrixElementOutput>& outputs = {matrix_element_out},
        bool sample_random_inputs = false,
        const std::vector<me_int_t>& me_frame = {},
        std::size_t incoming_count = 2,
        me_int_t channel = -1,
        const std::vector<me_int_t>& diagrams = {},
        me_int_t flavor = -1
    ) :
        MatrixElement(
            matrix_element_api.index(),
            matrix_element_api.particle_count(),
            inputs,
            outputs,
            std::find(outputs.begin(), outputs.end(), diagram_amp2_out) != outputs.end()
                ? matrix_element_api.diagram_count()
                : 1,
            sample_random_inputs,
            me_frame,
            incoming_count,
            channel,
            has_order_output(outputs) ? matrix_element_api.squared_order_count() : 0,
            std::find(outputs.begin(), outputs.end(), color_correlated_out) !=
                    outputs.end()
                ? matrix_element_api.color_pair_count()
                : 0,
            has_ew_sudakov_output(outputs) ? matrix_element_api.helicity_count() : 0,
            std::find(outputs.begin(), outputs.end(), ew_sudakov_interference_out) !=
                    outputs.end()
                ? matrix_element_api.ew_sudakov_interference_count()
                : 0,
            std::find(outputs.begin(), outputs.end(), color_flow_weights_out) !=
                    outputs.end()
                ? matrix_element_api.color_count()
                : 0,
            needs_flips(matrix_element_api, outputs),
            needs_flips(matrix_element_api, outputs)
                ? matrix_element_api.helicity_flip_legs()
                : std::vector<me_int_t>{},
            needs_flips(matrix_element_api, outputs)
                ? matrix_element_api.helicity_flip_references()
                : std::vector<me_int_t>{},
            diagrams,
            flavor
        ) {};
    /// Whether the spin correlation of the outputs has to come from the helicity-flip
    /// interferences of the library.
    static bool needs_flips(
        const MatrixElementApi& matrix_element_api,
        const std::vector<MatrixElementOutput>& outputs
    ) {
        if (std::find(outputs.begin(), outputs.end(), spin_correlated_out) ==
            outputs.end()) {
            return false;
        }
        auto supported = matrix_element_api.supported_outputs();
        return !supported.at(UMAMI_OUT_SPIN_CORRELATED) &&
            supported.at(UMAMI_OUT_HELICITY_FLIP);
    }
    /// Whether the outputs ask for an output per squared coupling order.
    static bool has_order_output(const std::vector<MatrixElementOutput>& outputs) {
        return std::any_of(outputs.begin(), outputs.end(), [](auto output) {
            return output == squared_orders_out || output == color_correlated_out ||
                output == spin_correlated_out || output == loop_out;
        });
    }
    /// Whether the outputs ask for a block of the EW Sudakov approximation.
    static bool has_ew_sudakov_output(const std::vector<MatrixElementOutput>& outputs) {
        return std::any_of(outputs.begin(), outputs.end(), [](auto output) {
            return output == ew_sudakov_diagonal_out || output == ew_sudakov_lo2_out ||
                output == ew_sudakov_derivatives_out ||
                output == ew_sudakov_interference_out;
        });
    }
    /// Index of the matrix element in the plugin.
    std::size_t matrix_element_index() const { return _matrix_element_index; }
    /// Number of Feynman diagrams of `diagram_amp2_out`.
    std::size_t diagram_count() const { return _diagram_count; }
    /// Configured squared-order output extent.
    std::size_t squared_order_count() const { return _squared_order_count; }
    /// Number of external particles.
    std::size_t particle_count() const { return _particle_count; }
    /// Number of pairs of coloured legs of the colour-correlated output.
    std::size_t color_pair_count() const { return _color_pair_count; }
    /// Number of helicity combinations of the EW Sudakov outputs.
    std::size_t helicity_count() const { return _helicity_count; }
    /// Number of interference amplitudes of `ew_sudakov_interference_out`.
    std::size_t interference_count() const { return _interference_count; }
    /// Number of color flows of `color_flow_weights_out`.
    std::size_t color_flow_count() const { return _color_flow_count; }
    /// Number of legs with helicity-flip interferences that the spin correlation
    /// comes from, zero without @p spin_from_flips.
    std::size_t flip_count() const { return _flip_legs.size(); }
    /**
     * The outputs but `spin_correlated`, which build_spin_correlated then gives
     * for any number of legs and vectors at the same points, such as those of
     * the FKS configurations with the same Born.
     * @param fb    The function to build in.
     * @param args  The arguments without `spin_legs` and `spin_vectors`.
     * @return The outputs without `spin_correlated`, with flip_count() also
     *         `squared_orders` and `helicity_flip` – `float`, shape `(batch, o,
     *         flip_count(), 2)`.
     */
    NamedVector<Value>
    build_without_spin(FunctionBuilder& fb, const NamedVector<Value>& args) const;
    /**
     * `spin_correlated` with the polarization of one leg replaced, from the
     * helicity flips with flip_count() and from a call of the library else.
     * @param fb            The function to build in.
     * @param args          The arguments without `spin_legs` and `spin_vectors`.
     * @param spin_leg      The leg of every point, `int`, shape `(batch,)`.
     * @param spin_vector   The vector that replaces its polarization, `float`,
     *                      shape `(batch, 4)`.
     * @param without_spin  With flip_count(), `squared_orders` and
     *                      `helicity_flip` of build_without_spin at the points.
     */
    Value build_spin_correlated(
        FunctionBuilder& fb,
        const NamedVector<Value>& args,
        Value spin_leg,
        Value spin_vector,
        const NamedVector<Value>& without_spin
    ) const;
    /// The configured input quantities.
    const std::vector<MatrixElementInput>& inputs() const { return _inputs; }
    /// The configured output quantities.
    const std::vector<MatrixElementOutput>& outputs() const { return _outputs; }
    /// Whether the `random_*` inputs are drawn internally.
    bool sample_random_inputs() const { return _sample_random_inputs; }
    /// Whether the input is one of the `random_*` inputs.
    static bool is_random_input(MatrixElementInput input) {
        return input == random_color_in || input == random_helicity_in ||
            input == random_diagram_in || input == random_flavor_in;
    }
    /// The fixed channel passed as `channel_in`, or -1 if it is an input.
    me_int_t channel() const { return _channel; }
    /// The fixed flavor index that the library takes, or -1 if there is none.
    me_int_t flavor() const { return _flavor; }
    /// The inputs that must be supplied by the caller (excludes the `random_*`
    /// ones when they are drawn internally, and `channel_in` for a fixed channel).
    std::vector<MatrixElementInput> external_inputs() const;
    /// Per-particle 0/1 selector built from me_frame, empty if no boost is
    /// applied.
    const std::vector<me_int_t>& frame_mask() const { return _frame_mask; }
    /// Per-particle 0/1 selector of the incoming particle of a decay, whose
    /// rest frame the me_frame boost starts from; empty when no boost is
    /// applied, when it is already the frame me_frame asks for, and for a
    /// collision, whose me_frame is reached along the beam instead
    /// (along_beam()).
    const std::vector<me_int_t>& reference_mask() const { return _reference_mask; }
    /// Whether the me_frame boost starts with a boost along the beam axis to
    /// zero rapidity of the selected particles, which makes the frame the
    /// same from any frame along the beam (two incoming particles, and a
    /// frame other than their own rest frame).
    bool along_beam() const { return _along_beam; }

private:
    NamedVector<Value> build_function_impl(
        FunctionBuilder& fb, const NamedVector<Value>& args
    ) const override;
    // the call of the library with these outputs, without spin_legs and
    // spin_vectors if it does not take them. spin_correlated_out gives the
    // helicity flips where the spin correlation comes from them.
    ValueVec call_library(
        FunctionBuilder& fb,
        const NamedVector<Value>& args,
        const std::vector<MatrixElementOutput>& outputs,
        bool spin_inputs
    ) const;

    std::size_t _matrix_element_index;
    std::size_t _particle_count;
    std::size_t _diagram_count;
    std::size_t _library_diagram_count;
    std::size_t _squared_order_count;
    std::size_t _color_pair_count;
    std::size_t _helicity_count;
    std::size_t _interference_count;
    std::size_t _color_flow_count;
    bool _spin_from_flips;
    std::vector<me_int_t> _flip_legs;
    std::vector<me_int_t> _flip_signs;
    std::vector<me_int_t> _diagrams;
    me_int_t _flavor;
    std::vector<MatrixElementInput> _inputs;
    std::vector<MatrixElementOutput> _outputs;
    bool _sample_random_inputs;
    me_int_t _channel;
    std::vector<me_int_t> _frame_mask;
    std::vector<me_int_t> _reference_mask;
    bool _along_beam;
};

} // namespace madspace
