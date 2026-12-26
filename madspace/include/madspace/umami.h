/*
 *                                   _
 *                                  (_)
 *   _   _ _ __ ___   __ _ _ __ ___  _
 *  | | | | '_ ` _ \ / _` | '_ ` _ \| |
 *  | |_| | | | | | | (_| | | | | | | |
 *   \__,_|_| |_| |_|\__,_|_| |_| |_|_|
 *
 *  Unified  MAtrix  eleMent  Interface
 *
 *
 */

#ifndef UMAMI_HEADER
#define UMAMI_HEADER 1

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Major version number of the UMAMI interface. If the major version is the same
 * between caller and implementation, binary compatibility is ensured.
 */
#define UMAMI_MAJOR_VERSION 1
/**
 * Minor version number of the UMAMI interface. Between minor versions, new keys for
 * errors, devices, metadata, inputs and outputs can be added.
 * Version 1.5 extends the released 1.3 key layout. The unreleased NLO 1.4 draft
 * used colliding key values; its generated libraries must be regenerated.
 * Version 1.6 (DRAFT, not released: the keys marked "1.6 draft" or "provisional"
 * may still change) first takes the provisional NLO keys of the madspace-fks
 * branch with their names, numbers and shapes (colour-correlated and
 * spin-correlated matrix elements, loop, EW Sudakov blocks, colour-flow
 * weights), then appends the keys of the NLO Born of MadMatrix: per-helicity
 * squares, helicity-flip interferences and colour amplitudes, with the metadata
 * that gives their shapes, the input of the strong coupling at the extra
 * scale of running parameters, and the accuracy and return code of a one-loop
 * provider.
 */
#define UMAMI_MINOR_VERSION 6

typedef enum {
    /** operation was executed successfully */
    UMAMI_SUCCESS,
    /** an unspecified error */
    UMAMI_ERROR,
    /** operation not implemented */
    UMAMI_ERROR_NOT_IMPLEMENTED,
    /** the provided input key is not supported by this matrix element implementation */
    UMAMI_ERROR_UNSUPPORTED_INPUT,
    /** the provided output key is not supported by this matrix element implementation
     */
    UMAMI_ERROR_UNSUPPORTED_OUTPUT,
    /** the meta_key was not yet initialized */
    UMAMI_ERROR_UNINITIALIZED_META,
    /** the provided metadata key is not supported by this matrix element implementation
     */
    UMAMI_ERROR_UNSUPPORTED_META,
    /** a mandatory matrix element input was not provided */
    UMAMI_ERROR_MISSING_INPUT,
    /** the provided parameter name is not a known, settable parameter */
    UMAMI_ERROR_UNKNOWN_PARAMETER,
} UmamiStatus;

typedef enum {
    UMAMI_DEVICE_CPU,
    UMAMI_DEVICE_CUDA,
    UMAMI_DEVICE_HIP,
} UmamiDevice;

typedef enum {
    /** `UmamiDevice` specifying the type of device */
    UMAMI_META_DEVICE,
    /** `int` specifying the number of external particles */
    UMAMI_META_PARTICLE_COUNT,
    /** `int` specifying the number of Feynman diagrams */
    UMAMI_META_DIAGRAM_COUNT,
    /** `int` specifying the number of helicities */
    UMAMI_META_HELICITY_COUNT,
    /** `int` specifying the number of colors */
    UMAMI_META_COLOR_COUNT,
    /** `double` array of length particle count: the external-leg masses (GeV) */
    UMAMI_META_MASSES,
    /** `int` containing the ABI major version implemented by the library */
    UMAMI_META_ABI_MAJOR_VERSION,
    /** `int` containing the ABI minor version implemented by the library */
    UMAMI_META_ABI_MINOR_VERSION,
    /** implementation-owned null-terminated process fingerprint (`char const*`) */
    UMAMI_META_PROCESS_FINGERPRINT,
    /** `int` specifying the number of local squared-order components */
    UMAMI_META_SQUARED_ORDER_COUNT,
    /** int[orders * couplings], powers[order + orders * coupling] */
    UMAMI_META_SQUARED_ORDER_POWERS,
    /** const char*, comma-separated names in coupling-axis order */
    UMAMI_META_COUPLING_NAMES,
    /** int[particle count], signed colour representations in physical leg order */
    UMAMI_META_COLOR_REPRESENTATIONS,
    /** double[particle count], electric charges in units of e, physical incoming convention */
    UMAMI_META_CHARGES,
    /** const char*, EW input scheme when specified by the model */
    UMAMI_META_ALPHA_SCHEME,
    /** const char*, regularization scheme, for loop providers */
    UMAMI_META_LOOP_SCHEME,
    /** int, number of tagged external photons */
    UMAMI_META_TAGGED_PHOTONS,
    /** bool[orders], components included in OUT_MATRIX_ELEMENT */
    UMAMI_META_SQUARED_ORDER_SELECTED,
    /* Provisional NLO key, a draft under discussion and not yet part of a
     * released version: name, shape and value may change. */
    /** `int` specifying the number of interference amplitudes of the Sudakov
     * approximation of the EW corrections, of `UMAMI_OUT_EW_SUDAKOV_INTERFERENCE`
     * (provisional) */
    UMAMI_META_EW_SUDAKOV_INTERFERENCE_COUNT,
    /** 1.6 draft: `int`, number of amplitude orders (the amplitudes of one order
     * share their coupling powers; 1 without split orders) */
    UMAMI_META_AMPLITUDE_ORDER_COUNT,
    /** 1.6 draft: int[amplitude-order count], the zero-based squared order of each
     * amplitude order times itself */
    UMAMI_META_AMPLITUDE_ORDER_SQUARES,
    /** 1.6 draft: int[diagram count], the zero-based amplitude order of each diagram */
    UMAMI_META_DIAGRAM_AMPLITUDE_ORDERS,
    /** 1.6 draft: int[helicity count * particle count], the helicity table in the
     * row order of the helicity outputs: helicity of particle i in row h at
     * h * particle count + i */
    UMAMI_META_HELICITIES,
    /** 1.6 draft: `int`, number of pairs of legs of `UMAMI_OUT_COLOR_CORRELATED`,
     * n_c (n_c - 1) / 2, or 0 for a library that does not return it */
    UMAMI_META_COLOR_LINK_COUNT,
    /** 1.6 draft: int[link count * 2], the one-based particles (m, n), m < n, of
     * each pair of `UMAMI_OUT_COLOR_CORRELATED` in its order, pair l at 2 * l and
     * 2 * l + 1 */
    UMAMI_META_COLOR_LINKS,
    /** 1.6 draft: `int`, number of particles of `UMAMI_OUT_HELICITY_FLIP` */
    UMAMI_META_SPIN_LEG_COUNT,
    /** 1.6 draft: int[spin-leg count], the one-based particles of
     * `UMAMI_OUT_HELICITY_FLIP` (massless vector bosons) */
    UMAMI_META_SPIN_LEGS,
    /** 1.6 draft: implementation-owned null-terminated fingerprint (`char const*`)
     * of the colour basis, of the colour matrix and of every colour-correlation
     * matrix */
    UMAMI_META_COLOR_BASIS,
    /** 1.6 draft: int[interference count * 6], for interference t of
     * `UMAMI_OUT_EW_SUDAKOV_INTERFERENCE`, at 6 * t: its type (1: C^ew, 2: I^Z once,
     * 3: I^Z twice, 4: I^+ I^-, the non-diagonal terms of Denner and Pozzorini),
     * its base amplitude (0: the Born, k: the k-th Goldstone amplitude) and, for up
     * to two replaced particles, the one-based particle and its new PDG code (0, 0
     * for none) */
    UMAMI_META_EW_SUDAKOV_INTERFERENCES,
    /** 1.6 draft: `int`, 1 if the library returns derivatives with respect to the
     * parameters of the model (`UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE`), unsupported
     * otherwise */
    UMAMI_META_PARAMETER_DERIVATIVES,
} UmamiMetaKey;

typedef enum {
    /** momenta of the external legs, type: `double`, shape: `(particle count, 4)` */
    UMAMI_IN_MOMENTA,
    /** value for the strong coupling, type: `double`, shape: `()` */
    UMAMI_IN_ALPHA_S,
    /** flavor index, type: `int`, shape: `()` */
    UMAMI_IN_FLAVOR_INDEX,
    /** random number for color selection, type: `double`, shape: `()` */
    UMAMI_IN_RANDOM_COLOR,
    /** random number for helicity selection, type: `double`, shape: `()` */
    UMAMI_IN_RANDOM_HELICITY,
    /** random number for diagram selection, type: `double`, shape: `()` */
    UMAMI_IN_RANDOM_DIAGRAM,
    /** externally selected helicity index, type: `int`, shape: `()` */
    UMAMI_IN_HELICITY_INDEX,
    /** externally selected zero-based diagram index, type: `int`, shape: `()`.
     * Used for diagram output and color selection without changing the matrix element.
     * Nonnegative indices must identify a diagram with a color configuration.
     * A value of -1 requests diagram sampling; otherwise this input takes precedence
     * over UMAMI_IN_RANDOM_DIAGRAM. */
    UMAMI_IN_DIAGRAM_INDEX,
    /** externally selected channel index, type: `unsigned int`, shape: `()` */
    UMAMI_IN_CHANNEL_INDEX,
    /** number of external legs, type: `int`, shape: `()` */
    UMAMI_IN_PARTICLE_COUNT,
    /** PDG ids of the external legs, type: `int`, shape: `(particle count)` */
    UMAMI_IN_PDG_IDS,
    /** momentum fraction of an incoming parton, type: `double`, shape: `()` */
    UMAMI_IN_MOMENTUM_FRACTION,
    /** energy scale, e.g. the factorization scale, type: `double`, shape: `()` */
    UMAMI_IN_SCALE,
    /** PDG id of a single parton, type: `int`, shape: `()` */
    UMAMI_IN_PDG_ID,
    /** index of the beam (0 or 1), type: `int`, shape: `()` */
    UMAMI_IN_BEAM_INDEX,
    /** random number for flavor selection, type: `double`, shape: `()` */
    UMAMI_IN_RANDOM_FLAVOR,
    /** parton densities x f(x, mu_F) of the two incoming legs for the PDG ids -6..6,
     * index 6 the gluon, type: `double`, shape: `(2, 13)` */
    UMAMI_IN_PARTON_DENSITIES,
    /** direct value of the strong coupling G, type: `double`, shape: `()` */
    UMAMI_IN_G_STRONG,
    /** electric coupling, double (). Scales the explicit QED power of each
     * squared order at fixed masses and mixing. Omit to retain the card coupling. */
    UMAMI_IN_G_EW,
    /* Provisional NLO keys, a draft under discussion and not yet part of a
     * released version: names, shapes and values may change. */
    /** 0-based legs whose polarization `UMAMI_OUT_SPIN_CORRELATED` replaces by the
     * vectors of `UMAMI_IN_SPIN_VECTORS`, -1 for an unused slot, type: `int`,
     * shape: `(2)` */
    UMAMI_IN_SPIN_LEGS,
    /** real vectors that replace the polarizations of the legs of
     * `UMAMI_IN_SPIN_LEGS`, in the frame of the momenta, type: `double`, shape:
     * `(2, 4)` */
    UMAMI_IN_SPIN_VECTORS,
    /** 1.6 draft: strong coupling g at the extra scale mu' of the model parameters
     * that running.py evolves, type: `double`, shape: `()`. Supported by a library
     * whose couplings use such parameters, and by no other. Such a library evolves them
     * from the scale Q of their param card block, where the strong coupling is g0,
     * as C(mu') = exp(M1 r1 + M2 r2) C(Q), r1 = (1/g - 1/g0)/beta0,
     * r2 = log(g0/g)/beta0, beta0 = 11 - 2/3 nf, with constants that
     * umami_set_parameter sets (and umami_get_parameter returns) under reserved
     * names: "umami:running_flavours", nf (an integer of [0, 6] given as a double),
     * and "umami:running_g0:<block>", g0 > 0 at the scale of the param card block
     * <block> (lower case), for each block the parameters evolve from, which the
     * output that generated the library lists. Without this input the parameters
     * keep their param card values C(Q) and the constants are not needed.
     * umami_matrix_element returns UMAMI_ERROR, with this input, while a constant
     * is not set, or for a g that is not positive or so far from g0 that the
     * evolution may overflow; umami_set_parameter returns UMAMI_ERROR for an
     * invalid constant, UMAMI_ERROR_UNKNOWN_PARAMETER for another block. */
    UMAMI_IN_G_STRONG_EXTRA_SCALE,
    /** 1.6 draft: the extra scale mu' of running.py itself, in GeV, type: `double`,
     * shape: `()`. Supported by a library whose couplings read it (the parameter of
     * param card block LOOP, code 2, as the UV counterterms of SMEFTatNLO_running do
     * in log(mu'^2/MU_R^2)), which requires it; another library may ignore it. */
    UMAMI_IN_EXTRA_SCALE,
} UmamiInputKey;

/** Number of values in `UmamiInputKey` */
#define UMAMI_INPUT_KEY_COUNT (UMAMI_IN_EXTRA_SCALE + 1)

typedef enum {
    /** value of the matrix element, type: `double`, shape: `()` */
    UMAMI_OUT_MATRIX_ELEMENT,
    /** squared amplitudes of the diagrams, type: `double`, shape: `(diagram count)` */
    UMAMI_OUT_DIAGRAM_AMP2,
    /** selected color index, type: `int`, shape: `()` */
    UMAMI_OUT_COLOR_INDEX,
    /** selected helicity index, type: `int`, shape: `()` */
    UMAMI_OUT_HELICITY_INDEX,
    /** selected diagram index, type: `int`, shape: `()` */
    UMAMI_OUT_DIAGRAM_INDEX,
    /** CUDA or HIP stream for asynchronous execution. Listed as an output as it is a
     * mutable pointer */
    UMAMI_OUT_GPU_STREAM,
    /** value of a custom cut, 0 rejects the event, type: `double`, shape: `()` */
    UMAMI_OUT_CUT,
    /** custom renormalization scale, type: `double`, shape: `()` */
    UMAMI_OUT_REN_SCALE,
    /** custom factorization scale of the first incoming particle, type: `double`,
       shape: `()` */
    UMAMI_OUT_FACT_SCALE_1,
    /** custom factorization scale of the second incoming particle, type: `double`,
       shape: `()` */
    UMAMI_OUT_FACT_SCALE_2,
    /** value x f(x, Q) of a custom parton density, type: `double`, shape: `()` */
    UMAMI_OUT_PDF,
    /** value of a custom event bias, type: `double`, shape: `()` */
    UMAMI_OUT_BIAS,
    /** ratio of the matrix element to a reference matrix element defined by the
     * caller, type: `double`, shape: `()` */
    UMAMI_OUT_MATRIX_ELEMENT_RATIO,
    /** selected flavor index, -1 if the flavor is unchanged, type: `int`, shape:
     * `()` */
    UMAMI_OUT_FLAVOR_INDEX,
    /** all local squared-order components, type: `double`, shape:
     * `(squared-order count)`. The order index is the outer (strided) dimension. */
    UMAMI_OUT_SQUARED_ORDERS,
    /* Provisional NLO keys, a draft under discussion and not yet part of a
     * released version: names, shapes and values may change. Like
     * `UMAMI_OUT_SQUARED_ORDERS` the outputs per squared coupling order are
     * summed over helicities and colours and averaged as
     * `UMAMI_OUT_MATRIX_ELEMENT`, without factors of a subtraction scheme, at
     * the couplings of `UMAMI_IN_ALPHA_S` and `UMAMI_IN_G_EW`. The dimensions
     * after the batch are strided by the batch, the first one fastest. */
    /** the colour-correlated matrix element <T_i . T_j> per squared coupling order
     * and pair i < j of the coloured legs of `UMAMI_META_COLOR_REPRESENTATIONS`,
     * all legs taken as outgoing, without g_s^2 and without a factor 1/2. The
     * pairs are flattened as (1, 2), (1, 3), ..., (1, n_c), (2, 3), ..., so that
     * the pair (a, b) of coloured legs counted from 0 sits at
     * a (2 n_c - a - 1) / 2 + b - a - 1. The diagonal is C_i times the matrix
     * element and not returned, type: `double`, shape: `(squared-order count,
     * n_c (n_c - 1) / 2)` with n_c the number of coloured legs */
    UMAMI_OUT_COLOR_CORRELATED,
    /** the matrix element per squared coupling order with the polarization of each
     * leg of `UMAMI_IN_SPIN_LEGS` replaced by its vector of
     * `UMAMI_IN_SPIN_VECTORS`, summed over the other helicities, type: `double`,
     * shape: `(squared-order count)` */
    UMAMI_OUT_SPIN_CORRELATED,
    /** the one-loop matrix element per squared coupling order, its finite part
     * and the coefficients of 1/eps and 1/eps^2, not divided by the Born, in the
     * convention of BinothLHA (CDR, normalization (4 pi)^eps / Gamma(1 - eps)) at
     * the renormalization scale `UMAMI_IN_SCALE`, type: `double`, shape:
     * `(squared-order count, 3)` */
    UMAMI_OUT_LOOP,
    /* Provisional keys of the Sudakov approximation of the EW corrections
     * (Denner and Pozzorini, as ewsudakov_wrapper.f of MadGraph), the blocks of
     * the Born it takes per helicity combination of `UMAMI_META_HELICITY_COUNT`,
     * averaged and with the identical-particle factor of the Born, at the
     * couplings of `UMAMI_IN_ALPHA_S` and `UMAMI_IN_G_EW`, in the
     * center-of-mass frame of the incoming particles. The base amplitude of a
     * helicity combination is the Born, or the Goldstone amplitude where its
     * longitudinal W and Z bosons are replaced by their Goldstone bosons. LO1
     * and LO2 are the coupling orders of the Born that the approximation takes
     * (the leading one and that with two powers of the strong coupling more). */
    /** |M_h|^2 of the base amplitude of each helicity combination at the LO1,
     * type: `double`, shape: `(helicity count)` */
    UMAMI_OUT_EW_SUDAKOV_DIAGONAL,
    /** the same at the LO2, type: `double`, shape: `(helicity count)` */
    UMAMI_OUT_EW_SUDAKOV_LO2,
    /** the derivatives of `UMAMI_OUT_EW_SUDAKOV_DIAGONAL` with respect to the
     * parameters of its parameter renormalization: 1/alpha or the Fermi
     * constant (by the scheme of the EW input parameters), M_Z, M_W, m_t with
     * the Yukawa coupling, M_H and the tadpole switch, type: `double`, shape:
     * `(helicity count, 6)` */
    UMAMI_OUT_EW_SUDAKOV_DERIVATIVES,
    /** the interferences M'_t M_h^* of the base amplitude of each helicity
     * combination with the interference amplitudes t of its base, at momenta
     * reshuffled to the masses of the replaced particles, at the LO1, zero for
     * the interferences of another base amplitude, real and imaginary part,
     * type: `double`, shape: `(helicity count, interference count, 2)` with the
     * interference count of `UMAMI_META_EW_SUDAKOV_INTERFERENCE_COUNT` */
    UMAMI_OUT_EW_SUDAKOV_INTERFERENCE,
    /** the weight of each colour flow of `UMAMI_META_COLOR_COUNT`, in the
     * order of the colour flows of the process, with which MC@NLO picks the
     * colour flow of the Born: the squared colour-flow amplitude |J_c|^2 at
     * leading colour, summed over helicities and coupling orders and averaged
     * as `UMAMI_OUT_MATRIX_ELEMENT`, at the couplings of `UMAMI_IN_ALPHA_S` and
     * `UMAMI_IN_G_EW`. The caller keeps the leading colour flows (provisional),
     * type: `double`, shape: `(color count)` */
    UMAMI_OUT_COLOR_FLOW_WEIGHTS,
    /** 1.6 draft: colour-summed square of each amplitude order alone at each row of
     * UMAMI_META_HELICITIES, normalised as the matrix element (0 for a row that
     * does not contribute), type: `double`, shape:
     * `(amplitude-order count, helicity count)` */
    UMAMI_OUT_HELICITY_MATRIX_ELEMENTS,
    /** 1.6 draft: helicity-flip interference of each particle k of
     * UMAMI_META_SPIN_LEGS, per squared order: the sum over the helicity rows h
     * whose helicity of k is that of the first row, of the colour-summed
     * interference of the amplitude at h with k's helicity reversed and the
     * conjugate amplitude at h, normalised as the matrix element. Real and
     * imaginary parts, type: `double`, shape:
     * `(squared-order count, spin-leg count, 2)` */
    UMAMI_OUT_HELICITY_FLIP,
    /** 1.6 draft: colour amplitudes of every helicity row and amplitude order on the
     * colour basis of UMAMI_META_COLOR_BASIS, not normalised (0 for a row that does
     * not contribute). Real and imaginary parts, type: `double`, shape:
     * `(helicity count, amplitude-order count, colour count, 2)` */
    UMAMI_OUT_COLOR_AMPLITUDES,
    /** 1.6 draft: derivative of `UMAMI_OUT_MATRIX_ELEMENT` along the direction of the
     * model parameters that the caller has set (see
     * `UMAMI_META_PARAMETER_DERIVATIVES`), type: `double`, shape: `()` */
    UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE,
    /** 1.6 draft: the same for `UMAMI_OUT_SQUARED_ORDERS`, type: `double`, shape:
     * `(squared-order count)` */
    UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE,
    /** 1.6 draft: the same for `UMAMI_OUT_EW_SUDAKOV_DIAGONAL`, type: `double`,
     * shape: `(helicity count)`. One evaluation gives the combination of
     * `UMAMI_OUT_EW_SUDAKOV_DERIVATIVES` that the parameter renormalization takes. */
    UMAMI_OUT_EW_SUDAKOV_DERIVATIVE,
    /** 1.6 draft: the accuracy that the one-loop provider estimates for
     * `UMAMI_OUT_LOOP`, relative to the size of the finite part (MadLoop's
     * PREC_FOUND), the first for the sum over the squared orders, then one per
     * squared order, type: `double`, shape: `(squared-order count + 1)` */
    UMAMI_OUT_LOOP_ACCURACY,
    /** 1.6 draft: the one-loop provider's return code of the event (MadLoop's
     * 100 H + 10 T + U: the stability, the precision and the reduction library
     * of the answer), type: `int`, shape: `()` */
    UMAMI_OUT_LOOP_RETURN_CODE,
} UmamiOutputKey;

/** Number of values in `UmamiOutputKey` */
#define UMAMI_OUTPUT_KEY_COUNT (UMAMI_OUT_LOOP_RETURN_CODE + 1)

/** Implementation-defined pointer to a matrix element instance */
typedef void* UmamiHandle;

/**
 * Retrieve metadata about the implemented matrix element
 *
 * @param meta_key
 *     key specifying the type of metadata to be retrieved
 * @param result
 *     pointer to store the result. It's type depends on the metadata key
 * @return
 *     UMAMI_SUCCESS on success, error code otherwise
 */
UmamiStatus umami_get_meta(UmamiMetaKey meta_key, void* result);

/**
 * Reports which input keys can be passed to this matrix element implementation, to
 * be written by whoever implements the UMAMI interface. Implementing this function
 * is optional; a caller that fails to resolve it should treat it as unavailable.
 *
 * @param supported
 *     pointer set on return to an implementation-owned array of booleans, where
 *     element `i` indicates whether the input key with numeric value `i`
 *     (see `UmamiInputKey`) is accepted by this implementation.
 * @param count
 *     pointer set on return to the number of elements in `*supported`, reflecting
 *     the number of `UmamiInputKey` values known to this implementation. A caller
 *     built against a newer header should treat any key index beyond `*count` as
 *     not supported.
 * @return
 *     UMAMI_SUCCESS on success, error code otherwise
 */
UmamiStatus umami_supported_inputs(bool const** supported, int* count);

/**
 * Reports which input keys must be passed to this matrix element implementation for
 * `umami_matrix_element` to succeed, to be written by whoever implements the UMAMI
 * interface. This is a subset of the keys reported by `umami_supported_inputs`.
 * Implementing this function is optional; a caller that fails to resolve it should
 * treat it as unavailable.
 *
 * @param required
 *     pointer set on return to an implementation-owned array of booleans, where
 *     element `i` indicates whether the input key with numeric value `i`
 *     (see `UmamiInputKey`) is mandatory for this implementation.
 * @param count
 *     pointer set on return to the number of elements in `*required`. A caller
 *     built against a newer header should treat any key index beyond `*count` as
 *     not required.
 * @return
 *     UMAMI_SUCCESS on success, error code otherwise
 */
UmamiStatus umami_required_inputs(bool const** required, int* count);

/**
 * Reports which output keys can be requested from this matrix element
 * implementation, to be written by whoever implements the UMAMI interface.
 * Implementing this function is optional; a caller that fails to resolve it should
 * treat it as unavailable.
 *
 * @param supported
 *     pointer set on return to an implementation-owned array of booleans, where
 *     element `i` indicates whether the output key with numeric value `i`
 *     (see `UmamiOutputKey`) can be produced by this implementation.
 * @param count
 *     pointer set on return to the number of elements in `*supported`. A caller
 *     built against a newer header should treat any key index beyond `*count` as
 *     not supported.
 * @return
 *     UMAMI_SUCCESS on success, error code otherwise
 */
UmamiStatus umami_supported_outputs(bool const** supported, int* count);

/**
 * Creates an instance of the matrix element. Each instance is independent, so thread
 * safety can be achieved by creating a separate one for every thread.
 *
 * @param handle
 *     pointer to an instance of the subprocess. Has to be cleaned up by
 *     the caller with `umami_free`.
 * @param param_card_path
 *     path to the parameter file
 * @return
 *     UMAMI_SUCCESS on success, error code otherwise
 */
UmamiStatus umami_initialize(UmamiHandle* handle, char const* param_card_path);

/**
 * Sets the value of a model parameter
 *
 * @param handle
 *     handle of a matrix element instance
 * @param name
 *     name of the parameter
 * @param parameter_real
 *     real part of the parameter value
 * @param parameter_imag
 *     imaginary part of the parameter value. Ignored for real valued parameters.
 * @return
 *     UMAMI_SUCCESS on success, UMAMI_ERROR_UNKNOWN_PARAMETER if "name" is not
 *     a settable parameter, error code otherwise
 */
UmamiStatus umami_set_parameter(
    UmamiHandle handle, char const* name, double parameter_real, double parameter_imag
);

/**
 * Sets one component of the direction of the derivatives with respect to the model
 * parameters (1.6 draft): the outputs `UMAMI_OUT_..._DERIVATIVE` are the sum over the
 * parameters p_i of t_i d/dp_i, at fixed momenta and fixed strong coupling, with t_i
 * the value given here (0 for a parameter never given one). The direction is kept when
 * the parameters change. Only libraries with `UMAMI_META_PARAMETER_DERIVATIVES` have
 * this function.
 *
 * @param handle
 *     handle of a matrix element instance
 * @param name
 *     name of the parameter, as for `umami_set_parameter`
 * @param derivative
 *     component of the direction along this parameter
 * @return
 *     UMAMI_SUCCESS on success, UMAMI_ERROR_UNKNOWN_PARAMETER if "name" is not
 *     a settable parameter, error code otherwise
 */
UmamiStatus umami_set_parameter_derivative(
    UmamiHandle handle, char const* name, double derivative
);

/**
 * Retrieves the value of a model parameter
 *
 * @param handle
 *     handle of a matrix element instance
 * @param name
 *     name of the parameter
 * @param parameter_real
 *     pointer to double to return real part of the parameter value
 * @param parameter_imag
 *     pointer to double to return imaginary part of the parameter value. Ignored
 *     for real-valued parameters (i.e. you may pass a null pointer)
 * @return
 *     UMAMI_SUCCESS on success, UMAMI_ERROR_UNKNOWN_PARAMETER if "name" is not
 *     a known parameter, error code otherwise
 */
UmamiStatus umami_get_parameter(
    UmamiHandle handle, char const* name, double* parameter_real, double* parameter_imag
);

/**
 * Evaluates the matrix element as a function of the given inputs, filling the
 * requested outputs. Unless otherwise specified, all inputs and outputs have a
 * column-major memory layout and have a batch dimension that is contiguous in memory.
 *
 * @param handle
 *     handle of a matrix element instance
 * @param count
 *     number of events to evaluate the matrix element for
 * @param stride
 *     stride of the batch dimension of the input and output arrays to simplify
 *     parallel execution on CPUs, see memory layout
 * @param offset
 *     offset of the event index
 * @param input_count
 *     number of inputs to the matrix element
 * @param input_keys
 *     pointer to an array of input keys, length `input_count`
 * @param inputs
 *     pointer to an array of void pointers to the inputs. The type of the inputs
 *     depends on the input key
 * @param output_count
 *     number of outputs to the matrix element
 * @param output_keys
 *     pointer to an array of output keys, length `output_count`
 * @param outputs
 *     pointer to an array of void pointers to the outputs. The type of the outputs
 *     depends on the output key. The caller is responsible for allocating memory for
 *     the outputs.
 * @return
 *     UMAMI_SUCCESS on success, error code otherwise
 */
UmamiStatus umami_matrix_element(
    UmamiHandle handle,
    size_t count,
    size_t stride,
    size_t offset,
    size_t input_count,
    UmamiInputKey const* input_keys,
    void const* const* inputs,
    size_t output_count,
    UmamiOutputKey const* output_keys,
    void* const* outputs
);

/**
 * Frees matrix element instance
 *
 * @param handle
 *     handle of a matrix element instance
 */
UmamiStatus umami_free(UmamiHandle handle);

#ifdef __cplusplus
}
#endif

#endif // UMAMI_HEADER
