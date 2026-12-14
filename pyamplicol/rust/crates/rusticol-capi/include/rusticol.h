/* SPDX-License-Identifier: 0BSD */

#ifndef RUSTICOL_H
#define RUSTICOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUSTICOL_ABI_VERSION 1u

enum rusticol_status {
    RUSTICOL_STATUS_OK = 0,
    RUSTICOL_STATUS_INVALID_ARGUMENT = 1,
    RUSTICOL_STATUS_BUFFER_TOO_SMALL = 2,
    RUSTICOL_STATUS_RUNTIME_ERROR = 3,
    RUSTICOL_STATUS_PANIC = 4
};

typedef struct RusticolRuntimeHandle RusticolRuntimeHandle;

/* Physical momenta: every entry point taking binary64 momenta (evaluate,
 * selected, resolved, orders, assignments, correlated, warm-up and profiles)
 * refuses a point with an energy that is not finite and positive, before any
 * output write, since a massless quark fed a negated momentum is the crossed
 * state rather than zero. rusticol_runtime_evaluate_assignments_f64 states
 * its own per-slot rule.
 */

/* One literal complex spin source on a one-based public external leg.
 * components use [point][E,px,py,pz][real,imag], with 8 doubles per point.
 * point_count=1 broadcasts; otherwise it must match the evaluation batch.
 * Values are copied by the setter and borrowed only during an evaluation.
 */
typedef struct RusticolSpinCorrelationVector {
    size_t leg;
    size_t point_count;
    const double *components;
    size_t component_count;
} RusticolSpinCorrelationVector;

/* A directed colour insertion, with optional spin replacements.
 * use_default_spin_vectors=1 inherits the setter and requires an empty array;
 * 0 uses this request's vectors (an empty array selects physical helicities).
 */
typedef struct RusticolCorrelatedRequest {
    const char *color_correlation;
    const RusticolSpinCorrelationVector *spin_vectors;
    size_t spin_vector_count;
    uint32_t use_default_spin_vectors;
} RusticolCorrelatedRequest;

enum rusticol_warm_up_event_kind {
    RUSTICOL_WARM_UP_EVENT_START = 0,
    RUSTICOL_WARM_UP_EVENT_UPDATE = 1,
    RUSTICOL_WARM_UP_EVENT_END = 2
};

enum rusticol_warm_up_stage {
    RUSTICOL_WARM_UP_STAGE_PROCESS_PREPARATION = 0,
    RUSTICOL_WARM_UP_STAGE_QUERY_FAMILY = 1,
    RUSTICOL_WARM_UP_STAGE_FAMILY_FINALIZATION = 2,
    RUSTICOL_WARM_UP_STAGE_FIRST_EVALUATION = 3
};

/*
 * Fixed-layout progress snapshot. RSS fields are meaningful only when their
 * matching *_available field is nonzero. The event pointer is borrowed for
 * the callback invocation only.
 */
typedef struct RusticolWarmUpProgressEvent {
    uint32_t schema_version;
    uint32_t kind;
    uint32_t stage;
    uint32_t reserved;
    uint64_t completed;
    uint64_t total;
    double elapsed_seconds;
    uint64_t current_rss_bytes;
    uint64_t peak_rss_bytes;
    uint64_t workers;
    uint32_t current_rss_available;
    uint32_t peak_rss_available;
} RusticolWarmUpProgressEvent;

typedef struct RusticolWarmUpResult {
    uint32_t schema_version;
    uint32_t reserved;
    double elapsed_seconds;
    uint64_t query_count;
    uint64_t warmed_query_count;
    uint64_t current_rss_bytes;
    uint64_t peak_rss_bytes;
    uint32_t current_rss_available;
    uint32_t peak_rss_available;
    uint32_t already_warm;
    uint32_t first_evaluation_completed;
} RusticolWarmUpResult;

/* Return nonzero to continue, or zero to request cancellation. */
typedef int (*RusticolWarmUpProgressCallback)(
    const RusticolWarmUpProgressEvent *event,
    void *user_data
);

/*
 * A handle is mutable and must not be called concurrently. Independent handles
 * may be used concurrently from separate threads.
 *
 * For string and variable-length metadata getters, callers may query the
 * required capacity with a null buffer and zero capacity. String capacities
 * include the trailing NUL. Query and short-buffer calls do not consume
 * warning state; rusticol_runtime_take_warnings_json consumes warnings only
 * after a successful copy.
 */

uint32_t rusticol_abi_version(void);
int rusticol_supported_runtime_capabilities_json(
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_last_error_message(char *buffer, size_t capacity, size_t *required);

/* process_key may be a stable process/alias ID or a concrete expression. */
int rusticol_runtime_load(
    const char *process_dir,
    const char *process_key,
    const char *model_parameters_path,
    RusticolRuntimeHandle **output
);
int rusticol_runtime_free(RusticolRuntimeHandle *handle);

/*
 * Save/restore the completed, retained on-the-fly recursion cache. These calls
 * apply only to on-the-fly runtimes; load_cache requires an already-loaded
 * matching process output. The cache file does not replace that process output.
 * Saving does not warm new selections and cannot checkpoint an in-progress call.
 * A later evaluation may populate selections not present in the saved cache.
 * path must be non-null, NUL-terminated UTF-8; relative paths use the working directory.
 */
int rusticol_runtime_save(const RusticolRuntimeHandle *handle, const char *path);
int rusticol_runtime_load_cache(RusticolRuntimeHandle *handle, const char *path);

/* Existing content identity of the loaded, authenticated artifact manifest. */
int rusticol_runtime_artifact_id(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_metadata_json(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_execution_mode(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_physics_json(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_process(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_process_key(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_representative_process_key(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_color_accuracy(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_external_count(
    const RusticolRuntimeHandle *handle,
    size_t *output
);
int rusticol_runtime_external_pdg(
    const RusticolRuntimeHandle *handle,
    size_t index,
    int32_t *output
);
/* Representative-index to public/requested-index external-leg permutation. */
int rusticol_runtime_external_permutation(
    const RusticolRuntimeHandle *handle,
    size_t *output,
    size_t capacity,
    size_t *required
);
/* Exact relation of the selected process to the representative evaluating it:
 * ME = numerator / denominator * ME_representative, with reversed LC color-flow
 * words when conjugated is 1. Processes other than non-generated members of the
 * artifact's process-group map report 1/1 and 0. */
int rusticol_runtime_process_group_relation(
    const RusticolRuntimeHandle *handle,
    uint64_t *numerator,
    uint64_t *denominator,
    int32_t *conjugated
);
/* Load one public-order [external][4] JSON point into a flat f64 buffer. */
int rusticol_runtime_load_kinematics_json(
    const RusticolRuntimeHandle *handle,
    const char *path,
    double *output,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_helicity_count(
    const RusticolRuntimeHandle *handle,
    size_t *output
);
int rusticol_runtime_helicity_id(
    const RusticolRuntimeHandle *handle,
    size_t index,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_helicity_vector(
    const RusticolRuntimeHandle *handle,
    size_t index,
    int32_t *output,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_color_count(
    const RusticolRuntimeHandle *handle,
    size_t *output
);
int rusticol_runtime_color_id(
    const RusticolRuntimeHandle *handle,
    size_t index,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_color_kind(
    const RusticolRuntimeHandle *handle,
    size_t index,
    char *buffer,
    size_t capacity,
    size_t *required
);
int rusticol_runtime_color_word(
    const RusticolRuntimeHandle *handle,
    size_t index,
    size_t *output,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_model_parameter_count(
    const RusticolRuntimeHandle *handle,
    size_t *output
);
int rusticol_runtime_model_parameter_name(
    const RusticolRuntimeHandle *handle,
    size_t index,
    char *buffer,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_resolved_shape(
    const RusticolRuntimeHandle *handle,
    const char *const *helicity_ids,
    size_t helicity_count,
    const char *const *color_ids,
    size_t color_count,
    size_t *output_helicity_count,
    size_t *output_color_count
);

/*
 * Construct and retain one selected OTF query family, then evaluate exactly
 * one binary64 point. Momenta use [external particle][E, px, py, pz]. Global
 * selector IDs are optional; a null pointer with zero count sums that axis.
 * Uses the process-output construction default.
 * Progress callbacks run on this coordinating caller thread. The terminal
 * FIRST_EVALUATION/END event is post-commit and cannot cancel the result.
 */
int rusticol_runtime_warm_up_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    const char *const *helicity_ids,
    size_t helicity_count,
    const char *const *color_ids,
    size_t color_count,
    RusticolWarmUpProgressCallback progress_callback,
    void *progress_user_data,
    RusticolWarmUpResult *output
);

/* Same warm-up contract, with an explicit construction-core override.
 * n_cores=0 uses the process-output default; a positive value overrides it
 * for this call only, without changing evaluation or cache identity.
 */
int rusticol_runtime_warm_up_f64_with_cores(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    const char *const *helicity_ids,
    size_t helicity_count,
    const char *const *color_ids,
    size_t color_count,
    size_t n_cores,
    RusticolWarmUpProgressCallback progress_callback,
    void *progress_user_data,
    RusticolWarmUpResult *output
);

/* Momenta use [point][external particle][E, px, py, pz], physical as above. */
/* Correlation queries read the selected process's generation-time catalogue.
 * They may lazily initialize correlated metadata, but do not evaluate an ME.
 * String queries include the trailing NUL in required; NULL/0 queries size.
 */
int rusticol_runtime_color_correlation_count(
    RusticolRuntimeHandle *handle, size_t *output
);
int rusticol_runtime_color_correlation_id(
    RusticolRuntimeHandle *handle, size_t index,
    char *buffer, size_t capacity, size_t *required
);
int rusticol_runtime_color_correlation_catalogue_json(
    RusticolRuntimeHandle *handle, char *buffer, size_t capacity, size_t *required
);

/* Empty vectors clear defaults. Ordinary evaluations never use these values. */
int rusticol_runtime_set_spin_correlation_vectors_f64(
    RusticolRuntimeHandle *handle,
    const RusticolSpinCorrelationVector *vectors, size_t vector_count
);

/* Grouped binary64 colour/spin insertions over a phase-space batch.
 * output uses [request][point][real,imag], with capacity measured in doubles.
 * helicity_ids optionally selects physical helicities of unreplaced legs.
 * All request/input buffers are borrowed only for this call. Dimensions and
 * selectors are validated before evaluation; output is written only on success.
 */
int rusticol_runtime_evaluate_correlated_many_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta, size_t momentum_count, size_t point_count,
    const RusticolCorrelatedRequest *requests, size_t request_count,
    const char *const *helicity_ids, size_t helicity_count,
    double *output, size_t output_capacity
);

/* Ordinary momenta use [point][external particle][E, px, py, pz]. They are
 * physical (every energy finite and positive), else the call fails. */
int rusticol_runtime_evaluate_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    double *output,
    size_t output_capacity
);

/*
 * Evaluate one total per point with optional selectors. Global selectors are
 * physical string IDs. Per-point selectors are zero-based physical indices and
 * must have length point_count. Global and per-point selectors are mutually
 * exclusive on the same axis. A null pointer with zero length omits that axis.
 */
int rusticol_runtime_evaluate_selected_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    const char *const *helicity_ids,
    size_t helicity_count,
    const char *const *color_ids,
    size_t color_count,
    const uint32_t *helicity_by_point,
    size_t helicity_by_point_count,
    const uint32_t *color_flow_by_point,
    size_t color_flow_by_point_count,
    double *output,
    size_t output_capacity
);

/*
 * Flavour-union templates (runtime capability
 * "rusticol.flavour-union-assignments.v1"). A pattern-resolved template, or any
 * of its members, exposes assignment 0 = the template and then its union
 * members. Momenta are point-major in the TEMPLATE slot order. Point p requests
 * assignment_ids[request_offsets[p] .. request_offsets[p + 1]] (at least one;
 * duplicates repeat a row); request_offsets has point_count + 1 entries from 0
 * to assignment_id_count. mode 0 writes one total per requested row, mode 1
 * one value per physical helicity, mode 2 [helicity][color flow] per row.
 * Per-point selectors follow rusticol_runtime_evaluate_selected_f64. Helicity
 * and colour indices (selectors and mode 1/2 columns) are the loaded runtime's
 * axes, labelled by rusticol_runtime_helicity_id/color_id in the loaded
 * process's legs; colour j is the template's execution flow j, so a row whose
 * assignment is conjugated relative to the loaded process holds the charge
 * conjugate physical flow. Momenta of a crossed assignment are
 * q[r] = sigma_r * p_member[permutation[r]] (sigma from
 * rusticol_runtime_assignment_momentum_signs): energies are finite and nonzero,
 * negative exactly where sigma_r = -1, and all assignments requested at one
 * point must share that crossing. Helicity and colour indices stay template
 * axes; rusticol_runtime_assignment_helicity_vector gives a helicity in the
 * member's legs (rho applied). A single-assignment request equals the template
 * evaluated at sigma * p and, for an uncrossed member, loading that member
 * bitwise. The binary64 kinematics improvement refuses crossed assignments.
 * With mode 0 and helicity_by_point, a template with a pattern-resolved
 * full-colour companion runs every requested row, crossed or not, in one tile
 * pass: helicity does not partition the call (crossed rows need
 * "rusticol.recurrence-companion-crossing.v1" in the artifact).
 */
int rusticol_runtime_evaluate_assignments_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    const size_t *request_offsets,
    size_t request_offset_count,
    const uint32_t *assignment_ids,
    size_t assignment_id_count,
    const uint32_t *helicity_by_point,
    size_t helicity_by_point_count,
    const uint32_t *color_flow_by_point,
    size_t color_flow_by_point_count,
    int mode,
    double *output,
    size_t output_capacity
);

/*
 * Leading colour from a selector-only full-colour companion (runtime feature
 * "rusticol.companion-lc.v1"; additive, ABI version 1 kept). *kind is 0 when
 * the handle cannot derive LC(h) from its companion, 1 for an owner sum over
 * colour-flow amplitudes and 2 for a truncated colour kernel (pure gluons).
 */
int rusticol_runtime_companion_lc_kind(
    const RusticolRuntimeHandle *handle,
    uint32_t *kind
);

/*
 * As rusticol_runtime_evaluate_selected_f64 with helicity_by_point (required)
 * and no other selectors: output receives the full-colour totals and
 * lc_output, from the same companion pass, the leading colour summed over all
 * colour flows at that helicity. lc_output carries every factor output
 * carries, so output / lc_output does not depend on normalisation or member
 * factors; output equals rusticol_runtime_evaluate_selected_f64 bitwise. Both
 * buffers need point_count values and must not overlap. Refused when
 * rusticol_runtime_companion_lc_kind gives 0.
 */
int rusticol_runtime_evaluate_selected_with_lc_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    const uint32_t *helicity_by_point,
    size_t helicity_by_point_count,
    double *output,
    size_t output_capacity,
    double *lc_output,
    size_t lc_output_capacity
);

/*
 * As rusticol_runtime_evaluate_assignments_f64 in mode 0 with helicity_by_point
 * (required), plus the leading colour of each requested row in lc_output (see
 * rusticol_runtime_evaluate_selected_with_lc_f64). Both buffers need
 * assignment_id_count values and must not overlap.
 */
int rusticol_runtime_evaluate_assignments_with_lc_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    const size_t *request_offsets,
    size_t request_offset_count,
    const uint32_t *assignment_ids,
    size_t assignment_id_count,
    const uint32_t *helicity_by_point,
    size_t helicity_by_point_count,
    double *output,
    size_t output_capacity,
    double *lc_output,
    size_t lc_output_capacity
);

/* Number of flavour assignments (0 for processes that are not templates). */
int rusticol_runtime_assignment_count(
    const RusticolRuntimeHandle *handle,
    size_t *count
);

int rusticol_runtime_assignment_process_id(
    const RusticolRuntimeHandle *handle,
    size_t index,
    char *buffer,
    size_t capacity,
    size_t *required
);

/* PDGs in the assignment's own leg order. */
int rusticol_runtime_assignment_pdgs(
    const RusticolRuntimeHandle *handle,
    size_t index,
    int32_t *output,
    size_t capacity,
    size_t *required
);

/* 1 if the assignment is the charge conjugate of the template, else 0. */
int rusticol_runtime_assignment_conjugated(
    const RusticolRuntimeHandle *handle,
    size_t index,
    int *conjugated
);

/* Template slot -> assignment leg. */
int rusticol_runtime_assignment_permutation(
    const RusticolRuntimeHandle *handle,
    size_t index,
    size_t *output,
    size_t capacity,
    size_t *required
);

/*
 * Crossing (runtime capability "rusticol.flavour-union-assignments.v2").
 * crossing is the interned crossing id (0: uncrossed). momentum_signs copies
 * sigma and helicity_signs rho, one per template slot: the member is the
 * template at q[r] = sigma_r * p_member[permutation[r]] with member helicity
 * lambda[permutation[r]] = rho_r * lambda_template[r] (both all +1 when
 * uncrossed). helicity_vector copies helicity helicity_index of the loaded
 * runtime's axis in the assignment's own legs: out[permutation[r]] =
 * rho_r * values[r].
 */
int rusticol_runtime_assignment_crossing(
    const RusticolRuntimeHandle *handle,
    size_t index,
    uint32_t *crossing
);

int rusticol_runtime_assignment_momentum_signs(
    const RusticolRuntimeHandle *handle,
    size_t index,
    int32_t *output,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_assignment_helicity_signs(
    const RusticolRuntimeHandle *handle,
    size_t index,
    int32_t *output,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_assignment_helicity_vector(
    const RusticolRuntimeHandle *handle,
    size_t assignment,
    size_t helicity_index,
    int32_t *output,
    size_t capacity,
    size_t *required
);

/*
 * Pattern relabelling (runtime capability "rusticol.flavour-union-relabelling.v1").
 * pattern_count is 0 unless the template's artifact stores its pattern table;
 * pattern_pairs copies (fundamental, antifundamental) template slots, two values
 * per pair. relabel_assignment returns the id of an assignment relabelled by a
 * template slot symmetry (slot -> slot of the same side and particle): the new id
 * at momenta q equals the old one at q'[r] = q[permutation[r]] (totals; helicity
 * and flow axes relabel accordingly). Ids are interned and stay valid. With
 * "rusticol.flavour-union-relabelling.v2" a crossable slot of a leading-colour
 * template may map to the opposite side with the same all-outgoing flavour (Weyl
 * fermion -pdg, massless vector equal pdg): the result is crossed (moved momenta
 * negated, moved Weyl helicity labels flipped), refused for a conjugated base and
 * on full-colour lanes.
 */
int rusticol_runtime_pattern_count(
    const RusticolRuntimeHandle *handle,
    size_t *count
);

int rusticol_runtime_pattern_pairs(
    const RusticolRuntimeHandle *handle,
    size_t pattern,
    uint32_t *output,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_relabel_assignment(
    RusticolRuntimeHandle *handle,
    uint32_t assignment,
    const size_t *permutation,
    size_t permutation_count,
    uint32_t *relabelled
);

/* Resolved output uses [point][helicity][color]. */
int rusticol_runtime_evaluate_resolved_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    const char *const *helicity_ids,
    size_t helicity_count,
    const char *const *color_ids,
    size_t color_count,
    double *output,
    size_t output_capacity,
    size_t *output_helicity_count,
    size_t *output_color_count
);

/*
 * Squared coupling-order partials of recurrence, compiled and on-the-fly
 * artifacts. The JSON object ("rusticol-amplitude-orders-v1") lists the coupling-order "names", the
 * amplitude "components" (powers per name) and the "squared" orders with
 * their ordered component "pairs". Partials use [point][squared order] in that
 * order, the canonical one of pyAmpliCol's Python API: nonzero (name, power)
 * pairs over the sorted names, compared lexicographically (QCD2QED2, QCD4,
 * QED4). Totals equal rusticol_runtime_evaluate_selected_f64 bitwise.
 */
int rusticol_runtime_coupling_orders_json(
    const RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);

int rusticol_runtime_squared_order_count(
    const RusticolRuntimeHandle *handle,
    size_t *output
);

int rusticol_runtime_evaluate_orders_f64(
    RusticolRuntimeHandle *handle,
    const double *momenta,
    size_t momentum_count,
    size_t point_count,
    const char *const *helicity_ids,
    size_t helicity_count,
    const char *const *color_ids,
    size_t color_count,
    double *totals,
    size_t totals_capacity,
    double *partials,
    size_t partials_capacity
);

int rusticol_runtime_set_model_parameters(
    RusticolRuntimeHandle *handle,
    const char *const *names,
    const double *real,
    const double *imaginary,
    size_t count
);
int rusticol_runtime_set_model_parameter(
    RusticolRuntimeHandle *handle,
    const char *name,
    double real,
    double imaginary
);
/* Read the current value (not its saved default), including derived parameters.
 * Both output pointers must be non-null and writable for one double.
 */
int rusticol_runtime_get_model_parameter(
    const RusticolRuntimeHandle *handle,
    const char *name,
    double *real,
    double *imaginary
);
int rusticol_runtime_set_model_parameters_json(
    RusticolRuntimeHandle *handle,
    const char *path
);

/* Kinematics improvement of later f64 evaluations (additive, ABI version
 * 1 kept): setting is "z-shift" (MadLoop's
 * ImprovePSPoint 2 with MadLoop's fallback to 1, finished by the projection
 * where MadLoop leaves the point inexact; the default), "rescaling"
 * (MadLoop 1), "projection" (the frame-independent minimal-norm projection)
 * or "off". Every entry of this ABI evaluates in binary64, so the variant
 * runs only with the binary64 switch on (binary64 = 1; default 0): each
 * point is then moved onto exact conservation and the external shells in
 * binary64 before it is evaluated, and the records reach
 * rusticol_runtime_take_warnings_json. No licence of any kind is needed.
 */
int rusticol_runtime_set_kinematics_improvement(
    RusticolRuntimeHandle *handle,
    const char *setting
);
int rusticol_runtime_set_kinematics_improvement_binary64(
    RusticolRuntimeHandle *handle,
    int binary64
);
/* Runtime options of a TOML text (its [evaluation] table, the loop SDK's
 * reader, rusticol_virtual_set_options; its other tables and the run card's
 * non-runtime [evaluation] keys are not read): a tree runtime takes
 * kinematics_improvement and kinematics_improvement_binary64, and REFUSES
 * every runtime option of virtual runtimes it names (reduction, arithmetic,
 * poles, threads, [evaluation.stability_checks], ...) with
 * RUSTICOL_STATUS_INVALID_ARGUMENT naming them, as an unknown key or a bad
 * value is: a virtual run card is not accepted here. Checked first; on an
 * error nothing changes (additive, ABI version 1 kept). Not in the
 * tree-only archive (rusticol-config --tree), which has no TOML reader. */
int rusticol_runtime_set_options(
    RusticolRuntimeHandle *handle,
    const char *options_toml
);

int rusticol_runtime_mute_warnings(
    RusticolRuntimeHandle *handle,
    int muted
);
int rusticol_runtime_take_warnings_json(
    RusticolRuntimeHandle *handle,
    char *buffer,
    size_t capacity,
    size_t *required
);

#ifdef __cplusplus
}
#endif

#endif
