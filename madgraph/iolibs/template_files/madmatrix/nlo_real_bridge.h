/* Exception-safe C ABI between generated FKS Fortran and MadMatrix UMAMI. */
#ifndef MG7_NLO_REAL_BRIDGE_H
#define MG7_NLO_REAL_BRIDGE_H 1

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int mg7_nlo_real_initialize(void **context, const char *param_card,
                            const char *library_dir, const char *backend);
int mg7_nlo_real_evaluate(void *context, int real_me_id, size_t event_count,
                          const double *momenta, const double *g_strong,
                          const int32_t *flavour, double *squared_orders);
/* Physical components for the caller's G and e, reconstructed from unit
 * coupling blocks and the local order powers published by the provider.
 * g_extra is the strong coupling at the extra scale of running.py of each
 * event, which a real ME whose couplings use parameters that running.py
 * evolves takes with the physical G (the others ignore it, and it may be
 * NULL for them). */
int mg7_nlo_real_evaluate_ew(void *context, int real_me_id, size_t event_count,
                             const double *momenta, const double *g_strong,
                             const double *g_extra, double g_ew,
                             const int32_t *flavour, double *squared_orders);
/* Number of diagrams of a real ME (0 when its library does not say). */
int mg7_nlo_real_diagram_count(const void *context, int real_me_id);
/* mg7_nlo_real_evaluate_ew, also returning the per-diagram channel weights
 * of each event (UMAMI_OUT_DIAGRAM_AMP2, diagram-major: weight d of event e
 * at diagram_weights[d*event_count + e], diagrams numbered as the real ME's).
 * Returns 2, not 1, when this real ME cannot give them. */
int mg7_nlo_real_evaluate_ew_diagrams(void *context, int real_me_id, size_t event_count,
                                      const double *momenta, const double *g_strong,
                                      const double *g_extra, double g_ew,
                                      const int32_t *flavour, double *squared_orders,
                                      double *diagram_weights);
/* The constants of the evolution of the parameters that running.py evolves,
 * which the real MEs that use them need before their first evaluation: the
 * number of flavours of beta0, and the strong coupling g0 at the scale of
 * each param_card block of MG7_NLO_RUNNING_BLOCKS, in its order
 * (nlo_real_bridge_config.h). */
int mg7_nlo_real_set_running(void *context, double flavours, int block_count,
                             const double *g0);
/* Optional validation callbacks observe the actual packed inputs at dispatch
 * and the physical components before they are mapped back into FKS slots. */
typedef void (*mg7_trace_input_fn)(size_t, int, int, const double *, const double *, double, const int32_t *);
typedef void (*mg7_trace_output_fn)(size_t, int, const double *);
void mg7_nlo_real_set_trace(void *context, mg7_trace_input_fn input, mg7_trace_output_fn output);
int mg7_nlo_real_finalize(void **context);
const char *mg7_nlo_real_last_error(void *context);

#ifdef __cplusplus
}
#endif
#endif
