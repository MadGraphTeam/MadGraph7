---
title: "Configuration contract"
nav_order: 2
parent: Development
---
<!-- SPDX-License-Identifier: 0BSD -->
# Configuration Contract

TOML schema version 1 and the Python configuration dataclasses share one field
registry. Unknown fields are errors. Paths are resolved relative to the card.

Precedence is defaults, card, dedicated CLI flags, repeatable `--set`
overrides in order, then recorded license/resource clamping.

## Top Level

- `schema_version: int = 1`
- `action: generate | evaluate | benchmark | inspect | model-inspect |
  model-compile | model-processes | group-processes | check`

## Model

- `source: str = "built-in-sm"`
- `restriction: str | null`
- `simplify: bool = true`
- `cache: bool = true`
- `cache_dir: path | null`
- `loop_preparation_cache: bool = true` (persistent cache of one-loop
  request-model preparations)

## Process

- `entries: list[{ expression: str, name: str | null }]`
- `multiparticles: table[str, list[str]] = {}`
- `flavor_scheme: int = 5`
- `max_quark_lines: int | null`
- `coupling_order_policy: minimal | explicit = minimal`
- `max_coupling_orders: table[str, int] = {}`
- `squared_coupling_orders: list[str] = []` (one-loop requests: the
  squared-order sectors to serve, e.g. `["QCD^2<=4"]`)
- `max_color_sectors: int | null`
- `reference_color_order: list[int] = []`
- `selected_color_sector_ids: list[int] = []`
- `selected_source_helicities: table[str, int] = {}`
- `flavor_blind: bool = false`
- `flavor_blind_strict: bool = false`
- `flavor_unions: bool = false` (requires `flavor_blind_strict`, LC or full colour,
  the recurrence execution mode and, for LC, the topology-replay layout; in
  development). MadGraph7 turns it on for its `[amplicol]` outputs (option
  `amplicol_flavor_unions`).
- `flavor_union_crossing: bool = false` (requires `flavor_unions` and
  `color.accuracy = "lc"`, or `"full"` with `generation.selector_only_full_colour`
  or `generation.pattern_resolved_companion`, and refuses selected source
  helicities and colour sectors; in development). Unions of quark and gluon
  processes are keyed by all-outgoing content, so one template serves every
  crossing (process-groups schema 2). Full-colour crossed members run on the
  template's pattern-resolved companion, which requires the runtime capability
  `rusticol.recurrence-companion-crossing.v1`. At its default the key is omitted
  from serialized configs, so existing config TOML bytes are unchanged. MadGraph7
  turns it on with the option `amplicol_flavor_union_crossing` (on by default):
  for its leading-colour artifact, and for its full-colour one whenever
  `amplicol_selector_only_full_colour` is on (also the default).
- `consider_charge_conjugation: bool = true`
- `only_unit_multiplier: bool = false`
- `analyze_process_groups: none | numerical = none`
- `loop_coupling_orders: list[str] | null` (a one-loop request: the corrected
  coupling orders, e.g. `["QCD"]`)
- `loop_induced: auto | skip | only | include = auto` (routing of processes
  without a Born amplitude; `include` serves both kinds of a mixed request)

Model defaults and this explicit table are merged by name. Every model supplies
`all` for its declaration-ordered valid physical external states; an explicit
`all` entry overrides it. Broad products such as `p p > all all` may expand
combinatorially.

The explicit color-sector, reference-order, and source-helicity controls are
developer-facing generation constraints. Ordinary users should leave them at
their defaults and use the runtime selectors below.

The five process-group fields decide what `process-groups.json` records:
`flavor_blind` generates one representative per flavour-relabelling class and
records the others as unverified members; `flavor_blind_strict` implies it but
routes only members whose relabelling is a symmetry of the allowed vertices; `analyze_process_groups = "numerical"`
merges generated processes whose matrix elements agree numerically up to a
rational factor, restricted to factor 1 by `only_unit_multiplier`.
`consider_charge_conjugation` also admits charge-conjugate relations in both
cases. The `group-processes` action reads `evaluation.artifact` and these
fields; its CLI defaults `analyze_process_groups` to `numerical`.

## Loop

One-loop generation settings (used only with `process.loop_coupling_orders`):

- `r2_strategy: auto | model | direct = auto`
- `reduction: auto | ninjars | tirust = auto` (the generation default recorded
  in the artifact; `auto` = TIRust for loop-induced, NinjaRS for
  Born-interfered processes)
- `external_widths: model | zero = model` (`zero` fixes the width of every
  external particle to zero)
- `external_photons: final | all | none | list[int] = final`
- `alpha_s_parameter: str | null`, `alpha0_conversion_parameter: str =
  "eCoup_DGmua0_UV_EW"`, `alpha0_inverse_parameter: str | null`
- `loop.model.*` (`loop_coupling_orders`, `uv_complete`, `model_r2_complete`,
  `scheme.{dimensional_regularization, external_states, gamma5,
  renormalization, mass_scheme, finite_restoration, model_convention}`): the
  model's loop declaration, all null by default (read from the model)
- `loop.preparation.{compatibility: str | null, covariant_multiplets:
  table[str, list[int]] = {}, fixed_parameters: table[str, exact scalar] =
  {}}` (an explicit whole override; without it the model's own preparation)

## Color

- `accuracy: lc | nlc | full | strict-lc | strict-nlc | null` (null: `lc` for
  tree requests, `full` for one-loop requests; `strict-*` are tree only)
- `contraction: auto | direct | symmetric-group-fft = auto`
- `fft_basis: trace | adjoint = adjoint`
- `lc_flow_layout: topology-replay | all-flow-union = topology-replay`
- `adjoint_dense_max_gluons: int >= 0 = 12` (tuning: automatic DDM basis bound)
- `graded: bool = false` (tree requests: the squared amplitude split by power
  of `N_c`)
- `fused_selector_max_sectors: int >= 0 | null = 128` (tuning: all-colour
  helicity-selector lane bound; null builds it for any sector count)

LC generation always includes complete physical flow coverage. Runtime flow
selectors are configured under `evaluation` or `benchmark`; internal sector,
topology, replay, and reference-order IDs are not configurable.

`symmetric-group-fft` is an exact contracted-colour reducer for NLC/full
recurrence, on-the-fly and one-loop execution. It is rejected for LC, compiled,
and eager execution when explicitly requested. The default `auto` tries FFT in the
supported lanes, falling back to direct for unsupported process plans; LC,
compiled/eager, and correlated generation use direct contraction and trace
basis. Explicit `direct` opts out and ignores `fft_basis`.

`fft_basis = "adjoint"` requests adaptive exact-basis selection with
`contraction = "auto"` or `"symmetric-group-fft"`. Certified Yang–Mills trees and
certified single-insertion scalar HEFT (`HIG = 1`) use two-anchor DDM; quark processes
retain fundamental chains or their products, and uncertified adjoint domains
retain trace tensors. Singlet domains have one trivial tensor. This does not
add a JO primitive decomposition or assume identities for arbitrary models.
Forced adjoint FFT remains unsupported for correlated generation.

For `n` gluons, DDM retains `(n-2)!` ordered amplitudes instead of `(n-1)!`;
its two-adjoint endpoint case is the single delta tensor. Saved
`fft_basis_selection` contains `requested`, `actual_basis`, `name`, `reason`,
`permutation_degree`, and `tensor_count`. `actual_basis` selects the metric
implementation (`trace` or `adjoint`); `name` distinguishes DDM, fundamental
chains/products, singlets, and trace tensors. Counts exclude open-line
traversal aliases and do not assert linear independence at fixed `Nc`.

The CLI `--fft {trace,adjoint}` sets both contraction and basis request without
changing accuracy. Explicit FFT requests retain unsupported-plan errors;
`--color-contraction symmetric-group-fft` uses adjoint by default.
`ColorFFTBasis` and `ColorConfig` are public Python exports. Examples
select the adaptive adjoint option explicitly without implying that every
process has a smaller basis or faster runtime.

## Generation

- `output: path | null`
- `mode: error | append | replace = error`
- `workers: auto | int = auto`
- `emit_api_bundle: bool = true`
- `selector_only_full_colour: bool = false` (NLC/full recurrence: generate
  each eligible process with its helicity-selector companion only, without the
  main contracted-colour schedule. Such processes evaluate one helicity per
  point (`helicities=[h]` or `helicity_by_point`); helicity sums, resolved
  output, colour selectors and multi-order partials are refused. Requires
  `evaluator.execution_mode = "recurrence"` and
  `generation.relation_discovery.mode = "off"`; ignored for LC. Full-colour
  flavour-union templates get a pattern-resolved companion and are selector-only
  too; with `process.flavor_union_crossing` their crossed members run on that
  companion. MadGraph7 turns it on for its
  full-colour artifact with the option `amplicol_selector_only_full_colour`, on
  by default.)
- `pattern_resolved_companion: bool = false` (full-colour flavour-union
  templates also get a pattern-resolved helicity-selector companion beside the
  main schedule; union members evaluated one helicity per point use it. Implied
  for union templates by `selector_only_full_colour`.)
- `particle_veto: list[str] = []`, `allow_anomalous_veto: bool = false`
  (particles kept out of one-loop loops)
- `loop_induced_probes: bool = false`, `allow_failed_probes: bool = false`
  (generation-time finiteness / Ward / Goldstone probes of loop-induced
  processes; `pyamplicol check` runs them on demand)
- `helicity_filter_failure_probability: float = 1e-12`
- `loop_induced_folding: bool = true`

### Generation Validation

- `enabled: bool = true`
- `samples: int = 2`
- `seed: int = 12345`
- `relative_tolerance: float = 1e-12`
- `absolute_tolerance: float = 1e-300`
- `post_build_validation: bool = false`
- `max_resolved_components: int >= 1 | null = 1000000` (compiled post-build
  validation checks every component up to it, one helicity/flow slice above;
  null checks every component)

### Relation Discovery

- `mode: off | diagnostic | certified-reuse = off`
- `precision_digits: int >= 80 = 96`
- `probe_count: int >= 2 = 4`
- `verification_probe_count: int >= 2 = 4`
- `relative_tolerance: float >= 0 = 1e-70`
- `absolute_tolerance: float >= 0 = 1e-80`
- `seed: int >= 0 = 1348026701`

Candidate and independent verification probes are bounded and deterministic.
Artifact writing always validates the schema, declared payloads, references,
and digests. Optional post-build validation additionally re-opens the completed
artifact and compares native binary64 optimized and resolved evaluation. It is
off by default because that second runtime pass does not alter the artifact and
can be disproportionately expensive for large resolved axes; enable it with
`--post-build-validation` when an immediate runtime smoke is wanted. Its
configured samples are independent of the 96-digit relation-discovery
certification probes below.
Exact binary64 term-vector or `ExactComplexRational` schedule proofs remain the
preferred promotion path. When no exact structural proof exists,
`certified-reuse` may apply equal, opposite, or zero-current reuse only after
the independent current-value probes pass both configured tolerances and the
complete certification input and mapping are persisted for replay. One warning
is emitted per generated artifact when such proof-less mappings are applied.
Malformed, non-finite, unstable, or stale evidence fails closed.

The feature is off by default: its high-precision probes evaluate the complete
current schedule several times at generation time, which dominates the build at
high multiplicity. `mode = "certified-reuse"`—or the public
`--numerical-current-reuse` flag—enables it for LC, NLC, and full colour, for
compiled, eager, and recurrence generation using built-in or prepared
external/UFO models, to search for additional equal, opposite, or zero-current
reuse. The compact on-the-fly source projection does not run this configurable
relation-discovery pass. `mode = "off"`—or `--no-numerical-current-reuse`—
restates the default and never changes numerical results. Direct vertex-kernel
equivalence remains model-certificate-owned.

## Evaluator

- `backend: jit | asm | cpp = jit`
- `execution_mode: auto | compiled | eager | recurrence | on-the-fly |
  loop_recurrence = auto` (`auto` resolves to `loop_recurrence` for a one-loop
  request, `compiled` for strict or graded tree colour, and `recurrence`
  otherwise; `loop_recurrence` is accepted for one-loop requests only)
- `batch_size: int = 128`
- `output_chunk_size: int | null = 512`
- Stage-local parameter layout is mandatory and is not a public toggle.

### Eager Execution

- `point_tile_size: int = 1024`
- `workspace_mib: int = 256` (soft batching target)

Eager mode requires a prepared model bundle before DAG construction. The
`built-in-sm` and `built-in-sm-heft` sources resolve automatically to their
wheel-owned portable JIT O2 packs; other models and built-in C++/ASM execution require
an explicit prepared path. The prepared pack is
authoritative for backend and code-shaping optimization settings. The runtime
may reduce `point_tile_size` to approach the workspace target, but never
increases it. The target does not reject a process whose minimum workspace
is larger: at least one point is always allowed, with sufficient allocation.

`.pyAmplicol-model.json` IR is architecture-independent. SymJIT application
storage-v4 prepared packs use optimization level 2 and are portable across the
supported `x86_64` and `aarch64` targets. Loading rebuilds executable code for
the receiving CPU. Prepared-pack compilation forces O2 and records any
requested-to-effective adjustment. C++ and ASM prepared packs remain
target-native.

### Recurrence Execution

- `point_tile_size: int = 1024`
- `workspace_mib: int = 256` (soft batching target)

Recurrence is the default for ordinary tree requests. The runtime may reduce `point_tile_size` to
approach the recurrence workspace target, but never increases it. Like eager
execution, it allocates at least the workspace needed for one point, even when
that exceeds the target. A strict total-memory limit belongs to an external
watchdog, not to the generated process. Recurrence JIT
kernels use the same portable prepared O2 contract as eager execution. A
missing prepared pack fails closed; configuration resolution never falls back
to compiled execution. Cards that require process-local compiled DAGs must set
`execution_mode = "compiled"` explicitly.

### On-The-Fly Execution

On-the-fly execution requires a prepared model bundle and native `f64`
precision. It stores a compact process seed and constructs recurrence schedules
for the requested selector instead of materializing a process layout. LC does
not materialize topology replay or all-flow union: static inspection exposes
the physical helicity/color-flow census and the runtime supplies both selector
families. NLC and full colour expose one contracted component, accept helicity
selectors, and reject LC-flow selectors.

`evaluator.optimization.cores` resolves to a positive requested
query-construction thread count for this mode. It is not a numerical-runtime
thread guarantee. LC numerical execution sizes its warmed family to the
requested batch capacity. Contracted NLC/full execution applies the
authenticated recurrence point tile. There is no on-the-fly-specific tile or
workspace configuration section.

### Evaluator Optimization

- `horner_iterations: int = 10`
- `cpe_iterations: int | null = null`
- `cores: auto | int = auto`
- `max_horner_variables: int = 1000`
- `max_common_pair_cache_entries: int = 5000000`
- `max_common_pair_distance: int = 1000`
- `collect_factors: auto | bool = auto`

For on-the-fly execution, only `cores` has a mode-specific runtime meaning;
the prepared kernel pack remains authoritative for code-shaping optimization.

### JIT

- `optimization_level: 0 | 1 | 2 | 3 = 2`
- `compress: AutoBool = "auto"` (compiled JIT O2 resolves to `true`; all other
  modes/levels resolve to `false`; explicit booleans override the default)

JIT artifacts embed direct SymJIT applications. The defaults above apply to
process-local compiled DAG evaluators. Prepared JIT kernel packs used by eager,
recurrence, and on-the-fly execution force optimization level 2 to preserve
their cross-architecture storage contract.

Compression can reduce generated code size but add runtime overhead. Auto
selection remains in requested configuration; effective configuration records
the resolved boolean. Explicit settings remain authoritative for newly
compiled kernels; existing prepared packs retain their recorded setting.

### C++

- `optimization: str = "O3"`
- `compiler: str | null`
- `native_arch: bool = false`
- `extra_flags: list[str] = []`

Portable C++ generation is the default. Setting `native_arch = true` opts into
host-native code and records Rusticol's canonical, sorted runtime CPU-feature set
as an artifact requirement. Loaders reject that artifact before reading evaluator
state on a target without every declared feature. Additional flags are restricted
to the documented non-ISA allowlist; arbitrary `-march`, `-mcpu`, `-m*`, or target
flags are rejected because they could introduce unrecorded requirements.
Schema-v3 evaluator payload portability is currently defined for macOS arm64,
macOS x86_64, and glibc Linux x86_64. Other targets are rejected explicitly.

## Evaluation

- `artifact: path | null`
- `process: str | null`
- `precision: int | null` (decimal digits; null: the arithmetic's default, 16 in
  binary64 and 500 in arbitrary precision of a one-loop artifact)
- `arithmetic: double | double-double | arbitrary | null`
- `resolved: bool = false`
- `orders: bool = false`
- `helicity_ids: list[str] = []`
- `color_flow_ids: list[str] = []`
- `model_parameters: path | null`
- `momenta: path | null`
- `phase_space.{points: int = 2, seed: int = 1, sqrt_s: float | null,
  pt_min: float | null, delta_r_min: float | null, cut_attempts: int | null}`
  (the flat points drawn without a momenta file; null `sqrt_s`: the
  generation's convention on the bound masses)

One-loop evaluation settings:

- `mu_r2: str | null`, `mu_r2_file: path | null`
- `correlated_requests: path | null`
- `on_failure: best-effort | return | raise | null = null` (null: the
  default, `best-effort`)
- `poles: all | none | uv | ir = all` (loop-induced: `all` or `none`)
- `reduction: auto | ninjars | tirust | null` (null: the artifact's)
- `reduction_target: float | null` (the relative target accuracy per point that
  TIRust's acceptance and NinjaRS's cancellation rescue follow; null = 1e-5)
- `reduction_unchecked: bool = false` (timing mode without the backends'
  acceptance checks; no accuracy certificate)
- `lane_rescue: bool = true` (a refused reduction lane reduced again in a
  higher carrier, checked and unchecked mode; false: it fails its point)
- `threads: int >= 1 | null` (the native threads of the runtime's load and
  evaluations, clamped to the cores the process may use; null:
  `RAYON_NUM_THREADS`, else every core)
- `kinematics_improvement: z-shift | rescaling | projection | off | null`
  (null = `z-shift`: MadLoop's default chain, finished by the projection when
  the produced point is inexact)
- `kinematics_improvement_binary64: bool | null` (null = false: binary64 inputs
  are not improved)
- `stability_checks.{rotations: list[str] = [], rotation_count: int = 0,
  reduction_direction: bool = false, rescaled: bool = false,
  floor_weight: float | null}` (off by default; the recommended checks are
  one rotation with the reduction-direction and rescaled checks;
  `floor_weight` weighs a loop-induced estimate's first-order floor term,
  null = the process's default by its highest-point loop: 1 up to pentagons,
  2^-6 for hexagons, 2^-12 from heptagons; 1 the calibrated coverage)
- `stability.{higher, relative_tolerance, absolute_tolerance,
  verify_successful}`: removed with the legacy loop engine; a non-default
  value is refused

## Check

Settings of the `check` action (`pyamplicol check`):

- `points: int = 3`, `seed: int | null`
- `precision: auto | double | double-double = auto`
- `model: str | null` (the model source of a UFO-directory artifact)
- `sqrt_s: float | null`, `arbitrary_digits: int | null`
- `tolerance: float | null` (K of every check row and generation-time probe:
  a row passes iff R < K P; null takes `evaluation.reduction_target`)

## Benchmark

- `target_runtime: float = 10.0`
- `batch_size: int = 128`
- `precision: int = 16`
- `warmup_runs: int = 2`
- `minimum_samples: int = 5`
- `helicity_ids: list[str] = []`
- `color_flow_ids: list[str] = []`

One-loop profiling settings:

- `runtime: bool = false`, `stability: bool = false` (neither: the runtime
  tables only)
- `stability_points: int = 1000`, `n_core: int = 10` (defaults of the typed
  configuration; unset in a card and on the command line, the stability run
  takes as many points as its time budget affords)
- `ground_truth: str = "double-double"`,
  `measured_precisions: list[str] = ["binary64"]`
- `checked: bool = false`, `runtime_threads: int = 1`
- `all_backends: bool | null`, `completion_time: float | null` (seconds),
  `samples_output: path | null`

For LC profiling, empty benchmark selector lists resolve at runtime to the
generated layout's optimized workload: one physical flow and the helicity sum
for `topology-replay`, or all physical flows and one computed helicity for
`all-flow-union`. Explicit subsets and selected-axis lists are preserved; a
complete summed-axis list is normalized to equivalent omission. A valid
non-hot shape emits at most one pre-loop warning per loaded process. Evaluation
selector defaults remain the complete matrix element.

## Output And Symbolica

- `output.format: human | json = human` for typed API/config provenance. The
  public CLI normalizes this to human tables unless `--json` is explicitly
  present.
- `output.color: auto | always | never = auto`
- `output.progress: auto | tty | log | off = auto`
- `output.log_level: debug | info | warning | error = warning`
- `symbolica.suggest_license: bool = true`
