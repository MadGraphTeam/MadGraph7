---
title: Run card
parent: Reference
nav_order: 1
description: "Every field of a pyAmpliCol run card, table by table: its type, its default, what it sets and the command-line option that sets it."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Run card

A run card is a TOML file that holds the settings of one pyAmpliCol command;
this page lists every field, table by table, with its type, its default, its
meaning and the command-line option that sets it.

1. TOC
{:toc}

## Minimal generation card

```toml
schema_version = 1
action = "generate"

[model]
source = "built-in-sm"

[process]
entries = [{ expression = "d d~ > z g", name = "dd_zg" }]

[color]
accuracy = "lc"

[generation]
output = "artifacts/dd_zg"
```

Run the card on its own; its `action` names the command:

```sh
pyamplicol run.toml
```

The same generation without a card:

```sh
pyamplicol generate "d d~ > z g" artifacts/dd_zg --model built-in-sm --color-accuracy lc
```

A field you leave out takes the default listed below. To start from a card
that holds every field with a comment on each, write the template:

```sh
pyamplicol config template run.toml
```

The same file is shipped as
[`examples/all_options.toml`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/all_options.toml).
It is a list of fields, not a recommended run.

## Configuration precedence

pyAmpliCol resolves every field in this order; a later step overrides an
earlier one:

1. the defaults on this page;
2. the run card, given alone or with `--card`;
3. the dedicated command-line options, such as `--workers 2`;
4. the `--set FIELD=VALUE` overrides, from left to right;
5. the settings written into a process in MadGraph syntax: `[QCD]` sets
   `process.loop_coupling_orders`, `[noborn=QCD]` also
   `process.loop_induced = "only"`, `QCD^2<=4` sets
   `process.squared_coupling_orders`, `QED=2` sets
   `process.max_coupling_orders` and `/ z` sets `generation.particle_veto`.
   A field set in steps 2 to 4 must agree with them, or the request is
   refused;
6. the adjustments a command makes to what it can serve: `"auto"` values
   resolved for the request, fewer generation resources in Symbolica's
   restricted mode.

An override names the field by its dotted path and gives a TOML value; quote
a string that holds spaces:

```sh
pyamplicol generate --card run.toml --set generation.workers=2 --set generation.mode=replace
```

`config resolve` prints the requested and the effective configuration
without running anything; it takes `--set` and `--json`:

```sh
pyamplicol config resolve run.toml --json
```

A generated artifact (the generated process directory) records both, in
`config/requested.toml` and `config/effective.toml`. An unknown field is
refused, with the nearest field name when one is close:

```text
error: unknown configuration field 'evaluation.redution'; did you mean 'evaluation.reduction'?
```

## Paths

A relative path in a run card is read from the directory of the card. When a
command also has a card, the relative paths of its command-line options and
`--set` overrides are read from the card's directory too; without a card,
from the current directory. A card and the files it names can therefore move
together.

The path fields are `model.source` (when it is a path), `model.cache_dir`,
`generation.output`, `evaluation.artifact`, `evaluation.momenta`,
`evaluation.model_parameters`, `evaluation.mu_r2_file`,
`evaluation.correlated_requests`, `benchmark.samples_output` and
`check.model`.

## Top-level fields

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `action` | string | required | The command the card runs (table below). With `pyamplicol COMMAND --card run.toml` the command sets it. | the command |
| `schema_version` | integer | `1` | The configuration schema; `1` is the only value. | – |

| `action` | Command |
|---|---|
| `"generate"` | `pyamplicol generate` |
| `"evaluate"` | `pyamplicol evaluate` |
| `"benchmark"` | `pyamplicol profile` |
| `"check"` | `pyamplicol check` |
| `"inspect"` | `pyamplicol inspect` |
| `"group-processes"` | `pyamplicol group-processes` |
| `"model-inspect"`, `"model-compile"`, `"model-processes"` | `pyamplicol model inspect`, `model compile`, `model processes` |

The options of each command are listed in
[Command-line options](../reference/command-line.md). Every field below can
also be set with `--set` on every command that reads a card; the column
"Option" names the dedicated option, and "–" means the card or `--set` only.

## Model

Table `[model]`: which model to load and how to cache it. The choice of a
model, restrictions and caches are explained in [Models](models.md).

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `source` | string | `"built-in-sm"` | The model: `"built-in-sm"`, `"built-in-sm-heft"`, the name of a shipped UFO model (`"loop_sm"`), or the path of a UFO directory, a JSON model or a compiled model. A bare name selects the shipped model when no such path exists next to the card. | `--model` |
| `restriction` | string | none | The restriction card of the model, by name as in MadGraph (`"no_widths"`). Unset: the model's default restriction, when it has one. | `--restriction` |
| `simplify` | boolean | `true` | Turn the parameters that are zero on the restriction card into constants, and drop the couplings that vanish there. | `--simplify`, `--no-simplify` |
| `cache` | boolean | `true` | Reuse compiled models from the model cache. | `--model-cache`, `--no-model-cache` |
| `cache_dir` | path | none | The model cache. Unset: `$PYAMPLICOL_CACHE_DIR/models`, else the `models` directory of the per-user cache. | `--model-cache-dir` |
| `loop_preparation_cache` | boolean | `true` | Reuse the prepared models of one-loop requests, kept in the `loop-preparations` directory of the model cache. Off also when `cache` is off or `PYAMPLICOL_LOOP_PREPARATION_CACHE` is false. | `--loop-preparation-cache`, `--no-loop-preparation-cache` |

UFO models execute Python code when they are loaded: use only models you
trust.

## Processes and multiparticles

Table `[process]`: the processes to generate and the limits on their
coupling orders. The request syntax is explained in [Processes](processes.md),
process groups in [Process grouping](process-grouping.md).

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `entries` | list of tables | empty | The process requests, each `{ expression = "p p > z j j", name = "zjj" }`. The name is optional; it starts with a letter and holds letters, digits, `.`, `_` and `-`. | positional `PROCESS`, `--process` for more, `--name` |
| `multiparticles` | table of lists | the model's | Labels for sets of particles, `p = ["d", "d~", "g"]`, added to those of the model. Every model defines `all`, its propagating physical states; an `all` of yours replaces it. | `--multiparticle NAME=A,B,...` |
| `flavor_scheme` | integer | `5` | Number of active quark flavors. | `--flavor-scheme` |
| `max_quark_lines` | integer | none | Largest number of quark lines of a generated process. | `--max-quark-lines` |
| `coupling_order_policy` | string | `"minimal"` | `"minimal"`: the lowest coupling orders, by the model's coupling hierarchy; `"explicit"`: every order within `max_coupling_orders`. | `--coupling-order-policy` |
| `max_coupling_orders` | table of integers | empty | Upper limits by coupling order, `{ QCD = 2, QED = 1 }`, with the model's order names. | `--max-coupling-order NAME=N`; syntax `QED=2` |
| `loop_coupling_orders` | list of strings | none | The one-loop corrections, `["QCD"]` or `["QCD", "QED"]`. Set, the request is a one-loop request. | `--loop-coupling-order` (repeat); syntax `[QCD]` |
| `loop_induced` | string | `"auto"` | How one-loop processes without a tree-level amplitude are served: `"auto"`, `"skip"`, `"only"`, `"include"` (table below). | `--loop-induced`; syntax `[noborn=QCD]` |
| `squared_coupling_orders` | list of strings | empty: every sector | The squared-coupling-order sectors a one-loop request serves, as MadGraph constraints: `"QCD^2<=4"`, also with `==`, `<`, `>`, `>=`. | syntax `QCD^2<=4` |
| `flavor_blind` | boolean | `false` | Generate one representative per class of processes related by a flavor relabeling, and record the others as its members, assumed equal. | `--flavor-blind` |
| `consider_charge_conjugation` | boolean | `true` | Also relate processes by charge conjugation, for `flavor_blind` and numerical grouping. Tree-level requests only. | `--consider-charge-conjugation`, `--no-consider-charge-conjugation` |
| `only_unit_multiplier` | boolean | `false` | Accept only numerical relations with factor 1. | `--only-unit-multiplier` |
| `analyze_process_groups` | string | `"none"` | `"numerical"`: after generation, compare the processes at random points and record equal matrix elements up to a rational factor in `process-groups.json`. | `--analyze-process-groups` |
| `max_color_sectors` | integer | none | Developer setting: cap on the generated color sectors. | – |
| `reference_color_order` | list of integers | empty | Developer setting: the external-leg order of a reference leading-color sector, which is listed first. It orders and selects nothing. | – |
| `selected_color_sector_ids` | list of integers | empty: all | Developer setting: keep only these leading-color sectors at generation. | – |
| `selected_source_helicities` | table of integers | empty | Developer setting: fix helicities at generation, keyed by one-based leg, `{ "1" = -1, "5" = 1 }`. | – |

The last four fields select at generation; the shipped template marks them
as developer settings. Selections at evaluation are the
`evaluation.helicity_ids` and `evaluation.color_flow_ids` below.

The values of `loop_induced`:

| Value | Served |
|---|---|
| `"auto"` | A request none of whose processes has a tree-level amplitude is served loop-induced. In a mixed request (`p p > z z`) the processes without one (`g g > z z`) are skipped, with a typed record. |
| `"skip"` | Nothing loop-induced; a request that is loop-induced only is refused (`loop-induced`). |
| `"only"` | Only the processes without a tree-level amplitude; the others are skipped (`born-in-loop-induced-mode`). |
| `"include"` | Both kinds, each process its own contribution; the two are never summed. |

## Color

Table `[color]`: the color accuracy of the artifact and how color is
contracted. How to choose is explained in [Color](color.md); the accuracies
are defined in
[Correlation and color conventions](../reference/correlation-conventions.md#color-accuracy).

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `accuracy` | string | `"lc"` for a tree-level request, `"full"` for a one-loop request | `"lc"`, `"nlc"`, `"full"`, `"strict-lc"` or `"strict-nlc"`. One-loop requests refuse the strict accuracies. | `--color-accuracy` |
| `contraction` | string | `"auto"` | How NLC and full color are contracted: `"auto"` (FFT contraction where a plan supports it, direct otherwise), `"direct"`, or `"symmetric-group-fft"` (FFT contraction, refused where it is not served). | `--color-contraction`; `--fft` forces FFT |
| `fft_basis` | string | `"adjoint"` | The basis of FFT contraction: `"adjoint"` (an exact basis chosen per process) or `"trace"`. Ignored by direct contraction. | `--fft adjoint`, `--fft trace` |
| `lc_flow_layout` | string | `"topology-replay"` | The layout of a leading-color artifact: `"topology-replay"` (suited to one flow with a helicity sum) or `"all-flow-union"` (all flows, one helicity). | `--lc-flow-layout` |
| `graded` | boolean | `false` | Report tree-level values split by power of $$N_c$$, every degree. The strict accuracies imply it. Tree-level requests in compiled mode only. | `--color-graded` |
| `adjoint_dense_max_gluons` | integer | `12` | Tuning: the automatic tree basis prefers the DDM basis up to this many adjoint labels and the trace basis above. | – |
| `fused_selector_max_sectors` | integer or none | `128` | Tuning: an auxiliary all-color lane for helicity selection at run time is built up to this many color sectors; none: always. | – |

Leading color and the compiled and eager modes use direct contraction with
the trace basis, whatever these fields say. FFT contraction needs NLC or full
color with the recurrence or on-the-fly mode, or a one-loop request. Forced
FFT contraction does not combine with correlations.

## Generation

Table `[generation]`: where and how an artifact is written, and the
generation options of one-loop requests.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `output` | path | none | The artifact to write. | positional `OUTPUT` |
| `mode` | string | `"error"` | What happens when `output` exists: `"error"` refuses, `"replace"` replaces it atomically, `"append"` adds to a compatible artifact. | `--mode`; `--force` sets `"replace"` |
| `workers` | `"auto"` or integer | `"auto"` | Processes generated in parallel, at most one per process. `"auto"`: one per core. | `--workers` |
| `emit_api_bundle` | boolean | `true` | Write the Python, Rust, C, C++, Fortran and UMAMI interface bundle into the artifact. One-loop artifacts carry none. | `--emit-api-bundle`, `--no-emit-api-bundle` |
| `particle_veto` | list of strings | empty | One loop: remove these particles, with their antiparticles, from every vertex of the Born, the loops and the counterterms. | `--particle-veto` (repeat); syntax `/ t` |
| `allow_anomalous_veto` | boolean | `false` | One loop: accept a `particle_veto` that keeps Levi-Civita counterterms from cancelling, which is refused otherwise. | `--allow-anomalous-veto`, `--no-allow-anomalous-veto` |
| `loop_induced_probes` | boolean | `false` | Loop-induced processes: run the finiteness, Ward and Goldstone probes at generation; a failed probe refuses the process. | `--loop-induced-probes`, `--no-loop-induced-probes` |
| `allow_failed_probes` | boolean | `false` | Loop-induced processes: store a process whose probe failed, with the failure recorded. Acts only with `loop_induced_probes`. | `--allow-failed-probes`, `--no-allow-failed-probes` |
| `helicity_filter_failure_probability` | number | `1e-12` | Loop-induced processes: the stated failure probability of the exact test that drops vanishing helicity rows and folds proportional loop chains. `0` turns both off. | – |
| `loop_induced_folding` | boolean | `true` | Loop-induced processes: evaluate loop chains with exactly proportional numerators once. Values change at the level of rounding only. | `--loop-induced-folding`, `--no-loop-induced-folding` |

What the one-loop options do and when to use them is explained in
[One-loop matrix elements](one-loop.md).

### Generation validation

Table `[generation.validation]`: the numerical checks of the generated
evaluators. Structural checks of the artifact always run.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `enabled` | boolean | `true` | Check the generated evaluators at random points before the artifact is written. | `--validation`, `--no-validation` |
| `samples` | integer | `2` | Number of validation points. | `--validation-samples` |
| `seed` | integer | `12345` | Seed of the validation points. | `--validation-seed` |
| `relative_tolerance` | number | `1e-12` | Relative tolerance of the checks. | `--relative-tolerance` |
| `absolute_tolerance` | number | `1e-300` | Absolute tolerance of the checks. | `--absolute-tolerance` |
| `post_build_validation` | boolean | `false` | Reopen the written artifact and evaluate it again. Its cost can dominate a large generation; a multi-process one-loop generation then keeps every process in memory until the end. | `--post-build-validation`, `--no-post-build-validation` |
| `max_resolved_components` | integer or none | `1000000` | In compiled post-build validation, the resolved components checked one by one; above this count one helicity or flow slice is checked. None: every component. | – |

### Numerical current reuse

Table `[generation.relation_discovery]`: a search for currents that are
equal, opposite or zero, which generation can then compute once. It is off
by default because its high-precision probes cost generation time. It applies
to the recurrence, compiled and eager modes; correlated generation turns it
off.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `mode` | string | `"off"` | `"off"`; `"diagnostic"` records candidate relations and changes nothing; `"certified-reuse"` applies a relation after an independent verification, and warns once when one has numerical evidence only. | `--numerical-current-reuse` (`"certified-reuse"`), `--no-numerical-current-reuse` (`"off"`) |
| `precision_digits` | integer | `96` | Decimal digits of the probes, at least 80. | – |
| `probe_count` | integer | `4` | Candidate points, at least 2. | – |
| `verification_probe_count` | integer | `4` | Independent verification points, at least 2. | – |
| `relative_tolerance` | number | `1e-70` | Relative tolerance of the verification. | – |
| `absolute_tolerance` | number | `1e-80` | Absolute tolerance of the verification. | – |
| `seed` | integer | `1348026701` | Seed of the probes. | – |

## Execution mode and evaluator backend

Table `[evaluator]` and its subtables: what generation stores and how the
evaluators are built. The choice of execution mode and backend is explained
in [Execution modes and backends](generation-modes-and-evaluators.md);
portability across machines in
[Process artifacts and portability](artifacts-and-portability.md).

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `backend` | string | `"jit"` | The evaluator backend: `"jit"` (SymJIT), `"asm"` (Symbolica's assembly evaluator) or `"cpp"` (generated C++). Assembly and C++ artifacts are tied to the CPU type that generated them. | `--backend` |
| `execution_mode` | string | `"auto"` | `"recurrence"`, `"compiled"`, `"on-the-fly"` or `"eager"`. `"auto"` takes recurrence for a tree-level request, compiled for strict or graded color, and `"loop_recurrence"` for a one-loop request, which takes no other mode. | `--execution-mode` |
| `batch_size` | integer | `128` | The number of points per batch that generation tunes the compiled evaluators for. | `--batch-size` (`generate`) |
| `output_chunk_size` | integer or none | `512` | Outputs per chunk of a compiled stage evaluator; none: no chunks. | `--output-chunk-size` |

The eager mode refuses what it does not serve, with an error that names the
modes that do; use the compiled, recurrence or on-the-fly mode instead.

### Evaluator optimization

Table `[evaluator.optimization]`: Symbolica's optimization of the generated
evaluators.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `horner_iterations` | integer | `10` | Iterations of the Horner-scheme search; generation needs at least 1. | `--horner-iterations` |
| `cpe_iterations` | integer or none | none | Iterations of the common-pair elimination; unset: Symbolica's default. | `--cpe-iterations` |
| `cores` | `"auto"` or integer | `"auto"` | Threads of the optimization at generation; `"auto"`: every core. In the on-the-fly mode, the threads that build a family on its first use; evaluation does not use that many threads. | `--cores` |
| `max_horner_variables` | integer | `1000` | Largest number of variables in a Horner scheme. | `--max-horner-variables` |
| `max_common_pair_cache_entries` | integer | `5000000` | Size limit of the common-pair search. | `--max-common-pair-cache-entries` |
| `max_common_pair_distance` | integer | `1000` | Distance limit of the common-pair search. | `--max-common-pair-distance` |
| `collect_factors` | `"auto"` or boolean | `"auto"` | Collect common factors before the optimization; `"auto"`: off. | `--collect-factors`, `--no-collect-factors` |

### JIT and C++ backends

Tables `[evaluator.jit]` and `[evaluator.cpp]`.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `jit.optimization_level` | integer, 0 to 3 | `2` | SymJIT optimization level. Compiled artifacts at levels 1 and 2 are portable; levels 0 and 3 are tied to the CPU type. The kernels of one-loop artifacts use level 2 whatever this says. | `--jit-optimization-level` |
| `jit.compress` | `"auto"` or boolean | `"auto"` | Smaller generated code, possibly slower. `"auto"`: on for the compiled mode at level 2 only. | `--jit-compress`, `--no-jit-compress` |
| `cpp.optimization` | string | `"O3"` | The compiler's optimization level. | `--cpp-optimization` |
| `cpp.compiler` | string | none | The compiler executable; unset: Symbolica's default. | `--cpp-compiler` |
| `cpp.native_arch` | boolean | `false` | Compile for the generating CPU; the artifact records the requirement. | `--cpp-native-arch`, `--no-cpp-native-arch` |
| `cpp.extra_flags` | list of strings | empty | Further compiler arguments; only `-fno-math-errno` is accepted. | `--cpp-extra-flag` (repeat) |

### Eager and recurrence workspaces

Tables `[evaluator.eager]` and `[evaluator.recurrence]` hold the same two
fields, each for its mode. The on-the-fly mode applies neither.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `point_tile_size` | integer | `1024` | Most points per workspace tile; the runtime lowers it when needed. | – |
| `workspace_mib` | integer | `256` | Target workspace per batch, in MiB. It grows to fit the smallest tile instead of refusing a process. | – |

## One-loop settings

Table `[loop]`: settings that only one-loop requests and artifacts read. What
a one-loop request computes is explained in
[One-loop matrix elements](one-loop.md); the shipped electroweak models in
[One-loop QCD+QED (electroweak)](electroweak-and-madloop.md).

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `r2_strategy` | string | `"auto"` | The source of the rational terms: `"auto"`, `"model"` (the model's UV and R2 rules) or `"direct"`. `"auto"` selects a complete strategy that the artifact holds. | `--r2-strategy` (`generate`, `evaluate`) |
| `reduction` | string | `"auto"` | The reduction backend recorded as the artifact's default: `"auto"` (TIRust for loop-induced, NinjaRS for Born-interfered processes), `"ninjars"` or `"tirust"`. The artifact does not depend on it; `evaluation.reduction` overrides it. | `--loop-reduction` (`generate`) |
| `external_widths` | string | `"model"` | `"zero"` fixes the width of every external particle of the request to 0, unless `[loop.preparation]` fixes it; `"model"` keeps the model's widths. | – |
| `alpha_s_parameter` | string | none | The model parameter that is $$\alpha_s$$ in the prediction of the QCD infrared poles. Unset: the unique SLHA `SMINPUTS 3` parameter, else no prediction. | – |
| `external_photons` | string or list of integers | `"final"` | With QED corrections, the external photons that couple with $$\alpha(0)$$: `"final"` (final-state photons), `"all"`, `"none"`, or one-based legs such as `[1, 3]`. | – |
| `alpha0_conversion_parameter` | string | `"eCoup_DGmua0_UV_EW"` | The model's conversion counterterm of photons that couple with $$\alpha(0)$$. | – |
| `alpha0_inverse_parameter` | string | none | The model's adjustable $$1/\alpha(0)$$. Unset: the unique adjustable SLHA `SMINPUTS 1` parameter. | – |

### Loop model declaration

Tables `[loop.model]` and `[loop.model.scheme]`: a declaration of the model's
one-loop content that replaces the one the model carries. Given at all, it
must hold every field below; a partial declaration is refused. The one
exception is `scheme.mass_scheme` alone, which selects the mass scheme on the
model's own declaration:

```toml
[loop.model.scheme]
mass_scheme = "complex-mass"
```

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `loop_coupling_orders` | list of strings | none | The corrections the declaration covers. | – |
| `uv_complete` | boolean | none | Declare the UV counterterms complete. | – |
| `model_r2_complete` | boolean | none | Declare the model's R2 rules complete. | – |
| `scheme.mass_scheme` | string | none (`"real-on-shell"`) | `"real-on-shell"` or `"complex-mass"`. | – |
| `scheme.dimensional_regularization` | string | none | Label of the regularization scheme, such as `"HV"`. | – |
| `scheme.external_states` | string | none | Label of the external-state convention. | – |
| `scheme.gamma5` | string | none | Label of the $$\gamma_5$$ prescription. | – |
| `scheme.renormalization` | string | none | Label of the renormalization scheme. | – |
| `scheme.finite_restoration` | string | none | Label of the finite-restoration convention. | – |
| `scheme.model_convention` | string | none | Free-form label of the model's convention. | – |

The model's UV and R2 counterterms are taken as declared; pyAmpliCol does
not check them against the loops.

### Loop preparation

Table `[loop.preparation]`: how the model is prepared for one-loop requests.
Without the table, the model's own preparation record applies; a table you
give, even an empty one, replaces it as a whole.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `fixed_parameters` | table of strings | empty | Parameters fixed at generation, as exact decimal text: `{ WT = "0", MB = "0" }`. A fixed parameter cannot change at run time; complex values are refused. | – |
| `compatibility` | string | none | A named compatibility profile of the source model, such as `"gmu_particle_anti"`. | – |
| `covariant_multiplets` | table of lists of integers | empty | Covariant partners by PDG code; one-loop generation refuses them (`covariant-multiplets`). | – |

`fixed_parameters` is where the remedies of several refusals go, such as a
zero width for a colored particle in the trees (`coloured-width`) or a zero
mass that selects a counterterm's form (`counterterm-parameter-branch`); the
refusal message holds the line to paste
([Refusals and errors](../reference/refusals-and-errors.md)).

## Evaluation card

Table `[evaluation]`, the inputs of `evaluate`, `profile`, `inspect` and
`check`. The settings of a loaded one-loop runtime in the same table are
listed under [Runtime options](#runtime-options). Momenta, selections and
model parameters are explained in
[Evaluating matrix elements](runtime-and-selectors.md).

```toml
schema_version = 1
action = "evaluate"

[evaluation]
artifact = "artifacts/dd_zg"
momenta = "data/points.json"
resolved = true
```

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `artifact` | path | none | The artifact to read. | positional `ARTIFACT` |
| `process` | string | none | The process of an artifact with several: its name or alias, its expression, or the expression with the particles of each side in another order. | `--process` |
| `momenta` | path | none | A JSON file of phase-space points, `[point][leg][E, px, py, pz]`, incoming legs first. Unset: flat points are drawn (`[evaluation.phase_space]`). | `--momenta` |
| `model_parameters` | path | none | A flat JSON object of model parameters, each a number or a `[real, imaginary]` pair. One-loop artifacts take real values, also as decimal text. | `--model-parameters` |
| `mu_r2` | string | none | One loop: $$\mu_R^2$$ for every point, as exact text; quote it in TOML. | `--mu-r2` |
| `mu_r2_file` | path | none | One loop: a JSON list with one $$\mu_R^2$$ per point, numbers or text. Not with `mu_r2`. | `--mu-r2-file` |
| `resolved` | boolean | `false` | Return the value per helicity and color component. | `--resolved`, `--no-resolved` |
| `orders` | boolean | `false` | Also return the value split by squared coupling order. Not with `resolved` or `correlated_requests`. | `--orders`, `--no-orders` |
| `correlated_requests` | path | none | A JSON file of named color and spin correlation requests ([Spin and color correlations](correlations.md#several-correlations-and-points-at-once)). Not with `resolved` or `color_flow_ids`. | `--correlated-requests` |
| `helicity_ids` | list of strings | empty: all | Sum over these helicities only, by stable identifier. | `--helicity` (repeat) |
| `color_flow_ids` | list of strings | empty: all | Sum over these leading-color flows only, by identifier or one-based number. | `--color-flow` (repeat) |

The precision fields (`precision`, `arithmetic`) are listed with the runtime
options; for a tree-level artifact, `precision` sets the digits of the
evaluation and `arithmetic` the carrier of correlated evaluations
(`"arbitrary"` or `"double-double"`).

Table `[evaluation.stability]` accepts only its defaults (an empty `higher`,
no tolerances, `verify_successful = false`) and refuses any other value. The
rescue of inaccurate one-loop points is a Python option
([Numerical stability](one-loop-stability.md#rescue-policy)).
{: .note }

### Flat phase-space points

Table `[evaluation.phase_space]`: the points that `evaluate` and `profile`
draw when no momenta are given; `check` takes its cuts from here. They are
flat (RAMBO on diet) points
at the external masses the loaded runtime binds; a decay is drawn at rest. A
one-loop evaluation of such points takes $$\mu_R^2 = s$$ per point unless
you set the scale.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `points` | integer | `2` | Number of points. | – |
| `seed` | integer | `1` | Point $$i$$ is drawn from the seed plus $$i$$. | `--seed` (`profile`) |
| `sqrt_s` | number | none | $$\sqrt{s}$$ of a scattering, in the model's mass unit. Unset: for massless beams the larger of 1000 and the final-state threshold plus 100; for massive beams twice the larger threshold. | `--sqrt-s` (`profile`) |
| `pt_min` | number | none | Least $$p_T$$ of every massless parton, photon and charged lepton of the final state, by rejection; 0 or unset: no cut. | `--pt-min` |
| `delta_r_min` | number | none | Least $$\Delta R$$ between every pair of those legs; 0 or unset: no cut. | `--delta-r-min` |
| `cut_attempts` | integer | none (100000) | Attempts per point before the cuts are refused as too tight. | – |

## Runtime options

The settings of a loaded one-loop runtime are keys of `[evaluation]` too.
Every interface reads them the same way: one by one as an option, a keyword
or a setter, or together in a runtime-options file, a TOML file with an
`[evaluation]` table. The example below is shipped as
[`examples/data/runtime_options.toml`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/data/runtime_options.toml):

```toml
[evaluation]
reduction = "auto"
reduction_target = 1e-5
lane_rescue = true
arithmetic = "double"
poles = "all"
on_failure = "best-effort"
threads = 4

[evaluation.stability_checks]
rotation_count = 1
reduction_direction = true
rescaled = true
```

```sh
pyamplicol evaluate artifacts/gg_tt --card runtime_options.toml --mu-r2 1000000
```

What these settings do to the accuracy and the cost of a value is explained
in [Numerical stability](one-loop-stability.md).

| Key | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `reduction` | string | the artifact's `loop.reduction` | The reduction backend: `"auto"`, `"ninjars"` or `"tirust"`. A backend you name that cannot serve the call is refused (`reduction-unavailable`). | `--loop-reduction` |
| `reduction_target` | number | `1e-5` | The target relative accuracy per point that the backends' acceptance checks follow; finite and positive. | `--reduction-target` |
| `reduction_unchecked` | boolean | `false` | Reduce without the backends' own acceptance and refusal checks. | `--reduction-unchecked`, `--no-reduction-unchecked` |
| `lane_rescue` | boolean | `true` | Reduce a lane the backend refuses again in double-double, then in arbitrary precision ([Lane rescue](one-loop-stability.md#lane-rescue)); `false`: the point fails. | `--lane-rescue`, `--no-lane-rescue` |
| `arithmetic` | string | binary64 | The carrier: `"double"`, `"double-double"` or `"arbitrary"`. | `--arithmetic` |
| `precision` | integer | the carrier's | Decimal digits: 500 by default with `"arbitrary"`; `"double"` and `"double-double"` take none. Without `arithmetic`, 16 selects binary64 and other values arbitrary precision. | `--precision` |
| `poles` | string | `"all"` | `"all"`, `"none"` (the finite part only), `"uv"` or `"ir"` (the poles split by origin). The finite part is the same under each. | `--poles` |
| `on_failure` | string | `"best-effort"` | A point that no configured method accepts: `"best-effort"` returns its best value with the status `best-effort`, `"return"` returns it without a value, `"raise"` stops the call. | `--on-failure` |
| `threads` | integer | none | Native threads of the load and of every evaluation ([Threads](#threads)). | `--threads` |
| `kinematics_improvement` | string | `"z-shift"` | Move each input point onto exact momentum conservation and exact mass shells in every carrier above binary64: `"z-shift"`, `"rescaling"`, `"projection"` or `"off"` ([Kinematics improvement](one-loop-stability.md#kinematics-improvement)). Trees and loops. | `--kinematics-improvement` |
| `kinematics_improvement_binary64` | boolean | `false` | Also improve the points of binary64 evaluations. | `--kinematics-improvement-binary64`, `--no-kinematics-improvement-binary64` |

`reduction_unchecked = true` is a timing mode: a served value can be far off
and nothing says so. Never use it for physics results.
{: .warning }

### Stability checks

Table `[evaluation.stability_checks]`: the checks that give each point an
accuracy estimate. Without the table no check runs and no estimate is
returned. The recommended set is one rotation and the rescaled
reduction-direction check, as in the example above.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `rotations` | list of strings | empty | Rotation checks by exact rotation: `"x:3/5:4/5"` (an axis `x`, `y` or `z`, then the cosine and the sine) or `"ax,ay,az:radians"`. Avoid the beam axis. | `--stability-rotation` (repeat) |
| `rotation_count` | integer | `0` | Number of rotation checks about default generic axes, instead of a list. | `--stability-rotations` |
| `reduction_direction` | boolean | `false` | Reduce every loop numerator again in a reversed frame. | `--stability-reduction-direction`, `--no-stability-reduction-direction` |
| `rescaled` | boolean | `false` | Run that check at rescaled inputs, which evaluates the master integrals again. Needs `reduction_direction`. | `--stability-rescaled`, `--no-stability-rescaled` |
| `floor_weight` | number or none | by the largest loop | Loop-induced estimates: the weight $$w$$ of the rounding floor. Unset: 1 up to pentagons, $$2^{-6}$$ for hexagons, $$2^{-12}$$ beyond. | `--stability-floor-weight` |

### Runtime-options files

| Interface | A runtime-options file | One setting |
|---|---|---|
| Command line | `pyamplicol evaluate ARTIFACT --card options.toml` | the option in the tables above |
| Python | `Runtime.load(artifact, options=...)`, with a path, a TOML text or a dictionary | the keyword (table below) |
| C | `rusticol_virtual_set_options(handle, toml)`, or `rusticol_virtual_open_with_options` at open | the setter (table below) |
| C++, Fortran, Rust | `set_options` of the wrappers, or options at open ([C, C++, Fortran and Rust](native-apis.md)) | the wrappers' setters |

| Key | Python keyword | C setter |
|---|---|---|
| `reduction`, `reduction_target`, `reduction_unchecked`, `lane_rescue`, `kinematics_improvement`, `kinematics_improvement_binary64` | the same name, in `Runtime.load` and `evaluate` | `rusticol_virtual_set_` and the same name |
| `arithmetic`, `precision` | the same name, in `Runtime.load` and `evaluate` | `rusticol_virtual_set_arithmetic` |
| `poles`, `on_failure` | the same name, in `evaluate` | `rusticol_virtual_set_poles`, `rusticol_virtual_set_on_failure` |
| `threads` | `threads`, in `Runtime.load` | `rusticol_virtual_set_threads` |
| `stability_checks.*` | `stability_checks=VirtualStabilityChecks(...)` in `evaluate` | `rusticol_virtual_set_stability_checks` |
| `stability_checks.floor_weight` | `VirtualStabilityChecks(..., floor_weight=)` | `rusticol_virtual_set_stability_floor_weight` |

The rules are the same in every interface:

- Only `[evaluation]` is read, so a whole run card can serve as a
  runtime-options file. Its other keys (`artifact`, `momenta`, `mu_r2`,
  `model_parameters`, the selections, ...) are inputs of a command-line run:
  the C, C++, Fortran and Rust interfaces ignore them, and Python checks them
  as in a run card but uses only the runtime options.
- An unknown key or a bad value is refused with the text of the run card.
  The C, C++, Fortran and Rust interfaces check every key before applying any:
  after a refusal nothing has changed.
- An absent key keeps its setting. A `[evaluation.stability_checks]` table
  replaces the checks as a whole: its absent keys take their defaults, and an
  empty table means no check.
- An option, keyword or setter overrides the file, which overrides the
  default. In Python, `evaluate` keywords override `Runtime.load` keywords,
  which override the file; the file's `poles`, `on_failure` and stability
  checks apply to every call that names none.
- Two settings have no key: the rescue policy, a Python option
  (`evaluate(..., stability=VirtualRescuePolicy())`), and the cross-backend
  check, `VirtualStabilityChecks(..., cross_backend=True)` in Python and an
  argument of `rusticol_virtual_set_stability_checks` in C.
- A tree-level runtime reads the same file (`Runtime.load(..., options=)`,
  `rusticol_runtime_set_options`). It takes `kinematics_improvement` and
  `kinematics_improvement_binary64` and refuses every one-loop key by name.

### Threads

`threads` (option `--threads`, Python `Runtime.load(..., threads=N)`, C
`rusticol_virtual_set_threads`) bounds every native thread pool of a one-loop
runtime, its load included.

- Unset, the runtime takes `RAYON_NUM_THREADS`, else every core the process
  may use (its affinity mask and its CPU quota).
- A count above the usable cores is lowered to them, never refused.
  `Runtime.inspect()["runtime_options"]` shows the count in use as `threads`
  and, when it was lowered, the requested one as `threads_requested`. Zero
  and negative counts are refused.
- Values do not depend on the count: they are bitwise the same on one thread
  and on every core.
- Very small calls, such as one point of a 2 → 2 or 2 → 3 process, gain
  nothing and can be up to about a third slower on several threads: use
  `threads = 1` for them.
- Every thread holds working memory of its own: size `threads` to the memory
  available where several runtimes share a process. Each runtime keeps its
  own count.
- To go back to the default: in Python, load the runtime again without
  `threads`; on the command line, leave out `--threads`; in C, C++ and
  Fortran call `set_threads(0)`, in Rust `set_threads(None)`. A
  runtime-options file cannot express it.
- `profile` ignores `evaluation.threads`: `benchmark.runtime_threads` sets
  the threads of its timing calls, `benchmark.n_core` the workers of its
  stability run.

## Profiling card

Table `[benchmark]`, read by `pyamplicol profile` (action `"benchmark"`) and
`BenchmarkRunner`. Its points are `evaluation.momenta`, else the flat points
of `[evaluation.phase_space]`. How to time an artifact and read the result is
explained in [Profiling](profiling-and-benchmarking.md); the stability run in
[Numerical stability](one-loop-stability.md).

```toml
action = "benchmark"

[evaluation]
artifact = "artifacts/dd_zg"

[benchmark]
target_runtime = 1.0
```

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `target_runtime` | number | `10.0` | Seconds of timing aimed at. | `--target-runtime` |
| `batch_size` | integer | `128` | Points per timed call. | `--batch-size` (`profile`) |
| `precision` | integer | `16` | Decimal digits of the Python evaluator of a tree-level artifact. | `--precision` (`profile`) |
| `warmup_runs` | integer | `2` | Calls before timing starts. | `--warmup-runs` |
| `minimum_samples` | integer | `5` | Least number of independent timed blocks. | `--minimum-samples` |
| `helicity_ids` | list of strings | empty | Helicities to time. With both selections empty, the artifact's optimized workload is timed. | `--helicity` (repeat) |
| `color_flow_ids` | list of strings | empty | Color flows to time, by identifier or one-based number. | `--color-flow` (repeat) |
| `runtime` | boolean | `false` | One loop: time per point and per stage of each reduction backend. With neither `runtime` nor `stability`, the runtime is timed. | `--runtime` |
| `stability` | boolean | `false` | One loop: the stable digits of each backend over flat points, against a re-run in `ground_truth`, and the accuracy of the default estimate. | `--stability` |
| `stability_points` | integer | what the budget affords, at least 5 | One loop: number of points of the stability run. | `--stability-points` |
| `n_core` | integer | `10` | One loop: worker processes of the stability run, at most the usable cores, lowered to what three quarters of the available memory hold. A value you set is kept, with a warning if its workers do not fit. | `--n_core`, `--n-core` |
| `ground_truth` | string | `"double-double"` | One loop: the reference precision, `"double-double"` (`"dd"`), `"arbitrary"` (`"arb"`, 500 digits), `"arbitrary:DIGITS"`, or `"none"` (estimates only). | `--ground-truth` |
| `measured_precisions` | list of strings | `["binary64"]` | One loop: the precisions whose stability is measured, each with its own tables: `"binary64"`, `"double-double"`, `"arbitrary[:DIGITS]"`, none above `ground_truth`. | `--measured-precisions` |
| `checked` | boolean | `false` | One loop: time the checked mode instead of one unchecked pass per point. | `--checked`, `--no-checked` |
| `completion_time` | duration | none | One loop: the wall time the whole profile aims at, in seconds or as `"90s"`, `"10m"`, `"1h30m"`. It overrules every count. | `--completion-time` |
| `samples_output` | path | none | One loop: a file for the record of every stability sample (columnar JSON). | `--samples-output` |
| `runtime_threads` | integer | `1` | One loop: native threads of each timing call; 1 gives the cost on one core. | `--runtime-threads` |
| `all_backends` | boolean or none | none | One loop: time every backend whatever the budget (`true`) or the default backend only (`false`). Unset: every backend unless the default one alone exceeds the budget. | `--all-backends`, `--no-all-backends` |

A one-loop profile also reads `evaluation.reduction` (profile one backend
only), `evaluation.lane_rescue`, `evaluation.reduction_unchecked`,
`evaluation.reduction_target`, the kinematics improvement and
`evaluation.mu_r2` (default: $$s$$ per point). It refuses
`evaluation.model_parameters`: it evaluates at the artifact's parameters.

## Check card

Table `[check]`, read by `pyamplicol check`, which checks the poles and the
Ward identities of a one-loop request regenerated in memory
([One-loop matrix elements](one-loop.md)).

```toml
action = "check"

[evaluation]
artifact = "artifacts/gg_tt"

[check]
points = 3
```

Without `evaluation.artifact` the card's own request is checked.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `points` | integer | `3` | Seeded phase-space points per process. | `--points` |
| `seed` | integer | none | Seed of the first point. Unset: `generation.validation.seed`. | `--seed` (`check`) |
| `precision` | string | `"auto"` | `"auto"`: binary64 first, double-double for a row binary64 does not pass, arbitrary precision for a Born-interfered row double-double does not pass. Or one carrier alone: `"double"`, `"double-double"`. | `--precision` (`check`) |
| `arbitrary_digits` | integer | none (64) | Digits of the arbitrary-precision step of `"auto"`. | `--arbitrary-digits` |
| `tolerance` | number | none | The factor $$K$$ of the rule that a row passes when its residue $$R \lt K P$$, with $$P$$ its physical reference. Unset: `evaluation.reduction_target` (`1e-5`). The generation-time probes use it too. | `--tolerance` |
| `model` | string | none | The model to regenerate the request from. Unset: `model.source`, or for an artifact the source it records, which must match the stored model. | `--model` (`check`) |
| `sqrt_s` | number | none | $$\sqrt{s}$$ of a scattering's points, above the final-state threshold. Unset: as `evaluation.phase_space.sqrt_s`. | `--sqrt-s` (`check`) |

`check` also reads `evaluation.reduction_target`, the kinematics improvement
and the cuts `pt_min` and `delta_r_min`.

## Output and progress

Tables `[output]` and `[symbolica]`.

| Field | Type | Default | Meaning | Option |
|---|---|---|---|---|
| `output.format` | string | `"human"` | `"human"` or `"json"`, for Python and the recorded configuration. The command line prints JSON only with `--json`, which sets it. | `--json` |
| `output.color` | string | `"auto"` | Colors in terminal tables: `"auto"`, `"always"` or `"never"`. | `--color` |
| `output.progress` | string | `"auto"` | `"auto"` (a progress bar on a terminal, rate-limited log lines otherwise), `"tty"`, `"log"` or `"off"`. | `--progress` |
| `output.log_level` | string | `"warning"` | The lowest log level shown: `"debug"`, `"info"`, `"warning"` or `"error"`. | `--log-level` |
| `symbolica.suggest_license` | boolean | `true` | Show one reminder about a Symbolica license when Symbolica runs in restricted mode ([Symbolica and licensing](symbolica-and-licensing.md)). | `--symbolica-suggestion`, `--no-symbolica-suggestion` |

With `--json`, standard output holds machine-readable data only, without
colors. Ctrl-C during `profile` keeps the timing blocks already completed and
marks the result partial.

## Caches and environment variables

| Variable | Effect |
|---|---|
| `PYAMPLICOL_CACHE_DIR` | The root of pyAmpliCol's caches: compiled models in its `models` directory (unless `model.cache_dir` is set), one-loop model preparations in `models/loop-preparations`. Unset: the per-user cache directory, `~/.cache/pyamplicol` on Linux and `~/Library/Caches/pyamplicol` on macOS. |
| `PYAMPLICOL_LOOP_PREPARATION_CACHE` | `0`, `false`, `no` or `off` turn the one-loop preparation cache off, whatever the card says; a true value changes nothing; any other value is refused. |
| `PYAMPLICOL_LOOP_SELECTION_CACHE` | The number of helicity and color-flow selections a one-loop runtime keeps prepared (default 8; `0` keeps none). |
| `RAYON_NUM_THREADS` | The native threads of a one-loop runtime whose `threads` is unset. |
| `PYAMPLICOL_GC_PAUSE` | `0` leaves Python's garbage collector running during evaluation calls ([Python](python-api.md#garbage-collector)). |

The caches only save time: an artifact is the same with them on, off, empty
or filled. Deleting a cache directory, or any file in it, is always safe; the
next run rebuilds what it needs. How the caches are keyed and filled ahead of
a run is explained in [Models](models.md).

## See also

- [Command-line options](../reference/command-line.md): every option of every
  command.
- [Command line](command-line-interface.md): cards, `--set` and the workflow
  from the shell.
- [Python](python-api.md#generate-an-artifact): `RunConfig` takes these
  tables as Python objects with the same names, and
  `pyamplicol.config.resolve_config` reads a card.
- [Refusals and errors](../reference/refusals-and-errors.md): every refusal
  key named on this page.
