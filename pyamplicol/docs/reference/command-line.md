---
title: Command-line options
parent: Reference
nav_order: 2
description: "Every command of pyamplicol and every option, with the run-card field it sets and its default."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Command-line options
{: .no_toc }

This page lists every command of `pyamplicol` and every option, with the
run-card field the option sets and its default. The workflow, with an
example per command, is on [Command line](../user/command-line-interface.md);
the run-card fields are on [Run card](../user/configuration.md).

1. TOC
{:toc}

## How a command line is read

| Form | Runs |
|---|---|
| `pyamplicol COMMAND [ARGUMENTS] [OPTIONS]` | the command |
| `pyamplicol CARD [OPTIONS]` | the card's `action`, with the options of that action |
| `pyamplicol CARD ACTION [--output DIR] [OPTIONS]` | `ACTION` with the settings of `CARD`; `ACTION` is `generate`, `check`, `evaluate`, `profile`, `benchmark` or `inspect` |
| `pyamplicol ACTION --card CARD [OPTIONS]` | `ACTION` with the settings of `CARD` |

In the third form, `--output DIR` is read from the working directory and
sets `generation.output` for `generate` and `evaluation.artifact` for the
other actions. `pyamplicol COMMAND --help` prints the options of a command;
for `model`, `config`, `examples` and `profiling-campaign`, put `--help`
after the second word.

A setting comes from the default, the run card, a dedicated option (the
tables below) and `--set PATH=VALUE` in the order given, a later one winning;
the annotations of a process in MadGraph syntax come last and must agree with
them ([Configuration precedence](../user/configuration.md#configuration-precedence)).
pyAmpliCol may then lower a setting to what the host or the Symbolica license
allows; `config resolve` shows each such adjustment. An unknown field is an
error.

Relative paths in a run card are read from the card's folder; relative paths
on the command line, `--set` values included, from the working directory.

In the tables, `--[no-]name` stands for the pair `--name` and `--no-name`.
Under an option stands the run-card field it sets: the same setting can come
from the card or from `--set`. An option without a field belongs to the
command line only.

## Options of every command

`generate`, `evaluate`, `profile`, `benchmark`, `check`, `inspect`,
`group-processes` and the three `model` commands take these options:

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--card CARD` | none | read the settings of a run card |
| `--set PATH=VALUE` | none | set one run-card field; repeat, applied in order after the options |
| `--json` | off | write JSON to standard output instead of tables; `output.format` cannot select it |
| `--fields-description-help` | off | after the tables, describe each table and column in plain words |
| `--color MODE`<br>`output.color` | `auto` | `auto` (color on a terminal), `always` or `never` |
| `--progress MODE`<br>`output.progress` | `auto` | `auto`, `tty` (live display), `log` (one line per event) or `off` |
| `--log-level LEVEL`<br>`output.log_level` | `warning` | `debug`, `info`, `warning` or `error` |
| `--[no-]symbolica-suggestion`<br>`symbolica.suggest_license` | on | show one reminder when Symbolica runs without a license |

The other commands take only the options listed in their own section.

## Exit codes

| Code | Meaning |
|---:|---|
| 0 | success |
| 1 | `check`: a process failed; `doctor`, `self-test`: a check failed |
| 2 | an error: an invalid option or setting, a refused request, a missing or damaged file |
| 3 | `check`: a process had nothing to check, or a check that applies did not run |
| 4 | `check`: a process is inconclusive and none failed |
| 130 | interrupted with `Ctrl-C` |

## generate

```text
pyamplicol generate [PROCESS] [OUTPUT] [OPTIONS]
```

Generates an artifact. `PROCESS` (MadGraph syntax accepted) sets
`process.entries`; `OUTPUT` sets `generation.output`. Guide:
[Command line](../user/command-line-interface.md#generate).

### Planning and correlations

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--dry-run` | off | plan and validate the generation, write nothing |
| `--correlators FILE` | none | a JSON file of spin and color correlations to prepare ([Spin and color correlations](../user/correlations.md)); not with `--dry-run` |

### Model

`model inspect`, `model compile` and `model processes` take these options too.

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--model SOURCE`<br>`model.source` | `built-in-sm` | `built-in-sm`, `built-in-sm-heft`, a shipped model name, a JSON model, a UFO directory, a compiled model or a prepared model ([Models](../user/models.md)) |
| `--restriction NAME`<br>`model.restriction` | the model's default restriction | a restriction card of the model |
| `--[no-]simplify`<br>`model.simplify` | on | simplify an external model while compiling it |
| `--[no-]model-cache`<br>`model.cache` | on | reuse the compiled-model cache |
| `--model-cache-dir DIR`<br>`model.cache_dir` | the user cache | the folder of the model cache |
| `--[no-]loop-preparation-cache`<br>`model.loop_preparation_cache` | on | reuse the cache of one-loop model preparations; `--no-model-cache` also turns it off |

### Process

`model processes` takes these options too.

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--process EXPR`<br>`process.entries` | none | one more process; repeat |
| `--name NAME`<br>`process.entries` | generated | the names of the processes, one per process, in order |
| `--multiparticle NAME=ITEM,...`<br>`process.multiparticles` | – | define a multiparticle label; repeat |
| `--flavor-scheme N`<br>`process.flavor_scheme` | `5` | the number of active quark flavors |
| `--max-quark-lines N`<br>`process.max_quark_lines` | no limit | the most quark lines a concrete process may have |
| `--coupling-order-policy P`<br>`process.coupling_order_policy` | `minimal` | `minimal` keeps the lowest orders by the model's hierarchy, as MadGraph does; `explicit` generates every order within the limits |
| `--max-coupling-order NAME=N`<br>`process.max_coupling_orders` | none | a limit on an amplitude coupling order; repeat |
| `--loop-coupling-order NAME`<br>`process.loop_coupling_orders` | none | request the one-loop correction in `NAME`; repeat for several (`[QCD QED]`) |
| `--loop-induced MODE`<br>`process.loop_induced` | `auto` | processes without a tree-level amplitude: `auto` serves a request without a Born as loop-induced, `skip` none, `only` only them, `include` both kinds |

A name with `--name` must be given for every process or for none.

### Process groups

`group-processes` takes these options too, with the default analysis
`numerical`.

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--flavor-blind`<br>`process.flavor_blind` | off | generate one representative per flavor-relabeling class and record the others as its members (assumed, not verified) |
| `--[no-]consider-charge-conjugation`<br>`process.consider_charge_conjugation` | on | also relate processes through charge conjugation |
| `--only-unit-multiplier`<br>`process.only_unit_multiplier` | off | accept only numerically found relations with factor 1 |
| `--analyze-process-groups A`<br>`process.analyze_process_groups` | `none` | `numerical`: search for subprocesses with equal matrix elements up to a rational factor |

[Process grouping](../user/process-grouping.md) explains the relations.

### Color

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--color-accuracy MODE`<br>`color.accuracy` | `lc` at tree level, `full` at one loop | `lc`, `nlc`, `full`, `strict-lc` or `strict-nlc` ([Color](../user/color.md)); at one loop the strict modes are refused |
| `--color-graded`<br>`color.graded` | off | split tree-level values by power of $$N_c$$; implied by the strict modes |
| `--color-contraction C`<br>`color.contraction` | `auto` | `auto` (FFT where an NLC or full-color recurrence or on-the-fly plan supports it, else direct), `direct` or `symmetric-group-fft` |
| `--fft BASIS`<br>`color.contraction`, `color.fft_basis` | none | force FFT contraction in the `adjoint` or `trace` basis; needs `nlc` or `full`; not with `--color-contraction` |
| `--lc-flow-layout L`<br>`color.lc_flow_layout` | `topology-replay` | `topology-replay` or `all-flow-union` (LC only, complete coverage only) |

### Output and generation

`model compile` takes these options and the next two tables too.

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--mode M`<br>`generation.mode` | `error` | an existing output: `error` refuses it, `replace` replaces it, `append` adds to a compatible artifact |
| `--force`<br>`generation.mode` | – | the same as `--mode replace` |
| `--workers N`<br>`generation.workers` | `auto` | processes generated in parallel, or `auto` |
| `--[no-]emit-api-bundle`<br>`generation.emit_api_bundle` | on | write the standalone Python, Rust, C, C++, Fortran and UMAMI drivers into the artifact |
| `--[no-]numerical-current-reuse`<br>`generation.relation_discovery.mode` | off | search for and apply numerically certified relations between currents (costly high-precision probes) |

### Validation

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--[no-]validation`<br>`generation.validation.enabled` | on | validate the generated evaluators |
| `--validation-samples N`<br>`generation.validation.samples` | `2` | validation points |
| `--validation-seed N`<br>`generation.validation.seed` | `12345` | their seed |
| `--relative-tolerance X`<br>`generation.validation.relative_tolerance` | `1e-12` | relative tolerance of the validation |
| `--absolute-tolerance X`<br>`generation.validation.absolute_tolerance` | `1e-300` | absolute tolerance of the validation |
| `--[no-]post-build-validation`<br>`generation.validation.post_build_validation` | off | open the written artifact again and evaluate it once |

### One-loop generation

`model compile` takes these options too, except `--r2-strategy` and
`--loop-reduction`.

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--particle-veto PARTICLE`<br>`generation.particle_veto` | none | remove a particle and its antiparticle from every tree vertex, and its loops from the counterterms; repeat |
| `--[no-]allow-anomalous-veto`<br>`generation.allow_anomalous_veto` | off | keep a veto that leaves Levi-Civita counterterms uncancelled (for example one breaking a quark doublet), recorded in the artifact |
| `--[no-]loop-induced-probes`<br>`generation.loop_induced_probes` | off | run the finiteness, Ward and Goldstone probes of loop-induced processes at generation; a failure refuses the process |
| `--[no-]allow-failed-probes`<br>`generation.allow_failed_probes` | off | store a process whose probe failed (with `--loop-induced-probes`), recorded in the artifact |
| `--[no-]loop-induced-folding`<br>`generation.loop_induced_folding` | on | fold the loop chains of a loop-induced process that are exactly proportional |
| `--r2-strategy S`<br>`loop.r2_strategy` | `auto` | `auto`, `model` (the model's UV and $$R_2$$ rules) or `direct` |
| `--loop-reduction B`<br>`loop.reduction` | `auto` | the artifact's default reduction backend: `auto` (TIRust for loop-induced processes, with a NinjaRS fallback per point; NinjaRS for the others), `ninjars` or `tirust` |

What these settings do is on [One-loop matrix elements](../user/one-loop.md)
and [Numerical stability](../user/one-loop-stability.md).

### Execution and evaluator

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--execution-mode MODE`<br>`evaluator.execution_mode` | `auto` | `auto`, `recurrence`, `compiled`, `on-the-fly`, `eager` or `loop_recurrence`; `auto` takes recurrence for a tree, compiled for a strict or graded request, `loop_recurrence` at one loop ([Execution modes and backends](../user/generation-modes-and-evaluators.md)) |
| `--backend B`<br>`evaluator.backend` | `jit` | `jit`, `asm` or `cpp` |
| `--batch-size N`<br>`evaluator.batch_size` | `128` | the evaluation batch size |
| `--output-chunk-size N`<br>`evaluator.output_chunk_size` | `512` | the output chunk size |
| `--horner-iterations N`<br>`evaluator.optimization.horner_iterations` | `10` | Horner-scheme iterations of the expression optimizer |
| `--cpe-iterations N`<br>`evaluator.optimization.cpe_iterations` | Symbolica's default | common-pair-elimination iterations |
| `--cores N`<br>`evaluator.optimization.cores` | `auto` | threads of the expression optimizer |
| `--max-horner-variables N`<br>`evaluator.optimization.max_horner_variables` | `1000` | a limit of the Horner scheme |
| `--max-common-pair-cache-entries N`<br>`evaluator.optimization.max_common_pair_cache_entries` | `5000000` | a limit of common-pair elimination |
| `--max-common-pair-distance N`<br>`evaluator.optimization.max_common_pair_distance` | `1000` | a limit of common-pair elimination |
| `--[no-]collect-factors`<br>`evaluator.optimization.collect_factors` | `auto` | collect common factors |
| `--jit-optimization-level N`<br>`evaluator.jit.optimization_level` | `2` | `0` to `3` |
| `--[no-]jit-compress`<br>`evaluator.jit.compress` | `auto` | smaller JIT code, possibly slower |
| `--cpp-optimization TOKEN`<br>`evaluator.cpp.optimization` | `O3` | the C++ optimization flag |
| `--cpp-compiler EXE`<br>`evaluator.cpp.compiler` | the system's `c++` | the C++ compiler |
| `--[no-]cpp-native-arch`<br>`evaluator.cpp.native_arch` | off | compile for the host CPU, recorded in the artifact |
| `--cpp-extra-flag FLAG`<br>`evaluator.cpp.extra_flags` | none | one more compiler flag; only `-fno-math-errno` is accepted; repeat |

## evaluate

```text
pyamplicol evaluate [ARTIFACT] [OPTIONS]
```

Evaluates an artifact at phase-space points. `ARTIFACT` sets
`evaluation.artifact`. Guide:
[Command line](../user/command-line-interface.md#evaluate).

### Points and selection

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--momenta FILE`<br>`evaluation.momenta` | flat points | a JSON list of points, each a list of `[E, px, py, pz]` per particle, incoming first |
| `--model-parameters FILE`<br>`evaluation.model_parameters` | none | a JSON mapping of model parameters to values (a complex value as `[real, imaginary]`) |
| `--process EXPR`<br>`evaluation.process` | the default process | a stable process ID, an alias ID or a process expression |
| `--helicity ID`<br>`evaluation.helicity_ids` | all | a helicity configuration, such as `h:-1,+1,-1,+1`; repeat |
| `--color-flow ID`<br>`evaluation.color_flow_ids` | all | a stable color-flow ID or the one-based number `inspect` shows; repeat; LC only |
| `--[no-]resolved`<br>`evaluation.resolved` | off | the value per helicity and color component |
| `--[no-]orders`<br>`evaluation.orders` | off | the value split by squared coupling order, with the sums in a separate table |
| `--precision DIGITS`<br>`evaluation.precision` | `16` | another value evaluates in arbitrary precision with that many digits; at one loop, `--arithmetic arbitrary` alone takes `500` |
| `--pt-min PT`<br>`evaluation.phase_space.pt_min` | no cut | flat points: the least transverse momentum of each massless final-state parton, photon and charged lepton |
| `--delta-r-min DR`<br>`evaluation.phase_space.delta_r_min` | no cut | flat points: the least $$\Delta R$$ of each pair of them |
| `--correlated-requests FILE`<br>`evaluation.correlated_requests` | none | named spin and color correlations ([Spin and color correlations](../user/correlations.md#several-correlations-and-points-at-once)); not with `--resolved` or `--color-flow` |

Without `--momenta`, the points are drawn as `[evaluation.phase_space]` sets
them (`--set evaluation.phase_space.FIELD=VALUE`):

| Field | Default | Meaning |
|---|---|---|
| `points` | `2` | the number of points |
| `seed` | `1` | point $$i$$ is drawn from seed $$\mathrm{seed} + i$$ |
| `sqrt_s` | massless beams: the larger of 1000 and the final-state masses plus 100 | the collision energy ([Flat phase-space points](../user/configuration.md#flat-phase-space-points)) |
| `cut_attempts` | `100000` | tries per point before the cuts are refused |

### One-loop artifacts

On a tree-level artifact these options are refused, except
`--kinematics-improvement`, its binary64 switch and `--lane-rescue`, which do
nothing there, and `--arithmetic`, which a tree-level correlated request takes
(`arbitrary`, its default, or `double-double`).

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--mu-r2 VALUE`<br>`evaluation.mu_r2` | required with `--momenta`; $$s$$ per flat point | $$\mu_R^2$$, positive, read as exact text |
| `--mu-r2-file FILE`<br>`evaluation.mu_r2_file` | none | a JSON list of $$\mu_R^2$$, one per point, as numbers or strings |
| `--arithmetic A`<br>`evaluation.arithmetic` | `double` | `double`, `double-double` or `arbitrary` |
| `--poles P`<br>`evaluation.poles` | `all` | `all`, `none` (the finite part only), `uv` (the bare loop's UV poles) or `ir` (the IR poles of the renormalized virtual) |
| `--r2-strategy S`<br>`loop.r2_strategy` | `auto` | an $$R_2$$ strategy stored in the artifact |
| `--loop-reduction B`<br>`evaluation.reduction` | the artifact's | `auto`, `ninjars` or `tirust`; a named backend has no fallback |
| `--reduction-target X`<br>`evaluation.reduction_target` | `1e-5` | the relative target accuracy per point |
| `--[no-]reduction-unchecked`<br>`evaluation.reduction_unchecked` | off | reduce without the backends' own acceptance checks: a timing mode without accuracy certificate |
| `--[no-]lane-rescue`<br>`evaluation.lane_rescue` | on | reduce a refused reduction lane again in double-double, then arbitrary precision |
| `--threads N`<br>`evaluation.threads` | `RAYON_NUM_THREADS`, else every core | native threads of the load and of every evaluation |
| `--kinematics-improvement V`<br>`evaluation.kinematics_improvement` | `z-shift` | make the points exact above binary64: `z-shift`, `rescaling`, `projection` or `off` |
| `--[no-]kinematics-improvement-binary64`<br>`evaluation.kinematics_improvement_binary64` | off | improve binary64 points as well |
| `--on-failure F`<br>`evaluation.on_failure` | `best-effort` | a point no method accepts: `best-effort` returns its best value marked `best-effort`, `return` a row without value, `raise` stops |
| `--stability-rotations N`<br>`evaluation.stability_checks.rotation_count` | `0` | rotation checks with `N` default rotations |
| `--stability-rotation R`<br>`evaluation.stability_checks.rotations` | none | a rotation check, `x:COS:SIN` (axis `x`, `y` or `z`), `AX,AY,AZ:RADIANS` or `euler:ALPHA,BETA,GAMMA`; repeat |
| `--[no-]stability-reduction-direction`<br>`evaluation.stability_checks.reduction_direction` | off | reduce every loop numerator again, reversed |
| `--[no-]stability-rescaled`<br>`evaluation.stability_checks.rescaled` | off | run that check at rescaled inputs, with the master integrals evaluated again |
| `--stability-floor-weight W`<br>`evaluation.stability_checks.floor_weight` | by loop size | loop-induced estimates: the weight of the rounding floor; 1 up to pentagons, $$2^{-6}$$ for hexagons, $$2^{-12}$$ from heptagons on |

The recommended checks are `--stability-rotations 1
--stability-reduction-direction --stability-rescaled`. These options can
also come from a runtime-options file given with `--card`
([Run card](../user/configuration.md#runtime-options)); what they do and
cost is on [Numerical stability](../user/one-loop-stability.md).

## profile

```text
pyamplicol profile [ARTIFACT] [OPTIONS]
pyamplicol benchmark [ARTIFACT] [OPTIONS]
```

Times an artifact; `benchmark` is another name for it. `ARTIFACT` sets
`evaluation.artifact`. Guides: [Profiling](../user/profiling-and-benchmarking.md),
and [Numerical stability](../user/one-loop-stability.md) for `--stability`.

### Every artifact

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--target-runtime SECONDS`<br>`benchmark.target_runtime` | `10` | the timing budget; at one loop the default 10 s is shared by all backends, a value you give is per backend |
| `--batch-size POINTS`<br>`benchmark.batch_size` | `128` | points per timed call |
| `--warmup-runs N`<br>`benchmark.warmup_runs` | `2` | untimed calls first |
| `--minimum-samples N`<br>`benchmark.minimum_samples` | `5` | the least number of timed blocks |
| `--precision DIGITS`<br>`benchmark.precision` | `16` | tree level: the digits of the timed evaluation |
| `--helicity ID`, `--color-flow ID`<br>`benchmark.helicity_ids`, `benchmark.color_flow_ids` | the artifact's profiling workload | the helicities and color flows timed; a helicity is also a zero-based position or its values (`-1,1,-1,1`); at one loop both tables evaluate the selected helicities |
| `--process EXPR`<br>`evaluation.process` | the default process | the process timed |
| `--momenta PATH`<br>`evaluation.momenta` | flat points | the points timed, cycled |
| `--seed SEED`<br>`evaluation.phase_space.seed` | `1` | the seed of the first flat point |
| `--sqrt-s ENERGY`<br>`evaluation.phase_space.sqrt_s` | as for `evaluate` | the energy of the flat points ([Flat phase-space points](../user/configuration.md#flat-phase-space-points)) |
| `--pt-min PT`, `--delta-r-min DR`<br>`evaluation.phase_space.pt_min`, `delta_r_min` | no cut | cuts on the flat points, as for `evaluate` |

Counts given on the command line or in a run card are honored.

### One-loop artifacts

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--runtime`<br>`benchmark.runtime` | on when `--stability` is absent | time per point and per stage of each reduction backend |
| `--stability`<br>`benchmark.stability` | off | stable digits of binary64 against the ground truth, and the accuracy of the default estimate |
| `--stability-points N`<br>`benchmark.stability_points` | what one minute per worker affords, at least 5 | flat points of the stability run |
| `--n_core N`, `--n-core N`<br>`benchmark.n_core` | `10`, at most the usable cores | worker processes of the stability run; `1` runs in-process |
| `--runtime-threads N`<br>`benchmark.runtime_threads` | `1` | native threads inside each timed call; above 1 the time is no longer that of one core |
| `--single-helicity`<br>`benchmark.single_helicity` | off | time and measure one helicity configuration, the largest share of the Born (loop-induced: of the virtual) at two probe points; not with `--helicity` |
| `--[no-]all-backends`<br>`benchmark.all_backends` | every backend, unless the default one alone exceeds the budget | time every backend whatever the budget, or the default one only |
| `--measured-precisions P [P ...]`<br>`benchmark.measured_precisions` | `binary64` | the precisions the stability run measures: `binary64`, `double-double`, `arbitrary` or `arbitrary:DIGITS`, at most the ground truth |
| `--ground-truth G`<br>`benchmark.ground_truth` | `double-double` | the reference: `double-double`, `arbitrary`, `arbitrary:DIGITS` (default 500 digits) or `none` (estimates only) |
| `--completion-time DURATION`<br>`benchmark.completion_time` | none | the wall time of the whole profile, in seconds or as `90s`, `10m`, `1h30m`; it overrules every count |
| `--samples-output PATH`<br>`benchmark.samples_output` | none | write every stability sample's record to a JSON file |
| `--loop-reduction B`<br>`evaluation.reduction` | unset: the backends `--all-backends` chooses | profile this backend only (`auto`: the default backend with its fallback) |
| `--reduction-unchecked`<br>`evaluation.reduction_unchecked` | off | the stability run's binary64 calls unchecked too; not with `--checked` |
| `--[no-]lane-rescue`<br>`evaluation.lane_rescue` | on | the lane rescue in every timed and stability call |
| `--[no-]checked`<br>`benchmark.checked` | off | time the checked mode instead of the unchecked pass |
| `--reduction-target X`<br>`evaluation.reduction_target` | `1e-5` | as for `evaluate` |
| `--kinematics-improvement V`, `--[no-]kinematics-improvement-binary64`<br>`evaluation.kinematics_improvement`, `..._binary64` | `z-shift`, off | as for `evaluate` |
| `--mu-r2 VALUE`<br>`evaluation.mu_r2` | the squared invariant mass of the initial state, per point | $$\mu_R^2$$ |

`profile` has no `--arithmetic`: `--ground-truth` chooses the reference
precision.

## check

```text
pyamplicol check [CARD_OR_ARTIFACT] [OPTIONS]
```

Checks the poles, Ward and Goldstone identities of a one-loop request,
regenerated in memory from a run card or from an artifact (whose model and
processes must be the stored ones). Guide:
[One-loop matrix elements](../user/one-loop.md).

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--points N`<br>`check.points` | `3` | seeded phase-space points per process |
| `--seed S`<br>`check.seed` | `generation.validation.seed` | the seed of the first point |
| `--precision P`<br>`check.precision` | `auto` | `auto` (binary64, then double-double, then arbitrary precision for the rows still not passing), `double` or `double-double` |
| `--tolerance K`<br>`check.tolerance` | the reduction target | a row passes when its residue is below `K` times its scale |
| `--arbitrary-digits N`<br>`check.arbitrary_digits` | `64` | the digits of the arbitrary-precision step of `auto` |
| `--sqrt-s E`<br>`check.sqrt_s` | as for `evaluate` | the energy of a scattering's points ([Flat phase-space points](../user/configuration.md#flat-phase-space-points)) |
| `--model SOURCE`<br>`check.model` | the card's or the artifact's model | the model to regenerate from; it must be the stored one |
| `--reduction-target X`<br>`evaluation.reduction_target` | `1e-5` | as for `evaluate` |
| `--kinematics-improvement V`, `--[no-]kinematics-improvement-binary64`<br>`evaluation.kinematics_improvement`, `..._binary64` | `z-shift`, off | as for `evaluate` |
| `--pt-min PT`, `--delta-r-min DR`<br>`evaluation.phase_space.pt_min`, `delta_r_min` | for an artifact: the cuts it records | cuts on the points; `0` turns a recorded cut off |

## inspect

```text
pyamplicol inspect [ARTIFACT] [OPTIONS]
```

Shows an artifact and its processes without evaluating them.

| Option and run-card field | Default | Meaning |
|---|---|---|
| `--process EXPR`<br>`evaluation.process` | every process | one process: a stable ID, an alias ID or the expression as stored |
| `--full-physics` | off | load the runtime and list every helicity and color component (large at high multiplicity); also accepts a permuted expression or a group member |

## group-processes

```text
pyamplicol group-processes [ARTIFACT] [OPTIONS]
```

Searches an artifact for subprocesses with equal matrix elements and
updates its `process-groups.json` in place. Options:
`--[no-]consider-charge-conjugation`, `--only-unit-multiplier` and
`--analyze-process-groups` (default `numerical`), as in
[generate](#process-groups).

## export-recurrence

```text
pyamplicol export-recurrence LC_DIR -o FILE [OPTIONS]
```

Writes the recurrence programs of a leading-color artifact to a JSON file
([Recurrence export format](recurrence-export.md)). It shows progress on a
terminal only.

| Option | Default | Meaning |
|---|---|---|
| `-o FILE`, `--output FILE` | required | the output file; an existing file is replaced only when the export succeeds |
| `--process ID` | every process, alias and group member | export one process; repeat |
| `--color-flow ID` | every flow | export one stable color-flow ID of every selected process; repeat |
| `--model-parameters FILE` | none | a JSON parameter mapping applied first |
| `--reference-points FILE` | none | a JSON batch of points (or a map from process key to batch) for binary64 reference values |
| `--indent N` | compact | indent the JSON by `N` spaces |
| `--json` | off | print the completion summary as JSON |
| `--color MODE` | `auto` | as for every command |

## model inspect

```text
pyamplicol model inspect [SOURCE] [OPTIONS]
```

Summarizes a built-in, JSON, UFO or compiled model: its source, its
capabilities and its counts. `SOURCE` sets `model.source`. Options: those of
[Model](#model).

## model compile

```text
pyamplicol model compile [SOURCE] [OUTPUT] [OPTIONS]
```

Writes a compiled model (`.pyAmplicol-model.json`), or a prepared model with
compiled kernels when `OUTPUT` ends with `.pyamplicol-model`. A compiled-model
output that ends neither with `.pyAmplicol-model.json` nor with
`.compiled-model.json`, in any letter case, gets `.pyAmplicol-model.json`
appended. Options: those of
[Model](#model), [Output and generation](#output-and-generation),
[Validation](#validation), [One-loop generation](#one-loop-generation)
without `--r2-strategy` and `--loop-reduction`, and
[Execution and evaluator](#execution-and-evaluator) without
`--execution-mode`, `--batch-size` and `--output-chunk-size`. The evaluator
options need a `.pyamplicol-model` output. Guide: [Models](../user/models.md).

## model processes

```text
pyamplicol model processes [PROCESS] [OPTIONS]
```

Lists the concrete processes of a request without generating them. Options:
those of [Model](#model) and [Process](#process). The command has no
`--execution-mode`: for a JSON or UFO model without a prepared kernel pack,
which the default execution mode needs, add
`--set evaluator.execution_mode=compiled`.

## config template

```text
pyamplicol config template [OUTPUT] [--force] [--json] [--color MODE]
                           [--fields-description-help]
```

Writes the annotated template of every run-card field to `OUTPUT` (default
`pyamplicol.toml`). An existing file is refused unless `--force` is given.

## config resolve

```text
pyamplicol config resolve CARD [--set PATH=VALUE] [--json] [--color MODE]
                          [--fields-description-help]
```

Shows the requested settings of `CARD`, the effective ones and every
adjustment between them, without running anything. `--set` applies as for
the other commands.

## examples list, examples copy, examples run

```text
pyamplicol examples list [--json] [--color MODE] [--fields-description-help]
pyamplicol examples copy DESTINATION [--force] [--json] [--color MODE]
                         [--fields-description-help]
pyamplicol examples run NAME [--set PATH=VALUE] [--json] [--color MODE]
                        [--fields-description-help]
```

| Command | Meaning |
|---|---|
| `examples list` | the shipped cards with their action and description |
| `examples copy DESTINATION` | copy every card with its data and models into a folder; `--force` writes into an existing one |
| `examples run NAME` | run one card (`NAME` without `.toml`) in a workspace in the user cache, or in `PYAMPLICOL_EXAMPLE_CACHE`; a second run of a generation card needs `--set generation.mode=replace` |

`examples run` lists the available names in its `--help`;
`all_options` is the template, not a card to run
([Examples](../user/examples-gallery.md)).

## profiling-campaign copy

```text
pyamplicol profiling-campaign copy DESTINATION [OPTIONS]
```

Copies the profiling campaign into `DESTINATION`
([Profiling campaigns](../user/profiling-campaigns.md)).

| Option | Meaning |
|---|---|
| `--force` | overwrite the managed template files and reset the campaign's results; other files and recorded installations are kept (stop a running campaign first) |
| `--local-amplicol PATH` | record a complete original AmpliCol checkout as the campaign's default |
| `--local-madgraph PATH` | record a complete MadGraph installation as the campaign's default |
| `--json`, `--color MODE`, `--fields-description-help` | as for every command |

## doctor, self-test

```text
pyamplicol doctor [--json] [--color MODE] [--fields-description-help]
pyamplicol self-test [--json] [--color MODE] [--fields-description-help]
```

`doctor` checks the installation: Python, the model assets, the native
libraries and SDK, the Symbolica license and the compilers. `self-test` also
evaluates shipped tree-level and one-loop processes against stored reference
values. Both exit with code 1 when a check fails
([Troubleshooting](../user/troubleshooting.md)).

## request-symbolica-trial-license, request-symbolica-hobbyist-license

```text
pyamplicol request-symbolica-trial-license [--name NAME] [--email EMAIL]
    [--organization ORG] [--yes] [--json] [--color MODE]
pyamplicol request-symbolica-hobbyist-license [--name NAME] [--email EMAIL]
    [--yes] [--json] [--color MODE]
```

Sends a license request to Symbolica; the key arrives by email. A missing
field is asked for on a terminal, and `--yes` skips the confirmation. Without
a terminal, and with `--json`, every field and `--yes` are required.
[Symbolica and licensing](../user/symbolica-and-licensing.md) says which
license you need.

## Options that are refused

`--loop-engine`, `--stability-higher`, `--stability-relative-tolerance`,
`--stability-absolute-tolerance` and `--verify-successful` are recognized
and refused, with the reason and the remedy: delete the setting. A one-loop
evaluation gives its accuracy estimate through the stability checks above
and leaves a higher arithmetic to you (`--arithmetic`).
