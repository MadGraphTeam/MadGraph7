---
title: Execution modes and backends
parent: Guides
nav_order: 5
description: "Choose how an artifact is built and run: the execution modes recurrence, compiled, on-the-fly and eager, the evaluator backends JIT, C++ and assembly, on-the-fly warm-up and saved caches, generation validation."
redirect_from:
  - /user/lc-workloads-and-execution-modes/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Execution modes and backends

When `pyamplicol generate` builds an artifact (the generated process
directory), it makes two independent choices. The *execution mode* decides
how the work of a process is organized and when it is prepared: at
generation, or at the first evaluation. The *evaluator backend* decides how
the expressions become machine code. Neither changes the physics: every mode
and backend returns the same values, up to rounding. The defaults, `auto` and
JIT, suit most work; this page tells you when to choose otherwise.

## Choose an execution mode

| Mode | What generation stores | Choose it for |
|---|---|---|
| `recurrence` | an ordered recipe for building and combining the currents of the recursion | general use: what `auto` takes for a tree-level request |
| `compiled` | machine code for the whole process | a model without a prepared model; strict and graded color; backend experiments |
| `on-the-fly` (OTF) | a compact recipe; the evaluation for a selection is built at its first use | high-multiplicity LC work where one selection is evaluated many times |
| `eager` | a list of calls to prepared model kernels | existing eager workflows only |

The default, `auto`, takes `recurrence` for a tree-level request (on a JSON or
UFO model without a [prepared model](#prepared-models) that request is
refused: pass `--execution-mode compiled` or prepare the model), `compiled`
for strict or graded color ([Color](color.md#strict-expansion)), and the
one-loop engine (recorded as `loop_recurrence`) for a one-loop request, which
takes no other mode. Set the mode and the backend in the `[evaluator]` table
of the run card:

```toml
[evaluator]
execution_mode = "compiled"  # auto (default), recurrence, compiled, on-the-fly
                              # or eager
backend = "jit"             # jit (default), cpp, asm
```

or on the command line:

```sh
pyamplicol generate "u u~ > g g" artifacts/uu_gg_compiled --model built-in-sm \
  --execution-mode compiled --backend jit
```

The modes give the same values:

```python
from pyamplicol import ModelSource, RunConfig, Runtime, generate
from pyamplicol.config import EvaluatorConfig

point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
for mode in ("recurrence", "compiled", "on-the-fly"):
    config = RunConfig(action="generate",
                       evaluator=EvaluatorConfig(execution_mode=mode))
    generate("u u~ > g g", f"artifacts/uu_gg_{mode}",
             model=ModelSource.built_in_sm(), config=config, mode="replace")
    runtime = Runtime.load(f"artifacts/uu_gg_{mode}")
    print(runtime.execution_mode, runtime.evaluate([point])[0].real)
# recurrence 12.320553002419807
# compiled 12.320553002419812
# on-the-fly 12.320553002419809
```

Use a different output directory for each mode you compare: an artifact is
one finished process, not a folder to mix plans in.

### Recurrence

Recurrence stores the recursion of currents as a compact recipe and runs it
through the prepared kernels of the model. It serves LC, NLC and full color,
every selection at evaluation, the FFT color contraction and the
coupling-order split. It needs a [prepared model](#prepared-models),
which the built-in models ship.

Large batches of points are cut into tiles to bound the temporary memory:

```toml
[evaluator.recurrence]
point_tile_size = 1024          # most points per tile (default)
workspace_mib = 256             # target workspace per tile, in MiB (default)
```

`workspace_mib` is a target, not a limit: the runtime makes tiles smaller to
approach it, but always allocates what one point needs. Use an external
watchdog if you need a hard memory limit.

### Compiled

Compiled mode turns the whole process into machine code at generation. It
costs more generation time and lets the compiler optimize across the whole
process. It starts from any model, a raw JSON or UFO model included, without
a prepared model, and it is the mode of strict and graded color and of
correlations. The shipped card `generate_pp_zjj_from_ufo_sm.toml` uses it.

### Eager

The eager mode is deprecated: it receives no new capability, and what it does
not serve is refused with a typed error. Use recurrence, compiled or
on-the-fly for new work.
{: .warning }

Eager mode stores a table of calls to the prepared kernels and needs a
prepared model; an eager artifact carries the kernels it uses. It refuses,
with an error that names the modes that serve them:

- a selection of color sectors other than the leading sectors $$0, \dots, k-1$$,
  and sector subsets with folded or closed gluon traces;
- processes whose trees close external gluons into a color singlet beside
  two or more open color lines, close a trace of three or more gluons, close
  two or more traces beside an open line or three or more in all, or exchange
  a color singlet between two quark lines through a vertex of gluons alone;
- the FFT contraction, strict and graded color, and one-loop requests;
- the split by squared coupling order (`evaluate_orders`, `--orders`).

### On-the-fly

An on-the-fly (OTF) artifact stores a compact recipe of the process. At the
first evaluation, the runtime builds the evaluation for the selection asked
for (a *family*: for example one LC color flow summed over all helicities)
and keeps it for the next calls. This moves the cost of building from
generation to the first use, and keeps the artifact small at high
multiplicity.

- OTF is built for LC with one selected flow summed over helicities, and
  serves all flows at one selected helicity as well. NLC and full color work
  at low multiplicity; their first build grows fast with the number of
  partons.
- OTF evaluates in binary64 only (`precision=16`) and needs a prepared
  model.
- It has no stored LC flow layout and refuses a selection at generation:
  the selection at evaluation defines what is built.
- `evaluator.optimization.cores` (`--cores`) sets how many workers build a
  family; it does not set the threads of later evaluations.

[On-the-fly warm-up and caches](#on-the-fly-warm-up-and-caches) explains how
to control the first build and keep it.

### Correlated generation

Declaring [spin and color correlations](correlations.md) at generation
overrides part of these choices: a tree-level correlated artifact uses the
compiled mode, the complete color basis and the direct contraction, with
numerical current reuse off, whatever the run card asks. The requested color
accuracy still decides the color matrices. A selection at generation and the
`append` output mode are refused.

## Prepared models

Recurrence, on-the-fly and eager run the kernels of a *prepared model*,
a file ending in `.pyamplicol-model` that holds the compiled model and one
compiled set of local kernels. The built-in models `built-in-sm`
and `built-in-sm-heft` ship one, which these modes use without any setting.
For any other model, prepare one once with `pyamplicol model compile`
([Models](models.md)) and pass it as the model, or use the compiled mode.

A missing or incompatible prepared model stops generation with an error: a
mode never falls back to another. A prepared model whose format numbers
differ from those of the installed pyAmpliCol is refused in every mode:
compile it again
([Process artifacts and portability](artifacts-and-portability.md#artifacts-and-prepared-models-of-earlier-builds)).

## Choose an evaluator backend

| Backend | What it produces | Target |
|---|---|---|
| `jit` (default) | machine code compiled directly by Symbolica's JIT | portable at optimization levels 1 and 2 |
| `cpp` | a generated C++ library, compiled with your C++ compiler | the machine's target |
| `asm` | a Symbolica assembly library | the machine's target |

Prepared JIT kernels always use optimization level 2; C++ and assembly are
mainly backends of the compiled mode. Generation with any backend
needs Symbolica; binary64 evaluation of the finished artifact does not
([Symbolica and licensing](symbolica-and-licensing.md)).

### JIT

```toml
[evaluator.jit]
optimization_level = 2          # 0 to 3 (default 2)
compress = "auto"               # true, false, or auto (default)
```

Levels 0 and 3 give target-native artifacts for experiments on one machine.
Compression shares repeated arithmetic: it gives smaller code at the cost of
extra calls. `auto` turns it on for the compiled mode at level 2 and off
elsewhere. Either choice can be faster, so time both with
[`profile`](profiling-and-benchmarking.md) for an important workload; force
one with `--jit-compress` or `--no-jit-compress`.

### C++

```toml
[evaluator.cpp]
optimization = "O3"             # compiler optimization (default)
native_arch = false             # true: use and record the host's CPU features
```

The default generates portable C++ code. With `native_arch = true` the
artifact uses the instructions of the host and records them; a machine that
lacks them refuses to load it. `compiler` names the compiler executable, and
`extra_flags` accepts only flags that cannot add instruction-set
requirements.

### Assembly

The assembly backend writes Symbolica's assembly evaluator. Like C++, it is
mainly a backend of the compiled mode and is tied to the machine's target.

Where an artifact can go after generation is shown by `inspect` as its
`target`: `portable-64le` (any 64-bit little-endian host, x86-64 or AArch64)
for a compiled artifact with JIT at level 1 or 2,
and for recurrence and on-the-fly artifacts built on a prepared model with JIT kernels;
the machine's target for JIT levels 0 and 3, C++ and assembly.
[Process artifacts and portability](artifacts-and-portability.md) explains
moving artifacts between machines.

## On-the-fly warm-up and caches

An OTF runtime starts *cold*. The first evaluation of a selection builds its
family, which can take much longer than an evaluation at high multiplicity,
and later calls with the same selection reuse it. Plan the first build as a
step of its own: call `warm_up`, keep the runtime loaded, and save the result
to disk if another program will need it.

### Explicit OTF warm-up

`warm_up` builds the family of a selection and evaluates exactly one point,
in binary64. It takes the selectors of `evaluate`. The examples of this
section use a small OTF artifact:

```sh
pyamplicol generate "g g > g g" artifacts/otf_gg_gg --model built-in-sm \
  --execution-mode on-the-fly
```

```python
from pyamplicol import Runtime

point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
runtime = Runtime.load("artifacts/otf_gg_gg")
flow = runtime.physics.color_flow_ids[0]
result = runtime.warm_up([point], color_flows=[flow], n_cores=2)
print(result.already_warm, result.warmed_query_count)
# False 16
```

The 16 queries built are the 16 helicities of the flow.

- The batch holds exactly one point, and `precision` is 16; anything else is
  refused.
- Without `helicities=`, the helicities are summed; without `color_flows=`,
  the flows are. At NLC and full color only helicities can be selected.
- `n_cores` limits the workers of this build only (default: the artifact's
  `evaluator.optimization.cores`). It is not saved and does not change later
  evaluations.
- `progress` is optional; it reports four stages (preparing the process,
  building the family, finalizing it, evaluating the point) with the memory
  in use where the platform reports it.
- The returned `WarmUpResult` gives `already_warm`, the number of queries of
  the family and how many were built now, the elapsed time and the memory.

Repeating the warm-up of a warm selection builds nothing and evaluates the
point again. An ordinary `evaluate` builds the same family when it is
needed, so the warm-up is optional; it makes the cost visible. The shipped
script `python/otf_pp_zjj_warm_up.py` of the example workspace shows a
warm-up with a progress display, after `pyamplicol generate --card otf_pp_zjj.toml`.

### Cold, warm, replaced, and cleared

A loaded OTF runtime keeps one family, the last one built:

| Action | Afterwards |
|---|---|
| load the artifact | cold: no family |
| `warm_up` or `evaluate` with selection A | A is kept |
| evaluate selection A again | A is reused |
| warm up or evaluate selection B | B replaces A |
| change model parameters | the family is kept; the next call uses the new values |
| `runtime.save(path)` | the family is written to a file; the runtime is unchanged |
| `runtime.load_cache(path)` on a freshly loaded runtime | the saved family is restored without building it |
| `runtime.clear()` | cold again; the artifact and the model parameters stay loaded |

The family lives in one runtime object. Each `pyamplicol` command loads its
own runtime, so a second command starts cold: keep one Python or native
runtime alive across the calls that should share the family, or save it.
There is no setting to keep several families.

### Saving an OTF warm cache

`save(path)` writes the family the runtime holds; `load_cache(path)`
restores it into a runtime loaded from the same artifact, in the same or a
later program (here the artifact `artifacts/otf_gg_gg` of the warm-up above):

```python
from pyamplicol import Runtime

point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
runtime = Runtime.load("artifacts/otf_gg_gg")
selection = {"color_flows": [runtime.physics.color_flow_ids[0]]}
runtime.warm_up([point], **selection)
runtime.save("gg.otf-cache")

restored = Runtime.load("artifacts/otf_gg_gg")
restored.load_cache("gg.otf-cache")
report = restored.warm_up([point], **selection)
print(report.already_warm, report.warmed_query_count)
# True 0
print(restored.evaluate([point, point], **selection)[0].real)
# 1.4225140273605525
```

- Restore the cache before the first evaluation, and evaluate with the same
  selection as when it was saved: the cache holds work done, not defaults
  for later calls.
- The cache needs the artifact it came from; it is not a standalone export.
  A cache of another artifact or format is refused, and the runtime keeps
  what it held.
- New momenta and batch sizes are fine; the restoring runtime keeps its own
  model parameters.
- The path names a file in an existing directory. Saving again replaces it;
  a failed save leaves the previous file intact.
- A cache holds the last family only, not earlier ones, and never an
  unfinished build.

The C, C++, Fortran and Rust interfaces have the same warm-up, save and
restore ([On-the-fly warm-up and caches](native-apis.md#on-the-fly-warm-up-and-caches)).

## Specialize generation to a selection

A complete artifact answers every selection at evaluation. If a production
run uses one known color flow or helicity only, generation can leave out
the rest; the artifact is then smaller and faster, and cannot answer another
selection. Two `[process]` fields do this, in the recurrence, compiled and
eager modes:

```toml
[process]
entries = [{ expression = "u u~ > g g g" }]
selected_color_sector_ids = [0]           # keep one color sector
# selected_source_helicities = { "1" = -1, "2" = 1, "3" = -1, "4" = 1, "5" = -1 }
```

`selected_color_sector_ids` are zero-based sectors of the generation's
leading-color plan, ordered by `reference_color_order`; they are not the
one-based flow numbers of `--color-flow`. `selected_source_helicities` maps
leg labels, counted from 1 (`"1"`, `"2"`, ...), to helicities. `inspect` then reports the coverage as `selected`
and the runtime selectors as `generation-specialized`. Take the shipped
cards `benchmark_z6g_generation_specialized_*.toml` as worked examples
rather than guessing sector numbers.

On-the-fly artifacts refuse these fields. The `all-flow-union` layout refuses
them in the compiled and eager modes, and refuses `process.max_color_sectors`
in every mode. Keep generation complete until a measured workload justifies
a specialized artifact.

## Generation validation

Generation checks what it built before it writes the artifact. Structural
checks of the artifact (schema, references, sizes, digests) always run.
The numerical checks are set in `[generation.validation]`:

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `true` | compare the generated evaluators with the symbolic construction |
| `samples` | `2` | number of sample points |
| `seed` | `12345` | seed of the sample points |
| `relative_tolerance`, `absolute_tolerance` | `1e-12`, `1e-300` | agreement required |
| `post_build_validation` | `false` | reopen the written artifact and evaluate it again |
| `max_resolved_components` | `1000000` | in the post-build validation of the compiled mode, the most components checked one by one; above it one slice is checked; `null`: all |

Post-build validation (`--post-build-validation`) is off because it can cost
more than the generation of a large process. For a one-loop request it also
keeps every generated subprocess in memory until the end, so a multiprocess
generation needs more memory with it. Turn it on when you want an immediate
check of the written artifact. The generation-time probes of loop-induced
processes (`--loop-induced-probes`) are described on
[One-loop matrix elements](one-loop.md).

## Numerical current reuse

Generation can search for currents that are equal, opposite or zero and
compute them once. The search uses high-precision probes, which cost
generation time, so it is off by default. Turn it on with
`--numerical-current-reuse`, or in the run card:

```toml
[generation.relation_discovery]
mode = "certified-reuse"        # off (default), diagnostic, certified-reuse
```

`certified-reuse` applies a relation only after an independent check
confirms it, and warns once when it applies a relation that has numerical
evidence but no structural proof. `diagnostic` records the relations without
using them. The values do not change, and the search may find nothing. It
runs in the recurrence, compiled and eager modes; OTF and correlated
artifacts do not use it. The probe settings are listed in the
[Run card](configuration.md).

## Decision guide

| Goal | Choice |
|---|---|
| A first artifact with a built-in model | the defaults: `auto` and JIT |
| A JSON or UFO model without a prepared model | compiled, or prepare the model first |
| Strict or graded color | compiled (chosen by `auto`) |
| Spin and color correlations | declare them; generation picks compiled |
| A compact high-multiplicity LC artifact, one selection evaluated many times | on-the-fly with an explicit warm-up |
| An artifact to move to other machines | JIT at level 1 or 2 (compiled), or recurrence or on-the-fly on a prepared model with JIT kernels |
| Experiments on one machine | compiled with JIT level 3, C++ (also with `native_arch`) or assembly, timed against the default |
| A quick check of the written artifact | `--post-build-validation` |

The example workspace (`pyamplicol examples copy DIR`) holds matched cards
for the same LC workload, `u u~ > Z` with six gluons, in three modes:
`qq_z6g_recurrence_jit_o2.toml`, `qq_z6g_compiled_jit_o3.toml` and
`qq_z6g_eager_jit_o2.toml`. Generate and `profile` each to compare; at six
gluons each generation takes a while.

## Limits

- On-the-fly evaluates in binary64 only, keeps one family per runtime, and
  refuses a selection at generation.
- Recurrence, on-the-fly and eager need a prepared model and never fall back
  to the compiled mode.
- The eager mode refuses the requests listed under [Eager](#eager).
- Target-native artifacts (JIT levels 0 and 3, C++, assembly) load only on a
  compatible machine.

## See also

- [Color](color.md): the color accuracies, the FFT contraction and the LC flow layouts.
- [Evaluating matrix elements](runtime-and-selectors.md): selections at evaluation.
- [Profiling](profiling-and-benchmarking.md): time an artifact.
- [Process artifacts and portability](artifacts-and-portability.md): what an artifact holds and where it runs.
- [Run card](configuration.md#execution-mode-and-evaluator-backend): every `[evaluator]` and `[generation]` field.
