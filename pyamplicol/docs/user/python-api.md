---
title: Python
parent: Interfaces
nav_order: 2
description: "Generate, load and evaluate tree-level, one-loop and loop-induced matrix elements from Python."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Python

Everything the command line does is available from Python, with the results
as Python objects: you generate an artifact (the directory that holds a
process ready for evaluation), load one of its processes into a `Runtime`, and
evaluate it on phase-space points. This page shows the calls in the order you
use them; the guides explain the choices behind each argument.

## The main objects

| Object | What it does |
|---|---|
| `ModelSource` | selects a model: `built_in_sm()`, `built_in_sm_heft()`, or `from_path(...)` for a shipped model, a JSON model or a UFO directory |
| `RunConfig`, `ColorConfig`, ... | the settings of a run card, as Python objects with the same names |
| `generate` (or `Generator`) | generates an artifact from a process request |
| `Runtime` | one process of an artifact, loaded and ready to evaluate |
| `CorrelatorConfig`, `ColorCorrelator`, `CorrelatedRequest` | declare and request spin and color correlations |
| `VirtualRescuePolicy`; `pyamplicol.api.VirtualStabilityChecks` | control the accuracy of one-loop values |
| `BenchmarkRunner`, `BenchmarkConfig` | time an artifact or a loaded runtime |

Every name in this table except `VirtualStabilityChecks` is imported from
`pyamplicol` directly.

## Generate an artifact

`generate` takes a process in MadGraph syntax, an output directory and a
model. Settings that would go into a run card go into a `RunConfig`; without
one, the defaults apply (leading color for a tree-level process):

```python
from pyamplicol import ColorConfig, ModelSource, RunConfig, generate

sm = ModelSource.built_in_sm()
full = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
result = generate("u u~ > g g", "artifacts/py_tree", model=sm, config=full,
                  mode="replace")
print(result.output.name, f"{result.statistics.wall_seconds:.1f} s")
# py_tree 1.9 s
```

`mode="replace"` overwrites an existing directory; the default, `"error"`,
refuses to. The returned `GenerationResult` gives the absolute `output` path,
the generated `processes`, and in `statistics` the time and the peak memory
of the generation.

The fields of `RunConfig` are the sections of the run card, with the same
names and values ([Run card](configuration.md)). A whole run card, given as a
path or as a dictionary, is read by `pyamplicol.config.resolve_config`, whose
result `generate` also accepts as `config`. To see the concrete processes of
a request without generating anything, use `Generator(config).plan(...)`:

```python
from pyamplicol import Generator

plan = Generator(full).plan("p p > g g", model=sm)
print(len(plan.concrete_processes), plan.concrete_processes[0].expression)
# 6 d d~ > g g
```

Several named processes go into one artifact as a `ProcessSet`:

```python
from pyamplicol import ProcessRequest, ProcessSet

processes = ProcessSet(requests=(
    ProcessRequest.parse("u u~ > g g", name="uu_gg"),
    ProcessRequest.parse("g g > g g", name="gg_gg"),
))
generate(processes, "artifacts/py_two", model=sm, config=full, mode="replace")
```

Other models come from `ModelSource.from_path`, with a restriction card as in
MadGraph; `compile()` returns a compiled model that several generations can
share ([Models](models.md)).

UFO models execute Python code when they are loaded. Load only models you
trust.
{: .warning }

## Evaluate a tree-level process

`Runtime.load` loads one process of an artifact. Momenta are in GeV and come
as a batch: one list per phase-space point, one `[E, px, py, pz]` per
particle, incoming particles first, in the order of the process you load.
`evaluate` returns one complex number per point, whose real part is the
squared matrix element: summed over final-state and averaged over
initial-state helicities and colors, with the symmetry factor of identical
final-state particles
([Evaluating matrix elements](runtime-and-selectors.md#what-a-value-contains)).

```python
from math import sqrt
from pyamplicol import Runtime

def point(m, energy=500.0):
    """A 2 -> 2 point at 1 TeV; m is the mass of both final-state particles."""
    p = sqrt(energy**2 - m**2)
    return [[energy, 0, 0, energy], [energy, 0, 0, -energy],
            [energy, 0.6 * p, 0, 0.8 * p], [energy, -0.6 * p, 0, -0.8 * p]]

tree = Runtime.load("artifacts/py_tree")    # from "Generate an artifact"
print(tree.evaluate([point(0.0)])[0])
# (9.46764566762281+0j)
```

Momenta are physical: every entry point, binary64 or exact (higher
precision), refuses a point whose energies are not finite and positive, since
a massless quark source fed a negated momentum is the crossed state rather
than zero.

For an artifact with several processes, name the one you want with
`process=`: its name, its identifier, or its expression, also with the
particles of each side in another order. `model_parameters={...}` sets model
parameters at load time. Other calls on a tree-level runtime:

| Call | What it does |
|---|---|
| `evaluate_resolved(points)` | the value per helicity and per color component (per color flow at leading color); `.total()` sums them |
| `evaluate(points, helicities=[...], color_flows=[...])` | the sum over the selected helicities and color flows only |
| `evaluate_orders(points)` | the value split by squared coupling order |
| `evaluate_graded(points)` | the value split by power of $$N_c$$ (strict or graded artifacts) |
| `evaluate(points, precision=32)` | the value with 32 digits, where the artifact keeps its exact evaluators |
| `set_model_parameters({...})` | changes model parameters and everything that depends on them |

At leading color each color flow can be selected:

```python
from pyamplicol import ModelSource, Runtime, generate

generate("u u~ > g g", "artifacts/py_tree_lc", model=ModelSource.built_in_sm(),
         mode="replace")
lc = Runtime.load("artifacts/py_tree_lc")
for flow in lc.physics.color_flow_ids:
    print(flow, lc.evaluate([point(0.0)], color_flows=[flow])[0].real)
# flow:2,3,4,1 0.15025064637097335
# flow:2,4,3,1 12.170302356048834
```

[Evaluating matrix elements](runtime-and-selectors.md) explains momenta,
parameters, selections and precision in full, and [Color](color.md) the color
accuracies.

## Evaluate a one-loop process

A one-loop request is a process with the correction in brackets, as in
MadGraph: `[QCD]` for the virtual correction of a process with a tree-level
amplitude, `[noborn=QCD]` for a loop-induced process. The model must contain
the one-loop counterterms; `loop_sm` is shipped with pyAmpliCol. Its
`no_widths` restriction sets the widths to zero: a top quark with a width
inside the tree-level currents is refused (`coloured-width`) in the default
scheme, real masses on shell.

```python
from math import sqrt
from pyamplicol import ModelSource, Runtime, generate

def point(m, energy=500.0):
    p = sqrt(energy**2 - m**2)
    return [[energy, 0, 0, energy], [energy, 0, 0, -energy],
            [energy, 0.6 * p, 0, 0.8 * p], [energy, -0.6 * p, 0, -0.8 * p]]

loop_sm = ModelSource.from_path("loop_sm", restriction="no_widths")
generate("g g > t t~ [QCD]", "artifacts/py_loop", model=loop_sm, mode="replace")
loop = Runtime.load("artifacts/py_loop", threads=2)
result = loop.evaluate([point(173.0)], mu_r2=1000**2)
born, virtual = result.born_values[0][0], result.values[0][0]
print(born, virtual.finite, virtual.single_pole, virtual.double_pole)
# 2.1999075333190716 0.7171999700928999 -0.5676332035131346 -0.24788932005716266
```

`mu_r2` is the squared renormalization scale $$\mu_R^2$$ in GeV², one value
or one per point. The result is a `VirtualEvaluation`:

| Attribute | Content |
|---|---|
| `values[i][k]` | the virtual correction of point `i` and squared coupling order `k`, as `LaurentCoefficients(finite, single_pole, double_pole)`: the coefficients of $$\epsilon^0$$, $$\epsilon^{-1}$$, $$\epsilon^{-2}$$ |
| `sectors[k]` | the squared coupling order of index `k` of `values` |
| `born_values[i][k]`, `born_orders[k]` | the Born of point `i` and its squared coupling orders (empty for a loop-induced process) |
| `statuses[i]` | `"success"`, `"rescued"`, `"best-effort"` or `"failed"` |
| `stability[i]` | the accuracy estimate of point `i`, when checks were requested |
| `contribution` | `"virtual"` or `"loop-induced"` |

A loop-induced process returns $$\lvert \mathcal{M}^{(1)} \rvert^2$$ in the
same type:

```python
induced_model = ModelSource.from_path("loop_sm")
generate("g g > h h [noborn=QCD]", "artifacts/py_loop_induced",
         model=induced_model, mode="replace")
induced = Runtime.load("artifacts/py_loop_induced")
value = induced.evaluate([point(125.0)], mu_r2=1000**2)
print(value.contribution, value.values[0][0].finite)
# loop-induced 3.2293614476584975e-05
```

[One-loop matrix elements](one-loop.md) explains what the Laurent
coefficients contain (counterterms, the split of the poles into ultraviolet
and infrared parts, conventions) and how to choose helicities and color
accuracy at one loop.

### Accuracy of one-loop values

A one-loop value comes without an accuracy estimate unless you ask for one.
`stability_checks=` measures the accuracy: the recommended checks evaluate
each point again in a rotated frame and with the loop reduction reversed on
rescaled inputs, and report the deviation as a relative estimate.

```python
# continues "Evaluate a one-loop process"
from pyamplicol.api import VirtualStabilityChecks

checks = VirtualStabilityChecks(rotations=1, reduction_direction=True,
                                rescaled=True)
checked = loop.evaluate([point(173.0)], mu_r2=1000**2, stability_checks=checks)
print(f"{checked.stability[0].relative:.0e}")
# 4e-14
```

`stability=` with a `VirtualRescuePolicy` also acts on the estimate: a point
that misses the target (relative $$10^{-5}$$ by default) is evaluated again in
double-double, then in arbitrary precision, until it meets the target or the
last level is reached.

```python
from pyamplicol import VirtualRescuePolicy

rescued = loop.evaluate([point(173.0)], mu_r2=1000**2,
                        stability=VirtualRescuePolicy())
print(rescued.statuses)
# ('success',)
```

The rescue policy exists in Python only; the command line, the run card and
the C, C++, Fortran and Rust interfaces return the estimate and leave a re-
evaluation in higher precision to the caller.

When no method accepts a point, `on_failure=` decides: `"best-effort"` (the
default) returns the best value with the status `"best-effort"`, `"return"`
returns the point as `"failed"`, and `"raise"` raises an `EvaluationError`.
All controls, their defaults and their costs are on
[Numerical stability](one-loop-stability.md).

Stability checks and a rescue policy cost one or more extra evaluations per
point. Turn them off when you time a process.
{: .warning }

### Runtime options

The options of a one-loop runtime are keywords of `Runtime.load`, which apply
to every call. Most of them (reduction backend, target accuracy, arithmetic,
stability checks, lane rescue) are also keywords of `evaluate`, which apply
to one call; `threads` is set at load only. The same options can come from a
runtime-options file, the `[evaluation]` table of a run card, which the
command line and the C, C++, Fortran and Rust interfaces read the same way;
keywords override the file.

```python
options = "[evaluation]\nthreads = 2\n"   # a path, a TOML text or a dictionary
two_threads = Runtime.load("artifacts/py_loop", options=options)
print(two_threads.inspect()["runtime_options"]["threads"])
# 2
```

`threads=N` bounds every native thread pool of the runtime to `N` threads;
without it, the `RAYON_NUM_THREADS` environment variable or else every core
is used. The values do not depend on the number of threads.
`runtime.inspect()` describes the loaded process as a dictionary; its
`"runtime_options"` entry lists every option in effect. The options are listed
in [Run card](configuration.md#runtime-options).

## Spin and color correlations

Declare correlations at generation with `correlators=`, then evaluate them by
name:

```python
from pyamplicol import (
    ColorConfig, ColorCorrelator, CorrelatorConfig, ModelSource, RunConfig,
    Runtime, generate,
)

dipole = CorrelatorConfig(
    color_correlations=(ColorCorrelator.dipole("T13", 1, 3),))
generate("g g > g g", "artifacts/py_correlated", model=ModelSource.built_in_sm(),
         config=RunConfig(action="generate", color=ColorConfig(accuracy="full")),
         correlators=dipole, mode="replace")
gg = Runtime.load("artifacts/py_correlated")
gg_point = [[500, 0, 0, 500], [500, 0, 0, -500],
            [500, 300, 0, 400], [500, -300, 0, -400]]
print(gg.evaluate_correlated([gg_point], color_correlation="T13")[0].real)
# -686.6001038726932
```

The same declarations serve one-loop and loop-induced processes.
[Spin and color correlations](correlations.md) covers spin vectors, higher
orders, the automatic catalog and precision.

## Checks, grouping, export and timing

| Task | Call | Guide |
|---|---|---|
| check the poles and gauge invariance of a one-loop request | `pyamplicol.api.check(card_or_artifact, points=3)`: a run card, or an artifact however it was generated | [One-loop matrix elements](one-loop.md) |
| find subprocesses with equal matrix elements | `group_processes(artifact)` | [Process grouping](process-grouping.md) |
| keep the warm state of an on-the-fly runtime | `runtime.save(path)`, then `runtime.load_cache(path)` in a later program | [Execution modes and backends](generation-modes-and-evaluators.md#saving-an-otf-warm-cache) |
| export the recurrence programs of a leading-color process | `runtime.export_recurrence()` | [Recurrence export format](../reference/recurrence-export.md) |
| time a runtime | `BenchmarkRunner(BenchmarkConfig(...)).run(runtime, points=...)` | [Profiling](profiling-and-benchmarking.md) |

A crossed flavour-union member cannot be loaded; export it from its loaded
template with `export_recurrence(crossed_member=member_id)`
([crossed members](../reference/recurrence-export.md#crossed-flavor-union-members)).

For example, timing the tree-level runtime `tree` of "Evaluate a tree-level
process" at its point `point(0.0)` for about half a second:

```python
# continues "Evaluate a tree-level process"
from pyamplicol import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(target_runtime=0.5, batch_size=16)
timing = BenchmarkRunner(config).run(tree, points=[point(0.0)] * 16)
print(f"{timing.wall_time_per_point:.1e} s per point")
# 2.0e-06 s per point
```

A one-loop runtime is timed as you loaded it: load it with
`reduction_unchecked=True` and `threads=1` to time what `pyamplicol profile`
times, the unchecked reduction on one core
([Profiling](profiling-and-benchmarking.md#python-api)).

## Errors and warnings

Every error pyAmpliCol raises derives from `PyAmpliColError`. Catch the
narrowest type you can handle:

| Exception | Raised when |
|---|---|
| `ConfigurationError` | a setting is unknown or invalid |
| `ModelError` | a model cannot be loaded or compiled |
| `GenerationError` | a request cannot be generated; a refused one-loop request carries its refusal key in `key` |
| `NoTreeDiagramError`, `RequestFilterError` | a tree-level request has no diagram, or its settings remove every diagram (both are `GenerationError`) |
| `ArtifactError` | an artifact is incomplete or damaged |
| `CompatibilityError` | an artifact or a call does not fit this build, this platform or this process type |
| `EvaluationError` | an evaluation cannot be done; `ProcessSelectionError` when `process=` matches no process or several |
| `DependencyError` | a native library or dependency cannot be loaded, for example `NativePlatformError` for a too old glibc |

A process written in MadGraph syntax that pyAmpliCol does not serve (a decay
chain, `[real=QCD]`, ...) raises a `PyAmpliColError` with the key
`madloop-syntax`. Every refusal key and its remedy is listed in
[Refusals and errors](../reference/refusals-and-errors.md).

Numerical problems of single points do not raise by default: a one-loop
result lists them in `result.warnings`, and `result.emit_warnings()` turns
them into one Python warning (`NumericalAccuracyWarning`). Nothing is printed
per point.

## Garbage collector

Evaluation calls pause Python's cyclic garbage collector while they run, which
makes repeated calls faster and changes no value. Set the environment variable
`PYAMPLICOL_GC_PAUSE=0` to leave the collector alone.

## Using Symbolica in the same program

pyAmpliCol uses Symbolica and reserves some of its symbols. If your program
also loads Symbolica expressions or states itself, call
`pyamplicol.reserve_symbols()` before doing so
([Symbolica and licensing](symbolica-and-licensing.md)).

## Limits

- A `Runtime` keeps state (parameters, warnings): do not call one runtime
  from several threads at once; load one runtime per thread.
- An artifact is read only by the pyAmpliCol version that wrote it
  ([Process artifacts and portability](artifacts-and-portability.md#artifacts-and-prepared-models-of-earlier-builds)).
- Artifacts contain executable code: load only artifacts you generated or
  received through a channel you trust.

## See also

- [Run card](configuration.md): every setting of `RunConfig`.
- The runnable scripts in
  [`examples/python`](https://github.com/MadGraphTeam/pyamplicol/tree/main/examples/python),
  among them a complete one-loop walkthrough.
- [C, C++, Fortran and Rust](native-apis.md): the same runtime without Python.
