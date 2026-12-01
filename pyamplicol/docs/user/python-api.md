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

All names on this page are imported from `pyamplicol` unless stated otherwise.

## The main objects

| Object | What it does |
|---|---|
| `ModelSource` | selects a model: `built_in_sm()`, `built_in_sm_heft()`, or `from_path(...)` for a shipped name, a JSON model or a UFO directory |
| `RunConfig`, `ColorConfig`, ... | the settings of a run card, as Python objects with the same names |
| `generate` (or `Generator`) | generates an artifact from a process request |
| `Runtime` | one process of an artifact, loaded and ready to evaluate |
| `CorrelatorConfig`, `ColorCorrelator`, `CorrelatedRequest` | declare and request spin and color correlations |
| `VirtualStabilityChecks`, `VirtualRescuePolicy` | control the accuracy of one-loop values |
| `BenchmarkRunner` | times an artifact or a loaded runtime |

## Generate an artifact

`generate` takes a process in MadGraph syntax, an output directory and a
model. Settings that would go into a run card go into a `RunConfig`; without
one, the defaults apply (leading color for a tree-level process):

```python
from math import sqrt
from pyamplicol import ColorConfig, ModelSource, RunConfig, Runtime, generate

sm = ModelSource.built_in_sm()
full = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
result = generate("u u~ > g g", "artifacts/py_tree", model=sm, config=full,
                  mode="replace")
print(result.output.name, result.processes)
```

`mode="replace"` overwrites an existing directory; the default, `"error"`,
refuses to. The returned `GenerationResult` gives the absolute `output` path,
the generated `processes`, and in `statistics` the time and the peak memory
of the generation.

The fields of `RunConfig` are the sections of the run card, with the same
names and values ([Run card](configuration.md)). A whole run card, given as a
path or as a dictionary, is read by `pyamplicol.config.resolve_config`, whose
result `generate` also accepts as `config`. To look at the concrete processes
of a request without generating, use `Generator(config).plan(...)`:

```python
from pyamplicol import Generator

plan = Generator(full).plan("u u~ > g g", model=sm)
print([process.expression for process in plan.concrete_processes])
# ['u u~ > g g']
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

Other models come from `ModelSource.from_path`, with the restriction card as
in MadGraph; `compile()` returns a compiled model that several generations
can share ([Models](models.md)). UFO models execute Python code when they are
loaded: use only models you trust.

```python
loop_sm = ModelSource.from_path("loop_sm", restriction="no_widths")
```

## Evaluate a tree-level process

`Runtime.load` loads one process of an artifact. Momenta are given as a batch:
one list per phase-space point, one `[E, px, py, pz]` per particle, incoming
particles first, in the order of the process you name:

```python
def point(m, energy=500.0):
    """A 2 -> 2 point at 1 TeV; m is the mass of both final-state particles."""
    p = sqrt(energy**2 - m**2)
    return [[energy, 0, 0, energy], [energy, 0, 0, -energy],
            [energy, 0.6 * p, 0, 0.8 * p], [energy, -0.6 * p, 0, -0.8 * p]]

runtime = Runtime.load("artifacts/py_tree")
print(runtime.evaluate([point(0.0)])[0].real)
# 9.46764566762281
```

`evaluate` returns one complex number per point. For an artifact with several
processes, name the one you want with `process=` (its name, its identifier, or
its expression, also with the particles of each side in another order). Other
calls on the same runtime:

| Call | Returns |
|---|---|
| `evaluate_resolved(points)` | the value per helicity and per color component (per color flow at leading color); `.total()` sums them |
| `evaluate(points, helicities=[...], color_flows=[...])` | the sum over the selected helicities and color flows only |
| `evaluate_orders(points)` | the value split by squared coupling order |
| `evaluate_graded(points)` | the value split by power of $$\Nc$$ (strict or graded artifacts) |
| `set_model_parameters({...})` | changes model parameters, with everything that depends on them |
| `evaluate(points, precision=32)` | the value in arbitrary precision, with 32 digits, where the artifact keeps its exact evaluators |

At leading color each color flow can be selected:

```python
generate("u u~ > g g", "artifacts/py_tree_lc", model=sm, mode="replace")
runtime = Runtime.load("artifacts/py_tree_lc")
for flow in runtime.physics.color_flow_ids:
    print(flow, runtime.evaluate([point(0.0)], color_flows=[flow])[0].real)
# flow:2,3,4,1 0.15025064637097335
# flow:2,4,3,1 12.170302356048834
```

[Evaluation and selectors](runtime-and-selectors.md) explains selectors,
momenta, parameters and precision in full; [Color](color.md) the color
accuracies.

## Evaluate a one-loop process

A one-loop request is a process with the correction in brackets, as in
MadGraph: `[QCD]` for the virtual correction of a process with a tree-level
amplitude, `[noborn=QCD]` for a loop-induced process. The model must contain
the one-loop counterterms; `loop_sm` is shipped with pyAmpliCol:

```python
generate("g g > t t~ [QCD]", "artifacts/py_loop", model=loop_sm, mode="replace")
runtime = Runtime.load("artifacts/py_loop", threads=2)
result = runtime.evaluate([point(173.0)], mu_r2=1000**2)
print(result.born_values[0][0])
# 2.1999075333190716
print(result.values[0][0])
# LaurentCoefficients(finite=0.7171999700928999, single_pole=-0.5676332035131346, double_pole=-0.24788932005716266)
```

`mu_r2` is the squared renormalization scale $$\mu_R^2$$, one value or one
per point. The result is a `VirtualEvaluation`, indexed by point and then by
squared coupling order:

| Attribute | Content |
|---|---|
| `values[i][k]` | the virtual of point `i` and squared order `k`, as `LaurentCoefficients(finite, single_pole, double_pole)` in $$\epsilon$$ |
| `born_values[i][k]` | the Born of the same order (empty for a loop-induced process) |
| `sectors`, `born_orders` | the squared coupling orders of the two axes |
| `statuses[i]` | `"success"`, `"rescued"`, `"best-effort"` or `"failed"` |
| `stability[i]` | the accuracy estimate of point `i`, when checks were requested |
| `contribution` | `"virtual"` or `"loop-induced"` |

A loop-induced process returns the square of the loop amplitude, in the same
type:

```python
generate("g g > h h [noborn=QCD]", "artifacts/py_loop_induced",
         model=ModelSource.from_path("loop_sm"), mode="replace")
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
The recommended stability checks evaluate each point again in a rotated
frame and with the loop reduction reversed on rescaled inputs, and report the
relative deviation as an estimate:

```python
from pyamplicol import VirtualRescuePolicy
from pyamplicol.api import VirtualStabilityChecks

checked = runtime.evaluate([point(173.0)], mu_r2=1000**2,
                           stability_checks=VirtualStabilityChecks(1, True, rescaled=True))
print(f"{checked.stability[0].relative:.0e}")
# 4e-14
```

A rescue policy goes further: points whose estimate misses the target
(relative $$10^{-5}$$ by default) are evaluated again in double-double, then
in arbitrary precision, until they meet it or the last level is reached:

```python
rescued = runtime.evaluate([point(173.0)], mu_r2=1000**2,
                           stability=VirtualRescuePolicy())
print(rescued.statuses, rescued.rescue_counts)
```

A point that no configured method accepts is returned with its best
available value and the status `"best-effort"`, or failed, or raised, as
`on_failure=` (`"best-effort"`, `"return"`, `"raise"`) says. The checks and
the rescue cost one or more extra evaluations per point: never time a
benchmark with them. All controls, their defaults and their costs are on
[Numerical stability](one-loop-stability.md).

### Runtime options

The options of a one-loop runtime (reduction backend, target accuracy,
arithmetic, stability checks, threads, ...) are keywords of `Runtime.load`,
which apply to every call, and of `evaluate`, which apply to that call. The
same options can come from a runtime-options file, the `[evaluation]` table
of a run card, which the command line and the C, C++, Fortran and Rust
interfaces read the same way; keywords override the file:

```python
runtime = Runtime.load("artifacts/py_loop", options="[evaluation]\nthreads = 2\n")
print(runtime.inspect()["runtime_options"]["threads"])
# 2
```

`options` is a path, a TOML text or a dictionary. `threads=N` bounds every
native thread pool of the runtime to `N` threads; without it, the
`RAYON_NUM_THREADS` environment variable or else every core is used. The
values do not depend on the number of threads. The options are listed in
[Run card](configuration.md#runtime-options).

## Spin and color correlations

Declare correlations at generation with `correlators=`, then evaluate them by
name:

```python
from pyamplicol import ColorCorrelator, CorrelatorConfig

declarations = CorrelatorConfig(color_correlations=(ColorCorrelator.dipole("T13", 1, 3),))
generate("g g > g g", "artifacts/py_correlated", model=sm, config=full,
         correlators=declarations, mode="replace")
correlated = Runtime.load("artifacts/py_correlated")
print(correlated.evaluate_correlated([point(0.0)], color_correlation="T13")[0].real)
```

The same declarations serve one-loop and loop-induced processes.
[Spin and color correlations](correlations.md) covers spin vectors, higher
orders, the automatic catalogue and precision.

## Checks, grouping, export and timing

| Task | Call | Guide |
|---|---|---|
| check the poles and gauge invariance of a one-loop request | `pyamplicol.api.check(card_or_artifact, points=3)` | [One-loop matrix elements](one-loop.md) |
| find subprocesses with equal matrix elements | `group_processes(artifact)` | [Process grouping](process-grouping.md) |
| export the recurrence programs of a leading-color process | `runtime.export_recurrence()` | [Recurrence export format](../reference/recurrence-export.md) |
| time a runtime | `BenchmarkRunner(BenchmarkConfig(...)).run(runtime, points=...)` | [Profiling](profiling-and-benchmarking.md) |

For example, timing the tree-level runtime for about half a second:

```python
from pyamplicol import BenchmarkConfig, BenchmarkRunner

timing = BenchmarkRunner(BenchmarkConfig(target_runtime=0.5, batch_size=16)).run(
    Runtime.load("artifacts/py_tree"), points=[point(0.0)] * 16)
print(timing.wall_time_per_point > 0)
# True
```

## Errors and warnings

Every error pyAmpliCol raises derives from `PyAmpliColError`. Catch the
narrowest type you can handle:

| Exception | Raised when |
|---|---|
| `ConfigurationError` | a setting is unknown or invalid |
| `ModelError` | a model cannot be loaded or compiled |
| `GenerationError` | a request cannot be generated; a refused one-loop request carries the refusal in `key` |
| `NoTreeDiagramError`, `RequestFilterError` | a tree-level request has no diagram, or its settings remove every diagram (both are `GenerationError`) |
| `ArtifactError` | an artifact is incomplete or damaged |
| `CompatibilityError` | an artifact or a call does not fit this build, this platform or this process type |
| `EvaluationError` | an evaluation cannot be done; `ProcessSelectionError` when `process=` matches no process or several |
| `DependencyError` | a native library or dependency cannot be loaded, for example `NativePlatformError` for a too old glibc |

Every refusal key and its remedy is listed in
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

## See also

- [Run card](configuration.md): every setting of `RunConfig`.
- The runnable scripts in
  [`examples/python`](https://github.com/MadGraphTeam/pyamplicol/tree/main/examples/python),
  among them a complete one-loop walkthrough.
- [C, C++, Fortran and Rust](native-apis.md): the same runtime without Python.
