---
title: "Python API"
nav_order: 4
has_children: true
---
<!-- SPDX-License-Identifier: 0BSD -->
# Python API

The public Python interface offers typed services for model compilation,
process planning/generation, runtime evaluation (tree, one-loop and
loop-induced), spin and colour correlations, selectors, and profiling.
Symbolica is a required dependency and is imported with `pyamplicol`; model,
generation and runtime services load when they are first used.

```python
import pyamplicol

print(pyamplicol.__version__)
```

## Public service map

| Service | Purpose |
| --- | --- |
| `ModelSource` | Resolve and compile built-in, JSON, UFO, compiled, or prepared models. |
| `Generator` | Plan or generate schema-v3 process artifacts. |
| `Runtime` | Load one concrete process and evaluate totals/resolved components. |
| `CorrelatorConfig`, `ColorCorrelator` | Declare allowed spin replacements and named colour operators at generation. |
| `CorrelatedValue` | A correlated result with `Decimal` real and imaginary parts. |
| `BenchmarkRunner` | Profile an artifact or loaded runtime. |
| `group_processes` | Group the subprocesses of an artifact with equal matrix elements. |
| `pyamplicol.api.check` | Pole and Ward checks of a one-loop request, regenerated in memory (`pyamplicol check`). |
| `generate`, `load`, `benchmark` | One-shot convenience functions. |
| `reserve_symbols` | Reserve pyAmpliCol's aligned Symbolica symbols now (optional; see [Symbolica symbols in one process](#symbolica-symbols-in-one-process)). |

The shipped scripts under
[`examples/python/`](https://github.com/MadGraphTeam/pyamplicol/tree/main/examples/python)
are complete runnable programs.

## Plan and generate with the built-in model

```python
from pyamplicol import GenerationConfig, Generator, ModelSource

generator = Generator(GenerationConfig(workers=2))
model = ModelSource.built_in_sm()

plan = generator.plan("d d~ > z g", model=model)
for process in plan.concrete_processes:
    print(process.name, process.expression)

result = generator.generate(
    "d d~ > z g",
    "artifacts/builtin_ddbar_to_zg",
    model=model,
    mode="replace",
)
print(result.output)
```

`plan()` resolves the model/process/color/evaluator contract without writing a
process artifact. `generate()` returns an immutable `GenerationResult` with the
absolute output, stored process set, schema version, and file inventory, and
`statistics`, a `GenerationStatistics` with the wall time of the call, its
phases and the peak RAM of the generation (also stored in the artifact; see
[the generate summary](command-line-interface.md#generate)). Called as a library, the
measurement leaves the program's own peak-memory accounting untouched: the
peak is the process's lifetime peak, exact when the generation raised it and
else an upper bound.

The packaged scalar HEFT model uses the same public selector:

```python
from pyamplicol import Generator, ModelSource

heft = ModelSource.built_in_sm_heft()
Generator().plan("g g > H g g", model=heft)
```

Use an explicit `HIG = 1` coupling-order limit in a resolved run configuration
when generating the process; see [Models and Processes](models-and-processes.md#built-in-scalar-heft-model)
and the packaged `builtin_sm_heft.toml` card.

## Generate with adjoint FFT contraction

The Python API uses the same `RunConfig` and `ColorConfig` fields as TOML and
the CLI. Defaults `contraction="auto"` and `fft_basis="adjoint"` try adaptive
exact FFT for NLC/full recurrence and on-the-fly execution, with direct fallback
for unsupported FFT plans. This certified pure Yang–Mills example uses DDM:

```python
from pyamplicol import ColorConfig, Generator, ModelSource, RunConfig
from pyamplicol.config import EvaluatorConfig

config = RunConfig(
    action="generate",
    color=ColorConfig(accuracy="full"),
    evaluator=EvaluatorConfig(execution_mode="recurrence"),
)
result = Generator(config).generate(
    "g g > g g g",
    "artifacts/ggg_adjoint_fft",
    model=ModelSource.built_in_sm(),
)
```

Select `accuracy="nlc"` for NLC contraction, or `execution_mode="on-the-fly"`
for a compact OTF artifact. The effective configuration can retain `"auto"`
until per-process selection. LC, compiled/eager execution, and `correlators=`
use direct contraction and the trace basis under the automatic policy.

Use `ColorConfig(accuracy="full", contraction="direct")` to opt out of FFT;
direct contraction ignores `fft_basis`. To force FFT and retain errors for
unsupported plans, set `contraction="symmetric-group-fft"`, optionally with
`fft_basis="trace"` for the original representation. The string `"adjoint"`
is equivalent to `ColorFFTBasis.ADJOINT` (imported from `pyamplicol`). Explicit
FFT does not support compiled/eager modes or LC accuracy.

For certified trees with `n` external gluons, DDM fixes two anchors and reduces
the trace set from `(n-1)!` orderings to `(n-2)!`, representing the same amplitude.
Certified single-insertion HEFT also uses DDM; specify explicit coupling orders
with `HIG = 1`, as in `examples/builtin_sm_heft.toml`. Quark processes keep exact
fundamental chains or their products, not a newly assumed JO primitive basis;
uncertified adjoint interactions retain trace tensors. The saved
`fft_basis_selection` reports `requested`, `actual_basis`, `name`, `reason`,
`permutation_degree`, and `tensor_count`, making that choice explicit.
Forced adjoint FFT cannot be combined with `correlators=`. Runtime totals,
resolved helicities and native SDK evaluation calls are unchanged. No universal
speedup is implied.
In the benchmarked pure-gluon family the adjoint basis was faster than trace
for six or more external gluons (3.9x per sample at ten gluons); benchmark
other multiplicities and selector workloads.

## Generate a named process set

```python
from pyamplicol import Generator, ModelSource, ProcessRequest, ProcessSet

processes = ProcessSet(
    requests=(
        ProcessRequest.parse("u u~ > Z g", name="uubar_Zg"),
        ProcessRequest.parse("u u~ > Z g g", name="uubar_Zgg"),
    )
)

result = Generator().generate(
    processes,
    "artifacts/z_ladder",
    model=ModelSource.built_in_sm(),
    mode="replace",
)
```

Process names must be unique. For custom aliases and crossing metadata, use
`ProcessAlias`; runtime expression matching already handles unique
side-preserving permutations automatically.
The correlated reference path currently requires identity ordering; these
permutation facilities apply to ordinary evaluation.

## Compile and reuse an external model

```python
from pyamplicol import Generator, ModelSource

source = ModelSource.from_path(
    "models/json/sm/sm.json",
    restriction="default",
)
model = source.compile()

print(model.info.name)
print(model.capabilities.supported_color_accuracies)
print(model.supported)

Generator().plan("d d~ > z g", model=model)
```

For a trusted UFO directory:

```python
source = ModelSource.from_path(
    "/path/to/MyUFO",
    restriction="restrict_default.dat",
)
model = source.compile()
```

UFO modules execute Python while loading. See
[Models and Processes](models-and-processes.md) for trust, serialization, and
prepared bundles.

## Use a fully resolved run card

For complex configuration, resolve the same schema used by the CLI and pass the
result to `Generator`:

```python
from pyamplicol import Generator, ModelSource, ProcessRequest, ProcessSet
from pyamplicol.config import resolve_config

card = {
    "schema_version": 1,
    "action": "generate",
    "model": {"source": "models/json/sm/sm.json", "restriction": "default"},
    "process": {
        "entries": [{"expression": "p p > Z j j"}],
        "multiparticles": {"p": ["d", "d~", "g"], "j": ["d", "d~", "g"]},
        "flavor_scheme": 2,
        "max_quark_lines": 2,
    },
    "color": {"accuracy": "lc"},
    "generation": {"output": "artifacts/pp_zjj", "mode": "replace"},
    "evaluator": {"execution_mode": "compiled", "backend": "jit"},
}

resolution = resolve_config(card)
model = ModelSource.from_config(resolution.effective.model).compile()
processes = ProcessSet(
    tuple(
        ProcessRequest.parse(entry.expression, name=entry.name)
        for entry in resolution.effective.process.entries
    )
)
result = Generator(resolution).generate(
    processes,
    resolution.effective.generation.output,
    model=model,
    mode=resolution.effective.generation.mode,
)
```

The complete maintained implementation is
[`examples/python/typed_generation.py`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/python/typed_generation.py).

## Load a runtime

```python
from pyamplicol import Runtime

runtime = Runtime.load(
    "artifacts/pp_zjj",
    process="d d~ > g z g",
    model_parameters={"aS": 0.117, "MZ": 91.1876},
)

print(runtime.artifact_id)
print(runtime.execution_mode)
print(runtime.physics.process_id)
print(runtime.physics.process)
print(runtime.representative_process_key)
print(runtime.external_permutation)
```

`process` may be a stable process ID, explicit alias ID, exact stored expression,
or unique permutation-equivalent expression within each side. The loaded
runtime exposes metadata in the requested public order.
For correlated evaluation of a tree artifact, load the stored process in its
generated ordering; nonidentity aliases/permutations are not supported by that
path yet. A one-loop (virtual) artifact serves its aliases, side-permuted
expressions and exact process-group members in its evaluation calls,
correlated and resolved ones included: colour histories and spin legs are read
on the selected process's legs and relabelled onto the stored process's, and a
declared one whose relabelled image is not stored is not served. Helicity and
leading-colour flow selections use the selected process's own rows and flow IDs;
a flow ordinal is refused (`CompatibilityError`) where the generation's colour
selectors make it ambiguous (see
[Process grouping](process-grouping.md#one-loop-virtual-artifacts)).

An artifact written by another build is refused with a `CompatibilityError` that
names the writer: generate it again (see
[Artifacts and prepared models of earlier builds](artifacts-and-portability.md#artifacts-and-prepared-models-of-earlier-builds)).
`runtime.inspect()["notices"]` lists the notices of a one-loop process, if any
(for example where a `[QCD]` request is not the complete order-alpha_s
correction of a sector).

### Runtime options and threads of a one-loop runtime

A one-loop runtime takes its settings as keywords (`Runtime.load(...,
reduction=, reduction_target=, reduction_unchecked=, lane_rescue=,
arithmetic=, precision=, kinematics_improvement=,
kinematics_improvement_binary64=, threads=)`, and per call `evaluate(...,
poles=, on_failure=, stability_checks=, ...)`) or together from a
runtime-options TOML, the run card's `[evaluation]` table, read the same way
as the CLI and the native SDKs read it
([Configuration](configuration.md#runtime-options)):

```python
runtime = Runtime.load(
    "artifacts/gg_zz",
    options="examples/data/runtime_options.toml",  # a path, a TOML text or a mapping
    lane_rescue=False,                             # a keyword overrides the TOML
)
print(runtime.inspect()["runtime_options"])        # every setting, read back
```

The TOML's load-time keys apply where the keyword is not given; its `poles`,
`on_failure` and `[evaluation.stability_checks]` are the defaults of every
call that names none (a call's keyword overrides them; the checks apply to a
call that names no `stability=` policy, and are refused together with a
load-time `stability=` policy). The run card's other `[evaluation]` keys
(`momenta`, `mu_r2`, `model_parameters`, ...) are not read: the model
parameters keep `model_parameters=` and `set_model_parameters`, the scale is
each call's `mu_r2`. `inspect()["runtime_options"]` lists every setting in
effect by its run-card name, as plain data (the stability checks as
`{"rotations": [exact matrices], "reduction_direction", "rescaled",
"cross_backend"}` or None, as the SDKs' `options_json`); `threads` is the
effective count and `threads_requested` the requested one when it was
clamped. A tree runtime refuses, at load, every virtual option the TOML
names. A one-line `options` string that names an existing file is a path,
else a TOML text (`"[evaluation]"`: an empty table, no option set); one that
is neither (a mistyped path) is refused naming both readings.

`threads=N` bounds every native thread pool of the runtime, its load and
every evaluation in every carrier, to `N` workers (clamped to the cores the
process may use: [Configuration](configuration.md#threads)); unset, rayon's rule
applies as before (`RAYON_NUM_THREADS`, else every core). The values do not
depend on it, and each runtime keeps its own count. A tree runtime takes
neither `threads` nor the virtual options (`CompatibilityError`).

## Export recurrence programs

`Runtime.export_recurrence()` returns a versioned, JSON-serializable dictionary
for the loaded process and its LC provider flows. It resolves values using the
current model parameters without evaluating any phase-space points:

```python
import json
from pathlib import Path
from pyamplicol import Runtime

runtime = Runtime.load("artifacts/gg_ggg")  # built-in SM g g > g g g
runtime.set_model_parameter("normalization.alpha_s_me_check", 0.12)
capture = runtime.export_recurrence()  # optionally color_flows=["flow:1,2,3,4,5"]
Path("recurrence.json").write_text(json.dumps(capture, separators=(",", ":")) + "\n")
```

Parameter names are the model's: built-in SM applies alpha_s through
`normalization.alpha_s_me_check`, and UFO SM names it `aS`. Each program's
`alpha_s.parameter` names the parameter for the loaded model.

The export includes the symjit kernel applications and describes the batched
f64 program. To export every process and process-group member of an artifact,
use [`pyamplicol export-recurrence`](command-line-interface.md#export-recurrence-programs).
See the [export format](../reference/recurrence-export.md) for its schema and
arithmetic conventions. Rust consumers can call
`NativeRuntime::export_recurrence(colours)` directly, or
`export_recurrence_json(colours)` for JSON; `None` selects all provider flows.

To include numerical checks for an external runner, pass
`reference_momenta=points` to `export_recurrence`. Each program then includes
caller-order momenta and batched f64 per-helicity reference values. Omitting
this argument keeps the export static.

## Evaluate totals and resolved components

```python
import json
import math
from pathlib import Path

points = json.loads(Path("data/pp_zjj_momenta.json").read_text())

totals = runtime.evaluate(points)
resolved = runtime.evaluate_resolved(points)

print(resolved.helicity_ids)
print(resolved.color_ids)
for optimized, explicit in zip(totals, resolved.total(), strict=True):
    assert math.isclose(optimized.real, explicit.real, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(optimized.imag, explicit.imag, rel_tol=1e-12, abs_tol=1e-15)
```

Input shape is:

```text
(point, external particle, [E, px, py, pz])
```

At LC, resolved shape is `(point, helicity, color_flow)`. At NLC/full,
the color dimension has length one because color is contracted. A one-loop
virtual's `evaluate_resolved(helicities=...)` returns the selected rows only
(the same layout over the kept rows).

## One-loop virtuals and loop-induced processes

A one-loop artifact evaluates to a `VirtualEvaluation` (per point, squared
order sector and Laurent coefficient `[finite, 1/eps, 1/eps^2]`):
`contribution = "virtual"` for the Born-virtual interference, `"loop-induced"`
for |A_loop|^2 of a process without a Born amplitude (`g g > h`; see
[Configuration](configuration.md#processes-and-multiparticles)). A
loop-induced result is the same type with its Born fields zeroed
(`born_orders == ()`, every per-point Born entry empty), sectors that pair
loop orders, and the pole selections `"all"` and `"none"` only; its computed
poles vanish, a necessary-only finiteness cross-check.

```python
from pyamplicol import Runtime
from pyamplicol.api import VirtualStabilityChecks

runtime = Runtime.load("artifacts/gg_h", model_parameters={"MT": "173"})
value = runtime.evaluate(
    points,
    mu_r2="15625",
    stability_checks=VirtualStabilityChecks(1, True, rescaled=True),
)
assert value.contribution == "loop-induced" and value.born_orders == ()
lane = value.diagnostics[0]
print(lane.reduction)    # VirtualReduction(requested='auto', effective=..., reason=...)
print(lane.finiteness)   # ||a_{-k}||_G against the row's term floor (~1e-15)
estimate = value.stability[0]
print(estimate.absolute, estimate.magnitude, estimate.scale)   # E, S per sector; max E/S
```

`VirtualStabilityChecks(1, True, rescaled=True)` are the **recommended
checks** (one rotation, the reduction-direction check and the rescaled
check; importable as `pyamplicol.loops.v2.stability.RECOMMENDED_CHECKS`).
Stability checks are off by default (no estimate is returned then); the
reduction backends' own acceptance and refusal checks stay on unless
`reduction_unchecked=True`. `VirtualStabilityChecks(..., floor_weight=)`
(and `VirtualRescueLevel(..., floor_weight=)`) weighs the first-order term
of a loop-induced estimate's rounding floor: unset, the process's default
by the highest-point loop it reduces (1 up to pentagons, 2^-6 for
hexagons, 2^-12 from heptagons, a typical one-digit overestimate on
strongly cancelling processes); 1 the calibrated coverage; 0 the checks
alone; each estimate reports the weight it used
([configuration](configuration.md#runtime-options)). How these checks, the lane rescue and the
rescue stack fit together, and how to turn each one off:
[The stability machinery, end to end](#the-stability-machinery-end-to-end).

**Default checks per backend.** Where pyAmpliCol chooses
the checks for the caller, a point TIRust serves runs one rotation **and** the
rescaled reduction-direction check, a point NinjaRS serves exactly what it ran
before; checks a caller gives are never changed (an explicit
`VirtualStabilityChecks(1)` on TIRust stays one rotation, apart from the
lane-rescue rule below). The defaults are:

| where | NinjaRS-served point | TIRust-served point |
|---|---|---|
| `evaluate` / CLI `evaluate` without `stability_checks` | no checks (no estimate) | no checks (no estimate) |
| every level of `VirtualRescuePolicy()` and of the loop-induced default stack | one rotation + rescaled reduction check | one rotation + rescaled reduction check |
| best-effort uncertainty (`VirtualBestEffort`) | the call's checks with the recommended ones | the call's checks with the recommended ones |
| `profile --stability` without `evaluation.stability_checks` | one default rotation | one default rotation + rescaled reduction check |
| SDK (`rusticol_virtual_set_stability_checks` not called) | no checks | no checks |

Under `"auto"` the set follows the backend that serves each point (a
per-point NinjaRS fallback point keeps the NinjaRS set;
`loops.v2.reduction.default_checks` / `backend_checks`). Why: one rotation
alone under-states the error of accepted TIRust points (true error above the
one-rotation estimate on 144 of 200 flat g g > g g g points, up to 1.1e4
times, and on 24 of 50 g g > g g g g points; with the reduction check on none
of them).

The reduction backend is chosen once per call (`reduction="auto"`, `"ninjars"`
or `"tirust"` on `Runtime.load` and on every evaluation; default: the
artifact's `[loop] reduction`): `"auto"` takes TIRust for a loop-induced and
NinjaRS for a Born-interfered process (TIRust for both on a TIR-only
artifact) and falls back to NinjaRS, with the reason recorded, where TIRust
cannot serve the call (a native extension built without TIRust). On TIRust,
`"auto"` has a **per-point NinjaRS fallback**: a point TIRust refuses (in
binary64 a value of its checked method choice or of its verified last resort
that its acceptance check finds beyond the target, below; in double-double and
arbitrary precision a kinematic row its conditioning gates refuse) or fails (also in
the call's own stability checks, e.g. a rotated evaluation) is evaluated again
on NinjaRS from its original exact inputs, in the call's own arithmetic,
after the TIRust call. That point's lane records its own `VirtualReduction`:
`effective="ninjars"` and the reason, which quotes TIRust's failure; a point
NinjaRS fails too fails with both reasons. A fallback point's cross-backend
check (below) is not run, with the fallback's reason in `not_run`. An
explicit `"ninjars"` or `"tirust"` has no fallback: `reduction="tirust"`
fails such a point closed with TIRust's reason, and `reduction="ninjars"`
forces NinjaRS for every point (for instance for a higher accuracy). A
TIR-only artifact has no fallback (NinjaRS is refused typed there).

In double-double and arbitrary precision every point the fallback serves
is **guarded**: its NinjaRS value runs a rotation re-test (the evaluated
point, i.e. the given inputs improved in the call's arithmetic, rotated
exactly by the recommended checks' rotation and evaluated again:
`VirtualStabilityChecks(1)`'s check) in the call's own arithmetic (never a
higher one), and the point fails typed
when that check's relative estimate (each squared-order sector against its
largest Laurent coefficient) exceeds the guard's limit: the call's target
(`reduction_target`, below; a rescue level's own target on that level),
never below 1e-5, i.e. max(target, 1e-5). The point's one reason names the
fallback, TIRust's failure, the arithmetic, the estimate and the limit,
e.g. `auto: TIRust refused or failed the point (...); the per-point NinjaRS
fallback's value failed its rotation check: estimate >1, above
1e-5 = max(target 1e-5, 1e-5) (double-double)` (an estimate above 1 reads
`>1`; the record keeps the number); `on_failure="raise"`
raises `EvaluationError` with it, `"return"` returns the point as a failed
lane (and a rescue stack escalates it), and the default `"best-effort"`
returns it with its unchecked value as a `"best-effort"` lane. The estimate is recorded in the
point's `VirtualReduction.guard_estimate` (a rejected point's too); a point
within the limit keeps the fallback's value unchanged, and the result's
`stability` stays what the call's own checks give (none without checks).
In binary64 the fallback's value is served unguarded, with no estimate
recorded: there the protection is the conditioning bound in NinjaRS's own
fast engine (below), and stability checks or the rescue
stack flag what it serves.
When the call's checks run that rotation first (the recommended checks) it
is reused; beside other checks (another rotation first, e.g. every default
rescue level's, or the reduction checks alone) the served points are
evaluated once more with it. The rotation re-test replaced the cached
reduction-direction check, which did not see the double-double
near-forward losses of NinjaRS (below); no false rejection was found on the
regular double-double points measured. The guard decides on the outputs the call returns: the summed value,
or on the resolved, correlated and selected calls each output (a helicity
row, a colour correlator, a helicity selection), from the fallback's
evaluation of the call's own rows only (only the selected helicities are
evaluated), each output's estimate against its own magnitude and an output
that vanishes (its magnitude within the estimate's rounding floor, 16 units
of the arithmetic's roundoff times the output's term scale: a numerical
zero) against the largest output the call returns for the point; the
largest ratio is the point's `guard_estimate`. Points TIRust serves run
nothing more.
The estimate is a sampled measure, not a proven bound.

**Near-planar NinjaRS hazard.** At near-planar 2 -> 3 points (the event
plane contains the beam: the pentagon Gram determinant nearly vanishes) of
pentagon families whose rank equals their propagator count (all-vector quark
loops), NinjaRS's reduction can produce finite, badly wrong values in every
arithmetic. Its box mu-expansion's conditioning bound refuses such lanes
typed (`Unstable`; the generic engine's `CutFailed { SingularParameter }`;
a binary64 lane's failure text says what the screen predicted and what it
allows, see the residual failures below), so under `"auto"` the fallback fails them typed (in double-double, e.g., the
measured g g > z z z points at tilts eps = 0, 1e-14 and 1e-13 out of the
plane); the guard stays as defence in depth on what the fallback still
serves. Without that bound (measured;
truth: TIRust at 78 digits), g g > z z z tilted by eps out of its plane was
served wrong in binary64 from eps ~5e-7 (2e-2 off at 1e-7) down to at least
1e-12, and in double-double at eps 0 (up to 1.3e7 off), 3.3e-6 off at 1e-14
and within 2.1e-10 from 1e-13 up. Measured affected: loop-induced
g g > z z z, z z g, z g g, a a g, a g g and W+ W- g; measured unaffected:
the rank-4 pentagon rows g g > h h h and g g > h z g, Born-interfered
g g > g g g and five Born-interfered NLO electroweak rows. The recommended
checks flag such values (estimates 22 to 892 in double-double, 3.0 to 236 in
binary64 on the measured wrong points) and the rescue stack escalates them.
A value the bound does not flag is no more verified than before: an explicit
`reduction="ninjars"` has no fallback guard, so request stability checks
where such kinematics matter.

**NinjaRS tracked precision (arbitrary precision).** Symbolica's
arbitrary-precision numbers keep track of the bits that survive each
operation, so every NinjaRS lane carries the uncertainty of its value.
Per Laurent coefficient, pyAmpliCol sums that uncertainty and the size of
each value over all NinjaRS lanes of a point, and fails the point (status
`failed`, reason "NinjaRS tracked precision: the point's lanes keep ...
tracked bits ...") when the largest summed uncertainty exceeds `2^-r` of
the largest summed size. `r` is NinjaRS's own rule for its master
integrals at the working precision: 53 bits up to 212 working bits, a
quarter of them above, at most half (53 at 40 digits, 64 at 57, 66 at 60,
83 at 80). Summed over the point, families that vanish identically
(rounding noise of a few bits at regular points) weigh by their size, and
the largest coefficient decides, so the identically vanishing poles of a
loop-induced amplitude do not fail it. A rescue stack evaluates a failed
point at its next level. The test applies to NinjaRS in arbitrary
precision, in the inclusive and resolved evaluations, the Python reference
path and the SDKs; binary64 and double-double track nothing, TIRust's
values have their own acceptance tests, and the unchecked setting
(`reduction_unchecked=True`) drops it with the backends' other checks. It
never changes a served value. A lane the lane rescue (below) reduced in
arbitrary precision inside a lower-precision point (binary64 or
double-double) is held to the analogous rule at that point: per Laurent
coefficient, the tracked uncertainty of its arbitrary-precision value
(before it is rounded to the point's carrier), summed over the point's
lanes rescued there, must stay below the point carrier's unit roundoff
(`2^-53`, `2^-106`) of the point's summed lane sizes, the largest
coefficient deciding; otherwise those lanes count as refused at that last
carrier and the point fails (reason "NinjaRS tracked precision: the N lanes
rescued in arbitrary ... keep ... tracked bits ...").

It catches what NinjaRS's cut tests miss at a nearly degenerate box Gram
determinant (a 2 -> 3 point with a spatially collinear final state, NinjaRS
issue 15). Measured (truth: NinjaRS at 150
digits) on 200 points of HC05 g g > x0 g g at sqrt(s) = 1 TeV, two such
points were served with status `success`, 3.4e18 and 9.4e13 off at 57
digits (4.7e34 and 6.7e30 at 40, 8.2e-5 and 4.4e-11 at 80). The test fails
exactly these two at 40, 57, 60 and 80 digits (at 80 digits the second one
was right), and no other point; every other value is unchanged bitwise, the
worst within 1.2e-10 (40 digits). On g g > g g g, g g > h h, g g > z z,
u u~ > d d~ and g g > z z g at 40 and 57 digits it fails no point. The
default rescue stack takes the two points on from its 57-digit level to its
500-digit level (a stack with 100- and 150-digit levels served them right,
at 150 and 100 digits); a stack that ends at 57 digits keeps them flagged
(`best-effort` under the default `on_failure`, target not met). The test rests on numerica's tracked precision, an estimate
rather than a bound: it overstates the accuracy of a ruined value (the two
points still claim some kept bits, far below `r`, where none are right), and
it does not see a loss that happens outside the tracked arithmetic.
An amplitude that integrates to zero at every point (a Landau-Yang zero such
as loop-induced g g > z, every family vanishing by itself) has only lanes of
rounding noise, so on NinjaRS in arbitrary precision the test fails it
(measured on g g > z at 40 and 57 digits); the value it
would have served is that noise. The default loop-induced route (TIRust)
does not take the test, and the opt-in `"scale"` metric of the rescue stack
accepts such a zero at its binary64 level; under the default `"relative"`
metric the stack's stopping rule keeps the point at double-double with the
target not met (see [Stability rescue](#stability-rescue-one-loop-virtuals),
step 3); a stack that does reach NinjaRS in arbitrary precision returns it
there as `best-effort`. The refusal's reason names these routes; an explicit NinjaRS
arbitrary-precision value of such a zero is obtained with
`reduction_unchecked=True`, which drops the test (and nothing else of the
value).

**Inexact inputs near forward.** Near forward, backward or threshold
kinematics NinjaRS amplifies a point's on-shell and momentum-conservation
defect by about the inverse box Gram determinant, and neither the
reduction-direction check nor a rotation re-test sees it (a rotation keeps
the defect). Measured at near-forward
g g > h h points given as binary64 texts (gluon legs off shell by up to
5.2e-13 GeV^2, Higgs legs by up to 2.0e-10 GeV^2): the +- helicity rows of
`evaluate_resolved` (1e-13 to 1e-21 of the ++ rows) moved 1.1e-4 to 9.3e11
from those of the exact point nearby on NinjaRS, while the summed |A|^2
stayed within 1.2e-9. The kinematics improvement (below; on by default in
double-double and arbitrary precision, in binary64 with
`kinematics_improvement_binary64=True`) removes that defect. On exactly
on-shell, momentum-conserving points double-double's own rounding remains:
there `"auto"` served the +- rows of one point 1.8e-5 and 2.0e-5 off with
the guard's estimate 9.3e-6, inside its limit 1e-5. This is the guard's
known limitation: its estimate is an estimate, and strongly suppressed
helicity rows near exactly forward kinematics can be served beyond their own
1e-5 (the summed observables are not affected at that level).

`"tirust"` is served in every arithmetic (binary64, double-double and
arbitrary precision, also on every level of a rescue stack). An explicit
backend that cannot serve the call is refused before any point is evaluated
(`pyamplicol.ReductionUnavailable`, a `CompatibilityError` with key
`reduction-unavailable`). The effective backend is always one that the
call's executor runs: the summed `evaluate` and the resolved, correlated and
selected outputs each check it, so a result never names a backend that did
not reduce it. Every lane diagnostic records the requested and effective
backend, the reason, the call's fallback, target and unchecked setting, and
on a point the fallback served in double-double or arbitrary precision its
guard's estimate
(`VirtualReduction(requested, effective, reason, fallback, target,
unchecked, guard_estimate)`;
[Configuration](configuration.md#reduction-backend)).

TIRust serves at a **target accuracy** (`reduction_target=` on `Runtime.load`
and on every evaluation; `[evaluation] reduction_target`; CLI
`--reduction-target`; default 1e-5): the relative accuracy of each point's
result, every squared-order sector against its own size (the rescue's
`"relative"` metric). It sets the acceptance of TIRust's checked method
choice (the rows its conditioning gates refuse, binary64): a method-choice
value is kept when its two frames agree within the target divided by the
calibrated factor 580, the largest ratio of a true error to that frame
deviation measured against consistent high-precision truths (a synthetic lane
set and the loop-induced benchmark rows' points). A tighter target refuses
more such values (served by the fallback under `"auto"`), a looser one admits
more; values TIRust serves at any target are the same values (the acceptance
only admits). The target governs only the values the method choice admits:
values of rows that pass the conditioning gates, and values already admitted
at the shipped TIRust acceptance, carry binary64's own reduction error
(measured up to about 1e-7 relative on the calibration sets), so a target
tighter than about 1e-7 can be missed by construction. The target is a
calibrated acceptance, not a certificate: request stability checks or a
rescue stack for an estimate. NinjaRS has no
setting the target drives; in double-double and arbitrary precision it is
also the per-point fallback's guard's threshold (above), never below 1e-5.
There, where TIRust's method choice is off, it acts on TIRust's values
through nothing else. A value that is not a finite positive
number is refused (`ValueError`).

**Unchecked reductions** (`reduction_unchecked=True` on `Runtime.load` and on
every evaluation; `[evaluation] reduction_unchecked = true`; CLI
`--reduction-unchecked`; the SDKs' `rusticol_virtual_set_reduction_unchecked`;
default **off**). The setting drops the reduction backends' own acceptance and
refusal checks, so that a backend serves every point it can give a finite
value for, the way the one-loop providers' most optimistic settings run
(OpenLoops and Recola with COLLIER's method choice and no stability system):

* TIRust keeps its a priori conditioning gates and its method choice
  (small-Gram expansions or the alternative reduction) as *method selection*
  and returns the method-choice values as computed: the acceptance check of
  those values (their re-evaluation at rescaled inputs and the comparison)
  is not computed at all, so the target accuracy drives nothing on TIRust
  under the setting. The rows the method choice refuses (an expansion that
  does not converge, an alternative estimate above its limit, a cancelling
  determinant, vanishing adjugates, a triangle below the requested rank, its
  own gate) are served by their **last resort**, plain Passarino-Veltman at
  gate 0. Every other row's value is bitwise the checked one.
* NinjaRS runs its binary64 engine with zero stability thresholds (Ninja's
  `stability_threshold` and `relative_tolerance` 0): a lane fails only where
  a tested quantity is exactly zero or NaN, or where its box mu-expansion's
  conditioning bound refuses it. The bound is not a stability threshold and
  stays active in every carrier: it flags a lane whose predicted loss of
  digits exceeds the carrier's precision minus 14 bits (near-planar 2 -> 3
  points with a rank-n numerator, e.g. g g > z z z with the event plane
  containing the beam); the binary64 engine refuses a flagged lane
  (`Unstable`) when the first-order rounding estimate of its boxes'
  mu-expansion terms exceeds 2^-17 of the lane's value, the generic engine
  (double-double, arbitrary precision) refuses every flagged lane
  (`CutFailed { SingularParameter }`), with or without the setting. The
  failure text of an `Unstable` lane names the refusing test with what was
  found and what was required (see the residual failures below).
* The **residual failures**, which no scheme gives a finite value for, stay
  failed points with their reasons: an exactly singular pivot (TIRust, after
  its affine-relation variants), a non-finite output (TIRust's "nonfinite
  direct-engine coefficient", a non-finite numerator, NinjaRS's `NonFinite`),
  a master failure (TIRust's `MasterFailure`, NinjaRS's `MasterFailed`),
  TIRust's `InvalidInput` and a NinjaRS lane whose tested quantity is exactly
  zero or NaN or that its conditioning bound refuses (its `Unstable` status,
  e.g. a cut whose two momenta span a Euclidean plane, a near-planar box
  mu-expansion). The status text names the refusing test and what it found
  against what it required, e.g. `family 58722 lane ...: Unstable (box
  mu-expansion conditioning: predicted error 3.19e-15, allowed <= 2.36e-15)`
  or `Unstable (box normal: found 3.09e-11, required > 3.26e-8)`; a
  double-double or arbitrary-precision lane refused by the box-Gram bound
  reads `CutFailed { cut_index: 0, failure: DegenerateGram } (box-Gram bound:
  predicted loss 295.0 bits, allowed <= 228 bits (256 - 28))`, in bits of
  the carrier's working precision (256 at 57 requested digits). A family outside TIRust's capability stays a call-level
  `ReductionUnavailable`. A served value is not thereby accurate: see below.
* `"auto"` keeps its rule, each backend in its unchecked form: TIRust for a
  loop-induced process, NinjaRS for a Born-interfered one, TIRust without a
  fallback on a TIR-only artifact, NinjaRS where the native extension has no
  TIRust. Its per-point NinjaRS fallback (unchecked, in the call's
  arithmetic) acts only on the residual failures of the unchecked TIRust,
  recorded per point, and in double-double and arbitrary precision its
  served points are guarded as above (the guard is pyAmpliCol's check, not a
  backend's own: it stays on); where nothing fails, an `"auto"` call is a
  pure TIRust call. Explicit `"tirust"` and `"ninjars"` have no fallback.
* Arithmetics: in double-double and arbitrary precision TIRust's method
  choice is off, so there the conditioning gates select and the last resort
  serves what they refuse. The setting changes nothing in NinjaRS's generic
  engine (double-double, arbitrary precision, and the binary64 lanes the
  fast engine routes to it): it has no stability threshold to set to zero,
  and its conditioning bound refuses near-planar box mu-expansions there
  too, at the carrier's precision; in arbitrary precision the setting drops
  the tracked-precision test of NinjaRS's lanes (above). That is no accuracy statement: its
  values are unverified there too, with or without the setting (the
  near-planar hazard above); stability checks, a rescue stack or, in
  double-double and arbitrary precision, the guard of the per-point
  fallback (which stays on under the setting) check them.
* pyAmpliCol's own stability checks (`stability_checks=`, the SDKs'
  monitoring) and the rescue stack (`stability=`) stay their own settings:
  combined with the setting they check the unchecked values, and the rescue
  levels (each reducing unchecked) or the per-point fallback act on the
  points those checks fail.

The setting is recorded in every lane diagnostic
(`VirtualReduction.unchecked`) and in the SDKs' `"reduction"` diagnostics.
It is a **timing and benchmark mode with no accuracy certificate**, not a
production default: without it, the default `"auto"` serves loop-induced
processes on TIRust at the checked target accuracy above with the per-point
NinjaRS fallback. A value that is not a bool is refused (`ValueError`).

Measured accuracy of the setting (record
`docs/performance_reports/loop/data/li-unchecked-accuracy.json`):
binary64 finite part through this API (`Runtime.load(artifact,
reduction_unchecked=True)`, `evaluate(points, mu_r2=..., poles="none",
on_failure="return", reduction="tirust" | "ninjars")`) on each row's first
stream points against TIRust at 256 bits with supplied invariants; the
largest relative error over the points, then the points above 1e-5 and the
points that fail. TIRust's errors above 1e-5 all come from rows its last
resort serves (plain PV at gate 0 below the conditioning gate); NinjaRS's
zero thresholds return finite values off by up to 1e64 where its checks
refuse the point (g g > h h h: a box whose three momenta are linearly
dependent, which only its noise tests catch), and keep its few points off by
up to 3e-3 that the checked mode serves as well (a triangle cut with a small
Gram determinant); its conditioning bound refuses the near-planar g g > z z z
points in both modes (NinjaRS columns measured with that bound).

| process | points | TIRust unchecked | NinjaRS unchecked |
|---|---|---|---|
| g g > h | 128 | 1.2e-13 | 1.2e-12 |
| h > g g | 128 | 1.0e-13 | 1.1e-12 |
| h > a a | 128 | 2.4e-14 | 4.2e-13 |
| h > z a | 128 | 1.2e-14 | 1.6e-12 |
| a a > h | 128 | 1.4e-14 | 1.6e-13 |
| g g > a a | 128 | 6.6e-13 | 2.4e-13 |
| g g > z z | 128 | 5.5e-12 | 8.8e-11 |
| g g > w+ w- | 128 | 1.2e-12 | 5.2e-12 |
| g g > z a | 128 | 6.8e-13 | 6.4e-12 |
| g g > h h | 128 | 3.4e-9 | 8.8e-11 |
| g g > h z | 128 | 1.4e-12 | 1.4e-12 |
| g g > h g | 128 | 2.4e-14 | 7.3e-13 |
| u u~ > h g | 128 | 1.1e-14 | 1.5e-13 |
| u g > h u | 128 | 1.2e-14 | 1.1e-13 |
| g g > z g | 128 | 9.4e-13 | 9.7e-12 |
| g g > a g | 128 | 2.3e-13 | 1.7e-12 |
| e+ e- > h a | 128 | 3.8e-14 | 1.8e-13 |
| a a > a a | 128 | 1.8e-14 | 4.9e-14 |
| a a > z z | 128 | 1.5e-13 | 7.4e-13 |
| a a > h h | 128 | 8.8e-11 | 9.1e-11 |
| e+ e- > h h | 128 | 1.3e-10 | 1.3e-10 |
| h > g g g | 128 | 6.6e-13 | 1.5e-12 |
| z > g g g | 128 | 5.5e-11 | 3.7e-10 |
| e+ e- > g g g | 128 | 3.5e-7 | 3.2e-10 |
| g g > h h h | 128 | 7.6e-7 | 4.5e64: 2 above 1e-5 (the checked mode refuses them) |
| g g > h g g | 128 | 9.2e-10 | 8.0e-10 |
| g g > z z g | 128 | 1.2e-2: 18 above 1e-5 (all on the last resort) | 5.0e-8 |
| g g > a a g | 128 | 7.0e-6 | 1.0e-3: 1 above 1e-5 (also when checked) |
| g g > w+ w- g | 128 | 1.4e-2: 24 above 1e-5 (all on the last resort) | 6.2e-8 |
| g g > z z z | 128 | 2.2e-8 | 1.8e-9; 20 fail (`Unstable`) |
| g g > h z g | 128 | 8.2e-9 | 3.0e-8; 2 fail (`MasterFailed`, `Unstable`) |
| g g > a g g | 128 | 3.3e-6 | 2.0e-4: 1 above 1e-5 (also when checked) |
| g g > z g g | 128 | 3.1e-5: 3 above 1e-5 (all on the last resort) | 6.2e-6 |
| u u~ > h g g | 128 | 3.7e-9 | 3.5e-8 |
| u u~ > d d~ h | 128 | 4.1e-10 | 4.3e-9 |
| g g > h h g g | 32 | 7.1e-7 | 7.0e-7 |
| g g > h g g g | 32 | 5.9e-8 | 4.2e-5: 2 above 1e-5 (also when checked) |
| g g > e+ e- mu+ mu- | 32 | 5.4e-12 | 6.5e-10 |
| g g > a a g g | 128 | TIRust vs NinjaRS 7.0e-02 (no 256-bit truth: TIRust at 256 bits takes 405 s per point (measured 1-point probe; 32 points 3.6 h > the 3600 s row budget)); at its 2 largest-difference points vs the 256-bit truth: 1.3e-04 | at those points: 7.6e-02 |
| g g > z z z z | 112 | TIRust vs NinjaRS 4.9e-06 (no 256-bit truth: TIRust at 256 bits takes 764 s per point (measured 1-point probe; 32 points 6.8 h > the 3600 s row budget)) | — |
| g g > e+ e- mu+ mu- g | 16 | 8.3e-9 | 7.0e-9 |

Other processes and points are not measured: check a sample against the
default (checked) call before relying on the setting.

`VirtualStabilityChecks(..., cross_backend=True)` adds the cross-backend
check: every point is evaluated a second time on the other backend (TIRust
for a call on NinjaRS, NinjaRS for one on TIRust) and the deviation of its
reduction lanes enters the estimate as the check `"cross-backend"`. It
samples what neither backend's own frames see (the two reductions round
differently everywhere), costs one more evaluation of every point, and
combines with at least one other check: a point the other backend fails or
refuses keeps the estimate of the other checks and names the check, with
the reason, in its estimate's `not_run` (a refusal of the other backend says
nothing about the value). It is a runtime option of the call, never stored in
an artifact; a carrier the other backend does not serve (in this release
TIRust serves every carrier, so only a native extension built without
TIRust) refuses it before any point (`ReductionUnavailable`). The values are those
of the call without it, bit for bit. It runs on `evaluate` and on the
resolved, correlated and selected outputs of both process types (not on the
Python reference executor, which refuses it).

With stability checks every estimate carries, besides the relative
estimates, the absolute estimate E per sector and Laurent coefficient
(`absolute`), the scale S it is measured against (`magnitude`, the size of
the contributions before they cancel) and their largest ratio (`scale`). A
value with `|value| <= E` is zero within the estimate (in arbitrary precision
the ratios are formed from exponent-safe sizes, so they stay right beyond
binary64's exponent range, e.g. at 500 digits; `absolute` and `magnitude`
are binary64 floats and read 0.0 below it): zeros of loop-induced
processes (Landau-Yang, Furry) are never declared by a rule, they are
evaluated and reported this way. For a loop-induced result the pole
estimates `single_pole` and `double_pole` are E / S as well (the poles
vanish, so their own size is no scale).

Each lane's `finiteness` is the amplitude-level finiteness ratio of a
loop-induced point: the largest `||a_{-k}||_G / S_k(h)` over its loop
orders, helicity rows and poles, of the order of the carrier's unit
roundoff for a finite amplitude (the judgement the computed poles stand on).
It exists exactly when the call computes the poles and requests stability
checks (any enabled `VirtualStabilityChecks`, or a rescue level with
enabled checks; a bare `VirtualStabilityChecks()` enables none), and is
`None` otherwise, also for `poles="none"`. The reason: its scale S_k(h) is
the row's term floor, the amplitude's size before the reduction's own
cancellations, which needs every family's tensor moments at the point (one
unit-numerator reduction per family monomial and point with NinjaRS:
1.3 times a plain evaluation on `g g > z z`, 2 times on `g g > h`). The
stability checks form it anyway, as the floor of E; a call without checks
pays nothing for it. Without the ratio the computed poles still vanish
against the finite part (the necessary-only cross-check). An artifact
generated with `generation.loop_induced_probes = true` (off by default) also
passed the generation-time finiteness probe, in binary64 or, where binary64
failed or was refused, in double-double (a failed probe refuses the process
unless `generation.allow_failed_probes`, which is recorded); without the
option its record reads `{"status": "off"}`: not run. An exact
colour zero (every colour coefficient of the loop amplitude vanishes at
N_c = 3 by colour algebra, as for `h > g a`, Tr T^a = 0) evaluates to an
exact 0 and its lanes say so.

### The stability machinery, end to end

A one-loop point meets four safeguards, in this order. Each one acts only
on what the previous one left.

1. **Reduction-level checks.** The reduction backend tests each lane (one
   loop family and Laurent column of one point) and refuses the lanes it
   cannot reduce reliably: TIRust's acceptance checks, NinjaRS's stability
   thresholds and its conditioning bounds (box mu-expansion in binary64,
   box Gram in double-double and arbitrary precision). The refusal text
   names the cause. On by default; `reduction_unchecked=True` drops the
   thresholds and acceptance checks (the conditioning bounds stay).
2. **Lane rescue.** A refused lane is reduced again in double-double, then
   at 500 digits, with its kinematics rebuilt in that precision; every
   other lane stays as it was. On by default, in the checked and the
   unchecked mode
   ([Lane rescue of refused reduction lanes](#lane-rescue-of-refused-reduction-lanes)).
   Only a lane refused at every carrier fails its point; under `"auto"` on
   a loop-induced process, the per-point fallback then evaluates that point
   again on NinjaRS.
3. **Point-level checks.** Stability checks (rotations, the
   reduction-direction check, its rescaled variant) re-evaluate the point
   and give its stability estimate. Off by default in `evaluate` and in
   the SDKs (no estimate); the recommended set is
   `VirtualStabilityChecks(1, True, rescaled=True)`. Where pyAmpliCol
   chooses the checks, every level of the default rescue stack runs one
   rotation and the rescaled reduction check, and `profile --stability`
   runs one rotation, plus the rescaled reduction check on TIRust's points
   (the table above). In arbitrary precision, NinjaRS's tracked-precision test fails a
   point whose lanes kept too few bits; it is always on, except in the
   unchecked mode.
4. **Rescue stack** (Python `evaluate` only). With
   `stability=VirtualRescuePolicy()`, a point that fails or misses its
   target is evaluated again at the next level: binary64, double-double,
   57 digits, 500 digits. A point whose estimate grows instead of falling
   (a numerical zero) is not escalated further. Off unless a policy is
   passed ([Stability rescue](#stability-rescue-one-loop-virtuals)).

What remains refused is returned by the failure policy: by default
(`on_failure="best-effort"`) with the unchecked reduction's value, its
refusal and an uncertainty, status `best-effort`.

| Safeguard | Default | Python | CLI (`evaluate`, `profile`) | SDK | Run card |
| --- | --- | --- | --- | --- | --- |
| Reduction-level checks | on | `reduction_unchecked=True` turns them off | `--reduction-unchecked` | `rusticol_virtual_set_reduction_unchecked(handle, 1)` | `reduction_unchecked = true` |
| Lane rescue | on | `lane_rescue=False` turns it off | `--no-lane-rescue` | `rusticol_virtual_set_lane_rescue(handle, 0)` | `lane_rescue = false` |
| Point-level checks | off (`evaluate`, SDK) | `stability_checks=VirtualStabilityChecks(...)` | `--stability-rotations`, `--stability-reduction-direction`, `--stability-rescaled` (`evaluate`) | `rusticol_virtual_set_stability_checks` | `[evaluation.stability_checks]` |
| Rescue stack | off | `stability=VirtualRescuePolicy()` | none | none | none |

The SDKs have the first three, not the rescue stack: they return the
estimate and leave escalating the precision to the caller.

**What `profile` runs by default.** The runtime timing (`profile`, or
`profile --runtime`) times one optimistic binary64 pass per point: the
unchecked reduction with the lane rescue on, no point-level checks, no
rescue stack. A reference pass in double-double gives the `(dd xN)`
multiplier. `--checked` times the checked mode instead, `--no-lane-rescue`
times pure binary64 calls (points with a refused lane then have no value),
and `--ground-truth none` runs no reference pass. The stability run
(`profile --stability`) evaluates flat points in binary64, in the checked
mode with the lane rescue on and with the default checks (one rotation;
on TIRust's points also the rescaled reduction check), and compares them
with a double-double reference. `--reduction-unchecked` measures the
unchecked mode, `--no-lane-rescue` pure binary64, `--ground-truth arb`
a 500-digit reference, `--ground-truth none` the estimates alone, and
`[evaluation.stability_checks]` in a run card replaces the default checks.
On an expensive process `profile` may leave out the reference or the other
backend; `--ground-truth` and `--all-backends` keep them
([command-line guide](command-line-interface.md#profile)).

### Lane rescue of refused reduction lanes

A one-loop point is reduced lane by lane: one lane per loop family and
Laurent column, a tensor numerator (its coefficients) and the family's
kinematics (propagator shifts, masses, scale, invariants). A reduction
backend may refuse a lane in binary64 (NinjaRS `Unstable` at a nearly
singular cut, TIRust's acceptance check). Such a lane is **rescued**, in the
checked reduction (the
default) and in the unchecked one (`reduction_unchecked=True`, where the
lanes still refused have no value at all: NinjaRS's conditioning screen, a
Euclidean-plane cut, a non-finite result): only its reduction is redone in a
higher carrier, double-double first, then arbitrary precision (500 digits), on the same backend, its rescue reductions always
checked (a refusal there moves the lane to the next carrier, so no value a
higher-precision engine rejects is served; TIRust's rescue engines run its
method choice in these carriers too, so a row its gates refuse is not sent
straight to the dear 500-digit step). Its coefficients are the binary64 ones,
lifted exactly (the numerators are not recomputed); its kinematic inputs are
rebuilt in the higher carrier from the point's improved kinematics (exact
momentum conservation and on-shell external legs in that carrier, with the
call's `kinematics_improvement` variant, exactly as a point evaluated there
is improved; with `"off"` the given point itself). This is why the
rescue cannot live inside the reduction library alone: from its binary64
inputs alone, lifted exactly, the shifts and the invariants stay
inconsistent at binary64's rounding, which the reduction of such a lane
amplifies (measured on NinjaRS: 9e-3 relative at worst on g g > g g g, 9e-10
from the rebuilt inputs); only pyAmpliCol holds the point's exact momenta. The lane's
result, rounded to binary64, takes its place in the point's binary64 sum;
every other lane, and every point without a refused lane, is bitwise as
before. The same holds in double-double (a refused lane is reduced again
in arbitrary precision), for the rotated evaluations of the stability
checks and for the per-point fallback's evaluations. A lane counts as
refused when the backend refuses it in the direct reduction OR in the
reduction-direction check's re-test frame, and a rescued lane is served in
both frames: with a reduction-direction check in the call's checks (also the
default set on TIRust's points), a lane accepted directly but refused in the
re-test frame is rescued, so the point's VALUE can differ, at the rescued
lane's rounding (3e-15 relative on one 2 -> 6 gluon point; no case on 282
flat g g > g g g points), from the same point evaluated with checks without
a reduction check. It never differs from a release without the lane rescue,
which failed such points.

The reduction is linear in the coefficients and the tensor integrals they
multiply are smooth where a Gram determinant is small: the amplification
that made the lane unstable sits in the reduction's own arithmetic, which
the higher carrier removes. A rescued lane is therefore about as accurate as
an accepted binary64 lane (binary64 rounding of its coefficients against the
size of the terms that cancel), not double-double accurate, and it is not
certified by itself: the point's stability estimate (its rotation checks,
the reduction-direction re-test) is formed on the mixed total as for any
point.

When the call runs stability checks without the reduction-direction check
(for instance an explicit `VirtualStabilityChecks(1)`, one rotation, or the
NinjaRS default set of `profile --stability`), a point with rescued lanes is evaluated
again, on such points only, with the call's checks and the rescaled
reduction-direction check of the recommended set, on the backend that
served it (the call's, or its per-point fallback's), and returns that
estimate (its `checks` then include `reduction-rescaled`; its value is
unchanged): one rotation does not see the reduction error of a rescued
TIRust point's other lanes (true error above the one-rotation estimate on
162 of 185 such g g > g g g points and on 30 of 100 such g g > g g g g
points; above the extended estimate on 1 of 185, by 3 %, and on none of
the 100), exactly as a best-effort value's uncertainty includes the
recommended checks. Other points keep the call's checks. The standalone
SDKs' binary64 checks do the same (equal estimates). The selected
(`helicities=`, `color_flows=`), resolved and correlated routes do the same
for every output they return. The re-run costs a whole checked evaluation of
the rescued points (g g > g g g TIRust: 0.42 s per rescued point with it,
0.19 s without, 0.22 s for a direct call with the rotation and the rescaled
check); a best-effort point with rescued lanes is re-run too (its public
estimate then includes the check; its best-effort uncertainty already did).

Lanes a backend ACCEPTS are never rescued, however inaccurate: the rescue
acts on refusals only. On flat 2 -> 6 gluon points (NinjaRS, binary64, one
rotation) 23 of 32 points are accepted, and 10 of those have an estimate
above the default target 1e-5, 3 of them above 1: their accuracy is what
the stability estimate says, and a rescue policy (`VirtualRescuePolicy`)
is what raises it.

`lane.lane_rescue` (a `VirtualLaneRescue`, `None` without one) gives per
carrier the lanes it served (`lanes`, e.g. `(("double-double", 3),)`,
counted over the point's evaluations), `moments` the same for a
loop-induced checked call's term-scale moments (counted apart), `count` and
the highest `carrier`; the lane's `detail` adds "lane rescue: N lanes in
&lt;carrier&gt;" (with checks: "its estimate includes the rescaled
reduction-direction check").
A lane refused at every rescue carrier leaves the point failed exactly as
before (its reason ends with each carrier's status), and the mechanisms
below then act unchanged: `"auto"`'s per-point fallback, a rescue policy's
next level, the best-effort value. `lane_rescue=False` (`Runtime.load` or
`evaluate`; `evaluation.lane_rescue`, `--no-lane-rescue`) turns it off:
refused lanes fail their points exactly as before. `evaluate_resolved` and
`evaluate_correlated` (and their variants) take the same keyword and carry
the same record. Under a rescue policy a level's attempt
(`VirtualRescueAttempt`) records no lane rescue: a point rescued at level 0
that then misses its target is evaluated again at the next level, and its
diagnostic is that level's. The lane rescue's time is part of the call
(`profile`: the reduction stage) and its points are counted in `profile`'s
cause tables under "lane rescue". Its engines (one per rescue carrier and
backend) are built once, at the first refused lane, and kept: the call that
meets a runtime's first refused lane also pays that one-time build. Measured:
NinjaRS's double-double engine 2.9 s on g g > g g g g and 4 s on
g g > g g g g g, TIRust's 0.03 to 0.4 s; NinjaRS's 500-digit engine about
35 s on 6-gluon points. Memory: about 19 MB (NinjaRS double-double) and
640 MB (NinjaRS 500 digits) on 6-gluon points, about 57 MB for TIRust's
500-digit engine. A rescue of many refused lanes is done in parts of about
2 GiB of lane inputs, so its memory grows little with the number of refused
points (64 copies of a `g g > z z g` point whose double-double lanes are refused
peak at 2.3 GiB). The budget covers the lane inputs, not the whole process, and
is not configurable; values, statuses and counts do not depend on it.

### NinjaRS's cancellation rescue

In the checked reduction (the default of `evaluate`, `check` and the
stability run of `profile`; off with `reduction_unchecked=True`, the
"maximally optimistic" mode `profile --runtime` times), NinjaRS measures, for
every lane its binary64 reduction serves, an error estimate: the unit
roundoff times the moduli of the terms it summed (each coefficient times its
master integral, and the rational terms), over the lane's finite part. A
lane whose estimate exceeds its target (a nearly degenerate cut, e.g. a
two-mass triangle with P² close to Q² in g g > g g g, cancels its bubble
coefficients by many orders) is reduced again, within NinjaRS, in
double-double: every cut level and master at the point improved in
double-double (pyAmpliCol's kinematics improvement, the same point the lane
rescue above and a double-double evaluation use: exact conservation and
on-shell external legs in that carrier), only the numerator's coefficients
staying the binary64 ones. pyAmpliCol hands NinjaRS that point lazily, for
the lanes it asks for only: per lane the low parts of its shifts, invariants
and (when not exact) squared masses against the binary64 values, whose high
parts are the binary64 pass's inputs bit for bit. A re-reduced lane whose own
estimate still misses the target is refused (status `Unstable`,
"cancellation rescue: ...") and goes to the lane rescue above; every other
lane keeps its binary64 value bit for bit. A point such a lane leaves
without a value (the lane rescue off, or refusing too) is, under the default
`on_failure="best-effort"`, returned with its best value, status
`"best-effort"` (never a success), the refusal and an uncertainty
(`VirtualBestEffort`, below): its best-effort evaluation is the unchecked
reduction with NinjaRS's cancellation rescue kept on, which serves such a
lane its better value (the binary64 one or the re-reduced one, whichever
NinjaRS's estimate prefers) instead of refusing it; `"return"` keeps the point
failed, `"raise"` raises. In a binary64 evaluation through the Python API
the improved point of these rescues (NinjaRS's and the lane rescue's) is
always the default variant's (z-shift), whatever `kinematics_improvement`
says, `"off"` included (measured: the projection variant gives the same
worst and median digits on g g > g g g, g g > g g g g and g g > t t~ g);
NinjaRS uses its own repair (exactly zero invariants made light-like) only
for a lane no improved point reaches.

The target is the call's `reduction_target` (default 1e-5, the relative
accuracy of each point's result) divided by a safety factor of 64
(`reduction_policy::RESCUE_SAFETY`): a point's error is at most its largest
lane error times the cross-lane condition number Σ|lane| / |Σ lane| (measured
1.5 to 12 on g g > g g g, growing with the number of lanes), and NinjaRS's
estimate bounds a lane's error, so a lane target of `target / 64` keeps the
point within `target` where the lanes cancel by less than 64 (a margin of
about 5 over five gluons for higher multiplicities). Measured (checked binary64
against double-double references on g g > g g g, g g > g g g g, g g > t t~ g
and u u~ > e- e+ g g g): no point below 5 digits and a worst point error of
0.014 of the target. A lane small in its sum is judged more strictly than
needed, which costs time only.
The lane rescue's own reductions (double-double, MPFR) take the same lane
target: a target far below what any carrier reaches makes every flagged lane
climb each carrier's precision ladder and still be refused (slow), so the
point ends best-effort or failed.

Each point's lane diagnostic records it in its own field,
`VirtualLaneDiagnostic.reduction_rescue` (`VirtualReductionRescue`, None when
NinjaRS re-reduced no lane of the point): `lanes` gives per precision
(`"double-double"`) the lanes NinjaRS re-reduced and served, counted over the
point's evaluations (the reference and its rotated evaluations), `estimate`
the largest relative error estimate of those re-reductions (each at most the
lane target). `lane_rescue` (`VirtualLaneRescue`) keeps its meaning: lanes the
backend refused and pyAmpliCol's lane rescue served; NinjaRS's own rescue
never appears there and does not add the rescaled reduction-direction check
to the point's estimate. A rescued lane's precision is limited by its
binary64 coefficients (about 8 digits where the cancellation was
catastrophic); the rescue removes the loss of all digits, not the
coefficients' rounding.

NinjaRS's generic engine (the binary64 lanes routed to it: squared masses or
invariants between 0 and 1e-9 in the model's units, or an invariant within
1e-9 of a real squared mass; and every double-double and arbitrary-precision
evaluation) has the same rescue in the checked mode, its cancellation
ladder: the same lane target, a lane whose measured loss misses it reduced
again in a higher precision chosen from the loss (double-double for a
binary64 base, MPFR above), refused `Unstable` for the lane rescue when no
precision tried meets the target, and recorded in `reduction_rescue` (a
precision above double-double as `"arbitrary"`). At the default target a
double-double evaluation's lanes keep about 70 of their 106 bits even at the
worst `g g > g g g` points measured, so the ladder rarely acts there; a
smaller `reduction_target` makes it act. The unchecked mode runs neither.

Lanes served without accuracy evidence. A lane NinjaRS's generic engine finds
below the resolution of its own terms (`BelowResolution`: its value lies below
the rescue precision's rounding of the terms it sums; a lane zero by a symmetry
and a lane whose terms cancel beyond every precision tried look alike), and a
lane the fast engine's rescue measured above its target but could not take
without refined kinematics (an on-shell massive leg, for a caller that supplies
no improved point: the Python reference executor, a re-test frame), are served
at their value; the point's value is returned, and its accuracy is NOT
established: `VirtualLaneDiagnostic.uncertified` names the reasons ("a
reduction lane vanishes within the resolution of its own terms (no symmetry
proof)", "a reduction lane is outside NinjaRS's rescue domain without refined
kinematics"), the detail adds "accuracy not established: ...", and
`accuracy_established` stays False, whatever the point's stability estimate
says. The same holds for a VANISHING lane: one refused by NinjaRS's rescue and
by every carrier of the lane rescue whose best value at the highest precision
tried is consistent with zero within its own absolute bound in every Laurent
coefficient ("a reduction lane vanishes within the resolution of its own terms
at double-double | arbitrary precision; no symmetry proof"); a refused lane
whose best value is not consistent with zero stays refused (best effort). A
binary64 lane that NinjaRS's fast-engine rescue refuses, and whose re-reduced
(double-double) value is consistent with zero within that re-reduction's own
absolute error estimate in every Laurent coefficient, is served the same way
(reason "... at double-double; no symmetry proof") by the reduction itself,
without going to the lane rescue: a default binary64 evaluation of a
configuration that vanishes identically (the Born-zero helicity rows of a
resolved g g > g g, say) touches no Symbolica state and needs no licence, as
before the rescue existed. What this gives up: a lane that loses more than
about 100 bits to cancellation and is in truth not zero is returned at its ~0
re-reduced value, uncertified, instead of being recovered by the lane rescue's
arbitrary-precision carrier; a caller who wants that recovery asks for it with
a rescue policy: a level whose result has such a lane is never met, so the
policy either escalates to a higher carrier or, where its stall rule keeps
that level's result (a level that gains nothing over the one before), returns
it uncertified, with the reason. A refused lane whose re-reduced value is not
consistent with zero keeps the lane rescue, then best effort. The
status stays `"success"` so that generation and every consumer keep working
(the previous release returned the same number without saying so); nothing of
this certifies a value.
Limits: this is the conservative form; a point-level budget (the summed
absolute bounds of such lanes against the point's result) that would certify
the points where such a lane cannot matter is not implemented; exact zeros
proven at generation (colour and fold zeros) are named as such already.
`profile --stability` carries the marking (per point and sample
`uncertified`, the backend total `uncertified_points`), and the
helicity-selected, resolved and correlated outputs carry the same reasons;
so do the CLI's JSON (`diagnostics[].uncertified` of `evaluate --json`) and
the native SDKs: the C ABI's diagnostics record "uncertified" (per successful
point id with such a lane, its reasons; points without one absent), which the
C++, Fortran, packaged Rust and Rust SDK wrappers hand out unchanged
([Native APIs](native-apis.md)). Under a rescue policy a level whose result has such a lane is never met:
the policy escalates, or returns the point not established with the reason
(at its last level, or where its stall rule keeps an earlier level's result);
never as met.

Limits. Lane results of subnormal magnitude (below about 2.2e-308) from the
binary64 fast engine are outside the rescue's accuracy coverage; the generic
engine's ladder never serves a subnormal value as a success. The improved
(cured) kinematics, pyAmpliCol's own and a caller's
higher-accuracy input, feed the fast engine's rescue only: the generic
engine's ladder projects the lane's base-precision inputs onto exact shells
in its rescue precision itself. The Python reference executor (an oracle
path) has no rescue, and its NinjaRS-reduced points are never certified
(uncertified reason "the Python reference executor does not report the
reduction's certification"; a rescue-policy level on it is never met). The
reduction-direction check's re-test frame is rescued with NinjaRS's own
repair of the kinematics (exactly zero invariants made light-like), not the
improved point. Under a rescue policy (`stability=VirtualRescuePolicy(...)`)
each level's lane target is that level's target / 64, not the call's
`reduction_target`. The SDKs' per-point diagnostics do not record which lanes
NinjaRS rescued (as for the lane rescue); the Python API, the CLI and
`profile`'s records do.

### Best-effort values of refused points

Since 1.0.3 a per-point refusal never interrupts a run by default. A point
that no configured alternative accepts (the reduction backend's own
acceptance checks, `"auto"`'s per-point NinjaRS fallback, the last level of
a rescue policy) is evaluated again, from its original exact inputs and on
that point only, without the backends' own acceptance and refusal checks:
exactly what `reduction_unchecked=True` gives for that point and backend
(TIRust's method choice and last resort as computed, NinjaRS with zero
stability thresholds). Where that yields a value, the lane is returned with
it under status `"best-effort"`: never `valid`, `has_value` true, its
refusal kept, and an uncertainty. A point without any value stays a
`"failed"` lane (value `None`).

```python
result = runtime.evaluate(points, mu_r2=scales, reduction="tirust")
result.statuses        # ("success", "best-effort", ...): one per point
result.has_warnings    # True when a point has no accepted value
for warning in result.warnings:  # ResultWarning: one per kind
    print(warning.kind, warning.count, warning.points, warning.message)
lane = result.diagnostics[1]
lane.best_effort.refusal      # e.g. "TIRust Unstable: ill-conditioned Gram ..."
lane.best_effort.uncertainty  # relative uncertainty, or None
lane.best_effort.source       # "stability-and-recommended-checks" | "stability-checks"
                              # | "recommended-checks" | "none"
```

`VirtualBestEffort` (the lane's `reduction.best_effort`, also
`lane.best_effort`) holds `refusal` (one message per distinct reason class,
with the count of the others), `uncertainty` (the relative estimate of the
value, the `"relative"` metric: each squared-order sector against its own
magnitude), its `source`, `backend_deviation` and `gram_conditioning`
(the record keeps the numbers; a lane detail shows a relative uncertainty or
estimate above 1 as `>1`). The uncertainty always
includes the recommended checks (a rotation and the rescaled
reduction-direction check, `VirtualStabilityChecks(1, True, rescaled=True)`),
run on the refused points only, whatever checks the call asked for:
`"stability-and-recommended-checks"`: the call's own checks together with
the recommended ones (at least the larger of the two estimates; the lane's
public `stability` estimate stays that of the call's own checks);
`"stability-checks"`: the call's checks already include the recommended
ones; `"recommended-checks"`: the call asked for no checks (the public
result then carries no estimate); `"none"`: no estimate could be formed,
`uncertainty` is None, said so in the lane's detail, never invented. Why:
one rotation alone (the profile cards' check set before 2026-11-19, whose
default now adds the rescaled reduction check on TIRust's points) under-states
the error of an unchecked TIRust value of a Born-interfered process. Measured
with the shipped profile cards' check set then (one default rotation; explicit TIRust,
binary64, flat points seed 1 at sqrt(s) = 1000, truth = double-double), the
one-rotation estimate covered the true error of 220 of 722 u u~ > t t~ g g
best-effort points and 39 of 65 u u~ > d d~ e+ e- ones; with the
recommended checks included, 722 of 722 and 65 of 65 (the C ABI alike: 221
-> 722 of 722 and 42 -> 64 of 65). A user who runs weak checks (one
rotation) thus still gets an uncertainty that covers the measured errors;
the lane's public `stability` estimate is that of the checks asked for and
can be optimistic for a best-effort value (compare it with
`best_effort.uncertainty`). `backend_deviation` and `gram_conditioning` are
TIRust's own lane-level measures of the refused lanes, returned by the native
reduction as data next to the reason texts (never read from them; the C ABI's
record carries the same two numbers): the largest method-choice deviation
between a lane's two frames relative to its term scale, and the smallest
conditioning estimate of a lane its stability threshold refused (Gram,
Cayley or coordinate-system measure; zero for an exactly singular pivot);
None where no refused lane states one (e.g. NinjaRS's refusals). Neither is
the value's accuracy: that is `uncertainty`. The lane's `reduction` records the
backend whose unchecked reduction gave the value (`unchecked=True`).

`result.warnings` is data, computed from the lanes, never emitted: a tuple
of `ResultWarning(source, kind, message, count, where, points)` (one entry
for the best-effort points, one for the failed ones; `"numerical"` source).
Nothing is printed, logged or warned per point or per call, so Monte-Carlo
logs cannot be swamped; `result.emit_warnings()` is the opt-in that turns a
result's warnings into ONE `pyamplicol.NumericalAccuracyWarning` (a
`UserWarning` subclass, filterable with the standard `warnings` module).
`Generator.generate` and `pyamplicol.api.check` return the known, benign
dependency log events they trigger in their result's `warnings` (source
`"symbolica"` or `"ufo-model-loader"`) instead of printing them, and so the
Python warnings a UFO model's own modules raise when they are compiled (source
`"ufo-model"`, for example Python 3.12's `SyntaxWarning` for an invalid escape
such as `'\lambda'` in a TeX name; one entry per compile).

`on_failure` selects the policy: `"best-effort"` (the default; `None`
means it), `"return"` (such points stay failed lanes, no extra evaluation)
and `"raise"` (the default before 1.0.3: `EvaluationError` at the first such
point). Accepted points are evaluated exactly as before, bitwise and at the
same cost; only refused points pay for their best-effort evaluation (one
unchecked evaluation with the call's checks and the recommended checks;
two when the call runs the cached reduction-direction check, which does not
combine with the rescaled one in one evaluation). A runtime already loaded with `reduction_unchecked=True` has no
checks to override: its failed points stay failed. Under a rescue policy
only the last level serves best-effort values (`rescue_counts` counts them
under `"best-effort"`).

### Observables of loop-induced processes

The correlated, resolved and selected calls serve loop-induced processes with
the same result types (`contribution = "loop-induced"`), as quadratic forms on
the point's loop amplitude vector (nothing is reduced again; full colour
only). Colour histories and spin classes are declared at generation
(`correlators=CorrelatorConfig(...)`), their colour matrices stored with the
artifact:

```python
from pyamplicol.correlators import CorrelatedRequest

many = runtime.evaluate_correlated_many(
    points,
    {
        "total": CorrelatedRequest("born"),          # |A|^2
        "T1T4": CorrelatedRequest("T1T4"),           # <A|T_1.T_4|A>
        "spin": CorrelatedRequest("born", {4: v}),   # leg 4's wavefunction -> v
    },
    mu_r2=scales,
)
rows = runtime.evaluate_resolved(points, mu_r2=scales)           # per helicity
anchors = runtime.evaluate_resolved(
    points, mu_r2=scales, color_resolution="amplitude-basis"
)                                                                # per basis element
one = runtime.evaluate(points, mu_r2=scales, helicities=["h0"])  # |A(h0)|^2 / avg
```

A spin vector v is expanded on the leg's polarisation vectors, which span
exactly the vectors transverse to its momentum p (v.p = 0; for a massless leg
the part along p vanishes by the Ward identity): for a transverse v the
value is the literal-source one of a Born-interfered virtual. A part of v
with v.p != 0 (for example the rounding of a k_perp built in binary64) is not
read: the value is that of the transverse vector the expansion keeps, and
the stability estimate carries the dropped part's size (the check
`spin-transverse`), so a vector far from transverse is served with an
estimate of the value's own size rather than refused. One `evaluate_correlated_many` call is one evaluation
of the points whatever its spin vectors: every request is formed on the same
amplitudes. A single-helicity selection divides by the total's average, so
the selections of every row sum to the total, and its dressing is pruned to
the selected rows (every family that drops a link runs its pruned copy).
The amplitude-basis anchors are basis-dependent parts whose sum is the
helicity's value. Colour-flow selection does not exist for loop-induced
processes.

### Helicity selection of Born-interfered virtuals

A Born-interfered virtual selects its Born helicity rows at every colour
accuracy, with the tree engine's helicity IDs
(`h:<values in leg order>`) or the runtime's `h<index>`:

```python
one = runtime.evaluate(points, mu_r2=scales, helicities=["h3"])
half = runtime.evaluate(points, mu_r2=scales, helicities=ids[: len(ids) // 2])
rows = runtime.evaluate_resolved(points, mu_r2=scales, helicities=["h3", "h7"])
```

At next-to-leading and full colour the colour is contracted: a selection
keeps some helicity rows with every colour component of their Born, the
selected value is the sum of those rows' `evaluate_resolved` entries (one
helicity is its entry, bitwise up to the sign of a zero), and a complete set
of selections sums to the unselected value within rounding. Colour flows
exist at leading colour only (`color_flows=` there); at NLC and full colour
they are refused with a `CompatibilityError`. A selected call evaluates only
the selected helicities and nothing more: it forms the kept rows' Born and
counterterm trees, dresses the loop links those rows reach (every family
that drops a link runs its pruned copy) and reduces only the lanes of the
families they reach; `evaluate_resolved(helicities=...)` forms only the kept
rows' resolved columns (at leading colour the kept rows' and kept flows'
basis elements). A stored artifact serves the selection without
regeneration. The correlated evaluations take no helicity or colour-flow selection (the v2
rule of both process types). The native SDKs serve the same helicity
selections ([Native APIs](native-apis.md)).

## Split totals by squared coupling order

Recurrence, compiled and on-the-fly artifacts know the exact coupling orders
of every amplitude contribution (a compiled artifact records the order of
every amplitude root; an on-the-fly artifact derives them from its query
traces). `evaluate_orders` returns the unchanged total and one partial per
squared coupling order, including the interference between different
amplitude orders:

```python
split = runtime.evaluate_orders(points)
print(split.amplitude_orders)  # e.g. ((("QCD", 2),), (("QED", 2),))
print(split.orders)            # (("QCD", 2), ("QED", 2)), (("QCD", 4),), ...
assert split.total == runtime.evaluate(points)
qcd = split.for_order((("QCD", 4),))
```

`values` has shape `(point, squared order)`; each `sectors` entry lists its
contributing ordered amplitude-order pairs, following the Born order axis of
`VirtualEvaluation`. Orders count fundamental couplings, list every pairwise
sum (also structurally vanishing interference) and omit zero powers.
`sum_orders()` adds the partials explicitly; it equals `total` up to rounding.
The global `helicities` and `color_flows` selectors and `precision` behave as
in `evaluate`; per-point selectors (`helicity_by_point`,
`color_flow_by_point`) are not accepted. Recurrence, compiled and on-the-fly
artifacts serve the split at leading and full colour and at every precision
they evaluate (on-the-fly: binary64); the C ABI
(`rusticol_runtime_coupling_orders_json`,
`rusticol_runtime_evaluate_orders_f64`) and the C++, Fortran and Rust clients
serve the same artifacts in binary64. Eager artifacts raise
`CompatibilityError`.

### Virtual and loop-induced results by squared order

On a virtual runtime (Born-interfered or loop-induced) `evaluate_orders` is
an order-split view of ONE `evaluate` call with the same arguments
(`mu_r2`, `poles`, `stability_checks`, `reduction`, ...): a
`VirtualOrderEvaluation` whose `evaluation` is that `VirtualEvaluation`.
Nothing is evaluated twice and no order is summed silently:

```python
view = runtime.evaluate_orders(points, mu_r2=scales)
view.orders            # the squared-order sectors (each with its (Born, loop) pairs)
view.born_orders       # the Born squared orders (empty for a loop-induced result)
view.for_order(view.orders[0])        # per point: LaurentCoefficients of one sector
view.born_for_order(view.born_orders[0])  # per point: the Born of one order
view.sum_orders()      # explicit per-point sum over the sectors, per Laurent coefficient
view.sum_born_orders() # explicit per-point sum over the Born orders
```

The sum of the partials is an identity. The test suite checks it against
`evaluate_resolved(...).total()` summed over the sectors, a different
contraction of the same amplitudes, to rounding: within gamma_n S, the
binary64 summation bound of the n resolved entries against the
pre-cancellation scale S. The walkthrough (`examples/python/loop_walkthrough.py`)
checks it against another public path at the same settings that does not
read the partials: for a loop-induced example (`g g > z g g`,
`g g > e+ e- m+ m-`) the sum of one call per helicity (`helicities=[h]`,
each forming only that helicity's rows, a different contraction); for a
Born-interfered one the correlated route's `"born"` history summed over the
sectors (within 28
units of roundoff of S for `u u~ > t t~ g g`; bitwise for
`u u~ > d d~ e+ e-`, where it reads the same contraction as the plain
evaluation, so there it checks the split's bookkeeping only: that example's
resolved evaluation takes about 9 GiB at one point). The walkthrough prints
the deviation in units of roundoff of S and requires it within ten times
the evaluation's own estimate.

## Check a one-loop request

```python
from pyamplicol.api import check

report = check("loop_gg_zgg_generate.toml", points=3)  # or an artifact directory
for process in report.processes:
    print(process.process, process.status)
    for row in process.rows:
        print(row.check, row.subject, row.carrier, row.ratio, row.verdict)
assert report.exit_code == 0
```

`check` regenerates the request in memory and runs the pole check (Catani's
operator; loop-induced: finiteness), the Ward check and the
Goldstone-equivalence probe where it applies; see
[the command-line guide](command-line-interface.md#check) for the criteria,
the carriers and the report's fields.

## Split totals by power of N_c

Tree artifacts generated with `color.accuracy = "strict-lc"` or
`"strict-nlc"` (the formal 1/N_c expansion), or with full colour and
`color.graded = true`, report their colour sum split by N_c degree.
`evaluate_graded` returns, per point, the N_c^degree term of the expansion
evaluated at N_c = 3, summed over the selected helicities:

```python
config = RunConfig(action="generate", color=ColorConfig(accuracy="full", graded=True))
runtime = Runtime.load(Generator(config).generate("u u~ > g g", "artifacts/uux_gg").output)
graded = runtime.evaluate_graded(points)
print(graded.degrees)             # (3, 2, 1, 0, -1): from the leading degree P down
print(graded.reference_degree)    # 3 = n_g + n_qqbar
leading = graded.for_degree(3)    # the strict LC value at every point
beyond_lc = [total - lc for total, lc in zip(graded.total, leading, strict=True)]
```

`values` has shape `(point, degree)` and `total` sums the degrees of each
point; for graded full colour it equals `evaluate`, for `strict-lc` and
`strict-nlc` it is their truncated colour sum. A degree reached by the colour
weights but cancelled by the amplitude relations (for example the U(1)
decoupling of gluon traces) is reported with a value zero up to rounding. Per
helicity, the same split is the colour axis of `evaluate_resolved`: one
contracted component per degree, ID `color:nc-degree:<d>`, with `nc_degree`
on the `ContractedColorComponent` of `runtime.physics`. `precision` behaves
as in `evaluate`. Artifacts without N_c degrees (inherited `lc`/`nlc`,
ungraded full colour) raise `CompatibilityError`. For correlated artifacts,
`evaluate_correlated_graded(points, color_correlation=..., precision=...)`
returns a `GradedCorrelatedEvaluation` of `CorrelatedValue` entries with the
same layout; each connection's degrees decrease from its reference degree
`n_g + n_qqbar + r - s`.

## Retain completed OTF preparation

For an on-the-fly runtime, `runtime.save(path)` writes the completed cache
left by evaluation or explicit warm-up. In a later program, load the original
process output with `Runtime.load(...)`, then call `runtime.load_cache(path)`
before evaluating with the same selectors. Both methods return `None`; the
restored calculation accepts new momenta and batch sizes while retaining the
receiving runtime's model parameters.

See the [complete four-gluon example](runtime-and-selectors.md#saving-an-otf-warm-cache)
for generation, saving and restoring, and a check that no queries are rebuilt.
The cache supplements the original process output; it does not replace it or
checkpoint an unfinished cold construction.

## Evaluate Born correlations

Correlations require an explicit `Generator.generate(..., correlators=...)`
declaration. They support **LC, NLC, full colour and the strict (formal 1/N_c)
`strict-lc`/`strict-nlc`**, through a separate Python
direct, generic compiled exact executor. `color.accuracy` selects the correlated
approximation. Supplying `correlators` retains complete underlying amplitudes
and selects direct contraction and compiled generation. Ordinary generation
and evaluation remain unchanged.

```python
from pyamplicol import (
    ColorCorrelator, CorrelatorConfig, Generator, ModelSource, Runtime,
)
from pyamplicol.config import ColorConfig, RunConfig

declarations = CorrelatorConfig(
    color_correlations=(ColorCorrelator.dipole("T13", 1, 3),),
    spin_correlations=((3,), (3, 4)),
)
config = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
generated = Generator(config).generate(
    "g g > g g", "artifacts/gg_correlated",
    model=ModelSource.built_in_sm(), correlators=declarations,
)
correlated_runtime = Runtime.load(generated.output)
point = (
    (500, 0, 0, 500), (500, 0, 0, -500),
    (500, 300, 0, 400), (500, -300, 0, -400),
)
colour = correlated_runtime.evaluate_correlated(
    (point,), color_correlation="T13", precision=40,
)[0]
correlated_runtime.set_spin_correlation_vectors({3: (0, 0, 1, 0)})
spin_colour = correlated_runtime.evaluate_correlated(
    (point,), color_correlation="T13", precision=40,
)[0]
print(spin_colour.real, spin_colour.imag)  # Decimal values, not a forced real part.
correlated_runtime.set_spin_correlation_vectors(None)
```

Instead of explicit colour requests, use
`CorrelatorConfig.all_color(through_order=k, spin_correlations=...)` before
generation to prepare every compatible directed pair of tree-soft connections
through any positive order `k`. The nonminimal catalogue includes emissions from
emitted partons and splitting of auxiliary gluons, and grows rapidly with order.
It adds no kinematic kernels, flavour sums or multiplicity weights. Inspect the
operators actually stored for a selected process with:

```python
for entry in correlated_runtime.available_color_correlations():
    print(entry.id, entry.order, entry.bra, entry.ket)
```

This includes `"born"` and reads the catalogue without initializing amplitude
evaluation. See the [automatic catalogue guide](../correlators.md)
for generation and grouped evaluation.

`evaluate_correlated(momenta, *, color_correlation="born", helicities=None,
precision=16, arithmetic="arbitrary")` returns one `CorrelatedValue` per point. The reserved ID
`"born"` uses the Born metric at the requested colour accuracy; other IDs are the declared
operators. Optional batch-global helicity selectors accept stable IDs or typed
`HelicityConfiguration` objects. There is no colour-flow or per-point selector
argument on this method. Normalization, initial-state averages, and
identical-particle factors are retained, and runtime model-parameter updates
also apply to correlations.

For multiple combinations, `evaluate_correlated_many(points, requests)` takes
a mapping from your result labels to `CorrelatedRequest(color_correlation=...,
spin_vectors=...)`. Its result is a dictionary of tuples:
`result[request_label][point_index].real` or `.imag` selects one contraction
at one phase-space point. Label and point order are preserved. Identical spin
assignments share their amplitudes across colour operators, and unchanged
stages can be reused across different assignments. See the
[two-axis example](../correlators.md#several-requests-and-several-phase-space-points)
for request-centric and point-centric access. Ordinary `evaluate()` on a
correlated artifact gives the Born at the artifact's colour accuracy, equal to
the correlated `"born"` request without spin vectors (for the strict accuracies,
the strict truncation).

The spin-vector mapping uses one-based public leg labels. Each value is a
literal real or complex `(v0, vx, vy, vz)` vector, broadcast across the batch,
or one such vector per point. The nonempty key set must exactly match a
declared spin class: this example permits `{3}` and `{3, 4}`, but not `{4}`.
Vectors are neither normalized nor projected. They are copied into
instance-local state; a failed setter preserves the previous state. `None` or
`{}` resets to ordinary helicity sources; `clear()` releases warmed evaluators
without resetting vectors. The setter affects `evaluate_correlated` and
inherited requests in `evaluate_correlated_many`, not `evaluate` or
`evaluate_resolved`.

`Decimal` vector components retain their digits; a `(Decimal(real),
Decimal(imaginary))` pair represents one complex component without first
rounding it through Python's binary64 `complex`. For example:

```python
from decimal import Decimal

zero = Decimal(0)
correlated_runtime.set_spin_correlation_vectors({3: (
    zero, zero,
    (Decimal("1.0000000000000000000000001"), Decimal("2e-25")),
    zero,
)})
arb = correlated_runtime.evaluate_correlated((point,), precision=80)
dd = correlated_runtime.evaluate_correlated(
    (point,), arithmetic="double-double", precision=31,
)
correlated_runtime.set_spin_correlation_vectors(None)
```

The default is arbitrary precision. Explicit `arithmetic="double-double"`
uses genuine DoubleFloat arithmetic throughout sources, evaluation stages,
normalization and reduction; at most 31 result digits are supported. The same
keyword and Decimal vector syntax apply to `evaluate_correlated_many` and its
explicit request vectors. See the [grouped precision example](../correlators.md#decimal-inputs-and-double-double-arithmetic).

Artifacts without declarations, append generation, partial source coverage,
FFT, eager/recurrence/OTF correlated execution, replay reductions, and
nonidentity process permutations are not supported. Ordered `EmitGluon` and
`SplitGluon` operations have no fixed order cap; generic NkLO colour-connection
order is distinct from LC/NLC colour approximations and does not supply a
complete higher-order subtraction calculation. See [Born Correlations](../correlators.md)
for the bra-adjoint/ket convention, joint spin contractions, JSON declarations,
Ward checks, and current limitations.

The same generated colour catalogue and spin classes are available to the
[C/C++/Fortran/Rust SDKs](native-apis.md#correlated-born-evaluations), whose
correlated evaluation is binary64 and independent of Python/Symbolica.
The Python methods described here retain their precision-controlled executor.

## Select helicities and color flows

Batch-global selectors accept stable IDs or the typed objects exposed by
`runtime.physics`:

```python
selected = runtime.evaluate(
    points,
    helicities=[runtime.physics.helicities[0]],
    color_flows=[runtime.physics.color_flows[0]],
)
```

For one selector per point:

```python
mixed = runtime.evaluate(
    points,
    helicity_by_point=[
        runtime.physics.helicity_ids[index % 2]
        for index in range(len(points))
    ],
    color_flow_by_point=[
        runtime.physics.color_flow_ids[(index // 2) % 2]
        for index in range(len(points))
    ],
)
```

Batch-global and per-point selectors are mutually exclusive on the same axis.
Per-point color selection is LC-only. Rusticol groups mixed selectors while
returning values in original point order.

See [Runtime and Selectors](runtime-and-selectors.md) for the complete selector
contract.

## Update model parameters

```python
runtime.set_model_parameters({"aS": 0.1165, "MZ": 91.1876})
runtime.set_model_parameter("MT", 172.5)
```

Updates are atomic and refresh dependent derived parameters. Unknown,
immutable, non-finite, or invalid values reject the entire update, and so does a
value the artifact does not hold for: a parameter that generation specialised
on, or a vanishing mass that its counterterms were lowered without (see
[Parameter changes an artifact refuses](runtime-and-selectors.md#parameter-changes-an-artifact-refuses)).

`Runtime.load(..., model_parameters=...)` applies a complete mapping before the
runtime is returned. Complex inputs may be represented as Python complex values.

## Group equivalent subprocesses

```python
from pyamplicol.api import group_processes

summary = group_processes("artifacts/pp_jj")
for relation in summary["new_relations"]:
    print(relation["process"], "=", relation["factor"], "x", relation["representative"])
```

`group_processes` evaluates each group representative stored in
`process-groups.json` in f64 at three on-shell points, each with its own
deterministic variation of up to 10% of the external and normalization model
parameters other than masses and widths. Two subprocesses with the same
external particle types are grouped when, through a leg permutation (and
charge conjugation, unless `consider_charge_conjugation=False`), every
resolved helicity and colour
component of one is a common rational factor times the other's;
`only_unit_multiplier=True` accepts only 1.
Subprocesses generated with a selected helicity or colour subset are never
grouped. The map is updated in place and rerunning adds nothing; the artifact
ID and UMAMI files are unchanged. `analysis="none"` only writes the trivial map
of an artifact that has none. This is the `pyamplicol group-processes`
command; see [Process Grouping](process-grouping.md) for the details.

## Precision

```python
f64 = runtime.evaluate(points, precision=16)
high_precision = runtime.evaluate(points, precision=80)
```

On a virtual runtime `precision` unset is the carrier's default: binary64's 16
digits, or with `arithmetic="arbitrary"` (at the call, or at
`Runtime.load(..., arithmetic="arbitrary")`) the default arbitrary-precision
digits, 500 (`loops.v2.reduction.default_arbitrary_digits()`, the native
policy's `DEFAULT_ARBITRARY_DIGITS`); `VirtualArithmeticSpec("arbitrary")` and
`VirtualRescueLevel("arbitrary")` take it too. A number given is never
overridden; tree runtimes keep their own default (correlated calls: arbitrary
arithmetic at 16 digits).

For ordinary `evaluate` and `evaluate_resolved`, precision 16 uses the native
Rusticol runtime without Symbolica computations. Package startup imports
Symbolica to attempt registration of the pyAmpliCol library key; synchronous
registration failures retain the personal-license and restricted-mode paths.
Other positive precision requests load retained exact evaluator state when
the artifact supports it.
Above binary64 the result is the value at the *improved* point of the given
inputs (the kinematics improvement below: the point is first moved onto exact
energy-momentum conservation and the exact external shells in the carrier);
with `kinematics_improvement="off"` Decimal input is evaluated with the
supplied decimal digits as given. Binary64 input cannot gain information
merely by requesting more arithmetic precision: the improvement makes it
consistent, not more accurate.

**Kinematics improvement.** A one-loop or tree evaluation in
double-double or arbitrary precision evaluates the value at the *improved*
point of the given inputs: before anything is evaluated in that carrier,
each point is moved onto exact energy-momentum conservation and the exact
external shells in the carrier's arithmetic, by default with MadLoop's
default (`kinematics_improvement="z-shift"`, MadLoop's `ImprovePSPoint = 2`
with its own fallback to `ImprovePSPoint = 1`, `"rescaling"`), or with
`"projection"` (frame-independent) or not at all (`"off"`); binary64
evaluations only with `kinematics_improvement_binary64=True` (default
False: binary64 values are unchanged). Both are `Runtime.load` defaults and
per-call arguments of every `evaluate*` method; the variants, the chain, the
bounds and the record are described in
[Configuration](configuration.md#kinematics-improvement-of-the-input-points).
Each lane diagnostic records it (`VirtualLaneDiagnostic.kinematics`, a
`VirtualKinematics`; `None` for a binary64 evaluation without the switch), a
rescue attempt per level (`VirtualRescueAttempt.kinematics`: each level
improves the original inputs in its own carrier). Tree results are values
only: a tree runtime's `take_warnings()` returns the record of the most
recent improved call (a summary line, e.g. `"kinematics-improvement:
arbitrary at precision 32 (z-shift): z-shift 4"`, and every typed warning
with its point index; the lines of the C ABI's
`rusticol_runtime_take_warnings_json`), replaced by the next improved call
and not kept while the warnings are muted; the typed warnings are also
issued as Python warnings. The tree binary64 switch runs the native tree
runtime's binary64 code (the C ABI's: the same values bit for bit). Its typed warnings
(`"kinematics-not-improved"`: evaluated as given; `"kinematics-inexact"`: the
produced point misses exactness) are records, not failures. The default is
exact in every frame: where the beams lie along the z axis it is MadLoop's
z-shift bit for bit; in other frames MadLoop's chain produces the
rescaling's point, which keeps a conservation residual of the input's own
order, and the chain finishes it with the projection. Do not switch the
improvement off above binary64 (`kinematics_improvement="off"`): a
near-forward binary64 point can then be served far off without a flag. Near forward, backward and thresholds that
matters: NinjaRS amplifies an input's shell or conservation defect by about
the inverse box Gram determinant, and no rotation check sees it (a rotation
keeps the defect), which the improvement removes.

**Near-forward accuracy.** At a nearly degenerate 2 -> 2 (sub-)box
(forward, backward or threshold kinematics: a small transverse momentum or
a pair near its threshold) a binary64 call WITHOUT stability checks can be
far off with no estimate (NinjaRS's binary64 engine and oneloop's binary64
box integral; g g > z z at sqrt(s) = 500 GeV and theta = 1e-4 is off by a
factor 1e18). Request the recommended checks
(`stability_checks=VirtualStabilityChecks(1, True, rescaled=True)`) there,
which flag such values, and the rescue (`stability=VirtualRescuePolicy()`),
which evaluates them in double-double or arbitrary precision on the
promoted, improved point (within 1e-5 on the points measured). An estimate
is an estimate, not a bound: at W+ W- production at 1 TeV with pT = 4.9 GeV
the binary64 estimate 9.2e-6 accepts a value 4.8e-5 off. Resolved outputs
far below the point's largest (suppressed helicity rows of a boosted
near-forward point, 1e-13 .. 1e-21 of the largest) need about
log10(largest / output) + the conditioning + the target's digits of working
precision: TIRust at 20-32 digits can serve them badly off, which the
recommended checks flag; use 60 digits or more there. The per-point NinjaRS
fallback's guard can miss them too (an estimate, not a bound): at g g > z z,
theta = 1e-4 in a rotated frame, double-double rows 5e-11 of the largest are
served 1e-2 off at a guard estimate of 1e-5.

`evaluate_correlated` always uses retained Symbolica evaluator states through
the separate Python exact executor, including at its default precision 16.
Its default `arithmetic="arbitrary"` is distinct from the explicit
`arithmetic="double-double", precision=31` mode; neither is selected by an
ordinary native SDK precision flag.
Its real and imaginary results remain `Decimal` values; `complex(value)` is an
explicit conversion to ordinary double precision.

Generated C/C++/Fortran/Rust standalone APIs support f64 (`precision=16`) only.

## Stability rescue (one-loop virtuals)

A one-loop virtual runtime can re-evaluate its numerically unstable points in
higher precision by itself. Pass a `VirtualRescuePolicy` to `evaluate` (per
call) or to `Runtime.load` (the default of every `evaluate` call that names
no arithmetic, precision or stability checks of its own). The rescue is off
unless a policy is passed, and it exists only in this Python API: the SDKs,
the CLI and the run card have no rescue (`[evaluation.stability]` stays
refused).

```python
from pyamplicol import Runtime, VirtualRescueLevel, VirtualRescuePolicy

runtime = Runtime.load("artifacts/gg_ggg", model_parameters={"aS": "0.118"})
result = runtime.evaluate(points, mu_r2="1000000", stability=VirtualRescuePolicy())
print(result.rescue_counts)   # {0: 126, 1: 2, 'not met': 0, 'failed': 0} (128 points)
record = result.rescue[17]    # level reached, its carrier, target, met, attempts

custom = VirtualRescuePolicy((
    VirtualRescueLevel("double", rotations=2, target=1e-7),
    VirtualRescueLevel("double-double", rotations=("euler:0.1,0.2,0.3",)),
    VirtualRescueLevel("arbitrary", 40, reduction_check="reversed", metric="finite"),
))
```

A policy is an ordered stack of levels in non-decreasing precision bits,
modelled on gammaloop's stability levels (`runtime.stability.levels`): each
level names how stability is assessed, its working precision and its
reduction backend. Two levels at the same precision must differ in their
backend (`reduction`), e.g. TIRust then NinjaRS in binary64; a repeated
(precision, backend) pair is refused (`ValueError`). Each `VirtualRescueLevel`
has:

- a carrier: `"double"`, `"double-double"` or `"arbitrary"` with `precision`
  decimal digits;
- its stability checks: `rotations` (a count of default rotations, exact
  `Rotation` records or rotation text, including gammaloop's Euler rotation
  `"euler:<alpha>,<beta>,<gamma>"` = Rz(gamma) Ry(beta) Rx(alpha) in radians,
  rounded once to an exact rotation) and `reduction_check` (`"none"`,
  `"reversed"` or `"rescaled"`), as in `VirtualStabilityChecks`;
- a `target` on the stability estimate's `metric`: `"relative"` (each squared
  order against its largest Laurent coefficient), `"finite"` (the finite
  part against itself) or `"scale"` (E <= target x S, the estimate against
  the scale of what cancelled: an opt-in acceptance rule for values that may
  vanish, such as a loop-induced zero, which no relative target can reach);
- its reduction backend `reduction`: `"auto"` (the default: the call's
  `reduction=` request when it names a backend, else the runtime's or the
  artifact's, else the per-type default with its fallback), `"ninjars"` or
  `"tirust"`. An `"auto"` level follows the call's `"auto"` rule (on TIRust:
  the per-point NinjaRS fallback at the level's arithmetic); a level naming a
  backend has no fallback, its next level is the fallback. TIRust's acceptance
  at a level follows the level's `target` (the same calibration as
  `reduction_target`). Naming one backend per level emulates MadLoop's
  `MLReductionLib` order, e.g. `VirtualRescueLevel("double",
  reduction="tirust")` followed by `VirtualRescueLevel("double",
  reduction="ninjars")`. Each level's backend is resolved once, for its
  carrier, before the first point: an explicit one (the level's, or the
  call's inherited by an `"auto"` level) that cannot serve the level's
  carrier is refused (`ReductionUnavailable`; for instance a `"tirust"` level
  in a native extension built without TIRust), never switched.
  Each `VirtualRescueAttempt` records the level's `reduction`
  (`VirtualReduction`: requested, effective, reason), so
  `result.rescue[i].attempts` shows the backend of every level a point
  reached (`result.rescue[i].reduction` is the returning level's).

Only the last level may run without a check; it then keeps every point it
evaluates, with no estimate. How a batch runs:

1. Level 0 evaluates the whole batch.
2. A point that fails (also when one of its rotated evaluations fails) or whose
   estimate misses the target is evaluated again at the next level, from its
   original exact inputs; no lower-precision value is reused (the lane
   rescue, "Lane rescue of refused reduction lanes", happens inside each
   level's evaluation, before a point counts as failed). Escalated points
   are evaluated one per native call, so each carrier builds one executor and
   compiles its kernels once.
3. Accepted points are never evaluated again. A point whose estimate grew,
   against the next lower precision (the same backend's estimate there, else
   the larger where two backends ran), at least by the square root of the two
   levels' unit-roundoff ratio is not escalated either: that is the
   signature of a numerical zero (its value is rounding of the size u^2 while
   its error falls like u, so its relative estimate grows like 1 / u). It
   keeps that level's value with the target not met, and its detail says
   `not escalated`. This stops an integrated zero (g g > z, Landau-Yang:
   4.7e15 in binary64, 8.4e33 in double-double, a growth of 1.8e18 against
   the 4.7e7 needed) at double-double instead of every higher level. A real
   point escalates: its estimate falls with u, or, at a ruined point, stays
   flat and noisy above 1 (HC05 point 29: 13.96 at 50 digits, 48.8 at 57, a
   growth of 3.5 against the 3.2e3 needed); a failed attempt never stops a
   point. At the last level a
   point that evaluates keeps its value with the target marked as not met;
   a point that
   failed at every level is returned with its best-effort value
   (`"best-effort"` lane, the default policy), else as a failed lane
   (raised only under `on_failure="raise"`).

Each lane of the result is the evaluation of the level that returned it: its
values, pole parts, `stability` estimate and diagnostic carrier
(`arithmetic`, `precision_bits`). Its status is `"success"` at level 0,
`"rescued"` above and `"failed"` if every level failed;
`accuracy_established` is `True` exactly when the estimate met the target.
That is the estimate's verdict, not a certificate: the calibrated miss rates
of the stability checks apply (about 0.1 % of binary64 points above their
estimate with one rotation and the rescaled check). `result.rescue[i]` is a
`VirtualRescueRecord` (`level`, `arithmetic`, `precision_bits`, `target`,
`met`, and one `VirtualRescueAttempt` per level tried with its estimate or
failure); `result.rescue_counts` counts the lanes accepted per level, plus
`"not met"` and `"failed"`. Without a policy `rescue` is `None`.

The default `VirtualRescuePolicy()` runs binary64, then double-double, then
arbitrary precision at 57 digits and at 500 digits (the default
arbitrary-precision digits, `loops.v2.reduction.default_arbitrary_digits()`),
each with target 1e-5 on the relative estimate,
one rotation `"euler:0.1,0.2,0.3"` and the rescaled reduction check, every
level `"auto"`. For a loop-induced call requesting `"auto"` (where `"auto"`
takes TIRust with the NinjaRS fallback) it is the **loop-induced default
stack**: TIRust in binary64 at the target, then NinjaRS in binary64, then the
double-double, 57- and 500-digit levels (`"auto"`: TIRust with the per-point NinjaRS
fallback in their arithmetic). A point TIRust refuses at level 0 is recorded
at the NinjaRS level. A call naming a backend (`reduction="ninjars"` or
`"tirust"`) runs the default ladder on that one backend at every level (no
level on the other backend, no fallback): `evaluate(...,
reduction="ninjars", stability=VirtualRescuePolicy())` never evaluates a
point on TIRust. A stack you build keeps each level's named backend (a
level's backend wins over the call's) and its `"auto"` levels take the
call's request.

Field by field, a level is gammaloop's `StabilityLevelSetting` with a backend
(gammaloop `crates/gammalooprs/src/settings/runtime.rs`, `StabilitySettings`
and `StabilityLevelSetting`; the escalation loop of
`integrands/process/mod.rs`): `arithmetic` / `precision` is its `precision`
(`Double`, `Quad` = double-double, `Arb`); `rotations` is gammaloop's
`StabilitySettings.rotation_axis` (shared by every level there, set per level
here), to which pyAmpliCol adds `reduction_check`; `target` with `metric` is
its `required_precision_for_re` / `_im` (one target on pyAmpliCol's estimate;
`metric="relative"` normalises by the result as gammaloop's `check_on_norm`
does); `reduction` is the reduction backend, which gammaloop has no
counterpart for. As in gammaloop, the levels run in order, a point stops at
the first level that accepts it and the last level keeps its result.
gammaloop's `escalate_if_exact_zero`, `loop_momenta_norm_escalation_factor`
and `escalate_for_large_weight_threshold` have no counterpart (a loop-induced
zero is accepted by the `"scale"` metric).

The default ladder differs from gammaloop's defaults (f64, f128, 1000-bit arb,
target 1e-5, the same rotation) in three ways:

- the rescaled reduction check is added, because a rotation keeps every
  master integral's invariants and cannot see its own rounding;
- arbitrary precision is two levels, 57 digits (pyAmpliCol's calibration
  carrier) and 500 digits, instead of one at 1000 bits (set
  `VirtualRescueLevel("arbitrary", 302)` for gammaloop's). The last level
  serves what 57 digits gets wrong (points of a nearly vanishing box Gram
  determinant: TIRust #40, NinjaRS #15, right at 100-150 digits); the 57-digit
  level serves every other point that reaches arbitrary precision at a
  fraction of the cost (one 500-digit evaluation costs 1.7 to 10 times one at
  57 digits; on 200 HC05 `g g > x0 g g` points, 25 of the 27 that leave
  double-double stop at 57: 770 s with the level, 1489 s without);
- the target applies to pyAmpliCol's error estimate, which sums the deviations
  of every reduction lane with a safety factor of two, not to the spread of the
  rotated values.

For a Born-interfered process every pole selection (`poles=`), colour
accuracy and selection (`helicities=` at every accuracy, `color_flows=` at
leading colour) is supported; every level and every rotation evaluates the
selected rows only. A loop-induced process is rescued with what it serves: the pole
selections `"all"` and `"none"`, full colour and its helicity selections
(`helicities=`); it has no colour flows to select (`CompatibilityError`). The reduction backend (`reduction=`) is
resolved for every level's carrier before the first point is evaluated: an
explicitly requested backend that cannot serve one of them is refused, an
`"auto"` one records its choice per level in the lane diagnostics and the
attempts. `stability=` together with
`arithmetic`, a non-default `precision` or `stability_checks` is refused with a
`CompatibilityError` (the levels own them), as is a policy on
`evaluate_resolved` and `evaluate_correlated(_many)`, and a load-time policy
with a load-time arithmetic or precision. Checks cost about one extra
evaluation per rotation plus a fifth to a third for the rescaled check (one
rotation and the rescaled check: 2.35 times plain binary64 on g g > g g g); never time a
benchmark with a policy. Double-double and arbitrary-precision levels read the
artifact's saved Symbolica state under the pyAmpliCol package key, as an
explicit `arithmetic="double-double"` call does.

## Garbage collector

Every `Runtime` evaluation method (`evaluate`, `evaluate_with_prec`,
`evaluate_resolved`, `evaluate_resolved_with_prec`, `evaluate_orders`,
`evaluate_graded`, `evaluate_correlated`, `evaluate_correlated_graded`,
`evaluate_correlated_many`) pauses Python's cyclic garbage collector while it
runs and restores the collector's state when it returns (as `timeit` does;
nested and concurrent calls restore it when the last one returns). A call
allocates many short-lived containers and creates no reference cycles, so
reference counting frees all of them when it returns; without the pause the
collector's young-generation passes would promote them while the call runs, and
every few calls a full pass would walk every tracked object of the process
(CPython 3.11: 60-120 ms per pass, up to ~20 % of a repeated binary64 call).
Values are unchanged. Cyclic garbage that your own code (or another thread)
creates while calls run is collected after them, so it lives a little longer:
peak memory can grow by a bounded amount if a driver creates much such garbage
between calls. While calls of several threads overlap continuously, a returning
call runs one young collection every second (every tenth one a full
collection), so the collector is never held off indefinitely. The pause cannot
tell a `gc.disable()` made by another thread while calls run from its own: the
last call to return turns the collector back on; disable it from the same
thread outside the calls, or set `PYAMPLICOL_GC_PAUSE=0` in the environment
(read at each call) to leave the collector alone.

## Profile from Python

```python
from pyamplicol import BenchmarkConfig, BenchmarkRunner

config = BenchmarkConfig(
    target_runtime=1.0,
    batch_size=128,
    precision=16,
    warmup_runs=2,
    minimum_samples=5,
    color_flow_ids=("1",),
)

result = BenchmarkRunner(config).run(runtime, points=points)
print(result.wall_time_per_point)
print(result.evaluator_time_per_point)
print(result.uncertainty.standard_error)
print(result.uncertainty.relative_standard_error)
```

`BenchmarkResult` also contains calibrated repetitions, sample count,
environment metadata, native timing breakdown, stage attribution, and work
counters when the runtime exposes them.

The runnable reference is
[`examples/python/benchmark.py`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/python/benchmark.py).

A one-loop artifact or runtime returns a `benchmarking.VirtualProfileResult`
instead: the per-point time of at least `minimum_samples` calls of
`batch_size` points each, more until they add up to `target_runtime`
seconds, after `warmup_runs` untimed ones, a new batch every call (a path
without `points`: the distinct flat points drawn with
`evaluation.phase_space`'s seed and energy, point i from seed + i,
`benchmarking.profile_points` gives the first ones; given `points` are taken
in order, cycled when there are fewer than the calls need)
(`seconds_per_point`, the median call; `low`, `high`) and `stages`, the time
per point in each stage group (trees, dressing, scatter, reduction, rest)
in the shares read from the native executor's stage report of the same
calls (they add up to `seconds_per_point`), on the loaded runtime's own
thread pools (`pyamplicol profile` times one core; `threads` says what the
calls ran on), with the
backend record (`reduction`) and the setting (`unchecked`). A `RunConfig`'s
`evaluation.reduction`, `reduction_unchecked` and `mu_r2` select the backend,
the unchecked timing mode and the scale when a path is loaded:

```python
from pyamplicol.config import resolve_config

config = resolve_config(
    {"action": "benchmark", "evaluation": {"reduction_unchecked": True}}
).effective
profile = BenchmarkRunner(config).run("artifacts/loop_gg_zgg", points=points)
print(profile.seconds_per_point, dict(profile.stages))
```

## Convenience functions

```python
from pyamplicol import benchmark, generate, load

generated = generate(
    "d d~ > z g",
    "artifacts/builtin_ddbar_to_zg",
    model=ModelSource.built_in_sm(),
    mode="replace",
)
runtime = load(generated.output)
profile = benchmark(runtime, points=points)
```

The class-based services are preferable when reusing configuration, progress
sinks, compiled models, or loaded runtimes.
The one-shot `generate(...)` function also accepts the same
`correlators=CorrelatorConfig(...)` keyword as `Generator.generate(...)`.

## Errors

All public failures derive from `PyAmpliColError`:

```python
from pyamplicol import EvaluationError, GenerationError, PyAmpliColError

try:
    runtime = Runtime.load("artifacts/pp_zjj", process="missing")
except EvaluationError as error:
    print(f"could not load runtime: {error}")
```

Useful subclasses include configuration, model, generation, artifact,
compatibility, dependency, and evaluation errors. Catch the narrowest type you
can handle; catch `PyAmpliColError` at an application boundary.
`ProcessSelectionError`, an `EvaluationError` with key `"process-not-served"` or
`"process-ambiguous"`, refuses a process selector that matches no process or
several. `ReductionUnavailable`, a `CompatibilityError` with key
`"reduction-unavailable"`, refuses an explicit reduction backend that cannot
serve the call. A refused one-loop request or parameter binding is a
`GenerationError` whose `key` names the rule.
`NoTreeDiagramError`, a `GenerationError` with key `"no-tree-diagram"`, refuses
a tree-level request that has no Feynman diagram at any coupling order (no Born
amplitude in the model, or a request violating a conservation law). It is raised
after process expansion and before any execution lane is built, so it reads the
same in every execution mode and for the built-in SM and UFO models; its
`processes` attribute lists the request expressions without a diagram and
`coupling_orders` the requested limits (empty: none). Its message gives the
conservation law a process violates; otherwise it says that the process may be
loop-induced, which a one-loop request serves (`[noborn=QCD]`,
`process.loop_coupling_orders`); a setting that also removes the request is
mentioned as also excluding it. `RequestFilterError`, a `GenerationError` with
key `"request-filter"`, refuses instead a request that has a Born but whose
settings remove it: `process.max_quark_lines`, `process.max_coupling_orders`,
or, under the default `minimal` coupling-order policy, the model's expansion
orders for the orders the request leaves open. Its message names the settings
and what each removed, and says which must be relaxed to serve the request: one
of them, or several together when each alone keeps it empty; it never suggests a
loop. `processes` lists the requests so emptied and `settings` those settings.
Inside a multiparticle request, members without a diagram are skipped with a
warning as before; the request is refused only when no member has one.
`ProcessIdCollisionError`, a `GenerationError` with key
`"process-id-collision"`, refuses before anything is written a generation or
append that would give one public ID (a process ID or a process alias ID) to two
processes of the artifact; the message names both, `process_ids` the shared IDs,
and an appended-to artifact is left as it was.
`NativePlatformError`, a `DependencyError`, means that this platform cannot
load a native library at all (for example a glibc that lacks a version the
library needs; see
[Native libraries and glibc](installation.md#native-libraries-and-glibc)).
`ResourceExhaustedError` means that this process can no longer map native
code (its memory maps are exhausted): start a new process (see
[Troubleshooting](troubleshooting.md#resourceexhaustederror-memory-maps-exhausted-in-this-process)).
`SymbolTableError` means that this process's Symbolica symbol table cannot
hold pyAmpliCol's aligned symbols; the message names the cause, and a new
process is needed (see
[Symbolica symbols in one process](#symbolica-symbols-in-one-process)).

## Symbolica symbols in one process

pyAmpliCol keeps some Symbolica symbols at fixed relative ids (the scalar
predicates and its canonical symbols), so that generated records do not
depend on what the process computed before. It reserves them once per
process, at its first generation of a one-loop request, check, model
compile or load of a stored Symbolica state: about 2.4 s and 340 MB, which
those calls spend anyway. A binary64 runtime, and a tree generation or a
plan on the built-in model, never reserve; a tree generation or a plan on a
model with contact contracts (the scalar HEFT model) and the first
evaluation above 16 digits do. Generations from
several threads run in parallel. Code that also loads stored Symbolica
states or expressions with Symbolica directly should call
`pyamplicol.reserve_symbols()` first: a state that names pyAmpliCol's
symbols, loaded before the reservation, holds them at other ids, and the
reservation then raises `SymbolTableError`: pyAmpliCol never takes over a
reserved name it did not create itself, whatever its id or attributes. So
does a symbol created by another thread's own Symbolica calls during the
reservation. Nothing is computed on foreign or misplaced symbols. The
reservation, a later growth of a block of canonical symbols and the load of
a stored state run on one helper thread of pyAmpliCol while the calling
thread waits. pyAmpliCol never changes the process's signal handling. Ctrl-C,
or any exception a signal handler raises, returns control at once: the step
completes in the background (the reservation takes about two seconds) and
leaves the reservation consistent; Symbolica symbols your own code creates
directly in the meantime make it fail, as from another thread. Calling
pyAmpliCol from inside a Python signal handler is not a supported use (as
for any library that keeps locks), nor is calling it from inside a Python
callback that Symbolica itself invokes (such a call during one of these
steps raises `SymbolTableError`). A child forked in licensed mode gets its
own helper thread, at fork time or, when that did not happen (a fork during
pyAmpliCol's import, a Ctrl-C in the child's fork handlers), at its first
pyAmpliCol call, and the same guarantees as its parent. Only a call made in
the child before pyAmpliCol's own fork handler has run (from an at-fork
handler registered before pyAmpliCol was imported), or while another call
of the process is starting the helper, raises `SymbolTableError` saying the
initialisation has not finished; it succeeds once the fork handlers have
run, or that start has returned. A process forked while such a step is in
progress raises `SymbolTableForkError` at its first reservation; fork before or after, or
use the spawn start method. Exceptions injected into a thread from another
thread (`PyThreadState_SetAsyncExc` and tools built on it) are out of scope.
Using pyAmpliCol from several interpreters in one process is not supported.

pyAmpliCol fixes its Symbolica mode when it is imported: a licence (or
Symbolica's `set_license_key`) set after the import takes effect for
pyAmpliCol after a restart, or when it is set before pyAmpliCol is imported.
Without a licence, and with pyAmpliCol's key not in effect, Symbolica runs
in restricted mode: one live process uses Symbolica at a time, on one
thread. These steps then run on the calling thread: a Ctrl-C in the middle
of one leaves part of a block registered, after which every later step
raises `SymbolTableError` saying that the process must be restarted. A
pyAmpliCol call from a second thread, or from a child forked after
pyAmpliCol used Symbolica, raises `SymbolTableError` saying why, before
Symbolica is touched. Any other second consumer of the permit is aborted by
Symbolica, and pyAmpliCol cannot refuse it: another process started while
the first lives (spawned, started by a fork server or by `exec`, or
unrelated), or Symbolica work your own code did first on another thread
(Symbolica does not tell which thread holds its permit). So in restricted
mode pyAmpliCol must be the first and only user of Symbolica, in one live
process, on one thread; the remedy is a licence, or to let the first process
end.

A thread of the host that registers names in pyAmpliCol's private
namespaces while pyAmpliCol is claiming them is not supported: pyAmpliCol
verifies every attribute Symbolica lets it read, but not attached functions.

## API design notes

- Public result and metadata objects are immutable dataclasses or typed facades.
- Artifact paths are normalized to absolute paths at service boundaries.
- `Generator.generate(..., mode="error")` refuses an existing destination.
- `Runtime` is bound to one selected process; load another instance for another
  process in the same multiprocess artifact.
- Process artifacts are trusted executable inputs. Normal loading validates the
  schema, path confinement, references, target compatibility, and runtime ABI.
- Use explicit payload validation only for an intentional whole-artifact
  corruption audit; it is not required before every load.

## Further reading

- [Configuration](configuration.md)
- [Generation Modes and Evaluators](generation-modes-and-evaluators.md)
- [Runtime and Selectors](runtime-and-selectors.md)
- [Born Correlations](../correlators.md)
- [Correlation Conventions](../correlator-conventions.md)
- [Artifacts and Portability](artifacts-and-portability.md)
- [Native APIs](native-apis.md)
