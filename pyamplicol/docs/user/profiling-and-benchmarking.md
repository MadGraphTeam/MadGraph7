---
title: "Profiling and Benchmarking"
nav_order: 5
has_children: true
---
<!-- SPDX-License-Identifier: 0BSD -->

# Profiling and Benchmarking

pyAmpliCol has three intentionally separate performance tools:

- `pyamplicol profile` measures one generated artifact through the same
  optimized total path as `Runtime.evaluate()`;
- a copied [profiling campaign](profiling-campaigns.md) coordinates many model,
  process, color, and execution-mode cells and renders comparison PDFs;
- the source-checkout [FullColor FFT profiler](fullcolor-fft-profiling.md)
  schedules resumable direct/FFT, reference, AmpliCol, and MadGraph comparison
  cells under explicit per-child resource limits.

Use the direct profiler for a focused runtime question. Use a copied campaign
for a reproducible general matrix. Use the FullColor FFT driver for the
dedicated exact-colour scaling comparison.

## First profile

From the copied example workspace, generate the primary artifact and profile
one public process ordering:

```console
pyamplicol generate_pp_zjj_from_ufo_sm.toml

pyamplicol profile artifacts/pp_zjj \
  --process 'd d~ > g z g' \
  --momenta data/pp_zjj_momenta.json \
  --target-runtime 1.0 \
  --batch-size 128 \
  --color-flow 1 \
  --precision 16
```

The shipped shorthand card runs the same one-second workload:

```console
pyamplicol benchmark.toml
```

`benchmark` is a compatibility alias for `profile`; both direct commands
accept the same options. TOML retains `action = "benchmark"`—there is no
separate `action = "profile"` card value.

## What is timed

At precision 16, the headline wall timer starts inside Rusticol after Python
has converted the input to the native momentum buffer. It covers the ordinary
optimized core evaluation, including the selected engine's scheduling and
reduction. This is the runtime shared by Python, C11, C++17, Fortran 2008, and
Rust 2021 callers; it deliberately excludes Python/NumPy conversion overhead.

The profiler separately runs a paired native-attribution pass over the same
batch and repetition count. That pass explains where time was spent but never
replaces the ordinary headline wall sample.

The main rows mean:

| Metric | Interpretation |
| --- | --- |
| `wall time` | Repeated ordinary native runtime calls, normalized per point |
| `evaluator total` | Separately measured, minimally instrumented complete evaluator call |
| `Profile wall (paired profiled pass)` | Wall time of the attribution-enabled paired pass |
| `Native input pack` | Native-side input preparation after caller conversion |
| engine-specific runtime rows | Exclusive or explicitly labeled lane attribution |
| `Other Rusticol core` | Residual work closing the exclusive component sum against profile wall |
| `peak RAM` | Peak resident set size of the process over the profiled region (warm-ups, calibration, timed blocks); start, increase, scope and method in `BenchmarkResult.peak_memory` |

`peak RAM` reads the kernel's high-water mark on Linux (`VmHWM`), reset to the
current resident size at the start of the profiled region through
`/proc/self/clear_refs`, so it is the region's own peak. On macOS and the BSDs
(`getrusage` `ru_maxrss`), and where the reset is refused, only the process
lifetime's peak is known: it is the region's when the region raised it, else
the row shows the bound, `<= 2.21 GiB`. A loop artifact's profile shows `peak RAM` per backend as a column of
its runtime table and the reference precision's time as a multiplier,
`2.2 ms (dd x15)` (`--ground-truth`; see
[Profile](command-line-interface.md#profile)). `pyamplicol profile` (and its
alias `benchmark`) times on one core: the pools the command starts run one
thread each, and a loop artifact's runtime timing runs in its own process
with every pool at one thread, so every time per point it prints is what
one Monte Carlo worker pays (`--runtime-threads N` times a loop artifact's
calls with N threads instead).

For compiled Direct-Arena, the row otherwise represented by an orchestration
counter is labeled **Direct-Arena runtime envelope**. It includes arena setup,
generated kernel execution, reduction, normalization, and orchestration. It is
not a kernel-only time. The current uninstrumented Direct-Arena hot path cannot
derive a pure kernel duration from that bucket.

Rows whose measured mean is exactly zero are omitted from the human timing
breakdown, which keeps the table focused on work actually observed for the
selected engine.

OTF has one additional, separately reported preparation observation. Before
configured warmups, the profiler snapshots the compact native runtime census,
times exactly one requested-selector evaluation over the full benchmark batch,
and authenticates that the family is retained. It labels whether the starting
handle was cold or already retained. That observation is not a headline wall
sample and is ineligible for ratios or acceptance. It is also distinct from an
explicit public `warm_up(...)`, which always takes exactly one binary64 point,
never a profiling batch.

## Sampling and uncertainty

The profiler performs configured warmups, estimates one evaluation cost, and
calibrates:

- the number of independent timed blocks;
- repetitions within each block;
- the batch of phase-space points used by every call.

Fast evaluators receive more repetitions per block. Slow evaluators use fewer
blocks while never dropping below `--minimum-samples`. A suspiciously slow
first one-repetition calibration observation is confirmed once at the same
repetition count so a transient busy-host outlier does not force an unusable
sampling plan.

The human report includes:

- mean time per point;
- sample standard deviation;
- standard error of the mean;
- relative standard error (`standard error / mean`);
- sample and repetition counts;
- target and measured cumulative timing;
- process, mode, precision, batch, and selector workload.

The uncertainty describes repeatability of the measured blocks on that host;
it is not a physics uncertainty.

Interrupting with `Ctrl-C` stops after the current complete block and still
prints the usual tables from completed samples. The result is explicitly
marked partial.

## Selectors change the workload

Profile selectors are runtime choices. They do not require regenerating an
artifact that retained complete coverage:

```console
pyamplicol profile artifacts/qq_z6g_recurrence_jit_o2 \
  --process 'u u~ > Z g g g g g g' \
  --color-flow 2 \
  --target-runtime 5
```

or select one helicity:

```console
pyamplicol profile artifacts/qq_z6g_recurrence_jit_o2 \
  --helicity 'h:-1,+1,-1,+1,+1,-1,+1,-1,+1'
```

For LC, match the flow layout to the workload:

| Workload | Preferred generated layout |
| --- | --- |
| One selected flow, all helicities | Default `topology-replay` |
| All flows, one selected helicity | `all-flow-union` |

When both profiling selector axes are omitted, pyAmpliCol chooses a
deterministic hot workload for the stored layout: one computed flow for
`topology-replay`, or one computed nonzero helicity for `all-flow-union`.
Explicit subsets and selected-axis lists are preserved; a complete summed-axis
list is normalized to equivalent omission. Any valid explicit shape outside
the stored layout's optimized workload emits at most one warning per loaded
process, before timing begins. This is a performance warning, not a correctness
failure; both layouts preserve complete physical flow and helicity coverage.
Ordinary unqualified evaluation still returns the complete matrix element.

There is no `all` selector shorthand. A complete list on the layout's summed
axis is equivalent to omission and still permits hot-selector inference; a
complete list on its selected axis explicitly requests the broader all-entry
workload. Repeat `--color-flow` or `--helicity` for the complete stable-ID list
shown by `inspect`; in Python, pass `runtime.physics.color_ids` or
`runtime.physics.helicity_ids`. See
[Runtime and Selectors](runtime-and-selectors.md#omitted-selectors-and-requesting-every-entry)
for complete examples.

NLC/full artifacts have contracted color and reject flow selectors.

## Native timing attribution

When the selected f64 runtime exposes native profiling, the report can include:

- input packing and crossing;
- state preparation and clearing;
- source and momentum setup;
- model-parameter setup;
- stage or amplitude input/evaluator/output work;
- reduction, total materialization, and final output copies;
- selector planning, gather, and scatter;
- recurrence source, contribution, finalization, closure, and replay work;
- OTF query-family recurrence-schedule work, separately labelled from both the
  complete evaluator envelope and recurrence mode's static schedule;
- eager initialization, gather, kernel calls, scatter, finalization, closure,
  and copy-out;
- per-stage timing where applicable.

Some internal rows are **attribution**, not additional top-level time. For
example, a full-stage evaluator envelope may already own its leaf-input gather.
The report labels these paths so they are not added twice.

`Other Rusticol core` is the residual between the paired profile wall and the
exclusive component sum. A small nonzero value is ordinary unsplit bookkeeping;
it should not be interpreted as hidden Python overhead because the timer is
already inside Rusticol.

## One-loop artifacts: time per stage

`pyamplicol profile` of a one-loop (v2 virtual) artifact, and
`BenchmarkRunner.run` / `benchmark()` on one, measure the evaluation of one
batch (`--batch-size` points, at least `--minimum-samples` timed calls and
more until `--target-runtime` seconds, after `--warmup-runs`, finite part
only; the CLI on one core, the Python API on the loaded runtime's own
pools) and split its time per point into the
groups of the native executor's always-on stage reports of the same timed
calls (every native batch of a call counted: a per-point fallback, a rescue
level, one batch per scale):

| Group | Native stages |
| --- | --- |
| trees | the point's trees and counterterm kets (`trees`) |
| dressing | Born-interfered: `seeds`, `factors` and `dressing`; loop-induced: `dressing` |
| scatter | `scatter` |
| reduction | `reduction` (TIRust or NinjaRS, its masters included) |
| rest | every other stage and the call's untimed remainder |

No timer beyond the executor's own runs, so the split is the timed calls' (a
split read from a separate instrumented run is labelled as such); the groups
take their shares of the timed calls' total time and add up to the reported
(median call) time per point.

`pyamplicol profile` of a loop artifact profiles both reduction backends side
by side (TIRust and NinjaRS; `--loop-reduction` selects one; on an expensive
process the default one alone unless `--all-backends`) and measures the
runtime (`--runtime`, the default), the stability statistics (`--stability`)
or both: per backend the time per point and stage (a coloured bar per stage
group) with the ratio between the backends (the faster highlighted), and the
stable digits of binary64 (with the lane rescue unless `--no-lane-rescue`)
against a re-run in the reference precision (`--ground-truth`: double-double
by default, or arbitrary precision) over flat points at the percentiles 1 per mil,
1 %, 10 %, 50 % and 100 % (other precisions too with `--measured-precisions`,
each its own tables, e.g. `--measured-precisions double dd --ground-truth
arb:60`; a point a backend refuses in binary64 measured with its
best-effort value at its true digits; only a point with no binary64 value
ranked at 0 digits), with the accuracy of the default estimate against
that truth (one default rotation on NinjaRS's points; one default rotation and
the rescaled reduction-direction check on TIRust's points) (the measure
of MadLoop, arXiv:1103.0621 sect. 3.4, and arXiv:1405.0301). The definitions, flags and JSON are in the
[command-line guide](command-line-interface.md#profile). The runtime is one
fully optimistic pass per point (unchecked reduction, no checks, refused
lanes rescued; `--no-lane-rescue` times pure binary64); `--checked` times the
checked mode. What each part runs by default and how to switch it off:
[The stability machinery, end to end](python-api.md#the-stability-machinery-end-to-end). The loop
examples' profile cards (`examples/loop_*_profile.toml`) set no counts, so that the
default time budgets apply; `examples/python/loop_walkthrough.py` prints the
stage table for the checked default and the unchecked setting.

## Native work counters

The optional counter table makes a profile easier to interpret by reporting
work volume as well as duration. Depending on the engine it can include:

- input bytes and native container counts;
- state, source, momentum, and model-parameter components;
- stage/amplitude movement and backend calls;
- reduction and materialized output values;
- selector gather/scatter volume;
- observed reusable-scratch capacity changes;
- explicit native output allocations;
- recurrence call and row counts;
- Direct-Arena engine/call and boundary-byte counts.

Movement and materialization are normalized per profiled point. Backend-call
and allocation activity are normalized per runtime call.

For the fused compiled Arena path, boundary input/current-output/amplitude-
output bytes must be zero and Arena calls must cover evaluator backend calls.
An invalid counter relationship is rejected rather than printed as a valid
optimized profile.

## Progress and machine-readable output

On a terminal, `--progress auto` selects a colored live progress display with
elapsed time, uncertainty, repetitions, and batch size. A redirected or
non-interactive run uses rate-limited log messages instead.

Choose explicitly when scripting:

```console
pyamplicol profile artifacts/pp_zjj --progress log
pyamplicol profile artifacts/pp_zjj --progress off --json > profile.json
```

JSON mode reserves stdout for the machine-readable result; diagnostics stay on
stderr.

**References without accuracy evidence.** In a `--stability` run the
reference of a point (its re-run at the ground truth's precision) can itself
contain reduction lanes served without accuracy evidence (a lane that
vanishes within the resolution of its own terms, one outside NinjaRS's rescue
domain without refined kinematics). Such a reference is not certified, by its
estimate or by agreement: its per-sample record has `reference_certified`
`false` and `reference_uncertified` (the reasons, joined by "; "); the
point's `true_digits` are still measured against it and reported, flagged by
the same field in `per_point` (`reference_uncertified`); each backend's
stability row (per measured precision) counts them in
`uncertified_reference_points`. Points whose reference carries no such lane
are unchanged (the fields are additive: `reference_uncertified` null, the
count 0). The full list of per-sample fields is in the
[command-line reference](command-line-interface.md), `profile --stability`.

## Python API

The typed API accepts either a loaded runtime or an artifact path:

```python
import json
from pathlib import Path

from pyamplicol import BenchmarkConfig, BenchmarkRunner, Runtime

momenta = json.loads(Path("data/pp_zjj_momenta.json").read_text())
runtime = Runtime.load("artifacts/pp_zjj", process="d d~ > g z g")
runner = BenchmarkRunner(
    BenchmarkConfig(
        target_runtime=1.0,
        batch_size=128,
        precision=16,
        warmup_runs=2,
        minimum_samples=5,
        color_flow_ids=("1",),
    )
)
result = runner.run(runtime, points=momenta)

print(result.wall_time_per_point)
print(result.uncertainty.standard_error)
print(result.repetitions_per_sample)
```

`BenchmarkResult.timing_breakdown` exposes typed component timings, stage
timings, and counter summaries when the backend supplies them.

Python may profile a higher-precision evaluator when the artifact retains one,
but native component attribution is f64-only. A non-f64 run therefore reports
wall timing rather than the Rusticol f64 breakdown. OTF rejects non-f64
precision altogether. See [Python API](python-api.md) and
[Symbolica and Licensing](symbolica-and-licensing.md).

## Reproducible campaign reports

To create an independent campaign workspace from an installed wheel:

```console
pyamplicol profiling-campaign copy ./pyamplicol-profiling-campaign --force
cd pyamplicol-profiling-campaign
./steer_performance_campaign.py run \
  --workers 1 --table matrix --process-id 1 --multiplicity 1 \
  --color-approximation lc --generation-mode non-union-flow \
  --generation-engine recurrence --model built_in
./steer_performance_campaign.py refresh-pdf
```

That intentionally small smoke measures only the final-state-multiplicity-one
`d d~ > Z` recurrence cell. Broad campaign matrices belong on dedicated hosts.
See [Profiling Campaigns](profiling-campaigns.md) for continuation, selective
retry, artifact retention, optional original-AmpliCol comparison, and PDF
section controls.

Rendered reports are measurement-host results, not release-CI benchmarks,
and are not kept in the repository. Raw attempts and campaign workspaces
remain local.

## Comparing results responsibly

- Keep process, model, parameter card, momenta, color accuracy, flow layout,
  mode, backend, precision, selectors, and batch size fixed.
- Compare ordinary wall means with their standard errors; do not compare one
  engine's internal component against another engine's complete wall time.
- Treat very small relative standard errors on a busy host cautiously; repeat
  the full profile if system conditions materially changed.
- Use a fresh runtime after rebuilding an artifact.
- Record the exact artifact and package version, but do not infer physics
  independence from agreement among APIs that all call Rusticol.

## See also

- [Runtime and Selectors](runtime-and-selectors.md)
- [Generation Modes and Evaluators](generation-modes-and-evaluators.md)
- [LC workloads and execution modes](lc-workloads-and-execution-modes.md)
- [Profiling Campaigns](profiling-campaigns.md)
- [FullColor FFT Profiling](fullcolor-fft-profiling.md)
- [Examples Gallery](examples-gallery.md)
