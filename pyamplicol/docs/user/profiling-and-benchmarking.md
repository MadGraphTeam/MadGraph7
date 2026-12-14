---
title: Profiling
parent: Guides
nav_order: 9
description: "Time a generated artifact with pyamplicol profile or BenchmarkRunner, for tree-level and one-loop processes, and read the result."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Profiling

`pyamplicol profile` times one process of an artifact (the generated process
directory) on the same path as an ordinary evaluation, and prints the time
per phase-space point with its statistical uncertainty. From Python,
`BenchmarkRunner` does the same and returns the result as an object. This
page explains what is timed, for tree-level and one-loop processes, and how
to read the tables.

To compare many processes, color treatments and execution modes in one
reproducible report, use a [profiling campaign](profiling-campaigns.md).
Every option of `profile` is listed in
[Command-line options](../reference/command-line.md#profile), and every
`[benchmark]` field in [Run card](configuration.md#profiling-card).

## First profile

Generate a small tree-level process and time it for about one second:

```sh
pyamplicol generate "g g > g g g" artifacts/gg_ggg --model built-in-sm
pyamplicol profile artifacts/gg_ggg --target-runtime 1
```

The first table summarizes the measurement:

```text
| metric               | value                                                 |
| process              | g_g_to_g_g_g (g g > g g g)                            |
| execution mode       | recurrence                                            |
| color workload       | selected 1/24 physical LC flows: flow:1,2,3,4,5       |
| helicity workload    | all 32 generated helicity configurations; ...         |
| status               | complete                                              |
| outer wall           | ... us/point (standard error)                         |
| evaluator total      | ... us/point                                          |
| recurrence core      | ... us/point (standard error)                         |
| wall variability     | SD ... ns/point; relative standard error ...          |
| sampling             | ... blocks x ... repetitions x 128 points             |
| target / measured    | 1 s / ... s                                           |
| peak RAM             | ... MiB                                               |
...
```

A timing breakdown and a table of work counters follow
([Native timing attribution](#native-timing-attribution)). Without
`--momenta`, the timed points are flat phase-space points drawn as
`[evaluation.phase_space]` of the run card sets them (`--seed`, `--sqrt-s`).
`--momenta points.json` times your own points instead, and `--process`
selects one process of an artifact that holds several, by ID or expression in
any leg order; an alias or a group member has no validation point of its own
and needs `--momenta`.

`pyamplicol benchmark` is another name for `profile`, with the same options.
A run card for it has `action = "benchmark"`; the shipped example
`benchmark.toml` is one (`pyamplicol examples copy`).

## What is timed

`profile` times the optimized call that `Runtime.evaluate` makes, in
binary64, summed over helicities and color as the artifact stores it. The
timer starts inside the native runtime, after Python has converted the
momenta, so the time is the one that a C, C++, Fortran or Rust caller pays
as well. Python and NumPy conversion are not included.

Every time is that of one core: the thread pools that the command starts
run one thread each. It is the cost that one Monte Carlo worker pays per
point.

The main rows of the tree-level table:

| Row | Meaning |
|---|---|
| `outer wall` | the wall time of repeated ordinary calls, per point; the headline number |
| `evaluator total` | the complete evaluator call, measured separately with minimal instrumentation |
| `recurrence core` (or the row of another execution mode) | the part of the call that the execution mode itself attributes |
| `wall variability` | the sample standard deviation and the relative standard error of `outer wall` |
| `sampling` | timed blocks × repetitions per block × points per call |
| `peak RAM` | the peak resident memory of the process over the profiled part (warm-ups, calibration, timed blocks) |

On Linux, `peak RAM` is the kernel's high-water mark, reset when the
profiled part starts, so it is that part's own peak. On macOS and the BSDs
only the peak over the life of the process is known; when the profiled part
did not raise it, the row shows a bound such as `<= 2.21 GiB`.

## Sampling and uncertainty

The profiler first runs `--warmup-runs` untimed calls (default 2). It then
estimates the cost of one call and chooses three numbers: the number of
independent timed blocks (at least `--minimum-samples`, default 5), the
repetitions within a block, and the points per call (`--batch-size`,
default 128). Fast evaluators get more repetitions per block; slow ones get
fewer blocks, never fewer than the minimum. The blocks add up to about
`--target-runtime` seconds.

The report gives the mean time per point, its standard deviation, the
standard error of the mean and the relative standard error. They describe
how well the measurement repeats on that machine; they are not a physics
uncertainty.

`Ctrl-C` stops after the current block and prints the tables of the blocks
completed so far, marked partial.

## Selectors change the workload

At leading color you can time one color flow (`--color-flow`) or one
helicity (`--helicity`) instead of the full sum, with the stable identifiers
that `pyamplicol inspect` lists. Selectors are a run-time choice: an artifact
that keeps complete coverage does not need to be generated again.

```sh
pyamplicol profile artifacts/gg_ggg --color-flow 1 --target-runtime 1
```

Without either selector, `profile` times the workload that the artifact's
flow layout is built for: one color flow summed over helicities for the
default layout `topology-replay`, one helicity summed over flows for
`all-flow-union` ([Color](color.md) explains the two layouts). Any other valid
selection is timed as asked, with at most one warning before the timing that
the layout is not optimized for it. A complete list of identifiers on the
summed axis is the same as no selector. Artifacts at NLC or full color
contract color and refuse flow selectors.

The selectors time a part of the matrix element; an ordinary evaluation
without selectors always returns the complete one.

## Native timing attribution

After the headline measurement the profiler runs a second, instrumented pass
with the same batch and repetitions, and splits its time into components:
input packing, momentum and parameter setup, the schedule or stages of the
execution mode, reduction, materialization of the total, selector gather and
scatter. The attribution never replaces the headline `outer wall`.

- Rows marked "(inclusive)" contain other rows; rows marked "do not add" are
  a further split of an inclusive row. The exclusive rows add up to
  `Profile wall (paired profiled pass)`.
- `Other Rusticol core` is the rest of that wall time inside the native
  runtime (Rusticol): bookkeeping, not hidden Python overhead.
- Rows whose measured mean is exactly zero are left out.
- In compiled mode, the row `Direct-Arena runtime envelope` covers setup, kernels, reduction and
  orchestration together; it is not a kernel-only time.

The work counters below it report volume rather than time: input bytes,
values moved, kernel calls and rows, allocations. Movement and
materialization are per point; calls and allocations are per runtime call.

An on-the-fly artifact also reports one observation of its preparation: the
first evaluation of the selected workload over a full batch, before the
warm-ups, labeled as starting from a cold or an already prepared handle. It
is not part of the headline time
([Execution modes and backends](generation-modes-and-evaluators.md)).

## One-loop artifacts

The profile of a one-loop artifact (a virtual correction or a loop-induced
process) answers a different question: how long one point costs on each
reduction backend, and where that time goes. The command takes longer than
`--target-runtime`, because each backend is timed in a process of its own,
with its own start-up and reference pass:

```sh
pyamplicol generate "g g > t t~ [QCD]" artifacts/gg_ttx_loop --model loop_sm \
  --restriction no_widths
pyamplicol profile artifacts/gg_ttx_loop --target-runtime 1
```

```text
| runtime setup | binary64, finite part, optimistic: unchecked reduction, no  |
|               | checks, refused lanes rescued, on one core; distinct flat   |
|               | points (seed 1), a new batch every call; ...                |
| ground truth  | double-double (dd)                                          |
| backends      | NinjaRS *, TIRust                                           |

| backend   | time / point     | min - max call  | vs fastest | peak RAM |
| NinjaRS * | ... (dd x...)    | ...             | fastest    | ...      |
| TIRust    | ... (dd x...)    | ...             | x...       | ...      |

| stage     | NinjaRS | NinjaRS share | TIRust | TIRust share | TIRust / NinjaRS |
| trees     | ...     |               |        |              |                  |
| dressing  | ...     |               |        |              |                  |
| scatter   | ...     |               |        |              |                  |
| reduction | ...     |               |        |              |                  |
| rest      | ...     |               |        |              |                  |
| total     | ...     | 100.0 %       | ...    | 100.0 %      |                  |
```

### Both reduction backends side by side

Both backends, TIRust and NinjaRS, are timed by default; `*` marks the
default backend of the process type (NinjaRS for a virtual correction,
TIRust for a loop-induced process). `--loop-reduction tirust` or
`ninjars` times one backend only. A backend that refuses the process is
shown as refused, with its reason, and the command still succeeds. How the
two backends differ is explained on [Numerical stability](one-loop-stability.md).

### The optimistic pass

By default each point is evaluated once, in binary64, for the finite part
only: the backend's unchecked reduction
([unchecked timing mode](one-loop-stability.md#unchecked-timing-mode)), no stability checks, no rescue
policy and no best-effort re-evaluation. A reduction lane that the backend
still refuses is reduced again in a higher precision inside the timed call
(the header says "refused lanes rescued"; see
[Lane rescue](one-loop-stability.md#lane-rescue)). This is the most
optimistic baseline: the fastest a point can be served.

| Option | Effect |
|---|---|
| `--checked` | times the checked mode: the backends' own acceptance checks, a refused point served best-effort, the default backend as `auto` with its per-point fallback |
| `--no-lane-rescue` | times pure binary64 calls; a point with a refused lane gets no value and is counted as failed |
| `--reduction-unchecked` | makes the binary64 calls of the `--stability` run unchecked too (the timing pass already is); not with `--checked` |
| `--mu-r2 VALUE` | sets the scale; by default each point's $$\mu_R^2$$ is the squared invariant mass of its initial state |

With `--checked`, columns `best-effort` and `lanes` appear when some points
were served best-effort or by the other backend; a `failed` column appears
whenever points got no value. Under the table, after a `---` line, the
points that failed or were rescued are counted per backend and cause.

Each call takes a new batch of distinct points: the flat points from
`--seed` on (point $$i$$ drawn from the seed plus $$i$$, at `--sqrt-s`), the same
points on every backend; with `--momenta`, your points in order, repeated
when there are fewer.

### The reference multiplier

Next to each time, `(dd xN)` means that the same optimistic pass in
double-double takes $$N$$ times as long per point on that backend and core. It
tells you what evaluating a point in higher precision would cost. The
reference precision is `--ground-truth`: `double-double` (`dd`, the
default), `arbitrary` (`arb`, 500 digits) or `arbitrary:DIGITS`, which shows
as `(arb(60) xN)`. `--ground-truth none` times no reference.

The reference pass runs after the binary64 calls, on one SIMD chunk of 16
points per call or fewer when it is expensive, within a quarter of the
backend's time budget; the header says how many reference points the
multiplier comes from. The multiplier has one decimal below 10 and none
from 10 on.

### Time per point and stage

The second table splits each backend's time per point into five groups,
read from the native executor's own stage reports of the same timed calls,
so no extra timer runs:

| Group | What it covers |
|---|---|
| `trees` | the tree-level currents that feed the loops, and the counterterm amplitudes |
| `dressing` | attaching loop propagators and vertices (seeds, factors and dressing of a virtual correction; the dressing of a loop-induced process) |
| `scatter` | collecting the loop numerators |
| `reduction` | the loop reduction of the backend (integrand reduction on NinjaRS, tensor integrals on TIRust), master integrals included |
| `rest` | everything else in the call, its Python part included |

The groups add up to the time per point, and the last column gives the
ratio between the two backends per group.

### One helicity configuration

By default a one-loop profile times and measures the sum over helicities.
`--helicity` selects configurations instead, by identifier (`h3`), by
zero-based position (`3`) or by values (`-1,1,-1,1`), and the runtime
timing and the stability run both evaluate that selection.
`--single-helicity` profiles one configuration that the command picks
itself: it evaluates two flat points of the run's seed per helicity, finite
part only, and takes the configuration with the largest mean share
$$|B_h|/\sum_{h'} |B_{h'}|$$ of the Born ($$|V_h|/\sum_{h'} |V_{h'}|$$ of the
virtual for a loop-induced process). Configurations whose Born vanishes
structurally are skipped, and ties go to the lowest index. A process where
no configuration reaches a share of $$10^{-6}$$ is refused.
`--single-helicity` cannot be combined with `--helicity`. The selection is
named in the header (`helicity`), in the runtime setup line and in the
stability table titles, and `--json` records it as `helicity_selection`
(`mode`, `ids`, `values`, `share`, `criterion`, `probe`, `vanishing_rows`).
The stage split covers the selected calls as well.

### More threads per call

`--runtime-threads N` times each call with $$N$$ native threads working
inside it. The time per point is then that of a call on $$N$$ threads, not
the cost of one core; a muted `(xS vs 1 thread)` next to it gives the speedup
$$S$$ against a short one-thread timing of the same calls. A Monte Carlo run that
gives each worker one core should keep the default, 1.

### Peak memory

`peak RAM` is the memory to expect for each Monte Carlo worker that
evaluates the process on that backend: each backend is timed in its own
process, which loads the artifact and runs only that backend's warm-up and
timed calls, on one core. On Linux it is the peak over those calls; on macOS
and the BSDs a bound as for trees. A tree-level profile shows `peak RAM` as a
row of its summary table.

## Time budgets

A one-loop profile chooses its counts from a time budget, by the first of
these rules that applies; the header's `counts` row says which one did.

1. `--completion-time DURATION` (seconds, or a text such as `90s`, `10m`,
   `1h30m`) aims the whole command, loading and every table included, at
   that wall time, within about a factor 1.5. It overrules every count given
   on the command line or in a run card, after a short measurement of what a
   point costs.
2. Counts you give (`--batch-size`, `--minimum-samples`, `--warmup-runs`,
   `--stability-points`) are used as given. `--target-runtime` alone is
   each backend's timed binary64 budget, and the counts are chosen to fill
   it. A value written in a run card counts as given even when it equals the
   default: leave a field out to keep the default behavior.
3. Otherwise the defaults apply: 10 s for the runtime timing of all
   backends, and one minute of work per worker for the stability run.

The minimums are never undercut: one timed call per backend, five stability
points. When they alone exceed the budget, a warning says so as soon as the
cost is known, with the time the command will take. On such an expensive
process, by more than a factor 1.5, the profile also runs less:

- the reference pass of the runtime table is skipped when it does not fit
  (no `(dd x...)`); give `--ground-truth` yourself, with any value, to keep
  it;
- only the default backend is profiled when it alone exhausts the budget;
  `--all-backends` profiles every backend whatever the budget,
  `--no-all-backends` only the default one.

A notice and the `counts` row say what was left out, for example
"TIRust not profiled (--all-backends)".

## The stability run

`pyamplicol profile --stability` measures accuracy instead of time: the
stable digits of binary64 values against a re-run in the reference precision
over many flat points, and how well the default stability checks flag the
inaccurate ones. `--runtime --stability` gives both. How to run it and read
its tables is on [Numerical stability](one-loop-stability.md).

## Progress and machine-readable output

On a terminal, `--progress auto` (the default) shows a live display: for a
one-loop profile the whole command with its estimated time to completion,
the current phase, and the call that is running with the best estimates so
far. A profile remembers the costs it measured for an artifact, so the next
one starts with an estimate. Redirected output, or `--progress log`, prints
one line per event; `--progress off` prints nothing.

```sh
pyamplicol profile artifacts/gg_ggg --target-runtime 1 --progress off \
  --json > profile.json
```

With `--json`, standard output holds only the JSON result; diagnostics go to
standard error. `--fields-description-help` adds, after the tables, a plain
description of every table and column. `--color never` prints the same
tables without color.

## Python API

`BenchmarkRunner` takes the settings of the `[benchmark]` table as a
`BenchmarkConfig` and times a loaded runtime or an artifact path:

```python
from pyamplicol import BenchmarkConfig, BenchmarkRunner, Runtime

tree = Runtime.load("artifacts/gg_ggg")
config = BenchmarkConfig(target_runtime=1.0, batch_size=128)
result = BenchmarkRunner(config).run(tree)
print(result.wall_time_per_point)  # seconds per point
print(result.uncertainty.relative_standard_error)  # of the mean
print(result.process_expression)
# g g > g g g
```

Without `points=`, a tree-level runtime is timed on its artifact's
validation point, repeated to fill the batch. The `BenchmarkResult` also
holds `evaluator_time_per_point`, `repetitions_per_sample`, `sample_count`,
`peak_memory`, and in `timing_breakdown` the native attribution and counters
when the runtime provides them. `BenchmarkConfig(precision=32)` times an
arbitrary-precision evaluation where the artifact keeps its exact
evaluators; the native breakdown exists only for binary64, and on-the-fly
artifacts accept only `precision=16`.

A one-loop runtime returns a `VirtualProfileResult` instead: the median
call's time per point (`seconds_per_point`, with `low` and `high`) and its
split into the five stage groups (`stages`). Two things differ from the
command line. It times the runtime as you loaded it, so pass
`reduction_unchecked=True` for the optimistic pass; and it runs on the
runtime's own thread pools, so load it with `threads=1` for the time of one
core. Given an artifact path and a `RunConfig` instead,
`BenchmarkRunner(config).run(path)` loads the runtime with the configuration's
`[evaluation]` settings, `threads` and the reduction options included. A
loaded one-loop runtime needs its points:

```python
from math import sqrt

def point(m, energy=500.0):
    """A 2 -> 2 point at 1 TeV; m is the mass of both final-state particles."""
    p = sqrt(energy**2 - m**2)
    return [[energy, 0, 0, energy], [energy, 0, 0, -energy],
            [energy, 0.6 * p, 0, 0.8 * p], [energy, -0.6 * p, 0, -0.8 * p]]

loop = Runtime.load("artifacts/gg_ttx_loop", threads=1, reduction_unchecked=True)
profile = BenchmarkRunner(BenchmarkConfig(target_runtime=1.0, batch_size=16)).run(
    loop, points=[point(173.0)])
print(profile.threads, profile.unchecked, profile.reduction["effective"])
# 1 True ninjars
print(list(profile.stages))
# ['trees', 'dressing', 'scatter', 'reduction', 'rest']
print(profile.seconds_per_point)  # seconds per point, median call
```

The Python call times one backend and runs no reference pass; the side by
side comparison, the multiplier and the stability run are those of
`pyamplicol profile`. The runnable script
[`examples/python/benchmark.py`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/python/benchmark.py)
times a tree-level artifact.

## Comparing results responsibly

- Keep fixed everything that changes the work: process, model and parameters,
  momenta, color accuracy, flow layout, execution mode, evaluator backend,
  precision, selectors, batch size, and for one loop the reduction backend
  and the optimistic or checked pass.
- Compare headline wall times with their standard errors. Do not compare one
  engine's internal component with another engine's complete wall time.
- Treat a very small relative standard error on a busy machine with care,
  and repeat the profile when the load of the machine has changed.
- Load the runtime again after generating the artifact again.
- Never time with stability checks or a rescue policy unless that is what
  you want to measure: they cost one or more extra evaluations per point.
- Timings belong to the machine that took them; an artifact moves between
  machines, its timings do not.

## See also

- [Profiling campaigns](profiling-campaigns.md): a reproducible matrix of
  measurements and its PDF report.
- [Numerical stability](one-loop-stability.md): the stability run and the
  accuracy controls of one-loop values.
- [Execution modes and backends](generation-modes-and-evaluators.md): what
  makes a process faster to evaluate.
- [Command-line options](../reference/command-line.md#profile): every option of
  `profile`.
- [Benchmark reports](../performance_reports/README.md): which benchmark
  results exist, and how old they are.
