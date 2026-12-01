---
title: Profiling campaigns
parent: Guides
nav_order: 10
description: "Run a reproducible matrix of generation and runtime measurements on your machine and render its PDF report."
redirect_from:
  - /user/profiling-campaign-walkthrough/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Profiling campaigns

A profiling campaign answers, for your machine: for each process,
multiplicity, color treatment and workload, which execution mode of
pyAmpliCol is numerically validated and fastest, and how it compares with the
original AmpliCol and, where it applies, with MadGraph. It generates many
artifacts, checks them against independent references, times the accepted
ones with matched workloads, and fills the tables of a PDF report. To time
one artifact you already have, use `pyamplicol profile`
([Profiling](profiling-and-benchmarking.md)).

A campaign is a directory copied from the installed package: the catalog of
measurements, the report sources and a `campaign_artifacts/` folder in which
every attempt and result is recorded. It stops and resumes without losing
completed work, and it moves as one directory.

A campaign can create very large artifacts and long-running workers. Start
with the single-cell run below; broad selections belong on a dedicated
measurement machine.
{: .warning }

The campaign uses a few words in a precise sense:

| Word | Meaning |
|---|---|
| cell | one measurement: one process, multiplicity, model, color treatment, workload and execution mode |
| controller | the script `steer_performance_campaign.py`, which selects cells, starts workers and records outcomes |
| worker | one supervised operating-system process that measures one cell |
| dependency | another cell whose result is needed to validate a cell, such as the recurrence result or MadGraph |
| current result | the latest complete record of a cell, the one the next report uses |
| provenance | where a number comes from: source revision, settings, machine, phase-space point and validation link |

## Create a fresh campaign

```sh
pyamplicol profiling-campaign copy ./pyamplicol-profiling-campaign
cd ./pyamplicol-profiling-campaign
./steer_performance_campaign.py --help
```

The copy needs nothing but the installed pyAmpliCol. It holds the controller,
the report sources and table templates, and one state folder:

```text
pyamplicol-profiling-campaign/
  steer_performance_campaign.py
  README.md
  TABLE_FILLING.md
  campaign_artifacts/
  results/
  result_*.tex
  pyAmpliCol.tex
```

Every attempt, generated artifact, result pointer, log and lock lives below
`campaign_artifacts/`. The tables of a fresh copy are templates: they start
empty or `N/A` and are filled from measurements on your machine.

Two optional external programs extend the comparisons. Record their paths
when you copy, or give them for one run with `run --original-amplicol PATH`
and `run --madgraph PATH`:

```sh
pyamplicol profiling-campaign copy ./my-full-campaign \
  --local-amplicol /path/to/clean/AmpliCol-checkout \
  --local-madgraph /path/to/MG5_aMC
```

- The original [AmpliCol](https://github.com/rikkert-frederix/AmpliCol)
  gives the performance denominator of the "versus AmpliCol" tables and a
  diagnostic value. It is not a correctness reference for pyAmpliCol. The
  path must be a clean, complete checkout with the profiling interface that
  `run --help` names; a single Fortran file is not enough, and AmpliCol is not
  bundled with pyAmpliCol.
- MadGraph standalone gives the independent full-color reference of the
  UFO Standard Model tables. The path must contain an executable
  `bin/mg5_aMC` and the standard `models/sm` model.

Without these paths, every selection that does not name the engine
`amplicol` or a MadGraph reference runs as usual.

## A deliberately small real run

Preview first, then measure one cell: the recurrence mode for `d d~ > Z`,
final-state multiplicity one, at leading color with one selected flow.

```sh
./steer_performance_campaign.py run --dry-run \
  --table matrix --process-id 1 --multiplicity 1 \
  --color-approximation lc --generation-mode non-union-flow \
  --generation-engine recurrence --model built_in
./steer_performance_campaign.py run --workers 1 \
  --table matrix --process-id 1 --multiplicity 1 \
  --color-approximation lc --generation-mode non-union-flow \
  --generation-engine recurrence --model built_in
```

The dry run separates the cells you selected from the dependencies the
controller adds, and prints for each runnable cell the `pyamplicol` commands
that reproduce it. The real run is an installation check, not an estimate of
how long a broad campaign takes.

Release wheels do not include the optional terminal dashboard, so the
controller runs without it, as with `--no-dashboard`. A contributor
installation with the dashboard component shows a live colored view.

## Select the physics question

The catalog is a matrix; each selector chooses values along one of its axes:

| Selector | Chooses | Values |
|---|---|---|
| `--table` | a report table | `matrix`, `matrix_best`, `z_table`, `reference`, `scalar`, or an exact dataset ID |
| `--process-id` | a process family | `1` to `15`, a process key, or a quoted process |
| `--multiplicity` | the final-state multiplicity $$n$$ | `3 4` |
| `--color-approximation` | the color treatment | `lc`, `nlc`, `full` |
| `--generation-mode` | the workload | `non-union-flow`, `union-flow`, `contracted` |
| `--generation-engine` | the program or execution mode | `amplicol`, `recurrence`, `compiled`, `eager`, `on-the-fly` |
| `--model` | the model | `built_in`, `sm_ufo`, `scalar_contact`, `scalar_gravity` |
| `--cell-id`, `--cell-id-file` | exact cells | IDs printed by `inspect` and in the summary files |

Values of one selector are alternatives; different selectors combine. An
omitted selector means all its values. This preview selects multiplicity 3
or 4, recurrence or compiled, built-in or UFO Standard Model:

```sh
./steer_performance_campaign.py run --dry-run --table matrix \
  --multiplicity 3 4 --generation-engine recurrence compiled \
  --model built_in sm_ufo
```

The workloads are those of leading color:

| Campaign name | What is timed | Flow layout of the artifact |
|---|---|---|
| `non-union-flow` | one selected color flow, summed over helicities | `topology-replay` |
| `union-flow` | all color flows at one selected helicity | `all-flow-union` |
| `contracted` | the full sum, for NLC and full color | – |

The on-the-fly mode serves both leading-color workloads without writing a
layout; its first request builds what it needs. That is why the engine
(when and how currents are prepared) and the workload (what is timed) are
separate selectors ([Execution modes and backends](generation-modes-and-evaluators.md)).

## Selection and numerical-authority closure

A timing is published only for a validated result. By default the
controller adds to each selected cell the cells that validate it:

```text
original AmpliCol (diagnostic)  ->  recurrence (authority)  ->  compiled, eager
```

MadGraph is the independent full-color reference of the UFO Standard Model
cells. For leading-color on-the-fly cells up to $$n = 4$$, the matching
recurrence cell checks every resolved helicity and flow component, not only
their sum. Original AmpliCol is a diagnostic and the performance
denominator, never the authority on correctness.

`--no-dependencies-added` leaves out the optional references, for a narrow
test. It never removes a dependency without which a cell cannot be built. A
compiled or eager result timed without its authority is kept as
`unverified`: it is not a successful current result, it is left out of the
"best" selection and the summaries, and it is measured again once its
authority is available. To get it validated, run without
`--no-dependencies-added`, or select the authority and the cell together.

## Resource controls

The defaults are safe for one machine: one worker with one core, one hour of
generation and one hour in total per worker, 30 GB (decimal) of RAM per
worker, 64 MiB per watched log or output file, and 5 GiB of free disk kept
on the campaign's volume.

| Option | Limit |
|---|---|
| `--workers N`, `--cores-per-worker N` | concurrent workers, and cores of each for pyAmpliCol generation |
| `--amplicol-build-jobs N` | build jobs of original AmpliCol; keep 1, its build is not safe in parallel |
| `--generation-time-limit SECONDS`, `--worker-wall-limit SECONDS` | generation time, and total wall time, per worker |
| `--ram-limit BYTES` | RAM of each worker with every program it starts |
| `--campaign-ram-limit BYTES` | RAM of all workers together |
| `--attempt-output-limit BYTES`, `--minimum-free-disk BYTES` | size of each log or output file, and free disk to keep |
| `--target-measurement-duration`, `--minimum-samples`, `--warmups`, `--batch-size` | the timing of each runtime, as in `pyamplicol profile` |

The aggregate limit is shared out: each worker gets the smaller of
`--ram-limit` and `--campaign-ram-limit` divided by the number of workers.
Ten workers with both limits at 30 GB get at most 3 GB each:

```sh
./steer_performance_campaign.py run --workers 10 --ram-limit 30000000000 \
  --campaign-ram-limit 30000000000 --table matrix --multiplicity 1 2 3
```

The RAM guard measures a worker and all its descendants together (on macOS
also the physical footprint, whichever is larger). It does not limit disk
use, which the output and free-disk limits guard. Reaching any limit is
recorded as a capped or failed outcome, never as a result. `--fail-fast`
runs multiplicity by multiplicity and stops after the first cell that does
not succeed; a disagreement with original AmpliCol does not stop it.

For an ordinary cell the controller prepares the model when needed,
generates the artifact and records the generation time, evaluates a shared
phase-space point, checks the resolved sum and the agreement with the
authority, times the accepted workload, and then seals the attempt and makes
it the cell's current result in one step. A timing ratio is published only
between results on the same point whose validation passed.

## Dashboard and progress

`Ctrl-C` stops a campaign in order: it stops dispatching, ends each worker
and its child programs, keeps the completed results, writes the summary
files and exits with status 130. In the dashboard, `Esc` does the same once
no drawer is open. There is no pause command: stop, and run the same
command again later.

With the dashboard component installed, another terminal can take a
read-only snapshot of the running campaign (`--instance ID_OR_PREFIX` when
several are active):

```sh
./steer_performance_campaign.py dashboard-snapshot --live --width 160 --height 48
```

## Reuse and source revisions

Running a command again reuses every compatible successful result of the
same pyAmpliCol source revision and attempts the rest. `--force-refresh`
measures the selected cells again even when a current result exists.

Results of another source revision are kept, but they take part only with
`--continue-across-revisions`. Use it when the changes since then cannot
alter the generated physics, the validation or the timed path, for example a
change of the report layout alone. Each reused result keeps its own revision,
so the provenance of the PDF stays exact. An authority that a new cell needs
is measured again at the current revision.

```sh
./steer_performance_campaign.py run --continue-across-revisions --workers 4 \
  --table matrix --multiplicity 4 5 \
  --generation-engine recurrence compiled eager --model built_in
```

A campaign that seems to have lost earlier results usually ran without this
option: the results are still there. The only operations that remove state
are `profiling-campaign copy DEST --force` and deleting files by hand.

## Retry exactly what needs attention

Every completed or interrupted run replaces `campaign_summary_ids/` with one
sorted file of cell IDs per outcome that is not a success, for example
`error.txt`, `blocked_dependency.txt`, `validation_failed.txt`,
`worker_timeout.txt`, `interrupted.txt` and `unverified.txt`. Replay exact
cells:

```sh
./steer_performance_campaign.py run \
  --cell-id-file campaign_summary_ids/error.txt --force-refresh
```

Or filter an ordinary selection by the latest outcome:

```sh
./steer_performance_campaign.py run --table z_table \
  --generation-engine recurrence compiled \
  --rerun-failed --rerun-capped --continue-across-revisions
```

- `--rerun-failed` selects cells whose latest outcome failed, `unverified`
  included, but not those stopped by a resource limit;
  `--rerun-capped` selects those stopped by a limit; together they select
  both.
- Successful cells, cells known to be not applicable, and cells never
  attempted are not retried this way.
- Neither combines with `--force-refresh`. A selection with no match does
  nothing, successfully, and leaves the summary files as they were.
- Replaying `blocked_dependency.txt` plans its prerequisites;
  `unverified.txt` needs no `--force-refresh`.

## Attempt retention and cleanup

By default a cell keeps a compact record: its result, provenance, commands,
progress and phase records, resource measurements, the end of its logs, and
the generated artifact while a current result needs it. Copied AmpliCol and
MadGraph workspaces, build directories, and the heavy payloads of obsolete
or failed attempts are removed once their measurements are sealed;
`--cleanup-artifacts` names this same default.

To debug an external program, keep the full workspaces for one bounded run:

```sh
./steer_performance_campaign.py run --retain-workspaces \
  --table matrix --process-id 1 --multiplicity 1 \
  --generation-engine recurrence --model built_in
```

It can fill a disk quickly; the output and free-disk limits stay in force.
Do not prune a campaign with broad shell commands: use `inspect`, the summary
files and `profiling-campaign copy --force`.

## Move or rename a campaign

Move the whole directory, never single result files or pointers. Result
locations are stored relative to `campaign_artifacts/`, so a moved campaign
works at once:

```sh
mv ./pyamplicol-profiling-campaign ./archive/campaign-host-a
cd ./archive/campaign-host-a
./steer_performance_campaign.py inspect
```

Two campaign directories with the same name in different places do not share
state. If you renamed a directory while a shell was inside it, start a new
shell or `cd` through the new path first: the controller compares the
logical and the physical working directory (`pwd`, `pwd -P`) and refuses to
start when they disagree.

## What `--force` resets

```sh
pyamplicol profiling-campaign copy ./pyamplicol-profiling-campaign --force
```

replaces the template files and resets `campaign_artifacts/`, the
`pyAmpliCol.pdf` it manages, `campaign_summary_ids/`, the measurement lineage
and the known LaTeX by-products. Other files in the directory, and the
recorded AmpliCol and MadGraph paths unless you give new ones, are kept. Stop
the campaign's controller first: a reset of an active campaign fails without
removing anything. Use another `profiling-campaign copy` for another
machine, compiler or experiment.

## Inspect and render

`inspect` shows coverage, statuses and the comparisons with AmpliCol;
`--format json` gives the same without color, for scripts:

```sh
./steer_performance_campaign.py inspect \
  --color-approximation lc --generation-engine recurrence compiled
```

When the cells you want are measured, render the report:

```sh
./steer_performance_campaign.py refresh-pdf
```

It takes a snapshot of the current results, checks their provenance and
validation links, renders the tables and runs LaTeX in a fresh directory,
and only then replaces the published files and `pyAmpliCol.pdf` together. A
failed render leaves the previous PDF in place. Rendering reads the compact
current records only, so it does not slow down as attempts accumulate.

```sh
./steer_performance_campaign.py refresh-pdf --list-sections
./steer_performance_campaign.py refresh-pdf \
  --remove-sections worked-zgg shared-current-dag
```

Removing sections changes only that PDF; the next plain `refresh-pdf`
restores the complete report. `--quiet` hides the progress and the LaTeX
output. Reports and raw results stay on your machine; they are not kept in
the repository.

## Read the report

In `pyAmpliCol.pdf`, the section "Standard-Model Process Matrices" holds the
"best measured mode versus AmpliCol" tables. For each process, multiplicity
and workload, the best cell is the validated pyAmpliCol mode with the
smallest wall time; no mode is declared best in general. The table sources
are the `result_*.tex` files beside the PDF, rendered from the JSON files in
`results/`.

**Clocks.** Wall time, the elapsed time of the complete timed call, is the
number that decides. The evaluator total, a clock inside the warmed
evaluator, and the recurrence core, the time spent replaying recurrence
schedules, help to see where time goes; neither replaces wall time.

**Cells of the "best versus AmpliCol" tables.** Each row holds the two
leading-color workloads in a fixed order, selected flow with helicity sum,
then all flows at one helicity:

- a mode code names the winner: `(r)` recurrence JIT O2, `(c)` compiled JIT
  O3, `(e)` eager JIT O2, `(o)` on-the-fly JIT O2;
- `xW`, colored, is the ratio of wall times, pyAmpliCol over AmpliCol: the
  performance result; a muted `[xS]` before it compares internal clocks and
  is a diagnostic only;
- an on-the-fly generation entry reads `[G] G+W` in seconds: $$G$$ is the
  generation of the compact process, $$G + W$$ adds the first evaluation of
  the complete campaign batch. The generation ratios divide by AmpliCol's
  library generation time; the all-flow generation is shown in seconds only,
  because AmpliCol's direct setup is a different operation.

**Colors and tokens.** For a ratio $$x$$ of candidate over baseline: green
for $$x < 1$$ (the candidate is faster), orange for $$1 \le x < 2$$, red
for $$x \ge 2$$. Colors describe time, not accuracy. An orange token such as
`>5h` or `>40GB` is a resource limit; a red token is a failure or a failed
validation. `N/A` is an unavailable entry, `not applicable` a process family
undefined at that multiplicity, `not run` a cell outside the measured
selection, `static N/A` a known limitation of the catalog. `not exposed`
means that the mode does not record that internal clock; its wall time
exists. A token such as `N out.[5d35ae]` is a shortened status: `inspect` or
`campaign_summary_ids/` give the exact cell and outcome.

**Summary rows.** Below each multiplicity block, the mode mix
`r:… | c:… | e:… | o:…` counts the winners per mode, a zero included. Each
five-number summary is ordered minimum, maximum, median, arithmetic mean,
weighted mean. The weighted mean, framed, is the ratio of summed times, not
the mean of the ratios:

$$
\bar{x}_{w} = \frac{\sum_i t_i^{\mathrm{cand}}}{\sum_i t_i^{\mathrm{base}}} ,
$$

so processes with larger baseline times weigh more. Summaries use the
primary wall ratios only, keep the two workloads apart, and leave out cells
that are not applicable, capped, unsupported, unverified, unlinked or failed
validation.

## Recommended operating habits

1. Use one copied directory per machine and measurement policy.
2. Record AmpliCol or MadGraph paths only when you need those comparisons.
3. Run `run --dry-run` before a broad selection.
4. Set workers, cores, time and RAM limits for the actual machine before
   widening the scan.
5. Stop with `Ctrl-C` (or `Esc` in the dashboard); resume by repeating the
   command.
6. Read `inspect` and `campaign_summary_ids/` before forcing a refresh, and
   prefer the selective retry options.
7. Keep compact retention; use `--retain-workspaces` only for a bounded
   debugging run.
8. Use `--continue-across-revisions` only when you extend a campaign across
   source changes on purpose.
9. Never commit `campaign_artifacts/`, raw results, logs, locks or LaTeX
   by-products.
10. Read a ratio with its workload, mode code, validation status and machine;
    no timing is universal.

## See also

- [Profiling](profiling-and-benchmarking.md): time one artifact.
- [Execution modes and backends](generation-modes-and-evaluators.md): the
  modes a campaign compares.
- [Benchmark reports](../performance_reports/README.md): published reports.
- The campaign's own
  [README](https://github.com/MadGraphTeam/pyamplicol/blob/main/src/pyamplicol/_profiling_campaign/README.md)
  and
  [table-filling reference](https://github.com/MadGraphTeam/pyamplicol/blob/main/src/pyamplicol/_profiling_campaign/TABLE_FILLING.md),
  also in every copy.
