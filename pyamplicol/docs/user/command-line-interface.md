---
title: Command line
parent: Interfaces
nav_order: 1
description: "Run pyAmpliCol from the shell: run cards and overrides, the map of commands, and one worked example for each command."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Command line

The `pyamplicol` command runs the whole workflow from the shell. It generates
an artifact (the generated process directory) from a process request,
inspects it, evaluates it on phase-space points, checks it and times it. The
settings come from a run card, from options, or from both; the result is a
table on the terminal or JSON for a script.

This page shows the workflow and one example per command. Every option is
listed in [Command-line options](../reference/command-line.md), every run-card
field in [Run card](configuration.md).

## Command map

| Command | What it does | Guide |
|---|---|---|
| `generate` | generates an artifact, or plans one with `--dry-run` | [Processes](processes.md) |
| `inspect` | shows an artifact and its processes without evaluating them | [Process artifacts and portability](artifacts-and-portability.md) |
| `evaluate` | evaluates matrix elements at phase-space points | [Evaluating matrix elements](runtime-and-selectors.md) |
| `profile` | times an artifact; for a one-loop artifact, also measures its accuracy | [Profiling](profiling-and-benchmarking.md) |
| `benchmark` | another name for `profile` | |
| `check` | checks the poles and the Ward identities of a one-loop request | [One-loop matrix elements](one-loop.md) |
| `group-processes` | finds the subprocesses of an artifact with equal matrix elements | [Process grouping](process-grouping.md) |
| `export-recurrence` | writes the recurrence programs of a leading-color artifact as JSON | [Recurrence export format](../reference/recurrence-export.md) |
| `model inspect`, `model compile`, `model processes` | inspects or compiles a model; lists the processes of a request | [Models](models.md) |
| `config template`, `config resolve` | writes the annotated run-card template; shows what a card resolves to | [Run card](configuration.md) |
| `examples list`, `examples copy`, `examples run` | lists, copies or runs the shipped example cards | [Examples](examples-gallery.md) |
| `profiling-campaign copy` | copies the profiling campaign into a folder | [Profiling campaigns](profiling-campaigns.md) |
| `doctor`, `self-test` | diagnoses the installation; runs the installed-package self-test | [Troubleshooting](troubleshooting.md) |
| `request-symbolica-trial-license`, `request-symbolica-hobbyist-license` | requests a Symbolica license | [Symbolica and licensing](symbolica-and-licensing.md) |

`pyamplicol COMMAND --help` lists the options of a command. For a two-word
command, put `--help` after the second word: `pyamplicol model compile --help`.

## Cards, direct options, and overrides

A run card is a TOML file with the settings of a run, in the sections of
[Run card](configuration.md). This card, `uu_gg.toml`, generates
`u u~ > g g` in full color and says where `evaluate` finds the artifact and
its points:

```toml
schema_version = 1
action = "generate"

[model]
source = "built-in-sm"

[process]
entries = [{ expression = "u u~ > g g" }]

[color]
accuracy = "full"

[generation]
output = "artifacts/uu_gg_full"

[evaluation]
artifact = "artifacts/uu_gg_full"
momenta = "point.json"
```

`pyamplicol CARD` runs the card's `action`:

```sh
pyamplicol uu_gg.toml
```

A setting can come from four places; a later one wins:

1. the defaults;
2. the run card, given first or with `--card CARD`;
3. the dedicated options, such as `--color-accuracy nlc`;
4. the `--set PATH=VALUE` overrides, in the order given.

`--set` reaches every field of the run card by its path, so you change a
card's setting without editing the card. `generate` refuses to overwrite an
existing artifact; `generation.mode=replace` (or `--force`) replaces it:

```sh
pyamplicol uu_gg.toml --set generation.mode=replace --set color.accuracy=nlc
```

An unknown field is an error, with the closest field name suggested.
pyAmpliCol may lower a setting to what the host or the Symbolica license
allows (for example the number of workers); `config resolve` shows the
requested settings, the effective ones and every such adjustment, without
running anything. `config template` writes the annotated template of every
field (by default to `pyamplicol.toml`):

```sh
pyamplicol config resolve uu_gg.toml
pyamplicol config template pyamplicol.toml
```

Relative paths in a run card are read from the card's folder, so a copied
workspace keeps working. When you give a card, relative paths on the command
line (the artifact, `--momenta`, ...) are read from the card's folder too.
Without a card they are read from the working directory.

### One card, the action on the command line

`pyamplicol CARD ACTION` runs `ACTION` (`generate`, `check`, `evaluate`,
`profile`, `inspect`) with the settings of `CARD`, so one card serves every
step. `--output DIR`, relative to the working directory, names the artifact
that `generate` writes and the other actions read. `--process` replaces the
card's process entries. The shipped card `loop_generate.toml` is made for
this:

```sh
pyamplicol examples copy pyamplicol-examples
cd pyamplicol-examples
pyamplicol loop_generate.toml generate --process="g g > t t~ [QCD]" \
  --output=./my_loop_output
pyamplicol loop_generate.toml check    --output=./my_loop_output
pyamplicol loop_generate.toml evaluate --output=./my_loop_output
pyamplicol loop_generate.toml profile  --output=./my_loop_output
```

`pyamplicol CARD ACTION --output DIR` is the same as
`pyamplicol ACTION --card CARD --set generation.output=DIR` for `generate`
(`evaluation.artifact=DIR` for the others). Options given after a card
without an action go to the card's own action:
`pyamplicol uu_gg.toml --force` regenerates.

### MG5_aMC process syntax

A process may be written as on a MadGraph `generate` line, on the command
line, in a card or in Python. pyAmpliCol translates the annotations into the
run-card settings that express them and prints the translation:

```text
process   g g > t t~ [QCD]  ->  g g > t t~  (loop_coupling_orders QCD)
```

| MadGraph | Meaning | Setting |
|---|---|---|
| `[QCD]`, `[virt=QCD]`, `[QCD QED]` | the virtual correction | `process.loop_coupling_orders` |
| `[noborn=QCD]`, `[sqrvirt=QCD]` | a loop-induced process | the same, and `process.loop_induced = "only"` |
| `QED=2`, `QED<=2` | a limit on an amplitude order | `process.max_coupling_orders` |
| `QCD^2<=4`, `QED^2==6` | a squared-order sector | `process.squared_coupling_orders` |
| `/ z` | a particle veto | `generation.particle_veto` |

Real emission (`[real=QCD]`), `[LOonly=QCD]`, decay chains, `$` exclusions
and `@N` tags are refused with the key `madloop-syntax`. [Processes](processes.md)
gives the full syntax, the coupling-order rules and multiparticles.

## Generate

`generate` takes a process, an output directory and a model:

```sh
pyamplicol generate "u u~ > g g" artifacts/uu_gg --model built-in-sm
```

```text
...
+----------------------------+
|    Generated Processes     |
+---------------+------------+
| name          | process    |
+---------------+------------+
| u_ubar_to_g_g | u u~ > g g |
+---------------+------------+
```

The summary above this table lists the output, the processes, the files,
the generation time with its phases, and the peak memory of the generation.
The artifact keeps them, and `inspect` shows them later. The options you use
most:

| Option | Sets |
|---|---|
| `--model SOURCE`, `--restriction NAME` | the model: `built-in-sm`, a shipped name, a JSON file or a UFO directory ([Models](models.md)) |
| `--process EXPR`, `--name NAME`, `--multiparticle 'p=d,d~,g'` | more processes, their names, a multiparticle label |
| `--flavor-scheme N`, `--max-quark-lines N` | which concrete processes a request expands to |
| `--color-accuracy MODE` | the color treatment: `lc` (the default), `nlc`, `full`, `strict-lc`, `strict-nlc` ([Color](color.md)) |
| `--execution-mode`, `--backend` | how the artifact evaluates ([Execution modes and backends](generation-modes-and-evaluators.md)) |
| `--flavor-blind`, `--analyze-process-groups numerical` | grouping of equal subprocesses ([Process grouping](process-grouping.md)) |
| `--correlators FILE` | spin and color correlations ([Spin and color correlations](correlations.md)) |
| `--mode replace` or `--force`, `--workers N` | replacing an artifact; parallel generation |

`--dry-run` plans a generation and writes nothing: it lists the concrete
processes and the settings that would be used.

```sh
pyamplicol generate "p p > j j" artifacts/unused --model built-in-sm \
  --flavor-scheme 4 --dry-run
```

Planning never compiles a model: a UFO or JSON model must be in the model
cache already, or compiled first with `model compile`. A one-loop dry run
prepares the model for the one-loop request and fills the one-loop
preparation cache, so the generation that follows starts faster.

## Inspect and select a process

`inspect` shows an artifact without evaluating it: its identity, the
generation's time and memory, and one row per process with its color
accuracy, helicities and coverage.

```sh
pyamplicol inspect artifacts/uu_gg
```

For this artifact the process row reads `u_ubar_to_g_g`, `u u~ > g g`, `lc`,
16 helicities of which 4 are evaluated, 2 color outputs, complete coverage.

`--process` selects one process by its stable ID, an alias ID or its
expression as stored. `--full-physics` loads the runtime and lists every
helicity and color component, which can be very large at high multiplicity;
it also accepts a process with its legs permuted within each side and a
member of a process group. `--json` writes the same content as JSON.

## Group equivalent subprocesses

Many subprocesses of a multi-jet request share one matrix element up to a
relabeling of flavors. `--flavor-blind` generates one representative per
class and records the others as its members, which are evaluated through it:

```sh
pyamplicol generate "p p > j j" artifacts/pp_jj --model built-in-sm \
  --flavor-scheme 4 --flavor-blind
```

The summary's `process grouping` row reads
`65 subprocesses -> 9 groups: 9 generated, 56 routed`, with
`56 flavor-blind relations (14 charge-conjugated); 0 warnings`. A member is selected like any process:

```sh
pyamplicol evaluate artifacts/pp_jj --process "u u > u u" --momenta point.json
```

The flavor-blind assumption is not verified; a warning names the members
whose relabeling is not a symmetry of the model's couplings. `group-processes`
searches an existing artifact numerically for further relations and updates
its group map in place:

```sh
pyamplicol group-processes artifacts/pp_jj
```

[Process grouping](process-grouping.md) explains the relations, the warnings
and the group map, and how `inspect` displays it.

## Evaluate

`evaluate` reads points from a JSON file: a list of phase-space points, each
a list of `[E, px, py, pz]` per particle in GeV, incoming particles first, in
the order of the process. This `point.json` holds one point at
$$\sqrt{s} = 1\,\mathrm{TeV}$$:

```json
[[[500, 0, 0, 500], [500, 0, 0, -500], [500, 300, 0, 400], [500, -300, 0, -400]]]
```

```sh
pyamplicol evaluate artifacts/uu_gg --momenta point.json
```

```text
+--------------------------------+
|       Summed Evaluation        |
+-------+------------------------+
| point |         matrix element |
+-------+------------------------+
|     0 | +1.232055300241981e+01 |
+-------+------------------------+
```

The same call takes these options, explained in
[Evaluating matrix elements](runtime-and-selectors.md):

| Option | Returns |
|---|---|
| `--resolved` | the value per helicity and per color flow (LC) or color component |
| `--orders` | the value split by squared coupling order |
| `--helicity 'h:-1,+1,-1,+1'`, `--color-flow N` | the sum over the selected helicities and color flows only; flows are selected at LC only |
| `--process EXPR` | the named process of an artifact with several |
| `--model-parameters FILE` | the value with model parameters changed |
| `--json` | the result as JSON on standard output |

`--color-flow` takes a stable flow ID or the one-based number that `inspect`
shows; `--color-flow 2` gives `+1.217030235604883e+01` at this point.

### Evaluate without a momenta file

Without `--momenta` (or `evaluation.momenta`), `evaluate`, `profile` and
`check` draw flat phase-space points: uniform in Lorentz-invariant phase
space, beams along the $$z$$ axis, with RAMBO on diet
([arXiv:1308.2922](https://arxiv.org/abs/1308.2922)). The table
`[evaluation.phase_space]` sets them:

| Field | Default | Meaning |
|---|---|---|
| `points` | `2` | number of points; point $$i$$ is drawn from `seed` plus $$i$$, reproducibly |
| `seed` | `1` | the seed of the first point |
| `sqrt_s` | see below | the collision energy of a $$2 \to n$$ process |

The default energy is the larger of $$1000$$ and the final-state threshold
(the sum of the final-state masses) plus $$100$$, in the model's mass unit
(GeV for the shipped models), for massless beams; for massive beams it is
twice the larger of the initial and final thresholds. A decay is drawn in the rest frame of the decaying particle.
The masses are those of the loaded artifact, with `--model-parameters`
applied. A one-loop evaluation takes $$\mu_R^2 = s$$ per point unless
`--mu-r2` or `evaluation.mu_r2` is given.

```sh
pyamplicol evaluate artifacts/uu_gg --set evaluation.phase_space.points=3 \
  --set evaluation.phase_space.sqrt_s=2000
```

`--pt-min PT` and `--delta-r-min DR` add cuts, by rejection. They apply to
the massless final-state partons, photons and charged leptons: each needs a
transverse momentum above `PT`, each pair a distance
$$\Delta R = \sqrt{\Delta\eta^2 + \Delta\phi^2}$$ above `DR`. Massive legs and
neutrinos are not cut. A point that passes is the same with and without the
cuts. A point gets at most `cut_attempts` tries (default 100000) before the
run stops with an error; a `PT` the energy cannot reach is refused at once,
and a decay refuses cuts.

### Evaluate a one-loop artifact

A one-loop artifact needs the squared renormalization scale $$\mu_R^2$$,
given as exact text with `--mu-r2`, or one value per point with
`--mu-r2-file`:

```sh
pyamplicol generate "g g > t t~ [QCD]" artifacts/gg_tt_loop --model loop_sm \
  --restriction no_widths
pyamplicol evaluate artifacts/gg_tt_loop --momenta tt_point.json --mu-r2 1000000
```

with `tt_point.json` the same 1 TeV point for top quarks of mass 173 GeV:

```json
[[[500.0, 0, 0, 500.0], [500.0, 0, 0, -500.0],
  [500.0, 281.47035367867784, 0, 375.2938049049038],
  [500.0, -281.47035367867784, 0, -375.2938049049038]]]
```

```text
+--------------------------------------------------+
|                Born contributions                |
+-------+--------------------+---------------------+
| point | Born squared order | Born                |
+-------+--------------------+---------------------+
| 0     | QCD^4              | +2.1999075333190716 |
+-------+--------------------+---------------------+
...
```

The next table, `Born-loop interference`, gives the virtual correction of
the squared order `QCD^6` as its three Laurent coefficients: the finite part
`+0.7171999700928999`, the single pole `-0.5676332035131346` and the double
pole `-0.24788932005716266`. Every Born and every virtual squared order has
its own row; nothing is summed or divided by the Born.
[One-loop matrix elements](one-loop.md) explains what they contain. Without
stability checks the accuracy of a value is not estimated (`accuracy
established: no` in the diagnostics table). The recommended
checks add an estimate per point:

```sh
pyamplicol evaluate artifacts/gg_tt_loop --momenta tt_point.json --mu-r2 1000000 \
  --stability-rotations 1 --stability-reduction-direction --stability-rescaled
```

A table `Stability estimates` then gives the relative estimate of each point,
here `4.349e-14`, and the deviation found by each check. The arithmetic, the reduction backend, the target accuracy, the checks, the
treatment of points that fail them (`--on-failure`, by default
`best-effort`) and the threads are options of `evaluate`
([Command-line options](../reference/command-line.md#evaluate)); what they do
is on [Numerical stability](one-loop-stability.md). They can also come from
a runtime-options file, a run card with only an `[evaluation]` table, given
with `--card`; an option on the command line overrides the file
([Run card](configuration.md#runtime-options)).

### Correlated requests

An artifact generated with `--correlators` evaluates named spin and color
correlations from a request file:

```sh
pyamplicol evaluate artifacts/gg_correlated_cli --momenta points.json \
  --correlated-requests requests.json
```

The request format and the declarations are on
[Spin and color correlations](correlations.md#several-correlations-and-points-at-once).

## Profile

`profile` times the evaluation of an artifact. For a tree-level artifact it
calibrates repetitions to a time budget and reports the time per point with
its uncertainty:

```sh
pyamplicol profile artifacts/uu_gg --target-runtime 1
```

For a one-loop artifact it times both reduction backends side by side, each
on one core, the cost one Monte Carlo worker pays. `--stability` measures
instead how many digits are correct in binary64, against a re-run in
double-double:

```sh
pyamplicol profile artifacts/gg_tt_loop
pyamplicol profile artifacts/gg_tt_loop --stability --stability-points 32 --n_core 4
```

`Ctrl-C` stops a profile and prints what was measured so far.
[Profiling](profiling-and-benchmarking.md) explains the time budgets and how
to read the tables; [Numerical stability](one-loop-stability.md) the
stability run.

## Check

`check` tests a one-loop request: the poles against Catani's prediction
(for a loop-induced process, that the poles vanish), the Ward identities of
external gluons and photons, and, for a loop-induced process with an external
massive vector boson, its Goldstone identity. It takes a run card or an artifact and regenerates the processes in
memory, so it costs about one generation:

```sh
pyamplicol check artifacts/gg_tt_loop --points 2
```

```text
...
check PASSED (exit code 0)
```

Every row of the table shows the residue, the scale it is compared with and
the verdict. The exit code is 0 when every process passes, 1 when one fails,
4 when one is inconclusive and 3 when a process had nothing to check.
[One-loop matrix elements](one-loop.md) explains the checks and their rule.

## Models

`model inspect` summarizes a model; `model processes` lists the concrete
processes of a request without generating; `model compile` writes a model as
portable model IR, or as a prepared model with compiled kernels when the
output ends with `.pyamplicol-model`:

```sh
pyamplicol model inspect models/ufo/sm
pyamplicol model processes "p p > z j" --model built-in-sm --flavor-scheme 4
pyamplicol model compile models/ufo/sm models/sm.pyAmplicol-model.json
pyamplicol model compile models/json/sm/sm.json \
  models/sm-jit-o2.pyamplicol-model --backend jit --jit-optimization-level 2
pyamplicol generate "u u~ > g g" artifacts/uu_gg_prepared \
  --model models/sm-jit-o2.pyamplicol-model
```

The model paths are those of an examples workspace (`examples copy`). An IR
output whose name does not end with `.pyAmplicol-model.json` gets that
ending appended. [Models](models.md) explains the two forms, the model
caches and their options.

## Examples and installed workspaces

The shipped example cards run from a copy or in place:

```sh
pyamplicol examples list
pyamplicol examples copy ./pyamplicol-examples --force
pyamplicol examples run builtin_sm_lc
```

`examples copy` writes every card with its data and models into a folder you
can edit. `examples run NAME` runs one card in a workspace in your user cache
(the environment variable `PYAMPLICOL_EXAMPLE_CACHE` chooses another); a
second run of a generation card is refused unless you add
`--set generation.mode=replace`. `all_options` is the template, not an
example to run. [Examples](examples-gallery.md) describes every card.

## Output, color, progress, and logging

Every command prints tables on standard output and short notice lines
(`process`, `model`, `output`, ...) on standard error. `--json` writes a
stable, uncolored JSON document to standard output instead; progress and
diagnostics stay on standard error, so a pipe receives clean data:

```sh
pyamplicol inspect artifacts/uu_gg --json > artifact.json
```

| Option | Values | Effect |
|---|---|---|
| `--json` | flag | JSON on standard output |
| `--color` | `auto`, `always`, `never` | colored tables on a terminal, always or never |
| `--progress` | `auto`, `tty`, `log`, `off` | a live display, one line per event, or nothing |
| `--log-level` | `debug`, `info`, `warning`, `error` | logger records shown (default `warning`) |
| `--fields-description-help` | flag | after the tables, a plain description of every table and column |

Known warnings of dependencies are collected, not printed: one line says how
many there are, and `--json` lists them. `Ctrl-C` stops a command without a
traceback, with exit code 130. An interrupted `profile` prints what it has
measured; an interrupted `evaluate` with the live display prints the points
it has evaluated; an interrupted `generate` writes nothing, since an artifact
appears only when it is complete. An error ends a command with exit code 2
([Exit codes](../reference/command-line.md#exit-codes)).

## Diagnostics

`doctor` diagnoses the installation (Python, model assets, the native
libraries, the Symbolica license, the compilers); `self-test` also evaluates
shipped tree-level and one-loop processes and compares them with stored
values. Both end with exit code 1 when a check fails.

```sh
pyamplicol doctor
pyamplicol self-test
pyamplicol config resolve uu_gg.toml --json > config.json
```

With the `inspect --json` and `config resolve --json` output, you have what a
bug report needs ([Troubleshooting](troubleshooting.md),
[Support](support.md)).

## Export recurrence programs

`export-recurrence` writes the recurrence programs of a leading-color
artifact to one JSON file, for runners outside pyAmpliCol:

```sh
pyamplicol export-recurrence artifacts/uu_gg -o recurrence.json
pyamplicol export-recurrence artifacts/uu_gg -o recurrence.json \
  --color-flow flow:2,4,3,1 --reference-points point.json --indent 2
```

By default it exports every process, alias, group member and color flow;
`--process` and `--color-flow` select some, `--model-parameters` changes
parameters first, and `--reference-points` adds binary64 reference values.
An artifact at NLC or full color is refused. The format is on
[Recurrence export format](../reference/recurrence-export.md).

## Limits

- An artifact or a prepared model whose format numbers differ from those of
  the installed pyAmpliCol is refused: generate or compile it again
  ([Process artifacts and portability](artifacts-and-portability.md)).
- `--correlators` does not combine with `--dry-run`; `--resolved` and
  `--color-flow` do not combine with `--correlated-requests`.
- The one-loop options of `evaluate` (`--mu-r2`, `--arithmetic`,
  `--loop-reduction`, `--threads`, ...) are refused on a tree-level artifact;
  a tree-level evaluation chooses its precision with `--precision`.
- `export-recurrence` serves leading-color artifacts only.

## See also

- [Command-line options](../reference/command-line.md): every command and option.
- [Run card](configuration.md): every setting, with its option.
- [Python](python-api.md): the same workflow from Python.
- [Examples](examples-gallery.md): the shipped cards.
