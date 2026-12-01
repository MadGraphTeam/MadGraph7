---
title: "Quick start: tree level"
parent: Getting started
nav_order: 2
description: "Generate p p > Z j j, inspect the artifact, evaluate and time one subprocess, and repeat it from Python and from a run card."
redirect_from:
  - /user/gentle-walkthrough/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Quick start: tree level

In a few minutes you generate the tree-level matrix elements of
`p p > Z j j`, read what was generated, evaluate one subprocess on a
phase-space point, look at its helicities and color flows, and time it. You
then do the same from Python and write your choices into a run card. You need
an [installation](installation.md) and nothing else.

If you know MadGraph, most steps have a familiar counterpart:

| In MadGraph | In pyAmpliCol |
|---|---|
| `import model sm` | `--model built-in-sm`, a JSON model, or a UFO directory you trust |
| `define p = ...` | `--multiparticle 'p=...'` or `[process.multiparticles]` in a run card |
| `generate p p > z j j` | `pyamplicol generate "p p > Z j j" ...` |
| `output` | the same command: it writes an artifact (the generated process directory) |
| choose one subprocess | name it by its expression or by its stable ID |
| evaluate a matrix element (`output standalone`) | `pyamplicol evaluate`, Python, or C, C++, Fortran and Rust |

pyAmpliCol computes matrix elements. Parton densities, phase-space
integration, event generation and showering stay in the program that calls it.

## 1. Copy the examples

The package ships run cards, phase-space points and scripts. Copy them into a
directory of your own and work there:

```sh
pyamplicol examples copy ./pyamplicol-examples
cd pyamplicol-examples
```

The copy is independent of the installation, so you can edit and move it.
Paths written in its cards are relative to the card.

## 2. Generate `p p > Z j j`

Define `p` and `j` with the down quark and the gluon only, to keep the example
small, and generate with the built-in Standard Model:

```sh
pyamplicol generate "p p > Z j j" artifacts/zjj --model built-in-sm \
  --multiparticle 'p=d,d~,g' --multiparticle 'j=d,d~,g'
```

```text
|        Generated Processes        |
+-----------------+-----------------+
| name            | process         |
+-----------------+-----------------+
| p_p_to_z_j_j_1  | d d > z d d     |
| p_p_to_z_j_j_2  | d d~ > z d d~   |
| p_p_to_z_j_j_3  | d d~ > z g g    |
...
| p_p_to_z_j_j_11 | g g > z d d~    |
```

Generation takes a little while, because it builds and checks the evaluators
once; evaluation is then fast. The request expands into all partonic
channels. Channels that differ only by the order of the incoming or of the
outgoing particles share one stored process, so seven processes cover them
all; the numbers keep a gap where a process is dropped
([Processes](processes.md#multiparticles)), so the others keep their IDs. The channel `g g > Z g g` has no tree-level amplitude and is
not generated. Without a color option, a tree-level process is generated at
leading color (LC).

The output directory must not exist yet: a second run with the same directory
stops with `artifact already exists`. Choose a new directory, or add `--force`
to replace the old one.

## 3. Inspect the artifact

```sh
pyamplicol inspect artifacts/zjj
```

`inspect` reads the artifact without evaluating anything. It prints a few
tables; the first two answer most questions:

```text
| model           | built-in-sm; compiled-model    |
| default process | p_p_to_z_j_j_1                 |
| contents        | 7 processes, 0 aliases         |
...
| default | stable ID      | concrete process | color |    helicities | ...
|         | p_p_to_z_j_j_3 | d d~ > z g g     |   lc  | 48 (24 eval.) | ...
```

| Field | What it tells you |
|---|---|
| `model` | the model and its restriction; check it before you compare numbers |
| `default process` | the process used when you name none; name one explicitly in your own code |
| `stable ID` | a fixed name of the process, for the command line, Python and the native interfaces |
| `concrete process` | the particles in the order in which the process is stored |
| `color` | the color accuracy: `lc`, `nlc` or `full` |
| `helicities` | the helicity configurations, and in brackets how many are computed; the others vanish identically or are obtained from computed ones |

Add `--process p_p_to_z_j_j_3` to see one process only, and `--full-physics`
to list its particles, helicities, color flows and model parameters. The
artifact is a directory: move it as a whole, never single files. It contains
executable code, so load only artifacts you generated or got from a source
you trust ([Process artifacts and portability](artifacts-and-portability.md)).

## 4. Evaluate one subprocess

The shipped file `data/pp_zjj_momenta.json` holds one phase-space point of
`d d~ > g z g` at $$\sqrt{s} = 1$$ TeV: one `[E, px, py, pz]` in GeV per
particle, incoming particles first. Name the process in that order:

```sh
pyamplicol evaluate artifacts/zjj --process 'd d~ > g z g' \
  --momenta data/pp_zjj_momenta.json
```

```text
| point |         matrix element |
|     0 | +1.898169653916531e-02 |
```

The value is the squared matrix element, summed over helicities and colors,
averaged over those of the incoming particles, and with the symmetry factor
of the two identical gluons. It is a leading-color value (step 2): to compare
with MadGraph standalone or another exact color sum, generate with
`--color-accuracy full` ([Color](color.md)). The stored process is
`d d~ > z g g`; pyAmpliCol reorders the momenta to match it. You may reorder
the particles within the incoming side and within the outgoing side, never
move one across `>`; an expression that could mean several stored processes
is refused with their stable IDs.

The stable ID `p_p_to_z_j_j_3` names the same process in its stored order,
`d d~ > z g g`. The momenta are then read in that order, so the same file
gives a different point and a different value. Use the expression whenever
your momenta follow another order.

## 5. Select helicities and color flows

Add `--resolved` to see every helicity and color flow and their sum:

```sh
pyamplicol evaluate artifacts/zjj --process 'd d~ > g z g' \
  --momenta data/pp_zjj_momenta.json --resolved
```

```text
| point | helicity         | color        |         matrix element |
|     0 | h:-1,-1,-1,-1,-1 | flow:2,3,5,1 |                      0 |
...
|     0 | h:-1,+1,-1,-1,+1 | flow:2,5,3,1 | +2.562999848513645e-04 |
...
|          Resolved Sum          |
|     0 | +1.898169653916532e-02 |
```

The resolved values sum to the total of step 4. Each row is labeled by a
helicity ID, with one helicity per particle in the order of `--process`, and
an LC color-flow ID. Select either at evaluation, by ID or, for a color flow,
by its number in the list of `inspect --full-physics`, counted from 1:

```sh
pyamplicol evaluate artifacts/zjj --process 'd d~ > g z g' \
  --momenta data/pp_zjj_momenta.json --color-flow 2
pyamplicol evaluate artifacts/zjj --process 'd d~ > g z g' \
  --momenta data/pp_zjj_momenta.json --helicity 'h:-1,+1,-1,+1,-1'
```

```text
|     0 | +1.896033223209432e-02 |
...
|     0 | +1.664454524158676e-02 |
```

Selection needs no new generation. At next-to-leading and full color the
color sum is done at generation, so you select helicities only
([Evaluating matrix elements](runtime-and-selectors.md)).

## 6. Time it

```sh
pyamplicol profile artifacts/zjj --process 'd d~ > g z g' \
  --momenta data/pp_zjj_momenta.json --batch-size 128 --target-runtime 1.0
```

```text
| process           | p_p_to_z_j_j_3 (d d~ > g z g)
| execution mode    | recurrence
| color workload    | selected 1/2 physical LC flows: flow:2,3,5,1
| helicity workload | all 48 generated helicity configurations; 24 structural zeros
...
| outer wall        | ... us/point (standard error)
```

`profile` evaluates batches of 128 points for about one second and reports
the time per point with its standard error, then a breakdown by stage.
Without `--helicity` and `--color-flow` it times the workload the artifact is
laid out for: at LC with the default
[flow layout](color.md#leading-color-flow-layouts), one color flow summed over
helicities. Pass the same selectors as in your application to time exactly
that ([Profiling](profiling-and-benchmarking.md)).

## 7. Do the same from Python

The command line and Python load the same artifact. Run this from the same
directory:

```python
import json
from pathlib import Path

from pyamplicol import Runtime

points = json.loads(Path("data/pp_zjj_momenta.json").read_text())
runtime = Runtime.load("artifacts/zjj", process="d d~ > g z g")
print(runtime.evaluate(points)[0].real)
# 0.018981696539165312
```

`points` is a list of phase-space points; `evaluate` returns one complex
number per point. The IDs of step 5 are on `runtime.physics`:

```python
print(runtime.physics.color_flow_ids)
# ('flow:2,3,5,1', 'flow:2,5,3,1')
print(runtime.evaluate(points, color_flows=["flow:2,5,3,1"])[0].real)
# 0.01896033223209432
resolved = runtime.evaluate_resolved(points)
print(resolved.shape)
# (1, 48, 2)
```

The resolved result is indexed by point, helicity and color flow, and
`resolved.total()` sums it. [Python](python-api.md) shows every call, among
them model parameters, other precisions and one-loop processes.

## 8. Keep the choices in a run card

A run card records a generation so that you can repeat it. This card,
saved as `zjj.toml`, asks for the generation of step 2:

```toml
schema_version = 1
action = "generate"

[model]
source = "built-in-sm"

[process]
entries = [{ expression = "p p > Z j j" }]

[process.multiparticles]
p = ["d", "d~", "g"]
j = ["d", "d~", "g"]

[color]
accuracy = "lc"

[generation]
output = "artifacts/zjj_card"
```

Run it by its name; the card says the action:

```sh
pyamplicol zjj.toml
```

Every field of a card can be overridden on the command line with
`--set section.field=value`, in TOML syntax, and many have a named option
such as `--workers 4`. Values are applied in this order, the later winning:
the defaults, the card, the named options, then the `--set` options from left
to right. To replace the artifact the card wrote before:

```sh
pyamplicol zjj.toml --set generation.mode=replace
```

To see what a card and its overrides amount to without generating anything:

```sh
pyamplicol config resolve zjj.toml --set generation.workers=2
```

It prints the requested configuration (your values on top of the defaults)
and the effective one (what generation will use: for example the row
`evaluator.execution mode` shows `auto` in the first and `recurrence` in the
second), and any
adjustment between them. Evaluation and profiling have cards too:
`evaluate_total.toml` in the copied examples evaluates the artifact that
`generate_pp_zjj_from_ufo_sm.toml` writes ([Examples](examples-gallery.md)). Every field is described in
[Run card](configuration.md), and `all_options.toml` in the copy lists them
all.

## Where next

- [Quick start: one loop](one-loop-quick-start.md): a virtual correction and
  a loop-induced process.
- [Examples](examples-gallery.md): every shipped card and script.
- [Models](models.md) and [Processes](processes.md): your own model, other
  multiparticles, coupling orders.
- [Color](color.md) and [Execution modes and backends](generation-modes-and-evaluators.md):
  the choices behind a generation.
- [C, C++, Fortran and Rust](native-apis.md): call the artifact from your
  event generator.
