---
title: Examples
parent: Getting started
nav_order: 4
description: "What every shipped run card, script and native program shows, and how to run it."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Examples

The package ships run cards, Python scripts, phase-space points, model files
and native programs. This page says what each one shows and how to run it.
The commands assume the copy made in [Copy, list and run](#copy-list-and-run)
and the environment where pyAmpliCol is installed.

## Copy, list and run

Copy the examples into a directory you can edit:

```sh
pyamplicol examples copy ./pyamplicol-examples
cd pyamplicol-examples
pyamplicol examples list
```

`examples list` prints the name, the action and a one-line description of
every card; `--json` gives the same list for scripts. Run a card by its file
name, `pyamplicol CARD.toml`: the card says the action
([the primary example](#the-primary-example-p-p--z-j-j) runs four). A card
used for another action than its own takes the action explicitly,
`pyamplicol ACTION --card CARD.toml` (or `pyamplicol CARD.toml ACTION`), as
the generation and profile cards below do.

An evaluation, check or profile card reads the artifact that its generation
card wrote, so run the generation first. A generation card stops if its
output exists: add `--set generation.output=artifacts/NEW` to write elsewhere,
or `--set generation.mode=replace` to replace it. Keep the environment of the
installation active: the generated C, C++, Fortran and Rust drivers find the
SDK through its `rusticol-config`.

Without copying, `pyamplicol examples run NAME` runs a card by the name that
`examples list` shows, in a workspace in your user cache.

## The primary example: `p p > Z j j`

Four cards generate `p p > Z j j` from the JSON form of the UFO Standard
Model, then evaluate and time the subprocess `d d~ > g z g`:

```sh
pyamplicol generate_pp_zjj_from_ufo_sm.toml
pyamplicol evaluate_total.toml
pyamplicol evaluate_resolved.toml
pyamplicol benchmark.toml
```

```text
WARNING pyamplicol.generation: Skipped 1 concrete subprocess with no model-supported
tree-level amplitudes: p_p_to_z_j_j_8 (g g > Z g g)
...
| point |         matrix element |
|     0 | +1.866133610490048e-02 |
```

| Card | What it shows |
|---|---|
| `generate_pp_zjj_from_ufo_sm.toml` | a JSON model, multiparticles, compiled execution; seven stored processes cover every channel, and `g g > Z g g`, which has no tree-level amplitude, is skipped |
| `evaluate_total.toml` | the summed matrix element, with a parameter card (`data/model_parameters.json`) and a reordered process expression |
| `evaluate_resolved.toml` | every helicity and color flow, and their sum |
| `benchmark.toml` | the time per point of one color flow summed over helicities |

[Quick start: tree level](quick-start.md) explains each step on the same
process with the built-in model.

## Tree-level cards

Each card generates a small process; inspect the result with
`pyamplicol inspect` on its output directory.

| Card | What it shows |
|---|---|
| `builtin_sm_lc.toml` | `u u~ > g g` at leading color (LC), recurrence execution |
| `builtin_sm_nlc.toml` | the same at next-to-leading color (NLC) |
| `builtin_sm_full.toml` | full color with the compiled C++ backend; needs a C++ compiler at generation |
| `builtin_sm_adjoint_fft.toml` | five gluons at full color in the adjoint FFT basis |
| `builtin_sm_heft.toml` | `g g > H g g` in the shipped scalar HEFT model, one effective insertion (`HIG = 1`) |
| `builtin_sm_on_the_fly.toml` | an on-the-fly (OTF) artifact, which builds its evaluators at the first evaluation |
| `builtin_sm_eager.toml` | the eager execution mode, which is deprecated |
| `process_set_mixed_multiplicity.toml` | named $$2 \to 2$$ and $$2 \to 3$$ processes in one artifact |
| `external_ufo_sm.toml` | a UFO model loaded from its directory; it runs the model's Python code, so use it only for models you trust |
| `external_json_scalars.toml`, `external_json_scalar_gravity.toml` | JSON models with scalars, a contact interaction and a massless spin-2 particle |

[Color](color.md), [Execution modes and backends](generation-modes-and-evaluators.md)
and [Models](models.md) explain these choices.

## Process grouping with `p p > j j j j`

Four cards show [process grouping](process-grouping.md) on the 486
five-flavor subprocesses of pure-QCD `p p > j j j j`:

```sh
pyamplicol generate_pp_4j_flavor_blind.toml
pyamplicol inspect_pp_4j.toml
pyamplicol evaluate_pp_4j_member.toml
pyamplicol group_pp_4j.toml
```

| Card | What it shows |
|---|---|
| `generate_pp_4j_flavor_blind.toml` | flavor-blind generation: 23 representatives at LC stand for all 486 subprocesses; the generation takes a minute or two |
| `inspect_pp_4j.toml` | the artifact and its map of process groups |
| `evaluate_pp_4j_member.toml` | `u~ g > u~ g g g`, never generated, evaluated through its representative `d g > d g g g` |
| `group_pp_4j.toml` | a numerical search for further equal matrix elements; it finds none |

Flavor-blind generation assumes equal matrix elements within a group; read
[Process grouping](process-grouping.md) before you use it with electroweak
couplings.

## On-the-fly warm-up and profile

The OTF variant of `p p > Z j j` keeps the artifact small and builds the
evaluators of one color flow when they are first needed:

```sh
pyamplicol generate --card otf_pp_zjj.toml
python python/otf_pp_zjj_warm_up.py
pyamplicol profile --card otf_pp_zjj.toml
```

The script prepares one color flow, summed over helicities, at one
phase-space point and shows the time and memory this takes; the profile then
times batches of 128 points. A prepared state can be saved and loaded by a
later program ([Saving an OTF warm cache](generation-modes-and-evaluators.md#saving-an-otf-warm-cache)).

## Execution modes and LC layouts on `u u~ > Z 6*g`

These cards are performance workloads: the process has 720 LC color flows.
Run each as a generation, then a profile:

```sh
pyamplicol generate --card qq_z6g_recurrence_jit_o2.toml
pyamplicol profile --card qq_z6g_recurrence_jit_o2.toml
```

| Card | What it shows |
|---|---|
| `qq_z6g_recurrence_jit_o2.toml`, `qq_z6g_compiled_jit_o3.toml`, `qq_z6g_eager_jit_o2.toml` | the same LC process in the recurrence, compiled and eager modes |
| `benchmark_z6g_single_flow_helicity_sum.toml` | the default LC layout, made for one selected color flow summed over helicities |
| `benchmark_z6g_all_flows_single_helicity.toml` | the other layout, made for all color flows at one selected helicity |
| `benchmark_z6g_generation_specialized_flow_helicity_sum.toml`, `benchmark_z6g_generation_specialized_all_flows_single_helicity.toml` | the same workloads with the color flow or the helicity fixed at generation, as a baseline |

Selectors change without a new generation, for example:

```sh
pyamplicol generate --card benchmark_z6g_single_flow_helicity_sum.toml
pyamplicol profile --card benchmark_z6g_single_flow_helicity_sum.toml \
  --process uubar_Z_6g --color-flow 2
```

## One-loop walkthroughs

Four one-loop examples each come with a generation, a check, an evaluation
and a profile card:

| Example | Process |
|---|---|
| `loop_uux_ttxgg` | `u u~ > t t~ g g`, virtual correction in QCD |
| `loop_uux_ddxepem` | `u u~ > d d~ e+ e-`, virtual correction in QCD and QED, complex-mass scheme |
| `loop_gg_zgg` | `g g > z g g`, loop-induced, every quark loop |
| `loop_gg_epemmpmm` | `g g > e+ e- m+ m-`, loop-induced, complex-mass scheme |

`loop_generate.toml` takes any one-loop process and the action on the
command line. `python/loop_walkthrough.py` runs every step of an example from
its generation card. [Quick start: one loop](one-loop-quick-start.md) goes
through them.

## Python scripts

| Script | What it shows |
|---|---|
| `python/typed_generation.py` | plan and generate `p p > Z j j` with the Python objects of the run card |
| `python/runtime_evaluation.py` | evaluate a process with a parameter card and a direct parameter change, totals and resolved values |
| `python/benchmark.py` | time a process from Python |
| `python/external_models.py` | load a JSON model and a UFO directory as model sources |
| `python/otf_pp_zjj_warm_up.py` | prepare one color flow of an OTF artifact |
| `python/loop_walkthrough.py` | every step of a one-loop example |
| `python/copy_packaged_models.py` | copy the shipped model files into a directory |

For example, after the primary example:

```sh
python python/typed_generation.py artifacts/pp_zjj_typed --plan-only
python python/runtime_evaluation.py artifacts/pp_zjj data/pp_zjj_momenta.json \
  --process 'd d~ > g z g' --parameters data/model_parameters.json \
  --set-parameter aS=0.1165
```

`NLO_limits/` holds a standalone study of the soft and collinear limits of
`g g > g g g g` with correlated Born counterterms; its `README.md` says how to
run it.

## Drivers in five languages

Every generated tree-level artifact contains standalone drivers in its `API/`
directory, for Python, C, C++, Fortran and Rust. Each loads the artifact,
evaluates the resolved values at a stored point, and checks their sum against
the total. On the artifact of the primary example, `artifacts/pp_zjj`:

```sh
python artifacts/pp_zjj/API/python/check_standalone.py \
  --process 'd d~ > g z g' --set-parameter aS 0.117 0 --json
make -C artifacts/pp_zjj/API/c run \
  ARGS='--process "d d~ > g z g" --set-parameter aS 0.117 0 --json'
```

The `cpp`, `fortran` and `rust` directories take the same `make` command.
The `native/` directory holds hand-written programs: `make -C native` builds
a C++ and a Fortran program, `make -C native correlated` the correlated ones,
and `make -C native loop` the one-loop client.
[C, C++, Fortran and Rust](native-apis.md) explains them.

## Where next

- [Quick start: tree level](quick-start.md)
- [Command line](command-line-interface.md)
- [Python](python-api.md)
- [Run card](configuration.md): every field, and `all_options.toml` in the
  copy lists them all.
- The [examples guide](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/README.md)
  in the repository, with every card in detail.
