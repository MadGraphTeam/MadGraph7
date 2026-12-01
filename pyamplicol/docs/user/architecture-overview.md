---
title: How pyAmpliCol works
parent: About
nav_order: 1
description: "The path from a model and a process to an evaluated matrix element: generation, the artifact, the runtime and its interfaces, the role of Symbolica, and the papers."
---
<!-- SPDX-License-Identifier: 0BSD -->
# How pyAmpliCol works

pyAmpliCol works in two stages. Generation, written in Python on top of the
computer-algebra system Symbolica, turns a model and a process request into an
artifact: a self-contained directory that holds the process ready for
evaluation. A runtime written in Rust (Rusticol) loads that artifact and
evaluates its matrix elements, from Python or from native code. This page
follows that path; each step links to the guide that explains its choices.

```text
model + process request  (command line, run card or Python)
          │
          ▼
model compilation and process expansion
          │
          ▼
generation: recurrence, compiled, on-the-fly or eager (tree level),
            one-loop generation (one-loop and loop-induced)
          │
          ▼
artifact (the generated process directory)
          │
          ▼
runtime ──► Python, C11, C++17, Fortran 2008, Rust 2021, UMAMI
```

## User surfaces

One set of settings drives every entry point: the TOML run card, the options
of the command line (with `--set` for any field), and the configuration
objects of Python, which carry the same names and values. A setting means the
same thing wherever you give it. The public Python package exports the
model and process types, the configuration, `generate`, `Runtime`,
`BenchmarkRunner`, the result types and the documented errors; everything
else is internal.

See [Command line](command-line-interface.md), [Run card](configuration.md)
and [Python](python-api.md).

## Models

Every model, whether a UFO directory, a JSON model or one of the built-in
models, is compiled into the same representation before any process is
planned: particles and antiparticles, spins and statistics, color
representations, masses and widths, propagators, interactions and their
tensors. The result exists in two forms:

| Form | What it holds | Used by |
|---|---|---|
| compiled model (portable JSON) | the model with its exact expressions | every execution mode |
| prepared model (`.pyamplicol-model`) | the compiled model plus precompiled interaction kernels | the recurrence, on-the-fly and eager execution modes |

Compilation splits interactions with many legs into smaller kernels and
removes or merges their redundant internal components. These relations are
exact for every value of the model parameters. Coefficients stay exact
symbolic expressions throughout, so that an evaluation in double-double or
arbitrary precision keeps the cancellations of the full expression.

The built-in models (`built-in-sm`, `built-in-sm-heft`) are hand-written and
fast; they do not define how UFO or JSON models behave. The loop models
`loop_sm`, `loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu` are shipped as UFO
models. A model feature pyAmpliCol does not support is refused before
generation with a diagnostic; there is no silent fallback to built-in
assumptions.

See [Models](models.md) and [UFO model coverage](ufo-model-coverage.md).

## Processes and representatives

A multiparticle request such as `p p > Z j j` expands into many concrete
processes. Processes that differ only by the order of the particles on each
side of `>` share one stored representative. You select a process by its
stable identifier or by an expression in your own particle order; the
runtime finds the matching representative and reorders momenta, helicities,
color flows and results to your order. No particle crosses `>`, and an
ambiguous expression is refused with the identifiers it matches.

See [Processes](processes.md) and [Process grouping](process-grouping.md).

## Execution modes

Four execution modes generate tree-level processes. They produce the same
kind of artifact and the same results, and differ in how the matrix element
is computed and in the cost of generation:

| Mode | What the artifact holds |
|---|---|
| recurrence | schedules of the current recursion over the prepared model's kernels |
| compiled | evaluators compiled for this process |
| on-the-fly | a compact seed; the evaluators are built at the first evaluation |
| eager | compact tables of calls to the prepared model's kernels |

One-loop and loop-induced requests have a generation of their own, with
their own result type. The evaluator backend (JIT, C++ or assembly) is a
separate choice; one-loop generation uses JIT.

The color treatment shapes what an artifact returns. At leading color (LC)
it exposes the physical color flows; at next-to-leading color (NLC) and full
color it returns one contracted value per helicity; a strict or graded
artifact returns one value per helicity and power of $$N_c$$ (from the
formal $$1/N_c$$ expansion). The summed
total and the resolved values per helicity and color are two views of the
same computation: the sum of the resolved values reproduces the total.

See [Execution modes and backends](generation-modes-and-evaluators.md) and
[Color](color.md).

## Artifacts

An artifact holds everything its evaluation needs: the model and process
metadata, the helicity and color axes, the plans of its execution mode, the
evaluators or kernels, the configuration and generation records, validation
points, and, for tree-level processes, optional standalone programs in five
languages. Its manifest lists every file with its size and digest and names
the runtime interface and the target it needs.

Loading checks the format, the paths, the target and the interface version,
which is cheap. A full check of every file's digest is a separate call that
you run when you want it. An artifact contains executable code: use only
artifacts you generated or received from someone you trust; its digests show
that it is complete, not who made it.

An artifact is read by the pyAmpliCol version that wrote it. Any other
version refuses it with a message that asks you to regenerate it; there is
no conversion. Artifacts with the default JIT settings and one-loop
artifacts are portable (the target `portable-64le`, between x86-64 and
arm64): their native code is rebuilt on the machine that loads them. Artifacts compiled for one processor
(JIT optimization levels 0 and 3, C++, assembly) stay on machines of that
kind, and a loader refuses them elsewhere before running anything.

See [Process artifacts and portability](artifacts-and-portability.md).

## The runtime and its interfaces

The runtime does not depend on Python. It loads and checks an artifact,
selects a process and reorders it to your particle order, runs the binary64
evaluators, applies helicity and color-flow selections, updates model
parameters with everything that depends on them, and times evaluations. The
Python extension and a C interface are two thin layers over the same core.
The wheel ships the C headers with a header-only C++ wrapper, the Fortran
module sources, a Rust wrapper and a static library, which `rusticol-config`
locates for your build system.

One runtime handle keeps mutable state (model parameters, warnings) and must
not be called from two threads at once; separate handles run concurrently.

| Interface | Tree level | One loop |
|---|---|---|
| Python | binary64, or any precision where the artifact keeps its exact evaluators | binary64, double-double, arbitrary precision |
| C11, C++17, Fortran 2008, Rust 2021 | binary64 | binary64, double-double, arbitrary precision |
| UMAMI library | binary64 | binary64, double-double, arbitrary precision (its one-loop extension) |

Spin and color correlations of tree-level processes run in Python through a
separate exact evaluator at any precision, and in the native interfaces in
binary64; those of one-loop processes run in the native one-loop runtime.
Tree-level artifacts can also carry standalone check programs in all five
languages, which select a process, read kinematics and a parameter card, and
compare the resolved values with the total.

See [Interfaces](interfaces.md), [Evaluating matrix elements](runtime-and-selectors.md)
and [Spin and color correlations](correlations.md).

## The role of Symbolica

Symbolica does the symbolic work: compiling a model, building a process's
expressions and optimizing them into evaluators. The default JIT backend
stores each evaluator in the artifact as a SymJIT program, which the
runtime turns into native code when it loads the artifact, without
Symbolica. C++ and assembly evaluators need no Symbolica either. Evaluating
a finished artifact in binary64 therefore needs neither Symbolica nor a
license, apart from three cases at one loop (squared masses or invariants
below $$10^{-9}$$, a reduction the lane rescue evaluates again, an x86-64 CPU
without AVX and FMA3); higher precision in Python and
tree-level correlations in Python use the evaluators' saved Symbolica
state. pyAmpliCol registers its own Symbolica key when it is imported, so
generation needs no personal license.

See [Symbolica and licensing](symbolica-and-licensing.md).

## Independent physics reference

The runtimes of Python and of the native interfaces call the same core, so
their agreement checks the interfaces, not the physics. The physics is
checked against independent codes: one-loop results against MadLoop (also
in `pyamplicol self-test`), and tree-level results against the original
Fortran AmpliCol, an optional reference that
[profiling campaigns](profiling-campaigns.md) use and that pyAmpliCol does
not need to run.

## Design principles

- What a model does comes from its explicit metadata, never from hard-coded
  Standard Model particle names or numbers.
- An unsupported request fails with a typed error; nothing falls back
  silently.
- Inputs and outputs follow the particle order you chose.
- Configuration, results and metadata are typed and immutable.
- Each check runs once, where it is cheapest and authoritative.
- Timing never changes the evaluation it measures.
- An artifact is self-contained: it needs the installed package, not a
  source checkout.

## Papers

The tree-level method is described in *pyAmpliCol: fast tree-level matrix
elements*, [arXiv:2610.10729](https://arxiv.org/abs/2610.10729). A paper on
the one-loop extension is in preparation.

## Deeper contracts

The contracts that contributors maintain are under Development:
[Public API contract](../development/API_CONTRACT.md),
[Configuration contract](../development/CONFIG_CONTRACT.md),
[Architecture decisions](../development/ARCHITECTURE_DECISIONS.md),
[Packaging contract](../development/PACKAGING_CONTRACT.md),
[Physics extraction contract](../development/PHYSICS_EXTRACTION_CONTRACT.md) and
[On-the-fly mode architecture](../development/ON_THE_FLY_MODE_ARCHITECTURE.md).
