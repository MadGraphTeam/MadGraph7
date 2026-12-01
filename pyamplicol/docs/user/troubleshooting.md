---
title: Troubleshooting
nav_order: 7
description: "What you see when pyAmpliCol fails or surprises you, why it happens, and what to do, with a link to the page that owns the subject."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Troubleshooting
{: .no_toc }

This page starts from what you see: an error at installation, a refused
request, an artifact that does not load, a value you do not trust. Each entry
names the cause in a sentence or two, gives the remedy, and links to the page
that explains the subject. Every typed error and refusal key, with its meaning
and remedy, is listed in [Refusals and errors](../reference/refusals-and-errors.md);
the diagnostic codes of UFO models are in
[UFO model coverage](ufo-model-coverage.md).

1. TOC
{:toc}

## First checks

Two commands narrow most problems down to one part of the installation.
`pyamplicol doctor` reports the Python version, the shipped model files, the
native extension, the native SDK, the Symbolica license state and the
compilers it finds. `pyamplicol self-test` adds small physics checks: a
tree-level evaluation and three one-loop evaluations compared with MadLoop.

```sh
pyamplicol doctor
pyamplicol self-test
```

```text
| name                         | status | detail                                  |
| python                       | pass   | ...                                     |
| model-assets                 | pass   | 135 verified files                      |
| rusticol-python              | pass   | ...                                     |
| native-sdk                   | pass   | ...                                     |
| physics-f64                  | pass   | ...                                     |
| physics-virtual              | pass   | u u~ > e- e+ / Z [virt=QCD] ... MadLoop |
| physics-virtual-prepared     | pass   | e- e+ > e- e+ [virt=QED] ... MadLoop    |
| physics-virtual-loop-induced | pass   | g g > h [sqrvirt=QCD] ... MadLoop       |
```

A failing check points to a much smaller part than a reinstallation would
fix: `native-sdk` to the binary wheel, `physics-f64` to tree-level
evaluation, `physics-virtual` to one-loop generation and evaluation.

## Installation and import

### ModuleNotFoundError: No module named 'pyamplicol'

The Python in use is not the one pyAmpliCol was installed into. A generated
Python driver says instead `pyamplicol is not importable; activate its
environment ...`, because it runs with the interpreter that launches it.
Activate the environment, or call its Python by its path:

```sh
. .venv/bin/activate
python artifacts/pp_zjj/API/python/check_standalone.py \
  --process 'd d~ > g z g' --json
```

### `NativePlatformError`: a native library needs a newer glibc

```text
NativePlatformError: Native library .../_rusticol.so needs the ELF version
GLIBC_2.38, which this process's glibc 2.36 does not define. ...
```

The system's C library is older than the one the native library was built
for. pyAmpliCol checks this when it is imported and names the missing symbol
version. Compare with `ldd --version`, then run on a system or container
with a newer glibc, or build the native libraries from source on this host.
A C, C++ or Fortran program linked against the one-loop SDK meets the same
floor as a linker or loader message (``version `GLIBC_2.38' not found``).
The floors of the wheels and of a source build are on
[Native libraries and glibc](installation.md#native-libraries-and-glibc).

### rusticol-config: command not found

C, C++, Fortran and Rust programs find the native SDK through
`rusticol-config`, which is installed with the wheel in the same environment.
Activate that environment, or point the generated makefiles at it with an
absolute path:

```sh
export RUSTICOL_CONFIG=$PWD/.venv/bin/rusticol-config
make -C artifacts/pp_zjj/API/c run ARGS='--process "d d~ > g z g" --json'
```

Do not guess include, library or system-library paths. If a header, the
Fortran module source or the Rust wrapper is missing, ask `rusticol-config`
for it, one option at a time (`--include-dir`, `--library`,
`--fortran-source`, `--rust-source`, or everything with `--json`). The SDK
is described on [C, C++, Fortran and Rust](native-apis.md).

### `multiple definition of rust_eh_personality`

A Rust program that links the native SDK fails this way when it is compiled
with another Rust release than the wheel. Use the release of the `channel` in
the repository's `rust-toolchain.toml` ([Rust 2021](native-apis.md#rust-2021)).

## Generation

### “no model-supported tree-level amplitudes”, `NoTreeDiagramError`, `RequestFilterError`

A tree-level request keeps the concrete processes that have a tree-level
diagram. A multiparticle request reports and skips the others, and generates
the rest; for `p p > Z j j` on the Standard Model this is expected:

```text
WARNING pyamplicol.generation: Skipped 1 concrete subprocess with no
model-supported tree-level amplitudes: p_p_to_z_j_j_8 (g g > Z g g)
```

When no process is left, generation is refused.
`NoTreeDiagramError` (key `no-tree-diagram`) means there is no tree-level
diagram at any coupling order: a loop-induced process such as `g g > z` is
generated at one loop with `[noborn=QCD]`; pyAmpliCol does not switch by
itself. `RequestFilterError` (key `request-filter`) means a setting of the
request removed every diagram; the message names the setting to relax.

### Recurrence, eager, or OTF says a prepared model is missing

```text
recurrence generation requires a prepared model kernel pack; run: pyamplicol
model compile .../sm.json MODEL.pyamplicol-model --backend jit and generate
from MODEL.pyamplicol-model, or generate without one in the compiled mode
(--execution-mode compiled, evaluator.execution_mode = "compiled")
```

The recurrence, eager and on-the-fly execution modes run on a prepared model
(a `.pyamplicol-model` file). A UFO directory or a JSON model is not one.
Compile it once and generate with it:

```sh
pyamplicol model compile models/json/sm/sm.json \
  models/sm-jit-o2.pyamplicol-model --backend jit --jit-optimization-level 2
pyamplicol generate 'd d~ > z g g' artifacts/dd_zgg \
  --model models/sm-jit-o2.pyamplicol-model --execution-mode recurrence
```

or use the compiled execution mode, which takes any model
(`--execution-mode compiled`). The built-in Standard Model brings its own
prepared model. pyAmpliCol never falls back from one mode to another by
itself ([Execution modes and backends](generation-modes-and-evaluators.md)).

### The eager mode refuses a request

The eager execution mode does not serve some color-singlet exchanges of
effective models, fixed color selections beyond the leading sectors, or
results split by coupling order. It refuses them with a typed error. Use
`--execution-mode recurrence`, `compiled` or `on-the-fly`.

### Generation appears to repeat expensive validation

Generation checks what it builds as it builds it. The separate post-build
validation, which reopens the finished artifact and evaluates it, is off by
default and can be slow for large processes. If generation still seems to
run it, look at the resolved run card:

```sh
pyamplicol config resolve run.toml
```

The line `generation.validation.post build` should read `no` unless you
asked for `--post-build-validation`
([Run card](configuration.md#generation-validation)).

### Symbolica license or restricted-mode messages

Generation uses Symbolica. pyAmpliCol registers its own Symbolica key when it
is imported, so you need no personal license. If that key is expired or
rejected and you have no personal license, Symbolica runs in its restricted
mode: pyAmpliCol shows a license reminder and generates on one worker and one
core, which makes large generations slow. `pyamplicol doctor` shows the
license state. Evaluation in binary64 needs no license; the few operations
that do are listed on
[Symbolica and licensing](symbolica-and-licensing.md#which-operations-need-symbolica).

### `ResourceExhaustedError`: memory maps exhausted in this process

```text
ResourceExhaustedError: memory maps exhausted in this process: it holds 65530
memory maps of its limit vm.max_map_count = 65530, ...
```

A Python process that generates very many artifacts runs out of the memory
mappings the operating system allows it (`sysctl vm.max_map_count`, often
65,530). Each compiled generation keeps about 24; loading artifacts does not
accumulate them. From then on nothing can be generated or loaded in that
process. Start a new process per batch of artifacts, or raise the limit as
root (`sysctl -w vm.max_map_count=1048576`). The same error with
`resource == "memory"` means the process is out of memory.

## Loading an artifact

### An example card cannot find its artifact

```text
ERROR pyamplicol.cli: could not inspect artifact path .../artifacts/pp_zjj:
No such file or directory (os error 2)
```

The evaluation and benchmark cards of the examples read an artifact that a
generation card writes, with paths relative to the folder you copied the
examples to. Generate first, from that folder:

```sh
pyamplicol examples copy pyamplicol-examples --force
cd pyamplicol-examples
pyamplicol generate_pp_zjj_from_ufo_sm.toml
pyamplicol evaluate_total.toml
```

`pyamplicol examples list` shows every example and what it does; the
[Examples](examples-gallery.md) page says which card needs which.

### An artifact from an earlier build is refused

```text
this artifact was written by pyAmpliCol 1.0.3 (source revision ...) with runtime
engine version 1.0.3; this pyAmpliCol 1.0.4 does not read it: regenerate the
artifact with pyAmpliCol 1.0.4
```

Regenerate the artifact with the installed pyAmpliCol; nothing is converted.
This holds for tree-level, one-loop and loop-induced artifacts and for every
reader (Python, C, C++, Fortran, Rust, UMAMI). Models follow the same rule:
compile a refused prepared model (`.pyamplicol-model`) again with
`pyamplicol model compile`, and a refused compiled model (`regenerate the
model`) from its source. The model caches rebuild their entries by
themselves.

### Target or CPU-feature incompatibility

An artifact generated on one machine is refused on another when its native
code is specific to the first one's processor. `pyamplicol inspect` shows
the artifact's `target`; `portable-64le` moves between x86-64 and arm64
hosts. JIT artifacts at optimization levels 1 and 2 (the default) and
prepared recurrence, eager and on-the-fly artifacts are portable; JIT levels 0
and 3, C++ and assembly artifacts are not. Regenerate on the destination,
or generate with a portable configuration
([Process artifacts and portability](artifacts-and-portability.md)).

### Artifact loading or an explicit checksum audit fails

A size, digest or path mismatch means the artifact was changed or copied
incompletely. Do not edit `artifact.json` or the payload files: restore the
whole directory from a trusted copy, or regenerate it. Loading checks the
structure but does not hash every payload; the full audit is an explicit
call, which reads every payload once and is not meant for an evaluation loop:

```python
from pyamplicol.artifacts import load_manifest, validate_payloads

validate_payloads(load_manifest("artifacts/pp_zjj"))
```

### Memory use while loading a large JIT artifact

A loaded runtime keeps a private copy of the artifact's packed payload
container in memory for its whole life, so that replacing the files on disk
cannot affect it. It needs memory comparable to the size of that container.
If that is too much, generate a smaller set of processes or a more
specialized artifact.

## Evaluation

### A process expression does not resolve

An artifact stores one representative per set of processes that differ only
by the order of the particles on each side of `>`. You can name a process by
its stable identifier or by any expression that reorders particles within
each side; `evaluate`, `profile`, the APIs and `inspect --full-physics`
resolve it. An expression that moves a particle across `>` is not resolved.
When several representatives match, the error lists their identifiers: pick
one.

```sh
pyamplicol inspect artifacts/pp_zjj
pyamplicol inspect artifacts/pp_zjj --process 'd d~ > g z g' --full-physics
```

The first command lists the stored processes and their identifiers
([Processes](processes.md)).

### Wrong kinematic shape or ordering

Momenta have the shape (point, particle, `[E, px, py, pz]`), and the
particles follow the expression you named, incoming first, also when it
reorders the stored process. A point with the wrong number of particles is
refused (`momenta point 0 has 3 external legs, expected 4`), and so are
booleans, non-finite values and wrong ranks. A `--kinematics` file holds one
point. `runtime.physics.external_particles`, or the command
`inspect ... --full-physics` above, shows the order
([Evaluating matrix elements](runtime-and-selectors.md)).

### Color-flow selection is rejected

```text
EvaluationError: LC color-flow selection is unavailable for NLC/full
artifacts; their resolved color axis is contracted
```

Color flows exist at leading color (LC) only. At next-to-leading or full color
the color sum is already contracted, and only helicities can be selected.
`runtime.physics.selector_capabilities` lists what an artifact accepts
(`('helicity',)` here); `runtime.physics.color_flow_ids` lists its flows
([Evaluating matrix elements](runtime-and-selectors.md)).

### Python-API results differ slightly between processes

A value computed through Symbolica from Python (precision other than 16, or a
tree-level correlation) can depend on what else the same Python process
generated before, normally at a relative level of about $$10^{-30}$$. Near
degenerate $$2 \to 2$$ kinematics (near forward, or at a threshold) amplify
this. Where it matters, generate each artifact in a fresh process, for
example one `pyamplicol generate` per artifact. One-loop evaluations of a
stored artifact, and binary64 evaluations through the native interfaces, do
not depend on the history of the process.

## One-loop requests

### A one-loop value is inaccurate although its status is `success`

Without stability checks an evaluation makes no statement about its
accuracy. Binary64 loses digits in strongly forward or backward scattering
(below about $$\lvert t \rvert / s = 10^{-5}$$ in the center-of-mass frame)
and in frames boosted far from it (a Lorentz factor of 200 or more). Ask for
the stability checks (`[evaluation.stability_checks]`, or
`--stability-rotations 1 --stability-reduction-direction
--stability-rescaled`), evaluate events in their center-of-mass frame, and
evaluate a flagged point with `arithmetic = "double-double"`
([Numerical stability](one-loop-stability.md)).

### A notice that a `[QCD]` request is not the complete correction

This is information, not an error. A `[QCD]` request has MadLoop's
`[virt=QCD]` content: loops of the QCD species only. Where the Born joins
its quark lines in more than one way, that is not the complete correction of
order $$\alpha_s$$, and the notice says which request is
([One-loop matrix elements](one-loop.md)).

### counterterm-parameter-branch

The one-loop counterterms were generated for a nonzero parameter (most often
a quark mass), and the card, a run-time value or a point's scale makes it
zero. Fix the parameter at generation, as the message says
(`[loop.preparation] fixed_parameters = { MC = "0" }`), or give it a nonzero
value ([Refusals and errors](../reference/refusals-and-errors.md)).

### A complex-mass request is refused

A request in the complex-mass scheme is refused with a key starting with
`cms-` when the model or the card does not fit the scheme: for example an
external particle with a width (`cms-external-width`: set `[loop]
external_widths = "zero"`) or a massive b quark in the five-flavor
electroweak models (`cms-five-flavour-massive-b`). Each key and its remedy is
in [Refusals and errors](../reference/refusals-and-errors.md#widths-and-the-mass-scheme).

## Profiling campaigns

A campaign keeps its whole state below `campaign_artifacts/` of its folder.
The common surprises, each answered on [Profiling campaigns](profiling-campaigns.md):

- earlier results seem lost after a source change:
  [Reuse and source revisions](profiling-campaigns.md#reuse-and-source-revisions);
- after a rename the campaign reads the wrong folder:
  [Move or rename a campaign](profiling-campaigns.md#move-or-rename-a-campaign);
- a measurement is `unverified`:
  [Selection and numerical-authority closure](profiling-campaigns.md#selection-and-numerical-authority-closure);
- you want to reset a campaign's state:
  [Create a fresh campaign](profiling-campaigns.md#create-a-fresh-campaign).

## Reporting a reproducible issue

Attach the smallest evidence that shows the failure:

```sh
pyamplicol doctor --json
pyamplicol inspect artifacts/pp_zjj --json
pyamplicol config resolve run.toml --json
```

with the exact command or run card, the complete error message, and the
execution mode, backend and color accuracy. Do not publish a proprietary UFO
model, a license key, or an artifact you may not redistribute.
[Support](support.md) says where to report.
