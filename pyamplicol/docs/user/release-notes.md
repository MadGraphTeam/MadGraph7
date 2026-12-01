---
title: Release notes
parent: About
nav_order: 3
description: "What changed in each version of pyAmpliCol and what to do when upgrading; the platforms, dependencies and validation of the current release."
redirect_from:
  - /user/release-and-support/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Release notes

This page says, for each version, what to do when you upgrade, what is new,
which values change and which requests are newly refused. It is the only page
of the documentation that names versions.

The published release is 1.0.3. Version 1.0.4 is the version of the `main`
branch, which this documentation describes; it is not published.

| Version | On PyPI |
|---|---|
| [1.0.4](#104) | not published (the `main` branch) |
| [1.0.3](#103-release) | 30 November 2026 |
| [1.0.2](#102-release) | never published; contained in 1.0.3 |
| [1.0.1](#101-release) | 17 October 2026 |
| [1.0.0](#100-release) | 4 October 2026 |
| [0.2.0](#020-release) | 3 September 2026 |
| [0.1.4](#014-release) | 8 August 2026 |

When you skip versions, read the sections of every version in between. Since
1.0.2 an artifact (the generated process directory) is read only by the
version of pyAmpliCol that wrote it: regenerate your artifacts after every
upgrade.

## 1.0.4

Version 1.0.4 is the version of the `main` branch and is not yet published:
`pip install pyamplicol` installs 1.0.3.

### Upgrading to 1.0.4

Generate every artifact again. A 1.0.4 installation refuses a process
artifact written by 1.0.3, and 1.0.3 one written by 1.0.4, with a message that
says so; the regenerated artifact gives the same values to the last bit.
Prepared models (`.pyamplicol-model`) of 1.0.3, those shipped for
`built-in-sm` and `built-in-sm-heft` included, keep working with the same
values; cached compiled models and one-loop preparations are rebuilt when
needed.
{: .important }

### Behavior that changes

- **Command-line paths with a run card.** In 1.0.3 a relative path given on
  the command line together with a card (the artifact, `--momenta`, a `--set`
  value) was read from the card's folder. In 1.0.4 it is read from the
  working directory; paths written in the card stay relative to the card
  ([Run card](configuration.md#paths)).

### Fixes

- A color accuracy set in a Python `RunConfig` is kept for a one-loop request
  written with brackets (`"g g > t t~ [QCD]"`), and refused for a
  loop-induced one (`loop-induced-colour-accuracy`), as from the command line
  or a card; 1.0.3 generated at full color without saying so.
- An artifact generated from Python with `generate(..., model=...)` records
  that model, so `check` and appending work on it; 1.0.3 recorded the built-in
  Standard Model (`check` failed with `tree-only-model`).
- `pyamplicol profile --card` works as published with the shipped
  `u u~ > Z + 6g` cards; 1.0.3 stopped with "no readable validation point".
- `BenchmarkRunner(config).run(path)` applies `evaluation.threads` to a
  one-loop artifact it loads.
- `pyamplicol model compile` no longer appends `.pyAmplicol-model.json` to a
  name that already ends with it in another letter case.
- The warning "recurrence generation uses prepared model settings for ..."
  appears only for a setting the request states.
- The refusal of a tree-level request on a JSON or UFO model without a
  prepared model, in the default execution mode, also names the compiled mode.

**Documentation.** The documentation is reorganized around what a user does:
*Getting started* leads to a first tree-level and a first one-loop matrix
element; each *Guide* treats one subject; one-loop matrix elements have their
own section, with a page on [Numerical stability](one-loop-stability.md); the
*Reference* lists every run-card field, command-line option and refusal key
in tables; mathematics is typeset. These release notes and
[Support](support.md) are separate pages. Old addresses forward to the new
places, sections included.

## 1.0.3 release

Version 1.0.3 is the current release: the source tag
[`v1.0.3`](https://github.com/MadGraphTeam/pyamplicol/tree/v1.0.3) and the
[PyPI release](https://pypi.org/project/pyamplicol/1.0.3/). The PyPI files
were built from a later commit of `main` that changes only the documentation
and the package summary, with their tests. Version 1.0.3 contains 1.0.2,
which was not published: coming from 1.0.1, read the
[1.0.2 section](#102-release) too, which introduces one-loop matrix elements.

### Upgrading to 1.0.3

Regenerate every artifact and prepare every model again. Nothing written by an
earlier build is converted.
{: .important }

- **Regenerate.** Artifacts, prepared models (`.pyamplicol-model`) and saved
  compiled models of earlier builds are refused with a message that says so
  ([Process artifacts and portability](artifacts-and-portability.md),
  [Troubleshooting](troubleshooting.md)). This includes development builds
  that called themselves 1.0.3.
- **Move off the eager execution mode.** It is deprecated; what it does
  not serve is a typed error. Use `recurrence`, `compiled` or `on-the-fly`.
- **A refused one-loop point no longer raises.** The default of `on_failure`
  changed from `"raise"` to `"best-effort"` (below). Code that caught
  `EvaluationError` for a single refused point now gets a result: read
  `result.statuses` and `result.warnings`, or pass `on_failure="raise"`
  (`--on-failure raise`) for the old behavior.
- **Profiling.** The flat phase-space sample of a seed changes at the level
  of rounding for processes with a massive external leg: draw all shards of
  one profiled row with the same version.
- **Expect new refusals** where a value would be wrong (below).

### Values that change

Each of these values was returned without a message before 1.0.3.

- **Trees with a three-gluon vertex and a colored particle with a width**, in
  every execution mode: the complete vertex is now always used. Spin-summed
  values were up to $$3 \times 10^{-5}$$ off (`t t~ > u u~ g z`), one helicity
  up to $$6 \times 10^{-3}$$, and depended on the order of the legs; they now
  equal MadGraph. A spin-correlation vector on a gluon that is not transverse
  gave a value up to a third off (`g g > g g`).
- **Color-correlated artifacts generated at LC or NLC** (leading or
  next-to-leading color): their ordinary value (`evaluate`) was the full-color
  one. The correlated values were right.
- **`process.reference_color_order`** changed values in the compiled mode at
  every accuracy and in the recurrence mode at LC. It now only relabels.
- **A massive fermion in the initial state**: tree values above binary64 (up
  to 12 % off, `b~ t > w+ h`) and one-loop values in double-double and
  arbitrary precision (up to 99 % off, `g b > t w-`); in binary64, a fermion
  very close to the beam axis.
- **The electroweak loop models at real masses inside unphysical mass
  windows** (for example a top quark at 82 GeV with a 4.7 GeV bottom quark):
  1.5 to 2.8 % off on `g g > t t~` with QED corrections.
- **Fixed parameters now set the masses of generated points.** Where a
  `[loop.preparation] fixed_parameters` entry changes an external mass, the
  validation point and the generation's probe points lay off the shells the
  amplitude binds, and were returned as
  `success`; `check` was not affected. Values at momenta you supply are
  unchanged; in the checked mode, such a point off the bound mass shells is
  marked `uncertified`.
- **NinjaRS lanes that lost their digits silently.** At ordinary points a few
  NinjaRS reduction lanes lost most of their binary64 digits to cancellation
  while reporting success (122 of 10,000 `g g > g g g` points had fewer than 5
  correct digits). The checked reduction now measures each lane's
  cancellation and reduces a lane that misses its target again in higher
  precision ([Numerical stability](one-loop-stability.md)). This costs about
  a quarter more on `g g > g g g` and nearly twice as much on
  `g g > g g g g` (one core). The unchecked reduction gives the values it gave
  before, at the same cost.
- **Built-in SM, a Higgs propagator attached to a top-quark line.** Some of
  these diagrams were dropped, depending on the order of the recursion:
  `t t~ > t t~` at `{ QCD = 0, QED = 2 }` gave 0.633 instead of 1.563, and
  `t w- > t w- d d~` was 48 % too large at a test point. They now equal the
  UFO `sm` and MadGraph; processes without an internal Higgs on a top line
  are unchanged.
- **Built-in SM + HEFT, an internal Higgs at the effective gluon vertex.**
  - A color singlet exchanged between a pure-gluon part of a tree and a quark
    line (`g g > t t~`, `t g > t g g` with `HIG >= 1`) was projected in color
    by the compiled and eager modes (the squared Higgs term of `g g > t t~`
    was $$\tfrac{14}{9}$$ of MadGraph's) and dropped by the others. It is now
    served at LC, NLC and full color, equal to MadGraph.
  - A Higgs that the effective vertex joins to another quark line
    (`d d~ > t t~ g`, `u u~ > d d~ t t~`) was dropped by the compiled and
    eager modes. The recurrence, on-the-fly and compiled modes now serve it.
  - The NLC value of three gluons alone in the compiled mode (`g g > h g`,
    `z z > g g g`) was low (12.5 % for `z z > g g g`).
  - Default coupling orders follow each order's UFO `expansion_order`, as in
    MadGraph: a default `t g > t g g` on `built-in-sm-heft` is now its QCD
    tree. `HIG` has hierarchy 2, so a default request with both a Yukawa and
    an effective-vertex route (`t t~ > h g`, `g g > h t t~`) keeps both:
    `t t~ > h g` gave $$8.4 \times 10^{-4}$$ instead of 3.05 at a test point.
- **Updated reduction libraries** (TIRust, NinjaRS, oneloopmaster). TIRust
  values move where a lane changes route: by at most $$3.5 \times 10^{-11}$$
  relative in the regression suite, and by $$2.6 \times 10^{-9}$$ at one point
  whose own binary64 error is $$7 \times 10^{-9}$$. A scalar box with a soft
  massless line between two on-shell massive lines at a vanishing channel
  returned NaN or an unrelated value; it is fixed.

### Requests newly refused

Each refusal carries a key and a remedy; all of them are listed in
[Refusals and errors](../reference/refusals-and-errors.md).

| Key | What is refused |
|---|---|
| `cms-five-flavour-massive-b` | the complex-mass scheme with a massive bottom quark on the five-flavor electroweak models (17 to 56 % off Recola); the strong corrections and a massless bottom stay served |
| `cms-model-helper` | in the complex-mass scheme, a request that evaluates a model helper function whose complex continuation is not implemented |
| `cms-revived-coupling` | in the complex-mass scheme, couplings that the restriction removed as zero but that are not exactly zero under that scheme |
| `counterterm-parameter-branch` | a run-time value at which a counterterm changes form, for example `MB = 0` on an artifact generated with `MB` nonzero (it gave NaN or the other form's value) |
| `model-helper` | a loop model that binds a helper function whose exact source cannot be read or lowered |
| `restriction-card-entries` | a restriction card that assigns one SLHA entry two different values |

Also refused now:

- a run-time model parameter that changes a value the generation specialized
  on;
- in `profile`, `BenchmarkRunner` and the Python profiling functions, model
  parameters that change an external mass: they draw points on the masses the
  loaded runtime binds;
- in the eager mode, the HEFT shapes it does not serve (use another mode);
- an explicitly requested reduction backend that cannot serve a call: it is
  refused, never switched;
- with the lane rescue switched off (`lane_rescue=False`), an unchecked
  evaluation can fail at a point the earlier TIRust served (6 of 16 flat
  points of `u u~ > t t~ g g`); with the lane rescue on, the default, such
  points are served.

### What is new

**One-loop matrix elements** (with those of [1.0.2](#102-release), the first
published release that has them):

- **Loop-induced processes**, without a tree-level amplitude within their
  coupling-order limits (`g g > h`, `g g > z z`, `h > g g`): the square
  $$\lvert \mathcal{M}^{(1)} \rvert^2$$ at full color (LC and NLC are
  refused), with resolved and correlated values, in Python and in the C, C++,
  Fortran, Rust and UMAMI interfaces. `process.loop_induced` routes them in a
  multiparticle request ([One-loop matrix elements](one-loop.md)).
- **Two reduction backends**, NinjaRS (integrand reduction) and TIRust
  (tensor-integral reduction), chosen with `[loop] reduction` and
  `evaluation.reduction` (`--loop-reduction`, `reduction=`). `"auto"`, the
  default, takes TIRust for loop-induced processes and NinjaRS for virtual
  corrections, and evaluates a point TIRust refuses again on NinjaRS.
- **Accuracy controls**: a target accuracy `evaluation.reduction_target`
  (default `1e-5` relative per point); stability checks in Python and in
  every native interface, off by default; a rescue policy through
  double-double and arbitrary precision; the lane rescue, on by default,
  which reduces a refused lane again in higher precision; the improvement of
  the input points to exact momentum conservation and on-shell legs above
  binary64 (`evaluation.kinematics_improvement`, default `"z-shift"`); an
  unchecked timing mode (`evaluation.reduction_unchecked`). Lanes served
  without accuracy evidence are marked `uncertified`
  ([Numerical stability](one-loop-stability.md)).
- **Best-effort values by default.** A point that no configured method
  accepts is evaluated once more without the backends' own checks and
  returned with status `"best-effort"`, its refusal and an uncertainty; a
  point without any value is a failed lane. Nothing is printed per point:
  the result carries it (`result.statuses`, `result.warnings`), and
  `result.emit_warnings()` turns it into one `NumericalAccuracyWarning`.
  `on_failure="return"` keeps such points as failed lanes.
- **`pyamplicol check`** tests the poles (Catani's formula; finiteness for
  loop-induced processes), the Ward and the Goldstone identities of a one-loop
  run card or artifact. A row passes when its residue is below
  `check.tolerance` (`--tolerance`, default `1e-5`) times its physical
  reference; a row that cannot be decided is inconclusive (exit code 4),
  never a pass.
- **The complex-mass scheme** (`[loop.model.scheme] mass_scheme =
  "complex-mass"`), with typed refusals outside its domain, and a notice
  where a `[QCD]` request is not the complete order-$$\alpha_s$$ correction.
- **Threads.** The one-loop runtime runs both reductions, the tree programs
  and most of the assembly of the result in parallel: a 16-point call on 8
  cores is about 2 to 5.5 times faster than on one. `evaluation.threads`
  (`--threads`, `Runtime.load(threads=)`) bounds the threads of a runtime.
  Values do not depend on the number of threads, bit for bit.
- **Runtime options** are given the same way in every interface: one by one,
  or together as a runtime-options file, the `[evaluation]` table of a run
  card ([Run card](configuration.md#runtime-options)).
- Helicity selection for full-color and NLC virtual corrections; LC with fixed
  decimal parameters; the automatic color catalog at LC and NLC; appending to
  an artifact; helicity and color-flow selection of a process named in another
  leg order.
- A loop-induced stability estimate that is first order in the cancellation
  (`stability_checks.floor_weight`): fewer right values are flagged.
- Large artifacts load several times faster with less memory. A
  multiprocess generation releases each subprocess once it is written, and
  one-loop values of a stored artifact do not depend on what the Python
  process did before.
- Four one-loop examples ship with the package: `loop_uux_ttxgg`,
  `loop_uux_ddxepem`, `loop_gg_zgg` and `loop_gg_epemmpmm`
  ([Quick start: one loop](one-loop-quick-start.md)).
- One-loop requests whose Born couplings read a model helper function (for
  example `u u~ > d d~ g` with both Born orders) failed to store in 1.0.2;
  they now store.

**Tree level:**

- Results split by squared coupling order (`evaluate_orders`) in the compiled
  and on-the-fly modes too, and built-in SM requests whose Born amplitudes
  have several coupling orders, in every mode.
- Newly served: massless fermion lines through a massive fermion
  (`b b~ > w+ w-`, `u b > d t`); color flows that vanish for some or all
  helicities (`c d > u s`, `u u~ > d d~` at `QCD = 0`), also with color
  correlations; identical-flavor four-quark processes at `QCD = 0`; on
  `built-in-sm-heft`, gluons fusing into an internal Higgs that decays into
  color singlets (`g g > z z`, `g g > h h`) in every mode.
- `NoTreeDiagramError` and `RequestFilterError` say why a tree request has no
  diagram. `process.max_quark_lines` and every other filter act in every
  mode, on every model and at one loop; `pyamplicol model processes` lists
  exactly what generation does.
- Long-lived processes: compiled code is freed when a runtime is dropped, and
  exhausted memory maps raise a typed `ResourceExhaustedError`.

**Command line:**

- Every command prints tables and short status lines only
  (`--fields-description-help` describes each table and column);
  `--log-level` defaults to `warning`. Known harmless log messages of
  dependencies are returned in the result's `warnings` instead of printed.
- `check`, `evaluate`, `profile` and `self-test` show their progress. Ctrl-C
  ends any command cleanly (exit code 130), with what was done so far; an
  interrupted `generate` writes nothing.
- `profile` lists the causes of failures (`failure_causes` in `--json`).
  `profile --stability` runs on `--n_core` worker processes (default 10),
  over as many points as one minute per worker allows (at least 5;
  `--stability-points` fixes the number). A `--samples-output` file also
  records the loaded `selector` and its legs' PDG codes (`external_pdgs`).
- The UMAMI one-loop provider no longer aborts a whole bulk call when one row
  is returned best-effort.

### Known limits

- An evaluation without stability checks makes no statement about its
  accuracy. Binary64 loses digits in strongly forward scattering and in
  strongly boosted frames ([Numerical stability](one-loop-stability.md)).
- In double-double and arbitrary precision, the estimate that guards a point
  of `"auto"`'s NinjaRS fallback is not a bound: strongly suppressed helicity
  rows near exactly forward kinematics can be served beyond their own target.
- A NinjaRS lane rescued in binary64 keeps its binary64 numerator
  coefficients: about 8 correct digits where the cancellation was
  catastrophic. A lane that loses more than about 100 bits and is not zero
  comes back near zero, marked `uncertified`.
- Threads do not speed up NinjaRS in double-double and arbitrary precision,
  tree programs with exact evaluators, or calls of a few milliseconds. With
  TIRust each extra thread holds about 120 MB on `g g > g g g g`, less on
  smaller processes.
- `check` on a request with electroweak loop corrections and an unstable
  external particle of zero width (a top quark above $$m_W + m_b$$) fails its
  finite Ward cells although the values are right. Check it on a spectrum
  where the particle is stable.
- With Python Symbolica 3.0.3 from PyPI, results of the Python interface can
  depend on what else was generated in the same Python process, at about
  $$10^{-30}$$ relative, amplified at nearly degenerate $$2 \to 2$$
  kinematics. Generate each artifact in a fresh process where that matters.
- Generation in the compiled mode keeps about 24 memory mappings per artifact
  in the process.
- Artifacts, prepared models and compiled models of earlier builds are not
  read.

### Platforms, dependencies and validation

The validated inventory of 1.0.3 is
one source distribution and three `cp311-abi3` wheels,
for Python 3.11 or newer:

| Platform | Architecture | Minimum |
|---|---|---|
| macOS | Apple silicon | macOS 11 |
| macOS | x86-64 | macOS 11 |
| Linux | x86-64 | manylinux 2.28 |

The [release-artifacts workflow](https://github.com/MadGraphTeam/pyamplicol/actions/workflows/release-artifacts.yml)
installs each wheel into a clean CPython 3.11 environment and exercises the
Python, C11, C++17, Fortran 2008 and Rust 2021 interfaces. It also runs a
CPython 3.14 abi3 smoke test, a source preflight and an
independent Fortran physics oracle.
Publication uploads these validated files without rebuilding them.

Dependencies:

- Python packages, each at an exact version from PyPI: Symbolica 3.0.3,
  ufo-model-loader 1.0.1, and the others pinned in the package metadata.
- The wheels contain the native code. A source build takes SymJIT 2.28.5 and
  the other Rust crates from crates.io, and six Git sources at the exact
  revisions of `Cargo.lock`: Symbolica (its `community` branch), TIRust,
  NinjaRS and oneloopmaster among them
  ([dependencies](https://github.com/MadGraphTeam/pyamplicol/blob/main/dependencies/README.md)).
  It needs Rust 1.96 or newer.
- Saved Symbolica evaluator states use the format that Python Symbolica 3.0.3
  and newer read.

Format versions, which a reader compares when it opens a file
([Support](support.md#compatibility-promises)):

| Interface or file | Version |
|---|---|
| Python API | 1 |
| run card (`schema_version`) | 1 |
| process artifact schema | 3 |
| runtime physics | 2 |
| C ABI of tree-level artifacts (`rusticol_abi_version`) | 1 |
| C ABI of one-loop artifacts (`rusticol_virtual_abi_version`) | 2 |

## 1.0.2 release

Version 1.0.2 was not published on PyPI and has no tag; its content is part
of 1.0.3.

**Upgrading.** Artifacts written by 1.0.1 are refused: from this version on,
an artifact is read only by the version that wrote it. Regenerate artifacts,
compiled models and prepared models (`.pyamplicol-model`).

**What is new.**

- One-loop virtual corrections: QCD corrections on MadGraph's `loop_sm`, and
  QCD, electroweak and joint corrections on the shipped `loop_qcd_qed_sm` and
  `loop_qcd_qed_sm_Gmu`, with the finite part and the poles per squared
  coupling order, in binary64, double-double or arbitrary precision, through
  `Runtime.load` and the C, C++, Fortran and Rust interfaces
  ([One-loop QCD with loop_sm](loop-sm-and-madloop.md),
  [One-loop QCD+QED (electroweak)](electroweak-and-madloop.md)).
- Processes with one initial particle ($$1 \to n$$ decays, `t > b w+`) at tree
  level on UFO models and on the built-in SM (`z > e+ e-`), and at one loop on
  the loop models. Decay chains are refused.
- Fixed internal limits were lifted: the loop rank is the reduction
  backend's; the degree of the color FFT, grouping factors, flavor mappings,
  charges (exact rationals) and the powers of $$N_c$$ at full color are
  unbounded; the native C++ compilation has no default timeout. The remaining
  tuning bounds are settings: `color.adjoint_dense_max_gluons`,
  `color.fused_selector_max_sectors`,
  `generation.validation.max_resolved_components`.

**Values that change.**

- The built-in Standard Model equals the UFO `sm` (restriction `no_masses`)
  at tree level. Processes without colored legs (`e+ e- > a a`,
  `e+ e- > mu+ mu-`) were too small by $$1/(8\pi\alpha)^2 \approx 27.8$$;
  massive vector bosons and Higgs bosons in the initial state are averaged
  over their own spin states; the recurrence mode counted every
  $$WW\gamma$$ and $$WWZ$$ vertex twice; the lepton and neutrino currents, the
  electroweak exchange between quark lines and the $$HHVV$$ and four-Higgs
  contacts were incomplete ([Models](models.md)).
- Four-quark HEFT trees on `built-in-sm-heft` and on UFO HEFT models were too
  large, because the $$Hgg$$ vertex did not subtract the $$\mathrm{U}(1)$$ part
  of its internal gluons: by $$\tfrac{9}{8}$$ for `q q~ > H q' q'~` and its
  crossings, by other factors with identical quark flavors or more gluons
  (1.36 for `u u~ > H d d~ g`).

**Dependencies.** Python Symbolica 3.0.3 from PyPI (or a Symbolica Community
build of the `community` branch), SymJIT 2.28.3, ufo-model-loader 1.0.1, and
NinjaRS and oneloopmaster for the one-loop reduction.

## 1.0.1 release

**What is new.** Process grouping for multiprocess outputs
([Process grouping](process-grouping.md)):

- Subprocesses with equal matrix elements are recorded in a new
  `process-groups.json` file of the artifact, with their leg permutation,
  rational factor and charge conjugation.
- `--flavor-blind` generates one representative per flavor class, optionally
  including charge conjugation; every other flavor stays selectable from
  Python, the command line and the native interfaces, which route it to its
  representative. UMAMI exports flavor-blind members through their
  representative.
- `--analyze-process-groups numerical` and `pyamplicol group-processes` find
  further relations numerically; `pyamplicol inspect` and the generation
  summary show the groups.

**Upgrading.** The multiparticle expansion of UFO models enumerates multisets
and drops candidates that violate a charge conserved by every vertex. This
renumbers the process identifiers of multiprocess requests on compiled
models: check code that selects processes by identifier. Artifacts written by
1.0.1 need a 1.0.1 runtime.

**Dependencies.** Symbolica 3.0.0, SymJIT 2.26.4, ufo-model-loader 1.0.0.

## 1.0.0 release

The tree-level version of pyAmpliCol, described in *pyAmpliCol: fast
tree-level matrix elements*,
[arXiv:2610.10729](https://arxiv.org/abs/2610.10729). Same platforms and
Python versions as 0.2.0.

- Exact model constants, color weights and normalization factors are kept
  through evaluations above binary64; native evaluation is corrected; the
  exact NLC generation shortcut is kept.
- Prepared models use the API of the published Symbolica 3.0.0. Optimized
  recurrence kernels are selected again for equivalent exact and
  floating-point coefficients, and batched recurrence evaluations avoid small
  batches at high multiplicity.
- Completed on-the-fly caches can be saved and restored from Python and every
  native interface
  ([Saving an OTF warm cache](generation-modes-and-evaluators.md#saving-an-otf-warm-cache)).
- Symbolica's package license removes the need for a personal key for
  pyAmpliCol; a personal license and the restricted mode remain available
  ([Symbolica and licensing](symbolica-and-licensing.md)).
- The compiled JIT at optimization level O2 selects compressed code by
  default.

## 0.2.0 release

- Exact symmetric-group FFT contraction at full color ([Color](color.md)).
- Helicity-parametric recurrence and on-the-fly scheduling.
- The built-in SM+HEFT model and trusted UFO HEFT models ([Models](models.md)).
- The resumable FullColor FFT profiling workflow, with its comparison reports
  ([FullColor FFT profiling](../development/fullcolor-fft-profiling.md)).

## 0.1.4 release

- On-the-fly generation, with its one-point `warm_up(...)` step, next to the
  compiled, eager and recurrence modes
  ([Execution modes and backends](generation-modes-and-evaluators.md)).
- Warm-up entry points with progress for Python, C, C++, Fortran and Rust.
- The packaged `p p > Z j j` on-the-fly example.
