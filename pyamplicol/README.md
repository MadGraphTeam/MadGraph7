<!-- SPDX-License-Identifier: 0BSD -->

<p align="center">
  <img src="https://raw.githubusercontent.com/MadGraphTeam/pyamplicol/main/docs/assets/pyamplicol_logo.png" alt="pyAmpliCol" width="760">
</p>

<p align="center">
  <a href="https://pypi.org/project/pyamplicol/"><img src="https://img.shields.io/pypi/v/pyamplicol.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/pyamplicol/"><img src="https://img.shields.io/pypi/pyversions/pyamplicol.svg" alt="Python versions"></a>
  <a href="https://madgraph.org/pyamplicol/"><img src="https://img.shields.io/badge/docs-User%20Guide-2f81f7.svg?logo=githubpages" alt="pyAmpliCol documentation"></a>
  <a href="https://github.com/MadGraphTeam/pyamplicol/actions/workflows/tests.yml"><img src="https://github.com/MadGraphTeam/pyamplicol/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/MadGraphTeam/pyamplicol/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-0BSD-blue.svg" alt="License: 0BSD"></a>
</p>

<p align="center"><strong>Fast tree-level and one-loop matrix elements</strong></p>

pyAmpliCol is a matrix-element generator with a Rust runtime. It turns a scattering
process of a built-in, UFO or JSON model into an artifact that evaluates its
tree-level, one-loop or loop-induced matrix elements. It is used from the command
line and Python, and from C11, C++17, Fortran 2008 and Rust 2021 through the native SDK.

- **Trees** at full, next-to-leading or leading color, with run-time helicity
  selection (and color-flow selection at leading color).
- **One-loop corrections** (`[QCD]`, `[QCD QED]`): Born-virtual interference and
  its poles, split by squared coupling order, in the real on-shell or the
  complex-mass scheme.
- **Loop-induced processes** (`[noborn=QCD]`) such as `g g > h h`.
- **Shipped loop models**: `loop_sm` for QCD; `loop_qcd_qed_sm` and
  `loop_qcd_qed_sm_Gmu` for QCD and electroweak corrections.
- **Two reductions**, NinjaRS and TIRust, with stability estimates and a higher-precision
  rescue of refused reductions; Python adds a policy that repeats whole points.
- **[Spin and color correlations](https://madgraph.org/pyamplicol/user/correlations/)**,
  a multi-threaded one-loop runtime, and pole and Ward checks (`pyamplicol check`).

## Install

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install pyamplicol
```

Wheels for Python 3.11 and newer cover macOS 11 or newer (arm64, x86_64) and Linux
x86_64 (manylinux 2.28); they need no compiler. One-loop matrix elements need
version 1.0.3 or newer. From source, with Rust 1.96 or newer (`rustup` takes the
pinned 1.97.1), a C/C++ toolchain, `make`, `m4`, `git` and network access
([guide](https://madgraph.org/pyamplicol/user/installation/)):

```sh
git clone --branch v1.0.4 --depth 1 https://github.com/MadGraphTeam/pyamplicol.git
cd pyamplicol
python -m pip install .                                                # macOS
python -m pip install . --config-settings pyamplicol.host-wheel=true   # Linux
```

Symbolica is a required dependency. While the package key that pyAmpliCol registers
at import is valid, the calls made by pyAmpliCol need no personal Symbolica license
([details](https://madgraph.org/pyamplicol/user/symbolica-and-licensing/)).
An artifact is read only by the version of pyAmpliCol that wrote it: generate
your artifacts again after an upgrade; see the
[release notes](https://madgraph.org/pyamplicol/user/release-notes/).

## From the command line

A process is generated once, then evaluated. Without a momenta file, `evaluate` draws
two flat phase-space points (at 1 TeV for the processes below). Output is shortened.

**Tree level**, in full color, then one color flow in leading color:

```sh
pyamplicol generate "g g > t t~" artifacts/tree --model built-in-sm --color-accuracy full
pyamplicol evaluate artifacts/tree
pyamplicol generate "u u~ > g g g" artifacts/tree_lc --model built-in-sm --color-accuracy lc
pyamplicol evaluate artifacts/tree_lc --color-flow 1
```

```text
# artifacts/tree (full color)
| point |         matrix element |
|     0 | +1.256317208040510e+00 |
...
# artifacts/tree_lc (leading color, color flow 1)
| point |         matrix element |
|     0 | +1.319850948400757e-05 |
```

**One loop**. The default real on-shell scheme refuses a top width in the tree
currents; `no_widths` is the `loop_sm` way to zero it (not for the QCD+QED models,
whose `no_widths` also changes masses):

```sh
pyamplicol generate "g g > t t~ [QCD]" artifacts/loop --model loop_sm --restriction no_widths
pyamplicol evaluate artifacts/loop
```

```text
| point | virtual squared order | finite [0]          | single pole [-1]     | double pole [-2]     |
| 0     | QCD^6                 | +0.5328865751873291 | -0.25843080806497853 | -0.1415641898922143  |
```

**Loop-induced**, with the recommended stability checks:

```sh
pyamplicol generate "g g > h h [noborn=QCD]" artifacts/loop_induced --model loop_sm
pyamplicol evaluate artifacts/loop_induced \
  --stability-rotations 1 --stability-reduction-direction --stability-rescaled
```

```text
| point | virtual squared order | finite [0]             | ...
| 0     | QCD^4, QED^4          | +3.237119151958233e-05 | ...
...
# Stability estimates (relative, target 1e-05)
| point | relative  | finite    | ...
| 0     | 3.525e-10 | 3.525e-10 | ...
```

## From Python

Momenta are lists of `[E, px, py, pz]` per external particle, incoming first.

```python
from math import sqrt
from pyamplicol import (
    ColorConfig, ModelSource, RunConfig, Runtime, VirtualRescuePolicy, generate,
)

def point(m, E=500.0):  # 2 -> 2 at 1 TeV; m is the model's mass of both final particles
    p = sqrt(E * E - m * m)
    return [[E, 0, 0, E], [E, 0, 0, -E],
            [E, 0.6 * p, 0, 0.8 * p], [E, -0.6 * p, 0, -0.8 * p]]

# Tree level, full color
sm = ModelSource.built_in_sm()
full = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
generate("u u~ > g g", "artifacts/py_tree", model=sm, config=full)
print(Runtime.load("artifacts/py_tree").evaluate([point(0.0)])[0].real)
# 9.46764566762281

# Tree level, leading color (the tree default), per color flow
generate("u u~ > g g", "artifacts/py_tree_lc", model=sm)
runtime = Runtime.load("artifacts/py_tree_lc")
for flow in runtime.physics.color_flow_ids:
    print(flow, runtime.evaluate([point(0.0)], color_flows=[flow])[0].real)
# flow:2,3,4,1 0.15025064637097335
# flow:2,4,3,1 12.170302356048834

# One loop, with two threads and the rescue policy
loop_sm = ModelSource.from_path("loop_sm", restriction="no_widths")
generate("g g > t t~ [QCD]", "artifacts/py_loop", model=loop_sm)
runtime = Runtime.load("artifacts/py_loop", threads=2)
# mu_r2: the squared renormalization scale; results are indexed [point][order]
result = runtime.evaluate([point(173.0)], mu_r2=1000**2, stability=VirtualRescuePolicy())
print(result.born_values[0][0])
# 2.1999075333190716
print(result.values[0][0])
# LaurentCoefficients(finite=0.7171999700928999, single_pole=-0.5676332035131346, double_pole=-0.24788932005716266)
print(f"{result.stability[0].relative:.0e}")  # relative accuracy estimate
# 4e-14

# Loop-induced
loop_sm = ModelSource.from_path("loop_sm")
generate("g g > h h [noborn=QCD]", "artifacts/py_loop_induced", model=loop_sm)
runtime = Runtime.load("artifacts/py_loop_induced")
result = runtime.evaluate([point(125.0)], mu_r2=1000**2)
print(result.contribution, result.values[0][0].finite)
# loop-induced 3.2293614476584975e-05
```

## Run the shipped examples

`pyamplicol examples list` names the run cards, among them:

```text
| generate_pp_zjj_from_ufo_sm | generate | Generate p p > Z j j from the serialized form of the UFO ...
| loop_uux_ttxgg_generate     | generate | Loop example: generate u u~ > t t~ g g, NLO QCD virtual ...
| loop_gg_zgg_generate        | generate | Loop example: generate g g > z g g, loop-induced ...
```

Run a generation card first, then the card that evaluates its artifact:

```sh
pyamplicol examples run generate_pp_zjj_from_ufo_sm
pyamplicol examples run evaluate_total
pyamplicol examples run loop_uux_ttxgg_generate
pyamplicol examples run loop_uux_ttxgg_evaluate
```

```text
# evaluate_total
| point |         matrix element |
|     0 | +1.866133610490048e-02 |
...
# loop_uux_ttxgg_evaluate
| point | virtual squared order | finite [0]              | ...
| 0     | QCD^10                | +3.5913911917268418e-09 | ...
```

`examples run` writes its artifacts in a workspace of your user cache. A second run
of a generation card is refused unless you add `--set generation.mode=replace`.
Editable copies of the cards, scripts and data:

```sh
pyamplicol examples copy ./pyamplicol-examples
cd pyamplicol-examples
pyamplicol builtin_sm_lc.toml
pyamplicol loop_generate.toml generate --process="g g > h [noborn=QCD]" --output=./gg_h
python python/typed_generation.py artifacts/pp_zjj --plan-only
```

The copy also holds C, C++, Fortran and Rust drivers in `native`; the
[examples guide](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/README.md)
describes every card and how to build them.

## Where to go next

- The [documentation](https://madgraph.org/pyamplicol/) covers models, configuration
  and the [Python API](https://madgraph.org/pyamplicol/user/python-api/). One-loop
  users coming from MadLoop can start with
  [QCD](https://madgraph.org/pyamplicol/user/loop-sm-and-madloop/) or
  [QCD+QED](https://madgraph.org/pyamplicol/user/electroweak-and-madloop/).
- [Native APIs](https://madgraph.org/pyamplicol/user/native-apis/) and
  [UMAMI and MadSpace](https://madgraph.org/pyamplicol/user/umami-api/) describe the
  C11, C++17, Fortran 2008 and Rust 2021 interfaces and the shared library.
- Papers: the tree-level version is described in *pyAmpliCol: fast tree-level matrix
  elements*, [arXiv:2610.10729](https://arxiv.org/abs/2610.10729); a paper on the
  one-loop extension is forthcoming.

## License

pyAmpliCol is distributed under the
[0BSD license](https://github.com/MadGraphTeam/pyamplicol/blob/main/LICENSE). It builds
on Symbolica, SymJIT, NinjaRS, TIRust and oneloopmaster; see the
[third-party notices](https://github.com/MadGraphTeam/pyamplicol/blob/main/THIRD_PARTY_NOTICES.md)
and the [licensing page](https://madgraph.org/pyamplicol/user/symbolica-and-licensing/).
