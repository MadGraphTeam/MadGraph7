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

- **Trees** at full, next-to-leading or leading color, with helicity and
  color-flow selection at run time.
- **One-loop corrections** (`[QCD]`, `[QCD QED]`): Born-virtual interference and
  its poles, split by squared coupling order, in the real on-shell or the
  complex-mass scheme.
- **Loop-induced processes** (`[noborn=QCD]`) such as `g g > h h`.
- **Shipped loop models**: `loop_sm` for QCD; `loop_qcd_qed_sm` and
  `loop_qcd_qed_sm_Gmu` for QCD and electroweak corrections.
- **Two reductions**, NinjaRS and TIRust, with stability estimates and a rescue
  policy that repeats a point in higher precision.
- **[Spin and color correlations](https://madgraph.org/pyamplicol/correlators/)**,
  a multi-threaded one-loop runtime, and pole and Ward checks (`pyamplicol check`).

## Install

```console
python -m venv .venv && . .venv/bin/activate
python -m pip install pyamplicol
```

Wheels for Python 3.11 and newer cover macOS 11 or newer (arm64, x86_64) and Linux
x86_64 (manylinux 2.28); they need no compiler. One-loop matrix elements need
version 1.0.3 or newer. From source, with Rust 1.96, a C/C++ toolchain, `make`
and `m4` ([guide](https://madgraph.org/pyamplicol/user/installation/)):

```console
git clone --branch v1.0.3 --depth 1 https://github.com/MadGraphTeam/pyamplicol.git
cd pyamplicol
python -m pip install .                                                # macOS
python -m pip install . --config-settings pyamplicol.host-wheel=true   # Linux
```

Symbolica is a required dependency. While the package key that pyAmpliCol registers
at import is valid, its own calls need no personal Symbolica license
([details](https://madgraph.org/pyamplicol/user/symbolica-and-licensing/)).
Artifacts of earlier builds are refused by 1.0.3: generate them again; see the
[release notes](https://madgraph.org/pyamplicol/user/release-and-support/).

## From the command line

A process is generated once, then evaluated. Without a momenta file, `evaluate` draws
two flat phase-space points at 1 TeV. Output is shortened.

**Tree level**, in full color, then one color flow in leading color:

```console
pyamplicol generate "g g > t t~" artifacts/tree --model built-in-sm --color-accuracy full
pyamplicol evaluate artifacts/tree
pyamplicol generate "u u~ > g g g" artifacts/tree_lc --model built-in-sm --color-accuracy lc
pyamplicol evaluate artifacts/tree_lc --color-flow 1
```

```text
| point |         matrix element |
|     0 | +1.256317208040510e+00 |
...
| point |         matrix element |
|     0 | +1.319850948400757e-05 |
```

**One loop**:

```console
pyamplicol generate "g g > t t~ [QCD]" artifacts/loop --model loop_sm --restriction no_widths
pyamplicol evaluate artifacts/loop
```

```text
| point | virtual squared order | finite [0]          | single pole [-1]     | double pole [-2]     |
| 0     | QCD^6                 | +0.5328865751873291 | -0.25843080806497853 | -0.1415641898922143  |
```

**Loop-induced**, with a stability estimate from one rotated evaluation:

```console
pyamplicol generate "g g > h h [noborn=QCD]" artifacts/loop_induced --model loop_sm
pyamplicol evaluate artifacts/loop_induced --stability-rotations 1
```

```text
| point | virtual squared order | finite [0]             | ...
| 0     | QCD^4, QED^4          | +3.237119151958233e-05 | ...
...
| point | relative  | finite    | ...
| 0     | 3.523e-10 | 3.523e-10 | ...
```

## From Python

Momenta are lists of `[E, px, py, pz]` per external particle, incoming first.

```python
from math import sqrt
from pyamplicol import (
    ColorConfig, ModelSource, RunConfig, Runtime, VirtualRescuePolicy, generate,
)

def point(m, E=500.0):  # 2 -> 2 at 1 TeV, two final-state particles of mass m
    p = sqrt(E * E - m * m)
    return [[E, 0, 0, E], [E, 0, 0, -E],
            [E, 0.6 * p, 0, 0.8 * p], [E, -0.6 * p, 0, -0.8 * p]]

def color(accuracy):
    return RunConfig(action="generate", color=ColorConfig(accuracy=accuracy))

# Tree level, full color
sm = ModelSource.built_in_sm()
generate("g g > t t~", "artifacts/py_tree", model=sm, config=color("full"))
print(Runtime.load("artifacts/py_tree").evaluate([point(173.0)]))
# ((2.199898642684072+0j),)

# Tree level, leading color, per color flow
generate("u u~ > g g", "artifacts/py_tree_lc", model=sm, config=color("lc"))
runtime = Runtime.load("artifacts/py_tree_lc")
for flow in runtime.physics.color_flow_ids:
    print(flow, runtime.evaluate([point(0.0)], color_flows=[flow]))
# flow:2,3,4,1 ((0.15025064637097335+0j),)
# flow:2,4,3,1 ((12.170302356048834+0j),)

# One loop, with two threads and the rescue policy
loop_sm = ModelSource.from_path("loop_sm", restriction="no_widths")
generate("g g > t t~ [QCD]", "artifacts/py_loop", model=loop_sm)
runtime = Runtime.load("artifacts/py_loop", threads=2)
result = runtime.evaluate([point(173.0)], mu_r2=1000**2, stability=VirtualRescuePolicy())
print(result.born_values[0], result.values[0][0])
# (2.1999075333190716,) LaurentCoefficients(finite=0.7171999700928999, ...)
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

## Where to go next

- `pyamplicol examples copy ./pyamplicol-examples` writes editable run cards, Python
  scripts and native drivers; the
  [examples guide](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/README.md)
  describes them.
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
[dependencies](https://github.com/MadGraphTeam/pyamplicol/blob/main/dependencies/README.md)
and the [third-party notices](https://github.com/MadGraphTeam/pyamplicol/blob/main/THIRD_PARTY_NOTICES.md).
