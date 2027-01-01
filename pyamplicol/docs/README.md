---
title: Home
nav_order: 1
description: "pyAmpliCol generates and evaluates tree-level, one-loop and loop-induced matrix elements of scattering processes."
---
<!-- SPDX-License-Identifier: 0BSD -->
<p align="center">
  <img src="https://raw.githubusercontent.com/MadGraphTeam/pyamplicol/main/docs/assets/pyamplicol_logo.png" alt="pyAmpliCol" width="680">
</p>

<p align="center">
  <a href="https://pypi.org/project/pyamplicol/"><img src="https://img.shields.io/pypi/v/pyamplicol.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/pyamplicol/"><img src="https://img.shields.io/pypi/pyversions/pyamplicol.svg" alt="Python versions"></a>
  <a href="https://github.com/MadGraphTeam/pyamplicol/actions/workflows/tests.yml"><img src="https://github.com/MadGraphTeam/pyamplicol/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/MadGraphTeam/pyamplicol/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-0BSD-blue.svg" alt="License: 0BSD"></a>
</p>

# Fast tree-level and one-loop matrix elements

pyAmpliCol is a matrix-element generator with a Rust runtime. It turns a
scattering process of a built-in, UFO or JSON model into an artifact (the
generated process directory) that evaluates its tree-level, one-loop or
loop-induced matrix elements. You use it from the command line and Python, and
from C, C++, Fortran and Rust through the native SDK.

- **Trees** at leading, next-to-leading or full color, with helicity
  selection at run time (and color-flow selection at leading color).
- **One-loop corrections** (`[QCD]`, `[QCD QED]`): the virtual correction
  $$2\,\mathrm{Re}\,\langle \mathcal{M}^{(0)} \vert \mathcal{M}^{(1)} \rangle$$
  with its poles, split by squared coupling order, in the real on-shell or
  the complex-mass scheme.
- **Loop-induced processes** (`[noborn=QCD]`) such as `g g > h h`.
- **Shipped one-loop models**: `loop_sm` for QCD, `loop_qcd_qed_sm` and
  `loop_qcd_qed_sm_Gmu` for QCD and electroweak corrections.
- **[Spin and color correlations](user/correlations.md)**, accuracy
  estimates and a rescue in higher precision for one-loop values, and pole
  and Ward-identity checks.

## Try it

Install the package from PyPI, then generate a process once and evaluate it.
Without a momenta file, `evaluate` draws two flat phase-space points at
$$\sqrt{s} = 1$$ TeV.

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install pyamplicol

pyamplicol generate "g g > t t~" artifacts/tree --model built-in-sm \
  --color-accuracy full
pyamplicol evaluate artifacts/tree
```

```text
| point |         matrix element |
|     0 | +1.256317208040510e+00 |
|     1 | +1.282739551477378e+00 |
```

The same process at one loop in QCD, on the shipped `loop_sm` model. The
restriction `no_widths` sets every width to zero, which the default real
on-shell mass scheme needs for a top quark in the Born:

```sh
pyamplicol generate "g g > t t~ [QCD]" artifacts/loop --model loop_sm \
  --restriction no_widths
pyamplicol evaluate artifacts/loop
```

```text
| point | virtual squared order | finite [0]          | single pole [-1]     | ...
| 0     | QCD^6                 | +0.5328865751873291 | -0.25843080806497853 | ...
| 1     | QCD^6                 | +0.5397029038756515 | -0.2663560099297908  | ...
```

Both are summed over helicities and colors, averaged over those of the
incoming particles, with the couplings included; the one-loop values are at
$$\mu_R^2 = s$$. A tree-level request is generated at leading color unless it
asks otherwise, as `--color-accuracy full` does here ([Color](user/color.md)).

## Where to go next

| You want to | Start with |
|---|---|
| install pyAmpliCol and check the installation | [Installation](user/installation.md) |
| learn the workflow, coming from MadGraph | [Quick start: tree level](user/quick-start.md), then [Quick start: one loop](user/one-loop-quick-start.md) |
| run a shipped example card or script | [Examples](user/examples-gallery.md) |
| choose a model, a process, a color accuracy or an execution mode | [Guides](user/guides.md) |
| compute one-loop QCD or QCD+QED corrections, coming from MadLoop | [One-loop QCD with loop_sm](user/loop-sm-and-madloop.md), [One-loop QCD+QED (electroweak)](user/electroweak-and-madloop.md) |
| understand and control one-loop values | [One-loop matrix elements](user/one-loop.md) |
| call pyAmpliCol from Python, C, C++, Fortran, Rust or MadSpace | [Interfaces](user/interfaces.md) |
| look up a run-card field, an option or a refusal | [Reference](reference/index.md) |
| measure the speed on your machine, or find the benchmark records | [Profiling](user/profiling-and-benchmarking.md), [Benchmark reports](https://github.com/MadGraphTeam/pyamplicol/blob/main/docs/performance_reports/README.md) (upstream repository) |
| fix an error | [Troubleshooting](user/troubleshooting.md) |
| contribute to pyAmpliCol | [Development](development/README.md) |

This site describes the `main` branch. The [release notes](user/release-notes.md)
say what each published version contains and what to do when you upgrade.

The tree-level method is described in *pyAmpliCol: fast tree-level matrix
elements*, [arXiv:2610.10729](https://arxiv.org/abs/2610.10729); a paper on
the one-loop extension is forthcoming. pyAmpliCol is distributed under the
[0BSD license](https://github.com/MadGraphTeam/pyamplicol/blob/main/LICENSE);
[About](user/about.md) describes how it works and what it builds on.
