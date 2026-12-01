---
title: "One-loop QCD+QED (electroweak)"
parent: One-loop matrix elements
nav_order: 3
description: "Run one-loop QCD and electroweak corrections on the shipped loop_qcd_qed_sm and loop_qcd_qed_sm_Gmu models, with the MadLoop syntax mapped, recipes, and the limits of the models."
---
<!-- SPDX-License-Identifier: 0BSD -->
# One-loop QCD+QED (electroweak)

pyAmpliCol ships H.-S. Shao's two NLO UFO models with QCD and QED
counterterms ([arXiv:1804.10017](https://arxiv.org/abs/1804.10017)), as
[UFOmodeldb](https://github.com/mg5amcnlo/UFOmodeldb) publishes them, with all
their restriction cards and a patch that fixes four defects:

- `loop_qcd_qed_sm`, in the $$\alpha(m_Z)$$ input scheme;
- `loop_qcd_qed_sm_Gmu`, in the $$G_\mu$$ input scheme.

Electroweak (`QED`) and joint (`QCD`, `QED`) corrections run on them with no
`[loop.model]` table. This page gives the recipe, the conventions and limits
of the models, and MadLoop's syntax mapped to pyAmpliCol's. What the patch
changes is recorded in
[Model asset provenance](../development/MODEL_ASSET_PROVENANCE.md).

## A first request

Save this card as `dy.toml`:

```toml
action = "generate"

[model]
source = "loop_qcd_qed_sm_Gmu"  # the shipped model; a path of that name wins

[process]
entries = [{ expression = "u u~ > e- e+", name = "dy" }]
loop_coupling_orders = ["QCD", "QED"]  # MadGraph: [virt=QCD QED]
coupling_order_policy = "minimal"

[loop.preparation]
fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }

[generation]
output = "artifacts/dy"
```

```sh
pyamplicol dy.toml
pyamplicol evaluate artifacts/dy
```

```text
| point | virtual squared order | finite [0]             | ...
| 0     | QCD^2, QED^4          | +0.0002219910676734644 | ...
| 0     | QED^6                 | -0.0003489918644132974 | ...
...
| virtual squared order | Born x loop orders       |
| QCD^2, QED^4          | (QED^2) x (QCD^2, QED^2) |
| QED^6                 | (QED^2) x (QED^4)        |
```

The QCD correction and the electroweak correction of the Born are separate
sectors, never summed. The generation takes several minutes and several
gigabytes of memory.

What comes with the models:

- **Scheme declaration.** QCD and QED corrections, complete UV and $$R_2$$
  counterterms, 't Hooft-Veltman, on-shell electroweak renormalization in the
  model's input scheme, real on-shell masses. It applies to the shipped copies,
  the copies MadGraph downloads, and every restriction of them. A modified
  copy (a massive muon, edited parameters) needs its own `[loop.model]`.
- **Gauge.** The Born, the loops and the counterterms of an electroweak
  request are in 't Hooft-Feynman gauge, with explicit Goldstone bosons and
  ghosts.
- **Color.** Full color, as in MadLoop. Leading and next-to-leading color are
  not available for QED and joint corrections, nor for any request on these
  models (`lc-electroweak-corrections`).
- **A repaired particle.** The models' object library drops the Goldstone flag
  of $$G^-$$; model preparation restores it and records the repair.
- **Tree level.** The same models serve tree-level requests, so the Born and
  the real emission come from one UFO.

`pyamplicol self-test` evaluates an electroweak virtual
(`e- e+ > e- e+ [virt=QED]` on `loop_qcd_qed_sm`) from a shipped artifact and
compares it with MadLoop.

## Conventions to know

**Widths.** An electroweak request refuses every width in its tree currents
(`electroweak-width`). Fix the widths with `fixed_parameters`, not with the
models' `no_widths` restriction, which also changes the top and Higgs masses
(and the top Yukawa coupling on `loop_qcd_qed_sm`).

**Unstable external particles.** Masses are real and on-shell. With every
width zero, an external particle that can decay at its own mass (a top quark
above $$m_W + m_b$$) is treated as stable, and the absorptive part of its
self-energy is left unrenormalized, as in MadLoop, Recola and OpenLoops in
this scheme. The Born-virtual interference does not depend on it. Complex
outputs do: the imaginary parts of directed color correlations and of
off-diagonal spin correlations carry it. The Ward identity of an external
gluon or photon then has a physical violation in its finite part, and
`pyamplicol check` fails that row with a hint; run the check on a spectrum
where the particle is stable
([Check a one-loop request](one-loop.md#check-a-one-loop-request)).

**`[QCD]` alone.** A `["QCD"]` request computes the loops of the QCD loop
particles only. Where the Born joins its quark lines in more than one way,
that is not the complete order-$$\alpha_s$$ correction; the notice names the
request of the complete one
([What a [QCD] request contains](one-loop.md#what-a-qcd-request-contains)).

**Counterterm logarithms.** These models write their counterterm logarithms
of masses with `reglog`. A request whose counterterms read a mass that is
adjustable and zero on the card is refused (`counterterm-parameter-branch`):
fix the mass to zero in `fixed_parameters`
([Parameters that select a counterterm's form](one-loop.md#parameters-that-select-a-counterterms-form)).

**Accuracy.** Ask for stability checks at strongly forward points and in
strongly boosted frames ([Numerical stability](one-loop-stability.md)).

## Limits of the models

**Tau mass.** The electroweak counterterms of both models omit the tau mass.
With a massive tau (the `ckm` restriction has $$m_\tau = 1.777$$ GeV) the
single pole of, for example, `u d~ > e+ ve` keeps a residual

$$
\frac{m_\tau^2}{2 s_w^2 (s - m_W^2)} \, \frac{\alpha}{2\pi} \, \lvert \mathcal{M}^{(0)} \rvert^2 ,
$$

as in MadLoop. Fix `MTA` and `ymtau` to zero to remove it.

**Complex-mass scheme with a massive b quark.** The models' author states that
their electroweak counterterms are not valid with a massive b quark in the
complex-mass scheme, and a comparison with Recola agrees: the finite part of
`u d~ > t b~` was off by tens of percent. pyAmpliCol therefore refuses a
complex-mass request on these models whose own counterterms bind an
electroweak counterterm parameter at a nonzero b mass
(`cms-five-flavour-massive-b`). The dry run and generation decide it:

- refused: the electroweak corrections of `u d~ > t b~`, `u u~ > e+ e-`,
  `u u~ > t t~` or `g g > b b~` with a massive b;
- served: the strong corrections; the strong correction of an electroweak
  Born (`u d~ > t b~` with `[QCD, QED]` and
  `squared_coupling_orders = ["QCD^2==2", "QED^2==4"]`); requests that no
  electroweak counterterm enters (`g g > g g` with `[QCD, QED]`); every request
  with a massless b, as on the default cards.

The alternatives are the real on-shell scheme (validated with a massive b), a
massless b (`MB = "0"`), or the strong correction alone. The decision is made
from the model's executed declarations, so it covers the shipped models, the
UFOmodeldb copies, the MadGraph downloads and complex-mass models made from
them.

**Photon-only QED.** The electroweak counterterms of these models are not
split by loop particle, so a veto of a loop particle of a requested correction
(the Z, W and Higgs bosons, to keep photon loops only) is refused
(`veto-unlabelled-counterterms`). Full electroweak corrections are served.

**Other copies.** UFOmodeldb's own copies and MadGraph's downloads take the
same declaration and reproduce MadLoop on them. An unpatched $$G_\mu$$ copy
keeps the defects the patch fixes (with a massive b, or on the `ckm`
restriction). The raw $$G_\mu$$ download is a Python 2 UFO and is refused
(`ufo-python2`); use the shipped model.

## MadLoop process syntax

| MadLoop | pyAmpliCol |
|---|---|
| `import model loop_qcd_qed_sm_Gmu-a0` | `[model] source = "loop_qcd_qed_sm_Gmu"`, `restriction = "a0"` |
| `[virt=QCD QED]`, `[QCD QED]`, `[virt=QED]` | `process.loop_coupling_orders = ["QCD", "QED"]`, `["QED"]` |
| `QED=2` (Born amplitude order) | `process.max_coupling_orders = { QED = 2 }` |
| `QCD^2==4`, `QED^2<=4` (squared orders) | `process.squared_coupling_orders = ["QCD^2==4"]` |
| `/ x` | `generation.particle_veto = ["x"]`, in the model's spelling (`Z`, `W+`, `H`, `A`) |
| `set complex_mass_scheme True` | `[loop.model.scheme] mass_scheme = "complex-mass"` |
| `!a!` (a tagged photon) | `[loop] external_photons` |
| `p p > e+ e-` | the same expression; see [Multiparticle requests](#multiparticle-requests) |

The annotations may be written in the expression, as on a MadGraph line;
decay chains, `$`, `@N` and `[real=...]` are refused (`madloop-syntax`).

MadLoop's default selection of orders, for a process with Born amplitudes of
several orders, drops the squared order of highest power in $$\alpha$$ unless
the squared orders are given. pyAmpliCol returns every squared order within
the request's limits, so compare sector by sector.

Photons are tagged per leg
([External photons](one-loop.md#external-photons-alpha0-per-leg)):

| MadGraph | pyAmpliCol |
|---|---|
| `generate a a > e+ e- [QED]` | `external_photons = "none"` (the default also leaves initial photons untagged) |
| `generate !a! !a! > e+ e- [QED]` | `external_photons = "all"` |
| `generate u u~ > !a! g [QCD QED]` | the default `"final"` |
| `generate a u > !a! u [QCD QED]` | the default `"final"`, or `[3]` |

## Recipes

| Need | Recipe |
|---|---|
| widths zero (real on-shell) | `fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }` |
| the parameters of a MadLoop run | the defaults are the model's `restrict_default.dat` (on `loop_qcd_qed_sm_Gmu`: $$m_t = 173.3$$ GeV, also in the Yukawa coupling); fix every parameter your `param_card.dat` sets differently, for example `MT = "173", ymt = "173"` |
| tagged external photons ($$\alpha(0)$$) | `loop_qcd_qed_sm_Gmu` with `restriction = "a0"`; `loop_qcd_qed_sm` has no $$\alpha(0)$$ input and refuses them (`external-photon-scheme`), as MadGraph does; untagged photons run on both |
| massive b quark | `restriction = "with_b_mass"`; `with_b_mass_no_widths` (`loop_qcd_qed_sm`) and `with_b_mass_no_width` (`loop_qcd_qed_sm_Gmu`) set the widths too. All of them also set $$m_t = 174.3$$ GeV and $$m_H = 120$$ GeV. Complex-mass scheme only as above |
| non-diagonal CKM | `restriction = "ckm"` |
| resonant W, Z, H, t | `[loop.model.scheme] mass_scheme = "complex-mass"`, without fixing the widths of particles that propagate; external particles need a zero width (`[loop] external_widths = "zero"`) |

## Multiparticle requests

A request with a multiparticle label generates the processes that have a Born
amplitude within the coupling-order limits. A member without one
(`g g > e+ e-` in `p p > e+ e-`) is loop-induced, and by default
(`process.loop_induced = "auto"`) it is skipped, with a record (key
`loop-induced`) in the dry run and in the artifact. The stored members then
sum to MadLoop's Born-virtual interference. `process.loop_induced = "include"`
also serves the loop-induced members, as $$\lvert \mathcal{M}^{(1)} \rvert^2$$
next to the others, each its own contribution, never summed. `p` and `j` are
the model's massless quarks and the gluon; add the photon with
`process.multiparticles`.

## Refusals

A request outside what is served fails with a typed error: the message starts
with a key, names the rule and the remedy, and the exception carries the key
in `key`. On these models you meet mostly these:

| Key | Cause | Remedy |
|---|---|---|
| `electroweak-width` | a width in a tree current of an electroweak request | fix it to zero in `fixed_parameters`, or the complex-mass scheme |
| `external-photon-scheme` | tagged photons on a model without the $$\alpha(0)$$ convention | `loop_qcd_qed_sm_Gmu` with `restriction = "a0"`, or `external_photons = "none"` |
| `lc-electroweak-corrections` | leading or next-to-leading color on these models | full color |
| `cms-five-flavour-massive-b` | complex-mass scheme, electroweak counterterms and a massive b | see the limits above |
| `veto-unlabelled-counterterms` | a veto of a loop particle of a requested correction | the complete correction |

`pyamplicol generate --dry-run --json` lists every key the request can meet,
with its remedy, under `estimated_coverage`. Every key is on
[Refusals and errors](../reference/refusals-and-errors.md).

## See also

- [One-loop matrix elements](one-loop.md): what a one-loop request returns,
  the complex-mass scheme and external photons.
- [One-loop QCD with loop_sm](loop-sm-and-madloop.md): the QCD model.
- [Numerical stability](one-loop-stability.md): accuracy of the values.
- [Model asset provenance](../development/MODEL_ASSET_PROVENANCE.md): the
  origin of the model files and the patch.
