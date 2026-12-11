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
`[loop.model]` table. This page gives the recipe, what the models bring, the
recipes for MadLoop runs and the limits of the models; the MadLoop syntax in
general is on [One-loop matrix elements](one-loop.md#madloop-process-syntax).
What the patch changes is recorded in
[Model asset provenance](../development/MODEL_ASSET_PROVENANCE.md), with three
more corrections of the shipped copies:

- **Charm-down Goldstone parameters.** The two axial charm-down Goldstone
  parameters (`AxialGpUx2D1`, `AxialGmDx1U2`) take the CKM element
  $$V_{cd}$$, not $$V_{ud}$$. They enter only the $$R_2$$ counterterms of the
  $$c\,d\,G^\pm$$ and $$g g G^- G^+$$ vertices; the tree-level couplings
  were always right. No value changes on any of the models' restriction
  cards, which all have massless charm and down quarks.
- **Quark-Goldstone counterterms.** Some counterterms of the vertices of a
  quark pair and a charged Goldstone were missing or wrong, so that a process
  and its CP conjugate differed. The QCD counterterms of
  $$\bar t\, d\, G^+$$ and $$\bar c\, d\, G^+$$ were missing, that of
  $$\bar b\, u\, G^-$$ sat on the wrong chirality, and the electroweak
  counterterms of $$\bar t\, d\, G^+$$ and $$\bar t\, s\, G^+$$ lacked the
  top-mass counterterm. The QCD counterterm of the Higgs vertex
  $$\bar c\, c\, H$$ was missing too. The Goldstone vertices need a
  non-diagonal CKM matrix, so of the restriction cards only `ckm` is
  affected, as is the model without a restriction card
  (`restriction = "none"`), and only in electroweak and joint requests
  (`["QED"]`, `["QCD", "QED"]`). The $$\bar c\, c\, H$$ counterterm needs a
  massive charm, which only the model without a restriction card has; there
  it also changes QCD requests (`["QCD"]`) wherever the charm Yukawa enters
  (the finite part of `c c~ > h` by about 20 %). On `ckm`, with
  `["QCD", "QED"]`, the finite part of the squared order `QCD^2, QED^4`
  changes by about 20 % for `d b~ > t t~` and by 0.7 % for `u~ b > w- h`;
  with `["QED"]`, that of `QED^6` drops by about half for `b d~ > t t~`
  (all three on the published cards' Yukawa masses). After the fix MadLoop
  gives `d~ b > t~ t` and `u~ b > w- h` the QCD poles of their CP
  conjugates, and pyAmpliCol serves each of these processes in every order
  of its legs.
- **Yukawa masses on the cards.** The `ckm` cards of both models and the
  `no_widths` card of `loop_qcd_qed_sm` set the top and bottom Yukawa masses
  to the pole masses ($$m_t$$, $$m_b$$), as every other card does
  ([Yukawa masses](#limits-and-refusals)); the published cards have a top
  Yukawa mass of 164.5 GeV or a bottom Yukawa mass of 4.2 GeV there. Values
  change on these three cards wherever a top or bottom Yukawa coupling
  enters: processes with a Higgs or Goldstone boson coupled to these quarks,
  and most electroweak corrections, whose loops contain such couplings.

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

## What the models bring

- **Scheme declaration.** QCD and QED corrections, complete UV and $$R_2$$
  counterterms, 't Hooft-Veltman, on-shell electroweak renormalization in the
  model's input scheme, real on-shell masses. It applies to the shipped
  copies, to UFOmodeldb's copies, to the copies of MadGraph's model database
  once MadGraph has imported them, and to every restriction of them; those
  copies reproduce MadLoop. The $$G_\mu$$ model as the database serves it is
  Python 2 code, which MadGraph converts when it imports it and pyAmpliCol
  refuses as it is (`ufo-python2`): use the shipped model or MadGraph's
  imported copy. An unpatched $$G_\mu$$ copy keeps the defects the patch fixes
  (with a massive b, or on the `ckm` restriction). Every copy other than the
  shipped one keeps $$V_{ud}$$ in the two axial charm-down Goldstone
  parameters (the $$R_2$$ counterterms of the $$c\,d\,G^\pm$$ and
  $$g g G^- G^+$$ vertices), which matters only with a massive charm or down
  quark, and keeps the quark-Goldstone counterterm defects above, which
  matter on the `ckm` restriction. There pyAmpliCol refuses the requests
  that would read a missing counterterm through its partner
  (`conjugate-vertex`), and serves the others with the copy's own values. A modified copy (a massive
  muon, edited parameters) needs its own `[loop.model]`.
- **Gauge.** The Born, the loops and the counterterms of an electroweak
  request are in 't Hooft-Feynman gauge, with explicit Goldstone bosons and
  ghosts.
- **Color.** Full color, as in MadLoop: every request on these models, QCD,
  QED or joint, is full color only (`lc-electroweak-corrections`).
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

**Counterterm logarithms.** These models write their counterterm logarithms
of masses with `reglog`. A request whose counterterms read a mass that is
adjustable and zero on the card is refused (`counterterm-parameter-branch`):
fix the mass to zero in `fixed_parameters`
([Parameters that select a counterterm's form](one-loop.md#parameters-that-select-a-counterterms-form)).

## Recipes

| Need | Recipe |
|---|---|
| widths zero (real on-shell) | `fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }` |
| the parameters of a MadLoop run | the defaults are the model's `restrict_default.dat` (on `loop_qcd_qed_sm_Gmu`: $$m_t = 173.3$$ GeV, also in the Yukawa coupling). Set every parameter your `param_card.dat` sets differently at run time, `model_parameters={"MT": 173, "ymt": 173}` or `--model-parameters`; put it in `fixed_parameters` only to make it a constant of the artifact |
| tagged external photons ($$\alpha(0)$$) | `loop_qcd_qed_sm_Gmu` with `restriction = "a0"` (MadGraph: `import model loop_qcd_qed_sm_Gmu-a0`); `loop_qcd_qed_sm` has no $$\alpha(0)$$ input and refuses them (`external-photon-scheme`), as MadGraph does; untagged photons run on both |
| massive b quark | `restriction = "with_b_mass"`; `with_b_mass_no_widths` (`loop_qcd_qed_sm`) and `with_b_mass_no_width` (`loop_qcd_qed_sm_Gmu`) set the widths too. All of them also set $$m_t = 174.3$$ GeV and $$m_H = 120$$ GeV. The complex-mass scheme is limited with a massive b ([Limits and refusals](#limits-and-refusals)) |
| non-diagonal CKM | `restriction = "ckm"`; for electroweak corrections, see [Limits and refusals](#limits-and-refusals) |
| resonant W, Z, H, t | `[loop.model.scheme] mass_scheme = "complex-mass"`, without fixing the widths of particles that propagate; external particles need a zero width (`[loop] external_widths = "zero"`) |

### Tagged photons

Photons are tagged per leg
([External photons](one-loop.md#external-photons-alpha0-per-leg)):

| MadGraph | pyAmpliCol |
|---|---|
| `generate a a > e+ e- [QED]` | `external_photons = "none"` (the default also leaves initial photons untagged) |
| `generate !a! !a! > e+ e- [QED]` | `external_photons = "all"` |
| `generate u u~ > !a! g [QCD QED]` | the default `"final"` |
| `generate a u > !a! u [QCD QED]` | the default `"final"`, or `[3]` |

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

## Limits and refusals

**Tau mass.** The electroweak counterterms of both models omit the tau mass.
With a massive tau (the `ckm` restriction has $$m_\tau = 1.777$$ GeV) the
single pole of, for example, `u d~ > e+ ve` keeps a residual

$$
\frac{m_\tau^2}{2 \sin^2\theta_W \, (s - m_W^2)} \, \frac{\alpha}{2\pi} \, \lvert \mathcal{M}^{(0)} \rvert^2 ,
$$

as in MadLoop. Fix `MTA` and `ymtau` to zero to remove it.

**Yukawa masses.** The electroweak counterterms of both models are written
with the pole masses, and in 't Hooft-Feynman gauge the Goldstone couplings
need the Yukawa coupling $$y_f = \sqrt{2}\, m_f / v$$. An electroweak
correction therefore needs each Yukawa mass equal to its pole mass: every
shipped restriction card sets them equal. When you change a mass at run
time, change its Yukawa mass with it (`MT` with `ymt`, `MB` with `ymb`).
Otherwise the Born of an electroweak request is gauge dependent and its UV
poles do not cancel, as in MadLoop.

**CKM matrix in electroweak corrections.** Both models renormalise the CKM
matrix as the identity: they have no CKM counterterm and no counterterms
that change quark flavour. With a non-diagonal CKM matrix, that is on the
`ckm` restriction and without a restriction card (`restriction = "none"`),
an electroweak correction of a process whose Born carries $$V_{ub}$$,
$$V_{cb}$$, $$V_{td}$$ or $$V_{ts}$$ is therefore not reliable. Its UV single
pole does not cancel, and is off by a few $$10^{-3}$$ of the Born (measured
on `ckm`: `u~ b > w- h`: $$-3.4 \times 10^{-3}$$; `d b~ > t t~`:
$$+2.9 \times 10^{-3}$$), and its finite part is unreliable as well. MadLoop
gives the same values, and its own pole check fails the same way. A process
whose Born carries only $$V_{ud}$$, $$V_{us}$$, $$V_{cs}$$, $$V_{cd}$$ or
$$V_{tb}$$ keeps a smaller residual from the same missing counterterms,
which grows with the top Yukawa coupling squared (the top mass squared
while `ymt` = `MT`): below $$3 \times 10^{-8}$$ of the
Born for `u~ d > w- h`, `u~ s > w- h` and `ve e+ > t b~`, but
$$1.2 \times 10^{-6}$$ for `s d~ > u u~` (on `ckm`). In a joint request
(`["QCD", "QED"]`) the electroweak loops also enter the order-$$\alpha_s$$
sector of these processes, which is then affected too (`s d~ > u u~`:
$$2.3 \times 10^{-5}$$ of the Born). QCD corrections alone (`["QCD"]`) are
not affected. Every restriction card other than `ckm` has a diagonal CKM
matrix.

**Light-quark masses.** Without a restriction card (`restriction = "none"`),
whose default parameters give the u, d, s and c quarks masses, the models
have no QCD mass or Yukawa counterterm for a massive u, d or s quark, treat
the c quark as massless in their QCD counterterms (no mass counterterm, no
R2 mass term), and have no electroweak mass counterterm for u, d, s or c, so
UV poles proportional to these masses do not cancel. QCD corrections with a
massive charm line (`g g > c c~`, or `s s~ > w+ w-` through its internal
charm) fail their pole check there. Every restriction card sets these masses
to zero.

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

A `["QCD"]` request alone is not the complete order-$$\alpha_s$$ correction
where the Born joins its quark lines in more than one way
([What a [QCD] request contains](one-loop.md#what-a-qcd-request-contains)).

The keys you meet most on these models:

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
