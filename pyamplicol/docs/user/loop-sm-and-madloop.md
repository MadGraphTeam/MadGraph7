---
title: One-loop QCD with loop_sm
parent: One-loop matrix elements
nav_order: 2
description: "Run one-loop QCD corrections and loop-induced processes on the shipped loop_sm model, with the MadLoop syntax mapped and the restriction cards to use."
---
<!-- SPDX-License-Identifier: 0BSD -->
# One-loop QCD with loop_sm

pyAmpliCol ships MadGraph's one-loop Standard Model `loop_sm` with all its
restriction cards, unmodified. A one-loop QCD request runs on it with no
`[loop.model]` table and no color setting. This page gives the recipe, maps
MadLoop's syntax to pyAmpliCol's, and lists the restriction cards for the
usual flavor schemes.

## A first request

Save this card as `dy_jet.toml`:

```toml
action = "generate"

[model]
source = "loop_sm"              # the shipped model; a path of that name wins
restriction = "no_b_mass"       # MadGraph: import model loop_sm-no_b_mass

[process]
entries = [{ expression = "u u~ > e- e+ g", name = "dy_jet" }]
loop_coupling_orders = ["QCD"]  # MadGraph: [virt=QCD]

[loop.preparation]
fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }

[generation]
output = "artifacts/dy_jet"
```

```sh
pyamplicol dy_jet.toml
pyamplicol evaluate artifacts/dy_jet
```

The widths are fixed to zero because the default mass scheme is real on-shell
([Widths and the mass scheme](one-loop.md#widths-and-the-mass-scheme)).

What comes with the model:

- **Scheme declaration.** A UFO model states its counterterms but not their
  scheme. pyAmpliCol ships `loop_sm`'s declaration: QCD corrections, complete
  UV and $$R_2$$ counterterms, 't Hooft-Veltman, four-dimensional external
  states and $$\gamma_5$$, mass-dependent decoupling of heavy quarks, real
  on-shell masses. These are MadLoop's conventions. The declaration applies to
  the shipped copy, to MadGraph's own `models/loop_sm` and to every
  restriction of either; an explicit `[loop.model]` wins. The dry run shows
  which declaration is used.
- **Color.** A one-loop request is full color by default, as in MadLoop.
  Leading and next-to-leading color (`color.accuracy = "lc"` or `"nlc"`) work
  on `loop_sm` with no further setting: pyAmpliCol ships the $$N_c$$
  dependence of its counterterms.
- **A repaired vertex.** `loop_sm` declares its four-$$G^0$$ vertex with a
  three-slot tensor. Model preparation replaces it by the model's four-slot
  tensor of the same value and records the repair; any other mismatch of
  tensor slots is refused (`lorentz-slot-arity`).

`pyamplicol self-test` generates and evaluates a one-loop virtual on the
shipped `loop_sm` (`u u~ > e- e+ / Z [virt=QCD]` on `loop_sm-no_b_mass`) and
compares it with MadLoop.

Before you use a value:

- A `[QCD]` request is not the complete order-$$\alpha_s$$ correction where
  the Born joins its quark lines in more than one way (`u d > u d h`,
  `u s > d c g`); a notice says so
  ([What a [QCD] request contains](one-loop.md#what-a-qcd-request-contains)).
- An evaluation without stability checks makes no statement about its
  accuracy ([Numerical stability](one-loop-stability.md)).
- Artifacts of earlier builds are refused at load: generate them again.

## MadLoop process syntax

| MadLoop | pyAmpliCol |
|---|---|
| `import model loop_sm-no_b_mass` | `[model] source = "loop_sm"`, `restriction = "no_b_mass"` |
| `generate u u~ > d d~ g [virt=QCD]` | `expression = "u u~ > d d~ g"`, `process.loop_coupling_orders = ["QCD"]` |
| `[noborn=QCD]` | `process.loop_induced = "only"`; the default `"auto"` serves a request without a Born as loop-induced anyway |
| `QED=2` (Born order) | `process.max_coupling_orders = { QED = 2 }` |
| `QCD^2==4` (squared order) | `process.squared_coupling_orders = ["QCD^2==4"]`; without it every squared order is a separate result |
| `/ z` | `/ Z` in the expression, or `generation.particle_veto = ["Z"]`, in the model's spelling |
| `p p > t t~` | the same: one artifact entry per subprocess |
| `set complex_mass_scheme True` | `[loop.model.scheme] mass_scheme = "complex-mass"`, with `WW = "0"` fixed ([Complex-mass scheme](one-loop.md#complex-mass-scheme)) |
| `t > b w+ [virt=QCD]` | the same expression, with the top width fixed: `fixed_parameters = { WT = "0" }` |
| `$ x`, `$$ x`, decay chains, `@N`, `[real=QCD]` | refused (`madloop-syntax`) |

The annotations `[virt=QCD]` (or `[QCD]`), `[noborn=QCD]`, `QED=2`, `QCD^2==4`
and `/ Z` may be written in the expression, as on a MadGraph line; they set
the run-card fields above, and a coupling-order constraint also sets
`process.coupling_order_policy = "explicit"` ([Processes](processes.md)).

A multiparticle request generates one entry per subprocess, each equal to its
own single-process generation. `p` and `j` are the model's massless quarks and
the gluon: on `no_widths` the b quark is massive and not in them, on
`no_b_mass` it is.

```sh
pyamplicol generate "p p > t t~ [QCD]" artifacts/pp_ttx --model loop_sm \
  --restriction no_widths
```

Load one subprocess by its expression. The artifact records `loop_sm`'s
spelling (`G G > t t~`), and any letter case selects it:

```python
from pyamplicol import Runtime

top_pair = Runtime.load("artifacts/pp_ttx", process="g g > t t~")
print(top_pair.physics.process)
# G G > t t~
```

`loop_sm`'s W mass is derived from other parameters, so in the complex-mass
scheme its width must be fixed to zero (`cms-internal-mass`).

## Restriction recipes

| Flavor scheme | Recipe |
|---|---|
| four flavors, with tops (massive b) | `restriction = "no_widths"`: every width zero, $$m_b = 4.7$$ GeV |
| five flavors (massless b) | `restriction = "no_b_mass"`, with `fixed_parameters = { WT = "0" }` whenever a top propagates in a tree current |
| five flavors with a b and a t on one fermion line (`u d~ > t b~`, `g b > t w-`, `b b~ > w+ w-`) | as above; the default restriction with `{ MB = "0", ymb = "0", WT = "0" }` gives the same virtual |
| massive charm | `restriction = "c_mass"` |
| non-diagonal CKM | `restriction = "zeromass_ckm"` or `"ckm"` |

The other restrictions (`default`, `no_masses`, `no_tau_mass`,
`lepton_masses`) load the same way. A W boson that joins a massive and a
massless quark (the top and a massless b, or quarks of different masses
through the CKM matrix) is served at tree level and at one loop.

In the default real on-shell scheme, a colored particle with a width in a
tree current is refused with `coloured-width`: the top at every restriction
except `no_widths`. The message names the remedies: fix the width to zero,
take `no_widths`, or take the complex-mass scheme.

## Refusals

A request outside what is served fails with a typed error whose message
starts with a key and names the remedy. On `loop_sm` you meet mostly these:

| Key | Cause | Remedy |
|---|---|---|
| `coloured-width` | a colored particle with a width in a tree current | `fixed_parameters = { WT = "0" }`, `no_widths`, or the complex-mass scheme |
| `counterterm-parameter-branch` | a quark mass that is zero on the card, at run time or at a point, where the counterterms took it nonzero | fix it at generation, `fixed_parameters = { MB = "0", MC = "0" }` ([Parameters that select a counterterm's form](one-loop.md#parameters-that-select-a-counterterms-form)) |
| `madloop-syntax` | MadGraph syntax that is not served | write the request without it |

`pyamplicol generate --dry-run --json` lists every key the request can meet,
under `estimated_coverage`. Every key with its remedy is on
[Refusals and errors](../reference/refusals-and-errors.md).

## See also

- [One-loop matrix elements](one-loop.md): what a one-loop request returns.
- [One-loop QCD+QED (electroweak)](electroweak-and-madloop.md): the shipped
  models with electroweak corrections.
- [Quick start: one loop](one-loop-quick-start.md): a first one-loop process
  on `loop_sm`.
- The origin of the shipped model files is recorded in
  [Model asset provenance](../development/MODEL_ASSET_PROVENANCE.md).
