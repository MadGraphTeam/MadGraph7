---
title: "One-loop QCD on loop_sm"
nav_order: 6
parent: "Configuration"
---
<!-- SPDX-License-Identifier: 0BSD -->

# One-loop QCD on loop_sm, coming from MadLoop

pyAmpliCol ships MG5_aMC 3.7.0's one-loop model `loop_sm` with all its
restriction cards, unmodified (file by file, see
`src/pyamplicol/assets/models/PROVENANCE.toml`; MG5_aMC's licence is in
`licenses/MadGraph5_aMCatNLO.txt`). A one-loop QCD request runs on it out of
the box:

```toml
action = "generate"

[model]
source = "loop_sm"              # the shipped model; a path of that name wins
restriction = "no_b_mass"       # MG5_aMC: import model loop_sm-no_b_mass

[process]
entries = [{ expression = "u u~ > e- e+ g", name = "dy_jet" }]
loop_coupling_orders = ["QCD"]  # MG5_aMC: [virt=QCD]

[loop.preparation]
fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }

[generation]
output = "artifacts/dy_jet"
```

No `[loop.model]` section and no colour setting are needed:

- **Scheme declaration.** A UFO loop model states its counterterms but not
  their scheme. pyAmpliCol ships loop_sm's declaration (QCD corrections,
  complete UV and R2 counterterms, 't Hooft-Veltman, four-dimensional
  external states and gamma5, mass-dependent decoupling, real on-shell
  masses: MadLoop's conventions) for the exact source it was written for: it
  applies to a model whose UFO declarations have the recorded digest, which
  the shipped copy, MG5_aMC's own `models/loop_sm` directory and every
  restriction of either share. An explicit `[loop.model]` always wins. The dry
  run shows the declaration used (`estimated_coverage.model_declaration`).
- **Colour.** A one-loop request without `color.accuracy` is full colour, as
  MadLoop. Leading and next-to-leading colour are opt-in
  (`color.accuracy = "lc"` or `"nlc"`). They need the formal-N_c colour
  declaration of the counterterms, which pyAmpliCol ships for loop_sm: the
  N_c dependence of every counterterm vertex and external-field factor
  (C_A, C_F, T_F, N_col), keyed per vertex by structure, so the shipped
  copy, MG5_aMC's directory and every restriction of either take it with no
  setting. It is tied to loop_sm's shipped scheme: a `[loop.model]` stating
  another scheme, or another model, needs its own declaration. A model's own
  declaration wins; a request reaching a vertex no
  declaration covers is refused (`colour-declaration-coverage`). Tree
  requests keep the leading-colour default.
- **Source repair.** loop_sm declares its four-G0 vertex `V_1001` with the
  three-slot constant tensor `SSS1`; the same constant with four slots,
  `SSSS1`, is in the model. Model preparation moves such references by
  structure (a constant scalar tensor, the model's unique tensor of the
  vertex's spin slots and the same exact value) and records each repair
  (`pyamplicol_source_repairs` in the published compiled model, and
  `source_compatibility_diagnostics` in the dry run). Any other slot mismatch
  is refused, typed (`lorentz-slot-arity`), when a request reaches the vertex.

`pyamplicol self-test` generates and evaluates a one-loop virtual on the
shipped loop_sm (`u u~ > e- e+ / Z [virt=QCD]` on `loop_sm-no_b_mass`) and
compares it with MadLoop.

Vector-boson pairs with jets (`u u~ > w+ w- g`, `b b~ > w+ w- g`) agree with
MadLoop's quadruple-precision values to about 1e-12.

Three things to know before using a value:

- A `["QCD"]` request serves the loops of the model's QCD loop species
  (MadLoop's `[virt=QCD]`). Where the Born of a sector joins its quark lines in
  more than one way (`u d > u d h`, `u s > d c g`), that is not the complete
  order-alpha_s correction. Generation, the dry run, `check` and `inspect` print
  a notice there ([Configuration](configuration.md#what-a-qcd-request-contains)).
- An evaluation without stability checks makes no statement about its accuracy.
  Binary64 loses digits at strongly forward points and in strongly boosted
  frames ([Configuration](configuration.md#accuracy-of-a-binary64-evaluation)).
- Artifacts of earlier builds are refused at load: regenerate them
  ([Troubleshooting](troubleshooting.md#an-artifact-from-an-earlier-build-is-refused)).

## MadLoop process syntax

| MadLoop / MG5_aMC | pyAmpliCol |
| --- | --- |
| `import model loop_sm-no_b_mass` | `[model] source = "loop_sm"`, `restriction = "no_b_mass"` |
| `generate u u~ > d d~ g [virt=QCD]` | `expression = "u u~ > d d~ g"`, `process.loop_coupling_orders = ["QCD"]` |
| `QED=2` (Born order) | `process.max_coupling_orders = { QED = 2 }`; with `coupling_order_policy = "minimal"` the minimal Born orders are found |
| `QCD^2==4` (squared order) | `process.squared_coupling_orders = ["QCD^2==4"]` ([sector selection](configuration.md#squared-order-sector-selection)); without it every squared-order sector is a separate partial result: read it out (`result.for_order(...)`) |
| `/ z` | `/ Z` in the expression, or `generation.particle_veto = ["Z"]`: a veto takes the model's own spelling, case included (internal lines, loops and counterterms) |
| `p p > t t~` with a multiparticle label | the same expression: one artifact entry per subprocess (`p` and `j` are the model's massless quarks and gluon, so the b is in them on `no_b_mass`), each equal to its own single-process generation; load one with `Runtime.load(artifact, process="g g > t t~")` (the stable ID or the expression; the artifact records loop_sm's own spelling, `G G > t t~`, and any letter case selects it) |
| `set complex_mass_scheme True` | `[loop.model.scheme] mass_scheme = "complex-mass"` ([Configuration](configuration.md#complex-mass-scheme)); loop_sm's W mass is derived, so fix `WW = "0"` (`cms-internal-mass`) |
| `$ x`, `$$ x`, decay chains `a > b c, b > d e`, `@N` | not served (`madloop-syntax`) |
| `[noborn=QCD]` (loop-induced) | `process.loop_coupling_orders = ["QCD"]` with `process.loop_induced` (`"auto"`, the default, routes a process without a Born loop-induced; generated as \|A_loop\|^2 at full colour; [configuration](configuration.md#processes-and-multiparticles)) |
| `t > b w+ [virt=QCD]` (one-loop decay) | `expression = "t > b w+"`, `process.loop_coupling_orders = ["QCD"]`: averaged over the decaying particle's helicities and colours, its own width zero (`fixed_parameters = { WT = "0" }`), equal to MadLoop (`h > g g [noborn=QCD]` is routed loop-induced) |

The annotations `[virt=QCD]` (or `[QCD]`), `[noborn=QCD]`, `QED=2`, `QCD^2==4`
and `/ Z` may also be written in the process expression, as on an MG5_aMC line:
they are translated into the settings above, with two differences: `[noborn=QCD]`
sets `process.loop_induced = "only"`, and a coupling-order constraint sets
`process.coupling_order_policy = "explicit"`
([the table](command-line-interface.md#mg5_amc-process-syntax)).

## Restriction recipes

| Flavour scheme | Recipe |
| --- | --- |
| 4FS with tops (massive b) | `restriction = "no_widths"` (all widths zero, MB = ymb = 4.7) |
| 5FS (massless b) | `restriction = "no_b_mass"` with `[loop.preparation] fixed_parameters = { WT = "0" }` whenever a top propagates in a tree current |
| 5FS with a b and a t on one fermion line (`u d~ > t b~`, `u b > d t`, `g b > t w-`, `b b~ > w+ w-`) | `restriction = "no_b_mass"` with `fixed_parameters = { WT = "0" }` as above. The default restriction with `{ MB = "0", ymb = "0", WT = "0" }` gives the same virtual (binary64 to 1e-13, for example `g b > t w-`, `b b~ > w+ w-`, `u b > d t`, `t t~ > b b~` and `b b~ > w+ w- g`) |
| massive charm | `restriction = "c_mass"` |
| non-diagonal CKM | `restriction = "zeromass_ckm"` or `"ckm"` |

loop_sm's other restrictions (`default`, `no_masses`, `no_tau_mass`,
`lepton_masses`) load the same way. A W line that joins a massive and a
massless quark (the top and a massless b at `no_b_mass`, a massive and a
massless quark through the CKM matrix at `zeromass_ckm`, `ckm` and `c_mass`)
generates at one loop and at tree level: the W has a single chiral
projector, so the massless quark's current that passed the massive one is a
Weyl state again at its massless end. Only a vertex with both chiral
projections (left- and right-handed couplings) between a massive and a
massless fermion, which the shipped models do not have, is still refused at
tree level with `dirac-weyl-closure`. The default scheme is real on-shell: a
coloured particle with a width in a tree current (the top at every shipped
restriction but `no_widths`) is refused with `coloured-width`, whose message
names the remedies: the width fixed to zero, `no_widths`, or the
[complex-mass scheme](configuration.md#complex-mass-scheme).

## Refusals

Requests outside the served scope fail with a typed error whose message
starts with a listed key and names the remedy; `pyamplicol generate
--dry-run --json` lists every key under `estimated_coverage`
(`loop_configuration_refusals`, `loop_admission_refusals`,
`loop_internal_refusals`, `process_request_refusals`,
`native_export_refusals`). On loop_sm:

| Key | Request |
| --- | --- |
| `madloop-syntax` | MG5_aMC syntax that is not served (decay chains, `$`, `@N`, `[real=QCD]`, ...) |
| `loop-induced` | no Born amplitude within the coupling-order limits (`g g > h h`, `g g > z z`, ...) under `process.loop_induced = "skip"` (the default routes it loop-induced and generates \|A_loop\|^2) |
| `coloured-width` | a coloured particle with a nonzero width in a tree current |
| `counterterm-parameter-branch` | an adjustable quark mass (nonzero on the restriction card, or any with `simplify = false`) that is zero at the card, at a run-time binding or at a point, where the request's counterterms took it nonzero: fix it at generation, `fixed_parameters = { MB = "0", MC = "0" }` ([Configuration](configuration.md#parameters-that-select-a-counterterms-form)) |
| `lorentz-slot-arity` | a vertex tensor whose slots do not match its particles (other than the repaired constant scalar ones) |
| `majorana-fermion`, `multi-fermion-contact` | Majorana fermions; vertices with more than two fermions |

See [UFO Model Coverage](ufo-model-coverage.md#one-loop-v2-generation-refusals)
for the one-loop refusals by feature and [Configuration](configuration.md) for
the one-loop options.
