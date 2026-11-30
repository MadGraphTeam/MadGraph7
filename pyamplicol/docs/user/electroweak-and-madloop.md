---
title: "One-loop QCD+QED"
nav_order: 7
parent: "Configuration"
---
<!-- SPDX-License-Identifier: 0BSD -->

# One-loop QCD+QED on loop_qcd_qed_sm, coming from MadLoop

pyAmpliCol ships H.-S. Shao's two NLO UFO models with QCD and QED
counterterms (arXiv:1804.10017) as [UFOmodeldb](https://github.com/mg5amcnlo/UFOmodeldb)
ships them (commit 6ca4b120), with all their restriction cards, and with the
model patch of [UFOmodeldb issue 1](https://github.com/mg5amcnlo/UFOmodeldb/issues/1)
(V. Hirschi, [gist](https://gist.github.com/ValentinHirschi/81a26a3c9a03ca38cd2f6d6cf6a2b75f),
also posted on mg5amcnlo#475):

- `loop_qcd_qed_sm` (alpha(M_Z) input scheme), as downloaded and patched;
- `loop_qcd_qed_sm_Gmu` (G_mu input scheme), patched, as the mechanical
  Python-3 conversion of its Python-2 download (package-relative imports and
  `.iteritems()` -> `.items()` only; no declaration changes). The patch's
  four `eCoup_*_UV_EW.value[k] += '...'` statements are folded into those
  counterterms' constructors (same strings): the model loader certifies no
  value written after its constructor. Source checksums, the patch and the
  conversion are in `src/pyamplicol/assets/models/PROVENANCE.toml`.

The patch (1) splits the G0 t t~ R2 couplings `R2_G0tt_{d,s,b}` by loop
content, `[W+, G+, q]` and `[G+, q]`, keeping their sum (MadLoop, which inserts
an R2 coupling only for a loop of exactly its label, now inserts them: its
finite part of, e.g., `t t~ > z h` moves by up to 8 % and of `t t~ > t t~` by
up to 2.5 %; pyAmpliCol, which inserts every R2 vertex once, is unchanged); (2) makes the CKM
matrix of the `ckm` restriction exactly unitary (standard parametrisation from
the same four Wolfenstein inputs; it was truncated at O(lambda^3)); (3)
restores the bottom-mass term of the G_mu charge counterterm (with a massive b,
e.g. `u d~ > t b~` moves by 9.5e-5 x Born and now equals Recola); (4) adds the
missing `SMINPUTS 1` line to the G_mu `restrict_with_b_mass.dat`. UFOmodeldb's
commit 60ee58bb took item (1) for the b quark; the rest is local to the
shipped copies until UFOmodeldb takes it.

**Retained limitation.** The electroweak counterterms of both models omit the
tau mass. With a massive tau (the `ckm` restriction has MTA = 1.777) the single
pole of, e.g., `u d~ > e+ ve` keeps a residual
MTA^2 / (2 sw^2 (s - MW^2)) x (alpha/2pi) x Born (about 3e-5 x (alpha/2pi) x Born
at sqrt(s) = 500 GeV); MadLoop has the same. Fix `MTA` and `ymtau` to zero to
remove it.

UFOmodeldb's models (60ee58bb and the unpatched 6ca4b120) and the copies MG5_aMC's online model database
downloads (`import model loop_qcd_qed_sm`; they differ from UFOmodeldb's in
one coupling, `R2_ZZHH`, UFOmodeldb's fix of the R2 vertices Z Z H H and
Z Z G0 G0) take the same shipped `[loop.model]` profile, so pointing
`model.source` at such a copy works too and reproduces MadLoop on it. An
unpatched G_mu copy carries the defects the patch fixes (with a massive b, or
on the `ckm` restriction); `z z > h h`-type processes differ between the
download and UFOmodeldb's model.

**Complex-mass scheme with a massive b.** The models' author states that their
electroweak counterterms are not valid with a massive b in the complex-mass
scheme (UFOmodeldb issue 2), and a measurement agrees: `u d~ > t b~` with
electroweak corrections at MB = 4.5, at the physical W, Z and H widths, has its
finite part off Recola 2.3.0 (in its complex-mass scheme) by 17, 56 and 37 % at
three points (5 % of the Born), growing linearly with the widths (0.5 % of the
Born at a tenth of them), while MadLoop on the same model equals pyAmpliCol to
7e-12 and the poles agree. pyAmpliCol therefore refuses
(`cms-five-flavour-massive-b`) a request in the complex-mass scheme on these
models whose own counterterms bind an electroweak counterterm parameter, at a
nonzero bottom mass. It decides on what the request itself evaluates:

- the model: `loop_qcd_qed_sm` or `loop_qcd_qed_sm_Gmu` as shipped, as published
  by UFOmodeldb (60ee58bb, 6ca4b120) or as downloaded by MG5_aMC, recognised by
  its executed declarations (a copy that differs only in a TeX name is the same
  model), in the source and in any complex-mass model made from it (a saved
  model reused as `model.source`), by fixed rules on its declarations: no
  record stored with a model decides it;
- the counterterms: the counterterm rules the request's counterterm program
  evaluates (those its corrections admit whose vertex can enter one of its
  trees) and its external field counterterms. The request is refused when
  they bind an electroweak counterterm parameter of these models (one their
  electroweak counterterms bind and no strong counterterm does). So the
  electroweak corrections of `u d~ > t b~`, `u u~ > e+ e-`, `u u~ > t t~` or
  `g g > b b~` are refused, while the strong corrections, the strong correction
  of the electroweak Born (`u d~ > t b~` with `[QCD, QED]` and
  `squared_coupling_orders = ["QCD^2==2", "QED^2==4"]`: it equals Recola's
  complex-mass value to 8e-15) and `g g > g g` with `[QCD, QED]` (no
  electroweak counterterm enters it; its electroweak part is zero) are served;
- the bottom mass: the mass of the b at the values the request uses (fixed,
  else the model's default or the card's value).

It is decided by the dry run and by generation, which build the request's
counterterms with the same function. Requests with a massless b stay served
(the default cards); an `MB` left adjustable at zero on a request that would be
refused with a massive b (a model compiled with `simplify = false`) is fixed to
zero at generation, and the artifact then refuses another value at load and
when it is set, in every runtime. A served request keeps `MB` adjustable.
Instead, use the real on-shell scheme (validated with a massive b against
Recola and MadLoop), fix `MB = "0"`, select the strong correction, or, once
pyAmpliCol accepts them, UFOmodeldb's four- and three-flavour models
(`loop_qcd_qed_sm_Gmu_4FS`, `_3FS`, `loop_qcd_qed_sm_4FS`). A copy of these two
models with other executed declarations, the newer UFOmodeldb head included, is
read as written, and its complex-mass counterterms with a massive b carry the
same warning from the model's author.

Artifacts of earlier builds are refused at load, whatever their request
([Troubleshooting](troubleshooting.md#an-artifact-from-an-earlier-build-is-refused)).
One generated in this domain held values 17 to 56 % off; generating it again is
refused as above.

A request with electroweak (`QED`) or joint (`QCD`, `QED`) corrections runs
on them with no `[loop.model]` section and no compatibility setting:

```toml
action = "generate"

[model]
source = "loop_qcd_qed_sm_Gmu"  # the shipped model; a path of that name wins

[process]
entries = [{ expression = "u u~ > e- e+", name = "dy" }]
loop_coupling_orders = ["QCD", "QED"]  # MG5_aMC: [virt=QCD QED]
coupling_order_policy = "minimal"

[loop.preparation]
fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }

[generation]
output = "artifacts/dy"
```

- **Scheme declaration.** pyAmpliCol ships the declaration of both models
  (QCD and QED corrections, complete UV and R2 counterterms,
  't Hooft-Veltman, on-shell electroweak renormalisation in the model's
  input scheme, real on-shell masses) for the exact sources: it applies to a
  model whose UFO declarations have the recorded digest, which the shipped
  copy, the reference download and every restriction share. A modified copy
  (a massive-muon variant, edited parameters) has other declarations and
  needs its own `[loop.model]`. An explicit `[loop.model]` always wins.
- **Source repair.** The models' legacy object library drops the Goldstone
  flag of `G-` (the antiparticle of `G+`). Model preparation restores it by
  structure and records it (`pyamplicol_source_repairs`); the former
  `compatibility = "gmu_particle_anti"` is not needed and is still accepted.
- **Gauge.** Born, loops and counterterms of an electroweak request take the
  't Hooft-Feynman gauge of the models' counterterms, with explicit
  Goldstones and ghosts.
- **Unstable external particles (a convention).** Masses are real and
  on-shell; with every width zero an external particle that can decay at
  its own mass (a top above MW + MB) is treated as stable, and its
  self-energy's absorptive part (i Im Sigma(m^2), of order m Gamma) is left
  unrenormalised, as in MadLoop, Recola and OpenLoops in this scheme. The
  Born x virtual interference, summed or per helicity, does not depend on
  it (pyAmpliCol equals MadLoop for `g g > t t~` [QED] to 1e-14 per
  helicity). Complex outputs do: the imaginary parts of directed colour
  correlations and of off-diagonal spin sources carry that unrenormalised
  Im Sigma of the unstable leg, as any real-mass code's would, and the
  gluon or photon Ward identity has a physical violation in the absorptive
  part of the finite coefficient: `pyamplicol check` fails that cell with a
  hint naming the unstable particle; check it on a spectrum where the
  particle is stable, see [the command line](command-line-interface.md#check). A gauge-invariant
  treatment of an unstable external particle needs the complex-mass scheme
  with its width, which is refused (`cms-external-width`).
- **Colour.** Full colour by default, as MadLoop, and full colour serves
  every request on these models. Leading and next-to-leading colour are not
  implemented yet for QED and mixed QCD+QED corrections, nor on these models
  at all (`lc-electroweak-corrections`): the projection grades every
  counterterm by its N_c dependence, and these models' counterterms have no
  formal-N_c declaration in pyAmpliCol (their electroweak counterterms are
  sums of an N_c-free part and a closed-quark-loop part proportional to
  N_c). A colour declaration of your own does not lift this refusal.
- **`["QCD"]` alone.** A `["QCD"]` request serves the loops of the model's QCD
  loop species (MadLoop's `[virt=QCD]`). Where the Born of a sector joins its
  quark lines in more than one way, that is not the complete order-alpha_s
  correction: generation, the dry run, `check` and `inspect` print a notice
  that names the request of the complete one
  ([Configuration](configuration.md#what-a-qcd-request-contains)).
- **Parameters that select a counterterm's form.** These models write their
  counterterm logarithms as `reglog` of the masses. A request whose own
  counterterms read a mass that is adjustable and zero at the card (`MB` on the
  default card with `simplify = false`) is refused
  (`counterterm-parameter-branch`); fix the mass to zero in `fixed_parameters`
  ([Configuration](configuration.md#parameters-that-select-a-counterterms-form)).
- **Accuracy.** Ask for stability checks at strongly forward points and in
  strongly boosted frames
  ([Configuration](configuration.md#accuracy-of-a-binary64-evaluation)).
- **Tree level.** The same models serve tree requests (Born and real
  emission from one UFO).
- **Python 2.** A Python-2 UFO (the raw G_mu download) is refused with
  `ufo-python2`, naming MG5_aMC's conversion and the shipped model.

`pyamplicol self-test` evaluates an electroweak virtual (`e- e+ > e- e+`
[virt=QED] on `loop_qcd_qed_sm`) from a shipped prepared artifact and
compares it with MadLoop.

## MadLoop process syntax

| MadLoop / MG5_aMC | pyAmpliCol |
| --- | --- |
| `import model loop_qcd_qed_sm_Gmu-a0` | `[model] source = "loop_qcd_qed_sm_Gmu"`, `restriction = "a0"` |
| `[virt=QCD QED]`, `[QCD QED]`, `[virt=QED]` | `process.loop_coupling_orders = ["QCD", "QED"]`, `["QED"]` |
| `QED=2` (Born amplitude order) | `process.max_coupling_orders = { QED = 2 }` |
| `QCD^2==4`, `QED^2<=4` (squared orders) | `process.squared_coupling_orders = ["QCD^2==4"]` ([sector selection](configuration.md#squared-order-sector-selection)); without it every squared-order sector is a separate partial result: read it out (`result.for_order(...)`) |
| `/ x` | `generation.particle_veto = ["x"]`, in the model's own spelling, case included (`Z`, `W+`, `H`, `A`); a vetoed vector boson takes its ghosts. A veto that removes a loop species of a requested correction is refused on these models (`veto-unlabelled-counterterms`: their electroweak counterterms are not split by loop content), so photon-only QED is not expressible |
| `set complex_mass_scheme True` | `[loop.model.scheme] mass_scheme = "complex-mass"`, see the recipes |
| `!a!` (a tagged photon) | `[loop] external_photons` (`"final"` by default, `"all"`, `"none"` or 1-based legs): a tagged photon couples with alpha(0) with the conversion term, which needs `restriction = "a0"` on `loop_qcd_qed_sm_Gmu`; an untagged one keeps the loops' coupling (MadLoop standalone's raw values: `"none"`). See [configuration](configuration.md#external-photons-alpha0-per-leg) |
| `p p > e+ e-` with a multiparticle label | the same expression: one artifact entry per subprocess with a Born; members without one are skipped, see below |

The annotations `[...]`, `QED=2`, `QCD^2==4` and `/ x` may also be written in the
process expression, as on an MG5_aMC line: they are translated into these
settings; a coupling-order constraint also sets
`process.coupling_order_policy = "explicit"` (a card that asks for `"minimal"`
conflicts with it). Decay chains, `$`, `@N` and `[real=...]` are refused with
`madloop-syntax` ([the table](command-line-interface.md#mg5_amc-process-syntax)).
MadLoop's default order selection for processes with Born amplitudes of
several orders drops the highest-alpha squared order unless the squared
orders are given; pyAmpliCol returns every squared-order sector of the
request's limits, so compare sector by sector.

## Recipes

| Need | Recipe |
| --- | --- |
| a real on-shell virtual (widths zero) | `[loop.preparation] fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }`; a width that propagates in a tree current of an electroweak request is refused (`electroweak-width`; the message names the parameters). Use `fixed_parameters`, not the models' `no_widths` restriction, which also changes MT and MH (and ymt on `loop_qcd_qed_sm`) |
| the parameters of a MadLoop run | the default values are the model's `restrict_default.dat` (on `loop_qcd_qed_sm_Gmu`: MT = ymt = 173.3 GeV); fix every parameter the run's `param_card.dat` sets differently, e.g. `fixed_parameters = { ..., MT = "173", ymt = "173" }`. A different top mass leaves the Born and the poles of `u u~ > z z` unchanged and moves only the electroweak finite part (through the counterterms), by about 1e-4 of the Born for 0.3 GeV |
| external photons (alpha(0)) | tagged photons: `loop_qcd_qed_sm_Gmu` with `restriction = "a0"` (it sets `aEW0M1`); `loop_qcd_qed_sm` has no alpha(0) input, so tagged photons with QED corrections are refused there (`external-photon-scheme`), as in MG5_aMC; untagged photons (`external_photons = "none"`) run on both |
| massive b | `restriction = "with_b_mass"` (`with_b_mass_no_widths` on `loop_qcd_qed_sm` and `with_b_mass_no_width` on `loop_qcd_qed_sm_Gmu` set the widths too; all of them also set MT = 174.3 and MH = 120); in the complex-mass scheme only where no electroweak counterterm is taken (`cms-five-flavour-massive-b`, see above) |
| non-diagonal CKM | `restriction = "ckm"` |
| resonant W, Z, H, t (complex-mass scheme) | `[loop.model.scheme] mass_scheme = "complex-mass"`, with no width fixed for the particles that propagate; external particles need a zero width (`[loop] external_widths = "zero"`, or `fixed_parameters`). See [Configuration](configuration.md#complex-mass-scheme) |

## Multiparticle requests

A request with a multiparticle label generates its concrete processes that
have a Born amplitude within the coupling-order limits. A member without one
(`g g > e+ e-` in `p p > e+ e-`) is loop-induced. By default
(`process.loop_induced = "auto"`) it is skipped, with a typed record (key
`loop-induced`) in the dry run (`estimated_coverage.skipped_members`) and in
the artifact (manifest extension `loop_skipped_members`): the stored members'
sum is MadLoop's Born x virtual. `process.loop_induced = "include"` also
serves it, as |A_loop|^2 next to the Born members' Born x virtual, each
concrete process its own contribution (`contribution = "loop-induced"` or
`"virtual"` in its results), never summed; this is the loop-squared
contribution MadLoop's multiparticle output holds. A request none of whose
members has a Born is routed loop-induced (see
[Configuration](configuration.md); generated as |A_loop|^2), and refused
(`loop-induced`) under `process.loop_induced = "skip"`. `p` and `j` are the
model's massless quarks and gluon; add the photon with
`process.multiparticles`.

## Refusals

Every refusal is typed: the message starts with a listed key, names the rule
and the remedy, and the exception carries `key`. `pyamplicol generate
--dry-run --json` reports what the model and the Born need and lists every
key with its remedy:

- `estimated_coverage.loop_configuration_refusals`: run-card settings and
  model declarations (decided before any tree);
- `loop_admission_refusals`: structures the generation refuses;
- `loop_internal_refusals`: engine conditions met during generation;
- `native_export_refusals` and `process_request_refusals`.

| Key | Request |
| --- | --- |
| `loop-model-declaration` | a model with no `[loop.model]` that is not a shipped profile (a modified copy) |
| `loop-model-corrections` | corrections the declaration does not cover (`QED` on loop_sm) |
| `loop-model-completion` | a declaration without complete UV or model R2 counterterms |
| `undeclared-corrections` | corrections the source does not expand perturbatively |
| `scale-parameter` | no identifiable renormalisation-scale parameter (e.g. fixed) |
| `veto-external-particle` | a `particle_veto` naming an external particle |
| `tree-only-model` | a compiled model without its NLO UFO source |
| `real-mass-logarithms-declaration` | a model declaring `pyamplicol_real_mass_logarithms` with a value other than `"principal"` or `"source"` |
| `external-photon-scheme` | tagged on-shell photons with QED corrections on a model without the alpha(0) convention |
| `external-photon-legs` | an `external_photons` leg list naming a leg that is no on-shell photon |
| `feynman-gauge` | a model that cannot be taken in 't Hooft-Feynman gauge |
| `veto-unlabelled-counterterms` | a veto of a loop species of a requested correction on these models |
| `anomalous-veto` | a veto that breaks an anomaly-free multiplet (`generation.allow_anomalous_veto` overrides) |
| `lc-electroweak-corrections` | LC or NLC with QED or QCD+QED corrections, or any LC or NLC request on these models (not implemented yet) |
| `colour-declaration-coverage` | LC or NLC without a covering colour declaration |
| `loop-induced` | no Born amplitude within the limits, for a process the request does not serve loop-induced (`process.loop_induced`) |
| `squared-order-selection` | a `process.squared_coupling_orders` selection that keeps no sector of a process, or names an order the model does not declare |
| `counterterm-parameter-branch` | a card, a run-time binding or a point's scale at which an adjustable expression vanishes that a counterterm's `cond` or `reglog` took as nonzero (see [Configuration](configuration.md#parameters-that-select-a-counterterms-form)) |
| `coloured-width` | a real on-shell request with a coloured particle of a width in a tree current |
| `electroweak-width` | a real on-shell electroweak request with any particle of a width in a tree current |
| `mass-scheme` | a `mass_scheme` that is neither `real-on-shell` nor `complex-mass` |
| `complex-mass-scheme`, `cms-internal-mass`, `cms-yukawa-input`, `cms-external-width` | a complex-mass request outside the transform's assumptions (see [Configuration](configuration.md#complex-mass-scheme)) |
| `cms-revived-coupling` | a complex-mass request on a model whose restriction simplification removed a coupling the transform revives (`simplify = false`, see [Configuration](configuration.md#what-restriction-simplification-specialises)) |
| `cms-five-flavour-massive-b` | a complex-mass request on these models whose own counterterms bind an electroweak counterterm parameter at a nonzero bottom mass (17 to 56 % off Recola, see above): dry run and generation; an adjustable massless b is fixed to zero |
| `cms-model-helper` | a complex-mass request whose own counterterms reach a function without a complex-mass continuation (the `B0F` of UFOmodeldb's four- and three-flavour models); one they do not reach is not refused |
| `model-helper` | a model whose helper function (`function_library.py`) is not certified as its exact source (built at import, e.g. by concatenation) or uses syntax the scalar front end does not lower (a lambda, a comprehension); the message names the helper |
| `complex-fixed-parameter` | a complex value in `[loop.preparation] fixed_parameters` |
| `restriction-card-entries` | a restriction card that assigns one entry two values as the model import reads it (the G_mu `restrict_parallel_test.dat`: `SMINPUTS 1` twice; MG5_aMC rejects it too) |
| `ufo-python2` | a Python-2 UFO |
| `ufo-value-writes` | a UFO that writes declared values after their constructors (e.g. the UFOmodeldb issue-1 patch of `loop_qcd_qed_sm_Gmu` as published; the shipped copy has them folded) |
| `process-group-analysis` | a numerical process-group analysis of a one-loop request (permutation aliases and exact flavour members are served, see [Process grouping](process-grouping.md#one-loop-virtual-artifacts)) |
| `direct-r2`, `fft-basis-trace`, `colour-selectors`, `relation-discovery`, `evaluator-backend`, `evaluator-tuning`, `covariant-multiplets` | settings the one-loop engine does not take (each message names the setting) |
| `fermion-sign`, `reading-sign`, `unlowered-counterterm`, `counterterm-coupling`, `loop-kernel-catalogue`, `counterterm-completeness`, `loop-induced-probe`, `block-colour-flow` | internal: an engine condition met during generation |

A process whose point inputs the native export does not cover is refused
with the export's key (`NativeExportRefused`, e.g. `plane-mismatch`). See
[UFO Model Coverage](ufo-model-coverage.md#one-loop-v2-generation-refusals) for
the refusals by feature and
[One-loop QCD on loop_sm](loop-sm-and-madloop.md) for the QCD model.
