---
title: "Model asset provenance"
nav_order: 6
parent: Development
---
<!-- SPDX-License-Identifier: 0BSD -->
# Model Asset Provenance

Package-owned model assets live in `src/pyamplicol/assets/models`. Their exact
upstream revisions and file checksums are recorded next to the payloads in
`PROVENANCE.toml` and `MANIFEST.sha256`; no duplicate top-level asset tree is
used.

| Asset | Origin | Intended notice | Port status |
|---|---|---|---|
| Built-in SM, with or without HEFT | Original pyAmpliCol model implementation (`pyamplicol.models.builtin`, `pyamplicol._internal.sm_heft`) | 0BSD | Code-backed, no asset file |
| SM UFO 1.3 | FeynRules UFO by N. Christensen and C. Duhr, distributed through GammaLoop | Preserve authorship, UFO/FeynRules provenance, and all upstream notices | Extracted and manifest-covered |
| Scalar UFO | Model by Valentin Hirschi, generated with FeynRules 1.7.69 and distributed through GammaLoop | 0BSD for original model material; preserve generated UFO helper attribution | Extracted with deterministic static defaults |
| Scalar-gravity UFO | Model by Valentin Hirschi, generated with FeynRules 1.7.69 and distributed through GammaLoop | 0BSD for original model material; preserve generated UFO helper attribution | Extracted with deterministic static defaults |
| loop_sm | MadGraph5_aMC@NLO 3.7.0 | MadGraph5_aMC@NLO license | Every UFO module and restriction card byte for byte, but the seven `R2_GGGpGm` couplings of `CT_couplings.py` corrected by a factor 1/4 |
| loop_qcd_qed_sm, loop_qcd_qed_sm_Gmu | UFOmodeldb commit `6ca4b120` (QCD+QED loop models by H.-S. Shao) | MadGraph5_aMC@NLO license | With the model patch of UFOmodeldb issue 1; the Gmu modules converted to Python 3; `CKM21` for `CKM11` in the parameters `AxialGpUx2D1` and `AxialGmDx1U2` of `parameters.py` |
| Serialized JSON | Deterministic `ufo-model-loader` serialization of the corresponding UFO | Same terms and provenance as source UFO; loader is MIT | Regenerated and manifest-covered |

The SM UFO contains `build_restrict.py` from MadGraph5_aMC@NLO, and the loop
models are distributed with it. Its license is included as
`licenses/MadGraph5_aMCatNLO.txt`; model, GammaLoop, and loader
provenance are recorded separately so generated JSON does not obscure the
terms of its source UFO.

<a id="before-extraction"></a>
The extraction of the SM, scalar, and scalar-gravity models:

1. Inventories 66 payload files from the pinned source.
2. Excludes caches, interpreter output, symlinks, and host paths.
3. Freezes scalar model environment switches to their historical defaults.
4. Regenerates JSON with `ufo-model-loader` 0.1.8 and records both source and
   package hashes.
5. Records each deterministic transformation in
   `model-assets/TRANSFORMATIONS.md` and verifies all package payloads through
   `MANIFEST.sha256`.

The loop models are copied from their upstream distributions; their
transformations are in the same table and in `PROVENANCE.toml`.

Numerical UFO/JSON/compiled-model parity remains an integration gate owned by
the model compiler rather than an asset-copying claim.

## Prepared Models

The shipped prepared models (`built-in-sm` and `built-in-sm-heft`) are build
products of these sources, not model assets. What binds a pack (the runtime
physics version, the model-compiler digest and the files it covers, the
dependency ABIs) and how the packs are regenerated is in
[Shipped Prepared Models](PACKAGING_CONTRACT.md#shipped-prepared-models) of the
packaging contract.

## Shipped one-loop models

The user pages [One-loop QCD with loop_sm](../user/loop-sm-and-madloop.md) and
[One-loop QCD+QED (electroweak)](../user/electroweak-and-madloop.md) refer
here for the origin of the shipped loop models. File checksums are in
`src/pyamplicol/assets/models/PROVENANCE.toml`.

**loop_sm.** MG5_aMC 3.7.0's `models/loop_sm`, every UFO module and
restriction card unmodified except `CT_couplings.py`; MG5_aMC's license is in
`licenses/MadGraph5_aMCatNLO.txt`. The model has two source defects:

- The four-G0 vertex `V_1001` is declared with the three-slot tensor `SSS1`.
  It is repaired at model preparation, not in the files.
- The R2 counterterm of the g g G+ G- vertex is four times too large. Its
  seven couplings `R2_GGGpGm_{ub,cd,cs,cb,td,ts,tb}` are built from the
  parameters `Vector_*Gp`, `Axial_*Gp`, `Vector_*Gm` and `Axial_*Gm`, which
  are twice the vector and axial couplings of the quark-Goldstone vertices, so
  each coupling is four times the normalisation of the model's own g g G0 G0
  and g g H H R2 (and of `R2_GGGmGp*` in loop_qcd_qed_sm). The shipped
  `CT_couplings.py` multiplies these seven couplings by `(1.0/4.0)`
  (transformation `loop-sm-r2-gggpgm-normalisation-v1`).

  With the correction, the Goldstone-boson equivalence theorem holds: the
  ratio |M(g g > G+ G-)|^2 / |M(g g > W+_L W-_L)|^2 at 90 degrees goes to
  1.000 at high energy, where it goes to 1.905 without it. This was checked in
  Feynman gauge, with standalone MadLoop and with pyAmpliCol.

  The vertex needs two Goldstone lines. On the default route pyAmpliCol
  compiles loop_sm's QCD corrections in unitary gauge and admits no external
  Goldstones, so no such process reaches it. In Feynman gauge, as in MadLoop,
  2 -> 4 processes such as g g > W+ W- H H can reach it.

  The shipped declaration (`loops.shipped_profiles`) accepts both the
  corrected copy and MG5_aMC's directory as distributed.

**loop_qcd_qed_sm and loop_qcd_qed_sm_Gmu.** H.-S. Shao's NLO UFO models with
QCD and QED counterterms (arXiv:1804.10017), as UFOmodeldb ships them at
commit `6ca4b120`, with all their restriction cards and the model patch of
[UFOmodeldb issue 1](https://github.com/mg5amcnlo/UFOmodeldb/issues/1) (also
posted as mg5amcnlo#475; the patch's location and checksum are in
`PROVENANCE.toml`):

- `loop_qcd_qed_sm` (alpha(M_Z) input scheme): as downloaded, patched.
- `loop_qcd_qed_sm_Gmu` (G_mu input scheme): patched, as the mechanical
  Python-3 conversion of its Python-2 download (package-relative imports and
  `.iteritems()` to `.items()` only; no declaration changes). The patch's four
  `eCoup_*_UV_EW.value[k] += '...'` statements are folded into those
  counterterms' constructors (same strings), because the model loader
  certifies no value written after its constructor.

The patch:

1. splits the G0 t t~ R2 couplings `R2_G0tt_{d,s,b}` by loop content,
   `[W+, G+, q]` and `[G+, q]`, keeping their sum. MadLoop, which inserts an R2
   coupling only for a loop of exactly its label, then inserts them: its
   finite part of `t t~ > z h` moves by up to 8 % and of `t t~ > t t~` by up
   to 2.5 %. pyAmpliCol, which inserts every R2 vertex once, is unchanged;
2. makes the CKM matrix of the `ckm` restriction exactly unitary (standard
   parametrization from the same four Wolfenstein inputs; it was truncated at
   O(lambda^3));
3. restores the bottom-mass term of the G_mu charge counterterm: with a
   massive b, `u d~ > t b~` moves by 9.5e-5 of the Born and equals Recola;
4. adds the missing `SMINPUTS 1` line to the G_mu `restrict_with_b_mass.dat`.

UFOmodeldb's commit `60ee58bb` took item 1 for the b quark; the rest is local
to the shipped copies until UFOmodeldb takes it. UFOmodeldb's models (that
commit and the unpatched `6ca4b120`) and the copies MG5_aMC's online model
database downloads take the same shipped `[loop.model]` profile. The
downloads differ from UFOmodeldb's in one coupling, `R2_ZZHH` (UFOmodeldb's
fix of the R2 vertices Z Z H H and Z Z G0 G0), so `z z > h h`-type processes
differ between the two.

The shipped `parameters.py` of both models has one more correction, which
neither the patch nor UFOmodeldb has (transformation
`loop-qcd-qed-sm-ckm21-goldstone-axial-v1`). In UFOmodeldb's files the
quark-Goldstone parameters `VectorGpUx<i>D<j>`, `AxialGpUx<i>D<j>`,
`VectorGmDx<j>U<i>` and `AxialGmDx<j>U<i>` of an up-type quark u_i and a
down-type quark d_j carry the CKM element V_ij of their pair, except two:
`AxialGpUx2D1` and `AxialGmDx1U2`, of the charm-down pair, use `CKM11` where
their vector partners `VectorGpUx2D1` and `VectorGmDx1U2` use `CKM21`. The
shipped files use `CKM21`:

- `AxialGpUx2D1 = ((-1.)/2.)*complexconjugate(CKM21)*(yc+ydo)`;
- `AxialGmDx1U2 = (-1./2.)*CKM21*(yc+ydo)`.

The two parameters enter only the R2 couplings `R2_cxdGpA` and `R2_dxcGmA`
(the axial parts of the c~ d G+ and d~ c G- vertices) and `R2_GGGmGpcd` (the
g g G- G+ vertex of a charm-down loop). With the correction, the g g G- G+
R2 coupling of every quark pair is |V_ij|^2 times the sum of the g g H H R2
couplings of its two quarks, the SU(2) partner of the models' own
g g G0 G0 = g g H H relation; without it the charm-down pair breaks this
whenever y_c + y_d is nonzero (by a factor 3.1 at the generic unitary CKM
and Yukawa couplings of the regression test).

Every restriction card of the two models sets the charm and down Yukawa
couplings to zero (YUKAWA 1 and 4), so no value changes on any of them. A
value changes only with a massive charm or down quark, for example on the
model without a restriction card (`restriction = "none"`), whose defaults
have ymc = 1.27 and ymdo = 0.00504. None of the MadLoop reference rows of
the test suite has one. The shipped declaration (`loops.shipped_profiles`)
accepts both the corrected copies and the copies the patch gives.

The complex-mass-scheme refusal with a massive b
(`cms-five-flavour-massive-b`) rests on the models' author's statement
(UFOmodeldb issue 2) and on a measurement: `u d~ > t b~` with electroweak
corrections at MB = 4.5 and the physical W, Z and H widths had its finite
part off Recola 2.3.0 (complex-mass scheme) by 17, 56 and 37 % at three
points (5 % of the Born), growing linearly with the widths, while MadLoop on
the same model equaled pyAmpliCol to 7e-12 and the poles agreed. An artifact
generated in this domain before the refusal held values 17 to 56 % off.
