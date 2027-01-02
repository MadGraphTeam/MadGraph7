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
| loop_sm | MadGraph5_aMC@NLO 3.7.0 | MadGraph5_aMC@NLO license | Every UFO module and restriction card byte for byte, but the seven `R2_GGGpGm` couplings of `CT_couplings.py` corrected by a factor 1/4 and the QCD counterterms of the c~ d G+ and t~ d G+ vertices added (`CT_couplings.py`, `CT_vertices.py`) |
| loop_qcd_qed_sm, loop_qcd_qed_sm_Gmu | UFOmodeldb commit `6ca4b120` (QCD+QED loop models by H.-S. Shao) | MadGraph5_aMC@NLO license | With the model patch of UFOmodeldb issue 1; the Gmu modules converted to Python 3; `CKM21` for `CKM11` in the parameters `AxialGpUx2D1` and `AxialGmDx1U2` of `parameters.py`; the quark-Goldstone counterterm fixes of `CT_couplings.py` and `CT_vertices.py`; Yukawa masses equal to the pole masses on the `ckm` cards and loop_qcd_qed_sm's `no_widths` card |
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
restriction card unmodified except `CT_couplings.py` and `CT_vertices.py`;
MG5_aMC's license is in `licenses/MadGraph5_aMCatNLO.txt`. The model has
three source defects:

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

- The c~ d G+ and t~ d G+ vertices have no QCD counterterms, where every
  other quark-Goldstone vertex with a massive quark has its R2 and UV
  counterterm. The shipped files add them as c~ s G+ and t~ s G+ have them:
  the tree coupling times `2*R2MixedFactor` (R2) or times the Yukawa
  counterterm `UV_yuk_c`, `UV_yuk_t` of the up-type quark (UV), on the tree
  vertex's chirality (vertices `V_R2_1082`, `V_R2_1083`, `V_UV_1082`,
  `V_UV_1083`; transformation `loop-sm-goldstone-counterterms-v1`, which also
  gives two module bindings, `UV_4Gt` and `V_UV4G`, their objects' names).

  The t~ d G+ coupling needs a non-diagonal CKM matrix (the `ckm` and
  `zeromass_ckm` restrictions), and c~ d G+ also a massive charm, which no
  restriction card has together with it. In Feynman gauge, MadLoop on the
  `ckm` restriction gives `d~ b > t~ t` [QCD] a single pole of 0.257 times
  the Born at sqrt(s) = 500 GeV without the counterterms and 0.212 with
  them, which is the unitary-gauge value (finite parts equal to 1e-9). On
  pyAmpliCol's route loop_sm's QCD corrections are compiled in unitary gauge,
  so no value changes there.

  The shipped declaration (`loops.shipped_profiles`) accepts the corrected
  copy, the copy with the R2_GGGpGm correction alone and MG5_aMC's directory
  as distributed.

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
the test suite has one.

The shipped `CT_couplings.py` and `CT_vertices.py` of both models have the
quark-Goldstone counterterm fixes, which neither the patch nor UFOmodeldb
has (transformation `loop-qcd-qed-sm-goldstone-counterterms-v1`):

- the QCD UV counterterms of the c~ d G+ and t~ d G+ vertices are added
  (`V_UV_cxdGp`, `V_UV_txdGp`), as c~ s G+ and t~ s G+ have them, and that of
  c~ c H (`V_UVHcc`), as t~ t H has it;
- the QCD UV counterterm of b~ u G- (`V_UV_bxuGm`) sits on the chirality of
  its tree vertex's b Yukawa (`FFS3`), not on the other one (`FFS1`);
- the electroweak UV couplings `c_UVtxdGp2EW` and `c_UVtxsGp2EW` take the
  top mass counterterm `2*tMass_UV_EW` of their top-Yukawa component, as
  `c_UVtxbGp2EW` and the hermitian partners have it; `c_UVuxbGp2EW` and
  `c_UVcxbGp2EW` lose it, because their components are the u and c Yukawas,
  which have no mass counterterm in these models;
- four record names (`R2_sxcGm`, `R2_GBB2Cmu`, `V_sxcGm`, and `V_R2ZGmGp`,
  which had the photon vertex's name `V_R2AGmGp`) and three module bindings
  (`R2_QQCplv`, `UV_4Ggt`, `V_UV1eps4G`) are made equal to their
  counterparts. No value depends on them.

Each quark-quark-scalar vertex then has a QCD R2 counterterm proportional to
its tree coupling and a QCD UV counterterm proportional to the c, b and t
Yukawa components of its tree coupling, and each q q' G+ electroweak
counterterm is the hermitian partner of its q' q G- one;
`tests/unit/test_loop_v2_ew_public_models.py` checks both at a generic
complex CKM matrix with every quark massive. The Goldstone couplings involved
need a non-diagonal CKM matrix (t~ d G+: V_td, t~ s G+: V_ts, b~ u G- and
u~ b G+: V_ub, c~ d G+: V_cd, c~ b G+: V_cb), and the c~ d G+ and
u~ b G+ / c~ b G+ mass terms also need a massive u or c quark. So of the
shipped restriction cards only `ckm` is affected (and the model without a
restriction card, whose defaults have a non-diagonal CKM matrix and
ymc = 1.27), and only in electroweak (`["QED"]`) or joint
(`["QCD", "QED"]`) requests, which run in Feynman gauge. The c~ c H
counterterm needs no CKM element but a massive charm, which only the model
without a restriction card has (every card sets ymc = 0); there it changes
QCD (`["QCD"]`) requests as well, in any gauge: `c c~ > h` at
sqrt(s) = mu_R = 125 GeV changes its finite part by -21 %, as twice
UV_yuk_c times the Born gives. On `ckm`, MadLoop (Feynman gauge) gives `d~ b > t~ t`
[QCD] a single pole of 0.134 times the Born at sqrt(s) = 500 GeV before the
fix and 0.0921 after it, equal to its CP conjugate `d b~ > t t~`; and gives
`u~ b > w- h` [QCD] 0.13587 before and 0.13641 after, equal to `u b~ > w+ h`.
The shipped declaration (`loops.shipped_profiles`) accepts the corrected
copies, the copies with the CKM21 correction alone and the copies the patch
gives.

Three restriction cards set a Yukawa mass apart from its pole mass in every
upstream copy (UFOmodeldb, the patch, MG5_aMC's test copy): the `ckm` card of
loop_qcd_qed_sm (ymt = 164.5 for MT = 173, ymb = 4.2 for MB = 4.7), its
`no_widths` card (ymt = 164.5 for MT = 174.3) and the `ckm` card of
loop_qcd_qed_sm_Gmu (ymb = 4.2 for MB = 4.7). The values are those of
MG5_aMC's tree `sm` `restrict_no_widths.dat`. The models' electroweak
counterterms are written with MT and MB (the on-shell Yukawa
renormalisation), and the Feynman-gauge Goldstone couplings need
y = sqrt(2) m / v, so an electroweak request needs ym = m: with the card
values the Feynman-gauge Born of `d b~ > t t~` on `ckm` was 0.83 times the
unitary-gauge one, and `e+ e- > t t~` [QED] on `no_widths` kept a UV pole
residual of 9.2e-4 of the Born. The shipped cards set ym = m
(transformation `loop-qcd-qed-sm-yukawa-pole-masses-v1`), as every other
card of both models does. Declarations, profiles and certificates do not
depend on the card values and are unchanged.

Both models renormalise the CKM matrix as the identity: their
`CT_parameters.py` has no CKM counterterm, no two-point counterterm vertex
changes quark flavour, and the diagonal field counterterms are those of a
unit CKM matrix, while the trees, loops and R2 vertices carry the full
matrix. On the `ckm` restriction, and on the model without a card (whose
parameters.py defaults have the same Wolfenstein values), the electroweak
corrections of a process whose Born carries V_ub, V_cb, V_td or V_ts
therefore keep a UV single pole of a few 1e-3 of the Born (measured on
`ckm`, with ym = m and a massless tau: `u~ b > w- h` -3.4e-3, of which
-3.2e-3 is proportional to m_t^2 and -2.0e-4 is the untagged massive-b IR
term that the poles='uv' view books as UV, as on the diagonal `with_b_mass`
card; `d b~ > t t~` +2.9e-3), independent of the CKM parameters, and an
unreliable finite part. MadLoop gives the same values (to 3e-7 of the Born
for `u~ b > w- h`; for `d b~ > t t~` the single pole to 2e-7 and the finite
part to 6e-7) and MG5_aMC's own pole check
fails on `e+ ve > u b~` at every point. Processes on V_ud, V_us, V_cs, V_cd
and V_tb keep the GIM remainder of the missing flavour-changing counterterms,
proportional to ymt^2 |V_ts V_td|: below 3e-8 of the Born for
`u~ d > w- h`, `u~ s > w- h` and `ve e+ > t b~`, but 1.2e-6 for the
four-quark `s d~ > u u~` (it vanishes at AWS = 0 and scales with ymt^2,
the top Yukawa coupling (MT^2 at ymt = MT, as on every card), and
lamWS^4). Pure QCD corrections (`["QCD"]`) need no CKM renormalisation,
but the order-alpha_s sector of a joint request holds mixed W-gluon loops
and keeps the residual (`d b~ > t t~`: -3.5e-3 to -7.7e-3 of the Born, as in
MadLoop; `s d~ > u u~`: 2.3e-5). Every restriction card other than `ckm` has
a diagonal CKM matrix. A fix needs the off-diagonal quark field and CKM counterterms in the
models (an upstream matter); the limit is documented for users in
`docs/user/electroweak-and-madloop.md`.

The counterterms of both models are written for massless u, d, s and c
quarks: only b and t have QCD mass counterterm vertices (V_UVbMass,
V_UVtMass) and R2 mass terms (R2_QQb, R2_QQt); cMass_UV is declared but no
vertex uses it, V_R2CC has no mass term, and the charm's wave-function and
gluon/alpha_s counterterms are those of a massless quark (qWcft_UV, the light
group of G_UVq and GWcft_UV_q). Only c, b and t have Yukawa counterterms
(UV_yuk_c, UV_yuk_b, UV_yuk_t), so there is no QCD UV counterterm
proportional to a u, d or s Yukawa; and only t and b have
electroweak mass counterterms (tMass_UV_EW, dMB_bMass_UV_EW), none u, d, s
or c (their electroweak two-point counterterms are wave-function terms
only). Every
restriction card sets these masses and Yukawas to zero; on the model without
a card (MU = ymup = 0.00255, MD = ymdo = 0.00504, MS = yms = 0.101,
MC = ymc = 1.27) UV poles proportional to them stay uncancelled, as in
MadLoop. The user page states it next to the CKM limit.

The complex-mass-scheme refusal with a massive b
(`cms-five-flavour-massive-b`) rests on the models' author's statement
(UFOmodeldb issue 2) and on a measurement: `u d~ > t b~` with electroweak
corrections at MB = 4.5 and the physical W, Z and H widths had its finite
part off Recola 2.3.0 (complex-mass scheme) by 17, 56 and 37 % at three
points (5 % of the Born), growing linearly with the widths, while MadLoop on
the same model equaled pyAmpliCol to 7e-12 and the poles agreed. An artifact
generated in this domain before the refusal held values 17 to 56 % off.
