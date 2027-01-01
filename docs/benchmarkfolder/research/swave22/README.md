# 2 → 2 S-wave virtuals: frames and a Ward-identity check

These are extra checks of the 2 → 2 S-wave virtuals: frame independence, and a gauge (Ward-identity) check.

MadGraph's `check gauge`/`check brs` and `check lorentz` do not support bound states (section "MadGraph's check brs"). The checks are therefore done at the driver level, modelled on `research/two_pwave/frames.py` and the loop-induced checks of `research/loop_induced`. A comparison of the octets with MG5 2.5.5 is not part of this study.

Setup:
- TIRust pin e4f03f1 (`HEPTools/tirust`), MadLoop with `MLReductionLib 9`.
- The repository at 16d04046cc: ed74bfada9 plus a docs-only commit.
- Each result file in `data/` records the repository and TIRust revisions and its momenta.

## Summary

- **Frames, double precision and default mode.** The virtual, its poles and the `ONIA_IR_POLES` prediction are frame independent at every point, in all nine cases:
  - in double precision: the finite part to ≤ 1.8e-11, the poles to ≤ 1.6e-11, the poles against the prediction to ≤ 1.1e-10;
  - in MadLoop's default mode: always stable in double precision (code 213), with the same accuracy.
- **Frames, quadruple precision.** Results reported stable agree to ≤ 7e-15. The exceptions are `ee_etac_a` (1.4e-14, as much as its Born) and `gg_psi8_g` (2.2e-13; its Born alone moves by 7e-15 between frames). They are limited by the double-precision momenta of the boosted frames.
  - **TIRust e4f03f1 refuses some quadruple-precision integrals in both z-boosted frames** (rapidity +1.2 and −2.0): 30 of 108 QP evaluations, in eight of the nine cases.
  - MadLoop reports each of them unstable (code 420, accuracy 1). The finite parts are then off by up to 310%, or happen to be right.
  - No result reported stable is wrong.
- **Ward identity.** With the polarisation vector of one gluon or photon replaced by its momentum on the loop side, the one-loop amplitude contracted with the tree vanishes. The test is `loop_h±`, with the target's helicity fixed on the Born side. Residues, per Born·α_s/2π and divided by max(1, |c_i|):
  - double precision: ≤ 1.0e-12;
  - quadruple precision: ≤ 4.4e-15, and ≤ 1e-16 in the cases without b and t loops.
  - **The negative control (half of the loop groups) stays between 5e-3 and 0.98** (finite part). The identity needs the sum over many loop groups, up to 275 of them in the octets. In the gg cases and in `uu_psi8_g` it also needs the R2 and UV counterterms (O(1) without them), so it tests them too.
  - This holds for colour-singlet and colour-octet ¹S₀ and ³S₁ states, for incoming and outgoing gluons.
- **The first form of the test was trivially satisfied for outgoing legs.** It summed over the target's helicity on the Born side, so the reflection symmetry of a 2 → 2 process made every loop group vanish on its own. The loop-group diagnostic shows this; it is fixed by `loop_h±`. The first pass also treated the u u~ current as a target, which is not valid; it is now restricted to e+ e-.
- **The e+ e- processes have no non-trivial Ward test.** For γ* → η_c γ and γ* → J/ψ η_c every allowed Lorentz structure is transverse by itself: the identity holds diagram by diagram, and the control vanishes too.

## Files

| File | Role |
|---|---|
| `swave22_lib.py` | Shared code: the cases, their standalone outputs (`tools/onia_loop_check.py`, make with 2 jobs), the saved points, a driver runner without warm-up |
| `frames.py CASE --work DIR --out OUT.json [--npoints 3] [--qp-points 1] [--default-points N]` | The virtual in six frames, in double precision, quadruple precision and MadLoop's default mode |
| `ward.py CASE --work DIR --out OUT.json [--npoints 2] [--qp-points 1] [--groups] [--pool 4]` | The Ward identity of the external gluons and photons (and of the e+ e- current), with an optional loop-group diagnostic |
| `summarize.py [DIR]` | Prints the tables below from `DIR/frames_*.json` and `DIR/ward_*.json` (default `data/`) |
| `data/` | The results: `frames_<case>.json` (first run), `ward_<case>.json` (second run) |

Environment:
- `source tools/tirust_env.sh` and `export MAKEFLAGS="SHELL=$(command -v bash)"` (this host has no `/bin/bash`).
- Python `/nix/store/ipk4g8bf14qp43rp28q8qxsx1shsyqz4-python3-3.13.18-env/bin/python3`, run with `-I`.
- Each script generates its output in `DIR/<case>` once and reuses it. `ward.py` edits that output; the edit is inactive unless `SW22_WARD` is set. An output edited by an older version of `ward.py` is restored and edited again.

## Cases

| Case | Process (`loop_sm_onia-c_mass`) | Bound states | √s (GeV) | Points | Ward targets |
|---|---|---|---|---|---|
| `gg_psi_g` | `g g > Jpsi(1\|3S11) g` | singlet ³S₁ | 20 | `data/raw/validate.json` | the three gluons |
| `gg_etac8_g` | `g g > etac(1\|1S08) g` | octet ¹S₀ | 20 | `validate.json` | the three gluons |
| `gg_psi8_g` | `g g > Jpsi(1\|3S18) g` | octet ³S₁ | 20 | `validate.json` | the three gluons |
| `ee_etac_a` | `e+ e- > etac(1\|1S01) a / z t t~ b b~`, m_c = 1.5 | singlet ¹S₀ | 10.58 | `validate.json` | the photon; the e+ e- current |
| `ee_psi_etac` | `e+ e- > Jpsi(1\|3S11) etac(1\|1S01) / z t t~ b b~ QED=2`, m_c = 1.5, μ = 3 | two singlets | 10.58 | `validate.json` | the e+ e- current |
| `gg_etac_g` | `g g > etac(1\|1S01) g / t t~ b b~` | singlet ¹S₀ | 20 | generated | the three gluons |
| `uu_etac_g` | `u u~ > etac(1\|1S01) g / t t~ b b~` | singlet ¹S₀ | 20 | generated | the gluon |
| `gu_etac_u` | `g u > etac(1\|1S01) u / t t~ b b~` | singlet ¹S₀ | 20 | generated | the gluon |
| `uu_psi8_g` | `u u~ > Jpsi(1\|3S18) g / t t~ b b~` | octet ³S₁ | 20 | generated | the gluon |

- **The first five** are the 2 → 2 S-wave cases of `tools/onia_loop_validate.py`, with the same process strings and cards. The three gg cases keep b and t in the loops, at the masses of the model. Their points are the first ones of the saved 100-point campaign.
- **The others** are the channels of the MG5 2.5.5 comparison (`research/mg255_swave`, b and t excluded) and a quark-initiated octet.
- **Generated points** come from the campaign's generator: `tools/tirust_benchmark_points.py`, default seed 20261109, √s = 20 GeV. A point is always a centre-of-mass point.
- **The scale** is μ_R = √s, except for `ee_psi_etac` (μ = 3 GeV). It is the same in every frame.

## Frames (`frames.py`)

The virtual is summed over the helicities and the bound-state polarisations, so it is Lorentz invariant. So are its poles and the `ONIA_IR_POLES` prediction. Each point is evaluated in six frames:
1. the point itself;
2. a generic rotation (Euler angles 0.7, 1.1, −0.4; not one of MadLoop's axis permutations);
3. a longitudinal boost of rapidity +1.2;
4. a longitudinal boost of rapidity −2.0;
5. a generic boost (velocity 0.6 along (1,2,3), `onia_loop_check.DECAY_BOOST`);
6. that boost after the rotation.

It is evaluated in three modes:
- double precision (`CTModeRun 1`, no stability test), 3 points;
- quadruple precision (`CTModeRun 4`), 2 points;
- MadLoop's default (`CTModeRun -1`: the stability test, quadruple precision for the points it finds unstable), 3 points.

The script prints the deviations from the first frame:
- the Born and the finite part (per Born·α_s/2π): relative;
- the 1/ε and 1/ε² coefficients: absolute, per Born·α_s/2π, divided by max(1, |first frame|);
- in every frame, the largest deviation of the poles from `ONIA_IR_POLES`.

The summary leaves out the results that MadLoop reports unstable (return code ≥ 400) and lists them separately.

In quadruple precision, the comparison is limited by the double-precision interface: the momenta are boosted in double precision, and MadLoop returns `REAL*8`. The Born comes from the double-precision projection in every mode, so its frame deviation is the rounding of the boosted momenta (up to 1.4e-14). `gg_psi8_g` is the most sensitive case: its Born moves by 7e-15, and its quadruple-precision finite part by 2.2e-13.

## Ward identity (`ward.py`)

### What is replaced

MadLoop's virtual is V = Σ_hel 2 Re⟨B|L⟩, colour-summed:
- B is the Born amplitude projected on the bound states. It is the effective Born of `ONIA_PREPARE`, from `ONIA_BORN_AMPS`.
- L is the renormalised one-loop amplitude: loops, R2 and UV counterterms, projected in the same way. It is built from the wavefunctions of `helas_calls_ampb_*.f`.

Take an external gluon or photon of momentum k and polarisation ε. The Ward identity says L(ε → k) = 0, also as a vector in colour space, when every other external leg is on shell and physical. At tree level, B(ε → k) = 0.

`ward.py` edits the scratch output so that this vector becomes ε → A ε + B |ε| k/|k|, where |·| is the Euclidean norm of the components in the frame of the point (|ε| = 1 and |k| = √2 E for a gluon). The edits:
- after the `VXXXXX` calls of the target leg in `helas_calls_ampb_*.f` and `mp_helas_calls_ampb_*.f` (the "loop side": loops and counterterms);
- after the same calls in `ONIA_BORN_AMPS` and `MP_ONIA_BORN_AMPS` of `onia_loop.f` (the "Born side": effective Born, Born, colour-correlated Borns of `ONIA_IR_POLES`).

On the Born side the target's polarisation can also be fixed to the helicity HB = ±1, whatever its helicity in MadLoop's helicity loop. Everything is read from the environment variable `SW22_WARD = "LEG AL BL AB BB DROP HB"`. Without it, every edit is inactive and the output computes exactly what it did before. The helper routines are in `helas_calls_zz_sw22.f`, which the makefile's `helas_calls*.f` wildcard compiles and links.

**The e+ e- current.** For e+ e- processes the target can also be the current of the two leptons (target 0, the γ* of `FFV1P0_3(W(2),W(1),...)`). It is replaced by its momentum q, which tests the conservation of the hadronic electromagnetic current, q_μ H^μ = 0.

The current of a quark pair is not a target. In `u u~ > ...` the quark line also enters the loops and can emit the gluon, so its s-channel current alone is not a gauge-invariant set. The first pass used it anyway, and found O(1) residues and a non-zero tree (4.8 in `uu_psi8_g`).

### Modes

The modes are evaluated at the saved centre-of-mass points, in double precision (`CTModeRun 1`, 2 points) and quadruple precision (`CTModeRun 4`, 2 points). In each one, the driver's output must show that the edit is active.

| Mode | Loop side (A, B) | Born side (A, B), helicity | What must hold |
|---|---|---|---|
| `tree` | (1, 0) | (0, 1) | √(Born(k)/Born(ε)) = 0: the tree-level identity of the projected Born (DP) |
| `shift` | (1, 1) | (1, 1) | a gauge transformation ε → ε + k̂ of the external polarisation: the Born, V, its poles and the `ONIA_IR_POLES` prediction do not change |
| `loop` | (0, 1) | (1, 0), summed | V′ = Σ_h 2 Re⟨B(ε_h)\|L(k̂)⟩ = 0. Trivially satisfied for an outgoing leg (below) |
| `loop_h+`, `loop_h-` | (0, 1) | (1, 0), fixed to h = ±1 | V′ = 2 Σ 2 Re⟨B(ε_±)\|L(k̂)⟩ = 0: **the test** |
| `loop_noct` | as `loop_h+`, without the R2 and UV counterterm amplitudes | | diagnostic (DP, first point): are the counterterms a gauge-invariant set of their own? |
| `loop_half` | as `loop_h+`, with every second loop group left out | | negative control (DP, first point): must not vanish |

- **Normalisation.** The loop modes report the finite part, 1/ε and 1/ε² of V′ (c0, c1, c2), per Born·α_s/2π and divided by max(1, |c_i|) of the physical virtual.
- **Loop groups.** A loop group is a set of loops that MadLoop reduces together (the same denominators). `loop_half` drops the even-numbered ones.
- **The `--groups` diagnostic** (DP, first point) evaluates the contraction loop group by loop group, without the counterterms, for `loop` and `loop_h+`. It reports:
  - per group: the physical contribution V_j and V′_j;
  - the largest |V′_j| / max |V_j|;
  - the number of groups with |V′_j| > 1e-10 max |V_j|;
  - Σ_j V′_j.

### Why the Born-side helicity is fixed

The loop side L(k̂) does not depend on the helicity h of the target. So the helicity sum in `loop` only probes B(Σ_h ε_h) = B(c e₂), where e₂ is the linear polarisation (HELAS convention) normal to the plane of k and the z axis.

For an outgoing leg of a 2 → 2 centre-of-mass point, e₂ is normal to the scattering plane. Reflection through that plane is a parity transformation combined with a rotation. It leaves every Feynman diagram covariant, keeps k and changes the sign of e₂. So Σ_{other helicities} B(e₂)* L(k̂) vanishes diagram by diagram, whatever L is.

The `--groups` diagnostic shows exactly this:
- **`loop`, outgoing legs:** every loop group vanishes on its own (0 non-zero groups).
- **`loop`, incoming gluons:** the groups do not vanish, because their e₂ = ŷ is not normal to the scattering plane at these points.
- **`loop_h+`:** the groups do not vanish for incoming or outgoing legs.

The `shift` mode has the same limitation, since its cross terms are the same contractions. For an outgoing leg it reduces to the tree identity. With the Born-side helicity fixed (`loop_h±`), the test is non-trivial for every vector leg. The first pass ran `loop` only; its results are superseded.

### Why this is a valid test for colour-singlet and colour-octet bound states

- **The constituents are on shell.** At zero relative momentum each constituent carries P/2 with mass m = M/2.
- **The projected amplitude inherits the identity.** The spin projector is a linear combination of products u(P/2) v̄(P/2) of on-shell spinors, and the colour projector (δ_ij/√N_c for a singlet, √2 T^a for an octet) only selects a colour component. The open-quark amplitude satisfies the identity for every spinor and colour of on-shell external quarks, provided the other gluons are physical. The projected amplitude is a linear combination of such amplitudes, so it satisfies the identity too. This holds for an octet as well: the octet is a coloured external state, but its constituents are on shell and physical. The bound-state polarisation vector does not matter: the projector is built from on-shell spinors for any polarisation vector.
- **The other gluons are physical.** MadLoop sums the massless vectors over the helicities ±1, which are transverse. Only one leg is replaced at a time. With two non-abelian legs replaced by their momenta the amplitude does not vanish (ghost terms), so that would not be a test.
- **The hard region satisfies the identity by itself.** MadLoop computes the amplitude at zero relative momentum in dimensional regularisation, which is the hard region of the threshold expansion. The identity holds for the full amplitude at every relative velocity v and every ε. The regions scale differently in v: the hard region is analytic in v², while the potential (Coulomb) region scales as v^(−1−2ε) × (series in v²). Their contributions are therefore linearly independent functions, and each one satisfies the identity separately. This includes the finite part and the poles.
- **The counterterms are on the loop side.** The S-wave virtuals have no NRQCD counterterm. The UV and R2 counterterms are on the loop side, so they are tested together with the loops.

### What the test cannot see

- **Gauge-invariant pieces.** Anything proportional to the Born, or gauge invariant by itself, is invisible:
  - the LDME and colour normalisation, symmetry factors;
  - the α_s renormalisation and the decoupling constants, the external wave-function constants Z₂;
  - the conversion of the scheme;
  - the Coulomb (potential-region) term, which is dropped at v = 0 and is ∝ Born.
  - The same holds for a missing or doubled gauge-invariant class of diagrams (for example all closed light-quark loops, ∝ n_l).
- **Counterterms that are gauge invariant by themselves.** In `gu_etac_u` and `uu_etac_g` the R2 + UV counterterms are a gauge-invariant set of their own (`loop_noct` equals `loop_h+`), so there only the loops are tested. In the gg cases and in `uu_psi8_g`, leaving them out breaks the identity at O(1) (O(1e-2) in `uu_psi8_g`), so they are tested.
- **The bound state's own colour.** For an octet, the identity tests every diagram in which the replaced gluon couples to the constituents, so it tests the colour flow through the octet projection. It cannot test a "gauge transformation" of the octet state itself: the octet is not a gauge field, and its colour charge enters only through `ONIA_IR_POLES` (checked against the computed poles in every frame).
- **Unphysical or off-shell legs.** Two replaced gluons, or bound states off their threshold mass, are not a test.
- **Processes without enough Lorentz structures.** For γ* → J/ψ η_c and γ* → η_c γ, every Lorentz structure allowed by parity is ε^{μνρσ} contracted with the two independent momenta. Each structure is transverse by itself, so the identity holds diagram by diagram:
  - `loop_half` vanishes;
  - every loop group vanishes, also with the photon's helicity fixed.

  The e+ e- checks are therefore consistency checks of the code path, not tests of the loop amplitude.

## MadGraph's `check brs`

```
import model loop_sm_onia-c_mass
check brs g u > etac(1|1S01) u / t t~ b b~ [virt=QCD]
```

The command was run in a scratch directory, since the check writes `TMP_CHECK` into the working directory. It returned

```
INFO: Checking ward identities for process g u > c c~ u [ virt = QCD ] / t t b b
Process [virt=QCD] matrix            BRS               ratio             Result
g u > c c~ u       2.6219477869e+02  1.2052383390e-27  4.5967289853e-30  Passed
```

This is not a test of the bound-state virtual, for two reasons:
- **The bound state is lost.** `process_checks.LoopMatrixElementEvaluator.evaluate_matrix_element` writes the output with the generic exporter, without `export_onia_files`. So the evaluated process is open `g u > c c~ u` at random kinematics.
- **The Born and the loop share the replaced wavefunction.** `setup_ward_check` replaces the first massless `VXXXXX` wavefunction in `helas_calls_ampb_1.f` by k. In a MadLoop output with a Born, that wavefunction is shared by the Born and the loop, so the BRS value 2 Re⟨B(k)|L(k)⟩ vanishes with the tree-level identity B(k) = 0, whatever the loop is. The ratio 4.6e-30 is the product of two double-precision roundings.

`ward.py` separates the two sides instead.

## Results

### Frames

- **Double precision and default mode.** Every frame gives code 110 in double precision and 213 in the default mode. The largest deviations are:

  | Quantity | Double precision | Default mode |
  |---|---|---|
  | Born | 1.3e-13 (the ³S₁ octets `gg_psi8_g`, `uu_psi8_g`; other cases ≤ 1.9e-14) | |
  | finite part | 1.8e-11 (`gg_psi_g`) | 1.5e-11 |
  | 1/ε | 1.6e-11 (`ee_psi_etac`) | |
  | 1/ε² | 3.7e-12 | |
  | poles − prediction | 1.1e-10 (`gu_etac_u`) | 8.2e-11 |

- **Quadruple precision, stable results** (code 120): the identity, the rotation and both generic boosts.
  - The finite part agrees to ≤ 6.9e-15. The exceptions are `ee_etac_a` (1.4e-14, its Born too) and `gg_psi8_g` (2.2e-13).
  - The poles agree to ≤ 8.5e-15, and agree with the prediction to ≤ 1.7e-13 (`gg_psi8_g`; other cases ≤ 6e-14).
- **Quadruple precision, z-boosted frames.** They give code 420 in eight cases (all but `ee_etac_a`): both points and both z boosts, and in `ee_psi_etac` only y = −2.0.
  - The driver prints `##W03 WARNING Contribution ... is unstable` and `onia_loop.f`'s "the reduction of some loop integrals failed (TIRust refuses some at this point) … reported unstable".
  - The finite part is then off by up to 3.1 (`gg_psi_g`, point 1, y = −2.0), or right to 1e-15 when the refused integrals happen not to matter.
  - Double precision serves the same frames to 1e-11. The default mode never needed quadruple precision at these points.
  - This is the class of the known QP refusals of e4f03f1 (one P wave + jet, `references/tirust_traces/pwave_jet_pin_e4f03f1/`), here for S waves in z-boosted frames. The rotated and generically boosted frames, whose incoming partons are not along z, are not affected.
  - The points and the boosts are in `data/frames_*.json`, to reproduce for the TIRust session.

### Ward identity

The values are the largest over targets and points; c0, c1, c2 are normalised as in "Modes".

- **Tree:** √(B(k)/B) ≤ 4.5e-15.
- **`shift`:**
  - double precision: the Born to ≤ 2.2e-15, the finite part to ≤ 5.7e-12 (`gg_psi8_g`; other cases ≤ 3.2e-12), the prediction to ≤ 5.3e-15;
  - quadruple precision: the finite part to ≤ 1.1e-13 (`gg_psi8_g`; other cases ≤ 5.9e-15).
- **`loop_h±` (the test):**
  - double precision: ≤ 1.0e-12 (`gg_psi_g` c0). The cancellation is between loop groups of up to 0.2–1.2 × the largest physical group contribution.
  - quadruple precision: ≤ 4.4e-15 in the three validate gg cases (`gg_psi8_g`, `gg_psi_g`, `gg_etac8_g`, which have massive b and t loops). In the other cases it is ≤ 1e-16, and 1e-33 for the outgoing vectors of `uu_etac_g` and `ee_etac_a`.
  - The QP floor of about 1e-15 in the validate gg cases comes from some double-precision input of the quadruple-precision evaluation. It was not identified. The counterterms are computed in quadruple precision as well (`COMPUTE_INTEGRAND_IN_QP` is forced for onia).
- **`loop_noct`, without the R2 + UV counterterms** (c0; c1):

  | Case | c0 | c1 |
  |---|---|---|
  | `gg_psi_g` | 1.3 | 4e-2 |
  | `gg_psi8_g` | 1.1 | 4e-3 |
  | `gg_etac8_g` | 0.40 | 5e-4 |
  | `gg_etac_g` | 4.1e-3 | 4e-4 |
  | `uu_psi8_g` | 1.2e-2 | 3.5e-3 |

  `gu_etac_u` and `uu_etac_g` give the same as `loop_h+`.
- **`loop_half`, the smallest over targets:** 5.0e-3 (`gu_etac_u`), 2.2e-2 (`gg_etac_g`), 7.1e-2 (`gg_etac8_g`), 0.18 (`uu_etac_g`), 0.21 (`gg_psi_g`), 0.23 (`gg_psi8_g`), 0.73 (`uu_psi8_g`). In the e+ e- cases it is at the rounding, which is structural (see "What the test cannot see").
- **Loop groups, `loop_h+`:** 16 to 275 groups do not vanish, with the largest |V′_j| at 3e-2 to 1.2 of the largest |V_j|. Their sum without the counterterms vanishes in `gu_etac_u` and `uu_etac_g` (≤ 1e-11). It does not vanish in the gg cases and `uu_psi8_g`, where the counterterms cancel it.
- **Loop groups, `loop` (h summed):** the groups vanish one by one for every outgoing vector (the reflection argument), and not for the incoming gluons.

### Runs

There were two runs on 2026-12-09:
- **Frames, 12:28–12:37 UTC.** `frames.py --npoints 3 --qp-points 2 --default-points 3` and a first `ward.py` pass, which had the helicity-summed `loop` only and the quark-current target. Its frames results are `data/frames_*.json`.
- **Ward identity, 12:50–12:59 UTC.** `ward.py --npoints 2 --qp-points 2 --groups --pool 4`, the current version. Its results are `data/ward_*.json`.

Both used three lanes of three cases and at most 12 concurrent drivers. The tables below are `summarize.py data`.

### Frames table (largest deviation from the first frame, stable results)

| Case | Mode | points x frames | Born | finite | 1/eps | 1/eps^2 | poles - prediction | unstable (code) |
|---|---|---|---|---|---|---|---|---|
| ee_etac_a | DP | 3 x 6 | 1.9e-14 | 4.2e-12 | 5.3e-12 | 0.0e+00 | 5.3e-12 | 0 |
| ee_etac_a | QP | 2 x 6 | 1.4e-14 | 1.4e-14 | 1.2e-15 | 0.0e+00 | 1.1e-15 | 0 |
| ee_etac_a | default | 3 x 6 | 1.9e-14 | 4.2e-12 | 5.6e-12 | 0.0e+00 | 5.6e-12 | 0 |
| ee_psi_etac | DP | 3 x 6 | 1.9e-14 | 2.3e-12 | 1.6e-11 | 0.0e+00 | 1.6e-11 | 0 |
| ee_psi_etac | QP | 2 x 6 | 3.1e-15 | 3.3e-15 | 5.1e-15 | 0.0e+00 | 5.3e-15 | pt 0 z boost y=-2.0 420 (fin 9.7e-02), pt 1 z boost y=-2.0 420 (fin 1.5e-14) |
| ee_psi_etac | default | 3 x 6 | 1.9e-14 | 2.8e-12 | 1.3e-11 | 0.0e+00 | 1.3e-11 | 0 |
| gg_etac8_g | DP | 3 x 6 | 1.6e-14 | 6.5e-13 | 1.4e-12 | 1.2e-12 | 2.0e-11 | 0 |
| gg_etac8_g | QP | 2 x 6 | 1.8e-15 | 6.8e-15 | 1.7e-15 | 1.2e-15 | 1.4e-14 | pt 0 z boost y=+1.2 420 (fin 8.3e-03), pt 0 z boost y=-2.0 420 (fin 1.5e-14), pt 1 z boost y=+1.2 420 (fin 6.7e-16), pt 1 z boost y=-2.0 420 (fin 1.0e-01) |
| gg_etac8_g | default | 3 x 6 | 1.6e-14 | 1.0e-12 | 1.4e-12 | 8.6e-13 | 1.9e-11 | 0 |
| gg_etac_g | DP | 3 x 6 | 1.7e-14 | 4.8e-12 | 1.5e-12 | 3.6e-12 | 3.2e-11 | 0 |
| gg_etac_g | QP | 2 x 6 | 1.6e-15 | 1.8e-15 | 1.2e-15 | 1.8e-15 | 2.1e-14 | pt 0 z boost y=+1.2 420 (fin 6.3e-02), pt 0 z boost y=-2.0 420 (fin 2.1e-15), pt 1 z boost y=+1.2 420 (fin 4.2e-15), pt 1 z boost y=-2.0 420 (fin 2.3e-01) |
| gg_etac_g | default | 3 x 6 | 1.7e-14 | 3.4e-12 | 2.0e-12 | 2.5e-12 | 3.8e-11 | 0 |
| gg_psi8_g | DP | 3 x 6 | 1.3e-13 | 1.5e-11 | 1.5e-12 | 2.6e-13 | 1.9e-11 | 0 |
| gg_psi8_g | QP | 2 x 6 | 7.8e-15 | 2.2e-13 | 8.1e-15 | 8.5e-15 | 1.7e-13 | pt 0 z boost y=+1.2 420 (fin 6.5e-01), pt 0 z boost y=-2.0 420 (fin 6.7e-01), pt 1 z boost y=+1.2 420 (fin 6.7e-01), pt 1 z boost y=-2.0 420 (fin 8.8e-01) |
| gg_psi8_g | default | 3 x 6 | 1.3e-13 | 1.5e-11 | 1.5e-12 | 2.2e-13 | 1.9e-11 | 0 |
| gg_psi_g | DP | 3 x 6 | 9.9e-15 | 1.8e-11 | 2.6e-13 | 4.5e-14 | 4.5e-12 | 0 |
| gg_psi_g | QP | 2 x 6 | 6.7e-16 | 6.1e-15 | 9.9e-16 | 9.9e-16 | 1.8e-14 | pt 0 z boost y=+1.2 420 (fin 1.2e-14), pt 0 z boost y=-2.0 420 (fin 6.2e-15), pt 1 z boost y=+1.2 420 (fin 1.3e-15), pt 1 z boost y=-2.0 420 (fin 3.1e+00) |
| gg_psi_g | default | 3 x 6 | 9.9e-15 | 1.0e-11 | 2.9e-13 | 2.3e-14 | 5.1e-12 | 0 |
| gu_etac_u | DP | 3 x 6 | 9.4e-15 | 3.9e-12 | 8.3e-12 | 2.7e-12 | 1.1e-10 | 0 |
| gu_etac_u | QP | 2 x 6 | 2.7e-15 | 1.6e-15 | 2.4e-15 | 1.9e-15 | 2.0e-14 | pt 0 z boost y=+1.2 420 (fin 1.1e-02), pt 0 z boost y=-2.0 420 (fin 1.7e-15), pt 1 z boost y=+1.2 420 (fin 5.3e-15), pt 1 z boost y=-2.0 420 (fin 2.8e-01) |
| gu_etac_u | default | 3 x 6 | 9.4e-15 | 1.9e-12 | 6.5e-12 | 2.3e-12 | 8.2e-11 | 0 |
| uu_etac_g | DP | 3 x 6 | 4.2e-15 | 1.3e-11 | 3.9e-12 | 3.7e-12 | 5.0e-11 | 0 |
| uu_etac_g | QP | 2 x 6 | 8.9e-16 | 8.9e-16 | 1.1e-15 | 7.8e-16 | 1.8e-14 | pt 0 z boost y=+1.2 420 (fin 6.8e-01), pt 0 z boost y=-2.0 420 (fin 4.0e-15), pt 1 z boost y=+1.2 420 (fin 0.0e+00), pt 1 z boost y=-2.0 420 (fin 1.1e+00) |
| uu_etac_g | default | 3 x 6 | 4.2e-15 | 4.6e-12 | 5.4e-12 | 2.9e-12 | 7.0e-11 | 0 |
| uu_psi8_g | DP | 3 x 6 | 1.1e-13 | 1.5e-12 | 9.8e-13 | 2.4e-13 | 7.1e-12 | 0 |
| uu_psi8_g | QP | 2 x 6 | 6.4e-15 | 6.9e-15 | 5.6e-15 | 6.0e-15 | 6.0e-14 | pt 0 z boost y=+1.2 420 (fin 5.3e-01), pt 0 z boost y=-2.0 420 (fin 5.9e-01), pt 1 z boost y=+1.2 420 (fin 9.2e-01), pt 1 z boost y=-2.0 420 (fin 8.3e-01) |
| uu_psi8_g | default | 3 x 6 | 1.1e-13 | 1.6e-12 | 1.1e-12 | 2.5e-13 | 8.2e-12 | 0 |

### Ward table (largest value over targets and points; loop_half: smallest)

loop: target helicity summed on the Born side (trivial for outgoing legs); loop_h+/-: target helicity fixed on the Born side. c0, c1, c2: finite, 1/eps, 1/eps^2 per Born alpha_s/2pi over max(1, |c_i|).

| Case | Targets | Prec. | tree sqrt(B(k)/B) | shift: Born, finite, 1/eps, 1/eps^2, pred. | loop: c0, c1, c2 | loop_h+: c0, c1, c2 | loop_h-: c0, c1, c2 | loop_noct: c0, c1, c2 | loop_half: c0, c1 | unstable |
|---|---|---|---|---|---|---|---|---|---|---|
| ee_etac_a | a (leg 4), e+ e- current (gamma*) | DP | 9.6e-16 | 2.2e-15, 6.6e-15, 1.1e-14, 0.0e+00, 0.0e+00 | 8.9e-15, 2.0e-14, 0.0e+00 | 1.1e-15, 5.4e-15, 0.0e+00 | 3.0e-15, 6.8e-15, 0.0e+00 | 4.3e-15, 9.7e-15, 0.0e+00 | 7.7e-16, 2.7e-15 | 0 |
| ee_etac_a | a (leg 4), e+ e- current (gamma*) | QP | - | 2.2e-15, 0.0e+00, 1.6e-30, 0.0e+00, 0.0e+00 | 8.0e-33, 9.6e-33, 0.0e+00 | 6.8e-34, 4.6e-33, 0.0e+00 | 4.1e-33, 7.9e-33, 0.0e+00 | -, -, - | -, - | 0 |
| ee_psi_etac | e+ e- current (gamma*) | DP | 1.9e-16 | 3.3e-16, 3.4e-15, 5.5e-15, 0.0e+00, 0.0e+00 | 1.4e-15, 1.1e-14, 0.0e+00 | -, -, - | -, -, - | 1.4e-15, 1.1e-14, 0.0e+00 | 1.4e-15, 9.6e-15 | 0 |
| ee_psi_etac | e+ e- current (gamma*) | QP | - | 3.3e-16, 0.0e+00, 7.9e-31, 0.0e+00, 0.0e+00 | 2.6e-34, 3.4e-33, 0.0e+00 | -, -, - | -, -, - | -, -, - | -, - | 0 |
| gg_etac8_g | g (leg 1), g (leg 2), g (leg 4) | DP | 1.8e-15 | 6.7e-16, 6.6e-14, 3.8e-14, 3.2e-15, 3.6e-15 | 2.2e-14, 1.5e-15, 6.8e-16 | 2.2e-14, 4.5e-15, 1.7e-15 | 3.1e-14, 1.2e-14, 1.8e-15 | 4.0e-01, 5.3e-04, 1.3e-15 | 7.1e-02, 6.8e-04 | 0 |
| gg_etac8_g | g (leg 1), g (leg 2), g (leg 4) | QP | - | 6.7e-16, 4.4e-15, 1.0e-15, 7.9e-16, 3.6e-15 | 9.1e-18, 1.5e-17, 2.0e-34 | 4.9e-16, 2.7e-17, 4.6e-18 | 7.8e-16, 2.1e-17, 4.6e-18 | -, -, - | -, - | 0 |
| gg_etac_g | g (leg 1), g (leg 2), g (leg 4) | DP | 1.1e-16 | 2.2e-16, 1.8e-14, 4.7e-14, 5.5e-15, 3.6e-15 | 8.9e-15, 2.7e-15, 7.0e-16 | 1.8e-14, 7.2e-15, 5.8e-15 | 3.1e-14, 1.8e-14, 5.2e-15 | 4.1e-03, 3.9e-04, 5.8e-15 | 2.2e-02, 4.0e-03 | 0 |
| gg_etac_g | g (leg 1), g (leg 2), g (leg 4) | QP | - | 2.2e-16, 1.1e-15, 5.7e-16, 2.0e-16, 3.6e-15 | 1.7e-17, 3.2e-17, 5.5e-34 | 2.6e-17, 3.8e-17, 9.2e-18 | 9.8e-17, 3.8e-17, 9.2e-18 | -, -, - | -, - | 0 |
| gg_psi8_g | g (leg 1), g (leg 2), g (leg 4) | DP | 4.5e-15 | 6.7e-16, 5.7e-12, 6.0e-13, 7.9e-16, 5.3e-15 | 1.6e-14, 3.2e-14, 1.0e-16 | 1.0e-13, 8.8e-14, 3.4e-16 | 1.8e-13, 1.6e-13, 1.1e-15 | 1.1e+00, 4.0e-03, 2.9e-16 | 2.3e-01, 3.3e-02 | 0 |
| gg_psi8_g | g (leg 1), g (leg 2), g (leg 4) | QP | - | 6.7e-16, 1.1e-13, 1.0e-15, 5.9e-16, 5.3e-15 | 1.7e-17, 2.2e-17, 1.1e-34 | 4.4e-15, 8.2e-17, 1.5e-17 | 4.4e-15, 8.2e-17, 1.5e-17 | -, -, - | -, - | 0 |
| gg_psi_g | g (leg 1), g (leg 2), g (leg 4) | DP | 4.1e-16 | 5.6e-16, 3.2e-12, 1.4e-13, 5.9e-16, 3.6e-15 | 2.6e-14, 1.1e-15, 9.0e-17 | 1.0e-12, 2.2e-14, 1.1e-15 | 9.9e-13, 2.3e-14, 1.0e-15 | 1.3e+00, 4.0e-02, 1.8e-16 | 2.1e-01, 3.4e-02 | 0 |
| gg_psi_g | g (leg 1), g (leg 2), g (leg 4) | QP | - | 5.6e-16, 5.9e-15, 7.9e-16, 5.9e-16, 3.6e-15 | 1.6e-16, 3.0e-17, 1.3e-34 | 1.6e-15, 6.8e-17, 2.4e-17 | 9.8e-16, 8.4e-17, 2.4e-17 | -, -, - | -, - | 0 |
| gu_etac_u | g (leg 1) | DP | 1.6e-16 | 2.2e-16, 8.0e-15, 1.8e-14, 8.0e-15, 1.8e-15 | 1.3e-15, 5.7e-15, 1.8e-15 | 4.1e-15, 7.9e-15, 7.3e-15 | 7.6e-15, 7.5e-15, 4.8e-15 | 4.1e-15, 7.1e-15, 7.3e-15 | 5.0e-03, 6.0e-03 | 0 |
| gu_etac_u | g (leg 1) | QP | - | 2.2e-16, 2.2e-16, 1.9e-16, 3.1e-16, 1.8e-15 | 1.1e-17, 1.2e-17, 9.8e-34 | 6.3e-18, 1.2e-17, 2.5e-20 | 1.1e-17, 2.3e-18, 2.5e-20 | -, -, - | -, - | 0 |
| uu_etac_g | g (leg 4) | DP | 1.4e-16 | 4.4e-16, 1.6e-14, 4.4e-14, 1.5e-14, 3.6e-15 | 7.2e-15, 2.6e-15, 4.0e-15 | 3.4e-13, 1.8e-13, 2.7e-13 | 3.7e-13, 1.3e-13, 2.5e-13 | 3.4e-13, 1.0e-13, 1.1e-13 | 1.8e-01, 3.7e-02 | 0 |
| uu_etac_g | g (leg 4) | QP | - | 4.4e-16, 0.0e+00, 4.1e-16, 3.1e-16, 3.6e-15 | 1.4e-32, 7.0e-33, 6.5e-33 | 1.1e-33, 0.0e+00, 1.8e-19 | 8.7e-34, 0.0e+00, 1.8e-19 | -, -, - | -, - | 0 |
| uu_psi8_g | g (leg 4) | DP | 1.3e-15 | 8.9e-16, 8.5e-15, 5.7e-14, 7.8e-16, 4.4e-15 | 1.0e-15, 6.7e-15, 3.2e-16 | 2.1e-15, 2.5e-14, 4.5e-15 | 5.4e-15, 1.9e-14, 7.7e-15 | 1.2e-02, 3.5e-03, 4.5e-15 | 7.3e-01, 2.3e+00 | 0 |
| uu_psi8_g | g (leg 4) | QP | - | 8.9e-16, 0.0e+00, 7.3e-16, 7.8e-16, 4.4e-15 | 1.4e-33, 1.3e-33, 1.6e-34 | 7.0e-17, 9.1e-17, 3.5e-17 | 7.0e-17, 9.1e-17, 3.5e-17 | -, -, - | -, - | 0 |

### Loop-group table (DP, first point, counterterms dropped)

max_j |V'_j| / max_j |V_j| and the number of groups with |V'_j| > 1e-10 max |V_j|; sum: sum_j V'_j (finite, 1/eps) per Born alpha_s/2pi.

| Case | Target | groups | loop (h summed): max ratio, nonzero, sum | loop_h+: max ratio, nonzero, sum |
|---|---|---|---|---|
| ee_etac_a | a (leg 4) | 10 | 8.3e-16, 0, 5.7e-15 / 1.3e-15 | 7.2e-16, 0, 5.6e-15 / 1.8e-15 |
| ee_etac_a | e+ e- current (gamma*) | 10 | 2.9e-15, 0, 2.2e-14 / 9.7e-15 | - |
| ee_psi_etac | e+ e- current (gamma*) | 100 | 6.2e-16, 0, 3.5e-14 / 1.1e-14 | - |
| gg_etac8_g | g (leg 1) | 299 | 3.7e-03, 78, 1.3e-12 / 4.9e-15 | 4.2e-02, 148, 9.1e+00 / 1.6e-03 |
| gg_etac8_g | g (leg 2) | 299 | 5.9e-03, 78, 7.6e-13 / 2.1e-14 | 1.2e-01, 148, 3.1e+01 / 6.9e-03 |
| gg_etac8_g | g (leg 4) | 299 | 1.7e-15, 0, 3.6e-13 / 8.5e-15 | 1.8e-01, 148, 2.7e+01 / 7.2e-03 |
| gg_etac_g | g (leg 1) | 245 | 4.2e-02, 89, 5.1e-14 / 2.8e-14 | 1.5e-01, 151, 1.5e-01 / 1.6e-03 |
| gg_etac_g | g (leg 2) | 245 | 5.4e-02, 89, 1.0e-13 / 4.9e-14 | 1.9e-01, 151, 2.3e-01 / 7.0e-03 |
| gg_etac_g | g (leg 4) | 245 | 1.1e-15, 0, 1.5e-14 / 1.3e-14 | 2.1e-01, 151, 4.9e-02 / 6.9e-03 |
| gg_psi8_g | g (leg 1) | 299 | 9.5e-04, 135, 1.1e-12 / 3.4e-13 | 1.7e-01, 275, 2.6e+01 / 5.1e-02 |
| gg_psi8_g | g (leg 2) | 299 | 6.5e-04, 135, 1.6e-12 / 4.0e-13 | 1.7e-01, 275, 6.6e+01 / 1.9e-02 |
| gg_psi8_g | g (leg 4) | 299 | 2.9e-16, 0, 1.2e-12 / 2.6e-13 | 2.6e-01, 273, 6.9e+00 / 6.0e-04 |
| gg_psi_g | g (leg 1) | 299 | 2.9e-02, 55, 3.8e-14 / 1.9e-15 | 1.3e-01, 99, 4.8e+00 / 7.1e-01 |
| gg_psi_g | g (leg 2) | 299 | 3.8e-02, 55, 5.3e-14 / 1.3e-14 | 2.0e-01, 99, 3.3e+00 / 4.8e-01 |
| gg_psi_g | g (leg 4) | 299 | 1.2e-14, 0, 2.5e-14 / 4.0e-15 | 2.1e-01, 99, 6.1e-01 / 8.9e-02 |
| gu_etac_u | g (leg 1) | 65 | 6.1e-03, 14, 8.3e-14 / 1.2e-14 | 2.8e-02, 16, 3.4e-13 / 6.8e-14 |
| uu_etac_g | g (leg 4) | 65 | 2.4e-15, 0, 1.1e-13 / 3.4e-14 | 3.1e-01, 16, 7.2e-12 / 1.3e-12 |
| uu_psi8_g | g (leg 4) | 65 | 6.2e-16, 0, 6.5e-14 / 5.1e-15 | 1.2e+00, 62, 7.9e-01 / 1.6e-02 |

revisions (repository, TIRust): [('16d04046cc', 'e4f03f1b015532e1ce763509f7be909dc26cdfd3')]
