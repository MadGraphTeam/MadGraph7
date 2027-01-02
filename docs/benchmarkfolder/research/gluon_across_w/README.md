# Loops with a gluon across a W, Z, photon or Higgs boson, in processes with bound states

For `[virt=QCD]`, `LoopAmplitude.filter_loop_for_perturbative_orders` (`madgraph/loop/loop_diagram_generation.py:508`) drops every
loop with a particle that has no QCD coupling. That includes the loops in which a gluon connects two quark lines across an
electroweak boson. They have the coupling orders of the other loops. MadLoop prints only "Some loop diagrams ... are discarded
because they are not pure (QCD)-perturbation". The problem was found in `../bc_octet_decay`. This folder finds how far it reaches.

**Since 2027-01-02 MadLoop keeps these loops with bound states** (docs/onia_loop.md). "Default" below is MadLoop up to
0714979dac. `gxfilter.py`, `compare.py`, `survey.py` and `recheck/mutate.py` (its test is gone) need such a checkout to
reproduce it: `gxfilter.py` takes the filter it finds as the default.
The checks of the new code, and where it departs from the recommendation below, are in `kept/README.md`.

## Outcome

- **The rule.** A process is hit when its Born has an electroweak propagator between two quark lines. The warning is then always
  printed. An external W, Z, photon or H, or one that couples to leptons, is harmless. (Except two bosons joined by a lepton line,
  as the photons of e+ e- > Jpsi Upsilon with `QED=4`; found later.)
- **The stock model is hit too, with S waves, and the poles can fail.** `u d~ > Jpsi(1|3S11) c s~`: the default 1/eps is wrong by up to
  15.6 and the finite part by up to 173 (units: Born alpha_s/(2 pi)). `u s > Bc+(1|1S01) d b`: by 0.5 and 18. `z > Bc+(1|1S01) Bc-(1|1S01)`
  through a Z: by 23 and 177. With V_cb also `Bc+(1|1S01) > etac(1|1S01) u d~`: by 0.05 and 2.3.
- **Often the poles are right and only the finite part is wrong.** In all tested S waves + one gluon the pole check passes, and the finite
  part is off by 0.001 to 36. Nothing but the generic warning tells the user.
- **With these loops kept, the virtual is complete for W exchange** at zero W width (in c s~ g without the penguins, section 3): the poles are right, unitary and Feynman
  gauge agree to all digits, and the large logarithm of M_W is the known one. No R2 or UV counterterm is missing.
- **The width is missing in the loop.** Loop propagators have the real mass. With `DECAY 24` nonzero the poles fail near the
  W resonance. Use zero width, or (S waves) the complex-mass scheme.
- **Only the loops with a gluon next to the boson may be kept.** The loops with the boson alone on one line are electroweak
  corrections. They need counterterms that the model lacks.
- **No process of docs/benchmarkfolder was hit at cb219ada02.** Since 52bd8b542b its report has the u d~ g decays of `../bc_octet_decay`,
  which are hit, and says so.
- **Found on the way, not related:** in the complex-mass scheme the P-wave virtual was wrong (`g g > chic0(1|3P01)`, see below). Fixed in df7b121657.

## Setup

- MadGraph `onia_loop` at cb219ada02, TIRust pin e4f03f1, reduction 9. Scratch copies of `loop_sm_onia` (read-only repository):
  `c_mass` as it is, and with V_cb (`../bc_octet_decay/make_model.py`). `/ t t~` in all processes, unless noted.
- `gxfilter.py` replaces the filter in memory and logs what it drops. `cross:` keeps the loops with a gluon and the boson. Plain keeps all.
- m_c = 1.55, m_b = 4.7 GeV. Widths of W, Z, H are 0 and mu_R = sqrt(s) (the mass, for a decay), unless noted. Productions: 2 points at 20 GeV and 2 at 150 GeV.
  Decays: 2 points at rest. DP: default mode. QP: `CTModeRun` 4. Each difference was also taken at 2 mu_R.

## 1. Classes

Generated diagrams only (`survey.py`, `data/survey_*.json`). "cross": a gluon next to the boson. "line": the boson alone on one line.

| Process (model) | Warning | Loops left | Dropped cross | Dropped line |
|---|---|---|---|---|
| u d~ > c b~ state + g, 12 states: S, P, [1], [8] (V_cb) | yes | 26 | 28 | 0 |
| c b~ state > u d~ g, 6 states; u g > state d (V_cb) | yes | 26 | 28 | 0 |
| the same without the gluon (V_cb) | yes | 2 | 4 | 0 |
| c s~ > B*c+ g, B*c+ > c s~ g (V_cb) | yes | 26 | 28 | 11 |
| u d~ > B*c+ g g (V_cb) | yes | 380 | 256 | 0 |
| u d~ > B*c+ a (V_cb) | yes | 22 | 28 | 0 |
| Bc+ > etac u d~ (V_cb) | yes | 148 | 72 | 0 |
| u d~ > Jpsi c s~, u s > Jpsi d c (stock) | yes | 148 | 72 | 0 |
| u s > Bc+ d b, u d~ > Bc+ b s~ (stock) | yes | 74 | 36 | 0 |
| u u~ > charmonium + g, u g > Jpsi u, Jpsi > u u~ g, `QED=2 QCD=1` (stock) | yes | 96 | 56 (photon 28, Z 28) | 77 |
| u u~ > Jpsi, `QED=2 QCD=0` (stock) | yes | 4 | 8 | 7 |
| b b~ > chic0 g, chib0 > c c~ g, `QED=2 QCD=1` (stock) | yes | 126 | 84 (photon, Z, H 28 each) | 77 |
| Jpsi(1\|3S18) > u u~, `QED=2 QCD=2`: Born with QCD and photon/Z (stock) | yes | 17 | 8 | 7 |
| u u~ > Bc+ Bc-, `QED=2 QCD=2` (stock) | yes | 586 | 252 | 130 |
| g g > Jpsi Jpsi, g g > Jpsi c c~, `QED=2 QCD=2` (stock) | yes | 3816 | 1536 | 1920 |
| e+ e- > Jpsi c c~, Jpsi etac, `QED=4 QCD=0` (stock) | yes | 280 | 368 | 668 |
| z > Jpsi c c~, `QED=3 QCD=0` (stock) | yes | 128 | 160 | 196 |
| z > Bc+ Bc-, `/ a h`, `QED=3 QCD=0` (stock; from its generation log) | yes | 20 | 24 | 33 |
| the last ones with the default orders; u u~ > Jpsi g; Jpsi(1\|3S18) > u u~ | no | | 0 | 0 |
| g g > Bc+ b c~, g g > Bc+ Bc-, e+ e- > Jpsi g g, a a > Bc+ Bc- | no | | 0 | 0 |
| e+ ve > Jpsi c s~, w+ > Jpsi c s~, w+ > Bc+ b s~, u d~ > Jpsi w+ (g), h > Jpsi c c~ | no | | 0 | 0 |
| e+ ve > B*c+ g, B*c+ > e+ ve g, B*c+ > w+ g (g), Bc+ > w+ u u~, Bc+ > Jpsi e+ ve (V_cb) | no | | 0 | 0 |

- Without explicit orders MadGraph takes the pure QCD Born where there is one. So the photon, Z and H classes need explicit
  `QED=` orders. The W classes do not: there is no other Born.
- Loop-induced: `u d~ > B*c+(1|3S18) [sqrvirt=QCD]` has no tree by colour. Its whole one-loop amplitude is the gluon across the W.
  By default the output stops with an `IndexError`. With the loops kept the result is finite and nonzero, the same in both gauges
  (`data/induced.json`). `[virt=QCD]` refuses such processes (seen for `B*c+(1|3S18) a`)
  and points to `[sqrvirt=QCD]`.

## 2. Which dropped loops matter

Kept (cross) minus default, QP. "1/eps default": computed minus `ONIA_IR_POLES`, as generated. With the loops kept all poles agree, to
8e-12 or better. 1/eps^2 is always right. The four (two) values are 20 GeV, 20 GeV, 150 GeV, 150 GeV (two points at rest).

| Process | Finite part, kept - default | 1/eps default |
|---|---|---|
| u d~ > B*c+(1\|3S11) g | +6.693, +0.070, -8.859, +2.182 | right |
| u d~ > B*c+(1\|3S18) g | +1.541, +5.224, -1.616, -15.016 | right |
| u d~ > Bc+(1\|1S08) g | +1.017, +3.489, -1.596, -14.669 | right |
| u d~ > Bc1H+(1\|3P11) g | +6.667, +0.137, -0.920, +2.347 | -0.987, -0.017, +0.498, +0.119 |
| u g > B*c+(1\|3S11) d (t channel) | -2.272, -0.001, +0.608, +0.360 | right |
| u g > B*c+(1\|3S18) d (t channel) | +0.090, +1.241, +0.153, +35.632 | right |
| B*c+(1\|3S11) > u d~ g | -0.458, -5.206 | right |
| Bc+(1\|1S08) > u d~ g | -0.509, +0.942 | right |
| B*c+(1\|3S11) > c s~ g | -0.485, -6.984 | right |
| Bc+(1\|1S08) > c s~ g | -2.997, -2.371 | right |
| Bc1H+(1\|3P11) > c s~ g | +3.280, +2.214 | +0.091, +0.0003 |
| u d~ > B*c+(1\|3S11) | 0, 0 | right |
| u u~ > Jpsi(1\|3S11) g, photon/Z (stock) | +0.216, +0.001, +0.029, +0.003 | right |
| u u~ > Jpsi(1\|3S18) g, photon/Z (stock) | +2.135, +5.262, -2.095, -9.740 | right |
| Upsilon(1\|3S11) > c c~ g, photon/Z/H (stock) | +1.282, +3.689 | right |
| **u d~ > Jpsi(1\|3S11) c s~ (stock)** | -3.919, -35.517, -78.887, -75.582 | +0.297, +2.890, +8.822, +4.435 |
| **u s > Bc+(1\|1S01) d b (stock, t channel)** | +18.467, +9.789, +1.088, -0.189 | -0.354, -0.058, +0.496, +0.0001 |
| **z > Bc+(1\|1S01) Bc-(1\|1S01), `/ a h`, `QED=3 QCD=0` (stock)** | -176.94 | +23.208 |
| u d~ > Bc+(1\|1S01) g, u d~ > B*c2+(1\|3P21) g, Bc+(1\|1S01) > u d~ g | Born = 0 (1e-40) | - |

| **Bc+(1\|1S01) > etac(1\|1S01) u d~ (V_cb; 7 points, `recheck/`)** | -1.96 to +2.33 | -0.021 to +0.018 |

(Bc+(1|1S01) > u d~ g was not run; its Born vanishes as in the crossed process. The 150 GeV points of u d~ > Jpsi c s~ have code 420 in QP;
DP gives the same numbers with code 213.)

Why, per class. Take the trace of the colour matrices on each closed or projected quark line.

- **No gluon in the Born, bound state on one line** (u d~ > B*c+, Jpsi > u u~): one gluon across gives Tr(T^a) = 0 on a singlet
  line. The dropped loops vanish. For an octet the Born vanishes.
- **An internal gluon in the Born** (Bc+ > etac u d~: the gluon to the spectator c): the dropped loops do not vanish. Both gluons can end on the
  light line, Tr(T^a T^b) != 0. An earlier version of this file said they vanish by colour. That was wrong, see "Second check".
- **A real gluon, singlet**: in the Born it comes from the light line only. In a dropped loop it can come from the heavy line, next to the
  virtual one: Tr(T^a T^b) T^a = T^b/2, which interferes. For an S wave at threshold the soft virtual gluon decouples from the
  singlet pair, so no pole. In the P wave it does not (P[1] -> S[8]), and the 1/eps fails.
- **A real gluon, octet**: in the Born it comes from the heavy line and the light pair is a singlet. In a dropped loop the light line
  has the real and the virtual gluon, Tr(T^a T^b) != 0. S wave: finite only. P wave: P[8] -> S[1] poles (`../bc_octet_decay`).
- **A heavy pair from a virtual gluon** (Jpsi c s~, Bc+ d b): the gluon can come from either line, so the two lines are not
  colour singlets in the Born. The soft gluon between them has a pole already for S waves.
- **The bound states take one quark from each line** (z > Bc+ Bc-; e+ e- > Jpsi etac with `QED=4`, not run): all quarks are in one colour
  trace, C_F for the gluon across. Finite part and pole, without any real gluon.
- **Born = 0**: the u d~ current is conserved, and 1S0[1] couples to the W as its momentum. A virtual W does not give spin 2 (3P2[1]).
  The interference vanishes too. The first contribution is the square of the dropped loops.

## 3. Is the virtual with the loops kept complete?

For the W with V_cb or in the stock model: yes, at zero width.

- **UV and R2, by power counting.** Feynman gauge: the smallest kept loop is a box with two quark propagators, rank 2. It needs rank 4 to
  diverge, and R2 comes only with a UV divergence. Goldstone and Higgs boxes are the same. So there is no counterterm
  and no R2. In the unitary gauge the W adds two powers and single boxes diverge. The sum over the attachments on one line
  cancels this, by the Ward identity of the W.
- **Gauge.** Feynman (Goldstones kept, model of b5ac842a75) minus unitary, finite part, QP: at most 1.4e-14 for u d~ > B*c+(1|3S11) g, u d~ > Bc1H+(1|3P11) g,
  and with massive c: B*c+(1|3S11), Bc+(1|1S08), Bc1H+(1|3P11) > c s~ g, and for photon/Z/H: Upsilon > c c~ g. In the last four the Goldstones
  couple (108 loops instead of 54, for Upsilon 248 instead of 186). With u d~ only the W propagator changes, from rank 5 to 3.
  This tests the kept loops, not the need for them: the default loops alone are also the same in both gauges (4e-15, 7e-15). Without the 28 kept
  Goldstone loops the comparison fails, by 1e-4 to 2e-3.
- **mu_R.** From mu to 2 mu, kept minus default changes by exactly (its 1/eps) x ln 4, so by 0 where the poles are right. No UV pole is left.
- **The large logarithm** (`heavyw.py`), independent of MadLoop. For M_W -> infinity the loops are the operator T^a x T^a with the
  coefficient -6 (alpha_s/4 pi) ln M_W^2. Predicted slope in ln M_W^2 for u d~ > B*c+(1|3S11) g: 0.872542 and 0.005441 at two points.
  Measured between M_W of about 0.5, 1, 2 and 4 TeV: 0.865431, 0.870517, 0.871973 and 0.005378, 0.005423, 0.005436. This tests sign, colour and size.
- **Frames** (u d~ > B*c+(1|3S11) g). Boosted points give the same virtual to 13 digits. The gluon polarisations then change by a multiple of its momentum.
- **Another reduction** (`relmom.py`). CutTools fails at threshold for the default loops too (`docs/onia_loop.md`). With a relative momentum of
  0.65 GeV it agrees with TIRust to 3e-11 in QP. In DP CutTools is off by up to 2e-4 on the kept loops, IREGI by up to 1.4 (code 410).
- **DP.** TIRust's default mode agrees with QP to 2e-7 or better in the unitary gauge. Feynman gauge, 3P1 > c s~ g: 2e-5, with a stable code (213).

What is missing or must be respected:

- **The width in the loop.** Outside the complex-mass scheme the loops have `DCMPLX(MDL_MW)`, the tree has M_W and the width.
  u d~ > Bc1H+(1|3P11) g with the physical width, 1/eps computed minus predicted at the first point:

  | sqrt(s) in GeV | 20 | 78 | 80.42 | 83 | 150 |
  |---|---|---|---|---|---|
  | kept, width in the tree | 4e-5 | 3.0 | -4.9e4 | -2.6 | -2e-4 |
  | kept, width 0 | 0 | 2e-13 | -7e-7 | 1e-13 | 5e-13 |
  | default, width in the tree | -0.99 | -17.5 | -1.2 | +16.1 | +0.50 |

  In the complex-mass scheme the loop has the width too. S waves with the loops kept and the physical widths: u d~ > Jpsi(1|3S11) c s~ at
  80.42 GeV, first point: 1/eps right to 1e-14 (without the scheme: off by 0.019); u s > Bc+(1|1S01) d b at 20 to 150 GeV: right to 2e-13.
  A W in the t channel has no width in the tree either, so nothing is missing there.
- **The complex-mass scheme with P waves.** An unaffected process, `g g > chic0(1|3P01)` without any width, gives there 1/eps = -8.07, -8.19 and
  1/eps^2 = -7.06, -4.93 at two boosts, for -9 and -6, with stable codes (213, 120). Outside that scheme it is right. Also, the kept loops
  do not compile there for a P wave in the unitary gauge (`EP_FFV2L1_3.f`, `.NE.` between `EP_DUAL` and `REAL(16)`). Both come from one error
  (the loop routines took the complex masses for dual numbers), fixed in df7b121657. The kept loops were not run again there.
- **Forced QP (`CTModeRun` 4) fails at some points** of the processes with four quarks, with or without the kept loops, always with code 420.
  u d~ > Jpsi(1|3S11) c s~ at 80.42 GeV, second point (`data/unstable_point_wpsi_cs.json`): 1/eps^2 = 189.5 for -4. Also at two of the new points of the
  second check (35 and 250 GeV), and at 3 of 10 points of Bc+ > etac u d~. The default mode (DP) is right there, with code 213: with the loops kept the poles agree to
  2e-10, except at one Bc+ > etac u d~ point (code 420 in DP too). The cause was not followed up.
- **The boson alone on one line** ("all"). Keeping these too breaks the poles: B*c+ > c s~ g by 0.25 and 2.43 (penguins without
  the top and without off-diagonal counterterms), u u~ > Jpsi(1|3S18) g by 9 to 1000 (soft photons, electroweak UV poles),
  u u~ > Jpsi(1|3S11) g by 4e-8. In c s~ g the penguins have the order alpha_s of the other loops, so even with the cross loops kept the order alpha_s
  of that decay is not complete. `mg_keepw.py` of `../bc_octet_decay` keeps the W ones; for u d~ g there are none, so its results stand.
- **Photons across.** A soft photon across gives QED poles times the QCD Born, if there is one. They cancel for a neutral S-wave state. For
  Bc or P waves they need not, and `ONIA_IR_POLES` does not have them. Run later, see `kept/README.md`.

## 4. Processes of docs/benchmarkfolder

None is hit. Evidence:

- The 19 `c_mass` cases of `tools/onia_loop_validate.py` (the processes of `commands/`) and 53 more `[virt=QCD]` processes, as written in
  `benchmark.typ`, `research/*` and `docs/onia_loop.md`, and 3 with `lepton_masses` (positronium), generated here: no warning, 0 loops dropped
  (`data/survey_bench.json`, `survey_lepton.json`). Two more (a bound state in a 2 -> 2 initial state) are refused by MadGraph.
  This is the state of cb219ada02, without the later `research/bc_octet_decay`.
- 6 loop-induced ones: none (`survey_induced.json`). The others have `QED=0`, or `QED=1` with an external photon: no room for a boson in the loop.
- No file under `docs/` contains the text of the warning.
- The ones with a W or Z are `e+ ve > Jpsi(1|3S11) c s~`, `e+ ve > chic0(1|3P01) c s~`, `e+ e- > ...`: the boson couples to leptons.
- Not generated: `g g > Jpsi(1|3P28) Jpsi(1|3P18) g` (pure QCD Born) and `e+ e- > chic0 chic2 hc` (the photon or Z couples to the leptons).
  Repeats with b instead of c, or a charge conjugate, were generated only in part.

## Recommendation

1. In processes with bound states, keep the loops with a gluon next to a W (and its Goldstone). Leave the filter as it is for
   ordinary processes, and leave the "line" loops out.
2. For photon, Z and H keep the default, but say in a warning that names the bound-state process that the finite part is incomplete.
   Z and H cross loops passed the same checks and could be kept when the Born has no pure QCD part.
3. With the loops kept: require zero width of the boson or the complex-mass scheme (for P waves with the fix df7b121657).
4. Until then, treat the generic warning as an error for bound states. `ONIA_IR_POLES` does not catch the S-wave + gluon cases.

## Second check

By a second agent, which tried to refute the above (`recheck/`): its own filter and evaluation script, outputs from an empty folder.

- **The records are reproduced**: u d~ > B*c+(1|3S11) g, u d~ > Bc1H+(1|3P11) g, B*c+(1|3S11) and Bc1H+(1|3P11) > c s~ g, u d~ > Jpsi(1|3S11) c s~, default and kept:
  the same finite parts in every digit. Two new points per process confirm the pattern. Largest: u d~ > Jpsi c s~ at 250 GeV, finite part -172.8, 1/eps +15.6.
- **One error found.** Bc+(1|1S01) > etac(1|1S01) u d~ was listed as vanishing by colour, without a run. In DP at 10 points the default 1/eps is off by 3e-4 to 0.047.
  At the 9 points that are stable with the loops kept, it then agrees to 7e-11, and the finite part changes by -2.0 to +2.3.
- **Colour** (`colour.py`, explicit matrices): a real gluon, singlet or octet: 1/6 of the Born for the two attachments named in section 2, 0 for all others and for the
  three-gluon vertex. z > Bc+ Bc-: 4/3.
- **Large logarithm at new points** (35 GeV, 12 GeV twice): predicted 0.167091, 0.122769, 0.744994; measured at the largest M_W 0.166944, 0.122761, 0.744955. The default
  loops alone: 0. The amplitudes of `heavyw.py` reproduce the Born of MadLoop up to a constant and obey the gluon Ward identity.

## Not checked

- No comparison with an independent calculation of the finite parts. Gauge, scale, logarithm, frame and reduction are consistency checks.
- Numbers only for the processes of section 2. 1P1[1], 3P0, e+ e- at `QED=4`, g g at `QED=2`, and Bc pairs through photons were only generated.
  So were the processes with two gluons (u d~ > B*c+ g g), where the poles may fail for S waves too.
- The real emission and the FKS side. `[QCD]` uses the same filter.

## Files

| File | Contents |
|---|---|
| `env.sh`, `common.py` | environment; cases, variants, generation, build |
| `gxfilter.py`, `mg_keep.py` | the filter in memory; `bin/madgraph` with it |
| `survey.py` | section 1 and 4 |
| `compare.py`, `run_cmp.sh`, `jobs1.txt`, `jobs2.txt`, `jobs3.sh`, `jobs4.txt` | section 2, gauge, mu_R |
| `heavyw.py`, `relmom.py`, `extras.py`, `induced.py` | logarithm; other reductions; frames and widths; loop-induced |
| `summary.py`, `summary.json`, `logs/tables.txt` | all numbers |
| `recheck/` | the second check: `sk_mg.py` (filter), `sk_run.py`, `sk_dp.py`, `sk_points.py`, `sk_heavyw.py`, `ward.py`, `colour.py`, `mutate.py` (the unit test of the warning), `results.json`, `logs/` |
| `data/`, `logs/` | records with momenta; printed results, MadGraph logs in `logs/generation/` |

Models: `make_model.py REPO $GXW/models`, and the same on `git archive origin/onia_loop models/loop_sm_onia` for `$GXW/models_fix`.
The runs were launched in steps. The MadGraph outputs were deleted.
