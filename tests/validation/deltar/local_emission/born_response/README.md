# Born response B·K_PY of the ordinary MC@NLO-Δ reference (first S-shower emission)

The [direct comparison](COMPARISON.md) combines this recorder with
the hard integrand, including Higgs production. It supersedes the
finite-coupling estimates of M used for the pilot numbers below.

This directory measures the leading-order Born-response coefficient B·K_PY independently, in

    σ_Δ(pT(pair) > c)  →  λ^{b+1} [ H(c) + B·K(c) ],      H = R − M

(toy-model note `docs/MCatNLO_Delta_toy_model_v009.pdf`, Eqs. 43–54).

- **What is measured.** B·K(c) is the O(α_s) coefficient of the first Pythia emission on S
  events, measured on a **true Born sample** with the **native Δ S start-scale law**.
- **Setup.** It matches `local_radiation/runs/{top,dy}_d4`: pp at 13 TeV, NN23NLO, fixed
  α_s = 0.118λ, λ^{b+1} stripped. All numbers are pb at α_s = 0.118, the units of R in
  `local_radiation/ref_limit`.
- **Contents.** Code, tests, the generated tables in `results/`, and this note.
  - Scratch, private MG clones and samples live in `local_radiation/born_response/`.
  - Read only: `local_radiation/build/fixed.cc`, `local_radiation/ref_limit/{data,out}` and
    `local_radiation/runs/*_d4`. None of them was modified.

**Headline (pSet 13 = production, 15 = matched, fz = PDFs frozen at μF = max(2, H_T/2)).**

- Recommended values use the native start-scale law measured at λ = 2⁻⁸.
- B·K errors are statistical. The (B·K−M)/R error also includes the `ref_limit` H error,
  which dominates it.

| | B·K p13 | B·K p15 | B·K p13fz | B·K p15fz | (B·K−M)/R p13 | (B·K−M)/R p15fz |
|---|---|---|---|---|---|---|
| top >30 | 478.99 ± 0.83 | 468.54 ± 0.81 | 462.65 ± 0.81 | 452.85 ± 0.80 | +7.49% ± 0.37 | +2.15% ± 0.37 |
| top >50 | 233.32 ± 0.55 | 228.01 ± 0.54 | 227.37 ± 0.54 | 221.52 ± 0.53 | +5.18% ± 0.48 | +1.28% ± 0.48 |
| DY >30 | 68.26 ± 0.39 | 63.32 ± 0.37 | 70.39 ± 0.39 | 64.40 ± 0.38 | −1.71% ± 0.84 | −3.33% ± 0.84 |
| DY >50 | 6.85 ± 0.09 | 6.50 ± 0.09 | 7.32 ± 0.09 | 6.81 ± 0.09 | −2.04% ± 1.41 | −2.08% ± 1.41 |

**Statistical precision of B·K, in % of R:**

| | >30 | >50 |
|---|---|---|
| top | 0.17% | 0.18% |
| DY | 0.16% | 0.08% |

**Systematics:**

- MG Born normalisation: ±0.12%, common to every value.
- Start-scale law choice: ≤0.6% of R for DY at 30 GeV, ≤0.2% for top (§2, §7).

## 1. What changes relative to `ref_limit`

`ref_limit` measured B·K on the d4 S events. It assumed that S/B stays constant after
rescaling, and that the S start scale follows the MC-counterterm damping with a uniform
variate u. This study replaces both assumptions.

### 1.1 True Born sample

LO runs (`order=LO`) in private copies of the d4 exports, 400k events per process. Seeds:
9104 for top, 9204 for DY.

- The copies differ from d4 only in `FKS_params.dat`: MCVirtualInS and MCSumVirtualHelicities
  are both `.false.`. LO mode refuses to run with them on, and they do not touch the Born.
- Cross sections:
  - top: σ_B/λ² = 578.50 pb ± 0.12%;
  - DY: σ_B = 1324.68 pb ± 0.12%.
- This MG integration error is a common normalisation of every B·K. It is **not** included in
  the quoted errors.

### 1.2 Native start scale, injected event by event

`BRHooks::doVetoProcessLevel` rewrites every start scale Pythia reads:

- the `scalup_i_j` dipole scales: ISR gets Q, FSR gets min(Q, cap);
  - cap = ½√((m_ij − m_j)² − m_i²), with on-shell MG masses;
- the particle production scales, which are the minimum over each particle's keys, as in
  `LHAupLHEF`;
- `SCALUP`.

Q follows `compute_shower_scale_nbody`:

- Q = smin + r(u)(smax − smin);
- smin = max(0.1·ref, 3), smax = max(ref, smin + 3);
- ref = H_T/2 for top, m_ll for DY.

Two checks confirm the injection:

- `test_born_response.py::test_d4_s_events_follow_native_law` reproduces the d4 S-event
  `scalup_i_j` from (ref, u) to 2·10⁻⁷ relative.
- In `BR_SCALE=lheu` mode the driver reproduces the S-event Pythia input exactly: the recorded
  emissions of a keep run match to 10⁻⁵.

### 1.3 Analytic u average (Rao-Blackwell)

- The shower starts at Q(u=1) = smax.
- Each recorded first-emission candidate at evolution scale t is weighted by P(Q(u) > t) under
  the start-scale law (`scale_law.damping_survival_law`).
- Paired control: random u vs analytic u agree to 0.1–0.35% of R at every cut (§4).

### 1.4 Veto-all recorder

This reuses the Poisson-intensity recorder from `ref_limit`:

- every ISR/FSR trial emission is recorded, then vetoed;
- counter-40 compensation keeps Pythia's global-recoil bookkeeping;
- forced g→c/b conversions below 2m² are flagged and excluded.

It is cross-checked against plain weak showers in §6.

## 2. The native S start-scale law is not uniform in u

The S start-scale owner is picked by `pick_S_scale_owner` (`SubProcesses/fks_singular.f`,
called from `update_shower_scale_Sevents_v2`), in two steps:

1. Pick a fold, with probability ∝ |fold weight, Born included|.
2. In that fold, pick an FKS sector, with probability ∝ |sector weight without the Born types
   2, 3, 14 and 15|.

Each sector draws its **own** damping variate u (`copy_scale`, one per sector). The non-Born
sector weight contains that sector's damped MC counterterm, so the selection prefers some u
values. The ratios of sector weights stay finite as λ → 0, so **the bias does not vanish in
the limit**.

S-weighted density p(u) = 1 + Σ c_k P_k(2u−1), from `ulaw.py`, all Born channels:

| sample | c1 | c2 | c3 | mean u |
|---|---|---|---|---|
| DY λ=2⁻² | +0.0655 ± 0.0046 | +0.0184 ± 0.0060 | +0.0097 ± 0.0071 | 0.511 |
| DY λ=2⁻³ | +0.0676 ± 0.0056 | +0.0136 ± 0.0072 | −0.0004 ± 0.0085 | 0.511 |
| DY λ=2⁻⁴ | +0.0681 ± 0.0041 | +0.0233 ± 0.0053 | +0.0077 ± 0.0063 | 0.511 |
| DY λ=2⁻⁸ | +0.0625 ± 0.0027 | +0.0201 ± 0.0035 | +0.0186 ± 0.0042 | 0.510 |
| top λ=2⁻² | −0.0001 ± 0.0048 | +0.0055 ± 0.0062 | −0.0057 ± 0.0073 | 0.500 |
| top λ=2⁻³ | +0.0069 ± 0.0057 | +0.0009 ± 0.0074 | +0.0055 ± 0.0087 | 0.501 |
| top λ=2⁻⁴ | +0.0214 ± 0.0038 | +0.0056 ± 0.0049 | −0.0056 ± 0.0058 | 0.504 |
| top λ=2⁻⁸ | +0.0085 ± 0.0027 | −0.0003 ± 0.0035 | −0.0021 ± 0.0042 | 0.501 |

- **DY.** The tilt is clear and does not depend on λ. It also does not depend on m_ll, y or
  channel (`local_radiation/born_response/explore/u_cond.py`).
- **Top.** The tilt is small. λ = 2⁻⁴ is a 2.7σ outlier from λ = 2⁻⁸; the other levels agree
  with λ = 2⁻⁸.

**Consequence.** The `ref_limit` counterterm M assumes uniform u, but the shower sees the
tilted law. So B·K(law) − B·K(uniform) is a genuine O(α_s) mismatch, and the recommended B·K
uses the measured law. Shift of B·K, law − uniform (λ = 2⁻⁸ law, p15fz):

| | >10 | >20 | >30 | >50 | >75 |
|---|---|---|---|---|---|
| DY | +2.40 (0.32% of R) | +2.02 (0.52%) | +1.39 (0.58%) | +0.33 (0.31%) | +0.01 |
| top | +0.47 (0.04%) | +0.46 (0.07%) | +0.45 (0.09%) | +0.41 (0.13%) | +0.29 (0.15%) |

With the λ = 2⁻⁴ top law instead, the top shift is +1.1 pb, which is 0.22% of R at 30 GeV.

The λ = 2⁻⁸ S samples confirm that the S events carry this law (§5).

## 3. Results

Full tables are in `results/summary.md` and `results/summary.csv`. They cover cumulative cuts
from 10 to 200 GeV, differential bins, the ISR/FSR split, the real-channel split, controls and
the λ check.

- **Native-law tables** (λ = 2⁻⁸ law) are recommended.
- **Uniform-u tables** are what M assumes.
- M and R are taken from `ref_limit/out/compare_*.csv`.

**top**, native law:

| cut | R | M | B·K p13 | B·K p15 | B·K p13fz | B·K p15fz | (B·K−M)/R p13 | (B·K−M)/R p15fz |
|---|---|---|---|---|---|---|---|---|
| >10 | 1080.0 | 1119.0 | 1248.99 ± 1.41 | 1230.18 ± 1.39 | 1192.79 ± 1.38 | 1172.77 ± 1.36 | +12.04% | +4.98% ± 0.23 |
| >20 | 675.7 | 667.0 | 725.77 ± 1.04 | 713.33 ± 1.03 | 698.93 ± 1.02 | 684.81 ± 1.01 | +8.70% | +2.64% ± 0.31 |
| >30 | 488.9 | 442.4 | 478.99 ± 0.83 | 468.54 ± 0.81 | 462.65 ± 0.81 | 452.85 ± 0.80 | +7.49% | +2.15% ± 0.37 |
| >50 | 302.9 | 217.6 | 233.32 ± 0.55 | 228.01 ± 0.54 | 227.37 ± 0.54 | 221.52 ± 0.53 | +5.18% | +1.28% ± 0.48 |
| >75 | 192.0 | 94.7 | 99.50 ± 0.33 | 96.62 ± 0.32 | 97.71 ± 0.33 | 94.70 ± 0.32 | +2.49% | −0.01% ± 0.62 |
| >100 | 131.2 | 41.0 | 41.63 ± 0.20 | 39.91 ± 0.19 | 40.94 ± 0.20 | 39.39 ± 0.19 | +0.51% | −1.20% ± 0.80 |
| >150 | 68.7 | 8.8 | 7.43 ± 0.08 | 6.98 ± 0.08 | 7.31 ± 0.08 | 7.01 ± 0.08 | −2.05% | −2.66% ± 1.21 |
| >200 | 39.0 | 2.9 | 1.83 ± 0.04 | 1.76 ± 0.04 | 1.83 ± 0.04 | 1.85 ± 0.04 | −2.79% | −2.75% ± 1.64 |

**DY**, native law:

| cut | R | M | B·K p13 | B·K p15 | B·K p13fz | B·K p15fz | (B·K−M)/R p13 | (B·K−M)/R p15fz |
|---|---|---|---|---|---|---|---|---|
| >10 | 747.5 | 513.6 | 528.78 ± 1.29 | 487.17 ± 1.23 | 509.44 ± 1.25 | 469.91 ± 1.20 | +2.03% | −5.85% ± 0.37 |
| >20 | 390.4 | 188.7 | 183.81 ± 0.71 | 171.04 ± 0.68 | 185.36 ± 0.71 | 170.02 ± 0.68 | −1.25% | −4.79% ± 0.59 |
| >30 | 238.7 | 72.3 | 68.26 ± 0.39 | 63.32 ± 0.37 | 70.39 ± 0.39 | 64.40 ± 0.38 | −1.71% | −3.33% ± 0.84 |
| >50 | 106.5 | 9.0 | 6.85 ± 0.09 | 6.50 ± 0.09 | 7.32 ± 0.09 | 6.81 ± 0.09 | −2.04% | −2.08% ± 1.41 |
| >75 | 45.6 | 1.8 | 0.24 ± 0.02 | 0.25 ± 0.02 | 0.26 ± 0.02 | 0.26 ± 0.02 | −3.54% | −3.48% ± 2.22 |
| >100 | 21.8 | 1.2 | 0.06 ± 0.01 | 0.06 ± 0.01 | 0.07 ± 0.01 | 0.06 ± 0.01 | −5.17% | −5.17% ± 3.19 |

**Comparison with `ref_limit`**, top, (B·K−M)/R at 30 GeV:

| config | ref_limit | this study, uniform u | this study, native law |
|---|---|---|---|
| p13 | +8.3% | +7.40% | +7.49% |
| p15 | +6.5% | +5.26% | +5.36% |
| p13fz | +4.8% | +4.06% | +4.15% |
| p15fz | +2.3% | +2.05% | +2.15% |

- **Source of the difference.** It comes mostly from normalisation. `ref_limit` rescaled the S
  sample with one S/B per channel. For qq → tt̄ it used 1.0039, while the true Born gives
  1.034 at λ = 2⁻⁴ (gg 1.054); see §5.
- **DY.** It moves less, and in both directions.

## 4. Controls

Paired: same Born events and same records. In % of R at 30 GeV.

| control (A − B) | top | DY |
|---|---|---|
| random u vs analytic u, p13 | −0.01% | −0.20% |
| random u vs analytic u, p15fz | −0.12% | +0.35% |
| pSet 15 via wrapper vs internal | +0.12% | +0.27% |
| PDF set 15 vs 13, running | −2.13% | −2.03% |
| frozen vs running PDF, p13 | −3.34% | +0.86% |
| frozen at 1.1 μF vs μF | −0.19% | −0.22% |
| TimeShower:MEcorrections off | −0.34% | — |
| no counter-40 compensation (global recoil lost) | −1.80% | — |
| FSR dipole start not capped by the dipole bound | −0.19% | — |
| damping at the kinematic pT of the emission (instead of the start scale) | +8.4% | +9.1% |
| no damping (start at smax) | +30% | +31% |

- **PDF evolution.** The PDF set (13 vs 15) and frozen-vs-running PDFs move top B·K by 2–3.3%
  of R. These two are the PDF-evolution controls.
- **Residual matching physics.** Shower ME corrections, the dipole cap and the μF multiplier
  each stay ≤ 0.4%.
- **Start-scale law.** Ignoring or misplacing the damping changes B·K by 8–30%, so the
  start-scale law is essential.
- **Where to find the rest.** The ISR/FSR and real-channel splits and the differential bins
  are in `results/summary.md`.

## 5. λ → 0 check with S samples

The pSet 13 recorder was run on the S events of d2, d3, d4 and the private λ = 2⁻⁸ run, with
their own LHE start scales.

- **Normalisation.** Each event is divided by the S/B of its Born channel. At λ = 2⁻⁸ the
  ratios are gg 1.0049 and qq 1.0070 for top, and qq 1.0006 for DY.
- **Comparison.** The result is compared with the true Born B·K reweighted to the law measured
  on the same S sample (Δlaw), and with the uniform-u Born (Δu).

Results at λ = 2⁻⁸, S estimate minus the true Born:

| cut | top Δlaw | top Δu | DY Δlaw | DY Δu |
|---|---|---|---|---|
| >10 | −0.96 ± 2.03 | −0.47 ± 2.03 | +0.87 ± 1.86 | +3.41 ± 1.86 |
| >20 | +0.95 ± 1.52 | +1.43 ± 1.52 | −0.08 ± 1.06 | +2.03 ± 1.06 |
| >30 | −0.27 ± 1.22 | +0.20 ± 1.22 | −0.45 ± 0.62 | +0.99 ± 0.61 |
| >50 | +0.59 ± 0.83 | +1.02 ± 0.83 | −0.07 ± 0.18 | +0.26 ± 0.17 |
| >75 | +0.19 ± 0.53 | +0.50 ± 0.53 | +0.05 ± 0.04 | +0.06 ± 0.04 |

- **Agreement.** The S events reproduce the true-Born measurement with the native law. For DY
  this agreement prefers the native law over uniform u.
- **Larger λ.** λ = 2⁻²…2⁻⁴ (`results/summary.md`) approach the same value with O(λ)
  deviations. The largest is top at λ = 2⁻²: about +4 pb at 30 GeV, 2σ.
- **Total cross sections** at λ = 2⁻⁸ against LO:
  - top: 580.97 ± 0.62 vs 578.50 ± 0.69 pb, a 2.5 pb difference, consistent with the expected
    O(λ) NLO correction of ~1 pb;
  - DY: 1327 ± 1.7 vs 1324.68 ± 1.6 pb.

## 6. Recorder vs direct weak shower (no veto)

Plain Pythia showers were run with native random u:

- α_PY = 0.118/{8,16,32,64}, two seeds each;
- the cumulative fraction ×0.118/α was fitted as c0 + c1·α + c2·α².

Fitted c0 minus the recorder, at 30 GeV:

- top: +2.25 ± 7.39 pb;
- DY: +2.50 ± 3.59 pb.

All cuts agree within about 1σ. This test is precise to only ~1.5% of R. The recorder is
tested more tightly through the λ → 0 S samples (§5), the `lheu` identity (§1.2) and the
`ref_limit` validation.

## 7. Open uncertainties

1. **M and R come from `ref_limit`.** They were not remeasured here. The H error dominates
   (B·K−M)/R: 1.6 pb for top at 30 GeV, against 0.8 pb for B·K.
2. **Born normalisation.** The MG LO integration error is ±0.12%, common to every B·K. The
   NLO cross-section check (§5) is consistent at the 0.1–0.4% level.
3. **Law choice for top.** The λ = 2⁻⁴ coefficient is 2.7σ from λ = 2⁻⁸. Using it instead
   changes top B·K by +0.65 pb at 30 GeV (0.13% of R). For DY the four levels agree; the spread
   in c1 changes B·K by ≲0.1% of R.
4. **FSR "global" flag.** It is always 0, the same as in `ref_limit` (n52 ≥ 2 criterion), so
   global-recoil FSR is not isolated separately. The counter-40 control shows that global
   recoil itself matters at the 2% level.
5. **b-initiated Born channels.**
   - They are included, with Pythia's own g→b/c thresholds; forced sub-threshold conversions
     are excluded.
   - The bb law uses its own Legendre coefficients when n ≥ 2000 (DY). Otherwise it uses the
     all-channel law (top).
   - Their weight: 0.1% of top B·K and 5% of DY B·K at 10 GeV.
6. **Direct-shower cross-check.** It is only ~1.5% of R precise (§6), well short of the 0.5%
   target. The target is met by the statistical precision of B·K and by the λ → 0 check.

## 8. Reproduction

```bash
# Run from the workspace containing MadGraph7, pythia8 and local_radiation.
export BR_ROOT="$PWD"
source env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
V=MadGraph7/tests/validation/deltar/local_emission/born_response
S=local_radiation/born_response
mkdir -p "$S/mg" "$S/data"
python3 $V/build.py                     # -> $S/build/born
# Private MG clones (never the originals):
#   cp -a local_radiation/runs/top_d4 $S/mg/top_born   (same for dy_born, top_d8, dy_d8)
#   born copies: MCVirtualInS and MCSumVirtualHelicities -> .false. in Cards/FKS_params.dat
#   python3 $V/mg/deform_d8.py $S/mg/top_d8 $S/mg/dy_d8      # alpha_s and probne at lambda=2^-8
#   cp $V/mg/* $S/mg/ && bash $S/mg/run_mg.sh top dy && bash $S/mg/run_d8.sh dy top
#   zcat $S/mg/X/Events/{born,delta8}/events.lhe.gz > $S/data/{top,dy}_{born,d8}.lhe
bash $V/campaign.sh E                   # pSet 13 true Born + d4 keep runs
bash $V/campaign.sh A & bash $V/campaign.sh B; wait   # configurations and controls
bash $V/campaign.sh C & bash $V/campaign.sh D; wait   # plain weak showers
bash $V/campaign.sh F                   # lambda = 2^-8 keep runs
R=local_radiation/ref_limit/data
python3 $V/ulaw.py $S/ulaw.json top d2=$R/top_d2.lhe d3=$R/top_d3.lhe d4=$R/top_d4.lhe d8=$S/data/top_d8.lhe
python3 $V/ulaw.py $S/ulaw.json dy  d2=$R/dy_d2.lhe  d3=$R/dy_d3.lhe  d4=$R/dy_d4.lhe  d8=$S/data/dy_d8.lhe
 # The original d4 comparison columns are archived in inputs/.
python3 $V/br_report.py --ulaw-label d8 # -> $V/results/summary.{md,csv}
python3 -m pytest -q $V/test_born_response.py   # 7 tests
```

Cost:

- each recorder run takes about 1 minute per 400k events on one core;
- each MG LO run takes about 10 minutes on 2 cores;
- the λ = 2⁻⁸ NLO runs take about 10 minutes (DY) and 60 minutes (top) on 2 cores.

Files:

- `br_inject.cc` — BRHooks: start-scale injection and the veto-all recorder, plus BRFrozenPDF.
- `build.py` — builds the driver.
- `run.sh` — runs one configuration.
- `campaign.sh` — the run list.
- `scale_law.py` — native law, damping survival, Legendre law.
- `ulaw.py` — measures the law from an LHE file.
- `br_analyse.py` — computes coefficients from recorder output.
- `br_report.py` — writes the tables.
- `test_born_response.py` — the tests.
- `mg/` — MG command files and the λ = 2⁻⁸ deformation.
