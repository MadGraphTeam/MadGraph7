# Weak auxiliary-coupling response of the signed Δr showered shifts

Question: in a completed MC@NLO-Δr sample (mode 1, guard on), does the signed
shift that the Δr transfer causes in showered spectra vanish **linearly** as the
coupling of the auxiliary mark shower goes to zero, with no λ⁰ term? A linear
response means the shift carries at least one power of α_s beyond the fixed
O(α_s) of the H and S weights.

Held fixed: hard events and weights, S capacity, partners, damping profile,
guard, denominators and the output shower (the actual showered file). Varied:
only the mark shower, at its production settings (running α_s, "nominal") and at
fixed α_s = 0.118·λ, λ = 2⁰ … 2⁻⁸. H and S weights are never rescaled.

## Definitions

* Moved fraction of event e (production `redistribute`): each eligible
  opposite-sign partner i gets a_i = amount_i · min(pool,|s|)/pool ·
  profile(min(1, kt_i/start)) / |raw|, profile1(x) = 2x/(1+x). It is marked if the
  trial pT > max(q_i, forcedPtMax), q_i = max(scaleMCcut, qfactor·kt_i). A retry
  marks nothing. m_e(λ) = Σ_marked a_i.
* Signed shift in bin b: Δ_b(λ) = (1/N) Σ_e −w_e · m_e(λ) · 1_b(showered e),
  where w_e is the pre-transfer LHE weight (±J). Δ is the change relative to the
  sample without transfer. `total/signed` must be 0 in expectation (the transfer
  conserves the signed rate); `total/abs` is the moved |rate|.
* Estimators: `seed0` (one trial at the original production seed; reproduces the
  production transfer exactly at nominal) and `multiseed` (mean over R common
  seeds per event, shared by all λ; R = 32, plus 128 more for λ ≤ 1/8).
  Use `multiseed`; `seed0` is noise dominated at small λ.
* Errors: one hard event is one iid unit. The seed-averaged m_e carries the
  mark noise, so hard-event spread, mark noise and the correlations between
  couplings all enter through the event-level covariance. The MINT
  normalisation error dJ/J (0.28 %) is added to Δ only, not to fit coefficients.
  `mark_noise_pb` is the mark-noise share alone.
* Fits per bin (GLS, full cross-λ covariance, λ ≤ 1/8): Δ = Aλ + Bλ²
  (`A_pb`, `B_pb`, χ²/4) and Δ = C₀ + Aλ + Bλ² (λ⁰ test). `A_le16` repeats the
  fit for λ ≤ 1/16 (window stability). Joint per observable: χ² and a Wald test
  of all C₀ = 0 (`joint.csv`). `powers.csv`: paired log-slopes
  d lnΔ/d lnλ between neighbouring λ (→ 1 for linear response).
* Physical vs weak coupling, paired per event: `nominal_over_A` = Δ(nominal)/A
  (= 1 if the physical shift were the linear term at λ = 1) and
  `nominal_minus_AB` = Δ(nominal) − (A+B).
* Bins: `tt_pt` 150 = pT(t t̄) ≥ 150 GeV (overflow); `j1_pt` −1 = no anti-kT
  R = 0.4 jet with pT > 10 GeV, |y| < 5; `veto30` pass/fail = leading jet
  below/above 30 GeV.

## Files

| file | role |
|---|---|
| `weak_trace.py` | runs `../trace_signs.py` unchanged; patches `../sign_trace.f` in memory (`WEAK_PATCHES`) to also write `weak_borns.dat` and `weak_pairs.dat`. No random numbers consumed; LHE events checked byte-identical. |
| `weak_marks.cc` | public `DeltaRShower::first()` / `forcedPtMax()` marks for all couplings and seeds; `WEAK_NOGUARD=1` for the guard control |
| `weak_response.py` | `prepare` (transfer closure, probes), `analyse`, `seeds`, `guard-probes`, `guard` |
| `run.sh` | full pipeline; every stage writes only under OUT |
| `test_weak_response.py` | data-free unit checks |

Imports from `..`: `trace_signs`, `analyse`, `analyse_histories`,
`analyse_sources`, `replicas`, `analyse_profiles`.

## Built-in checks (any failure aborts)

* Replay: all LHE events identical, scalar generation, retained-weight closure
  (from `trace_signs.py`); weak records keyed by event fingerprint.
* `prepare`: rebuilt moved fraction equals the Fortran trace for every eligible
  event (≤ 1e-12), partner sums, denominators, q law, every moved event probed.
* `analyse`: output-file DR1 equals 1 − traced keep (≤ 2e-14); S/H tags; public-API
  transfer at the original seed and nominal coupling equals the trace (≤ 1e-12);
  original trial pT reproduced (in `weak_marks`); coupling readback; forcedPtMax
  coupling independent; seed blocks complete and with disjoint seed ranges;
  replicas: same ordered hard events, same shower configuration apart from seed.
* `seeds`: block 0 vs blocks ≥ 1 **paired per event**; `noise_ratio` ≈ 1
  validates the per-event mark-noise estimate.
* `guard`: same probes and seeds with and without the guard, paired difference.

## Reproduce

```sh
source env.sh            # PYTHIA8 with Pythia8Plugins/DeltaRShower.h
W=MadGraph7/tests/validation/deltar/weak_response
JOBS=3 REPLICAS=history_validation/replicas \
REPLICA_SOURCE=vstudy/observables/top_ksafeaudit.lhe REPLICA_SEED=52200 \
  $W/run.sh profile_study/runs/top_symminspect profile_study/runs top symminspect OUT/top
python3 $W/test_weak_response.py
```

About 1 h on 3 cores (replay 8 min, marks ≈ 45 min). Outputs in `OUT/top`:
`top_{global,bins,powers,fits,joint,key_figures}.csv`, `seed_blocks.csv`,
`guard_control.csv`, `guard_difference.csv`; `trace/` (≈ 250 MB incl. the
private replay) and `marks/` (≈ 95 MB) are intermediate. JOBS also sets the
replay threads; `trace_signs.py` builds with `make -j2` per thread, so wrap the
command in `taskset -c …` for a hard core limit. To reprocess existing marks:
`weak_response.py analyse OUT MARKS RUNS PROC TAG --trace TRACE …`.

## Assumptions and limits

* Requires what `trace_signs.py` requires: completed nominal fixed-flow KL
  study, mode 1, one trial, cap 0, full damped transfer, no row regrouping.
  `prepare` assumes the sample's scaleMCcut and qfactor (`--qcut 3 --qfactor 1`).
* A conditional statement on one extra power of the **auxiliary** coupling at
  fixed hard states and fixed output shower. It is not a full NLO or all-LL
  statement, and the fixed-coupling scan is a diagnostic, not the production
  coupling. Logarithms inside the mark probability are not separated, so the
  test fixes the power of α_s, not the logarithmic order.
* The physical (running) coupling is not in the linear regime: first-mark
  saturation 1 − e^{−λΦ} (mark rate ≈ 0.84 at nominal).
* Fits over λ ≤ 1/8 assume O(λ³) is negligible there (λΦ_eff ≲ 0.36); `A_le16`
  checks this.
* Replicas: 12 extra showers of the same ordered hard events (a file differing
  only in DR1, which the shower does not use), averaged into fractional bin
  weights; they test output-shower noise, not a shower variation.
* Only top was run. DY and Higgs transfers are 0.21 % and 0.04 % of J (vs 3.7 %
  for top), too small to resolve per bin at 50k events.
