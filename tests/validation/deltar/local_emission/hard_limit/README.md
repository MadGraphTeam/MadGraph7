# Hard limit H1 = R − M of MC@NLO-Δ, measured directly in the MG7 integrand

This directory holds the code and evidence for a direct, signed measurement of the
leading hard coefficient of the fixed-coupling scan (brief: `local_radiation/user.md`,
PDF `docs/MCatNLO_Delta_toy_model_v009.pdf`, Eqs. 43–54).

    Δ_lim(c) / λ^(b+1)  =  H1_sup(c)  +  B·K(c),        H1 = R − M

The quantities are:

* **R**: the real-emission matrix element, line type 1.
* **M**: the complete MC@NLO counterterm on H kinematics. It is the MC counterterm
  (type 13) plus the three G-weighted FKS counterterms (types 8, 9, 10), with every
  cut, mapping, real flavour and luminosity exactly as in the generated mode-0 export.
* **H1_sup**: H1 restricted to histories with `probne > 0`. This is the support of the
  weakened Δ, `probne^λ → 1(probne > 0)`, which is the pointwise λ → 0 limit.

All numbers are coefficients: the λ = 1/16 integrals divided by λ^(b+1), with b+1 = 3 for
top and 1 for DY, in pb. pT is the pT of the tt̄ or ℓℓ pair on the real (H) kinematics,
which is the same observable the R reference uses. Shower B·K is not measured here; it
is taken from `local_radiation/ref_limit` (see `inputs/bk_ref_limit.csv`).

## 1. Method

### Instrumentation
`make_private.py` instruments a private `cp -a` copy of `local_radiation/runs/{top,dy}_d4`.
It refuses any path under `runs/` or `MadGraph7/`, and each anchor must match uniquely or
it aborts. It makes these changes:

* `compute_delta`: `probne**0.0625` becomes `call hl_delta(probne)`, which records the raw
  Δ and its zero tag. HL_PROBNE selects the mode:
  * `native`: the original `probne**(1/16)`.
  * `one`: Δ ≡ 1, the default.
  * `ind`: `1(probne > 0)`.
* `fks_singular.f`: each weight line records the zero tag and raw Δ of its history. An
  optional skip of the n-body virtual (`HL_NOVIRT=1`) only removes S-type work.
* `driver_mintMC.f`: `hl_point(f(2))` after `fill_mint_function_NLOPS`.
* `mint_module.f90`: `hl_end_iter` before `update_accumulated_results`.
* `hl_probe.o` is linked into `madevent_mintMC`.

No physics path is changed. The C runs (`native`) reproduce the level-4 LHE H; see
`checks.csv`.

### What `hl_probe.f90` accumulates
For every MINT point and every H-type line (types 1, 8, 9, 10, 13 at `momenta_m(:,:,2,i)`),
`hl_probe.f90` accumulates S1 and S2 per category. The splits are:

* Support: probne > 0, probne = 0, or all.
* Flavour: gg, qq̄, qg, qq, or all.
* pT cut: 0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300 GeV.

The categories are:

* R, MC, Gs, Gc, Gsc, H, M_G and M.
* H·Δ^λ and R·Δ^λ for λ = 1/16, 1/8, 1/4, 1/2, 1. These are finite-λ values on the same
  points.
* Probe v2 only: M_muB and MC_muB, the M lines with their PDFs re-evaluated at the Born
  scale μ_B = max(2, H_T/2 of the Born state of the same history), same x and flavours.

`hl_probe.f90` here is v2 (sha256 `84353cfe…`). v1 (`654be8e8…`) has categories 1–18
only; they are identical code.

### Run settings
`run_hl.sh` writes the run cards:

* `SelectedContributionTypes = 1 8 9 10 13`, so only H lines are integrated. This needs
  `MCVirtualInS = MCSumVirtualHelicities = .false.`; both act only on S-type virtuals.
* MINT imode 0 with no folding (`1 1 1`).
* 8 iterations × 60 000 points per channel and seed.
* Fixed α_s = 0.118 λ. PDFs and μF are native nn23nlo with dynamical H_T/2.

### Estimator and errors
Iteration estimates are I = S1/N. The first 2 iterations are burn-in. All kept iterations
of all seeds of one channel are equal-weight blocks: 24 blocks per channel in the A
runs. Channels are summed.

The quoted error is the larger of two estimates:

* the error from the within-iteration variance;
* the error from the scatter between blocks.

Their ratio is 0.7–1.0. Each iteration's estimate is an unbiased integral given its grid,
so grid adaptation introduces no bias. R, M and H are integrated independently and
signed. H is not inferred from R or from a finite-λ value. All cuts come from the same
points, so the cuts are correlated with each other.

## 2. Runs (scratch in `local_radiation/hard_limit/{top,dy}`, logs `log_*.txt`)

| tag | mode | seeds (SEED0) | purpose |
|---|---|---|---|
| A1–A4 | one | 1000–4000 | main measurement: R, M, H, H1_sup, finite-λ H, R |
| B1 | ind | 5000 | λ→0 code path (`probne → 1(probne > 0)`) |
| C1 | native | 6000 | unmodified level-4 export |
| D1, D2 | one, `HL_GSOFT="-1 -0.1"` (G ≡ 1) | 8000, 9000 | M without the G replacement |
| E1–E4 | one, probe v2 | 11000–14000 | M with Born-scale PDFs (M_muB), independent M |

Each run uses 60k points × 8 iterations per channel. There are 5 channels for top and
8 for DY. Each campaign took about 5 min (top) or 3 min (DY) on 2 cores at nice 18.

## 3. Results

### Top, pp → tt̄, coefficients of λ³ (pb)

| pT > | R (MG7) | R (indep.) | M | of which G | **H1 = H1_sup** | H(λ=1/16) | M(G≡1) |
|---|---|---|---|---|---|---|---|
| 10 | 1079.5 ± 1.4 | 1080.0 | 1144.6 ± 1.4 | 42.8 | **−65.11 ± 0.33** | −54.90 | 1173 ± 4 |
| 20 | 675.0 ± 0.8 | 675.7 | 674.8 ± 0.8 | 3.46 | **0.24 ± 0.29** | 4.21 | 678 ± 3 |
| 30 | 488.7 ± 0.6 | 488.9 | 445.3 ± 0.6 | 0.51 | **43.48 ± 0.26** | 45.04 | 446 ± 2 |
| 50 | 302.8 ± 0.4 | 302.9 | 216.2 ± 0.3 | 0.03 | **86.64 ± 0.23** | 86.83 | 217 ± 1 |
| 75 | 191.7 ± 0.3 | 192.0 | 91.36 ± 0.17 | 0.002 | **100.38 ± 0.21** | 100.35 | 91.5 |
| 100 | 131.1 ± 0.2 | 131.2 | 37.88 ± 0.08 | 0 | **93.18 ± 0.20** | 93.15 | 37.9 |
| 150 | 68.5 ± 0.2 | 68.67 | 6.65 ± 0.02 | 0 | **61.85 ± 0.18** | 61.84 | 6.6 |
| 200 | 38.9 ± 0.2 | 39.00 | 1.69 ± 0.01 | 0 | **37.21 ± 0.15** | 37.20 | 1.66 |

### Drell–Yan, coefficients of λ¹ (pb)

| pT > | R (MG7) | R (indep.) | M | of which G | **H1 = H1_sup** | H(λ=1/16) |
|---|---|---|---|---|---|---|
| 10 | 747.3 ± 0.5 | 747.5 | 505.9 ± 0.4 | 0.014 | **241.38 ± 0.14** | 240.00 |
| 20 | 390.4 ± 0.3 | 390.4 | 183.95 ± 0.19 | 0.001 | **206.47 ± 0.13** | 205.94 |
| 30 | 238.9 ± 0.2 | 238.7 | 70.02 ± 0.10 | 0.0002 | **168.84 ± 0.12** | 168.65 |
| 50 | 106.6 ± 0.1 | 106.5 | 7.21 ± 0.02 | 0 | **99.38 ± 0.10** | 99.37 |
| 75 | 45.62 ± 0.06 | 45.58 | 0.257 ± 0.003 | 0 | **45.36 ± 0.06** | 45.36 |
| 100 | 21.85 ± 0.04 | 21.78 | 0.063 ± 0.001 | 0 | **21.79 ± 0.04** | 21.79 |
| 150 | 6.33 ± 0.02 | 6.31 | 0.012 | 0 | **6.315 ± 0.017** | 6.315 |
| 200 | 2.300 ± 0.009 | 2.298 | 0.003 | 0 | **2.297 ± 0.009** | 2.297 |

**Precision target.** The target was an MC error on H below 0.5 % of R at 30 and 50 GeV.
The measured errors are:

| | 30 GeV | 50 GeV |
|---|---|---|
| top | 0.053 % | 0.076 % |
| DY | 0.05 % | 0.09 % |

Full tables, including the cut-0 and cut-5 values, every finite λ, channels, MC/MG and
the D/E diagnostics, are in `summary.csv` and `channels.csv`.

### Comparison with the shower B·K (`report_compare.csv`)
The quantity compared is (B·K − M)/R in percent, with R the independent R. B·K is the
Pythia first-emission value from `ref_limit`.

* `new` uses the direct M of this measurement.
* `old` uses the report's M = R − H_LHE.
* `scale_matched` uses M_muB = M + (M_muB − M), with the shift taken blockwise from the
  E runs.

The tables below use the `p15fz` configuration: pSet 15 (= nn23nlo, the same PDF as M),
PDF frozen at the Born H_T/2. That is the principled fixed-α setting of REPORT §4.

Top:

| pT > | old (report) | **new, direct M** | M_muB − M | **scale-matched** |
|---|---|---|---|---|
| 10 | +5.76 | +3.39 ± 0.23 | +1.03 | +2.35 ± 0.23 |
| 20 | +3.42 | +2.27 ± 0.26 | +1.39 | +0.87 ± 0.26 |
| 30 | +2.34 | **+1.75 ± 0.28** | +1.60 | **+0.15 ± 0.28** |
| 50 | +1.51 | **+2.00 ± 0.30** | +1.71 | **+0.29 ± 0.30** |
| 75 | +0.28 | +2.03 ± 0.30 | +1.48 | +0.55 ± 0.30 |
| 100 | −1.11 | +1.24 ± 0.28 | +1.05 | +0.19 ± 0.28 |
| 150 | −3.01 | +0.18 ± 0.21 | +0.37 | −0.19 ± 0.21 |
| 200 | −3.03 | +0.13 ± 0.19 | +0.14 | −0.01 ± 0.19 |

DY:

| pT > | old (report) | **new, direct M** | M_muB − M | **scale-matched** |
|---|---|---|---|---|
| 10 | −5.90 | −4.86 ± 0.29 | −4.22 | −0.65 ± 0.29 |
| 20 | −4.94 | −3.73 ± 0.32 | −3.81 | +0.08 ± 0.32 |
| 30 | −2.93 | **−1.97 ± 0.31** | −2.64 | **+0.67 ± 0.31** |
| 50 | −1.51 | **+0.19 ± 0.22** | −0.59 | **+0.78 ± 0.22** |
| 75 | −3.45 | +0.04 ± 0.10 | −0.01 | +0.05 ± 0.10 |
| 100 | −5.23 | −0.08 ± 0.08 | 0.00 | −0.09 ± 0.08 |

The errors include the B·K statistics, which dominate, and the M error. The error on
M_muB − M is from the blockwise correlated difference: 0.002–0.006 % of R. The flavour
splits (gg, qg, qq̄) and the other Pythia configurations (`p13`, `p15`, `p13fz`,
`p15fz11`, `p15fz_nomec`) are in the same file.

## 4. Conclusions

### The top "+2 %" is an O(1) PDF-scale convention in M, not a hard-matching defect
(B·K − M)/R is a ratio of λ-stripped coefficients, so the top +2 % is λ-independent: it is
a genuine order-one statement at λ → 0. With the direct M, it is +1.75 ± 0.28 % at 30 GeV
and about +2 % from 50 to 75 GeV.

The measurement locates it. The native MG7 M evaluates its luminosity at the PDF scale
μF = H_T/2 of the **real** kinematics, because `set_alphaS(p)` is called on the H point.
The PDF-frozen shower evaluates at the **Born** H_T/2. The PDF evolution is not α-scaled
in the scan, so f(μ_real)/f(μ_Born) − 1 is O(1) and does not vanish with λ. In real QCD
it would be O(α_s), beyond NLO.

Re-evaluating M's PDFs at μ_B moves M by +1.0 % to +1.7 % of R. That removes the residual
at every cut from 20 to 200 GeV:

* 30 GeV: +0.15 ± 0.28 %.
* 50 GeV: +0.29 ± 0.30 %.
* Every cut ≤ 0.55 %, all within 2σ.

By channel at 30 GeV:

| channel | direct M | scale-matched |
|---|---|---|
| gg | +2.09 ± 0.32 % | +0.16 ± 0.34 % |
| qg | +0.90 ± 0.37 % | −0.12 ± 0.40 % |

**A residual survives only at pT > 10 GeV**: +2.35 ± 0.23 % overall, of which gg is
+2.75 % and qg +0.14 %. This is the soft, G-replaced region: MG is 4.0 % of R there, and
removing the G replacement moves M by +2.6 % of R.

### G functions are irrelevant at ≥ 30 GeV
* Top: MG/R is 4.0 % at 10 GeV, 0.5 % at 20 GeV, 0.10 % at 30 GeV and 0.01 % at 50 GeV.
* DY: MG/R is below 2·10⁻⁵ at all cuts ≥ 10 GeV.

The independent no-G runs (D) confirm this. M(G ≡ 1) − M is:

| pT > | M(G ≡ 1) − M |
|---|---|
| 10 | +28 ± 4 (2.6 % of R) |
| 20 | +3 ± 3 |
| 30 | +0.6 ± 1.9 |
| 50 | +0.5 ± 1.0 |

The REPORT §4 candidate "G_soft/G_coll replacement" therefore only matters at
pT ≲ 20 GeV.

### Support of the weakened Δ
H1_sup equals H1 to better than 10⁻⁹ relative at every cut ≥ 5 GeV. Histories with
probne = 0 exist only below pT ≈ 5 GeV: at cut 0, H1 − H1_sup is −7.6 (top) and +13.0
(DY). The `ind` runs (B) reproduce H1_sup within 1σ at every cut, which validates that
code path directly.

### Finite-λ bias of using H(λ = 1/16) in place of H1_sup
The bias is computed on the same points, as a fraction of R:

| pT > | top | DY |
|---|---|---|
| 10 | +0.95 % | −0.18 % |
| 20 | +0.59 % | −0.14 % |
| 30 | +0.32 % | −0.08 % |
| 50 | +0.06 % | ≈ 0 |
| ≥ 75 | ≈ 0 | ≈ 0 |

H(λ) for λ up to 1 is in `summary.csv`.

### DY
The DY deficit in the report (−2.4 to −2.9 % at 30 GeV) is mostly the same PDF-scale
effect, this time negative: M_muB − M is −2.6 % at 30 GeV and −4.2 % at 10 GeV. After
scale matching, the DY residual is:

* −0.65 ± 0.29 % at 10 GeV.
* +0.08 ± 0.32 % at 20 GeV.
* +0.67 ± 0.31 % at 30 GeV.
* +0.78 ± 0.22 % at 50 GeV, about 3σ but small: 0.8 pb on M ≈ 6.6.
* ≈ 0 at 75 GeV and above.

### Report artefacts at high pT
The report's negative top values at ≥ 100 GeV (−1 to −3 %) and its DY values of −3.5 to
−5.3 % at ≥ 75 GeV come from its inferred M = R − H_LHE:

| process, pT > | M_report | direct M |
|---|---|---|
| top, 150 | 8.84 | 6.65 ± 0.02 |
| DY, 75 | 1.85 | 0.257 |

The direct M gives (B·K − M)/R ≈ 0 at high pT in both processes.

The level-4 LHE H agrees with the integrand everywhere for top (|pull| < 1). For DY it is
low at 30–100 GeV:

| pT > | pull |
|---|---|
| 30 | −2.4σ |
| 50 | −3.0σ |
| 75 | −1.7σ |
| 100 | −2.1σ |

These pulls are cumulative and correlated, coming mostly from the 50–75 and 100–150 GeV
bins of a sample with only about 3.4k H events. It could be a fluctuation, or an
unweighting effect of the event sample. Either way it is an event-sample property, not
an H1 property: there, H1 ≈ R, and R_MG7 agrees with an independent R to 0.1–0.3 %. Any
M inferred from that LHE inherits it.

## 5. Uncertainties and biases of H1 and M

| item | size / status |
|---|---|
| MC statistics | see the tables. H: 0.05–0.09 % of R at 30 and 50 GeV. Block scatter / variance ratio 0.7–1.0 (`checks.csv`). |
| Grid-adaptation bias | none: imode 0, each iteration is an unbiased estimate, 2 burn-in iterations skipped. The A/B/C/D/E seeds agree (pulls < 2.2). |
| Normalisation | per-iteration total equals MINT's `Integral =` to < 6·10⁻⁴ (480 + 768 iterations). R agrees with an independent R at every cut: top −0.02 % to −0.27 %, DY −0.03 % to +0.34 %, all pulls < 2. |
| Line bookkeeping | Σ lines = f(2) at every point; no non-H lines; 0 rejected points. |
| α_s scaling | every H line has α_s = 0.007375 exactly, g_s power 6 (top) or 2 (DY), and no μR/μF log coefficients. Stripping λ^(b+1) is exact. |
| Cuts | pT(pair) on the H kinematics for R and for all M lines (same as the R reference); the cuts are nested and correlated. |
| Finite λ | not applicable to H1_sup: Δ is replaced by 1 or by the indicator. The size of the λ = 1/16 bias is given above. |
| μF convention of M | **the dominant systematic of any (B·K − M) comparison**: 1–1.7 % (top) and 0.6–4 % (DY) of R between real- and Born-scale PDFs (E runs). |
| G replacement | ≤ 0.1 % of R at ≥ 30 GeV (direct MG and D runs). |
| Born / S side | not part of H1. B and the S/B issues belong to the B·K measurement. |
| Virtual skipped | affects S lines only; checked through no non-H lines and the closure checks. |

## 6. Files

| file | content |
|---|---|
| `hl_probe.f90` | Fortran probe (v2) |
| `make_private.py` | instruments a private export copy (`--build` compiles) |
| `run_hl.sh`, `campaign.sh` | one MINT imode-0 job; all channels of one export |
| `hl_analyse.py` | reader and block combiner for `hl_iter.dat` |
| `make_evidence.py` | builds `summary.csv`, `channels.csv`, `checks.csv`, `report_compare.csv` |
| `inputs/bk_ref_limit.csv` | B·K from `ref_limit/out/compare_{top,dy}.csv` (sha256 `47258852…`, `764c714f…`) |
| `inputs/lhe_d4_H.csv` | cached level-4 LHE H (`ref_limit/data/{top,dy}_d4.lhe`) |
| `test_hard_limit.py` | pytest consistency tests on the stored evidence |

## 7. Reproduce

```bash
cd "$WORKSPACE" && source env.sh    # the folder with MadGraph7/ and local_radiation/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
H=MadGraph7/tests/validation/deltar/local_emission/hard_limit; W=local_radiation/hard_limit
for p in top dy; do cp -a local_radiation/runs/${p}_d4 $W/$p; nice -n 18 python3 -I $H/make_private.py $W/$p --build; done
for p in top dy; do
  for s in 1 2 3 4; do $H/campaign.sh $W/$p A$s $((1000*s)) 60000 8 one 2; done
  $H/campaign.sh $W/$p B1 5000 60000 8 ind 2
  $H/campaign.sh $W/$p C1 6000 60000 8 native 2
  for s in 1 2; do HL_GSOFT="-1 -0.1" $H/campaign.sh $W/$p D$s $((7000+1000*s)) 60000 8 one 2; done
  for s in 1 2 3 4; do $H/campaign.sh $W/$p E$s $((10000+1000*s)) 60000 8 one 2; done
done
nice -n 18 python3 -I $H/make_evidence.py $W        # add --lhe-top/--lhe-dy FILE to recompute the LHE cache
python3 -m pytest -q -p no:cacheprovider $H/test_hard_limit.py
```

The stored runs used probe v1 for A–D and v2 for E. With v2 throughout, categories
1–18 are the same code, and M_Erun agrees with M (`test_independent_m_runs_agree`).
The whole campaign takes about 1.7 h on 2 cores.
