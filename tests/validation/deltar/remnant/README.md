# Off-diagonal ISR collinear remnant: fixed-Born averaging diagnostic

A validation-only diagnostic. It changes no production code, no template and no
export. Nothing else in `tests/validation/deltar/` imports these files, and no
file here is a pytest module.

**The question.** In the ordinary-stream S rows, the finite MSbar remnant of an
off-diagonal ISR type-5 contribution (g→qq̄ initial-state splitting for a qq̄
Born) can be replaced by its exact conditional mean at fixed Born. How does that
change the signed rate, the absolute rate and the negative-weight fraction? The
diagnostic also shows why simply dropping the remnant is wrong.

**The method.** The real step-2 generation of an existing export is replayed in a
private copy with read-only hooks. Every MINT proposal is evaluated as before,
accepted or rejected. The hooks re-evaluate the remnant at other radiation
coordinates and write the alternative S rows next to the native ones. The event
file must stay byte-identical, so the hooks provably do not perturb generation.

## Files

| file | role |
|---|---|
| `rr_module.f` | Fortran module `remnant_rb`, prepended to the private `deltar_mint.f`. It captures each type-5 line, defines the node function R(x1), builds the estimators and writes `rr_trials.dat`, `rr_events.dat` and `rr_info.dat` per channel |
| `replay.py` | Copies the export, inserts the hooks (anchored on the unmodified export sources), builds, runs all channels and asserts byte-identical LHE records. With `--trace` it also applies the current `../trace_signs.py` sign observer, including its jet-cut fields, and saves `trace.npz`. There is no frozen copy of the observer |
| `rates.py` | Computes trial-level rates with per-channel and per-split normalisation and errors, the explicit virtual stream, and the validation and limitation checks. Writes `results.csv` and `checks.json` |

## Usage

From the directory that holds `MadGraph7/`, with the environment that built the
export (gfortran, make, `DELTAR_PYTHIA8`/`PYTHIA8DATA`):

```sh
python3 MadGraph7/tests/validation/deltar/remnant/replay.py EXPORT OUT --jobs 4 [--trace]
python3 MadGraph7/tests/validation/deltar/remnant/rates.py OUT [--csv FILE]
```

- `OUT` must be new, and must lie outside both the export and the repository.
- The replay needs the export's completed step-1 grids, a scalar (`vector size 1`)
  step 2 with `all`, and the original build dependencies.
- The output sits in the same `OUT` as the replay. `--trace` adds the
  `changed_remnant` cross-check and the native Δr bookkeeping. Without it, the
  replay has no dependency outside this directory.
- With 4 jobs, the 16-channel DY export (50k events) took about 7 minutes (nice 16).

## What is averaged

For each type-5 call, `wgt1 = MC + (−f_c·A) + R1` and `wgt3 = degrem_muF·f_dc/g²`,
where `R1 = (degrem_xi + degrem_lxi·log ξ)·f_dc/g²`. Only MSbar is supported: the
hook stops if any PDF-scheme term is non-zero. The remnant is switched on only
for `y > 1−deltaS`.

The node function `R(x1)` re-evaluates, at fixed Born, fixed scales and fixed
coupling (μ_R, μ_F, Q_ES, g):

- the asymmetric ISR ξ map, its Jacobian and `f_dc ∝ J/ξ`;
- `z = 1−ξ` and the moved `x_bj` and `ŝ`;
- the AP kernels, using the captured `g`, since `AP_reduced` reads `/strong/`;
- the luminosity rows from `dlum`;
- `(R1 + wgt3·log(μF²/Q²))·g^n·muR factor`, which includes the μF log.

The MINT ξ, y and φ fold factors and the y Jacobian are stripped from `R(x1)`.
Only rows whose incoming flavour differs from the underlying Born
(`parton_pdg ≠ parton_pdg_uborn`) are touched. Diagonal sectors are left alone,
because their remnant has a 1/ξ piece that is integrable only together with the
soft counterterms.

| case | S-row change | status |
|---|---|---|
| `E1_full_mean` | Every native off-diagonal remnant is replaced by one carrier per sector, `(1−2·cctiny)·∫₀¹dx1 R(x1)`. This is the conditional mean over (ξ, y, φ). The y integral is analytic because R depends on y only through θ(y>0). The ξ integral uses 16 random strata with antithetic pairs in t, where x1 = sin²(πt/2), drawn from a counter hash that never touches `ran2` | unbiased |
| `E3_xi_mean` | The conditional mean over ξ only, keeping the native y and φ | unbiased |
| `E4_drop` | Off-diagonal remnant removed | deliberately biased control |

H rows, the virtual stream, diagonal sectors and all other S terms are never changed.

## Rates (`rates.py`)

- All ordinary-stream (vn=2) proposals are used, accepted or rejected, each
  weighted by 1/bound. Within one split job, `E[g/bound]/E[f1/bound]` estimates
  `∫g/∫f1`.
- Each split job is scaled to `ans(1)` of its grid × (its events / the events of
  all splits sharing that grid). This is checked against `nevents_unweighted`.
- **Virtual stream (vn=1).** Its trials must carry no type-5 line and no carrier,
  and their S rows must be identical under every case. It is then added as an
  explicit, unchanged component taken from the same grids:
  - abs = `ans(5)`
  - signed = `ans(3)`
  - negative = `(ans(5)−ans(3))/2`

  This is needed because the step-2 sample contains far too few virtual trials
  (51 in DY, none in some channels) to estimate it.
- **Errors (`_err`).** Delta method on ratios of trial means. Trials are i.i.d.
  within a split job and the grids are held fixed. The noise of the inner
  randomised quadrature is part of the trial variance. All cases are paired on
  the same trials, so differences carry their correlations.
- **Errors (`_err_full`).** These add the step-1 errors (QSM) of `ans(1)`,
  `ans(3)` and `ans(5)`, taken as independent.
- **Closure.** `σ_abs` reproduces Σ(ans1+ans5), and `σ_signed` (native) is compared
  with Σ ans(2).

### `results.csv` columns

There is one row per scope (`total` or a grid such as `P0_uux_emep/GF2.0`, with
its splits pooled) and per case. Each value has `_err` and `_err_full` columns.

| column | meaning |
|---|---|
| `sigma_abs_pb`, `sigma_signed_pb` | rates of the case, in pb |
| `signed_change_rel` | σ_signed(case)/σ_signed(native) − 1; the closure test |
| `abs_ratio` | σ_abs(case)/σ_abs(native) |
| `neg_fraction` | (S_neg + H_neg + V_neg)/σ_abs(case) |
| `S_neg_frac`, `H_neg_frac`, `V_neg_frac`, `dS_signed_frac`, `pn_mass_frac`, `np_mass_frac` | fractions of the native σ_abs: negative masses, S signed change, and native \|S\| mass of rows turning pos→neg and neg→pos |
| `dS_signed_over_S_signed` | S signed change relative to the native S signed rate |

All rates are pre-Δr: the MINT integrand level that unweighting samples.

## Checks (`checks.json`)

- **Event identity.** The LHE records are byte-identical per channel, and the
  fingerprint is reported.
- **Bit identity at the native node.** Capturing the native line reproduces it
  bit for bit: ξ, y, ξ bounds, `x_bj`, `ŝ`, the three `degrem` coefficients,
  `local+R1 = wgt1` and `wgt3`.
- **Cross-fold identity.** The node agrees to rounding with the stripped native
  luminosity share at its own x1 and at every other ξ fold copy of the same Born.
- **Coverage.** There is one carrier per off-diagonal sector at every ordinary S
  point, and no y-fold violation.
- **Trial closure.** Per trial, the abs S + abs H sum equals f1 (asserted in
  Fortran).
- **Cross-check with `--trace`.** The summed native off-diagonal remnant per
  written S event matches the trace's `changed_remnant` and `remnant`. The trace's
  jet-cut fields are present.
- **Event-level and owner diagnostics** on the written S events:
  - sign transitions;
  - the total-variation distance of the S shower-scale owner law
    `pick_S_scale_owner(nonvirtual)`, (sector, fold), between the native and the
    E1/E3 weights;
  - the shift of the expected S shower start;
  - native Δr bookkeeping, from the LHE weight signs and, with `--trace`, `keep`
    and `moved`.

## Scope and limitations

- **Linear only.** Replacing R by E[R | Born] preserves every linear functional
  of the S weight, so the signed rate closes. It does not preserve anything
  nonlinear in the S row:
  - **|S| and the negative fraction.** These are the intended change.
  - **The S scale-owner law.** It is chosen ∝ |fold sum| and ∝ |sector weight|.
    The owner TV and the start-scale shift are only proxies; no shower-level
    observable was computed.
  - **Δr.** Its pool, capacity and mark depend on s.
- **Δr is not re-run.** All rates are pre-Δr. The native Δr still sees the native
  s, so post-Δr signs and H changes under E1/E3 were not measured.
- **Unweighting.** The grids and bounds were trained on the native integrand.
  The trial-level rates are unbiased regardless, but a real generation with E1
  rows would need its upper-bound failures re-checked.
- **y step.** The analytic y average relies on `deltaS = 1`, so R depends on y
  only through θ(y>0). E3 does not use this step.
- **Not covered.** Diagonal sectors, FSR type-5, non-MSbar schemes, QED split
  orders and vectorised generation are not handled. The hook stops on each of
  them, except diagonal sectors, which it skips by design.
- **Validated setup.** The only validated setup is DY (`p p > e+ e- [QCD]`, 13 TeV,
  nn23nlo, folding 2 2 1, Δr mode 1 with guard). The virtual-stream component and
  the step-1 normalisation come from the grids, not from the step-2 sample.
