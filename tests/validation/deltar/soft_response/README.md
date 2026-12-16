# Test a soft angular correction in stable top production

These are validation tools, separate from the run-card options. They patch
private process exports for this study. Start from the MadGraph7 root, with
the build and source samples from the [main guide](../README.md).
Use fresh scratch directories outside either repository. Do not reuse
modified grids across variants. The grid markers in MG7 do not identify
these private modifications.

## Definition and scope

For each gluon emission map use its own projected Born, the real gluon
boosted into that Born's centre-of-mass frame, and its transverse momentum
relative to the beam. Define

    x = kT / M_B
    ρ = E_conn / K
    a = αs(M_B) (C_1 + C_2) / π
    F = 1 − [1 − clip(ρ, 0, 1)] x²/(x² + c²) [1 − exp(−a log²(1/x))].

M_B is the pair mass. For the running-coupling study the profile uses
one-loop five-flavour running with αs(91.1876 GeV) = 0.118 and the Casimirs
of the incoming legs. Use F = 1 for a quark emission or x outside (0, 1).
Each map contributes a factor F on its type-12 S and type-13 H lines
only. Keep the G replacements, the real matrix element, the tabulated
Δ, the output shower and its cuts unchanged. Type 12 is evaluated at
every S fold point, type 13 in each native H history. The two integrals
can compensate even though they have different Monte Carlo estimators.
Signed closure after integration tests this.

The [soft-current probe](../soft_current/README.md) defines the numerical
kernel sum K and the angular pattern E_conn. `angular.f` computes their
strict soft limit directly, with the common g² B/ω² removed. Set v_i = p_i/E_i
for the three-momentum in the Born frame, β_i = |v_i| and u_i = 1 − v_i · n
for gluon direction n. For a stable equal-mass pair,

    K = sum_beams 2 C_i/u_i + sum_t,tbar C_F β_i (1+z_i²)/u_i
    z_i = 1 − (1−β_i²)/(2u_i)
    W_ij,i = 2(1−v_i · v_j)/[u_i(u_i+u_j)] − (1−β_i²)/u_i².

For E_conn sum the contributions from both ends of each colour line,
C_end W_ij,i with C_end = C_A/2 for a gluon end or C_F for a quark end.
Average over the leading Born flows using their MG7 probabilities.
This flow-averaged factor multiplies the term at the sampled flow.
The ratio equals one for a colourless Born final state. The active code
is restricted to the stated 2 → 2 top test. DY is a null check only.

The clipped ratio alone would make a first-order differential change
with the original shower. It is a diagnostic. The full F differs from
one by at most a log²(1/x) min(1, x²/c²) for fixed c > 0. This adds
one power of αs to an O(αs) counterterm relative to Born. The change
is integrable even if the unsigned soft density behaves as dx/x times
logs. The argument is for a single hard scale with massive outgoing
quarks, fixed perturbative ratios and fixed conditional shower inputs.
It gives no guarantee of a small coefficient at finite coupling, and
does not cover narrow massless jets, merging, decays or other showers.

## Reconstruct the response before unweighting

Use the 50,000-event `top_guardinspect` control with KL summation,
folding 2 2 1, a sampled Born flow and a separate virtual stream.
`P`, `F` and `H` below have the meanings in the main guide. `F` in the
shell commands is a directory. Set the Python, Pythia and compiler
environment as in the main guide.

```sh
set -e
T=tests/validation/deltar
D="$T/soft_response"
A="$PWD/../angular-study"
mkdir -p "$A"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -I "$D/replay_observer.py" "$P/top_guardinspect" "$A/recorded" --jobs 3
python3 -I "$D/run_soft_response.py" --export "$P/top_guardinspect" \
    --recorded "$A/recorded" --trace "$P/traces/top_guardinspect/trace.npz" \
    --work "$A/probe" --out "$A/response" --jobs 3
python3 -I "$D/frozen_response.py" --recorded "$A/recorded" --work "$A/probe" \
    --guard "$P/observables/top_guardinspect.lhe" --showers "$H" \
    --out "$A/response/bins.csv"
```

The observer checks every channel event and MINT audit file. It records
all proposals, including rejections, each weight row and its individual
MC terms. `soft_batch.py` calls the numerical kernel probe at
ω = 10⁻³ GeV × max(1, M_B/1000 GeV), above the MG7 technical cut.
For the 144 near-threshold calls with no numerical probe the passive
estimator uses unity. The independent analytic calculation below measures
the impact. To reuse work from the same inputs, supply `--skip-probe` or
`--reuse-rows` with `--manifest` pointing to the previous manifest.

For each row use the unchanged terms plus the sum of F times the native
MC contributions. Average every trial with inverse MINT bound, normalizing
to the ordinary and residual step-1 integrals separately. Pool splits
at fixed event shares and propagate paired statistical errors conditional
on those grids. The total negative fraction has the new absolute integral
in the denominator. H, S and virtual negative magnitudes and signed
changes in `summary.csv` use the native absolute integral. `scaling.csv`
checks the numerical limit on a subset at three probe energies.
See `checks.txt` for rate closure, map failures and the comparison with
the written-event trace.

| Variant | Multiplier on the original MC lines |
|---|---|
| `native` | 1 |
| `veto`, `lcf` | Clipped or raw ρ without the extra-order factor |
| `smooth_c*` | 1 + (ρ − 1) ω²/(ω²+c² M_B²), with kT substituted for ω in the `_kt` case |
| `gate_c*` | F above for c = 0.025, 0.05, 0.10 or 0.20 |
| `weak_j` | F at c = 0.05, scaling only the profile exponent by 2⁻ʲ |

`frozen_response.py` uses the 12 pre-existing `ksafeaudit` showers per
hard event after checking the hard-event match. It multiplies a recorded
event by its new row divided by the original row. This tests spectra at
unchanged labels before Δr. Ratios can be arbitrarily large near a
cancellation, and an exact zero of the native weight may have no sampled
event. Treat the error as an empirical estimate. The common positive
proposal below avoids division by the native row. The archive names
for the three CSVs start with `angular_`.

## Check the analytic formula on the same points

```sh
python3 -I "$D/insertion.py" "$P/top_guardinspect" "$A/shadow" --jobs 3
python3 -I "$D/check_angle.py" "$A/shadow" "$A/probe" "$A/response/comparison.csv" \
    --recorded "$A/recorded"
python3 -I "$D/insertion.py" "$P/dy_guardinspect" "$A/shadow_dy" --jobs 3
python3 -I "$D/check_angle.py" "$A/shadow_dy" --dy "$A/response/dy_null.csv"
```

The passive insertion writes `angular.dat` and leaves the weights
untouched. Match calls by sector, sister, flavour, mass and transverse
momentum. Compare ρ and F for every map with a numerical kernel and
check the expression a second time in Python. `rate_bound` sums the
absolute MC terms times the absolute multiplier difference with inverse
bound weights, divided by the ordinary absolute integral in that job.
The `threshold` rows refer only to the numerical exceptions. The DY null
check is insensitive to the longitudinal boost because the Born final
state is colourless.

## Generate independent samples

The active insertion runs in steps 1 and 2 on fresh exports. Use scalar
MINT, one S fold set (`MCSFoldCopies` = 1), unmerged nominal pp QCD Δ
with Pythia 8, virtual in S, full virtual helicities, grouped H histories,
a fixed outer flow, no Born spreading, one guarded symmetric trial and no
S ceiling. The scripts choose these cards. Step 0 trains on the original
integrand. All seeds and event counts are set in `pilot.py`.

```sh
R="$A/runs"
O="$A/results"
mkdir -p "$O"
for tag in angle05 angle025 angle10 anglefree joint05 joint025; do
    python3 -I "$D/pilot.py" "$R" prepare "$tag" --jobs 3
    python3 -I "$D/pilot.py" "$R" generate "$tag"
    python3 -I "$D/pilot.py" "$R" shower "$tag" --driver ./shower_deltar
done
python3 -I "$D/analyse_pilot.py" "$F" "$R" "$O" --direct joint05 joint025
```

* The reference is the independent 200k `top_repinspect` sample.
  `angle05`, `angle025` and `angle10` use c = 0.05, 0.025 and 0.10.
  Mode 1 consumes scale and trial random draws and writes the hypothetical
  Δr retention. It leaves the angular weights unchanged by the transfer.
* The inserted code divides the type-12 contribution by its positive
  factor **only** when computing the sector, fold and resonance-parent
  probabilities. The conditional label law is therefore the mode-1 native
  one at that point. The S vs H probability, chosen flavour row and
  distribution of written scales over events can all change. `anglefree`
  instead lets the modified weights enter those probabilities at c = 0.05.
* `joint05` and `joint025` apply Δr during integration and generation in
  mode 2 after modifying the MC lines. Compare each to its own mode-1
  prediction. The comparison uses signed distributions in pb. All direct
  files contain unweighted events with a physical sign.
* The two earliest mode-1 exports stored line factors at generation only.
  No step-1 draw consulted them in mode 1. The current insertion stores
  them also in step 1 for mode 2. The scalar and one-copy checks now fail
  early on incompatible cards. The archived runs all used scalar MINT and
  one copy. `analyse_pilot.py` checks the module and sample size.

## Bound the weights in the paired comparison

```sh
python3 -I "$D/pilot.py" "$R" prepare anglepaired --jobs 3
python3 -I "$D/pilot.py" "$R" generate anglepaired
python3 -I "$D/pilot.py" "$R" shower anglepaired --driver ./shower_deltar
python3 -I "$D/paired_analysis.py" "$R" "$O"
```

**Never analyse the artificial positive LHE by itself.** Use the
`angular.weights` sidecars for each channel. For each row j of a scalar
proposal set D_j to the largest magnitude across the native and four
angular weights W_mj before transfer. MINT unweights the sum of D_j and
selects the row with probability proportional to D_j. The signed scores
are W_mj/D_j before and W_mj times its own retained fraction divided by
D_j after transfer. They are bounded by one, including at a zero of one
of the predictions. Transfer conserves the signed sum of each model
and never increases its row magnitudes. These checks run before selection.

Match sidecars to the shuffled event file by digest. Only multiply the
proposal normalization by the score once. The sign fraction for a model
is the sum of its negative score magnitudes divided by the sum of all
its absolute scores. It estimates the fraction in a separately unweighted
run. A score-weighted file itself has different statistical power.
`pilot_proposal.csv` checks the normalization against the native signed
integral. `pilot_paired_rates.csv` and `pilot_paired_bins.csv` use the same
400,000 hard events and shower outcomes. In these files c = 0 denotes
the native model (`gate_active=0`), never the c → 0 limit.

The proposal keeps the native scale and resonance probabilities for
every model. `anglefree` is outside its scope. Reuse one scale choice
and cache each S flavour's auxiliary trial across all five models.
The history and transfer counters in the log count visits across five
models. They cannot be used as actual shower call counts.
The 400k sample used an ordinary bound multiplier of two. A subsequent
guard-only revision clears the tag array on a new point and checks zero
scale logs on each MC line. It reproduced the original score sidecar,
LHE and MINT audit bit for bit on an 85-event channel replay.

## Repeat at small coupling

Use the same special output shower as in the [joint scan](../joint_scan/README.md).
The [criteria](weak_criteria.md) specify the first-order control,
the two primary observables, the powers and the fit windows.

```sh
W="$A/weak"
python3 -I "$T/joint_scan/generate.py" "$W" build
for level in 0 2 4 5 6 7 8; do
    for action in prepare generate shower; do
        python3 -I "$D/pilot.py" "$W" "$action" anglepaired --level "$level" \
            --driver "$W/shower_fixed"
    done
done
python3 -I "$D/weak_angle.py" "$W" "$O"
```

Each level has 100,000 new proposal events. The fifth model here omits
the explicit radiator at c = 0.05 so that a leading mismatch should
survive. This model is deliberately inconsistent with the unmodified
shower. The change in H, S and the resolved rates is relative to the
signed native rate. The fitted λ² model is nested in the model linear
in λ if the latter is allowed a zero leading coefficient. A good linear
fit alone does not establish a nonzero first-order term. Inspect the fitted
coefficient, the signed inclusive residual and the paired ratio as well.

## Additional auxiliary trials

The one-trial result became very sparse at small coupling. On the same
five weakest samples, keep the hard event, all available partners and
the output shower. Reproduce the original mark first. Use a separate
random sequence for two new blocks of four S or 512 H trials, and average
the signed increments. The common envelope selects the event independently
of that mark. The extra trials condition on this selection and cannot
replace integration and generation of a new hard sample.

```sh
for level in 4 5 6 7 8; do
    python3 -I "$D/repeat_mark.py" "$W" "$A/repeated" "$level" --jobs 3
done
python3 -I "$D/analyse_repeats.py" "$W" "$A/repeated" "$O"
```

The output files are `repeat_samples.csv`, `repeat_response.csv` and
`repeat_fits.csv`. A failed shower trial contributes zero. Both blocks
use the same events, so their difference isolates the auxiliary noise.
The main errors treat the original hard events as the statistical units.

## Independent checks of the angular study

Use `python3 -I "$D/compare_pilot.py" "$F" "$R" "$O"` for the comparison
of all independent unweighted runs with their common proposal. The input
directory `F` must include both `top_repinspect` and `top_repdirect`.
The [crossing test](crossing/README.md) compares forward and inverse
history factors. The [first-emission study](veto/README.md) checks
continuation after a veto and a single fresh retry. The [jet study](jet/README.md)
repeats the angular response on the DY + jet proposals and separates
the effect of the generation cut.
