# A signed integrand check for Higgs recoil

This test isolates a discrepancy in a weak-coupling **distribution**.
Counting accepted events alone mixes noise from integration, unweighting
and the shower. A private MINT step-1 run records the same first-emission
integrand before taking absolute values. The step-2 and shower tests use
separate samples.

For each draw, group all folded contributions by Higgs transverse momentum,
with edges 10, 20, 30, 50, 75, 100, 150 and 200 GeV, including both tails.
Keep the following seven entries per bin.

| Entry | Definition |
|---|---|
| R_X | Independent real contribution on the ordinary FKS folds |
| F₀ | Complement on X before survival |
| Y | Target real on the two independent Poisson lists, averaged before survival |
| F | Complement after survival |
| W | Combined resolved weight, with the S-origin term included |
| H* | Hard difference inside the resolved calculation |
| S₀ | Empty class |

The Fortran probe checks signed and absolute sums. It records the sum,
largest absolute contribution and outer product of the complete 63-vector
per iteration. The independent unit is a whole MINT draw. A fold, a
Poisson site or an entry of W and F from that draw is correlated with
the others. All powers of the strong coupling, including the two in
the squared effective vertex, scale with λ. Divide by λ³.

1. Test Y + F₀ against R_X. These integrate the same leading density on
   different measures. They need only agree after integration.
2. Form D = (W − Y) + (F − F₀) on each draw. A first-order remainder
   would leave a constant in D/λ³ as λ tends to zero. Inspect the
   next coefficient D/λ⁴ and its statistical uncertainty.
3. Compare the hard LHE spectrum with R from the independent real-only
   calculation plus the measured D, in matching units. The same R
   sample enters every λ block. The joint statistic includes that
   covariance. The after-shower test also contains recoil migration.

The real-only control uses the subprocess set of this export. The finite
quark-antiquark channel absent from it is quantified [separately](../real_control/higgs/RESULTS.md).

## Repeat the archived calculations

From the workspace root with `env.sh` sourced and single-threaded BLAS,
set `O` to a new scratch directory. The repeated data have distinct
filenames in the note to keep their seeds and hashes separate.

```sh
V=MadGraph7/tests/validation/deltar/local_emission
D=MadGraph7/dev/notes/amcatnlo_deltar/data
P=$V/integrand
mkdir -p "$O/repeat"
for key in inputs summary resolved; do
  cp "$D/first_replica_$key.csv" "$O/repeat/first_weak_$key.csv"
done
python3 -I "$P/weighted_moments.py" "$P"/evidence/L* --events "$D" --out "$O"
python3 -I "$P/repeats.py" "$D" "$O/repeat" "$O" "$O"
python3 -m pytest -q "$P/test_integrand.py"
```

`first_weighted_{bins,cov,tests}.csv` records the integration and event
comparisons. `first_replica_{bins,fits,tests}.csv` gives the original,
repeat and pooled event results. The scripts check the independent seeds,
LHE identities, accepted counts and runs with a nonzero bound correction
before pooling. The tests at different lower cuts and the fits with
different powers share data.

## Regenerate a weighted run

Use a private, fixed-coupling, mode-3 Higgs export at each level
`k = 2, 3, 4, 5, 6` with folds (2, 2, 1), kernel 1, fixed hard difference,
crossed complement survival and no infrared projection. The working
source hashes are pinned in `probe.py`. The checked-in moment files
allow reanalysis after the production source changes. When porting
the probe, review every insertion into the estimator before updating
those hashes. Use the matching step-0 channel grid, before any adaptation
in step 1. The step-1 input determines the remaining switches.

```sh
python3 -I "$P/probe.py" "$export_path" "$scratch/L$k" "$seed" \
  --count 40000 --iterations 5 \
  --grid "$step0/real/SubProcesses/P0_gg_x0_no_ta/GF1.0"
```

Each level has its seed, grid, card and source hashes in
`evidence/L$k/provenance.json`. The five integrations have 200,000
draws each. Large raw MG exports are unnecessary for the archived
analysis. The coupling test at fixed cuts does not establish the
resummation at small recoil.

## Pair the upper-bound and infrared choices on the same MINT points

The samples used by sections “How much real radiation is projected?”,
“What lifting the MC bound can change” and “A threshold can spoil the expansion”
were evaluated using three mode-3 exports from MG7 revision `247c05f295`.
`paired.py` checks all four pinned Fortran files, the settings and the input
channels. Use the exact pre-training grid snapshot from the step-0 worker.
The later grids in the finished export have already been adapted. Each
probe starts in an independent directory. No input export is changed.

From the workspace root, with the validation environment active, the
commands below recreate the two integrations and the support test.
Choose an empty location for `W`.

```sh
P=MadGraph7/tests/validation/deltar/local_emission/integrand
R=local_radiation
W=$R/paired_bound_rerun
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$W"
paired_measure() {
    process=$1
    result=$2
    shift 2
    nice -n 18 python3 -I "$P/paired.py" "$R/runs/${process}_rawmc" \
        "$R"/workers/lr_${process}_rawmc_mint0_*/real/SubProcesses "$W/$result" "$@"
}
paired_measure top top --seed 60471 --workers 2
paired_measure dy dy --seed 60631 --workers 2
paired_measure higgs higgs --seed 60851 --workers 2
paired_measure dy guard_dy --seed 60631 --support --trace
paired_measure top projection_top --seed 91407 --points 7500 --projection --workers 2
paired_measure dy projection_dy --seed 91448 --projection --workers 2
paired_measure higgs projection_higgs --seed 91489 --points 12000 --iterations 5 --projection
for opt in '' '--projection'; do
    nice -n 18 python3 -I "$P/paired_analysis.py" "$W" "$W/report" dy higgs top $opt
done
nice -n 18 python3 -I "$P/paired_analysis.py" "$W" "$W/report" dy --support
paired_measure dy origin_dy --seed 60632 --select P0_ddx_emep/GF2.0 --trace
cmp "$W"/{origin_dy,dy}/SubProcesses/P0_ddx_emep/GF2.0/integrands.dat
```

By default each channel uses 6,000 draws per iteration and four iterations.
The trace records marks with site coefficient above 100,000, at most
15,000 per channel. In the traced channel, each kernel had 2,778 marks above
that value. Every one came from a bottom-antibottom Born row. The control
removes the normalized hazard on an incoming heavy-flavour row whose Born
factorization scale is at or below the top of the shower's forced-conversion
region. It transfers the same resolved real target to the complement. Neither
a small fractional sign cost nor agreement of the finite-coupling rates by
itself establishes a uniform expansion near a tiny Born density.

The derivative integration holds the Born coupling powers and PDFs fixed,
scales R, M and N−B by λ, and takes L to 1+λ(L−1). The actual finite-λ
weight uses the generator's screen. The Taylor coefficient uses the
pointwise λ→0 limit. This distinction exposes the counterexample. The code
sums signed weights and stores their full cross-products before combining
iterations. Each channel is integrated independently. `first_shift` compares
the projected first coefficient to **all** real radiation, including the
loss at the cutoff. `defect` measures the leading coefficient difference
between the two kernels with the **same** projection. `rich128` is
2 D(1/256) − D(1/128) − D(0). Its null tests resolve ordinary curvature.
A nonzero value at one finite λ is compatible with a quadratic falloff.

The projection probe accumulates the exact R, the technical floor, discarded
massive FSR and the smooth ISR loss separately. The numerator of each
`*_pct` is a signed integral in pb. Its uncertainty uses the covariance with
R. `proj_defect` and `keep_defect` are local absolute differences on X.
`proj_test` and `keep_test` compare the fluctuating Y estimate with X.
`sample_test` subtracts the independently computed loss from their paired
difference. Above 30 GeV in the top sample its error is sensitive to rare
boosted emissions. Do not interpret the small nominal error on this
difference as an error on the full projected rate.

For a direct noninterference check, run `paired_measure top plain --plain`
and `paired_measure top instrumented` with the same `--select P0_gg_ttx/GF1.0
--points 200 --iterations 2 --seed 28017`. Compare `res_1`, `mint_grids`
and `grid.MC_integer` in the channel directories. All three agreed byte
for byte in this control, also with `--projection`.

## Restore the smooth ISR projection at the real point

For the native calculation use `--mode 3 --kernel 2 --ordering 2
--pt0 2 --isr-restore --isr-cover --common-ceiling --folds 2`. Leave
`--project` off. This preserves the resolved first real coefficient
above the technical floor. An independent option `--hf-guard` confines
heavy-flavour evolution to ordinary histories. Keep the massive FSR
projection off to isolate the ISR term.

The archived comparison used an instrumented export at revision
`6b99a80a85` or an equivalent generator with version 5 grids. To repeat
that control only, replace `--isr-restore` by `--project`, add
`--prepare-only` and apply `recover_export.py` before integration.
For the combined variation apply the [shower input change](../sudakov/README.md)
first. The instrument refuses a generator which already has the switch.

```sh
python3 -I tests/validation/deltar/local_emission/integrand/recover_export.py ../local_radiation/runs/dy_restore
```

The missing resolved contribution at t has raw weight
C = (1 - rho) min(R, r max(M, 0)) on a passing, supported real point.
The existing two independent Poisson lists supply estimates E1 and E2
of the probability of no harder outcome. Credit C E1 E2 to the real
complement. Subtract C E2 from the underlying Born weight of list one
only for outcomes at or below t, and C E1 from list two in the same way.
This includes empty outcomes and ties. Since each list has weight one
half, the sum of these payments equals the credit on each draw. Harder
outcomes remain unchanged. The conditional mean credit is C Pi(t)^2.
It restores C in the first real coefficient at fixed resolved scale.
It vanishes like the regulator squared over t squared far above the
infrared region. No extra events have a separate normalization.

`test_recover.py` compares both Fortran implementations with enumeration
over all mark choices for small lists, including signed weights,
saturation, exact ties, empty lists and multiple restored terms.
The comparison with a single survival factor and the undamped target
is a test of the higher orders, with no change to the integrated rate.

### Compare the switch with the original implementation

Use the output of integration step zero as the shared input. Each build
then constructs a fresh envelope and generates its own events. The replay
uses the supplied channel and copies the export into a new directory.
Run from the workspace root. For example, with `TRAIN` pointing to
the original step-zero export, use

```sh
D=MadGraph7/tests/validation/deltar/local_emission/integrand
W=local_radiation
python3 -I "$D/restoration_replay.py" "$W/runs/dy_restore" "$TRAIN/SubProcesses" \
    P0_uux_emep/GF1.0 "$W/build/replayv6/dy_restore" --seed 301652
```

The [recorded comparisons](restoration_replay.json) use consecutive
seeds starting at 301652 in file order. The controls ending in `_restore`
include the original instrument. Those ending in `_retain` keep the
undeformed complement. In each channel the current build reads its own
version 6 marker, while the control reads version 5. The comparison
excludes that marker and the final diagnostic column in `first_audit.dat`.
It requires identical signed and absolute integrals, the other envelope
records, trial weights, selected signs and unweighted event files.
It checks one channel per process, without the optional heavy-flavour
and Born-scale changes.

### Sparse high-recoil projection

`projection_repeat.py` recomputes the top comparison on two independent
copies of the projection measurement. The input directories are
`projection_top` and `projection_top_2` inside the supplied root. The
source, input cards and channels must agree. Overlapping seed intervals
and duplicate moment files invalidate the repeat.

```sh
python3 -I "$D/projection_repeat.py" "$W/paired_bound" "$W/build/rep_mass"
```
