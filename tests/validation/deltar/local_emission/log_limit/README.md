# Integrated soft and collinear coefficients

This checks a property of the QCD ingredients of the generator. It samples
massless Born legs and uses the real, the full subtraction and the joint
flavour sum at one radiation point. An independent integral of the
soft-collinear splitting law supplies the reference. An agreement of the
inclusive NLO rates would have no sensitivity to this coefficient.

## Reproduction

Run from the MG7 root with a compiled mode 3 export and a generation job's
input and grids. Use the bounded native prescription and default ordering.
Place the output outside the export. The private executable replaces
Poisson draws with quadrature nodes, then exits after the requested number
of supported Born configurations. Its event stream has no physical meaning.

```sh
T=tests/validation/deltar/local_emission/log_limit
channel="$WORK/runs/dy_dr/SubProcesses/P0_uux_emep/GF1.0"
for profile in both soft coll
do
  python3 -I "$T/probe.py" "$channel" "$WORK/dy_$profile" --profile "$profile" --sample 240 --seed 9852
done
python3 -I "$T/analyse.py" "$WORK/integrals.csv" "$WORK/dy_both" "$WORK/dy_soft" "$WORK/dy_coll"
```

The prefix of each output directory identifies the channel. The suffix
specifies the limit. The published tests used these five channels.

| Prefix | Born process | Generation input |
|---|---|---|
| dy | u ū → e⁻ e⁺ | P0_uux_emep/GF1.0 |
| higgs | g g → H | P0_gg_x0_no_ta/GF1.0_10 |
| top | g g → t t̄, incoming legs | P0_gg_ttx/GF1.0_1 |
| jetq | g u → u e⁻ e⁺ | P0_gu_uemep/GF1.0 |
| jetg | u ū → e⁻ e⁺ g | P0_uux_emepg/GF1.0 |

Each source record contains hashes of both first-step sources, grid and
seed inputs, and the raw numerical data. Independent samples can differ
statistically. Sampling is conditional on the generation grids. These
averages describe the coefficient at the tested Born points.

## Integration

Write x and y for the regulated radial and angular chart coordinates
before conversion to FKS variables. The change of variables from cube
coordinates to X = −ln x and Y = −ln √y includes both cutoff Jacobians.
Integrate positive offsets u and v from the origin of each window with
u + v < D, using a square mesh of spacing 3/8. Each boundary triangle gets
half weight. Independent randomized azimuths sample any spin dependence.
The deepest window starts at (9.5, 4.18). In the soft or collinear checks
the other coordinate starts at 0.1. The joint soft-collinear coefficient
per leg is 2 αs C / π, so the integral for the massless legs combined is
αs D² Σ C / π. The singular coefficient is probed even below the technical
floor by setting the diagnostic resolution to zero.

One real-scale coupling is replaced by 0.118 for all marks, with the
remaining factors including the native PDFs left in place. The diagnostic
evaluates the actual split with and without an intensity bound and with
the leading proposal term alone. It also integrates a prescribed one-loop
profile 1/[1 − r(u + v)/D] with r = 1/2. The analytic factor relative to
the constant-coupling answer is 2[−ln(1−r) − r]/r². This tests the
logarithmic integration and the shape of the coefficient. The prescribed
profile cannot test the running coupling selected by a shower tune.

## Columns in the result

* `real`, `native`, `free` and `capped` are integrals divided by the
  massless soft-collinear result for R/B, M/B, the unscreened rate
  and the rate with the intensity bound. `combined` checks the leading
  coefficient of the first emission plus the explicit complement.
* `survival` averages exp(−Σ Γ) only after summing the legs of a Born
  flavour. `survival_ref` uses the analytic coefficient on the same
  region. Neither includes radiation elsewhere in phase space.
* `anchored_over_real`, `l1_over_real` and `remnant_over_real` use the
  measured real as denominator. They also apply to the single-limit
  profiles where the double-log reference no longer applies.
* `missing` diagnoses a nonzero resolved rate outside proposal support.
  A failure stops the analysis. `dressed` includes the prescribed
  one-loop profile in numerator and denominator.

At each geometric point all positive Born flavours are averaged with
their Born weights. The quoted errors are standard errors across sampled
points, conditional on those grids. They exclude quadrature bias. The
test does not cover massive dead cones, evolved PDFs near thresholds,
the physical low-scale screen or subsequent shower emissions.

## Finite scales with the running rate

`resolved.py` calls the same production split with the configured scale
floor, running coupling, PDF evolution and screen. It replaces the marks
on the two lists by quadrature nodes and reads the rates immediately
after the split, before any list probabilities are used. This diagnostic
does not generate an event. One point per cell of a 12 by 10 rectangle
in −ln x and −ln y, with independently sampled azimuth, spans the full
regulated radiation cube of each leg. Reconstruct the density in the
original cube using the same two square roots as the generator. Check
the instantaneous rate, bound shortfall, complement and scale of all
contributing marks. In particular the sum of marks at a site has one
bound, even when it includes several flavour channels. Massive legs
participate in the resolved test.

For example, with the same channel as above and two independent seeds

```sh
python3 -I "$T/resolved.py" "$channel" "$WORK/A/dy_physical" --sample 460 --seed 18913
python3 -I "$T/resolved.py" "$channel" "$WORK/B/dy_physical" --sample 460 --seed 27934
python3 -I "$T/resolved_integrals.py" "$WORK/physical.csv" "$WORK/A" "$WORK/B"
```

The five channels in the order jetq, jetg, dy, higgs and top use successive
seeds starting at 9850 for the coefficient test, 18911 and 27932 for the two
resolved samples. Each suffix in the coefficient test uses the same seed
as the other two suffixes in that channel. The samples are correlated
across windows. Source hashes, input grids, seeds and dump hashes are
in [first_probe_sources.json](../../../../../dev/notes/amcatnlo_deltar/data/first_probe_sources.json).

* `free` integrates the running rate before the proposal bound. `bounded`
  integrates the actual rate. `twice` uses twice the intensity at the
  same nodes. `lost` is the integral of the positive excess over the bound
  divided by the integral of the free rate. `lost2` doubles the bound.
  The rate includes all marks with positive real weight above the
  flavour-specific floor. The extra weight in the real complement must
  be distinguished from a loss of signed rate.
* Rates are summed over the selected legs. Each point is averaged over
  its positive Born flavours in proportion to their Born weights, then
  averaged uniformly over sampled points. Even rows with zero intensity
  contribute to the denominator. Errors cluster all nodes and flavours
  of each Born point and include numerator–denominator covariance.
  These are diagnostics conditional on the MINT sampling grids. An
  inclusive hadron-level average or survival curve requires a separate
  calculation.
* The region names use energy fraction below 0.1 and angular coordinate
  below 0.01. `double` requires both and a massless emitter, `soft`
  and `collinear` require only the respective condition. The x threshold
  for an incoming emitter uses the mapped energy fraction. The scale
  windows are open at the lower edge and closed at the upper edge. The
  broad windows overlap the smaller ones. The double-limit column
  `vs_soft` compares to the soft-collinear coefficient on the same active
  sites. Its domain can still include hard or finite-angle corrections.
  It is not an independent measurement of missing phase space.

## The resolved Sudakov exponent on the same Born events

The high-mass samples open a wide logarithmic interval. They are
fixed-coupling tests, with no interpretation as phenomenological cross
sections. The beams each carry 100 TeV. The Drell–Yan mass cut is
20 TeV and the mass of the effective scalar is 25 TeV. The reference
scale and PDF scale are both 100 GeV. Select only light DY Born rows
(u, d, s and antiparticles) to avoid forced heavy conversions.
The two gluon legs give the complementary colour check.

### Build the samples

Use the workspace shell environment, including `PYTHIA8` and
`PYTHIA8DATA`. The generator commands need the MadGraph7 directory
as the working directory. Use a new directory for each work root.
Each sample below is independent except the deliberate shower repeat.
For an example the DY row at level 3 can be rebuilt as follows.

```sh
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=tests/validation/deltar/local_emission/log_limit
W="$PWD/local_radiation"
(cd MadGraph7 && nice -n 18 python3 -I "$T/scale_probe.py" "$W/llbig" \
    dy --events 6000 --factor 200 --level 3 --seed 762027)
T="MadGraph7/$T"
nice -n 18 python3 -I "$T/scale_shower.py" "$W/llbig" dy --seed 72101 --replicas 384
```

Use the values in `first_curvature_inputs.csv` for the other rows. For
the scalar also give the generator its model path using `--model`.
The optional `--ctiny N` replaces the common ISR angular endpoint
by 5 times 10 to the power −N in the private export. Its default, 7,
leaves the code unchanged. The fine DY sample in `llfloor` uses `--ctiny 10`,
level 3, seed 767823, 6000 events, and 384 showers from seed 79101.
To repeat an existing shower in a fresh
work root, copy its `data/` records, the source files for the validation
of the generator card, and its banner with the same relative paths.
Then invoke only `scale_shower.py` with the new seed and replica count.
The scalar repeat uses seed 77101 and 900 replicas after the first
384 starting at 73101. The sets are disjoint and share the same hard
events. Each repetition is a full pass through the Born LHE file.
The counter reads the first accepted ISR branching or an empty shower.

### Integrate the endpoints and fit the curvature

```sh
nice -n 18 g++ -std=c++17 -shared -fPIC -O2 -I"$PYTHIA8/include" \
    "$T/edge_pdf.cc" -o "$W/edge.so" -L"$PYTHIA8/lib" \
    -Wl,-rpath,"$PYTHIA8/lib" -lpythia8 -ldl
set -- --run dy dy "$W/llbig" --run dy4 dy "$W/llhalf"
nice -n 18 python3 -I "$T/angular.py" "$W/angle" --lib "$W/edge.so" "$@" \
    --run dyfine dy "$W/llfloor" --run cover dy "$W/llcover"
set -- "$@" --run higgs higgs "$W/llbig" --run higgs4 higgs "$W/llhalf"
nice -n 18 python3 -I "$T/curvature.py" "$W/curvature" "$@" \
    --run dyfine dy "$W/llfloor" --run cover dy "$W/llcover"
nice -n 18 python3 -I "$T/endpoint.py" "$W/edge" --lib "$W/edge.so" "$@" \
    --replicate higgs "$W/llrep"
```

To reproduce the fits from the compact archived means and covariance
matrices, copy the `first_angle_*`, `first_curvature_*` and `first_edge_*`
CSV files to a scratch directory. Give each script the scratch directory
as its only argument. This operation needs neither event files nor the
shared library.

- `curvature.py` measures the mean of the integrated intensity, the
  negative logarithm of the **mean survival** for each generator, and
  paired differences. The free terms are a constant and a single log.
  Only the quadratic coefficient is reported relative to the sum of
  the two incoming Casimirs times the coupling over π. All thresholds
  exceed the applicable restart. The extended window down to about
  1.5 GeV applies to light DY only.
- `endpoint.py` instead needs the mean of the **conditional exponent**.
  With n survivors in R independent showers, H(R) − H(n) estimates
  the first R terms of the logarithm series, with H the harmonic sum.
  It remains finite when a sample has zero survivors. The minimum
  observed survivor count is archived to diagnose truncation. Rows
  with vanishing external shower PDF are excluded only from the
  analytic PDF-ratio tests. The library uses the actual set 15 at the
  frozen scale. The finite-z integral is exact for the specified
  massless splitting model. Its accuracy for the shower is measured.
  The pooled test recomputes H after adding survivor counts by Born row.
- `angular.py` compares the difference of conditional exponents to
  the lost collinear integral below the FKS angular floor. It computes
  the lower z boundary independently of the generator. Each derivative
  is an interval average. Tests use the covariance of the full
  difference, including correlations with the predicted term. Each
  fit uses its own covariance, so the curvature of a difference can
  differ slightly from the difference of two fitted curvatures.

## Resolved angular coverage

A fixed numerical angular cutoff can remove resolved radiation at
large ratios of Born mass to restart scale. This loss occurs before
proposal saturation or shower continuation. For an asymmetric ISR map
write y = (1 − cos θ)/2 and x for the Born momentum fraction of that
beam. The real fraction x/z is at most one. Consequently

    t² = Q² (1 − z)² y/z ≤ Q² (1 − x)² y/x,     Q² = ŝ_B.

The optional mode 3 setting `deltar_isr_cover = True` takes the smaller
of 5 × 10⁻⁷ and q₀² x / (Q² (1 − x)²) for the angular endpoint. At
any smaller y the evolution scale and the beam transverse momentum
are both below q₀. The same endpoint enters the real map, its inverse,
the counterevent coordinates and the list density. The auxiliary Born
integration keeps its original endpoint. The option needs the asymmetric
map and stops if the angular interval would require precision below
128 times double-precision machine epsilon. It leaves soft-energy and
final-state endpoints unchanged. Regenerate grids after changing it.

For the independent adaptive check run these two commands from the
workspace root after defining W as above. The private export uses the
actual run-card switch, without a numerical edit to the map. Use the
`cover` rows in the fit commands above.

```sh
T=tests/validation/deltar/local_emission/log_limit
(cd MadGraph7 && nice -n 18 python3 -I "$T/scale_probe.py" "$W/llcover" \
    dy --events 8000 --factor 200 --level 3 --seed 767843 --isr-cover)
nice -n 18 python3 -I "MadGraph7/$T/scale_shower.py" "$W/llcover" dy \
    --seed 81101 --replicas 384
```

## Forward radiation at the physical beam energy

The integrated angular check uses positive Born rows and two independent
Poisson lists per row. Thin the common list by removing each ISR mark
with y below the fixed angular cut. This isolates the omitted angular
region at fixed density on the overlap. The statistics use independent
Born draws. `strip.py` checks the invariant ordering variable and the
longitudinal bound on every ISR mark. It reconstructs the full survival
and integrated rate for kernel 1 before comparing the two boundaries
for kernels 1 and 2. The column `shift` is adaptive minus fixed. The note
plots its negative. Hard cross sections and the shower after the first
emission are outside this test.

Use the workspace root and a new output directory. The three leading-order
Born samples have the same parameters as in the other 13 TeV probes.

```sh
W="$PWD/local_radiation/forward_rerun"
T=tests/validation/deltar/local_emission/log_limit
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
(
    cd MadGraph7
    nice -n 18 python3 -I "$T/strip_probe.py" "$W" dy --events 18000 --seed 81126
    nice -n 18 python3 -I "$T/strip_probe.py" "$W" higgs --events 10000 --seed 81127 \
        --model ../baseline/src/MG7/models/HC_NLO_X0_UFO-heft
    nice -n 18 python3 -I "$T/strip_probe.py" "$W" top --events 12000 --seed 81128
)
nice -n 18 python3 -I "MadGraph7/$T/strip.py" "$W" "$W/summary" dy higgs top
```

For the two samples generated before the stable light-cone formula, use
`strip_replay.py OLD NEW PROCESS` on the original draws before analysing
NEW. This checks the numerical change without resampling the Born states.
At large rapidity the direct dot product can subtract two energies that
agree to nearly machine precision. The massless FKS leg obeys
`(E−pz)(E+pz)=pT²`. The implementation uses the large light-cone component
and pT to form the small component. In the archived three samples the
maximum relative disagreement with the independent chart expression
is below 1.0e−9.
