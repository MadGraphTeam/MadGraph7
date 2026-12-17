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
