# First-order recoil in the reference shower

At fixed recoil above the cut the coefficient tested for MC@NLO–Δ is
H₁ + B K, with the hard difference on the positive support of the
reference Sudakov. A separate run measures the integrated real matrix
element R for comparison with Δr. Inferring M by subtracting a noisy
accepted H count from R can distort both the normalization and the
covariance of the test.

## Independent inputs

* [Hard coefficient](../hard_limit/README.md). Integrate R, M and
  H₁ in a private level-4 export, strip λ to the power b+1 and split
  H into supported and zero-support pieces. M includes the G-weighted
  terms. For the Born-scale diagnostic M_B, change only the PDF scale
  to max(2 GeV, H_T(B)/2) at the original fractions and flavours.
  This is a probe, separate from the production scale choice.
* [Shower coefficient](README.md). Use 400,000 true LO Born events per
  process. Record each candidate branching and veto it, restoring
  the shower's recoil bookkeeping. Average the starting-scale acceptance
  of each candidate over the damping variate. The default integral uses
  four Legendre moments of the owner distribution at λ = 1/256. Repeat
  with uniform starts and compare with the actual S events at that
  coupling. `p13` denotes the production shower set and `p15` the
  matrix-element set. `fz` freezes the shower PDFs at the Born
  factorization scale.
* [Real controls](../real_control/README.md). Use the fixed-coupling
  coefficients with the same subprocess support. Higgs uses the
  [exported channel set](../real_control/higgs/RESULTS.md). The fitted
  spectra and the real-only generator are independent of the two
  probes above.

Each threshold has units of GeV. All coefficients are pb after
division by λ to the power b+1, with b = 0 for Drell–Yan and 2 for
Higgs and top pairs. The scan holds PDF tables fixed. Changing the
PDF set, evolution scale or start law can therefore change the
intercept. In particular, a surviving intercept cannot be assigned
to a higher perturbative order on the basis of rate conservation.

## Use the archived moments

Run at the workspace root with `env.sh` sourced, `OPENBLAS_NUM_THREADS=1`
and `O` set to an empty scratch directory.

```sh
V=MadGraph7/tests/validation/deltar/local_emission
B=$V/born_response
D=MadGraph7/dev/notes/amcatnlo_deltar/data
mkdir -p "$O"
python3 -I "$B/reference_limit.py" "$D/first_response_moments.csv" \
  "$D" "$O" dy higgs top
python3 -m pytest -q "$B" "$V/hard_limit"
```

`first_response_cuts.csv` compares the eight cumulative thresholds.
`first_response_bins.csv` and `first_response_tests.csv` compare disjoint
bins to the fitted weak-coupling limits, including their covariance.
The code uses differences of cumulative rates to form the prediction
and transforms the covariance with the same linear map. Tests sharing
levels, thresholds or datasets are correlated.

## Regenerate the moments

The large inputs live below `W=local_radiation` in this workspace.
Follow the two probe instructions above for Drell–Yan and top. Use
the step-1 block lists A1–A4 and E1–E4 in `$W/hard_limit/{dy,top}`
and the raw recorded events in `$W/born_response/out`. For Higgs use
the same parameter card as the level-4 Δ run. Launch the following
only in a fresh work directory.

```sh
H=$W/heft_response
mkdir -p "$H"
python3 -I "$B/build.py" --out "$H/cmd"
for kind in hard born delta8; do
  python3 -I "$B/higgs/prepare.py" "$W/runs/higgs_d4f" "$H" "$kind"
  bash "$B/higgs/campaign.sh" "$H" "$kind"
done
for p in dy higgs top; do
  python3 -I "$B/measure.py" "$W" "$O" "$p"
done
{ head -1 "$O/dy.csv"
  for p in dy higgs top; do tail -n +2 "$O/$p.csv"; done
} > "$O/first_response_moments.csv"
python3 -I "$B/reference_limit.py" "$O/first_response_moments.csv" \
  "$D" "$O" dy higgs top
```

For Higgs, the hard probe reads the transverse momentum of the single
boson. Summing the two final momenta in H + parton would give zero.
Each process drops two adaptation iterations. The top and Drell–Yan
integrals use four seeds with six retained blocks each. Higgs uses
two seeds with seven each. Block scatter sets the cross-cut covariance,
with additional diagonal variance wherever internal integration errors
require it. Born events, including all vetoed emissions from one
event, are independent clusters. The fit of the starting-scale law
and the common LO normalization also enter the uncertainty.

## Infrared control

```sh
bash "$B/regulator.sh" build
bash "$B/regulator.sh" dy higgs top
python3 -I "$B/regulator.py" "$W" "$O" dy higgs top
```

For uniform starts, set 15 and frozen PDFs, change the ISR damping
scale from 2 to 0.5 GeV. At fixed coupling the predicted ISR rate ratio
is (t² + 4)/(t² + 0.25). Average three direct repeat showers per
Born event and form the paired residual before estimating its error.
The last column group removes the remaining damping by weighting the
0.5 GeV recorder. This extrapolation leaves the shower's kinematic
limits and infrared cutoff in place. It is a test of the hard
coefficient above 10 GeV, independent of the low-recoil Sudakov plot.

## Isolating the G interpolation

For this diagnostic, keep the Born scale for both luminosities, uniform
starts and the matched PDF set. The independent shower rate uses the
three low-damping repeats extrapolated to zero as above. Compare with
a separate integral of the MC counterterm at the Born PDF scale, with
the G interpolation switched off. The diagnostic changes no sign
benchmark or production shower. For the archived joint test use

```sh
python3 -I "$B/no_g.py" "$D" "$O" dy higgs top
```

To regenerate, prepare private exports as for the hard probe under
`$W/common_scale/{dy,higgs,top}`. Use the same level-4 grids and
the probe that also writes the Born-scale PDF terms. Start with fresh
run tags. For independent top statistics use the original three seeds
and nine further seeds. The extension script expects the default
`W=local_radiation` under the workspace root.

```sh
(
  export HL_GSOFT="-1 -0.1" MG7_MINT_AUDIT=0
  for row in dy:61200 top:62200 higgs:63200
  do
    for i in 1 2 3
    do
      nice -n 18 bash "$V/hard_limit/campaign.sh" "$W/common_scale/${row%:*}" \
        "ng$i" "$(( ${row#*:} + 20*i ))" 60000 8 one 1
    done
  done
)
bash "$B/extend_g.sh"
python3 -I "$B/no_g.py" "$D" "$O" dy higgs top --work "$W"
```

Each channel uses six measured iterations after two warm-up iterations.
The checks cover input seeds, active channels, coupling order, G terms
and closure of the retained MC term. The three shower replicas are
averaged within each Born event before forming covariance matrices.
The common LO normalization error enters as a rank-one covariance.
Tests use absolute rates in pb so the tree denominator and its error
do not enter the null test. All eight cumulative cuts use their full
covariance. Two Higgs thresholds have exactly vanishing support for
both terms and add no degrees of freedom. The tests starting at 20
or 30 GeV reuse data from the first test.

`first_response_nog_moments.csv` holds the two independent coefficient
measurements. `first_response_nog_split.csv` records the two disjoint
top runs for a separate consistency test. The other files ending in
`nog.csv` and `nog_tests.csv` give the gaps as percentages of the real
and the joint tests. The change in the counterterm shares the same
shower measurement in both gaps, so no shower error enters that change.
