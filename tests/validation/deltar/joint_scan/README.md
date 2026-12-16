# Test the coupling dependence of the guarded transfer

These programs are validation tools. Use a fresh directory outside the
repository. The generated samples have deliberately deformed couplings and
serve only to test the power counting. Do not use them for physics analyses.

## Regenerate all three stages

From the MadGraph7 root set `PYTHIA8` and `DELTAR_PYTHIA8` to the same built
installation and `PYTHIA8DATA` to its `share/Pythia8/xmldoc`. Use the setup
and compiler prerequisites in [the main guide](../README.md). In these examples
`W` and `T` are absolute paths. The scripts edit only fresh exported sources
and build a dedicated output-shower executable.

```sh
set -e
export MG7_MINT_AUDIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="$PWD/../coupling-validation"
T="$PWD/tests/validation/deltar/joint_scan"
python3 "$T/generate.py" "$W" build
for k in 0 1 2 3 4 5 6
do
    for step in prepare generate shower
    do
        python3 "$T/generate.py" "$W" "$step" "$k" --jobs 3
    done
done
python3 "$T/response.py" "$W" "$W/results"
```

Each level has its own process export, integration grids, hard events,
marks and output shower. The samples use stable top production in
`sources.confirmation_cases('top')[0]`, with seeds 5750 to 5756,
100,000 events, eight auxiliary trials, ordinary folding `2 2 1`, the
explicit sum over histories, grouping of identical H rows, summed virtual
helicities and the full virtual contribution in S. Born spreading is off.
Mode 1 computes the symmetric, guarded transfer. The output shower acts
on the original events. With zero ceiling the transferred prediction is
obtained by multiplying each signed weight by its recorded `DR1` fraction.

At level `k`, λ = 2⁻ᵏ. The test uses the internal hard PDF and replaces
the coupling from `ALPHAS_FROM_GRIDS` by 0.118 λ. Both Pythia instances
use fixed coupling of that value for ISR and FSR. `force` permits values
below Pythia's usual range for this test. The code checks the values
after initialization, the generation logs and every AQCDUP. The PDF set
and its evolution remain fixed. Between zero and one, the tabulated
no-emission weight Δ is replaced by Δ^λ at `compute_delta`. Its endpoints
remain unchanged. This preserves the shape of a precomputed exponent
obtained with a running coupling. Even λ = 1 differs from production.

## What the tables measure

* `joint_samples.csv` includes the signed integral I, the integral of
  the absolute weight J, the negative fraction and its predicted decrease,
  numbers of touched events, retries, observed bound excesses and numerical
  rejections. `reduced_I` removes the λ² Born power.
* In `joint_response.csv`, `moved` is the decrease in J divided by J.
  `moved_signed_norm` divides the same decrease by I. Both count the two
  sides of each pair. `signed` tests the inclusive rate change relative to I.
* A veto row gives the change in the signed pass rate divided by I. Use
  minus the change in the resolved complement to reduce noise, since the
  true inclusive change is zero. `direct` estimates the pass-rate change
  without imposing the identity. Their difference is the inclusive change
  on each sample. `h_part` and `s_part` are the two contributions to the
  complementary estimator. `positive` and `negative` count nonzero terms
  by the sign of that estimator, not the sign of an arbitrary output event.
  `effective_abs` is (Σ|x|)²/Σx² for those terms. Low effective counts or
  one term dominating the absolute sum warn of unstable Gaussian errors.
* `bound_share` divides the signed change by half the absolute weight
  removed, the one-sided bound for an acceptance between zero and one.
  Finite sample ratios can exceed one because only one member of a
  possible pair is written. `estimated_clip_change` is a sensitivity test
  that upweights observed bound exceedances within a channel and stream
  while holding their total counts fixed. It cannot detect unsampled tails.
* Errors use one independent hard event as the unit and retain covariance
  between numerator and denominator. They condition on each run's grids.
  `joint_fits.csv` gives the straight-line fit to I/λ² and the power fits
  specified in [criteria.md](criteria.md). `compatible` flags the complete
  diagnostic there. A zero is not by itself evidence of an NLO error.
  The fixed cuts on recoil and leading jet use the same events.
* `moving` compares recoil with (m_tt/2) exp(−0.5/√λ) event by event.
  It deliberately uses the raw relative response and that response divided
  by √λ. This trajectory has a short perturbative range and a weak Sudakov
  exponent. It cannot certify the logarithmic accuracy of the production
  matching. It does test whether the response grows close to the bound.

## Independent fixed-cut follow-up

After the seven points above, use three independent runs with more events
and 64 trial emissions, including an overlap point at 1/64. λ = 1/128 and
1/256 would put the moving veto below the trial floor. The new set uses
only the fixed cuts and keeps the original results separate.

```sh
for k in 6 7 8
do
    for step in prepare generate shower
    do
        python3 "$T/generate.py" "$W" "$step" "$k" --jobs 3 \
            --extension --events 200000 --trials 64
    done
done
python3 "$T/response.py" "$W" "$W/results" --extension --events 200000 --trials 64
```

This produces `fixed_{samples,response,fits}.csv`, with a new fit window
and seeds 5856 to 5858. Changing the number of averaged marks changes
their variance. The linear transfer at zero ceiling has the same mean
for any number of independent marks, up to a possible row retry.

## Keep the hard events fixed and vary both showers

This separate test requires a completed `top_symminspect` control and the
[weak response replay](../weak_response/README.md) of that same sample.
Set `P` to its campaign directory and `A` to the output of `weak_response/run.sh`,
the directory containing `trace/` and `marks/`. Use the fixed-coupling
driver built above. The conditional analysis needs no regenerated hard
events.

```sh
python3 "$T/conditional.py" "$P/observables/top_symminspect.lhe" "$A" \
    "$W/repeated" "$W/results/joint_conditional.csv" --driver "$W/shower_fixed" --jobs 3
```

Omit `--driver` to analyse existing outputs. Eight common output seeds
610001 through 610008 are used at the nine fixed shower couplings
λ = 1 through 1/256. The original marks, LHE identities, event order,
S/H labels, shower settings and weights are checked. Multiply each marked
weight by λ to insert one explicit hard power. The original allocation,
Δ, signs and hard distributions are frozen. Compare the recoil to fixed
10 and 30 GeV cuts and to Q exp(−c/√λ) for Q = 200 or 400 GeV. Cuts below
8 GeV are omitted to reduce sensitivity to the fixed shower regulator.

For this experiment `delta_pb` is measured directly on passing events,
and `bound_pb` is the one-sided magnitude. `s_pass` counts the fraction
of S events passing. The local powers use adjacent couplings and include
the common-event covariance. Missing powers indicate no previous value
or a sign change. The λ inserted by hand makes this a test of the
conditional shower response only.
