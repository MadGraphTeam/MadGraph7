# Stable-top first-emission and single-retry checks

This directory contains validation code only. It builds a private executable
from [the validation driver](../../shower.cc) and uses Pythia 8.318. It
does not instrument the installed library, export a process or define a new
run-card setting. Run on stable top pairs with the inputs below. The
analytical colour weights in [angular_veto.h](angular_veto.h) are specific
to these Born channels.

## Reproduction

Start from the MG7 root with `PYTHIA8`, Python, NumPy and the compilers
set as in [the main guide](../../README.md). Build the ordinary
[shower_deltar driver](../../README_shower.md#build). Follow the
[hard-event recipe](../README.md) first, including the nominal showers.
The running-coupling directory `R` must contain `top_anglepaired` (400k)
and `top_{angle025,angle05,joint025,joint05}` (200k each), with their
`observables` files. `W` contains the seven separate `top_angleweak*`
samples (100k each). Use a fresh scratch directory for `V`.

```sh
D=tests/validation/deltar/soft_response
V="$A/veto"
export OPENBLAS_NUM_THREADS=1
python3 -I "$D/veto/run_study.py" "$R" "$V" --driver ./shower_deltar --stage physical
python3 -I "$D/veto/run_study.py" "$R" "$V" --stage weak --weak "$W" --repeats "$A/repeated"
```

The second command assumes the [additional marks](../README.md#additional-auxiliary-trials)
are already available. Omit `--repeats` to run only with the original
single trial. Either command accepts `--analyse-only` to regenerate
the tables in `$V/out` from completed `showers` and `checked` directories.
The two stages can also run in sequence in one command with `--driver`
and `--weak`. Calibration precedes the independent showers. A fresh
run refuses pre-existing shower outputs. Each shower writes its log,
settings and CSV. All except the ordinary baseline also write the
first-branch ledger `*.veto.csv`. Store these large files outside Git.

The implementation developed in stages. The original physical and weak
continuations used the first 18 ledger fields. The recoil controls and
single retry added decision, recoil and attempt counters. The last
version can record the soft and coupling factors. The analysis of each
stage reads the required fields by name. Cross-checks compare the
full ordinary output against a passive hook and the literal forced
continuation against the original implementation.

## What changes on a branch

The hook acts only on the first competing emission of the hard S system.
It waits for a branch of system zero while the hard system still has its
two tops. A quark wins the competition without a veto. H and no-emission
events keep their ordinary outcome. A gluon gives the probability
`p = 1 − F` from the angular model, using the pre-branch momenta, the
gluon direction in that Born frame and the leading-flow average.
Here `c = 0` disables the change. The probability is the positive part
of the angular excess times the infrared profile and radiator.
Switches below are environment variables of the **private driver**.

* `MG7_ANGULAR_C` sets c. `MG7_ANGULAR_SPLIT=1` forces the first decision
  to reject when p is positive. Both modes draw from the same separate
  random stream, so all later decisions can be coupled. Use
  `--event-seeds`. Every hard event is one statistical unit.
* `MG7_ANGULAR_POLICY=continue` requests an ordinary user veto and
  continues downwards. In the 8.318 global-recoil mode 2 this can spend
  the global-recoil proposal. `global` adjusts Pythia's private counter 40
  at each rejected emission and restores its original value at the end.
  This is a sensitivity test for this version only. Some subsequent FSR
  proposals can still use local recoil. Neither option defines an ideal
  Sudakov thinning algorithm.
* `restart` decides at the first accepted step. On rejection it retries
  the parton level of this hard event once, without a further veto.
  `MG7_ANGULAR_RATE` is a constant multiplier r between zero and one.
  The hook checks the number of hard records, retry status, steps,
  first decision, parton attempts and the rejection counter. The Pythia
  driver locks the same settings as the control, including stable tops.
  No event is killed. Every shower keeps its input LHE weight and sign.
* `MG7_ANGULAR_SHAPE=soft_running` is a running-coupling restart control.
  Multiply p by the soft interpolation g and by the LHE coupling
  `AQCDUP` divided by a five-flavour one-loop coupling at the first
  evolution scale, clipped at one. Use ξ = 2 E_g / √ŝ in the real CM.
  g vanishes for ξ ≤ 0.01, is one for ξ ≥ 0.1 and is
  `t²/[t²+(1−t)²]` in between, t = 10 ξ. This reproduces the benchmark
  soft interpolation and approximates the coupling change. It does not
  reconstruct the shower density, its PDFs or the whole native map.
* The fixed-coupling binary uses `MG7_JOINT_ALPHA` and verifies the
  shower settings. It tests the raw prescription only.

## Estimators and evidence

The proposal contains positive events with a sidecar of signed scores.
Multiply its normalization by each desired score exactly once. Compare
with genuinely unweighted samples using the same hard prescription.
Fractional bin shifts are signed cross-section differences divided by
the relevant signed bin. The denominators of sign fractions are absolute.
The common proposal itself is not a sample for detector simulation.

1. [analyse_veto.py](analyse_veto.py) combines the ordinary and forced
   showers with weights 1−p and p. It checks the stochastic continuation
   with the same seeds, unchanged rows including H, and independent
   unweighted input. See `veto_{bins,counters,checks}.csv`.
2. [compare_recoil.py](compare_recoil.py) separates the three continuations
   using the first decision and tests the forced retry against another
   shower of the same input. See `recoil_{bins,counters,retry_checks}.csv`.
3. [restart.py](restart.py) uses two independent ordinary showers. Given
   an S hard point and observable O, the retry changes its mean by
   `r E[(p₁−p₂)(O₂−O₁)]/2`. The new conditional probability measure is
   `[1 + r(Ep − p)] dG` for the original shower measure G. This is positive
   and normalized for the selected range of r. No within-bin fitting
   takes place. The signed increase of H divided by the signed S integral
   weighted by p determines r. Here H is measured against the native
   hard sample **without** Δr. In the combined case this includes Δr's
   own H increment. See `restart_{rates,bins,counters,checks}.csv`.
4. [balance.py](balance.py) measures the change **at the same Δr setting**.
   `same_raw` uses p, `same` uses both shape factors, `combined` also
   includes the Δr increment. The last choice caps the coefficient at
   one and omits propagated fit errors at the cap. `versus_same` uses the
   same transfer as the angular prediction and `total` uses native Δ.
   `*_fit` includes the calibration covariance. Independent showers use
   the same fixed r for prediction and measurement. The `retry_only`
   tests in `balance_checks.csv` compare the change against a passive
   shower with **the same seed** in each direct run. `full` compares
   the entire resulting histogram. See also `balance_{rates,bins,counters}.csv`.
5. [weak_veto.py](weak_veto.py) keeps the running-pilot raw coefficients
   fixed in the seven-level scan. `veto_weak_{values,fits,counters}.csv`
   use the single mark. `veto_weak_repeat_*` use the independently
   averaged transfer scores at levels 4–8 on the identical events.
   The signed resolved shifts use the inclusive native signed rate as
   denominator. Both shower draws enter the retry estimates. The forced
   continuation uses the original shower only.

A fresh retry changes shapes starting one perturbative order beyond NLO
at fixed positive c in this single-scale test. It preserves every hard
sign. A good integrated balance cannot establish binwise compensation,
and the first-emission counterterm and the shower differ in support,
azimuth, kinematics and coupling. This is a feasibility study. No
process-independent precision or logarithmic improvement follows.
