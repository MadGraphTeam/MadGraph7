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


## Independent shower check and fresh hard samples

Use the checked running-coupling inputs above. Repeat the recoil comparison
for c = 0.05 without Δr. The four extra seed sets in the first command
change the showers of the **same** hard events. The second command
decomposes the original high bin using the stable tops in the LHE files.

```sh
B="$D/veto"
python3 -I "$B/recoil_replicas.py" "$R" "$V/checked" "$V/replicas" "$V/out" \
    --generate "$V/build/shower_veto"
python3 -I "$B/hard_repeat.py" "$R" "$V/checked" "$V/out/balance_rates.csv" \
    "$V/out" --original
```

The [prespecified follow-up](../../../../../dev/plans/deltar_hard_repeat.md) uses **independent** hard
samples, grids and shower seeds in a fresh directory. The retry uses the
original rate without a new fit. `--repeat` in [pilot.py](../pilot.py)
adds 1000 to the hard seed and to the ordinary output shower seed.

```sh
FRESH="$A/hard-repeat"
for tag in anglepaired angle05 joint025; do
    python3 -I "$D/pilot.py" "$FRESH/runs" prepare "$tag" --jobs 3 --repeat
    python3 -I "$D/pilot.py" "$FRESH/runs" generate "$tag" --repeat
    python3 -I "$D/pilot.py" "$FRESH/runs" shower "$tag" --repeat --driver ./shower_deltar
done
python3 -I "$B/hard_repeat.py" "$FRESH/runs" "$FRESH/showers" \
    "$V/out/balance_rates.csv" "$FRESH/out" --generate "$V/build/shower_veto"
```

Use the current hook with the `rule`, `mix`, `xi`, `soft_factor` and
`running_factor` fields in the decision ledger. A driver from the earlier
veto-only study cannot run this test. Omit `--generate` for analysis of
existing files. In `retry_replica_bins.csv`
and `hard_repeat_recoil.csv`, `hard` means the ordinary shower before any
retry, `retry` gives the change due to the retry, and `full` gives the sum.
Errors combine the two independent hard samples with their normalization
uncertainties. Each hard event is averaged over its replicas before
constructing the covariance. The rows in `hard_*_tail.csv` give the signed
rate above 150 GeV at the LHE level and then split the ordinary shower
result into H already above that threshold, H from below and S.

### Additional audit of row selection in the two direct samples

This check is separate from the prespecified comparisons. Reproduce the
same hard events with passive observers. Keep the common positive proposal
out of this replay since its row probabilities differ by construction.

```sh
T=tests/validation/deltar
R2="$FRESH/runs"
Q="$FRESH/traces"
mkdir -p "$Q" "$FRESH/audit"
for tag in angle05 joint025; do
    python3 "$T/trace_signs.py" "$R2/top_$tag" "$Q/top_$tag" --jobs 3 --proposals
done
python3 "$T/analyse_signs.py" "$Q" "$R2/observables" "$R2/observables" \
    "$FRESH/audit" --angular-repeat --audit
python3 "$T/analyse_proposals.py" "$R2" "$Q" "$FRESH/audit/proposals.csv" \
    top_angle05 top_joint025
```

The sign audit uses the observed accepted points of each direct sample.
The conditional expectation averages over the choice of row at those
points. The trial integral also includes rejected points. The independent
comparison with the positive proposal uses different hard draws.
These three comparisons have different denominators and uncertainties.
The archive prefixes the tables in `$FRESH/audit` with `hard_repeat_`.

The two `hard_*_efficiency.csv` tables use each proposal twice to keep
the correlation between the reference and each angular setting. For
reference and target negative fractions `a` and `b`, set
`q = (1 - 2a)/(1 - 2b)`. The event saving `1 - q²` applies at equal
inclusive effective count after independent unweighting. If `u` and
`v` are the same-event influences of those fractions, the saving has
influence `4q(u - qv)/(1 - 2b)`. This additional diagnostic uses no fit.

## Check the choice of sign with fixed grids

The [sign calibration plan](../../../../../dev/plans/deltar_fixed_row_check.md)
uses a separate million events. The original and repeat joint025 replays
supply the two earlier seed lists. Only the repeat supplies the phase-space
grids. Use the private replay from the commands above with its instrumented
binaries. Keep the original files intact and give each split a fresh
sibling directory. This example is serial for portability. Independent
splits may run in parallel.

```sh
set -eu
U="$Q/top_joint025/replay/SubProcesses"
O="$A/traces/top_joint025/replay/SubProcesses"
if [ ! -d "$O" ]; then
    mkdir -p "$A/traces"
    python3 "$T/trace_signs.py" "$R/top_joint025" "$A/traces/top_joint025" --jobs 3 --proposals
fi
for seed in 7887 8887 9887 10887 11887; do
    for proposal in "$U"/P*/GF*/sign_proposals.dat; do
        channel=$(dirname "$proposal")
        copy="$(dirname "$channel")/RR${seed}_$(basename "$channel")"
        mkdir "$copy"
        for input in input_app.txt mint_grids grid.MC_integer moffset.dat \
                     FKS_params.dat param_card.dat initial_states_map.dat \
                     configs_and_props_info.dat leshouche_info.dat symfact.dat; do
            cp -L "$channel/$input" "$copy/"
        done
        printf 'r=%s' "$seed" > "$copy/randinit"
        (cd "$copy" && MG7_MINT_AUDIT=1 OMP_NUM_THREADS=1 \
             ../madevent_mintMC <input_app.txt >log.txt 2>&1)
    done
done
OPENBLAS_NUM_THREADS=1 python3 -I "$B/fixed_rows.py" "$U" "$U" "$O" "$FRESH/fixed"
```

[fixed_rows.py](fixed_rows.py) also accepts a separate copy of the
SubProcesses tree as its first argument. It checks the unchanged input
files and initial RANMAR states, verifies the proposal count and accepted
weights against the generator audit, and checks for duplicated events.
For each hit divide the total absolute weight of its negative rows by
the total absolute weight, obtaining `p`. For independent row draws the
conditional variance of the count is the sum of `p(1-p)`. Pool the
observed counts, expected counts and variances before computing a pull.
The per-seed rows are diagnostic. The `all` row excludes the two earlier
runs. The output files are [the splits](../../../../../dev/notes/amcatnlo_deltar/data/fixed_row_channels.csv)
and [the five seeds](../../../../../dev/notes/amcatnlo_deltar/data/fixed_row_seeds.csv).
The primary check uses the signed pull with the planned two-standard-error
threshold. As an additional check, `count_tail` gives the probability
that the number of negatives lies at least as far from the conditional
mean in either direction. It multiplies the Bernoulli generating polynomials
`(1-p) + p z` and sums the relevant coefficients. This includes the
observed count and respects the discreteness of the distribution.
The test is conditional on the accepted points.

## A local alternative to the fitted coefficient

Use the [ordinary sign trace](../../trace_signs.py) on the four direct
samples. Reuse earlier traces only if they came from these same exports.
Replaying `top_anglepaired` needs the unmodified per-channel event files,
weights and audits retained by the bounded proposal.

```sh
for tag in angle05 angle025 joint05 joint025; do
    if [ ! -d "$A/traces/top_$tag" ]; then
        python3 "$D/../trace_signs.py" "$R/top_$tag" "$A/traces/top_$tag" --jobs 3 --proposals
    fi
done
python3 -I "$B/born_share.py" "$R" "$V/born" --jobs 3
python3 -I "$B/local_retry.py" "$R" "$A/traces" "$V/born" "$V/checked" "$V/out"
```

[observe_born.f](observe_born.f) records the type-2 sum for the selected
flavour, with the same normalization as the angular scores. H must
give zero. [born_share.py](born_share.py) checks that the channel events,
audit and the original scores agree with the source. A partial replay
can use `--resume` with the original exports and implementation.

Use the shaped probability multiplied by `min(B,S)/S` for a positive
Born contribution B and a positive signed row S after any transfer.
The multiplier vanishes otherwise. This is a bounded local rule.
It requires access to the type-2 contributions during generation.
The usual LHE sign and normalization cannot supply it.

[local_retry.py](local_retry.py) estimates the mean of this rule on
the proposal by interchanging two independent showers. On each direct
sample, take the checked passive first candidate and its random uniform.
If the rule rejects the first shower, select the already generated,
independent ordinary outcome for that same hard event. This gives one
unweighted output without changing the sign. It tests the distribution
of the single retry using stored showers. The local rule is not wired
to an in-generator retry or an event-file format.
The `local_*` tables distinguish the realized choice from the expectation
over the uniform. Treat all comparisons sharing an event file as correlated.
