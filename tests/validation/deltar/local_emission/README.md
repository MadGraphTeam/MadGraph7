# Local first emission in MC@NLO–Δr

This directory tests `deltar_mode = 3`. The [physics note](../../../../dev/notes/amcatnlo_deltar/amcatnlo_deltar.pdf)
derives the local cancellation and describes the limits of the validation.
The production entry points are [deltar_local.f](../../../../Template/NLO/SubProcesses/deltar_local.f)
and [deltar_first.f90](../../../../Template/NLO/SubProcesses/deltar_first.f90).

At fixed Born configuration and flavour the hard contribution is
Π(T − BK) and the first emission of S gives ΠKA. Their sum is
Π[T + K(A − B)] before MINT takes the absolute value. K is the
generator's emission density, Π its integrated survival and A the
projected weight after subtracting the hard events. A starts with B.
W denotes the combined event, F the explicit real excess, and S0 the
outcome with no resolved emission. The first-emission generator and its
continuation require their own differential validation.

## The 21-process comparison

Sections 56–79b of the physics note document the 32-site calculation.
Use the shared [run-card commands](../../../../dev/notes/amcatnlo_deltar/data/first_mode3.mg7)
and [FKS card](../../../../dev/notes/amcatnlo_deltar/data/first_mode3_fks.dat)
following the [setup guide](../../../../dev/notes/amcatnlo_deltar/README.md).
It uses the shifted (4, 4, 2) lattice, the exact list-label average
and both centred ISR controls, which reduce sampling noise. These runs
also had `MCExplicitKLSum = True` with an earlier law, which changed the
first emission. That law has been removed. Keep the sum off.
Kernel 2 removes the 1.5 R cap on the positive native subtraction.
The separate rate screen remains active. Only the merged W⁺ study
enables `fxfx_delta` and requires the additional IDE 19 version 3 record.
Sections 80–84f combine the three Born multiplicities after the FxFx
veto. Section 81d derives the fraction of accepted events with a
negative sign and the fraction of accepted absolute weight they carry.
See the [merged tables](../../../../dev/notes/amcatnlo_deltar/data/README.md#fxfx)
for the underlying counts, normalisations and spectrum tests.

## Reproduce the early four-site comparison

Use a fresh directory, an installed MG7 toolchain and the sibling
[Pythia 8 branch](https://github.com/ValentinHirschi/pythia8/tree/mcatnlo_deltar).
Run from the MG7 root. Set `PYTHIA8` and `PYTHIA8DATA` to your installation
and its XML data. These commands run the full integration and generate
events locally. Adjust job counts and sample sizes to available resources.

```sh
export MG7_MINT_AUDIT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
T=tests/validation/deltar/local_emission
W="$(pwd)/../comparison"
mkdir -p "$W/runs"
python3 -I "$T/generate.py" "$W/runs/dy_match" dy --mode 0 --folds 2 --events 100000 --seed 7601
python3 -I "$T/generate.py" "$W/runs/dy_anchor" dy --mode 3 --folds 2 --events 100000 --seed 7611
python3 -I "$T/signs.py" "dy_match=$W/runs/dy_match" "dy_anchor=$W/runs/dy_anchor" \
  --reference dy_match --out "$W/measurements/dy"
bash "$T/continuation/run_all.sh" "$W" dy_match dy_anchor -- --event-seeds
python3 -I "$T/spectra.py" "$W" "$W/spectra/dy" dy_match dy_anchor
python3 -I "$T/archive.py" "$W" "$W/data" --name example --spectra dy --signs dy
```

Specify `--mode 0 --standard` to count ordinary MC@NLO events. The
continuation driver above is for Δ and Δr. Use `--folds 1` to disable
folding, or `--folds N` for (N, 2, 1) with N > 1. The order is ξ, y, φ.
The four process labels are `dy`, `higgs`, `top` and `jet`. The Higgs
benchmark uses the heavy-top effective theory. Pass `--model` if needed.
The jet benchmark uses a 30 GeV generation cut. An event-file adjustment
of heavy-parton momenta sometimes changes the reconstructed ordering scale.
Use [the selection replay](continuation/README.md) to verify such samples
before comparing distributions. Rebuild the integration grids for every
changed prescription. The current IDE 18 record has 39 integers including
schema version 11, the folds and the history, lattice, label and ISR options.
Historical grids are still readable for offline analysis. Integrate again
before generating with a new schema.

## What an option changes

The early comparison defaults to kernel 1, with the native MC subtraction and both G
replacements, restricted to a positive hazard bounded by 1.5 times R.
The radiation density uses running coupling and PDF ratios. The hard
difference retains the fixed-order scales. The real complement carries
the same survival as the combined record. Each comparison below changes
a separate aspect of this definition.

| Driver option | Interpretation |
|---|---|
| `--kernel 2` | Remove the upper bound on the positive native subtraction. |
| `--kernel 0` | Use a real-guided profile. This changes the exponent and can populate native dead zones. |
| `--ratio` | Bound the subtraction and the real target relative to one another. |
| `--cut` | Change the technical floor in GeV. Incoming heavy Born legs can raise the effective floor. |
| `--density`, `--screen` | Change the proposal or the bound on the total mark intensity. Choice 1 is positive, 2 permits signed survival and 0 removes the bound. The unbounded diagnostic can have large variance. |
| `--fixed-scales`, `--no-pdf`, `--no-fixed-hard` | Turn off first-step running, freeze only the PDF ratio, or multiply the hard difference by the running factor. |
| `--no-sudakov-remnant` | Leave F undamped and subtract exactly that contribution from the projected weight. |
| `--ordering 1`, `--common-ceiling` | Order in the reconstructed shower evolution variable, or start all active dipoles at the ceiling. |
| `--ordering 2` | Same first emission as 1. Limit the shower restart of the ISR complement to the emitted parton’s beam transverse momentum, subject to the floor. See the [paired test](continuation/README.md#isr-complement-restart). |
| `--ir-profile FILE` | With `--ordering 1` or `2`, take the ISR regularisation and massive-gluon threshold from an initialised Pythia profile. The file hash and scales are recorded with the run. |
| `--pt0`, `--project` | Suppress the ISR hazard by q²/(q² + pT0²) and use the corresponding coupling scale. Return the removed target in F, or project it onto the Born if requested. Projection changes the first-order distribution by a resolution term. |
| `--fsr-ptmin` | With evolution ordering, project a massive Q → Qg branching below the mass-reduced shower threshold. |
| `--isr-cover` | Reduce the angular cutoff of the asymmetric ISR map if the fixed FKS endpoint removes resolved radiation. See the [coverage check](log_limit/README.md#resolved-angular-coverage). |
| `--isr-restore` | Restore the smooth tail on the real configuration using [two survival factors](integrand/README.md#restore-the-smooth-isr-projection-at-the-real-point). Requires positive `--pt0`, survival on F and `--project` off. |
| `--hf-guard` | Omit an ordinary history if the heavy backward parent is below threshold, or the hard Born PDF scale is in the forced region of either incoming leg. Resolved real weight goes to F. |
| `--born-scales` | In the running factor, evaluate the Born coupling powers and spectator luminosities at the Born scales. `--no-pdf` disables the luminosity change. The fixed-scale hard difference is unchanged. |
| `--ordered` | Charge the raw complement to softer and empty outcomes only. Requires survival on F. |
| `--shared` | Use existing independent radiation sites to estimate part of the subtracted integral. Zero disables reuse. |

For an ordered debit at qF, the empty outcome and all outcomes at or below
qF have total weight Π(qF) on each list. Subtracting the raw complement
from those outcomes pays for exactly the credited Π(qF) F. This changes
the higher-order distribution. The strict comparison in the survival
calculation determines which side owns ties.

Shared integration instead keeps the expectation of every record. For a
leg of proposal density g and sharing parameter ρ > 0, form u from the
FKS-subtracted real minus the raw complement before survival. Replace
the fraction g/(g + ρ) of its X integral by a sum of u/(g + ρ) on the
opposite Poisson list, with the same Born deposit. Independence from the
list selecting the emission is essential. The difference has zero mean.
On individual trials the signed closure includes this recorded difference.

## Shower scales at the interface

The [Pythia example](https://github.com/ValentinHirschi/pythia8/blob/mcatnlo_deltar/examples/README-DeltaRProfile.md)
exports the scales of the initialised Simple shower. The following options
select the [13 TeV profile](../../../../dev/notes/amcatnlo_deltar/data/first_profile.txt)
from the repository root.

```sh
--mode 3 --folds 2 --ordering 1 --common-ceiling \
  --ir-profile dev/notes/amcatnlo_deltar/data/first_profile.txt
```

This imports `isr.pT0` and `fsr.pTmin`, checks the beams, radiation and recoil
configuration, masses and forced heavy-flavour bounds, and leaves the
`--project` and `--common-ceiling` switches independent. The profile alone
leaves the PDF and coupling choices unchanged. It supplies no branching
histories. `isr.pTmin` is recorded separately
from the generator resolution floor. Give the same physics settings to the
subsequent shower. A profile is optional. Omission preserves the two zero
scales of the primary benchmark.

## First-step coupling and PDFs

The resolution profile above supplies infrared scales. By default MG7
still evaluates the coupling and PDF evolution. To use the nominal
Simple shower inputs in the first-emission rate, build the export against
the [DeltaREvolution plugin](https://github.com/ValentinHirschi/pythia8/blob/mcatnlo_deltar/include/Pythia8Plugins/DeltaREvolution.h).
The common settings for the independent comparisons are

```sh
export DELTAR_PYTHIA8="$PYTHIA8"
python3 -I "$T/generate.py" "$W/runs/dy_live" dy --mode 3 --folds 2 \
  --kernel 2 --ordering 2 --pt0 2 --common-ceiling --isr-cover \
  --isr-restore --hf-guard --evolution 3 --events 220000 --seed 11600
```

The integer `deltar_evolution` selects the hard inputs (0), shower
coupling (1), shower PDF evolution (2) or both (3). The PDF option
changes the scale dependence on the emitting ISR leg. Both the high
and low ends of each ratio use the shower set. Hard luminosities,
the fixed-order subtraction and the choice of spectator scales stay
independent. The comparison holds `deltar_run_hard` false. A nonzero
choice requires proton beams, running and evolution-pT ordering.
The generator checks the initialized infrared scales and heavy-quark
thresholds before using the interface. The nominal plugin uses PDF set
13 and one-loop running with alpha_s(M_Z) = 0.118. A later change of
the shower card cannot retroactively change a generated emission.
Varying the shower separately is a different experiment.

`deltar_shower_pdf` takes the density ratio of the matched first emission
from the shower. PYTHIA evolves the emitting leg with
f_S(x_R,q)/f_S(x_B,q), where S is its own PDF set, and has no density
factor on the other leg. MC over Born contains instead the ratio of the
hard set H between the real and the Born state, on every incoming leg.

- 0 (default) keeps the ratio of H and evolves it from the hard scales to q.
- 1 replaces it by f_S(x_R,q)/f_S(x_B,q) on the emitting leg.
- 2 also removes f_H(x,mu_R)/f_H(x,mu_B) on the legs that do not emit. The
  density factor of the emission is then that of the shower. In final-state
  radiation both beams are such legs.

R - MC, F, H, the cap at `deltar_ratio` times MC and MC itself keep the
hard set. The changed factor multiplies MC, which is already of order
alpha_s, and every emission is debited by the same Sudakov factor. NLO
accuracy and total rate therefore do not change. At q near the hard scale
the factor is not one but the ratio of the two sets, as in MC@NLO: 1 and 2
give up the common luminosity of first emission and hard process for that
of the shower.

A history without a density of the mother in S, or with a density of H
that is not positive, has no hazard and stays entirely in F. The density of
the daughter has the floor of PYTHIA, x f = 1e-10. The log prints the PDF
set, some values of both sets, and at the end of the job the number and
share of these histories. The setting needs `deltar_evolution` 2 or 3 and
`deltar_run_hard` false. Merging and the history sum are refused.
So far 1 and 2 are checked at fixed points of W production only. Processes
with final-state radiation are not tested yet.

The tests in [continuation](continuation/test_evolution.py) compare the
input snapshot and C interface to Pythia, including a second injected
beam PDF. [The channel replay](integrand/evolution_replay.py) starts
from training grids of a v6 export and rebuilds the integration and
generation for every option. Use the input directory containing the
training channels, before integration overwrites their grids.

```sh
python3 -m pytest -q "$T/continuation/test_evolution.py"
python3 -I "$T/integrand/evolution_replay.py" "$W/runs/dy_native" \
  "$W/training/dy_native/SubProcesses" P0_uux_emep/GF1.0 "$W/replay"
```

An older shower plugin or a build without the optional backend still
supports evolution 0. A request for unavailable shower inputs stops
with a diagnostic. Regenerate the integration grids for a new choice.

## Checks and limitations

* [Sign accounting](SIGNS.md) measures the negative mass before
  unweighting as well as the fraction of negative event records. It
  flags saturation of the MINT bound. A small event count alone cannot
  establish the integrand-level result.
* [Pointwise replay](pointwise/README.md) tests the coefficient of the
  real term, the independent integrations and all output classes.
* [Shower validation](continuation/README.md) checks scales, event
  identity, the class tags, lost events and the signed spectra. The
  [production replay](continuation/production/README.md) also checks the
  one-instance recoil settings.
* [Independent real controls](real_control/README.md) test recoil
  thresholds in a weak-coupling scan. `--level n` changes a private
  export to fixed αs = 0.118 × 2⁻ⁿ. Set the shower to the same fixed
  coupling. The reference table is raised to the power 2⁻ⁿ on its
  positive support. This prescription cannot restore a zero or certify
  the reference kernel. The second-jet test uses anti-kT R = 0.4 and
  |y| < 5 with the same definition on both sides of showering.
* [Weighted Higgs integration](integrand/README.md) checks a hard recoil
  spectrum before the absolute value and repeats the event measurement with
  independent seeds. The [reference response](born_response/COMPARISON.md)
  resolves the first-order hard and shower components of Δ.
* [Logarithmic and finite-scale tests](log_limit/README.md) separate
  the massless singular coefficient from the effect of the rate bound
  with the actual running and PDF evolution. [The table probe](infrared/table.py)
  evaluates the reference interpolation near its lower endpoint.
* [Differential fits](weak_shapes.py) compute simultaneous weak-coupling
  intercepts in disjoint bins above 30, 50, 75 and 100 GeV. See
  [the fit prescription](WEAK_SHAPES.md) for the covariance, lower-bin
  checks and interpretation of the Δ control.
* `spectra.py` saves signed cross sections in pb, including bin
  covariances from fixed-size samples and a common uncertainty in the
  absolute integral. The MINT correction is diagnostic. The archive
  checks input hashes, process settings, sign partitions, integral
  closure and the sum of bins independently for every variable.

These tests use unmerged pure-QCD runs with exact finite virtual terms in
the S integration, summed virtual helicities, explicit FKS summation,
fixed-flow MC subtraction, no Born spreading and nominal weights only.
The generation script records the exact commands and settings beside each
export. Preserve these files and all per-channel audit files.

## Fixed-coupling tests after restoring the real coefficient

In an independent series use `--level K` with `--mode 3 --folds 2
--kernel 2 --ordering 2 --common-ceiling --pt0 2 --isr-cover
--isr-restore --hf-guard`. Choose different generation and shower
seeds at each level and keep the fixed-order cuts. The level fixes
all coupling powers and disables scale evolution in the hazard.
Use the same fixed coupling in the shower. After running `spectra.py`,
`signs.py` and `archive.py`, run both `weak_limit.py` and `weak_shapes.py`
with `--prescription restored`, the archive name and the independent
real controls. The default `--prescription benchmark` retains the
page-one settings. The two configurations cannot enter the same fit.
For the restored scan the archive cross-checks the generator settings
against RunMaterial from the sign audit. The original benchmark archives
can omit the switches introduced after they were produced.
