# Signed differential checks of the resolved first emission

The published data in `dev/notes/amcatnlo_deltar/data` come from full unweighted
event files. The observables use the **absolute signed cross section** in pb.
Agreement of inclusive rates alone does not test the distribution of radiation.
The checks below distinguish recoil of the whole Born system, hard-system
kinematics, migration at the generation cut and subsequent jets.

## Recreate the figures

From the root of MadGraph7, use a Python environment with NumPy and
Matplotlib and the fonts used in the Typst note.

```sh
cd dev/notes/amcatnlo_deltar
python3 first_shapes.py
typst compile amcatnlo_deltar.typ
```

The figures read the archived CSVs directly. The full samples, grids and
trial streams are external. For a fresh campaign, follow the generation
and continuation instructions in this directory and `continuation/README.md`.
Keep the channel files, MINT audit logs and the exact input and output of
each shower. Use the ordinary MC@NLO shower for the plain sample and the
matched settings for Δ and Δr. Match seeds within a replay and use independent
seeds across samples. The nominal analysis uses QCD parton showers without
hadronization, MPI or particle decays.

## Repeat the measurement from the event files

The commands below run in `tests/validation/deltar/local_emission`. Set
`WORK` to the campaign root with `runs/<tag>` and `observables/<tag>.*`.
Set `DATA` to a fresh output directory and `DRIVER` to the executable built
from `../shower.cc` as in `../README_shower.md`. The exact report contains
the original shower options including the seed. To replay a sample the
executable must also support `--jet-details`. That optional flag adds jet
measurements without changing shower generation.

```sh
NOTE=../../../../dev/notes/amcatnlo_deltar
DY="dy_match dy_anchor dy_nlo dy_base dy_dr"
H="higgs_match higgs_anchor higgs_standard higgs_base higgs_dr"
T="top_match top_anchor top_standard top_base top_dr"
J="jet_match jet_anchor jet_nlo jet_base jet_dr"
JETS="$WORK/jet_details"
python3 -I continuation/jet_details.py "$WORK" $DY $H $T $J \
  jet_ref20 jet_cut20 jet_lo jet_hi --out "$JETS" --driver "$DRIVER"
python3 -I distributions.py "$WORK" "$DATA" --jets "$JETS" --all-jets \
  --benchmarks "$NOTE/data/first_benchmarks.csv" \
  --group $DY --group $H --group $T --group $J
python3 -I distributions.py "$WORK" "$DATA" --jets "$JETS" \
  --prefix first_lower --group jet_ref20 jet_cut20
python3 -I distributions.py "$WORK" "$DATA" --jets "$JETS" \
  --prefix first_start --group dy_match dy_lo dy_hi \
  --group higgs_match higgs_lo higgs_hi --group top_match top_lo top_hi \
  --group jet_match jet_lo jet_hi
```

The first tag of each group is the reference. The main commands above
require the original samples or an updated `first_benchmarks.csv` from
`benchmark_signs.py`. Matching the digest, number of events and number of
negative events protects the link to the first page. For a new study with
different tags, omit `--benchmarks` and explicitly identify the input cards.
The `_match` and `_anchor` samples use 2 × 2 × 1 folding, `_base` and `_dr`
use 1 × 1 × 1. The `_lo` and `_hi` samples regenerate the entire folded Δ
calculation with `shower_scale_factor` 0.5 and 2. The two 20 GeV samples
lower the jet generation cut only. The default comparison uses 30 GeV.

A replay fails on a different original observable, radiation audit, trial
status or event order. Every added column has an independent kinematic
consistency check where possible. A missing object remains missing. With
`--jets` alone only DY + jet requires a replay, and `--all-jets` extends
that requirement to all processes. Store each replay separately from its
baseline. The CSVs and shower reports record the file hashes used.

## Selections, normalization and statistics

* Cluster anti-kT jets with R = 0.4, pT ≥ 10 GeV and |y| < 5 from the
  shower partons. The third jet and the scalar jet pT sum refer to that
  selection. Additional multiplicities use strict 20, 30, 50 and 100 GeV
  thresholds. Dilepton-plus-jet recoil and azimuth require pT1 > 30 GeV.
  The unconditioned leading- and subleading-jet spectra have no such cut.
* `born_pt` means recoil of the dilepton, Higgs or top pair. For DY + jet
  it means the vector sum of the dilepton and leading jet after the
  analysis selection. The equal-log bins have edges 0.25 × 2^(i/3) GeV
  for i = 0 through 33. The underflow includes zero recoil. The last bin
  of every histogram includes overflow. A separate bin starting at −1
  collects missing objects and failed selections for nonnegative variables.
  For the signed Collins–Soper cosine, −1 is a physical edge.
* `*_bins.csv` stores integrals over each interval. Use the full number N of
  generated events for every view. For a vector of bin indicators b, the
  score is y = sign × J × b with J the MINT absolute integral. The mean is
  the prediction. Its covariance is the sample covariance divided by N,
  plus the outer product of the mean times (δJ/J)². This retains the
  negative covariance between disjoint bins at fixed N. A class or sign
  projection in `*_signs.csv` uses the same denominator. The displayed
  logarithmic or linear densities divide an integral by its bin width.
* `mint_change_pb` estimates the additional signed rate obtained by weighting
  accepted events by max(1, trial/bound), normalized to unit mean within
  their generation stratum. The error accounts for the random denominator.
  This is a sensitivity test at fixed stratum sizes with the recorded trials.
  It cannot recover missing support or quantify unseen extremes.
* `*_tests.csv` compares the raw signed bin vectors with the sum of the
  independent sample covariance matrices. It includes overflow and
  excludes the missing-object bin. The inverse uses the measured rank.
  Sparse tails and overlapping projections limit a literal interpretation
  as independent chi-square tests. Keep `n` and `neg` with each bin.
* `*_extra.csv` uses n jets beyond the Born multiplicity. For DY + jet
  require pT1 > 30 GeV and subtract one from the threshold count with
  a floor at zero. For other processes count all selected jets. The
  score for X is max(n−1,0) times the signed event weight. This retains
  the correlation between the inclusive count and the event indicator
  for at least one jet. At fixed cuts X first needs two emissions.

## Coupling scan and paired shower tests

Using the same archived `first_weak_inputs.csv` and `first_weak_summary.csv`
as in `WEAK_SHAPES.md`, run

```sh
python3 -I weak_extra.py "$WORK" "$DATA"
python3 -I continuation/handoff.py "$WORK" identity dy_anchor \
  --out "$WORK/handoff" --driver "$DRIVER"
python3 -I continuation/handoff.py "$WORK" lines top_anchor jet_anchor \
  --out "$WORK/handoff" --driver "$DRIVER"
python3 -I continuation/handoff.py "$WORK" recoil dy_match higgs_match \
  --out "$WORK/handoff" --driver "$DRIVER"
```

`weak_extra.py` compares X and the probability-weighted cross section for at
least one extra jet above 10 GeV. It checks the input LHE coupling,
shower and jet configuration, sample hashes and event accounting. It divides
by λ^(b+1) and fits a free intercept at λ = 0. Each level must have at
least 25 nonzero scores and the fit must retain at least one residual
degree of freedom. For Δr minus Δ only common levels enter. A nonzero
intercept for X would contradict the proposed order. A zero intercept
does not fix the next coefficient or establish logarithmic accuracy.

`handoff.py` reuses both the original hard events and event seeds.
The identity control checks reproducibility. The lines test removes
additional directed scale restrictions on radiative Δr events and the
recoil test disables global recoil for reference H events. A separate
`beam` test on evolution-ordered Δr samples limits the ISR starting
scale to the beam transverse momentum with the matching floor. These
interventions modify the continuation of fixed records. Their paired
differences do not measure changes in the probability of producing those
records.
