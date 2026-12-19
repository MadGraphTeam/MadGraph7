# Fixed-order validation protocol, 17–18 December 2026

Compare MadGraph7 default branch `main` at `744a4a88587d482a9c4903c0ed6fc6be9279a6f1`
with `deterministic-fo-refinement` at `da55d5d1440efa98d349039abe3de55ecf09711e`.
The two histories diverge from `e85aedf464`. This is a comparison with the
default branch at the start of the study, so a change cannot automatically be attributed to
any particular commit.

## Execution

Export both revisions to separate temporary directories using `git archive`.
Share the installed LHAPDF and reduction libraries. Compile independent
process trees. Use one process at a time and run the two executables
sequentially. Alternate their order across the primary seeds. The follow-up
runs use the same ordering function, which reverses every 37 seed numbers.
Set BLAS and OpenMP threads
to one. Use the six physical cores of the i7-8700K by default. Allow fewer
workers for controls. Stop the study around 07:00 CET on 18 December.
Wall time limits the number of complete run requests launched. All the
points, accuracy settings and seeds in a request are fixed before it starts.
A timeout or failure is recorded separately and supplies no estimate.
If a complete batch can be recovered, document the checks and preserve
the initial failure. Never reduce a partially completed set of jobs.
Retain runs that miss the precision goal, have large tails or disagree.

The initial pass requests the rows below, in order, until the deadline.
The per-process allowances in `matrix.json` leave time to test more than
one expensive process. Later blocks extend the sample with fresh seeds.

| Label | pp final state | Corrections | Target relative error | Seeds requested at off, 0.02, 0.50 |
| --- | --- | --- | ---: | --- |
| wp_qcd | W⁺ | QCD | 0.30% | 12, 8, 6 |
| dy_qcd | e⁺ e⁻ | QCD | 0.50% | 10, 8, 6 |
| cc_ew | e⁺ νₑ | EW | 0.90% | 6, 4, 3 |
| dy_ew | e⁺ e⁻ | EW | 1.20% | 6, 4, 3 |
| cc_joint | e⁺ νₑ | QCD + EW | 0.90% | 5, 4, 3 |
| tt_qcd | t t̄ | QCD | 0.90% | 8, 6, 4 |
| ww_qcd | W⁺ W⁻ | QCD, 4F | 1.20% | 5, 4, 3 |
| wj_qcd | W⁺ j | QCD | 1.50% | 6, 5, 4 |
| wbb_qcd | W⁺ b b̄ | QCD, 4F | 1.80% | 6, 10, 8 and 6 at 0.01 |
| tj_qcd | t j, excluding s-channel W | QCD | 1.80% | 5, 4, 3 |
| zj_qcd | e⁺ e⁻ j | QCD | 2.20% | 4, 4, 3 |
| ttw_qcd | t t̄ W⁺ | QCD | 2.50% | 4, 4, 3 |
| tt_joint | t t̄ | QCD + EW | 2.20% | 3, 3, 2 |
| ttj_qcd | t t̄ j | QCD | 3.50% | 3, 3, 2 |
| wjj_qcd | W⁺ j j | QCD | 3.50% | 3, 3, 2 |

Use 6.5 TeV per beam. LHAPDF IDs 331700, 334700 and 335900 select the
five-flavour, four-flavour and photon-inclusive NNPDF40 NLO sets, respectively.
EW requests use the loop_qcd_qed_sm model and include incoming photons.
Use charged-lepton cuts of 25 GeV and |η| < 2.5, with a 66 GeV lower
dilepton mass cut for neutral currents. Recombine collinear photons into
leptons within ΔR = 0.1 in the EW channels. For explicit jets use anti-kT,
R = 0.4, pT > 30 GeV and |η| < 4.5. Start Wbb from copies of the saved
pp_wbb cards. Every run stores its effective inputs, including the seed,
from the event banner. The cards and logs are authoritative for each run.

## Checks

1. **Production.** Request the same target precision, inputs and worker count
   from the two schedulers. Use seeds 4011 + 37i and reuse them across
   separation choices. Disable the separation of real channels with x0 = −1.
   The real contribution remains included. A different
   x0 requires a new compilation. Start every run from fresh integration grids.
2. **Reproducibility.** Repeat the initial seed at identical settings and
   compare byte digests of the step tables, summary and HwU file. Compare the
   full-precision integral, error and the nine scale entries separately.
   Compare different worker counts statistically. No byte equality is
   expected when the core count changes.
3. **Manual integration.** Request three setup iterations of 2,000 points
   and four adaptive iterations of 6,000 per group, with seeds starting
   at 4751. Record realized draws since hypercube rounding can change them.
   Check the central scale entry against the integral for every run. Compare
   independent job-weighted sums from the final checkpoint to the result
   tables, including all split jobs and any groups carried over from an
   earlier step. Compare the HwU total and the sums of both distributions.
4. **Exceptional points.** Keep counts for rotation checks, rescues, excluded
   draws, divergent replays, exceptional loop evaluations and the largest
   reported variance share. On selected processes compare the same manual
   request with rotations off, diagnostic, selective and exhaustive. Compare
   diagnostic to off for random-stream perturbations, and exhaustive to
   selective for missed changes. A different summary is expected between
   modes because it includes counters. A failing rotation test indicates
   numerical sensitivity. A passing test cannot detect rotation-invariant errors.
5. **Distributions.** Use identical analysis code for the total, Born rate,
   transverse momentum in 25 GeV bins and absolute rapidity in half units.
   The final bin includes overflow. Measure W⁺ when present, otherwise the
   top for top processes or the lepton system including a neutrino for
   charged-current decays. Include dressed photons in that system.
6. **Statistical comparison.** Within each configuration compute the
   unweighted mean over completed matched seeds. Estimate the error on a
   mean difference from the sample standard deviation of within-seed
   differences divided by √n. Use the same rule across x0 on intersecting
   seeds. Equal seeds can induce correlations. A single-run difference
   divided by the quadrature error is a screening statistic only. Report
   the sample scatter divided by the RMS quoted integration error (R),
   alongside leave-one-out residuals. The residual denominator combines
   that seed's error and the propagated error of the other seeds' mean.
   A small sample cannot establish coverage. Interpret excursions in light of
   all the processes, scale weights and bins tested. Exclude repeats and
   special controls from the primary averages.
7. **Efficiency.** Compare actual draws, jobs, phase counts, summed
   integration time, warm launch time and CPU multiplied by squared error
   or observed variance. Exclude compile time from the CPU metric. Compare
   within processes since costs vary substantially between final states.
   Timing has no role in the branch estimator.

## Files

The campaign directory contains `prepare.sh`, `suite.py`, `campaign.py`,
`matrix.json`, `report.py`, `journal` and `live.md`. The latter two
record progress. The tables in `runs.csv`, `pairs.csv`, `comparisons.csv`,
`separation.csv`, `observables.csv` and `repeats.csv` retain the
denominators and controls. Each results directory holds the exact launch
commands and saved output. `python report.py` regenerates the summary
without resampling. All rates and their errors are in pb.

## Predeclared follow-up at 20:16 CET

The first eight neutral-current QCD Drell–Yan runs at x0 = 0.02 gave
R = 2.01 on the branch. This is a screening result selected from multiple
comparisons. Prioritize a holdout of up to 18 new seed pairs for this
setting after the primary sweep, followed by Wbb and other channels as
time permits. Use seeds 31001 + 101k + 7i for k = 0, 1, 2 and i = 0,…,5.
Keep the holdout distinguishable from the discovery sample using the
`more` run keys. The primary sweep retains priority.

## Predeclared follow-up at 21:03 CET

The combined charged-current QCD+EW sample with separation disabled
gave a positive branch-minus-main difference for all five seeds,
22.82 ± 3.54 pb using a paired standard error. Use 32 new paired seeds
at this same setting after the initial Drell–Yan holdout. The complete
confirmation queue is in `confirm.json`. Use the indicated starting
seed plus 101 times the zero-based block number and 7 times the index
within a block of six seeds. The `confirm_` keys replace the planned
`more` keys for the first holdout without changing the seeds. Report
these as separate holdouts. Further extensions use a disjoint seed range.
The cc_ew controls also rechecked the first two automatically scheduled
seeds with exclusions in off and exhaustive modes.

## Resumption on 18 December

The first controller stopped after launching the 22:24 CET Drell–Yan plus
jet job. That job finished normally at 22:28:59. The banner, final event
files and job checkpoint were recovered, and the recorded wall time for
this single job uses its log modification time. The machine was idle for
much of the original overnight window. With approval for up to another
eight hours, the study resumed at 08:05 CET with a hard cutoff of 16:04 CET.
The timer now runs under a separate user service. It starts at the first
uncompleted seed. Completed pairs are not rerun. Time spent idle is
excluded from the process budget. The Z+jet allowance was extended from
2,350 to 3,600 seconds to accommodate the remaining seed pairs. The
physics inputs of previously scheduled jobs are unchanged.

## Additional controls at 10:18 CET

One four-iteration tt̄ + jet manual run on the branch had a large negative
contribution and a correspondingly large error. Check that same seed in
off, diagnostic and exhaustive modes. Extend this control to the other jet
processes that have a small manual sample. Preserve all originals and keep
controls outside the seed averages. After the confirmation samples, give
priority to missed separation settings and deferred seed pairs from the
original matrix. The 16:04 CET deadline remains in effect.

## Additional controls at 11:35 CET

Two automatic Wbb runs at x0 = 0.02 have large individual variance
contributions. After the scheduled comparisons, use spare time to repeat
seed 4122 at 1.8% and seed 4862 at 0.9% with exhaustive rotation checks,
then with rotation checking off. These controls are selected by their
observed variance. They cannot establish a population failure rate.
Keep the original runs and exclude the controls from all averages.

## Additional controls at 12:07 CET

The Wbb holdout has one seed, 36029, with a large single contribution
at both settings. Include this seed in the spare-time rotations above.
Give the 0.50 case priority because its 229 pb error is the largest
in the Wbb study. Run its 0.02 counterpart after the initial two cases.
These replays serve only to diagnose the original results.

## Recovery plan at 14:36 CET

The W⁺jj main run at 0.02 reached its individual limit with 117 of the
220 scheduled production jobs complete. Work in a private copy. Retain
the exact saved job allocation and verify every job input. Rebuild setup
for the six jobs in flight, checking their results against the originals.
Reproduce a completed job including its scale and histogram files before
running the remaining 103 jobs. Require the original 117 outputs to be
unchanged, both sets of cards to match and all 220 results to be present
before accepting the reduction. Use the original executables and
reduction code. If the branch also times out, use its native pending-batch
restart with the same seed, cards, executables and six workers.

Use the observed cost of the 206-group W⁺jj setup with separation for
forecasting other W⁺jj runs with separation. This affects the queue
within the remaining time. It leaves all scheduled integration inputs
unchanged. The outer cutoff remains 16:04 CET.

## Final scheduling adjustment at 15:43 CET

The W⁺jj runs at 0.02 were both recovered with their original job plans.
They took about 51 minutes each. The first cost check applied the new
estimate to the first seed of a setting only. A later seed at 0.50
started with an estimate from the unsplit case. Stop it in setup and
apply the split estimate to every seed. Retain the interruption log.
Use the remaining time for the planned Wbb controls and additional
complete pairs. No partially integrated result contributes to a mean.

## Final cross-check at 15:53 CET

The largest absolute paired mean difference divided by its observed
SE among the 224 fresh-sample histogram bins with defined ratios was
in the 50–75 GeV Drell–Yan QCD transverse-momentum bin with separation
off. It was −0.307 ± 0.081 pb. Report that bin and the total separately
for any subsequent Drell–Yan extension seeds with separation off. The
run order and time limit are unchanged.
