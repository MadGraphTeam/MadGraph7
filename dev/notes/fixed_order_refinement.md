# Fixed-order integration and reproducibility

The fixed-order scheduler in `madgraph/interface/amcatnlo_run_interface.py`
plans one batch at a time. A group is identified by its subprocess directory,
channel number and channel type. Groups can include several MINT channels.
The only synchronization points are between complete batches.

## Automatic accuracy

1. **Setup.** Run each group unsplit with the existing 5% target and up to
   six iterations with increasing point counts. Groups run concurrently.
   Record the last iteration size \(L_g\) for each group.
2. **Refinement.** Reserve about 15% of the projected work for five local
   adaptive iterations. Run at most
   \(\min(P,\lfloor 0.15 N_g / (5\cdot 2L_g)\rfloor)\) replicas, where
   \(P\) is the local core count or cluster size. A group with a zero
   replica count keeps its setup grid. Each replica starts from the same
   grid and updates its own copy. Merge once, weighting each channel's
   grid averages by the hit counts stored in its SPE record. Keep the
   existing integer-grid, polynomial and surrogate combination rules.
3. **Production.** Project the required work again and add a 10% margin.
   Each replica gets one fresh iteration on the frozen grid, with at least
   \(L_g\) points. Only production samples enter the reported result.
   Report the achieved precision even if the request was missed. Replacing
   runs selected for large measured errors biases the result when large
   weights move the integral and its error together.

For signed pilot uncertainty \(e_g\) and effective sample count \(n_g\),
estimate the variance per draw as \(V_g=n_g e_g^2\). Treat each draw as
one unit of work. For a requested relative error \(r\) on the signed total
\(S\), minimizing the total point count at fixed projected variance gives

\[
  N_g = \sqrt{V_g}\,\frac{\sum_h\sqrt{V_h}}{(r |S|)^2}.
\]

The scheduler limits extrapolation from noisy measurements to 100 times
the pilot work per replica per available slot. It aims for about four
production jobs per slot across the batch on parallel systems, dividing
them among groups in proportion to their point budgets. It submits jobs
in descending order of total points (points per iteration times iteration
count), leaving stream assignment and summation order fixed. Workers
may sit idle when subprocesses differ greatly in time per draw. The
Fortran loop counter can require additional jobs.

All replicas of a group have equal size, with a cross-section multiplier
of one over their count. Round the per-replica request up to a whole
number of samples in every hypercube, accounting for transitions to a
finer subdivision. MINT's lexicographic counter wraps to the first
hypercube in one call. Advancing twice on wrap would skip that cube.

## Estimator

For iteration \(k\) with \(n_k\) points use \(w_k=n_k\sqrt{k}\) while
adapting and \(w_k=n_k\) when frozen. With \(a_k=w_k/\sum_j w_j\), use

\[
  \hat S=\sum_k a_k S_k,\quad
  \hat V=\sum_k a_k^2 e_k^2,\quad
  n_{\rm eff}=\left(\sum_k a_k^2/n_k\right)^{-1}.
\]

This avoids weighting an iteration by its own estimated error. Default
HwU bins, including empty iterations, use the same coefficients. Scale
and PDF sums use their equivalent per-point weights. Manual runs
(`req_acc_fo = -1`) retain their requested adaptive iteration counts.
During training MINT uses the bin RMS before logarithmic smoothing.
Channel probabilities use conditional second moments with at most one
current iteration's worth of prior observations and 5% uniform exploration.

Frozen production visits each of \(K\) hypercubes for \(m\ge 2\) consecutive
draws. Let \(f_{hi}\) include channel compensation, rejected draws as
zeros and the replica multiplier. For the signed and absolute totals
MINT computes

\[
  \widehat{\mathrm{Var}}(\hat S)=
  \frac{\sum_{h,i}(f_{hi}-\bar f_h)^2}{K^2m(m-1)} .
\]

Welford updates need storage for one cube. The largest squared residual
as a fraction of this numerator measures the largest share of the
group variance. The summary warns if a point accounts for more than 10%
of total variance. It also compares the error from \(R\) independent
replica results with MINT's error. Since each result already includes
\(1/R\), the variance of their sum is estimated by \(R\) times their
sample variance. Both diagnostics leave the estimate unchanged.
Individual integration channels and histogram bins retain their own
error estimators. Rare unsampled regions can still affect coverage.

## Numerical failures

The real tree evaluator checks the first nonzero result per FKS sector,
nonfinite evaluations, large cancellations across diagrams or coupling
orders (a scale ratio above \(10^{10}\)), and growth above \(10^8\)
times a running geometric scale. Raw diagram squares and full matrix
elements have different normalizations. These ratios only trigger
verification. A verified large weight enters the integral in full.

Rotate transverse momenta around the beam axis, with no change to the
random stream, cuts or analysis momenta. Require agreement to relative
precision \(10^{-5}\) on the total, split orders and any diagram weights
used in the partition. Retain the original when it agrees. If necessary
try a second rotation and use the agreeing pair. With no agreement, skip
the entire affected correlated contribution, including subtraction.
In grouped processes the unit of exclusion is one physical Born class.
Honor invalid weight-line flags even when the offending line was never
stored. Check reweighted arrays before committing plots or scale sums.
The first failures appear in the job log and counts appear in the summary.

This check cannot diagnose errors invariant under rotation or guarantee
that all unstable points are found. MadLoop retains its own precision
rescue. Exclusions can bias the answer and are outside the statistical
error. The central sum of correlated weight lines, scale and PDF sums,
and per-point HwU bin sums use higher precision to reduce loss from
cancellation of already evaluated weights.

## Reproducibility and recovery

Use an explicit nonzero seed, the same code, inputs, numerical environment,
and worker count. Each submitted job gets a RANMAR stream number in
canonical group and split order. The next batch continues above the
highest stream number in the completed checkpoint. Frozen jobs preserve
the grids on disk, including the integer sampler.

For automatic runs the scheduler atomically records the pending batch in
`fo_pending.pkl` and publishes each numbered result after the executable
succeeds. Restart an interrupted batch with `--only_generation`, the original
seed, worker count and inputs. Completed replicas are retained. The rest
use their original streams. A restart of a completed run draws a fresh
sample from the saved grids. The completed checkpoint `job_status.pkl` is also
written by atomic replacement.

To compare repeated runs, check `res_*.txt`, `summary.txt` and `MADatNLO.HwU` under `Events/<run>`.
Raw job files and logs contain timings. Timings and completion order do
not enter the schedule.

## Local validation with pp_wbb

For pp → W⁺ b b̄ at 13 TeV, two runs with the four-flavour NNPDF40 NLO
set, seed 1734, four cores, `real_channels_x0 = 0.02` and
`req_acc_fo = 0.016` gave byte-identical result tables, summaries and
HwU files. With equal cost per point, the ten production jobs used
1,076,204 draws and gave 475.2766 ± 4.3269 pb. The central scale sum
agreed within \(3\times10^{-13}\) pb.

The following measurements used the earlier scheduler in commit
`4b4729d4e2`. Changing the number or size of replicas changes the
sample even at the same seed. A six-core run at 0.0045 exercised
refinement and the one-time merge. Its 28 production jobs used
18,187,092 draws and gave
484.5911 ± 1.6637 pb. The sum of the central scale entries differed by
less than \(10^{-12}\) pb. An interrupted six-job production batch
resumed with just its missing job.

For a separate stress test, fix one set of pilot grids at each separation
setting. Sample 32 small frozen batches per setting with seeds 4201
through 4232. Each batch uses streams 1 through 6 in sorted subprocess
and group order. Use 16,384 points in each Born group and 4,096 in
each hard group. All columns of results below are in pb.

| `real_channels_x0` | Mean | Standard error of mean | Scatter across seeds | RMS reported error |
| --- | ---: | ---: | ---: | ---: |
| 0.02 | 497.64 | 14.65 | 82.90 | 84.18 |
| 0.50 | 487.59 | 11.74 | 66.42 | 60.16 |

The paired difference was 10.04 ± 19.36 pb. At 0.50 a diagnostic build
that forced rotation checks on all 1,572,739 real evaluations gave
identical estimates and errors for every seed, with no rescue or
exclusion. Seed 4230 gave 838.8 ± 323.9 pb. A single real emission
contributed about 322 pb and passed the rotation check. Removing such
runs would suppress a sampled tail. The small batches expose the effect
of rare events and cannot establish nominal confidence interval coverage.
