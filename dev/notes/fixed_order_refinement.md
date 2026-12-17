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

The unit of validation is one fixed-order MINT draw, including all its
physical Born classes, real emissions and subtraction terms. The callback
in `fo_stability.f90` delays the analysis, PineAPPL, integer grid and
virtual fit until it has selected a complete set of weights. MINT receives
one result and counts one sample.

For the central weights let \(S=\sum_i w_i\) and \(A=\sum_i |w_i|\).
Check a draw when \(A>10^5 |S|\) for a class or the complete draw, or
when \(|S|\) exceeds ten times the running RMS of earlier accepted draws
in this channel. For example, a relative error of \(10^{-10}\) in a term
can reach \(10^{-5}\) in the residual at this cancellation ratio. Check
the first draw and every 4096th draw thereafter as a deterministic sample.
Also check nonfinite or unsafe weights, the first nonzero real matrix
element per sector, large ratios of diagram squares to the matrix
element or of split orders to the total (above \(10^{10}\)), and growth
above \(10^8\) times a running geometric scale. Raw diagram squares
and full matrix elements have different normalizations. These ratios
only trigger verification. A verified large weight enters in full.

The channel, coordinates, sampling volume and grid cells stay fixed.
`fo_replay.f90` records the additional random decisions in memory.
During replay, `ran2` returns the recorded numbers before reaching
RANMAR. User callbacks that draw from independent random generators
or maintain their own state must handle repeated calls themselves.
Tags distinguish FKS selection, s-channel mass order, radiation
coordinates, virtual selection and helicity sampling. The first MadLoop
point can sum all helicities and initialize a filter. Its replay must
still sum them even if later draws will sample a helicity.

Apply the same azimuthal shift to all fixed-axis angles in the map.
These include the first t-channel scattering, each s-channel decay
and initial-state radiation. Subsequent t-channel scatterings and
final-state radiation already follow their rotated parents. Cuts and
scale functions receive the original momenta. Check the rotation of the
regenerated kinematics before comparing weights. If the recorded choices
or kinematics cannot be reproduced, log a divergent replay and retain
the original if usable.

Compare the central and variation sums for the complete draw and each
class, and the individual lines since they can populate different bins.
Require
\(|a-b| \le 10^{-5}(\max(|a|,|b|)+\mathrm{RMS})\) with the same prior
channel RMS. The absolute allowance keeps a tiny residual from causing
a large relative discrepancy. Keep the original if it agrees with either
rotation. Only evaluate the second rotation on disagreement. When the
two rotations alone agree, use the complete first rotated evaluation with
analysis momenta in the original orientation. If no pair agrees, exclude
the draw and log the first failures. MadLoop retains its precision rescue.
This check can miss rotation-invariant errors. Exclusions can bias the
answer and are outside the statistical error.

For validation, `MG7_FO_ROTATION=all` forces the check on every draw,
`diagnostic` checks every draw while keeping usable original results,
and `off` skips rotations. Invalid weights remain guarded in every mode.
The default is selective. These settings require no inter-job communication.

The central sum of correlated weight lines, scale and PDF sums, and
per-point HwU bin sums use higher precision to reduce loss from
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

For pp → W⁺ b b̄ at 13 TeV, a fresh four-core export with seed 1734,
`real_channels_x0 = 0.02` and `req_acc_fo = 0.05` gave
476.3473 ± 9.1148 pb from 609,265 production draws. The central scale
sum agreed within \(3\times10^{-13}\) pb. Of 1,100 draws checked,
one was rescued and none excluded. Repeating the run gave byte-identical
result tables, summaries and HwU files. One draw still accounted for
14.91% of the total variance. Checking all 21,504 draws in its group
confirmed the same peak, integral, error, histograms and scale weights.
Passing the rotation test does not imply that a sample adequately
covers its tails.

At `real_channels_x0 = 0.01`, selective and exhaustive checks used
identical frozen grids and streams 1 through 6. Each seed used
16,384 draws in each of three groups for both beam orderings.

| Seed | Draws | Selective checks | Rescued | Excluded |
| --- | ---: | ---: | ---: | ---: |
| 4230 | 98,304 | 597 | 3 | 0 |
| 1734 | 98,304 | 599 | 0 | 0 |

Both modes agreed on the rescues, results and errors. The grids, HwU and
scale/PDF files were byte-identical between modes. The central scale sums
agreed with the integrals to within \(5\times10^{-13}\) pb. In one
rescued draw the absolute terms summed to about \(1.21\times10^7\).
The original signed weight was 26.28424, while both rotated evaluations
gave 26.62891. These are integrand weights before normalization.

Before validation of complete draws, two runs with the four-flavour NNPDF40 NLO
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
