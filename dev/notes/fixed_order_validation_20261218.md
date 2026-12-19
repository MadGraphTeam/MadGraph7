# Fixed-order validation, 17–18 December 2026

**Keep the consistent estimator and deterministic scheduling. Improve Wbb
sampling before relying on its precision target.** The branch fixes a large
discrepancy between two estimates made from the same events. Wbb still
produces rare contributions that can dominate an entire run. No run was
discarded or replaced for having a large error or an unusual cross section.
The significant inclusive shifts between the versions, in Drell–Yan QCD
and Wbb, come from main's weighting of iterations. A follow-up on
18 December traced them to main, not to the branch. The branch agrees
with a high-statistics Drell–Yan reference. See the
[follow-up investigation](#follow-up-investigation-18-december).

The [protocol](../plans/fixed_order_validation_20261217.md) gives the process definitions, cards,
seeds and tests. The comparison pins
`main` at `744a4a8858` and `deterministic-fo-refinement` at `da55d5d144`.
The two histories also contain unrelated differences. The results apply
to the tested revisions, libraries and machine. This is a comparison
between implementations without an independent absolute prediction.

## Coverage

There were **1,098 completed runs** on 15 processes, including
529 cross-version pairs and 39 branch-only controls.
The input cards and model parameters matched in every pair. The audit
found no overlap between campaign runs. It verified the saved file hashes,
job lists, sums, errors and scale entries.
The paired sample contains 214 initial automatic requests,
224 fresh confirmation requests, 37 extra requests,
29 manual requests, 15 repeats,
6 one-core comparisons and 4 tighter targets.
One additional run had no matched counterpart and was excluded from the averages, `wp_qcd_more006_1_branch`.
Interrupted or failed attempts are recorded in `wjj_qcd_large01_branch`, `wjj_qcd_small00_branch`, `wjj_qcd_small00_main`.
The time budget left seven requests incomplete, `ttj_qcd_small01`, `ttj_qcd_small02`, `ttj_qcd_large01`, `wjj_qcd_small01`, `wjj_qcd_small02`, `wjj_qcd_large00`, `wjj_qcd_large01`.

The first controller stopped after launching a job at 22:24 CET on
17 December. That job completed at 22:28:59. Its result was recovered
from the banner, files and checkpoint. The campaign resumed at 08:05 CET
on 18 December and ended at 16:03:46, before the 16:04 cutoff.
We ran a single
process and revision at a time, usually with six workers. Other work
shared the machine during some of the final jet tests. Timing describes
this campaign. No timing input enters the branch's integration plan.

| Initial sample | Off | 0.01 | 0.02 | 0.50 | Main met target | Branch met target | CPU branch/main |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wp_qcd` | 12 | — | 8 | 6 | 18/26 | 26/26 | 1.59 |
| `dy_qcd` | 10 | — | 8 | 6 | 22/24 | 21/24 | 1.19 |
| `cc_ew` | 6 | — | 4 | 3 | 13/13 | 13/13 | 1.03 |
| `dy_ew` | 6 | — | 4 | 3 | 13/13 | 13/13 | 0.80 |
| `cc_joint` | 5 | — | 4 | 3 | 12/12 | 12/12 | 1.75 |
| `tt_qcd` | 8 | — | 6 | 4 | 18/18 | 18/18 | 0.68 |
| `ww_qcd` | 5 | — | 4 | 3 | 12/12 | 12/12 | 0.66 |
| `wj_qcd` | 6 | — | 5 | 4 | 15/15 | 12/15 | 0.67 |
| `wbb_qcd` | 6 | 6 | 10 | 8 | 28/30 | 18/30 | 0.86 |
| `tj_qcd` | 5 | — | 4 | 3 | 12/12 | 12/12 | 0.83 |
| `zj_qcd` | 4 | — | 4 | 3 | 11/11 | 10/11 | 0.77 |
| `ttw_qcd` | 4 | — | 4 | 3 | 11/11 | 10/11 | 0.58 |
| `tt_joint` | 3 | — | 3 | 2 | 8/8 | 8/8 | 0.61 |
| `ttj_qcd` | 3 | — | 1 | 1 | 5/5 | 4/5 | 0.74 |
| `wjj_qcd` | 3 | — | 1 | — | 4/4 | 4/4 | 0.95 |

The initial study used matched seeds at x₀ = −1 (separation off), 0.02
and 0.50. Wbb also used 0.01. Counts in the table refer to **pairs**.
Precision counts use each run's own quoted error and target. The last
column is the ratio of summed integration CPU seconds over initial
pairs, including setup and any refinement. Compilation is excluded.
Repeated runs, one-core checks, tighter targets, manual integration and
rotation controls are kept separate from the automatic averages.

The initial automatic sample covered 214 of 221 planned pairs across
45 of 46 settings. It reached the target in 193 branch runs and 202 main
runs. The branch used less CPU in 36 settings. Summed CPU was 53,572 s
on the branch and 64,089 s on main. The branch triggered optional grid
refinement in 13 of these runs. Different achieved precisions and
unequal process costs make a single speedup figure misleading.

### Jet processes

At 0.50 and seed 4011, tt̄j gave 396.65 ± 7.13 pb on main and
357.10 ± 11.72 pb on the branch. This difference is 2.88 times the
quadrature error. The Born rates were 298.27 and 297.55 pb. At 0.02
the same seed gave 381.65 ± 5.41 and 385.57 ± 19.76 pb. With separation
off it gave 380.16 ± 5.73 and 379.72 ± 7.59 pb. The 0.50 result is
a single comparison and needs independent seeds.

For W⁺jj at 0.02 and seed 4011 the runs gave 4543.02 ± 77.30 pb on
main and 4462.74 ± 99.61 pb on the branch. Both reached an individual
2,300-second timeout. We recovered complete batches in private copies.
The archived interruptions remain in the failure log.

- Main had completed 117 of 220 production jobs. We used its saved
  split plan, rebuilt setup for the six jobs in flight and verified
  their setup results and continuous grids. A completed control job
  reproduced its integral, error, nine scale weights and histogram.
  We checked all 220 input files, ran only the remaining 103 jobs
  and used main's own integration and final reduction code.
- The branch had completed 28 of 206 jobs. A restart combining
  `--only_generation` with `--nocompile` failed the identity check.
  With `--only_generation` alone the original check passed and the
  scheduler completed the remaining 178 jobs. It is worth testing
  this difference in restart options separately.
- The pre-existing 117 and 28 result, scale and histogram files were
  unchanged byte for byte. The effective inputs matched the original
  banners. CPU totals count each job once and exclude recovery checks.

At 0.50 the controller started a W⁺jj seed using an estimate from
the shorter unsplit case. We stopped it in setup once the measured
split runtimes showed the pair would exceed the deadline. It
contributes no estimate. The two W⁺jj runs at 0.02 each took about
51 minutes of active time including their continuations.

## Why the central scale weight matters

Rates in this note are in pb. The central scale entry should give the
integral for the same events. The scale envelope describes a separate
physical uncertainty. It cannot explain these central discrepancies.

| W⁺bb̄ at 13 TeV | Integral ± integration error | Central scale | HwU total |
| --- | ---: | ---: | ---: |
| Main, x₀ = 0.01, seed 4122 | 484.018 ± 6.972 | 830.960 | 483.576 |
| Branch, same request | 476.961 ± 4.720 | 476.961 | 476.961 |
| Main, manual x₀ = 0.02, seed 4788 | 456.534 ± 8.975 | 499.906 | 456.491 |
| Branch, same manual request | 450.603 ± 19.552 | 450.603 | 450.603 |

For seed 4122 the main job `P0_dxu_bbxwp/all_G1_2` accounts for
341.45 of the 346.94 pb gap. It reported 57.829 ± 3.935 pb and a central
scale weight of 399.277 pb. The three iterations each used 12,288 draws.
The log gives roughly 53, 1,040 and 104 pb, with an error near 985 pb in
the middle iteration. Its contribution to the ordinary average is large.

Main's `Template/NLO/SubProcesses/mint_module.f90` weights each
fixed-order iteration by 1/σᵢ, the inverse of its own measured error
(see the update around lines 1635–1648). `madfks_plot.f` normalizes
the accumulated scale weights by calls and iterations (lines 152–170). This explains how one set of samples
can give both numbers. Expressing their gap in integration-error units
is a consistency check. It has no interpretation as an independent
significance. The branch uses common coefficients for the integral, scale
weights and default histogram analysis. Automatic production runs on a
frozen grid. The two versions can sample different points even with the
same seed, so the comparison cannot identify the original large point as
a numerical failure.

Across all 569 branch runs, including controls, the largest absolute
central scale discrepancy was 4.95e-10 pb. Every branch run
passed the histogram and bin-sum checks. On main,
463 of 529 exceeded the central tolerance and
52 had a discrepancy larger than the quoted integration
error. The histogram total failed its comparison with the integral
in 393 runs and a distribution failed the bin-sum
check against that total in 42 runs.
The central tolerance is 10⁻⁹ times the larger of 1 pb and the absolute
integral. Relative tolerances for the printed histogram total and summed
bins are 2 × 10⁻⁶ and 10⁻⁵, respectively.

The biggest absolute gap occurred in the small manual W⁺jj sample on
main, with an integral of 4329.20 ± 310.88 and a central scale value
of 8200.73. The corresponding branch result was 6699.19 ± 1336.61,
with a consistent central scale value. The Wbb seed 4122 discrepancy
above was the largest relative to the quoted error.

One example of the histogram issue is `cc_joint_confirm_base_18_main`.
The histogram total is 5,211.491 and the absolute-rapidity bins sum to
5,253.587. On the branch both equal 5,181.254 to the precision shown.
The original default HwU iteration combination skips bins with no entries.
The branch includes empty iterations with the same coefficients as the
total. We saved all nine scale weights, Born rates, 12 transverse-momentum
bins and 10 absolute-rapidity bins. An inclusive sum check cannot establish
the accuracy of each bin.

## What the fresh seeds show

The following 224 pairs use fresh seeds in 11 settings. They were selected
after inspecting the initial sweep. Each mean uses equal weights across
seeds. Δ is branch minus main and SE is the sample standard deviation of
the paired differences divided by √n. R divides the standard deviation of
the cross sections by the RMS quoted integration error. R near one can
coexist with poor precision when one weight dominates both quantities.

| Fresh sample | x₀ | n | Main | Branch | Δ ± SE | R main | R branch | CPU branch/main |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cc_joint` | off | 32 | 5220.267 | 5217.719 | −2.548 ± 9.39 | 1.09 | 0.92 | 0.62 |
| `cc_joint` | 0.02 | 12 | 5198.691 | 5222.988 | +24.3 ± 9.66 | 0.86 | 1.33 | 0.82 |
| `cc_joint` | 0.50 | 12 | 5203.447 | 5203.618 | +0.1701 ± 9.2 | 0.82 | 0.81 | 1.02 |
| `dy_qcd` | off | 18 | 780.6349 | 778.7532 | −1.882 ± 1.53 | 0.77 | 1.03 | 0.79 |
| `dy_qcd` | 0.02 | 18 | 780.6417 | 779.3257 | −1.316 ± 0.822 | 1.12 | 0.99 | 1.52 |
| `dy_qcd` | 0.50 | 18 | 781.8532 | 778.4345 | −3.419 ± 1.47 | 1.07 | 1.23 | 0.83 |
| `wbb_qcd` | 0.02 | 12 | 474.8507 | 482.0135 | +7.163 ± 4.49 | 0.93 | 1.00 | 0.87 |
| `wbb_qcd` | 0.50 | 12 | 469.3547 | 505.6923 | +36.34 ± 20.1 | 1.41 | 1.00 | 0.84 |
| `wp_qcd` | off | 30 | 103902.4 | 103884 | −18.42 ± 62.8 | 0.92 | 1.01 | 1.48 |
| `wp_qcd` | 0.02 | 30 | 103868.8 | 103879.2 | +10.4 ± 46.8 | 0.66 | 0.95 | 2.06 |
| `wp_qcd` | 0.50 | 30 | 103945.4 | 103892.9 | −52.49 ± 57.5 | 0.83 | 1.21 | 1.28 |

- **Drell–Yan QCD.** At 0.02 the initial R of 2.01 on eight branch runs
  fell to 0.99 in the 18 fresh runs. In an exploratory comparison, averaging
  all three settings within each seed gives Δ = −2.21 ± 0.81. Fifteen of
  18 differences are negative. Using main's central scale entry in this
  comparison gives −0.98 ± 0.82. The Born difference is +0.003 ± 0.162.
  The follow-up below attributes the shift to main's iteration weighting.
- **Charged-current QCD + EW.** With separation off the initial
  +22.82 ± 3.54 over five seeds became −2.55 ± 9.39 over 32 new seeds.
  At 0.02 there is a +24.30 ± 9.66 difference in the fresh sample. Within
  the branch, moving from 0.02 to 0.50 changes the result by −19.37 ± 8.61
  over 12 shared seeds. Treat isolated excursions cautiously given the
  number of comparisons.
- **W⁺ QCD.** At 0.02 the branch reached 0.3% on 30 of 30 fresh runs and
  main reached it on none. The branch used 2.06 times the integration CPU.
  Both versions reached the target on all 60 fresh runs at the other two
  settings.
- **Wbb QCD.** Going from 0.02 to 0.50 changed the branch mean by
  −8.87 ± 4.62 over eight shared initial seeds and +23.68 ± 18.05 over
  12 fresh seeds. Main's fresh change was −5.50 ± 3.14. These data do
  not resolve a stable dependence on the separation parameter. The branch
  met 1.8% on 11 of 24 fresh requests and main on 23 of 24. At 0.50 the
  branch's scatter was 73.64 against an RMS reported error of 73.39.
  Main's corresponding numbers were 9.66 and 6.86.

Across the 11 fresh settings, median R was 0.92 on main and 1.00 on the
branch. Each version had 12 of 224 leave-one-out residuals above two in
absolute value. The branch reached the requested precision on 199 of
224 runs and main on 188. CPU seconds summed to 9,988 on the branch
and 9,403 on main. The median ratio of mean CPU times across settings was
0.87. Multiplying mean CPU by the observed variance before taking the
ratio gives a median of 1.07. The two Wbb ratios were 10.5 and 48.7,
strongly influenced by rare weights. Seed reuse across settings and
correlated weights limit any global interpretation of these diagnostics.

### Additional Drell–Yan check

Among 224 fresh-sample histogram bins with defined ratios, the largest
absolute paired shift divided by its observed SE was in the 50–75 GeV
transverse-momentum bin of e⁺e⁻ QCD with separation off. The difference
was −0.307 ± 0.081 pb. This was selected after examining many bins.

In 30 subsequent Drell–Yan pairs with separation off, the same bin
gave −0.02605 ± 0.0748 pb. The corresponding change in the inclusive
rate was −2.852 ± 0.752 pb. These extra runs are kept separate from
the initial and confirmation means.

The selected bin did not reproduce its earlier shift. The inclusive
rate did show a persistent difference. In 23 of those 30 new pairs
the branch was lower. Comparing central scale entries gave
−2.05 ± 0.89 pb, and Born rates differed by +0.046 ± 0.283 pb.
Pooling the 10 initial, 18 confirmation and 30 additional seeds at this
setting as an exploratory summary gives 780.943 pb on main and 778.577 pb
on the branch, Δ = −2.366 ± 0.701 pb. The corresponding pooled difference
in the central scale entry is −1.320 ± 0.757 pb. These data alone
cannot tell which estimator is closer to the true integral. The
follow-up below answers this with an independent reference. See
`dy_off.csv` for the separate samples.

## Reproducibility and exceptional points

The branch reproduced all 15 same-seed tests at fixed core count. The
full-precision integral, error, nine scale values, step tables, summary and
HwU file matched. Main reproduced 12. The final job count changed from
4 to 3 for tt̄, 15 to 13 for e⁺e⁻j and 37 to 38 for W⁺jj. The total draw
counts stayed fixed in all three pairs. This is consistent with the
timing-based splitting on main. These tests cover local execution. They
do not establish reproducibility on a cluster or across core counts.
In the six one-core checks per revision, the largest difference from
the corresponding six-core result was 1.78 times the quadrature error.
These comparisons share seeds and serve as a screening test.

The fresh branch production samples used 312,164,252 draws. Of 539,560
rotation checks, 2,367 led to rescues. The runs recorded 98 excluded
contributions, 97 from the combined charged-current process and one from
Wbb. There were no reported divergent replays or exceptional loop
evaluations in that sample. Exclusions can introduce bias outside the
reported integration uncertainty. In two separate charged-current EW
controls, switching checks off shifted the answers by 0.009 and 0.011 pb
against errors around 22 pb.

In nine manual controls diagnostic mode matched the rotation-off
integral, error and scale values exactly. Eight exhaustive replays matched
the selective mode. In W⁺jj a further rescue in setup changed the result
by −0.270 pb against a 1,337 pb integration error. Changing a setup point
can change the grid and subsequent sampling. The noisy tt̄j manual result
was 188.25 ± 175.52. Exhaustive rotation reproduced it and disabling
checks moved the central value by only 1.71 pb.

The largest fresh Wbb contribution occurred at x₀ = 0.50, seed 36029.
The branch returned 715.81 ± 229.29. The job
`P0_udx_bbxwp/all_G1_1` had a peak contribution of about 229 pb and
no rescues or exclusions. One point accounted for 98.69% of total
variance. The group replica error was 230 pb, close to MINT's 229 pb.
The same seed at 0.02 gave 522.46 ± 45.52.

The following additional Wbb controls were selected after observing
large contributions. They are excluded from all means.

| Seed | x₀ | Target | Mode | Δ from selective (pb) | Same integral and error | Same nine scales |
| ---: | ---: | ---: | --- | ---: | --- | --- |
| 36029 | 0.50 | 1.8% | all | 0 | True | True |
| 4122 | 0.02 | 1.8% | all | 0 | True | True |
| 4862 | 0.02 | 0.9% | all | 1.1719e-09 | False | False |
| 36029 | 0.02 | 1.8% | all | 0 | True | True |
| 36029 | 0.50 | 1.8% | off | 1.0609e-06 | False | False |
| 4122 | 0.02 | 1.8% | off | -1.8969e-05 | False | False |
| 4862 | 0.02 | 0.9% | off | 0.00038201 | False | False |
| 36029 | 0.02 | 1.8% | off | 1.497e-08 | False | False |

For seed 36029 at 0.50 the exhaustive run checked all 2,383,862 production
draws. The peak job went from 252 checks to 81,920 out of 81,920.
The 229.227 pb contribution, integral, error, nine scale weights and
histogram all reproduced. This particular fluctuation survives
exhaustive rotation. The follow-up below identifies it as an accurately
evaluated peak of the integrand.

Across these four high-variance Wbb requests, exhaustive checking
changed the integral by at most 1.18 × 10⁻⁹ pb. Disabling rotations
changed it by at most 0.000383 pb. None of the large fluctuations
disappeared. The rotation test alone cannot protect an integration
against a rare, accurately evaluated contribution.

## Follow-up investigation, 18 December

These tests ran from 16:17 to 16:28 CET, after the campaign cutoff.
They rerun single channels from the campaign's process directories,
with the original executables or with builds that differ in one
stated respect. Nothing in this section enters the campaign averages.

### Main's iteration weighting

Main weights each iteration by 1/σᵢ and propagates the combined error
as if the weights were inverse variances. When an iteration's estimated
error correlates with its value, this weighting is biased. The scale
weights and histograms use a plain average over all points, so
main's integral minus its own central scale entry measures the bias
run by run. Over the 500 non-manual main runs:

| Process | Main runs | Integral − central (pb) | Positive |
| --- | ---: | ---: | ---: |
| `dy_qcd` | 111 | +1.132 ± 0.192 | 87 |
| `wbb_qcd` | 57 | −12.9 ± 6.1 | 1 |
| `ww_qcd` | 13 | −0.121 ± 0.039 | 1 |
| `ttw_qcd` | 12 | −0.00047 ± 0.00017 | 2 |

The other 11 processes are within 2 SE of zero. The sign follows the
skew of each integrand. In Drell–Yan the noisy iterations are low, so
main is biased up. In Wbb they are high, so main is biased down. Pairing
the automatic, confirmation and extension samples over all separation
settings gives:

| Process | Pairs | Branch − main integral | Branch − main central |
| --- | ---: | ---: | ---: |
| `dy_qcd` | 108 | −2.27 ± 0.49 | −1.23 ± 0.52 |
| `wbb_qcd` | 54 | +12.9 ± 4.9 | −0.5 ± 8.3 |

### Drell–Yan

All four tests use the four e⁺e⁻ QCD channels and 8,748 points per
iteration. They start from the branch's saved setup grid with
separation off, with seeds 93083 + 53i.

1. **Same integrand.** One iteration of main's executable, with the
   second `nextlexi` call at the hypercube wrap removed, reproduces the
   branch for all 96 jobs of 24 seeds. This is the stratification fix of
   `4b4729d4e2`. Integrals agree to 2.3 × 10⁻¹³ pb, errors to
   2.7 × 10⁻¹⁵ pb and central scales to 2.4 × 10⁻¹² pb. HwU and Born
   totals agree exactly. Enabling rotation checks moves the branch by
   −0.0007 ± 0.0007 pb per seed, at most 0.018 pb. Main and the branch
   therefore integrate the same function. They differ in the cube
   assignment after the wrap and in the iteration combination. With one
   iteration on 64 seeds, the wrap fix moves main by −2.78 ± 1.68 pb.
   Single seeds move by up to 65.7 pb because the samples decorrelate
   after the wrap.
2. **Combination bias.** In 64 four-iteration main runs the integral
   exceeds main's own central entry by +1.99 ± 0.41 pb. An equal-weight
   average of the four logged iterations gives 778.999 pb, against
   778.997 pb for the central entry. Rebuilding main's 1/σᵢ weights from
   the logged iterations reproduces each job's integral within 0.043 pb.
   The iteration with the largest error lies below its job's mean in
   171 of 256 jobs. Main exceeds the equal-weight value in 48 of 64 seeds.
3. **Reference.** Branch frozen production on 48 seeds, with 234,375
   draws per channel, gives 779.251 ± 0.377 pb. A single iteration on a
   fixed grid makes this a plain average. The scatter is 2.61 pb against
   an RMS quoted error of 2.36 pb. The Born rate is 638.01 ± 0.12 pb.
   There were 777 rescues in 103,552 checks and no exclusions.

| Campaign estimate, 108 pairs | Mean (pb) | Minus reference (pb) |
| --- | ---: | ---: |
| Branch integral | 778.829 ± 0.380 | −0.42 ± 0.54 |
| Main central scale | 780.055 ± 0.346 | +0.80 ± 0.51 |
| Main integral | 781.098 ± 0.288 | +1.85 ± 0.47 |

The branch agrees with the reference. Main's integral is high by about
the amount its weighting predicts. The branch is still lower than main's
central entry by −1.23 ± 0.52 pb. This residual may come from the cube
wrap of test 1 or from chance, and these data do not separate the two.

### Wbb peaks

Two jobs of seed 36029 were replayed with a build that logs every draw
above a threshold, with all signed terms and momenta. The jobs are
`P0_udx_bbxwp/all_G3` from `wbb_qcd_confirm_small_04_branch` at
x₀ = 0.02 and `all_G1_1` from `wbb_qcd_confirm_large_04_branch` at 0.50.
Both replays reproduced the original result and error to 10⁻¹⁰ pb:
120.95 ± 45.12 pb and 306.35 ± 229.24 pb. The real-emission matrix
element of the dominant draw was recomputed from the logged momenta,
summed over all 96 helicities, in double and quadruple precision.

| Dominant draw | x₀ = 0.02 | x₀ = 0.50 |
| --- | ---: | ---: |
| Contribution to the job (pb) | 45.05 | 229.22 |
| Channel | hard real | Born-mapped, f = 0.46 |
| √ŝ (GeV) | 1183 | 1826 |
| m(bb̄) (GeV) | 15.4 | 66.5 |
| pT(bb̄) (GeV) | 3.4 | 32.2 |
| pT(b), pT(b̄) (GeV) | 5.7, 6.6 | 25.4, 7.0 |
| (p_g − p_bb̄)² (GeV²) | −13.1 | −1069 |
| ξ of the emitted d quark | 0.046 | 0.54 |
| Double vs quadruple precision | 1.2 × 10⁻¹² | 1.9 × 10⁻¹⁴ |

Both draws are u g → b b̄ W⁺ d. The double-precision value matches the
stored matrix element to 10⁻¹⁵ after the FKS prefactor. One weight line
carries the contribution. At 0.50 the other lines sum to about 0.002 pb,
so no cancellation failed. At 0.02 the b b̄ pair is almost collinear
with the incoming gluon, with |t| below m_b². This is the quasi-collinear
g → b b̄ region, which only the b mass regulates. At 0.50, t/ŝ is
−3.2 × 10⁻⁴. The integrand is evaluated correctly. These are genuine
peaks that the setup grid does not resolve, which is why exhaustive
rotation reproduced them.

### Wbb grid adaptation

Both tests use the same two channels, fresh seeds and frozen
single-iteration production with the campaign's job sizes. Those are
44,032 draws at x₀ = 0.02 and 81,920 at 0.50.

1. **More training.** Three grids were trained from the saved setup
   grid, each with three further full-size iterations. Each of 36 seeds
   then ran on the setup grid and on one trained grid, 12 seeds per
   grid. The comparison excludes the training cost of three production
   jobs.
2. **Equal budget.** A two-iteration pilot of 10,240 draws per iteration
   (20,480 at 0.50) preceded production with the remaining draws. The
   comparison runs all draws on the setup grid. Pilot CPU is included.

| Test | x₀ | Grid | Mean (pb) | SD | RMS error | Largest error | One draw > ½ variance | CPU × variance vs setup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| More training | 0.02 | setup | 81.38 ± 3.23 | 19.36 | 20.43 | 85.17 | 16/36 | |
| | | trained | 78.27 ± 0.42 | 2.50 | 2.72 | 10.59 | 10/36 | 0.017 |
| More training | 0.50 | setup | 225.56 ± 2.18 | 13.08 | 15.80 | 68.59 | 8/36 | |
| | | trained | 226.21 ± 1.14 | 6.87 | 7.42 | 22.68 | 5/36 | 0.26 |
| Equal budget | 0.02 | setup | 77.35 ± 1.16 | 6.96 | 6.40 | 21.55 | 18/36 | |
| | | pilot | 76.59 ± 2.23 | 13.37 | 11.22 | 64.30 | 13/36 | 3.78 |
| Equal budget | 0.50 | setup | 230.43 ± 3.94 | 23.66 | 24.94 | 127.62 | 12/36 | |
| | | pilot | 226.67 ± 3.23 | 19.36 | 18.09 | 95.97 | 8/36 | 0.65 |

The paired mean shifts are −3.12 ± 3.25, +0.65 ± 2.21, −0.76 ± 2.64 and
−3.77 ± 5.23 pb, so no test changed the mean. The setup grid is
under-adapted for these channels. Full-size training reduced the
production variance about 60-fold and 4-fold, but a short pilot at
equal total draws did not help. The two setup-grid samples at 0.02 have
identical configurations and gave standard deviations of 19.36 and
6.96 pb, so 36 seeds do not determine the variance of such a tail. Even
after training, one draw carries most of the variance in 10 of 36 runs.

## Follow-up, 19 December

These runs close the open items of 18 December except Wbb sampling.
They use copies of the campaign's compiled process directories and
fresh seeds. None of them enters the campaign averages.

### Refused restart

The pending-batch identity included the whole run card. Three of its
entries, `lhapdfsetname`, `frame_id` and `me_frame_ninitial`, are
system entries that are derived when the cards are treated. With
`--nocompile`, `compile` returns before `do_treatcards`, so those
entries keep their defaults. A launch without `--nocompile` therefore
could not be resumed with it. `fo_batch_identity` now leaves out the
run card's system-only entries, which follow from the user entries. The
restart unit test covers both directions: changed derived entries are
accepted and a changed `req_acc_fo` is refused. A checkpoint written
before this change still needs the original compile flags.

### Charged current

The excluded draws cannot explain the shifts. In every exclusion logged
in the paired `cc_*` branch runs, the three evaluations differ by a few
per cent at most and have ordinary size. One example is 8.12, 8.06 and
8.09 against a mean of about 210 per draw. All 60 exclusions of the 16
`cc_joint` runs at x₀ = 0.02 remove at most 0.18 pb in total, about
0.01 pb per run. On shared seeds neither version's integral depends on
x₀ beyond 1–2 SE.

Branch frozen production on 120 fresh seeds at x₀ = 0.5 gives the
references below. In both, the scatter matches the quoted error.

| Reference | Integral (pb) | Main − ref | Main central − ref | Branch − ref |
| --- | ---: | ---: | ---: | ---: |
| `cc_ew` | 3759.20 ± 0.63 | −9.8 ± 3.0 | −9.8 ± 3.2 | +5.7 ± 6.0 |
| `cc_joint` | 5215.26 ± 2.51 | −3.9 ± 4.8 | −2.7 ± 5.1 | +2.4 ± 4.5 |

The differences pool the 13 and 68 campaign pairs over all settings.
The `cc_joint` gap at x₀ = 0.02 splits into +7.4 ± 6.4 pb on the branch
and −12.3 ± 6.5 pb on main, so it was a fluctuation. Main's `cc_ew`
deficit appears in its integral and in its central entry alike, so it
is not the iteration weighting. It rests on 13 runs.

### Main's cube wrap

On 1,536 seeds of one iteration with 8,748 points, removing the second
`nextlexi` call changes main by −0.42 ± 0.34 pb. The four channels each
lie within 2 SE of zero. One-iteration main gives 779.74 ± 0.33 pb,
consistent with the 779.25 ± 0.38 pb reference. The wrap does not
explain the −1.23 ± 0.52 pb Drell–Yan residual. Main's bias comes from
combining iterations.

### Where the Wbb tail is

The traceFO build logs every draw with |f| > 4 × 10⁴, where the draw
contributes f/N to the job. These draws were collected from 60 fresh
seeds in each of the three `P0_udx_bbxwp` groups at x₀ = 0.02 and 0.50.
The logged draws carry 89–100% of each group's squared residuals.
Almost all come from the gluon-initiated real matrix elements,
u g → W⁺ b b̄ d (`nfks` 6) and the mirror (`nfks` 5). Counterterms
never reach half the real weight. These are bare real emissions away
from the FKS singularities, and the replays of 18 December showed they
are evaluated accurately.

In 55–80% of that variance one b quark is quasi-collinear with the
incoming gluon, with 2p_g·p_b below 10 m_b². The median is 130–190 GeV².
The bb̄ pair is light, with a median m(bb̄) of 18–35 GeV. The gluon
exchanged with the quark line has a median |t| of 500–850 GeV². Only
10–20% of the variance has |t| < 100 GeV². This is the 4F
g → b b̄ region that only m_b regulates.

In the hard channels this region is covered by multi-peripheral trees
of `P0_udx_bbxwp` sector 6, configurations 27, 28, 32 and 33. Along each
chain, the u line emits W⁺ and d, a t-channel gluon follows, and a
t-channel b ends on the gluon beam. `generate_t_channel_branchings`
samples every t-channel invariant flat (`trans_x` type 1), and the
masses of the chain's remaining systems are also flat. The region sits
in the first 10⁻⁵ to 10⁻³ of a range of order ŝ. The 18 December peak
draw has MINT coordinate x₂ = 8.6 × 10⁻⁶ for the gluon invariant and
x₇ = 1.2 × 10⁻⁴ for m(bb̄)². Its group grid shrank its first bin in x₂
from 1/32 to 1.7 × 10⁻³, which still spans |t| from about 1 to
2,400 GeV². The LO generator also samples t flat. There, jet cuts
usually bound |t| from below.

In the Born-mapped channels the region has no coordinate of its own.
The Born u d̄ → W⁺ b b̄ has no t-channel b, and the gluon enters
through the FKS splitting g → d̄ d. The region is a corner in several
Born and FKS coordinates at once. At x₀ = 0.02, 70% of the logged
Born-mapped variance comes from quark-FKS matrix elements at small
x = ξ(1 − y)/2. These events have a soft d (median ξ ≈ 0.1) at a
moderate angle, although a soft quark is not singular. In the
campaign the Born-mapped groups carry 42% of the summed Wbb production
variance at x₀ = 0.02 and all of it at 0.50 and with separation off.

The planner cannot see this tail in setup. Refinement gets
⌊0.15 N_g / (10 L_g)⌋ replicas and never triggers when the projected
work is below about 67 setup iterations. The peak groups project
N_g ≈ L_g. Over 318 Wbb groups, 31 had production errors more than
three times the plan. The setup's error growth and χ² between its last
two iterations predicted them no better than chance. A blanket
three-iteration refinement floor would roughly double the draws of most
processes.

### Logarithmic t-channel maps

`logt.patch` is a prototype for the hard real channels only. It maps
|t| + M² logarithmically between its kinematic limits, with M the
propagator mass and a 1 GeV² floor, and the chain masses as 1/s.
`MG7_LOGT=off` restores the flat maps in the same binary. Each run made
a branch-style setup from scratch, up to six iterations with a 5%
target, then one frozen production iteration of the group's size.

| Group | Map | Runs | Mean (pb) | SD | RMS error | Single draw > ½ variance | Setup draws |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wbb G2 | flat | 96 | 27.512 ± 0.211 | 2.068 | 2.200 | 43 | 137,142 |
| Wbb G2 | log | 96 | 27.307 ± 0.025 | 0.242 | 0.270 | 1 | 82,562 |
| Wbb G3 | flat | 96 | 78.261 ± 0.575 | 5.631 | 5.575 | 31 | 176,022 |
| Wbb G3 | log | 96 | 79.172 ± 0.069 | 0.680 | 0.728 | 3 | 79,788 |
| tj G2 | flat | 96 | 0.81734 ± 0.00051 | 0.00501 | 0.00508 | 0 | 36,473 |
| tj G2 | log | 96 | 0.81675 ± 0.00046 | 0.00449 | 0.00413 | 0 | 43,611 |

At equal production draws the Wbb variance falls by a factor of about
70 in both groups. Setup needs 45–60% of the draws, and production
costs 3–11% more CPU per draw. The single-top control is the
`P0_ub_td` hard group at x₀ = 0.5, with a massive t-channel W and jet
cuts. Its variance falls to 0.80 of the flat value, and setup needs 20%
more draws. The paired mean shifts are −0.21 ± 0.21, +0.91 ± 0.57 and
−0.0006 ± 0.0005 pb.

### Map from phase-space limits only

The 1 GeV² floor of that prototype is an arbitrary scale. The rule now
in `Template/NLO/SubProcesses/genps_fks_sampling.f` uses only the
propagator mass, the external masses and the kinematic limits of each
branching. It needs no floor, x₀ or cut. The hard-channel sampler
`sample_real_channel` passes its tree's propagator masses to
`generate_t_channel_branchings`. Without them, as for the Born trees,
every invariant stays flat.

- A t-channel invariant is sampled as 1/(m² − t) between its limits from
  `yminmax`, with m the propagator mass.
- A threshold is the sum of a system's external masses. A massless
  propagator keeps the flat map when one side of the line, a beam with
  everything attached on that side, has zero threshold. There t = 0 is
  reachable, a collinear limit, and 1/(−t) has no positive lower end. A
  massive propagator is mapped even where t = 0 is reachable.
- The mass of a chain's remaining system is sampled as 1/s when its
  threshold is positive, and flat otherwise.

The test has to use thresholds, not the sampled masses. A system of
several massless partons gets a sampled mass that is nonzero but can be
arbitrarily small. An earlier version that tested individual legs
switched on the logarithm there. The mapping ranges never use the
cut-derived `s_mass` or `taumin`. A generated point need not pass the
cuts; only the points whose matrix elements are evaluated must.

The maps were compared without adaptation. Each job ran one iteration on
MINT's initial uniform grid, with 24 seeds per case. Variance ratios are
relative to the flat map on the same seeds.

| Hard group | Per-leg rule | Threshold rule |
| --- | ---: | ---: |
| Wbb G2, x₀ = 0.02 | 0.039 | 0.039 |
| Wbb G3, x₀ = 0.02 | 0.051 | 0.051 |
| single top `P0_ub_td` G2, x₀ = 0.5 | 0.68 | 0.16 |
| Z+jet `P0_gu_uemep` G2, x₀ = 0.5 | 0.91 | 1.00 |
| Z+jet `P0_gu_uemep` G5, x₀ = 0.5 | 0.84 | 1.00 |

Wbb is bit-identical under both rules. Single top gains from mapping its
massive t-channel W, whose massless legs reach t = 0. In Z+jet every step
has a zero-threshold side, so the threshold rule reproduces the flat map.
The earlier small Z+jet gain came from lower ends that were positive only
because a sampled pair mass happened to be nonzero. With the earlier
1 GeV² floor, the same Wbb comparison after setup and adaptation gave a
factor of about 70.

The new phase-space unit test, `test_t_channel_propagator_maps`, checks
volumes with t-channel propagator masses and checks that the map is
active. A massless branching that can reach t = 0 stays exactly flat.

### Born trees

The argument carries over. A Born tree generates the underlying Born
point. B, V and the counterterms are evaluated there, and the real point
is built from it. The multichannel weight concentrates each Born channel
where its diagram dominates, so that diagram's propagators shape B, V and
the counterterms in the channel. A Born point need not pass the cuts. The
rule uses only external masses and kinematic limits, and where t = 0 is
reachable through massless legs with a massless propagator, for example
for Born jets, the full range stays flat. Three limits are expected:

- No gain where the Born-mapped variance comes from real-emission
  structure that Born invariants do not describe, such as the Wbb tail.
- No change without t-channel steps, or where every step has a
  zero-threshold side.
- Born trees also produce the MC@NLO underlying Born points, so a change
  there affects event generation too. Hard channels exist only at fixed
  order.

The test used the dominant Born-mapped group G1 of one P directory per
process, with the same uniform-grid setup. Ratios are relative to flat.
The robust spread is 1.4826 times the median absolute deviation.

| Process, P directory | Median error | Robust spread | Variance |
| --- | ---: | ---: | ---: |
| WW `P0_uux_wpwm` | 0.40 | 0.44 | 0.07 |
| single top `P0_bu_td` | 0.44 | 0.49 | 4.7 |
| tt̄ `P0_gg_ttx` | 0.72 | 0.50 | 0.41 |
| tt̄j `P0_gg_ttxg` | 0.74 | 0.57 | 0.22 |
| tt̄W `P0_udx_ttxwp` | 1.07 | 0.73 | 0.72 |
| Wbb `P0_udx_bbxwp` | 1.11 | 0.69 | 0.44 |
| W⁺jj `P0_ug_wpdg` | 1.03 | 1.23 | 1.67 |

W⁺j `P0_ug_wpd`, Z+jet `P0_dg_demep` and Drell–Yan `P0_uux_emep` are
bit-identical to flat. One seed sets the single-top variance:
−83.5 ± 125.3 pb, while the other 23 have errors of at most 3.7 pb. The
flat runs have their own outliers, up to ±37.7 pb. Wbb and tt̄W are
neutral, as expected from their real-emission tails.

Only the chain-mass map acts in W⁺jj, because every Born t-step there has
a zero-threshold side. Rerunning with the t-channel maps alone
(`MG7_CHAIN_MAP=off`, a test switch) gives:

| Case | t only, variance | t and chain, variance | t only, robust spread | t and chain, robust spread |
| --- | ---: | ---: | ---: | ---: |
| Born tt̄j | 0.25 | 0.22 | 0.95 | 0.57 |
| Born W⁺jj | 1.00 | 1.67 | 1.00 | 1.23 |
| hard Wbb G2 | 0.033 | 0.039 | 0.54 | 0.85 |
| hard Wbb G3 | 0.065 | 0.051 | 0.65 | 0.48 |

The other Born cases are identical with and without the chain map. The
gains come from the t-channel propagator maps. The chain-mass map follows
no propagator, and its effect is mixed. It has been dropped.
`generate_momenta_born` now passes its propagator masses too, so Born
and real trees use the same t-channel maps. The repository build
reproduces the switch-build results bit for bit (tt̄W, three seeds).

### The single-top outlier

The traceFO build logs every draw with |f| > 2 × 10⁴, with all its
terms, the real-event momenta and the soft counter-event. Applied to
seed index 8 of the Born-map run, it reproduces −83.5 ± 125.3 pb. One
draw gives −125 pb. In FKS sector 2 of b u → t d g, the gluon is emitted
from the incoming u with ξ = 0.078 and 1 − y = 10⁻⁴. The soft,
soft-collinear and collinear counterterms give −134.7, +96.4 and
−86.9 pb, and there is no real term. The Born light jet has pT = 30.27
GeV at η = −3.60. The emission's recoil, k_T = 0.58 GeV, leaves the real
jet at 29.84 GeV, below `ptj = 30`. The real event fails the cut while
the counter-events pass. The largest flat-map outlier, −37.6 pb, has the
same origin: Born pT 34.47 GeV, real 29.98 GeV.

This is the cut-boundary miscancellation of FKS with sharp cuts. The
recoil moves the jet pT by about k_T ∝ ξ √(1 − y). The failing region
shrinks like √(1 − y), and the weight grows like 1/(1 − y), so the
integral is finite but the variance diverges for every map. Over 150
fresh seeds per map, the same group gives:

| Map | SD | Robust spread | Median error | Large uncancelled-counterterm draws | Largest | Large real draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 7.49 | 5.66 | 5.24 | 19 | −17.0 pb | 435 |
| Born map | 2.83 | 2.14 | 2.46 | 6 | −5.3 pb | 35 |

"Large" means a contribution above about 1.3 pb. The Born map samples
the forward light-jet region at |t| ≲ m_W² more densely, so it visits the
cut boundary more often but with smaller weights. The tail is rarer and
smaller with the map, and the variance falls to 0.14 of flat. The 24-seed
outlier was an extreme member of a tail both maps share.

### Full runs with the propagator maps

Each campaign process ran once in full, with seed 4011 on six cores and
the campaign's cards. The runs used copies of the campaign's branch
process trees, with the working-tree sampler and interface installed and
recompiled at launch. All used x₀ = 0.02 (`small00`), except W⁺jj, which
ran with separation off (`base00`).

W⁺, Drell–Yan QCD, W⁺j, Z+jet and W⁺jj reproduce the campaign's runs
byte for byte, including the summary, HwU file and step tables. Every
t-channel step in them is either absent or massless with a
zero-threshold side. The electroweak processes do change, because they
include t-channel W and Z propagators, for example in γ u → e⁺ ν d.

| Process | New (pb) | Campaign, same request (pb) | z vs campaign mean at x₀ (n) | Draws new/old | Error new/old |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cc_ew` | 3738.4 ± 20.4 | 3755.7 ± 20.0 | −1.55 (4) | 0.98 | 1.02 |
| `dy_ew` | 593.69 ± 2.56 | 593.70 ± 2.56 | +0.11 (4) | 1.01 | 1.00 |
| `cc_joint` | 5228.6 ± 19.8 | 5244.9 ± 20.0 | +0.29 (16) | 1.03 | 0.99 |
| `tt_qcd` | 629.42 ± 3.72 | 636.50 ± 3.45 | −2.01 (6) | 0.97 | 1.08 |
| `ww_qcd` | 108.58 ± 0.66 | 108.15 ± 0.61 | +0.95 (4) | 0.94 | 1.09 |
| `tj_qcd` | 101.07 ± 1.22 | 97.95 ± 1.41 | +1.16 (4) | 0.68 | 0.86 |
| `ttw_qcd` | 0.3908 ± 0.0032 | 0.3950 ± 0.0039 | −0.42 (4) | 1.00 | 0.80 |
| `wbb_qcd` | 477.97 ± 3.78 | 476.39 ± 5.82 | −1.10 (23) | 1.01 | 0.65 |
| `tt_joint` | 619.08 ± 4.18 | 609.79 ± 6.35 | +2.12 (3) | 1.03 | 0.66 |
| `ttj_qcd` | 378.91 ± 8.26 | 385.57 ± 19.76 | (1) | 0.83 | 0.42 |

Relative to the references, `cc_ew` lies −1.0σ and `cc_joint` +0.7σ
away. The remaining campaign seeds at x₀ = 0.02 checked the two 2σ cases.
Over six seeds, tt̄ gives a paired new − old of −3.0 ± 1.7 pb, with a
scatter of 2.7 pb against an RMS error of 3.6 pb. Over three seeds, tt̄ EW
gives +3.2 ± 3.1 pb. Draws are compared because the timings of these
runs were disturbed by a concurrent unit-test run.

Every run completed, and the integral equals the central scale weight to
10⁻¹¹. Every run reached its target except W⁺j, whose run is identical to
the campaign's. The changed runs carry 5 summary warnings against 11 in
the campaign. Two single-point warnings are new, for WW `P0_uux_wpwm` and
tt̄j `P0_ug_ttxu`, and four disappeared. The tt̄j run excluded 24
contributions against 7 before. They total about 0.0005 pb, against an
error of 8.26 pb.

MC@NLO event generation (10,000 events, shower off, seed 4011) used the
same cards with the original and the new sampler:

| Process | Original | New | Negative weights, original/new |
| --- | ---: | ---: | ---: |
| single top | 126.6 ± 0.8 pb | 126.1 ± 0.8 pb | 0.283 / 0.294 |
| tt̄ | 635.8 ± 3.9 pb | 632.2 ± 2.6 pb | 0.211 / 0.214 |

Both new runs produced all events in the same time as the originals,
30–36 s.

The full unit-test suite ran 5,702 tests and gave 17 failures and 8
errors. Run alone, 10 of them fail identically on clean HEAD and with
these changes: LHAPDF detection, the NinjaRS install prompt, the Born
amplitude cache, the lepton-PDF Jacobian and the tagged-photon setup.
The other 15, including the two export IO tests, pass alone with and
without the changes. The IO references contain `genps.inc` but not
`genps_fks_sampling.f`.

## Next tests

1. Watch the propagator maps in production use. The checks above cover
   one full run per process and two MC@NLO processes.
2. Keep real-only topologies out of the Born-mapped channels. For a
   quark or antiquark FKS parton the only singular limit is collinear,
   so the separation can use the angle alone, for example
   x' = 2k_i·k_j/(ξ_i ŝ). That still goes to zero in the collinear limit.
   About half of the logged Born-mapped tail weight at x₀ = 0.02 and
   0.50 would move to the hard channels. A more general option weights
   f by the fraction of |A|² from diagrams that contain the singular
   propagator. Test on Wbb at x₀ = 0.02 and 0.5 together with item 1.
3. Check main's `cc_ew` deficit with more seeds if main remains in use.

## Data

The local campaign directory is `fo-validation-20261217` next to the
MadGraph7 checkout. Open `validation.html` for the interactive comparison.
The tables include all matched seeds, the per-setting and within-seed
comparisons, observable summaries, numerical counters and repeat controls.
See `README.md` there for the archived evidence and offline checks.

The follow-up is in `fo-investigation-20261218` next to it.
`dy_report.py`, `dy_weights.py` and `grid_report.py` regenerate the
follow-up tables from the saved `.jsonl` and `dy_iterations.csv` files.
The saved `grid_summary.csv` predates the last runs, so rerun
`grid_report.py`. `dy_weights.py` and `peak_report.py` also read logs
and a test program from `/tmp/mg7-fo-study-20261218`. The campaign
tables in this section come from `runs.csv` and `pairs.csv`, using
`mode = auto` and pair types `auto`, `holdout` and `extension`.

The 19 December scripts, raw results and `logt.patch` are in
`fo-investigation-20261219`, also next to the checkout. Its
`README.md` lists them. The process copies they ran on were not kept.
