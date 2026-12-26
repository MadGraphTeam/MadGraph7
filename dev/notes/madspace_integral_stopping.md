# Unbiased integrals with a data-dependent stop (madspace)

Why the integral of a channel is an average with weights planned in advance
(`PlannedWeights`, `PlannedIntegral`, `PlannedStepSums`, `PlannedHistograms`), and not
the mean over the points of the last grid.

## The problem

The cross section of `output mg7` was biased low when the channels needed few
events, and the quoted error did not cover it: `p p > w+ w+ j j QCD=0,
w+ > l+ vl` gave -3 % at 1k events and -0.6 % at 10k. It affects all releases
with madspace up to this change.

The cause is optional stopping. The survey and the generation of a channel are a
sequence of batches; each VEGAS iteration drops the points of the one before
(`clear_events()`), and a channel stops when `count_unweighted >= count_target`.
Both numbers come from the very points that are quoted. A batch that missed the
tail of the weights has a low integral, hence a low target, and a low maximum
weight, hence a high unweighting efficiency: it stops there and is kept. A batch
that found the tail is followed by another one, which replaces it. The variance is
low in the same batches, so the error is too small as well.

Averaging over all points of all iterations does not solve this. It is still an
average that stops when it is low; in a toy with log-normal weights the bias goes
from -0.3...-0.5 % to -0.1...-0.27 %. Inverse-variance weights add a bias of their
own, since a batch that missed the tail also has a low variance.

The same holds for the ratios of the weighting steps (unweighting against a
surrogate or a second matrix element), which decide the number of events too: a
toy with a second unweighting step was low by 13 %.

## The solution

The integral is `I = sum_k a_k I_k` over all batches `k`, where `a_k` is fixed
*before* batch `k` is generated, from the results of the earlier batches only.
Then `E[I_k | earlier] = I_true` for each batch, and `E[I] = I_true` as soon as the
`a_k` always add up to 1, whatever decides when to stop and how large the batches
are. `PlannedWeights` enforces this: a batch gets a share of the weight that is
still left over, and a channel may only stop when nothing is left over
(`integral_complete()`). A channel that has its events, but weight left over, gets
one more small *closing batch*. Points after the integral is complete (top-ups of a
channel that lost events to a new maximum weight or to a larger share) have weight 0.
The squared error is `sum_k a_k^2 s_k^2 / n_k`, which is unbiased too.

The choice of the shares affects the variance and the number of points, never the
expectation value:

- **VEGAS iterations** (`plan_vegas_batch`): `n^2 / (n^2 + later)`, with `later` the
  larger of the sum of the squared sizes of all iterations that may follow and the
  square of `integral_reserve` (1.2) times the points expected to be needed for the
  target. The squares are there because the variance per point falls about like 1/n while
  the grid adapts. The first iteration gets 0 if more follow and its grid is flat. Without
  an efficiency (only zeros so far) nothing is known about the later points, and the share
  is 0 as well.
- **Generation batches** (`plan_generation_batch`): `n / remaining`, i.e. the same
  weight per point. `remaining` is at least the size of a closing batch, so that a tiny
  last batch cannot get a large weight.
- **Points for the target** (`remaining_point_count`): the maximum weight still grows, so
  the efficiency measured so far is too high for many more points, the weights are used
  up early and the last points are lost. The truncation budget of all events is a
  fraction of the *whole* integral, and the same fraction of the integral of the points
  so far gives the maximum weight to expect at the end (`final_max_weight`). See "A
  maximum weight that keeps growing" below.
- **Closing batch** (`closing_batch_count`): `integral_closing_fraction` (0.25) of
  the points that would give the left-over weight the weight per point of the rest.
  Larger values cost points, smaller ones precision. More after optional iterations, see
  "Precision of the survey".
- **Unknown channel** (nothing known about its efficiency): 0, a pilot batch.
  `set_expected()` gives a channel the integral and the efficiency to expect. They only
  plan its first batch and do not enter the results. Used for the channels that MadNIS
  trained (from the survey before the training) and for gridpacks; without it, up to
  half of the points of these runs were lost to the integral.

A batch that is planned and then dropped (the user lowers the event target) has no
points, so its weight counts as left over. Channels that only had zeros have to complete
their integral as well. If the first nonzero weight is in a pilot batch, the average over
the current points (`uses_current_integral()`) stands in for the estimate of 0, since the
channel would not get any events otherwise. That ends when the integral is complete: an
estimate of 0 is then the result, as the pilot batch would only count if it was high. If
all channels end like this, their integrals start again (`reopen_integral(0.)`).

`optimize()`, `fix_max_weights()` and a larger event target set during the run
generate more points than were planned, for a reason that does not depend on the
weights. `reopen_integral()` scales the weights used so far by a constant, so that
these points contribute.

The weighted histograms use the same weights as the integral, so their bins add up to it
for weights of either sign. The rest of a run still uses the points of the current grid
only: the maximum weight, the unweighting efficiency and `rel_std_dev` (the automatic
MadNIS decision). Points without weight in the integral still have to be finite
(`weights_finite()`): a NaN or infinite one stops the run.

### Weighting steps

The result is the integral of the first step times the ratios of the steps, and the two
only fluctuate together if they come from the same batches with the same weights. All
events of an iteration therefore go through the steps, also when the channel iterates
again and drops them. That used to be skipped to save matrix elements, but it depends on
the weights of the batch: in a toy with the tail in the integrand, the rate was 11 % too
high. Giving the ratios no weight in these iterations does not help (still 10 %), as the
ratio then comes from the few events of a closing batch.

### Precision of the survey

The survey goes on after `survey_min_iters` until the *quoted* error of each channel is
below `survey_target_precision`, at most up to `survey_max_iters`. The condition was
inverted before, so that the survey stopped when no channel had reached the precision.

When an iteration is planned, it is not known whether it is the last one. A guess from
the error so far does not work: if a batch that is expected to be the last one gets most
of the weight, and then finds a rare large weight or just misses the precision, the error
cannot fall any more, and the survey runs up to `survey_max_iters` for nothing. The
shares therefore leave room for all iterations up to `survey_max_iters`. For the same
reason, the points expected for the event target are not updated after the first batch
with a weight if there are optional iterations: a rare weight would increase them and
take the weight from all later iterations. The relative weights of the iterations are then
`n^2`, wherever the survey stops, and the error falls with the points.

The estimate of a survey alone (partial widths, `compute_decay_widths`) is normalised to
the weights used, so the weight left over costs nothing. If events are generated, it goes
to these, or to the closing batch. That batch is made large enough to keep the precision
that was requested (`closing_batch_count()`), which costs up to about as many points as the
survey. If the survey was much more precise than requested (`survey_target_precision` left at
0.1 with a larger `survey_max_iters`), the error of a run with few events can be up to about
twice that of the survey; it is quoted correctly. None of this concerns the default of 3 iterations at least and at most.

### Gridpacks

- `run_mode = minimal` (the default): `channels.json` now has the `expected` integral
  and unweighting efficiency of each channel, see `set_expected()`.
- `run_mode = fix_max_weight`: the integral of the gridpack and that of the run are
  combined with the numbers of points as weights, no longer with the inverse
  variances, for the reason above. `abs_integral` has a `count` for it.

### Reproducibility

The result stays a function of the seed alone. The shares are computed when a round
is dispatched, with no job of the channel in flight, and the expected number of points
is rounded to an integer: the event counts can differ in the last bit between thread
counts, and that must not reach the weights.

## Validation

`madspace/tests/test_integral_stopping.py` uses channels where 0.025 % of the points
carry 20 % of the integral. The old code is 11-14 % low there, with errors half as
large as the spread; the new one agrees with the exact value. The same file tests the
cases below, a survey with zeros only (one point in 1e4 with a nonzero matrix element),
non-finite weights in a batch without weight, the histograms, and that optional iterations
improve the integral.

Toys of the same kind, 40 seeds (200 for the first line now), result / exact value; "first
version" is the first commit of this change:

| case | first version | now |
|---|---|---|
| step after a survey with up to 4 iterations, 2 events per channel | 1.102 +- 0.006 | 0.994 +- 0.001 |
| the same, 20 events per channel | 1.104 +- 0.005 | 0.992 +- 0.003 |
| event target lowered from 600 to 300 before the first round | 1.061 +- 0.010 | 1.004 +- 0.012 |
| one point in 1e4 nonzero | half of the runs 0 with 1 event | 0.986 +- 0.015 |
| the same, survey with 3 iterations at most | not run | 0.982 +- 0.014 |

(For the first two lines see the ratio estimate under "Limits".)

Survey alone with up to 30 iterations, 1 channel, 12-16 seeds. "Guess" is the version that
planned for the expected number of iterations only:

| weights | target | requested | guess: missed | points (median) | now: missed | points (median) |
|---|---|---|---|---|---|---|
| 1 + 30 on 2.5e-3 of the points | 100 | 1 % | 9 of 16 | 1599k | 0 | 127k |
| 1 + 200 on 1e-3 | 1000 | 2 % | 14 of 16 | 1599k | 0 | 191k |
| 1 + 1000 on 2.5e-4 | 10000 | 2 % | 10 of 16 | 1599k | 0 | 863k |
| 1 + 100 on 1e-3 | 10000 | 1 % | 3 of 12 | 255k | 0 | 255k |
| `u^-0.45` | 1000 | 0.3 % | 4 of 12 | 511k | 0 | 447k |
| flat | 1000 | 0.3 % | 1 of 12 | 191k | 0 | 191k |

LO, 13 TeV, fixed scales, MadNIS off, `sm-no_b_mass`; mean +- error of the mean over
the seeds, spread and quoted error of a single run, generated points:

| process | events | before | spread / quoted | points | now | spread / quoted | points |
|---|---|---|---|---|---|---|---|
| `t t~ j` [pb] | 1k | 1003.5 +- 1.5 | 0.73 / 0.91 % | 0.26M | 1006.8 +- 1.3 | 0.81 / 0.79 % | 0.27M |
| | 10k | 1004.6 +- 0.9 | 0.31 / 0.31 % | 0.70M | 1005.9 +- 0.5 | 0.28 / 0.26 % | 0.80M |
| | 100k | 1005.4 +- 0.2 | 0.09 / 0.09 % | 3.46M | 1005.2 +- 0.2 | 0.06 / 0.08 % | 3.64M |
| `z j j` [pb] | 1k | 5788.1 +- 11.6 | 0.98 / 0.84 % | 0.47M | 5835.5 +- 7.9 | 0.85 / 0.81 % | 0.49M |
| | 10k | 5814.4 +- 4.2 | 0.25 / 0.27 % | 1.96M | 5825.9 +- 2.3 | 0.25 / 0.22 % | 2.13M |
| | 100k | 5829.1 +- 1.6 | 0.10 / 0.09 % | 10.37M | 5827.2 +- 1.2 | 0.07 / 0.08 % | 11.01M |
| `w+ w+ j j` [fb] | 1k | 7.812 +- 0.013 | 0.80 / 0.90 % | 2.95M | 8.049 +- 0.020 | 1.56 / 1.53 % | 3.07M |
| | 10k | 8.019 +- 0.005 | 0.23 / 0.25 % | 10.17M | 8.072 +- 0.005 | 0.41 / 0.38 % | 11.32M |
| | 100k | 8.064 +- 0.001 | 0.04 / 0.06 % | 58.22M | 8.072 +- 0.002 | 0.06 / 0.08 % | 61.12M |

(12-25 seeds before, 40 seeds now, 10 at 100k; `w+ w+ j j` is `p p > w+ w+ j j
QCD=0, w+ > l+ vl`.) The larger error of `w+ w+ j j` at 1k is the honest one: these
channels have rare large weights, which the old estimate dropped.

With trained MadNIS (`t t~ j`, 10 seeds) there was no visible bias, since the weights
have no tail, and the rate does not change: 1006.9 +- 1.4 at 1k events, 1006.1 +- 0.7 at
10k. The errors are the same, but these runs need so few points that the closing batches
count: 12.2k points instead of 8.3k at 1k events, 35.2k instead of 29.8k at 10k.

The shares of the channels in the event sample follow the same integrals. For the
`w+ w+ j j` runs with 1k events, the average shares of the 37 channels with more than
3 expected events differ from those at 100k events with chi2 = 240 before and 41 now
(measured with the first version of the change).

Gridpacks of `p p > z j j`, 40 seeds. No bias is visible before or now; the points of
a gridpack run are mostly its first batches, on a finished grid.

| run mode | events | before | spread | points | now | spread | points |
|---|---|---|---|---|---|---|---|
| `minimal` | 300 | 5832 +- 14 | 1.54 % | 0.060M | 5839 +- 12 | 1.25 % | 0.061M |
| | 3000 | 5823.2 +- 5.4 | 0.58 % | 0.114M | 5829.7 +- 5.7 | 0.62 % | 0.131M |
| `fix_max_weight` | 300 | 5844 +- 10 | 1.09 % | 0.053M | 5841 +- 10 | 1.13 % | 0.054M |
| | 3000 | 5831.0 +- 4.1 | 0.44 % | 0.153M | 5828.3 +- 4.4 | 0.48 % | 0.155M |

Partial widths (`--decay-widths`), 12 seeds, `h > w+ e- ve~ a` with `pt(a) > 5` and
`dR(l,a) > 0.4`:

| decay | requested | | quoted (median) | spread | points |
|---|---|---|---|---|---|
| `t > b u d~` | 0.1 % | before | 0.57 % | 0.35 % | 7k |
| | | now | 0.09 % | 0.12 % | 159k |
| `h > w+ e- ve~ a` | 1 % | before | 1.89 % | 2.27 % | 74k |
| | | now | 0.70 % | 0.67 % | 158k |

With 4 seeds: 0.2 % for `h > w+ e- ve~ a` takes 14 iterations and 1.2M points (0.19 %),
while 0.03 % for `t > b u d~` is not reached with the 30 iterations and 0.83M points that
`compute_decay_widths` allows (0.04 %).

Without the `dR` cut the second one is collinear divergent. The three iterations of the old
code gave a meaningless number with an error between 2 and 42 %; with more points a weight
is NaN sooner or later (also in the old code with a larger `survey_min_iters`), madspace
stops, and `compute_widths` goes on with MadEvent unless madspace was asked for.

### A maximum weight that keeps growing

Weights `u^-0.45` (`u` uniform) in both channels of a toy, where the old code has no bias.
Quoted error, same seeds:

| case | before | first version | now |
|---|---|---|---|
| 10k events | 0.27 % | 0.51 % | 0.33 % |
| 100k events | 0.093 % | 0.30 % | 0.098 % |
| 1k events, 97 % zeros | 1.11 % | 2.07 % | 1.64 % |

The remaining loss is probably that of channels whose largest weight so far already
exceeds the truncation budget: the next larger one cannot be predicted.

### Cost

Survey plus generation on lemaitre4 (EPYC 9534, 8 cores, AVX-512), old and new code
alternating in one job, 10 seeds (`w+ w+ j j`: 6, at 100k 5), wall time in s:

| process | 1k events | 10k events | 100k events |
|---|---|---|---|
| `t t~ j` | 0.099 -> 0.110 | 0.278 -> 0.305 | 1.53 -> 1.58 |
| `z j j` | 0.335 -> 0.343 | 1.35 -> 1.45 | 6.61 -> 6.79 |
| `w+ w+ j j` | 3.64 -> 3.69 | 14.8 -> 15.2 | 73.2 -> 73.4 |

(Measured with the first version of the change.)

The number of points grows by 4-6 % at 1k events, 9-15 % at 10k and 5-6 % at 100k, by up to
15 % for a small gridpack run and by 50 % with trained MadNIS at 1k events. The extra points
are mostly the closing batches, which enter the integral. A card with more iterations at
most than at least costs more if few events follow, e.g. 272k instead of 190k points for
1k events of `p p > e+ e-` with a precision of 0.3 % and up to 30 iterations.

## Limits

- A survey without generation (partial widths, `survey()` alone) and a run stopped by
  the user quote the average over the weights used so far, normalised to their sum.
  With a fixed number of iterations this is unbiased. A stop by the user's request or by
  `survey_target_precision` is not covered by the argument above: a channel that missed
  its rare large weights has a small quoted error and stops. This concerns the partial
  widths of `compute_widths`, which stopped after 3 iterations before, whatever the
  precision. Survey alone, up to 30 iterations, 150 seeds, result / exact value:

  | weights | requested 5 % | requested 2 % | 3 iterations |
  |---|---|---|---|
  | 1 + 1000 on 2.5e-4 of the points | 0.890 +- 0.008 | 0.913 +- 0.008 | 1.017 +- 0.025 |
  | 1 + 200 on 1e-3 | 0.964 +- 0.005 | 0.991 +- 0.003 | 0.981 +- 0.009 |

  These toys are extreme, no bias is visible in the decays above. A smaller requested
  precision reduces it. Avoiding it needs a new batch after each stop, that is, about
  twice the points.
- The ratio of a weighting step is a quotient of sums over the accepted events, which has a
  bias of the order of one over their number. With 100 times larger weights on 2.5e-3 of
  the points and 2 events per channel, the result is low by 0.5 % in the old code, by
  0.4 % now, and by 0.9 % with optional iterations, where fewer points carry the integral
  (errors 0.1 %, 200 seeds). With 10 times larger weights on 2.5e-2 it is 0.1 % or less.
- A process whose matrix element is zero everywhere never ends in `generate()`, as before:
  it cannot be told from one with rare nonzero weights.
- The error is not always as small as with all points of the last grid, see "A maximum
  weight that keeps growing": weights fixed in advance cannot follow a tail that shows up
  later. The quoted error includes this.
- With weighting steps, the errors of the integral and of the ratios are added as if they
  were independent. They partly cancel, so the quoted error is too large (in the toys above
  by up to a factor 2).
- A channel with an integral of 0 has an error of 0, even if a rare nonzero weight was only
  missed.
- A batch job that repeats itself to pass the cuts (`cut_efficiency_threshold`)
  decides on its own points when to stop. This is an effect of relative order one over
  the points that pass, and was not changed.
- The number of events of a channel is its share rounded with the largest remainders.
  A channel that expects less than about half an event gets none, whatever the seed.
  This changes the event sample, not the cross section, and was not changed (0.4 % of
  the `w+ w+ j j` cross section at 1k events).
