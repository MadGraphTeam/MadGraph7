# MC@NLO events above the upper bound of the event generation

Code: `Template/NLO/SubProcesses/{mint_module.f90,mc_native_generation.f90,driver_mintMC.f}`,
`madgraph/various/mcatnlo_weights.py`, `aMCatNLOCmd.set_event_weights`.

## The defect

MINT step 2 accepts a point with probability `min(|f|/bound, 1)`. The part of
`|f|` above the bound was dropped. Its net sign differs from that of the other
events, so the sum of the event weights, normalised to the absolute rate, was not
the integrated cross section: too high when the lost part is less positive than
the average (`+0.9 %` for `e+ e- > j j`, `+4.6 %` for `p p > e+ e- j j` with real
emission only), too low with a narrow positive peak (a Higgs in `e+ e- > b b~ mu-
mu+ g`). The absolute sum hides the problem because it is right by construction.
The cross section and the errors that are printed come from step 1 and were right.
It does not depend on the matrix-element exporter or on the flavour grouping.

## What is done

1. `check_upper_bound` keeps `max(1, |f|/bound)` of the point, taken before the
   bound is multiplied by the random number. It follows the draw to the event.
2. The job writes `events.lhe` with equal weights, as before, and
   `event_weights.dat`: one line per event with the stream, that ratio, and the
   weight in `events.lhe`.
3. When all jobs are finished, and before the scale and PDF weights are
   computed (they are proportional to `XWGTUP`), `set_event_weights` overwrites
   `XWGTUP` in place: `weight * ratio / <ratio>`.

`<ratio>` is taken per integration channel and per stream, over all split jobs.
The virtual events have their own bound and lose a different share: rescaling a
whole channel is wrong by `-0.16(6) %` for four leptons. The absolute sum of
each stream does not change. With few events in a channel the ratio of sums is
slightly biased towards the equal weights; no effect is seen for `p p > e+ e- j
j`, 20000 events in 370 channels.

This is done in python, once, because the split jobs of a channel share
`<ratio>`. `event_weights.dat` holds the original weights, so the step can be
repeated, or undone, on the same files.

## Narrow peaks

With a narrow peak that the grids do not resolve, a few events get most of the
weight. They have their true weight all the same: the limit of the next section
raises the bound, it never cuts a weight. A run with fewer effective events than one
half of its events gives a warning. The table was made without that limit.

| process | events per run | runs | share above the bounds, mean [largest] |
|---|---|---|---|
| `p p > e+ e-`, no lepton cuts | 20000 | 96 | 0.05 % [0.07 %] |
| `e+ e- > j j` | 10000 | 240 | 0.5 % [4.3 %] |
| `p p > e+ e-`, lepton cuts | 20000 | 96 | 1.0 % [1.8 %] |
| `p p > l+ l- l+ l-` | 10000 | 48 | 1.9 % [3.3 %] |
| `p p > e+ e- j j`, reals only | 20000 | 12 | 4.1 % [4.6 %] |
| `e+ e- > b b~ mu- mu+ g`, reals only (Higgs peak) | 2000, 8079 | 1, 1 | 9.0 %, 11.6 % |

For the last one the sum of the true weights is off by `+8 %` and `+18 %`, against
`-12 %` and `-8 %` for equal weights: the sample is worth 40 % and 9 % of its
events, so this is mostly the fluctuation of a few events. Equal weights above a
share of 7 % were considered and rejected: the bias they leave does not go away
with more events.

## Limit on the events above the bounds

`max_overweight_truncation` (run_card, default 0.01, `<= 0`: no limit) is the largest
fraction of the absolute rate of a channel that the events above its bound may carry.
It is the rule of madspace at LO (`apply_truncation_budget`), where the default is
0.001. `limit_overweight` in `mint_module.f90` multiplies the bounds of the whole
channel by the smallest factor that satisfies it, separately for the virtual, which
has its own bound.

- The factor is fixed at the end of step 1 (`imode=1`), before the first event. A
  bound that follows the events of step 2 dilutes the point that raised it, which is
  a bias.
- `monitor_overweight` compares each point of step 1 with the bound it meets, before
  it can raise it. The bounds still improve during step 1, so only the last points
  count (at least the second half).
- The points of an iteration count only once it is accepted. MINT rejects an iteration
  with an error above 30 %, but it cannot undo the increase of the bounds, which is
  at most 2 for one point. The factor of `limit_overweight` has no such maximum: one
  bad point of 1e5 times the average would make the event generation endless.
- A bad point in an accepted iteration, or in the virtual (which does not enter in
  the 30 %), still counts, as it does in the cross section. A factor above 100 gives a
  warning at the end of step 1 (`check_bound_factors`).
- It is an estimate on a finite sample: a peak that step 1 did not see can still give
  more than the limit in step 2.
- Raising only the MINT cells where the bound was exceeded is cheaper but does not
  work: the next point above the bound is mostly in another cell. Four leptons, limit
  of 0.1 %, tested on independent points: 3.0 % left, against 3.5 % without a limit.

Four leptons, 10000 events, the same 16 seeds (3 cores; grids and envelope take about
80 minutes):

| limit | events above the bounds carry | effective events | event generation, mean [slowest] | sum - rate |
|---|---|---|---|---|
| none | 3.73(10) % | 89.0(2.4) % | 0.8 [1.2] min | -0.26(27) % |
| 1 % | 1.33(9) % | 97.4(5) % | 10 [21] min | -0.42(26) % |
| 0.1 % | 0.91(6) % | 96.9(1.3) % | 12 [23] min | 0.00(22) % |

With the 1 % limit the runs need 4 to 13 times more trials without the virtual. The
time is that of the slowest job: one channel with a bound raised by 15 to 40, which runs
on one core for 4 to 20 minutes when the others are done after 4 to 5 minutes. A smaller
`nevt_job` splits it. The cost for a process with a slow loop is not measured: the
bound of the virtual is raised too.

`e+ e- > j j` is below 1 % without a limit in most channels and hardly changes: 0.78(2) %
for 0.89(2) %, sum - rate = -0.13(9) % (96 runs of 10000 events).

## Weight conventions

- `event_norm = average` and `bias` declare `IDWTUP = -4`: the showers, MadSpin and
  the reweighting use `XWGTUP` of each event.
- `event_norm = sum` and `unity` declare `IDWTUP = -3`, for which showers only
  use the sign of the weight (Pythia8, Herwig6 and Pythia6 do). These events keep
  equal weights, with the warning.

## Limits

- The ratio itself has no upper limit: 1342 is the largest seen, in 0.9 million events
  without `max_overweight_truncation`.
  The summary of the run gives the largest ratio and the effective number of
  events, and there is a warning if that is below one half of the events.
- A better envelope would remove the cause. Folding reduces the effect.
