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
`<ratio>` and the decision below is for the whole sample. `event_weights.dat`
holds the original weights, so the step can be repeated, or undone, on the same
files.

## Narrow peaks: `mc_overweight_limit`

With a narrow peak that the grids do not resolve, a few events get most of the
weight. The events then keep equal weights, as before, and a warning gives the
estimated bias. The criterion is the share of the absolute weight that is above
the bound, compared with the hidden run_card parameter `mc_overweight_limit`
(default 0.07; 0 always gives equal weights, 1 always the true ones).

| process | events per run | runs | share above the bounds, mean [largest] |
|---|---|---|---|
| `p p > e+ e-`, no lepton cuts | 20000 | 96 | 0.05 % [0.07 %] |
| `e+ e- > j j` | 10000 | 240 | 0.5 % [4.3 %] |
| `p p > e+ e-`, lepton cuts | 20000 | 96 | 1.0 % [1.8 %] |
| `p p > l+ l- l+ l-` | 10000 | 24 | 1.9 % [3.3 %] |
| `p p > e+ e- j j`, reals only | 20000 | 12 | 4.1 % [4.6 %] |
| `e+ e- > b b~ mu- mu+ g`, reals only (Higgs peak) | 2000, 8079 | 1, 1 | 9.0 %, 11.6 % |

For the last one the equal weights are wrong by `-12 %` and `-8 %`, but the true
ones do no better (`+8 %` and `+18 %`): the sample is worth 40 % and 9 % of its
events. The choice of 7 % rests on that single process.

The effective number of events is not a usable criterion: the ratios have a long
tail, so one event of a normal sample can bring it down (0.06 in one of 112 runs of
`e+ e- > j j`), and dropping the correction in just those runs would be a new bias.

## Weight conventions

- `event_norm = average` and `bias` declare `IDWTUP = -4`: the showers, MadSpin and
  the reweighting use `XWGTUP` of each event.
- `event_norm = sum` and `unity` declare `IDWTUP = -3`, for which showers only
  use the sign of the weight (Pythia8, Herwig6 and Pythia6 do). These events keep
  equal weights, with the warning.

## Limits

- The ratio has no upper limit: 1342 is the largest seen, in 0.9 million events.
  The summary of the run gives the largest ratio and the effective number of
  events, and there is a warning if that is below one half of the events.
- A better envelope would remove the cause. Folding reduces the effect.
