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
weight. They have their true weight all the same: there is no limit. A run with
fewer effective events than one half of its events gives a warning.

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
