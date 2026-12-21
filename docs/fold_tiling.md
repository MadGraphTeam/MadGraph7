# Negative weights in MC@NLO: `negweight_reduction`

One run-card switch sets how MC@NLO reduces negatively weighted events:

```text
 1 = negweight_reduction ! 0, 1, 2, 4, ..., 64 or auto
```

| `negweight_reduction` | What is used |
|---|---|
| 0 | standard MC@NLO |
| 1 (default) | Born spreading |
| n = 2, 4, 8, 16, 32, 64 | Born spreading and exactly n folds of the S events |
| `auto`, or -1 | Born spreading and, per integration job, as many folds as still help |

More folds leave fewer negative weights and cost more CPU time. With
`auto`, every integration job chooses its number of folds at the end of
step 0 (MINT0), at most 64. A doubling from n to 2n folds adds n
evaluations of the S event per point, so the job doubles only while that
makes its events at least max(5, 2n)% more efficient: 5% for 1 → 2 and
2 → 4 folds, then 8%, 16%, 32% and 64%. The choice uses only the job's own
points and probes, never CPU timings, so a run stays reproducible from its
seed.

The folding is always tiled (see below). Only the number of folds matters,
not how they are split over ξ, y and φ.

Two expert entries in `Cards/FKS_params.dat` go with it:

| Entry | Default | Meaning |
|---|---|---|
| `#BornSpreading` | `auto` | `auto` follows `negweight_reduction` (on unless it is 0); `.true.` or `.false.` overrides it |
| `#FoldTilingProbes` | 200 | stencil probes per job, which learn the tiling and choose the automatic folding |

The switch replaces the run-card entries `folding` and `born_spreading`.
An older run card still works:
- A `folding` other than `1, 1, 1` gives its number of folds, with a
  warning: checking the card moves it into `negweight_reduction`
  (`folding = 2, 2, 1` becomes 4), so a card written back means the same.
  A card that sets `negweight_reduction` keeps that value, and the
  `folding` entry is dropped.
- `born_spreading` is ignored: `main` wrote `False` into every card, and
  this branch's earlier versions `True`, so the entry says nothing about
  what the user wanted.

Folding is not available everywhere:
- dressed-lepton beams (`lpp` = ±3, ±4) have no event projection, and no
  Born spreading either;
- `FKSSectorLearning` needs unfolded S events;
- processes that are `[LOonly]` throughout have nothing to fold.

There 1 and `auto` use what they can and say why at launch. A number of
folds that cannot be used stops the launch with an error, except for
`[LOonly]` processes. Any `vector_size` works.

The launch prints the resolved settings, for example:

```text
Negative weights (negweight_reduction = auto): Born spreading on, tiled folding of the S events, as many folds as each job still gains from (up to 64).
Negative weights (negweight_reduction = 1): Born spreading off (not available with dressed-lepton beams), no folding.
```

## Folding

With n = n_ξ·n_y·n_φ folds, an S event sums the weights of n radiation
points of the same Born point. For each of ξ, y and φ, MINT draws the flat
(adaptive-grid cell) coordinate in the first 1/n of its range. In the
standard folding, the other folds are the copies shifted by multiples of
1/n of the range. Summing the folds lets positive and negative S weights
cancel. H events are separate events per fold, so folding does not change
their sign. MINT0 always runs unfolded; MINT1 and event generation use the
folding.

## Tiled folding

Split the flat ξ, y and φ coordinates in 4 tiles each, 64 tiles in all. A
folding with n folds is then a partition of the 64 tiles into orbits of n
tiles:

- A point is drawn in one tile of the drawing region, which labels its
  orbit.
- All members of the orbit are evaluated at the same position within their
  tiles.
- Any partition gives an unbiased estimate.
- The standard folding is the partition into shifted tiles.

A good partition puts tiles with negative S weight in the same orbit as
tiles with positive weight at the same Born point.

The partitions are learned at the end of MINT0, with the final grids and
Born-spreading tables:

- **Probes.** `FoldTilingProbes` (200) stencil probes per job. Each probe
  evaluates one Born point at the same relative position in all 64 tiles
  (folding 4,4,4).
  - They record S weights only: no H events and no exact one-loop virtual,
    like the `FKSSectorLearning` probes.
  - They use their own random numbers, as a side evaluation that neither the
    grids nor the integral see.
  - With `vector_size` > 1 they run after the last cohort of MINT0, through
    the scalar integrand.
- **Fit.** For every n = 2, 4, …, 32 and every channel, a local search by
  tile swaps minimises the negative weight of the folded S events.
  - It minimises Σ max(0, −Σ_orbit S), summed per flavour as in the
    unweighting, on the even probes.
  - It starts from the standard partition of every folding with n folds,
    their quarter-shift φ variants (below) and four random partitions.
  - The fit takes under a second per job.
- **Choice.** On the odd probes, the learned partition competes with the
  standard partitions of all foldings with n folds and their quarter-shift
  φ variants. The one with the least negative weight is used by every
  folding with n folds. A learned winner is then refined on all probes.

The cost of a partition does not depend on which tile labels which orbit,
so a partition into orbits of n serves every folding with n folds. MINT0
therefore needs one fit per n, and does not need to know the run's folding.
The partitions of all 26 foldings with entries 1, 2 or 4 are written to
`mint_grids` (`FTL` records). MINT1 and event generation read the one for
the run's folding. MINT0 prints the held-out negative weights and the CPU
time of the probes and of the fit. A job whose S events could not gain 3%
even if all their negative weight cancelled is not probed and uses the
standard partitions (with `auto`, 5%: it then does not fold).

The quarter-shift φ variants pair φ with φ+π/2 instead of φ+π. The FKS
collinear counterterms and the MC counterterms of gluon splittings both
carry the azimuthal spin correlation, ∝ e^{±2iφ}. Near the collinear limit
the two cancel. Where the MC counterterm is switched off by the
shower-scale damping, the S weight keeps a cos 2φ term. The half shift
leaves cos 2φ unchanged; the quarter shift cancels it.

## Automatic folding per job (`auto`)

Every integration job chooses its own number of folds at the end of MINT0.
The aim is the statistical efficiency of its events, (σ/|σ|)² = (1−2f)²,
with f the fraction of negative weight. Only the S events change with the
folding.
- **Weights.** During the last MINT0 iteration the job records the absolute
  and negative weight of its points.
- **Probes.** The fold-tiling probes measure the negative weight that its S
  events keep with n folds, on the held-out probes. The partition that
  wins on one half of them is measured on the other half, both ways, so
  that picking the best of the candidates does not make the estimate look
  better than it is. (A learned partition is refined on all probes only
  after that.) The probes are drawn like MINT0 points, so their averages
  estimate the same integrals. They see neither the H events nor the separately
  unweighted virtual residual, so the folding is credited only with what it
  can remove. For top pair and W+bb, about half of the negative S weight is
  virtual residual.
- **Estimate.** From both, the job estimates its efficiency for n = 1, 2,
  4, …, 64.
- **Choice.** It takes the fewest folds that no larger number of folds
  beats by the gains their doublings require: as many folds as still help.
  A doubling from n to 2n folds adds n evaluations of the S event per point.
  Each costs a sizeable fraction of an unfolded point, a quarter in W+jet
  and more where the real emission dominates the CPU, as in single top. So
  the doubling must gain 2% per added evaluation, and at least 5%.
- **Skipping.** A job is not probed, and does not fold, when cancelling all
  its negative S weight would not gain 5%. Processes with nearly positive S
  events (Drell–Yan or top pair with Born spreading) then pay nothing. A
  job whose signed integral is not positive does not fold either:
  (σ/|σ|)² measures no gain for it.

The choice is written to `fold_choice.dat` in the channel directory. The run
interface passes it to MINT1 and to the generation jobs, including split
ones. MINT0's log shows the estimates, for example:

```text
 Negative weights: Born spreading T, automatic folding up to 64 folds, tiled folding T
 Fold tiling: automatic folding: foldable negative S weight 0.7047 of the negative weight; a doubling n -> 2n must gain max( 0.050, 0.020 n)
 Fold tiling: automatic folding:  1 folds, negative fraction 0.2038, relative efficiency 1.00000
 Fold tiling: automatic folding:  2 folds, negative fraction 0.1713, relative efficiency 1.23157
 Fold tiling: automatic folding:  4 folds, negative fraction 0.1473, relative efficiency 1.41812
 Fold tiling: automatic folding:  8 folds, negative fraction 0.1255, relative efficiency 1.59928
 Fold tiling: automatic folding: 16 folds, negative fraction 0.1321, relative efficiency 1.54303
 Fold tiling: automatic folding: 32 folds, negative fraction 0.1269, relative efficiency 1.58736
 Fold tiling: automatic folding: 64 folds, negative fraction 0.1163, relative efficiency 1.67822
 Fold tiling: automatic folding chooses 2 2 2 (  8 folds)
```

This excerpt is from W+jet, job `P0_dxu_veepg/GF2.0` (seed 161803).
- About 70% of the job's negative weight is in S events that folding can
  cancel; the rest is H events and the virtual residual.
- Its efficiency grows by 23%, 15% and 13% with the doublings up to 8
  folds, more than the 5%, 5% and 8% they require.
- Beyond 8 folds the estimates gain less than the doublings require: 16
  folds even look worse than 8, which an out-of-sample estimate can show.
  The job folds 8 times.

Most jobs of the run stop at 4 folds. Job `P0_ug_vedep/GF1.0`, for
example, gains 24% and 12% up to 4 folds, then 6.5% from 4 to 8 folds,
short of 8%.

Every folding gives an unbiased result, so a choice affects only the
efficiency and the CPU time, not the cross section. Its inputs are the
job's own points, so the choice follows the seed.

Measuring the winner of about ten candidate partitions on the probes that
picked it would understate the negative weight. On probes of pure noise,
where no partition is better than another, it did so by 3% with 2 folds
and 6% with 4 folds. The cross-validation over the two halves of the
held-out probes removes that bias, at the price of a little more noise.

## Born-dependent folding (`#FoldBornDependent`, optional)

Off by default, also with folding on. With `negweight_reduction = auto`,
`vector_size = 1` and `#FoldBornDependent .true.` in `FKS_params.dat`, a job
may fold only part of its points, chosen by their Born kinematics through
the hardness h = 2 max(pT)/√s of the final-state Born particles (√s the
partonic c.m. energy; h = 0 for a Born without transverse momentum, as in
Drell–Yan, which then folds all or none of its points).
- **Unbiased.** Every point evaluates first a member of its orbit drawn at
  random. After that fold the Born, the same for all folds, decides: in the
  folded region the other folds are evaluated as usual; outside it they are
  skipped and the first fold, times the number of folds n, is the point.
  Its average over the random member is the folded weight, and the decision
  depends on the Born only. A point whose Born could not be built (h
  unknown) is folded.
- **Choice.** For 2, 4, …, 64 folds and the points with h below or above
  each decile of the h of its probes (or all points), the held-out probes
  give the negative S weight, cross-validated as above, probe by probe. The
  job takes the choice with the largest relative efficiency (σ/|σ|)² over
  the gain that the automatic folding requires for its average number of
  added S evaluations per point, (n−1) times the folded fraction: the
  product of the doubling gains at n−1 = 1, 3, 7, …, linear in between.
  As in `auto`, a folding must also gain at least 5% (what the first
  doubling must gain) however few points it folds; otherwise the job does
  not fold. With all points folded this is close to, but not the same as,
  the choice of `auto` without the option.
- **Record.** The rule (direction, threshold, number of folds) is written to
  `mint_grids` as an `FTB` record next to the tile partitions; MINT1 and
  event generation read it from there. MINT0's log lists the best region
  for each number of folds and the choice, for example
  `Fold tiling: Born-dependent folding chooses 2 2 1 (  4 folds where h < 2.2300E-01`.

## Measured effect

### `negweight_reduction` on six processes

Six processes ran with the final code:
- Drell–Yan (`p p > e+ e- [QCD]`), top pair (`p p > t t~ [QCD]`), W+jet
  (`p p > e+ ve j [QCD]`), Z+jet (`p p > e+ e- j [QCD]`), t-channel single
  top in the 5FS (`p p > t j $$ w+ w- [QCD]`), and W+bb in the 4FS
  (`p p > e+ ve b b~ [QCD]`, with the nf=4 PDF 334700).
- 3 seeds × 50,000 unshowered events each, and otherwise default cards.
- The numbers of folds of a process ran side by side, and `auto` ran side
  by side with its own `1`. CPU is the total over MINT0, MINT1 and event
  generation, relative to `1` of the same batch.

The columns are the negative events and negative S events, the events for
equal precision, (|σ|/|σ|₁)² relative to `1`, the CPU time, and how many
jobs (summed over the seeds) folded 1, 2, 4, … times. |σ| is the absolute
cross section from MINT1. With the same seed, `1` gives the same events in
both batches, and `auto` gives the events of `1` where no job folds.

**W+jet**

| `negweight_reduction` | Negative events | Negative S events | Events for equal precision | CPU | Jobs by folds |
|---:|---:|---:|---:|---:|---|
| 0 | 27.27% | 29.34% | 1.608 | 0.94 | – |
| 1 | 21.24% | 20.37% | 1 | 1 | – |
| 4 | 16.37% | 10.30% | 0.731 | 1.72 | all 4 |
| 8 | 15.57% | 8.53% | 0.705 | 2.60 | all 8 |
| 16 | 15.37% | 8.23% | 0.694 | 4.57 | all 16 |
| `auto` | 16.25% | 10.00% | 0.727 | 1.91 | 2: 4, 4: 27, 8: 5 |

**Z+jet**

| `negweight_reduction` | Negative events | Negative S events | Events for equal precision | CPU | Jobs by folds |
|---:|---:|---:|---:|---:|---|
| 1 | 21.39% | 20.54% | 1 | 1 | – |
| 4 | 16.76% | 11.67% | 0.743 | 2.05 | all 4 |
| 8 | 16.04% | 9.87% | 0.707 | 3.37 | all 8 |
| `auto` | 16.66% | 11.41% | 0.738 | 2.10 | 2: 25, 4: 102, 8: 16, 16: 1 |

**t-channel single top**

| `negweight_reduction` | Negative events | Negative S events | Events for equal precision | CPU | Jobs by folds |
|---:|---:|---:|---:|---:|---|
| 1 | 27.38% | 1.97% | 1 | 1 | – |
| 4 | 26.92% | 0.28% | 0.966 | 2.34 | all 4 |
| `auto` | 27.35% | 1.91% | 0.998 | 1.02 | 1: 11, 2: 1 |

**W+bb**

| `negweight_reduction` | Negative events | Negative S events | Events for equal precision | CPU | Jobs by folds |
|---:|---:|---:|---:|---:|---|
| 1 | 14.62% | 5.43% | 1 | 1 | – |
| 4 | 13.80% | 3.64% | 0.967 | 3.82 | all 4 |
| `auto` | 14.60% | 5.13% | 0.994 | 1.04 | 1: 10, 2: 1, 4: 1 |

For W+bb the CPU column compares the second and third seeds only. In the
first seed of every run, MadLoop's one-time initialisation adds about
3,000 s to MINT1.

**Drell–Yan and top pair**

| `negweight_reduction` | Negative events | Negative S events | Events for equal precision | CPU | Jobs by folds |
|---:|---:|---:|---:|---:|---|
| DY 1 | 3.26% | 0.08% | 1 | 1 | – |
| DY 4 | 3.29% | 0.01% | 0.997 | 2.33 | all 4 |
| DY `auto` | 3.26% | 0.08% | 1 | 1.02 | 1: 24 |
| tt̄ 1 | 19.58% | 1.58% | 1 | 1 | – |
| tt̄ 4 | 19.18% | 0.62% | 0.966 | 2.41 | all 4 |
| tt̄ `auto` | 19.58% | 1.58% | 1 | 1.00 | 1: 15 |

The results show the following:
- **Where folding helps, `auto` buys fewer events for CPU at the rate of
  the uniform foldings.** W+jet needs 27.3% fewer events for 1.91 times the
  CPU, between exactly 4 (26.9% fewer for 1.72) and 8 folds (29.5% fewer
  for 2.60). Z+jet needs 26.2% fewer for 2.10 times the CPU, a little more
  than exactly 4 folds save for about the same CPU. Most jobs fold 4
  times; the ones with the most foldable negative weight fold 8 times. The
  saving in events outweighs the extra CPU once processing an event
  downstream (shower, detector simulation, analysis) costs more than about
  1.4 (W+jet) to 2.1 (Z+jet) times its generation.
- **Where folding does not help, `auto` spends nothing.** Drell–Yan and
  top pair give the same events as `1`: no job is probed or folded. Over
  the three seeds, single top folds 1 of its 12 jobs twice, and W+bb 2 of
  12. Exactly 4 folds cost these processes 2.3 to 2.4 times the CPU, and
  W+bb, whose real emission dominates its CPU, 3.8 times, for at most 3.4%
  fewer events.
- **Exactly n has diminishing returns.** W+jet goes from 27% fewer events
  at 4 folds to 31% at 16, for 4.6 times the CPU. The H events and the
  virtual residual stay negative whatever the folding.
- **`0` is standard MC@NLO.** W+jet then needs 1.6 times the events of `1`.
- **Cross sections agree between settings within their errors.**

### `vector_size` > 1

With `vector_size` > 1, MINT0 runs in cohorts and the probes run after its
last cohort, through the scalar integrand. MINT1 and event generation fold
in their cohorts with the same tiles. One seed (271828), 10,000 events:

| Process | `negweight_reduction` | `vector_size` | σ (pb) | Negative events | Negative S events | Jobs by folds |
|---|---|---:|---:|---:|---:|---|
| W+jet | `auto` | 1 | 5848 ± 30 | 16.49% | 10.53% | 2: 2, 4: 9, 8: 1 |
| W+jet | `auto` | 4 | 5853 ± 36 | 16.45% | 10.66% | 2: 1, 4: 8, 8: 3 |
| W+jet | 4 | 4 | 5843 ± 36 | 16.38% | 10.49% | 4: all |
| Drell–Yan | `auto` | 1 | 2266 ± 8 | 3.35% | 0.11% | 1: 8 |
| Drell–Yan | `auto` | 4 | 2263 ± 7 | 3.53% | 0.11% | 1: 8 |
| Drell–Yan | 8 | 4 | 2268 ± 4 | 2.91% | 0.00% | 8: all |

The cohorts draw their points in another order, so the events, and the
folds that `auto` chooses, differ from those with `vector_size` = 1. They
agree statistically. With exactly 4 folds, 10.5 ± 0.4% of the S events are
negative, as with tiled folding at `vector_size` = 1 (10.3%) and not as
with the standard folding (12.6%). (The two W+jet runs at `vector_size` 4
share their points, so their signed cross sections are strongly
correlated.)

### W+jet offline, from fold dumps

These numbers come from a W+jet run with folding `4, 4, 4` and Born
spreading:
- MINT1 wrote the S weights of all 64 folds for 10,000 points per job, in 12
  jobs (`fold_dump.bin`).
- Any partition can be evaluated on these points.
- The H events of the same points complete the fraction.
- Learned partitions were fitted on the even points and evaluated on the odd
  ones.

The table gives the percentage of negative events, S and H together.

| Folds | Best standard | Quarter-shift φ (q) | Learned, ξ and y only | Learned, ξ, y and φ |
|---:|---|---|---:|---:|
| 1 | 21.35% (1,1,1) | | | |
| 2 | 19.09% (1,2,1) | 19.68% (1,1,2q); half shift 19.99% | 18.47% | 17.82% |
| 4 | 17.34% (2,2,1) | 17.62% (1,2,2q) | 16.76% | 16.02% |
| 8 | 16.47% (4,2,1) | 16.26% (2,2,2q); half shift 16.72% | 16.02% | 15.23% |
| 16 | 15.72% (4,4,1) | 15.48% (4,2,2q) | | |
| 64 | 14.72% (4,4,4) | | | |

Wherever φ is folded by 2, the quarter shift beats the standard half
shift, by 0.3 to 0.5 points. From 8 folds on, the best standard folding
includes a quarter-shift φ fold. Learned partitions of all three
coordinates gain about twice as much as learned partitions of ξ and y
alone. At 4 folds they come close to the standard 16-fold folding, and at 8
folds they beat it. Even 64 folds leave 14.7% negative events: H events,
and Born points whose S weight is negative in every tile, are out of reach
of any folding.

How the gain depends on the number of probes per job (training points at
64 folds; held out as above):

| Folds | Standard | 100 | 200 | 400 | 1000 | 4500 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 19.09% | 18.13% | 18.09% | 18.00% | 17.88% | 17.84% |
| 4 | 17.34% | 16.44% | 16.25% | 16.17% | 16.08% | 16.01% |

The default of 200 probes per job keeps most of the gain. Probes at points
that fail the cuts record nothing, so W+jet jobs record 140 to 185 probes.
They train on about 80 and validate on the others. The cost is 12,800 S
evaluations per job.

### Why the folding is always tiled

Before tiling became the only folding, standard and tiled foldings were
compared end to end at fixed foldings: W+jet, 3 seeds (271828, 314159,
161803), 50,000 unshowered events per run and Born spreading. The table
gives means over seeds.
- |σ| is the absolute cross section from MINT1. The signed cross sections
  agree within errors, so |σ| = σ/(1−2f) measures the negative fraction f
  with smaller errors than the event count does.
- "Events for equal precision" is (|σ|/|σ|_ref)², relative to the standard
  folding above it.
- CPU is the total over MINT0, MINT1 and event generation, and is comparable
  only within a block of rows that ran side by side.

| Folding | Setting | \|σ\| (pb) | Negative events | Negative S events | Events for equal precision | CPU |
|---|---|---:|---:|---:|---:|---:|
| 1,2,1 | standard | 9554 ± 31 | 18.71% | 15.83% | 1 | 1278 s |
| 1,2,1 | tiled | 9277 ± 34 | 18.08% | 14.17% | 0.943 | 1293 s |
| 2,2,1 | standard | 9063 ± 18 | 17.31% | 12.64% | 1 | 1485 s |
| 2,2,1 | tiled | 8763 ± 17 | 16.37% | 10.30% | 0.935 | 1622 s |
| | | | | | | |
| 1,1,2 | standard (φ+π) | 9823 ± 26 | 19.98% | 17.89% | 1 | 1678 s |
| 1,1,2 | quarter shift (φ+π/2) | 9710 ± 26 | 19.56% | 17.21% | 0.977 | 1685 s |
| 2,2,2 | standard (φ+π) | 8911 ± 7 | 16.70% | 11.38% | 1 | 2888 s |
| 2,2,2 | quarter shift (φ+π/2) | 8774 ± 9 | 16.13% | 10.19% | 0.969 | 2863 s |
| 4,2,1 | standard | 8848 ± 13 | 16.62% | 11.14% | 0.986 | 3012 s |

The next two rows ran side by side. The ratios are relative to 2,2,2
standard (φ+π) above.

| Folding | Setting | \|σ\| (pb) | Negative events | Negative S events | Events for equal precision | CPU |
|---|---|---:|---:|---:|---:|---:|
| 2,2,2 | tiled | 8605 ± 9 | 15.57% | 8.53% | 0.932 | 3302 s |
| 4,4,1 | standard | 8693 ± 26 | 15.87% | 9.76% | 0.952 | 5586 s |

- Tiling needs 6–7% fewer events for the same precision than the standard
  folding with as many folds. Its probes cost 2.7 to 5.8 s of CPU per job
  and the fit 0.2 to 0.4 s, about 45 s for the 12 W+jet jobs (3% of the
  run).
- At 8 folds, tiling beats the standard 16-fold folding at 59% of its CPU.
- The quarter shift of a standard folding needs 2–3% fewer events. The
  tiled fit has it among its candidates.
- With the probes the only cost, tiling costs nothing where it does not
  help. Top pair at 2,2,1 has |σ| = 1034 ± 1 pb with and without it; the
  probes take its CPU from 704 s to 789 s.
- Z+jet (48 jobs) gains somewhat less: 0.951 at 1,2,1 and 0.955 at 2,2,1,
  for probes of 5.3 s per job (4–5% of the run).

### S events against no folding

Folding only acts on S events. The table gives the negative fraction among
the S events of the LHE files of the runs above, against unfolded runs
(folding 1,1,1) with the same settings. The reduction is relative to the
unfolded fraction.

| Folding | Setting | W+jet | Z+jet |
|---|---|---:|---:|
| 1,1,1 | unfolded | 20.37% | 20.54% |
| 1,1,2 | standard (φ+π) | 17.89% (−12%) | 18.38% (−10%) |
| 1,1,2 | quarter shift | 17.21% (−16%) | 17.93% (−13%) |
| 1,2,1 | standard | 15.83% (−22%) | 16.80% (−18%) |
| 1,2,1 | tiled | 14.17% (−30%) | 15.23% (−26%) |
| 2,2,1 | standard | 12.64% (−38%) | 13.58% (−34%) |
| 2,2,1 | tiled | 10.30% (−49%) | 11.67% (−43%) |
| 2,2,2 | standard (φ+π) | 11.38% (−44%) | |
| 4,2,1 | standard | 11.14% (−45%) | |
| 2,2,2 | quarter shift | 10.19% (−50%) | |
| 4,4,1 | standard | 9.76% (−52%) | |
| 2,2,2 | tiled | 8.53% (−58%) | |

The standard errors are 0.05 to 0.2 points.
- The S events include the separately unweighted virtual-residual events
  (about 4% of them), which no folding changes.
- From the fold dumps, even 64 folds leave 6.5% of the S weight negative in
  W+jet (Born points negative in every tile), against 20.5% unfolded.
- Top pair has 0.8 to 3.1% negative S events unfolded (one seed is an
  outlier) and 0.6 to 0.75% with folding.

## Not adopted

- **A cost knob.** An earlier version had one run-card number for the CPU
  to spend, `negweight_cost`: it capped the folds at that number and set
  the threshold per doubling to 40%/cap (10% at the default 4). The switch
  is simpler: a number of folds when the cost matters, `auto` otherwise.
- **The same gain for every doubling.** With 5% per doubling and up to 64
  folds, W+jet needed 0.715 of the events for 2.46 times the CPU, worse
  than a mix of exactly 4 (0.731 at 1.72) and exactly 8 folds (0.705 at
  2.60) at the same CPU. A few large jobs folded 16 or 32 times for 5–6%
  per doubling, while each doubling nearly doubled their CPU. Lower
  thresholds fold more where it helps little: at 2.5% per doubling (up to
  16 folds), single top folded 11 of its 12 jobs twice, to save 3% of the
  events for 58% more CPU. The required gain now grows with the
  evaluations a doubling adds.
- **Untiled folding, and the quarter shift as an option.** Tiling beats both
  at the same number of folds, for probes that cost a few percent of the
  run, so `FoldTiling` and `FoldPhiQuarter` are no longer options. The quarter
  shift remains a candidate of the tiled fit.
- **Learned partitions of ξ and y only.** This was the first version: 16
  tiles and 500 probes of 16 folds. On W+jet it reduced |σ| by 1.5% at
  folding 1,2,1 and by 1.35% at 2,2,1, i.e. 3% fewer events for equal
  precision, at the same total CPU. The 64-tile version gains about twice as
  much for 1.6 times the probe evaluations.
- **Orbits of unequal size.** More folds where S is negative and fewer
  elsewhere were no better than equal orbits at the same number of
  evaluations.
- **One partition per process instead of per job.** For W+jet this was as
  good as per-job partitions, but per-job fits cost less than a second.
