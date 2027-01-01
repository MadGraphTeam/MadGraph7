# Real matrix elements of MC@NLO gathered over a whole batch (mg7 NLO outputs)

Base: `daa421bbb6`. Status: implemented and validated, see the end of the note.

## Aim

With `--me_exporter=mg7` and `vector_size` > 1, a draw (one MINT point of one lane) stopped at each real matrix element it asked for. It was parked, the other draws of the cohort ran up to their own next real, one wave evaluated at most one real per draw, and each draw was rebuilt (`update_fks_dir`, `initialize_fks_phase_space`, swaps of all its stores) to go on. A draw with R reals was activated R+2 times.

Now a draw writes the weight lines of its real with a placeholder, puts the request in the list of the cohort and goes on with the next FKS sector. After the last fold of the last draw, all requests are evaluated, one library call per real matrix element. The lines are filled when the draw closes, in the original order of the draws.

## Result

- CPU of a complete MC@NLO run at `vector_size` 16, no folding: −15 % for p p > e+ e- and p p > e+ e- j, −12 % for p p > t t~, −10 % for p p > t t~ j, −4 % for e+ e- > j j. In the grid and integration steps, a real batch holds 20 to 32 points instead of 7 to 16.
- Same events as the previous code when its random choices are replayed: byte-identical in 16 of 18 cells. The two others (grouped p p > e+ e- j) differ in the last digits, because of the choice of helicities on the first call of a library. Same rates.
- At `vector_size` 1, the default, nothing changes.
- Larger batches in event generation bring little more; the cap of 8 stays.
- One defect of the previous code found and fixed: the `<clustering>` line of FxFx events at `vector_size` > 1.

## Does anything need the value of the real before the draw closes?

Checked in the code for the default matching (`MCSubtractionAtFixedFlow = .true.`, `MCExplicitKLSum = .false.`):

| Reader | What it takes | Verdict |
|---|---|---|
| `compute_real_emission_prepare` | cuts, S function, damping probability | before the request; no value |
| `compute_real_emission_finish` | total and split orders | writes `wgt_me_real` and `amp_split`, then the lines |
| `assemble_real_emission` | `amp_split` × (S function, prefactor, g, damping) | only writes lines of type 1 and 11; everything but `amp_split` is known at the request |
| `add_wgt` | the weight | drops a zero, reports a non-finite value; all else (scales, momenta, flavours, filters) is known at the request |
| MC subtraction, G-function terms | nothing | they run before the real in each sector |
| `advance_native_flows` after the real | the non-finite flag | see "Non-finite values" |
| `wgt_me_real` | `add_wgt` only | set to 0 at the start of each sector, so no other sector sees it. The last one is seen by the line that `special_check_SoftSing` adds when the draw closes: it is restored there |
| `apply_born_spread_weight` | lines of type 2 | not the real |
| closing (PDF, sums, MINT) | all lines | after the filling |

So the gather is possible, and the real is even the last thing a sector computes.

It is not used, and the draw stops at each real as before, when:

- `MCExplicitKLSum = .true.`: the H weight of a sector is redistributed over the native histories with the sum of its lines, the real included;
- `MCSubtractionAtFixedFlow = .false.`: every Born flow asks for the same real, which the draw takes from its cache after the first one;
- `vector_size` 1: nothing is suspended there (`sigintF`), and nothing changes.

FxFx needs no exception: its scales are set before the request, and the next sector resets them.

## The lines

- **Which lines.** One line per coupling-order component and event type (H: type 1, S: type 11). A real does not fill every component of `amp_split`: the bridge knows the ones it can fill (`local_to_global` of `nlo_real_offload.f90`) and declares them once per FKS row, so no line is recorded for the others.
- **The placeholder is 1.** `add_wgt` applies its filters and stores 1, or the photon rescaling factor. The filling multiplies by the weight, computed by the same function as `assemble_real_emission`, in the same order of operations. The result has the same bits.
- **A component that turns out to be zero** had no line before. Its line is removed when the draw closes, and the later ones move up.

## Non-finite values

A NaN rejects the whole draw, all folds included. Before, the draw stopped at that sector. Now the later sectors have run when it is found, and the draw is rejected when it closes, by the same code (label 900 of `sigintF_advance`). The result is the same; the later sectors have used random numbers. A draw rejected for another reason drops its requests.

## Random numbers

Some sectors draw random numbers (colour partner, starting scales, colour flow of the H event). The draws of a cohort took them interleaved, one sector stretch each per wave; now each draw takes all of its own in one go. So at `vector_size` > 1 the random choices of a given seed change. At `vector_size` 1 they do not.

What this changes in the events of a seed (2000 events, previous code against new code, each with its own numbers):

| Process | Particles and momenta | Colour flow | Shower starting scale (`SCALUP`) | Grids |
|---|---|---|---|---|
| e+ e- > j j | all the same | all the same | 1680 others | byte-identical |
| p p > e+ e- | all the same | all the same | 1775 others | byte-identical |
| p p > e+ e- j | all the same | 157 others | 1440 others | the same, up to the first call (below) |
| p p > t t~ | 7 events others | 513 others | 1755 others | others: the choices enter the weights |

The rate at each seed is the same to the four digits printed, except for p p > t t~ j, where the choices move it by less than its error (seeds 42, 43, 44: 405.2, 386.3, 390.4 pb before; 402.2, 387.0, 390.7 pb after). For t t~ the two samples part at some seeds (43: most of 10000 events have other momenta), as the weights of the integration moved. Over the seeds of the timing runs (15000 to 40000 events per process), the distributions of the pair mass, pair and single pT, rapidity, jet pT, `SCALUP`, H/S fraction and incoming flavours agree, and so do the fractions of negative weights.

Each draw still asks for the same numbers in the same order. The check of "same events" is therefore a replay: the previous code records the decisions of each job (`MG7_MC_DECISIONS=record`), the new one replays them, and grids, results and events must be byte-identical.

## Where it is in the code

| File | Part |
|---|---|
| `mc_gathered_reals.f90` | the list of the cohort: `gather_native_real` (one request, its placeholder lines), `dispatch_gathered_reals` (all requests at once), `fill_gathered_reals` (at the closing), `drop_gathered_reals` (rejected draw), and `gather_native_reals`, which says whether this job gathers |
| `driver_mintMC.f`, `sigintF_advance` | label 225: gather and go on with the sector, or suspend as before; `ifl = 2`: fill the lines first |
| `mc_native_cohort.f90` | one dispatch between the last fold of the last draw and the first closing. The loop over the waves stays, for the draws that need the values |
| `fks_singular.f` | `record_real_emission` writes the placeholders; `real_emission_weight` is the formula shared with `assemble_real_emission` |
| `weight_lines.f` | `remove_weight_lines` |
| `mc_point_state.f`, bridge in `madmatrix/output.py` | the coupling orders that each FKS row can fill |

`MG7_MC_REAL_GATHER=0` makes the draws stop at each real as before, in the old order of the random numbers. It is for comparisons.

A real without a library (Fortran exporter) or that needs its diagram weights is evaluated at once, inside the draw, as before.

## Validation

Each cell compares complete runs of `launch` (grids, integration, 2000 events, seed 42) from the same compiled outputs, `vector_size` 16, `simd_256`:

- A: previous code, records its decisions;
- B: new code, replays them;
- C: new code with `MG7_MC_REAL_GATHER=0`, its own random numbers;
- D: new code, its own random numbers;
- E, F: previous and new code at `vector_size` 1.

"Identical" is the md5 of the event file without its header and of all `mint_grids`. Each row was run with flavour grouping on and off, and with helicity recycling of the real and Born on and off: four cells.

| Process | Rate, A | B = A | C = A | F = E |
|---|---|---|---|---|
| e+ e- > j j | 2.618 pb grouped, 2.610 pb ungrouped | identical, 4 of 4 | identical, 4 of 4 | identical, 4 of 4 |
| p p > e+ e- | 1853 pb (grouped only) | identical, 2 of 2 | identical, 2 of 2 | not run |
| p p > t t~ | 652.4 pb | identical, 4 of 4 | identical, 4 of 4 | identical, 4 of 4 |
| p p > e+ e- j | 159.9 pb grouped, 160.0 pb ungrouped | ungrouped: identical, 2 of 2; grouped: last digits, see "The first call of a real library" | identical, 4 of 4 | not run |
| p p > t t~ j | 405.1 pb grouped, 405.0 pb ungrouped | identical, 4 of 4 | identical, 4 of 4 | not run |

The same comparisons on arm64 (`simd_128`), 2000 events: e+ e- > j j grouped and ungrouped and t t~, identical. With folding 2,2,1 (1000 events, e+ e- > j j): B = A. With `MCExplicitKLSum = .true.` and with `MCSubtractionAtFixedFlow = .false.`: D = A, as these runs keep the previous path.

## The first call of a real library

A real library chooses its good helicities on the first 16 points it receives. A helicity is kept when it is above 1e-8/ncomb of the sum at one of them (`learn_good_helicities`, `sigmaKin_getGoodHel`; only an exact zero is dropped with a massive external leg). The points of the first call are evaluated with the choice made on that call.

A first wave often held one point; the first gathered call holds more. So a few more helicities can be kept from the start, and the first real of a job can move by a relative 1e-10 or so. Through the grids, this moves the last digits of everything that follows in that job.

Seen in p p > e+ e- j (all legs massless), in 1 of the 24 grid jobs: 1 real of the job moved, by 5.8e-11, in the first call. 10 of 2000 events had other last digits (at most 6e-7 of the event's energy), and none another particle. With the threshold set to 0 in the libraries of both versions, all 116975 reals of that job, its grids and its results are bit-identical.

This is a property of the library: any change of `vector_size` does the same.

The control on all of p p > e+ e- j: with the threshold at 0, the previous code gives exactly the events and grids that the new code gives with the normal threshold, with and without recycling.

## FxFx: the clustering written with an H event (fixed)

The comparison with FxFx merging (p p > e+ e- j, `ptj` 10) found a defect of the previous code. `event_clustering_H`, the `<clustering>` line of an H event, was one table for the whole job, while the draws of a batch take turns. With `vector_size` > 1 an H event could be written with the clustering of another draw. The step that joins the two leptons shows it, as its scale must be the mass or transverse mass of the lepton pair of the event:

| Run | H events with such a step | scale of their own leptons |
|---|---|---|
| `vector_size` 1, previous and new code | 653 | 649 |
| `vector_size` 16, previous code | 662 | 241 |
| `vector_size` 16, gathered reals, without the fix | 662 | 207 |
| `vector_size` 16, both codes with the fix | 663 | 658 |

The records are now swapped with the draw (`mc_shower_state.f`), as the colour and the shower scales of the event already were. S events, momenta, weights and rates were not affected. The fix is a commit of its own and is needed without the gathered reals too. `main` and the releases since v0.4.0 have the same table outside the draws (read in the code, not run there).

With the fix in both codes, the replay gives the same grids, rate (460.2 pb), particles, momenta, weights and scales. 2 of 2000 events have another label for the lepton pair in the `<clustering>` line, photon instead of Z. When several diagrams fit a clustering equally well, `set_cluster_conf` picks one with a counter of its calls. That is not a recorded random number, so it follows the order of the draws. At `vector_size` 1 the two codes are byte-identical with FxFx too.

## Unit tests

`tests/unit_tests/fks` and the NLO files of `tests/unit_tests/iolibs`: all pass but eight comparisons to reference files, which differ in the same way on `daa421bbb6`: `test_pptt_ewsudakovSA`, `test_ppzz_ewsudakov`, `test_pptt_fks_loonly` (reference files missing), `test_pptt_fksreal`, `test_pptt_fksrealew`, `test_ppw_fksall`, `test_tdecay_fksreal`, `test_wprod_fksew`. The reference files were not touched.

New: `test_mc_gathered_reals.py` (lines and bits against the direct path, zero and non-finite reals, order of the lines, every field of a line moves with it), a gathering cohort in `test_mc_native_scheduler.py`, the clustering records in `test_mc_shower_swap.py`.

## CPU before and after

Nodes with an AMD EPYC 9655, 16 cores, `simd_512`, `vector_size` 16, grouped outputs with helicity recycling, no folding. Before and after ran one after the other in the same job. Mean over 3 seeds (5000 events) for the processes with a jet and 4 seeds (10000 events) for the others. CPU seconds of all jobs of a run, grids, integration and events:

| CPU s, before → after | e+ e- > j j | p p > e+ e- | p p > t t~ | p p > e+ e- j | p p > t t~ j |
|---|---|---|---|---|---|
| **Total** | 4.0 → 3.8 | 14.2 → 12.0 | 28.1 → 24.7 | 248 → 209 | 1302 → 1166 |
| Real matrix elements | 0.0 → 0.0 | 0.5 → 0.4 | 1.0 → 0.9 | 20.2 → 13.4 | 126 → 107 |
| Weights and bookkeeping | 0.6 → 0.5 | 3.1 → 2.6 | 5.5 → 4.9 | 49.2 → 44.6 | 197 → 183 |
| Phase space | 0.4 → 0.4 | 2.4 → 2.3 | 3.2 → 3.2 | 46.3 → 45.8 | 110 → 109 |
| Clustering and merging | 0.1 → 0.1 | 0.7 → 0.7 | 1.8 → 1.7 | 20.7 → 20.3 | 82.2 → 80.1 |
| Cuts and jets | 0.3 → 0.3 | 0.5 → 0.4 | 0.5 → 0.5 | 29.2 → 28.1 | 73.0 → 69.4 |
| MC subtraction | 0.1 → 0.1 | 0.6 → 0.6 | 1.7 → 1.7 | 11.5 → 10.7 | 62.0 → 60.1 |
| FKS subtraction | 0.1 → 0.1 | 0.5 → 0.5 | 1.7 → 1.7 | 10.7 → 10.0 | 74.6 → 73.4 |
| Born matrix elements | 0.1 → 0.1 | 0.6 → 0.5 | 1.1 → 1.1 | 6.6 → 5.9 | 35.5 → 33.6 |
| Virtual matrix elements | 0.0 → 0.0 | 0.1 → 0.1 | 0.9 → 0.8 | 4.3 → 4.3 | 356 → 343 |
| PDFs | 0.0 → 0.0 | 0.8 → 0.7 | 1.5 → 1.5 | 8.6 → 8.4 | 49.7 → 50.4 |
| Scales and couplings | 0.0 → 0.0 | 0.6 → 0.6 | 1.5 → 1.4 | 8.3 → 8.0 | 38.7 → 38.8 |
| In none of the timers above | 2.3 → 2.2 | 3.6 → 2.4 | 7.2 → 4.8 | 30.1 → 7.8 | 83.0 → 4.2 |
| Draw switches (own counters) | 0.4 → 0.1 | 1.8 → 0.6 | 2.8 → 0.6 | 25.5 → 6.1 | 105 → 17.9 |
| **Change** | **−4.3 %** | **−15.4 %** | **−12.3 %** | **−15.5 %** | **−10.3 %** |
| Change, each seed | −2.6 −2.5 −2.5 −9.8 | −15.1 −14.6 −16.2 −15.9 | −12.7 −12.5 −12.3 −11.5 | −15.9 −15.7 −14.9 | −9.0 −10.1 −11.7 |
| Mean real batch, grids and integration | 16.0 → 31.9 | 15.3 → 20.4 | 16.0 → 27.4 | 6.7 → 19.9 | 12.6 → 29.5 |
| Mean real batch, event generation | 8.0 → 15.9 | 7.9 → 10.5 | 8.0 → 12.9 | 3.7 → 10.5 | 6.0 → 11.8 |

- "Draw switches" is the time in `activate_native_point` and `park_native_point`, measured with counters added to a copy of both codes. Most of it is in no timer of the code, the rest in "Weights and bookkeeping"; it is not a further contribution to the total.
- What is left of it: each draw is parked after its folds and activated once to close.
- The mean batch of a real grows because all sectors of all draws that need the same matrix element share one call. It can exceed `vector_size`.
- The nodes were shared: two runs that do the same work differed by 2, 3 and 11 % in p p > t t~ j. The change is about the same for all seeds, but its last digit means nothing there. The draw switches alone are 6.7 % of the CPU there.

`vector_size` is 1 by default (a hidden run-card parameter), and nothing changes there. The gain is for runs that set it.

## Larger batches in event generation

`nlo_gen_vector_size` 0 (auto) means 8 candidates on a CPU, capped by `vector_size`. The previous code held 4 to 8 points per real call there, the gather brings 10 to 16 with the same 8 candidates. Event-generation step alone, against the previous code:

| Event generation | e+ e- > j j | p p > e+ e- | p p > t t~ | p p > e+ e- j | p p > t t~ j |
|---|---|---|---|---|---|
| 8 candidates (auto): CPU | −0.9 % | −4.5 % | −8.4 % | −14.9 % | −10.1 % |
| 8 candidates (auto): points per real call, change in reals | 16, +0.0 % | 10, +0.0 % | 13, −0.4 % | 10, +0.0 % | 12, +2.0 % |
| 16 candidates: CPU | −5.8 % | −5.8 % | −7.9 % | −18.9 % | −10.2 % |
| 16 candidates: points per real call, change in reals | 32, +0.1 % | 21, +1.9 % | 26, +1.0 % | 21, +0.1 % | 24, +1.3 % |
| 32 candidates (`vector_size` 32): CPU | −2.9 % | −9.0 % | −8.6 % | −17.8 % | −6.8 % |
| 32 candidates (`vector_size` 32): points per real call, change in reals | 64, −3.2 % | 42, +1.0 % | 52, +1.7 % | 42, +3.9 % | 48, +0.6 % |

A larger width works, gives the same distributions, and halves the number of calls again. But the gain over 8 candidates is clear in p p > e+ e- j only (4 % of this step). The other differences are within the noise of these short steps, and up to 4 % more real matrix elements are evaluated for the same number of events. The cap is left at 8; `nlo_gen_vector_size` can be set in the run card.
