# Real matrix elements of MC@NLO gathered over a whole batch (mg7 NLO outputs)

Base: `daa421bbb6`. Status: design; results are added below as they come.

## Aim

With `--me_exporter=mg7` and `vector_size` > 1, a draw (one MINT point of one lane) stopped at each real matrix element it asked for. It was parked, the other draws of the cohort ran up to their own next real, one wave evaluated at most one real per draw, and each draw was rebuilt (`update_fks_dir`, `initialize_fks_phase_space`, swaps of all its stores) to go on. A draw with R reals was activated R+2 times.

Now a draw writes the weight lines of its real with a placeholder, puts the request in the list of the cohort and goes on with the next FKS sector. After the last fold of the last draw, all requests are evaluated, one library call per real matrix element. The lines are filled when the draw closes, in the original order of the draws.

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

Some sectors draw random numbers (colour partner, starting scales, colour flow of the H event). The draws of a cohort took them interleaved, one sector stretch each per wave; now each draw takes all of its own in one go. So at `vector_size` > 1 the events of a given seed change. At `vector_size` 1 they do not.

Each draw still asks for the same numbers in the same order. The check of "same events" is therefore a replay: the previous code records the decisions of each job (`MG7_MC_DECISIONS=record`), the new one replays them, and grids, results and events must be byte-identical.
