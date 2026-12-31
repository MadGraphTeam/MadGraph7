# SIMD in the loop reduction: which strategy

Study of 2026-12-31, on `7fe54cdf98`, with `p p > t t~ j` [QCD] as the reference. It follows `ninjars_simd_feasibility.md` (NinjaRS with one event per lane) and
`vninja_replay.md`. Nothing here changes the code of an output: the prototype is a patch beside this note.

## Answer

**One event per lane is possible.** The prototype gives today's bits in every lane, also for unstable events.

**It is not the best form. The best is one *integral* per lane**: a vector takes integrals with the same number of lines, rank and massless lines, from any event and any loop of
the page. One event per lane is a special case of it. A `g g > t t~ g` event has about 490 integrals, and one event alone puts 97 % of them in vectors. Lanes that take only events stay mostly
empty today, because a call has 1.5 to 3 virtuals. It is also the form a GPU needs: one kernel per kind of integral, over all the integrals of that kind.

**On a CPU the gain is modest, and the lanes are not the first thing to do.** On top of the current NinjaRS bridge the reduction is 1.06 to 1.36 times faster in `g g > t t~ g`, about 2 to 3 % of a `t t~ j` MC@NLO run.
Two reasons: NinjaRS already evaluates its numerators in vectors over the integrals of a batch, and after the lanes more than half of the time is the scalar integrals, their cache, copies and other overhead.

**Recommendation, in order:**

1. Install NinjaRS for the runs that need speed; it stays optional (the user, 2026-12-31). All the MC@NLO profiles of this branch were made with Ninja, one integral at a time. NinjaRS takes 30 to 45 % off the virtual.
2. A standalone C++ virtual (the user, 2026-12-31): speed up the virtual alone first, then move to MC@NLO.
3. Full vectors of virtuals from the integrator (its own session since 2026-12-31).
4. The scalar integrals: a list known at generation time instead of a cache.
5. The lanes of this note in the reduction. Before that, decide where the GPU code will live, since it settles in which language they are written.

## 1. Who does what

| Tool | Work | Where | Used by `p p > t t~ j` [QCD] |
|---|---|---|---|
| Ninja (library 6) | integrand reduction, C++ | HEPTools | **yes, whenever NinjaRS is not installed** |
| OneLOop | scalar integrals for Ninja, Fortran | with Ninja | the same |
| NinjaRS (8) | integrand reduction, Rust | upstream, through the bridge `vendor/ninjars` | when installed; it then comes first |
| oneloopmaster | scalar integrals for NinjaRS (tadpoles to boxes), Rust | upstream, inside the bridge | with NinjaRS. **It is not a reduction** |
| TIRust (9) | tensor reduction, Rust | upstream, through `vendor/tirust` | **no sample in any profile** |
| COLLIER (7), CutTools (1) | fallbacks for unstable points | HEPTools | about 0 |

`ninjars_install.default_reduction_library` returns `[8]` when NinjaRS is installed and the process has a Born, `[6]` otherwise.

**Vectorised today**

- *Numerator coefficients* (MadMatrix, C++): one event per lane, a page of up to one vector of events, each lane with its own helicity and flavour.
- *NinjaRS*: `Virtual::collectBatches` makes batches of up to 32 integrals with the same number of lines and rank, from all events of the page and all loops. The bridge evaluates their numerators
  at the cuts in AVX2 vectors. Cuts, bases, subtractions, residues and scalar integrals are scalar code.
- *Ninja, OneLOop, TIRust, COLLIER, CutTools*: nothing over events or integrals in our calls.

## 2. Where the time goes (measured)

MC@NLO, 30k events, Turin (EPYC 9655, 12 cores), `simd_512`, CPU seconds from the MadFlame profiles:

| | Ninja, `latest_new_3perf` | NinjaRS, `turin2_branch_born_nrs` (27 Dec) |
|---|---|---|
| Whole run | 1640 | 1487 |
| **Virtual** | **525 (32 %)** | **285 (19 %)** |
| Reduction algebra | 198 | 85 |
| Numerator at the cuts, inside the reduction | 185 | 41 |
| Scalar integrals and their cache | 67 | 93 |
| Numerator coefficients (MadMatrix) | 49 | 51 |
| Glue and stability test | 26 | 14 |
| Rescues, COLLIER, TIRust | about 0 | about 0 |

- **"About 20 % of the run" is right with NinjaRS.** With Ninja it is a third, and 42 % in `p p > t t~ j j` (`ttjj_new_1perf`).
- The two columns are different versions of the code. On the same day and version the virtual took 414 s with Ninja and 285 s with NinjaRS; over the timing runs of 27 Dec, 431 to 475 s against 249 to 267 s.
- The NinjaRS profile is older than the symmetric cache of 28 Dec. With its measured gain (x1.21 on the reduction, Zen 4) the virtual would be about 247 s, 17 % of the run (estimated).
- The virtual trick is outside these numbers: 3 to 9 s for its fits, under 1 % of the run. MadFlame files 48 s of the numerator under the real matrix elements, so its own figure for the virtual is lower (502 s).
- At fixed order the virtual weighs more: 44 % of the CPU of `t t~ j` with NinjaRS (`ninjars_simd_feasibility.md`, section 14).

**Limits that follow (Amdahl, on the estimated 17 %).** A virtual that costs nothing makes the run at most 1.2 times faster. The parts: algebra and numerator at the cuts 9 %, scalar integrals 4 %, numerator coefficients 3.5 %, glue 1 %.

**The scalar integrals are no longer the main part of the reduction.** Time of NinjaRS per integral when all scalar integrals are in the cache, against computing them:

| | `g g > t t~` | `g g > t t~ g` | `g g > t t~ g g` |
|---|---|---|---|
| Xeon Silver 4214 | 5.06 of 7.13 µs | 8.11 of 10.36 | 14.5 of 15.8 |
| EPYC 7452 (Zen 2) | 3.70 of 4.98 | 5.26 of 6.88 | 9.89 of 10.6 |

So computing them is 22 to 29 % of the reduction with 0 or 1 gluon and 7 to 8 % with 2. The lookups come on top.

**Unstable points.** In 636,742 virtuals of `t t~ j` none needed a rescue (earlier study). A vector whose lanes part for a rescue costs nothing here. For harder processes the flagged events have to be collected and sent on together.

## 3. How many events come together (measured)

Virtuals per call of the C++ library, `p p > t t~ j` MC@NLO, 2000 events, seed 42, one run each:

| `vector_size` | Grids (MINT0) | Envelope (MINT1) | Events (MINT2) |
|---|---|---|---|
| 16 | 3.3 | 1.6 | 6.3 |
| 64 | 9.1 | 2.3 | 6.3 |
| 256 | 27.5 | 8.2 | 6.2 |
| 1024 | 88 | 21 | 6.1 |

- **The integrator can already gather many virtuals**: only `vector_size` has to grow. The four cross sections agree (383 to 402 pb, errors 3 to 8).
- The run used Ninja, so its CPU per virtual says nothing about the batches of NinjaRS.
- A GPU needs thousands of integrals of one kind per call. One `t t~ g` event brings 490 in total, so some hundred events per call would do: within reach in the grids, not in the generation of events.

## 4. The strategies

| One lane is | Lanes filled | AVX2, AVX-512 | GPU |
|---|---|---|---|
| **an integral** (same lines, rank, massless lines; any event, any loop) | 97 % in vectors with one `t t~ g` event, 68 % with one `t t~` event, 100 % with four | measured, below | **yes**: one kernel per kind |
| an event (the same loop in every lane) | the number of virtuals per call: 1.5 to 3 of 4 or 8 | the same engine, emptier | yes, but many small kernels, one after another |
| a loop of one event | as the first line with one event | the same engine | too few integrals from one event |
| a cut, or a sample of the loop momentum | small and uneven numbers, and each stage needs the residues of the one before | not measured; it only reaches inside one stage | no |
| a helicity | one helicity per call in production (Monte Carlo) | nothing to fill, except for sums | no |
| a squared order | one in `t t~ j` [QCD] | nothing here; the first line uses them where they exist | no |

A hybrid is not needed: the first line already mixes events, loops and squared orders.

**Lanes that part.** The massless lines decide which branches the engine takes, so sorting by them removes the divergence from the algebra: 0 of the integrals had to be done again. The scalar integrals still part:
boxes with three massive propagators lose at 4 lanes (x0.67, `ninjars_simd_feasibility.md`, section 8). They need their own grouping, by kind and region.

**GPU evidence.** A Kokkos port of QCDLoop's scalar integrals, one kernel per topology, reports more than 100 times one Zen 2 core for the most expensive integrals, in double precision and with no cache
([arXiv:2610.12627](https://arxiv.org/abs/2610.12627)). We found no published integrand reduction on a GPU (one search, not exhaustive). MG5_aMC's NLO is being restructured for batches
in [arXiv:2602.09111](https://arxiv.org/abs/2602.09111).

## 5. The prototype

The vector engine of "step 4" (27 Dec, `ninjars_simd_feasibility.md`, section 12) on today's bridge. It takes the integrals of a batch sorted by their massless lines, fills the last vector of a group
with copies, and leaves single integrals to NinjaRS's engine. The assumption under test: lanes filled from loops *and* events beat today's code at the numbers of events we really have.

**Why step 4 was slower.** It made vectors of four *neighbours* in the batch, and neighbours come from different loops of one event. When their massless lines differed, all four went one by one to the scalar
engine, the slowest path: 96 % of the integrals in `t t~`, 69 % in `t t~ g`, 56 % in `t t~ g g`. Reproduced here: x0.66, x0.72 and x0.78.

**Time of the reduction**, µs per integral, 4 lanes, median of three, today's bridge and the prototype built for AVX2 (nodes shared with other work, one physical core per process):

| Events per call | | `t t~` | `t t~ g` | `t t~ g g` |
|---|---|---|---|---|
| 1 | Xeon Silver 4214 | 6.59 / 6.56 (x1.00) | 11.24 / 8.78 (x1.28) | 17.4 / 11.7 (x1.48) |
| | EPYC 7452 | 5.46 / 5.07 (x1.08) | 7.12 / 6.69 (x1.06) | 9.80 / 7.25 (x1.35) |
| 4 | Xeon Silver 4214 | 6.26 / 3.45 (x1.82) | 11.15 / 8.18 (x1.36) | 15.2 / 10.5 (x1.44) |
| | EPYC 7452 | 4.36 / 2.85 (x1.53) | 7.55 / 6.02 (x1.25) | 9.75 / 7.44 (x1.31) |
| 8 | Xeon Silver 4214 | 6.29 / 4.05 (x1.55) | 11.20 / 8.47 (x1.32) | 15.3 / 10.4 (x1.47) |
| | EPYC 7452 | 4.38 / 3.24 (x1.35) | 7.24 / 6.04 (x1.20) | 9.83 / 7.38 (x1.33) |

- Building today's bridge for AVX2, with no lanes, gives up to 1.12 of it. Against that build the lanes gain x1.06 to x1.28 in `t t~ g`.
- `t t~` is slower at 8 events than at 4: a batch of 32 cuts its groups unevenly. Batches made per kind of integral would avoid it.
- **8 lanes lose on this Xeon** (x0.94 in `t t~ g`), as in the earlier study. Zen 4 and Zen 5 are not measured: the nodes were full.
- The first build missed AVX2 in part of the engine: `std::array::from_fn` is compiled without it, and every vector operation inside became a function call. Building the whole bridge for AVX2 removes it, and the lanes are then 5 to 20 % faster (part of that is the scalar code). The replacement of
  `from_fn` alone (build A) was not separated from the noise between nodes.

**What is left** (`t t~ g`, EPYC 7452, 8 events, µs per integral; both built for AVX2 and profiled in one job, 6.6 and 5.9 in all):

| | Algebra | Numerator at the cuts | Scalar integrals | Their cache | Copies | Rest |
|---|---|---|---|---|---|---|
| No lanes | 2.5 | 1.6 | 1.0 | 0.4 | 0.3 | 0.9 |
| Lanes | 1.5 | 1.2 | 1.2 | 0.6 | 0.3 | 1.0 |

The algebra gains a factor 1.7 with 4 lanes, the numerator 1.3. The scalar integrals, their cache, the copies and the rest are now 3.2 of 5.9.

**Agreement.** The same bits and statuses as today's code in every integral of `t t~`, `t t~ g` and `t t~ g g`, for 1, 2, 4, 8 and 16 events per call, at 4 and 8 lanes. The same on two samples of events kept because they
failed the stability test: 61,740 integrals of `t t~ g` and 664,320 of `t t~ g g`. The bridge's 42 tests pass (7 are ignored).

**Not tested:** the prototype inside the C++ virtual or a run, Zen 4 and 5, ARM, processes with other masses than the top.

## 6. What it would bring to `t t~ j`

Estimates for MC@NLO, from the measured factors and section 2:

| Step | Factor | Run |
|---|---|---|
| NinjaRS instead of Ninja | the virtual 414 to 285 s (measured) | 1627 to 1487 s, 9 % (measured, one run each; 5 % over the timing runs) |
| Full vectors in the numerator coefficients | not measured | at most 3.5 % |
| Lanes in the reduction | x1.2 to x1.3 | 2 to 3 % |
| Scalar integrals in vectors, without a cache | x1.3 to x1.5 on them (earlier study) | about 1 % |

After the first step, all the SIMD work together brings at most 6 to 8 % of an MC@NLO run on a CPU. Fixed order gains more, since the virtual is 44 % there. **Its real purpose is the GPU**, where the reduction would otherwise be the one part left on the CPU.

## 7. Plan

Each stage can be stopped at, and has a test that decides on the next.

0. **NinjaRS in the runs.** It stays optional (the user, 2026-12-31, as in decision 26 of the reactivation plan): an output uses it when it is installed. So timings and profiles must say which library ran,
   and the other stages are measured with both. Ninja takes one integral at a time: stages 3 to 5 bring nothing to a run without NinjaRS, unless the engine of stage 5 is our own.
1. **Standalone C++ virtual.** `output standalone` is C++ for trees only; the C++ virtual runs in a test harness (`tests/input_files/loop_virtual_harness.py`). Make it an output, checked against MadLoop. Always time it with 1, 2 and 4 events per call beside
   full pages, or we tune a case that MC@NLO does not reach.
2. **Full vectors from the integrator.** Draw the number of virtuals per cohort in multiples of the vector, with the same probability for each event. In a toy with 8 lanes and 64 events (`lane_trick.py`) one decision for a whole vector is unbiased,
   but costs variance when the mean of (virtual − approximation) is not small: x1.5 at 0.3 of its spread, for 12 % of virtuals. Rounding the number costs nothing there, and x1.3 for 5 % of virtuals.
3. **Queues per kind of integral**, in `LoopVirtual.cc`: key (lines, rank, massless lines) instead of (lines, rank). No new engine is needed; it prepares stages 5 and 6.
4. **A list of scalar integrals per process.** The generator knows which external legs and masses every triangle and box has. It can number the distinct ones (about 120 boxes and 100 triangles per `t t~ g` event for both loop directions), evaluate them by kind over all
   events, and let the reduction read them by number. No hash, no tolerance of 1e-12, no copies of keys. The two loop directions keep separate lists, or the stability test no longer sees their errors.
   Test: at least the 0.5 to 0.6 µs of the lookups, with the same accuracy against quadruple precision.
5. **The engine with one integral per lane.** Test: x1.2 on the whole C++ virtual of `g g > t t~ g`, or stop.
6. **GPU.** The same engine with one integral per thread, the numerator before it, flagged events collected and sent to the CPU for the rescue.

**Decision needed before stage 5: where the engine lives.**

| | In NinjaRS and oneloopmaster (Rust) | In MadMatrix (C++, over its vector type) |
|---|---|---|
| CPU | the prototype is there | to be ported: about 2,800 lines here, plus the kernels of the scalar integrals |
| GPU | no realistic path that we know of | the same source, as our matrix elements |
| Upkeep | upstream, if the authors want it (nobody has asked them) | ours |
| Accuracy | their fixes come by themselves | bit-for-bit tests against NinjaRS |

If the GPU is a goal, the C++ side is the better investment, and the Rust lanes should then not be finished. NinjaRS is 0BSD, so a port is allowed; the bridge itself is GPL-3. NinjaRS would stay the scalar reference and the retry.

## Reproducing

In `loop_reduction_simd/`; the jobs, logs and libraries are in `/globalscratch/ucl/cp3/omatt/looplanes` on manneback.

- `lanes.patch`: the prototype, for `vendor/ninjars`; then `lanes8.sh vendor/ninjars` makes the 8-lane copy. `NINJARS_LANES=off|step4|mass` and `NINJARS_WIDTH=4|8` choose the code.
- `replay.patch`: for `../vninja_replay/replay.cc` (counts of the lanes, `--keep`). The recorded integrals are those of `vninja_replay.md`.
- `build.sbatch` (A: as it is, B: all for AVX2), `time_ab.sh`, `hard_ab.sh` (unstable events), `hits.sh` (scalar integrals from the cache), `perf.sh` and `perf_parts.py`.
- `profile_ninja.py`, `profile_ninjars.py`: the table of section 2 from a MadFlame sample. `vector_size.sbatch`, `virtuals_per_call.py`: section 3. `lane_trick.py`: the toy.
