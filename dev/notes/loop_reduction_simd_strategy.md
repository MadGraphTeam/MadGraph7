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
5. The lanes of this note in the reduction: in the standalone virtual of `g g > t t~ g` they give x1.2 to x1.3 on Zen 4 (section 9). Before that, decide where the GPU code will live, since it settles in which language they are written.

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

**Not tested:** the prototype in a run (inside the C++ virtual and on Zen 4: section 9), Zen 5, ARM, processes with other masses than the top.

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

0. **NinjaRS in the runs.** It stays optional (the user, 2026-12-31, as in decision 26 of the reactivation plan): an output uses it when it is installed, and `install looptools` installs it by default. So timings and profiles must say which library ran,
   and the other stages are measured with both. Ninja takes one integral at a time: stages 3 to 5 bring nothing to a run without NinjaRS, unless the engine of stage 5 is our own.
1. **Standalone C++ virtual: done, times in section 8** (`dev/plans/standalone_loop_virtual.md`). `output standalone` was C++ for trees only; the C++ virtual runs in a test harness (`tests/input_files/loop_virtual_harness.py`). Make it an output, checked against MadLoop. Always time it with 1, 2 and 4 events per call beside
   full pages, or we tune a case that MC@NLO does not reach.
2. **Full vectors from the integrator.** Draw the number of virtuals per cohort in multiples of the vector, with the same probability for each event. In a toy with 8 lanes and 64 events (`lane_trick.py`) one decision for a whole vector is unbiased,
   but costs variance when the mean of (virtual − approximation) is not small: x1.5 at 0.3 of its spread, for 12 % of virtuals. Rounding the number costs nothing there, and x1.3 for 5 % of virtuals.
3. **Queues per kind of integral**, in `LoopVirtual.cc`: key (lines, rank, massless lines) instead of (lines, rank). No new engine is needed; it prepares stages 5 and 6.
4. **A list of scalar integrals per process.** The generator knows which external legs and masses every triangle and box has. It can number the distinct ones (about 120 boxes and 100 triangles per `t t~ g` event for both loop directions), evaluate them by kind over all
   events, and let the reduction read them by number. No hash, no tolerance of 1e-12, no copies of keys. The two loop directions keep separate lists, or the stability test no longer sees their errors.
   Test: at least the 0.5 to 0.6 µs of the lookups, with the same accuracy against quadruple precision.
5. **The engine with one integral per lane.** Test: x1.2 on the whole C++ virtual of `g g > t t~ g`, or stop. **Passed by the prototype on Zen 4, and on a Xeon Silver 4214 only with the AVX2 backend (section 9).**
6. **GPU.** The same engine with one integral per thread, the numerator before it, flagged events collected and sent to the CPU for the rescue.

**Decision needed before stage 5: where the engine lives.**

| | In NinjaRS and oneloopmaster (Rust) | In MadMatrix (C++, over its vector type) |
|---|---|---|
| CPU | the prototype is there | to be ported: about 2,800 lines here, plus the kernels of the scalar integrals |
| GPU | no realistic path that we know of | the same source, as our matrix elements |
| Upkeep | upstream, if the authors want it (nobody has asked them) | ours |
| Accuracy | their fixes come by themselves | bit-for-bit tests against NinjaRS |

If the GPU is a goal, the C++ side is the better investment, and the Rust lanes should then not be finished. NinjaRS is 0BSD, so a port is allowed; the bridge itself is GPL-3. NinjaRS would stay the scalar reference and the retry.

## 8. Times of the standalone C++ virtual (stage 1)

`output standalone` of three processes, measured by its own check program (`./check_sa.exe perf --energy-max 2000 --repeat 5`): one thread on a Xeon Silver 4214 of manneback (job 12561722; pinned to a core, other jobs on the node), gcc 13.3, backend `simd_512`
(8 events in a vector), points between 1 and 2 TeV, no unstable point. **The library is Ninja 1.2.1 (6 in `MLReductionLib`) or NinjaRS (8, `vendor/ninjars` of this branch), named on each line**; the binary is the same. An output uses NinjaRS only if it is installed. CutTools and COLLIER were never needed.

Microseconds per event, median of 5 (spread below 2 %). **One helicity per event**, as in MC@NLO:

| Process | Library | 1 event per call | 2 | 4 | 8 | 32 | Parts at 8: numerator / reduction / glue |
|---|---|---|---|---|---|---|---|
| `u u~ > t t~` | Ninja | 206 | 179 | 165 | 159 | 159 | 6 / 130 / 23 |
| | NinjaRS | 207 | 161 | 137 | 119 | 119 | 7 / 88 / 24 |
| `d d~ > e+ e- g` | Ninja | 599 | 496 | 438 | 408 | 409 | 26 / 343 / 39 |
| | NinjaRS | 480 | 352 | 269 | 203 | 203 | 27 / 142 / 34 |
| `g g > t t~ g` | Ninja | 21380 | 19080 | 17890 | 17280 | 17290 | 550 / 15700 / 1020 |
| | NinjaRS | 11450 | 8930 | 7640 | 6950 | 6950 | 570 / 5460 / 920 |

**Sum over the helicities:**

| Process | Library | 1 event per call | 2 | 4 | 8 | 32 | Parts at 8: numerator / reduction / glue |
|---|---|---|---|---|---|---|---|
| `u u~ > t t~` | Ninja | 306 | 229 | 191 | 172 | 171 | 18 / 131 / 23 |
| | NinjaRS | 305 | 210 | 162 | 132 | 132 | 19 / 88 / 25 |
| `d d~ > e+ e- g` | Ninja | 2021 | 1208 | 797 | 589 | 589 | 204 / 346 / 39 |
| | NinjaRS | 1910 | 1065 | 625 | 382 | 382 | 205 / 143 / 34 |
| `g g > t t~ g` | Ninja | 138000 | 77400 | 47000 | 31800 | 31900 | 15100 / 15700 / 1030 |
| | NinjaRS | 128500 | 67200 | 36700 | 21400 | 21500 | 15300 / 5220 / 940 |

*Numerator*: the coefficients and the Born. *Reduction*: the calls of the library, with its scalar integrals (they are inside the library and not split here; section 4 has them for NinjaRS). *Glue*: the rest. The parts come from runs with the timers on.

What it says:

- **The numerator always costs a whole vector.** One event per call takes the time of eight, so its cost per event falls as 1/n up to 8. There is nothing to gain beyond 8.
- **One helicity, `g g > t t~ g`, NinjaRS: 11.5 to 6.9 ms from 1 to 8 events, x1.65** (Ninja x1.24). The numerator is 84 % of that gain; the reduction itself is 6 % faster. This is what stage 2 can win at most for this process on this CPU.
- **NinjaRS instead of Ninja, 8 events: x1.33, x2.0 and x2.5** on the whole virtual of the three processes, for one helicity. In `d d~ > e+ e- g` and `u u~ > t t~` its reduction needs full calls (x1.5 and x1.4 from 1 to 8 events); in `g g > t t~ g` one event is already nearly enough (x1.06).
- **With the reduction by NinjaRS and full vectors**, one helicity of `g g > t t~ g` is 8 % numerator, 79 % reduction, 13 % glue. The sum over the helicities is 71 % numerator: one numerator per helicity, but one reduction for all.
- Points at one energy share scalar integrals: at 1 TeV only (job 12561576) NinjaRS is 6 to 9 % faster in `u u~ > t t~`, and nothing else moves by more than 1.5 %. So measure with `--energy-max`.

Ninja and NinjaRS agree on 200 points of each process within their accuracy (largest difference 1.6e-7, at a point of accuracy 6e-5).

## 9. The prototype in the standalone C++ virtual

`lanes.patch` linked into the outputs of section 8, 4 lanes unless said, the bridge built for AVX2, NinjaRS first in `MLReductionLib`. Whole virtual, one helicity per event, points between 1 and 2 TeV, one thread; microseconds per event of
today's NinjaRS, then the factor of the prototype. Median of three rounds with the variants in turn on one core (range of the rounds up to 4 % on the Xeon and 6 % on Zen 4, both busy nodes; up to 9 % for 8 lanes).

| Process | CPU, C++ backend | 1 event per call | 2 | 4 | 8 | 8 lanes, 8 events |
|---|---|---|---|---|---|---|
| `g g > t t~ g` | EPYC 9534 (Zen 4), `simd_512` | 5290, **x1.20** | 4280, x1.26 | 3810, x1.27 | 3580, **x1.32** | x1.30 |
| | EPYC 9534, `simd_256` | 4510, x1.23 | 3980, x1.30 | 3640, x1.31 | 3630, x1.31 | x1.31 |
| | Xeon Silver 4214, `simd_256` | 8710, x1.22 | 7570, x1.28 | 6930, x1.31 | 6930, x1.31 | |
| | Xeon Silver 4214, `simd_512` | 11530, x1.04 | 9040, x1.02 | 7680, x1.02 | 6990, **x1.00** | x0.94 |
| `d d~ > e+ e- g` | EPYC 9534, `simd_512` | 187, x1.15 | 134, x1.30 | 104, x1.39 | 90, x1.37 | x1.49 |
| | Xeon Silver 4214, `simd_512` | 481, x1.11 | 352, x1.26 | 270, x1.32 | 205, x1.16 | x1.19 |
| `u u~ > t t~` | EPYC 9534, `simd_512` | 81, x1.06 | 62, x1.31 | 52, x1.50 | 47, x1.48 | x1.52 |
| | Xeon Silver 4214, `simd_512` | 208, x0.99 | 162, x1.27 | 138, x1.44 | 119, x1.35 | x1.38 |

- **It passes the test of stage 5** (x1.2 on `g g > t t~ g`) on Zen 4, just so with one event per call, and on the Xeon with an AVX2 C++ side. The reduction alone gains x1.31 to x1.39 on Zen 4.
- **Building the bridge for AVX2, without lanes,** is x1.08 of it on Zen 4 (x1.05 on the Xeon). The lanes themselves are x1.11 (one event, Zen 4) to x1.24 (8 events, Xeon).
- **It gains nothing on the Xeon next to AVX-512 code.** The profile shows NinjaRS's own work about 25 % cheaper, and the code around it (glue, `hypot`, scalar integrals), which does the same work, slower by as much. The clock is part of it: 1.99 GHz without the
  lanes and 1.79 with them, 36 and 60 % of the cycles at the lowest level (`core_power.lvl2_turbo_license`), against 2.35 GHz in the replay, which has no AVX-512 code and gains x1.25 on the same node. The rest is not explained.
  The top width of the card, which an NLO run sets to 0, changes nothing.
- **On this Xeon the AVX2 backend is the better one with NinjaRS even without lanes:** 8710 against 11530 us with one event per call, 6930 against 6990 with 8, and 19100 against 21500 for the sum over the helicities. On Zen 4 `simd_512` is better for the sum (9110 against 10080) and equal for one helicity
  with 8 events. The outputs choose `simd_512` on both.
- **Sum over the helicities** (`g g > t t~ g`, 8 events): x1.09 on Zen 4, x1.10 on the Xeon with AVX2, x1.00 with AVX-512: the numerator dominates there.
- **Same bits** as today's NinjaRS in every variant, on both CPUs: 20000 points of `u u~ > t t~`, 10000 of `d d~ > e+ e- g`, 1000 of `g g > t t~ g`. None needed a rescue.

Jobs 12562802, 12562863, 12562868, 12562883 and 12562925 on manneback (mb-cas210), 8483123 on lemaitre4.

## Reproducing

Section 8: `loop_reduction_simd/standalone_times.sbatch`, with the archive of this branch; the logs are in `/globalscratch/ucl/cp3/omatt/loopsa`.

Section 9: `standalone_lanes.sbatch` builds and times (`standalone_lanes.sh`), `standalone_lanes_avx2.sbatch` builds the AVX2 C++ side, `standalone_lanes_one.sbatch` times one process, `standalone_lanes_zen4.sbatch` times the
copied binaries on lemaitre4, `standalone_lanes_clock.sbatch` counts the clock, `standalone_lanes_table.py` makes the table.

In `loop_reduction_simd/`; the jobs, logs and libraries are in `/globalscratch/ucl/cp3/omatt/looplanes` on manneback.

- `lanes.patch`: the prototype, for `vendor/ninjars`; then `lanes8.sh vendor/ninjars` makes the 8-lane copy. `NINJARS_LANES=off|step4|mass` and `NINJARS_WIDTH=4|8` choose the code.
- `replay.patch`: for `../vninja_replay/replay.cc` (counts of the lanes, `--keep`). The recorded integrals are those of `vninja_replay.md`.
- `build.sbatch` (A: as it is, B: all for AVX2), `time_ab.sh`, `hard_ab.sh` (unstable events), `hits.sh` (scalar integrals from the cache), `perf.sh` and `perf_parts.py`.
- `profile_ninja.py`, `profile_ninjars.py`: the table of section 2 from a MadFlame sample. `vector_size.sbatch`, `virtuals_per_call.py`: section 3. `lane_trick.py`: the toy.
