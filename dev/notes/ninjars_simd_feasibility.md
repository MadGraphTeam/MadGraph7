# NinjaRS with one event per SIMD lane: feasibility study

2026-12-24, extended 2026-12-25 with vector master integrals and current upstream (sections 8 and 9).
Pinned sources: NinjaRS `ac66cf6c55`, oneloopmaster `07fc754f`, bridge `vendor/ninjars`,
consumer: the C++ virtual of phase 3d (`LoopVirtual.cc`, not yet on main). "Measured" and
"estimated" are kept apart throughout.

## Answer

**Yes, it is feasible, and one event per lane is the right form.** A prototype of the whole
double-precision reduction (rank up to n+1) with one phase-space event per lane gives, on real calls
recorded from `u u~ > t t~` and `g g > t t~ g`, results equal **bit for bit** to today's scalar code in
every lane, at 1, 2, 4 and 8 lanes.

**SIMD alone gains less than hoped, because 40 % (uu) to 49 % (gg) of the reduction time is in the
master integrals**, which are scalar in this table. They have a cheaper cure that is not SIMD: NinjaRS has no cache of master integrals, and in
`g g > t t~ g` it computes each one about 8 times per event.

| Step (Cascade Lake, AVX2) | Reduction, uu / gg (measured) | Whole C++ virtual, uu / gg (estimated) |
|---|---|---|
| Rebuild the bridge for AVX2, nothing else | x1.05 / x1.14 | x1.04 / x1.12 |
| Cache of masters, no SIMD, today's build | x1.23 / x1.38 | x1.16 / x1.31 |
| 4 events per vector, scalar masters | x1.84 / x1.74 | x1.50 / x1.57 |
| 4 events per vector and a cache by exact arguments | x2.1 / x2.5 | x1.6 / x2.0 |
| **4 events per vector and the cache** | **x2.7 / x2.9** | **x1.9 / x2.3** |

All factors are against the bridge as it is installed today (built for SSE2). The estimates apply the
measured reduction gain to phase 3d's measured time per point. "The cache" also uses the symmetries of C0 and D0, which
changes the rounding of some masters: its accuracy was **not checked** here. It was on 2026-12-28 (`vninja_replay.md`): safe if the two loop directions do not share them, and it is built that way (section 14).
The cache by exact arguments does not have this question. The timed build differs from the bit-for-bit one in one function (`hypot`, section 5).

**The masters can run in vectors too, but they come last** (section 8). Tadpoles, bubbles and most triangles gain 1.5 to
3.4 at 4 lanes. Boxes with three massive propagators lose. On top of the cache by exact arguments, vector masters
would bring the reduction from x2.2 to x2.8 (uu) and from x2.5 to x2.8 (gg) (estimated).

**Recommendation: worth a phase of its own, in this order.**

1. Move the pins to current upstream, whose numerator already has run-time AVX2 and AVX-512 (section 9), with a limit on
   the width set by the bridge. Not alone: with one event per call it is slower than our pin.
2. The batch call in the C ABI, and `Virtual::pass` over a vector of events.
3. The cache of masters, by exact arguments. Independent of SIMD, useful to MadLoop too.
4. The vector engine for cuts, residues and subtractions, in NinjaRS.
5. Vector masters in oneloopmaster, only where they are faster than the scalar kernel, and only if the masters still take
   more than a third of the virtual.

**Steps 1 and 2 are written and tested (2026-12-25, section 10).** The C++ virtual is 1.12 to 1.25 times faster. The new pin
makes MadLoop's Fortran 5 to 8 % slower; it is kept, because runs switch to the C++ virtual in the same merge.

**Step 3 is written and tested (section 11).** It brings another 1.22 in `g g > t t~ g`, 1.05 in two other processes and nothing
in `d d~ > e+ e- g`.

**Step 4 was written, and is slower in three of four processes (section 12): left out.**

**The mg7 runs use the batches since 2026-12-27 (section 13)**: the UMAMI library of the virtual hands the events of a page together.

**The cache uses the symmetries of the triangles and boxes since 2026-12-28 (section 14)**: `g g > t t~ g` evaluates 120 boxes per event instead of 267. The C++ virtual takes
18 % less time there (x1.22), 9 % less in `g g > e+ e- q q~`, and about the same in the simple processes (-2 to +3 %). NinjaRS must be installed again (bridge ABI 6).

**If step 4 is taken up again,** first a profile, then a question to the authors of NinjaRS and oneloopmaster:
would they take an engine and kernels generic over the number type (`f64` or a vector of `f64`)? That avoids a second
copy, here or there. Nobody has contacted them yet.

## 1. Where the time goes

### The virtual (measured, phase 3d executable, SIMD backend, 4 lanes)

| Process | C++ virtual | Reductions | Calls per point | Share of the reductions |
|---|---|---|---|---|
| `u u~ > t t~` | 87 µs | 71 µs | 16 | 81 % |
| `g g > t t~ g` | 9.0 ms | 8.2 ms | 544 | 91 % |

A call is one loop group, one squared order and one loop direction. In `g g > t t~ g` the rank-4
pentagons are 48 calls of 544 and 41 % of the reduction time; the rank-3 boxes are 30 %.

### One reduction (measured, today's SSE2 build, µs per call)

| Loop | Total | Numerator at the cuts | Masters | Rest: cuts, residues, subtractions, rational terms |
|---|---|---|---|---|
| Bubble, rank 2 | 1.5 | 33 % | 22 % | 45 % |
| Triangle, rank 2 (uu) | 3.7 | 23 % | 35 % | 42 % |
| Box, rank 2 (uu) | 8.0 | 15 % | 50 % | 35 % |
| Box, rank 3 (gg) | 21.4 | 22 % | 54 % | 24 % |
| Box, rank 4 (gg) | 29.9 | 49 % | 28 % | 23 % |
| Pentagon, rank 4 (gg) | 67.7 | 27 % | 55 % | 18 % |
| **All calls of a uu event** | 3.98 | 21 % | 40 % | 40 % |
| **All calls of a gg event** | 14.2 | 27 % | 49 % | 24 % |

Method: the numerator and master values are recorded, then replayed, and the times subtracted. "Masters"
includes the staging of the requests.

`perf` on the real executable is consistent with this and splits the rest (percent of the NinjaRS time, uu / gg):
masters with the C library's mathematical functions 40 / 48, numerator 18 / 26,
cut bases and spinors 7 / 4, box, triangle and tadpole stages 12 / 8, bubble stage 10 / 6, generated subtractions
2 / 4, contraction with the masters and rational terms 6 / 3, our bridge 3 / 1.

**Overhead.** The bridge, FFI and Fortran layer cost 0.4 µs (uu) to 0.8 µs (gg) per call: the difference
between the wrapped call in the executable and the same call replayed. There is no worker thread in
this path: it serves only 256-bit arithmetic and separate UV or IR poles. The allocations are per
(n, rank), once.

### What is vectorised in the pinned version

Nothing over events (current upstream: section 9). Upstream's `FastInput` already takes a **batch of independent events** (its "lanes"),
each with its own momenta, masses, scale, coefficients and status. But every stage loops over them with
scalar code, and our bridge always passes one. A batch of 8 through today's upstream code gives x1.15 (gg)
to x1.2 (uu), by saving set-up work.

## 2. Part by part: can it run one event per lane?

| Part | One event per lane? | Branches that depend on the event |
|---|---|---|
| Numerator (tensor contraction, expansions) | Yes, straight-line code | None |
| Cut bases | Yes, with selects | Massless legs: a property of the loop, the same in all lanes. Spinors: four sign cases that do differ, all the same formula with swapped entries |
| Box solutions, residues, polynomial divisions, generated subtractions | Yes | Complex square root: select |
| Stability checks (Gram, uncut denominators) | Yes, as a mask of failed lanes | A failed lane is masked, the others go on |
| Tadpoles: choice among 3 fixed bases | Yes, select | The first basis was taken in every recorded call |
| Box conditioning screen (rank n and more) | Screen yes, its follow-up no | The lane is flagged for the scalar engine. Never happened in the recorded calls |
| Contraction, rational terms | Yes | A massless bubble with k²=0 is skipped: a property of the loop |
| **Master integrals** | **Yes, with a vector number type; no gain yet for the massive boxes** | See below and section 8 |
| Rank n+2 (separate engine) | Not studied; keep it scalar | |

**Masters.** `evaluate_batch` of oneloopmaster is a scalar loop. C0 and D0 are 89,000 lines of generated code
with about 6,800 `if`s, plus logarithms and dilogarithms. The case is chosen from the zeros of the masses and
invariants, which are the same for all events. In the recorded calls the signs of the invariants and
their position with respect to the thresholds also agreed in **100 %** of the groups of 4 and 8 events, as did
the sign of the Källén function. This is a property of these two processes: every threshold in the loops is
also one of the external state. Loops with heavier internal particles will differ between events. The inner
branches (order of roots, arguments of the dilogarithms) do differ: section 8 counts them.

## 3. What stays per event

- **Loop-direction test**: not an obstacle. It is a second reduction of the same loops with the momenta in
  another order, the same for all events. Both passes run in vectors, and the accuracy is computed per lane.
- **Compensated DP retry, other libraries, quadruple-precision rescue**: these stay scalar, for one event at a time.
- **One unstable lane does not disturb the others**: in the prototype the healthy neighbours of a failing lane
  stay equal bit for bit. The page finishes, then the flagged events go through today's
  `Virtual::evaluateCall`, entered at its retry.
- **Cost of the unstable events**: no retry in 40,000 points of uu and 400 of gg at `MLStabThres` 1e-3
  (measured). At the up to 7 flagged points per 1000 of the NinjaRS paper, the scalar retries would add about
  2 % (estimated). With a threshold of 1e-12, as in phase 3d's stress test (about 80 retries for 4000 points of uu),
  it is still a small part.
- **Lost lanes**: events of a vector must share the flavour row, so the last vector of each row is partly
  empty. It costs at most (lanes - 1) events per row and page.

## 4. Upper bounds (estimated from the profile)

Perfect vector code for everything except the masters, uu / gg. The whole virtual includes the 23 µs (uu) and
1.3 ms (gg) spent outside the reduction itself.

| Lanes | Masters | Reduction | Whole virtual |
|---|---|---|---|
| 2 (NEON) | scalar | x1.4 / x1.3 | x1.3 / x1.3 |
| 2 (NEON) | cached | x1.9 / x2.1 | x1.5 / x1.8 |
| 4 (AVX2) | scalar | x1.8 / x1.6 | x1.5 / x1.5 |
| 4 (AVX2) | cached | x2.7 / x2.9 | x1.9 / x2.3 |
| 4 (AVX2) | cached and vectorised | x4.9 / x5.5 | x2.4 / x3.4 |
| 8 (AVX-512) | scalar | x2.1 / x1.8 | x1.6 / x1.6 |
| 8 (AVX-512) | cached | x3.4 / x3.6 | x2.1 / x2.6 |
| 8 (AVX-512) | cached and vectorised | x9.8 / x11 | x2.9 / x4.6 |

The "cached and vectorised" rows assume perfect vector masters. The kernels of section 8 are far from that in gg.

The prototype reaches the "4 lanes, cached" row, although its algebra goes 2.8 times faster and not 4: the AVX2
build also speeds up the scalar part.
Without the cache, no number of lanes can bring the reduction above x2.5 (uu) or x2.0 (gg).

## 5. The prototype

A rewrite of the rank ≤ n+1 fast engine with a vector number type, same operations in the same order, masks
instead of branches. 740 lines written by hand, 100 lines of vector arithmetic, and 1,900 lines
obtained by substituting the types in upstream's generated files. The masters are upstream's, called lane by lane.

### Correctness (measured)

| Check | Result |
|---|---|
| 161,024 calls of gg (296 events) and 47,872 of uu (2,992 events), at 1, 2, 4, 8 lanes, SSE2, AVX2 and AVX-512 builds | Every lane equal bit for bit to the scalar engine, all statuses equal |
| The scalar engine against the values recorded in the executable | Finite part identical in all calls |
| One bad lane per vector (NaN coefficient, degenerate momenta, infinite momentum), at 4 and 8 lanes | Same status as the scalar engine; all other lanes equal bit for bit |
| Random coefficients of rank n+1; complex masses | Equal bit for bit |

Bit equality needs the C library's `hypot`, one lane at a time. The timings use a square root instead: then 98 % (gg)
to 99.5 % (uu) of the results are still identical, and the worst relative difference is 4e-9, in one of the
two gg calls (of 34,816) that differ by more than 1e-9.

### Time (measured, µs per call averaged over an event; one core)

The cache rows come from a second job on another node of the same model; the baselines of the two agree within 2 %.

| | uu, Xeon Silver 4214 | gg, Xeon | uu, EPYC 9534 | gg, EPYC |
|---|---|---|---|---|
| Scalar, as installed (SSE2) | 3.98 | 14.2 | 2.66 | 8.81 |
| Scalar, AVX2 build | 3.78 | 12.5 | 2.44 | 7.74 |
| Scalar, AVX2 build, cache | 3.00 | 8.78 | 2.06 | 5.62 |
| 2 lanes, SSE2 | 2.84 | 11.0 | 1.81 | 6.62 |
| 4 lanes, AVX2 | 2.14 | 8.16 | 1.31 | 4.96 |
| 8 lanes, AVX-512 | 2.96 | 11.4 | 1.20 | 4.81 |
| **4 lanes, AVX2, cache** | **1.45** | **4.87** | 1.03 | 3.05 |
| **8 lanes, AVX-512, cache** | 1.93 | 6.52 | **0.83** | **2.85** |

- At 4 lanes with AVX2 (gg) the numerator goes 2.8 times faster and the rest of the algebra 2.8 times, against the
  scalar AVX2 build. The gain on the numerator falls with the rank (3.9 for the rank-2 box, 2.4 for the rank-4 box).
- **AVX-512 is slower than AVX2 on this Xeon**: the clock drops to 1.98 GHz, against 2.56 GHz with AVX2 and
  3.1 GHz in the masters (measured with `perf stat`), and the scalar masters pay for it. On the EPYC (zen4) 8 lanes are
  the fastest, by 3 to 24 % over 4 lanes. The width must be a choice per CPU, not "the widest".
- Fused multiply-add gives 1 to 2 %, and breaks bit equality with the scalar code. Not worth it at first.
- Transposing the inputs into lanes costs 0.03 to 0.04 µs per call, not included above: below 2 %.

### The cache of masters (measured)

| | Requests per event | Distinct, exact arguments | Distinct, up to the symmetries of C0 and D0 |
|---|---|---|---|
| uu | 76 | 29 | 18 |
| gg | 4234 | about 800 | about 500 |

Both loop directions are counted together. The second pass asks partly for the same integrals, as with Ninja,
whose cache MadLoop clears once per event (`ninja_clear_integral_cache` in `loop_matrix_standalone.inc`).

- With exact arguments only, the gg reduction goes x1.25 (SSE2) instead of x1.38, and x2.5 with 4 lanes instead of
  x2.9. By construction it returns the same bits.
- Using the symmetries changes the rounding of some masters. **Its accuracy was not checked**; that must be done
  before it is adopted.
- The test events all have the same collision energy, which lets different events share masters. For these timings each
  event was given its own µ², so only sharing within an event counts.

### Limits of the study

- The gains for the whole virtual are estimates; no vector engine was linked into the C++ virtual.
- Two processes, QCD with one mass. No loop-induced process, where the numerator weighs more, and no rank n+2.
- The follow-up of the conditioning screen never ran, neither on recorded nor on synthetic calls.
- NEON was not timed; its row in section 4 is an estimate.

## 6. Interface and work

### C ABI (added next to the existing calls, which do not change)

```c
/* The vector width this library uses on this CPU (1, 2, 4 or 8). */
int32_t ninjars_dp_lanes(void);

/* One loop, `lanes` events. Same n, rank and zero masses in all of them. Arrays: the lane is the
 * fastest index. status[l] is per event; the results of a failed lane are left unchanged. The return value is
 * NINJARS_ERROR only for bad arguments. */
int32_t ninjars_evaluate_dp_batch(ninjars_context *context, int32_t n, int32_t rank, int32_t lanes,
    const double *coefficients,   /* [count][2][lanes] */
    const double *s_matrix,       /* [n*n][lanes]      */
    const double *momenta,        /* [n][4][lanes]     */
    const double *masses,         /* [n][2][lanes]     */
    const double *scale_squared,  /* [lanes]           */
    double *laurent,              /* [3][2][lanes]     */
    int32_t *status, int32_t pole_mode);

/* Forget the cached masters: at the start of an event or of a vector of events. */
int32_t ninjars_clear_masters(ninjars_context *context);
```

There is no accuracy per lane: NinjaRS has none to give. MadLoop's accuracy comes from comparing the two loop
directions, in the caller. The Fortran module `mninjars` gets the same routine with
`real(c_double) :: coefficients(lanes,2,count)` and `integer :: status(lanes)`.

### Who changes what

| Where | Change | Rough size |
|---|---|---|
| NinjaRS, upstream | Engine, bases and tensor code generic over the number type, instead of a second copy; the two generators (`generate_jets.py`, `translate_subtractions.py`) emit generic code | About 4,000 lines of existing code touched (without the generated files), mostly types. The hard part, branches into masks, is about 700 lines and is written in the prototype |
| NinjaRS, upstream, or the bridge | Cache of masters around `FastMasters` | About 150 lines, plus tests |
| oneloopmaster, upstream | Vector number type (290 lines in the prototype), masks in the generator `generate_native.rs` and in the hand-written dilogarithm (about 120 lines), a vector copy of the bubble kernel | About 1,000 lines |
| `vendor/ninjars` | Batch call, cache reset, AVX2/AVX-512 versions chosen at run time, ABI version 5 | About 400 lines, plus tests |
| `mninjars.f90`, `LoopNinjaRS.f90` | The batch routine | About 80 lines |
| `LoopVirtual.cc` | `pass` and the NinjaRS branch of `reduce` over a vector of events; accuracy per lane; flagged lanes to `evaluateCall` | About 300 lines |
| MadLoop (Fortran) | Nothing for the vectors (one event at a time); it gains from the cache with one call per event | About 5 lines |

The prototype uses `std::simd`, which stable Rust does not have. The `wide` crate, already in
the bridge's `Cargo.lock` through Symbolica, or `core::arch` would replace its 100 lines of vector arithmetic.

If upstream does not want the generic engine, it can live in our bridge as a second engine, as in the prototype. It
works, but every upstream fix must then be made twice; the bit-for-bit comparison would catch a missed one.

## 7. Alternatives

| Form | What it gives | Verdict |
|---|---|---|
| **One event per lane** | x1.7 to x1.8 on the reduction at 4 lanes, x2.7 to x2.9 with the cache (measured) | The best. Full vectors, any process |
| Lanes = loops of one event with the same n, rank and masses | Vectors filled at 36 to 40 % in uu and 76 to 87 % in gg at 4 lanes; 18 to 20 % and 53 to 71 % at 8 (counted) | Useless for simple processes, always behind events. Only advantage: it works for one event, so also in MadLoop |
| Lanes = squared orders of one loop | 16 calls have 13 different kinematics in uu, 544 have 386 in gg (counted): 1.2 to 1.4 orders per loop | Too few to fill a vector. The cache takes most of what they share |
| Lanes = cuts or sample points of one loop | Not measured. The cuts of one level mix different sets of uncut denominators, and Laurent expansions replace most sample points | Not worth it |
| Threads over events | One context per thread is enough. Today `mninjars.f90` keeps one per process, and each call locks it | Independent of SIMD; the two gains multiply. No help when each core already runs its own job |
| Ninja (C++) | Its templates are on the type of the masses, not on the number type (`typedef double Real`). Vector numbers would need all its `if`s rewritten, and its generated subtractions are those of NinjaRS | No advantage over NinjaRS |
| TIRust | Tensor integrals do not depend on the numerator, so one evaluation serves all squared orders. Its API takes batches of events, evaluated by Symbolica evaluators and grouped by reduction route. No explicit SIMD in its own code; Symbolica has a 4-lane backend. Not timed | Another algorithm, not a shortcut to a vector NinjaRS |

## 8. Master integrals with one event per lane

**Method.** The kernels of oneloopmaster are generic over `NativeFloat`. A type `Lanes<W>` (a vector of `f64`) implements that trait.
When the lanes disagree on a comparison, the vector follows one lane. The others are marked and computed again, with one of them
leading, until every lane was computed with its own branches. ln, ln(1+x), atan2 and Li2 are vector code; the feature
`lanes-libm` calls the C library lane by lane instead.

**Masks.** At first most disagreements were selections, not changes of formula: the step function, *x* or 1/*x* in
Li2, Re *x* above or below 1/2, which root is larger. A second version computes both sides and selects with a mask: 3,819
selections of the generated code, rewritten by a script, and six places by hand.

**Branch agreement and accuracy** (measured: all masters requested in 240 events of gg and 2,000 of uu, 1.17 million).

| gg, groups of 4 events | A0 | Bubbles | C0 | D0 | All |
|---|---|---|---|---|---|
| Done in one pass, first version | 100 % | 99 % | 44 % | 12 % | 75 % |
| Done in one pass, with masks | 100 % | 99 % | 73 % | 76 % | 89 % |
| Mean number of passes, with masks | 1.00 | 1.01 | 1.32 | 1.60 | 1.15 |

In uu, 99.6 % of the groups need one pass. The worst relative difference from the scalar code is 9.3e-14 (gg) and 8e-16 (uu).
With `lanes-libm` both versions are equal bit for bit to the scalar code in every lane, at 1, 2, 4 and 8 lanes.

**Speed** (measured, Xeon Silver 4116, scalar time over vector time per event, with masks).

| | A0 | Bubbles | C0 | D0 | All | All, scalar kernel kept where faster (computed) |
|---|---|---|---|---|---|---|
| uu, 4 lanes AVX2 | 1.8 | 3.3 | 2.2 | 2.3 | 2.3 | 2.3 |
| gg, 4 lanes AVX2 | 1.9 | 3.4 | 1.5 | **0.67** | 1.06 | 1.5 |
| uu, 8 lanes AVX-512 | 2.0 | 4.8 | 2.4 | 2.4 | 3.9 | |
| gg, 8 lanes AVX-512 | 2.0 | 4.3 | 1.4 | **0.68** | 1.37 | 1.4 |

The "All" column times all masters together. In the AVX-512 build it also slows the scalar reference (471 ns per master
instead of 289 in uu), so its 3.9 overstates the gain: against the AVX2 build's scalar time it is 2.4 (uu) and 0.85 (gg).

- **The loss is mostly in one kernel**, the contour box with three massive propagators: 26 % of the master time of gg, and in
  nearly every group of 4 the lanes disagree (3.2 to 3.9 passes). The splits are in `r1_with`, `isign` and `Sheet::div`.
- **After the cache the massive boxes weigh more**, since they repeat less: 276 of 384 D0 are distinct, against 79 of 1,784
  bubbles. On the distinct masters of gg the gain is 1.3, not 1.5.
- With one lane the vector code is 1.4 to 1.5 times slower than the scalar code, so there may be room for tuning.
- **Not tested:** repeating only the small function in which the lanes disagree, instead of the whole box. This is the next
  thing to try for the massive boxes.

**Effect on the reduction** (Xeon Silver 4116, µs per call; the gain is against the installed SSE2 bridge).

| | uu | gg | |
|---|---|---|---|
| Installed today | 4.28 | 15.1 | measured |
| Current upstream, 8 events per call, AVX2 | 3.49 (x1.2) | 11.6 (x1.3) | measured |
| The same with the cache by exact arguments | 3.05 (x1.4) | 8.8 (x1.7) | estimated |
| Prototype, 4 lanes, cache by exact arguments | 1.96 (x2.2) | 6.15 (x2.5) | measured |
| The same with vector masters where faster | 1.51 (x2.8) | 5.47 (x2.8) | estimated |
| Prototype, 4 lanes, cache with symmetries, scalar masters | 1.54 (x2.8) | 5.24 (x2.9) | measured |

The corresponding estimates for the whole virtual are x1.2, x1.3, x1.7, x1.9, x1.9 (uu) and x1.2, x1.6, x2.0, x2.2, x2.3 (gg).

## 9. Current upstream, and how the code is distributed

**NinjaRS `d58aa96f` (2026-12-13), 86 commits after our pin.** The numerator is evaluated in vectors over the
lanes of a batch, with AVX2 or AVX-512 chosen at run time, equal bit for bit to its scalar code (checked on our calls).
Consecutive lanes with the same kinematics share cuts and masters. Cuts, residues, subtractions and masters stay scalar.

| µs per call, Xeon Silver 4116, AVX2 build | uu | gg |
|---|---|---|
| 1 event per call, scalar / AVX2 / AVX-512 | 4.6 / 5.1 / 8.6 | 15.1 / 16.0 / 26.3 |
| 8 events per call, scalar / AVX2 / AVX-512 | 3.5 / 3.5 / 5.6 | 12.2 / 11.6 / 18.3 |

- In an SSE2 build with one event per call it is 19 % (uu) and 12 % (gg) slower than our pin.
- **It chooses AVX-512 by itself, which is the slowest choice on this CPU.** The bridge must call `set_simd_limit`.
- Its option for shared monomials (`set_shared_kinematics`) did not help here, and gave a relative difference of order 10 in
  at least one gg call. The cause was not studied.
- Issues 17 and 18 (wrong value with the status "success") are open.

**oneloopmaster** is 59 commits ahead of our pin and has no SIMD. New there: a series for small momenta in C0, points near thresholds
redone in double-double, a retry on NaN. In a vector version these become lanes sent to the scalar code.

**Distribution.** This repository, and the release tarball, contain only the bridge `vendor/ninjars` (GPL-3.0 or later).
`install ninjars` makes Cargo download the rest at the commits fixed in `Cargo.toml` and `Cargo.lock`, and compile it on the
user's machine (Linux only, Rust 1.96 or later).

| Code | Repository, all public and outside MadGraphTeam | Licence |
|---|---|---|
| NinjaRS | `alphal00p/ninjars` | 0BSD |
| oneloopmaster | `alphal00p/oneloopmaster`, pulled in by NinjaRS | 0BSD |
| Symbolica | `symbolica-dev/symbolica` | its own; NinjaRS registers a library key |
| Helper crates | `ValentinHirschi/gammaloop` | not checked |

So steps 4 and 5 change code of another team. If they decline, a fork at a fixed commit is easier to maintain than a copy in
`vendor/` (about 100,000 lines).

## 10. Steps 1 and 2 as built (measured, 2026-12-25)

**What changed.** The bridge (ABI 5) has `ninjars_evaluate_dp_batch`. Unlike the sketch of section 6, the arrays of one numerator
follow those of the one before (the lane is the slowest index), as NinjaRS takes them. `Virtual::evaluate` has a version for a page of
events: a first pass queues the NinjaRS inputs of the two loop directions by number of lines and rank, in batches of 32; then every event
goes through the unchanged `evaluate`, whose `reduce` reads the prepared result. The stability test, the compensated retry, the other
libraries and the rescue are as before. The bridge limits the vectors to AVX2, and uses the scalar code for one numerator.

**Checks.** Page and one by one give the same answers, accuracies and return codes, bit for bit: 15 pairs of runs, in `u u~ > t t~`,
`g g > t t~ g`, `d d~ > e+ e- g`, `g g` of grouped `e+ e- j j`, and grouped `e+ e- j` rows. At the production threshold
(1e-3) every return code is MadLoop's. At 1e-12 one point in `g g > t t~ g` (152) and one in the rows (69) have another return code than
MadLoop's without being near the threshold: the version before this work has the same two, with the same accuracies. `make check` passes on
Linux (34 tests, 7 ignored). On macOS three of its tests cannot pass: the compensated retry is active on Linux x86-64 only.

**Time per point** (Xeon Silver 4214, alone on the node, SIMD backend with 4 lanes, after the set-up, median of 3 runs):

| C++ virtual, µs | Before | Old pin, page | New pin, one by one | New pin, page |
|---|---|---|---|---|
| `u u~ > t t~` | 86.1 | 72.5 (x1.19) | 96.8 | 77.1 (x1.12) |
| `d d~ > e+ e- g` | 159.9 | 140.9 (x1.13) | 175.3 | 135.1 (x1.18) |
| `g g > e+ e- q q~` | 3214 | 2879 (x1.12) | 3411 | 2566 (x1.25) |
| `g g > t t~ g` | 8965 | 8063 (x1.11) | 9744 | 7525 (x1.19) |

| MadLoop in Fortran, µs | Old pin | New pin |
|---|---|---|
| `u u~ > t t~` | 158.5 | 170.4 (+7.5 %) |
| `d d~ > e+ e- g` | 374.5 | 392.0 (+4.7 %) |
| `g g > e+ e- q q~` | 5912 | 6196 (+4.8 %) |
| `g g > t t~ g` | 13223 | 13947 (+5.5 %) |

- The batch call is most of the gain, and works with the old pin, which has no vectors over the lanes. Why it gains there was not
  profiled; less set-up per numerator is the likely reason.
- The new pin adds 4 to 11 % on the three larger processes and loses 6 % on `u u~ > t t~`.
- MadLoop's Fortran calls NinjaRS with one event, so it only sees the slower scalar path of the new pin.

**Decision (2026-12-25): the new pin.** This work is merged together with the switch of the runs to MadMatrix, hence to the C++ virtual, so
the slower scalar path does not reach them. What still calls MadLoop's Fortran after that keeps the 5 to 8 %.

Jobs: 12467364 (bridges, `make check`), 12467474 (validation), 12467962 (the stress cases on the version before), 12467963 (timing), in
`/globalscratch/ucl/cp3/omatt/ninjars_simd/step12`.

## 11. Step 3 as built: the cache of masters (measured, 2026-12-25)

**What changed.** Only the bridge: `vendor/ninjars/src/cache.rs` wraps the provider of masters. Each family (bubbles of rank 2 and 3,
C0, D0) has a table of 2048 slots, keyed by the bits of the arguments; a new value replaces the one in its slot. Values asked twice in one
batch are evaluated once, and failures are not kept. A master depends on its arguments alone, so nothing is cleared between events, and neither
the C interface nor MG7 changes. MadLoop's Fortran gets it too. Tadpoles (one logarithm) and the compensated retry do without.

**Checks.** One executable with the cache, without it, and with a single slot gives the same bits in all five processes of section 10, at
the thresholds 1e-3 and 1e-12 (1e-3 only for `g g > t t~ g` and `g g > e+ e- q q~`). `make check` passes on Linux (37 tests, 7 ignored).
These runs had 4096 slots. With the 2048 of the commit (`f5105c5f53`), `make check` passes on a Xeon Silver 4214 and an EPYC 7452
(37 tests, 7 ignored), and the 18 cases give the same bits as with 4096 (jobs 12476309 and 12476310, 2026-12-26).

**Two builds are not comparable bit for bit** when the process has grouped flavours: `LoopTreeHelAmps_loop_sm.h` lists the same coupling
lines in another order at each generation, and the last digits change. Compare with one executable.

**Time per point** (Xeon Silver 4214, alone on the node, 4 lanes, median of 3 runs). Each event has its own energy and scale
(`--energy-spread 0.5`): at one energy the events would share masters, and the gain would look too large.

| µs per point | C++, no cache | C++, cache | MadLoop, no cache | MadLoop, cache |
|---|---|---|---|---|
| `u u~ > t t~` | 77.5 | 74.1 (x1.05) | 172.9 | 169.7 (x1.02) |
| `d d~ > e+ e- g` | 135.7 | 137.1 (x0.99) | 392.5 | 396.6 (x0.99) |
| `g g > e+ e- q q~` | 2517 | 2371 (x1.06) | 6120 | 5968 (x1.03) |
| `g g > t t~ g` | 7549 | 6182 (x1.22) | 14107 | 12354 (x1.14) |

These are with 4096 slots. In `g g > t t~ g` the C++ takes 6560 µs with 256 slots, 6157 with 1024 and 6203 with 16384.

- With steps 1 and 2, the C++ virtual gains about 1.17, 1.17, 1.33 and 1.46 in the order of the table (product of the two measurements).
  The estimates after step 3 were 1.3 for `u u~ > t t~` and 1.6 for `g g > t t~ g`: too high.
- In `g g > t t~ g` the cache more than repays what the new pin costs MadLoop's Fortran. The three others stay 2 to 6 % slower than
  with the old pin.
- `d d~ > e+ e- g` loses 1 %. Its masters are probably too cheap to be worth a lookup; this was not profiled.

Jobs: 12469788 (bridges, `make check`, validation), 12469829 (one executable with and without), 12469830 (timing), in
`/globalscratch/ucl/cp3/omatt/ninjars_simd/step13`.

## 12. Step 4 tried: the vector engine (measured, 2026-12-27)

The engine of section 5, with one event per lane for cuts, residues and subtractions, was put in the bridge behind the batch call. It is correct:
the bridge's 41 tests pass on Intel and AMD (jobs 12489563 and 12489569). It is not faster (Xeon Silver 4214, 4 lanes, median of 3, job
12489570):

| C++ virtual, µs per point | Steps 1 to 3 | With step 4 |
|---|---|---|
| `u u~ > t t~` | 74.2 | 92.8 (x0.80) |
| `d d~ > e+ e- g` | 136.9 | 140.6 (x0.97) |
| `g g > e+ e- q q~` | 2386 | 2176 (x1.10) |
| `g g > t t~ g` | 6177 | 7493 (x0.82) |

The estimates of the "Answer" section compared the prototype with one numerator per call at the old pin. Steps 1 to 3 have since taken part of that gain.
Why the engine loses was not profiled. It is not in the repository: the patch, on `f5105c5f53`, is
`ninjars-simd-kit/step4-vector-engine/step4-on-f5105c5f53.patch` in the shared notes of the phase 3 sessions.

## 13. The batches in the mg7 runs (2026-12-27)

**What changed.** `LoopUmami.h` gives the events of a page to `Virtual::evaluate` in one call, so NinjaRS takes their reductions in batches. An event that fails
the stability test goes to the rescue as before. NaN is now recognised by its bits there: the file is compiled with
`-ffast-math`, where gcc takes `std::isnan` for false.

**NinjaRS must be installed again** from this tree (`install ninjars --update`): the bridge has ABI 5, and an older one is refused with that message.

**Checks** at 4 and 8 lanes, on the four processes of section 12, the grouped `e+ e- j` rows, and the toy model `loop_sm_runningZe`
(jobs 12494863, 12494864 and 12494981, Xeon Silver 4214; the final runs of the toy model were steps in the last job):

- UMAMI gives the bits of the direct C++ call, with the batches and without them.
- New: up to 1000 events, each with its own scale and alpha_s. One call gives the bits of a call per event, and of calls that leave
  pages partly filled. Against MadLoop, which computes each event at its scale and alpha_s, every return code is the same at 1e-3, and the answers are within
  MadLoop's accuracy. In the toy model MadLoop evolves `cZe` for each event, and so does UMAMI.
- New: the constants of the running changed in one library instance, with events at four extra scales. The answers are exactly those with the evolved
  `cZe` given as the card's; the evolution moves them by up to 28 %.
- **One event in 1000 fails the check of the return codes at the threshold 1e-12**, in the `e+ e- j` rows, and the harness reports FAILED there. In event 69
  (4 lanes) and event 684 (8 lanes) one code accepts a library that the other rejects, and no estimate the check can see is within a
  factor 10 of the threshold. The batches are not the cause: a call per event gives the same codes (job 12495017), and
  section 10 has point 69 already before this work. With COLLIER's cache off for the C++ both cases pass (job 12495002). The production threshold is 1e-3.
- The harness now counts the estimates of NinjaRS's retry as estimates along the path, the reading accepted on 2026-12-25 for phase 3d.
  This passes point 1881 of the rows at 8 lanes, whose retry ends at 1.3e-12 in both codes. It does not explain that point: the codes
  part at COLLIER, which only the C++ accepts (6.1e-14); MadLoop's estimate for COLLIER there was not read.

**The production library**, built by an output's own makefile (simd_512, g++ 13.3, Xeon Silver 4214), against the same output with the
events one at a time (jobs 12494865 and 12494866):

| ms per event, 128 events per call | One at a time | Batches |
|---|---|---|
| `g g > t t~`, one helicity | 0.427 | 0.336 (x1.27) |
| `g g > t t~`, sum | 0.543 | 0.465 (x1.17) |
| `g q > e+ e- q`, one helicity | 0.181 | 0.149 (x1.22) |
| `g q > e+ e- q`, sum | 0.349 | 0.313 (x1.12) |
| `g g > t t~ g`, one helicity | 7.70 | 5.99 (x1.29) |
| `g g > t t~ g`, sum | 19.1 | 17.4 (x1.10) |

The answers are the same bits in both. All the pole checks pass: 60 in `p p > t t~`, 120 in `p p > e+ e- j`, 140 in `p p > t t~ j`.

| Fixed-order run, CPU s of the virtual library / total | One at a time | Batches | Cross section |
|---|---|---|---|
| `p p > t t~` [QCD], seed 42 | 13.5 / 115.9 | 12.1 / 115.3 | 659.8 pb in both |
| `p p > t t~` [QCD], seed 43 | 9.8 / 95.3 | 8.7 / 93.2 | 660.0 pb in both |
| `p p > e+ e- j` [QCD], seed 42 | 41.8 / 1082.5 | 37.8 / 1077.8 | 161.6 pb in both |
| `p p > e+ e- j` [QCD], seed 43 | 48.2 / 1416.3 | 43.7 / 1411.9 | 160.9 pb in both |
| `p p > t t~ j` [QCD], seed 42 | 1600.6 / 3457.3 | 1361.4 / 3225.9 | 392.2(3.7) and 392.4(3.7) pb |
| `p p > t t~ j` [QCD], seed 43 | 1032.8 / 2176.7 | 870.7 / 2016.0 | 394.7 pb in both |

**In `p p > t t~ j` the virtual takes 15 to 16 % less CPU and the whole run 7 %** (per event; wall time 302 s against 354 s and 285 s against
318 s, one run each), because the virtual is 46 to 47 % of the run there. In the two simpler processes it takes 9 to 11 % less, which is about
1 % of the whole run or below: the virtual is 10 to 12 % of `p p > t t~` and 3 to 4 % of `p p > e+ e- j`.

The two cross sections of seed 42 differ because the runs were not split in the same way: `split_jobs_fixed_order` decides from the measured
time, and one channel of `Q~ g > t t~ Q~` ran as two jobs with the batches and as one without (257412 events against 256574). In all the
other channels, and in all of seed 43, the logs of the integrator are the same apart from times and the order of a few lines.

**Not covered:** AMD CPUs with AVX-512 (Zen 4 and 5), event generation (MC@NLO), and an event-dependent extra scale that the couplings read directly (SMEFTatNLO_running)
in these new checks.

## 14. The symmetric cache as built (measured, 2026-12-28)

Two loops can need the same box and count its propagators from another one, or the other way round. The arguments are then permuted, and the cache of
section 11 computes the box again. `vninja_replay.md` measured with a patch what recognising them is worth. This is the version in the code.

**What changed.**

- `LoopVirtual.cc`: an invariant of an event that comes out of two loops differs in the last digits, because the momenta are added in another
  order. `shareInvariants` gives it the bits of the first one, if they agree to 1e-12. It works on one event in one loop direction, so an answer does not
  depend on the page. The page is reduced one loop direction after the other, and a batch holds one of them.
- `vendor/ninjars/src/cache.rs`: for a batch with a loop direction, a triangle or a box is evaluated at one of its equivalent argument lists (6 and 8),
  the smallest in the first direction and the largest in the second. The value is a function of the request alone, so the cache is still never emptied, and
  a value has the bits of its own evaluation. The patch of `vninja_replay.md` gave every loop the box of the first one that asked.
- **The two loop directions evaluate their triangles and boxes apart**: with common values, the stability test would not see their errors.
- MadLoop's Fortran, the compensated retry and the quadruple precision are as before, to the bit.

**NinjaRS must be installed again** from this tree (`install ninjars --update`): the batch call has a new argument, the bridge has ABI 6, and an older one is
refused with that message.

| Computed per event, both directions | `g g > t t~` | `g g > t t~ g` | `g g > t t~ g g` |
|---|---|---|---|
| Boxes: asked for / exact arguments / symmetric | 12 / 12 / 10 | 378 / 267 / 120 | 9516 / 5014 / 840 |
| Triangles: asked for / exact arguments / symmetric | 74 / 32 / 16 | 1203 / 435 / 100 | 21124 / 5554 / 410 |

The first two are from `vninja_replay.md`; the symmetric ones count the distinct arguments. All 24 orders of a box find no more than its 8 rotations and reflections.

**Time of the reduction**, the recorded integrals of `vninja_replay.md`, µs per integral, median of 3 runs. The Xeon was alone on its node, the EPYC's node was shared:

| | Xeon Silver 4214, before | Now | EPYC 9534 (Zen 4), before | Now |
|---|---|---|---|---|
| `g g > t t~` | 5.25 | 5.08 (x1.03) | 3.59 | 3.53 (x1.02) |
| `g g > t t~ g` | 10.99 | 8.79 (x1.25) | 7.67 | 6.32 (x1.21) |
| `g g > t t~ g g` | 18.55 | 13.24 (x1.40) | 13.13 | 9.27 (x1.42) |

**Time of the whole C++ virtual**, µs per point, as in section 11 (Xeon Silver 4214, alone on the node, 4 lanes, an energy and a scale per event, median of 3 runs):

| | Before | Now |
|---|---|---|
| `u u~ > t t~` | 80.6 | 78.9 (x1.02) |
| `d d~ > e+ e- g` | 147.9 | 151.9 (x0.97) |
| grouped `e+ e- j` rows | 140.3 | 140.7 (x1.00) |
| `g g > e+ e- q q~` | 2391 | 2168 (x1.10) |
| `g g > t t~ g` | 6723 | 5522 (x1.22) |

- `d d~ > e+ e- g` loses 3 %. Its loops probably share too few masters to repay the comparisons, as with the first cache.
- A first version filled a queue for each loop direction, event by event. The small processes were 1 to 2 % slower than with one direction after the other, and the profile showed twice the time in filling the queues.
- In `t t~ g g` the patch gained x1.48 and x1.52 with the same number of boxes and triangles, so the lookups are dearer here. This was not examined further. A table of 4096 to 32768 slots instead of 2048 changed nothing beyond the noise.

**The production library** (as in section 13, simd_512, 128 events per call, node shared with other work): `g g > t t~ g` takes 5.1 to 5.5 ms per event for one helicity
(6.9 to 7.0 before) and 18.4 for the sum (18.9). `g g > t t~` and `g q > e+ e- q` are the same to within the noise.

| Fixed-order run, seed 42: CPU s of the virtual library / total | Before | Now | Cross section, before and now |
|---|---|---|---|
| `p p > t t~` [QCD] | 7.4 / 65.8 | 7.2 / 62.1 | 660.2 pb in both |
| `p p > e+ e- j` [QCD] | 49.7 / 1558 | 49.3 / 1492 | 161.2(6) and 161.4(6) pb |
| `p p > t t~ j` [QCD] | 1805 / 3772 | 1531 / 3455 | 393.9(3.6) and 394.6(3.6) pb |

**In `p p > t t~ j` the virtual takes 16 % less CPU per event and the whole run 10 %** (one run of each, at the same time on a node shared with other work). In the two simpler processes the difference is within the
noise. In `e+ e- j` and `t t~ j` one channel was split into other numbers of jobs, as in section 13, so the numbers of events differ by 3 and 2 %. The channels of `p p > t t~` agree to 1e-9, those of
`t t~ j` with the same split to 1e-3 or better.

**Checks.**

- `make check` of the bridge: 39 tests pass, 7 ignored. New: in a direction a triangle or a box is evaluated once for its permutations, and every lane has the bits of its own batch.
- On the recorded integrals, pages of 8 events, pages of 3 and one integral at a time give the same bits. Without a direction the bridge gives those of ABI 5.
- The C++ virtual against MadLoop, five processes (`u u~ > t t~`, `d d~ > e+ e- g`, `g g > t t~ g`, `g g > e+ e- q q~`, the grouped `e+ e- j` rows): the return codes are the
  same and the answers within MadLoop's accuracy, by page and one event at a time, with the same bits. With 60,000 and 30,000 points the first two exceed the bound of the Born, 1e-10, by a factor
  1.1 and 2.2, before and after alike.
- The pole checks, the production library and the fixed-order runs above had the queues filled event by event. The final code gives the same bits: the five processes were run with both, the two grouped ones
  with the same generated sources.
- All pole checks pass before and after: 60 in `p p > t t~`, 120 in `p p > e+ e- j`, 140 in `p p > t t~ j`.
- **Accuracy** against quadruple precision, on 5471 recorded events of `g g > t t~ + n g`. The error moves both ways: smaller in 1449 events and larger in 1408. Its mean ratio after / before (of the
  logarithms) is 1.00, 1.01 and 0.79 with 0, 1 and 2 gluons. Accepted with an error above the threshold of 1e-3: one event before, the same one after.
  In `t t~ g g` two of 37 unstable events are now stable and another one became unstable; in the other samples they are the same.
- **One of 1000 points of `g g > e+ e- q q~` is outside MadLoop's own accuracy**, and the harness reports FAILED for that sample. At point 613 MadLoop is 5.1e-10 off (its estimate 5.9e-10), the C++ is now 8.1e-10
  off (its estimate 1.8e-9), and the two differ by 1.3e-9. The harness has a second line, against the larger of the two estimates, and there it passes (0.74).

**Not covered:** event generation (MC@NLO), ARM, and processes with other massive particles than the top and the Z.
## Reproducing

The prototype, the benchmark, the capture shim and the job files are in the shared notes of the phase 3 sessions
(`ninjars-simd-kit/`), not in this repository. The recorded calls and the job output are on manneback in
`/globalscratch/ucl/cp3/omatt/ninjars_simd` (`traces/`, `jobs/`): job 12459319 (profile and
recording), 12459390 and 12459391 (time per type of loop), 12460991 and 12461003 (Xeon timings),
and 8445607 on lemaitre4 (EPYC timings).

Sections 8 and 9: `ninjars-simd-kit/masters/` has the patch of oneloopmaster, the benchmarks `vm` (masters) and `upb` (current
upstream) and the job files. Jobs 12465095 and 12465161 (first version), 12465176 and 12465217 (which comparisons split the lanes),
12465215, 12465216 and 12465341 (with masks), 12465127 (current upstream), 12465241 (pinned engine and prototype on the same CPU).
