# MC@NLO: the virtuals of a cohort in full SIMD pages

The virtual trick evaluates the virtual for a fraction f (`virtual_fraction`) of the points and
weights it by 1/f. Until now each draw of a cohort decided alone. With small f a library call then
held one or two events, and most of the SIMD lanes of the C++ virtual stayed empty. Now the draws of a
cohort are chosen together, in multiples of the lane width.

The gain is small: 4 % of the CPU of MINT step 1 for pp→tt̄j, 0.6 % for pp→e⁺e⁻j. The reduction
(Ninja) works on one event at a time and is most of a virtual; only the numerator gains from the lanes.

## The scheme

For the n draws of a cohort in one integration channel, with W the events of a page:

1. The number of virtuals m is a multiple of W, or n when the next multiple does not fit, with mean n·f
   (`virtual_page_count`, `mint_module.f90`).
2. m of the n draws are chosen at random: those with the smallest decision uniforms
   (`choose_virtual_lanes`).

Every draw is chosen with probability exactly f, so the weights 1/f do not change. This also holds for
n·f < W, for a cohort that is not full and for f = 1 (the grid set-up).

**The rounding is carried.** The part of a page that a cohort asks for and does not get goes to the next
cohort. The carry starts at a uniform number in [0,1), one per iteration and channel, and moves by shifts
that do not depend on it. It therefore stays uniform and the mean is exact for each cohort. The total number
of virtuals of an iteration stays within a page of f times the number of draws. The carry is drawn
again in each iteration, because f and the grids then depend on earlier results.

**The choice is stored in the decision uniform** (0 or 2). The record pass and `fks_singular.f` read
it as before, so they cannot disagree.

**All draws take part, whether or not they pass the cuts.** A first version tested the cuts before the
choice. Its pages were full, but the test cost 1.8 ± 0.3 % of the CPU of pp→e⁺e⁻j, more than the
whole library. Now the virtual of a draw that fails leaves its lane empty. The virtual is non-zero for
about 50 % of the draws in pp→e⁺e⁻j and 79 % in pp→tt̄j, so a page holds 4.1 and 6.4 virtuals of 8.
Going from 4 to 8 filled lanes gains only 3 % (tt̄j) to 6 % (e⁺e⁻j) of the library time (first timing table below).

**Pages.** W is the number of doubles in a vector of the library's backend (`mmv_lanes`): 2 for
`simd_128`, 4 for `simd_256` and `avx512y`, 8 for `simd_512`. Any events can share a page: each lane has its own
flavour row, helicity and couplings.

**Where it does not apply** (`native_virtual_by_pages`, `driver_mintMC.f`): a scalar backend,
`vector_size` 1, outputs without the C++ virtual, FxFx, the training of the Born spread, and runs whose
`abrv` has no virtual trick. The first cohort, before the library is loaded, also decides draw by draw.
MINT step 2 (events) always evaluates its virtuals and is not changed.

**Switch.** `MG7_MC_VIRTUAL_LANES=0` (or `off`) lets each draw decide alone.

**Same seed on another CPU.** The choice depends on W, so a run with the same seed gives other events
(statistically equivalent) on a CPU with another SIMD width, where `nlo_real_backend = auto` picks another
backend. The same backend on both, or the switch, avoids it.

## Why not one decision per lane group

One yes/no for W neighbouring draws is also unbiased, but it correlates the draws. If the residual
(virtual minus approximation) has mean μ and spread σ in a channel, the group adds a variance
proportional to μ². MINT's error estimate takes the points as independent and does not see it. Rounding
each cohort independently has the same defect. The carried scheme does not, since its total is fixed.

True variance of the virtual, relative to the one MINT quotes for a choice per draw at μ = 0 (toy
model, W = 8):

| n, f, μ/σ | per draw | lane group | rounded alone | carried |
|---|---|---|---|---|
| 16, 0.02, 0.3 | 1.07 | 1.70 | 1.81 | 1.05 |
| 16, 0.1, 0.3 | 1.09 | 1.68 | 1.54 | 0.95 |
| 16, 0.1, 1 | 1.96 | 8.04 | 7.33 | 1.06 |
| 64, 0.1, 0.3 | 1.08 | 1.66 | 1.15 | 0.99 |

In real channels μ is small. The virtual was computed at each of 32,000 points per channel:

| | channels | median abs(μ/σ) | largest | part of the squared error due to the choice |
|---|---|---|---|---|
| pp→e⁺e⁻j | 24 | 0.016 | 0.076 | 7.5 % |
| pp→tt̄j | 45 | 0.029 | 0.086 | 30 % |

There all the schemes give the same error of the rate, within the 1 % noise of the test. The
carried scheme was kept because it does not rely on a good approximation and costs nothing more.

## Measurements

manneback, Cascade Lake, `simd_512` (W = 8), 13 TeV, grouped outputs, Ninja.

CPU per virtual against the filled lanes of a page, same events:

| Lanes | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| pp→tt̄j (ms) | 14.16 | 12.72 | 12.01 | 11.65 |
| pp→e⁺e⁻j (ms) | 0.954 | 0.775 | 0.688 | 0.645 |

This is the limit of what any choice can gain: 18 % and 32 % of the library time.

**MINT step 1 at fixed grids and points**, on and off in turn on the same core. tt̄j: 45 channels, 6
seeds. e⁺e⁻j: 24 channels, 24 seeds for `vector_size` 16 and 8 for 64.

| | `vector_size` | virtuals per call, off → on | ms per virtual, off → on | library, part of the CPU, off → on | CPU |
|---|---|---|---|---|---|
| pp→tt̄j | 16 | 1.41 → 6.49 | 5.40 → 4.44 | 18.7 → 16.0 % | -3.95 % (pairs -3.6 ± 0.2) |
| pp→tt̄j | 64 | 2.46 → 6.89 | 4.99 → 4.44 | 18.6 → 16.9 % | -2.3 % (pairs -2.1 ± 0.1) |
| pp→e⁺e⁻j | 16 | 1.04 → 4.12 | 0.745 → 0.448 | 1.04 → 0.62 % | -0.64 % (pairs -0.63 ± 0.06) |
| pp→e⁺e⁻j | 64 | 1.19 → 4.14 | 0.703 → 0.449 | 1.08 → 0.70 % | -0.6 % (pairs -0.6 ± 0.15) |

The number of virtuals is the same on and off to within 1.1 %.

**`vector_size`.** 16, the automatic value, is enough: a cohort only has to hold one page. A larger
`vector_size` without this change fills the lanes less (2.46 per call at 64 for tt̄j). It does lower the
CPU time for another reason: 16 → 64, both off, gives -7 % (tt̄j) and -11 % (e⁺e⁻j), but only -1.6 % and
0 % of the user cycles. The rest is thus probably time in the kernel. This was not studied.

**Complete runs**, `vector_size` 16, 2,000 events:

| | pp→tt̄j, 8 seeds, off | on | pp→e⁺e⁻j, 24 seeds, off | on |
|---|---|---|---|---|
| Cross section (pb) | 389.3 ± 1.9 | 392.6 ± 1.0 | 160.7 ± 0.3 | 161.4 ± 0.4 |
| Quoted error of a run | 5.3 | 4.3 | 1.54 | 1.82 |
| Spread of the seeds | 5.5 | 2.7 | 1.63 | 2.16 |

For the 8 seeds of tt̄j the CPU of the three MINT steps changes by -3.3 ± 1.0 %: MINT0 -4.3 ± 1.5 %
(3.2 → 7.1 virtuals per call), MINT1 -2.6 ± 1.1 % (1.4 → 6.4). For e⁺e⁻j (8 other seeds) it changes by
+0.5 ± 1.6 %, which does not resolve the gain. The quoted error does not change within its scatter, so the
CPU for the same error changes as the CPU does.

## Checks

- **Error estimate.** χ² of the seeds against the quoted errors, per degree of freedom, on and off:
  e⁺e⁻j 1.05 and 1.03 (± 0.06, 24 seeds); tt̄j 0.96 and 0.85 (± 0.09). A first test of e⁺e⁻j with 8
  seeds gave 1.40 ± 0.11 on and 1.04 off at `vector_size` 16, and 0.87 on at 64. The 24 seeds
  are new ones, run to decide this.
- **Adaptation of f.** Sum over the channels of the f that MINT0 leaves: tt̄j 1.24 ± 0.07 on, 1.24 ± 0.08
  off; e⁺e⁻j 0.191 ± 0.003 on, 0.197 ± 0.005 off (24 seeds). An earlier set of 8 seeds gave 0.178 ± 0.008 and
  0.201 ± 0.004. A shift of a few per cent is thus not excluded. It would not bias the rate, since f is fixed
  in MINT1. The surrogate fits were not compared by themselves.
- **Same numbers** in all the MINT logs, apart from times and the printed first point, for both
  processes: `vector_size` 1 before and after the change; the switch off against the code before; the
  prefetch of the virtuals on and off, with pages.
- **Unit tests**: `tests/unit_tests/fks/test_virtual_pages.py` (mean, carry, probability of each draw,
  scalar backend, page widths) and `test_mc_native_scheduler.py` (choice per channel, switch).

## Not done

- **Fixed order** (`driver_mintFO.f`) can use the same choice. Its prefetch pass already has the
  kinematics and the cuts of every draw before it lists its requests, so there the pages could also be
  chosen among the draws that pass, at no extra cost. The choice would be per channel and Born class.
- **A reduction of one integral per lane** should gain more from full pages than the numerator does (an
  estimate, not measured here). This change gives it the pages.
- Only `simd_512` was timed. A page of 4 has less to gain.
