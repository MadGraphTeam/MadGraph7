# NLO Born on MadMatrix (Phase 3c): step 0, design and implementation

Phase 3c of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`: MadMatrix evaluates the NLO Born in batches, in place of the Fortran Born provider (`libmc_born_support`, `madgraph/iolibs/born_support.py`).

Status (2026-12-22):
- Step 0 (measurements) is done; results below.
- The design was approved with the colour and spin algebra in C++. Decision 9 of the plan kept that algebra in Fortran; the numbers behind the change are in "Colour and spin algebra: C++ or Fortran".
- Items 1–5 are built (uncommitted on the branch) and validated: see "Validation results". FO with the Born prefetched is byte-identical to evaluated alone for all eight outputs, and cross sections agree with the Fortran Born (W+j: see the Fortran Born helicity-filter bug in "Findings on the way").
- Item 6 (MC@NLO) was built later: `dev/notes/nlo_mcatnlo_born_batches.md`. The text and the timings below describe the state before it, when an MC@NLO Born was evaluated alone, at width 1.
- The UMAMI 1.6 keys are a local draft. They are not published: the #512 author must agree to them first.

Base: branch `claude/nlo-phase3c-madmatrix-born-bfae15` at `c15f9b2768`. The benchmark kit is outside the repository (see "Reproduction").

## Summary

- **Go.** At the cluster widths, one MadMatrix evaluation that serves every sector of a Born point costs 12–26 times less than the Fortran provider's work for all sectors of that point, and 27–67 times less with helicity recycling. 3c adds a prefetch record and lookup per Born point, as the reals already have; item 4 counts and times it.
- **HELAS against MadMatrix.** The Fortran provider runs the HELAS part of each Born on one point at a time; MadMatrix runs it on SIMD pages. Per Born point, MadMatrix is faster at every width:
  - full helicity sum (what the NLO Born needs): 2.2–5.8× at the cluster widths (`simd_256`, `avx512y`), 1.2–2.5× at `simd_128` (arm64 and x86);
  - with helicity recycling over the full helicity sum: 4.0–15.3× at the cluster widths, 2.1–6.9× at `simd_128` (for tt̄ and tt̄j an estimate, see below).
  - `simd_512` is slower than `avx512y` on CascadeLake for every Born, as expected.
- **Two MadMatrix speed-ups do not carry over as they are.**
  - The C-parity helicity dedup halves the helicity sum of P- and C-symmetric Borns (here tt̄ and tt̄j; the W Borns violate parity and never use it). It is exact for |M|², which is all it checks. The spin-correlated term pairs two helicity rows that differ in one gluon only, and needs their relative phase, which the dedup never computes for the mirror rows. `sigmaKin` also drops the dedup by itself when it captures squared orders (several amplitude orders). The NLO Born library therefore computes every good helicity.
  - The helicity-recycling recipe written at output time covers only the dedup representatives. With the dedup off, the other half of the helicities falls back to the plain path. An NLO Born library needs a recipe over all its good helicities.
- **Colour and spin algebra.** In Fortran it costs 0.4–4 µs per sector and per point on arm64, and 1–9 µs on x86. In C++, on the same SIMD page, every sector's colour links and every gluon's spin-correlated term together cost 0.003–0.53 µs per point on arm64 and 0.002–0.36 µs with `avx512y`. Moving it to C++ also keeps Phase 3c from generating new Fortran matrix-element code that Phase 3e would have to remove.
- **Misses.** A miss evaluated alone in MadMatrix (one SIMD page per call) costs as much as today's Fortran miss or less: 1.0–2.8× faster at `simd_128`, `simd_256` and `avx512y`. Misses therefore never need Fortran `sborn` in an mg7 output. At `simd_512` (8 events per page) a miss costs up to twice the Fortran one; misses must stay rare there, which is what the prefetch is for.
- **Agreement.** MadMatrix |M|² against the Fortran Born on 20,480 points per Born: median relative difference 2–6e-16, 99.9th percentile ≤ 1.5e-13. The maximum is 2e-15 for tt̄, and 1.1e-12 to 8.6e-12 for tt̄j and W⁺jj (1–4 points above 1e-12 per Born, all where |M|² is 10²–10⁵ times its median). A pointwise 1e-12 everywhere is not reachable between two HELAS implementations; "Validation" proposes a rule.

## Step 0: what was measured

### Processes and outputs

Three NLO outputs, all with `--me_exporter=mg7`, physical (not grouped), model `loop_sm`:
- `p p > t t~ [QCD]`;
- `p p > t t~ j [QCD]`;
- `p p > w+ j j [real=QCD]`.

Nine Born subprocesses, chosen to span helicity counts, colour counts and sector counts:

| Born | P dir | good helicities | sectors | colour links | colour flows |
|---|---|---|---|---|---|
| gg→tt̄ | `P0_gg_ttx` | 16 of 16 | 8 | 8 | 2 |
| uū→tt̄ | `P0_uux_ttx` | 8 of 16 | 6 | 8 | 2 |
| gg→tt̄g | `P0_gg_ttxg` | 32 of 32 | 10 | 12 | 6 |
| ug→tt̄u | `P0_ug_ttxu` | 16 of 32 | 10 | 12 | 4 |
| uū→tt̄g | `P0_uux_ttxg` | 16 of 32 | 9 | 12 | 4 |
| ud̄→W⁺gg | `P0_udx_wpgg` | 12 of 48 | 8 | 6 | 2 |
| ug→W⁺dg | `P0_ug_wpdg` | 12 of 48 | 14 | 6 | 2 |
| ud̄→W⁺uū | `P0_udx_wpuux` | 9 of 48 | 6 | 6 | 2 |
| uu→W⁺ud | `P0_uu_wpud` | 9 of 48 | 6 | 6 | 2 |

"Colour links" are the pairs (m,n), m < n, of coloured legs, plus (m,m) for each massive coloured leg, as in `born_support.json`.

The MadMatrix side is an `output standalone` (MadMatrix CPU/SIMD backend) of the same nine processes. It was written twice, with helicity recycling (default) and with `--hel_recycling=False`.

The MadMatrix helicity table (`tHel` in `ProcessData.h`) is the Fortran Born's `NHEL` table, in the same order, for all nine Borns. The helicity map of plan item 2 is therefore the identity for these processes. The output should still check it.

### Points

20,480 RAMBO points per Born at √s = 1.5 TeV, written by MadMatrix `check_sa.exe perf --dump-momenta`. Both sides read the same file: three sets, one for tt̄ (gg→tt̄ momenta), one for tt̄j and one for W⁺jj. Flat RAMBO points include near-collinear and soft configurations, which matters for the agreement tails.

### What is timed

Fortran (`bench_born.f`, linked to the P directory's routines and `libmc_born_support`, built with the output's own flags, `gfortran -O`):

| Label | Work per point |
|---|---|
| B, HELAS only | the HELAS calls of `BORN` for every helicity (`SAVEAMP`), extracted from `born.f` |
| A, miss | a provider call for sector 1 on a new point: HELAS, colour sum, spin-correlated term |
| C, all sectors | provider calls for every sector at the same point (the amplitudes are reused) |
| D, sector 1 + links | A, plus the colour-linked Born of every link |

Per extra sector, (C − A)/(sectors − 1) is the provider's colour and spin work for one more sector. Per link, (D − A)/links is the cost of one colour-linked Born.

MadMatrix (`check_sa.exe perf --momenta`, through UMAMI, |M|² only, `FPTYPE=d`):
- per event, at 256 events per call, and at 16;
- one SIMD page per call (2 events at `simd_128`, 4 at `simd_256` and `avx512y`, 8 at `simd_512`), per call: the cost of a miss evaluated alone;
- four builds:
  - as generated (C-parity dedup where it is valid);
  - with `-DMADMATRIX_NOCSYM`, the full helicity sum;
  - each of those with and without helicity recycling.

Every timing is the minimum over blocks of 256 points (Fortran) or over calls (MadMatrix), with 3 repetitions. The local machine is shared, and the minimum is the reproducible number there.

Machines:
- local: Apple M5 Pro, arm64, NEON (`simd_128`, 2 doubles); gfortran 16.2 (Homebrew GCC), Apple clang 21. All local numbers below come from one pass at a load average below 10. An earlier pass at a load of 100–200 gave timings up to 40 % higher on both sides; the ratios moved by about 10 % or less.
- manneback, one exclusive node per job, GCC 13.3.0:
  - `mb-cas216`: Intel Xeon Silver 4214 (CascadeLake, AVX-512): `simd_128`, `simd_256`, `avx512y`, `simd_512`;
  - `mb-rom008`: AMD EPYC 7452 (Rome, AVX2): `simd_128`, `simd_256`.
- Only ratios measured inside one job are compared. Each job builds and times the Fortran side and every MadMatrix build. The C++ colour kernels come from a separate job on the same node.

### Results: local arm64, `simd_128`

Fortran provider, µs per Born point:

| Born | HELAS only (B) | miss (A) | all sectors (C) | per extra sector | per link |
|---|---|---|---|---|---|
| gg→tt̄ | 2.59 | 3.37 | 7.24 | 0.55 | 0.11 |
| uū→tt̄ | 0.46 | 1.68 | 3.66 | 0.40 | 0.11 |
| gg→tt̄g | 20.94 | 25.12 | 60.96 | 3.98 | 0.17 |
| ug→tt̄u | 4.48 | 10.27 | 20.46 | 1.13 | 0.18 |
| uū→tt̄g | 4.25 | 10.94 | 21.16 | 1.28 | 0.13 |
| ud̄→W⁺gg | 3.75 | 8.71 | 14.84 | 0.88 | 0.16 |
| ug→W⁺dg | 3.72 | 9.02 | 19.89 | 0.84 | 0.13 |
| ud̄→W⁺uū | 1.46 | 3.84 | 7.30 | 0.69 | 0.13 |
| uu→W⁺ud | 1.46 | 3.83 | 7.27 | 0.69 | 0.12 |

MadMatrix, µs per event at 256 events per call; "one page" is µs per call:

| Born | dedup | full sum | HR, dedup | HR, full sum (est.) | one page, full sum |
|---|---|---|---|---|---|
| gg→tt̄ | 0.701 | 1.351 | 0.242 | 0.466 | 3.04 |
| uū→tt̄ | 0.241 | 0.398 | 0.108 | 0.178 | 1.17 |
| gg→tt̄g | 4.228 | 8.349 | 1.542 | 3.044 | 16.96 |
| ug→tt̄u | 1.125 | 2.164 | 0.469 | 0.903 | 4.67 |
| uū→tt̄g | 1.097 | 2.112 | 0.437 | 0.841 | 4.54 |
| ud̄→W⁺gg | 1.770 | 1.765 | 0.621 | 0.623 | 3.83 |
| ug→W⁺dg | 1.730 | 1.732 | 0.562 | 0.562 | 3.79 |
| ud̄→W⁺uū | 0.916 | 0.914 | 0.310 | 0.309 | 2.12 |
| uu→W⁺ud | 0.925 | 0.927 | 0.295 | 0.296 | 2.17 |

"HR, full sum (est.)": for tt̄ and tt̄j, the recycling build with the dedup, scaled by the full-sum/dedup ratio of the plain build (1.7–2.0). The recycling build with `-DMADMATRIX_NOCSYM` is slower than this estimate (0.91 µs for gg→tt̄), because its recipe covers only half of the helicities ("Findings on the way"). For the W Borns there is no dedup, and the column is that measured build.

Ratios:

| Born | HELAS / full sum | HELAS / HR full sum | all sectors / (full sum + C++ algebra) | all sectors / (HR full sum + C++ algebra) | miss / one page |
|---|---|---|---|---|---|
| gg→tt̄ | 1.9 | 5.6 | 5.2 | 14.5 | 1.1 |
| uū→tt̄ | 1.2 | 2.6 | 9.1 | 20.2 | 1.4 |
| gg→tt̄g | 2.5 | 6.9 | 6.9 | 17.0 | 1.5 |
| ug→tt̄u | 2.1 | 5.0 | 9.1 | 20.7 | 2.2 |
| uū→tt̄g | 2.0 | 5.0 | 9.6 | 22.8 | 2.4 |
| ud̄→W⁺gg | 2.1 | 6.0 | 8.3 | 22.9 | 2.3 |
| ug→W⁺dg | 2.1 | 6.6 | 11.3 | 34.0 | 2.4 |
| ud̄→W⁺uū | 1.6 | 4.7 | 8.0 | 23.3 | 1.8 |
| uu→W⁺ud | 1.6 | 4.9 | 7.8 | 24.2 | 1.8 |

"C++ algebra" is the colour-density, link and spin kernel time per event of `colour_bench` (next sections), for every link and every gluon at once.

### Results: x86 (manneback)

Ranges over the nine Borns of the ratios defined in the arm64 tables (each node: one job for the Fortran and MadMatrix timings; the C++ algebra from an earlier job on the same node):

| Machine | Width | HELAS / full sum | HELAS / HR full sum | all sectors / (full sum + C++ algebra) | all sectors / (HR full sum + C++ algebra) | miss / one page |
|---|---|---|---|---|---|---|
| arm64 M5 Pro | `simd_128` | 1.2–2.5 | 2.6–6.9 | 5.2–11.3 | 14.5–34.0 | 1.1–2.4 |
| CascadeLake | `simd_128` | 1.2–2.4 | 2.1–6.8 | 5.9–11.1 | 13.8–29.3 | 1.1–2.3 |
| CascadeLake | `simd_256` | 2.2–5.4 | 4.0–14.1 | 12.3–25.1 | 26.9–63.5 | 1.0–2.6 |
| CascadeLake | `avx512y` | 2.3–5.8 | 4.0–15.3 | 13.8–26.4 | 30.1–66.5 | 1.1–2.7 |
| CascadeLake | `simd_512` | 1.8–4.7 | 3.4–13.9 | 10.6–21.5 | 23.5–54.3 | 0.5–1.1 |
| Rome | `simd_128` | 1.3–2.3 | 2.3–6.8 | 5.3–10.4 | 13.5–27.0 | 1.1–2.4 |
| Rome | `simd_256` | 2.4–5.4 | 4.2–14.2 | 12.4–24.6 | 29.8–59.2 | 1.3–2.8 |

In every row the smallest HELAS ratio is uū→tt̄, a single diagram with 8 good helicities, where the fixed cost of a MadMatrix call weighs most.

CascadeLake (`mb-cas216`, job 12401403), Fortran provider, µs per Born point:

| Born | HELAS only (B) | miss (A) | all sectors (C) | per extra sector | per link |
|---|---|---|---|---|---|
| gg→tt̄ | 6.26 | 8.06 | 17.93 | 1.41 | 0.26 |
| uū→tt̄ | 1.13 | 3.48 | 8.61 | 1.02 | 0.25 |
| gg→tt̄g | 51.93 | 64.40 | 147.71 | 9.26 | 0.35 |
| ug→tt̄u | 10.98 | 26.87 | 52.88 | 2.89 | 0.28 |
| uū→tt̄g | 10.99 | 27.30 | 53.14 | 3.23 | 0.29 |
| ud̄→W⁺gg | 9.04 | 21.47 | 36.50 | 2.15 | 0.28 |
| ug→W⁺dg | 9.32 | 22.30 | 46.05 | 1.83 | 0.45 |
| ud̄→W⁺uū | 3.67 | 9.56 | 17.97 | 1.68 | 0.27 |
| uu→W⁺ud | 3.67 | 9.61 | 18.06 | 1.69 | 0.27 |

CascadeLake, MadMatrix `avx512y`, µs per event at 256 events per call; "one page" (4 events) is µs per call:

| Born | dedup | full sum | HR, dedup | HR, full sum (est.) | one page, full sum | HELAS / full sum | HELAS / HR full sum |
|---|---|---|---|---|---|---|---|
| gg→tt̄ | 0.718 | 1.274 | 0.314 | 0.558 | 6.50 | 4.9 | 11.2 |
| uū→tt̄ | 0.275 | 0.484 | 0.161 | 0.283 | 3.18 | 2.3 | 4.0 |
| gg→tt̄g | 4.550 | 8.942 | 1.729 | 3.399 | 37.09 | 5.8 | 15.3 |
| ug→tt̄u | 1.236 | 2.355 | 0.510 | 0.972 | 10.75 | 4.7 | 11.3 |
| uū→tt̄g | 1.200 | 2.293 | 0.550 | 1.051 | 10.52 | 4.8 | 10.5 |
| ud̄→W⁺gg | 1.729 | 1.730 | 0.751 | 0.809 | 8.25 | 5.2 | 11.2 |
| ug→W⁺dg | 1.752 | 1.729 | 0.724 | 0.674 | 8.28 | 5.4 | 13.8 |
| ud̄→W⁺uū | 0.921 | 0.919 | 0.412 | 0.411 | 4.98 | 4.0 | 8.9 |
| uu→W⁺ud | 0.918 | 0.917 | 0.383 | 0.407 | 4.99 | 4.0 | 9.0 |

Rome (`mb-rom008`, job 12401404), Fortran provider and MadMatrix `simd_256`:

| Born | F HELAS only (B) | F miss (A) | F all sectors (C) | MM full sum | MM HR, full sum (est.) | MM one page (4 events) | HELAS / full sum | HELAS / HR full sum |
|---|---|---|---|---|---|---|---|---|
| gg→tt̄ | 6.32 | 8.03 | 17.04 | 1.346 | 0.549 | 6.40 | 4.7 | 11.5 |
| uū→tt̄ | 1.05 | 3.50 | 8.35 | 0.433 | 0.249 | 2.76 | 2.4 | 4.2 |
| gg→tt̄g | 47.73 | 57.90 | 122.15 | 9.513 | 3.368 | 38.91 | 5.0 | 14.2 |
| ug→tt̄u | 10.73 | 26.56 | 48.90 | 2.254 | 0.929 | 9.97 | 4.8 | 11.6 |
| uū→tt̄g | 10.76 | 26.79 | 49.04 | 2.174 | 0.932 | 9.73 | 4.9 | 11.5 |
| ud̄→W⁺gg | 8.61 | 20.77 | 32.74 | 1.680 | 0.760 | 7.74 | 5.1 | 11.3 |
| ug→W⁺dg | 8.84 | 21.00 | 40.93 | 1.646 | 0.675 | 7.70 | 5.4 | 13.1 |
| ud̄→W⁺uū | 3.42 | 8.93 | 16.35 | 0.883 | 0.370 | 4.54 | 3.9 | 9.2 |
| uu→W⁺ud | 3.14 | 8.62 | 15.91 | 0.993 | 0.366 | 4.98 | 3.2 | 8.6 |

The full tables of every width are in the kit (`results/tables_arm64.md`, `results_x86/tables_*.md`).

What this means for a job, as an estimate that applies the `avx512y` ratios to the shares of the 3b profile: in a tt̄ `gg` FO job (width 16) the provider took 26 % of the time, 17 % of it in HELAS. At `avx512y` the gg→tt̄ HELAS part shrinks 4.9× (11× with recycling over the full sum). The rest of the provider's work (colour, spin, copies) shrinks to almost nothing: the C++ algebra costs 0.03 µs per gg→tt̄ point, against 1.8 µs for one sector in Fortran (A − B). The Born share would fall from 26 % to about 2–4 %, plus the bridge's own cost. Processes with more sectors, helicities and colours gain more (gg→tt̄g: 5.8× and 15× on HELAS).

### Agreement of |M|² (Fortran against MadMatrix)

Local arm64, `simd_128`, plain MadMatrix build, relative difference per point:

| Born | median | 99.9th percentile | maximum | points above 1e-12 | \|M\|² at the worst point / median \|M\|² |
|---|---|---|---|---|---|
| gg→tt̄ | 2.2e-16 | 1.4e-15 | 2.0e-15 | 0 | 1.7 |
| uū→tt̄ | 2.2e-16 | 1.1e-15 | 1.8e-15 | 0 | 1.3 |
| gg→tt̄g | 4.4e-16 | 4.3e-14 | 1.7e-12 | 2 | 1.5e4 |
| ug→tt̄u | 4.4e-16 | 2.7e-14 | 1.5e-12 | 1 | 2.0e2 |
| uū→tt̄g | 4.4e-16 | 3.4e-14 | 1.6e-12 | 1 | 2.9e4 |
| ud̄→W⁺gg | 5.6e-16 | 1.5e-13 | 4.7e-12 | 2 | 4.7e4 |
| ug→W⁺dg | 5.6e-16 | 1.4e-13 | 5.5e-12 | 4 | 3.9e5 |
| ud̄→W⁺uū | 5.6e-16 | 9.2e-14 | 1.2e-12 | 1 | 9.5e2 |
| uu→W⁺ud | 5.6e-16 | 4.9e-14 | 1.1e-12 | 1 | 2.6e2 |

- The recycling builds agree with the plain builds to 1.4e-13 or better, and the full-sum builds with the dedup builds to 5e-14 or better.
- On x86 the maximum reaches 8.6e-12 (ud̄→W⁺gg, `simd_128`); it changes with the SIMD width (FMA contraction and summation order), the median does not.
- The tails sit at near-singular points (|M|² 10²–10⁵ times the median). There, most likely, the diagrams are much larger than their sum, and rounding differences in each of them survive the cancellation.

### Colour and spin algebra in C++ (`colour_bench`)

`colour_bench.cc` times, in the vector extension MadMatrix uses (2, 4 or 8 doubles per vector), what the NLO Born needs beyond |M|², from the JAMPs of every helicity of one page:
- **density**: ρ_ij = Σ_h J_i(h) J_j(h)*, i ≤ j;
- **links**: one colour-linked Born per link, Σ K^l_ij Re ρ_ij, with one ncolour × ncolour matrix per link;
- **spin**: for every gluon leg k, Σ over helicity pairs h, h' that differ only in leg k, of ⟨J(h)|C|J(h')⟩ (complex), with the full colour matrix C.

The matrices are dense and random, of each Born's sizes (colours, helicities, links, gluons). For reference, **sum** is MadMatrix's own colour sum of |M|². µs per event:

| Born | sum | density | links | spin | density + links + spin, arm64 | the same, `avx512y` | the same, Rome `simd_256` |
|---|---|---|---|---|---|---|---|
| gg→tt̄ | 0.0185 | 0.0031 | 0.0021 | 0.0289 | 0.034 | 0.028 | 0.024 |
| uū→tt̄ | 0.0068 | 0.0016 | 0.0021 | — | 0.004 | 0.002 | 0.003 |
| gg→tt̄g | 0.2337 | 0.0247 | 0.0284 | 0.4784 | 0.532 | 0.358 | 0.341 |
| ug→tt̄u | 0.0532 | 0.0119 | 0.0096 | 0.0646 | 0.086 | 0.041 | 0.040 |
| uū→tt̄g | 0.0533 | 0.0124 | 0.0095 | 0.0665 | 0.088 | 0.041 | 0.040 |
| ud̄→W⁺gg | 0.0117 | 0.0024 | 0.0015 | 0.0193 | 0.023 | 0.018 | 0.017 |
| ug→W⁺dg | 0.0117 | 0.0024 | 0.0015 | 0.0193 | 0.023 | 0.019 | 0.017 |
| ud̄→W⁺uū | 0.0081 | 0.0018 | 0.0015 | — | 0.003 | 0.003 | 0.003 |
| uu→W⁺ud | 0.0077 | 0.0018 | 0.0015 | — | 0.003 | 0.003 | 0.003 |

The columns sum to spin, and the arm64 total, were measured on arm64 at a high load (an upper bound). The spin kernel dominates. It rebuilds C·J for every helicity and can be made cheaper, but it is already small.

## Colour and spin algebra: C++ or Fortran

Decision 9 (2026-12-19) kept the colour and spin algebra in the Fortran provider: "That algebra is cheap, and it already depends on the FKS sector." Step 0 says otherwise. It is not cheap next to batched helicity amplitudes, and its sector dependence is only a choice of which results to read.

| | Fortran provider (plan as written) | MadMatrix (proposed) |
|---|---|---|
| Colour/spin work per point | per sector: 0.4–4 µs (arm64), 1–9 µs (x86); every sector redoes the colour sum, spin term and links | once for all sectors: 0.003–0.53 µs (arm64), 0.002–0.36 µs (`avx512y`) |
| Data moved to Fortran per event | the JAMPs: helicities × amplitude orders × colours complex numbers (gg→tt̄g: 32 × 6 × 16 bytes = 3 kB) | a few numbers per link, per gluon and per squared order (gg→tt̄g: 25 doubles for the Born, links, spin terms and flows; the per-helicity and diagram weights only when asked) |
| Generated Fortran ME code | a new per-provider colour routine (`born_support.py`), which Phase 3e then removes | none: the Fortran side is tables and generic code |
| Prefetch key | the same (momenta, flavour row, model epoch) | the same; one evaluation serves every sector |
| GPU later | JAMPs leave the device | only the results leave the device |
| UMAMI | one key | five output keys and six meta keys (draft below) |
| Work in MadMatrix | JAMP output in `sigmaKin` | the same, plus link matrices, spin pairs and an epilogue in `sigmaKin` |

The only argument left for Fortran is development time, and it is short: the colour matrices of every link and the spin pairs are already computed in Python for `born_support.json`. The rule that long-term code efficiency comes before development time settles it.

The proposal: the MadMatrix Born library returns every sector-independent quantity of the Born. The Fortran provider keeps only the map from a sector to those quantities.

## Design, as built

The six items of the plan, as built. Where the build departs from the approved design, the item says so.

### 1. UMAMI 1.6 (draft, local, not published)

`madspace/include/madspace/umami.h` sets `UMAMI_MINOR_VERSION` to 6. A unit test keeps the generated copies of the header in step with it. Every 1.5 key keeps its value. A 1.5 caller is unaffected. A 1.6 caller sees a 1.5 library's missing outputs as unsupported (the `umami_supported_outputs` count).

The keys follow the rule the user set on 2026-12-23 (`dev/notes/nlo_madmatrix_ewsudakov_phase3f.md`, section 8): every key of the `madspace-fks` branch keeps its name, number and shape; where both sides have the same object, we use theirs; our other keys come after theirs. `madspace-fks` itself stays at 1.5, with provisional keys: META 18 (`EW_SUDAKOV_INTERFERENCE_COUNT`), IN 19–20 (`SPIN_LEGS`, `SPIN_VECTORS`) and OUT 15–22 (`COLOR_CORRELATED`, `SPIN_CORRELATED`, `LOOP`, four EW Sudakov outputs, `COLOR_FLOW_WEIGHTS`). The header carries them verbatim. Two are objects of the Born, and the Born returns them:
- `UMAMI_OUT_COLOR_CORRELATED`: ⟨T_m·T_n⟩ for the pairs m < n of coloured legs, every leg taken as outgoing. This is the MadFKS colour link of m ≠ n (`fks_common.legs_to_color_link_string`; for q q̄ → ℓ⁺ℓ⁻ the link is −C_F times the Born), so it replaces 3c's own colour-linked output with the same matrices, in another order. The link of a massive leg with itself, which MadFKS also writes, is C_m/2 times the Born, and the provider computes it from the Born (`mm_half_casimir`). The links of a QED correction are charge links: only those between two coloured legs can be colour requests (`born_support.madmatrix_colour_links`).
- `UMAMI_OUT_COLOR_FLOW_WEIGHTS`: shape (colour count), summed over the amplitude orders. The library averages it as the matrix element; its users take only ratios (`get_born_flow_weights`, `flow_fraction` of the MC counterterms). The provider needs the flows of each amplitude order, so for a Born with several the loader computes them from `UMAMI_OUT_COLOR_AMPLITUDES` (Σ_h |J_m,i(h)|²).

Their `UMAMI_OUT_SPIN_CORRELATED` contracts the Born with given spin vectors (`UMAMI_IN_SPIN_LEGS`, `UMAMI_IN_SPIN_VECTORS`). It is not 3c's spin-correlated output, which is renamed `UMAMI_OUT_HELICITY_FLIP`.

Output keys, all `double`. The event index is contiguous, then the dimensions of the shape in order (Fortran `(n, …)`):

| Key | Value | Shape | Meaning |
|---|---|---|---|
| `UMAMI_OUT_COLOR_CORRELATED` (madspace-fks) | 15 | (squared-order count, pair count) | ⟨T_m·T_n⟩ times the Born of each pair of `UMAMI_META_COLOR_LINKS`, normalised as the matrix element (the Fortran `sb_sf` Borns of m ≠ n without their g²); unsupported for an extra counterterm |
| `UMAMI_OUT_COLOR_FLOW_WEIGHTS` (madspace-fks) | 22 | (colour count) | Σ_h Σ_m \|J_m,i(h)\|², the `jamp2` of the Fortran Born summed over helicities, averaged as the matrix element |
| `UMAMI_OUT_HELICITY_MATRIX_ELEMENTS` | 23 | (amplitude-order count, helicity count) | colour-summed square of each amplitude order alone, at each row of `UMAMI_META_HELICITIES`, normalised as the matrix element; 0 for a row that does not contribute |
| `UMAMI_OUT_HELICITY_FLIP` | 24 | (squared-order count, spin-leg count, 2) | real and imaginary parts, for each leg k of `UMAMI_META_SPIN_LEGS`, of the Fortran `ANS(2)`: the sum, over the helicity rows h whose λ_k is that of the first row, of Σ_ij C_ij J_j(h with λ_k reversed) J_i(h)*, normalised as the matrix element |
| `UMAMI_OUT_COLOR_AMPLITUDES` | 25 | (helicity count, amplitude-order count, colour count, 2) | the JAMPs, not normalised: the loader's flows per amplitude order when there are several, and validation |

The diagram weights are the existing `UMAMI_OUT_DIAGRAM_AMP2`, and the Born per squared order is the existing `UMAMI_OUT_SQUARED_ORDERS`.

Meta keys:

| Key | Value | Type | Meaning |
|---|---|---|---|
| `UMAMI_META_AMPLITUDE_ORDER_COUNT` | 19 | `int` | number of amplitude orders (1 without split orders) |
| `UMAMI_META_AMPLITUDE_ORDER_SQUARES` | 20 | `int[amplitude-order count]` | 0-based squared order of each amplitude order times itself |
| `UMAMI_META_DIAGRAM_AMPLITUDE_ORDERS` | 21 | `int[diagram count]` | 0-based amplitude order of each diagram |
| `UMAMI_META_HELICITIES` | 22 | `int[helicity count × particle count]` | the helicity table, in the row order of the outputs |
| `UMAMI_META_COLOR_LINK_COUNT`, `UMAMI_META_COLOR_LINKS` | 23, 24 | `int`, `int[pair count × 2]` | the 1-based legs (m, n), m < n, of each pair of `UMAMI_OUT_COLOR_CORRELATED`, in its order; 0 pairs for a library without it |
| `UMAMI_META_SPIN_LEG_COUNT`, `UMAMI_META_SPIN_LEGS` | 25, 26 | `int`, `int[spin-leg count]` | the massless vector legs (gluons, photons) that have a helicity-flip output |
| `UMAMI_META_COLOR_BASIS` | 27 | `const char*` | fingerprint of the colour basis, the colour matrix and every colour-correlation matrix |

An NLO Born library also answers the released `UMAMI_META_COLOR_REPRESENTATIONS`, which every flavour row of a grouped library shares: with `UMAMI_META_COLOR_LINKS` it describes the pairs without the manifest.

Changes from the approved design:
- The first three meta keys are new. The helicity squares, the flows and the diagram weights belong to amplitude orders. A library evaluated at unit couplings must say which order each belongs to, so that the caller can restore its coupling powers.
- `UMAMI_OUT_HELICITY_MATRIX_ELEMENTS` is per amplitude order, not per squared order. It feeds the Fortran `helicity_orders`, which is per amplitude order.
- The keys were renumbered to the `madspace-fks` list on 2026-12-24 (above). Before, 3c had META 18–26 and OUT 15–19, with its own colour-linked output (MadFKS links, self-links included) and flows per amplitude order. Pointwise dumps of every `BornResult` field, before and after, on the Born providers of 42 P directories (Drell–Yan, tt̄, W+j and tt̄+j, flavour-grouped or not; u ū → d d̄ with two amplitude orders; u ū → jj jj, jj = g a, with an extra counterterm) agree: the links of two distinct legs are bit-identical, the self-links of massive legs and the flow fractions differ at 4·10⁻¹⁶, everything else is identical.

Inputs: the Born uses `MOMENTA`, `FLAVOR_INDEX`, `G_STRONG` and `G_EW` (blocks of ones, as the real bridge), later `HELICITY_INDEX` (Phase 3e), and `UMAMI_IN_G_STRONG_EXTRA_SCALE` = 21, the 1.6 draft input of running parameters (Phase 3e item 1). Charge links need no key: they are Q_m Q_n times the Born, and the charges of each flavour row are already in the provider's request (`BornRequest%charges`).

`test_fortran_born_loader_uses_the_umami_enumerators` (`tests/unit_tests/iolibs/test_nlo_real_offload_contract.py`) checks the Fortran loader's constants against the header.

Coordination: the Phase 3e work proposes a per-lane input for the running-coefficient reals (K4) in the same 1.5 → 1.6 bump, and an ME journal whose kinds `born`, `born_colour`, `born_spin` and `born_hel` correspond to `UMAMI_OUT_SQUARED_ORDERS`, `UMAMI_OUT_COLOR_CORRELATED`, `UMAMI_OUT_HELICITY_FLIP` and `UMAMI_OUT_HELICITY_MATRIX_ELEMENTS`. One bump for both, agreed once with the #512 author.

### 2. Output: one MadMatrix Born library per Born provider

- `madmatrix/nlo_born.py` writes `NloBornData.h` for the Born of each provider's source P directory:
  - the Born colour matrix and the matrix of ⟨T_m·T_n⟩ of every pair of coloured legs, as exact fractions, packed as the `CF` of `born.f` (colour pairs i ≤ j, off-diagonal entries doubled), and the colour representation of every leg;
  - the spin legs: the massless vector bosons, the only mothers whose spin correlation the FKS subtraction uses (`sborncol_fsr`, `sborncol_isr`);
  - the amplitude order of each diagram;
  - a fingerprint of all of it.
- `generate_born_process` (`madmatrix/output.py`) writes:
  - the library `PMM_B<born>_B`, built with the reals (its directory is in `NLO_REAL_DIRS` of the P directory's `nlo_real_offload.mk`);
  - `nlo_born_manifest.json` in the source P directory. It holds the provider, the library id, the process and colour-basis fingerprints, the dimensions, the squared and amplitude orders, the diagram orders, the colour of every leg, the colour pairs and the spin legs. It also holds the rows of `born.f`'s `NHEL` in the library's order, and for each sector its flavour row and spin-leg slot. Output stops if the library's helicity set is not that of `born.f`.
- `backend/common/NloBorn.{h,cc}` compute the outputs from the backend's `calculate_jamps`, one page at a time, over every good helicity row and its C-parity mirror. The C-parity dedup does not apply: the spin term needs every row.
- `cpu/umami.cc` and `simd/umami.cc` answer the new keys when `NloBornData.h` is present. `madmatrix.mk` then adds `NloBorn.o`, for the C++ backends except `FPTYPE=dd`.
- The process fingerprint covers `NloBornData.h` (its SHA-256) and UMAMI minor version 6.
- A provider keeps the Fortran Born (`fortran_reason` in the manifest) for an EW Sudakov output, polarised Born legs, decay chains or bound states in the Born, a model with running parameters (`running.py`), and couplings that depend on the scale beyond α_s.
  - Running parameters are checked on their own, not only through `scale_dependence`. The library runs at unit couplings and the provider restores g^QCD e^QED, which a Born with running parameters is not. A library that evolves them (Phase 3e item 1) still needs g at the extra scale per event, which this Born path does not pass, and without it silently keeps card values.
- Not built:
  - Helicity recycling over the full helicity set. The Born library computes every row with `calculate_jamps`.
  - The per-row identical-particle factor in the manifest. The library's `sigmaKin` applies its own per-flavour factor. The provider-level validation compares it with `IDEN_VALUES` for every sector, grouped outputs included; nothing checks it at load.

### 3. Provider (generic Fortran)

- `born_support.finalize` reads the manifests (`madmatrix_born_manifests`). `madmatrix_born_mismatch` keeps the Fortran Born, with a log line, for a manifest that does not match its provider: coupling orders other than QCD and QED, dimensions, FKS sectors, colour links, spin legs.
- Each provider that has a library gets `mcb_provider_mm_<n>` in its adapter (`Source/BornSupport/p<n>/adapter.f`), called first by `mcb_provider_<n>`. It:
  - maps the request's sector to its flavour row, link slot and spin slot;
  - takes the library's sector-independent outputs at unit couplings and scales each squared order by g^qcd e^qed (e = Re GAL(1), as in the real offload);
  - applies the post-processing of the Fortran `sborn_amp`, `sb_sf_density`, `sborn_sf` and `sborn_hel`: order tables, thresholds, normalisations;
  - computes the charge links as Q_m Q_n × the Born, from the request's charges.
- It declines (the Fortran Born serves) extra counterterm MEs, EW Sudakov single-helicity requests, and requests to a disabled library. The Fortran Born code therefore stays in every adapter. It also serves `MG7_NLO_BORN_BACKEND=fortran`.
- `result%diagrams` holds the weight of diagram d at index d, where the Fortran Born accumulates per amplitude. The two agree at the channel diagrams unless a diagram with several amplitudes (a four-gluon vertex) comes before a channel diagram. Their only reader, `include_multichannel_enhance_buffered`, reads the channel diagrams (`mapconfig`).
- In record mode a request returns zeros of the shapes its callers copy (`born_recorded_result` in `mc_born_types.f90`). The Fortran Born caches nothing.

### 4. Bridge

Built differently from the design: there is no C++ bridge and there are no `mg7_nlo_born_*` entry points.
- `Template/NLO/Source/BornSupport/mc_born_madmatrix.f90`, linked into `libmc_born_support` (with `-ldl` on Linux), loads each UMAMI library itself through `iso_c_binding` (`dlopen`, `dlsym`).
- Why:
  - the Born requests of every P directory already arrive in that one library (an MC@NLO history can query any provider);
  - the provider is Fortran, and the UMAMI C ABI can be called from Fortran directly;
  - a C++ bridge would add a layer and a second queue.
- Locating the library and card: as the real bridge does. `MG7_NLO_REAL_LIBRARY_DIR` and `MG7_NLO_REAL_PARAM_CARD`, or else `lib/` next to `libmc_born_support` and the compiled card in `../Source`. The library name carries the reals' backend, floating-point type and library tag, which the makefile writes from `make_opts` into `mc_born_madmatrix_build.inc`.
- Checks at load:
  - UMAMI major version 1, minor version at least 6;
  - the process fingerprint, the coupling names and the colour-basis fingerprint;
  - the dimensions, and the order, diagram, link and spin-leg tables, against `mc_born_madmatrix_table.inc` (written by `born_support.finalize` from the manifests).

  A mismatch or a failed load disables that provider's library, with a message, and the Fortran Born serves.
- Evaluation: at unit couplings, so one evaluation serves every sector of its flavour row and every α_s.
- Cache: keyed by the momenta in the request's frame, the flavour row and the model configuration epoch. There is no g in the key: a new g is a rescale, not a miss. The library reads the parameter card once, so it serves only the configuration epoch of its first use; later epochs get the Fortran Born.
- Backend: the run card's `nlo_real_backend`, compiled in; the Source build remakes `BornSupport` at every launch. `MG7_NLO_BORN_BACKEND` overrides it at run time, and `fortran` keeps the Fortran Born. A GPU backend has no Born library yet, so it gets the Fortran Born.
- Counters, printed at the end of an FO job: `MG7 NLO Born provider <n>: lookups, hits, evaluated alone, prefetched, prefetched and used, prefetched unused, library calls`.

### 5. FO prefetch

- In the prefetch pass of each lane, `fo_prefetch_draw` (`driver_mintFO.f`) records:
  - the lane's n-body Born: every Born flavour configuration when grouped, the picked sector's Born otherwise. `fo_prefetch_born_nbody` repeats the n-body kinematics and cuts of `sigint`.
  - for each member, the Borns at `p_born`, `p_born_coll`, `p_born_ev` and `p_born_norad`, under the cut conditions of `sigint`.

  It records no n-body Born for `abrv = 'real'`.
- The stages of the real prefetch drive those of the Born. `mg7_fo_real_prefetch_begin`, `_record`, `_dispatch` and `_report`, in the generated `nlo_real_offload.f90`, call `born_prefetch_begin`, `_recording`, `_dispatch` and `_report` of `mc_born_support`. The dispatch evaluates the Borns first, one library call per provider, then the reals. The Born counters are printed in every prefetch mode.
- The width of a call does not change a result, since MadMatrix computes each event alone. A prefetched Born therefore has the bytes of a Born evaluated alone, which the FO check below confirms.
- In every prefetched run below, each provider lookup of the FO job found a prefetched entry (none evaluated alone). The virtual's Born readers (`binothlha_frame`, `PickHelicityMC`) were not changed.

### 6. MC@NLO

Not built in 3c; `dev/notes/nlo_mcatnlo_born_batches.md` records what was built instead of the two options below. In `mc_native_cohort` the lanes advance until they wait for a real, and the Born is evaluated inline, never suspended. Batching it needs one of:
- Born suspension points in `sigintF_advance`;
- recording a lane's Born requests at its first real wait, so that only the Borns after that wait batch.

Until then an MC@NLO Born is evaluated alone, at width 1 (one page per point). This is correct, and per step 0 as fast as a Fortran miss or faster, except at `simd_512`.

### Phase 3e hooks

These are the Fortran pieces 3c keeps, and how 3e removes them without redoing 3c:

| Kept in 3c | 3e route |
|---|---|
| EW Sudakov single-helicity Born | `HELICITY_INDEX` input (exists), same library |
| EW Sudakov interferences | `UMAMI_OUT_COLOR_AMPLITUDES` of the Born and of the modified Born library, contracted generically |
| extra counterterm MEs (`extra_cnt`) | one more Born library each, listed in the manifest, same outputs |
| μ_R-dependent Borns | evaluate with the actual couplings and put μ_R in the prefetch key |
| Borns with running parameters | physical G and g at the extra scale per lane (3e item 1's `UMAMI_IN_G_STRONG_EXTRA_SCALE`), g and g' in the prefetch key, no g rescaling; the test is the manifest's per-ME `running` entry |
| misses | already MadMatrix at width 1 in 3c |

### What Phase 3d reuses

- The library: the virtual's Born interference needs the Born JAMPs per helicity. They are inside the same `sigmaKin`, so 3d can contract them in C++ without an ABI output.
- The helicity map: the identity for the step-0 Borns, checked by output (item 2). The helicity 3d receives from `PickHelicityMC` indexes the same rows, once output checks that MadLoop's table has the same order.
- The bridge: the Fortran loader of item 4 (`mc_born_madmatrix`), with its cache and its record and dispatch stages.

Changes to any of the three are agreed between the 3c and 3d work first, so that the two stay aligned.

### Merging with Phase 3e item 1 (running parameters)

Item 1 (not in this base) touches the same places:
- `madspace/include/madspace/umami.h`: both bump to 1.6. 3c appended META 18–26 and OUT 15–19; item 1 appended one input, `UMAMI_IN_G_STRONG_EXTRA_SCALE` = 19. Both kept, then renumbered after the `madspace-fks` keys (item 1 above): META 19–27, OUT 15, 22–25, IN 21.
- `backend/{cpu,simd}/umami.cc`, near `computeDependentCouplings` in `umami_matrix_element`: 3c adds the Born outputs; item 1 passes the evolved parameters there.
- `madmatrix/output.py`: item 1 removes "running elements of the model" from `scale_dependence`. `nlo_born_fortran_reason` therefore checks running parameters itself (see "2. Output"), so the merge cannot send running Borns to MadMatrix.

## Validation

Two layers, to keep the algebra apart from the rounding of two HELAS implementations:

1. **Algebra**, at 1e-13 relative at every point. The new outputs are compared with the Fortran provider's colour and spin routines fed with MadMatrix's own JAMPs (`UMAMI_OUT_COLOR_AMPLITUDES`). This covers the Born, the squared orders, the per-helicity weights, the links, the spin term, the flows and the diagram weights, per physical Born row. The spin term is complex and can be small, so its difference is taken relative to the Born.
2. **Amplitudes**: MadMatrix against the Fortran Born on the same points. Step 0 shows that 1e-12 cannot hold at every point. The rule, per output and Born row: 99.9th percentile below 1e-12 and maximum below 1e-10.
   - Colour links are measured relative to max(|link|, |Born|). A link can cancel to 10⁻⁴ of the Born, where rounding of the Born's size is all that is left of it.
   - Diagram weights are compared at the channel diagrams only, as fractions of their sum. Their reader uses only those ratios, and the Fortran Born stores them per amplitude (see "3. Provider").
   - The spin term also tests that MadMatrix's `vxxxxx` and ME-frame conventions match the Fortran ones.

Then:
- FO with the Born prefetched against evaluated alone: byte-identical output, and no Born evaluated alone in the prefetched run;
- cross sections against the Fortran Born for DY, tt̄, W+j and tt̄j, grouped and physical;
- cost (L9): the Born share before and after, at `simd_128` and `simd_256`/`avx512y`.

## Validation results

All on local arm64, `simd_128`, double precision.

**Algebra (layer 1).** 20,480 RAMBO points per Born. All 32 Born libraries of the tt̄, DY, W+j and tt̄j outputs pass, physical and grouped, for every flavour row:
- no row above 1e-13;
- width 1 and chunks of 7 events are byte-identical to the full batch.

Every one of these Borns has one squared order: a multi-order Born has not been checked pointwise.

**Provider (layer 2).** The MadMatrix provider against the Fortran provider (`MG7_NLO_BORN_BACKEND=fortran`), for every field of `BornResult`, every sector, colour link and charge pair. 300 points per P directory (200 for physical tt̄), with g scaled by 1.1 on every second point to test the rescale. All 39 Born P directories of the eight outputs pass:

| Outputs | worst field, maximum relative difference |
|---|---|
| DY, grouped and physical | 2.3e-15 |
| tt̄, grouped and physical | 9.5e-14 |
| W+j, grouped and physical | 3.1e-13 |
| tt̄j, grouped and physical | 6.0e-13 (gg→tt̄g) |

- On their own scale the tt̄j colour links differ by up to 3.6e-12: uū→tt̄g, link (4, 5), where |link|/Born is 1.2e-3. On the Born scale this is below 1.7e-14.
- The charge-link fields are zero on both sides (QCD-only Borns), so QED charge links are not validated.

**FO (step 8).** Each output at `simd_128`, width 16, seed 4242: 2000 × 3 grid points, then 5000 × 3, `FKSExplicitSum` on. Three runs:
- `v16on`: Born and reals prefetched;
- `v16off`: `MG7_FO_REAL_PREFETCH=0`, everything evaluated alone;
- `v16fb`: `MG7_NLO_BORN_BACKEND=fortran`, reals prefetched.

| Output | `v16on` against `v16off` | Born evaluated alone in `v16on` | σ, MadMatrix Born (pb) | MadMatrix against Fortran Born: total | worst job |
|---|---|---|---|---|---|
| DY grouped | byte-identical, 11 files | 0 of 55,316 | 2072.37 ± 17.1 | −2.9e-8 | 5.8e-8 |
| DY physical | byte-identical, 21 files | 0 of 55,420 | 2107.26 ± 12.4 | 6.8e-10 | 1.9e-9 |
| tt̄ grouped | byte-identical, 16 files | 0 of 41,832 | 683.65 ± 7.2 | −2.7e-9 | 2.9e-8 |
| tt̄ physical | byte-identical, 16 files | 0 of 41,832 | 673.53 ± 7.4 | −1.3e-10 | 4.8e-9 |
| W+j grouped | byte-identical, 31 files | 0 of 69,694 | 5440 ± 157 | 2.6e-3 (0.09 σ) | 5.8e-2 |
| W+j physical | byte-identical, 31 files | 0 of 70,036 | 5972 ± 161 | −8.0e-3 (0.30 σ) | 4.3e-2 |
| tt̄j grouped | byte-identical, 41 files | 0 of 132,727 | 910 ± 123 | −2.4e-6 | 1.0e-4 |
| tt̄j physical | byte-identical, 41 files | 0 of 97,112 | 731 ± 113 | 1.5e-6 | 7.4e-6 |

Every Born request of the integrand was prefetched. One library call serves 15 to 34 points on average (tt̄: 2,466 calls for 41,832 points; W+j physical: 4,608 for 70,036).

The W+j differences do not come from the MadMatrix Born:
- **A bug of the Fortran Born, at base.** One point of grouped W+j, P0_gQ_Qveep, gives −2.18e6 with the Fortran Born and 2.36 with MadMatrix. It is point 1709 of the first grid iteration, with the same random numbers in both runs. Base (`c15f9b2768`, regenerated) gives −2.18e6 too. Its helicity filter learns from a Born at zero momenta and then returns 0 for every helicity, so the real's soft limit is dropped while its soft counterterm stays. See "Fortran Born helicity filter" below.
- **The rest is the divergence of adaptive integration.** Apart from that point, the per-point integrands of the first iteration differ by 1e-10 to 1e-8. That is the 1e-13 Born difference, amplified where the real and its counterterms cancel. The grids adapted on them differ, and from the second iteration on the points differ.
  - With one integration iteration, the other jobs agree within 5e-5 (grouped) and 2.4e-4 (physical).
  - Scaling the MadMatrix Born alone by (1 + 1e-14) moves a job by up to 2.8e-6 after one iteration.
  - Job-level differences after three iterations are therefore statistical; the totals agree within 0.3 σ.
- **Confirmed with the fix of the Fortran Born** (PR #690, against `main`; not in this base, so it was checked on this commit with the fix applied; merged into the NLO grouping branch on 2026-12-23). After one iteration, with the same seed:
  - grouped W+j: the Fortran Born agrees with MadMatrix to −3.1e-7 in total, worst job 2.9e-6 (before: 4.5e-2 and 0.26);
  - P0_gQ_Qveep: 974.07379 pb with both Borns, against 1228.22 with the unfixed Fortran Born;
  - physical W+j is unchanged (−4.9e-5, worst job 2.4e-4): adaptive divergence only.

**MC@NLO.** 1000 events each, `launch aMC@NLO -p`, MadMatrix Born against `MG7_NLO_BORN_BACKEND=fortran`. There is no Born prefetch in MC@NLO: each Born is evaluated alone, at width 1.
- DY grouped: 2095 ± 6.3 pb for both. The channel cross sections agree within 1e-8.
- tt̄ physical: 678.3 ± 4.7 pb for both. The channels agree within 1.5e-7, and every event has the same particles.
- The events are not byte-identical: the grids adapt on the 1e-13 differences, and the momenta move by 1e-8 to 1e-7.

**Unit tests** (`test_manager.py -p U`):
- `test_born_support` 42, `test_nlo_provider_packing` 6, `test_born_amplitude_cache` 9, `test_provider_buffered_born` 6, `test_real_helicity_filter` 12, `test_nlo_single_lane_preparation` 5, `test_flavour_coupling_checks` 4: OK.
- `test_nlo_real_offload_contract`, 20 tests: only `test_bridge_rebuild_binds_model_precision_and_library_tag` fails, sometimes. It is the make 3.81 mtime flake: base fails it 4 times in 5, this tree 7 times in 8. Its fix, f1c1af3fc2, is not in this base. Applied by hand (it conflicts with this work in `madmatrix/output.py`, in context lines only), the module passes 3 times in 3 (21 tests).
- `test_export_fks`, 48 tests:
  - `testIO_test_pptt_fksrealew` and `testIO_test_wprod_fksew` fail at base too (golden drift).
  - `test_w_nlo_gen_qcd` failed with this work. The DP-terminal proof (`madgraph/loop/dp_terminal_proof.py`) refused the new empty `MADMATRIX_OBJECTS =` line of `providers.mk`. Now the line is written only for a provider with a library, and the proof accepts exactly that line. The test passes.
- `test_dp_terminal_wavefunctions`, 61 tests: `test_model_source_is_scanned_and_cannot_be_omitted_from_manifest` fails at base too.

**Cost.** Not measured yet. It needs manneback or lemaitre4, with every compared configuration timed in one job.

## Proposed changes to the plan (not applied)

For the plan's owner to apply or reject:
1. **Decision 9**: "MadMatrix computes the Born helicity amplitudes and the colour and spin algebra; the Fortran provider maps each sector to these sector-independent results." With the step-0 numbers.
2. **Phase 3c "Principle"**: rewrite as above. Drop "That algebra is cheap, and it already depends on the FKS sector."
3. **Item 1**: the keys as built ("1. UMAMI 1.6"): the outputs, plus three order meta keys the design did not have. `UMAMI_OUT_HELICITY_MATRIX_ELEMENTS` is per amplitude order. `UMAMI_OUT_COLOR_AMPLITUDES` stays, for validation and 3e.
4. **Item 2**:
   - the full good-helicity set, with no C-parity dedup and, for now, no helicity recycling;
   - the Born manifest (`nlo_born_manifest.json`) as the contract between output and provider;
   - the union over frame masks;
   - the helicity map, which is the identity for every Born built so far.
5. **Item 3**: no colour routine is needed. The Fortran Born stays for the requests the library declines and for `MG7_NLO_BORN_BACKEND=fortran`. In an mg7 output a miss goes to MadMatrix at width 1, never to Fortran `sborn`.
6. **Item 4**: the bridge is the Fortran loader in `libmc_born_support`: one library for the whole output, since an MC@NLO history queries any provider. It has no C++ entry points. The cache and prefetch key has no g: the library runs at unit couplings and the provider rescales.
7. **Item 5**: the Born backend follows `nlo_real_backend`; `MG7_NLO_BORN_BACKEND` overrides it at run time.
8. **Item 6**: deferred, for the reason in "6. MC@NLO".
9. **Step 0**: replace the instruction by the result: go, with the numbers of this note.
10. **Validation**: the two layers and the tail rule above, instead of 1e-12 at every point. Links are measured on the Born scale and diagram weights at the channel diagrams.
11. **Phase 3d**: the Born JAMPs are available inside the library, so 3d needs no JAMP output; the bridge it reuses is this Fortran loader.

## Findings on the way

- **Helicity-recycling recipe and the C-parity dedup.** The recipe (`HelRecyclingFilter.json`, `HelRecyclingRecipe.json`) is written at output time for the dedup representatives only (8 of 16 rows for gg→tt̄). When the dedup is off, the other rows have no recipe row and `hr_page` computes them with `calculate_jamps`: 0.91 µs for gg→tt̄ instead of about 0.47. `sigmaKin` turns the dedup off by itself when it captures squared orders (`SigmaKin.cc`, the `allSquaredOrderMEs != nullptr && params.csymOk` branch), so a real library with several amplitude orders likely pays this today. Not measured on a real library.
- **`madmatrix.mk` written on macOS does not build on Linux.** It hard-codes `CPPBLASLIBFLAGS += -framework Accelerate`; g++ stops with "unrecognized command-line option '-framework'". The step-0 jobs pass `CPPBLAS=hasNoBlas` (the BLAS colour sum is not used by these Borns). This affects any MadMatrix output moved from a Mac to Linux, gridpacks included.
- **Why the W Borns gained less from MadMatrix.** Not the flavour lanes, as first guessed: they never use the C-parity dedup (parity-violating couplings), and the tt̄ and tt̄j Borns do. With the full helicity sum the ratios of the three families are alike.
- **The Fortran Born's diagram weights are per amplitude.**
  - `born.f` accumulates `AMP2` per amplitude. For gg→tt̄g, `NGRAPHS` is 18: 15 channel diagrams, then a four-gluon diagram with three amplitudes.
  - MadMatrix's weights are per diagram.
  - The indices agree at every channel diagram when the diagrams with several amplitudes come last, as in every process tested. Otherwise the Fortran index of every later channel diagram is shifted. Only the channel weights are read.
- **IOTest drift at the base.** At `c15f9b2768`, 445 files of `IOExportFKSTest` and `IOExportEWSudTest` already differ from their goldens (`fks_info.inc`, the choosers, `mc_native_context.f90`, …). The list is the same with this work: Phase 3c adds no drift. The goldens were not touched.
- **macOS make 3.81 and `mc_born_madmatrix_build.inc` (fixed).** The include was rewritten with `cmp -s … || mv`, as the real bridge's identity header was before f1c1af3fc2: a new identity written in the second the loader was compiled left the loader opening the previous backend's, FPTYPE's or tag's library. A new identity now removes the loader and the library before the include is replaced, and `all` updates the include first. `test_identity_change_rebuilds_loader_not_older_than_include` fails with the old rule and passes with the new one.
- **Fortran Born helicity filter: a zero-momentum Born after a coupling change zeroes the Born (bug at base, on `main` since 7b5bc66dfd).**
  - `born_support.py:model_aware_helicity_filter` makes every Born routine relearn its good helicities when `born_model_epoch` or the helicity frame changes. The relearning resets `NTRY` and `GOODHEL` for every FKS configuration, then learns from the next call only (`NTRY < 2`).
  - `born_helicity_state_equal` (`mc_born_types.f90`) keeps its conservative default unless finalization proves homogeneous G scaling. It did not here, so every change of g (each dynamical scale) bumps the epoch. In grouped W+j, P0_gQ_Qveep, the epoch moves 3 times within one point.
  - When the first call after a bump is a Born at zero momenta (an unset counter-event, called just after a coupling change), every helicity is zero and nothing is learned. Every later Born of that configuration then returns 0 until the next bump, and so do its colour links.
  - Near the soft limit (ξ < 1e-6) `sreal_store_buffered` replaces the real by its eikonal limit built from those links. With zero links the limit is zero and `compute_real_emission_buffered` books no real, while the soft counterterm is booked: −2.18e6 at one point of the first grid iteration.
  - Reproduction: `runs6/WJ_g4_base` (base) or `runs6/WJ_g4dbg` (this tree, with `MG7_NLO_BORN_BACKEND=fortran`), `NITERS_FO=1 MG7_FO_REAL_PREFETCH=0 fo_run.sh <output> <run> simd_128 16`. Point 1709 of `P0_gQ_Qveep/all_G1/log_MINT0.txt`; the `ADDWGT`, `SOFTLINK`, `ADAPTER5` and `SBORN5` prints of `WJ_g4dbg` show each step.
  - The MadMatrix Born keeps no helicity state, so mg7 outputs do not have this bug; Fortran outputs (`--me_exporter` absent) do. The fix belongs to the Born support: learn only from a Born at physical momenta (or never call it at zero momenta), and stop treating a change of g as a helicity change when the Born is homogeneous in g.
  - Fixed that way in PR #690 (against `main`): the FKS Born, Born-counterterm and real templates learn only when every energy is positive and relearn after an empty mask, and `born_support.py` proves G scaling for grouped (`FLV_COUPLING`) outputs too. With it, point 1709 gives 2.3633381487 with the Fortran Born and 2.3633381478 with MadMatrix.
  - Why DY, tt̄ and tt̄j never showed it: at zero momenta a Born with a massless propagator is NaN, and NaN ≠ 0 keeps every helicity. Only a Born whose propagators are all massive gives an exact 0 there, as W+j's `u d~ > e+ ve` does.
- **The DP-terminal proof cannot vouch for a finished mg7 NLO output (at base).** The exporter runs the proof before the MadMatrix files exist, so it accepts and the loop directories get the DP terminal updaters. Run again on the finished output, the proof refuses: "Modified build recipe" for `SubProcesses/madmatrix.mk`, the `PMM_*/makefile` and the `nlo_real*.mk` fragments, which are neither templates under `Template/` nor rendered files it knows. The real-emission files already do this at base. This work only adds the `PMM_B*` makefiles and makes `providers.mk` acceptable.
- **Adaptive integration amplifies 1e-13.** A Born that differs by rounding moves a job by about 1e-6 after one iteration and by a few per cent after three: the grids adapt on slightly different values and then sample different points. Only the first iteration (or totals within their errors) can compare two Born implementations through a cross section.

## Reproduction

The kit is outside the repository, in `~/Documents/mg7_nlo_p3c/` on the author's machine, mirrored in `/globalscratch/ucl/cp3/omatt/p3c` on manneback:
- `gen.sh`: NLO mg7 outputs; `runs/ST_born.mg5`, `runs/ST_born_nohr.mg5`: the MadMatrix standalone outputs.
- `bench/mk_fortran_bench.py`, `bench/bench_born.f`, `bench/bench.mk`: the Fortran driver.
- `bench/build_mm.sh` (`OPTFLAGS="-O3 -DMADMATRIX_NOCSYM"` for the full sum), `bench/run_pair.sh`, `bench/run_mm_only.sh` (`PAGE=1` for one-page calls), `bench/summarize.py`, `bench/tables.py`.
- `bench/colour_bench.cc`, `bench/colour_bench.sh`: the C++ kernels.
- `bench/run_local_all.sh`: the local pass; `bench/cluster_step0.sh`, `bench/cluster_nocsym.sh`: the manneback jobs (12401343, 12401344, 12401403, 12401404).
- `results/`, `results_x86/`: raw outputs.
- The W+j investigation:
  - `bench/fo_run.sh` takes `NITERS_FO` (the number of integration iterations, 3 by default);
  - `runs6/WJ_g4dbg`: grouped W+j with prints of every integrand value (`point_trace.txt` in each job directory, and `TRACEPOINT` in the logs), of every booked weight (`ADDWGT`, `fks_singular.f`), of the soft limits (`SOFTLINK`, `SREALSOFT`, `fks_buffered.f`) and of provider 5's Fortran Born (`ADAPTER5`, `SBORN5`);
  - `runs6/WJ_g4_base`: the same output generated at `c15f9b2768`, with the same integrand prints.
