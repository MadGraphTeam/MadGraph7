# NLO event loop: lookups and bookkeeping around the integrand of t t~ j

Dec 28, 2026 · MC@NLO event loop around the matrix elements · baseline `b9cabdb0cc`, which already has the repeated work of [nlo_event_loop_repeated_work.md](nlo_event_loop_repeated_work.md) removed and the [gathered reals](nlo_mcatnlo_gathered_reals.md)

This note covers small changes in what MadFlame groups as phase space, PDF and integrand for `p p > t t~ j [QCD]`. MINT itself is left alone: madspace and MadNIS will replace it.

## What changed

| | commit | change |
|---|---|---|
| A | `cdf122a4c8` | S functions: the masses are looked up once per call instead of once per pair |
| B | `1e4dd0e614` | change of sector: the Les Houches tables are stored with the sector as last index |
| C | `3c2fcc9da6` | finite checks without the IEEE module |
| F | `45a570a8dc` | PDFs: stored values per parton |
| E | `c532ded3de` | phase-space bounds: masses of the current channel only |
| H | `52617d6d2b` | MC subtraction: Born colour flows set up once per FKS sector |
| O2 | `4578513922` | NLO outputs are compiled with `-O2` instead of `-O` |

- **A.** `get_dkl_Sij` included `pmass.inc`, which asks the model for the mass of every leg. It is called for each pair. The caller already has the masses and now passes them.
- **B.** `leshouche_inc_chooser` copied sections of arrays whose first index is the sector, one element per cache line. A copy with the sector last makes them contiguous. The original tables keep their layout for their other readers.
- **C.** A routine that uses `ieee_arithmetic` saves the state of the floating-point unit when it is entered and restores it when it returns. Four routines of the event loop used it for a finite check only. `abs(x).le.huge(x)` is false for NaN and for infinity.
- **F.** `pdg2pdf` kept its last 20 values in one ring for all partons. A point needs up to 11 flavours for each beam, and the counterevents have their own x, so values were overwritten before their next use. Each parton now has a ring of 20: scale reweighting with three dynamical scales asks 18 values of one parton for two gluon beams, in the same order each time.
- **E.** `set_tau_min` filled the masses and widths of all channels at every phase-space point and used one channel. The exporter now writes `mc_native_config_props`, which returns one channel.
- **H.** `set_QCD_flows` finds the leading Born flows and the radiating dipoles of a sector from its colour tables. They do not change during the run, but were rebuilt at each change of sector.
- **O2.** The time is spread over many small routines, so the compiler does more than any single change of the source. `-O2` keeps the floating-point semantics of `-O`: there is no `-march` and no `-ffast-math`. The flag is in `make_opts.inc`, so it also covers MadLoop and the Fortran matrix elements. The MadMatrix libraries have their own flags.

Only E changes the exporter: outputs generated before it lack `mc_native_config_props` and have to be generated again.

## CPU before and after

`--me_exporter=mg7`, `simd_512`, 16 draws per cohort, no folding, helicity recycling on, gfortran on Ice Lake Xeons (Gold 6326). Each version has the changes up to its row. One process per physical core, 8 at a time, versions in rotated order, same grids and points: 16 paired runs per cell (14 for the events of `g g > t t~ g`).

CPU cycles relative to the baseline, integration (MINT step 1):

| version | `t t~ j`, `P0_gQ_ttxQ` | `t t~ j`, `P0_gg_ttxg` | `e+ e- j`, `P0_QQx_emepg` | alone, `P0_gQ_ttxQ` |
|---|---|---|---|---|
| CPU at the baseline | 7.52 s | 12.55 s | 9.80 s | |
| A | -0.4% | +0.2% | -0.1% | -0.4 |
| + B | -0.6% | -0.6% | -0.6% | -0.1 |
| + C | -0.7% | -1.0% | -0.5% | -0.2 |
| + F | -3.7% | -1.2% | -1.5% | -3.0 |
| + E | -4.7% | -1.7% | -2.7% | -1.0 |
| + H | -5.5% | -3.1% | -3.0% | -0.8 |
| + `-O2` | **-16.1 ± 0.3%** | **-9.2 ± 0.3%** | **-15.2 ± 0.3%** | -10.7 |
| `-O3` instead | -17.5% | -10.2% | -15.9% | |

The errors of the other rows are 0.1 to 0.3%. A, B and C are at the level of the noise one by one.

Event generation (MINT step 2):

| version | `P0_gQ_ttxQ` | `P0_gg_ttxg` | `P0_QQx_emepg` |
|---|---|---|---|
| A to H | -3.2% | -2.5% | -2.7% |
| + `-O2` | -9.6 ± 0.7% | -9.1 ± 0.5% | -14.2 ± 0.2% |

### By component

`P0_gQ_ttxQ`, integration, same points and results, perf with call chains at 99 Hz, CPU seconds. The matrix elements were not changed: their few percent show the precision of the other rows.

| MadFlame component | baseline | A to H | + `-O2` | change |
|---|---|---|---|---|
| MINT, integrand | 74.3 | 71.5 | 65.1 | -12% |
| FKS phase space | 18.6 | 17.5 | 13.7 | -27% |
| PDF | 14.3 | 10.9 | 10.4 | -27% |
| Born, counterterms | 27.2 | 24.5 | 20.2 | -26% |
| virtual | 29.2 | 28.7 | 27.9 | -4% |
| real matrix elements | 16.4 | 17.0 | 15.7 | -4% |
| packing for the matrix elements | 2.1 | 2.4 | 0.8 | |
| other | 1.2 | 1.2 | 1.2 | |
| **total** | 183.4 | 173.7 | 155.0 | **-15.5%** |

The group phase space, PDF, integrand and other, split by function:

| | baseline | A to H | + `-O2` | change |
|---|---|---|---|---|
| MC subtraction and shower scales | 25.4 | 25.4 | 20.7 | -19% |
| phase space and momenta | 18.0 | 16.8 | 13.5 | -25% |
| cuts (FastJet) | 15.5 | 16.7 | 15.0 | -3% |
| PDFs | 13.1 | 9.3 | 8.9 | -32% |
| weight lines and plots | 9.5 | 8.5 | 6.4 | -32% |
| S functions and FKS bookkeeping | 8.6 | 6.6 | 5.7 | -33% |
| MINT and what is not attributed | 5.8 | 5.5 | 5.8 | 0% |
| parking and gathering of draws | 5.6 | 5.3 | 5.7 | +1% |
| event loop itself | 4.2 | 3.5 | 5.7 | |
| scales and couplings | 2.8 | 3.4 | 3.0 | |
| **group** | 108.5 | 101.1 | 90.4 | **-17%** |

At `-O2` more routines are inlined, so part of their time moves to the event loop itself.

### Cost of `-O2` in compile time

Clean build, CPU seconds:

| | `-O` | `-O2` | `-O3` |
|---|---|---|---|
| libraries of `Source`, `t t~ j` | 30 | 39 | 42 |
| `P0_gQ_ttxQ` | 29 | 40 | 49 |
| `P0_gg_ttxg` | 32 | 43 | 54 |
| `P0_QQx_emepg` | 27 | 40 | 48 |

- That is about 11 to 13 s more per P directory, or 3 s of wall time with 12 jobs.
- `-O3` costs about twice as much more for another 0.7 to 1.4% in integration, so it was not taken.
- Fortran exporter, `P0_gg_ttxg`: MadLoop takes 23 s instead of 20 s to compile. The integration needs 2.3% fewer cycles, with identical results.

## Looked at and left out

- **MINT:** out of scope.
- **Shower scales of the real point** kept like those of the Born: only useful when the MC subtraction is summed over Born flows (`MCSubtractionAtFixedFlow` `.false.`). In the default mode a real point is clustered once per sector, and the search costs 0.4 to 0.7% more instructions. Written, measured and dropped.
- **Cuts:** FastJet always runs, by choice (see the earlier note).
- **Clustering** (`dj_clus`, `boostx`, `rotate`): no repeated work left, only arithmetic.
- **`set_pdg_codes`, `add_wgt`, `sum_identical_contributions`:** 1 to 2% each, spread over the lines of an event. A table per sector would save part of the first one.
- **Checks of the momenta** (`phspncheck_nocms`, `xmcompare`): 1% each. They protect the event loop.
- **`update_fks_dir` when a draw is resumed in the same sector:** rare since the reals are gathered, and a skipped update would be hard to notice.

After these changes, no function of the group has more than about 2.5% of the time by itself. More speed needs another structure: several points at a time, as in madspace.

## Validation

Complete runs from the grids to the events, seed 42, the baseline against all changes including `-O2`, `--me_exporter=mg7`. "Identical" means byte for byte: integration grids, integrals and the event file without its header.

| run | result |
|---|---|
| `t t~ j`, `vector_size` 16 and 1, 2000 events each | identical |
| `e+ e- j`, `vector_size` 16 and 1, 2000 events each | identical |
| `e+ e- j`, FxFx (`ickkw` 3), 2000 events | identical, `<clustering>` lines included |
| `t t~ j` and `e+ e- j` at fixed order with scale variations | identical grids, integrals of both steps and histograms |

- **Each change alone:** in the timing runs every version, `-O3` included, gives the integrals, grids and events of the baseline.
- **Fixed order** was compared with a fixed number of points (`req_acc_FO` -1). With a requested accuracy the jobs are split by the time they took, so two runs of the same code differ. The last column of `res_*.dat` is a CPU time and was left out.
- **Outputs:** the runs used one set of outputs with the changed files copied in. Both processes generated again with the final branch give the same sources, apart from the letter case of `mc_native_props.f`.
- **Fortran exporter:** `-O` and `-O2` give identical grids and integrals for `P0_gg_ttxg` of `t t~ j`.
- **Limits:** all this is gfortran on x86-64. On ARM the compiler may fuse multiplications and additions differently at `-O2`, which can change the last digits (checked on Apple Silicon: events identical to the base at `-O`, equal up to rounding at `-O2`). gfortran 16 on arm64 also miscompiles, at `-O2` but not at `-O`, a loop that sums or counts under a mask just tested with `any(mask)`. No such loop was found in the templates, but a user's `cuts.f` or analysis could have one.

Unit tests: `tests/unit_tests/fks` runs 545 tests with two failures, `testIO_test_pptt_ewsudakovSA` and `testIO_test_ppzz_ewsudakov`. In `test_export_fks.py` six IOTests fail: `test_pptt_fksreal`, `test_pptt_fksrealew`, `test_ppw_fksall`, `test_tdecay_fksreal`, `test_wprod_fksew` and `test_pptt_fks_loonly`. All eight fail in the same way at the baseline. New or extended tests: `test_tau_cut_cache.py`, `test_fks_explicit_sum.py` and `check_pdg2pdf_cache.f90`.
