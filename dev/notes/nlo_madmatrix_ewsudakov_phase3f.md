# EW Sudakov on MadMatrix (Phase 3f)

Phase 3f of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`: move the matrix elements of `--ewsudakov` from generated Fortran to MadMatrix, so that an `--me_exporter=mg7` NLO output can support it.

Status (2026-12-24): **built for physical-flavour outputs**. An mg7 NLO output with `--ewsudakov` generates, compiles and runs with no generated Fortran matrix element of the Sudakov, at fixed order and in event generation, and agrees with the Fortran output. Left in 3f: one set of amplitudes per flavour class for grouped outputs (decision 3). "As built" below describes the code and its validation. The sections after it are step 0 (2026-12-23): the measurements, made on `72cc5b4ebe` with a prototype, and the design. Where the two differ, "As built" holds.

## As built (2026-12-24)

### The code

| Piece | Where |
|---|---|
| Amplitudes and tables of each Born | `madmatrix/nlo_ewsudakov.py` writes `EWSudakov/<unit>/` (one directory per Goldstone or partner amplitude) and `EWSudakovData.h` into the P directory of the Born library |
| One compile unit per amplitude | `backend/common/EWSudakovUnit.{h,cc}`, compiled once per directory; `CalculateJamps.h` is the `calculate_jamps` of the two CPU backends, moved out of `SigmaKin.cc` so that the units compile the same text |
| Evaluation, reshuffling, contraction | `backend/common/EWSudakov.{h,cc}`, `EWSudakovReshuffling.h`, `EWSudakovTables.h`; `EventPage.h` is shared with `NloBorn.cc` |
| Loader | `mc_born_madmatrix.f90`: the Sudakov amplitudes of a Born are a second slot, with its own cache |
| Coefficients | `Template/NLO/SubProcesses/ewsudakov_madmatrix.f`, called by the generated `ewsudakov_wrapper.f` (`ewsudakov_wrapper_madmatrix.inc`) |
| Fixed-order batches | `fo_prefetch_born_nbody` (`driver_mintFO.f`), and `nlo_born_prefetch.f` for a `[LOonly]` directory, which has no real bridge |

- **Tabulated coefficients.** Every coefficient is a sum of run constants times the logarithms L and l of s, and two functions per pair of legs. `ewsudakov_madmatrix.f` finds the constants once, by calling `get_lsc_*`, `get_ssc_*` and `get_xxc_*` at chosen invariants, and stops if the sum does not reproduce the functions at the first point to 1e-10. The formulae stay in one place, `ewsudakov_functions.f`. The loader multiplies the blocks with the constants as it stores them, so the cache holds a few sums per point instead of (1 + 2·partners)·helicities blocks.
- **Derivative.** One direction, set once, on the `DUAL=1` library of the Born and Goldstone units. An output with `--ewsudakov` is written with `derivatives=True`.
- **A row that vanishes** at 16 events in a row is skipped until the parameters change.
- **Equal Borns share a library** only if their partner amplitudes are the same too (`born_support.sudakov_signature`): dd̄→tt̄ and cc̄→tt̄ do, bb̄→tt̄ does not.
- **The helicity-0 photon** is dropped in `ewsudakov_functions.f` too, so in Fortran outputs.
- **Grouping** falls back to physical flavours with a message. Adding a Sudakov process after merged ones is refused.
- **No quiet fallback.** `sud_mod` 2 (only `check_sudakov` uses it), a failed evaluation and a non-finite amplitude stop the run with a message. A Born that 3e refuses (polarised legs, decay chains, scale dependence outside `running.py`) is still refused.

### UMAMI keys

As in section 8. The Born returns the `COLOR_CORRELATED` and `COLOR_FLOW_WEIGHTS` of `madspace-fks` since `2e4d3dd932` (3c); the two outputs that this phase had added in their place (29, 30) are gone. This phase adds meta 28 and 29, outputs 26 to 28 and `umami_set_parameter_derivative`, all after the keys of 3c.

### A bug that only x86 shows

In batches, `simd_256` and `simd_512` first gave wrong cross sections: +3.6 % and +5.4 % for uū→ZZ, +2 % for uū→W⁺W⁻ (`simd_512`). `simd_128`, the only backend of the Mac, was right, and so was every run of one point at a time.

- `fptypevFromUnalignedArray` (`MemoryAccessVectors.h`) loaded two lanes, whatever the width, and left the others at zero. It is an old function, on main too. Nothing reached it before: `umami.cc` copies the momenta to aligned buffers. The reshuffled momenta of the partners were the first unaligned ones.
- Lanes 2 and up then had zero momenta and NaN interferences. `add_wgt` drops a non-finite contribution. The NLO+PS driver then rejects the point; the fixed-order driver never looks at the flag. So the Sudakov weight was lost at up to three points out of four, without a word.
- My comparisons had not seen it, because `abs(a - b) > tolerance` and `max(0., x)` are both blind to NaN. All stored comparisons were read again for non-finite values: there are none.

Fixed: both loads fill every lane, the page buffers of `EWSudakov.cc` are aligned, and the loader stops on a non-finite sum. `test_madmatrix_build.TestVectorLoads` fails with the old load on any machine. The library test now runs the vector units too, in double and single precision; on the Mac it passes with the old load, because `malloc` happens to align that buffer there.

**Validate batches on x86, with NaN-safe comparisons.**

### Validation

Against `--me_exporter=fortran` from a tree with the derivative fix (`8f940722a9`) and without the helicity-0 photon. Fortran runs have `sud_mc_hel` off where the comparison is exact.

| What | Processes | Result |
|---|---|---|
| Blocks per helicity, 20 points | the six of step 0, uū→dd̄, ud̄→W⁺g | `d` 4.2e-14, `m` 2.9e-15, `v` 1.5e-5, `f` 1e-6 |
| Derivatives | the same | `d` 2.6e-8, `v` 5.3e-5 (the central difference is the limit) |
| Commons of `sudakov_wrapper` at 20 points | those, uū→tt̄Z, and e⁺e⁻→tt̄ in the α(M_Z) scheme | LSC, SSC, XXC 2.5e-15; parameter renormalisation 4.8e-9 |
| The same in a multi-directory output | every P directory of `p p > z z` and `p p > t t~` | 8.5e-15; 1.8e-9 |
| Fixed-order runs, same random numbers | EETT, UUWW, UDWZ, GGTT, and uū→tt̄ `[QCD]` and `[real=QCD QED]` | 1e-9 to 1e-12 |
| Events of `[QCD] --ewsudakov`, 200, with their stored contributions (`store_rwgt_info`: the Sudakov ones have type 20 and 21, and are nowhere else in an event) | uū→tt̄ | the same events; every contribution to 1e-4 (Sudakov 1.4e-5, Born 2.5e-6), the momenta to 3e-5: the adaptive grids amplify rounding |
| `launch -x` after M_Z was changed in the card | uū→dd̄ | the result of the card the executable was compiled with, to the last digit |
| Every precision on `simd_256` and `simd_512` against `d` on `simd_512`, 48 points | UUZZ, UDWZ | blocks and derivatives finite in every lane; `m` 1.3e-14, `v` 1.2e-5, `f` 1.5e-5 |
| Prefetched against one at a time | GGTT, UUZZ, UDWZ, UUWW on `simd_256` and `simd_512`; UUZZ on `simd_128`; uū→dd̄ on `simd_512`, on the shared base | the cross section and its error are identical to every digit (20,000 points) |
| Every output of the Born library on the shared base against `scalar`, 9 points, batch, strided and one at a time: `simd_128`, `simd_256` and `simd_512` with GCC 13.3 (lemaitre4), with fast math and with the strict arithmetic of the NLO build, `simd_256` with clang (Mac, under Rosetta) | GGTT, uū→dd̄ with its three squared orders | `d` and `m` 2e-15, `v` 3e-6 |

lemaitre4 (AMD EPYC 9534, GCC 13.3, `simd_512`), `[LOonly]`, 400,000 points per iteration, each run with its own random numbers, pb. The Fortran samples the helicity (`sud_mc_hel` on), as by default:

| | Fortran | mg7, one at a time | mg7, batches of 64 | mg7, batches of 256 |
|---|---|---|---|---|
| gg→tt̄ | 351.0 ± 0.3 | 350.9 ± 0.3 | 350.8 ± 0.3 | 350.9 ± 0.3 |
| uū→ZZ | 1.756 ± 0.002 | 1.755 ± 0.002 | 1.757 ± 0.002 | 1.757 ± 0.002 |
| ud̄→W⁺Z | 7.828 ± 0.017 | 7.815 ± 0.013 | 7.833 ± 0.014 | 7.816 ± 0.014 |
| uū→W⁺W⁻ | 18.31 ± 0.03 | 18.31 ± 0.02 | 18.31 ± 0.03 | 18.30 ± 0.03 |

### Speed

Total time of the refining job of these runs, seconds, one run each. The Fortran samples one helicity, MadMatrix sums them all:

| | Fortran | mg7, one at a time | mg7, batches of 64 | mg7, batches of 256 |
|---|---|---|---|---|
| gg→tt̄ | 32.4 | 52.9 | 21.1 | 21.1 |
| uū→ZZ | 38.4 | 98.6 | 27.1 | 27.3 |
| ud̄→W⁺Z | 36.3 | 60.8 | 21.9 | 22.1 |
| uū→W⁺W⁻ | 39.1 | 79.5 | 24.5 | 24.6 |

Compare totals only: the prefetch of a batch runs outside the "EW Sudakov" timer.

**In batches mg7 takes 29 to 40 % less time than the Fortran; one point at a time it takes 1.6 to 2.6 times as long.** The hidden run-card default is `vector_size = 1`. So by default an mg7 fixed-order run with `--ewsudakov` is slower than the Fortran one. The choice of the default is left to Phase 5 (`nlo_mg7_fortran_free_phase3e.md`); this is one more reason to raise it for mg7 outputs. Event generation evaluates the Born, and so the Sudakov, one point at a time whatever the vector size.

### Tests

- `tests/unit_tests/ewsudakov/test_madmatrix_sudakov.py`: the tables, and the libraries of uū→tt̄ and uū→dd̄ against exact relations (rows sum to the Born, dd̄→tt̄ interference equals the squared Born, dual against shifted derivative), scalar, vector and strided.
- `test_madmatrix_build.TestVectorLoads`: above.
- `test_nlo_mg7_no_fortran_reals`: an mg7 output with `--ewsudakov` has no Fortran matrix element of it; a `[LOonly]` output whose directories share a Born links the prefetch.
- `test_cmd_amcatnlo.test_ewsudakov_mg7_matches_fortran` (acceptance, in `acceptancetest.yml`): uū→W⁺W⁻ with both exporters to 1e-7. It needs `8f940722a9`: without it the derivatives of the Fortran are zero and the ratio is 0.948.
- `test_born_support.test_born_orders_filter`: the order table of a Born with orders above `BORN_ORDERS`.
- These tests, and the unit tests of the NLO export and of MadMatrix, pass on Linux too (lemaitre4, GCC 13.3). It found what the Mac does not: with `-Wall -Werror`, GCC 13 stops on a private module procedure that nothing calls (`describe_sudakov` in an output without `--ewsudakov`, now public); gfortran 16 accepts it.
- In CI, the unit tests of this phase are in the EW Sudakov step of `unittest.yml`, with `TestVectorLoads` by name. `test_madmatrix_dual` and `test_nlo_mg7_no_fortran_reals` run in the step `unittest_nlo_grouping_iolibs`.
- IOTests: the six of `test_export_fks` (`pptt_fks_loonly`, `pptt_fksreal`, `pptt_fksrealew`, `ppw_fksall`, `tdecay_fksreal`, `wprod_fksew`) and the two of `test_ewsudakov` (`ppzz_ewsudakov`, `pptt_ewsudakovSA`) fail on the shared base already, and with the same text with this change. An IOTest stops at its first difference, but no golden covers a file that this change touches. No golden was touched.
- Fortran outputs of `p p > z z [LOonly=QCD] --ewsudakov` and `p p > w+ [QCD]`, on the shared base with and without this change: only common files differ (`driver_mintFO.f`, `ewsudakov_functions.f`, `makefile_fks_dir`, `mc_born_types.f90`; `ewsudakov_madmatrix.f` and `nlo_born_prefetch.f` are new). Compare with a fixed `PYTHONHASHSEED`: ALOHA orders its declarations by it.

### Complex masses

`loop_qcd_qed_sm_Gmu*` did not compile for MadMatrix in the complex-mass scheme, at leading order either, and it does not on main: α(G_F) takes `abs` and `re` of complex parameters, which `Parameters.cc` had for real ones only. It has both now, with their derivatives. uū→W⁺W⁻ agrees with the Fortran to 1e-14, and its derivatives with central differences to 6e-12; `d`, `m`, `v`, `f`, `dd`, `DUAL=1` and the GPU code in the host emulator all build. `test_madmatrix_dual.TestComplexMassParameters` compares with the closed form of e⁺e⁻→γ→μ⁺μ⁻.

With `--ewsudakov` the scheme needs zero widths in the card, as in the Fortran. The top Yukawa is then no input of the library, so the direction of the derivative leaves it out (`shifted_parameters`). uū→ZZ agrees with the Fortran to 3e-10.

### Several Born orders: LO1 and LO2

Two bugs of the Fortran, both on main and shared by the mg7 output:

- `[LOonly=QCD QED] --ewsudakov` stopped with `Could not find orders 6 0`: `compute_ewsudakov` booked the EW and the QCD logarithms at every order of the Born instead of LO1 and LO2 only. Fixed in `a62b729342`.
- The Born no longer dropped the orders above `BORN_ORDERS` (since `ca12c1ebfe`), in any NLO output that has some. Fixed in `9b92488ed1`. The mg7 Born had copied this; it now drops the same orders (`madmatrix_order_tables`: position 0), and still uses them for the counterterms.

| Same random numbers, 2 TeV, pb | Fortran | Largest relative difference of mg7 |
|---|---|---|
| uū→dd̄ `[LOonly=QCD QED] --ewsudakov`, p_T > 300 GeV, LO | 1.6155e-3 (1.352e-3 before the fixes) | 7e-16 |
| the same with EW Sudakov | 1.5506e-3 | 3e-16 |
| bb̄→tt̄ `QCD^2<=4 QED^2<=2 [real=QCD QED]` in pp, LO | -1.0640e-4 | 2e-14 |
| the same at NLO, 8 channels | | 1.2e-10 per channel |
| gg, gγ, γg→tt̄ `[LOonly=QCD QED] --ewsudakov` in pp, LO | 0.2339, 0, 0 | 2e-16 |
| the same with EW Sudakov | 0.2140, 1.1e-5, 1.2e-5 | 5e-12 per channel |

The bb̄ case is the sharp one: its LO3 is dropped from the Born and still enters the QCD counterterm. The gγ Born has none of the integrated orders: it is zero, and its Sudakov term, the QCD logarithms of LO2, is not. Such a leading-order run needs `186a7a4b5f` to end, and enough points for it (`npoints_FO_grid` above 80 times the dimension).

### Left

1. **Grouped outputs**: one set of amplitudes per flavour class. `[LOonly=]` is never grouped since `cde0508f9e`, so this is for `--ewsudakov` with `[QCD]` or `[real=QCD]`: with grouping on, these give `KeyError: 81`, hence the fallback.
2. `output ewsudakovsa`, `check_sudakov` and `sud_mod` 2 keep their Fortran.
3. In event generation `compute_ewsudakov` calls the wrapper without the boost to `me_frame` that the fixed-order path has. No effect in the default frame; both exporters do it.
4. The fixed-order driver ignores `nonfinite_contribution` (above), on main too. Fixed on its own in `4e24e82c45`: such points are rejected and reported. With that commit, the `[LOonly=QCD QED] --ewsudakov` run of uū→dd̄ gives the same cross section, error and histograms to every digit.

## Summary of step 0

- **Go, with one change to the starting proposal.** MadMatrix reproduces every block of the Fortran, helicity by helicity: base amplitudes and partner interferences to 3e-15, derivatives to the accuracy of the central difference.
- **One derivative instead of six.** For `sud_mod` 0 and 1 the six parameter shifts are run constants times one logarithm. One derivative along that direction gives the whole parameter renormalisation: 2 shifted evaluations instead of 12, or one evaluation with dual numbers.
- **Dual numbers rather than shifted instances.** Shifted instances work in double precision and fail in mixed precision (`FPTYPE=v`), with errors from 2e-3 to order one. A dual-number build is exact, has no step to choose, and works in mixed precision. Speed is not the argument: with dual numbers the total is between 0.7 and 1.1 times that with a central difference.
- **One library per Born**, with one compile unit per amplitude, plus its `DUAL=1` companion for the derivatives. One library per amplitude costs about five times more compile time for `u u~ > w+ w-` (30 amplitudes).
- **Full helicity sum**, no sampling. In batches, its matrix elements cost 0.15 to 0.56 times today's Fortran, which samples one helicity (lemaitre4).
- **Two conditions for that.** The calls must be batched: one point at a time, the matrix elements cost up to 3.3 times the Fortran as run. And the coefficient functions, which stay Fortran, must be tabulated: called as they are for every helicity, they alone cost as much as today's whole sampled wrapper, or up to 2.5 times more.
- **EW Sudakov is 54 to 64 % of a fixed-order `[LOonly]` job**, and 25 % of pp→tt̄ `[QCD]`.
- **Grouped outputs do not generate today**, with any exporter (`KeyError: 81`). They need one set of amplitudes per physical flavour class.
- **A prerequisite outside EW Sudakov**, now written: an ordinary mg7 NLO output of the EW Sudakov model did not compile.

## What was measured, and on what

Six processes with `loop_qcd_qed_sm_Gmu_forSudakov` (the Gmu scheme), every width at 0 and `ntadpole` at 1. "Amplitudes" counts the Born, the Goldstone amplitudes and the partners.

| Label | Process | Amplitudes | Goldstone | Partners by type | Diagrams, Born / all |
|---|---|---|---|---|---|
| EETT | e⁺e⁻→tt̄ | 5 | 0 | 4 `ipm2` | 2 / 7 |
| UUTT | uū→tt̄ | 3 | 0 | 2 `ipm2` | 3 / 9 |
| GGTT | gg→tt̄ | 2 | 0 | 1 `ipm2` | 3 / 6 |
| UUZZ | uū→ZZ | 10 | 0 | 2 `cew`, 7 `ipm2` | 2 / 26 |
| UDWZ | ud̄→W⁺Z | 25 | 2 | 2 `cew`, 1 `iz1`, 19 `ipm2` | 3 / 45 |
| UUWW | uū→W⁺W⁻ | 30 | 3 | 26 `ipm2` | 3 / 52 |

A seventh process, uū→dd̄ with LO1 at α_s² and LO2 at α_s α, was added because its LO2 term is not zero.

- **Fortran reference**: `output ewsudakovsa` of this branch, with a driver that returns each block per helicity.
- **MadMatrix prototype**: one library per amplitude in the 3c NLO Born form (`UMAMI_OUT_COLOR_AMPLITUDES`), and a C++ evaluator that does the momentum reshuffling, the row maps and the colour contraction. It is scratch code and is not in the repository.
- **Machines**: the agreement and precision tests ran on an Apple M5 Pro (`simd_128`, gfortran 16.2, Apple clang 21). The timings of section 3 are from lemaitre4 (AMD EPYC 9534, GCC 13.3, `-O` for the Fortran), unless they say "Mac".

### The Fortran reference can be trusted, with one condition

A separate check settled what main does (`ewsudakov-derivatives-fix.md` in the coordinating session's notes):

- In fixed-order runs on main, every Born derivative is exactly 0 (fixed on the NLO grouping branch by `8f940722a9`). The wrapper no longer clears `CALCULATEDBORN`, so the shifted Borns read back the stored amplitudes. For uū→e⁺e⁻ at 2 TeV the correction is −0.122 of the Born instead of −0.161.
- `[QCD] --ewsudakov` event generation hangs at grid setup, because nothing has called `FIRSTTIME_SETUP` (same fix).
- `output ewsudakovsa` kept its resets and is right. All pointwise references below come from it. I also cleared the flag before each evaluation there, and the derivatives did not change by a bit.

**The Fortran output that validates 3f must contain that fix.**

## Answers

### 1. Does MadMatrix reproduce the blocks?

Yes. 20 points per process, every helicity, `FPTYPE=d` against Fortran. Differences are relative to the largest entry of the block.

| Block | Largest difference |
|---|---|
| base \|M_h\|², LO1 | 3e-15 |
| base \|M_h\|², LO2 (uū→dd̄) | 3e-15 |
| partner interferences | 1.4e-15 |
| derivative in G_F | 1.4e-10 |
| derivative in M_Z | 2.3e-8 |
| derivative in M_W | 4e-11 |
| derivative in m_t (with y_t) | 3.6e-9 |
| derivatives in M_H and `ntadpole` | both sides exactly 0 for the six processes |

Both codes pick the same base amplitude in every row. The derivative differences are the rounding noise of a central difference with a relative step of 1e-5, on both sides.

The comparison leaves out one Fortran term, which looks wrong (see "Helicity-0 photon").

### 2. Derivatives: shifted instances, precision, dual numbers

**One direction is enough.** In `get_par_ren_gmu` and `get_par_ren_alphamz` the shift of input *i* is a constant times `ls = smallL(s)`. I extracted the constants of the Gmu scheme at 500, 1000 and 3000 GeV: they are the same, and the same for `sud_mod` 0 and 1.

| G_F | M_Z | M_W | m_t (with y_t) | M_H | `ntadpole` |
|---|---|---|---|---|---|
| 1.93135e-4 | −1171.197 | −1238.728 | 1603.912 | −18748.38 | 109.4606 |

A central difference along this direction agrees with the sum of the six to 3.1e-8 or better in double precision, for all six processes. The same structure in `get_par_ren_alphamz` was read in the code, not run: that model is not on this machine.

The exception is `sud_mod` 2, whose LO2 derivative in m_t has its own logarithm (`ls_o_mt`). MadFKS runs never use it.

**Mixed precision rules out finite differences.**

| | `FPTYPE=d` | `FPTYPE=v` |
|---|---|---|
| diagonal, interferences | 3e-15 | 1.4e-6 |
| derivatives, step 1e-5 | 2.3e-8 | 2e-3 to 1.3 |
| derivatives, fourth-order formula, best step | 1e-8 or better (1e-3 to 1e-4) | 3e-6 to 6e-3 (1e-2) |
| one direction, step 1e-5 | 3.1e-8 | 0.27 to 2.6 |

`FPTYPE=dd` could not serve as a reference: the NLO Born outputs are not compiled in `dd`.

**`umami_set_parameter` holds for all the inputs** (`mdl_Gf`, `mdl_MZ`, `mdl_MW`, `mdl_MT`, `mdl_ymt`, `mdl_MH`, `mdl_ntadpole`), once per run. One trap: `g_externalMasses`, behind `UMAMI_META_MASSES`, is shared by every instance of a library, so an instance with a shifted mass overwrites it for the others.

**Dual numbers.** The session on dual-number derivatives has a working prototype (`madmatrix-dual-numbers-interface-proposal.md` in the same notes; its figures below are that session's, not checked here). It is a separate library of the same source (`make lib DUAL=1`).

- *Result*: |M|² and its derivative along one direction. One call returns every helicity: one event per row, with the row in `UMAMI_IN_HELICITY_INDEX`. Rows are averaged like |M|².
- *Cost*: 1.6–2.6 plain evaluations per helicity on Intel, 2.0–3.4 on AMD. A central difference costs 3, so the gain is in accuracy more than in time. The dual library does not use helicity recycling.
- *Accuracy in `v`*: about 1e-6 for uū→ZZ and e⁺e⁻→tt̄, 5e-5 for ud̄→W⁺Z, where the plain `v` matrix element is itself 1.3e-5 off.
- *Limits that matter here*: `DUAL=1` changes the types of a whole library, so dual and plain units cannot share one. `UMAMI_IN_G_EW` is refused with a derivative, since the coupling itself depends on G_F and the masses: the Sudakov request must use the coupling of the card.
- A row can have a zero value and a non-zero derivative, so only rows where both vanish may be skipped.

3f still needs the Goldstone amplitudes in that library.

### 3. Cost

Two lemaitre4 jobs. 8437982 ran the fixed-order jobs and the mixed-precision build. Its Fortran kernels linked for e⁺e⁻→tt̄ only: the run cards of the other five asked for LHAPDF, which is not installed there, so `Source` did not build. 8438133 repeated the kernels with `nn23nlo` cards, Fortran and MadMatrix in turn on one node, three times; repeats agree to 3 % for the Fortran and 7 % for MadMatrix. The kernel tables are from the second job.

**Share of a fixed-order run.** `[LOonly]` outputs run in mode `NLO`, 400,000 points per iteration, HwU off, with the `CALCULATEDBORN` reset. In mode `LO` the Sudakov is not computed.

| | EW Sudakov | PDFs | Born |
|---|---|---|---|
| ud̄→W⁺Z | 64 % | 15 % | 12 % |
| uū→ZZ | 64 % | 14 % | 14 % |
| uū→W⁺W⁻ | 61 % | 13 % | 16 % |
| gg→tt̄ | 54 % | 16 % | 19 % |
| pp→tt̄ `[QCD]`, all channels, 20,000 points | 25 % | 21 % | 16 % |

Main today, without the reset, spends less because the shifted Borns are not evaluated: 40 to 54 % on the Mac, against 49 to 57 % with it.

**Fortran, µs per point.** "As run" is one sampled helicity and both `sud_mod` values. The other columns take every helicity once.

| | Born | base | derivatives | interferences | as run |
|---|---|---|---|---|---|
| EETT | 2.5 | 4.5 | 82 | 30 | 23 |
| UUTT | 3.9 | 7.3 | 114 | 25 | 28 |
| GGTT | 6.7 | 6.8 | 104 | 14 | 24 |
| UUZZ | 5.9 | 12 | 207 | 231 | 38 |
| UDWZ | 3.7 | 10 | 212 | 193 | 35 |
| UUWW | 6.4 | 9.8 | 205 | 160 | 38 |

**MadMatrix, µs per point.** Every helicity, `FPTYPE=d`, `simd_256`, no helicity recycling, 2048 points per call. "One direction" replaces the 12 shifted evaluations by 2: it is their time divided by 6, not a separate timing.

| | base | 12 shifted | partners | reshuffling | total, one direction | total / Fortran as run | one point per call | same / Fortran as run |
|---|---|---|---|---|---|---|---|---|
| EETT | 0.6 | 6.9 | 1.1 | 0.5 | 3.4 | 0.15 | 18 | 0.75 |
| UUTT | 2.0 | 24 | 3.5 | 0.3 | 9.7 | 0.34 | 27 | 0.96 |
| GGTT | 1.6 | 19 | 0.6 | 0.1 | 5.5 | 0.22 | 20 | 0.81 |
| UUZZ | 1.5 | 18 | 10 | 1.2 | 16 | 0.41 | 57 | 1.5 |
| UDWZ | 1.2 | 14 | 12 | 2.9 | 18 | 0.52 | 94 | 2.7 |
| UUWW | 2.3 | 27 | 11 | 3.5 | 21 | 0.56 | 123 | 3.3 |

- **Same result, every helicity**: the batched MadMatrix blocks cost 15 to 35 times less than the Fortran. Part of that is the single direction, which the Fortran could use too.
- **Batching is needed.** One point per call is slower than the Fortran as run for the three diboson processes and about equal for uū→tt̄. In batches MadMatrix wins everywhere.
- **`simd_512`** saves another 9 to 18 % in batches and loses 17 to 39 % one point at a time.
- **Mixed precision** (`simd_256`, first job) saves 15 to 25 % in batches. It needs dual numbers for the derivatives.
- **Dual numbers against a central difference**: at 2.0 to 3.4 plain evaluations (AMD, section 2) instead of 3, the total changes by −29 % to +11 %. The choice rests on accuracy.
- One evaluation serves both `sud_mod` values. The Fortran calls the whole wrapper twice.
- **On the Mac** (`simd_128`, busy) the same two ratios are 0.28 to 1.1 in batches and 0.87 to 3.2 one point at a time.

**The coefficient functions decide whether the full sum pays.** `get_lsc_*`, `get_ssc_*`, `get_xxc_*` and what they call take 12 to 38 µs per wrapper call when every helicity is computed (Mac, from a sampling profile of the six processes). For gg→tt̄, where every helicity contributes, subtracting the matrix elements from the wrapper gives the same 19 µs on the Mac, and 33 µs on lemaitre4. The wrapper runs once per `sud_mod`, so this doubles:

| Mac, µs per point | EETT | UUTT | GGTT | UUZZ | UDWZ | UUWW |
|---|---|---|---|---|---|---|
| coefficients, every helicity, both `sud_mod` | 28 | 24 | 38 | 76 | 46 | 76 |
| whole Sudakov as run today, one helicity | 19 | 25 | 21 | 31 | 29 | 30 |

They need not cost that. Each coefficient is a sum of run constants (charges, isospin, `sud_mod`) times a few logarithms of the invariants, which do not depend on the helicity. Tabulating the constants once per run leaves the logarithms of the pairs of legs and a matrix product per point. This cost has not been measured.

**What a job would gain.** If the tabulated coefficients cost nothing, the four `[LOonly]` jobs would take 27 % (uū→W⁺W⁻) to 42 % (gg→tt̄) less time. That is an upper bound.

### 4. One library per Born, or one per amplitude

One per Born.

| | libraries | build, wall s | size |
|---|---|---|---|
| EETT | 5 | 62 | 0.6 MB |
| UUTT | 3 | 27 | 0.4 MB |
| GGTT | 2 | 19 | 0.2 MB |
| UUZZ | 10 | 105 | 1.2 MB |
| UDWZ | 25 | 239 | 2.8 MB |
| UUWW | 30 | 281 | 3.4 MB |

This is the prototype on the Mac, one library per amplitude, one backend, `-j3`. On lemaitre4 (`simd_256`) uū→W⁺W⁻ takes 159 s. Each library spends 7.5 s of CPU compiling, of which the amplitude itself (`CPPProcess.cc`) takes 1.3 s; the rest is the same runtime again. With one library and one unit per amplitude, uū→W⁺W⁻ would need about 45 s of CPU instead of 225 s. That is an estimate from per-file timings: the combined library was not built.

### 5. Grouped output

`set nlo_flavor_grouping True` with `--ewsudakov` stops at generation with `KeyError: 81` (`madgraph/fks/sudakov.py:54`), whatever the exporter. Checked for `p p > t t~ [LOonly=QCD QED]` and `p p > w+ z [LOonly=QCD]`.

A merged code in `iso_dict` would not be enough. This model merges d, u, s, c and b into code 81, with both charges. The members differ in charge, in isospin and in their SU(2) partner, and the partner of the b is the massive top. So the amplitudes are not the same for the members of a group, only for the members of a *class*: {u, c}, {d, s}, {b}, the charged leptons, the neutrinos.

The design generates the partners from one physical representative per class. For qq̄→tt̄ that is three sets instead of the five of the physical output.

The gain is larger than for other NLO outputs. With `--ewsudakov` a physical output merges nothing: `FKSHelasProcess.__eq__` returns False ("not 100% ideal, as it is quite inefficient, but it is the safest option"). Subprocess directories, each with its own Born, reals and virtual (model above, five massless flavours):

| | physical, `--ewsudakov` | physical, no Sudakov | grouped, no Sudakov |
|---|---|---|---|
| `p p > t t~ [QCD]` | 11 | 3 | 3 |
| `p p > z z [LOonly=QCD]` | 10 | 4 | 2 |

### 6. Helicity: full sum

- The spread of the correction over helicities, weighted by |M_h|², is 1 to 13 % of the Born per point. That is small next to the fluctuations of the phase-space integrand, so statistics do not decide between the sum and `sud_mc_hel`.
- The full sum needs no random number and no learned state, can be compared point by point, and suits SIMD.
- Its matrix elements cost less than the sampled Fortran once batched, on lemaitre4 for all six processes. Its coefficients must be tabulated (section 3).

### 7. The card

`--ewsudakov` sets every width to 0 and `ntadpole` to 1 (`zero_nlo_widths`, called by `treatcards`). The Fortran compiles that card, while the MadMatrix libraries read `Cards/param_card.dat` as written, so they would run with physical widths. The reals of `[QCD] --ewsudakov` had the same problem, and so did `launch -x` after an edit of the card.

**Fixed, ahead of 3f.** An NLO `treatcards` writes the card it compiles to `Source/param_card_compiled.dat`, with every digit, next to `param_card.inc`. The bridge of the reals, the Born loader and the ME journal read that one by default. The run stops with a message if it is missing. `MG7_NLO_REAL_PARAM_CARD` still overrides it, and the MC@NLO checkpoint now includes it. `launch -x` puts back the card that the executables it reuses were compiled with: compiling the other mode (fixed order or event generation) with another card rewrites the file, and the first version then ran `-x` with the wrong card (610 pb instead of 1495 pb in DY, found by the review of the merge). `ParamCard.write(precision=...)` ignored the precision for `DECAY` lines and block scales; it no longer does.

| Fixed order, same seed, pb | Fortran | mg7 | mg7 with the old card |
|---|---|---|---|
| pp→e⁺e⁻ `[real=QCD]`, `mll_sf` > 94 GeV, every width at 0 | 222.7 ± 3.0 | 222.7 ± 3.0 | 204.7 ± 2.9 |
| pp→tt̄ `[LOonly=QCD]`, m_t edited from 173 to 150 GeV, then `-x` | 462.0 ± 8.1 | 462.0 ± 8.1 | 498.0 ± 9.0 |

The Fortran value of the second line is that of the run before the edit.

### 8. UMAMI keys

Our 1.6 draft (3c) and `madspace-fks` (R. Winterhalder) both extended 1.5 and used the same numbers for different things (outputs 15 to 19, meta 18, input 19), until `2e4d3dd932` moved ours. Two names also had two meanings, `UMAMI_OUT_SPIN_CORRELATED` and `UMAMI_OUT_COLOR_FLOW_WEIGHTS`.

**Rule, decided by the user (2026-12-23)**: every key of `madspace-fks` keeps its name, number and shape. Where both sides have the same object, we use theirs. Our other keys come after theirs.

Theirs, unchanged (`6a027f8f9c`):

| | Number | Key | Replaces our |
|---|---|---|---|
| Meta | 18 | `EW_SUDAKOV_INTERFERENCE_COUNT` | |
| Input | 19, 20 | `SPIN_LEGS`, `SPIN_VECTORS` | |
| Output | 15 | `COLOR_CORRELATED` | `COLOR_LINKED` |
| Output | 16 | `SPIN_CORRELATED` | |
| Output | 17 | `LOOP` | |
| Output | 18, 19 | `EW_SUDAKOV_DIAGONAL`, `EW_SUDAKOV_LO2` | |
| Output | 20 | `EW_SUDAKOV_DERIVATIVES`, (h, 6) | |
| Output | 21 | `EW_SUDAKOV_INTERFERENCE` | |
| Output | 22 | `COLOR_FLOW_WEIGHTS`, (colour) | `COLOR_FLOW_WEIGHTS`, (amplitude order, colour) |

Ours, after them:

| | Number | Key | Shape | From |
|---|---|---|---|---|
| Meta | 19–22 | `AMPLITUDE_ORDER_COUNT`, `AMPLITUDE_ORDER_SQUARES`, `DIAGRAM_AMPLITUDE_ORDERS`, `HELICITIES` | as in 3c | 3c |
| Meta | 23, 24 | `COLOR_LINK_COUNT`, `COLOR_LINKS` | as in 3c | 3c |
| Meta | 25, 26 | `SPIN_LEG_COUNT`, `SPIN_LEGS` | as in 3c | 3c |
| Meta | 27 | `COLOR_BASIS` | as in 3c | 3c |
| Meta | 28 | `EW_SUDAKOV_INTERFERENCES` | (t, 6): type, base amplitude, and for up to two legs the leg and its new PDG code | new |
| Meta | 29 | `PARAMETER_DERIVATIVES` | () | dual numbers |
| Input | 21 | `G_STRONG_EXTRA_SCALE` | () | 3c |
| Output | 23 | `HELICITY_MATRIX_ELEMENTS` | (amplitude order, h) | 3c |
| Output | 24 | `HELICITY_FLIP` | (squared order, spin leg, 2) | 3c's `SPIN_CORRELATED`, renamed: not the same object as theirs |
| Output | 25 | `COLOR_AMPLITUDES` | (h, amplitude order, colour, 2) | 3c |
| Output | 26, 27 | `MATRIX_ELEMENT_DERIVATIVE`, `SQUARED_ORDERS_DERIVATIVE` | as the matrix element | dual numbers |
| Output | 28 | `EW_SUDAKOV_DERIVATIVE` | (h): along the direction the caller set | new |
| Function | | `umami_set_parameter_derivative` | sets the direction, one parameter at a time | dual numbers |

What this means for our code:

- `COLOR_CORRELATED` returns every pair i < j of coloured legs, both taken as outgoing, without g_s² and without a factor 1/2. The diagonal is not returned: it is C_i times the matrix element. The colour links of 3c use another list and another convention: they keep their own key ("As built").
- `COLOR_FLOW_WEIGHTS` has no axis for the amplitude order. The one of 3c has: it keeps its own key too.
- `EW_SUDAKOV_DERIVATIVES` stays available: six evaluations, one direction each. MadFKS uses `EW_SUDAKOV_DERIVATIVE`, one evaluation. Nothing in madspace has to change.
- The Sudakov outputs follow the conventions of `madspace-fks`: averaged, with the identical-particle factor, in the partonic centre-of-mass frame.

`umami.h` and the code follow this list since 2026-12-24, with the two outputs added in "As built".

## Design

1. **Generation.** `sudakov.py` stays the source of the amplitudes. The mg7 exporter writes each one as a compile unit of the Born library, in its own namespace, next to the Born (`--ewsudakov` only). A generated `EWSudakovData.h` holds, per unit: the type, the base amplitude, the changed legs, the row map between helicity tables, the reshuffling case and masses, the colour matrix between the two bases, and the normalisation.
2. **Runtime.** A hand-written `EWSudakov.{h,cc}` in `backend/common`, beside `NloBorn.{h,cc}`: the four momentum reshufflings, then the contraction, on SIMD pages. It fills the four outputs. A failed reshuffling gives a zero interference, as in the Fortran.
3. **Derivatives.** A second library per Born, built with `DUAL=1` from the Born and Goldstone units only, in double precision or mixed. The partners stay in the plain library: they need no derivative. The caller sets the direction once per card. `get_par_ren_*` is split so that it returns the six constants, and the scheme formulae stay in one place. Shifted double instances are the test reference and need no production code. They are also the fallback with the same output if the dual build is late.
4. **MadFKS side.** `sudakov_wrapper` becomes a facade in mg7 outputs. It takes the blocks for every helicity and applies the coefficients, for both `sud_mod` values. These stay Fortran, as the plan says, but tabulated: at the first call the facade reads the constants of every helicity, pair of legs and partner from the `sdk_*` functions, and per point it computes only the logarithms. The functions of `ewsudakov_functions.f` stay as they are, for the Fortran output and as the reference.
5. **Batching.** The fixed-order Born prefetch of 3c records the Sudakov request with the Born of the same point and dispatches both. MC@NLO evaluates its Born one point at a time today, and the Sudakov would too, at the one-point cost of section 3.
6. **Card.** Section 7.
7. **Grouping.** Physical outputs first, then the class loop of section 5 as the last item of 3f, before the default flip of Phase 5. Until it lands, `--ewsudakov` falls back to physical flavours with a message, through `nlo_flavor_grouping_kept` in `loop_interface.py`: the flag is read before `validate_model` is called.
8. **Refusal lifted.** `nlo_born_fortran_reason` in `madmatrix/output.py` drops the reason `'EW Sudakov'`.

**Prerequisite: the EW Sudakov model did not compile in an mg7 output**, even without `--ewsudakov`. `Parameters.cc` contained counterterm parameters with functions C++ does not have (`RECMS`, `reglog`), and `real()` of a real number. The α_s-dependent parameters were already filtered to those in use, the constant ones were not.

**Fixed, ahead of 3f**, in `madmatrix/model_handling.py` (`used_independent_parameters`), for every model and output. Kept are the parameters of the card, which callers set and read by name, and what the couplings, the masses, the widths and the custom propagators need. An internal parameter that nothing uses can no longer be read by name from a library. Kept with every tree coupling of the model: 40 of 260 constant parameters for this model, 41 of 77 for `loop_sm`, 39 of 48 for `sm`, 499 of 617 for `MSSM_SLHA2`. The Born, real and `DUAL=1` libraries of the EW Sudakov model compile. The matrix elements of uū→W⁺W⁻g, gg→g̃g̃ and ud̄→e⁺ν_e γ (complex-mass scheme) are unchanged to the last digit.

The filter can go to main on its own: the same change applies there with `double` for `%(fpmodel)s` in `cpp_model_parameters_cc.inc`. Tried in a scratch copy of `985f4e3d5d`: its unit tests pass and the output compiles.

**Out of scope**, as in the plan: `output ewsudakovsa` and the reweighting that uses it.

### Helicity-0 photon

For partners in which a longitudinal W becomes a photon, the Fortran evaluates the amplitude with a helicity-0 photon. HELAS forbids that input for a massless vector (comment in `vxxxxx`); without its check it returns the average of the two helicity vectors. Its coefficient is not zero in processes without a Goldstone amplitude (`sdk_tpm` in `ewsudakov_functions.f` does not look at the vector's helicity). MadMatrix has no such row.

In ud̄→W⁺g at 500 GeV the term moves the correction from −2.314 % to −2.265 % of the Born. Without it, the two gluon helicities agree, as they should; with it, they do not. The effect is 5e-4 of the Born at 500 GeV, 4e-4 at 1 TeV and 2e-4 at 3 TeV: it falls because the longitudinal W is mass-suppressed there.

The design drops the term. It is dropped in the Fortran too (decided by the user), so that the two can be compared. The references of `madspace-fks`, which come from the Fortran, would contain it where it contributes.

## Validation

Against `--me_exporter=fortran` with the derivative fix. First the cheap reference of the fix: uū→e⁺e⁻ at √s = 2 TeV, cos θ = 0.3, φ = 0.7.

1. **Blocks, per helicity** (L2, G2): diagonal, LO2 and interferences at the G2 tolerance for amplitudes (99.9th percentile below 1e-12, maximum below 1e-10). Processes: the six of this note, uū→dd̄ for the LO2, ud̄→W⁺g for the helicity-0 photon, and one 2→3 process, not tested in step 0.
2. **Derivatives**: dual against shifted double instances (1e-7), then against the Fortran at the accuracy of its central difference (1e-7 of the block's largest entry). Six directions one by one, then the run's direction.
3. **Mixed precision**: every block of `v` against `d`, 1e-5 for the amplitudes and 1e-4 for the derivatives.
4. **The correction**, per point and per `sud_mod`, against the Fortran with `sud_mc_hel` off. The tabulated coefficients against the functions, each to 1e-13.
5. **Runs**: `e+ e- > t t~`, `p p > t t~`, `p p > z z`, `p p > w+ z` at fixed order with `[LOonly]`, and `p p > t t~ [QCD]` at fixed order and in event generation. Prefetched and one-at-a-time runs must be byte-identical.
6. **Card**: a card with physical widths and `ntadpole = 0` gives the same result as one written with zeros and 1.
7. **Grouped** against physical, per class, including a b-initiated process.
8. **G7** with no `ew_sudakov` entry.

Tests to flip when the refusal goes: `test_born_support.TestMadMatrixNLOBorn.test_running_born_is_served` and `test_nlo_mg7_no_fortran_reals.TestEWSudakovWrapper.test_mg7_refuses_ewsudakov`. No IOTest drift is expected from an mg7-only change. If the helicity-0 photon goes from the Fortran too, no generated file changes: the coefficient is in a template.

## Found on the way

Not fixed in step 0.

1. **The printed cross section contains the Sudakov weights, of both `sud_mod` values added up.** `fill_mint_function` sums every weight, while `get_wgt_no_nbody` skips types 20 and above "to exclude the ew sudakov". For ud̄→W⁺Z, before the derivative reset: Born 7.654 ± 0.050 pb, printed 8.393 ± 0.047 pb, and 7.738 ± 0.044 pb when the types are skipped. Main has the same code. The two values are alternative approximations, so their sum has no meaning. The sampling is also adapted to it.
2. **Missing symbols at link**: a P directory that borrows another one's Born has no `sborn_onehel_amp`, which `numder_born.f` calls. `p p > z z [LOonly=QCD] --ewsudakov` does not link. Same on main, known to the session of the derivative fix and not fixed there. An mg7 output has no `numder_born.f` and links.
3. **The helicity-0 photon**, above. Dropped since.
4. **`KeyError: 81`** for grouped outputs, section 5.
5. **The parameter filter**, a prerequisite, above. Fixed.

## Not done in step 0

- `sud_mod` 2: read in the code, not run.
- The share of EW Sudakov in event generation: main hangs there without the fix.
- The two fixes were run on macOS with the scalar backend, not on a cluster or a GPU.
- Six `testIO_*` of `test_export_fks` fail on `ce17d8931e`, with and without the two fixes, on the same lines. The goldens were not touched.

## Decisions of the user

1. **Derivatives**: dual numbers, with shifted double instances as the test reference and fallback. *Decided by the user, 2026-12-23.*
2. **Helicity-0 photon**: drop it in MadMatrix and in the Fortran, and tell the authors of the Sudakov code. *Decided by the user, 2026-12-23.*
3. **Grouped outputs**: physical first, then the class loop as the last item of 3f. *Decided by the user, 2026-12-23.* The fallback to physical flavours in the meantime was proposed with it, and not objected to.
4. **Keys**: keep every key of `madspace-fks`, use theirs where both have the same object, add ours after (section 8). 3f starts on these as provisional keys while the user takes the list to the authors (R. Winterhalder, D. Massaro, T. Heimel); neither extension is released before the agreement. *Decided by the user, 2026-12-23.*
5. **The parameter filter and the card**: both now, ahead of 3f. *Decided by the user, 2026-12-23.*
