# NLO flavour grouping with the MadMatrix real offload: validation log

Companion of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`. Each section is one validation step, with the tree, machine and settings used.

## Phase 0: baseline on main (2026-12-18)

Setup:

- Tree: `744a4a8858` (main), unmodified. The developer switch `CommonLoopInterface._experimental_nlo_flavor_grouping` was set on the class before `bin/madgraph` ran.
- Machine: macOS arm64 (Apple M5 Pro, 18 cores), gfortran 16.2, Python 3.14 (direnv `mg-3.14`). The SIMD backend is NEON `simd_128`.
- Physics settings: `loop_sm`, 13 TeV, built-in `nn23nlo` PDF, `iseed=4242`.
  - FO: fixed points (`req_acc_fo=-1`, 2000×3 grid, 5000×3 integration).
  - MC@NLO: 2000 events, parton level (`launch aMC@NLO -f -p`), 4 cores per run.
- Offload diagnostics in the oracle runs: `MG7_MC_REAL_ORACLE_PERIOD=1` (every offloaded request rechecked in Fortran), `MG7_MC_REAL_ORACLE_RECORD_ONLY=1`, `MG7_MC_BATCH_TRACE=1` and `MG7_MC_BATCH_PROFILE=1`.
- Four outputs ran concurrently, alongside other sessions' builds, so wall times are not timings.
- Scripts, logs and per-run archives are in `~/Documents/mg7_nlo_grouping_phase0/`: `gen.sh`, `run.sh`, `smoke.sh`, `smoke2.sh`, `logs/` and `archive/<output>_<run>/`.

### Unit tests with the switch on

`TestGroupedFKSMetadata`, `testFKSHelasObjects` and `TestLoopInducedExternalFlavors`: 39 tests, OK (67 s).

### Outputs (`output --me_exporter=mg7`)

| Output | Grouped | Born P dirs | `PMM_*` real libraries | Notes |
|---|---|---|---|---|
| DY_g `p p > e+ e- [QCD]` | yes | 2 (`P0_QQx_emep`, `P0_QxQ_emep`) | 6 | `NBORN_FLAVOR_CONFIGS=4`, 4 virtual rows |
| DY_p | no | 4 | 12 | |
| TT_g `p p > t t~ [QCD]` | yes | 3 | 11 | |
| TT_p | no | 3 | 11 | u and d already share a P dir in QCD |

### Fixed order

| Output | Fortran reals, width 1 | `simd_128` reals, width 1 |
|---|---|---|
| DY_g | 2102 ± 17 pb | 2102 ± 17 pb |
| DY_p | 2104 ± 12 pb | 2104 ± 12 pb |
| TT_g | 682.4 ± 7.0 pb | 682.4 ± 7.0 pb |
| TT_p | 687.0 ± 7.4 pb | 687.0 ± 7.4 pb |

Grouped and physical agree. FO calls the bridge one point at a time, so the SIMD run follows the same random path as Fortran and gives the same digits.

### MC@NLO

**With the default `FKSExplicitSum = .true.`, every grouped MC@NLO run on main stops** at grid setup with `FKSExplicitSum requires one physical Born class` (`driver_mintMC.f:2275`). This hits every backend and both processes. `FKSExplicitSum` became the default with #397 (2026-11-10), after the October grouped validation. This is K5 of the plan. It is fixed below ("K5 fix").

With `FKSExplicitSum = .false.` in `Cards/FKS_params.dat` (the `_nes` runs) for the grouped outputs and the physical controls:

| Output | Fortran, V=1 | scalar, V=16 | `simd_128`, V=16 | Physical with `FKSExplicitSum` on (Fortran V=1 / simd V=16) |
|---|---|---|---|---|
| DY_g | 2099 ± 8.2 | 2092 ± 8.4 | 2092 ± 8.4 | — |
| DY_p | 2091 ± 5.2 | — | 2094 ± 5.1 | 2097 ± 4.2 / 2095 ± 4.3 |
| TT_g | 689.1 ± 5.0 | 677.4 ± 4.6 | 677.4 ± 4.6 | — |
| TT_p | 671.3 ± 4.5 | — | 682.5 ± 4.8 | 683.6 ± 3.3 / 678.3 ± 4.7 |

- Cross sections in pb.
- DY is consistent everywhere.
- tt̄: grouped Fortran against physical Fortran is 17.8 ± 6.7 pb (2.6σ). The width-16 pair goes the other way (−5.1 ± 6.6 pb, 0.8σ). The six tt̄ MC@NLO values scatter with a standard deviation of about 6 pb, against quoted errors of about 4.6 pb, which is consistent with the known under-coverage of MINT errors. This needs the L6 three-seed comparison before any conclusion.

### Offload against Fortran, every request

The oracle counts mismatches relative to the Fortran reference, using the larger of the total and the squared-order components.

| Run | Requests | > 1e-12 | > 1e-7 | > 1e-6 | Max relative | Trace check |
|---|---|---|---|---|---|---|
| DY_g scalar V=16 | 325,402 | 24,116 | 21 | 0 | 3.6e-7 | pass |
| DY_g `simd_128` V=16 | 325,402 | 24,021 | 12 | 0 | 5.7e-7 | pass |
| DY_p `simd_128` V=16 | 611,878 | 44,335 | 61 | 0 | 6.2e-7 | pass |
| DY_p `simd_128` V=16, `FKSExplicitSum` on | 1,210,434 | 82,635 | 115 | 6 | 6.4e-6 | pass |
| TT_g scalar V=16 | 860,650 | 11,146 | 5 | 2 | 2.9e-6 | pass |
| TT_g `simd_128` V=16 | 860,650 | 11,014 | 4 | 0 | 6.8e-7 | pass |
| TT_p `simd_128` V=16 | 362,499 | 5,528 | 9 | 7 | 8.9e-6 | pass |
| TT_p `simd_128` V=16, `FKSExplicitSum` on | 1,036,819 | 17,282 | 12 | 5 | 2.8e-5 | pass |
| DY_g `simd_128` V=16, `FKSExplicitSum` on (K5 fix) | 637,530 | 44,651 | 61 | 0 | 6.6e-7 | pass |
| TT_g `simd_128` V=16, `FKSExplicitSum` on (K5 fix) | 2,134,045 | 32,087 | 23 | 0 | 5.8e-7 | pass |

- Every mismatch above 1e-6 is at |M|² between 1e4 and 1e12, near soft or collinear limits where cancellations amplify rounding.
- It happens for scalar C++ as well as NEON SIMD, and ungrouped as well as grouped.
- Grouping does not make the agreement worse.
- The gate G2 "nothing above 1e-6" fails already on the physical baseline, so its criterion has to account for the conditioning of the point. One option is to compare both evaluators against a higher-precision Fortran reference, as #512 did for its cancellation-sensitive points.
- The trace checker (`tests/acceptance_tests/mc_batch_trace.py`) passes on every run, grouped included. Every lane's flavour, momenta and couplings match its request, and every result reaches its owner.

### Batch occupancy (K3)

Calls of the bridge by batch width (`MG7_PROFILE_UMAMI`, all jobs, `simd_128`, V=16):

| Run | Calls | Lanes | Mean width | Histogram |
|---|---|---|---|---|
| DY_g, `FKSExplicitSum` off | 126,876 | 325,402 | 2.56 | 40% of calls at width 1, none above 13 |
| DY_p, `FKSExplicitSum` off | 83,362 | 611,878 | 7.34 | peak at widths 6–9 |
| DY_p, `FKSExplicitSum` on | 81,794 | 1,210,434 | 14.80 | 57.5% of calls at width 16 |
| TT_g, `FKSExplicitSum` off | 198,358 | 860,650 | 4.34 | |
| TT_p, `FKSExplicitSum` off | 78,171 | 362,499 | 4.64 | |
| DY_g, `FKSExplicitSum` on (K5 fix) | 155,016 | 637,530 | 4.11 | 22.9% at width 1, none at 16 |
| TT_g, `FKSExplicitSum` on (K5 fix) | 192,665 | 2,134,045 | 11.08 | 49.3% at width 16, 7.2% at width 1 |
| TT_p, `FKSExplicitSum` on | 72,451 | 1,036,819 | 14.31 | 78.5% at width 16 |

- Grouping cuts the DY batch width about 3×. The 16 draws of a cohort spread over four Born flavour classes, and the bridge and packer accept one flavour per batch.
- tt̄ has the same widths grouped and physical with the sum off (4.34 against 4.64). The grouped `qq̄` P dirs hold four Born classes, but the `gg` P dir dominates and has one.
- `FKSExplicitSum` fills batches, because each point requests every FKS configuration.
- The K5 fix lifts grouped tt̄ from 4.34 to 11.08, but grouped DY only from 2.56 to 4.11. With the sum per Born class, each draw of a cohort still picks one class, so the cohort's requests still split by flavour. For DY, only mixed-flavour batches (K3) fill the batch.

### K5 fix: explicit sum per Born class (2026-12-18)

The change, in `setup_proc_map` (`Template/NLO/SubProcesses/driver_mintMC.f`):

- With physical FKS classes, `FKSExplicitSum` now builds one explicit list per Born flavour class. It no longer stops.
- Each list takes the groups of one `BORN_FLAVOR_INDEX_D` in their sampled order, so the first soft sector of the class stays the Born and event owner. The `ini_fin_fks` split is kept.
- MINT samples the class with `get_MC_integer`. The Born weight `1/(born_group_count*group_probability)` (with `born_group_count=1`) and the real weight `1/group_probability` keep each class unbiased.
- S events are still combined only within one Born class. This is the same key that `born_flavor_class` and the `fks_singular.f:3751` guard use.
- Without physical classes the result is unchanged: one list, unit weight.

Unit test: `test_grouped_explicit_sum_stays_within_born_class` (`tests/unit_tests/fks/test_fks_explicit_sum.py`). It builds `setup_proc_map` with two interleaved Born classes and checks four things: one list per class, no mixed classes, soft owners and coverage. It fails on the old driver with the original stop. `TestFKSExplicitSum` and `TestBornFlowRejection` pass: 24 tests.

MC@NLO with `FKSExplicitSum` on, same settings as above. The patched driver was copied into the four existing outputs.

| Output | Fortran, V=1 | `simd_128`, V=16 |
|---|---|---|
| DY_g | 2092 ± 7.2 | 2099 ± 7.1 |
| DY_p | 2097 ± 4.2 | 2095 ± 4.3 |
| TT_g | 681.8 ± 3.2 | 688.0 ± 3.5 |
| TT_p | 683.6 ± 3.3 | 678.3 ± 4.7 |

- Grouped and physical agree within 1.7σ (largest: TT `simd_128`, 9.7 ± 5.9 pb). The 2.6σ tt̄ Fortran gap seen with the sum off does not appear here: 681.8 ± 3.2 against 683.6 ± 3.3.
- The physical controls reproduce their earlier runs exactly: the event blocks of the LHE files are byte-identical, for Fortran and SIMD.
- Oracle and trace checks pass. No grouped mismatch is above 1e-6 (see the oracle table).
- The grouped DY error is larger at the same number of events: 7.2 against 4.2. Grouped DY runs 6 jobs and physical 12, with similar points per job. Compare cost at fixed precision in Phase 4, not at fixed event count.

### Grouped real flavours are separate FKS configurations

Grouped tt̄ sends about twice the real requests of physical tt̄, whether the sum is on (2.13 M against 1.04 M) or off (0.86 M against 0.36 M). Both runs have 8 jobs. The FKS configurations explain it:

| P dir | Grouped `FKS_CONFIGS` | Physical `FKS_CONFIGS` |
|---|---|---|
| `gg_ttx` | 44 (1 Born class, 4 real flavour indices) | 12 (1 real flavour index) |
| `QQx_ttx` / `uux_ttx` | 33 (4 Born classes) | 8 |

The physical exporter evaluates one real ME per FKS pair and sums the flavours with identical MEs through the PDF luminosity (`IPROC`). The grouped output makes every physical real flavour its own FKS configuration, so the same massless-quark ME is evaluated once per flavour. This is not a correctness problem, since the cross sections agree, but it costs real-ME evaluations on processes where grouping does not reduce the P dirs. It is K13 of the plan.

### K1: duplicated loop chain in grouped virtuals

Checked on `p p > w+ QED^2=2 QCD^2=0 [QCD]`, default exporter, `V0_QQx_wp/coef_construction_1.f`.

- The grouped virtual computes the loop chain twice: lines 107–117, then again at 118–129 after `LOOP_FLAVOR(0)` is set. It has 7 `UPDATE_WL` calls against 3 for the physical `V0_udx_wp`.
- The export logs "Keeping full DP updaters: generated terminal proof unavailable", so the grouped V dir keeps the dense updates.
- The physical V dir calls `DP_TERMINAL_WL_1_1`.
- Result: the fallback is safe but slower (dead chain, no DP fast path). It is not a correctness problem in this example.

### Push-only acceptance tests

Three batches with the switch on. The first batch ran almost entirely before the K5 edit; the other two run on the patched tree.

- Offload (`TestNLORealFortranOracle`, `test_polarized_production_lanes`, `test_polarized_offloaded_production_lanes`): 16 tests, OK, 5 skipped, 3980 s. The skips:
  - `test_grouped_mixed_wj_madmatrix_cuda_fallback` and `test_grouped_qcd_ttx_madmatrix_cuda_batches`: no CUDA, as expected.
  - `test_grouped_mixed_wj_madmatrix_cpu_simd_components`, `test_grouped_qcd_ttx_madmatrix_cpu_simd_batches` and `test_restricted_orders_scalar_and_batch`: "no supported host SIMD backend". `_host_simd_backends` (`tests/acceptance_tests/test_nlo_real_offload_contract.py:833-850`) reads only `/proc/cpuinfo` and knows only x86 flags. On macOS, and on any arm64 host, the grouped CPU SIMD oracles therefore never run, although `simd_128` (NEON) works there, as the MC@NLO runs above show. This is K14 of the plan. Fixed: the detection now returns `simd_128` (width 2) on arm64 and aarch64, as `madmatrix.mk` does, and reads the x86 flags from `sysctl machdep.cpu` on macOS. With the fix, the three tests run on this machine and pass: 3 tests, OK, 575 s, with `simd_128` builds in the log.
- FKS standalone (`test_fks_standalone_multi_point`, `_grouped_physical_flavors`, `_grouped_real_vs_pre_grouping`, `_grouped_mixed_wj_tree_values`, `_limits`, `_limits_pp_wpj_mixed`): 6 tests, 5 pass, 1 fails, 9745 s on a loaded machine.
  - `test_fks_standalone_grouped_physical_flavors` fails at `test_cmd_fks_standalone.py:533`. It compares the phase-space momenta of each selected physical row with `assertEqual` against `tests/input_files/nlo_pre_grouping_wpwm_oracle.json`, which was recorded from commit 844829d3ef and added in db498c9c69 (2026-09-20).
  - The momenta differ in the last one or two ulps, for example 499.9999999999999 against 499.9999999999998.
  - The checks before it pass. In particular, the one-row run reproduces the first two points of the all-flavour run exactly. Everything after the momenta check in that loop was not reached.
  - This is the known arm64 class: gfortran contracts multiply-adds into FMA instructions, so bit-exact comparisons of Fortran-generated numbers break. GCC on the Alma 10 self-hosted runners defaults to x86-64-v3 and has FMA too; PR #575 fixed another test of this class with `-ffp-contract=off`. Not a grouping defect.
  - The fix belongs in the test: compare momenta with a relative tolerance, or build `check_fks` with `-ffp-contract=off`. The matrix-element comparisons that follow the momenta check already use `assertAlmostEqual`.
- MadLoop (`test_grouped_nlo_virtual_values_*` and the other grouped-virtual oracles): the first run is void. Five of the six tests stopped with `dyld: Library not loaded: @rpath/libcollier.dylib`. The driver script launched the tests through `/usr/bin/time`, which is SIP-protected, so macOS stripped `DYLD_LIBRARY_PATH`. The tests link their check binary from the V dir's `LINKLIBS`, which has no rpath (the rpath is only in `make_opts`' `libcuttools`), so on macOS they need `DYLD_LIBRARY_PATH`. Rerun with the variable set inside the Python process (`direnv exec … env DYLD_LIBRARY_PATH=… python3 tests/test_manager.py …`): 6 tests, OK, 1131 s.

### Environment notes

- The TIRust path in the user's MG7 configuration points into another session's deleted scratchpad, so every output warns "tirust reduction library could not be found". This is harmless here.
- The `lhapdf` entries of `~/.mg7/mg7_configuration.txt` point to `lhapdf6_py31x` installs that do not exist; only `lhapdf6_py3` does. That is why these runs use the built-in `nn23nlo`.
- `launch` deletes the previous run's `GF*` job directories. Archive the oracle and trace output after each run, as `run.sh` now does.
- Hidden run-card keys (`vector_size`) are written only when set with `RunCard.set(..., user=True)`.

## Phase 1: the `nlo_flavor_grouping` option (2026-12-18)

Tree: this branch after the K5 and K14 commits, plus the Phase 1 change. The option replaces the class attribute; see the plan's Phase 1 status for the design.

- Unit tests: `TestGroupedFKSMetadata`, `testFKSHelasObjects`, `TestLoopInducedExternalFlavors` (with the two new option tests) and `TestNLOModelReload`: 42 tests, OK, 55 s, run with `python3 -m unittest`. Through `tests/test_manager.py` the same four classes run only 36 tests: `test_manager` leaves six of them out.
- `test_banner.TestRunCard.test_fixed_fac_scale_block` fails when it runs after `test_cmd`, `test_amcatnlo` and the other interface modules, and passes alone. The committed tree fails the same way, so this is an existing order dependence, not Phase 1.
- Outputs of `e+ e- > u u~ [real=QCD]`: with `set nlo_flavor_grouping True`, `proc_characteristics` has `nlo_flavor_grouping = True` and the `proc_card` ends with the set line; without it, `False`.
- Acceptance, one test per migrated file (`test_grouped_nlo_virtual_values_zj_open_cuts`, `test_restricted_orders_scalar_and_batch`, `test_fks_standalone_grouped_mixed_wj_tree_values`): 3 tests, OK, none skipped, 1009 s. The MadLoop test ran through the rewritten generation script, which now sets the option in its command file.

## Phase 2: the blockers (2026-12-18)

Tree: this branch after the Phase 1 commit, plus the Phase 2 changes. Each new unit test below was also run against the committed code and fails there.

- arm64 momenta: `test_fks_standalone_grouped_physical_flavors` now compares each momentum component to `1e-12` of the largest component, instead of bit for bit. With it the test passes: 1 test, OK, 377 s.
- K12: the docstring of `test_calculate_xsect_nlo_dy_vs_mg5` now says the process is generated with physical flavours.
- K2, the manifest: `ProcessExporterMadMatrixNLOReal.check_manifest_rows` runs before the manifest is written. Every row of the Phase 0 mg7 outputs (DY and tt̄, grouped and physical, 12 P dirs) already satisfied it: the row PDGs equal the library's flavour row, with 0 mismatches. Test: `test_nlo_real_manifest_rows_match_library_flavours`.
- K2, the scalar path: `mg7_nlo_real_try` used the caller's flavour without comparing it with the row's, unlike `mc_provider_can_batch`. Its generated wrapper passes `REAL_FLAVOR_INDEX_D(NFKSPROCESS)`, the same value that builds the row, so no run went wrong. Both `mg7_nlo_real_try` and `mg7_nlo_real_try_batch` now decline a mismatch, and the Fortran ME is used instead. Test: the packing probe in `test_nlo_provider_packing.py` calls both with a wrong flavour and checks that the bridge is not called.
- K6: `aMCatNLOCmd.check_real_backend` now holds the backend checks and runs for `madevent_mintFO` as well as `madevent_mintMC`. The run-card default is `fortran` (`banner.py:6381`), so FO runs on plain outputs with the default card are unaffected. Tests: `TestRealBackendCheck` in `tests/unit_tests/interface/test_amcatnlo.py`.
- K7: `reweight_xsec_events` of an mg7 output links `@rpath/libnlo_real_bridge.so` and finds it through `@loader_path` (from `otool -L` and `otool -l` on `DY_g`). `madevent_mintFO` and `madevent_mintMC` link it the same way. The cluster staging for reweighting (`run_exe`) and for integration jobs (`getIO_ajob`) copied `libmc_born_support` but not the bridge. From the rpaths, a job run from local disk would then not find the bridge; this was not tried on a cluster. Both paths now stage the bridge next to the executable. Tests: `test_reweight_job_files_in_job_directory` (extended) and `test_cluster_jobs_stage_the_real_bridge`.
- K1: `get_coef_construction_calls` (`madgraph/iolibs/helas_call_writers.py`) first computes, for each loop amplitude of a diagram, its cut seed and its chain. When every amplitude has a seed and the chains cover the diagram's own loop wavefunctions (any other one must write no statement), it skips the diagram's first construction. The rebuild then sets every `WL` and `LOOP_FLAVOR` slot that construction set, and nothing reads them in between, so the values are unchanged. Consecutive amplitudes with the same cut, seed and chain share one rebuild. Diagrams with a seedless amplitude, and every physical output (no seed at all), are written as before.
  - `p p > w+ QED^2=2 QCD^2=0 [QCD]`, grouped, `loop_sm`: `V0_QxQ_wp` builds the chain once and calls `DP_TERMINAL_WL_1_1`, as the physical `V0_udx_wp` does, and its `mp_coef_construction_1.f` now has an `MP_TERMINAL_WL` call.
  - Grouped MadLoop oracles (the six `test_grouped_*` tests of `test_cmd_madloop.py`, both exporters regenerated with this tree, each row against the physical oracle to 5e-9): 6 tests, OK. The run took 13,174 s because the IO and unit tests ran alongside; it took 1,131 s alone in Phase 0.
  - IOTests, compare only (`test_manager.py -R`): `IOExportFKSTest/test_ppw_fksall` and `test_wprod_fksew` drift in `coef_construction_1.f` and `mp_coef_construction_1.f` of their four grouped V dirs, 8 files. The diff is the removed first construction and the terminal updaters with their declarations. These are the only goldens with a seeded rebuild. The goldens are not updated here.
  - FKS standalone (the six tests of the Phase 0 batch; the grouped `[QCD]` processes of `test_fks_standalone_multi_point` and `test_fks_standalone_limits` carry grouped V dirs): 6 tests, OK, 2033 s.
  - The oracle, offload and FKS runs used an earlier form of the condition, which counted a wavefunction without mothers as covered. The final form writes byte-identical coefficient batches for both W+ outputs (`loop_sm`, and `sm` with the IOTest options). It can only differ from the earlier form by keeping a diagram's first construction, which is the pre-K1 code.
  - Unit test: `test_shared_open_cut_uses_each_closing_fermion` now checks that seeded chains are built once and that a seedless amplitude keeps its diagram's construction; it fails on the old writer. Unit tests of the writer, terminal and factorised updaters (80) and of the grouping classes (47) pass.
- Offload oracles with the K2 guard (`test_restricted_orders_scalar_and_batch`, `test_grouped_mixed_wj_madmatrix_cpu_simd_components`, `test_grouped_qcd_ttx_madmatrix_cpu_simd_batches`, `simd_128`): 3 tests, OK, 2394 s.
- CI: `unittest.yml` already runs `TestFKSExplicitSum`, including the K5 test. The selector `test_fks_explicit_sum` (line 855) matches the module, and `test_manager.py test_fks_explicit_sum` runs its 5 tests.
