# NLO flavour grouping with the MadMatrix real offload: validation log

Companion of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`. Each section is one validation step, with the tree, machine and settings used.

## Phase 0: baseline on main (2026-12-18)

Setup:

- Tree: `744a4a8858` (main), unmodified. The developer switch `CommonLoopInterface._experimental_nlo_flavor_grouping` was set on the class before `bin/madgraph` ran.
- Machine: macOS arm64 (Apple M5 Pro, 18 cores), gfortran 16.2, Python 3.14 (direnv `mg-3.14`). The SIMD backend is NEON `simd_128`.
- Physics settings: `loop_sm`, 13 TeV, built-in `nn23nlo` PDF, `iseed=4242`.
  - FO: fixed points (`req_acc_fo=-1`, 2000×3 grid, 5000×3 integration).
  - MC@NLO: 2000 events, parton level (`launch aMC@NLO -f -p`), 4 cores per run.
- Offload diagnostics in the oracle runs: `MG7_MC_REAL_ORACLE_PERIOD=1` (every offloaded request rechecked in Fortran), `MG7_MC_REAL_ORACLE_RECORD_ONLY=1`, `MG7_MC_BATCH_TRACE=1` and `MG7_MC_BATCH_PROFILE=1`. Phase 3e removed the oracle with the Fortran reals of the mg7 outputs; its successor is the journal replay against a `--me_exporter=fortran` output (`dev/notes/nlo_mg7_fortran_free_phase3e.md`).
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

## Phase 3: batch occupancy and mixed-flavour batches (2026-12-19)

Tree: this branch at `8997cdaf52`. Machine: macOS arm64, `simd_128` (NEON, two double lanes per page).

### How a mixed-flavour batch was evaluated at `8997cdaf52`

- The generated SIMD kernels read the reduced flavour once per vector, so every lane of a vector must carry the same flavour.
- The SIMD UMAMI entry point (`backend/simd/umami.cc`, the `sort_flavors` block) already accepts a batch with several flavours. It sorts the events into pages of one reduced flavour each and pads every flavour's last page with copies.
- The only thing that stops a mixed batch is the bridge guard "one NLO real batch must have one local flavour" (`nlo_real_bridge.cc`). The Fortran packing key (`mc_compatible_real`) also separates row, flavour, alias, context and history, although the bridge result depends only on the real ME, the flavour, the momenta, g, e and the model.
- In the 12 Phase 0 P dirs the order map (`local_to_global`) depends only on the real ME, so rows of one real ME could share one call and one map.

### Occupancy from the Phase 0 traces

The Phase 0 MC@NLO traces (2000 events, `FKSExplicitSum` on, `simd_128`, `vector_size` 16) were re-read with a script that merges, within each dispatch wave, the UMAMI calls of the same real ME. Lanes count the SIMD lanes evaluated when each flavour of a call fills its own pages of 2, 4 or 8 lanes (`simd_128`, `simd_256` and `simd_512` in double precision).

| run | events | mean width now | merged by real ME | flavours per merged call | lanes/event, page 2 | page 4 | page 8 |
|---|---|---|---|---|---|---|---|
| DY grouped | 610,146 | 4.23 | 14.62 | 3.46 | 1.131 | 1.427 | 2.159 |
| DY physical | 1,189,294 | 15.04 | 15.04 | 1.00 | 1.017 | 1.036 | 1.044 |
| tt̄ grouped | 1,982,881 | 11.46 | 14.85 | 1.30 | 1.018 | 1.056 | 1.133 |
| tt̄ physical | 976,281 | 15.05 | 15.05 | 1.00 | 1.000 | 1.001 | 1.001 |

The lanes per event are the same before and after merging, in every run and at every page size. Within one wave each (real ME, flavour) pair already has a single call: the shared real cache absorbs the other FKS sectors of the same real point. Merging by real ME therefore only reduces the number of calls (3.5 times in grouped DY). The grouped cost is padding: each flavour fills its own pages. At 8 lanes, grouped DY would evaluate twice the lanes of physical DY; at 2 lanes (this machine) 11 % more.

### Cost of a call against a page

`bench.c` (scratch) calls the DY grouped bridge directly with RAMBO points, at widths 1 to 64, with one flavour or with four flavours cycled through the batch. The mixed calls used a scratch copy of the bridge without the guard.

| width | one flavour, µs/call | four flavours, µs/call |
|---|---|---|
| 1 | 1.69 | |
| 2 | 1.65 | 2.93 |
| 4 | 2.98 | 5.65 |
| 8 | 5.68 | 5.61 |
| 16 | 11.43 | 11.17 |
| 64 | 45.53 | 45.54 |

These numbers are for real ME 1 (`q q~ > e+ e- g`); real ME 2 gives the same picture. A page of two lanes costs about 1.4 µs and a call adds less than 0.3 µs. A mixed call costs the sum of its per-flavour pages. Packing by real ME would save about 100,000 of the 144,000 UMAMI calls of the grouped DY run, roughly 0.03 s: nothing measurable on CPU.

The `MG7_PROFILE_CLOCK` provider totals of the Phase 0 job logs, as read here (ticks divided by the reported rate), give 178 µs per event for grouped DY and disagree with this by two orders of magnitude, and a fit of them gives a negative per-call cost for tt̄. They were taken on a machine loaded by other jobs and are not used here.

### Consequence for K3

On CPU, relaxing the bridge guard and packing by real ME does not reduce work. Only two things do: kernels that accept a different flavour in each lane of a vector, or waves wide enough that each flavour fills its pages (`vector_size`). On GPU the call count matters more (launches and transfers), so the packing change keeps its value there.

Decision (2026-12-19): per-lane flavour in the SIMD kernels, together with the bridge guard and the packing key.

### Per-lane flavour prototype

`make_proto.py` (scratch) rewrote a copy of the generated grouped DY real ME 1 (`q q~ > e+ e- g`, `PMM_B1_R1`, `simd_128`, `FPTYPE=d`):

- `ALOHAOBJ` gains a per-lane flavour array, used when `flv_index` is -2.
- The five routines without flavour matrix couplings apply a 0/1 lane mask to their output on a mixed page. The six amplitudes with matrix couplings build their couplings lane by lane.
- The five external wavefunctions take per-lane flavours. `JampsPreamble.h` reads the flavour of each lane, the normalisation runs per lane, and UMAMI no longer sorts.

`check.c` (scratch) evaluated 64 RAMBO events, four flavours cycled, once in one-flavour batches and once in mixed batches of width 2, 4, 8 and 16. The original library and the prototype gave the same |M|² for every event and every width, within 2.3e-16 relative. That last ulp comes from the per-lane normalisation, which divides in another order.

Timing of the same bench as above, µs per call (two runs agree within 5 %):

| width | original, one flavour | original, four flavours | prototype, one flavour | prototype, four flavours |
|---|---|---|---|---|
| 2 | 1.62 | 2.90 | 1.63 | 1.69 |
| 4 | 2.96 | 5.69 | 3.13 | 3.07 |
| 8 | 5.94 | 5.88 | 5.63 | 5.79 |
| 16 | 10.90 | 10.86 | 11.20 | 11.18 |
| 64 | 42.86 | 42.83 | 43.34 | 45.51 |

The lane-by-lane coupling gather costs nothing measurable here. The prototype covers only what this real ME uses: no flavour-changing current (a W), no crossing, no `--hel_recycling`.

### Per-lane flavour in the generator

What the generated code does now. The SIMD backend changes behaviour; the scalar backend (one event per page) and the GPU (one event per thread) only gain the names the shared code uses.

- `ALOHAOBJ` gains `flv_lane[neppV]`. `flv_index == flv_mixed_id` (-2) marks a page whose lanes carry different flavours (`cpp_hel_amps_h.inc`). A page of one flavour never sets it and runs the code it ran before.
- External wavefunctions: each external call is followed by `MADMATRIX_FLV_LANES( aloha_obj[N], leg )`, which sets the lanes from `cFlavors` of each lane's flavour. On a page of one flavour it returns at once (`flv_external`, `JampsPreamble.h`). The crossing blend does the same with the base slot of the leg.
- Vertices (`MadMatrixALOHAWriter.get_coupling_def`, `madmatrix/model_handling.py`) keep the old scalar code for a page of one flavour. On a mixed page:
  - a diagonal vertex without matrix couplings multiplies its output by a 0/1 lane mask (`flv_diag_keep`);
  - an amplitude with matrix couplings builds each coupling lane by lane (`flv_lane_coupling`);
  - a fermion current with matrix couplings takes its output flavour and coupling lane by lane (`flv_lane_current`, through `partner1`/`partner2`);
  - a propagated flavour copies the lanes (`flv_copy`, also in `SUMW_1`/`SUBW_1`).
- Flavour guards of the plain calls test the flavours of the page, not of its first lane: `if( ( 0x…ULL & page_flv_bits[0] ) || … ) {` (`page_flavour_guard`). `page_flv_bits` is the OR of the lanes' flavour bits (`JampsPreamble.h`); the GPU `SigmaKin.cc` sets the bit of its event. A lane of another flavour computes the guarded calls and gets 0 from their flavour checks, as with `--mask=False`. The recycled calls (`--hel_recycling`) keep the `>> iflavor` test, and UMAMI keeps sorting their pages into one flavour each.
- The normalisation (`broken_symmetry_factor`) is applied per lane (`backend/simd/SigmaKin.cc`). UMAMI sorts by flavour under `--hel_recycling`, and otherwise only a batch that then needs less than one more page in 16 (`backend/simd/FlavorPages.h`): on a mixed page the plain LO kernels of `q q > z q q` were up to 27 % slower. The kernels of a `--hel_recycling` build have no per-lane code (`MADMATRIX_MIXED_FLAVOR_PAGES`, `backend/common/HelRecyclingBuild.h`), which cost LO `z j j` up to 5 %, and abort on a mixed page. The bridge accepts several flavours in one batch (`nlo_real_bridge.cc`).
- Fortran MC packing: `mc_compatible_real` keys a batch on the real ME (`evaluator`), the context, the history, `e` and the model epoch. Rows, flavours and aliases may differ within a batch. `mc_evaluate_provider_batch` and `mg7_nlo_real_try_batch` take a row and a flavour per event. The batch entry checks that every active row belongs to one real ME and falls back to Fortran otherwise. Every row of a real ME has the same order map, since the manifest builds it from the real ME's squared orders only (`madmatrix/output.py`).
- `mc_batch_trace.py` counts `mixed_flavour_calls`. It already compared each lane's flavour with its own request.

The first W+j check found one bug: the flavour guards read the first lane only. W+j reals 2 and 3 (24 flavours) gave |M|² off by a relative 1 on mixed pages, until the guards tested the page's bits.

### Kernel checks

`check.c` (scratch) evaluates 96 RAMBO events with flavour `e % nflav`, in one-flavour batches and in mixed batches of each width, and compares both with the scalar backend.

| Output | Real MEs | Flavours | Widths | SIMD against scalar | Mixed against one-flavour |
|---|---|---|---|---|---|
| DY grouped, `p p > e+ e- [QCD]` | 3 | 4 | 2, 3, 4, 8, 16 | ≤ 2e-15 | bitwise, every event |
| W+ grouped, `p p > e+ ve [QCD]` | 3 | 2 | 2, 3, 4, 8, 16 | ≤ 2e-15 | bitwise |
| W+j grouped, `p p > e+ ve j [QCD]`, `P0_gQ_Qveep` | 4 | 2, 24, 24, 2 | 2, 3, 4, 8, 16, 32 | ≤ 5e-15 | bitwise |
| same, `hip` on the host emulator | 4 | 2, 24, 24, 2 | 1, 2, 8, 32 | ≤ 4e-16 | bitwise |

- DY real 1 is also bitwise identical to the Phase 0 library.
- W+j uses the flavour-changing currents (`FFV2M_1`, `FFV2M_2`) and the flavour guards.
- The W+j real libraries also build in `FPTYPE` `f`, `m` and `v`, without warnings.

Crossing, at LO: standalone `p p > e+ e- j` (`P1_gQ_epemQ`, 2 flavours and 5 crossing rows, ids 0 to 9). `check_sa.exe perf --flavors` ran 96 RAMBO points with the ids cycled, so every page mixes flavours and crossings, and again with the ids sorted. The plain build and the `--hel_recycling` build, both `simd_128`, give the same |M|² bitwise on mixed and sorted pages. Both are 7.9e-14 from the scalar backend, mixed or sorted alike.

### MC@NLO end to end

Same settings as the K5 runs: 2000 events, `FKSExplicitSum` on, `simd_128`, V=16, `iseed=4242`. The outputs were regenerated with this tree (`DY_g3`, `TT_g3` in `~/Documents/mg7_nlo_grouping_phase0/`, script `k3.sh`). Calls and widths come from the traces of all jobs.

| Run | σ (pb) | Oracle requests | > 1e-6 | Max relative | Trace check | Calls | Mean width | Width 1 | Width 16 | Mixed calls |
|---|---|---|---|---|---|---|---|---|---|---|
| DY grouped, K5 | 2099 ± 7.1 | 637,530 | 0 | 6.6e-7 | pass | 144,168 | 4.23 | 22.2 % | 0 % | 0 |
| DY grouped, per-lane flavour | 2099 ± 7.1 | 637,530 | 0 | 6.6e-7 | pass | 41,722 | 14.62 | 0 % | 55.5 % | 41,604 |
| tt̄ grouped, K5 | 688.0 ± 3.5 | 2,134,045 | 0 | 5.8e-7 | pass | 172,965 | 11.46 | 7.8 % | 54.9 % | 0 |
| tt̄ grouped, per-lane flavour | 688.0 ± 3.5 | 2,134,045 | 0 | 5.8e-7 | pass | 133,513 | 14.85 | 0 % | 85.4 % | 19,602 |

- The LHE event blocks are byte-identical to those of the K5 runs, for DY and for tt̄. A DY run with the generated `mc_compatible_real` set back to the old key is byte-identical too. The oracle counts agree to the request. Mixing flavours changes which events share a call, not any result.
- The widths are those the Phase 0 traces predicted (14.62 and 14.85, see "Occupancy" above).
- Wall times (DY 112 s against 1473 s) are not comparable: the K5 runs shared the machine with other builds.

### Tests

- Unit (`python -m unittest`): the MadMatrix writer, components, build, invariants, density, export_cpp, `test_hel_recycle`, `test_fd_gauge_direction`, offload contract, provider packing, HELAS call writers, `test_mc_batch_trace`, `test_native_provider_wave`, `test_born_support`, diagram weights, single-lane preparation, commonlib, and `tests/unit_tests/fks`: 319 tests, OK.
- Updated tests:
  - `test_nlo_provider_packing`: two flavours of one real ME in one batch, and two real MEs in one batch (Fortran fallback).
  - `test_native_provider_wave`: a batch of two rows and flavours of one real ME. It also linked with `-Wl,--gc-sections`, which the macOS linker refuses; it now uses `-dead_strip` on Darwin.
  - `AxialGaugeReferenceTest` (HELAS call writers): its madmatrix assertions strip and check the `MADMATRIX_FLV_LANES` suffix.
  - `test_cmd.py`: the plain-build guard assertions look for `page_flv_bits`.
- Acceptance (`test_manager.py -pA`):
  - The guard and crossing tests passed: `test_madmatrix_hel_recycling_flavour_masks_vs_fortran`, `test_madmatrix_mask_false_vs_fortran`, `test_madmatrix_hel_recycling_flavour_masks_crossed`, `test_gpu_backend_host_emulation` and `test_per_event_different_cross`.
  - The grouped tt̄ SIMD batch oracle (`test_grouped_qcd_ttx_madmatrix_cpu_simd_batches`) passed.
  - `test_grouped_mixed_wj_madmatrix_cpu_simd_components` and `test_restricted_orders_scalar_and_batch` crashed (SIGSEGV) in their batch probe. `SMATRIX_REAL_VEC_BATCH`, the generated wrapper of `real_me_chooser.f`, still passed one row and one flavour to the batch entry, which now takes arrays. The fixed-form implicit interface let it compile. The wrapper keeps its one-row interface and now fills a row and a flavour per event. Its only other caller is `smatrix_real_vec_batch_frame` (`boost_to_frame.f`), called from the unlinked `driver_vec.f`; that is why the MC@NLO runs never reached it.
  - With the fix, both pass (2 tests, OK, 313 s, `simd_128`).
- `test_bridge_rebuild_binds_model_precision_and_library_tag` is flaky here: 2 failures in 20 runs at `8997cdaf52`, 6 in 20 with this change. The second of three rebuilt bridges returns the first library's value. It fails at `8997cdaf52` too and was not chased. It failed once more in the last offload-contract run (19 tests, 1 failure, this test).

### IOTest drift (goldens not updated)

`test_manager.py -R` on every IOTest that records a file this change writes. The goldens are left for the maintainer.

| IOTest | Files that differ | Cause |
|---|---|---|
| `IOTestFDGauge/FDgauge_madmatrix` | `src/HelAmps_sm.h` | per-lane flavour helpers and the mixed-page branches of the routines |
| `IOExportEWSudTest/test_ppzz_ewsudakov` | 10 `mc_native_context.f90`, 10 `real_me_chooser.f` | packing key and wave buffers; the stub's per-event rows and flavours |
| `IOExportFKSTest/test_pptt_fks_loonly`, `test_pptt_fksreal`, `test_pptt_fksrealew`, `test_tdecay_fksreal` | 3 + 3 + 5 + 1 of each of the two files | same |
| `IOExportFKSTest/test_ppw_fksall`, `test_wprod_fksew` | 2 of each of the two files, and 4 `coef_construction_1.f` / `mp_coef_construction_1.f` each | same; the coefficient files are the K1 drift of Phase 2 |

- `IOExportEWSudTest/test_pptt_ewsudakovSA` and the `TestAlohaWriter` goldens do not drift.
- The coefficient files drift at `8997cdaf52` and not at `55765b86d7`. Their goldens record the duplicated loop chain that K1 removed. With one chain, the last update becomes the terminal one (`DP_TERMINAL_WL_1_1` with its inexact flag).

### `driver_vec.f` and `BinothLHA_vec`

- `driver_vec.f` is copied into every output but never linked. It defines `update_fks_dir` and `get_born_nFKSprocess`, which `fks_singular.f` also defines. The `driver_vec` module that `mint_module.f90` uses is in `driver.f90`. The file's only build mention is the flag list `OPENMP_RECURSIVE_OBJS` in `makefile_fks_dir`.
- Three test files compile or extract routines of it: `test_nlo_single_lane_preparation.py` (`prepare_single_lane_cache`), `test_nlo_mc_mapping_cache.py` (the Born cache of `amplitudes_ivec`) and the acceptance test `test_nlo_frame_routing.py` (compiles it as `frame_vec.o`). `test_export_fks.py` checks its name in the makefile.
- `BinothLHA_vec` has no callers in any of its four variants (`BinothLHA.f`, `BinothLHA_OLP.f`, `BinothLHA_user.f`, `BinothLHADummy.f`).

## Phase 3b: fixed-order batching (2026-12-19)

Tree: this branch after `578b2360b0`. Machine: macOS arm64, `simd_128`. The machine was shared with other jobs (load average 13 to 76), so the times below are indicative. Phase 4 (L9) measures performance on pinned cores.

### Design: prefetch, not pause and resume

`madevent_mintFO` called `mint(sigint)` one draw at a time, so the offload only made width-1 calls. MC@NLO batches by pausing each draw at its real request and resuming it later (`evaluate_native_cohort`). Its event selection and shower scales depend on matrix element values, so it has to. Fixed order does not: `sigint` is straight-line code, and no real value changes which reals it asks for next. Every real request of a draw follows from its random numbers and its phase space alone, so fixed order prefetches.

Pause and resume would also work for fixed order, but it was rejected on long-term grounds. It keeps a full saved state per draw, which caps the width (memory, poor cache use, worse at GPU widths). A state the save misses gives silently wrong weights, and its validation can only be statistical. Prefetch builds the real phase space of each request in its pass, and `sigint` reuses it (see "Kinematics reuse" below). It extends to Born and virtual batching, and its validation is exact (below).

How it runs (`vector_size` > 1):

1. `mint_module.f90`, `evaluate_fo_cohorts`. For each cohort of `vector_size` draws, MINT draws each lane exactly as the one-draw loop does (`get_channel`, `get_random_x`) and saves its state (`save_fo_lane`).
2. Hook stage "draw", `fo_prefetch_draw` (`driver_mintFO.f`). It makes the FKS-sector pick of the lane (`fo_MC_integer`). In mode 2, for every FKS configuration of the picked group, it builds the real kinematics and cuts (`fo_real_kinematics`) and the scale and α_s (`fo_real_event_scale`). Then it calls `smatrix_real_amp_frame` with the bridge in record mode. `sigint` uses the same two helpers, so the two cannot drift apart. Recording through the real call chain keeps every router and frame change on the way to `mg7_nlo_real_try`.
3. In record mode, `mg7_nlo_real_try` (`nlo_real_offload.f90`) queues the exact request: real ME, flavour, momenta, g, e and lane. It returns zero. A row that cannot be offloaded is not recorded.
4. Hook stage "dispatch", `mg7_fo_real_prefetch_dispatch`. It makes one bridge call per real ME and electroweak coupling for the whole cohort. Rows and flavours mix in a call (Phase 3).
5. For each lane, MINT restores the lane and runs the unchanged `sigint`, then `accumulate_the_point`. `fo_MC_integer` returns the pick the prefetch pass drew. `mg7_nlo_real_try` returns the queued result whose request matches the lane's own bit for bit. If none matches, it evaluates the request alone, as before.

Modes (`mg7_fo_real_prefetch_mode`):

| Mode | When | What |
|---|---|---|
| 0 | no real ME offloaded (plain output, `fortran` backend, or no library) | one-draw loop; `vector_size` is reported unused |
| 1 | `MG7_FO_REAL_PREFETCH=0` (or `off`) | cohorts and picks, nothing prefetched: every real is evaluated alone by `sigint` |
| 2 | default with offloaded reals | prefetch |

- Cohorts also need a run that evaluates reals (`abrv` not `born`, `bovi`, `bosk` or `vi*`). Real-channel jobs are batched too (see "Real-channel jobs" below).
- `VECTOR_SIZE` reaches `input_app.txt` from the run card's `vector_size` (`write_input_file`).
- At width 1 the code path is the old one.
- At width > 1, MINT's channels and x (`ran3`) come in the same sequence as at width 1. The FKS-sector picks and the virtual fraction share `ran2`, and a cohort uses its numbers in a different order: the picks of all its lanes first, then the virtual fractions. So the picks and virtual fractions differ from width 1, and so do the results, which stay statistically equivalent but not bitwise equal.

### Exact validation

Mode 1 and mode 2 at the same width draw the same points and take the same picks. The only difference is whether each real comes from the batch or from a call of its own. Phase 3 showed that a lane's result in a batch is bitwise its width-1 result. So any difference between the two modes is a leak from the prefetch pass into `sigint`, or a wrong lookup. The check is a byte comparison of every job's `results.dat`, `MADatNLO.HwU`, `mint_grids`, `grid.MC_integer` and `scale_pdf_dependence.dat`, and of the combined histograms.

Settings: grouped outputs generated with this tree (`DY_fo`, `TT_fo` in `~/Documents/mg7_nlo_grouping_phase0/`, script `p3b_final.sh`), `npoints_fo` 5000 × 3 after a 2000 × 3 grid, `FKSExplicitSum` on, `iseed` 4242.

| Process | Width 1 against the Phase 3 code | σ width 1 (pb) | σ width 16 (pb) | Mode 2 against mode 1 at width 16 | Requests per job | Misses | Unused | Events per call |
|---|---|---|---|---|---|---|---|---|
| DY grouped | byte-identical | 2102 ± 17 | 2095 ± 17 | byte-identical | 52,104 and 52,108 | 0 | 0 | 21.3 |
| tt̄ grouped | byte-identical | 682.4 ± 7.0 | 684.7 ± 7.2 | byte-identical | 16,935; 52,488; 52,488 | 0 | 0 | 9.3 (gg), 24.8 (qq̄) |

- The plain Fortran output of DY (no `--me_exporter=mg7`) at `vector_size` 16 compiles with the stubs of `export_fks.py`. It reports "Vector size 16 unused" and gives 2102 ± 17 pb.
- A batch has more than 16 events when a draw makes several requests to one real ME (several FKS configurations of a group).

### Cost

One tt̄ job (`P0_gg_ttx`, channel G1, saved grids, 100k points, one iteration, user CPU, 2 to 4 repeats):

| Run | User CPU (s) | Prefetch passes (s) | Real batches (s) |
|---|---|---|---|
| width 1 | 3.38–3.42 | – | – |
| width 16, mode 1 | 3.41–3.55 | 0.02 | – |
| width 16, mode 2, prefetch with the Born phase space | 3.27–3.39 | 0.29 | 0.39 |
| width 16, mode 2, final | 3.12–3.27 | 0.20 | 0.38–0.39 |

- 124,695 real requests go into 13,208 calls, 9.4 events per call. Batched, a request costs 3.1 µs. From the mode 1 to mode 2 difference, a width-1 request costs about 7.5 µs.
- A 15 s profile at width 16, with the Born still in the prefetch pass, split as follows: `sigint` 79 %, batched reals 11.5 %, prefetch pass 9 %. Within the prefetch pass, the real phase space and cuts took 53 % and the Born phase space 27 %.
- The prefetch pass no longer builds the Born phase space. `generate_real_phase_space` builds the same Born point when it has none. The counters (0 misses, 0 unused) and the byte comparison confirm it.
- The prefetch pass may take shortcuts like this safely. A request it gets wrong becomes a miss or an unused entry, which costs time but never changes a result.
- tt̄ is Born and virtual dominated, so the net gain is a few per cent. Processes dominated by the reals, and wider SIMD (`simd_256`, `simd_512`), gain more. That is for L9.

### Kinematics reuse

In mode 2, `sigint` now reuses the real phase-space points of the prefetch pass instead of generating them a second time.

- The prefetch pass keeps the point it generates for each lane and FKS configuration. These are kept in the module `fo_kinematics_reuse`, at the top of `driver_mintFO.f`.
- In `sigint`, `fo_real_kinematics` restores that point instead of calling `generate_real_phase_space`. It first reactivates the configuration and the channel (`update_fks_dir_FO`, `initialize_fks_phase_space`), then the point (`restore_fks_phase_space`). This is the sequence MC@NLO uses for its outer point after the native histories (`driver_mintMC.f`).
- The point is the existing `fks_phase_space_point`. Its capture (`capture_fks_phase_space`) covers every variable of `fks_phase_space_data`.
- An entry serves only the lane, FKS configuration, channel, `ndim`, and exact bits of x and of the input Jacobian it was generated from. Any other request generates its point as before, which costs time and never changes a result. Each cohort starts empty.
- Everything else in `fo_real_kinematics` still runs in `sigint`: `update_fks_dir_FO`, the prefactors, the frames and the cuts. So does the scale and α_s of `fo_real_event_scale`. `passcuts` may leave state behind, and the rest is cheap. In the profile above, the phase space was 60 % of the prefetch pass, `update_fks_dir_FO` 16 % and `passcuts` 9 %.
- `MG7_FO_KINEMATICS_REUSE=0` (or `off`) switches the reuse off. The job log reports `Fixed-order kinematics reuse: stored=, reused=, regenerated=, unused=`.

Validation (`p3b_kin.sh`, the same settings as above) compares against the runs of the committed Phase 3b driver (`cbafb304c9`):

| Process | Width 1 | Width 16, reuse on | Width 16, reuse off | Points stored and reused per job | Regenerated | Unused |
|---|---|---|---|---|---|---|
| DY grouped | byte-identical | byte-identical | byte-identical | 52,488 and 52,488 | 0 | 0 |
| tt̄ grouped | byte-identical | byte-identical | byte-identical | 16,935; 52,488; 52,488 | 0 | 0 |

DY stores more points (52,488) than it makes real requests (52,104): points that fail the cuts are stored and reused too.

Cost, on the tt̄ `gg` job above (100k points), on a machine at load average 3 to 8:

- The phase-space time that MINT samples inside the integrand halves, from 0.21–0.27 s to 0.10–0.13 s, over 6 alternating pairs.
- The net gain is about 0.1 s of 3.2 s, about 3 %. Whole-job user CPU is 3.12–3.20 s with reuse and 3.19–3.37 s without, over the 3 quieter repeats, which is within the noise of whole-job times here.
- Storing the points adds about 0.01 s to the prefetch pass (0.204–0.212 s becomes 0.216–0.221 s).

### Real-channel jobs

A real-channel job (`CHANNEL_TYPE = 1`) integrates the hard real remainder with one channel per real diagram (`compute_hard_real_channels`). The output turns these jobs on by default (`real_channels_x0` > 0) when some real diagrams have propagators the Born channels do not follow. Each draw evaluates its real ME once, together with the per-diagram weights `real_amp2` of the partition. Until now that request always went to Fortran, because the bridge returned no diagram weights.

What changed:

- **Bridge.** `mg7_nlo_real_evaluate_ew_diagrams` also returns `UMAMI_OUT_DIAGRAM_AMP2`, and `mg7_nlo_real_diagram_count` gives the number of diagrams of a real ME.
  - The kernels compute the per-diagram numerators on every UMAMI call (the diagram random number is always passed), so asking for them changes no squared order.
  - MadMatrix numbers the diagrams as the Fortran real ME: same matrix element, no crossing (`ncross = 1`), and the diagrams with a 4-vertex left out by both (15 of 16 for gg → tt̄g).
  - UMAMI normalises the weights to their sum. The partition only uses ratios.
  - With unit coupling blocks and several amplitude orders, UMAMI refuses the weights. The bridge then returns 2, not 1.
- **Offload module.**
  - The `SMATRIX_REAL` wrapper sends a diagram request to `mg7_nlo_real_try_diagrams` first, and keeps Fortran only when that refuses.
  - A real ME that cannot return its weights keeps Fortran for those requests, decided at its first one (`refuse_diagrams`). A refusal after weights were returned stops the run: a partition must not change backend mid-run.
  - The FO queue marks diagram requests (`fo_diagrams`, `fo_weights`). The dispatch batches them apart from plain requests, and a lookup matches the kind too.
- **Driver.**
  - Real-channel jobs run in cohorts.
  - Their prefetch draw makes no FKS pick (`sigint` makes none there). It runs `compute_hard_real_channels` in record mode, which skips `initialize_weight_analysis`, `pass_cuts_check` and the weight records.
  - Record mode makes the same real ME calls as `sigint`, frame changes included. It sets up only the sectors whose `me_frame` mask differs from the last evaluated one. Skipping the setup of the others cut the prefetch passes from 2.9 s to 0.63 s per 100k draws.

Validation: a fresh grouped tt̄ output of this tree (`TT_rc`, script `p3b_rc.sh`), with the same settings as above:

| Check | Result |
|---|---|
| Real channels off (`real_channels_x0 = -1`), widths 1 and 16, against the `TT_fo` runs of the previous commit | byte-identical |
| `real_channels_x0 = 0.05`: σ with the Fortran backend, width 1 | 661.1 ± 8.1 pb |
| Same, MadMatrix `simd_128`, width 1 | 661.1 ± 8.1 pb |
| The 11 real-channel jobs, MadMatrix against Fortran at width 1 (same points) | totals agree to 2e-15 relative or better |
| The 3 ordinary jobs, same comparison | 3e-6 (gg), 6e-9 (qq̄): the Fortran and MadMatrix reals, as before |
| Width 16, prefetch on against off | byte-identical; σ = 682.9 ± 7.7 pb |
| Prefetch counters, real-channel jobs | 13,122 requests per job, all hits; 0 misses, 0 unused, 0 failed |
| Runs refusing the weights (`diagram weights from the Fortran matrix element`) | none |

The 2e-15 agreement of the real-channel jobs is the pointwise check of the weights. Each job sums 13,122 points of the same draws, so a different diagram numbering or helicity sum in the partition would show at the per-mille level.

Cost, on the gg real-channel job `all_G2` (100k points, one iteration, load average about 4):

| Width | Prefetch | User CPU | Prefetch passes | Real batches |
|---|---|---|---|---|
| 1 | | 4.07–4.19 s | | |
| 16 | off | 4.13–4.25 s | | |
| 16 | on | 4.34–4.56 s | 0.62–0.65 s | 0.36–0.38 s |

Prefetch costs about 5 % on this job. The gg → tt̄g real ME is cheap: batching saves about 0.8 s in `sigint`, and the remaining record pass costs 0.63 s. A real ME with more legs gains.

Profile (unstripped copy, width 16): `update_fks_dir_FO` takes about half of the job. Almost all of it is `fks_inc_chooser` → `activate_native_context` → `mc_sync_native_tables`. On every change of the active sector within a context, that routine zeroes and re-copies all the Born configuration tables and recomputes the propagator masses. A real-channel draw changes sector several times: its channel, then every sector of its ME in `sigint`. This cost was there before this change and at every width. It is also what the record pass mostly pays, once per draw.

### Tests

- `test_nlo_provider_packing.test_fixed_order_prefetch_matches_single_events` builds the generated module against a fake provider. It checks the following:
  - recording evaluates nothing and returns zero;
  - rows 7 and 8 (two flavours of one real ME) go in one call;
  - every lane gets the bits of its width-1 result, in any order;
  - an unrecorded request is evaluated alone;
  - a real ME no backend may evaluate is not recorded;
  - the counters are right.
- `test_nlo_real_offload_contract.test_fixed_order_jobs_pass_vector_size`: `input_app.txt` has `VECTOR_SIZE` only when `vector_size` > 1.
- The Phase 3 unit set plus `tests.unit_tests.iolibs.test_export_fks`: 375 tests, 7 failures and 1 error, none from this change.
  - The six `IOExportFKSTest` IOTests fail on the golden drift below.
  - `test_bridge_rebuild_binds_model_precision_and_library_tag` fails on the known flake (macOS make 3.81 one-second mtimes, fixed on its own branch in `f1c1af3fc2`).
  - `TestFKSOutput.test_w_nlo_gen_gosam` errors at `578b2360b0` too: `set OLP GoSam` is refused with `low_mem_multicore_nlo_generation` under Python 3.
- Kinematics reuse:
  - `tests/unit_tests/fks/test_fo_kinematics_reuse.py` compiles the module from the template against a stub point type. Its three tests check the following:
    - an entry serves only its own lane, FKS configuration, channel, `ndim`, and exact bits of x and of the Jacobian. A miss leaves the point and the Jacobian alone.
    - an entry of another lane with the same key is never served, even inside the lane's range;
    - a new cohort drops the entries;
    - the storage grows past its initial sizes;
    - the counters and the environment switch work;
    - `fo_real_kinematics` reactivates the configuration and the channel before the point.
  - The Phase 3b commit broke `test_folding_virtual.test_delayed_endpoint_resets_previous_virtual_and_draws_once`. The test cut its fixture at the `if (firsttime) then` that followed `call vs_begin_point` in `sigint`, and `fo_setup_fks_maps` replaced that block. The anchor is now `call fo_setup_fks_maps()`.
- Real-channel jobs:
  - `test_nlo_provider_packing.test_fixed_order_prefetch_diagram_weights`:
    - diagram requests are batched apart from plain requests;
    - each lane gets the bits of its width-1 result, weights included;
    - a request of the other kind is not served.
  - `test_diagram_refusal_keeps_fortran_for_diagram_requests`: a real ME whose weights do not fit keeps Fortran for its diagram requests, in and out of a cohort, and its plain requests stay offloaded.
  - `test_nlo_real_diagram_weights`: the wrapper asks the bridge first and fills `real_amp2` from it, and falls back to Fortran.
  - `test_real_channels_weights.test_record_mode_makes_every_request_and_adds_nothing`: record mode makes the same ME calls as `sigint`, frame changes included, and adds no weight record.
- After the real-channel change, the unit tests that read `driver_mintFO.f` or the generated offload module (`test_real_channels_weights`, `test_real_channels_phase_space`, `test_fo_kinematics_reuse`, `test_folding_virtual`, `test_nlo_provider_packing`, `test_nlo_real_diagram_weights`, `test_nlo_real_offload_contract`, `test_fxfx_fixed_order`, `test_nlo_fo_born_reuse`) are 50 tests with 2 failures, both not from these changes:
    - the bridge-rebuild flake;
    - `test_fxfx_fixed_order.test_counterevent_and_real_scales`, which also fails on `main` (`726db6a861`): its fixture cannot find `genps.inc`.

### IOTest drift (goldens not updated)

The same files as in Phase 3: 26 `real_me_chooser.f` and 26 `mc_native_context.f90` in `IOExportFKSTest` and `IOExportEWSudTest/test_ppzz_ewsudakov`, plus the 8 K1 coefficient files. The chooser files now also contain the six `mg7_fo_real_prefetch_*` stubs. No IOTest records `driver_mintFO.f` or `mint_module.f90`.

### Born and virtual in fixed order

The Born and the virtual already run inside the cohort. Each lane's `sigint` calls them once per draw, in Fortran, through the `*_buffered` kernels of `fks_buffered.f`. Neither has a batched evaluator:

- The virtual is MadLoop, called by `BinothLHA` for one point. `BinothLHA_vec` is a scalar copy of it and has no caller. Nothing in the code base evaluates loop amplitudes in batches.
- The Born is the Fortran Born provider: `libmc_born_support`, generated by `madgraph/iolibs/born_support.py` and also used by MC@NLO.
  - It computes per-diagram, per-helicity amplitudes (`SAVEAMP`) once per point.
  - From them it builds the Born per squared order, the spin-correlated term for the sector's `glu_ij`, the colour density behind the colour links, the flows and the diagram weights.
  - An LRU cache reuses the amplitudes across the FKS configurations of a point.
  - The mg7 output builds MadMatrix libraries for the reals only. UMAMI returns |M|², squared orders and diagram weights, but none of the colour or spin correlations the counterterms need.

Shares from the profile above (tt̄ `P0_gg_ttx`, width 16, 12,187 samples, top of stack):

| Part | Share |
|---|---|
| Born provider (`libmc_born_support`) | 26.0 %; its HELAS routines are about 17 %, and the rest is the provider, colour sums and copies |
| PDFs (`lh_polint`, `lh_polin2`, `nnevolvepdf`, `pdg2pdf`) | 23.9 % |
| Batched reals (MadMatrix `PMM_*` libraries) | 10.2 % |
| Virtual (`sloopmatrixhel_thres_flavor` subtree) | about 4 % |
| Timers (`getrusage`) | 1.6 % |

The sampled timings of the width-1 job logs agree on the Born. `Born_matrix_elements` is 21 % (tt̄ `gg`) to 48 % (DY `q q~`) of the sampled time. These logs time only 131 points per job, and the virtual trick evaluates the virtual on a fraction of them, so their virtual times are too noisy to use. The PDFs cost about as much as the Born; they are outside this plan.

Decisions (2026-12-19):
- The Born helicity amplitudes are to be evaluated in batches by MadMatrix, with the colour and spin algebra kept in the Fortran provider. This is Phase 3c of the plan.
- The virtual numerator moves to C++ in MadMatrix, behind UMAMI, with the reduction kept per lane. This is Phase 3d. The virtual is small for tt̄ but dominates more complex processes.

### Not done in Phase 3b

- Born and virtual: they run in the cohort, per draw, in Fortran (above). Batching the Born is Phase 3c, and batching the virtual numerator is Phase 3d.
- The real-channel prefetch does not reuse its kinematics: `generate_momenta_real_channels` is cheap next to the sector setup.
- GPU widths are not tested (SIMD first).
- No FO consumer was added to `mc_batch_trace.py`. The mode 1 against mode 2 byte comparison and the hit, miss and unused counters are a stronger check of the same ownership.

## Native table sync on a change of sector (2026-12-19)

The real-channel profile (Phase 3b, "Real-channel jobs") put about half of a real-channel job in `mc_sync_native_tables`, called through `update_fks_dir_FO` → `fks_inc_chooser` → `activate_native_context`.

The cause:
- `activate_native_context` called `mc_sync_native_tables` on every change of the active sector within a context.
- That routine zeroed and re-copied the context's Born topology (`mapconfig`, `iforest`, `sprop`, `tprid`, `gforcebw`), colours (`icolup`, `icolamp`), mothers and the slot 0 of `c_configurations`, and recomputed the propagator masses (`mc_native_props`).
- Of all that, only the Born flavours (`idup(:,1)`, from `sector_born_ids`) and the identical-particle factor depend on the sector, and only in a flavour-grouped output.

The change (`Template/NLO/SubProcesses/mc_native_runtime.f`):
- The routine remembers the context it copied last (`synced_context`).
- When asked again for that context, it updates only the sector's Born flavours and identical-particle factor, then returns.
- Every other call (a new context, `mc_activate_provider_point`) copies everything, as before.

This is exact as long as nothing else writes these COMMONs.
- A scan of `Template/NLO`, the templates and a generated grouped output finds no other writer of the three native Born COMMONs.
- `fill_configurations_common` writes `c_configurations` once at initialisation, with the same content as the sync.
- The propagator masses in slot 0 of `c_configurations` are now refreshed only when the context changes. They come from model parameters that do not change during a run, like the masses of the real configurations, which `fill_configurations_common` fills once.

### Checks

- `test_born_support.TestBornLibrary.test_native_context_switching`, extended:
  - after every activation (a sector change within a context, a context change, and back to sector 1, three times), the COMMONs hold exactly the active context's tables, with no stale entry of a larger context;
  - slot 0 of `c_configurations` and `mc_native_props` agree;
  - in a grouped output (the new `grouped` export, `p p > t t~` with `nlo_flavor_grouping`), `idup` and the identical-particle factor are the sector's.
  - The extended test passes on both the old and the new sync. It fails, as it should, when the fast path skips the flavour update (`stop 13`, grouped output) or is taken after a change of context (`stop 12`).
- Grouped tt̄ output `TT_rc`, the new sync against the previous commit:

| Run | Result |
|---|---|
| MC@NLO, 2000 events, `simd_128`, width 16, old and new runtime on the same output | events byte-identical |
| FO, real channels off, widths 1 and 16, against `TT_fo` (`fo_v1f`, `fo_v16f`) | byte-identical |
| FO, `real_channels_x0 = 0.05`, Fortran width 1 and width 16, against `rxb_f1` and `rxb_v16` | byte-identical; prefetch counters as before (13,122 hits per real-channel job, 0 misses) |

A trap met on the way: a `launch aMC@NLO` on this output resets `real_channels_x0` to -1 in the run card. The first real-channel FO check therefore ran with real channels off, and was redone.

### Gain

Real-channel job `P0_gg_ttx/all_T2` (100k points, one iteration, as in Phase 3b), old and new executables interleaved, 3 repeats, user CPU:

| Width | Prefetch | Old sync | New sync | Prefetch passes (old → new) |
|---|---|---|---|---|
| 1 | | 4.23–4.28 s | 2.53–2.54 s | |
| 16 | on | 4.34–4.40 s | 2.35–2.41 s | 0.62–0.63 s → 0.30 s |
| 16 | off | 4.20–4.28 s | 2.46–2.52 s | |

The job takes 40 % less time at every width, with the same result. Width 16 with prefetch is now the fastest configuration, about 5 % faster than width 1, where it was 5 % slower before.

The ordinary FO and MC@NLO jobs also change sector on every point (the FKS pick, then the counterevents). The paper-table rerun measures what the change gives on complete runs (`~/Documents/mg7_nlo_table_rerun`, see the plan).

## Soft and collinear test input of grouped outputs (2026-12-20)

`compile` runs `test_soft_col_limits` (test_ME, test_MC) in every P* directory. The program asks for a Born graph once per integrated FKS configuration (`FKS_INTEGRATED` in `nFKSconfigs.inc`), and `write_test_input` gave it a fixed 50 answers. A grouped directory gives every flavour of a merged parton its own FKS configuration, so it can need more:

| Directory | FKS_CONFIGS | FKS_INTEGRATED |
|---|---|---|
| DYJ ungrouped `P0_gu_uemep` | 21 | 10 |
| DYJ grouped `P0_gQ_Qemep` | 165 | 70 |
| TT grouped `P0_gg_ttx` | 54 | 24 |

At configuration 51 the program read past the end of its input (`Fortran runtime error: End of file`, `test_soft_col_limits.f` line 613) and the compilation of the output stopped. Every grouped jet row of the paper-table rerun (DYJ, TTJ, EEJJ, TTJJ) failed this way; grouped DY and TT stay under 50 and ran.

`write_test_input` now writes one answer per configuration of the largest directory (`max_fks_configs`, reading `FKS_CONFIGS`, an upper bound of `FKS_INTEGRATED`; unread answers are ignored), and at least 50, so an output that fitted before gets the same input file. Test: `tests/unit_tests/interface/test_amcatnlo_test_input.py` (fails on the old writer except for the at-most-50 case).

Trap: `compile` (and `launch`) exit with status 0 when a P* directory fails to compile. The rerun harness now also requires a `madevent_mintMC` in every FKS directory before it calls a cell compiled.

## Paper-table rerun: first results (2026-12-20)

Single-core rows on nic6, seeds 42–46, median of the per-seed speed-ups against main's Fortran time (paper value in brackets). "Branch" is this branch with the sync fix and grouping off.

| Row | Version | Fortran | Batches of 8 | AVX2 | AVX-512 |
|---|---|---|---|---|---|
| DY | main | 1 | 0.86 (0.84) | 0.87 (0.86) | 0.90 (0.87) |
| DY | branch | 1.04 | 0.88 | 0.90 | 0.92 |
| DYJ | main | 1 | 0.91 (0.92) | 1.02 (1.02) | 1.10 (1.12) |
| DYJ | branch | 1.04 | 0.94 | 1.06 | 1.11 |
| TT | main | 1 | 0.97 (0.91) | 1.13 (1.11) | 1.09 (1.14) |
| TT | branch | 0.96 | 0.90 | 1.09 | 1.11 |
| TTJ | main | 1 | 0.93 (0.95) | 1.53 (1.61) | 1.70 (1.77) |
| TTJ | branch | 1.00 | 0.96 | 1.62 | 1.79 |

Cross sections agree in every cell. nic6 was shared with other users, so the absolute times are 1.4–1.9 times the paper's; only the in-job ratios are meaningful.

With grouping on, DY and TT are slower than main: 0.87 and 0.53 in the Fortran column. The grouped output has far more FKS configurations, because the ungrouped output already merges flavours with identical matrix elements (`P0_uux_ttx` covers the five flavours through the PDF sum) while the grouped one gives each flavour its own sector:

| Row | P dirs ungrouped → grouped | FKS configurations per directory | Born time | Real time |
|---|---|---|---|---|
| DY | 4 → 2 | 4 → 20 | 4.5 → 15.3 s | 3.5 → 9.0 s |
| TT | 3 → 3 | gg 12 → 54, qq̄ 8 → 41 | 6.0 → 25.6 s | 11.2 → 19.0 s |

Grouping can only gain where the flavours have different matrix elements; for these rows it repeats the same Born once per flavour. This is an open point for Phase 4 (L9 performance). The grouped jet rows (DYJ, TTJ, EEJJ, TTJJ) are rerun with the test-input fix, each job with a fresh main Fortran reference (logs in `logs_g`).

## Grouped jet rows: flavour-blind FKS pair lists (2026-12-20)

**Symptom.** The grouped DY+j rerun (nic6, MC@NLO, five seeds) was 2.3 % low: 157.3 against 161.0 ± 0.6 pb for main, with pulls of −3.0, −3.0, −4.5 and −3.1 in the four columns, and 18 of 20 cells below main. The deficit was spread over every channel type (q g, g q, q̄ g, g q̄, q q̄, q̄ q). Grouped DY and tt̄ agreed with main.

**Fixed order isolates it** (macOS, `loop_sm-no_b_mass`, 5 flavours, `nn23nlo`, the kit's cuts, Fortran reals; `~/Documents/mg7_dyj_deficit`):

| Run | Ungrouped | Grouped |
|---|---|---|
| LO | 124.4 ± 0.09 pb | 124.5 ± 0.11 pb |
| NLO, before the fix | 161.1 ± 0.33 pb | 157.4 ± 0.40 pb (−7σ) |
| NLO, after the fix | 161.1 ± 0.33 pb | 160.3 ± 0.35 pb |
| NLO, after the fix, second seed | 160.2 ± 0.32 pb | 161.1 ± 0.34 pb |

After the fix the two seeds differ by −0.8 and +0.9 pb, and the mean difference is +0.1 ± 0.3 pb (grouped 160.7, ungrouped 160.6). Before it, every channel type was low. The two ungrouped seeds alone differ by 2σ, the known under-coverage of MINT errors.

The Born and its flavour sum are right; the NLO part loses the same 2.3 % at fixed order and in MC@NLO, so the bug is in the integrand.

**Cause.** `fks_j_from_i` lists, for each leg i, the legs it can be collinear to: the pairs of the partition of unity in `fks_Sij.f`, where every listed pair adds a term to the denominator of S_ij. The exporter wrote it for every grouped sector from the merged real process (`fksborn.real_processes[n_me-1].fks_j_from_i`). For Q Q~ > e+ e- Q Q~ that list pairs each final Q with the initial ones, which is right when the flavours are the same and wrong otherwise. The physical row u u~ > e+ e- d d~ (sector 31 of `P0_QxQ_emepg`) got {5:[2], 6:[1,5]} instead of the ungrouped {6:[5]}. The extra pairs have no FKS configuration, so the S functions of the real ones summed to less than one away from the singular limits, and the four-quark reals were under-counted. In the limits the real pair dominates the sum, so `test_soft_col_limits` passed everywhere. The FKS configurations themselves were right: `get_fks_flavor_map` already drops pairs whose physical Born row does not exist.

The same merged list fed the MC-history pairs (`allowed_pairs` in `export_fks.py`, `allowed` in `born_support.json`), so such sectors were also flagged incomplete (`MC_HIST_COMPLETE=.false.`). That path is not active in these runs.

It affects every grouped process with a real where two legs of one merged group can have different flavours: four-quark reals (all jet rows: DY+j, tt̄+j, EE+2j, tt̄+2j, W+j) and, with merged leptons, photon splittings. DY and tt̄ have no such real, which is why they agreed.

**Fix.** `fks_common.physical_fks_j_from_i(fks_j_from_i, info, model)`: for a grouped sector, keep a pair only if its legs that belong to one merged group carry the same physical flavour. FKS splittings go through a gluon or photon vertex, which keeps the flavour; the grouped model has only merged vertices, so the test is on merged-group membership. Ungrouped sectors keep their list. It is used for the `FKS_J_FROM_I_D` lines, the MC-history pairs and `born_support.json`.

**Checks.**
- All 175 physical real processes of `p p > e+ e- j [real=QCD]` have the same pair list grouped and ungrouped (ungrouped processes expanded over their IPROC lists).
- `test_grouped_fks_pairs_are_those_of_the_physical_row` (`tests/unit_tests/fks/test_fks_helas_objects.py`) does the same comparison for `p p > w+ j [real=QCD]` and pins u d~ > w+ s s~ to its single (s, s~) pair. It fails with the filter bypassed.
- `testFKSHelasObjects` (17), `TestGroupedFKSMetadata` (12), `TestFKSCommon` (19), `test_native_context_switching`: OK.
- The 13 grouped IOTest `fks_info.inc` goldens (W, tt̄, EW, top decay) have no flavour-violating pair, so they do not change.

**Test-fixture regression from Phase 3b.** `fo_MC_integer` (`mint_module.f90`, `cbafb304c9`) calls `get_MC_integer`, which the Fortran harnesses of `TestFKSExplicitSum`, `TestBornSpreading`, `TestMintChannels` and `TestMintUncertainty` did not link: they failed with an undefined symbol. `mint_fixture.mint_runtime_modules` now adds a stub that stops if called; the 34 tests pass.

**Paper-table rerun.** Every grouped jet-row value measured before the fix is biased: DY+j on nic6, and the grouped tt̄+j jobs still running there. The grouped EE+2j and tt̄+2j node jobs on manneback were cancelled before they started. All four grouped jet rows are rerun with the fix, regenerated from the patched tree, with logs in `logs_k` (job list in the kit README, "K15 rerun"). The regenerated grouped DY+j output has no flavour-mixing pair; the old one had 560.

## Grouped four-quark virtuals: loop flavours and identical-particle factor (2026-12-21)

**Symptom.** With the K15 fix, the grouped EE+2j output (`p p > e+ e- j j [QCD]`, p with four light flavours) failed the pole check in its four-quark directories: `P0_QQ_QQemep` 8/20, `P0_QQx_QQxemep` 4/28, `P0_QxQ_QQxemep` 4/28, `P0_QxQx_QxQxemep` 8/20. Every failing point was in a flavour class with two quark flavours (classes 2, 3, 4, 6, 7 and 9 of `P0_QQ_QQemep`), and the MadFKS/OLP ratios were scattered (double pole 1.56 to 3.85, some negative). Same-flavour classes and all other directories passed. Processes without a four-quark Born (DY, DY+j, tt̄, tt̄+j) are not affected.

The Born, the FKS pairs (K15) and the loop-group masks were right. The grouped MadLoop virtual of such a row was wrong. On one phase-space point of standalone `p p > j j [virt=QCD]` (p = g u d u~ d~), the grouped row d u > d u gave a finite part of 5.43346 and a double pole of −0.90963, where ungrouped u d > u d (momenta swapped) gives 11.85583 and −2.004125. The Born matched (20.00893). The row u u > u u matched exactly.

**Cause: three defects of the grouped virtual.**

1. *Loop amplitudes skipped the flavour check.* `HelasAmplitude.propagate_flavor_tag` accepts any amplitude with `interaction_id` 0 or −1, which is every `LoopHelasAmplitude`. Only the tree parts of a loop diagram were checked. A box whose external quarks all attach to the loop was therefore kept for a row whose loop quark would have to change flavour: grouped d u > d u kept 12 loop diagrams, against 10 for ungrouped u d > u d (the two extra boxes join legs 2 and 3, and legs 4 and 1). For the same reason the virtual flavour tables held every flavour product rather than the physical rows: 16 rows for q q~ > w+ w- and q q~ > t t~ (4 physical), 16 for g q > z q (4), 225 for grouped q q > q q with p = g u d (15). The extra rows were never evaluated.
2. *A loop group was reduced only for the rows of its first loop.* Loops with the same denominators share one reduction call, and that call was guarded with the mask of the group's reference loop only. Once 1 is fixed, a crossed box dropped for d u > d u is the reference of a group that also holds a box d u > d u keeps, so that box was lost.
3. *Identical-particle factor.* `loop_matrix.f` divides the loop parts by `IDEN` of the representative row: u u > u u has two identical final quarks. The Born (`SMATRIXHEL_SPLITORDERS`) corrects this per row with `BROKEN_SYM(FLAVOR)`, but the loop parts did not. Their interference was half its value for every row with two quark flavours (EE+2j: `IDEN` 72 instead of 36).

**Fix.**
1. `LoopHelasAmplitude.propagate_flavor_tag` (`loop/loop_helas_objects.py`) follows the loop wavefunctions from the L-cut start to the last one, for each candidate flavour of the start. It keeps the amplitude only if the flavour flows around the loop and closes. A closed loop whose flavour is summed (a `FlavorTagError`) is kept, as before.
2. `FortranUFOHelasCallWriterOptimized.get_loop_group_reduction_call` (`iolibs/helas_call_writers.py`) guards a group's reduction with the union of its loops' masks. Since K49 it is `get_loop_group_reduction_calls`: one call for each set of rows whose loops take their external momenta from the same wavefunctions.
3. `set_virtual_flavor_replace_dict_entries` (`loop/loop_exporters.py`) writes `*DBLE(<prefix>BROKEN_SYM(FLAVOR))` after `/DBLE(IDEN)` in both `loop_matrix_standalone.inc` templates, but only when the virtual has more than one row. Ungrouped outputs are unchanged byte for byte.

Not covered: `COMPUTE_INTER_JAMP` in `loop_optimized/compute_color_flows.inc` (the loop-induced density matrix) still divides by the representative `IDEN`.

**Checks.**
- Standalone `p p > j j [virt=QCD]`, same point: grouped d u > d u now equals ungrouped u d > u d in the Born, the finite part and both poles, to all printed digits (20.00893, 11.85583, −3.240721, −2.004125). It keeps 10 loop diagrams. u u > u u is unchanged, and the ungrouped generated Fortran is identical to that of the unfixed tree.
- Grouped `q q > e+ e- q q [QCD]` with q = u c d s, the `P0_QQ_QQemep` directory of EE+2j: the pole check passes 20/20, two points in each of the 10 flavour classes (8/20 before).
- `GroupedLoopFlavorTest` (`tests/unit_tests/loop/test_loop_helas_objects.py`), on grouped and ungrouped `q q > q q [virt=QCD]` with q = u d:
  - each grouped row keeps the loop-diagram count of its ungrouped process, and the table holds only the physical rows;
  - every loop-group reduction is guarded with the union of its loops' masks, and at least one group mixes masks;
  - the `BROKEN_SYM` correction is written for the grouped virtual and not for the ungrouped ones.
  The first test fails with fix 1 bypassed, the second with fix 1 or fix 2 bypassed.
- The WW and tt̄ oracle tests in `tests/acceptance_tests/test_cmd_madloop.py` pinned row numbers 1, 6, 11 and 16 of the 16-row table. They now name the rows by flavour vector, as the Z+j and QED oracles already do, and the WW test expects `NVIRTUAL_FLAVORS=4`.
- `test_write_fks_info_uses_physical_flavor_classes` (`tests/unit_tests/iolibs/test_export_fks.py`) expected `MAX_VIRTUAL_FLAVOR_INDEX=16` for p p > w+ w-; it is now 4.
- The six grouped-virtual oracles of `test_cmd_madloop.py` pass on nic6 (Z+j, WW, tt̄, DY QED, DY QED without internal s, loop-induced g g > z z). The g g > z z oracle writes its work directory under `/scratch`, which is not writable on nic6; it was run with that directory redirected.
- Unit-test directories on nic6: core 389 tests OK. Loop (538), fks (455) and iolibs (627) have 5, 9 and 7 failures. All of them except the updated metadata test above also fail on the unfixed tree: they come from the nic6 environment (no git checkout, Fortran harness link errors) or are IOTest drift that predates this fix.
- IOTest drift from this fix (goldens not updated): `IOExportFKSTest/test_ppw_fksall` and `test_wprod_fksew`, the two goldens with a grouped virtual. In each grouped P directory, `fks_info.inc` and, in its V directory, `loop_matrix.f`, `loop_CT_calls_1.f`, `helas_calls_ampb_1.f` and `mp_helas_calls_ampb_1.f` differ: 10 files per test, from the smaller tables, the new masks and the `BROKEN_SYM` factor. Their other 8 differing files differ without the fix too.

**Paper-table rerun.** The grouped EE+2j cells of the K15 rerun (`logs_k`, job kEEJJ) stopped in their four-quark channels with "POLES MISCANCELLATION ... TOO MANY FAILURES, QUITTING" and give no value. Grouped tt̄+2j (job kTTJJ) has the same four-quark Borns. DY+j and tt̄+j have none and are not affected. Both double-jet rows need grouped outputs regenerated with this fix.

**K16 rerun (2026-12-22, manneback, `logs_l`).** Grouped outputs regenerated with this fix, on tree `BR` (`d6209cbd9d` with the test-input fix, K15 and K16; without K13, K17 and K18). EE+2j ran on `mb-tur101` (seeds 42–46) and tt̄+2j on `mb-tur102` (seed 42), each cell against main's Fortran in the same job.
- The pole check passes: no "POLES MISCANCELLATION" or "TOO MANY FAILURES" in any of the 24 cells.
- Every V directory of the four grouped outputs has the `BROKEN_SYM` correction (EE+2j 11 of 11, tt̄+2j 12 of 12), and `violations.py` finds 0 flavour-mixing FKS pairs (2976 and 3764 configurations).

Speed against main's Fortran (median over the seeds):

| Row | Fortran | Batches of 8 | AVX2 | AVX-512 |
|---|---|---|---|---|
| EEJJ grouped | 0.31 | 0.29 | 0.60 | 0.67 |
| TTJJ grouped | 0.65 | 0.65 | 1.13 | 1.19 |

Cross sections (pb):

| Row | main Fortran | grouped Fortran | Batches of 8 | AVX2 | AVX-512 |
|---|---|---|---|---|---|
| EEJJ, 5 seeds | 42.00 ± 0.13 | 41.08 ± 0.20 | 41.01 ± 0.20 | 40.86 ± 0.20 | 40.91 ± 0.20 |
| TTJJ, seed 42 | 180.0 ± 1.3 | 179.3 ± 1.3 | 179.9 ± 1.3 | 177.2 ± 1.3 | 179.5 ± 1.2 |

- Grouped EE+2j is 2.2–2.7 % low in every column (pulls −3.8 to −4.8). This is K17, which this build predates. tt̄+2j agrees with main within its single-seed error (pulls −1.5 to −0.05): its four-quark channels with two flavours of one merged quark are a small part of it.
- Grouped is slower than main in Fortran (0.31 and 0.65). That is the cost K13 removes, and this build predates K13 too. SIMD gains 2.0–2.3 (EE+2j) and 1.7–1.8 (tt̄+2j) over the build's own Fortran.
- So these rows confirm the K16 fix but are not the paper numbers. The four grouped jet rows are rerun on a tree with K13, K17 and K18 (the K13 cost check).

## qb qb at NLO: not infrared safe (2026-12-22)

`qb qb > e+ e- qb qb [QCD]` with qb = d~ s~ was the small four-quark test of K17 and K18. At LO it is fine: grouped 0.1841 ± 0.0001 pb, ungrouped 0.1839 ± 0.0003 pb. At NLO the two runs on nic6 (seed 4242, `req_acc_FO` 0.01, tree `debug/k17ctree` = K13 + K17 + K18) gave:

| Step | Grouped (209909) | Ungrouped (210088) |
|---|---|---|
| Grid | 0.820 ± 0.030 pb | 0.891 ± 0.030 pb |
| Refining step 1 | 1.637 ± 0.035 pb | 2.063 ± 0.20 pb |
| Refining step 2 | stopped | 2.021 ± 0.050 pb |

The 19 % gap is not a grouping bug. The NLO of this process is not defined, so no comparison is possible.

**The FKS tables agree.** The grouped directory has 17 FKS configurations, the ungrouped `P0_dxdx` and `P0_dxsx` have 5 and 6. Counted with their rows, both sides have the same 22 physical sectors, one for one, with:
- the same FKS pairs;
- the same FKS factors and identical-particle factors (`FKS_FAC_I/J`, `FKS_IDEN_BORN/REAL`);
- the same partner lists (`FKS_J_FROM_I`);
- the same PDF flavour pairs and Born rows.

The real matrix elements of the grouped directory select the right flavour row, with its own `IDEN` (`FLAV_TABLE`, `IDEN_FLAVOR` in `matrix_2.f`). The g-initiated sectors are an example:

| Real | Pair | Ungrouped | Grouped (`REAL_FLAVOR_INDEX`, Born row) |
|---|---|---|---|
| g d~ > d~ d~ d, g s~ > s~ s~ s | (7,1) | `P0_dxdx` 4 | 12 (1; d~ d~ and s~ s~) |
| g d~ > s~ d~ s | (7,1) | `P0_dxsx` 5, second row | 13 (2; s~ d~ > d~ s~) |
| g s~ > d~ s~ d | (7,1) | `P0_dxsx` 5, first row | 14 (4; d~ s~ > d~ s~) |

**Why it is not infrared safe.** The process has no Born with a quark and an antiquark, or with a gluon. So the gluon-initiated reals keep singular limits that no FKS pair subtracts. Take g d~ > e+ e- d~ d~ d. Its only FKS pair, in both outputs, is (7,1): the final d collinear to the gluon, with the Born d~ d~ > d~ d~. With a single pair, the S function is 1 everywhere. The real is also singular in two limits that no pair covers:
- a final d~ collinear to the gluon (the Born would be d d~ > d~ d);
- a final d~ collinear to the d (the Born would be g d~ > d~ g).

Both limits pass the cuts. In the first, the other two partons are the two jets. In the second, anti-kT with R = 0.4 merges the d~ and the d into one jet. So the real integral diverges logarithmically. The generation log has aMC@NLO's warning that multiparticle NLO processes may be incomplete. The symptoms match:
- NLO/LO is about 11;
- single grid iterations have errors up to 93 %;
- each MINT step asks for ten times more points (51 M per job in step 2).

The two outputs sample the divergent region with different channels and grids, so their totals cannot agree. Both jobs were cancelled. The NLO check of K17 is the EE+2j rebuild, which is infrared safe. K18 held: the grouped run ran about ten hours with the COLLIER cache on (grid, step 1 and six hours of step 2), with no crash and no cache warning.

**A rule for these tests.** A grouped-against-ungrouped NLO comparison needs a process whose Born set is closed under QCD splittings. That means `p p` or `j j` with the full multiparticles, not one flavour family on one side.

**The fixed-order timer missed the real matrix element.** The fixed-order driver evaluates the real matrix element with `smatrix_real_amp_frame` outside any timed routine (two call sites since `a88167048c` on main, a third from the Phase 3b prefetch). Its time went to `Weights_and_bookkeeping`, which was 81–89 % of the grid-step time of each qb qb output, grouped or not. `perf` on the running jobs put that time in the real HELAS calls and `matrix_N`. The three calls in `driver_mintFO.f` now enter and leave the real category. Test on nic6, grid step of channel G2 with 2 × 20 000 points, stock against patched binary:

| | Real | Weights_and_bookkeeping | Born | Virtual | Total |
|---|---|---|---|---|---|
| stock | 0.02 s | 14.49 s | 8.05 s | 9.18 s | 34.3 s |
| patched | 14.25 s | 0.39 s | 8.04 s | 9.08 s | 34.4 s |

The results are identical to every digit.

**Cost per point, a hint only.** In the grid step, the grouped directory took 555 µs per point. The two ungrouped directories took 88 and 45 µs per point, 133 µs together. A grouped point covers what one point of each ungrouped directory covers, plus the s~ d~ > d~ s~ Born row, which is its own class in the grouped output but a copy of d~ s~ > d~ s~ in the ungrouped one. Per point, the grouped Born cost 10 times more and the reals 4.5 times more; the virtual, phase space, cuts and PDFs cost no more. But MC_integer picks FKS sectors by their weight, and in a divergent integrand the two outputs spend their points on different sectors. So these figures are not a benchmark. The K13 cost check on the infrared-safe jet rows measures it, now with the real category timed.

**Not related: `test_fxfx_fixed_order` failed** (repaired 2026-12-24, and in CI again). It failed on this branch and on main: its fixture does not provide `genps.inc` or `born_nhel.inc`, which `sigint` has included since PR #527.

## K1: shared loop-wavefunction prefixes and guarded updates (2026-12-22)

**What was wrong.** Phase 3d's step 0 found it (plan row K1). In a grouped virtual, a loop amplitude whose L-cut is a merged fermion assigns the flavour of its closing fermion to `LOOP_FLAVOR(cut)`, its seed, and rebuilds its chain of loop wavefunctions from the cut. Phase 2 removed the dead first build of a diagram, but every diagram still rebuilt its whole chain, including the prefixes that earlier diagrams had left in place. The update call of a guarded loop wavefunction ran unguarded, for every row, on whatever `COEFS` the last vertex had left. And the DP and MP terminal checks assume one unguarded write per slot. Grouped virtuals break that assumption, so many of them kept the dense updaters (table below).

**The fix** touches `madgraph/iolibs/helas_call_writers.py`, `madgraph/loop/dp_terminal_proof.py` and `madgraph/loop/loop_exporters.py`:
- `LoopWavefunctionState` follows what the coefficient batches leave in `WL` and `LOOP_FLAVOR`. Both are COMMON arrays, so a slot keeps its value across diagrams and batch files. For each slot it records the context of its last write:
  - the row only;
  - the row and the seed of one cut;
  - unknown.

  A seeded chain re-emits a loop wavefunction only where its seed needs another value. Where only the flavour differs, it re-emits only the `LOOP_FLAVOR` assignment. It assigns the seed only when an emitted line reads it. A call that is not of the form "assignment, vertex, update", or that reads another slot than its loop mother's, is redone every time.
- `get_wavefunction_call` puts the flavour guard on both statements of a loop wavefunction, the vertex and its update.
- The generator raises if a loop wavefunction or a closing runs for rows where what it reads is not computed (`_flavor_rows_within`). Nothing enforced this before.
- `split_flavor_guard` recognises a flavour guard: an `IF (...)` followed by a `CALL`, whose condition names only the row index, the row masks and the bit intrinsics. The DP proposal, the DP proof, the MC@NLO terminal check, the MP check and the MP factorisation now read the call behind such a guard. The IEEE flag capture stays unguarded, and the proof requires it right before each private call.
- A full (dense) producer may now write a slot again, with the same shape and loop mother: a seeded chain computes that slot again for another cut flavour. A private (diagonal) producer must still be the only writer of its slot.

**Effect on the generated code.** The counts below are writes of a loop wavefunction; the DP and MP batches have the same. "Repeated" counts the writes beyond the first of a slot. The terminal columns give the calls of the diagonal updaters, before → after. The standalone outputs use `define q = u d`, `define q~ = u~ d~` and `loop_sm`.

| Output | Writes | Repeated | `DP_TERMINAL_WL` | MP `TERMINAL_WL` |
|---|---|---|---|---|
| standalone `q q > q q [virt=QCD]` | 56 → 49 | 7 → 0 | 0 → 19 | 0 → 22 |
| standalone `q q~ > t t~ g [virt=QCD]` | 229 → 206 | 23 → 0 | 0 → 71 | 0 → 114 |
| standalone `q q > e+ e- q q [virt=QCD]` | 576 → 413 | 163 → 0 | 0 → 182 | 0 → 264 |
| standalone `z > q q~ [virt=QCD]` | 3 → 3 | 0 → 0 | 1 → 1 | 1 → 1 |
| standalone `z > q q~ g [virt=QCD]` | 58 → 56 | 6 → 4 | 0 → 15 | 0 → 19 |
| MC@NLO `p p > t t~ j [QCD]`, 7 V dirs | 2268 → 2116 | 152 → 0 | 713 → 713 | 585 → 1269 |
| MC@NLO `q q > e+ e- q q [QCD]`, 1 V dir | 594 → 411 | 183 → 0 | 0 → 182 | 0 → 264 |

`p p > w+ [QCD]` changes by one line in each of its DP and MP batches: the unused seed. The four writes that `z > q q~ g` still repeats redo its Z vertex and the loop gluon built from it, once for each of two seeds: `W(5)%FLV_INDEX` and then `W(2)%FLV_INDEX`, `W(6)%FLV_INDEX` and then `W(3)%FLV_INDEX`. But `W(5)` is quark 2 after it emits the gluon, and `FFV1_1` copies the flavour of its fermion (`F1 % FLV_INDEX = F2 % FLV_INDEX`). So each pair is equal at run time. The writer compares seeds by their text and cannot see that. This costs speed only, here 4 of 56 writes. A seed key that follows the flavour of a tree wavefunction back to its external leg would remove such rebuilds; it would matter most in electroweak virtuals, where flavour-dependent vertices are often next to the cut.

**Which seeds matter.** A seed changes a result only if a vertex with a flavour-dependent coupling sees it, directly or through the `LOOP_FLAVOR` assignments that copy it along the loop. Thirteen grouped processes were checked: the five above, `e+ e- > q q~`, `e+ e- > q q~ g`, `q q~ > z`, `q q~ > z g` and `q g > q z` in standalone, and the three MC@NLO ones. Only in `z > q q~` and `z > q q~ g` does such a vertex see the seed: there the Z vertex is the first vertex from the cut. In the other eleven its value does not matter. The old writer still assigned it before every seeded chain: 78 times in `q q > e+ e- q q`, 104 times in MC@NLO `p p > t t~ j`. The new one assigns it only where an emitted line reads it, even if only to copy it. That leaves 0 and 6 assignments: in tt̄+j, the first full build of a chain in each of the six quark directories copies the seed into its own flavour, and only gluon vertices follow.

**Pointwise check against the code before the fix.** A driver replaces `check_sa.f`. It evaluates 6 RAMBO points (√s = 1 TeV, also in the Z decays, whose Z is at rest and off its mass shell: a pointwise comparison does not need physical kinematics) for every flavour row, through `SLOOPMATRIX_THRES_FLAVOR`. It runs them twice: rows interleaved point by point, then row by row. It compares the Born, the finite part and the two poles, once with the default MadLoop parameters (DP) and once with `CTModeRun=4` (QP):

| Process | Rows | DP, largest relative difference | QP |
|---|---|---|---|
| `q q > q q` | 3 | 1.2e-15 | identical |
| `q q~ > t t~ g` | 2 | 2.4e-14 | identical |
| `q q > e+ e- q q` | 3 | 3.9e-12 | identical |
| `z > q q~` | 2 | identical | identical |
| `z > q q~ g` | 2 | 2.1e-14 | identical |

The DP differences come from the diagonal updater, which now runs where the dense one ran before. With `loop_optimized_tensor_ops False`, `q q~ > t t~ g` and `q q > e+ e- q q` are bit-identical to the old code. Each side's DP error against its own QP is of the same size: 1.7e-12 before and 3.6e-12 after, on the finite part of `q q > e+ e- q q`. The two row orders give identical results, so no value leaks from one row to the next.

**MC@NLO check.** MC@NLO `q q > e+ e- q q [QCD]` gains the most terminal updaters (0 → 182 DP, 0 → 264 MP) and accepts them through `dp_terminal_selection_is_terminal`, not the rendered proof. Copies of its output before and after the fix were compiled with `compile FO` (built-in PDFs `nn23nlo`, `iseed` 4242). `check_poles` evaluates the virtual through `binothlha_amp_frame`, as the integration does. It passes 20 of 20 points on both sides, with the same points and Borns, covering all four Born flavour classes. `BinothLHA.f` prints the finite part only without split orders (`iamp.eq.0`); with that condition lifted in the two copies, before and after agree within 2.1e-12 on the finite part, 2.6e-12 on the single pole and 1.1e-14 on the double pole. No integration has run with the fix yet: the K13 rerun on manneback predates it.

**Tests.**
- `test_seeded_chain_redoes_only_what_its_seed_changes` and `test_update_carries_the_guard_of_its_vertex`, in `iolibs/test_helas_call_writers.py`.
- `FlavorGuardTest`, `test_guarded_producer_keeps_its_guard_after_an_unguarded_capture` and `test_terminal_check_reads_through_flavor_guards`, in `loop/test_dp_terminal_export.py`.
- `test_flavor_guards_and_repeated_full_producers`, for the MP check (`loop/test_terminal_wavefunctions.py`) and the DP proof (`loop/test_dp_terminal_wavefunctions.py`).
- `test_guarded_vertex_and_update_keep_their_guard`, in `loop/test_factorized_wl_export.py`.
- `test_unknown_duplicate_and_later_wavefunction_consumers` now repeats a producer with another loop mother: an identical repeat is accepted.
- Unit-test directories on this Mac:
  - loop, 545 tests: the 7 failures and 36 errors of the tree before the fix, minus the updated test. They are the TIRust benchmark harness, the NinjaRS install prompt, the DP source-manifest check and two TIRust integrity and reuse tests.
  - iolibs, 628 tests: the six `IOExportFKSTest` IOTests (golden drift, below) and `test_DensityMatrixObservables22`, which needs scipy.
  - fks, 483 tests: 5 failures and 1 error. The two `IOExportEWSudTest` IOTests, `test_frame_wrappers_scope_the_helicity_basis_even_at_rest` and `test_native_rewrite_preserves_the_finite_orders` also fail on the tree before the fix. `test_counterevent_and_real_scales` fails on main (see the qb qb section). `TestTaggedPhotonStatistics` needs `loop_qcd_qed_sm`, which is not installed.

**IOTest drift (goldens not updated).** `-U` ran in two scratch archives of the tree before the fix (`73589f2659`), one with the three files of the fix copied in, on `IOExportFKSTest` and `IOExportEWSudTest`. Their outputs were compared with the IOTests' own line filter. The fix changes 8 files, the coefficient files that already drift since Phase 2: `coef_construction_1.f` and `mp_coef_construction_1.f` in the two V directories of `IOExportFKSTest/test_ppw_fksall` and of `test_wprod_fksew`. In `test_ppw_fksall` each loses its unused seed. In the electroweak virtual of `test_wprod_fksew`:
- the unused seeds go;
- the updates of loop wavefunctions that no active row uses take their vertex's `IF (.FALSE.)` guard; they used to run on stale `COEFS`;
- the DP and MP batches get their terminal updaters.

No other IOTest changes: the loop IOTests pass with the fix, and `IOExportEWSudTest` is unchanged.

**IOTest drift of the branch.** `-U` also ran on `origin/main` (`744a4a8858`), in a third scratch archive. Main matches its committed goldens in both groups, so all of the drift below comes from this branch. Before the fix it was 511 files; the fix changes 8 of them and adds none. Counted with the IOTests' line filter:

| IOTest | Files | Kinds |
|---|---|---|
| `IOExportEWSudTest/test_pptt_ewsudakovSA` | 11 | `fks_info.inc` |
| `IOExportEWSudTest/test_ppzz_ewsudakov` | 30 | `fks_info.inc`, `real_me_chooser.f`, `mc_native_context.f90` |
| `IOExportFKSTest/test_pptt_fks_loonly` | 12 | `real_me_chooser.f`, `mc_native_context.f90`, `parton_lum_0.f`, `fks_info.inc` |
| `IOExportFKSTest/test_pptt_fksreal` | 95 | per-configuration files (`born.f`, `born_hel.f`, `b_sf_*.f`, `parton_lum_*.f`, `genps.inc`, `fks_symmetry.inc`, `nFKSconfigs.inc`, ...), `real_me_chooser.f`, `native_real_me_chooser.f`, `mc_native_context.f90`, `fks_info.inc` |
| `IOExportFKSTest/test_pptt_fksrealew` | 165 | the same |
| `IOExportFKSTest/test_tdecay_fksreal` | 24 | the same |
| `IOExportFKSTest/test_ppw_fksall` | 54 | the same, plus the grouped virtual: `loop_matrix.f`, `loop_CT_calls_1.f`, `helas_calls_ampb_1.f`, `mp_helas_calls_ampb_1.f`, the two coefficient files, `global_specs.inc` |
| `IOExportFKSTest/test_wprod_fksew` | 54 | the same as `test_ppw_fksall` |
| shared references (`_shared`) | 66 | copies used by several of the tests above |

`IOTestFDGauge/FDgauge_madmatrix` (`src/HelAmps_sm.h`, Phase 3) was not regenerated here. Each commit's message names its share, with two gaps:
- K13 also shrinks the per-configuration files of `test_pptt_fksreal` and `test_tdecay_fksreal`. In `P0_QQx_ttx` of `test_pptt_fksreal`, `born.f` drops from 24 to 6 FKS configurations.
- K18 adds `MAXCOLLIERSLOTS` to the `global_specs.inc` of the two grouped virtuals (1 in `test_ppw_fksall`, 6 in `test_wprod_fksew`); its message says that no golden holds the changed files.

**Adversarial review.** Six agents reviewed the writer and the two terminal checks. They replayed every `CREATE_LOOP_COEFS` read per row, DP and MP, before and after the fix, in 13 processes besides those above: z > q q~ g g, q g > q z, q g > q a, w+ > q q~ g with CKM, and EW virtuals with b. They found no read that changes and no stale read. Mutation testing of the three changed files found paths that no test reached. Each now has a test that fails on the mutant:

| Mutant | What it breaks | Test |
|---|---|---|
| a rebuilt diagram records its own wavefunctions without emitting them | `z > q q~ g` reads 8 never-computed `WL` slots: a wrong virtual | `LoopCutFlavorTest.test_every_loop_wavefunction_read_is_emitted_first` |
| the rebuild of a diagram uses the call without its terminal replacement | loses every MP terminal updater of `z > q q~ g` | the same |
| terminal selection keeps the guard on the line it compares | no MP terminal updater in a grouped virtual with a guard (0 of 22 in `q q > q q`) | `GuardedCoefficientConstructionTest.test_guarded_terminal_keeps_its_guard` |
| the IEEE capture is matched on the guarded line, or never added | `mp_coef_construction_1.f` of MC@NLO `q q > e+ e- q q` uses an undeclared `WL_ENTRY_INEXACT` (no compile); in mixed output a guarded call reads an earlier call's flag | `FactorizedWavefunctionExportTest.test_each_private_call_gets_its_own_capture` |
| either row check silenced, or not run on a diagram's own wavefunctions or on its rebuilt chain | nothing today; a later mask change could read stale rows | `GuardedCoefficientConstructionTest.test_rows_outside_the_writer_are_refused` |

To make the capture testable it moved, unchanged, into `LoopProcessOptimizedExporterFortranSA.capture_mp_terminal_entry`. The move changes no generated byte: the `IOExportFKSTest` and `IOExportEWSudTest` goldens regenerated in scratch are identical, and so are the `SubProcesses` of standalone `q q > q q`, `q q > e+ e- q q` and `z > q q~ g` and of MC@NLO `q q > e+ e- q q`. One mutant survives on purpose: a diagram's own construction not recorded. It only makes later rebuilds redo work, and it changed no line of the five outputs the review generated. The comment in `dp_terminal_proof._proof` that said a reader's rows lie within its writer's now says the proof does not check this, and does not need to: the writer guarantees it.

## K19: a top loop in a grouped EW virtual copies a stale cut flavour (2026-12-22, fixed)

Found by the K1 review. It predates K1: the code before and after K1 gives the same numbers for every row and row order.

**Shape.** The loop diagram's cut is a particle that is not merged (the top), and its first vertex has no external fermion (an external Z, or a gluon). `_loop_flavor_mother` then falls back to the cut, so the first setup copies the cut's slot: `LOOP_FLAVOR(16)=LOOP_FLAVOR(0)`. `_open_loop_flavor_seed` seeds only a merged cut, so `LOOP_FLAVOR(0)` still holds the last merged-cut seed of an earlier diagram. In `z > q q~ [virt=QED]` (`loop_qcd_qed_sm`, q = u d b) that seed is `GET_FLV_PARTNER(FLV_7,W(3)%FLV_INDEX,.FALSE.)`, which is 0 for the b row: FLV_7 has partners only for indices 1 and 3. The next vertex reads `GET_FLV_COUPLING_VALUE(FLV_6,LOOP_FLAVOR(16),GET_FLV_PARTNER(FLV_6,LOOP_FLAVOR(16),.FALSE.))`, and FLV_6 defines only index 1, the top. The coupling is 0, so the b row loses the top-W triangle (diagram 8) and the top-Goldstone diagram (13), which reuses `LOOP_FLAVOR(16)`.

**Numbers** (one point, `ML5_0_SLOOPMATRIX_THRES_FLAVOR`, rows 1 2 3 3 1 3):

| | Born | Finite | Single pole |
|---|---|---|---|
| grouped, b row | 1752.588829655723 | −87.08647661465341 | −2.937251094594920 |
| ungrouped `z > b b~` | 1752.588829655723 | −99.30530938509321 | −3.023856071779582 |
| grouped, b row, the copy set to `=1` by hand (DP and MP) | | −99.30530938509321 | −3.023856071779582 |

The d row agrees with ungrouped `z > d d~` (−70.0524642282568 against −70.05246422825674). `g q > q z [virt=QED]` with q = d b has the same shape in diagram 42 (`LOOP_FLAVOR(99)=LOOP_FLAVOR(0)` after a seed from the incoming quark).

**Why no test saw it.** The grouped QED oracles (`test_grouped_nlo_qed_virtual_values_all_physical_rows`) use `loop_qcd_qed_sm_Gmu_4FS` with p = d u s c: no b, so no top-W loop.

Reproduction kit: `~/Documents/mg7_k1_pointwise/k19` (process cards, the drivers `drv_grouped.f` and `drv_ref.f`, expected numbers, the hand patch).

**The non-optimized output did not build at all.** With `loop_optimized_output False` the same process stops at output: "Cannot resolve the default-loop flavor for merged coupling FLV_6", because `_resolve_nonoptimized_loop_couplings` has no flavour for the top cut.

### Fix (2026-12-22)

A non-merged spin-1/2 cut has flavour index 1 in every flavour coupling: `FLV_Coupling.get_partner_indices` gives the unmerged partner of a merged fermion index 1. `_loop_cut_flavor` (helas_call_writers.py) returns `'1'` for such a cut, and None for a merged cut, a cut of another spin, or a model without merged particles.

- Optimized output: `_loop_flavor_source` writes that index in place of the copy, so the setup is `LOOP_FLAVOR(16)=1`. `LoopWavefunctionState` sees a setup that reads no slot, so it records the ROW context, not a seed.
- Non-optimized output: `_resolve_nonoptimized_loop_couplings` seeds the cut with it when `_open_loop_flavor_seed` gives none.
- Ungrouped models keep `=LOOP_FLAVOR(0)` (goldens such as `short_ML_SMQCD_optimized/gg_ttx` and `TIR_output` have it), so their output is unchanged.
- New guard, `_check_loop_cut_flavor_is_set`, in both writers: a merged cut that no closing segment seeds, and whose flavour reaches an FLV coupling or a forbidden-flavour condition along the loop chain, now stops the output with MadGraph5Error. Before, the optimized output read a stale slot, and the non-optimized one dropped the forbidden-flavour condition without a word. Closed merged rings are expanded to physical flavour cycles before export (`expand_merged_fermion_loops`), and a loop with a boson propagator has an external fermion at its entry vertex, so no process seen so far reaches the guard.

**Numbers after the fix** (same point and driver, rows 1 2 3 3 1 3; MP = `CTModeRun` 4):

| | Finite | Single pole |
|---|---|---|
| grouped optimized, b row, DP | −99.30530938509321 | −3.023856071779582 |
| ungrouped `z > b b~`, DP | −99.30530938509321 | −3.023856071779582 |
| grouped optimized, b row, MP | −99.30530938513509 | −3.023856071779778 |
| ungrouped `z > b b~`, MP | −99.30530938513478 | −3.023856071779803 |
| grouped non-optimized, b row, DP | −99.30530938513172 | −3.023856071779663 |

The d row stays −70.05246422825681 (ungrouped −70.05246422825674), and the u row agrees with ungrouped `z > u u~` to 3e-15. Row order makes no difference.

`g q > q z [virt=QED]`, q = d b, four RAMBO points, every row against ungrouped `g d > d z` and `g b > b z`: finite within 6e-15, single pole within 1.3e-13. Putting the old copy back by hand in diagram 42 (`LOOP_FLAVOR(99)=LOOP_FLAVOR(0)`) moves the b row by 8 to 20 % and leaves the d row bit-identical.

**Regression checks.**

- Grouped QCD outputs regenerated with the fix (SA `q q > q q`, `q q~ > t t~ g`, `q q > e+ e- q q`, `z > q q~`, `z > q q~ g`; FKS `p p > w+`, `q q > e+ e- q q`, `p p > t t~ j`) differ from the K1 outputs only in `LOOP_FLAVOR(n)=LOOP_FLAVOR(0)` → `=1` lines (204 lines in tt~j). The five standalone ones give bit-identical values, DP and MP, with the same return codes: these copies were rings or top cuts with flavour-blind couplings.
- IOTest goldens regenerated in a scratch copy: the only change against the K1 regeneration is in IOExportFKSTest `test_wprod_fksew`, the coef_construction and mp_coef_construction files of `V0_QQx_NLx` and `V0_QxQ_NLx`, three lines each, `LOOP_FLAVOR(n)=LOOP_FLAVOR(0)` → `=1` for top-cut diagrams. That test already drifted since Phase 2. The loop IOTests and EWSud are unchanged.
- New tests: `LoopCutFlavorTest.test_cut_outside_the_merged_particles_has_flavor_index_one`, `test_unseeded_merged_cut_flavor_is_never_read` (iolibs unit tests), and the acceptance oracle `test_grouped_ew_virtual_top_loop_matches_ungrouped` (test_cmd_madloop.py: grouped `z > q q~ [virt=QED]` with q = u d b, optimized and non-optimized, every row in double and then quadruple precision (CTModeRun 4) against ungrouped; about 2 minutes). On the code before the fix the acceptance test fails (optimized b row −87.0865 against −99.3053). The unit tests fail when either half of the fix, the guard in either writer, or the `abs()` of either PDG test is removed. The mocks use negative cut PDG codes (−6, −81), as MadLoop's cuts have.

**Review (2026-12-22, 3 reviewers + 3 verifiers).** No defect in the fix. Points raised:

- The default writer had no counterpart of the guard: adopted (above), with a unit test that fails without it.
- Test strength, adopted: negative cut PDG codes in the mocks (with positive ones, dropping `abs()` from the guard went unseen); a quadruple-precision pass in the acceptance test; a failed `output` now shows its own error, not a later `make` failure; the "top loops are visible" check is tolerance-scaled; the grouped generation sets `apply_flavor_grouping` and checks that FA_TABLE exists.
- `test_wprod_fksew` golden drift (12 lines in 4 files): expected, listed above, goldens not touched. Under test_manager that IOTest already failed on an unrelated `real_me_chooser.f` line (`SMATRIX1_AMP` against `SMATRIX2_AMP`).
- **Open, older than K19, hypothetical:** when one coupling joins an unmerged fermion to *several* merged flavours with the merged leg first, `GET_FLV_PARTNER(FLV,1,.TRUE.)` reads `PARTNER2(1)`, which holds only the last flavour. A loop through it then uses that flavour's coupling on every row. Tree level refuses this with AmbiguousFlavorError; loops do not (`LoopHelasAmplitude.propagate_flavor_tag` catches the FlavorTagError and marks the diagram valid for all rows). The top is safe: `get_get_merge_key` gives t-d, t-s and t-b separate interactions, so each table has one entry. A vector-like quark (PDG code outside 1-16) mixing into d and s would share one interaction and show it, for example single-T production at NLO QCD in a grouped VLQ model. The fix would be a refusal like the new guard, raised when an index carried from an unmerged fermion meets a table with several entries for that side.

**Phase 3d.** The C++ loop numerator (`madmatrix/loop_numerator.py`) follows the same rule since 3d was merged into this branch (2026-12-23): `unmerged_cut_flavour` gives an unmerged spin-1/2 cut the first flavour of every coupling, which is 0 in the C++ tables (they count from 0). Before, it refused the K19 shape ("reads the flavour of a cut that no loop amplitude sets"), so it never gave a wrong number. A merged cut that nothing seeds is still refused. Checks: `dev/notes/nlo_madmatrix_virtual_phase3d.md`, "Merged with K19".

## Grouped MC@NLO cost: where the factor of 2 goes (2026-12-22)

The K13 cost check (manneback, `logs_m`, tree `c15f9b2768` with the fixed-order timer fix) measured grouped MC@NLO in Fortran at 0.48 (DY+j), 0.41 (EE+2j) and 0.84 (tt̄+j) of main's Fortran speed, with cross sections in agreement. K13 left the same number of FKS sectors summed per point as main, so the loss had another cause. The numbers below come from the per-channel logs of those runs (`alllogs_{0,1,2}.html.gz`: the sampled category times, the integration points and MadLoop's call count of every channel, summed over the three MINT steps). The tree predates K1, which changes only the virtual; the Born and real code is the same at `c8aea2467d`.

**Per category** (CPU seconds of the whole run, median over seeds; µs per integration point):

| Category | DY+j main | DY+j grouped | per point main → grouped | EE+2j main | EE+2j grouped | per point main → grouped |
|---|---|---|---|---|---|---|
| Born matrix elements | 79.6 | 453.4 | 20.0 → 214.0 (×10.7) | 8893 | 60748 | 90.8 → 1754.9 (×19.3) |
| Real matrix elements | 207.1 | 597.2 | 51.0 → 285.5 (×5.6) | 43477 | 97845 | 444.1 → 2826.5 (×6.4) |
| Virtual matrix elements | 11.8 | 6.8 | 2.9 → 3.3 | 4533 | 1736 | 46.3 → 50.1 |
| PDFs and luminosity | 12.6 | 7.7 | 3.1 → 3.8 | 475 | 196 | 4.9 → 5.7 |
| Phase space | 75.4 | 41.2 | 18.7 → 19.5 | 3600 | 1389 | 36.8 → 40.1 |
| Weights and bookkeeping | 105.0 | 56.7 | 26.0 → 25.5 | 5924 | 1823 | 60.5 → 52.7 |
| Total | 602.1 | 1235.7 | 149.4 → 592.3 (×4.0) | 74405 | 166613 | 760.0 → 4813.0 (×6.3) |

DY+j: five seeds, one pinned core each on mb-tur121. EE+2j: seeds 42 and 43, 64 cores of mb-tur102. The other categories (subtraction terms, clustering, cuts, scales) cost the same per point in both outputs. Per point, the Born and the real are 95–100 % of the extra cost in every seed of both rows.

**Structure and counts** (seed 42):

| | DY+j main | DY+j grouped | EE+2j main | EE+2j grouped |
|---|---|---|---|---|
| P directories | 12 | 6 | 46 | 11 |
| FKS configurations | 232 | 264 | 1240 | 1524 |
| Physical rows (`leshouche_info.dat`) | 760 | 840 | 3248 | 3456 |
| Rows per configuration | 3.3 | 3.2 | 2.6 | 2.3 |
| Born classes per directory | 1 | 2 | 1 | 2 or 10 |
| S sectors summed per point (`FKSExplicitSum`) | 9.29 | 9.35 | 7.97 | 8.99 |
| Integration channels | 48 | 24 | 544 | 176 |
| Integration points | 4.04 M | 2.25 M | 99.5 M | 34.4 M |
| Virtual calls | 59.8 k | 30.2 k | 1.86 M | 0.45 M |
| Virtual, µs per call | 186 | 209 | 2380 | 3710 |

So grouped runs half (DY+j) or a third (EE+2j) of the points of main, at 4 to 6 times the cost per point. Every channel integrates about as many points as a main channel, and grouped has fewer channels.

Grouped also has more FKS configurations and physical rows than main. In DY+j, `P0_gQ_Qemep` has 12 configurations whose i is a gluon and whose j is incoming, against 2 + 2 in `P0_gu_uemep` and `P0_gd_demep`; those with a quark as i double, as expected (34 = 2 × 17). The extra configurations are not in the explicit-sum lists, so the S sectors summed per point are equal, and the prototype below shows that they cost nothing measurable per point. They are bookkeeping, not integrated: see "Other checks before Phase 4a".

**The candidates.**
- *Rows per configuration in the PDF loops.* The luminosity costs 1.2 times more per point, about 1 % of a job.
- *The virtual per flavour row.* A grouped virtual call costs 1.17 (DY+j) and 1.55 (EE+2j) times main's: K16's per-row masks plus the duplicated loop work that K1 has since removed. With fewer points the grouped virtual costs less in total.
- *MINT channel counts.* Fewer channels make the grouped run shorter, not longer; the price is the integration error (below).
- *Real or Born evaluated per row instead of per class.* No: grouped sums as many S sectors per point as main.
- *The helicity filter.* Yes, together with the Born amplitude cache, for two reasons.

**Cause A: exact model-state keys.** `born_support.finalize` writes a G-scaling comparator only when `helicity_state_signature` certifies that the tree amplitudes scale homogeneously in g. `helicity_matrix_metadata` returns `homogeneous=False` on purpose for any matrix with a flavour-mapped coupling ("keep exact model-state keys until a flavour-dependent graph has an explicit homogeneity proof"). And `explicit_helas_dependencies` rejects the flavour-matrix HELAS routines (`FFV1M_*`, `FFV2_3M_*`), because they take a `TYPE(FLV_COUPLING)` argument and read `MCOUP%VAL(k)%P`. The DY+j and EE+2j grouped outputs therefore have `helicity_signature.json` mode `exact_compact_state`, against `homogeneous_G` in main. Their `born_helicity_state_equal` is exact equality of g and the dynamic couplings. With a dynamic scale nearly every request brings a new α_s, and then:
- the Born provider bumps `born_model_epoch`. That resets `GOODHEL` and `NTRY` of every sector, so the next Born call sums all helicities (32 for q q̄ → e⁺e⁻g, of which 8 are non-zero), and it flushes the provider's amplitude cache;
- each real ME (`SMATRIX*_SPLITORDERS`, rewritten by `optimize_real_helicities`) compares `HELICITY_MODEL_STATE` with `BORN_HELICITY_STATE_EQUAL` and resets its own filter and mirror table: every real call sums all helicities (64 for q q̄ → e⁺e⁻gg, 16 non-zero).

The model-state layout is the same in both outputs (g, `GC_4`, `GC_5`). Only the certificate is missing: in DY+j every flavour member of a mapped coupling has the same degree in g (0 for the Z and photon couplings of u- and d-type rows, 1 for the gluon).

**Cause B: a Born cache keyed by FKS sector.** With `physical_fks_classes`, `provider_adapter` looks up cached Born amplitudes only for the same FKS sector and context (`same_sector`, and the two `cycle` lines of the slot search). It came with the merge `87fe3d9048` ("sector-aware caches") as a conservative guard. In main, the 8 to 16 sectors of one point share the Born's HELAS evaluation at each set of momenta. In grouped each sector evaluates its own, although the amplitudes depend only on the momenta, the model state and the sector's Born flavour row (`BORN_FLAVOR_INDEX_D`).

**tt̄+j separates the two.** Its grouped Born has only gluon couplings, which are not flavour-mapped. So it is certified `homogeneous_G` and has only cause B. Same P directories, channels and points as main (45 channels, 3.65 M points); per point the real costs the same (×1.01) and the Born ×2.7 (87 → 234 µs). The Born adds 147 µs per point, against 134 µs for the whole point (medians over five seeds). Hence 0.84.

**Fixed number of events against fixed precision.** The kit's runs ask for 5000 events with `req_acc -1`. Grouped integrates fewer points, so its cross-section error is larger: the median ratio grouped/main is 1.45 (DY+j), 1.35 (EE+2j) and 1.03 (tt̄+j). At fixed precision, CPU time × σ², grouped runs at 0.21, 0.26 and 0.79 of main, against 0.47, 0.45 and 0.84 at fixed event count (CPU). The variance per point is close to main's: σ² × points is 1.14 of main's for DY+j (EE+2j has only two seeds). Once the cost per point is fixed, the event-count speed-up of DY+j and EE+2j comes mostly from integrating fewer points, so the paper table should also give the cost at fixed precision, or run at a fixed `req_acc`.

**Prototype: both causes removed by hand (measurement only).** `patch_grouped_born.py` edits the compiled grouped DY+j output of the K13 runs. The script and the job are in `/globalscratch/ucl/cp3/omatt/grpcost/harness` on manneback.
- HEL: main's G-scaling comparators (`born_helicity_state_equal`, `born_amplitude_state_equal`) go into `Source/BornSupport/mc_born_types.f90`. This is valid here: both outputs have the same dynamic state, and every member of a mapped coupling has one degree.
- FIX: HEL, plus each Born adapter as in main but keyed by the sector's Born flavour row (`BORN_FLAVOR_INDEX_D`) instead of the sector, with main's G rescaling of cached amplitudes and its guarded model installation.

Job 12412026 ran on mb-rom001 (EPYC 7452, EL8). All four cells were compiled in the job, and the eight runs (seeds 42 and 43) ran at the same time, one per physical core. Times are µs per integration point:

| Cell | Seed | Wall s | Speed against main | Points | Born | Real | Total per point | σ (pb) |
|---|---|---|---|---|---|---|---|---|
| main Fortran | 43 | 1508 | 1 | 3.85 M | 49.7 | 109.5 | 376.8 | 160.4 ± 1.0 |
| grouped | 43 | 2675 | 0.56 | 2.12 M | 491.3 | 534.8 | 1239.3 | 162.1 ± 2.6 |
| grouped HEL | 43 | 1022 | 1.48 | 2.12 M | 124.4 | 118.7 | 466.2 | 162.1 ± 2.6 |
| grouped FIX | 43 | 882 | 1.71 | 2.12 M | 56.0 | 120.9 | 398.8 | 162.1 ± 2.6 |
| main Fortran | 42 | 1581 | 1 | 4.06 M | 49.9 | 109.2 | 375.6 | 162.4 ± 1.1 |
| grouped | 42 | 2913 | 0.54 | 2.25 M | 493.5 | 541.4 | 1258.9 | 159.4 ± 1.7 |
| grouped HEL | 42 | 1641 | 0.96 | 2.25 M | 186.7 | 176.2 | 705.3 | 159.4 ± 1.7 |
| grouped FIX | 42 | 1178 | 1.34 | 2.25 M | 66.4 | 157.3 | 504.7 | 159.4 ± 1.7 |

- The cores were not spread over separate L3 slices. Seed 42's HEL and FIX shared theirs with other jobs: their phase space, the same code in every cell, ran 1.61 and 1.35 times slower than main's. Divided by that factor, FIX seed 42 costs 375 µs per point, as main. Seed 43 is clean: its four cells have the same phase-space time within 5 %.
- Cause A is most of the loss. HEL brings the real back to main's cost per point (×1.08) and the Born from ×9.9 to ×2.5. FIX then takes the Born to ×1.13. Per point FIX costs main's within 6 %, and it runs 1.71 times faster than main at 5000 events (seed 43), because it integrates 0.55 times the points; that is 3.0 times the unpatched grouped speed.
- Results. HEL gives the unpatched step-0 channel integrals bit for bit (24 of 24, both seeds): the filter only skips helicities that are exactly zero. FIX differs from them by a median of 2e-7 (max 4e-4, after MINT's adaptation): a rescaled cached amplitude rounds differently from a recomputed one. Final cross sections are identical to the printed digits in all three grouped cells and equal to the K13 runs of the same seeds. Negative-weight counts differ by at most 5 in 5000.
- Rome runs main about 2.4 times slower than mb-tur121; only the in-job ratios count.

**Fix proposed (plan K20).** All three changes are in `madgraph/iolibs/born_support.py`:
1. `helicity_matrix_metadata` gives a flavour-mapped coupling the common degree of its members, and runs the per-amplitude degree proof on grouped matrices. Mixed or unknown degrees keep the exact key.
2. `explicit_helas_dependencies` certifies the flavour-matrix HELAS routines: `TYPE(FLV_COUPLING)` arguments read through `%VAL(k)%P`, `%PARTNER(k)` and `%PARTNER2(k)`. Their targets are model couplings bound by `init_flv_couplings` and named by the matrix's mappings.
3. `provider_adapter` keys the cached Born amplitudes by Born flavour row, not by sector.

Steps 1 and 2 give the G-scaling comparator to the Born provider and to the real helicity filters. Step 3 lets the sectors of one Born row share one HELAS evaluation again. The hand patch is what the fixed generator would write for DY+j. Steps 1 and 2 are already written on main, uncommitted, by the fix of the Fortran Born helicity filter (`claude/born-helicity-filter-zero-point`), which certifies grouped W+j `homogeneous_G`. With it, this branch needs only step 3, which is now on this branch (2026-12-22): the generated grouped DY+j adapters carry the same key as the FIX cell.

**Expected gain.**
- DY+j: at 5000 events, from 0.48 to about 1.7 of main's Fortran speed. At fixed precision, from 0.21 to about 0.8, taking σ from the five K13 seeds: grouped σ² × points is 1.45² × 0.54 = 1.14 of main's, so its variance per point stays 14 % higher.
- EE+2j, an estimate from the per-point costs (not run): with the Born and real at 1.1 times main's per point, a point costs about 820 µs against 760, and grouped integrates 0.35 times the points. That gives about 2.6 in CPU at 5000 events (from 0.45) and about 1.4 at fixed precision (from 0.26). On 64 cores the 176 grouped channels also balance better once each is cheaper.
- tt̄+j: only step 3 applies, which takes the Born from 234 to about 90 µs per point: from 0.84 to about 1.0.
- SIMD columns: their real is MadMatrix and escapes cause A, which is why they gain 1.7–2.0 over their own Fortran today. Their Born is the Fortran provider and suffers both causes: in DY+j AVX2 it is 448 s of a 713 s run. With the fix, DY+j AVX2 goes from 0.89 to about 1.9 of main's Fortran.

### K20 step 3 merged here (2026-12-23)

`2f506c2553` was merged after 3c, 3d and 3e. It acts on the Fortran Born provider only, so on `--me_exporter=fortran` outputs: mg7 outputs take their Born from MadMatrix, whose cache already has the flavour row in its key.

**Added at the merge: the row of the restored amplitudes.** With several MC lanes (`vector_size` > 1), lanes of different Born rows alternate. The adapter found the amplitudes of the requested row and put them back in `SAVEAMP`, but `SBORN` compares the requested row with `CALCULATED_BORN_FLAVOR`, the row it evaluated last. When another lane had evaluated another row in between, it dropped the restored amplitudes and evaluated HELAS again: right numbers, lost sharing. In a dijet run at `vector_size=16`, 37 to 41 % of the hits were lost this way in four P directories; with one lane, none. The adapter now sets `CALCULATED_BORN_FLAVOR` to the requested row whenever it reuses amplitudes. `test_flavour_class_sectors_share_amplitudes_by_born_row` applies the test of `SBORN` to each request and fails without that line.

**Runs** (macOS, 500 events, MC@NLO, grouped Fortran, same seed on both sides; short runs on a shared machine, so the times are indicative). CPU seconds, sector key → row key:

| Process | Born | Whole run | Results |
|---|---|---|---|
| DY, 1 lane | 23.5 → 20.9 | 61.0 → 57.8 | channel integrals and event file bit-identical |
| DY+j, 1 lane | 1569 → 1347 | 4044 → 3818 | channel integrals and event file bit-identical |
| tt̄, 1 lane | 15.6 → 8.8 | 69.2 → 62.5 | same cross section to the printed digits |
| DY+j with PR #690, 1 lane | 244 → 131 | 1267 → 1153 | same cross section to the printed digits |
| DY+j with PR #690, 16 lanes, without → with the added line | 187 → 138 | 1357 → 1164 | same cross section to the printed digits |

The first two have exact model-state keys, so a new α_s still flushes the cache and little can be shared; that is cause A. tt̄, and DY+j once PR #690 is in, are certified `homogeneous_G`: a cached amplitude is rescaled in g, which rounds differently from a new evaluation (single channel integrals move by up to 3e-4 after grid adaptation, far inside their errors). With both causes fixed, grouped DY+j takes 1153 s instead of 4044 (Born 131 instead of 1569, real 373 instead of 1761).

**Checked at random requests** (review of the merge): the generated DY+j, tt̄ and W+j providers give the Born, colour links, charge links and helicity weights of a provider that evaluates every request, bit for bit at fixed g and within 1e-13 when g changes (DY+j repeated with the added line: 24000 requests, 1 and 4 lanes). Without the row in the key the Born is wrong by up to 74 %, so the row is needed. The row table equals `BORN_FLAVOR_INDEX_D` of the provider's own `matrix.f` in every grouped output at hand.

**PR #690 is also needed for safety.** Without it, a sector whose helicity filter is learned at an unset point (a counter-event without momenta) keeps an empty filter and returns a zero Born. That bug is on main too. With the row key the zero amplitudes of that sector can be reused by the other sectors of its row, where the sector key kept them to one sector. It needs a particular order of requests, shown by calling the W+j provider directly; it did not happen in 360000 fixed-order W+j points nor in a replay of the 331708 requests of one of those runs. With PR #690 the same orders of requests give the right Born in every sector.

### PR #690 merged here: the Fortran helicity filters and K20 steps 1 and 2 (2026-12-23)

The branch of PR #690 (`0415aeb1c5`, one commit on main `985f4e3d5d`, still open against main) is merged here, ahead of main. It brings:
- the FKS Born, Born-counterterm and real templates learn their helicity filter only from a point where every energy is positive, and learn again when the filter came out empty;
- K20 steps 1 and 2: grouped matrices whose flavour-mapped couplings share one power of g are certified `homogeneous_G`.

The only conflict was `coupling_names` in `born_support.py`, which both sides had added. The version of the PR is kept; `couplings_scaling_as_qcd` (3e) uses it unchanged.

**The certificate.** `helicity_signature.json` of grouped Fortran outputs, before → after: DY, W+j, DY+j, and EE+2j (`[real=QCD]`) go from `exact_compact_state` to `homogeneous_G`. tt̄ and ungrouped W+j were `homogeneous_G` already.

**Same seed, code before and after the merge** (macOS, short local runs on a shared machine):

| Output (Fortran) | Run | Result | CPU s, Born | CPU s, whole run |
|---|---|---|---|---|
| DY grouped | MC@NLO, 500 events | event file byte-identical | 6.6 → 1.2 | 18.7 → 9.6 |
| tt̄ grouped | MC@NLO, 500 events | event file byte-identical | 2.4 → 2.4 | 16.9 → 16.5 |
| DY+j grouped | MC@NLO, 500 events | same cross section to the printed digits, 1100 ± 8.6 pb | 387 → 41 | 1120 → 346 |
| W+j ungrouped | fixed order | every job result identical | | |
| W+j grouped | fixed order | changes in two channels: the bug, below | | |

**The bug of the Fortran Born, seen and gone.** Grouped `p p > e+ ve j [QCD]`, fixed order, seed 4242, one lane, one iteration of 20000 points for each channel. Integrals in pb:

| Channel | Fortran Born, before | Fortran Born, after | MadMatrix Born |
|---|---|---|---|
| P0_gQ_Qveep | 1124 ± 358 | 1276 ± 347 | 1276 ± 347 |
| P0_gQx_Qxveep | 379 ± 159 | 480 ± 144 | 480 ± 144 |
| the other four | unchanged | agree with MadMatrix | |

After the merge the job results of the Fortran Born agree with those of the MadMatrix Born within 2.8e-6 in every channel. Before it, the two `g q` channels were 12 and 21 % too low, each through a few points only: with 2000 points per iteration, most iterations show nothing. A grouped Fortran W+j result made before this merge can contain such points.

**The certified cache at random requests.** The generated providers were driven with random sequences of requests (provider, sector, point, g, 1 to 4 lanes, frame, model configuration, zero-momentum points, links, helicity weights, extra counterterms), each compared with the same request on an emptied cache. No mismatch at 1e-9 in grouped DY+j (75000 requests), W+j, `e+ ve j`, tt̄ and DY (6000 each), EE+2j (15000), and three cases the outputs above do not cover: mixed amplitude degrees (`q q~ > q q~ QED^2=4 QCD^2=4`, 48000), extra counterterms (`q q~ > w+ g/a [real=QCD QED]`, 22000), and two contexts on one provider (18000). Borns and links agree within 5e-13. The driver does see errors: without the row in the key, or without one of the rescalings, it reports more than a thousand wrong values.

**mg7 outputs do not change.** DY grouped, DY with a running Z coupling, `h j` in heft and tt̄ in SMEFTatNLO with running, generated with `--me_exporter=mg7` before and after: every generated source and manifest is byte-identical.

**Found by the review: a filter can change the channel weights (K21, open, also on main).** The equal-helicity amplitudes of `q q~ > a g` vanish by cancellation between diagrams. At the learning point their squared sum is rounding noise (helicity kept) or exactly 0 (dropped). The Born does not change, but `AMP2` loses the diagrams of a dropped helicity, and with it the channel weight `AMP2(config)/sum`. In NLO+PS each channel is a job with its own filter, so the weights of two jobs need not add up to 1.
- 3000 simulated pairs of jobs for photon + jet, learning at random points: 8.6 % have wrong weights, |w1 + w2 − 1| up to 0.119. In a 500-event run the two channel jobs of P0_QxQ_ag kept different filters in half of the sectors.
- `u u~ > a g` generated with main (`985f4e3d5d`) and with PR #690 gives the same, 8.2 %: an ungrouped output is `homogeneous_G` there and keeps its filter for the whole job. Grouped outputs escaped it with a running scale, because each new α_s made them learn again; since this merge they behave like the ungrouped ones.
- The error is odd in cos θ: it cancels in the total rate, and is a few per mille at most on a photon rapidity shape (estimated, not measured in a cross section).
- Learning from the amplitudes (`RET_SAVEAMP`) instead of their sum removes it in that test: 0 of 3000.

**Unit tests.** Every module of `tests/unit_tests`, before and after: the same tests fail, no new one. Two tests are new, and both pass (`test_born_support` 51, `test_real_helicity_filter` 13). The IOTests that compare the three changed templates were failing before the merge (golden drift) and now also miss the new filter lines: `test_pptt_fks_loonly`, `test_pptt_fksreal`, `test_pptt_fksrealew`, `test_ppw_fksall`, `test_tdecay_fksreal`, `test_wprod_fksew`, `test_pptt_ewsudakovSA` and `test_ppzz_ewsudakov`. The goldens were not touched.

### Timing after K20 (2026-12-24)

The core rows of the paper table again, on manneback (mb-tur121, one core per run, MC@NLO, 5000 events, the cells of one seed in the same job). Grouped output of `4cf541352a`, which has K20 and PRs #690 and #693, against main's ungrouped Fortran (`744a4a8858`). Median of the seeds, speed relative to main:

| Row | Seeds | Fortran | batches of 8 | AVX2 | AVX-512 |
|---|---|---|---|---|---|
| DY+j, before K20 | 5 | 0.48 | 0.48 | 0.89 | 0.87 |
| DY+j | 5 | 1.86 | 1.62 | 2.02 | 2.10 |
| tt̄+j, before K20 | 5 | 0.84 | 0.81 | 1.23 | 1.31 |
| tt̄+j | 5 | 1.00 | 0.99 | 1.81 | 1.96 |

| DY+j | Rate [pb] |
|---|---|
| main, Fortran | 161.0 ± 0.6 |
| grouped, Fortran | 161.8 ± 0.8 |
| grouped, batches of 8 | 162.1 ± 0.9 |
| grouped, AVX2 | 160.9 ± 0.8 |
| grouped, AVX-512 | 162.2 ± 0.9 |

| tt̄+j | Rate [pb] |
|---|---|
| main, Fortran | 394.9 ± 2.4 |
| grouped, Fortran | 394.9 ± 2.4 |
| grouped, batches of 8 | 390.5 ± 2.3 |
| grouped, AVX2 | 392.8 ± 2.3 |
| grouped, AVX-512 | 390.1 ± 2.3 |

- The estimate was 1.7 for Fortran and 1.9 for AVX2.
- The error of the grouped rate is 1.4 times larger, because a grouped run has fewer channels and integrates about half of the points. At the same precision the Fortran costs as much as main's (0.98), and AVX2 and AVX-512 are at 1.1 and 1.0. Before K20 the Fortran was at 0.21.
- With the Born and the real at main's cost per point, MadMatrix gains little more for DY+j: AVX-512 is 1.14 times faster than the grouped Fortran. The AVX2 and AVX-512 runs already take the Born from MadMatrix, one point at a time: their tree contains phases 3c and 3e, and their outputs have no `born.f`. The Fortran columns use the Fortran provider. Phase 4b separates the gain of the MadMatrix Born.
- tt̄+j: the grouped Fortran costs the same as main's, as estimated. The error of the rate is the same too, so the gain with SIMD (1.8 with AVX2, 2.0 with AVX-512) is also the gain at the same precision.
- EE+2j and tt̄+2j wait for their nodes (about 2026-12-26).

## K22: the shower scale of grouped NLO+PS events (2026-12-24, fixed)

The timing runs of the jet rows left event files of main's Fortran (`744a4a8858`) and of the grouped output (`c15f9b2768`): 5000 events a run, five seeds. Their cross sections agree. Their events did not. `<SCALUP>` is the mean over the events:

| Row | main | grouped, before the fix | grouped, after |
|---|---|---|---|
| DY+j | 44.7 GeV | 77.3 | 45.3 |
| tt̄+j | 55.3 | 63.1 | 55.6 |
| e⁺e⁻+2j | 35.6 | 70.4 | 36.3 |
| tt̄+2j (one seed) | 34.7 | 51.8 | not run |

**Cause.** `configs_and_props_info.dat` gave the propagators of a grouped P directory the codes of merged particles (81 for the light quarks). The external particles of an FKS configuration are physical. The clustering (`cluster.f`) finds a QCD splitting by comparing the two, and found none with a quark. The shower scale of an event with jets was then the hard scale. Too few events were H events, and their `SCALUP` was 5 to 9 times too large (tt̄+j, `g q` initial states). A total rate does not see this: the MC counterterms cancel between S and H events.

**Fix (`056bc74a0b`).** For the flavour row of each FKS configuration the file now has the physical codes of its propagators, those of its underlying Born (U lines), and the diagrams of both that vanish for the row (V lines). The clustering keeps one table for each row. A row without any integration channel is refused at generation. Ungrouped outputs do not change. The codes and the vanishing diagrams equal those of the ungrouped output for every configuration of seven processes: DY+j, tt̄+j, tt̄ and W with QCD and EW corrections, W+j, e⁺e⁻+2j, tt̄+2j.

**DY+j, main against grouped with the fix**, five seeds each, independent samples: rate 164.66 ± 2.26 against 164.97 ± 2.25 pb, negative fraction 0.2694 against 0.2680. p-values, before the fix → after:

| Observable | before | after | Observable | before | after |
|---|---|---|---|---|---|
| initial state | 0.000 | 0.32 | y(j1) | 0.88 | 0.60 |
| initial flavour | 0.000 | 0.59 | pT(l⁺) | 0.26 | 1.00 |
| final partons | 0.000 | 0.18 | y(l⁺) | 0.99 | 0.24 |
| y(ll) | 0.85 | 0.62 | Δφ(ll, j) | 0.000 | 0.96 |
| pT(ll) | 0.000 | 0.74 | number of partons | 0.000 | 0.96 |
| m(ll) | 0.68 | 0.69 | `SCALUP` | 0.000 | 0.80 |
| cos θ | 0.48 | 0.70 | pT(j1) | 0.000 | 0.33 |

**e⁺e⁻+2j** (job 12456539, five seeds of 5000 events): rate 41.80 ± 0.19 pb against 42.00 ± 0.13 in main, negative fraction 0.3248 against 0.3311. p-values before → after:

| Observable | before | after | Observable | before | after |
|---|---|---|---|---|---|
| initial state | 0.12 | 0.32 | y(j1) | 0.090 | 0.002 |
| initial flavour | 0.011 | 0.49 | pT(l⁺) | 0.11 | 0.17 |
| final partons | 0.000 | 0.66 | y(l⁺) | 0.025 | 0.21 |
| y(ll) | 0.19 | 0.82 | Δφ(ll, j) | 0.000 | 0.74 |
| pT(ll) | 0.12 | 0.18 | number of partons | 0.000 | 0.27 |
| m(ll) | 0.023 | 0.34 | `SCALUP` | 0.000 | 0.094 |
| cos θ | 0.064 | 0.007 | pT(j1) | 0.083 | 0.031 |

Two values are low after the fix, y(j1) and cos θ. For y(j1), one seed of main against the other four gives 0.00 as well, so this test finds differences there where there are none. cos θ has not been checked that way: 4a compares this process again with more events.

**tt̄+j is a sharper test.** The Born does not depend on the flavour, so both outputs have the same seven directories and sectors, and the same seed gives the same random sequence. The rates agree seed by seed: 393.0/392.6, 402.0/402.0, 391.2/391.1, 399.5/399.5, 395.2/395.2 pb. 19840 of the 25000 events have the same momenta in both. For these:
- `SCALUP` is the same in all 2141 H events with a `g q` initial state. Before the fix it was too large by 33 ± 2 GeV on average.
- In S events with `g q` it differs in 111 of 3617, by +0.24 ± 0.12 GeV on average. In `g g` events it differs in one third, by +0.05 ± 0.17 (H) and +0.01 ± 0.14 GeV (S). The older grouped output has the same `g g` differences: the choice between the colour lines of a gluon is random.
- The flavours often differ (u in one, d in the other) with the same rates: a grouped output lists the rows as d, u, s, c, b and main as u, c, d, s, b, so the same random number picks another entry. All events: d 1606 against 1681, u 3487 against 3418.
- The p-values of this row (0.96 to 1.00) only say that the samples are correlated.

Scripts, in the timing kit on manneback: `harness/lhecmp.py` (distributions), `same_events.py`, `diff_events.py` and `bias_events.py` (events with the same momenta).

**Two smaller problems of the same kind.** `initial_states_map.dat` had merged codes too (K23, `07c9f706b1`; not tried in a PineAPPL run). A grouped `[LOonly=]` output has no real process, hence no physical rows, and stopped with "not enough points pass the cuts" (K24, `cde0508f9e`): such a process now uses physical flavours. `p p > e+ e- [LOonly=QCD]` then gives the ungrouped 1495 ± 4.9 pb.

## K25: real sectors lost with incomplete labels (2026-12-24, fixed)

A label can leave out members of a merged group: `p` and `j` without b while b is massless, or g u c u~ c~ only. The legs of a process then carry the flavours they allow. A real process shares its amplitude with an equal one of another Born, and "equal" compared the merged codes only. In a real, a leg has the flavours of the label when it comes from the Born, and every flavour when it comes from a splitting. The real of `u g > z u` thus took the amplitude of `u u~ > z g`, whose antiquark can only be u~ or c~, and `u d~ > z u d~` had no configuration.

Physical real sectors, ungrouped / grouped before / grouped after: 

| Request (`[real=QCD]`, b massless) | ungrouped | before | after |
|---|---|---|---|
| `p p > w+ j`, no b in p, j | 152 | 140 | 152 |
| `p p > e+ e- j`, no b in p, j | 304 | 296 | 304 |
| `p p > z j`, p and j = g u c u~ c~ | 152 | 116 | 152 |

The fix (`4cf541352a`) adds the allowed flavours of each leg to the key, in both generation modes. Complete labels and single flavours were right, so no earlier result changes.

## Other checks before Phase 4a (2026-12-24)

**Extra FKS configurations of grouped outputs, explained.** The question left open in "Grouped MC@NLO cost". `P0_gQ_zQ` of `p p > z j` has 23 configurations grouped and 19 ungrouped. 1 to 10 are the sectors of the directory, the same in both. 11 to 19 are the MC histories, the same in both. 20 to 23 are the soft-gluon configurations of the other Borns of these histories, to which `BORN_FKS_MAP_D` points. No sum over sectors contains them. The 264 against 232 of DY+j come from this. A structure check must compare the sectors of the directory's own Born.

**EW virtual key (K13).** Two flavours can have equal Borns and reals and different EW loops: `q q~ > z [QED]` in `loop_qcd_qed_sm` has a top quark in the W loops of b only. The key of the classes contains the loop couplings. Grouped configurations against ungrouped:

| Process | Configurations, both |
|---|---|
| `q q~ > z [QED]` | 12 (8 without the loop couplings in the key) |
| `q q~ > e+ e- [QED]` | 18 |
| `q q~ > t t~ [QED]` | 36 |
| `q q~ > e+ ve [QED]` | 5 |
| `e+ e- > q q~ [QED]` | 18 |
| `p p > t t~ QCD^2=2 QED^2=2 [QCD QED]` | 110 |

Unit test: `test_grouped_ew_virtual_splits_rows_with_equal_borns` (`8a60f17c0d`).

**A grouped process that stopped (K26, fixed 2026-12-25).** `u d > u d [QCD]` ended with "No virtual flavor row for physical Born [2, 1, 2, 1]". The virtual process lost the flavours that its legs allow (`to_leg`), so it had all 25 rows of the group, in its own order of the final legs. Labels with a part of a group stopped too (`u q > u q`, q = u d). It now has the rows of the Born, also for full labels and for two process lines (`p p > e+ e-` and `p p > mu+ mu-`: 5 rows instead of 10), and the poles agree at 20 of 20 points (`u d > u d`; `u q > u q` with both exporters). Do not compare the NLO rate of `u d > u d` alone: the limits of `g d > u d u~` have no Born in the process, so the rate grows with the statistics (13, 33 nb; 19, 34 nb ungrouped).

## K27 to K31: grouped cases found by the review (2026-12-24)

The review of K22 to K25 compared more processes, grouped against ungrouped. These problems were there before it. Only K28 gave a wrong rate.

**K27, links between the Born and the reals (fixed, `e72463d519`).** `real_from_born_configs.inc` numbered the diagrams before those that vanish for every row of the group were dropped (`u u~ > e+ e- mu+ mu-` keeps 24 of the 48 of `u u~ > l+ l- l+ l-`). The H events took the resonances of another diagram, and NLO+PS of that process stopped with "No valid configurations with BW 0 1 1". Now 5.416e-03 ± 2.0e-05 pb, as ungrouped. Outputs whose rows use every diagram have the same links as before; checked for DY+j, W+j, Z+j, e⁺e⁻+2j, tt̄+j and tt̄+2j.

**K28, identical particles in one row only (fixed, `f8f596a007`).** `gensym` integrates one of two channels that differ by a swap of identical particles, and counts it twice. It looked at the flavours of one FKS configuration. With `lp = e+ mu+` and `lm = e- mu-`, `u u~ > e+ e- e+ e-` and `u u~ > e+ e- mu+ mu-` share a directory and its channels, but only the first has identical particles. `u u~ > lp lm lp lm`, LO, fixed scales, `mll_sf = 10`:

| Output | Rate [pb] | Channels |
|---|---|---|
| ungrouped | 3.110e-02 ± 4.8e-05 | 12 of 48, and 24 |
| grouped, fixed | 3.107e-02 ± 4.7e-05 | 48 |
| grouped, before | 54 % too large (seen with other cuts: 1.550e-02 against 1.004e-02) | |

With QCD corrections it needs leptons: a swap of light partons is never used, because they are FKS partners.

**K29, CKM matrix (fixed, `ca047aa48a`).** `u~ u > w+ d c~` was taken for a splitting g → u c̄ of `g u > w+ d`. `g u > w+ j` had 32 sectors instead of 24, and `p p > w+ j` stopped. Now both have the sectors of the ungrouped output (24 and 264).

**K30, a real that covers a part of the Born rows (fixed, `71e6670b2b`).** `p p > z j QCD^2=2 QED^2=2 [real=QED]` in `loop_qcd_qed_sm` with five massless flavours stopped at output ("does not map one to one onto its Born class"). Two Born rows are now in one class only if they have the same real emissions. The output has the 136 configurations of the ungrouped one.

**K31, Borns with common physical flavours (fixed or refused, `6ea8bae3e8`).** Labels that leave out members of a merged group can give two Borns the same physical flavours, as in `e+ e- > bb j` with `bb = b b~`. Since K25 such an output stopped. A Born without flavours of its own is now left out. If two Borns have only some of their flavours in common (`p p > bb j` with a b quark in the proton), the generation stopped until 2026-12-30. Now the later Born leaves the common rows to the earlier one: see "K31: Borns that share a part of their flavours" below.

## K32 to K38: sectors, pairs and channels against the ungrouped output (2026-12-24)

The reviews of the fixes above compared more processes. All of these problems are older. K32, K33, K35, K36 and K37 gave wrong rates without a message.

**K32, S-functions with pairs that do not exist (fixed, `71e6670b2b`).** The S-functions of a real sum over the pairs (i, j) that can become collinear. A pair counts if its Born exists. In a grouped output the merged Born decided: `g u > t d b~` had the pair (d, g), although `u b~ > t d` has no diagram, because `Q Q~ > t Q~` has some. The extra term lowers the real away from the limits, which neither the soft nor the collinear test sees. `p p > t j $$ w+ w-` at NLO, fixed order, `[real=QCD]`, scales 172.5 GeV: 218.5 ± 0.2 pb before, 222.9 ± 0.2 now, 222.5 ± 0.2 ungrouped. K15 was the same problem for quarks of different flavours; the new rule (the physical Born of the pair exists) replaces its rule. Labels that leave out a Born have it too.

**K33, two matrix elements in one configuration (fixed, `9b54471fbb`).** The key that tells two flavour rows apart held the couplings of each diagram. A wavefunction is computed in the first diagram that uses it. If that diagram vanishes for the row, its couplings were dropped, also for the later ones. `e+ e- > u u~ b b~` and `d d~ b b~` then shared a configuration.

**K34 to K36, which Borns are kept (fixed, `71e6670b2b`).** A label such as `aa = u d c s b b~` gave its quark the flavour b̄ as well, and all flavours but b were lost. Two Borns with the same flavours in another order of the final legs were both kept (`z > bb j`: twice the width). So were those of two process lines (`e+ e- > j j` and `e+ e- > b b~`). The physical rows of every Born are now compared, with the final legs sorted.

**K37, channels that vanish for the first flavours (fixed, `f601f2729e`).** `gensym` compares the channels at one point, with the amplitudes of the first FKS configuration. The channels of other flavours are zero there, so all of them looked equal and one was kept. It needs identical particles that are not FKS partners. `p p > w+ w- h h` at LO, fixed scales: 7.895(40) × 10⁻⁶ pb grouped and 7.812(28) × 10⁻⁶ ungrouped, 30 % lower before.

**K38, decays (fixed, `5d30db9856`).** A grouped decay wrote one weight per merged process instead of one per flavour row, and stopped. NLO widths: `w+ > j j` 1.352(2) GeV grouped, 1.351(2) ungrouped; `z > j j` 1.312(2) and 1.312(1).

Physical FKS configurations (`pairs2.py` of the 4a kit; both generation modes where marked *):

| Process | ungrouped | before | after |
|---|---|---|---|
| `p p > t j $$ w+ w-` | 24 | 24, 8 with other pairs | 24 |
| `e+ e- > q qx b b~` | 10 | 6 | 10 |
| `q qx > z b b~` | 18 | stop | 18 |
| `z > bb j` | 2 | 4 | 2 |
| `p p > t t~ j`, p = g u d u~ | 104 | 68, 62 with other pairs | 104 |
| `p p > z j`, p = g u c u~ c~ | 56 | 56, 48 with other pairs | 56 |
| `p p > z j QCD^2=2 QED^2=2 [real=QED]` | 136 | 120, 32 with other pairs (stop) | 136 |
| `p p > z j`, j without b~ * | 352 | a part of the flavours lost | 352 |
| `g d > bb d j` * | 16 | twice each | 16 |
| `g q > x jb` | 100 | twice some of them | 100 |
| `e+ e- > j j` with `e+ e- > b b~` * | 10 | the b quarks twice | 10 |
| DY+j, W+j, e⁺e⁻+3j | 112, 56, 12 | equal | equal |

Here q = u c d s b, qx its antiquarks, bb = b b~, x = g b, jb the partons without b~.

Fixed after the review: K39 (fixed-order FxFx, a rate 30 % too low through `bin/calculate_xsect NLO -f`), K40 (`MCExplicitKLSum`), K42 (the MadMatrix library of an extra counterterm had not the identical-particle factor of the Born: a wrong counterterm with `--me_exporter=mg7`, with and without grouping), K43 (a label with a part of a group on one beam), K44 (a second `[QED]` process), K45 (fixed order: a collinear counterevent that passes the cuts alone) and K46 (a grouped mg7 output with an extra counterterm). The density matrix of a grouped loop-induced process now has the identical-particle factor of its flavour row: `g g > e+ e- mu+ mu- / h [noborn=QCD]` had a trace 4 times smaller than the matrix element. K41 (an extra counterterm with another order of the legs, a stop) was fixed on 2026-12-30, see the last section. See the plan.

With K39, the grouped fixed-order FxFx rate of `p p > e+ e- j [real=QCD]` is 1.0018 ± 0.0025 of the ungrouped one (it was 24 % too low).

There is no rate for K33. `e+ e- > q qx b b~ [real=QCD]` was tried, but it is not infrared safe: a collinear q qx pair needs the Born `e+ e- > g g b b~`, which is not in the process. Its total grows from step to step, from 0.07 to 0.14 pb, grouped and ungrouped. Use full labels (`e+ e- > j j j j`), or compare the FKS sectors (10 in both).

**A related LO problem on main, v0.4.0, v0.9.9 and v1.0.0.** `get_coupling_for_flavor` reads the first coupling of a vertex only. Two flavours whose couplings differ in a later colour or Lorentz structure count as identical. The SM has no such vertex. With a toy SM whose right-handed Z couplings of u and d are equal, `p p > e+ e- / a` gives 902.3 ± 3.1 pb grouped and 800.3 ± 2.7 ungrouped. Effective theories with four-fermion operators may have it. A session of its own works on it; the NLO configurations use the same function.

## K31: Borns that share a part of their flavours (2026-12-30, fixed)

`p p > bb j` (`bb = b b~`, a b quark in the proton) has two Borns with the row `b b~ > b b~`. The later Born now leaves the common rows to the earlier one.

**How.** The common rows go into `Process.excluded_flavors` of the later Born, of its reals and of its counterterms. `allowed_flavors` leaves them out, and all tables are made from it: the Born, virtual and PDF rows, the classes and the maps of the FKS configurations. A real row is kept only if its Born is a row of the Born matrix element, so the sectors, the symmetry factors and the pairs of the S-functions follow. Diagrams that only an excluded flavour needs are dropped. Two Borns with the same merged legs get other directory names (`_f2`, as at LO), so this no longer stops either.

**Still refused.** Two process lines with a common Born whose reals have other S-functions: `u u~ > z g`, then `p p > z j`. With the first line alone in charge of that Born, some reals would count too often. The ungrouped output of this example stops too ("Cannot create the subprocess directory 'P0_uux_zg'"). One process line with multiparticle labels works. Before this change, a second line whose Borns were all known was accepted in that case.

**Structure.** The physical FKS configurations and the pairs of the S-functions are those of the ungrouped output for all accepted requests: the 34 of the 4a kit (3 of them stopped before) and 18 new ones. `p p > bb j` has 366 of them in 11 directories (19 ungrouped), with the serial and the low-memory generation. The new ones have the overlap in the initial state, in the final state, in all rows, in two or three process lines and with leptons, and also a massive b. The identical-particle factors, the underlying Borns and the Born and virtual rows were compared for 15 requests: equal.

A line whose Borns are all in a line before it (`p p > z p`, then `u u~ > z g`) adds nothing; the ungrouped output stops there.

**Two older defects, found by the review of 2026-12-30 and refused now.** They were in the grouped mode before K31.

- **K57:** two lines with a common Born that write its orders or excluded particles differently (`u u~ > e+ e- [QCD]`, then `q qx > e+ e- QED=2 [QCD]`, or with `/ h`). The common flavours were in two directories and counted twice, without a message. The ungrouped output has them once. Such Borns are now compared by their diagrams.
- **K58:** a line with `[QCD]` whose Borns are all in a line before it with `[real=QCD]` was left out, and its virtual with it.

The review compared more than 200 other requests, chosen and random, with the ungrouped mode at the level of the matrix-element objects, and found no difference due to K31 or K41.

**Rates**, fixed scales 91.188 GeV, NN23NLO, mean of three seeds in pb. Criterion fixed before the runs: 3 σ and 1 %.

| Process | Mode | grouped | ungrouped | difference |
|---|---|---|---|---|
| `e+ e- > qall aa [QCD]`, 500 GeV | fixed order | 2.6474(14) | 2.6486(13) | −0.05 %, 0.7 σ |
| | MC@NLO | 2.6488(21) | 2.6482(18) | +0.02 %, 0.2 σ |
| Drell–Yan in two lines with common quarks, 13 TeV | fixed order | 4286.2(4.5) | 4272.2(3.9) | +0.33 %, 2.4 σ |
| | fixed order, two other seeds, more points | 4271.5(1.8) | 4274.1(1.4) | −0.06 %, 1.1 σ |
| | MC@NLO | 4278.5(4.9) | 4270.3(5.0) | +0.19 %, 1.2 σ |
| `p p > bb j`, 13 TeV, ptj 30 | LO | 4.1017(29) × 10⁶ | 4.1013(30) × 10⁶ | +0.01 %, 0.1 σ |

These are the numbers with `mg7`. χ² = 8.6 for 6 comparisons, p = 0.19. With `fortran` the same seeds give the same rates, but for the last digit of one, and for `p p > bb j` 4.0979(30) and 4.1013(30) × 10⁶ (0.8 σ). `p p > bb j` is compared at LO only: at NLO it is not infrared safe (g → b b̄ needs the Born `g u > u g`).

**Outputs without common flavours are unchanged.** Six outputs (W+j with both exporters, tt̄, Drell–Yan in two lines, e⁺e⁻ → jj and W/Z) have the same files before and after with `PYTHONHASHSEED=0`. Only the cards, logs, archives and links with a date, a version or a path differ. Without a fixed seed, some `helas_*.f` have their declarations in another order from run to run, before the change too.

**The soft and collinear test of an mg7 output could fail without a wrong matrix element (fixed 2026-12-30, `95ff6462f3`).** `P0_Qxg_bxg` of `p p > bb j` failed at seed 11 (43 of 100 collinear points of configuration 3): the library of `b~ g > b~ g g` chose its helicities on the first steps of the test towards the soft limit. It was not due to the grouping. The test now begins with 16 ordinary points, and this seed passes (`dev/notes/nlo_limit_test_helicity_choice.md`).

## Merges of 2026-12-24

The finished side branches were merged in a scratch tree, reviewed there and fixed, and then brought to this branch in one fast-forward. A second reviewer had to reproduce each finding.

| Commit | What |
|---|---|
| `5b2c1c56cc`, `8d3254b2c1` | the oracle tests of the reals follow the rows of K13; CI names of two renamed tests |
| `5ebbff099f` | [PR #693](https://github.com/MadGraphTeam/MadGraph7/pull/693): the Fortran Born helicity filter learns from the diagrams (K21) |
| `1057a92836` | 3f, first part: step-0 design, unused constant parameters, the compiled card for the MadMatrix libraries |
| `78ab2a2536` | EW Sudakov: the Borns of the wrapper at the current couplings (derivatives were 0, event generation hung) |
| `9647db4728` | a new build identity always relinks the bridge of the reals |
| `d5714a3fe9` | the DP terminal proof looks only at the directories of the loop |
| `e24e6eef1b` | [PR #685](https://github.com/MadGraphTeam/MadGraph7/pull/685): no COLLIER global cache while a point is rescued |
| `056bc74a0b`, `07c9f706b1`, `cde0508f9e`, `4cf541352a` | K22 to K25, found while preparing Phase 4a |
| `e72463d519`, `6ea8bae3e8`, `ca047aa48a`, `f8f596a007` | K27, K31, K29 and K28, found by the review of the ones before |
| `8108095184` | 3c: the keys of `madspace-fks` first in UMAMI, ours after |
| `f894af1deb` | the Fortran Born keeps only the squared orders that were asked for (`34db6d5fd1`, for main) |
| `2b94c18f0f` | fixed order rejects and reports points with a NaN or infinite weight (`4e24e82c45`, for main) |
| `71e6670b2b`, `9b54471fbb`, `5d30db9856`, `f601f2729e` | K30 and K32 to K38 |

Fixed because of the review:

| Commit | Problem |
|---|---|
| `7955c81247` | the unit test of the latch stub did not know the COLLIER branches of PR #685 (red in its CI) |
| `b83a6cd5ca` | the new filter of constant parameters dropped the ones that only the terms of `running.py` read ([PR #695](https://github.com/MadGraphTeam/MadGraph7/pull/695) has the same problem) |
| `9238d2536c`, `70d11f509f` | `launch -x` after the other mode was compiled with another card used that card: 609 pb instead of 1493 pb in DY. The second commit does it at link time, because the first was wrong after a `make` by hand (1098 pb instead of 1661) |
| `88add20495` | gfortran 16 (arm64, `-O2`) miscompiles the loop that builds the helicity key of the frame cache. Outputs compile it at `-O` and were right |
| `40d7a57731` | `launch` of an `output standalone_fortran --fks --limits` stopped at the card question, and `check_fks` kept the masses of the old card. Needed for L5 |
| `aa08065538` | one Born under two process numbers in an mg7 output: the first launch stopped, or with `[LOonly]` left one directory out (3452 pb instead of 6873 pb for `u d~ > e+ ve` twice) |
| `eefebf0156` | `set nlo_mixed_expansion False` in an mg7 output: colourless external particles had no width in the propagators, `u u~ > z e+ e-` diverged. Now equal to the Fortran (0.1496 ± 0.0017 pb) |
| `c172e0ed80` | a direct `make -j2` of `nlo_real.mk` with make 3.81 could end without the bridge |
| `158d2f7b23` | the MadMatrix Born also added the squared orders beyond `BORN_ORDERS`: `p p > t t~ QCD^2=4 QED^2=0 [LOonly=QCD QED]` 646.2 ± 3.3 pb, now 640.0, Fortran 639.9 |
| `a3aad855bc` | `launch -x` after a rebuild that did not finish, with the same param_card, mixed old and new executables (2254 pb instead of 1167). Also stale `channels.txt`, and lepton beams in the card question of an FKS standalone output |

**Merged after them:** the fix for zero MadLoop poles in standalone outputs that hold loop-induced and ordinary virtuals (from `claude/serene-torvalds-2e5d7f`), with what its review asked for:
- the symmetry factor of a virtual with one flavour row that holds two flavours (it was 2 to 4 times too small);
- leg combinations without any allowed flavour are left out;
- `p p > mu+ mu-` after `p p > e+ e-` is no longer dropped as a duplicate;
- grouped loop-induced madevent outputs with several rows were refused (they work since 2026-12-30, last section).

`create_loop_induced` had the same duplicate test without the flavours (`g g > mu+ mu- g` after `g g > e+ e- g [noborn=QCD]`). Fixed with the last section.

**Tests.** The full unit-test run of the merged tree (332 modules, tree `4cf541352a`, on a Mac) has no failure that this branch did not have before. The reference files of the FKS IOTests drift as before, and one of them more: `test_pptt_fks_loonly` was recorded with grouped flavours, and since K24 an `[LOonly=]` output has physical ones, so its directories have other names.

### Follow-ups found by the review

None of them comes from these merges. All were reproduced.

- **Main and the releases v0.4.0, v0.9.9 and v1.0.0:** the Fortran Born ignores the orders of `born_orders.inc` since `ca12c1ebfe` (2025-10-15): a local `keep_order` is always true. The LO rate then has squared orders that were not asked for (`u u~ > d d~ [LOonly=QCD QED]`: 1.3522e-3 pb, and 1.6155e-3 with the filter). Fixed on `claude/relaxed-feistel-83fb63` and merged here; main does not have it yet.
- **Channels:** the fixed-order and the NLO+PS mode write the same `channels.txt`. NLO+PS with `launch -x` after a fixed-order compilation takes the wrong list.
- **PineAPPL:** `max_nproc` is the number of lines of `initial_states_map.dat`, but it bounds the initial states of one line. It can be too small, without grouping and on main too.

- **3f:** `loop_qcd_qed_sm_Gmu` in the complex-mass scheme does not compile with mg7 (3f section of the plan). A key that returns the colour flows of each squared order would be cheaper than `COLOR_AMPLITUDES` (remark of 3c).
- **3d:** a loop-induced run with `nhel=0`, `COLLIERUseInternalStabilityTest=.FALSE.` and a rescue by another reduction library crashes in COLLIER. Tried: keep the global cache off when the automatic cache clearing and the internal test are both off.
- **Run interface:** `launch -o -x` is always refused, for any exporter: the checkpoint of the grids holds run-card values that only `treatcards` fills in (main has the same code). Cluster runs with `cluster_temp_path` do not work for mg7 outputs: the MadMatrix libraries and the compiled card are not copied to the node. Both fixes were tried.
- **Run interface, more:**
  - `launch -n NAME` does not register the name: a scan, or a name that is used again, ends in a KeyError. A tested fix is known.
  - Event generation with real channels can stop in `gensym` with "Real channels require fixed-order NLO": `make` writes `run_card.inc` again from the card on disk.
  - After a rebuild that did not finish, a Fortran output mixes two run cards with `launch -x`; only mg7 outputs refuse it.
  - With `launch -x` the banner has the edited card, not the one of the executable.
  - `launch -o` mixes the job files of the two modes.
  - Terms of `running.py` with complex parameters, `abs`, `.real` or conditionals do not compile. Tested fixes are known.
- **MadMatrix:** particles of spin 2 are accepted and overflow a buffer; they have to be refused as split orders are.
- **Main, not NLO:** leptoquark couplings in grouped outputs lose or mix lepton flavours, and vector leptoquarks with two outgoing fermions have a wrong matrix element also without grouping (`get_conjugate_index` adds a conjugation that the vertex already has). A separate session has the details.
- **Standalone loop-induced outputs** with several subprocesses share the `ML5_0_` resource files and give wrong numbers, without grouping too.
- **CI:** of the 262 tests added on this branch, only two acceptance tests are named in no workflow: `test_grouped_ew_virtual_top_loop_matches_ungrouped` (2 minutes) and `test_grouped_mixed_wj_madmatrix_gpu_refusal`.

## K41: extra counterterms with another order of the legs (2026-12-30, fixed, `cbb4f19a95`)

With mixed orders, a real emission can have a second underlying Born at another coupling order, the extra counterterm: `g u > u g g` with one gluon replaced by a photon. `Amplitude` sorts the legs of its process, so the counterterm became `u g a` where the Born has `u a g`. The position `ij`, the momenta and the flavour rows follow the Born. Grouped generations stopped with "Cannot map extra counterterm", and ungrouped ones with `--me_exporter=mg7` stopped too. The ungrouped Fortran counterterm was right: its wavefunctions use the numbers of the legs.

**The fix.** The counterterm keeps the leg order of the Born, so nothing has to carry a permutation. Two reals share a counterterm only if their ordered legs are the same. `find_reals_to_integrate` compared the numbers of the counterterms to find equal reals. It now compares the other mother (gluon or photon), because the numbers no longer mean the same. A grouped generation drops the counterterms that no physical sector uses.

**Checks** (`loop_qcd_qed_sm`, q = u c, jj = g a). `test_ME` has no failure:

| Request | Outputs | Limits passed in each | of these with a counterterm | FKS configurations with a counterterm |
|---|---|---|---|---|
| `q qx > jj jj QED^2=4 QCD^2=4 [real=QCD]` | grouped and not, both exporters | 232 | 32 | 4 |
| `g q > q g g QCD^2=6 QED^2=2 [real=QCD QED]` | grouped and not, both exporters | 160 | 96 | 12 |
| `g u > u g g QCD^2=6 QED^2=2 [real=QCD QED]` | ungrouped, both exporters | 160 | 96 | 12 |
| `q qx > a g QCD^2=2 QED^2=4 [real=QCD QED]` | grouped and not, both exporters | 180 | 40 | 4 |

- **Values.** At fixed points, the counterterms (each order, and the spin-correlated part) are the same grouped and ungrouped, to every digit, and the same with mg7 and Fortran to 5e-16. The ungrouped Fortran values are those of before the fix. The mg7 averages contain the identical-particle factor of the Born (K42).
- **Other outputs.** Without a reordered counterterm the generated code is byte-identical: tt̄ with mixed orders, `g q > q g`, `q qx > a jj` and `q qx > a g` (Fortran). `HelAmps_*.h` can have its lines in another order, which depends on Python's hash seed.
- **Decays with mixed orders change, without grouping too.** `z > u u~ g g QCD^2=4 QED^2=4 [real=QCD QED]` and `h > t t~ g g` with these orders had each g/γ → f f̄ sector twice, once for each order of the photon and the gluon in the counterterm. Now they have it once (13 sectors before, 9 now), as `e+ e- > u u~ g g` always had. No rate was computed.
- **Reordered requests.** `qx q > jj jj`, `q g > g q g`, `u g > g g u` (ungrouped) and `qx q > g a`, with the same orders, generate and compile with both exporters. They pass the same number of limits as in the table. mg7 and Fortran agree to 6e-16, and `q g > g q g` grouped gives the values of `u g > g g u` ungrouped to every digit.
- **Rate of `g q > q g g QCD^2=6 QED^2=2 [real=QCD QED]`.** 13 TeV, fixed scales, `ptj` = 30, fixed order, seed 42. Without a virtual and without all its Borns this is not a physical rate: a user cut keeps jets with the flavours of the Born only. The absolute value of the integrand is about 12 times larger than the integral, so the errors of short runs are 4 to 5 %.

  | Rate [10⁵ pb] | Fortran | mg7 |
  |---|---|---|
  | grouped | 1.918 ± 0.097 | 1.819 ± 0.079 |
  | ungrouped | 2.156 ± 0.110 | 1.946 ± 0.073 |

  All four pairs are within 1.6 standard deviations. A longer Fortran run with another seed gives 1.953 ± 0.033 grouped and 1.912 ± 0.036 ungrouped (0.8 standard deviations). The criterion, set before, was 3 standard deviations with errors of 1 % or better; the second part is not met (1.7 and 1.9 % at best).
- **The integrand of this rate, point by point.** With the same random numbers, the first iteration of mg7 and Fortran differs by 5e-4. The only cause is the weight of the integration channel: the squared diagrams (`amp2`) of the two exporters are not proportional (by 40 % in one of the points looked at). The weights of the channels add up to 1 in each output, so the rate does not change. Why the `amp2` differ was not looked at. With this weight set to 1 in both, the 107,000 weights of the first iteration (grouped and not, both channel groups) agree to 1e-8, but for two at 5e-7 and 4e-6. This tests the reals and all counterterms in the running code, far better than the rate.
- **`test_MC` cannot check these sectors.** The MC@NLO matching with an extra counterterm is not implemented (`get_mbar` and `fill_icolor_H` stop), for any process. The sectors of `q qx > a g` before the first of them pass 136 limits and fail 4 (collinear, a photon of the initial state that splits into quarks, no counterterm). The code of this output is the same as before the fix.

**Found on the way, not fixed.** After the limits passed, `compile FO` of `q qx > jj jj` stops in `gensym` with "too many photons", in the directory with the Born `a a`: the default photon cuts do not allow it. It is the same without grouping.

## `[noborn=]` in the madevent output with several flavour rows (2026-12-30)

`output madevent` of a grouped loop-induced process stopped when a matrix element had several flavour rows: the wrapper `SMATRIX` always evaluated row 1 of MadLoop. It now evaluates the row of the event.

**How it works.** As at LO, `IFLAV` counts the classes of rows with the same matrix element. `auto_dsig` has one PDF sum for each class, and `leshouche.inc` has the physical flavours. The wrapper gives MadLoop the first row of the class (`ML_FLAV(IFLAV)`, `SLOOPMATRIX(HEL)_THRES_FLAVOR`). MadLoop keeps helicity filters for these rows only. `filter_flavors.txt` in the loop directory lists them, so that `initMadLoop` creates and looks for `HelFilter_<row>.dat`. The good helicities of the wrapper are kept per `IFLAV`.

**Also changed:**

- *Couplings inside a loop.* Two rows were in one class if they had the same couplings outside the loops. A coupling to the external quark line inside a loop was not compared (the Z in the vertex loop of `q q~ > z`). `LoopHelasAmplitude.get_coupling_for_flavor` compares them. The classes of the NLO rows with electroweak virtuals (`fks_helas_objects.py`) use it too.
- *`add process` with other flavours of the same legs* (`g g > mu+ mu- g` after `g g > e+ e- g`) is no longer a duplicate. The two are rows of one matrix element.
- *Flavour couplings that depend on α_s.* Only the interference with tree diagrams (`[LIxtree=QCD]`) has them, in its R2 terms. The output stopped.
- *`launch` of a standalone output with several rows* stopped ("MadLoop could not initialize the process"): it waited for a filter file that MadLoop does not write there.

**Checks** (`loop_sm`, 13 TeV, default cuts and scales, 10,000 events for each output unless noted; q = u d s c or u d s). Matrix elements are compared at the same points, and event shares for each initial and final state.

| Process | Rows, classes | Grouped [pb] | Ungrouped [pb] | χ² of the flavour shares |
|---|---|---|---|---|
| `p p > h j` | 4, 1 | 9.538 ± 0.034 | 9.538 ± 0.034 (same seed) | 7.2 for 12 |
| `q q~ > h g a` | 4, 2 | 1.203(3)e-4 | 1.204(3)e-4 | 0.7 for 4 |
| the same, `nhel=0`, 2000 events | 4, 2 | 1.198(7)e-4 | 1.204(10)e-4 | 2.8 for 4 |
| the same, `group_subprocesses False`, 2000 events | 4, 2 | 1.210(9)e-4 | 1.204(3)e-4 (with groups) | 1.3 for 4 |
| `j2 j2 > h j2 j2 QED=1`, j2 = u d s and antiquarks | up to 15, 3 | 0.04190(7) | 0.04188(6) | 32.4 for 27 |

- **Matrix elements.** Every row that was compared is equal to the ungrouped value to every digit, at two or more points: both classes of `q q~ > h g a` (they differ by a factor of 4), and `u u > h u u`, `u d > h u d`, `u u~ > h u u~`, `u u~ > h d d~`. For `q q~ > z g [LIxtree=QCD]`, d and u agree to 1e-14.
- **Ungrouped output.** The MadLoop directories of `p p > h j` are byte-identical to those of the code before the change. The wrapper has other array dimensions. With the same seed, the 10,000 events are identical.
- **Standalone output.** `launch` of the grouped `q q > h q q` works and prints the first row: the value of `u u > h u u`, to 12 digits.

**Found on the way, not fixed.** The event generation of `q q~ > z g [LIxtree=QCD]` stops, grouped and not: the integration channel G3 has a self-energy diagram as its topology and gives momenta that do not add up ("energy is not conserved (flag:CT692)"). There is no rate for this process.

**Review (2026-12-30).**

- *More rates of `q q~ > h g a`:* 1.207(4)e-4 grouped and 1.206(3)e-4 ungrouped with 20,000 events. A second and a third `launch` in the same output keep the filter files, and `initMadLoop -r` writes both again. A gridpack gives 300 events, with an average weight of 1.17e-4 (ungrouped 1.19e-4) and the same flavour shares. "Cross-section: 0" in its summary is there without grouping too.
- *Electroweak loops:* `q q~ > h g QED=3 QCD=1 [sqrvirt=QED]` with q = u d s c b has the classes {d, s}, {u, c} and {b}. Every row is equal to the ungrouped value to every digit at three points (b is 20 times larger: the top quark in its W loops). With the CKM matrix the four rows of u and c are four classes, equal to the ungrouped values.
- *NLO outputs do not change.* `q q~ > l+ l- [QED]`, `q q~ > z g [QCD QED]` and `q q~ > w+ [QED]` (CKM), with `--me_exporter=fortran` and `mg7`: `SubProcesses` is byte-identical with and without `LoopHelasAmplitude.get_coupling_for_flavor`. In `loop_qcd_qed_sm` the R2 vertices already separated these rows. With the CKM matrix, only rows without a Born separate now.
- *`check timing` and `profile`* of a grouped process stopped with a traceback: there are no filters to initialise, and the program was not compiled. Fixed.

**Open: models beyond the SM.** A class compares only the first coupling of each vertex (`HelasWavefunction.get_coupling_for_flavor`), at NLO and here. In a copy of `loop_sm` where u and d differ only in the second structure of the Z vertices, `q q~ > h z g [noborn=QCD]` has one class: u gets the matrix element of d. In the models of the release, every vertex that differs in a later structure is accompanied by others that separate the flavours. The branch `fix/flavour-class-all-couplings` (for main) compares all the couplings.

**Not covered.** No run in a cluster, and no process with leptons run (only the rows of `g g > l+ l- g` are tested).

**`auto` groups `[noborn=]` (2026-12-30).** The grouping is chosen at `generate`, before the output format is known.

- *`output madevent`* keeps the merged flavours.
- *The other outputs* (`standalone_fortran`, plugins) go back to physical flavours: `output` prints a message, reloads the model and generates the recorded lines again, also for `g g > h`, whose model is merged but not its legs. `SLOOPMATRIX`, `SLOOPMATRIX_THRES`, `SLOOPMATRIXHEL` and the Python `get_me` have no flavour argument, and external codes link them. The format has to be in `LOOP_INDUCED_GROUPED_FORMATS` (`export_v4.py`) to keep the merged flavours.
- *`nlo_flavor_grouping True`* still writes merged flavours in these outputs, with a warning: the tests of the `_FLAVOR` functions need them.
- *A line that the grouping does not support* (`p p > h j / u`) gets physical flavours, and so do the lines before it. The mechanism is the one of the aMC@NLO interface (`CommonLoopInterface.generate_or_ungroup`). Each line is generated again with the labels and options it had.
- *`check`* of a `[noborn=]` process has physical flavours, as for `[virt=]`. With the merged ones it evaluated rows without diagrams (`u d~ > h g`), and a gauge check failed. With `True`, `check` of a multiparticle process still does that, for `[virt=]` and `[sqrvirt=]` too. It now prints a warning.
- *Mixed lines.* A loop-induced line with a tree-level, `[virt=]` or NLO one is refused, in both orders. The earlier processes could be lost in silence.
- *MadSpin* asks for physical flavours, and the reweighting turns the grouping off for any process with loops.
- *`[LIxtree=]`* keeps physical flavours. Its matrix elements agree, but no rate with several flavours was ever obtained (see CT692 above).

Default options against `nlo_flavor_grouping False`, `p p > h j` in `loop_sm`, 2000 events, same seed: 9.504 ± 0.051 pb in both, 1643 identical events, χ² of the flavour shares 16.8 for 17. `output standalone_fortran` of the default gives the four directories of the ungrouped output, and `launch` the same values to every digit (`u u~ > h g`: 7.6795219883805485e-05).

## Phase 4b: the campaign on `--me_exporter=mg7` (2026-12-26 to 28)

Grouped outputs whose real, Born and virtual matrix elements all come from MadMatrix, against the Fortran exporter. The Fortran runs of Phase 4a (tree `e9e93f5acc`) are the references, grouped and ungrouped. DY and t t̄ on the tested tree repeat them digit by digit (fixed order: the grid step; the refine step is split by CPU time and is not reproducible).

**Tested code.** Most processes ran on `11cfd52f47`. Four leptons, W⁺W⁻HH, e⁺e⁻jj and t t̄jj in MC@NLO, and the timing, ran on `e840571b92`, after the K50 fix. Backend `simd_256`, `vector_size` 16, prefetch on, unless said otherwise. **Later commits are not covered**: the smaller kernel of the virtual (K53), the NinjaRS batches, the Born algebra on SIMD registers, the direct Born lookup and helicity recycling all came afterwards.

### Gates

| Gate | Result |
|---|---|
| G1 structure | 153 requests in memory: 144 equal to the ungrouped output, 9 stop as refusals or on both sides, none differs. All written outputs equal |
| G2 matrix elements | pass at equal momenta and on the reals of complete runs, see below |
| G3 limits | every soft and collinear test and pole check of the QCD outputs passes. `p p > w+ w- [real=QED]`: 48 soft-photon tests fail, the same 48 with Fortran |
| G4 rates | pass |
| G5 events | pass at parton level and after Pythia8, two variables only after new seeds |
| G6 features | pass, with the exceptions under "Open" |
| G7 no Fortran matrix elements | pass: no such symbol in the objects and libraries of 21 mg7 outputs, 33 to 214 in each Fortran output |

### Rates

mg7 minus Fortran, all seeds of a process in one number:

| Process | MC@NLO | sd | Fixed order | sd |
|---|---|---|---|---|
| `p p > e+ e-` | +0.07 ± 0.22 % | +0.3 | +0.03 ± 0.11 % | +0.3 |
| `p p > e+ e- j` | −0.54 ± 0.54 % | −1.0 | +0.11 ± 0.23 % | +0.5 |
| `p p > l+ l- j`, l = e, mu, tau | +0.21 ± 0.59 % | +0.4 | −0.09 ± 0.28 % | −0.3 |
| `p p > w+ j`, CKM matrix | −0.15 ± 0.37 % | −0.4 | +0.01 ± 0.19 % | +0.0 |
| `p p > e+ e- j j` | −0.58 ± 0.84 % | −0.7 | +0.74 ± 0.48 % | +1.5 |
| `p p > lp lm lp lm`, l = e, mu | +0.01 ± 0.15 % | +0.1 | +0.20 ± 0.17 % | +1.1 |
| `p p > t t~` | −0.24 ± 0.20 % | −1.2 | −0.04 ± 0.10 % | −0.4 |
| `p p > t t~`, EW Sudakov | −0.55 ± 0.41 % | −1.4 | +0.05 ± 0.21 % | +0.3 |
| `p p > t t~ j` | −1.10 ± 0.69 % | −1.6 | +0.11 ± 0.23 % | +0.5 |
| `p p > t t~ j j [real=QCD]` | −0.75 ± 0.58 % | −1.3 | | |
| `p p > t j $$ w+ w-` | −0.56 ± 0.54 % | −1.0 | −0.16 ± 0.18 % | −0.9 |
| `p p > w+ w-` | −0.05 ± 0.33 % | −0.2 | −0.09 ± 0.15 % | −0.6 |
| `p p > w+ w- [real=QED]` | | | +0.02 ± 0.12 % | +0.2 |
| `p p > w+ w- h h` | −0.04 ± 0.15 % | −0.3 | +0.01 ± 0.19 % | +0.1 |
| `p p > j j` | | | −1.13 ± 0.67 % | +1.7 |
| `e+ e- > j j` | +0.14 ± 0.15 % | +0.9 | +0.01 ± 0.10 % | +0.1 |
| `e+ e- > t t~`, `mu+ mu- > t t~` | +0.18 ± 0.12 % | +1.5 | −0.00 ± 0.07 % | −0.0 |
| `e+ e- > b b~ b b~` | −0.31 ± 0.37 % | −0.8 | −0.04 ± 0.25 % | −0.2 |
| `w+ > j j` | | | −0.05 ± 0.03 % | −1.6 |
| `z > j j` | | | −0.01 ± 0.03 % | −0.3 |
| **all** | **−0.009 ± 0.058 %** | −0.2 | **−0.019 ± 0.018 %** | −1.1 |

The rate of `p p > j j` with these cuts is negative for both exporters, so its two signs differ.

- `e+ e- > b b~ b b~` failed the gate on the mean pull with three seeds. Ten new seeds per side, with the criterion fixed before: +1.2 sd, no defect.
- `vector_size` 16 against 1, new seeds: W⁺j at fixed order +6 ± 17 pb of 16070 (24 seeds), t t̄j in MC@NLO −1.6 ± 1.8 pb of 394 (10 seeds). No bias, and the quoted errors are the same.
- `simd_512` (t t̄, W⁺j, DY+j) and `scalar` (DY, t t̄), one seed each: largest pull 1.8.

### Matrix elements point by point

**Equal momenta, all sectors**, for every process of the table except `p p > j j` and the EW Sudakov run, which were not compared this way. Born, colour and spin links, S-functions, reals and symmetry factors agree to 3.4e-13 or better. Virtuals agree to 1e-12, except e⁺e⁻jj (1.6e-11) and W⁺W⁻HH (1.3e-10). t t̄jj with the virtual has 11 of its 12 directories compared: reals and Borns to 6e-14, virtuals to 2.1e-9, poles to 7.6e-10. The twelfth, g g > t t̄ g g, did not compile on this tree (K53).

**Reals of complete runs** (journal, replayed by the Fortran output, differences above 1e-12 again in quadruple precision):

| Process | Requests, FO | Requests, MC@NLO | Largest difference | Not explained |
|---|---|---|---|---|
| DY+j | 115,185 | 115,109 | 4.3e-7 | 1 |
| W⁺j | 135,288 | 113,053 | 1.2e-5 | 0 |
| t t̄j | 69,846 | 316,031 | 2.2e-7 | 0 |
| e⁺e⁻jj | 160,000 | 721,432 | 9.1e-7 | 0 |
| t t̄jj, real only | 326,965 | 3,634,947 | 5.2e-2 (FO), 5.4e-5 (MC@NLO) | 0 |
| four leptons | 32,000 | 224,126 | 1.8e-6 | 1 |
| e⁺e⁻ > b b̄ b b̄ | 28,298 | 24,424 | 2.0e-8 | 0 |
| W⁺W⁻HH | 49,096 | 132,889 | 2.8e-7 | 513 and 972 |

"Explained" means that the point is ill-conditioned, or that the Fortran is the one away from the quadruple value. The single points left are rounding, about 2e-11 or less. In W⁺W⁻HH the estimate of the cancellation in the journal is too small. There the two exporters have the same distribution against quadruple precision (median 5.8e-12 and 6.2e-12), so this is no defect.

**Batches.** The audit of the MC@NLO batch trace (flavour, momenta and couplings of every lane, one owner per result, every accepted event written once) passes for DY, DY+j, t t̄, t t̄j, W⁺j, single top, e⁺e⁻jj, four leptons, W⁺W⁻HH and e⁺e⁻ > b b̄ b b̄. It also passes for t t̄jj, real only: 1133 traces, 462 million requested reals in 47 million calls (9.7 lanes per call), 4.5 million of them with mixed flavours, 20,000 events and as many writes.

### Events

Two checks missed their criterion and were repeated with new seeds, with the new criterion written before the runs:

- **Four leptons:** 1 of 16 tests failed (y of the harder μ⁺, p 0.008), and one more variable had p 0.0005. With 16 fresh seeds the three variables have p 0.20, 0.41 and 0.62.
- **W⁺W⁻HH after Pythia8:** p_T of the second jet had p 0.0013. With six fresh seeds 0.35.

Identical particles have to be ordered in p_T before a comparison: the order in the record differs between the grouped and ungrouped Fortran samples too.

### Defects found

| | What | State |
|---|---|---|
| single top | `output --me_exporter=mg7` stopped: a W in the loop needs 1/M² | fixed before `11cfd52f47` |
| K50 | MC@NLO at `vector_size` > 1 stopped with "Incompatible Born points" when the s-channel masses can be drawn in more than one order | fixed, `e840571b92` |
| K51 | cluster mode stopped for outputs with a virtual | fixed, `5122648c21`. Slurm events are byte-identical to multicore |
| K53 | the virtual of g g > t t̄ g g did not compile (142 MB header; out of memory at `-O0`, not finished after 11.8 h at `-O1` or 24 h at `-O3`) | fixed, `ad35bdd7f4` ([note](nlo_madmatrix_virtual_phase3d.md)); the fix was not tested in this campaign |
| `loop_sm` leptons | merged lepton code 92 unknown to the mg7 generator, at LO too | fixed on v1.0.1 and merged |

With `cluster_temp_path`, mg7 jobs stop, because the libraries and the compiled card are not copied to the node. A fix exists and is not in the tested tree.

### Timing

Whole nodes with 24 CascadeLake cores, tree `e840571b92`, compiled outputs. Ratio to grouped Fortran, mean over 3 to 6 seeds. Fixed order is compared at equal error.

| Process | Mode | mg7, `vector_size` 16 | mg7, `vector_size` 1 (wall) |
|---|---|---|---|
| t t̄ | MC@NLO | 1.15 ± 0.04 | 1.69 ± 0.03 |
| DY+j | MC@NLO | 1.20 ± 0.09 | 1.67 ± 0.13 |
| t t̄j | MC@NLO | **0.64 ± 0.06** | 1.58 ± 0.01 |
| t t̄ | FO | 1.02 ± 0.06 | 1.43 ± 0.05 |
| DY+j | FO | 1.29 ± 0.42 | 1.76 ± 0.04 |
| t t̄j | FO | 0.83 ± 0.07 | 1.53 ± 0.03 |

mg7 gains on the expensive process only, and `vector_size` 1 is always slower than Fortran. These numbers are older than the later speed work.

### Open

The first four items are taken up in the repeat below.

- **The later commits** need a regression run (see "Tested code"): point by point for every process, some rates, and the timing.
- **t t̄jj with the virtual:** g g > t t̄ g g point by point, and a rate. Phase 4a has no Fortran rate for it.
- **MadSpin with the mg7 decay generator** was not run on NLO events with the final fix of the lepton codes.
- **`[QCD QED]`** was not run: the Fortran reference divided twice by the symmetry factor ([PR #679](https://github.com/MadGraphTeam/MadGraph7/pull/679), merged since).
- **Polarised Born legs** (`p p > w+{0} j [QCD]`) are refused with a message that names `--me_exporter=fortran`, by decision.
- **Not covered:** GPU backends, `vector_size` 64 and 256, Condor.
- `madgraph/various/fortran_me_inventory.py` still lists `ewsudakov_wrapper.f`, which holds no matrix element in an mg7 output any more.

## Phase 4b, repeat on the merged code (2026-12-28 to 30)

The same comparison on `b9cabdb0cc`, which has everything the first campaign did not cover: the smaller kernel of the virtual (K53), NinjaRS batches, the Born algebra on SIMD registers, the direct Born lookup, helicity recycling and [PR #679](https://github.com/MadGraphTeam/MadGraph7/pull/679). New here: `e+ e- > b b~ mu- mu+ g [QCD]`, t t̄jj with the virtual, `[QCD QED]`, FxFx at `vector_size` 16, MadSpin with mg7 decays, and recycling as an axis. All outputs were generated again; backend `simd_256`, `vector_size` 16. Criteria were written down before the runs.

**Result: no defect of the grouping or of the mg7 matrix elements found.**

### Reference

The ungrouped Fortran runs of Phase 4a are used again. The Fortran exporter of `b9cabdb0cc` does not repeat them digit by digit, and the causes are understood:

- t t̄: the helicity filter now recognises two equal helicities, so another one is picked at random; the sum is the same. With the old filter, the old channel list and Ninja the old rates come back to 5e-8.
- W⁺j: one point has a jet of p_T 30.0000012 GeV with a cut at 30 GeV, and falls on the other side of it.
- DY, DY+j, `e+ e- > j j` and `e+ e- > b b~ b b~`: shifts up to 7e-6 per channel, the size that a last-digit change of the S-functions produces. Judged by size only.

`e+ e- > b b~ mu- mu+ g` was not checked this way. Its references are runs of `e840571b92` and of main.

### Matrix elements

**Equal momenta:** all 23 processes agree, now with `p p > j j`, the EW Sudakov run, `[QCD QED]` and g g > t t̄ g g. Tree-level quantities to 3.4e-13, virtuals and poles to 5.4e-10 (t t̄jj: 1.3e-9). DY+j, t t̄j, W⁺j, e⁺e⁻jj, e⁺e⁻ > b b̄ b b̄ and bb̄μμg also pass with recycling on. All limits and poles pass, apart from the 48 soft-photon tests of `p p > w+ w- [real=QED]` that fail with Fortran too.

**Reals of complete runs**, replayed as in the first campaign:

| Process | Requests, FO | Requests, MC@NLO | Largest difference | Not explained |
|---|---|---|---|---|
| DY | 26,017 | 9,133 | 1.6e-7 | 0 |
| DY+j | 119,388 | 115,109 | 1.3e-6 | 0 |
| t t̄ | 12,908 | 15,000 | 1.9e-8 | 0 |
| t t̄j | 116,184 | 316,326 | 1.6e-6 | 0 |
| W⁺j | 155,724 | 113,000 | 4.5e-6 | 0 |
| e⁺e⁻jj | 362,930 | 1,270,145 | 2.4e-5 | 0 |
| four leptons | 68,109 | 243,497 | 1.2e-5 | 1 (7e-11) |
| e⁺e⁻ > b b̄ b b̄ | 28,298 | 22,620 | 7.7e-9 | 0 |
| W⁺W⁻HH | 82,521 | 131,064 | 1.3e-6 | 1096 and 864, see below |
| t t̄jj with the virtual | | 948,525 | 5.6e-6 | 0 |
| bb̄μμg | | 428,485 | 5.4e-6 | 0 |
| bb̄μμg without the Higgs | 180,794 | | 7.8e-6 | 0 |

The points left in W⁺W⁻HH are rounding, as in the first campaign. Over the 52,410 points where the two exporters differ by more than 1e-12, both are equally far from quadruple precision: median 5.9e-12 (mg7) and 6.3e-12 (Fortran), 99th percentile 4.6e-9 and 4.9e-9; mg7 is more than ten times worse 3457 times, Fortran 3895 times.

The batch audit passes for the first nine processes of the table and for bb̄μμg (247 million requests in 151 traces, 2000 events). t t̄jj was audited in the first campaign only, with real emission alone.

### Rates

mg7 with three new seeds per mode, minus ungrouped Fortran. The EW Sudakov run and `p p > l+ l- j` are compared with the Fortran runs of the first campaign, and `[QCD QED]` with new ones.

| Process | MC@NLO | sd | Fixed order | sd |
|---|---|---|---|---|
| `p p > e+ e-` | −0.29 ± 0.40 % | −0.7 | +0.08 ± 0.16 % | +0.5 |
| `p p > e+ e- j` | +0.08 ± 0.56 % | +0.1 | +0.07 ± 0.26 % | +0.3 |
| `p p > l+ l- j` | +0.39 ± 0.57 % | +0.7 | +0.31 ± 0.26 % | +1.2 |
| `p p > w+ j`, CKM matrix | +0.42 ± 0.56 % | +0.8 | +0.09 ± 0.25 % | +0.4 |
| `p p > w+ j [real=QCD QED]` | | | +0.05 ± 0.32 % | +0.1 |
| `p p > w+ j [QCD QED]` | | | +0.05 ± 0.34 % | +0.2 |
| `p p > e+ e- j j` | −0.65 ± 0.88 % | −0.7 | +1.13 ± 0.58 % | +1.9 |
| four leptons | +0.04 ± 0.33 % | +0.1 | −0.15 ± 0.23 % | −0.6 |
| `p p > t t~` | +0.38 ± 0.33 % | +1.1 | +0.09 ± 0.13 % | +0.7 |
| `p p > t t~`, EW Sudakov | +0.40 ± 0.41 % | +1.0 | +0.18 ± 0.19 % | +0.9 |
| `p p > t t~ j` | −0.56 ± 0.59 % | −1.0 | +0.39 ± 0.27 % | +1.4 |
| `p p > t j $$ w+ w-` | +0.19 ± 0.61 % | +0.3 | −0.07 ± 0.19 % | −0.4 |
| `p p > w+ w-` | −0.17 ± 0.35 % | −0.5 | +0.15 ± 0.18 % | +0.8 |
| `p p > w+ w- [real=QED]` | | | +0.16 ± 0.14 % | +1.2 |
| `p p > w+ w- h h` | +0.01 ± 0.24 % | +0.0 | −0.05 ± 0.21 % | −0.2 |
| `p p > j j` (negative rate) | −8.2 ± 5.9 % | +1.5 | −1.03 ± 0.72 % | +1.5 |
| `e+ e- > j j` | +0.30 ± 0.17 % | +1.8 | −0.12 ± 0.12 % | −1.0 |
| `e+ e- > t t~`, `mu+ mu- > t t~` | +0.14 ± 0.14 % | +1.0 | −0.00 ± 0.08 % | −0.0 |
| `e+ e- > b b~ b b~` | −0.62 ± 0.70 % | −0.9 | −0.24 ± 0.50 % | −0.5 |
| `w+ > j j` | | | −0.02 ± 0.03 % | −0.8 |
| `z > j j` | | | −0.04 ± 0.03 % | −1.3 |

37 numbers, largest 1.93 sd, mean +0.29 sd (limit 0.33). Not in this set:

- **Recycling on**, five processes in both modes. These runs repeat the three seeds of the table, so they compare on with off and are not new evidence against Fortran: the mean rate moves by 0.4 % at most (W⁺j at fixed order), and for e⁺e⁻ > b b̄ b b̄ in no printed digit. e⁺e⁻jj at fixed order is +1.9 sd from Fortran without and +2.3 sd with recycling. Six new mg7 seeds with recycling, against the three old and three new Fortran seeds, give +1.86 sd (limit 2). All seeds together, also those that raised the question, give +0.73 ± 0.30 % (2.4 sd).
- **t t̄jj with the virtual**, MC@NLO, three seeds each: 180.1 ± 1.4 pb against 181.2 ± 1.0 (grouped Fortran), −0.6 sd.
- **FxFx**, `p p > e+ e-` at 0 and 1 jet: rate −1.1 sd, both multiplicities and all 25 event variables agree. Not showered.
- **`[QCD QED]`** is in the table with `QED^2=2 QCD^2=2` and photon recombination (three seeds; grouped against ungrouped Fortran +0.4 sd in both cells). `p p > w+ j QED^2=4 QCD^2=4`, used for the point-by-point check, has no finite rate with either exporter: the recombination must be off, and a quark and a collinear photon are then two objects for the cuts.

**`e+ e- > b b~ mu- mu+ g`**, √s = 1 TeV, in 1e-3 pb:

| | main, Fortran | branch, Fortran | mg7 |
|---|---|---|---|
| MC@NLO | 1.634 ± 0.025 (6 seeds) | 1.674 ± 0.019 (12) | 1.681 ± 0.013 (25) |
| MC@NLO without the Higgs (`/ h`), same six seed numbers | 1.722 ± 0.012 | 1.719 ± 0.012 | 1.691 ± 0.011 |
| Fixed order without the Higgs | 1.710 ± 0.009 | 1.710 ± 0.009 | 1.702 ± 0.011 |

The three agree. Main and the branch in Fortran give the same rate seed by seed without the Higgs (0.08 ± 0.11 %). With the Higgs there is **no fixed-order rate**: a peak of 6.4 MeV width (Z H, H → b b̄ with two partons) gives rare large points, and no run asked for 1 % finished in 16 hours, in main either. For the same reason the seeds of main scatter more than their errors (χ² 15.2 for 5).

### Events

All comparisons at parton level and after Pythia8 pass (DY, DY+j, t t̄, t t̄j, W⁺j, e⁺e⁻jj, four leptons, e⁺e⁻ > b b̄ b b̄, bb̄μμg). Three needed new seeds, with the variable and the limit (p > 0.01) named before the runs. bb̄μμg was within its limit, and got an extra test because several variables were low:

| | First | New seeds |
|---|---|---|
| t t̄, p_T of jet 1 after Pythia8 | 0.0025 | 0.23 and 0.49 |
| t t̄j, the same | 0.0023 | 0.45 and 0.032 |
| four leptons, number of jets after Pythia8 | 0.0005 | 0.80 |
| bb̄μμg, six variables (extra test) | 0.0044 (smallest) | 0.012 to 0.95 |

The flavours in t t̄j looked odd in the first seeds (jet 1 = s high). 24 new seeds per side give +0.6 sd. At `vector_size` 1, mg7 and Fortran with the same seed share 7155 of 10,000 events, all with the same flavours.

**MadSpin with mg7 decays** on NLO events of t t̄ and t t̄j (W into light quarks and leptons): every event is decayed, no merged code is left in the record, and flavours, spectra and angles agree with the madevent decays (p 0.20 to 0.91).

### Timing

`e+ e- > b b~ mu- mu+ g / h`, MC@NLO, 2000 events, six seeds, whole CascadeLake nodes, against Fortran of **main**: CPU ratio **3.42 ± 0.07**, with helicity recycling **5.29 ± 0.09**. The wall ratio (3.5 and 5.1 from the summed times) depends on the longest grid job.

### Defects found

None comes from the flavour grouping.

| | What | State |
|---|---|---|
| K54 | Fortran outputs of the merged code evaluate every helicity again at each change of α_s: 4.9 times slower in the channel measured, results right. Do not use them as a speed reference | fixed in v1.0.1 (`ac6a425e6b`), merged 2026-12-29 (`34224056f6`) |
| MadSpin | a decay into `all all` with massless b stops the mg7 decay generator: the off-shell channel W → Z W is kept and no point passes. At LO too | reported, open |
| MC@NLO summary | the final "Total cross section" leaves out the channels that got no event: −3.5 % for t t̄jj with 2000 events, at most 0.3 % elsewhere. The event files are right. In the code since 2015 | reported, open |

**Open question, both exporters, grouped and ungrouped:** the MC@NLO events do not always add up to the rate of their own run: for the real-only runs +5 to +6 % in e⁺e⁻jj (6 to 8 sd) and +3 to +7 % in t t̄jj (1 to 4 sd), +1 to +2 % for DY and four leptons. Points above the upper bound of the generation lose weight (4.6 % of the events of e⁺e⁻jj), but this does not explain it. After adding the lost weight, DY, four leptons and e⁺e⁻ > b b̄ b b̄ agree with their rate within 2 sd, and e⁺e⁻jj does not (−3.7 ± 1.7 %; its test seeds did not show the excess to begin with).

### Not covered

GPU backends, `vector_size` 64 and 256, Condor, folding, the shower of FxFx events, and the timing of the processes of the first campaign on this code. Polarised Born legs stay a refusal by decision.

## Against main: speed and t t̄j at high accuracy (2026-12-31 to 2027-01-01)

Default NLO outputs of both versions: Fortran matrix elements with Ninja on main, MadMatrix with NinjaRS and helicity recycling on this branch.

### Speed

NLO+PS event generation on an AMD EPYC 9655 (AVX-512), 12 cores, wall time in seconds. The wall time depends by about 10 % on which block of 12 cores a job gets, so the versions alternate over the blocks.

| Process | Events | main | branch | Gain |
|---|---|---|---|---|
| `p p > e+ e-` | 1M | 127.1 | 102.4 | 1.24 |
| `p p > t t~` | 200k | 81.7 | 48.9 | 1.67 |
| `p p > e+ e- j` | 200k | 297.6 | 150.4 | 1.98 |
| `p p > t t~ j` | 30k | 879.8 | 156.1 | 5.64 |
| `e+ e- > b b~ mu- mu+ g / h` | 20k | 230.1 | 37.8 | 6.08 |
| `p p > e+ e- j j` | 20k | 8668 | 1242 | 6.98 |
| `p p > t t~ j j` (16 cores) | 1k | 55,499 | 8347 ± 120 | 6.6 |

The rows of bb̄μμg and e⁺e⁻jj have two runs per version.

### t t̄j, rates

NNPDF 4.0 NLO (331700), 13 TeV, k_T jets with R = 0.7 and p_T > 10 GeV. Seeds combined with their quoted errors:

| | main | branch | Difference | sd |
|---|---|---|---|---|
| Fixed order, 4 seeds each | 658.55 ± 0.42 pb | 658.55 ± 0.43 pb | +0.00 ± 0.09 % | 0.0 |
| NLO+PS, `req_acc` 0.001, seeds 1 to 4 | 655.0 ± 1.4 | 660.5 ± 1.8 | +0.84 ± 0.35 % | +2.4 |
| NLO+PS, `req_acc` 0.001, seeds 5 to 12 | 660.0 ± 1.0 | 657.7 ± 1.1 | −0.35 ± 0.22 % | −1.6 |
| NLO+PS, `req_acc` 0.001, all 12 | 658.44 ± 0.81 | 658.46 ± 0.92 | +0.00 ± 0.19 % | 0.0 |
| NLO+PS, default accuracy, 23 and 22 seeds | 666.2 ± 2.1 | 657.0 ± 2.2 | −1.4 % | −3.0 |

Seeds 5 to 12 were run to test the difference of the first four, with the criterion (agreement below 2 sd, these seeds alone) fixed before. They pass.

**Open, on main:** at the default accuracy of the event generation its rate is 1.2 % above its own fixed-order rate (3.6 sd). It goes away with `req_acc` 0.001. The branch agrees with fixed order at both accuracies. The cause is not known.

The absolute rate (the sum without signs) of seeds 5 to 12 differs by +0.19 ± 0.06 % with the quoted errors, but the seeds scatter more than these errors (chi2 per degree of freedom 9 on main, 5 on the branch). With the observed scatter it is +0.21 ± 0.16 %.

### t t̄j, distributions at fixed order

Four seeds each, weighted with the error of their total rate. Chi2 per bin: p_T of the top 0.94, of the t t̄ pair 0.76, of the leading jet 1.03, mass of the pair 1.11, rapidity of the top 1.26 and of the leading jet 0.81, number of jets 0.66. The largest difference in a bin is −2.8 sd, in the 149 bins of these seven histograms.

e⁺e⁻jj at fixed order stays open (+0.73 ± 0.30 % with all seeds); its second test waits for one Fortran run.
