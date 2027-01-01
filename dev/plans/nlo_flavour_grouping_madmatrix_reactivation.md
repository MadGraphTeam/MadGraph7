# Reactivating NLO flavour grouping, with MadMatrix as the NLO matrix-element default

Dec 18, 2026, goal and order revised Dec 22, status Dec 24 · draft for discussion · line numbers refer to main at `744a4a8858`

## Summary

PR #512 (merged 2026-11-29) brought two NLO features to main:

- **NLO flavour grouping.** Merged particles (the `apply_flavor_grouping` pseudo-PDGs) are used at NLO. One FKS P directory then serves several physical flavours, and the Born, real and MadLoop virtual each carry their own flavour table.
- **Real-emission offload.** The FKS real matrix elements are batched and evaluated by MadMatrix (scalar C++, SIMD, CUDA, HIP) through a Fortran–C++ bridge.

Grouping was switched off for users in `07406899a1` (2026-11-19, "Keep NLO flavor grouping behind a developer-only switch"). Since then every NLO `generate` reloads the model with physical flavours. The machinery is still on main and is still exercised by tests that set the switch by hand. The 39 unit tests that do so pass on main today (2026-12-18, 67 s).

The offload is on main as an opt-in (`output --me_exporter=mg7`, plus the hidden run-card keys `nlo_real_backend` and `vector_size`). **Every performance and agreement number published on #512 was taken with grouping off.** The two features together have only been tested pointwise, through `output standalone_fortran --fks`. No FO or MC@NLO run has ever been made with grouping and the offload together.

**Goal (decided 2026-12-22).** `output --me_exporter=mg7` becomes the NLO default, with grouping on, and an mg7 output uses no generated Fortran matrix-element code: MadMatrix evaluates the real, the Born and the virtual numerator. The Fortran matrix elements stay available with `--me_exporter=fortran`, and they are the reference of every validation. The FKS driver and the MINT integrator stay in Fortran, and so may external reduction libraries written in Fortran (COLLIER, CutTools).

This plan has three parts:

- an implementation map: [what is where, and what runs today](#implementation-map)
- the [known issues](#known-issues-to-fix-first) to fix before switching grouping back on
- a phased [reactivation plan](#reactivation-plan) and the [validation campaign](#validation-plan) that gates the default switch

## Why reactivate

Measured on 2026-12-18 at `744a4a8858`, macOS arm64, Python 3.14, `loop_sm` with its default `p` and `j`.

At `generate` (the switch set on the class for the grouped column):

| Process | Born amplitudes (physical → grouped) | FKS real amplitudes (physical → grouped) | `generate` wall time |
|---|---|---|---|
| `p p > e+ e- [QCD]` | 8 → 2 | 24 → 6 | 2 s → <1 s |
| `p p > w+ j [QCD]` | 12 → 6 | 108 → 24 | 3 s → 1 s |
| `p p > e+ e- j [QCD]` | 24 → 6 | 216 → 24 | 25 s → 6 s |
| `p p > t t~ j [QCD]` | 25 → 7 | 237 → 30 | 34 s → 9 s |
| `p p > e+ e- j j [QCD]` | 116 → 11 | 612 → 45 | 629 s → 104 s |

At `output --me_exporter=mg7`, the ungrouped exporter already merges subprocesses with identical matrix elements (u/c, d/s, and u/d for tt̄ in QCD), so the directory gain is smaller:

| Process | Born P dirs (physical → grouped) | MadMatrix real libraries `PMM_*` (physical → grouped) |
|---|---|---|
| `p p > e+ e- [QCD]` | 4 → 2 | 12 → 6 |
| `p p > t t~ [QCD]` | 3 → 3 | 11 → 11 |

Grouping therefore saves generation time in every case, and directories, libraries and compile time where flavours have different matrix elements (electroweak couplings, CKM, several quark lines). For pure-QCD processes with one quark line it saves little at output. L1 measures the output-level gain for the whole process set, and L9 measures the runtime.

## Where things stand

| | NLO flavour grouping | MadMatrix real offload |
|---|---|---|
| Switch | class attribute `CommonLoopInterface._experimental_nlo_flavor_grouping = False` (`madgraph/interface/loop_interface.py:170`), outside options, saved config and cards | `output <dir> --me_exporter=mg7` (`madgraph/interface/amcatnlo_interface.py:1005`), then `nlo_real_backend` and `vector_size` in the run card (both hidden, `madgraph/various/banner.py:6371-6383`) |
| Default | off: `validate_model` reloads the model with physical flavours (`loop_interface.py:316-360`). This covers `[QCD]`/`[real=]`, `[virt=]` and loop-induced `[noborn=]` (`master_interface.py:248`) | `nlo_real_backend=fortran`, `vector_size=1`: no MadMatrix, no batching |
| Effect of flipping the switch alone | `apply_flavor_grouping` defaults to `True` (`madgraph_interface.py:4406`), so **every** NLO generation would become grouped | — |
| Last end-to-end validation | Oct 2026 on `feat-nlo-acceleration`: EE4B, DY and TTJ FO/MC@NLO against MG5aMC (PRs #286–#289), before 8 weeks of main merges | #512 thread, 2026-11-21, ungrouped only: 4 processes × CPU backends, 686,632 pointwise checks (12 above 1e-7), 3 cross sections against Fortran, H100 timings |
| Validation in CI | structural on every PR; numeric pointwise oracles mostly on push to main only | contract and probe tests on every PR; one CPU process (`u u~ > t t~`) numeric on non-draft PRs; CUDA tests not in CI; no HIP test; no cross section |

The commit and PR give no reason for the switch beyond "experimental". The known open items are in [Known issues](#known-issues-to-fix-first).

On this branch, Phase 1 replaces the class attribute with the session option `set nlo_flavor_grouping True|False` (default False). The table above describes main.

## Implementation map

"In use today" reads:

- **Default**: runs in every NLO output.
- **Trivial when off**: always compiled, with one-row tables when grouping is off.
- **Dev switch**: reached only with `_experimental_nlo_flavor_grouping` on main, or `set nlo_flavor_grouping True` on this branch.
- **Opt-in**: reached only with `--me_exporter=mg7`, plus `vector_size>1` for batching.
- **Dead**: not linked or not called.

CI keys:

- **U**: `unittest.yml`, every PR.
- **IO**: `IOtest.yml`.
- **A-PR**: acceptance job on non-draft PRs.
- **A-push**: push to main and fork PRs only.
- **A-main**: push to main and manual dispatch only.

### Generation (Python)

| Piece | How it works | Where | In use today | Tests / CI |
|---|---|---|---|---|
| Switch and physical-flavour reload | Unless the switch is set, a model with `merged_particles` is reimported with `apply_flavor_grouping` False. Multiparticles are mapped back to their physical members, and the generate line is kept. | `loop_interface.py:170`, `:316-360` | Default (the reload) | `test_nlo_model_reload` (U), `test_nlo_grouping_is_disabled_for_generation` (U) |
| Model capability check | Refuses grouping for models with Lorentz structures of more than two fermions | `core/base_objects.py:1464`, used at `loop_interface.py:382` | Dev switch | `TestNLOFlavorGrouping` (U) |
| Grouped loop generation | Closed fermion rings of merged particles are expanded into physical flavour cycles. Virtual flavour validity is set without tree-level trimming. | `loop/loop_diagram_generation.py:980` (`expand_merged_fermion_loops`), `loop/loop_helas_objects.py:599` | Dev switch | `GroupedPhysicalLoopTest`, `GroupedLoopCounterTermTest` (U) |
| Physical FKS flavour map | Each physical real row is mapped to its local real and underlying-Born rows, per FKS configuration. Pseudo-PDGs leaking into a physical row are an error. | `fks/fks_helas_objects.py:824` (`get_fks_flavor_map`), `:852`; `fks/fks_common.py:199` (`physical_fks_processes`) | Dev switch (no `flavor_class` when off) | `testFKSHelasObjects` (U); `:1051` compares grouped and ungrouped sector coverage |

### Export (Fortran writers and templates)

| Piece | How it works | Where | In use today | Tests / CI |
|---|---|---|---|---|
| `fks_info.inc` flavour tables | `REAL/BORN/VIRTUAL_FLAVOR_INDEX_D`, `HAS_PHYSICAL_FKS_CLASSES`, `BORN_FKS_MAP_D`, `NBORN_FLAVOR_CONFIGS`, `HELFILTER_PER_VIRTUAL_FLAVOR` | `iolibs/export_fks.py:4473` (filled at `:4525-4596`); `template_files/fks_info.inc:4-52` | Trivial when off (indices 1, virtual 0, `HAS_PHYSICAL_FKS_CLASSES=.false.`) | `TestGroupedFKSMetadata` (U), `IOExportFKSTest` goldens (IO, grouped layout) |
| Writer paths used only with grouping | per-flavour `IDEN` (`flavor_den_factor_setup`), per-class helicity configs, grouped PDF lines with mirror, extra-counterterm metadata, per-flavour real channels | `export_fks.py:2570`, `:2497`, `:5670`/`:5834`, `:2357`, `:2228` | Dev switch | IO goldens; `test_cmd_fks_standalone` grouped cases (A-PR/A-push) |
| Flavour-indexed Born, real and counterterm MEs | `FLAV_IDX` argument; Born cache keyed by `CALCULATED_BORN_FLAVOR` | `template_files/bornmatrix_splitorders_fks.inc:529,630-668`, `realmatrix_splitorders_fks.inc:307`, `born_cnt_splitorders_fks.inc:180` | Trivial when off | IO goldens; FKS standalone Born values (A-PR) |
| Grouped MadLoop virtual | `NVIRTUAL_FLAVORS` rows. `FILTER_FLAV_IDX` is a row k, -1 (per-row `HelFilter_<row>.dat`, PR #289) or 0 (filters off). Each P dir passes the rows it evaluates. | `loop/loop_exporters.py:1964`, `:2083`; `export_fks.py:3023`; `template_files/loop_optimized/loop_matrix_standalone.inc:138-151,610-639,848-899` | Trivial when off (one row, `FILTER_FLAV_IDX=1`) | `test_cmd_madloop` grouped-virtual oracles (A-push) |

### Runtime (Fortran, `Template/NLO/SubProcesses`)

| Piece | How it works | Where | In use today | Tests / CI |
|---|---|---|---|---|
| FO sum over Born classes | Born flavours are summed (stratified) over `NBORN_FLAVOR_CONFIGS`. Physical FKS groups come from `setup_physical_fks_map`. This runs through the `*_buffered` kernels. | `driver_mintFO.f:476-512`, `:1168`; `fks_buffered.f` | Dev switch | none numeric end to end |
| MC@NLO Born classes | Born group count and `proc_map` per class. Link searches are limited to the class. S-events from different classes stop the run. | `driver_mintMC.f:975-980`, `:2495-2521`; `fks_singular.f:3749-3754`, `:6966`, `:7768`; `iproc_map.f:40-48` | Dev switch | none end to end |
| Virtual flavour selection | `virtual_flavor = VIRTUAL_FLAVOR_INDEX_D`. Helicities are summed explicitly only when there are several rows and no per-row filters. | `BinothLHA.f:120-124`, `:426-432`, `:1042`; `driver_mintFO.f:1411`; `driver_mintMC.f:612` | Dev switch | grouped-virtual oracles (A-push) |
| Pole check and standalone driver | `check_poles` cycles over Born classes. `check_sa_fks` takes `SELECTED_FLAVOR`. | `check_poles.f:166-176`, `:291-294`; `template_files/check_sa_fks.f:123-198` | Trivial when off | FKS standalone tests |
| Flavour-aware caches and weights | luminosity cache; `fks_flavor_class` and `born_flavor_class` per contribution | `fks_singular.f:2599-2730`, `:2484`; `weight_lines.f:17-18` | Default | indirectly, every NLO xsec test |

### MadMatrix real offload

| Piece | How it works | Where | In use today | Tests / CI |
|---|---|---|---|---|
| Output option | `--me_exporter=mg7` builds the `nlo_real` MadMatrix exporter next to the FKS exporter, with an isolated tree-only model pass | `interface/amcatnlo_interface.py:1005-1120` | Opt-in | `TestNLORealFortranOracle` (A-PR/A-push) |
| NLO real exporter | One `SubProcesses/PMM_B<born>_R<real>` per distinct real ME. `nlo_real_manifest.json` in the Born P dir, with rows from `get_fks_flavor_map(resolve_virtual=False)` and local→global order mapping. | `madmatrix/output.py:451`, `:584` (`generate_real_processes`), `:641-661` | Opt-in | unit `test_nlo_real_offload_contract` (U) |
| Flavour-indexed library | Every physical row is its own runtime flavour group, so there is **one flavour-indexed library per real ME**, not one per flavour. The fingerprint includes the flavours and the `nlo-real-all-local-umami15-v2` contract. | `madmatrix/model_handling.py:2262-2280`, `:3230`, `:3250-3264` | Opt-in | contract tests |
| Capabilities and fallbacks | A real ME that depends on μ_R beyond α_s stays in Fortran for every backend. CUDA/HIP need one squared order (`nampso<=1`). A failure on the first call means Fortran from then on; a failure later is `stop 1`. Diagram weights (real-channel jobs) come from the bridge since Phase 3b. A real ME that cannot return them (several amplitude orders with unit coupling blocks) keeps Fortran for those requests, decided at its first one. | `madmatrix/output.py:612-635`, `:825-842`, `:935-953`, `:1275-1281` | Opt-in | `test_grouped_qcd_ttx_production_scalar_and_fallback` (A-PR) |
| Build | `nlo_real.mk` (strict `-fno-fast-math`), `nlo_real_offload.mk`, `libnlo_real_bridge`, commonlib built once. Darwin/ELF rpaths. | `madmatrix/output.py:683`, `:723-782`, `:1344-1413`; `amcatnlo_run_interface.py:173`, `:6272-6282`; `Template/NLO/SubProcesses/makefile_fks_dir:374-380` | Opt-in | `test_madmatrix_build`, `test_nlo_real_commonlib_once` (U) |
| Bridge | `dlopen` per real ME. Checks UMAMI ≥1.5, the fingerprint and the orders. Unit `G_STRONG`/`G_EW`, with the powers restored per event. **One flavour per batch.** | `template_files/madmatrix/nlo_real_bridge.{h,cc}`; `.cc:149-182`, `:255-258`, `:263-291` | Opt-in | contract tests (U) |
| Fortran routing | `nlo_real_offload.f90` (`resolve_real_row`, `mg7_nlo_real_try`, `_try_batch`, `mc_provider_can_batch`). `real_me_chooser.f` is rewritten to route to the bridge, with `*_FORTRAN` as fallback. | `madmatrix/output.py:800-1340` | Opt-in | `test_nlo_provider_packing`, `test_nlo_real_diagram_weights` (U) |
| Run-time backend and widths | The backend is compiled in through `make_opts`/`nlo_real_backend.inc`. MC widths come from the job header. Restarts are tied to backend, widths and hashes. **Backend and `--nocompile` are checked on the MC path only.** | `amcatnlo_run_interface.py:6008-6062`, `:2194`, `:2206` | Opt-in | contract tests (U) |
| MC@NLO cohort batching | Independent MINT draws are grouped into cohorts, paused at real requests, packed into waves and scattered back. The memory cap is `MG7_NLO_BATCH_MEMORY_MIB`. | `driver_mintMC.f:227-278`, `:740-754`; `mc_native_cohort.f90:86-130`; `template_files/mc_native_provider_methods.inc:109-192`; `mc_native_provider_worker.f:26-82` | Default code path in `madevent_mintMC`; batches only when opted in with `vector_size>1` | `test_mc_batch_trace`, native MINT probes (U) |
| FO path | `madevent_mintFO` calls scalar `mint(sigint)`, giving one point per bridge call. The offload is linked in but **never batches** in FO. | `driver_mintFO.f:230`; `boost_to_frame.f:626-658` | Opt-in (width 1) | `TestNLOFrameRouting` (A-push) |
| Diagnostics | `MG7_MC_BATCH_TRACE` with `tests/acceptance_tests/mc_batch_trace.py`, `MG7_MC_REAL_ORACLE_PERIOD`, `MG7_MC_DECISIONS` record/replay, `MG7_MC_BATCH_PROFILE` | `dev/notes/native_mc_real_validation.md` | Opt-in, manual | manual only |

### Where grouping and the offload meet

| Piece | How it works | Where | In use today | Tests / CI |
|---|---|---|---|---|
| Flavour index | The request carries `real_flavor_index_d(row)`, and the bridge gets index−1 | `template_files/mc_native_provider_worker.f:56`; `madmatrix/output.py:1282-1283` | Both (trivial when ungrouped) | `grouped_qcd_ttx`, `grouped_mixed_wj` (standalone `--fks` only) |
| Batch compatibility | Packing requires the same row, evaluator, flavour, context, history and model epoch. `mc_provider_can_batch` refuses `flav /= row_flavour`. | `mc_native_provider_methods.inc:109-114`; `madmatrix/output.py:1150`, `:1193` | Both | `test_nlo_provider_packing` (U) |
| Scalar path | `mg7_nlo_real_try` trusts `REAL_FLAVOR_INDEX_D` and does not cross-check the manifest row flavour, unlike the batch path | `madmatrix/output.py:1031-1068` | Both | none |
| Manifest against local flavours | PDGs are compared only inside tests, not at output time | `tests/acceptance_tests/test_nlo_real_offload_contract.py:228`, `:1331` | — | A-PR/A-push |

### Dead or legacy code

- `driver_vec.f` is copied into every output but is not linked into `madevent_mintFO` or `madevent_mintMC`. It appears only in the compile-flag list at `makefile_fks_dir:154`. It stays for now: three tests compile or extract its routines (a header comment says so).
- `BinothLHA_vec` (`BinothLHA.f`, `BinothLHA_OLP.f`, `BinothLHA_user.f`, `BinothLHADummy.f`) has no callers. A comment says it stays until Phase 3b decides how batched virtuals are evaluated. The batched virtual of Phase 3d (decision 10) will have its own entry point, so this scalar copy has no planned use.

### Which combinations have been run, and where

| | Fortran reals | CPU offload (scalar / SIMD) | GPU offload (CUDA / HIP) |
|---|---|---|---|
| Ungrouped FO | main default; DY against MG5 3.8.0 (A-PR) | width 1 only, no batching; no cross-section test | not tested |
| Ungrouped MC@NLO | main default | #512 thread: DY, tt̄, DYJ, tt̄j timings; 3 cross sections against Fortran; 686,632 pointwise checks. Manual, not in CI. | H100 timings only; pointwise "pending"; not in CI; HIP none |
| Grouped FO | Oct 2026 on the feature branch (DY, TTJ, EE4B against MG5aMC); not rerun since the switch | **never run** | **never run** |
| Grouped MC@NLO | Oct 2026 as above; not rerun | **never run** (standalone ME only: `grouped_qcd_ttx`, A-PR) | CUDA tests exist, not in CI; HIP none |

## Known issues to fix first

| # | Issue | Where | Notes |
|---|---|---|---|
| K1 | **Fixed 2026-12-22 on this branch.** A grouped virtual rebuilt each flavour-seeded loop-wavefunction chain from the cut in every loop diagram, ran the update of a guarded loop wavefunction for every row, and so lost the DP and MP terminal updaters. Speed only: no wrong result was known. | `iolibs/helas_call_writers.py` (`LoopWavefunctionState`, `get_coef_construction_calls`, `get_wavefunction_call`), `loop/dp_terminal_proof.py` (`split_flavor_guard`), `loop/loop_exporters.py` (the DP and MP terminal checks) | History: a #512 review nit. Phase 0 saw the duplicate DP producer of `p p > w+ [QCD]`. Phase 2 built a diagram's own chains once. Phase 3d's step 0 reopened it: shared prefixes were still rebuilt in every diagram (+11–16 % updates in tt̄+j, +28–45 % in e⁺e⁻jj); the four-quark e⁺e⁻jj virtuals ran unguarded updates on undefined `COEFS` and kept dense DP updaters; 17 grouped virtuals kept dense MP updaters. Fix: the writer follows what each `WL` and `LOOP_FLAVOR` slot holds across diagrams and batches. It re-emits only what a seed changes: only the `LOOP_FLAVOR` assignment when only the flavour differs, and the seed only when something reads it. Every update carries its vertex's guard. The generator raises if a reader runs for rows where its writer does not. Both terminal checks read the guard, and accept a full producer written again with the same shape (never a private one). Results: repeated writes drop to zero (163 → 0 in `q q > e+ e- q q`, 152 → 0 in MC@NLO `p p > t t~ j`), except where the seed changes: `z > q q~ g` keeps 4 of 56. Those seeds are equal at run time, but the writer compares seeds by their text; a seed key that follows a tree wavefunction's flavour to its external leg would remove such rebuilds (mostly an electroweak-virtual gain). Every grouped virtual checked gets the DP and MP terminal updaters. Pointwise, DP agrees within 4e-12, the rounding of the diagonal updater (bit-identical with `loop_optimized_tensor_ops False`), and QP is identical. In MC@NLO `q q > e+ e- q q`, `check_poles` passes 20 of 20 points before and after, and the finite part agrees within 2.1e-12. IOTest drift: the 8 coefficient files of `IOExportFKSTest/test_ppw_fksall` and `test_wprod_fksew` that already drift since Phase 2 (goldens not updated). An adversarial review with mutation testing found no defect. It found paths no test reached; tests now cover them: a rebuilt diagram records only what it emits, a guarded terminal keeps its updater and guard, each guarded private MP call gets its own IEEE capture (now `capture_mp_terminal_entry`), and both row checks raise. It also found K19, which predates K1. Details: validation notes, "K1: shared loop-wavefunction prefixes and guarded updates". |
| K2 | **Fixed in Phase 2 on this branch.** The scalar offload path did not cross-check the row flavour, and manifest rows were not checked at output time | `madmatrix/output.py` `check_manifest_rows`, `mg7_nlo_real_try`, `mg7_nlo_real_try_batch` | Both entries now decline, to the Fortran ME, a caller flavour that is not the row's, as `mc_provider_can_batch` does. Output refuses a row whose real ME is unknown, whose flavour index is out of range or disagrees with its Fortran index, or whose PDGs differ from that flavour row of the library. Every row of the Phase 0 outputs (12 P dirs) passes. |
| K3 | One flavour per batch, and batching per FKS row. A grouped P dir splits its real requests by flavour, so batches may be smaller than in the ungrouped output. | `nlo_real_bridge.cc:251-259`; `mc_native_provider_methods.inc:109-114` | Measure occupancy first (L9). The bridge already sends UMAMI a per-event flavour array, and only the guard at `:257` and the packing key enforce one flavour. Lifting them needs MadMatrix kernels that accept mixed flavours within one SIMD vector or GPU page; check that first. Phase 0: grouped DY batches have mean width 2.56 against 7.34 physical (V=16, `FKSExplicitSum` off); tt̄ is unchanged. |
| K4 | Fallbacks are per real ME: GPU with several squared orders, and μ_R dependence. Under grouping a fallback covers every flavour of that ME. | `madmatrix/output.py:612-635`, `:825-842` | Document. Mixed QCD–QED reals stay CPU-only on GPU runs. |
| K5 | **Fixed on this branch (2026-12-18).** `FKSExplicitSum` is `.true.` by default since #397 (2026-11-10), and on main it stops with more than one Born class, so every grouped MC@NLO run fails at grid setup. | `driver_mintMC.f` `setup_proc_map`; `Template/NLO/Cards/FKS_params.dat` | The fix collapses `proc_map` per Born class instead of into one list: one explicit list per `BORN_FLAVOR_INDEX_D` value, the first soft sector of each class as owner, the `ini_fin_fks` split kept. MINT samples the class with `get_MC_integer`, and the existing Born and real normalisations apply. Validated on DY and tt̄ (grouped against physical within 1.7σ, physical runs byte-identical, oracle and trace pass) with the unit test `test_grouped_explicit_sum_stays_within_born_class`. It lifts grouped tt̄ batches from width 4.3 to 11.1 but grouped DY only from 2.6 to 4.1, so K3 is still needed. |
| K6 | **Fixed in Phase 2 on this branch.** Backend and `--nocompile` consistency was checked only for `madevent_mintMC` | `amcatnlo_run_interface.py` `check_real_backend` | FO and MC@NLO now share the check: a non-Fortran backend needs an `--me_exporter=mg7` output, and `--nocompile` needs executables compiled for the run-card backend. Independent of grouping. |
| K7 | **Fixed in Phase 2 on this branch.** Cluster staging of `reweight_xsec_events` copied `libmc_born_support` but not `libnlo_real_bridge` | `amcatnlo_run_interface.py` `run_exe`, `getIO_ajob` | Confirmed: for an mg7 output, `reweight_xsec_events` links `@rpath/libnlo_real_bridge.so` with `@loader_path` in its rpaths. So do `madevent_mintFO` and `madevent_mintMC`, which `getIO_ajob` also staged without the bridge. Both now stage it next to the executable. Independent of grouping. |
| K8 | Main changes since 2026-11-19 that were tested only with physical flavours | #594/#595 (DP-terminal updates), #596 (`-fno-automatic` reals), #581/#602 (lepton cuts on FKS and hardest Born leptons), #613 (reweighting info labels), #658 (soft-eikonal NLO reweighting keyed by flavour), `FPTYPE=dd` | Cover in Phase 0 and in L8. |
| K9 | **Fixed in Phase 1 on this branch:** an unsupported model is reloaded with physical flavours, with an info line. Models with four-fermion operators are refused when grouping is on | `core/base_objects.py:1464`, `loop_interface.py:382` | Today this is an error. Once reactivated, fall back to the physical reload with an info message. |
| K10 | No user documentation or UpdateNotes for #512, the offload or the switch | `madmatrix/README.md:5-53` only | Needed before the default switch. |
| K11 | Flavour masks above 64 groups need several words | `madmatrix/model_handling.py:4924` | Cover with a large-group process in L10. |
| K12 | **Fixed in Phase 2 on this branch.** Stale docstring: `test_calculate_xsect_nlo_dy_vs_mg5` said grouping is the default | `tests/acceptance_tests/test_cmd_amcatnlo.py:779` | Trivial. |
| K13 | A grouped P dir makes each physical real flavour its own FKS configuration. The physical exporter instead evaluates one real ME per FKS pair and sums the flavours with identical MEs through the PDF luminosity (`IPROC`). Grouped `gg_ttx` has 44 FKS configurations against 12, and grouped tt̄ sends about twice the real requests of physical. | grouped FKS export (`REAL_FLAVOR_INDEX_D`, `FKS_FLAVOR_CLASS_D` in `fks_info.inc`) | Not a correctness issue, but it makes grouped NLO slower than physical (DY+j 0.37 to 0.65 of main). Decided 2026-12-21: fixed before Phase 4, 3c and 3d; see "K13: one FKS configuration per flavour class". |
| K14 | **Fixed on this branch (2026-12-18).** The grouped CPU SIMD oracle tests skipped on macOS and on arm64: `_host_simd_backends` read only `/proc/cpuinfo` and knew only x86 flags, although `simd_128` (NEON) works there | `tests/acceptance_tests/test_nlo_real_offload_contract.py` `_host_simd_backends`, `_host_cpu_flags` | arm64 and aarch64 now give `simd_128` (width 2), as `madmatrix.mk` does; macOS x86 reads `sysctl machdep.cpu`. The three tests run and pass on macOS arm64. |
| K15 | **Fixed on this branch (2026-12-20).** The FKS pair list of a grouped sector (`FKS_J_FROM_I_D`, the S-function denominator) came from the merged real, so it paired quarks of different flavours (u u~ > e+ e- d d~ had (d, u) and (d~, u~)). Every S function of such a row was too small away from the limits: grouped p p > e+ e- j was 2.3 % low, at fixed order and MC@NLO. The soft and collinear tests cannot see it | `export_fks.py` (fks_info lines, MC-history pairs), `born_support.py` (`allowed`) | `fks_common.physical_fks_j_from_i` keeps only pairs whose legs of one merged group have one flavour. All 175 physical reals of p p > e+ e- j now have their ungrouped pair list. Affects every grouped process with four-quark (or same-group lepton) reals: the jet rows, not DY or tt̄. Notes "Grouped jet rows: flavour-blind FKS pair lists". |
| K16 | **Fixed on this branch (2026-12-21).** The grouped MadLoop virtual of a row with two quark flavours was wrong: loop amplitudes skipped the flavour check (u d > u d kept two crossed boxes, and the virtual tables held every flavour product, 16 rows for q q~ > w+ w- instead of 4), a loop group was reduced only for the rows of its first loop, and the loop parts kept the identical-particle factor of the representative row (half the value for u d > u d). Grouped four-quark directories (EE+2j, tt̄+2j) failed the pole check and stopped at run time | `loop_helas_objects.py` (`LoopHelasAmplitude`), `helas_call_writers.py` (loop-group reduction call), `loop_matrix_standalone.inc` (`IDEN`) | `LoopHelasAmplitude.propagate_flavor_tag` follows the flavour around the loop; a group's reduction is guarded with the union of its loops' masks; grouped virtuals multiply by `BROKEN_SYM(FLAVOR)`. Grouped d u > d u equals ungrouped u d > u d; grouped q q > e+ e- q q passes the pole check 20/20. Ungrouped outputs unchanged. Notes "Grouped four-quark virtuals". |
| K17 | **Fixed on this branch (2026-12-21).** The grouped NLO lost physical FKS sectors when two legs are the same merged particle with different flavours, for two reasons. (1) The flavour dedup of a matrix element sorts the initial legs as well as the final ones (`HelasMatrixElement._flavor_candidate`), so the Born of `qb qb > e+ e- qb qb` (qb = d~ s~) kept `d~ s~` and dropped `s~ d~`. At LO a mirror process covers the swap; NLO has none. (2) `FKSProcess.find_reals_to_integrate` removes an FKS pair that equals another one up to identical legs, and it compares merged legs: the gluon next to the first or the second final qb counted as one pair, which is right for d~ d~ > d~ d~ g but drops the gluon next to the final d~ of d~ s~ > d~ s~ g. The real rows that lost their Born row were left out of the map without a warning (`get_fks_flavor_map`). Fix: the NLO Born, virtual and extra-counterterm matrix elements keep the incoming order (`ordered_initial_flavors`, an instance policy like `enumerate_all_flavors`; MadLoop's `born_matrix.f` copies it from the virtual, else `check_poles` stops on 'no Born row for virtual flavor'). A merged-level duplicate that moves a leg between legs of a merged particle with several flavours is kept and marked `merged_symmetric`; `FKSHelasProcess.unique_physical_sectors` drops its rows whose physical sector (real row, i and j legs) another configuration has, and raises if a sector is counted twice or if a real row with a Born row (up to the order of the incoming and final legs) ends up in no configuration. The FKS symmetry factors were already per configuration, from the physical rows. Checks: qb qb has the 22 ungrouped sectors (15 before); EE+2j has 1450 = 1450 sectors, none differing (140 before); fixed-order LO on nic6 grouped 0.1841 ± 0.0001 pb, ungrouped 0.1839 ± 0.0003 pb (0.1399 before); the FKS IOTests give the same output as K13. Unit tests `test_grouped_fks_sectors_with_two_flavours_of_one_merged_leg` (with both guard cases) and `test_grouped_madloop_born_keeps_both_incoming_orders`. NLO fixed order on qb qb cannot check K17: the process is not infrared safe (validation note, "qb qb at NLO: not infrared safe"). On qb qb the K17 checks are the LO above and the FKS tables, whose 22 physical sectors match the ungrouped ones with the same pairs, factors, rows and partner lists. The NLO check is the EE+2j rebuild. | `HelasMatrixElement` flavour dedup, `FKSProcess.find_reals_to_integrate`, `FKSHelasProcess.get_fks_flavor_map`, MadLoop `write_bornmatrix` | Grouped cross sections were low for every process with two legs of one merged particle and different flavours: EE+2j, tt̄+2j, W+2j, jj. DY, DY+j, tt̄ and tt̄+j were unaffected. The grouped EE+2j and tt̄+2j cells of the K16 rerun predate the fix and are biased low. |
| K18 | **Fixed on this branch (2026-12-21).** Grouped fixed-order NLO of `qb qb > e+ e- qb qb [QCD]` crashed in the virtual, inside COLLIER, after a few iterations: SIGSEGV in `TNten_cll` (called from `COLLIER_interface.f`), or `free(): invalid size` before K17, so K17 did not cause it. Cause: COLLIER's global cache replays, in every event, the sequence of tensor-integral calls of its first event, and all flavour rows of a grouped virtual shared one cache set per process. The flavour mask (`BTEST(mask, ACTIVE_VIRTUAL_FLAVOR_INDEX-1)` around each loop call) makes that sequence depend on the row, and MadLoop only reset the cache on a change of helicity, split order, COLLIER mode or CT mode. A run with `COLLIERGlobalCache=0` went through the grid step that every cached run had crashed in. Fix: one COLLIER cache set (main, UV, two IR) per virtual flavour row, when the virtual has a flavour mask (`collier_flavor_slots`; without a mask all rows make the same calls and share one set). `COLLIER_FLAVOR_SLOT()` gives the set of the active row; cache numbers are `((UNIQUE_ID-1)*MAXCOLLIERSLOTS+SLOT-1)*N_CACHES+k`; the call counters are per set; `SET_COLLIER_GLOBAL_CACHE` switches to the set of the row; `global_specs.inc` has `MAXCOLLIERSLOTS` and COLLIER's cache system (`MadLoopCommons.f`) is sized with it. An unused set costs COLLIER only its bookkeeping (its tensor storage is shared and grows with use). Ungrouped output is unchanged (one set). Unit test `test_collier_cache_sets_follow_the_virtual_flavour_row` (fails when the rows share a set); the COLLIER fixtures of `test_collier_cache_layout` and `test_loop_poles` follow the per-set counters. No IOTest golden holds the changed files. NLO fixed order on qb qb with the cache on: the grouped run went through the grid step (0.820 ± 0.030 pb, the same as with `COLLIERGlobalCache=0`), the first refining step and six hours of the second with no crash and no cache warning. Its comparison with ungrouped was stopped on 2026-12-22 (nic6 209909 and 210088 cancelled), because qb qb is not infrared safe. | `COLLIER_interface.inc`, `MadLoopCommons.inc`, `LoopProcessExporterFortranSA.set_virtual_flavor_replace_dict_entries` / `write_COLLIER_interface` / `write_global_specs` | Every grouped virtual with a flavour mask that runs COLLIER with its global cache (the default): random crashes or memory corruption in fixed order. The grouped MC@NLO cells of the K16 rerun did not crash, but used the same shared cache. |
| K19 | **Fixed 2026-12-22 on this branch (`1f1a3c1130`, on top of K1).** A non-merged spin-1/2 cut now has flavour index 1 in both loop writers (`_loop_cut_flavor`: `LOOP_FLAVOR(16)=1` in the optimized output, the cut seed in the non-optimized one, which did not even build before: "Cannot resolve the default-loop flavor for merged coupling FLV_6"); a merged cut that no closing segment seeds and whose flavour a coupling or a forbidden-flavour condition reads now stops the output (`_check_loop_cut_flavor_is_set`). Grouped b row = ungrouped `z > b b~` to all printed digits in DP, 3e-15 in MP; `g q > q z` within 6e-15; the QCD virtuals are bit-identical; only IOExportFKSTest `test_wprod_fksew` drifts further (four files, `=LOOP_FLAVOR(0)` → `=1`). New acceptance oracle `test_grouped_ew_virtual_top_loop_matches_ungrouped` (q = u d b, top loop). Phase 3d's C++ numerator needs the same rule (it refuses the shape today). Details in the validation notes, "K19". Original finding: Found 2026-12-22 by the K1 review; predates K1 (identical numbers before and after). In a grouped electroweak virtual, a loop diagram whose cut is a particle that is not merged (the top), and whose first vertex has no external fermion (an external Z or gluon), sets its first loop flavour by copying `LOOP_FLAVOR(cut)`: `LOOP_FLAVOR(16)=LOOP_FLAVOR(0)`. A non-merged cut is never seeded, so the copy reads whatever the last merged-cut seed left. In `z > q q~ [virt=QED]` with q = u d b, that is `GET_FLV_PARTNER(FLV_7,W(3)%FLV_INDEX,.FALSE.)`, which is 0 for the b row. The next vertex's t-b-W coupling `GET_FLV_COUPLING_VALUE(FLV_6,LOOP_FLAVOR(16),...)` is then 0, so the b row loses its top-W and top-Goldstone loops: finite part −87.086 against −99.305 ungrouped, single pole −2.9373 against −3.0239. The Born and the d row agree. Setting that copy to the top's index (`=1`) by hand reproduces the ungrouped b result to all printed digits. `g q > q z [virt=QED]` with q = d b has the same shape (diagram 42). | `iolibs/helas_call_writers.py`: `_loop_flavor_mother` (falls back to the cut), `_open_loop_flavor_seed` (seeds only a merged cut) | Wrong grouped EW virtuals for any row whose loop runs through a non-merged particle reached from a boson-first vertex; QCD virtuals are not affected. The grouped QED oracles (`test_grouped_nlo_qed_virtual_values_all_physical_rows`) use `loop_qcd_qed_sm_Gmu_4FS` without b, so no top-W loop. Fixed, with an oracle with b and a top loop (above). Reproduction kit `~/Documents/mg7_k1_pointwise/k19`; details in the validation notes, "K19". |
| K20 | Found 2026-12-22 by the K13 cost check. Grouped MC@NLO loses the Born and real caches, for two reasons. (A) `helicity_matrix_metadata` marks every matrix with a flavour-mapped coupling non-homogeneous, and `explicit_helas_dependencies` rejects the flavour-matrix HELAS routines (their `TYPE(FLV_COUPLING)` argument). So an output whose Born has flavour-mapped couplings (Z and photon: DY+j, EE+2j) gets exact model-state keys (`exact_compact_state`). Every new α_s, nearly every request with a dynamic scale, then resets the Born and real helicity filters (all helicities summed) and flushes the Born amplitude cache. (B) The Born provider looks up cached amplitudes only for the same FKS sector, not for the same Born flavour row, so the sectors of one point no longer share one Born evaluation. Per integration point, grouped against main: Born ×10.7 and ×19.3, real ×5.6 and ×6.4 (DY+j, EE+2j). tt̄+j is certified and has only (B): Born ×2.7, real ×1.0. Cost only: a hand patch of both gives the same cross sections. | `madgraph/iolibs/born_support.py`: `helicity_matrix_metadata`, `explicit_helas_dependencies`, `provider_adapter` | Before 4a; see "K20: grouped Born support caches". **Fixed on this branch (2026-12-23):** (B) by step 3, (A) by merging PR #690, which is still open against main. It explains the 0.48, 0.41 and 0.84 of the K13 cost check. |
| K21 | **Fixed on this branch 2026-12-24** by merging PR #693, still open against main. Found 2026-12-23 by the review of the PR #690 merge. The Fortran Born kept a helicity when its squared sum is not exactly zero at the point where the filter is learned. A helicity whose diagrams cancel (the equal-helicity rows of `q q~ > a g`) gives rounding noise or an exact 0 there, depending on the point. When it is dropped the Born is unchanged, but its diagrams leave `AMP2`, the channel weight. NLO+PS runs one job per channel and each learns its own filter, so the weights of the jobs need not add up to 1. | `bornmatrix_splitorders_fks.inc` (the learning in `SBORN_SPLITORDERS_NTRY`), read by `include_multichannel_enhance` | Fortran NLO+PS outputs certified `homogeneous_G`: every ungrouped one, and since the merge the grouped ones. mg7 outputs are not concerned, fixed order only above 20 channels. Photon + jet: 8 % of the jobs, weight off by up to 0.12, odd in cos θ, so it cancels in the total rate; a few per mille on rapidity shapes, estimated. The filter now learns from the diagrams (non-zero `RET_SAVEAMP`) instead of the sum; it moves IOTest goldens. Validation notes, "PR #690 merged here". |
| K22 | **Fixed 2026-12-24 on this branch (`056bc74a0b`).** Found by the comparison of grouped and ungrouped NLO+PS events of DY+j ("before 4a"). A grouped output wrote merged codes (81, 82, …) for the propagators of its topologies, while the external legs have physical codes. The shower-scale clustering compares the two. It recognised no QCD splitting and took the hard scale: too few H events and a wrong `SCALUP` (mean in DY+j 77 GeV instead of 45, e⁺e⁻+2j 70 instead of 36). | `iolibs/export_fks.py` (`get_configurations`, `get_row_propagator_ids`, `write_configs_and_props_info_file`), `core/helas_objects.py` (`get_physical_propagators`); `row_topologies.inc`, `cluster.f`, `chooser_functions.f`, `add_write_info.f` in `Template/NLO/SubProcesses` | Every grouped NLO+PS output with QCD partons in the Born. **Total rates do not show it**, so 4a now compares events too. Each flavour row has its own propagator codes and its list of vanishing diagrams; a row without any integration channel stops the output. Validation notes, "K22". |
| K23 | **Fixed 2026-12-24 (`07c9f706b1`).** `initial_states_map.dat` of a grouped output held merged codes. PineAPPL would have stopped, and an `lpp=0` event header would have had beams 81. | `fks/fks_helas_objects.py` (`get_initial_states`) | Not tried in a PineAPPL run. |
| K24 | **Fixed 2026-12-24 (`cde0508f9e`).** A grouped `[LOonly=]` output had one fake FKS row without flavours and stopped with "NOT ENOUGH POINTS PASS THE CUTS". These processes now use physical flavours. | `interface/loop_interface.py` (`nlo_flavor_grouping_kept`) | The model then stays physical for the later `generate`s of the session (speed only). |
| K25 | **Fixed 2026-12-24 (`4cf541352a`).** Labels that leave out members of a merged group lost real sectors: `p p > w+ j` without b in p and j had 140 of 152, `p p > z j` with only g, u and c in p and j 116 of 152. A real shared its amplitude with any real of the same merged codes, whatever flavours its legs allow. | `fks/fks_common.py` (`real_amplitude_identity`) | Complete labels and single-flavour processes were right. |
| K26 | **Fixed 2026-12-25.** Grouped `u d > u d [QCD]` stopped at output: "No virtual flavor row for physical Born [2, 1, 2, 1]". `to_legs` dropped the flavours that each leg allows, so the virtual had every row of the group (25 instead of 1), in its own order of the final legs. | `fks/fks_common.py` (`to_leg`) | A stop, not a wrong number. Labels with a part of a group stopped as well (`u q > u q`, q = u d; `q u > q u`, q = u d s). The virtual now has the rows of the Born (the user's decision, 2026-12-25; until then the FKS virtuals were to stay as they were). It needs the symmetry factor of a virtual with one row (`BROKEN_SYM`) |
| K27 | **Fixed 2026-12-24 (`e72463d519`).** The links between Born and real channels numbered the diagrams before those that vanish for every row of the group were dropped. H events took the resonances of another diagram; `u u~ > e+ e- mu+ mu-` stopped in NLO+PS. | `fks/fks_helas_objects.py` (`FKSHelasProcess.finalize`) | Only outputs that drop diagrams. DY+j, W+j, Z+j, e⁺e⁻+2j, tt̄+j and tt̄+2j were right. |
| K28 | **Fixed 2026-12-24 (`f8f596a007`).** Wrong rate: `u u~ > lp lm lp lm` (`lp = e+ mu+`, `lm = e- mu-`) was 54 % too large. `gensym` dropped channels by the symmetry of identical particles that only one row of the directory has. | `Template/NLO/SubProcesses/symmetry_fks_v3.f` (`check_swap`) | With QCD corrections only leptons are concerned. 4a's process list needs one such process. |
| K29 | **Fixed 2026-12-24 (`ca047aa48a`).** CKM matrix: a gluon could split into two flavours of one merged group. `g u > w+ j` had 32 sectors instead of 24, `p p > w+ j` stopped. | `fks/fks_common.py` (`map_real_to_born_pdgs`) | `loop_sm-ckm` |
| K30 | **Fixed 2026-12-24 (`71e6670b2b`).** `p p > z j QCD^2=2 QED^2=2 [real=QED]` in `loop_qcd_qed_sm` with five massless flavours stopped at output: a real class covered a part of its Born class. | `fks/fks_helas_objects.py` (`get_fks_flavor_partition`) | The Born rows of a class now have the same real emissions. The grouped output then has the configurations of the ungrouped one. |
| K31 | **Fixed for the common case 2026-12-24 (`6ea8bae3e8`).** Labels can give two Borns the same physical flavours (`e+ e- > bb j`). A Born without flavours of its own is left out. **Fixed for the rest 2026-12-30.** If two Borns share only some of them (`p p > bb j` with a b quark in the proton), the later one leaves the common rows to the earlier one. | `fks/fks_base.py` (`FKSMultiProcess.generate_all`) | Nothing before Phase 5: what is still refused (K36) stops without grouping too. |
| K32 | **Fixed 2026-12-24 (`71e6670b2b`).** Wrong rate without a message: single top (`p p > t j $$ w+ w-`) was 1.8 % low at NLO. The S-functions had pairs (i, j) without a physical Born: `g u > t d b~` had the pair (d, g), but `u b~ > t d` has no diagram. | `fks/fks_common.py` (`physical_fks_j_from_i`), `fks/fks_base.py` (`find_fks_j_from_i`) | Also `p p > z j` with p = g u c u~ c~, and tt̄j with p = g u d u~. The soft and collinear limits do not show it. L1 now compares the pairs. |
| K33 | **Fixed 2026-12-24 (`9b54471fbb`).** Two rows with different matrix elements shared an FKS configuration: `e+ e- > u u~ b b~` and `d d~ b b~`. `q q~ > z b b~` stopped. The key of a row dropped the couplings of a diagram that vanishes, also for later diagrams that use its wavefunctions. | `fks/fks_helas_objects.py` (`tree_coupling_key`) | Four-quark Borns with an electroweak boson |
| K34 | **Fixed 2026-12-24 (`71e6670b2b`).** The quark of a label took the antiquarks of the label too. With `aa = u d c s b b~`, `e+ e- > aa j` lost all flavours but b. | `core/diagram_generation.py` | Incomplete labels only |
| K35 | **Fixed 2026-12-24 (`71e6670b2b`).** Two Borns with the same flavours in another order of the final legs were both kept: `z > bb j` gave twice the width. The same with a Born that has complete labels (`g q > x jb`). | `fks/fks_base.py` (`has_new_flavors`) | Incomplete labels only |
| K36 | **Fixed 2026-12-24 (`71e6670b2b`).** Two process lines with common flavours (`e+ e- > j j` and `add process e+ e- > b b~`) counted them twice. Common flavours are now left out, since 2026-12-30 also if the second line has new ones too (K31). It stops if the reals of a common Born have other S-functions in the two lines (`u u~ > z g`, then `p p > z j`). | `fks/fks_base.py` (`FKSMultiProcess.add`) | The ungrouped output always combined them, but in the last case, where it stops too |
| K37 | **Fixed 2026-12-24 (`f601f2729e`).** `p p > w+ w- h h` was 30 % low. `gensym` matches the channels with the amplitudes of the first flavours. Those of the other flavours are all zero there, and became one channel. | `Template/NLO/SubProcesses/symmetry_fks_v3.f` | Needs identical particles that are not FKS partners. 4a's process list needs one such process. |
| K38 | **Fixed 2026-12-24 (`5d30db9856`).** A grouped decay into quarks (`w+ > j j`) stopped with 'wrong number of PDF rows'. | `iolibs/export_fks.py` (`get_grouped_pdf_lines_mir`) | W and Z widths agree with the ungrouped ones |
| K39 | **Fixed 2026-12-24.** Fixed-order FxFx in a grouped output: the counterevents had the scales of the real event, and the clustering cache of the reals compared the momenta only, not the flavour row. | `driver_mintFO.f` | **A wrong rate.** The launch question refuses fixed-order FxFx, but `bin/calculate_xsect NLO -f` runs it. `p p > e+ e- j [real=QCD]`, ickkw = 3, one directory: 139.8 ± 1.6 pb instead of 201.0 ± 2.0 (211.9 ± 1.8 before K22). With both fixes 204.7 ± 2.2 |
| K40 | **Fixed 2026-12-24.** The diagram that stands for a group of recoil histories could vanish for the flavour row. The MC counterterms then had another starting scale than the S events. | `resonance_histories.f` (`native_recoil_groups`) | Only with `MCExplicitKLSum=.true.` A vanishing diagram now belongs to no group |
| K41 | **Fixed 2026-12-30 (`cbb4f19a95`).** An extra counterterm whose legs are in another order than the Born stopped at generation (`q qx > jj jj QED^2=4 QCD^2=4 [real=QCD]`, jj = g a), without grouping too with `--me_exporter=mg7` (`g u > u g g QCD^2=6 QED^2=2 [real=QCD QED]`). The amplitude of the counterterm sorted its legs; `ij`, the momenta and the flavour rows follow the Born. The counterterm now keeps the order of the Born. | `fks/fks_base.py` (`generate_reals`, `set_extra_counterterms`), `fks/fks_common.py`, `fks/fks_helas_objects.py` | A stop, not a wrong number: the ungrouped Fortran counterterm was right. |
| K42 | **Fixed 2026-12-24.** The MadMatrix library of an extra counterterm was averaged with the identical-particle factor of its own process, not of the Born: 96 instead of 192 for `g u > u g g`, a collinear ratio of 0.5. With and without grouping. | `madmatrix/output.py` (`_nlo_extra_sectors`), `iolibs/born_support.py` (`madmatrix_extra`) | **Wrong counterterm** with `--me_exporter=mg7`. The Fortran Born of the counterterm has a defect of its own, the double division of PR #679 (open). |
| K43 | **Fixed 2026-12-24.** A label with a part of a merged group on one beam only (`q u > q u [QCD]`, q = u d) stopped: "Physical FKS sector … has no configuration". The check of K17 took an incoming order that no process asks for as a lost sector. | `fks/fks_helas_objects.py` (`unique_physical_sectors`) | A stop, not a wrong number. With a virtual, about half of these labels also needed K26 |
| K44 | **Fixed 2026-12-24.** A second `[QED]` process of a session stopped with a TypeError. The loops of the first one register the vertices of physical flavours in the model, and the FKS splittings of the second used them next to the merged ones. | `fks/fks_common.py` (`find_pert_particles_interactions`) | Grouped only. A stop, not a wrong number |
| K45 | **Fixed 2026-12-24.** Grouped fixed order: when the collinear counterevent passed the cuts and the soft one did not, the collinear terms missed the multi-channel factor and were counted in every channel. The ungrouped branch had the fix since `cd5460fb80`. | `driver_mintFO.f` (`sigint`) | **A wrong rate**, only for lepton beams with rapidity or angular cuts and more than one channel. Found by reading, checked with a unit test, not with a rate |
| K46 | **Fixed 2026-12-24.** A grouped mg7 output with an extra counterterm stopped with a `ColorBasisError` (`q qx > a jj QED^2=6 QCD^2=2 [real=QCD]`, jj = g a). The process of the counterterm kept the legs that the grouped Born had cached. | `fks/fks_base.py` (`generate_reals`) | A stop, not a wrong number. The grouped case of K42 was only reached with this fix: the counterterms then agree with Fortran point by point (factors 2/1, 2/2 and 1/1) |
| K47 | **Open (found by Phase 4a, 2026-12-25); a stop.** `launch` of a `standalone_fortran --fks --limits` output answers the limit test for 50 FKS configurations only, and dies when a directory has more: `q q > z q q QED=1 [real=QCD]`, q = u d s c b, `loop_sm-no_b_mass`, has 58 when grouped | `launch_ext_program.py` (`limits_input`) | Runs from the aMC@NLO interface are not affected |
| K48 | **Fixed (found by Phase 4a, 2026-12-25; silent, also at LO on main and in all releases, where grouping is the default).** Forbidding one member of a merged group has no effect: `g q > z q / b` and `p p > z j / b` (`sm-no_b_mass`) keep the b rows, which the ungrouped generation drops; `g q > z q g $$ b` keeps 8 diagrams for b instead of 3 | `diagram_generation.py` (`forbidden_particles`, `forbidden_s_channels`): the forbidden code is compared with the merged one | PR #701 to main (`0143bdf471`): the amplitude is split, the flavours with the same diagrams stay grouped. Merged here as `761575ca97`, with a refusal of such restrictions at NLO with grouping on (`Process.check_nlo_flavor_restrictions`), because an NLO process can not be split. Whole groups (`$$ u d s c b`) work at NLO |
| K49 | **Fixed 2026-12-25 (`b84c6a5d7e`, found by Phase 4a).** The loops of a group were reduced with the momenta of the group's first loop, which are not computed for every row, and a loop was kept for all rows of its diagram's counterterms. `p p > w+ j` with `loop_sm-ckm` stopped for u s~ and c d~, and its virtual was up to 30 % off behind that stop; `u q > u q [QCD QED]` never returned for u d > u d, without the CKM matrix | `helas_call_writers.py` (`get_loop_group_reduction_calls`), `loop_helas_objects.py` and `helas_objects.py` (flavour mask of each loop) | Grouped and ungrouped agree within MadLoop's accuracy in 15 processes, with five reduction libraries and in quadruple precision; 120 pole checks of `p p > w+ j` pass. The C++ virtual of 3d follows since `b700c02896`: one shared partition of a group into reduction calls, compared call by call with MadLoop's in 14 directories |
| K50 | **Fixed 2026-12-26 (`9c4b2f3f13`, `ace9871c87`, merged `e840571b92`; found by Phase 4b); a stop.** MC@NLO of `--me_exporter=mg7` outputs at `vector_size` > 1: `prepare_native_borns` (`mc_native_cohort.f90`, `16484b38e3`) did not keep the s-channel order of each draw, so the next FKS sector had another Born point ("Incompatible Born points in FKSExplicitSum"). `p p > w+ w- h h` and four leptons stopped. The stage now draws the order of each draw from the local Born and parks it with the draw; fixed order keeps it with the lane. `t t~ j j` in MC@NLO not run yet | — | — |
| K51 | **Fixed 2026-12-26 (`5122648c21`, found by Phase 4b); no run in cluster mode.** The job script (`ajob_template`, also `dmtcp_condor_driver.sh`) unpacks `MadLoop5_resources.tar.gz` and required `HelConfigs.dat`, which mg7 outputs do not have since `de87356eb8` (phase 3d): every job gave up with status 0 and the run stopped on a missing `log_MINT0.txt`. It now looks for `MadLoopParams.dat`, in the archive of both exporters, and `ajob_template` leaves with an error if unpacking fails. Slurm and multicore give identical events for grouped `p p > t t~ [QCD]` | — | — |
| K52 | **Fixed 2026-12-27 (`435dbf663b`, merged `7aac36b977`; found by Phase 3d); lost time, the rates are right.** Fixed order of `--me_exporter=mg7` outputs with a running model and a dynamic extra scale (`fixed_extra_scale = False`): the record pass of the virtual prefetch (`fo_virtual_prefetch_dispatch`, `driver_mintFO.f`) restored `g` and the Ellis-Sexton scale of each request but not `MODEL_SCALE`, so every virtual was recorded at the extra scale of the last lane, none was used and each was evaluated a second time alone. Each request now keeps its `MODEL_SCALE` and the replay calls `UPDATE_AS_PARAM`. SMEFT `u u~ > t t~`: 0 of 2282 and 0 of 2269 recorded virtuals unused with the fix. MC@NLO is not affected. Test: `test_virtual_record_pass_scale` | — | — |
| K53 | **Fixed 2026-12-27 (`57e03efe95`, tests `bc07902d1c`, merged `ad35bdd7f4`; found by Phase 4b); no run.** `p p > t t~ j j [QCD]` with `--me_exporter=mg7` did not compile in a usable time: `LoopUmami.cc` of the virtual `g g > t t~ g g` ran for more than 13 hours and held 53 GB, because the contraction of each loop with the Born amplitudes was written out as a sum (142 MB of `LoopNumerator.h`). The colour now goes through the Born's colour flows and tables of integers, in functions of a bounded size: 6.1 MB, 4 minutes, 1.1 GB; the whole output compiles in 15 to 20 minutes on 32 cores (Fortran 14), and the other kernels are 1 to 5 % faster. Fixed order, short runs: 119 ± 11 pb against 107 ± 9 pb with Fortran. Review: the colour numbers equal MadLoop's exactly in 36 matrix elements, and old and new kernels agree to rounding in 38. The full output rebuilt with the final code passes all 240 pole checks, with the same rate at the same seed | — | — |
| K54 | **Fixed in v1.0.1 (`ac6a425e6b`), merged here 2026-12-29 (`34224056f6`). Found by Phase 4b 2026-12-28; lost time, the rates are right.** Fortran NLO outputs with a virtual lose the generated test that keeps the helicity filter when only alpha_s changes, so all helicities are evaluated again. Confirmed on one channel of `e+ e- > b b~ mu- mu+ g / h` (one node, same seed): 20.28 ms per point as generated, 4.17 with the test put back, 6.37 for main (Born 6.47 against 0.41, reals 12.87 against 2.90). The results agree to 1.6e-4 (error 2.4 %), not bit by bit; to be compared at equal momenta with the fix. `explicit_helas_dependencies` (`born_support.py`) refuses any `DATA` statement, and `LCUT_CF`/`MP_LCUT_CF` (`aloha_functions_loop.f`, `4735ce8548`, came with v1.0.1) contain some, so the generated `born_helicity_state_equal` is silently not written. `origin/v1.0.1` has it too, confirmed on an output of `d5b9cecf00` (`e+ e- > u u~ g`: the test is missing, and is there once only the `DATA` lines are replaced); fix in its own session, 2026-12-29. Also, for `8b4695b139`: its own check accepts the DHELAS of an older output, refuses it with `LCUT_CF` added, and accepts it with the `DATA` lines removed. v1.0.0 and main do not have it. Speed-ups of mg7 must be quoted against main, not against the Fortran of this branch | — | — |
| K55 | **Open 2026-12-29 (found by Phase 4b); a stop, not from the grouping.** With a massless b, a decay such as `t > w+ b, w+ > all all` stops the mg7 generator, also at leading order (`not enough points passing cuts`), and MadSpin with `decay_generator mg7` stops with it. `drop_closed_channels` (`madgraph/mg7/madgraph_process.py`) compares only the total final mass with the mass of the decaying particle, so t > b Z W+ (171.6 GeV) is kept although an on-shell W+ cannot decay to Z W+. The function is the same on `origin/v1.0.1`, and main and v1.0.0 have it too; the run was made on `b9cabdb0cc` only. The default MadSpin card (`light light`) avoids it | — | — |
| K56 | **Open 2026-12-29 (found by Phase 4b); a wrong number in the summary, every exporter.** The final summary of an MC@NLO run leaves out the integration channels that got no events, so its rate is too low. The rate in the event file is right | — | — |
| K57 | **Fixed 2026-12-30 (`8c6cd6802a`, found by the review of K31); refused now.** Two process lines with a common Born that write its orders or excluded particles differently (`u u~ > e+ e- [QCD]`, then `q qx > e+ e- QED=2 [QCD]`) counted it twice, without a message. It stops, and with `nlo_flavor_grouping auto` it takes physical flavours | — | `test_grouped_common_flavours_with_other_constraints` |
| K58 | **Fixed 2026-12-30 (`8c6cd6802a`, found by the review of K31); refused now.** A `[QCD]` line whose Borns were all in a `[real=QCD]` line before it was left out, and its virtual with it | — | the same |
| K59 | **Fixed 2027-01-01 (`e1e5f85ada`, found by the review of the IOTest references); the rates were right.** Side effect of K25: with a label that has some members only of a merged group, a leg lost its flavours in the real after the emission of a gluon or a photon, so emissions off different legs did not share their real matrix element. Identical code was compiled several times and the batches were smaller: 6 real matrix elements for 3 in `u u~ > d d~`, 8 for 6 in `p p > e+ ve [QED]`, 16 for 11 in `p p > e+ e- [QED]`, 36 for 24 in `p p > z j` without b. The daughter now keeps the flavours of the Born leg; FKS configurations and physical rows do not change | `fks/fks_common.py` (`carry_flavor`) | `test_grouped_emissions_share_the_real` |

## Reactivation plan

Grouping and the offload are independent. Grouping works with Fortran reals, and the offload works ungrouped. Reactivation therefore validates grouping with Fortran reals first, then the combination.

### Order and status (revised 2026-12-24)

This branch is PR [#706](https://github.com/MadGraphTeam/MadGraph7/pull/706) against `v1.1.0` since 2026-12-26 (head `11cfd52f47`).

The phases overlap as far as their dependencies allow. Phases 3c and 3d each run in their own session and branch, cut from this branch at `c15f9b2768`: `p3c-born` and `p3d-virtual`. Their results go to `dev/notes/nlo_madmatrix_born_phase3c.md` and `dev/notes/nlo_madmatrix_virtual_phase3d.md`; this plan records their decisions. Phase 3e part 1 runs in `phase-3e-part-1-fortran` (branch `claude/determined-napier-0973bb`), with its note `dev/notes/nlo_mg7_fortran_free_phase3e.md`. K19 was fixed in `k19-grouped-ew-top-loop` and fast-forwarded here.

On 2026-12-23, 3c, 3e, 3d (steps 1 to 3) and the dual numbers were reviewed, fixed on their branches and merged here, in that order (`86370482bf`, `57418b8967`, `d91539a27e`, `6ce143116d`). Checks on the merged tree: heft's Born equals the Fortran one to every digit; DY with a nine-digit `aEWM1` gives the Fortran cross section at fixed order (2131 ± 31 pb) and in MC@NLO (2113 ± 6 pb); the loop numerator agrees with MadLoop on a grouped EW virtual with top loops. The full unit-test run found no failure that the branch did not have before.

On 2026-12-24, after a review of each branch and of the merged tree, these were merged: the oracle repair (`5b2c1c56cc`), PR #693 (K21), the EW Sudakov fix (`8f940722a9`), the bridge rebuild fix (`f1c1af3fc2`), the DP terminal proof fix (`89a97b159e`), PR #685 (COLLIER's global cache off while a point is rescued) and the first part of 3f (parameter filter, compiled card, step-0 note). The fixes of K22 to K25 came with them, and the corrections found by the review: among them, `launch -x` uses the card its executable was compiled with (`9238d2536c`, `70d11f509f`), the filter keeps the parameters that `running.py` terms read (`b83a6cd5ca`), one Born under two process numbers is no longer dropped on the first launch (`aa08065538`), `nlo_mixed_expansion False` keeps the width of colourless external particles (`eefebf0156`), and the FKS standalone launch that L5 needs works (`40d7a57731`). The reviews of these fixes found K27 to K41. K26, K39 and K40 are fixed since; only K41 is open. None of them gives a wrong number in a run that the interface allows. Merged later on the same day: the key order of 3c, the Born orders fix and the report of non-finite points. Two pull requests lack one of these corrections: #685 (`7955c81247`) and #695 (`b83a6cd5ca`). Full list and follow-ups: validation notes, "Merges of 2026-12-24".

| Step | Waits for | Status |
|---|---|---|
| Phases 0, 1, 2, 3 and 3b | — | done on this branch |
| K13, K15 to K18, K1, K19 | — | done on this branch (K18 is `c15f9b2768`, K1 `c8aea2467d`, K19 `1f1a3c1130`) |
| Before 4a | — | **Done, except the timings.** (1) Grouped jet timings with K19, K20, K21 and K22 in: on manneback since 2026-12-24 (tree `4cf541352a`, logs `logs_q`, jobs 12458285 to 12458288; EE+2j and tt̄+2j wait for their nodes until about 2026-12-26). They measure K20's gain and do not block 4a. DY+j is done: 1.86 of main's speed in Fortran and 2.10 with AVX-512, but about 1.0 at equal precision. tt̄+j is done: 1.00 and 1.96, the same at equal precision (notes, "Timing after K20"). Before K20, grouped MC@NLO in Fortran ran at 0.48 (DY+j), 0.84 (tt̄+j), 0.34 (EE+2j) and 0.91 (tt̄+2j) of main's speed, and at 0.89, 1.31, 0.80 and 1.78 with SIMD, with equal cross sections. (2) MC@NLO DY+j grouped against ungrouped: found K22. With its fix the events agree, in DY+j, tt̄+j and e⁺e⁻+2j. (3) EW virtual key of K13: checked, now a unit test. (4) K13's oracle: `5b2c1c56cc` binds the oracle tests to physical rows. The MC trace fixtures (`tests/input_files/nlo_mc_batch_reference`) are still to be recorded again, for 4b (L4). |
| Phase 4a: grouping core on the Fortran exporter | — | **done, merged 2026-12-30** (`b3c1903f62`): grouped against ungrouped, with Fortran matrix elements, and its tests |
| Phase 3c: MadMatrix Born | — | **merged 2026-12-23** (with 3e). Our UMAMI keys follow those of `madspace-fks` since 2026-12-24 (`2e4d3dd932`, merged with `8108095184`): every key of `madspace-fks` keeps its name, number and shape, ours come after. 3f builds on that commit. Steps 0 to 8 were committed on `p3c-born` (`64e77d9b2e`, branch `claude/nlo-phase3c-madmatrix-born-bfae15`, 22 files, 2026-12-22). A Born of a running model stays on the Fortran Born through 3c's own check, so it still does after the merge with 3e item 1; the note has a section on that merge (both bump UMAMI to 1.6 and touch `umami.cc` and `scale_dependence`). FO results are byte-identical with the Born prefetched or evaluated alone in 8 outputs (DY, tt̄, W+j, tt̄+j, grouped and physical); against the Fortran Born, DY and tt̄ agree to 1e-8, tt̄+j to a few 1e-6, and MC@NLO DY (grouped) and tt̄ agree. The 0.3–0.8 % W+j gap is a bug of the Fortran Born on `main` since 7b5bc66dfd: its helicity filter relearned on a zero-momentum Born, kept no helicity, and dropped a real's soft limit (`born_support.py`, `model_aware_helicity_filter`; one W+j point gives −2.18e6); MadMatrix keeps no such state, Fortran outputs on main are affected; fixed here by the merge of PR #690 on 2026-12-23. Also fixed there: a `test_w_nlo_gen_qcd` regression of 3c, and the Born loader rebuild on make 3.81 (the f1c1af3fc2 bug, in `mc_born_madmatrix_build.inc`). Left: the L9 cost timing (manneback or lemaitre4), QED charge links and multi-order Borns pointwise, MC@NLO Born waves (deferred), and the #512 author's agreement to UMAMI 1.6. At rebase, f1c1af3fc2 conflicts with 3c in `madmatrix/output.py` (context lines). Details: `dev/notes/nlo_madmatrix_born_phase3c.md` |
| Phase 3d: virtual numerator | 3c, only for the library, helicity map and bridge | **all steps merged 2026-12-26** (`2fadfac90c`, from `0a724352ac`, after a recheck and the correction of its five defects; the last items, the timing rows P2, P5, EEJJ and the SMEFT fixed-order rate, were merged 2026-12-27 (`7aac36b977`, from `1f56dcdf84`), which completes the phase: e+e-jj at fixed order 1.58 and 1.66 times faster than Fortran, no clear difference for e+e-j and W+j; `u u~ > t t~` in SMEFTatNLO_running-4f with a dynamic extra scale 230.0 ± 4.4 pb against Fortran 232.6 ± 4.6 pb; they showed K52). History: **steps 1 to 3 merged 2026-12-23** (`72eb4b7548`, branch `claude/nlo-phase3d-virtual-numerator-7120fd`); **step 4, the C++ driver and the dd library, merged 2026-12-25** (`601776d12b`, from `d52c3c0840`, with the ten fixes of its review). Bridge (UMAMI keys: decision 22): steps 1 to 6 and 8 committed on the branch (`e6ab0bbba4`: the virtual of a cohort in one call at fixed order and in MC@NLO, no MadLoop code in the mg7 output), reviewed 2026-12-26: four regressions to correct first (running.py models, complex-mass scheme with massive loop or tree propagators, conditionals and tan/atan/asin/acos in loop couplings, one unit-test driver), then merged here (the user, 2026-12-26); step 7 (rates and timings on manneback) is running. Open: NinjaRS and TIRust, runs at scale. K49 in the C++ virtual merged 2026-12-25 (`b1f7095627`). Step 3: the 29 virtuals of steps 1–2 pass on SIMD (2 lanes), a different flavour row per lane gives the values of one row per page, and the double-double build agrees with MadLoop's quadruple precision to 1e-28 per group (its quadruple-precision rescue of grouped virtuals is only about 1e-16 accurate: flavour couplings are read at double values). Step-3 timing runs on manneback (12411911 Rome, 12411912 CascadeLake); first number, grouped e+e-jj in double: 325 µs per point and helicity against MadLoop's 1008 µs. Proposed plan changes, not yet taken: build the dd rescue library at -O1 (dd g g > t t~ g takes 32 min at -O3 on the Mac, 70 s at -O1; may change with the Rome results); in step 4 compare rescued grouped values with a double-precision bound; fix `vxxxxx`'s √½ in double under dd (changes the IOTest golden `FDgauge_madmatrix`, needs the user's OK). It follows K19's rule for a non-merged cut since the merge (grouped z > q q~ [virt=QED] with q = u d b: 1.6e-15 in double, 7.2e-32 in dd). Step 4 must range-check the flavour rows and indices it is given (plan change 15 of the note), and needs the user's OK for two changes of IOTest goldens (14: `vxxxxx`; 16: rational constants under dd). The C++ loop numerator matches MadLoop's coefficients to 1e-15–3e-14 (g g > t t~ g up to 6e-12, only in loop groups that cancel, where it is as accurate as MadLoop's double precision, both against quadruple precision). Fed to MadLoop's reduction, every finite part is within 1e-9, or MadLoop's own estimate where larger, on 40–300 points per virtual (t t~ j, e+e-j, e+e-jj, W+j, grouped and not). EW, mixed orders, polarised W, complex mass and HEFT pass; massive tree propagators in the complex-mass scheme and Majorana loops are refused. The C++ of g g > t t~ g compiles in 54.5 s against 6.0 s for its Fortran. Waiting for a decision: measure the 1e-12 coefficient criterion against MadLoop's quadruple precision, and bound each finite part by 1e-9 or MadLoop's own estimate. Side fix in `fix-zero-poles-in-mixed`: a standalone output with a loop-induced subprocess switched COLLIER poles off for every virtual |
| Phase 3e: no Fortran matrix elements in mg7 outputs | the real-path and tooling items: nothing; the Born items: 3c; the virtual items: 3d | **parts 1 and 2 merged 2026-12-23** (`15f64ac080`). Part 1 (real path and tooling) was committed on `phase-3e-part-1-fortran` (`853861c6dc`, branch `claude/determined-napier-0973bb`, 94 files; then `3bc6ab8eca`, the G² prefactor): an `--me_exporter=mg7` NLO output has no generated Fortran real; `--me_exporter=fortran` and `auto` work at NLO; running parameters evolve per event in MadMatrix, with the extra scale optional (card values without it); `[LOonly]` with mg7 no longer crashes. Against `--me_exporter=fortran`, same seed: DY 2.7e-6, tt̄+j 2.5e-4, MC@NLO DY 5e-8; other vector sizes within 0.5–0.9σ. It adds 39 drifting IOTest files (445 drift at base) and holds a draft UMAMI 1.6 change to `umami.h` that needs the #512 author's agreement. Part 2, the Born items, was done on 2026-12-23 in the same session, with 3c merged in (`72cc5b4ebe`): no `born.f`, `sborn_sf.f` or Fortran Born algebra in mg7 outputs; a strict Born loader (a load failure, a mismatch, `MG7_NLO_BORN_BACKEND=fortran` or GPU stops the run); the extra-counterterm matrix elements (one library per process, fixed order) and prefetch misses on MadMatrix; `--ewsudakov` refused on mg7 outputs, pointing to `--me_exporter=fortran`, until Phase 3f moves it to MadMatrix (user, 2026-12-23): it needs more than a single-helicity Born; running-model Borns through MadMatrix with the extra scale; G7 extended to the Born files. 3c's MC@NLO Born waves stay deferred. The review found a Born that was wrong when a coupling's power of G is not its QCD order (heft), and a stop when the card gives `aEWM1` beyond seven digits; both are fixed, and `param_card.inc` now has every digit of the card. The merge changes four generated Fortran files (`mc_native_context.f90`, `mc_provider_worker.f`, `native_real_me_chooser.f`, `real_me_chooser.f`) in the six FKS IOTests, which already drifted. Not run after the merge: the GPU path. Open questions: when the madspin card is checked, and spinmode PA on mg7 outputs. Still open after that: the virtual items (after 3d), re-recording the K13 oracle and MC trace fixtures, and the `EvaluateDiagrams.inc` that low-memory generation writes into the working directory. A `running.py` term `[X, Y, G, G]` got the αs prefactor 4π where UFO 2.0 needs 16π² (from MG5 `0f00143ce4`, 2020; never reached on main, where any G in `run_objects` stops the output, but live after 3e item 1): fixed on main by PR #689 (open) and on the 3e branch by `3bc6ab8eca` (the #689 writer fix cherry-picked, plus MadMatrix `running_blocks`) |
| Phase 3f: EW Sudakov on MadMatrix | step 0: nothing; the implementation: 3e part 2 committed, the UMAMI keys agreed with `madspace-fks`, and the check of the Fortran derivatives on main | **step 0, the parameter filter and the compiled card merged 2026-12-24** (`dfce58e199`, `a74be42ce3`, `ab80e8459e`; the filter is also PR #695 against main). **The implementation was merged on 2026-12-24** (`1413d675e9`, reviewed on the merged tree). mg7 and Fortran agree point by point: 1e-14 for the logarithms, 1e-7 or better for the derivatives. Left: one set of amplitudes per flavour class for grouped outputs, which use physical flavours until then. Not run: NLO+PS events and the float and mixed precisions in a full run after the merge. The derivatives come from dual numbers (`--derivatives=True`, `DUAL=1`, merged here with `409b47168c` and `6ce143116d`, `dev/notes/madmatrix_dual_numbers.md`); the NLO Born libraries build with them, but return their linked and split outputs as values only, and a process with running parameters is refused, so 3f refuses it (`--me_exporter=fortran`). The Fortran derivatives on main were wrong; their fix (`8f940722a9`) is merged here since 2026-12-24, and has no pull request against main yet. |
| Phase 4b: full campaign on the mg7 path | — | **done 2026-12-30** (note merged into the phase 5 branch with `9db9705871`): 23 processes, no defect of the grouping or of the mg7 matrix elements; 37 rates against ungrouped Fortran, largest 1.93 sd. Open: the fixed-order rate of `p p > e+ e- j j` (+1.9 sd) has a second test with fresh seeds. Compared with main on 2027-01-01 (section "Against main" of the validation note): 1.24 (DY) to 7.0 (e+e-jj) times faster at NLO+PS, and the same tt̄j rate, +0.00 ± 0.09 % at fixed order and +0.00 ± 0.19 % at NLO+PS. Not covered: GPU, `vector_size` 64 and 256, folding, the shower of FxFx events |
| Phase 5: one default switch | — | code, tests and documentation on the local branch `claude/nlo-phase5-defaults`; see [Phase 5](#phase-5-one-default-switch-ci-and-docs-35-days) for what is left |

What overlaps:
- Phase 4a uses only the Fortran exporter, which 3c and 3d do not change. Its machine time runs while they are developed, and its cross sections are the references they validate against.
- 3c and 3d start together. 3d builds its numerator and validates it against MadLoop standalone first, and joins the 3c bridge and helicity map when they land.
- Each 3e item starts when the phase it extends has its interface, not after all of 3c and 3d.
- 3f's step 0 (design and measurements) runs while 3e finishes; its code starts from 3e's committed Born part, because both change `madmatrix/output.py`, `madgraph/iolibs/born_support.py` and `umami.h`.
- A bug found in 4a is fixed on this branch, and the 3c and 3d branches take the fix.
- Grouping stays off for users until Phase 5, which switches grouping and mg7 together.

### Phase 0: baseline on current main (2–3 days)

Status 2026-12-18: done on macOS arm64. Results are in `dev/notes/nlo_flavour_grouping_validation.md`. Grouped FO works with Fortran and with the SIMD offload. Grouped MC@NLO was blocked by K5 on main; with the K5 fix it runs with the default `FKSExplicitSum` on, and it also works with the sum off, on every backend. Batch integrity holds, and the agreement with Fortran is as good as ungrouped. Phase 0 also found K13 and K14. The Linux AVX-512 run is still to do.


1. Already done: the 39 unit tests that set the switch (`TestGroupedFKSMetadata`, `testFKSHelasObjects`, `TestLoopInducedExternalFlavors`) pass on `744a4a8858`.
2. Run the numeric grouped tests that CI runs only on push to main:
   - `test_grouped_nlo_virtual_values_*` and `test_grouped_nlo_qed_virtual_values_all_physical_rows`
   - `test_grouped_qed_forbidden_internal_flavor_matches_oracle` and `test_grouped_loop_induced_ggzz_matches_physical_oracle`
   - the `test_fks_standalone_grouped_*` tests
   - `test_grouped_mixed_wj_*` and `test_fks_standalone_limits_pp_wpj_mixed`

   Run them on macOS, and on a Linux node with AVX-512.
3. End-to-end smoke, never done so far. Use `p p > e+ e- [QCD]` and `p p > t t~ [QCD]`, grouped, `output --me_exporter=mg7`, FO and MC@NLO. Backends `fortran`, `scalar` and `simd_256`/`avx512y` at `vector_size` 1 and 16. Set `MG7_MC_REAL_ORACLE_PERIOD=1` and `MG7_MC_BATCH_TRACE=1`. Every failure becomes an issue.
4. Check K1 on `p p > w+ [QCD]` grouped: dump the DP-terminal decisions and compare the virtual against the ungrouped output pointwise.

Exit: a list of what breaks on main with the switch on, and a decision on whether any K item blocks Phase 1.

### Phase 1: make the switch a real option (2–3 days, needs a decision)

- Replace the class attribute with an interface option, for example `set nlo_flavor_grouping False|True` (later `auto`).
  - `apply_flavor_grouping False` always wins.
  - Record the mode in `proc_characteristics` and the banner, so an output says how it was generated.
  - An unsupported model (K9) reloads physically with an info line.
- Keep the default **False** in this phase. Tests move from the class attribute to the option.
- Keep `test_nlo_model_reload` for the default path, and turn `test_nlo_grouping_is_disabled_for_generation` into a test of the option's default.
- Decision for the team: `07406899a1` deliberately kept the switch out of saved configuration. Decide whether the option is saved in `mg7_configuration.txt` or only per session. Agree with the #512 author before changing it.

Status 2026-12-18: done on this branch, default False.

- `nlo_flavor_grouping` is a session option (`options_madgraph`), like `nlo_mixed_expansion`. Only `save options --all` writes it to `mg7_configuration.txt`, as for every session option. That answers the saving question provisionally; confirm it with the #512 author.
- `CommonLoopInterface.nlo_flavor_grouping_kept` decides (`loop_interface.py`). It keeps the merged flavours only when the option is True, `apply_flavor_grouping` is True and the model's grouping is supported. With no model loaded, the automatic `sm` import keeps its grouping.
- `apply_flavor_grouping False` wins, also for a model imported grouped before it was set.
- K9: an unsupported model is reloaded with physical flavours, with an info line, instead of an error.
- FKS outputs record whether they really are grouped as `nlo_flavor_grouping` in `proc_characteristics`, from the model's merged particles. Every output's `proc_card` carries the `set nlo_flavor_grouping` line, as for every session option.
- The class attribute is gone. 18 test sites set the option instead, and the MadLoop oracles' generation script sets it in its command file.
- New tests: `test_nlo_flavor_grouping_option` and `test_nlo_flavor_grouping_keeps_supported_grouped_models`. `test_nlo_grouping_is_disabled_for_generation` now checks the default.
- Replaying a `proc_card` with `set nlo_flavor_grouping True` (MadSpin, NLO reweighting) generates grouped. Those paths are on the Phase 4b list (L8), untested with grouping.

### Phase 2: fix the blockers (1 week)

- K1: emit the flavour-seeded loop chain once, or prove the DP-terminal batch rewriter is correct with the duplicate.
- K2: add the scalar row-flavour check and the output-time manifest check.
- K5: done (per-Born-class explicit sum).
- K14: done (arm64 and macOS SIMD detection in the acceptance tests).
- K6: check the backend and `--nocompile` for FO too.
- K7: verify, and stage the bridge library if it is needed.
- K12: fix the docstring.
- Port whatever Phase 0 found.

Status 2026-12-19: K1, K2, K6, K7 and K12 done on this branch, with the arm64 tolerance for `test_fks_standalone_grouped_physical_flavors` that Phase 0 found. `unittest.yml` already runs the K5 test. K1 makes two FKS IOTests drift; the goldens are not updated here. Details are in the validation notes.

### Phase 3: harden grouping × offload, mixed-flavour batches (2–3 weeks)

- Measure batch occupancy per backend, grouped against ungrouped, with `MG7_MC_BATCH_PROFILE` (L9). This gives the baseline for the next item.
- Mixed-flavour batches (decided 2026-12-18; K3). Check that the generated SIMD kernels accept a different flavour in each lane of one vector. Then relax the one-flavour-per-batch guard in the bridge and change the packing key from "same row and flavour" to "same real ME".
  - **Finding (2026-12-19).** The kernels read the flavour once per SIMD vector. UMAMI already accepts a mixed batch, but sorts it into pages of one flavour and pads each flavour's last page. Packing by real ME alone saves no lanes, only calls, and a call costs under 0.3 µs against 1.4 µs per page. The work that grouping adds is the per-flavour padding: 11 % more lanes at 2 lanes per vector, twice the lanes at 8, for grouped DY. Details in the notes, "Phase 3".
  - **Decision (2026-12-19): per-lane flavour in the SIMD kernels**, then the bridge guard and the packing key. The kernel change alone gains nothing while each bridge call carries one flavour, and the packing change alone gains nothing while UMAMI pads per flavour.
  - **Prototype (2026-12-19, scratch, grouped DY real ME 1, `simd_128`).** Hand edits of the generated code: |M|² within one ulp of the original for one-flavour and mixed batches. Pages of one flavour run as fast as before. Mixed batches of width 2 and 4 cost 1.67 and 3.0 µs per call against 2.9 and 5.7 µs with sorting and padding.
- Per-lane flavour design (SIMD only; the GPU already runs one event per thread, the scalar backend one per page):
  1. `ALOHAOBJ` keeps `int flv_index` and gains `int flv_lane[neppV]`, read when `flv_index` is the sentinel `flv_mixed_id` (-2). A page whose lanes share a flavour never sets the sentinel, so it runs the code it runs today.
  2. The ALOHA writer (`MadMatrixALOHAWriter.get_coupling_def`, `get_foot_txt`) keeps today's scalar checks for a uniform page and adds a branch for a mixed one:
     - a vertex without a flavour matrix coupling multiplies its output by a 0/1 lane mask (same flavour, not -1);
     - an amplitude with matrix couplings builds each coupling lane by lane, 0 where the pair has no entry, so no mask is needed;
     - a fermion current with matrix couplings takes its output flavour lane by lane (`partner1`/`partner2`) and its coupling the same way;
     - a propagated flavour (gluon vertices, `SUMW_1`/`SUBW_1`, the crossing blend) copies the lanes.
  3. External wavefunctions take the flavour of each lane, collapsed back to one flavour when every lane agrees (an unmerged leg).
  4. `JampsPreamble.h` reads the flavour of each lane. The final normalisation (`broken_symmetry_factor`) is applied per lane, in the same order of operations as today.
  5. UMAMI stops sorting and padding per flavour for a process built this way. `--hel_recycling` keeps the sorted pages: its amplitude guards test the page's flavour bits.
  6. The bridge drops the one-flavour guard. The MC packing key becomes the real ME instead of row and flavour; the Fortran batch entry then passes a flavour per event. `mc_batch_trace.py` accepts several flavours per provider call.
  Validation: the prototype's comparison (mixed against one-flavour batches, per event) on every grouped real ME of the Phase 0 processes; the grouped oracles and trace checks; the IOTest goldens of the MadMatrix HELAS output drift and are regenerated by hand.
- `driver_vec.f` and `BinothLHA_vec` stay, with a comment saying why (2026-12-19): three tests still compile or extract routines of `driver_vec.f`, and Phase 3b decides how batched virtuals are evaluated.

Status 2026-12-19: K3 done on this branch, not committed. Points 1 to 6 are implemented in the generator, the templates, the bridge and the Fortran packing. Two things differ from the design above:

- Point 6: `mc_batch_trace.py` needed no change to accept several flavours (it compares each lane's flavour with its own request); it now counts `mixed_flavour_calls`.
- One more piece: the flavour guards of the plain calls (`if( ( mask >> iflavor ) & 1 )`) read the first lane only. They now test the bits of every lane's flavour (`page_flv_bits`); the recycled calls keep the old test.

Validation:

- Per-event |M|², mixed against one-flavour batches, on the grouped DY, W+ and W+j reals: bitwise identical, 1e-15 from scalar. The same holds for W+j on the host GPU emulator, and for LO crossing with mixed crossings and flavours.
- MC@NLO DY and tt̄ grouped, `simd_128`, V=16: LHE event blocks byte-identical to the K5 runs, oracle and trace checks pass.
- Mean batch width 4.23 → 14.62 (DY) and 11.46 → 14.85 (tt̄).

Details in the notes, "Per-lane flavour in the generator" and after.

### Phase 3b: fixed-order batching (decided 2026-12-18; 2–4 weeks)

Today `madevent_mintFO` calls scalar `mint(sigint)`, so the offload only adds width-1 calls in FO. Give FO the same independent-draw cohorts as `madevent_mintMC`, which already has `evaluate_native_cohort`, `sigintF_advance` and `mc_dispatch_provider_wave`. Reuse the MC provider layer, not the dead `driver_vec.f`.

Constraints:

- FO keeps its separate grid and job-splitting logic (`split_jobs_fixed_order`).
- At width 1, FO must stay bit-identical to today.
- The FO `*_buffered` kernels of `fks_buffered.f` must be routed through the cohort.
- Validation reuses L3, L4 and L6 for FO with `vector_size` > 1. Add an FO consumer to `mc_batch_trace.py`.

Status (2026-12-19): the real matrix elements are batched. The design was decided against pause and resume on long-term grounds: the integrand is prefetched instead of the MC provider layer being reused.
- MINT runs cohorts of `vector_size` draws (`evaluate_fo_cohorts`).
- A prefetch pass (`fo_prefetch_draw`) records each draw's real requests through the real call chain.
- The bridge evaluates a cohort in one call per real ME.
- The unchanged `sigint` finds each result by an exact match.

Checks so far:
- At width 1, DY and tt̄ are byte-identical to the Phase 3 code.
- At width 16, prefetch on and off are byte-identical, with 0 misses and 0 unused.

Details are in the notes, "Phase 3b".

The `*_buffered` kernels already run inside the cohort: each lane's `sigint` calls them once per draw. This meets the constraint above.

Neither the Born nor the virtual has a batched evaluator, so neither is batched in this phase (decisions 9 and 10):
- Batching the Born needs MadMatrix to return helicity amplitudes, which is Phase 3c. The Born is now the largest matrix-element cost in FO, about 26 % of that job.
- Batching the virtual needs MadMatrix to compute the loop numerator, which is Phase 3d. MadLoop has no batched entry. With the virtual trick the virtual is about 4 % of a tt̄ job, but it dominates more complex processes.

`sigint` reuses the real phase-space points of the prefetch pass (2026-12-19). This halves the integrand's phase-space time, about 3 % of a tt̄ job. Output stays byte-identical, and every point is reused. Details are in the notes, "Kinematics reuse".

The real-channel jobs (`CHANNEL_TYPE = 1`) are batched too (2026-12-19). The bridge now returns the per-diagram weights of their partition, which used to force the Fortran ME. Their results match Fortran to 2e-15, and prefetch on and off are byte-identical. On tt̄ the prefetch costs about 5 %: the real ME is cheap next to the sector setup that the record pass repeats. Details are in the notes, "Real-channel jobs".

The real-channel profile found that `mc_sync_native_tables` re-copied every per-context table on each change of FKS sector, about half of a real-channel job. It now updates only the sector's Born flavours when the context is unchanged (2026-12-19, notes "Native table sync on a change of sector"). The results are byte-identical (FO and MC@NLO), and the real-channel job takes 40 % less time, prefetch included.

Rerun of the paper's MC@NLO speed-up table (`tab_nlo_acceleration_full_run`), asked on 2026-12-19, to measure the gain on complete runs:
- versions timed side by side in the same jobs: main `744a4a8858`, and this branch (with the sync fix) with grouping off and on;
- the paper's four columns: Fortran, batches of 8, AVX2 and AVX-512;
- single-core rows on nic6 (EPYC 9655), five seeds; node rows on manneback mb-tur101/102 (EPYC 9355), EE+2j with five seeds, tt̄+2j with one;
- kit and job list: `~/Documents/mg7_nlo_table_rerun`.

First results (2026-12-20, notes "Paper-table rerun: first results"):
- With grouping off, the branch matches or beats main in every cell; the best gain is tt̄+j with AVX-512, 1.79 against 1.70.
- With grouping on, DY and tt̄ are slower than main (0.87 and 0.53): the grouped output gives every flavour its own FKS sector, while the ungrouped output already merges flavours with identical matrix elements, so the same Born runs once per flavour. **Decided 2026-12-21:** keep one sector for flavours with identical matrix elements, before Phase 4 ("K13: one FKS configuration per flavour class").
- The grouped jet rows failed to compile: the soft and collinear test got a fixed 50 answers, fewer than the 70 integrated FKS configurations of a grouped DY+j directory. Fixed in `write_test_input` (notes "Soft and collinear test input of grouped outputs"); those rows are rerun.
- The grouped DY+j rerun came out 2.3 % low (157.3 against 161.0 pb, every column). Cause: K15, flavour-blind FKS pair lists in grouped sectors; fixed on 2026-12-20. Every grouped jet-row value measured before the fix (DYJ, TTJ on nic6) is biased; the grouped node jobs were cancelled before they started. The four grouped jet rows are rerun with the fix (`logs_k`).
- The K15 rerun of grouped EE+2j stopped at run time: its four-quark channels failed the virtual pole check ("POLES MISCANCELLATION ... TOO MANY FAILURES"). Cause: K16, fixed on 2026-12-21. Grouped tt̄+2j has the same four-quark Borns. DY+j and tt̄+j have none and are not affected. Grouped EE+2j and tt̄+2j need outputs regenerated with the K16 fix. Rerun on 2026-12-22 (`logs_l`, a build without K13, K17 and K18): no pole failure in 24 cells; grouped EE+2j is 2.2–2.7 % low (K17) and runs at 0.31 to 0.67 of main's Fortran speed (K13); tt̄+2j agrees with main. Notes: "Grouped four-quark virtuals", K16 rerun.

The FO consumer of `mc_batch_trace.py` is replaced by the mode 1 against mode 2 byte comparison and the bridge counters.

### K13: one FKS configuration per flavour class (decided 2026-12-21; 1–2 weeks)

Order: after K16, before Phases 4a, 3c and 3d. Phase 4 (4a and 4b) measures the FKS structure, the limits, the cross sections, the event flavours and the cost, and this change alters all of them. Phases 3c and 3d make each Born and virtual call cheaper, so they are measured once the number of calls is final.

Why: a grouped P dir makes every physical flavour its own FKS configuration, where the physical output sums the flavours with identical matrix elements through the PDF luminosity (`IPROC`). In the K15 rerun on nic6, grouped DY+j runs at 0.37 to 0.65 of main and grouped tt̄+j at 0.43 to 0.64. In a DY+j job the grouped Born costs 7.8 times main's and the real 3.9 times. Batching cannot win this back; only fewer evaluations can.

Scope measurement (2026-12-21, generation only, `loop_sm-no_b_mass`, five-flavour `p`). Rows of one FKS topology (one real ME and one `fks_info`) are put in one class when they have:
- the same real and Born coupling tuples (`get_coupling_for_flv`, the test LO uses in `get_external_flavors_with_iden`);
- the same physical pair list (`physical_fks_j_from_i`, K15);
- the same real and Born identical-particle factors;
- the same colours;
- the same charges, only when the configuration needs charge links;
- the same extra-counterterm row.

| Process | Grouped FKS configurations | Classes | Ungrouped FKS configurations |
|---|---|---|---|
| `p p > e+ e- [QCD]` | 40 | 16 | 16 |
| `p p > e+ e- j [QCD]` | 380 | 112 | 112 |
| `p p > t t~ [QCD]` | 84 | 20 | 20 |

Comparing charges without charge links gives 36 classes for tt̄: u- and d-type rows are kept apart for nothing. Script: `classes.py` (scratch, to be turned into the structural test below).

Design:

1. **Classes.** `FKSHelasProcess.get_fks_flavor_map` groups the rows of each topology by the key above. A class is one FKS configuration. Its first row is the representative: it gives `REAL_FLAVOR_INDEX_D`, `BORN_FLAVOR_INDEX_D`, the virtual and extra-counterterm rows, `PDG_TYPE_D` and `BORN_PDG_TYPE_D`, as process 1 does in the physical output. The entry keeps the list of the class's physical rows.
2. **Key, still to check.** The coupling tuples carry no masses or widths: check that members of one merged group always share them, or add them to the key. A QCD virtual is equal for rows with equal Born couplings; an EW virtual may not be, so also compare the virtual rows' loop couplings, or require one virtual row per class.
3. **Les Houches and PDFs.**
   - `write_leshouche_info_file` writes one `IDUP_D` row per class row (`MAXPROC` = largest class), with the colour flows of the representative.
   - `get_grouped_pdf_lines_mir` loops over the class rows (`IDUP_D(NFKSPROCESS,1:2,IPROC)`) instead of reading `PDG_TYPE_D`. It needs the number of rows per configuration (a new `NPROC_FKS_D`, or the existing IPROC count).
   - `parton_lum_n_fks.inc` already sums `PD(1:IPROC)`.
4. **Run time.** The event flavour comes from the existing `iproc_picked` path of the physical output. Every `HAS_PHYSICAL_FKS_CLASSES` branch and every reader of `PDG_TYPE_D`/`BORN_PDG_TYPE_D` is checked for an IPROC=1 assumption: `BinothLHA.f`, `check_poles.f`, `check_sudakov*.f`, `chooser_functions.f`, `cuts.f`, `driver_mintFO.f`, `fks_buffered.f`, `fks_singular.f`. Flavour-dependent cuts (for example `maxjetflavor`) then see the representative, as process 1 in the physical output.
5. **Matrix elements.** The real, the Born and the virtual are evaluated for the representative only. The bridge and the batches need no contract change and get fewer requests. `get_real_channels` follows from the classes.
6. **MC@NLO.** `IDUP_H` keeps process 1, as in the physical output; colours and charges are equal within a class.

Implementation (2026-12-21):

- **Key, as implemented** (`FKSHelasProcess.get_fks_flavor_partition`).
  - Rows first get a Born class from the local Born rows: the Born tree couplings, identical-particle factor and colours, plus the charges when any configuration of the directory needs charge links.
  - When the perturbation goes beyond QCD, the virtual's loop couplings are also in the Born key.
  - Rows of a topology then share a configuration when they have the same Born class, real tree couplings, physical pair list, real identical-particle factor, real colours, charges (only with charge links) and extra-counterterm row.
- **Tree couplings** (`tree_coupling_key`). A diagram whose coupling tuple holds `None` or `ZERO` is dropped as a whole. Without that, W+j had 66 configurations against 56 ungrouped: a vanishing diagram kept its non-zero intermediate couplings (`GC_11` against `None`). The virtual keeps the raw tuple, because loop amplitudes are `None` legitimately.
- **Masses and widths.** Members of a merged particle share mass, width, spin and colour (`define_merge_particle_for` refuses otherwise), so they need no key.
- **EW virtual key (checked 2026-12-24).** `q q~ > z [QED]` in `loop_qcd_qed_sm` has one Born for d, s and b, but a top in the W loops of b. The loop couplings split that class: 12 configurations, those of the ungrouped output (8 without the loop couplings in the key). `q q~ > e+ e-`, `t t~` and `e+ ve [QED]`, `e+ e- > q q~ [QED]` and `p p > t t~ [QCD QED]` agree too. Unit test `test_grouped_ew_virtual_splits_rows_with_equal_borns`.
- **Partition.**
  - It is computed once and cached (`_fks_flavor_partition`), independently of `resolve_virtual`, which trims the loop ME.
  - Rows of a class are sorted by their Born row's position in its Born class. The representative's Born row is then the Born-class representative, so `BORN_FLAVOR_INDEX_D` and `BORN_FKS_MAP_D` name the Born class unchanged.
  - The partition raises if a class does not cover its whole Born class, or if a soft configuration (i a gluon or photon) is not one row per Born row.
  - `MERGE_IDENTICAL_FLAVOR_ROWS = False` gives one configuration per row again.
- **Tables.**
  - `leshouche_info.dat` has one `I`/`M` pair per class row, with the colour flows of the representative.
  - `fks_info.inc` gets `FKS_NPROC_D`, `FKS_ROW_PDG_D`, `FKS_BORN_ROW_D` and `FKS_ROW_BORN_PDG_D`. All of them are indexed by the configuration first, so that `native_histories.py` stitches them, and it sizes `MAX_FKS_CLASS_ROWS` for the largest source directory.
- **Fortran readers.**
  - `get_grouped_pdf_lines_mir` loops over the rows.
  - In `iproc_map.f`, `eto` comes from `FKS_BORN_ROW_D`.
  - `fks_singular.f` takes each row's underlying Born from `FKS_ROW_BORN_PDG_D`.
  - The other `HAS_PHYSICAL_FKS_CLASSES` readers compare `BORN_FLAVOR_INDEX_D` or read the representative's Born type, so they are unchanged (cuts and the UPC test only read quark, gluon or photon).
- **Python readers.** `physical_fks_processes` returns one process per class row. The MC-history matching (`born_support.resolve_histories`) already takes several processes per sector, as in the physical output.

Validation:
- Structural (G1): every grouped class matches one ungrouped FKS configuration with the same set of physical rows, for DY, DY+j, tt̄, W+j, EE+2j and QED DY. Done as a unit test for W+j: `test_grouped_fks_configurations_are_the_ungrouped_ones` checks 56 against 56, with the FKS i and j flavours, the row order and the switch.
  EE+2j did not pass, because of K17, which predates K13 (the rows were missing from the map the partition is given). With the K17 fix it passes: 1450 = 1450 sectors.

Results so far (2026-12-21, tree `debug/k13tree` on nic6 = K16 + K13):

| Check | Grouped | Ungrouped |
|---|---|---|
| FKS configurations, generation: DY / DY+j / tt̄ / W+j | 16 / 112 / 20 / 56 | 16 / 112 / 20 / 56 |
| DY FO, seeds 4242 / 4343 (pb) | 804.2 ± 0.7 / 804.3 ± 0.9 | 803.7 ± 0.5 / 804.4 ± 0.8 |
| DY+j FO, seeds 4242 / 4343 (pb) | 160.0 ± 0.4 / 160.7 ± 0.2 | 160.7 ± 0.3 / 160.2 ± 0.3 |
| DY MC@NLO, 20k events, seed 4343 (pb) | 800.2 ± 5.3 | 804.9 ± 3.9 |
| tt̄ MC@NLO, 20k events, seeds 4242 / 4343 (pb) | 678.5 ± 3.3 / 673.4 ± 3.8 | 678.5 ± 3.3 / 673.5 ± 3.8 |
| Event flavours (about 40 keys of initial and final flavours), largest pull | DY 1.9 and 2.6, tt̄ 2.5 and 1.7 | |

- Unit tests: the grouped flavour-map tests now check both counts (configurations and physical rows) and read the rows from `class_rows`. The p p > e+ ve virtual has one row per P directory (one Born class); p p > e+ e- keeps the per-row MadLoop filters (two classes).
- IOTest drift, not regenerated: every FKS golden `fks_info.inc` (new row tables), and the grouped goldens (`test_wprod_fksew`, `test_ppw_fksall`, `test_pptt_fksrealew`) have fewer FKS configurations, with the Born, `born_hel.f`, `b_sf_*`, `parton_lum_*`, `genps.inc` and `leshouche` files sized by them. The `MC_EVALUATE_PROVIDER_BATCH` drift and three Fortran-run tests (`test_native_frame_masks`, `test_virtual_finite_common`, `test_fxfx_fixed_order`) fail at HEAD as well.
- The grouped oracles, the K15 pair-list test and the soft and collinear tests.
- Fixed order and MC@NLO, grouped against ungrouped, two seeds, DY+j and tt̄; event flavour composition against ungrouped.
- Cost: in-job timings of DYJ and TTJ on nic6 against main, then the four grouped jet rows of the paper table again.
- IOTest goldens with grouped FKS output drift; they are reported, not regenerated.

### K20: grouped Born support caches (code done 2026-12-23; the K13 cost cells are to be run again)

Why: the K13 cost check measured grouped MC@NLO in Fortran at 0.48 (DY+j), 0.41 (EE+2j) and 0.84 (tt̄+j) of main's speed. Grouped runs half (DY+j) or a third (EE+2j) of main's integration points, at 4.0 and 6.3 times the cost per point. 95–100 % of the extra cost per point is in the Born and the real; rows per configuration, the virtual and the channel counts are not the cause. Details: validation notes, "Grouped MC@NLO cost: where the factor of 2 goes".

Fix, all in `madgraph/iolibs/born_support.py`. Steps 1 and 2 (cause A) come from PR #690, which fixes the Fortran Born helicity filter (`0415aeb1c5`, open against main on 2026-12-23, merged here the same day): its `coupling_names` flattens flavour mappings, and its certifier accepts `TYPE(FLV_COUPLING)` arguments that are only read. It certifies grouped W+j `homogeneous_G` and accepts the HELAS proof for grouped DY, tt̄ and tt̄+j. On this branch grouped DY, W+j, DY+j and EE+2j now come out `homogeneous_G` (they were `exact_compact_state`). Checks: validation notes, "PR #690 merged here".
1. `helicity_matrix_metadata`: a flavour-mapped coupling has degree d in g when every flavour member has degree d (the Z and photon couplings of u- and d-type rows 0, the gluon 1). The per-amplitude degree proof then runs as for an ungrouped matrix. A mapping whose members differ in degree, or have an unknown degree, keeps the exact key.
2. `explicit_helas_dependencies`: certify a HELAS routine that takes `TYPE(FLV_COUPLING)` arguments and reads only their `%VAL(k)%P`, `%PARTNER(k)` and `%PARTNER2(k)`, when `MODEL_OBJECT` holds only types. The pointer targets are model couplings that `init_flv_couplings` binds and that the matrix's flavour mappings name, so step 1 covers them. Module state and other calls stay rejected. This reverses one assertion of `test_flavour_coupling_records_preserve_the_dependency_proof`, which keeps such a routine uncertified on purpose.
3. `provider_adapter`: with `physical_fks_classes`, key the cached amplitudes by the sector's Born flavour row (a sector → row table from the record) instead of the sector. The in-place rescale of stored results keeps its sector condition. **Done on this branch (2026-12-22):** the adapter declares `born_rows(nsector)` from the record's `born_flavor_index` (1 when missing, as `BORN_FLAVOR_INDEX_D`) and compares rows in the active-slot test and the LRU scan; the context key stays. Regenerated from the K13 grouped DY+j records, the six adapters change only there, and their row tables equal `BORN_FLAVOR_INDEX_D` of the provider's `matrix.f`; the twelve ungrouped adapters are unchanged. That is the key of the hand patch's FIX cell. Unit test `test_flavour_class_sectors_share_amplitudes_by_born_row`. **Merged 2026-12-23**, with one line added: the adapter tells `SBORN` the row of the amplitudes it restores, else the sharing is lost when lanes of different rows alternate (`vector_size` > 1). Checks and timings: validation notes, "K20 step 3 merged here". PR #690 also stops an empty helicity filter, learned at an unset point, from giving a zero Born that other sectors of the row could reuse. With both, the short local grouped DY+j run takes 1153 CPU seconds instead of 4044.

Tests (steps 1 and 2: those of the main fix, plus): a grouped output with Z couplings (`p p > e+ e- [QCD]`) is certified `homogeneous_G`; a mapping with members of different degree stays exact; the certifier accepts a flavour-matrix vertex and still rejects module state and unknown calls; two sectors of one Born row share a cache slot and two rows do not.

Validation: MC@NLO DY+j and EE+2j grouped, before and after, cross sections within statistics; the K13 cost cells again (all four columns: the Born provider is Fortran in each of them until 3c).

Expected gain, measured with a hand patch of the compiled grouped DY+j output (manneback job 12412026, in-job against main's Fortran):
- DY+j: per point, the grouped Born costs 1.13 and the real 1.10 times main's (from 9.9 and 4.9); the whole point within 6 %. Speed at 5000 events goes from 0.56 to 1.71 of main's Fortran: 1.48 with steps 1 and 2 alone (the HEL cell), the rest from step 3 (seed 43; seed 42 ran on a core slowed by other jobs, 0.54 to 1.34). The cross sections are unchanged to the printed digits. At fixed precision (CPU × σ²), from 0.21 to about 0.8: per point, the grouped variance stays about 14 % above main's.
- EE+2j (estimated from the per-point costs, not run): from 0.45 to about 2.6 in CPU at 5000 events, and from 0.26 to about 1.4 at fixed precision.
- tt̄+j: only step 3 applies; from 0.84 to about 1.0.
- The grouped SIMD columns gain through the Born, which is still the Fortran provider and 60–65 % of their time today; their MadMatrix real escapes cause A, which is why they gain 1.7–2.0 over their own Fortran. DY+j AVX2: from 0.89 to about 1.9 of main's Fortran.

Grouped speed at a fixed number of events then rewards its smaller number of channels, which gives a larger cross-section error (×1.45 for DY+j, ×1.35 for EE+2j). The paper table should also give the cost at fixed precision, or run at a fixed `req_acc`.

### Phase 3c: MadMatrix Born (decided 2026-12-19; 3–5 weeks; started 2026-12-22, session `p3c-born`)

Why: with the reals batched, the Fortran Born provider is the largest matrix-element cost in FO. In a tt̄ `gg` job at width 16 it takes 26 % of the time (17 % in its HELAS routines), against 10 % for the batched reals and about 4 % for the virtual. MC@NLO uses the same provider. Measurements are in the notes, "Born and virtual in fixed order".

Principle (revised 2026-12-22 after step 0, decision 9): MadMatrix computes the helicity amplitudes, the costly HELAS part, in batches, and the colour and spin algebra next to the JAMPs. The algebra's results do not depend on the FKS sector: the Born of each squared order, the per-helicity squares, the colour-linked and spin-correlated Borns and the colour-flow weights. The Fortran provider (`madgraph/iolibs/born_support.py`) only maps each FKS sector to them. The first version of this plan kept the algebra in the Fortran provider.

Today the provider works as follows:
- `born_evaluate` → `mcb_provider_<n>` computes `SAVEAMP`, the per-diagram amplitudes of every helicity, once per point.
- From them, `BORN` builds:
  - the Born of each squared order;
  - the spin-correlated term (`ANS(2)`, from the two helicities of the sector's gluon `glu_ij`);
  - the colour density behind the colour links (`sb_sf_density`);
  - the flows and the diagram weights.
- An LRU cache reuses the amplitudes across the FKS configurations of a point.

Design:

1. **UMAMI output.** Add an output key `UMAMI_OUT_COLOR_AMPLITUDES` (name to agree), a minor ABI bump (1.5 → 1.6), as `UMAMI_OUT_SQUARED_ORDERS` was for the real contract.
   - It returns the colour-flow amplitudes of every helicity and amplitude order: complex, shape (helicity count, amplitude-order count, colour count). Helicities removed by the filter are zero.
   - Together with the existing `UMAMI_OUT_DIAGRAM_AMP2`, which gives the multichannel weights, it covers everything the FKS Born needs.
   - Write it in the helicity loop of `sigmaKin`, before the colour sum, and only when it is requested.
   - CPU and SIMD first; GPU after (decision 4).
   - Agree the key with the #512 author.

   JAMPs are returned rather than per-diagram amplitudes. There are fewer of them (colours against diagrams), they do not depend on MadMatrix's diagram-level optimisations, and the mixing of amplitudes into JAMPs runs in SIMD.
2. **Output.**
   - `--me_exporter=mg7` also builds one MadMatrix library per Born provider (`PMM_B<born>_B`), from the same Born matrix element as `born.f`.
   - A Born manifest records:
     - the provider and its contexts;
     - each sector's Born flavour row;
     - the map from the Fortran Born helicity index (`born_nhel.inc`, with its `SKIP` pairs) to the MadMatrix helicity index;
     - the squared orders and the capabilities.
   - Output refuses a library whose colour basis or colour matrix differs from `born.f`'s.
   - As for the reals, a Born that depends on μ_R beyond α_s keeps the Fortran provider.
3. **Provider.**
   - `born_support.py` generates, per provider, a routine that builds every result of today's reuse path from JAMP and the diagram weights: the colour half of `BORN`, with the per-order g rescaling.
   - In `mcb_provider_<n>`, a miss in the LRU first looks up a prefetched result, matching the momenta in the ME frame, the flavour, g and the model epoch. A hit fills the provider from it; anything else runs today's Fortran `sborn`.
   - Requests that JAMP does not cover stay on Fortran: the single-helicity Born of EW Sudakov and the extra counterterm MEs (`extra_cnt`).
   - In record mode the provider must not cache.
4. **Bridge.** Generalise the FO queue of Phase 3b to Born requests:
   - record;
   - one dispatch per Born library and cohort;
   - exact lookup;
   - counters per kind (requests, batches, hits, misses, unused, failed).
5. **FO prefetch.**
   - The prefetch pass records the Born requests through the same call chain (`sborn_amp_frame` → provider in record mode).
   - It records them at the Born points `sigint` evaluates: `p_born` (n-body and counterterms), `p_born_coll`, `p_born_ev` and `p_born_norad`.
   - A request it misses is evaluated alone, which costs time only.
6. **MC@NLO.** Once FO works, Born requests join the provider waves of `mc_native_cohort`.

Step 0, before the design work: measure. Time the HELAS part of the Fortran provider against a standalone MadMatrix SIMD Born (|M|² only) for the tt̄, tt̄j and W+jj Borns, at `simd_128` and `simd_256`/`avx512y`. The mg7 default needs this phase whatever the saving (decision 13), so the measurement sizes the work and sets the expected gain. Step 0 also shapes the interface so that Phase 3e can remove the Fortran pieces of design point 3 without redoing it.

Step 0 results (2026-12-22, `dev/notes/nlo_madmatrix_born_phase3c.md` on `p3c-born`), on nine Borns of tt̄, tt̄+j and W+jj:
- MadMatrix is 2.2–5.8× faster than the Fortran HELAS for the full helicity sum at `simd_256`/`avx512y`, and 1.2–2.5× at `simd_128`.
- The Fortran provider's work per point over all FKS sectors costs 12–26× one MadMatrix evaluation plus the C++ algebra, at cluster widths.
- The Fortran colour and spin algebra costs 0.4–9 µs per extra sector; the C++ algebra for all sectors together costs 0.002–0.53 µs.
- |M|² agrees to a median of 2–6e-16, but up to 8.6e-12 at near-singular points, so 1e-12 at every point is out of reach (see Validation).
- The MadMatrix helicity order is the Fortran Born's for all nine Borns.

Progress (2026-12-22, `p3c-born`, not committed): steps 1 to 4 are done.
- The UMAMI 1.6 draft adds the outputs `UMAMI_OUT_HELICITY_MATRIX_ELEMENTS`, `UMAMI_OUT_COLOR_CORRELATED`, `UMAMI_OUT_HELICITY_FLIP`, `UMAMI_OUT_COLOR_FLOW_WEIGHTS` and `UMAMI_OUT_COLOR_AMPLITUDES`, with metadata keys for their shapes. It stays a local draft until the #512 author agrees.
- The exporter writes `nlo_born_manifest.json` and builds one `PMM_B<born>_B` library per Born provider.
- All 32 libraries built for DY, tt̄, W+j and tt̄+j, grouped and physical, match the Fortran Born of their output: the algebra to 1e-13 per row, the amplitudes within the tolerances of Validation, and a batch gives the same bytes as single events.
- Not run yet: the `born_support` and export unit-test directories, the IOTest drift, a Born with several squared orders.
- Steps 5 to 8 are left. 3c's design puts one Born bridge for all P dirs in `Source/BornSupport`, with a Fortran library loader (design point 4). Its step-5 hand-over also proposes, not yet decided, to evaluate at unit couplings and rescale by g^QCD e^QED as the real bridge does: a change of α_s at the same momenta then needs no new evaluation, and the lookup key of design point 3 drops g.

Validation:

- **Pointwise, per physical Born row,** against the Fortran provider (L2, G2). Since step 0 the amplitudes need the 99.9th percentile of the relative difference below 1e-12 and its maximum below 1e-10, and the algebra, run on MadMatrix's own JAMPs, 1e-13:
  - the Born, its squared orders and the per-helicity weights;
  - the colour- and charge-linked Borns;
  - the multichannel weights;
  - the spin-correlated term. It depends on the relative phase of the two gluon helicity states, so it also tests that the MadMatrix `vxxxxx` and ME-frame conventions match the Fortran ones.
- **FO.** At the same width, the MadMatrix Born prefetched and evaluated alone must give byte-identical output, with 0 misses. Against the Fortran Born, results must agree within statistics. Run DY, tt̄, W+j and tt̄j, grouped and physical.
- **Cost (L9).** Born share before and after, on pinned cores, at `simd_128` and `simd_256`/`avx512y`.

### Phase 3d: virtual numerator in MadMatrix (requested 2026-12-19; size set by step 0; started 2026-12-22, session `p3d-virtual`)

Why: for p p > t t~ the virtual is small, about 4 % of an FO job with the virtual trick. For more complex processes the MadLoop numerator dominates, and it is the tree-like, SIMD-friendly part of the virtual. The numerator is:
- the loop-wavefunction recursion that builds the coefficients of each loop numerator (`coef_construction_*.f`, `UPDATE_WL`, the `DP_TERMINAL_WL` path of K1);
- the Born amplitudes of the interference (`helas_calls_ampb_*.f`);
- the UV and R2 counterterm amplitudes (`helas_calls_uvct_*.f`);
- the colour contraction in `loop_matrix.f`.

The reduction calls (`loop_CT_calls_*.f`) are not part of the numerator. They give each loop's propagators and masses, and the reduction step needs them with the coefficients.

Principle, as for the Born:
- MadMatrix computes the numerator in batches, in C++ behind a UMAMI interface.
- The reduction stays a per-lane step fed with the coefficients. NinjaRS, TIRust, COLLIER and CutTools are already behind MadLoop's interfaces.
- MadLoop's stability checks stay unchanged: the rotation test, the second reduction and the quadruple-precision rerun with the `mp_*` routines. An unstable point is redone in Fortran.

Design points:

1. **Interface.** A UMAMI extension for one-loop numerators.
   - Inputs:
     - the momenta;
     - α_s;
     - the flavour (`VIRTUAL_FLAVOR_INDEX_D`);
     - the helicity, which FO samples once per point with `PickHelicityMC`.
   - Outputs:
     - the coefficients of each loop family, in MadLoop's monomial order (`polynomial.f`), colour-contracted with the Born;
     - the counterterm part.
   - Define it with the Born output of Phase 3c: same library and same helicity map.
2. **Generation.** MadMatrix writes the loop-wavefunction recursion in C++, from the same loop matrix element as MadLoop.
3. **Reduction.** It runs lane by lane through the existing reduction interfaces. Batching the reduction itself is a later question.
4. **Prefetch.** The virtual-trick decision draws `ran2` inside `sigint` (`fks_buffered.f:1658`). The prefetch pass draws it per lane and keeps it, as `fo_MC_integer` keeps the FKS pick. It then records a virtual request only for the lanes that will evaluate the virtual.
5. **Grouping.** Per-lane flavour, as in Phase 3.
6. **Precision.** Double precision first. Step 0 decides how unstable points are rescued without the Fortran `mp_*` routines (MadMatrix double-double, `FPTYPE=dd`, is the candidate); Phase 3e does it.
7. **MC@NLO.** Virtual requests join the provider waves, after FO.

Prior art: pyAmpliCol (`pyamplicol/`) already evaluates one-loop virtuals lane by lane. It has numerator coefficients per loop family, NinjaRS and TIRust reduction, stability checks and a C API (`rusticol_virtual_*`). Step 0 compares its coefficient layout and costs with MadLoop's and decides what MadMatrix reuses.

Step 0: profile the virtual of more complex processes, for example `p p > t t~ j [QCD]` and `p p > e+ e- j j [QCD]`. Split the time into numerator construction, reduction and stability reruns. The result sets the gain and the size of the phase. Step 0 also decides whether the reduction is called from C++, as pyAmpliCol does, or through MadLoop's Fortran interfaces, and how unstable points are rescued (point 6). Any design keeps COLLIER's global-cache call sequence consistent within a flavour row (K18).

Validation:
- coefficients per loop family against MadLoop, 1e-12 relative;
- finite part and poles per point against MadLoop, 1e-9 (L2, G2);
- the fraction of unstable points and of quadruple-precision reruns unchanged;
- FO with the virtual prefetched against evaluated alone, byte-identical, 0 misses;
- cross sections against the Fortran virtual.

Order: in parallel with Phase 3c (decision 14). The numerator generation and its validation against MadLoop standalone do not need 3c. The interface, the prefetch and MC@NLO reuse the output, helicity map and bridge of 3c, and follow it.

Step 0 (done 2026-12-22, `dev/notes/nlo_madmatrix_virtual_phase3d.md` on `p3d-virtual`):
- With one helicity per point, the numerator is 21 % of a virtual call in tt̄+j, 34 % in ungrouped e⁺e⁻jj and 45 % in grouped e⁺e⁻jj. The reduction and its stability test are the rest. The port alone makes a call at most 1.27×, 1.52× and 1.80× faster.
- With the virtual trick, the numerator is about 6 % of the CPU in tt̄+j and 2.7 % in grouped e⁺e⁻jj.
- Proposed design: a C++ numerator over SIMD lanes; the reduction called from C++ through fixed shims; unstable points redone by a second library, built from the same source with `FPTYPE=dd`; COLLIER cache sets per process and flavour row, as in K18.
- Its note lists ten changes to this section ("Changes to the plan's Phase 3d"). They go in once the user approves the design. Item 8 is not 3d's work: K1 was reopened in the known issues and fixed on this branch on 2026-12-22.

### Phase 3e: no Fortran matrix elements in mg7 outputs (decided 2026-12-22; size set by 3c and 3d)

Why: after 3c and 3d, an mg7 output still writes and calls generated Fortran matrix-element code. Phase 5 makes mg7 the default only once it does not (decision 11).

| Piece | Today | Replacement |
|---|---|---|
| Reals and Borns that depend on μ_R beyond α_s (K4) | Fortran for every backend (`madmatrix/output.py:612-635`) | MadMatrix computes those parameters per lane from μ_R, as it computes the α_s-dependent couplings |
| Single-helicity Born of EW Sudakov | Fortran (3c design point 3) | Phase 3f. It needs more than a single-helicity Born, so 3e refused `--ewsudakov` on mg7 outputs until 3f, merged 2026-12-24 |
| Extra-counterterm MEs (`extra_cnt`) | Fortran | MadMatrix libraries built like the Born ones |
| Born prefetch misses (FO) | Fortran `sborn` | MadMatrix alone, at width 1 |
| Born colour and spin algebra: colour and charge links, spin-correlated term, colour density, multichannel weights | generated Fortran (`born_support.py`) | C++ next to the JAMPs, built in 3c (decision 9); 3e removes the Fortran algebra from mg7 outputs |
| Rescue of unstable virtual points | quadruple-precision Fortran (`mp_*`) | as decided in 3d step 0; MadMatrix double-double (`FPTYPE=dd`) is the candidate |
| Reduction calls | MadLoop's Fortran interfaces (`loop_CT_calls_*.f`, `COLLIER_interface.f`) | as decided in 3d step 0; the external libraries may stay Fortran |
| Fallback after a failed first call | Fortran from then on | none: a failure stops the run with a message |
| In-run oracle (`MG7_MC_REAL_ORACLE_PERIOD`) | Fortran reals compiled into the same executable | a two-output comparison: the same momenta recorded in an mg7 run and replayed through a `--me_exporter=fortran` output |

Rules:
- Each item starts when the phase it extends has its interface. Four need neither 3c nor 3d and can start now: the inventory behind G7, the μ_R-dependent reals, the removal of the Fortran fallback, and the two-output comparison (which 3c and 3d then use for their own checks).
- A process or option that MadMatrix cannot evaluate is refused when the output is written, with a message that points to `--me_exporter=fortran`. There is no silent fallback.
- Done when the mg7 output of every process in the validation set holds no generated Fortran matrix-element file and calls none at run time (gate G7, checked by a test over the output tree).

Validation: each item pointwise against the Fortran output at the G2 tolerances as it lands, and the whole in Phase 4b.

### Phase 3f: EW Sudakov on MadMatrix (decided 2026-12-23; size set by step 0)

Why: the tree matrix elements of `--ewsudakov` exist only in Fortran, so an mg7 NLO output refuses it. Without this phase, the switch of Phase 5 would make the default output refuse it too. The same holds for the other Borns that 3e refuses (polarised legs, decay chains, bound states, couplings that follow μ_R outside `running.py`); no phase covers those yet.

What the Fortran evaluates per Born point and helicity (`ewsudakov_wrapper.inc`), and what replaces it:

| Piece | Fortran today | MadMatrix |
|---|---|---|
| Base amplitude squared, at the LO1 and the LO2 | `sborn_onehel`; `ewsudakov_goldstone_me_N.f` where a longitudinal W or Z becomes its Goldstone boson | the amplitudes of the Born and of the Goldstone processes, one helicity row each |
| Interference with the SU(2)-partner amplitudes | `ewsudakov_me_N.f`: partner momenta reshuffled to the new masses, colour matrix between two bases | the same contraction in C++, next to the amplitudes |
| Derivatives in six model inputs (G_F or 1/α, M_Z, M_W, m_t with its Yukawa, M_H, tadpole switch) | `numder_*.f`: 12 more evaluations per helicity, `COUP()` before each | one derivative along a fixed direction, from a library built with dual numbers; library instances with shifted inputs (`umami_set_parameter`) are the cross-check |

The logarithms and their coefficients (`ewsudakov_functions.f`) and the weights (`compute_ewsudakov_buffered`) are not matrix elements and stay Fortran.

Contract: the branch `madspace-fks` already has a C++ `EWSudakov` that takes these blocks through four provisional UMAMI outputs (`UMAMI_OUT_EW_SUDAKOV_DIAGONAL`, `_LO2`, `_DERIVATIVES`, `_INTERFERENCE`), today filled by a Fortran provider. 3f fills the same outputs from MadMatrix, so that MadFKS and madspace share one library.

Before any key is fixed: the two drafts collide. Outputs 15 to 19, metadata 18 and input 19 mean different things in our 1.6 draft and on `madspace-fks`, and `UMAMI_OUT_COLOR_FLOW_WEIGHTS` has another number and another shape. One key list has to be agreed with the authors of `madspace-fks` and of #512. Settled on our side since 2026-12-23: every key of `madspace-fks` keeps its name, number and shape, ours come after (`2e4d3dd932`; list in section 8 of the note).

Step 0 (2026-12-23, `dev/notes/nlo_madmatrix_ewsudakov_phase3f.md` on `claude/nlo-phase3f-ewsudakov-550579`, merged):
- A prototype reproduces every block of the Fortran per helicity on six processes: amplitudes and interferences to 3e-15, derivatives to the accuracy of the central difference.
- EW Sudakov takes 54–64 % of a fixed-order `[LOonly]` run on lemaitre4 and 25 % of `p p > t t~ [QCD]`.
- The six parameter shifts are constants times one logarithm, so one directional derivative replaces the 12 extra evaluations. Central differences fail in mixed precision; dual numbers do not (Dual numbers, below).
- Proposed: one library per Born with one compile unit per amplitude, a second library built with dual numbers for the derivatives, the full helicity sum instead of sampling, and calls batched with the Born prefetch. One point at a time, MadMatrix is slower than the Fortran in most processes.
- `--ewsudakov` uses physical flavours since 2026-12-24, also with `set nlo_flavor_grouping True` (it stopped with `KeyError: 81`, with any exporter). Still to do: one set of amplitudes per physical flavour class.
- An mg7 output of the EW Sudakov model did not compile, even without `--ewsudakov`: the independent parameters of `Parameters.cc` were not filtered to those in use. Fixed for every loop model (`a74be42ce3`, merged 2026-12-24). In the complex-mass scheme `loop_qcd_qed_sm_Gmu` still does not compile: `real`, `imag` and `abs` lack an overload for `cxsmpl` (fix tried in the review).
- The bridge has to read the card the Fortran compiles, since `--ewsudakov` sets every width to zero. Done (`ab80e8459e`, `9238d2536c`).
- Found by the review and fixed on 2026-12-24 (`a62b729342`, merged here): a fixed-order `[LOonly=QCD QED] --ewsudakov` run with an LO2 stopped at grid setup.
- Two questions about the Fortran itself: it adds a helicity-0 photon for some partners (2 to 5e-4 of the Born in ud̄→W⁺g), and the printed cross section contains the Sudakov weights of both `sud_mod` values added up.

Dual numbers: a separate MadMatrix feature on main (`dev/notes/madmatrix_dual_numbers.md` on `claude/upbeat-leavitt-23a6ae`, not committed). A library built with `DUAL=1` returns the matrix element and its exact derivative along one direction in the model parameters. One evaluation costs 1.6 to 3.4 plain ones per helicity, against 3 for a central difference, so the gain is accuracy and mixed precision rather than time.

Out of scope: `output ewsudakovsa` and the reweighting that uses it (including the density kernel). They can take the same library later.

Validation, against `--me_exporter=fortran`:
- the reference first: since PR #512 the Born derivatives of a fixed-order run are exactly 0 on main, and `[QCD] --ewsudakov` event generation hangs. Fixed here by `8f940722a9`, which the Fortran reference needs. `output ewsudakovsa` was right all along;
- each block pointwise, per helicity, at the G2 tolerances, with the derivatives at the accuracy of the central difference;
- `e+ e- > t t~`, `p p > t t~` (LO1 and LO2), `p p > z z` and `p p > w+ z` (Goldstone bosons), at fixed order and `[LOonly]`;
- G7 with no `ew_sudakov` entry.

### Phase 4a: grouping core on the Fortran exporter (after the items before 4a; 1–2 weeks, mostly machine time)

Runs alongside 3d and 3f, on Tier A. It covers what does not depend on the matrix-element exporter:
- L1 structure for the whole process set (G1), and its CI script. Compare the sectors of a directory's own Born only: a grouped output also lists one soft-gluon configuration per other Born of its MC histories (`BORN_FKS_MAP_D`), which is not integrated. That is the 264 against 232 of DY+j. Compare the propagator codes and vanishing diagrams of `configs_and_props_info.dat` (K22) and the pairs (i, j) of every physical real (K32), and include labels that leave out members of a merged group (K25, K31, K34, K35), two process lines (K36) and single-flavour processes with several quark lines (K26). The kit has a script for sectors and pairs (`pairs2.py`).
- L2 for the Fortran evaluators: grouped against ungrouped per physical row (the Fortran half of G2).
- L5 soft and collinear limits (G3).
- L6 fixed order and MC@NLO, grouped against ungrouped, three seeds (G4 on Fortran). These cross sections are the references of 3c, 3d, 3e and 4b.
- The event part of L7 for the Fortran exporter, for every NLO+PS process: S and H fractions, `SCALUP`, flavours and distributions, grouped against ungrouped. K22 changed all of them and no total rate. Where the Born does not depend on the flavour (tt̄, tt̄+j) both outputs run the same random sequence, and events compare one by one.
- Non-finite points: `add_wgt` drops them, and only the NLO+PS driver reports it. A fixed-order result can then be a few per cent off with no message (seen in 3f). Fixed order reports them too since 2026-12-24 (`4e24e82c45`, merged here): read the count in every L6 run.
- The L10 items about grouping: the four-fermion fallback (K9), restricted models, `--mask=False`, more than 64 mask bits (K11) and a model edited after import.
- The CI fixtures: the G1 structure script, and DY grouped against ungrouped at fixed order and MC@NLO.

Not in 4a, because 3c to 3e change them: offload pointwise (L3), batch integrity (L4), the mg7 events and the shower (rest of L7), other features (L8) and performance (L9). They run once, in 4b.

### Phase 4b: full campaign on the mg7 path (after Phases 3e and 3f; 2–4 weeks, mostly machine time)

See the [Validation plan](#validation-plan). Every level runs on `--me_exporter=mg7`, grouped and ungrouped, against the Fortran references of 4a: L2 for the MadMatrix real, Born and virtual (G2), L3, L4, L6, L7, L8, L9, the rest of L10, and G7. Results go to `dev/notes/nlo_flavour_grouping_validation.md`.

### Phase 5: one default switch, CI and docs (3–5 days)

When gates G1–G7 pass on the mg7 path, switch both defaults together (decision 12): NLO output uses `--me_exporter=mg7`, and `nlo_flavor_grouping` becomes `auto` (follow `apply_flavor_grouping`). `--me_exporter=fortran` and ungrouped output stay available as options. The run-card keys `nlo_real_backend` and `vector_size` become visible, with defaults set from the L9 measurements.

All the defaults change together here: `--me_exporter=mg7` and grouping, the output mode `output mcatnlo_fortran PATH` that gives back the Fortran output (decision 28), and `hel_recycling_real = hel_recycling_born = True` (decision 25).

Two more settings to decide here, from the timing on Turin (2026-12-27, MC@NLO, EPYC 9655, 12 cores, wall time without compilation, mean of two runs):

| Process (events) | main, Fortran | grouped, recycled (`5c574c66e4`) | + Born SIMD | + Born SIMD and NinjaRS |
|---|---|---|---|---|
| e⁺e⁻ (1M) | 110 s | 120 s | 113 s | 105 s |
| tt̄ (200k) | 68 s | 57 s | 52 s | 54 s |
| e⁺e⁻j (200k) | 259 s | 202 s | 180 s | 215 s (6 % more points) |
| tt̄j (30k) | 839 s | 218 s | 198 s | 174 s |

- **`nevt_job`.** These runs split the events in jobs of 5000. With the default (-1, one job per channel), grouping leaves too few jobs: e⁺e⁻ took 340 s and e⁺e⁻j 326 s, against 192 s and 268 s with main, at the same or less CPU time.
- **`vector_size`.** 16 here; the default is 1.
- Compilation: 1.3 to 1.6 times as long as the Fortran output with recycling, since the build work of 2026-12-28 (tt̄j: 115 s against 71 s, `dev/notes/nlo_madmatrix_compile_time.md`). The runs of the table were made before it (432 s against 98 s).
- What is left: phase space, PDFs and the integrand take about half of the CPU time in tt̄j and over 60 % in e⁺e⁻j, 20 to 50 % more than on main. The matrix elements are no longer the largest part.

Decided by the user on 2026-12-30 (decision 30): grouping stays on for every process that supports it, at fixed order too, and `nevt_job` is 5000 by default. Measured on a 24-core Xeon Silver 4214, three seeds or fewer, rates in agreement:

| Fixed order, CPU for equal precision (main, Fortran = 1) | mg7 grouped | mg7 ungrouped | mg7 grouped, `simd_256` |
|---|---|---|---|
| `p p > e+ e-` | 1.36 ± 0.18 | 0.83 ± 0.07 | 0.91 ± 0.05 |
| `e+ e- > j j` | 1.56 ± 0.60 | 0.86 ± 0.21 | 1.23 ± 0.48 |
| `p p > e+ e- mu+ mu-` | 1.13 | 0.47 | 0.85 |
| `p p > w+ j` | 0.91 ± 0.10 | 0.97 ± 0.18 | 0.72 ± 0.11 |

| MC@NLO, wall time | main, -1 | main, 5000 | grouped mg7, -1 | 1000 | 2500 | 5000 | 10000 |
|---|---|---|---|---|---|---|---|
| `p p > e+ e-`, 500k events | 434 s | 183 s | 1056 s | 306 s | 299 s | 306 s | 320 s |
| `p p > e+ e- j`, 100k events | 375 s | 323 s | 358 s | 163 s | 171 s | 181 s | 238 s |

At the same `nevt_job` of 5000, grouped mg7 is slower than main for DY (306 s against 183 s; 222 s with `simd_256`) and faster with one jet (181 s against 323 s; 148 s with `simd_256`).

So the cost of grouping at fixed order for a Born with one quark line is accepted; `set nlo_flavor_grouping False` avoids it. The multicore reweighting does not follow the default 5000: it keeps one process per core, since each process loads the matrix elements again. Open: the automatic backend takes `simd_512` on this processor, where `simd_256` needs 25 to 30 % less CPU.

State on 2026-12-30, evening: the switch, the tests, the documentation and the grouped `[noborn=]` are merged on `claude/nlo-phase5-defaults`. The whole unit suite passes there but for the known macOS failures and the known IOTest drifts. Left:

- The full CI, and the IOTest references (not touched: the user decides).
- Before a release with grouped `[noborn=]`: PR [#731](https://github.com/MadGraphTeam/MadGraph7/pull/731). A flavour class compares only the first coupling of a vertex, so a model beyond the SM whose flavours differ in a later one would silently get a wrong matrix element. The shipped loop models are safe.
- `[LIxtree=]` keeps physical flavours: its event generation stops (CT692), so no rate with several flavours could be checked.

The preparation list below was written before the work and is kept as a record. The switch was being written on `claude/nlo-phase5-defaults` (started by the user on 2026-12-30); this list comes from a check of the code at `34224056f6`:

Before the switch:

1. Phase 4b: the replays of tt̄jj and bb̄μμg, and the verdict on `p p > e+ e- j j` at fixed order.
2. Stops that the new defaults would add. K31, K36 and K41 are fixed (merged 2026-12-30). What grouping still refuses at `generate` (`/ b` or `$$ b` on part of a merged group, `check_nlo_flavor_restrictions`; common Borns with other real emissions, K57, K58) takes physical flavours with a message. `[noborn=]` is grouped too (the user, 2026-12-30), since `output madevent` handles several flavour rows (`d34c576cce`). The old entry points of the standalone MadLoop outputs give the first flavour row only: they keep physical flavours.
3. Spin 3/2 and 2 in the MadMatrix trees: nothing refuses them and the wavefunctions have 4 components. Confirmed by a run: `g g > t t~ g` with a graviton gives 8.7e-2, and 1.10e-3 with Fortran; an external graviton does not compile. It concerns LO mg7 too. Refuse them in the common exporter.
4. Measure at fixed order the mg7 output, grouped at `vector_size` 16, against ungrouped main for four leptons, e⁺e⁻jj, W+j and DY: with the Fortran exporter grouping took 5.6, 4.0 and 2.2 to 2.7 times more CPU for some of them (Phase 4a). And MC@NLO with a few values of `nevt_job`.
5. Tests that need the Fortran output (IOTests, polarised legs, files of the Fortran reals) name it, while the defaults are still off.

The switch:

- mg7 only for the plain NLO output. `standalone_fortran --fks`, `ewsudakovsa` (used by the reweighting) and `compute_widths --nlo` share `do_output` and stay on Fortran.
- `output mcatnlo_fortran PATH` (decision 28). Grouping is fixed at `generate`, so this output has grouped flavours unless `nlo_flavor_grouping` was set to False before.
- The check for processes that MadMatrix refuses comes before the old directory is deleted; today all of them but the OLP one come after.
- `vector_size` is hidden: it must be written in the card or be resolved at launch, or a new mg7 output with an older card runs at 1 without a message. `nlo_real_backend` of `default_run_card_nlo.dat` is overwritten at output today.

After the switch: a short campaign with exactly the new defaults (no run has had all of them together), the full CI, then the docs.

To decide by the user: Fortran automatically or a stop for refused processes; the CPU cost of grouping at fixed order; and the reference files.

CI:

- Move the grouped-virtual oracles and the `mixed_wj` offload tests to PR jobs, or to a nightly job.
- Add two small grouped-against-ungrouped cross-section tests (FO and MC@NLO, DY), and one grouped offload MC@NLO run at `vector_size` 16, scalar backend.
- Give `tests/input_files/nlo_mc_batch_reference` a consumer.
- Add one CUDA NLO test to `gpu_manneback_cuda.yml` and one HIP test to `gpu_lemaitre4_hip.yml`.
- Add the G7 test: an mg7 NLO output holds no generated Fortran matrix-element file.

Docs:

- A Sphinx page under `docs/source/` on NLO flavour grouping and on `--me_exporter=mg7` for NLO, with the run-card keys, the GPU restrictions and when to choose `--me_exporter=fortran`.
- An UpdateNotes entry.
- Update `madmatrix/README.md` and `dev/notes/native_mc_real_validation.md`.

### Gates for the default switch

| Gate | Criterion |
|---|---|
| G1 structure | For every process in the set, the physical subprocesses covered by the grouped output equal the ungrouped ones, symmetry factors included (L1) |
| G2 pointwise | Born, colour/charge links, spin-correlated Born and real agree per physical row to 1e-12 (relative), and the virtual finite part and poles to 1e-9 (L2). The offload agrees with Fortran within the conditioning of the point. The physical NEON baseline already has requests up to 3e-5 near soft and collinear limits (Phase 0), so compare both evaluators against a higher-precision reference at the flagged points. Grouped may not be worse than physical. The counts above 1e-7 and 1e-6 are reported (L3). |
| G3 limits | Soft and collinear limits converge for every physical row of every grouped P dir (L5) |
| G4 cross sections | Grouped against ungrouped, FO and MC@NLO, 3 seeds: every pull below 3, and over all processes and configurations a pull mean within ±0.5 and a width below 1.5 (L6) |
| G5 events | Flavour composition and kinematic distributions agree (χ²/ndf against a second-seed control), the negative-weight fraction agrees, and the Pythia8 shower runs (L7) |
| G6 features and robustness | L8 and L10 pass, or each failure is a documented refusal with a clear message |
| G7 no Fortran matrix elements | The `--me_exporter=mg7` output of every process in the set holds no generated Fortran matrix-element file and calls none at run time. Anything MadMatrix cannot evaluate is refused at output, with a message that points to `--me_exporter=fortran` (Phase 3e) |

G1, G3 and G4 pass first on the Fortran exporter, in Phase 4a. Every gate then passes on the mg7 path, in Phase 4b.

Performance (L9) is reported but is not a gate. Grouping only needs to avoid making runs slower than the physical output.

## Validation plan

### Process set

| ID | Process | Model | What it probes | Existing reference |
|---|---|---|---|---|
| E1 | `e+ e- > j j [QCD]` | loop_sm | simplest grouped final state | K-factor 1 + α_s/π |
| E2 | `e+ e- > t t~ [QCD]` and `mu+ mu- > t t~ [QCD]` | loop_sm | grouped initial leptons; a single virtual row other than 1 (#288) | ungrouped |
| E3 | `e+ e- > b b~ b b~ [QCD]` | loop_sm | identical quarks, `nbody` symmetry (#287) | MG5aMC 2.485e-3 ± 4.4e-5 pb (Oct, lemaitre4 settings) |
| P1 | `p p > e+ e- [QCD]` | loop_sm | several virtual rows, per-row HelFilter (#289), PDF flavour sums | MG5 3.8.0 2093.77 ± 1.91 pb (CI test settings) |
| P2 | `p p > e+ e- j [QCD]` | loop_sm | q q̄ and q g channels, lane leaks at V>1 (#287), offload gain | #512 ungrouped 160.70 ± 0.83 pb |
| P3 | `p p > t t~ [QCD]` | loop_sm | massive, gg and q q̄ | #512 ungrouped 658.45 ± 1.90 pb |
| P4 | `p p > t t~ j [QCD]` | loop_sm | colour-heavy reals, the largest offload gain | Oct MG5aMC FO 661.6 ± 28, MC 657.5 ± 14 pb (other settings) |
| P5 | `p p > w+ j [QCD]` | loop_sm with full CKM | flavour mixing tables (#559), W-charge rows | ungrouped |
| P6 | `p p > w+ w- [QCD]` and `[QED]` | loop_sm, LoopSMEWTest | EW virtual rows, lepton-initiated channels | pre-grouping oracles in tests |
| P7 | `p p > w+ j QED^2=4 QCD^2=4 [QCD QED]` (`nlo_mixed_expansion`) | loop_qcd_qed_sm | mixed orders, multi-order reals (GPU fallback), 152 sectors | test oracle |
| P8 | `p p > e+ e- j j [QCD]` | loop_sm | high multiplicity: output and compile time, where grouping gains most | ungrouped |
| P9 | `g g > z z [noborn=QCD]` | loop_sm | loop-induced, grouped light-quark loops | physical oracle |
| P10 | a polarised NLO process (`p p > w+{0} j [QCD]`) | loop_sm | polarisation frame before the backend (`boost_to_frame.f`) | ungrouped |

Common settings: 13 TeV, PDF 303400 member 0 and classic Ninja, as in the #512 benchmarks, so that the ungrouped #512 numbers can be reused. Seeds 42, 43 and 44.

### Configurations

The matrix is tiered rather than a full cartesian product.

| Tier | Processes | Grouping | Real backend | `vector_size` | Mode | Machine |
|---|---|---|---|---|---|---|
| A (Phase 4a) | all | off, on | `--me_exporter=fortran`, the reference | 1 | FO, MC@NLO | local Mac and Linux, nic6 |
| B (Phase 4b) | all | on (off for control) | `--me_exporter=mg7`: scalar, simd_256/avx512y (NEON simd_128 on the Mac) | 1, 16 | FO, MC@NLO | lemaitre4 / nic6 with pinned cores |
| C (deferred: SIMD first) | P1–P4 | on and off | cuda (manneback H100) and hip (lemaitre4) | 64, 256 | MC@NLO, FO after Phase 3b | GPU nodes |
| D | P2, P3 | on | best CPU backend | 16 | MC@NLO + Pythia8, MadSpin, reweighting | Linux |

### Levels

**L1 Generation and structure.** Count the P dirs, Born and real amplitudes, and virtual rows, grouped and ungrouped. Expand every grouped P dir into its physical rows from `fks_info.inc` and `nlo_real_manifest.json`. The resulting set must equal the ungrouped subprocess set, with identical-particle and symmetry factors. Record output time, compile time and output size. A small script over the two output trees is enough, and it becomes the G1 CI test.

**L2 Pointwise matrix elements per physical row.**

- `output standalone_fortran --fks` multi-point evaluation for B, B_ij and BORNTILDE.
- The FKS standalone real evaluation over all sectors, extending `test_fks_standalone_wj_all_ordered_real_sectors` to the process set.
- `check_poles` and the grouped-virtual oracle for the virtual finite part and poles of every row.
- Compare grouped against ungrouped at the same momenta (G2).

**L3 Offload against Fortran under grouping.** In Phase 4b, through the two-output comparison of Phase 3e. Until 3e, run with `MG7_MC_REAL_ORACLE_PERIOD=1` in dedicated validation runs (never in timing runs), for every Tier B and C backend. Tabulate the exceedances in the same format as the #512 "Pointwise agreement" table (counts above 1e-7 … 1e-3), so grouped and ungrouped are comparable. The H100 pointwise sample is still pending from #512, so do it here for both.

**L4 Batch integrity.** Use `MG7_MC_BATCH_TRACE=1` and `tests/acceptance_tests/mc_batch_trace.py`. Every lane's flavour, momenta and couplings must equal its request, multi-owner calls must occur in MINT modes 0, 1 and 2, and every accepted candidate must be written once. Record and replay one channel with `MG7_MC_DECISIONS` to check determinism. For a per-lane state bug, the lane-recheck harness used for #287 applies: re-evaluate each lane alone with `#MinVirtualFraction 1d0`.

**L5 Soft and collinear limits.** Run `output standalone_fortran --fks --limits` on the grouped outputs, for every physical row of every FKS configuration. All sequences must converge, as for the ungrouped output.

**L6 Integrated cross sections.**

- FO and MC@NLO, grouped against ungrouped, with the same code and settings, for every Tier A process and 3 seeds.
- Compare per channel as well as in total. Map each grouped P dir to the sum of its ungrouped P dirs through `res_1.dat`. FO job splitting depends on timing, so channel-level differences at the statistical level are expected.
- Compare against MG5aMC wherever a reference with matching settings exists.
- Gate G4.

**L7 Events and distributions.** For P1–P4 and E3, compare 100k events, grouped against ungrouped:

- the flavour composition of initial and final states. Flavour fractions from unweighted events fluctuate beyond binomial errors because events are allocated per channel, so compare against a second ungrouped seed and not against the binomial error.
- lepton and jet pT and η, and m_ll / m_tt̄ (HwU, χ²/ndf)
- the negative-weight fraction, `AQCDUP`, `SCALUP` and the `#aMCatNLO` line contents
- the validity of the colour flow in `ICOLUP`
- a Pythia8 shower of the grouped sample, with DJR and pT spectra against the ungrouped shower

**L8 Interplay with other features**, each with grouping on, against the ungrouped output:

- MadSpin on NLO events
- NLO reweighting, including #658 soft-eikonal configurations keyed by flavour and the `apply_flavor_grouping` handling in `reweight_interface`
- systematics
- polarised NLO (P10)
- EW Sudakov (grouped-only writer paths in `export_fks.py:6694`)
- `nlo_mixed_expansion` (P7)
- `low_mem_multicore_nlo_generation`
- lepton cuts (#581/#602) with grouped leptons
- `FKSExplicitSum` per Born class (K5 fix), on more processes than DY and tt̄
- restart with `--nocompile` and a changed backend (it must refuse)
- cluster mode (K7)

**L9 Performance**, reported and not gated:

- Wall time to 10k MC@NLO events and FO wall time, grouped against ungrouped, per backend. Use the #512 protocol: pinned cores, same tree, alternating order, ≥3 seeds.
- Output and compile time.
- Batch occupancy and real fraction from `MG7_MC_BATCH_PROFILE` (this decides K3).
- MadLoop time per call with per-row filters.
- Peak memory against `MG7_NLO_BATCH_MEMORY_MIB`.

Lessons from the #512 timing work apply:

- Only in-job ratios are meaningful on shared nodes.
- Check `Source/BornSupport/helicity_signature.json` (`homogeneous_G`) in every timed output.
- Never reuse a run name.
- `launch -f` repeats the last mode, so always name the mode.

**L10 Robustness and refusals.**

- A four-fermion model must take the physical fallback (K9).
- Forbidden particles in loops (`/` and `$`), with grouping.
- Restricted models: `sm-no_b_mass`, the 4-flavour scheme, and `sm-ckm`.
- `--mask=False`.
- A group large enough to need more than 64 mask bits (K11).
- A model edited after import (must refuse).
- Mixed flavour classes that should stop the run (`fks_singular.f:3751`): show they cannot happen in valid runs.

### Deliverables

- `dev/notes/nlo_flavour_grouping_validation.md`: the tables of L1–L10 with tree hashes, cards and machine details.
- Reference fixtures for the new CI tests (G1 structure script, DY grouped against ungrouped FO and MC@NLO).
- The Phase 5 CI jobs.

## Decisions (2026-12-18)

1. **Option design: a user option.** Grouping becomes the interface option `nlo_flavor_grouping`, replacing the class attribute (Phase 1).
2. **Default after validation: yes.** Once G1–G6 pass, NLO is grouped whenever `apply_flavor_grouping` is True (Phase 5). Since 2026-12-22 this happens together with the mg7 default, once G7 passes too (decision 12).
3. **Mixed-flavour batches: yes.** Scheduled in Phase 3, no longer conditional on L9.
4. **GPU scope: CUDA and HIP both in the gate eventually, SIMD first.** Tier C (GPU) is deferred. Phases 0–4 run on CPU SIMD (NEON `simd_128` on macOS arm64; `simd_256`/`avx512y` on x86 clusters).
5. **Fixed order: add batching.** This is Phase 3b.

## Decisions (2026-12-19)

6. **K3 by per-lane flavour in the SIMD kernels**, with the bridge guard and the packing key (Phase 3).
7. **`driver_vec.f` and `BinothLHA_vec` are documented, not removed.**
8. **Fixed-order batching by prefetch**, not pause and resume, chosen for long-term efficiency (Phase 3b).
9. **Born helicity amplitudes by MadMatrix.** The Born gets a new phase, Phase 3c, after Phase 3b. MadMatrix returns colour-flow amplitudes, and the Fortran provider keeps the colour and spin algebra. Revised 2026-12-22 after 3c's step 0, with the user's answer "Yes, algebra in C++": the colour and spin algebra moves to C++ in MadMatrix, next to the JAMPs, in 3c; the Fortran provider only maps the FKS sectors.
10. **Virtual numerator by MadMatrix.** The virtual is not batched in Phase 3b. Its numerator moves to C++ in MadMatrix behind UMAMI in Phase 3d, after Phase 3c. The reduction and MadLoop's stability checks stay as they are. (Revisited 2026-12-22: 3d runs in parallel with 3c, decision 14, and Phase 3e removes the Fortran rescue, decision 11.)

## Decisions (2026-12-22)

11. **Goal: mg7 is the NLO default, with no generated Fortran matrix-element code.** `output --me_exporter=mg7` becomes the NLO default, and its output evaluates the real, the Born and the virtual numerator in MadMatrix. Fortran stays available with `--me_exporter=fortran` and is the reference of every validation. The FKS driver, the integrator and external reduction libraries are out of scope. The Fortran pieces that 3c and 3d leave go in Phase 3e.
12. **One default switch.** Phase 5 switches grouping and mg7 together, once G1–G7 pass on the mg7 path. Grouping stays off for users until then.
13. **Step 0 of 3c and 3d sizes the work.** It no longer decides whether the phase goes ahead.
14. **Overlapping phases.** Phase 4 splits into 4a (the grouping core on the Fortran exporter, alongside 3c and 3d) and 4b (the full campaign, once, on the mg7 path, after 3e). 3c and 3d started on 2026-12-22 in their own sessions and branches (`p3c-born`, `p3d-virtual`). 3d builds and validates its numerator before the 3c bridge lands, and each 3e item starts when the phase it extends is ready.

## Decisions (2026-12-23)

15. **EW Sudakov moves to MadMatrix.** It gets its own phase, 3f, before 4b. Merged 2026-12-24.
16. **UMAMI keys follow `madspace-fks`.** Every key of that branch keeps its name, number and shape; ours come after them. Done by 3c (`2e4d3dd932`); 3f builds on it.

## Decisions (2026-12-25)

17. **K26: FKS virtuals keep only the flavours of their Born.** Merged as `e9e93f5acc`.
18. **Acceptance criteria of 3d's step 4.** (a) A double-double error up to 4.9 times MadLoop's double error, each in units of its own precision, is accepted (`DD_OVER_IEEE`). (b) "The point's accuracy estimate" is the larger of the two codes' estimates. (c) "An accuracy estimate" covers every estimate along either code's path. The three points that missed the criteria pass with these readings, and step 4 is committed on its own branch (`2c477ba9a7`). Its review found nothing that harms existing outputs and ten faults in the new code, among them a factor 2 for a grouped virtual with one flavour row (`u d > u d`). All ten are fixed, rechecked (the COLLIER repair with forced failures) and merged as `601776d12b`.
19. **K49 merged** as `b84c6a5d7e`, after its own review.
20. **MC@NLO Borns in batches** (3c's deferred item 6): own session since 2026-12-25, measurement first, then a choice of design by the user. Done with a prepare stage per cohort (`16484b38e3`); reviewed (no wrong result, events byte-identical with batching on and off) and merged as `6b597a0f9f`. Not batched: `vector_size` 1, physical-g Borns, `MCExplicitKLSum`. The scatter of `u u~ > t t~ [QCD] --ewsudakov` is the process: alone it has no finite cross section (missing Born `g g > t t~`).
21. **First pull request: grouping on the Fortran path**, prepared since 2026-12-25 on the local branch `claude/nlo-flavour-grouping-pr1` (about 13,000 added lines; it also takes phases 3 and 3b, because the fixed-order driver conflicts without them). It opens when 4a's event runs agree. MadMatrix (Born, reals, EW Sudakov) and the C++ virtual follow as later pull requests.
22. **UMAMI keys: those of PR #512, extended when needed** (the user, 2026-12-25). #512 is in main (UMAMI 1.5); our 1.6 draft already has each of its keys with the same number, and those of `madspace-fks` too, so nothing is renumbered. The virtual uses `UMAMI_OUT_LOOP`; what is missing (accuracy, return code) comes after our last keys (META 30, IN 22, OUT 29). The 3d bridge started with this.
23. **The virtual is batched now, not in the GPU phase** (the user, 2026-12-26), at fixed order and in MC@NLO. Measured before (arm64, 2 lanes, `g g > t t~ g`, 64 events per call): 1.12× with one helicity, 1.00× with mixed ones, 1.72× summed. Only the numerator is SIMD: 6 % of a fixed-order tt̄j run and 2.7 % of grouped e⁺e⁻jj (whole virtual: 30 % and 6 %), with Fortran matrix elements. Pages of mixed helicities have to be solved first (a helicity per lane, or requests sorted by helicity).
24. **Lost-processes fix merged** as `9f54a4e4a3` (2026-12-26) and opened as pull request #702 on `v1.0.1`, the branch where the bug-fix PRs go since 2026-12-25 (#679, #684, #685, #689, #690, #700, #701 are in it). Of the PRs that the first NLO pull request waits for, #693 and #697 are still open. The NLO branch does not merge cleanly with `v1.0.1`: 6 files (`common_run_interface.py`, `madgraph_interface.py`, `export_v4.py`, `COLLIER_interface.inc`, `test_export_v4.py`, `test_loop_poles.py`).
25. **Helicity recycling on by default, with Phase 5** (the user, 2026-12-27). `hel_recycling_real` and `hel_recycling_born` become `True` in Phase 5, not before: that phase changes all the defaults together, with mg7 as the default NLO output and another output mode that gives back the Fortran one. Until then both entries stay `False`. Reason: about 11 % less CPU for tt̄j at fixed order and 4 to 9 % for e+e-j, same rates; the cost is longer compilation. The branch is merged as `5c574c66e4` (2026-12-27), after its review. Open point for this default: with `simd_512`, recycled libraries of several flavours are up to 1.7 times slower than the plain ones in batches of 8 events (CascadeLake); on Turin (AVX-512 too) whole grouped runs do not lose: 8 to 9 % less CPU in tt̄j and e⁺e⁻j with recycling than without. Library timings on Ice Lake, Genoa and Turin (`b699db3448`, on the recycling branch) support it too. `nlo_real_backend = auto` stays as it is: `simd_512` is the faster width for recycled libraries on Turin and Ice Lake (estimated 1.1 to 1.3 times), and the slower one on CascadeLake (0.6). Whole runs that decide this are queued.
26. **Born SIMD work and NinjaRS batches merged** (the user, 2026-12-27: "check if we can merge"), as `ae80b27117` and `54f08e6691`, after a review of each that found no wrong number, plus the two test corrections `82ec67c4d2`. NinjaRS stays optional: it is used when it is installed. Step 4 of its study (its vector engine) is left out, because it was slower in three of four processes.
27. **`e+ e- > b b~ mu- mu+ g` is timed without the Higgs (`/ h`)** (the user, 2026-12-28). With it, one Z H point on the 6.4 MeV wide peak can dominate a run, so the time depends on whether a seed hits the peak. The validation of the rates keeps the process with the Higgs. The reference of the speed-up is main, not the Fortran of this branch (K54).
28. **The way back to Fortran is `output mcatnlo_fortran PATH`** (the user, 2026-12-29). It is the output mode that decision 25 asks for. It does not exist yet: `check_output` of `amcatnlo_interface.py` takes the word as the directory name today, so it has to be added to the output formats, the completion, the help and the messages that now point to `--me_exporter=fortran`.
29. **MadSpin and NLO reweighting run on the events of an mg7 output** (the user, 2026-12-30: "Remove both"). Phase 3e refused the Fortran modes of MadSpin (PA with `auto_zero_width_PA`, `madspin_v1`, `onshell_v1`, loop-induced production, madevent decays without madspace) and every NLO reweighting there. That was a rule, not a technical limit: both generate their own matrix elements from the banner and the events. G7 covers the output and the NLO run only. The same mg7 events give identical results in an mg7 and in a Fortran output, for a reweighting and for PA, `madspin_v1` and `onshell_v1`: `dev/notes/nlo_mg7_fortran_free_phase3e.md`.
30. **Grouping on by default everywhere, `nevt_job` 5000** (the user, 2026-12-30: "keep group on by default, and put 5k as default for nevt_job"). The proposal to keep physical flavours for Borns with one quark line and no gluon was not taken. Numbers in Phase 5.

## Decisions (2026-12-31)

31. **Virtuals in full SIMD pages, and the C++ virtual in `output standalone`** (the user, 2026-12-31: "Review and merge"). Two branches, both reviewed with no wrong result found, merged as `e418c38dd2` and `3a140611c9`.
    - *MC@NLO virtuals in full pages* (`dev/notes/nlo_virtual_full_lanes.md`): the draws of a cohort that get their virtual are chosen together, in multiples of the lane width, each still with probability `virtual_fraction`. About 4 % less CPU in MINT step 1 for tt̄j, 0.6 % for e⁺e⁻j. `MG7_MC_VIRTUAL_LANES=0` switches it off; the events are then those of the code before (checked on 1000 events of `p p > e+ e- [QCD]`).
    - *Standalone* (`dev/plans/standalone_loop_virtual.md`): `output standalone` of a one-loop process with a Born writes the C++ virtual by default (decided by the user in that session), and the Fortran with a warning where MadMatrix refuses. After a refusal the Fortran sources are those of `output standalone_fortran`, byte for byte.
    - The study of SIMD in the reduction itself is in `dev/notes/loop_reduction_simd_strategy.md`.
32. **NinjaRS is installed by default** (the user, 2026-12-31: "ensure that by default install looptools is installing ninjaRS"). PR #740 (one integral per vector lane) is merged here (`8fa4311610`). On Linux, `install looptools` and the question of the first NLO output build NinjaRS, with a private Rust if there is no Cargo >= 1.96; the build files (3 GB) are removed afterwards. Tested on a Linux node without Rust (2027-01-01): 22 minutes with 8 jobs, smoke tests and a `g g > t t~ g` virtual pass, a second call keeps it, and changed sources rebuild it. A hash of its sources in `ninjars-config.json` tells an outdated build. A failed build only warns, and Ninja is used. macOS is unchanged: NinjaRS does not build there.
33. **The four-gluon work is merged** (the user, 2026-12-31: "you can merge with the 4-gluon vertex branch too"; `8b85071be2`). The shared three-gluon routines are on. `--gluon_tensor` stayed off at first (on by default since decision 36): in tt̄jj at NLO+PS it is 12 % faster (7327 ± 40 s against 8347 ± 120 s, 4 seeds each) with the same rate (558.8 ± 6.8 against 556.7 ± 5.6 pb), but two of its four seeds had errors of 20 and 34 pb instead of 12. Its channel weights have no four-gluon part, which may be the reason.
34. **Loops with the same propagators are reduced once** (the user, 2027-01-01: "merge the madloop optimization related to identical reduction"; `cf32264398`). The external legs of a propagator were kept in the order in which they were combined, so the same integrals were reduced several times. For tt̄j the reductions go from 245 to 151 (`g g > t t~ g`) and from 65 to 51 (`g q > t t~ q`, `q qx > t t~ g`). Measured on an EPYC 9655 with 12 cores, NLO+PS, 30k events, NinjaRS: the virtual takes 13 % less CPU time (reduction algebra -18 %, scalar integrals -6 %, kinematics and stability test -28 %, two profiled runs per version, normalised to the rest of the run), which is 2.6 % of the whole run. The wall time does not show it clearly: 166.0 ± 4.1 s before and 164.2 ± 4.4 s after (4 runs each). Same rate (638.8 and 638.7 ± 9.4 pb, same seed). 43 reference files of four IOTests (UnitProcOutputIOTests, AcceptanceProcOutputIOTests, TIR_output, Loop_sqso_uux_ddx) change; the user approved them on 2027-01-01, with the two COLLIER files of TIR_output that were out of date since K18 (`c15f9b2768`), and all four tests pass.
35. **The loop numerators of the SIMD study are merged** (the user, 2027-01-01: "review and merge the SIMD session"; `ae3537abd4`). In t t̄ j at NLO+PS the numerators take 8.9 s of CPU instead of 20.0, the virtual 185 instead of 200, the run 1102 instead of 1124 (one profiled run each).
36. **The four-gluon tensor is on by default** (the user, 2027-01-01: "Can you put it ON by default?"), for every process it applies to; `--gluon_tensor=False` computes all the diagrams. An NLO Born keeps its diagrams, whatever the option: its `|A_i|²` are the weights of the integration channels, so the integration is the one without the option. The runs of decision 33 had the tensor in the Born too. Nothing is lost, the gain is in the reals: in t t̄ j j they go from 61028 to 40023 s of CPU, the Born from 4063 to 4040. In t t̄ j at equal seeds the two versions give the same rate at every stage (638.7 ± 9.4 and 638.6 ± 9.4 pb), 127.9 s with the tensor and 129.8 s without (3 runs each). A process without a four-gluon diagram is written as without the option. At LO with four gluons (`g g > t t~ g`, `g g > g g`, 10 seeds of 20000 events each), rate, spread and unweighting efficiency are the same with and without: RSD ratio 1.001 ± 0.005 and 0.999 ± 0.004.
