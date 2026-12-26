# Phase 3e: mg7 NLO outputs without Fortran matrix elements

Status 2026-12-22. Built and validated, not committed: step 0 (inventory
and gate G7), item 3 (the ME journal and its replay against a
`--me_exporter=fortran` output), item 2a (the `--me_exporter=fortran`
output, the `auto` backend, the refusals and the run-time stops), item 1
(running parameters evolved per event in MadMatrix), the refusals of NLO
reweighting and of the Fortran modes of MadSpin on mg7 outputs, and item 2b
(the removal of the Fortran reals). An `output --me_exporter=mg7` NLO
output now contains no generated Fortran real matrix element; the Born
(3c) and the virtual (3d) are the other phases' (G7's allowed entries).
DY and tt̄j FO runs agree with the Fortran output within statistics
(item 2, "Cross sections after 2b"). Committed as `853861c6dc`.

Status 2026-12-23, the Born part (on 3c, merged as `72cc5b4ebe`). It is
built and validated but not committed. An mg7 NLO output now contains no
generated Fortran Born, colour-linked Born or extra-counterterm matrix
element either. What MadMatrix cannot evaluate is refused when the output
is written. EW Sudakov was refused until Phase 3f (2026-12-24,
`dev/notes/nlo_madmatrix_ewsudakov_phase3f.md`). The virtual (3d) is now
the only Fortran ME left. See "The Born part (on 3c)" → "As built".

Plan: Phase 3e and gate G7 of
`dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`. Goal (decided
2026-12-22): an `output --me_exporter=mg7` NLO output contains and calls no
generated Fortran matrix-element code. The FKS driver, MINT and the external
reduction libraries stay Fortran.

Line numbers below are those of commit c15f9b2768.

## The inventory tool

`madgraph/various/fortran_me_inventory.py` reads an NLO output, without
compiling it, and reports:

- the generated Fortran files of each kind (table below);
- every call edge from the rest of the Fortran code (FKS driver, MINT, the
  provider glue) into a file of a reported kind, with the executables that
  reach the edge and the shortest chain of routines from their PROGRAM;
- the files of each kind that a run executable reaches.

```bash
python -m madgraph.various.fortran_me_inventory OUTPUT           # report
python -m madgraph.various.fortran_me_inventory OUTPUT --edges   # every edge
python -m madgraph.various.fortran_me_inventory OUTPUT --json    # for scripts
```

| Kind | Files | Matrix-element code |
|---|---|---|
| `real` | `SubProcesses/P*/matrix_N.f` | yes |
| `born` | `P*/born.f`, `P*/born_hel.f`; `Source/BornSupport/p*/` (the provider copies of the Born) and `c*/` | yes |
| `born_colour` | `P*/b_sf_NNN.f`, `P*/sborn_sf.f` | yes |
| `born_support` | the rest of `Source/BornSupport/` (dispatcher, types, private HELAS and model copies), `P*/born_support.f` | yes: the native Born library |
| `extra_cnt` | `P*/born_cnt_*.f`, `P*/extra_cnt_wrapper.f` | yes |
| `ew_sudakov` | `P*/ewsudakov_me_*.f`, the Goldstone and `numder_` forms, `P*/ewsudakov_wrapper.f` | yes |
| `virtual` | `P*/V*/`: the numerator, its quadruple-precision twin, `loop_matrix.f`, MadLoop's Born | yes |
| `virtual_glue` | `P*/V*/`: `loop_CT_calls_*.f`, `*_interface.f` (CutTools, TIR, COLLIER, ...), `loop_num.f`, `MadLoopCommons.f`, `MadLoopParamReader.f`, `improve_ps.f` | no arithmetic of its own; gated until Phase 3d step 0 decides whether the reduction calls stay (plan, Phase 3e "Reduction calls") |
| `helas` | `Source/DHELAS/` (the ALOHA routines) | yes |
| `helas_functions` | `Source/DHELAS/aloha_functions.f` | no: wave functions and boosts the driver uses |
| `model` | `Source/MODEL/` | no: parameters, masses, `update_as_param` |

An executable is followed as the linker builds it:

1. GNU make expands each link recipe of the P-directory makefile. The tool
   passes `madloop=true` when the output has MadLoop virtuals, as launch does
   through `Source/make_opts`, and supplies the analysis objects of the
   MC@NLO dummy analysis when `SubProcesses/analyse_opts` is absent (launch
   writes that file). The output is not modified.
2. Objects map to Fortran sources in the P directory or in
   `FixedOrderAnalysis/`; libraries map to source directories
   (`LIBRARY_SOURCES`). External and C++ libraries are skipped, and an
   unknown library is reported.
3. A name resolves to the first definition in link order: the objects, then
   each library in turn. `libmc_born_support` is a shared library with an
   export list: the executable sees only the names it exports, and its own
   calls resolve inside it.
4. An edge is a CALL, a function reference (not an array the unit sees, from
   its own declarations, its host, its module or the modules it uses) or a
   routine name passed as an argument. Internal procedures resolve inside
   their host.
5. An *entry* is an edge from driver code into a reported kind; edges inside
   matrix-element code are not entries. Run executables are
   `madevent_mintFO`, `madevent_mintMC`, `gensym`, `check_poles`,
   `test_soft_col_limits` and `reweight_xsec_events`. `check_sudakov`,
   `check_sudakov_angle2`, `check_fks` and `ewsudakov_sa` are reported apart.

The graph is static and conservative: a call on a branch that a run never
takes is an edge like any other. G7 asks that an output calls no Fortran
matrix element, not that it rarely does. Without make, every file of the P
directory and of the libraries is followed, which can only add edges.

Known limits: module procedures resolve by name, whatever the USE lists; a
recipe that links with `-o $@` is not read (the FKS makefile has none);
Fortran routines called from C++ through `bind(C)` are not roots (today only
the batch-trace callbacks of `mc_batch_trace.f90`).

## Inventory of the validation processes

Outputs at c15f9b2768, `--me_exporter=mg7`, model `loop_sm`, grouped (`g`,
`nlo_flavor_grouping True`) and ungrouped (`u`):

| Kind | DY u | DY g | tt̄ u | tt̄ g | W+j u | W+j g | tt̄j u | tt̄j g |
|---|---|---|---|---|---|---|---|---|
| P directories | 4 | 2 | 3 | 3 | 6 | 6 | 7 | 7 |
| real | 12 | 6 | 11 | 11 | 44 | 24 | 40 | 30 |
| born | 28 | 14 | 21 | 21 | 42 | 42 | 49 | 49 |
| born_colour | 8 | 4 | 27 | 27 | 24 | 24 | 91 | 91 |
| born_support | 81 | 87 | 66 | 66 | 47 | 47 | 90 | 90 |
| extra_cnt | 4 | 2 | 3 | 3 | 6 | 6 | 7 | 7 |
| ew_sudakov | 4 | 2 | 3 | 3 | 6 | 6 | 7 | 7 |
| virtual | 44 | 22 | 39 | 39 | 78 | 78 | 91 | 91 |
| virtual_glue | 32 | 16 | 24 | 24 | 48 | 48 | 56 | 56 |
| helas | 72 | 80 | 58 | 58 | 36 | 36 | 78 | 78 |

DY is `p p > e+ e- [QCD]`, tt̄ `p p > t t~ [QCD]`, W+j `p p > w+ j [QCD]`
and tt̄j `p p > t t~ j [QCD]`. Every P directory gave its link lines. The
only objects without a source are those of the standalone tools
(`check_sa_fks.o`, `density_matrix_wrapper.o`, `sa_ewsudakov.o`,
`sa_ewsudakov_dummyfcts.o`, `sub_f2py_ewsudakov.o`).

The eight outputs have the same 24 run-time entries into matrix-element
code. They are the allow-list of the G7 test, with the piece of the plan
that removes each:

| Caller (file) | Calls | Kind | Executables | Removed by |
|---|---|---|---|---|
| `smatrix_real_fortran` (`real_me_chooser.f`) | `smatrixN_amp` | real | mintFO, mintMC, test_soft_col_limits | 3e item 2 |
| `mc_native_oracle` (`native_real_me_chooser.f`) | `smatrixN_amp` | real | mintMC | 3e item 3 |
| `sborn_native` (`mc_native_runtime.f`) | `sborn` | born | all run executables but reweight | 3c |
| `binothlha_frame` (`boost_to_frame.f`) | `sborn_amp` | born | mintMC | 3c |
| `sborn_amp_saved_frame` (`boost_to_frame.f`) | `sborn_amp` | born | mintFO | 3c |
| `binothlha` (`BinothLHA.f`) | `pickhelicitymc` | born | check_poles, mintFO, mintMC | 3c |
| `sborn_sf_native` (`mc_native_runtime.f`) | `sborn_sf` | born_colour | check_poles, mintFO, mintMC, test_soft_col_limits | 3c |
| `bornsoftvirtual_buffered`, `sbornsoft_store_buffered` (`fks_buffered.f`) | `sborn_sf_store` | born_colour | mintFO | 3c |
| `activate_native_context`, `mc_capture_provider_point`, `mc_restore_provider_model` (`mc_native_context.f90`); `mc_native_evaluate` (`mc_native_runtime.f`); `add_wgt` (`fks_singular.f`); `driver` (`driver_mintMC.f`) | `born_query`, `born_evaluate`, `born_is_finite`, the model-state glue, ... | born_support | all | 3c |
| `mc_real_cache_lookup` (`mc_native_context.f90`); `mc_prepare_local_real` (`mc_provider_worker.f`); `smatrix_real_native` (`native_real_me_chooser.f`) | `born_model_state_equal`, `mc_capture_model_state` | born_support | mintMC (and mintFO, test_soft_col_limits for the last) | 3c; the MC real cache keys on this model state |
| `compute_ewsudakov` (`fks_singular.f`); `sudakov_wrapper_frame` (`boost_to_frame.f`) | `sudakov_wrapper`, `sudakov_wrapper_amp` | ew_sudakov | mintMC; mintFO | 3e: single-helicity EW Sudakov Born |
| `extra_cnt_native` (`mc_native_runtime.f`) | `extra_cnt` | extra_cnt | mintFO, mintMC, test_soft_col_limits | 3e: extra-counterterm MEs |
| `binothlha` (`BinothLHA.f`); `driver` (`check_poles.f`) | `sloopmatrixhel_thres_flavor`, the COLLIER pole and stability calls of `loop_matrix.f` | virtual | check_poles, mintFO, mintMC | 3d, and the 3e rescue row |
| `binothlha` (`BinothLHA.f`) | `ml_get_ret_code_library`, `set_forbid_hel_doublecheck` (`MadLoopCommons.f`) | virtual_glue | check_poles, mintFO, mintMC | 3d step 0 (reduction calls) |

Files reached by a run executable, against files present (`reached/present`):

| Kind | DY u | DY g | tt̄ u | tt̄ g | W+j u | W+j g | tt̄j u | tt̄j g |
|---|---|---|---|---|---|---|---|---|
| real | 12/12 | 6/6 | 11/11 | 11/11 | 44/44 | 24/24 | 40/40 | 30/30 |
| born | 20/28 | 10/14 | 15/21 | 15/21 | 30/42 | 30/42 | 35/49 | 35/49 |
| born_colour | 4/8 | 2/4 | 3/27 | 3/27 | 6/24 | 6/24 | 7/91 | 7/91 |
| extra_cnt | 4/4 | 2/2 | 3/3 | 3/3 | 6/6 | 6/6 | 7/7 | 7/7 |
| virtual | 32/44 | 16/22 | 30/39 | 30/39 | 60/78 | 60/78 | 70/91 | 70/91 |
| virtual_glue | 32/32 | 16/16 | 24/24 | 24/24 | 48/48 | 48/48 | 56/56 | 56/56 |

Of the colour-linked Borns only the `sborn_sf.f` facades are reached: the
`b_sf_NNN.f` files and `born_cnt_N.f` are compiled and linked into the
executables but called by nothing.

`helas_functions` and `model` are reached as well, from code that stays:
`ixxxxx`/`oxxxxx` for the azimuthal terms of the collinear limits
(`sborncol_isr`, `sborncol_fsr`, `mc_born_azimuth_phase`), boosts and
rotations in the phase space, and `setpara`, `get_mass_from_id`,
`update_as_param` in the driver. Once no Fortran matrix element reads the
Fortran couplings, the per-point `update_as_param` is dead work (later
cleanup).

## Findings

At c15f9b2768, before items 1 to 3; items 2a and 2b changed what they
describe.

1. **Every mg7 output evaluates the reals in Fortran by default.**
   `export_fks.py:953-956` writes `nlo_real_backend = fortran` into every mg7
   run card (banner default `banner.py:6381-6386`). With it the bridge is not
   initialised ("MG7 NLO real offload disabled; using Fortran fallback",
   `madmatrix/output.py:1056-1060`), every real runs
   `SMATRIX_REAL_FORTRAN`, FO runs scalar MINT and MC never batches, while
   the MadMatrix libraries are still built.
2. **Two run-time entries reach `matrix_N.f`.** `SMATRIX_REAL_FORTRAN`,
   called only by the mg7 wrapper on fallback, and `mc_native_oracle` under
   `MG7_MC_REAL_ORACLE_PERIOD`. The vector chain (`SMATRIX_REAL_VEC*`, their
   `_FORTRAN` forms, `SMATRIXn_AMP_VEC`) is compiled and linked, but only
   `driver_vec.f` calls it and no executable links `driver_vec.f`.
3. **The real falls back to Fortran when:**
   - it depends on μ_R beyond α_s (K4; `scale_dependence`,
     `madmatrix/output.py:2031-2063`, decided at output, all backends);
   - the backend is cuda or hip and it has several amplitude orders
     (`output.py:851-868`);
   - the bridge fails to initialise, or no library loads
     (`output.py:1040-1076`), silently but for one log line;
   - its library fails to load or its first evaluation fails
     (`abort_bridge_evaluation`, `output.py:1005-1023`; a later failure
     stops);
   - an FO real-channel job asks for diagram weights it cannot get
     (`refuse_diagrams`, `output.py:1091-1108`): always for a real with
     several amplitude orders, because the CPU UMAMI refuses `DIAGRAM_AMP2`
     with `G_EW` (`backend/cpu/umami.cc:691-693`);
   - the row or flavour of a request does not match the manifest
     (`output.py:1201-1211`, `1288-1291`), which a consistent output never
     does.
   In MC a refused wave is re-run lane by lane through
   `mc_execute_native_fallback`, which ends in the same wrapper.
4. **Two call sites bypass the native Born library** and call the P-directory
   Born directly: `binothlha_frame` (MC@NLO virtual, for `amp_split_born` of
   the tagged-photon conversion) and `sborn_amp_saved_frame` (EW Sudakov).
5. **EW Sudakov and extra-counterterm code is generated and linked in every
   output**, `[QCD]` ones included. `extra_cnt_wrapper.f` is a facade into
   the native Born library (`mc_born_local`). `ewsudakov_wrapper.f` holds
   generated code (`sudakov_wrapper_amp` calls the P-directory
   `sborn_onehel_amp`) behind `HAS_EWSUDAKOV = .FALSE.` for a `[QCD]`
   process: it never runs, but it is linked and the static gate counts it.
   Writing a wrapper without the Born call when the process has no EW
   Sudakov removes both `ew_sudakov` entries for every such process, ahead
   of the MadMatrix single-helicity Born.
6. **Things that live in `matrix_N.f` or depend on it and must move when it
   goes:** the BLOCK DATA `initialize_real_diagram_weights`
   (`export_fks.py:2236-2243`), which the driver reads; the helicity-state
   scan of `born_support.py:731`, which certifies the model-state comparator
   the MC real cache uses; `real_channel_diagram` and `REAL_AMP2`, numbered
   by the Fortran diagrams, which the bridge assumes equal to the MadMatrix
   diagram index (`output.py:1232-1234`; not checked in general).
7. **`--me_exporter=fortran` does not exist at NLO.** `do_output` accepts
   only `mg7` (`amcatnlo_interface.py:1013-1017`); the Fortran output is the
   one made without the option. The refusals of Phase 3e point to
   `--me_exporter=fortran`, so the value has to be added.

## Gate G7

`tests/unit_tests/various/test_fortran_me_inventory.py`:

- `TestFortranReading`, `TestClassification`, `TestInventoryOfATree`: the
  reader, the kinds and the link-line resolution on a small tree that make
  links (objects before libraries, a check program left out, the private
  scope of the Born library).
- `TestGateG7`: generates grouped `p p > e+ e- [QCD]` with
  `--me_exporter=mg7` and fails on a run-time entry into matrix-element code
  that `ALLOWED` does not list, and on a listed entry that is gone. Each
  entry names the piece that removes it. When a piece lands, delete its
  entries. G7 passes when `ALLOWED` is empty and the output holds no file of
  a matrix-element kind.

Run with
`./tests/test_manager.py -p U '^test_fortran_me_inventory$'` (9 tests,
about 15 s; 200 s on the first run in a new checkout).

### What G7 does not see

The gate reads the output as `output` writes it, and the six run
executables. A launch of an mg7 NLO output can still build and call Fortran
matrix elements elsewhere (completeness review of the maps, 2026-12-22):

- **NLO reweighting** (`reweight` after the events, or `reweight=ON` at
  launch) writes `output standalone_rw` of the Borns and reals, a MadLoop
  `rw_mevirt`, and with `include_sudakov` `output ewsudakovsa`, inside the
  process directory, and calls them through f2py
  (`reweight_interface.py:2846-2856`, `2985`, `3068`, `3298`). MadtRex
  refuses NLO events (`reweight_backend.py:369-370`), so this is the only
  NLO reweighting.
- **MadSpin** runs the MadMatrix density by default, and switches to
  Fortran with a warning for `density_backend = fortran`, a MadMatrix build
  failure, a scale-dependent production (its K4), `auto_zero_width_PA`, the
  v1 spin modes and `onlyhelicity` (`MadSpin/decay.py:5775-5849`), and for
  the decay pools when madspace is absent.
- **Widths computed at launch** (`DECAY ... auto`) with the madevent engine,
  or `--nlo` through MC@NLO, generate and run a temporary Fortran output
  (`madgraph_interface.py:15939-15973`, `16322-16377`).
- **`set OLP GoSam`** is accepted with `--me_exporter=mg7`
  (`amcatnlo_interface.py:1120-1123`): the virtual is then GoSam's Fortran
  in `OLP_virtuals`, which the tool takes for an external library.
- **`amcatnlo.tar.gz`**, written at output, archives the generated files
  (146 matrix, Born and MadLoop files for tt̄ grouped);
  `Utilities/build_openmp_benchmark.sh` relinks `matrix_*.o` and `born.o`;
  `Utilities/virt.tar.gz` holds hand-written legacy virtuals.

**Refusals (decision 8), built.** One check,
`common_run_interface.fortran_me_refusal(proc_characteristics)`, is true for
an output whose `proc_characteristics` has `me_exporter = mg7`; the message
(`MG7_FORTRAN_ME_REFUSAL`) names what is refused and points to
`--me_exporter=fortran`. LO outputs never set the key, so nothing changes
for them.
- NLO reweighting: `CommonRunCmd.do_reweight` refuses before any card
  question, event copy or child process. The launch switch offers only
  `reweight=OFF` (asking for another value, `launch -R` included, logs the
  reason), and a `Cards/reweight_card.dat` no longer turns it on.
- MadSpin: `do_decay_events` hands the refusal to MadSpin
  (`MadSpinInterface.fortran_me_refusal`, checked by `check_fortran_me`)
  and reports MadSpin's refusal as a user error. `do_launch` refuses, before
  anything is generated, the v1 spin modes and `onlyhelicity`,
  `decay_generator madevent`, and in a density mode `density_backend
  fortran` and `auto_zero_width_PA`. Later, where MadSpin used to fall back
  with a warning: madevent decay events when madspace is not built, a
  madevent decay gridpack in `ms_dir`, a loop-induced production, a
  MadMatrix write or build failure, and cached Fortran matrix elements in a
  reused `ms_dir`. A refusal raised in a forked decay generation (two or
  more decaying particles) comes back as the same user error. The launch
  switch and the card editor's `set spinmode` shortcut do not offer
  `madspin_v1` or `onshell_v1`.
- Unit tests: `test_madspin` (739), `test_reweight_nlo_weights` (11),
  `test_qed_ps_option` (13), `test_edit_card` (27).

Open (see "Questions"): the madspin card is checked when MadSpin starts,
after the NLO events exist; and spinmode PA with its default
`auto_zero_width_PA = True` is refused on mg7 outputs.

For 3c: gensym merges integration channels whose Born per-diagram weights
agree to 10⁻⁸ under permutations of the final-state legs
(`symmetry_fks_v3.f:150-205`), so a MadMatrix Born must give `amp2` in the
Fortran Born diagram numbering. `reweight_xsec_events` reaches the native
Born library only for the metadata query `born_query`
(`chooser_functions.f:121`), which must stay available.

## Design of items 1 to 3

Agreed 2026-12-22 (section "Decisions"). Order of work: the journal of item 3
first, since it is the check of items 1 and 2; then the refusals and hard
stops of item 2 (2a) while `matrix_N.f` still exists, so the tests that use
the oracle keep working; then item 1; last, item 2b removes the Fortran
reals from mg7 outputs and the two `real` entries leave the G7 allow-list.

### Item 3: two-output comparison (the ME journal)

**Record (mg7 run), built.** The template module
`Template/NLO/SubProcesses/me_journal.f90`, linked into every NLO P directory
like `mc_batch_trace.f90`. `MG7_ME_JOURNAL=1` writes
`me_journal_<pid>.txt` in the job directory (`status='new'`); any other value
but 0 is the path of the journal of a single job. `MG7_ME_JOURNAL_PERIOD=N`
keeps one evaluation in N per kind (default 1). The journal is passive: it
changes no cache, order or result. Still to check: an `MG7_MC_DECISIONS`
replay of one MC job with and without it, and the FO mode-1 against mode-2
byte comparison.

The records are written where the bridge evaluates, in the generated
`nlo_real_offload.f90`: the scalar try (FO, MC width 1 and immediate
requests), the FO prefetch dispatch, and the MC batch try. One record per
evaluated lane holds exactly what the bridge receives and the raw local
orders it returns, before the 10⁻¹² thresholding. Cache hits are not
evaluations and are not written. With item 1, a real that uses running
parameters gets the strong coupling at the extra scale per lane, like G
(`ge=`).

**Identity.** A request names its physical row by the
`external_process_identity` of `fks_common` (per leg, in the ME leg order:
PDG, state, polarisation, tag). The manifest (version 3) gives each row that
`identity`, and the journal copies the manifest and the param card into its
header, so that a journal is read without its output. Numbers that belong to
one output (`row`, `real`, the flavour index, `process_fingerprint`) are
for diagnostics only, never used as keys.

**Format.** Text, one record per line, `key=value` tokens, every real number
as its binary64 bits in hex (as `mc_batch_trace.f90` does):

```
MG7 ME journal 1
META exporter=mg7 period=1 pid=<pid> cwd=<job directory>
META MANIFEST-FILE=../nlo_real_manifest.json
MANIFEST <each line of nlo_real_manifest.json>
META CARD-FILE=../../Source/param_card_compiled.dat
CARD <each line of the param card the bridge reads>
PARAM <UMAMI name> <hex>
REQ 1 kind=real row=<FKS row> real=<real ME> flav=<flavour, from 0> g=<hex> e=<hex> [mur=<hex>] [ge=<hex>] p=<4n hex>
RES 1 local=<hex per local order> [w=<hex per diagram>]
```

`mur` is written by the FO paths, which have μ_R per lane; the MC batch does
not carry it. `PARAM` records the constants that the bridge sets in the
libraries with `umami_set_parameter`, under their UMAMI names: for running
parameters, `umami:running_flavours` and `umami:running_g0:<block>`. The kinds share the record and add keys: `real` (summed
helicities, local orders); for 3c `born`, `born_colour` (link `i,j`),
`born_spin` and `born_hel` (an explicit helicity vector); for 3d `virtual`
(finite part, single and double poles per order, MadLoop return code,
`qes`). A reader ignores the keys and record types it does not know, and an
incomplete last line, so a new kind needs no new version.

**Replay.** The reference is `output --me_exporter=fortran` of the same
generate lines, model, restriction and param card (the header is checked).
`madgraph/various/me_journal.py` reads and writes journals and compares, with
a command line `python -m madgraph.various.me_journal replay REFERENCE
JOURNAL...`:

1. Map each row identity to a P directory, FKS sector, matrix number and
   flavour index of the reference, from its `born_support.json` physical
   processes (K13 class members included). Identical final-state legs are
   permuted with `labelled_maps`.
2. Build, per reference P directory, a replay program from a template
   (`me_journal_replay.f`, initialised and linked like
   `test_soft_col_limits`). It reads hex requests on stdin, sets G, `MU_R`
   and `model_scale`, calls `update_as_param`, sets `NFKSPROCESS` to a
   sector of the row and calls the real dispatch of the reference, which
   picks `SMATRIXn_AMP` and the flavour (`REAL_FLAVOR_INDEX_D`), on the
   recorded momenta, which are already in the ME frame. It prints the
   local orders in hex. 3c and 3d add their kinds to this program. The
   requests are replayed in journal order, so the helicity filter of the
   Fortran real warms on the same points as in the run.
3. Compare each order (by its exponent tuple) and the total: a point passes
   when |Δ| ≤ 10⁻³⁰ + 10⁻¹² max_k |ref_k|, the rule of the oracle. The
   counts above 10⁻⁷, 10⁻⁶ ... 10⁻³ are tabulated per physical row, as L3
   asks. A point above 10⁻¹² is evaluated again in quadruple precision,
   and passes when the mg7 value is no further from it than the Fortran
   value (the conditioning rule of G2). MadMatrix has no higher-precision
   build (`FPTYPE` is `d`, `f`, `m` or `v`), so the quadruple-precision
   reference is the same replay program compiled with
   `gfortran -freal-8-real-16`, which promotes `DOUBLE PRECISION`,
   `REAL*8`, `DOUBLE COMPLEX` and `d0` constants to 33 digits. Probe
   (GCC 16.2, arm64): `matrix_1.f` of DY (`d d~ > e- e+ g`), its HELAS
   routines and the model library build that way, and one point gives
   1.009822617072185065·10⁻⁶ against 1.009822617072184402·10⁻⁶ in double
   (6.6·10⁻¹⁶ relative; the momenta were not the same bits in the probe).
   Code with an explicit kind 8 does not follow the promotion:
   `real(x,8)` in `mc_born_types.f90` stops the build (patched in the
   probe), and its bit tests through `transfer(x, 0_int64)` would read
   half a quad. The replay reads momenta as binary64 bits and converts
   them exactly. The tool writes a JSON summary and exits non-zero on a
   failure.
4. Running parameters (built): the replay links the reference's
   `Source/RUNNING` and stands in for `ALPHAS`, through which the Fortran
   model evolves them: g_s from `ge` at the extra scale (the program sets
   `fixed_extra_scale` false, `mue_over_ref` 2 and `model_scale` 10¹², so
   that `UPDATE_AS_PARAM` asks at 2·10¹² GeV, a scale no block has), and
   g0 of the journal at `MDL__<BLOCK>__SCALE`, with `maxjetflavor` from
   `umami:running_flavours`. Journals with other running constants go
   through another run of the program. Smoke test on the SMEFT 4f output
   (`u u~ > t t~ g`): with `ge` = g0 the replay gives the card values
   exactly; at 0.9 and 1.2 g0 only the four-fermion interference moves; the
   double and quadruple builds agree to 2·10⁻¹⁵. The model's `C_RUNNING_<k>`
   read g0 (and the card values) once, at their first call: the program
   makes that call before the requests, at a fixed extra scale, and keeps
   a request without an extra scale (`ge = 0`, the `test_soft_col_limits`
   journals) at the card values by restoring them and fixing the extra
   scale, at which `UPDATE_AS_PARAM` evolves nothing after its first call.
5. The card: the reference compiles the journal's card with the widths
   that `treatcards` sets to zero in an NLO run (`nlo_card_overrides`,
   sharing `zero_nlo_widths` of `common_run_interface.py`): the widths of
   the coloured Born particles, so the top width in `t t~` reals.

The classic NLO reweighting already records the events
(`store_rwgt_info`) and evaluates Born, real and virtual again in Fortran,
but its momenta are `d21.15` text and its matrix elements summed over
orders: it cannot be the pointwise check.

The journal replaces `MG7_MC_REAL_ORACLE_PERIOD`,
`MG7_MC_REAL_ORACLE_RECORD_ONLY`, `mc_native_oracle` and the oracle block of
`mc_native_provider_methods.inc`, which 2b removed, and covers FO, which the
oracle never did. `dev/notes/native_mc_real_validation.md` points here. Tests: the format
and the comparator in Python unit tests; the writer in a gfortran probe like
`test_native_provider_wave.py`; one acceptance test that records short FO and
MC@NLO runs of grouped DY and replays them.

### Item 2: no Fortran fallback for the reals

Item 2a (the output option, the refusals and the stops) is built; item 2b
(the removal) is not.

**Output (2a, built).**
- `output --me_exporter=fortran` at NLO is the generated-Fortran output, the
  one made without the option (`amcatnlo_interface.py` `do_output`; the
  default becomes mg7 in Phase 5). `proc_characteristics` records
  `me_exporter = mg7` or `fortran` (`export_fks.py` finalize), which the
  launch-time refusals read.
- What MadMatrix cannot evaluate is refused at output with the real and the
  parameters named and a pointer to `--me_exporter=fortran`
  (`madmatrix/output.py`, `scale_dependence`). Until item 1, every real of a
  model with running elements is refused there; item 1 narrows the refusal.
- `OLP` other than MadLoop is refused with `--me_exporter=mg7`.
- The manifest gives each real its `backend_capabilities`: cuda and hip are
  false for a real of several amplitude orders.
- The run-card `nlo_real_backend` takes `auto`, its new default.
  `resolve_nlo_real_backend` (`amcatnlo_run_interface.py`) resolves it at
  launch with `make -n BACKEND=auto detect-backend` in a real library's
  build directory: the rule the library build applies, so the run and the
  build pick the same backend (simd_128 on an Apple M-series host). Phase 5
  sets the measured default (plan, Phase 5).

**Launch (2a, built).** `check_real_backend`
(`amcatnlo_run_interface.py`), and `FKSSALauncher._set_nlo_real_backend`
(`launch_ext_program.py`) for FKS standalone outputs:
- an mg7 output refuses `nlo_real_backend = fortran`;
- a Fortran output takes only `auto` or `fortran`;
- cuda and hip are refused when a real has several amplitude orders, with
  the reals named, pointing to a CPU backend;
- under `--nocompile` the compiled backend must be the requested one.

**Run time (2a, built).** In the generated `nlo_real_offload.f90`, the bridge
and the MC provider template, every return to Fortran is now a `stop 1` with
the bridge's message:
- the bridge initialisation, where any library that fails to load fails it
  (it used to load the others and carry on);
- a failed evaluation, first call included (`abort_bridge_evaluation`);
- refused diagram weights (`refuse_diagrams`);
- a row or flavour that does not match the manifest (`refuse_row`, an
  internal error);
- in MC, a batch the provider cannot take (`mc_provider_can_batch`) and a
  batch of several real MEs.

The failed and unavailable states, `fo_state=2`, FO prefetch mode 0 and
`mg7_nlo_real_available` are gone. An FO prefetch miss is evaluated by the
bridge at width 1. With the run-card default `vector_size = 1` an FO run
has no cohorts and no prefetch: every real goes to the bridge at width 1
(the DY check run of 2026-12-22 printed no prefetch report for that
reason). Batching needs `vector_size > 1`; its default is Phase 5's.

2b removed the `success` arguments of the try routines, which only
`.true.` or a stopped run could reach. Unit tests:
`test_nlo_provider_packing.py` (every refusal stops the run; FO prefetch
counts) and `test_nlo_real_offload_contract.py`.

**Diagram weights of FO real channels (2a, built; deviates from the
agreement).** The CPU UMAMI refuses `DIAGRAM_AMP2` with `G_EW` for a real of
several amplitude orders, because the per-order rescaling by e would not
apply to them. As built, the bridge passes `G_EW` as before; when a library
refuses diagram weights with it, the bridge asks again without it and
rescales the squared orders from the library's e, which the library now
reports through the reserved parameter `umami:ew_reference`
(`cpp_model_parameters_cc.inc`). Every call of a real with a power of e
first checks that `GAL(1)` is that e within 10⁻¹⁴ relative, and stops
otherwise. Agreed was bit-for-bit equality. The Fortran `GAL(1)` and the C++
e are two formulas for the e of one param card (`export_v4.py`:
`3.5449077018110318d0/DSQRT(ABS(aEWM1))`, or the G_F form with a complex
variant in the complex-mass scheme; `model_handling.py`:
`sqrt(4.*M_PI/std::abs(aEWM1))`, or `std::abs(mdl_ee)`), which agree to
rounding but not bit for bit, so bit-for-bit equality would stop every
run of a real with a power of e. The alternative, scaling each diagram by
its own coupling powers inside MadMatrix, is a change to the UMAMI backends.

*Correction (review of the Born part).* "Agree to rounding" also requires
that both formulas read the same inputs, and they did not. The MadMatrix
library reads `Cards/param_card.dat` with every digit. The Fortran read
`Source/param_card.inc`, which `ParamCard.write_inc_file` wrote with
`'%e'`, so 7 significant digits (the MP parameters already had every
digit). With aEWM1 = 137.035999, the Fortran had 1.370360d+02, and the
two e differed by 3.6e-9. `test_ME` of grouped DY stopped with "GAL(1) =
0.30282211985966434 is not the e of the model of real ME 1
(0.30282212096456423)". `write_inc_file` now writes every digit
(`check_param_card.fortran_double`, the shortest literal that reads back
as the card's double), and the check stays at 10⁻¹⁴. The alternative was a
tolerance wide enough for 7-digit inputs, about 10⁻⁶ in the G_F scheme. It
would leave every other parameter (masses, widths, G_F) 10⁻⁹ apart between
the Fortran and MadMatrix sides of one run, and would accept couplings
that differ at that level.

Consequences of the fix:
- A default card, written by MadGraph with `'%e'`, compiles to the same
  doubles as before.
- A card with more digits now gives the Fortran exactly its values, in
  LO madevent as well. Results move in the 8th digit, toward the card.

The journal already compiled its reference with every digit; it now
matches treatcards. With the fix, the 9-digit DY run passes `test_ME` and
the FO run. `test_write_inc_file_keeps_every_digit` compiles the Fortran
GAL(1) from the written card and compares it with the library's formula.

*The Born has the same requirement.* Its provider evaluates the library at
unit e and scales by GAL(1)^qed, while the library keeps its own e in
masses and mixings. With the 7-digit card it did not stop, but used two
e's 3.6e-9 apart. With `GAL(1) = 1d0` (below), it was off by (1/e)^qed
with no message. `mmb_ready` now takes the e of the request (0 for a Born
without a QED power). It checks e, once per value, against the library's
`umami:ew_reference`, with the bridge's 10⁻¹⁴, and stops the run
otherwise.

In a model with neither `aEWM1` nor `Gf`, the Fortran sets `GAL(1) = 1d0`
(a pre-existing bug), and the bridge used to rescale its reals by
(1/e)^qed. The check now stops such a run, with the two values, and so
does the Born loader.

**Removal (2b, built).** An mg7 output has no generated Fortran real
matrix element left, and nothing in it or in its run executables refers to
one:
- *Files.* No `matrix_N.f` (`export_fks.write_real_matrix_elements` returns
  before writing them; the `matrix_N.ps` stay). `real_me_chooser.f` is
  written from scratch by `ProcessExporterMadMatrixNLOReal._write_real_chooser`:
  `SMATRIX_REAL` calls `MG7_NLO_REAL_TRY` (or `_TRY_DIAGRAMS` when the
  real-channel partition asks for the diagram weights),
  `SMATRIX_REAL_VEC_BATCH` calls `MG7_NLO_REAL_TRY_BATCH` with the extra
  scale of each active event, and one BLOCK DATA. `real_matrix_weights.inc`
  sizes `REAL_AMP2` for the largest real library (manifest
  `diagram_count`). The luminosity chooser is written alone
  (`write_parton_lum_chooser`).
- *Manifest version 4*: each real gives `diagram_count` and
  `channel_diagrams`, and the output stops (pointing to
  `--me_exporter=fortran`) unless the real-channel numbers of the FKS
  driver are diagrams of the library with one amplitude each
  (`export_fks.check_real_channel_numbering`). The FxFx
  `max_n_matched_jets` is computed from the reals as before
  (`update_max_n_matched_jets`).
- *No fallback, no oracle.* The MC provider stops on a refused wave; the
  oracle (`MG7_MC_REAL_ORACLE_PERIOD`, `_RECORD_ONLY`,
  `mc_native_oracle`), the Fortran trace records (`trace_fortran_*`,
  `trace_cancel`) and `MG7_PROFILE_FORTRAN` are gone. A run that still sets
  a nonzero oracle period stops and names the journal replay, its
  successor. `mc_batch_trace.py` rejects `CANCEL` lines and any provider
  other than `umami`.
- *EW Sudakov.* A process without EW Sudakov terms links
  `Template/NLO/SubProcesses/ewsudakov_wrapper_absent.f` (process
  independent: the five routines stop with a message) instead of a
  generated `ewsudakov_wrapper.f`, which called the Fortran Born.
- *Build.* The rules that compile `matrix_*.o` (the OpenMP
  `-frecursive` list and the `-fno-automatic` rule) are marked in
  `makefile_fks_dir` and removed from an mg7 output by
  `export_fks.remove_fortran_real_rules`, with
  `Utilities/build_openmp_benchmark.sh`, before the archive is made.
  Deviation from the 2b plan, which removed the whole OpenMP block: that
  block also compiles `driver_vec.o`, `real_me_chooser.o` and `born.o`
  with `-frecursive`, which an mg7 output still needs under OpenMP; only
  the `matrix_*` parts are marked. Three `$(wildcard matrix_*.f)` remain
  outside the block (the object list of the executables and two
  dependency lines); they expand to nothing in an mg7 output and are left
  for the `makefile_fks_dir` split of Phase 5.
- *Metadata.* The worker record of an mg7 P directory names the real's
  model inputs, those the bridge passes at each call (`g`, `gal`): the
  model-state layout takes them for the real consumer instead of scanning
  `matrix_*.f`, and the helicity signature does not scan them;
  `born_support.finalize` stops if a `matrix_*.f` appears in such a
  directory. `info.html` lists the reals from the manifest and the
  libraries' `// Process:` lines.
- *Processes without real emission* (`[LOonly]`): no MadMatrix real
  exporter is created (`amcatnlo_interface.do_output`), so the output has
  no `src/`, no `PMM_*` and no bridge; its `real_me_chooser.f` is the
  Fortran output's, whose routines have no matrix element to call and
  return zero. Before, the generation crashed (`max()` of an empty
  manifest, then the conversion of an empty model).

`--me_exporter=fortran` outputs are unchanged, apart from the two marker
lines and a comment in `makefile_fks_dir`.

Tests: `tests/unit_tests/iolibs/test_nlo_mg7_no_fortran_reals.py` (16
tests: DY grouped, tt̄ ungrouped and low-memory, `[LOonly]`, EW Sudakov
standalone; files, chooser compiled alone, BLOCK DATA, manifest, archive,
`max_n_matched_jets`, model state and signature against the Fortran
output, stub, OpenMP rules and `make -n` in both modes, channel-number
refusals, `info.html` rows), the rewritten chooser test
`test_nlo_real_diagram_weights.py`, `test_model_state_layout.py`,
`test_native_provider_wave.py`, `test_mc_batch_trace.py`, and G7
`test_no_fortran_real_files` (no `matrix_N.f` in the output or the archive,
no rule, no script, no inventory file of kind real or ew_sudakov). G7's
allowed entries `smatrix_real_fortran`, `mc_native_oracle`,
`sudakov_wrapper_frame` and `compute_ewsudakov` are gone.

**Acceptance tests.** `test_nlo_real_offload_contract.py` and
`test_nlo_frame_routing.py` take every Fortran reference from a second
output of the same process made with `--me_exporter=fortran`, and the mg7
output only for MadMatrix evaluations: the row maps and real-ME contract
come from the manifest; the fallback cases became stop cases
(`test_grouped_qcd_ttx_production_scalar_and_stops`: backend fortran and a
missing library stop with their messages); the CUDA fallback case became
`test_grouped_mixed_wj_madmatrix_gpu_refusal`, which checks `gpu_refusal`
and the stop of a cuda wrapper and needs no GPU. Two breakages of the
drivers that predate 2b were fixed on the way: `fks_info.inc` declares
`IROW`, which the probe driver also declared, and `nlo_real_offload.o`
needs `me_journal.o` (item 3). `test_nlo_frame_routing` (2 tests) and
`test_restricted_orders_scalar_and_batch` pass. The tests that compare
with `nlo_real_amplitudes_oracle.json` fail on the base commit already:
K13 (37bffff2b8) merges grouped `P0_QQx_ttx` to 6 FKS rows, and the
oracle holds 24. With the merge switched off in a scratch runner, the
qcd real-components, fortran-vector, madmatrix-scalar, production-and-stops
and mixed W+j production tests pass. Not run: the SIMD, low-memory and
mixed W+j MadMatrix variants, and CUDA. Repaired on 2026-12-24 without
re-recording: `_case_for_output` binds each stored record to its FKS
configuration and flavour index by (real ME, topology, PDGs), and the tests
compare every row of a class, not its representative only.

**IOTest drift** (reported, goldens not regenerated). `test_manager.py -R`
on the eight FKS and EW Sudakov IOTests (`IOExportFKSTest`,
`IOExportEWSudTest`) names 445 differing files at c15f9b2768 already (the
same 445 as 3c found) and 484 with Phase 3e: the 39 new ones are
`mc_provider_worker.f` (26) and `native_real_me_chooser.f` (13), which the
shared provider templates change (S4). The IOTests make Fortran outputs, so
this is template drift, not a change of what they compute. Files that
drift at the base already, among them `real_me_chooser.f` and
`mc_native_context.f90` (26 each), change further with 3e (the oracle
call and the Fortran trace records are gone from the template), which a
name list cannot show. No golden records `makefile_fks_dir`.

**Proof that nothing read the removed code** (outputs made before 2b, S0,
and after it, by the same scripts: grouped DY and ungrouped tt̄ with mg7
and Fortran, FKS standalone tt̄ `--limits`, `u u~ > e+ e- [LOonly=QCD]`;
FO 400×1 points and MC@NLO 200 events with `shower=OFF`, iseed 42,
vector_size 1 and 16; session scratch `p3e/2b/verify/{base,post}`):
- *Runs.* All 13 runs give the same `res_*.txt`, `MADatNLO.HwU` and LHE
  event bodies as S0, bit for bit; the `test_soft_col_limits` logs of the
  FKS standalone output are identical (68 PASSED, 0 FAILED). The `[LOonly]`
  output generates, builds and runs FO (329.6 ± 18.2 pb).
- *Files.* No `matrix_N.f` in the outputs or their archives; the choosers
  match none of `SMATRIX<N>_AMP`, `_FORTRAN`, `SMATRIX_REAL_VEC(`,
  `_DEFAULT`; one BLOCK DATA per P directory; no `ewsudakov_wrapper.f`,
  no benchmark script, no `matrix_*` in the OpenMP rules.
- *Builds.* `madevent_mintFO`, `madevent_mintMC`, `gensym`, `check_poles`
  and `test_soft_col_limits` link in every P directory; no `matrix_*.o`,
  and no object defines or references `smatrix<N>_`, `matrix_<N>_`,
  `sqsoindex<N>`, `realmirror<N>`, `get_nsqso_real<N>`,
  `smatrix_real_fortran`, `mc_native_oracle`, `mc_execute_native_fallback`,
  `trace_fortran_*`, `trace_cancel` or `mc_oracle_*`.
- *Inventory.* Against S0, only removals: the files of kind real (6 in DY,
  11 in tt̄) and ew_sudakov (2, 3), and their edges (24 + 20 in DY, 44 + 30
  in tt̄). No run edge of kind real or ew_sudakov is left.
- *Metadata.* `max_n_matched_jets`, `helicity_signature.json` and
  `model_state_layout.json` (`used`, `fixed`, `dynamic`) equal those of the
  Fortran output and of S0.
- *Journals and traces.* The request and result records of the ME
  journals and the MC batch traces are those of S0 (the journals' embedded
  manifest is version 4). The MC traces pass `mc_batch_trace.py` (DY and
  tt̄, width 16, and width 1 with `--width-one-control`; one MC run's
  traces at a time, without the empty traces of executables that draw
  nothing). Replays with `--quad` against the Fortran outputs: DY FO at
  width 16, 34872 requests, 23714 above 10⁻¹² all explained (23233
  conditioning, 481 Fortran off), exit 0; tt̄ MC@NLO at width 16, 955666
  requests, 40338 above 10⁻¹², all explained but one (29547 conditioning,
  10790 Fortran off): a soft point whose momenta are inconsistent at 1.7
  times its smallest invariant, where Fortran returns NaN and mg7 a finite
  value, which the classifier cannot call conditioning without a Fortran
  value. In DY at least 20842 of the 23714 come from the two journals
  written in the P directories (the launch's limit tests, 16000 requests
  each), since the integration channels' journals hold 2872 requests.

**Cross sections after 2b** (grouped outputs, `--me_exporter=mg7`
against `--me_exporter=fortran`, iseed 4242, nn23nlo; FO grids 2000×2 and
10000×2 points for DY, 8000×2 and 80000×2 with `ptj 50` for tt̄j, 8 cores;
session scratch `p3e/xsec`):

| Run | vector_size | mg7 (pb) | Fortran (pb) | difference |
|---|---|---|---|---|
| DY `p p > e+ e- [QCD]`, FO | 1 | 2075.983 ± 14.2 | 2075.977 ± 14.2 | 2.7·10⁻⁶ (same seed) |
| | 16 | 2094.109 ± 13.8 | | 0.9σ |
| tt̄j `p p > t t~ j [QCD]`, FO | 1 | 284.888 ± 4.10 | 284.960 ± 4.10 | 2.5·10⁻⁴ (same seed) |
| | 16 | 288.165 ± 5.49 | | 0.5σ |
| DY, MC@NLO, 2000 events, `shower=OFF` | 16 | 2095.3149 ± 6.30 | 2095.3150 ± 6.30 | 5·10⁻⁸ |

The Fortran reference runs at the NLO default `vector_size = 1`, so the
vector-1 rows compare one integration with itself: grid adaptation
amplifies the last-digit differences of the reals, more in the longer tt̄j
run. At `vector_size = 16` the integration draws other points, and the
comparison is statistical.

### Item 1: reals that depend on μ_R beyond α_s (K4)

**Which models hit it.** In every local NLO-capable UFO (the repository
models, `tests/input_files`, the UFO model database), no tree coupling and
no mass or width depends on `MU_R`. `MU_R` appears only in counterterm
couplings, which the reals never use: `loop_sm`, `loop_qcd_qed_sm` and its
variants, `LoopSMTest`, `LoopSMEWTest`, `loop_smgrav`, `loop_MSSM`,
`DM_pion`, `IDM_NLO_EW_CM`, `topphilic_NLO_EW_CM`. `scale_dependence` fires
only for models with running elements, SMEFTatNLO_running and its
restrictions, and there for every real of every process: the clause on
`model['running_elements']` (`madmatrix/output.py:2061-2062`) also flags
reals that use no running coupling.

**What runs.** In SMEFTatNLO_running, 22 of the 685 tree couplings depend on
the 19 running four-quark coefficients, for example `GC_109 = ctq1·i/Λ²`
with key `('ctq1',)`. Fortran evolves the coefficients in `UPDATE_AS_PARAM`
through the generated `C_RUNNING_k` (`export_v4.py:18112-18257`):
C(μ′) = expm(M₁ r₁ + M₂ r₂) C(Q), with r₁ = (1/g − 1/g₀)/β₀,
r₂ = ln(g₀/g)/β₀, g₀ the strong coupling at the block scale Q, g the one at
the extra scale μ′ and β₀ = 11 − 2/3 `maxjetflavor`. With
`fixed_extra_scale = True`, the run-card default, this happens once per run
at `mue_ref_fixed`; otherwise per event at μ′ = `mue_over_ref`·μ_R, where g
is G itself when `mue_over_ref = 1`. A third form (`template_running_x3`)
depends on μ_R directly; no local model uses it. MadMatrix takes the
coefficient-keyed couplings as card values at Q, per instance and never
evolved (a parameter or coupling is per lane only if `aS` is in its key,
`export_cpp.py:163`, `222`). In the per-event mode those couplings are not
monomials in G either, so the unit-G rescaling of the bridge would be wrong
even with the right values.

**Design** (agreed 2026-12-22, decision 1; built, see "As built"): MadMatrix computes
these parameters per lane.

1. Only the reals that use a running coupling
   (`model.get_rge_parameters_used`, `base_objects.py:2505-2520`) are
   running reals. The other reals of a running model go to MadMatrix as any
   real. Refused at output, with `--me_exporter=fortran` as the way out:
   tree couplings, masses or widths keyed by `MU_R` or by the extra scale
   (`muprime`), and the x3 form.
2. The evolution is generated in C++ beside
   `computeDependentCouplings_fromG`: M₁ and M₂ per running block (all the
   coefficients that mix, `model.get_running`) as exact doubles, or as
   expressions of the independent parameters evaluated at parameter setup;
   C(Q) from the card; the couplings and parameters keyed by `aS` or by a
   running name in the per-lane set, the Fortran rule (`export_v4.py:16428`,
   `16475-16493`) without `MU_R`, which is refused. Per lane,
   C(μ′) = expm(A) C(Q) with A = M₁ r₁ + M₂ r₂, computed as the action of
   the exponential on the vector by a truncated Taylor series with scaling.
   It is an independent algorithm: the Fortran's Padé `c8mat_expm1` is in
   `Template/Running`, an LGPL download that MG7 does not ship. Both are
   exact to rounding for the norms that occur, so the outputs agree to
   rounding once the Fortran precision bugs are fixed ("Findings while
   building"). Lanes with the same g at μ′, bit for bit, share one
   evolution per call: with a fixed extra scale, every lane does.
3. Inputs: the UMAMI 1.6 draft per-lane input
   `UMAMI_IN_G_STRONG_EXTRA_SCALE`, the strong coupling at μ′. A running
   library accepts it and does not require it: without it the parameters
   keep their param-card values, the values at the scale of their blocks.
   Every other library refuses it (`UMAMI_ERROR_UNSUPPORTED_INPUT`). Per
   instance, through `umami_set_parameter`, the driver sets
   `umami:running_flavours` (`maxjetflavor`, for β₀) and
   `umami:running_g0:<block>` (g at the scale of each running block), so
   that α_s stays the driver's (the PDF's). A running library given the
   input before they are set fails.

   Optional, not required (changed while building, see "Findings while
   building"): it is what the Fortran does where no program sets the
   extra scale (`test_soft_col_limits`, FKS standalone `--limits`: `GOTHER`
   stays 0 and the parameters their card values, for any number of
   blocks), and what the LO users of the same libraries (madspace,
   `check_sa`, MadtRex, LO on GPU, the MadSpin densities without an extra
   scale) did before item 1, as `warn_rge_not_supported` says. The bridge
   passes the input for a running real when the model has set the extra
   scale on every lane of the call, leaves it out when on none, and stops
   when on some only. The check that an NLO integration does pass it is
   the bridge's, which knows from the manifest which matrix elements run,
   not the library's.
4. The Fortran model of a running output keeps its g at μ′ beside G
   (`GOTHER` from `UPDATE_AS_PARAM`, `GOTHER_VEC` from
   `UPDATE_AS_PARAM_VEC`), in the three modes: fixed, per event with
   `mue_over_ref = 1`, and per event with another ratio. It travels per
   lane like G: the scalar try, the FO batch, the MC request. The FO
   prefetch key and the MC compatibility key gain it, and the journal
   writes it (`ge=`).
5. The bridge passes the physical G to the running reals (their couplings
   are not monomials in G), without the g^qcd rescaling; the e rescaling
   is unchanged.
6. Running reals are CPU only: the manifest marks them false for cuda and
   hip, and launch refuses those backends with the reason.
7. The Borns of 3c, and the counterterm Borns that FO and MC evaluate at the
   real-emission couplings, need the same inputs. Phase 3c keeps the
   Fortran provider for them meanwhile. Since the library does not require
   the input, a Born bridge that does not pass it must send running Borns
   to that Fortran provider itself; otherwise they get card values without
   a word.

The alternative that was not chosen (Fortran's model code keeps evolving the
coefficients per event, as now, and the libraries receive the evolved values
per lane) needs no RGE in C++, but every lane then carries the coefficients
and the libraries depend on the generated Fortran model code.

Not checked: `BinothLHA.f:133-137` and `766-769` set `mu_r = sqrt(QES2)`
and call `update_as_param` without restoring `mu_r`, so a running ME
evaluated after the virtual at the same point would see μ_R = Q_ES (equal
to μ_R by default). Scale reweighting with the extra scale tied to μ_R is
an open point of both outputs (`dev/plans/nlo_eft_running_plan.md`, G4).

**As built.**

- *Library.* A process whose couplings use parameters that running.py
  evolves gets `SubProcesses/P*/RunningBlocks.h` (`MADMATRIX_RUNNING_PROCESS`,
  the blocks, their M₁/M₂ as exact doubles or expressions, the card
  parameters), from `model_handling.running_blocks`, the convention of the
  Fortran `C_RUNNING_k` (row = index(X), column = index(Y)).
  `backend/common/RunningEvolution.h` evolves them per lane (Taylor series of
  the action of the exponential, in ceil(‖A‖) steps; lanes with the same g
  share one evolution; a norm above log(DBL_MAX) is UMAMI_ERROR), and
  `G2COUP` takes the evolved values (nullptr: the card values). Only the NLO
  real exporter and `output standalone` write `RunningBlocks.h` (exporter
  flag `evolves_running`); `output mg7`, which madspace evaluates without
  the extra scale, keeps the card values as `warn_rge_not_supported` says.
  A coupling is per lane when its dependence key holds `aS` or an evolved
  parameter (`model.depends_on_scale`, used by the model converter, by
  `CPPProcess` and by the call writer). `--hel_recycling` is refused for a
  running process, and `choose_good_helicities` leaves the choice to the
  first events: an amplitude zero at the card values need not be at μ′.
- *Input.* `UMAMI_IN_G_STRONG_EXTRA_SCALE` = 21 is optional (design point 3).
  GPU libraries do not support it and evaluate a running process at the
  card values; launch refuses cuda and hip for running reals (`gpu_refusal`).
- *Grouping.* A flavoured coupling is per lane when any of its members is
  (`model_handling.flavor_coupling_runs`; it used to look at one member,
  which broke the build when that member ran and froze the running member
  otherwise). Its members that do not run get a per-lane copy `DC_<name>`
  among the dependent couplings, which the flavour table points to
  (`flavor_member_copies`, `flavor_member_slot`). Grouped and ungrouped
  `e+ e- > mu+ mu-` of the test model agree to 3·10⁻¹⁶ at the card values and
  evolved (`test_madspin_running_density.test_grouped_leptons`).
- *Output.* `ProcessExporterMadMatrixNLOReal.real_running_blocks` refuses,
  naming the real and pointing to `--me_exporter=fortran`, a real that
  depends on `MU_R` or `muprime` through couplings, masses or widths, a
  running mass or width, the x3 form, or a block spanning several scale
  blocks. The manifest gives each real `running` (blocks and scale
  parameters, or None).
- *Bridge and driver.* `initialize_bridge` calls
  `MG7_NLO_REAL_RUNNING_CONSTANTS` (`maxjetflavor` as raised by setcuts, g₀
  = sqrt(4π ALPHAS(Q)) per block) and `mg7_nlo_real_set_running`, and
  journals both (`PARAM`). `mg7_nlo_real_extra_scale_g` gives `GOTHER` (slot
  0) or `GOTHER_VEC(slot)`, 0 until the model sets one; the bridge passes the
  input when every lane of a call has g′ > 0, leaves it out (card values)
  when none has, and stops when some have. Running reals get the physical G
  without the g^qcd rescaling. g′ is part of the FO prefetch key, of the MC
  request (captured at prepare time with G) and of the journal (`ge=`).
- *Fortran reference.* The running writer of `export_v4.py` now writes the
  matrices and β₀ in double precision, handles G terms (M₁, r₁; chosen
  whenever an M₁ entry is non-zero, not only on the diagonal), G² terms and
  entries that are expressions of model parameters; `GOTHER` starts at 0.
- *MadSpin* (decision 8): the density libraries take `g_extra` per event in
  the same evolution (`Density.cc`, `madmatrix.density`); see
  "MadSpin and running parameters" below.

**Test process.** `tests/input_files/SMEFTatNLO_running` with
`restrict_4f`: `import model <MG>/tests/input_files/SMEFTatNLO_running-4f`,
`generate u u~ > t t~ QED=0 NP^2<=2 [QCD]`, ungrouped (grouping refuses its
four-fermion vertices), with three run cards: `fixed_extra_scale = True`
and `mue_ref_fixed = 172.5`, the block Q, where nothing runs (control);
`mue_ref_fixed = 2000`, evolved once; `fixed_extra_scale = False`,
`mue_over_ref = 1`, evolved per event. It needs `install RunningCoupling`:
`Template/Running` is not in a checkout, and `export_fks.py:284-286` stops
without it.

**Test model under grouping** (decision 6): `tests/input_files/loop_sm_runningZe`,
`loop_sm` with one running parameter. `cZe` (block `RUNTOY`, Q = 91.188,
card value 1) multiplies the two couplings of the Z e⁺e⁻ vertex only
(`GC_21_cZe`, `GC_24_cZe`), and runs as d cZe/d ln μ = −α_s/(2π) cZe, so
cZe(μ) = (α_s(μ)/α_s(Q))^(1/β₀); `muprime` is block `LOOP` code 2. No quark
vertex or counterterm depends on it, and the model has no four-fermion
vertex, so `p p > e+ e- [QCD]` groups. Its restriction cards hold cZe =
0.9999999 (a value of exactly 1 would remove the parameter) and muprime ≠
MU_R (equal values in one block are merged). Grouped, e and μ merge, and the
Z-lepton vertex becomes a flavour coupling (`FLV_24`, `FLV_25`) whose e
member runs and whose μ member does not: `model.get_rge_parameters_used`
must be given the member couplings, not the `FLV_*` names.
`tests/unit_tests/various/test_toy_running_model.py` checks the model (4
tests, import only). Fortran FO runs of grouped DY, seed 4242: 2.220(50)·10³
pb with the running per event (`fixed_extra_scale = False`,
`mue_over_ref = 1`), 2.172(48)·10³ pb with it fixed at the block scale,
identical to all printed digits to the `loop_sm` output with the same
settings; the Fortran `MDL_CZE` follows (α_s(μ)/α_s(Q))^(1/β₀) to 2·10⁻⁹
before the precision fix of the running writer.

**Validation** (mg7 against `--me_exporter=fortran`, same seed, FO, nn23nlo;
outputs and logs in the session scratch `p3e/k4` and `p3e/toy3`):

| Process | Card | mg7 (pb) | Fortran (pb) | relative |
|---|---|---|---|---|
| SMEFT 4f `p p > t t~` (p = p b b~, 9 P dirs, 40 running reals) | fixed, μ′ = Q | 1158.147 ± 3.26 | 1158.151 ± 3.26 | 3.7·10⁻⁶ |
| | fixed, μ′ = 2 TeV | 1150.144 ± 3.25 | 1150.143 ± 3.25 | 8·10⁻⁷ |
| | per event | 1156.605 ± 3.25 | 1156.607 ± 3.25 | 1.7·10⁻⁶ |
| toy grouped `p p > e+ e-` | per event | 2155.021 ± 14.9 | 2155.024 ± 14.9 | 1.3·10⁻⁶ |
| | fixed, μ′ = 2 TeV | 1925.831 ± 13.1 | 1925.829 ± 13.1 | 1.1·10⁻⁶ |
| | fixed, μ′ = Q | 2075.977 ± 14.2 | 2075.977 ± 14.2 | 1.7·10⁻⁷ |

The toy runs agree with the Fortran references made before item 1. The
first test process, `u u~ > t t~ QED=0 NP^2<=2 [QCD]`, is not IR safe at NLO
(the u ∥ u limit of `u g > t t~ u` has the Born `g g > t t~`, which is not
generated): it serves same-seed comparisons only (agreement to 3·10⁻⁸ on all
three cards), not totals.

**Pointwise** (journal replays against a Fortran output, `--quad`, all the
journals of a run including those of `test_ME`, which have no extra scale;
after the two replay fixes of the findings below; session scratch
`p3e/replay3`):

| Output | Requests | passed | conditioning | Fortran off | mg7 off | Exit |
|---|---|---|---|---|---|---|
| SM `p p > t t~` (p = p b b~) | 24621 | 150 | 22387 | 2084 | 0 | 0 |
| toy grouped `p p > e+ e-`, per event | 23831 | 100 | 23248 | 482 | 1 | 1 |
| SMEFT 4f `u u~ > t t~`, per event | 7347 | 50 | 7212 | 85 | 0 | 0 |
| SMEFT 4f `p p > t t~`, per event | 86887 | 450 | 84107 | 2266 | 63 (+1 NaN in quad) | 1 |

None of the remaining points is a wrong matrix element.
- *Toy.* The point is a component 500 times below its row's median (3.3·10⁻³
  against 1.6): mg7 is 9.7·10⁻¹¹ from the quadruple value, an absolute
  3·10⁻¹³ of the row's scale. The cancellation is between amplitudes, which
  the input inconsistency κ the classifier uses does not see.
- *SMEFT.* 63 of the 64 come from the `test_ME` journal of `P0_gg_ttx`: soft
  and collinear points with κ from 1.5·10⁻⁸ to 6·10², where mg7 is up to
  0.26 from the quadruple value against Fortran 0.014. In 52 of them,
  Fortran itself is more than 10⁻⁶ off. Over the 59660 points with
  κ > 10⁻⁹, the two are equally sensitive (median log₁₀ of the ratio of
  their distances −0.02), and Fortran is the worse more often: by 10× at
  2074 points against 674, by 100× at 839 against 80. The 64th point has
  κ = 3·10⁵ and a NaN in quadruple precision.

### MadSpin and running parameters (decision 8)

MadSpin's MadMatrix density libraries evolve the parameters that running.py
evolves with the same code as the reals. The density entry points
(`Density.cc`: `madmatrix_density`, `madmatrix_density_boosted`,
`madmatrix_matrix_element`) take `const double* g_extra` per event after
`alpha_s` (nullptr: the card values); `madmatrix_running_blocks` names the
blocks of a library; `MadDensityLibrary.set_running(nf, g0)` sets the
constants after `initialise`, and hands `g_extra` only to the subprocesses
that run (a production may mix both). Status 4: `g_extra` without the
constants or g ≤ 0; status 5: `g_extra` given to a library that does not
run. The `scale_dependence` of a standalone output no longer lists "running
elements of the model"; it keeps the couplings, masses and widths keyed by
`MU_R` or `muprime`.

What MadSpin passes for the production (`MadSpinInterface.extra_scale_running`,
from the banner of the events):

- a run card without `fixed_extra_scale` (mg7 LO): no evolution, as the
  events were made, with an info line;
- `fixed_extra_scale`: g′ = sqrt(4π α_s(`mue_ref_fixed`));
- per event with `mue_over_ref` = 1: g′ = sqrt(4π `aqcd`) of the event, the
  α_s at the scale that wrote the event (`AQCDUP`, `write_event.f`);
- per event with another ratio: refused (InvalidCmd), since the events carry
  no μ_R; supporting it needs the scale in the LHE file (follow-up);
- nf = `maxjetflavor`, raised to the model's flavour number for NLO events
  as `setcuts.f` does; g₀ per block = sqrt(4π α_s(Q of the block in the
  banner's param card)), α_s from LHAPDF only for `pdlabel lhapdf`, else
  the two-loop running of the param card (as `pdfwrap.f` for the built-in
  sets).

Decay libraries keep their card values, the values the mg7 decay
generation used; an info line says so when a decay library has running
blocks. The Fortran density backend (standalone `UPDATE_AS_PARAM`, nf = 5
hard-coded) evolves both to the event's G: the two backends differ there by
design. Tests: `tests/unit_tests/madspin/test_madspin_running_density.py`
(15).

## The Born part (on 3c)

Started 2026-12-23 on the merge of 3c (`64e77d9b2e` and its note commit)
into this branch. Plan rows: the Born rows of the 3e table and 3c's "Phase
3e hooks" (`dev/notes/nlo_madmatrix_born_phase3c.md`). Rule: an
`--me_exporter=mg7` output has no Fortran Born to fall back to; what
MadMatrix cannot evaluate is refused when the output is written, with a
pointer to `--me_exporter=fortran`.

### Step 0: what still reaches Fortran Born code

The DY output (`p p > e+ e- [QCD]`, grouped, mg7) after the merge has 14
`born`, 4 `born_colour`, 88 `born_support` and 2 `extra_cnt` files, and
these run-time edges into them (G7's allowed list). Three code reads
(2026-12-23) found which edges run Born arithmetic and which are facades:

| Edge | What runs | Born part |
|---|---|---|
| `binothlha` → `pickhelicitymc` (`born_hel.f`) | the helicity pick of MC over helicities in the virtual. It already calls the facade `sborn_hel` (provider `helicity_orders`); one `ran2`; per-order weights normalised by their sums, so couplings and identical-particle factors cancel | move `PickHelicityMC` to the facade file |
| `binothlha_frame` → `sborn_amp` (`born.f`) | **generated Born HELAS** at `p_f`, for `amp_split_born` (the tagged-photon α(0)/G_μ conversion) only; its SAVEAMP is unused since 3c | take `amp_split` of the `sborn_frame` call `fks_singular.f` makes at the same point |
| `sborn_amp_saved_frame` → `sborn_amp` | generated Born HELAS with SAVEAMP, for EW Sudakov only (`compute_ewsudakov_buffered` returns before it without EW Sudakov) | EW Sudakov refused; a stop stub |
| `bornsoftvirtual_buffered`, `sbornsoft_store_buffered` → `sborn_sf_store` (`sborn_sf.f`) | already the facade `sborn_sf_frame` → provider | move to the facade file |
| `sborn_native`, `sborn_sf_native` | facades → provider (`mc_born_local`) | unchanged; the files they call lose the Fortran Born |
| `extra_cnt_native` → `extra_cnt` | provider; MadMatrix declines `extra > 0`, so the provider's Fortran `extra_cnt` and `born_cnt_*` serve | MadMatrix libraries (below) |
| provider `mcb_provider_<n>` (`Source/BornSupport/p<n>/matrix.f`, private HELAS in `deps/`) | the Fortran Born of every request MadMatrix declines or cannot load: extra counterterms, EW Sudakov single helicity, `fortran_reason` providers, a disabled library, `MG7_NLO_BORN_BACKEND=fortran`, GPU reals, a second configuration epoch | removed in mg7 outputs; each case is a refusal or a stop |

Other run executables call facades only (gensym, `test_soft_col_limits`,
`check_poles`, `montecarlocounter`); `reweight_xsec_events` links the Born
objects but calls only `born_query`; `check_fks` (FKS standalone) calls
the generated `SBORN`/`SBORN_SF` directly.

**EW Sudakov is more than a single-helicity Born.** `--ewsudakov` (a
process flag) writes, per P directory: `ewsudakov_goldstone_me_N.f`
(Born with longitudinal W/Z replaced by Goldstones, one helicity row),
`ewsudakov_me_N.f` (complex interference of the base's JAMPs with those of
an SU(2) partner process at *reshuffled* momenta, through a rectangular
two-basis colour matrix), and `numder_*.f` (central differences of the
one-helicity Born in six model inputs, each with `COUP()` recomputed: 12
extra evaluations per helicity). The plan row ("MadMatrix request at a
given helicity per lane") covers only the first factor; the Goldstone
Borns, the partner interferences and the parameter derivatives are
generated Fortran too. A MadMatrix single-helicity Born alone would
therefore leave Fortran ME code in every EW Sudakov output. MadMatrix can
shift a model input at run time: `umami_set_parameter` sets it on one
library instance (`setParameterByName`, `backend/cpu/umami.cc`) and
recomputes that instance's derived parameters and couplings
(`setIndependentParameters`, `setIndependentCouplings`,
`refreshIndependentParams`), and the α_s-dependent couplings are recomputed
for every batch. The derivatives can therefore be taken on a dedicated
instance. (Corrected 2026-12-23. An earlier version of this note said that
MadMatrix has no such way.) EW Sudakov moves to MadMatrix in its own phase,
3f. Until then an mg7 output refuses it (As built, item 1).
(Unverified, from the read: since `c7570d3c77` the wrapper no longer resets
`calculatedBorn`, and `BORN` reuses SAVEAMP without a momentum check; the
numerical derivatives may then come out zero. Not checked here.)

**Extra counterterms** are FO only (`sborncol_fsr`/`_isr` stop with
`nlo_ps`; launch refuses NLO+PS with EW corrections). Each is the tree ME
of the Born with the splitting mother at leg ij exchanged for the other
perturbation's mother (g ↔ γ), at the Born momenta, returning per split
order j the Born summed over the squared orders allowed at `nlo_orders−2`
in j and the azimuthal (spin-correlated) form of leg ij. Created in
`fks_base.py:855-986`; smallest test process `g u > w+ d QED^2=4
QCD^2=4 [real=QCD QED]` (LoopSMEWTest, `nlo_mixed_expansion`).

**Configuration epochs** never change within a current run: every
executable sets the card twice before its first Born, and the only
mid-run `COUP` calls are EW Sudakov's derivatives. The 3c loader's
"first epoch only" is latent.

### Design

1. **Refusals at output.** In an mg7 output a Born provider with a
   `fortran_reason` is an error, not a Fortran provider: EW Sudakov,
   polarised Born legs, decay chains and bound states, couplings that depend
   on the scale beyond α_s (MU_R), coupling orders other than QCD and QED,
   and a manifest that does not match its provider
   (`madmatrix_born_mismatch`). The message names the reason and
   `--me_exporter=fortran`. Running parameters are no longer a reason
   (item 4).
2. **Every Born has a library**, `[LOonly]` included (today
   `generate_real_processes` returns before the Born for LOonly).
3. **Provider without the Fortran Born.** In an mg7 output `finalize`
   writes no `matrix.f`, `helicity_sampler.f` or private HELAS (`deps/`);
   the adapter checks the request and calls `mcb_provider_mm_<n>`, and a
   request it does not handle is an error status, which the caller turns
   into a stop. The loader is compiled strict (`mmb_strict`): a failed
   load, a mismatch, a failed evaluation, a second configuration epoch,
   `MG7_NLO_BORN_BACKEND=fortran` and a GPU backend stop the run with the
   reason instead of disabling the library. `order_queries.f` is written
   from the manifest's order tables instead of being cut from `born.f`.
4. **Running Borns** (3c hook): the library is built with
   `evolves_running`; the loader passes the physical G and g′ (`GOTHER`)
   per lane, sets `umami:running_flavours` and `umami:running_g0:<block>`
   as the real bridge does, and the adapter rescales by e^QED only. g and
   g′ join the cache key (bit patterns); the FO prefetch records them with
   the point. The test is the manifest's per-ME `running` entry, as for
   the reals.
5. **Extra counterterms**: one MadMatrix library per distinct extra-
   counterterm process of a provider (`PMM_B<born>_C<k>`), built like the
   Born library with no colour links and the ij leg as spin leg, listed in
   the provider's manifest with each sector's extra index, flavour row and
   spin slot. `mcb_provider_mm_<n>` serves `request%extra`: the Born from
   its own library and `result%extra`, `split_counterterms` from the extra
   one, with the order selection of `born_cnt_*.f`.
6. **P directory.** An mg7 output has no `born.f`, `born_hel.f`,
   `sborn_sf.f`, `b_sf_*.f`, `born_cnt_*.f` or `extra_cnt_wrapper.f`. One
   generated `born_facades.f` holds the facades (`sborn`, `sborn_sf`,
   `sborn_hel`, `extra_cnt`, `sborn_onehel` for the EW Sudakov checkers),
   `PickHelicityMC`, the `sborn_sf_store` wrapper and the
   `GET_EXTRA_CNT_*` lookups; `makefile_fks_dir` names the Born objects
   through one marked variable that the mg7 output rewrites.
   `binothlha_frame` no longer calls `sborn_amp` (Step 0 table);
   `sborn_amp_saved_frame` is a stop stub.
7. **G7.** `Source/BornSupport/**` (but `p*/matrix.f`,
   `p*/helicity_sampler.f`, `deps/`), `P*/born_support.f` and
   `P*/born_facades.f` become one non-ME kind, `born_glue`: the
   dispatcher, the loader, the adapters and the model-state glue hold no
   HELAS call, and any call from them into HELAS or the model is still an
   edge G7 reports. The Born entries of `ALLOWED` go; the virtual's (3d)
   remain.
8. **GPU reals.** The Born libraries are built with a CPU backend (the
   SIMD width `auto` resolves to) next to cuda or hip reals.
9. **FKS standalone** (`output standalone --fks`) with
   `--me_exporter=mg7` follows the same rules: its `check_fks` calls the
   facades.

MC@NLO Born waves stay deferred (3c "6. MC@NLO"): an MC@NLO Born is
evaluated alone, at width 1.

Validation: pointwise through the ME journal against a
`--me_exporter=fortran` output at the G2 tolerances (Born, colour and
charge links, spin-correlated, helicity weights, extra counterterms); FO
and MC@NLO cross sections of DY, tt̄, `p p > e+ ve j` and tt̄j, grouped and
physical, against the Fortran output; an extra-counterterm process (FO)
and the SMEFT tt̄ running Born (FO) pointwise; G7 with no Born entry; the
IOTest drift listed.

### As built (2026-12-23)

The design above, with these choices and deviations.

1. **Refusals.** An mg7 output stops with an `InvalidCmd` that names the
   reason and `--me_exporter=fortran` for: a Born with a
   `fortran_reason` (`nlo_born_fortran_reason`: EW Sudakov, polarised
   legs, decay chains or bound states, scale dependence beyond running.py);
   a Born or extra counterterm whose couplings follow MU_R or μ′ in any
   other way than running.py (`real_running_blocks`, shared with the
   reals); a missing or mismatched manifest (`madmatrix_born_manifests`);
   Born channel diagrams that are no channel of the library
   (`born_channel_diagrams`). *Deviations:* coupling orders other than QCD
   and QED are not refused, since MadMatrix evaluates them (the SMEFT tt̄
   check below has NP). What matters is the power of G of each coupling,
   not its order's name (item 11). EW Sudakov is refused as a whole rather than
   given a MadMatrix single-helicity Born, because the Goldstone Borns, the
   partner interferences and the parameter derivatives (Step 0) are
   generated Fortran too. Moving EW Sudakov is its own phase.
2. **Strict loader.** In an mg7 output `mc_born_madmatrix.f90` has no
   disable path: a failed load, mismatch or evaluation, a second
   configuration epoch, `MG7_NLO_BORN_BACKEND=fortran` and a GPU backend
   stop the run with the library's name.
3. **Facades.** `born_support.py` writes `P*/born_facades.f`: `sborn`,
   `sborn_sf`, `sborn_hel`, `extra_cnt`, `PickHelicityMC`, the
   `sborn_sf_store` wrapper and the `GET_EXTRA_CNT_*` lookups.
   `makefile_fks_dir` picks `BORN_OBJECTS`, `BORN_HEL_OBJECTS`,
   `BORN_SUD_OBJECTS` and `BORN_SA_OBJECTS` by whether `born_facades.f`
   exists. The frame routines that read the Fortran Born's amplitudes
   (`sborn_amp_saved_frame`, `sborn_amp_vec_frame`,
   `sborn_onehel_amp_frame`, `sborn_sf_amp_frame`) are stop stubs, and the
   provider (`Source/BornSupport/p<n>/adapter.f`) has no `matrix.f`,
   `helicity_sampler.f` or `deps/`.
4. **`[LOonly]`** processes get their Born libraries (and no real library).
5. **Running Borns** are built with `evolves_running`. The loader passes
   the physical G and g′ per lane, `umami:running_flavours` and
   `umami:running_g0:<block>`, and the adapter rescales by e^QED only.
   *Deviation:* the FO prefetch does not record a running Born, because the
   prefetch pass does not set the scales of the requests. It is evaluated
   on its own, on demand.
6. **Channel weights.** `result%diagrams` holds the weight of diagram d
   (the square of its first amplitude) at the number of that amplitude
   (`mm_diagram_amplitude`), which is where the Fortran Born accumulates it
   and where the multi-channel reads it (`mapconfig`). Before this fix, a
   diagram with several amplitudes shifted the channels. The SMEFT tt̄
   channel fractions were wrong; after the fix they agree to 4.3e-16.
7. **Extra counterterms.** `generate_extra_counterterm` writes one
   library `PMM_B<born>_C<k>` per distinct extra-counterterm process, with
   leg ij as spin leg and no colour links. `madmatrix_extra` writes
   `mcb_extra_<pid>_<k>`, `assign_madmatrix_slots` gives it a loader slot,
   and `madmatrix_extra_tables` gives the SBORN_CNT order tables.
   *Fix (2026-12-24):* `born_cnt_<k>.f` averages with the identical-particle
   factor of the sector's Born (`export_fks.get_den_factor_lines` with
   `born_me`: IDEN 72 for `u u~ > a g` in the `u u~ > g g` directory), the
   library with its own (36). For `u u~ > jj jj QED^2=4 QCD^2=4
   [real=QCD]` (`jj = g a`) the mg7 extra counterterm was twice the
   Fortran one, and the collinear tests of the sectors whose q q~ pair
   comes from a photon failed (fraction 1.00 at QCD 2, QED 4). Each
   sector now records the factors of its counterterm row and of its Born
   row (`identical`, `_nlo_extra_sectors`), and `mcb_extra_<pid>_<k>`
   scales by their ratio (`mm_sym`;
   `test_extra_counterterm_takes_the_born_identical_factor`).
8. **GPU reals.** `nlo_real.mk` builds the Born directories
   (`NLO_BORN_DIRS`) with `NLO_BORN_BUILD_BACKEND`: `NLO_BORN_BACKEND`, or
   `auto` when that is cuda or hip. The run interface
   (`resolve_nlo_born_backend`) and the FKS standalone launcher write
   `NLO_BORN_RUNTIME_BACKEND` to make_opts. On a CPU it is the real
   backend; with cuda or hip reals it is the best SIMD detected on the
   first Born library. It becomes the loader's `mmb_default_backend`.
   The build stamp (`.nlo_real_<real>_born<born>_…stamp`) and
   `nlo_real_build_identity.h` include `NLO_BORN_BACKEND`. A new Born
   backend therefore rebuilds the Born libraries of every P directory,
   and so does a return to an earlier one
   (`test_born_backend_change_rebuilds_born_libraries`; review fix). The
   P directories without reals (`_write_nlo_born_build`) got the identity
   header too.
9. **Bridge fix (reals, found here).** Some mixed-order reals have a
   library that refuses diagram weights together with `UMAMI_IN_G_EW`. For
   those, `nlo_real_bridge.cc` (853861c6dc) ran the retry at unit G, so the
   diagram weights were those at G = 1 and gave the QCD diagrams the wrong
   share of the multi-channel. The retry now runs at the physical G
   (`test_bridge_mixed_order_diagram_weights_use_physical_g`). The
   extra-counterterm process found it: before the fix, its FO channel G6
   gave 277 against Fortran's 58990.
10. **FKS standalone** (`output standalone_fortran --fks
    --me_exporter=mg7`, with or without `--limits`): `check_fks` calls the
    facades. For DY with `--limits`, the Born of each P directory agrees
    with the Fortran output to 3e-16, and the soft/collinear limit tests
    pass (16 checks per P directory). *Review fix:* without `--limits`,
    `trim_born_dir` used to cut an mg7 P directory down to the Fortran
    Born. It removed `born_support.json` before `born_support.finalize`,
    so the output kept and evaluated `born.f`, and wrote its MadMatrix
    libraries for nothing. An mg7 P directory now drops only its virtuals,
    as with `--limits` (`write_born_dirs`). A Fortran output is still
    trimmed. For DY without `--limits`, the MadMatrix Born of each P
    directory now agrees with the Fortran Born to 7e-16.
11. **Unit G or the physical G (review fix).** The Born, extra-counterterm
    and real libraries are evaluated at unit G and rescaled by g^QCD. That
    holds only when each squared order is g^QCD times its value at unit G.
    heft's Higgs-gluon couplings are G² with order HIG, not QCD. For
    `d d~ > h g QCD^2<=2 HIG^2<=2 QED^2<=0 HIW^2<=0 [real=QCD]`, the mg7
    Born was 1.1594e-4 against Fortran's 2.5493e-4, short by g⁴.
    `born_support.scales_as_qcd` proves the scaling from the UFO
    expressions (`couplings_scaling_as_qcd`, from
    `helicity_coupling_degrees`). It requires every coupling used to be
    g^QCD, with QCD the order of every interaction that carries it. It
    also requires no form factor, no custom propagator, and no mass or
    width that depends on alpha_s. A matrix element that fails the proof
    is not refused. It takes the physical G, as a running one does:
    - the `physical_g` entry of its manifest;
    - for a Born or an extra counterterm: g in the loader's cache key,
      rescaled by e^QED only, not recorded by the FO prefetch;
    - for a real: `MG7NLORealConfig::physical_g` in the bridge.

    A failed proof therefore costs only the prefetch, never a wrong value
    or a refusal. sm is proven entirely; loop_sm fails only on UV
    counterterm couplings, which no tree matrix element uses. For the heft
    process, the Born and the five reals take the physical G. The FKS
    standalone Born is then 2.5493402141759270e-4 in both outputs, and the
    limit tests pass (28 checks). An FO run at `vector_size=1` (2000
    points, one iteration) gives 11.08 pb in both outputs. Its three
    channels agree to 6.0e-9, the level of DY and tt̄. Tests: `test_couplings_scaling_as_qcd`,
    `test_physical_g_provider`, `TestPhysicalG` (the heft output, skipped
    when heft is not installed locally).

**Comparing FO channels: run at `vector_size=1`.** At `vector_size` 16 the
FO cohorts draw their random numbers in a different order from the Fortran
MINT, which runs one point at a time. The channel results then differ within
their errors (this is the case on HEAD as well). With `vector_size=1`,
`NITERS_FO_GRID=1` and `NITERS_FO=1`, mg7 and Fortran visit the same points,
and a channel agrees to the digits printed unless its integrand differs.

**The Fortran Born's channel weights depend on its helicity filter.**
Take a sector whose FKS leg ij is a quark (`IJ_VALUES`). The Fortran SBORN
pairs each helicity with leg ij's flip, so a helicity that `GOODHEL` drops is
missing from AMP2 even when its diagrams are not zero. For `g u > w+ d`, the
helicity (g−, u−, W0, d−) has two diagrams of |amp|² = 1.0167 each, and they
cancel exactly (sum 5.7e-33). At that Born point the channel weight of
`include_multichannel_enhance_buffered` in sector 2 is:
- Fortran in the run: 0.1387/(0.1387+5.829) = 0.0232;
- mg7, and the standalone Born of both outputs: 1.1554/8.0011 = 0.1444.

Both are partitions of unity, so the integral is unchanged; only the
per-channel split and variance differ. mg7's weights depend on neither the
filter nor the sector. Channel G1 is compatible (mg7 19457 ± 2192, Fortran
18831 ± 1811), and G2–G9 agree to about 1e-12.

**Pointwise checks** (the dumps call the facades of both outputs at the
same points; the reals are compared by replaying the ME journal):

| Check | Worst relative difference |
|---|---|
| DY, running DY, SMEFT 4f tt̄ (running): born, cnt, amp, hel, flow, links | 3.2e-15 |
| Running and SMEFT: channel fractions | 4.3e-16 |
| `g u > w+ d [real=QCD QED]`: born / cnt / xcnt, xsplit | 8e-16 / 2.3e-14 / 1.5e-13 |
| same: colour and charge links (4680 keys), channel fractions | 8e-16, 3.4e-16 |
| same: reals, journal G5 (1263 requests) | 3.7e-13 |
| same: reals, journal G1 (1663 requests, `--quad`) | 70 above 1e-12 (max 3.45e-9), all explained: 55 conditioning, 15 fortran-off |

**Cross sections**, mg7 output against a `--me_exporter=fortran` output.
The Fortran references were made from a copy of this tree with PR #690
applied, since the grouped W+j reference needs that fix. Settings: pdlabel
nn23nlo, seed 4242, `vector_size=1`. FO: 2000 points, `NITERS_FO_GRID=1`,
`NITERS_FO=1`. MC@NLO: 1000 events, no shower. "Grouped" means
`nlo_flavor_grouping True`. The totals are as printed (four digits); the
channel columns give the worst relative difference of a channel result.

| Process | FO total (pb) | MC@NLO total (pb) | worst FO channel | worst MC@NLO channel (pull) |
|---|---|---|---|---|
| DY `p p > e+ e- [QCD]`, grouped | 2.132e3 both | 2.081e3 both | 1.7e-10 | 7.1e-7 (0.00) |
| DY, physical | 2.126e3 both | 2.097e3 both | 5.1e-9 | 2.6e-5 (0.00) |
| tt̄ `p p > t t~ [QCD]`, grouped | 6.915e2 both | 6.836e2 both | 3.6e-8 | 2.1e-5 (0.00) |
| tt̄, physical | 7.030e2 both | 6.836e2 both | 1.4e-9 | 9.9e-7 (0.00) |
| W+j `p p > e+ ve j [QCD]`, grouped | 6.910e3 both | 5.780e3 both | 1.1e-6 | 5.5e-4 (0.02) |
| W+j, physical | 4.283e3 both | 5.729e3 both | 6.1e-7 | 4.4e-4 (0.01) |
| tt̄j `p p > t t~ j [QCD]`, grouped | 8.559e2 / 8.561e2 | 7.098e2 both | 3.7e-4 (0.00) | 6.8e-4 (0.02) |
| tt̄j, physical | 6.406e2 / 6.404e2 | 7.121e2 both | 3.4e-4 (0.00) | 1.7e-3 (0.12) |

Every difference was traced to the reals' rounding:
- **FO, tt̄j.** The only FO channel off by more than 2e-6 is `P0_gg_ttxg`
  G2, in both outputs. In the grouped output its difference comes from one
  point (point 1354 of 2000). There every contribution agrees to 1e-15
  except the real of sector 5 (3.9e-7). The real and its counterterms
  cancel to 1e-6 of their size, so the point changes from 55.7 to 41.4.
  The quad replay classes that real (request #1130, |M|² = 4.7e8) as
  fortran-off: Fortran is 3.9e-7 from the quad value, mg7 1e-12.
- **MC@NLO.** Iteration 1 of the grid setup agrees point by point:
  - DY: the helicity picks of the virtual are equal, and the per-helicity
    Born weights agree to 2e-14;
  - W+j: the channel weights agree to 1e-12 on all 29757 calls, and over
    the iteration Σ|Δf| / Σ|f| = 3.9e-9;
  - in both, every real-ME difference above 1e-12 is explained by the
    quad replay (DY: 3921 of 58884; W+j: 685 of 10082).

  Grid adaptation then carries these rounding-level differences into the
  later iterations. A rerun of the Fortran output reproduces it bit for
  bit. The largest pull is in tt̄j physical: `P0_uxu_ttxg` GF1, a
  0.045 pb channel, has a pull of 0.12. Its grid setup (res_0) agrees to
  5e-6, and iteration 1 of the integration step agrees to four digits.
  The difference grows only in the later iterations.

**G7** on the eight mg7 outputs of the cross-section table: no file of
kind real, born, born_colour, extra_cnt or ew_sudakov. The only ME edges an
executable reaches are the virtual's (Phase 3d). Outside the Born glue
itself, the Born glue calls only the model state (`born_support.f` →
`mc_born_model_revision`, a support kind).

**IOTests** (CI groups `IOtest_fks`, the EW Sudakov pair,
`testIO_Loop_sqso_uux_ddx` and `testIO_UnitProcOutputIOTests`; read-only, in
verbose mode so that every differing file is listed). The Born part adds no
drift:
- HEAD (`72cc5b4ebe`) and this tree list the same 484 differing golden
  checks in the six FKS and two EW Sudakov IOTests, which already fail on
  HEAD;
- the two others pass in both.

A grouped W+j `--me_exporter=fortran` output made from HEAD and from this
tree differs only in `makefile_fks_dir` (the `BORN_OBJECTS` block) and in
`Source/BornSupport/makefile` (`NLO_BORN_RUNTIME_BACKEND`). Its loop HELAS
files also differ in the order of their declarations, which changes from one
generation to the next.

## Decisions

Agreed with the user on 2026-12-22 ("Agree, build it"), on the questions
this note asked:

1. **K4 inputs**: the C++ RGE in MadMatrix, with g at the extra scale as
   the per-lane input; `MU_R`-keyed tree couplings and the x3 form are
   refused at output until a model needs them. Not chosen: a per-lane μ_R
   input now, or Fortran evolving the coefficients and passing them per
   lane.
2. **UMAMI 1.6**: one 1.5 → 1.6 bump shared with 3c. It is a draft, not
   released, until both have landed: 3c adds the Born metadata and outputs,
   3e the extra-scale input. Its key numbers are not final. They follow
   the provisional keys of `origin/madspace-fks`, which keep their names,
   numbers and shapes (the user's rule of 2026-12-23): the Born returns
   their `UMAMI_OUT_COLOR_CORRELATED` (15) and `UMAMI_OUT_COLOR_FLOW_WEIGHTS`
   (22), and 3c's and 3e's other keys come after theirs, the extra-scale
   input at 21 (`dev/notes/nlo_madmatrix_born_phase3c.md`, item 1). The
   author of #512 must still agree before 1.6 is released.
3. **`--me_exporter=fortran` at NLO** now; `auto` is the `nlo_real_backend`
   default of mg7 outputs until Phase 5; `fortran` is refused for them.
4. **GPU and several amplitude orders**: cuda and hip are refused at launch.
5. **Diagram weights of FO real channels**: the bridge omits `G_EW` when e
   is the library's reference, bit for bit, and stops otherwise. Built
   with a 10⁻¹⁴ relative tolerance instead (item 2, "Diagram weights").
6. **Test model**: a small running UFO without four-fermion vertices in
   `tests/input_files`.
7. **Scope**: the EW Sudakov wrapper without the Born call for processes
   without EW Sudakov, and FKS standalone outputs with `--me_exporter=mg7`
   following the same rules, are in.
8. **Boundary of G7**: G7 is the output and its run executables. On an mg7
   output, NLO reweighting and the Fortran modes of MadSpin are refused with
   a pointer to `--me_exporter=fortran`; MadSpin's scale-dependent case
   follows decision 1. Widths computed at launch are exempt as auxiliary
   computations. Porting NLO reweighting to MadMatrix is a follow-up. The
   archive and the Utilities leftovers follow the removal.

## Findings while building

- **`launch <mg7 NLO output>` took the output for a C++ standalone one.**
  An mg7 NLO output has a `src/` directory, which `find_output_type`
  (`madgraph_interface.py`) tested before the aMC@NLO markers. The aMC@NLO
  test now comes first.
- **The Fortran running is computed in single precision in places**
  (`export_v4.py`, writer of `C_RUNNING_k`): the matrix entries are written
  with `%e`, seven significant digits, as default-REAL literals, and
  `beta0 = 11. - 2./3.*maxjetflavor` is single precision. The matrix
  entries then carry relative errors of a few 10⁻⁷, and so does the
  evolution C(μ′) − C(Q), far above the 10⁻¹² of the comparison with
  MadMatrix. Item 1 fixes the writer; IOTest goldens that hold this code
  drift (reported, not regenerated).
- **The x3 form of the running writer cannot work**: it reads
  `data['mat3']`, which nothing sets (a KeyError for a model that uses it).
  No local model does; item 1 refuses it for mg7 outputs.
- **`GAL(1) = 1d0`** in a model with neither `aEWM1` nor `Gf` (item 2,
  "Diagram weights").
- **The journal replaces the MC oracle** (`MG7_MC_REAL_ORACLE_PERIOD`,
  `MG7_MC_REAL_ORACLE_RECORD_ONLY`, `mc_native_oracle`): it covers FO as
  well, and compares against an independent Fortran output instead of the
  Fortran real of the same output, which item 2b removes.
- **The FKS driver hands the reals strongly boosted momenta.** In the FO
  journals of grouped DY, 280 of 2866 real requests have an energy above
  6.5 TeV, up to 10⁶ GeV at √ŝ ≤ 10 TeV, and in none is p₁ᶻ + p₂ᶻ = 0.
  Requests with a boost γ > 10 differ between mg7 and Fortran by more than
  10⁻¹² in 71 % of the cases (128 of 180), against 4 % otherwise, worst
  9.5·10⁻⁸; quadruple precision shows both evaluators losing the digits
  (conditioning). Both outputs evaluate the same momenta
  (`smatrix_real_amp_frame` boosts to the `me_frame` and calls
  `smatrix_real`, for either exporter), so this costs both the same; a
  Lorentz-invariant real evaluated in its own partonic c.m. would keep the
  digits. Not changed here.
- **A constant mg7/Fortran ratio at degenerate points.** At the 22 most
  extreme points of the `test_soft_col_limits` journals, where the binary64
  momenta are inconsistent at 15 % to 260 % of the smallest invariant,
  mg7/Fortran is 0.858767019512 at every point while the quadruple
  precision value differs from both by 10 % to 55 %. Some formula differs
  between the two evaluators where the input carries no information; it was
  not identified, and it has no consequence at points that carry none.
- **The NLO run-card default scales are 91.118**, not m_Z = 91.188:
  `mur_ref_fixed`, `muf_ref_fixed`, `mue_ref_fixed` and the `mz` shortcut
  (`banner.py`, RunCardNLO; the LO card has 91.188). With the running test
  model, whose block scale is 91.188, the default fixed extra scale evolves
  cZe a little; the tests set `mue_ref_fixed` explicitly. Not changed here.
- **The extra-scale input became optional.** As first built it was
  required by every running library. That stopped LO mg7, `check_sa`,
  MadtRex, GPU and the MadSpin densities, which ran at the card values
  before; and in the NLO output it made `test_soft_col_limits` (`compile
  FO`, FKS `--limits`), which sets no extra scale, pass g₀ in its place,
  which gives the card values only when all running blocks share one scale.
  Optional, the library does what the Fortran does where nothing sets the
  scale.
- **A flavoured coupling with one running member** broke the build of a
  grouped output (`idcoup_GC_21` does not exist) or, depending on which
  member came first, froze the running one at its card value. See "As
  built", grouping.
- **The Fortran running writer was broken for G, G² and expression terms**
  of running.py, and dropped an M₁ that is non-zero only off the diagonal.
  No local model has them; fixed with item 1, checked against a 50-digit
  reference on a made-up model.
- **The replay compared orders the run drops.** The libraries compute the
  squared orders above `NLO_ORDERS` too (NP⁴ in an NP²≤2 process); the
  driver drops them and the Fortran reals do not compute them. The replay
  now compares the components within the `NLO_ORDERS` of the reference.
- **Two replay bugs, found by the item 1 replays.** (1) The Fortran
  `C_RUNNING_<k>` read g0 at their first call. With `ge = 0` the replay's
  `ALPHAS` gave the request's G at every scale, so a replay whose first
  request had no extra scale (the `test_soft_col_limits` journals sort
  first) evolved every later request from that G: the toy DY replay showed
  all 2936 evolved requests off by 10⁻⁷ to 2·10⁻⁶. (2) The replay compiled
  the card as written, while an NLO run compiles it with the widths of the
  coloured Born particles set to zero (`treatcards`); MadMatrix drops them
  too (`zerowidth_external`). Every `t t~` reference was wrong: SM
  `p p > t t~ [QCD]` showed the q q~ and g g gluon-emission reals off by
  factors 3 to 10 at the soft points of `test_soft_col_limits`, while mg7
  passes its own soft and collinear tests. Both fixed (point 4 and 5 of
  item 3).
- **The mg7 reals read the card as written** (`Cards/param_card.dat`, the
  bridge's `auto`), not the card the Fortran compiles (`param_card.inc`,
  after `treatcards`). The difference is harmless where MadMatrix's own
  rule makes the same change (the widths of coloured Born particles), but
  not elsewhere: the EW Sudakov approximation zeroes every width, and
  `launch -x` keeps a compiled card that the user may have edited since.
  Fixed later (2026-12-23, `dev/notes/nlo_madmatrix_ewsudakov_phase3f.md`,
  section 7): `treatcards` writes the card it compiles to
  `Source/param_card_compiled.dat`, and the libraries read that one.
- **A review of item 1** (independent reader, 2026-12-22) found no bug on
  the validated paths, and these:
  - *`output mg7` (LO) of a running model was refused* for running.py terms
    that MadMatrix does not evolve (several param-card scales, other
    forms), although an mg7 output never evolves them: the model library
    built its running blocks unconditionally. Fixed: the exporter says
    whether its libraries evolve (`evolves_running`: no for `mg7`, yes for
    the NLO reals and `standalone`), and only those build running blocks
    (`test_model_library_without_evolution`).
  - *Two running.py terms on one matrix entry* kept only the last;
    the Fortran writer asserts. Now refused (`running_blocks`).
  - *G² terms got the prefactor of aS terms* (4π), in the Fortran writer
    (`export_v4.py`, since 2020, also in MG5aMC 3.8.x) and in MadMatrix,
    which follows it. With the convention of `running.py` (UFO 2.0,
    arXiv:2304.09883, eq. 13: dC_i/d ln μ = value × the product of the other
    `run_objects`), G·G = 4π aS: M₂ multiplies r₂, of ln μ derivative
    g²/(16π²), so a G² term needs 16π² and an aS term 4π. `[X, Y, G, G]`
    with value v/(4π) and `[X, Y, aS]` with value v describe one RGE and
    evolved differently (an anomalous dimension 4π too weak for the G²
    form). No local model has a G² term, and mg7 and Fortran agreed, so the
    comparisons could not see it. Fixed in both (16π²): on main in PR #689
    (`write_one_running_block`; `get_scales`, dead, removed;
    `RunningMatrixPrefactorTest`), here as well in `running_blocks`
    (`test_forms`, `test_running_block_forms`). On main no G term reaches
    the writer: `get_running_blocks` fails on G, which has no block.
  - *expm(M₁r₁ + M₂r₂) is exact only if M₁ and M₂ commute*; a model mixing
    G terms with aS or G² terms that do not commute is evolved
    approximately, by Fortran and MadMatrix alike. Not changed.
  - *Event dependence is wider than needed in non-evolving libraries*: a
    coupling that depends on a running.py parameter but not on α_s is
    computed per event in an `mg7` output too (at the card value), and a
    mass or width that depends on one would not compile there. Item 1
    unified the classification on `depends_on_scale`, which the Fortran
    already used, for the converter, the process writer and the HELAS call
    writer; before, they disagreed for flavoured couplings. Restricting it
    to α_s where nothing evolves means threading `evolves_running` through
    the flavoured-coupling helpers too (follow-up; no local model has such
    a mass).
- **Merge with 3c.** Both change the three UMAMI headers (1.6 draft) and
  `backend/{cpu,simd}/umami.cc`; 3c's hunk near the
  `computeDependentCouplings` call of `umami.cc` and item 1's per-lane
  running inputs touch the same lines, a small conflict.

Shared files with 3c: items 1 and 2 change `evaluate_real` and the
initialisation of `nlo_real_bridge.cc`, and the real-path functions of
`madmatrix/output.py` (`_write_fortran_routing`, the real manifest,
`scale_dependence`). 3c changes the Born side of both files. A new
interface 3c's Born exporter must follow: `ProcessExporterMadMatrix`
subclasses declare `evolves_running` (whether their libraries take the
extra scale), which `convert_model` hands to the model library. The
output's model library is the reals' (evolving); a Born process library
linked to it without evolving runs at the card values (the input is
optional), whereas the Fortran Born evolves its running couplings per
event, so the MadMatrix Born must evolve as well (K4 holds for it too). 2b also rewrote
`_write_fortran_routing`'s chooser (`_write_real_chooser`).

## Follow-ups (found, not done here)

Of Phase 3e:
- *Make `--me_exporter=mg7` the NLO default* (Phase 5), with the measured
  default backend and `vector_size`.
- *Port NLO reweighting to MadMatrix* (decision 8), and carry μ_R and μ′ in
  the LHE file so that MadSpin can follow `mue_over_ref ≠ 1`.
- *The bridge reads the card as written*, not the card the Fortran compiles
  ("Findings while building"): done on 2026-12-24 (`ab80e8459e`, `9238d2536c`).
- *`nlo_real_amplitudes_oracle.json` after K13* (6 merged rows in grouped
  `P0_QQx_ttx`, 24 in the oracle): done on 2026-12-24 by rebinding the
  records in `test_nlo_real_offload_contract.py`; the file is unchanged.
- *Re-record the MC trace fixtures* of `tests/input_files/nlo_mc_batch_reference`
  from `--me_exporter=fortran` outputs: they hold `fortran` provider and
  `CANCEL` lines, which the checker now refuses; the trace callbacks also
  lack the extra scale.
- *Dead code that 2b leaves.* HELAS routines and couplings used only by the
  reals stay in `Source/DHELAS` and the model; the `$(wildcard matrix_*.f)`
  of `makefile_fks_dir` outside the marked blocks; the
  `real_me_chooser.o: mc_batch_trace.o` dependency; the `g_extra` packing
  of the batch wrapper runs for outputs without running parameters (a copy
  per active lane).
- *MadMatrix computes squared orders the run drops* (NP⁴ in an NP²≤2
  process), and its multichannel numerator should sum all amplitudes.
- *No META key describes a library's running blocks* (UMAMI 1.6 draft).
- *madspace passes no extra scale to LO running libraries*, and MadtRex,
  check_sa and the GPU backends run them at card values.
- *A madspace rebuild is needed after the `umami.h` change.*
- *Boosted FKS frame*: the reals are evaluated at momenta boosted up to
  γ ≫ 10, which costs digits in both evaluators ("Findings while
  building").
- *The constant mg7/Fortran ratio at degenerate points* is unidentified.

Of the Born part:
- *Move EW Sudakov to MadMatrix* (Phase 3f, decided by the user on
  2026-12-23; done on 2026-12-24 for physical flavours,
  `dev/notes/nlo_madmatrix_ewsudakov_phase3f.md`, except the standalone): the single-helicity Born, the Goldstone Borns, the
  SU(2)-partner interferences at reshuffled momenta, and the parameter
  derivatives (`umami_set_parameter` on a dedicated instance). Until then an
  NLO output with `--ewsudakov` needs `--me_exporter=fortran`. The refusal
  is one reason, `'EW Sudakov'` in `nlo_born_fortran_reason`
  (`madmatrix/output.py`), raised by `nlo_born_library`. The EW Sudakov
  standalone (`output ewsudakovsa --me_exporter=mg7`) is not refused: it
  silently keeps its Fortran Born, as
  `test_nlo_mg7_no_fortran_reals.test_ewsudakovsa_loonly` (853861c6dc)
  checks. Phase 3f has to settle it too.
- *A scale-aware FO prefetch for running Borns*: record g and g′ with the
  request, so that a running Born is evaluated in the batch.
- *Dead code*: `amplitudes_vec` and the `sborn_*_amp*_frame` stubs, which
  nothing calls in an mg7 output.
- *MC@NLO Born waves* (3c "6. MC@NLO"): an MC@NLO Born is still evaluated
  alone, at width 1.
- *FO cohorts vs MINT's draw order*: at `vector_size` > 1 a channel visits
  other points than the Fortran one does, so channels can only be compared
  at V=1.
- *The Fortran Born's AMP2 leaves out filtered helicities in quark-ij
  sectors* (As built). This is a convention of the reference, not an error;
  it matters only if someone compares channels with Fortran.
- *PR #690* (Fortran helicity filter learning from zero-momentum points)
  is needed by the grouped W+j Fortran reference. Merged into the NLO
  grouping branch on 2026-12-23.

Pre-existing, met on the way:
- G² terms of running.py got the prefactor of aS terms (item 1 review;
  fixed, PR #689 on main and here).
- `UPDATE_AS_PARAM` computes the internal parameters before `C_RUNNING_k`
  (they use the previous event's values), and `UPDATE_AS_PARAM_VEC`
  includes `intparam_definition.inc` before setting `MDL_MUPRIME`.
- The MadLoop standalone `check_sa.f` of a running model sets no extra
  scale: `UPDATE_AS_PARAM` calls `ALPHAS(0)` and stops.
- The `%e` literals of the Fortran expression writer (fixed for the running
  blocks only), and the x3 KeyError of the running writer.
- The MadMatrix call writer raises PANIC when running.py evolves only some
  couplings of one vertex.
- `get_running` merges otherwise unrelated parameters through G.
- `MadGraphCmd.get_rge_parameters_used` is empty at NLO.
- `output madevent --me_exporter=fortran` (LO) raises an AttributeError.
- The NLO run-card default scales are 91.118.
- The low-memory priming (`madmatrix/output.py`
  `prime_nlo_tree_dependencies`) builds each real's process text with the
  exporter's default path, the working directory, so an NLO mg7 output
  made with `low_mem_multicore_nlo_generation` writes a stray
  `EvaluateDiagrams.inc` where MadGraph was started (the libraries
  themselves are complete).
- A `misc.sprint` debug leftover in `export_fks.write_born_fks`.
- MadSpin: an `InvalidCmd` raised lazily in forked workers, the one-loop
  α_s of cteq6l1, and `DensityInterface.__del__`.

## Questions

Open decisions for the user:

1. **When the madspin card is checked.** A card setting that needs Fortran
   matrix elements is refused when MadSpin starts, after the NLO events
   exist. The events are kept, and `decay_events` runs again once the card
   is fixed; the switch values and `set spinmode` are refused up front. A
   full check before the run would need MadSpin to judge a card without
   the run's banner, for example in a subprocess as
   `gridpack_madspin.check_madspin` does. Proposed: keep the check at
   MadSpin's start.
2. **Spinmode PA on mg7 outputs.** PA zeroes the widths of the decayed
   particles in the density matrix elements (`auto_zero_width_PA`, on by
   default), which only the Fortran output writes, so PA is refused on an
   mg7 output unless the card sets `auto_zero_width_PA False` (which keeps
   the widths). Proposed: keep the refusal now, and give MadMatrix's density
   output zero-width propagators for the decayed particles before Phase 5
   makes mg7 the default. Not proposed: defaulting `auto_zero_width_PA` to
   False on mg7 outputs, which would change what PA computes.
