# Phase 3d: the MadLoop virtual numerator in MadMatrix (step 0, design, steps 1 to 4)

Dec 22–24, 2026 · branch `claude/nlo-phase3d-virtual-numerator-7120fd`, based on `c15f9b2768`
(`claude/nlo-flavour-madmatrix-reactivation-5757c9`). Plan section: "Phase 3d: virtual numerator in
MadMatrix" of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`.

Goal set by the user on 2026-12-22: `output --me_exporter=mg7` becomes the NLO default, with flavour
grouping on, and an mg7 output uses no generated Fortran matrix-element code. The FKS driver and MINT stay
Fortran, and external reduction libraries written in Fortran (COLLIER, CutTools) may too.

Scope set by the user for this phase (2026-12-22): first a C++ port of what MadLoop does today, the
same numerator algorithm with event-level SIMD and GPU support; pyAmpliCol support comes after.

Decided by the user on 2026-12-22, after the step-0 report: the rotation tests stay refused (piece 4);
they are not ported with the driver in step 4.

Decided by the user on 2026-12-22, before step 2: the C++ numerator computes one helicity per call, the
same in every SIMD lane, as MadLoop does.

Status on 2026-12-23: steps 1 to 3 are done ("Steps 1 and 2: results", "Step 3: results"), with the
changes that the parent's review of step 3 asked for ("The parent's review of step 3"). The C++
numerator matches MadLoop for t t~ j and e⁺e⁻jj, grouped and ungrouped, for grouped e⁺e⁻j and W⁺j with
every flavour row, and for a polarised W. It matches the coefficients per loop group to MadLoop's own
double-precision accuracy, and the finite part and poles per point to 1e-9 or MadLoop's own accuracy
estimate where larger. At the default threshold no point went to the rescue. With the threshold lowered
to 1e-13, three points of 100 changed their verdict, each within 10 % of the threshold. EW and mixed
loops, the complex-mass scheme and HEFT (rank N + 1) pass too. The SIMD backends, with a flavour row per
lane, give the same results, and the harness fails on any NaN or infinity among the numbers it compares.
Built in double-double, the numerator matches MadLoop's quadruple-precision coefficients to 1e-28 of each
group, and its counterterm sums to 3.4e-30 of the largest. In grouped virtuals this needs two roundings
of MadLoop's rescue to be reproduced or removed. In HEFT it needs the rational constants of an R2 vertex,
which the ALOHA writer rounds to double, written exactly (plan change 16). On manneback the SIMD
numerator is 9 to 13 times faster than MadLoop's in double, and the dd one 11 to 18 times faster than
MadLoop's quadruple precision, once built without CompleXDW's forced inlining (with it, GCC takes over an
hour per kernel). Step 4 (the C++ driver) waits for Phase 3c.

Status on 2026-12-25: step 4 is built, validated and committed (2c477ba9a7, "Step 4: results"). The C++
virtual covers MadLoop's call, its check phase and its rescue, the rescue as a second library built in
double-double. It matches MadLoop with the five reduction libraries that it ports, CutTools, Ninja,
COLLIER, NinjaRS and TIRust (D2 drops IREGI, Golem95 and Samurai), in double and in quadruple precision:
- the same return codes, except on points whose accuracy is within a factor 10 of the threshold, and
  at three points at scale (below);
- the answers within criterion (b), except at one point at scale (below). In the forced rescues of
  ungrouped virtuals they are equal to the bit, except at one point of six with CutTools on
  g g > t t~ g (1.2e-15 of the sizes, not explained);
- the filter files equal byte for byte.
At scale on manneback (seven processes, up to 100 000 points per case, NinjaRS or TIRust first; "At
scale, and the timing"):
- every case passes (P4 once a race on the output's card in the harness was fixed), except at four
  points: three miss (c), and one misses (b) by 1.4 %. At each, the two codes' NinjaRS estimates differ
  by a factor 11 to 94. The three pass (c) if "an accuracy estimate" covers every estimate along each
  code's path, the C++'s NinjaRS estimate before it moved on included; the fourth passes (b) if it reads
  the larger of the two codes' estimates. **The user accepted both readings on 2026-12-25, so every
  case passes.**
- With the helicities drawn among those that MadLoop's filter keeps, as in production, the C++ call is
  1.33 to 2.88 times faster than MadLoop's with SIMD (4 lanes), and 1.33 to 2.44 times without. The
  numerator is 3 to 11 % of the C++'s time; the rest is the reduction, which both codes call alike.
- The two codes' NinjaRS accuracy estimates are exchangeable, and their compensated retries balance.
- A build of the C++ gives the same results from one run to the next. A new generation of a grouped
  output can change their last bits, because MadMatrix's ALOHA writer orders some coupling loads by a
  set's iteration order (a fix of its own, proposed).

## Summary: findings and the decisions asked

Findings of step 0 (details in the sections below):

- With one helicity per point, as in production, the numerator is 21 % of a virtual call in t t~ j and
  34 % (ungrouped) to 45 % (grouped) in e⁺e⁻jj; the reduction and its loop-direction test are the rest. A
  port alone makes a call at most 1.27 times faster in t t~ j and 1.5 to 1.8 times in e⁺e⁻jj, and saves
  at most 6 % (t t~ j) and 2.7 % (grouped e⁺e⁻jj) of a production run with the virtual trick. The phase
  is needed for the no-Fortran goal, not for speed.
- Within the loop coefficients the polynomial updates take 80–90 % of the time, so the kernel to get
  right is the updater.
- Today's grouped Fortran writer adds about half of the numerator work of the grouped four-quark
  classes, and its grouped virtuals lose terminal updaters (the double-precision ones in the 4 grouped
  four-quark virtuals, the quadruple-precision ones in 17 of the 18 grouped virtuals profiled). That is
  a fix on the grouping branch, not part of 3d (change 8).
- The quadruple-precision rescue ran once in 3.1 M production calls. Forced on every point it costs 38
  to 78 times a normal call, and its numerator is a sixth to a third of that.

Decisions asked:

1. A C++ port of MadLoop's loop-group algorithm (the same vertices, monomial order, loop groups and
   reductions), vectorised over events for SIMD and GPU; pyAmpliCol's families come later.
2. D1: unstable points are rescued by a second library, the same generated C++ built in double-double
   (`FPTYPE=dd`), with today's quadruple-precision reduction libraries, built in 3d. The rescued values
   can differ from MadLoop's in accuracy; which points are rescued changes only near the threshold.
3. D2: the reduction is called from a generic C++ driver through fixed shims. IREGI, Golem95 and Samurai
   are not available, a momentum-conservation failure marks the lane unstable instead of stopping the
   run, and the rotation tests are refused.
4. D3: one COLLIER cache set per process and flavour row, and one lane is one COLLIER event; the pole
   caches are not ported.
5. New UMAMI keys (a μ_R input, a "sum" helicity, ε-power outputs, the accuracy and return code, debug
   coefficients, order metadata), agreed with Phase 3c: they change a shared interface (piece 5).
6. The validation definitions and processes ("Validation").
7. The refusals: loop-induced outputs when the output is written (the plan's process P9 then has no
   mg7 output), and the rotation tests when the run starts (decided by the user on 2026-12-22). IREGI,
   Golem95 and Samurai are not ported: a `MLReductionLib` that lists them loses them with a warning, and
   the run stops only if no library is left, as in MadLoop.
8. The size, 10–16 weeks for one developer, and the order: before 3c lands, only steps 1 to 3 (the C++
   loop vertices and polynomial kernels, the numerator generation checked against MadLoop in a
   standalone harness, then SIMD and the dd numerator).
9. The plan changes at the end, which the parent session owns.

## What MadLoop does in one call

The NLO output is MadLoop's optimized mode with reduction at the squared-amplitude level (the
`## if(not AmplitudeReduction)` branches of `loop_optimized/loop_matrix_standalone.inc`).

**How the FKS driver calls it** (`Template/NLO/SubProcesses/BinothLHA.f`; the same in fixed order and in
MC@NLO, `driver_mintFO.f:1810-1826`, `driver_mintMC.f:607-619`):

- until a virtual row passes its pole check, each call sums all helicities (`HEL=-1`) and asks MadLoop
  for a precision of `IRPoleCheckThreshold/10` = 1e-6 (`:177-186`, `:528-529`). The check is skipped on
  MadLoop's initialisation points (return code T = 3 or 4, `:349-353`); the run tolerates 5 failed
  checks, counted over all rows, and stops at the sixth unless `force_polecheck` is set (`:517-523`);
- then each call takes one helicity. `PickHelicityMC` (`born_hel_splitorders_fks.inc:213-285`) draws
  independent helicity h with probability Σ_i B_i(h)·goodhel(h) / Σ_h' B_i(h')·goodhel(h'), averaged
  over the squared split orders i with a nonzero Born (B_i(h) from `sborn_hel`); `:257-259` call
  `SLOOPMATRIXHEL_THRES_FLAVOR(p, hel(ihel), virtual_flavor, ...)` and `:260` weights the result by
  `hel_fact = goodhel(ihel)/volh/4`;
- a row with fewer than `NHelForMCoverHels` (default 4) independent helicities is always summed, and so
  are decays (`nincoming=1`) and outputs with several virtual rows but no per-row helicity filter. A
  summed row checks its poles at every point, against 10 × `PrecisionVirtualAtRunTime` = 1e-2 (`:223`,
  `:351-353`, `:388-397`); a failure sends it back to the first mode.

One call of `SLOOPMATRIXHEL_THRES_FLAVOR` runs the body of `SLOOPMATRIX_FLAVOR` once, and a second time
when the first pass made no stability test (H = 1) or returned a negative accuracy: `BinothLHA` forces
`ALWAYS_TEST_STABILITY`, and the second pass runs with `BYPASS_CHECK` (`:3234-3244`). In the runs of Step
0 the second pass never ran: MadLoop's statistics report no "Stability unknown" point and no
initialisation point in any profiled log. With NinjaRS available the body is `SLOOPMATRIX_RETRY_IMPL`
behind a wrapper (`:19-50`). The steps of one pass (line numbers of `loop_matrix_standalone.inc` at
`c15f9b2768`; "numerator" below means every step before the reduction):

| Step | What it does | Where | Kind |
|---|---|---|---|
| Born | `SMATRIXHEL_SPLITORDERS` for the selected helicity, from the user's momenta `P_USER`: the reference Born `ANS(0,*)` | `:983` | tree |
| `IMPROVE_PS_POINT_PRECISION` | masses exactly on shell and exact momentum conservation, computed in `real*16` and rounded back; with the default `ImprovePSPoint=2`, z shifts for the masses, then the energy and x, y of the first initial momentum (`improve_ps.inc:14-51,115-133`) | `:1129` | kinematics |
| Born and CT amplitudes | `helas_calls_ampb_*.f`: external wavefunctions, Born amplitudes `AMP(NBORNAMPS)`, the tree wavefunctions that feed the loops, R2 and UV counterterm amplitudes `AMPL(3,NCTAMPS)` (finite, 1/ε, 1/ε²) | `:1343` | tree HELAS |
| UV-tree counterterms | `helas_calls_uvct_*.f`: UV counterterms on Born topologies, from UVtree-type interactions and the wavefunction renormalisation of the external legs (`loop_diagram_generation.py:1535-1651`); 6 amplitudes for `gg_ttx` in `loop_sm` | `:1353` | tree HELAS |
| CT colour sum | `ANS(K,SO) += 2·HEL_MULT·Re(CF(I,J)·AMPL(K,I)·conj(AMP(J)))` for K = 1..3, per squared order and into `ANS(K,0)` | `:1357-1373` | colour |
| Loop coefficients | `coef_construction_*.f`: per loop diagram, the open-loop recursion. ALOHA loop routines (`FFV1L1P0_3`, `VVV1L2P0_1`, ...) give each vertex as a polynomial in q (rank ≤ 1 in renormalisable models) with spin matrices, in the caller's `COEFS(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)`; `UPDATE_WL_<ra>_<rb>` multiplies it into the loop wavefunction `WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE,n)`; loop wavefunctions shared by several diagrams are built once. `CREATE_LOOP_COEFS` closes the loop (trace over the cut index, `MERGE_WL`), multiplies by `Σ_J CF(color_id,J)·conj(AMP(J))` per Born split order and by `multiplier/symfact`, and adds the result to `LOOPCOEFS(0:LOOPMAXCOEFS-1, squared order, loop group)` (`polynomial.inc:5-92`). That sum is where the diagrams of a group meet; the `coef_merging` slot (`:1501`) is a comment | `:1375`; `polynomial.f` | loop coefficients |
| Reduction | `loop_CT_calls_*.f` inside `DO I_SO`: one call per loop group and squared order, `LOOP_<n>(tree wavefunction indices, masses, rank, I_SO, group)`, skipped unless `GOODAMP(I_SO,group)`. `CHOOSE_LOOPLIB` picks the library. Ninja: `ninja_tensor_evaluate` on the coefficients after q → −q (`CT_interface.inc:750-785`); COLLIER: tensor integrals `TNten_cll` contracted with the coefficients (`TIR_interface.inc:316-333`); CutTools: `CTSXCUT` with the numerator `EVAL_POLY(LOOPCOEFS, −q)`. Each stores `2·Re(result)/(16π²)` in `LOOPRES(3,SO,group)` | `:1573-1585`; `helas_loop_amplitude.inc:93-180` | reduction |
| Stability test | `CTModeRun=-1`: the reduction is redone with `CTMODE=2` from the same coefficients (`goto 300`), and `COMPUTE_ACCURACY` returns the average and the relative spread. The threshold is the precision `BinothLHA` passes, `PrecisionVirtualAtRunTime` = 1e-3 (1e-6 on pole-check calls), which overrides `MLStabThres` | `:1920-1924`, `:2425-2533` | stability |
| Fallbacks | if unstable, the next DP library of `MLReductionLib`, again twice from the same coefficients (card default `6\|7\|1`; `8\|6\|7\|1` when the output finds NinjaRS, `loop_exporters.py:334-347`) | `:2047-2171` | stability |
| QP rescue | then the libraries of `MLReductionLib` with a quadruple-precision mode, in that order, with `CTMODE` 4 and 5. `MP_COMPUTE_LOOP_COEFS`, once per point, rebuilds the Born and CT amplitudes, the CT colour sum and all coefficients in `real*16`, from the momenta put on shell again (D1). With no library stable, the point is flagged (H = 4) | `:730-739`, `:1254-1265`, `:1974-2046` | stability |

What a port must keep from this code:

- **One reduction per helicity sum.** The helicity loop (`:1284-1497`) wraps the Born and CT amplitudes,
  the UV-tree counterterms, the CT colour sum and the coefficients; the reduction comes after it (label
  300, `:1520`). In a sum, `LOOPCOEFS` accumulate every selected helicity weighted by `GOODHEL` (the
  number of helicities equal to H; `HEL_MULT` above, `:1300-1304`), and each group is reduced once. The
  numerator cost grows with the number of helicities, the reduction cost does not.
- **Order of the momenta.** `ANS(0,*)` comes from `P_USER` before `IMPROVE_PS_POINT_PRECISION`; the CT and
  loop parts use the improved point, and the QP rescue does not recompute `ANS(0,*)`.
- **Normalisation in three places.** `LOOPCOEFS` hold conj(Born) × loop polynomials; each reduction
  interface applies `2·Re(…)/(16π²)`; `ANS` is divided by `IDEN`, and a one-helicity call is multiplied
  by `HELAVGFACTOR` (`:1827-1842`), which `BinothLHA`'s `hel_fact` turns back into a helicity average.
- **Colour per amplitude pair.** `CF(I,J) = CF_N(I,J)/|CF_D(I,J)|`, times i when `CF_D < 0`, has one row
  per CT or loop amplitude (85 counterterm and 44 loop amplitudes, 129 rows, in the `gg_ttx` IOTest) and
  one column per Born amplitude (3). No JAMP basis is used in this mode.
- **What the stability test cannot see.** For Ninja, `SWITCH_ORDER` reverses the loop propagators after
  the first and leaves q unchanged; it does nothing for bubbles and tadpoles (`NLOOPLINE ≤ 2`,
  `TIR_interface.inc:355-407`), so both evaluations of those groups are the same. CutTools reverses
  internally. With the default `COLLIERUseInternalStabilityTest`, COLLIER's second evaluation is its
  first one plus its own error estimate (`COLLIER_interface.inc:237-268`).

Monomial order of the coefficients (`polynomial.f`, `COMB_COEF_POS`): index 0 is rank 0; 1–4 are q0…q3;
rank 2 is 5:q0q0, 6:q0q1, 7:q1q1, 8:q0q2, 9:q1q2, 10:q2q2, 11:q0q3, 12:q1q3, 13:q2q3, 14:q3q3; each rank
is ordered by its highest index, then recursively. Rank r has (r+3)(r+2)(r+1)/6 monomials, so
`LOOPMAXCOEFS`, which counts ranks 0 to r, is (r+4)(r+3)(r+2)(r+1)/24
(`q_polynomial.get_number_of_coefs_for_rank`): 35 at rank 3, 70 at rank 4 and 126 at rank 5.

Size of the per-event state: one loop wavefunction is `MAXLWFSIZE² × LOOPMAXCOEFS` complex numbers, 4×4×35
× 16 B = 9.0 kB at rank 3 and 17.9 kB at rank 4. The `gg_ttx` IOTest (`short_ML_SMQCD_optimized/gg_ttx`,
`loop_sm` with a massive b, rank 3) has 93 loop wavefunctions and 28 loop groups; the g g > t t~ profiled
below (`loop_sm-no_b_mass`) has 85 and 26, without the b loops. The IOTest's `WL` array, declared
`WL(4,0:34,4,-1:93)`, is
95 × 8960 B = 851 kB per event in double precision: the 93 loop wavefunctions plus the unit seed (index 0)
and the charge-conjugate seed (index −1). The recursion needs only the live ones: a wavefunction shared by
several diagrams stays live until its last diagram.

## Step 0: where the time goes

**Method.** Timers (`SYSTEM_CLOCK`, `INTEGER*8`, nanoseconds) in a profiling copy of
`loop_matrix_standalone.inc`, not committed, around each step of the table above; the reductions are
timed per library and `CTMODE`. A call's total runs from the MadLoop Born (`:983`) to label 9999
(`:2181`). It leaves out the set-up before the Born, the cache clearing after 9999, the `THRES` wrapper and
`BinothLHA`'s own work (`PickHelicityMC` calls `sborn_hel`): it is the cost of the MadLoop core, not of a
whole virtual point. A pair of clock reads costs about 30 ns (the timed `coef_merging` comment), and a
one-helicity call makes 16 reads. Real fixed-order runs on manneback (AMD EPYC 7452) from `c15f9b2768`
plus the timers: t t~ j and e⁺e⁻jj generated with `nlo_flavor_grouping` off (U) and on (G), t t~ off
only. The Fortran is MadLoop's default build with GCC 13.3: `-O -ffixed-line-length-132`, except
`polynomial.f` (the updaters, `MERGE_WL` and the loop closing `CREATE_LOOP_COEFS`, written by
`write_polynomial_subroutines`, `madgraph/loop/loop_exporters.py:3216-3312`) at `-O3`
(`POLYNOMIAL_OPTIMIZATION` in the V-dir makefile), and no `-march`, so SSE2 only. The ALOHA loop vertices
(`Source/DHELAS`) and `coef_construction_*.f`, the rest of the loop-coefficient work, are at `-O`. Ninja
(with OneLOop inside) and COLLIER are the same prebuilt HEPTools shared libraries in every run; CutTools
is MadGraph's own static `lib/libcts.a`. The runs:

- 13 TeV, `lhaid` 303400, `dynamical_scale_choice` 3, anti-kT R = 0.4, p_T,j > 30 GeV, |η_j| < 4.5; for
  e⁺e⁻jj also p_T,ℓ > 20 GeV, |η_ℓ| < 2.5, m_ℓℓ > 66 GeV; stable top. t t~ and t t~ j use
  `loop_sm-no_b_mass` with 5 flavours in p and j, e⁺e⁻jj the default `loop_sm` with 4 (u, d, s, c);
- `MinVirtualFraction` = 1, so there is no virtual trick: the virtual is evaluated at every phase-space
  point whose Born kinematics pass the cuts (72 % of the points for t t~ j U, 32 % for e⁺e⁻jj U; a grouped
  channel then calls it once per Born flavour configuration). `req_acc_FO` −1 with 400 × 2 grid points and
  800 refine points per channel (MINT rounds them to 384 × 2 and 768 for t t~), `iseed` 42;
- `MadLoopParams.dat` as the output wrote it: `MLReductionLib` = `6|7|1` (Ninja, then COLLIER, then
  CutTools; the output writes `8|6|7|1` when it finds NinjaRS, and found none), `CTModeRun` = −1
  (loop-direction test at every point), `NRotations_DP` = 0. Every first reduction and every
  loop-direction test ran under Ninja's key; the COLLIER reductions after a failed test have their own key
  and are counted in "other" (below the table). A group that Ninja declined would be reduced by the next
  library but timed under Ninja's key (`LOOP_<n>` passes `CHOOSE_LOOPLIB` a local copy of the library
  index, `helas_loop_amplitude.inc:40,82-83,138`); in these processes every group is within Ninja's
  limit (rank ≤ N + 1, with N the number of loop propagators, D2), so none was;
- one helicity per call (MC over helicities), as in production. The first call of each virtual flavour
  row in each MINT step, a helicity sum with the pole check, is counted apart: two per channel in
  g g > t t~ and u~ u > t t~ (every u u~ > t t~ call is a sum, below), in t t~ j and in ungrouped
  e⁺e⁻jj, 4 per channel in the grouped classes with gluons (2 rows) and 20 in the grouped four-quark
  classes (10 rows), 216 calls in grouped e⁺e⁻jj. The summaries hold 184 of these 216, because they
  print the helicity-sum block only after 1, 2, 4, 8, … calls, so the 9th and 10th first calls of a
  four-quark log are in no printed block. The first of them in a job includes a one-off start-up of 14 to 250 ms,
  median 14 to 18 ms per run (`CTSINIT`, `INITNINJA` with two citation-file writes, OneLOop and Ninja's
  integral cache, first touch of the code). MadLoop's own check phase does not occur: `check_poles` writes
  the helicity filters before the run, and `BinothLHA` forbids the double check;
- each channel runs two MINT steps (`log_MINT0.txt`, `log_MINT1.txt`); the channel's `log.txt` is a copy
  of the last one and is not counted. A log's last summary block stops at its last print (calls 1, 2, 4,
  …, 256, then every 50), so the calls after it are not counted: up to 49 per log, and up to 127 in a log
  of fewer than 257 calls. The call counts are therefore lower bounds: the ungrouped e⁺e⁻jj summaries
  hold 34 694 of the 40 930 calls that MadLoop's own statistics count (85 %), the other runs 96–99 %. The
  calls left out are the last ones of each log, of the same kinds, so the shares do not change;
- jobs: g g > t t~ and q q~ > t t~ on 16 of the 128 hardware threads (64 cores) of a node shared with
  other users' jobs (mb-rom002, EL8, 3 channel jobs), so their milliseconds do not compare with the other
  rows; t t~ j U then G in one exclusive job on mb-rom111 (EL10, 8 channel jobs at a time); e⁺e⁻jj U and
  G first in two exclusive jobs on two nodes (below the table), then one after the other in one job on
  mb-rom111 (the two "rerun" rows). A run that forces every point into the quadruple-precision rescue is
  in D1. The
  `perf` profiles that split the loop coefficients into vertices, updates and closings (flat profiles,
  `perf record -e cpu-clock -F 999`, one channel at a time on an otherwise idle mb-rom111) had to be
  redone: the FKS makefile strips `madevent_mintFO` after linking
  (`Template/NLO/SubProcesses/makefile_fks_dir:232`), so the first ones could not name the routines of
  the statically linked MadLoop code. The reruns link an unstripped copy from the same objects.
- scripts: the timers as a patch against `c15f9b2768` (`mlprof_timers.patch`, 83 added lines; the
  profiling tree `…/p3d/tree` holds the patched template), the card setters, `mlprof_sum.py`,
  `firstcall.py`, `fo_share.py`, `perf_cat.py`, `wl_live.py`, `wl_dups.py`, `wl_guards.py` and the job
  scripts (`*.sbatch`) are in `/globalscratch/ucl/cp3/omatt/nlotab/p3d/harness` on manneback (scratch
  space, not backed up), the logs and summaries in `…/p3d/logs`. The job log is in two files,
  `…/p3d/jobs/JOBS.txt` (jobs 12400479 to 12400601) and `…/p3d/JOBS.txt` (from 12401175). None of this
  is in the repository.

Shares of a virtual call (one helicity unless stated; first calls left out):

| Virtual | calls | ms/call | numerator | of which loop coefficients | 1st reduction (Ninja) | loop-direction test | other | unstable, QP |
|---|---|---|---|---|---|---|---|---|
| g g > t t~ (U) | 1 512 | 0.66 | 24 % | 21 % | 39 % | 36 % | 1 % | 0, 0 |
| u~ u > t t~ (U), 1 of 4 helicities | 1 512 | 0.14 | 29 % | 21 % | 38 % | 31 % | 2 % | 0, 0 |
| u u~ > t t~ (U), sum of 3 helicities | 1 510 | 0.20 | 50 % | 43 % | 27 % | 22 % | 2 % | 0, 0 |
| p p > t t~ j (U) | 9 146 | 3.19 | 21 % | 18 % | 40 % | 38 % | 1 % | 0, 0 |
| p p > t t~ j (G) | 8 346 | 3.19 | 21 % | 19 % | 40 % | 38 % | 1 % | 0, 0 |
| g g > t t~ g (in t t~ j, U and G) | 2 174, 1 974 | 8.57 | 21 % | 18 % | 40 % | 39 % | 1 % | 0, 0 |
| q g, q q~ channels of t t~ j (U and G) | 962–1 212 each | 1.50–1.53 | 21–22 % | 19–20 % | 40 % | 38 % | 1 % | 0, 0 |
| p p > e+ e- j j (U) | 34 558 | 3.66 | 34 % | 31 % | 33 % | 32 % | 1 % | 0, 0 |
| four quarks, one flavour (U: u u > u u e+ e-, …) | 740–1 374 each | 2.38–2.91 | 36–38 % | 30–32 % | 31–32 % | 30–31 % | 1 % | 0, 0 |
| four quarks, two flavours (U: u d > u d e+ e-, …) | 256–762 each | 1.30–1.72 | 33–35 % | 29–31 % | 33–34 % | 31–32 % | 1 % | 0, 0 |
| with gluons (U: q q~ > e+ e- g g, q g > q e+ e- g, g g > q q~ e+ e-) | 676–1 268 each | 6.04–6.61 | 31–35 % | 29–32 % | 32–35 % | 31–33 % | 1–3 % | 0, 0 |
| p p > e+ e- j j (G) | 65 486 | 2.58 | 45 % | 40 % | 28 % | 27 % | 1 % | 0, 0 |
| four-quark classes (G) | 11 124–13 324 each | 1.79–1.81 | 53 % | 47 % | 23 % | 22–23 % | 1 % | 0, 0 |
| classes with gluons (G) | 1 496–2 624 each | 5.07–5.38 | 33–36 % | 30–33 % | 32–34 % | 31–33 % | 1–2 % | 0, 0 |
| p p > e+ e- j j (U), rerun | 34 558 | 2.93 | 34 % | 30 % | 33 % | 32 % | 1 % | 0, 0 |
| p p > e+ e- j j (G), rerun | 65 486 | 2.59 | 45 % | 40 % | 28 % | 27 % | 1 % | 0, 0 |

"Unstable, QP" counts the points that no double-precision library could reduce: none, so the cost of the
quadruple-precision rescue is not in these numbers (D1 gives it, from a run that forces it). Ninja
failed the loop-direction test on about 0.05 % of the e⁺e⁻jj virtual calls. In the profiled calls that
is 20 of the 34 558 ungrouped calls, in 11 of the 46 virtuals, all with gluons (0.1–0.3 % of their
points), and 31 of the 65 486 grouped calls, in 9 of the 11 classes; MadLoop's own counts over all calls
are 27 of 40 930 ungrouped calls, in 12 virtuals (one of them u u~ > u u~ e⁺e⁻), and 35 of 66 894
grouped calls, in the same 9 classes. COLLIER then reduced each of them (about 46 ms a point in
g d > d e⁺e⁻ g); that time is in "other", 2.4 % of the time of g d > d e⁺e⁻ g and 1.5 % of the grouped
q g class. No profiled one-helicity t t~ j call failed the test; one grouped g g > t t~ g first call did,
and the t t~ j production run below sent 14 of its 272 492 one-helicity calls (0.005 %) to COLLIER. So
COLLIER runs in production, and D3 applies. The summed u u~ > t t~ row leaves out the first call of each
log by hand (with them the summary gives 0.220 ms and 44 %).

The e⁺e⁻jj rows other than the reruns come from two exclusive jobs on two nodes with the same CPU (EPYC
7452) but not the same system: U on mb-rom008 (EL8, Linux 4.18) with 68 channel jobs, at most 64 at a
time (`nb_core` 64), on 64 cores (128 hardware threads), G on mb-rom111 (EL10, Linux 6.12) with 22. The
rerun of both in one job on mb-rom111, at 22 channel jobs each and with the same points, reproduces the
G run to 0.3 % (2.59 against 2.58 ms per call) and the U shares within a point (numerator 33.6 %, first
reduction 33.2 %, test 32.0 %), but the U calls take 20 % less time there (2.93 against 3.66 ms). The
first U job ran on another node at three times the load, so the milliseconds of U and G compare only in
the rerun rows; the shares compare in all of them. At the same load the same Ninja reductions cost the
same (1.66–1.79 ms per call for the virtuals and classes with gluons; each class within 1 % of the mean of
the ungrouped virtuals it stands for). The loop coefficients of a grouped class with gluons cost 7–14 %
more than the mean of the two ungrouped virtuals it stands for (d-type and u-type: 1.61–1.78 against
1.42–1.65 ms), about the 10–15 % more multiply-adds it has, most of them from its recomputed chain
prefixes ("Grouped virtuals recompute shared chain prefixes"). In the rerun a grouped four-quark call
spends 0.95–0.96 ms in the numerator, an ungrouped four-quark virtual 0.38–0.40 ms with two quark
flavours and 0.75–0.78 ms with one, where both loop-diagram sets are present (0.43–0.60 and
0.86–1.10 ms in the first U job). Of the 10 Born flavour configurations of a grouped four-quark class, 2
have one quark flavour and 8 have two, so the ungrouped virtuals that a grouped call stands for cost
0.2 × 0.77 + 0.8 × 0.38 = 0.46 ms of numerator: the grouped call spends twice that. The rerun of t t~ j
at 16 channel jobs reproduces both t t~ j rows to 0.2 %. The averages
over a whole process also weigh the subprocesses differently: the four-quark virtuals make 60 % of the
ungrouped calls and the four-quark classes 77 % of the grouped ones (in fixed order a grouped channel
evaluates the virtual once per Born flavour configuration at each point, `driver_mintFO.f:674`; the
four-quark classes have 10 configurations, the others 2). Within each job, the grouped four-quark
numerator costs 2.3 times its first reduction, against 1.0–1.2 times for the ungrouped four-quark
virtuals; the reasons are under "Memory and work per event".

u u~ > t t~ and u~ u > t t~ are mirror images, with the same 7 loop groups and the same reduction cost.
What sets them apart is MadLoop's helicity filter (`MadLoop5_resources/HelFilter.dat`): it matches
helicities 4 and 13 of the first and not of the second, so the first has 3 independent helicities, fewer
than `NHelForMCoverHels` = 4, and is summed at every call, while the second is sampled. Helicities 4 and
13 are parity conjugates in both processes (`HelConfigs.dat`); both filters also match 16 with 1 and 15
with 2, which are parity conjugates, and 3 and 14 with 2, which are not. So the u~ u filter misses an
equality that holds exactly in QCD: which of the two mirror channels is summed is decided by the
filter's numerical test. When one reduction serves three helicities, the
numerator is half of the call.

Within the numerator of a t t~ j call (0.67 ms): loop coefficients 0.59 ms, counterterm colour sum 0.05 ms,
`IMPROVE_PS_POINT_PRECISION` 0.012 ms, Born and counterterm amplitudes 0.012 ms, Born 0.002 ms, UV-tree
counterterms 0.0006 ms. How the loop coefficients split comes from `perf` profiles of nine channels (one
channel per virtual, run alone; e⁺e⁻jj u u > u u e⁺e⁻, u d > u d e⁺e⁻, u u~ > e⁺e⁻g g and the grouped
four-quark and q q~ classes; t t~ j g g > t t~ g ungrouped and grouped, g u > t t~ u and the grouped g q
class). Where the terminal updaters exist, the updates take 80–84 % of the loop-coefficient time (dense
`UPDATE_WL` 44–53 %, `DP_TERMINAL_WL` 30–36 %); in the grouped four-quark class, which lost them (change 8),
the dense updates take 90 %. The closings (`CREATE_LOOP_COEFS`, `MERGE_WL`, `ADD_COEFS`) take 6–13 %, the
ALOHA loop vertices 4–9 % and the generated bodies less than 1 %. The speed of the C++ numerator is
therefore that of its polynomial updates (piece 2). Grouping
changes little per call: a t t~ j virtual costs 3.19 ms on average in both runs, and g g > t t~ g the same
within 0.03 %. Each grouped quark virtual costs 0.4–1.1 % more than its ungrouped counterpart (0.6 % on
average), from a numerator 2–5 % slower.

**What it means.** The reduction, done twice per point for the stability test, is most of a virtual
call: 78 % in t t~ j and 65 % in ungrouped e⁺e⁻jj, against a numerator of 21 % and 34 %. If the C++
numerator is k times faster, a call takes (1 − f) + f/k of today's time, with f the numerator share:

| | f | k = 4 | k = 8 | k → ∞ |
|---|---|---|---|---|
| t t~ j (U or G) | 0.21 | 1.19× | 1.23× | 1.27× |
| e⁺e⁻jj (U) | 0.34 | 1.34× | 1.42× | 1.52× |
| e⁺e⁻jj (G), whole process | 0.445 | 1.50× | 1.64× | 1.80× |
| e⁺e⁻jj (G), four-quark classes | 0.53 | 1.66× | 1.86× | 2.1× |
| e⁺e⁻jj (G), after the writer fix of change 8 (estimate) | 0.34 | 1.35× | 1.43× | 1.52× |

About half of the grouped four-quark numerator is work that today's grouped Fortran writer adds: the lost
DP terminal updaters, the recomputed chain prefixes and, on rows in one mask, the other set's unguarded
updates ("Memory and work per event"). Measured in time it is 52 %: in the rerun, 0.95 ms against
0.46 ms for the ungrouped virtuals that a grouped call stands for (above). The multiply-adds would say
about 70 %, but the vertices, the closings and the rest of the numerator do not grow with them. The fix
belongs in the Fortran, on the grouping branch (change 8), and lands before the port. It makes these
calls 1.3–1.4 times faster (about 1.2 times without the terminal updaters), and the port then gives at
most 1.55–1.6 times more, as for ungrouped e⁺e⁻jj. The last row of the table is the whole grouped
process after that fix: about 0.41 ms less per call on average (0.49 ms on each four-quark call, 77 %
of the calls, plus the recomputed prefixes of the classes with gluons), so f = 0.74/2.17. The port does not
repeat the extra work, and it runs the loop diagrams of another flavour row only on pages whose lanes
select different loop diagrams (piece 6 below). A GPU numerator changes the picture only if the
reduction leaves the CPU too, and no reduction library that MadLoop or pyAmpliCol uses runs on a GPU. The
k → ∞ column bounds the gain of the timed MadLoop core whatever the C++ kernel achieves (`BinothLHA`'s own
work per point, such as `PickHelicityMC`'s `sborn_hel`, is outside it), so the decision does not depend
on the value of k, which is not measured yet (step 1 of the order of work times the kernels).

The loop-direction test, a second Ninja reduction at every point, costs 22–39 % of a call (27–38 % over a
whole process) and cannot see an unstable bubble or tadpole (above). In t t~ j it is the largest item
after the first reduction; in e⁺e⁻jj the numerator is as large or larger (34 against 32 % ungrouped, 45
against 27 % grouped). The test costs 0.82 to 0.98 times the first reduction (0.82 in the two t t~ quark
channels, 0.93–0.98 per virtual in t t~ j and e⁺e⁻jj, 0.95–0.96 over each of these processes): Ninja's
integral cache is cleared at the start and end of a call (`loop_matrix_standalone.inc:1118-1120`, `:2237-2240`) but not
between the two passes, so the second pass finds the master integrals whose argument lists the reversal
leaves unchanged; the timers do not separate this from warm CPU caches.

**Share of a production run.** The grouped t t~ j output rerun with the default fixed-order settings
(virtual trick on: `VirtualFraction` 1, `MinVirtualFraction` 0.005; `req_acc_FO` 0.01, so the card's
5 000 × 4 and 10 000 × 6 points are not used: the grid set-up runs up to 6 iterations per job to 5 %,
here 4, from 320 to 25 600–38 400 points, and the main run gets the points that the accuracy asks for,
here 24 jobs of 55 000 to 315 000 points per iteration, 205 000 to 381 000 per job, in 1 to 4
iterations). It ran with `iseed` 43, in one exclusive job on mb-rom111 with up to 64 channel jobs at a
time (`nb_core` 64; the profiling runs had `iseed` 42 and 8 or 22 at a time). The run stopped at
σ = 396.1 ± 2.3 pb, after the grid set-up (399.5 ± 10 pb) and one refine step. 272 524 virtual calls
(272 492 with one helicity and 32 summed first calls) take 925 s of MadLoop time (`SYSTEM_CLOCK`) of the
3 103 s of CPU summed over the channel jobs (the driver's `cpu_time`), 30 %; the driver's own sampled
timing gives 30 % too. Per P dir the MadLoop time is 25–53 % of the CPU (22–54 % by the sampled timing).
The MadLoop times are lower bounds, from the last summary block of each log (at most about 1 600 calls
short here and 4 900 in e⁺e⁻jj, a negligible part). The run's own MadLoop profile costs 3.39 ms per call,
6 % above the profiling runs (the load differs), with the same split (21 / 40 / 38 %), so the numerator
is about 6 % of the run, the reduction with its stability test about 23 %, the loop-direction test alone
about 11 %.

The grouped e⁺e⁻jj output, rerun the same way on mb-rom111, spends far less in the virtual. Its grid
set-up (22 jobs of 4 or 5 iterations) gave 41.94 ± 1.2 pb, and after one refine step (78 main jobs of
125 000 to 628 000 points per iteration, 1 to 4 iterations) the run stopped at σ = 42.30 ± 0.30 pb.
3 086 720 virtual calls (3 086 400 with one helicity and 320 summed first calls) take 8 318 s of the
137 811 s of CPU, 6.0 % (3.2–11.7 % per P dir; 6.1 % by the sampled timing), while the Born and real
matrix elements take 34.8 %. Its MadLoop profile costs 2.69 ms per call, split 45 / 28 / 26 % (45 / 28 /
27 % in the profiling run), so the numerator is about 2.7 % of the run. The grid set-up spends 21.5 % of
its CPU in the virtual (5 088 of 23 640 s, 2.26 M calls), the main run 2.8 % (3 229 of 114 171 s, 0.83 M
calls). Of the 3 086 400 one-helicity calls, 1 245 (0.040 %) went to COLLIER after Ninja's test, now in
every class (0.006–0.011 % in the four-quark classes, 0.07–0.22 % in those with gluons), 3 to CutTools
and 1 to the quadruple-precision rescue; none stayed unstable.

The virtual trick updates each channel's fraction after every iteration, in the main run as in the grid
set-up (`update_virtual_fraction`, `mint_module.f90:1515-1516,1694-1710`; a fixed-order main run starts
as MINT `imode` −1, which `setup_imode_m1` turns into 0, `:1459-1460,2538-2545`). Each update moves the
fraction by a factor between 0.25 and 2 and keeps it between `MinVirtualFraction` and 1; the main run
starts from the fraction that the grid set-up saved in `mint_grids` (`:2642`, `:2708`). The grid set-up
spends 67 % of its CPU in the virtual (384 of 573 s, 130 706 calls) and the main run 21 % (541 of 2 530 s,
141 818 calls) in t t~ j. A run to a tighter accuracy adds main-run points only, so at `req_acc_FO` 0.01
or tighter 30 % (t t~ j) and 6 % (e⁺e⁻jj) are upper values for these processes; a looser run is dominated
by the grid set-up, where the virtual takes 67 % and 21.5 %. MC@NLO is not profiled: its virtual is the
same `BinothLHA` call, so the split of a call is the same, but its share of a run is not measured.

A helicity sum (`NHelForMCoverHels`) costs N_hel numerators and one reduction: g g > t t~ g sums 32
helicities with a numerator of 56 ms (1.76 ms per helicity) and one reduction with its test of 6.7 ms,
about 63 ms against 8.6 ms for one helicity. (The measured first calls, 90 ms in U and 161 ms in G, also
carry Ninja's start-up, and one of the four G ones fell back to COLLIER.) A k-times faster numerator makes
the sum 3.0 times cheaper at k = 4 and 4.6 times at k = 8 (at most 9 times: the numerator is 89 % of it).
Summing did not pay for t t~ j in an earlier measurement (2026-12-18, `main` 744a4a8858, default cuts
k_T R = 0.7 and p_T,j > 10 GeV, a loaded laptop, three seeds; scratch runs, of which this summary is the
only record): in fixed order the error was 14.3 pb with the sum against 13.7 pb with one helicity per
point, for 2.5 times the CPU; at MC@NLO the integral of |V − A| that MINT reports fell by a factor 1.9
(53.7 to 28.0) and the share of virtual events from 2.4 to 1.3 %, but the CPU per effective event rose
by 30 %. So this is not a reason for the port on its own.

**Memory and work per event.** Counted from the generated `coef_construction_*.f` by a scratch script
(`wl_live.py`): the live loop wavefunctions in MadLoop's statement order (last-use analysis) and in
depth-first order (the path from the cut to the current vertex), each sized by its own rank and a
DP-terminal one by its diagonal; the complex multiply-adds per helicity of the updaters and the loop
closings, counting every updater as dense (every vertex coefficient times every coefficient of the
incoming loop wavefunction) except the DP-terminal ones, counted at their diagonal cost (the sparse
updaters do fewer). In the grouped rows an index written again stays live from its first write to its
last read, so their "MadLoop order" values are upper bounds; counting each write as a new value gives
29–41 kB, 44–50 kB and 100–129 kB for the three grouped rows. The four-quark classes' multiply-adds are
per flavour row (the updates of the row plus the guarded vertices and closings that run for it); the
file as a whole has 0.740–0.742 M.

| Virtual | loop groups | loop wavefunctions (terminal) | max rank | MadLoop `WL` array | live, MadLoop order | live, depth-first | `LOOPCOEFS` | complex MAC per helicity |
|---|---|---|---|---|---|---|---|---|
| g g > t t~ | 26 | 85 (17) | 3 | 0.78 MB | 29 kB | 23 kB | 15 kB | 0.07 M |
| q g > t t~ q, q q~ > t t~ g (U) | 65 | 192–196 (63–66) | 3 | 1.7–1.8 MB | 35–42 kB | 24–27 kB | 36 kB | 0.16–0.17 M |
| the same, grouped (G) | 65 | 192–196 (63–66), 215–227 updates | 3 | 1.7–1.8 MB | ≤ 36–42 kB | 24–27 kB | 36 kB | 0.16–0.17 M |
| g g > t t~ g | 245 | 793 (234) | 4 | 14.2 MB | 167 kB | 50 kB | 274 kB | 0.91 M |
| e⁺e⁻jj, four quarks, one flavour (U) | 94 | 409–411 (178–182) | 3 | 3.7 MB | 55–63 kB | 24 kB | 53 kB | 0.33–0.35 M |
| e⁺e⁻jj, four quarks, two flavours (U) | 49 | 215–217 (88–90) | 3 | 1.9–2.0 MB | 31 kB | 24 kB | 27 kB | 0.18–0.19 M |
| e⁺e⁻jj, with gluons (U) | 116 | 606–617 (232–236) | 4 | 10.9–11.1 MB | 107–136 kB | 28–50 kB | 130 kB | 1.01–1.04 M |
| e⁺e⁻jj, four-quark classes (G) | 94 | 409–411, 583–594 updates (0) | 3 | 3.7 MB | ≤ 60–65 kB | 24 kB | 53 kB | 0.73–0.74 M |
| e⁺e⁻jj, classes with gluons (G) | 116 | 618–621 (232–236), 797–822 updates | 4 | 11.1–11.2 MB | ≤ 109–139 kB | 28–50 kB | 130 kB | 1.11–1.19 M |

**Grouped virtuals recompute shared chain prefixes.** The plan's row K1, marked fixed, is a different
defect: a dead first copy of a seeded chain inside one diagram, which Phase 2 removed (the
`rebuild_only` case, `helas_call_writers.py:2466-2481`). No dead write is left. What is left is live
recomputation across diagrams: the ungrouped virtuals write each loop wavefunction once per helicity,
and the grouped quark virtuals write some of them again (scratch script `wl_dups.py`, which follows the
writes and reads of each `WL` index in statement order):

- t t~ j: 7–8 indices with 21–32 extra writes per virtual (11–16 % more updates, 2–4 % more
  multiply-adds); g g > t t~ g none;
- e⁺e⁻jj: 37–54 indices with 174–204 extra writes per virtual (28–45 % more updates, 8–12 % more
  multiply-adds: they are mostly rank 0 → 0 and 0 → 1 updates), in all 11 grouped virtuals.

Every repeated write is an identical recomputation (the same vertex call and the same update), and none
is dead: each is read before it is written again. Example, `V0_QQx_ttxg` of t t~ j: loop diagrams 33, 35
and 36 set the same cut seed (`LOOP_FLAVOR(0)=W(10)%FLV_INDEX`) and diagram 77 sets `W(21)%FLV_INDEX`.
Each of them then rebuilds `WL(·,62)` with the same `FFV1L1P0_3(PL(0,0),W(2),GC_5,ZERO,ZERO,…)` and
`UPDATE_WL_0_0`, which the ungrouped writer builds once and reads four times. The writer rebuilds a
seeded chain for each amplitude on purpose: a shared prefix can belong to loops that close on different
physical fermions (`helas_call_writers.py:2446-2450`, commit 29ea10bc02), and with a W in the loop such a
prefix reads other couplings. Within a diagram it reuses a build with the same cut, seed and chain, but
it forgets the build at each diagram (`last_build`, `:2482-2495`), so the rebuilds happen even when the
seed is the same. In the 17 grouped virtuals with repeated writes, all QCD loops without a W, every
repeated write reads the same flavours: with each `LOOP_FLAVOR` replaced by its definition the recipes
are the same (a scratch check; `wl_dups.py` compares the call text only).

The generation log of grouped e⁺e⁻jj also reports the DP terminal proof unavailable four times ("Keeping
full DP updaters: generated terminal proof unavailable"). The lines name no directory, but only the four
grouped four-quark virtuals have no `DP_TERMINAL_WL` call: they run with the dense updaters only. The
cause is their closing guards: the FKS exporter skips the rendered proof (`export_fks.py:6242`), and its
cheaper check (`dp_terminal_selection_is_terminal`, `loop_exporters.py:2903-2942`) looks for
`CREATE_LOOP_COEFS` only at the start of a statement (`:2937`), so a guarded `IF (...) CALL
CREATE_LOOP_COEFS` fails it. The logs also keep the full MP updaters ("Keeping full MP updaters:
generated terminal proof unavailable", `loop_exporters.py:2788-2796`) in all 11 grouped e⁺e⁻jj virtuals
and in the 6 grouped t t~ j quark virtuals, and in none of the ungrouped virtuals nor in the grouped
g g > t t~ g. The rendered MP check (`validate_terminal_wavefunctions`) refuses a loop wavefunction
written twice (`:3396`), and the MP code repeats writes in exactly these 17 virtuals, as the
double-precision code does (7–8 loop wavefunctions with 21–32 extra writes in t t~ j, 37–54 with
174–204 in e⁺e⁻jj). That is the cause in 13 of them; in the 4 four-quark classes the check stops
earlier, at the first guarded closing. In t t~ j the recomputed updates are cheap low-rank ones: the
grouped quark virtuals spend 3.5 % more on their loop coefficients and cost 0.4–1.1 % more per call than
the ungrouped ones (0.6 % on average).

**In the grouped four-quark e⁺e⁻jj virtuals every flavour row runs every update.** Their loop diagrams
come in two sets, each active for one row mask. In `V0_QQ_QQLLx` and `V0_QxQx_QxQxLLx` the masks
`3237018879_8` and `4282322691_8` have 20 of the 32 rows each, 8 of them in both; in `V0_QQx_QQxLLx` and
`V0_QxQ_QQxLLx` the masks `54323781431000835_8` and `71777214294589695_8` have 32 of the 56 rows each,
again 8 in both. The rows in both masks are those with one quark flavour, the others have two. The
writer's guard (`_flavor_mask_prefix`, `madgraph/iolibs/helas_call_writers.py:1580-1634`) sits on the
loop-vertex calls (434–439 of the 583–594), on all 264 loop closings and on 90 of the 94 reductions in
`loop_CT_calls_*.f` (the other 4 loop groups hold loops of both sets), but on none of the updates:
`get_wavefunction_call` (`:1636-1642`) puts it in front of the vertex call and its update, which the
writer emits as one two-line string (`:2729-2734`), so the logical IF covers only the vertex:

```fortran
      IF ((ACTIVE_VIRTUAL_FLAVOR_INDEX.GE.1.AND.ACTIVE_VIRTUAL_FLAVOR_INDEX.LE.32.AND.
     $ BTEST(3237018879_8,ACTIVE_VIRTUAL_FLAVOR_INDEX-1))) CALL FFV1L3_1(PL(0,1),W(4),GC_5,ZERO,ZERO,PL(0,2),COEFS)
      CALL UPDATE_WL_0_1(WL(1,0,1,1),4,COEFS,4,4,WL(1,0,1,2))
```

For a row outside the mask the update multiplies whatever the last vertex that ran left in `COEFS`. For 12
of the 32 rows (24 of the 56 in the q q~ classes), up to 12 of these updates come before any rank-1 vertex
has run in the call and read entries of `COEFS`, a local array without `SAVE` that gfortran keeps on the
stack, so they hold whatever was there: they can raise floating-point flags, run slowly on subnormals,
or trap in a build with `-ffpe-trap` (none of this was observed). Later updates of the same chain use
these results, but no closing that runs does: a row-by-row check of the four virtuals finds every
executed closing reading a loop wavefunction whose vertices all ran for that row. So this costs time,
not correctness. A row in one mask runs all 583–594 updates with the dense updaters (it has no terminal
ones), where the ungrouped virtual of a two-flavour process (u d > u d e⁺e⁻) runs 217, 90 of them
terminal: 0.73 M against 0.18 M multiply-adds per helicity (0.74 M for a row in both masks). Against
the ungrouped virtuals with their terminal updaters made dense (0.68 M for u u > u u e⁺e⁻, 0.35 M for
u d > u d e⁺e⁻), the excess splits into the lost terminal updaters (+0.35 M for one flavour, +0.17 M for
two), the recomputed prefixes (+0.05–0.06 M) and, on one-mask rows, the other set's unguarded updates
(about +0.32 M). The other grouped virtuals profiled here have no guards: all their rows share the same
loop diagrams.

g g > t t~ g spends 1.55 ms per helicity on its loop coefficients for 0.91 M multiply-adds, about 0.6 G
per second on one core (0.5 G per second from its 32-helicity sum, 1.76 ms per helicity). A page of 4
events (AVX2; these Zen 2 cores have no AVX-512) keeps 4 × 50 kB of live loop wavefunctions in
depth-first order, which fits in their 512 kB L2 (in MadLoop's statement order it would be 4 × 167 kB,
which does not); the 4 × 274 kB of coefficients the page accumulates does not fit either. The SIMD
width and the zero blocks known at generation are where a factor k above would come from; it is not
measured yet. On a GPU, one event per thread needs those 50 kB in local memory and writes up to 274 kB
of coefficients per event: feasible, bound by memory traffic, and useless for run time while the
reduction stays on the CPU.

## pyAmpliCol against MadLoop

Sources, under `pyamplicol/`: `docs/development/loop_v2/DESIGN.md` (DESIGN),
`docs/development/one-loop-internals.md` (INTERNALS), the SDK header
`rust/loop-reduction/sdk/include/rusticol_virtual.h` and the UMAMI extension
`rust/loop-reduction/sdk/umami/pyamplicol_umami_virtual_v1.h`.

| | MadLoop (the NLO output today) | pyAmpliCol (loop v2) |
|---|---|---|
| Numerator | open-loop recursion per loop diagram; each loop closed with `Σ_J CF·conj(AMP_J)` and accumulated per loop group | open-loop recursion per canonical denominator family, seeded with the colour-contracted conjugate Born; tree blocks attached with their helicities summed as they are attached (DESIGN:62-69, 800, 820-827) |
| What is reduced | one polynomial per loop group and squared order | one per family, squared order and output column (DESIGN:2101); the MG5 3.7.0 exports of DESIGN's host have 1.7–3.9× more loop groups than pyAmpliCol has families (DESIGN:2168 writes 1.6; gg→tt̄gg: 2 459 groups against 1 086 families, Table 1a, DESIGN:114-128), while MadLoop's published count for gg→tt̄gg, 1 168 groups, matches its 1 164 families with a massive b (DESIGN:2168) |
| Coefficient order | `polynomial.f` | the same, index for index (NinjaRS `tensor_layout`, `rust/crates/rusticol-core/src/loop_v2/poly.rs:3-18`), with the odd ranks of opposite sign (q → −q) |
| Momentum routing | prefix sums of the external momenta (`NINJARS_interface.inc:77-89`) | `D_i = (q+V_i)² − m_i²`, with an exact affine relabelling (`src/pyamplicol/loops/v2/poly_affine.py:12-18`) |
| Helicities | one per call (MC) or the sum of the filtered ones | summed inside the numerator; `UMAMI_IN_HELICITY_INDEX` selects one Born helicity row |
| Events | one per call | phase-space points are SIMD lanes (1–32, default 16, DESIGN:958), AVX2/AVX-512 in binary64; double-double and MPFR lanes are scalar loops (DESIGN:797-806, 994, 1937) |
| GPU | none | none (`docs/user/umami-api.md:328`) |
| Reduction | Ninja, COLLIER, CutTools (also IREGI, Golem95, Samurai, NinjaRS, TIRust), one loop group of one event per call; NinjaRS first (`8\|6\|7\|1`) when the output finds it, so both codes can use the same engine | NinjaRS (the lanes of all families with the same number of denominators and true rank share one call, `v2_reduce.rs:14-19`) or TIRust tensor moments, computed once per kinematic row (one family at one point) for every lane of the row and permuted into `tensor_layout` order (`v2_tir.rs:38-48`); a call's lanes are cut into slices that the executor's threads reduce in parallel (`lane_slices.rs:3-16`, since 1.0.3) |
| Stability | loop-direction test at every point, fallback libraries, then everything recomputed in `real*16` | backend refusals and conditioning bounds; rotation and frame checks off by default; the lane rescue re-reduces in double-double then 500-digit MPFR from the binary64 coefficients (about 8 correct digits under catastrophic cancellation, `docs/user/release-notes.md:393-396`). The automatic rescue of a failed point (the rescue stack) is Python-only; the SDK and the UMAMI extension evaluate whole points in double-double or arbitrary precision when the caller sets the arithmetic (`rusticol_virtual_set_arithmetic`) |
| Interface | Fortran `SLOOPMATRIX*` per process | artifact-level SDK (`rusticol_virtual_open` on an artifact path and process, batched `rusticol_virtual_evaluate`); a handle cannot be called concurrently and runs each evaluation on up to `threads` workers, every core by default. Its own function `pyamplicol_umami_virtual_v1_evaluate` takes UMAMI's batch layout with provider keys for μ_R², the Born and the virtual per squared order and ε power, and a status per event. Of the standard inputs it takes only the momenta and the helicity index: no flavour and no per-event α_s (model parameters change per handle, `rusticol_virtual_update_parameters`) |

**Cost.** pyAmpliCol's timings against MadLoop are its gate G1 (DESIGN §5.7, 2026-10-24) and seven-leg
rows timed a day later on another engine (DESIGN:898, 2768); for those rows MadLoop's time is its
production build on the same host, from an earlier campaign on other points (DESIGN:153-164). G1:
batches of 128 points in binary64, finite part only, no stability check, one core, against MadLoop 3.7.0
at its production stability setting, which pays a second reduction of every point and computes both
poles. That MadLoop reduced with its default `6|7|1`, i.e. Ninja (status 216, DESIGN:205); no timing
compares pyAmpliCol with MadLoop on NinjaRS, which today's NLO output puts first when it finds it. Per
point, pyAmpliCol against MadLoop: uu~→e⁻e⁺g 0.77 against 0.95 ms, uu~→e⁻e⁺gg 5.6 against 27.3, uu~→dd~g 2.65 against 3.17, uu~→uu~g 3.80 against 8.59, uu~→ggg 11.2 against
28.2, gg→gg 2.22 against 2.02, gg→ggg 45.8 against 247, gg→tt̄gg 190 against 5 446, gg→gggg 985 against
38 660 ms; seven legs: uu~→e⁻e⁺dd~g 16.0 against 143 ms, uu~→e⁻e⁺ggg 55.6 against 1 410 ms. Four
caveats:

- these are the "native inputs" configuration, then on development branches (G1: `work/v2-generation-scale`
  889af02c, 16 lanes, full colour, median per point; the seven-leg rows: engine `1d27426b`, B = 128). The
  integrated slice of the same date, with per-point Python inputs, was 11 to 20 times the limit at
  B = 128, and 12 to 27 times at B = 1 for the 2 → 4 rows, which were not timed at B = 128 (DESIGN:1054,
  1061-1079); native inputs ship since WP3.1 (DESIGN:966);
- at one point per call pyAmpliCol is slower on the small rows. With 16 lanes a one-point call pays a full
  chunk, and every gated process is above its G1 limit (reported, not gated: DESIGN:1059 makes B = 128
  the only gating batch); with one lane, uu~→e⁻e⁺g takes 1.53 against 0.948 ms, uu~→dd~g 4.19 against
  3.17 and gg→gg 4.31 against 2.02 (DESIGN:1065-1068, 1079). Its advantage needs batched calls;
- pyAmpliCol's own re-test in the other reduction direction would cost 0.84 to 1.0 times its reduction
  (DESIGN:984), and NinjaRS with its master integrals is 5–14 % of its G1 time (DESIGN:1083). Measured
  per point, the reversed check adds 16 % for gg→ggg and 20 % for uu~→e⁻e⁺dd~g (DESIGN:2020), and the
  stability checks pyAmpliCol recommends cost about 2.4 times a plain evaluation
  (`docs/user/one-loop-stability.md:30`), so G1 compares a pyAmpliCol without its checks with a MadLoop
  with its test;
- both sides sum the helicities in G1, while an FKS production call takes one helicity, which divides
  MadLoop's numerator, not its reduction, by the number of helicities. It does so under MC over
  helicities only: at least `NHelForMCoverHels` independent helicities, not for decays, and for grouped
  virtuals only with per-row helicity filters (`driver_mintFO.f:1812-1825`, `export_fks.py:4626-4634`).
  The ratios above therefore overstate pyAmpliCol's advantage per production call. pyAmpliCol can
  evaluate one Born helicity row (only the selected rows are evaluated,
  `pyamplicol_umami_virtual_v1.h:23-30`), but that cost is not measured; DESIGN:1912 puts a
  per-helicity column at about the cost of the whole sum at seven legs.

There is no number for tt̄j. Of e⁺e⁻jj only the uu~→e⁻e⁺gg channel is timed.

**What the port takes from pyAmpliCol:**

- Not its C API, which is artifact-level, CPU-only and has no flavour input.
- The coefficient order. MadLoop's order is NinjaRS's `tensor_layout`, index for index; MadLoop's
  coefficients have the opposite sign on the odd ranks. The NinjaRS shim takes coefficients in that order
  (`vendor/ninjars/ninjars.h:19`) after the odd ranks are negated (`NINJARS_interface.inc:104-105`), so the
  C++ numerator's coefficients go into it without reordering. The TIRust shim takes no coefficients: it
  returns tensor moments in IREGI order with MadLoop's odd-rank sign already applied
  (`vendor/tirust/tirust.h:59-70`), which MadLoop permutes with the generated `TIRUST_MAP` and contracts
  with `LOOPCOEFS` itself (`TIRUST_interface.inc:107-122`, `TIR_interface.inc:287-322`). The C++ driver
  does the same.
- Its lane-block kernels as the reference for the SIMD layout: per coefficient, L real parts then L
  imaginary parts (`loop_v2/kernels.rs:21-27`; `fused_edge` :459, `split_edge` :936, `split_vertex` :982).
  `poly.rs:266-325` (`apply_segment`, one `Complex` per lane) is the exact reference algebra of its tests
  (`loop_v2/mod.rs:13-17`).
- The interface shape. pyAmpliCol returns virtuals through its own function, with UMAMI's batch layout
  and provider keys: the Born and the virtual per squared order and ε power, and a status per event. Its
  header says it is not standard UMAMI (`pyamplicol_umami_virtual_v1.h:10-14`), and the handle comes from
  `rusticol_virtual_open`, not `umami_initialize`. Standard UMAMI keys with the same layout, served by both
  providers through `umami_matrix_element`, would let the FKS bridge load either; adding them changes
  UMAMI, a shared interface, so it needs the user's agreement.

pyAmpliCol support, after this phase, brings what the port does not: fewer reductions (families), the
Born-seeded recursion with summed helicities, and reductions in double-double and MPFR. Its polynomials are
not MadLoop's loop groups, so it is validated on the reduced result, not per group.

## Decisions to take in step 0

### What MadMatrix and ALOHA provide today

- **ALOHA writes loop vertices only in Fortran.** The coefficient form of a vertex (`SplitCoefficient`,
  output argument `COEFF(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)`, `aloha/aloha_writers.py:1737-1739`,
  which the caller passes as `COEFS`) is written by `ALOHAWriterForFortranLoop` (`:1616`) and its
  quadruple-precision twin (`:1885`); the writer factory asserts Fortran for it (`:3494-3499`). The C++, GPU
  and MadMatrix writers (`aloha_writers.py:2033`, `:2790`, `madmatrix/model_handling.py:114`) have no
  coefficient code, and the C++ writer has no quadruple-precision form: the factory ignores the `MP` tag
  for `cpp` and `gpu` (`aloha_writers.py:3507-3510`), and `get_one_momenta_def` asserts
  `not aloha.mp_precision` (`:2371`, `:2376`). A C++ loop-vertex writer is new work, but the symbolic part
  (the `SplitCoefficient` expression in `q_polynomial` order) is shared with the Fortran writer.
- **MadMatrix has no loop support.** Only the `lo` and `nlo_real` exporters exist
  (`madmatrix/output.py:1898-1901`), and `loop_interface.py:102-115` refuses every loop output format other
  than the Fortran ones. For NLO, `--me_exporter=mg7` sends only the reals to MadMatrix
  (`madgraph/interface/amcatnlo_interface.py:1014-1017`, `:1040-1041`, `:1077-1090`): MadLoop writes the
  virtuals in Fortran, and the `nlo_real` lifecycle drops the loop and UV couplings from its model copy
  (`madmatrix/output.py:1869-1895`), so the R2 and UV counterterm couplings have no MadMatrix form yet.
- **What it has that the port needs:**
  - one per-process include of HELAS calls (`EvaluateDiagrams.inc`) compiled into hand-written kernels per
    backend (`backend/{cpu,simd,gpu}/SigmaKin.cc`); the SIMD kernel keeps wavefunctions on the stack
    (`SigmaKin.cc:758-762`), the GPU kernel runs one event per thread (`:428`);
  - SIMD across events through `fptype_v`/`cxtype_v` (`backend/simd/MadMatrixVectors.h:54-161`), scalar
    `_sv` types on the scalar and GPU backends;
  - `FPTYPE=dd`, double-double (`Arithmetics/CompleXDW/DW.h`, `MadMatrixDoubleSIMD.h`) on CPU, SIMD and
    GPU: refused with nvc++ (`madmatrix.mk:171-173`), strict floating point (`:162-164`, `:653-658`), no
    cuBLAS/hipBLAS and no host BLAS (`:566-572`, `:748-751`), no helicity recycling
    (`backend/cpu/SigmaKin.cc:51`, `backend/simd/SigmaKin.cc:52`). `FPTYPE` is chosen at build time
    (`madmatrix.mk:43,73-79`), so a dd kernel is a second library. Two builds of one library in two
    precisions export the same C++ symbols (the `extern "C"` UMAMI functions, and members such as
    `CPPProcess::initProc(const std::string&)` whose signature has no `fptype`). The mg7 precision check,
    which compares a run in `FPTYPE=f`, `m` or `v` with `FPTYPE=d` and never checks dd, loads the
    libraries of each precision in a Python process of its own, for that reason and because the run
    process has already loaded one of them through madspace (`madgraph/mg7/precision_check.py:26-29`,
    `:143`; `madgraph/mg7/madgraph_process.py:2062-2086`). Nothing loads a d and a dd library in one
    process today;
  - per-lane flavour on the SIMD backend (the GPU and the scalar backend have one event per thread or
    page): `flv_lane`, `flv_diag_keep`, `flv_lane_coupling`, `flv_lane_current`
    (`madgraph/iolibs/template_files/madmatrix/cpp_hel_amps_h.inc:40-216`), the flavour of each lane
    (`backend/common/JampsPreamble.h:25-93`), and `broken_symmetry_factor` (`simd/SigmaKin.cc:1671`)
    applied lane by lane (`:2221-2247`);
  - per-event helicity: with `UMAMI_IN_HELICITY_INDEX` each event is evaluated for its own row of the
    helicity table, on CPU, SIMD and GPU (`ef74293b14`, 2026-10-22). The SIMD kernel fills `hel_sv[npar]`
    lane by lane (`fillHelicities`, `backend/simd/SigmaKin.cc:554-571`), the generated external calls pass
    `hel_sv[s]` (`madmatrix/model_handling.py:5219-5239`, `:5352-5355`) to wavefunctions that take a vector
    helicity (`aloha/template_files/madmatrix/helas.h:27-29`), and `sigmaKin` makes one evaluation instead
    of the good-helicity loop (`:1853-1856`, `:1916-1918`). The GPU kernel reads the helicity of its
    thread (`backend/gpu/SigmaKin.cc:438-443`). In a crossing build the index is the crossed process's own
    code, mapped by `base_row_of_code` (`backend/simd/SigmaKin.cc:244`, used at `:568`; documented at
    `backend/simd/umami.cc:542-546`);
  - UMAMI 1.5 (`umami.h:28-35`), whose minor version grows when keys are added (`:30-31`; 1.5 follows
    the released 1.3, after an unreleased NLO 1.4 draft, `:32-33`), and the `dlopen` bridge of the reals
    (`nlo_real_bridge.cc`). What a virtual still needs from UMAMI is listed under piece 5 below.

### D1. Rescuing unstable points without the Fortran `mp_*` routines

**What MadLoop does.** `MP_COMPUTE_LOOP_COEFS` recomputes in `real*16`, when `UseQPIntegrandFor<library>`
is `.TRUE.` (the default for CutTools, Ninja, NinjaRS and TIRust; otherwise it promotes the double values,
`mp_compute_loop_coefs.inc:214-215`): the α_s-dependent couplings (`MP_UPDATE_AS_PARAM`), the external
wavefunctions, the Born and counterterm amplitudes, the counterterm colour sum (finite part and poles)
and the coefficients (generated `mp_*.f`, quadruple-precision ALOHA routines). The momenta are first put
on shell again from `P_USER` (`SET_MP_PS`). The Born matrix element `ANS(0)` keeps its double value, the
loop masses stay double in every reduction call, and CutTools gets the loop momenta rounded to double.
MadLoop then reduces with the libraries of `MLReductionLib` that have a quadruple-precision mode, in that
order:

- CutTools always; Ninja only when `ninja-config -quadsupport` answers true at output time
  (`misc.py:351-368`; the comment at `loop_exporters.py:2339` that Ninja always has it is stale, and the
  HEPTools installer builds Ninja with `--disable-quadninja` on macOS); NinjaRS and TIRust when installed;
  never COLLIER, IREGI, Golem95 or Samurai. With the default `6|7|1` the rescue is Ninja then CutTools on
  Linux, and CutTools alone on macOS (a HEPTools Ninja there answers false);
- per loop group, `CHOOSE_LOOPLIB` moves to the next QP library when the current one cannot do the
  integral, and stops the run when none can (`TIR_interface.inc:568-604`, stop at `:598-601`); after a
  failed QP test the next QP library is tried (`loop_matrix_standalone.inc:1988-2045`); if all fail, the
  QP estimate is returned with H = 4 (`:1990-1995`).

**What it costs.** A run that sent every point to the rescue (`PrecisionVirtualAtRunTime` 10⁻¹⁶,
ungrouped p p > t t~ and e⁺e⁻jj, 512 and 1 025 one-helicity calls, one job on an Intel Xeon Silver 4116
node, mb-sky010, so only its ratios compare with the tables above) measured per point a rescue of 7.0 ms
for u~ u > t t~, 37.6 ms for g g > t t~ and 562 ms for e⁺e⁻jj: 38 to 78 times a normal call of the same
virtual on that node, on top of the failed double-precision reductions with all three libraries (1.7 ms
for p p > t t~, 26 ms for e⁺e⁻jj). The `real*16` numerator is 21–33 % of the rescue in p p > t t~ and
16 % in e⁺e⁻jj, and costs 34 to 42 times the double numerator. The rest is the quadruple-precision reductions: Ninja's two passes, 36 to
59 times its double ones, and in e⁺e⁻jj CutTools' two passes on the 13 % of the points whose Ninja result
failed the test (37 % of the rescue). One e⁺e⁻jj point of the 1 025 stayed unstable. So the dd numerator
replaces a sixth to a third of today's rescue, and the reductions keep the rest. In the production runs the
rescue ran once in 3.09 M calls (grouped e⁺e⁻jj) and never in t t~ j: its speed does not matter there,
what it reaches and how accurate it is do.

**The port keeps that algorithm** and changes only who computes what `MP_COMPUTE_LOOP_COEFS` and
`MP_IMPROVE_PS_POINT_PRECISION` compute:

- the flagged lanes are rescued by a second library, built from the same generated source with
  `FPTYPE=dd` (106-bit mantissa against 113 for `real*16`). It runs the whole rescue: the dd
  `IMPROVE_PS` from `P_USER`, the dd numerator batched over the flagged lanes of a page, and the
  quadruple-precision reductions with their test, so the walk over quadruple-precision libraries and
  their shims are compiled into it. The double library loads it the first time a lane needs it;
- its interface: the double library passes the lanes' momenta, helicity (or sum), flavour row, scales and
  precision target, and, for the groups whose library has `UseQPIntegrandFor` false, the double
  coefficients; it gets back the finite part, the poles, the accuracy and the return code in double. The
  dd coefficients stay inside, so the double UMAMI boundary (`backend/simd/umami.cc:166`, `:907`, `:939`)
  is not in the way. It exports two entry points: the rescue and, for the validation, the dd
  coefficients per loop group;
- its symbols must not bind to the double library's, which has the same names (above). `RTLD_LOCAL`
  alone does not prevent that: it only keeps a library's symbols from serving later lookups. On Linux a
  reference to a default-visibility symbol is looked up in the global scope first, so it binds to the
  double library whenever that one is global (linked into the program or loaded with `RTLD_GLOBAL`). On
  macOS, madspace loads the double library with `dlopen(file, RTLD_NOW)`
  (`madspace/src/driver/context.cpp:42`), which means `RTLD_GLOBAL` there, and dyld merges the exported
  weak definitions (inline functions, templates) of a library loaded later with `RTLD_LOCAL` into it: a
  scratch test bound a second library's inline function to the first one's. So the rescue library is
  compiled with `-fvisibility=hidden -fvisibility-inlines-hidden` and linked with an export list that
  names only its entry points (a version script with `local: *;` on Linux, `-exported_symbol` on
  macOS): the compiler flag alone leaves libstdc++'s `std` templates and the Fortran and Rust archives
  exported, and a shared `std::complex` instantiation could run the double library's `-ffast-math` copy
  inside the strict rescue. Its dd common library (`-l$(MADMATRIX_COMMONLIB)`, `madmatrix.mk:478-479`;
  the file names carry `FPTYPE`, the symbol names do not) is linked in statically. The static archives
  (CutTools' `libcts.a`, built `-fPIC -fno-automatic`, and the shims and the NinjaRS and TIRust archives)
  get a hidden copy in each library, each initialised on its own (`CTSINIT` twice in a process); the
  shared HEPTools libraries (Ninja with OneLOop) are loaded once and shared by both, as MadLoop's double
  and quadruple calls share them today. It is loaded with `RTLD_LOCAL`;
- its model parameters: MadLoop's quadruple path reads each external parameter from the card as a
  double and promotes it (`MP_LHA_get_real`, `madgraph/models/template_files/fortran/lha_read_mp.f:403-404`,
  called from the generated parameter reader, `export_v4.py:19905`), then computes the internal ones in
  `real*16` (`create_intparam_def`, `:17360`). The dd build does the same in dd: the same double inputs,
  exact in both formats, so the two rescues start from the same parameters and differ only in their
  arithmetic. That includes the μ_R-dependent UV counterterm parameters; MadMatrix keeps the model
  parameters in double today and computes only the G-dependent couplings per event
  (`madgraph/iolibs/template_files/madmatrix/cpp_model_parameters_h.inc:187-247`);
- no dd Born matrix element: the rescue keeps `ANS(0)`. The dd kernel computes only the Born amplitudes
  that close the loops and enter the counterterm sum;
- the dd coefficients are reduced by the same quadruple-precision libraries as today, with the same
  `CTMODE` 4 and 5 test, the same threshold (the precision `BinothLHA` passes, which replaces
  `MLStabThres` for the whole call: `loop_matrix_standalone.inc:1032-1034`, restored at `:2214-2215`) and
  the same walk over libraries; a group that no quadruple-precision library can reduce stops the run, as
  today. Each library gets the coefficients in its own form: CutTools through its Fortran shim, which
  adds each dd pair into a `real*16` and evaluates the polynomial in its `mpnum` callback (CutTools takes
  the momenta in double); Ninja's quadruple interface through `__float128` coefficients and momenta;
  NinjaRS and TIRust through their 64-byte decimal records, written from the dd values, with TIRust's
  moments contracted with the coefficients in dd. The quadruple-precision routines of Ninja, NinjaRS and
  TIRust get the loop momenta in that precision too (`MP_PL` today); the loop masses stay double, as
  today;
- `MP_IMPROVE_PS_POINT_PRECISION` gets a dd version. It is the only implementation today: the
  double-precision `IMPROVE_PS_POINT_PRECISION` copies the momenta to `real*16`, calls it and rounds back
  (`improve_ps.inc:14-51`). The double evaluation of every point therefore needs the dd version too,
  rounded to double; it is generic runtime code, written with the dd type directly, so both libraries
  have it. It takes as data what `improve_ps.inc` gets from the template per process today: the masses
  (`:247`), `NINITIAL` (`:214-215`), the density legs (`DENS_NPOS`, `:1-9`) and the
  `KEEP_OFFSHELL_MASS` flags (`:14`, `:27`). The rescue applies it again to `P_USER`;
- `UseQPIntegrandFor<library>` is kept: when false, the double coefficients are converted to binary128
  instead of being recomputed.

Apple clang has no `__float128` on arm64, while gfortran has `real(16)` there (113 bits, libquadmath;
checked with Homebrew gfortran 16.2 on macOS 26.5, where Homebrew g++ 16 also accepts `__float128`). So
the conversion for CutTools belongs in its Fortran shim, and the CutTools rescue works on macOS arm64 with
any C++ compiler. A C++ call to Ninja's quadruple interface (the `quadninja` namespace, present only in a
quadruple build, `src/ninja_wraps.cc:21-24`) needs `__float128`, so the rescue library makes it on Linux
x86_64 only; nothing is lost on macOS, which has no quadruple Ninja. NinjaRS and TIRust need no binary128 type
in C++.

**What can differ.** The DP stability rule is unchanged, so the same points go to the rescue, except some
of those whose accuracy estimate lies near the threshold. The estimate is the spread of two reductions of
the same coefficients, a rounding error amplified by the reduction, and the C++ coefficients differ from
Fortran's in the last bits (MadMatrix builds `FPTYPE=d` with `-ffast-math` unless `NLO_REAL_STRICT=1`,
`madmatrix.mk:162-169`), which can move the estimate by a factor of order one. The rescue's test compares
the `CTMODE` 4 and 5 reductions of the same coefficients, so it does not see an error in the coefficients
themselves: the dd arithmetic changes the accuracy of a rescued value more than the success rate. dd
stores 7 fewer bits than `real*16`, its per-operation error bounds are 8 to 11 bits looser, and the dd
build of today uses three looser modes (`madmatrix.mk:697-699`; headers in
`madgraph/iolibs/template_files/madmatrix/Arithmetics/CompleXDW/src/`): the sloppy addition
(`XDW_ADD_MODE=S`, no relative bound when terms cancel, `XDWarith.h:14-15`), unnormalised products
(`XDW_NORM_MODE=U`, no bound, `:169-170`) and the division bounded by 15u² (`XDW_DIV_MODE=2`, against
9.8u² for `3`, `:365-366`, `:410-411`). The rescue build uses the header defaults, `M`, `N` and `3`
(`XDWTraits.h:16-29`): an addition within 2u², normalised products, the better division, which needs
an FMA (the dd build already adds `-mfma`, or a software FMA where the CPU has none,
`madmatrix.mk:661-672`). The
validation therefore counts the rescues and compares the rescued values with MadLoop's `mp_*` results on
the same points. A reduction in dd is a later option, through pyAmpliCol's reductions (above, "pyAmpliCol
against MadLoop").

The double library's checks for non-finite values must not be compiled with `-ffast-math`. It implies
`-ffinite-math-only`, under which GCC and clang fold `std::isnan(x)`, `x != x` and `std::isfinite(x)` to
constants (checked with Apple clang 21 and g++ 16 at `-O2`). D2's output rule marks a lane with a NaN or
an infinite value unstable; MadLoop's test `.NOT.(ANS(J,K).eq.ANS(J,K))`
(`loop_matrix_standalone.inc:1603-1614`) catches only NaN, so the driver tests `std::isfinite`. The
driver, which also holds the dd `IMPROVE_PS` of every point, is built with
`-fno-fast-math -ffp-contract=off`, the flags of the dd build (`madmatrix.mk:162-164`); whether the
numerator kernel keeps `-ffast-math` is for the validation to decide.

### D2. Calling the reduction from C++

The reduction is called from the C++ driver, lane by lane, not through MadLoop's Fortran interfaces. Those
interfaces (`loop_CT_calls_*.f`, `CT_interface.f`, `COLLIER_interface.f`, `TIR_interface.f`, `loop_num.f`)
are generated per process, so the no-Fortran goal removes them anyway. In C++ the per-process part becomes
data: per loop group its denominators (momentum combinations and squared masses, in the order the
reduction reads them: `M2L(1)` is the last mass, `loop_exporters.py:1613-1616`), rank, flavour mask (the
OR of its amplitudes' masks, `helas_call_writers.py:2537-2569`) and HEFT flag (CutTools' rank limit). The
driver reduces each group once per squared-order index that the loop filter keeps (`GOODAMP(I_SO,group)`),
as the `DO I_SO` loop around `loop_CT_calls` does today. One generic driver walks that table.

The libraries:

- Ninja is a C++ library: the driver calls its tensor interface directly, with the same q → −q inversion
  and kinematic matrix as `NINJA_LOOP` (`CT_interface.inc:742-785`), after the same initialisation
  (`CTSINIT` once, which Ninja's OneLOop needs, and `ninja_set_integral_library(1)`, `:682-686`,
  `:1079-1116`).
- NinjaRS and TIRust have C APIs, in MadGraph's bridges: `vendor/ninjars/ninjars.h`
  (`ninjars_evaluate_dp_with_poles`: coefficients with odd ranks negated in, finite part and poles out)
  and `vendor/tirust/tirust.h` (`ml_tirust_evaluate_dp`: tensor moments out, which the driver permutes and
  contracts; plans registered per `(N, rank)`, cache cleared at each point, one context per caller). Their
  quadruple-precision calls take 64-byte ASCII records. TIRust's quadruple-precision contract names GNU
  Fortran on Linux as its qualified target, and its Fortran adapter rounds the output to binary128
  (`tirust.h:99-103`): a C++ caller is a new client, checked in step 4. With NinjaRS, MadLoop retries a
  DP point that fails the test once with `ninjars_evaluate_dp_compensated_with_poles` before the next
  library, unless a floating-point exception or a non-finite value came with the failure
  (`loop_matrix_standalone.inc:2056-2091`, condition at `:2070`). pyAmpliCol links the same upstream
  crates in Rust, at other revisions (NinjaRS 41e21234 and TIRust c9c4d126 in
  `pyamplicol/rust/loop-reduction/Cargo.toml`, against ac66cf6c and 1c130a81 under `vendor/`), and has no
  per-integral C API.
- COLLIER and CutTools are Fortran: one fixed `bind(C)` shim each, written once and shipped with the
  runtime, not generated per process. COLLIER's set-up is `Init_cll`, `SetReqAcc_cll` and `SetMode_cll`,
  then, unless `COLLIERGlobalCache` is 0, `InitCacheSystem_cll` and `SwitchOffCacheSystem_cll`, and
  finally `SwitchOffErrStop_cll` (`Template/loop_material/StandAlone/SubProcesses/MadLoopCommons.inc:35-114`).
  CutTools takes two
  numerator callbacks in every call, `num(q(0:3),res)` in `complex*16` and `mpnum` in `complex(kind=16)`,
  and calls the second only for `CTMODE` 4 and 5. They have no context argument, so the shim keeps the
  current coefficients and rank in module variables, and CutTools cannot run on several threads at once.
  The shim evaluates the polynomial at −q, as `loop_num.inc:39,113` do, in `real*8` or `real*16`; the
  `real*16` coefficients must be set before the `CTMODE=4` call.
- IREGI, Golem95 and Samurai (3, 4, 5) are Fortran too and outside the default list. An mg7 output does
  not have them: a `MLReductionLib` that lists them loses them when the run starts. MadLoop drops
  libraries that are not compiled in without a message (`loop_matrix_standalone.inc:716-726`); the driver
  warns. One that lists no available library stops the run with a message, as in MadLoop (`:727-729`).
  Each would need a shim of its own (Samurai takes a numerator callback like CutTools, IREGI and Golem95
  their own tensor interfaces) and its limits in `DETECT_LOOPLIB`, and their roles are covered: tensor
  reduction by COLLIER and TIRust, OPP reduction by Ninja, NinjaRS and CutTools. Golem95 and Samurai are
  in today's outputs only when installed; IREGI ships with MadGraph (`vendor/IREGI`) and is built into
  every Fortran loop output (`loop_exporters.py:2309`), so a run that lists it loses an option that the
  Fortran output has. Porting one later is one more shim.

What the driver copies from `LOOP_<n>` and the interfaces:

- **library per group:** `CHOOSE_LOOPLIB` with `DETECT_LOOPLIB` (`TIR_interface.inc:504-624`,
  `MadLoopCommons.inc:379-701`) takes the next library of `MLReductionLib` for a group the current one
  cannot do. Limits: CutTools rank ≤ N (N+1 with an HEFT vertex and spin ≤ 3) and N ≤ 10; Ninja rank ≤
  N+1 and rank < 20; COLLIER's DD branch N ≤ 6 and rank ≤ N (no limit on the default COLI branch);
  NinjaRS rank ≤ N+2; TIRust N ≤ 6 and rank ≤ 6;
- **loop-direction test:** `SWITCH_ORDER` (`TIR_interface.inc:355-407`) for Ninja, NinjaRS and TIRust;
  CutTools reverses internally; COLLIER's internal test (above);
- **q → −q**, each library in its own place: Ninja and NinjaRS negate the odd-rank coefficients
  (`CT_interface.inc:768`, `NINJARS_interface.inc:104-105`), CutTools evaluates the numerator at −q,
  COLLIER negates the odd-rank tensor integrals (`COLLIER_interface.inc:407-413`), TIRust applies the sign
  inside the bridge;
- **kinematics:** the loop momenta are prefix sums that keep the residual sum of `PL` on the first line
  (`CT_interface.inc:708-713`); invariants within `OSThres` (1e-8) of an on-shell value are set to it
  (`BUILD_KINEMATIC_MATRIX`, `CT_interface.inc:163-233`, and COLLIER's `MomInv`,
  `COLLIER_interface.inc:302-321`). A momentum-conservation failure flags the lane: today `CTLOOP`,
  `NINJA_LOOP` and `TIRLOOP` stop the program (`CT_interface.inc:91-105`, `:719-733`;
  `TIR_interface.inc:206-220`), NinjaRS and TIRust flag the point;
- **scales:** CutTools takes `LSCALE = sqrt|(p1+p2)²|` and μ_R; Ninja, NinjaRS and TIRust take μ_R²;
  COLLIER sets μ_UV² = μ_IR² = μ_R² per event (`COLLIER_interface.inc:212-215`);
- **poles:** COLLIER computes them from up to three more `TNten_cll` calls with shifted Δ values
  (`COLLIER_interface.inc:336-399`, `:414-424`), NinjaRS and TIRust from a pole selector
  `max(0, LoopPoleMode)`. An FKS run does not ask COLLIER for them (`BinothLHA.f:168-174`), but
  `check_poles` does (it sets `force_polecheck`, `check_poles.f:78`), so the driver keeps that path, with
  the main cache off (D3). `BinothLHA` reads the library from the return code's last digit and counts the
  pole check as passed for a point that COLLIER reduced without its poles (digit 7) unless
  `force_polecheck` is set (`BinothLHA.f:388-391`); when the average pole is zero it counts it as passed
  even then (`:392-394`). The driver returns the same digits;
- **Ninja's integral cache:** MadLoop clears it at the start and end of a call
  (`loop_matrix_standalone.inc:1118-1120`, `:2237-2240`, both under `AUTOMATIC_CACHE_CLEARING`, on by
  default, `:306-308`) and before each rotated point (`:1158-1163`). The driver clears it before each
  lane, so the two passes of a lane share it as today and lanes never do (their kinematics differ);
- **tensor-integral libraries** (COLLIER, TIRust): the driver contracts the integrals with the
  coefficients (`TIR_interface.inc:316-334`) and keeps them per group and `CTMODE` for the point
  (`:241-315`);
- **output:** `2·Re(…)/(16π²)` per group. A library failure, a non-finite value or Ninja's
  `UNSTABLE_KINEMATICS` marks the lane unstable, as `FPE_IN_DP_REDUCTION` does today (`ACC = 1`,
  `loop_matrix_standalone.inc:2051-2055`).

### D3. COLLIER's global cache within a flavour row

In a default run COLLIER is a fallback. `MLReductionLib` is `6|7|1` (`8|6|7|1` when NinjaRS is installed,
`madgraph/loop/loop_exporters.py:334-347`), so COLLIER reduces a point only after Ninja fails the
loop-direction test (`loop_matrix_standalone.inc:2093-2123`), and with NinjaRS installed only after
NinjaRS, its compensated retry (`:2057-2091`) and Ninja have failed. It also reduces any loop group that
Ninja refuses: rank above the number of loop propagators plus one, or rank 20 and above (`DETECT_NINJA`,
`MadLoopCommons.inc:533`; `CHOOSE_LOOPLIB` then takes the next library, `TIR_interface.inc:605-622`).
In QCD the rank stays within that bound, so D3 concerns only the lanes that fail the stability test:
about 0.04 % of the e⁺e⁻jj production points (0.05 to 0.06 % in the profiling runs) and 0.005 % of the
t t~ j production points in Step 0. A model whose loops exceed the bound (an EFT vertex with
derivatives, say) sends those groups to COLLIER at every point; with NinjaRS installed, NinjaRS takes
them up to rank N + 2 and COLLIER the rest. A point of such a model that needs the rescue then stops
the run, unless NinjaRS or TIRust is in `MLReductionLib` with its quadruple-precision mode: CutTools (rank
≤ N, N + 1 with an HEFT vertex) and Ninja (rank ≤ N + 1) cannot reduce those groups
(`TIR_interface.inc:598-601`). The C++ driver keeps that behaviour.

COLLIER's global cache identifies each tensor-integral call by its position in the event. A cache counts
the calls in its first event and compares their arguments in its second; from then on it reads and writes
results by position and no longer looks at the arguments (COLLIER 1.2.9, `cache.F90`, `InitCache_cll` and
`ReadCache`). Every event of one cache must therefore make the same calls in the same order. K18 gives each
virtual flavour row its own cache set because the flavour masks make the sequence depend on the row. The
C++ driver keeps that rule and makes it explicit:

- each lane that reaches COLLIER is one COLLIER event: `SwitchOffCache_cll` on the previous lane's main
  cache, `SwitchOnCache_cll` and `InitEvent_cll` on the main cache of this lane's set, then the lane's
  μ², Δ values (`SetMuUV2_cll`, `SetMuIR2_cll`, …), as `COLLIER_interface.inc:199-215` and `:615-621`
  do. The set is that of `(process, flavour row)` when the virtual has a flavour mask, that of the
  process otherwise. The switches only set a mode flag, so changing rows lane by lane costs nothing;
- a row's sequence is one `TNten_cll` per active loop group, in the order of `loop_CT_calls` (a group's
  tensor integrals serve all its squared orders), and the same again with the loop direction switched
  when `COLLIERUseInternalStabilityTest` is false. It does not depend on the helicity (MadLoop keeps it
  helicity-independent in the squared-amplitude mode: `COLLIER_interface.inc:671-676`). The pole
  evaluations are not part of it: MadLoop makes them with the main cache off (`:337-399`), and an FKS run
  does not make them (`BinothLHA.f:168-174`);
- COLLIER keeps the current cache, the position counter and the value array in module variables
  (`cache.F90:55-69`): all calls of one lane end before the next lane's `InitEvent_cll`, and one process
  drives COLLIER from one thread. The value array (`CacheVals`, `Valspointer`, `cache.F90:59-60`) is
  shared by all caches. A cache writes no values in its first two events (`WriteCache` writes only in
  modes 0, 3 and −1, `:1502-1600`), and from its third event on the array is reallocated at every event
  (`:1115-1119`, `:1206-1208`, `:958-960`): the global cache reuses sub-integrals within one event only,
  and a cache set carries its call map (`CachePoint`) from event to event, not values. That is why one
  lane must be one COLLIER event;
- the cache numbering of K18 (`((UNIQUE_ID-1)*MAXCOLLIERSLOTS+SLOT-1)*N_CACHES+k`) is reused for the main
  cache only. With `COLLIERUseCacheForPoles` on and the poles computed, MadLoop calls `InitEvent_cll` on
  k = 1, then 2 for the UV pole and 3 and 4 for the IR poles (`COLLIER_interface.inc:199-210`), and
  COLLIER sends every later call to the cache of the last one (`cache.F90:941`). That cache is off except
  during the double pole, and then still uninitialised (mode −99), so read from the code no global cache
  works in such an event, the main one included. An FKS run computes no COLLIER poles
  (`BinothLHA.f:168-174`): only k = 1 is initialised, and the option changes only the numbering. The pole
  caches are not ported;
- the cache system is reset on MadLoop's triggers: a change of the pole mode or flags, of `SQSO_TARGET`,
  `COLLIERMode`, `CTModeRun` (without the internal test) or the stability-test settings, a change of
  `USERHEL` when the loop filter is on (`UseLoopFilter`, off by default), or an event whose call count
  differs from the first one's, except half the count with rotations and no internal test
  (`COLLIER_interface.inc:142-198`, `:180`, `:639-697`).

With COLLIER only a fallback, few caches ever work: at 0.04 % of the calls (1 245 of 3.09 M in grouped
e⁺e⁻jj production), spread over 100 channel jobs and, in a four-quark channel, 10 rows, few
`(process, row)` caches reach their third event, where reading by position starts, and fewer their 14th,
the first fully optimised one
(`nopt` = 10, `cache.F90:219`, `:947`). An unused set costs only bookkeeping (K18), so the cache stays on
by default, as in MadLoop: it matters where COLLIER reduces every point (loops of rank above N + 1).

Check: pages with rows alternating lane by lane and the global cache on, for at least 14 COLLIER events
per row, give the results of each lane alone with `COLLIERGlobalCache=0`. K18's
`test_collier_cache_sets_follow_the_virtual_flavour_row` checks only the cache numbers, against a fake
COLLIER. In a validation harness that links MadLoop and the C++ driver into one process, only one of
them may call `InitCacheSystem_cll`, and their cache numbers must not overlap.

## Proposed design

The port keeps MadLoop's algorithm: the same vertices, monomial order, loop groups and reductions, and
its stability rules with four changes: a momentum-conservation failure flags the lane instead of stopping
the program (D2), the rotation tests are refused (piece 4), IREGI, Golem95 and Samurai are not available
(D2), and the output test is `std::isfinite` instead of MadLoop's NaN test (D1). It changes the evaluation
order (depth-first recursion, the terminal update and the trace in one routine, an updater per vertex,
each chain prefix computed once where its flavours allow it) and the layout: every quantity becomes a
vector over events (`cxtype_sv`), as in the MadMatrix tree kernels. These change the rounding only, so
the coefficients can be compared per loop group to 1e-12, and the stability decisions agree except near
the threshold (D1).

### Pieces

1. **Loop vertices in C++ (ALOHA).** A MadMatrix loop-vertex writer: the `SplitCoefficient` expression of
   the Fortran loop writer, written into `COEFS[MAXLWFSIZE][VERTEXMAXCOEFS][MAXLWFSIZE]` of `cxtype_sv`.
   Written in terms of `fptype` and `cxtype_sv`, like the tree kernels, so the same source builds with
   `FPTYPE=d` and `FPTYPE=dd` (D1). The tree vertices of the Born and the counterterms need no new
   writer: R2 and UV vertices, two-point ones included, are ordinary UFO Lorentz structures
   (`models/loop_sm/lorentz.py:14-87`, besides the base structures they share with the tree vertices),
   but the MadMatrix writer has never generated them, so this is checked on `loop_sm` first. Their
   couplings need MadMatrix forms (today's `nlo_real` model copy drops them), with the μ_R-dependent ones
   recomputed per event (piece 5). The UFO functions they use, `COND`, `reglog` and `mdl_complexi`, are
   not defined in MadMatrix's C++ today (`madmatrix/model_handling.py:1857-1859`).
2. **Polynomial kernels.** `UPDATE_WL_<ra>_<rb>`, `MERGE_WL`, `ADD_COEFS` and the monomial tables of
   `polynomial.f`, generated in C++ by the code that writes them in Fortran today
   (`madgraph/various/q_polynomial.py`), with the same monomial order. `CREATE_LOOP_COEFS` and
   `INVERT_MOMENTA_IN_POLYNOMIAL` are written by hand today (`loop_optimized/polynomial.inc:5,98,140`),
   and so is their C++ form. Today's Fortran already has faster forms that the port keeps in C++ form:
   - the terminal updater `DP_TERMINAL_WL_<r>_1` (r = 1, 2, 3), which fills only the diagonal that the
     trace reads (234 of the 793 loop wavefunctions of g g > t t~ g). In Fortran it needs a check that
     each selected wavefunction is read only by the trace: the rendered consumer proof
     (`madgraph/loop/dp_terminal_proof.py`) for standalone outputs, a cheaper selection check for the FKS
     virtuals (`export_fks.py:6242`; `loop_exporters.py:2903-2942`, `:2976-2981`), and IEEE guards written
     with the updater (`q_polynomial.py:593-686`), so that it raises the same floating-point flags as the
     dense updater. In C++ the last update and the trace become one routine that writes the loop
     polynomial directly;
   - the updaters that skip zeros: the quadruple-precision updaters skip zero spin blocks of the vertex
     at run time, in their expanded form (`q_polynomial.py:1002`) and, when the vertex loop comes first,
     their compact one (`:705`); in double precision the compact updaters (rank 2 or more times rank 1)
     skip zero vertex coefficients one at a time. In C++ the zero blocks of each ALOHA loop routine are
     known when the code is generated, so each ALOHA loop routine and rank gets its own updater with those
     blocks left out.
3. **Numerator kernel.** One generated include per virtual (the analogue of `EvaluateDiagrams.inc`) with,
   in MadLoop's order:
   - the external wavefunctions for one helicity, the same in every lane of the page, as MadLoop builds
     one helicity at a time (decided by the user on 2026-12-22: no per-lane helicity), and the Born and
     counterterm amplitudes;
   - the counterterm colour sum;
   - the loop-wavefunction recursion in depth-first order. Each loop wavefunction has one parent, so this
     order keeps only the path from the cut to the current vertex alive (see "Memory and work per event"
     in Step 0). A chain prefix that reads no loop flavour is computed once per helicity, as in the
     ungrouped output; one that reads loop flavours (a W in the loop, say) is computed once per distinct
     flavour seed, which is why the Fortran writer rebuilds per closing fermion
     (`helas_call_writers.py:2446-2450`). The generator decides which by comparing the couplings each
     prefix reads, so the repeated writes of the grouped Fortran writer that read the same flavours (all
     of them in the 17 grouped virtuals with repeats) are not reproduced;
   - the closing of each loop with the colour-weighted conjugate Born amplitudes, accumulated into the
     coefficients of its loop group;
   - per-lane flavour: masks (K16 rules: a loop's contribution and a group's reduction are guarded by the
     lane's row), the loop-line flavours (`LOOP_FLAVOR`) and the couplings that depend on them
     (`GET_FLV_COUPLING_VALUE(…, LOOP_FLAVOR(n))`, 48–66 loop-vertex calls in each grouped e⁺e⁻jj
     virtual), as `flv_lane_coupling` does for trees, and the `BROKEN_SYM` factor.
   The kernel is called for one helicity at a time and accumulates into the coefficients. For a helicity
   sum (the pole-check calls, rows with fewer than `NHelForMCoverHels` independent helicities, decays),
   the driver calls it for each helicity and reduces once, as MadLoop does; with MC over helicities, the
   lanes of a page share the drawn helicity, so the queue fills pages by helicity as well. The coefficients of a page are stored per
   loop group as `[coefficient][lane]`, so that a reduction batched over lanes (pyAmpliCol's NinjaRS
   shares one call among lanes with the same number of denominators and rank, `v2_reduce.rs:14-19`) can
   come later in the driver alone, without changing the generated kernel or the UMAMI keys.
4. **Driver.** A generic C++ runtime (not generated) that takes a page of events and keeps MadLoop's order:
   the Born `ANS(0,*)` from the user's momenta, the dd `IMPROVE_PS` rounded to double (D1), the numerator
   kernel, then for each lane: reduction of each active loop group with the first library in
   `MLReductionLib`, the loop-direction test (`CTMODE=2`), the fallback libraries (with NinjaRS's
   compensated retry), and the dd rescue of D1 for the flagged lanes (batched). It copies the per-group
   rules of D2. Same return codes, accuracies and `MadLoopParams.dat` keys as MadLoop, and the same
   helicity filter files (`HelFilter*.dat`), so the FKS driver's MC over helicities is unchanged. The
   rotation tests (`NRotations_DP`, `NRotations_QP` > 0) are refused with a message until someone needs
   them, as the user decided on 2026-12-22 (rather than porting them in step 4). Each rotation
   evaluates the point again in a rotated frame, with every cache cleared: the
   numerator and one reduction in the basic mode (`loop_matrix_standalone.inc:1944-1966`, label 200 at
   `:1158-1163`), about 60–75 % of a call by the shares of Step 0. Both are 0 in the card, and no NLO code
   sets them: only madevent's loop-induced runs set `NRotations_DP` = 1
   (`madgraph/interface/madevent_interface.py:3629-3636`), and mg7 refuses loop-induced processes.
   MadLoop itself turns them off for a spin-2 external particle at a given helicity (`:834-846`) and with
   manual cache clearing (`:673-680`), and they report spurious instabilities for a polarised particle at
   rest (`boost_to_frame.f:487-495`). They are refused rather than ignored because a user who sets them
   asks for a stricter test, and ignoring them would quietly give a looser one. Porting them later
   changes only the driver: rotate the lanes' momenta, run the same kernel again, clear the caches, and
   handle COLLIER's half-count case (D3). MadLoop writes the filters itself: its check phase evaluates
   the first points with every helicity and writes `HelFilter.dat`, or one per virtual row
   (`loop_matrix_standalone.inc:765`, `:895-898`, `:1050-1059`), and `LoopFilter.dat` only with
   `UseLoopFilter`, off by default
   (`:905-941`, `:1061-1062`); `check_poles` runs it before the run, and `BinothLHA` reads
   `HelFilter_<row>.dat` itself (`BinothLHA.f:426-428`). With no generated Fortran the C++ library needs
   its own check phase, with its own numerator, writing the same helicity files.
5. **Interface.** A UMAMI extension, agreed with Phase 3c (one minor bump for both, or two). UMAMI 1.5
   already has the momenta, `UMAMI_IN_G_STRONG`, `UMAMI_IN_FLAVOR_INDEX` and `UMAMI_IN_HELICITY_INDEX`,
   which MadMatrix libraries accept (`backend/simd/umami.cc:438-440`), and `UMAMI_META_LOOP_SCHEME`
   (`umami.h:97-98`), which no library returns yet. New:
   - a μ_R input. `UMAMI_IN_SCALE` is the factorization scale of custom PDF functions, and MadMatrix
     refuses it. μ_R also enters the UV counterterm couplings (`reglog(M**2/MU_R**2)` in
     `models/loop_sm/CT_parameters.py:52-151`), while `G2COUP` recomputes the event-dependent couplings from
     G alone (`cpp_model_parameters_h.inc:238-252`), so the kernel needs a per-event update of those
     couplings too;
   - the flavour index of the virtual's own rows: `BinothLHA` passes `VIRTUAL_FLAVOR_INDEX_D(nFKSprocess)`
     (`BinothLHA.f:121`), an index into the rows of the virtual directory, not the Born's. In the grouped
     e⁺e⁻jj channel `P0_QQ_QQemep` it takes the values 1, 3, 5, 9, 11, 13, 15, 17, 19 and 27 of 27;
   - a "sum" value for the helicity index, per event: today the index must be in `[0, ncomb)` or the call
     fails (`backend/simd/umami.cc:637-644`);
   - outputs: the finite part and the two poles per squared order (an ε-power axis), the accuracy and the
     return code per event, and a debug output with the coefficients per loop group, for the validation
     and for an external reduction;
   - metadata for the virtual's own squared orders: `umami_get_meta` takes no handle and describes one
     order list per library (`umami.h:85-90`, `:210`), so a virtual inside the Born library needs its own
     keys, or a library of its own;
   - on CUDA and HIP, MadMatrix returns `UMAMI_OUT_SQUARED_ORDERS` only for a process with one squared
     order (`backend/gpu/umami.cc:618`, `:802-803`; `:595` limits `UMAMI_IN_G_EW` the same way); a GPU
     virtual with several needs that limit lifted;
   - the other MadLoop entry points that the FKS side calls: `get_nsqso_loop`, `get_answer_dimension`,
     `GETORDPOWFROMINDEX_ML5` and `ML_GET_RET_CODE_LIBRARY` (metadata), `set_forbid_hel_doublecheck`,
     `FORCE_STABILITY_CHECK` and `COLLIER_COMPUTE_UV_POLES`/`_IR_POLES` (options), in `BinothLHA.f`
     (`:59-60`, `:157-173`, `:191`, `:561`) and `check_poles.f` (`:80`, `:162`); `check_sudakov.f` and
     `check_sudakov_angle2.f` use the metadata and options too (`:227-228`, `:322-324`, `:646-647` and
     `:230-231`, `:325-327`, `:676-677`) and call `SLOOPMATRIX(HEL)_THRES_FLAVOR` directly (`:633`,
     `:742`, `:969` and `:663`, `:772`, `:999`).
   The boundary stays double, and the dd rescue runs behind it, in its own library (D1). Library: next to
   (or inside) the Phase 3c Born library of the same Born, with the same helicity map. The virtual is
   always built in `FPTYPE=d`, with its dd rescue library, whatever precision the run's tree libraries
   use: a virtual in `f` or `m` would fail MadLoop's stability test far more often.
6. **FKS side.** `BinothLHA` keeps its logic (helicity choice, pole check) and calls the bridge instead of
   `SLOOPMATRIXHEL_THRES_FLAVOR`; the virtual trick stays in the FKS driver, which draws it per point
   (`fks_buffered.f:1658`, `fks_singular.f:7258`). Batched requests go through the 3c prefetch queue
   (waits for 3c), which must settle per lane before the call what is decided inside the call today: the
   driver's virtual-trick draw (the plan's design point 4), and `BinothLHA`'s helicity pick and the row's
   pole-check state (`virtual_flavor_checked`, `BinothLHA.f:177`, `:529`). The first call of a row is a
   summed pole-check call whose result decides the state, so lanes of a row that is not checked yet wait
   for that call. A page can then hold summed lanes (pole-check calls, rows with fewer than
   `NHelForMCoverHels` independent helicities, decays) and one-helicity lanes, whose helicity loops
   differ: the queue fills pages by mode, and the one-helicity pages by helicity. In fixed order a grouped channel calls the virtual once per Born
   flavour configuration at each point (`driver_mintFO.f:674`). Those calls could share a page, one lane
   each, but where the rows' flavour masks differ a mixed page runs the loop diagrams of every row in it,
   so the queue fills pages by set of loop diagrams: three sets in each four-quark e⁺e⁻jj class, one
   elsewhere. A four-quark point makes 10 calls spread over those 3 sets, so a 16-lane page of one set
   needs the calls of about 5 points: the queue must be deep enough for that.

### What the C++ virtual covers

The C++ virtual covers what MadLoop's optimized output does for the NLO processes of the plan's validation
set: QCD corrections, massive loops, flavour grouping, one or several squared orders, and the reduction
libraries of D2. Phase 3e's rule applies to the rest: what MadMatrix cannot evaluate is refused when the
output is written, with a message that points to `--me_exporter=fortran`. Each case below is ported,
checked, refused or dropped with a warning. Step 2 settled the list, as each case below says ("Steps 1
and 2: results"):

- EW and mixed QCD-EW corrections: several squared orders, Majorana and complex-mass loops. The CPU
  driver handles several squared orders as MadLoop does; the GPU build needs the limit of piece 5 lifted.
  The complex-mass scheme puts complex squared masses into the reduction calls: MadLoop passes them
  (`M2L`, `helas_loop_amplitude.inc:38`, `:142`; `:131-132` flag them for the choice of library), and the
  C APIs of NinjaRS and TIRust take them (`ninjars.h:30`, `tirust.h:63`); the Ninja and COLLIER calls of
  the driver are checked on such a process. Step 2 checked the numerator for EW and mixed loops with
  two squared orders (u u~ > e⁺e⁻) and for complex-mass loop vertices (u u~ > t t~). Two parts are not
  ported, and the generator raises on both: massive tree propagators in the complex-mass scheme, and
  Majorana loops;
- models with loops of rank above N + 1 (EFT vertices with derivatives): Ninja refuses those groups, so
  COLLIER (or NinjaRS) reduces them at every point, which D3 allows. Step 2 checked rank N + 1 (HEFT,
  g g > x0 g, rank 5). Above N + 1 is not checked, since no model with such loops was at hand;
- loop-induced processes, which use MadLoop's amplitude-level reduction (`AmplitudeReduction`), not the
  squared-amplitude mode ported here: refused when the output is written. The plan's P9
  (`g g > z z [noborn=QCD]`) then has no mg7 output, while the revision's gate G7 asks that the mg7
  output of every process of the validation set hold no generated Fortran matrix element: the plan has to
  exempt P9 from G7 as a documented refusal, or have the amplitude-level mode ported too (change 10);
- polarised NLO processes (the plan's P10, `p p > w+{0} j [QCD]`): MadLoop restricts the helicity table to
  the requested polarisations (`loop_exporters.py:4261-4269`), and the C++ kernel takes the same table;
  the run card's beam polarisation is not applied in `Template/NLO`, so there is nothing more to port.
  Step 2 checked u d~ > W⁺(0) g;
- MadLoop's density-matrix mode (`GET_DENSITY`, `improve_ps.inc:1-9`) is not used by the FKS virtual and
  is not ported;
- `MadLoopParams.dat` options outside the default path: the rotation tests (refused, piece 4) and the
  libraries an mg7 output does not have (dropped with a warning, D2). Both are handled when the run
  starts, since the driver reads `MadLoopParams.dat` then, as MadLoop does.

On GPU, the numerator kernel runs on the device and the reduction on the CPU cores: Ninja, NinjaRS,
COLLIER and CutTools are CPU libraries, and COLLIER and CutTools keep their state in module variables, so
their calls are serialised within a process (D2, D3). The coefficients cross over once per event: 274 kB
for g g > t t~ g, about 11 µs at 25 GB/s, against milliseconds of reduction. A GPU virtual therefore pays
off only as far as the CPU cores keep up with the reductions.

### Validation

The brief's criteria, with the definitions this note proposes:

- **Coefficients per loop group, 1e-12 relative,** per lane and squared order, in a group norm: the
  coefficient of a rank-r monomial is scaled by √ŝ^r, so that all ranks have the dimension of the rank-0
  one, and the criterion is max over the group of the scaled |c_C++ − c_ML| divided by the max of the
  scaled |c_ML|. A per-coefficient ratio fails wherever a coefficient cancels to almost zero, and an
  unscaled norm lets the ranks with the largest numbers hide the others. Step 2 showed that MadLoop's
  double-precision coefficients miss 1e-12 against its own quadruple-precision ones in the groups that
  cancel (g g > t t~ g, "Steps 1 and 2"), so the criterion is applied against those, not double against
  double.
- **Finite part and poles per point, 1e-9,** or, where it is larger, the difference that the point's
  conditioning allows. The reduction amplifies a relative change δc of the coefficients by at most about
  ACC/u (u = 1.1e-16; ACC, MadLoop's accuracy estimate, is the spread of two reductions of the same
  coefficients, so ACC/u is an upper estimate of the amplification; where COLLIER reduced, ACC is
  COLLIER's internal estimate, and the bound is looser). Correct C++ coefficients differ from Fortran's by
  rounding, so a point with ACC = 1e-8 can miss 1e-9 by far. The per-point bound is therefore
  F × (ACC/u) × δc, with δc the group-norm difference measured at that point and F a safety factor fixed
  on the first process; the distribution of |ΔV|/(|V| (ACC/u) δc) is reported. Step 2 uses a tighter
  bound with no factor: 1e-9, or ACC itself where larger, and every point of step 2 stayed within 0.07
  of it ("Steps 1 and 2").
- **Unstable points.** Definitions, per call: *unstable* when the double-precision result, after the
  fallback libraries, misses the threshold, so the point goes to the rescue; *rescued* when the rescue's
  result meets it; *unreduced* when the rescue misses it too (return code with H = 4). The comparison is
  paired: the same points through MadLoop and the C++ virtual, so the only differences are the points
  that change side, and each of those must lie near the threshold, within a factor 10 of it. A run with a
  tighter `PrecisionVirtualAtRunTime` supplies enough unstable points; comparing two fractions from
  independent samples would need about 2 × 10⁵ points per ±10 % at the e⁺e⁻jj fallback rate.
- **Rescued values.** The dd coefficients, read through D1's validation entry point, agree with MadLoop's
  `real*16` ones per loop group to about 1e-27 (the margin of the 1e-12 criterion, about 10⁴ rounding
  units, at the dd unit 2⁻¹⁰⁶ ≈ 1.2e-32, with dd's looser per-operation bounds), and the rescued finite
  parts and poles agree within the same per-point bound as above, with the rescue's accuracy and unit,
  or to double rounding where that is larger.
- **Helicity filters.** Steps 1 to 3 read MadLoop's `HelFilter*.dat`; the C++ check phase of step 4 is
  then compared with MadLoop's on the same points and must write the same files.
- **Processes:** t t~ j and e⁺e⁻jj, grouped and ungrouped, including a four-quark class with two masks;
  p p > t t~, for a row that sums its helicities at every call: u u~ > t t~ has only 3 independent
  helicities, fewer than `NHelForMCoverHels`, so `BinothLHA` switches it to the sum (`BinothLHA.f:483-493`;
  in t t~ j and e⁺e⁻jj every summed call of Step 0 is a pole-check call), and it is the process of D1's
  rescue measurement; g g > t t~ g with COLLIER forced as first library, for
  massive loops in COLLIER and its cache (D3); a process with several squared orders; one in the
  complex-mass scheme; a Majorana loop, if ported; one HEFT process (rank N + 1 groups, with the HEFT
  model, which is downloaded); a grouped process with a W in the loop, whose chain prefixes read loop
  flavours (piece 3), such as the plan's P5 or `p p > w+ [QCD]`; and a model with loops of rank above
  N + 1, if one is available.
- **The plan's own checks,** once the virtual is in the FKS run (after 3c): FO prefetched against
  unbatched byte-identical, cross sections against the Fortran virtual, and MC@NLO.

Of the brief's three criteria, the work before 3c meets two in full and one in part: the coefficients
per loop group, through the standalone harness; the finite part and poles per point, through MadLoop's
own reduction fed with the C++ coefficients (the hook of step 2), except at the points that go to the
rescue, which wait for the dd rescue of step 4; and the fraction of unstable points in double precision,
which the rescue does not change.

### Size

What the port replaces, at `c15f9b2768`:

- the MadLoop run-time templates that the driver rewrites: `loop_matrix_standalone.inc` (3 409 lines),
  `CT_interface.inc` (1 117), `improve_ps.inc` (1 124), `COLLIER_interface.inc` (725),
  `mp_compute_loop_coefs.inc` (719), `TIR_interface.inc` (668), `TIRUST_interface.inc` (379),
  `NINJARS_interface.inc` (282), `helas_loop_amplitude.inc` (235), `polynomial.inc` (161), `loop_num.inc`
  (147), all in `madgraph/iolibs/template_files/loop_optimized/`, and, in
  `Template/loop_material/StandAlone/SubProcesses/`, `MadLoopCommons.inc` (802), `MadLoopParamReader.f`
  (502) and `MadLoopParams.inc` (36): about 10 300 lines of Fortran, much of it the double and quadruple
  copies of the same code;
- the writers that the generator side mirrors: `q_polynomial.py` (1 397 lines), the Fortran loop writer of
  ALOHA (`ALOHAWriterForFortranLoop` and its quadruple twin, `aloha_writers.py:1616-1890`, 275 lines),
  and the loop parts of `loop_exporters.py` and `helas_call_writers.py`.

Generated code per process, for g g > t t~ g today: `coef_construction_1.f` 4 067 lines, `polynomial.f`
6 166, `loop_matrix.f` 3 491, `helas_calls_ampb_1.f` 1 111, `loop_CT_calls_1.f` 788,
`helas_calls_uvct_1.f` 235, and the quadruple-precision copies (`mp_coef_construction_1.f` 5 003,
`mp_helas_calls_ampb_1.f` 1 166, `mp_compute_loop_coefs.f` 469, `mp_helas_calls_uvct_1.f` 220):
22 700 lines and 2.1 MB of objects (2.3 MB with the other objects of the V directory). In C++ the
per-process part is the numerator include (what `coef_construction_1.f`, `helas_calls_ampb_1.f` and
`helas_calls_uvct_1.f` hold today, 5 400 lines here, plus the counterterm colour sum) and the group table
of D2; the polynomial kernels are templates shared by every process, and the rescue is the same source
built with `FPTYPE=dd`. Each SIMD backend and the dd build compile that include once more. Step 2
measured the scalar compile ("Steps 1 and 2"): 54.5 s for g g > t t~ g against 6.0 s for the Fortran it
replaces, and 21–31 s for the e⁺e⁻jj virtuals. The largest
processes will likely need their GPU kernel split: an MG5 3.7.0 export of gg→tt̄gg has 2 459 loop groups
(1 168 in MadLoop's paper, DESIGN:2168).

Effort, for one developer, along the order of work below: steps 1 to 3, before 3c lands, about 4–7
weeks; after it, step 4 about 3–4 weeks, step 5 about 1–2 weeks, and the integration (the UMAMI keys, the
bridge, the prefetch, FO and MC@NLO) about 2–3 weeks: 10–16 weeks in all, plus machine time for the
validation runs. For comparison, the plan sizes Phase 3c, the MadMatrix Born, at 3–5 weeks. The largest
uncertainty is step 4, which rewrites MadLoop's stability logic around five libraries (Ninja, NinjaRS,
COLLIER, CutTools, TIRust).

### Order of work (after the OK)

Until Phase 3c lands, the brief allows only the numerator generation and its validation against MadLoop
in a standalone harness: steps 1 to 3. Steps 4 and 5 and the integration follow 3c, unless the user moves
them earlier.

1. C++ loop vertices (ALOHA) and polynomial kernels, checked routine by routine against the Fortran ones
   on random inputs, and timed against them (this measures the k of Step 0), with the Fortran built both
   as MadLoop builds it and at `-O3 -march=native`, so that the gain of the port is not confused with
   compiler flags.
2. Numerator kernel generation for one virtual, scalar backend, in a standalone harness that calls the
   Fortran MadLoop of the same output on the same momenta, helicity and flavour, and compares
   `LOOPCOEFS` per loop group (1e-12) and the counterterm sums. A hook in a patched `loop_matrix.f`, just
   before label 300 (`loop_matrix_standalone.inc:1520`), where the reduction starts and where MadLoop
   jumps back to reduce the same coefficients with another `CTMODE` or library, replaces MadLoop's
   coefficients with the C++ ones once per point, so
   that MadLoop's own reduction checks the finite part and the poles per point (1e-9, "Validation")
   before the C++ driver exists; the points that MadLoop sends to its quadruple-precision rescue are
   left out of that comparison. The harness takes the improved momenta from MadLoop. Then t t~ j and
   e⁺e⁻jj, grouped and ungrouped, the compile times, and the coverage list ("What the C++ virtual
   covers") is settled.
3. SIMD backends (one helicity per call for every lane, per-lane flavour), then the numerator in `FPTYPE=dd` on MadLoop's
   quadruple-precision improved momenta, checked against MadLoop's `mp_*` coefficients on the same
   points.
4. The C++ driver with the dd `IMPROVE_PS`, Ninja and COLLIER (K18 cache sets), then CutTools and the QP
   rescue (the dd library of D1), then NinjaRS with its compensated retry and TIRust, and the check phase
   that writes the filter files: finite part and poles per point against MadLoop and the unstable points
   and rescues ("Validation").
5. GPU build of the same kernel: correctness first. It speeds up a run only once the reduction also runs
   off the CPU (see "Step 0").

The UMAMI keys, the bridge, the prefetch and the FO and MC@NLO integration wait for Phase 3c.

## Steps 1 and 2: results (2026-12-22)

The code (commit `bb268f5607`):

- `madmatrix/loop_aloha.py`: the C++ loop vertices, written by the `SplitCoefficient` branch of
  `aloha/aloha_writers.py`, which now also takes the C++ loop writer;
- `madgraph/iolibs/template_files/madmatrix/backend/common/LoopPolynomial.h`: the polynomial kernels;
- `madmatrix/loop_numerator.py`: the numerator generator;
- `tests/input_files/loop_kernel_harness.py` (step 1) and `tests/input_files/loop_numerator_harness.py`
  (step 2): the standalone harnesses. They are run by hand on a MadLoop standalone output, not by the test
  suite.

### Step 1: loop vertices and polynomial kernels

The C++ loop routines and polynomial kernels agree with the Fortran ones on random inputs, in all 8 builds
of manneback jobs 12406911 (Rome) and 12406912 (CascadeLake).

Fortran time over C++ time, as a geometric mean over 112 routine and rank pairs:

| C++ build | against MadLoop's flags (`-O`) | against `-O3 -march=native` |
|---|---|---|
| scalar | 1.2–1.4 | 0.9–1.05 |
| SIMD, 4 lanes (AVX2) | 5.7–6.9 | 4.2–5.1 |

- One open item: the scalar C++ is slower than native Fortran (0.4–0.8) on the rank-0 fermion loop
  vertices (`FFV*L*_1`, `FFV*L*_2` at rank 0, `FFV1L3` at ranks 0 and 1).
- The sparse update beats the dense one.
- `-ffast-math` gains 5–10 %.

### Step 2: the numerator generator

The generator writes one header per virtual, `LoopNumerator.h`. It has three functions, each for one
helicity and one flavour row:

- `tree_amplitudes`: the external and Born wavefunctions, then the Born and counterterm amplitudes. This is
  what `helas_calls_ampb_1.f` and `helas_calls_uvct_1.f` do.
- `counterterm_sum`: the colour sum of the counterterm amplitudes with the Born ones.
- `loop_coefficients`: the loop-wavefunction recursion, depth-first, and the closings into the
  coefficients of each loop group and squared order. This is what `coef_construction_1.f` does.

The generator writes the scalar backend. The row is an argument, so one call serves one row: one row per
page until step 3 adds per-lane rows. Majorana loops are not ported; the generator raises on them.

Flavour grouping is ported as follows. Indices are 0-based, with −1 for none.

- **Flavour couplings.** Tree vertices read the `FLV_Coupling` tables through `FLV_COUPLING_VIEW`, as the
  MadMatrix Born does. Loop vertices read them through `flv_value( COUP, i, k1, k2 )`. It returns the
  table's coupling where k1's partner is k2, and zero otherwise, as `GET_FLV_COUPLING_VALUE` does.
- **Loop flavours.** They are inline expressions, with no `LOOP_FLAVOR` array. Each vertex's (k1, k2) is
  written from the flavour of its loop mother, by `_loop_flavor_mother`'s rules. A forbidden loop flavour
  becomes a select.
- **Per-seed blocks.** Where the cut is a merged fermion, each closing has a seed: the flavour of its last
  loop wavefunction, traced through the tree wavefunctions (`W[n].flv_index`). A subtree whose vertices
  read the cut's flavour is written once per distinct seed of the closings under it, as
  `{ const int LF0 = <seed>; … }`. A subtree that reads no loop flavour is written once. This is piece 3's
  rule. MadLoop's grouped writer instead rebuilds every chain per closing fermion.
  - Grouped t t~ j, e⁺e⁻j and the four-quark e⁺e⁻jj classes need no per-seed block.
  - The gluon-initiated e⁺e⁻jj classes need 4 to 16. Their loop vertices read flavour couplings (4 of
    them, 66 calls in g g > ℓ⁺ℓ⁻ q q̄).
  - g q > W⁺ q′ and g q̄ > W⁺ q̄′ need 2 each (a W in the loop).
- **Row masks.** A row mask guards a loop wavefunction together with its whole subtree: its vertex, its
  update, its children and its closings. It also guards the tree wavefunctions and amplitudes.
  - The generator asserts, along each closing's path, that every loop wavefunction and its tree mothers
    are computed for every row of the closing's mask.
  - MadLoop guards the vertex calls but not their updates (change 8). The C++ has neither those updates
    nor the prefix recomputation.

The harness (`loop_numerator_harness.py`) builds the C++ kernel and patches the MadLoop output.

- **Coefficient check.** For each point, helicity and flavour row, it runs MadLoop's own Born, counterterm
  and coefficient routines and compares them with the C++. It compares:
  - the tree part: the Born wavefunctions, the Born and counterterm amplitudes, and the counterterm sums;
  - the coefficients per loop group and squared order, in the group norm of "Validation", in amplitude
    units.
- **Wavefunctions a row skips.** MadLoop keeps their values from earlier calls, so they are filled with NaN
  in C++ and not compared.
- **`--finite`.** It runs MadLoop's whole call twice per point, cycling the rows:
  - once with MadLoop's own coefficients;
  - once with the C++ ones, put in by the hook before label 300.

  So MadLoop's own reduction and stability test check the finite part and the poles.
- **`QP=1`.** It also compares both double-precision results with MadLoop's quadruple-precision
  coefficients on the same point.

**Coefficients.** The worst group norm over points, helicities, rows, groups and squared orders:

| Virtual | Ungrouped | Grouped (all rows) |
|---|---|---|
| u u~ > t t~ | 9.7e-16 | — |
| t t~ j: q q̄, q g, q̄ g classes | ≤ 9e-15 | 7.8e-15 – 1.0e-14 |
| g g > t t~ g | 6e-12 (cancelling groups, see below) | 6.0e-13 |
| e⁺e⁻j | — | 1.7e-14 – 2.4e-14 (3 classes) |
| e⁺e⁻jj | 5.4e-14 – 8.2e-14 (3 virtuals) | 1.4e-14 – 2.9e-14 (7 classes) |
| W⁺j | — | 2.6e-14 – 5.2e-14 (3 classes) |

The tree parts agree to within 5e-15 for the wavefunctions and 5e-14 for the amplitudes, in every virtual.
Two results miss the strict double-against-double criterion:

- **g g > t t~ g, ungrouped.** The difference reaches 6e-12, in groups that cancel. Against MadLoop's
  quadruple-precision coefficients, the C++ and MadLoop's double precision are equally accurate: mean
  log10 −14.86 against −14.87, worst 1.3e-11 against 1.6e-11.
- **g u > W⁺ d, grouped.** It misses the small-group margin: 1.4e-14 of the largest group, against
  1e-14. Against quadruple precision, the worst group norm is 2.5e-14 for the C++ and 2.7e-14 for
  MadLoop.

Both differences are therefore MadLoop's own rounding. The 1e-12 criterion is read against MadLoop's
quadruple-precision coefficients, not double against double (plan change 6).

**Finite part and poles.** The criterion is per point: 1e-9, or MadLoop's own accuracy estimate of the
point where that is larger.

- **Why that bound.** The estimate is the spread of the loop-direction test, so it measures how much the
  reduction amplifies the rounding of the coefficients. The two numerators differ only by that rounding.
- **Against "Validation".** This is tighter than the bound F × (ACC/u) × δc proposed there, and needs no
  factor F.
- **Over all points.** Each point's difference stayed within 0.07 of its bound.

| Virtual | Points | Finite | 1/ε | 1/ε² |
|---|---|---|---|---|
| u u~ > t t~ | 200 | 1.9e-13 | | |
| u u~ > t t~ g | 300 | 4.5e-13 | 7.2e-13 | |
| u g > t t~ u | 300 | 6.0e-13 | 1.1e-12 | |
| g g > t t~ g | 300 | 7.0e-9 (one point, estimate 1.7e-7) | 6.1e-9 | 6.6e-13 |
| u d > e⁺e⁻ u d | 100 | 1.0e-11 | | |
| u u~ > e⁺e⁻ g g | 100 | 3.9e-10 | 2.6e-11 | 1.1e-12 |
| g g > e⁺e⁻ u u~ | 100 | 1.7e-12 | | |
| grouped e⁺e⁻j, q q̄ and g q | 160, 80 | 2.2e-13 | 2.3e-13 | 3.3e-14 |
| grouped t t~ j, q q̄ | 80 | 2.7e-13 | 7.0e-13 | 4.9e-14 |
| grouped g g > t t~ g | 80 | 7.0e-9 (the same point) | 6.1e-9 | 6.6e-13 |
| grouped g q > W⁺ q′ | 160 | 3.5e-14 | 5.6e-14 | 1.2e-14 |
| grouped e⁺e⁻jj, q q, q q̄, g q, q q̄ → g g | 60, 56, 60, 40 | 1.9e-10 | 8.2e-11 | 9.9e-12 |

No point went to the rescue in these samples, with MadLoop's coefficients or with the C++ ones.

**Unstable points, paired.** Grouped g g > t t~ g was run on 100 points with `MLStabThres` lowered to
1e-13, so that about half the points go to the quadruple-precision rescue.

- **Rescued points.** MadLoop's coefficients sent 48 points to the rescue, the C++ ones 47.
- **Return codes.** They differ at 5 points.
  - At three, the verdict changed. Where the point stayed in double precision, its accuracy estimate was
    9.2e-14, 9.3e-14 or 9.9e-14: within 10 % of the threshold.
  - At the other two, only the library that reached the threshold changed (Ninja against COLLIER). The
    final estimates were between 5.2e-14 and 9.5e-14.
- **The same at 1e-9.** With the threshold at 1e-9, the fallback libraries take every point in double
  precision, and all 150 return codes agree.

**Coverage.** Beyond QCD corrections with massive loops and flavour grouping, these virtuals pass the
coefficient check (3 points) and the finite-part check (60 points):

| Case | Virtual | Model | Coefficients | Finite part, poles |
|---|---|---|---|---|
| Polarised W | u d~ > W⁺(0) g | `loop_sm` | 2.8e-14 | 2.8e-12 |
| EW and mixed loops, 2 squared orders | u u~ > e⁺e⁻ [QCD QED] | `loop_qcd_qed_sm` | 3.7e-14 | 1.9e-13 |
| Complex-mass scheme | u u~ > t t~ [QCD] | `loop_qcd_qed_sm` | 1.0e-15 | 3.7e-14 |
| HEFT, rank 5 = N + 1 | g g > x0 g / t [QCD] | `HC_NLO_X0_UFO-heft` | 2.6e-13 | 1.3e-12 |

- **Where the models came from.** Both non-SM models were loaded from the user's PYTHONPATH (UFOMODEL),
  not from the repository.
- **HEFT against quadruple precision.** The C++ is as accurate as MadLoop's double precision: worst
  7.9e-14 against 1.0e-13.
- **The complex-mass port.** In the complex-mass scheme a loop vertex takes the complex mass of its
  outgoing line, as MadLoop passes `DCMPLX(CMASS_<mass>)`. The generator now does the same. A massive
  tree propagator in that scheme is not ported yet: the generator raises on it. u u~ > t t~ has none.

Three details of the runs:

- **Grouped e⁺e⁻j and e⁺e⁻jj had zero poles at first.** Their standalone outputs contain a loop-induced
  virtual (g g > ℓ⁺ℓ⁻ g, g g > ℓ⁺ℓ⁻ g g). For such an output, `LoopProcessExporterFortranSA.finalize`
  puts COLLIER first and switches its poles off for every virtual (`loop_exporters.py:317-329`, with
  `has_loop_induced` set by any matrix element, `:924`). The other virtuals then return zero poles. With
  the poles switched back on, they agree as in the table. An FKS output has no loop-induced virtual, so
  this concerns standalone outputs only.
- **The run that writes `HelFilter.dat`.** MadLoop's helicity check phase runs on the first points, so on
  those points the hook runs many times (33 on the first point of g g > t t~ g). There, one return code
  differed in its tens digit (236 against 216), with the same values. The filter file written with the
  C++ coefficients is identical to MadLoop's.
- **Compile times.** Measured on an Apple M5 Pro with Apple clang 21, `-O3 -ffast-math`, scalar, for the
  driver and the kernel in one translation unit:

  | Virtual | Lines of `LoopNumerator.h` | Compile time |
  |---|---|---|
  | g g > t t~ g | 17 800 | 54.5 s |
  | u u~ > e⁺e⁻ g g, g g > e⁺e⁻ u u~ | 11 600 | 30–31 s |
  | grouped e⁺e⁻jj classes | 10 600–11 900 | 21–26 s |
  | t t~ j quark virtuals | 4 300 | 5 s |
  | e⁺e⁻j, W⁺j | 600–1 400 | 2–3 s |

  The Fortran that the header replaces for g g > t t~ g takes 6.0 s at `-O` with gfortran on the same
  machine: `coef_construction_1.f`, `helas_calls_ampb_1.f` and `helas_calls_uvct_1.f` 2.2 s, and
  `polynomial.f` 3.8 s. The quadruple-precision files take another 2.1 s. So the C++ compile is about 9
  times longer, and each SIMD backend and the dd build compile it again. Step 3 measures those builds
  ("Timing on manneback"); splitting the header into several translation units, by loop group, is the
  likely remedy.

## Step 3: results (2026-12-22)

The code, on top of `bb268f5607` (steps 1 and 2), committed after the parent's review of 2026-12-23:

- `madmatrix/loop_numerator.py`: flavour rows per lane, and colour constants written exactly;
- `madgraph/iolibs/template_files/madmatrix/backend/common/LoopFlavour.h` (new): the flavour helpers
  per lane;
- `madgraph/iolibs/template_files/madmatrix/backend/common/LoopPolynomial.h`: `loop::constant( hi, lo )`,
  a constant with its low word under `FPTYPE=dd` (since step 4 `fpconstant( hi, lo )` in each backend's
  `MadMatrixFptypes.h`);
- `tests/input_files/loop_numerator_harness.py`: the SIMD and dd drivers (`--backend simd`,
  `--fptype dd`, `--xdw`), a timing mode (`--time N`), and the settings that make MadLoop's quadruple
  precision a reference (below). It builds dd at `-O2` without CompleXDW's forced inlining ("Timing on
  manneback"); the accuracy figures below came from forced builds, which give the same values. It fails
  on a NaN or an infinity among the numbers it compares, in dd mode also compares the counterterm sums,
  and writes the rational constants of its copies of the HELAS routines exactly ("The parent's review of
  step 3", below).

### SIMD backends and flavour rows per lane

The kernel computes one helicity per call, the same in every lane, as decided. Each lane has its own
flavour row:

- **Interface.** `flavors[l * nexternal + i]` is the flavour of leg i in lane l, and `rows[l]` the row
  of lane l. A scalar page and a GPU thread hold one event, so these hold one row there.
- **Flavours.** A flavour index is a `loop::flv_sv`: a vector of neppV ints on the SIMD backend, an int
  otherwise. The generated code reads the flavour of a Born wavefunction per lane (`flv_of`), looks up
  the partner tables per lane (`flv_lookup`), and builds each lane's coupling (`flv_coupling`: zero
  unless the two flavours are partners). The loop flavour of a per-seed block (`LF0`) is per lane too.
- **Row masks.** Once per call, each mask gives the lanes it keeps (`rows_keep`). A guarded call or loop
  runs when it keeps any lane (`any_lane`), and its amplitudes and its contributions to the coefficients
  are zeroed on the other lanes (`flv_select`), where MadLoop leaves them at zero. A wavefunction that it
  computes on the other lanes is read only by guarded calls, whose results are zeroed there too. A page
  of mixed rows therefore does the work of all its rows.

On the Mac (NEON, 2 lanes, `-O3 -ffast-math`), the 29 virtuals of steps 1 and 2 pass on the SIMD
backend. Each was run twice: with one row per page, and with the rows cycled over the lanes
(`MIXED_ROWS=1`). Both runs give the same worst values in every virtual.

- **Coefficients.** The worst group norms are those of the scalar backend, to rounding: 6e-16 to
  2.4e-13, and 6.8e-13 for g g > t t~ g (6.0e-13 scalar).
- **Finite part and poles.** 9 of the 29 virtuals were checked, with 20 to 100 points each: u u~ > t t~,
  g g > t t~ g (ungrouped and grouped), u u~ > e⁺e⁻ g g, grouped W⁺j, grouped e⁺e⁻j, two grouped e⁺e⁻jj
  classes, and the EW loops. All pass, with mixed rows too, and no point went to the rescue.

### The dd numerator against MadLoop's quadruple precision

In dd mode (`--fptype dd`), MadLoop and the C++ work on the same quadruple-precision inputs:

- MadLoop's `SET_MP_PS` makes the momenta precise in quadruple precision
  (`MP_IMPROVE_PS_POINT_PRECISION`), and `MP_COMPUTE_LOOP_COEFS` computes the coefficients from them.
- The C++ kernel, built with `FPTYPE=dd`, gets the same momenta and MadLoop's `MP__` couplings and
  parameters, each split into a pair of doubles.
- The bounds are those of double precision scaled by 2⁻⁵³: 1.1e-28 for the group norm, and 1.1e-30 of
  the largest group for the small groups. That is tighter than the 1e-27 that "Validation" proposed.

Making MadLoop's quadruple precision a reference took one fix in the C++ and two settings in the harness:

- **Colour constants (C++).** The colour factors of the counterterm sums and of the closings were double
  literals: a factor such as 1/3 was rounded to double, and the dd kernel agreed with quadruple precision
  to 5.6e-17 only. The generator now writes each factor as an exact fraction: two words under dd
  (`loop::constant( hi, lo )`, since step 4 `fpconstant( hi, lo )`), the same double as before otherwise.
  u u~ > t t~ then agrees to 9e-32.
- **The library of the rescue (harness).**
  - `MP_COMPUTE_LOOP_COEFS` computes in quadruple precision only when the current reduction library
    takes a quadruple-precision integrand: CutTools, Ninja, NinjaRS or TIRust, each with its
    `UseQPIntegrandFor*` option. Otherwise it computes the coefficients in double precision and copies
    them.
  - Before the rescue, `loop_matrix.f` selects the first library that has quadruple-precision tools
    (`I_LIB = INDEX_QP_TOOLS(1)`).
  - The harness called it with the first library of the card instead. In outputs that contain a
    loop-induced virtual (grouped e⁺e⁻j and e⁺e⁻jj, "Steps 1 and 2"), that library is COLLIER, so the
    "quadruple-precision" coefficients were double ones: dd differed by 6.5e-14.
  - The harness now selects the library as the rescue does. It stops if no library computes the
    integrand in quadruple precision.
- **Flavour couplings at their double values (harness, after MadLoop).**
  - `MP_GET_FLV_COUPLING_VALUE` (`aloha_functions.f:64`) returns
    `CMPLX(MCOUP%VAL(K1)%P,KIND=16)`. Its pointer `P` points to the double-precision coupling `GC_x`
    (`FLV_COUPLING`, `Source/MODEL/flavor_couplings.f`).
  - So MadLoop's rescue reads every flavour coupling at its double value, and every other coupling at
    its quadruple-precision `MP__` value.
  - The harness gives the dd kernel the same values: a second coupling table for the flavour couplings,
    filled with MadLoop's double values (`HARNESS_QP_FLAVOUR_COUPLINGS`).
    `DD_FLAVOUR_COUPLINGS=quadruple` gives the `MP__` values instead.
  - Grouped W⁺j: 4.4e-16 with the `MP__` values, 4.5e-30 with MadLoop's.

A second rounding in MadLoop remains, which the harness reports instead of reproducing:

- **Couplings added in double precision.**
  - The quadruple-precision flavour vertices `Source/DHELAS/MP_*M_*.f` declare their couplings
    `DOUBLE COMPLEX COUP1, COUP2, …`. A vertex that combines several couplings adds them in double
    precision before the quadruple-precision product, as in `MP_FFV2_3_5M_0`:
    `(-CI*(COUP2+COUP1+COUP3))`.
  - In grouped e⁺e⁻j, only the two Born amplitudes through such a vertex differ (6.6e-17); the
    wavefunctions agree to 1e-31.
  - A scratch copy of the output had its 24 `MP_*M_*.f` declare `COMPLEX*32` couplings. Against it the
    C++ agrees to 3.2e-30 (grouped e⁺e⁻j) and 9.0e-31 (grouped e⁺e⁻jj, q q class).
  - The harness prints a note when the virtual calls such a vertex.

Both roundings are made in every call alike. MadLoop's grouped rescue therefore computes, in quadruple
precision, the virtual of couplings rounded to double. For the rescue's own purpose that is harmless: the
double-precision path uses the same rounded couplings, and the instability that the rescue removes comes
from the reduction. It only stops MadLoop's grouped rescue from being a reference beyond 1e-16 relative.
D1's dd library computes its parameters and couplings in dd from the card's inputs, so it rounds
neither. Its rescued values will therefore differ from MadLoop's grouped ones by about 1e-16 relative,
times the conditioning of the point (plan change 13).

**Results.** Scalar dd, with CompleXDW's sloppy add (`S,U,2`). The "Counterterm sums" column, added
after the parent's review, gives the worst difference of the counterterm sums over helicities, relative to
the largest sum (bound 1.1e-28). The review's rerun, with plain `-O2` builds, gave the coefficient figures
of the forced builds. It also ran every virtual with the SIMD dd build (2 lanes on the Mac; 4 on Rome
before) and, where grouped, with a row per lane. These gave the scalar values, except for the small
groups of W⁺j at 4 points (below):

| Virtual | Points | Group norm | Small groups | Counterterm sums |
|---|---|---|---|---|
| u u~ > t t~ | 4 | 9.0e-32 | — | 1.4e-31 |
| g g > t t~ g | 2 | 2.4e-29 | 2.7e-33 | 8.2e-31 |
| grouped t t~ j: g g > t t~ g, g q > t t~ q | 2 | 2.4e-29, 8.5e-31 | 2.7e-33, 4.4e-33 | 8.2e-31, 9.7e-32 |
| grouped W⁺j, g q class | 4 (20) | 4.5e-30 (7.8e-29) | 1.2e-30 (2.2e-30), over the bound | 9.0e-32 |
| grouped e⁺e⁻j, g q class, patched copy | 4 | 3.2e-30 | 1.2e-31 | 4.1e-31 |
| grouped e⁺e⁻jj, q q class, patched copy | 2 | 9.0e-31 | 4.1e-32 | 2.3e-31 |
| polarised W | 4 | 3.6e-30 | — | 3.4e-30 |
| EW and mixed loops | 4 | 6.8e-30 | — | 9.9e-32 |
| complex-mass scheme | 4 | 1.3e-31 | — | 4.2e-32 |
| HEFT, rank 5 | 4 | 4.7e-29 | 1.6e-33 | 6.4e-32 (2.5e-17 before the fix) |

The accurate add (`A,N,3`) gives the same figures to within a factor 1.8.

**W⁺j and the small-group margin.** Grouped W⁺j misses the small-group margin of 1.1e-30, so the dd
check reports FAILED for it, at every number of points tried:

| Points | Group norm | Small groups, scalar | Small groups, SIMD (both lane modes) |
|---|---|---|---|
| 2 | 2.2e-30 | 1.24e-30 | 1.24e-30 |
| 4 | 4.5e-30 | 1.24e-30 | 1.58e-30 |
| 20 | 7.8e-29 | 2.18e-30 | 2.18e-30 |

The SIMD build gives the scalar values except for the small groups at 4 points. In double, W⁺j passes at
the 2 points of the coverage runs only (small groups 4.9e-15 scalar, 8.7e-15 SIMD). It misses the margin
of 1e-14 at 4 points (1.37e-14, on the scalar backend, the SIMD one and with a row per lane) and at 20
points (the same 1.37e-14, "Steps 1 and 2"): the worst point is among the first four. The groups concerned belong to the longitudinal W helicity and
are about 1e-17 of the point's largest group: what is left of a cancellation. On the same 20 points,
against quadruple precision, each result is given below in units of its own epsilon (2⁻⁵² for double,
2⁻¹⁰⁴ for dd):

| Result | Group norm | In epsilons | Small groups | In epsilons |
|---|---|---|---|---|
| C++, dd | 7.8e-29 | 1 600 | 2.2e-30 | 44 |
| C++, double | 3.1e-13 | 1 400 | 1.2e-14 | 54 |
| MadLoop, double | 8.7e-13 | 3 900 | 1.8e-14 | 79 |

The dd kernel is as accurate as the double one in its own unit, and more accurate than MadLoop's double
precision. MadLoop itself misses the margin (1.8e-14 against 1e-14), so the margin is too tight for
these groups. The bounds stay as they are, and this note records the miss. The harness's `QP=1` mode now
also prints the small groups against quadruple precision.

**HELAS under dd.** In the MadMatrix HELAS template, `vxxxxx` computes `fpsqrt( 0.5 )` in double even
under dd, because the double overload is chosen (`aloha/template_files/madmatrix/helas.h:536`,
`helas_fd.h:515`). The harness patches its own copy to `fpsqrt( fptype_amp( 0.5 ) )`. The template now
does this (plan change 14, approved by the user), which drifts one line of the IOTest golden
`IOTestFDGauge/FDgauge_madmatrix/%FD_madmatrix%src%HelAmps_sm.h`; the golden is not updated here. The rational constants of the ALOHA routines are rounded to double
under dd too ("The parent's review of step 3", plan change 16).

### Timing on manneback

Jobs 12411911 (Rome, AMD EPYC 7452) and 12411912 (CascadeLake, Xeon Silver 4214), one exclusive node each,
GCC 13.3. Both ran into the time limit in the dd builds (below); the CascadeLake job was cancelled there.

**The numerator in double precision.** Time per point and helicity of what MadLoop does for each
helicity: the Born and counterterm amplitudes, their colour sum and the loop coefficients. MadLoop is
built as its output builds it (gfortran `-O`), the C++ at `-O3 -ffast-math`, with `-march=native` for
SIMD. In brackets, MadLoop's time over the C++'s:

| Virtual | Node | MadLoop | C++ scalar | SIMD, 4 lanes (AVX2) | SIMD, 8 lanes (AVX-512) |
|---|---|---|---|---|---|
| u u~ > t t~ | Rome | 29.4 µs | 13.2 µs (2.2) | 3.2 µs (9.2) | |
| | CascadeLake | 31.4 µs | 16.1 µs (2.0) | 3.6 µs (9.1) | 4.8 µs (6.7) |
| grouped e⁺e⁻jj, q q class | Rome | 1008 µs | 325 µs (3.1) | 78.5 µs (12.8) | |
| | CascadeLake | 1221 µs | 405 µs (3.0) | 94.0 µs (13.0) | 116 µs (10.6) |
| g g > t t~ g | Rome | 2147 µs | 918 µs (2.3) | 211 µs (10.1) | |

- **A row per lane.** e⁺e⁻jj with rows 0 to 3 in the lanes (0 to 7 with AVX-512) takes the time of row
  0, the row with the most work: 78.6 µs on Rome, 94.9 µs and 116.7 µs on CascadeLake.
- **AVX-512.** Eight lanes are slower than four with AVX2 on this Xeon Silver.
- **What it means for a call.** Step 0 put the numerator at 21 % of a one-helicity virtual call in
  t t~ j and 45 % in grouped e⁺e⁻jj. A numerator 10 to 13 times faster makes those calls about 1.23 and
  1.7 times faster, close to the bounds of 1.27 and 1.80 that step 0 gave for a free numerator. The
  reduction is the rest (change 7).

**Compile times in double precision** (Rome). MadLoop's `make check` builds the whole P directory from
clean, including its quadruple-precision files; the C++ is the kernel with its driver, one translation
unit:

| Virtual | MadLoop `make check` | C++ scalar | C++ SIMD |
|---|---|---|---|
| u u~ > t t~ | 5.2 s | 6.1 s | 5.6 s |
| grouped e⁺e⁻jj, q q class | 16.3 s | 39.7 s | 46.4 s |
| g g > t t~ g | 24.1 s | 80.9 s | 88.1 s |

**The dd kernel as `madmatrix.mk` builds dd,** with CompleXDW's operations forced inline
(`-DXDW_FORCE_INLINE`). MadLoop's rescue time is that of its quadruple-precision numerator (the momenta
made precise and the coefficients), without the reduction. On Rome:

| Virtual | Build | Compile time | Kernel | MadLoop's rescue |
|---|---|---|---|---|
| u u~ > t t~ | scalar `-O1` | 86 s | 477 µs | 1872 µs |
| | scalar `-O1`, XDW `A,N,3` | 28 s | 459 µs | |
| | scalar `-O3` | 216 s | 652 µs | |
| | SIMD `-O1` | 183 s | 1124 µs | |
| | SIMD `-O3` | 299 s | 72 µs | |
| grouped e⁺e⁻jj, q q class | scalar `-O1` | 89 min | 9087 µs | 38150 µs |
| | scalar `-O1`, XDW `A,N,3` | 38 min | 7814 µs | |
| | SIMD `-O1` | 2 h | 21537 µs | |
| g g > t t~ g | scalar `-O1` | over 1 h (stopped) | | |

CascadeLake gives the same picture: u u~ > t t~ 747 µs scalar at `-O1`, 147 µs SIMD at `-O3`, against
2300 µs for MadLoop; e⁺e⁻jj 88 and 37 min to compile at `-O1`.

**The dd kernel without forced inlining** (`-UXDW_FORCE_INLINE`; `madmatrix.mk` does not define
`NDEBUG`, so CompleXDW's operations become plain `inline`). Job 12419753, on Rome with the same CPU:

| Virtual | Build | Compile time | Kernel | MadLoop's rescue |
|---|---|---|---|---|
| u u~ > t t~ | scalar `-O1` | 4.6 s | 836 µs | 1881 µs |
| | scalar `-O2` | 6.9 s | 667 µs | |
| | SIMD `-O2` | 6.8 s | 177 µs | |
| | SIMD `-O3` | 7.7 s | 249 µs | |
| grouped e⁺e⁻jj, q q class | scalar `-O1` | 30 s | 11546 µs | 37557 µs |
| | scalar `-O2` | 42 s | 12014 µs | |
| | SIMD `-O2` | 46 s | 2125 µs | |
| | SIMD `-O3` | 63 s | 2310 µs | |
| g g > t t~ g | scalar `-O1` | 47 s | 46543 µs | 137456 µs |
| | scalar `-O2` | 74 s | 48051 µs | |
| | SIMD `-O2` | 73 s | 8563 µs | |
| | SIMD `-O3` | 104 s | 11295 µs | |

Every build agrees with MadLoop as before: 9.0e-32 for u u~ > t t~, 2.4e-29 for g g > t t~ g. The
e⁺e⁻jj class gives the figures of the forced build to the last digit printed; its reference is MadLoop's
rounded one.

- **GCC and forced inlining.** Forced inlining makes each dd kernel one huge function, and GCC's compile
  time grows faster than its size: 1.5 minutes for u u~ > t t~, 1.5 hours for an e⁺e⁻jj class, over an
  hour for g g > t t~ g. Without it, GCC needs 5 to 104 s, as long as the double builds. Clang copes
  better: on the Mac it compiles the forced e⁺e⁻jj and g g > t t~ g kernels in 29 s and 70 s at `-O1`,
  though it needs 32 minutes for g g > t t~ g at `-O3`, for a kernel only 1.9 times faster. Without
  forced inlining, clang compiles e⁺e⁻jj in 25 s instead of 46 s, at about the same speed.
- **The best build.** Without forced inlining, GCC's fastest build is SIMD at `-O2`: 10.6 (u u~ > t t~),
  17.7 (e⁺e⁻jj) and 16.0 (g g > t t~ g) times faster than MadLoop's rescue numerator, and compiled about
  as fast as the double SIMD build (6.8, 46 and 73 s, against 5.6, 46 and 88 s). Forced inlining gives
  a faster kernel where GCC manages to build it: 1.3 to 1.75 times in scalar at `-O1`, and 2.5 times for
  u u~ > t t~ in SIMD at `-O3` (72 µs, against 177 µs). That build took 5 minutes for the smallest
  virtual, and none was made at `-O3` for the others. The one forced SIMD build of e⁺e⁻jj, at `-O1`,
  took 2 hours for a kernel 10 times slower than the plain `-O2` one.
- **The kernel's speed matters less than its compile time.** The dd library serves only the rescued
  points: once in 3.09 M calls in the grouped e⁺e⁻jj production runs of step 0, never in t t~ j.
- **The harness** now builds dd that way by default: `-O2`, without forced inlining, and with clang its
  scalar build without the SLP vectorizer ("The parent's review of step 3").
  `--extra-cxxflags=-DXDW_FORCE_INLINE` brings back `madmatrix.mk`'s flags.

### The parent's review of step 3 (2026-12-23)

The parent session reviewed step 3 before its commit and found no defect in the generated numerator. It
asked for five changes, all made. Three findings came out of the reruns.

- **A NaN passed the checks.** Each check keeps its largest difference with `std::max`, which returns
  its first argument when the second is NaN. A kernel that returned NaN therefore passed, and the
  driver's `-ffast-math` lets the compiler fold `std::isnan` and `std::isfinite` away. The harness now
  counts the NaN and infinite numbers among everything it compares, and fails on any:
  - the wavefunctions, amplitudes, coefficients and counterterm sums of the double check;
  - the hook's coefficients and counterterm sums, and the finite part, poles and accuracy estimates, in
    `--finite` mode;
  - the coefficients and counterterm sums in dd.

  The test reads the exponent bits, in a file of its own built without `-ffast-math`
  (`finite_check.cc`). A wavefunction that MadLoop computes and the C++ leaves at its NaN fails too.
  Injected into scratch builds of u u~ > t t~, a NaN fails every mode:
  - in one coefficient, or in one counterterm sum, it fails the double check (32 numbers counted), where
    the old verdict line still read 7.4e-16 for the group norm;
  - in one coefficient, it fails `--finite` mode (4 counted in the hook);
  - in one dd coefficient, or in the low word of one dd counterterm sum, it fails the dd check.

  An injected NaN must come from a `volatile`: under `-ffast-math`, clang folds a constant NaN away.
- **The dd check never ran `counterterm_sum`.** It now compares the counterterm sums over helicities
  with MadLoop's in quadruple precision. The bound is 1e-12 × 2⁻⁵³ = 1.1e-28 of the largest sum.
  - `MP_COMPUTE_LOOP_COEFS` computes its sum in quadruple precision but returns only its double value.
    The harness recomputes the sum as that routine does (`ML_HARNESS_MP_ANS`, after the rescue's timer),
    from the rescue's quadruple-precision amplitudes (`MP_AMPS`, `MP_AMPL`) and the colour factors.
  - The dd kernel's time now includes `counterterm_sum`: 1.8 of 558 µs for u u~ > t t~ and 33 of
    2730 µs for grouped e⁺e⁻j (Mac, scalar). The manneback dd times above leave it out, so they are 0.3
    to 1.2 % low.
- **HEFT's R2 vertex under dd (found by the new check).** The counterterm sums of g g > x0 g were first
  2.5e-17 off.
  - The MadMatrix ALOHA writer writes the rational constants of a Lorentz structure as quotients of
    double literals (`93./17.`, `madmatrix/model_handling.py:219`), which the compiler folds in double.
    MadLoop's `MP_VVS10_3_0` writes `93Q0/17Q0`.
  - `VVS10_3_0`, the R2 vertex g g x0 of HEFT, is the only routine of these virtuals with such constants.
    The coefficients do not use it.
  - The harness writes these constants exactly in its copies of the tree and loop routines
    (`exact_quotients`, the same double value), as it does for `vxxxxx`'s square root. The sums then
    agree to 6.4e-32. The product needs the fix in the writer (plan change 16).
- **The scalar wavefunction of HEFT (found by the rerun).** The first rerun of the double coverage
  failed g g > x0 g on the new test: 192 NaN in the C++ and 96 in MadLoop. These were the three
  components that a scalar wavefunction does not have, which both sides leave at their NaN. The harness
  now compares the components each wavefunction has: one for a scalar, four otherwise (`WCOMP`). The
  values compared are the same as before.
- **clang's SLP vectorizer and the scalar dd build (found by the rerun).** On the Mac (Apple clang 21),
  the scalar dd build of grouped g g > t t~ g at `-O2` took 1475 s. The SIMD dd build of the same kernel
  took 49 s, and GCC's scalar `-O2` build of the ungrouped kernel 74 s on Rome. Without clang's SLP
  vectorizer (`-fno-slp-vectorize`) the scalar build takes 63 s, and the kernel is as fast (22525 µs per
  point and helicity, against 22521 µs). `counterterm_sum`, which the dd driver now calls, is not the
  cause: the build without it was still running after 12 minutes. The harness now builds clang's scalar
  dd without the SLP vectorizer (plan change 12), which also cuts HEFT's scalar dd build from 40 s to
  6.5 s.
- **The note.** Forced inlining is faster in SIMD too, where GCC can build it ("The best build",
  plan change 12). W⁺j passes in double at 2 points only, and its dd SIMD figure differs from the scalar
  one at 4 points ("W⁺j and the small-group margin").
- **The docstring** of `madmatrix/loop_numerator.py` described one flavour row per page; it now describes
  a row per lane, and says that the caller checks the rows and flavour indices.
- **Range checks.** They are a requirement of the step-4 driver (plan change 15).

**Reruns with these changes** (Mac):

- The 29 double virtuals of steps 1 and 2 pass: on the SIMD backend with one row per page and with a row
  per lane, and on the scalar backend. They count no NaN or infinity, and no wavefunction left out.
  g g > x0 g was rerun on the SIMD backend after the `WCOMP` fix.
- The finite part and poles of the 9 virtuals pass, with no NaN or infinity.
- The dd virtuals: the "Results" table above, now with the counterterm sums.
- Not rerun: the manneback timing jobs.

### Merged with K19 (2026-12-23)

Merging this phase into the grouping branch brought it next to the K19 fix
(`dev/notes/nlo_flavour_grouping_validation.md`): a loop cut at a fermion that is not merged, such as the
top of the W-top loops of a grouped EW virtual, has the first flavour of every coupling. The generator
refused these loops, because no closing seeds `LF0` for them. `unmerged_cut_flavour` now gives such a cut
flavour 0 (index 1 of the Fortran); merged cuts, and models without merged particles, keep `LF0`.

Checks with the harness, against MadLoop of the merged branch (Mac). The kernel of the first process has
two loop vertices fed by such a cut; without the rule the generator stops on it:

| Virtual | Build | Points | Group norm | Counterterm sums | Finite part, poles |
|---|---|---|---|---|---|
| grouped z > q q~ [virt=QED], q = u d b | scalar | 6 | 7.4e-16 | 5.1e-16 | 4.9e-15, 4.5e-14 |
| same | SIMD, one row or a row per lane | 12 | 1.6e-15 | 4.1e-16 | |
| same, patched copy | dd | 4 | 7.2e-32 | 4.6e-32 | |
| grouped g q > q z [virt=QED], q = d b | SIMD | 12 | 1.6e-13 | 2.3e-15 | 2.2e-15, 1.0e-13 |

- Grouped g q > q z is over the 1e-13 bound of the double check at 12 points. This is rounding that both
  codes have: against quadruple precision the C++ is 3.5e-13 off and MadLoop 2.9e-13.
- The patched copy declares the couplings of its `MP_*M_*.f` `COMPLEX*32`, as for grouped e⁺e⁻j above.
  Against the plain output the difference is 1.3e-17, MadLoop's own rounding (plan change 13).
- The harness now takes the mass of the decaying particle as the energy of a one-particle initial state;
  it gave MadLoop momenta that do not balance before.

## Step 4: results (2026-12-23 to 24)

The user's go-ahead of 2026-12-23 covered the C++ driver, `IMPROVE_PS` in double-double, the reduction
shims, the dd rescue and the check phase, plan changes 12 to 16, and these validation criteria:

- (a) the coefficients of each loop group within 1e-12 of the group's norm against MadLoop's double;
  where MadLoop's double misses that, both against MadLoop's quadruple precision, with the C++ at least
  as accurate as MadLoop's double;
- (b) the finite part and the poles of each point within max(1e-9, the point's accuracy estimate) of
  the sum of their sizes;
- (c) the same return code; a different path is allowed only where an accuracy estimate is within a
  factor 10 of the threshold;
- the check phase writes MadLoop's filter files, byte for byte.

The UMAMI keys and the bridge wait for the agreement of the author of PR #512.
Until then the only caller is the harness, `tests/input_files/loop_virtual_harness.py`, which runs MadLoop
and the C++ on the same points and compares them as above.

### What is built

All in `madgraph/iolibs/template_files/madmatrix/backend/common/`:

| File | What it does |
|---|---|
| `LoopVirtual.h`, `LoopVirtual.cc` | `Virtual`: MadLoop's call for one event. It reads the card (MadLoopParamReader.f's keys, defaults and range messages), chooses the libraries as ML_INIT does, and runs the stability test of CTModeRun −1 (CTMode 1 and 2), the next library, COMPUTE_ACCURACY and the return code. It also has IMPROVE_PS_POINT_PRECISION in double-double (`improve`, `improveQuad`), the check phase (helicity and loop filters), and the rescue's part from CTMODE=4 (INDEX_QP_TOOLS, ##W03). Compiled apart from the kernel, with strict floating point (`-fno-fast-math -ffp-contract=off`). |
| `LoopKernelPage.h` | The kernel's tables for `Virtual` (`describe`), and `KernelPage`: the kernel over the helicities of a page, with MadLoop's HEL_MULT per lane. It gives each lane's coefficients, counterterm sums and wavefunction momenta (`lane`, and `laneQuad` under dd). |
| `LoopRescue.h` | The rescue library: the generated kernel built with `FPTYPE=dd` and a rescue `Virtual`, behind a C ABI (`madmatrix_loop_rescue_new`, `_run`, `_coefficients`, `_delete`), batched per page. |
| `LoopCutTools.f90`, `LoopCollier.f90`, `LoopNinjaRS.f90`, `LoopTIRust.f90`, `LoopNinjaQuad.f90`, `LoopQuadKinematics.inc` | Fortran shims to the reduction libraries ("The reductions"). Ninja's double precision is called through its C entry points. |

`madmatrix/loop_numerator.py` writes the tables that the driver reads besides the coefficients:

- MadLoop's helicity configurations;
- the flavour rows (MadLoop's `FLAVOR` − 1), and `BROKEN_SYM` per row (`broken_symmetry_factor`, a port
  of the Fortran function, checked against it in `tests/unit_tests/loop/test_loop_numerator_tables.py`);
- `IDEN`, the helicity averages, `CHOSEN_SO_CONFIGS` and the filter slots;
- the masses and off-shell legs that `IMPROVE_PS` reads;
- per loop group: its rank, its lines (pairing, mothers, masses in `M2L` order), its HEFT flag
  (`loop_exporters.loop_group_has_HEFT_vertex`, now shared with the Fortran exporter), its squared
  orders and rows, and the powers of q of each coefficient.

### The reductions

Each reduction ports MadLoop's interface routine for its library, with the same inputs and checks:

| Library | Double precision | Quadruple precision (in the rescue) |
|---|---|---|
| CutTools (1) | `CTLOOP` (`CT_interface.inc`), through `LoopCutTools.f90` | the same, CTMode 4 and 5 |
| Ninja (6) | `NINJA_LOOP` (`CT_interface.inc`), through Ninja's C entry points | `MP_NINJA_LOOP` in `LoopNinjaQuad.f90`, where Ninja is built with its quadruple precision |
| COLLIER (7) | `TIRLOOP` with COLLIER's `TNten` (`LoopCollier.f90`), the poles of `ML_LOOP_POLE_FLAGS`, the global cache | none, as in MadLoop |
| NinjaRS (8) | `NINJARS_LOOP` (`NINJARS_interface.inc`), plain or compensated, through `LoopNinjaRS.f90` | `MP_NINJARS_LOOP` in `LoopNinjaRS.f90` |
| TIRust (9) | `TIRLOOP` with `TIRUSTLOOP` and `TIRUST_TENSOR_DIAGNOSTIC` (`TIRUST_interface.inc`): TIRLOOP's cache per library, TIRust's own cache (`TIRustGlobalCache`, `TIRustCacheMaxBytes`), the plans registered once per context | `MP_TIRUST_LOOP` in `LoopTIRust.f90` |

The quadruple-precision routines run entirely in `real*16`, as MadLoop's do. They start from the rescue's
wavefunction momenta (MadLoop builds `MP_PL` from `MP_W`; the rescue passes these as dd pairs,
`Event::dd_momenta`), the dd coefficients and MadLoop's double `M2L`. CutTools alone reads the
wavefunction momenta rounded to double, as MadLoop's `DPW_COPIED` gives them to it.

NinjaRS's compensated retry is MadLoop's (`loop_matrix_standalone.inc`). A NinjaRS pass over the
threshold, with finite evaluations, is redone once with `NINJARS_TENSOR_EVALUATE_COMPENSATED`. The
counters are MadLoop's (count, pass, fail, hard skip, native and compensated accuracies).
`Virtual::ninjarsRetry` gives them to the caller, as MadLoop's `NRS_RETRY_STATS` and `NRS_RETRY_ACC`
COMMON blocks do. They are reset at the start of every call (`Virtual::callOnce`, `Virtual::evaluate`),
as MadLoop's `SLOOPMATRIX_FLAVOR` resets them before `SLOOPMATRIX_RETRY_IMPL`. So a configuration that the
helicity filter drops reports no retry, though its return code and accuracies are those of the call
before. The reset was first in the evaluation itself, which such a call never reaches: there the C++
reported the retry of the call before. The dumps of job 12458980 showed it (below). The return codes and
answers do not depend on where the reset is.

COLLIER's global cache follows MadLoop's PR 685. It is switched off for the rest of the call before
NinjaRS's retry and whenever a library is found unstable, so that the cache sees one sequence of calls
per event. The C++ keeps one cache per flavour row slot (D3). It does not use the cache in check-phase
calls or in their bypass reruns, where MadLoop's cache would keep check-phase entries.

Deliberate differences from MadLoop:

- Where MadLoop stops on a loop that does not conserve momentum (CTLOOP and NINJA_LOOP: CT692, CT95;
  MP_NINJA_LOOP: CT968; TIRLOOP), the C++ flags the event as unstable (D2). NinjaRS's and TIRust's own
  checks flag it in MadLoop too.
- The test of momentum conservation on a loop line for COLLIER and CutTools (`loopConserves` and its
  use in `collierIntegrals`) compares the signed sum of the momenta with 1e-6 of their sizes, not its
  absolute value, as MadLoop does: a sum of -1e-3 of the sizes on one loop line is not seen, and the
  answer comes back wrong and stable. It stays so for
  parity with MadLoop; whether MadLoop's test should change is a question for the user.
- The rescue refuses `UseQPIntegrandFor<its first library>` = .FALSE. when Ninja, NinjaRS or TIRust is
  one of its libraries. These read `MP_PL` from `MP_W`, which MadLoop then does not compute: MadLoop
  would read the wavefunctions of an earlier call.
- W01 is not ported. It is a message only, from ISZERO on the reduction's flag, which MadLoop leaves
  uninitialised for Ninja.
- Refused when the run starts:
  - the rotation tests (decided 2026-12-22);
  - CTModeRun 0 and 4 to 6, and with the filters on, a CTModeInit other than 1 or 2;
  - LoopPoleMode 1 to 3;
  - TIRustComputeFinite .FALSE.;
  - `UseQPIntegrandFor<library>` = .FALSE. with ImprovePSPoint −1.

  IREGI, Golem95 and Samurai are dropped from `MLReductionLib` with a warning; the run stops only if no
  library is left.

### The rescue library

The rescue is a second library built from the same generated C++ with `FPTYPE=dd` (D1) and loaded with
`dlopen`. Every symbol is hidden except its four entry points (a version script on Linux,
`-exported_symbol` on macOS). It links its own copies of the static libraries (CutTools, NinjaRS, and
TIRust's Fortran module), so NinjaRS and TIRust have their own contexts there, and TIRust its own cache
budget. It shares the executable's shared libraries (libninja.so, TIRust's Rust library). TIRust's
context handle is a variable of its Fortran module (`mtirust.f90`), so each copy of the module creates
its own context in the shared Rust library. The harness builds
the rescue as plan change 12 asks (`-O2`, CompleXDW's default modes, no forced inlining).

On macOS, C++ compiled by clang and linked by gfortran cannot catch an exception (plan change 17). The
harness therefore links through gfortran's own `-###` command without `-no_compact_unwind`
(`link_unwinding`).

Criterion (a) for the rescue needs a reading of "at least as accurate as MadLoop's double". A rescued
group whose error is over 1e-12·2⁻⁵³ of its norm passes if that error, in units of 2⁻¹⁰⁴, is within
DD_OVER_IEEE = 4.9 times MadLoop's double error in units of 2⁻⁵². The 4.9 is the largest per-operation
ratio between double-double's proven error bounds (CompleXDW's default modes: addition 2u², product 5u²,
quotient 9.8u²) and IEEE double's; a ratio of 1 cannot be asked of double-double. Read literally, the
criterion holds by a factor of about 1e15 (3.7e-28 against 8e-13 in g g > t t~ g). **The user accepted
DD_OVER_IEEE = 4.9 on 2026-12-25.** Where MadLoop's grouped rescue adds flavour couplings in double (plan
change 13), the rescued coefficients are checked with the double-precision bounds.

### The check phase

MadLoop's helicity and loop filters are in `Virtual`, so MadLoop's default card runs:

- NTRY, CheckCycle and MaxAttempts;
- HelicityFilterLevel 1 and 2, UseLoopFilter, and DoubleCheckHelicityFilter (W15 and the file deletion);
- LoopInitStartOver and HelInitStartOver, the ZERO path and the bypass rerun (T + 2);
- the E01 to E03 stops, the dummy filter of a 2 > 1 process, and WriteOutFilters with STATUS='NEW'.

The filter files have MadLoop's path and format, `<MLPATH><PROC_PREFIX>HelFilter[_<row>].dat`, with a slot
per flavour row when FILTER_FLAV_IDX = −1, so MadFKS's BinothLHA reads them as before.

The API has three calls:

- `Virtual::plan(row, hel, mult)` gives a page's helicity multipliers once a row's filters are set up;
- `evaluate` and `remember` then take a whole page;
- `Virtual::call(event, kernel, rescue)` covers the rest: check-phase calls, ZERO calls, and CTModeRun
  ≠ −1. It runs the kernel as often as MadLoop's call needs.

The rescue gets the call's multipliers and loop filter.

### The rows of a page (plan change 15)

`KernelPage::run` takes each lane's flavour row only. It stops on a row the process lacks, before the
kernel reads past its row masks, and takes each leg's flavour from `Kernel::flavours`, as MadLoop's
`GET_VIRTUAL_FLAVOR` does, so no flavour index can disagree with its row.

### Validation on the laptop

Each case runs MadLoop and the C++ on the same points. MadLoop and the C++ compute their own filters from
no filter files, unless the case says otherwise. Every case below passed.

Double precision (CTModeRun −1, no filters unless said):

| Cases | Library | Points | Worst answer difference, of max(1e-9, acc) | Return codes |
|---|---|---|---|---|
| u u~ > t t~, d d~ > e⁺e⁻g, u u~ > e⁺e⁻ (QCD+QED), complex mass, HEFT g g > x0 g, t t~ j, grouped e⁺e⁻jj, SIMD e⁺e⁻jj | Ninja | 12–60 each | 0.24 (SIMD e⁺e⁻jj; 1.1e-7 of the sizes) | all equal |
| u u~ > t t~, d d~ > e⁺e⁻g, QCD+QED, HEFT, t t~ j | COLLIER | 8–50 | 1.9e-4 | all equal |
| COLLIER's global cache on in the C++ | COLLIER | 60–300 | 0.18 (e⁺e⁻jj; 4e-10 of the sizes) | equal, or different near the threshold |
| Ninja then COLLIER, thresholds 2e-14 to 1e-13 | Ninja, COLLIER | 50–60 | 7.8e-3 | 3 to 5 differ, all near the threshold |
| u u~ > t t~, d d~ > e⁺e⁻g, QCD+QED, complex mass, e⁺e⁻jj, HEFT, t t~ j | CutTools | 8–60 | 0.33 (HEFT; 2e-9 of the sizes) | all equal |
| ImprovePSPoint 0, 1, 2 with momenta rounded to float or tilted | Ninja | 8–60 | 0.54 (e⁺e⁻jj, float) | equal; the improved momenta are MadLoop's to the bit |
| PR 685 (COLLIER's cache off at NinjaRS's retry and after an unstable library): 7 cases, u u~ > t t~, d d~ > e⁺e⁻g, QCD+QED | Ninja, COLLIER | 50–60 | 3.8e-3 | 0 to 5 differ, all near the threshold |

The rescue, with CutTools in quadruple precision and MLStabThres 1e-16, so that every point is rescued:

| Process | Coefficients: worst group norm (bound 1.1e-28) | Return codes | ms per point, MadLoop / C++ |
|---|---|---|---|
| u u~ > t t~ | 2.8e-31 (momenta 7.9e-33; 80 counterterm sums equal) | equal, answers equal to the bit | 17.9 / 8.8 |
| d d~ > e⁺e⁻g | 6.1e-30 | equal, answers equal | 64.7 / 35.4 |
| u u~ > e⁺e⁻ (QCD+QED) | 3.6e-30 | equal (one point unstable in both), answers equal | 57.8 / 24.6 |
| complex mass | 5.6e-31 | equal, answers equal | 16.6 / 8.7 |
| g g > t t~ g, 3 points | 3.7e-28: 30 of 26112 groups over the bound, worst ratio 2.13 ≤ 4.9 | equal, answers equal | 2770 / 1060 |
| grouped e⁺e⁻jj, HEFT, d d~ > e⁺e⁻g with 6\|7\|1, four u u~ > t t~ variants (ImprovePSPoint and SIMD among them) | passed | passed | |

The check phase, with MadLoop's default HelicityFilterLevel 2 unless said: 18 cases, the filter files
equal byte for byte in all of them, and the return codes equal (216 and 236 with Ninja, 329 when rescued):

| Cases | Process | Settings | Worst answer difference | Files compared |
|---|---|---|---|---|
| 6 cases | u u~ > t t~ | Ninja; HelicityFilterLevel 2 and 1; helicity sums, then random helicities; MadLoop's files kept; DoubleCheckHelicityFilter off; StartOver; CTModeRun 1 | 1.3e-3 | helicity (and loop) filter |
| 1 | u u~ > t t~ | CutTools, loop filter | 2.2e-3 | 2 |
| 1 | d d~ > e⁺e⁻g | Ninja, loop filter | 4.4e-5 | 2 |
| 3 | u u~ > e⁺e⁻ (QCD+QED, 2 squared orders) | Ninja, COLLIER, COLLIER with the C++'s cache; loop filter | 1.4e-4 | 2 |
| 2 | grouped p p > e⁺e⁻j, per-row filters (8 rows) | Ninja (and loop filter) | 8.8e-4 | 16 and 8 |
| 3 | the three ungrouped above | CutTools, MLStabThres 1e-16, loop filter | 0 (to the bit) | 2 |
| 3 | regressions with the filters off: u u~ > t t~ twice, grouped p p > e⁺e⁻j | Ninja, CutTools with the rescue | 2.5e-3 | none |

### Validation on manneback: NinjaRS, TIRust and Ninja's quadruple precision

NinjaRS and TIRust are installed in the cluster's tree (`install ninjars`, `install tirust`); the laptop's
Ninja has no quadruple precision. The outputs were written by this branch's tree, and the C++ libraries
in each case are the ones that MadLoop's link line names. Which of them have a quadruple precision comes
from MadLoop's own `LOOPLIBS_QPAVAILABLE`.

"Forced" means MLStabThres 1e-16, mixed helicities (the sum while the filters are set up, then random),
HelicityFilterLevel 2 and the loop filter: the C++ rescues every point that MadLoop finishes in
quadruple precision (T = 2 or 4). Answers are the worst difference in units of max(1e-9, acc);
"rescued" gives the points that the C++ rescued (through a page or through `Virtual::call`), of which
the harness checks at most 20, and the worst coefficient group norm against MadLoop's quadruple precision (bound 1.1e-28). Every case passed.

| Process | Libraries, threshold | Points | Answers | Return codes, MadLoop = C++ unless said | Rescued |
|---|---|---|---|---|---|
| u u~ > t t~ | 8 forced | 30 | 0 | 312×13 322×13 342×4 | 17, 1.8e-31 |
| | 9 forced | 30 | 0 | 313×13 323×13 343×4 | 17, 1.8e-31 |
| | 6 forced | 30 | 0 | 318×13 328×13 348×4 | 17, 1.8e-31 |
| | 8, 1e-13, sum | 60 | 3.4e-6 | MadLoop 212×53 322×7, C++ 212×54 322×6: 3 differ, all near the threshold | 6, 1.1e-31 |
| | 9, 1e-13, sum | 60 | 5.3e-6 | 213×55 323×5 | 5, 5.9e-32 |
| | 8\|9\|6\|7\|1, 1e-13, mixed, C++ cache | 60 | 3.0e-6 | MadLoop 212×57 322×3, C++ 212×55 213×1 322×4: 2 differ, near | 4, 1.4e-31 |
| d d~ > e⁺e⁻g | 8 forced | 20 | 0 | 312×14 322×2 342×4 | 6, 8.7e-32 |
| | 9 forced | 20 | 0 | 313×14 323×2 343×4 | 6, 8.7e-32 |
| | 6 forced | 20 | 0 | 318×7 328×1 348×3 410×7 420×1 440×1 | 6, 8.7e-32 |
| | 9\|8\|6\|7\|1, 2e-14, sum, C++ cache | 50 | 1.5e-6 | 213×23 323×27 | 27, 3.1e-31 |
| u u~ > e⁺e⁻ (QCD+QED) | 8 forced | 20 | 0 | 312×11 322×5 342×4 | 9, 1.7e-30 |
| | 9 forced | 20 | 0 | 313×11 323×5 343×4 | 9, 1.7e-30 |
| | 6 forced | 20 | 0 | 318×7 328×2 348×2 410×4 420×3 440×2 | 9, 1.7e-30 |
| | 9\|8\|6\|7\|1, 1e-13, mixed, C++ cache | 40 | 1.7e-5 | 213×34 323×6 | 6, 1.7e-30 |
| grouped p p > e⁺e⁻j, q q~ > e⁺e⁻g class (8 rows) | 8, 1e-3, mixed, loop filter | 96 | 6.4e-4 | 212×64 232×32; 16 filter files equal | none |
| | 9, the same | 96 | 8.8e-4 | 213×64 233×32; 16 filter files equal | none |
| | 9\|8\|6, 1e-16 | 24 | 2.1e-7 | 343×24 | 24 (20 checked), 1.9e-15 (double bound, plan change 13) |
| g g > t t~ g | 8, 1e-16, random helicities, no filters | 8 | 0 | 322×8 | 8, 3.9e-30 |
| | 9, the same | 8 | 0 | 323×8 | 8, 3.9e-30 |
| | 6, the same | 8 | 0 | 328×6 420×2 | 8, 3.9e-30 |
| | 8\|9\|6\|7\|1, 1e-13, random, no filters, C++ cache | 40 | 5.3e-6 | MadLoop 212×6 217×1 322×33, C++ 212×6 213×1 217×1 322×32: 2 differ, both near | 32 (20 checked), 5.4e-30 |
| grouped e⁺e⁻jj, g g > e⁺e⁻ q q~ class (P4) | 8, 1e-16, the sum (the 12 points fall in the filters' set-up), HelicityFilterLevel 2, no loop filter | 12 | 1.2e-7 | 322×12 | 12, 6.5e-16 (double bound) |
| | 9, the same | 12 | 1.2e-7 | 323×12 | 12, 6.5e-16 (double bound) |
| | 6, the same | 12 | 2.4e-7 | MadLoop 328×2 420×10, C++ 328×1 420×11: 3 differ, all near (quadruple-precision accuracies of 0 to 7.8e-16 against the threshold 1e-16) | 12, 6.5e-16 (double bound) |
| grouped e⁺e⁻jj, q q~ > e⁺e⁻ q q~ class (P2) | 8\|9\|6\|7\|1, 1e-13, mixed, HelicityFilterLevel 2, C++ cache | 40 | 3.7e-5 | MadLoop 212×11 213×1 216×3 217×3 322×22, C++ 212×13 213×2 216×2 217×2 322×21: 7 differ, all near | 21 (20 checked), 2.7e-15 (double bound) |

- In every forced case of an ungrouped virtual the C++ answers are MadLoop's to the bit. That includes
  the points that stay unstable in both codes (H = 4, with Ninja), and holds for all three libraries.
  In the grouped virtual the rescue differs by MadLoop's rounding of the flavour couplings (plan change 13).
- NinjaRS and TIRust reduce the same points to the same return codes as MadLoop in double precision. The
  differences are near the threshold, as with Ninja and COLLIER.

### At scale, and the timing

Seven processes ran at scale on manneback, each job alone on a CascadeLake node, from the outputs that this
branch wrote:
- u u~ > t t~, d d~ > e⁺e⁻g and u u~ > e⁺e⁻ (QCD+QED, 2 squared orders);
- g g > t t~ g;
- grouped e⁺e⁻j, the q q~ > e⁺e⁻g class with 8 flavour rows ("rows");
- the two classes of grouped e⁺e⁻jj (P2, P4).

Every case starts from MadLoop's default card with no filter files, and sets these:
- ImprovePSPoint 2 and HelicityFilterLevel 2;
- NinjaRS first (`MLReductionLib` 8|6|7|1), or TIRust first (9|8|6|7|1);
- COLLIER's global cache on in the C++ only.

The helicities are "paged": MadLoop's sums while it sets its filters up, then one configuration per page
of the C++, drawn among all of them. The SIMD backend has 4 lanes there. At a configuration that the
helicity filter drops, both codes return at once (MadLoop's `GOTO 9999`). The answer is zero, the return
code's T digit is 1, and its H and U digits and the accuracies are those of the call before. Such a point
repeats the point before, and a point whose codes differ counts again at each repeat that follows it. The
filter drops 8 of the 16 configurations of u u~ > t t~, 12 of the 16 of QCD+QED, and 24 of the 32 of
d d~ > e⁺e⁻g and of rows. It keeps all those of g g > t t~ g, and P2 and P4 have no filter.

**The stress cases** (MLStabThres 1e-12; job 12458469, the cases in parallel, so without timing). "Near"
counts the points whose codes differ where an accuracy is within a factor 10 of the threshold. "Rescued"
counts the points that the C++'s rescue made stable (H = 3), every one it rescued. The rescue's
coefficients are also checked against MadLoop's quadruple precision on up to 20 points, every helicity: the
worst group norm is 2.1e-29 (g g > t t~ g; bound 1.1e-28), and 1.7e-15 in the grouped virtuals (double
bound, plan change 13).

| Process | Libraries | Points (evaluated) | Codes that differ (near), all points; evaluated | Rescued | Worst answer, of max(1e-9, acc) | Result |
|---|---|---|---|---|---|---|
| u u~ > t t~ | 8\|6\|7\|1 | 4000 (1968) | 45 (45); 29 (29) | 50 | 3.4e-4 | passed |
| | 9\|8\|6\|7\|1 | 2000 (972) | 9 (9); 9 (9) | 22 | 3.4e-4 | passed |
| d d~ > e⁺e⁻g | 8\|6\|7\|1 | 2000 (557) | 212 (212); 16 (16) | 29 | 4.7e-4 | passed |
| QCD+QED | 8\|6\|7\|1 | 2000 (464) | 48 (47); 12 (11) | 26 | 3.4e-4 | (c) missed at point 1765 |
| rows | 8\|6\|7\|1 | 2000 (508) | 30 (30); 10 (10) | 8 | 9.5e-4 | passed |
| g g > t t~ g | 8\|6\|7\|1 | 400 (400) | 27 (26) | 147 | 3.0e-4 | (c) missed at point 152 |
| | 9\|8\|6\|7\|1 | 200 (200) | 11 (10) | 73 | 2.2e-4 | (c) missed at point 152 |
| grouped e⁺e⁻jj, P2 | 8\|6\|7\|1 | 600 (600) | 11 (11) | 38 | 1.0e-3 | passed |
| grouped e⁺e⁻jj, P4 | 8\|6\|7\|1 | 600 (600) | 72 (16) | 63 | 2.3e-3 | the harness's card race (below); alone: 10 (10), passed |

The evaluated points and their counts come from job 12458980, which ran the cases of the first five rows
again with the harness's `--dump`: a line per point with both codes' return codes, largest accuracies and
NinjaRS retries. Its counts over all points are those above, except in rows, where its build differs in
the last bits ("Reproducibility" below): 29 points differ there, 9 at evaluated points. In the table, rows
has job 12458469's count over all points, and job 12459179's at evaluated points: that job reproduces
job 12458469's rows.

The P4 case shared its output's card (`Cards/MadLoopParams.dat`, which every P directory's
`MadLoop5_resources` links) with the P2 case running at the same time. P2's case put the default card
back while P4's rescue library was starting. P4's rescue then read the output's default card, which
puts COLLIER first (7|6|1), so its first library in quadruple precision was Ninja: C++ code 328 where
MadLoop has 322. The harness now holds a lock on the card for a whole case. Run alone (job 12458853), P4
passes: the codes differ at 10 points, all near the threshold.

The three points that miss (c) are the same kind of point. At threshold 1.0, where both codes keep their
first library in double precision (job 12458853; the estimates are the largest over the squared
orders, as job 12458980's dumps of the same points give them), the two codes' accuracy estimates are:

| Point | First library | MadLoop | C++ | Answers: largest relative difference |
|---|---|---|---|---|
| g g > t t~ g, 152 (helicity 32) | NinjaRS | 8.3e-14 | 4.5e-12 | 4.3e-14 |
| | TIRust, then NinjaRS | 3.98e-12, then 8.3e-14 | 3.94e-12, then 4.5e-12 | |
| QCD+QED, 1765 (helicity 1) | NinjaRS | 3.5e-14 | 3.3e-12 | 3.4e-15 |

Each code estimates the accuracy as the spread of its own two evaluations (CTMode 1 and 2), and the two
codes' coefficients differ in the last bits. Over the run (job 12458980's dumps at threshold 1.0), the
C++'s NinjaRS estimate ranges from 0.0036 to 54 times MadLoop's in g g > t t~ g, and from 0.014 to 94
times in QCD+QED: 152 and 1765 are the top ends of those ranges. There the C++'s NinjaRS estimate crossed
1e-12 and MadLoop's did not, so the C++ took the next library, or the rescue. With TIRust first, both
codes' TIRust estimates cross 1e-12 at 152, and the two codes part at NinjaRS, the next library. The answers (the finite part and the poles) agree within the smaller of the two
estimates. Criterion (c) passes if
"an accuracy estimate" covers every estimate along the path (4.5e-12 and 3.3e-12 are within a factor 10
of the threshold), and misses if it means each code's final accuracy only, which is what the harness
tests. **The user accepted the first reading on 2026-12-25: points 152 and 1765 pass.**

Point 234 of the timing case of g g > t t~ g (job 12458469, 2000 points at 1e-3; helicity 24, code 212
in both) misses (b) by 1.4 %. It is a suppressed configuration: the sum of the sizes of its answers is 2.9e-8, against about
1e-3 for the helicity sums. The codes differ by 2.51e-9 of the sizes, which is 1.014 times MadLoop's
estimate (2.48e-9) and 0.093 times the C++'s (2.69e-8). At threshold 1.0 the numbers are the same. With
(b)'s "the point's accuracy estimate" read as the larger of the two codes' estimates, it passes by a
factor 10. The harness now prints both readings. The helicity and the estimates are read in job
12458980's dump, the sizes in job 12458853. Every other case of job 12458469 passes (b) with MadLoop's
estimate alone; point 234 misses again, by the same 1.4 %, in every g g > t t~ g case that reaches it
(jobs 12458853 and 12458980).

**The production timing** (job 12458980, alone on a CascadeLake node). The cases use MLStabThres 1e-3,
NinjaRS first, and the harness's `--hel filtered`: after the set-up, each page's configuration is drawn
uniformly among those that MadLoop's helicity filter keeps on their own. MadFKS also draws only among
those, but weights them by their Born.

The times are µs per point after the set-up, which is the first five calls of each flavour row, where
MadLoop sums the helicities while it sets its filters up. Each time is the median of three interleaved
repeats, which agree within 1.6 % (one run for TIRust first on g g > t t~ g and P2); the ratios and the
C++'s split are those of the medians. Every case passes, except the (b) miss at point 234 above, which comes back
in the SIMD g g > t t~ g cases.

| Process | Points, SIMD / scalar | SIMD (4 lanes): MadLoop / C++ | Ratio | Scalar: MadLoop / C++ | Ratio | C++ (SIMD): kernel / reductions and checks |
|---|---|---|---|---|---|---|
| u u~ > t t~ | 100000 / 100000 | 160 / 86.5 | 1.85 | 159 / 99.7 | 1.60 | 3.8 / 80 |
| d d~ > e⁺e⁻g | 40000 / 40000 | 376 / 159 | 2.36 | 380 / 216 | 1.76 | 16.7 / 139 |
| QCD+QED | 40000 / 40000 | 1 075 / 374 | 2.88 | 1 055 / 431 | 2.44 | 17.5 / 353 |
| rows | 40000 / 40000 | 405 / 161 | 2.52 | 406 / 217 | 1.87 | 17.1 / 140 |
| g g > t t~ g | 1000 / 500 | 13 300 / 8 990 | 1.48 | 13 140 / 9 890 | 1.33 | 362 / 8 600 |
| grouped e⁺e⁻jj, P2 | 1500 / 1000 | 2 013 / 880 | 2.29 | 2 014 / 1 067 | 1.89 | |
| grouped e⁺e⁻jj, P4 | 1500 / 1000 | 6 007 / 3 227 | 1.86 | 5 920 / 4 173 | 1.42 | |
| TIRust first: u u~ > t t~ | 100000 | 224 / 122.4 | 1.83 | | | 4.0 / 115 |
| TIRust first: g g > t t~ g | 1000 | 23 200 / 17 490 | 1.33 | | | |
| TIRust first: P2 | 1500 | 2 929 / 1 615 | 1.81 | | | |

- The last column is the C++'s own split over the pages that the filters plan. The kernel, which is the
  numerator, now takes 3 to 11 % of the C++'s time where the split is shown. The rest is the reduction and
  its two CTModes, which both codes call the same way. So a faster numerator gains little more: the
  ratio is bounded by the reduction (Amdahl).
- The grouped e⁺e⁻jj classes have no helicity filter in this output: MadLoop writes none, and neither
  does the C++. So every configuration is drawn, the zero ones too, and both codes evaluate them in
  full. Their split includes the set-up's helicity sums, so it is left out.
- The SIMD kernel is 3.7 (g g > t t~ g) to 4.4 (u u~ > t t~) times faster than the scalar one, with 4
  lanes (d d~ > e⁺e⁻g: 16.7 against 70.3 µs).

The earlier timing (job 12458469) drew helicities over every configuration ("paged"). Half of its points
in u u~ > t t~, and three quarters in d d~ > e⁺e⁻g, QCD+QED and rows, were configurations that the filter
drops, which both codes skip at once. In those four processes its times per point are therefore lower
than in production; in g g > t t~ g and the e⁺e⁻jj classes, which drop nothing, they are higher, because
they include the set-up. Its ratios are not production's (1.23 to 5.41 with SIMD).

Its totals also included the set-up, where the fourth call of each row writes the filter files. Job
12458980 prints the slowest calls. In d d~ > e⁺e⁻g, QCD+QED and rows the slowest C++ events are that call
(points 24 to 29 in rows, whose fourth calls are points 24 to 31; point 3 of a single row), and it took
between 9 ms and 1.5 s from one identical repeat to the next (3 to 22 ms in u u~ > t t~). MadLoop's own
write there is sometimes slow too: up to 947 ms (QCD+QED) and 451 ms (rows), against 15 to 20 ms
usually. This points at file creation on the cluster's shared scratch. (In g g > t t~ g every set-up call
takes about 230 ms in the C++.) The same cost, and not the SIMD backend, made d d~ > e⁺e⁻g look slower
with SIMD than scalar in job 12458469 (94.1 against 63.8 µs per point): in job 12458853 two identical
SIMD runs spent 31 ms and 1.1 s in these calls, and without them SIMD is 1.24 times faster than scalar
in those paged cases (1.36 times in production).

**Forced quadruple precision** (job 12458469, scalar, MLStabThres 1e-16, random helicities, one library
per case; ms per point over every point, rescued or not, MadLoop / C++):

| Process | Points (rescued) | NinjaRS | TIRust | Ninja | CutTools |
|---|---|---|---|---|---|
| u u~ > t t~ | 40 (26) | 88.3 / 88.4 | 13.6 / 12.0 | 5.25 / 3.34 | 14.0 / 12.8 |
| d d~ > e⁺e⁻g | 20 (6) | 151 / 144 | 15.4 / 13.0 | 7.69 / 4.79 | 20.1 / 18.7 |
| g g > t t~ g | 6 (6) | 8 490 / 8 770 | 3 120 / 3 020 | 803 / 684 | 2 080 / 2 020 |

Every answer is MadLoop's to the bit, except CutTools on g g > t t~ g at one point of six. There the
finite part differs by 1.2e-15 of the sum of sizes, with the coefficients within 8.1e-31 of MadLoop's
and the momenta equal. These are equal too: the masses, LSCALE, the counterterms' order and rounding,
CTSINIT's arguments, and the wavefunction momenta CutTools reads. This is not explained. One structural
difference remains: the rescue's CutTools is its own copy and sees only quadruple-precision calls.

In quadruple precision the time is the library's own: NinjaRS's is the slowest, in both codes, and the
C++ is 3 % slower than MadLoop there on g g > t t~ g. The C++ gains most where MadLoop's
quadruple-precision numerator is a large share of the call: 1.6 times with Ninja in u u~ > t t~ and
d d~ > e⁺e⁻g.

**NinjaRS in both codes** (the dumps of job 12458980, without the repeats). Each code estimates
NinjaRS's accuracy from its own two evaluations, so the two estimates differ from point to point. Over
the evaluated points they are exchangeable:

- At threshold 1, where both codes keep NinjaRS in double precision, the median of log10(C++/MadLoop)
  is between −0.003 and +0.014 in each of seven processes (u u~ > t t~, d d~ > e⁺e⁻g, QCD+QED, rows,
  g g > t t~ g, P2, P4; 168 to 1963 points each). The C++'s estimate is the lower one at about half the
  points (sign test p from 0.58 to 1). The two are a factor 10 apart at 0 to 2.6 % of the points, as
  often in each direction (40 and 39 points in all).
- Near the stress threshold the crossings balance: the native estimate is at or over 1e-12 in MadLoop
  alone at 47 points, and in the C++ alone at 47 (exact two-sided test p = 1). At 1e-11 the counts are
  17 and 18, at 1e-13 107 and 126 (p = 0.24).
- At 1e-12 the retries balance too. MadLoop and the C++ retried 80 and 82 times in u u~ > t t~ (29 and
  29 with TIRust first), 47 and 48 in d d~ > e⁺e⁻g, 37 and 39 in QCD+QED, 42 and 38 in rows, 69 and 66
  in P2, 109 and 107 in P4, and 80 and 79 in g g > t t~ g (74 and 73 with TIRust first; 160 points
  each). The retry passed 19 times in each code. Of the 119 evaluated points whose codes differ, MadLoop
  alone ended with NinjaRS in double precision at 39, the C++ alone at 47, and neither at 33.

Counted over all points, the C++ seemed to keep NinjaRS in double precision far more often than MadLoop
in d d~ > e⁺e⁻g (1834 points against 1739). That came from the repeats, which count a differing point
again at every dropped configuration after it: point 667, where only MadLoop's estimate crossed the
threshold, came back at the 52 points after it (668 to 719, drawn at 9
dropped configurations). In the dumps, the C++'s retry counters at the repeats
were also those of the call before (above), which made the repeats look like retries of the C++.

**Reproducibility** (job 12459179, CascadeLake, after the retry-state reset moved). The 1e-12 dump cases
of u u~ > t t~, d d~ > e⁺e⁻g and rows ran twice in a row in one job, from fresh builds:

- The two runs of each case are equal byte for byte: a build of the C++ gives the same answers, codes
  and accuracies from one run to the next.
- With the reset at the start of every call, the C++'s retry counters at the repeats are zero, as
  MadLoop's are. In job 12458980 they were the call before's at 24, 164 and 108 repeats. Every return
  code and accuracy of u u~ > t t~ and d d~ > e⁺e⁻g, and every retry at an evaluated point, is job
  12458980's.
- Rows gives job 12458469's codes again (30 points differ, 10 at evaluated points), not job 12458980's
  (29 and 9). The C++'s accuracy differs from job 12458980's at 401 of the 2000 points, by 17 % at the
  median, and its code at one point: 1113, 212 there and 216 here, with accuracies of 6.3e-13 and
  5.2e-13 against the threshold 1e-12. MadLoop's codes and accuracies are the same at every point.

The cause is the code generation, not the C++ driver. Rows' generated `LoopTreeHelAmps_loop_sm.h`
differs between the two jobs' builds only in the order of three independent coupling loads, in two
routines (COUP3, COUP2, COUP1 against COUP3, COUP1, COUP2). The kernel, compiled with `-O3 -ffast-math`,
then rounds differently. MadMatrix's ALOHA writer writes these loads (`madmatrix/model_handling.py`, in
the routines of flavoured vertices with several couplings) in the iteration order of ALOHA's
`Declaration_list`, a set. Python's string hashing changes that order from one process to the next. So
two generations of a grouped output can differ in the last bits of their results, at LO too. The
ungrouped processes do not use these routines and are reproducible. The fix is to write the declarations
sorted by name (`Declaration_list.tolist()`). It changes no IOTest golden: in none does this loop write
more than one coupling. It does change the code of grouped MadMatrix outputs, LO included, so it is
proposed as a change of its own.

### The parent's review of step 4 (2026-12-25)

The parent session had 7bbaf06421 reviewed against MadLoop's Fortran. Nothing harms existing outputs; ten
findings, fixed on this branch:

1. **BROKEN_SYM of a single row.** `set_driver_tables` set it to 1 whenever the table had one row, but
   MadLoop multiplies by it whenever two flavours of the row belong to one merged particle (91c69da6ce).
   Grouped u d > u d [virt=QCD] (IDEN 72, row [2, 1, 2, 1]) came out at half of MadLoop's with a stable
   code. The rule is now one function, `LoopProcessExporterFortranSA.virtual_broken_sym_data`, that the
   Fortran exporter and `set_driver_tables` both call. `TestDriverTables` builds the process and
   checks the table (2) and `loop_matrix.f`; the harness passes on it (200 points, codes equal, answers
   within 3.8e-5 of the bound).
2. **A rescue page with different couplings.** `LoopRescue.h` refused a page whose events did not
   share one coupling array, which stops the run, so an alpha_s per event would have ended it at the
   second rescued event. Each lane now reads its own event's couplings. A page holds consecutive events
   with equal parameters (by value): the kernel reads them once per page, and they do not depend on
   alpha_s. `madmatrix_loop_rescue_coefficients` takes n events, in the pages that the run forms, and
   the harness checks a page of two events whose couplings differ by a factor 2, every helicity summed:
   each lane equals its event alone to the bit, and the coefficients change (1030, 377 and 260 of them in
   the rows, u u~ > t t~ and u d > u d cases).
3. **COLLIER's state per library.** `collierSystem()` is static in each library built from
   `LoopVirtual.cc`, while one COLLIER (a HEPTools dylib) can serve several libraries, which would
   then reset each other's caches and hand out the same cache numbers. The constructor now refuses a
   COLLIER that is not in the library's own image (`dladdr` of a COLLIER module variable, whose address
   `LoopCollier.f90` returns, against that of the state): the bridge must link COLLIER statically, with
   hidden symbols. `Virtual::shareCollier` lifts the check for a program that keeps the uses apart
   itself: the harness, where MadLoop and the C++ share COLLIER in turn. With the check on, the harness
   is refused as expected (LOOP_VIRTUAL_HARNESS_OWN_COLLIER).
4. **A floating-point exception without the stability test.** With CTModeRun 1 or 2 the answer was a
   partial sum with H = 1, as MadLoop returns it; it now has H = 4 and accuracy 1 (a deliberate
   difference from MadLoop), with the ##W03 message. In the check phase, a point with an exception in
   any configuration no longer sets the filters up: the slot is put back as it was before the point
   (NTRY included, so a first point counts as a failed attempt), and a double check's file is deleted
   only after a point without one.
5. **A momentum failure in a cached COLLIER event.** The loop returns before TNten, so the event's
   calls differ from those the cache is (or will be) set up for; COLLIER 1.2.9 then writes out of
   bounds at the next event with more calls. The rest of the event now goes without the cache, and the
   cache system is set up again when the event had used it (`collierBrokenEvent`). No point of the
   harness's validation fails momentum conservation; the parent tested the fix outside the repository
   with forced failures (scalar build only): 22 patterns on u u~ > t t~ and on the grouped
   p p > e+ e- j, 15 on p p > j j with ten caches, and about 4300 random failures, half of the stress
   runs with a bounds-checked COLLIER. With the fix no event makes more cached calls than its set-up,
   and every good event keeps its answer. Without it COLLIER writes out of bounds, and two failures in
   a row give wrong answers (up to 0.5 of the sum of sizes) with an unchanged return code.
6. **##W03 without quadruple precision.** An unstable point that stays in double precision now prints
   MadLoop's message (the first ten, then the line that suppresses the rest).
7. **The Born pointer.** The check phase fails with a message without `Event::born`; the rescue leaves
   the Born columns at zero, as `startAnswer` does.
8. **CI.** `test_loop_numerator_tables` is in the step `unittest_loop_madevent_uncovered`, which now
   prints `gfortran --version` (the BROKEN_SYM test compiles Fortran; a skip fails the step).
9. **NaN in the harness.** The answers of every point, Born included, are counted for NaN and
   infinities on both sides; one fails the answers' check.
10. **Names.** The note says `fpconstant( hi, lo )` where step 4 has it; `loop_numerator.py` cites
    `LoopVirtual.h`.

### K49 in the C++ virtual (2026-12-25)

K49 (b84c6a5d7e, in the NLO branch at 601776d12b, merged here by fast-forward) changed two things the
generator copied from MadLoop:

1. **A loop's rows.** A loop amplitude has the flavour mask of the rows it closes for, narrower than its
   diagram's when the diagram's counterterms cover more rows (`LoopHelasDiagram.check_flavor`, with the
   CKM matrix: the R2 of the W vertex is one diagram for every u_i d~_j). The generator guarded each
   closing by its diagram's mask, so `write_loop_numerator` stopped ("loop amplitude 67 reads loop
   wavefunction 18 on rows it skips") on the grouped q qx > w+ g, p p > w+ j and p p > t b~ j of
   loop_sm-ckm, and on the [virt=QED] q qx > z g, q qx > e+ e-, u2 d2 > w+ g and q qx > t t~ of
   loop_qcd_qed_sm. A closing now takes its loop's mask.
2. **The reductions of a group.** A group was reduced once, with the momenta of the wavefunctions its
   first loop attaches, which are only computed for that loop's rows: with the CKM matrix the u s~ rows
   got the momenta of an earlier point, and the u d > u d row of the grouped u q > u q [QCD QED] did not
   return. The partition of a group into calls is now one function, `loop_helas_objects.
   loop_group_reductions`, that MadLoop's `get_loop_group_reduction_calls` and the generator both use:
   one call per set of rows whose loops attach the same wavefunctions (mothers and pairing), each with
   the first amplitude kept for those rows (its rank, momenta and masses), a row in at most one call.

The C++ tables are now per call, not per group: `reduction_group`, `reduction_rank`,
`reduction_pairing`, `reduction_mothers`, `reduction_masses`, the calls of group g from
`group_reductions[g]`, and `group_reduction( g, row )` the call of the group for a row (-1: none),
replacing `group_reduced`. `group_denominators`, `group_heft` and `group_sqso` stay per group. What
depended on one reduction per group:
- the coefficients, the loop filter's slots (GOODAMP, per group and squared order), the cached tensor
  integrals of an event (per group: an event has one row, so one call per group) and the sum of
  `pass`: unchanged;
- the library choice (`detect`), TIRust's plans and the range checks take the rank of the call;
- COLLIER: one cache set per row whenever a call is not for every row (`ncollierslots`), so the
  calls of a row are its own sequence; within a row one call per group, as before;
- NinjaRS has no batch across groups; the rescue reads the same tables.

`check_reduction_masks` refuses a call whose wavefunctions are not computed on its rows, or a row
reduced twice in a group. The harness takes `--rows shuffled`: each run of nflavors points is a new
permutation of the rows, so a row follows every other one.

Checks:
- `write_loop_numerator` passes on the seven processes above and on the grouped u q > u q
  [virt=QCD QED] (groups with more than one call: 4 of 9 in q qx > w+ g, 17 of 24 in p p > t b~ j, 2
  of 39 in u q > u q, none in the four QED processes, whose fault was the closing masks).
- `TestLoopGroupReductions`: the partition (one call, the CKM split, rows already covered, shared
  wavefunctions, pairing, an amplitude without a mask), and the CKM q qx > w+ g against MadLoop's
  `loop_CT_calls_1.f`: every call's group, guard, wavefunctions and rank equal.
- Harness, libraries 6|7|1, SIMD, threshold 1e-3, `--rows shuffled`: q qx > w+ g of loop_sm-ckm (q = u
  c, qx = d~ s~, 4 rows), 200 points, and u q > u q [virt=QCD QED] of loop_qcd_qed_sm (q = u d, 2
  rows), 200 points: codes, answers (worst 9.3e-4 and 4.2e-4 of the bound), filter files and the
  rescue page all pass.
- The earlier cases, rebuilt on the per-call tables, give the same figures as before: grouped u d > u d
  (200 points), the 4 rows of p p > e+ e- j (96 points, and 20 forced to the rescue), u u~ > t t~ (300
  points). Unit tests: test_loop_numerator_tables 10, test_madmatrix_writer 37, test_loop_helas_objects
  22 (17 run, the test manager bypasses 5 slow test_helas_diagrams_*), all OK; tests/unit_tests/loop 572 with the 7 failures and 36 errors of the base (TIRust benchmark,
  NinjaRS install prompt, DP terminal).

### Left in step 4

- The UMAMI keys and the bridge, once PR #512's author agrees; then the virtual's own library (plan
  change 17), `madmatrix.mk`'s dd flags (plan change 12) and the reduction libraries in mg7's build.
- Settled by the user on 2026-12-25: DD_OVER_IEEE = 4.9 (criterion (a) for the rescue); "an accuracy
  estimate" in (c) covers every estimate along either code's path, so points 152 and 1765 pass; "the
  point's accuracy estimate" in (b) is the larger of the two codes' estimates, so point 234 passes.
- The CutTools difference at one forced point of g g > t t~ g (1.2e-15 of the sizes, not explained).
- The couplings and widths of the bridge: done in its step 1 (below), from the card rather than from
  MadMatrix's `Parameters`; the widths follow eefebf0156 through `write_loop_couplings`'s zero_widths.
- Committed on 2026-12-25 as 2c477ba9a7; 0341291e0a merges the integration tip e9e93f5acc into it
  without conflict (`loop_exporters.py`, `model_handling.py` and `test_madmatrix_writer.py` change on
  both sides, in separate places). Not pushed.
  On the merged tree the grouped p p > e+ e- j output changes: its P directories are named `epem`
  instead of `LxL`, P3_QQx_epemg has 4 flavour rows instead of 8, and its `loop_matrix.f` and
  `COLLIER_interface.f` carry the COLLIER global-cache fix. The harness passes on it with libraries
  6|7|1: 96 points at threshold 1e-3 (codes equal, answers within 2.2e-4 of the bound, the 4 filter
  files equal), and 20 points forced to the rescue (all rescued, stable, coefficients within 5.0e-16
  of the group norm against the bound 1e-12).
- The bridge's build: the reduction shims (`Loop*.f90`) and `LoopQuadKinematics.inc` are not copied into
  outputs yet (only the `.h` and `.cc` files are); COLLIER must be linked statically into the
  virtual's library, with hidden symbols (`-Wl,-load_hidden,<path>/libcollier.a` with ld64, since
  `-Wl,-hidden-lcollier` takes the dylib when HEPTools has both libraries; `--exclude-libs` with GNU
  ld), or the constructor refuses it; and every Virtual of a program must be driven from one thread
  (COLLIER, CutTools, Ninja and the filters' state are global).
- The GPU build is step 5.

## The bridge (2026-12-25)

The plan of the bridge, with its keys, is phase3d-bridge-plan.md in the shared notes of the sessions.

### Step 1: the couplings, the keys and the entry point

**The couplings from the card.** The kernel's couplings (loop, R2, UV counterterm) and its masses and
widths are not taken from MadMatrix's `Parameters`, as "Left in step 4" planned. That class computes its
alpha_s-dependent couplings in SIMD code that has none of the UFO functions of the loop models (cond,
reglog, recms, grreglog, ...), keeps MU_R at its card value (`event_scales`), and since a74be42ce3 drops
the parameters its own couplings do not read. MadLoop instead recomputes the UV counterterms at each
event's MU_R, and its rescue computes them again in quadruple precision. `madmatrix/loop_couplings.py`
therefore writes `LoopCouplings.h` per process: the closure of the kernel's coupling_names and
parameter_names in the model, from the card's external parameters, templated on the real type. The
constants are computed once per run. What depends on aS, G or MU_R is computed per event, from G and aS
as MadLoop has them (MP__G = G and MP__AS = AS in its rescue). `backend/common/LoopModel.h` holds the
arithmetic: a complex type of R, the UFO functions of `model_functions.f`, and for double-double the exp,
log, sin, cos and atan2 that CompleXDW lacks. `LoopModelValues.cc` evaluates the process's
`LoopCouplings.h` in double and in double-double. It is compiled as `LoopVirtual.cc` is (strict
arithmetic), because the kernel's build may use fast-math, which double-double does not survive, and
the same file gives the rescue its double-double couplings. The rescue's C interface is therefore
unchanged. The widths the run compiles as zero (eefebf0156) are zero here too. loop_sm, loop_sm-ckm and
loop_qcd_qed_sm compile with every coupling, in both types.

**The keys** (UMAMI 1.6 draft): UMAMI_OUT_LOOP_ACCURACY (29) and UMAMI_OUT_LOOP_RETURN_CODE (30); no new
input or metadata key. The kernel gains MadLoop's split orders and the powers of each loop squared
order (`nsplitorders`, `split_order_names`, `sqso_powers`) for the metadata.

**The entry point** `backend/common/LoopUmami.h`: the class `UmamiLoop<Kernel>`, and the macro
`MADMATRIX_LOOP_UMAMI_ENTRY_POINTS` that makes a library's UMAMI functions. For each call it does what
the harness does: improve the momenta, plan the page, run the kernel, then evaluate or call, and run
the rescue on the flagged events. The Born is computed only where the set-up of the filters needs it
or the caller asks for it (UMAMI_OUT_MATRIX_ELEMENT). The couplings are cached while G, aS and MU_R
repeat. A library-wide mutex lets only one thread drive the calls, since the reductions keep global
state. Paths: `MadLoop5_resources` beside the library by default; `madmatrix_loop_set_paths` (outside
UMAMI) sets MadLoopParams.dat, the filter prefix and the rescue library before the first call, because
MadFKS's filters live in its P directory. `madmatrix_loop_ninjars_retry` and `madmatrix_loop_error`
give the NinjaRS statistics of the last event and the last error. The options are those of the plan.
The three that MadLoop reads at its initialisation are refused after the first call, and
`umami:loop_force_stability_check` accepts only 1.

**Validation** (the harness, 200 points, SIMD, libraries 6|7|1, threshold 1e-3, rows shuffled,
ImprovePSPoint 2, HelicityFilterLevel 2):

| Check | q q~ > w+ g (loop_sm-ckm, 17 couplings, 1 mass or width) | u q > u q [QCD QED] (loop_qcd_qed_sm, 39 couplings, 6 masses and widths) |
|---|---|---|
| Couplings and parameters against MadLoop's, double | identical | identical |
| The same in double-double against MadLoop's MP__ | identical | identical |
| UMAMI against MadLoop: codes equal, answers vs bound | 200 equal, 9.302e-04 | 200 equal, 4.193e-04 |
| UMAMI against the direct C++, bit for bit | 200 of 200 | 200 of 200 |
| Filter files of the UMAMI instance vs MadLoop's | 4 equal | 2 equal |
| Forced rescue (threshold 1e-16, 24 points): rescued and stable, bit for bit | 24, 24 of 24 | 24, 24 of 24 |

All points go in one `umami_matrix_element` call. In a first version the direct C++ computed its
couplings in the fast-math driver, and in the CKM case it agreed bit for bit at only 1 point of 200
(2e-13). Since both paths compute their couplings in `LoopModelValues.cc`, they agree everywhere.

### Step 2: the virtual in the mg7 output

`output --me_exporter=mg7` writes, for each P directory with a virtual, `SubProcesses/PMM_B<n>_V`
beside its Born and reals (`ProcessExporterMadMatrixNLOReal.generate_virtual_process`,
`madmatrix/nlo_virtual.py`). The Fortran virtual `V<process>` stays: its runtime switch and the
bridge are step 3, its removal G7. The directory holds:

- `LoopNumerator.h`, the kernel, with the rescue's second flavour table under
  `MADMATRIX_LOOP_QP_FLAVOUR_COUPLINGS` (the harness's macro until now);
- `LoopCouplings.h` (step 1), with the widths of `_configure_nlo_process_exporter`'s rule
  (`nlo_zero_widths`, shared by both);
- `LoopUmami.cc`, which expands `MADMATRIX_LOOP_UMAMI_ENTRY_POINTS`, with the filter prefix of
  MadLoop's `proc_prefix.txt` (empty in FKS) and a fingerprint of the kernel and couplings;
- `LoopRescue.cc`, when a reduction has a quadruple precision;
- `LoopBuild.mk`, the reductions that MadLoop's virtual of the same P directory links (its
  makefile's `LINKLIBS`, through `loop_libraries`, moved from the harness);
- export lists for ld64 and GNU ld;
- `makefile`, a link to `madmatrix.mk`.

The loop routines are written once for the output, in `src/LoopHelAmps_<model>.h`, at
`finalize_nlo_model`. The tree routines of the virtual's Born and counterterm calls are added to the
output's tree model, so they are in `src/HelAmps_<model>.h` and the harness's `LoopTreeHelAmps`
header is not needed. The low-memory multicore generation merges the loop routines as it merges the
tree ones: with it, p p > t t~ [QCD] gives the same files. At finalize, each `nlo_virtual_manifest.json` is checked against both headers: a routine
without a C++ form stops the output. A virtual that the generator cannot write (a
`LoopNumeratorError`, or an OLP) keeps the Fortran one, with its reason in the manifest. At G7 this
becomes a refusal, as for the Born (done in step 8).

`madmatrix.mk` builds the library when the directory holds `LoopNumerator.h`. The build uses the
backend's flags in double (`FPTYPE=d`; a GPU backend or DUAL=1 is refused) and the run's
`NLO_REAL_STRICT=1`, so the kernel is compiled without fast-math, as the Born is.
`LoopVirtual.cc` and `LoopModelValues.cc` are always strict. The Fortran shims are compiled with the
reductions' modules. CutTools and COLLIER are linked statically, because their state is global: the
library has its own copies, separate from the Fortran MadLoop's. Ninja is linked as MadLoop links it.
The library exports only its entry points. The rescue library
(`lib<library>_rescue.so`, in `lib/` beside it, which is where the entry point looks by default)
has the kernel in double-double: CompleXDW's default modes, -O2, the backend's flags, the FMA
rule of `madmatrix.mk`'s dd builds, and no SLP vectorizer for clang's scalar build. It exports
only its four entry points. Both are linked by the C++ compiler, with the Fortran runtime and
libgcc (CutTools' software quadruple precision under clang++). They are not linked by gfortran,
which would drop the compact unwind tables on macOS. The P directory's `nlo_real.mk` builds
the virtual for the Born's CPU backend, and its build depends on the virtual's sources. The NLO
output copies the shims and `LoopQuadKinematics.inc` into `backend/common`; an LO output does
not.

The card of an NLO output has no `aS` or `MU_R` (the run sets them), so the entry point takes them
from the card only when the card has them. Otherwise a call must give them, or it is refused.

**Checks** (laptop, arm64, `simd_128`):

- Unit tests: `tests/unit_tests/loop/test_nlo_virtual.py`.
- The harness now writes its kernel and rescue with `nlo_virtual`. It passes as before: CKM 60
  points and 12 forced to the rescue, u q > u q [QCD QED] 60 points, every check passed.
- u u~ > t t~ [QCD]: the library of the output (a dlopen through UMAMI, 40 points at
  mu_R = sqrt(s)) against the output's own MadLoop virtual (`libMadLoop.a` with a driver doing what
  BinothLHA does: `FORCE_STABILITY_CHECK(.TRUE.)`, and `UPDATELOOP` set before
  `UPDATE_AS_PARAM`). The Born agrees to 1e-15, the finite part and both poles to 2.3e-14. All 40
  return codes are equal, and the helicity filter file is identical. A first driver without
  `UPDATELOOP` left MadLoop's UV counterterms at the card's mu_R: the finite parts differed by
  alpha_s/(2 pi) (4/3) log(s/M_Z^2) times the Born. A second without `FORCE_STABILITY_CHECK`
  gave other codes in the filter set-up.
- p p > t t~ [QCD] (grouped, three P directories): the three libraries build in 7 to 15 s each.
  The library and rescue of u u~ > t t~ build in 8.5 s. Neither build gives a warning.

Not done here: a P directory and its mirror (u u~ and u~ u) each have a library of their own, as
each has its own Fortran virtual. One library could serve both, with the initial momenta swapped.

### Step 3: the Fortran bridge

The P directory of an mg7 output calls its C++ virtual through MadLoop's own entry points, so
`BinothLHA.f`, `check_poles.f` and `check_sudakov.f` are those of a Fortran output.

- `SubProcesses/virtual_madmatrix.f` (a template, linked into each P directory with a C++
  virtual) defines `SLOOPMATRIX(HEL)_THRES_FLAVOR`, `GET_NSQSO_LOOP`, `GET_ANSWER_DIMENSION`,
  `GETORDPOWFROMINDEX_ML5`, `ML_GET_RET_CODE_LIBRARY`, `FORCE_STABILITY_CHECK`,
  `SET_FORBID_HEL_DOUBLECHECK` and `COLLIER_COMPUTE_UV/IR_POLES`. It also defines MadLoop's
  `COMMON/USERCHOICE/USERHEL`. Its constants come from the P directory's `nlo_virtual.inc`.
- `Source/BornSupport/mc_virtual_madmatrix.f90` (in `libmc_born_support`, which exports its
  module) loads the library. It uses the Born's loader through public aliases
  (`mmb_backend`, `mmb_card`, `mmb_library_file`, `mmb_open`, `mmb_instance`), so the virtual
  finds its library, backend (`MG7_NLO_BORN_BACKEND`, `MG7_NLO_REAL_LIBRARY_DIR`) and card
  as the Born does.
- At load the module checks the UMAMI version, the fingerprint, the split orders and the CDR
  scheme. It then reads the squared orders and their powers. It finds `MadLoop5_resources`
  where MadLoop's `SETMADLOOPPATH('auto')` does (`./`, `./MadLoop5_resources/`,
  `../MadLoop5_resources/`, then beside the executable) and passes it with `PROC_PREFIX` to
  `madmatrix_loop_set_paths`.
- A call is one event of `umami_matrix_element`. The scale and g are `MU_R` and `G` of the
  model's COMMON blocks at the time of the call. ANS(k, 0) is the sum over the chosen squared
  orders, and ANS(0, 1:) is zero. MadLoop gives the Born of each Born squared order there; its
  one reader, `born_hel_from_virt` in `BinothLHA.f`'s sampled helicities, feeds only a check
  that is commented out. A flavour outside 1 to `NLO_VIRTUAL_NFLAVOURS` (MadLoop's
  `NVIRTUAL_FLAVORS`) gives zeros, as in MadLoop; the return code and accuracies are then left
  as they are, where MadLoop copies those of its previous call. PREC_ASKED changes
  `umami:loop_threshold` when it changes. The options MadLoop reads at its initialisation are
  kept until the library is loaded. A change after the first evaluation, or
  `FORCE_STABILITY_CHECK(.FALSE.)`, stops the run. `ML_GET_RET_CODE_LIBRARY` inverts
  `SET_RET_CODE_U`: the C++ has no IREGI, so a U of 3 is TIRust.
- `nlo_virtual.mk`, which the mg7 output's `makefile_fks_dir` includes after `LIBDIR`, sets
  `libmadloop = virtual_madmatrix.o` and empties `libcuttools`. MadLoop's virtual is then
  neither compiled nor linked, and the reductions live in the C++ library only.
  `make NLO_VIRTUAL=fortran` links MadLoop instead (an identity file relinks the programs when
  it changes), for comparisons until G7 (removed in step 8). A Fortran output is unchanged: its makefile is the
  template's, and it has no `nlo_virtual.*`. Only `libmc_born_support`'s export list gains a
  pattern.

One trap: MadLoop's `SLOOPMATRIX_THRES_FLAVOR` is not "the sum". It evaluates helicity `USERHEL`,
which `SLOOPMATRIXHEL_FLAVOR` sets and leaves set. After a helicity call, the next call without a
helicity gets that helicity alone: this is why `BinothLHA.f` passes HEL = -1 and
`check_sudakov.f` resets USERHEL. The bridge keeps this. A first version, which summed, differed
from MadLoop on every point after a helicity call.

**Checks** (laptop, arm64, `simd_128`, u u~ > t t~ [QCD]):

- `compile FO` of the output builds the P directory without MadLoop: `V*/` has no object and
  `check_poles` links no reduction library. Its check_poles passes 20 of 20 points and reports
  `MG7 NLO virtual: PMM_B1_V uses .../libmadmatrix_loop_sm_PMM_B1_V_simd_128_d.so`.
- check_poles linked with MadLoop (`NLO_VIRTUAL=fortran`), from the same empty filters: also
  20 of 20. The poles of the virtual agree to 2.5e-13 (relative), the counterterms exactly,
  and the helicity filter files are identical.
- A point driver of MadLoop's interface, linked once with the bridge and once with
  `libMadLoop.a`, on 40 points at mu_R = sqrt(s), with the sum and helicities 1 to 4 (200
  calls). Every return code and `ML_GET_RET_CODE_LIBRARY` is the same. The Born agrees to
  9.5e-15. The finite part and the poles agree to 1.5e-11 at worst, for a helicity of size 3e-5
  whose accuracy MadLoop puts at 4e-11. The filter files are identical.
- Unit tests: `tests/unit_tests/loop/test_nlo_virtual.py` (the include, the fragment, and
  make's default goal with it), and the virtual loader's UMAMI enumerators in
  `test_nlo_real_offload_contract.py`.
- Gate G7 (`test_fortran_me_inventory.TestGateG7`, grouped p p > e+ e- [QCD]): the edges of
  BinothLHA.f and check_poles.f into MadLoop are gone, so its allow-list is empty. No run-time
  program of an mg7 output calls a generated Fortran matrix element. What G7 still needs is the
  removal of MadLoop's files from the output (step 8).

Not checked yet: Linux (the version script and the `-z defs` of `libmc_born_support`).

### Step 4: per-point validation

Each output below is `--me_exporter=mg7`, generated and compiled with `compile FO`, whose
check_poles goes through the bridge. In every P directory a driver of MadLoop's interface,
`SLOOPMATRIXHEL_THRES_FLAVOR`, is linked twice: once with `virtual_madmatrix.o` and once with
`libMadLoop.a` (`make NLO_VIRTUAL=fortran libMadLoop.a`). Each link starts from empty filters
and evaluates the same RAMBO points (MadLoop's `check_sa.f`) at mu_R = sqrt(s), with every
virtual flavour of the directory (`VIRTUAL_FLAVOR_INDEX_D`). Criteria (b) and (c) are taken
per (point, flavour) and squared order; the filter files are compared byte for byte.

| Output (laptop, arm64, `simd_128`) | P dirs | check_poles | Rows | Return codes | (b) worst / bound | Born |
|---|---|---|---|---|---|---|
| p p > t t~ [QCD], grouped | 3 | 3 x 20/20 | 90 | 216, 236 | 6.5e-6 | 1.1e-14 |
| p p > t t~ [QCD], ungrouped | 3 | 3 x 20/20 | 90 | 216, 236 | 6.5e-6 | 1.1e-14 |
| p p > e+ e- j [QCD], grouped (2 flavours) | 6 | 6 x 20/20 | 240 | 216, 236 | 1.5e-5 | 9.0e-14 |
| p p > e+ e- j [QCD], ungrouped | 12 | 12 x 20/20 | 240 | 216, 236 | 2.6e-5 | 8.5e-14 |
| p p > w+ j [QCD], CKM, grouped (4 flavours) | 6 | 6 x 20/20 | 480 | 216, 236 | 1.1e-5 | 2.4e-14 |
| p p > w+ j [QCD], CKM, ungrouped | 18 | 18 x 20/20 | 360 | 216, 236 | 1.1e-5 | 2.4e-14 |
| p p > t t~ j [QCD], grouped | 7 | 7 x 20/20 | 105 | 216, 236 | 2.2e-4 | 8.1e-14 |
| p p > t t~ QCD^2<=99 QED^2<=99 [QCD], loop_qcd_qed_sm, grouped (flavours 1, 2, 5; 4 loop and 3 Born squared orders) | 6 | 6 x 20/20 | 150 | 216, 236 | 2.1e-4 | 1.6e-14 |
| u u~ > e+ e- [QED] --ewsudakov, loop_qcd_qed_sm_Gmu_forSudakov (EW loops), with helicities 1, 4, 13, 16 | 1 | 20/20 | 110 | 216, 236 | 3.4e-5 | 7.5e-14 |
| p p > e+ e- j j [QCD], grouped | 11 | 11 x 20/20 | 540 | 216, 236, 237 | 0.11 | 2.6e-14 |

Every return code and `ML_GET_RET_CODE_LIBRARY` is the same, and every filter file is identical.
"(b) worst / bound" is the largest difference of the finite part or a pole, over the sum of
their sizes, divided by max(1e-9, the accuracy of the point): 1 would fail. "Born" is the
relative difference of ANS(0, 0). The driver and its scripts are in `~/Documents/p3d_work/bridge/vck`
(not in the repository).

**Forced rescue** (PREC_ASKED = 1e-16, mu_R = MZ, 12 points): u u~ > t t~, a grouped
e+ e- j directory (u u~ and d d~ rows) and the EW virtual. Every call goes to quadruple
precision in both virtuals, with the same codes (329 and 349), (b) passed, and identical filters.
At the default threshold no RAMBO point above needs the rescue. The rescue fraction of a run is
counted in steps 5 and 7.

**check_sudakov** does not link in an mg7 output, whichever virtual it takes: the mg7 Sudakov
wrapper has no `sdk_get_ncomb` and `sdk_get_hels` (Phase 3f, "Left" item 2: check_sudakov keeps
its Fortran). Its virtual calls, the sum and `SLOOPMATRIXHEL_THRES_FLAVOR` with one helicity,
are those of the driver above, checked on the EW process.

Found and changed in this step:

- The C++ entry point refused a flavour or helicity index out of range with an empty
  `madmatrix_loop_error`; it now names the index and the library's count.
- MadLoop gives zeros for a flavour outside 1 to `NVIRTUAL_FLAVORS`, and the bridge stopped.
  The bridge now gives zeros too. The count is `flavour_count` in the manifest, which
  `nlo_virtual.inc` passes as `NLO_VIRTUAL_NFLAVOURS`. No run asks for such a flavour:
  `BinothLHA.f` stops on a flavour below 1, and the zeros of `VIRTUAL_FLAVOR_INDEX_D` are the
  padding after the last FKS configuration.

### Step 5: the virtual of a fixed-order cohort in one call (2026-12-26)

The user's answer to "Postpone batching of the virtual to the GPU phase?" was "Batch it now".
A fixed-order cohort (`vector_size` > 1) now evaluates the virtuals of its draws in one call of
the library, as it does its Borns and reals.

#### One helicity per lane in the numerator

A page of the virtual used to take one helicity for all its lanes: `KernelPage::run` looped over
every helicity that some lane needed and set it in all lanes. A page whose lanes asked for
different helicities, which is what MC over helicities gives, therefore cost as many passes as
it had distinct helicities. The step 7 measurement found batched and single equal (1.00x) on such
pages.

Two ways out were compared:

- (a) each lane takes its own helicity, through the helicity of its external wavefunctions, as
  the MadMatrix Born and reals of mg7 already do;
- (b) the bridge or the library sorts the requests by helicity, so that each page has one.

(a) is in. `tree_amplitudes` takes the helicity of each leg as a SIMD vector (`hel_sv`), and
`KernelPage::run` gives each lane its own list of helicities. A page makes as many passes as
its lane with the most helicities. That is one pass with MC over helicities, whatever the mix of
the page, and the old number of passes when every lane sums. Reasons:

- it is the code that stays: no ordering of the requests in the bridge or the library, no page
  that waits for requests of its helicity, and the same scheme as the Born and the reals;
- sorted pages are full only when 4 or 8 requests share a helicity. A t t̄ j cohort of 16
  draws spreads over up to 32 helicities, so most sorted pages would be partial;
- the per-lane kernel is not slower on pages of one helicity: the only extra work is filling the
  helicity vector per lane once per pass.

Laptop, `simd_128`, g g → t t̄ g, 64 events, ratio of 64 single calls to one batched call (the
machine was loaded, so only the ratios mean something):

| Requests | union of helicities (before) | per lane (now) |
|---|---|---|
| one helicity | 1.07 | 1.08 |
| mixed helicities | 1.02 | 1.07 |
| mixed, sorted by helicity | 1.09 | 1.11 |
| summed over helicities | 1.85 | 1.79 |

The values are bitwise the same before and after in all four modes, and batched equals single.
The AVX2 and AVX-512 ratios on manneback belong to step 7.

#### The prefetch

The cohort (`mint_module` `evaluate_fo_cohorts`) has a draw stage, a dispatch and a point stage.
The virtual uses all three:

1. **Draw stage, both modes.** Each draw draws the two uniforms of its virtual per Born class:
   the decision of the virtual trick (`fks_buffered.f`) and the helicity pick (the
   `PickHelicityMC` of the mg7 output, rewritten by `born_support.py`). It draws them whether or
   not the virtual is prefetched, so the random numbers do not depend on the prefetch.
   `draw_virtual_uniforms` stores them per lane. `virtual_uniform` gives them to the draw whose
   lane `virtual_lane` names. Outside a cohort it draws `ran2()` as before.
2. **Prefetch pass.** After recording its Born, a draw with a virtual (decision taken with its
   uniform) lists the virtual with its FKS configuration, Born point, g and Ellis-Sexton scale
   (`fo_prefetch_born_nbody`, `fo_virtual_request`).
3. **Dispatch.** After the Born and real dispatch, the record pass
   (`fo_virtual_prefetch_dispatch`) calls `binothlha_amp_frame` for each listed virtual, in the
   state the integrand will have. `BinothLHA.f` picks the helicity from the Born, which is now
   in the cache. `virtual_madmatrix.f` then records the call (`mmv_record`) instead of making
   it.
4. **Point stage.** The first virtual of the integrand evaluates every recorded request: one
   UMAMI call per requested precision, with one helicity or -1 (sum) per event, and per-event
   accuracy and return code. Each virtual then takes its answer by matching every bit of its
   momenta, helicity, flavour, g, scale and precision. A virtual that matches nothing is
   evaluated alone, so a miss costs time and never changes a result.

The calls that set up the run or a flavour (pole check, helicity filter, first point of a
flavour) are never recorded. `BinothLHA.f` leaves them to the integrand.

Switches: `MG7_FO_VIRTUAL_PREFETCH=0` turns off the record pass only. `MG7_FO_REAL_PREFETCH=0`
(mode 1) turns off all prefetching but keeps the cohort's picks and draws. Each job prints:

- `Fixed-order virtual prefetch: listed N, left to the integrand (set-up) M`;
- `MG7 NLO virtual prefetch: recorded, taken, unused, evaluated alone, library calls`.

The interface is the one the GPU will use: one call for all requests of a cohort, with
per-event accuracy and return code. The reductions still run one event at a time on one thread.

#### Random numbers

At `vector_size` > 1 the two uniforms of a draw's virtual are now drawn in the draw stage, not
where the virtual is evaluated. Results at a given seed therefore change within statistics
against the cohort runs before this step. Not affected:

- `vector_size` 1, where there is no cohort;
- outputs with `--me_exporter=fortran`, whose fixed-order runs have no cohort (mode 0) and
  whose `PickHelicityMC` is not rewritten.

#### Checks

Laptop (Apple M-series, `simd_128`), seed 42, `req_acc_FO` 0.01, `vector_size` 16. Three runs
per output:

- `on`: everything prefetched;
- `voff`: `MG7_FO_VIRTUAL_PREFETCH=0`, the virtuals evaluated alone;
- `off`: `MG7_FO_REAL_PREFETCH=0`, nothing prefetched.

| Output | on, voff, off | σ (pb) | virtuals recorded / unused / alone = set-up |
|---|---|---|---|
| p p → t t̄, grouped | byte-identical (HwU, summary, results) | 625.7 ± 2.9 | 5,991 / 0 / 51 = 51 |
| p p → t t̄, physical flavours | byte-identical | 625.3 ± 2.9 | 5,962 / 0 / 51 = 51 |
| p p → e⁺e⁻ j, grouped, several flavours per page | on = voff byte-identical; off differs in one job at 5e-7 (below) | 1120 ± 5.7 | 89,931 / 0 / 98 = 98 |

- **A last page that is not full**: 26,244 points per iteration is 1,640 pages of 16 and one
  of 4.
- **A virtual fraction below 1**: t t̄ evaluates the virtual at 12 % of its points (gg: 3,251
  of 26,244), e⁺e⁻ j at 3 to 15 %.
- **Rescued points**: with `PrecisionVirtualAtRunTime` 1e-13, the grid set-up of grouped t t̄
  rescues 473 (gg), 105 and 100 points in quadruple precision. Its logs are byte-identical on
  and voff. The integration jobs could not be compared: the run interface splits a job by its
  set-up time, so the slower `on` run split gg into two jobs with their own seeds. At 1e-11 (two
  rescues, no split) the whole run is byte-identical.
- **`vector_size` 1** (no cohort): byte-identical to the G7 output (`de87356eb8`), 626.8 ± 3.0
  pb, both with the same helicity filters.
- **e⁺e⁻ j, `off` against `on`**: one job (`P0_Qg_Qemep`, `G1_3`) moves at the last digit of its
  channel probabilities after its first iteration, and the total at 5e-7. The virtuals cannot
  cause it: `off` and `voff` draw the same numbers and both evaluate every virtual alone, and
  `on` = `voff`. The difference is between the Born and real batches (mode 2) and their single
  evaluation (mode 1), and it is older than this step: the same output generated at
  `de87356eb8` gives mode 2 and mode 1 HwU files that differ in one scale-variation weight at
  the last printed digit (1078.5114 against 1078.5115). Phase 3c checked mode 1 against mode 2
  for Drell-Yan, t t̄, W+j and t t̄ j, not for e⁺e⁻ j. The cause is below ("The e⁺e⁻ j
  difference between real modes 1 and 2").

The number of virtuals per library call follows `vector_size` × the virtual fraction: 3.8 for
gg → t t̄ at 16 lanes and 12 %, 1.1 for the e⁺e⁻ j channels at 3 %. A larger `vector_size`
batches more; the GPU will need it.

#### The e⁺e⁻ j difference between real modes 1 and 2

Found 2026-12-26, older than step 5. It comes from the real matrix elements: from the helicity
filter that a MadMatrix library learns at run time, not from the order of a sum.

**Where it is.** It is reproduced on the one job alone: MINT0 of `all_G1`, then the split job
`G1_3` from its grids, at seed 42.

- MINT0 writes bitwise the same grids in modes 1 and 2, and with the kinematics reuse off.
- From those grids, `G1_3` gives 81.414366 (mode 2, and mode 2 without kinematics reuse)
  against 81.413720 (mode 1).

With `MG7_ME_JOURNAL=1` (every real request, inputs and result in hexadecimal) both modes
evaluate the same 199,040 real requests in the first iteration of `G1_3`, in another order. All
results are bitwise equal except two: the first two requests of the job (the two flavours of the
first point, the first call of their library).

| | the job's first real (row 3) | its other flavour (row 4) |
|---|---|---|
| mode 2 | `3F630F8B0E9EF42E` | `3F86725A1407FFB3` |
| mode 1 | `3F630F8B0E8CA02F` | `3F86725A13F8CDF3` |

They agree to 2.7e-10 (relative). The first iteration's sums then differ in their last bits, and
so do the grids that MINT adapts on them. Every later point moves by a few ulps of √s (tail
5e-9), and the job's result moves by 8e-6 relative, well inside its error. The Born is not
involved: the bridge installs its helicities (`learned = nlearn`), and MINT0, which evaluates the
same Borns, is bitwise identical.

**Why.** A MadMatrix library learns its good helicities from the first `goodHelScanEvents` (16)
events it is called with (`learn_good_helicities`, `backend/*/umami.cc`, madevent's `limhel`
rule). Every call, the learning call included, is evaluated with the helicities learned so far:

- mode 1 calls the real library with one event, so the first event is evaluated with the
  helicities that this event alone keeps;
- mode 2's first call holds a batch, so the same event is evaluated with the helicities that its
  first 16 events keep.

A helicity below `limhel/ncomb` of the sum at the first point, but above it at another of the 16,
is thus in one result and not in the other. From the 16th event on the two modes use the same
set. Every MadMatrix library behaves this way, LO included: an event's result depends, below
`limhel`, on how the first 16 events of the run are grouped into calls. The Fortran standalone
(`matrix_standalone_v4.inc`) instead sums every helicity in its learning calls.

**Not corrected here.** The fix belongs in the three `umami.cc` backends (simd, cpu, gpu), shared
by LO and NLO, and it is not a small change:

- cap the scan at the events still to learn (`nlearn - learned`), so that the learned set is that
  of the first 16 events whatever the calls;
- evaluate those events with every helicity, as the Fortran does, and the other events of the
  same call with the learned set. That is two `sigmaKin` passes in a learning call, with their
  squared orders, diagram weights and drawn helicities.

It interacts with helicity recycling (`hrStale`) and the C-parity verdict. Its effect is below
`limhel` on at most 16 events per library per job. It changes the first results of every
MadMatrix output (LO too); no IOTest golden contains `umami.cc`. Proposed as a follow-up.

### Step 6: the virtual of an MC@NLO cohort in one call (2026-12-26)

An MC@NLO cohort (`vector_size` > 1) now evaluates the virtuals of its draws in one call of the
library too. It reuses the prepare stage of the cohort (`prepare_native_borns`,
`mc_native_cohort.f90`, `16484b38e3`, merged as `6b597a0f9f`) and the store of step 5. It adds
no second mechanism: no suspension point in the draw, no new cohort stage.

- **Draw, both modes.** In the loop that chooses the FKS group of each draw,
  `native_virtual_draws` draws the two uniforms of the draw's virtual: the decision of the
  virtual trick in `bornsoftvirtual` (`fks_singular.f`) and the helicity pick. It does this
  whether the virtual is prefetched or not. MC@NLO evaluates one virtual per draw, the one of
  the n-body sector of its group, so there is one Born class.
- **Record pass, after the Born dispatch** (`record_native_virtuals`). Each sector is selected
  once for all its draws, as for the Borns. For each draw, `record_native_virtual` repeats the
  steps of `sigintF_advance` up to its call of `bornsoftvirtual`, on a copy of the draw's point:
  - the decision, with the draw's uniform;
  - `generate_born_contribution`, which reuses the Born point that the stage sampled;
  - `set_cms_stuff`, the cuts of the n-body point, and `set_alphaS`.

  It then calls `binothlha_frame` in record mode, which picks the helicity from the Born (now
  in the cache) and records the request.
- **The draws** run as before with `virtual_lane` set to their lane. The first virtual of the
  cohort evaluates every recorded request in one call per precision. The others take their
  answer from the cache.

A request whose state the draw does not reproduce is left unused, and the draw evaluates its
virtual alone. So a miss costs time and never changes a result. The record pass is left out:

- with FxFx (`ickkw` 3), whose scales the draw sets later;
- during the training and validation of the Born spread (`born_spread_phase` 1 and 2), which
  draw no decision;
- with `MG7_MC_VIRTUAL_PREFETCH=0` (the check that the prefetch changes no result);
- with `MG7_MC_BORN_PREFETCH=0`, which leaves out the whole stage after the group choice.

The draws of a cohort that get their virtual are since chosen together, in full SIMD pages
(`nlo_virtual_full_lanes.md`; `MG7_MC_VIRTUAL_LANES=0` lets each draw decide alone).

The uniforms are drawn only in an output whose Borns the stage can batch
(`born_prefetch_available`, mg7). An output with `--me_exporter=fortran` keeps `ran2()` where
the virtual is evaluated, so its events are unchanged.

Each job prints:

- `MC@NLO virtual prefetch: left to the draws (set-up) N`;
- the `MG7 NLO virtual prefetch` line of step 5.

`mmv_report` now prints that line also when nothing was recorded but virtuals were evaluated
alone.

#### Random numbers

At `vector_size` > 1 the two uniforms come before the draws of the cohort. The events of an mg7
output at a given seed therefore change against those before this step. They do not change:

- at `vector_size` 1, where there is no cohort;
- for `--me_exporter=fortran`.

#### Checks

Laptop (Apple M-series, `simd_128`), seed 42, 1000 events without shower, `vector_size` 8.
The md5 is that of the event file without its header. Three runs per output:

- `on`: everything prefetched;
- `voff`: `MG7_MC_VIRTUAL_PREFETCH=0`;
- `off`: `MG7_MC_BORN_PREFETCH=0`, nothing prefetched.

| Output | on, voff, off | σ (pb) | virtuals recorded / unused / alone = set-up |
|---|---|---|---|
| p p → t t̄, grouped | byte-identical (`79534ac03edd`) | 623.6 ± 3.0 | 5,468 / 0 / 62 (run before the set-up line) |
| p p → t t̄, physical flavours | byte-identical (`da7a4f880415`) | 623.6 ± 3.0 | 5,468 / 0 / 62 = 62 |
| p p → e⁺e⁻ j, grouped, several flavours per cohort | byte-identical (`d0c898b22952`) | 1126 ± 11 | 49,848 / 0 / 173 = 173 |

The grouped p p → e⁺e⁻ j outputs of steps 5 and 6 were written after G7, so they summed the
virtual over the helicities (fix 9 of the review below). Their identity does not cover the pick
of a helicity per row. Grouped p p → W⁺ j, after the fix, covers it in FO and MC@NLO.

- **Set-up calls**: the record pass of the first cohort of a job runs before any draw. Each of
  its draws whose flavour has not been checked yet is a set-up call, so a job evaluates up to 8
  virtuals alone per flavour.
- **Rescued points**: grouped t t̄ with `PrecisionVirtualAtRunTime` 1e-13 rescues 844 points in
  quadruple precision. on and voff give the same events (`a5c6b57a31b7`). That run has 1 miss
  in 5,465 requests. For a flavour that sums its helicities, `BinothLHA.f` checks the poles at
  every point. A point that fails the check marks the flavour unchecked again, and the next call
  is a first point (summed, at the looser first-point precision). The q q̄ job of the grid
  set-up made three first-point calls instead of one, and one of them came after its lane had
  been recorded. That behaviour is MadLoop's, shared with Fortran outputs, and it changed nothing
  in the events. At the run tolerance (1e-3) there was no miss.
- **Cohorts that are not full**: 5 of the 87 jobs of the t t̄ and e⁺e⁻ j runs have one (their
  draws are not a multiple of 8).
- **A virtual fraction below 1**: the virtual is evaluated for 4.2 % of the t t̄ draws (5,530
  of 131,062) and 2.6 % of the e⁺e⁻ j draws. That is 2.4 virtuals per library call for t t̄ at 8
  lanes.
- **`vector_size` 1**: the events are byte-identical to those of the G7 output (`de87356eb8`),
  622.2 ± 2.9 pb, with the same helicity filters (`210f388641ef`).

### Step 7: rates and timing on manneback (2026-12-26)

Jobs 12476009 (cells: P3 t t̄, P2 e⁺e⁻ j, P5 W⁺ j with CKM; seeds 42-44), 12476010 (t t̄ j, seeds
42 43, and MC@NLO) and 12476011 (e⁺e⁻ j j, seeds 42 43). Each job had one exclusive CascadeLake node
(Xeon Silver 4214, 24 cores) and ran `tree6` = `be9053c537` (steps 5 and 6). There is one grouped
mg7 output per process, compiled for AVX2 (`simd_256`) and AVX-512 (`simd_512`), and one
`--me_exporter=fortran` output (MadLoop, F). Per seed, in an order rotated by seed:

- v16 on: `vector_size` 16, virtuals batched;
- v16 voff: `vector_size` 16, virtuals one by one;
- v1: `vector_size` 1;
- F: in the AVX2 block only.

Wall times are of `launch NLO -x` on 24 cores and compare only within a job. "Virtual" is the
library's CPU share of the jobs' CPU, from the prefetch lines; F has no such line. Kit:
`p3d/bridge7/kit` on manneback; logs in `bridge7/run_<id>/res`.

#### Rates

Every compile passed its pole checks: P3 60/60, P2, P5 120/120, t t̄ j 140/140, e⁺e⁻ j j 220/220.

| process | phase 4a | v16 on (seeds 42, 43, 44) | v1 | F |
|---|---|---|---|---|
| t t̄ | 658.9(7) | 659.8(8), 660.0(9), 660.0(8) | 660.1, 659.5, 660.0 (8) | 660.4, 659.5, 660.0 (8) |
| e⁺e⁻ j | 161.5(3) | 161.7(6), 161.6(5), 162.0(5) | 160.8(5), 160.9(7), 161.2(6) | 160.6(6), 161.1(6), 161.4(6) |
| W⁺ j | 16104(31) | 15940(55), 15960(57), 16110(50) | 16140, 16100, 15990 (55) | 16150(60), 16050(53), 16120(50) |
| t t̄ j | | 392.3(3.7), 394.7(3.0) | 394.0(2.5), 395.9(2.4) | 394.9(2.4), 396.1(2.3) |

In pb, AVX2. AVX-512 gives the same rates to all printed digits at the same seed and mode.
v16 voff gives the same rates as v16 on (within 0.5 pb for e⁺e⁻ j), so batching the virtual
changes no rate. The v16 W⁺ j rates of seeds 42 and 43 sit 2.2 to 2.6 σ below phase 4a, and their
mean 16003(31) sits 2.3 σ below. The v1 and F runs agree with phase 4a. Since on and voff are
identical, the virtual is not the cause: it is `vector_size` 16 in the Born and the reals, or a
fluctuation. This is left for phase 4b. The v16 t t̄ j errors (3.0-3.7 pb) are larger than v1's
(2.4) at a similar number of points.

#### Time per run and the virtual's share (AVX2)

The first mg7 outputs of P2 (e⁺e⁻ j, 2 virtual rows per P directory), P5 (W⁺ j, 4) and e⁺e⁻ j j
(2 and 10) ran with `HELFILTER_PER_VIRTUAL_FLAVOR = .FALSE.` (fix 9 of the review below), so their
virtual summed over the helicities. The Fortran outputs pick a helicity (".TRUE.", "Do MC over
helicities" in their logs). Those three rows below are therefore from a rerun on an output of
`11cfd52f47` (the NLO branch with this phase merged, fix 9 included), with the Fortran output in
the same job:
- job 12482487: P2 and P5, seeds 42 to 44, mb-cas206;
- job 12482492: e⁺e⁻ j j, seeds 42 and 43, mb-cas203.

These are Silver 4214 nodes, like those of the t t̄ and t t̄ j rows (jobs 12476009 and 12476010).
P3 (t t̄) and t t̄ j have one row per P directory and were not affected.

| process | v16 on | v16 voff | v1 | F | virtual, on / voff / v1 |
|---|---|---|---|---|---|
| t t̄ (s) | 9.7, 9.0, 8.3 | 12.7, 10.1, 8.7 | 12.1, 11.3, 11.3 | 13.0, 14.8, 11.3 | 9.0-9.9 / 9.5-10.4 / 9.3-10.2 % |
| e⁺e⁻ j (s) | 58.3, 71.4, 238 ‡ | 57.2, 70.2, 246 ‡ | 73.4, 74.1, 76.9 | 71.5, 74.5, 74.6 | 1.8-2.6 / 1.9-3.0 / 2.4-2.5 % |
| W⁺ j (s) | 57.3, 52.9, 69.3 | 58.3, 53.9, 69.9 | 68.3, 64.3, 70.6 | 61.5, 60.7, 66.2 | 2.4-2.8 / 2.7-3.2 / 4.0-4.5 % |
| t t̄ j (s) | 301, 267 | 313, 282 | 366, 361 | 429, 431 | 49.2-50.8 / 50.2-52.3 / 33.6-37.3 % |
| e⁺e⁻ j j (s) | 1411, 1509 | 1441, 1561 | 1660, 1863 | 2228, 2504 | 31.3-32.3 / 34.2-35.5 / 27.1-29.9 % |

‡ Seed 44, v16 on and voff only: the refine step evaluated more points there (245600 virtuals
against 90000 to 100000 at the other seeds), and the error is 0.41 against 0.58-0.62 pb. These
two times are not comparable with the others.

The rerun's rates agree with the first run's and with the Fortran output:
- e⁺e⁻ j, v16: 161.6(6), 160.9(6), 161.5(4) pb; v1 160.9 to 161.6; F 160.6(6), 161.1(6),
  161.4(6).
- W⁺ j, v16: 16020(60), 16210(68), 16070(49) pb; v1 16060 to 16150; F 16150(60), 16050(53),
  16120(50). The v16 rates agree with phase 4a, 16104(31), so the low v16 values of the first
  run (above) look like a fluctuation.
- e⁺e⁻ j j: 41.2 to 43.3 pb, errors 0.53 to 0.71 pb. F at seed 42 gives 41.71 ± 0.61 pb in
  2228 s, as in the first run (41.71 pb, 2236 s).

In both runs, v16 voff gives the same rate as v16 on at each seed.

The first run's mg7 times (summed over helicities) were:
- e⁺e⁻ j: v16 on 77.6, 70.3, 98.6 s;
- W⁺ j: v16 on 73.8, 55.9, 59.6 s;
- e⁺e⁻ j j: v16 on 1853 and 1883 s, voff 2219 and 2418 s, v1 2625 and 3054 s; F 2236 and
  2442 s.

- **t t̄ j.** mg7 v16 on takes 284 s against 430 s for F, 1.51 times faster.
  - Batching the virtual gains 4.5 % of the wall time (297.5 s voff): it saves 4-6.5 % of the
    library's CPU (1423 against 1483 s, 912 against 976 s).
  - The virtual is half the CPU. Even a free virtual would make the whole run at most 2 times
    faster.
- **e⁺e⁻ j j, rerun** (job 12482492, 4 h 58 min, every run rc 0, poles 220 of 220).
  - mg7 v16 on takes 1411 and 1509 s against 2228 and 2504 s for F: 1.58 and 1.66 times faster.
    v1 takes 1660 and 1863 s.
  - Batching the virtual gains 2-3 % of the wall time (1441 and 1561 s one by one). It saves
    13-14 % of the library's CPU: 4071 against 4678 s, and 3971 against 4608 s.
  - The virtual is a third of the CPU (31-32 % batched), so even a free virtual would make the
    run at most 1.5 times faster.
  - 2.5 % of the recorded requests went unused again (56209 of 2206527, 51026 of 2191344).
  - The per-call timing of P0_gg_emQQxep reproduces job 12476011's (next subsection): 1.33 per
    helicity, 2.97 summed.
- **e⁺e⁻ j j, first run** (job 12476011, mb-cas216, done after 13 h 18 min, every run rc 0).
  - The rates of all 14 runs agree: 41.7 to 42.8 pb, with errors of 0.5 to 0.8 pb.
  - Its mg7 times summed the virtual over the helicities (see above); the library took 61 % of
    the CPU batched and 70 % one by one.
  - Batched and one by one are not identical, at either seed or backend:
    - AVX2: 42.71 against 42.76 pb at seed 42, 42.61 against 42.59 pb at seed 43;
    - AVX-512: 42.01 against 42.76 pb, 42.63 against 42.59 pb.

    One by one gives the same rate with both backends; batched does not. All are within the
    errors.
  - The difference is explained. A fixed-order total is not reproducible even at one seed:
    the refine steps split their jobs by the CPU time they measure (found by phase 4b). Only
    the grid step ("Setting up grids") can be compared digit by digit.
    - At AVX2 seed 42, that step gives 41.17 ± 0.91 pb in both modes.
    - In all 22 channels (`log_MINT0.txt`), every grid iteration's integral, absolute integral,
      virtual, Born and χ² are the same in both modes, digit for digit.
    - What differs is only print-outs: the scale and alpha_s of the first point, the virtual's
      first-point lines (the record pass evaluates them in another order), the prefetch
      counters and the times.
- **The 2 → 2 and 2 → 2+1 cells.** The virtual is 2-10 % of the CPU, so its batching cannot
  gain more than that. The wall times (10-100 s on 24 cores) differ between seeds by more than
  between modes. The run-level differences there (F against mg7 in e⁺e⁻ j and W⁺ j) are noise
  and overhead, not the virtual.
- **AVX-512 is slower** for every whole run on these Silver 4214 nodes:
  - t t̄ j v16 on: 347 and 323 s against 301 and 267 s for AVX2;
  - v1: 597 and 623 s;
  - e⁺e⁻ j v16 on: 93.5 against 77.6 s (first run, both summed over the helicities);
  - e⁺e⁻ j j: 1.30 times AVX2's time batched, 1.63-1.78 one by one, 2.01-2.09 at vector size
    1 (first run, all summed over the helicities). The rerun has no AVX-512 block.

  The virtual's share rises with AVX-512 (t t̄ 10.4-11.5 %, e⁺e⁻ j 9.2-9.6 %), so the vector
  units run slower there (frequency) rather than the rest of the code.

#### MC@NLO

The MC@NLO runs of job 12476010 stopped at once with rc 0 and no rate. The kit's `run7.sh` passed
the mode (`launch aMC@NLO -x`), so no switch question came. Its answers (`fixed_order=OFF`,
`shower=OFF`, ...) went to the card question, and the run took the default shower, Pythia8,
which is not installed there (rc 0, no rate). Now the kit launches `launch -p -f -x` (MC@NLO events, no shower)
and reports "NO RATE" when the log has no rate. The rerun on the same cells is job 12478009. On
the laptop, MC@NLO u u~ > e+ e- [QCD] in the running toy model gives 500.4 ± 1.8 pb (10000
events), with the prefetch in both passes.

Job 12478009 (2026-12-26, 46 min, all rc 0), t t̄ j, seed 42, `launch -p` with the run card's
`nevents` (10000):

| run | wall AVX2 | wall AVX-512 | σ (pb) | virtual's share AVX2 |
|---|---|---|---|---|
| v16 on | 231 s | 271 s | 405.1 ± 7.7 | 20.6 % |
| v16 voff | 214 s | 273 s | 405.1 ± 7.7 | 22.3 % |
| v1 | 432 s | 800 s | 393.0 ± 3.1 | 14.6 % |
| F | 537 s | | 391.6 ± 3.2 | |

- mg7 v16 is 2.3 times faster than F. Batching the virtual gains nothing visible: the library's
  CPU drops 10 % (778 against 861 s), within the noise of a 4-minute wall time.
- The virtual is a fifth of the CPU here, so a free virtual would make the run at most 1.26 times
  faster.
- With `vector_size` 16 the error is 2.5 times larger (7.7 against 3.1 pb), and the rate 1.5 σ
  above v1 and F. One virtual point causes it (next subsection). The library's answer at that point
  is right; the virtual surrogate's prediction there is not.
- t t̄ j has one virtual row per P directory: the helicity flag (fix 9) does not affect it.

#### The 7.7 pb error of MC@NLO v16: one virtual point (job 12478328)

The error comes from P0_gg_ttxg/GF11.0, iteration 3 of MINT1 (3200 points). That iteration gives
96.56 ± 53.58 against ABS 119.9 ± 3.5, and its virtual 54.47 ± 54.59. One point carries it.

**Reproduction.** The run reproduces on SkyLake (mb-sky007), digit for digit: 405.1 ± 7.7 pb and
the same iteration line. The cell is a copy of run_12476010's AVX2 t t̄ j cell, with print
statements added to BinothLHA.f and fks_singular.f in the copy only. Its MINT integrand is
f(3) = 3.49e5. The other 8 points of GF11.0 with |f(3)| > 2e3 stay below 4.4e3.

**The point.** Born kinematics in the partonic frame (E, px, py, pz in GeV):

```
g   1066.027122347642   0                   0                  1066.027122347642
g   1066.027122347642   0                   0                 -1066.027122347642
t    711.110177375688 -22.665215809320     23.531481763578   -688.971147237394
t~   386.154534283722 -15.588236434575     25.104831360919   -343.966682507301
g   1034.789533035872  38.253452243895    -48.636313124497   1032.937829744694
```

- √ŝ = 2.13 TeV, with a forward gluon (pT 62 GeV).
- μ_R = 206.72 GeV and α_s = 0.105064.
- Helicity picked: MadLoop row 18, (+1, −1, −1, +1, +1), the same row in HelConfigs.dat and in
  the library's table.
- goodhel 1, volh 0.1747, so hel_fact = 1.431.
- Return code 212 (stable, double precision, NinjaRS), accuracy 5.2e-12.

**The same point everywhere (helicity 18).**

| evaluation | Born | finite | single pole | double pole | rc |
|---|---|---|---|---|---|
| in the run (C++ library, double) | 1.10918018989516 | 1.3211471267437815 | 0.10634769966916521 | −0.16692431500317123 | 212 |
| MadLoop Fortran, CTModeRun −1 | 1.10918018989516098 | 1.32114712674220813 | 0.106347699669211565 | −0.166924315003206369 | |
| MadLoop Fortran, double (1) | 1.10918018989516098 | 1.32114712674125601 | 0.106347699669542967 | −0.166924315003222801 | |
| MadLoop Fortran, quadruple (4) | 1.10918018989516098 | 1.32114712675017176 | 0.106347699671008419 | −0.166924315004071233 | |
| C++ library alone, double (threshold 1e-3) | 1.10918018989516010 | 1.32114712674378154 | 0.106347699669165213 | −0.166924315003171231 | 232 |
| C++ library alone, double-double (threshold 1e-40) | 1.10918018989516010 | 1.32114712675017176 | 0.106347699671008419 | −0.166924315004071233 | 342 |

- The double-double result equals MadLoop's quadruple precision in every printed digit.
- The double results are 5e-12 away from them, as the accuracy estimate says.
- Summed over helicities, MadLoop and the library agree just as closely: Born 1.58718585623385,
  finite 1.869122721401 to 1.869122721404.
- So this is not an instability: the point is right in every precision.

**Why the point weighs so much.** The virtual weight is
`(V/B − r)·B / f_virt · f_nb · xlum`, with r the surrogate's prediction of V/B (VirtTrickSurrogate,
`virtual_surrogate.f90`):

| factor | this point | the other points of iteration 3 |
|---|---|---|
| V/B, with the helicity pick | 1.191 (1.178 summed) | −0.03 to 0.75, median 0.47 |
| r, the surrogate | **−1.269** | 0.01 to 0.67, median 0.47 |
| V/B − r | **2.46** | 0.01 to 0.4, most about 0.03 |
| B, summed Born | 1.59 | 2e-4 to 5e-2 |
| f_virt | 0.005 | 0.005 |
| (V/B − r)·B / f_virt | 781 | 1e-3 to 2 |
| f_nb · xlum | 447 | |

- The helicity pick is harmless: it moves V/B by 1 % (1.191 against 1.178).
- The Born is not small. It is large, but the Born-only part of the same point is ordinary
  (|f(1)| = 9820).
- The virtual fraction 0.005 multiplies any gap V/B − r by 200.
- The gap is 2.46, 80 times the usual 0.03, and it has two parts:
  - 0.72 because V/B itself is high here: 1.19 against the median 0.47 of the other points.
  - 1.74 because the surrogate points the wrong way: it predicts −1.27.
    - That prediction lies outside the range of every V/B the channel shows.
    - The fit's features are B·log(s_kl/Q²) and B·log²(s_kl/Q²). At √ŝ = 2.13 TeV against
      μ_R = 207 GeV, log(s₁₂/Q²) = 4.7, so the fit is extrapolating.
- With r at the median 0.47, the point would still weigh 1.0e5, 3.4 times less. It would still be
  23 times the next point.
- So the surrogate's extrapolation makes the point large, and the 1/f_virt = 200 behind every gap
  sets the scale.
- The surrogate is not part of this branch: `virtual_surrogate.f90` is the same on main
  (`59b88be394`). A Fortran output fed the same point and the same fit gives the same weight.
- v1, v16 and F differ only in the order of the points. Only v16's sequence reached a point
  where the fit's extrapolation fails.
- Proposals for phase 4b, outside phase 3d:
  - Clip r to the range of the V/B values the fit was trained on, or fall back to the channel's
    average where the features lie outside the training range. Either would have cut this point
    by about 3.4.
  - What remains is |V/B − ⟨r⟩|·B/f_virt with f_virt = 0.005. It is a matter of how low the
    virtual fraction may go in a channel whose V/B spreads this much.

#### Batched against single calls of the library (tim, 128 RAMBO points)

Each figure is ms per event one by one, then in one call, then their ratio.

| P dir, backend | one helicity | mixed | sorted | summed |
|---|---|---|---|---|
| g g → t t̄, AVX2 | 0.50 / 0.41, 1.21 | 1.21 | 1.21 | 0.90 / 0.51, 1.76 |
| g g → t t̄, AVX-512 | 0.85 / 0.45, 1.90 | 1.90 | 1.89 | 1.80 / 0.57, 3.17 |
| g q → q e⁺e⁻, AVX2 | 0.20 / 0.14, 1.44 | 1.43 | 1.44 | 0.78 / 0.29, 2.75 |
| g q → q e⁺e⁻, AVX-512 | 0.37 / 0.18, 2.10 | 2.11 | 2.10 | 1.71 / 0.35, 4.96 |
| g q → W⁺ q, AVX2 | 0.12 / 0.10, 1.28 | 1.28 | 1.29 | 0.25 / 0.13, 1.94 |
| g q → W⁺ q, AVX-512 | 0.22 / 0.13, 1.67 | 1.66 | 1.67 | 0.50 / 0.17, 3.01 |
| g g → t t̄ g, AVX2 | 10.0 / 8.9, 1.13 | 1.13 | 1.13 | 49.5 / 18.4, 2.69 |
| g g → t t̄ g, AVX-512 | 11.7 / 8.6, 1.36 | 1.36 | 1.36 | 101.8 / 19.8, 5.13 |
| g g → e⁻ Q Q̄ e⁺ (e⁺e⁻ j j), AVX2 | 4.26 / 3.19, 1.33 | 1.33 | 1.32 | 24.9 / 8.34, 2.98 |
| g g → e⁻ Q Q̄ e⁺ (e⁺e⁻ j j), AVX-512 | 6.22 / 3.30, 1.89 | 1.87 | 1.90 | 51.7 / 8.98, 5.76 |

These timings call the library directly with the helicities given, so the helicity flag of the
e⁺e⁻ j j output (fix 9) does not affect them (job 12476011, 16 good helicities).

- **The per-lane kernel (step 5)** makes mixed pages as fast as pages of one helicity.
  - On the step-4 code (union of helicities, job 12475416's cells), mixed pages gave 1.03 (t t̄,
    AVX2), 1.03 (e⁺e⁻ j, AVX2), 1.52 and 1.14 (AVX-512).
  - Now they give 1.21, 1.43, 1.90 and 2.11, the same as one helicity.
  - Batched and single agree to 1e-15 or better.
- **AVX-512 against AVX2 on these nodes.**
  - Its gain from batching is larger: an event alone fills one lane of eight.
  - Its batched time per event is no better than AVX2's: 0.45 against 0.41 ms for t t̄, 8.6
    against 8.9 ms for t t̄ g.
  - So AVX2 stays the better choice here.

### Step 8: G7, no MadLoop in the mg7 output (2026-12-26)

An `--me_exporter=mg7` output now has no MadLoop file. Gone are:

- the V directory of each P directory: MadLoop's virtual, its quadruple-precision copy, its Born
  and its run-time machinery;
- the `MP_` HELAS routines and the quadruple-precision model (`mp_couplings*.f`, `mp_coupl.inc`,
  `mp_input.inc`, `mp_intparam_definition.inc`);
- every Fortran ALOHA routine: no Fortran of an mg7 output calls one, the EW Sudakov wrapper
  included, so `Source/DHELAS` keeps only `aloha_functions.f`, and `libdhelas` holds only that;
- from `SubProcesses`: `MadLoopCommons.f`, `MadLoopParamReader.f`, `MadLoopParams.inc`,
  `cts_mprec.h`, `cts_mpc.h` and the `mp_coupl` links.

What stays:

- `MadLoop5_resources` in each P directory with a virtual, holding the link to
  `MadLoopParams.dat`. The C++ virtual reads that card there and writes its filter files beside
  it;
- `Cards/MadLoopParams.dat`;
- `SubProcesses/makefile_loop`, whose link line the C++ build reads;
- CutTools' `libcts.a` and `mpmodule.mod`: both the virtual's library and its rescue link
  CutTools statically.

How the output does it:

- The FKS exporter of an mg7 output does not call `generate_virt_directory`. It writes
  `MadLoop5_resources` (`write_madloop_resources`) instead. It also computes the analytic
  information of the loop wave functions with its cached ALOHA model, which MadLoop's writer used
  to do. The numerator reads the ranks from that information.
- `loop_numerator` asks for the loop groups before it reads each loop amplitude's
  `loop_group_id`. Identifying the groups on the first `get('loop_groups')` is what sets those
  ids. MadLoop's writer used to make that first call.
- The C++ generator no longer reads a V directory:
  - the link line comes from `SubProcesses/makefile_loop` (`madloop_link_words`; every `-L`
    directory there is absolute);
  - the quadruple-precision table comes from the loop exporter (`quad_precision_libraries`).
    `get_context` and the templates now take the same values from `quad_precision_support`;
  - the filter prefix is empty, as MadLoop's is in an NLO output.

  The manifest loses `madloop_directory` and `fortran_reason`.
- The exporter's `mp` option is off for mg7, and `fortran_aloha_routines()` is False, so
  `write_aloha_library` writes the helper file and the makefile with an empty routine list.
- What the C++ cannot write now stops the output: "MadMatrix cannot evaluate the virtual of
  P..: use --me_exporter=fortran". There is no silent fallback (plan, Phase 3e). An output with
  `loop_optimized_output` off is refused in the same way.
- `make NLO_VIRTUAL=fortran` is gone: `nlo_virtual.mk` only sets `libmadloop =
  virtual_madmatrix.o`. A comparison with MadLoop now needs an `--me_exporter=fortran` output,
  which is the two-output comparison of Phase 3e.
- The run interface decides whether a P directory runs check_poles by its `MadLoop5_resources`,
  which both kinds of output have, not by a V directory.

Checks:

- **The C++ virtual is unchanged.** Grouped p p > t t~ [QCD] gives the same `LoopNumerator.h`,
  `LoopCouplings.h`, `LoopUmami.cc`, `LoopRescue.cc` and export lists, byte for byte, as the
  step 4 output generated from MadLoop's directory. `LoopBuild.mk` differs only in its comment.
- **A fixed-order run is unchanged.** Grouped p p > t t~ [QCD], with `iseed` 42 and
  `req_acc_FO` 0.01, was run on the new output and on the step 4 output. Both give
  626.8 ± 3.0 pb, with check_poles at 20/20.
  - The g g and q q~ channels are byte-identical, histograms included.
  - The q~ q channel differed at first. Its `HelFilter.dat`, which the first program of a P
    directory writes from its own first points, kept helicities 4 and 13 as two independent
    helicities, where the step 4 output (and the q q~ channel) mapped 13 onto 4. Both filters
    give the same sum. With four helicities left, the run then stays on MC over helicities,
    so its random numbers part from the step 4 run's.
  - Run again with the step 4 output's filter, the three channels are byte-identical.
  - That the filter depends on the first points is MadLoop's behaviour, which the C++ keeps:
    the comparison of two helicities is near its tolerance here.
- **Gate G7 over the files.** `TestGateG7.test_no_fortran_virtual_files` (grouped
  p p > e+ e- [QCD]) checks the output and its archive:
  - no V directory, `MP_` file, ALOHA routine or `mp_*.f`;
  - `MadLoopParams.dat` in each P directory with a virtual;
  - no file of a matrix-element kind in the inventory.
- **Unit tests.** The 14 modules that build or read these outputs pass (`test_nlo_virtual`,
  `test_loop_couplings`, `test_loop_numerator_tables`, `test_madmatrix_build`,
  `test_born_support`, `test_nlo_real_offload_contract`, `test_nlo_mg7_no_fortran_reals`,
  `test_nlo_real_commonlib_once`, `test_nlo_single_lane_preparation`,
  `test_nlo_provider_packing`, `test_madmatrix_sudakov`, `test_amcatnlo`,
  `test_loop_induced_output`, `test_dp_terminal_wavefunctions`), but for one case of the
  last: `test_model_source_is_scanned_and_cannot_be_omitted_from_manifest`, which fails the
  same way on the commit before G7. The IOTests were not run: `get_context` gives the
  Fortran templates the same values as before.
- **Generation time.** In a profiled grouped p p > e+ e- j generation, MadLoop's writer
  (`generate_virt_directory`) took 8.5 of the 219 s. The coupling parser, fixed in
  `47a2ef5aca`, took 40 s.

Left:

- `SubProcesses/makefile_loop` stays as the source of the link line. The loop exporter could give
  the words directly.
- `libiregi.a` is still built by the template, though the C++ virtual does not call IREGI.
- The EW Sudakov wrapper (`ewsudakov_wrapper.f`) is Phase 3f's part of G7.

### The parent's review of the bridge (2026-12-26)

The review of `761575ca97..e6ab0bbba4` found four regressions against `9f54a4e4a3`, which
evaluated these processes, and four smaller points. Each has a commit and a test that fails on
`e6ab0bbba4`. The rates are fixed-order runs of `~/Documents/p3d_work/review/rv.sh` (laptop,
`req_acc_FO` 0.005, 0.002 for the running model), against `--me_exporter=fortran` at the same seed.

1. **Running parameters** (models with `running.py`, `59457b7797`). The virtual kept them at their card values
   while the Born and the reals evolve them, so the poles did not cancel once the scale left the
   card's. Now `loop_couplings.py` takes the running blocks of the virtual's couplings
   (`model_handling.running_blocks`). The evolved parameters are inputs of `event`, and every
   coupling that reads them is computed per event. `ModelValues::evolve` evolves them to g' as
   `RunningEvolution.h` does: `expmv` now lives in `MatrixExponential.h`, which both include.
   `LoopUmami.h` takes `UMAMI_IN_G_STRONG_EXTRA_SCALE` and the constants
   `umami:running_flavours` and `umami:running_g0:<block>`, and the rescue's double-double
   couplings use the same evolved values. A g' that is not positive keeps the card values, as
   MadLoop does before the model sets GOTHER. On the Fortran side, `nlo_virtual_running.f` (per P
   directory) gives the constants, from `ALPHAS` at each block's scale and `MAXJETFLAVOR` as for
   the reals, and GOTHER. GOTHER is part of a stored request's key. Masses or widths that depend
   on the running parameters, and couplings that read the extra scale itself, are refused at
   output. u u~ > e+ e- [QCD] in `tests/input_files/loop_sm_runningZe`: poles 20/20, mg7
   503.1 ± 1.0 pb against 502.6 ± 1.0 pb. Test: `test_loop_running`.
2. **Complex-mass scheme** (`d732e1d002`). The massive tree propagators now take their complex
   mass `cxmake( DBLE(CMASS_m), DIMAG(CMASS_m) )`, as MadMatrix's tree calls do. Before, the
   output refused them. `LoopCouplings.h` writes the parts of CMASS_<mass>, and the mass itself
   for a particle without a width. Results, against Fortran:
   - u u~ > t t~ [QCD]: poles 20/20, the single pole equal to 1e-14; mg7 226.8 ± 8.8 pb against
     227.1 ± 7.9 pb. Both runs stop at the same "too many points" guard before they reach the
     accuracy.
   - u d~ > e+ ve [QCD]: poles 20/20, 4714 ± 18 pb against 4730 ± 16 pb.

   Test: `test_loop_complex_mass`. P1D's `BWCUTOFF` routines are not in the virtual.
3. **Loop-model expressions** (`5fa6fc2ea3`). `X if C else Y` is written `condif`, as MadLoop's
   Fortran writes it. `LoopModel.h` has tan, atan, asin, acos, sinh, cosh, tanh, log10, cbrt, cot
   and phase in double and double-double, and the complex functions. An expression that calls a
   function `LoopModel.h` lacks is refused at output. Test: `test_loop_model_functions`.
4. **test_automatic_storage** (`a523d86a79`): its driver stubs the record pass of BinothLHA.
5. **No prefetch without a C++ virtual** (`c893a3988b`): `virtual_prefetchable` of the three
   BinothLHA variants. Test: `test_virtual_prefetchable`.
6. **standalone_fortran --fks writes no C++ virtual** (`300b01fc4e`). Test:
   `test_w_nlo_standalone_fks_mg7_has_no_virtual`.
7. **An entry missing from a block of the card** gives the default (`ecd996b0fb`, `read_slha.cc`).
   The older copy `template_files/read_slha.cc` (standalone_cpp) has the same bug. Test:
   `test_madmatrix_read_slha`.
8. **check_poles** sets `/model_scale/` and is relinked when `$(LIBS)` changes (`db00044a2e`).
   Test: `test_check_poles_template`.
9. **The helicity of the virtual with several flavour rows** (`546dfa36b5`, found by the review
   of the physics runs). Since G7 (`de87356eb8`) nothing set `virtual_filter_flavor` on the loop
   matrix element of an mg7 output: MadLoop's writer, which did, is no longer called there.
   - fks_info.inc then had `HELFILTER_PER_VIRTUAL_FLAVOR = .FALSE.` for a P directory with
     several virtual rows. `driver_mintFO`, `driver_mintMC` and `check_poles` summed the virtual
     over the helicities, although the library keeps one filter per row (`HelFilter_<row>.dat`).
   - Rates were right; the virtual cost 1.5 to 2 times more.
   - `loop_numerator.virtual_filter_flavor` is now the one place that computes it, for the C++
     library and for the FKS exporter's mg7 branch.
   - Test: `test_virtual_helicity_filter_flag` (grouped p p > e+ e- [QCD]: each P directory's flag
     equals the Fortran output's, and the library's `filter_flavor` is -1 exactly where it is
     `.TRUE.`).
   - Grouped p p > w+ j [QCD], `loop_sm-ckm`, seed 7: every log says "Do MC over helicities".
     Batched and one by one are identical in FO (52760 ± 380 pb, 21 files) and in MC@NLO without
     shower (54210 ± 1400 pb, 96 files with 24 event files), but for the CPU-time column of
     `res_*.dat`.

Found on the way, not changed:

- `launch NLO -n <name>` with a run name that already exists stops with `KeyError: '<name>'`
  in `gen_crossxhtml.delete_run`. The cause is older than this branch: `do_launch` calls
  `self.results.delete_run(self.run_name)` since `21bcc27c76` (2014). The branch touches neither the call nor
  `madgraph/madevent/gen_crossxhtml.py`. It hit the step-7 kit twice: two runs stopped with rc 0
  and the comparison read stale files.
- `ufo_expression_parsers.py` swaps csc and sec in the quadruple-precision Fortran parser and in
  the C++ parser (csc gives 1/cos). The double Fortran parser is right.
- `tests/unit_tests/fks` as one run: the goldens of `testIO_test_pptt_ewsudakovSA` and
  `testIO_test_ppzz_ewsudakov` drift. The bridge's diff touches none of the lines that drift
  (`MC_EVALUATE_PROVIDER_BATCH`, `EWSUD_HELSELECT`). The ppzz line's `G_EXTRA` comes from
  `8f940722a9` (EW Sudakov at the current couplings), which predates the bridge.
  `TestTaggedPhotonStatistics.setUpClass` fails in that run ("loop_qcd_qed_sm is already
  considered a Python library").

### The parent's recheck of the corrections (2026-12-26)

The recheck of `ab6a4984c0` (`9f54a4e4a3` + `aafa2338be`) found five defects and smaller points.
Each correction has a test. The end-to-end checks compare `check_poles` of an mg7 and a Fortran
output of the same process, 20 points each, with the finite part printed. The table gives the
largest relative difference of the virtual between the two.

1. **A second mg7 NLO output in one session** with another model or scheme stopped
   (`'mdl_G_UVt_FIN_' calls cond`, `Syntax error at =`).
   - Cause: ply's `yacc.parse` without `lexer=` takes the module's last lexer. That is the
     lexer of whichever parser was built last, an ALOHA one say, while `loop_couplings._parser`
     is cached.
   - Fix: `UFOExpressionParser.parse` passes the parser's own lexer. This is the shared base
     class, so every UFO parser reads with its own.
   - Test: `test_parser_after_another_parser`. It fails without the fix ("Syntax error at
     'if'").
2. **and 3. The extra scale mu' of running.py** (block LOOP, code 2, `mdl_muprime`).
   SMEFTatNLO_running's UV counterterms read it in log(mu'^2/MU_R^2).
   - Before, the output refused a virtual whose couplings read it and whose couplings run.
     Without running couplings, it read the card's value, which MadLoop does not use:
     `UPDATE_AS_PARAM` replaces it (91.118 with the default run card, against the card's 555.5).
     The recheck saw the run stop, or a finite part that was silently wrong.
   - Now mu' is an input of each event, as `UPDATE_AS_PARAM` sets it for MadLoop
     (`mue_ref_fixed`, or `mue_over_ref` times the scale of the event):
     - `loop_couplings.py` takes it whenever the model has `running_elements`. `event` gets
       `MU_EXTRA`, and `reads_extra_scale` says whether it reads it.
     - UMAMI gets the key `UMAMI_IN_EXTRA_SCALE` (22, after `UMAMI_IN_G_STRONG_EXTRA_SCALE`),
       which a library whose couplings read mu' requires. `LoopUmami.h` takes it per lane and in
       the coupling cache, and the double-double rescue gets the same value.
     - `mc_virtual_madmatrix.f90` keeps it in the key of a stored request, and in the inputs
       of a batch and of a single call.
     - `nlo_virtual_running.f` has `MG7_NLO_VIRTUAL_EXTRA_SCALE`, which returns the model's
       parameter from `input.inc`. The manifest names the parameter (`extra_scale`).
   - Tests: `test_extra_scale`, `test_sources_compile` (both running sources against
     `virtual_madmatrix.f`), and the key's value in `test_nlo_real_offload_contract`.
4. **cmath.sqrt of a negative real.** loop_MSSM's counterterms take it, and the library stopped
   at initialisation ("Could not initialize the filters").
   - MadLoop's Fortran writes it `sqrt(dcmplx(x))`, the imaginary root. The C++ parser now
     writes `sqrt(toComplex(x))`, and `complexconjugate` and `arg` of a real the same way (they
     did not compile).
   - Outside their real domain, the other functions give NaN in MadLoop's Fortran too (gfortran,
     double and quadruple precision): `x**0.5`, `x**1.5`, `x**(1/3)`, `log`, `log10`, `asin`
     and `acos` of a real. So the C++ keeps them real.
   - Tests: `test_loop_model_functions` has the roots, conj and arg, against cmath in double and
     double-double. `test_outside_the_real_domain_as_madloop` checks the NaNs.
5. **OM, 1/M^2 of a massive vector line out**, which ALOHA's loop routines read in the P P / M^2
   of the propagator. The writer refused it, so single top and any W or Z loop line had no mg7
   output.
   - `loop_aloha.py` now defines it as ALOHA's Fortran does: 0 for a massless line, and complex
     in the complex-mass scheme.
   - Test: `test_massive_vector_loop_line` (FFV2L1_3, real and complex mass).

Smaller points:

- `==` and `!=` of a complex and a real compile (`LoopModel.h`), as Fortran's `.EQ.` and `.NE.`.
- A double-double `0**1.5` is 0, not NaN.
- An entry missing from the card gives the model's value rather than NaN: `CardEntry.fallback`,
  NaN only for aS and MU_R. Test: `test_card_entry_fallback` (DECAY 23 of loop_sm).
- The step `unittest_madmatrix_virtual` of `.github/workflows/unittest.yml` runs the tests of the
  C++ virtual. None of them was named in a workflow before.

End to end, mg7 against Fortran (laptop, 20 points of `check_poles`; all poles pass in both outputs):

| process | model | extra scale | virtual | Born |
|---|---|---|---|---|
| u u~ > t t~ QED=0 NP^2<=2 [QCD] | SMEFTatNLO_running-4f | fixed 91.118 (card 555.5) | 4.7e-14 | 4e-16 |
| same | same | `mue_over_ref` 2, dynamical | 4.9e-14 | 7e-16 |
| e+ e- > t t~ QED=2 QCD=0 NP=2 NP^2<=2 [QCD] | SMEFTatNLO_running-NLO | fixed 91.118 | 4e-15 | 6e-16 |
| same | same | `mue_over_ref` 2, dynamical | 4e-15 | 6e-16 |
| e+ e- > t t~ [QCD], ebeam 750 | loop_MSSM | | 1.2e-14 | 2e-15 |
| u b > d t $$ w+ w- [QCD] | loop_sm-no_b_mass | | 9e-16 | 1e-15 |
| same, complex-mass scheme | same | | 4e-15 | 2e-15 |

The virtual of each SMEFT process changes with the extra-scale setting (by 10 to 20 % for u u~,
2 % for e+ e-), so these points do read mu'. Before the fix the u u~ output was refused, and
the e+ e- one read 555.5 from the card.

`tests/unit_tests/loop` as one run on the laptop: 8 failures and 35 errors, all in
`test_tirust_benchmark_*` (`os.sched_getaffinity` is Linux only), `test_ninjars_install_prompt`
and `test_dp_terminal_wavefunctions`. These tests fail on a clean copy of `d322e7d3bd` too:
7 failures and 36 errors, one test counted as a failure in one run and an error in the other.

Not changed here: csc and sec are swapped in the shared parsers, and the complex/real compile error
with `FPTYPE=v`. Both exist in v1.0.1.

### The SMEFT u u~ > t t~ rate with a dynamic extra scale (2026-12-27)

u u~ > t t~ QED=0 NP^2<=2 [QCD] in SMEFTatNLO_running-4f, fixed order, `fixed_extra_scale`
False and `mue_over_ref` 2, so mu' = 2 MU_R event by event. mg7 is the simd_256 cell with
vector_size 16, against the Fortran output (F) with vector_size 1. Flavour grouping is off: the
model refuses it. manneback, SkyLake nodes (Xeon Silver 4116).

**First run, job 12482493, `req_acc_FO` 0.01.** Both runs reached the 4 h run limit (rc 124)
in refine step 2. Before that, at seed 11:

| step | mg7 | F |
|---|---|---|
| grid step | 192.8 ± 7.1 pb | 189.6 ± 7.0 pb |
| refine step 1 | 283.8 ± 31 pb | 276.9 ± 24 pb |

The two codes agree. Both are slow for the same reason: the reals dominate, and the
high-energy tail of the four-fermion operators makes the error grow from one step to the next.

**The defect it showed.** The prefetch took none of its requests: in every channel the counters
read "taken 0, unused = recorded" (all_G1: recorded 1993, taken 0, unused 1993, evaluated alone
2009). Every virtual was evaluated twice, once in the batch and once alone. The rate was right.
- Cause: `fo_virtual_prefetch_dispatch` (`driver_mintFO.f`) replays each request in record
  mode. It restored g and the Ellis-Sexton scale, but not the model state that
  `UPDATE_AS_PARAM` sets from `MODEL_SCALE`: GOTHER and, in running.py, `mdl_muprime`. Every
  request was recorded at the last lane's values, so `mmv_evaluate` found none of them.
- With a dynamic extra scale, GOTHER was already wrong before mu' became an input
  (`0a724352ac`), for any running model. The MC@NLO path (`record_native_virtual`) records
  right after `set_alphaS`, so it was not affected.
- Fix (`435dbf663b`): each request keeps `MODEL_SCALE`. The replay restores g and the model
  scale, and calls `UPDATE_AS_PARAM` when either differs from the current state.
- Test: `test_virtual_record_pass_scale` (`tests/unit_tests/fks`). It compiles the module and
  the two routines from `driver_mintFO.f` with stubs, requests three lanes at three scales and
  checks each lane's mu' in the record pass. Without the fix every lane gets the last state. It
  is in the `unittest_madmatrix_virtual` step; that step's 43 tests pass.

**Rerun with the fix, jobs 12490245 to 12490248, `req_acc_FO` 0.03.** One job per run, so the
wall times compare nothing.

| run | seed 11 | seed 12 | both seeds |
|---|---|---|---|
| mg7 | 227.2 ± 5.8 pb | 233.7 ± 6.7 pb | 230.0 ± 4.4 pb |
| F | 230.4 ± 6.2 pb | 235.5 ± 7.0 pb | 232.6 ± 4.6 pb |

The difference of the combined rates is 2.7 ± 6.4 pb. The prefetch now takes its requests:
seed 11 recorded 2282 and left none unused (all_G1: recorded 1993, taken 1993, evaluated alone
16, the 16 points of the set-up), seed 12 recorded 2269 and left none. The library takes 4.3
and 4.6 % of the CPU the logs count.

### The size of the kernel (2026-12-27)

`p p > t t~ j j [QCD]` with `--me_exporter=mg7` did not compile: one `cc1plus` ran over 13 hours and held
53 GB on `PMM_B1_V/LoopUmami.cc`, the virtual of g g > t t~ g g (found by phase 4b). Lowering the
optimisation does not help: phase 4b's trial at `-O0` (job 12494825) ran out of memory at 93 GB after
1 h 07.

**Cause.** The generator wrote MadLoop's colour sum, sum_J CF(I, J) conj(AMP(J)), as text for each loop
amplitude and each counterterm amplitude I. That is (loops + counterterms) x Born amplitudes terms:
19 422 x 159 in g g > t t~ g g, almost all of the 142 MB of its `LoopNumerator.h`. All the loops were also in one
function, with the loop routines inlined at each call.

**What the kernel does now** (`madmatrix/loop_numerator.py`):

- **The colour goes through the colour flows of the Born** (`ColourSums`). CF(I, J) is
  sum_{i,b} c(I, i) CM(i, b) conj(d(b, J)), so the sum is sum_b L(I, b) conj(JAMP(b)) with L = c CM: 24
  flows instead of 159 amplitudes. Most amplitudes share their row L(I, .) up to a factor: the 19 422
  need 1641 distinct sums. The kernel computes each sum once per helicity, from a table of integers
  (`colour_rows`), and a loop takes one of them times an exact constant. The arithmetic is exact in
  Python (fractions), so nothing is rounded in the tables, in dd either.
- **The counterterm sum is a loop over a table** (`counterterm_terms`, `counterterm_factors`), and the
  Born's own colour sum is one over its colour matrix (`born_colour`).
- **A counterterm amplitude is computed once.** MadLoop calls the same routine with the same arguments
  again for each colour: 10 683 calls in g g > t t~ g g, 4914 distinct. A repeated one is copied, and the
  table adds its factors to those of the first.
- **The functions have a bounded size.** `loop_coefficients` is cut into functions of at most 64 loop
  vertices (`function_vertices`), `tree_amplitudes` into functions of 256 calls
  (`tree_function_calls`), in the same evaluation order. The loop routines and their updaters are
  compiled once and called (`MADMATRIX_LOOP_NOINLINE`, `LoopPolynomial.h`; empty for CUDA and HIP).
- **GCC's inlining limits, dd only** (`LOOP_DDFLAGS`, `madmatrix.mk`). GCC lets inlining grow a unit by a
  share of its size. The old text was so large that this never limited CompleXDW's operations. In the new
  kernel many of them stayed calls, and the dd kernel of g g > t t~ g was 1.6 times slower. The rescue is
  therefore compiled with `--param inline-unit-growth=1000 --param large-function-growth=1000`.

**Size and compilation** (manneback, CascadeLake, GCC 13.3, the flags of `madmatrix.mk` for `simd_256`,
one compiler process per file; several ran on the node at once, so times vary by up to a third):

| Virtual | `LoopNumerator.h` | double, before | double, now | dd, before | dd, now |
|---|---|---|---|---|---|
| u u~ > t t~ | 31 -> 25 kB | 9 s, 0.3 GB | 9 s, 0.3 GB | 11 s, 0.3 GB | 9 s, 0.3 GB |
| e⁺e⁻jj, q q~ class | 1.13 -> 0.31 MB | 119 s, 0.8 GB | 84 s, 0.4 GB | 196 s, 1.4 GB | 62 s, 0.5 GB |
| e⁺e⁻jj, g g class | 1.39 -> 0.35 MB | 134 s, 1.2 GB | 80 s, 0.5 GB | 224 s, 1.6 GB | 84 s, 0.5 GB |
| g g > t t~ g | 1.87 -> 0.47 MB | 124 s, 1.7 GB | 30 s, 0.4 GB | 260 s, 2.0 GB | 54 s, 0.4 GB |
| g q > t t~ g q class | 9.2 -> 1.2 MB | 715 s, 6.1 GB | 56 s, 0.5 GB | 3733 s, 8.8 GB | 68 s, 0.5 GB |
| **g g > t t~ g g** | **142 -> 6.1 MB** | **over 13 h, 53 GB, not finished** | **232 s, 1.1 GB** | not tried | 167 s, 1.4 GB |

**The whole output** of `p p > t t~ j j [QCD]`, grouped, compiles for fixed order in 882 s on 32 cores of an
AMD Rome node (job 12499424, backend `auto`, the final code): 12 directories, all 240 points of `check_poles`
pass, no soft or collinear limit fails, and no compiler process seen holds more than 1.4 GB. Before the dd
limits were added it took 1173 s on a CascadeLake node (job 12495004), and the same output with
`--me_exporter=fortran` 850 s on another one (job 12495896). The short run gives the same 2.252 ± 0.42 pb at
the same seed with and without the limits.

**The forms compared**, on g g > t t~ g in double (AVX2, job 12495006):

| Vertices per function | loop routines | compile | memory | numerator |
|---|---|---|---|---|
| 16 | called | 37 s | 0.41 GB | 413 µs |
| **64** | **called** | **37 s** | **0.41 GB** | **416 µs** |
| 256 | called | 44 s | 0.50 GB | 415 µs |
| one function | called | 53 s | 0.56 GB | 420 µs |
| 64 | the compiler chooses | 43 s | 0.42 GB | 417 µs |
| one function | the compiler chooses | 69 s | 0.62 GB | 419 µs |

The speed does not depend on the cut. The colour alone removes most of the text. The cut keeps memory and
time linear in the number of loops. Several translation units, which this note proposed before, are not
needed.

**Speed**, before and now, in µs per point and helicity (minimum of 4 to 8 runs, old and new alternated on one
core; "AVX2" is built with `-mno-avx512f`, "VL" with AVX-512VL, both four lanes):

| Virtual | AVX2, before | AVX2, now | VL, before | VL, now | MadLoop |
|---|---|---|---|---|---|
| g g > t t~ g | 321 | 307 | 341 | 326 | 3437 |
| q q~ > t t~ g | 52.9 | 52.6 | 57.5 | 56.4 | 473 |
| g q > t t~ q | 59.7 | 58.1 | | | 476 |
| q q~ > e⁺e⁻ q q~ | 116 | 111 | 123 | 118 | 1141 |
| g g > e⁺e⁻ q q~ | 328 | 316 | 348 | 338 | 2286 |
| g q > e⁺e⁻ g q | 316 | 304 | | | 2200 |
| q q~ > e⁺e⁻ g g | 291 | 278 | 305 | 297 | 2175 |
| g g > t t~ g g | | 5273 | | | 137890 |

Later runs on the AVX2 node were up to 1.4 times slower, for old, new and MadLoop alike; the minimum is
from the early ones. With the scalar backend g g > t t~ g takes 858 µs, against 939 (job 12497796).

The dd kernel, with the inlining limits (AVX2, job 12497920; without them job 12495731, in ms):

| Virtual | before | now | now, without the limits |
|---|---|---|---|
| g g > t t~ g | 10.66 | 9.41 | 16.8 |
| g q > t t~ q | 2.68 | 1.84 | 3.59 |
| q q~ > e⁺e⁻ g g | 9.69 | 8.55 | 14.0 |

**Values.**

- **Exact.** Rebuilt from the tables, the colour numbers are those of `get_color_matrix`, as fractions,
  for every loop-type and Born amplitude of g g > t t~ g (`test_colour_sums`).
- **Old C++ against new**, 10 pages of random points, relative to the largest number of the
  point: loop coefficients within 2.2e-15, counterterm sums within 2.7e-14, the Born
  identical to the last bit (t t~ j: three classes; e⁺e⁻jj: three classes, one with 28 flavour rows; job
  12494996).
- **Against MadLoop** (`loop_numerator_harness.py`, on manneback with `simd_256` and a flavour row per lane,
  and scalar): u u~ > t t~, d d~ > e⁺e⁻g, grouped t t~ j, e⁺e⁻jj grouped and not, W⁺j with a complex CKM,
  polarised W, u u~ > e⁺e⁻ and grouped u q > u q [QCD QED], the complex-mass scheme and HEFT. The
  coefficients agree as before, and every finite part and pole passes on 40 points. Three checks miss a
  bound, for reasons that this note already gives:
  - the small groups of W⁺j (1.1e-14 against 1e-14 in double, 1.13e-30 against 1.1e-30 in dd), less than
    step 3 found (1.37e-14 and 1.24e-30);
  - the polarised W in double (counterterm sums 1.25e-12 against 1e-12; 1.26e-12 with the old kernel).
    Against quadruple precision, the C++ is at 4.3e-14 and MadLoop's double at 1.2e-12;
  - dd in the grouped e⁺e⁻jj and u q > u q, whose reference MadLoop rounds to double (plan change 13). The
    old kernel gives the same figures for u q > u q. Ungrouped, u u~ > e⁺e⁻ g g and u d > e⁺e⁻ u d pass at 1.4e-30.
- **g g > t t~ g g against MadLoop** (jobs 12495003, 12495022):
  - double, 3 points, 512 625 coefficient groups: the worst differs by 1.7e-12, over the harness's
    bound of 1e-12. Against quadruple precision the C++'s worst group is at 1.1e-12, MadLoop's own at
    1.9e-12, with 2 and 3 groups above the bound; the counterterm sums are at 1.5e-14 and 6.3e-14;
  - dd, 1 point, 177 152 groups: 4.4e-29 (bound 1.1e-28);
  - the finite part and poles of 20 points, each within MadLoop's own accuracy estimate.
- **The whole virtual** (`loop_virtual_harness.py`, with the rescue library): four lanes with mixed
  flavours and helicities, jobs 12497773, 12497847 and 12497920. "Forced" sets MLStabThres to 1e-16, so
  that the points go to the dd rescue. Every return code and answer passes for u u~ > t t~, d d~ > e⁺e⁻g,
  g g > t t~ g, g q > t t~ q and HEFT g g > x0 g, with the default threshold and forced, and for the
  complex-mass u u~ > t t~, q q~ > e⁺e⁻ g g and g g > t t~ g g (20 points) with the default one. Four
  cases miss a check, and the old kernel misses the same ones, with the same numbers unless given:
  - the forced complex-mass case (1 of 20 codes) and the forced q q~ > e⁺e⁻ g g (3 of 8). The answers agree,
    but the C++ returns 328, a stable rescue, where MadLoop returns 216 or 420;
  - W⁺j with the CKM matrix, at one point whose helicity vanishes: both answers are rounding, 1e-20. Forced
    (job 12498434 for the old kernel), its codes and answers pass, but the rescue's small groups are at
    2.2e-30 (1.7e-30 with the old kernel, bound 1.1e-30), and its counterterm sums miss at 1.4e3 of the
    largest sum of the helicity, the same number with the old kernel;
  - u u~ > e⁺e⁻ [QCD QED]: the harness stops at its check of the couplings (4.1e-13 against 1e-13), so its
    virtual was not compared here; its numerator and finite part are, above.

  g g > t t~ g g forced, 4 points: every code and answer passes, and a rescued point takes 23 s against
  MadLoop's 281 s. Its check of the dd coefficients **misses the bound**: 626 of 708 608 groups are above
  1.1e-28, the worst at 2.8e-27, and the counterterm sums are at 1.9e-28. 625 of the 626 are at one point
  with large cancellations, where MadLoop's double is wrong by up to 4e-11. Counted in the epsilon of each
  precision, the C++ loses fewer digits than MadLoop's double in 546 of the 626; two groups lose 6.6 times
  more, over the harness's limit of 4.9. The old kernel cannot be compared, since it does not compile. The
  bound was set on smaller processes, and an error of 3e-27 does not matter to a rescue.
- **Backends.** t t~ j [QCD] compiles with `scalar`, `simd_128`, `simd_256`, `avx512y` and `simd_512` (job
  12495025): 140 of 140 points of `check_poles` pass in each, and a short fixed-order run at one seed gives
  the same cross section to the digits printed.

**A run of t t~ j j** at fixed order (seeds 11 and 12, 2000 and 5000 points per channel and iteration, 32
cores): mg7 gives 106 ± 35 and 120 ± 12 pb (job 12495863), Fortran 109 ± 12 and
106 ± 13 pb (job 12495896): 119 ± 11 against 107 ± 9 pb together. This shows that the run goes through and
that nothing is grossly wrong; it is not a test of the rate at the per-cent level. With the 800 points per channel of the first trial the total was 2.3 ± 0.4 pb with
mg7 and 2.4 ± 0.6 pb with Fortran: the grids had not found the peaks yet, and the error of such a run means
nothing.

**Tests**: `TestKernelSize` (`tests/unit_tests/loop/test_loop_numerator_tables.py`, in the
`unittest_loop_madevent_uncovered` step), on g g > t t~ g: the colour numbers against
`get_color_matrix`; the size of the header, at most 250 bytes per loop wavefunction, loop, tree call and
counterterm (146 now, 581 with the old form), with the Born amplitudes read in one function only; and the
bound on every function. `test_written_colour` compiles the colour functions of the header and compares, for
random amplitudes, the constant of every loop, the counterterm sum per order in epsilon and squared order,
and the Born with those of MadLoop's colour numbers; it also checks the low halves of the constants, which
only dd reads. It runs on g g > t t~ g and, in `TestBornOrders`, on u u~ > c c~ with the QCD and electroweak
Born, whose tables `test_colour_sums_of_each_born_order` also checks exactly. `check_poles` does not see a
mistake in the finite counterterms; these tests do. Of 19 deliberate mistakes in the generator, each fails at
least one of them.

## Changes to the plan's Phase 3d

The plan's Phase 3d was written on 2026-12-19, before the goal of 2026-12-22. It keeps generated Fortran
that the goal removes, and its reason for the phase does not hold for the processes profiled here. The
plan belongs to the parent session. These changes refer to its text at `c15f9b2768` and to the parent's
revision of 2026-12-22 (not committed when this note was written). That revision replaces Phase 4 with
Phases 4a and 4b, adds Phase 3e, gate G7 and decisions 11 to 14, and in Phase 3d changes the heading,
the Step 0 paragraph (which now also asks how the reduction is called and how unstable points are
rescued), design point 6 and the "Order" line:

1. **Why.** "For more complex processes the MadLoop numerator dominates": not with one helicity per point.
   The numerator is 21 % of a virtual call in t t~ j and 34 % in ungrouped e⁺e⁻jj; the reduction with
   its stability test is the rest. The phase is needed for the goal. Against today's Fortran, the port
   makes a virtual call at most 1.27× faster in t t~ j, 1.52× in ungrouped e⁺e⁻jj and 1.80× in grouped
   e⁺e⁻jj (2.1× in its four-quark classes). The fix of item 8, made in Fortran before the port, gives the
   grouped four-quark classes 1.3–1.4× of that on its own; against the fixed Fortran the port's bound is
   about 1.5× for e⁺e⁻jj, grouped or not, and 1.5–1.6× in the four-quark classes. In production runs with
   the virtual trick the numerator is about 6 % of the CPU for t t~ j and 2.7 % for grouped e⁺e⁻jj, the
   most the port can save there.
2. **Principle.** "An unstable point is redone in Fortran" becomes: redone by a second C++ library, the
   same source built with double-double arithmetic, with the quadruple-precision reduction libraries
   (D1). The rotation test is off by default (`NRotations_DP` = 0); the default check is the
   loop-direction rerun, a second reduction, or COLLIER's internal test when COLLIER reduces
   (`COLLIERUseInternalStabilityTest`, on by default).
3. **Design point 1 (interface).** The outputs are the finite part and the poles per squared order, the
   accuracy and the return code; the coefficients become a debug output. μ_R joins the inputs, with a
   per-event update of the μ_R-dependent UV counterterm couplings, and the helicity index gets a "sum"
   value. The other entry points that the FKS side calls today (order metadata, options, forced
   stability check, pole check) go through the bridge as well (piece 5, item 10).
4. **Design point 3 (reduction).** Called from the C++ driver through fixed shims, not through the
   generated `loop_CT_calls_*.f` and reduction interfaces (D2), with COLLIER cache sets per process and
   flavour row (D3).
5. **Design point 6 (precision).** The revision leaves the decision to step 0 and the work to Phase 3e.
   Step 0's answer is D1: a second library, the same generated source built with `FPTYPE=dd`, with the
   quadruple-precision libraries. This note puts building it in 3d (order of work: the dd numerator in
   step 3, the dd `IMPROVE_PS` and the rescue in step 4): it is the numerator generator of 3d built again,
   3d's validation counts the rescues, and every point already goes through `real*16` in
   `IMPROVE_PS_POINT_PRECISION`, so the C++ driver needs the dd `IMPROVE_PS` anyway. Phase 3e then
   removes the `mp_*` files from mg7 outputs.
6. **Validation.** "coefficients per loop family" becomes per loop group, MadLoop's unit; families come
   with pyAmpliCol. The tolerances get the definitions of "Validation": a group-wise norm for 1e-12, and
   per point 1e-9 or the bound that the point's conditioning and the measured coefficient difference
   allow, since a correct port can miss 1e-9 on points that MadLoop itself reduces to 1e-8. Step 2
   settles both ("Steps 1 and 2"): the 1e-12 is measured against MadLoop's quadruple-precision
   coefficients, since MadLoop's double precision misses it too in the groups that cancel, and the
   per-point bound is 1e-9 or MadLoop's own accuracy estimate of the point where that is larger.
7. **Follow-up.** The cost is in the reduction: the stability test (22–39 % of a call, 27–38 % over a
   whole process), the number of reductions (pyAmpliCol's families), and reductions batched over events.
   That is a phase of its own, after 3d.
8. **A new row next to K1 (a fix on the grouping branch, with the items before Phase 4a of the revision;
   not 3d).** K1's own defect, the dead first copy of a seeded chain, is fixed (`rebuild_only`,
   `helas_call_writers.py:2466-2481`). But its row also says that grouped V dirs then get `DP_TERMINAL_WL`
   and `MP_TERMINAL_WL` like physical ones, and they do not: the grouped Fortran virtuals still do more
   numerator work than the ungrouped ones, in four ways (see "Memory and work per event"):
   - they recompute shared loop-wavefunction prefixes across diagrams: 11–16 % more updates in t t~ j
     (2–4 % more multiply-adds), 28–45 % in e⁺e⁻jj (8–12 %). Fix: keep the writer's last build across
     diagrams (it is reset at each one, `helas_call_writers.py:2482-2495`), and reuse a shared prefix,
     redoing only its `LOOP_FLAVOR` assignments, when its vertices read no loop flavour or the same
     flavours. The writer rebuilds per closing fermion on purpose (`:2446-2450`, commit 29ea10bc02,
     `test_shared_open_cut_uses_each_closing_fermion`): with a W in the loop a prefix can read other
     couplings under another seed. So the generator checks the flavours, and still rebuilds where they
     differ;
   - in the four-quark e⁺e⁻jj classes the flavour guard covers the loop-vertex calls and the closings
     but not the updates, so every row runs the updates of every row, some of them on undefined `COEFS`.
     Fix: give each update the guard of its vertex. That is safe because every reader's mask lies within
     its writer's mask (checked for these four virtuals); the generator should assert it;
   - the same four virtuals lose the DP terminal updaters, because the terminal check does not recognise
     a guarded closing (`loop_exporters.py:2937`). Guarding the updates alone does not restore them; the
     check has to learn the guard syntax;
   - all 11 grouped e⁺e⁻jj virtuals and the 6 grouped t t~ j quark virtuals keep the full MP updaters
     ("Keeping full MP updaters: generated terminal proof unavailable", `loop_exporters.py:2788-2796`),
     against none of the ungrouped ones: their rendered check (`validate_terminal_wavefunctions`) refuses
     the repeated writes of the first bullet (a loop wavefunction written twice, `:3396`) and, in the
     four-quark classes, the guarded closings. It costs only rescued points. The fix of the first bullet,
     and DP and MP checks that read guarded lines, restore both sets of terminal updaters.
9. **Size and order.** Step 0 sizes the phase (decision 13) at 10–16 weeks for one developer ("Size").
   Steps 1 to 3 of the order of work run before 3c lands; the driver, the GPU build and the integration
   after it.
10. **Phase 3e table.** Two rows to add and two to update. To add: the helicity filters, written today by
    MadLoop's check phase (run by `check_poles`), come from the C++ library's own check phase (piece 4,
    built in 3d); the other MadLoop entry points of the FKS side (`BinothLHA`'s metadata and options,
    `check_poles`, and the calls of `check_sudakov.f` and `check_sudakov_angle2.f`) move to the bridge
    (piece 5). To update: "Rescue of unstable virtual points" and "Reduction calls", both "as decided in
    3d step 0", are built in 3d (items 4 and 5), so 3e only removes the `mp_*` files and MadLoop's
    reduction interfaces from mg7 outputs, and its size ("set by 3c and 3d") shrinks accordingly.
    Loop-induced outputs join the 3e rule: they are refused when the output is written, which leaves P9
    without an mg7 output under G7 (see "What the C++ virtual covers"). The rotation tests and the
    libraries an mg7 output lacks are run-time settings of `MadLoopParams.dat`: the C++ library refuses
    the rotation tests with a message and drops the missing libraries with a warning when it reads the
    card, not when the output is written. Keeping the rotation tests refused is the user's decision of
    2026-12-22; the plan can list it with its other decisions.
11. **One helicity per call (the user's decision of 2026-12-22).** The C++ numerator computes one helicity
    per call, the same in every SIMD lane, as MadLoop does: no per-lane helicity. A helicity sum is one
    call per helicity, accumulated, then reduced once. Under MC over helicities the queue therefore fills
    pages by drawn helicity (piece 3); the plan's design point on batching can say so. The flavour rows
    of a page may differ (step 3): a page needs one helicity, not one row, though a page of mixed rows
    does the work of all its rows.
12. **The dd library's build (design point 6, D1).** Build it without CompleXDW's forced inlining, which
    `madmatrix.mk` sets for every dd build (`-DXDW_FORCE_INLINE`, `madmatrix.mk:698-699`), SIMD at `-O2`.
    With the forced inlining, GCC 13 takes 38 to 89 minutes to compile one grouped e⁺e⁻jj class at
    `-O1` (2 hours for SIMD), and more than an hour for g g > t t~ g. Without it, the SIMD build at `-O2`
    compiles as fast as the double one (46 s and 73 s) and is 11 to 18 times faster than MadLoop's rescue
    numerator ("Timing on manneback"). Forced inlining would give a faster kernel (2.5 times for
    u u~ > t t~ in SIMD at `-O3`), but GCC cannot build it for the larger virtuals in a usable time.
    With clang, the scalar dd build also needs `-fno-slp-vectorize`: clang's SLP vectorizer takes 25
    minutes on the scalar dd kernel of grouped g g > t t~ g, for no gain in speed ("The parent's review of
    step 3"). Whether the Born's dd builds should keep the forced inlining was not measured here; the
    virtual's dd library at least needs its own flags. Splitting the generated
    header by loop group would still shorten every build, and belongs with the GPU build (step 5).
    Done in step 4 for the rescue library that the harness builds (`build_rescue`); `madmatrix.mk`
    changes when mg7 builds the virtual.
13. **MadLoop's grouped rescue rounds couplings to double (Validation, Phase 3e).** In grouped virtuals,
    MadLoop's quadruple-precision path reads the flavour couplings at their double values, and its
    `MP_*M_*` vertices add combined couplings in double ("Step 3: results"). This is harmless for
    MadLoop's own runs. But D1's rescue then differs from MadLoop's grouped one by about 1e-16 relative,
    times the conditioning of the point. The validation of the rescued values in step 4 should therefore
    use the bound of the double path for grouped virtuals, or a fixed Fortran. Fixing the Fortran
    (flavour tables of `MP__` couplings for `MP_GET_FLV_COUPLING_VALUE`, and `COMPLEX*32` couplings in
    the `MP_*M_*` routines) is optional. It belongs on the grouping branch, with item 8, if it is done
    at all. Phase 3e removes those files from mg7 outputs anyway. Done in step 4: the harness checks a
    grouped rescue with the double-precision bounds.
14. **HELAS under dd (with the dd library, step 4).** `vxxxxx` computes `fpsqrt( 0.5 )` in double under
    dd (`aloha/template_files/madmatrix/helas.h:536`, `helas_fd.h:515`). The fix,
    `fpsqrt( fptype_amp( 0.5 ) )`, changes no double result. It does change one IOTest golden
    (`FDgauge_madmatrix`), so it needs the user's OK. Done in step 4 (`helas.h`, `helas_fd.h`), with the
    user's OK of 2026-12-23. The golden `IOTestFDGauge/FDgauge_madmatrix/%FD_madmatrix%src%HelAmps_sm.h`
    now differs from the output by that line; it is not regenerated here.
15. **Range checks in the C++ driver (step 4).** The kernel takes the flavour row of each lane
    (`rows[l]`) and the flavour of each leg in each lane (`flavors[l * nexternal + i]`) as given:
    - a row out of range reads outside the row masks (`loop::rows_keep`), which is undefined behaviour;
    - a flavour index out of range, or not the one its row gives that leg, is not an error: the loop
      vertices then take a zero coupling (`loop::flv_lookup` and `loop::flv_coupling` map it to none), and
      the numerator is silently wrong.

    The driver must therefore check both once per page, before the first kernel call, and stop on a bad
    value: each row in [0, `nrows`), and each leg's flavour the one its row gives (-1 or in
    [0, `nmaxflavor`)). Taking the legs' flavours from the virtual's flavour table by row, as MadLoop's
    `GET_VIRTUAL_FLAVOR` does, leaves only the rows to check. The harness takes both from MadLoop, so they
    were always in range there. Done in step 4 that way ("The rows of a page").
16. **Rational constants under dd (with the dd library, step 4).** The MadMatrix ALOHA writer writes the
    rational constants of a Lorentz structure as quotients of double literals, such as `93./17.`
    (`madmatrix/model_handling.py:219`, used for the tree and loop routines alike). The compiler folds
    them in double, so under `FPTYPE=dd` such a routine is exact to 1e-17 only. In these virtuals only
    HEFT's R2 vertex `VVS10_3_0` has them; it put the counterterm sums of g g > x0 g 2.5e-17 off
    ("The parent's review of step 3").
    - The writer should write each constant that a double does not hold as a pair of words, as the
      generator does for the colour factors (`loop::constant( hi, lo )`). The helper then has to move
      where tree routines can include it. A quotient in `fptype` would also be exact, but costs a division
      per call unless the compiler folds it.
    - It changes no double result, but it changes the text of any IOTest golden that has such a constant.
      So it needs the user's OK, as plan change 14 does.
    - The same function writes any other constant, irrational or with a denominator above 100, with nine
      decimals (`'%.9f'`, line 214), in double too. The Fortran writer keeps every digit. None of these
      virtuals has such a constant.

    Done in step 4 (`madmatrix/model_handling.py`, tests in `test_madmatrix_writer.py`): such a constant is
    written as two words, through `fpconstant( hi, lo )` (step 3's `loop::constant`), now in each backend's
    `MadMatrixFptypes.h`; the other constants keep every digit.
17. **The virtual in its own library (step 4, macOS).** On macOS, C++ compiled by clang and linked by
    gfortran cannot catch an exception. gfortran passes `-no_compact_unwind` to the linker, and clang's
    objects describe most of their frames only in the compact unwind tables, so an exception thrown
    through them ends the program, even when the same function catches it. `-femit-dwarf-unwind=always`
    does not help. The C++ virtual must therefore be a library of its own, linked by the C++ compiler as
    the MadMatrix Born libraries are, and not objects in the gfortran-linked FKS executable. Otherwise
    its error messages (a bad row, a refused card) become plain aborts. The harness links through
    gfortran's own `-###` command without that flag (`link_unwinding`).
