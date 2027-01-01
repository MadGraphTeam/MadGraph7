# Where aMC@NLO spends its CPU, block by block (B0)

Dec 19, 2026 · study · work package B0 of `dev/plans/nlo_full_madmatrix_umami.md` · tree `49b43879eb`

That plan is not on this branch (commit `4f9b418361`). Phases 3c to 3f of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md` replaced it. B2, B3 and L1 to L6 below are its steps.

The question was which block of the NLO matrix element pays most to move to MadMatrix first. The candidates are the Born, the colour links, the spin piece, the extra counterterms, the virtual and the real.

## Setup

- **Processes:**
  - `p p > e+ e- [QCD]`
  - `p p > t t~ [QCD]`
  - `p p > w+ j [QCD]` (ptj 20)
  - `p p > t t~ j [QCD]` (ptj 20)
  - `p p > j j` was generated but not run.
- **Output:** plain Fortran (no `--me_exporter`), `loop_sm`, `nn23nlo`.
- **Runs:**
  - fixed order (FO) and MC@NLO at parton level (`launch aMC@NLO -p`);
  - the phase 0 cards of the flavour-grouping validation;
  - 4 cores, one run at a time.
- **Two measurements:**
  - **A**, the sampled `timing.f` categories, one point in 100, printed as `Time spent in …`;
  - **B**, a call-stack profile taken by a SIGPROF profiler linked into `madevent_mint*` (macOS `sample` hung the machine).
- **Raw data** (outside the repo): `~/Documents/mg7_nlo_b0/RESULTS.md`, holding the commands, cards, cross sections, per-step A tables and the B detail, plus `archive/` and `samples/`.

## Shares (B, % of CPU in the integrand, integration steps)

| run | Born | colour links | real | virtual | PDFs | phase space | rest | glue part of Born + links |
|---|---|---|---|---|---|---|---|---|
| e+e- FO | 8.5 | 0.9 | 4.6 | 7.2 | 63.1 | 6.5 | 9.2 | 3.3 |
| e+e- MC | 13.6 | 0.5 | 12.4 | 2.6 | 33.5 | 9.9 | 27.6 | 6.8 |
| tt~ FO | 11.2 | 4.6 | 13.7 | 11.3 | 40.8 | 5.0 | 13.5 | 7.7 |
| tt~ MC | 12.5 | 3.3 | 26.0 | 4.6 | 17.7 | 7.3 | 28.6 | 8.1 |
| W+j FO | 5.6 | 1.1 | 6.1 | 9.3 | 62.3 | 3.4 | 12.2 | 2.7 |
| W+j MC | 11.1 | 0.7 | 16.5 | 1.9 | 13.3 | 10.9 | 45.6 | 6.5 |
| tt~j FO | 12.2 | 1.7 | 29.0 | 31.2 | 14.3 | 2.8 | 8.8 | 3.3 |
| tt~j MC | 11.4 | 1.4 | 55.1 | 5.6 | 4.4 | 3.8 | 18.1 | 4.4 |

- **Integration steps:** FO is the refine step; MC is MINT1 and MINT2.
- **What the first two columns hold:**
  - The spin piece is inside the Born column. `BORN` already sums both helicities of the FKS gluon, and the spin correlation is one more colour contraction (`JAMPH`) in the same routine. `sborn_hel` is called only by the virtual's helicity sampling (0.1%).
  - The extra-counterterm Born is 0 in all four processes.
- **The glue column:** samples whose innermost frame is the Born-support layer rather than amplitude code (`mcb_provider_N`, `born_evaluate`, `born_query`, `born_helicity_state_equal`, `born_model_state_equal`). It is 35–55% of Born + links for e+e-, tt~ and W+j, and 24–30% for tt~j.
- **Rest of W+j MC:**
  - fastjet 12%;
  - `cluster.f` 4%;
  - MC counterterms and shower scales 5%;
  - `coup3` 4%;
  - FKS logic 5%;
  - MINT and bookkeeping 5%.
- **A, whole runs** (% of total CPU):
  - real in MC@NLO: 13.8 (e+e-), 26.1 (tt~), 17.5 (W+j), 49.4 (tt~j);
  - virtual in FO: 30.2 (tt~), 20.5 (W+j), 71.4 (tt~j). It is dominated by the grid setup, where the virtual runs at every point: 86% of tt~j FO MINT0.

## What pays first

1. **The real emission in MC@NLO**, in every process: 12–26% of the integrand, and 48–55% for tt~j. In tt~j MC the gg → tt~g channel alone is 54% of all CPU, and its real matrix element is 29%. That is the real offload already in place, and the flavour-grouping reactivation (`dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`) builds on it.
2. **The virtual at fixed order** (20–71% of the run). That is the loop library and the virtual trick; L1–L6 of the plan, not a tree-level port.
3. **The Born with its colour links and spin piece** (7–16% everywhere), only together and only with the glue layer:
   - Moving the Born amplitudes to MadMatrix while keeping `born_support`'s per-call dispatch saves at most the non-glue half, about 3–9% of the integrand.
   - So B3 should hand MadMatrix a batch per lane cohort, not one call per `mc_born_local` request.
   - The colour links alone (0.5–4.6%) are not worth a separate step.
4. **The non-matrix-element costs** are as large as any tree-level block in the light processes, and MadMatrix does not touch them:
   - **PDFs:** the built-in `nnevolvepdf` interpolation, called per flavour from `dlum_N` → `pdg2pdf`, takes 41–63% of the light FO refine steps.
   - **Jets, scales and FKS bookkeeping** in W+j MC.

## Observations

- **FO real time is booked as weights.**
  - `Template/NLO/SubProcesses/driver_mintFO.f:780` and `:1041` call `smatrix_real_amp_frame` outside `timing_enter(timing_real)`.
  - The base of the timing stack is `timing_weights` (`Template/NLO/Source/timing.f:53`).
  - So A's FO "Real" (0.1–0.5%) is wrong: for the tt~j FO refine, A gives 0.1% where B gives 29%. The MC path (`fks_singular.f:4724`, `fks_buffered.f:670`) is timed correctly.
- **The Born provider is called on rejected points.**
  - At fixed order, 24% of the `mc_born_local` calls in DY and 12% in tt~ have `p(0,1) = -99`, the flag `reject_fks_phase_space` sets (`genps_fks.f`).
  - The Fortran Born there is not finite and is not used.
  - These calls are probably hits in the provider's LRU, which is keyed on the momenta. Their cost is not measured.
  - MC@NLO makes no such call.
  - Counted by the B2 Born check (`MG7_NLO_BORN_ORACLE_PERIOD`).

## Caveats

- **Machine load.** Other users' jobs put the load at 20–175 during the first pass and 8–60 during the profiled reruns. Shares are CPU-based, but contention can move them by a few points. Wall times are not comparable.
- **A's estimator.** One point in 100, times 100, so the categories sum to 95–111% of the total.
- **B's profiler** over-weights system calls. The `getrusage` calls of `timing.f` (6–40% of samples) were dropped rather than reassigned. A short FO run has about 1.4k samples, so a 5% share is good to about ±0.6 points.
- **Reproducibility.** The profiled reruns reproduce every cross section exactly (same seed). A from the reruns agrees with the first pass within about 4 points for the matrix-element and PDF categories.
