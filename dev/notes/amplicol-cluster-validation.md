# Amplicol cluster validation (#514), 2026-12-21

Validation of #514 on a Slurm cluster, following `dev/plans/amplicol-cluster-validation-plan.md` (reduced scope, section 5).
All runs finished. Raw data, per-run results and the generated tables stay on the cluster; the
validation tools are kept outside this repository. Run labels in backticks (`r4_*`) name campaign stages.
Tested: #514 `673e3e1115` (B514), the same with F1/F2/selector-only/C-dedup/LC-from-FC off (OFF),
`main` at the merge base `b83a7c3d19` (MAIN), madmatrix (MM). CPUs: EPYC 7452, Xeon Silver 4214; 4 cores per job.
PDF NNPDF40_lo_as_01180.

## 1. Verdict per feature (provisional)

| Feature | Verdict | Evidence |
|---|---|---|
| Flavour unions, LC crossing, C-dedup, selector-only, LC-from-FC | pass; one metadata defect | sigma B514/OFF equal on every row (2 to 5j, 4-parton-line, bb, tt, V+jets, epem, Z'); selector-only off = on (1.0000 +- 0.0004, R4b); 24/24 same-seed pairs give the same events; matrix elements equal MadMatrix pointwise; features off vs MAIN at identical points: ee3j bitwise, pp4j and ee4j at self-replay level (R8). **S7: Z' model (H0) pp>jjj: 36 union members inherit the representative's Z' s-channel resonance channels they cannot have (e.g. d~u > d~ug with Z'->(d~u)); sigma unaffected, LHE resonance records would be wrong (untestable: Z' LHE writing crashes, pre-existing).** C-dedup saves 1.9x (H3i) and 1.2x (H3ii) library time (T5) |
| `two_lines_resample` | **3 issues, all pre-existing (MAIN too) or symptoms of one** | (a) ee4j sigma +0.48 +- 0.09% vs `all` over all arms (MAIN alone +0.36 +- 0.15%): the mode adds 1.37% for the >2-line flavours where `two_lines` shows they are 0.83%; suspected identical-quark symmetry factor in the non-union switch weight (`umami_reweight.py:818-820`, same formula on MAIN); pp4j (union path) unaffected. (b) muF systematics do not close for ~0.3% of pp4j events (MAIN 66/20k): confirmed cause `systematics.cpp:837`, the PDF denominator stays that of the pre-switch flavour (40/40 bad events close with it). (c) helicity flips on massive charm (23 in 1.1M, also without crossing: 15 in 900k on the all-off output): all flipped events carry the known charm mass/flavour mislabel (3.3). Otherwise: sigma vs `all` within 0.1% at pp4j; switched flavour, helicity and flow: chi2 p 0.08 (default vs crossing off, 46k switched draws) and 0.38 (default vs all off, 44k); permuted-colour control caught |
| MLM classes | **regression, small (only #514 issue with numbers)** | B514/OFF equal; offset to MM accepted; B514 +0.24% at 4j vs an exact reference (MAIN agrees with it): new flavour-group representatives enter the MLM PDF ladder, see 3.2 |
| Gridpacks, cluster mode | pass; two pre-existing cost problems | 10/10 gridpack tasks; cluster vs single run within 2 sigma at 4j; cluster ee3j with `cluster.fix_max_weight = false` 0.9999 +- 0.0006 (3 seeds). Default `fix_max_weight` makes each of the 78 ee3j group jobs generate 1e5 events (> 24 h; `cluster_run.py` unchanged by #514). Gridpack ee3j 3.4x slower than the run (unw. eff. 7e-5), MAIN the same (pp4j: no slowdown) |
| Size work (pre-size `fd201ae510` vs B514) | pass | byte-identical LHE (X0d) at pp4j, tt2j and old output on new runtime (I5) at pp4j; ee3j momenta differ <= 4e-12 from code generation (evaluator settings, schedule grouping). R7 not bitwise but at self-replay level (pp4j 3.8e-10, tt2j 1.3e-10, pp6j 1.9e-9, ee3j 6e-12 of max_h). Libraries 1.5-2% faster (T6) |
| MadNIS | pass (reference was low) | 4j, 5j, tt2j agree with VEGAS; ee3j +0.07 to +0.13% in 5 trainings against 20 standard VEGAS seeds, but VEGAS with a larger survey is itself +0.10 +- 0.04% above standard VEGAS (5 seeds; truncation off: 0.99996 +- 0.00034) |

## 2. Decisions for the user

- **O2 (replay threshold).** LC differences reach 2.3e-9 of max_h (5j), above the plan's 1e-10. At 4j an output replayed
  on itself already gives 4e-10 (OFF too), so a fixed 1e-10 cannot be met there. At 3j the self-replay is exact and
  crossing (9e-10) and unions (5e-10) both contribute. Suggest the conditioning-scaled threshold.
- **External particles with a width.** MadGraph drops the propagator width of particles that are also external
  (`zerowidth_external`), amplicol keeps it: at tt+1j/2j up to 0.25% per point, 1e-5 on average, and |M|^2 then depends
  slightly on the frame. Follow MadGraph, or document?

## 3. Findings

### 3.1 Matrix elements
Final-state symmetrised full-colour |M|^2 from the two production libraries (option weights included) against MadMatrix in
double precision, 100 points per flavour, up to 6 legs. QCD, bb, massive charm, V+jets and epem: <= 3e-11 (pp>4j: 275
flavours, 6e-13). This also covers PW5 (missing helicities) and the flavour factors. With all widths 0 every other comparable row
agrees too (<= 2e-12). At physical widths the differences are conventions: t-channel widths (Z', exact with
`zerowidth_tchannel False`), gauge (4 leptons, exact against MadMatrix in Feynman gauge with t-channel widths), external
tops (above). H2b is not usable against MM: the test model is not gauge invariant (MM itself moves by 8e-4 under a boost).

### 3.2 Offsets to MM
- **pp>4j unmerged +0.19%, massive charm +0.36%.** MAIN shows the same at 4j. Not the matrix elements (3.1). Likely MM's
  survey: some of its 254 (697) channels stop after a few thousand points with estimates 2x below other seeds (channel
  1.0: 583 +- 59 pb against about 1200 pb); channel chi2/dof between seeds 2.3 (3.1), amplicol 0.9 at pp>4j.
  With a larger survey (`r4_mmbias`, 4 seeds) the MM channels become
  consistent (chi2/dof 1.1) and the pp>4j offset is +0.12 +- 0.04% (borderline, 3.2 sigma; not significantly lower than +0.19%);
  with sde_strategy=denominators in MM it is +0.33 +- 0.07%. So undersampling is real but not shown to explain the offset.
- **MLM pp>4j +4.4%, pp>3j +1.9%, V+2j +1.1 to 1.3%: expected and accepted** (maintainer decision, 2026-12-16): the two
  backends cluster differently. MAIN vs MM shows it too: +4.1% (5 seeds), +1.8%. At 3j the result depends on which diagram the
  clustering follows; with all diagrams in both backends 3j agrees to 0.4%,
  but 4j still differs by 3.7%. A larger MM survey lowers the 4j offset from 4.4% to 2.7%. Not followed further.
- **MLM pp>4j B514/MAIN +0.28 +- 0.04%** (5 MAIN seeds, 7 sigma; 3j +0.14 +- 0.06%). Within 1%, but a fail by the plan's |z| > 4 rule. Same shift with all features
  off (+0.26 +- 0.04%), so not the features. Not the class fix `4b59be73db`: these runs use the default lc_flavors = all, where it has
  no effect. CKKW-L and unmerged pp>4j show no shift.
  Cause found (`r4_mlmswap(2)`, `r4_mlmrep`): the shift follows the generated output, not the runtime, and stays with 4x events.
  Flavour groups, weights, flows and diagrams are identical; only each group's representative (first option) differs
  (MAIN d d~, B514 c c~ for g g > g g q q~). The MLM PDF ladder (`beam.pdf_reweighting`) uses the representative's pdg for beam
  lines whose flavour changes along the clustering. B514 output with MAIN's representatives = MAIN (1.0002 +- 0.0004);
  with `pdf_reweighting = false` B514 = MAIN (0.9999 +- 0.0004). Exact reference with every option its own flavour (2557
  flavours): MAIN 0.9996 +- 0.0004, **B514 1.0024 +- 0.0003 (8.9 sigma)**. So #514's representative choice moves MLM 0.24% away
  from the correct value; MAIN's agreement is luck of ordering. Fix options: use the event's actual flavour in the ladder, or
  order representatives deterministically with light quarks first.

- **ee4j (default mode) MAIN/B514 +0.27 +- 0.09%** over 25 vs 35 seeds (new 15+15 alone +0.11 +- 0.13%); identical points agree (75M, 1e-9 of max_h): statistical, no #514 effect.

### 3.3 Existing problems, not from #514
- `tests/__init__.py` imports `bootstrap` from a moved module: mg7 suites skip silently (also on `main`). All pass when it is found.
- LHE output crashes for Z' models (MAIN too); `heft` does not compile for amplicol (MAIN too).
- Massive charm: 1.3% of events have an incoming charm written with m = 1.55 on massless kinematics, in amplicol and MM.
- `two_lines_resample`: systematics denominator and ee4j overcount (see 1); cluster `fix_max_weight` cost and gridpack ee3j efficiency (see 1).
- MM h1a_jjj `fix` runs: `run_card.toml` missing in the run directory (5 tasks, not investigated).
- MM: flavour-violating Z' pp>3j needs `--use_crossing=False` (MAIN not tried).

## 4. Performance (shared nodes, one thread, noise about 8%)
All features on vs off: ratio step 4.7x, 5.1x, 4.3x faster at 4j, 5j, 6j; leading-colour step 1.26x, 1.24x, 1.46x. Crossing alone makes
no resolved difference in the LC step. Exclusive-node timings (T8) are not possible here.
pp6j survey 1/2/4/8 threads: 78.6/46.4/29.0/29.8 s (no gain beyond 4); pp5j peak memory 0.41/0.95/1.66 GB at 1/4/8 threads.
Launch timings are too noisy on shared nodes for T11 (15x spread between seeds).

## 5. Not done or reduced
FSAMP deferred; MadNIS trained once per arm (ee3j 5x); no 7j launches; PW2 (Parke-Taylor), R6 (switch relabelled vs direct:
no runtime control to force a path), T5 partly, T8, T11, T12 open. Done since the last draft: PW3 (2->2 closed forms <= 1.3e-13 at zero
width), PW4 (boost+rotation <= 1.1e-11 incl. pp6j, 4 flavours), R7, R8, S3/S4 (0 violations, 125 outputs), S6 (repeat generations
differ only in ids/hashes, a gzip header and one payload's size), S7, S8 (83M events), X8 (parton shower: 28 shape tests, min p 0.023).
Ratio replays have 1.3k to 20k points: the ratio library is called on few events, so 2e4 is not reachable by longer runs. MG5 standalone replaced by MadMatrix in double precision for PW1.
V2 (permuted colour lines) is caught by R9; the event-level check has too little power (p 0.003 with 24% of events changed, threshold 0.001). V1, V3 are caught at 10% defects (p < 1e-30).
