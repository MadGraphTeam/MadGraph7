# amplicol cluster validation and benchmarking campaign (PR #514 and follow-ups)

Written on 2026-12-10 against PR #514 (`feat-amplicol-mixed-flavor`) at
`fd201ae510`, plus the output-size work (`b2a7298e43` … `5e2f4aa42d`): build
straight into `lib/`, strip local symbols, gridpacks copy only run-time files,
colour table once in `subprocesses.json`, compact JSON, switch targets built once,
zstd-compressed pacbin members, and tree libraries linked against a tree-only SDK
archive (no loop SDK, no Symbolica, no `pyamplicol::unlock()`). The MLM
gridpack "bug" from the size audit turned out not to be one (identical events
locally). Locally measured: 6j dir 436.6 → 213.4 MB, 4j MadNIS gridpack
58.4 → 33.0 MB, weighted throughput ×1.002–1.005, bitwise-identical events.
Not tested locally: Linux/GNU ld (`-Wl,-x`, tree archive `ar t` and link probe),
multi-provider processes end to end, an uncertified provider opening
`lc_all_flows` from a pruned gridpack. The physics-aware flavour sampler is on
`feat-amplicol-flavor-sampler` (`6b5c82bf5d`, based on `fd201ae510`). Line numbers drift.

This plan says **what** to check and **how to judge it**. An agent on the
cluster works out job scripts, scheduling and resources. Paths are relative to
the repository root unless stated otherwise.

**Deliverable:** one results report, with verdicts and tables but no raw data,
committed to `dev/notes/` on the #514 branch. Section 9 lists what it must
contain.

## 1. Purpose, scope and principles

### 1.1 What is under test

| Arm | Branch / commit | Used for |
|---|---|---|
| **B514** | `feat-amplicol-mixed-flavor` head at campaign start. Record the hash. | Everything |
| **B514-pre-size** | The last #514 commit before the size work (`fd201ae510`, unless the branch log says otherwise) | Size and load-time A/B, bitwise checks of the format changes |
| **B514-no642** | B514 with the #642 first-peel commit(s) reverted, nothing else | First-peel baseline (§6.2) |
| **MAIN** | `main` at the merge base of #514 | Run-time reference ("did #514 regress anything"); σ reference at 5–6j for code #514 changed in both arms (VEGAS hold, MLM fix) |
| **FSAMP** | `feat-amplicol-flavor-sampler` head (option off by default) | Flavour-sampler study (§6.1) only |
| **MM** | the MG7 madmatrix backend (`output mg7` without `[amplicol]`), same tree as B514 | Physics reference up to 4j, 5j by the rule in §3.6 |
| **MG5** | MG5 madevent, non-gridpack mode, same tree | Independent reference for selected rows only (§3.5) |

The madmatrix helicity-recycling fix for flavour-grouped charged-current
subprocesses (`0d251d6d74`, the ×4 on the W→jj peak) is an ancestor of #514, so
MM and MG5 built from the B514 tree have it. Confirm this in the report for
every W row (B4, C2, C3, D1–D4, E1).

Runtime-only toggles (environment variables, run-card keys) use **one build**
for both arms. Toggles that need regeneration (`set amplicol_* ...` before
`output`) use one build with two outputs.

### 1.2 Principles

1. **Correctness first.** Cross sections and distributions must be unbiased.
   Flavour unions, crossing, C-dedup and LC-from-FC must be active exactly where
   they are valid. This is shown in three ways: structurally (what the
   artifacts contain, against what the rules predict), pointwise (MEs against
   references on identical points) and statistically (σ, shares,
   distributions). A feature that is active where the rules say it must not be
   is a failure even if the numbers agree.
2. **Launch run time decides defaults.** A resolved launch run-time regression
   blocks a default flip, even if generation gets faster. Generation time and
   size matter, but they come second.
3. **The run-time A/B metric is weighted-sample throughput from short
   fixed-size runs**, with paired arms and A/A twins (§5.2). Unweighted
   campaigns are not used for timing, because VEGAS steering noise sets their
   length. The exception is changes that alter the sampling (first-peel,
   flavour sampler, learned ratio). These use time per final event (§6).
4. **pp>7j is the target.** Report every scaling metric against multiplicity
   (3j…7j) so the trend to 7j is visible.
5. **Reports, not raw data.** Raw data stays on the cluster (§9.3).
6. **Pin every number to its software and machine.** Record the commit hashes
   (MG7, pyamplicol, madspace, and that pyamplicol's `_source_hash.py` matches
   the tree), release builds, CPU model, node, thread count, exclusive or
   shared node, and the full run card (or a hash plus a diff from the default).
7. **Every pipeline must be shown able to fail.** Each checker and comparison
   runs on a deliberately broken input once (§4.14) before its passes count.

### 1.3 Priorities

| Priority | Meaning |
|---|---|
| **P0** | Blocks un-drafting #514 |
| **P1** | Blocks keeping the #514 defaults on for that process class (unions, crossing, selector-only FC, LC-from-FC, `lc_flavors = all`) |
| **P2** | Extends coverage. Report it, but it does not block |

Every check below has an ID. The report gives a verdict per ID (§9).

### 1.4 Prerequisites, before any numbers count

**Tooling.** The UMAMI dump shim and the trace instrumentation used on the
laptop are lost. Only `replay_lc.py`, `instrument_load.py`, `wbench_lc.py` and
some analysis scripts survive in a session scratch directory, not in the repo.

- **Owner and home.** The cluster agent builds the tools as its first step, on
  a tools branch off #514 (`tools/umami_dump/`, following the precedent of
  `tools/tirust_capture/`: shim, replayer, README), and merges it into #514 by
  PR. Another workflow commits to #514 in parallel, so never push to it
  directly.
- **What to build.**
  - A forwarding shim for `lib/libamplicol_*.so` that dumps every UMAMI call as
    binary records: int64 header, magic `0x554d414d49`, then inputs (momenta,
    flavour, helicity, colour and random inputs, α_s), outputs (including
    `UMAMI_OUT_COLOR_INDEX`, `UMAMI_OUT_DIAGRAM_INDEX`,
    `UMAMI_OUT_DIAGRAM_AMP2`; `madspace/include/madspace/umami.h:155-190`) and
    status. Controlled by `UMAMI_DUMP_DIR`, `UMAMI_DUMP_LC_EVERY`,
    `UMAMI_DUMP_RW_EVERY`.
  - A replayer that runs recorded calls on another library, maps flavour
    indices by pdg configuration, can re-draw the colour and helicity random
    numbers at a fixed point (R9), and has a timing mode (§5.2 Method B).
  - The fixed-size weighted-throughput harness (§5.2 Method A).
  - A "values at every exported helicity" library variant, for per-helicity
    comparisons and the support check (PW5).
  - The structural checker (§4.1) and an LHE checker (S8).
- **Self-tests (must pass before use).**
  - Replaying library A against itself is bitwise over ≥ 1e4 calls.
  - A deliberately perturbed library (one helicity's value scaled by
    1 + 1e-9) is detected by the replay comparison.
  - The dump shim is off in every timing run (T, G), or its overhead is
    measured below 0.5%.

**Models.**
- `heft` and SMEFTsim are not in `models/`; stage them.
- The BSM test UFOs H0–H3 (§3.4) must be written as small copies of `sm`, with
  the parameters given there.
- A restriction card of `sm` with `WT = 0` (B2) and one keeping `MC ≠ 0` (A7).

**Known pitfalls.**
- Use `env -u PYTHIA8DATA` for any shower step: a shell 8.312 path breaks the
  HEPTools 8.317 showers.
- madevent resets `iseed` after a run, so set it again before every A/B run.
- `output mg7` refuses to run when pyamplicol's `_source_hash.py` does not
  match the tree. Rebuild; do not patch around it.
- Out of scope, so do not look for them: beam polarisation (MG7's run card has
  no polarised-beam option, and `{0}`-style polarisations are refused at
  `generate` for `[amplicol]`), pacrunner GPU sign-off.

## 2. Feature matrix

The defaults are those after #514. The MG7 defaults live in
`madgraph/interface/madgraph_interface.py:4375-4377` and
`madgraph/iolibs/export_cpp.py:3316-3323`. pyamplicol's own `ProcessConfig`
defaults stay off.

| ID | Feature | Toggle | Applies only when (from the code) | What must hold | Pass criterion |
|---|---|---|---|---|---|
| F1 | Flavour unions (LC and FC) | `set amplicol_flavor_unions True/False` (default on) | Union quarks are massless colour-triplet Dirac quarks with identical mass and width parameters. The strict vertex check passes at **every vertex allowed by the orders**, used or not. A W vertex, or any coupling that differs between flavours, drops the whole union, not just up- or down-type. Members have the template's coupling-order limits. ≥ 2 flavour classes. | Each member's ME equals the unions-off ME. Same channel and flavour layout. Correct flavour, PDF, symmetry factor and colour in the LHE. No union where the rules forbid it. | Replay ≤ 1e-11 relative to max_h. X0 identity. Structural expectation met. |
| F2 | LC crossing | `set amplicol_flavor_union_crossing True/False` (on; silently off without unions) | Every leg is a union quark or a massless gluon. A member is refused if it would be both crossed and conjugated, if it has its own s-channel resonance within the generated orders (a particle with a width parameter counts as possibly resonant even when its card value is 0: `_possibly_unstable`, `pyamplicol/src/pyamplicol/generation/s_channel_resonances.py:156`), or if a crossed quark is not chiral-eligible (massive, or custom propagator). Selected helicities or colour sectors are a hard error. | Crossed members give the uncrossed ME. Helicity map ρ and momentum signs σ are correct. The member's resonance list and channels equal the uncrossed ones. A crossed flavour samples helicities and colour flows in another order, so events are statistically equivalent only. | Replay LC ≤ 1e-10 relative to max_h, ratio ≤ 1e-11. S7 identity. Colour-choice and helicity statistics equal (R9, S8). |
| F3 | Selector-only FC | `set amplicol_selector_only_full_colour True/False` (on) | FC artifact only, recurrence mode | FC/LC ratio correct for mixed-helicity batches and small tiles | Ratio replay ≤ 1e-11 against selector-only off. X0b identity with the near-threshold rule. |
| F4 | FC crossing (J2) | Follows F2 when F3 is on; not separately toggleable through MG7 | As F2. Without F3, FC stays uncrossed. | FC of crossed targets equals uncrossed; same switched flavours, helicities, colour flows | 99.9% quantile ≤ 1e-12, or the per-point rule decided in O2. Max ≤ 1e-11. |
| F5 | LC-from-FC denominator | Runtime env `UMAMI_REWEIGHT_LC_FROM_FC=0` turns it off | Provider certified (`.rwd` PROV flag 4) and companion kind ≠ 0 per target. Uncertified providers get `lc_all_flows`. Kind 0 falls back silently. Certification is a static comparison of `lc_semantics` plus per-pair coverage, α_s power and parameters (`pyamplicol/src/pyamplicol/artifacts/umami_reweight.py:1291-1370`). | Same LC(h) as the reference. No inf ratio or `UMAMI_ERROR`. Certification fails where LC physics differs between the artifacts. | LC ≤ 2.3e-12 of max_h. Weight-level difference ≤ 1e-11. FC and switched rows bitwise. 0 UMAMI errors. Negative controls (R4b) not certified. |
| F6 | C-dedup of switch totals | env `PYAMPLICOL_SWITCH_C_DEDUP=0` at generation | `_pure_qcd` (`umami_reweight.py:289-301`): α_s power = n−2, all external legs QCD partons, no width parameter for an **external** parton. It assumes vector-like QCD vertices and **checks neither the vertices nor internal widths**. | Switch totals unchanged. Not applied to tops with a width or to EW processes. | Switch totals at roundoff against `=0`. The H3 boundary cases recorded (§3.4). |
| F7 | Cross-side relabelling of switch calls | Capability-driven (`rusticol.flavour-union-relabelling.v2`) | ≤ 16384 relabelled assignments per runtime, else per-side keys, else generation fails | Relabelled totals equal direct evaluation. 7j stays under the cap. | 99% ≤ 1e-12, max ≤ 1e-9. pp>7j catalogue builds. |
| F8 | Flavour switch | `[amplicol] lc_flavors = all / two_lines / two_lines_resample` (default `all`) | Two incoming partons (`switch_lines`, `madgraph/iolibs/export_amplicol.py:446-452`: every pdg of both initial legs is g or \|pdg\| ≤ 6, so `define p = p a` turns it off for the whole definition). Only flavours with **≥ 3 quark lines (≥ 6 partons)** are switched (`SWITCH_LINES = 3`). Three refusal cases (`madgraph/mg7/subprocess_amplicol.py:229-280, 458-485`): `[phasespace] merge_subprocesses = true` with `lc_flavors != all` → error "lc_flavors needs unmerged [amplicol] subprocesses"; `[custom_functions]` with `two_lines_resample` → error, only when a switch exists; `color_accuracy = lc` with `two_lines_resample` → falls back to `all` with a warning. An output without the switch file but with 3-line flavours → error "regenerate". MLM and CKKW-L with S are allowed. | `two_lines_resample` gives the same σ and ≥ 3-line shares as `all`. `two_lines` is a documented approximation. | §4.0 rules on σ and on the 3L share and its sub-shares. |
| F9 | VEGAS event hold | Always on for VEGAS batches with a ratio step | `generate_mode = events`, pipeline present | No bias in the event sample or the per-channel shares | Unweighted vs weighted distributions statistically equal (X4a) |
| F10 | MLM clustering classes follow `lc_flavors` | Always (MLM/CKKW-L) | — | No flavour-order dependence (the old −7% at 4j) | σ against MM within stat ⊕ 3%. Crossing on/off and `lc_flavors` modes equal within δ (§4.0). |
| F11 | First-peel mapping (#642, merged) | Unconditional. Hidden `[phasespace] color_ordered_mass_invariant_power` (0.5). | All colour-ordered walks | σ unbiased, class shares right (3L), forward and inverse consistent | §4.0 rules. Efficiency gain claimed only per §6.2. |
| F12 | Output-size changes (#514 size work) | — | Always | Nothing the run needs is dropped (`compiled-model.json` and `artifact.json` must stay). Compressed LC payloads are read back bitwise. Unlinking the loop SDK or Symbolica changes neither the ME nor the throughput. MLM works in gridpack mode (locally confirmed; recheck on Linux). Old outputs load correctly or are refused clearly. | Byte-identical LHE against B514-pre-size (X0d). No launch-throughput regression. Gridpacks run in every mode on a node other than the build node. |
| F13 | P1 compact resolved block | Always | — | Bitwise. Memory at 7j. | Covered by the F2 and F5 replays. Peak RSS reported. |
| F14 | Physics-aware flavour sampler (FSAMP) | Branch `feat-amplicol-flavor-sampler` (6b5c82bf5d on fd201ae510). `[madnis] flavor_sampler = levels / sequence` (default levels) plus `flavor_seq_floor_prior` (0.03), `flavor_seq_floor_class` (0.02), `flavor_seq_train_temper` (0.3), `flavor_seq_feature_dim` (32), `flavor_seq_hidden_dim`, `flavor_seq_layers`, `flavor_seq_bound_{initial,pattern,pointer,pointer_3l}`, `flavor_seq_features` (momenta / latent / none), `flavor_seq_learn` (all / no_pointers / initial_only). Re-read defaults from the branch. | MadNIS only, [amplicol] subprocesses only (others fall back to levels with a log line). Must refuse `two_lines_resample`. | Density equals `DiscreteFlavorLevels` at zero-init. σ unbiased. Default-levels graphs bit-identical to fd201ae510. | §6.1 |

## 3. Process catalogue

### 3.1 What the code predicts, and why the list is wider than pp>nj

A code read and small probes (LC generations with the MG `sm` model) showed the
following.

- **SM through MG7: unions act only on pure-QCD content.** Tops and massive b
  may appear as spectators.
- **Crossing acts only when every leg is a light quark or gluon.**
- **EW couplings switch both features off.**
  - `pp>jj` with explicit `QCD=2 QED=2` at the pyamplicol level: schema 1,
    0 unions, 0 crossed.
  - `pp>e+e−j`: nothing grouped, not even u with c.
  - `pp>tt̄j`: flavour-blind grouping of the light quarks only, no crossing.
- **Consequence:** for every EW process, unions and crossing must be **inert**:
  the outputs on and off must be **semantically identical** (§3.2) and give
  identical events. That is a strong and cheap boundary check.
- **The flavour switch needs ≥ 6 partons.** V+jets at ≤ 3j, tt̄ at ≤ 1j and
  pp>3j have at most 2 quark lines, so S runs there are null controls, not
  tests of the switch.
- **The refusal logic is never reached through MG7 with the SM.** That covers
  the own-s-channel crossing refusal and the vertex-symmetry union refusal:
  explicit orders are refused at `generate`, and minimal orders keep all-parton
  processes pure QCD. To exercise the refusals positively, the campaign needs
  pyamplicol-level explicit orders (class F) and BSM UFOs (class H).

### 3.2 Legend

- **Modes:**
  - V VEGAS, N MadNIS, M MLM (xqcut 20), K CKKW-L (ktdurham 30), G gridpack,
    C cluster mode;
  - S `lc_flavors = two_lines_resample`, L `two_lines`;
  - R `mode = reweight`; Lc `color_accuracy = lc`; Mg `merge_subprocesses = true`;
  - Y systematics on;
  - F flavour sampler; A asymmetric beams (X7).
- **Expected:**
  - ✓ applied, ✗ refused or inert, E error expected, ? to be measured.
  - **"inert" / "semantically identical"** means equal `process-groups.json`
    content, program and payload hashes, UMAMI metadata and `.rwd` sections,
    with ids, timings, digests and the representation keys excluded. MG7 always
    writes `flavor_unions`/`flavor_union_crossing` into the effective config
    (`madgraph/iolibs/amplicol_generation.py:173-185`), and pyamplicol already
    lists them as `_REPRESENTATION_KEYS` (`umami_reweight.py:1288`), so a
    byte diff of that file always differs.
- **References:**
  - OFF: same output with the feature off, same seed and sample count.
  - MM, MG5, MAIN: as in §1.1.
  - CF: closed-form ME, pointwise (PW3) or integrated independently (X1e).

### 3.3 Catalogue

**A. Pure QCD: the features must apply and be exact**

| ID | Process (model) | Mult. | Expected | Reference | Modes | Prio |
|---|---|---|---|---|---|---|
| A1 | `p p > n j` (`sm`, 4FS) | 2–7j | unions ✓; LC+FC crossing ✓ (LC programs 3/3/4/4/5/5 at 2–7j crossed, 7/10/11/14 uncrossed at 3–6j); C-dedup ✓; LC-from-FC certified ✓; switch ✓ from 4j (3j under S is a null control) | OFF (replay at every n; σ and distributions at 2–6j); MM 2–4j (5j by §3.6); MG5 3j; MAIN σ at 5–6j and run time | V N M K G C S L R Lc Mg Y A F | P0 |
| A2 | `p p > n j` 5FS (`sm-no_b_mass`, b in `p`, `j` and `[multiparticles] jet`) | 2–6j (7j generation) | as A1, with b as a fifth union flavour, crossed; a cut set without b in `jet` → E (cut not flavour-blind) | OFF; MM 2–4j | V N M S | P1 |
| A3 | `g g > n g` | 3–7g | single class (no union); LC-from-FC with the colour kernel (`lc-kernel.v1`) | OFF (`lc_from_fc`); MM ≤ 5g; CF gg>gg (PW3), Parke–Taylor (PW2) | V N | P1 |
| A4 | single contents: `u u~ > d d~ g g`, `u d > u d g g`, `g g > u u~ d d~`, `u u > u u g`, `d d > d d g g`, `g g > u u~ u u~` | 4–6 legs | ✓; crossed members against their own unions-off programs; crossing without conjugation; identical-quark members included explicitly | OFF per member key; MG5 standalone (PW1) | V A | P0 (closes O2) |
| A5 | `p p > b b~ + 0..3j` (`sm`, massive b) | 2–5 final | unions ✓ on light lines only; crossing ✗ on every b slot; C-dedup ✓ (b has no width); switch keeps b slots | OFF (crossing on/off semantically identical for b content); MM; MG5 1j | V N M S | P1 |
| A6 | `p p > b b~ + 0..3j` 5FS (`sm-no_b_mass`) | 2–5 final | b crossed; a non-flavour-blind b cut → E | OFF; MM | V M | P2 |
| A7 | `p p > 4j` with massive c (restriction card keeping `MC ≠ 0`; `define p = g u d s c u~ d~ s~ c~`, `j` and `jet` likewise) | 4j | unions exclude c (different mass parameter); crossing refused on c legs (not chiral-eligible); C-dedup ✓ (no c width) | OFF; MM; X2 exact flavour tuples | V S | P1 |

**B. Heavy quarks: unions on spectator lines, crossing inert**

| ID | Process | Mult. | Expected | Reference | Modes | Prio |
|---|---|---|---|---|---|---|
| B1 | `p p > t t~ + 0..3j` (stable tops, WT from the default card) | 0–3j | unions ✓ on light lines; crossing ✗; C-dedup ✗ (external top with a width parameter); switch ✓ from 2j (tt̄jj = 3 lines), keeping t/t̄ momenta and slots; known ≈2× switch cost (skipped arrangements) | OFF; MM; MG5 1–2j; CF gg→tt̄, qq̄→tt̄ (PW3) | V N M S R Y A F | P0 (tt̄jj switch) |
| B2 | B1 generated with a restriction card that sets `WT = 0` at import (the width becomes UFO `ZERO`) | 2j | C-dedup ✓ (the other branch of the width gate). Confirm in S5 before the runs. `set width 6 0` on the card does **not** do this: `_width_parameters` keys on the parameter existing, not on its value (`umami_reweight.py:276-286`), so C-dedup stays off (correct, conservative; X9 negative control) | B1; `PYAMPLICOL_SWITCH_C_DEDUP=0` | V S | P2 |
| B3 | off-shell tt̄ `p p > e+ ve b e- ve~ b~`; `p p > e+ ve b j` | — | E at launch: a coloured s-channel resonance with width > 0 and mass above its decay legs (`active_resonances`, `subprocess_amplicol.py:160-185`) | — | — | P1 (refusal) |
| B4 | single top `p p > t j`, `p p > t b~` (5FS) | 0–1j | unions ✗ (W vertex); crossing ✗ | MM; MG5 | V N M | P2 |
| B5 | `p p > t t~ w+`, `t t~ e+ e-`, `t t~ h` | 0–1j | unions ✗; crossing ✗ | MM | V N | P2 |

**C. V+jets: unions and crossing inert; switch, resonances and LC-from-FC with colour singlets exercised**

| ID | Process | Mult. | Expected | Reference | Modes | Prio |
|---|---|---|---|---|---|---|
| C1 | `p p > e+ e- + n j` | 1–5j | unions ✗; crossing ✗ (inert); switch only from 4j; LC-from-FC certification ? (untested for EW classes; the planned `u u~ > e+ e- g g` case was never added to `test_companion_lc.py`) | OFF (semantically identical); MM 1–4j; MG5 only if MM disagrees with B514 (MG5 non-gridpack has a −0.5…−0.9% DY3j tension) | V N M K G S R Y F | P0 (1–3j inert and σ), P1 (4–5j, S) |
| C2 | `p p > e+ ve + n j` and the charge conjugate | 1–5j | as C1; switch targets (4j) consistent with the W charge | as C1; σ(W+)/σ(W−) | V N M S A F | P0 (1–3j), P1 |
| C3 | C2 with `sm-ckm` | 1–4j | fewer flavour-blind pairs than C2; at 4j the switch reaches Cabibbo-suppressed targets | MM with the same restriction | V S | P1 |
| C4 | `p p > ve ve~ + n j` | 1–4j | inert | MM | V N M | P2 |
| C5 | `p p > a + n j` | 1–4j | inert (the photon distinguishes u from d) | MM | V N M | P1 |
| C6 | `p p > a a + n j` | 0–3j | inert | MM | V N | P2 |

**D. Dibosons (+ jets), 4FS**

| ID | Process | Mult. | Expected | Reference | Prio |
|---|---|---|---|---|---|
| D0 | `e+ e- > e+ ve mu- vm~`, `u d~ > e+ ve e+ e-` | 0j | Open bug from 2026-11-11, not shown fixed: pyamplicol counts the WWγ/WWZ vertex twice. Check its status first. If it is still open, D1–D3 are expected failures, not #514 regressions. | MM (these are off-shell four-lepton final states, so there is no closed-form σ) | P0 (status) |
| D1–D3 | ZZ, WZ, WW → leptons, + 0..2j | 0–2j | inert. 5FS WW: 0j runs (only a t-channel top); `p p > w+ w- j` 5FS → E (s-channel top in g b > W W b) | MM | P1 |
| D4 | QCD-induced `p p > e+ ve mu+ vm j j` | 2j | inert; switch inert (at most 2 quark lines) | MM | P2 |

**E. Higgs**

| ID | Process | Mult. | Expected | Reference | Prio |
|---|---|---|---|---|---|
| E1 | `p p > h j j` (`sm`, pure EW: VBF plus VH(→jj)) | 2j | inert; W/Z resonances among jets; t/u-channel singlet-exchange interference in `u u > u u h` (LC-from-FC R4 row) | MM; MG5 | P1 |
| E2 | `p p > h + 0..3j` (`heft`) | 0–3j | unions ✓ only if the HIG vertices pass the strict check; crossing ✗ (H leg). 0j is a 2→1 process: MM supports it (`madgraph/mg7/madgraph_process.py:470-485`); check amplicol does too, else E with a clear message. **Suspected α_s-power mismatch** (O10): `amplitude_qcd_power` (`export_amplicol.py:246-251`) returns n−2−Σorders over orders above the lowest hierarchy, which counts a HIG vertex as one power of g_s. If GH ∝ α_s runs, the true \|M\|² power is one α_s higher than that count; MM/MG5 counting QCD orders may be off too. | Decided by X6c (systematics against direct scale-varied runs), not by MG5 alone; MM; MG5; CF gg→H (PW3, X1e) | P1 |
| E3 | `p p > j j j` (`heft`) | 3j | same programs and MEs as A1 in `sm` | A1 output | P2 |

**F. All-parton processes with EW orders (refusal logic, at the pyamplicol level)**

| ID | Input | Expected | Prio |
|---|---|---|---|
| F-1 | MG7: `p p > e+ e- j j QCD=0`, `p p > w+ w+ j j QCD=0`, `p p > j j QED=2` | E at `generate` (explicit orders refused) | P1 |
| F-2 | pyamplicol: `p p > j j j` and `u u~ > d d~ g g` with `--coupling-order-policy explicit`, QCD=3 QED=2, plus `--flavor-blind-strict --flavor-unions --flavor-union-crossing` | schema 1, 0 unions, 0 crossed. Record which rule fires (W vertex). MEs against unions off at random points. Also report the status of the PR's "QED=2 all-parton generation bug" at 3–4j. | P1 |
| F-3 | pyamplicol-only refusals: a light quark with a custom propagator (chiral-eligibility refusal); generation-selected helicities or colour sectors with crossing (hard error) | refused / E with the documented reason | P1 |
| F-4 | squared orders, and a 3-level hierarchy (SMEFTsim NP orders) | E (squared orders); systematics E for a non-unique `qcd_power` | P2 |

**G. Leptonic and photon initial states**

| ID | Process | Mult. | Expected | Reference | Prio |
|---|---|---|---|---|---|
| G1 | `e+ e- > n j` at √s = 91.188 and 500 GeV | 2–5j | no switch (no incoming partons); unions ✗ (Z couplings); crossing ✗. LC-from-FC with no PDFs (R4 row). MadNIS hits the known lepton-collider crash ("keys and values must have the same size"): use VEGAS, record the crash status only. | CF at 2j (e+e−→qq̄) and 3j (ERT, PW3); MM 3–5j | P1 |
| G2 | `e+ e- > t t~ + 0..1j` | 0–1j | inert | CF e+e−→tt̄; MM | P2 |
| G3 | photon PDF (`define p = p a`, QED PDF), `p p > j j`, `p p > e+ e- j` | 2–3 final | crossing ✓ only on pure-parton subprocesses, ✗ on γ-initiated. The switch is off for the whole definition, pure-parton subprocesses included (`switch_lines`): record as a performance finding. | MM; OFF | P2 |
| G4 | e+e− with ISR, γ-UPC | — | E at launch | — | P2 |
| G5 | DIS `e- p > e- j j`, asymmetric beam energies | — | Only if MG7 supports mixed lepton–hadron beams (the run card has a single `leptonic` flag, so probably not). Then: no switch, unions/crossing inert. Otherwise record as unsupported. | MM | P2 |

**H. BSM: the refusal logic and the C-dedup boundary exercised positively**

The models are specified in §3.4. Every H row needs its **positive control**:
σ and m_jj with the new couplings set to 0 must differ significantly from the
nominal, or the test is empty.

| ID | Model and process | Expected | Reference | Prio |
|---|---|---|---|---|
| H0 | universal vector Z′ (QCD-tagged). `p p > j j j` and `p p > j j` at 13 TeV | unions ✓ (identical vertices); crossing refused only for members with a possible Z′ s-channel (debug log "Flavour-union crossing: N crossed members, M refused", `pyamplicol/src/pyamplicol/generation/service.py:5726-5734`, M > 0); σ = OFF; Z′ in the LHE resonance records; C-dedup applied and correct (vector couplings: H3 control) | OFF per member key; MM | P1 |
| H1a | non-universal, flavour-violating Z′, couplings QCD-tagged. `p p > j j j`, `p p > j j` | u not merged with c or d; d and s still union; crossing refused for members with a Z′ s-channel; σ = OFF; showered m_jj peak ON vs OFF (X8) | OFF; MM | P1 |
| H1b | as H1a, couplings carry a new order `ZP` at the QCD hierarchy | `coupling_orders` leaves `ZP` uncapped, so `amplitude_qcd_power` returns n−2 although the amplitude mixes g_s and g_Z′ (`export_amplicol.py:229-251`). Expected E; if it runs, record the wrong `qcd_power` as a bug (systematics, α_s reweighting) and compare with what MM does | MM | P1 |
| H2a | axigluon/coloron with Γ > 0. `p p > j j j` | E at launch, for any mass: the gate is width > 0 and mass above the decay legs, not √s (`active_resonances`) | — | P1 |
| H2b | axigluon, M = 20 TeV, width UFO `ZERO`. `p p > j j j` | crossing either refused or exact against OFF (R2); record which. Variant with a width **parameter** whose card value is 0: `_possibly_unstable` counts it as resonant, so crossing must be refused for its s-channel members; the launch accepts it (width 0 is not active) | OFF; MM | P1 |
| H3 | C-dedup boundary, `p p > 4j` (the switch needs ≥ 6 partons), switch totals and σ under S with C-dedup on vs `PYAMPLICOL_SWITCH_C_DEDUP=0` | (i) axigluon, pure axial, real, width `ZERO`: expected **agree** (C-symmetric without absorptive parts). (ii) Z′ with chiral couplings and Γ > 0 (colour singlet, so the launch accepts it; the width is internal, which `_pure_qcd` does not see): expected **differ**. (iii) Z′ with an off-diagonal u–c coupling whose vector and axial parts have a relative phase (a CP phase that no field rephasing removes), width `ZERO`: expected **differ**. (iv) chiral axigluon with Γ > 0: refused at launch, so compare at the UMAMI level on 1e3 RAMBO points only. A difference beyond the R6 threshold in (ii)–(iv) is a confirmed hole in `_pure_qcd`; agreement is recorded as "no hole for that variant". | R6 replay; σ under S | P1 |
| H4 | SMEFTsim with 4-quark operators | E: `unsupported-contact-color-lowering`, with a clear MG7 message | — | P2 |
| H5 | SMEFTsim with cG, cHG, cuG_11 only | the union excludes u; systematics E (NP order) | OFF; MM | P2 |
| H6 | MSSM_SLHA2 `p p > j j j` | E (`majorana-fermion`) even for a QCD process; check the message | — | P2 |
| H7 | leptoquark `p p > lq lq~` | E (coloured scalar external leg) | — | P2 |

**I. Syntax and launch refusal suite (seconds each; candidates for CI)**

| ID | Input | Expected |
|---|---|---|
| I1 | decay chain, `p p > z > e+ e-`, `$ z`, `/ z`, `w+{0}`, explicit and squared orders, 1→n, `[amplicol]` with `[QCD]`, overlapping `add process` | E at `generate` |
| I2 | GPU device; `dummy_matrix_element`; gridpack `include_source`; `two_lines_resample` with `[custom_functions]` on a ≥ 4j output; `merge_subprocesses = true` with `lc_flavors = two_lines` or `two_lines_resample`; a ptlund cut that depends on flavour; `e+ e- > 6j` with S (3-line flavours, no switch file → E "regenerate") | E at launch |
| I2b | `color_accuracy = lc` with S; `e+ e- > 6j` with L | warning and fallback to `all`; L runs with the documented deficit |
| I3 | crossing on with unions off | crossing silently off; artifacts semantically identical to unions off |
| I4 | FSAMP sampler on with `two_lines_resample` | E (refused) |
| I5 | artifacts written before #543 (runtime_physics 1) loaded by B514; a B514-pre-size output and gridpack (no zstd pacbin members, old JSON layout) run by the B514 runtime | refused at load (#543); pre-size: runs with byte-identical events, or refused with a clear message, never silently wrong |

### 3.4 BSM test models (small copies of `sm`)

All new couplings are real unless stated, and carry coupling order `QCD = 1`
(so MG7's minimal orders keep them) unless stated. Masses in GeV.

| Model | Particle | Couplings | Mass and width |
|---|---|---|---|
| H0 | colour-singlet vector Z′ (pdg 9000001) | vector, g_V = 0.1, one coupling object shared by u, c, d, s, b, t | M = 2000, Γ = 20 (width parameter) |
| H1 | colour-singlet vector Z′ | vector u ū Z′ g_u = 0.2; u c̄ Z′ and c ū Z′ g_uc = 0.05; nothing for d, s, c c̄, b. H1b: the same couplings with a new order `ZP` whose hierarchy equals QCD's | M = 2000, Γ = 20 |
| H2 | colour-octet vector G′ (pdg 9000002), g G′ G′ vertices as for a massive gluon | H2a/H2b: vector, g_V = g_s, flavour-universal. H3(i): pure axial g_A = g_s. H3(iv): left-handed only, g_L = g_s | H2a: M = 3000, Γ/M = 5%. H2b: M = 20000, width `ZERO`, plus a variant with a width parameter set to 0. H3(i): M = 20000, `ZERO`. H3(iv): M = 4000, Γ/M = 5% |
| H3 Z′ | colour-singlet Z′ | (ii) left-handed only, universal, g_L = 0.2; (iii) u c̄ Z′ vector 0.1 and axial 0.1·i, c ū Z′ the hermitian conjugate (one off-diagonal phase alone could be rephased away) | (ii) M = 1000, Γ = 50. (iii) M = 1000, `ZERO` |

The QCD tag makes the systematics and α_s reweighting of these models
unphysical: do not use H rows for X6.

### 3.5 Common settings for reference comparisons

MG7↔MM↔MG5 comparisons only mean something with identical settings. Same-backend
on/off comparisons use the MG7 defaults (dynamic scale), so that the default
code path is tested.

| Item | Setting |
|---|---|
| PDF | `NNPDF40_lo_as_01180`, member 0, both beams; α_s from the PDF set; the same LHAPDF id in MG5 |
| Scale | fixed μR = μF: 91.188 for A, C, D, G; 173 (m_t) for B; 125 (m_H) for E. MG5: `fixed_ren_scale = fixed_fac_scale = True` with the same values |
| Jets | pT > 20, \|η\| < 5, ΔR(j,j) > 0.4 (MG5: `ptj`, `etaj`, `drjj`) |
| Leptons | pT > 10, \|η\| < 2.5, m_ll > 50 for same-flavour pairs (MG5: `ptl`, `etal`, `mmll`) |
| Photons | pT > 20, \|η\| < 2.5, ΔR(γ,j) > 0.4, no isolation beyond that |
| √s | 13 TeV unless the row says otherwise |
| Cards | the `sm` default restriction unless the row says otherwise; identical parameter card in all arms |
| Merging | MLM `xqcut = 20`, CKKW-L `ktdurham = 30`; MG5 `ickkw = 1`, `xqcut = 20` |
| MG5 σ | from the integration (survey/refine result), never from the unweighted sample: madevent truncates overweights at about 0.86% of the weight |

MG5 is used only where it adds independence: A1 3j, A5 1j, B1 1–2j, E1, and E2
as one more point, plus the pointwise checks (PW1). It is not used for C1
unless MM and B514 disagree.

### 3.6 Multiplicity and mode budget per check

- **Structural (S)** and **pointwise (PW)**: every catalogue row, at all
  listed multiplicities (PW1 to ≤ 6 legs except the A1 subset).
- **Replay** (R): every catalogue row with a ratio step. At 6–7j, replay and
  PW are the only correctness checks. 7j unions-off and helicity-summed arms
  are hours to tens of hours to generate: generate them at the pyamplicol
  level for a subset of flavour classes only (one 2-line, one 3-line, one
  4-line class with crossed members).
- **σ and distributions** (X1–X3): A1 2–6j, A2/A5/A7 ≤ 5 final partons, B1
  0–3j, C1/C2 1–4j, the rest at their lowest two multiplicities.
- **MM at 5j:** attempt only if the MM generation finishes in about 6 h on one
  node; otherwise skip and record.
- **Inert classes:** once S2 shows semantic identity, skip their on/off timing
  (T1 C1 cell, inert parts of G2); identical artifacts give identical
  throughput.
- **Throughput** (T): A1 4–7j; B1 2–3j; C1/C2 4–5j where the switch is active.
- **Generation end to end** (G): A1 6j and 7j; A2 7j; B1 3j; C1 5j.

## 4. Correctness campaign

### 4.0 Pass rules, sensitivity and sample sizes (apply to every statistical check)

**Equivalence, not just absence of a pull.** For each comparison, a tolerance δ
applies. Compute the ratio of the two arms with its 95% CI and the pull z.

| Verdict | Condition |
|---|---|
| **pass** | \|z\| ≤ 3 (or resolved borderline, below) **and** the 95% CI of the ratio lies within 1 ± δ |
| **fail** | \|z\| > 4; or the borderline rerun gives combined \|z\| > 3; or the CI lies entirely outside 1 ± δ |
| **inconclusive** | otherwise, in particular a CI wider than δ. Report what sample would settle it |

**Borderline rule.** For 3 < |z| ≤ 4: rerun with 2 new seeds at twice the
statistics; fail if the combined |z| > 3, else pass. Report every non-detection
as an upper limit ("|bias| < x% at 95% CL").

**Tolerances.**

| Comparison | P0 rows | P1/P2 rows |
|---|---|---|
| σ, same backend (on/off, `all` vs S, reweight vs unweight, …) | 0.3% | 0.5% |
| σ, MG7 vs MM | 0.5% (≤ 4j) | 1% (5j) |
| σ, MG7 vs MG5 / MAIN / CF | 1% | 1% |
| σ, merged, same backend | 1% | 1% |
| σ, merged vs MM | stat ⊕ 3% (as `test_pp_wpjj_mlm`, `test_pp_jjj_ckkwl`) | same |
| class share ≥ 0.2% of σ (relative) | 10% | 20% |

The known failure modes are larger than these (old mapping: 3L share −33% at
4j under MadNIS while σ agreed to 0.8σ; old MLM classes −7%).

**Sizing.** The 95% CI half-width is about 1.96 × the combined error, so the
combined relative error must be ≤ δ/2. For a share s: relative error ≈
1/√(N_eff · s) per arm. The 4j 3L share (s ≈ 0.365%) at δ = 10% needs N_eff ≈
2e5–4e5 per arm. Use class-resolved **weighted** sums (σ_c from Σw, Σw²) from
fixed-size survey samples, which is cheaper than unweighted events. Use
unweighted samples only for X4 and the shower-level X8.

**Seeds.** 5 seeds per arm for P0 rows and any borderline case, 2 otherwise.
**Error calibration** on a designated subset (A1 4j, B1 2j, C1 3j; VEGAS and
MadNIS) with 10 seeds per arm: if (empirical sd over seeds)/(rms quoted δ) >
1.5, use the empirical error s/√N for that class of runs everywhere and say so.

**Campaign pull distribution.** Over all pulls of one kind (≥ 10): |mean| <
0.5, sd in [0.7, 1.4], χ² p > 0.01.

### 4.1 Structural checks on every output (S, cheap, before any integration)

One script reads every output and compares it with the expectation for its
catalogue row. **The expectation is derived independently** from the UFO vertex
list and the orders, not from pyamplicol's logs or functions:
- which flavours are interchangeable at every vertex allowed by the orders;
- which legs are massless partons, and which crossed quarks are chiral-eligible;
- which s-channel resonances are possible, with the `ZERO`-vs-parameter rule
  of F2.

**Negative controls for the checker:** it must flag a hand-edited
`process-groups.json` with one extra crossed member, one with a member moved
into the wrong union, and the H0/H1 outputs re-labelled as if no refusal had
happened.

- **S1.** `SubProcesses/A*/{lc,full}/process-groups.json`:
  - schema 2 if and only if a member is crossed;
  - for every crossed member, all legs of member and template are massless
    quarks or gluons;
  - `crossing_momentum_signs` agree with the permutation and sides;
  - no s-channel resonance is possible within the generated orders.
- **S2.** Union and group counts against the expectation:
  - A1: the program counts above;
  - C/D/E1/G: 0 unions and 0 crossed, outputs on and off semantically
    identical (§3.2).
- **S3.** Capabilities in `full/artifact.json`:
  - `rusticol.recurrence-selector-only-fc.v1` on every FC process;
  - `rusticol.recurrence-pattern-resolved-companion.v1` on union templates;
  - `rusticol.recurrence-companion-crossing.v1` only where crossed.
- **S4.** `.rwd` sections:
  - `FTHS`/`STSG` only when a target is crossed;
  - `DPRV`/`DPRC`/`FDEN` all or none, and only for uncertified providers;
  - PROV flag 4 (certified) per provider;
  - companion kind per target: owner-sum, colour-kernel or 0.
- **S5.** Generation logs: the "Flavour-union crossing: N crossed, M refused"
  counts, union-drop warnings (with the reason), certification warnings (the
  text of the semantic drift), C-dedup applied or skipped per runtime.
- **S6.** Determinism: two generations of the same process are semantically
  identical. Check A1 4j, B1 2j and C1 2j.
- **S7.** Per crossed member: its resonance list, `phasespace_channels[]` (with
  `resonances`), partner channels and LHE resonance information equal those of
  the same member in the crossing-off output. A width enters each propagator
  only through p², so the helicity-summed ME of a wrongly crossed resonant
  member can still replay correctly; this check is what catches it.
- **S8.** LHE content, on every event of every MG7 sample in the campaign
  (counts reported separately for crossed members, union members and switched
  events):
  - each colour tag appears exactly twice; quarks carry only a colour,
    antiquarks only an anticolour (swapped for incoming); the decay products
    of a colour-singlet resonance form a colour singlet;
  - for pure-QCD rows, chirality along massless quark lines: all-outgoing, per
    flavour, n(q, +) = n(q̄, −) and n(q, −) = n(q̄, +) (helicity 9 = unknown is
    skipped);
  - IDUP is one of the member's flavour options; momentum conservation; on-shell
    masses;
  - 0 violations.

**Pass:** every engaged crossed member and union matches the rules; 0 crossed
members in negative-control classes; 0 S8 violations. Any unexplained deviation
is a failure, even if the numbers agree.

### 4.2 Pointwise references that share nothing with the LC→FC architecture (PW)

Every on/off test shares pass-1 LC, the hold and the ratio truncation; MM shares
madspace's PDF, cuts, scales, phase space and LHE writer. These checks do not.

| ID | Check | Rows | Pass |
|---|---|---|---|
| PW1 | FC helicity-summed ME per flavour against MG5 `output standalone`, at 1e3 points taken from real dumps, flavours as in the dump | every catalogue row up to 6 external legs; A1 5j on a sample of 20 flavours | ≤ 1e-10 relative, after applying the same averaging and identical-particle factors (record the convention). A constant factor over all points of a subprocess is a normalisation finding to explain, never to absorb |
| PW2 | LC partial amplitudes per colour ordering and helicity against Parke–Taylor (MHV, n gluons; q q̄ + gluons), from the per-helicity library or the pyamplicol evaluator | 4–9 partons | ≤ 1e-12 relative (≤ 1e-10 at 9). The only absolute check at 6–7j |
| PW3 | closed-form helicity-summed MEs: gg→gg, qq̄→q′q̄′, gg→tt̄, qq̄→tt̄, e+e−→qq̄g (ERT), qq̄→Zg, gg→H (HEFT) | A3, A4, B1, G1, C1, E2 | ≤ 1e-12 relative |
| PW4 | Lorentz and rotation invariance: boost and rotate replayed points, compare LC and FC helicity-summed values | A1 6j, 7j; B1 3j | ≤ 1e-11 relative |
| PW5 | Support: count (point, helicity, flavour, flow) cases with LC = 0 but FC ≠ 0. These are never sampled and bias σ | every class, including C1, E1, H rows | 0 cases (or a FC-weight fraction ≤ 1e-15) |

### 4.3 ME replay on identical points (R)

For each pair, dump UMAMI calls from the reference arm on a real run (LC
pass-1 calls and reweight calls), replay them on the other arm, and compare
outputs per member key. Minimum sizes: ≥ 2e4 ratio points and ≥ 1e5 LC calls
at 4j/5j (a 99.9% quantile needs ≥ 2e4 points; the PR's 3400 at 4j leave about
3 in the tail), ≥ 3e3 at 6j, ≥ 1e3 at 7j.

| ID | Pair | Rows | Threshold |
|---|---|---|---|
| R1 | unions off vs on | A1 3–7j (7j on the §3.6 subset), A2, A4, A5, A7, B1, E2, H0, H1a | ME and ratio ≤ 1e-11 relative to max_h (or the O2 rule) |
| R2 | crossing off vs on (LC) | A1 3–7j, A2, A4, H0, H1a, H2b | LC ≤ 1e-10 relative to max_h; ratio ≤ 1e-11 |
| R3 | FC crossing off vs on | A1 3–6j (plain and MLM), A4 | 99.9% quantile ≤ 1e-12 or the O2 rule; max ≤ 1e-11 |
| R4 | `UMAMI_REWEIGHT_LC_FROM_FC=0` vs on | every row with a ratio step, at least one per class, and by name: E1 `u u > u u h` (colour-suppressed singlet-exchange interference), D1 (two singlet blocks on one line), G1 (no PDFs), C1 2j/4j | LC ≤ 2.3e-12 of max_h; weight-level Σ_h LC_h Δr_h / Σ_h LC_h r_h ≤ 1e-11; FC and switched rows bitwise |
| R4b | LC-from-FC negative controls: (i) forced drift at the pyamplicol level (a different restriction or parameter between the `lc` and `full` artifacts); (ii) MG7 with selector-only off | A1 4j | (i) not certified, `lc_all_flows` used, σ equal to the certified run within δ; (ii) record certification and fallback |
| R5 | selector-only off vs on | A1 4j/5j, B1 2j, C1 3j | ratio ≤ 1e-11; FC bitwise for uniform-helicity batches |
| R6 | switch, relabelled vs direct; C-dedup on vs `=0` | A1 4–7j, B1 2–3j, B2, A7, H0, H3 | switch totals 99% ≤ 1e-12, max ≤ 1e-9; switched flavour, colour and helicity 100% identical (H3: §3.3 expectations) |
| R7 | B514-pre-size vs B514 (format changes) | A1 4j/6j, B1 2j, C1 3j | **bitwise** for LC, FC, ratio and switch |
| R8 | MAIN vs B514, uncrossed and without unions | A1 4j, C1 3j | LC ≤ 2e-11 relative to max_h (the PR measured ≤ 1.6e-11, from the #543 four-gluon kernel order); report the median |
| R9 | **colour and diagram choice.** At each of ≥ 1e3 replayed points, redraw the colour random number 1e3 times; map the selected flow to a canonical colour-connection graph (the set of colour-adjacent parton pairs in LHE convention), and compare frequencies between arms with χ². Crossed and union members order their flows differently, so equal indices are not expected. Same for the diagram index (mapped to its canonical propagator set) and `DIAGRAM_AMP2`, which drive channel weights, resonance writing and the MLM history | unions on/off and crossing on/off at A1 3–5j, A4, B1 1j, C1 2j; under S for switched events at A1 4j | χ² p > 0.01 per row; `DIAGRAM_AMP2` per canonical diagram ≤ 1e-10 relative |

**Report per pair and output:**
- fraction bitwise-equal;
- median, 99.9% quantile and max of |Δ|/max_h;
- zero/non-zero pattern identity;
- count of `UMAMI_ERROR` and invalid step values. This must be 0. Watch for an
  inf ratio at structural-zero helicities under R4.

**Per-helicity values** (patched library): bin |Δ| by LC_h/max_h (≥ 1e-6,
1e-9…1e-6, 1e-12…1e-9, < 1e-12). Structural-zero helicities must be 0 in both
arms, or ≤ 1e-15 max_h in both.

### 4.4 Identical-path pairs (X0)

These pairs must give the same events for the same seed. The PR showed that
VEGAS grid training amplifies ME rounding (launch momenta differed by up to
6.6e-12) and that events are byte-identical with VEGAS off. So run each pair
twice: with the default VEGAS (events identical up to rounding), and with
`[vegas] enable = false` for byte identity.

| ID | Pair | Expected |
|---|---|---|
| X0a | unions off vs on (crossing off, unmerged, VEGAS) | identical events; σ ≤ 1e-11 |
| X0b | selector-only on vs off (crossing on in both; this also compares crossed selector-only FC against uncrossed summed FC) | identical except near-threshold flips (below); σ ≤ 1e-11 |
| X0c | LC-from-FC on vs off (runtime env, one output; pass 1 unchanged) | identical except near-threshold flips; σ ≤ 1e-11 |
| X0d | B514-pre-size vs B514 | **byte-identical LHE** including colour lines, apart from banner timestamps and paths; σ bitwise. This directly tests the colour table stored once and the gridpack pruning (a missing `compiled-model.json` gives silently wrong colour flows) |

**Near-threshold rule.** Events may differ only where |w/w_max − 1| < 1e-9 in
either arm (pass-1 or pass-2 unweighting). Count those events and report them;
any other difference fails. Compare events one by one: IDUP, canonical colour
connection, momenta, weights.

Not in X0, because they are statistical by design: LC crossing on/off (another
helicity and colour-flow order; compare via R9 and X1–X3), MLM runs, MadNIS
runs. FC crossing alone is not toggleable through MG7; it is covered by R3 and
X0b.

### 4.5 Total cross section (X1)

| ID | Comparison | Rows |
|---|---|---|
| X1a | **PR item:** pp>4j, 100k events, unions and crossing on, against ≥ 3 off seeds (VEGAS and MadNIS) | A1 4j |
| X1b | B514 defaults vs all four flags off | A1 2–6j, A2, A5, A7, B1, C1, C2, E2 |
| X1c | B514 vs MM (vs MG5 where §3.5 lists it); B514 vs MAIN at 5j and 6j (V), because OFF shares the other #514 code | every row with MM; A1 5–6j for MAIN |
| X1d | `lc_flavors`: `all` vs `two_lines_resample` (must agree); `two_lines` (documented deficit, report only) | A1 4–5j (3j as null control), B1 2–3j, C1/C2/C3 4j (5j where affordable) |
| X1e | B514 vs CF integrated independently (closed-form ME, same PDF, scale and cuts): gg→gg (or the full pp→jj closed form), e+e−→qq̄, gg→H (HEFT), e+e−→tt̄. Where no closed form exists, the reference is MM or MG5 and is labelled so | A3/A1 2j, G1 2j, E2 0j, G2 |
| X1f | `color_accuracy = lc`: unions on/off and crossing on/off. Here the LC events are the final events, so R9 and S8 matter most | A1 3–5j, C1 2j |
| X1g | `mode = reweight` vs `unweight`; no event with a zero or inf ratio | A1 4j, B1 2j |
| X1h | `merge_subprocesses = true` vs default, V and N | A1 4j/5j |
| X1i | `[custom_functions]` with a flavour-dependent bias (weight ×2 for events with a c quark), unions and crossing on vs OFF, `lc_flavors = all`. The functions must see the member's flavour | A1 3j (X0-type identity for unions, statistical for crossing) |

### 4.6 Shares per class and per flavour (X2)

**Classes:**
- quark-line class (0L…4L), and within 3L: all lines distinct, two identical
  flavours, three identical; with the initial-flavour pair;
- initial state (gg, qg, qq̄, qq);
- **exact ordered LHE pdg tuple** (incoming pair, ordered) × (outgoing flavour
  multiset);
- subprocess; UMAMI target.

**Shares:** s_c = σ_c/σ, with errors from per-class Σw and Σw².
**Tests:** per-class tolerance from §4.0 for classes ≥ 0.2%; χ² over classes
with ≥ 25 expected events, accounting for the multinomial correlation; no
single class at |z| > 4.

Why: replay compares ME values per member and cannot see what is applied
outside UMAMI: the flavour `factor`/`weights` in `subprocesses.json`, identical-
particle symmetry factors, and which PDF is attached to a union or crossed
member. A union that writes the template's flavour leaves σ and every
flavour-blind distribution unchanged.

| ID | Comparison | Rows |
|---|---|---|
| X2a | MadNIS / VEGAS / MM triangle per line class | A1 4j–6j (MM ≤ 5j) |
| X2b | exact pdg tuple, vs OFF and MM | A1 3j/4j, A2 3j, A4, A5, A7, B1 1j; C1, C2, C3, D1–D4, E1, H1a (per partonic channel) |
| X2c | 3L share and sub-shares, `all` vs `two_lines_resample` | A1 4j/5j, B1 2j/3j, C1/C2 4j |

X2b on EW rows is how the WWjj recycling bug was found (×4 on charged-current
flavours only).

### 4.7 Distributions (X3)

**Observables:**
- **Multijet:** pT and η of j1…jn, HT, ŝ, y_boost (also per initial-flavour
  class uu, uū, ug, cg, ss̄, …, which is PDF-sensitive), m_jj (all pairs, min,
  max), ΔR_min, N_jets after cuts; y and pT of outgoing u vs ū vs g; A2: the
  b-initiated share and the b-jet y.
- **V:** m_ll or m_T, pT(V), Collins–Soper angular moments A0–A4, A_FB(m_ll)
  (different for uū and dd̄, so a wrong switched quark flavour at fixed lepton
  kinematics shows up), the W lepton charge asymmetry.
- **tt̄/H:** pT(t), m_tt̄, y_tt̄, pT(H), Δη_jj, m_jj near m_W/m_Z for VV+jj and
  E1. No top decay angles: tops are stable, and MadSpin computes its own ME.
- **MLM/CKKW-L:** the DJR distributions.

**Tests:**
- merge tail bins to ≥ 20 expected events;
- two-sample χ²/ndf with weighted-histogram errors;
- per observable, p > 0.01 after Bonferroni over that process's observables;
- pooled p-values uniform (KS p > 0.01);
- max |bin pull| ≤ 4.

**Arms:** as X1b–X1h, from weighted survey samples (§4.0). For unweighted
samples, use N_eff = (Σw)²/Σw².

### 4.8 VEGAS hold and unweighting (X4)

- **X4a.** VEGAS-mode unweighted samples (≥ 1e5 events) at A1 4j/5j and C1 3j.
  Compare per-channel event shares and the X3 observables against
  weighted-sample histograms of the same run and against MadNIS. This tests the
  hold's keep/drop rule for bias.
- **X4b.** Overweight budget, full-weight definition per pass and channel:
  Σ_{w>max} w ≤ 1e-3 · N_target · max on the final sample. Also report the
  excess fraction Σ(w − max)/Σw, ESS/N, and max w/⟨w⟩. **Report only**, not a
  gate, unless B514 is worse than MAIN by > 2σ (madevent non-gridpack itself is
  at 0.86% against this budget). No offline "drop 1e-3 of the weight" rules.
- **X4c.** Pass-1 and pass-2 efficiencies ε₁ and ε₂ from `mode = reweight` runs
  at A1 4–6j and B1 3j.

### 4.9 Merging (X5)

For MLM (xqcut 20) and CKKW-L (ktdurham 30):

- **X5a.** σ against MM at stat ⊕ 3%: A1 2–5j, C1/C2 0–4j (`test_pp_wpjj_mlm`
  pattern).
- **X5b.** Same backend, within δ = 1%: crossing on vs off, LC-from-FC on vs
  off, unions on vs off.
- **X5c.** DJR distributions (X3). With `clustering_history = all_diagrams`
  and resonances, no event may carry drawn diagram −1 (fix `533c07d5c8`).
- **X5d.** MLM and CKKW-L with S and with L run and give the X1d results (A1
  4j/5j, C1 4j). `merge_subprocesses = true` with S or L → E (I2).

### 4.10 Systematics (X6)

Scale and PDF weights depend on the event flavour, and under S on the switched
flavour. Rows: A1 3j, B1 1j, C1 2j, E2 0–1j.

- **X6a.** Unions on/off (X0a pair): every systematics weight identical to
  1e-11.
- **X6b.** Crossing on/off and `all` vs S (A1 4j for S): σ_var/σ_central per
  variation within δ.
- **X6c.** Against MM for 3 scale and 3 PDF variations: σ_var/σ_central within
  δ. **E2 decision run:** per backend, systematics-reweighted σ at 2μ0 and
  0.5μ0 against direct fixed-scale runs at 2μ0 and 0.5μ0 (μ0 = m_H). Also the
  ratio of the direct runs amplicol/MM, which shows whether a runtime
  `UMAMI_IN_G_STRONG` update reaches GH. The backend whose reweighted σ matches
  its direct runs has the right α_s power.
- **X6d.** Per-event closure: the μR weight equals (α_s(μ′)/α_s(μ))^p with p
  the α_s power of the event's flavour; the PDF weight equals
  f′(x1)f′(x2)/f(x1)f(x2) at the LHE IDUP and x values (pdf1 = pdf2; with
  different sets MG7 drops the PDF variations). Under S, the switched flavour
  must be the one used.

### 4.11 Asymmetric beams and orientation (X7)

pyamplicol keeps one process per unordered initial state (`mirrored`,
`export_amplicol.py:411`), madspace covers the swapped copy with a per-event
mirror choice, and crossing also moves legs between initial and final state.
With symmetric pp a wrong orientation leaves σ and every symmetric distribution
unchanged, and the LHE beam ids do not tell p from p̄ either
(`madgraph_process.py:2919`).

- Rows: A1 3j/4j and A4 (P0); B1 1j and C2 2j (P1).
- Settings: `ebeam1 = 6500`, `ebeam2 = 4000` **and** `pdf1 = NNPDF40_lo_as_01180`,
  `pdf2` = a CT18 LO set.
- Arms: crossing and unions on vs OFF vs MM.
- Observables: signed y(j1), y(V), y_boost, and shares per **ordered** initial
  state (u g vs g u) as in X2b.
- Pass: §4.0 rules.

### 4.12 Colour flow at shower level (X8)

A wrong colour connection leaves σ, ME replay and every parton-level histogram
unchanged; R9 and S8 test it at parton level, this tests its consequence.

- Shower with Pythia 8 (`env -u PYTHIA8DATA`), MPI and colour reconnection
  off. ≥ 1e5 events per arm.
- Observables: charged multiplicity and ΣpT in the rapidity gap between the two
  leading jets; jet pull angle of the leading dijet (b-jet pull for B1); the
  CMS three-jet colour-coherence angle β; leading-jet widths.
- Rows: A1 3j/4j crossing on/off, unions on/off, S vs `all` at 4j (P1); A5 1j,
  B1 1j, C1 2j, H1a m_jj peak (P2).
- Gate: ON vs OFF (§4.0 distribution rules). MM is a cross-check only: its
  JAMP-based flow choice is not the LC |A_σ|² rule, so O(1/N²) differences are
  expected.

### 4.13 Launch parameter changes vs generation-time gates (X9, P1)

Unions, crossing and C-dedup are decided at generation. Generate with the
defaults, then change at launch a parameter that enters a gate:
- WT → 0 on the card for B1 (C-dedup must stay off: conservative, correct);
- MB in A5 (and `ymb`);
- the H0/H1 Z′ couplings (equal → unequal across flavours, where the UFO has
  separate parameters per flavour);
- a CKM entry in C3.

Determine whether each gate uses parameter names or values. Pass: either
refused at launch with a clear message, or σ equal (within δ) to an output
regenerated with the new card. Gridpacks, cluster mode and parameter scans hit
this directly.

### 4.14 Detection power of the pipelines (V)

Inject known defects offline once and record the detection significance in the
report. A pipeline that misses its defect does not count as evidence.

| ID | Injected defect | Must be caught by |
|---|---|---|
| V1 | LHE with 10% of c↔u IDUP swapped | X2b |
| V2 | crossed members' colour connections permuted in the LHE | S8, R9-style statistics, X8 |
| V3 | resonance records dropped | S7, X3 |
| V4 | a dump with one member scaled by 1 + 1e-3 | R1/R2 |
| V5 | one helicity's value scaled by 1 + 1e-9 (§1.4 self-test) | replay |
| V6 | hand-edited `process-groups.json` (§4.1 negative controls) | S1/S2 |

### 4.15 Deployment modes (D)

**Common pass criteria for every mode:**
- σ agrees with the in-process run (§4.0, same-backend δ);
- S8 passes on the events; resonances are written (`assert_resonances`);
- run time is recorded.

| ID | Mode | Rows | Specific checks |
|---|---|---|---|
| D1 | Gridpack, `include_source = False`, `run_mode` regular / minimal / fix_max_weight | A1 4j–6j, B1 2j, C1 3j, H0; a MadNIS-trained gridpack (A1 4j/5j N); S and MLM together (A1 4j) | Run on a node other than the build node, from local scratch and from the shared FS (hard links, if any are used). Each `lc_flavors` mode (`flavor_switch_*.json` copied only for S), `color_accuracy = lc`. Pruned contents: no `lc/API`, `full/API`, `config/`, schedule index or `parameters.json`; `compiled-model.json` and `artifact.json` present; colour flows checked against the full output (X0d-style) |
| D2 | MLM gridpack | A1 4j/5j, C1 2j | The size-audit bug: `SubProcesses/amplicol_clustering.json` and `A*/process.json` were missing. After the fix the gridpack runs and reproduces σ and the DJRs |
| D3 | Cluster mode: `[cluster] enable`, `mode = full / gridpack_only`, `fix_max_weight` on/off, `subprocesses_per_job`, `events_per_job`; with S and with MLM | A1 5j, C1 3j, A1 4j S, A1 4j M | Merged σ against a single-node run; event and statistics combination (`count_*` sums); first-use cost per job |
| D4 | Reproducibility | A1 4j VEGAS, A1 4j gridpack | Same seed gives byte-identical LHE, including thread-pool shrink. Gap: `test_mg7_reproducibility` has no amplicol case; propose one |
| D5 | SIMD modes, `madspace_cpu_mode` per supported mode | A1 4j | `test_mg7_simd_consistency` pattern |
| D6 | GPU | — | amplicol refuses a GPU device at launch (I2): confirm the message only |
| D7 | Acceptance suites at production statistics | — | `tests/test_manager.py test_mg7_amplicol -pA -t0` with `MG7_AMPLICOL_EVENTS=10000` (**PR item, P0**), `test_export_amplicol`, `test_mg7_cluster_mode`, `test_mg7_mlm_multijet`, `test_mg7_reproducibility`, `test_mg7_simd_consistency`, `test_mg7_gridpack_madspin`, `test_mg7_custom_functions`, `test_check_xsec_processes_mg7`; pyamplicol unit and integration suites; madspace. **Allowed known failures only:** the 1 rusticol-core lib failure, the `on-the-fly-test-support` cargo feature (does not compile) and its 8 failing construction tests. Anything else fails |
| D8 | madtrex reading the new `subprocesses.json` colour table (top-level array kept for it) | A1 3j | If madtrex is installed: reads it and gives the same result as on B514-pre-size. Otherwise record as untested |

## 5. Performance campaign

### 5.1 Generation: time, memory and size (G)

Cold and warm (`MG7_AMPLICOL_MODEL_CACHE`), with 4 generation workers; 1
worker only up to 6j.

| ID | What | Rows | Report and pass |
|---|---|---|---|
| G1 | **pp>6j and pp>7j end to end** (PR next-PR item 2). At 7j: one cold run and one warm run, 4 workers | A1 6j, 7j; A2 7j | Wall, CPU and peak RSS per stage: model compile, LC, FC (concurrent), reweight provider with the switch catalogue, `make`, `lc_all_flows` if it occurs. Reference values: 7j LC peak 6.2 GiB with 4 workers, FC 1.4–1.5 GiB, provider 1.85 GiB; 6j about 43 s for the no-tree check. **Pass:** completes on one node. Relabelling stays under the 16384 cap (F7). |
| G2 | Generation for other classes | B1 3j, C1 4–5j, E2 3j, H0 | Same columns. Where S2 shows inert artifacts, report one arm only |
| G3 | Generation B514 vs MAIN, ≥ 3 repeats per arm | A1 4–6j | Ratio per stage, mean ± se |
| G4 | Size per output category (`du`) | A1 4–7j, B1 3j, C1 4j | B514-pre-size vs B514. Audit baseline: 6j dir 437 MB; targets about 260 MB after the quick wins and 120–140 MB with the format changes; 7j 0.8–1.1 GB. `.rwd` at 7j (estimated 150–200 MB, PR next-PR item 3). |
| G5 | Gridpack size and timings | A1 4–7j | Archive size, unpacked size, write time, unpack time on local scratch and on the shared FS, and the **cold start per job** (unpack + first event) at the default `events_per_job`. Baseline: 4j 66.9 MB tar.gz / 172 MB unpacked. EL8 tar has no `--zstd`; check the unpack path if the archive format changes. |
| G6 | Linux-only | A1 6j | Relocation size of provider pointers in the lc `.so` (estimated +4.7 MB per `.so` without DT_RELR); `.so` sizes after strip |

### 5.2 Launch run time: weighted-throughput A/B (T)

**Method A: fixed-size weighted run through MG7.**
- Build `MadgraphProcess` from the output's run card and time only
  `EventGenerator.survey()`.
- Set `survey_min_iters = survey_max_iters = K` and fixed `[vegas]
  start_batch_size` / `max_batch_size`.
- Turn off MadNIS, systematics and plots. Pin the PDF and the thread pools.
  The dump shim is off.
- The last iteration's pass-1-unweighted events go through the ratio step.
- Cells: keep the laptop sizes for comparability — 4j 4 × 400k/400k, 5j 3 ×
  150k/20k, 6j 2 × 50k/2k (start > max, so the ratio subset stays small) — and
  add one larger 6j cell (2 × 200k/8k) and 7j once G1 passes.

**Pairing.**
- Interleave arms ABAB…, ≥ 5 pairs per cell, seeds 101–105.
- Verify per pair that `samples`, `rw_points` and `lc_points` are identical.
- At least one A/A twin per cell sets the noise floor.
- Exclusive nodes of the same type, ideally the same node for both arms.

**Components per sample, from UMAMI traces:**
- pass-1 LC CPU;
- ratio step: FC side, LC side, `switch_totals`;
- non-ME remainder (phase space, PDF, cuts, MLM clustering, VEGAS hold);
- peak RSS.

**Reporting.**
- Mean ± se of the **pair ratios**, not the ratio of medians.
- CPU per weighted sample at 1 thread, 4 threads and **N threads = the
  production thread count of the node type** (all cores of one node unless the
  production setup differs); wall time per weighted sample.
- **Steady state vs cold.** Report the steady-state cost per point (Method B,
  warm passes) and the cold cost per instance (loads plus first use per
  thread) separately. Then evaluate steady × points + cold × threads × jobs at
  the cluster mode's `events_per_job` (default 100000).
- Section timers that are static globals are valid single-threaded only. Use
  thread CPU from JSON traces when multi-threaded.

**Method B: library replay timing.**
- Replay dumped calls on the A and B libraries, one handle per thread.
- 3 rounds with arms alternating, 3 warm and 5 timed passes. Report the minimum
  over rounds and the median.
- At 6j–7j `switch_totals` costs about 1.3 s per point: use fewer passes, but
  always at least one warm pass.
- Keep the real call structure (points per call matters: 6j 4.3 s at 1 point
  per call vs 1.6 s at 16) and record its histogram.

| ID | A/B | Cells |
|---|---|---|
| T1 | unions off vs on | A1 4–6j; B1 3j |
| T2 | crossing off vs on (LC and FC) | A1 4–7j, plain and MLM, `all` and S |
| T3 | selector-only off vs on | A1 4–6j, B1 3j, C1 4j |
| T4 | LC-from-FC off vs on | A1 4–7j (with and without S), B1 3j, C1 4j; plus the kind-2 (DDM gluon template) per-class cost at 5–7j with `RUSTICOL_BATCH_STATS` |
| T5 | C-dedup off vs on | A1 4–6j under S |
| T5b | relabelling (F7): `switch_totals` cost at 6j/7j against the per-side-key path if it can be forced; otherwise state why there is no off arm | A1 6j, 7j under S |
| T6 | size work: B514-pre-size vs B514, especially zstd pacbin and the loop-SDK and Symbolica unlinking | A1 4j, 6j, 7j; B1 3j. **Symbolica unlinking needs this A/B before it becomes the default (hard gate).** Also the process load time per runtime (6j lc load 240 ms before the change) |
| T7 | MAIN vs B514 defaults | A1 4–6j, B1 2–3j, C1 4j. Accepted: the #543 four-gluon kernel costs LC 1.5–2% per point (about +0.5% per launch at 4j) |
| T8 | **PR item:** re-time the sub-1% cells (4j switch t4, 5j t4, ratio step on/off 1.007) | idle exclusive node |
| T9 | Thread scaling 1/4/16/N | A1 6j, 7j; throughput per core (the lc and ratio rayon pools may contend) |
| T10 | Launch peak RSS at 1/4/N threads (including the F13 compact block and the S `event_flavors` rebuild), MadNIS training peak, the pdf_prior (batch, F) intermediate at `cpu_batch_size` 1000 | A1 4–7j |
| T11 | MLM clustering cost, `all` vs S | A1 4j/5j M |
| T12 | VEGAS hold: its share of the non-ME time | A1 4j/5j, C1 3j |

**Gate for keeping a default on (per feature, F1–F5 and F12).** Every
component on/off ratio ≤ 1 + max(2 × A/A spread, 2 se) at 4j, 5j and 6j, at
1 and N threads, with and without MLM. The total CPU per weighted sample shows
no resolved regression > 1%. A resolved regression blocks the default and goes
into the report as a recommendation to flip it.

## 6. Sampling studies (decisions deferred to these runs)

These change the efficiency, so the metric is time per final event:

T = c₁/(ε₁ε₂) + c₂/ε₂

- c₁: CPU per pass-1 sample, including network or sampler cost;
- c₂: ratio cost per point;
- ε₁: pass-1 efficiency on fixed-size samples from the trained sampler;
- ε₂: pass-2 efficiency, from `mode = reweight`.

**Reporting rules:**
- Report training CPU separately, and compute-match the arms (same
  `train_batches` and ME calls), or report efficiency against training CPU.
- Use ≥ 5 seeds per arm at 4j/5j and ≥ 3 at 6j. Report geometric means with
  bootstrap 68% intervals.
- Claim a gain only if a one-sided permutation test over seed labels gives
  p < 0.05 **and** the interval excludes 1.
- Count subprocess collapses (efficiency < 0.25 × the seed median) separately.
- Record every MadNIS hyperparameter (`train_batches`, `flavor_levels`,
  `flavor_prior_floor` 0.05, `flavor_logit_bound` 2.5, grad clip) in every row.

### 6.1 Physics-aware flavour sampler (FSAMP, option default off)

The local runs on the branch are short; the default decision is made here and
handed back to the user.

| ID | Check | Pass / decision |
|---|---|---|
| FS1 | Density equivalence: with zero-init and floors off, the sequence density equals the `DiscreteFlavorLevels` inverse on the same stored samples | ≤ 1e-12 (correctness, must pass) |
| FS2 | σ and line-class shares on vs off: A1 3–6j, B1 2j (massive t), C1/C2 2–3j (resonance charges) | §4.0 rules on σ and X2 shares; no class with zero samples (support holes) |
| FS3 | Refusals and guards: I4 (`two_lines_resample`); merged-subprocess rings; zero-luminosity or negative-PDF flavours route to index 0 with det 1; ordered initial pairs in both orientations (also with X7 asymmetric beams) | refused or guarded as designed; no NaN loss over all FS runs |
| FS4 | Stage-4 A/B at 4j/5j, compute-matched. Arms: static π; `flavor_levels` h = 64; `flavor_levels` default; sequence sampler. Ablations: features off, pointers frozen, ε1 = 0, no tempering | 4j: no regression beyond the seed spread. 5j: weighted throughput ≥ ×1.05 and the 3L overweight share down |
| FS5 | Long trainings: `train_batches` 1000 / 4000 / 10000+ | Efficiency curve against training CPU per arm (training dominated at 4j) |
| FS6 | Hyperparameter scans: ε0/ε1 floors, tempering share (0.3 baseline), feature width d, logit bound, grad clip (0.003 vs 0.03, never benchmarked at scale); watch for loss spikes under tempering | Best setting per multiplicity, and whether one setting works for 4–6j |
| FS7 | Stage 5 at 6j (and 7j once G1 passes): peak memory, training step time, per-class efficiency, throughput | Throughput gain; step time ≤ +10%; peak memory within the per-job memory of the production node type (report it against the 6.2 GiB 7j LC generation peak); the (batch, F) memory blocker gone |
| FS8 | D-duplicate question: is the LC ME independent of tag order for identical connections? Evaluate every D group at a few points (A1 4–6j) | Equal → folding (F −20/24/39% at 4j/5j/6j) is exact; otherwise a learned R step |
| FS9 | Per-line-class overweight share and the measured flavour-only ceiling q*(f\|p) ∝ F(p, f) | Fraction of the ceiling captured per class |

Local short-budget findings to start from (scratchpad check, 4j/5j, 1000 batches, 2–3 seeds; indications only):
- Pass-1 efficiency medians inside the seed spread (4j 0.0121 vs levels 0.0129; 5j 0.0019/0.0035 vs 0.0027/0.0035). At matched training time (4j, one seed) the sequence lost (0.0089 vs 0.0196); at 2000 batches 0.0210 vs 0.0271.
- 4j: the default floors/tempering over-sample 3L (2.1–2.5% of samples vs 0.8–0.9% for levels, 0.35% of σ); `floor_class = 0, train_temper = 0` and `features = latent` bring it to 1.5–1.7% and did better at that seed. FS6 must start from this.
- 5j: the sequence pushes 3L out of the weight tail (3L in top-1000 weights 32–35 vs 45–51; Wmax_3L/Wmax 0.68–0.72 vs 0.79–1.00), but the total does not improve yet because other classes are under-trained. FS5 should show whether this pays once trained.
- Cost: training +18–25% wall at 4j/5j (latent features: same as levels); sampler-only 1.6–1.7× slower than levels at 4 threads (450–750 small instructions vs ~60), 2.2× faster single-thread at 6j; tables 0.5/1.6/10 MB per subprocess at 4j/5j/6j before the state dedup (6eb795dedd), stored flavour data ~600 B/event vs 3/8/48 KB. Profile thread scaling and 7j table size in FS7.
- σ agreement: totals within 0.35%; the 3L class shifted +8.5% (4j) and −10.2% (5j), pulls < 2 with opposite signs. FS2 needs a high-statistics 3L-class σ check.


**Recommendation in the report:** keep off / make default / iterate, with the
gate table filled.

### 6.2 First-peel mapping, multi-seed (#642, merged)

Evidence so far: 6j is a single seed per arm; 5j is ×1.75 at p = 0.07; VEGAS 5j
is 1 seed vs 1.

- **FP1.** B514 vs B514-no642 (a single revert, not "MAIN before #642", which
  differs in much more), ≥ 5 seeds per arm at 4j/5j/6j, MadNIS and VEGAS, plus
  MLM at 4j. Report final events per CPU-s, training CPU, efficiency on
  fixed-size samples, and collapse incidence per arm.
- **FP2.** 3L share, MadNIS vs VEGAS vs MM, at 5j and 6j (X2a).
- **FP3.** σ for massive and resonant processes under the new mapping: B1
  2–3j, C1/C2 2–4j (no forward/inverse failures in MadNIS training).
- **FP4** (P2). `color_ordered_mass_invariant_power` 0.5 vs 0.25 vs 0.75 at 5j,
  run in the launch, not offline.

### 6.3 Learned FC/LC ratio r̂ (optional, P2: the deciding run only)

- **LR1.** A1 6j, `mode = reweight`, default pass-1 truncation, step weight
  files on, about 1e5 events. In the same run, dump about 1e6 weighted pass-1
  samples with momenta, flavour and post-MLM helicity (needs the dump tap).
- **Per channel, report:**
  - pure-R ε₂;
  - max(w·r)/(max(w)·E[r]), the headroom that a perfect r̂ removes;
  - after fitting r̂ on half the data, held-out ε₂′ and max(w·r̂)/max(w).
- **Gate:** held-out ε₂′ ≥ 1.1 × pure-R ε₂ and max(w·r̂)/max(w) ≤ 1.02. Select
  models only on held-out ε₂ under the madspace truncation rule, never on σ.
- **In the same run:** ε₂ at first-pass freeze 1e4 vs 1e5 (a free lever: one
  run had 0.888 → 0.848). There is no MLM ratio data yet; add A1 5j MLM if
  cheap.

### 6.4 fix_max_weight (P2)

- Per-channel maxima meet the budget on held-out events (fit on half, apply to
  the other half).
- Report the cost of finding them.
- Flag channels with efficiency < 1e-4. eejj had channels at about 2e-5 that
  would take days, so a cost cap is needed.
- Rows: A1 4j/5j, C1 3j.

## 7. Open items from PR #514 to close

| ID | Item | Where in this plan | Prio |
|---|---|---|---|
| O1 | pp>4j, 100k events, unions and crossing on, against several off seeds | X1a, X2, X3 | P0 |
| O2 | G2 threshold at 4j (7 checks up to 2.5e-12) and FC crossing 99.9% quantile at 4j (1.39e-12 vs 1e-12). Measure on ≥ 2e4 ratio points (A4, A1 4j/5j); decide between a per-point threshold scaled by the conditioning (for example 1e-11 when max_h/Σ_h > 1e3) and reordering the union sum | R1, R3 | P0 |
| O3 | pp>5j replay and switch | R1–R6 at 5j | P0 |
| O4 | tt̄jj switch | R6, X1d, X2c on B1 | P0 |
| O5 | full `test_mg7_amplicol` at 10000 events | D7 | P0 |
| O6 | re-time the sub-1% cells on an idle node | T8 | P0 |
| O7 | pp>6j and pp>7j generation end to end; `.rwd` size at 7j | G1, G4 | P1 |
| O8 | Size work verified: byte-identical events, gridpack modes, MLM gridpack bug, old outputs, the `event_flavors` rebuild under S (0.48 s and about 400 MB at 6j before the fix; confirm it is gone with T10), Symbolica unlinking A/B | R7, X0d, I5, D1, D2, T6, G4–G6 | P1 |
| O9 | Known issues, status only (do not rediscover): VEGAS stall after 6–7 iterations; switch skips other momentum arrangements (≈2× at tt̄jj); QED=2 all-parton bug (F-2); lepton-collider MadNIS crash (G1); `g q > a q` MadNIS instability (C5); W+j MadNIS tip collapse (C2); WWV double counting (D0) | report §9.2 item 9 | P2 |
| O10 | Suspicions from the plan's code read: the HEFT α_s power (E2, decided by X6c); C-dedup with chiral couplings and internal widths or complex couplings (H3); the `ZP`-order `qcd_power` (H1b); LC-from-FC certification for EW classes (C1, R4) | E2, X6c, H1b, H3, R4 | P1 |
| O11 | #615 fallback exercised at least once per process class where certification fails (`lc_all_flows` generated and used; σ equal to forcing it on a certified process) | S4, R4, R4b | P1 |
| O12 | Export schema 3 parity (interpreter vs runtime bitwise, pp4j crossed). Sign-off with pacrunner is out of scope | one test run | P2 |

## 8. Order of work

Not a schedule, only the dependencies.

1. §1.4 prerequisites: tools with their self-tests, models, the V injections
   for the checkers. Then S checks on every output and the I suite (cheap).
2. PW, R and X0. A failure here stops the statistical campaign for that
   feature.
3. σ, shares, distributions, systematics, beams, colour, launch changes
   (X1–X9), deployment (D1–D8).
4. Throughput (T) and generation (G); 7j launch only after G1.
5. Sampling studies (§6). These need the throughput harness and trained
   baselines from step 4.

Report failures as soon as they are confirmed (an issue, or a comment on #514).
Do not wait for the final report.

## 9. Deliverables

### 9.1 Final report

- **File:** `dev/notes/amplicol-cluster-validation.md`, committed to
  `feat-amplicol-mixed-flavor` (the PR #514 branch). If #514 has merged by
  then, commit it to a branch off `main` with the same path and link it from
  #514.
- **Format:** the style of the existing notes (prose plus tables), with final
  results only: no raw data, no event files, no logs.
- **Images:** small summary plots (distributions with ratio panels, scaling
  curves) may go next to it under `dev/notes/amplicol-cluster-validation/`, as
  compressed PNG or SVG, at most about 2 MB in total.

### 9.2 Required sections

1. **Summary verdict per feature** (F1–F14): pass / fail / inconclusive, and the
   recommendation on its default (keep on, keep off, flip, or blocked by …).
2. **Decisions handed back to the user**, each with the evidence: the FSAMP
   default; the O2 threshold choice; whether Symbolica unlinking becomes the
   default; whether the H3 findings need a `_pure_qcd` fix; the E2 α_s-power
   convention.
3. **Software and hardware:** commits per arm, build type, CPU model, node
   types, thread counts, models and PDF sets used.
4. **Verdict table per check ID** (S, PW, R, X, V, D, T, G, FS, FP, LR, O):
   status, one line of evidence, the sensitivity reached (95% CL upper limit
   on the bias), link to the section. For every "inconclusive", what more
   would settle it.
5. **Applicability table:** per catalogue row, expected vs found unions,
   crossed and refused members, C-dedup applied or not, LC-from-FC certified
   (with the reason if not) and the kind-0 fallback fraction; plus the
   ordered-flavour and orientation results (X2b, X7), the chirality and
   colour-connection results (S8, R9, X8), and the H positive controls.
6. **Replay and pointwise tables:** per pair (R1–R9), bitwise fraction, median,
   99.9% quantile, max, zero patterns, error counts; PW1–PW5; the O2 decision.
7. **Physics tables:** σ per arm and reference with pulls and CIs, the error
   calibration, the campaign pull summary, class-share χ², distribution p-value
   summary (failures shown individually), merged-sample, systematics and
   asymmetric-beam results, the V detection significances.
8. **Performance tables:**
   - throughput per A/B cell (pair-ratio mean ± se, A/A spread, steady vs
     cold, per component);
   - generation time and RSS per stage at 3j–7j;
   - sizes, load times and gridpack cold starts before and after the size work;
   - thread scaling.
9. **Sampling studies:** gate tables for FS, FP and LR, and the decisions or
   recommendations; the status of the known issues (O9).
10. **Failures and bugs found:** with a reproducer (process, card diff, seed),
    and whether each was introduced by #514 or pre-existing.
11. **Deviations** from this plan, and checks skipped (with the reason).
12. **Where the raw data is:** cluster path, retention, and the manifest file
    name (§9.3).

### 9.3 Raw data

- **Location:** raw data stays on the cluster under one campaign root chosen by
  the cluster agent. This includes outputs, gridpacks, LHE and event files,
  UMAMI dumps, traces, logs and histograms.
- **Root contents:** a `MANIFEST.md` that maps every check ID to its run
  directories, commit, card hash and seeds.
- **Report:** gives the root path and the manifest path. Do not commit raw data
  to the repository.
- **Retention:** keep the UMAMI dumps of failing or borderline replay cases and
  the trained gridpacks of A1 4–6j until #514 and the sampler decision are
  closed. These are the expensive items to recreate.
