# signs.py: sign accounting of MC@NLO-Δ exports by event class

`signs.py` reads finished MG7 exports and reports, for every channel and in
total, how much of the absolute cross section is negative and in which event
class it sits. It never generates and never writes inside an export.

```
source env.sh        # from the workspace root
nice -n 18 python MadGraph7/tests/validation/deltar/local_emission/signs.py \
    dy3=local_radiation/runs/dy  higgs3=local_radiation/runs/higgs  top3=local_radiation/runs/top \
    dy0=local_radiation/runs/dy_ref  higgs0=local_radiation/runs/higgs_ref  top0=local_radiation/runs/top_ref \
    --reference dy0 --reference higgs0 --reference top0 \
    --out local_radiation/first_signs/campaign
python -m pytest -q MadGraph7/tests/validation/deltar/local_emission/test_signs.py   # ~10 s
```

Each positional argument is `[LABEL=]PATH[@RUN][#GLOB]`:

- `LABEL` names the export in all outputs. The default is the directory name.
- `@RUN` selects `Events/<RUN>`. The default is the newest run with an
  `events.lhe.gz`. `--run` sets a default for every export.
- `#GLOB` keeps only the jobs whose `P*/G*` path matches, as in
  `#P0_uux*/GF1.0*`. Use it for pilots that mix settings in one export. The
  run total is then ignored.

`--reference LABEL` (repeatable) marks a reference. Every other export with
the same `generate` line is compared with the first matching reference.
Other options:

- `--rare N` (default 30) sets the pseudo-hits of the error shrinkage below.
- `--z Z` (default 4) is the |z| above which a statistical check fails.
- `--no-lhe` skips all LHE reading.

The exit code is 1 if any check has status `fail`.

## Inputs

| file | used for |
| --- | --- |
| `Events/<run>/res_1.txt` | step-1 total: the two rows after `Total:` are \|I\| (ABS) and the signed I, with errors |
| `SubProcesses/P*/GF*/res_1.dat` | step-1 channel integrals `abs dabs signed dsigned` |
| `SubProcesses/nevents_unweighted` | job list (splits `GFx_N`), events requested per job, listed \|I\| |
| `.../GF*/first_audit.dat` | step 2, one row per MINT trial (mode 3, `MG7_MINT_AUDIT=1`) |
| `.../GF*/mint_audit.dat` | accepted rows `vn f1/U` (all modes) |
| `.../GF*/mint_grids` | `SUM` rows (stream split ans(1):ans(5)), IDE 18 marker (`grid18_tools`) |
| `.../GF*/log.txt`, `log_MINT2.txt` | `print_gen_counters` counters |
| `.../GF*/events.lhe`, `Events/<run>/events.lhe.gz` | event classes and signs |
| `Events/<run>/RunMaterial.tar.gz`, `*banner.txt`, `Cards/` | settings, in this order of precedence |

Settings come from the run itself whenever possible: `run_card.dat` and
`FKS_params.dat` from `RunMaterial.tar.gz`, then the run banner, and only
then `Cards/`, which may have changed since the run. A key missing from all
of them takes the MG7 default (`deltar_mode` 0). The `settings_source` row in
`settings.csv` records the origin.

Pilots without `nevents_unweighted` are accepted: every `P*/G*` directory
with output is its own channel. Without step-1 integrals the step-2 totals
fall back to the realized mixture, in units of events (check
`absolute_scale`).

## Event classes and per-trial identities (deltar_mode 3)

| class | DR3 tag | iSorH | content |
| --- | --- | --- | --- |
| S0 | 0 | 1 | no resolved first emission, averaged over the two lists. The shower starts at the Born-specific resolution floor |
| W | 1 | 2 | first S emission on an auxiliary list, H* plus the shared Born-local part |
| F | 2 | 2 | hard complement on the X folds |

`first_audit.dat` columns are `vn acc f1/U f2/U first_norms(1:21)/U`:

- `vn` is the MINT stream: 1 virt, 2 novi, 3 born. Mode 3 runs only vn=2.
- `acc` is the hit flag.
- U is the bound before the hit.
- In generation f1 is the absolute integrand and f2 the signed one.

`first_norms` (`deltar_local.f`) are, in order:

```
s0 s0_abs w w_abs f f_abs born nlo mc_excess mc_noreal hstar_neg w_neg_hstar empty_born hstar
```

The next three columns record the hazard mass removed by the proposal
cap, negative W mass on negative survival, and the absolute empty Born
measure. The last four record the signed shift from shared integration,
its sum of magnitudes, the positive real term projected below the optional
massive-gluon threshold, and the empty-record shift from the ordered
debit relative to a debit of the mean complement. None is a separate event.
The `nlo` column includes the signed shift when sharing is enabled.
The absolute shift bounds the signed one in magnitude. The projected
positive real term cannot be negative.

The reader also accepts the historical 14- and 17-field versions.
Unrecognized columns are named by their position, for example `x22`,
and reported as ratios to the absolute integral. Most trial identities
use a relative tolerance of 1e-9.

- `closure_signed`: f2 = s0 + w + f
- `closure_abs`: f1 = s0_abs + w_abs + f_abs
- `closure_nlo`: f2 = nlo
- `class_abs_ge_signed`: |c| ≤ c_abs for each class c
- `nonnegative_diagnostics`: mc_excess, mc_noreal, hstar_neg and w_neg_hstar are ≥ 0
- `empty_within_born`: 0 ≤ empty_born ≤ born, tested only where born ≥ 0 (see below)
- `hstar_part_within_w_neg`: w_neg_hstar ≤ (w_abs − w)/2
- `trigger_flags`: f1/U ≥ 1 implies accepted and f1/U ≤ 0 implies rejected
- `stream_ids`: vn ∈ {1, 2, 3}

Trials with born < 0 (negative PDFs) are counted separately (`negative_born`,
a warning that gives their |I| share).

Per class the positive and negative masses are `(c_abs ± c)/2`, so
`neg = Σ_c (c_abs − c)/2`. The per-trial quantity `base = nlo − f` is
`Σ_flavours (N_X − F_X) = S0 + W`. It is the part that the lists share out,
and it is negative when F exceeds the NLO weight.

## Estimators

### Step 1

The negative fraction is `f = (J − I)/(2J)`, where J = |I|. Its error treats
I and J as uncorrelated. This is conservative, because ρ(I, J) > 0. The cost
factor is `(1 − 2f)^-2`, the number of events needed relative to a positive
sample with the same precision. Channel values come from `res_1.dat`, the
total from `res_1.txt` (check `channel_sum_abs`). The LHE estimate is
`N−/N` with a binomial error.

### Step 2: proposal-weighted trial averages

MINT draws trials from its envelope, with density proportional to U. For any
column x of `first_audit.dat` (already divided by U) the mean over all trials
of a stream, rejects included, is therefore `∫x / ∫U`. Any ratio of two
column means, such as `mean(neg)/mean(f1/U)`, is the exact ratio of
integrals, independent of the envelope. Every step-2 quantity is a ratio
estimator of this kind.

- **Strata.** A stratum is a (channel, stream) pair. Job splits `GFx_N` share
  one grid (check `split_grids_identical`), so they are pooled with the
  mergeable moments of Chan et al. (n, mean, scatter matrix). The pooled
  moments are exact, not an approximation.
- **Stratum ratios.** `R = mean(num)/mean(den)`, with the delta-method
  covariance `J Cov(mean) Jᵀ`.
- **Two mixtures.** The stratum ratios are composition vectors. To combine
  them over channels, each stratum gets an absolute weight W_s and
  `T = Σ W_s R_s`, with `Cov T = Σ W_s² Cov R_s + Σ σ_W² R_s R_sᵀ`.
  - *fixed*: W_s = the step-1 |I| of the channel times the stream share. The
    stream share is ans(5)/(ans(1)+ans(5)) of the `SUM` row of
    `mint_grids`, else the realized split (check `stream_shares`). σ_W is
    the step-1 error. This is the composition of the integrand.
  - *realized*: W_s = J · N_s/N, where N_s is the accepted trials of the
    stratum, with σ_W = 0. This is the mixture that the event file actually
    has, because MINT allocates events by the step-1 integrals.

  The two mixtures agree up to the statistics of N_s. Every quantity is
  given for both, for the total and for every channel (`scope`).
- **Rare strata and heavy tails.** The per-hit covariance of a stratum is
  shrunk towards that of the whole export: with h hits and n0 = `--rare`,
  `C = (h² C_s + n0 C_pool)/((h + n0) h)`. With many hits this is the
  stratum's own error. With few hits it is the pool's spread per hit, which
  avoids zero errors from strata whose few hits happen to agree. Strata with
  h < n0 are `rare`. A channel with a step-1 integral but no trials is
  `imputed` with the pooled ratio and its full per-hit covariance. The |I|
  shares of both are reported (`rare_share`, `imputed_share`).
- **Saturation (MINT clipping).** Trial i is accepted with probability
  `min(y_i, 1)`, where y = f1/U. Two families of ratios are kept:
  - `A:` uses the integrand weights y. This is the true composition.
  - `B:` uses the clipped weights `min(y, 1)`. This is the expected
    composition of the accepted sample, including clipping.

  `saturation_mass_frac = Σ(y − 1)₊ / Σy` is the share of |I| lost to
  clipping. The class tables give every share with an `_accepted` (B)
  twin, and `saturation_shift_neg_share` is the B − A shift of the negative
  share. The `saturation_impact` alert fires if the saturated mass exceeds
  1% or the shift exceeds 3σ.

### Events

- **Merged versus channel files.** The merged `events.lhe.gz` and the channel
  `events.lhe` files are compared as multisets of particle-record digests
  (PDG id, status and four-momentum to 10 significant digits). If they
  differ, the `SubProcesses` belong to another run. Channel-level data
  (step 1, audits, `mint_audit.dat`) are then ignored: this is a `fail` if
  the analysed run is the newest, otherwise a `warn`. Merged-file counts are
  still reported.
- **Counts.** `events.csv` gives the observed pos/neg counts per class and
  per class group (`S0, W, F, H=W+F, all`) from both sources. Mode 0 uses
  S/H (iSorH).
- **Trigger prediction.** Accepted trials are joined in order with the events
  of their channel file (check `trigger_join`). The event is drawn
  proportionally to |unwgt| over the rows of the trial, so
  `P(class c, sign ± | trial) = m_c± / f1`. The predicted count is `Σ φ`
  with variance `Σ φ(1 − φ)` (Poisson binomial). An event whose class and
  sign have zero mass in its own trial is `trigger_impossible_events`, a
  fail.
- **Proposal prediction.** `n · p`, where p is the B-family (accepted-sample)
  share of the realized mixture. Its variance `n p(1 − p) + (n σ_p)²`
  includes the step-2 error. This tests the whole chain from the
  proposal-weighted audit to the LHE file.
- **DR3 tags.** The checks are:
  - every event of a mode-3 run carries `DR3 kind scale`
    (`dr3_tags_present`);
  - S0 ⇔ iSorH 1 and W, F ⇔ iSorH 2 (`dr3_isorh_consistent`);
  - SCALUP ≥ qcut for S0, > qcut for W, ≥ qcut for F (`dr3_scale_*`). S0
    events start at `deltar_ceiling = max(qcut, shower floor of the Born
    flavours)`, for example 1.5·√2 with a charm quark. The detail lists the
    values found above qcut. Exports from before the ceiling put every S0
    event exactly at qcut;
  - unweighted |weights| are equal (`unweighted_weights`).

### deltar_mode 0 and other modes

These get step 1, the LHE S/H counts, the merged/channel link check and the
`mint_audit.dat` saturation:

- `saturated_events`: accepted rows with f1/U > 1.
- `saturation_mass_mint_audit = Σ(y−1)₊ / (N_acc + Σ(y−1)₊)`, which uses
  N_acc as the estimate of Σ min(y, 1) over all trials.
- The `source=saturated` rows of `events.csv`: the class and sign of events
  from saturated trials.

`compare.csv` then puts all exports side by side. Each export gets a best
negative fraction `negfrac_best`, from the first of these that has a
nonzero error (`best_source`):

1. the step-2 integrand (`step2`): an exact composition, typically 10–100
   times more precise than step 1;
2. the LHE count (`lhe`): the accepted sample. Saturation is negligible in
   mode 0, and `saturation_mass_mint_audit` quantifies it. Zero negative
   events give no error, so step 1 is used instead;
3. step 1.

Against the matched reference the table gives `negfrac_ratio_best` and
`cost_ratio_best` from the best estimates, and `negfrac_ratio_ref` and
`cost_ratio_ref` from step 1 on both sides. All errors are uncorrelated.
Two checks qualify the comparison:

- `like_for_like_settings` lists every run_card and FKS_params key that
  differs from the reference, except the deltar_* keys, `nevents` and
  `nevt_job`. Keys set on one side only are listed separately.
- `like_for_like_code` lists the top-level `SubProcesses` sources (`*.f`,
  `*.f90`, ...) that differ. These are copied from the template at output
  time, and only `coupl.f90` depends on the process. The `code` column of
  `compare.csv` is a short digest of these sources.

## Checks

`checks.csv` has one row per (export, scope, check). The statuses are:

- `ok`.
- `warn`: incomplete input, or a statistical deviation between 3σ and `--z`.
- `alert`: a physics finding, valid input.
- `fail`: a broken identity, inconsistent files, or |z| > `--z`.

| group | checks |
| --- | --- |
| trials | the per-trial identities above, `acceptance_rate` (accepted vs Σ min(y, 1) per stratum, variance Σp(1−p)), `negative_born` |
| jobs | `log_counters` (trials, vetoed, bound failures per stream = audit), `accepted_vs_nevents`, `mint_audit_match` (accepted audit rows = mint_audit.dat), `split_homogeneity` (χ² of the split negative fractions; uses unshrunk errors) |
| strata | `single_trial_dominance` (one trial > 5% of a stratum's \|I\| or > 50% of its negative mass: delta-method errors unreliable there), `rare_share`, `imputed_share`, `stream_shares`, `absolute_scale` |
| closure | `sum_rule` (S0+W+F = N_X over the mixture), `negfrac_step2_vs_step1`, `channel_signed_over_abs` (I/J per channel, step 2 vs step 1, worst channel), `finite_totals` |
| classes | `negative_F` (F should be a positive real), alerts `negative_base`, `saturation_impact`, `hstar_neg_surviving` |
| events | `merged_matches_channels`, `lhe_signed_vs_step1` ((N+ − N−)/N · J vs I), `lhe_total_matches_nevents`, `lhe_counts_match_nevents`, DR3 checks, `trigger_*`, `proposal_counts`, `unknown_event_class` |
| grids | `split_grids_identical`, `ide18_marker`, `ide18_consistent`, `ide18_valid` (the marker of `grid18_tools`) |
| reference | `like_for_like_settings`, `like_for_like_code` |

The alerts flag physics, not bugs:

- **`negative_base`**: more than half of the negative mass is on trials with
  `N_X − F_X < 0`. The hard complement F then exceeds the NLO weight, and W
  or S0 carry the compensating negative weight. This is a transfer of
  negatives between classes, not a reduction.
- **`hstar_neg_surviving`** > 1: the negative W at sites with H* < 0
  exceeds the negative H* there. The Born-local part A_L is then negative
  as well.
- **`saturation_impact`**: clipping changes the sign composition of the
  sample at a visible level.

## Outputs (`--out`)

| file | rows |
| --- | --- |
| `verdicts.md` | per export: negative fractions (step 1, step 2, LHE), cost, IDE 18 settings, ratio to reference, class shares, failed/alerting checks |
| `compare.csv` | one row per export (the like-for-like table) |
| `step1.csv` | step-1 integrals and negative fraction per channel and total |
| `classes.csv` | `scope, mixture, cls ∈ {S0,W,F,H,all}, quantity, value, error`; quantities: `abs_share, signed_share, neg_share` (of \|I\|), `neg_frac_in_class`, each also `_accepted`, `saturation_shift_neg_share`, and `abs_pb, signed_pb, neg_pb` (absolute, pb) |
| `diagnostics.csv` | ratios of `DIAGNOSTICS` in `signs.py` (below), per scope and mixture |
| `strata.csv` | per (channel, vn): trials, hits, accepted vs expected, saturation, largest trial share, negative fraction, status (`ok/rare/imputed`) |
| `jobs.csv` | per split: trials, accepted, negative fraction (unshrunk) |
| `events.csv` | observed counts (`source = merged/channels/saturated`) and the `prediction` rows (`pred_trigger, z_trigger, pred_proposal, z_proposal`) |
| `mint_audit.csv` | per job and stream: accepted, saturated, max f1/U, excess |
| `checks.csv`, `settings.csv` | see above |

The diagnostics are ratios of integrals. `/born` means relative to Σ born.

- `signed_over_abs`, `born_over_abs`, `nlo_over_born`, `{s0,w,f}_over_born`:
  the global composition.
- `hstar_over_born`, `hstar_neg_over_born`, `hstar_pos_over_born`: H* = ½Σh
  and its negative and positive parts.
- `transfer_over_born = (W − H*)/B`: what the lists add to W beyond H*.
- `hstar_neg_surviving = w_neg_hstar / hstar_neg`: the negative W at H* < 0
  sites relative to the negative H* there.
- `w_neg_from_hstar`, `w_neg_from_negative_A`: the negative W split into the
  part at H* < 0 sites and the rest.
- `empty_fraction = empty_born/born` and `s0_over_empty_born`.
- `native_mc_excess_over_born`, `native_mc_noreal_over_born`: the
  MC-over-real excess of the native (unsplit) subtraction, for comparison.
- `neg_on_negative_base`, `born_frac_negative_base`,
  `negative_base_over_born`, `f_on_negative_base_over_abs`: the negative-base
  cancellation.
- `sum_rule_residual`: should be about 1e-16.
- `saturation_mass_frac`, `accepted_mass_frac` (= 1 − saturation),
  `saturated_trial_mass_frac`.

## Choices and limitations

- **Errors.**
  - The delta-method errors of ratio estimators are asymptotic. The test
    suite checks their calibration at n = 5000 with a 0.2% heavy tail (pull
    mean < 0.2, width 0.85–1.2). With a few hundred trials and rare large
    trials the pulls are biased: the ratio is skewed and the error
    under-covers. `single_trial_dominance` flags such strata.
  - The shrinkage is a weighted average of per-hit spreads. It can lower the
    error of a rare stratum whose own spread exceeds the export-wide one, and
    it is negligible for h ≫ n0.
  - I and J are treated as uncorrelated in every negative fraction from step
    1, which is conservative.
  - The `fixed` mixture uses the step-1 integrals, so step 2 and step 1 are
    not fully independent in `negfrac_step2_vs_step1`. The correlation is
    through the channel weights only and is small.
- **Event selection.**
  - `base = nlo − f` is summed over Born flavours and lists. It is a proxy
    for the per-flavour A_L of `deltar_local.f`, so `negative_base` is a
    lower bound on trials where some flavour has A_L < 0.
  - The trigger prediction assumes that the event of an accepted trial is
    the next event in its channel file (one event per accepted trial,
    `vector_size = 1`). `trigger_join` fails otherwise. The prediction then
    falls back to the proposal comparison.
- **Inputs.**
  - Stream shares come from the summed `SUM` rows of the channel's grid. All
    splits share that grid. Mode 3 should have vn = 2 only. Other streams
    are still handled, as separate strata.
  - The mode-0 saturation mass uses N_acc in place of Σ min(y, 1) (no
    rejects are recorded). Its error is not given.
  - Settings missing on one side are listed but are not counted as
    differences.
- **Like-for-like.** A reference is like-for-like only if
  `like_for_like_settings` and `like_for_like_code` are both `ok`. The code
  digest is taken from the sources as they are now. A recompiled or edited
  export no longer reflects its run, and identical sources do not rule out
  different compiler flags or libraries. `folding` and `MCExplicitKLSum` change
  the native negative fraction by large factors. The deltar_mode 3
  campaign uses `folding 2 2 1`, `MCVirtualInS` on and the KL sum off. Only
  a mode-0 run with otherwise identical cards (`runs/*_ref`) isolates the
  effect of the local first emission.
- **Not covered.** Post-shower distributions. The weighted (non-unweighted)
  mode. Per-event H* or base (only trial sums are in the audit).

## Tests

`test_signs.py` builds synthetic exports with the same file formats from a
model whose class composition, saturation and negative share are known
analytically. It also covers:

- integrity checks and composition recovery;
- event counts against the predictions;
- split pooling and rare strata;
- the accounting of strong saturation;
- detection of an impossible event, of broken closure and of stale
  `SubProcesses`;
- a mode-0 reference;
- appended audit columns;
- pilots without listing or step 1;
- the numerics: moment merging, delta-method calibration, the
  negative-fraction formula and LHE number formatting.
