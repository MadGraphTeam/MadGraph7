# Shower continuation of deltar_mode 3 LHE files

## ISR complement restart

Both `deltar_ordering=1` and `2` use the reconstructed evolution
momentum t for the resolution, ordering, hazard, survival and weights.
Only 2 restricts the start for an initial-state F history. For a real
emission assigned to the opposite beam, t can substantially exceed
its transverse momentum. Use max(qcut, min(t, kT)) as the ceiling for
these F records. W, S0 and final-state F records retain their starts.
Optional directed limits still apply. Use `--common-ceiling` to remove
those limits independently. This variation acts after matching. Its
first effect on a hard observable requires a further shower emission.
It can change a second-jet spectrum at its first nonzero order.

From the workspace root, after sourcing `env.sh`, set `C` to this
directory. Use a mode-3 export with version-4 grids, its matching
step-0 worker tree and a fresh scratch directory.

```sh
python3 -I "$C/cap_replay.py" "$export_path" "$worker/real" \
  P0_uux_emep/GF2.0 "$scratch/dy" --seed 531701
python3 -I "$C/cap_check.py" "$scratch/dy.csv" "$scratch/dy"
```

Each arm repeats step 1 and generates 500 events with the same seed.
The checker compares the adapted grids except for the ordering word,
the step-1 integral, the two trial logs and every LHE record. It masks
only scale fields on ISR F records and requires a non-increasing start
before and after the mass adjustment. [Four single-channel checks](cap_replay.csv)
gave 83, 44, 22 and 129 lowered starts in Drell–Yan, Higgs, top and
Drell–Yan plus jet. The other 1,722 records matched byte for byte.
This checks where the switch acts. A change in a showered jet rate
requires an independent physics test.

## Event audit

Validation only. These scripts shower a standard, unmodified MG7 `events.lhe.gz`
at parton level with the locked MG7 Pythia 8.318 configuration of
`tests/validation/deltar/shower.cc`. They audit the continuation
contract of every event and write signed per-class accounting for absolute
comparisons with a reference (`deltar_mode 0`) run showered the same way.

| file | role |
|---|---|
| `run.py` | one file: LHE audit, shower, per-class report (`.report.md`/`.json`) |
| `run_all.sh` | many runs: `WORK/runs/TAG/Events/*/events.lhe.gz` to `WORK/observables/TAG.*` (layout of `../spectra.py`) |
| `lhe_audit.py` | read-only audit of an LHE file by event class |
| `compare.py` | quick signed binned comparison of `run.py` outputs (binning of `analyse_sources.observables`) |
| `collect.py` | one markdown table of many `run.py` reports, by run and class |
| `rescale_q0.py` | test aid: copy of a mode 3 file with a larger technical scale q0 |
| `test_continuation.py` | tests (pure Python, plus driver tests when `$PYTHIA8` and an input exist) |

## Commands

From the workspace root (inputs are only read; outputs go under `--out`/`-o`):

```sh
source env.sh
C=MadGraph7/tests/validation/deltar/local_emission/continuation
# one file (mode 3 or the mode 0 reference: the configuration is chosen per file)
nice -n 18 python3 -I $C/run.py local_radiation/runs/dy/Events/first/events.lhe.gz \
    --out OUT/dy_mode3 --build-dir OUT/build
# complete runs, 2 jobs, into WORK/observables/TAG.* for spectra.py
$C/run_all.sh local_radiation dy_ref dy_local higgs_ref higgs_first top_ref top_first
# one table of all runs
python3 -I $C/collect.py local_radiation/observables
# quick binned comparison, reference first (--paired for two showers of one file)
python3 -I $C/compare.py dy OUT/cmp OUT/dy_ref OUT/dy_local
# tests
python3 -m pytest -q $C
```

`run.py` exits 0 when every check passes and 4 otherwise. The seed defaults
to a value derived from the input's sha256, so runs on different files are
independent and a rerun reproduces itself. `--event-seeds` gives per-event
seeds for paired replays of the same file.

## Driver options (shower.cc, all opt-in)

With none of these options, `shower.cc` runs its original loop, and its
output is byte-identical to the driver before these additions (tested).

- `--ceiling audit` installs a non-vetoing `UserHooks` that records the start
  scales and every ISR and FSR emission of the hard system against the event
  ceiling q. q is the `DR3` value, else SCALUP > 0, else Pythia's process
  scale. It writes `<out>.ceiling.csv` (one row per event) and
  `optin_class`/`optin_message` lines in the summary. The shower is unchanged
  (byte-identical rows, tested).
- `--ceiling clamp` also lowers, before the shower, every start scale above
  q·(1+1e-7): the process scale, the scales of the coloured hard partons and
  the `scalup_i_j` attributes. On MG7 files this changes nothing, because they
  are consistent to their 8 stored digits. It guards against inconsistent
  inputs.
- `--h-global-recoil off` showers H-tagged events (W and F in mode 3) in a
  second Pythia instance. It has identical settings except
  `TimeShower:globalRecoil = off`, and its seed is offset by 450000000.
  S-tagged events (S0, S) keep the production instance and its stream.
  Rows stay in file order. `globalRecoil` is read only at initialisation,
  so no hook could switch it per event.
- `--ceiling veto` (systematic study, not the production shower) is clamp
  plus a veto of every FSR emission of the hard system whose MG7-like
  resolution exceeds q. The evolution continues below a vetoed emission
  (veto algorithm), so the continuation is ordered in MG7's variable as
  well. Near the collinear limit of the emitting dipole (massless),
  resolution/pT_evol ≈ 1/max(z, 1-z), between 1 and 2. So the start at q
  misses essentially nothing resolved below q, and the veto removes what is
  resolved above it (1-2% of W events on the test samples).
- `--ceiling-factor F` multiplies q by F. Tests only: F = 0.5 is the negative
  control (audit reports violations, clamp removes them).

`run.py` uses `clamp` and `--h-global-recoil off` for files with a `DR3`
field (mode 3). Otherwise it uses `audit` with the production recoil.

Do not combine these options with a driver patched by
`soft_response/veto/build_veto.py`: that hook and its per-event reset live in
the default loop. The alpha_s patches of `joint_scan/generate.py` do carry
over to the second instance.

## Event classes and ceilings

`DR3 kind q` at the end of the `#aMCatNLO` line:

- **S0** (kind 0, S tag): q = q0 = `deltar_qcut`. With incoming c/b, current
  MG7 uses `max(q0, sqrt(2) m_Q)`, the Pythia forced-branch threshold
  (`shower_floor` in `deltar_local.f`).
- **W** (kind 1, H tag): H plus the first S emission, q = `max(q0, MG7 resolution)`.
- **F** (kind 2, H tag): hard complement, q as for W.

Mode 0 files have S and H; the audit uses SCALUP or the directed scales.
Nothing depends on the value of q0: it is read from the header, and every
check is relative to each event's own q.

## Checks

`lhe_audit.py` flags these per event:

- `tag`: the DR3 kind is inconsistent with the S/H tag.
- `mult`: the coloured multiplicity is wrong.
- `scalup`: SCALUP differs from the DR3 value.
- `q0`: a ceiling is below q0, or a light S0 ceiling differs from q0.
- `scales`: a `scalup_i_j` is above q.
- `proc_scale`: Pythia's process scale is above q.
- `scales_nonpositive`, `noscales`.
- `colour`: tag pairing, octets and triplets.
- `momentum`: momentum is not conserved.
- `beam`: incoming partons other than g/u/d/s/c/b, or x > 1, including after
  Pythia's in/out matching.
- `resol`: the W/F ceiling is not `max(q0, q)` for any MG7 resolution
  candidate. ISR: kT of a final parton. FSR: `min(Ei,Ej) sqrt(2(1-cos))` in
  the partonic rest frame. c and b count as light, as in MG7.

The audit also records:

- **Incoming c/b leg regime** at Pythia's start scale t, with
  m = max(1.2 | 4.0, MC mass):
  - frozen: t^2 < 1.1 m^2, no ISR on that leg;
  - floor: t = sqrt(2) m;
  - compressed: t^2 < 2 m^2, forced g→QQbar;
  - regular.
- **S0 ceiling rule**: `q0`, `floor` or `other`.
- **Tighter directed scales**.
- **Pythia ISR evolution pT of the LHE emission over q**.

`run.py` adds these PASS/FAIL checks per class:

- no emission above q (the first and every later one, ISR and FSR;
  tolerance 1e-7);
- no start scale above q (mode 3);
- failed+lost ≤ `--max-fail-fraction`;
- frozen legs never radiate;
- the c/b leg regimes agree between the LHE audit and the shower;
- for legs at or below sqrt(2) m, the first ISR on the leg is the forced
  g→QQbar;
- no global-recoil FSR for W/F/H with `--h-global-recoil off`.

It also checks globally:

- the input is unchanged and the driver exited 0;
- the LHE audit is clean and q0 is known;
- there is one row per event;
- the per-class sums reproduce σ;
- there are no sign mismatches and no bad observables.

The report tables give, per class:

- signed accounting: σ, σ_abs and negative fractions;
- emissions, empty showers, first FSR with global recoil, forced c/b, retries
  and Pythia messages;
- quantiles of t_max/q, ISR kinematic pT/q and the MG7-like resolution of
  each FSR emission over q.

## Outputs

- `<out>.csv`: shower.cc rows, unchanged format.
- `<out>.ceiling.csv`, with columns:
  - `ievt,status,cls,inst`;
  - `q,q_src,scalup,scale_in,scale_out,n_clamp,excess,n_nonpos`;
  - `heavy1,heavy2` (10|id| + 1 regular, 2 compressed, 3 frozen; beam sides
    +z, −z);
  - `tries,n_msg,n_isr,n_fsr,n_other`;
  - `t1,kind1,global1,tmax,tmax_over_q,n_viol`;
  - `n_forced,n_global,n_conv`;
  - `isr_ptkin_over_q,isr_a,isr_b,forced1_a,forced1_b,fsr_kt_over_q`.
- `status`: 0 showered, 1 failed, 2 consumed by Pythia without a shower
  (process-level skip). Messages of one `next()` call are attributed to the
  event showered in it.
- `<out>.summary.txt`: the driver summary plus `optin_*` lines.
- `<out>.lhe_audit.csv/.json`, `<out>.report.md/.json`, `<out>.log`.

## Known limitations

- The FSR resolution diagnostic recomputes an MG7-like resolution after
  each emission (minimum over beam kT and Durham distances to the final
  coloured partons). It is not Pythia's evolution variable. Values above 1
  measure the ordering-variable mismatch; they are not ceiling violations.
- `--h-global-recoil off` uses a second random stream for H events. Paired
  comparisons of H events between the on and off settings need
  `--event-seeds`.

### Resolve a scale mismatch after putting partons on their shower masses

The first-emission ceiling is computed on the partonic phase space before
`add_write_info`. Giving other partons their shower masses can change the
energy or transverse momentum of the emitting pair. To check this exactly
with a finished export containing both MINT audits, run from the workspace
after sourcing the environment.

```sh
C=MadGraph7/tests/validation/deltar/local_emission/continuation
X=local_radiation/runs/jet_anchor
T=local_radiation/mass/jet_check
nice -n 18 python3 -I "$C/mass_replay.py" "$X" "$T" --jobs 2
nice -n 18 python3 -I "$C/lhe_audit.py" "$X"/Events/*/events.lhe.gz --mass-replay "$T/selected.csv"
```

Use a fresh directory for T. The replay instrument records the scale at
selection, after regenerating the point, and after the mass adjustment. It
works in a private copy, compares the event records and both generation
audits with the originals, then joins the records by particle digest. The
LHE audit checks both the original ceiling and the shifted kinematics.
For ISR ordered in the evolution variable, evaluate the post-conversion
invariants with all four components, including the small light-cone
component of the incoming massive quark. The massless shortcut can change
the audit result under a longitudinal boost. The generation formula and
the ceiling written before the mass adjustment are unchanged.
The optional `run.py --mass-replay` takes the same CSV. A failed replay or
an unexplained discrepancy means the ceiling check is unresolved.

### Transfer across a hard recoil cut

Hold the LHE coupling at 0.118/4 and vary the continuation independently.
The following example recreates the common hard samples used for the
two shower-scan figures in the developer note. It needs the audited
single-shower files in `obs` and the same fixed-coupling driver as the
original run. The environment file and the command paths below are
relative to the workspace root.

```sh
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
W=local_radiation
C=MadGraph7/tests/validation/deltar/local_emission/continuation
for spec in dy_w2a:10:117470000 higgs_w2f:10:117480000 top_w2a:11:117400000
do
    IFS=: read -r tag count seed <<<"$spec"
    nice -n 18 python3 -I "$C/reco_repeat.py" "$W" "$tag" \
        --seed "$seed" --replicas "$count" --out "$W/migration_replays" \
        --levels 2 3 4 5 6 8 15
    nice -n 18 python3 -I "$C/reco_repeat.py" "$W" "$tag" \
        --seed "$seed" --replicas "$count" --out "$W/migration_details" \
        --levels 15 --details
done
nice -n 18 python3 -I "$C/reco_statistics.py" "$W/migration_replays" "$W/transfer" \
    dy_w2a:10:2,3,4,5,6,8,15 higgs_w2f:10:2,3,4,5,6,8,15 top_w2a:11:2,3,4,5,6,8,15
nice -n 18 python3 -I "$C/threshold_motion.py" "$W" "$W/transfer" \
    dy_w2a:10 higgs_w2f:10 top_w2a:11
```

For the joint scan also replay the other hard samples listed in
`data/first_replay_rates.csv` at their own levels, using the seed,
replica count and tag in the same row. Add one `TAG:COUNT:LEVEL` argument
per sample to the statistics command. The driver takes a separate
seed per event. The stream check includes the original shower and wrap
around of the allowed seed interval.

One independent observation consists of the hard event with the mean
of all its replicas. Each replica uses the same seed at every shower
coupling. The fit includes these correlations and the common uncertainty
of the absolute integral. The nominal single-shower result only enters
the paired comparison. The "absolute" measurement is the sum of absolute
weights of crossing events in both directions, divided by the number
of replicas and the hard coupling power. The net measurement uses the
signs of both the weight and the displacement. `threshold_motion.py`
compares the detailed and standard replays at level 15 field by field
and requires all emissions of a pure threshold history to be accounted
for by the tagged incoming charm or bottom legs.

## Paired shower input variations

The comparison keeps each signed LHE event and its shower seed fixed.
The nominal shower uses PDF:pSet 13 and one-loop running at 0.118.
The `pdf15` run switches to set 15. The `nlo15` run also uses two-loop
running at 0.119 for both ISR and FSR. These two variations override only
the validation driver's input settings. The script checks the effective
values for every initialized shower. Neither the hard samples nor their
production shower contracts are modified.

From the workspace root with the initial event-seeded showers in place,
run the following commands.

```sh
source env.sh
C=MadGraph7/tests/validation/deltar/local_emission/continuation
W=local_radiation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for variant in pdf15 nlo15
do
    nice -n 18 python3 -I "$C/handoff.py" "$W" "$variant" \
        higgs_{match,cap,rawmc,anchor} dy_{match,cap,rawmc,anchor} \
        top_{match,cap,rawmc,anchor} --out "$W/handoff" --driver "$W/build/shower_deltar"
done
nice -n 18 python3 -I "$C/response_inputs.py" "$W" "$W/build/inputfinal"
```

The default output compares each of the three Δr samples with the folded
Δ sample for each process. The event vectors carry the signs and MINT
normalization. Covariances include the migration among bins of the same
events and the common normalization uncertainty of each hard export.
The independent Δ and Δr covariance matrices add. In
`first_input_bins.csv`, `ref` and `cand` are signed pb per bin and
`delta` means candidate minus reference. In the three rows with names
ending in `_change`, all three quantities are paired changes in pb.
Their differences therefore use the covariance across shower settings.
The tests in `first_input_tests.csv` use the covariance rank including
the no-jet bin where relevant and the overflow. No parameter was fitted.
Hashes in `first_input_samples.csv` identify the inputs. A comparison
with altered Pythia settings measures the response to later radiation
in Δr. The first resolved radiation is already encoded in the hard file.

## Absolute spectra of independent scale and resolution runs

`scale_spectra.py` compares nominal parton showers with independent
hard-event and shower seeds. The reference is the folded Delta run.
Use the recorded run material, the original banner and random seed file,
the unweighted events, the mass replay where required, and the matching
shower outputs. The script checks the intervention manifests and input
files. The shower weights include all signs. A rapidity distribution
uses only events below the indicated recoil threshold and keeps zeroes
for all other events in the covariance. In jet multiplicities and jet
momenta the first bin includes the specified missing-jet category.

From the parent of the checkouts, run for example

```sh
P=MadGraph7/tests/validation/deltar/local_emission/continuation
W=local_radiation
python3 -I $P/scale_spectra.py "$W" "$W/build/ps" dy higgs --variants rawmc pscale --stem transport
python3 -I $P/scale_spectra.py "$W" "$W/build/recovered" dy --variants rawmc retain keepord restore --stem restore
python3 -I $P/scale_spectra.py "$W" "$W/build/repeated" higgs --reference refcheck --variants psrep --stem replica
python3 -I $P/response_inputs.py "$W" "$W/build/changed" --processes higgs --candidates rawmc bscale pscale
```

`rawmc` and `cap` differ only by the upper bound on the positive MC
kernel. The [transport controls](../sudakov/README.md) are `pscale`,
its independent repeat `psrep`, and `bscale`. `retain` keeps the
regulated part of the real emission in the complement, and `keepord`
also orders the debit. `restore` uses [two independent estimates of
survival](../integrand/README.md) for just the removed ISR contribution.
`psrestore` also changes the scale evolution to that of `pscale`.
All four real-preserving controls enable forward ISR coverage and
disable massive-FSR projection. Do not attribute the entire difference
from `rawmc` to one change. `refcheck` is an independent reference and
`check` repeats `rawmc`.

The output files hold absolute per-bin signed rates in pb, the full
covariance test per observable, sample identifiers and checksums. The
error model includes finite event statistics at fixed N and the
integration error on the absolute rate. Integral tails and adjacent
observables share events. Comparisons sharing a reference are correlated.
No fit or area rescaling is applied. The cumulative cuts use the lower
edge as inclusive and the overflow is retained.

### Restoring the first coefficient and repeating the spectrum tests

Use the same processed samples and workspace as above. To regenerate the
restoration and repeat tables, run

```sh
python3 -I "$P/scale_spectra.py" "$W" "$W/build/restored" dy higgs top \
    --variants rawmc retain keepord restore --stem restore
python3 -I "$P/scale_repeat.py" "$W" "$W/build/pairrepeat"
```

`scale_repeat.py` compares two independently generated pairs. Each
reference uses `match` in the first pair and `refcheck` in the second.
The candidates are `pscale` and `psrep` in Higgs production, `rawmc`
and `check` in top production. The input manifests retain source hashes
because the two generations span software revisions. For the signed
difference of differences, add all four covariance matrices. For the
combined rates, weight each sample by its share of that method's event
count and its covariance by the square of the share. Comparisons include
the integrated absolute normalisation uncertainty. Tests on different
observables are correlated. Counts and ratios use the event files as
written, so an overflow of the unweighting envelope can bias both.

On a current export, use the `plainrest` suffix for the integrated switch
without other changes. `native` also enables the heavy-flavour guard.
`bornnative` additionally evaluates the Born coupling powers and the
spectator luminosities at Born scales. `nativex2` and `nativex4` vary
only the intensity of proposals, relative to `native`. The analysis
uses the generation-time settings from RunMaterial, and requires
distinct generator and shower seeds.
