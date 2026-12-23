# MC@NLO-Δr validation

See the [implementation note and plots](../../../dev/notes/amcatnlo_deltar/amcatnlo_deltar.pdf).
The [table index](../../../dev/notes/amcatnlo_deltar/data/README.md) lists
the denominators, sign diagnostics and run families.
The [local first-emission implementation](local_emission/README.md) is
`deltar_mode = 3`. It combines the first S emission with the hard term
at common real kinematics before unweighting. The forward-trial studies
below cover the separately selectable modes 1 and 2.

## Build

Use a C++17 compiler, gfortran, GNU Make and Python with NumPy, SciPy,
Matplotlib and pytest. Build Pythia in a sibling directory of MadGraph7.
The hook lives in the [Pythia feature branch](https://github.com/ValentinHirschi/pythia8/tree/mcatnlo_deltar).
The release history is imported directly from GitLab.

```sh
git clone -b mcatnlo_deltar https://github.com/ValentinHirschi/pythia8.git
cd pythia8
git checkout e277118794c67c3542ac2fb8ac55e21d8e3f633e
./configure
make -j8
export PYTHIA8="$PWD"
export DELTAR_PYTHIA8="$PYTHIA8"
export PYTHIA8DATA="$PYTHIA8/share/Pythia8/xmldoc"
cd ../MadGraph7
```

Set `DELTAR_PYTHIA8` before compiling and linking `madevent_mintMC`.
An unset variable selects the stub, which supports mode 0. Rebuild
when changing the backend. Make the same installation, its shared library
and `PYTHIA8DATA` available to every worker at run time. Generate a fresh output when changing the run-card
schema. The Pythia branch contains two stand-alone tests with build commands
in `examples/README-DeltaR.md`. Ordinary LHE showering needs no plugin.

## Switches and limitations

For an existing export, edit **values** in `Cards/run_card.dat` using the
form below. The usual `reweight_scale` default is True, so switch it off.
The block shows the linear profile and changes the unweighting measure.

```text
PYTHIA8 = parton_shower
True    = mcatnlo_delta
0       = ickkw
False   = reweight_scale
False   = reweight_pdf
False   = store_rwgt_info
none    = systematics_program
2       = deltar_mode
1.0     = deltar_strength
0.0     = deltar_cap
0       = deltar_profile
True    = deltar_damping
True    = deltar_guard
1.0     = deltar_qfactor
1       = deltar_trials
```

Use `aMC@NLO` or `noshower`, unmerged pure NLO QCD corrections, two protons
(`lpp1=lpp2=1`, one proton and no neutrons per beam), a single `lhaid` and
`dynamical_scale_choice`, unit flavour-bias factor and unbiased normalization.
Electroweak matching or Sudakov terms, loop-induced Born processes and
fixed-order runs are outside the enabled interface. Keep fixed-flow
subtraction on. In `Cards/FKS_params.dat` the **line following the key**
contains its value. The example also enables the optional explicit sum
over native shower histories, abbreviated KL.

```text
#MCSubtractionAtFixedFlow
.true.
#MCExplicitKLSum
.true.
```

To reproduce the main comparison, use `2, 2, 1 = folding` and
`False = born_spreading`. The outer sector and written luminosity row
determine the partners even with the KL sum enabled.

| Run-card key | Default | Effect |
|---|---:|---|
| `deltar_mode` | 0 | 0 leaves stock matching untouched. 1 samples Δ and writes diagnostic coefficients. 2 changes the unweighting measure. |
| `deltar_strength` | 1 | Fraction r in [0,1] of the marked overlap to cancel. Zero disables the transfer alone. |
| `deltar_cap` | 0 | Fraction η in [0,1] of the unmarked allocation to shower at the lower start. Zero disables this change alone. |
| `deltar_qfactor` | 1 | Positive multiplier ρ of the resolution before applying the 3 GeV floor. Affects both terms. |
| `deltar_trials` | 1 | Number of independent marks averaged **after** allocating the overlap, shared among all hard partners of a row. |
| `deltar_damping` | True | Damp both shares using the raw resolution k and S start Q. False with profile 0 is an undamped diagnostic. |
| `deltar_profile` | 0 | With x = min(1, k/Q), 0 uses x, 1 uses 2x/(1+x). The latter keeps linear suppression at small k. |
| `deltar_guard` | True | Exclude first emissions at or below the possible forced-branching bound F returned by the shower. Keep the original trial denominator. Disable the ceiling for the full row when F > 0. False is for historical comparisons. |

Compute k before applying ρ or the resolution floor. Use the extra
parton’s transverse momentum in the stored H momenta (Born frame).
This is invariant under the longitudinal boost of an ISR projection.
For a final-state sister take the minimum with the Durham relative
transverse momentum in that same frame.
The mark requires an accepted trial with ordering scale above both
max(3 GeV, ρk) and the guard bound.

The strength and ceiling can be varied independently. The transfer uses r times the
marked share, the ceiling uses η times the complementary share. Their sum
cannot exceed the original allocation. Set both to zero to recover Δ, or
set `0 = deltar_mode` to bypass the interface entirely. In mode 2 with
both zero the event records matched mode 0 byte for byte from `<init>`.
Mode 1 can still write identity `DR1` tags. Both enabled modes require
the linked trial library and retain the card checks.

Step 0 trains the ordinary integration grids. Mode 1 acts in generation
only. Mode 2 acts in steps 1 and 2. An active mode-2 transfer or cap writes
`IDE 16` in `mint_grids`. Step 2 checks all seven controls and rejects
incompatible or missing markers, including when turning the transfer off.
Marker-free grids remain usable with the feature inactive. **Reintegrate**
after changing the prescription or the shower library. A grid marker does
not fingerprint external software. `check_deltar_grid.py CHANNEL` tests
the match and failures on private copies of a scalar step-2 channel.

The auxiliary trial always uses the settings in the fork's
[`DeltaRShower.h`](https://github.com/ValentinHirschi/pythia8/blob/e277118794c67c3542ac2fb8ac55e21d8e3f633e/include/Pythia8Plugins/DeltaRShower.h).
They include PDF 13, one-loop αs(mZ) = 0.118 without CMW, global first
FSR recoil, no MPI, QED, hadronization or beam remnants. Changing the
MG7 hard PDF or shower card does not change those settings. It
uses the sampled Born, colour flow and scalar S start before LHE mass
reshuffling. Its only use is to select weight. It does not have to reproduce
the dipole-limited LHE shower. The API throws `DeltaRShowerRetry` on an internal retry. MG7 then declines the entire row,
including any other trials for the same row. Thus varying the trial count
can affect the mean at the retry rate. A physical empty shower is an
unmarked trial. Invalid inputs, unsupported particle data and unexpected
shower errors abort generation. Tests cover standard QCD colour flows with
massless incoming quarks through b and gluons, undecayed heavy particles,
and the default MG7 projection. No accuracy claim is made for other
showers, decays, merging, arbitrary BSM states or systematic weights.

## Reproduce the event study

From the MG7 root, [build the driver](README_shower.md#build) as
`./shower_deltar`. The optional Higgs sample needs the
[HC_NLO_X0_UFO model](http://feynrules.irmp.ucl.ac.be/raw-attachment/wiki/HiggsCharacterisation/HC_NLO_X0_UFO.tar.gz)
in `models/HC_NLO_X0_UFO` with the `heft` restriction. The archive used
had SHA-256 `e5f2372f29231b1c2267dda780b8707f18de0303b5f8df08fcafb83c85b018ae`.
The run commands are in `campaign.py`. Pass `--cards-only` to write them
without generating events. Use `--events 3000` for a smoke test.

```sh
T=tests/validation/deltar
D=dev/notes/amcatnlo_deltar
W="$PWD/../deltar-runs"
for proc in dy higgs top jet dyfold; do
    python3 "$T/campaign.py" "$proc" "$W" || exit 1
done
python3 "$T/analyse.py" "$W" "$W/results"
c++ -std=c++17 -O2 -I"$PYTHIA8/include" "$T/scaling.cc" -L"$PYTHIA8/lib" \
    -Wl,-rpath,"$PYTHIA8/lib" -lpythia8 -ldl -o "$W/scaling"
"$W/scaling" "$W/results/alpha.csv"
```

Each benchmark uses the same prescription. The principal DY and Higgs
controls in the note came from a pristine archive of `2acbd0ff6a`.
The script uses mode 0 on this branch. Top, jet and folded controls used
mode 0. The nominal runs predate the addition of the explicit multiplier
ρ, whose default 1 is the original resolution. Event-file headers and
hashes depend on installation paths, card provenance and versions.

Modes in the CSV files are `reference` (Δ), `full` (r=1, η=0),
`ceiling` (r=η=1), `caponly` (r=0, η=1), `half` (r=0.5), `softer` (ρ=0.5)
and `hard` (ρ=2).
The folded runs are `foldref` and `foldnew`. The run `inspect` produces
`closure` and `replay` with common event seeds. Mode 1 appends
`DR1 keep cap` to the event comment. Missing tags mean (1,0), including
the separate virtual stream. The actual weights and scales are unchanged.
`replay.py` lowers only positive SCALUP and directed dipole bounds above
a sampled positive cap. `analyse.py` verifies all unchanged measurements
and multiplies the original weight by `keep` during analysis. This includes
histories whose controlled weight is exactly zero. With the diagnostic
sample generated at r=η=1, the prediction for any (r, η) and fixed trial
settings is `A + r*(keep-1)*A + η*keep*(A_cap-A)`, multiplied by the
original signed weight. Here A and A_cap are measurements on the original
and replayed showers. The ceiling term retains its factor of `keep` even
at r=0 because the diagnostic draw used the residual S weight at r=1.

- `samples.csv` contains counts before any shower rejection, MINT signed
  and absolute estimates I and J, overshoots, live trial counts, hashes
  and shower checks. CPU is the sum of worker times in generation step 2.
  The effective-event proxy uses N(1−2f)². It excludes grid setup,
  envelope training and final showering.
- `bins.csv` contains absolute pb per bin, with flows included in the end
  bins and an absent-jet bin labelled −1. `delta_transfer`,
  `delta_ceiling` and `delta_both` are paired signed differences. Ratios
  in figures divide these by the central closure bin. Their error bars
  use the paired numerator uncertainty with the denominator fixed.
- `closure.csv` compares independent runs against the corresponding
  mode-1 predictions using the fixed-N sample covariance plus the
  fully correlated J error within each sample. The diagnostics ignore
  correlations from channel stratification, grid adaptation and the
  finite MINT envelope. Tests across observables share events.
- `scaling.cc` scans fixed couplings in a standalone trial, including
  values below Pythia's tuning range. Its 50,000 seeds per configuration
  are shared across couplings and cuts. It tests the emission probability
  alone. The hard weight and physical shower are unchanged in production.

## Isolate other sources of negative weights

Use `sources.py` with a separate work directory after the first campaign.
For each process it writes the complete FKS settings and MG commands, then
runs each requested sample with fresh integration. `--cards-only` works
without a generator build. To select a subset, pass e.g.
`--only kfold0 kfoldinspect kfold kfoldsafe` for DY. The following commands
reproduce the complete second study, including the output-shower checks.

```sh
S="$PWD/../deltar-sources"
for proc in dy higgs top; do
    python3 "$T/sources.py" "$proc" "$S" --jobs 8 || exit 1
done
python3 "$T/shower_scales.py" "$W" "$S/scales"
python3 "$T/analyse_sources.py" "$W" "$S" "$S/results"
python3 "$T/replicas.py" "$W" "$S" "$S/replicas" "$S/results/replicas.csv" \
    --generate ./shower_deltar --jobs 12
c++ -std=c++17 -O2 -I"$PYTHIA8/include" "$T/recoil.cc" -L"$PYTHIA8/lib" \
    -Wl,-rpath,"$PYTHIA8/lib" -lpythia8 -ldl -o "$S/recoil"
"$S/recoil" "$S/results/recoil.csv"
```

The default sample has 50,000 events. The generation seed and event
count for every exception are in `sources.py`. Each shower uses the
generation seed plus 22,000. Case names describe the following changes.

| Case | Compared with the first study |
|---|---|
| `v100`, `grid`, `exact` | Set `MinVirtualFraction` to 1, choose `VirtTrickSurrogate=0`, or enable `MCVirtualInS`, respectively. These use the original undamped transfer. |
| `spr`, `fold`, `kl` | Born spreading, (2,2,1) folding, or `MCExplicitKLSum` alone on top of the transfer. |
| `kfold`, `combo` | Sum splitting histories with folding or with Born spreading, respectively. |
| `check`, `mass` | Independent DY repeats with 200,000 or 400,000 events per sample. The second round uses up to 5,000 events per job, as does `kfoldsafe`. |
| `sprrepinspect`, `sprrep` | Repeat the DY Born-spreading comparison at 150,000 events per sample with up to 5,000 events per job. |

Suffix `0` is stock Δ with the same integration choices. Suffix `inspect`
is also Δ but records the alternative weights. The string `safe` in a
case name means the raw-resolution damping factor is on. This is a
configuration label, without any implication of certified accuracy.
All runs here have η=0. Compare a transfer only with a control with the
same folding, spreading and history sum. The original `campaign.py`
switches off `deltar_guard` and `deltar_damping` explicitly to reproduce the historical study.

- `strategies.csv` includes counts by sign and event class, settings,
  generation CPU, separate virtual event counts and actual unweighting
  diagnostics. The column `saved` is the fractional change in required
  downstream event count relative to the original Δ reference, using
  1 − [(1−2f_old)/(1−2f_new)]². It is an inclusive proxy. It assumes
  equal absolute weights and identical processing cost per event.
  For diagnostics, `predicted` is the negative fraction expected after
  transfer and `untagged` counts events without a DR1 tag. The latter
  can include unpaired S events in addition to residual virtual events.
- `strategy_bins.csv` stores signed pb per bin, including each baseline,
  each independent result, diagnostic predictions (`pred_`) and their
  paired differences (`shift_`). `mu_half` and `mu_twice` give differences
  from the original mode-1 Δ shower when multiplying the renormalization
  scale of both showers by 1/2 or 2. Only the validation adapter changes
  these settings. This is a sensitivity test with fixed LHE, matching
  terms and trial law, not a matched scale uncertainty.
- `strategy_checks.csv` uses the same full bin covariance model as
  `closure.csv`. Comparisons to `pred_` test implementation closure.
  Comparisons to `reference` also include genuine prescription shifts.
  The tests share samples. Negative bins stay in the tables and plots.
- `replicas.csv` averages 12 independent per-event-seeded showers per
  input LHE event before estimating covariances. It includes differences
  from the original single shower, plus paired transfer predictions
  and percentages with denominator covariance for diagnostic files.
  No ceiling is replayed. Re-running without `--generate` uses the saved
  CSVs. The published runs used a batch cluster.
- `recoil.csv` tests two configurations of the same backend on three
  fixed Born states. It records first-branch threshold counts, FSR counts,
  retries, and the difference with common random seeds. Only this
  standalone validation adapter selects local FSR recoil. The matching
  terms, production shower and Δr integrand remain unchanged.

### Virtual integration and grid reuse

In `Cards/FKS_params.dat` set the value **below** `#MCVirtualInS` to
`.true.` to put the full finite loop estimate in type 15. The default
is `.false.`. Use all contributions of unmerged pp QCD with Pythia8 and
nominal weights. This applies to ordinary MC@NLO as well as MC@NLO–Δ. The setting is independent of Δr. MINT step 0 trains the normal
grids and any Born-spreading fit with the standard surrogate. Steps 1
and 2 evaluate the loop on the first supported fold and reuse it across
folds. No inverse sampling fraction is applied. There is no type-14
residual event stream. A nonzero `MinVirtualFraction` only adjusts
sampling in the standard split. The zero surrogate setting selects a
grid or polynomial approximation.

The usual MadLoop helicity sampling remains enabled (default threshold 4).
Setting `#NHelForMCoverHels` to `-1` explicitly sums the helicities in
all steps, including the fit before the
nonlinear fold and cancellation choices. Recombination preserves
the nominal inclusive integrand in expectation. It can alter the
association of S starting scales with the finite virtual, and the
distribution of Δr allocations, so check the showered distributions.

Use fresh grids after changing **any** integration option. An `IDE 15`
record identifies step-1 grids trained with the full loop in S. Step 2
rejects a mismatched mode in either direction. Run the negative test
on a completed, unsplit full-virtual channel, for example

```sh
python3 "$T/check_virtual_grid.py" "$S/dy/SubProcesses/P0_uux_emep/GF1.0"
```

This command must be run while the full-virtual grids are still present.
Use a fresh `sources.py dy ... --only exact` output for this test.
For an additional batching check, the published smoke run used
`vector_size=2`, folding (2,2,1), `NHelForMCoverHels=-1`, Δr off, seed
4455 and 3,000 events.

## Cancellations at fixed shower input

These controls in `Cards/FKS_params.dat` act in steps 1 and 2 after
ordinary training. They require a full calculation of unmerged pp QCD
with Pythia8 and nominal unbiased weights, without coupling-order or
contribution-type selections or vetoes. `MCSumVirtualHelicities` and
`MCVirtualInS` work with or without Δ damping. The history options and
extra S copies require Δ. Enable
`#MCExplicitKLSum` and disable `#SeparateFlavourConfigurations` for the
three H options. `MCSumHistoryFlows` also requires fixed-flow subtraction.
Step 2 checks each option against its corresponding step-1 grid marker.
For each FKS key, write `#Key` and its value on **separate lines**.

| Key | Default | Marker | Quantity averaged or combined |
|---|---:|---|---|
| `MCSumVirtualHelicities` | `.false.` | IDE 14 | Sum helicities of the loop after fitting the virtual surrogate. Keep `MCVirtualInS` off to isolate the separate residual. |
| `MCGroupHistoryRows` | `.false.` | IDE 13 | Combine rows in different native luminosity orders when their full written H flavour, owner, fold, momenta, boost, matching tags and coupling agree. |
| `MCSumHistoryFlows` | `.false.` | IDE 12 | Sum only the inner H history flows with positive sampling probability. Keep the outer flow sampled with `#MCSubtractionAtFixedFlow` enabled. |
| `MCHistoryScaleFolds` | 1 | IDE 11 K | Average the internal damping draw over K equal-probability strata with a common random offset for each history and recoil. |
| `MCSFoldCopies` | 1 | IDE 17 K E Y P | Combine K complete sets of S radiation folds at the same flavour, shower-scale slot and resonance class. See the mode-0 study below. |

For `deltar_mode=0`, at fixed inputs to the final shower, replacing a
signed weight by its conditional mean preserves every signed observable
in expectation. Grouping is pointwise. The hidden-flow and scale
integrals keep the outer colour and S/H starting scales. In a region
with only counterevents for some flows, summing can change which record
supplies the LHE coupling metadata. The parton shower here uses its own
coupling. Do not extrapolate this argument to a backend using that
metadata. The loop test assumes the sampled helicity is hidden, a single
Born coupling order and the separate residual with an unchanged fit.
The argument precedes all MINT clipping, numerical rejections and
nonlinear Δr allocation. Folding across S owners with different starts
and moving the virtual into S need separate shower tests.

Run the following from the MG7 root with `T` and `S` as above.
Preserve the generated channel files, including split jobs.

```sh
H="$PWD/../deltar-histories"
for proc in top jet; do
    for tag in helref helsum; do
        python3 "$T/sources.py" "$proc" "$H" --helicity "$tag" || exit 1
    done
done
python3 "$T/analyse_helicities.py" "$H" "$H/results"
python3 "$T/replicas.py" "$H" "$H" "$H/replicas" "$H/results/helicity_replicas.csv" \
    --helicity --generate ./shower_deltar
for tag in kref row slice ksafeaudit; do
    python3 "$T/sources.py" dy "$H" --history "$tag" || exit 1
done
for tag in kref row flow rowflow rowflowslice rowflowsafe ksafeaudit; do
    python3 "$T/sources.py" top "$H" --history "$tag" || exit 1
done
python3 "$T/sources.py" higgs "$H" --history ksafeaudit
python3 "$T/analyse_histories.py" "$H" "$H/results"
python3 "$T/analyse_paired.py" "$H" "$S" "$H/results"
python3 "$T/replicas.py" "$S" "$S" "$H/replicas" "$H/results/kfoldinspect_replicas.csv" \
    --kl kfoldinspect --generate ./shower_deltar
python3 "$T/replicas.py" "$S" "$H" "$H/replicas" "$H/results/ksafeaudit_replicas.csv" \
    --kl ksafeaudit --generate ./shower_deltar
G="$H/top_rowflowslice/SubProcesses/P0_gg_ttx/GF1.0"
python3 "$T/check_history_replay.py" "$G"
for key in MCGroupHistoryRows MCSumHistoryFlows MCHistoryScaleFolds; do
    python3 "$T/check_virtual_grid.py" "$G" --option "$key" || exit 1
done
```

The helicity exports share a seed. The analysis checks fitted VSU
records and reports differences without assuming independent errors.
The DY row test requires identical events in order. The independent top
comparisons include full bin covariances within each histogram. The
replay check compares entire event records between recording and
replaying the same width. Width 1 also checks that disabling the
diagnostic output leaves the events unchanged.

`ksafeaudit` measures two **separate** changes at the same mode-1
points. After writing the event, the scalar diagnostic regroups the
remaining H rows. It records the point's signed sum divided by absolute
sum s and fraction of absolute weight removed l. Holding the signed
integral fixed gives a drop in negative fraction of
`mean(s) * mean(l) / (2 * (1 - mean(l)))`. The alternative transfer alone
uses the event's retained weight in the denominator and numerator of
the sign fraction. Both error estimates include covariance. The paired
histograms test transfer against independent `kfoldsafe` production.
The estimates should not be added since grouping changes the overlap.

## Validate unweighting in the tails

`--history` enables `MG7_MINT_AUDIT=1` for scalar generation only.
Each channel records the stream and accepted point's absolute weight
divided by its **pre-veto** bound U. Match these rows to the shuffled
LHE by the complete event contents. Reconcile counts with the logs.
For the observed mixture of channels and streams, the diagnostic weight
is `r/mean(r)` within each stream of each channel, with
`r = max(1, f/U)`. Split jobs with identical grids are pooled.
The reported shifts use the difference of the ratio and original mean,
including their covariance. This is an asymptotic diagnostic. It cannot
recover unsampled tails or account for errors in the stream mixture.
Singletons contribute no estimate of missing weight. The event files
and nominal results are unchanged.

`MCVirtualEnvelopeFactor` in the FKS card multiplies the flat generation
bound for separate virtual residuals. Set a finite value ≥ 1. It has no
effect with `MCVirtualInS` enabled. Its default 1 reproduces the
original sampler. A larger factor adds generation cost. It leaves the
proposals, relative stream counts, fits and integration grids unchanged.
It cannot fix overshoots of the nonvirtual stream. This generation-only
setting needs no grid retraining. Verify the printed value and the
remaining overshoots in the step-2 logs.

`#MCOrdinaryEnvelopeFactor` followed by a finite number ≥ 1 on the next
line scales the ordinary S/H product bound, including Born-only generation.
It has the same default 1 and grid-reuse rules. A constant multiplier leaves
the distribution of proposed cells fixed. The accepted distribution changes
if a point previously clipped has more room under the larger bound. Check
both streams separately. The fixed-grid ordinary tests below use a factor 8.

The following validation uses private sibling directories for step 2.
It requests only virtual residuals by zeroing the nonvirtual absolute
integral in copies of the grids. For each bound it generates four
independent streams of 500 events and showers them with the parent
settings. Each sign is normalized with the **original** step-1 absolute
residual of that channel. Errors condition on this integral. The
temporary LHE header is for shower initialization only. Its mixed
normalization is inapplicable to these selected events.

In the virtual tables, `pb` is the directly sampled signed bin and
`estimate_pb` is the within-channel ratio estimate. `target_error_pb`
records the common step-1 normalization uncertainty separately. Compare
bound choices within a channel. For a cross-check, `check_pb` estimates
the absolute integral directly from the constant bound U and acceptance
probability. For N successes in T proposals it uses
`U * (N-1)/(T-1) * mean(r)`. The approximate error includes both
acceptance and accepted-weight fluctuations. This check leaves the
normalization of the reported bins unchanged. Use `--process` to select
other observable sets and `--reuse` to analyse saved virtual events.

```sh
for tag in rowflow rowflowsafe; do
    case "$tag" in
        rowflow) channel=GF3.0_1; seed=53000 ;;
        rowflowsafe) channel=GF2.0_1; seed=54000 ;;
    esac
    python3 "$T/check_virtual_envelope.py" \
        "$H/top_$tag/SubProcesses/P0_gg_ttx/$channel" "$H/observables/top_$tag.lhe" \
        ./shower_deltar "$H/test_$tag" --seed "$seed" || exit 1
    cp "$H/test_$tag/virtual.csv" "$H/results/virtual_$tag.csv"
done
python3 "$T/check_virtual_envelope.py" \
    "$H/top_ksafeaudit/SubProcesses/P0_gg_ttx/GF2.0_1" "$H/observables/top_ksafeaudit.lhe" \
    ./shower_deltar "$H/test_card" --events 16 --check-card
```

The last check compares scaling the bound in the grid copy with setting
the FKS parameter using identical seeds. Both the full event records
and pre-veto ratios must agree byte for byte. The example channels are
the ones with the largest virtual excesses in this study. When the job
split changes, select the corresponding generated directory from
`SubProcesses/nevents_unweighted`.

## Guarded profiles and the origin of the signs

Run from the MG7 root with the driver built as `./shower_deltar`. Use
fresh directories with space for the individual channel events. Each
case gets its own export. These switches enable `MG7_MINT_AUDIT=1` in
the scalar generator. The first loop compares the two profiles, followed
by tests of grouping and helicity summation (`hidden`), also putting the
full loop in S (`combined`), then also spreading the Born (`distributed`).
The `run` suffix means mode 2. The two confirmation samples have 200,000
events apiece with the loop in S and no spreading. The starting-scale
variations change MG7 matching and retrain the grids.

```sh
set -e
T=tests/validation/deltar
P="$PWD/../profile-runs"
C="$PWD/../combined-runs"
F="$PWD/../confirm-runs"
B="$PWD/../jet-boundary"
U="$PWD/../historical-runs"
for proc in dy higgs top jet; do
    for tag in guardinspect symminspect guarded symmetric; do
        python3 "$T/sources.py" "$proc" "$P" --profile "$tag"
    done
    n=50000
    if [ "$proc" = jet ]; then n=10000; fi
    for tag in hidden combined distributed combinedrun distributedrun; do
        python3 "$T/sources.py" "$proc" "$C" --combined "$tag" --events "$n"
    done
done
for tag in repinspect repdirect; do
    for proc in top jet; do
        python3 "$T/sources.py" "$proc" "$F" --confirm "$tag"
    done
done
for tag in startdown startup; do
    python3 "$T/sources.py" top "$F" --start "$tag"
done
python3 "$T/analyse_guarded.py" "$P" "$P/results"
python3 "$T/analyse_combined.py" "$C" "$P" "$C/results" \
    --process dy higgs top jet --confirm "$F" --confirm-jet "$F"
python3 "$T/analyse_start.py" "$F" "$F/results"
```

The two profile diagnostics share events, shower seeds and starting
scales. Only the diagnostic coefficients differ. Each direct run has an
independent seed. `guarded_fractions.csv` gives fractions, paired drops
and the estimated downstream saving. `guarded_bins.csv` includes signed
bin integrals in pb and conditional estimates of missing weight from
overshoots. `combined_step_bins.csv` compares adjacent settings. We keep
the absolute normalization. Distributions share events, so their test
statistics cannot be added as independent.

### Trace a selected event back to its contributions

`trace_signs.py` builds a private scalar export, replays each generation
channel and verifies the LHE records before writing `trace.npz`. Use
one trial per row and η=0. The optional `--proposals` adds a second
observer before the rejection decision. For a DY + jet Born, the script
uses the native cut flags and history indices. It leaves the single
emitted-parton LHE diagnostics blank.

```sh
for proc in dy higgs top jet; do
    for tag in guardinspect symminspect guarded symmetric; do
        python3 "$T/trace_signs.py" "$P/${proc}_$tag" "$P/traces/${proc}_$tag" --proposals
    done
    python3 "$T/trace_signs.py" "$C/${proc}_distributedrun" \
        "$C/traces/${proc}_distributedrun" --proposals
done
for tag in repinspect repdirect startdown startup; do
    python3 "$T/trace_signs.py" "$F/top_$tag" "$F/traces/top_$tag" --proposals
done
python3 "$T/analyse_signs.py" "$P/traces" "$P/observables" "$P/observables" \
    "$P/signs" --guarded --include-jet --audit
python3 "$T/analyse_signs.py" "$C/traces" "$C/observables" "$C/observables" \
    "$C/signs" --combined --audit
python3 "$T/analyse_signs.py" "$F/traces" "$F/observables" "$F/observables" \
    "$F/signs" --start --audit
for tag in repinspect repdirect; do
    python3 "$T/trace_signs.py" "$F/jet_$tag" "$F/traces/jet_$tag" --proposals
done
python3 "$T/analyse_signs.py" "$F/traces" "$F/observables" "$F/observables" \
    "$F/jet-signs" --jet-confirm --audit
python3 "$T/analyse_proposals.py" "$F" "$F/traces" "$F/jet-signs/proposals.csv" \
    jet_repinspect jet_repdirect --cuts
```

Use a separate destination for each trace study. The 50,000-event jet
confirmation uses full helicities, grouping, loop in S, Born spreading
and an ordinary envelope factor of four. In its proposal table,
`bound=1` uses that actual inflated bound. The `ideal` row restores the
sampled excesses. The jet-only run does not write the single-parton
`sign_kinematics.csv`. In samples with a unique extra parton,
`h_near_beam / all_h_near_beam` is the H negative fraction at
|cos θ*| > 0.9 in the real partonic centre-of-mass frame.

To audit the earlier undamped sample including the 29 negative Higgs
events, point `$S` to the original source study containing the three
`kfold` files. The rerun uses the historical choices explicitly. Require
the original event sequence, allowing the added settings in the header.

```sh
for proc in dy higgs top; do
    MG7_MINT_AUDIT=1 python3 "$T/sources.py" "$proc" "$U" --only kfold
    python3 "$T/trace_signs.py" "$U/$proc" "$U/traces/${proc}_kfold"
done
python3 "$T/analyse_signs.py" "$U/traces" "$U/observables" "$U/observables" \
    "$U/signs" --undamped "$S/observables" --audit
```

The archive prefixes these outputs with `guarded_`, `combined_`,
`start_` or `undamped_`. `origins.csv` separates the true virtual stream
from ordinary S. `composition.csv` gives mutually exclusive tests. On H
classify jet-cut failures before comparing each group of native
counterterms to the full real contribution. The sister of the inner
history labels each group. It need not be the outer event owner. On S
compare the radiation terms with and without a change of incoming
flavour to the Born-like subtotal. A gluon splitting in the final state
can preserve both incoming flavours. Removing any term or restoring
each recorded nonzero Δ to one is a sign diagnostic only. Histories
with Δ exactly zero are censored.

`migration.csv` breaks out losses at the generation cut. The S rows can
contain several folds. Their cut flags overlap the flavour classification.
`hard_shares.csv` separates unresolved damping, absence of a mark and
their intersection. In mode 1 divide sums of retained contributions by
the sum of retentions for a residual composition. In mode 2 the event law
already includes retention. Never apply it twice. `sign_audit.csv` uses
the accepted-event estimate above and checks every trace stream label.

### Generation cuts and post-shower selections

Generate the jet controls with fresh grids. All jets entering the output
analysis use the same anti-kT definition. Vary only the generation cut or
radius. Place the nominal repeats for `symmetric` and `symminspect` in
the same replica directory as the boundary tests.

```sh
J="$PWD/../jet-repeats"
mkdir -p "$J"
for tag in cut10 cut20 radius4; do
    python3 "$T/sources.py" jet "$B" --boundary "$tag"
    python3 "$T/trace_signs.py" "$B/jet_$tag" "$B/traces/jet_$tag" --proposals
done
for tag in symminspect symmetric cut10 cut20 radius4; do
    case "$tag" in
        symminspect|symmetric) base="$P" ;;
        *) base="$B" ;;
    esac
    python3 "$T/replicas.py" "$base" "$base" "$J" "$J/${tag}_nominal.csv" \
        --jet-cut "$tag" --generate ./shower_deltar
done
for choice in half twice lower higher; do
    python3 "$T/replicas.py" "$P" "$P" "$J" "$J/symminspect_$choice.csv" \
        --jet-cut symminspect --scale "$choice" --generate ./shower_deltar
done
python3 "$T/analyse_boundary.py" "$P" "$P/traces" "$B" "$B/results" --replicas "$J"
```

The selection study averages 12 showers per event before estimating errors.
Results for `symminspect` include both original Δ (prediction 0) and the
mode-1 replay of symmetric Δr (prediction 1). The direct runs have a single
entry per region. `totalH`, `totalOrdinaryS` and `totalV` count both signs
and sum to `selected`. For each class divide its negative count by its own
total to obtain the within-class negative fraction. A zero denominator means
the class is empty. `totalCutH` is the subset of H with only counterterms
after a failed jet cut. Its negative count is `cutH`. Subtract these two
columns from `totalH` and `negH` respectively to isolate the rest of H.
Inclusive counts are exact for generated samples. Selected counts can be
fractional because each event contributes its mean acceptance over the
twelve showers. The original hard signs stay fixed.

```sh
Q="$PWD/../selection"
mkdir -p "$Q"
for tag in symminspect symmetric; do
    python3 "$T/analyse_selection.py" "$P" "$P/traces" "$J" "$Q/${tag}_jet.csv" \
        --run "$tag" --process jet
done
python3 "$T/analyse_selection.py" "$P" "$P/traces" "$Q/repeats" "$Q/symminspect.csv" \
    --run symminspect --process dy higgs top --reuse "$H"
python3 "$T/analyse_selection.py" "$P" "$P/traces" "$Q/repeats" "$Q/symmetric.csv" \
    --run symmetric --process dy higgs top --generate ./shower_deltar
python3 "$T/analyse_selection.py" "$C" "$C/traces" "$Q/repeats" "$Q/distributedrun.csv" \
    --run distributedrun --generate ./shower_deltar
python3 "$T/analyse_selection.py" "$U" "$U/traces" "$Q/repeats" "$Q/kfold.csv" \
    --run kfold --process dy higgs top --generate ./shower_deltar
```

`$H` contains the earlier `ksafeaudit` exports and replicas. Reuse requires
event identity after dropping the diagnostic coefficient. To generate new
seeds replace `--reuse "$H"` with `--generate ./shower_deltar`. The six
tables are concatenated with one header for `selected_signs.csv`.

### All proposals and fixed-grid generation checks

The proposal audit separates choosing a flavour row from hit-or-miss
clipping. It uses every attempted point including rejects. Keep the
original strata and split counts fixed. Each block ends at a hit. A
single accepted event per stratum cannot constrain a sampling error.

```sh
python3 "$T/analyse_proposals.py" "$P" "$P/traces" "$P/results/proposals_jet.csv" \
    jet_symminspect jet_symmetric --cuts
python3 "$T/analyse_proposals.py" "$P" "$P/traces" "$P/results/proposals_guarded.csv" \
    jet_guarded --cuts
python3 "$T/analyse_proposals.py" "$B" "$B/traces" "$B/results/proposals_boundary.csv" \
    jet_cut10 jet_cut20 jet_radius4 --cuts
python3 "$T/analyse_proposals.py" "$F" "$F/traces" "$F/results/proposals_top.csv" \
    top_repinspect top_repdirect
mkdir -p "$F/choice"
python3 "$T/check_row_sampling.py" "$F/top_repdirect" "$F/traces/top_repdirect/replay" \
    "$F/choice/selection_top.csv" --generate 60 120 180
for tag in symminspect symmetric cut20; do
    base="$P"
    if [ "$tag" = cut20 ]; then base="$B"; fi
    mkdir -p "$base/bounds/$tag"
    python3 "$T/check_envelopes.py" "$base/jet_$tag" \
        "$base/bounds/$tag/bound_check_$tag.csv" \
        --generate "$base/traces/jet_$tag/replay"
done
```

The top selection control also works with a separate `--proposals
--totals-only` replay. Never request `--cuts` for that observer.
`check_envelopes.py` uses private copies and an independent seed for
the raised bound. The unit run must reproduce every original event
and MINT audit file. The test raises **both** the ordinary
and the virtual factors in local FKS cards. The input export must support `MCOrdinaryEnvelopeFactor`.

### Combining full S fold sets at fixed shower labels

To try `MCSFoldCopies` use Δr mode 0, enable `FKSExplicitSum` and
`MCSubtractionAtFixedFlow`, and keep `SeparateFlavourConfigurations`
false. The same full nominal pp QCD Δ restrictions apply. K=1 turns
the algorithm off. Set K=2 or 4 with K times the energy fold count E
a divisor of 8. With energy, polar and azimuthal counts E,Y,P, changing
any of K,E,Y,P requires fresh integration. Only K>1 writes `IDE 17`.

Each copy covers a stratum of the energy coordinate. The K strata
exhaust the original cells with their original marginal weights. Share
the outer flow and scale variates. For each copy c, compute its signed
flavour weights U, its original probabilities p of the scale slots and
g of the parent classes. Sum U × p × g over c before taking the absolute
value at fixed labels. Averaging U then choosing a scale from the new
sums generally changes the shower law. A failed copy can remove the
whole point. Check rejection counters and clipping in every run.

```sh
K="$PWD/../copy-runs"
for proc in dy higgs top jet; do
    tags="scbase sc2"
    if [ "$proc" = dy ]; then tags="$tags sc4 fold4 fold8"; fi
    for tag in $tags; do
        python3 "$T/sources.py" "$proc" "$K" --copies "$tag"
    done
done
python3 "$T/analyse_copies.py" "$K" "$K/results" --process dy higgs top jet
```

`scbase` uses two energy folds, `sc2` and `sc4` add copies. `fold4`
and `fold8` increase ordinary folding instead. `copies_paired.csv` uses
proposal weights and the observed channel and stream mixture. Keep
the ordinary-only and full estimators distinct. `copies_samples.csv`
contains the independently generated counts. To check a completed step-2
channel use `check_virtual_grid.py CHANNEL --option MCSFoldCopies`.
Use `check_deltar_grid.py CHANNEL` to test IDE 16.

### Conditional weak-coupling and shower-scale tests

Here `$H` denotes the separate `ksafeaudit` exports in the KL study above,
including their nominal replicas. For a new campaign set `H` to a fresh
directory and generate those three controls and replicas once. The controls
are diagnostic mode 1 without the guard. The table `threshold_case.csv`
records where the guard raises the effective cut. The probes hold hard
kinematics, PDFs, Δ tables and the sampled partners fixed.

```sh
mkdir -p "$P/weak" "$P/variations" "$P/results"
c++ -std=c++17 -O2 -I"$PYTHIA8/include" "$T/conditional_scaling.cc" \
    -L"$PYTHIA8/lib" -Wl,-rpath,"$PYTHIA8/lib" -lpythia8 -ldl \
    -o "$P/conditional_scaling"
for proc in dy higgs top; do
    tag="${proc}_ksafeaudit"
    python3 "$T/trace_signs.py" "$H/$tag" "$H/traces/$tag"
    case "$proc" in
        dy)    repeats=1024; offset=10000000 ;;
        higgs) repeats=4096; offset=20000000 ;;
        top)   repeats=512;  offset=30000000 ;;
    esac
    "$P/conditional_scaling" "$H/traces/$tag/negative_borns.dat" \
        "$P/weak/${proc}_0.csv" "$repeats" "$offset"
done
python3 "$T/analyse_coupling.py" "$H/traces" "$P/weak" \
    "$P/results/conditional_coupling.csv" --threshold-rows "$P/results/threshold_case.csv"
for choice in half twice lower higher; do
    python3 "$T/replicas.py" "$H" "$H" "$P/variations" "$P/results/$choice.csv" \
        --kl ksafeaudit --scale "$choice" --generate ./shower_deltar
done
python3 "$T/analyse_profiles.py" "$H" "$H/traces" "$P" "$H/replicas" \
    "$P/variations" "$P/results" --small-scales "$P/variations" --check-symmetric
```

The scale factors 0.5, 2, 0.9 and 1.1 multiply the output shower
renormalization scale. Its squared-scale settings receive their squares.
These tests do not vary the matching scale. Only the linear and symmetric
guarded profiles were implemented and independently unweighted here. The
other profiles in `profiles.csv` are algebraic tests on the same events.
The paired errors average repeats within each LHE event first.

### Independent radiation and remnant diagnostics

* [Signed weak-coupling response](weak_response/README.md) varies only the
  auxiliary Pythia coupling on the top `symminspect` trace. It also checks
  original seeds, independent seed blocks, joint fit residuals and sensitivity
  to the fit window. The output shower and hard weights remain fixed.
* [Soft-current probe](soft_current/README.md) uses the native inverse maps
  for top pairs and DY. It compares the real soft limit with the competing
  kernels for each Born point, independently of PDF weighting. The numerical
  guard at ξ below 10⁻⁶ is outside the scan.
* [DY remnant replay](remnant/README.md) averages the finite flavour-changing
  type-5 term in the radiation coordinates, with its factorization logarithm.
  Dropping the term is a deliberately biased check. The replay leaves events
  untouched. Averaging can change the scale choice, so this is a diagnostic
  before Δr, separate from the exact conditional copy study.
* [Soft-angular response](soft_response/README.md) records both the S
  compensation and the H change on all top proposals. It changes no shower
  kernel. The raw counterterm rescaling would leave an unmatched first-order
  contribution to differential distributions.
* [Angular histories](soft_response/crossing/README.md) compare the
  multiplier on forward S and inverse H calls at the same point.
  [DY + jet](soft_response/jet/README.md) covers a massless final-state
  parton and generation-cut failures.
* [Shower response](soft_response/veto/README.md) compares ordinary
  continuation, a single fresh shower and an event-level Born fraction.
  It also describes the independent hard and shower seeds. These are
  private validation builds with stable tops.

## Fast checks and report

```sh
python3 -m pytest -q tests/unit_tests/various/test_deltar_card.py "$T"
gfortran -O2 -fcheck=all -J"$W" Template/NLO/SubProcesses/deltar_pairing.f90 \
    "$T/pairing.f90" -o "$W/pairing"
"$W/pairing"
python3 "$T/toy.py" --out "$W/toy"
for script in first_figures first_infrared first_weak first_shapes
do
    python3 "$D/$script.py" || exit 1
done
typst compile "$D/amcatnlo_deltar.typ" "$W/amcatnlo_deltar.pdf"
```

The loop and the Typst command rebuild the published figures and PDF using the
archived tables in `$D/data`. To report a new campaign, replace the
tables with your results and update the numerical discussion in the source.
The scripts here were written for event files in which all events have the
same |weight|. `analyse_boundary.py`, `local_emission/distributions.py` and
`local_emission/benchmark_signs.py` count negative events and do not add up
their weights. Do not use these numbers for event files made with
`keep_overweight = True`.
The v009 toy model is an unpublished working note outside this repository.
The two-leg prescription and quadrature are self-contained in `toy.py`.
