# MC@NLO-Δr validation

See the [implementation note and plots](../../../dev/notes/amcatnlo_deltar/amcatnlo_deltar.pdf).
The generator implements the **forward-trial variant**. The common-real
prescription from the two-leg model is a separate quadrature test.

## Build

Use a C++17 compiler, gfortran, GNU Make and Python with NumPy, SciPy,
Matplotlib and pytest. Build Pythia in a sibling directory of MadGraph7.
The hook lives in the [Pythia feature branch](https://github.com/ValentinHirschi/pythia8/tree/mcatnlo_deltar).
The release history is imported directly from GitLab.

```sh
git clone -b mcatnlo_deltar https://github.com/ValentinHirschi/pythia8.git
cd pythia8
git checkout 6d21bfea0ab1c95b0963bd8820d446e1df6c7bc5
./configure
make -j8
export PYTHIA8="$PWD"
export DELTAR_PYTHIA8="$PYTHIA8"
export PYTHIA8DATA="$PYTHIA8/share/Pythia8/xmldoc"
cd ../MadGraph7
```

Use these variables on the generation workers too. Leave `DELTAR_PYTHIA8`
unset to build MG7 without the trial library. Rebuild the process when
changing the backend. Generate a fresh output when changing the run-card
schema. The Pythia branch contains two stand-alone tests with build commands
in `examples/README-DeltaR.md`. Ordinary LHE showering needs no plugin.

## Switches and limitations

Start from `mcatnlo_delta = True`, `parton_shower = PYTHIA8`, `ickkw = 0`,
`reweight_scale = False`, `reweight_pdf = False` and `store_rwgt_info = False`.
Use unmerged pp QCD NLO+PS with fixed colour flow and nominal weights.
The explicit KL sum is optional. Each grouped H event is paired using the
outer sector and luminosity row used by the LHE writer. Rerun the integration when changing a setting.

| Run-card key | Default | Effect |
|---|---:|---|
| `deltar_mode` | 0 | 0 leaves stock matching untouched. 1 samples Δ and writes diagnostic coefficients. 2 changes the unweighting measure. |
| `deltar_strength` | 1 | Fraction r in [0,1] of the marked overlap to cancel. Zero disables the transfer alone. |
| `deltar_cap` | 0 | Fraction η in [0,1] of the unmarked allocation to shower at the lower start. Zero disables this change alone. |
| `deltar_qfactor` | 1 | Positive multiplier ρ of the resolution before applying the 3 GeV floor. Affects both terms. |
| `deltar_trials` | 1 | Number of independent marks averaged **after** allocating the overlap, shared among all hard partners of a row. |
| `deltar_damping` | True | Multiply both allocated shares by min(1, k/Q) using the raw real resolution and S start. False recovers the first campaign. |

Both controls can be varied independently. The transfer uses r times the
marked share, the ceiling uses η times the complementary share. Their sum
cannot exceed the original allocation. Set both to zero to recover Δ, or
set `deltar_mode = 0` to bypass the interface entirely.

The auxiliary forward trial has its own fixed, documented settings. It
uses the sampled Born, colour flow and scalar S start before LHE mass
reshuffling. Its only use is to select weight. It does not have to reproduce
the dipole-limited LHE shower. A Pythia retry declines the entire row,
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
sets `deltar_damping=False` explicitly to reproduce the historical study.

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
  CSVs. The published runs used the gratis account on UBELIX.
- `recoil.csv` tests two configurations of the same backend on three
  fixed Born states. It records first-branch threshold counts, FSR counts,
  retries, and the difference with common random seeds. Only this
  standalone validation adapter selects local FSR recoil. The matching
  terms, production shower and Δr integrand remain unchanged.

### Virtual integration and grid reuse

In `Cards/FKS_params.dat` set the value **below** `#MCVirtualInS` to
`.true.` to put the full finite loop estimate in type 15. The default
is `.false.`. Use all contributions of unmerged pp QCD Δ with nominal
weights. The setting is independent of Δr. MINT step 0 trains the normal
grids and any Born-spreading fit with the standard surrogate. Steps 1
and 2 evaluate the loop on the first supported fold and reuse it across
folds. No inverse sampling fraction is applied. There is no type-14
residual event stream. A nonzero `MinVirtualFraction` only adjusts
sampling in the standard split. The zero surrogate setting selects a
grid or polynomial approximation.

The usual MadLoop helicity sampling remains enabled. Setting
`NHelForMCoverHels=-1` explicitly sums the helicities before the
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
ordinary training. All require nominal unmerged pp QCD Δ. The three H
options require `MCExplicitKLSum=.true.` with combined flavour rows.
Step 2 checks each option against its corresponding step-1 grid marker.

| Key | Default | Marker | Quantity averaged or combined |
|---|---:|---|---|
| `MCSumVirtualHelicities` | False | IDE 14 | Sum helicities of the loop after fitting the virtual surrogate. Keep `MCVirtualInS` off to isolate the separate residual. |
| `MCGroupHistoryRows` | False | IDE 13 | Combine rows in different native luminosity orders when their full written H flavour, owner, fold, momenta, boost, matching tags and coupling agree. |
| `MCSumHistoryFlows` | False | IDE 12 | Sum only the inner H history flows with positive sampling probability. Keep the outer flow sampled with `MCSubtractionAtFixedFlow=.true.`. |
| `MCHistoryScaleFolds` | 1 | IDE 11 K | Average the internal damping draw over K equal-probability strata with a common random offset for each history and recoil. |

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
bound for separate virtual residuals. Its default 1 reproduces the
original sampler. A larger factor adds generation cost. It leaves the
proposals, relative stream counts, fits and integration grids unchanged.
It cannot fix overshoots of the nonvirtual stream. This generation-only
setting needs no grid retraining. Verify the printed value and the
remaining overshoots in the step-2 logs.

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

## Fast checks and report

```sh
python3 -m pytest -q tests/unit_tests/various/test_deltar_card.py "$T"
gfortran -O2 -fcheck=all -J"$W" Template/NLO/SubProcesses/deltar_pairing.f90 \
    "$T/pairing.f90" -o "$W/pairing"
"$W/pairing"
python3 "$T/toy.py" --out "$W/toy"
python3 "$D/plot.py"
typst compile "$D/amcatnlo_deltar.typ" "$W/amcatnlo_deltar.pdf"
```

The last two commands rebuild the published figures and PDF using the
archived tables in `$D/data`. To report a new campaign, replace the
tables with your results and update the numerical discussion in the source.
The two-leg quadrature uses the supplied v009 note, sections 6–8, with
the formula documented at the start of `toy.py`.
