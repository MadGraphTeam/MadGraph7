# Replaying the Drell–Yan low-recoil tests

See [the derivation, numerical results and limitations](../../../../../dev/notes/dy_low_recoil.md). The scope is the recoil of the complete lepton pair in unmerged Drell–Yan. The reference is MC@NLO–Δ. In the file names, `shape2` means the second analytic profile on the **restored ISR term** in Δr, while `livedeep` uses the same physics settings with the profile off. The configuration is specified below.

## Read the archived events as signed bin counts

From the MadGraph7 checkout, with Python, NumPy, SciPy and pytest available, run

```sh
L=tests/validation/deltar/local_emission
P=$L/dy_lowpt
out=$(mktemp -d)
python3 -I "$P/study.py" "$out"
python3 -I "$P/handoff_steps.py" "$out/components.csv"
python3 -I "$P/paired_grid.py" "$out/paired.csv"
python3 -I "$P/balance_summary.py" "$out/balance.csv"
python3 -I "$P/floor_response.py" "$out/arrivals.csv"
python3 -I "$P/figures.py" "$out/low_recoil.html"
python3 -m pytest -q "$P"
```

Open `low_recoil.html` locally. The page contains the numbers and requires no network access. It separates the point mass at zero from the positive recoil spectrum. Change the PDF control, rapidity region and ordinate to inspect the same comparison with different denominators.

* `evidence/inputs.json` and `counts.csv` give the metadata, absolute integrals and positive-plus-negative counts $n_i$, with $n_i^-$ stored separately. For $N$ events of equal absolute weight, the bin integral is $J(n_i-2n_i^-)/N$. Bin errors include the common uncertainty on $J$ and the multinomial counting covariance. The two methods use independent samples except for the explicitly paired controls. `intersections.csv` retains event overlap information for changes of the shower grid.
* `study.py` writes the signed rates and contrasts. `handoff_steps.py` computes the same contrast from each event class with a common inclusive reference and checks the full covariance. The primary contrast uses the neighbouring logarithmic bins about 1 GeV. `boundary/` gives one-sided fits to the unbinned signed density and bounds on how much weight can be moved by the lowest starting scales. `holdout.md` records the prediction before reading the final D2 sample.
* `rates.csv` and `signs.csv` at the root of the archive give integrals, MINT bound information, raw class counts and generation-trial estimates. The conditional error on a count holds the accepted proposals fixed. It concerns the choice of class and sign. The trial error instead includes rejected points and the channel integral errors.
* `survival.csv` uses identical Born inputs. `handoff/` tracks the projected NLO weight, empty probability, debits and subsequent shower. `crossing/` compares each signed event before and after the shower crosses a specified scale. `headroom/` varies the Pythia trial overestimate. `transfer/` measures changes in signed and absolute weights before and after showering.
* `weak/` checks the leading real coefficient and scaling with the coupling. `linear/` compares independent hard and shower first-order coefficients. `diagnostic/` stores selected aggregates from the independent Born-rate, signed-replay and floor tests. These auxiliary tables and the conditional fits are summaries. They cannot be reconstructed from the binned recoil counts alone.
* `sha256.json` covers every archived input except itself. `test_evidence.py` checks hashes, sum rules, metadata and the principal numerical conclusions. No generated event files, executable or PDF grid are bundled.

## Generate the comparison

The raw workflow below assumes the sibling MG7 and Pythia checkouts, compiled Pythia with the MG7 additions, the FastJet libraries used by [the continuation driver](../continuation/README.md), and a configured MG7 NLO environment. The shell examples start one directory above MadGraph7. Use a fresh work directory. Private instrumentation works on copies and can require several GB per export. The single-case run and the full archive campaign have different costs.

```sh
export MG7_MINT_AUDIT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
M=$PWD/MadGraph7
L=$M/tests/validation/deltar/local_emission
P=$L/dy_lowpt
W=$PWD/local_radiation
D=$W/dy_deep
R=$W/runs
mkdir -p "$R" "$D/core" "$W"/{mass,obs,measurements,build}

(cd "$M" && python3 -I "$L/generate.py" "$R/dy_shape2" dy \
    --mode 3 --jobs 4 --events 900000 --seed 135333 --split 5300 \
    --ordering 2 --common-ceiling --pt0 2 --folds 2 --isr-cover \
    --kernel 2 --isr-restore --hf-guard --evolution 3 --isr-shape 2)

python3 -I "$L/signs.py" --out "$W/measurements/deep_shape2" dy_shape2="$R/dy_shape2"
python3 -I "$L/continuation/mass_replay.py" "$R/dy_shape2" "$W/mass/dy_shape2" --jobs 4
python3 -I "$L/continuation/run.py" "$R/dy_shape2/Events/first/events.lhe.gz" \
    --out "$W/obs/dy_shape2" --build-dir "$W/build" --seed 356951 --event-seeds \
    --mass-replay "$W/mass/dy_shape2/selected.csv"
python3 -I "$P/recoil.py" "$W" "$D/core" dy_shape2
```

The C++ continuation driver records ISR and FSR evolution. `mass_replay.py` recovers the scales before and after the LHE mass adjustment with a fixed-seed replay. For the Δ reference use `--mode 0 --folds 2` with Δ enabled, as in `generate.py` without `--standard`. Apply the signs and shower workflow to each run, replacing both the run and output tags. Run the mass replay and pass its CSV only for mode 3. The event-seed switch is needed for paired controls. The Python and Fortran settings default to **shape 0**. An effective shape requires `deltar_isr_restore = True`, positive `deltar_pt0`, remnant survival and projection off. The effective floor must lie below the regulator. For these samples the active window is 1–2 GeV in the evolution variable, or 0.5–2 GeV in the lower-cutoff check. No profile is applied to the shower below the floor. Reintegrate when changing a profile. The IDE 18 row records it from version 8 onwards.

### Primary runs

All use `--folds 2`. Numbers in the table are the `--events`, generation seed, shower seed and `--split` values. Tags omit the common `dy_` prefix. The following groups specify the rest of the physics options.

* A uses `--mode 3 --kernel 1` with beam transverse ordering. P adds `--pt0 2 --project` to A. R adds `--pt0 2 --isr-restore` to A. E adds `--ordering 2 --common-ceiling` to R.
* N uses the `shape2` command above without `--isr-shape`. N1 and N2 set that option to 1 or 2. A suffix h changes `--cut` to 0.5. A suffix p replaces `--isr-restore` with `--project` and omits the shape.
* G changes N to `--evolution 1 --born-scales`, followed by `same_grid.py` on the **prepared** private export. G2 and Gp use the same suffixes. The grid modification is for the diagnostic only. `grid_replay.py` then varies the continuation for fixed LHE files.

| Tag | Setup | Events | MG seed | Shower seed | Split |
|---|---|---:|---:|---:|---:|
| refdeep | Δ | 900000 | 135120 | 636891 | 7800 |
| igo | A | 250000 | 135100 | 1078091 | 5200 |
| igp | P | 250000 | 135101 | 1078092 | 5200 |
| igr | R | 250000 | 135102 | 1078094 | 5200 |
| igc | E | 250000 | 135103 | 1078079 | 5200 |
| livedeep | N | 770000 | 135121 | 3882738 | 5200 |
| shape1 | N1 | 440000 | 135337 | 356950 | 5300 |
| shape2 | N2 | 900000 | 135333 | 356951 | 5300 |
| qhalf | Nh | 250000 | 135110 | 2907204 | 5200 |
| shapehalf | N2h | 450000 | 135335 | 2417884 | 5300 |
| psproj | Np | 295000 | 135272 | 4590722 | 4900 |
| mgexact | G | 480000 | 135260 | 2260113 | 5400 |
| mgshaped | G2 | 480000 | 135339 | 944697 | 5300 |
| mgproj | Gp | 385000 | 135270 | 3134111 | 4900 |

For the input controls, use N with `--evolution 0` for `native`, 1 for `coupling`, 2 for `partons` and 3 for `livedeep`. The native sample predates this switch and uses hard-input transport in the generator. The `fullborn` control adds `--born-scales` to N. The tags `double` and `quad` use N with `--density 2` and `--density 4` respectively. The `live1` sample uses N with `--folds 1`. The remaining seeds and sizes are in [inputs.json](evidence/inputs.json). The `vs_regulated` rows in the generated `tests.csv` compare each control with `livedeep`. In [diagnostic](evidence/diagnostic/), `live_single.csv` and `qhalf_single.csv` hold the light single-recoil estimates for the two floors. They use the earlier `live` and `qhalf` samples.

Several reference and shape-off samples predate the new grid field. The archive records their actual settings and seeds. A fresh build can change integration grids or random streams. The compatibility test under `checks/` compares the same inputs at a fixed point in the generation sequence.

### Shower, boundary and PDF controls

For a G run, add `--prepare-only` in `generate.py`. Before integration run `python3 -I "$P/same_grid.py" "$R/dy_mgshaped"`, then `(cd "$M" && python3 bin/madgraph "$R/dy_mgshaped_run.mg7")`, substituting the correct tag. This changes the private export. It is useful for diagnosing the transport ratio. The configuration differs from the nominal one in more than just a PDF label.

After the primary runs are fully showered, run the following in the workspace. Use the driver from the production checkout for the paired replays. The source hash and original inputs must match.

```sh
base="dy_refdeep dy_livedeep dy_shape2"
common="dy_refdeep dy_mgexact dy_mgshaped"
grid="$base dy_mgexact dy_mgshaped dy_mgproj"
python3 -I "$P/grid_replay.py" "$W" --build $grid
python3 -I "$P/recoil.py" "$W" "$D/core" $grid --variant mggrid
python3 -I "$P/primordial.py" "$W" $base
python3 -I "$P/recoil.py" "$W" "$D/core" $base --variant primordial
python3 -I "$P/cut_snapshot.py" "$W" --build $base
python3 -I "$P/cut_snapshot.py" "$W" --scale 2 $base
python3 -I "$P/cut_snapshot.py" "$W" --build --common $common
python3 -I "$P/cut_snapshot.py" "$W" --common --scale 2 $common
python3 -I "$P/headroom.py" "$W" refdeep shape2 --build --grid nominal
python3 -I "$P/headroom.py" "$W" refdeep mgexact mgshaped --grid mggrid
python3 -I "$P/headroom.py" "$W" refdeep mgexact --grid mggrid --factor 8
python3 -I "$P/balance_events.py" "$W" "$D/ledger/events" refdeep livedeep shape2 psproj --variant nominal
python3 -I "$P/balance_events.py" "$W" "$D/ledger/events" refdeep mgexact mgshaped mgproj --variant mggrid
mkdir -p "$D/limit"
python3 -I "$P/boundary_fit.py" "$W" "$D/limit/shape2.csv" refdeep igo livedeep shape2 --scales 1 2 --base livedeep
python3 -I "$P/boundary_fit.py" "$W" "$D/limit/lower.csv" refdeep qhalf shapehalf --scales 0.5 1 2 --base qhalf
python3 -I "$P/budget.py" "$W" "$D/budget_main.csv" igo/refdeep livedeep/refdeep shape2/refdeep mgexact_mggrid/refdeep_mggrid
python3 -I "$P/budget.py" "$W" "$D/budget_extra.csv" shape1/refdeep shapehalf/refdeep mgshaped_mggrid/refdeep_mggrid mgproj_mggrid/refdeep_mggrid
```

`cut_snapshot.py` uses a passive callback and checks the final events against the unmodified continuation. `headroom.py` uses a private Pythia build. It includes a unit-multiplier control and checks the changed samples against the original LHE identities. A different proposal rate changes the random sequence.

### Same-draw subtraction and first-order checks

`paired_transfer.py` evaluates the signed integrand with and without the profile on the exact same folds, Born state and Poisson lists. Subtracting the weights before averaging is essential. `floor_balance.py` also records the empty survival, contributions paid by empty outcomes and the native Δ hard term. `soft_balance.py` changes only the proposed MC density on the same draws. This last intervention is a diagnostic. Each program needs a fresh output directory.

```sh
python3 -I "$P/paired_transfer.py" "$R/dy_shape2" "$D/transfer_hold" --seed 1669100 --points 7200 --iterations 4
python3 -I "$P/paired_transfer.py" "$R/dy_shape1" "$D/transfer_d1_ir" --seed 2012810 --points 6700 --iterations 4
python3 -I "$P/paired_transfer.py" "$R/dy_shapehalf" "$D/transfer_half_ir" --seed 2039090 --points 6700 --iterations 4
python3 -I "$P/paired_transfer.py" "$R/dy_mgshaped" "$D/transfer_mg_total" --seed 2277030 --points 5400 --iterations 5
python3 -I "$P/paired_transfer.py" "$R/dy_shape2" "$D/weak_v8_full" --seed 1750500 --points 5700 --iterations 4 --levels 9 7 5 3 2
python3 -I "$P/floor_balance.py" "$R/dy_shape2" "$D/ledger/prod_safe" --seed 2036600 --points 11000 --iterations 6
python3 -I "$P/floor_balance.py" "$R/dy_mgshaped" "$D/ledger/mg_tail" --seed 2022500 --points 11000 --iterations 6
python3 -I "$P/soft_balance.py" "$R/dy_shape2" "$D/ledger/soft_nominal" --seed 2112200 --points 4500 --iterations 5
python3 -I "$P/soft_balance.py" "$R/dy_mgshaped" "$D/ledger/soft_grid" --seed 2122200 --points 4500 --iterations 5
```

The independent `transfer_phys` check used the separate 120,000-event `dy_shapelocal` D2 pilot with generation seed 135331, probe seed 1569000 and 6500 points for four iterations. For the observer check, run `paired_transfer.py` and `floor_balance.py` on the same pilot at seed 1997200 with 240 points for two iterations. Give the two output directories and a JSON output path to `observer_check.py`. The unmodified iteration headers, grids and results must agree. `profile_replay.py` compares the old source and the new template in a private channel including event output. It requires a saved source snapshot from before the profile addition.

### Isolate the signed change after showering

`transfer_events.py` produces a **private diagnostic sample**. The absolute measure consists solely of the removed F weights and the returned W and empty weights. Each side has the same integrated mass. These records have no use as physical events on their own.

```sh
T=$D/response_gen
mkdir -p "$T"/{runs,mass,obs}
python3 -I "$P/transfer_events.py" "$T" dy_flowtest --events 2400 --jobs 2 --seed 135463 --split 600
python3 -I "$P/transfer_events.py" "$T" dy_flowfull --events 16000 --jobs 3 --seed 135474 --split 1000 --boost 16
for t in dy_flowtest dy_flowfull
do
    s=240601
    if [ "$t" = dy_flowfull ]; then s=240602; fi
    python3 -I "$L/continuation/mass_replay.py" "$T/runs/$t" "$T/mass/$t" --jobs 4
    python3 -I "$L/continuation/run.py" "$T/runs/$t/Events/first/events.lhe.gz" \
        --out "$T/obs/$t" --driver "$W/build/shower_deltar" \
        --seed "$s" --event-seeds --mass-replay "$T/mass/$t/selected.csv"
done
python3 -I "$P/flow_analysis.py" "$T" "$D/core" "$T/results" dy_flowtest dy_flowfull
```

With boost $b$, acceptance is $\min(1,b y)$ for original trial ratio $y$. `flow_analysis.py` requires the unweighting audit, joins every event to its accepted trial, corrects by $\max(1,b y)$ within each MINT channel and then normalizes each side to half the integrated absolute measure. It assigns F a negative sign **after** showering. The output includes the joint covariance used for the endpoint contrast. The unboosted run checks the acceleration independently.

### Other inputs and provenance

The auxiliary low-order probes used saved campaign inputs. Their aggregate results can be inspected directly from the archive without recreating those exports.

* `survival_slice.py "$W" "$D/survival"` expects the paired Born trials under `paired_check/extended` and the matching generator replay in `transport/dy`. It checks the first-emission threshold and the equality of the underlying inputs before separating arrival and restart probabilities. The relevant production probes are in [sudakov](../sudakov/).
* `low_integrand.py` uses the `dy_w2n` to `dy_w5n` fixed-coupling exports and their pre-integration grids in `workers/lr_TAG_mint0_*/real/SubProcesses`. These tests pin the source of the historical exports. For $k=2,\ldots,5$ use `python3 -I "$P/low_integrand.py" "$W" "$D/drawA/L$k" "$k" --points 7500 --iterations 3 --seed "$((915700+100*k))"`. At levels 6–8 use `extend_weak.py`, `drawB`, and seeds `$((927100+100*k))`. This changes the coupling in a private copy while reusing the importance grid at level 5. Run `python3 -I "$P/low_analysis.py" "$D/weak" "$D"/drawA/L* "$D"/drawB/L*`. For new templates the profile scaling test above directly instruments a current physical export.
* `low_hard.py "$W"` prepares `$D/lowhard` from the saved `dy_d4` reference, and `--flavours` prepares `$D/lh_support`. Each contains the [hard-coefficient harness](../hard_limit/) with the low thresholds. In each directory, run `python3 -I src/make_private.py "$PWD/export" --build`. For $k=1,\ldots,4$ run `bash src/campaign.sh "$PWD/export" L$k "$((24800+101*k))" 25500 8 one 1`, replacing 24800 and 25500 by 54800 and 27000 for the flavour test.
* Use the [Born response harness](../born_response/) and its Drell–Yan Born and level-8 inputs. Build with `python3 -I "$L/born_response/build.py" --out "$W/response_pt0/build"`. From the workspace root run `bash "$P/low_born.sh" base` and `bash "$P/low_born.sh" matched`. Then run `python3 -I "$P/low_response.py" "$W" "$D/linear" --hard 4 --shower` and `python3 -I "$P/flavour_response.py" "$W" 4`. These are coefficient measurements with explicit controls on forced heavy conversions, support, scales and PDF evolution. They do not predict the physical low-recoil spectrum on their own.

`collect_checks.py "$W" NEW_DIRECTORY` is the campaign packer. It expects **all** the primary and historical inputs listed by `study.PLANS`, their paired controls, the predeclared selection and the independent auxiliary tables. It checks signs, integrals and event counts before copying compact numeric tables and portable manifests. It is separate from the short replay at the top. Keep new raw samples and any instrumented copies outside the repository.
