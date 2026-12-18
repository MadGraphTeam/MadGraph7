# Numerical evidence for MC@NLO–Δr

The [report](../amcatnlo_deltar.pdf) and its [Typst source](../amcatnlo_deltar.typ)
use the tables whose names begin with `first_`. Each CSV has a header and each
figure uses the archived numerical values. Rebuild from the MadGraph7 root
with Python, NumPy, Matplotlib and Typst.

```sh
D=dev/notes/amcatnlo_deltar
for script in first_figures first_infrared first_weak first_shapes
do
    python3 "$D/$script.py" || exit 1
done
typst compile "$D/amcatnlo_deltar.typ"
```

The [generation guide](../../../../tests/validation/deltar/local_emission/README.md)
describes the validation programs. Read the physical settings from the run
records for each test. The high-mass, fixed-coupling and threshold controls
are separate experiments. They do not enter the event counts on page one.

| Measurement | Tables | Statistical unit |
| --- | --- | --- |
| Five methods in four processes | [first_benchmarks.csv](first_benchmarks.csv), [first_classes.csv](first_classes.csv) | Unweighted event. For Δr the radiative class contains W and F. The Born class is S₀. The independent virtual stream is empty. |
| Integrand signs | [first_signs.csv](first_signs.csv), [first_proposals.csv](first_proposals.csv) | Weighted trial before unweighting. Keep the sign and absolute-weight integrals distinct. |
| Absolute distributions | [first_dist_runs.csv](first_dist_runs.csv), [first_dist_bins.csv](first_dist_bins.csv), [first_dist_tests.csv](first_dist_tests.csv) | Hard event, with one shower. The associated `start` and `lower` tables vary shower starts and generation cuts. |
| Weak coupling and independent real rates | [first_weak_limits.csv](first_weak_limits.csv), [first_weak_shape_tests.csv](first_weak_shape_tests.csv), [first_weighted_tests.csv](first_weighted_tests.csv), [first_replica_tests.csv](first_replica_tests.csv) | Separate hard samples at each coupling. The tests account for correlations between cumulative cuts. |
| Paired no-emission probabilities | [first_survival_runs.csv](first_survival_runs.csv), [first_survival.csv](first_survival.csv) | Born event. Pair the lists, Pythia replicas and restart choices before estimating errors. |
| Repeated showers at fixed hard kinematics | [first_replay_rates.csv](first_replay_rates.csv), [first_replay_cov.csv](first_replay_cov.csv), [first_threshold_motion.csv](first_threshold_motion.csv) | Hard event clustered across shower seeds, couplings and recoil thresholds. |
| First-order reference | [first_response_cuts.csv](first_response_cuts.csv), [first_response_moments.csv](first_response_moments.csv) | Born shower response and an independent integration of the hard term. |
| Long logarithmic interval | [first_curvature_fits.csv](first_curvature_fits.csv), [first_edge_fits.csv](first_edge_fits.csv), [first_angle_fit.csv](first_angle_fit.csv) | Positive Born record, including repeated showers. The [logarithmic checks](../../../../tests/validation/deltar/local_emission/log_limit/README.md) can be repeated from the corresponding moments and input records. |
| Separate emitters | [first_competition_rates.csv](first_competition_rates.csv), [first_competition_inputs.csv](first_competition_inputs.csv) | Competing first emissions on each common Born state. Changing the bound for ISR also changes FSR wins. |
| Upper bound in signed spectra | [first_raw_bins.csv](first_raw_bins.csv), [first_raw_tests.csv](first_raw_tests.csv), [first_bound_signs.csv](first_bound_signs.csv) | Fresh samples at fixed folding. The `cap` and `rawmc` runs use ordering 2 and differ in the native counterterm bound. The `bound` comparisons use the coarser bins of the coupling study. |
| G interpolation | [first_response_nog.csv](first_response_nog.csv), [first_response_nog_tests.csv](first_response_nog_tests.csv) | The two subtraction measurements share one independent shower recording. See the [control calculation](../../../../tests/validation/deltar/local_emission/born_response/COMPARISON.md). |
| Input variations in the continuation | [first_input_bins.csv](first_input_bins.csv), [first_input_tests.csv](first_input_tests.csv), [first_input_samples.csv](first_input_samples.csv) | Each hard event supplies three correlated shower outcomes. The two hard samples entering a difference are independent. The [controls](../../../../tests/validation/deltar/local_emission/continuation/README.md) leave the hard events fixed. |
| [Forward strip](first_strip.csv) | [Thinning the physical ISR sample](../../../../tests/validation/deltar/local_emission/log_limit/README.md). The shift is adaptive minus fixed. |
| [Bound derivative](first_derivative.csv), [tests](first_derivative_tests.csv), [inputs](first_derivative.json) | Paired kernel difference and its derivative on common MINT draws. The analytic Drell–Yan coefficient is unstable on bottom Born states. |
| [Threshold control](first_support.csv), [tests](first_support_tests.csv), [inputs](first_support.json) | Same Drell–Yan seeds, with the ordinary hazard removed for heavy incoming Born states below the forced branching threshold. |
| [Projection](first_projection.csv), [tests](first_projection_tests.csv), [inputs](first_projection.json) | [Direct real integrals](../../../../tests/validation/deltar/local_emission/integrand/README.md). Low edges in GeV, rates in pb. Cumulative cuts overlap. |
| [Density dependence](first_density.csv), [provenance](first_density.json) | [Paired estimates](../../../../tests/validation/deltar/local_emission/sudakov/README.md) of missing integrated intensity and bounds on the increase in survival. The bounds are probabilities, before conversion to percentage points. |
| [Shower input tests](first_transport.csv), [checks](first_transport.json) | On common Born events, `sv` gives no emission, `isr` and `fsr` give the competing probabilities and `iisr` and `ifsr` the integrated intensities. A row ending in `_py13` subtracts the nominal Pythia estimate. |
| [Massive shower support](first_transport_mass.csv), [checks](first_transport_mass.json) | Paired top shower study. Rows prefixed `mass_` give the difference when imposing the 0.5 GeV gluon veto minus omitting it, in probability units. |
| [Top projection repeat](first_repeat_mass.csv), [tests](first_repeat_mass_tests.csv), [inputs](first_repeat_mass.json) | Two independent integrations. The `mass` column is the projected real coefficient in pb. The test of `sample_loss` against `loss` uses disjoint recoil bins. |
| [Restoration](first_restore_bins.csv), [tests](first_restore_tests.csv), [runs](first_restore_samples.json) | Signed rates in pb after showering. Each process shares one reference across its four alternatives. The last rapidity bin is inclusive. The rapidity selection uses only low recoil. |
| [Independently generated pairs](first_repeat_bins.csv), [tests](first_repeat_tests.csv), [runs](first_repeat_samples.json) | `change` compares the two absolute shifts in pb. `pooled` combines independent inputs using event counts within each method. For `below` the single threshold denotes the upper bound. |
| [First-emission inputs](first_transport_bins.csv), [tests](first_transport_tests.csv), [samples](first_transport_samples.json) | The restored samples use hard or shower evolution. The projection controls use the same two input choices. Each absolute spectrum shares its process-specific Δ denominator. |
| [Evolution replay](first_evolution_replay.json) and [Drell–Yan spectra](first_live_dy_bins.csv), [tests](first_live_dy_tests.csv), [samples](first_live_dy_samples.json) | The replay uses one fixed training grid and seed with four input choices. The spectra use separate full exports, a common 420,000-event Δ reference and the nominal shower. |
| [Drell–Yan events](first_live_dy_events.csv) and [signed audit](first_live_dy_signed.csv) | Raw merged counts by class and sign, extracted from `events.csv` and `compare.csv` of the `dy_live` audit. |
| [Survival by Born rapidity](first_rapidity_survival.csv) | `gap` is MG survival minus Pythia as a fraction, paired on each Born event. `low` and `high` give absolute Born rapidity with an open final bin. Each event tests the larger of `t` and its own resolution floor. Use `transport_analysis.py --rapidity` for all input choices. |

## Earlier studies

The remaining index documents separate historical samples. The report
uses the first-emission prescription above. The historical numbers have
different event classes and settings. Their figure script is [plot.py](../plot.py).

### Sign decomposition

For the guarded symmetric run, filter `run=symmetric`. Each of the
first three processes has 50,000 unweighted events. The corresponding
DY + jet file has 10,000. The later 50,000-event jet runs use different
settings and have their own files.

| Question | Table | How to read it |
| --- | --- | --- |
| How many generated events carry a minus sign? | [guarded_samples.csv](guarded_samples.csv) | `fraction=(negS+negH)/n`. Here `negS` includes negative virtual residuals. |
| Which terms set the sign? | [guarded_composition.csv](guarded_composition.csv) | Add the `h_*` fields, the `s_*` fields and `negV` exactly once. The `s_*` fields cover ordinary S only. |
| Would the sign survive a particular change? | [guarded_origins.csv](guarded_origins.csv) | Tests can overlap. `h_near_beam` is the numerator among `all_h_near_beam`. Jet runs have no unique extra parton and omit these fields. |
| How does the generation cut enter? | [guarded_migration.csv](guarded_migration.csv) | H `neg_no_real` and S `neg_pivotal` are disjoint. They are already included in the preceding counts. The S test removes counterterm contributions only for diagnosis. |
| Which events pass the output selection? | [selected_signs.csv](selected_signs.csv) | `prediction=0` uses generated signs. Both signs count toward `totalH`, `totalOrdinaryS` and `totalV`. H includes `totalCutH`. Selected counts average twelve showers of each hard event. Errors use independent hard events. |
| What happens when controls are combined? | [combined_steps.csv](combined_steps.csv), [combined_composition.csv](combined_composition.csv) | `distributedrun` includes the loop in S, full loop helicities, H grouping, Born spreading and the symmetric transfer. |
| Does the low Higgs count refer to this setup? | [undamped_composition.csv](undamped_composition.csv) | `kfold` is the earlier undamped Δr run with 29 negatives in 50,000. |

For H, first exclude the case with a failed real jet cut. The other
fields test whether incoming or outgoing matching histories alone
outweigh the **whole** positive real contribution. For S, the corresponding
groups indicate changes of **incoming** flavour at fixed Born kinematics.
In both cases, `either` means either group alone suffices. `needs_both`
means neither group alone suffices. The history assignment depends on
the subtraction scheme. These labels describe calculations before the
output shower.

### Repeated top samples

The [two primary tests](../../../../dev/plans/deltar_hard_repeat.md)
were specified before looking at the new hard samples. A separate
[decision audit](hard_repeat_proposals.csv) conditions on the accepted
points of the direct runs. Its `selection_pull` isolates the random choice
of a row. The [rate comparison](hard_repeat_rates.csv) instead uses two
independent samples, so the two pulls need not agree.

* [Fresh sign composition](hard_repeat_composition.csv) partitions
  each direct sample before showering. The [first pilots](pilot_composition.csv)
  have the same definitions.
* [Fixed-grid trials](fixed_row_seeds.csv) use a further million events
  from five new seeds at c = 0.025 with Δr. Each [split](fixed_row_channels.csv)
  gives the expected count and conditional variance at accepted hits.
  Only the new seeds contribute to the pooled statistic. See the
  [sign calibration plan](../../../../dev/plans/deltar_fixed_row_check.md).
* [Original](hard_original_efficiency.csv) and [repeat](hard_repeat_efficiency.csv)
  use a common sample *within* each study. `reference_transfer=0` measures
  the gain over Δ. With `reference_transfer=1` only the incremental angular
  gain over Δr remains. The uncertainty on the saving includes the covariance
  of the two negative fractions.
* [Recoil](hard_repeat_recoil.csv) compares signed direct and projected
  rates in pb. `hard` includes a standard shower, `retry` is the signed
  increment and `full` is their sum. [Before any shower](hard_repeat_tail.csv),
  use the row labelled `lhe`. [Four more shower seeds](retry_replica_bins.csv)
  use the original hard events again.

### Run families and statistical units

| Prefix or table | Scope |
| --- | --- |
| `guarded_*` | `guardinspect` and `symminspect` use the same hard records and run the trial without transferring weight. `guarded` and `symmetric` are independent unweighted runs with the linear and symmetric transfer. |
| `boundary_*`, `bound_check_*`, `proposals_*` | Generation cuts, changes to the MINT upper bound and all attempted draws. Trial estimates condition on the specified grids and mixture. |
| `confirmation_*`, `start_*` | Independent top samples and changes of the shower starting scale. |
| `jet_confirmation_*` | DY + jet with the combined settings, 50,000 events in each of `repinspect` and `repdirect`. In [the proposal audit](jet_confirmation_proposals.csv), `bound=1` means the bound actually used, four times nominal. `ideal` restores excesses from the sampled proposals. |
| `copies_*`, [remnant_pilot.csv](remnant_pilot.csv) | Conditional S folding with shower labels, and a separate diagnostic of the flavour-changing remnant. Replacing the remnant by its mean changes the scale-selection law. |
| `weak_*`, `fixed_*`, `joint_*`, `owner_*` | Coupling and resolution checks. The regenerated fixed-coupling study holds PDFs fixed and uses the powered Δ tables. |
| `soft_*`, `crossing_*`, `angular_*` | Fixed Born directions, forward and inverse history comparisons, and counterterm responses. [The jet response](angular_jet_rates.csv) has no regenerated or showered angular sample. |
| `pilot_*`, `repeat_*` | Stable top angular tests, including the common positive proposal and the additional auxiliary marks at small coupling. |
| `veto_*`, `recoil_*`, `restart_*`, `balance_*` | First-emission studies. Raw restart uses the Δ baseline. `balance=same` calibrates only the angular change at the same transfer setting. |
| `retry_replica_*`, `hard_original_*`, `hard_repeat_*` | Fresh shower seeds on fixed hard events, followed by newly integrated hard samples. The `hard` component in a shower comparison means the ordinary output **before retry**. The `lhe` row of a tail table is before any shower. |
| `local_*` | A bounded Born fraction replaces the fitted retry coefficient. The independent test selects one of two stored shower outcomes for each original hard event. |

The top [angular guide](../../../../tests/validation/deltar/soft_response/README.md)
and [shower guide](../../../../tests/validation/deltar/soft_response/veto/README.md)
explain the validation-only algorithms. In the bounded proposal the positive
sample uses a common upper bound. Each model is defined by its own signed
scores and absolute normalization. `c=0` in those tables disables the
angular change. It is a label, separate from the limit of the formula.

A fraction such as `0.0305` means 3.05%. Columns ending in `_pct` already
use percent. Signed rates are in pb unless specified. Paired differences
and independent comparisons have different covariance estimates. Never
interpret different shower seeds on the same hard events as extra
independent generated events. The older unprefixed and `profile_*` files
support the historical comparisons in the note.
