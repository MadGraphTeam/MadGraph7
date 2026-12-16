# Numerical evidence for MC@NLO–Δr

The [PDF](../amcatnlo_deltar.pdf) and [Typst source](../amcatnlo_deltar.typ)
use these tables. [plot.py](../plot.py) regenerates the figures locally
without running the generator. The [validation guide](../../../../tests/validation/deltar/README.md)
gives the generator settings and replay commands.

## Start with the sign decomposition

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

## Repeated top samples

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

## Run families and statistical units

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
