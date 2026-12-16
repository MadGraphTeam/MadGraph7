# Independent hard-sample check

Plan recorded 16 December 2026 at 17:00 UTC, during compilation of the
three repeat samples and before examining their grids or events.

Four additional shower replicas on the same hard inputs left a discrepancy
of about three standard errors above 150 GeV in the top-pair recoil
spectrum at c = 0.05 without Δr. Most of the excess was already present
before the retry. Separately, at c = 0.025 with Δr, the written negative
fraction exceeded its conditional row expectation by 2.68 standard errors.

Generate three fresh samples including adaptation, envelope integration,
unweighting and showers. The seed offset from the pilot is 1000 in each
case. Keep the event counts, profiles and nominal settings unchanged.

| Sample | Hard seed | Count |
| --- | ---: | ---: |
| Positive proposal | 6888 | 400,000 |
| c = 0.05 without Δr | 6881 | 200,000 |
| c = 0.025 with Δr | 6887 | 200,000 |

The two primary comparisons use only the fresh runs.

1. For the recoil check, use fresh shower streams 390013 and 390014 for
   the common proposal and 390015 for the direct file with and without
   retry. Keep the original fitted coefficient fixed. Compare direct
   minus projected signed pb above 150 GeV before retry, the increment
   from retry, and their sum. The total is the primary recoil test.
   Show also the full covariance test over the same 11 bins.
2. For the sign check, compare the measured pre-shower negative fraction
   with its new bounded prediction. Include the entire sample. Report
   absolute counts and the pull from independent uncertainties.
   This test compares two independent samples. It cannot reproduce the
   original conditional row-selection pull, which used an additional
   trial trace.

Show the old pulls alongside the new ones. Report any repeated excursion
of at least two standard errors in the same direction on either primary
quantity. An absence of such a recurrence would be evidence against a
persistent discrepancy of that size, with finite power. It cannot by
itself prove equivalence. Ancillary bin comparisons use the same
events and are correlated. No parameter or window will be fitted on
these samples.
