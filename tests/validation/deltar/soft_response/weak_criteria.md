# Fixed-coupling test of the angular correction

Plan recorded on 16 December before generating these samples. The
fixed-map test with a scaled radiator was already available. Only stable
top pairs are covered.

For each level generate 100,000 new events from the common positive
proposal. Use independent seeds 6800 + level and λ = 2^(−level) at
levels 0, 2, 4, 5, 6, 7 and 8. Scale the hard, mark, output shower and
angular radiator couplings together to 0.118 λ, keep the PDFs fixed and
use Δ^λ. The latter two choices are the same controlled deformation
as in [the joint scan](../joint_scan/README.md). Keep the S starting-scale
and resonance probabilities at the native values, with the loop in S.

The first four views are native and c = 0.025, 0.05, 0.10. In the fifth,
keep c = 0.05 and replace the factor 1 − exp(−a log² x) by one. This is
a deliberately first-order, integrable change with the original output
shower. The fifth view of the running-coupling comparison is different.
There it uses c = 0.20 and the full factor.

## Quantities to test

Use differences **before** Δr, divided by the signed native cross section
at the same coupling. For c = 0.05 the two primary quantities are the
change of the total signed H contribution and the change of the resolved
rate pT(tt̄) ≥ 30 GeV after showering (including both H and S). Estimate
the signed change directly on the same events. Do not infer it from
the negative fraction. Check the jet threshold at 30 GeV, the other
two c values and the combination with Δr separately.

For the five weak points 1/16 to 1/256, fit λ^p (A + B λ) with independent
samples and their Monte Carlo errors. At fixed kinematics p = 2 for the
full factor, p = 1 for the deliberately first-order control. Compare
both powers with the same free linear correction. Report χ² on three
degrees of freedom, the nonzero leading coefficient and its uncertainty.
Flag a lack of fit at p-value < 0.05. Two powers both consistent with
a zero coefficient would be inconclusive. As a paired check, fit the
ratio of the two changes divided by λ to a constant plus a term linear
in λ. Report any sign change, ill-resolved denominator or sensitivity
to the weakest or strongest point. Count the signed inclusive residual
separately and test it against zero.

These are finite-window checks of order counting on a deformed baseline.
They cannot establish all-order logarithmic accuracy or justify the size
of the physical shifts. In particular, a successful fit says nothing
about agreement in a specific bin at physical coupling.
