# How to interpret the joint coupling scan

These criteria were written on 16 December 2026 after the first two 100,000-event
levels and a 3,000-event instrumentation run at λ = 1/16. At that point the final
100,000-event samples at λ = 1/16, 1/32 and 1/64 were pending. The small pilot
is excluded from all estimates. Each level uses a new seed and independent grids.

* Check that the signed integral divided by λ² fits a straight line in λ,
  with the errors of the integrations. Stable top production starts at λ².
  Verify the output and auxiliary coupling settings, every AQCDUP, signed
  closure, nonfinite rejections, overshoots and stream coverage at every level.
* The principal fixed-cut checks are the signed recoil and hardest-jet veto
  shifts at 30 GeV, each divided by that sample's signed total. Estimate each
  change from the complementary resolved events, enforcing the known zero
  inclusive shift. Show the unconstrained and inclusive estimates as checks.
  Quote the two-sided, absolute-weight reduction and the 100 GeV recoil veto
  as controls. Split the resolved contribution by S/H to expose cancellations.
* For the three weakest 100,000-event samples, test whether each fixed-cut
  shift divided by λ² is consistent with a constant using a χ² with two
  degrees of freedom at the 5% level. Also fit A λ^p in the original signed
  units with independent statistical errors. Use a central slope p ≥ 1.7
  as a check of approach to the expected power. Clearly flag a sign change,
  poorly determined slope or inconsistent fit. Report every outcome together.
  These correlated checks assess whether the finite range has reached that
  power. They do not establish or disprove asymptotic accuracy.
* Use the raw change for the moving recoil threshold and show the ratio to
  the one-sided inclusive bound. Also give the change divided by √λ. The path
  keeps λ log²(Q/v) fixed at 1/4 with Q = m_tt/2 and stops above 3 GeV.
  It has a short perturbative window. Changing the exponent of a precomputed
  Δ while holding PDFs fixed leaves the running-coupling shape in that
  exponent. No all-orders logarithmic conclusion follows from this scan.

## Follow-up at fixed cuts

The original seven samples were complete before planning this second test.
The 30 GeV bins passed both checks. The absolute removal still showed
curvature and the 100 GeV control changed sign. To test the approach to the
asymptotic regime, generate three independent samples at λ = 1/64, 1/128
and 1/256 with 200,000 events and 64 marks per eligible row. The lowest
moving threshold would now be below the trial floor, so omit the moving
cut at all three levels. Use the same fits and criteria for each quantity,
and report them separately from the initial seven points. Check the overlap
at 1/64, where the seed, grids, event count and mark multiplicity change.
The mean retained weight in mode 1 should be independent of mark multiplicity.
The weak 100 GeV bin can be controlled by a handful of events, so report
the number of affected entries alongside the fitted slope.
