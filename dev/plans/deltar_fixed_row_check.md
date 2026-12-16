# Fixed-grid sign calibration

Plan recorded 16 December 2026 at 17:37 UTC after the first two
200,000-event samples, before submitting this follow-up. It supplements
the two primary comparisons in [the hard-repeat plan](deltar_hard_repeat.md).

The c = 0.025 top sample with Δr had 2.68 standard errors more negative
rows than predicted conditional on the accepted points. In the fresh
sample the difference was 1.30 standard errors in the same direction.
Together that gives +2.81 standard errors, with the original case
selected after inspection. Use a new sample to test the sampler alone.

Use the replay binary and fixed training grids of the repeat with seed
6887. Keep all 42 split counts fixed. Repeat step 2 with five fresh base
seeds 7887, 8887, 9887, 10887 and 11887, 200,000 events per seed. Do
not run the output shower. Verify all initial RNG seed pairs are unique
and that hit weights reproduce the MINT audit in order. For each hit let
p be the fraction of the absolute weight carried by negative rows after
redistribution. Check all written signs against the row probabilities,
including deterministic choices.

Use one primary statistic, the sum of (observed negative indicator − p)
over these one million events divided by the square root of the sum of
p(1−p). Quote the two-sided comparison with zero, the conditional standard
error in the fraction and the five individual seed results. Flag a shift
of two or more standard errors in either direction. Compare with the
original excess separately, without adding either previous sample to
the primary statistic. This test is conditional on the generation scheme
and addresses sign choice only. It cannot certify the proposal density,
the learned envelope, or individual spectra.
