# Differential weak-coupling check

Use the same signed samples, settings and independent coefficients as
`weak_limit.py`. For an output assembled with `archive.py --name first_weak`,
run from this directory with the archive directory in `DATA`.

```sh
python3 -I weak_limit.py "$DATA" --name first_weak --benchmark real_control/higgs/results_prod.csv
python3 -I weak_shapes.py "$DATA" --name first_weak --benchmark real_control/higgs/results_prod.csv
```

When the archive includes the DY + jet channels, pass their independent
real-control CSV as a second `--benchmark` to both commands. All coupling
levels must use different files, integration seeds and shower seeds.
A mode-3 closure test uses the bounded, folded law. PDF and coupling
evolution in the generator are disabled in the fixed-coupling scan.
The Δ shower has its own PDF evolution and may give a different limit.

## Measurement

For a recoil threshold c the event score is s = sign × J × 1[pT > c].
J is the absolute integral and N the file size. For two nested thresholds
the sum of products is J² times the **unsigned** count above the larger
threshold. This, the signed means, the fixed-N sample covariance and the
common dJ uncertainty determine the full covariance. The diagonal must
reproduce the errors in `spectra.py`. Apply the difference matrix D with
unit diagonal and −1 on the first superdiagonal to both the vector and
the covariance. Thus the primary fit uses the disjoint intervals
(30,50], (50,75], (75,100] and (100,∞) GeV. Merge the rare upper tail.
A diagnostic for colour-singlet and top production adds the intervals
(10,20] and (20,30]. For DY + jet use the second anti-kT jet with R = 0.4
and |y| < 5. The 30 GeV lower threshold protects the generation cuts.

We fit the vector of absolute cross sections divided by λ^(b+1) at
several λ = 2^−level, with free per-bin intercepts and slopes. Whiten
each independent sample with its Cholesky factor. Solve for the joint
fit and retain the intercept covariance. For four or more levels also
fit a quadratic and repeat the line dropping the largest coupling.
`fit_chi2` measures curvature or fluctuations about this fit.
`test_chi2` compares the intercepts with independent real-emission results.
For the tree reference, combine the separate cut integrations as
D diag(δR²) Dᵀ. Adjacent bins thus have a negative covariance. That
formula requires statistically independent integrations at different cuts.
The diagnostic `mint_test_chi2` shifts each sample by its bound correction
while keeping the fit weights fixed. It measures sensitivity to clipping,
without estimating uncertainties on the clipping model.

* `*_shape_tests.csv` gives the two χ² values and degrees of freedom.
* `*_shape_bins.csv` gives the intercepts and marginal errors. Entries
  in a column are correlated, including across variations of the fit.
* `*_shape_cov.csv` contains the upper triangles of the intercept and
  independent tree-level covariance matrices in pb².

Use the MG7 channel set for the Higgs comparison. The full HEFT result
adds a finite quark–antiquark channel. The unscaled physical comparison,
the signed reference shower and the fixed-order tree calculation answer
different questions. In particular, an offset between Δ and the tree
calculation can survive this scan if the differential MC subtraction and
the actual shower emission differ at leading order. A fit with a good
intercept cannot establish all-order accuracy at low recoil. The LHE and
showered versions of a sample share events and must not have their χ²
statistics added.
