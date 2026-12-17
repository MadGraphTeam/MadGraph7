# A signed integrand check for Higgs recoil

This test isolates a discrepancy in a weak-coupling **distribution**.
Counting accepted events alone mixes noise from integration, unweighting
and the shower. A private MINT step-1 run records the same first-emission
integrand before taking absolute values. The step-2 and shower tests use
separate samples.

For each draw, group all folded contributions by Higgs transverse momentum,
with edges 10, 20, 30, 50, 75, 100, 150 and 200 GeV, including both tails.
Keep the following seven entries per bin.

| Entry | Definition |
|---|---|
| R_X | Independent real contribution on the ordinary FKS folds |
| F₀ | Complement on X before survival |
| Y | Target real on the two independent Poisson lists, averaged before survival |
| F | Complement after survival |
| W | Combined resolved weight, with the S-origin term included |
| H* | Hard difference inside the resolved calculation |
| S₀ | Empty class |

The Fortran probe checks signed and absolute sums. It records the sum,
largest absolute contribution and outer product of the complete 63-vector
per iteration. The independent unit is a whole MINT draw. A fold, a
Poisson site or an entry of W and F from that draw is correlated with
the others. All powers of the strong coupling, including the two in
the squared effective vertex, scale with λ. Divide by λ³.

1. Test Y + F₀ against R_X. These integrate the same leading density on
   different measures. They need only agree after integration.
2. Form D = (W − Y) + (F − F₀) on each draw. A first-order remainder
   would leave a constant in D/λ³ as λ tends to zero. Inspect the
   next coefficient D/λ⁴ and its statistical uncertainty.
3. Compare the hard LHE spectrum with R from the independent real-only
   calculation plus the measured D, in matching units. The same R
   sample enters every λ block. The joint statistic includes that
   covariance. The after-shower test also contains recoil migration.

The real-only control uses the subprocess set of this export. The finite
quark-antiquark channel absent from it is quantified [separately](../real_control/higgs/RESULTS.md).

## Repeat the archived calculations

From the workspace root with `env.sh` sourced and single-threaded BLAS,
set `O` to a new scratch directory. The repeated data have distinct
filenames in the note to keep their seeds and hashes separate.

```sh
V=MadGraph7/tests/validation/deltar/local_emission
D=MadGraph7/dev/notes/amcatnlo_deltar/data
P=$V/integrand
mkdir -p "$O/repeat"
for key in inputs summary resolved; do
  cp "$D/first_replica_$key.csv" "$O/repeat/first_weak_$key.csv"
done
python3 -I "$P/weighted_moments.py" "$P"/evidence/L* --events "$D" --out "$O"
python3 -I "$P/repeats.py" "$D" "$O/repeat" "$O" "$O"
python3 -m pytest -q "$P/test_integrand.py"
```

`first_weighted_{bins,cov,tests}.csv` records the integration and event
comparisons. `first_replica_{bins,fits,tests}.csv` gives the original,
repeat and pooled event results. The scripts check the independent seeds,
LHE identities, accepted counts and runs with a nonzero bound correction
before pooling. The tests at different lower cuts and the fits with
different powers share data.

## Regenerate a weighted run

Use a private, fixed-coupling, mode-3 Higgs export at each level
`k = 2, 3, 4, 5, 6` with folds (2, 2, 1), kernel 1, fixed hard difference,
crossed complement survival and no infrared projection. The working
source hashes are pinned in `probe.py`. The checked-in moment files
allow reanalysis after the production source changes. When porting
the probe, review every insertion into the estimator before updating
those hashes. Use the matching step-0 channel grid, before any adaptation
in step 1. The step-1 input determines the remaining switches.

```sh
python3 -I "$P/probe.py" "$export_path" "$scratch/L$k" "$seed" \
  --count 40000 --iterations 5 \
  --grid "$step0/real/SubProcesses/P0_gg_x0_no_ta/GF1.0"
```

Each level has its seed, grid, card and source hashes in
`evidence/L$k/provenance.json`. The five integrations have 200,000
draws each. Large raw MG exports are unnecessary for the archived
analysis. The coupling test at fixed cuts does not establish the
resummation at small recoil.
