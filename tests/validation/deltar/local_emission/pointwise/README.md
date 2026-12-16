# Pointwise Eq. (49) evidence for the v6 `deltar_mode=3` code

This checks, on real MG7 mode-3 points (QCD reals, MC counterterms with G, PDFs,
running, cuts and dead zones, not toys), whether the leading cancellation of
Eq. (49) in `docs/MCatNLO_Delta_toy_model_v009.pdf` (Eqs. 43–54) holds in the
current code. The settings are `deltar_kernel=1`, `deltar_sudakov_remnant=T` and
`deltar_run_hard=F`. Before the absolute value is taken, the `-B E m/D` in the
hard remainder `H*` must cancel identically against the Born part of the first
S emission. The radiative weight `W` then starts with the positive screened real
`B E Rs/(2D)`, and its negative part is second order in the coupling.

**Verdict.** The cancellation is demonstrated on every point of four channels:
gg → tt̄, uū → e⁺e⁻, gg → H and gu → u e⁺e⁻.

- **Exact identities.** The production arithmetic is replayed to about 1e-16. The
  cancellation identity holds before abs to about 5e-16.
- **First order.** The leading `W1` is never negative (0 of 3.3M resolved Y
  marks), while `H1 < 0` on 35–71 % of them.
- **Higher orders.** Negative `W` mass vanishes for λ ≤ 1/16 (jet: λ ≤ 1/64), and
  the residuals fall with the expected powers.
- **At the physical coupling.** Negative `W` is 4e-8 (top), 3.5e-5 (dy) and
  1.6e-8 (Higgs) of |W|. In DY + jet it is 0.116 of |W|, which is more than `H*`
  alone (0.049). That jet negativity is a second-order S-debit effect on Born
  rows with `A_l = N − F^(3−l) − debit < 0`, not a failure of the cancellation.

See [Results](#results) and [Caveats](#what-this-can-and-cannot-prove).

## Code, exports and grids used

The live Template moves. Everything here holds for exactly this code:

- **MadGraph7 `09e7045f0d`**:
  - `Template/NLO/SubProcesses/deltar_local.f` sha256 `2fbe11851274a69a34f0928055dc1f0602f076a67f347bff3a1d8d95b365e30d`
  - `deltar_first.f90` sha256 `8a62fa25c6aef581f612c51e7066a393598d21eefa29189ce90279114fcbf877`
- **Later commits.** Both files are byte-identical at `431ce106f9` and at
  `9ff0daef56` (HEAD at 2026-12-16 22:30 UTC).
- **Live working tree.** At that time it already held *uncommitted* edits to
  both files (`deltar_local.f` sha256 `3db55219…`, `deltar_first.f90`
  `9ea79650…`). Those edits are **not** covered.
- **Hash guard.** `instrument.py` instruments only a copy whose two files have
  exactly the hashes above (`KNOWN_V6`). It refuses anything else, including the
  live Template.

Run card of all four exports:

- `deltar_mode 3`, `deltar_kernel 1`, `deltar_sudakov_remnant T`,
  `deltar_run_hard F`
- `deltar_running T`, `deltar_qcut 1`, `deltar_ratio 1.5`, `deltar_density 1`
- `deltar_damping T`, `deltar_guard T`, folding `2 2 1`

The `H` header of each dump repeats the settings that matter, and the tests
check them. Each `evidence/v6/<chan>/PROVENANCE.txt` holds the full record.

| chan | export (private copy made at) | P dir | imode-2 events from | X/Y (imode 1) from |
|---|---|---|---|---|
| top | `local_radiation/runs/top_anchor` (21:27:56Z) | `P0_gg_ttx` | trained `GF2.0`, `mint_grids` `c29f29cc…` | imode-0 grids of `smoke/anchor_gg` `GF2.0` (`mint0` `6f40c97e…`) |
| dy | `runs/dy_anchor` (21:27:56Z) | `P0_uxu_emep` | trained `GF2.0`, `8a5f56ff…` | `smoke/anchor_dy` `GF2.0` (`mint0` `ba9ee81a…`) |
| higgs | `runs/higgs_anchor` (21:35:36Z) | `P0_gg_x0_no_ta` | trained `GF1.0`, `0f672657…` | private imode 0, 800x4 (`mint0` `a9f454b4…`) |
| jet | `runs/jet_anchor` (21:36:58Z, production still running) | `P0_gu_uemep` | production imode-0 `GF1.0` (`9caff4b4…`) plus a **private** imode-1 envelope (800x2) | the same production `mint0` |

The jet export had no finished imode-1 grids when it was copied, so its event
sample uses a small private envelope. The events have dummy normalisation (150,
300, 300 and 200 events). Every run used private copies under
`local_radiation/pointwise6/`. No export was written.

## The identity under test

Kernel 1, per mark `a` of a fold or Poisson site. `r` is the native real `R`
and `C` is the full native MC counterterm, including the G replacements.

```
m  = min(max(0, C), ratio r)          Rs = min(r, ratio m)          ratio = 1.5
D  = max(sum m run, flat g)           d  = min(1, flat g / sum m run)   (screen)
k  = m run / D,   y - k = (Rs - m)/D  (run_hard F)
H* = B E (Rs - m)/D
W  = [H* + E k A]/2 = E/(2D) [B Rs + m (run A - B)]
F  = r - d Rs        (X folds; remnant: F^(l) = F survival_above(q, list l))
A_l = N - F^(3-l) - debit_(3-l)       (crossed: list l never sees its own F)
S0 = sum_l E0_l A_l / 2,   S0 + sum W + sum F_dep = N    (F_dep = (F^(1)+F^(2))/2)
```

The coupling expansion is taken at fixed Born and fixed draws:
`r, C, N − B → λ·(…)`, `α(q)/α(μ) → 1/(1 + λ(α(μ)/α(q) − 1))`, and the PDF ratio
goes to `ratio^λ`. The screen, survivals, debits and remnant survivals are
recomputed at every λ (`2^0 … 2^-30`). With `T1 = Rs/(flat g)` and
`K1 = m/(flat g)`:

```
W  = λ W1 + λ² W2 + O(λ³),  W1 = B T1/2 ≥ 0,  W2 = [B (K1 φ − T1 e1) + K1 a1]/2
H* = λ H1 + O(λ²),          H1 = B (T1 − K1)  (< 0 where m > Rs)
S0 = B + λ W0_1 + O(λ²),    2 g W flat/B + F − λ R = O(λ²)  at every resolved site
```

So `W < 0` needs `run A < (1 − 1/r) B`. That can happen through `A < 0`
(second-order S debit), through `0 ≤ A < B`, or through `run ≪ 1` (an
incoming c/b real below its PDF threshold).

## What is checked

1. **No perturbation.** `events.lhe`, `first_audit.dat` and `mint_audit.dat` are
   byte-identical for three binaries on the same grids and seed: the pristine
   one, the instrumented one with the dump off, and the instrumented one with
   the dump on (`identity.txt`).
2. **Replay.** A NumPy replica of `split_real`, `compete` and `combine_first`
   (all three kernels, run_hard, remnant) reproduces the production
   `k, y, F, F^(1), F^(2), base, half_diff, W, H*, S0, E0` and debits. `r`, `C`,
   `C13`, `B` and `N` are rebuilt from the raw weight lines (types 1, 8, 9, 10
   and 13, G included).
3. **Before abs.** `W = E[B y + k(A − B)]/2` and the explicit
   `W = E/(2D)[B Rs + m(run A − B)]` hold from the native `r, C` at every Y
   mark. The cancelled term `B E m/(2D)` is summed next to `|W|`.
4. **Crossed remnant.** `A_l = N − F^(3−l) − debit_(3−l)` holds on every Born
   row, and the sum rule `S0 + ΣW = N − ΣF_dep` holds at every point.
5. **Same Y point.** The native `R − C`, `H*/2` and `W` are compared mark by
   mark, in Y-estimator units `B/(2 flat g)`:
   - counts and mass fractions;
   - the origin of negative `W` (`A < 0`, `0 ≤ A < B`, `A ≥ B` with
     `run < 1 − 1/r`, heavy-flavour floor, rows with `N ≤ 0`);
   - violations of the bound `W < 0 ⇒ run A < (1 − 1/r) B` (0 everywhere).
6. **Branches with denominators.** X folds and Y sites are counted by every
   `split_real` branch:
   - Born failure, sub-cut, c/b floor and signed `R < 0`;
   - `C < 0`, `C = 0` (MC dead zone), `0 < C < R/r` (target clamp), native,
     and `C > rR` (kernel clamp).

   Each branch also gets its mass (`r, C, m, Rs, F`) and its share of `F`. The
   checks also cover `m/C`, `ΣRs/ΣR`, screen saturation and minimum `d`, the
   debit, `A/B`, `half_diff`, `F_dep/F_raw` and `S0/B`.
7. **Classes.** The negative fractions of S0, W and F are reported in two ways:
   - as sums over the sample points;
   - at integrand level, from `first_audit.dat` of the same run (ratios of
     integrals before unweighting, with the cost `(1 − 2f)^-2`).
8. **Coupling scaling.** The residuals of `W1, H1, W2, S0, W + F` fall with
   powers 1, 1, 3, 2 and 2. The power is measured on λ ∈ [2^-20, 2^-14], with
   the window moved up past the 1e-13 rounding floor.
   - At most 3 rows per residual may be off by more than 0.03. They are listed
     in `tables.md`.
   - For those rows the local power at the last two λ above 1e-14 must be within
     0.03. They are rows with a small leading coefficient.
   - `neg(H*)/λ` tends to a constant, while `neg(W)/λ` is exactly 0 for λ ≤ 1/16
     (jet: ≤ 1/64).
9. **X and Y carry the same real.** This is checked two ways:
   - Mirror runs put the Y sites on the X points. `r`, `r/flat`, `C`, `C13`,
     `q`, `g` and `run` agree to about 1e-14, and the other legs are zero.
   - On 12000 imode-1 points (the integration measure), the X folds and both
     Poisson lists estimate the same `∫Rs`, per leg and per q bin; the pulls are
     below 4. imode 2 cannot be used for this, because it picks cells by the
     envelope.
10. **Edges on the replica.** Head rows are modified to cover:
    - Born-cut failure, and one empty list;
    - signed and clamped `C`;
    - a saturated screen;
    - `run → 0`, where `W → H*/2`: the cancellation needs the Born part of the
      S emission.

## Results

Generated by `python3 pointwise.py --overview evidence/v6`. The test checks
that this block is current. Per-channel detail with all denominators is in
`evidence/v6/<chan>/tables.md`.

<!-- overview start -->
| quantity | top | dy | higgs | jet |
|---|---|---|---|---|
| events accepted / imode-2 trials | 150 / 777 | 300 / 1187 | 300 / 1018 | 200 / 1970 |
| points (without sites) | 777 (0) | 1175 (0) | 1018 (0) | 1842 (450) |
| Born rows with B > 0 | 777 | 2350 | 1018 | 2784 |
| replay / sum rule / crossed (max rel.) | 2e-17 / 2e-17 / 2e-17 | 1e-17 / 2e-16 / 2e-16 | 8e-18 / 1e-17 / 2e-17 | 1e-16 / 7e-17 / 2e-16 |
| explicit cancellation W = E/(2D)[B Rs + m(run A - B)] | 1.9e-16 | 1.6e-16 | 2.9e-16 | 5.4e-16 |
| X marks: C = 0 (dead zone) / target clamp / native / kernel clamp | 39% / 18.2% / 28% / 10.3% | 39.1% / 19.6% / 30% / 2.29% | 43% / 18.5% / 30.7% / 0.348% | 39.1% / 14.4% / 19.6% / 3.66% |
| resolved Y marks | 828494 | 139543 | 923693 | 1428817 |
| negative at the same Y marks: R - C / H* / W | 41.3% / 40.9% / 2.27% | 32.4% / 31.9% / 0.407% | 66.7% / 66.6% / 5.4% | 33.8% / 32.2% / 6.22% |
| negative mass fraction there: R - C / H* / W | 0.664 / 0.593 / 3.99e-08 | 0.184 / 0.197 / 3.5e-05 | 0.24 / 0.091 / 1.62e-08 | 0.388 / 0.367 / 0.116 |
| Y marks with W1 < 0 / with H1 < 0 | 0 / 341811 of 746121 (45.8%) | 0 / 45200 of 128265 (35.2%) | 0 / 616329 of 869465 (70.9%) | 0 / 482283 of 1226763 (39.3%) |
| negative W mass (resolved Y): A < 0 / 0 <= A < B / A >= B; with run < 1 - 1/r | 69.8% / 5.91% / 24.3%; 30% | 60.6% / 39.4% / 0%; 0% | 2.36% / 10.4% / 87.2%; 94.5% | 99.4% / 0.56% / 0.000579%; 0.00648% |
| rows with N <= 0; lists with A_l < 0 | 0; 2 | 10; 35 | 1; 2 | 74; 395 |
| Y marks with C > 0: sum m / sum C; marks with m/C < 1 (X and Y) | 0.997; 30664 of 788257 (3.89%) | 0.9992; 2146 of 147777 (1.45%) | 0.9996; 1418 of 913864 (0.155%) | 0.9961; 45799 of 1296206 (3.53%) |
| screens saturated | 140 of 84502 (0.166%), min d 0.681 | 978 of 73923 (1.32%), min d 0.0358 | 33 of 83088 (0.0397%), min d 0.596 | 2413 of 177307 (1.36%), min d 0.0207 |
| F_dep / F_raw median; sum abs(F1 - F2) / sum abs(F_raw) | 0.893; 0.0346 | 0.986; 0.0423 | 0.993; 0.0114 | 0.887; 0.0457 |
| S0 / B median | 1.99e-07 | 0.0117 | 8.51e-07 | 3.83e-06 |
| integrand level neg. fraction S0 / W / F | 5.1e-10 / 3.7e-08 / 0 | 0.00013 / 3.5e-05 / 3.4e-12 | 9.1e-10 / 1.6e-08 / 1e-11 | 0.85 / 0.12 / 6.2e-12 |
| integrand level share S0 / W / F | 0.000283% / 90.7% / 9.31% | 2.51% / 88.4% / 9.06% | 0.000773% / 90.9% / 9.14% | 0.188% / 71.2% / 28.6% |
| integrand level all classes: neg. fraction (cost) | 3.37e-08 (1) | 3.4e-05 (1) | 1.47e-08 (1) | 0.0842 (1.446) |
| negative H*/2 alone over abs W (integrand level) | 0.0581 | 0.0153 | 0.00422 | 0.0491 |
| power of W/lam - W1 (expected 1): median (rows off > 0.03) | 1.0000 (0) | 1.0000 (0) | 1.0000 (0) | 1.0000 (0) |
| power of H*/lam - H1 (expected 1): median (rows off > 0.03) | 1.0000 (0) | 1.0000 (0) | 1.0000 (0) | 1.0000 (0) |
| power of W - lam W1 - lam^2 W2 (expected 3): median (rows off > 0.03) | 2.9998 (0) | 3.0000 (0) | 2.9997 (0) | 2.9996 (0) |
| power of S0 - B - lam W0_1 (expected 2): median (rows off > 0.03) | 2.0000 (0) | 2.0000 (2) | 2.0000 (0) | 2.0000 (1) |
| power of 2 g W flat/B + F - lam R (expected 2): median (rows off > 0.03) | 2.0000 (0) | 2.0000 (0) | 2.0000 (0) | 2.0000 (0) |
| neg(W)/lam at lam = 2^-10; neg(H*)/lam there | 0; 9.84e+04 | 0; 3.49e+04 | 0; 2.43e+03 | 0; 372 |
| mirror max rel. r/flat, C (pairs) | 1.5e-14, 3.8e-14 (33152) | 7.5e-16, 3.2e-15 (39232) | 6.8e-16, 1.5e-14 (15392) | 1.8e-14, 3.7e-14 (60000) |
| X/Y imode-1, all legs: Y/X (pull) | 0.9861 (-0.59) | 0.9989 (-0.07) | 1.005 (+0.28) | 1.021 (+1.10) |
<!-- overview end -->

Findings:

1. **The leading cancellation holds exactly, before abs.**
   - It holds at every resolved Y mark, 3.3M marks in all.
   - `W1 ≥ 0` everywhere, while `H*` is first-order negative: `H1 < 0` on
     35–71 % of the marks.
   - `neg(W)/λ = 0` for λ ≤ 1/16 (top, dy, Higgs) and λ ≤ 1/64 (jet).
     `neg(H*)/λ` tends to a nonzero constant.
2. **At the physical coupling (λ = 1), the mass that would be negative in `H*`
   moves into `W`.**
   - Negative `H*/2` alone over |W| is 0.058 (top), 0.015 (dy), 0.004 (Higgs)
     and 0.049 (jet), at integrand level.
   - Negative `W` is 3.7e-8, 3.5e-5, 1.6e-8 and 0.116 of |W|.
3. **The jet's negative W is S-debit, not `H*`.**
   - 99.4 % of the negative W mass has `A < 0`, and 87 % of it sits on the 74
     of 2784 Born rows with `N ≤ 0`; 395 of 5568 lists have `A_l < 0`.
   - The term is O(λ²): it is gone for λ ≤ 1/16, but at λ = 1 it gives 0.116 of
     |W|. All classes together give 0.084 (cost 1.45).
   - S0 is 85 % negative, but it is only 0.19 % of |all|.
   - Caveat: this uses the small private imode-1 envelope.
4. **run_hard F leaves `B E m (run − 1)/D`.**
   - Where `run ≪ 1` — an incoming c/b real below its threshold in an ISR
     sector, e.g. top `501` — `W ≈ H*/2 < 0` even for `A ≥ B`.
   - It accounts for 97 % (top) and 99 % (Higgs) of the negative W marks, and
     for 30 % and 94.5 % of their negative W mass. That mass is tiny: 4e-8 and
     1.6e-8 of |W|.
   - The replica test with `run → 0` shows `W = H*/2`. This term is O(λ²) only
     because `run(λ) = 1 + O(λ)`; it is not suppressed where the PDF ratio
     itself is small.
5. **MC dead zone.** `C = 0` on 39–43 % of X marks. Their `R` goes entirely to
   `F` (28–49 % of the raw `F`), and none of it to `W`.
   - The target clamp (`0 < C < R/r`, `Rs = rC < R`) holds 14–20 % of X marks,
     and 48–65 % of the raw `F`.
   - The kernel clamp (`C > rR`) holds 0.3–10 %.
   - `Σm/ΣC` over resolved Y marks is 0.996–0.9996; `m/C < 1` on 0.2–3.9 % of
     the marks with `C > 0`.
6. **Remnant and S0.**
   - `F_dep/F_raw` has a median of 0.89–0.99.
   - `Σ|F^(1) − F^(2)|/Σ|F_raw|` is 0.011–0.046.
   - `S0/B` has a median of 2e-7 (top), 0.012 (dy), 9e-7 (Higgs) and 4e-6 (jet).
     With `qcut = 1` the Sudakov survival empties the Born-like class: the
     median survival of a resolved Y mark is 0.005, 0.21, 0.009 and 0.015.
7. **Signed reals.** Signed reals (`R < 0`, 8–131 marks per channel) give a
   first-order negative `F` that is negligible: at most 1e-11 of |F|.

## Reproduce

Everything runs on private copies at nice 18, on at most 3 cores, with
`OPENBLAS_NUM_THREADS=1`. Source `env.sh` first.

```
source env.sh                                       # workspace root
T=$PWD/MadGraph7/tests/validation/deltar/local_emission/pointwise
W=$PWD/local_radiation/pointwise6; R=$PWD/local_radiation
# top (dy: dy_anchor, P0_uxu_emep, smoke/anchor_dy, 300 events)
$T/run_pointwise.sh setup $R/runs/top_anchor $W/top P0_gg_ttx
P=$W/top/SubProcesses/P0_gg_ttx
$T/run_pointwise.sh grids $P $R/runs/top_anchor/SubProcesses/P0_gg_ttx/GF2.0 GF_prod
$T/run_pointwise.sh grids $P $R/smoke/anchor_gg/SubProcesses/P0_gg_ttx/GF2.0 GF_smoke
SEED=GF_prod  $T/run_pointwise.sh run $P 150 $W/out/top        # fails on any byte difference
SEED=GF_smoke $T/run_pointwise.sh xy  $P 12000 $W/out/top/xy_imode1.json > $W/out/top/xy.log
python3 $T/pointwise.py $W/out/top/pointwise.dat.gz --mirror $W/out/top/mirror.dat.gz \
        --json $W/out/top/summary.json > $W/out/top/analyse.log
$T/run_pointwise.sh pack $P $W/out/top $T/evidence/v6/top 571 1,2
# higgs: grids from runs/higgs_anchor GF1.0 (GF_prod); X/Y from a private seed
SEED=GF_seed $T/run_pointwise.sh seed $W/higgs/SubProcesses/P0_gg_x0_no_ta
# jet: production imode-0 grids + private imode-1 envelope, for events and X/Y
SEED=GF_seed $T/run_pointwise.sh seed $W/jet/SubProcesses/P0_gu_uemep \
        $R/runs/jet_anchor/SubProcesses/P0_gu_uemep/GF1.0
python3 $T/pointwise.py --overview $T/evidence/v6        # paste between the markers above
OPENBLAS_NUM_THREADS=1 pytest -p no:cacheprovider $T
```

Head points:

| chan | head | mirror head |
|---|---|---|
| top | 571 | 1,2 |
| dy | 345,533 | 1–4 |
| higgs | 637 | 19,35 |
| jet | 1230,1614 | 6,22 |

The full dumps (0.03–0.2 GB each) stay in `local_radiation/pointwise6/out/`.

`seed` reproduces the private grids byte for byte. `xy` must start from imode-0
grids (`mint0`): imode 1 cannot read trained imode-1 grids, whose envelope rows
are read only for imode ≥ 2 (`mint_module.f90`). Do not edit `run_pointwise.sh`
while it runs, because bash reads the script lazily.

## Files

| file | role |
|---|---|
| `instrument.py` | Adds the read-only dump to a **private copy** of `deltar_local.f`. It accepts the v6 hashes (H, B, C extended at the end; new D record) and the legacy v3 anchors, and refuses the live Template and anything else. |
| `run_pointwise.sh` | `setup`, `grids`, `seed`, `run` (ref/off/on/mirror plus byte comparison), `xy` (imode 1 through a FIFO), `pack` (evidence dir with PROVENANCE) |
| `pointwise.py` | Parser and exact replica (v3 and v6), analytic coefficients, λ scan, branch and class accounting, mirror and X/Y checks, `--audit`, `--tables`, `--overview` |
| `test_pointwise.py` | v6 tests on `evidence/v6` (numpy and pytest only, a few seconds) |
| `test_legacy_v3.py` | Unchanged checks of the legacy v3 evidence with the generalised replica |
| `evidence/v6/<chan>/` | `PROVENANCE.txt`, `identity.txt`, `summary.json` (all points plus mirror), `xy_imode1.json`, `audit_classes.json`, `tables.md` (generated, tested), `head.dat.gz`, `mirror_head.dat.gz` (≤ 150 kB per channel) |
| `evidence/legacy_v3/{dtop,ddy,jet}/` | Legacy evidence (see below) |

## What this can and cannot prove

**Can.** On real MG7 points, the production arithmetic of the v6 code above:

- implements `W = [H* + E k A]/2` with the `−B E m/D` of `H*` cancelled before
  abs;
- has a leading `W` that is the positive screened real;
- has negative `W` only at second order, given by the explicit `W2`;
- conserves the crossed remnant and the sum rule exactly;
- evaluates the same `R` at X and Y, with a matching Poisson measure at
  leading order (statistically, a few % per leg and q bin);
- leaves events and audits unchanged when it is observed.

**Cannot.**

1. The λ scan models the coupling expansion at fixed kinematics and draws, with
   one-loop running and power-law PDF evolution. It does not vary α_s, scales or
   PDFs inside the matrix elements, and it says nothing about the size of the
   second-order terms at λ = 1. Those sizes are reported as they are (jet).
2. Pointwise identities are conditional on the draws. Unbiasedness of the
   two-list estimator is checked here only at leading order (X/Y) and
   statistically in `../test_first.py`.
3. It says nothing about showered distributions, the Pythia continuation,
   NLL/LL accuracy, or the coverage of `g`.
4. Errors common to X and Y (a wrong `R`, PDF or Born) are invisible to the
   mirror test.
5. Negative fractions come from 150–300 dummy-normalised events. The jet uses a
   small private envelope, so its numbers are indicative. The integrand-level
   ratios (`audit_classes.json`) do not depend on the unweighting, but they
   carry MC error from 777–1970 trials.
6. `F` is deposited on X folds only. At a Y site it is evaluated only for the
   `W + F` check.
7. It validates the code with the hashes above. Any later edit to
   `deltar_local.f` or `deltar_first.f90` needs new anchors in `instrument.py`
   and a port of the replica.

## Legacy v3 evidence

`evidence/legacy_v3/` holds the earlier evidence for the v3 smoke code and the
Template of 2026-12-16 20:24 (`runs/jet_local`), which predates the kernel,
remnant and run_hard options. The channels are dtop, ddy and jet, with
`identity.txt`, `summary.json`, `xy_imode1.json` and the heads.
`test_legacy_v3.py` re-analyses it with the current `pointwise.py`, which still
replays v3 (kernel 0, dressed target, no remnant), so the generalised replica
stays tied to the old numbers.

Main v3 results:

- The `b K` cancellation held before abs (to 4e-15).
- `W1 ≥ 0` held everywhere.
- `neg(W)/λ = 0` for λ ≤ 1/16.
- The jet's negative W was 20 % of |W|, again from `A < 0` rows.
