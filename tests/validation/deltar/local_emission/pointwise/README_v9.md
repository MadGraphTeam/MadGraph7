# Pointwise Eq. (49) tests with sharing and ordered subtraction

This extends the v6 package in this directory (`README.md`, `evidence/v6`,
`test_pointwise.py` and the legacy v3 files are unchanged) to the live
Template snapshot of **2026-12-16 22:46 UTC**. The eight tested files
match MadGraph7 commit `b7b15bfd82` byte for byte. That version adds three
optional `deltar_mode=3` controls and schema-4 (IDE 18) grid markers.

- `deltar_shared` = ρ: shared folding of the subtracted real `u = R − C_FKS − F`.
- `deltar_ordered`: raw-F ordered debit of the hard complement.
- `deltar_fsr_ptmin`: the massive-FSR pTorig band, which needs `deltar_ordering 1`.

The question is whether, in this code, the `−B E m/D` of `H*` still cancels
against the Born part of the first S emission. That must hold before abs, with
the leading radiative weight equal to the positive screened real. It must also
hold with the ordered debit and the sharing switched on, and neither control may
add an O(α) bias (Eqs. 43–54 of `docs/MCatNLO_Delta_toy_model_v009.pdf`,
especially Eq. 49).

**Short answer.**

- **The cancellation holds exactly, before abs, in all nine configurations.**
  This covers both the ordered raw-F debit and the crossed u sampling. The
  coupling expansion has `W = λ B Rs/(2D) + O(λ²)` with no negative leading
  term: 0 of 68k (jet) and 94k (top) marks.
- **No O(α) bias was found** — no `A − B` term at first order, and no
  difference between the sharing estimators beyond statistics. The
  sharing-bias test is weak, though: it resolves only about 15 % (jet) and 5 %
  (top) of `∫a u`.
- **`deltar_fsr_ptmin` makes an O(α) change by design.** In the band, Eq. 49
  is replaced by a Born projection: 19 % of the resolved real mass in gg → tt̄
  is involved.
- **Negative weights:**
  - ordered: slightly worse;
  - sharing (ρ = 1): better in DY+jet (5.22 % → 4.34 %, cost 1.247 → 1.199),
    but it adds variance and heavy-tailed `A` in tt̄.
  - Details are in [Findings](#findings).

## What was run

All runs used private copies under `local_radiation/pointwise9/` (no export,
Template or other file was touched), nice 18, at most 2 processes,
`OPENBLAS_NUM_THREADS=1`.

1. **Port.** `run_pointwise9.sh port` copies `runs/jet_anchor` (P0_gu_uemep,
   gu → u e⁺e⁻) and `runs/top_anchor` (P0_gg_ttx), both v6 exports. It then
   overwrites the eight Template files that changed since v6 with a snapshot of
   the live Template taken at 22:46:56 UTC: `deltar_local.f`, `deltar_first.f90`,
   `fks_singular.f`, `mint_module.f90`, `driver_mintMC.f`, `write_event.f`,
   `run.inc` and `setrun.f`. The snapshot is `local_radiation/pointwise9/snap`,
   with `SHA256SUMS`, `live.diff` and `HEAD`. Source and the P directory are
   rebuilt from scratch. The exports matched the v6 Template byte for byte, so
   the ported copy is the live code.
   - `FKS_params.dat` differs only in a comment.
   - `banner.py` affects only `run_card.inc`, which carries the v9 lines
     explicitly.
2. **Build.** `run_pointwise9.sh build` makes one pristine and one instrumented
   binary per configuration. The configuration is a set of lines appended to
   the export's `run_card.inc` (`cfg_lines`).
   - Jet: `c0` (defaults), `c1` (ordered), `c2` (shared 1), `c3` (ordered +
     shared 1).
   - Top: `c0`, `c3`, `t1` (ordering 1), `t2` (ordering 1, fsr_ptmin 0.5 GeV =
     Pythia `TimeShower:pTmin`), `t3` (ordering 1, fsr_ptmin 0.5, ordered,
     shared 1).
   - The other settings are those of the anchors: kernel 1, remnant T,
     run_hard F, screen 1, pt0 0, project F, qcut 1, ratio 1.5, running and pdf
     T, folding 2 2 1.
3. **Integration runs.** `run_pointwise9.sh int` runs one imode-1 iteration of
   1500 points from the imode-0 (step 0) grids.
   - Grids: jet `9caff4b4…`, the production `jet_anchor` GF1.0; top
     `6f40c97e…`, `smoke/anchor_gg` GF2.0.
   - Three runs with the same input: pristine, instrumented with the dump off,
     and instrumented with the dump on. `mint_grids`, `grid.MC_integer`,
     `res_1`, `results.dat` and `res.dat` (without its wall-time column) are
     byte-identical in all eleven runs.
   - Within a channel, every configuration sees **the same MINT draws and
     Poisson sites** (checked).
   - Imode 1 samples the integration measure. Class sums over the points are
     therefore integrand-level integrals before unweighting.
4. **Mirror runs.** Separate 300-point mirror runs (jet c3, top t3) put the
   Poisson sites on the X points.
5. **Grid guard** (`evidence/v9/grid_guard.txt`), in imode 2:
   - the v6-era trained grids (IDE 18 version 2) are refused;
   - schema-4 grids from the c3 run generate 20 events with the c3 binary and
     are refused by the c0 binary ("settings differ").

## The identity under test (live code)

Per mark of a Poisson site of list l:

```
m = min(max(0,C), ratio r),  Rs = min(r, ratio m),  D = max(sum m run, flat g)
h = B S (Rs - m)/D                                   (H*, run_hard F)
W = [h + S k A_mark]/2 = S/(2D) [B Rs + m (run A_mark - B)]
crossed:  A_mark = N - F_dep - debit_(3-l) + shift + shared_(3-l) +- half_diff_F
ordered:  A_mark = N - sum_{a: q_a >= q_mark} F_a(raw) - debit_(3-l) + shift + shared_(3-l)
          A_0    = N - sum_a F_a(raw) - debit_(3-l) + shift + shared_(3-l)   (empty)
shared:   shift = -sum_X a u,   shared_L = sum_{p in L} deposit a u/g,   a = g/(g+rho),
          u = (R - C_FKS) - F of the fold/site and leg   (MC and G records cancel)
```

The `−B S m/D` of `h` cancels the `+B S k` part of the S emission identically.
In every variant `A_mark = B + O(λ)`, because `N − B`, `F`, `debit`, `shift` and
`shared` are all first order. So
`W = λ B S Rs/(2D) + λ² (…)`, with `S → 1` and `D → flat g` at leading order.
A negative `W` therefore needs `run A_mark < (1 − Rs/m) B`, which is second
order.

The replica in `pointwise9.py` follows `local_combine` and `combine_first`
operation by operation. It reuses the v6 `split_real`, `compete` and
`survival_above` of `pointwise.py`, adds the ordered offsets and the sharing,
and rebuilds `R − C_FKS` from the raw weight lines (types 1, 4–6, 8–10, 12, 13).
It refuses screens other than 1, `pt0 > 0`, `project` and kernel 0, which are
not covered.

## Results

Generated by `python3 pointwise9.py --overview evidence/v9`. The test checks
that this block is current. Column `[dump]` is the configuration of the run.
The other `[…]` rows are same-draw counterfactuals computed by the replica:

- the ordered toggle on every dump;
- sharing on or off where the dump holds site S records.

They are validated against the other binaries by the cross checks below.

<!-- overview9 start -->
| quantity | jet/c0 | jet/c1 | jet/c2 | jet/c3 | top/c0 | top/c3 | top/t1 | top/t2 | top/t3 |
|---|---|---|---|---|---|---|---|---|---|
| settings | ord 0, shared 0, ordered F, ptmin 0 | ord 0, shared 0, ordered T, ptmin 0 | ord 0, shared 1, ordered F, ptmin 0 | ord 0, shared 1, ordered T, ptmin 0 | ord 0, shared 0, ordered F, ptmin 0 | ord 0, shared 1, ordered T, ptmin 0 | ord 1, shared 0, ordered F, ptmin 0 | ord 1, shared 0, ordered F, ptmin 0.5 | ord 1, shared 1, ordered T, ptmin 0.5 |
| imode-1 points / Born rows | 1405 / 2810 | 1405 / 2810 | 1405 / 2810 | 1405 / 2810 | 1500 / 1500 | 1500 / 1500 | 1500 / 1500 | 1500 / 1500 | 1500 / 1500 |
| replay / fx / sum rule (max rel.) | 3.1e-16 / 5e-17 / 6e-16 | 3.1e-16 / 5e-17 / 5.1e-16 | 1.3e-15 / 4.5e-17 / 6.1e-16 | 1.3e-15 / 4.5e-17 / 6.1e-16 | 2.6e-16 / 2.3e-17 / 5.6e-16 | 2.6e-15 / 2.3e-17 / 6e-16 | 2e-16 / 1.8e-17 / 4.9e-16 | 2e-16 / 1.8e-17 / 5.6e-16 | 8e-15 / 1.8e-17 / 4.4e-16 |
| W = S/(2D)[B Rs + m(run A_mark - B)] (max rel.) | 1.5e-16 | 1e-16 | 1.3e-16 | 1.3e-16 | 4.3e-17 | 4.7e-17 | 5.2e-17 | 5.2e-17 | 4.6e-17 |
| ordered: A_mark = N + shift + shared - debit - sum_{q_a>=q} F_a | n/a | 1.3e-15 | n/a | 1.1e-15 | n/a | 7.9e-16 | n/a | n/a | 7.6e-16 |
| resolved Y marks; negative R-C / H* / W there | 960759; 39.4% / 37.5% / 7.41% | 960759; 39.4% / 37.5% / 8.23% | 960759; 39.4% / 37.5% / 6.25% | 960759; 39.4% / 37.5% / 6.63% | 1435911; 45.7% / 45.3% / 2.68% | 1435911; 45.7% / 45.3% / 2.6% | 1455023; 46% / 45.3% / 2.52% | 1442217; 45.7% / 45.7% / 2.63% | 1442217; 45.7% / 45.7% / 2.63% |
| neg H*/2 over abs W; neg W over abs W (marks) | 0.0482; 0.0756 | 0.0481; 0.0765 | 0.0511; 0.064 | 0.051; 0.0645 | 0.0584; 1.13e-07 | 0.0586; 1.09e-07 | 0.0626; 1.55e-08 | 0.063; 2.26e-08 | 0.0627; 9.53e-05 |
| neg W mass: A_mark < 0 / 0..B / >= B | 99.2% / 0.844% / 0.00068% | 99.2% / 0.808% / 0.000617% | 99.1% / 0.912% / 0.000708% | 99.1% / 0.924% / 0.000565% | 76.6% / 14.3% / 9.06% | 84.5% / 5.88% / 9.62% | 51.4% / 26.6% / 22.1% | 35.4% / 24.5% / 40.1% | 100% / 0.00231% / 0.00919% |
| scan: W1 < 0 / H1 < 0 of marks | 0 / 27030 of 68411 | 0 / 27030 of 68411 | 0 / 27030 of 68411 | 0 / 27030 of 68411 | 0 / 43307 of 94615 | 0 / 43307 of 94615 | 0 / 43454 of 94476 | 0 / 42804 of 93717 | 0 / 42804 of 93717 |
| scan power W/lam - W1 (off); H/lam - H1 | 0.99999 (0); 0.99999 | 0.99999 (0); 0.99999 | 0.99999 (0); 0.99999 | 0.99999 (0); 0.99999 | 0.99998 (0); 0.99999 | 0.99998 (0); 0.99999 | 0.99998 (0); 0.99999 | 0.99998 (0); 0.99999 | 0.99998 (0); 0.99999 |
| scan power S0 - B; A_mark - B | 0.99998; 1 | 0.99998; 1 | 0.99998; 1 | 0.99998; 1 | 0.99998; 0.99999 | 0.99998; 0.99999 | 0.99997; 0.99999 | 0.99998; 0.99999 | 0.99998; 0.99999 |
| scan neg(W)/lam = 0 for lam <=; neg(W)/lam, neg(H)/lam at 2^-10 | 0.0156; 0, 235 | 0.0156; 0, 235 | 0.0156; 0, 235 | 0.0156; 0, 235 | 0.0625; 0, 400 | 0.0625; 0, 400 | 0.0625; 0, 387 | 0.0625; 0, 390 | 0.0625; 0, 390 |
| [dump] neg fraction S0 / W / F; all (cost) | 0.275 / 0.0756 / 6.89e-14; 0.0522 (1.25) | 0.302 / 0.0765 / 6.89e-14; 0.0529 (1.25) | 0.337 / 0.0639 / 6.89e-14; 0.0434 (1.2) | 0.374 / 0.0644 / 6.89e-14; 0.0438 (1.2) | 5.09e-08 / 9.71e-08 / 0; 8.8e-08 (1) | 6.3e-08 / 9.57e-08 / 0; 8.68e-08 (1) | 1.47e-10 / 1.13e-08 / 0; 1.02e-08 (1) | 9.35e-10 / 1.16e-08 / 0; 1.05e-08 (1) | 1.74e-08 / 9.53e-05 / 0; 8.62e-05 (1) |
| [crossed] neg fraction S0 / W / F; all (cost) | 0.275 / 0.0756 / 6.89e-14; 0.0522 (1.25) | 0.275 / 0.0756 / 6.89e-14; 0.0522 (1.25) | 0.275 / 0.0756 / 6.89e-14; 0.0522 (1.25) | 0.275 / 0.0756 / 6.89e-14; 0.0522 (1.25) | 5.09e-08 / 9.71e-08 / 0; 8.8e-08 (1) | 5.09e-08 / 9.71e-08 / 0; 8.8e-08 (1) | 1.47e-10 / 1.13e-08 / 0; 1.02e-08 (1) | 9.35e-10 / 1.16e-08 / 0; 1.05e-08 (1) | 9.35e-10 / 1.16e-08 / 0; 1.05e-08 (1) |
| [ordered] neg fraction S0 / W / F; all (cost) | 0.302 / 0.0765 / 6.89e-14; 0.0529 (1.25) | 0.302 / 0.0765 / 6.89e-14; 0.0529 (1.25) | 0.302 / 0.0765 / 6.89e-14; 0.0529 (1.25) | 0.302 / 0.0765 / 6.89e-14; 0.0529 (1.25) | 8.18e-08 / 8.87e-07 / 0; 8.04e-07 (1) | 8.18e-08 / 8.87e-07 / 0; 8.04e-07 (1) | 5.72e-08 / 1.13e-08 / 0; 1.02e-08 (1) | 3.52e-07 / 1.29e-08 / 0; 1.17e-08 (1) | 3.52e-07 / 1.29e-08 / 0; 1.17e-08 (1) |
| [crossed+shared] neg fraction S0 / W / F; all (cost) | - | - | 0.337 / 0.0639 / 6.89e-14; 0.0434 (1.2) | 0.337 / 0.0639 / 6.89e-14; 0.0434 (1.2) | - | 2.53e-08 / 8.64e-08 / 0; 7.84e-08 (1) | - | - | 1.05e-09 / 9.55e-05 / 0; 8.65e-05 (1) |
| [ordered+shared] neg fraction S0 / W / F; all (cost) | - | - | 0.374 / 0.0644 / 6.89e-14; 0.0438 (1.2) | 0.374 / 0.0644 / 6.89e-14; 0.0438 (1.2) | - | 6.3e-08 / 9.57e-08 / 0; 8.68e-08 (1) | - | - | 1.74e-08 / 9.53e-05 / 0; 8.62e-05 (1) |
| [dump] share S0 / W / F | 0.00062 / 0.689 / 0.311 | 0.000582 / 0.689 / 0.31 | 0.000544 / 0.676 / 0.323 | 0.000508 / 0.676 / 0.323 | 2.9e-06 / 0.907 / 0.0932 | 2.84e-06 / 0.906 / 0.0936 | 7.87e-07 / 0.904 / 0.0956 | 5.93e-06 / 0.904 / 0.0956 | 5.67e-06 / 0.905 / 0.0951 |
| sharing: X vs site estimate of int a u (pull); var(moved)/var(X) | - | - | -0.072 vs -0.0825 (-0.89); 0.732 | -0.072 vs -0.0825 (-0.89); 0.732 | - | 38.2 vs 37 (-0.68); 1.3 | - | - | 36.6 vs 37.8 (+0.60); 1.47 |
| sharing per leg pulls | - | - | 1:-1.8, 2:-0.7, 3:+1.2 | 1:-1.8, 2:-0.7, 3:+1.2 | - | 1:-1.2, 2:+0.6, 3:-1.7, 4:+0.2 | - | - | 1:+1.5, 2:+0.4, 3:-1.1, 4:-1.6 |
| mirror (300 pts): site vs X per volume: R; S records per type; net R-C_FKS (pairs) | - | - | - | 1.8e-14; 6e-14; 4.5e-09 (10560; x-only 0, y-only 0) | - | - | - | - | 5.5e-15; 3e-14; 1.3e-08 (9600; x-only 0, y-only 0) |
| fsr band: X / Y marks; R share of resolved X R; max W,F there | 0 / 0; 0; 0 | 0 / 0; 0; 0 | 0 / 0; 0; 0 | 0 / 0; 0; 0 | 0 / 0; 0; 0 | 0 / 0; 0; 0 | 0 / 0; 0; 0 | 2180 / 12806; 0.193; 0 | 2180 / 12806; 0.193; 0 |
<!-- overview9 end -->

**Same-draw cross checks** (`evidence/v9/<chan>/cross_*.json`). The replica
runs on dump A with the controls of build B and is compared with dump B, over
all 1405 or 1500 points. The draws and the native inputs are identical in every
pair. `W`, `w0` and `base` agree to at most 1.3e-15:

- jet c0 → c1 (ordered on);
- jet c3 → c2 (ordered off);
- jet c3 → c0 (both off);
- top c3 → c0;
- top t3 → t2.

So the counterfactual rows of the table are what the code would produce.

**Defaults equal v6.** With all controls off, the unchanged v6 replica
(`pointwise.py`) replays the live code (heads of jet/c0 and top/c0, about
1e-18).

**Sharing variance.** From `evidence/v9/sharing_variance.txt`, the variance
over points of the signed estimate `N` versus `N + moved` is:

| run | var(N + moved)/var(N) | corr(N, moved) |
|---|---|---|
| jet c2 | 0.887 | −0.37 |
| top c3 | 1.052 | −0.15 |
| top t3 | 1.141 | −0.06 |

## Findings

1. **Eq. 49 cancellation before abs: confirmed for the actual v9 code, in every
   configuration.**
   - The production arithmetic is replayed to ≤ 8e-15. The explicit form
     `W = S/(2D)[B Rs + m(run A_mark − B)]` holds to ≤ 1.5e-16 at all 0.96M
     (jet) and 1.44M (top) resolved marks.
   - With `deltar_ordered`, the S part of `W` uses
     `A_mark = N − Σ_{q_a ≥ q} F_a^raw − debit_(3−l) + shift + shared_(3−l)`.
     This identity is checked explicitly (≤ 1.3e-15). So the raw-F debit never
     touches the `B` that cancels `−B S m/D`. It only changes the O(α) part of
     `A`.
   - With `deltar_shared`, the u terms enter `A` only through `shift` (X) and
     `shared` of the **other** list. `A_L` stays independent of list L, so
     `E[S k A_L] = E[S k] E[A_L]`.
   - In the λ scan, `A_mark − B` and `S0 − B` fall with power 1.000, and
     `W/λ − W1` falls with power 1.000. No row deviates by more than 0.03.
   - `W1 = B Rs/(2D)` is never negative. `H1 < 0` on 40–46 % of the marks.
   - `neg(W)/λ` is exactly 0 for λ ≤ 1/64 (jet) and λ ≤ 1/16 (top), while
     `neg(H*)/λ` → 235 (jet) and 390–400 (top).
2. **No O(α) bias found, within the power of the tests.**
   - **Ordered.** The per-draw sum rule holds exactly
     (`P(empty) + P(first ≤ q) = survival_above(q)` in `compete`). The signed
     totals of ordered and crossed agree to 1e-12 on the same draws. The debit
     only moves the O(α) `F` subtraction between S events with harder and
     softer first emissions: an O(α²) change of `W` and `S0`.
   - **Sharing, mirror check.** With the sites on the X points, the site S
     records (types 4–6, 8–10, 12, 13) equal the X records per unit radiation
     volume, record by record, to 6e-14. The net `R − C_FKS` agrees to 1e-8
     relative; it cancels in soft limits. There is no record present on only one
     side (0 of 10560 and 9600 pairs), so cut failures and dead regions are
     treated identically on sites and folds.
   - **Sharing, estimates.** The X and site estimates of `∫a u` agree: overall
     pulls −0.9, −0.7 and +0.6, per-leg pulls ≤ 1.8.
   - **Sharing, test power.** The test is weak. With 1400–1500 points it would
     detect a bias only above about 15 % (jet) or 5 % (top) of `∫a u`, which is
     about 2 % and 0.7 % of σ. The exact zero-mean argument (`deposit` = J_B
     Z_X with `E[Z_X] = 1`, Campbell on g) is therefore not independently
     verified to better than that.
3. **`deltar_fsr_ptmin` is an O(α) change, by design, not a higher-order
   one.**
   - The 2180 X and 12806 Y band marks in gg → tt̄ carry 19.3 % of the resolved
     X real mass (pre-Sudakov `R`, `q > q0`).
   - There, `W = F = 0` exactly. `R − C_FKS` stays in `N` and is redistributed
     over Born-projected S0 and over other marks through `A`.
   - So in the band, Eq. 49 (`W = R + O(α²)`) is replaced by the Born
     projection of `R`. The cancellation is not violated: there is no `H*`
     there.
   - The induced shift of observables is power-suppressed in the gluon energy:
     a few GeV, against √ŝ ≥ 346 GeV (`top_support/REPORT.md`). It is the same
     region Pythia never fills. Still, it is a resolution (power) variation at
     O(α) and must be reported as such, not as a higher-order effect.
   - The band leaves the negative fractions unchanged (t1 1.02e-8, t2 1.05e-8).
4. **Negative weights** (integrand level, imode-1 measure, all classes, one
   event per weight line).
   - **DY + jet (gu):**
     - c0 0.0522 (cost 1.247);
     - ordered 0.0529, which is worse: S0 0.275 → 0.302, W 0.0756 → 0.0765;
     - shared ρ = 1: 0.0434 (cost 1.199);
     - both: 0.0438.
     - As in v6, 99 % of the negative W mass has `A_mark < 0`, a second-order
       S debit on rows with large `F` or `N ≤ 0` (48 of 2810 rows).
   - **Top (gg):** everything is ≤ 1e-7 except t3.
     - t3 (ordering 1 + sharing) has 8.6e-5. Essentially all of it comes from
       **one** point (pid 766): a list-2 site estimate `shared₂ = −310` against
       `N = 373`, `B = 358`, from several top-FSR sites (leg 4), each
       contributing `deposit u/(g+ρ)` ≈ −40.
     - The counterfactual without sharing on the same draws gives 0.0057
       instead of 35 negative W mass (`evidence/v9/top/t3_negative_W.txt`). It
       is not a band effect: with the band switched off in the replica it
       stays at 35.
     - Sharing raises the variance of the signed estimate in tt̄ (×1.05 and
       ×1.14) and lowers it in DY+jet (×0.89). "Variance reduction at fixed
       physics" (`run_card.dat` comment) therefore does not hold generally at
       ρ = 1.
     - `u` is not bounded on sites; only the weight `a/g ≤ 1/ρ` is.
5. **Mixed terms.** All negative `W` comes from the mixed term
   `S k (A_mark − B)/2`, which is O(λ²). The combinations (c3, t3) replay and
   scan like the single controls. No configuration has a first-order negative
   `W`.

## Reproduce

Source `env.sh` first. Everything runs at nice 18, with at most 2 processes.

```
T=$PWD/MadGraph7/tests/validation/deltar/local_emission/pointwise
W=$PWD/local_radiation/pointwise9-reproduction
R=$PWD/local_radiation/runs
mkdir -p "$W/snap"
git -C MadGraph7 rev-parse b7b15bfd82 > "$W/snap/HEAD"
for f in SubProcesses/{deltar_local.f,deltar_first.f90,fks_singular.f,mint_module.f90,driver_mintMC.f,write_event.f} Source/{run.inc,setrun.f}
do
    git -C MadGraph7 show "b7b15bfd82:Template/NLO/$f" > "$W/snap/${f##*/}"
done
(cd "$W/snap" && sha256sum -- *.f *.f90 run.inc > SHA256SUMS)
$T/run_pointwise9.sh port  $R/jet_anchor $W/jet P0_gu_uemep $W/snap
$T/run_pointwise9.sh build $W/jet P0_gu_uemep c0 c1 c2 c3
$T/run_pointwise9.sh port  $R/top_anchor $W/top P0_gg_ttx $W/snap
$T/run_pointwise9.sh build $W/top P0_gg_ttx c0 c3 t1 t2 t3
#  GF_mint0 = copies of the imode-0 grids (see PROVENANCE / SOURCE)
J=$W/jet/SubProcesses/P0_gu_uemep
$T/run_pointwise9.sh int $J c0 $J/GF_mint0/mint0 1500 $W/out/jet/c0        # c1 c2 c3; top: c0 c3 t1 t2 t3
$T/run_pointwise9.sh int $J c3 $J/GF_mint0/mint0 300 $W/out/jet/c3_mirror mirror
python3 $T/pointwise9.py $W/out/jet/c0/pointwise.dat.gz --scan 100 --json $W/out/jet/c0/summary.json
python3 $T/pointwise9.py $W/out/jet/c0/pointwise.dat.gz --cross $W/out/jet/c1/pointwise.dat.gz
python3 -c "import pointwise9 as p; print(p.mirror_check('$W/out/jet/c3_mirror/mirror.dat.gz'))"
python3 $T/diag9_variance.py <dumps>;  python3 $T/diag9_negative.py $W/out/top/t3/pointwise.dat.gz
$T/run_pointwise9.sh pack $W/jet $W/out/jet/c0 $T/evidence/v9/jet/c0
python3 $T/pointwise9.py --overview $T/evidence/v9          # paste between the markers
OPENBLAS_NUM_THREADS=1 pytest -p no:cacheprovider $T/test_pointwise9.py
```

`local_radiation/pointwise9/analyse_all.sh` is the driver that was used for
all analyses. The full dumps (0.04–0.26 GB each) stay in
`local_radiation/pointwise9/out/`.

## Files (v9 only)

| file | role |
|---|---|
| `instrument9.py` | v9 dump: H with all controls, plus G (g of every leg at every fold and site), C with shift, shared, no_emission and moved, and W with the ordered offset. Accepts only the `KNOWN_V9` hashes and refuses the live Template path. |
| `run_pointwise9.sh` | `port`, `build`, `int` (pristine / off / on byte identity, plus mirror), `identity`, `pack` |
| `pointwise9.py` | v9 parser and replica (ordered, shared), identities, λ scan, same-draw counterfactuals, sharing estimates, mirror, band, `--cross`, `--select`, `--overview` |
| `diag9_variance.py`, `diag9_negative.py` | sharing variance; dominant negative-W rows, with band and sharing counterfactuals |
| `test_pointwise9.py` | tests on `evidence/v9` and synthetic replica tests (about 30 s) |
| `evidence/v9/<chan>/<cfg>/` | `identity.txt`, `summary.json`, `head.dat.gz` (1 point), `PROVENANCE.txt`; `*_mirror/mirror.json`; `<chan>/cross_*.json`; `grid_guard.txt`; `sharing_variance.txt`; `top/t3_negative_W.txt` |

## What this can and cannot prove

- **Can.** The live 22:46 code (exact hashes) implements Eq. 49 before abs in
  all configurations. Neither the ordered debit nor the sharing introduces a
  first-order term in `W`. The sharing reads the same `R − C_FKS` on sites as on
  folds. The band is handled as designed.
- **Cannot:**
  1. **Distributions and events.** It says nothing about showered
     distributions, NLO+LL accuracy, or the imode-2 negative fractions after
     unweighting. Only 20 imode-2 events were made, for the guard.
  2. **λ-scan model.** The coupling expansion models only r, C, `R − C_FKS`
     and `N − B` → λ×, with running towards 1, at fixed draws.
  3. **Sharing bias.** It is tested statistically only, at the 5–15 % level
     of `∫a u`.
  4. **Settings covered.** Only ρ = 1, fsr_ptmin = 0.5 GeV and two channels
     (no DY, no Higgs). Screen 0/2, `pt0 > 0`, `project` and kernel 0 are not
     replicated.
  5. **Moving Template.** Any later edit to `deltar_local.f` or
     `deltar_first.f90` needs new anchors and hashes.
