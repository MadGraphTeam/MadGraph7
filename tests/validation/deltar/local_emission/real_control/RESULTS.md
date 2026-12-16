# Results: pure real-emission coefficients sigma_R(pT(pair) > cut)

Definitions, method and how to rerun are in `README.md`. Raw run output
(JSON per run, logs, VEGAS grids) is in the scratch area
`local_radiation/real_control/work/results/`. `results_prod.csv` here is a
copy of the summary table.

## What the numbers are

sigma_R(c) = integral of the full tree-level 2->3 real-emission density R over
pT(pair) > c, at 13 TeV pp, lambda = 1:

- **top**: `p p > t t~ j`, stable tops, MT = 173, **WT = 0** (aMC@NLO launch
  sets the top width to zero). No cuts. pT(pair) = pT(t t~).
- **DY**: `p p > e+ e- j` with gamma*/Z and their interference, MZ = 91.188,
  WZ = 2.441404 (fixed width), Gmu scheme (aEWM1 = 132.507,
  Gf = 1.16639e-5), **m_ll > 60 GeV** and no other cut. pT(pair) = pT(e+e-).
- All initial states: gg, q qbar, g q, g qbar (both orderings), with
  q = d u s c b. There are no flavour exclusions, and b and c initial states are
  included (their shares are in the tables).
- mu_F = mu_R = max(2 GeV, H_T/2), with H_T = sum of sqrt((E+pz)(E-pz)) =
  sum of m_T over **all final-state particles of the real kinematics**
  (MG7 `dynamical_scale_choice = -1` evaluated in `fks_singular.f`
  after `set_alphaS(p)` on the n+1-body momenta). PDF = nn23nlo
  (`NNPDF23nlo_as_0119_qed_mem0.grid`, member 0, MG7 `NNPDFDriver`), unmodified.
- "fixed": alpha_s = 0.118 in every power of g_s in R: alpha_s^3 for top
  and alpha_s^1 for DY. mu_R only enters through mu_F.
- "running": the same integral with alpha_s(mu_R)^{b+1} from MG7's own
  nn23nlo running (`alphas_from_grids`, asmz = 0.119, nloop = 2, as in the
  MG7 NLO run). This is the physical O(alpha_s^{b+1}) R coefficient at this
  scale choice. It is **not** the lambda-scan target.

At Born + 1 massless parton, pT(pair) = pT(parton) = leading-jet pT for any
jet algorithm, with no rapidity acceptance. Born and virtual sit at
pT(pair) = 0, so for c > 0 this is the complete fixed-order
O(alpha_s^{b+1}) coefficient of sigma(pT(pair) > c).

## Values [pb, lambda = 1]

Errors are statistical (1 sigma), max(pooled within-batch, scatter of 12
independent frozen-grid batches). Each cut has its own run with VEGAS adapted
at that cut. The 30 and 50 GeV rows are the primary targets.

### top (stable t t~), b = 2, sigma_R(lambda) = lambda^3 * value

| pT(pair) > [GeV] | fixed alpha_s = 0.118 | rel. | running alpha_s(mu_R) | rel. | gg | q qbar | qg+qbar g | b-init | c-init |
|---|---|---|---|---|---|---|---|---|---|
| 10  | 1079.988 ± 0.181 | 0.017% | 730.998 ± 0.133 | 0.018% | 0.738 | 0.046 | 0.216 | 0.007 | 0.011 |
| 20  | 675.698 ± 0.171  | 0.025% | 448.495 ± 0.119 | 0.027% | 0.699 | 0.042 | 0.259 | 0.008 | 0.013 |
| 30  | **488.913 ± 0.163** | 0.033% | 319.336 ± 0.117 | 0.037% | 0.671 | 0.039 | 0.290 | 0.009 | 0.014 |
| 50  | **302.874 ± 0.079** | 0.026% | 192.504 ± 0.053 | 0.027% | 0.629 | 0.035 | 0.336 | 0.010 | 0.016 |
| 75  | 191.968 ± 0.052  | 0.027% | 118.481 ± 0.035 | 0.030% | 0.592 | 0.031 | 0.376 | 0.010 | 0.017 |
| 100 | 131.221 ± 0.036  | 0.027% | 78.877 ± 0.023  | 0.029% | 0.564 | 0.029 | 0.407 | 0.011 | 0.017 |
| 150 | 68.667 ± 0.022   | 0.031% | 39.374 ± 0.012  | 0.031% | 0.523 | 0.025 | 0.453 | 0.011 | 0.018 |
| 200 | 39.002 ± 0.012   | 0.031% | 21.433 ± 0.007  | 0.032% | 0.492 | 0.022 | 0.486 | 0.011 | 0.017 |

### DY (e+e-, m_ll > 60 GeV), b = 0, sigma_R(lambda) = lambda * value

| pT(pair) > [GeV] | fixed alpha_s = 0.118 | rel. | running alpha_s(mu_R) | rel. | q qbar | qg+qbar g | b-init | c-init |
|---|---|---|---|---|---|---|---|---|
| 10  | 747.503 ± 0.219   | 0.029% | 832.999 ± 0.238   | 0.029% | 0.377 | 0.623 | 0.050 | 0.076 |
| 20  | 390.375 ± 0.075   | 0.019% | 420.921 ± 0.092   | 0.022% | 0.291 | 0.709 | 0.053 | 0.077 |
| 30  | **238.719 ± 0.046** | 0.019% | 250.851 ± 0.047 | 0.019% | 0.242 | 0.759 | 0.055 | 0.077 |
| 50  | **106.514 ± 0.019** | 0.018% | 107.509 ± 0.020 | 0.018% | 0.190 | 0.810 | 0.055 | 0.075 |
| 75  | 45.575 ± 0.013    | 0.028% | 44.258 ± 0.012    | 0.027% | 0.162 | 0.838 | 0.053 | 0.070 |
| 100 | 21.7759 ± 0.0056  | 0.026% | 20.5107 ± 0.0054  | 0.026% | 0.151 | 0.849 | 0.050 | 0.066 |
| 150 | 6.3139 ± 0.0013   | 0.020% | 5.6794 ± 0.0011   | 0.020% | 0.148 | 0.852 | 0.044 | 0.058 |
| 200 | 2.29836 ± 0.00046 | 0.020% | 1.99922 ± 0.00040 | 0.020% | 0.152 | 0.848 | 0.038 | 0.050 |

The channel shares are for the fixed-alpha_s value. "b-init" and "c-init"
count events with at least one b (c) or anti-b (anti-c) initial parton, so
they overlap the other columns. More digits are in `results_prod.csv` and
`work/results/summary_prod.json`.

Statistics: top pT > 10 used 7.2M points (12 x 600k). Every other cut used
2.4M points (12 x 200k), after 8 x 100k adaptation points that are not used
in the estimate.

## Normalisation to the lambda scan

With alpha_s = 0.118 * lambda in every QCD coupling (Born included) and
PDFs and mu_F independent of lambda:

    sigma_R(pT > c; lambda) = lambda^{b+1} * sigma_R(pT > c; 1)   (tables above, "fixed")
    top: b = 2 -> lambda^3;   DY: b = 0 -> lambda^1

So the expected weak-coupling limit is

    lim_{lambda -> 0} sigma_matched(pT(pair) > c; lambda) / lambda^{b+1} = sigma_R(c)

The leading corrections are O(lambda * L^2) relative, with L = log(Q/c), so the
30 and 50 GeV cuts are the cleanest. If only the emission vertex were scaled
and the top Born kept alpha_s = 0.118, the top power would be lambda^1 and
the same table value would apply. Per unit coupling the values are
sigma_R / 0.118^3 (top) and sigma_R / 0.118 (DY).

## Cross-checks

| check | quantity | value | this result | pull |
|---|---|---|---|---|
| independent phase space (`rc_check_ps.py`, tau/y/cos theta parametrisation, cut applied as a cut) | top pT > 50 (16 x 250k) | 302.785 ± 0.123 | 302.874 ± 0.079 | -0.6 |
| same | top pT > 50 (low stat) | 302.574 ± 0.302 | | -1.0 |
| same | top pT > 20 | 675.125 ± 0.721 | 675.698 ± 0.171 | -0.8 |
| same | DY pT > 50 | 106.489 ± 0.098 | 106.514 ± 0.019 | -0.3 |
| second dedicated main-code run (new seed) | DY pT > 50 | 106.550 ± 0.019 | 106.514 ± 0.019 | +1.3 |
| lower-cut runs evaluated at higher cuts (column "pulls" in `summary_prod.md`) | 56 pairs | — | — | max \|pull\| 2.6, rms 0.99, mean -0.01 |
| stock MG5 v3.7.0 madevent, `p p > t t~ j`, 200k unw. events | top pT > 50 | 302.537 ± 0.243 | 302.874 ± 0.079 | -1.3 |
| same, 50k | top pT > 50 | 301.680 ± 0.454 | | -2.6 |
| same, 50k | top pT > 20 | 673.123 ± 1.003 | 675.698 ± 0.171 | -2.5 |
| stock madevent `p p > e+ e- j`, 200k | DY pT > 50 | 106.560 ± 0.065 | 106.514 ± 0.019 | +0.7 |
| same, 50k | DY pT > 50 | 106.444 ± 0.128 | | -0.5 |
| same, 50k | DY pT > 20 | 390.365 ± 0.465 | 390.375 ± 0.075 | -0.0 |
| MG5 v3.7.0 vs MG7 standalone ME (`rc_check_me.py`), every P-dir and flavour index, direct and mirrored | max rel. diff | top ≤ 8e-14, DY ≤ 4e-14 | | |
| madevent LHE, 20k events each | SCALUP vs max(2, H_T/2); AQCDUP | ≤ 5e-7; 0.118 only | | |
| alpha_s running (`rc_alphas`) | alpha_s(91.188 / 173 / 10) | 0.11900046 / 0.10845645 / 0.18021360 | | |

The madevent runs are stock MG5 v3.7.0 tree-level runs, independent of my
phase space, PDF interface and scale code. Settings: `ALPHAS = 0.118`
hard-coded in a private export, `dynamical_scale_choice 3` (= H_T/2), nn23nlo,
`ptj = ptb = cut`, `maxjetflavor 5`, all eta/dR cuts off, `mmll 60` for DY,
`DECAY 6 0` for top.

DY agrees to within 0.05%. The three top runs are all low, by 0.11%
(200k) and 0.38% (50k). Per subprocess at pT > 50, madevent's own
50k and 200k runs disagree with each other: `P1_gq_ttxq` gives
100.7 ± 0.25 and 101.5 ± 0.12, a 2.9 sigma gap on madevent's quoted errors.
The gap closes toward this result as statistics grow (101.65 ± 0.07 here).
The deficit is spread over gg, gq and q qbar rather than concentrated in one
channel. That points to madevent's quoted unweighted-run errors being
underestimated, plus undersampling at low statistics, rather than to a
definitional difference. The independent-phase-space check, which uses
different variables and Jacobians, agrees at 0.03 ± 0.05%.

Recommended uncertainty: statistical error as quoted, plus a 0.05%
consistency allowance. At the 30 and 50 GeV cuts that gives a total below
0.07% for both processes.

## Caveats

1. **Same ME generator family, different code path.** The real MEs are MG5
   v3.7.0 standalone. They agree with MG7 standalone MEs to 1e-13. I did not
   call the MG7 FKS-exported real MEs (`matrix_*.f` inside the NLO export)
   directly. Those come from the same MG7 HELAS/model code, so a difference
   is unlikely but untested.
2. **mu_F on real kinematics.** This matches how MG7 evaluates the
   real-emission/H-event weight. In a matched run the O(lambda^{b+1}) part of
   pT > c is R minus the MC counterterm plus the shower's first emission. The
   last two cancel exactly only if both use the same PDF ratios and scales.
   PDFs are not lambda-scaled, so a PDF-scale mismatch between them would
   **not** vanish as lambda -> 0. Whether this applies depends on how mode 3
   builds its counterterm. I did not check that.
3. **Top width.** WT = 0, as in the campaign's aMC@NLO export. Tops are
   stable external particles, so with no decay the width does not enter R.
4. **Running-alpha_s column.** It uses MG7's nn23nlo alpha_s (asmz = 0.119,
   2-loop, from the grid) at mu_R = max(2, H_T/2). It is a physics reference,
   not a lambda-scan coefficient.
5. **Errors.** Errors are statistical, with 12 batches per run. The pulls of
   overlapping estimates have rms ≈ 1, with the largest at 2.6 (top
   pT > 150 from the pT > 100 run). That justifies the 0.05% allowance above.
6. **Provenance.** The stock MG5 v3.7.0 copy in
   `local_radiation/real_control/mg5src` had its madevent script shebangs
   changed to `/usr/bin/env` so madevent runs on NixOS. Physics code was not
   touched. The madevent export is private (`local_radiation/real_control/madevent`),
   with `ALPHAS = 0.118` patched into its `Source/alfas_functions.f`. No MG7
   or campaign file was modified.
7. **Resources.** Production ran locally at nice 18 with 2 workers. For a
   few minutes an independent-PS check overlapped the production and a
   1-core madevent job, about 4 busy processes, above the 3-worker limit.
