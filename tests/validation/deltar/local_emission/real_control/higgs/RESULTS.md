# Results: gluon-fusion Higgs pure real emission sigma_R(pT(H) > cut)

Definitions, method and how to rerun are in `README.md`. Raw output (JSON
per run with VEGAS grids, logs, madevent runs) is in the scratch area
`local_radiation/higgs_real/`.

## Process

`p p > x0 + parton`, heavy-top EFT (HC_NLO_X0_UFO-heft, `/ t`, QNP <= 1),
13 TeV, MX0 = 125 (on shell, stable).

- Couplings: cosa = kHgg = 1, and v = 246.2185 GeV (G_mu).
- PDF: nn23nlo member 0.
- Scale: mu_F = mu_R = max(2, H_T/2) on the real kinematics.

The value scales as **sigma_R(lambda) = lambda^3 x value**:

- One power of alpha_s comes from the emission.
- Two powers come from the Wilson coefficient, A^2 ∝ alpha_s^2.
- MG7 recomputes the Wilson coefficient from G at every point, so the
  `generate.py --level` patch of `ALPHAS()` rescales it too.

## Values [pb, lambda = 1]

Errors are statistical (1 sigma): the larger of the pooled within-batch error
and the scatter of 12 independent frozen-grid batches (12M points per cut).

### `results_prod.csv`: MG7 real channel set (gg > Hg + all qg-type), the weak-limit target

| pT(H) > [GeV] | fixed alpha_s = 0.118 | rel. | running alpha_s(mu_R)^3 | rel. |
|---|---|---|---|---|
| 10  | 20.84518 ± 0.00121 | 0.006% | 22.23616 ± 0.00148 | 0.007% |
| 20  | 12.61984 ± 0.00074 | 0.006% | 12.69064 ± 0.00090 | 0.007% |
| 30  | **8.88737 ± 0.00052** | 0.006% | 8.52359 ± 0.00059 | 0.007% |
| 50  | **5.20179 ± 0.00032** | 0.006% | 4.61324 ± 0.00033 | 0.007% |
| 75  | 3.04887 ± 0.00019 | 0.006% | 2.49426 ± 0.00018 | 0.007% |
| 100 | 1.92944 ± 0.00012 | 0.006% | 1.47468 ± 0.00011 | 0.007% |
| 150 | 0.884886 ± 0.000060 | 0.007% | 0.605927 ± 0.000044 | 0.007% |
| 200 | 0.457769 ± 0.000031 | 0.007% | 0.287805 ± 0.000021 | 0.007% |

### `results_full_qqbar.csv`: all tree channels (adds q qbar > H g, absent from MG7)

| pT(H) > [GeV] | fixed | running | q qbar share | gg | qg-type | b-init | c-init |
|---|---|---|---|---|---|---|---|
| 10  | 20.86354 ± 0.00121 | 22.25142 ± 0.00148 | 0.09% | 0.7815 | 0.2176 | 0.0110 | 0.0178 |
| 20  | 12.63778 ± 0.00074 | 12.70541 ± 0.00089 | 0.14% | 0.7427 | 0.2558 | 0.0127 | 0.0204 |
| 30  | 8.90464 ± 0.00052  | 8.53762 ± 0.00059  | 0.19% | 0.7177 | 0.2804 | 0.0136 | 0.0218 |
| 50  | 5.21726 ± 0.00032  | 4.62537 ± 0.00033  | 0.30% | 0.6833 | 0.3137 | 0.0145 | 0.0232 |
| 75  | 3.06183 ± 0.00019  | 2.50393 ± 0.00018  | 0.42% | 0.6522 | 0.3435 | 0.0150 | 0.0239 |
| 100 | 1.94003 ± 0.00012  | 1.48221 ± 0.00011  | 0.55% | 0.6269 | 0.3676 | 0.0151 | 0.0239 |
| 150 | 0.891864 ± 0.000060 | 0.610457 ± 0.000044 | 0.78% | 0.5844 | 0.4077 | 0.0149 | 0.0234 |
| 200 | 0.462433 ± 0.000031 | 0.290617 ± 0.000021 | 1.01% | 0.5484 | 0.4415 | 0.0143 | 0.0225 |

The shares are fractions of the full fixed-coupling value. "b-init" and
"c-init" count events with a b or c (anti)quark in the initial state, so they
overlap the other columns.

## Cross-checks

| check | quantity | check value | this result | pull |
|---|---|---|---|---|
| textbook HEFT ME (EHSvdB 1988) vs MG5 v3.7.0 standalone, 20k random points, all 7 slots | max rel. diff | 1.4e-13 | | |
| same, integrated over every production point (column 11) | analytic/MG5 - 1 | ≤ 3e-16 at all cuts | | |
| independent numpy phase space (`hc_check_ps.py`, tau/y/cos theta, cut as a cut), 16 x 500k | full pT > 10 | 20.8715 ± 0.0064 | 20.86354 ± 0.00121 | +1.2 |
| same | full pT > 30 | 8.90466 ± 0.00284 | 8.90464 ± 0.00052 | +0.0 |
| same | full pT > 100 | 1.93989 ± 0.00061 | 1.94003 ± 0.00012 | -0.2 |
| same, MG7 set | pT > 30 / 100 | 8.88740 ± 0.00285 / 1.92929 ± 0.00061 | 8.88737 / 1.92944 | +0.0 / -0.2 |
| lower-cut runs evaluated at higher cuts (MG7 set) | 28 pairs | | | max \|pull\| 2.2, rms 1.1 |
| stock MG5 v3.7.0 **madevent** `p p > x0 j / t QNP=1`, 200k unweighted events | full pT > 30 | 8.9004 ± 0.0040 | 8.90464 ± 0.00052 | -1.1 |
| same | full pT > 100 | 1.93982 ± 0.00092 | 1.94003 ± 0.00012 | -0.2 |
| madevent LHE: fraction of q qbar events | pT > 30 / 100 | 0.189 ± 0.010% / 0.537 ± 0.016% | 0.194% / 0.546% | -0.5 / -0.6 |
| madevent LHE: SCALUP vs max(2, H_T/2); AQCDUP | | ≤ 5e-7; 0.118 only | | |
| model parameters in use (`hc_params`) | MX0, v, cosa, kHgg, sina, gHgg, alpha_s | 125, 246.21846, 1, 1, 0, -5.08499e-5, 0.118 | | |

madevent settings:

- `ALPHAS = 0.118` patched into `Source/alfas_functions.f` of a private
  export;
- the higgs_dr param card;
- `dynamical_scale_choice 3`, nn23nlo, `ptj = ptb = cut`, `maxjetflavor 5`,
  all other cuts off.

The analytic-ME agreement independently checks the UFO's effective-coupling
normalisation, gHgg = -alpha_s/(3 pi v), and its Lorentz structure. MG7 uses
the same UFO.

Recommended uncertainty: the statistical error as quoted (≤ 0.007%), plus a
0.05% consistency allowance as in `../RESULTS.md`. The madevent checks only
test the result to 0.05%.

## Differences at leading order relative to the MG7 matched run

1. **q qbar > H g is missing in MG7.** It is finite, at the same order, and
   has no Born to attach to. Use `results_prod.csv` (MG7 set) for the weak
   limit of an MG7 run. Using the full set would put a bias of 0.19% (30 GeV),
   0.30% (50 GeV) and up to 1.0% (200 GeV) into the extrapolation.
2. **mu_F on the real kinematics** (`../RESULTS.md` caveat 2):
   - The O(lambda^3) part of sigma(pT > c) in a matched run is R minus the MC
     counterterm plus the shower's first emission.
   - The last two cancel only if they use the same PDF ratios and scales.
   - PDFs are not lambda-scaled, so such a mismatch survives lambda -> 0.
3. **Fixed vs running.** `--level` runs fix alpha_s and set
   `deltar_running=False`. The "running" column is a physics reference only.
   Running alpha_s also runs the Wilson coefficient, i.e. alpha_s(mu_R)^3 at
   one scale.

## Caveats

1. **Same UFO as MG7.** The MEs use the same HC_NLO_X0 UFO, through stock MG5
   instead of MG7. The textbook formulae remove the dependence on the UFO,
   but only for the CP-even, cosa = kHgg = 1 case of this card. The analytic
   code assumes sina = 0. `hc_vegas.py` refuses a card with a different
   cosa*kHgg, sina, MX0 or alpha_s.
2. **MG7 FKS real MEs not called directly.** I did not call MG7's own
   `matrix_*.f` from the higgs_dr export. Those come from the same UFO, which
   the analytic formula pins down.
3. **Provenance.** Stock MG5 v3.7.0 is `local_radiation/real_control/mg5src`.
   It was run from the scratch directory, but on exit madevent rewrote the
   timestamp file `mg5src/MG5_aMC_v3_7_0/input/.autoupdate`. That file
   already existed, and it holds no physics. Both madevent runs then exited
   with status 1, from a `TypeError` in MG5's auto-update step at `quit`
   (string `auto_update`). The error came after "INFO: Done", and the results
   and LHE files are complete.
4. **Resources.** One process at nice 18, with BLAS/OMP limited to one
   thread. About 20 min for production and 15 min for the madevent checks.
