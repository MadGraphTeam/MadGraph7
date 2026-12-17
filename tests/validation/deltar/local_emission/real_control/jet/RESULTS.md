# Results: pure-real sigma_R(pT(j2) > c) for the REAL term of p p > e+ e- j [QCD]

Definition, method and reproduction steps are in `README.md`. The table is also in
`results_prod.csv` (same columns as `../results_prod.csv`: `proc = jet`,
`lambda_power = 2`). Full numbers are in `summary.json` and `summary.md`. Per-run
JSON, logs and the madevent banners are in `results/`.

**Quantity.** sigma_R(c) is the tree-level p p -> e+ e- + 2 massless partons
cross section at 13 TeV, at O(alpha_s^2) (QCD^2 = 4, QED^2 = 4), with all 175
flavour channels (5 flavours) and m_ll > 60 GeV. It requires a second anti-kT
R = 0.4 jet with |y| < 5 and pT > c. At this order that means both partons have
pT > c and |y| < 5, with Delta R(k1, k2) > 0.4. The scale is
mu_F = mu_R = H_T/2 of the real kinematics, and the PDF is nn23nlo. The MG7
generation cut (at least one kT R = 0.7 jet with pT > 30) never acts inside this
region (`README.md`).

## Values [pb, lambda = 1]

The reference is VEGAS, with statistical errors (1 sigma). For 30 and 50 GeV it
pools two independent adaptations. For the other cuts it is one run of 12
frozen-grid batches, with error = max(batch scatter, pooled within-batch).

| pT(j2) > [GeV] | **fixed alpha_s = 0.118** | rel. | running alpha_s(mu_R) | rel. | gg | q qbar | q g | q q | b-init | c-init |
|---|---|---|---|---|---|---|---|---|---|---|
| 30  | **90.685 ± 0.102**  | 0.11% | 86.569 ± 0.088  | 0.10% | 0.054 | 0.141 | 0.708 | 0.097 | 0.058 | 0.078 |
| 50  | **34.516 ± 0.034**  | 0.10% | 30.406 ± 0.029  | 0.09% | | | | | | |
| 75  | 14.561 ± 0.023      | 0.16% | 11.986 ± 0.017  | 0.14% | | | | | | |
| 100 | 7.4567 ± 0.0120     | 0.16% | 5.8425 ± 0.0090 | 0.15% | | | | | | |
| 150 | 2.6421 ± 0.0041     | 0.15% | 1.9274 ± 0.0029 | 0.15% | | | | | | |
| 200 | 1.1733 ± 0.0019     | 0.16% | 0.81218 ± 0.00123 | 0.15% | | | | | | |

Channel shares at 30 GeV are from the VEGAS sample; madevent gives
0.055 / 0.139 / 0.710 / 0.096 / 0.060 / 0.078. Per-cut shares from madevent are
in `summary.json` (`madevent.channels`). "b-init" and "c-init" count channels
with a b (c) or anti-b (anti-c) in the initial state, so they overlap the other
columns.

- "fixed": alpha_s = 0.118 in both powers of g_s^2. mu_R does not enter; mu_F enters through the PDFs.
- "running": alpha_s(mu_R)^2 with MG7's nn23nlo running (asmz = 0.119, 2 loops)
  at mu_R = H_T/2. This is the physical O(alpha_s^2) real coefficient at this
  scale choice. It is **not** the lambda-scan target. Its value is the same
  integral with the weight (alpha_s(mu)/0.118)^2.

**Recommended uncertainty.** Use the statistical error ⊕ a 0.2% method allowance:
0.23% at 30 and 50 GeV, 0.25% above. The allowance covers the largest spread
between the two independent phase-space integrations (0.29% = 1.3 sigma at 50 GeV).
A conservative envelope that also covers the unexplained madevent offset (see
below) is ±0.5%. The precision is better than requested: 0.5–1% at 30/50 and
1–3% in the tails.

## Normalisation to the lambda scan

With alpha_s = 0.118 lambda in every QCD coupling (Born included), and PDFs and mu_F
independent of lambda:

    sigma_R(pT(j2) > c; lambda) = lambda^2 * sigma_R(pT(j2) > c; 1)    (b = 1, so b+1 = 2)

Born and virtual have one parton, so they do not contribute to pT(j2) > c.
At O(lambda^2), the two contributions to a matched prediction are:

- the H events (R - MC, two partons);
- the first shower emission off S events (Born x O(lambda) emission, two partons).

The second cancels the MC counterterm when the shower's first emission matches it.
So

    lim_{lambda -> 0} sigma_matched(pT(j2) > c; lambda) / lambda^2 = sigma_R(c)

This holds up to the caveat in `../RESULTS.md` (PDF/scale consistency of the
counterterm with the shower). The leading corrections are O(lambda L^2)
relative. Per unit coupling the value is sigma_R / 0.118^2.

## Cross-checks

| check | result |
|---|---|
| channel lists: stock-MG5 madevent export vs MG7 FKS reals of `jet_match` and `jet_anchor` (`jr_procs.py`) | identical, 175 channels each (`checks_channels.txt`) |
| MEs: MG5 v3.7.0 standalone vs **MG7** standalone `QCD^2==4 QED^2==4 --use_crossing=False` (MG7 FKS-real order filter), all 175 channels x 200 points (`jr_check_me.py`) | max rel. diff 8.5e-13, median 1.3e-15 (`checks_me_mg5_vs_mg7.json`) |
| two independent VEGAS adaptations (seeds 201/330, 202/350) | 30: 90.668 ± 0.182 vs 90.693 ± 0.123; 50: 34.542 ± 0.047 vs 34.488 ± 0.049 |
| independent phase space and Jacobian, written separately (`jr_check_ps.py`: tau/y, sequential 2-body splittings, cuts as cuts) | 30: 90.85 ± 0.15 (+0.9 sigma); 100: 7.458 ± 0.015 (+0.1 sigma); its higher-cut estimates also agree |
| all weighted estimates of higher cuts from lower-cut runs (VEGAS and independent-PS), vs reference | 33 comparisons: mean pull -0.25, rms 0.70, max \|pull\| 1.65 |
| madevent events (1.0M, 29 runs) audited with a replica of the shower.cc analysis (`jr_lhe.py`) | 0 events violating m_ll, pT, \|eta\|, Delta R; SCALUP = max(2, H_T/2) to <= 2.2e-6; AQCDUP = 0.118 in every event |
| running/fixed ratio: madevent events <(alpha_s(SCALUP)/0.118)^2> vs VEGAS | 30: 0.9545 vs 0.9546; 200: 0.6926 vs 0.6922 |
| alpha_s running (MG7 renamed copy) | alpha_s(91.188 / 173 / 10) = 0.11900046 / 0.10845645 / 0.18021360, as in `../RESULTS.md` |
| stored shower settings of the campaign runs (`local_radiation/obs/jet_{match,anchor}.summary.txt`) | `jets = anti-kT R=0.4 pTmin=10 \|y\|<5`, Pythia 8.318, fjcore 3.5.3 |
| run cards `jet_match` / `jet_anchor` | identical generation settings (nn23nlo, `dynamical_scale_choice -1`, ptj 30, kT R 0.7, etaj -1, mll_sf 60, `ickkw 0`); they differ only in the deltar_* and event-count lines |

### madevent (stock MG5 v3.7.0) comparison

| pT(j2) > | reference | madevent 4 x 20k seeds (default `sde_strategy 1`), err = max(quoted, scatter) | pull | further madevent runs |
|---|---|---|---|---|
| 30  | 90.685 ± 0.102 | 89.979 ± 0.13 (chi2 5.3/3) | +4.2 | 200k: 90.310 ± 0.064; sde 2, 50k: 90.471 ± 0.130 |
| 50  | 34.516 ± 0.034 | 34.420 ± 0.046 | +1.7 | sde 2, 50k: 34.488 ± 0.053 |
| 75  | 14.561 ± 0.023 | 14.511 ± 0.023 | +1.5 | |
| 100 | 7.4567 ± 0.0120 | 7.4221 ± 0.0087 | +2.3 | sde 2, 100k: 7.4152 ± 0.0093 |
| 150 | 2.6421 ± 0.0041 | 2.6332 ± 0.0035 | +1.6 | |
| 200 | 1.1733 ± 0.0019 | 1.1686 ± 0.0014 | +2.0 | sde 2, 50k: 1.1679 ± 0.0023 |

madevent is low at every cut, by 0.78% at 30 GeV and by 0.28–0.47% above.

- **30 and 50 GeV.** The madevent number rises with statistics and with
  `sde_strategy 2`. At 30 GeV it moves from 89.98 (4 x 20k) to 90.31 (200k) and
  90.47 (sde 2). This shows that the quoted madevent errors of the small runs
  are too small: unconverged channel integration near threshold.
- **100 and 200 GeV.** Both strategies give the same low value, about 0.45%
  below the reference (2.0–2.5 sigma per cut).

I found no definitional difference:
- param cards are identical, and the pb conversion is the same (389379.66e3);
- mu_F = mu_R = H_T/2 was verified event by event;
- alpha_s is 0.118;
- the PDF grid and NNPDFDriver.f are byte-identical, and the pdg2pdf caching is standard;
- cuts are verified event by event.

The two independent reference integrators share only the ME/PDF library, and they
agree with each other at 100 GeV to 0.01%. I therefore attribute the offset to the
madevent integration and keep it as an **unexplained 0.3–0.5% offset** of that
cross-check. It is inside the conservative ±0.5% envelope.

Do not use madevent LHE files from low-cut runs to fill tails. With unweighting,
the pT(j2) > 200 fraction from the 30 GeV runs is 7% low (2.4 sigma). The
dedicated runs are fine.

## Limitations

1. **Shared ME and PDF code.** VEGAS and the independent-PS check use the same
   stock-MG5 standalone MEs and MG7's NNPDFDriver. Their agreement tests phase
   space, Jacobians and sampling. It does not test the MEs, which were
   checked point by point against MG7 instead. I did not drive the MG7 FKS-exported
   `matrix_*.f` inside the NLO export directly. Those depend on FKS
   includes. The MG7 standalone export with the same order filter is the proxy.
2. **mu_F on real kinematics.** This matches MG7's H-event and real weight
   (`../README.md`). As there, any PDF-scale mismatch between the
   counterterm and the shower's emission would not vanish as lambda -> 0. That is
   not checked here.
3. **Parton level only.** There is no shower, hadronisation or MPI. The observable is
   the second jet in the analysis acceptance, at fixed order with two partons.
   The pT(j2) > c thresholds use strict inequalities; boundaries have measure zero.
4. **Z/gamma*.** Fixed width 2.441404 GeV, gamma* + Z with interference, Gmu
   scheme. The `jet_match` param card also lists WT = 1.4915. Tops do not appear
   in any 2 -> 4 channel here, so this has no effect.
5. **madevent offset.** See above. It is unexplained, 0.3–0.5%, and limited to
   the cross-check.

## Provenance, resources, reproducibility

- **Stock MG5_aMC v3.7.0.** Private copy `local_radiation/jet_real/mg5` from
  `local_radiation/real_control/mg5src`. The only change is `auto_update = 0` in
  `input/mg5_configuration.txt` (`config/mg5_configuration.diff`), so no update
  check runs and there is no network access. No `.autoupdate` file was created.
  The MG7 standalone export (`config/export_st7.mg7`) left `git status` of
  `MadGraph7` unchanged.
  - Side observation: the real_control copy holds an `input/.autoupdate` with a
    recent `last_check`. Earlier campaign scripts pass `set auto_update 0 --no_save`,
    and those runs appear to attempt a version check at quit; one log shows a
    traceback in `install_update`.
- **Exports.** These are private: `me_eejj` (madevent), `s5_eejj` (standalone) and
  `st7_eejj` (MG7 standalone). The madevent export has `ALPHAS = 0.118` patched
  in (`config/alfas_fixed_0118.patch`). No existing template, export or campaign
  file was modified.
- **Seeds.** madevent production uses iseed = 7000 + 10 c + s (s = 1..4); the extra
  runs use 7391, 7392, 7552, 7101 and 7201. VEGAS uses seeds 201–206 (prod) and
  330, 350 (prod2). The independent-PS check uses seeds 600 and 530. Commands are
  in the `config/` directory. The event totals, statistical errors and
  cut checks for every seed are in `results/lhe_audit.json`.
