# Independent real-emission reference for the mode-3 weak-coupling test

Pure real-emission (R) fixed-order coefficients for `p p > t t~` (stable tops)
and `p p > e+ e-` (gamma*/Z, m_ll > 60 GeV) at 13 TeV, integrated above
pT(pair) cuts. At Born + one massless parton, pT(pair) = pT(parton) = leading-jet
pT for any jet definition, with no rapidity acceptance. Born and virtual terms
sit at pT(pair) = 0, so this is the complete O(alpha_s^{b+1}) fixed-order
coefficient of sigma(pT(pair) > cut).

Numbers, cross-checks, lambda normalisation and caveats: see `RESULTS.md`
(table also in `results_prod.csv`).

## Definition (matches `tests/validation/deltar/campaign.py` / `local_radiation/runs/{top,dy}_ref`)

| item | setting | where it comes from |
|---|---|---|
| model, multiparticles | `loop_sm-no_b_mass`, `p = g u c d s u~ c~ d~ s~ b b~`, `j = p` | campaign.py export |
| channels | all tree-level 2->3: gg, q qbar, qbar q, gq, qg, g qbar, qbar g, q = d u s c b | no flavour exclusions |
| PDF | nn23nlo = `NNPDF23nlo_as_0119_qed_mem0.grid`, replica 0, via MG7 `NNPDFDriver.f`, f = xf/x | MG7 `pdfwrap.f`, `pdf.f` |
| mu_F = mu_R | max(2 GeV, H_T/2), H_T = sum_i sqrt((E+pz)(E-pz)) over the final state of the **real** kinematics | MG7 `setscales.f` (dynamical_scale_choice=-1), `fks_singular.f` `set_alphaS(p)` before the real |
| alpha_s | fixed 0.118 in all g_s of R (b+1 powers); optional running: MG7 `alphas_from_grids`, asmz=0.119, nloop=2, at mu_R | `alfas_functions.f`, `pdfwrap.f` |
| top width | WT = 0 | MG7 aMC@NLO launch sets it (`top_ref/Source/param_card.inc`, log: "width of 't' has been set to zero") |
| Z | MZ = 91.188, WZ = 2.441404, fixed width, gamma + Z | dy_ref param card |
| cuts | DY: m_ll > 60 GeV only; top: none. No jet cut acts on the single parton (`passcuts_jets` needs nQCD > 1) | `cuts.f`, run_card |
| units | conv = 389379660 pb GeV^2 | MG7 `fks_singular.f` |

## Method (independent of MINT/FKS)

- Matrix elements: stock **MG5_aMC v3.7.0** `output standalone --prefix=int`
  (not MG7). Mirror initial states are the same ME with swapped incoming
  momenta (`rc_me_top.f`, `rc_me_dy.f`).
- Phase space (`rc_integrand.f90`): hadronic variables pT, M(pair)^2,
  Delta y, eta, cos theta*, phi*, with exact x1, x2 <= 1 ranges, so pT > cut is
  a boundary, not a cut.
- Integration (`rc_vegas.py`): own VEGAS map (256 bins per dim), adapted
  on the fixed-coupling integrand, then frozen; 12 independent batches.
  Each run also estimates every higher cut from its own points.

## Cross-checks

1. `rc_check_ps.py`: separate numpy kinematics (tau, y, partonic c.m.
   two-body split, cos theta_j over [-1, 1], pT > cut applied as a cut).
2. `rc_check_me.py`: point-by-point MG5 v3.7.0 vs MG7 standalone
   (`--use_crossing=False`) MEs, all flavour indices, direct and mirrored.
3. Stock MG5 v3.7.0 **madevent** LO runs of `p p > t t~ j` / `p p > e+ e- j`
   with `ALPHAS = 0.118` patched in a private export, `dynamical_scale_choice 3`
   (the same H_T/2), nn23nlo, `ptj = ptb = cut`, `maxjetflavor 5`, all other
   cuts off, `mmll 60` (DY), `DECAY 6 0` (top).

## Reproduce

```
source env.sh
W=local_radiation/real_control/work
python3 MadGraph7/tests/validation/deltar/local_emission/real_control/rc_build.py $W \
   --mg5 <stock MG5_aMC_v3_7_0> --mg7 MadGraph7 --card local_radiation/runs/top_ref/Cards/param_card.dat
cp MadGraph7/Template/NLO/lib/Pdfdata/NNPDF23nlo_as_0119_qed_mem0.grid $W/
cp $W/s5_top/Cards/ident_card.dat $W/        # lha_read looks next to the card
cd $W && python3 .../rc_vegas.py . top 50 --workers 3
python3 .../rc_summary.py .
```

On NixOS the stock MG5 needs `#!/usr/bin/env` shebangs (bash, perl) for
madevent; standalone output works unpatched.
