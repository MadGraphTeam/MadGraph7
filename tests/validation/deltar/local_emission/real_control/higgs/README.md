# Independent real-emission reference: gluon-fusion Higgs (heavy-top EFT)

Pure real-emission (R) fixed-order coefficients for `p p > x0 + parton` at
13 TeV in the heavy-top EFT, integrated above pT(H) cuts. The process and
parameters are those of `local_radiation/runs/higgs_dr`, which is
`generate p p > x0 / t a QNP=1 [QCD]` with `HC_NLO_X0_UFO-heft`. At Born + one
massless parton, pT(H) = pT(parton) = leading-jet pT for any jet definition,
with no rapidity acceptance. Born and virtual contributions sit at
pT(H) = 0, so for c > 0 this is the complete O(alpha_s^{b+1}) fixed-order
coefficient of sigma(pT(H) > c).

The numbers, cross-checks and caveats are in `RESULTS.md`.

- `results_prod.csv`: **MG7's real channel set**. This is the weak-coupling
  target.
- `results_full_qqbar.csv`: all tree channels, including `q q~ > x0 g`.

Both files use the `../results_prod.csv` schema with proc = `higgs`. Pass
exactly one of them to `weak_limit.py --benchmark`. If you pass both,
`weak_limit.py` refuses them as duplicates.

## Definition

| item | setting | source |
|---|---|---|
| model | HC_NLO_X0_UFO, restriction `heft`, from `baseline/src/MG7/models/HC_NLO_X0_UFO` (the higgs_dr import) | higgs_dr `proc_card_mg5.dat` |
| parameters | higgs_dr `Cards/param_card.dat`: MX0 = 125, cosa = 1 (so sina = 0), kHgg = 1, Lambda = 1000, Gf = 1.16639e-5, aEWM1 = 132.507, MZ = 91.188 | campaign.py `set param_card` lines |
| effective coupling | L = -(A/4) cosa kHgg X0 G^a G^a, with A = -gHgg = alpha_s/(3 pi v) and v = 2 MW sw/e = (sqrt2 Gf)^(-1/2) = 246.2185 GeV. gHgg = -G^2/(12 pi^2 v) is recomputed from G at every point. | UFO `parameters.py`, MG7 `setscales.f` ("Running Wilson coefficients use the same model scale as alphaS") |
| channels | gg > x0 g, and gq, qg, gq~, q~g > x0 q(q~) for q = d u s c b (MG7 set). The `full` set adds q q~ and q~ q > x0 g. | see "Channel content" below |
| x0 | on shell, stable, no width. The 4.07e-3 GeV width never enters. | aMC@NLO 2->1 Born |
| PDF | nn23nlo = `NNPDF23nlo_as_0119_qed_mem0.grid`, member 0, through MG7's `NNPDFDriver.f`, with f = xf/x | MG7 `pdfwrap.f` |
| mu_F = mu_R | max(2 GeV, H_T/2), with H_T = mT(H) + pT(parton) computed on the **real** kinematics | MG7 `setscales.f` (dynamical_scale_choice = -1), `set_alphaS(p)` |
| alpha_s | "fixed": 0.118 in **all three** powers, i.e. alpha_s^3 = (g_s)^2 x (A ∝ alpha_s)^2. "running": alpha_s(mu_R)^3 from MG7 `alphas_from_grids` with asmz = 0.119 and nloop = 2. | |
| cuts | none apart from pT(H) > c | |
| units | conv = 389379660 pb GeV^2 | MG7 `fks_singular.f` |

### Coupling power (lambda_power = 3)

The only X0-gluon vertices are the EFT ones: GC_3002h (QCD = 2), GC_3003h
(QCD = 3) and GC_3004h (QCD = 4). Each is proportional to gHgg ∝ g_s^2.

- Born gg > x0 has amplitude ∝ A ∝ alpha_s, so |M|^2 ∝ alpha_s^2 and b = 2.
- Real: amplitude ∝ g_s A, so |M|^2 ∝ alpha_s^3.
- `generate.py --level` patches `ALPHAS()`. Through `update_as_param`, that
  patch also rescales the Wilson coefficient, so sigma_R(lambda) =
  lambda^3 sigma_R(1). This matches `spectra.py` BORN_POWER['higgs'] = 2 and
  `weak_limit.py` POWER['higgs'] = 3. If only the emission vertex were scaled,
  the power would be lambda^1.
- With QNP <= 1 and `/ t`, every amplitude contains exactly one EFT vertex:
  - No QNP = 0 (SM) amplitude exists, because b is massless, ymb is absent and
    tops are excluded.
  - The CP-odd vertices carry sina = 0.
  - So there is no SM/EFT or CP-even/odd interference, and |M|^2 is the pure
    squared CP-even operator (QNP^2).

### Channel content: q q~ > x0 g is absent from MG7

The aMC@NLO export has a single directory, `SubProcesses/P0_gg_x0_no_ta`. Its
21 real MEs (`matrix_*.f`) are gg > x0 g and the eight g q / q g flavour
pairs. FKS builds reals by splitting a Born leg, and q q~ > x0 g has no
singular limit onto the only Born, gg > x0. That channel is finite and enters
at the same order, but MG7 omits it. So:

- a matched MG7 run converges to `results_prod.csv` (proc = higgs, MG7 set);
- the physical full tree R is in `results_full_qqbar.csv`. It is larger by
  0.19% (pT > 30), 0.30% (pT > 50) and 1.0% (pT > 200).

## Method (independent of MINT/FKS)

- **Matrix elements**: stock **MG5_aMC v3.7.0** `output standalone
  --prefix=int` of `p p > x0 j / t QNP=1`, not MG7. Mirror initial states are
  the same ME with the incoming momenta swapped (`hc_me.f`).
- **Second ME**: the textbook HEFT formulae (Ellis, Hinchliffe, Soldate,
  van der Bij 1988), coded in `hc_integrand.f90` from alpha_s and Gf only.
  They are evaluated at every integration point.
- **Phase space** (`hc_integrand.f90`): hadronic variables pT, Delta y and
  eta, with exact x1, x2 <= 1 ranges. pT > cut is therefore an integration
  boundary, not a cut.
- **Integration** (`hc_vegas.py`):
  - uses the VEGAS map and batch combination of `../rc_vegas.py` (256 bins);
  - adapts on the fixed-coupling MG7-set integrand, then freezes the map;
  - takes 12 independent batches of 1M points per cut;
  - also estimates every higher cut from each run's own points.

## Cross-checks

1. `hc_integrand.f90` column 11: analytic ME and MG5 ME, integrated over the
   same points.
2. `hc_check_ps.py`: separate numpy kinematics (tau, y, partonic c.m. cos
   theta over [-1, 1], with pT > cut applied as a cut).
3. Stock MG5 v3.7.0 **madevent** LO runs of `p p > x0 j / t QNP=1`:
   - `ALPHAS = 0.118` patched in a private export;
   - `dynamical_scale_choice 3` (the same H_T/2), nn23nlo;
   - `ptj = ptb = cut`, `maxjetflavor 5`, all other cuts off.

   These runs include q q~, so they compare against `full`.

## Reproduce

Run from the folder with `MadGraph7/` and `local_radiation/`:

```
source env.sh; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
H=MadGraph7/tests/validation/deltar/local_emission/real_control/higgs
W=local_radiation/higgs_real
nice -n 18 python3 $H/hc_build.py $W --mg5 local_radiation/real_control/mg5src/MG5_aMC_v3_7_0 \
   --mg7 MadGraph7 --model baseline/src/MG7/models/HC_NLO_X0_UFO \
   --card local_radiation/runs/higgs_dr/Cards/param_card.dat
cd $W
i=0; for cut in 10 20 30 50 75 100 150 200; do    # ~2.5 min each, one core
  i=$((i+1)); nice -n 18 python3 ../../$H/hc_vegas.py . $cut --adapt-iters 10 \
     --adapt-points 100000 --points 1000000 --batches 12 --seed $((300+i)) --tag prod
done
python3 ../../$H/hc_summary.py .            # results/summary_prod{.md,.csv,_full_qqbar.csv}
nice -n 18 python3 ../../$H/hc_check_ps.py . 30 --points 500000 --batches 16 --seed 80
```

The production scripts actually used are `$W/run_production.sh` and
`$W/madevent/run_all.sh`. The madevent check runs:

- `$W/madevent/me_higgs.mg5` (export);
- a `sed` of `Source/alfas_functions.f` line 153 to `ALPHAS=0.118D0`;
- a copy of `param_card_higgs.dat` to `Cards/param_card.dat`;
- `run_pt{30,100}.mg5`.

MG5 is always run with cwd in `$W`, so nothing is written into the MG5 tree.
