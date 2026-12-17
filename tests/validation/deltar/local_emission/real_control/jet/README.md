# Independent pure-real reference for the REAL term of `p p > e+ e- j [QCD]`

Tree-level `p p > e+ e- + 2 massless partons` at 13 TeV, O(alpha_s^2)
(QCD^2 = 4, QED^2 = 4), integrated above cuts on the **second** anti-kT
R = 0.4 jet. With two partons, the only jet inputs are the two partons. A second jet
with pT > c then exists **iff** both partons have pT > c and |y| < 5 and they are
not merged (Delta R > 0.4). Born and virtual have at most one jet. For the measured cuts c >= 30 GeV
this is the complete fixed-order O(alpha_s^{b+1}) = O(alpha_s^2) coefficient of
sigma(pT(j2) > c). The Born coupling power is b = 1, so sigma_R(lambda) = lambda^2 * value
(`lambda_power = 2`).

Numbers, cross-checks and caveats are in `RESULTS.md`, and the table is in
`results_prod.csv`, with the same columns as `../results_prod.csv`.

## Definition (checked against the campaign exports)

| item | setting | source checked |
|---|---|---|
| process, model | `import model loop_sm-no_b_mass`, `define p = p b b~`, `define j = p`, MG7 `generate p p > e+ e- j [QCD]` | `local_radiation/runs/jet_{match,anchor}_export.mg7`, `Cards/proc_card_mg5.dat` |
| real channels | all 175 tree-level 2 -> 4 flavour channels with e+ e- and two partons (gg, q qbar, qbar q, q g, g q, qbar g, g qbar, qq, qbar qbar, q q', ...; q = d u s c b) | `jr_procs.py`: identical lists for the stock-MG5 export and the MG7 FKS reals of both `jet_match` and `jet_anchor` (`checks_channels.txt`) |
| coupling orders | only the squared QCD=2, QED=2 amplitude. MG7 reals are `[all = QCD QED] QCD^2=4 QED^2=4`, so pure-EW (QED^4) amplitudes and their QCD^2=2 interference are excluded | MG7 `matrix_*.f` headers; this reference uses `QCD=2 QED=2` (equivalent: no odd-QCD amplitudes exist) |
| EW | Gmu scheme (aEWM1 132.507, Gf 1.16639e-5), MZ 91.188, WZ 2.441404 fixed width, gamma* + Z + interference | `jet_match/Cards/param_card.dat` (copied in `config/`) |
| PDF | nn23nlo = `NNPDF23nlo_as_0119_qed_mem0.grid` (md5 7fb51b91...), member 0, NNPDFDriver | MG7 and MG5 grids are byte-identical |
| mu_F = mu_R | max(2 GeV, H_T/2), H_T = sum over all four final-state particles of sqrt((E+pz)(E-pz)), **real (2 -> 4) kinematics** | MG7 `setscales.f` (`dynamical_scale_choice = -1` == 3), as in `../README.md` |
| alpha_s | **fixed 0.118 in both powers**. Optional running column: MG7 nn23nlo running (asmz 0.119, 2 loops) at mu_R | |
| generation cuts | `mll_sf = 60`; `ptj = 30` with `jetalgo = 1` (kT), `jetradius = 0.7`, `etaj = -1`. MG7 `cuts.f` (`passcuts_jets`) requires >= nQCD-1 = 1 such jet | `jet_match/Cards/run_card.dat`, `SubProcesses/cuts.f` |
| analysis | anti-kT R = 0.4 on coloured final-state partons, jets with \|y\| < 5 (strict), second jet pT > c strictly | `tests/validation/deltar/shower.cc` `analyse()`. Stored summaries say `jets = anti-kT R=0.4 pTmin=10 \|y\|<5` (`local_radiation/obs/jet_{match,anchor}.summary.txt`) |

**Generation cut is inactive in the measured region.** If both partons have
pT > c >= 30 and Delta R > 0.4, kT R = 0.7 gives either two jets of pT > 30
(Delta R >= 0.7) or one merged jet with
pT >= 30 sqrt(2 + 2 cos 0.7) ≈ 56 GeV. So the
reference needs only m_ll > 60 GeV, the analysis cuts and no other restriction.

## Method

Two independent integrations, each with its own phase space:

1. **VEGAS (reference)**: `jr_build.py`, `jr_integrand.f90`, `jr_vegas.py`.
   - Matrix elements are stock **MG5_aMC v3.7.0** `output standalone --prefix=int` (not MG7).
     Channels missing from the standalone flavour table are evaluated as mirrors
     (swapped incoming momenta). The generated glue is `jr_lumi.f`.
   - PDFs come from MG7's unmodified `NNPDFDriver.f`. alpha_s running comes from a
     symbol-renamed MG7 `alfas_functions.f`.
   - The hadronic variables are pT1, pT2 (flat in 1/pT^2 from c to sqrt(S)/2),
     y1, y2 in (-5, 5), phi2, M_ll^2 (Breit-Wigner map), y_ll and the decay angles.
     The x1, x2 <= 1 bounds are exact: M^2 <= (rS - A+)(rS - A-) - pT(ll)^2, and the y_ll range is closed form.
     So pT > c and |y| < 5 are boundaries, and only Delta R > 0.4 is a cut.
   - The VEGAS map (256 bins per dimension) is adapted on the fixed-coupling integrand
     at each cut and then frozen. The estimate is the plain mean over 12
     independent frozen-grid batches. The error is max(batch scatter, pooled
     within-batch). Each run also estimates every higher cut from its own points.
2. **madevent (cross-check)**: stock MG5 v3.7.0 `output madevent` of
   `p p > e+ e- j j QCD=2 QED=2`.
   - `ALPHAS = 0.118` is patched into the private export's `Source/alfas_functions.f`
     (`config/alfas_fixed_0118.patch`).
   - Run settings: `dynamical_scale_choice 3`, nn23nlo, `ptj = c`, `etaj 5`, `drjj 0.4`,
     `mmll 60`, `maxjetflavor 5`, all lepton cuts off.
   - Production is 4 independent seeds x 20k events per cut, plus extra runs (200k
     events, `sde_strategy 2`) at selected cuts.
   - `jr_lhe.py` audits every event: the analysis replica, the generation cuts, SCALUP
     against H_T/2 and AQCDUP. It also gives the running-coupling ratio
     <(alpha_s(mu)/0.118)^2>.

Independent phase-space check, `jr_check_ps.py`: same MEs and PDFs, written separately in numpy. It uses tau/y
hadronic variables, sequential two-body splittings in the partonic frame and all cuts as cuts. A VEGAS grid on these
variables is used only for importance sampling.

ME identity check, `jr_check_me.py`: the MG5 standalone MEs agree with an
**MG7** standalone export using the MG7 FKS-real order filter
(`p p > e+ e- j j QCD^2==4 QED^2==4 --use_crossing=False`). The comparison covers
all 175 channels at 200 random points, symmetrised over the two final partons.
Max rel. diff 8.5e-13 (`checks_me_mg5_vs_mg7.json`).

## Reproduce

Run from the MadGraph7 repository root with NumPy on the Python path.
The compact records include every fixed- and running-coupling integration,
two additional adaptations and the checks on all 29 MadEvent runs.
To rebuild the numerical tables without generating events, run

```sh
J="$PWD/tests/validation/deltar/local_emission/real_control/jet"
work=$(mktemp -d)
python3 -I "$J/jr_summary.py" "$J/results" --archive \
  --out-csv "$work/results_prod.csv" --out-md "$work/summary.md" --out-json "$work/summary.json"
for result in results_prod.csv summary.md summary.json; do
    cmp "$work/$result" "$J/$result"
done
```

For a new integration, set `MG5` to a stock MG5_aMC v3.7.0 checkout. The script
makes a private copy, disables its update check, exports the standalone and
MadEvent processes, and applies the fixed-coupling patch only to the copy.
Use a fresh output directory on a volume with room for the events. The
single-core run takes several hours.

```sh
nice -n 18 bash "$J/config/reproduce.sh" "$PWD" "$MG5" "$work/production"
```

The optional matrix-element comparison uses an independent MG7 standalone
export. From the MadGraph7 root, run

```sh
W="$work/production"
sed "s|@WORK@|$W|g" "$J/config/export_st7.mg7" > "$W/cards/compare.mg7"
bin/madgraph "$W/cards/compare.mg7"
python3 -I "$J/jr_check_me.py" "$W/xcheck" "$W/st7_eejj"
```

The archive stores both MadEvent normalisations. The init record supplies
the cross section and its uncertainty for the combination. The header
value has more decimal places and is used to audit the LHE weights.
The independent reference uses the VEGAS integrations throughout.
