# Loop-induced processes with S-wave bound states

MadLoop's one-loop amplitude squared |M|^2 of processes whose lowest order is
one loop (`[sqrvirt=QCD]`), with S-wave bound states: the loop amplitudes of
every constituent helicity configuration are projected on the bound states
and then squared (`docs/onia_loop.md`, "Loop-induced processes"). TIRust pin
6ba4b53.

- `li_check.py`: per case, |M|^2 at two points at rest and boosted, in the
  stability test, both loop directions and quadruple precision; the poles;
  the physical helicity configurations; and a relative momentum q of the
  constituents (ordinary integrals, also for COLLIER). Results in
  `data/li_results.json`.
- `helac_psiY.py`: g g > Jpsi Upsilon against HELAC-Onia (at
  `/shared/external/madfks_onia/HELAC-Onia-2.8.9`). Results in
  `data/helac_psiY.json`.

## Upsilon > etac a

`Upsilon(1|3S11) > etac(1|1S01) a QED=1 / t t~ [sqrvirt=QCD]`, 62 loop
diagrams, loop_sm_onia-c_mass (m_b 4.7, m_c 1.55). QED=1 leaves out the photon
exchange (QED=3), a tree-level amplitude; the one-gluon diagrams of QCD=2
vanish by colour.

- |M|^2 = 1.2119317081537e-07 at rest and boosted, in both loop directions and
  in quadruple precision, to 1e-14 (the acceptance test
  `test_quarkonium_loop_induced_standalone`).
- The poles vanish (1e-15 of |M|^2). The physical helicity configurations
  add up to the summed result exactly.
- Relative momentum: TIRust and COLLIER agree at q != 0 to 1e-9, and
  |M|^2(q) is analytic in q^2. A cubic fit in q^2 from q = 0.03 to 0.3 GeV
  gives the threshold value to 4e-10 (TIRust) and 1.3e-9 (COLLIER); from 0.2
  to 0.6 GeV its truncation leaves 2e-6.

## g g > Jpsi Upsilon

`g g > Jpsi(1|3S11) Upsilon(1|3S11) QED=0 / t t~ [sqrvirt=QCD]`, 1239 loop
diagrams. Its tree-level diagrams keep their colour but vanish by C parity
(two gluons on each quark line); QED=0 leaves out the photon exchange between
the quark lines.

**MadLoop alone** (sqrt(s) = 20 GeV, two points): rest and boosted agree to
1.3e-12, both loop directions and QP to 1e-12, the poles are 1e-13 of
|M|^2, and the helicity configurations add up to 3.7e-13.

**Against HELAC-Onia 2.8.9**, `addon/pp_psiY_SPS` (the loop-induced
colour-singlet g g > psi + Upsilon, added on 29/01/2016 according to its
CHANGES; analytic helicity coefficients with LoopTools integrals; its code
compares with arXiv:1606.06767), its check program `src/pp_psiY_check.f90`:
- Inputs: m_c = 1.548, m_b = 4.73015, |R_Jpsi(0)|^2 = 1.01 GeV^3,
  |R_Y(0)|^2 = 9 GeV^3, alpha_s = 0.2 (HELAC-Onia's defaults and its check
  program). In MadLoop the LDMEs are 2 Nc (2J+1) |R(0)|^2/(4 pi), and |M|^2 is
  rescaled from its alpha_s to 0.2 (the amplitude is O(g_s^6)). Both average
  over the initial helicities and colours.
- HELAC-Onia regulates the gluon with a mass, mg2psiY = 1e-10 GeV^2 by
  default. At its `PS.input` point (sqrt(s) = 18.47 GeV) this shifts |M|^2 by
  -9.7e-5. A massless gluon (mg2 = 0, LoopTools' exact massless integrals)
  removes the shift; between mg2 = 1e-12 and 1e-16 LoopTools loses precision
  (the results scatter by 5e-4). At the other points mg2 = 1e-10 moves the
  result by 5e-10 at most.

MadLoop / HELAC-Onia (mg2 = 0) - 1:

| sqrt(s) (GeV) | points | double precision | its accuracy estimate | QP |
|---|---|---|---|---|
| 12.6 (threshold 12.5563) | 1 | -2.2e-9 | 4.3e-9 | |
| 13, 14 | 1 each | 2e-12 | 1e-9, 1e-11 | |
| 18.47 (`PS.input`) | 1 | -7.7e-8 | 2.2e-7 | -1.3e-7 |
| 20 | 1 | -4e-12 | 2e-11 | |
| 50 | 2 | 1.1e-9, 2.6e-10 | 1.4e-9, 5.8e-9 | |
| 100 | 2 | -2.4e-7, 6.3e-7 | 3e-6, 1.6e-6 | |
| 200 | 2 | -6.6e-5, 2.4e-4 | 3.3e-4, 4.2e-4 | -1e-12, -5e-11 |
| 500 | 2 | (rescued in QP, code 323) 1.2e-10, -3.2e-10 | | |

At 200 GeV double precision is short of the QP value by its estimate (below
MadLoop's default threshold of 1e-3, so not rescued); QP agrees with
HELAC-Onia to 1e-12.

**Relative momentum.** Unlike Upsilon > etac a, |M|^2(q) is not analytic in
q^2 here: |M|^2(q)/|M|^2(0) - 1 rises from -4.4e-3 at q = 0.03 GeV to +0.6
at 0.3 GeV, and below 5 MeV it goes to zero like 0.12 q ln(q/0.8 GeV)
(-8.2e-4 at q = 1 MeV; TIRust and COLLIER agree to 1e-6,
`data/relmom_gg_jpsi_ups_smallq.txt`). |M|^2(q) is thus continuous at q = 0,
with a non-analytic approach that a polynomial fit cannot extrapolate (a
cubic fit in q^2 from 0.03 to 0.3 GeV misses the threshold value by 1.1%).
The threshold value itself is the one HELAC-Onia computes at q = 0.

## Running it

- `LI_WORK=DIR python3 -I li_check.py ups_etac_a gg_jpsi_ups` (outputs in DIR).
- HELAC-Onia: built in a scratch copy (the HELAC-Onia tree unchanged):
  - LoopTools from `vendor/looptools/LoopTools`, as its `install_LT`
    (`./configure --prefix=...; make; make install`, lib64 renamed lib). On
    this host (gcc 15) configure's flags needed three changes in the
    generated `makefile`: `-fallow-argument-mismatch` in FFLAGS, no `-m32`
    (and `-b32`), and `NOUNDERSCORE = 0`;
  - `addon/pp_psiY_SPS/src` with `src/Helac_Global.f90`, `makefile_check`
    pointed to that LoopTools (FFDIR, `-fallow-argument-mismatch`), the
    modules built first (`make -f makefile_check pp_psiY_global.o
    Helac_Global.o`, then `check`);
  - in `pp_psiY_check.f90`, before `CALL generate_var_fromPS`, an optional
    read of mg2psiY from `mg2.input`.
- `python3 -I helac_psiY.py helac CHECK POINTS.json`, then
  `python3 -I helac_psiY.py madloop OUTDIR POINTS.json OUT.json`.
