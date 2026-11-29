# Loop-induced processes with bound states

MadLoop's one-loop amplitude squared |M|^2 of processes whose lowest order is
one loop (`[sqrvirt=QCD]`), with S-wave bound states and at most two P-wave
bound states: the loop amplitudes of every constituent helicity configuration
are projected on the bound states and then squared (`docs/onia_loop.md`,
"Loop-induced processes"). TIRust pin 6ba4b53.

- `li_check.py`: per case, |M|^2 at two points at rest and boosted, in the
  stability test, both loop directions and quadruple precision; the poles;
  the physical helicity configurations; and a relative momentum q of the
  constituents (ordinary integrals, also for COLLIER). Results in
  `data/li_results.json`.
- `pw_fd.py`: a P wave against finite differences of the S-wave
  amplitudes of the same constituents, and two P waves against those of
  one-P-wave amplitudes (finite part and 1/eps). Results in
  `data/pw_fd_results.txt` and `data/pw2_fd_results.txt`.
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

## A P wave: chib_J > Jpsi a and Upsilon > chic_J a

`chib0(1|3P01) > Jpsi(1|3S11) a QED=1 / t t~ [sqrvirt=QCD]` (62 loop
diagrams; the acceptance test), and chib1, chib2 > Jpsi a, Upsilon > chic0 a,
Upsilon > chic2 a (the P wave produced, and moving in the rest frame of the
Upsilon). The b b~ singlet couples to the c c~ singlet through two gluons;
QED=1 leaves out the photon exchange.

- chib0 > Jpsi a: |M|^2 = 4.0997333659986e-08 at rest and boosted (to
  2e-14), in both loop directions and QP (to 3e-15) (`li_check.py`); no
  poles (2e-15); the helicity configurations add up (9e-16). The other four
  cases: rest and boosted to 5e-14, poles below 2e-14 of |M|^2, all stable
  in double precision.
- The derivatives of the propagators (the integrals of a doubled line) are
  44% of |M|^2 of chib0 > Jpsi a. The photon's Ward identity (its
  polarisation replaced by its momentum: |M|^2 / |M|^2 = 3e-14 in DP, 3e-16
  in QP) holds with and without them, so it does not test them; nor do the
  frames.
- **Finite differences** (`pw_fd.py`): the projected 3PJ amplitudes against
  the derivative of the 3S1 amplitudes of `Upsilon(1|3S11) > Jpsi(1|3S11) a`
  (the same constituents, the loop amplitudes in the same order), the pair
  of the P wave with a relative momentum +-h along the three axes of its
  rest frame, combined with the Clebsch-Gordan coefficients and the
  directions eps(L_z). The comparison is colour-weighted: single
  colour-stripped loop amplitudes of the S wave grow like 1/h (Coulomb-like
  terms, a gluon between b and b~ in a colour state that the singlet
  projection removes), and many have a vanishing row of the projected
  colour matrix. Colour-weighted amplitudes, FD vs dual, at h = 1e-3 / 3e-4 /
  1e-4 GeV (|M|^2 at 1e-4 GeV):

| Decay | P wave | 1e-3 | 3e-4 | 1e-4 | |M|^2 |
|---|---|---|---|---|---|
| chib0 > Jpsi a | decaying, J = 0 | 4.7e-7 | 5.1e-8 | 3.4e-8 | 4.8e-8 |
| chib1 > Jpsi a | decaying, J = 1 | 3.4e-7 | 3.7e-8 | 6.9e-8 | 7.7e-8 |
| chib2 > Jpsi a | decaying, J = 2 | 5.6e-7 | 5.6e-8 | 7.1e-8 | 7e-10 |
| Upsilon > chic0 a | produced, J = 0 | 4.6e-7 | 3.2e-8 | 8.3e-9 | -1.6e-9 |
| Upsilon > chic2 a | produced, J = 2 | 5.8e-7 | 4.4e-8 | 1.1e-8 | 7e-9 |

  The h^2 truncation dominates at 1e-3 GeV, the rounding below 1e-4 GeV.
- Relative momentum (`li_check.py`, TIRust only: COLLIER has no doubled
  lines; q = 0.03..0.3 GeV): |M|^2(q)/|M|^2(0) - 1 is linear in q near 0,
  -0.155 q/GeV, so the q^2 fit that `li_check.py` prints (-4.5e-3) does not
  apply; polynomials in q (degree 2 to 4) give the threshold value to
  1e-5..1e-4.

## Two P waves: chib0 > hc a and chib2 > hc a

`chib0(1|3P01) > hc(1|1P11) a QED=1 / t t~ [sqrvirt=QCD]` (62 loop
diagrams; C parity: + > (-)(-)) and chib2 > hc a. The b b~ singlet couples
to two gluons, which make the c c~ pair with the photon.

- **The infrared pole.** Unlike S waves and a single P wave, the amplitude
  has a 1/eps pole: a soft gluon between the two pairs couples to their
  colour dipoles (the dipole-dipole exchange of He, Kniehl and Wang,
  arXiv:1809.07993, the two-P-wave virtual of `../two_pwave`) and leaves
  the tree level of the pairs in S-wave octets, b b~[3S1(8)] > c c~[1S0(8)]
  a, which NRQCD absorbs into the colour-octet contributions. Per projected
  amplitude A = a1/eps + a0: |M|^2 has ANS(1) = |a0|^2, ANS(2) = 2 Re(a1
  a0*) and ANS(3) = |a1|^2; for chib0 > hc a, 1/eps -0.188 and 1/eps^2
  0.0248 of |M|^2 (ANS(3) >= ANS(2)^2/(4 ANS(1)), as for one pole), for
  chib2 > hc a -0.066 and 0.026.
- chib0 > hc a: |M|^2 = 3.9407220493274e-09 at rest and boosted (1.2e-14),
  in both loop directions and QP (3e-14), finite part and poles alike
  (`li_check.py`); the helicity configurations add up (2e-16). chib2 > hc
  a: |M|^2 = 3.4912752481671e-09, rest and boosted to 7e-14, QP to 3e-14.
- **Finite differences** (`pw_fd.py`): the projected amplitudes, finite
  part and 1/eps part, against the derivative of the one-P-wave amplitudes
  of the same constituents, with the other pair still a P wave: of
  chib0 > etac a and chib2 > etac a in the relative momentum of the c c~
  pair (K=2, the spin singlet 1P1 against 1S0), and of Upsilon > hc a in
  that of the b b~ pair (K=1, 3P0 and 3P2 against 3S1). Colour-weighted
  amplitudes, FD vs dual:

| Case | K | h (GeV) | finite part | 1/eps |
|---|---|---|---|---|
| chib0 > hc a | 2 | 3e-4 / 1e-4 / 3e-5 | 1.2e-8 / 1.4e-9 / 1.7e-10 | 1.1e-8 / 1.2e-9 / 1.8e-10 |
| chib0 > hc a | 1 | 1e-4 / 3e-5 | 2.5e-8 / 5.6e-7 | 4.9e-8 / 6.2e-7 |
| chib2 > hc a | 2 | 3e-4 / 1e-4 / 3e-5 | 1.4e-8 / 1.8e-9 / 2.5e-9 | 1.8e-8 / 2.0e-9 / 2.0e-10 |
| chib2 > hc a | 1 | 1e-4 / 3e-5 | 5.5e-8 / 5.0e-7 | 1.1e-7 / 5.7e-7 |

  At h = 1e-3 GeV (K=2) and 3e-4 GeV (K=1) TIRust refuses some integrals of
  a doubled line of the one-P-wave output (return code 410); below 1e-4 GeV
  the rounding of the b b~ differences grows. The one-P-wave amplitudes
  with a relative momentum q have a pole too (of order q, the dipole of
  the differentiated pair with the two constituents of the other one).
- The relative-momentum scan of `li_check.py` is left out: with the pole,
  |M|^2(q) is not analytic at q = 0.
- **The pole predicted** (ONIA_IR_POLES): the dipole-dipole term of the
  two-P-wave virtual at the amplitude level, with the tree-level amplitudes
  of b b~ > c c~ a (4 diagrams, the photon on any quark line) with both
  pairs in S-wave states in the place of the Born (the dipole-dipole and
  P -> S terms). Predicted against computed 1/eps and 1/eps^2 coefficients
  of |M|^2 (the points of `li_check.py`, which prints them; the raw lines
  in `data/pw2_poles_predicted.txt`):

| Case | rest (DP) | boosted (DP) | QP |
|---|---|---|---|
| chib0 > hc a | 6e-15 / 8e-15 | 5e-14 / 6e-14 | 3e-15 |
| chib2 > hc a | 1e-13 / 1e-14 | 3e-13 / 2e-13 | |
| g g > hc hb | 7e-11 / 4e-11 | | 8e-15 / 6e-15 |
| chib0 > etac(1\|1P18) g | 2e-12 / 1e-13 | 1e-10 / 1e-12 | 7e-13 / 2e-14 |
| hb > Jpsi(1\|3P08) g | 2e-13 / 7e-14 | 3e-12 / 2e-13 | 9e-16 / 3e-15 |
| Upsilon(1\|3P08) > etac(1\|1P18) g | 2e-12 / 6e-12 | 7e-11 / 9e-11 | 7e-13 / 8e-13 |

  The three last ones have colour-octet P-wave states (QED=0 / t t~): their
  tree amplitudes vanish otherwise than by colour (a single gluon makes no
  1P1 or 3P0 pair; the Born of their [virt=QCD] outputs is 1e-36..1e-41 of
  the one-loop |M|^2), so that they are loop-induced. Their poles have the
  P -> S terms too (a pair in an S-wave state, the other still a P wave,
  linked to the gluon and to the octet state; 6 contributions for chib0 >
  etac(1|1P18) g, 20 for the two octets), and the octet transitions P[8] ->
  S[1], S[8] (d and f structures). The QP residues of 1e-13 are those of the
  double-precision prediction (contributions that cancel: |a1| is 2e-3 of
  |a0| for the two octets, Re(a1 a0*) 1% of |a1||a0| for chib0 > etac g).

  g g > hc(1|1P11) hb(1|1P11) QED=0 / t t~ (1239 loop diagrams, one point
  at sqrt(s) = 20 GeV, seed 7; CTModeRun 1 and 4) has two produced pairs,
  with the i pi part of the kernel: |M|^2 = 5.6821299416597e-11 (QP; DP
  6e-12 off), 1/eps -1.999959306092e-12, 1/eps^2 2.298064160066e-13. The
  DP difference is that of the double-precision poles (2.4e-10 from QP).

  So the pole is the dipole-dipole exchange, with the normalisation of the
  virtual (`../two_pwave`): an independent check of MadLoop's 1/eps parts of
  the doubled, tripled and two doubled lines.
- **The NRQCD counterterm** (ONIA_NRQCD_CT, printed by the points driver of
  `tools/onia_loop_check.py`, `run_points(..., mu_l=...)`): A_CT = -a1
  [1/eps + ln(mu_R^2/mu_L^2)]. chib0 > hc a at the point of `li_check.py`:
  the poles of ANS + CT are 1e-15 of |M|^2, and at mu_L = M = 9.4 GeV

| mu_R | (ANS(1)+CT(1))/(alpha_s/2pi)^4 | / mu_R = M/2 - 1 | ANS(1) / mu_R = M/2 - 1 |
|---|---|---|---|
| M/2 | 3.16786924844965e-02 | 0 | 0 |
| M | 3.16786924844967e-02 | 7e-15 | -0.24 |
| 2 M | 3.16786924844965e-02 | 2e-15 | -0.40 |
| 4 M | 3.16786924844968e-02 | 1e-14 | -0.49 |

  at fixed alpha_s (the points driver, as check_sa, sets MU_R without
  running alpha_s: alpha_s/2pi = 0.0187803 at every mu_R; the amplitude has
  no UV renormalisation): the subtracted |M|^2 does not depend on mu_R (the
  ln mu_R of a0 cancels against the counterterm), and ANS(1) is the
  subtracted |M|^2 at mu_L = mu_R.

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

- `LI_WORK=DIR python3 -I li_check.py ups_etac_a gg_jpsi_ups chib0_jpsi_a
  chib0_hc_a` (outputs in DIR).
- `python3 -I pw_fd.py PWAVE_OUT SWAVE_OUT K H...`, the outputs built with
  `tools/onia_loop_check.py` (`output_process`, `build_driver`; TIRust with
  raised propagator powers).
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
