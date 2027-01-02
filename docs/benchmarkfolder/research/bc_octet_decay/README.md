# The 1/eps pole of a decaying P-wave colour octet with unequal masses

`ONIA_PW_SOFT_POLE` (template `madgraph/iolibs/template_files/loop_optimized/onia_loop.inc`) takes a decaying
P-wave state as the produced one with momentum -P and m_Q, m_Qbar exchanged, R -> 1/R. Only the total-charge
part (1/R-R)/2 of Q_eff(88) changes, and only for unequal masses. No test covered it. This folder tests it.

## Outcome

- **The R -> 1/R branch is right.** In 7 octet decays the computed 1/eps and 1/eps^2 equal `ONIA_IR_POLES`:
  to 3.4e-12 in double and 2.7e-15 in quadruple precision (relative). Without the exchange the 1/eps would be
  off by 0.17 to 3.2 per Born alpha_s/(2 pi).
- **The decays equal the time-reversed productions** (Born, finite part, poles) to 3e-13.
- **A disagreement elsewhere.** In 3P1[8] and 3P2[8] > u d~ g (and a singlet, 3P1[1] > u d~ g) the plain `[virt=QCD]`
  1/eps misses the prediction by 0.1 to 1.0. The prediction is right; the virtual is incomplete. MadLoop discarded (up to 0714979dac)
  the loops with a W and a gluon between the c b~ and u d~ lines (it warns "not pure (QCD)-perturbation"), and
  the P[8] -> S[1] and P[1] -> S[8] poles are in those loops. Kept, the poles agree to 1.5e-13 (absolute, QP).
- **Not tested.** The same exchange for two P-wave states, one of them decaying (`ONIA_PW2_SOFT_TERM` and
  `ONIA_PW2_DIPOLE_DIPOLE`, which have their own copies of it); a massive coloured final leg; 3P0[8] > u d~ g.

## Setup

- MadGraph `onia_loop` at e88930756f (HEAD moved to cb219ada02 during the runs, with no change to the code), TIRust pin e4f03f1
  (`HEPTools/tirust/lib`), reduction 9, mu = M. All processes have `/ t t~` and `[virt=QCD]`.
- Model: a scratch copy of `loop_sm_onia` with one more restriction card (`make_model.py`): `c_mass` with
  Wolfenstein lambda and A nonzero, rho = eta = 0. With the diagonal CKM of `c_mass`, c b~ does not annihilate.
- Why not c b~ g: its threshold is m_c + m_b, the mass of the state, so it has no phase space. The pair must
  annihilate through a W.
- Masses: m_c = 1.55, m_b = 4.7 GeV for e+ ve g and u d~ g. For an on-shell W, m_c = 30, m_b = 90 GeV (M = 120 > m_W).
- Points: two at rest and the same two boosted (velocity 0.6). A 1 -> 2 decay has no free invariant, so its two rest
  points differ only in direction; other mass ratios are in the time-reversal table.
- DP: the default mode and the two loop directions (`CTModeRun` -1, 1, 2; codes 213, 110). QP: `CTModeRun` 4 (code 120).

**Does the term contribute?** In `onia_loop_pwsoft.inc` of Bc+(1|1P18) > w+ g the only link is the gluon with the T
structure of Q_eff(88) (`PWS_KIND` 2), whose factor is (1/R-R)/2. The D structure vanishes there (f.d = 0) and so
does S[1] (Tr T^a = 0): the whole P -> S pole is the term under test.

**Why not a singlet or equal masses?** A singlet has only Q_eff(18), with 2+R+1/R, unchanged by R -> 1/R. At equal
masses (1/R-R)/2 = 0. Both were run: undoing the exchange changes nothing.

## Poles

Units: Born alpha_s/(2 pi). c1 = 1/eps at the two rest points (boosted: the same); T = the (1/R-R)/2 term;
"no R" = the error of the prediction without the exchange. The last two columns are the largest relative
deviations of c1 over all points.

| Decay | c1 computed (QP) | T | no R | DP | QP |
|---|---|---|---|---|---|
| 1P1[8] > w+ g | -12.3467523194 | -1.2694 | +2.5388 | 3.8e-15 | 1.3e-15 |
| 3P0[8] > w+ g | -11.3908106810 | -0.3135 | +0.6269 | 1.7e-15 | 6.7e-16 |
| 3P1[8] > w+ g | -11.9190731894 | -0.8417 | +1.6835 | 1.3e-15 | 8.9e-16 |
| 3P2[8] > w+ g | -11.4883500970 | -0.4110 | +0.8220 | 1.6e-15 | 1.1e-15 |
| 1P1[8] > e+ ve g | -17.4643767655, -7.9939619889 | -1.5887, -0.0870 | +3.1773, +0.1741 | 2.3e-12 | 1.1e-15 |
| 1P1[8] > w+ u u~ | -15.6264596227, -12.2522692418 | -0.8653, -0.2231 | +1.7306, +0.4463 | 9.9e-13 | 2.7e-15 |
| 1P1[8] > u d~ g | -21.3830107711, -19.4976608078 | -0.7487, -0.3251 | +1.4974, +0.6502 | 3.4e-12 | 1.6e-15 |

1/eps^2 is -3 (one gluon), -8/3 (u u~) and -17/3 (u d~ g), as predicted, to 1.8e-13 (DP) and 2.3e-15 (QP).

## Negative controls

Made in a copy of the output (`controls.py`), chosen at run time: R -> 1/R undone ("no R"), P -> -P undone
("no K"), both undone. The computed poles do not use this routine and do not change. Error of the predicted c1:

| Decay, rest point | as template | no R | no K | both |
|---|---|---|---|---|
| 1P1[8] > w+ g | 2e-14 | +2.539 | +2.539 | 2e-14 |
| 1P1[8] > w+ u u~, 1st | 9e-12 | +1.731 | +2.609 | +0.878 |
| 1P1[8] > w+ u u~, 2nd | 1e-14 | +0.446 | -1.644 | -2.090 |

With a T link alone (w+ g, e+ ve g) undoing both cancels: those decays fix only the product of the two signs.
w+ u u~ has D and T links on both quarks and fixes each sign.

## Time reversal

w+ g > state against state > w+ g at the same momenta: m_c/m_b = 30/90, 90/30, 50/70, 60/60; at rest along z, at rest
in a generic direction, boosted; DP and QP; 24 comparisons per state. The crossing is legitimate for a 2 -> 1 process
with real couplings (rho = eta = 0) and no width in a propagator: the summed |M|^2 is the same. For 1 -> 3 there is no
2 -> 1 counterpart. The production does not use the R -> 1/R branch, so this is an independent check.

| State | Born ratio | Finite part (QP), 30/90; 50/70; 60/60 | Born | finite | 1/eps |
|---|---|---|---|---|---|
| 1P1[8] | 48 | -5.7786088944; -3.9793400152; -3.7312991707 | 2e-15 | 2e-14 | 5e-15 |
| 3P0[8] | 16 | -1.2290792214; 1.0295360767; 1.2777703782 | 9e-16 | 3e-13 | 3e-15 |
| 3P1[8] | 16 | 3.5380133119; 8.8113032332; 9.3437449603 | 2e-15 | 1e-13 | 7e-15 |
| 3P2[8] | 16 | 4.7592510705; 8.7618380743; 9.1032895905 | 4e-16 | 4e-14 | 3e-15 |

The last three columns are the largest relative differences. 90/30 equals 30/90.

**The Born ratio** is 48 x LDME(decay)/LDME(production). The production averages over 3 W and 2 x 8 gluon states (48).
The decay averages over 2J+1, which cancels the 1/(2J+1) of the production normalisation. The default decay LDME is
LDME/(2J_H+1) with J_H the spin of the hadron: 1 for Bc+ (1P1), 1/3 for B*c+ (3PJ).

## Second check

By a second agent, which tried to refute the result (`recheck.py`, `logs/recheck.log`).

- **Not circular.** The loops alone give the term, without `ONIA_IR_POLES`: c1 of state > w+ g at m_c/m_b = 30/90 minus
  c1 at 60/60 (same M, same momenta, QP) is -1.2694073899, -0.3134657515, -0.8417282599, -0.4110051675 for 1P1, 3P0, 3P1,
  3P2, the T link of the predictor to all digits shown. At 60/60 the computed c1 is the textbook pole of a massive octet and a
  gluon, -(C_A + gamma_g) - 2 C_A ln(M^2/(M^2 - m_W^2)) = -11.0773449295.
- **Rerun from an empty directory.** `poles` of 1P1[8] > w+ g and > w+ u u~, with the controls, and `keepw` of 3P1[8] > u d~ g:
  identical to the records in every digit.
- **New mass ratios.** 1P1[8] > w+ u u~ at 90/30, 50/70, 70/50, 10/110 and 110/10, two new points each: the pole agrees to
  1.5e-13 in QP and 8e-11 in DP (absolute). Every control fails, by 0.035 to 2.9. Under m_c <-> m_b the T part is even
  and the D part odd.

## The disagreement in u d~ g

`ONIA_IR_POLES` has here also the links of u and d~ to the other colour: S[1] for the octet, S[8] for the singlet
("Delta links"). The computed 1/eps lacks exactly these. c1 computed - predicted, QP, W width 0, two rest points:

| Decay | Delta links | as generated | W loops kept | Finite part: as generated | Finite part: W loops kept |
|---|---|---|---|---|---|
| 3P1[8] | +1.02673, -0.23161 | -1.02673, +0.23161 | 4e-15, 1e-14 | 1.109, -17.190 | 14.446, -9.529 |
| 3P2[8] | +0.75905, +0.09838 | -0.75905, -0.09838 | 7e-15, 4e-15 | 3.531, -19.070 | 5.648, -19.271 |
| 3P1[1] | -0.11341, -0.11171 | +0.11341, +0.11171 | 7e-15, 1e-14 | -14.722, 13.021 | -11.289, 15.323 |
| 1P1[8] | 0, 0 | 3e-14, 1e-14 | 4e-14, 1e-14 | -16.448, -14.371 | -18.706, -16.910 |

- Without the Delta links the prediction equals the poles as generated, to 1.4e-13 (QP; 3e-11 in DP).
- "W loops kept" is `mg_keepw.py`: `bin/madgraph` with `LoopAmplitude.filter_loop_for_perturbative_orders` changed in
  memory to allow a W in the loop. 3P1[8]: 54 loops instead of 26.
- In 1P1[8] the Delta links vanish (1S0 couples to the W as q^mu, and the massless u d~ current is conserved), so
  the poles agree either way, but the finite part changes by -2.3 and -2.5. **The pole check does not see the
  missing loops there.**
- On the complete loops the controls again fail: 3P1[8], 3P2[8] in `logs/keepw.log`.
- The finite parts with the W loops kept have no independent check. Only their poles do.
- The w+ g, e+ ve g and w+ u u~ outputs have no such warning.

## Files and rerun

```text
bash run_all.sh        # one process, nice 10, make -j 2; outputs in $BCW (scratch), records in data/ and logs/
                       # PY: a python3 with numpy; without the repository's TIRust: install tirust first
```

| File | Contents |
|---|---|
| `make_model.py` | the scratch model with V_cb |
| `common.py` | the cases, generation, build |
| `controls.py` | the instrumented copy of an output, and its controls |
| `mg_keepw.py` | MadGraph with the W loops kept (in memory) |
| `run_checks.py` | `poles`, `equal`, `reverse`, `keepw` |
| `summary.py` | `data/summary.json` and the numbers above |
| `recheck.py` | the second check: `loops` (from the records), `wuu` (not in `run_all.sh`) |
| `data/` | one JSON per check: momenta, results, links, controls |
| `logs/` | printed results |

The runs were launched in steps, with the same commands as `run_all.sh`; the script as a whole was not run. The
MadGraph outputs were deleted. For the repository the absolute paths in `env.sh`, `common.py` and `mg_keepw.py` were
made relative; after that only the imports were checked.
