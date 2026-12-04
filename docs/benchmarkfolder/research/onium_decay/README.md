# One-loop virtuals of onium decays: H -> l+ l- a against He and Huang

He and Huang, arXiv:2608.23439, give NLO QCD widths of eta_c, chi_c0,1,2 (and eta_b, chi_bJ) -> l+ l- a for l = e, mu, with photon-energy cuts of 100, 300 and 500 MeV. Their Tables 1 and 2 list NLO (LO) widths in eV. At this order the NLO correction is the virtual alone: a colour singlet cannot emit a single real gluon. Here MadLoop's virtual of the decays (`[virt=QCD]` with the bound state in the initial state, `docs/onia_loop.md`, "Decays") is integrated over the three-body phase space and compared with their charmonium columns. The script is `hh.py`; the results are in `data/`.

## Setup

These are their inputs:
- alpha = 1/137;
- m_Q = m_H/2, with the PDG hadron masses: 2.984 GeV (eta_c); 3.415, 3.511, 3.556 GeV (chi_c0,1,2);
- |R_S(0)|^2 = 0.810 GeV^3 and |R'_P(0)|^2 = 0.075 GeV^5;
- m_e = 0.511 MeV and m_mu = 0.106 GeV;
- mu_R = m_H;
- on-shell mass and field renormalisation;
- photon exchange only, generated as `... > l+ l- a / z h`.

The decay LDME (`Block ldme_decay`: an explicit entry, which overrides onia_decay's link to `Block ldme`) is 2 Nc |R(0)|^2/(4 pi) for the S wave and 2 Nc 3 |R'(0)|^2/(4 pi) for the P waves.

The integral is Gamma = 1/(2M) int |M|^2 dPhi_3, written as an integral over the lepton-pair mass m12 and the lepton angle in the pair rest frame:
- dPhi_3 = p* |p_a|/(64 pi^3 M m12) dm12^2 dcos(theta*);
- Gauss-Legendre in u = ln(m12^2 - 4 m_l^2), 24 nodes on each of 4 panels, with the cut boundaries as panel edges;
- 4 nodes in cos(theta*), exact for |M|^2, which is quadratic in cos(theta*) at fixed m12.

There are 384 points per channel, and every one is stable in double precision (code 213). The poles vanish, at most 2e-7 of the Born.

The virtual is linear in alpha_s, so NLO = LO + alpha_s C, with C = int Born * finite/(2 pi).

The points of `data/` were evaluated in a boosted frame (velocity 0.6 along (1,2,3)/sqrt(14)). At the time (85c29a2be0), a P-wave state exactly at rest decaying into three particles was wrong in double precision, and the QP rescue of a decay was refused at threshold; MadLoop reported those points unstable (420). Both were MadLoop-side and are fixed: the allocatable derivative arrays (66554a1ba5) and the decaying state exactly on its mass shell in QP. With the fixes, chi_c0 > e+ e- a at rest gives 384 stable points and the boosted widths to every digit. `run_rest` evaluates at rest.

## Results

**The cut.** With E_gamma > E_cut in the rest frame of H (m12^2 < m_H^2 - 2 m_H E_cut, their text), the 100 MeV entries agree. Their 300 and 500 MeV entries are higher, already at LO: up to 7% for chi_c1 (`data/hh_summary_egamma.json`). With m12 < m_H - E_cut (`HH_CUT_MODE=mH-m12`), all 24 LO entries agree to their printed digits (`data/hh_summary_mhcut.json`). An example:

| | MadLoop, m12 < m_H - E_cut | He-Huang |
|---|---|---|
| eta_c > mu+ mu- a, LO, 100 / 300 / 500 MeV (eV) | 71.426 / 71.094 / 70.403 | 71.4 / 71.1 / 70.4 |

The MadLoop LO of eta_c also equals their eq. (14a), integrated on the same grid.

**NLO.** With one alpha_s per state, all their NLO entries are reproduced within their rounding (`data/hh_alpha_fit.json`). The largest residual is 1.65 half-units of their last digit.

| State | Fitted alpha_s | One-loop running from alpha_s(m_Z) = 0.118, 4 flavours below m_b = 4.7 |
|---|---|---|
| eta_c | 0.2347 | 0.2351 |
| chi_c2 | 0.2230 | 0.2229 |
| chi_c0 | 0.2245 | 0.2256 |
| chi_c1 | 0.2265 | 0.2237 |

The chi_c0 and chi_c1 corrections are small, so their alpha_s is loosely determined.

**NLO coefficients K, with NLO = LO (1 + K alpha_s/pi), at 100 / 300 / 500 MeV:**

| | e | mu |
|---|---|---|
| eta_c | -3.392 / -3.391 / -3.390 | -3.430 / -3.428 / -3.425 |
| chi_c0 | 0.335 / 0.210 / 0.185 | 0.597 / 0.268 / 0.198 |
| chi_c1 | 1.382 / -0.339 / -0.881 | 1.386 / -0.336 / -0.879 |
| chi_c2 | -4.185 / -4.842 / -5.035 | -2.954 / -4.192 / -4.592 |

For comparison, eta_c > a a has K = -(20-pi^2)/3 = -3.377.

## Running it

```text
export HH_WORK=<a scratch directory>
python3 -I hh.py generate etac e                    # output and driver
python3 -I hh.py run etac e 24                      # E_gamma > E_cut
HH_CUT_MODE=mH-m12 python3 -I hh.py run etac e 24   # m12 < m_H - E_cut
```

`generate` uses `loop_sm_onia-full` and sets the masses, alpha and the LDME in the cards. A P-wave output takes a few minutes to build. A run takes about 10 s per channel.

## Colour-octet decays

`octet.py` (results in `data/octet_results.json`) checks the one-loop virtual of colour-octet decays.

**1 -> 2 decays at rest and boosted, against the time-reversed 2 -> 1 productions.** The virtuals are equal (to 1e-12), the poles equal ONIA_IR_POLES, and the Born equals the tree-level decay output (to 1e-16). Finite parts in units of Born * alpha_s/(2 pi), mu = M = 3.1 GeV:

| Decay | Production | Finite part |
|---|---|---|
| 1S0[8] > g g | g g > 1S0[8] | 12.648606234876 |
| 3S1[8] > u u~ | u u~ > 3S1[8] | 7.955603598241 |
| 3P0[8] > g g | g g > 3P0[8] | 11.759717345988 |
| 3P2[8] > g g | g g > 3P2[8] | 15.182917379447 |

**1 -> 3 decays, boosted: the poles against ONIA_IR_POLES.**
- 1S0[8] > u u~ g agrees to 1e-12.
- 3S1[8] > g g g agrees to 1e-11.
- 3P1[8] > u u~ g agrees to 1e-11. This includes the P -> S terms of a decaying octet, to the S-wave singlet and octet states.

## A P wave into a P wave

`ppwave.py` (results in `data/ppwave_results.json`) checks the one-loop virtual of a P-wave state decaying into another P-wave state (b b~ into c c~, m_b 4.7, m_c 1.55, mu = M = 9.4 GeV, TIRust pin 6ba4b53). For each decay it compares, at two points:
- the Born against the tree-level decay output (onium masses set to m1+m2);
- the poles at rest and boosted against ONIA_IR_POLES, split into their terms: T1 the colour-linked Borns, T2 the P -> S terms of the two states, T3 the dipole-dipole exchange;
- the finite part at rest and boosted, in the two loop directions and in quadruple precision.

At leading order in v a P-wave pair (any colour) does not couple to a single gluon or photon. Each quark line needs two vertices, so a P > P decay needs two bosons in the final state. The 1 -> 2 decays chib0 > 3P0[8] g, 3P0[8] > 3P0[8] a and 3P0[8] > chic0 g vanish at tree level: the tree output gives 1e-40, as does MadLoop's Born.

Results, the poles in units of Born * alpha_s/(2 pi):

| Decay | Born / tree | 1/eps: computed - predicted | T1, T2, T3 |
|---|---|---|---|
| 3P0[8] > 3P0[8] a a | 1 to 3e-15 | QP 1.3e-14, 3.7e-14; DP 1e-8 to 1.9e-7 | 1.945, 0, -0.971; 0.453, 0, -1.771 |
| 3P0[8] > chic0 a g | 1 to 1e-15 | QP 1.3e-13, 5e-14; DP 6.6e-10 to 2.7e-7 | -16.64, 0 + -6.86, -5.29; -9.28, 0 + -11.99, 13.03 |
| chib0 > chic0 g g | 1 to 3e-15 | DP 1.4e-7, 1.0e-8 at rest, 9.3e-7, 3.7e-7 boosted (of -182.47 and 290.71) | -24.44, 13.26 + -171.47, 0.18; -14.93, 8.44 + 319.56, -22.35 |

- In 3P0[8] > 3P0[8] a a the P -> S terms vanish for equal masses: only the T structure links the two octets. The dipole-dipole term is most of the pole. QP and DP finite parts agree within the accuracy estimate (1.6e-9, 5e-8).
- In 3P0[8] > chic0 a g the P -> S term of the decaying octet vanishes (equal masses, T only); that of chic0 links the octet and the gluon. QP and DP finite parts agree to 1.8e-9 and 5.4e-9.
- In chib0 > chic0 g g a wrong sign of T3 would be off by 45 at the second point, and one of the decaying state's P -> S term (8.44) by 17. 1/eps^2 is -6 (two gluons). Rest and boosted agree to 2.6e-9, the loop directions to 4e-9.
