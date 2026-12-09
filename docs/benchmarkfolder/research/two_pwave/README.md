# Two P-wave bound states: the IR poles of the one-loop virtual

Phase 0 of the two-P-wave plan (`references/PLAN.md`): the 1/eps poles of the
one-loop QCD virtual of a process with two P-wave bound states, in MadLoop's
conventions, ready for `ONIA_IR_POLES`, and the MS-bar NRQCD counterterm of
the eight-quark operators of He, Kniehl and Wang (HKW, arXiv:1809.07993).

Files (each prints `ALL CHECKS PASSED` and exits 0). They need a Python with
numpy, scipy and sympy. The Python of `tools/tirust_env.sh` has no scipy; any
Python 3.12+ environment with these packages works, e.g. on itphlies
`/nix/store/c6nxx4wpd2j84by23drfqjfwcljdws43-python3-3.13.12-env/bin/python3`
(numpy 2.4.4, scipy 1.17.1, sympy 1.14.0). Rerun there on 2026-12-03:
`kernel_check.out` is reproduced exactly; `sigma3_check.out` too, except one
printed fit coefficient in its fourth decimal (J2=1, a_5: -0.6598 recorded,
-0.6597 now), from the library versions; every check passes.
- `README.md`: the derivation, the formulas, the counterterm, the
  specialisations, the comparison with HKW;
- `kernel_check.py`: the dipole-dipole kernel (HKW eq. (8)) against a direct
  evaluation of the soft integral (angular average and Feynman parameters),
  for 1.001 <= w <= 100, and the limit w -> 1. Output:
  `kernel_check.out` (7 s);
- `sigma3_check.py`: tree amplitudes e+e- -> gamma* -> (cc~)(cc~) written
  from scratch, with Leibniz duals for the two relative momenta. It covers:
  - HKW's eq. (5), sigma_1, sigma_2 and sigma_3;
  - the reference value of the dipole-dipole pole of
    `e+ e- > chic0(1|3P01) hc(1|1P11)`;
  - a direct check of term 3 from the CDT operator on constituent colours.

  Output: `sigma3_check.out` (2 min).

`FIXTURES.md` and `fixtures.py` in this folder are Phase 1's (TIRust
fixtures), not part of this derivation.

## 1. Result

In units of `alpha_s/(2 pi) (4 pi)^eps/Gamma(1-eps)` (`AO2PI`, as `POLES` of
`ONIA_IR_POLES`), with P-wave states 1 and 2:

```text
POLES(2) = [monopole double poles of BPROJ]                     (term 1, as today)
POLES(1) = [monopole single poles of BPROJ, Gamma_j]            (term 1, as today)
         + PSOFT_1[VS1] + PSOFT_2[VS2]                          (term 2)
         + PDD                                                  (term 3, new)
```

- **Term 1** is today's colour-linked-Born loop of `ONIA_IR_POLES` on the
  projected Born `BPROJ`, now the mixed derivative d1 d2 of the constituent
  amplitude. Octet P-wave states are massive adjoint legs, as today.
- **Term 2** is today's `ONIA_PW_SOFT_POLE` once per P-wave state i, with its
  S-wave amplitudes `VS_i` taken with the other P-wave state j still
  differentiated (sect. 4.2). The coloured legs k include state j if it is an
  octet (massive, momentum K_j, mass M_j).
- **Term 3** is the dipole-dipole exchange between the two pairs:

```text
PDD = 4 Re < B | Qh_1 . Qh_2 [ f1(w) eps1.eps2 + f2(w) (v2.eps1)(v1.eps2) ] | S1' S2' >

    = 4 FAC sum_{S1',k1} sum_{S2',k2} sqrt(CN(S1') CN(S2')) F(k1) F(k2)/(M1 M2)
        Re sum_{O,T,I,J} conj(BPROJ(I,O,T)) X(I,J;S1'k1,S2'k2)
                         [ f1(w) GVSS(J,O,T) + f2(w) VVSS(J,O,T) ]
```

Here:
- w = K1.K2/(M1 M2) and v_i = K_i/M_i, with K_i the physical momenta and
  M_i = m_Qi + m_Qbi;
- f1, f2 are HKW's functions (sect. 3.3, series near w = 1);
- `GVSS`, `VVSS` are the Born amplitudes with both pairs at q = 0 in their
  S-wave spin states, contracted with the orbital directions (sect. 4.3);
- X is the colour matrix of the two effective charges, F the mass factors of
  `ONIA_PW_SOFT_POLE` and CN = n_C'/n_C (`PWS_CNORM`).

For equal masses Qh_i = (T_Qi - T_Qbi)/m_i, with m_i the heavy-quark mass of
pair i. The MS-bar NRQCD counterterm is `CT = -PDD [1/eps + ln(mu_R^2/mu_L^2)]`
(sect. 5).

**Scope.** The formulas hold for any two P-wave states, in any combination:
- ^1P_1 or ^3P_J (J = 0, 1, 2);
- colour singlet or octet;
- the same or different heavy flavours (e.g. cc~ and bb~);
- identical states (via `ONIA_IDEN`);
- any number of S-wave states and partons besides.

Why it is general:
- **Spin.** The dipole keeps the spin of each pair (^3P_J -> ^3S_1,
  ^1P_1 -> ^1S_0). Its J enters only through the CG coefficients already
  inside `BPROJ`, `VS_i` and `GVSS`/`VVSS`. The kernel f1, f2 is
  spin-independent.
- **Colour.** Every S-wave state of `pwave_aux_states` enters: P[1] -> S[8],
  P[8] -> S[1] and S[8]. Term 3 sums over all colour-allowed pairs
  (S1', S2') with the Delta/D/T structures of Q_eff.

Assumptions and limits:
- the bound states are in the final state (MadLoop's restriction);
- in term 2, the self-term and LDME lines of `ONIA_PW_SOFT_POLE` rely on
  equal constituent masses within each pair (sect. 7, note 1). Terms 1 and 3
  hold for any masses;
- the i pi parts vanish for 2 -> 2 processes (sect. 3.3) and are given for
  the others.

Tested numerically:
- the kernel;
- term 3 for ^3P_0[1] + ^1P_1[1] (singlet x singlet, triplet x singlet), by a
  direct evaluation from the CDT operator;
- the same kernel and dipole normalisation in the real emission of
  ^3P_J1[8] + ^3P_J2[1] against HKW (sect. 8).

Not tested numerically: the octet x octet colour matrices (D, T) of term 3,
and term 2 with the other state differentiated. They are the same algebra.

## 2. Conventions of the onia layer (MadLoop)

These are read off `onia_loop.inc` and `loop_onia.py`; sect. 2.4 checks them
against the existing single-P-wave code.

- **Momenta.** The constituents of a bound state of momentum K, mass
  M = m_Q + m_Qb, are `p_Q = (m_Q/M) K + q` and `p_Qb = (m_Qb/M) K - q`, with
  q.K = 0 (`ONIA_CONSTITUENT_MOMENTA`, `ONIA_PW_SET_DUAL`). For equal masses
  this is K/2 +- q.
- **q <-> eps.** The P-wave amplitude is the derivative along the direction
  q = eps(L_z), `EPSLZ(:,L_z+2) = VXXXXX(K, M, L_z, +1)` (an outgoing
  eps^*). No other factor relates q to eps: the dual component of p_Q is
  `+EPSLZ` and that of p_Qb is `-EPSLZ`.
- **Projected amplitudes.** With h the constituent helicities and PROJ the
  spin projector (`ONIA_PROJ`, normalised `1/(2 sqrt(2 m_Q m_Qb))` as in
  arXiv:2402.19221 sect. 2):

  ```text
  B(J_z)    = sum_{L_z} CG(1 L_z; S S_z | J J_z) sum_h d_eps(L_z)[ PROJ(h; S_z) A(h) ]   (P wave)
  A_S(S_z)  = sum_h PROJ(h; S_z) A(h) |_{q=0}                                           (S wave)
  ```

  A P-wave and an S-wave state share PROJ, the colour strings and `FACT`.
  `FACT` = colour norm x prod_k (M_k/(2 m_Qk m_Qbk)) / (N_Ck (2J_k+1)) x LDMEs,
  with N_1 = 2 N_c and N_8 = N_c^2 - 1. The S-wave amplitudes of the soft
  current are therefore A_S with the S_z = J_z - L_z of the P-wave state
  (`VS` of `ONIA_PREPARE`).
- **Colour.** The colour strings carry the bare projectors, delta_ij (singlet)
  and T^c_ij (octet). The squared normalisations, 1/N_c and 2, are in
  `FACT` (`info['norm']`). An amplitude whose pair has another colour state C'
  than the P-wave state C carries sqrt(n_C'/n_C) = sqrt(`PWS_CNORM`): 6 for
  [1] -> [8] and 1/6 for [8] -> [1]. Below, colour matrix elements are taken
  between normalised states. The colour charges are those of the FKS layer:
  t^a for a final quark, -t^aT for a final antiquark, -i f for an octet.
- **Poles.** MadLoop's virtual is `2 Re(M_B^* M_1)`, with `ANS(2:3)` the
  coefficients of 1/eps and 1/eps^2 in units of
  `alpha_s/(2 pi) (4 pi)^eps/Gamma(1-eps) (mu^2/mu_R^2)^eps`, D = 4 - 2 eps.

### 2.1 The pole operator

At one loop the amplitude of massive or massless partons j has the poles
(Catani-Dittmaier-Trocsanyi; Becher-Neubert, arXiv:0904.1021)
`|M_1>_poles = (alpha_s/2 pi) Gamma |M_0>`, with, per unordered pair j < k:

```text
Gamma ⊃ - T_j.T_k W_c(w_jk) / eps                                      (j, k massive)
W_c(w) = beta coth(beta) = W(w) - i pi sigma_jk w/sqrt(w^2-1),
W(w)   = w ln(w + sqrt(w^2-1)) / sqrt(w^2-1),     w_jk = |p_j.p_k|/(m_j m_k),
```

Here sigma_jk = 1 if j and k are both outgoing or both incoming, 0
otherwise. In the 2 Re of the code this is
`LINKED/(2V) ln((1-V)/(1+V)) = -LINKED W(w)` per ordered pair, with
V = sqrt(1 - 1/w^2) (`ONIA_IR_POLES`). The massless-massive and
massless-massless terms (`1/eps^2 + ln(mu^2/s_jk)/eps (+ ln(m^2/s_jk)/eps)`)
and the Gamma_j (C_F for a massive quark) are those of the code.

### 2.2 Expansion principle

MadLoop expands the integrand in q before integrating (the derivative at
q = 0): it computes the hard region of the threshold expansion. The regions
with a soft gluon between two different external objects are scaleless at
q = 0, c (1/eps_UV - 1/eps_IR). The hard region then carries the pole -c/eps,
the IR pole of the full theory. So **the poles of the P-wave virtual are the
q-derivatives of the inter-leg terms of Gamma, with the constituents as
separate massive legs of momenta p_Q(q), p_Qb(q)**. This is the q-expansion
of the soft current: monopole plus chromo-electric dipole.

Intra-pair terms (Q-Qb of the same pair) do not contribute at first order in
q_i:
- w_QQb = p_Q.p_Qb/(|p_Q||p_Qb|) = 1 + O(q^2), since K.q = 0;
- p_Q^2 = m_Q^2 + O(q^2);
- the Casimirs are constant.

Their O(q^2) terms (the dipole-dipole of one pair) belong to D waves and to
the v^2 corrections of S waves. The P-wave amplitude has no own-pair pole.
The Coulomb singularity of the pair (potential region, 1/v) is scaleless at
v = 0. At q = 0 the intra-pair terms rebuild the octet charge (2 Re units):
-2 C_F - 2 T_Q.T_Qb W(1) = -(T_Q + T_Qb)^2 = -C_A or 0.

### 2.3 Soft current of a pair

With p_Q = m_Q v + q and p_Qb = m_Qb v - q, the eikonal current of the pair
is

```text
T_Q p_Q/(p_Q.k) + T_Qb p_Qb/(p_Qb.k)
  = (T_Q + T_Qb) v/(v.k)                                         monopole
  + Qh [q (v.k) - v (q.k)]/(v.k)^2 + O(q^2)                      dipole
Qh = T_Q/m_Q - T_Qb/m_Qb = Q_eff/M .
```

Here Q_eff is the effective generator of arXiv:2402.19221 sect. 3.1,
`(2+r+1/r) Q_1 + (1/r-r) Q_2` with r = m_Q/m_Qb, Q_1 = (T_Q - T_Qb)/2 and
Q_2 = (T_Q + T_Qb)/2 projected. The colour matrix elements between normalised
states are:

```text
<8,c| (T_Q - T_Qb)^a |1>   = sqrt(2/N_c) delta_ac     -> Q_eff(18), Q_eff(81) = (2+r+1/r) Delta/sqrt(2 N_c)
<8,b| (T_Q - T_Qb)^a |8,c> = d_abc                    -> Q_eff(88) = (2+r+1/r) D/2 + (1/r-r) T/2
<8,b| (T_Q + T_Qb)^a |8,c> = -i f_abc                 (the octet charge)
```

For equal masses Q_eff = 2(T_Q - T_Qb) and Qh = (T_Q - T_Qb)/m, the task's
dipole `(T_Q - T_Qb)[q (v.k) - v (q.k)]/(m (v.k)^2)`.

The mass factors F of `ONIA_PW_SOFT_POLE` are the coefficients of the colour
structures in Q_eff: F = MSUM/sqrt(2 N_c) for Delta (labels 18, 81), MSUM/2
for D (88, kind 1) and (1/r - r)/2 for T (88, kind 2), where
MSUM = 2 + r + 1/r = M^2/(m_Q m_Qb).

### 2.4 Check: today's single-P-wave formula

Differentiating Gamma once in q reproduces `ONIA_PW_SOFT_POLE`'s cross
vectors exactly.

- **Massless k.** `d_q ln(m_a^2/(2 p_a.p_k)) = -s_a (eps.p_k)/(m_a v.p_k)`,
  with s_a = +1 (Q) and -1 (Qb). Summed over the pair, this gives
  `2 Re <B| -T_k.Q_eff |VS^mu> p_k,mu/(K.p_k)`, which is the code's
  `k.VEC(k)/(P.k)` with `VEC^mu = -2 Re <P|T_k.Q_eff|S'^mu>`.
- **Massive k.** `d_q W(w_ak) = s_a W'(w) (eps.p_k)/(m_a m_k)`. This is the
  massless form times w W'(w) = w^2/s^2 - w ln(w+s)/s^3. The code's factor
  `m_k^2 P^2/(2 v^3 (P.k)^2) [2v/(1-v^2) - ln((1+v)/(1-v))]` is the same
  function (v = s/w).

The q <-> eps relation, the Q_eff normalisation and the sign of the kernel are
thus those of the validated single-P-wave poles (`g g > etac(1|1P18)`:
-2 C_A; `u u~ > chic0 g`, `g u > chic0 u`: poles checked). Term 3 is the
second derivative of the same Gamma.

The self term and the LDME counterterm of `ONIA_PW_SOFT_POLE` have no
counterpart in this derivation (sect. 2.2). They cancel identically for equal
masses (sect. 7, note 1).

## 3. Derivation for two P-wave states

Let A(q1, q2) be the constituent amplitude with all spin and colour
projectors applied, and Gamma(q1, q2) the pole operator with the
constituents as legs. The projected virtual is the mixed derivative
d1 d2 = (eps1.d_q1)(eps2.d_q2), combined with the CG coefficients of each
state:

```text
d1 d2 (Gamma A) = Gamma d1 d2 A                              term 1
                + (d1 Gamma) d2 A + (d2 Gamma) d1 A          term 2
                + (d1 d2 Gamma) A                            term 3
poles = 2 Re <B | d1 d2 (Gamma A)>,   B = d1 d2 A |_{q=0}.
```

### 3.1 Term 1: monopole x monopole

Gamma at q = 0 on B is the CDT operator with the bound states as particles
(singlet: colourless; octet: massive adjoint, charge T_Q + T_Qb). This is
today's loop over `ONIA_NLINKS` and `ONIA_LEG_GAMMA` on `BPROJ`. The double
pole comes from term 1 only: the 1/eps^2 coefficients do not depend on q.

### 3.2 Term 2: dipole of one state x monopoles of the rest

d1 Gamma collects the inter-leg terms with one constituent of pair 1:
- the colour-charged partons and S-wave octets k (massless or massive);
- **the monopole of pair 2**, if pair 2 is an octet. At q2 = 0,
  sum_{b in 2} T_b W(w_ab) = (T_Q2 + T_Qb2) W(w_{a,v2}): a massive adjoint
  leg of momentum K2 and mass M2.

It multiplies d2 A, the amplitude with pair 1 at q1 = 0 in the S-wave states
S1' of `pwave_aux_states(P1)` (spin S_z1 = J_z1 - L_z1) and **pair 2 still
P-wave** (differentiated, colour C2 unchanged). Its form is today's term with
the replacement `VS -> VS1`.

The dipole of pair 1 against its own monopole vanishes (sect. 2.2; also
`<v.[eps(v.k) - v(eps.k)]/(v.k)^3> ∝ v.eps = 0`).

### 3.3 Term 3: dipole x dipole

The only terms of Gamma that depend on both q1 and q2 are the exchanges
between a in pair 1 and b in pair 2. With p_a = m_a v1 + s_a q1 and
p_b = m_b v2 + s_b q2:

```text
w_ab = w + s_a (v2.q1)/m_a + s_b (v1.q2)/m_b + s_a s_b (q1.q2)/(m_a m_b) + O(q1^2, q2^2)

d1 d2 W_c(w_ab) = s_a s_b/(m_a m_b) [ W_c'(w) eps1.eps2 + W_c''(w) (v2.eps1)(v1.eps2) ]

d1 d2 Gamma = - Qh_1.Qh_2 [ W_c'(w) eps1.eps2 + W_c''(w) (v2.eps1)(v1.eps2) ]
```

The 1/|p_a| and 1/|p_b| of w_ab are O(q^2) and drop out.

**Relation to HKW.** HKW's integrand (eq. (7), second form) is exactly the
product of the two dipole currents, `j1(l).j2(l)/l^2` with
`j_i = [q_i (v_i.l) - v_i (q_i.l)]/(v_i.l)^2`. Their eq. (8) is the mixed
q-derivative of the monopole soft integral:

```text
f1(w) = [ln(w+s) - w s]/(2 s^3)            = -W'(w)/2
f2(w) = [(w^2+2) s - 3 w ln(w+s)]/(2 s^5)  = -W''(w)/2,          s = sqrt(w^2-1).
```

The script checks this symbolically and numerically. Hence

```text
d1 d2 Gamma = 2 Qh_1.Qh_2 [ f1(w) eps1.eps2 + f2(w) (v2.eps1)(v1.eps2) ]       (real part)
PDD         = 4 Re < B | Qh_1.Qh_2 [ f1 eps1.eps2 + f2 (v2.eps1)(v1.eps2) ] | A(q=0) >
```

The amplitude |A(q=0)> carries both pairs in their S-wave states S1', S2'
with the spin and CG factors of each P-wave state.

**Sign convention of HKW.** HKW's eq. (8) and their sigma^div, Gamma^div
results hold with D = 4 - 2 eps_IR, the same eps for UV and IR, as in MadLoop.
Their text says "eps_IR = D/2 - 2", which looks like a misprint, for three
reasons:
1. With the l^0 integral done by residues (`kernel_check.py` docstring),
   `-i g^2 Int d^Dl/(2 pi)^D N/(l^2 (v1.l)(v2.l))` is
   `-(alpha_s/2 pi) <N>(1/eps_UV - 1/eps_IR)` with eps = (4-D)/2. The monopole
   is then `-(alpha_s/2 pi) W`, and the dipole part is
   `(alpha_s/(pi m1 m2))(f1 q1.q2 + f2 ...)`, exactly HKW's eq. (8).
2. Their real-emission poles (sigma_1, sigma_2, Gamma_1, Gamma_2) are
   (negative) x (positive SDC)/eps_IR. With D = 4 - 2 eps, a positive soft
   real emission integrates to -1/eps. `sigma3_check.py` reproduces sigma_1
   and sigma_2, signs included.
3. A scaleless integral is proportional to (1/eps_UV - 1/eps_IR) only if both
   are defined the same way.

The sign of term 3 in MadLoop does not rest on HKW's convention anyway: it
is fixed by the CDT monopole term (sect. 2.4).

**Kernel near w = 1.** f1(1) = -1/3 and f2(1) = 1/5. At w = 1 the angular
average of j.j is (2/3) eps.eps: this is the self term 2/(3 P^2) C_eff of
`ONIA_PW_SOFT_POLE`, with the same normalisation. The closed forms lose about
1/t and 1/t^2 relative digits, t = w^2 - 1. Below t = 0.1 use the series
(exact; 2e-13 from the closed forms at the switch):

```text
f1 = -sum_{k>=0} (-t)^k a_k/(2k+3),     a_0 = 1,  a_k = a_{k-1} (2k-1)/(2k)   (a_k = binom(2k,k)/4^k)
f2 = df1/dw = 2 w sum_{k>=1} k (-1)^(k+1) a_k t^(k-1)/(2k+3)
     (18 terms: truncation below 1e-19 at t = 0.1)
```

**Imaginary part.** For two outgoing (or two incoming) pairs, W_c = W -
i pi w/s, so

```text
f1 -> f1 - i pi/(2 s^3),     f2 -> f2 + 3 i pi w/(2 s^5)
4 Re[f1_c Z_G + f2_c Z_V] = 4 [f1 Re Z_G + f2 Re Z_V] + 2 pi [Im Z_G/s^3 - 3 w Im Z_V/s^5]
```

with Z_G, Z_V the complex sums of sect. 4.3. With real couplings and no
widths, Z_G and Z_V are real for any 2 -> 2 process: after the polarisation
sums the interference is a real scalar of three independent momenta, and B
and |A(q=0)> carry the same projector types. (Added 2026-12-09: widths or
complex-mass couplings give the Born absorptive phases, which this argument
does not cover; for `e+ e- > chic0 hc` Im Z_G stays zero, at 1e-14 of |Z_G|,
even with the Z and its width, by C parity: both pairs come from the same
current. See note 2 of sect. 7.) `sigma3_check.py` finds Im Z = 0 exactly for
`e+e- > chic0 hc`. The iπ terms therefore drop for both specialisations
below. Keep them (with this
sign, for amplitudes with Feynman's +i0) for 2 -> 3 processes, and check them
there against MadLoop's computed poles.

## 4. Formulas for `ONIA_IR_POLES` (Fortran)

Notation:
- FAC = `FACT/ONIA_IDEN`;
- the O, T, I, J loops are those of `ONIA_IR_POLES`;
- the P-wave states are 1 and 2 (`info['ipwaves']`, dual components 1 and
  2), with constituent legs Q1i, Q2i, physical momenta K_i (`P_PHYS` of
  `ONIA_MAPPING(Q1i)`), M_i = m_Q + m_Qb and r_i = m_Q/m_Qb;
- `EPS_i(0:3, ILZ)` are the directions of state i, and PR(T,H,ILZ1,ILZ2) is
  the product over all bound states of PROJ x CG, as a Leibniz dual with
  components (0: value, 1: d1, 2: d2, 3: d1 d2). A(I,H; ILZ1,ILZ2) is the dual
  Born amplitude.

### 4.1 Amplitude objects (`ONIA_PREPARE`)

```text
BPROJ(I,O,T)    = sum_{H in O} sum_{ILZ1,ILZ2} [PR A]_3                      (d1 d2, as Phase 1)
VS1(I,MU,O,T)   = sum_{H in O} sum_{ILZ1,ILZ2} EPS_1(MU,ILZ1) [PR A]_2       (pair 1 S wave, pair 2 d2)
VS2(I,NU,O,T)   = sum_{H in O} sum_{ILZ1,ILZ2} EPS_2(NU,ILZ2) [PR A]_1       (pair 2 S wave, pair 1 d1)
GVSS(I,O,T)     = sum_{H in O} sum_{ILZ1,ILZ2} (EPS_1(ILZ1).EPS_2(ILZ2)) [PR A]_0
VVSS(I,O,T)     = sum_{H in O} sum_{ILZ1,ILZ2} (V2.EPS_1(ILZ1)) (V1.EPS_2(ILZ2)) [PR A]_0
with [PR A]_0 = PR_0 A_0,  [PR A]_1 = PR_0 A_1 + PR_1 A_0,  [PR A]_2 = PR_0 A_2 + PR_2 A_0,
     [PR A]_3 = PR_0 A_3 + PR_1 A_2 + PR_2 A_1 + PR_3 A_0,   V_i = K_i/M_i,
```

Here `.` is the Minkowski product without conjugation (EPS_i are already the
outgoing eps^*). The J_z selection (`ONIA_SELECT_JZ`) zeroes all five objects
for the unselected T, as today. `A_0` does not depend on the direction: one
evaluation per H suffices for GVSS and VVSS. All five come from the same dual
Born evaluations as BPROJ; VS1 and VS2 are today's VS with the other state's
derivative component.

### 4.2 Term 2

For each P-wave state i (with j the other one), run today's
`ONIA_PW_SOFT_POLE` with:
- VS -> VS_i;
- the soft-current colour data of state i (`pwave_soft_current` for state i)
  with the colour state of pair j unchanged. The S' bases change pair i only:
  `PWS_X`, `PWS_CS`, `PWS_CNORM` per state i;
- the charged legs k: the coloured partons and S-wave octets as today, plus
  pair j if it is an octet. This is already what the `charged` loop of
  `pwave_soft_current` builds when only `o is pw` is skipped: kind 1, mass
  M_j, momentum K_j, the massive branch of the cross vectors;
- MQ, MQB, R, MSUM, K, KTOT2, `ONIA_S`, `ONIA_J` of state i.

For equal masses the self-term and LDME-counterterm lines of the routine
cancel identically (`8 - 2 MSUM = 0`). Keeping them, or dropping both, gives
the same result.

### 4.3 Term 3

Generator data, for each pair of S-wave states (S1', k1) of
`pwave_aux_states(P1)` and (S2', k2) of `pwave_aux_states(P2)`, with kinds k
as in `pwave_soft_current` (Delta for 18/81; D and T for 88):

```text
PDD_X(I,J;S1'k1,S2'k2) = sum_colours conj(c_I^{P1 P2}) [Qeff_1^{(k1)}]^e [Qeff_2^{(k2)}]^e c_J^{S1' S2'}
```

These are Born amplitudes I (colours of the two P-wave states) and J (pairs 1
and 2 projected on S1', S2'), without mass factors. Each [Qeff^{(k)}]^e is
built as in `pwave_soft_current`:
- Delta (18): the S' octet index is renamed e;
- Delta (81): the P octet index is renamed e;
- D: d(e, n_q, c_new) with the S' index renamed c_new;
- T: -i f(n_q, e, c_new).

The index e is summed between the two states. Only the colour-allowed
combinations exist: for instance (S1'[8], S2'[1]) is forbidden in
`e+e- > P[1] P[1]`.

Runtime:

```text
w    = (K1.K2)/(M1 M2)                    (both outgoing: w >= 1)
t    = w^2 - 1,  s = sqrt(t)
f1   = t < 0.1 ? series : (ln(w+s) - w s)/(2 s^3)
f2   = t < 0.1 ? series : ((w^2+2) s - 3 w ln(w+s))/(2 s^5)
XDD(I,J) = sum_{S1'k1,S2'k2} sqrt(PWS_CNORM(S1') PWS_CNORM(S2')) F_1(k1) F_2(k2)/(M1 M2)
           * PDD_X(I,J;S1'k1,S2'k2)
Z_G  = FAC sum_{O,T} sum_{I,J} conj(BPROJ(I,O,T)) XDD(I,J) GVSS(J,O,T)
Z_V  = FAC sum_{O,T} sum_{I,J} conj(BPROJ(I,O,T)) XDD(I,J) VVSS(J,O,T)
PDD  = 4 [ f1 Re(Z_G) + f2 Re(Z_V) ]
     + 2 pi [ Im(Z_G)/s^3 - 3 w Im(Z_V)/s^5 ]          (0 for 2 -> 2; see sect. 3.3)
POLES(1) += PDD                                         (before the AO2PI factor)
```

F_i(k) are the factors of `ONIA_PW_SOFT_POLE` for state i: MSUM_i/sqrt(2 N_c)
(Delta), MSUM_i/2 (D) and (1/r_i - r_i)/2 (T). For equal masses only Delta
and D survive, and F/M = 4/(sqrt(6) 2m) = sqrt(2/N_c)/m (Delta) or 1/m (D).

The imaginary-part line is singular at w -> 1 (Coulomb exchange between the
two pairs). It is guarded by `IF (s > 0)`. (Added 2026-12-09: an assertion
`|Im Z| <= 1e-10 |Z|` would be wrong for 2 -> 3 processes with a Z or W and
for processes with widths; the code keeps the term.)

## 5. MS-bar NRQCD counterterm

In NRQCD the dipole-dipole exchange is the one-loop correction of the
eight-quark operators of HKW. Here these are the off-diagonal operators with
the pairs in S1'S2' on one side of the cut and in P1P2 on the other,
`<O[(S1'S2'),(P1P2)]>`. The soft integral is c (1/eps_UV - 1/eps_IR) = 0.
The QCD virtual (hard region) carries `-c/eps = (alpha_s/2 pi) PDD/eps`. MS-bar
renormalisation of the operator at the NRQCD scale mu_L removes
`c [1/eps_UV + ln(mu_R^2/mu_L^2)]`. The short-distance coefficient of
<O(P1P2)> at NLO thus receives

```text
CT = -PDD [ 1/eps + ln(mu_R^2/mu_L^2) ]     (units: alpha_s/(2 pi) (4 pi)^eps/Gamma(1-eps), as ANS(2:3))
```

that is, `CT(1/eps) = -PDD` and `CT(finite) = -PDD ln(mu_R^2/mu_L^2)`. It is in
the normalisation of the virtual itself (`FACT` with the P-wave LDMEs
<O(P1)><O(P2)> and 1/(2J_i+1)), so that V + CT has no dipole-dipole pole.

Scheme:
- MS-bar with (4 pi)^eps/Gamma(1-eps), equivalent at one loop to
  (4 pi e^-gamma_E)^eps;
- 4-dimensional external states and polarisation sums, with the kernel at
  D = 4 ('t Hooft-Veltman, MadLoop's 4-dimensional projectors). A
  D-dimensional angular average (`<n^i n^j> = delta^ij/(D-1)`) would change
  the finite part by O(eps)/eps terms;
- the integrated real dipole-dipole term and the LDME counterterms of the
  NLO layer must use the same convention.

With mu_L = mu_R the counterterm is the pure pole -PDD/eps.

`ONIA_NRQCD_CT` can return `(-PDD ln(mu_R^2/mu_L^2), -PDD)` in `AO2PI` units,
from the same `PDD` as `ONIA_IR_POLES`.

## 6. Specialisations

### 6.1 `e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]`

The states are 1 = chi_c0 (^3P_0^[1]; S' = ^3S_1^[8] with S_z1 = -L_z1, CG =
`<1 L_z1; 1 -L_z1|0 0>`) and 2 = h_c (^1P_1^[1]; S' = ^1S_0^[8], L_z2 = J_z2,
CG = 1). Equal masses m = m_c and M = 2 m_c.
- Term 1 = 0: no coloured leg, both states are colour singlets.
- Term 2 = 0: e+e- -> ^3S_1^[8] + ^1P_1^[1] and ^3P_0^[1] + ^1S_0^[8] are
  colour forbidden (8 x 1 contains no singlet), so VS1 = VS2 = 0 identically.
- **Term 3** only: `POLES(2) = 0`, `POLES(1) = AO2PI * PDD`, with

```text
PDD = 4 (2/(N_c m_c^2)) Re sum_{J_z2, hel(e+e-)} conj(B(J_z2)) sum_c
        [ f1(w) A^{cc}_{mu nu}(J_z2) g^{mu nu} + f2(w) A^{cc}_{mu nu}(J_z2) v2^mu v1^nu ]

B(J_z2)              = projected Born of chi_c0 h_c (colour singlets, normalised)
A^{cc'}_{mu nu}(J_z2) = sum_{L_z1} <1 L_z1; 1 -L_z1|0 0> eps1_mu(L_z1) eps2_nu(J_z2)
                        A(^3S_1^[8],c, S_z1 = -L_z1; ^1S_0^[8],c')      (both pairs at q = 0)
                     = (1/sqrt 3)(g_{mu rho} - K1_mu K1_rho/M^2) A^{cc',rho}(^3S_1[8] ^1S_0[8]) eps2_nu(J_z2)
w = K1.K2/(4 m_c^2) = (s - 8 m_c^2)/(8 m_c^2),    v_i = K_i/(2 m_c)
```

A^{cc',rho} is the amplitude with the spin polarisation of pair 1 stripped.
The CG tensor's overall phase cancels against the same tensor in B. The
colour factor is `<1,1|Qh_1.Qh_2|8c,8c'> = (2/(N_c m_c^2)) delta_cc'`: by
colour conservation A^{cc'} = delta_cc' A~/sqrt(8), and sum_c A^{cc} =
sqrt(8) A~, with A~ the amplitude of the normalised colour-singlet
combination of the two octets.

In code terms:
- CN = 6 for each state;
- F/M = sqrt(2/3)/m_c each (Delta);
- XDD = 6 (2/(3 m_c^2)) PDD_X(18,18) = (4/m_c^2) PDD_X;
- `PDD = 4 [f1 Re Z_G + f2 Re Z_V]`.

**Reference values** (`sigma3_check.py`, from the tree amplitudes written
there). They are the predicted 1/eps coefficient per Born,
`ANS(2)/(AO2PI ANS(1))`, independent of LDMEs, alpha and the scattering
angle:

| sqrt(s) [GeV] | m_c [GeV] | w | PDD/Born |
|---|---|---|---|
| 10.6 | 1.55 | 4.845994 | 0.7115756995772888 |
| 7.0 | 1.55 | 1.549428 | 0.7215546628699606 |
| 30.0 | 1.55 | 45.826223 | 0.6751965334555090 |
| 10.6 | 1.50 | 5.242222 | 0.7098953467184743 |

m_c = 1.55 GeV is `loop_sm_onia-c_mass`. The same numbers follow, to 1e-15,
from the starting point of the derivation itself: the CDT operator
`-sum_{a,b} T_a.T_b W(w_ab(q1,q2))` acting on the constituent colour indices
of the dual amplitude, d1 d2 component, projected on chi_c0 x h_c
(`virtual_direct_chic0_hc`). No Qh, F, colour matrix element or f1, f2 enters
that evaluation. Z_V = 0 here: VVSS needs the helicity-0 ^3S_1[8] in
gamma* -> ^3S_1 ^1S_0 (V P), which is forbidden. Only the f1 term survives,
and Im Z = 0.

### 6.2 `g g > chic0(1|3P01) chic0(1|3P01) [virt=QCD]`

Both states are ^3P_0^[1] (S' = ^3S_1^[8]), with equal masses and identical
states (`ONIA_IDEN = 2`). All three terms contribute:
- **Term 1.** The incoming gluons are the only coloured legs, and
  T_g1 = -T_g2 on a colourless final state, so <T_g1.T_g2> = -C_A |B|^2.
  This gives `POLES(2) = -2 C_A BORN2` and
  `POLES(1) = -2 C_A ln(mu_R^2/s) BORN2 - 2 gamma_g BORN2` (`ONIA_LEG_GAMMA`
  of the gluons).
- **Term 2.** For state 1, S1' = ^3S_1^[8] with pair 2 still ^3P_0^[1]
  differentiated: g g -> ^3S_1^[8] + ^3P_0^[1] is colour allowed (gg in an
  octet). The legs k are the two gluons (massless). Pair 2 is a singlet: it
  has no monopole.

  ```text
  PSOFT_1 = sum_{k = g1, g2} k.VEC1(k)/(K1.k),
  VEC1^mu(k) = -2 FAC (4/sqrt 6) sqrt(6) Re sum conj(BPROJ) PWS_X(k) VS1^mu
  ```

  (`PWS_X` with the Delta insertion of state 1). The self and LDME terms
  cancel. PSOFT_2 is the same with 1 <-> 2; the two are equal after the
  polarisation sum.
- **Term 3.** S1'S2' = ^3S_1^[8] ^3S_1^[8], colour allowed:

```text
PDD = 4 (2/(N_c m_c^2)) Re sum_{hel(g g)} conj(B) sum_c [ f1(w) g^{mu nu} + f2(w) v2^mu v1^nu ] A^{cc}_{mu nu}

A^{cc'}_{mu nu} = (1/3) (g - K1 K1/M^2)_{mu rho} (g - K2 K2/M^2)_{nu sigma}
                  A^{cc', rho sigma}(^3S_1[8] ^3S_1[8])                    (both pairs at q = 0)
w = K1.K2/M^2 = (s - 2 M^2)/(2 M^2),   M = 2 m_c.
```

  In code terms CN = 6 per state and F/M = sqrt(2/3)/m_c (Delta), so
  XDD = (4/m_c^2) PDD_X as in 6.1. No reference value is computed here: the
  script has no gluon amplitudes.

## 7. Notes and open points

1. **Unequal masses (single and double P wave).** By sect. 2.2 the virtual
   has no own-pair term at first order in q, for any masses. Today's
   `ONIA_PW_SOFT_POLE` self term `-2/(3 P^2) C_eff GMN` and LDME term
   `-8/(m_Q m_Qb) c M(r)` sum to `(c GMN/(3 m_Q m_Qb)) (8 - 2 MSUM)`. That is
   zero for equal masses but -2 (sqrt r - 1/sqrt r)^2 c GMN/(3 m_Q m_Qb)
   otherwise.
   - The self term is the soft limit of the real emission, (2/3) Qh^2 with
     Qh = Q_eff/M. `kernel_check.py` (w = 1) and `sigma3_check.py` (sigma_1,
     sigma_2 against HKW) confirm this normalisation.
   - The NRQCD one-loop correction of the S-wave LDME has the same
     Qh^2 = (1/m_Q + 1/m_Qb)^2 (T_Q - T_Qb)^2/4 (plus T terms): the NRQCD
     gluon couples to the velocities q/m_Q and -q/m_Qb. It is not
     1/(m_Q m_Qb).
   - So the LDME counterterm of arXiv:2402.19221 sect. 4.3,
     4 alpha_s/(3 pi m_Q m_Qb), seems to hold for equal masses only.
   - The two terms of `ONIA_PW_SOFT_POLE` would then not cancel for
     unequal-mass P waves (B_c(1P)-like states), and the predicted poles
     would disagree with MadLoop's computed ones.

   Not tested here: worth one unequal-mass P-wave virtual before relying on
   it. Nothing changes for equal masses.
2. **Imaginary parts in term 2.** For a massive coloured leg k outgoing
   together with the P-wave state, d_q of -i pi w/s gives
   `w W_c' = w W' + i pi w/s^3`. The cross vector becomes
   `-2 FAC F sqrt(CN) [Re Z F_m - (pi w/s^3) Im Z]/(P.k)`. Resolved
   2026-12-09: the code keeps Im Z (ONIA_PW_SOFT_POLE, ONIA_PW2_SOFT_TERM,
   the loop-induced kappa). It matters for 2 -> 3 processes with the Z and a
   massive outgoing coloured partner: e+ e- > chic0(1|3P01) Jpsi(1|3P18) g
   (8.7e-5 of the pole without it, 3e-9 with it) and e+ e- > chic0(1|3P01)
   c c~ (2.9e-4; 3e-12). Im Z has a naive-T-odd part (an epsilon tensor:
   vector-axial couplings) and a P-even part from widths (7.3e-6 of
   Born x alpha_s/(2 pi) for the latter process at 20 GeV, zero with WZ = 0).
   The real emission does not cancel it; the NRQCD counterterm of sect. 5
   now subtracts it too, -(PDD + PIPI)[1/eps + ln(mu_R^2/mu_L^2)]
   (docs/onia_loop.md, "The i pi part of the P -> S terms"). Exact zero
   remains for massless k (the i pi of ln(-s_jk) is q-independent).
3. **The four HKW interferences** (their `g g -> P[8] P[8] + g` discussion)
   correspond here to the colour combinations (S1',S2') in
   {(1,8),(8,8)} x {(1,8),(8,8)} of two octet P waves. All of them are
   included through the sum over `pwave_aux_states` in sect. 4.3.

## 8. Comparison with HKW eq. (5)

HKW's process B is `e+e- -> cc~(^3P_J1^[8]) + cc~(^3P_J2^[1]) + g`, with J1
summed by spin symmetry per <O(^3P_0^[8])>. Its soft poles are:
- sigma_1 = (gluon from the ^3P_J2[1] pair)^2;
- 9 sigma_2 = (gluon from the ^3P_J1[8] pair)^2;
- sigma_3 = their interference, `Re[M(^3S_1[1], P2) M(P1, ^3S_1[8])^*]`,
  with the angular kernel `<j1.j2^*> = -2[f1 eps1.eps2^* +
  f2 (v2.eps1)(v1.eps2^*)]`.

At the two-body point w = 1/(2 r^2) - 1, with r = 2 m_c/sqrt(s),
sqrt(w^2-1) = S/(2 r^2) with S = sqrt(1-4r^2), and ln(w+sqrt(w^2-1)) = 2T
with T = artanh S. This is the S, T structure of their result.

`sigma3_check.py` computes the tree amplitudes e+e- -> gamma* -> (cc~)(cc~):
- 8 diagrams, the direct and crossed colour structures with the Fermi sign;
- the projectors of arXiv:2402.19221 and the BBL normalisation;
- current conservation to 1e-15.

It finds, at four (sqrt(s), m_c) points from r = 0.15 to 0.43:

| quantity | result |
|---|---|
| SDC ^3P_J1[8] + ^3S_1[8] (HKW's sigma_1 factor) | = HKW, ratio 1.000000000000 |
| SDC ^3S_1[1] + ^3P_0[1], ^3P_2[1] (sigma_2 factor) | = HKW, ratio 1.000000000000 |
| SDC ^3S_1[1] + ^3P_1[1] | = r^2 x HKW, exactly |
| sigma_1, 9 sigma_2 (self terms, w = 1 kernel), all J2 | = HKW, ratio 1.000000000000 |
| sigma_3(J2 = 0, 2) (f1, f2 at w != 1) | = 4 x HKW, exactly, at every r |
| sigma_3(J2 = 1) | = 4 x HKW with HKW's T polynomial divided by r^2 |
| brute-force `<\|J_a + J_b\|^2>` over the gluon angles | = sigma_1 + 9 sigma_2 + sigma_3, ratio 1.0000000000000 |

The full r dependence of sigma_3 (J2 = 0, 2), polynomials in r times S and T,
is reproduced exactly. This confirms f1, f2, their relative normalisation and
the colour and spin structure of the dipole-dipole term in a physical
process. The self terms confirm the dipole normalisation Qh = Q_eff/M and the
colour factors.

We read the remaining differences as misprints in HKW eq. (5):
1. **sigma_2(J2 = 1)**: the prefactor should be 1/r^2, not 1/r^4. With it,
   chi_c0 : chi_c1 : chi_c2 ~ 1 : 0.17 : 0.24 at the B factories, the known
   pattern of e+e- -> J/psi chi_cJ. With 1/r^4, chi_c1 would exceed chi_c0.
2. **sigma_3(J2 = 1)**: the T polynomial should be
   `576 r^8 - 176 r^6 - 792 r^4 + 424 r^2 - 48`, HKW's divided by r^2. The fit
   in the script gives a_k = (43, -176, 28, 144) for S, as HKW, and
   b_k = (-48, 424, -792, -176, 576) for T.
3. **sigma_3 overall**: a factor 4 below what their own sigma_1 and sigma_2
   imply: 2^20 instead of 2^18, for all J2. The brute-force angular integral
   of the whole soft real emission equals sigma_1 + 9 sigma_2 + sigma_3 with
   this script's sigma_3. sigma_1 and 9 sigma_2 are HKW's to 12 digits. So
   the factor 4 is not in the dipole normalisation, the colour factors or the
   2 Re of this script. A relative phase between the two dipole terms could
   only reduce the cross term (cos phi), not multiply it by 4.

None of these affects HKW's conclusion (an uncancelled IR pole) or their
eq. (8), which the kernel check confirms as printed.
