# TIRust QP refusal of S-wave quarkonium (Coulomb, zero-Gram) lanes

`trace_gg_1S08_qp.bin`: the TIRust bridge calls (`tools/tirust_capture/shim.c`
format, kind-5 records with the exact ASCII binary128 inputs) of MadLoop's QP
evaluation (`CTModeRun=4`) of g g > etac(1|1S08) [virt=QCD] (loop_sm_onia-c_mass)
at one point, with the onia QP improvement of the onia_loop branch. Three lanes
are refused (n=3 rank 2, n=4 rank 3 twice): "TIRust QP (256 bits):
Unstable(ill-conditioned Gram matrix ...)", also with the origin shift set to
exactly zero; the same lanes succeed through evaluate_dp. Replay:

    python3 replay_mp.py trace_gg_1S08_qp.bin

TIRust pin 1c130a81 (vendor/tirust/Cargo.toml), HEPTools/tirust of this checkout.

# TIRust DP refusals with two S-wave bound states

`trace_ee_psi_etac_dp.bin`: TIRust DP calls (`CTModeRun=1`) of
e+ e- > Jpsi(1|3S11) etac(1|1S01) / z QED=2 [virt=QCD] at sqrt(s) = 10.58,
m_c = 1.5 (one point). 8 of 116 lanes are refused:
- boxes (n=4, rank 3) "singular Cayley matrix for [2, 3]" / "[0, 3]": a pinched
  bubble of two heavy-quark propagators carrying the bound-state momentum P,
  P^2 = 4 m^2 (a bubble at its threshold);
- pentagons (n=5, rank 3) "singular Gram matrix for [0, 1, 2]; unsupported
  reduction: direct engine: linearly dependent propagator sets raising
  different propagators" (two Coulomb relations, one per bound state) and
  "singular Cayley matrix for [0, 1, 2]".

    python3 replay_dp.py trace_ee_psi_etac_dp.bin

# TIRust refusals with two unequal-mass bound states (B_c pairs)

Reported by onia_fks (2026-12-04): the MadLoop virtual of p p > Bc+(1|1S01) Bc-(1|1S01)
is unstable with TIRust, so the FKS pole check fails (18 of 20 points). Reproduced
on onia_loop (a9e6079aba + uncommitted width fix, unrelated) on itphlies.

### Setup

- `import model loop_sm_onia-c_mass`;
  `generate g g > Bc+(1|1S01) Bc-(1|1S01) / t t~ QED=0 [virt=QCD]`; `output standalone`.
- param_card: MC = 1.49, MB = 4.6 (bound-state mass m_b + m_c = 6.09).
- MLReductionLib 9 (TIRust); MU_R = 350; sqrt(s) = 700.
- `point_gg_bcbc.txt`: the input of tools/onia_loop_check.py's driver (`ml_points_driver`):
  1 point, MU_R, then the physical momenta g g Bc+ Bc-.
  This is onia_fks's first check_poles point, with each B_c taken as the sum of its constituents.

### Result

- MadLoop return code 420 (unstable), accuracy 1.0, 46 s per point.
- 1/eps^2 = -5.20e-14, against the prediction -3.78e-14 (onia_fks: a ratio of 1.378).
- `trace_gg_bcbc_failed.bin`: the refused TIRust calls of that point (tools/tirust_capture/shim.c,
  TIRUST_TRACE_FAILED_ONLY=1, exact DP inputs and exact binary128 ASCII inputs for QP). In total
  the point makes 1626 DP calls (5 refused) and 1626 QP calls (34 refused), all with status 1 (UNSTABLE).

Replay against an installation (the replay scripts load HEPTools/tirust/lib/libmadloop_tirust.so):

    python3 replay_dp.py trace_gg_bcbc_failed.bin
    python3 replay_mp.py trace_gg_bcbc_failed.bin

### The refused families

Notation: line masses^2 (m_c^2 = 2.2201, m_b^2 = 21.16).

DP (5):
- **Two unequal-mass threshold relations in one loop.** Pentagons (n=5, rank 3) whose lines c, g, b, g, c hold the
  threshold bubbles of both B_c: two lines b and c whose momentum difference is P_Bc, P^2 = (m_b + m_c)^2.
  - "singular Cayley matrix for [2, 4]" / "[0, 3]";
  - "ill-conditioned Cayley matrix for [1, 3] / [0, 3]: relative determinant 3.0e-16".
- **A zero Gram determinant.** A hexagon (n=6, rank 4): "ill-conditioned Gram matrix for [0, 1, 3, 4]: estimate
  4.7e-48". Its shifts 0, g1, (-178.7, 0, 0, 350) and (171.26, 0, 0, 0) lie in the (E, z) plane. In the CM frame,
  p_c + p_cbar = (m_c/M)(g1 + g2), the c of one B_c plus the cbar of the other, so the lines are linearly dependent.

QP (34; MadLoop then flags the QP reduction as a floating point exception):
- "TIRust QP (256 bits): Unstable(ill-conditioned Gram matrix ...)": boxes (n=4, rank 4), pentagons and hexagons
  with the same exact zero Gram determinants. One example is the massless box with s t = P^2 Q^2 (the two-mass-easy
  box at its exceptional point). The DP path serves these boxes.
- "TIRust QP (512 bits): Unstable(Cayley matrix for [2, 4] singular to the inputs' rounding: relative determinant
  3e-31)": the unequal-mass threshold bubbles. In binary128 the invariant (q_i - q_j)^2 = (m_b + m_c)^2 holds only
  to the rounding of shifts of size sqrt(s), and (m_b + m_c)^2 has no exact representation in terms of the inputs
  m_b^2 and m_c^2.

### Controls

- Equal masses (MB = MC = 1.49, the same directions, bound-state mass 2.98): 0 refusals, return code 213,
  1/eps to 7e-7 and 1/eps^2 to 1e-14 of the prediction, 0.4 s. **The unequal masses are the trigger.**
- onia_fks (same pin, FKS check_poles, 20 points): the B_c output with m_b set to m_c passes 20/20 with poles to
  1e-14. With m_b = 4.6, 18/20 fail in g g and 19/20 in u u~, every one a QP lane refused. Equal-mass pairs
  from g g (Jpsi Jpsi, Upsilon Upsilon) pass 20/20.
- TIRust da7902b + bridge v16 (scratch build pw73, the planned pin bump): the same 39 refusals and identical numbers.
- e+ e- > Bc+(1|1S01) Bc-(1|1S01) / z t t~ QED=2 [virt=QCD] at 20 GeV: return code 420 at all 3 points,
  1/eps = -8/3 Born where 0 is predicted. The failure does not depend on the initial state.
- One unequal-mass bound state, S wave, on this pin: e+ e- > Bc+(1|1S01) b c~ / z t t~ QED=2 [virt=QCD] on the current pin (6ba4b53), m_c 1.49, m_b 4.6, 20 GeV, 3 points: DP return code 213, accuracy ~1e-12, 1/eps = prediction to 1e-12; QP only (CTModeRun 4): the same finite parts and poles, no refusal.
- One unequal-mass bound state, P wave (e+ e- > Bc1L+(1|1P11) b c~, the B_c P-wave check of docs/benchmarkfolder
  sect. 5.2.1, 2026-11-24, on the 6ba4b53 pin's predecessor) was served: its 1/eps matched the prediction to
  3e-12. The refusals need both bound states: two threshold relations in one loop, and the zero Gram
  determinants of p_c + p_cbar taken across the two states.
