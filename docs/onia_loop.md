# One-loop virtuals of quarkonium processes in MadLoop

MadLoop computes the one-loop QCD virtual of processes with S-wave bound
states (quarkonia, leptonia) in the final state, colour singlets and octets of
any total angular momentum J, together with elementary particles. A process
may also have one or two P-wave bound states (see below), and the bound state may be
the decaying particle (see "Decays"). The bound states are those of the
tree-level implementation (arXiv:2510.26773, arXiv:2607.26739), projected the
same way.

## Usage

```text
import model loop_sm_onia-c_mass
generate g g > etac(1|1S01) [virt=QCD]
output standalone gg_etac
```

Multiparticle labels work as in MadLoop's ordinary processes: `generate p p >
Jpsi(1|3S11) Jpsi(1|3S11) / t t~ QED=0 [virt=QCD]` adds one process per initial
state that has diagrams (`g g`, `u u~`, `d d~` and `s s~`), each with its bound
states. A bare label (`Jpsi`, `etac`, `Bc+`) stands for all the Fock states of
the model: `generate g g > etac g QCD=3 [virt=QCD]` adds four processes
(`etac(1|1S01)`, `etac(1|1S08)`, `etac(1|3S18)`, `etac(1|1P18)`), each with
the rest of the line (`/`, `$`, orders, the bracket, `@N`). Each is its own
matrix element and its own `P` directory. As `etac(1|1P18)` is a P wave, these
four need two outputs (S waves and P waves, see "Supported" below): `output`
refuses the mix before it writes any `P` directory, so give the Fock states
explicitly, one output each. Decay
chains, interference lines and `check` take one combination of Fock states
only: give the Fock states explicitly there.

`loop_sm_onia` is `loop_sm` with the Fock states of `sm_onia`; it is written by
`tools/make_onia_model.py models/loop_sm models/loop_sm_onia`, which works for
other loop UFO models too. The constituents of a bound state must be massive:
`loop_sm_onia-c_mass` has massive charm, bottom and top (3-flavour scheme).
Their width must not reach the projected amplitudes: the constituents are on
shell, and loop propagators carry the real mass (outside the complex-mass
scheme). So the output sets to zero the width of the tree-level
propagators of every field that is also an external state, the constituents
included, in the processes with bound states (`zerowidth_external`, the
default, as tree-level outputs do for all processes). Toponium with the top's
`DECAY 6 1.4915` of the `loop_sm` restrict cards then gives the result of a zero
top width. In a `[virt=QCD]` or `[sqrvirt=QCD]` output that mixes it with
processes of elementary tops, those processes keep the width of the card, as
MadLoop's ordinary outputs do (loop-induced `[noborn=QCD]` outputs drop it in
every process, as tree-level outputs do).
With `set zerowidth_external False`, or in the complex-mass scheme, the
tree-level propagators keep the width: the infrared poles do not cancel
against `ONIA_IR_POLES`, and the result depends on the gauge of the external
gluons (boosts change it, rotations do not). `output` warns then, unless the
`Cards/param_card.dat` it writes already sets that width to zero, and the
width should be set to zero (`DECAY 6 0`). The option is read at each
`output`: two outputs of one generation each follow the setting of their own
time, tree-level outputs included. Charm and bottom have zero width in
`loop_sm_onia`.

Two bound states with constituents of unequal masses in one process with a
virtual (B_c pairs: `g g > Bc+(1|1S01) Bc-(1|1S01) [virt=QCD]`,
`e+ e- > Bc+ Bc-`) are served since the TIRust pin e4f03f1. Earlier pins refused
part of their loop integrals (a loop with the threshold relations of both
states, which for m1 != m2 hold only to the rounding of the inputs, and the
exactly dependent momenta of p_c + p_cbar taken across the two states), so the
virtual was unstable (return code 4xx, wrong poles) and `generate` warned. On
the pin, 43 points of g g, u u~ and e+ e- > Bc+ Bc- are stable in double
precision, with the poles of `ONIA_IR_POLES`
(`test_cmd.py`: `test_bc_pair_loop_standalone`). So is an unequal-mass bound
state with an equal-mass one: `c b~ > Bc+(1|1S01) Jpsi(1|3S11)` and
`c b~ > Bc+(1|1S01) etac(1|1S01)` (`/ t t~ QED=0 [virt=QCD]`), 40 points at 50
and 500 GeV, return code 213, no refused TIRust call. The reproducer of the
old refusals is `docs/benchmarkfolder/research/tirust_qp_repro`.

**Loops with a gluon across an electroweak boson.** If two quark lines exchange a W, Z,
photon or Higgs boson in the Born, a gluon can connect the two lines as well. These loops
are QCD corrections of that Born: without them the finite part is incomplete, and often the
single pole too (`u d~ > Jpsi(1|3S11) c s~`, P waves with a gluon). In processes with bound
states MadLoop keeps them, and `generate` prints their number. In all other processes it
discards them, as always, with the warning "Some loop diagrams ... are discarded because
they are not pure (QCD)-perturbation".

Two kinds of loops are left out with bound states too:
- *Photon loops with infrared poles of QED*, which `ONIA_IR_POLES` does not have. The poles
  cancel if the photon ends on a neutral S-wave state, as in `u u~ > Jpsi(1|3S18) g QED=2
  QCD=1`. They do not for an open quark, a B_c or a P-wave state, or if the two constituents
  of a state are on different quark lines (`z > Bc+ Bc-`). A second warning then names the
  process, and the virtual is incomplete: the poles and the finite part can be wrong. The
  warning is also printed when these loops vanish by colour (a singlet and no gluon in the
  Born, `b b~ > chic0(1|3P01) QED=2 QCD=0`).
- *Loops with a boson and no gluon*: the boson on one quark line, e.g. the penguin
  loops of `B*c+(1|3S11) > c s~ g`, or two bosons between two lines. They are electroweak
  corrections and need counterterms that the model does not have. Only the first warning is
  printed.

With the default orders only W exchange occurs: where a pure QCD Born exists, MadGraph
takes it and not the photon, Z or Higgs exchange. (`output` refuses a Born with both
parts.) There are no such loops if electroweak bosons connect no two quark lines, directly
or through a lepton line (as two photons do in `e+ e- > Jpsi(1|3S11) Upsilon(1|3S11)`).

*The width of the boson.* The loop propagators carry its real mass, while a timelike
tree-level propagator also has its width. The poles then may not cancel, above all near
the resonance. `output` warns if the width in the `param_card` is not zero. Set it to zero,
or near the resonance use the complex-mass scheme (`set complex_mass_scheme True` before the
generation). A spacelike propagator has no width, unless `zerowidth_tchannel` is False. In a
decay the W between two quark lines can be timelike too (`Jpsi(1|3S11) > s s~ g`).

*Two W or Z bosons in one loop*, when a photon, W or Z boson is radiated from the exchanged one.
In the unitary gauge the loop integrals can have rank 8, and TIRust serves rank 7. MadLoop then
stops ("No dp loop library can deal with this integral"), e.g. in `u s > Bc+(1|1S01) d b a` and
`s s~ > Jpsi(1|3S11) z g QED=3 QCD=1`. With a P-wave state, which adds a rank, all points
have return code 420 (`s s~ > chic1(1|3P11) z QED=3 QCD=0`). `output` warns. Use `set gauge
Feynman` before the generation.

The checks are in `docs/benchmarkfolder/research/gluon_across_w`.

The public MadLoop routines (`SLOOPMATRIX`, `SLOOPMATRIX_THRES`) take the
momenta of the physical process, with one momentum per bound state. The mass
of a bound state is `m1 + m2`, the sum of its constituent masses, as in
`pmass.inc`. `check_sa.f` and `tools/onia_loop_check.py` (deterministic
points, several reduction libraries, JSON output) drive the output. The LDMEs
are read from `Cards/onia_card.dat`.

`check_sa` also prints the poles that `ONIA_IR_POLES` predicts at the point,
relative to Born x alpha_s/(2 pi) (loop-induced: to the finite part), and an
"IR pole check PASSED" or "FAILED" line. The verdict compares them with
MadLoop's 1/eps and 1/eps^2 at `#OniaIRPoleCheckThreshold` (below). The
deviation is the summed difference of both poles, divided by
max(1, |predicted 1/eps| + |predicted 1/eps^2|). There is no verdict when
MadLoop does not compute the whole poles (`LoopPoleMode` 1 to 3, or COLLIER
at `LoopPoleMode` -1 without `COLLIERComputeUVpoles` or `COLLIERComputeIRpoles`). With `OniaNRQCDCounterterm`, the predicted
poles include the counterterm's (P-wave outputs). `result.dat` gets the keys `ONIA_PRED_1EPS`
and `ONIA_PRED_2EPS` (normalised as `1EPS` and `2EPS`), `ONIA_POLE_DEV`, and
`ONIA_POLE_CHECK` (1 passed, 0 failed, -1 not checked).
`parse_check_output` returns them as `onia_pred_1eps`, `onia_pred_2eps`,
`onia_pole_dev` and `onia_pole_check`.

The sum over the polarisations of a bound state can be restricted with
`ONIA_SELECT_JZ(K, NJZ, JZS)`: bound state K (in the order of the process)
then takes only the NJZ values `JZS(1:NJZ)` of J_z (NJZ = 0 restores the
sum). J_z is the helicity of the bound state in the frame of the momenta
given to `SLOOPMATRIX` (its polarisation vectors from `VXXXXX`). With
momenta in the partonic centre-of-mass frame, J_z = +-1 and 0 of a J = 1
state are its transverse and longitudinal polarisations in the helicity
frame. The Born, the virtual and the predicted poles are those of the
selected J_z. `tools/onia_loop_check.py` exposes it as `jz=(K, [J_z, ...])` of
`run_points` (driver option `--jz`).

**One helicity configuration.** `SLOOPMATRIXHEL(P, HEL, ANS)` and
`SLOOPMATRIXHEL_THRES(P, HEL, ANS, PREC_ASKED, PREC_FOUND, RET_CODE)` give
the result of one physical helicity configuration HEL, on the physical momenta.
This is what the MC over helicities of MadFKS uses.
- **Numbering.** A configuration is the helicity of each elementary leg and
  the J_z of each bound state. They are numbered as in MadGraph's helicity
  matrix of the physical process: a bound state takes J_z = -J..J, and the
  last leg varies fastest. This is the table of the tree-level output and of
  the FKS Born (`ONIA_PHYS_HEL` in `onia_loop_data.inc`).
- **What is computed.** The constituent helicities are summed over.
- **Normalisation.** As in MadLoop and the tree-level `SMATRIXHEL`, a
  configuration is not averaged over the initial helicities. ANS(0) is its
  Born and ANS(1:3) its virtual, and the configurations add up to
  `ONIA_HELAVG` (4 for two incoming partons) times the summed result.
- **Selections.** As in MadLoop, `SLOOPMATRIXHEL` leaves the configuration
  selected for later calls (`USERHEL` of the `USERCHOICE` common; -1 restores
  the sum). A J_z selection of the user is put back after each call.
- **Helicity filter.** `MadLoop5_resources/<prefix>HelFilter.dat` lists every
  physical configuration with multiplicity 1, for MadFKS (`BinothLHA.f`).
  Which J_z of a massive bound state vanish depends on the frame, so none is
  filtered. MadLoop's own helicity filter, which would read that file in the
  constituent numbering, stays off for bound states.
- **Tool.** `tools/onia_loop_check.py` drives it with `run_points_hel`.

Supported: `[virt=QCD]` with S-wave bound states in the final state, and at
most two P-wave bound states, the decays of bound states (below), and
loop-induced processes with S-wave bound states and at most two P-wave bound
states (`[sqrvirt=QCD]`, below). A P-wave output needs a TIRust installation with
raised propagator powers (`raised_powers` in its metadata; `install tirust
--update`), and must be output alone or with other P-wave processes: its
HELAS library is in dual numbers.

Two P-wave bound states (for example `e+ e- > chic0(1|3P01) hc(1|1P11)`) are
generated with both precisions. The quadruple-precision path takes the dual
numbers of `aloha/template_files/mp_dual2_variables.f` (both directions and
the mixed derivative; one-P-wave outputs keep `mp_dual_variables.f`) and the
`MP_` copies of the two-state routines of `onia_loop.f`. It costs about 60
times the double-precision time, nearly all of it in the binary128 loop
numerators. Their predicted poles are complete, the dipole-dipole term
included. Their virtual needs TIRust integrals with two dotted propagators
or a tripled one, at the thresholds of both pairs, and with a jet pentagons
of rank 7:
- **With the TIRust pin e4f03f1 and its bridge v16** (since 2026-12-08;
  MadGraph's own bridge, up to seven propagators and rank 7; e4f03f1
  contains TIRust PR #71, 654045f). It serves `e+ e- > chic0 hc`,
  `g g > chic0 chic0` and `u u~ > chic0 Jpsi(1|3P08)`: the three acceptance
  tests below pass on it. The bridge also serves the heptagons (N = 7) and
  rank-7 loops of the processes with a jet. MadLoop's `DETECT_TIRUST`
  (`Template/loop_material/StandAlone/SubProcesses/MadLoopCommons.inc`)
  asks the installed bridge which loops it serves (`TIRUST_SUPPORTS`; the
  MadLoop+TIRust interface session, 2026-12-08), instead of admitting
  N, rank <= 6 as before, so these loops go to TIRust: `u u~ > chic0
  chic0 g` at 20 GeV gives return code 213 at two points, with poles equal
  to `ONIA_IR_POLES` to 2e-8 (the values of the earlier check with
  `DETECT_TIRUST` widened by hand, to the last digit). An integral of the
  doubled lines beyond the bridge (rank 8 on a heptagon, say) is refused
  (`TIRUST_TENSOR_POWERS` asks `TIRUST_SUPPORTS_POWERS` first), and the
  point is reported unstable with the P-wave warning, not wrong. A loop
  the bridge does not serve goes to the next library of `MLReductionLib`,
  which lacks the doubled-line integrals of a P wave while the return code
  still names TIRust; outputs with bound states use `MLReductionLib` 9
  alone by default, where such a loop stops MadLoop ("No dp loop library
  can deal with this integral"). Keep it so for P waves.
- **With the earlier pin 6ba4b53** (2026-11-27 to 2026-12-08), whose bridge
  refused loops with more than six propagators or rank above 6, the three
  acceptance tests passed and the processes with a jet were not served. With
  the old pin 1c130a81 the virtual was reported unstable.
- **With the TIRust candidate da7902b and the bridge patch v16** (TIRust PR
  #71, merged into TIRust main as 654045f on 2026-11-28). It serves every
  integral of the processes below. The earlier candidate 4f1b06c (TIRust main) with the bridge patch v9
  serves `e+ e- > chic0 hc` and `g g > chic0 chic0`, the processes of the
  report's tables.

Checked for every colour assignment of the two states, on da7902b
(`docs/benchmarkfolder/benchmark.pdf`, section 5.2;
`research/two_pwave/FIXTURES.md`):
- **Two singlets.** `e+ e- > chic0 hc`, where the whole pole is the
  dipole-dipole term (see below; on da7902b through the acceptance test),
  and `g g > chic0 chic0`, where all its parts contribute. For the latter, up
  to 20 GeV, both poles are as predicted to 1e-8 in double precision, and to
  3e-14 in quadruple precision. At 200 GeV double precision loses the poles,
  and MadLoop's stability test (default threshold) rescues the points in
  quadruple precision. da7902b corrects rank-6 hexagons with two doubled
  lines. The results of 4f1b06c move by at most 3e-9, apart from the
  double-precision 1/eps at the forward point of 50 GeV (4e-5), where the
  pole is what is left of a large cancellation; the stability test's
  results stay within their estimates.
- **A singlet and an octet.** `u u~ > chic0(1|3P01) Jpsi(1|3P08)`. The 1/eps
  is as predicted to 3e-12 at 8 GeV in double precision, and to 4e-14 at
  20 GeV in quadruple precision.
- **Two octets.** `g g > Jpsi(1|3P28) Jpsi(1|3P18) g`, which needs the
  rank-7 pentagons. The 1/eps is as predicted to 4e-11 at 20 GeV in either
  loop direction; a pass takes about 8000 s.
- **Unequal flavours and J = 1.** `g g > chic1(1|3P11) chib0(1|3P01)`. Its
  Born equals the tree output's bit for bit when both have the same masses:
  the loop layer always takes M = m1 + m2, while the tree output takes the
  model's physical masses. The 1/eps is as predicted to 8e-13 at 20 GeV.

In double precision the poles lose digits at high energy and near the beam,
where they are what is left of a large cancellation. MadLoop's stability
test estimates the error there; where it was run, its estimates are of the
size of the true errors, and points beyond its threshold go to quadruple
precision. The
acceptance tests `test_two_pwave_loop_standalone`,
`test_two_pwave_gg_loop_standalone` and
`test_two_pwave_singlet_octet_loop_standalone` (`test_cmd.py`) check the
poles and finite parts of three of these processes. They take the TIRust of
`$TIRUST_LIB`, or the configured one, and are skipped without raised powers.

Such outputs are built with the medium code model on x86-64. The derivative
arrays of the P-wave layer (DWL, and with two P-wave states DWL2 and D2WL,
and the polynomials of the propagator derivatives, in double and quadruple
precision) are allocated at the first evaluation (module PW_DUAL of
polynomial.f), not static: g g > chic0 chic0 has 0.8 GB of static data
(MadLoop's own WL arrays) instead of 3.5 GB, which macOS arm64 could not
load. Their loop numerators reach rank R+2, and the
polynomial routines are written for that rank (`loop_onia.loop_rank_increase`).

The FKS modes `[QCD]` and `[real=QCD]` go to the fixed-order NLO of bound
states (FKS subtraction, `madgraph/fks/fks_onia.py`), with its own checks. In
a loop model (`import model loop_sm_onia-c_mass`), `[QCD]` takes the virtual
of this layer for Borns with S-wave bound states (`fks_onia.madloop_virtual`):
`generate p p > Jpsi(1|3S11) j [QCD]` is a complete NLO calculation. The FKS
output links `onia_loop.f` into its `V*` directories, and its run fills the
LDMEs of `COMMON/LDME` from the onia card for it (`ONIA_SET_LDME_COMMON`).
`BinothLHA.f` samples the helicities of the virtual with the weights of the
FKS Born and calls `SLOOPMATRIXHEL_THRES` (`NHelForMCoverHels` of
`FKS_params.dat`, default 4; -1 sums them explicitly). A Born that vanishes
identically gets no `V*` directory. Up to two P-wave bound states take this
layer's virtual too (`onia_fks` d960f8f2cd): their dual HELAS library is
renamed `LD<n>_` (`Source/DHELAS_LD<n>`) beside the FKS one; more P waves
keep the built-in or user virtual. The FKS output adds the NRQCD (LDME and
eight-quark) counterterms itself (`bsv_onia`), so `#OniaNRQCDCounterterm`
below must stay `.FALSE.` there.

**Options.** Four entries of an output's `Cards/MadLoopParams.dat` belong to
the onia layer (other outputs ignore them; MadLoop prints their values with
the others at its first call):

| Option | Default | Outputs | Effect |
|---|---|---|---|
| `#PWaveExtendedPrecision` | `.FALSE.` | one P-wave bound state, standalone output, TIRust with extended inputs | the double-precision passes in extended (80-bit) precision ("Extended precision" in How it works) |
| `#OniaNRQCDCounterterm` | `.FALSE.` | a P-wave bound state (virtual), two P-wave bound states (virtual or loop-induced); not FKS outputs | SLOOPMATRIX (and SLOOPMATRIX_THRES, SLOOPMATRIXHEL, ...) adds the MS-bar NRQCD counterterm `ONIA_NRQCD_CT`: for a virtual, of the poles that the real emission does not cancel, the i pi part of the P -> S terms ("The i pi part of the P -> S terms" in How it works) and the dipole-dipole exchange of two P-wave states; for a loop-induced process, of the whole infrared pole (the dipole-dipole exchange and the P -> S terms, of a colour-octet P-wave state for example) ("Two P-wave states" in How it works; "Infrared pole of two P waves" for loop-induced processes); `.FALSE.`: the plain QCD result |
| `#OniaNRQCDScale` | `-1.0d0` | the same | the NRQCD scale mu_L of that counterterm and of the one `check_sa` prints: in GeV if positive, -OniaNRQCDScale x MU_R if negative (-1: mu_L = MU_R); not zero (MadLoop stops) |
| `#OniaIRPoleCheckThreshold` | `1.0d-5` | every output with bound states | the threshold of `check_sa`'s IR pole check against `ONIA_IR_POLES` (see Usage); negative: no verdict |

The card's comments say the same; `banner.MadLoopParam` knows the four
entries. In a program, `ONIA_NRQCD_CT_INCLUDED()` and `ONIA_NRQCD_SCALE()` (P-wave
virtuals, two-P-wave loop-induced outputs) return the two NRQCD entries,
and `SLOOPMATRIX_NRQCD(P, MU_L, ANS)` adds
the counterterm at any MU_L whatever the card says.

Refused with an explanatory error:
- more than two P-wave bound states, and states with L >= 2;
- a bound state in the initial state other than a decaying one alone in
  the initial state (2 > N);
- a `[virt=QCD]` process whose tree-level amplitude the colour projection
  removes (its virtual would vanish): it is loop-induced, `[sqrvirt=QCD]`;
- `[virt=QED]`;
- massless constituents;
- the option `loop_color_flows`;
- a Born with more than one squared split order;
- polarised bound states (`{T}`, `{L}`, ...; `ONIA_SELECT_JZ` below selects
  their J_z instead).

## Loop-induced processes

A process whose lowest order is the one-loop amplitude, with S-wave bound
states and at most two P-wave bound states, produced or decaying (checked on
colour singlets; the projection is that of the virtual for octets too):

```text
import model loop_sm_onia-c_mass
generate Upsilon(1|3S11) > etac(1|1S01) a QED=1 / t t~ [sqrvirt=QCD]
output standalone ups_etac_a
```

ANS(1) of SLOOPMATRIX is then the one-loop amplitude squared |M|^2 (there is
no Born, ANS(0) = 0), averaged and summed as at tree level.

- **Projection.** MadLoop reduces the loop amplitudes of each constituent
  helicity configuration and, for an ordinary loop-induced process, squares
  them helicity by helicity. A spin projection mixes the constituent
  helicities, so with bound states the loop amplitudes AMPL(K,I) of every
  configuration h are first projected on each J_z combination T of the
  bound states (ONIA_LI_ADD: sum_h PROJ(T,h) AMPL(K,I,h), per signature of
  the other helicities), and squared after the sum over h (ONIA_LI_COPY, the
  colour matrix of the loop amplitudes, FACT). The colour projectors are in
  the loop colour basis, as in the virtual. The squares are those of the
  direct computation (`DIRECT_ME_COMPUTATION`; not the colour flows of
  MadEvent's loop-induced mode), in double and quadruple precision. The loop
  filter is off: it would evaluate the helicities one at a time.
- **P wave.** For each constituent helicity configuration and direction
  eps(L_z) of the relative momentum, the loop amplitudes are reduced twice
  (ONIA_LI_PW_PASS): their derivative (the dual loop numerators DWL, and the
  derivatives of the propagators, the integrals of a doubled line of
  ONIA_PW_DOUBLED with the polynomials WL eps, PW_LI_CREATE_LOOP_COEFS) and,
  on the first direction, their value (WL). The projected amplitudes are the
  mixed component of the dual product of the spin projector and the
  amplitudes, sum [PR0 L1 + PR1 L0] (ONIA_LI_ADD_PW), squared as for S
  waves. The doubled lines need TIRust with raised propagator powers.
- **Two P waves.** For each pair of directions IDIR = (L_z1, L_z2), four
  passes (ONIA_LI_PW_PASS): the mixed derivative L3 of the loop amplitudes
  (the loop numerators D2WL; a line doubled, with DWL2 eps1, DWL eps2 and
  WL eps1.eps2; a line tripled and two lines doubled, with WL eps1 eps2:
  the integral families of the two-P-wave virtual, ONIA_PW_DOUBLED), on one
  pair per L_z1 the derivative L1 along eps1 (DWL, a line doubled with WL
  eps1), on one pair per L_z2 the derivative L2 along eps2, and on one pair
  the value L0. PW2_LI_CREATE_LOOP_COEFS keeps the four components of each closed
  loop apart, and each pass builds its loop coefficients and polynomials
  from them. The projected amplitudes are sum [PR_0 L3 + PR_2 L1 + PR_1 L2 +
  PR_3 L0], with PR_c the components of the product of the two dual
  projectors (ONIA_LI_ADD_PW). Only the pairs and passes with a non-zero
  projector are computed (at most 9 + 3 + 3 + 1 reductions per helicity
  configuration).
- **One P wave through a W or Z boson.** A loop-induced process with one P-wave
  state is finite, with an exception: a colour-octet P wave whose two quark lines
  exchange a W or Z boson, as in `u u~ > Jpsi(1|3P18) QED=2 QCD=0 [sqrvirt=QCD]`. A
  soft gluon turns it into a colour-singlet S wave, which has a tree-level amplitude.
  ANS(1) is then the MS-bar subtracted |M|^2 at mu_R and ANS(2:3) its poles;
  `ONIA_IR_POLES` does not predict them, so the pole check of `check_sa` fails.
- **Infrared pole of two P waves.** With two P-wave bound states the
  loop-induced amplitude is not finite: a soft gluon between the two pairs
  couples to their colour dipoles (the dipole-dipole exchange of He, Kniehl
  and Wang, arXiv:1809.07993) and leaves the tree-level amplitude of the two
  pairs in S-wave colour octets (b b~[3S1(8)] > c c~[1S0(8)] a for chib0 >
  hc a), which NRQCD absorbs into the colour-octet contributions. Each
  projected amplitude is A = a1/eps + a0, and SLOOPMATRIX returns the plain
  one-loop result (by default; with the counterterm added with the option
  OniaNRQCDCounterterm of MadLoopParams.dat, see the two-P-wave virtual
  below): ANS(1) = |a0|^2, the MS-bar subtracted |M|^2 at the NRQCD
  scale mu_R, ANS(2) = 2 Re(a1 a0*) and ANS(3) = |a1|^2 (summed and
  averaged as |M|^2). At an NRQCD scale mu_L the subtracted |M|^2 is
  |a0 - a1 L|^2 = ANS(1) - L ANS(2) + L^2 ANS(3), L = ln(mu_R^2/mu_L^2).
  SLOOPMATRIX says so once (INFO) instead of the warning of non-vanishing
  poles. ONIA_IR_POLES predicts the pole, at the amplitude level: the
  soft-current terms of the two-P-wave virtual (ONIA_PW_SOFT_POLE) with the
  tree-level amplitudes of the constituent process in the place of the Born
  (its tree level with both pairs P waves vanishes), a1 = alpha_s/(2 pi)
  sum_N Y_N over:
  - the P -> S term of each state (ONIA_PW2_SOFT_TERM), its pair in an
    S-wave state and the other one still a P wave, linked to each coloured
    leg (the gluons and quarks, and the other state if it is an octet),
    Y_N = -F sqrt(n_C'/n_C) kappa(v.p_k) k.VS, with the complex kernel
    kappa = [W'(w) + i pi sigma/s^3]/(M m_k) for a massive k (sigma = 1
    when k and the state are both outgoing; "The i pi part of the P -> S
    terms"). a0 is a loop amplitude with absorptive parts, so the i pi
    part changes POLES(1:2) here even without parity violation. Checked
    with `a g > hc(1|1P11) etab(1|1P18) QED=1 / t t~ [sqrvirt=QCD]` (the
    hc linked to the outgoing 9.4 GeV octet leg; TIRust e4f03f1, seed-1
    points, code 213): the computed 1/eps agrees with the prediction to
    3.5e-14 at 14 GeV, 2.4e-11 and 9.1e-11 at 20 GeV, 8.1e-8 at 40 GeV
    (within the accuracy 4.3e-9 of that point), and 1/eps^2 to 1.1e-13 to
    7.8e-9; without the i pi part they would miss by 1.22, 1.18, 8.5e-3
    and 0.18, and the opposite sign is excluded. About 600 s per point, so
    not an acceptance test;
  - the dipole-dipole exchange (ONIA_PW2_DIPOLE_DIPOLE), both pairs in
    S-wave states, Y_N = CN_N [2 f1 G_N + 2 f2 V_N - i pi sigma (G_N/s^3 -
    3 w V_N/s^5)], G_N (V_N) contracted with eps1.eps2 ((v2.eps1)(v1.eps2));
  with the S-wave states of `pwave_aux_states`: P[1] -> S[8], and for a
  colour-octet P-wave state P[8] -> S[1] and S[8] (d and f structures). It
  returns POLES(1) = 2 Re <a0|a1> (a0 of the last evaluation, at the same
  point) and POLES(2) = |a1|^2, summed and averaged. The tree-level
  amplitudes (and their derivatives along eps1 and eps2) are those of the
  process with the same legs and coupling orders
  (`loop_onia.li_tree_matrix_element`, ONIA_LI_TREE_AMPS; their routines and
  couplings join the output's), their colour data those of
  `loop_onia.pwave_poles_li` (onia_loop_pwli.inc: the loop colour flows
  against the tree flows of each contribution, and the contributions
  against each other; the octet index of a P-wave state that becomes an
  S-wave singlet is that of the gluon, an adjoint delta). A process with a
  colour-octet P-wave state is loop-induced when its tree amplitudes vanish
  otherwise than by colour, e.g. chib0 > etac(1|1P18) g: a single gluon
  makes no 1P1 or 3P0 pair.
  `ONIA_NRQCD_CT(P_PHYS, MU_L, CT)` returns the MS-bar NRQCD counterterm at
  the NRQCD scale MU_L, as for the virtual but at the amplitude level and of
  the whole pole (the P -> S terms too, where the virtual's has only the
  dipole-dipole term): A_CT = -a1 [1/eps + L], L = ln(mu_R^2/mu_L^2), with
  the predicted a1, and CT the change of |M|^2 in the units of ANS(1:3)
  (three entries, the virtual's two), CT(1) = -L POLES(1) + L^2 POLES(2), CT(2) = -POLES(1), CT(3) =
  -POLES(2): ANS + CT = |a0 - a1 L|^2, without poles. It uses a0 of the last
  SLOOPMATRIX evaluation, at the same point. For chib0 > hc a the poles
  left are 1e-15 of |M|^2, and at mu_L = M the subtracted |M|^2 is the same
  to 1e-14 for mu_R = M/2 to 4 M at fixed alpha_s (the standalone MU_R does
  not run it), while the plain one changes by 24-49% (the ln mu_R of a0):
  ANS(1) is the subtracted |M|^2 at mu_L = mu_R, and the mu_L dependence that
  remains is that of the colour-octet contributions. `SLOOPMATRIX_NRQCD` and
  `SLOOPMATRIX_THRES_NRQCD`, or SLOOPMATRIX with OniaNRQCDCounterterm (see the
  two-P-wave virtual below), return ANS + CT directly.
- **Threshold.** After the colour projection a loop-induced amplitude has no
  Coulomb singularity at one loop (a gluon between the two constituents of
  a pair would be a second loop): single colour-stripped loop amplitudes do
  grow like 1/q at a relative momentum q, but their colour vanishes. The
  constituents at P/2 still make degenerate kinematics, which TIRust
  reduces.
- **Which processes.** At the default coupling orders MadGraph may keep
  tree-level diagrams that the colour projection removes: Upsilon > etac a
  with one gluon between the b and c lines (QCD=2), and a photon or Z
  exchange is a genuine tree-level amplitude (QED=3). `[virt=QCD]` of such a
  process is refused at output (its virtual vanishes), pointing to
  `[sqrvirt=QCD]` with coupling orders that leave out the other tree level
  (QED=1 here). Conversely `[sqrvirt=QCD]` of a process with a Born (g g >
  etac) squares a divergent one-loop amplitude: the output warns when
  tree-level diagrams keep their colour (`loop_onia.tree_colour_survives`;
  those of g g > Jpsi Upsilon do but vanish by C parity, two gluons on each
  quark line), and SLOOPMATRIX warns at run time when the poles of the
  result do not vanish (beyond 1e-6 of the finite part).
- **Checks** (`docs/benchmarkfolder/research/loop_induced`, TIRust pin
  6ba4b53):
  - Upsilon > etac a (the acceptance test): at rest and boosted, in the
    stability test, both loop directions and QP, |M|^2 agrees to 1e-14; its
    poles vanish (1e-15 of |M|^2); the physical helicity configurations of
    SLOOPMATRIXHEL add up to the summed result. With a relative momentum q
    of the constituents (ordinary integrals) TIRust and COLLIER agree to
    1e-9, and their q -> 0 limit (cubic in q^2, q = 0.03 to 0.3 GeV) is the
    threshold value to 4e-10 (TIRust) and 1.3e-9 (COLLIER).
  - g g > Jpsi Upsilon (QED=0, 1239 loop diagrams) against HELAC-Onia's
    loop-induced `pp_psiY_SPS` at 13 points, sqrt(s) = 12.6 GeV (threshold
    12.556) to 500 GeV: within MadLoop's accuracy estimate everywhere, e.g.
    -2.2e-9 at 12.6 GeV, 4e-12 at 20 GeV, 1e-9 at 50 GeV, 1e-12 and 5e-11 in
    QP at 200 GeV (where double precision is 6.6e-5 and 2.4e-4 off, within
    its estimate of 3-4e-4), 1e-10 at 500 GeV (QP rescue). HELAC-Onia's
    default gluon mass (mg2 = 1e-10 GeV^2) shifts one point by 1e-4: the
    comparison uses a massless gluon. Here |M|^2(q) of the relative momentum
    is continuous at q = 0 but not analytic (0.12 q ln(q/0.8 GeV) below
    5 MeV), so a fit in q^2 cannot check the threshold value.
  - chib0 > Jpsi a (QED=1, 62 loop diagrams; the acceptance test), chib1,2 >
    Jpsi a and Upsilon > chic0,2 a: at rest and boosted to 5e-14, both loop
    directions and QP to 3e-15 (chib0), no poles (below 2e-14 of |M|^2),
    the helicity configurations add up (9e-16). The projected 3PJ amplitudes agree with
    finite differences of the 3S1 amplitudes of Upsilon > Jpsi a (the same
    constituents with a relative momentum +-h, combined with the
    Clebsch-Gordan coefficients), colour-weighted, to 8e-9..7e-8 at
    h = 1e-4 GeV, and |M|^2 to 7e-10..8e-8 (`pw_fd.py`). The doubled lines
    are 44% of |M|^2 of chib0 > Jpsi a; the photon's Ward identity (3e-14
    DP, 3e-16 QP) and the frames hold without them too, so only the finite
    differences test them. |M|^2 goes to the threshold value linearly in the
    relative momentum (-0.155 q/GeV).
  - chib0 > hc a (two P waves; QED=1, 62 loop diagrams; the acceptance
    test): |M|^2 = 3.9407220493274e-09, 1/eps -0.188 and 1/eps^2 0.0248 of
    it, at rest and boosted to 1.2e-14, both loop directions and QP to
    3e-14 (finite part and poles); the helicity configurations add up
    (2e-16). Its projected amplitudes, finite part and 1/eps part, agree
    with finite differences of the one-P-wave amplitudes of chib0 > etac a
    (in the relative momentum of the c c~ pair) to 1.7e-10 at h = 3e-5 GeV,
    and of Upsilon > hc a (that of the b b~ pair) to 2.5e-8 at 1e-4 GeV
    (`pw_fd.py`; at h = 1e-3 and 3e-4 GeV TIRust refuses some integrals of
    a doubled line of the one-P-wave outputs). chib2 > hc a (3P2):
    3.4912752481671e-09, rest and boosted to 7e-14, QP to 3e-14, finite
    differences to 1.8e-9 (c c~) and 5.5e-8 (b b~). The poles predicted by
    ONIA_IR_POLES equal the computed ones, 1/eps and 1/eps^2: to 6e-14 (DP)
    and 3e-15 (QP) for chib0 > hc a, to 3e-13 for chib2 > hc a, and for
    two produced pairs, g g > hc hb (QED=0, 1239 loop diagrams, sqrt(s) =
    20 GeV; 1/eps -0.035 and 1/eps^2 0.0040 of |M|^2, the i pi part of the
    kernel included), to 8e-15 in QP and 7e-11 in DP (its accuracy there).
    With colour-octet P-wave states (QED=0 / t t~; their tree amplitudes
    vanish to 1e-36..1e-41 of the one-loop |M|^2): chib0 > etac(1|1P18) g
    (6 contributions) to 2e-12 at rest in DP and 7e-13 in QP, hb >
    Jpsi(1|3P08) g to 2e-13 (DP) and 3e-15 (QP), Upsilon(1|3P08) >
    etac(1|1P18) g (two octets, 20 contributions) to 6e-12 (DP) and 8e-13
    (QP); boosted to 1e-10 in DP. The QP residues of 1e-13 are those of the
    double-precision prediction, whose contributions cancel (|a1| is 2e-3 of
    |a0| for the two octets).

## Decays

The decay of an S- or P-wave bound state, colour singlet or octet, alone in
the initial state, at one loop:

```text
import model loop_sm_onia-c_mass
generate etac(1|1S01) > a a [virt=QCD]
output standalone etac_aa
```

The tree level is that of the onia decays (`onia_decay`): the incoming
constituents with momentum P/2 each, their spin projector
`ONIA_PROJ_IN` (ubar(p1) Gamma' v(p2), an incoming polarisation; in
`onia_loop.f` `ONIA_LOOP_PROJ_IN`), for a P wave
the incoming polarisation vectors as directions of the relative momentum, and
the decay LDME `<O_H>` of `Block ldme_decay` of the onia card (for a colour
singlet 2 Nc |R(0)|^2/(4 pi) for an S wave, 2 Nc 3 |R'(0)|^2/(4 pi) for a P
wave, whatever J; a colour octet is normalised with 1/8 in place of 1/(2 Nc)).
The result is averaged over the 2J+1 states of the bound state (in `IDEN`;
the colour of an octet is in its LDME); a
configuration of `SLOOPMATRIXHEL` is its J_z. MadLoop's own legs are the
constituents, two incoming legs; the physical process has one incoming
particle. The momenta are on shell with the bound-state mass m1 + m2: set its
`onium_mass` in the onia card to m1 + m2 (2 m_c, or the hadron mass with m_c
= M/2).

- **Poles.** ONIA_IR_POLES takes the decaying state as incoming: a colour
  singlet has no colour links, an octet is a massive adjoint particle (its
  charge T_Q + T_Qbar, Gamma = C_A), and the P -> S term of a decaying P wave
  is that of the production with its momentum -P (all momenta outgoing). In
  the colour strings the octet index of an incoming pair is its antiquark
  (`loop_onia.octet_leg`).
- **Rest frame and QP.** A decay is right at rest and boosted, in double and
  quadruple precision. The QP point improvement puts the decaying state
  exactly on its mass shell m1+m2 (`MP_ONIA_DECAY_ON_SHELL`): it keeps its
  3-momentum, and the final momenta are rescaled to its mass. The
  constituents P/2 are then at threshold at the QP rounding, as in production;
  a sum of the final momenta misses it by the rounding of their DP inputs,
  and TIRust's QP pass then refuses the Coulomb boxes. Before 66554a1ba5 a
  P-wave state at rest decaying into three particles was wrong in double
  precision with the static derivative arrays (chic1 > u u~ g, chic0 > e+ e-
  a; diagnosed with TIRust, `references/tirust_traces/onium_decay`); the
  allocatable arrays give the boosted values at rest.
- **Almost at rest.** A P-wave bound state almost at rest (0 < |p| < 1e-6 E,
  e.g. the rounding of a boost to its rest frame, as in FKS) is put exactly
  at rest by the wrapper (`ONIA_PW_NEAR_REST`; also in ONIA_IR_POLES): all
  momenta are boosted by that tiny velocity. Near rest the helicity spinors
  of the constituents turn with the relative momentum like 1/|p|, and the
  P-wave derivative lost eps_mach E/|p| in cancellations (chi_c0 > g g: 15%
  at |p| = 1e-15 E). The J_z axis of such a state, its direction of flight,
  is the rounding of its momentum: at rest it is the z axis. This holds for
  produced P waves too.
- **Checks** (`test_quarkonium_decay_loop_standalone`):
  - The textbook corrections, at rest and boosted, with vanishing poles:
    eta_c > a a gives 1 - (20-pi^2)/3 alpha_s/pi, J/psi > e+ e- gives
    1 - 16/3 alpha_s/pi, chi_c0 > a a gives 1 + (pi^2/3 - 28/9) alpha_s/pi,
    and chi_c2 > a a gives 1 - 16/3 alpha_s/pi.
  - The colour octets 1S0[8] > g g and 3S1[8] > u u~: the virtuals of the
    productions g g > 1S0[8] and u u~ > 3S1[8] (time reversal, Petrelli et
    al.). Outside the test, 3P0[8] > g g and 3P2[8] > g g equal their
    productions too, to 1e-12, and each octet decay's Born equals the tree
    level.
  - The Born: the LO widths of eta_c > a a and chi_c0 > a a.
  - The poles of eta_c > g g, J/psi > g g g, chi_c0 > g g and
    chi_c1 > u u~ g against ONIA_IR_POLES; outside the test also
    1S0[8] > u u~ g, 3S1[8] > g g g and 3P1[8] > u u~ g.
- **He and Huang** (arXiv:2608.23439): H > l+ l- a for eta_c and chi_c0,1,2,
  with l = e and mu, at NLO (the virtual only).
  - Their LO tables are reproduced to every printed digit, with their
    photon cut taken as m12 < m_H - E_cut (with m12^2 < m_H^2 - 2 m_H E_cut,
    their text's E_gamma > E_cut, their 300 and 500 MeV entries are up to 7%
    off). The eta_c LO equals their eq. (14a).
  - Their NLO entries are reproduced within their rounding with one alpha_s
    per state (0.2347 for eta_c, 0.2230 for chi_c2), which is one-loop
    running from alpha_s(m_Z) = 0.118 with 4 flavours below m_b.
- **A P wave into a P wave** (two P-wave states, one decaying), e.g.
  `chib0(1|3P01) > chic0(1|3P01) g g / t t~`. The two-state layer takes the
  decaying state as for one P wave: its incoming polarisation vectors as the
  directions of its relative momentum, its P -> S term with momentum -P and
  m_Q, m_Qbar exchanged. In the dipole-dipole exchange its dipole charge
  changes sign (with m_Q, m_Qbar exchanged); the kernel takes the physical
  w = v1.v2 >= 1, and an incoming-outgoing pair has no i pi term. The colour
  data put its octet index on its antiquark, as in its soft current.
  - At leading order in v a P-wave pair does not couple to a single gluon or
    photon (parity and C; a Z or W does couple to 3P1 through its axial
    current, e+ e- > chic1(1|3P11) [virt=QCD]), so each quark line needs
    two vertices: a P > P
    decay needs two bosons in the final state. The 1 > 2 decays (chib0 >
    3P0[8] g, 3P0[8] > chic0 g, 3P0[8] > 3P0[8] a) vanish at tree level. A
    singlet into a singlet of another flavour needs final gluons with QCD
    exchange (two gluons between the quark lines close a loop; with QCD=0 a
    photon or Z gives an EW tree Born).
  - Same-constituent decays (chi_b(2P) > chi_b(1P) + X) have no phase space
    with every bound state at m1+m2.
  - Checks (`research/onium_decay/ppwave.py`, pin 6ba4b53, m_b 4.7, m_c 1.55,
    two points each, at rest and boosted; the Born equals the tree-level
    decay output to 3e-15 in every case):
    - `Upsilon(1|3P08) > Jpsi(1|3P08) a a` (in the acceptance test): the
      P -> S terms vanish for equal masses (only the T structure links the
      two octets), and the dipole-dipole term dominates the single pole
      (-0.971 of 0.974, -1.771 of -1.318 per Born). In quadruple precision
      the 1/eps coefficient equals ONIA_IR_POLES to 4e-14, in double
      precision to 1e-8 to 1.9e-7 per Born (its accuracy estimate 3e-8 to
      1.4e-7). The
      finite part agrees between QP and DP, rest and boosted, and the two
      loop directions within the estimate.
    - `Upsilon(1|3P08) > chic0(1|3P01) a g`: QP 1/eps equals ONIA_IR_POLES to
      1.3e-13 and 5e-14 per Born, with dipole-dipole terms of -5.29 and
      +13.03 out of -28.79 and -8.24; DP to 6.6e-10 to 2.7e-7.
    - `chib0(1|3P01) > chic0(1|3P01) g g`: the 1/eps coefficient equals
      ONIA_IR_POLES to 7.5e-10 and 3.6e-11 at rest (5e-9, 1.3e-9 boosted;
      relative), with a dipole-dipole term of
      -22.35 per Born out of 290.71 at the second point (a wrong sign would
      be off by 45) and a P -> S term of the decaying state of 8.4; 1/eps^2
      = -6; rest and boosted agree to 2.6e-9, the two loop directions to
      4e-9.

## Conventions

The output is MadLoop's: the UV-renormalised virtual
`2 Re(M_Born^* M_loop)`, as finite part and the coefficients of 1/eps and
1/eps^2, in the 't Hooft-Veltman scheme. The normalisation is
`alpha_s/(2 pi) (4 pi)^eps/Gamma(1-eps) (mu^2/mu_R^2)^eps`.

- **Projectors:** 4-dimensional external projectors on the constituent
  spinors. The gamma5 of a spin singlet is the 4-dimensional, anticommuting
  one.
- **Threshold:** the constituents are at zero relative velocity, and the
  integrals are their dimensionally regulated values at v = 0. The Coulomb
  singularity, a scaleless power divergence there, is absent: it belongs to
  the LDME.
- **Renormalisation:** heavy quarks are renormalised on shell (mass and wave
  function). alpha_s is MSbar with the light flavours, the heavy quarks
  decoupled (zero-momentum subtraction), as in `loop_sm`.

This is the normalisation of the onia FKS layer (`onia_fks`,
`BinothLHA_onia.f`). CDR results normalised to the D-dimensional Born, such
as those of Petrelli et al., hep-ph/9707223, agree with it.

## How it works

MadLoop computes the loop amplitudes of the constituent process,
`g g > c c~` for `g g > etac`, with the constituents of a bound state of
momentum K at `p_i = (m_i/(m1+m2)) K`. For equal masses that is exactly K/2,
so both constituents carry the same binary64 momentum.

**Colour.** The colour projectors (`delta_ij/sqrt(Nc)` and
`sqrt(2) T^a_ij`) multiply the colour strings of the Born, loop and UV
counterterm diagrams (`loop_color_amp.py`). MadLoop's colour factors between
loop and Born amplitudes are therefore those of the projected bases.

The onia layer's own colour data (the projected Born, the colour-linked
Borns and the soft currents of P-wave states) is written in the basis of
the Born colour flows, not between Born amplitudes. Each matrix has the
form `C_ab = sum_cd conj(l_c(a)) X_cd r_d(b)`, with `l` and `r` the sparse
amplitude-to-flow maps of the Born basis and of the basis on the right
(the Born basis, or that of an S-wave state of a soft current).
`onia_loop.f` computes the flows `J = l U` of the amplitudes and contracts
them with the flow matrices `X` (`ONIA_COLOUR_FLOWS`, `ONIA_SANDWICH`).
The data then grows with the square of the number of flows, not of Born
amplitudes. For `g g > Jpsi(1|3P28) Jpsi(1|3P18) g`, with 786 Born
amplitudes and 36 flows, that is a factor of about 480. The
colour links `<T_j.T_k>` are computed in the projected Born basis, with
the total charge `T_Q + T_Qbar` of a bound state on its octet index
(`loop_onia.flow_color_links`). A unit test checks them against the
insertion into the diagrams before the projection, as in MadFKS.

**Spin and J.** The spin projector is a weighted sum over the constituent
helicities h, `B(J_z) = sum_h PROJ(h,J_z) A(h)`, as at tree level. MadLoop
contracts each loop amplitude with the conjugate Born of the same helicity
configuration before the reduction. Because the projection is linear, the
projected interference is MadLoop's ordinary one with each Born amplitude
A(h) replaced by the effective Born

    W(h) = F sum_{J_z} conj(PROJ(h,J_z)) B(J_z),

where F is the colour and LDME normalisation (`onia_loop.f`). The reduction,
the helicity sum and the stability checks are unchanged. Which constituent
helicities contribute depends on the frame: constituents at rest have no
helicity axis of their own. For that reason MadLoop's learnt helicity filter
is switched off for bound states (`HelicityFilterLevel = 0`), and the
configurations without effective Born are skipped point by point.

**Reduction.** With `p_Q = p_Qbar` every Gram determinant of a loop with both
constituents vanishes. In the Coulomb-exchange loops the propagators are
linearly dependent, `2 D_g = D_Q + D_Qbar`. TIRust (backend 9) reduces these
integrals (huashengshao/TIRust#38) and is the only library of the default
chain for bound states (`MLReductionLib = 9`). The other libraries fail
there, and MadLoop's stability tests do not always notice: COLLIER alone, for
instance, gives -13.545 instead of -32/3 for `e+ e- > Jpsi(1|3S11)` and passes
them. The public `SLOOPMATRIX` of a bound-state output therefore reports the
result of any library other than TIRust as unstable (return code `4x0`, a
warning on the first such point). They remain selectable for cross-checks.
The guard applies when the bound states have coloured constituents
(`ONIA_THRESHOLD_LOOPS` in `onia_loop_data.inc`): no QCD loop holds both
constituents of a leptonium. (IREGI has a separate limitation there: at
leptonium scales, M = 20 MeV and below, it drops the loop and reports the
result stable; it is right at M = 2 GeV.)
When TIRust refuses an integral (with the old pin 1c130a81: two bound
states in one process, or its binary128 path, for instance at most points of `g g > Jpsi(1|3S11) g` at
sqrt(s) = 5 GeV with `CTModeRun = 4`), its contribution is missing and the
point is reported unstable (`H=4`, accuracy 1) in every mode. With
`CTModeRun = -1` MadLoop's stability tests do this: a refusal counts as a
floating-point exception of the reduction (`FPE_IN_DP/QP_REDUCTION`), so
MadLoop tries the next library or quadruple precision first. The forced
modes (`CTModeRun = 1` or 4) and the initialisation points run no test.
There the public `SLOOPMATRIX` reads the same flags and reports the point
unstable itself, with a warning on the first such point.

**Stability test.** MadLoop's default stability test reverses the loop
direction, which leaves the counterterm amplitudes unchanged. Bound-state
outputs therefore add a counterterm rounding estimate: the double-precision
accuracy is at least `epsilon sqrt(sum t^2) / |c0|`, over the terms t of the
counterterm interference (`ONIA_CTSQ` of `loop_matrix.f`). The terms t are
taken before the average over the initial spins and colours and the
identical-particle factor (IDEN), and c0 after it, so the estimate carries
the factor IDEN (256 for g g); the calibration below includes it. A point
beyond `MLStabThres` is rescued in quadruple precision, which computes the
counterterms in quadruple precision too. The estimate is conservative: in the
comparison below it exceeds the real error by 40 to 6e3.


The counterterm amplitudes can lose digits near a soft jet without trace:
- the R2 gluon self-energy terms of a heavy quark carry its mass squared;
- they multiply current contractions that vanish exactly;
- their rounding is then amplified by the soft gluon.

For `g g > Jpsi(1|3S11) g` with a 1.5 MeV gluon, the double-precision result
was off by 1.7e-4 with the physical b and t masses, and by 22% with
m_b = m_t = 1e4 GeV. MadLoop estimated the accuracy at 1e-9 in both cases.

**What it catches.** The counterterm estimate catches every such point. With
1e4 GeV b and t, the four soft points (sqrt(s) <= 3.15) are rescued in
quadruple precision, and every point and J/psi polarisation is right. With
physical masses only the 1.5 MeV point is rescued, and the other accuracies
stay near 1e-9.

**Contraction rounding.** With a tensor-integral library the reversed loop
direction recomputes only the integrals: both passes contract the same
double-precision loop coefficients. Where that contraction cancels strongly,
the rounding of the coefficients is amplified unseen. An example is a pentagon
with both constituents at P/2 and a soft gluon, nearly degenerate. Its tensor
integrals reach 2.5e8 and the contraction cancels by 5e4. In
`u u~ > etac(1|1S01) g` with a 1.5 MeV gluon the result is then 2.2e-9 off,
against an estimate of 4.3e-12. Bound-state outputs therefore also bound the
accuracy from below by `ONIA_TIRK epsilon max_pass sum_j |c_j I_j| / |c0|`:
- the sum runs over the loops of the finite part (`ONIA_TIRABS`, accumulated
  in `TIR_interface.f`);
- it is taken relative to the finite part of the same pass, before the
  bound-state normalisation (`ONIA_TIRREL`);
- `ONIA_TIRK = 300`;
- it is zero in an extended-precision pass.

The constant was calibrated against quadruple precision
(`docs/benchmarkfolder/research/estimate_gap`). At 550 points of 18 processes
the largest K any point needs is 236. The estimates of the S-wave processes
rise by a median factor 1 to 130, to 2e-8 at most, so no point is rescued
because of the term.

**What it does not catch:**
- the raised-power integrals of P waves;
- a loop invariant at a two-particle threshold that double precision cannot
  hit. In `g g > Jpsi(1|3S18) g` the gluon carrying the octet's momentum P
  has a charm loop at p^2 = M^2 = 4 m_c^2. At sqrt(s) = 203 GeV, P^2
  computed from the boosted momenta is 2e-13 below the threshold, and the
  square-root behaviour of the bubble there costs 4e-8 of the result, the
  same in both directions and in a rotation. Bound-state outputs therefore
  put such invariants on the threshold (below).

**Thresholds.** Before a double-precision TIRust call, bound-state outputs
put a loop invariant (q_i - q_j)^2 of two massive lines (real masses) exactly
on its threshold (m_i + m_j)^2 (4 m^2 for equal masses) when it lies within
16 eps sum_mu |d_mu| (|q_i^mu| + |q_j^mu|) of it, the rounding of its
momentum components (`TIRUST_SNAP_THRESHOLDS` in `TIRUST_interface.f`). The
constituents at P/2 make such thresholds exact. At the 203 GeV points of
`g g` and `u u~ > Jpsi(1|3S18) g` the error falls from 3e-8 to 5e-8 to below
1e-12, under MadLoop's estimate
(`docs/benchmarkfolder/research/estimate_gap`, `snap_check.py`). The
quadruple-precision pass has exact momenta and is unchanged.

**Rotations.** MadLoop's rotation of the point (`NRotations_DP = 1`, a
permutation of the axes) catches the contraction rounding and most of the
P-wave misses, at 1.4 to 2 times the time per point; it does not catch the
threshold bubble. It catches the worst soft point too, but not the transverse
J/psi alone
(`ONIA_SELECT_JZ`) there, which stays 33% off. It also costs one more
double-precision evaluation per point, about +50%. Bound-state outputs leave
it at MadLoop's default, 0.

**Precision rescue.** The quadruple-precision rescue improves the physical
momenta, each bound state on its mass shell, and splits the bound states
again (`MP_IMPROVE_PS_POINT_PRECISION` of `onia_loop.f`). With the TIRust
pins since 6ba4b53, TIRust's binary128 path reduces the threshold integrals, so a
point that fails the double-precision tests is rescued in quadruple
precision. With the old pin 1c130a81 it was reported unstable. The beams are
rebuilt from the final momenta: the one moving toward -z keeps its direction
exactly, and the other one takes the residue of the final momenta (a
transverse momentum at their double-precision rounding), as in MadLoop's
generic improvement. The dual-number HELAS of P-wave outputs
(`aloha_functions_dual.f`, `aloha_functions_mp_dual.f`, and the EP routines
derived from them) takes p0+p3 of a massless spinor moving backward from the
light-cone identity `pT^2/(|p0|-p3)`, as the loop HELAS of S-wave outputs
(`aloha_functions_loop.f`). Until 2026-12-09 it divided by sqrt(p0+p3), and
the residue went to the second beam: in P-wave outputs with e+ e- or q q~
beams this scaled the whole quadruple-precision (and EP) virtual by
pt^2/((p0+p3)(p0-p3)), from -0.9 % to order 1 (EP could return zero as
stable), unseen by the stability test (both passes share the momenta).
S-wave outputs, gluon beams and the double-precision passes were not
affected.

**Diagnostic.** `ONIA_SET_RELATIVE_MOMENTUM(Q)` gives the constituents the
relative momentum `+-q` in the rest frame of the pair (`--relmom` of
`tools/onia_loop_check.py`). The integrals are then ordinary ones, which any
library reduces for S waves. A P-wave output still needs TIRust for the
integrals of its doubled lines, and reports other libraries as unstable at
any q. The Coulomb singularity `C pi^2/v` appears in the finite
part (`C = C_F` for a singlet, `C_F - C_A/2` for an octet). Subtracted and
extrapolated to `v = 0`, it gives an independent check of the threshold
value (`relmom_check` of `tools/onia_loop_validate.py`). Use the mean of
`+q` and `-q`: along one direction the potential region leaves a term of
order `v^0`, odd in the direction of q, which survives at `q -> 0`.
The physical momenta should put the constituents on their mass shell, a
bound state of mass `2 sqrt(m^2 + q^2)` (equal masses): the
quadruple-precision improvement of the point puts them there, so it moves a
point given with the mass `2m` (MadLoop's usual rule for off-shell external
legs).

**P-wave bound states.** The amplitude of a P-wave state is the derivative
of the projected constituent amplitude in the relative momentum q of the
constituents, `p_Q = K/2 + q`, `p_Qbar = K/2 - q`, along the polarisation
vectors `eps(L_z)` of the orbital angular momentum. The spin projectors are
combined with the Clebsch-Gordan coefficients `<1 L_z; S S_z|J J_z>`, as at
tree level (`matrix_standalone_v4_onia_pwave.inc`).

MadLoop computes the constituent amplitudes in first-order dual numbers:
value and derivative along the current direction `eps(L_z)`, one direction
at a time. The pieces are:
- **HELAS library.** The double-precision routines of the output are the
  dual ones of the tree-level P-wave library, its loop vertex routines
  included. Their wavefunctions, amplitudes and loop momenta are shared
  through the module `PW_DUAL` of `polynomial.f`.
- **Loop polynomials.** The polynomial updates are the plain ones, applied to
  the value and the derivative: `WL' = U(WL, C0)` and
  `DWL' = U(DWL, C0) + U(WL, C1)`, for vertex coefficients `C0 + d C1`.
- **Propagators.** The derivative of the loop propagators,
  `-2 (S_i - l).dS_i / D_i^2`, gives integrals of rank R+1 with line i
  doubled. TIRust reduces them (`tirust_tensor_evaluate_powers`). Their
  numerators come from four extra polynomials per loop group.
- **Weights.** The interference with the projected Born uses the effective
  Born `W1` on the value and `W2(L_z)` on the derivative of each direction
  (`ONIA_PREPARE` of `onia_loop.f`).
- **Quadruple precision.** The QP path repeats all of this in `MP_Dual`
  numbers (`aloha/template_files/mp_dual_variables.f`; the external
  wavefunctions in `aloha_functions_mp_dual.f`, generated by
  `tools/make_mp_dual_aloha_functions.py`). The QP loop vertices are the
  dual ones of the output, the doubled lines are reduced by TIRust's
  binary128 path, and the effective Born and counterterm interference are
  `MP_ONIA_PREPARE` and `MP_ONIA_PW_CT`. A P-wave output always computes
  its QP integrand in QP.
- **Extended precision (optional).** With `#PWaveExtendedPrecision .TRUE.`
  in `Cards/MadLoopParams.dat` (off by default), the double-precision passes
  (`CTModeRun` -1, 1, 2) run in extended precision. That is the x87 80-bit
  format, or binary128 on hosts without it (kind
  `EPK = SELECTED_REAL_KIND(18)`). The PS point, the dual wavefunctions, the
  loop coefficients, the projections and the contractions are all computed in
  this format. The tensor integrals come from TIRust's double-precision entry,
  with shifts and invariants passed as binary64 hi + lo words
  (`tirust_tensor_evaluate_powers_ext`, unit powers included). The EP code is
  the QP code with its names (MP_ -> EP_) and kind changed, derived when the
  output is written (`madgraph/loop/onia_ep.py`). Only the dispatch and the
  TIRust routines are in the templates. The quadruple-precision rescue is
  unchanged. The code is written for one P-wave state with TIRust from an
  installation with `raised_power_extended_inputs` in its metadata (and
  quadruple precision and raised powers), in standalone virtual outputs
  only (`LoopProcessOptimizedExporterFortranSA`, not loop-induced; the FKS
  outputs of `[QCD]` on the onia_fks branch have no EP code). Other P-wave
  outputs, FKS ones included, print a warning and ignore the switch;
  non-P-wave outputs ignore it silently. At 1 TeV (u u~ > chic0 g, g g > chic0 g) the stability
  test then gains about three digits at about 5 times the double-precision
  time. This needs TIRust's check pass to shift extended inputs at their own
  precision (bridge v2); with the earlier bridge, whose shift is 2^-52, the
  gain is about one digit. Details in `research/pwave_stability/README.md`.
  On the pin e4f03f1, one P-wave bound state with a jet at high energy needs
  the switch: with it off, TIRust refuses most points (Status, below).

Status:
- At zero relative momentum, TIRust 48958d1 (part of huashengshao/TIRust PR #56,
  stacked on #47 and #55; these PRs are in the pin 6ba4b53) serves every
  integral of the 2 -> 1 processes, the Coulomb box with its gluon line
  doubled included. Earlier revisions refuse that box, and the point is then
  reported unstable. With 48958d1 the one-loop literature values are
  reproduced to 1e-12 or better (`research/pwave_fd/README.md`):
  - `a a > chic0/chic2` (Barbieri et al.);
  - `g g > chic0/chic2` (Petrelli et al.), and their octets with the
    corrected colour factor;
  - `a g > Jpsi(1|3P08)/(1|3P28)`;
  - `g g > etac(1|1P18)` (the `onia_fks` constant, P->S pole included).

  It also serves `u u~ > chic0 g` and `g u > chic0 u` (poles checked), but
  not the doubled-gluon pentagons of `g g > chic0 g`; TIRust 370b632 (in
  PR #56) serves those too (poles checked, finite part equal to QP).
- When TIRust refuses an integral with a doubled line, its contribution is
  missing: that evaluation is reported unstable (`H=4`) in every mode
  (`CTModeRun`), with a warning on the first such point. In the default mode
  the quadruple-precision rescue replaces it, and the point has the code 323 if
  TIRust serves all integrals there.
- The quadruple-precision path agrees with the double-precision one
  (1e-14 to 4e-13 away from threshold) and rescues points that fail the
  double-precision tests.
- At high energy double precision loses digits in TIRust's pentagons with a
  doubled line. On the pin 6ba4b53 with its bridge the estimates were
  those of 48958d1 and 370b632: at 1 TeV MadLoop's stability test sent 75%
  of the `u u~ > chic0 g` points and 40% of the `g g > chic0 g` points to
  quadruple precision. TIRust's relation tiers (PR #56), which the bridge v16
  enables for raised powers, brought every point below the threshold on
  da7902b with the bridge patch v16 (stability profiles in
  `docs/benchmarkfolder/benchmark.pdf`).
- **Known issue of the pin e4f03f1: S wave with a jet at high energy.** At
  1 TeV (pT > 50 GeV) TIRust refuses 5732 of 10000 points of `g g > etac g` and
  of `g g > Jpsi g` in double precision. The quadruple-precision rescue is
  refused too, so MadLoop reports these points unstable (code 420). No point
  is refused at 200 to 500 GeV; at 5 TeV nearly all are (`g u > etac u` and
  `u u~ > etac g` too). 6ba4b53 refused none at 1 TeV. There is no switch for S
  waves; the fix has to come from TIRust. Numbers:
  `docs/benchmarkfolder/data/raw/pin_e4f/swave_jet_energy/`.
- **Known issue of the pin e4f03f1: one P wave with a jet at high energy.** With
  `#PWaveExtendedPrecision .FALSE.`
  (the default), TIRust e4f03f1 refuses most of these points at 1 TeV, in
  double and in quadruple precision. These are dotted pentagons in DP, and
  unit-power triangles to pentagons in QP whose lines carry P/2 ("the
  denominator identity ... holds only to ..."). In the 2000-point profiles at
  1 TeV, 1154 `u u~ > chic0 g` points and 1212 `g g > chic0 g` points are
  unstable. da7902b refused none; on 6ba4b53 most of them went to the QP
  rescue, which e4f03f1 refuses too (21 of 24 points checked). At 20 GeV no
  point is refused. With the switch on, the 24 checked points at 1 TeV are
  all served, with the values of da7902b. Traces and profiles:
  `references/tirust_traces/pwave_jet_pin_e4f03f1/` (in the onia_loop
  workspace, outside the repository).
  The TIRust fix is scheduled; until then, switch it on for one P-wave state
  with a jet at high energy. FKS outputs (onia_fks branch, e.g.
  `p p > chic0(1|3P01) j [QCD]`) have no `#PWaveExtendedPrecision`
  (Extended precision, above), so their virtuals at high energy wait for
  that fix.
- `docs/benchmarkfolder/research/pwave_fd/` checks the derivative, doubled
  lines included, against finite differences at a relative momentum
  `q0 != 0`.

**IR poles.** `ONIA_IR_POLES` predicts the poles from the colour-linked
projected Borns (Catani-Dittmaier-Trocsanyi; arXiv:2402.19221, eqs.
(216)-(217)). An octet is a massive adjoint particle with the colour charge
`T_Q + T_Qbar`, and a singlet is colourless. A P-wave state adds the P->S
single pole of appendix B (`ONIA_PW_SOFT_POLE`, the formula of
`getpoles_onia` of the onia FKS layer): a soft gluon turns the P wave into
the S-wave states S' of colour C' (P[1] -> S[8]; P[8] -> S[1], S[8]),
whose amplitudes are the values of the Born amplitudes at q = 0 with the
spin projectors of S_z = J_z - L_z. Their colour is generated by
`loop_onia.pwave_soft_current`. The term is the sum of the cross vectors
`<P| T_k.Q_eff |S'>` of the coloured legs k. For equal masses,
`Q_eff = 2 (T_Q - T_Qbar)`, the derivative of the soft functions of the
heavy quarks in q.

The virtual has no self-like pole of the P-wave state, for any constituent
masses: the intra-pair terms of the IR operator are of order q^2 (eq. (B.2)
of the two-P-wave manuscript). The self term of the soft current and the
LDME counterterm of arXiv:2402.19221, appendix B, belong to the real
emission and the NRQCD renormalisation, and cancel each other there; with
the coefficient 8/(m_Q m_Qbar) of that appendix they cancel only for equal
masses. `ONIA_IR_POLES` included them until the B_c P-wave check of
`docs/benchmarkfolder` (sect. 5.2.1, `research/pwave_fd/unequal_mass.py`),
where they were off by up to 90% for an octet.

The term vanishes when the Born of every S' vanishes, as for
`g g > chic0/chic2`, and when the bound state has a single coloured partner,
as in `e+ e- > Jpsi(1|3PJ8) g`. For `g g > etac(1|1P18)` it is -2 C_A, and
the prediction is the computed 1/eps coefficient, -18.

**The i pi part of the P -> S terms.** For a massive coloured leg k
produced together with the P-wave state (an octet bound state, a heavy
quark), the massive soft function of the pair (P, k) has the Coulomb phase
of two outgoing lines, `W_c(w) = W(w) - i pi w/s` (s = sqrt(w^2-1),
w = P.k/(M m_k)), and its derivative adds `i pi w/s^3` to the real kernel
`w W'(w)`. The P -> S term then has the extra single pole

    PIPI = 2 FAC F sqrt(CN) pi Im Z m_k^2 P^2/(v_k^3 (P.k)^3),

Z the complex sum `conj(Born) X (k.VS)` of the link
(`ONIA_PW_SOFT_POLE`, one state; `ONIA_PW2_SOFT_TERM`, two). Im Z needs a
relative phase between the Born and the soft current. It has two sources:
- a naive-T-odd part, an `epsilon(p1,p2,p3,p4)`, so four independent
  momenta at least (not in 2 -> 2 processes): vector-axial couplings (the
  Z, a W), and a single selected J_z (or helicity configuration) even with
  photons alone. For `e+ e- > chic1(1|3P11) c c~ / z t t~ b b~` at 20 GeV
  (`ONIA_SELECT_JZ`) it is -/+3.9e-2 and -/+6.5e-3 of Born x
  alpha_s/(2 pi) for J_z = +-1 (opposite signs), zero for J_z = 0 and in
  the sum; for `e+ ve > chic0(1|3P01) c s~` -/+8.8e-2 and -/+5.7e-2,
  unchanged with the W width set to zero (a single s-channel propagator:
  its phase is common to the Born and the soft current). This part changes
  sign under a reflection (p_y -> -p_y) and integrates to zero over
  reflection-symmetric phase space;
- a P-even part from the absorptive phases of the Born, the widths of
  s-channel propagators that interfere with others (the photon and the Z),
  or the complex-mass scheme. For `e+ e- > chic0(1|3P01) c c~` at 20 GeV
  it is 7.3e-6 and 2.5e-6 of Born x alpha_s/(2 pi) at the two test points
  (0.4 % and 2.4 % of the term), and exactly zero with the Z width set to
  zero. It is there in 2 -> 2 processes as well:
  `e+ e- > Bc+(1|1P18) Bc-(1|3S18) / t t~` has 1.1e-4 and 1.7e-4 at
  20 GeV (2e-5 and 3e-5 of the single pole), 4.9e-6 at 60 GeV, and zero
  with the Z width set to zero. It does not integrate to zero.

The term vanishes for a massless k (the i pi of ln(-s_jk) does not depend
on the relative momentum), for an incoming k, for a decaying P-wave state,
and for real couplings without widths once the J_z and helicities are
summed. P-wave + Z processes whose coloured partners are all massless
(`u u~ > Jpsi(1|3P08) z`, `u d~ > w+ chic0(1|3P01) g`) have none. Without
it, the predicted 1/eps was 8.7e-5 off MadLoop's computed one for
`e+ e- > chic0(1|3P01) Jpsi(1|3P18) g` and 2.9e-4, 1.7e-5 for
`e+ e- > chic0(1|3P01) c c~` (both with the Z, at 20 GeV); with it they
agree within the accuracy of the virtual (3e-9; 3e-12 at the two points
of the second process, their mirrors and with the Z width set to zero). The
J_z, W and B_c cases above agree to 1.2e-12 (36 evaluations, with their
mirrors; e4f03f1, seed-1 points).

The real emission does not cancel this pole: its eikonal factor is real, so
the integrated soft counterterms cancel only the Re Z part of the kernel.
No single-pair NRQCD matrix element absorbs it either. Its natural home is
a matrix element of the pair together with k, which depends on the
velocity of k and is not universal (Nayak, Qiu, Sterman, arXiv:0711.3476;
for an onium k, the eight-quark operators of He, Kniehl, Wang,
arXiv:1809.07993). The scheme, as for the dipole-dipole term below: the
MS-bar NRQCD counterterm

    -PIPI [1/eps + ln(mu_R^2/mu_L^2)],

with that matrix element set to zero at the NRQCD scale mu_L. Observables
that are odd under a reflection (and the width part) keep a dependence on
mu_L; quote its variation as an uncertainty. `ONIA_NRQCD_CT` has it in
every P-wave virtual output (with two P-wave states, together with the
dipole-dipole term). `ONIA_PW_IPI_POLE(P_PHYS, POLE)` returns PIPI (units
of POLES(1) of `ONIA_IR_POLES`, which includes it);
`ONIA_PW_NRQCD_POLE(P_PHYS, PIPI, PDD)` returns PIPI and the dipole-dipole
part PDD (zero for one P-wave state). In FKS runs (branch onia_fks) the
FKS layer predicts this pole in `getpoles_onia` and adds its counterterm in
`bsv_onia`, with the NRQCD scale mu_N of each onium's LDME counterterm. It
calls none of these routines, which stay in FKS outputs for comparison:
it computes the i pi term itself, from the Born (T_C, `onia_coulomb_pole`).
MadLoop's mu_R is Q_ES there (`BinothLHA.f`), so for one P-wave state with
mu_L = mu_N both counterterms have the finite part -PIPI ln(Q_ES^2/mu_N^2)
(with two, the FKS layer has a mu_N per onium, `ONIA_NRQCD_CT` one mu_L).
FKS outputs (onia_fks 1fad774f97 and later) have neither the option nor
the code that adds the counterterm (`ONIA_ADD_NRQCD_CT`,
`SLOOPMATRIX_NRQCD`) and ignore `#OniaNRQCDCounterterm`.

The finite part has a naive-T-odd part of its own, much larger than the
i pi pole term. For `e+ ve > chic0(1|3P01) c s~ / t t~ b b~` at 20 GeV (mu = 20
GeV) it is -66.36 and -6.398 of Born x alpha_s/(2 pi) at the two test
points, the even part 0.185 and 66.70 (the Born of the first point is 8
times smaller; the odd part times the Born is about the same at both). The
S-wave analog `e+ ve > Jpsi(1|3S11) c s~` has +4.2e-2 and +1.4e-2 (even
part 57.0 and 51.8). Checks (2026-12-09,
`docs/benchmarkfolder/research/todd/`):
- with photons alone (`e+ e- > chic0(1|3P01) c c~ / z`) the odd part is
  zero (1e-15 of the even part);
- CP: `e- ve~ > chic0(1|3P01) c~ s` at the reflected points equals the
  process at the points (1e-13); quadruple precision equals double
  (4e-13); the mu dependence of the odd part is the odd 1/eps
  coefficient, the i pi term (1e-10; without
  `#OniaNRQCDCounterterm`);
- at a relative momentum q0 (|q0| = 0.54 and 0.054 GeV), the P-wave
  derivative (TIRust, doubled lines included) agrees with central
  differences of the values reduced by CutTools and NinjaRS, at the points
  and their reflections: to 2e-8 at 0.54 GeV, to 3e-7 (CutTools) and 2e-6
  (NinjaRS) at 0.054 GeV;
- the mean of the virtual at +q and -q goes to the threshold value as
  q -> 0, with 1/q and ln(q)/q terms fitted: the odd part to 1e-5 ..
  2e-3 and 1e-4 .. 5e-3 at the two points, depending on the other terms
  fitted (2 to 4 % at the second point with a ln q term too), the even
  part to 1e-3 and 1e-5. A single direction of q
  does not: the potential region leaves a term of order v^0 that is odd in
  the direction of q (and 1/q^2 terms in a P wave). In the S-wave analog
  TIRust, CutTools, IREGI and NinjaRS agree on the odd part at q != 0
  (1e-11), and the mean of CutTools' values at +q and -q goes to TIRust's
  threshold value to 8e-7.

**Loops with a Z or W.** Closed quark loops attached to a Z (or W) and
gluons cancel the axial anomaly only over complete doublets. In processes
with a Z or W in the loops, exclude `t t~ b b~` together (as in
`e+ e- > chic0(1|3P01) c c~ / t t~ b b~ QED=2 [virt=QCD]`) or keep both;
`/ t t~` alone leaves the anomaly of the b loops, a gauge-dependent result
that MadLoop's stability tests do not see.

**Two P-wave states.** The single pole has three parts
(`docs/benchmarkfolder/research/two_pwave/README.md`):
- the colour-linked Borns of the mixed derivative, as for one state;
- the P->S term of each state, with the other one still differentiated
  (`ONIA_PW2_SOFT_TERM`). The other state counts as a coloured leg if it is an
  octet;
- the dipole-dipole exchange between the two states
  (`ONIA_PW2_DIPOLE_DIPOLE`), which needs the eight-quark operators of He,
  Kniehl and Wang (arXiv:1809.07993). It takes their kernel f1, f2 of
  w = v1.v2, with its series near w = 1, and the colour data of
  `loop_onia.pwave_dipole_dipole`.

The virtual stays the plain QCD one. `ONIA_NRQCD_CT(P_PHYS, MU_L, CT)` returns
the MS-bar NRQCD counterterm, `-(PDD + PIPI) [1/eps + ln(mu_R^2/mu_L^2)]`,
PIPI the i pi parts of both P -> S terms ("The i pi part of the P -> S
terms"), in the
units of `ANS` (CT(1) finite, CT(2) the 1/eps coefficient); with one
P-wave state, `-PIPI [...]`. The FKS layer (onia_fks) does not call it: it
subtracts these terms itself, in `bsv_onia`. For `e+ e- > chic0 hc` the
predicted 1/eps coefficient per Born reproduces the
independent evaluation of the research folder: 0.71157569957729 at
sqrt(s) = 10.6 GeV, 0.72155466286996 at 7 GeV and 0.67519653345551 at 30 GeV,
to 6e-15.

`SLOOPMATRIX_NRQCD(P_PHYS, MU_L, ANS)` and
`SLOOPMATRIX_THRES_NRQCD(P_PHYS, MU_L, ANS, PREC_ASKED, PREC_FOUND, RET_CODE)`
(P-wave virtuals and two-P-wave loop-induced outputs) return the result of
`SLOOPMATRIX` (`SLOOPMATRIX_THRES`) with the counterterm added
(`ONIA_ADD_NRQCD_CT(P_PHYS, MU_L, ANS)`, which adds `ONIA_NRQCD_CT` at the same
point to ANS(1:3,0), and to ANS(1:3,1) with one squared split order): the
result in the MS-bar scheme of NRQCD at MU_L, without the dipole-dipole pole
and the i pi part of the P -> S poles (a loop-induced result without any pole: its
counterterm has the whole P -> S terms, "Infrared pole of two P waves").
PREC_FOUND and RET_CODE are those of the loop matrix element. For
`e+ e- > chic0 hc`, whose whole 1/eps is the dipole-dipole term, the 1/eps of
the result is 1e-11 of that of the virtual (at 10.6 GeV).

SLOOPMATRIX itself adds the counterterm with the options of
`MadLoopParams.dat` (P-wave virtuals, two-P-wave loop-induced outputs; the
others ignore them; FKS outputs ignore them from onia_fks 1fad774f97 on,
and their FKS layer subtracts the counterterms in `bsv_onia`):

| Option | Default | |
|---|---|---|
| `#OniaNRQCDCounterterm` | `.FALSE.` | `.TRUE.`: SLOOPMATRIX (and SLOOPMATRIXHEL, SLOOPMATRIX_THRES, ...) returns the result with the counterterm added, at the NRQCD scale below, with the J_z and helicities selected |
| `#OniaNRQCDScale` | `-1.0d0` | mu_L in GeV if positive; if negative, -OniaNRQCDScale x MU_R (-1: mu_L = MU_R). Not zero |

(`ONIA_NRQCD_CT_INCLUDED()` and `ONIA_NRQCD_SCALE()` return them;
`SLOOPMATRIX_NRQCD` and `SLOOPMATRIX_THRES_NRQCD` add the counterterm at their
own MU_L whatever OniaNRQCDCounterterm, which they suspend during their call.
The counterterm is that of the result summed over the polarisations: after
`SLOOPMATRIXHEL`, whose configuration stays selected for later calls, these
routines add it to one configuration, which is not meaningful. Use them with
the polarisation sum.)

`check_sa` of these outputs prints, after the matrix element, the
counterterm at the NRQCD scale of OniaNRQCDScale and the result with it (with
OniaNRQCDCounterterm the matrix element itself, and then also the result
without it); at the default scale mu_L = MU_R the finite part of the
counterterm is zero and the result keeps no dipole-dipole pole and no
i pi P -> S pole (no pole at all for a loop-induced process). The
loop-induced one also prints the poles of the matrix element. `result.dat` has
the keys (after `2EPS`):

| Key | Value |
|---|---|
| `NRQCD_MU_L` | the NRQCD scale mu_L (GeV) |
| `NRQCD_INCLUDED` | 1 if the matrix element includes the counterterm (OniaNRQCDCounterterm; then FIN = SUM_FIN), else 0 |
| `CT_FIN`, `CT_1EPS`, `CT_2EPS` | the counterterm CT(1:3) of `ONIA_NRQCD_CT` (the virtual's CT_2EPS = 0) |
| `SUM_FIN`, `SUM_1EPS`, `SUM_2EPS` | the matrix element plus the counterterm |

normalised as `FIN`, `1EPS`, `2EPS` of the same file: by Born x alpha_s/(2 pi)
for the virtual (alpha_s/(2 pi) without a Born), not for a loop-induced process.
`process_checks.LoopMatrixElementEvaluator.parse_check_output` (format
`'dict'`) returns them as `nrqcd_mu_l`, `nrqcd_included`, `nrqcd_ct_finite`, `nrqcd_ct_1eps`,
`nrqcd_ct_2eps`, `nrqcd_sum_finite`, `nrqcd_sum_1eps`, `nrqcd_sum_2eps`, when
present; other outputs write none, and the tuple format is unchanged.

With the first TIRust candidate with two dotted propagators (59aee45 and the
bridge patch v3), every integral of `e+ e- > chic0 hc` is served in both
passes, and the computed poles match the prediction:
- the 1/eps coefficient to 3e-12 at 7 and 10.58 GeV, 1.5e-11 at 20 GeV and
  2e-10 at 30 GeV;
- no 1/eps^2.

Three further checks:
- **State order.** The other order of the two states gives the same virtual.
- **Finite part.** At relative momenta q1, q2 != 0 of the two pairs, the
  mixed dual derivative of the whole virtual (every loop group and the
  counterterms) agrees with mixed central differences to 1e-7, the floor of
  the double-precision differences (`e+ e- > chic0 hc` with TIRust da7902b
  and the bridge patch v16; the pin 6ba4b53 refused some raised-power
  pentagons there; `docs/benchmarkfolder/research/pwave_fd/README.md`).
- **Quadruple precision** (`research/two_pwave/qp_check.py`, TIRust d5442e6,
  four points at 7, 10.58 and 30 GeV):
  - The QP 1/eps coefficient matches the prediction to 1e-15 to 2e-14, where
    double precision gets 3e-12 to 2e-10.
  - The finite part agrees with double precision to 3e-13 to 2e-11, and to
    1e-9 at one point where the double-precision value is the less accurate
    one: in QP both 10.58 GeV points give the same finite part per Born in all
    printed digits.
  - Both loop directions (`CTModeRun` 4, 5) agree exactly in double precision.
  - With a forced rescue (`CTModeRun` -1, `MLStabThres` 1d-30) every point
    returns 323.

## Validation

See `docs/benchmarkfolder/benchmark.pdf` and `tools/onia_loop_validate.py`.
