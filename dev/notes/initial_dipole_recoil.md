# Initial-final dipole recoil in the MC@NLO matching to Pythia8

`FKSPythiaLocalRecoil=1` in `Cards/FKS_params.dat` matches NLO QCD
calculations to the Pythia8 shower run with `SpaceShower:dipoleRecoil=on`:
the recoil of an emission stays within the dipole formed by an incoming quark
and the outgoing quark it is colour connected to. This note records the
construction. The method was developed on the branch
`MCcntRefactor_Sfun_SingleTopLocal`, which keeps the study it was written for;
this branch carries the process-independent part.

## Scope

The Born process consists of two initial-final (IF) quark lines and colour
singlets: two massless incoming quarks, each with its own outgoing quark as
colour partner (massless or massive), one colour flow, no other coloured
particle. The colour singlets are spectators of both dipoles. Examples:

- vector-boson fusion and scattering, where `color_exchange=singlet`
  (`dev/notes/color_singlet_exchange.md`) gives every partonic channel this
  structure;
- t-channel single-top production (`p p > t j $$ w+ w-`), with one massive
  line;
- top-pair production through W exchange
  (`b b~ > t t~ QCD=0 color_exchange=singlet`), with two.

QCD corrections only, hadron beams, no merging, no MC@NLO-Delta, no decays
into coloured particles within the NLO calculation.

## The map

For one colour connection, with real momenta `p_a` (incoming quark), `p_f`
(its outgoing partner, mass `m_f`) and `k` (emission), define

    zI = 1 - p_f.k / p_a.(p_f+k)        w = 1 - zI
    Q2 = 2 p_a.k                        D = 2 pB_a.pB_f
    zeta = p_a.p_f / p_a.(p_f+k) = 1 - zI Q2 / D

where `pB` are the Born momenta. Both FKS orientations (emitter `a` or `f`)
use the same projection

    pB_a = zI p_a        pB_f = p_f + k - w p_a

All other momenta, including the other incoming parton, are unchanged, and
`pB_f^2 = m_f^2`. The Bjorken fractions obey `x_a(Born) = zI x_a(real)`. In
the notation of Cabouat and Sjostrand, `zI` is the backward-evolution `z`,
`w Q2` the evolution variable `pT2evol`, and
`kT2 = w Q2 zeta - m_f^2 (1-zeta)^2` the physical transverse momentum.

The initial-state emitter samples `w` and not the FKS energy `xi`: at fixed
`xi` the incoming rescaling has two solutions with a turning point, which `w`
covers continuously. `xi` and `y` keep their meaning in the real partonic
centre of mass. With `e = sqrt(sB)/2`, `f = pB_f`, `f- = f0 - eta f3`
(`eta = +-1` for beam 1, 2), `lambda = 1/(1-w)` and the gluon direction `n`,

    A = f- (1+y) + 2 e (1-y)
    B = 2 (f1 cos(phi) + f2 sin(phi)) sqrt(1-y^2)
    T0 = 2 f.n        T = T0 + (lambda-1) (A - B/(sqrt(lambda)+1))
    xi = 2 f- lambda w / T
    dmu = sR/(4 pi)^3 xi (2 f- lambda^2 / T) dw dy dphi

The soft counterevent is the coefficient of `dw/w`. Since `xi = a w` for
`w -> 0`, with `a = 2 f-/T0`, the finite part of the integrated soft term
gets `log a`: the soft prefactor uses `xicut/a` (`pythia_isr_soft_scale`).
`a -> 1` in the incoming-collinear limit, so no new integrated pole or PDF
counterterm appears. The final-state emitter reuses the FSR map with an
initial-state recoiler (`initial_recoil.f`).

S events sum over FKS configurations at one soft point: all charts use the
same soft gluon direction and energy in the Born centre of mass
(`pythia_local_radiation_coordinates`), with the Jacobian of that change of
coordinates. This is why `FKSExplicitSum` and `MCExplicitKLSum` are required.

## The shower density

Pythia describes both ends of a quark IF connection with one antenna, in its
space-like shower. With the measure `dzI dQ2 dphi / (32 pi^3)`,

    D0/B = 2 gs^2 / (zI Q2) * CF (1+zI^2) / (1-zI)

times the luminosity of the real state. It is divided over the two FKS
orientations with `chi_I = p_f.k/(p_f.k+p_a.k)` and `chi_F = 1 - chi_I`.
Backward `g -> q qbar` with a Born incoming quark is

    D/B = 2 gs^2 / (zI Q2) * TR (zI^2 + (1-zI)^2)

and belongs to the initial-state orientation only.

The stock kernel does not have the QCD limits everywhere:

- at the hard final-collinear endpoint the coefficient of `2 gs^2/s_fk` is
  `2 CF/(1-zeta)` instead of `CF (1+zeta^2)/(1-zeta)`;
- for a massive partner the soft limit is the pair eikonal, without the
  self-eikonal term `-gs^2 CF m_f^2/(p_f.k)^2`.

So `R - D0` is not integrable, and the density is repaired with the exact FKS
counterterms `S`, `C`, `SC` of each configuration:

    DG = d(q) { g(w) D0 + [1-g(w)] [ S + [1-g(1-y)] (C - SC) ] }
    g(v) = u^2/(u^2+(1-u)^2),  u = v/h,  for 0 < v < h;  0 below, 1 above

with `h = PythiaLocalGWidth` (0.01). `w` vanishes both for a soft gluon and
for hard final-collinear radiation. `d(q)` is the usual starting-scale
damping, in `q = sqrt(w Q2)`, applied to the raw term and to the replacement
alike. The same `DG` is added to S events and subtracted from H events. The
residual `(D_shower - DG)[O(real) - O(Born)]` is confined to the transition
region: it is power suppressed in `h`, not of higher order in `alpha_s`, so
varying the width is part of the uncertainty.

Two opt-in alternatives exist for a privately patched Pythia
(`Template/NLO/MCatNLO/pythia8/patches`). Each changes the shower and the
counterterm together, inside the branching veto, so that the Sudakov factor
uses the same rate:

- `PythiaLocalCollinearPatch`: the numerator `1+zI^2` becomes
  `zI^2+zeta^2`, which has the QCD final-collinear limit. The profile then
  acts on the gluon energy fraction `2 E_k/sqrt(sR)` instead of `w`.
- `PythiaLocalSoftPatch`, on top of the first: on a line that ends on a top
  quark the kernel is multiplied by `r = kT2/(w Q2 zeta)`, which turns the
  pair eikonal into the massive soft current; `0 <= r <= 1`. With both
  patches all Born limits agree with QCD and the G replacement is switched
  off. The patched shower applies the factor for a top partner only (the one
  quark that is massive in the matrix elements and in the shower), so the
  counterterm stops for any other massive partner when this option is on.

`PythiaLocalGProfile=1` forces the profile in `w` for all kernels.

## Where it lives

| File | Role |
|---|---|
| `FKSParams.f90` | the flags and their consistency checks |
| `mc_native_runtime.f` | `mc_select_pythia_pair`: the IF pair of the emitter from the Born colour flow, and the refusal of other Born structures |
| `genps_fks_radiation.f` | `generate_momenta_pythia_initial`, `invert_momenta_pythia_initial`, `pythia_local_radiation_coordinates` |
| `recoil_selection.f`, `genps_fks.f`, `resonance_histories.f` | install the pair for phase-space generation and for the native shower histories |
| `fks_singular.f` | real and endpoint prefactors, the soft conversion, the collinear limit at fixed `w` |
| `montecarlocounter.f` | `prepare_pythia_local_kinematics`, `compute_pythia_local_counterterm`, `pythia_local_gprofile` |
| `scale_module.f90` | both ends of a line start at `SCALUP` |
| `add_write_info.f` | no mass reshuffling of the events |
| `madgraph/various/mcatnlo_shower.py` | records the choice in `<MCatNLOMatching>` and locks the shower settings |

The shower is run with `SpaceShower:dipoleRecoil=on`,
`TimeShower:globalRecoil=off`, `TimeShower:allowBeamRecoil=on`, no ISR
screening (`pT0Ref` forced to 0), matrix-element corrections off and QCD
showers only. These cannot be changed in the shower card. Decays are not
locked: a top is decayed by the shower as it is without the local recoil,
unless the shower card keeps it stable. That case has not been run.

## Checks

Unit tests, all without Pythia: `tests/unit_tests/fks/test_pythia_local_recoil.py`
(map, measure, volume, soft conversion, pair selection),
`test_pythia_local_matching.py` (densities, limits, G profile, the patched
kernels), `test_pythia_local_endpoint_maps.py` (recorded extreme points) and
the shower settings in `tests/unit_tests/various/test_mcatnlo_shower.py`.
In a process directory, `test_MC` checks the soft and collinear limits of
the counterterms. With `FKSPythiaLocalRecoil=1` it passes, together with
`test_ME` and `check_poles`, for `u u > h u u QCD=0 color_exchange=singlet
[QCD]` (stock kernel), and for `u b > t d $$ w+ w- [QCD]` and
`b b~ > t t~ QCD=0 color_exchange=singlet [QCD]` with the stock kernel and
with both patches.

Not covered here: any comparison of showered distributions.
