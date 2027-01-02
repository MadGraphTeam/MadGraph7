// MadLoop for quarkonium at one loop: validation, reducers and performance.
// Tables are read from data/*.json (scripts/collect.py, from the campaigns
// of tools/onia_loop_validate.py and tools/onia_loop_timing.py). Build from
// this directory:  typst compile benchmark.typ benchmark.pdf
#import "style.typ": *

#let meta = json("data/meta.json")
#let val = json("data/validation.json")
#let red = json("data/reducers.json")
#let tim = json("data/timing.json")
#let mg = json("data/mg255.json")
#let mgp = json("data/mg255_pol.json")
#let pw = json("data/pwave.json")
#let stab = json("data/stability.json")
#let two = json("data/two_pwave.json")
#let li = json("data/loop_induced.json")
#let dk = json("data/decays.json")

#show: report-style.with(
  title: "MadLoop for quarkonium at one loop — validation, reducers and performance",
  short: [MadLoop for quarkonium at one loop], date: meta.date, revision: meta.revision)

#let case(name) = val.find(c => c.name == name)
#let lbl(c) = text(8.4pt, font: "Libertinus Serif", eval(c.label, mode: "math"))
#let dev-cell(x, target: 1e-8) = table.cell(fill: acc-fill(x, target))[#sci(x)]
#let codes(c) = c.return_codes.map(str).join(", ")

#align(center)[
  #v(0.1em)
  #text(24pt, weight: "bold", fill: navy)[MadLoop for quarkonium at one loop]
  #v(-0.5em)
  #text(12pt, fill: luma(80))[S- and P-wave one-loop QCD virtuals: validation, reduction and performance]
  #v(-0.3em)
  #text(9pt, fill: luma(110))[#meta.date · branch `onia_loop` · revision #meta.revision · #meta.host]
]

MadLoop now computes the one-loop QCD virtual of processes with S-wave bound
states — quarkonia and leptonia, colour singlets and octets of any $J$ — in the
final state, together with elementary particles: the UV-renormalised
interference $2 op("Re")(cal(M)_"Born"^* cal(M)_"loop")$, its finite part and
its infrared poles, in MadLoop's normalisation ('t Hooft–Veltman scheme,
4-dimensional external projectors, $alpha_s\/2pi (4pi)^epsilon\/Gamma(1-epsilon)$),
with the constituents at zero relative velocity, where the Coulomb singularity
is absent in dimensional regularisation (it is part of the long-distance
matrix element). The bound states are those of the tree-level implementation
(arXiv:2510.26773, arXiv:2607.26739) and the model is `loop_sm_onia`, the
`loop_sm` UFO model with the Fock states of `sm_onia`. A process may also have
one P-wave bound state (@pwave) or two (@twopw), and the S-wave onium + jet
virtuals are compared with those of the MG5 2.5.5 onia outputs (@mg255). A bound
state may also decay (@decays), and processes whose lowest order is one loop
are computed with bound states too (@li).

#let analytic = val.filter(c => c.reference != none and c.at("status", default: "ok") == "ok")
// The target: 1e-8 (the case's tolerance in tools/onia_loop_validate.py), or
// MadLoop's own accuracy estimate when that is larger.
#let target(c) = calc.max(c.at("tolerance", default: 1e-8), c.at("accuracy", default: 0))
#let passed = analytic.filter(c => c.max_deviation != none and c.max_deviation <= target(c))
#let rm-cases = val.filter(c => c.at("relmom", default: none) != none)
#let worst-pole = calc.max(..rm-cases.map(c => c.max_pole_deviation))
#let worst-rm = calc.max(..rm-cases.map(c => c.relmom.at("9").relative))
#let worst-up = calc.max(..tim.map(r => r.upper95))
#let pw-pass = pw.two_one.filter(c => c.max_deviation <= c.target)
#let worst-mg = calc.max(..mg.filter(c => c.reference == "direct").map(c => c.max_fin))
#let all-identical = tim.all(r => r.identical)
#let one-state = analytic.filter(c => c.stable > 0)
#let badge = [Analytic: #passed.len() of #one-state.len() within target#if one-state.len() < analytic.len() [ (+ #(analytic.len() - one-state.len()) with two bound states, flagged)] · 2 → 2 poles ≤ #sci(worst-pole, d: 0), $v -> 0$ ≤ #sci(worst-rm, d: 0) · P-wave: #pw-pass.len() of #pw.two_one.len() within target · 2.5.5 onium + jet ≤ #sci(worst-mg, d: 0) · timing: upper 95% ≤ #fixed(worst-up, 2)#if all-identical [, bit-identical]]

#grid(columns: (1.2fr, 1fr), gutter: 8pt,
  box-note[
    #set par(justify: false)
    *Published on `onia_loop`* (from `main` #raw(meta.baseline))
    #v(-0.2em)
    #set text(8.2pt)
    #table(columns: (auto, 1fr), stroke: none, inset: (x: 2pt, y: 2.4pt),
      ..meta.commits.map(((sha, subject)) => (raw(sha), subject)).flatten())
    #v(-0.3em)
    #text(8.2pt)[*Model* `loop_sm_onia` (`loop_sm` with the Fock states of `sm_onia`, by
      `tools/make_onia_model.py`). *Reducer* TIRust (pin `e4f03f1` since 2026-12-08, @pine4f; before: `6ba4b53`, @pin6ba, and `1c130a81`), alone by default.]
  ],
  block(width: 100%, stroke: 0.6pt + luma(195), inset: 9pt, radius: 3pt, {
    set text(9pt)
    set par(justify: false)
    [*Validation and performance: policy and status*]
    v(-0.1em)
    set text(8.4pt)
    meta.status_lines.map(l => [- #eval(l, mode: "markup")]).join()
    v(0.2em)
    align(center, box(fill: warm, inset: (x: 8pt, y: 4pt), radius: 3pt,
      text(8.6pt, weight: "bold", fill: rgb("#8a4b08"), badge)))
  }),
)

#grid(columns: (1fr, 1fr), gutter: 8pt,
  box-note(fill: white, stroke: 0.6pt + luma(205))[
    #set par(justify: false)
    *Open, not on `onia_loop`* (@open)
    #set text(8.4pt)
    #meta.open_items.map(l => [- #eval(l, mode: "markup")]).join()
  ],
  box-note(fill: white, stroke: 0.6pt + luma(205))[
    #set par(justify: false)
    *User decisions of 21 November*
    #set text(8.4pt)
    #meta.decisions.map(l => [- #eval(l, mode: "markup")]).join()
  ],
)

= Implementation <impl>

*Constituent process.* A bound state of momentum $K$ and mass $m_1 + m_2$ is
generated as its two constituent legs; MadLoop computes the loop amplitudes of
that process (`g g > c c~` for `g g > etac`) with the constituents at
$p_i = m_i\/(m_1+m_2) K$, exactly $K\/2$ for equal masses.

*Colour.* The projectors $delta_(i j)\/sqrt(N_c)$ and $sqrt(2) T^a_(i j)$
multiply the colour strings of the loop, UV-counterterm and Born diagrams, so
MadLoop's loop–Born colour factors are those of the projected bases.

*Spin and $J$.* MadLoop contracts each loop amplitude with the conjugate Born
amplitude of the same helicity configuration $h$ before the reduction. The
projection being linear,
$ sum_(J_z) B(J_z)^* L(J_z) = sum_h W(h)^* L(h), quad
  B(J_z) = sum_(h') "PROJ"(h', J_z) A(h'), quad
  W(h) = F sum_(J_z) "PROJ"(h, J_z)^* B(J_z), $
with $F$ the colour and LDME normalisation of the tree-level output: the
reduction, the helicity sum and the stability checks are MadLoop's own. Which
constituent helicities contribute depends on the frame, so MadLoop's learnt
helicity filter is off for bound states and the configurations with $W(h) = 0$
are skipped point by point. The public `SLOOPMATRIX` takes the physical momenta.

*Integrals.* With $p_Q = p_(overline(Q))$ every Gram determinant of a loop with
both constituents vanishes, and in the Coulomb-exchange loops the propagators
are linearly dependent, $2 D_g = D_Q + D_(overline(Q))$. TIRust (huashengshao/TIRust\#38,
in every pin since `1c130a81`; now `e4f03f1`) reduces them by partial fractions with Taylor jets and
closed-form IR-singular bases, in dimensional regularisation at $v = 0$.

*Poles.* `ONIA_IR_POLES` evaluates the Catani–Dittmaier–Trócsányi structure
(arXiv:2402.19221, eqs. (216)–(217)): a colour singlet is colourless, an octet a
massive adjoint particle of mass $m_1+m_2$ with colour charge
$T_Q + T_(overline(Q))$. A P-wave state adds the $P -> S$ pole of its soft current
(@pwave).

*P waves.* The amplitude of a P-wave state is the derivative of the projected
constituent amplitude in the relative momentum $q$ ($p_Q = K\/2 + q$,
$p_(overline(Q)) = K\/2 - q$) along the polarisation vectors $epsilon(L_z)$,
combined with the spin projectors by $chevron.l 1 L_z; S S_z|J J_z chevron.r$ as at
tree level. MadLoop computes it in first-order dual numbers: dual HELAS and loop
vertex routines, loop polynomials that carry their derivative, and the
derivative of the propagators, $-2 (S_i - l) dot d S_i\/D_i^2$, as tensor
integrals with one doubled propagator, reduced by TIRust
(`tirust_tensor_evaluate_powers`). The quadruple-precision rescue repeats it in
`MP_Dual` numbers.

= Validation against analytic results <analytic>

100 deterministic points per process of `tools/tirust_benchmark_points.py`
(2 → 1: the rest frame and longitudinal boosts with rapidity in $[-2, 2]$),
saved with the results (`data/raw/validate.json`, at `e88930756f` on the pin
`e4f03f1`), charm mass $m_c = 1.55$ GeV unless stated, $mu = M$, TIRust in
double precision with MadLoop's stability checks. Coefficients in units of the Born times
$alpha_s\/2pi$; literature values in units of $alpha_s\/pi$ doubled (sources in
@sources and `research/literature.md`).

#figure(caption: [Finite part $c_0$ and poles $c_1$, $c_2$ of the virtual against the analytic results. "dev." is the largest deviation over the points (relative for $c_0$, absolute for the poles), green within the target: $10^(-8)$, or MadLoop's own accuracy estimate ("acc.", the largest over the points) when that is larger. The $e^+ e^-$ references are evaluated at full precision (`research/ee_refs`).])[
  #tstyle(table(columns: (auto, 1fr, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, left, right, right, right, right, right, center, right),
    [Process], [Reference], [$c_0$ ref.], [$c_0$ MadLoop], [$c_1$, $c_2$], [dev.], [acc.], [stable], [ms/pt],
    ..analytic.map(c => (lbl(c), text(7pt, c.ref_short), dec(c.reference.at(0), 8),
      if c.stable == 0 { table.cell(fill: warm)[#flag[exceptional]] } else { dec(c.finite, 8) },
      [#dec(c.single, 4) #linebreak() #dec(c.double, 4)],
      if c.stable == 0 { table.cell(fill: warm)[—] } else { dev-cell(c.max_deviation, target: target(c)) },
      sci(c.accuracy), [#c.stable/#c.npoints], ms2(c.time_ms))).flatten()))
]

#box-note[
  *Massive quark loops.* The $q overline(q) -> c overline(c)[3S_1^((8))]$
  reference adds to Petrelli et al.'s constant the vacuum polarisation of the
  bound charm, $-16\/9 T_F$ (Hagiwara, Sumino, Yokoya, 0804.1014), and of the
  massive $b$ and $t$ quarks of the model, $4 integral_0^1 x(1-x) ln(1 - x(1-x) M^2\/m^2) d x$
  each ($-0.0609$ and $-4 dot 10^(-5)$); with $m_b = 10$ TeV the plain $n_l = 3$
  value is recovered. The $e^+ e^-$ references are computed for $m_c = 1.5$ GeV,
  $sqrt(s) = 10.58$ GeV with $b$, $t$ decoupled ($m_b$, $m_t -> infinity$) and photon
  exchange only. MadLoop excludes $b$ and $t$ from their loops (`/ t t~ b b~`),
  which is that limit.
]

#box-note(fill: warm)[
  *Two bound states.* With the old pin `1c130a81` every $e^+ e^- -> J\/psi thin eta_c$
  point met refused lanes (a threshold bubble pinch, and pentagons holding the
  Coulomb relations of both onia) and was reported exceptional. The first row
  is now the pin `e4f03f1` (@pine4f), which serves them, as `6ba4b53`
  (@pin6ba) did. The second row uses TIRust 08cca00 and the third TIRust da7902b with the
  bridge patch v16 (TIRust PR \#71, the candidate of @twopw16). The fix is in
  huashengshao/TIRust\#56 and \#58 (08cca00 is \#58 stacked on \#56, which holds
  the earlier 370b632), both merged into TIRust's main branch on 2026-11-24
  and in both pins since.
  - *Double precision.* Every point is stable (code 213). The poles are zero to
    $3.4 dot 10^(-13)$. The finite part is within $5.6 dot 10^(-9)$ of Gong and
    Wang's $K_1$ (their appendix A, evaluated at full precision in
    `research/ee_refs`, converted to $n_l = 3$). The two candidate revisions ran
    before the threshold snap `d5d9eb6f83` and are within $1.3 dot 10^(-8)$,
    below their accuracy estimate $3.7 dot 10^(-8)$.
  - *Quadruple precision* gives 24.536420973905 at every point (@sp). This is
    Gong and Wang's value, 24.536420973905365, to $1.5 dot 10^(-14)$.
  - *The earlier run* kept $b$ and $t$ in the loops, at 10 and 100 TeV, with
    370b632. Its poles were zero only to $1.3 dot 10^(-7)$ and its finite part
    was $3.1 dot 10^(-7)$ off: the rounding of @tab:qpfloor.
]

= 2 → 2 processes: poles and an independent check of the finite parts <twotwo>

No point-wise one-loop results are published for hadronic 2 → 2 quarkonium
production. The poles are compared with the universal prediction, and the
finite parts with a calculation that does not use the degenerate
threshold integrals: the constituents are given a relative momentum $plus.minus q$
($v = |q|\/E_Q$ in the rest frame of the pair), where every integral is an
ordinary one (TIRust and COLLIER agree there within #sci(calc.max(..val.filter(c => c.at("relmom_libs_agree", default: none) != none).map(c => c.relmom_libs_agree)))), the
results for $plus.minus q$ are averaged, the Coulomb singularity $C pi^2\/v$ with
$C = C_F$ (singlet) or $C_F - C_A\/2$ (octet) is subtracted, and
$v = 0.001 ... 0.02$ is extrapolated to $v = 0$ (quartic fit).

#let rm = val.filter(c => c.at("relmom", default: none) != none)
#figure(caption: [Poles against the prediction (largest absolute deviation over the points) and the $v -> 0$ extrapolation of the finite part at the first point against MadLoop's value at $v = 0$. $C_"fit"$ is the fitted coefficient of the Coulomb term.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, right),
    [Process], [poles dev.], [stable], [$c_0(v = 0)$], [extrapolated (TIRust)], [extrapolated (COLLIER)], [rel. diff.], [$C_"fit"$ / $C$],
    ..rm.map(c => (lbl(c), dev-cell(c.max_pole_deviation, target: 1e-9), [#c.stable/#c.npoints],
      dec(c.relmom.at("9").v0, 6), dec(c.relmom.at("9").intercept, 6), dec(c.relmom.at("7").intercept, 6),
      dev-cell(c.relmom.at("9").relative, target: 1e-4),
      [#dec(c.relmom.at("9").coulomb, 5) / #dec(c.relmom.at("9").expected, 5)])).flatten()))
]

#box-note[
  *Frames and Ward identity* (2026-12-09, pin `e4f03f1`, `research/swave22`).
  Nine $2 -> 2$ S-wave processes, colour singlets and octets, were evaluated in
  six frames: the points themselves, a rotation, two boosts along $z$, a generic
  boost, and that boost after the rotation.
  - *Double precision:* the finite part is the same in every frame to
    $1.8 dot 10^(-11)$ and the poles to $1.6 dot 10^(-11)$. So it is in MadLoop's
    default mode, where every point is stable (code 213).
  - *Quadruple precision:* the finite part is the same to $2.2 dot 10^(-13)$ where
    TIRust serves the point. It refuses 30 of 108 evaluations, all in the boosts
    along $z$ (@pine4f).
  - *Ward identity.* The polarisation vector of an external gluon or photon is
    replaced by its momentum in the loop amplitude. The contraction with the Born
    then vanishes, to $1.0 dot 10^(-12)$ in double and $4.4 dot 10^(-15)$ in
    quadruple precision. With every second loop group left out it does not (finite
    part $5 dot 10^(-3)$ to 0.98). For the two $e^+ e^-$ processes this test is
    trivial: every diagram satisfies it by itself.
]

== $gamma gamma -> B_c^+ B_c^(*-)$ against an analytic result <aabcbc>

#let aa = json("research/aa_bcbc/data/aa_bcbc.json").rows
#let aamax(k) = calc.max(..aa.map(r => calc.abs(r.at(k))))

Here the finite part of two bound states with unequal constituent masses is
compared with the analytic amplitudes of arXiv:2005.07317, at six points
(`research/aa_bcbc`, 2027-01-01, pin `e4f03f1`; $m_b = 4.8$, $m_c = 1.5$ GeV,
$mu_R = sqrt(s)$). The values of the paper are those of the `onia_fks` session,
which evaluated its ancillary amplitudes with OneLOop in quadruple precision;
they were not recomputed here.

#figure(caption: [$V\/(alpha_s B)$ with $V = 2 op("Re")(cal(M)_"Born"^* cal(M)_"loop")$, for five flavours. $M = m_b + m_c$, $E = sqrt(s)\/2$, and $k_z$ is the longitudinal momentum of the $B_c$. MadLoop in its default mode; every point is stable in double precision (code 213).])[
  #tstyle(table(columns: 6, stroke: tstroke, fill: thead-fill, align: right,
    [$M\/E$], [$k_z\/E$], [$sqrt(s)$ \[GeV\]], [MadLoop], [arXiv:2005.07317], [rel. diff.],
    ..aa.map(r => (dec(r.rm, 1), dec(r.rz, 1), dec(r.sqrts, 1), dec(r.nf5, 12), dec(r.paper_nf5, 12),
      dev-cell(calc.abs(r.rel_paper), target: 1e-9))).flatten()))
] <tab:aabcbc>

- *Conventions.* The files of the paper have $ln(pi^2 mu^2)$ where $ln mu^2$ is meant.
  Read literally, every point would differ by the same constant,
  $-8.7763 thin alpha_s\/pi$. MadGraph decouples $b$ and $c$, so five flavours need
  $-(alpha_s\/3pi) [ln(mu^2\/m_b^2) + ln(mu^2\/m_c^2)]$.
- *Other checks.* The poles vanish, as they must for two colour singlets. In a
  boosted frame the finite part is the same to #sci(aamax("rel_boost")), and from
  $mu_R$ to $2 mu_R$ it moves by $beta_0 ln 4$ to #sci(aamax("rel_mu")).
- *Not covered.* Photons couple to quarks only. The diagrams of
  $g g -> B_c^+ B_c^(*-)$ in which a gluon attaches to an external gluon are not
  tested here.

= S-wave onium + jet against MG5 2.5.5 <mg255>

The one-loop virtuals of $p p -> eta_c, J\/psi, eta_b, Upsilon + "jet"$ are
compared with the `V0` virtuals of the MG5 2.5.5 onia outputs of
`references/NLO_Onia_Nov2026` and, for $J\/psi$, of its standalone package
`Jpsi_double_cs_NEW`:
- *Channels.* The $g g$, $g u$, $u g$ and $u overline(u)$ channels of
  $eta_c$ and $eta_b$, and the $g g$ channels of $J\/psi$ and $Upsilon$.
- *Settings.* The constituent masses are $m_c = 1.55$ and $m_b = 4.75$ GeV,
  with $n_l = 3$ and 4 light flavours, and $mu_R = 11$ GeV, so the
  $log(mu^2\/m_Q^2)$ terms of the scheme are tested.
- *Scheme.* The 2.5.5 code passes `V0` to MadFKS unchanged (`BinothLHA.f`,
  no DR to CDR conversion), and its `renormalisation_scheme = 1` decouples
  the heavy quark as MadLoop does. MadLoop excludes the quarks the
  reference decouples from its loops, the exact $m -> infinity$ limit:
  charmonium uses `loop_sm_onia-c_mass` with `/ t t~ b b~`, bottomonium
  `loop_sm_onia-no_tau_mass` (massless charm) with `/ t t~`. Until
  2026-11-27 they were decoupled with masses of $10^4$ GeV instead; their
  counterterm rounding is $M^2$-enhanced at soft jets (below), and the
  largest difference from the reference was then $2.3 dot 10^(-6)$
  (@v16all has both setups).
- *Normalisation.* Both results are in units of the Born times
  $alpha_s\/2pi$; the 2.5.5 Born is its double pole divided by
  $-sum_i C_i$.
- *Points.* The reference's `PS*.input` points ($J\/psi$: those of
  $g g -> eta_c g$) and three random points at each of three energies;
  MadLoop uses TIRust with its stability checks.
- *Reference evaluation.* The reference is its direct evaluation
  (`calcoption = 3`, OneLOop boxes in quadruple precision). The $J\/psi$
  package splits the virtual into transverse and longitudinal $J\/psi$; their
  sum is compared.

#let mg-target(c) = if c.reference == "direct" { 1e-8 } else { 1e-3 }
#block(breakable: false)[#figure(caption: [MadLoop against the 2.5.5 virtuals at the points MadLoop reports stable (return codes `1xx` to `3xx`): the largest relative difference of $c_0$ and the largest absolute differences of $c_1$, $c_2$, green within $10^(-8)$, or MadLoop's accuracy estimate at the point of the largest deviation when that is larger (the pin `e4f03f1`; $b$, $t$ excluded from the loops). "grid" is the 2.5.5 grid against its own direct evaluation; "unstable" counts the points with a soft or low-$p_T$ jet that TIRust refuses (largest $sqrt(s)$ among them).])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, left, right, right, right, right, right, right),
    [Process], [$m_Q$, $n_l$], [ref.], [stable ($sqrt(s)$, GeV)], [$c_0$ dev.], [$c_1$ dev.], [$c_2$ dev.], [grid], [unstable],
    ..mg.map(c => (lbl(c), [#c.mq, #c.nl], [#c.reference],
      [#c.stable (#fixed(c.sqrts_min, 2)–#fixed(c.sqrts_max, 0))],
      dev-cell(c.max_fin, target: calc.max(mg-target(c), if c.fin_acc == none { 0 } else { c.fin_acc })), sci(c.max_c1), sci(c.max_c2),
      if c.grid_vs_direct == none [—] else [#sci(c.grid_vs_direct)],
      if c.unstable == 0 [0] else [#c.unstable (≤ #fixed(c.unstable_sqrts_max, 2))])).flatten()))
] <tab:mg255>]

#figure(caption: [The lowest- and highest-energy stable point of each process: the finite part $c_0$ of MadLoop and of the 2.5.5 reference and their relative difference, and the $1\/epsilon$ coefficient $c_1$ (MadLoop; the reference agrees within the deviation of @tab:mg255).])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right),
    [Process], [$sqrt(s)$ (GeV)], [$c_0$ MadLoop], [$c_0$ 2.5.5], [rel. diff.], [$c_1$],
    ..mg.map(c => c.samples.map(s => (lbl(c), fixed(s.sqrts, 2), dec(s.ml_fin, 8), dec(s.ref_fin, 8),
      dev-cell(s.rel, target: calc.max(mg-target(c), if s.accuracy == none { 0 } else { s.accuracy })), dec(s.ml_c1, 6))).flatten()).flatten()))
]

#box-note[
  - *Borns.* They agree up to the LDMEs of the two models: the ratio is
    1.000086 for $eta_c$ (0.3867 against 1.16/3), 0.999892 for $eta_b$
    (3.093 against 9.28/3), and 1 for $J\/psi$ and $Upsilon$.
  - *Grids.* The 2.5.5 grids agree with their direct evaluation within
    $10^(-8)$, except for $Upsilon$ ($1.1 dot 10^(-4)$) and the $J\/psi$
    package ($6.8 dot 10^(-4)$); against the grid of the `2.5.5_Onia` output,
    $J\/psi$ agreed within $1.3 dot 10^(-4)$.
  - *Soft jets.* With the pin `e4f03f1` every point is stable, nine of them
    rescued in quadruple precision (code 323). With the old
    pin `1c130a81`, 38 points were reported unstable, each with a soft or
    low-$p_T$ jet: $p_T < 0.05$ GeV for charmonium, and up to 0.86 GeV in
    $g g -> eta_b\/Upsilon thin g$, which were stable from 1.05 GeV. All of
    them were in the $g g$ and $u overline(u)$ channels; the $q g$ channels
    were stable down to $p_T = 6$ MeV. The pin serves them within
    $9.3 dot 10^(-9)$ of the reference, where `6ba4b53` was up to
    $3.4 dot 10^(-7)$ off, within MadLoop's estimate (@pin6ba, @pine4f).
  - *The earlier setup.* The next items were found with the $b$ and $t$
    quarks at $10^4$ GeV, before the switch to their exclusion; they
    explain why it was made.
  - *What TIRust refuses there.* In both precisions it refuses the Coulomb
    triangle, and the Coulomb boxes and pentagons with the jet attached.
    MadLoop returns code `4x0` with accuracy 1, and its $c_1$ misses $-2 C_F$
    or $-C_F\/2$ of the Born. The pole prediction `ONIA_IR_POLES` agrees with
    the reference at these points.
  - *With TIRust 08edee3* (in PR \#56, now in the pin) all 34 such points are served,
    and most agree with the reference. At the softest ones the double-precision
    result is wrong, while MadLoop's tests report an accuracy of $10^(-8)$ to
    $10^(-12)$. For $g g -> Upsilon g$ at $sqrt(s) = 9.51$ GeV (a 10 MeV gluon),
    $c_0 = -333.247$ against $-335.116$. Quadruple precision (`CTModeRun = 4`)
    gives the reference value.
  - *The cause is MadLoop's, not TIRust's.* Substituting all of TIRust's
    arrays with their quadruple-precision values leaves the error unchanged.
    The cause is the R2 counterterms of the gluon self-energy with the $b$ and
    $t$ quarks:
    - with the $10^4$ GeV masses that decouple these quarks here, the terms
      carry $M^2 approx 10^8$;
    - they multiply current contractions that vanish exactly;
    - they leave double-precision rounding, enhanced by the soft gluon.
  - *Scaling with the mass.* The error scales with $M^2$. For
    $g g -> J\/psi thin g$ at $sqrt(s) = 3.1015$ GeV it is:
    - 22% with $m_b = m_t = 10^4$ GeV;
    - $5 dot 10^(-3)$ with $10^3$ GeV;
    - $1.7 dot 10^(-4)$ with the physical masses.
    MadLoop's default stability test (reversing the loop direction) varies
    only the loop part, not the counterterm amplitudes.
  - *The fix: an estimate of the counterterm rounding.* Bound-state outputs
    now add to the double-precision accuracy an estimate of the rounding of
    the counterterm interference: $epsilon sqrt(sum t^2) \/ |c_0|$, over its
    terms $t$.
    - This bounds the real error at every point of the comparison (by 40 to
      $6 dot 10^3$).
    - It costs one multiplication per term.
    - A point beyond `MLStabThres` is rescued in quadruple precision, which
      computes the counterterms in quadruple precision too.
    - With the $10^4$ GeV $b$ and $t$, the four soft points are rescued, and
      every point and polarisation is right (Table 5).
    - With physical masses only the 3.1015 GeV point is rescued (its
      double-precision error is $1.7 dot 10^(-4)$); the other accuracies stay
      near $10^(-9)$.
  - *Rotations are not enough.* MadLoop's rotation of the point
    (`NRotations_DP = 1`, a permutation of the axes) catches the worst point,
    but not the transverse $J\/psi$ alone there, which stays 33% off. It also
    costs about +50% per point. Bound-state outputs leave it at MadLoop's
    default, 0.
]

*$J\/psi$ polarisation.* `Jpsi_double_cs_NEW` gives the virtual of the
transverse and the longitudinal $J\/psi$ in the helicity frame of the
partonic centre-of-mass frame. MadLoop restricts a bound state to chosen
$J_z$ with `ONIA_SELECT_JZ`. Its $J_z$ is the helicity in the frame of the
momenta, here that same frame. Below, T is $J_z = plus.minus 1$ and L is
$J_z = 0$, each in units of its own Born.

#let pol-label = (T: [transverse ($J_z = plus.minus 1$)], L: [longitudinal ($J_z = 0$)], all: [sum])
#figure(caption: [$g g -> J\/psi thin g$ per polarisation against the direct evaluation of `Jpsi_double_cs_NEW` (largest relative deviation of $c_0$, absolute of $c_1$, each in units of its own Born):
- MadLoop with the old pin `1c130a81` at the points it reports stable;
- MadLoop with TIRust 08edee3 in forced quadruple precision (`CTModeRun = 4`) at all 16 points, including the soft ones;
- the same with MadLoop's stability checks, before the counterterm estimate ("08edee3 before": every point reported stable, code 213) and with it ("now": the soft points rescued in quadruple precision, codes #mgp.at(0).ct_codes.map(str).join("/")).])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, right),
    [Polarisation], [Born ratio], [1c130a81: stable], [$c_0$ dev.], [$c_1$ dev.], [08edee3 QP: $c_0$, $c_1$ dev.], [08edee3 before: $c_0$ dev.], [now: $c_0$ dev.],
    ..mgp.map(c => (pol-label.at(c.pol), [#fixed(c.born_ratio.at(0), 9)–#fixed(c.born_ratio.at(1), 9)],
      [#c.stable/#c.npoints], dev-cell(c.pin_fin, target: 1e-5), sci(c.pin_c1),
      [#sci(c.qp_fin), #sci(c.qp_c1)],
      table.cell(fill: acc-fill(c.dp_fin, 1e-5))[#sci(c.dp_fin)],
      dev-cell(c.ct_fin, target: 1e-5))).flatten()))
] <tab:jpsipol>

The longitudinal Born is suppressed, so its double-precision value carries
MadLoop's rounding of $10^(-7)$ relative to it; in quadruple precision every
polarisation agrees to $3 dot 10^(-12)$. The red column is the double-precision
rounding of the R2 counterterms of the $10^4$ GeV $b$ and $t$ quarks at the soft
points (above): at $sqrt(s) = 3.1015$ GeV the longitudinal $c_0$ was off by 440%
while reported stable. With the counterterm estimate every point is right.
Those soft points are rescued in quadruple precision.

= P-wave bound states <pwave>

The $2 -> 1$ P-wave processes run on the pin `e4f03f1` at 100 saved points
(`tools/onia_loop_validate.py --cases pwave`, `data/raw/pwave/validate_pwave21.json`,
at `e88930756f`); the $2 -> 2$ ones on TIRust 48958d1 (in huashengshao/TIRust PR \#56, stacked on
\#47 and \#55; these PRs are in the pin since `6ba4b53`, @pin6ba; rerun on `e4f03f1`
in @pine4f). 48958d1 serves every integral
of the $2 -> 1$ processes at zero relative momentum, including the Coulomb box
with its gluon line doubled. Earlier revisions refuse that box, and the point is
then reported unstable (`H = 4`). The settings are $mu = M = 2 m_c = 3.1$ GeV,
$n_l = 3$, four points per $2 -> 2$ process (2 → 1: the rest frame and longitudinal
boosts), in units of the Born times $alpha_s\/2pi$, with the literature values
converted by section B.5 of `research/literature.md`.

#block(breakable: false)[#figure(caption: [P-wave $2 -> 1$ processes against the literature: "dev." is the largest deviation over the points (relative for $c_0$, absolute for the poles), green within $10^(-8)$, or $10^(-7)$ for the 8-digit $gamma g$ values; "poles" is the largest deviation of $c_1$, $c_2$ from the prediction of `ONIA_IR_POLES`, whose $P -> S$ term is given in the last column.])[
  #tstyle(table(columns: (auto, 1fr, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, left, right, right, right, right, right, right, center),
    [Process], [Reference], [$c_0$ ref.], [$c_0$ MadLoop], [$c_1$, $c_2$], [dev.], [poles], [$P -> S$], [stable],
    ..pw.two_one.map(c => (lbl(c), text(7pt, eval(c.source, mode: "markup")), dec(c.reference.at(0), 8),
      dec(c.finite, 8), [#dec(c.single, 4) #linebreak() #dec(c.double, 4)],
      dev-cell(c.max_deviation, target: c.target), dev-cell(c.max_pole_deviation, target: 1e-9),
      if calc.abs(c.ps_term.at(0)) < 1e-12 and calc.abs(c.ps_term.at(1)) < 1e-12 [0] else [#dec(c.ps_term.at(0), 6)],
      [#c.stable/#c.npoints])).flatten()))
] <tab:pwave>]

*The $P -> S$ pole.* A soft gluon turns a P-wave state into the S-wave states
$S'$ of colour $C'$: $P^((1)) -> S^((8))$, and $P^((8)) -> S^((1)), S^((8))$
(arXiv:2402.19221, appendix B). Their amplitudes are the values of the Born
amplitudes at $q = 0$ with the spin projectors of $S_z = J_z - L_z$, and
`loop_onia.pwave_soft_current` generates their colour. The single pole the
transitions add to the virtual has three parts:
- *Cross vectors,* $chevron.l P|T_k dot Q_"eff"|S' chevron.r$ of the coloured
  legs $k$. For equal masses, $Q_"eff" = 2 (T_Q - T_(overline(Q)))$, the
  derivative of the heavy quarks' soft functions in $q$.
- *Self term,* $-2\/(3 P^2) sum_(S') C_"eff" (S') thin g_(mu nu) M^(mu nu)(S')$,
  quadratic in the $S'$ amplitudes.
- *LDME counterterm,* $-8\/(m_Q m_(overline(Q))) sum_(S') c_(S') M(r_(S'))$, the
  pole absorbed into the long-distance matrix element of $S'$.

`ONIA_PW_SOFT_POLE` (MadLoop) and `getpoles_onia` (`onia_fks`) compute this
pole each by itself, without the self term and the LDME counterterm (below,
unequal constituent masses). For equal masses the self term and the LDME counterterm cancel. The cross vectors
vanish by colour conservation when the bound state has a single coloured
partner, as in $e^+ e^- -> c overline(c)[P^((8))] thin g$, or when every $S'$ Born
vanishes, as in the $2 -> 1$ processes but $g g -> c overline(c)[""^1 P_1^((8))]$.

#block(breakable: false)[#figure(caption: [The poles of $2 -> 2$ P-wave processes against the prediction, TIRust 48958d1 ($g g -> chi_(c 0) thin g$: 370b632), four points at the given $sqrt(s)$: the range of $c_1$ over the points, the range of the $P -> S$ term of the prediction, and the largest deviation of $c_1$, $c_2$ from the prediction (green within $10^(-8)$). The finite parts have no reference.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, center),
    [Process], [$sqrt(s)$ (GeV)], [$c_2$], [$c_1$], [$P -> S$ term], [poles dev.], [stable],
    ..pw.two_two.map(c => (lbl(c), fixed(c.energy, 0), dec(c.double, 4),
      [#dec(c.single_range.at(0), 4) … #dec(c.single_range.at(1), 4)],
      if calc.abs(c.ps_term.at(0)) < 1e-9 and calc.abs(c.ps_term.at(1)) < 1e-9 [0 (≤ #sci(calc.max(calc.abs(c.ps_term.at(0)), calc.abs(c.ps_term.at(1)))))]
      else [#dec(c.ps_term.at(0), 2) … #dec(c.ps_term.at(1), 2)],
      dev-cell(c.max_pole_deviation, target: 1e-8), [#c.stable/#c.npoints])).flatten()))
] <tab:pwave22>]

#box-note[
  - *Derivative.* At a relative momentum $q_0 != 0$, where every integral is
    an ordinary one, the dual derivative, doubled lines included, agrees with
    finite differences: 2e-14 to 7e-13 on the finite parts of
    $u overline(u) -> "Ps"[""^3 P_1]$, $gamma gamma -> chi_(c 0)$ and
    $g g -> chi_(c 0)$, in double and in quadruple precision
    (`research/pwave_fd`).
  - *Quadruple precision.* It agrees with double precision to
    $10^(-14)$–$4 dot 10^(-13)$. A rescue forced by a tight `MLStabThres`
    returns code 323.
  - *Refused integrals.* When TIRust refuses an integral with a doubled
    line, the point is reported unstable in every `CTModeRun` mode, with a
    warning. TIRust 48958d1 serves $u overline(u) -> chi_(c 0) g$ and
    $g u -> chi_(c 0) u$, but not the doubled-gluon pentagons of
    $g g -> chi_(c 0) g$ (equal-mass heavy bubbles at zero momentum with
    raised powers). TIRust 370b632 (in PR \#56, now in the pin)
    serves them: every point stable (code 213), the poles as predicted to
    $1.3 dot 10^(-9)$, the finite parts equal to forced quadruple precision
    within $4 dot 10^(-12)$, at 0.9 s per point.
]

== An S-wave and a P-wave state: $e^+ e^- -> J\/psi thin chi_(c J)$ <sp>

#let sp = pw.at("sp", default: ())
#let spx = pw.at("sp_exact", default: ())
#let sp-dp(c) = c.modes.at("-1")
#let sp-qp(c) = c.modes.at("4")
#let sp-lbl(c) = text(8.4pt, font: "Libertinus Serif", $J\/psi thin chi_(c #c.J)$)
A process may have one P-wave state together with S-wave states.
$e^+ e^- -> J\/psi thin chi_(c J)$ ($J = 0, 1, 2$; photon exchange only, no QED
fragmentation) has a published one-loop reference. The $b$ and $t$ quarks are
excluded from the loops (`/ t t~ b b~`), the limit $m_b, m_t -> infinity$ of
the references.
- *Its NLO correction is the virtual alone.* The final state is exclusive.
- *The virtual is UV and IR finite.* The S-wave $J\/psi$ removes the
  non-factorisable soft exchange of the P wave, so `ONIA_IR_POLES` predicts
  zero poles.
- *Wang, Ma and Chao* (arXiv:1107.2646) give the NLO cross sections in closed
  form.
- *Dong, Feng and Jia* (arXiv:1107.4351) give the helicity amplitudes and the
  cross section of each helicity. Both papers agree with each other and
  correct the earlier $K = 2.8$ for $chi_(c 0)$.

Born and virtual have the form $alpha + beta cos^2 theta$ (one photon), so
four Gauss–Legendre nodes in $cos theta$ give the exact angular average of the
finite part, $chevron.l c_0 chevron.r = integral B c_0 \/ integral B$.

The references are in the $n_f = 4$ scheme with the charm active. In
MadLoop's scheme ($n_l = 3$, charm decoupled) the average is
$2 (A_J + 2 T_F\/3 ln(mu^2\/m_c^2))$, where
$sigma_"NLO" = sigma_"LO" (1 + alpha_s A_J\/pi)$ (`research/literature.md`,
C.6).

The closed form is converted mechanically from the paper's LaTeX source
(`research/pwave_fd/psi_chic_ref.py`). It reproduces:
- the K factors of both papers, e.g. 1.573, 0.911 and 0.784 at $mu = 2 m_c$
  against 1.57, 0.91 and 0.78;
- the LO ratios between the $J$ to all digits.

The settings are $sqrt(s) = 10.58$ GeV, $m_c = 1.5$ GeV and $mu = 2 m_c$,
with TIRust 08cca00 (huashengshao/TIRust\#58, stacked on \#56, now in the
pin). The old pin `1c130a81` had no raised powers, and MadGraph refused the
P-wave output with it; the pins since `6ba4b53` have them (@pin6ba).

#block(breakable: false)[#figure(caption: [The angular average of the finite part against Wang, Ma and Chao, in double precision with MadLoop's stability test (`CTModeRun` −1, threshold $10^(-3)$; every node returns 213) and in quadruple precision (`CTModeRun` 4; 120). "dev." is relative, green within $10^(-6)$ in double precision, MadLoop's accuracy estimate ("acc.", the largest over the nodes) when that is larger, and within $10^(-12)$ in quadruple precision. "poles" is the largest $|c_1|$, $|c_2|$ over the nodes in double (top) and quadruple precision; the prediction is 0.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    column-gutter: 3pt,
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, right, right),
    [$e^+ e^- ->$], [$chevron.l c_0 chevron.r$ ref.], [DP], [dev.], [acc.], [QP], [dev.], [poles], [s/pt DP, QP],
    ..sp.map(c => (sp-lbl(c), dec(sp-dp(c).c0_reference, 8), dec(sp-dp(c).c0, 8),
      table.cell(fill: acc-fill(sp-dp(c).c0_relative_deviation, calc.max(1e-6, sp-dp(c).max_accuracy)))[#sci(sp-dp(c).c0_relative_deviation, d: 2)],
      sci(sp-dp(c).max_accuracy), dec(sp-qp(c).c0, 8),
      table.cell(fill: acc-fill(sp-qp(c).c0_relative_deviation, 1e-12))[#sci(sp-qp(c).c0_relative_deviation, d: 2)],
      [#sci(sp-dp(c).max_pole) #linebreak() #sci(sp-qp(c).max_pole)],
      [#fixed(sp-dp(c).ms_per_point / 1000, 2) #linebreak() #fixed(sp-qp(c).ms_per_point / 1000, 1)])).flatten()))
] <tab:sp>]

#block(breakable: false)[#figure(caption: [Helicity content. $lambda = lambda_(J\/psi) - lambda_chi$: $lambda = 0$ goes with $sin^2 theta$ and $|lambda| = 1$ with $1 + cos^2 theta$. The LO share of $lambda = 0$ is compared with the helicity amplitudes of Dong et al. (their eq. (3.3)). The coefficient $A$ of each group ($n_f = 4$, units of $alpha_s\/pi$) is compared with their table 2, which has two to three digits; the MadLoop value is from quadruple precision.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, right),
    [$e^+ e^- ->$], [LO share $lambda = 0$], [Dong et al.], [dev.], [$A(lambda = 0)$], [Dong et al.], [$A(|lambda| = 1)$], [Dong et al.],
    ..sp.map(c => (sp-lbl(c), dec(sp-qp(c).lo_shares.at(0), 8), dec(sp-qp(c).lo_shares_reference.at(0), 8),
      dev-cell(sp-qp(c).lo_share_deviation, target: 1e-12),
      dec(sp-qp(c).group_A_nf4.at(0), 3), dec(sp-qp(c).group_A_dfj_table2.at(0), 2),
      dec(sp-qp(c).group_A_nf4.at(1), 3), dec(sp-qp(c).group_A_dfj_table2.at(1), 2))).flatten()))
] <tab:sphel>]

#box-note[
  - *Poles.* Both poles vanish, as predicted: at most
    #sci(calc.max(..sp.map(c => sp-dp(c).max_pole))) in double precision and
    #sci(calc.max(..sp.map(c => sp-qp(c).max_pole))) in quadruple precision.
  - *Double precision.* Every node is stable (code 213), and the averages are
    within #sci(calc.max(..sp.map(c => sp-dp(c).c0_relative_deviation))) of the
    reference. Per node, double precision differs from quadruple precision by
    up to $4.5 dot 10^(-7)$ ($chi_(c 1)$). MadLoop's loop-reversal estimate is
    within a factor 5 of that, sometimes below it.
  - *Quadruple precision.* The averages agree with the closed form to
    #sci(calc.max(..sp.map(c => sp-qp(c).c0_relative_deviation))). With momenta
    exact in binary64 (`psi_chic.py --exact`, $sqrt(s) = 18.5$ GeV) they agree to
    #sci(calc.max(..spx.map(c => sp-qp(c).c0_relative_deviation))).
  - *The two quadruple-precision directions* (`CTModeRun` 4 and 5) are identical
    bit for bit, so the rescue's accuracy estimate is 0. MadLoop rounds each
    loop group to double precision before the sum, and both directions round
    alike.
  - *Helicities.* The LO shares equal the helicity amplitudes of Dong et al. to
    $2 dot 10^(-15)$. Their table's NLO corrections agree within its rounding.
]

#let qf = pw.at("qp_floor", default: (:))
#block(breakable: false)[#figure(caption: [The floor of quadruple precision against the masses of the $b$ and $t$ quarks (`research/pwave_fd/qp_floor.py`, `CTModeRun` 4).
- "parts" is the largest over the nodes of $(|"counterterms"| + sum |"loop group"|) \/ |"total"|$.
- "rounded" is MadLoop's angular average, with every loop group rounded to double precision.
- "QP sum" adds the same loop groups in quadruple precision (a patch of the output).
- For $chi_(c 2)$, both are compared with the reference. For $J\/psi thin eta_c$ the last column is the difference between the two.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right),
    [$m_b$, $m_t$ (TeV)], [$chi_(c 2)$: parts], [rounded], [QP sum], [$J\/psi thin eta_c$: parts], [rounded − QP sum],
    ..range(qf.at("chic2", default: ()).len()).map(i => {
      let a = qf.chic2.at(i)
      let b = qf.at("etac", default: ()).at(i, default: none)
      (fixed(a.m_b / 1000, 0) + ", " + fixed(a.m_t / 1000, 0), sci(a.max_cancellation), sci(a.dev_madloop), sci(a.dev_qp_sum),
       if b == none [—] else { sci(b.max_cancellation) }, if b == none [—] else { sci(b.rounding_average) })
    }).flatten()))
] <tab:qpfloor>]

*Heavy quarks instead of their exclusion.* The first runs decoupled $b$ and
$t$ by giving them masses of 10 and 100 TeV, as the $e^+ e^-$ rows of
@analytic did before.
- *The floor.* Quadruple precision then stopped at $10^(-8)$–$10^(-7)$.
- *Where it comes from.* The counterterms and loop groups of the heavy quarks
  grow like $M^2$ and cancel to $10^(-9)$ of their size (@tab:qpfloor). MadLoop
  stores every loop group as a double-precision number (`LOOPRES`; in the
  quadruple-precision passes, `MP_TIRUST_LOOP` rounds it). The result
  therefore keeps $10^(-16)$ times the size of the parts.
- *Summed in quadruple precision* (a patch of the output), the averages agree
  with the reference up to the decoupling remainder of the heavy quarks, which
  falls like $1\/M^2$: $3 dot 10^(-11)$ with both quarks at 100 TeV.
- *Exact momenta* (`psi_chic.py --exact`) kept the floor, so the momenta were
  not the cause.
- *With physical masses* ($m_b = 4.75$, $m_t = 173$ GeV), the parts are
  $2.7 dot 10^3$ times the total, and the rounding is $10^(-12)$.
- *Excluded from the loops*, the quarks leave no such cancellation
  (@tab:sp).

== Two P-wave states <twopw>

#let tp1(e) = e.at("1")
#let tp2(e) = e.at("2")
With two P-wave states the IR pole has three parts
(`research/two_pwave/README.md`):
- the colour-linked Born of the coloured legs, as for S waves;
- the $P -> S$ term of each state (@pwave), taken with the other state still a
  P wave;
- *the dipole-dipole exchange* between the two pairs. A soft gluon turns both
  P waves into S waves at once.

The third part is the one He, Kniehl and Wang (HKW, arXiv:1809.07993) found
NRQCD cannot absorb. Its cure is a set of new eight-quark operators.
`ONIA_IR_POLES` predicts all three parts, and `ONIA_NRQCD_CT` gives the MS-bar
counterterm of the eight-quark operators.

The virtual needs TIRust integrals with two dotted or one tripled
propagator, at the thresholds of both pairs. TIRust 4f1b06c serves them; it
is in TIRust's main branch (PR \#58) and in the pins since `6ba4b53`. It ran with the
bridge patch v9; the tables of this section use it. The pins serve these
processes with MadGraph's own bridge (@pin6ba, @pine4f). TIRust
da7902b with the bridge patch v16, both in the pin `e4f03f1`, also serves the
rank-7 pentagons of a process with a jet; @twopw16 has the processes run on it, which cover every
colour assignment of the two states, and the rerun of @tab:gg2p.

No one-loop finite part of a process with two P-wave states is published.
HKW give the poles of the soft real emission in $e^+ e^- -> c overline(c)[""^3 P_(J_1)^((8))] + c overline(c)[""^3 P_(J_2)^((1))] + g$
(their eq. (5)) and the soft integral behind it (their eq. (8)). The
derivation (`research/two_pwave`) checks both:
- *Eq. (8).* Its kernel functions $f_1(omega)$, $f_2(omega)$ agree with a
  direct evaluation of the soft integral to #sci(two.kernel.f1_f2_vs_direct),
  for $1.001 <= omega <= 100$.
- *Eq. (5).* It is recomputed from tree amplitudes written from scratch
  (@tab:hkw).

#block(breakable: false)[#figure(caption: [He, Kniehl and Wang's eq. (5) recomputed, as ratios to HKW. "self" is $sigma_1$ and $9 sigma_2$, every $J_2$ (the worst). Its colour-octet and singlet short-distance factors agree too, except the $""^3 P_1$ one, which is $r^2$ times HKW's (the column). $sigma_3$, the dipole-dipole term, is given as the ratio to HKW's printed value: for $J_2 = 1$ with HKW's $T$ polynomial divided by $r^2$. "total" is $sigma_1 + 9 sigma_2 + sigma_3$ against a brute-force angular integral of the whole soft emission (the worst $J_2$).])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right, right, right, right),
    [$sqrt(s)$ (GeV)], [$m_c$], [$omega$], [self], [$""^3 P_1$ SDC $\/ r^2$], [$sigma_3$, $J_2 = 0$], [$J_2 = 1$], [$J_2 = 2$], [total],
    ..two.eq5.map(e => (fixed(e.sqrts, 1), fixed(e.mc, 2), fixed(e.w, 2), dec(1 + e.self_terms, 9), dec(e.sdc_p1_over_r2, 9),
      dec(e.sigma3.at("0"), 9), if e.sigma3.at("1") == none [—] else { dec(e.sigma3.at("1"), 9) }, dec(e.sigma3.at("2"), 9),
      if e.brute_force == none [—] else { dec(1 + e.brute_force, 9) })).flatten()))
] <tab:hkw>]

The comparison establishes:
- *What is reproduced exactly.* $sigma_3$ has HKW's dependence on
  $r = 2 m_c\/sqrt(s)$ for every $J_2$, and $sigma_1$, $9 sigma_2$ are HKW's.
  This confirms the kernel, its normalisation and the colour and spin
  structure of the dipole-dipole term.
- *Three apparent misprints in HKW's eq. (5).* Their $sigma_3$ is 4 times
  smaller than what their own $sigma_1$, $sigma_2$ imply. For $J_2 = 1$, one
  power of $r^2$ is misplaced in $sigma_2$ and in the $T$ polynomial of
  $sigma_3$.
- *Their conclusion stands:* none of these misprints removes the uncancelled
  pole.

MadLoop's virtual is a full one-loop calculation, independent of the
prediction. For $e^+ e^- -> chi_(c 0) thin h_c$, the whole pole is the
dipole-dipole exchange: both states are colour singlets, and the $P -> S$
terms are colour forbidden. The reference column is that term evaluated from
the derivation's own tree amplitudes, with no MadLoop code.

#block(breakable: false)[#figure(caption: [$e^+ e^- -> chi_(c 0) thin h_c$, $m_c = 1.55$ GeV: the 1/ε coefficient per Born times $alpha_s\/2pi$, computed in double precision (`CTModeRun` 1; the reversed loop, 2, in the next column), against the prediction of `ONIA_IR_POLES` and against the derivation's reference. The 1/ε² is 0, as predicted, to the given value. The finite part is at the driver's default scale.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right, right, right, right),
    [$sqrt(s)$, pt], [$c_1$ MadLoop], [dev. (1, 2)], [prediction], [reference], [pred. − ref.], [$|c_2|$], [$c_0$], [QP $c_1$ dev.],
    ..two.ee.map(e => ([#fixed(e.energy, 2), #e.point], dec(tp1(e).single, 10),
      [#sci(tp1(e).single_dev), #sci(tp2(e).single_dev)], dec(tp1(e).predicted, 10),
      if e.reference == none [—] else { dec(e.reference, 10) },
      if e.reference == none [—] else { sci(e.predicted_vs_reference) },
      sci(calc.max(tp1(e).double_dev, tp2(e).double_dev)), dec(tp1(e).finite, 6),
      if e.at("4", default: none) == none [—] else { sci(e.at("4").single_dev) })).flatten()))
] <tab:ee2p>]

#box-note[
  *Frames* (2026-12-03, pin `6ba4b53`, `research/two_pwave/frames.py`,
  `research/two_pwave/data/frames_ee_chic0_hc.json`; $Z$, $b$, $t$ excluded
  from the loops). Four centre-of-mass points at 10.58 GeV, with
  $mu = sqrt(s)$, were evaluated in five frames: the points themselves, a
  generic rotation, a boost along $z$ with rapidity 1.2, a generic boost, and
  that boost after the rotation.
  - *Quadruple precision* (`CTModeRun` 4, one point): the Born, the finite
    part and both poles agree across the frames to $5.6 dot 10^(-15)$.
  - *Double precision* (`CTModeRun` 1): the Born agrees to $5 dot 10^(-15)$,
    the finite part to $2 dot 10^(-9)$, and the 1/ε to $1.4 dot 10^(-7)$ (the
    $z$ boost). In each frame the 1/ε deviates from the prediction of
    `ONIA_IR_POLES` by as much as it does from the first frame, so the spread
    is the rounding of the boosted double precision, not a frame dependence.
]

#block(breakable: false)[#figure(caption: [$g g -> chi_(c 0) thin chi_(c 0)$ (all three parts of the pole) with TIRust 4f1b06c, at the points of `qp_check.py` (seed 1, the same angles at every energy; point 1 is 9.7° from the beam): the relative deviation of the computed 1/ε from the prediction in both loop directions, the largest deviation of the 1/ε² from −6, the finite part per Born $alpha_s\/2pi$, the agreement of the two directions, and the return code and accuracy estimate of MadLoop's stability test at its default threshold $10^(-3)$.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right, center, right),
    [$sqrt(s)$, pt], [$c_1$ prediction], [dev. (1, 2)], [$c_2 + 6$], [$c_0$], [1 vs 2], [code], [acc.],
    ..two.gg.map(e => ([#fixed(e.energy, 0), #e.point], dec(tp1(e).predicted, 6),
      [#sci(tp1(e).single_dev), #sci(tp2(e).single_dev)], sci(calc.max(tp1(e).double_dev, tp2(e).double_dev)),
      dec(tp1(e).finite, 4), sci(e.finite_directions), str(e.at("-1").code), sci(e.at("-1").accuracy))).flatten()))
] <tab:gg2p>]

#box-note[
  - *Double precision.* Every point is served. Up to 20 GeV the poles are as
    predicted to $10^(-8)$. At 50 GeV they agree to $10^(-5)$ at point 0; at
    point 1 the 1/ε nearly cancels (0.20 per Born) and is off by
    $1.6 dot 10^(-4)$. The stability test calls both stable (code 213), with
    accuracy estimates of that size. At 200 GeV double precision loses the
    poles at both points (at point 0 the Born is $2 dot 10^(-14)$ of its size
    at small angles). The quadruple-precision rescue restores them to
    $lt.eq 2 dot 10^(-11)$ (code 323, about 80 minutes per point).
  - *Quadruple precision.* At 20 GeV, point 0 (TIRust 08cca00, whose
    raised-power integrals 4f1b06c reproduces bit for bit), the 1/ε is as
    predicted to $1.4 dot 10^(-14)$. The forward point:
    #two.gg_qp.map(e => [#fixed(e.energy, 0) GeV #sci(e.single_dev)]).join(", ").
    A quadruple-precision pass takes about 75 minutes, 96% of it in MadLoop's
    binary128 numerator.
  - *Earlier TIRust revisions.* The forward point failed from 20 GeV on with
    08cca00, and earlier revisions gave wrong tensors at every point
    (`research/two_pwave/FIXTURES.md`).
]

=== The finite part against finite differences <fd2>

No finite part is published, but the virtual can be checked against itself
away from threshold (`research/pwave_fd`, `fd2_patch.py`,
`pw2_fd_driver.f`). At relative momenta $q_(0 1), q_(0 2) != 0$ of the two
pairs every loop integral is an ordinary one, and the mixed derivative that
MadLoop's duals give, with the doubled, tripled and two doubled lines and the
counterterms, must equal the mixed central difference of the virtual at
$q_(0 1) plus.minus h e_1$, $q_(0 2) plus.minus h e_2$ with the same frozen Born
weights (Richardson with $h$ and $h\/2$, summed over two directions $e$
perpendicular to each $q_0$). The bound states have the masses
$2 sqrt(m^2 + q^2)$, so every leg stays on its mass shell. All loop groups
are compared; the first version of the check (TIRust 59aee45) had to leave
out the pentagons, and found the rank bug of the two-P-wave polynomial
routines (the tripled and two doubled terms of the boxes were dropped). For
$g g -> chi_(c 0) thin chi_(c 0)$ the check is not feasible this way: at these
relative momenta its first dual evaluation had not finished after 35 minutes,
and a step needs 34 evaluations.

#figure(caption: [The mixed dual derivative of the two-P-wave virtual against mixed central differences, $sqrt(s) = 10.58$ GeV, $q_(0 1) = (0.3, 0.2, 0.4)$, $q_(0 2) = (-0.25, 0.35, 0.15)$ GeV, $mu_R = sqrt(s)$, double precision (`CTModeRun` 1): the relative difference of the finite part and of the 1/ε and 1/ε² coefficients at each step $h$, and the return code of the dual derivative. Below about $4 dot 10^(-3)$ GeV the rounding of the second difference grows like $1\/h^2$ (the parts of the virtual are far larger than its total); above, the difference is the floor of the double-precision finite differences. On the former pin `6ba4b53` TIRust refuses pentagons with raised powers at these points (code 410), so that the dual derivative misses them. This check was not repeated on `e4f03f1`.])[
  #tstyle(table(columns: 7,
    stroke: tstroke, fill: thead-fill, align: (left, left, right, right, right, right, center),
    [Process], [TIRust], [$h$ (GeV)], [finite part], [1/ε], [1/ε²], [code],
    ..two.fd2.map(e => e.runs.map(r => (
      lbl(e),
      raw(e.tirust), sci(r.h, d: 1),
      sci(r.reldiff.at(0)), sci(r.reldiff.at(1)), if r.reldiff.at(2) == 0 [—] else { sci(r.reldiff.at(2)) },
      str(r.dual2_code)))).flatten()))
] <tab:fd2>

=== The manuscript's appendix B <appb>

#let ab = two.appb
The two-P-wave manuscript (`Manuscript/Quarkonium_FKS/JHEP_2Pwave`,
app. B, eq. (B.2)) gives the poles of the one-loop matrix element of any
process with two quarkonia. Its normalisation,
$alpha_s\/(2pi) thin (4pi)^epsilon\/Gamma(1-epsilon)$ at $Q_"ES" = mu$, is
MadLoop's. `ONIA_IR_POLES` evaluates the same expression, part by part:
- *Lines 1–4: the quarkonia as point-like particles.* A colour octet counts
  as a massive particle of mass $M$. These are the Catani–Dittmaier–Trócsányi
  terms of the colour-linked Borns, as for S waves, and hold all the double
  poles.
- *Lines 4–5: the monopole-dipole term of each P-wave state.* The other state
  is a spectator, still a P wave. `ONIA_PW2_SOFT_TERM` evaluates it, with the
  same kernels for massless and massive legs. Like eq. (B.2), it has no self
  term (since the fix below).
- *Line 6: the dipole-dipole term.* `ONIA_PW2_DIPOLE_DIPOLE` computes
  $4\/(M_1 M_2) thin "Re"{[f_1^c g_(mu nu) + f_2^c v_(2,mu) v_(1,nu)] cal(M)_V^(mu nu)}$.
  This includes the imaginary parts of $f^c_(1,2)$, which vanish for $2 -> 2$
  processes. Here they are $lt.eq$ #sci(calc.max(..ab.terms_gg.map(r => calc.max(calc.abs(r.im_z.at(0)), calc.abs(r.im_z.at(1))))))
  per Born.

*Unequal constituent masses: the difference this comparison found, now
fixed* (@tab:appb-bc). Eq. (B.2) has no self-like pole for any masses.
`ONIA_IR_POLES` used to add the self term and the LDME counterterm of
arXiv:2402.19221, app. B, with the coefficient $8\/(m_Q m_(overline(Q)))$;
they cancel only for equal masses. Three $B_c$ P waves decided which is
right, in $e^+ e^- -> B_c thin b thin overline(c)$ ($m_c = 1.55$,
$m_b = 4.7$ GeV), where the S-wave daughter Borns do not vanish:
- *The virtual has no self-like pole.* MadLoop's computed 1/ε equals the
  prediction without the self term and the LDME counterterm to
  $lt.eq$ #sci(calc.max(..ab.unequal.map(u => u.max_dev_no_self))), in both
  loop directions. With them, `ONIA_IR_POLES` was off by
  #sci(calc.min(..ab.unequal.map(u => u.dev_predicted.at(0))))–#sci(calc.max(..ab.unequal.map(u => u.dev_predicted.at(1)))).
  Eq. (B.2) is right. `ONIA_IR_POLES` (`ONIA_PW_SOFT_POLE`,
  `ONIA_PW2_SOFT_TERM`) now drops the two terms and matches the regenerated
  outputs to $lt.eq$ #sci(calc.max(..ab.unequal.map(u => u.fixed.max_dev))) (last
  column). For equal masses the computed virtual is unchanged, bit for bit,
  in the 16 one-P-wave cases of `pw_check.py`. Their predictions change
  only where the two terms were large: in the $2 -> 2$ cases at 1000 GeV
  each was up to $2.6 dot 10^7$ per Born, and their cancellation had left
  up to $8 dot 10^(-6)$ in the 1/ε.
- *The manuscript's $kappa_h = 2 M_h^2\/(m_Q m_(overline(Q)))^2$* (footnote of
  its sect. 5.1) cancels the self term for the transitions to or from a
  colour singlet, to rounding. It does not for the octet-to-octet
  transition of an octet state, where up to
  #calc.round(calc.max(..ab.unequal.map(u => u.self_ldme_kappa_by_daughter.at("88", default: 0))), digits: 1)
  per Born is left. With the $C_"eff"$ of arXiv:2402.19221, that transition
  needs $kappa_h (14\/5 - 36 m_Q m_(overline(Q))\/(5 M_h^2))$, which is
  $kappa_h$ only for equal masses.
- *Dual spinors, also fixed.* MadLoop's point improvement gives the
  incoming $e^-$ of these $2 -> 3$ points $p_x, p_y tilde 10^(-16)$ while
  $p_0 + p_z = 0$. The dual spinors of `aloha_functions_dual.f` then took the
  dual square root of 0, whose derivative part is NaN, and every P-wave
  weight of the loop became NaN (code 410); the first runs had the
  improvement off (`ImprovePSPoint` $-1$). The spinors now take that square
  root only where $p_0 + p_z > 0$, and set it to 0 for a momentum along
  $-z$, as HELAS does (it was left unset there). With the improvement on,
  every point is served and gives the same 1/ε. The $2 -> 1$ and $2 -> 2$
  processes of this report never reached that branch.

#block(breakable: false)[#figure(caption: [P waves with unequal constituent masses, $e^+ e^- -> B_c thin b thin overline(c)$ (`research/pwave_fd/unequal_mass.py`; $sqrt(s) = 20$ and 30 GeV, two points each, `CTModeRun` 1 and 2): the relative deviation of the computed 1/ε from the prediction without the self term and LDME counterterm (eq. (B.2)) and from `ONIA_IR_POLES`, the size of those two terms per Born times $alpha_s\/2pi$, and what is left of them per daughter transition with the manuscript's $kappa_h$ in place of $8\/(m_Q m_(overline(Q)))$; these with the outputs before the fix and the point improvement off. The last column: the regenerated outputs after both fixes, point improvement on, against the fixed `ONIA_IR_POLES`. The 1/ε² is 0.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, left, right),
    [state], [points], [vs. eq. (B.2)], [vs. old `ONIA_IR_POLES`], [self + LDME], [left with $kappa_h$], [fixed],
    ..ab.unequal.map(u => (eval(u.label, mode: "math"), [#u.npoints × #u.modes.len()], sci(u.max_dev_no_self),
      [#sci(u.dev_predicted.at(0))–#sci(u.dev_predicted.at(1))],
      [#dec(u.self_ldme8.at(0), 3)–#dec(u.self_ldme8.at(1), 3)],
      u.self_ldme_kappa_by_daughter.pairs().map(((k, v)) => [#k.at(0)→#k.at(1): #sci(v)]).join(linebreak()),
      if u.at("fixed", default: none) == none [—] else { sci(u.fixed.max_dev) })).flatten()))
] <tab:appb-bc>]

#block(breakable: false)[#figure(caption: [$e^+ e^- -> chi_(c 0) thin h_c$ at the points of the manuscript's table 2 (seven digits): MadLoop's computed 1/ε per Born times $alpha_s\/2pi$ in double precision (`CTModeRun` 1), its difference from the manuscript, and the difference of `ONIA_IR_POLES` and of quadruple precision (`CTModeRun` 4, where run) from the manuscript. The 1/ε² is 0.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right, right, right),
    [$m_c$, $sqrt(s)$, pt], [$omega$], [manuscript], [$c_1$ DP], [$|$DP − ms.$|$], [$|$pred. − ms.$|$], [$|$QP − ms.$|$], [code DP],
    ..ab.table2.map(e => ([#fixed(e.m_c, 2), #fixed(e.energy, 2), #e.point], fixed(e.omega, 4), dec(e.paper, 7),
      dec(e.at("1").c1, 10), sci(e.at("1").c1_vs_paper), sci(e.at("1").predicted_vs_paper),
      if e.at("4", default: none) == none [—] else { sci(e.at("4").c1_vs_paper) },
      str(e.at("1").code))).flatten()))
] <tab:appb-ee>]

#block(breakable: false)[#figure(caption: [$g g -> chi_(c 0) thin chi_(c 0)$, double precision: MadLoop's computed 1/ε per Born times $alpha_s\/2pi$, and the parts of eq. (B.2) that `ONIA_IR_POLES` adds up (`appendix_b.py terms`). Lines 1–4 are $-2 gamma_g$ at $mu = sqrt(s)$; line 6 is split into its $f_1$ and $f_2$ parts. The last column is the relative deviation of the computed 1/ε from their sum.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right, right, right),
    [$sqrt(s)$, pt], [$omega$], [$c_1$ MadLoop], [lines 1–4], [lines 4–5 (each state)], [line 6, $f_1$], [line 6, $f_2$], [dev.],
    ..ab.terms_gg.map(r => ([#fixed(r.energy, 0), #r.point], fixed(r.omega, 4), dec(r.c1, 8), dec(r.term1, 8),
      dec(r.term2.at(0), 8), dec(r.term3_f1, 8), dec(r.term3_f2, 8), sci(r.c1_vs_predicted))).flatten()))
] <tab:appb-gg>]

The numbers:
- *$e^+ e^- -> chi_(c 0) thin h_c$* (@tab:appb-ee). Only line 6 contributes.
  The computed 1/ε matches the manuscript's table 2 to all seven printed
  digits, and `ONIA_IR_POLES` matches it to its rounding. That includes its
  footnote value, $m_c = 1.55$ GeV at 10.6 GeV. At 100 and 1000 GeV double
  precision loses the pole, and quadruple precision restores it (on the pin
  `e4f03f1` one of the two points at each energy is refused, @pine4f).
- *$g g -> chi_(c 0) thin chi_(c 0)$* (@tab:appb-gg). All of eq. (B.2)
  contributes except the massive lines, since only the gluons are coloured.
  Each part is at least #calc.round(calc.min(..ab.terms_gg.map(r => calc.min(calc.abs(r.term3_f1), calc.abs(r.term3_f2), r.term2.at(0)))), digits: 1) per Born, and the computed pole matches their
  sum to $lt.eq$ #sci(calc.max(..ab.terms_gg.map(r => r.c1_vs_predicted))).
  The $f_2$ part alone is
  #calc.round(100 * calc.min(..ab.terms_gg.map(r => calc.abs(r.term3_f2 / r.c1))))–#calc.round(100 * calc.max(..ab.terms_gg.map(r => calc.abs(r.term3_f2 / r.c1))))%
  of the pole, so it is tested too. The $e^+ e^-$ process cannot test it:
  there it vanishes, as the manuscript notes.

=== TIRust da7902b: every colour assignment <twopw16>

#let v16 = two.v16
#let v16c(p) = v16.cases.filter(e => e.process == p)
#let v16name = (
  ggg: [$c overline(c)[""^3 P_2^((8))] thin c overline(c)[""^3 P_1^((8))] thin g$],
  so: [$chi_(c 0) thin c overline(c)[""^3 P_0^((8))]$],
  cb: [$chi_(c 1) thin chi_(b 0)$])
TIRust da7902b (TIRust PR \#71, in the pin `e4f03f1`) with the bridge patch v16
reduces the pentagons of raised-power plans without Gram determinants up to
rank 7, and keeps the UV remainders of the dropped $(D - 4)$ terms at ranks 6
and 7. It serves every integral of three more processes, which cover the
colour assignments and states left (@tab:v16; `research/two_pwave/FIXTURES.md`):
- *Two octets with a jet,* $g g -> c overline(c)[""^3 P_2^((8))] thin c overline(c)[""^3 P_1^((8))] thin g$,
  with 786 Born amplitudes. All 73074 calls of each loop direction are
  served, the heptagons and the rank-7 terms included. A pass took about
  8000 s on a fully loaded host.
- *A singlet with an octet,* $u overline(u) -> chi_(c 0) thin c overline(c)[""^3 P_0^((8))]$.
  All three parts of the pole contribute (@tab:v16-terms).
- *Unequal flavours and $J = 1$,* $g g -> chi_(c 1) thin chi_(b 0)$, whose
  tree value is an acceptance reference (`test_cmd.py`).

#block(breakable: false)[#figure(caption: [The processes first run on TIRust da7902b, at the seed-1 points of `qp_check.py`, double precision: the Born, the predicted 1/ε per Born times $alpha_s\/2pi$, the relative deviation of the computed one in both loop directions (`CTModeRun` 1 and 2), the largest deviation of the 1/ε² from its prediction (−9, $-2 C_F$ and $-2 C_A$), the finite part, the agreement of the two directions, and the return code and accuracy estimate of MadLoop's stability test at its default threshold $10^(-3)$, where run.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, right, right),
    [process], [$sqrt(s)$, pt], [Born], [$c_1$ prediction], [dev. (1, 2)], [$|c_2 - "pred."|$], [$c_0$], [1 vs 2], [test],
    ..v16.cases.map(e => (v16name.at(e.process), [#fixed(e.energy, 0), #e.point], sci(e.born, d: 2), dec(e.at("1").predicted, 6),
      [#sci(e.at("1").single_dev), #sci(e.at("2").single_dev)], sci(e.double_dev), dec(e.at("1").finite, 4),
      sci(e.finite_directions),
      if e.at("-1", default: none) == none [—] else [#e.at("-1").code, #sci(e.at("-1").accuracy)])).flatten()))
] <tab:v16>]

#block(breakable: false)[#figure(caption: [$u overline(u) -> chi_(c 0) thin c overline(c)[""^3 P_0^((8))]$: MadLoop's computed 1/ε per Born times $alpha_s\/2pi$ (`CTModeRun` 1), and the parts of eq. (B.2) that `ONIA_IR_POLES` adds up (`appendix_b.py terms`), as in @tab:appb-gg. The $P -> S$ terms are those of each state, in the order of the process. The last column is the relative deviation of the computed 1/ε from their sum.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, right, right, right),
    [$sqrt(s)$, pt], [$omega$], [$c_1$ MadLoop], [lines 1–4], [lines 4–5 (each state)], [line 6, $f_1$], [line 6, $f_2$], [dev.],
    ..v16.so_terms.map(r => ([#fixed(r.energy, 0), #r.point], fixed(r.omega, 4), dec(r.c1, 6), dec(r.term1, 6),
      [#dec(r.term2.at(0), 6), #dec(r.term2.at(1), 6)], dec(r.term3_f1, 6), dec(r.term3_f2, 6), sci(r.c1_vs_predicted))).flatten()))
] <tab:v16-terms>]

#let ggg = v16c("ggg").first()
#let soq = v16.so_qp
The numbers:
- *Two octets.* The 1/ε is as predicted to #sci(ggg.at("1").single_dev) and
  #sci(ggg.at("2").single_dev) in the two loop directions. The finite part,
  #dec(ggg.at("1").finite, 7) per Born, is the first one of the process that
  can be quoted: on earlier revisions TIRust refused some of its integrals.
- *A singlet with an octet.* Every part of the pole is nonzero, and the
  $f_1$ and $f_2$ parts of the dipole-dipole term largely cancel. Double
  precision loses digits with the energy: the 1/ε error is
  #sci(v16c("so").first().at("1").single_dev) at 8 GeV, point 0, up to
  #sci(calc.max(..v16c("so").filter(e => e.energy == 20).map(e => calc.max(e.at("1").single_dev, e.at("2").single_dev))))
  at 20 GeV and #sci(v16c("so").last().at("2").single_dev) at 50 GeV. The
  stability test calls every point stable, with estimates that track the
  errors. In quadruple precision
  (`CTModeRun` 4, #fixed(soq.energy, 0) GeV, point #soq.point, code
  #soq.code) the 1/ε is as predicted to #sci(soq.single_dev), and the
  double-precision finite part is within #sci(soq.dp_finite_dev.at("1")) of
  it (`CTModeRun` 1; the stability test's estimate there is
  #sci(soq.test_accuracy)). The imaginary parts of the kernels are
  $lt.eq$ #sci(calc.max(..v16.so_terms.map(r => r.im_z))) per Born.
- *$g g -> chi_(c 1) thin chi_(b 0)$: the Born against the tree.* The tree
  output takes the model's physical masses, 3.51 and 9.86 GeV, with
  $m_c = 1.55$ and $m_b = 4.7$ GeV: its acceptance reference,
  #sci(v16.born.tree_default, d: 4), has $M != m_1 + m_2$. The loop layer
  always takes $M = m_1 + m_2$. With $m_c = 1.755$ and $m_b = 4.93$ GeV both
  outputs have the same masses, and at the tree's check point
  ($sqrt(s) = #fixed(v16.born.energy, 0)$ GeV) the loop output's Born is the
  tree's, #sci(v16.born.tree, d: 15), bit for bit. At that point double
  precision loses the pole (1/ε #dec(v16.born.single, 2) against
  #dec(v16.born.predicted, 2)), as for $g g -> chi_(c 0) thin chi_(c 0)$ at
  200 GeV; that run had the stability test off. At 20 GeV the poles are as
  predicted to $lt.eq$ #sci(calc.max(..v16c("cb").map(e => calc.max(e.at("1").single_dev, e.at("2").single_dev)))).

#let rr = v16.rerun
#let rr50 = rr.filter(r => r.point.starts-with("50/") or r.point.starts-with("200/"))
#let rrlow = rr.filter(r => not (r.point.starts-with("50/1") or r.point.starts-with("200/")))
#block(breakable: false)[#figure(caption: [The $g g -> chi_(c 0) thin chi_(c 0)$ points of @tab:gg2p rerun on TIRust da7902b with the bridge patch v16, output regenerated from the current branch: how far each result moved from the 4f1b06c one, relative. Double precision is the larger of `CTModeRun` 1 and 2; "test" is `CTModeRun` −1 at the default threshold, and QP `CTModeRun` 4 (forward points). The return codes are unchanged at every point. The last column is the deviation of the double-precision 1/ε from the prediction on da7902b.])[
  #tstyle(table(columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (right, right, right, right, right, center, right, right),
    [$sqrt(s)$, pt], [DP $c_1$], [DP $c_0$], [test $c_1$], [test $c_0$], [test code], [QP $c_1$, $c_0$], [DP $c_1$ vs. pred.],
    ..rr.map(r => ([#r.point.replace("/", ", ")], sci(r.c1_moved), sci(r.finite_moved), sci(r.test.c1_moved),
      sci(r.test.finite_moved), str(r.test.code),
      if r.at("qp", default: none) == none [—] else [#sci(r.qp.c1_moved), #sci(r.qp.finite_moved)],
      sci(r.c1_vs_predicted))).flatten()))
] <tab:v16-rerun>]

#box-note[
  *The rerun of @tab:gg2p* (@tab:v16-rerun). da7902b changes rank-6
  hexagons with two doubled lines:
  - *Up to 50 GeV, point 0,* the results move by at most
    #sci(calc.max(..rrlow.map(r => calc.max(r.c1_moved, r.finite_moved)))), and the
    quadruple-precision results and the rescued 200 GeV points by about
    $10^(-15)$.
  - *At the forward point of 50 GeV* double precision's 1/ε moves by
    #sci(rr.find(r => r.point == "50/1").c1_moved). There the pole per Born,
    0.20, is what is left of a large cancellation, which amplifies the
    changes of the integrals' poles about $10^6$ times. TIRust's 256-bit
    references of the moved hexagons show the da7902b values right to
    rounding, where 4f1b06c had their poles off by up to $3 dot 10^(-10)$
    and their finite parts by up to $9 dot 10^(-8)$.
  - *Double precision's miss at that point,* #sci(rr.find(r => r.point == "50/1").c1_vs_predicted)
    against the prediction (quadruple precision:
    #sci(rr.find(r => r.point == "50/1").qp.c1_vs_predicted)), is a separate
    effect, which da7902b does not change. TIRust attributes it to the same
    cancellation acting on the rounding of the binary64 inputs (not checked
    here).
  The tables above stay on 4f1b06c: the stability test's results agree with
  da7902b's within their accuracy estimates.
]

= Decays of bound states <decays>

MadLoop computes the one-loop virtual of the decay of an S- or P-wave bound
state, colour singlet or octet, alone in the initial state
(`generate etac(1|1S01) > a a [virt=QCD]`; `docs/onia_loop.md`, "Decays").
Its tree level is that of the onia decays: the incoming constituents carry
$P\/2$ each, with an incoming spin projector, for a P wave the incoming
polarisation vectors as directions of the relative momentum, and the decay
LDME of `Block ldme_decay`. The momenta are on shell with the bound-state
mass $m_1 + m_2$.
- *Poles.* `ONIA_IR_POLES` takes the decaying state as incoming: a singlet
  has no colour links, an octet is a massive adjoint particle, and the
  $P -> S$ term of a decaying P wave is that of the production with momentum
  $-P$.
- *Rest frame and quadruple precision.* A decay is right at rest and
  boosted, in double and quadruple precision; the QP point improvement puts
  the decaying state exactly on its mass shell. A P-wave state almost at
  rest ($0 < |p| < 10^(-6) E$, as after a boost in FKS) is put exactly at
  rest: there the P-wave derivative lost $epsilon_"mach" E\/|p|$ in
  cancellations ($chi_(c 0) -> g g$: 15% at $|p| = 10^(-15) E$).
- *Acceptance test* (`test_quarkonium_decay_loop_standalone`): the textbook
  corrections $1 - (20 - pi^2)\/3 dot alpha_s\/pi$ ($eta_c -> gamma gamma$),
  $1 - 16\/3 dot alpha_s\/pi$ ($J\/psi -> e^+ e^-$, $chi_(c 2) -> gamma gamma$)
  and $1 + (pi^2\/3 - 28\/9) alpha_s\/pi$ ($chi_(c 0) -> gamma gamma$), at
  rest and boosted, with vanishing poles; the octets against their
  productions; the poles of $eta_c -> g g$, $J\/psi -> g g g$,
  $chi_(c 0) -> g g$ and $chi_(c 1) -> u overline(u) g$ against
  `ONIA_IR_POLES`.

== $H -> l^+ l^- gamma$ against He and Huang <hh>

He and Huang (arXiv:2608.23439) give the NLO QCD widths of $eta_c$ and
$chi_(c J) -> l^+ l^- gamma$, $l = e, mu$, with photon-energy cuts of 100,
300 and 500 MeV. With their inputs ($alpha = 1\/137$, $m_Q = m_H\/2$ with the
PDG masses, $|R_S (0)|^2 = 0.810$ GeV#super[3], $|R'_P (0)|^2 = 0.075$
GeV#super[5], $mu_R = m_H$, photon exchange only), MadLoop's $|M|^2$ is
integrated over the lepton-pair mass $m_(12)$ and the lepton angle
(`research/onium_decay/hh.py`, Gauss–Legendre, 384 points per channel). Every
point is stable in double precision, and the poles are at most
#sci(calc.max(..dk.hh.map(r => r.max_pole))) of the Born. The virtual is
linear in $alpha_s$: NLO = LO $(1 + K alpha_s\/pi)$.
- *The cut.* Their tables follow from $m_(12) < m_H - E_"cut"$ (@tab:hh). With
  $E_gamma > E_"cut"$ in the rest frame of $H$ ($m_(12)^2 < m_H^2 - 2 m_H E_"cut"$,
  their text), their 300 and 500 MeV entries are up to 7% higher, already at LO.
  The $eta_c$ LO also equals their eq. (14a), integrated on the same grid.
- *NLO.* Their $alpha_s$ is not stated. One $alpha_s$ per state reproduces
  all their NLO entries within their rounding (the largest residual is
  #fixed(calc.max(..dk.fits.map(f => f.max_res)), 2) half-units of their last
  digit), and it is the one-loop running from $alpha_s (m_Z) = 0.118$ with
  four flavours (in brackets):
  #dk.fits.map(f => [#eval(f.label, mode: "math") #fixed(f.alpha_s, 4) (#fixed(f.nf4, 4))]).join(", ").
  The $chi_(c 0)$ and $chi_(c 1)$ corrections are small, so their $alpha_s$
  is loosely determined.

#figure(caption: [$H -> l^+ l^- gamma$ (widths in eV) with the photon cut as $m_(12) < m_H - E_"cut"$: MadLoop's LO and He and Huang's, the NLO with the fitted $alpha_s$ of the state and theirs, the NLO with $alpha_s$ run at one loop with four flavours, and the coefficient $K$ of NLO = LO $(1 + K alpha_s\/pi)$. For comparison, $eta_c -> gamma gamma$ has $K = -(20 - pi^2)\/3 = -3.377$.])[
  #tstyle(table(columns: 9,
    stroke: tstroke, fill: thead-fill, align: (left, center, right, right, right, right, right, right, right),
    [State], [$l$], [$E_"cut"$ (MeV)], [LO], [LO HH], [NLO], [NLO HH], [NLO, running], [$K$],
    ..dk.hh.map(r => (lbl(r), eval(r.lepton, mode: "math"), str(int(calc.round(r.cut * 1000))),
      sig(r.LO), str(r.LO_HH), sig(r.NLO), str(r.NLO_HH), sig(r.NLO_nf4), dec(r.K, 3))).flatten()))
] <tab:hh>

== Colour octets and a P wave into a P wave <octdecay>

#figure(caption: [Colour-octet $1 -> 2$ decays at rest and boosted against the time-reversed $2 -> 1$ productions (`research/onium_decay/octet.py`, $mu = M = 3.1$ GeV): the finite part per Born $alpha_s\/2pi$, and the largest relative deviation of the decay from the production, of the boosted from the rest-frame decay, of the poles from `ONIA_IR_POLES` and of the Born from the tree-level decay output.])[
  #tstyle(table(columns: 6,
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right),
    [Decay], [finite part], [vs production], [boosted vs rest], [poles vs prediction], [Born vs tree],
    ..dk.two_body.map(r => (lbl(r), dec(r.finite, 9), sci(r.vs_production), sci(r.frames),
      sci(r.poles), sci(r.born_vs_tree))).flatten()))
] <tab:octdecay>

The $1 -> 3$ octet decays, boosted, have the poles of `ONIA_IR_POLES`:
#dk.three_body.map(r => [#lbl(r) to #sci(r.poles)]).join(", "). The last one
has the $P -> S$ terms of a decaying octet, to the S-wave singlet and octet
states.

At leading order in $v$ a P-wave pair does not couple to a single gluon or
photon, so a P wave decays into a P wave with two bosons in the final state;
the $1 -> 2$ decays vanish at tree level (MadLoop's Born and the tree-level
output give $10^(-40)$). The two-state layer (@twopw) takes the decaying state
as for one P wave; in the dipole-dipole exchange its dipole charge changes
sign, and an incoming–outgoing pair has no $i pi$ term
(`research/onium_decay/ppwave.py`, $m_b = 4.7$, $m_c = 1.55$ GeV,
$mu = M = 9.4$ GeV, two points at rest and boosted).

#figure(caption: [P waves into P waves: the 1/ε coefficient per Born $alpha_s\/2pi$ at the two points at rest; its terms in `ONIA_IR_POLES`: T1 the colour-linked Borns, T2 the $P -> S$ terms of the decaying and of the produced state, T3 the dipole-dipole exchange; and the computed minus the predicted coefficient, at rest and boosted in double precision and at rest in quadruple precision. The Born equals the tree-level decay output to #sci(calc.max(..dk.ppwave.map(r => r.born_vs_tree))) in every case.])[
  #tstyle(table(columns: 8,
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, right),
    [Decay, point], [1/ε], [T1], [T2], [T3], [DP rest], [DP boosted], [QP],
    ..dk.ppwave.map(r => range(r.single.len()).map(k => (
      [#lbl(r), #(k + 1)], dec(r.single.at(k), 3), dec(r.terms.at(k).at(0), 2),
      [#dec(r.terms.at(k).at(1), 2), #dec(r.terms.at(k).at(2), 2)], dec(r.terms.at(k).at(3), 2),
      sci(r.dp_rest.at(k)), sci(r.dp_moved.at(k)),
      if "qp" in r { sci(r.qp.at(k)) } else [—]))).flatten().flatten()))
] <tab:ppdecay>

- *The terms.* In the $""^3 P_0^((8)) -> ""^3 P_0^((8))$ decay the $P -> S$
  terms vanish for equal masses (only the $T$ structure links the two
  octets), and the dipole-dipole term is most of the pole. In
  $chi_(b 0) -> chi_(c 0) thin g g$ a wrong sign of T3 would be off by 45 at
  the second point, and one of the decaying state's $P -> S$ term by 17.
- *The finite part.* #dk.ppwave.map(r => [#lbl(r): rest and boosted agree to
  #sci(r.frames), the loop directions to #sci(r.directions)#if "qp_finite" in r [, double and
  quadruple precision to #sci(r.qp_finite)]]).join("; "), within MadLoop's
  accuracy estimates (up to #sci(calc.max(..dk.ppwave.map(r => r.accuracy)))).

== A decaying P-wave octet of unequal masses <bcoct>

For a decaying P wave, `ONIA_PW_SOFT_POLE` uses the soft current of the production with
momentum $-P$ and the two constituent masses exchanged, $R = m_Q\/m_overline(Q) -> 1\/R$.
The exchange matters only for an octet of unequal masses, a $B_c$-like state. It was
tested on 2027-01-01 (`research/bc_octet_decay`, $mu_R = M$, pin `e4f03f1`).
#let bco = json("research/bc_octet_decay/data/summary.json")
#let bcrows = (
  ("1p18_wg_dec", $attach(, tl: 1) P_1^((8)) -> W^+ g$), ("3p08_wg_dec", $attach(, tl: 3) P_0^((8)) -> W^+ g$),
  ("3p18_wg_dec", $attach(, tl: 3) P_1^((8)) -> W^+ g$), ("3p28_wg_dec", $attach(, tl: 3) P_2^((8)) -> W^+ g$),
  ("1p18_evg_dec", $attach(, tl: 1) P_1^((8)) -> e^+ nu_e thin g$), ("1p18_wuu_dec", $attach(, tl: 1) P_1^((8)) -> W^+ u overline(u)$),
  ("1p18_udg_dec", $attach(, tl: 1) P_1^((8)) -> u overline(d) thin g$),
)

#figure(caption: [Decays of $c overline(b)$ P-wave octets: the computed $1\/epsilon$ per Born $alpha_s\/2pi$ (quadruple precision, first point at rest), the part that depends on the exchange $R -> 1\/R$, and the largest relative deviation of the computed $1\/epsilon$ from `ONIA_IR_POLES` at four points (two at rest, the same two boosted). Without the exchange the prediction would be off by twice the third column. Decays with an on-shell $W$: $m_c = 30$, $m_b = 90$ GeV; the others: 1.55 and 4.7 GeV.])[
  #tstyle(table(columns: 5,
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right),
    [Decay], [$1\/epsilon$], [exchange part], [DP vs prediction], [QP vs prediction],
    ..bcrows.map(((k, l)) => { let r = bco.poles.at(k)
      (l, dec(r.computed.at(0), 10), dec(r.t_term.at(0), 4), sci(r.max_rel_dp), sci(r.max_rel_qp)) }).flatten()))
] <tab:bcoct>

- *The exchange is right* in all seven decays (@tab:bcoct).
- *Time reversal.* The four $W^+ g$ decays equal the productions $W^+ g -> c overline(b)$ at the same
  momenta, for four mass ratios: the finite parts to
  #sci(calc.max(..bco.reverse.values().map(r => r.max_rel_finite))), the $1\/epsilon$ to
  #sci(calc.max(..bco.reverse.values().map(r => r.max_rel_single))). The production does not use the exchange.
- *Not tested:* the same exchange for two P-wave states with one of them decaying, a
  massive coloured final state, and $attach(, tl: 3) P_0^((8)) -> u overline(d) thin g$.
- *Incomplete virtuals.* For $attach(, tl: 3) P_1^((8))$, $attach(, tl: 3) P_2^((8))$ and
  $attach(, tl: 3) P_1^((1)) -> u overline(d) thin g$ the computed $1\/epsilon$ misses the prediction by 0.1 to 1.0. The
  prediction is right. Up to commit `0714979dac` MadLoop dropped the loops in which a gluon crosses the
  $W$ between the two quark lines (@gxw).

= Loop-induced processes <li>

A process whose lowest order is one loop, generated with `[sqrvirt=QCD]`,
may have S-wave bound states and at most two P-wave bound states, produced or
decaying (`docs/onia_loop.md`, "Loop-induced processes";
`research/loop_induced`). MadLoop projects the loop amplitudes of every
constituent helicity configuration on the bound states and then squares
them: for a P wave the derivative and the value of every loop amplitude, for
two P waves their four components. The colour projection removes tree-level
diagrams that MadGraph keeps (the one-gluon diagrams of
$Upsilon -> eta_c thin gamma$), and the coupling orders leave out a genuine
tree level (QED=1 here: no photon exchange). `[virt=QCD]` of a process whose
Born vanishes by colour is refused at output, pointing to `[sqrvirt=QCD]`, and
`[sqrvirt=QCD]` of a process with a Born warns.

#figure(caption: [Loop-induced processes (`research/loop_induced/li_check.py`; two points at rest and boosted, $m_b = 4.7$, $m_c = 1.55$ GeV; $g g -> J\/psi thin Upsilon$ at $sqrt(s) = 20$ GeV): $|M|^2$, the largest relative deviation of the boosted from the rest-frame result, of the two loop directions (`CTModeRun` 1, 2) and of quadruple precision (4) from the default, the poles per $|M|^2$ (with two P waves, the deviation of the computed poles from the prediction), the sum of the physical helicity configurations against the summed result, and the return codes.])[
  #tstyle(table(columns: 8,
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right, center),
    [Process], [$|M|^2$], [boosted], [directions], [QP], [poles], [helicities], [code],
    ..li.cases.map(r => (lbl(r), sci(r.finite, d: 6), sci(r.frames), sci(r.directions), sci(r.qp),
      if "pole_prediction" in r [#sci(r.pole_prediction) (pred.)] else { sci(r.poles) },
      sci(r.helicities), r.codes.map(str).join(", "))).flatten()))
] <tab:li>

- *A P wave.* In $chi_(b 0) -> J\/psi thin gamma$ the integrals of a doubled
  line are 44% of $|M|^2$. The photon's Ward identity ($3 dot 10^(-14)$ in
  double precision) holds with and without them, and so do the frames, so
  neither tests them; the finite differences of @tab:lifd do.
- *Relative momentum.* For $Upsilon -> eta_c thin gamma$, $|M|^2$ of
  constituents with a relative momentum $q$ is analytic in $q^2$: TIRust and
  COLLIER agree at $q != 0$ to $10^(-9)$, and a cubic fit in $q^2$ gives the
  threshold value to $4 dot 10^(-10)$. For $g g -> J\/psi thin Upsilon$ it is
  not: below 5 MeV it goes to zero like $0.12 thin q ln(q\/0.8 "GeV")$
  (TIRust and COLLIER agree to $10^(-6)$), so a polynomial fit misses the
  threshold value by 1.1%. For a P wave the approach is linear in $q$, and
  with two P waves the pole makes it non-analytic.

== $g g -> J\/psi thin Upsilon$ against HELAC-Onia <helac>

HELAC-Onia 2.8.9 has the loop-induced colour-singlet $g g -> psi thin Upsilon$
(`addon/pp_psiY_SPS`, analytic helicity coefficients with LoopTools
integrals). With its inputs ($m_c = 1.548$, $m_b = 4.73015$ GeV,
$|R_(J\/psi)(0)|^2 = 1.01$ GeV#super[3], $|R_Upsilon (0)|^2 = 9$ GeV#super[3],
$alpha_s = 0.2$; MadLoop's $|M|^2$ rescaled to it, the amplitude being
$cal(O)(g_s^6)$), MadLoop agrees with it within its own accuracy estimate at
every point (@tab:helac). HELAC-Onia regulates the gluon with a mass,
$m_g^2 = 10^(-10)$ GeV#super[2] by default, which shifts $|M|^2$ by
$-9.7 dot 10^(-5)$ at its `PS.input` point; the comparison takes a massless
gluon (LoopTools' massless integrals).

#figure(caption: [$g g -> J\/psi thin Upsilon$: MadLoop ÷ HELAC-Onia ($m_g = 0$) − 1 in double precision, MadLoop's accuracy estimate and return code, quadruple precision ÷ HELAC-Onia − 1 where run, and HELAC-Onia's own shift with its default gluon mass. At 200 GeV double precision is short of the QP value by its estimate (below MadLoop's default threshold of $10^(-3)$, so not rescued); at 500 GeV the stability test rescues the points in quadruple precision (code 323).])[
  #tstyle(table(columns: 6,
    stroke: tstroke, fill: thead-fill, align: (right, right, right, center, right, right),
    [$sqrt(s)$ (GeV)], [MadLoop − 1], [estimate], [code], [QP − 1], [$m_g^2 = 10^(-10)$],
    ..li.helac.map(r => (sig(r.sqrt_s), sci(r.deviation), if r.accuracy > 0 { sci(r.accuracy) } else [—],
      str(r.code), if r.qp == none [—] else { sci(r.qp) }, sci(r.gluon_mass))).flatten()))
] <tab:helac>

== P waves against finite differences <lifd>

As for the virtuals of @pwave, the P waves are checked against finite
differences of amplitudes without them (`research/loop_induced/pw_fd.py`):
one P wave against the derivative of the S-wave amplitudes of the same
constituents (the pair with a relative momentum $plus.minus h$ along three
axes of its rest frame, combined with the Clebsch–Gordan coefficients), two
P waves against that of the one-P-wave amplitudes, the other pair still a P
wave ($K$ the pair differentiated). The comparison is colour-weighted: single
colour-stripped loop amplitudes of the S wave grow like $1\/h$ (Coulomb-like
terms whose colour the singlet projection removes).

#figure(caption: [The projected P-wave amplitudes against finite differences: the colour-weighted relative deviation at each step $h$, of the finite part and, with two P waves, of the 1/ε part. The $h^2$ truncation dominates at the largest steps, the rounding at the smallest. At $h = 10^(-3)$ GeV ($K = 2$) and $3 dot 10^(-4)$ GeV ($K = 1$) TIRust refuses some integrals of a doubled line of the one-P-wave outputs (code 410), so those steps are left out.])[
  #tstyle(table(columns: 5,
    stroke: tstroke, fill: thead-fill, align: (left, center, right, right, right),
    [Process], [$K$], [$h$ (GeV)], [finite part], [1/ε],
    ..(li.fd1 + li.fd2).map(r => (lbl(r), str(r.K), r.h.map(x => sci(x, d: 0)).join(" / "),
      r.finite.map(x => sci(x)).join(" / "),
      if r.single.len() == 0 [—] else { r.single.map(x => sci(x)).join(" / ") })).flatten()))
] <tab:lifd>

== The pole of two P waves <lipoles>

With two P waves the loop-induced amplitude is not finite: a soft gluon
between the two pairs couples to their colour dipoles (the dipole-dipole
exchange of @twopw) and leaves the tree level of the pairs in S-wave octets
($b overline(b) thin [""^3 S_1^((8))] -> c overline(c) thin [""^1 S_0^((8))] thin gamma$
for $chi_(b 0) -> h_c thin gamma$), which NRQCD absorbs into the colour-octet
contributions. Each projected amplitude is $A = a_1\/epsilon + a_0$: $|M|^2$
has ANS(1) $= |a_0|^2$, ANS(2) $= 2 op("Re")(a_1 a_0^*)$ and
ANS(3) $= |a_1|^2$. `ONIA_IR_POLES` predicts $a_1$ at the amplitude level from
the tree amplitudes of the process with the pairs in S-wave states: the
dipole-dipole terms, and the $P -> S$ terms of a pair linked to a coloured
leg or to the other state if it is an octet. Three of the processes of
@tab:lipoles have colour-octet P-wave states: their tree amplitudes vanish
otherwise than by colour (a single gluon makes no $""^1 P_1$ or $""^3 P_0$
pair; the Born of their `[virt=QCD]` outputs is $10^(-36)$–$10^(-41)$ of
$|M|^2$).

#figure(caption: [Two P waves: $|M|^2$, its 1/ε and 1/ε² coefficients per $|M|^2$, and the largest relative deviation of the computed coefficients (1/ε, 1/ε²) from `ONIA_IR_POLES`, at two points at rest and boosted in double precision and at rest in quadruple precision. $g g -> h_c thin h_b$: one point at $sqrt(s) = 20$ GeV, `CTModeRun` 1; in quadruple precision its poles are as predicted to $8 dot 10^(-15)$.])[
  #tstyle(table(columns: 7,
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right, right, right),
    [Process], [$|M|^2$], [1/ε], [1/ε²], [DP rest], [DP boosted], [QP],
    ..li.poles.map(r => (lbl(r), sci(r.finite, d: 4), sci(r.single, d: 3), sci(r.double, d: 3),
      [#sci(r.dp_rest.at(0)), #sci(r.dp_rest.at(1))],
      if "dp_moved" in r [#sci(r.dp_moved.at(0)), #sci(r.dp_moved.at(1))] else [—],
      if "qp" in r [#sci(r.qp.at(0)), #sci(r.qp.at(1))] else [—])).flatten()))
] <tab:lipoles>

The pole is thus the dipole-dipole exchange with the normalisation of the
virtual: an independent check of MadLoop's 1/ε parts of the doubled, tripled
and two doubled lines.

#box-note[
  - *The NRQCD counterterm.* `ONIA_NRQCD_CT(P_PHYS, MU_L, CT)` returns the
    MS-bar counterterm at the NRQCD scale $mu_L$, $A_"CT" = -a_1 [1\/epsilon + L]$,
    $L = ln(mu_R^2\/mu_L^2)$, of the whole predicted pole (the $P -> S$ terms
    too, where the virtual's has only the dipole-dipole term), as the change
    of $|M|^2$: ANS + CT $= |a_0 - a_1 L|^2$, without poles. For
    $chi_(b 0) -> h_c thin gamma$ the poles of ANS + CT are $10^(-15)$ of
    $|M|^2$, and at $mu_L = M$ the subtracted $|M|^2$ is the same to
    $10^(-14)$ for $mu_R = M\/2$ to $4 M$ at fixed $alpha_s$ (MadLoop's
    standalone `MU_R` does not run it), while ANS(1) changes by 24–49%.
  - *Its use.* `SLOOPMATRIX_NRQCD` and `SLOOPMATRIX_THRES_NRQCD` return
    ANS + CT, and so does `SLOOPMATRIX` with `#OniaNRQCDCounterterm` of
    `MadLoopParams.dat` (at `#OniaNRQCDScale`); `check_sa` prints the
    counterterm and the sum and writes them to `result.dat` (`NRQCD_MU_L`,
    `NRQCD_INCLUDED`, `CT_*`, `SUM_*`). The acceptance tests check that the
    option adds the counterterm to $10^(-16)$ of $|M|^2$, also through
    `check_sa`, for $chi_(b 0) -> h_c thin gamma$,
    $h_b -> c overline(c) thin [""^3 P_0^((8))] thin g$ and the virtual
    $e^+ e^- -> chi_(c 0) thin h_c$.
]

= Loops with a gluon across an electroweak boson <gxw>

For `[virt=QCD]` MadLoop keeps only loops of particles that couple to QCD. If two quark
lines exchange a $W$, $Z$, photon or Higgs boson in the Born, it therefore also dropped the
loops in which a gluon connects the two lines, although they have the coupling orders of
the loops it keeps. Since 2027-01-02 it keeps them in processes with bound states. This chapter shows
what they change (`research/gluon_across_w`, 2027-01-01, pin `e4f03f1`, commit `cb219ada02`).

#let gx = json("research/gluon_across_w/summary.json").classes
#let gxrows = (
  ("wpsi_cs", $u overline(d) -> J\/psi thin c overline(s)$, [stock]), ("tch_bc", $u s -> B_c^+ thin d b$, [stock]),
  ("psi8_ug", $u overline(u) -> c overline(c)[""^3 S_1^((8))] thin g$, [stock, $gamma$, $Z$ exchange]),
  ("3s11_prod", $u overline(d) -> B_c^(*+) thin g$, [$V_(c b)$]),
  ("3s18_prod", $u overline(d) -> c overline(b)[""^3 S_1^((8))] thin g$, [$V_(c b)$]),
  ("3p11_prod", $u overline(d) -> c overline(b)[""^3 P_1^((1))] thin g$, [$V_(c b)$]),
)
#let gmax(r, k) = calc.max(..r.runs.at(k).single_minus_predicted.map(calc.abs))
#figure(caption: [The virtual without and with ("kept") the loops in which a gluon crosses the boson: the finite part per Born $alpha_s\/2pi$ at a point of 20 GeV and one of 150 GeV, and the largest $|$computed minus predicted$|$ of $1\/epsilon$ at four points (two of 20, two of 150 GeV). Quadruple precision (for $J\/psi thin c overline(s)$ at 150 GeV it is flagged unstable, and double precision gives the same numbers with code 213), boson widths 0, no top in the loops. "$V_(c b)$": the model with a nonzero $V_(c b)$.])[
  #tstyle(table(columns: 8,
    stroke: tstroke, fill: thead-fill, align: (left, left, right, right, right, right, right, right),
    [Process], [Model], [20 GeV], [kept], [150 GeV], [kept], [$1\/epsilon$ off], [kept],
    ..gxrows.map(((k, l, m)) => { let r = gx.at(k); let d = r.runs.at("def").finite; let q = r.runs.at("keep").finite
      (l, m, dec(d.at(0), 3), dec(q.at(0), 3), dec(d.at(2), 3), dec(q.at(2), 3), sci(gmax(r, "def")), sci(gmax(r, "keep"))) }).flatten()))
] <tab:gxw>

- *Which processes.* Those whose Born has electroweak bosons between two quark lines, directly or through a
  lepton line. With the default coupling orders only
  $W$ exchange is concerned. In the stock model that is a bound state together with
  quarks of changed flavour, such as $u overline(d) -> J\/psi thin c overline(s)$. Of the processes of the
  other chapters only the $u overline(d) thin g$ decays of @bcoct are hit (81 were generated to check
  this; two more were judged by their couplings).
- *The pole check does not always see it.* For an S wave with one gluon the poles are right and
  only the finite part is wrong (@tab:gxw). For most P waves, and for S waves whose Born has an internal
  gluon, $1\/epsilon$ is wrong too (an exception is $attach(, tl: 1) P_1^((8)) -> u overline(d) thin g$).
- *With these loops kept* the poles are right in every process compared, and the
  logarithm of a large $M_W$ has the known coefficient. By power counting no $R_2$ or UV counterterm is
  missing. The boson width must be zero, or the complex-mass scheme used. The finite parts have no
  independent calculation to compare with.
- *What MadLoop does now.* With bound states it keeps the loops, and `generate` prints their number. Processes
  without bound states are unchanged: there MadLoop still drops all these loops. The generated code reproduces the
  numbers of @tab:gxw bit for bit. At new points the poles are right to $3 dot 10^(-8)$ or better in double precision, and the
  unitary and Feynman gauges agree (`research/gluon_across_w/kept`).
- *Photon loops that are left out.* If soft photons leave an infrared pole of QED, as for a $B_c$, a $P$ wave or an open charm
  quark, the photon loops are left out, with a warning that names the process. That virtual stays incomplete.
- *Rank 8.* With two $W$ or $Z$ bosons and a gluon in one loop, as in $u s -> B_c^+ thin d b gamma$, the integrals in the unitary gauge can have
  a higher rank than TIRust serves. MadLoop then stops, or reports the points as unstable if there is a $P$ wave. `output` warns; the Feynman
  gauge works.

= Reduction libraries at threshold <reducers>

#let caught = rgb("#f8d4cc")
#let state-fill(st) = if st == "ok" { good } else if st == "flagged" { warm } else if st == "guarded" { caught } else if st == "silent" { rgb("#d6604d") } else { luma(240) }
#let lib-keys = red.at(0).libs.keys()
#figure(caption: [The same points with each reduction library alone (MadLoop's stability checks on). Each cell gives the largest deviation from the reference (the analytic $c_0$ and the predicted poles; for the $2 -> 2$ processes without an analytic result TIRust's value at the same point, validated in @twotwo), the return codes (`2xx` stable, `4xx` unstable or exceptional) and the median time per point. Green: every point agrees within $10^(-6)$; amber: MadLoop's stability tests catch every wrong point; red: a wrong point passes MadLoop's tests and is reported unstable only because a bound-state result of a library other than TIRust always is (the guard of `onia_loop.f`); dark red: a wrong point is reported stable; grey: no result within 240 s or a crash. Before that guard, the red cells were reported stable.])[
#tstyle(table(columns: (auto,) + lib-keys.map(_ => 1fr),
  stroke: tstroke, fill: thead-fill, align: left,
  [Process], ..lib-keys.map(k => [#meta.libnames.at(k)]),
  ..red.map(c => (lbl(c), ..lib-keys.map(k => {
    let r = c.libs.at(k, default: none)
    if r == none { [—] }
    else if r.status != "ok" { table.cell(fill: luma(240))[#tiny[#r.status]] }
    else { table.cell(fill: state-fill(r.state))[
      #if r.max_deviation != none [#sci(r.max_deviation)] else [—] #linebreak()
      #tiny[#r.return_codes.map(str).join(",") · #ms2(r.time_ms) ms]] }
  }))).flatten()))
] <tab:reducers>

#box-note(fill: warm)[
  *Only TIRust reduces the threshold integrals.* The other libraries return
  wrong values, and MadLoop's stability tests (rotation, loop-direction
  reversal, COLLIER's internal estimate) do not catch all of them: the
  same degenerate integrals come out the same wrong way in every test
  configuration. A bound-state output therefore uses TIRust alone by default,
  and its `SLOOPMATRIX` reports the result of any other library as unstable
  (return code `4x0`), whatever its estimated accuracy; the libraries remain
  selectable for cross-checks. Exempt are leptonia, where no QCD loop holds
  both constituents, and the relative-momentum diagnostic of S-wave outputs,
  whose integrals are ordinary ones. A P-wave output stays guarded at any
  relative momentum: only TIRust adds the integrals of its doubled lines. Separately, IREGI drops the loop of the
  leptonium process at its scale ($M = 2 m_e$; also at $M = 20$ MeV, while it is
  right at 2 GeV) and reports it stable: a limitation of IREGI at small
  scales, outside the default chain. The TIRust column is the pin `e4f03f1`
  (@pine4f). TIRust's PRs \#47, \#55, \#56 and \#58, in the pin since `6ba4b53`
  (@pin6ba), fix three limits of the old pin `1c130a81`:
  (1) the binary128 path refused the degenerate lanes even with exact inputs,
  so there was no QP rescue for bound states (reproducers in
  `research/tirust_qp_repro/`);
  (2) processes with two bound states ($e^+ e^- -> J\/psi eta_c$) met refused
  lanes (a threshold bubble pinch; two Coulomb relations in one pentagon),
  now served (@analytic);
  (3) P-wave states need the doubled-propagator integrals at threshold, which
  the old pin's installation did not have (@pwave, @twopw16).
]

= The examples on TIRust da7902b <v16all>

#let va = json("data/v16all.json").rows
#let vrow(k) = va.find(r => r.key == k)
#let vmg = vrow("mg255")
#let vx = vrow("mg255x")
Every example of the sections above was rerun on 2026-11-27 with TIRust
da7902b and the bridge patch v16, the candidate of @twopw16 (TIRust PR \#71,
built on TIRust's main branch, which has PRs \#47, \#55, \#56 and \#58). The
outputs were generated from `86b1b68571`, and the points and settings are
those of the records. @tab:v16all compares each group with its record. The
processes of @twopw16 were first run on da7902b. The stability profiles
and the 80-bit switch on da7902b are in @stability-v16 and @ep.

#let v16-groups = (
  analytic: ([Analytic results, $2 -> 2$ poles (@analytic, @twotwo, TIRust column of @tab:reducers)], [1c130a81], [$c_0$ (rel.) or poles]),
  mg255: ([Onium + jet against 2.5.5, $b$, $t$ at $10^4$ GeV (the setup of @tab:mg255 until 2026-11-27)], [1c130a81], [2.5.5 $c_0$ (rel.)]),
  mg255x: ([Onium + jet against 2.5.5 (@tab:mg255), $b$, $t$ excluded from the loops], [1c130a81], [2.5.5 $c_0$ (rel.)]),
  pol: ([$g g -> J\/psi thin g$ per polarisation (@tab:jpsipol)], [1c130a81], [direct $c_0$ (rel.)]),
  pwave: ([One P-wave state (@tab:pwave, @tab:pwave22)], [48958d1, 370b632], [predicted $c_1$ (abs.)]),
  sp: ([$e^+ e^- -> J\/psi thin chi_(c J)$, double precision (@tab:sp, @tab:sphel)], [08cca00], [Wang–Ma–Chao $chevron.l c_0 chevron.r$ (rel.)]),
  qpfloor: ([Heavy-quark floor, QP sum (@tab:qpfloor)], [08cca00], [reference $chevron.l c_0 chevron.r$ (rel.)]),
  ee2p: ([$e^+ e^- -> chi_(c 0) thin h_c$ (@tab:ee2p, @tab:appb-ee)], [4f1b06c + v9], [predicted $c_1$ (abs.)]),
  bc: ([Unequal masses, $B_c$ P waves (@tab:appb-bc)], [record], [predicted $c_1$ (rel.)]),
)
#block(breakable: false)[#figure(caption: [The examples on TIRust da7902b with the bridge patch v16 against their records (the TIRust of the record in the second column; `1c130a81` is the old pin): the points; the stable ones (codes `1xx` to `3xx`) in the record and now; the largest deviation from the group's reference in the record and now, at the stable points; and "moved", the largest relative change of the finite part (of $c_1$, absolute, for the $B_c$ and table-2 rows) at the points stable in both. The $e^+ e^-$ rows include points in quadruple precision.])[
  #tstyle(table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, left, right, right, right, left, right),
    [Examples], [Record], [Points], [Stable], [Deviation], [Against], [Moved],
    ..va.map(r => {
      let g = v16-groups.at(r.key)
      (g.at(0), g.at(1), str(r.points),
       if r.at("stable_before", default: none) == none [—] else [#r.stable_before → #r.stable_now],
       [#sci(r.dev_before) → #sci(r.dev_now)], g.at(2),
       if r.at("moved", default: none) == none [—] else [#sci(r.moved)])
    }).flatten()))
] <tab:v16all>]

#box-note[
  *What da7902b changes.* Every point the old pin `1c130a81` refused is served
  and stable (so it is with the pins since, @pin6ba, @pine4f):
  - the $e^+ e^- -> J\/psi thin eta_c$ points (@analytic);
  - the #vmg.soft.len() soft-jet points of the 2.5.5 comparison (@mg255). The
    $J\/psi$ and $Upsilon$ ones are rescued in quadruple precision (code 323)
    and agree with the reference to
    #sci(calc.max(..vmg.soft.filter(s => s.case in ("gg_jpsig", "gg_upsg")).map(s => s.qp_vs_ref)))#[;]
    of the $eta_c$ and $eta_b$ ones, one is rescued (below) and the others
    pass in double precision (code 213), within
    #sci(calc.max(..vmg.soft.filter(s => s.code < 300).map(s => s.dp_vs_qp))) of forced
    quadruple precision.

  *The heavy quarks of the 2.5.5 setup.* @mg255 decoupled the $b$ and $t$
  quarks with masses of $10^4$ GeV until 2026-11-27, and the rounding of their counterterms
  ($M^2$-enhanced, @mg255) is what is left at the soft points. With them,
  double precision is within #sci(vmg.dp_vs_qp) of forced quadruple precision
  at all #vmg.points points, the largest at the softest $g g -> eta_c thin g$
  point ($sqrt(s) = 3.1015$ GeV, estimate $7.7 dot 10^(-6)$). At
  $g g -> eta_b thin g$, `PS.input` ($sqrt(s) = 11.1552$ GeV, a 1.5 GeV gluon
  with $p_T = 0.9$ MeV), even quadruple precision is
  #sci(vx.etab_point.mt1e4_vs_ref) from the reference, in both loop
  directions#if vx.etab_point.directions == 0 [ (bit-identical)] else [ (#sci(vx.etab_point.directions) apart)],
  and $m_t = 10^5$ GeV moves it to #sci(vx.etab_point.mt1e5_vs_ref). With the
  top excluded from the loops it agrees to #sci(vx.etab_point.qp_vs_ref): the
  2.5.5 reference is right there.

  *With the heavy quarks excluded from the loops* instead (`/ t t~ b b~`, for
  bottomonium `/ t t~`), the setup of the $e^+ e^-$ references (@analytic),
  every point is stable (#vx.rescued rescued), quadruple precision agrees with
  the reference to #sci(vx.qp_vs_ref) ($c_1$ to #sci(vx.qp_vs_ref_c1)) and
  double precision to #sci(vx.dev_now), the soft points included
  (#sci(vx.soft_dp_vs_qp) from quadruple precision). @tab:mg255 now uses this
  setup too (with the pin `e4f03f1`, @pine4f).

  *MadLoop's estimate against forced quadruple precision.* It is below the
  double-precision error at #vmg.estimate_below.count of the #vmg.points points
  with the $10^4$ GeV quarks (errors up to #sci(vmg.estimate_below.max_error))
  and at #vx.estimate_below.count with the quarks excluded (errors up to
  #sci(vx.estimate_below.max_error)), all far inside `MLStabThres`. The largest
  ratio is at the softest $u overline(u) -> eta_c thin g$ point
  ($sqrt(s) = #fixed(vx.estimate_below.worst.sqrts, 4)$ GeV): an error of
  #sci(vx.estimate_below.worst.error) against an estimate of
  #sci(vx.estimate_below.worst.accuracy), in both setups. Traced
  (`research/estimate_gap`): the error sits in two pentagons, those of
  $u$, $overline(u)$, the 1.5 MeV gluon and both constituents. TIRust's tensor
  integrals there are right (to $1.7 dot 10^(-12)$ of the largest, against
  quadruple precision) but large, up to $2.5 dot 10^8$, since the pentagon is
  nearly degenerate. Their contraction with MadLoop's loop coefficients
  cancels by $5 dot 10^4$. MadLoop builds those coefficients in double
  precision, with errors of $5 dot 10^(-14)$ of the largest. That gives
  $3 dot 10^(-9)$ per pentagon. Quadruple-precision coefficients rounded to
  double give $5 dot 10^(-13)$. Both loop directions contract the same
  coefficients (with a tensor-integral library only the integrals are
  recomputed), so MadLoop's test cannot see it; one rotation of the point
  (`NRotations_DP = 1`) does (estimate $5.1 dot 10^(-9)$). Bound-state
  outputs now add a contraction-rounding term to the estimate,
  $K epsilon sum_j |c_j I_j|$ over the loops relative to the finite part,
  with $K = 300$ calibrated at 550 points of 18 processes
  (`research/estimate_gap`, @stability-v16). It gives $2.8 dot 10^(-9)$ at this
  point. The counts above are of the estimate before the term. The $""^3 S_1^((8))$
  channels have a second gap the term does not cover: at 203 GeV the charm
  bubble on the gluon that carries the octet sits at its threshold,
  $p^2 = 4 m_c^2$, which double precision misses by $2 dot 10^(-13)$ after
  the boost. That costs $4 dot 10^(-8)$, the same in both loop directions.
  Bound-state outputs now put such a loop invariant exactly on its threshold
  $(m_i + m_j)^2$ when it lies within the rounding of its momentum components
  (`TIRUST_SNAP_THRESHOLDS`): at six points at 203 GeV of $g g$ and
  $u overline(u) -> c overline(c) thin [""^3 S_1^((8))] thin g$ the error falls
  from $3$–$5 dot 10^(-8)$ at the threshold points to below $10^(-12)$, under
  MadLoop's estimate (`research/estimate_gap`, `snap_check.py`).

  *Everything else* reproduces its record, as @tab:v16all shows: the P-wave
  poles are closer to the prediction than on 48958d1 and 370b632, and the
  $e^+ e^-$ two-onium results are bit-identical. The tables of the sections
  above stay on the revisions of their records, apart from those rerun on the
  pin (@pine4f).
]

= The former pin 6ba4b53 <pin6ba>

On 2026-11-27 MadGraph's TIRust pin moved from `1c130a81` to TIRust main
`6ba4b53` (MadGraph7 PR \#557, on `onia_loop` as `47557d1af4`). It was the pin
until 2026-12-08 (@pine4f); in this chapter "the pin" is `6ba4b53`. It has
TIRust PRs \#47, \#55, \#56 and \#58: the degenerate lanes of the binary128
path, the raised powers at threshold, the two-onium lanes and two dotted
propagators. MadGraph's bridge was unchanged apart from the pin.
- *The tables on the pin.* @analytic, @tab:mg255 and the TIRust column of
  @tab:reducers were rerun on it. These records are in git at `e88930756f`; the
  tables now show those of `e4f03f1`. The records of the old pin are kept as
  `data/raw/v16all/pinned1c130a81_*`, and @tab:v16all compares with them.
  - $e^+ e^- -> J\/psi thin eta_c$: every point is stable (code 213). On
    2026-11-27 the results were bit-identical to those of 08cca00 and
    da7902b. The rerun of @analytic at `feb08a8fb2`, after the threshold snap
    `d5d9eb6f83`, is within $8 dot 10^(-9)$ of them and closer to Gong and Wang.
  - The 2.5.5 comparison: all 161 points were stable (one rescued in quadruple precision), against
    123 with the old pin. The near-threshold points the old pin refused were
    within MadLoop's estimate. The largest deviation was $3.4 dot 10^(-7)$, at
    $u overline(u) -> eta_c thin g$, $sqrt(s) = 3.11$ GeV (estimate
    $1.1 dot 10^(-6)$). da7902b with the bridge patch v16 is closer there
    ($<= 1.4 dot 10^(-8)$, @v16all): its pentagon commits (TIRust PR \#71) are
    not in this pin, but in `e4f03f1`.
- *Every example of @v16all on the pin.* That campaign was repeated with a
  build of the pin's source and bridge (`data/raw/pin6ba/campaign`). Against
  the da7902b records, no return code changes anywhere:
  - the validation cases are identical;
  - the 16 P-wave checks agree within $10^(-10)$ ($c_1$ within
    $7 dot 10^(-9)$);
  - the $J\/psi$ polarisations, $J\/psi thin chi_(c J)$, the heavy-quark
    floor, $e^+ e^- -> chi_(c 0) thin h_c$ and the $B_c$ P waves agree within
    $10^(-8)$;
  - the 1000 GeV double-precision rows of table 2 of @appb are unstable with
    both.
- *P waves on MadGraph's bridge.* The pin's installation has raised powers,
  so MadGraph writes P-wave outputs with it. The two-P-wave acceptance
  tests pass on it without a bridge patch: $e^+ e^- -> chi_(c 0) thin h_c$,
  $g g -> chi_(c 0) thin chi_(c 0)$ and
  $u overline(u) -> chi_(c 0) thin c overline(c)[""^3 P_0^((8))]$. The other
  processes of @tab:v16 were not rerun on it.
- *Near threshold.* The `onia_fks` session found these points in
  $p p -> J\/psi + "jet"$ at 20 GeV ($m_c = 1.5$ GeV, $mu_R = 3$ GeV,
  `data/raw/pin6ba/threshold`). With the old pin, $g g -> J\/psi thin g$ is
  unstable just above threshold:
  - the quadruple-precision rescue hits a floating-point exception, as the
    binary128 path refuses the Coulomb lanes;
  - the double-precision accuracies are 5–40%;
  - of 40 random points at each energy, 40 are unstable at
    $sqrt(s) = 3.02$ GeV and 5 at 3.8 GeV.

  With the pin all 280 points at 3.02–3.8 GeV are stable in double precision
  and within $8.6 dot 10^(-8)$ of quadruple precision. So are the eight points
  of the `onia_fks` run that failed its pole check, whose ratio of the two
  poles now equals MadFKS's to $10^(-8)$. A jet within $10^(-4)$ rad of the beam
  ($|t|\/s approx 10^(-9)$) stays unstable even in quadruple precision with
  every revision. Its weight is negligible: the Born is flat there, and the
  phase space goes as $theta^2$.
- *Stability profiles* (@stability-pin): every S- and P-wave profile was
  rerun on the pin. No point is refused, and no S-wave point is at or
  above $10^(-3)$. MadGraph's bridge had neither the binary64 gate nor the
  relation tiers then, so the $J\/psi$, $Upsilon$ tail above $10^(-6)$ stays
  (1.9% and 1.7% at 1 TeV), and the P-wave estimates are those of 48958d1
  and 370b632: at 1 TeV 75% of the $u overline(u) -> chi_(c 0) thin g$
  points need the quadruple-precision rescue.
- *Not in this pin:* TIRust PR \#71 (da7902b, the rank-7 pentagons
  without Gram determinants; merged into TIRust main as 654045f on
  2026-11-28) and the bridge patch v16 (the 80-bit switch, @ep, with the
  gate and the relation tiers). MadGraph's bridge refused loops with more
  than six propagators or rank above 6. All of this came with `e4f03f1`
  (@pine4f).

= The pin e4f03f1 <pine4f>

On 2026-12-08 the pin moved from `6ba4b53` to TIRust main `e4f03f1`, and
MadGraph's bridge to version 16 (`899bfb3dc4`, `d94fb2ec7c`; fixes that go with
them in `231725ba8a`). TIRust now has the rank-7 pentagons (PR \#71) and the
integrals of two bound states with unequal constituent masses (PR \#110). The
bridge has the binary64 gate, the relation tiers and the extended inputs of the
80-bit switch (@ep), and takes loops of up to seven propagators and rank 7. Unless a
date is given, the checks below ran on 2027-01-01 at `16d04046cc` and `e88930756f`, which
differ only in the documentation (`data/raw/pin_e4f`).
- *The tables on the pin.* @analytic, @twotwo, @tab:reducers, @tab:mg255 and
  @tab:pwave now show it. The times per point in them are those of a busy host.
  - The validation: all 2000 points of 20 cases are stable in double
    precision (code 213). They equal the `6ba4b53` records or agree within
    MadLoop's accuracy estimate, except two $g g -> J\/psi thin g$ points, which
    moved by 1.29 and 1.20 times it ($1.1 dot 10^(-10)$ and $6.3 dot 10^(-10)$, relative).
  - The reducers: every library is in the state of the earlier record.
  - The 2.5.5 comparison: all #mg.map(c => c.stable).sum() points are stable, at most
    #sci(worst-mg) from the reference ($3.4 dot 10^(-7)$ with `6ba4b53`). Eight
    points near threshold that passed in double precision before are now
    rescued in quadruple precision (code 213 → 323).
- *The campaign of @v16all*, repeated against the `6ba4b53` records:
  - the 16 P-wave checks agree within $10^(-10)$ (the poles within
    $7 dot 10^(-9)$), and are identical to the da7902b records;
  - $J\/psi thin chi_(c J)$ agrees within $2 dot 10^(-7)$, and the poles of the
    $B_c$ P waves within $1.7 dot 10^(-11)$;
  - with $b$, $t$ at $10^4$ GeV all 161 points are stable, as on da7902b.
- *Two P waves.* $g g -> chi_(c 1) thin chi_(b 0)$ at 20 GeV reproduces its da7902b
  record (@tab:v16) to $3 dot 10^(-14)$ at both points, and
  $g g -> c overline(c)[""^3 P_2^((8))] thin c overline(c)[""^3 P_1^((8))] thin g$ (2027-01-02)
  to $2 dot 10^(-10)$ in each loop direction, with the 1/ε as predicted to $4 dot 10^(-11)$. None
  of the 3470 and 73074 integral calls of a loop direction is refused.
- *Weak point 1: quadruple precision.* When it is forced (`CTModeRun` 4), TIRust
  refuses some integrals, and MadLoop always reports the point unstable (code 420,
  accuracy 1). Its values must not be used then: some are right, but the finite
  part was off by up to 61% at the points of @tab:mg255 and by up to 3.1 times its
  size in `research/swave22`.
  - It happens at 5 of the 161 points of @tab:mg255 (one kinematic point,
    $sqrt(s) = 203.1$ GeV, in the five charm channels), at the same point for each
    $J\/psi$ polarisation, at one of the two points of the manuscript's table 2
    (@tab:appb-ee) at 100 GeV and at 1 TeV, in 30 of 108 evaluations of
    `research/swave22` (2026-12-09), at one of the six points of @tab:aabcbc, and at
    the four of them that were boosted along $z$ (finite part off by up to 32%).
  - The cause, traced at the five points of @tab:mg255 and for $g u -> eta_c thin u$
    boosted along $z$: in the gluon–charm–gluon triangle whose outer lines join the
    constituents, the propagators are linearly dependent. TIRust checks this
    identity. It holds to $3.7 dot 10^(-31)$–$4.4 dot 10^(-30)$ there, and the limit
    is $1.2 dot 10^(-32)$. In $gamma gamma -> B_c^+ B_c^(*-)$ the identity is that of a box
    of two constituents and two gluons; for all but one of the refused integrals it holds only to
    $1.2 dot 10^(-32)$–$2.9 dot 10^(-31)$. The other refusals of this list were not traced.
  - MadLoop's default mode serves these S-wave points in double precision, the
    five of @tab:mg255 within $1.3 dot 10^(-10)$ of the reference. Double precision
    does not replace the two refused points of the manuscript's table 2: it fails at
    1 TeV (code 410), and at 100 GeV its 1/ε is off by $2.6 dot 10^(-4)$.
  - *Two $B_c$ states* lose points in the default mode too. The 43 points checked
    here ($g g$, $u overline(u)$ and $e^+ e^- -> B_c^+ B_c^-$, 2026-12-08,
    `docs/onia_loop.md`) are stable in double precision. In an FKS run of
    `onia_fks` (2026-12-09), 0.6–1% of the $g g -> B_c^+ B_c^-$ points were unstable
    and not rescued. One of them, at 700 GeV, was traced here: TIRust refuses
    integrals in both precisions, and MadLoop flags the point (code 420).
  - *Toponium with a jet at low $p_T$*, $g g -> t overline(t)[""^3 S_1^((8))] thin g$ at 2.2–3.4 TeV with
    $p_T$ of 0.5–10 GeV, reported by `onia_fks`. Most points fail MadLoop's double-precision test
    and need the rescue. Of 48 points here (2027-01-02, with the model of `onia_fks`), 18 end unstable
    (code 420), 23 are rescued and 7 are stable in double precision. `onia_fks` finds 111 of 303 unstable,
    and none with `6ba4b53`. In six points traced, TIRust refuses 12 of 2940 quadruple-precision
    integrals and none in double precision: boxes of two gluons and two top quarks, whose
    identity holds to $1.1 dot 10^(-33)$–$1.4 dot 10^(-33)$ (`data/raw/pin_e4f/toponium_jet`).
- *Weak point 2: charmonium with a jet at high energy*, S waves included. At 1 TeV
  (setup A of @stability) TIRust refuses in double precision 5732 of 10000 points of
  $g g -> eta_c thin g$ and of $g g -> J\/psi thin g$, 1154 of 2000 of
  $u overline(u) -> chi_(c 0) thin g$ and 1212 of 2000 of $g g -> chi_(c 0) thin g$. With
  `6ba4b53` it refused none of them.
  - *S waves, by energy* (`data/raw/pin_e4f/swave_jet_energy`; 48 points each, $p_T >= 50$ GeV).
    None is refused at 200, 300 and 500 GeV. At 1, 2 and 5 TeV double precision is refused at
    29, 33 and 47 points for $g g -> eta_c thin g$ and $g g -> J\/psi thin g$, and at
    4, 18 and 47 for $g u -> eta_c thin u$ and $u overline(u) -> eta_c thin g$.
  - *S waves, default mode.* The quadruple-precision rescue serves none of the points refused at
    1 TeV, and 8 of 47 at 5 TeV. The others are reported unstable (code 420). There is no
    switch for them: they need the TIRust fix.
  - *$chi_(c 0)$.* The quadruple-precision rescue rarely helps. Of 24 points at 1 TeV
    (2026-12-08), 13 ($u overline(u)$) and 15 ($g g$) end unstable in the default
    mode. Forced quadruple precision is refused at 21 of the 24 ($u overline(u)$).
  - With `#PWaveExtendedPrecision` on (@ep) none of the 2000 $u overline(u)$ and
    2000 $g g$ points is refused (@stability-e4f). At 20 GeV no point is refused, even
    with the switch off. Nor is any $u overline(u) -> chi_(b 0) thin g$ point at 1 TeV.
  - Use the switch for a charmonium P wave with a jet at high energy. It costs 5 to
    6 times the time. FKS outputs do not have it, so their virtuals at high energy
    need the TIRust fix.
- *Next.* TIRust's developers are preparing a fix for both weak points; no verified version is
  out. According to their own tests (2027-01-02) a first version serves the traced S-wave and toponium integrals, except
  those in double precision at 5 TeV. For toponium at low $p_T$ it still refuses integrals at 8 of 200
  points at 2.2–3.4 TeV and at about half of them from 5 TeV on; they are extending it. Some $B_c$ integrals are expected to stay refused,
  and for $e^+ e^- -> chi_(c 0) thin h_c$ it is not known.
- *Not rerun yet:* $g g -> chi_(c 0) thin chi_(c 0)$ and
  $u overline(u) -> chi_(c 0) thin c overline(c)[""^3 P_0^((8))]$; the finite differences of
  @tab:fd2; the paired timing (@perf);
  and the sections on decays and loop-induced processes, which keep their
  `6ba4b53` results.

= Stability profiles <stability>

These profiles follow appendix C of arXiv:1604.01363 (Hirschi, Peraro), which
characterises MadLoop's reductions by its own double-precision accuracy
estimate over random phase-space points.
- *Points.* Random points with $p_T > p_T^"min"$ for every final-state particle
  and $Delta R > 0.5$ between them.
- *Accuracy.* For each point, MadLoop's estimate combines its two tests: the
  reversed loop direction, a pass in which TIRust also moves each invariant
  by one unit in its last place, and one Lorentz rotation of the point
  (`NRotations_DP = 1`). For bound states it is at least the counterterm
  rounding estimate (@mg255), and, since 2026-11-27, the contraction-rounding
  estimate (@v16all; not in the profiles below but in those of the pin `6ba4b53`,
  @stability-pin, and in a rerun of @stability-v16).
- *No rescue.* The quadruple-precision rescue is switched off
  (`MLStabThres` $= 10^(99)$), so what is recorded is the double-precision
  estimate. A refused integral sets it to 1.
- *Setups.* Setup A is the paper's, $sqrt(s) = 1$ TeV with $p_T > 50$ GeV;
  setup B is a quarkonium-scale one, $sqrt(s) = 20$ GeV with $p_T > 2$ GeV.
- *Samples and models.* $10^4$ points per $2 -> 2$ process (the paper used
  $10^5$) and $2 dot 10^3$ for each P-wave colour singlet, with physical masses:
  - charmonium with `loop_sm_onia-c_mass` ($m_c = 1.55$ GeV, massive $b$ and
    $t$, $n_l = 3$);
  - bottomonium with `loop_sm_onia-no_tau_mass` (massless charm,
    $m_b = 4.7$ GeV, $m_t = 173$ GeV, $n_l = 4$).

  The $u overline(u)$ P waves and the P-wave colour octets use TIRust 48958d1. The $g g$ P waves,
  $g g -> chi_(c 0) thin g$ and $g g -> chi_(b 0) thin g$, use TIRust 370b632
  (PR \#56), because 48958d1 refuses their doubled-gluon pentagons. Every
  process but the reference is also run with TIRust 5025e12 (head of PR \#56;
  not in the old pin) and a bridge patch for its _relation tiers_ and a binary64 gate.
  Every P wave is run a third time with the _80-bit switch_ on
  (`#PWaveExtendedPrecision`, @ep): TIRust d17085a (PR \#56) with the
  bridge patch v2, which adds low words and extended inputs to the gate and
  the relation tiers. MadGraph's own bridge has all of this since the pin
  `e4f03f1` (@pine4f).
- *P-wave colour octets.* $e^+ e^- -> Q overline(Q) thin [n^((8))] thin g$ for
  $n = ""^3 P_0, ""^3 P_1, ""^3 P_2, ""^1 P_1$, the charmonium octets of the
  $2 -> 2$ pole checks (@tab:pwave22) and their bottomonium analogues, in a
  figure of their own (@fig:stability-octets).
- *Reference.* $g g -> t overline(t) thin g$, of the paper's first process
  class, with MadLoop's default chain, as a reference.
- *The former pin.* Every S and P wave again on `6ba4b53`, the pin from
  2026-11-27 to 2026-12-08 (@stability-pin).
- *The pin.* All of them again on `e4f03f1`, in @stability-e4f.

#figure(caption: [Fraction of the points whose double-precision accuracy estimate is at least $Delta$ (cumulative, logarithmic axes), charmonium top, bottomonium bottom. Colour: the process (a bottomonium process has that of its charmonium analogue). Line style: the TIRust build, solid the old pin `1c130a81` (S waves), 48958d1 or 370b632 (P waves), dotted 5025e12 (PR \#56) with the bridge's gate and relation tiers, dash-dotted the P waves with the 80-bit switch (@ep); dashed: the reference. The vertical line marks $Delta = 10^(-3)$, MadLoop's rescue threshold (`MLStabThres`).])[
  #image("figures/stability.svg", width: 100%)
] <fig:stability>

#figure(caption: [As @fig:stability, for the P-wave colour octets $e^+ e^- -> Q overline(Q) thin [n^((8))] thin g$ with TIRust 48958d1 (solid), 5025e12 with the bridge's gate and relation tiers (dotted, PR \#56) and with the 80-bit switch (dash-dotted, @ep), charmonium (top) and bottomonium (bottom). The colours here mark the state; at 1 TeV the $""^3 P_0^((8))$ and $""^3 P_2^((8))$ curves lie on top of each other. Dashed: the reference process.])[
  #image("figures/stability_octets.svg", width: 100%)
] <fig:stability-octets>

#figure(caption: [The profiles in numbers (the table view of @fig:stability, @fig:stability-octets and, for TIRust da7902b and the former pin `6ba4b53`, @fig:stability-v16, @fig:stability-v16-octets, @fig:stability-pin and @fig:stability-pin-octets): the reducer, the number of points, the fractions of points with an estimate of at least $10^(-3)$ and $10^(-6)$, the median estimate and the median time per point with the three double-precision evaluations of the test.])[
  #tstyle(table(columns: (auto, auto, 1fr, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, center, left, right, right, right, right, right),
    table.header([Process], [setup], [reducer], [points], [$>= 10^(-3)$], [$>= 10^(-6)$], [median], [ms/pt]),
    ..stab.map(c => (text(8.4pt, font: "Libertinus Serif", eval(c.label, mode: "math")), [#c.setup], text(7pt)[#c.reducer], [#c.npoints],
      table.cell(fill: if c.frac_1e3 <= 0.01 { good } else { warm })[#fixed(100 * c.frac_1e3, 2)%],
      [#fixed(100 * c.frac_1e6, 2)%], sci(c.median), ms2(c.ms))).flatten()))
] <tab:stability>

#box-note[
  - *Refusals of the old pin.* The S-wave profiles of the figures above use
    `1c130a81`, the pin until 2026-11-27. The plateaus of the S-wave processes are the
    same points in all three processes of a family, reported unstable with
    estimate 1 because that revision refuses integrals there. They are 3.0% (charmonium) and 3.0% (bottomonium) in setup A, and
    1.2% and 1.7% in setup B.
    - Most are forward jets, $|cos theta| > 0.95$. In setup A this means
      every point with $p_T < 100$ GeV and 44% of those between 100 and
      150 GeV (charmonium).
    - In setup B, bottomonium also has refusals around $theta = 90 degree$,
      where $t approx u$: 16% to 42% of the points with $|cos theta| < 0.05$.
    - TIRust 5025e12 (PR \#56) serves all of them. With the bridge's binary64
      gate no S-wave point is then above $10^(-6)$, in either setup, and
      every point is stable. The former pin `6ba4b53` serves them too, without
      the gate (@stability-pin).
  - *S waves otherwise.* Apart from the refusals, the S-wave profiles are
    steep: the median estimate is $10^(-13)$ to $10^(-8)$, and no point is
    between $10^(-3)$ and 1.
    - With the old pin, the $J\/psi$ and $Upsilon$ processes have a
      tail between $10^(-6)$ and $10^(-3)$: 1.4% and 1.3% of the points at
      1 TeV, at most 0.03% at 20 GeV.
    - The tail is a true double-precision error. At 16 of its points
      ($g g -> J\/psi thin g$, 1 TeV), against quadruple precision,
      5025e12 without the gate is off by $1.2 dot 10^(-8)$ to
      $3.2 dot 10^(-6)$ (MadLoop's estimate is at least twice that), and the
      old pin by as much at ten of them and by $1.1$ to
      $1.7 dot 10^(-5)$ at five. With the gate, 5025e12 is off by at most
      $2.3 dot 10^(-10)$.
    - It is the bridge's binary64 gate (patch 0006, MadGraph7\#528) that
      removes it, not the TIRust revision. It sends lanes whose conditioning
      is below $10^(-10)$ (TIRust's default: $10^(-12)$) to the double-double
      tier. Without it, 5025e12 keeps the tail: 1.8% ($J\/psi$) and 1.7%
      ($Upsilon$) of the points at 1 TeV are above $10^(-6)$, the largest at
      $10^(-4)$. In production settings the gate costs nothing measurable here
      ($g g -> J\/psi thin g$: 88 ms per point with it, 89 without).
  - *The P-wave singlets at 1 TeV.* At $sqrt(s) = 1$ TeV the estimate is above
    $10^(-3)$ at 75% of the $u overline(u) -> chi_(c 0) thin g$ points, 40% of the
    $g g -> chi_(c 0) thin g$ points, 8.8% of the $u overline(u) -> chi_(b 0) thin g$
    points and 0.2% of the $g g -> chi_(b 0) thin g$ points. At 20 GeV no singlet
    point is.
    - The derivative of the threshold amplitude cancels the more strongly
      the smaller $M\/sqrt(s)$ is: $3 dot 10^(-3)$ for $chi_(c 0)$ against
      $10^(-2)$ for $chi_(b 0)$.
    - *Diagnosis* (24 points each, `research/pwave_stability`): against
      quadruple precision, 4/24 ($u overline(u)$) and 1/24 ($g g$) are truly above
      $10^(-3)$ (largest $3.4 dot 10^(-2)$ and $3.9 dot 10^(-2)$).
    - Replacing only the double-precision TIRust pentagons with a doubled
      propagator by their quadruple-precision values brings the ten points
      tested to $6 dot 10^(-7)$–$2.4 dot 10^(-5)$. These pentagons have the heavy line
      between the two constituents doubled, and a vanishing Gram determinant
      (both constituents carry $P\/2$). Their arrays are off by only
      $5 dot 10^(-12)$, but the P-wave sum amplifies that by about $10^8$.
    - The reversed-loop pass meets the same pentagons less accurately (up to
      2.3 off), so MadLoop's estimate is pessimistic as well. With accurate
      pentagons both passes agree to about $10^(-6)$.
    - With these builds the points are rescued in quadruple precision in
      production. On the pin `e4f03f1` TIRust refuses this rescue at most of
      the $chi_(c 0)$ points checked (@pine4f). Sending
      these lanes from MadLoop through TIRust's quadruple-precision path works
      for $u overline(u) -> chi_(c 0) g$ (largest error $5 dot 10^(-5)$), but not
      for $g g -> chi_(c 0) g$: its threshold relations hold only to
      double-precision rounding, and that path refuses them.
  - *The fix in TIRust: relation tiers* (PR \#56, at 5025e12; dotted in
    @fig:stability). Lanes
    that TIRust serves through an affine relation (a constant identity or a
    Coulomb partial fraction) are evaluated again in double-double, from the
    same double-precision inputs. The bridge enables this for calls with
    raised powers only, i.e. for the P waves.
    - No P-wave point is then above $10^(-3)$. At 1 TeV the median estimate is
      $3.9 dot 10^(-5)$ ($u overline(u) -> chi_(c 0) thin g$), $8.1 dot 10^(-6)$
      ($g g -> chi_(c 0) thin g$), $3.1 dot 10^(-7)$ ($u overline(u) -> chi_(b 0) thin g$)
      and $8.0 dot 10^(-8)$ ($g g -> chi_(b 0) thin g$); the largest is
      $2.3 dot 10^(-4)$.
    - Against quadruple precision at the same 24 points, the largest error
      drops from $3.4 dot 10^(-2)$ to $2.7 dot 10^(-5)$ ($u overline(u)$) and from
      $3.9 dot 10^(-2)$ to $4.2 dot 10^(-6)$ ($g g$), the level the
      quadruple-precision pentagons gave above. The reversed pass agrees
      (largest $4.3 dot 10^(-5)$), and MadLoop's estimate is at least 1.8 times
      the true error at every one of these points.
    - Cost (paired runs with 14f2696, which costs the same as 8b436f9 within
      3%; MadLoop's default settings): at 1 TeV no point needs
      the quadruple-precision rescue any more, and the mean time per point
      falls from 3.5 s to 0.10 s ($u overline(u) -> chi_(c 0) thin g$) and from
      18 s to 1.2 s ($g g -> chi_(c 0) thin g$). At 20 GeV, where nothing was
      rescued, the double-double lanes add 49% ($u overline(u)$: 66 to 99 ms) and
      18% ($g g$: 0.92 to 1.08 s).
    - *What is left* at 1 TeV is the double-precision floor. Two tests at the
      24 points (`research/pwave_stability`) show that rounding only the
      integrals to double, with MadLoop in quadruple precision, leaves the
      error as it is. So does rounding only MadLoop's loop coefficients,
      with exact doubled-line integrals and contractions. Lowering it needs
      both beyond double precision. The quadruple-precision rescue does it
      at about 40 times the time; the opt-in 80-bit switch of @ep does it at
      5 to 6 times. At the default threshold no point needs the rescue.
    - The P-wave checks of @pwave are unchanged with it: the same finite parts
      within $10^(-10)$, and the poles as predicted to $5 dot 10^(-11)$.
    - Without the gate, 5025e12, 8b436f9 and 14f2696 (the commit that
      introduced the relation tiers) give the same results: bit-identical but
      for estimates of about $10^(-12)$ in the $g g$ channels at 20 GeV. The
      gate leaves the P-wave checks bit-identical and the errors at the 24
      points the same; it only lowers the largest $g g$ estimate at 20 GeV,
      from $9 dot 10^(-7)$ to $3 dot 10^(-8)$.
  - *The P-wave octets* (@fig:stability-octets). No point of
    $e^+ e^- -> Q overline(Q) thin [n^((8))] thin g$ has an estimate above
    $10^(-4)$, in either setup. The largest is $2.2 dot 10^(-5)$, for
    $c overline(c) thin [""^1 P_1^((8))]$ at 1 TeV. These processes have boxes
    with a doubled propagator, but no pentagons.
    - At 1 TeV the $""^3 P_0$, $""^3 P_2$ and $""^1 P_1$ octets have a median
      estimate of $1.3$ to $1.5 dot 10^(-6)$ (charmonium) and $2.4 dot 10^(-8)$
      (bottomonium). The $""^3 P_1$ octet stays below $10^(-10)$.
    - Against quadruple precision (24 points of
      $e^+ e^- -> c overline(c) thin [""^3 P_0^((8))] thin g$ at 1 TeV,
      `research/pwave_stability`), the true error is at most
      $7.7 dot 10^(-8)$. The estimate comes from the reversed-loop pass,
      which is off by $1.5 dot 10^(-7)$ to $2.5 dot 10^(-6)$, so it is
      pessimistic here as well.
    - At 20 GeV every estimate is below $2 dot 10^(-10)$.
    - With TIRust 5025e12 the charmonium octets at 1 TeV drop to a
      median of $7 dot 10^(-8)$ to $10^(-7)$, with no point at or above
      $10^(-6)$, and the bottomonium ones to $10^(-9)$. The cost is about 20%
      ($c overline(c) thin [""^3 P_0^((8))]$: 25 to 30 ms per point).
  - *The reference.* For $g g -> t overline(t) thin g$, 0.04% of the points are
    above $10^(-3)$, which is the steep profile of the paper's first process
    class.
]

== The profiles on TIRust da7902b <stability-v16>

Every S- and P-wave profile was run again on 2026-11-27 with TIRust da7902b
and the bridge patch v16, the candidate of @twopw16 and @v16all (case suffix
`16`), and every P wave also with the 80-bit switch on that build (suffix
`16ep`; v16 has the extended inputs). @fig:stability-v16 and
@fig:stability-v16-octets show them against the builds of the records, and
@tab:stability lists them after the others.

#figure(caption: [As @fig:stability, on TIRust da7902b with the bridge patch v16 (dotted) and with the 80-bit switch on that build (dash-dotted, P waves), against the builds of the records (solid: the old pin `1c130a81` for the S waves, 48958d1 and 370b632 for the P waves). Dashed: the reference.])[
  #image("figures/stability_v16.svg", width: 100%)
] <fig:stability-v16>

#figure(caption: [As @fig:stability-octets, on TIRust da7902b with the bridge patch v16 (dotted) and with the 80-bit switch (dash-dotted), against 48958d1 (solid).])[
  #image("figures/stability_v16_octets.svg", width: 100%)
] <fig:stability-v16-octets>

#box-note[
  - *No point at or above $10^(-3)$* in any of the 60 profiles. The
    refusals of the old pin `1c130a81` (the S-wave plateaus of 3% at 1 TeV) are
    gone, and no S-wave point is at or above $10^(-6)$, in either setup.
  - *The same estimates as the candidates before.* Without the 80-bit
    switch the estimates equal those of 5025e12 with the gate and relation
    tiers (to the three digits stored) at 98% of the 296000 points; the
    others are at 20 GeV, where they move by at most a factor 6 either way,
    with the same largest values. With the switch they equal those of
    d17085a with the bridge patch v2 at all 176000 points. The conclusions
    above for those builds hold for da7902b: at 1 TeV the median P-wave
    estimate is $3.9 dot 10^(-5)$ ($u overline(u) -> chi_(c 0) thin g$),
    $8.1 dot 10^(-6)$ ($g g -> chi_(c 0) thin g$), $3.1 dot 10^(-7)$
    ($u overline(u) -> chi_(b 0) thin g$) and $8.0 dot 10^(-8)$
    ($g g -> chi_(b 0) thin g$), the largest $2.3 dot 10^(-4)$, and the 80-bit
    switch lowers them by about $2000$.
  - *With the contraction-rounding term* of the estimate (@v16all), all 36
    profiles without the switch were run again
    (`research/estimate_gap/data/profiles_term_summary.json`). Still no point
    is at or above $10^(-3)$. The S-wave and 20 GeV medians rise by up to a
    factor 93, mostly from $10^(-13)$ to $10^(-11)$ ($g g -> eta_b thin g$ at
    1 TeV: $9 dot 10^(-11)$ to $8 dot 10^(-9)$). At 1 TeV 0.08% of the
    $g g -> J\/psi thin g$ points and 0.01% of the $g g -> Upsilon thin g$
    points are at or above $10^(-6)$ (largest $5 dot 10^(-6)$), where none
    was. The P waves at 1 TeV are unchanged; their estimate comes from the
    raised-power integrals. The figures and @tab:stability show the profiles
    before the term.
  - *Time.* The median time per point is 0.84 to 1.38 times that of
    5025e12, and 1.01 to 1.14 times that of d17085a with the switch. These
    runs are unpaired, on a shared host under a load of 250 to 320 of its
    384 threads, so this does not measure TIRust; the paired cost of the
    switch is in @tab:ep-cost.
]

== The profiles on the former pin 6ba4b53 <stability-pin>

Every S- and P-wave profile was run again on 2026-11-27 on `6ba4b53`, then the
pin, as installed in HEPTools, with MadGraph's bridge (@pin6ba; case suffix `6ba`,
outputs of `018f772126`). Unlike the profiles above, these estimates include
the contraction-rounding term (@v16all). @fig:stability-pin and
@fig:stability-pin-octets show them against the builds of the records, and
@tab:stability lists them last.

#figure(caption: [As @fig:stability, on the former pin `6ba4b53` (dotted), against the builds of the records (solid: the old pin `1c130a81` for the S waves, 48958d1 and 370b632 for the P waves). At 1 TeV each P-wave dotted curve lies on its solid one. Dashed: the reference.])[
  #image("figures/stability_pin.svg", width: 100%)
] <fig:stability-pin>

#figure(caption: [As @fig:stability-octets, on the former pin `6ba4b53` (dotted), against 48958d1 (solid). At 1 TeV the dotted curves of the $""^3 P_0^((8))$, $""^3 P_2^((8))$ and $""^1 P_1^((8))$ octets lie on their solid ones.])[
  #image("figures/stability_pin_octets.svg", width: 100%)
] <fig:stability-pin-octets>

#box-note[
  - *No refusals.* The pin serves every point of the 36 profiles (no
    estimate is 1). No S-wave point is at or above $10^(-3)$, in either
    setup: the plateaus of the old pin (3% at 1 TeV) are gone.
  - *The S-wave tail stays.* The bridge of this pin has neither the binary64 gate
    (patch 0006, MadGraph7\#528) nor the relation tiers of @stability; the
    bridge v16 of `e4f03f1` has both.
    - At 1 TeV 1.90% of the $g g -> J\/psi thin g$ points and 1.68% of the
      $g g -> Upsilon thin g$ points are at or above $10^(-6)$, the largest
      at $10^(-4)$, as with 5025e12 without the gate (1.8% and 1.7%). At
      20 GeV three points of each are, and three of $g g -> eta_b thin g$
      (largest $1.1 dot 10^(-5)$). Of the other S-wave profiles only one
      point is ($g g -> eta_c thin g$, 1 TeV: $1.2 dot 10^(-6)$).
    - It is a true error. At the first 16 tail points of
      $g g -> J\/psi thin g$ at 1 TeV
      (`research/pwave_stability/data/tail_jpsig_A_6ba4b53.json`), against
      quadruple precision, the pin is off by $1.2 dot 10^(-8)$ to
      $3.2 dot 10^(-6)$, and MadLoop's estimate is at least twice that. At
      the 15 of them that are among the points of the 5025e12 check in
      @stability, its double-precision values equal those of 5025e12
      without the gate to $1.2 dot 10^(-14)$, and the quadruple-precision
      values of both agree to $6 dot 10^(-15)$.
    - Apart from the tail, the S-wave medians are within 13% of those of
      da7902b with the bridge patch v16 and the contraction-rounding term
      (`research/estimate_gap/data/profiles_term_summary.json`).
  - *The P waves are those of 48958d1 and 370b632.* At 1 TeV every
    P-wave estimate equals that of the record's build at every point (to
    the three digits stored), apart from the $""^3 P_1^((8))$ octets, which
    stay below $10^(-10)$ and are raised by the contraction-rounding term.
    At 20 GeV that term raises the smallest estimates; the fractions at or
    above $10^(-6)$ are those of the records.
    - So without the relation tiers, at 1 TeV 75% of the
      $u overline(u) -> chi_(c 0) thin g$ points, 40% of the
      $g g -> chi_(c 0) thin g$ points, 8.8% of the
      $u overline(u) -> chi_(b 0) thin g$ points and 0.2% of the
      $g g -> chi_(b 0) thin g$ points are at or above $10^(-3)$, and in
      production MadLoop rescues them in quadruple precision. In the paired
      runs of @stability that costs 3.5 s and 18 s per point on average for
      the two $chi_(c 0)$ channels, against 0.10 s and 1.2 s with the tiers.
    - The charmonium octets keep 62% to 65% of their points at or above
      $10^(-6)$ at 1 TeV (largest $2.2 dot 10^(-5)$).
  - *Time.* The median times per point are 1.0 to 2.1 times those of the
    records. These runs are unpaired, three at once on a shared host under
    a load of 200 to 350 of its 384 threads, so this does not measure
    TIRust; the paired timing on this pin is in @perf.
]

== The profiles on the pin e4f03f1 <stability-e4f>

Every profile was run again on 2027-01-01 and 02 on the pin (`data/raw/pin_e4f/stability`; points, seed
and settings as before). The $chi_(c 0)$ and $chi_(b 0)$ were run with the 80-bit switch too. @fig:stability-e4f and
@fig:stability-e4f-octets show them against the former pin, and @tab:stability-e4f compares the numbers.

#figure(caption: [The profiles on the pin `e4f03f1` (solid; dash-dotted: with the 80-bit switch) against those on the former pin `6ba4b53` (dotted), charmonium top, bottomonium bottom. A curve that ends in a plateau has refused points. Dashed: the reference.])[
  #image("figures/stability_e4f.svg", width: 100%)
] <fig:stability-e4f>

#figure(caption: [As @fig:stability-e4f, for the P-wave colour octets $e^+ e^- -> Q overline(Q) thin [n^((8))] thin g$.])[
  #image("figures/stability_e4f_octets.svg", width: 100%)
] <fig:stability-e4f-octets>

#let se = json("data/stability_e4f.json")
#let se-pct(x) = if x == 0 { [0] } else if x < 0.001 { [#fixed(100 * x, 2)%] } else { [#fixed(100 * x, 1)%] }
#let se-ref(r) = if r == none { [—] } else if r.refused == 0 { [0] } else { table.cell(fill: warm)[#r.refused / #r.npoints] }
#let se-max(r) = if r == none { [—] } else { sci(r.max_served) }
#figure(caption: [The profiles on `6ba4b53` and on the pin `e4f03f1`: the points refused, the fraction of points with an estimate of at least $10^(-6)$ (refused points included), and the largest estimate of a served point. Last columns: with the 80-bit switch. A is 1 TeV, B is 20 GeV.])[
  #tstyle(table(columns: (3.2cm,) + (auto,) * 9, inset: (x: 3.5pt, y: 4pt),
    stroke: tstroke, fill: thead-fill, align: (left, center, right, right, right, right, right, right, right, right),
    table.header([Process], [], [`6ba`: refused], [$>= 10^(-6)$], [largest], [`e4f`: refused], [$>= 10^(-6)$], [largest], [80-bit: refused], [largest]),
    ..se.map(r => (box(text(8.4pt, font: "Libertinus Serif", eval(r.label, mode: "math"))), [#r.setup],
      se-ref(r.at("6ba")), se-pct(r.at("6ba").frac_1e6), se-max(r.at("6ba")),
      se-ref(r.e4f), se-pct(r.e4f.frac_1e6), se-max(r.e4f),
      se-ref(r.e4fep), se-max(r.e4fep))).flatten()))
] <tab:stability-e4f>

#box-note[
  - *Charmonium with a jet at 1 TeV* is refused at 57% of the S-wave points, $g g -> c overline(c)[""^1 S_0^((8))] thin g$
    included, and at 58% and 61% of the $chi_(c 0)$ points: weak point 2 of @pine4f. Bottomonium is not
    refused there, and at 20 GeV no S wave is.
  - *The tail of the vector states is gone.* At 1 TeV 2 of the 4268 served $J\/psi$ points and 1 of
    10000 $Upsilon$ points are at or above $10^(-6)$ (1.9% and 1.7% of the points on `6ba4b53`), the largest at
    $5.5 dot 10^(-6)$. At 20 GeV no S-wave point is. The gate does this; the median estimates stay those of `6ba4b53`.
  - *The P waves at 1 TeV gain one to two digits* from the relation tiers.
    - $chi_(b 0)$ and the $""^3 P_0^((8))$, $""^3 P_2^((8))$, $""^1 P_1^((8))$ octets have the estimates of da7902b
      with the bridge v16 (@stability-v16) at every point. No octet point is at or above $10^(-6)$; on `6ba4b53` 62% to 65%
      of the charmonium ones were. The $""^3 P_1^((8))$ octet, at most $9 dot 10^(-11)$, is unchanged.
    - The served $chi_(c 0)$ points equal those of da7902b at 78%. For $u overline(u) -> chi_(c 0) thin g$ 20 of the 846 served points are
      at or above $10^(-3)$ (largest $4.5 dot 10^(-3)$), where da7902b had none.
  - *$g g -> chi_(b 0) thin g$ at 20 GeV* loses 8 of 2000 points, which da7902b served. At each, TIRust refuses one
    pentagon of rank 5 with a doubled line: most miss a denominator identity by a few units of rounding. The quadruple-precision rescue serves all 8, with
    the poles right to $10^(-15)$. Until 7bad36d339 MadLoop still reported them as unstable (code 423); now they have the code 323.
  - *With the 80-bit switch* the four colour-singlet P waves have no refused point at 1 TeV; the largest estimate is
    $1.0 dot 10^(-7)$. The estimates equal those of da7902b with the switch at 95% or more of the points, and the others
    move by at most a factor 9 either way. At 20 GeV one $g g -> chi_(b 0) thin g$ point of 2000 is refused (code 410); the
    quadruple-precision rescue serves it (code 323). The octets were not run with the switch on this pin.
  - *Time.* The runs shared a full host, so their times measure nothing. The paired timing (@perf) has
    not been repeated on this pin.
]

== The 80-bit switch <ep>

`#PWaveExtendedPrecision .TRUE.` in `MadLoopParams.dat` (off by default)
runs the double-precision passes of an output with one P-wave state in
extended precision. That is the x87 80-bit format, 64 bits of mantissa
(binary128 on hosts without it). The PS point, the dual wavefunctions, the
loop coefficients, the projections and the contractions are computed in it.
TIRust's double-precision entry takes the integral inputs (shifts and
invariants) as binary64 hi + lo words and returns the result as hi + lo.
- *Generated code.* The extended code is MadLoop's quadruple-precision code
  with its names and kind changed. `madgraph/loop/onia_ep.py` derives it
  when the output is written; only the dispatch and the TIRust routines are
  in the templates. Outputs without a P-wave state are unchanged but for the
  card parameter.
- *TIRust.* The code is written only for an installation whose metadata
  has `raised_power_extended_inputs`. In the tables below that is TIRust d17085a (PR \#56)
  with the bridge patch v2 (gate, relation tiers, low words, extended
  inputs), and TIRust da7902b with the bridge patch v16, which has them
  too. Since 2026-12-08 MadGraph's own installation has them: the pin
  `e4f03f1` with the bridge v16 (@pine4f).
- *Check pass.* In its check pass (the reversed loop of MadLoop's
  stability test) TIRust moves the invariants by $2^(-52)$, one binary64
  unit. With extended inputs the bridge v2 moves them by
  $2^(-(b-1))$, $2^(-63)$ for $b = 64$ bits. With $2^(-52)$ the reversed
  pass kept a binary64 input error. MadLoop's mean of the two passes then
  gained only about one digit: 18 times ($u overline(u)$) and 24 times
  ($g g$) in the worst point.

#figure(caption: [The 80-bit switch at the 24 points of `research/pwave_stability` ($sqrt(s) = 1$ TeV), against quadruple precision: the largest and the median error of the finite part and the time per point, with `CTModeRun -1` (MadLoop's stability test, no rescue) or `CTModeRun 1` (one pass), TIRust d17085a with the bridge patch v2. On TIRust da7902b with the bridge patch v16 (2026-11-27) every error of the first three rows is the same to within $10^(-4)$ of its size and MadLoop's estimates are identical; its times are 1.02 to 1.33 times these (unpaired, on a loaded host).])[
  #tstyle(table(columns: (1fr, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, right, right, right, right),
    table.header([Mode], [$u overline(u) -> chi_(c 0) thin g$], [s/pt], [$g g -> chi_(c 0) thin g$], [s/pt]),
    [double precision, `CTModeRun -1`], [$2.9 dot 10^(-5)$ / $5.3 dot 10^(-6)$], [0.11], [$4.1 dot 10^(-6)$ / $1.1 dot 10^(-6)$], [1.01],
    [80-bit, one pass (`CTModeRun 1`)], [$2.2 dot 10^(-8)$ / $4.1 dot 10^(-9)$], [0.50], [$2.2 dot 10^(-9)$ / $6.0 dot 10^(-10)$], [5.10],
    [80-bit, `CTModeRun -1`], [$2.0 dot 10^(-8)$ / $2.5 dot 10^(-9)$], [0.54], [$2.3 dot 10^(-9)$ / $6.2 dot 10^(-10)$], [5.32],
    [80-bit, `CTModeRun -1`, check pass $2^(-52)$], [$1.6 dot 10^(-6)$ / $9.8 dot 10^(-8)$], [0.54], [$1.7 dot 10^(-7)$ / $4.1 dot 10^(-8)$], [5.45]))
] <tab:ep-accuracy>

#figure(caption: [Cost of the 80-bit switch: paired alternating runs of two copies of one output, off and on, in MadLoop's default settings (`CTModeRun -1`, rescue at $10^(-3)$, no rotation); median of the batch medians of the time per point, four pairs. TIRust d17085a with the bridge patch v2, and da7902b with the bridge patch v16 (2026-11-27, outputs generated at `86b1b68571`). No point was rescued in quadruple precision.])[
  #tstyle(table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, left, center, right, right, right, right),
    table.header([Process], [TIRust], [$sqrt(s)$], [points], [off, ms], [on, ms], [ratio]),
    [$u overline(u) -> chi_(c 0) thin g$], [d17085a + v2], [1 TeV], [200], [94.6], [548], [5.8],
    [$u overline(u) -> chi_(c 0) thin g$], [d17085a + v2], [20 GeV], [200], [94.3], [544], [5.8],
    [$g g -> chi_(c 0) thin g$], [d17085a + v2], [1 TeV], [48], [1029], [5519], [5.4],
    [$g g -> chi_(c 0) thin g$], [d17085a + v2], [20 GeV], [48], [1036], [5508], [5.3],
    [$u overline(u) -> chi_(c 0) thin g$], [da7902b + v16], [1 TeV], [200], [103.5], [580], [5.6],
    [$u overline(u) -> chi_(c 0) thin g$], [da7902b + v16], [20 GeV], [200], [97.3], [566], [5.8],
    [$g g -> chi_(c 0) thin g$], [da7902b + v16], [1 TeV], [48], [1116], [5640], [5.1],
    [$g g -> chi_(c 0) thin g$], [da7902b + v16], [20 GeV], [48], [1093], [5696], [5.2]))
] <tab:ep-cost>

#box-note[
  - *Accuracy* (@tab:ep-accuracy). One 80-bit pass reproduces the prototype
    of `research/pwave_stability` to the digit. MadLoop's stability test
    keeps it: about three digits more than double precision at 1 TeV.
  - *MadLoop's estimate* behaves as in double precision: an estimate, not a
    bound, and never 0. At the 24 points it is below the true error at 5
    points of each process, by at most a factor 4 ($u overline(u)$) and 3
    ($g g$). In double precision that happens at 3 and 1 points, by up to
    3 and 10.
  - *Cost* (@tab:ep-cost). 5.3 to 5.8 times double precision, at both
    energies, with no point rescued in quadruple precision (5.1 to 5.8 on
    da7902b with the bridge patch v16). The quadruple
    precision rescue of the whole point costs about 40 times.
  - *Profiles* (dash-dotted in @fig:stability and @fig:stability-octets, all
    P waves, both setups): no P-wave point has an estimate at or above $10^(-7)$; the largest is
    $9.9 dot 10^(-8)$, for $u overline(u) -> chi_(c 0) thin g$ at 1 TeV.
    - At 1 TeV the median estimate falls by a factor of about 2000 against
      5025e12: $3.9 dot 10^(-5)$ to $1.9 dot 10^(-8)$
      ($u overline(u) -> chi_(c 0) thin g$), $8.1 dot 10^(-6)$ to $3.8 dot 10^(-9)$
      ($g g -> chi_(c 0) thin g$), $3.1 dot 10^(-7)$ to $1.5 dot 10^(-10)$
      ($u overline(u) -> chi_(b 0) thin g$) and $8.0 dot 10^(-8)$ to
      $3.7 dot 10^(-11)$ ($g g -> chi_(b 0) thin g$).
    - The charmonium octets go from $10^(-7)$ to $5 dot 10^(-11)$, the
      bottomonium ones from $10^(-9)$ to $5 dot 10^(-13)$.
    - At 20 GeV every estimate is below $2 dot 10^(-11)$.
    - In these settings (three evaluations per point, the rotation included)
      the median time per point is 4.7 to 6.4 times that of the 5025e12 runs.
      Those runs were made on another day, so the ratio is not paired;
      @tab:ep-cost has the paired cost.
]

= Performance <perf>

MadLoop's standalone output compiled its Fortran without optimisation except
`polynomial.f`. Five changes of the generated code keep every result bit for
bit and are now on `onia_loop`:
- *A:* `-O2` for the MadLoop sources (they come before `FFLAGS`, which can still override them);
- *B:* the colour factors and split-order indices of the counterterm contraction tabulated at initialisation with the expressions they replace;
- *B2:* split-order tables in `CREATE_LOOP_COEFS`;
- *D:* the IEEE rounding and halting modes, which the private DP-terminal updaters need, checked once per coefficient batch instead of in every call. The fail-closed proof of these updaters certifies the new caller statements: a canonical block at the top level of the batch, no jump target between it and the private calls, its result ANDed into each captured INEXACT flag. Combined with the batch check, the updaters' frozen IEEE admission corpus (384 000 trials, every rounding mode and trap) gives the same answers as before;
- *E:* the `DHELAS` and `MODEL` libraries of the standalone output at `-O2` (`ALOHA_FLAG`, `MODEL_FLAG` in `make_opts`, which the proof admits with exactly that value).
The final campaign ran on 2026-12-03 at `9b466c0e3b`, on the pin of that day,
`6ba4b53` (not rerun on `e4f03f1`; the earlier one, at `4ba297a911`, is kept in
`data/raw/timing_4ba297a911`; its upper bounds were 0.67–0.86). Paired
alternating runs on this shared host (AMD EPYC 9754, shared with other
users' jobs), 15 pairs per process, each process pinned to a core that
was idle when it started: the median time per point after the initialisation,
ratio of the candidate to the frozen baseline `5c5b573794` (ordinary processes)
or to `onia_loop` before these changes, `a56ca387a3` (bound states), with the
upper bound of the 95% confidence interval of the geometric-mean ratio. Every
checkout links the same TIRust library. The ordinary processes give identical
results. The two bound-state processes agree to $2.6 dot 10^(-15)$ (Born, poles
and finite part), the rounding of the projected Born, now contracted in the
basis of the colour flows (`54a0c4cac1`), and of the threshold snap of the
loop invariants (`d5d9eb6f83`).

#block(breakable: false)[#figure(caption: [Time per phase-space point, baseline and candidate, and their ratio. Acceptance: upper 95% bound ≤ 1.05, and results identical or within $3 dot 10^(-6)$ for a stated reason (the last column gives the largest relative difference of the Born, poles and finite part).])[
  #tstyle(table(columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    stroke: tstroke, fill: thead-fill, align: (left, left, right, right, right, right, right, center),
    [Process (`generate ...`)], [libs], [points × pairs], [baseline ms], [candidate ms], [median ratio], [upper 95%], [identical],
    ..tim.map(r => (raw(r.process), raw(r.libs), [#r.npoints × #r.pairs], sig(r.base_ms), sig(r.cand_ms),
      table.cell(fill: ratio-fill(r.median_ratio))[#fixed(r.median_ratio, 3)],
      table.cell(fill: if r.upper95 <= 1.05 { good } else { bad })[#fixed(r.upper95, 3)],
      if r.identical [yes] else [#sci(r.max_relative_difference)])).flatten()))
]]
#legend()

#eval(meta.perf_note, mode: "markup")

= Independent code audit <audit>

The plan's independent audit of the bound-state layer ran on 2026-12-03. It
covered the projection, the colour normalisation, the LDME factors and the
quadruple-precision path; each finding was checked by a separate skeptic. Six
of ten findings were confirmed, none of them in the colour normalisation.
- *Loop-induced outputs* with bound states defaulted to COLLIER (`7|6|1`,
  without IR poles): the loop-induced default came after the bound-state one.
  Results at threshold were reported unstable. With P waves they were wrong:
  a factor 29 in `chib2 > hc a`, without the doubled lines and the poles.
  Every check of this report sets TIRust explicitly, which hid it. They now
  default to TIRust (`273813bd5e`).
- *The quadruple-precision rescue of S waves* with
  `UseQPIntegrandForTIRust = .FALSE.` handed TIRust the binary64 rounding of
  the improved point, off threshold. The integrand of bound states is now
  always in quadruple precision. The default, `.TRUE.`, was right
  (`3589ede99c`).
- *Loop-induced processes with two P waves*: with the rotation test of
  MadLoop's stability check (`NRotations` ≥ 1), the predicted pole and the
  NRQCD counterterm used the amplitudes of the rotated pass. In `chib2 > hc a`
  the pole came out with the wrong sign, and the result with the counterterm
  was 9% off. They now use the unrotated pass. The default, no rotation, was
  right.
- *P waves with other libraries* under the relative-momentum diagnostic
  missed the doubled-line integrals (TIRust only), reported stable; they are
  now reported unstable. Two normalisation notes are documented in
  `docs/onia_loop.md`.
`check_sa` now also prints the poles of `ONIA_IR_POLES` next to MadLoop's,
with a PASSED/FAILED verdict at `#OniaIRPoleCheckThreshold` (plan item F).

= Open items <open>

#meta.open_items.map(l => [- #eval(l, mode: "markup")]).join()

= Sources and reproducibility <sources>

#set text(9pt)
- Campaign revisions: validation and reducers at `e88930756f` (2026-12-03: `feb08a8fb2`; before: `a82b34d314`), timing at `9b466c0e3b`
  (the final campaign; the earlier ones, at `4ba297a911` with 15 pairs and at `5aadddcbd8` with 9 pairs, gave upper
  bounds ≤ 0.86), the 2.5.5 comparison at `e88930756f` (first at `8effaa7a29`), the $2 -> 2$ P-wave checks at
  `eda7d7fe04`. The timing campaign compares the results of every process.
- Model: `tools/make_onia_model.py models/loop_sm models/loop_sm_onia`.
- Validation (2027-01-01, at `e88930756f`, the pin `e4f03f1`, at the points saved on 2026-12-03 at `feb08a8fb2`; `data/raw/validate.json`, `data/raw/pwave/validate_pwave21.json`; `data/raw/pin_e4f/val/run_val.sh`):
  `tools/onia_loop_validate.py --work DIR --cases swave --libs 9 --npoints 100 --jobs 11 --json validate.json`, and `--cases pwave` for the $2 -> 1$ P waves; `collect.py` with `--git $(git rev-parse --short=10 HEAD) --date YYYY-MM-DD` stamps the revision
  (cases and references in the tool, `research/literature.md` and `research/ee_refs`; `--momenta validate.json` evaluates the saved points again; MadGraph scripts of each process in `commands/`).
- Reducers (`data/raw/reducers.json`): the same with `--libs 9 3 8 6 7 1 --npoints 10 --timeout 240`, at the saved points (`--momenta reducers.json`).
- The pin `e4f03f1` (@pine4f; `data/raw/pin_e4f/`): `campaign/` is the campaign of @v16all with its launcher, and `compare.txt` its comparison with the `6ba4b53` and da7902b records (`compare_v16.py`); `val/compare_val.txt` compares the validation and the reducers with the `6ba4b53` records they replaced (`compare_val.py` reads them from git at `e88930756f`); `two_pwave/` has $g g -> chi_(c 1) thin chi_(b 0)$ and the process with two octets and a gluon; `toponium_jet/` the 48 toponium points; `stability/` has the finished profiles quoted in @pine4f (`stability.py` cases with the suffix `e4f`, and `e4fep` with the 80-bit switch on; `A`: 1 TeV, `B`: 20 GeV). The traces of the refusals and the 24 points of 2026-12-08 (at `231725ba8a`) are outside the repository, in the workspace of this branch: `references/tirust_traces/swave_qp_e4f03f1`, `pwave_jet_pin_e4f03f1`, `toponium_jet_qp_e4f03f1` and `bcbc_unequal/qp_identity_e4f03f1`.
- Frames and Ward identity of the $2 -> 2$ S waves (`research/swave22`, 2026-12-09, at `16d04046cc`): `frames.py CASE`, `ward.py CASE` and `summarize.py` (options in the README there).
- $gamma gamma -> B_c^+ B_c^(*-)$ (`research/aa_bcbc`, 2027-01-01, at `cb219ada02`): `aa_bcbc.py`; the values of the paper are from the `onia_fks` session.
- Before 2026-12-03 (records kept): validation and reducers in one campaign at 10 points (`--libs 9 3 8 6 7 1 --npoints 10`).
  The two $e^+ e^-$ cases with $b$, $t$ excluded from the loops were rerun on 2026-11-24 at `344dfcaa9a` (`--cases ee_etac_a ee_psi_etac`, the same libraries) and replace the earlier entries. The second $e^+ e^- -> J\/psi thin eta_c$ row: the same with `--cases ee_psi_etac --libs 9 --tirust LIB --tirust-label '08cca00 (PR #58 on #56, candidate)' --json data/raw/validate_tirust08cca00.json`, `LIB` the TIRust 08cca00 installation of @sp. The third row (2026-11-27, at `86b1b68571`): `--tirust-label 'da7902b + v16 (PR #71, candidate)' --json data/raw/validate_tirustda7902b.json`, `LIB` the TIRust da7902b installation with the bridge patch v16 of @twopw16. The TIRust column (`--libs 9`, every case) was rerun on 2026-11-27 at `47557d1af4` with the pin `6ba4b53` and replaced the earlier one; the records of the old pin `1c130a81` are `data/raw/v16all/pinned1c130a81_validate.json`.
- Timing (`data/raw/timing/`): `tools/onia_loop_timing.py --root base=... --root cand=... --process ... --pairs 15`, settings as in @perf.
- One process: `tools/onia_loop_check.py --model loop_sm_onia-c_mass --process "g g > etac(1|1S01) [virt=QCD]" --out DIR --libs 9`.
- S-wave onium + jet against MG5 2.5.5 (`research/mg255_swave/data`): `build_ref.sh`,
  `gen.py`, `compare.py <case>` of `research/mg255_swave` (README there), with `REGEN=1` and the
  pinned TIRust. MadLoop's side was rerun on the pin `e4f03f1` on 2027-01-01 at the same points
  (`data/raw/pin_e4f/campaign/mg255_v16.py`); the references are those of the first runs. The records of
  `6ba4b53` (2026-11-27, at `47557d1af4`) are in git at `e88930756f` (those of the old pin
  `1c130a81` are `data/raw/v16all/pinned1c130a81_cmp_<case>.json`); the cases (`ml_side.py`'s `CASES`) exclude $b$, $t$ from the loops since
  2026-11-27 (rerun at `25a823e463`); the earlier records, with them at $10^4$ GeV (`CASES_1E4`), are
  `data/raw/v16all/pinned1e4_cmp_<case>.json`. @tab:jpsipol (`pol_gg_jpsig.json`, `pol_jpsi.py`)
  keeps the $10^4$ GeV setup.
- P-wave (`data/raw/pwave/`): `research/pwave_fd/pw_check.py <case>` with
  `TIRUST_LIB` a TIRust 48958d1 installation (`build.sh`), `ENERGY=10` for the
  $e^+ e^-$ cases and 20 for the quark ones, and `research/pwave_fd/ps_term.py`
  for the $P -> S$ term.
- $e^+ e^- -> J\/psi thin chi_(c J)$ (`data/raw/pwave/psi_chic_<J>.json`,
  `psi_chic_exact_<J>.json`): `research/pwave_fd/psi_chic.py --work DIR --json OUT --J <J> --tirust LIB --tirust-label 08cca00`, and the same with `--exact --modes=-1,4,5 --tirust-label 08cca00` in the same `DIR` (without `--tirust`, which would regenerate the outputs). `LIB` is TIRust 08cca00 built by `research/pwave_fd/build.sh` with the bridge patch v8 of the two-P-wave work (`research/two_pwave/FIXTURES.md`). The reference is `research/pwave_fd/psi_chic_ref.py`. The heavy-quark floor (`data/raw/pwave/qp_floor_<case>.json`): `research/pwave_fd/qp_floor.py OUTDIR OUT 2` on `e+ e- > Jpsi(1|3S11) chic2(1|3P21) / z QED=2 [virt=QCD]` (the $b$ and $t$ in the loops), and `... etac` on `e+ e- > Jpsi(1|3S11) etac(1|1S01) / z QED=2 [virt=QCD]`, both generated with the same TIRust.
- Two P-wave states (`data/raw/two_pwave/`): `hkw_phase0.json` collects the outputs of `research/two_pwave/kernel_check.py` and `sigma3_check.py` (the derivation) and its $e^+ e^- -> chi_(c 0) thin h_c$ reference; `ee_dp.json`, `ee_qp.json`, `gg_dp_*.json` are `research/two_pwave/qp_check.py OUTDIR OUT ...` ($e^+ e^-$: `7:1 10.58:2 30:1 --modes 1,2` and `10.58:1 --modes 4`; $g g$: `8:2 12:2`, `20:4`, `50:2 200:2` with `--modes 1,2,-1 --thres 1.0d-3`), and `gg_qp_*.json` are `research/two_pwave/qp_point.py OUTDIR OUT E 1 4`, on outputs generated with TIRust 4f1b06c and the bridge patch v9 (`research/pwave_fd/build.sh`).
- Two P-wave states on TIRust da7902b with the bridge patch v16 (@twopw16; `data/raw/two_pwave/v16_*.json`, described in `research/two_pwave/FIXTURES.md`): `v16_gg_chic0_chic0.json` is the rerun of the $g g -> chi_(c 0) thin chi_(c 0)$ points with `qp_check.py` and `qp_point.py`, with its comparison against the records above; `v16_ggg_3p28_3p18_ct1.json`, `_ct2.json` (one loop direction each), `v16_uu_chic0_3p08.json` (with a `CTModeRun` 4 point and `appendix_b.py terms`) and `v16_gg_chic1_chib0.json` (with the Born at the tree output's check point) are `qp_check.py` records.
- The examples on TIRust da7902b (@v16all; `data/raw/v16all/`, 2026-11-27, outputs generated at `86b1b68571` with `set tirust LIB`, `LIB` the installation of @twopw16): the same commands as above with `LIB` in place of the earlier builds: `tools/onia_loop_validate.py --libs 9 --tirust LIB` (`validate.json`); the 2.5.5 points with `research/mg255_swave/ml_side.py`'s `CASES_1E4` and its settings, then again in `CTModeRun` 4 (`mg255_<case>.json`: `dp`, `qp` and the reference `ref`), and the same with its `CASES`, $b$, $t$ excluded (`mg255excl_<case>.json`); `research/mg255_swave/pol_jpsi.py OUTDIR LIB -1,4` (`pol.json`); `research/pwave_fd/pw_check.py` with `TIRUST_LIB=LIB` (`ENERGY` 10 for the $e^+ e^-$ cases, 20 for $g g -> chi_(c 0) g$ and the quark ones); `psi_chic.py --tirust LIB` and `--exact --modes=-1,4,5`; `qp_floor.py`; `research/two_pwave/qp_check.py` and `appendix_b.py table2` with the specifications of the records; `research/pwave_fd/unequal_mass.py OUTDIR OUT 20:2 30:2 --modes 1,2`.
- Stability profiles (`data/raw/stability/`): `research/stability/stability.py WORK data/raw/stability CASE:SETUP ...` (cases and setups in the script; `TIRUST_LIB48958`, `TIRUST_LIB370`, `TIRUST_LIB08`, `TIRUST_LIB56`, `TIRUST_LIBEP`, `TIRUST_LIB16` for the scratch TIRust builds, the last the da7902b installation of @twopw16 for the cases `...16` and `...16ep`, run on 2026-11-27 with `NWORKERS=24`; the cases `...6ba` ran on the configured TIRust, then the pin `6ba4b53` in HEPTools, on 2026-11-27 at `018f772126` with `NWORKERS=24`, three runs at once; the last, for the 80-bit cases `...ep`, is TIRust d17085a built by `research/pwave_fd/build.sh` with the vendor part of `madloop-tirust-gate-relation-tiers-low-words-extended-inputs-v2.patch` and the metadata key `raised_power_extended_inputs` of its installer; 5025e12 is built by `research/pwave_fd/build.sh` with `BRIDGE_PATCH=madloop-tirust-gate-and-relation-tiers.patch` and `ONELOOP_REV=cdbc912ab7b8…`), then `scripts/stability_plot.py data/raw/stability figures/stability.svg`, which also writes `figures/stability_octets.svg`, `figures/stability_v16.svg`, `figures/stability_v16_octets.svg`, `figures/stability_pin.svg` and `figures/stability_pin_octets.svg`. The tail check on that pin: `research/pwave_stability/tail.py jpsig A data/raw/stability/jpsig6ba_A.json 1e-6 16 OUTDIR`, `OUTDIR` the profile's output.
- The 80-bit switch (@ep): `research/pwave_stability/ep_switch.py OUTDIR ESTIM.json NWORKERS MODE ...` at the 24 points (data in `research/pwave_stability/data/ep_switch_*`), and `research/pwave_stability/cost.py CASE SETUP OFF_OUTDIR ON_OUTDIR NPOINTS 4 production+ep 8` for the cost; on TIRust da7902b with the bridge patch v16 the same, with outputs generated at `86b1b68571` (`ep_switch_*_da7902b_v16.json`, `cost_*_production_ep_v16.json`).
- Decays (@decays; `research/onium_decay/data`, on the former pin `6ba4b53`): `hh.py generate <state> <lepton>`, then
  `HH_CUT_MODE=mH-m12 hh.py run <state> <lepton> 24` (the m12 cut; without it the
  $E_gamma$ cut), `octet.py` and `ppwave.py` (README there), on `onia_loop` at
  `85c29a2be0` to `0204039a8b`.
- Loop-induced processes (@li; `research/loop_induced/data`, on the former pin `6ba4b53`):
  `LI_WORK=DIR li_check.py ups_etac_a gg_jpsi_ups chib0_jpsi_a chib0_hc_a`, `pw_fd.py`
  (finite differences), `helac_psiY.py` (HELAC-Onia 2.8.9 built in a scratch copy,
  README there) and the pole predictions that `li_check.py` prints
  (`pw2_poles_predicted.txt`, at `c031ffb7a7`).
- This report: `python3 scripts/collect.py --validation data/raw/validate.json --validation-extra data/raw/validate_tirust08cca00.json data/raw/validate_tirustda7902b.json --reducers data/raw/reducers.json --timing data/raw/timing --two-pwave data/raw/two_pwave --v16all data/raw/v16all --mg255 research/mg255_swave/data --pwave data/raw/pwave --decays research/onium_decay/data --loop-induced research/loop_induced/data; typst compile benchmark.typ benchmark.pdf`.
- References: Petrelli, Cacciari, Greco, Maltoni, Mangano, hep-ph/9707223;
  Hagiwara, Sumino, Yokoya, 0804.1014; Sang, Chen, 0910.4071; Gong, Wang,
  0712.4220; Catani, Dittmaier, Trócsányi, hep-ph/0011222; quarkonium in
  MadGraph: arXiv:2510.26773, arXiv:2607.26739 (tree level), arXiv:2402.19221
  (NLO, FKS and poles); 1511.06288 and 2501.04188 ($chi_(c J) -> gamma gamma$,
  $gamma g$); Wang, Ma, Chao, 1107.2646 and Dong, Feng, Jia, 1107.4351
  ($e^+ e^- -> J\/psi thin chi_(c J)$). Style after the pyAmpliCol one-loop report.
