#let ink = rgb("#162f46")
#let ocean = rgb("#008673")
#let slate = rgb("#466783")
#let light = rgb("#eaf3f2")
#let hair = rgb("#cbdade")
#let sans = "Noto Sans"
#let small(body) = text(font: sans, size: 8.3pt, fill: slate, body)
#let label(body) = text(font: sans, size: 8.6pt, weight: "bold", fill: ocean, body)
#let title(body) = block(above: 0pt, below: 8pt, text(font: sans, size: 22pt, weight: "bold", body))
#let section(body) = block(above: 14pt, below: 7pt, text(font: sans, size: 12.5pt, weight: "bold", body))
#let note(body) = block(width: 100%, inset: (x: 10pt, y: 8pt), fill: light,
  stroke: (left: 2pt + ocean), body)
#let fig(file) = block(width: 100%, above: 5pt, below: 3pt, image(file, width: 100%))
#let source = "https://github.com/madGraphTeam/MadGraph7/tree/mcatnlo_deltar"
#let fork = "https://github.com/ValentinHirschi/pythia8/tree/mcatnlo_deltar"
#set document(title: "MC@NLO–Δr | Forward trials in MadGraph7",
  description: "Controlled negative-weight reduction in unmerged QCD with Pythia 8.318")
#set page(paper: "a4", margin: (x: 18mm, top: 19mm, bottom: 17mm),
  header: [#label[MADGRAPH7     /     MATCHING] #h(1fr) #small[MC\@NLO–Δr     •     PYTHIA 8.318]
  #v(3pt)#line(length: 100%, stroke: .6pt + hair)],
  footer: [#line(length: 100%, stroke: .6pt + hair)#v(3pt)
    #small[Unmerged NLO QCD   /   16 December 2026] #h(1fr)
    #small[#context counter(page).display("1")   /   #context counter(page).final().first()]])
#set text(font: "Libertinus Serif", size: 11pt, fill: ink, lang: "en")
#set par(leading: .6em, spacing: .82em, justify: false)
#show raw: set text(font: "DejaVu Sans Mono", size: .83em, fill: slate)
#show link: set text(fill: ocean)
#show math.equation.where(block: true): set block(above: 6pt, below: 6pt)
#set table(inset: (x: 5pt, y: 5.2pt), stroke: none,
  fill: (_, y) => if y == 0 {light} else if calc.even(y) {rgb("#f4f7f8")})
#show table.cell: set text(font: sans, size: 8.4pt)

#title[MC\@NLO–Δr in MadGraph7]
#text(font: sans, size: 12pt, fill: slate)[How much negative weight can a live shower trial remove?]

#note[*Main result.* With the same folding on both sides, the negative fraction fell
by *14.5%* in Drell–Yan, *16.3%* in gluon fusion and *33.3%* in top-pair production.
The inclusive signed weight is conserved locally. Radiation spectra change, most
visibly in top production. This experimental option is off by default.]

#section[Signs are fixed before the output shower]
Each bar counts negative equal-magnitude LHE events divided by all events in the
file, including the separate virtual channel. The two colours give the contributions
of Born-like (S) and hard (H) events to that fraction. Δr uses one trial, full
transfer and no additional ceiling. All selection rules are process independent.
#fig("signs.svg")

#table(columns: (1.4fr, .74fr, .78fr, .78fr, 1.4fr, 1.45fr),
  align: (left, right, right, right, right, right),
  [*Sample*], [*N each*], [*Δ (%)*], [*Δr (%)*], [*Drop (pp)*], [*CPU ms / eff.*],
  [Drell–Yan], [100 000], [5.490], [4.693], [0.797 ± 0.098], [0.89 → 1.36],
  [DY folded], [50 000], [1.856], [1.278], [0.578 ± 0.079], [2.45 → 2.94],
  [Higgs], [100 000], [3.257], [2.726], [0.531 ± 0.076], [1.51 → 2.37],
  [Top pair], [50 000], [13.342], [8.894], [4.448 ± 0.198], [5.50 → 6.04],
  [DY + jet], [10 000], [21.920], [20.690], [1.230 ± 0.579], [37.94 → 58.94])
#small[Drop in percentage points with approximate independent binomial errors.
CPU sums generation workers in MINT step 2 per $N (1-2 f_-)^2$ effective events.
It excludes integration and the final shower. Timings are indicative on a shared machine.]

#section[What remains]
In Drell–Yan, the H count fell from 1,291 to 690 while 4,003 negative S events
remained. With MG7 folding $(2,2,1)$, the additional reduction from Δr alone was
31.1%. For top pairs, H fell from 4,383 to 2,038 while S rose from 2,288 to 2,409.
The DY + jet sample is less precise. All five samples retained negative events.

Generation CPU per effective event increased in every sample. The overall benefit
depends on the cost of later showering, detector simulation and analysis.

#section[Check on the signed rate]
The independent MINT integrals of the signed weights agreed within 1.1 combined
standard errors in all five comparisons. The last column checks the same identity
using paired Δ events (page 3). All entries are in pb.

#table(columns: (1.03fr, 1.15fr, 1.15fr, 1.53fr), align: (left, right, right, right),
  [*Sample*], [*Δ*], [*Δr*], [*Paired Δr − Δ*],
  [Drell–Yan], [1833.06 ± 4.25], [1827.01 ± 4.26], [−0.056 ± 0.573],
  [Higgs], [31.887 ± 0.090], [31.925 ± 0.089], [+0.0048 ± 0.0091],
  [Top pair], [676.51 ± 3.01], [672.57 ± 3.02], [+0.16 ± 1.12])

#pagebreak()
#title[The forward-trial prescription]
#section[One allocation per Born flavour]
MG7 first combines identical contributions at a MINT point, including their PDF
weights and folds. Let $s$ be a signed S row and $h_i$ the opposite-sign H rows
with the same projected Born flavour. A hard row enters at most once. Define
$q_i=max(3 " GeV",rho k_i)$, with $k_i$ the extra parton’s transverse momentum
in the real centre-of-mass frame. For a final-state sister take the smaller of this
and $min(abs(bold(p)_i),abs(bold(p)_j)) sqrt(2(1-cos theta_(i j)))$.
This is a resolution choice. It need not equal the inverse shower ordering scale.

Keep the usual S fold and sector draw for output. Skip rows with $q_i$ at or
above its start. For $T=sum_i abs(h_i)>0$, allocate the overlap *before* the
$n$ independent trials. The transfer uses the marked fraction $P_i$.
$ a_i=abs(h_i) min(1,abs(s)/T), quad
  P_i=1/n sum_(k=1)^n bold(1)[p_(perp,k)^"first" > q_i], quad
  d_i=r a_i P_i. $
Each trial starts from the same Born and competes ISR against FSR. An empty
trial has zero scale. A parton-level retry leaves that row unchanged. With
$epsilon=op("sgn")(s)$, the two updates are
$ s' = s - epsilon sum_i d_i, quad h_i' = h_i + epsilon d_i. $
No sign can flip. The signed sum is unchanged and the absolute sum falls by
$2 sum_i d_i$. MINT integrates the reduced magnitude and trains its envelope on
the original one. Unmatched histories and the separate virtual stream retain Δ.

#section[Separate the two sources of change]
The optional ceiling lowers the positive scalar and dipole bounds of an S event to
at most $q_i$. It selects one such history with probability
$eta a_i (1-P_i)/abs(s')$ per partner, using the ordinary history otherwise.
Skip the draw at zero residual. Write $G[A]$ for the conditional shower expectation
of a measurement $A$. The change at the point is
$ delta[A] = epsilon sum_i a_i (r P_i (G_(H_i) - G_S) +
  eta (1-P_i) (G_(S,i)^"cap" - G_S)). $
The first term removes equal opposite signs. The second only changes the shower
of surviving S weight. Since $r P_i+eta(1-P_i) <= 1$, either change can run alone.
Both vanish for a unit measurement under unitary evolution.

#note[*Accuracy boundary.* The two real states in the toy construction coincide.
Here an independent trial gates cancellation at a common Born point. For an
integrable $H=O(alpha_s^(b+1))$ and fixed resolution, $op("E")[P_i]=O(alpha_s)$
in the joint expansion about a Born process of order $alpha_s^b$. The two S
evolutions agree at Born order. Each change then
starts at $O(alpha_s^(b+2))$. Large shower logarithms can make $P_i$ close to one.
No all-orders equality or logarithmic accuracy follows from this argument.]

#section[Shower interface]
#link(fork)[Pythia 8.318, `mcatnlo_deltar`] supplies `DeltaRShower(EA, EB, nBornColoured)`.
The constructor takes the two proton energies in GeV and the number of coloured
Born finals. MG7 calls `first(legs, scalup, seed)` once per trial.

#table(columns: (1.1fr, 4.5fr),
  [*Argument*], [*Contract*],
  [`legs`], [Massless incoming +z, −z, then Born finals. Each leg contains
    `{id, col, acol, E, px, py, pz}` in lab GeV with LHE colour tags.],
  [`scalup`, `seed`], [Scalar S starting scale in GeV and an integer from 1 to 900,000,000.],
  [`{pt, kind}`], [First accepted ordering scale in GeV and 1 for ISR or 2 for FSR.
    Empty gives (0, 0). A retry declines the row. Other errors stop the run.])

The trial uses supplied masses before LHE reshuffling, a scalar start and no
beam remnants. It supplies a random selection only. The ordinary output shower
uses the LHE masses and dipole limits. No trial state or density passes to it.

#pagebreak()
#title[What changes after showering?]
The upper panels compare signed cross sections per bin from independent Δ and Δr
runs. The lower panels divide paired changes from a common sample by the
corresponding Δ bin. Horizontal spacing is by bin index. The last includes overflow.
#fig("recoil.svg")

#small[Recoil of the lepton pair, Higgs or top pair. Bars show one estimated Monte
Carlo standard error. The green curve isolates the transfer. Orange adds the S ceiling.
Subtracting green from orange isolates the additional ceiling effect.]

#section[Check the change with the same events]
Mode 1 writes the residual fraction `keep` and the alternative ceiling for each
sampled Δ history. Weighting even the fully cancelled histories by `keep − 1`
measures the transfer. A second shower with the same per-event seed and only
lowered bounds measures the ceiling term with weight `keep`. The denominator in
these error bars is held fixed. All unaltered rows agreed in the measured variables.
#fig("secondary.svg")
#small[Other tests use the same paired differences. The final panel includes the
missing second jet as its own bin. The two curves share the same statistical sample.]

The transfer alone changes the central recoil estimates by less than 1% in
the DY and Higgs samples. For top pairs at 100–150 GeV the change reaches
−3.2%, or −5.1% with the ceiling. The paired estimate directly exposes changes
that an independent-sample comparison can miss. Leave the ceiling off for the
primary comparison. The jet plots use anti-$k_T$ with $R=0.4$, $p_T>10$ GeV and
$abs(y)<5$. The lepton polar angle uses the Collins–Soper frame.

#note[*How to isolate the terms.* In mode 2 set $(r,eta)=(1,0)$ for transfer alone,
$(0,1)$ for the ceiling alone and $(1,1)$ for both. Mode 1 at $(1,1)$ predicts
all three. For a bin with original and replayed measurements $A$ and $A_c$, the
predicted change per unit of signed weight is
$r (k-1) A+eta k (A_c-A)$ with $k =$ `keep`.]

#pagebreak()
#title[Controls and cross-checks]
#table(columns: (1.12fr, .47fr, 2.44fr), align: (left, center, left),
  [*Run card*], [*Default*], [*Interpretation*],
  [`deltar_mode`], [0], [0 stock, 1 paired diagnostics, 2 transfer in MINT],
  [`deltar_strength`], [1], [$r in [0,1]$. Zero disables the transfer alone.],
  [`deltar_cap`], [0], [$eta in [0,1]$. Zero disables the S ceiling alone.],
  [`deltar_qfactor`], [1], [$rho>0$ before the floor. Vary the resolution in both terms.],
  [`deltar_trials`], [1], [Marks per paired S row. Average after allocating weights.])
#fig("checks.svg")
#small[Left, 100,000 events per setting. Full denotes transfer alone, Both includes
the ceiling and Cap applies only the ceiling. Right, 50,000 trials per coupling
and state at a 100 GeV start. Only this diagnostic fixes the shower coupling.
The probability becomes roughly linear at weak coupling.]

#section[Independent closure tests]
The 20 samples contain 1.52 million LHE events. All 1.77 million showers,
including the ceiling replays, completed with the original sign. Across 57
correlated histogram checks, the smallest nominal $p$-value was 0.024 (DY
recoil, $chi^2=22.05$ for 11 bins). The largest single pull was 3.08 for Higgs
recoil with the ceiling. The ceiling alone gave $chi^2=6.80$ for 11 DY recoil bins.
The two paired shifts summed to the combined shift within $5 times 10^(-14)$ pb
in all 126 bins.

MINT recorded 4,721 upper-bound overshoots in 4.34 million generation calls.
Residual sampling bias remains unquantified. The hook declined 12 retried rows.
Pythia reported occasional ISR weights above unity in both Δ and Δr.

A 3,000-event run with no backend linked and one with $r=eta=0$ at the same seed
were byte-identical from `<init>` onwards. The fast hook matched all 35,000
uninterrupted trials across seven Born states. A separate initial–initial inverse
reconstructed 98,996 Pythia branchings. It is a kinematic test only.

#section[Relation to the two-leg model]
The v009 check evaluates both densities at the same real point with independent
auxiliary S integration. At $a=0.1$, ordinary sectors give 4.177% negative at
$r=0$, 2.179% at $r=1/2$ and a fraction of $3.8 times 10^(-11)$ at $r=1$.
The explicit empty plus first-branch split closes to $2 times 10^(-14)$.
For $Z>0.5$, the shift divided by $a^2$ is −0.031695, compared with −0.063703
for the full §8 transfer. This near-zero result belongs to the toy calculation.
A common-real QCD implementation would require a first-branch density with its
correlated continuation, including masses, colour and competition.

#section[Reproduce the study]
13 TeV pp, 5 flavours, internal NN23NLO, default Δ tables, folding $(1,1,1)$
unless specified. DY requires $m_(e e)>60$ GeV. DY + jet adds $p_T(j)>30$ GeV.
The Higgs uses the 125 GeV HEFT scalar. Top quarks are stable. Simple QCD
ISR and FSR use PDF 13 and $alpha_s(m_Z)=0.118$. MPI, QED, primordial transverse
momentum and hadronisation are off. Beam remnants stay on in the output shower.

Use #link(fork)[Pythia `6d21bfea`] and set `DELTAR_PYTHIA8` to its build root,
`PYTHIA8DATA` to `share/Pythia8/xmldoc` beneath it. Select `mcatnlo_delta`,
unmerged PYTHIA8 and central weights only. The
#link(source + "/tests/validation/deltar")[run scripts and tests] accompany the
#link(source + "/dev/notes/amcatnlo_deltar/data")[numerical tables].
See #link("https://arxiv.org/pdf/2002.12716")[Frederix et al., arXiv:2002.12716]
for the Δ reference and the supplied toy note v009, §§6–8, for the model.
