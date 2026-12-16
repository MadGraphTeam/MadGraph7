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

#note[*Main result.* With the same history sum and folding, damped Δr reduced
the top-pair negative fraction from *8.21% to 7.12%*. Drell–Yan and Higgs
gained less. The method shifts radiation spectra and remains off by default.
Pages 5–9 separate its effect from changes to integration and unweighting.]

#section[First study with the original, undamped transfer]
Each bar counts negative equal-magnitude LHE events divided by all events in the
file, including the separate virtual channel. The two colours give the contributions
of Born-like (S) and hard (H) events to that fraction. Δr uses one trial, full
transfer, no damping and no ceiling. The rules are process independent.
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

Generation CPU per effective event increased in every sample. Page 5 estimates
how many events could be saved in expensive downstream processing.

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
$n$ independent trials. The revised default uses $D_i=min(1,k_i/Q)$ for S start $Q$.
Set $D_i=1$ to reproduce the first study.
$ a_i=D_i abs(h_i) min(1,abs(s)/T), quad
  P_i=1/n sum_(k=1)^n bold(1)[p_(perp,k)^"first" > q_i], quad
  d_i=r a_i P_i. $
Each trial starts from the same Born and competes ISR against FSR. An empty
trial has zero scale. A parton-level retry leaves that row unchanged. With
$epsilon=op("sgn")(s)$, the two updates are
$ s' = s - epsilon sum_i d_i, quad h_i' = h_i + epsilon d_i. $
No sign can flip. The signed sum stays fixed and the absolute sum falls by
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
Page 6 discusses the unresolved limit and the scope of this argument.]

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
uses the LHE masses and dipole limits. The matching code receives only the trial scale.

#pagebreak()
#title[What changes after showering?]
The upper panels compare signed cross sections per bin from independent Δ and raw Δr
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
  [`deltar_trials`], [1], [Marks per paired S row. Average after allocation.],
  [`deltar_damping`], [True], [Apply $D_i$ to both shares. False restores pages 1 and 3.])
#fig("checks.svg")
#small[Left, 100,000 events per setting. Full denotes transfer alone, Both includes
the ceiling and Cap applies only the ceiling. Right, 50,000 trials per coupling
and state at a 100 GeV start. Only this diagnostic fixes the shower coupling.
The probability becomes roughly linear at weak coupling.]

#section[Independent closure tests]
All 1.77 million showers on the first 1.52 million events,
including replays, preserved the sign. In 57 closure checks the smallest $p$-value was 0.024 (DY
recoil, $chi^2=22.05$ for 11 bins). The largest single pull was 3.08 for Higgs
recoil with the ceiling. The ceiling alone gave $chi^2=6.80$ for 11 DY recoil bins.
The two paired shifts summed to the combined shift within $5 times 10^(-14)$ pb
in all 126 bins.

MINT recorded 4,721 upper-bound overshoots in 4.34 million generation calls.
These files lack a measure of the excess. The hook declined 12 retried rows.
Pythia reported occasional ISR weights above unity in both Δ and Δr.

At $r=eta=0$ all 3,000 events matched the no-backend sample byte for byte from
`<init>`. The hook reproduced all 35,000 trials across seven Born states. A separate
kinematic inverse reconstructed 98,996 initial-state branchings.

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

Set `DELTAR_PYTHIA8` to #link(fork)[Pythia `6d21bfea`] and `PYTHIA8DATA` to
`share/Pythia8/xmldoc` beneath it. Use unmerged `mcatnlo_delta` with nominal weights.
See the #link("https://arxiv.org/pdf/2002.12716")[Δ paper], toy v009 §§6–8, #link(source + "/tests/validation/deltar")[scripts] and #link(source + "/dev/notes/amcatnlo_deltar/data")[tables].

#pagebreak()
#title[Where the negative events come from]
The second study changes how MG7 combines signed contributions, then measures
what the live trial adds. Each bar below has its own integration. “Raw” uses
$D=1$. All other Δr bars use $D=min(1,k/Q)$. No sample here uses the ceiling.
#fig("strategies.svg")
#small[Below the divider, compare the same explicit history sum (KL) and
$(2,2,1)$ folding with Δr off, damped and raw. Top Δr above the divider uses
ordinary $(1,1,1)$ integration. All points below the divider have 50,000 events.]

#section[Count the events that reach detector simulation]
With equal absolute weights and independent events, the inclusive proxy is
$N_"eff"=N(1-2f_-)^2$. A change from $f_0$ to $f_1$ saves a fraction
$1-((1-2f_0)/(1-2f_1))^2$ of processed events at fixed $N_"eff"$.
Efficiencies in individual analysis bins depend on their own signed weights.

#table(columns: (1fr,.85fr,.78fr,1.4fr,.84fr,.8fr),
  align: (left, right, right, right, right, right),
  [*KL + fold*], [*Δ (%)*], [*Δr (%)*], [*Drop (pp)*], [*Saved*], [*Total*],
  [Drell–Yan], [1.418], [1.306], [0.112 ± 0.073], [0.46%], [16.45%],
  [Higgs], [0.118], [0.102], [0.016 ± 0.021], [0.06%], [12.25%],
  [Top pair], [8.208], [7.120], [1.088 ± 0.168], [5.01%], [26.92%])
#small[Saved compares damped Δr to the same KL + fold control. Total compares
with the original unfolded Δ on page 1. The top control is mode 1 with
unchanged weights. No detector simulation was run.]

#section[Combine contributions before taking absolute values]
Folding sums radiation points at fixed Born. `born_spreading` redistributes the
Born term over those coordinates with a normalized 40 × 40 table. With a common
shower input law the redistribution integrates to zero for each measurement.
`MCExplicitKLSum` collects counterterms from competing histories at the same
real point. Δr projects the grouped H row through the *outer* sector’s flavour
map, as the event writer does. See #link("https://arxiv.org/pdf/2611.06769")[Frederix and Torrielli, §§5.1–5.2].
Spreading with KL and damped Δr gives *0.836%* in DY and *0.160%* in Higgs.
The matched controls gave 0.904% and 0.172%. Most of the gain preceded Δr.

Each sector and fold can draw a different start. The absolute weights that
select the S start can correlate with Δ. Equality of inclusive integrals alone
does not guarantee an unchanged shower law. To isolate each choice, use
`folding = 1 1 1`, `born_spreading = False` or `MCExplicitKLSum = .false.`.

#section[Separate the virtual contribution]
In the original top run, 530 of 50,000 events came from a separate loop
residual. Raising `MinVirtualFraction` to 1 still produced 476. In
`FKS_params.dat`, `MCVirtualInS` evaluates the finite loop on the first
supported fold in steps 1–2, replacing the approximation in type 15 and
removing the type-14 residual. Step 0 is unchanged. For raw Δr this gave
8.444% in top (from 8.894%) and 4.906% in DY (from 4.693%).
The top generation CPU rose from 204 to 477 s. The switch defaults to false.
Helicity sampling, the nonlinear overlap and the S scale draw can affect the
result. Set `NHelForMCoverHels` to −1 to sum loop helicities.

#pagebreak()
#title[How large is the change in radiation?]
#section[Protect the soft and collinear limits]
At fixed Born kinematics take a nonzero start $Q$ of order the hard scale.
A signed H contribution can integrate to a small value by azimuthal cancellation
even when its magnitude is large. Selecting the opposite sign can lose that
cancellation. The 3 GeV trial threshold alone would leave a finite marking
probability as the emission becomes unresolved.

The default profile multiplies each allocated magnitude by $x=min(1,k/Q)$
using the *raw* resolution. Never redistribute the unused share. Even if the
mark saturates, an absolute contribution with unresolved dependence
$d k/k thin ln^m(Q/k)$ is bounded after damping by
$ integral_0^(v Q) (d k)/Q ln^m(Q/k) = O(v ln^m(1/v)) space (v arrow.r 0). $
For fixed $rho$ of order unity this removes the logarithm from the unresolved
insertion. In the resolved region its extra power of $alpha_s$ comes from
the trial or the difference of two S evolutions. Subsequent shower logarithms
then multiply a suppressed coefficient. This supports NLO + LL power counting
for a single hard scale. Hierarchies between Born and shower scales, competing
native histories and non-global measurements require separate checks.

#section[Top pairs with 12 showers per hard event]
#fig("profiles.svg")
#small[Paired transfer relative to each mode-1 Δ bin. Each curve has 50,000
hard events. We average the 12 measurements per hard event before computing
errors, including denominator covariance. ∅ denotes an absent jet.]

At 100–150 GeV pair recoil the raw shift was *−3.12 ± 0.19%*, reduced to
*−0.48 ± 0.09%* with damping. The largest damped recoil shift was
−0.96 ± 0.06% at 0–5 GeV. The 60–100 GeV leading-jet bin moved
−4.11 ± 0.15% with raw folded Δr. The larger reduction in negative weights thus comes
with a visible distortion of the radiation pattern at a fixed inclusive rate.

#note[*Independent scale test.* On unchanged Δ events, scaling both output
showers’ renormalization scales by ½ and 2 moved the 100–150 GeV pair bin by
+6.7% and −8.1%. For zero jets the changes were −10.1% and +19.2%, compared
with a damped shift of −1.12 ± 0.04%. This tests the scale of shower effects.
It cannot establish logarithmic accuracy or replace a matched scale variation.]

#section[Recoil belongs to the shower]
A backend-only check paired 50,000 seeds per Born state with global or local
FSR recoil. At $Q=100$ GeV the probability for `first` to exceed 30 GeV changed
by −1.92 ± 0.15 pp for $q g$ jets, −0.34 ± 0.20 pp for $t overline(t)$ and zero
for a lepton pair. These are changes in the auxiliary mark. Production recoil,
MC counterterms and output settings were kept fixed.

#pagebreak()
#title[Follow up the outlying bins]
We compare signed cross sections in pb after showering. Ratios
alone can hide a change in normalization. A paired prediction tests the
prescription, while an independent run also tests unweighting and the
generation of the final LHE histories.
#fig("repeats.svg")
#small[The first two rows reuse the same 100,000 LHE events on each side.
The lower rows use fresh integrations, hard-event seeds and shower seeds.
All points use the original, undamped prescription with no S ceiling.]

#section[Two independent repeats]
In the 10–15 GeV jet bin the original 100k comparison gave a *4.68σ*
difference. Averaging twelve showers reduced the difference from 14.75 to
3.64 pb. An independent paired estimate gave +0.46 ± 0.13 pb. At 200k per
side the Δr − Δ difference was −1.09 ± 2.27 pb. At 400k it was
+2.81 ± 1.63 pb. The initial excess did not recur at the same size.

The mass bin at 106–120 GeV gave a 3.68σ discrepancy in the 200k repeat.
A common recoil boost preserves the pair mass and no QED radiation is present.
We therefore expect no shift for a common projected Born. The paired result
was −0.012 ± 0.077 pb. At 400k the independent samples yielded
23.21 ± 0.37 pb for Δ and 23.10 ± 0.36 pb for Δr.

#section[Keep the signs of individual bins]
The separate DY + jet study has a 30 GeV generation cut. After showering,
the leading jet can fall below that cut. At 10–15 GeV the original 10k Δ
sample gave *−0.13 ± 0.61 pb*. Repeating the showers gave +0.69 ± 0.27 pb
for Δ and +0.30 ± 0.24 pb for Δr. This is a low-statistics migration bin.
No bin was clipped, discarded or required to be positive.

#section[Checks and limitations]
All 3.48 million hard events in 45 additional runs showered successfully.
All 2,358 direct bin estimates in this comparison were positive. We checked
51 histograms against paired predictions. Several tests share events.
With Born spreading the DY rapidity test gave $chi^2 = 28.93$ for eight bins
at 50k per side and 4.13 at 150k. In the larger sample the Collins–Soper
polar angle gave 22.65 for eight bins with a 3.43σ excursion. MINT recorded
11,199 envelope overshoots in 9,946,411 calls. Page 9 tests this in new runs.

#note[*Reproducibility.* The #link(source + "/tests/validation/deltar/README.md")[validation instructions]
give the case definitions, seeds, API tests, scripts and plotting commands.
The tables include all signed bins, transfer predictions and covariance checks.
The 5.64 million repeated showers used the #link("https://hpc-unibe-ch.github.io/costs/freetier/")[UBELIX gratis account].
They do not increase the number of independent hard events.]

#pagebreak()
#title[Which cancellations preserve the shower?]
Let $L$ contain all inputs used by the output shower, including the momenta,
flavours, colour connections and starting scales. For an observable with shower
expectation $G(L)$, averaging a hidden variable in the signed weight $W$ gives
$ bb(E)[W G(L) | L] = bb(E)[W | L] G(L), quad
  abs(bb(E)[W | L]) <= bb(E)[abs(W) | L]. $
This preserves every signed bin in expectation and can reduce the absolute
integral. It applies before numerical rejections and unweighting. The tests
below leave Δr off unless stated. Every new switch is in `FKS_params.dat`.

#section[Sum loop helicities after the fit]
`MCSumVirtualHelicities` keeps the step-0 approximation $A$ and sums the
helicity contributions to the finite virtual $V$ in steps 1–2. In the separate
residual stream the helicity is hidden, and the shower sees the same Born
state. This test uses a single Born coupling order and leaves `MCVirtualInS` off.

#table(columns: (1fr, .9fr, 1.45fr, 1.4fr, 1.3fr),
  align: (left, right, right, right, right),
  [*Sample*], [*N each*], [*Sampled (pb)*], [*Summed (pb)*], [*Residual events*],
  [Top pair], [50 000], [8.62 ± 1.06], [4.94 ± 0.70], [475 → 235],
  [DY + jet], [15 000], [16.17 ± 0.68], [7.39 ± 0.39], [398 → 166])
#small[Absolute residual integrals. The training results and fits agreed in all 53
channels. The two runs per process share a seed. Differences are descriptive.]

The full negative fractions moved from 13.302% to 13.108% and from 22.040%
to 21.893%, respectively. The separate stream is small. For summed DY + jet
the 10–15 GeV leading-jet bin gave −0.04 ± 0.52 pb with one shower and
+0.34 ± 0.20 pb after averaging twelve showers per hard event.

#section[Combine H records at the same real point]
With an explicit history sum, each inner calculation can order its PDF rows
differently. `MCGroupHistoryRows` maps them to the written flavour, requiring
the same outer owner, fold, kinematics, matching tags and coupling. The owner
and fold fix the colours and starting scales. Adding these weights before taking
their magnitude is exact point by point. All 10,000 DY control records matched
byte for byte. In top pairs the paired gain was *0.121 ± 0.002 percentage points*.

`MCSumHistoryFlows` integrates over the supported inner Born colours with
their native weights. `MCHistoryScaleFolds` averages the internal scale draw
at $(j+U)/K$, $j=0,…,K-1$, with a common uniform $U$. Both keep the outer
colour and starting scales sampled. The shower here uses its own coupling.

#table(columns: (1fr, 1fr, 1fr, 1.14fr, 1.6fr), align: center,
  [*KL + fold*], [*Rows*], [*Flows*], [*Rows + flows*], [*Both and K = 2*],
  [8.022%], [7.918%], [7.974%], [8.144%], [7.744%])
#small[Independent 50k top runs, about 0.12 pp counting error each. K = 2
raised generation time from 34 to 49 ms per effective event. The small
differences between independent runs do not establish a gain from flow summation.]

#section[Measure a small cancellation on the same points]
At each accepted point let $s$ be the signed sum divided by the absolute
sum and $l$ the fraction of the absolute sum removed by grouping. The reduction
in $f_-$ is $overline(s) thin overline(l) / (2(1-overline(l)))$. The scalar
audit computes both quantities after writing the original event. In top pairs
the mean loss was 0.287% of the absolute weight. The uncertainty on the
paired gain includes the covariance of $s$ and $l$ conditional on that sample.

#note[*Scope.* Restore the three Boolean switches to false and $K=1$ for the
control. Changing the order of averaging and nonlinear Δr allocation can
change the prescription. The individual savings cannot simply be added.]

#pagebreak()
#title[Recoil and unweighting checks]
#section[Compare at fixed history sum and folding]
Each scheme uses 50,000 mode-1 events per process, with the KL sum,
$(2,2,1)$ folding and no ceiling. The paired comparison uses each event before
and after applying its retained weight. The two profiles use separate samples.
#fig("folded_profiles.svg")
#small[Different vertical scales. Each point averages 12 showers per hard event.
These 3.60 million repeats and the 1.56 million on page 8 used UBELIX gratis.]

#table(columns: (1.06fr, 1.38fr, 1.52fr, 1.15fr), align: (left,right,right,right),
  [*Sample*], [*Rows alone (pp)*], [*Damped Δr (pp)*], [*Recoil χ² / bins*],
  [Drell–Yan], [0], [0.072 ± 0.007], [12.89 / 11],
  [Higgs], [0], [0.015 ± 0.003], [6.62 / 11],
  [Top pair], [0.121 ± 0.002], [1.045 ± 0.025], [8.91 / 11])
#small[Two separate reductions of the negative fraction on the damped sample.
The last column compares the predicted transfer with independent mode-2 events
using one shower per event and the full bin covariance in each sample.]

The largest discrepancy across the 15 histogram tests was 2.59σ in DY recoil.
Higgs rapidity gave $chi^2=19.81$ for eight bins. In the 100–150 GeV top recoil
bin the paired shift fell from *−3.19 ± 0.12%* to *−0.44 ± 0.05%*. At 0–5 GeV
the damped shift was −0.83 ± 0.03%. For single-scale recoil the suppression
agrees with the power counting on page 6. The shifts remain measurable.

#section[Isolate an unrelated loss in the high-mass tail]
MINT accepts a proposal with probability $min(1,F/U)$ for absolute integrand
$F$ and envelope $U$. Overshoots therefore underrepresent regions with $F>U$.
`MG7_MINT_AUDIT=1` records the ratio before the hit test. A diagnostic
reweights accepted events by $max(1,F/U)$ divided by its mean within each
channel and stream, holding their mixture fixed. Sparse samples can miss tails.

In two top runs with row and flow sums, this estimated a change above 1 TeV
of −0.84 ± 0.31 pb with Δ and −0.90 ± 0.21 pb with damped Δr. The full bins
were 15.62 and 16.79 pb. Both excesses arose mainly in the separate virtual
stream. We regenerated 2,000 residual events per bound in each affected
channel with fixed grids, normalizing to its original absolute residual.

#table(columns: (1.27fr, 1fr, 1fr, 1fr, 1.24fr), align: (left,right,right,right,right),
  [*Residual only*], [*1× (pb)*], [*8× (pb)*], [*64× (pb)*], [*Overshoots*],
  [Δ, channel 3], [−0.37 ± 0.05], [−1.13 ± 0.06], [−1.20 ± 0.06], [169 → 109 → 0],
  [Δr, channel 2], [−0.40 ± 0.04], [−1.16 ± 0.06], [−1.20 ± 0.06], [259 → 104 → 0])
#small[Signed residual above 1 TeV. Compare across a row. The errors condition
on the fitted grids. The common normalization uncertainties are 38% and 31%.
Δr never acts on this stream. No nominal bin has been corrected.]

#note[*Generation control.* `MCVirtualEnvelopeFactor` multiplies only the
residual bound. At 64× we observed no excesses in these channels, at the cost
of 52–54 times as many virtual proposals. The default is 1. Other channels
and the nonvirtual envelope still require checks.]
