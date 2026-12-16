#let ink = rgb("#162f46")
#let ocean = rgb("#008673")
#let slate = rgb("#466783")
#let light = rgb("#eaf3f2")
#let hair = rgb("#cbdade")
#let sans = "Noto Sans"
#let small(body) = text(font: sans, size: 8.3pt, fill: slate, body)
#let label(body) = text(font: sans, size: 8.6pt, weight: "bold", fill: ocean, body)
#show heading.where(level: 1): it => block(above: 0pt, below: 8pt,
  text(font: sans, size: 22pt, weight: "bold", it.body))
#let title(body) = heading(level: 1, numbering: none, body)
#let section(body) = block(above: 14pt, below: 7pt, text(font: sans, size: 12.5pt, weight: "bold", body))
#let note(body) = block(width: 100%, inset: (x: 10pt, y: 8pt), fill: light,
  stroke: (left: 2pt + ocean), body)
#let fig(file) = block(width: 100%, above: 5pt, below: 3pt, image(file, width: 100%))
#let repo = "https://github.com/MadGraphTeam/MadGraph7"
#let branch = "mcatnlo_deltar"
#let source = repo + "/tree/" + branch
#let files = repo + "/blob/" + branch
#let checked = datetime(year: 2026, month: 12, day: 16, hour: 18, minute: 10, second: 0)
#let asof = checked.display("[day] [month repr:long] [year]")
#set document(date: checked, title: "MC@NLO–Δr | Forward trials in MadGraph7",
  description: "Origin and reduction of negative weights in unmerged QCD with Pythia 8.318")
#set page(paper: "a4", margin: (x: 18mm, top: 19mm, bottom: 17mm),
  header: [#link(<overview>)[#label[MADGRAPH7     /     MATCHING]] #h(1fr) #small[MC\@NLO–Δr     •     PYTHIA 8.318]
  #v(3pt)#line(length: 100%, stroke: .6pt + hair)],
  footer: [#line(length: 100%, stroke: .6pt + hair)#v(3pt)
    #small[Unmerged NLO QCD   /   #asof] #h(1fr)
    #small[#context counter(page).display("1")   /   #context counter(page).final().first()]])
#set text(font: "Libertinus Serif", size: 11pt, fill: ink, lang: "en")
#set par(leading: .6em, spacing: .82em, justify: false)
#show raw: set text(font: "DejaVu Sans Mono", size: .83em, fill: slate)
#show link: set text(fill: ocean)
#show math.equation.where(block: true): set block(above: 6pt, below: 6pt)
#set table(inset: (x: 5pt, y: 5.2pt), stroke: none,
  fill: (_, y) => if y == 0 {light} else if calc.even(y) {rgb("#f4f7f8")})
#show table.cell: set text(font: sans, size: 8.4pt)

#let validation = files + "/tests/validation/deltar"
#let tables = files + "/dev/notes/amcatnlo_deltar/data"
#let pysha = "e277118794c67c3542ac2fb8ac55e21d8e3f633e"
#let pyrepo = "https://github.com/ValentinHirschi/pythia8"
#let pycode = pyrepo + "/tree/" + pysha
#let sub(body) = block(below: 7pt, text(font: sans, size: 11.4pt, fill: slate, body))

#let topic(target, name) = context {
  let p = counter(page).at(target).first()
  link(target, text(font: sans, size: 8.3pt)[#text(weight: "bold")[#p] #h(2pt) #name])
}
#title[MC\@NLO–Δr in MadGraph7] <overview>
#sub[How much negative weight can we remove before detector simulation?]

#note[For top pairs, the symmetric profile predicts *8.03% → 6.43%* negative
events, equivalent to *7.2% fewer events* at fixed inclusive precision. The
independent run gave *6.56%*. The projected saving for DY + jet is *6.3%*.
Inclusive DY and Higgs gain less. In a separate #link(<bounded>)[top study]
with the loop in S, we generated *7.593%* with Δ, *5.756%* with Δr and
*3.134%* with Δr plus an angular change at $c=0.025$. An
#link(<hardrepeat>)[independent repeat] gave *3.073%*.]

#section[Measure the extra gain at fixed matching settings]
We start from #link("https://arxiv.org/abs/2002.12716")[MC\@NLO–Δ] with an
explicit sum over matching histories (KL) and $(2,2,1)$ radiation folding.
Δr uses one independent Pythia trial per eligible Born row to cancel part of
two opposite weights. It leaves the local signed sum unchanged. The cancelled
events would have showered differently, so their spectra can change.
#fig("guarded_signs.svg")
#small[Each panel has its own scale. Bars use one Δ event file per process. The
orange points count independently generated Δr events with one counting standard
error. Each file has 50,000 equal-magnitude events except DY + jet, which has 10,000.
The denominator includes all S and H events, before the output shower.]

#table(columns: (1.12fr,1.23fr,1.41fr,.96fr,.96fr), align: (left,right,right,right,right),
  [*Process*], [*Linear drop*], [*Symmetric drop*], [*Save (lin.)*], [*Save (sym.)*],
  [Drell–Yan], [0.072 ± 0.007], [0.110 ± 0.009], [0.30%], [0.45%],
  [Higgs], [0.015 ± 0.003], [0.022 ± 0.004], [0.06%], [0.09%],
  [Top pair], [1.045 ± 0.025], [1.603 ± 0.036], [4.80%], [7.22%],
  [DY + jet], [0.847 ± 0.058], [1.208 ± 0.078], [4.51%], [6.33%])
#small[Paired drops in percentage points with Monte Carlo errors. The two savings
estimates follow the same column order. For retained fractions $u$, the
prediction is $sum_(-) u slash sum_("all") u$. Both profiles use the same Δ events.]

#section[What the numbers mean]
For independent equal-magnitude events $N_"eff" = N(1-2f_-)^2$. The last
columns report $1-((1-2f_0)/(1-2f_1))^2$ at fixed $N_"eff"$. This is a proxy
for expensive downstream processing. Individual bins have their own
efficiencies. No detector simulation was run.

*Physics criterion.* A measurable shift is acceptable if its size and origin
are compatible with terms beyond NLO + LL. The guarded profiles have a
single-hard-scale argument and differential checks on pp QCD samples.
Use the linear profile as the conservative reference and the symmetric one
to test stronger cancellation. Default mode 0 preserves existing runs.
Multiscale hierarchies and numerical losses in unweighting need separate checks.

#block(inset: (top: 5pt, bottom: 4pt), stroke: (top: .5pt+hair, bottom: .5pt+hair), width: 100%)[
#grid(columns: (1fr,1fr,1fr,1fr), row-gutter: 3pt,
  topic(<origins>, [Sign composition]), topic(<partitions>, [Sign tests]),
  topic(<jetcuts>, [Jet boundary]), topic(<softcurrents>, [Soft radiation]),
  topic(<prescription>, [Transfer rule]), topic(<counting>, [NLO + LL]),
  topic(<starts>, [Scale variations]), topic(<combos>, [Combined runs]),
  topic(<jetconfirm>, [Jet repeat]), topic(<copies>, [Conditional folds]),
  topic(<sampling>, [Sampling bias]), topic(<bounded>, [Angular pilot]),
  topic(<retryshape>, [Shower retry]), topic(<hardrepeat>, [Independent repeat]),
  topic(<outlook>, [Status and limits]), topic(<setup>, [Card settings]))]

#small[#link(source)[MG7 feature branch] #h(1fr) #link(pycode)[Pythia 8.318 fork] #h(1fr)
#link(validation + "/README.md")[Reproduction guide] #h(1fr) #link(tables + "/README.md")[Numerical tables]]

#pagebreak()
#title[Where the remaining signs come from] <origins>
#sub[Counts in independently generated samples with the guarded symmetric profile]

MG7 determines the sign before showering by summing all terms for a given
flavour row, including PDFs, couplings and scale logarithms. *H* carries an
extra parton. *Ordinary S* has Born kinematics and integrated subtractions.
*Virtual residuals* are sampled separately at Born kinematics.
#fig("composition.svg")
#small[Bars divide the negatives by origin. The rate at right uses all events in the sample.
The table gives *negative / total* in each class, counting both signs in the denominator. There were no Higgs V events.]

#table(columns:(.95fr,1.14fr,1.17fr,1.02fr,1.25fr),align:(left,right,right,right,right),
  [*Process*],[*Hard H*],[*Ordinary S*],[*Residual V*],[*All classes*],
  [Drell–Yan],[363 / 7,350],[279 / 42,644],[3 / 6],[645 / 50,000],
  [Higgs],[25 / 6,445],[12 / 43,555],[0 / 0],[37 / 50,000],
  [Top pair],[3,001 / 7,535],[8 / 41,989],[272 / 476],[3,281 / 50,000],
  [DY + jet],[647 / 4,055],[377 / 5,604],[151 / 341],[1,175 / 10,000])
#small[Replay reproduced 640,000 guarded and 400,000 historical events in order,
checking group sums and output signs. S/H tags alone cannot identify virtual residuals.]

#section[Different mechanisms call for different remedies]
*Top pairs.* The shower subtraction often exceeds the real matrix element in
soft-gluon configurations. An H row has signed contributions $h=R+M+G$,
where $R$ is the Δ-weighted real term (type 1), $M$ the shower counterterm
(13) and $G$ the replacements near singular limits (8–10). Already
$R+M<0$ on 2,860 of 3,001 negative H rows. Restoring each nonzero Δ to
one in the recorded terms leaves 3,000 negative. A more accurate virtual
approximation can affect the 272 residuals but cannot remove these H signs.

*Drell–Yan.* All 279 ordinary negative S rows have a positive subtotal
from Born, integrated and approximate virtual terms. Radiation with a
change of incoming flavour reverses its sign in every case. Removing only their
finite collinear remnant would restore 278 signs. This test includes the
factorization logarithm at the chosen FKS partition. The calculation must
retain this term. Incoming subtraction and its replacements outweigh the
positive real term on all 363 H rows. With the loop in S, #link(<combos>)[Born spreading]
reduces the ordinary S count from 271 to nine per 50,000.

*Higgs.* On 10 of 12 ordinary negative S rows, both flavour-preserving and
flavour-changing radiation terms are needed to reverse the positive subtotal.
The remnant test restores none of these 12 signs. In top pairs it restores
none of eight. All 25 negative Higgs H rows have an incoming subtraction excess.
Of these, 19 carry an extra gluon. Setting nonzero Δ factors to one in this
diagnostic leaves 15 negative and turns 10 positive. The mix of history
weights matters for these small deficits.

*DY + jet.* The jet requirement removes the positive real term on 354 of
647 negative H rows. It also decides the sign on 186 of 377 ordinary
negative S rows. Together these disjoint groups account for 46% of all
negatives. See the #link(<partitions>)[uniform sign tests] and
#link(<jetcuts>)[cut study].

#note[The earlier undamped Δr Higgs run (`kfold`) had *29 negatives in 50,000*.
Of 6,395 H events, 14 were negative from incoming oversubtraction. Of 43,605
ordinary S events, 15 were negative. Twelve needed both radiation groups and
three only the flavour-preserving one. None of the 29 exceeded its MINT bound.
At fixed inclusive precision this costs 0.23% extra events, versus 0.30% for 37.]

#pagebreak()
#title[Which terms determine the sign?] <partitions>
#sub[One classification for all four processes in the guarded symmetric Δr samples]

#section[H events with one extra parton]
First separate cases where the generation jet cut removes the real term.
For every remaining event, compare the full positive real weight $R$ with
two signed sums of subtraction and replacement terms $M+G$. Split those
terms by whether the emitter in the matching history is incoming or outgoing.

#table(columns:(1.43fr,.79fr,1.17fr,1.17fr,.86fr,.85fr,.82fr), align:(left,right,right,right,right,right,right),
 [*Process*],[*Cut*],[*In only*],[*Out only*],[*Either*],[*Both*],[*H−*],
 [Drell–Yan],[0],[363],[0],[0],[0],[363],
 [Higgs],[0],[25],[0],[0],[0],[25],
 [Top pair],[0],[2,674],[15],[98],[214],[3,001],
 [DY + jet],[354],[170],[60],[9],[54],[647])
#small[“In only” means that adding just the incoming terms to $R$ makes the sum
negative, while adding just the outgoing terms does not. “Either” means
each group suffices alone. “Both” means neither suffices alone. Each event
is counted once. These history sums cannot identify which parton radiates
in a later shower.]

For top pairs, incoming histories alone suffice on $2674+98=2772$ rows.
The different count of 2,860 on the #link(<origins>)[previous page] tests
$R+M$ with *all* emitters and *no* replacement terms. Neither test uniquely
identifies a physical dipole. The #link(<softcurrents>)[soft-current scan]
tests the proposed mechanism independently.

#section[Ordinary S events at Born kinematics]
The Born, integrated and approximate virtual subtotal is positive on
every ordinary negative S event in these samples. Add back the radiation
terms in two groups according to whether the *incoming flavour* changes.
Use the same “only”, “either” and “both” tests as above.

#table(columns:(1.34fr,1.24fr,1.17fr,.89fr,.86fr,1fr,1.02fr), align:(left,right,right,right,right,right,right),
 [*Process*],[*Changed only*],[*Same only*],[*Either*],[*Both*],[*S−*],[*V−*],
 [Drell–Yan],[279],[0],[0],[0],[279],[3],
 [Higgs],[1],[0],[1],[10],[12],[0],
 [Top pair],[0],[4],[0],[4],[8],[272],
 [DY + jet],[42],[202],[122],[11],[377],[151])
#small[V− is the separate virtual residual, excluded from S−. An outgoing
gluon splitting to quarks can leave incoming flavours unchanged. The
#link(tables+"/guarded_composition.csv")[full classification] and
#link(tables+"/guarded_migration.csv")[jet-cut tests] overlap within S−.]

DY has 279 changed-only events. With a jet, the unchanged group alone
decides the sign in 202 cases. A single treatment of flavour-changing
collinear terms therefore has very different reach in these two samples.

#section[What produces the separate virtual signs?]
The residual is the finite loop minus its fitted approximation. Where the
fit overshoots, that difference is negative. This happened in 272 of 476
residual events for top pairs, 151 of 341 for DY + jet and three of six
for DY. The Higgs run had none. #link(<combos>)[Including the loop in S]
lets this difference cancel with other Born-like terms before unweighting.

#section[How often is an H event negative near a beam?]
Use the extra parton in the real partonic centre of mass. Define “near”
by $abs(cos theta^*)>0.9$. DY + jet has two possible partons and is omitted.

#table(columns:(1.1fr,1.35fr,.91fr,1.37fr,.89fr), align:(left,right,right,right,right),
 [*Process*],[*Near, H− / H*],[*Rate*],[*Elsewhere, H− / H*],[*Rate*],
 [Drell–Yan],[230 / 1,043],[22.05%],[133 / 6,307],[2.11%],
 [Higgs],[3 / 1,055],[0.28%],[22 / 5,390],[0.41%],
 [Top pair],[402 / 1,610],[24.97%],[2,599 / 5,925],[43.86%])
#small[The #link(tables+"/guarded_origins.csv")[negative rate] peaks near the beams in DY and
away from them in top pairs. In DY, 181 negative H events carry an extra gluon
and 182 a quark or antiquark. In top pairs 2,869 of 3,001 carry a gluon.]

#pagebreak()
#title[Why the jet requirement matters] <jetcuts>
#sub[Drell–Yan plus a jet has a second hard scale and a boundary in phase space]

Generation requires a $k_T$ jet with $p_T>30$ GeV and radius 0.7. A real event
can fail while its projected Born passes. The real matrix element then receives
zero weight, but subtraction for a shower off that Born is still required.
These events test migration through the generation cut. They tell us little
about whether a shower kernel is too large where the real term is present.

#table(columns:(1.38fr,.97fr,1.1fr,1.07fr,1.09fr,.85fr),align:(left,right,right,right,right,right),
 [*10,000 each*],[*All H*],[*With real*],[*No real*],[*Ordinary S*],[*Pivotal*],
 [Folded Δ],[834 / 4,228],[430 / 3,824],[404 / 404],[362 / 5,401],[177],
 [Symmetric Δr],[647 / 4,055],[293 / 3,701],[354 / 354],[377 / 5,604],[186])
#small[Counts give *negative / total*. The two H subsets split “All H” according
to whether the real term survives the jet cut. “Pivotal” counts negative S
events that would change sign or reach zero if one omitted terms on folds
with a failed jet cut. The omission is only a diagnostic.]

In the Δr run all 354 H events without a real term are negative. Of the 3,701
H events with a real term, *293* are negative (7.92%).
The subtractions from incoming histories alone exceed that real weight in
170 cases where outgoing histories do not. The converse holds in 60 cases.
Either group suffices in nine cases and 54 require both. This split uses the
inner matching histories. It cannot identify a particular shower emission.

All 377 ordinary negative S rows have positive and negative folds. Of these,
321 include terms with a failed real jet cut. The 186 pivotal cases overlap
the decomposition by flavour. Adding the two classifications would count
events twice. The 151 negative virtual residuals are separate.

#fig("jet_boundary.svg")
#small[Left, mean number of negative H events surviving the output selection
from the subset with no real term. Right, independent folded Δ runs changing
one generation cut at a time relative to 30 GeV and radius 0.7. Both panels
use anti-$k_T$ jets with $R=0.4$ after showering. Twelve showers per event
are averaged before computing errors. Points at different cuts are correlated.]

#section[Use a common output selection]
At 30 GeV the signed Δ rate rises from $297.3±2.7$ to $324.6±3.9$ pb
when the generation cut drops to 20 GeV. At 50 GeV it changes from
$138.1±2.2$ to $146.7±3.0$ pb. Migration of the original negative H subset
alone cannot explain the difference. The positive radiation sample also
changes. At 10 GeV generation the same two output rates are $313.1±6.2$ and
$144.6±4.4$ pb. The number of negative H events with no real term falls
from 404 to 250 per 10,000, while ordinary S negatives rise from 362 to
770. At 30 GeV generation, changing only the jet radius to 0.4 gives 490
and 497, respectively.

At the original generation settings, the paired Δr shift above 50 GeV is
$+0.29±0.22$ pb. Varying the shower renormalization scale by factors of
0.9 and 1.1 changes the Δ result by $-0.32±0.32$ and $+0.42±0.32$ pb.
The generation-cut dependence is larger. Check stability under a lower
generation cut for the intended analysis.

#small[All rates above use generated events. Restoring estimated missed MINT
weight in the 30 GeV generation sample changes the two signed Δ rates above
30 and 50 GeV by $-2.31±0.72$ and $-0.90±0.22$ pb. For the independent
Δr file the estimates are $-2.91±0.69$ and $-1.49±0.27$ pb. The common-event
transfer at 50 GeV changes by only $-0.002±0.003$ pb.
See the #link(<sampling>)[sampling audit] for assumptions.]

#pagebreak()
#title[Which signs reach an analysis?] <selections>
#sub[The same hard events, showered twelve times apiece]

A hard event keeps its sign through the output shower. It can move in or out
of a selection as radiation changes. For hard event $i$, let $a_i$ be the
fraction of its twelve showers that pass. Among selected events the negative
fraction is $sum_(i: w_i<0) a_i slash sum_i a_i$. Count each hard event once
when estimating its uncertainty. Treating all twelve showers as independent
hard events would make the estimates look too precise.

#fig("selected_signs.svg")
#small[Height gives the negative percentage *within* each exclusive bin for
the guarded symmetric run. Each colour identifies the source of the hard
weight. Error bars cover one standard error on the total. Vertical scales
differ. “0j” means no anti-$k_T$ jet above 10 GeV with $abs(y)<5$.
For DY + jet only 8.6 events per run enter 0j, so we omit that bin.]

#section[Require a leading jet above 30 GeV]
#table(columns:(.90fr,.95fr,1.44fr,1.48fr,1.23fr,1.54fr),align:(left,right,right,right,right,right),
 [*Process*],[*Selected*],[*Hard H*],[*Ordinary S*],[*Residual V*],[*Negative fraction*],
 [Drell–Yan],[6,151],[24.58 / 4,208.25],[17.25 / 1,942.50],[0.33 / 0.67],[0.685 ± 0.066%],
 [Higgs],[15,311],[0.58 / 5,833.83],[2.08 / 9,476.92],[0 / 0],[0.017 ± 0.006%],
 [Top pair],[26,463],[1,480.17 / 5,872.75],[5.58 / 20,340.50],[139.50 / 249.33],[6.142 ± 0.129%],
 [DY + jet],[7,703],[276.25 / 2,923.83],[179.67 / 4,498.08],[132.83 / 281.25],[7.64 ± 0.27%])
#small[H, S and V show *negative / total* within each class. Counts average twelve
showers of the same 50,000 hard events (10,000 for DY + jet). Numbers are
rounded independently. The uncertainty includes sampling and shower
fluctuations, with no correction for missed MINT weight.]

*Top pairs.* The 30–50 GeV bin still has $9.03±0.20%$ negative events.
Above 50 GeV this falls to $4.12±0.12%$. Hard subtraction dominates both
regions. In DY the fraction falls to $0.146±0.032%$ above 50 GeV.

*DY + jet.* Nearly all the 354 negative H events with a failed real jet cut
end up below 30 GeV. Only 21.5 reach 30 GeV and 0.17 reach 50 GeV on
average. Above 50 GeV the virtual residual still contributes 77.0 of 226.9
negative events. Correcting for the sampled bound excess at fixed channel
and stream counts raises 7.64% to an estimated 7.80% at 30 GeV.

#note[*Higgs.* In the original undamped run 4.4 of the 29 negative hard events
survive the 30 GeV requirement per showering, among 15,260 selected events.
This gives $0.029±0.007%$. The small inclusive penalty is a good guide to the
overall cost here. Sparse bins still need their own check.]

#section[How much would selection change the saving?]
For a selection with acceptance $a$, the effective yield per generated event
is $Y=a(1-2 f_-)^2$. Estimate $1-Y_Delta slash Y_(Delta r)$ on the common
mode-1 sample, normalizing Δr to the retained absolute weight. At 30 GeV
the predicted savings are $0.25±0.03%$ for DY, $0.04±0.01%$ for Higgs,
$6.86±0.20%$ for top pairs and $5.56±0.36%$ for DY + jet. These paired errors
keep the correlation between acceptance and sign. This proxy estimates
the cost for a selected rate. A differential fit can have different priorities.

#small[The #link(tables+"/selected_signs.csv")[selection table] also covers folded Δ,
the paired Δr estimate and the combined settings. DY and DY + jet are separate predictions for different Born multiplicities.]

#pagebreak()
#title[Soft-gluon radiation in top pairs] <softcurrents>
#sub[From a sign in the event file to a test of the soft-gluon current]

#fig("sign_kinematics.svg")
#small[Negative fraction among H events in each bin. We use the guarded symmetric
profile. Error bars are one-standard-error Wilson intervals. The last bin
includes overflow. Flavour and momentum alone cannot assign a shower history.]

In the low-$p_T$ gluon region below 0.1 in the top panel, 2,380 of 2,472
H events are negative. On 2,772 of all 3,001 negative H rows the incoming
histories’ $M+G$ alone outweighs the *whole* grouped $R$. This remains
possible when the writing sector has a final-state sister. For negative H
rows, median $abs(h)/R$ before transfer is 55.9% in top pairs, 9.9% in DY
and 2.9% in Higgs production.

#section[Check the angular pattern at a fixed Born point]
At $sqrt(hat(s))=500$ GeV and $cos theta=0.5$, add a gluon of energy
$10^(-3)$ GeV. Compare the massive soft current from colour-correlated Born
amplitudes with the sum of MG7’s native, flow-averaged shower kernels.
The exact real matrix element agrees with the current within $4 times 10^(-6)$.
#fig("soft_pattern.svg")
#small[Integrate over azimuth and both signs of rapidity before taking ratios.
The dashed curve uses the colour-connected dipoles of the leading flows,
with the shower’s colour factor at each end. DY gives unity. The test isolates
MG7 kernels before the $G$ replacement. These are fixed partonic examples.]

The incoming kernels each follow one end of a beam–beam dipole. With a
coloured final state, the physical soft current also connects the beams
to outgoing colour charges. At central angles, incoming radiation alone
can already be too large. Additional top radiation deepens the mismatch.
For $abs(eta)<1$ the ratios of exact to model angular integrals are
*0.685* for gluon fusion and *0.381* for quark annihilation. Integrating
over $abs(eta)<3$ gives 0.854 and 0.682. On the ring at $abs(eta)=3$
alone they reach 0.996 and 0.991. Much of the excess is present at leading colour.

#small[The #link(validation+"/soft_current/README.md")[scan] varies mass,
angle and emission energy. It does not measure the full Pythia emission
density or the luminosity-weighted fraction attributable to this mechanism.
At 2 TeV we doubled the probe energy to stay above MG7’s technical
$xi=10^(-6)$ boundary. The angular integral for central top production in
gluon fusion then gives 0.880 for $abs(eta)<3$, also seen at $k_T=3$ GeV.]

#pagebreak()
#title[The forward-trial prescription] <prescription>
#section[Match rows at a common projected Born]
After MG7 combines contributions at a MINT point, let $s$ be one signed S row
and $h_i$ its eligible opposite-sign H partners. Each H row belongs to at most
one pool. Use the outer sector’s written flavour map even if the KL sum
includes different internal Born histories. Draw the normal S fold and sector
early, retain them for output, and call their scalar shower start $Q$.

For the extra parton $e$ and its FKS sister $j$, first compute the *raw*
resolution from the stored H momenta in the Born frame,
$ k_i = cases(
 p_(T,e) & "for an incoming sister",
 min(p_(T,e), min(abs(bold(p)_e),abs(bold(p)_j)) sqrt(2(1-cos theta_(e j)))) & "otherwise".) $
Use $q_i=max(3 " GeV",rho k_i)$ for the trial threshold. Require $k_i>0$ and
$q_i<Q$. The comparison with the shower ordering scale is a prescription
choice. For $x_i=min(1,k_i/Q)$, set $D_i=x_i$ (linear) or $2x_i/(1+x_i)$
(symmetric). The latter divides $k_i$ by the arithmetic mean of $k_i$ and
$Q$ below $Q$. Both profiles vanish linearly. Apply the threshold floor *only* to $q_i$.

#section[Allocate first, then draw the mark]
For $T=sum_i abs(h_i)>0$, allocate $a_i$ before running $n$ independent trials
from this Born. Each returns the first accepted scale $t_j$ in competition
between initial- and final-state radiation (ISR and FSR). Empty gives zero.
The shower supplies a bound $F$ on mandatory branches. Keep the full denominator.
$ B = min(1,abs(s)/T), quad a_i=B abs(h_i) D_i, quad
 P_i=1/n sum_(j=1)^n bold(1)[t_j > max(q_i,F)], quad d_i=r a_i P_i. $
With $epsilon=op("sgn")(s)$ the two updates are
$ s' = s - epsilon sum_i d_i, quad h_i' = h_i + epsilon d_i. $
No sign flips. The signed sum is unchanged and the absolute sum falls by
$2 sum_i d_i$. Unused shares stay with their original event. MINT trains
the envelope on the original magnitude and integrates the reduced one.
A retry declines the entire row. The separate virtual residual never pairs.

#section[What limits the gain?]
On 3,766 negative H rows in the top control, split the original magnitude
into $1-B$, $B D(1-P)$, $B(1-D)(1-P)$, $B(1-D)P$ and $B D P$.
Set $B=0$ on ineligible rows. This makes the overlap of the two suppressions explicit.
#table(columns: (1.2fr,1.15fr,1.25fr,.9fr,1.28fr,.85fr),align:(left,right,right,right,right,right),
 [*Profile*],[*Unallocated*],[*No mark only*],[*Both*],[*Damping only*],[*Moved*],
 [Linear],[1.8%],[13.9%],[19.5%],[48.6%],[16.1%],
 [Symmetric],[1.8%],[18.7%],[14.7%],[40.3%],[24.4%])
#small[Mode 1 before transfer, $r=1$. An ordinary negative S in DY faces a
different constraint. Limited eligible H magnitude accounts for 75% of that
negative weight. Only 2.6% moves with the symmetric profile.]

#pagebreak()
#title[Shower API and run controls] <api>
#section[Two shower queries]
Use the #link(pyrepo + "/blob/" + pysha + "/include/Pythia8Plugins/DeltaRShower.h")[Pythia 8.318 plugin at `e2771187`].
One `DeltaRShower(EA, EB, nBornColoured, extraSettings = {})` per thread takes
proton energies in GeV and the number of coloured Born finals. MG7 leaves
the extra settings empty. No FKS labels, event indices or weights cross the interface.

#table(columns: (1.55fr,2.45fr),
 [*Input or result*], [*Meaning*],
 [`first(legs, scalup, seed)`], [Massless incoming legs along +z then −z, then Born finals.
 Each `{id,col,acol,e,px,py,pz}` uses lab GeV and LHE colours.
 Scalar start in GeV. Pythia accepts seeds 1–900,000,000. MG7 uses $1+floor(899999998 u)$ with $u$ from `ran2`.],
 [`{pt, kind}`], [First accepted ordering scale in GeV. Kind 1 ISR, 2 FSR, (0,0) empty.
 MG7 uses the scale. This is one draw, with no density estimate.],
 [`forcedPtMax(idA,idB)`], [Conservative upper scale $F$ in GeV for a forced
 incoming QCD branch. Zero if neither incoming flavour requires one.],
 [`DeltaRShowerRetry` / `DeltaRShowerError`], [The API throws. MG7 declines
 all trials on this row for a retry, and aborts on other failures.])

The auxiliary trial uses its own fixed settings independent of the run and
shower cards. It uses supplied masses, scalar $Q$, PDF 13, one-loop
$alpha_s(m_Z)=0.118$ without CMW, global first FSR recoil and no remnants.
The output shower reads the ordinary LHE masses and dipole limits.
Reusing the trial as the output shower would change the prescription.

#section[Set `value = key` in `Cards/run_card.dat`]
#table(columns: (1.28fr,.5fr,2.68fr),align:(left,center,left),
 [*Key*],[*Default*],[*Effect*],
 [`deltar_mode`],[0],[0 bypasses the API, 1 writes paired diagnostics in step 2, 2 changes MINT steps 1–2.],
 [`deltar_strength`],[1],[$r in [0,1]$. Set 0 to disable cancellation.],
 [`deltar_cap`],[0],[$eta in [0,1]$. Controls the independent S ceiling.],
 [`deltar_qfactor`],[1],[$rho>0$ multiplies $k$ before the floor.],
 [`deltar_trials`],[1],[Number of trials per eligible S row, at least one.],
 [`deltar_damping`],[True],[Apply $D$ to both shares. False requires profile 0.],
 [`deltar_profile`],[0],[0 linear, 1 symmetric.],
 [`deltar_guard`],[True],[Use $F$ and skip the ceiling for $F>0$. False replays the historical threshold treatment.])

#section[Build and run]
Export `DELTAR_PYTHIA8` before compiling or relinking the generated process.
Without it MG7 builds a stub. Set `PYTHIA8DATA` to `share/Pythia8/xmldoc`
under the installation on workers. Use a fresh export after a card schema change.
For an active mode 2, rerun integration after changing a transfer setting.
MINT records the seven settings in `IDE 16` and rejects missing, unexpected or
inconsistent records at generation. Mode 0, mode 1 and zero transfer with
zero ceiling accept grids without that marker. See the
#link(validation + "/README.md")[guide and tests].

#note[Mode 1 with an active setting leaves hard weights unchanged.
At eligible points it draws the S scale owner before choosing an event,
uses that same scale if it writes an S event and consumes random numbers
for the trial. Use it as a paired control for mode 2. The random sequence
can differ from mode 0.]

#pagebreak()
#title[Why the shift can be subleading] <counting>
#section[Two separately switchable terms]
Let $G_X[A]$ be the expectation of a measurement $A$ after showering state $X$.
The optional ceiling selects a partner with probability
$eta_i a_i (1-P_i)/abs(s')$ and caps positive S starting scales at $q_i$.
Here $eta_i=eta$ except that the guard sets it to zero for $F>0$. For
zero residual skip the draw. The probabilities fit because
$r P_i+eta_i (1-P_i)<=1$. The signed change at a point is
$ delta[A] = epsilon sum_i a_i (r P_i (G_(H_i)-G_S) +
 eta_i (1-P_i) (G_(S,i)^"cap"-G_S)). $
The first term changes the weights before unweighting. The second changes only
the S continuation. Both vanish for a unit measurement under unitary evolution.

#section[Fixed-order and logarithmic counting]
At fixed resolved kinematics, factor out the Born order $alpha_s^b$. The
allocation is bounded by $abs(h_i)=O(alpha_s^(b+1))$. A perturbative
mark costs one extra power of $alpha_s$. The two S evolutions first differ
by one emission or its no-emission counterpart. Thus each contribution
starts at $O(alpha_s^(b+2))$ in a joint expansion of the hard and shower
couplings, with fixed five-flavour PDFs and perturbative starts.

For $0<=A<=1$, the shower expectation difference is bounded by one,
even if the measurement is a veto whose threshold tends to zero. At $eta=0$
the change is bounded by the total moved magnitude $sum_i d_i$ on one
side of the transfer. Taking one sign can spoil azimuthal cancellations, so
bound the *absolute* density by $d k/k$ times powers of $ln(Q/k)$.

At a single hard scale and fixed Born point, $D_i<=2k_i/Q$ suppresses the
owner’s soft and collinear limits even when the mark saturates.
$ integral_0^(v Q) (d k)/Q ln^m(Q/k) = O(v ln^m(1/v)) quad (v arrow.r 0). $
For a different final-state collinear pair, the owner resolution may stay
large. Here one needs the *outer FKS partition* multiplying the KL sum.
Its relative weight vanishes like $theta^3$ against a massless collinear
competitor for the angular power 1.5 used here. A competing soft-gluon
distance contains $E^1.5$. With these protections, an ordinary perturbative
mark and $Q$ of hard size, the insertion cannot supply a leading log of a
global veto. This argument does not prove NLL, non-global or uniform
multiscale accuracy.

#section[One failure of the unguarded argument]
Pythia can force backward $g -> Q overline(Q)$ near an incoming heavy-flavour
threshold. One DY point with $k=4.74$ GeV and $Q=74.94$ GeV was marked
1,024 times out of 1,024 at *every* coupling. Requiring $t>F=6.79$ GeV
there leaves 36 at the weakest coupling. This was the only threshold raised
among the 4,143 eligible negative H probes. Its formal importance exceeds its
effect on the paired DY fraction (about $10^(-5)$ percentage points).
#fig("weak_limit.svg")
#small[At $alpha_s=0.118 lambda$, measure $C(lambda)$ by multiplying the mean guarded
linear transfer fraction by $lambda$, rescaling $h -> lambda h$ and
$s -> s_"Born"+lambda(s-s_"Born")$ in the capacity. Last powers are
2.008 ± 0.029, 2.021 ± 0.025 and 1.990 ± 0.008 for DY, Higgs and top.
This tests the extra emission power at fixed points, PDFs and Δ tables.]

#pagebreak()
#title[What if another singular limit is closer?] <sectors>
#sub[Check the bound in the joint soft and weak-coupling limit]

The emitted parton and its sister determine the damping. The hardest test is
a row with a fairly large owner resolution and a much smaller distance to
a different singular limit. This is possible when the Born already has a jet.

#section[An absolute bound for the transfer]
At fixed Born, set $ell=ln(Q/k)$ for $0<k<Q$. Suppose the absolute H
density per unit $ell$ is bounded by $C alpha_s (1+ell)^m$ relative to the
Born rate. Suppose also that the inclusive probability of a perturbative
trial above threshold is bounded by $min(1,C' alpha_s (1+ell)^2)$.
The latter follows from bounding the probability by the integrated emission
rate, with bounded PDF ratios and fixed resolution multiplier. The guard
removes mandatory threshold branches. A finite number of trials averaged
with the original denominator obeys the same bound.

The allocated magnitude is bounded by the H magnitude, even when the
available S weight depends on the coupling. Both profiles supply
$D<=2 e^(-ell)$. For any bounded acceptance between zero and one,
the mean signed rate change relative to Born is bounded in this limit by
$ 2 C C' alpha_s^2 integral_0^infinity e^(-ell) (1+ell)^(m+2) dif ell. $
The integral is finite and independent of the measurement threshold.
This is why a moving recoil veto need not generate a leading logarithm.
The bound does not say that the coefficient is small. It requires a single
hard scale and perturbative control of the rates. It applies to the transfer
alone, with the ceiling off.

#section[Check the missing corners directly]
For DY + jet, let $k_"sing"$ be the smallest distance to a soft gluon,
a beam collinear pair allowed by FKS, or a final-state collinear pair
allowed by FKS. A small ratio $z=k_"sing"/k_"owner"$ tests the competing
limits where the outer FKS partition is needed. We measured the fractions
below each cut in the guarded symmetric control.

#table(columns:(1fr,1.2fr,1.25fr,1.25fr),align:(left,right,right,right),
 [*Cut*],[*All H magnitude*],[*Eligible H*],[*Moved H*],
 [$z<0.1$],[$7.21 times 10^(-4)$],[$7.91 times 10^(-7)$],[$4.67 times 10^(-7)$],
 [$z<0.03$],[$2.05 times 10^(-5)$],[$7.17 times 10^(-10)$],[$4.97 times 10^(-10)$],
 [$z<0.01$],[$3.84 times 10^(-7)$],[$7.31 times 10^(-13)$],[$1.17 times 10^(-12)$])
#small[Each column has its own denominator. All 171,197 scalar proposals enter,
including rejections. Weight by the inverse MINT bound before normalizing
within the ordinary stream in each channel. Hold the hit mixture fixed.
The #link(validation+"/owner_limits/README.md")[independent replay] reproduces
all 10,000 events. The loss of S plus H magnitude equals twice the H
transfer to within $3.7 times 10^(-15)$ in units of the bound.]

All 6,687,867 H groups had a single owner and fold, including groups with
several histories. Beam energies agreed in all 754,182 groups with a final
sister. The beam transverse momentum is invariant under the longitudinal
boost in initial-state mappings. This tests the specific frame and partition
in this sample, with additional flavour-row grouping off. Rare tails in a
finite sample cannot establish asymptotic powers.

#pagebreak()
#title[How the shift scales with the coupling] <weak>
#sub[Separate a test of the first extra power from a test of its numerical size]

#section[Measure signed spectra on the same 50,000 top events]
For each eligible Born row redraw the trial with fixed
$alpha_s=0.118 lambda$. Keep every hard weight, scale, Δ table and output
shower fixed. The signed change already contains the H weight. Only one
further power of $lambda$ is therefore expected here. The original seeds
reproduce all 45,054 eligible event transfers to within $3 times 10^(-14)$.
#fig("weak_response.svg")
#small[Symmetric profile. A plateau on the left indicates a linear response.
Average 32 trial seeds per event, 160 for $lambda<=1/8$, and twelve output
showers. Each hard event is one statistical unit. The dashed line
is the fitted linear coefficient. Points at different couplings are correlated.]

#table(columns:(2.18fr,1.11fr,1.15fr,1.15fr),align:(left,right,right,right),
 [*Quantity*],[*Slope (pb)*],[*Nominal (pb)*],[*Intercept (fb)*],
 [Change in absolute rate],[−49.52 ± 0.45],[−29.87 ± 0.26],[+4.2 ± 2.4],
 [Pair recoil ≥ 150 GeV],[−0.530 ± 0.020],[−0.254 ± 0.011],[+0.24 ± 0.12],
 [No jet above 10 GeV],[−1.32 ± 0.07],[−1.12 ± 0.03],[−0.12 ± 0.27],
 [No jet above 30 GeV],[+1.72 ± 0.32],[+0.21 ± 0.17],[−0.8 ± 1.4])
#small[Fit $a lambda + b lambda^2$ for $lambda<=1/8$. The intercept comes
from a separate fit allowing a constant. Fit errors condition on the integration
grids. The nominal result uses running coupling and includes the common
normalization error.]

The nominal absolute reduction reaches only $(60.3 ± 0.3)%$ of the slope
extrapolated to one. The 30 GeV veto’s response nearly disappears.
For recoil above 150 GeV the quadratic fit gives $chi^2=12.3$ for four
degrees of freedom. Narrowing the range to $lambda<=1/16$ gives a stable
slope of $-0.534 ± 0.022$ pb. The leading-jet histogram’s joint test
of zero intercept gives $chi^2=16.5$ for eight bins ($p=0.036$), the
most discrepant of six related tests. The
#link(validation+"/weak_response/README.md")[coupling test] supports a
perturbative mark. It cannot establish LL accuracy by itself.

#section[Now vary the output shower as well]
Keep the same hard events, signs and pairing budgets. Vary both shower
couplings together and multiply the moved weight by $lambda$ to *insert*
one explicit hard power. Let $v=200 exp(-0.4/sqrt(lambda))$ GeV. The ratio
$delta/B$ compares the signed rate change below $v$ with the one-sided bound
$B$, half of the absolute weight removed. Average eight output showers per
event. Different couplings share seeds.

#table(columns:(.8fr,1.05fr,1.1fr,1.18fr,1.7fr),align:(left,right,right,right,right),
 [*$lambda$*],[*$v$ (GeV)*],[*S passing*],[*$B$ (fb)*],[*$delta slash B$*],
 [1/16],[40.38],[96.48%],[93.31],[−0.264 ± 0.018],
 [1/32],[20.81],[96.23%],[23.74],[−0.699 ± 0.015],
 [1/64],[8.15],[96.23%],[6.01],[−0.939 ± 0.011])
#small[The S acceptance is nearly constant. Fewer H partners pass as the cut
falls below their recoil. The shift can approach the bound even as the bound
itself tends to zero. At fixed 10 and 30 GeV cuts the last local powers
from $1/128$ to $1/256$ are $1.981±0.008$ and $1.972±0.034$.
This #link(tables+"/joint_conditional.csv")[conditional test] cannot measure
how the hard-event distribution itself changes.]

#pagebreak()
#title[Regenerate the hard events as well] <joint>
#sub[A fixed-coupling test with ten new integrations and 1.3 million top events]

In a private export, set the hard, auxiliary and output shower couplings to
$0.118 lambda$, with $lambda = 1, 1/2, …, 1/64$. Regenerate the hard points,
signs and allocations. Keep the PDFs fixed and replace the tabulated
no-emission probability by $Delta^lambda$. This rescales the exponent while
retaining its running-coupling shape. Even $lambda=1$ is a test point. The
production calculation uses running couplings.

In the first seven runs each point uses 100,000 mode-1 events, eight auxiliary trials, one output
shower and the symmetric profile. Use the full virtual in S, sum loop
helicities and group identical H rows. The signed integral divided by
$lambda^2$ fits $(580.0±0.7)+(351.8±2.2)lambda$ pb
($chi^2=3.52$ for five degrees of freedom), as expected for a Born term
of order two plus its NLO correction.

#section[Does the relative change start quadratically?]
#fig("joint_coupling.svg")
#small[Left and middle, veto shift divided by the signed inclusive rate and
by $lambda^2$. Use minus the change in the resolved complement because
the inclusive change vanishes. Right, fraction of the absolute rate
removed divided by $lambda^2$. The shaded area is the fit window.
The two 30 GeV checks are strongly correlated.]

#table(columns:(1.86fr,1.29fr,1.03fr,1.63fr),align:(left,right,right,left),
 [*Fit over 1/16 to 1/64*],[*Power (68%)*],[*$chi^2$ at 2*],[*Interpretation*],
 [Recoil veto, 30 GeV],[1.98 (1.81–2.16)],[0.53],[Consistent],
 [Jet veto, 30 GeV],[1.98 (1.81–2.16)],[0.43],[Consistent],
 [Recoil veto, 100 GeV],[2.50 (1.99–3.00)],[2.68],[Sign changes],
 [Absolute rate removed],[1.89 (1.86–1.92)],[13.08],[Residual curvature],
 [Drop in $f_-$],[1.88 (1.82–1.95)],[4.48],[Consistent at 5%])
#small[Fit $a lambda^p$ in the original signed units. Intervals profile the amplitude
at $Delta chi^2=1$. The fixed-power test has two degrees of freedom.
The #link(validation+"/joint_scan/criteria.md")[criteria] were set before the
three 100,000-event samples in the fit window were available.]

Both primary shifts pass. At $1/64$ only 15 negative events contribute to
the resolved recoil change at 30 GeV and none at 100 GeV. The 100 GeV
control has little power to resolve its leading term. The absolute reduction
divided by $lambda^2$ rises from $0.284±0.005$ to $0.321±0.016$.
The benefit shrinks from 1.614 to 0.0036 percentage points between
$lambda=1$ and $1/64$. The unconditional inclusive shifts are all within
$1.25 sigma$ of zero. No phase-space point was rejected for a numerical failure.

#section[A second test at weaker couplings]
Repeat at $1/64,1/128,1/256$ with 200,000 fresh events each and
64 trials. The #link(tables+"/fixed_fits.csv")[fitted powers] are 1.96
(1.93–2.00) for the absolute reduction and 1.80 (1.65–1.97) for the
30 GeV recoil veto. For the latter, a quadratic fit gives $chi^2=1.43$
and a linear fit 34.5, each with two degrees of freedom. The 30 GeV jet
veto gives 1.48 and 34.3. Only 3, 0 and 0 negative events contribute at
100 GeV. We draw no conclusion there.

#section[A moving threshold has a short range]
With $Q=m_(t overline(t))/2$ and $v=Q exp(-0.5/sqrt(lambda))$,
$lambda ln^2(Q/v)=0.25$. The last cut reaches 3.17 GeV at threshold.
The change relative to the signed total there is
$(-3.27±0.39) times 10^(-5)$, about 82% of the one-sided bound.
The small log range, trial floor and deformed Δ limit this check. The
argument about leading logarithms rests on the #link(<sectors>)[integrable
bound].

#pagebreak()
#title[Are the shifts small in physical bins?] <bins>
#sub[Same hard events, twelve output showers per event and setting]

The auxiliary trial decides how much cancels. It is then discarded. Removing
negative H weight increases the signed contribution of those real states,
while removing positive S weight reduces the ordinary Born shower. The
two states populate different recoil and jet bins. A visible redistribution
at fixed total rate is therefore expected.
#fig("guarded_radiation.svg")
#small[Signed bin changes divided by the Δ bin. Orange and green change the transfer.
Triangles instead vary the output ISR and FSR renormalization scales on Δ events.
∅ means no selected jet. Each error includes numerator–denominator covariance
after averaging repeats for each LHE event. Bin spacing is by index.]

#table(columns: (1.72fr,1.12fr,1.16fr,1.12fr,1.12fr), align:(left,right,right,right,right),
 [*Top pairs, %*],[*Linear*],[*Symmetric*],[*μ × 0.9*],[*μ × 1.1*],
 [Recoil 0–5 GeV],[−0.83 ± 0.03],[−1.18 ± 0.05],[−4.65 ± 0.83],[+3.68 ± 0.86],
 [Recoil 100–150],[−0.44 ± 0.05],[−0.81 ± 0.07],[+1.00 ± 0.42],[−1.33 ± 0.40],
 [No jet above 10],[−0.91 ± 0.02],[−1.27 ± 0.04],[−1.98 ± 0.34],[+1.68 ± 0.34])
#small[For comparison, halving and doubling the output scales moved the first
bin by −25.6% and +30.1%. The hard weights, auxiliary marks, matching scales,
PDFs and counterterms stay fixed in these shower-only tests.]

#section[Where the comparison is informative]
For the symmetric transfer the largest absolute central recoil shift in
DY is 0.092% and in Higgs production 0.018%. In all 78 recoil and first-
and second-jet bins the absolute shift is smaller than the larger absolute
response to halving or doubling the scale. With ±10%, five top bins exceed
that reference. They include leading-jet $p_T >=100$ GeV, where the change
is −0.70% and the scale responses are +0.21% and −0.15%.

A scale test has little leverage on observables that hardly move under
the shower. For example, in the 750–1,000 GeV top-pair mass bin the paired
shift is −0.59 ± 0.25% while the ±10% responses are both about −0.02%.
The DY mass is invariant under shower recoil in this setup.

#note[The recoil peak and zero-jet tests support the expected size of a
subleading effect. A scale envelope cannot prove logarithmic accuracy.
Use the power counting and paired bin changes together. Report the
variation between profiles as a change of matching prescription.]

#pagebreak()
#title[Compare a change of matching scale] <starts>
#sub[Top pairs with a new integration and 200,000 events per scale]

A shower renormalization scale tests the coupling used in each branching.
Here we change `shower_scale_factor` in MG7 by factors of two. This changes
the available radiation phase space, the subtraction and Δ itself. We retrain
the grids, generate events and shower the new files. The two variations and
the central run have independent seeds.

#table(columns:(.9fr,.87fr,1.45fr,1fr,1.38fr,1.03fr),align:(left,right,right,right,right,right),
 [*Factor*],[*S start*],[*Integral (pb)*],[*Δ*],[*Δr drop (pp)*],[*Δr*],
 [0.5],[56.9],[676.1 ± 1.3],[4.961%],[1.365 ± 0.018],[3.596%],
 [1],[114.6],[675.4 ± 1.2],[7.593%],[1.645 ± 0.018],[5.948%],
 [2],[229.7],[674.8 ± 1.2],[9.257%],[1.290 ± 0.015],[7.966%])
#small[The start is median `SCALUP` in GeV over written S events. The integral
is signed. The last three columns give the measured negative fraction, the
paired reduction in percentage points and the predicted negative fraction.
All three use the symmetric profile in mode 1, grouping equivalent H rows and
summing the loop helicities with the virtual in S. Born spreading is off.]

#fig("starting_scales.svg")
#small[Left, each independent scale choice compared with central Δ. Right, the
paired change caused by Δr within each sample. The vertical ranges differ.
One output shower per hard event. The last bin includes the overflow.]

#section[Is the effect of the transfer of a plausible size?]
#table(columns:(1.63fr,1.2fr,1.2fr,1.17fr),align:(left,right,right,right),
 [*Top-pair bin, change in %*],[*Half start*],[*Double start*],[*Central Δr*],
 [Recoil 0–5 GeV],[+26.93 ± 2.23],[−11.11 ± 1.74],[−1.23 ± 0.07],
 [Recoil 40–60],[−5.56 ± 0.84],[−8.22 ± 0.88],[+0.75 ± 0.08],
 [Recoil ≥ 150],[−13.52 ± 1.12],[+51.15 ± 1.79],[−0.53 ± 0.03],
 [No jet above 10],[+31.50 ± 1.21],[−14.11 ± 0.89],[−1.26 ± 0.03],
 [No jet above 30],[+20.29 ± 0.59],[−13.56 ± 0.47],[+0.15 ± 0.04])
#small[All entries relative to the signed central Δ bin. The numerical bound
audit changed the rates by less than 0.29 statistical errors in the tested bins.]

Across all 26 recoil and jet bins, the central Δr change is smaller in
magnitude than the larger of the two scale changes. The scale variations
can both move in the same direction, as in the 40–60 GeV bin. They do
not bracket every change. These are empirical checks of size at finite
coupling. The starting scale is a poor choice of control for the sign
fraction alone. Lowering it removes many more negative H events while
strongly changing the spectrum.

#note[At half, central and double start the measured negative H counts are
*9,431*, *15,116* and *18,455*. S counts move the other way,
*490*, *70* and *58*. At half start, 489 of 490 still have
a positive Born, loop and integrated subtotal. Radiation terms reverse
the sign. Omitting only the flavour-changing remnant would restore just
23 of these 490. At central start, 14,805 of 15,116 negative H events have
an extra gluon. Replacing nonzero Δ factors by one in the recorded terms
leaves 15,112 negative. See the #link(tables+"/start_origins.csv")[sign audit].]

#pagebreak()
#title[Independent event-generation tests] <generation>
#sub[Can the prediction from a Δ sample reproduce unweighted Δr?]

Generate the same Δ hard histories with both diagnostic profiles (mode 1).
The event payloads agree after removing the `DR1` coefficients, and the
showered measurements agree event by event. Reweight by `keep`, including
zero-retention events. Compare to a fresh integration, unweighting and
shower for each profile (mode 2). Use signed bin cross sections in pb
and one shower per event on both sides here.
#fig("guarded_closure.svg")
#small[Symmetric profile. Upper panels show signed bin cross sections. Lower
panels show direct minus predicted in units of the combined standard error.
The overlays are a check of the implementation. The paired scale study
measures the much smaller physical difference between Δ and Δr.]

#section[Rates and spectra]
#table(columns:(1.1fr,1.33fr,1.33fr,1.35fr,1.18fr),align:(left,right,right,right,right),
 [*Process*],[*Δ integral*],[*Linear*],[*Symmetric*],[*Recoil χ²*],
 [Drell–Yan],[1823.4 ± 2.9],[1823.6 ± 3.0],[1827.1 ± 3.0],[12.3 / 17.3],
 [Higgs],[31.85 ± 0.11],[32.01 ± 0.11],[31.87 ± 0.11],[5.7 / 9.8],
 [Top pair],[676.0 ± 2.0],[674.1 ± 1.9],[673.5 ± 1.9],[3.9 / 10.1],
 [DY + jet],[347.5 ± 1.1],[347.6 ± 1.1],[346.4 ± 1.0],[11.0 / 21.0])
#small[Independent signed MINT integrals in pb. Last column gives linear /
symmetric $chi^2$ for predicted versus direct recoil (11 bins, 10 for DY + jet).
Errors include statistical uncertainty in each sample’s absolute normalization.]

For the three 50k benchmarks the six direct sign fractions agree with
predictions within 1.96 combined standard errors. Across 30 correlated
histogram tests the smallest nominal $p$-value is 0.064 (top rapidity)
and the largest individual pull is 2.69 (Higgs rapidity). All 252 direct
bin integrals are positive. The tests also cover masses, Collins–Soper
polar angle and both leading jets. We retain negative and empty bins.

*DY + jet.* The largest sign discrepancy is 1.60 standard errors. The symmetric
dilepton recoil gives $chi^2=21.0$ for 10 bins ($p=0.021$). Of 50 direct bins one
is negative. No jet above 10 GeV gives $-0.046 ± 0.138$ pb (four positive,
five negative), against $-0.143 ± 0.184$ pb predicted. This region lies
below the generation cut. It cannot test a physical zero-jet prediction.

#section[Statistics and scope]
The χ² uses the full fixed-count bin covariance plus the common normalization
error, treating the two runs as independent. Related histograms reuse events.
This comparison can miss biases common to both methods. The unweighting
checks below isolate one such bias.

#pagebreak()
#title[Controls before the Δr transfer] <controls>
#sub[How much of the gain comes from the underlying integration?]
#fig("strategies.svg")
#small[Historical, independent runs before the heavy-flavour guard. Δr means
linear damping and no ceiling. Raw means no damping. Below the line, hold
KL and $(2,2,1)$ folding fixed. The top Δr bar above it has no folding.]

#section[Combine signed weights before taking absolute values]
*Folding* sums radiation points at fixed Born. *Born spreading* redistributes
the Born term with a normalized $40 times 40$ table. *KL summation* combines
competing matching histories at a common real point. To undo them, put
`1 1 1 = folding` and `False = born_spreading` in the run card and set
`#MCExplicitKLSum` to `.false.` on the following line in `Cards/FKS_params.dat`.

Spreading with KL gave 0.904% negative events in DY and 0.172% in Higgs.
Adding linear Δr gave *0.836%* and *0.160%*. In DY only 16 of 46 surviving
ordinary negative S rows would change sign upon removing the flavour-changing
remnant, compared to 275 of 275 with KL + folding. The source mix matters.
With KL + folding the historical top sample went from 8.208% to 7.120%.

The written S scale comes from a fold and sector selected using absolute
contributions. Each can draw a different scale. The Δ factor can correlate
weights with those draws. Changing spreading or folding need not preserve
that joint distribution, even with exact normalization. See
#link("https://arxiv.org/abs/2611.06769")[Frederix and Torrielli] on the S scale choice.

#section[Is virtual sampling the limiting factor?]
The original top control used 530 separate virtual events in 50,000.
Setting `MinVirtualFraction` to 1 still produced 476 with raw Δr.
More loop calls in training do not combine the residual with the other S terms.

`MCVirtualInS` evaluates the finite loop on the first supported fold in
steps 1–2, replaces the type-15 approximation and eliminates the separate
type-14 stream. The fit in step 0 is unchanged. With raw Δr the top fraction
fell from 8.894% to 8.444% while generation CPU rose from 204 to 477 seconds.
DY moved from 4.693% to 4.906%. Fold selection and Δr allocation are nonlinear.
The loop may still sample helicities. `NHelForMCoverHels` defaults to 4,
and −1 sums them in all steps.

#pagebreak()
#title[Which cancellations preserve the shower?] <exact>
Let $L$ contain all inputs used by the output shower, including the momenta,
flavours, colour connections and starting scales. For an observable with shower
expectation $G(L)$, averaging a hidden variable in the signed weight $W$ gives
$ bb(E)[W G(L) | L] = bb(E)[W | L] G(L), quad
  abs(bb(E)[W | L]) <= bb(E)[abs(W) | L]. $
This preserves every signed bin in expectation and can reduce the absolute
integral. It applies before numerical rejections and unweighting. The tests
below leave Δr off. Use `Cards/FKS_params.dat` for these controls.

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
audit in mode 1 computes both quantities after writing the original event. In top pairs
the mean loss was 0.287% of the absolute weight. The uncertainty on the
paired gain includes the covariance of $s$ and $l$ conditional on that sample.

#note[*Scope.* Restore the three Boolean switches to false and $K=1$ for the
control. Changing the order of averaging and nonlinear Δr allocation can
change the prescription. The individual savings cannot simply be added.]

#pagebreak()
#title[Combine the controls and test again] <combos>
#sub[Independent event files at fixed KL summation and $(2,2,1)$ folding]

Use the guarded symmetric profile with a single trial, full strength and
no ceiling. First sum the loop helicities after training and group equivalent
H rows. Next place the full finite virtual in S. Finally enable Born spreading.
A fresh sample at each step gives the total effect including changes in the
S scale selection, cancellation budget and unweighting.

#table(columns:(1.03fr,1fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right,right),
 [*Process*],[*Δ*],[*Δr*],[*+ loop in S*],[*+ spread*],[*Saved*],
 [DY],[1.394%],[1.290%],[1.188%],[0.706%],[2.77%],
 [Higgs],[0.132%],[0.074%],[0.096%],[0.078%],[0.22%],
 [Top pair],[8.030%],[6.562%],[5.948%],[5.828%],[9.72%],
 [DY + jet],[13.69%],[11.75%],[10.25%],[10.60%],[15.07%])
#small[Generated negative fractions. “+ loop in S” includes the two sums
and `MCVirtualInS`. The final Δr sample also uses `born_spreading`.
Savings compare the last configuration to folded Δ, using the measured
frequencies. The separate #link(tables+"/combined_steps.csv")[Δ controls]
isolate each step with the transfer off.]

#section[What is left in the last configuration?]
#table(columns:(1.15fr,.74fr,.74fr,1.52fr,1.6fr),align:(left,right,right,right,right),
 [*Process*],[*H−*],[*S−*],[*Total negative*],[*CPU ms / effective*],
 [DY],[344],[9],[353 / 50,000],[4.7 → 6.6],
 [Higgs],[39],[0],[39 / 50,000],[5.6 → 5.5],
 [Top pair],[2,913],[1],[2,914 / 50,000],[33.8 → 49.1],
 [DY + jet],[762],[298],[1,060 / 10,000],[327.9 → 293.3])
#small[The separate virtual stream is empty. CPU sums the step-2 generator logs.
It excludes integration and showering. Shared hardware adds timing noise.]

In DY the S count drops from 271 to 9 upon spreading. In top pairs, most
of the improvement after Δr comes from absorbing the virtual residual.
Spreading changes the fraction by $0.120±0.149$ percentage points there.
In Higgs production the counts are too small to rank these variants.
For DY + jet, spreading changes 10.25% to 10.60% at a counting error
of 0.43 percentage point on this difference. The direct 10.60% differs by
$3.00 sigma$ from the paired prediction $9.34±0.28%$.

#section[A top-mass discrepancy and an independent repeat]
With the loop in S and spreading off, the 460–500 GeV mass bin gave
$82.53±1.17$ pb predicted and $88.06±1.19$ pb directly, a $3.32 sigma$
difference. The mass histogram gave $chi^2=26.18$ for eight bins.
This was the most discrepant histogram among the first 30 paired checks.

Two new 200,000-event samples gave $85.95±0.60$ and $86.44±0.60$ pb in the
same bin ($0.58 sigma$, histogram $chi^2=5.13$). The predicted physical
change in this bin was $-0.005 ± 0.060$ pb. The mass discrepancy did not recur.
The sign fractions differed by $2.67 sigma$ (5.948% predicted, 5.756% direct).
The independent step-1 integrals were $675.4±1.2$ and $675.2±1.2$ pb.

#pagebreak()
#title[Repeat DY + jet with 50,000 events] <jetconfirm>
#sub[Resolve the sign-fraction difference seen in the first two 10,000-event runs]

The smaller comparison with spreading gave $9.34±0.28$% predicted and
$10.60±0.31$% observed. The second-jet spectrum also had
$chi^2=20.79$ for seven degrees of freedom. We therefore repeated both
the control and direct generation with new seeds and five times as many events.

#section[Hold the hard settings fixed in the new pair]
Use the same 30 GeV generation cut, $(2,2,1)$ folds, full virtual helicities,
the exact finite loop in S, H grouping and Born spreading. Use the guarded
symmetric Δr prescription with one trial. Set the ordinary generation bound
multiplier to four in both runs. This increases the number of proposals
and reduces losses from upper-bound violations. The independent runs use
seeds 4860 and 4861.

#table(columns:(2.7fr,1.5fr,1.5fr),align:(left,right,right),
 [*Quantity*],[*Δ control*],[*Δr direct*],
 [Negative H events],[4,097],[3,553],
 [Negative S events],[1,600],[1,589],
 [All negative events],[5,697],[5,142],
 [Negative fraction],[11.394 ± .142%],[10.284 ± .136%],
 [Signed rate from integration],[346.84 ± .83 pb],[347.54 ± .80 pb],
 [Ordinary proposals],[3,252,508],[3,470,861],
 [Above the inflated bound],[152],[133],
 [Shower failures or flags],[0],[0])
#small[All counts refer to generated events before shower cuts. Neither
sample has a separate virtual stream. Its removal accounts for much
of the difference from the 13.69% control with 173 V− in 10,000.
#link(tables+"/jet_confirmation_samples.csv")[Run details].]

#section[Does the control predict the independent run?]
The retained fractions of the control predict $10.113±0.132$% negative
events. The direct result is $0.90 sigma$ higher. The same-event
drop of $1.281±0.036$ percentage points corresponds to *6.32% fewer events*
at fixed inclusive statistical power. This is the extra gain from Δr
with the other changes already enabled.

#table(columns:(2.8fr,1.2fr,1.32fr),align:(left,right,right),
 [*Signed distribution*],[*$chi^2$ / rank*],[*Largest pull*],
 [Dilepton transverse momentum],[3.96 / 10],[1.09],
 [Leading jet transverse momentum],[2.70 / 8],[0.87],
 [Second jet transverse momentum],[3.00 / 7],[0.88])
#small[The spectra compare independent generation with retention-weighted
control events after showering. #link(tables+"/jet_confirmation_bins.csv")[Individual bins].]

#section[Check all 6.72 million proposals]
The replay reproduced all 100,000 events and their MINT audits. At the
fourfold bound the integrated fractions are $10.158±0.033$% projected
and $10.201±0.032$% direct. Restoring the weight lost above the bound
gives $10.227±0.040$% and $10.321±0.046$%. The direct count exceeds the
conditional expectation at accepted points by $1.07 sigma$.
#small[The errors condition on the trained grids and stream mixture.
In the #link(tables+"/jet_confirmation_proposals.csv")[replay], bound 1
denotes the actual fourfold bound. Neither earlier discrepancy recurs.]

#note[In the #link(tables+"/jet_confirmation_composition.csv")[direct run],
1,981 negative H events have no real term and 1,036 negative S events
depend on the failed jet cut. Together they represent 58.7% of the
5,142 negatives. With the separate virtual stream and no spreading, the
#link(<jetcuts>)[smaller symmetric sample] gave 46.0%.]

#pagebreak()
#title[Cancel S weights at fixed shower input] <copies>
#sub[An alternative to changing the matching prescription]

Averaging a contribution while leaving the Born momenta fixed sounds harmless.
But the weights also decide which fold and sector supply the shower start and
which resonance to record. Simply averaging the weights can change those
probabilities. `MCSFoldCopies` keeps the original probabilities for each
copy of the radiation integral, including the correlations with its weight.

#section[What is held fixed]
Split the original base interval of the energy grid into $K$ equal strata.
Keep every fold partner of that interval. Share the Born configuration,
colour flow and the random input for each corresponding sector and fold
across the $K$ copies. Different sectors retain their separate scale draws.
The code checks equality of the projected Born and of the scales it combines.

For copy $c$, let $U_(c f)$ be the signed weight for flavour $f$, including
the Jacobian and $1/K$. Compute the original probabilities $p_(c j)$ for
the scale slot $j$ (fold and sector) and $g_(c a)$ for the resonance label $a$.
Use the original fallback for folds with no radiation. Sample the joint state
with probability proportional to $abs(A)$ and write its sign, where
$ A_(f j a) = sum_c U_(c f) p_(c j) g_(c a), quad
 sum_f abs(sum_c U_(c f)) <= sum_(f j a) abs(A_(f j a)) <= sum_(c f) abs(U_(c f)). $
Integrating the strata recovers each original grid cell with its original
weight. Linearity therefore preserves the signed prediction for every function
of the shared labels in expectation. The left bound discards label differences
and is generally unattainable. H events stay separate.

#section[Does the exact cancellation help?]
#table(columns:(1.23fr,.51fr,1.26fr,1.46fr,1.18fr,.94fr),align:(left,right,right,right,right,right),
 [*Process*],[*$K$*],[*Paired drop*],[*Generated $f_-$*],[*Negative S*],[*ms / eff.*],
 [DY],[2],[0.431 ± 0.006],[1.388 → 1.026%],[304 → 80],[4.0 → 6.1],
 [DY],[4],[0.543 ± 0.005],[1.388 → 0.824%],[304 → 18],[4.0 → 12.7],
 [Higgs],[2],[0.011 ± 0.001],[0.114 → 0.096%],[18 → 6],[6.0 → 5.9],
 [Top pair],[2],[0.012 ± 0.001],[7.928 → 8.292%],[213 → 238],[37.9 → 55.4],
 [DY + jet],[2],[0.447 ± 0.006],[13.40 → 12.27%],[560 → 439],[293 → 505])
#small[Paired drops in percentage points, conditional on the integration
and observed channel and stream counts. Direct columns compare independent
runs, include the virtual residual in S and report generation CPU per effective
event. The H count alone fluctuated from 3,751 to 3,908 in top pairs.]

Ordinary DY folding with four or eight energy folds gave 0.966% and 0.842%.
Only the joint construction above targets the original two-fold scale law.
Across the four processes, 48 signed histogram checks have a largest bin pull
of 2.81. DY + jet has 10,000 events per run. The counts fluctuate more than
the paired estimate. In this case MINT rejected three points for invalid
kinematics in training and integration for the control, five for $K=2$, and
none in generation. Bounds were exceeded 142 and 90 times at generation.
This limits the precision of the comparison.

The cost of keeping the labels is visible in the jet sample. The same
proposals give 13.133% before and 12.686% after averaging. Discarding
the scale and resonance distinctions would give 12.361% but would not
in general reproduce the signed shower distribution.

#note[Set `#MCSFoldCopies` in `FKS_params.dat` to 1 (off), 2 or 4. Use mode 0,
`FKSExplicitSum`, combined flavours, sampled outer flow and full nominal pp QCD Δ.
The product with the energy fold count must divide 8. Reintegrate after changes.
The identity precedes whole-point rejections and MINT clipping.]

#pagebreak()
#title[Separate sampling loss from physics] <sampling>
#sub[Why a generator can report a different fraction even at fixed matching]

At one scalar MINT proposal let $F=sum_j abs(w_j)$ and $U$ be its learned
bound. The point passes with probability $min(1,F/U)$. Given a hit, the
probability of a negative sign is $p=sum_(w_j<0) abs(w_j)/F$. These two
random decisions have different effects. Underestimating $U$ can suppress a
physical region. Picking one row adds statistical noise even for a perfect bound.

#section[Repeat the top sign test]
The 200,000-event tests with the loop in S used different integrations.
A passive replay reproduced every channel event and every hit ratio.
Averaging the possible row choices over *all* 1,154,790 proposals, including
rejections, predicts $5.912 ± 0.006%$ negative after transfer from mode 1
and $5.918 ± 0.006%$ directly in mode 2. Removing the estimated clipping in
each changes the result by less than 0.001 percentage point.

On accepted points alone, $sum p/N=5.911%$ for the direct run.
The sign count gave 5.756%, a $-3.00 sigma$ fluctuation using the conditional
error $sqrt(sum p(1-p))/N$. Repeating generation three times with fresh
seeds and identical grids gave 35,495 negatives among 600,000 events.
The observed $5.916%$ agrees with $5.912±0.030%$ from the row choices
($0.12 sigma$). The initial discrepancy did not persist.

#section[Look for bias where the real jet cut fails]
For a proposed change $U -> b U$, a row of magnitude $abs(w_j)$ contributes
$abs(w_j)/U times min(1,b U/F)$ to the relative mass estimate.
Take ratios to the estimated total mass inside each channel and stream. Hold
the mixture fixed at the observed hit counts. The limit $b -> infinity$ estimates
the unclipped result, conditional on that mixture and the fitted grids.
For mode 1 multiply row contributions by their retained fraction to predict Δr.

#table(columns:(1.16fr,1.02fr,1.02fr,1.02fr,1.42fr),align:(left,right,right,right,right),
 [*DY + jet*],[*1×*],[*8×*],[*Unclipped*],[*Loss (pp)*],
 [Folded Δ],[13.402%],[13.694%],[13.756%],[0.355 ± 0.131],
 [Symmetric Δr],[11.942%],[12.331%],[12.389%],[0.446 ± 0.146])
#small[Estimated sign fractions on the same proposals. The last column is
unclipped minus nominal in percentage points. Errors use blocks ending in a
hit, retaining covariance across bounds. Strata with one hit contribute no
internal error. Rare unsampled tails can still be missed.]

#section[Raise both bounds and regenerate]
A second, independently seeded test used $8 U$ with the original grids.
Replaying at $U$ first reproduced all events and hit ratios. On the new
proposals, compare the two bounds by changing the hit probability alone.

#table(columns:(1.34fr,1.03fr,1.3fr,1.2fr,1.35fr),align:(left,right,right,right,right),
 [*Jet sample*],[*Written*],[*At 8×*],[*8× minus 1×*],[*Pivotal S part*],
 [Folded Δ],[13.81%],[13.607 ± 0.062%],[0.299 ± 0.036],[0.313 ± 0.036],
 [Symmetric Δr],[12.85%],[12.328 ± 0.061%],[0.249 ± 0.032],[0.256 ± 0.026],
 [Δ, 20 GeV cut],[14.27%],[14.039 ± 0.065%],[0.353 ± 0.039],[0.284 ± 0.033])
#small[Each new file has 10,000 events. “At 8×” averages over hits and row
choices. Last two columns in percentage points. The same cut-sensitive S
terms account for most of the restored negative fraction. Other terms can
offset part of their contribution. The three runs required 4.03 million
attempts instead of 0.51 million. Even at 8×, 50 proposals exceeded the bound.]

#note[Set `#MCOrdinaryEnvelopeFactor` to a finite value of at least 1 in
`FKS_params.dat`. It scales the product bound in step 2, including Born-only
generation. `#MCVirtualEnvelopeFactor` is separate. Both default to 1 and
leave the grids, mixture and nominal normalization fixed. A larger bound
costs more trials. Neither the number of violations nor a smaller negative
fraction alone establishes that the resulting sample is unbiased.]

#pagebreak()
#title[Recoil and numerical losses] <historical>
#section[Shower recoil changes the trial]
A backend-only check paired 50,000 seeds per Born state with global or local
FSR recoil. At $Q=100$ GeV the probability of exceeding 30 GeV changed by
−1.92 ± 0.15 percentage points for $q g$ jets, −0.34 ± 0.20 for top pairs and
zero for a lepton pair. Production recoil, counterterms and output settings
were fixed. Changing recoil *after* writing an LHE event cannot change its sign.

#section[Historical control at fixed KL sum and folding]
#fig("folded_profiles.svg")
#small[Two independent mode-1 samples of 50,000 events per process, one per
profile, with 12 showers per event. Raw and linear transfers both predate
the guard. The vertical ranges differ. At 100–150 GeV top recoil the shift
fell from −3.19 ± 0.12% to −0.44 ± 0.05%.]
#section[Isolate an unrelated loss in the high-mass tail]
MINT accepts a proposal with probability $min(1,F/U)$ for absolute integrand
$F$ and envelope $U$. Overshoots therefore underrepresent regions with $F>U$.
`MG7_MINT_AUDIT=1` at `vector_size=1` records the ratio before the hit test. A diagnostic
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
of 52–54 times as many virtual proposals. Use a finite value ≥1. The default 1 leaves the bound unchanged.
`MCVirtualInS` removes this stream. Other channels still require checks.]

#pagebreak()
#title[What the undamped tests teach us] <undamped>
#sub[Historical stress tests. Both damping and the heavy-flavour guard were off.]
#fig("recoil.svg")
#small[Top panels use independent signed estimates per bin. Below, green shows
the paired transfer divided by the Δ bin. Orange adds the S ceiling. The
last bin includes overflow. These initial tests used no KL sum or folding.]
#fig("secondary.svg")
#small[Same events and prescription. The lepton angle uses the Collins–Soper
frame. The last panel includes a separate bin for no second jet.]

#section[Turn each term off separately]
Use $(r,eta)=(1,0)$ for cancellation alone, $(0,1)$ for the ceiling alone,
and $(1,1)$ for both. A mode-1 sample at $(1,1)$ predicts all three.
For original and capped measurements $A$ and $A_c$ and recorded fraction
$u=$ `keep`, the change per signed event is
$r(u-1) A + eta u(A_c-A)$. Include fully cancelled histories. At
100–150 GeV top recoil the transfer gave −3.2% and adding the ceiling
gave −5.1%. The ceiling alone cannot lower the pre-shower negative fraction.

The two effects added within $5 times 10^(-14)$ pb across 126 bins.
Over 1.52 million hard events and 1.77 million showers, signs were preserved.
Among 42 transfer or ceiling tests and 15 controls, the smallest nominal
$p$-value was 0.024 (DY recoil, $chi^2=22.05$ in 11 bins). The largest pull
was 3.08. Twelve retried rows were declined. MINT logged 4,721 overshoots
in 4.34 million proposals. These first files lack excess magnitudes.

#pagebreak()
#title[Follow up the outlying bins] <outliers>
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
All 1,980 direct bin estimates in those runs were positive. We checked
51 histograms against paired predictions. Several tests share events.
With Born spreading the DY rapidity test gave $chi^2 = 28.93$ for eight bins
at 50k per side and 4.13 at 150k. In the larger sample the Collins–Soper
polar angle gave 22.65 for eight bins with a 3.43σ excursion. MINT recorded
11,199 envelope overshoots in 9,946,411 calls. These are a numerical effect separate from the prescription.

#note[*Reproducibility.* The #link(validation + "/README.md")[validation instructions]
give the case definitions, seeds, API tests, scripts and plotting commands.
The tables include all signed bins, transfer predictions and covariance checks.
The 5.64 million historical repeats in this study used the #link("https://hpc-unibe-ch.github.io/costs/freetier/")[UBELIX gratis account].
They do not increase the number of independent hard events.]

#pagebreak()
#title[Where to look for larger gains] <future>
#section[Average a finite term without dropping it]
A #link(validation+"/remnant/README.md")[passive replay] integrated only the
finite collinear remnant of the flavour-changing initial-state sectors in DY,
including the factorization log. At fixed Born, randomized averages over $xi$
alone or over all three radiation variables gave similar answers.
#table(columns:(1.88fr,1.18fr,1.17fr,1.32fr),align:(left,right,right,right),
 [*Before Δr*],[*All negative*],[*Ordinary S−*],[*Signed change*],
 [Native],[1.337 ± 0.013%],[0.539%],[—],
 [Average over radiation],[0.810 ± 0.006%],[0.003%],[+0.06 ± 0.11%],
 [Average over $xi$],[0.810 ± 0.006%],[0.003%],[+0.07 ± 0.11%],
 [Omit remnant],[0.771 ± 0.006%],[0.002%],[+5.02 ± 0.12%])
#small[Signed change relative to the native signed rate. The total negative
fraction uses each variant’s absolute integral. S− uses the native absolute
integral throughout. The 103,522 ordinary proposals
include rejections. The separate virtual contribution uses the step-1 integral.
Errors condition on those grids. All 50,000 original events replayed unchanged.]

Removing the term fails the rate test. Averaging it changes how MG7 selects
the S scale. The median absolute change in the mean starting scale per S event
is 8.6%. This is an estimate before Δr, unweighting and showering. Conditional
S copies offer a demonstrated way to preserve the scale correlations.

#section[Can the shower cancel the dominant H deficit?]
Consider a bounded first-emission veto on S events, with resumed evolution
below the vetoed scale. Let $K_b$ be the Born-weighted native first-order
density of history $b$, including the mapping Jacobian. For a positive
amount $L_b<=K_b$, veto with probability $L_b/K_b$, add $L_b$ to the
corresponding H weight and subtract it on the *same projected Born*.
To first order the unitary veto changes a measurement by
$-integral L_b(A_R-A_(B_b))$, cancelling the hard-weight change.

This requires the *actual* first-order shower density and map, including
beam flavour choices, colours, competition, start support and hidden
randomness. The existing mark cannot supply them. Enforce suppression
of the veto in every singular limit, or demonstrate preservation of the
relevant logarithms. A finite wide-angle correction may change a leading
single log. Measure new S negatives, dead zones, massive recoil and the
vetoed Sudakov before quoting a gain. No such correction runs in MG7 here.
See #link("https://arxiv.org/abs/2111.03553")[Nason and Salam] on combining
additive and multiplicative matching and #link("https://arxiv.org/abs/2502.08052")[ARCANE]
on redistribution over hidden variables.

#section[Why simply cancelling harder is risky]
#table(columns:(1.85fr,.85fr,1.1fr,1fr,1.35fr),align:(left,right,right,right,right),
 [*Same top events*],[*$f_-$*],[*0–5 GeV*],[*No jet*],[*100–150 GeV*],
 [Linear],[6.99%],[−0.83%],[−0.91%],[−0.44%],
 [Symmetric],[6.43%],[−1.18%],[−1.27%],[−0.81%],
 [$x^2/(x^2+0.25^2)$],[6.17%],[−1.48%],[−1.67%],[−0.87%],
 [$sqrt(x)$],[5.99%],[−1.30%],[−1.30%],[−1.21%],
 [No damping],[3.50%],[−1.90%],[−1.41%],[−3.24%])
#small[Paired predictions. Last three are exploratory. Square-root damping
weakens power suppression. A weight $k/t$ on marked trials can also lose
the hard-scale suppression when $t$ is near $k$. Both deserve caution.]

#pagebreak()
#title[Use the soft-angle information] <angular>
#sub[A second way to reduce top H negatives, independent of the Δr trial]

#section[How much oversubtraction is accessible?]
In each map of a stable top pair plus a gluon, let $rho$ be the soft angular
pattern of colour-connected dipoles divided by the native kernel sum
(#link(<softcurrents>)[soft-current test]). Use that map’s projected Born
and emission direction on both sides. Multiply only the corresponding
type-12 S and type-13 H lines by the same factor $F_b$. Keep Δ and the
near-limit replacements unchanged. The two terms are integrated on
different histories. Check the signed balance after integration.

#table(columns:(1.28fr,1.05fr,1.04fr,1.17fr,1.18fr,1.05fr),align:(left,right,right,right,right,right),
 [*Factor*],[*H−*],[*S−*],[*All $f_-$*],[*ΔH*],[*ΔS*],
 [Native], [7.547], [0.034], [8.051 ± .023],[—],[—],
 [Clipped $rho$], [0.899], [0.061], [1.648 ± .020],[+8.041],[−8.053],
 [$c=0.025$], [3.615], [0.044], [4.481 ± .021],[+4.247],[−4.256],
 [$c=0.05$], [4.832], [0.040], [5.648 ± .022],[+2.992],[−2.998],
 [$c=0.10$], [6.142], [0.037], [6.841 ± .022],[+1.609],[−1.612],
 [$c=0.20$], [7.017], [0.035], [7.602 ± .023],[+0.640],[−0.641])
#small[All entries in percent. H− and ordinary S− are magnitudes. These and
the signed changes ΔH and ΔS use the native absolute integral. The separate
virtual residual contributes another 0.470% negative throughout. Each $f_-$
uses its own absolute integral. We replayed all 142,440 proposals for the
50,000 top events before Δr, with inverse bound weights and fixed grids.
#link(tables+"/angular_summary.csv")[Results and errors].]

#note[*The 1.65% result is only a diagnostic.* Setting $F_b=min(1,max(0,rho))$
changes the wide-angle real spectrum at first order unless the shower
also changes. Even perfect agreement of the inclusive rates would miss
that error. The other four rows include an extra power of the coupling.]

#section[Restrict the change to higher orders]
Let $M_B$ be the projected pair mass, $x=k_T/M_B$ with gluon transverse
momentum relative to the beam, and $C_1,C_2$ the incoming Casimirs.
For $0<x<1$ take
$ a = alpha_s(M_B) (C_1+C_2)/pi, quad
 F_b = 1 - (1-min(1,max(0,rho))) x^2/(x^2+c^2) (1-e^(-a ln^2(1/x))). $
Use $F_b=1$ otherwise and for quark emission. Here $alpha_s$ runs at one
loop with five flavours from 0.118 at the Z mass. The incoming radiator
is a profile choice even for a top emitter.

For fixed $c>0$, $1-F_b <= a ln^2(1/x) min(1,x^2/c^2)$. This is integrable
against $d x/x$ times any fixed power of $ln x$. The counterterm already
costs one power of $alpha_s$. With unchanged conditional shower inputs
the difference therefore starts two powers beyond Born. The power
suppression protects the unresolved limits of this single-scale,
massive-pair test. It would need rechecking with a massless final jet.

The coefficient can still be large. At $M_B=500$ GeV in gluon fusion,
$a ln^2(1/0.05) approx 1.6$. The exponential then removes little of the
angular correction. We must measure the radiation spectra as well as the
event counts.
#fig("angular_profile.svg")
#small[Left, the factor multiplying $1-min(1,max(0,rho))$ in gluon fusion
at 500 GeV. Right, at fixed proposals and $c=0.05$, multiply only $a$ by
$lambda$. The H change divided by $lambda$ approaches a constant. This
isolates the extra power in the profile.]

#pagebreak()
#title[Compute the angular factor locally] <localangle>
#sub[A check of the formula used in the independent unweighted runs]

The numerical test above evaluates the native shower kernels again with a
very soft gluon. Doing that at every unweighting attempt is expensive.
For stable top pairs we can instead compute the soft limit from the Born
momenta and colour flows already available to the map. No shower call
or inverse map enters this factor.

#section[Beam and heavy-quark terms]
In the projected Born centre-of-mass frame let $bold(v)_i=bold(p)_i/E_i$,
$beta_i=abs(bold(v)_i)$ and $u_i=1-bold(v)_i dot hat(bold(n))$ for gluon
direction $hat(bold(n))$. Remove the common factor $g_s^2 B/omega^2$,
where $B$ is the Born squared matrix element and $omega$ the gluon energy.
In this limit the native Pythia 8 counterterms in MG7 sum to
$ K = sum_(i=1,2) (2 C_i)/u_i
    + sum_(i=3,4) (C_F beta_i (1+z_i^2))/u_i,
 quad z_i=1-(1-beta_i^2)/(2 u_i). $
The massive splitting variable need not tend to one. The second sum uses
global recoil against a partner of the same mass.

#section[Colour-connected alternative]
For the end $i$ of a leading-colour connection $i j$ define
$ W_(i j,i) =
 (2(1-bold(v)_i dot bold(v)_j))/(u_i(u_i+u_j))
 - (1-beta_i^2)/u_i^2 . $
Sum $C_i^"end" W_(i j,i)+C_j^"end" W_(i j,j)$ over all colour lines, using
$C_i^"end"=C_A/2$ per gluon end and $C_F$ for a quark. Average this sum
with MG7’s leading Born flow probabilities to get $E_"conn"$. We use
$rho=E_"conn"/K$ even when the underlying counterterm uses a sampled
colour flow. It is an angular model averaged over flows. For a colourless
Born final state with two incoming coloured legs the ratio is one.

#section[Two independent implementations]
#table(columns:(2.6fr,1fr,1.18fr),align:(left,right,right),
 [*Comparison on gluon calls*],[*Calls*],[*Max. difference*],
 [Top $rho$ against numerical soft kernel],[7,109,652],[$1.89 times 10^(-5)$],
 [Top $F_b$ at $c=0.05$ against numerical],[7,109,652],[$9.27 times 10^(-6)$],
 [Top $F_b$ from same $rho$, Python vs Fortran],[7,109,796],[$2.23 times 10^(-16)$],
 [DY $rho$ against unity],[1,279,464],[$5.56 times 10^(-16)$])
#small[Upper bounds on absolute differences. The numerical soft probe uses
$omega=10^(-3) "GeV" times max(1,M_B/(1000 "GeV"))$. Its difference from
the analytic limit decreases with the probe energy. A passive run with
each observer reproduced the native events.]

#note[At 144 points near pair threshold the numerical probe had no kernel.
It used unity there. The analytic expression still applied. Weighting the
difference by the absolute MC contributions bounds the effect below
$3.6 times 10^(-7)$ of the ordinary absolute integral in every job.
See #link(tables+"/angular_comparison.csv")[the comparison] and
#link(validation+"/soft_response/README.md")[reproduction instructions].]

#pagebreak()
#title[Unweight the modified top samples] <pilot>
#sub[Independent runs in private exports, 200,000 events in each file]

The angular change is a #link(validation+"/soft_response/README.md")[validation experiment].
The reference already includes the virtual in S, sums loop helicities and
groups equivalent H rows. It uses KL summation and $(2,2,1)$ radiation
folding, with Born spreading off. We keep the step-0 integrand unchanged
and use the modified weights in steps 1 and 2. Each run has its own seed,
integration and output shower.

#section[First change the angular pattern alone]
#table(columns:(1.5fr,.84fr,.82fr,1.15fr,1.56fr,1.15fr),align:(left,right,right,right,right,right),
 [*Choice*],[*H−*],[*S−*],[*All $f_-$*],[*Signed (pb)*],[*Predict Δr*],
 [Reference],[15,116],[70],[7.593%],[675.4 ± 1.2],[5.948%],
 [$c=0.10$],[12,493],[69],[6.281%],[674.4 ± 1.2],[4.914%],
 [$c=0.05$],[9,987],[84],[5.036%],[676.7 ± 1.3],[3.922%],
 [$c=0.025$],[7,515],[106],[3.811%],[675.8 ± 1.2],[2.980%],
 [Reselect, 0.05],[9,926],[97],[5.012%],[678.0 ± 1.2],[3.906%])
#small[Counts and fractions from written unweighted events. Signed cross sections
from step 1. Mode 1 runs live auxiliary trials and records the retained fraction
but never applies the transfer to the weights. The last column uses that
fraction to predict a separate run with symmetric Δr.]

*What stays fixed?* When choosing the S scale and resonance parent, divide the
modified type-12 terms by their own $F_b>0$ to recover their native values.
This retains the conditional probabilities of the mode-1 control at that point. The S
versus H probability and the flavour selection respond to the new weights.
A different sample of S points can still have a different distribution of
starting scales.

The last row instead uses the modified weights for these choices. At
$c=0.05$ the two negative fractions differ by $0.024±0.069$ percentage
points. The median S starting scales are both 114.6 GeV. The recoil
comparison gives $chi^2=5.8$ in 11 bins. Pair rapidity shows more variation,
$chi^2=14.9$ in six bins and one $2.87 sigma$ difference.

#section[Now apply the transfer in generation]
#table(columns:(1.08fr,.8fr,.72fr,1.47fr,1.47fr,.76fr),align:(left,right,right,right,right,right),
 [*Choice*],[*H−*],[*S−*],[*Predicted*],[*Generated*],[*Pull*],
 [Reference],[11,436],[76],[5.948 ± .049%],[5.756 ± .052%],[−2.67],
 [$c=0.05$],[7,902],[100],[3.922 ± .040%],[4.001 ± .044%],[+1.33],
 [$c=0.025$],[6,171],[97],[2.980 ± .035%],[3.134 ± .039%],[+2.93])
#small[The paired control and direct mode-2 samples are independent. Pulls
compare the direct fraction to the prediction, with both errors. The virtual
residual is inside S in every row. #link(tables+"/pilot_transfer_fractions.csv")[Transfer tests].]

#note[The stronger angular change roughly halves the negative H count before
Δr. The extra negative S events are few. In both direct combinations H
events still account for more than 98% of the negatives. The opposite pulls at the reference and
at $c=0.025$ call for a comparison with more statistics. ]

#pagebreak()
#title[Compare ten predictions on the same events] <bounded>
#sub[A positive sampling density bounds every weight used in the comparison]

A direct reweighting by $W_c/W_0$ is unreliable near zeros of $W_0$. Instead,
for each grouped hard row $j$, sample with
$ D_j = max_(c) abs(W_(c j)), quad u_(c j) = W_(c j)/D_j . $
The maximum includes the unmodified weight. Zero-density rows contribute
nothing. Δr can only shrink the magnitude, so $abs(u)<=1$ holds before and
after applying it. Keep the original S scale and parent probabilities and
share the same trial and output shower. Multiply the signed scores by
$integral sum_j D_j = 799.01 ± 1.06$ pb. *The 400,000 positive events alone
are not a prediction.* Every sign fraction below uses $(sum max(0,-u))/(sum abs(u))$.

#table(columns:(1fr,1.43fr,1.4fr,1fr,1.5fr),align:(left,right,right,right,right),
 [*Angular*],[*$f_-$ alone*],[*With Δr*],[*Save both*],[*Δ rate, both (pb)*],
 [Off],[7.539 ± .042%],[5.919 ± .035%],[7.22%],[+0.064 ± .122],
 [$c=0.20$],[7.084 ± .040%],[5.549 ± .033%],[8.75%],[−0.026 ± .136],
 [$c=0.10$],[6.309 ± .036%],[4.932 ± .030%],[11.23%],[−0.108 ± .166],
 [$c=0.05$],[5.089 ± .030%],[3.979 ± .025%],[14.87%],[−0.157 ± .212],
 [$c=0.025$],[3.892 ± .024%],[3.050 ± .020%],[18.21%],[−0.160 ± .256])
#small[The last two columns include the symmetric transfer and use the top
reference in the first row, first numerical column. Savings assume new,
unweighted generation for each choice. They do not describe the efficiency
of the shared weighted sample. #link(tables+"/pilot_paired_rates.csv")[Full rate balance].]

#section[What changes in the radiation spectrum?]
#fig("angular_trade.svg")
#small[Signed changes relative to the same reference. Errors use the
covariance of the two weights on each event. The output shower is unchanged.
#link(tables+"/pilot_paired_bins.csv")[All bins including mass, rapidity and jet vetoes].]

#note[At $c=0.025$ with Δr, the 0–5 GeV recoil bin falls by
$3.63 ± 0.10$%, the 40–60 GeV bin rises by $1.72 ± 0.12$%, and the rate
above 150 GeV falls by $0.78 ± 0.06$%. The zero-jet rate falls by
$3.87 ± 0.05$%, compared with $0.45 ± 0.05$% for a 30 GeV jet veto.
These are paired changes. A small integrated difference can conceal
visible changes of shape.]

*Smaller does not mean covered by a scale band.* In the independent
#link(<starts>)[matching-scale runs], half and twice the nominal start
shift the first recoil bin by $+26.9 ± 2.2$% and $-11.1 ± 1.7$%.
In the 40–60 GeV bin both shifts are negative, $-5.56 ± 0.84$%
and $-8.22 ± 0.88$%. The angular change is smaller there but goes
in the other direction. Varying the overall starting scale and
changing the angular pattern test different terms beyond NLO.

#pagebreak()
#title[Check both sides of the angular change] <angcheck>
#sub[Follow one history through the two mappings and compare with independent runs]

#section[Do S and H see the same multiplier?]
A forward S contribution and its partner in the H sum must use the same
function of the real point and the matching history. Otherwise a change
to one need not cancel the other. We recorded both calls and separately
rebuilt the projected Born and its flow probabilities from the real
momenta in a #link(validation+"/soft_response/crossing/README.md")[1,900-event replay]
of the $c=0.05$ run. It covers both beams, both heavy emitters, gluon
fusion and both orderings of the quark channel.

#table(columns:(2.7fr,.92fr,1.12fr),align:(left,right,right),
 [*Comparison*],[*Calls or pairs*],[*Max. $abs(Delta F)$*],
 [S against independent reconstruction],[47,550],[$2.65 times 10^(-14)$],
 [H against reconstruction, all histories],[191,847],[$5.72 times 10^(-14)$],
 [S against its own H history],[47,535],[$1.78 times 10^(-13)$],
 [Quark emission against one],[82,583],[0])

*Why are some calls missing?* Fifteen S calls had no H partner and fourteen
H calls had no S partner. All #link(tables+"/crossing_support.csv")[29 cases]
are final-state radiation in gluon fusion. The two contexts sampled
different Born colour flows. Changing the colour partner changed the dipole
mass limit, leaving the branching scale between the two limits. Among
61,851 pairs with equal flows there were no such disagreements, even
though the random start scales differed.

The factor is independent of these draws. It preserves a cancellation that
holds at fixed real point and history after averaging over them. This test
does not establish equality of the native integration measures or turn
an integrated cancellation into a local one.

#section[Does the bounded proposal predict unweighted generation?]
#table(columns:(1.75fr,1.2fr,1.33fr,.8fr),align:(left,right,right,right),
 [*Settings*],[*400k estimate*],[*200k direct*],[*Pull*],
 [Reference],[7.539%],[7.593%],[+0.75],
 [Δr alone],[5.919%],[5.756%],[$-2.60$],
 [$c=0.10$],[6.309%],[6.281%],[$-0.43$],
 [$c=0.05$],[5.089%],[5.036%],[$-0.93$],
 [$c=0.025$],[3.892%],[3.811%],[$-1.66$],
 [$c=0.05$ with Δr],[3.979%],[4.001%],[+0.45],
 [$c=0.025$ with Δr],[3.050%],[3.134%],[+1.91])
#small[Negative fractions. Each direct run has its own grid and seed. The
estimates share a common proposal and are correlated. Pulls divide direct
minus estimated by their combined standard error.]

The largest #link(tables+"/pilot_closure_rates.csv")[rate discrepancy]
is for Δr alone. The estimated bound corrections are below 0.002 percentage
points. Among the 35 #link(tables+"/pilot_closure_checks.csv")[signed
distribution tests], the largest tension is top recoil at $c=0.05$ with
Δr ($chi^2=22.6$ for 11 degrees of freedom, local $p=0.020$). We keep
these fluctuations visible. Changing the scale selection rule in a
separate $c=0.05$ control gives 5.012% negative events.

#pagebreak()
#title[What remains in the top samples?] <topresidual>
#sub[An event-by-event replay of 800,000 unweighted events in four independent runs]

The 200,000-event comparison at $c=0.025$ showed a difference of
$2.93 sigma$ between the projected and written fractions. A passive replay
reproduced every event in both runs, and in both runs at $c=0.05$.
This lets us separate the integration, the choice of event row
and the contributions to its sign.

#section[Before selecting one row per accepted point]
#table(columns:(1.12fr,1.38fr,1.38fr,1.09fr,.78fr),align:(left,right,right,right,right),
 [*With Δr*],[*From control*],[*Direct trials*],[*Written*],[*Row pull*],
 [$c=0.05$],[3.956 ± .005%],[3.955 ± .005%],[4.001%],[+0.96],
 [$c=0.025$],[3.020 ± .004%],[3.025 ± .004%],[3.134%],[+2.68])
#small[The first two columns integrate over all proposed rows with
the actual MINT acceptance. Errors are conditional on grids and channel
mixture. The pull uses only the next source of noise, the random choice
of one row at each accepted point. #link(tables+"/pilot_proposals.csv")[Audit].]

The projected and direct integrands agree within their statistical errors.
Ignoring the upper-bound clipping changes either prediction by less than
0.001 percentage points. At $c=0.025$ the written fraction exceeds the conditional mean for
accepted points by $2.68 sigma$. This locates the excess in row selection.
The #link(<rowdraws>)[independent repeat and sign check] test its reproducibility.

#section[After writing the events]
#table(columns:(2.9fr,.92fr,.92fr),align:(left,right,right),
 [*Negative event class*],[*$c=0.05$*],[*$c=0.025$*],
 [*H, positive real term outweighed*],[*7,902*],[*6,171*],
 [#h(10pt) Only incoming histories suffice],[6,462],[4,524],
 [#h(10pt) Only outgoing histories suffice],[22],[31],
 [#h(10pt) Either group alone suffices],[169],[103],
 [#h(10pt) Need both groups],[1,249],[1,513],
 [*S, with loop inside S*],[*100*],[*97*],
 [#h(10pt) Nonpositive Born-like subtotal],[2],[2],
 [#h(10pt) Only changed incoming flavours suffice],[19],[17],
 [#h(10pt) Only unchanged incoming flavours suffice],[39],[39],
 [#h(10pt) Either group alone suffices],[4],[3],
 [#h(10pt) Need both groups],[36],[36])
#small[Each indented set partitions the bold total. The H test compares
each group of signed subtraction and replacement terms with the full
real contribution. The S test compares radiation terms with the subtotal
of types 2, 3 and 15. The assignment to histories is conventional.]

#note[At $c=0.025$, 5,894 of 6,171 negative H events emit a gluon.
Removing the relative Δ factors in the recorded terms leaves 6,164
negative. Among the 97 negative S events, 96 have both positive and
negative folds. Further smoothing of S by itself has little leverage here.]

#pagebreak()
#title[Remove the extra power as a control] <angweak>
#sub[Seven more fixed-coupling samples with the hard angular change switched on]

A small negative fraction says little about perturbative accuracy. A
useful test should also fail when we deliberately introduce a first-order
mismatch. Generate 100,000 stable top events at each of
$lambda=1,1/4,1/16,1/32,1/64,1/128,1/256$ with the
#link(<bounded>)[common positive proposal]. Keep the PDFs fixed, use
$Delta^lambda$, and set the hard, mark, output shower and angular radiator
couplings to $0.118 lambda$. For the control replace the radiator
$1-exp(-a ln^2 x)$ by one. Keep the resolution factor and the angular ratio.

#fig("angular_order.svg")
#small[Signed changes divided by the native signed total, before Δr.
Each point uses the same events for both changes. Lines show fits over the
shaded region with $p=2$ for the full factor and $p=1$ for the control.]

#section[Does the test separate the powers?]
Fit $lambda^p (A + B lambda)$ at the five weakest couplings. The
#link(validation+"/soft_response/weak_criteria.md")[predefined tests] use
$c=0.05$. The signed H rate sums H rows inclusively. The recoil rate uses
both event classes after showering.
#table(columns:(2.15fr,.47fr,1.36fr,.81fr,.94fr),align:(left,right,right,right,right),
 [*Rate and prescription*],[*$p$*],[*$A$*],[*$chi^2$*],[*Other $p$*],
 [H, full],[2],[.267 ± .010],[3.69],[4.21],
 [H, no radiator],[1],[.162 ± .007],[3.80],[207],
 [Recoil ≥ 30 GeV, full],[2],[.115 ± .007],[3.41],[2.85],
 [Recoil ≥ 30 GeV, no radiator],[1],[.097 ± .006],[2.89],[102])
#small[Each fit has three degrees of freedom. Last column gives $chi^2$ after
swapping 1 and 2. Clipping shifts are below 0.017 of the statistical error
for the full prescription in the two primary tests.]

The control excludes the quadratic model. For the full factor both fits
are acceptable because the linear model can use a small leading term and a
large quadratic term. The paired ratio is more discriminating. Divide the
full change by the control change and by $lambda$. Its intercept is
$1.650±0.026$ for H and $1.192±0.025$ for recoil. Omitting either endpoint
moves the recoil intercept by at most 0.007. The control denominator is
at least $6.6 sigma$ from zero there.

For the stronger $c=0.025$ change, the quadratic coefficients rise to
$0.473±0.016$ for H and $0.150±0.009$ for recoil. For recoil the
two powers give $chi^2=3.29$ and 3.38, again indistinguishable.

#note[This supports one extra power at fixed resolution. The unshowered
signed total for the full factor at $c=0.05$ stays within $1.97 sigma$ of
zero change. In the separate Δr-only control, a single trial misses rare
H contributions at weak coupling. We test these again with
#link(<repeatmarks>)[additional independent trials].]

#pagebreak()
#title[Recover rare H contributions at weak coupling] <repeatmarks>
#sub[Why the first five-point check failed and how to test it on the same events]

For the Δr-only control in this angular scan, the quadratic fit to the
resolved recoil change gave $chi^2=41.74$ for three degrees of freedom.
At the two weakest couplings *no H event above the cut had a nonzero
transfer*. Only negative changes on a few S events survived. An error
estimated from those rows cannot describe the missing positive tail.

#section[Repeat the mark while keeping the generated event]
The proposal chooses the event independently of the auxiliary trial.
Keep the selected row, all its partners, their starting scales and the
actual output shower fixed. Repeat the auxiliary shower 1,024 times for
each eligible H event and eight times for each eligible S event. For
each new mark, evaluate the original one-trial allocation. Average the
resulting signed changes. This estimates the same mean because the
measurement is linear in the retained weight at fixed hard event.

A separately seeded replay reproduced the original hard files, scores
and unweighting audits for all 500,000 events. It reconstructed the
single-trial increments to $2.3 times 10^(-16)$ before excluding that
trial. The two equal blocks of fresh trials give an internal estimate
of mark noise. None of the 8,716,160 fresh trials failed.

#section[Recoil above 30 GeV with Δr alone]
#table(columns:(.80fr,1.25fr,1.32fr,1.67fr,1.69fr),align:(left,right,right,right,right),
 [*$lambda$*],[*One, all / H*],[*More, all / H*],[*One trial*],[*Average*],
 [1/16],[794 / 46],[4,051 / 669],[.0461 ± .0086],[.0347 ± .0018],
 [1/32],[217 / 12],[1,479 / 324],[.0463 ± .0163],[.0369 ± .0025],
 [1/64],[47 / 6],[481 / 166],[.1168 ± .0512],[.0399 ± .0036],
 [1/128],[11 / 0],[185 / 94],[−.00080 ± .00040],[.0466 ± .0055],
 [1/256],[2 / 0],[59 / 35],[−.00006 ± .00004],[.0418 ± .0082])
#small[The counts are events with nonzero change. H is a subset of all.
The last columns divide the signed change by $lambda^2$ times the native
signed total. Errors use hard events as the statistical units. The two
estimates share the same hard points. #link(tables+"/repeat_response.csv")[Full table].]

The new fit $lambda^2(A+B lambda)$ gives $A=0.0425±0.0030$ and
$chi^2=1.27$ for three degrees of freedom. The leading jet above 30 GeV
gives $0.0421±0.0030$ and $chi^2=0.61$. The inclusive change at 1/128
moves from $-4.07$ to $+0.29$ standard errors. At 1/256 the uncertainty
from mark noise alone is still 46% of the full standard error.

#note[These are additional diagnostics after seeing a sparse sample.
A quadratic law is consistent with the data. The alternative linear
fit with an adjustable quadratic term also passes. Neither test proves
a logarithmic accuracy statement. The independent #link(<joint>)[eight-trial
generation study] and the #link(<angweak>)[deliberately first-order control]
answer different questions.]

#pagebreak()
#title[What happens after a shower veto?] <showergate>
#sub[The same veto probability gives different spectra for different continuations]

The angular change reduces the S counterterm and increases the H weight.
One might try to compensate the extra H radiation by reducing the chance of
a first S emission. This cannot change the number of negative hard events.
It tests whether their new distribution can stay closer to the reference.

#section[Compare two ways to decline the first gluon]
On the first competing QCD branch of an S event, reconstruct $F$ from
the incoming and outgoing Born legs and the trial momentum. Take
$p=1-F$ for gluons and $p=0$ for quarks, no branch or H events. Keep
the ordinary Pythia random stream separate from the decision.

*Continue below the rejected scale.* Repeat the test on the next competing
candidate, stopping at the first accepted branch. The usual emission veto
puts the event back but still counts the timelike proposal in Pythia 8.318.
With global recoil mode 2, the next FSR can therefore use local recoil.

*Retry once from the original start.* After declining the first branch,
run a fresh shower on the same hard event and accept its result
unconditionally. This uses the public parton-level retry. It has no
second angular decision. The two rules fill the low-recoil region differently.

#section[Force the first rejection to measure its consequences]
Use the 400,000 common events. For each observable $O$ combine the
ordinary path $O_0$ with the forced first rejection $O_1$ as
$(1-p) O_0+p O_1$. Subsequent draws follow the specified rule. A separate
random run of the ordinary veto chose exactly the predicted path for every
event at both $c$ values. With $p=0$, all compared measurements were unchanged.

#table(columns:(2.35fr,1.33fr,1.03fr,1.05fr),align:(left,right,right,right),
 [*After rejection at $c=0.05$*],[*Local / all FSR*],[*0–5 GeV*],[*100–150*],
 [No shower change],[—],[−3.07%],[−0.42%],
 [User veto, continue],[16,920 / 18,986],[+5.83%],[−4.53%],
 [Continue with counter adjustment],[11 / 30,733],[+5.44%],[−4.49%],
 [One fresh shower],[3 / 37,738],[+0.31%],[−0.64%])
#small[Top recoil changes relative to the native Δ sample, with the
angular change and Δr. Recoil counts are for forced paths. Rates
include the correct probability of taking those paths.
#link(tables+"/recoil_bins.csv")[Paired bins] and
#link(tables+"/recoil_counters.csv")[counters].]

#note[Restoring the internal rejection count largely restores global recoil,
yet the low-recoil excess persists. Evolving from a lower scale and the
size of the veto probability both matter. Changing counter 40 is a
version-specific diagnostic, absent from the single-retry prescription.]

#pagebreak()
#title[One fresh shower, at most once] <vetotest>
#sub[Use integrated signed rates to set the retry probability]

Let $G$ be the ordinary shower distribution conditional on a fixed S hard
event and $p(z)$ the first-branch probability above for shower path $z$.
Draw $z$ once. With probability $r p(z)$, discard it and keep a fresh draw
from $G$. The output distribution is
$ d G'(z) = (1 + r (E_G[p] - p(z))) space d G(z) . $
It is normalised separately for every input and nonnegative for
$0 <= r <= 1$. It leaves H events and LHE signs untouched. With two
independent draws a symmetric estimator of the change is
$ r/2 (p_1-p_2) (O_2-O_1). $
Use the hard event as the statistical unit for both showers.

#section[Set the rate before looking at any analysis bin]
Let $L_H$ be the signed H increase against native Δ, and $C$ the
integral of the new signed S weight times $p$. Set $r=L_H/C$ when
the ratio lies in $[0,1]$. Both rates here have units of pb.
#table(columns:(1.75fr,1fr,1fr,1.45fr,1fr),align:(left,right,right,right,right),
 [*Hard prescription*],[*$L_H$*],[*$C$*],[*$r$*],[*Retried*],
 [$c=0.05$],[23.95],[42.12],[.569 ± .004],[3.18%],
 [$c=0.05$ and Δr],[33.00],[41.44],[.796 ± .005],[4.50%],
 [$c=0.025$],[34.09],[61.75],[.552 ± .004],[4.65%],
 [$c=0.025$ and Δr],[40.62],[61.01],[.666 ± .004],[5.65%])
#small[Last column is an expected fraction of all unweighted events, including H.
With Δr the numerator includes Δr’s own H increase. A
#link(<retryshape>)[separate comparison] holds the transfer prescription fixed.]

#fig("restart_spectra.svg")
#small[Stable top pairs with $c=0.05$ and Δr. The retry uses both independent
showers symmetrically and includes the fitted rate uncertainty. The two
other series use the first shower as reference. 0j means no accepted jet.]

#note[The 0–5 GeV recoil shift changes from $-3.05±0.05$% to
$-0.37±0.07$% with the two-shower estimator. The zero-jet shift moves
from $-3.41±0.03$% to $-0.43±0.04$%. The 100–150 GeV bin moves from
$-0.47±0.07$% to $-0.59±0.08$%. Balancing the integral does not
guarantee a better prediction in every bin.]

#pagebreak()
#title[Validate the retry on real events] <vetoorder>
#sub[Compare a paired prediction with a new shower of the independently generated samples]

#section[Did the shower actually restart?]
Freeze the two integrated coefficients from the common proposal. Apply
them to the independent samples generated with the angular change and Δr.
There are 200,000 events per run. The selected trials cause exactly one
extra parton-level attempt on the same hard record. Every record produces
one output event with its original sign.

#table(columns:(1.85fr,1.12fr,1.12fr),align:(left,right,right),
 [*Check*],[*$c=0.05$*],[*$c=0.025$*],
 [First shower discarded],[9,153],[11,188],
 [Expected from probabilities],[9,014],[11,270],
 [Difference in standard errors],[+1.56],[−0.83],
 [Negative events before and after],[8,002],[6,268],
 [Top recoil $chi^2$ / rank],[8.20 / 11],[7.26 / 11],
 [Mass $chi^2$ / rank],[5.59 / 8],[10.26 / 8],
 [Leading jet $chi^2$ / rank],[5.55 / 8],[6.66 / 8])
#small[The histograms compare the signed rates with the paired estimate at
the same frozen coefficient. The fit uncertainty is common and cancels
from this residual. At $c=0.025$, pair rapidity gives $10.15\/6$ and the
second jet gives $11.37\/7$, with largest pulls of 2.51 and 2.80.
#link(tables+"/restart_checks.csv")[All checks].]

The cumulative rate is protected by keeping every hard event. The full
distribution is not fixed by that condition. As a separate check we
forced the first rejection when $p>0$ and compared the subsequent
shower with an independent draw at the same hard point. The lowest
local $p$-value was 0.048 for recoil among 24 correlated tests. With
the fresh start only 3 of 37,738 first accepted FSR branches after
a forced rejection used local recoil.

#section[Why can a retry be compatible with NLO?]
For fixed $c>0$ the angular decision has one explicit power of the
coupling. A gluon candidate requires another. The probability is
bounded and vanishes as the square of the soft resolution at fixed $c$.
In the single-hard-scale top test this makes the integrated change
finite and beyond NLO. Multiplying by a bounded retry coefficient
introduces no new singularity. This argument does not require the
two first-emission densities to agree exactly.

Fit the #link(<angweak>)[five weak points] for recoil above 30 GeV.
Keep the running-coupling pilot’s $c=0.05$ coefficients fixed and use the
#link(<repeatmarks>)[additional marks]. With Δr the coefficients of
$lambda^2$ are $+0.157±0.010$ from hard weights, $-0.102±0.002$ from
the retry and $+0.055±0.010$ in the direct fit of their sum
($chi^2=1.35$ for three degrees of freedom). The original single mark
gave $+0.019±0.012$ for that sum and missed rare H contributions.
Before Δr both estimates give $+0.042±0.007$.

#note[The test supports a higher-order variation. Exact cancellation
would also require agreement of support, recoil, coupling, azimuthal
dependence and Born projection. For instance, the shower’s ISR azimuthal
asymmetry has no equivalent in this angular counterterm. We make no
claim of improved logarithmic accuracy.]

#pagebreak()
#title[Separate the transfer and the angular change] <retryshape>
#sub[How much of the extra shape change can a single retry remove?]

The preceding calibration counts the H gain from *both* changes.
Δr alone already transfers $14.61±0.12$ pb to H in this sample.
It has a different dependence on the radiation momentum. To isolate the
angular contribution, compare with the native hard weights at the *same*
Δr setting. This also keeps Δr’s own shift visible.

#section[Match the momentum dependence before setting the rate]
The hard angular change multiplies the MC subtraction, whose soft part
is replaced by the exact soft counterterm near $xi=0$. It uses the
hard coupling. In contrast, the shower samples branches with a running
coupling. Use these two known differences to modify the retry probability,
$ p' = p space g(xi) min(1, alpha_s^"LHE"/alpha_s^"1-loop"(p_(T,"evol"))) . $
Here $xi=2 E_g / sqrt(hat(s))$ in the real centre of mass. With $t=10xi$,
$g=t^2/(t^2+(1-t)^2)$ between $xi=0.01$ and $0.1$, zero below and one
above. The five-flavour coupling ratio is an approximation.
Use $r p'$ for the single retry. Set $r=L_H/C'$ from the *angular* gain
and the new signed S integral of $p'$.

#table(columns:(1.48fr,1fr,1fr,1fr,1fr,1.38fr,.99fr),align:(left,right,right,right,right,right,right),
 [*Hard setting*],[*$L_H$*],[*$C$*],[*With g*],[*$C'$*],[*$r$*],[*Retries*],
 [.05],[23.95],[42.12],[40.21],[33.30],[.719 ± .005],[3.18%],
 [.05 + Δr],[18.39],[41.44],[39.56],[32.76],[.561 ± .004],[2.50%],
 [.025],[34.09],[61.75],[56.62],[46.20],[.738 ± .005],[4.65%],
 [.025 + Δr],[26.01],[61.01],[55.94],[45.64],[.570 ± .004],[3.62%])
#small[Rates in pb. Expected retries as a fraction of all generated events.
The largest observed retry probability is 0.288. #link(tables+"/balance_rates.csv")[Coefficients].]

#section[Recoil below 5 GeV, relative to the same Δr setting]
#table(columns:(1.47fr,1.54fr,1.35fr,1.43fr,1.21fr),align:(left,right,right,right,right),
 [*Hard setting*],[*Hard only*],[*Retry with p*],[*Retry with p′*],[*Total vs Δ*],
 [.05],[−2.36 ± .03%],[−.42 ± .05%],[−.19 ± .05%],[−.19%],
 [.05 + Δr],[−1.93 ± .03%],[−.42 ± .04%],[−.24 ± .04%],[−1.38%],
 [.025],[−3.00 ± .06%],[−.83 ± .07%],[−.14 ± .08%],[−.14%],
 [.025 + Δr],[−2.42 ± .05%],[−.75 ± .06%],[−.21 ± .06%],[−1.35%])
#small[Two ordinary showers of 400,000 common hard events. Both retry
columns calibrate only the angular increase. The last column compares
the final prescription with ordinary Δ. Errors include the fitted rate.]

#note[Four independent 200,000-event runs kept every sign. For the retry
alone the recoil $chi^2$ ranges from 5.45 to 9.12 for ten degrees of
freedom. The full $c=0.05$ spectrum without Δr has a $3.33 sigma$ bin
($chi^2=20.71$ for 11 bins). The #link(<freshrecoil>)[repeat] separates
the part already present before the retry.]

#pagebreak()
#title[Trace the high-recoil discrepancy] <freshrecoil>
#sub[Top pairs, $c=0.05$, no Δr transfer. Keep the same hard events and change the showers.]

The comparison inherited a difference *before any shower*. Reconstruct the
pair recoil by summing the two top transverse momenta in the event file.
Above 150 GeV, the direct rate is $1.44±0.45$ pb lower than the prediction
from the positive proposal. Only H events can populate this bin at that stage.

#section[Where did the events above 150 GeV come from?]
#table(columns:(2.08fr,1.12fr,1.08fr,1.43fr,.68fr),align:(left,right,right,right,right),
 [*Signed rate in pb*],[*Predicted*],[*Direct*],[*Difference*],[*Pull*],
 [Hard event file],[36.306],[34.870],[$-1.435±.449$],[$-3.20$],
 [After ordinary shower],[50.010],[48.412],[$-1.598±.508$],[$-3.14$],
 [#h(7pt) H already above],[31.033],[29.881],[$-1.152±.411$],[$-2.80$],
 [#h(7pt) H from below],[5.121],[4.794],[$-.327±.163$],[$-2.01$],
 [#h(7pt) S into bin],[13.856],[13.737],[$-.119±.257$],[$-.46$],
 [Change from retry],[$+.005$],[$-.090$],[$-.096±.064$],[$-1.50$],
 [After retry],[50.015],[48.321],[$-1.694±.508$],[$-3.33$])
#small[Indented rows partition the ordinary shower result. Differences are direct
minus predicted. All rows reuse the same events. The retry coefficient
$r=0.71916$ is fixed for both sides. #link(tables+"/hard_original_tail.csv")[Hard bins].]

#section[Four more shower replicas]
Use two independent showers for each of the 400,000 weighted proposal events.
On the 200,000 direct events, pair each retry shower with an ordinary shower
starting from the same seed. Repeat this with four independent seed sets.
Average *within each hard event* before computing errors.

#fig("retry_residuals.svg")
#small[Pulls after averaging the four fresh replicas. The retry increment has
its own smaller error. Pulls in different series cannot be added.
#link(tables+"/retry_replica_bins.csv")[Original, individual and paired results].]

Above 150 GeV the difference averaged over the fresh showers is
$-1.283±0.433$ pb before the retry and $-1.295±0.432$ pb after it. The
retry accounts for $-0.012±0.031$ pb.
Across the eleven bins the full result gives $chi^2=21.82\/11$, including
a $+3.04 sigma$ difference below 5 GeV. The retry increment alone gives
$21.15\/10$, with the largest pull $-2.78$ in the 40–60 GeV bin.

#note[Comparing the original discrepancy to the one averaged over four new
shower seeds gives $chi^2=10.98\/10$. The two studies share the same hard events.
The #link(<hardrepeat>)[next test] uses independent grids and events.]

#pagebreak()
#title[Repeat with independent hard samples] <hardrepeat>
#sub[Keep the original settings and change the integration grids, event generation and showers]

#section[Two prespecified tests]
Use a fresh 400,000-event positive proposal. Compare it with a
200,000-event direct sample at $c=0.05$ without Δr and a 200,000-event
direct sample at $c=0.025$ with Δr. Use seeds 6888, 6881 and 6887.
The #link(files + "/dev/plans/deltar_hard_repeat.md")[test plan] fixes the
original coefficient and high-recoil threshold before examining these samples.
The first comparison measures signed recoil above 150 GeV after the retry.
The second compares pre-shower negative fractions in independent events.

#section[Top-pair recoil above 150 GeV at $c=0.05$ without Δr]
Each entry is the direct signed rate minus the prediction in pb. We used
two new shower streams for the proposal and the same new seed for the
direct events with and without the retry. The uncertainty includes the shared-event
covariance and the integration error on each normalization.

#table(columns:(2.3fr,1.49fr,1.49fr,.97fr),align:(left,right,right,right),
 [*Stage*],[*Original, pb*],[*Repeat, pb*],[*New pull*],
 [Before the shower],[−1.435 ± 0.449],[−0.483 ± 0.451],[−1.07],
 [After the ordinary shower],[−1.598 ± 0.508],[+0.190 ± 0.512],[+0.37],
 [Increment from retry alone],[−0.096 ± 0.064],[+0.002 ± 0.063],[+0.03],
 [*After the retry*],[−1.694 ± 0.508],[+0.192 ± 0.512],[+0.38],)
#small[The original high-bin discrepancy was already visible in the
#link(tables+"/hard_original_tail.csv")[hard events]. In the
#link(tables+"/hard_repeat_tail.csv")[repeat], the signed rate before showering
is 35.58 pb direct and 36.06 pb projected.]

Across all eleven #link(tables+"/hard_repeat_recoil.csv")[recoil bins], the result after retry
gives $chi^2=7.29$ for 11 degrees of freedom, compared with
$20.71$ for 11 originally. The largest absolute pull in the new spectrum
is 1.61. The #link(tables+"/hard_repeat_counters.csv")[direct stream] retried
6,311 events once each. No event retried twice.

The ordinary-shower difference of $+0.190$ pb combines three contributions.
H events already above the cut contribute $-0.486±0.412$ pb, other H
events $+0.014±0.165$ pb and S events $+0.662±0.261$ pb. The last component
alone differs by $+2.54 sigma$. These uncertainties are correlated.

#section[Negative fraction before showering]
#table(columns:(1.01fr,.7fr,.55fr,1.56fr,1.56fr,.62fr),align:(left,right,right,right,right,right),
 [*Sample*],[*$c$*],[*Δr*],[*Projection*],[*Direct*],[*Pull*],
 [Original],[$0.05$],[Off],[5.089 ± 0.030%],[5.036 ± 0.049%],[−0.93],
 [Original],[$0.025$],[On],[3.050 ± 0.020%],[3.134 ± 0.039%],[+1.91],
 [Repeat],[$0.05$],[Off],[5.094 ± 0.030%],[5.156 ± 0.049%],[+1.07],
 [Repeat],[$0.025$],[On],[3.047 ± 0.020%],[3.073 ± 0.039%],[+0.61],)
#small[The #link(tables+"/pilot_closure_rates.csv")[original] and
#link(tables+"/hard_repeat_rates.csv")[repeat] comparisons use distinct hard files.
Each pull includes both errors. The $c=0.025$ row with Δr is the primary
sign test. At $c=0.05$ the direct repeat had 10,312 negatives.]

With Δr and $c=0.025$, the direct count went from 6,268 to 6,146.
The independent comparison uses a separate positive proposal.
The #link(<rowdraws>)[conditional test] instead uses the probabilities on
the accepted points of the direct run itself.

#section[Check the other bins]
Among #link(tables+"/hard_repeat_bins.csv")[80 correlated bins] with the ordinary
shower, the largest difference is $-3.00 sigma$ at 20–25 GeV in top-pair
recoil for $c=0.025$ with Δr. The direct rate is $45.36±0.42$ pb against
$46.91±0.30$ pb projected. The same bin gave $-0.10 sigma$ originally.
The full #link(tables+"/hard_repeat_checks.csv")[eleven-bin comparison]
gives $chi^2=13.23$ for 11 degrees of freedom.

#note[Neither primary difference recurs at two standard errors in the
original direction. With the coefficient fixed, inverse-variance averaging
both high-recoil results gives $-0.76±0.36$ pb. The original bin was
selected after inspection. The independent repeat is the cleaner test,
and a smaller residual remains possible.]

#pagebreak()
#title[Does the sign draw favour negative rows?] <rowdraws>
#sub[Top pairs with the loop in S, the angular change at $c=0.025$ and symmetric Δr]

#section[What can fluctuate after a MINT hit?]
A point can contain many rows. Once it passes unweighting, MG7 picks one
row in proportion to its absolute weight. If a hit has row weights $u_j$,
the chance of writing a negative event is $p=sum_(u_j<0) abs(u_j)\/sum_j abs(u_j)$.
This probability already includes the transfer. The expected number of
negative events is $sum_i p_i$, with conditional variance $sum_i p_i (1-p_i)$.
The difference divided by the square root of that variance tests the
row draw separately from grid training and acceptance.

#table(columns:(1.4fr,1fr,1.1fr,1.32fr,.77fr),align:(left,right,right,right,right),
[*Sample*],[*Events*],[*Observed*],[*Expected*],[*Pull*],
[Original],[200,000],[6,268],[6,066.1 ± 75.3],[+2.68],
[Independent repeat],[200,000],[6,146],[6,048.4 ± 75.2],[+1.30])
#small[The #link(tables+"/pilot_proposals.csv")[original] and
#link(tables+"/hard_repeat_proposals.csv")[repeat] replays reproduced all
400,000 events and their audit records. All 84 jobs used distinct initial
random states.]

For the second run, including rejected trials gives $3.0162±0.0041$%.
Restoring the excess above the MINT bound on 236 of 589,395 trials
gives 3.0160%. Restricting to accepted points gives 3.0242% before the
row draw and 3.073% afterwards. The 3.047% on the
#link(<hardrepeat>)[previous page] comes from a separate 400,000-event run.

Both differences are positive. Pooling them gives an excess of
$299.5 ± 106.4$ events. The original discrepancy prompted the extra tests,
so this $+2.81 sigma$ result includes a sample chosen after seeing its excess.

#section[Fresh sign choices with a fixed grid]
The #link(files + "/dev/plans/deltar_fixed_row_check.md")[follow-up plan]
uses five fresh seeds with the repeat’s grids and the same split counts
in all 42 jobs. The new events resample the phase space and the row draw.
We recalculate $p_i$ on every new hit. The test combines all five seeds
and excludes both samples above. There is no output shower.

#table(columns:(.95fr,1.1fr,1fr,1.58fr,.8fr),align:(left,right,right,right,right),
 [*Seed*],[*Events*],[*Observed*],[*Expected*],[*Pull*],
 [7887],[200,000],[5,907],[6,038.1 ± 75.1],[−1.74],
 [8887],[200,000],[5,959],[6,043.8 ± 75.2],[−1.13],
 [9887],[200,000],[5,927],[6,022.1 ± 75.0],[−1.27],
 [10887],[200,000],[6,061],[6,029.8 ± 75.1],[+0.42],
 [11887],[200,000],[5,975],[6,026.1 ± 75.1],[−0.68],
 [*Combined*],[1,000,000],[29,829],[30,159.8 ± 167.9],[−1.97],)
#small[The #link(tables+"/fixed_row_channels.csv")[210 jobs] used distinct initial states and
2,941,233 MINT trials. All accepted weights agreed with the audits in order.
The two-sided normal approximation gives $p=0.0489$. Summing the
#link(tables+"/fixed_row_seeds.csv")[count probabilities] at least as far from the mean
on either side gives $p=0.0491$ for independent row draws.]

#note[The negative fraction was $0.0331±0.0168$ percentage points *lower*
than expected. This reverses the earlier excess. At $-1.97 sigma$ it
falls just short of the planned two-standard-error threshold, although
the two-sided probability is just below 5%. This is a borderline result.
It gives no evidence for a consistent upward bias. It cannot certify
the sampler or the radiation spectra.]

#section[What survives in the second direct sample?]
Of the 6,045 negative H events, 5,769 contain an extra gluon.
On 5,406 rows $R+M$ is already negative before adding the replacement
terms $G$. Counting $M+G$ by history, 4,474 are incoming only, 29 outgoing
only, 97 either and 1,445 need both. The 101 negative S events all
contain folds of opposite signs. The
#link(tables+"/hard_repeat_composition.csv")[sign partition] and
#link(tables+"/hard_repeat_origins.csv")[term tests] point to the same
dominant H mechanism as the #link(<topresidual>)[original sample].

#pagebreak()
#title[A local retry without a fitted rate] <localretry>
#sub[Use the Born contribution of the selected S row as a bounded multiplier]

The angular change acts on the part of S that approximates radiation off the
Born. The shower sees the entire S weight. Can a local fraction account for
that difference without fitting the H gain? Use $B$ for the type-2 term summed
over the selected flavour row, with the same PDFs and weights as the row.
Use $s$ for the signed row after the angular change and any Δr transfer.
For $B>0$ and $s>0$, retry with probability
$ p_"local" = p' min(B,s)/s . $
Use zero for every other row, including H. This retains the suppression of
$p'$ at small resolution and changes no hard sign. It cannot enforce a
particular H integral. The original LHE event weight alone does not supply
$B/s$. A passive #link(validation+"/soft_response/veto/observe_born.f")[observer]
recorded it during replay of all 82 channels of the positive proposal.

#table(columns:(1.34fr,1.1fr,1.19fr,1.4fr,1fr,1.21fr), align:(left,right,right,right,right,right),
 [*Setting*],[*H gain*],[*Retry rate*],[*Difference*],[*Capped S*],[*Retries*],
 [.05],[23.95],[22.36],[$-1.59±.16$],[8.40%],[5,848],
 [.05 + Δr],[18.39],[22.32],[$+3.94±.13$],[8.88%],[6,139],
 [.025],[34.09],[31.47],[$-2.62±.22$],[8.83%],[8,689],
 [.025 + Δr],[26.01],[31.42],[$+5.41±.18$],[9.22%],[8,691])
#small[First three numerical columns are in pb. The H gain holds the Δr setting
fixed. Capped S is the share of the model’s absolute S weight where $B>s>0$.
The last column counts actual choices in each independent 200,000-event test.]

#fig("local_retry.svg")
#small[Recoil in top events at $c=0.025$ with Δr. Compare to ordinary Δ at
left and to Δr alone at right. Error bars use the same 400,000 hard events
across the three estimates. The fitted rate in this comparison calibrates
only the angular change. #link(tables+"/local_bins.csv")[All local shifts].]

In the lowest bin, the local rule reduces the total shift from $-3.54$%
to $-0.74±0.08$%. Relative to Δr alone it overshoots by $0.41±0.06$%.
Δr reduces the incremental H gain while the local retry rate hardly moves.
The apparently smaller total shift includes partial cancellation of Δr’s
own change. There is no general identity that restores the original spectrum.

#note[The #link(tables+"/local_direct.csv")[independent check] chose one of
two stored showers for each hard event. It kept all 800,000 weights and signs.
For $c=0.05$ with Δr, the recoil increment gives $chi^2=16.32\/10$ for actual
retries and $20.46\/10$ after averaging the retry decision. This test uses
stored showers. The local rule has no production switch.]

#pagebreak()
#title[Does the angular change help DY + jet?] <angjet>
#sub[A test with a massless final-state emitter and a hard generation cut]

We replayed 171,197 proposals in the 10,000-event Δ control. A private
observer recorded every S fold and H history before Δr. All 47 jobs with
events reproduced the LHE and audit files byte for byte. The matching
weights and cut flags were evaluated before the shower.

#section[Resolve a gluon against the jet too]
Use each map’s Born centre-of-mass frame. Replace the heavy pair by the
one final-state parton in the Born. With $y_i$ the cosine to the gluon,
each incoming leg and a final quark contribute $2C_i/(1-y_i)$ to $K$.
For a gluon jet the global recoil gives
$ K_j = (2 C_A)/(1-y_j) (1+y_j)/(1+y_j+r(1-y_j)), quad
   r = m_(e e)^2 / hat(s)_B . $
Form $rho$ with the two leading colour connections and these three kernels.
The symmetry factor for identical real gluons cancels in the ratio if used
consistently on both sides. The formula agrees with native soft kernels
to within $8 times 10^(-5)$ in $rho$ on four Born points in
$u bar(u)$ and $u g$ at $xi=2 times 10^(-5)$.

Use the #link(<angular>)[same angular factor] with
$Q=p_(T,j)^B$ and $x=min(k_T,k_"Durham")/Q$,
$k_"Durham"=min(E_g,E_j)sqrt(2(1-y_j))$. It therefore vanishes as a
correction both along the beam and along the Born jet. The choice of
$Q$ and the incoming radiator are hypotheses. All active MC terms
in the replay had $xi>=0.01$, beyond the strict soft test.

#section[The jet threshold limits the gain]
#table(columns:(1.65fr,1.04fr,1.04fr,.80fr,1.31fr,1.16fr),align:(left,right,right,right,right,right),
 [*Test*],[*H− cut*],[*H− real*],[*S−*],[*All $f_-$*],[*Change (pp)*],
 [Control],[4.01],[3.77],[5.98],[13.76 ± .19],[—],
 [$c=0.05$],[3.84],[2.56],[6.08],[12.80 ± .20],[−0.96 ± .01],
 [$c=0.025$],[3.83],[2.40],[6.09],[12.68 ± .20],[−1.08 ± .01],
 [No radiator, .05],[3.35],[0.91],[6.35],[11.32 ± .21],[−2.44 ± .03],
 [Clipped $rho$],[3.32],[0.60],[6.39],[11.07 ± .22],[−2.69 ± .03])
#small[Negative masses in percent of the reference absolute rate. S includes
the virtual stream. Each $f_-$ uses its own absolute rate. The last column
uses common proposals. All estimates use the observed mixture of channel
and stream counts and correct for the MINT bounds. Weighting by the
step-1 integrals instead gives 13.60% before the change and almost
the same drops. In the #link(tables+"/angular_jet_rates.csv")[table],
`gate_c*` denotes the two gated rows, `powergate_c0.05` the row without
a radiator and `veto` the clipped angular ratio.]

The gain comes mainly from H events with a surviving real term.
The correction does little for H events where the real jet fails
the cut. Both S and the cut-induced H component remain sizable.
At $c=0.025$ the estimate implies 5.7% fewer downstream events at fixed
inclusive precision. There is no regenerated or showered sample here.

#note[The last two rows deliberately change the first-order subtraction
with an unchanged shower. They cannot be used as NLO predictions. Time-like
collinear suppression alone also says little about logarithms between $Q$,
$m_(e e)$ and $sqrt(hat(s)_B)$. See the
#link(validation+"/soft_response/jet/README.md")[replay and error model].]

#pagebreak()
#title[Current assessment] <outlook>
#sub[#asof   /   #checked.display("[hour]:[minute]") UTC   /   Scope and recommended checks]

#section[Which changes are worth using?]
*Higgs production.* The 37 negatives in 50,000 with guarded symmetric Δr
cost about 0.30% in extra events at equal inclusive precision. The earlier
undamped Δr sample gave 29, a difference of roughly one standard error.
The practical gain from a more elaborate matching scheme is limited here.

*Drell–Yan.* A flavour-changing remnant drives the ordinary S negatives.
With the loop in S, #link(<combos>)[Born spreading] reduces them from 271 to nine
per 50,000. The other 344 negatives are H events with excess incoming
subtraction. #link(<copies>)[Conditional folding] is an alternative when
preserving the joint distribution of shower labels is important.

*Top pairs.* Including the finite loop in S removes the separate virtual
stream. With spreading and Δr, only one of 2,914 negatives is S. The
larger remaining opportunity is the wide-angle soft excess in H.
With the loop in S and no spreading, the #link(<bounded>)[common proposal]
gives 7.54% negatives with Δ, 5.92% with Δr and 3.05% with the angular
change at $c=0.025$ plus Δr. Direct generation of the latter gave 3.134%
and #link(<hardrepeat>)[3.073% on repetition]. In the repeat, 6,045 of 6,146 negatives
were #link(<rowdraws>)[H events].

*DY + jet.* The cut can remove the real contribution while the projected
Born passes. This affects S as well as H. The #link(<jetconfirm>)[50,000-event
repeat] supports the additional Δr reduction at fixed settings. Before
using it for a given analysis, compare at common output cuts and lower
the generation threshold to test stability.

#section[How many top events could we save?]
#table(columns:(.8fr,2.16fr,1.39fr,1.4fr),align:(left,left,right,right),
 [*From*],[*To*],[*Original*],[*Repeat*],
 [Δ],[Δr],[7.22 ± 0.06%],[7.23 ± 0.06%],
 [Δ],[Angular $c=0.05$],[10.61 ± 0.07%],[10.67 ± 0.07%],
 [Δ],[Angular $c=0.025$ + Δr],[18.21 ± 0.10%],[18.29 ± 0.10%],
 [Δr],[Angular $c=0.025$ + Δr],[11.85 ± 0.08%],[11.92 ± 0.08%],)
#small[Projected savings for separate unweighted runs at equal inclusive
precision. The #link(tables+"/hard_original_efficiency.csv")[original] and
#link(tables+"/hard_repeat_efficiency.csv")[repeat] each use 400,000 common
draws. Errors include correlations within each comparison. Generation time
and efficiency in individual analysis bins can differ.]

The primary top recoil discrepancy fell from $-3.33 sigma$ to $+0.38 sigma$
when we regenerated the hard events. The independent prediction of the
negative fraction with $c=0.025$ and Δr differed from the count by
$0.61 sigma$. A #link(<hardrepeat>)[separate 20–25 GeV bin] differed by
three standard errors in the new sample. On a further million events,
#link(<rowdraws>)[sign selection] shifted by $-1.97 sigma$ relative to its
conditional mean, opposite to the earlier positive shifts.

#section[Which shifts are acceptable?]
A change in a spectrum can be consistent with NLO + LL. Check the
perturbative order, limiting behaviour and size in relevant bins. For
the guarded transfer the argument uses the FKS partition and suppression
at low resolution. For the angular change it uses an extra power of the
coupling at fixed positive $c$. The #link(<angweak>)[control without that power]
fails the weak-coupling test. At physical coupling, coefficients can be large.
Starting-scale variations do not bound every difference.

A #link(<retryshape>)[single calibrated retry] reduces the additional low-recoil
shift at $c=0.025$ with Δr to $-0.21$% relative to Δr alone.
The total shift relative to Δ remains $-1.35$%, mostly from Δr itself.
The #link(<localretry>)[local Born rule] gives $+0.41$% and $-0.74$% respectively.
Neither retry changes how many negative events reach the shower.

#note[The guarded transfer is optional. The angular and retry tests are
confined to validation exports. They test a possible higher-order matching
variation for stable tops. They do not establish improved accuracy for
multiscale observables, resonance decays, merging or other showers.]

#pagebreak()
#title[Reproduce and isolate the changes] <setup>
#section[Scope of the samples]
We use 13 TeV pp beams, five flavours, internal NN23NLO hard PDFs and
default Δ tables. DY selects $m_(e e)>60$ GeV. DY + jet adds $p_T(j)>30$ GeV.
The 125 GeV Higgs sample uses HEFT. Top quarks are stable. The output
shower uses Pythia Simple QCD ISR and FSR with PDF 13 and
$alpha_s(m_Z)=0.118$. MPI, primordial transverse momentum, QED and
hadronisation are off. Beam remnants stay on in this shower.
Jets use anti-$k_T$, $R=0.4$, $p_T>10$ GeV and $abs(y)<5$.

#section[Minimum card changes]
Generate a full, unmerged NLO QCD process and run in `aMC@NLO` or
`noshower` mode. Use two proton beams, one PDF and one dynamical scale
choice. No bias, systematics, electroweak corrections or loop-induced
processes. In particular `reweight_scale` normally defaults to True.
For the symmetric study, edit the matching entries as follows.

#grid(columns: (1fr,1fr),gutter: 10pt,
 [#label[Cards/run_card.dat]
  ```
  PYTHIA8 = parton_shower
  True    = mcatnlo_delta
  0       = ickkw
  False   = reweight_scale
  False   = reweight_pdf
  False   = store_rwgt_info
  none    = systematics_program
  ```],
 [#label[Same card, guarded mode 2]
  ```
  2 2 1 = folding
  False = born_spreading
  2     = deltar_mode
  1     = deltar_profile
  True  = deltar_guard
  True  = deltar_damping
  ```
  #small[Keep $r=1$, $eta=0$, $rho=1$, $n=1$.]])

In `Cards/FKS_params.dat` put each `#Key` on one line and the value on
the next. Set `#MCSubtractionAtFixedFlow` and `#MCExplicitKLSum` to
`.true.` for this study. KL is optional for Δr. The virtual and history
switches require the full calculation with no coupling or contribution filters.
For the three history controls enable KL, leave `SeparateFlavourConfigurations`
false and keep the sampled outer flow for the inner flow sum. Restore Boolean controls
to `.false.` and `MCHistoryScaleFolds` to 1 for the control. New integration
grids record these five choices (IDE 11–15). Both envelope factors
act only at generation. `MCSFoldCopies` returns to 1 for both Δr modes.
Its own mode-0 study uses `FKSExplicitSum`, a fixed outer flow and `IDE 17`.

#section[Independent checks]
At $r=eta=0$ in mode 2, 3,000 events matched a build without the backend
byte for byte from `<init>`. Mode 1 can still append `DR1`. The Pythia
plugin matched all 35,000 trials on seven Born states. An independent
kinematic inverse reconstructed 98,996 ISR branches.

The unpublished two-leg working note (v009) uses a common real point
and independent auxiliary S integration. The self-contained
#link(validation + "/toy.py")[toy calculation] at $a=0.1$ gives 4.177%, 2.179%
and a fraction $3.8 times 10^(-11)$ at $r=0,1/2,1$. Its empty plus first-emission
decomposition closes to $2 times 10^(-14)$. This near-zero result uses an
explicit density and correlated continuation unavailable from a forward mark.

#section[Find the measurements behind the tables]
Start with the #link(tables+"/README.md")[index of numerical evidence].
The #link(validation+"/README.md")[validation guide] gives the exports,
control settings and replay checks. The
#link(validation+"/soft_response/README.md")[angular study] and
#link(validation+"/soft_response/veto/README.md")[single-retry tests] use
private validation builds. Neither is enabled by the card above.
Use #link(files+"/dev/notes/amcatnlo_deltar/plot.py")[plot.py] in the note
directory to reproduce its figures and compile `amcatnlo_deltar.typ` with Typst.
