// This note is about the local first-emission construction only.
#let ink = rgb("#152f45")
#let navy = rgb("#10354e")
#let teal = rgb("#00796f")
#let muted = rgb("#4c6679")
#let rust = rgb("#a34b25")
#let rule = rgb("#d6e1e4")
#let tint = rgb("#e9f4f0")
#let sand = rgb("#fff2e9")
#let sans = "Noto Sans"
#let branch = "https://github.com/MadGraphTeam/MadGraph7/blob/mcatnlo_deltar/"
#let code = branch + "Template/NLO/SubProcesses/"
#let tests = branch + "tests/validation/deltar/local_emission/"
#let data = branch + "dev/notes/amcatnlo_deltar/data/"
#let updated = datetime(year: 2026, month: 12, day: 16, hour: 21, minute: 33, second: 0)
#let mast = [MC\@NLO–Δr]
#let fine(body) = text(font: sans, size: 9.0pt, fill: muted, body)
#let kicker(body) = text(font: sans, size: 8.9pt, weight: "bold", fill: teal, tracking: 0.65pt, body)
#let headingline(body) = block(above: 14pt, below: 7.6pt,
  text(font: sans, size: 13.5pt, weight: "bold", fill: navy, body))
#let panel(body, warn: false) = block(width: 100%, inset: (x: 11pt, y: 9pt),
  fill: if warn {sand} else {tint}, stroke: (left: 2pt + if warn {rust} else {teal}), body)
#let chapter(num, name, title, lead) = {
  kicker([#num #h(6pt) #upper(name)])
  v(4pt)
  heading(level: 1, numbering: none, title)
  text(font: sans, size: 11.4pt, fill: muted, lead)
  v(6pt)
}
#let refbody(tag, target, desc) = link(target, [#text(font: sans, size: 9pt, weight: "bold")[#tag] #h(4pt) #fine(desc)])
#let tabledata(name) = csv("data/first_" + name + ".csv", row-type: dictionary)
#let nfmt(x) = {
  let t = str(x)
  if t.len() > 3 { t.slice(0,-3) + "," + t.slice(-3) } else { t }
}
#let ctable = tabledata("classes")
#let count(tag, cls) = {
  let r = ctable.filter(r => r.tag == tag and (r.cls == cls or cls == "all"))
  if r.len() == 0 { return [—] }
  let neg = r.map(x => int(x.neg)).sum()
  let n = r.map(x => int(x.n)).sum()
  if n == 0 { return [0 events] }
  [#nfmt(neg) / #nfmt(n)]
}
#set document(title: "MC@NLO–Δr | Combining the hard weight and the first emission",
  description: "Local first-order cancellation before unweighting in MadGraph7", date: updated)
#set page(paper: "a4", margin: (top: 20mm, bottom: 18mm, left: 18.5mm, right: 18.5mm),
  header: [#link(<start>)[#kicker[MADGRAPH7]] #h(9pt) #fine[∕   Unmerged NLO QCD] #h(1fr) #fine[#mast  •  First emission]
    #v(3pt)#line(length: 100%, stroke: .6pt + rule)],
  footer: [#line(length: 100%, stroke: .6pt + rule)#v(3pt)
    #fine[Research implementation   /   #updated.display("[day] [month repr:long] [year]")] #h(1fr)
    #fine[#context counter(page).display("1")  /  #context counter(page).final().first()]])
#set text(font: "Libertinus Serif", size: 12.15pt, fill: ink, lang: "en")
#set par(leading: .65em, spacing: .87em, justify: false)
#show heading.where(level: 1): h => block(above: 1pt, below: 6pt,
  text(font: sans, size: 21pt, weight: "bold", fill: navy, h.body))
#show raw: set text(font: "DejaVu Sans Mono", size: .82em, fill: muted)
#show link: set text(fill: teal)
#show math.equation.where(block: true): set block(above: 9pt, below: 9pt)
#set table(inset: (x: 4.7pt, y: 5.1pt), stroke: none, fill: (_, y) =>
  if y == 0 {navy} else if calc.even(y) {rgb("#f0f5f6")})
#show table.cell: set text(font: sans, size: 9.0pt)
#show table.cell.where(y: 0): set text(fill: white, weight: "bold")

#kicker[LOCAL CANCELLATION     /     THEORY AND IMPLEMENTATION]
#v(5pt)
#heading(level: 1)[#text(size: 30pt)[MC\@NLO–Δr]] <start>
#text(font: sans, size: 14.1pt, fill: muted)[Local cancellation before event unweighting]
#v(5pt)

A real-emission configuration has two origins. It can be produced directly
by a hard event, or by the first branching of a Born event. The latter
contains a copy of the subtraction in the former. Adding the two weights
at the same kinematics lets the Born term cancel that subtraction *before*
MINT takes an absolute value. The same combined state then supplies every nonzero multiplicity through a single shower continuation.

#panel[
  #kicker[THE CANCELLATION IN EQ. (49)]
  $ underbrace(Pi_i (T_i-B K_i), "hard") + underbrace(Pi_i K_i A, "first emission of S")
      = Pi_i T_i + Pi_i K_i (A-B) . $
  $A$ starts with the Born density $B$. The term $Pi_i B K_i$ moves at
  first order in $alpha_s$ relative to $B$. The remainder $Pi_i K_i(A-B)$
  starts at second order. Adding the hard complement recovers the full
  resolved real matrix element at first order.
]

#headingline[What the generator does]
MadGraph7 generates the first resolved emission. It uses a common
no-emission factor $Pi$ for the two origins and passes the resulting
state to Pythia for subsequent radiation. This realizes Eq. (54) with a
new first-emission law. Exact equivalence to the original MC\@NLO–Δ
shower would require additional identities between that shower and its
MC counterterms.

#headingline[What the first measurements establish]
#table(columns: (1.4fr, 1.12fr, 1.3fr, 1.17fr), align: (left,right,right,right),
 [Process], [Δ negatives], [Δr negatives], [Δr all trials],
 [Drell–Yan], [#count("dy_match","all")], [#count("dy_anchor","all")], [0.1032%],
 [Higgs], [#count("higgs_match","all")], [#count("higgs_anchor","all")], [0.0000067%],
 [Top pair], [#count("top_match","all")], [#count("top_anchor","all")], [0.00255%])
#fine[Negative / generated, including every class. “All trials” estimates the
negative fraction before unweighting. The reference and Δr use the same
build and independent seeds. The first-emission cutoff is 1 GeV before
heavy-flavour thresholds.]

#panel(warn: true)[*Physics status.* The negative fraction drops sharply.
The first recoil bin after showering changes by −32% in Drell–Yan, −24%
in Higgs production and +16% in top production. These shifts and the
logarithmic accuracy of the handoff are still under investigation.]

#v(3pt)
#grid(columns: (1fr,1fr), gutter: 6pt,
 refbody("01–03", <identity>, [Derivation and QCD measure]),
 refbody("04–05", <sample>, [Sampling and shower interface]),
 refbody("06–07", <signs>, [Signs and recoil spectra]),
 refbody("08–09", <accuracy>, [Power counting and reproduction]))

#pagebreak()
#chapter("01", "From the toy model to QCD", [The weight that MINT must see],
[Use the same emission coordinate for the two origins. Keep the independent integration variable of S.]) <identity>

#headingline[The toy identity]
For a photon of energy $z$, let $x$ be the auxiliary S coordinate and
$S^Delta(x)=B+a s_1(x)$. The first-emission density is
$Delta(z,1) a Q(z)/z$. Equations (43)–(49) of the model give
$ W(z,x) &= a/z Delta(z,1) [R(z)-B Q(z)] + a/z Delta(z,1) Q(z) S^Delta(x) \
         &= a/z Delta(z,1) R(z) + a^2/z Delta(z,1) Q(z) s_1(x) . $
Equation (48) groups the real and counterterms into the finite S correction.
The cancellation above occurs at fixed $z,x$, without integrating over $x$.
It explains why a negative hard weight can lead to a positive combined event.

#headingline[The first step in a QCD Born configuration]
Fix the underlying Born state, its flavour and the discrete sampling labels.
Write $z$ for the radiation coordinates, $i$ for a real flavour and FKS map,
and $⟨ f ⟩ = sum_i integral dif z f_i(z)$. The positive rate
$K_i(z)$ has support above the resolution floor. All eligible maps compete,
$ Pi(t) = exp(-⟨ K_i 1_(q_i > t) ⟩), quad
   Pi_i = Pi(q_i), quad Pi_0 + ⟨ Pi_i K_i ⟩ = 1 . $
Here $Pi_0$ is the no-resolved-emission probability. The generator defines
$K_i$ and $Pi$ together. It cannot assume that an externally tabulated
Sudakov is the integral of its differential subtraction.

#headingline[Keep the whole signed measure]
Let $N$ be the projected NLO weight, and $F_i$ the separate real complement.
For the showered real target $T_i$, define
$ H_i^* = Pi_i(T_i-B K_i), quad A = N - ⟨ H_i^* + F_i ⟩ . $
Thus any change to the hard weight also changes the S weight. In particular,
$A=B+O(alpha_s^(b+1))$ for Born power $b$. With $W_i=H_i^*+Pi_i K_i A$,
the all-multiplicity version of Eq. (54) is
#panel[
  $ sigma[O] = Pi_0 A cal(U)_0[O] +
    ⟨ W_i cal(U)_i[O] + F_i cal(U)_i^F[O] ⟩ . $
  Both terms inside $W_i$ use the *same continuation* $cal(U)_i$. All
  continuations include the possibility of no further radiation. Setting
  $O=1$ gives $Pi_0 A+⟨ W_i+F_i ⟩=N$ exactly.
]

#fine[Source  •  MC\@NLO, MC\@NLO–Δ and MC\@NLO–Δr, “Rearranging the matched cross section”, v009, §4.1–4.4, pp. 5–7. The toy identity holds up to the stated cutoff power terms.]

#pagebreak()
#chapter("02", "Real phase space", [One density for each physical map],
[The subtraction has to meet the real term with its own Jacobian, luminosity and parton labels.]) <maps>

#headingline[Start from the native weight lines]
The reference hard contribution is $H_i^Delta=D_i R_i-C_i^Delta$,
where $C_i^Delta$ includes the MC term and its soft and collinear
replacements. Summing this H contribution into S at the projected Born
gives $N=S^Delta+⟨ H^Delta ⟩$. The rearrangement uses
$A=S^Delta+⟨ H^Delta-H^*-F ⟩$ at the same projection.

For the new construction MG7 sets the tabulated no-emission factor to
one while building the signed lines. The pieces which depended on that
factor cancel in the projected sum. This supplies the ingredients directly,
even when the reference table vanishes. No division by a Sudakov is needed.

#table(columns: (1fr,1.1fr,3.2fr),
  [Density], [MG7 type], [What is included],
  [$R_i$], [1], [Real matrix element, FKS partition, cuts and real luminosity. The sum over sectors restores the full real measure.],
  [$M_i$], [−13], [MC subtraction with the MC partition, PDF rescaling, symmetry factors and the sampled Born colour flow.],
  [also $M_i$], [−8, −9, −10], [Soft, collinear and overlap replacements with their own counterevent kinematics, PDFs and signs.],
  [$B$], [2], [Projected Born density for this flavour, including phase space, flux, luminosity and multichannel weight.],
  [$N$], [All signed], [Projected real, subtraction and mirrors, virtual correction in S and collinear remnants, each counted once.])
#fine[The minus signs convert the signed H lines to the convention $H=R-M$. The $G$ replacements are present even where the direct MC approximation is switched off.]

#headingline[Match flavour before summing radiation]
An FKS sector and real flavour specify a Born flavour through
#raw("eto"). Explicit FKS summation keeps the Born coordinates common to
all participating sectors and integration folds. The benchmark sums
histories by integration, with no inverse-history redistribution. Separate
ISR-only and FSR-only integrals would omit competition between the two sets
of emitters. The implementation rejects this configuration.

#panel[*Projection and cuts.* A failed real cut gives no radiative event.
Its signed subtraction and mirror still enter the projection. A passing
real with no passing Born remains explicit with its signed weight.
A nonpositive Born density supplies no radiation probability. These cases
are decided before dividing by the Born density.]

#fine[#link(code + "deltar_local.f")[FKS adapter and flavour map]   ·   #link(code + "fks_singular.f")[Native signed lines]   ·   #link(code + "driver_mintMC.f")[Generator entry point]]

#pagebreak()
#chapter("03", "Matching prescription", [Build the first-emission law],
[The benchmark takes its radiation rate from the native MC subtraction, including the replacement terms.]) <law>

#headingline[Separate the real excess]
For $B>0$ and a resolved positive $R_i$, order ISR in the emitted
parton's transverse momentum. For FSR use the Born-frame distance
$q_i=min(E_i,E_j)sqrt(2(1-(bold(p)_i dot bold(p)_j)/(E_i E_j)))$,
which keeps a finite mass term for a heavy sister. With $r=1.5$, set
$ m_i=min(max(M_i,0),r R_i), quad R_i^s=min(R_i,r m_i) . $
Where $M_i$ and $R_i$ lie within a factor $r$ of each other, the
subtraction is the native $M_i$ and $R_i^s=R_i$. If $M_i$ vanishes,
the entire resolved real goes into the complement. The bound limits
fluctuations in the hard difference without testing the sign of $R_i-M_i$.

#headingline[Keep the hard difference at fixed scales]
The evolution factor $L_i$ replaces the real coupling by the coupling
at $mu=max(q_i,2 "GeV")$. For ISR it also replaces the emitting leg's
real-to-Born PDF ratio at the native factorization scales by that ratio
at $mu$. A nonpositive PDF entry leaves the PDF factor at one.
At a fixed perturbative point $L_i=1+O(alpha_s)$.

A Poisson site of intensity $g$ covers the marks $i$ of one leg and Born
flavour. A shared factor $d=min(1,B g / sum_i L_i m_i)$ bounds the sum
of their probabilities. Use $d=1$ if the denominator is zero. Define
$ B K_i = d L_i m_i, quad T_i = d [R_i^s + (L_i-1)m_i], quad
   F_i = Pi_i (R_i-d R_i^s) . $
The hard difference is therefore $H_i^*=Pi_i d (R_i^s-m_i)$.
The hard complement has its own record and uses the same survival law.
#panel[
  #kicker[RESOLVED DENSITY INCLUDING THE COMPLEMENT]
  $ W_i+F_i = Pi_i [ R_i + d(L_i-1)m_i + K_i(A-B) ] . $
  The subtraction cancels locally in $W_i$. The displayed sum is a
  density at common physical kinematics. The two records are sampled by
  separate estimators and remain separate in the absolute integral.
]

#headingline[Boundary of the definition]
A signed real or a resolved point outside proposal support has $K_i=0$
and goes to the complement. With a passing positive Born, the real below
the technical floor remains in $N$ and is projected. The displayed
resolved identity applies above that floor. A zero or failed Born has no
competing marks and its real complement carries unit survival.

#pagebreak()
#chapter("04", "Numerical integration", [Sampling the combined weight],
[Use independent radiation lists for the first-emission probabilities and the subtraction of the hard integral.]) <sample>

#headingline[One Born point, three integrations]
The ordinary MINT folds $X$ give $N_X$ and $B_X=Z_X B$.
$Z_X$ contains the auxiliary radiation density and the grid and fold
weights. For an ISR owner the uniform Born deposit retains the regulated
volume $(1-10^(-6))(1-5 times 10^(-7))$. The additional radiation points
are drawn on the unit cube. They use the flat Born measure including
flux. Reusing the MINT radiation Jacobian here would change $K$.

#headingline[Average the choices on each list]
At the same Born generate two independent Poisson lists, each with
proposal density $g$ per radiation cube and emitting leg. Site $p$
proposes mutually exclusive marks $i$ with $k_(p i)=K_i/g_p$. All
sites compete in a single ordering, including both incoming legs and all
final radiators. The hardest selected mark wins. Its conditional probability
is $P_(p i)=E_(p i) k_(p i)$ with
$ E_(p i)=product_(s != p) (1-sum_(j: q_(s j)>q_(p i)) k_(s j)),
  quad E_0=product_s (1-sum_j k_(s j)) . $
Break exact ties by site index. On each list $E_0+sum_(p i) P_(p i)=1$.
Conditioning on one proposed site leaves the other sites Poisson, so
$E_(p i)$ averages to $Pi_i$ and $1/g_p$ removes the proposal density.

#headingline[Subtract the hard integral using the opposite list]
For list $l$ write $U_(l p i) = Z_X E_(l p i) (T_i-B K_i)/g_p$.
Let $F_X^l$ be the complement on the ordinary folds multiplied by the
survival against *all* sites of list $l$. Then
$ A_l=N_X-F_X^(3-l)-sum_(p i) U_(3-l,p i), quad
  w_0=1/2 sum_l E_(l 0) A_l . $
#panel[
  $ w_(l p i) &= 1/2 (U_(l p i) + P_(l p i) A_l) \
  &= E_(l p i)/(2g_p) [Z_X T_i + K_i (A_l-B_X)] . $
  This is the sampled analogue of Eq. (49). $U$ can be negative. Only
  $w$, the empty event and the averaged complement reach unweighting.
]
For each draw $w_0+sum_(l p i) w_(l p i)+(F_X^1+F_X^2)/2=N_X$.
Reusing a list for its own subtraction would also conserve this sum,
but would bias the empty and radiative samples through correlations.
#fine[#link(code + "deltar_first.f90")[Survival and combination]  ·  #link(tests + "test_first.py")[Analytic limits, same-list counterexample and test driver]]

#pagebreak()
#chapter("05", "Events and shower interface", [What happens after the first emission],
[Once MINT selects a record, its weight is final. The shower only has to produce the radiation below the recorded scale.]) <shower>

#headingline[The three exhaustive classes]
#table(columns: (.78fr,1.2fr,1.85fr,1.36fr),
  [LHE tag], [Measure], [State], [Ceiling],
  [#raw("DR3 0")], [$S_0=Pi_0 A$], [Underlying Born], [Effective floor $q_0$],
  [#raw("DR3 1")], [$W_i$], [Real state from the common map], [Winning $q_i$],
  [#raw("DR3 2")], [$F_i$], [Remaining real state], [At least the technical floor])
#fine[The class and ceiling are appended to the #raw("#aMCatNLO") record.
The scalar #raw("SCALUP") and the directed colour-line starting scales
are both constrained. The real records use the selected type-1 momenta,
flavours and colour assignment.]

#headingline[An empty event can still shower]
An empty list outcome means no *resolved* emission. The Born state may
still branch below $q_0$, or remain empty. If the underlying incoming
flavour is charm or bottom, the floor is raised to at least $sqrt(2) m_Q$
using the shower mass. This leaves room for a forced backward splitting.
A real emission can introduce a heavy incoming flavour of its own. The
real point stays in the radiative sample even when the shower subsequently
freezes that incoming leg.

#headingline[The contract with Pythia 8.318]
The interface supplies a state, a class and an evolution ceiling. The
shower respects the smaller of this ceiling and the directed dipole limits.
The validation driver uses a separate instance for real records with global
recoil disabled, since the explicit emission has already occurred.
Born records retain the first global recoil. Both instances generate a
unit-normalized continuation, with MPI, hadronisation, primordial transverse
momentum and QED radiation disabled in these tests.

The ceiling applies to the shower's evolution transverse momentum. A
final-state Durham distance can differ from that variable at finite
energy sharing. The physical transverse momentum of the recoiling
system can also exceed the scale of any one emission.

#panel[*What was checked.* For each of the six Δr samples on the next
pages, the driver checked the LHE tags, starts, flavours, momentum,
shower success and every accepted hard-system ISR and FSR scale. No
shower exceeded its assigned ceiling. This tests a boundary condition.
It does not identify the first-emission kernel with Pythia's law.]

#fine[#link(code + "write_event.f")[Event writer]  ·  #link(tests + "continuation/run.py")[Shower audit]  ·  #link(tests + "continuation/lhe_audit.py")[Independent record checks]]

#pagebreak()
#chapter("06", "All event classes", [How much negative weight remains?],
[Count every class on the same footing. Compare the signed and absolute integrals before looking at the signs of written events.]) <signs>

#headingline[Independent event files at 13 TeV]
#let signrow(name, key, local: false) = {
  let s = if local {"S0"} else {"S"}
  let h = if local {"W"} else {"H"}
  ([#name], count(key,s), count(key,h), count(key,"F"), count(key,"all"))
}
#table(columns: (1.15fr, 1.12fr, 1.20fr, .93fr, 1.28fr), align: (left,right,right,right,right),
  [Sample], [S or $S_0$], [H or $W$], [$F$], [All],
  ..signrow([Drell–Yan Δ],"dy_match"),
  ..signrow([Drell–Yan Δr],"dy_anchor",local:true),
  ..signrow([Higgs Δ],"higgs_match"),
  ..signrow([Higgs Δr],"higgs_anchor",local:true),
  ..signrow([Top pair Δ],"top_match"),
  ..signrow([Top pair Δr],"top_anchor",local:true))
#fine[Each entry gives negative / total events of both signs. The loop is
included in S. Higgs production has no empty record in this Δr sample.
Zero observed negatives in 100,000 trials gives a one-sided 95% upper
limit of 0.0030% under independent unweighting.]

#headingline[Before unweighting]
For each sample let $I$ denote the signed integral, and $J$ the integral
of the sum of the absolute values of the *final* records. The negative
fraction is $f_-=(J-I)/(2J)$. The last column estimates it directly from
generation proposals, including rejections and dividing out the local
unweighting bound. It resolves rare negative contributions more precisely.

#table(columns: (1.2fr,.94fr,.94fr,.92fr,1.45fr), align: (left,right,right,right,right),
 [Δr process], [$I$ (pb)], [$J$ (pb)], [$f_-$ (step 1)], [$f_-$ (all trials)],
 [Drell–Yan], [1,829.132], [1,832.895], [0.1027%], [0.1032 ± 0.0010%],
 [Higgs], [32.211778], [32.211785], [0.000011%], [(6.66 ± 0.84) × 10⁻⁶%],
 [Top pair], [673.54153], [673.58280], [0.00306%], [0.00255 ± 0.00027%])
#fine[The small step-1 differences use rounded run integrals. The trial
errors are conditional on the learned grids and channel normalizations.
The corresponding Δ step-1 estimates are 1.885%, 0.732% and 9.595%.]

#headingline[Why there can still be negative events]
A negative fluctuation of $A_l$ enters both the empty and radiative
weights. In top production about 82% of the negative mass lies on proposals
with a negative projected weight after taking out the real complement.
The absolute weight affected by saturation is about 0.018% of $J$.
The expected top fraction after saturation is still 0.00255%. A signed
real complement, for example from a negative PDF, is counted as well.

#fine[#link(data+"first_classes.csv")[Counts by class]  ·  #link(data+"first_signs.csv")[Proposal and saturation estimates]  ·  #link(data+"first_summary.csv")[Integrals, timings and seeds]]

#pagebreak()
#chapter("07", "Absolute signed predictions", [Recoil after the shower],
[Each bin is a signed cross section in pb. The two Δr runs differ in the technical floor. Neither prediction is rescaled to the Δ integral.]) <recoil>

#image("first_recoil.svg", width: 100%)
#fine[Markers correspond to bin integrals on a categorical horizontal axis.
The lower panels show the change divided by the central Δ value. The
bars use the error of the signed difference, including independent event
statistics and absolute normalization errors. Adjacent bins are correlated.]

#headingline[The first bin is sensitive to the handoff]
#table(columns: (1.28fr,1.07fr,.85fr,1.53fr,1.53fr), align: (left,right,right,right,right),
 [Process], [Bin (GeV)], [Δ (pb)], [Δr − Δ, 1 GeV], [Δr − Δ, 5 GeV],
 [Drell–Yan], [0–2], [241.34], [−78.37 ± 2.64], [+10.68 ± 2.88],
 [Higgs], [0–5], [2.292], [−0.539 ± 0.036], [−0.419 ± 0.036],
 [Top pair], [0–5], [24.84], [+3.87 ± 0.65], [+4.53 ± 0.65])

In Drell–Yan the direction of the change reverses. The generator's
first ISR step lacks Pythia's suppression at small transverse momentum.
Raising the floor lets Pythia handle a larger part of that region.
In Higgs production a deficit remains. In top production the excess
persists up to 20 GeV, with a compensating deficit at larger recoil.

#panel(warn:true)[*A change of floor cannot explain every difference.*
For top pairs at 100–150 GeV the 1 GeV prescription gives
54.31 pb against 62.22 pb for Δ, a difference of $-7.91 plus.minus
0.97$ pb. The finite parts of the matching and the subsequent
radiation both matter.]

#fine[#link(data+"first_bins.csv")[Signed bin contents]  ·  #link(data+"first_shifts.csv")[Changes and bound corrections]  ·  #link(data+"first_comparisons.csv")[Covariance tests]  ·  #link(data+"first_resolved.csv")[Integrated tails]]

#pagebreak()
#chapter("08", "Perturbative tests", [Testing the order of the change],
[The order of the transfer is a statement about the weight before unweighting. The accuracy of a measured distribution is a separate question.]) <accuracy>

#headingline[Expand at a fixed resolved point]
Write $a=alpha_s$, $B=a^b B_0$, $R_i=a^(b+1) R_(1 i)$,
$K_i=a k_(1 i)+O(a^2)$ and $A=B+a^(b+1) A_1+O(a^(b+2))$.
Let $T_i=a^(b+1) T_(1 i)+dots$. For the common survival law,
$ H_i^* &= a^(b+1)(T_(1 i) - B_0 k_(1 i))+O(a^(b+2)), \
  Pi_i K_i A &= a^(b+1) B_0 k_(1 i)+O(a^(b+2)), \
  W_i+F_i &= a^(b+1) R_(1 i)+O(a^(b+2)) . $
The same cancellation holds at fixed sampled coordinates after including
$Z_X$ and $1/g$. Relative to the original $D_i R_i-C_i^Delta$, the
leading transfer is $+C_i^Delta$ on the support where $D_i=1+O(a)$.
A reference table entry fixed to zero requires separate support accounting.

#headingline[An infrared-safe measurement]
A further emission on a resolved record costs one extra power. Using the
empty weight fixed by unitarity, the first two orders of the prediction
are the projected weight $N O_B$ plus
$⟨ R_i (O_(R,i)-O_B) ⟩$ over the resolved region. Unresolved
projection and sub-floor showering give cutoff power terms for sufficiently
smooth measurements. This argument requires consistent real and Born
selections. It need not hold uniformly at a generation-cut boundary.

#headingline[A direct check against the real matrix element]
For Drell–Yan above 30 GeV pair recoil, fix $alpha_s=0.118 lambda$ and
hold PDF grids fixed. The rate divided by $lambda$ is $243.5 plus.minus
3.5$ pb at $lambda=1/4$ and $244.8 plus.minus 4.2$ pb at $1/8$ before
showering. Independent integration of the real matrix element gives
$238.70 plus.minus 0.13$ pb at unit coupling multiplier. Two points
test the expected scale, with limited power to distinguish exponents.

#panel(warn:true)[*Logarithmic accuracy remains conditional.* A common
Sudakov exponentiates the chosen rate. The rate must also have the
correct singular coefficients. In particular, the bound $d$, the
$M_i/R_i$ limit, running and PDF evolution, and the ordering at the shower
handoff require scrutiny. A fixed-cut expansion alone cannot establish
leading-logarithmic accuracy.]

#pagebreak()
#chapter("09", "Reproduction", [Run the local construction],
[The following choices define the quoted benchmark. Regenerate the integration grids after changing the first-emission law.]) <reproduce>

#headingline[Run card]
#table(columns: (1.7fr,.70fr,2.18fr),
 [Parameter], [Setting], [Role],
 [#raw("deltar_mode")], [3], [Local first emission. Set 0 for the Δ control.],
 [#raw("deltar_kernel")], [1], [Positive native subtraction bounded by $r R_i$. Value 2 lifts the upper bound.],
 [#raw("deltar_ratio")], [1.5], [Limits $m_i/R_i$ and $R_i^s/m_i$ where defined.],
 [#raw("deltar_qcut")], [1 GeV], [Resolution floor. Also measured at 5 GeV.],
 [#raw("deltar_density")], [1], [Scales the Poisson proposal. Can affect $d$.],
 [#raw("deltar_running")], [True], [Use coupling and PDF evolution in $K$.],
 [#raw("deltar_run_hard")], [False], [True also multiplies $H^*$ by $L_i$.],
 [#raw("deltar_sudakov_remnant")], [True], [False removes survival from $F$ and its matching subtraction.])

Use #raw("mcatnlo_delta = True"), #raw("parton_shower = PYTHIA8"),
#raw("ickkw = 0") and nominal weights only. The Born is sampled without
spreading. The two beams have 6.5 TeV each. The hard process uses
#raw("nn23nlo") and five light flavours. The Drell–Yan sample requires
$m_(e^+ e^-) > 60$ GeV. The Higgs benchmark uses the heavy-top effective
interaction. The top pair is stable.

#headingline[Integration and event generation]
Use #raw("FKSExplicitSum"), #raw("MCVirtualInS") and
#raw("MCSubtractionAtFixedFlow"). Set #raw("MCExplicitKLSum") off.
Integrate ISR and FSR together with a single S copy and scalar event
generation. The examples fold $(xi,y,phi)$ by $(2,2,1)$ and use a factor
of two for the generation envelope on both sides. Sample the
absolute integral after combining the first emission. The mode-3 grid
marker rejects a different set of first-emission parameters at generation.

#headingline[Trace a result back to the calculation]
#grid(columns: (1fr,1fr), gutter: 6pt,
  refbody("01",tests+"generate.py",[Build the process and cards]),
  refbody("02",tests+"test_first.py",[Check the emission integrals]),
  refbody("03",tests+"signs.py",[Count signs and measure saturation]),
  refbody("04",tests+"continuation/run.py",[Shower each record once]),
  refbody("05",tests+"spectra.py",[Compute signed distributions]),
  refbody("06",tests+"archive.py",[Validate and archive the tables]))
#v(4pt)
#fine[#link(data+"first_inputs.csv")[Seeds, run settings and event hashes]   ·   #link(data+"first_summary.csv")[Generator and shower totals]   ·   #link(data+"first_signs.csv")[All-class sign accounting]]
