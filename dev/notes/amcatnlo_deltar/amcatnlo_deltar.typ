// Current measurement and preceding research programme.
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
#let updated = datetime(year: 2026, month: 12, day: 19, hour: 0, minute: 0, second: 0)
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
  if t.len() > 3 { nfmt(int(t.slice(0,-3))) + "," + t.slice(-3) } else { t }
}
#set document(title: "MC@NLO–Δr | Combining the hard weight and the first emission",
  description: "Local first-order cancellation, radiation folding and parton showers in MadGraph7", date: none)
#include "buffered_content.typ"
#pagebreak()
#set page(paper: "a4", margin: (top: 20mm, bottom: 18mm, left: 18.5mm, right: 18.5mm),
  header: [#link(<start>)[#kicker[MADGRAPH7]] #h(9pt) #fine[∕   NLO QCD and parton showers] #h(1fr) #fine[#mast  •  First emission]
    #v(3pt)#line(length: 100%, stroke: .6pt + rule)],
  footer: [#line(length: 100%, stroke: .6pt + rule)#v(3pt)
    #fine[Earlier studies  ·  19 Dec 2026   /   #link(<buffered>)[Current jet selections →]] #h(1fr)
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

#heading(level: 1)[MC\@NLO–Δr   #text(fill: teal)[∕]   Negative weights] <start>
#v(2pt)
#text(font: sans, size: 10.4pt, fill: muted)[Early four-process study  ·  $p p$ at 13 TeV  ·  #link(<campaign>)[Earlier survey in §59]]
#v(5pt)
#let front = tabledata("benchmarks")
#assert(front.len() == 20 and front.all(r=>int(r.V_events)==0))
#let nm(x) = if x == "" { "—" } else { nfmt(int(x)) }
#let fixed(x, places) = {
  let f = calc.pow(10, places)
  let n = int(calc.round(calc.abs(x)*f))
  str(calc.quo(n,f)) + "." + str(f + calc.rem(n,f)).slice(1)
}
#let pct(x, places: 3) = if x == "" { "—" } else { fixed(float(x), places) + "%" }
#let step(x) = {
  if x == "" { text(fill: muted)[—] } else {
    let d = float(x)
    let s = if d < -0.0005 { "−" } else if d >= 0.0005 { "+" } else { "" }
    text(fill: if s == "−" { teal } else if s == "+" { rust } else { muted },
      size: 8.3pt, weight: "semibold", s + fixed(d, 3))
  }
}
#let lines(a, b, bold: false) = {
  set par(leading: 3.0pt)
  text(size: 9.3pt, weight: if bold {"bold"} else {"regular"}, a)
  linebreak()
  text(size: 8.0pt, fill: muted, b)
}
#let classcols(r, tag) = {
  let nn = int(r.at(tag+"_events"))
  let neg = int(r.at(tag+"_neg"))
  let rate = r.at(tag+"_rate_pct")
  let all = int(r.all_events)
  let hshare = calc.round(100000 * int(r.H_events) / all) / 1000
  let share = if tag == "H" {hshare} else {100 - hshare}
  let p = if nn == 0 { "—" } else if neg == 0 { "0%" } else {
    pct(rate, places: if nn < 500 {1} else if float(rate) >= 1 {2} else {3})
  }
  (lines(pct(share), nfmt(nn)), lines(p, if nn>0 {nfmt(neg) + " neg."} else {[]}, bold: true),
   text(size: 8.6pt, fill: muted, pct(100 * neg / all)))
}
#let frontblock(key, title, subtitle) = {
  let rs = front.filter(x => x.process == key)
  let rate(m) = {
    let r = rs.find(x => x.method == m)
    assert(r != none)
    r.all_vs_equally_folded_Delta_pp
  }
  let out = (table.cell(colspan: 9, align:left, inset:(x: 4.6pt, y: 4.9pt), fill: rgb("#dcebed"),
    [#text(size:9.45pt, weight:"bold", fill:navy)[#title] #h(3pt) #text(size:8.05pt, fill:muted)[·  #subtitle] #h(1fr) #text(size:8.2pt, fill:ink)[Δr − Δ (pp)   #h(3pt) unfolded #step(rate("DeltaR")) #h(4pt) folded #step(rate("DeltaR_fold"))]]),)
  for (i,method) in ("MC@NLO","Delta","Delta_fold","DeltaR","DeltaR_fold").enumerate() {
    let lab = ("MC@NLO","MC@NLO–Δ","Δ + folding","MC@NLO–Δr","Δr + folding").at(i)
    let r = rs.find(r => r.method == method)
    assert(r != none and r.folding == (if i == 2 or i == 4 {"2 2 1"} else {"1 1 1"}))
    let col = lines(lab, r.folding.replace(" "," × "), bold: i >= 3)
    if i==3 { out += (table.hline(stroke: .6pt + rgb("#aac4c9")),) }
    let change = r.all_change_pp
    let label = ("","vs MC@NLO","vs Δ","vs Δ","vs Δr").at(i)
    let diff = if i == 0 { [—] } else {
      [#step(change) \ #text(size:7.2pt, fill:muted, label)]
    }
    out += (col,) + classcols(r, "H") + classcols(r, "S") + (
      lines(pct(r.all_rate_pct), nm(r.all_neg) + " / " + nm(r.all_events), bold:true), diff)
  }
  out
}
#{
  set par(leading: 2pt)
  let hd(a,b) = [#text(size:8.5pt)[#a] \ #text(size:7.55pt, weight:"regular")[#b]]
  table(
   columns:(1.41fr,1.04fr,.98fr,.89fr,1.04fr,.98fr,.89fr,1.37fr,.99fr),
   align:(left+horizon, right+horizon, right+horizon, right+horizon, right+horizon, right+horizon, right+horizon, right+horizon, right+horizon),
   inset:(x:2.9pt,y:3.65pt), stroke:none,
   fill:(x,y)=> if y==0 {navy} else if x >= 7 {if calc.even(y) {tint} else {rgb("#f3faf8")}} else if calc.even(y) {rgb("#f3f6f8")},
   hd("Method","Folding"),hd("H share","H count"),hd("Neg. H","% of H"),hd("H⁻ / N","% of all"),
   hd("S share","S count"),hd("Neg. S","% of S"),hd("S⁻ / N","% of all"),hd("All negative","Count / N"),hd("Change","pp"),
   ..frontblock("dy", [Drell–Yan], [Dilepton mass above 60 GeV]),
   ..frontblock("higgs", [Higgs production], [Heavy-top limit]),
   ..frontblock("top", [Top pair], [Stable tops]),
   ..frontblock("jet", [Drell–Yan + jet], [30 GeV jet cut]))
}
#v(4pt)
#block(inset: (x: 1.5pt, y: 0pt))[
  #set par(leading: 3.55pt, spacing: 5pt)
  #set text(font: sans, size: 9.1pt, fill: ink)
  *Classes.* $N$ counts both signs. In Δr, H combines the first emission $W$ and hard complement $F$.
  S becomes $S_0$ with no resolved emission above the floor (nominally 1 GeV). *Separate virtual records
  are zero throughout.* The loop enters S, or the projected weight feeding $W$ and $S_0$ in Δr.
  #v(3pt)
  *Reading the rates.* H⁻/$N$ and S⁻/$N$ add to the total before rounding. In folded Δr for Drell–Yan + jet,
  37 of 122 S events are negative (30.3%), just 0.123% of $N$. A dash means no events or no comparison.
  Each change uses the named baseline. The bands compare Δr and Δ at equal folding in $(xi,y,phi)$.
  #v(3pt)
  *Raw counts.* #link(<integrals>)[Accounting for unweighting bounds] raises the jet rates by 0.10–0.30 percentage points (pp).
  Shifts elsewhere are below 0.002 pp. All rows sum FKS sectors and loop helicities with Born spreading off.
  Zero of 100,000 gives a 95% upper limit of 0.003%. #link(<recoil>)[Shower checks follow.]
]
#v(3pt)
#fine[#link(data+"first_benchmarks.csv")[All counts and changes]   ·   #link(tests+"benchmark_signs.py")[Event audit]   ·   #link(<identity>)[Local cancellation]   ·   #link(<signs>)[$W$ and $F$ counts]   ·   #link(<integrals>)[Absolute integrals]   ·   #link(<fold32>)[32 folds]   ·   #link(<fx-counts>)[FxFx]]

#pagebreak()
#kicker[LOCAL CANCELLATION     /     THEORY AND IMPLEMENTATION]
#v(5pt)
#heading(level: 1)[#text(size: 30pt)[MC\@NLO–Δr]] <scope>
#text(font: sans, size: 14.1pt, fill: muted)[Local cancellation before event unweighting]
#v(5pt)

A real-emission configuration has two origins. It can be produced directly
by a hard event, or by the first branching of a Born event. The latter
contains a copy of the subtraction in the former. Adding the two weights
at the same kinematics lets the Born term cancel that subtraction *before*
MINT takes an absolute value. The combined event continues from the scale of that emission.

#panel[
  #kicker[THE CANCELLATION IN EQ. (49)]
  $ underbrace(Pi_i (T_i-B K_i), "hard") + underbrace(Pi_i K_i A, "first emission of S")
      = Pi_i T_i + Pi_i K_i (A-B) . $
  $A$ starts with the Born density $B$. The term $Pi_i B K_i$ moves at
  first order in $alpha_s$ relative to $B$. The remainder $Pi_i K_i (A-B)$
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

#headingline[What is gained at the same folding?]
#let bench(key, method) = front.find(r => r.process == key and r.method == method)
#let gain(key, folded) = {
  let delta = bench(key, if folded {"Delta_fold"} else {"Delta"})
  let local = bench(key, if folded {"DeltaR_fold"} else {"DeltaR"})
  let f = row => float(row.all_rate_pct) / 100
  pct(100*(1-((1-2*f(delta))/(1-2*f(local))) * ((1-2*f(delta))/(1-2*f(local)))), places:1)
}
#let groups = (("dy","Drell–Yan"),("higgs","Higgs"),("top","Top pair"),("jet","Drell–Yan + jet"))
#table(columns:(1.4fr,1fr,1.1fr,1.15fr,1.15fr), align:(left,right,right,right,right),
 [Cost of signs], [Δ unfolded], [Δr unfolded], [Saved unfolded], [Saved folded],
 ..groups.map(p => {
   let a = bench(p.first(), "Delta")
   let b = bench(p.first(), "DeltaR")
   (p.last(),pct(a.all_rate_pct), pct(b.all_rate_pct),
     gain(p.first(),false), gain(p.first(),true))
 }).flatten())
#fine[The first two rates count all negative records. For equal absolute event weights,
the sign penalty is $1/(1-2f_-)^2$. The last columns estimate the fraction of events
saved relative to Δ at the same folding for an inclusive count. The estimate excludes
generation cost. Gains for individual analysis bins can differ.]

#panel(warn: true)[*Physics status.* With the folded benchmark the rate changes by −32% below 2 GeV in Drell–Yan and by −24% and +16% below 5 GeV in Higgs and top production. With shower ordering, smooth ISR and the #link(<restoreplots>)[restored real term], these shifts are +2%, −13% and +2%. Shape differences persist. The #link(<offset>)[weak-coupling tests] identify a first-order offset in the top-pair reference.]

#v(3pt)
#grid(columns: (1fr,1fr), column-gutter: 5pt, row-gutter: 2pt,
 refbody("01–03", <identity>, [Derivation and QCD measure]),
 refbody("04–05", <sample>, [Sampling and shower interface]),
 refbody("06–09", <signs>, [Contributions and sign checks]),
 refbody("10–15", <points>, [Perturbative and infrared tests]),
 refbody("16–21", <dists>, [Differential cross sections]),
 refbody("22–25", <scale1>, [Shower scales and extra jets]),
 refbody("26–28", <bornpair>, [Sudakov and shower restart]),
 refbody("29–30", <direct>, [Independent rate predictions]),
 refbody("31–32", <betascan>, [Shower and threshold effects]),
 refbody("33–35", <offset>, [Reference at first order]),
 refbody("36–39", <large>, [Sudakov curvature and PDFs]),
 refbody("40–46", <compete>, [Recoil and perturbative checks]),
 refbody("47–49", <screening>, [Screening and shower inputs]),
 refbody("50–52", <restore>, [Restoration and independent repeats]),
 refbody("53–55", <inputmoves>, [Sensitivity to the shower inputs]),
 refbody("56–58", <fold32>, [Radiation folding and history sum]),
 refbody("59–61b", <campaign>, [Sign fractions, cost and clipping]),
 refbody("62–63c", <resolvedtree>, [Resolved rates and heavy-pair recoil]),
 refbody("64–67", <nested>, [Larger lattices and first branching]),
 refbody("68–69b", <budget>, [Efficiency for equal work]),
 refbody("70–72", <inputtest>, [PDF response and shower messages]),
 refbody("73–74", <supportbb>, [Heavy-quark emission and recoil]),
 refbody("75–79b", <gridrepeat>, [Grids, clipping and replication]),
 refbody("80–84f", <fx-note>, [Merged $W^+$, veto and jet spectra]))

#pagebreak()
#chapter("01", "From the toy model to QCD", [The weight that MINT must see],
[Use the same emission coordinate for the two origins. Keep the independent integration variable of S.]) <identity>

#headingline[The toy identity]
For a photon of energy $z$, let $x$ be the auxiliary S coordinate and
$S^Delta (x)=B+a s_1 (x)$. The first-emission density is
$Delta(z,1) a Q(z)/z$. Equations (43)–(49) of the model give
$ W(z,x) &= a/z Delta(z,1) [R(z)-B Q(z)] + a/z Delta(z,1) Q(z) S^Delta (x) \
         &= a/z Delta(z,1) R(z) + a^2/z Delta(z,1) Q(z) s_1 (x) . $
Equation (48) groups the real and counterterms into the finite S correction.
The cancellation above occurs at fixed $z,x$, without integrating over $x$.
It explains why a negative hard weight can lead to a positive combined event.

#headingline[The first step in a QCD Born configuration]
Fix the underlying Born state, its flavour and the discrete sampling labels.
Write $z$ for the radiation coordinates, $i$ for a real flavour and FKS map,
and $⟨ f ⟩ = sum_i integral dif z f_i (z)$. The positive rate
$K_i (z)$ has support above the resolution floor. All eligible maps compete,
$ Pi(t) = exp(-⟨ K_i 1_(q_i > t) ⟩), quad
   Pi_i = Pi(q_i), quad Pi_0 + ⟨ Pi_i K_i ⟩ = 1 . $
Here $Pi_0$ is the no-resolved-emission probability. The generator defines
$K_i$ and $Pi$ together. It cannot assume that an externally tabulated
Sudakov is the integral of its differential subtraction.

#headingline[Keep the whole signed measure]
Let $N$ be the projected NLO weight, and $F_i$ the separate real complement.
For the showered real target $T_i$, define
$ H_i^* = Pi_i (T_i-B K_i), quad A = N - ⟨ H_i^* + F_i ⟩ . $
Thus any change to the hard weight also changes the S weight. In particular,
$A=B+O(alpha_s^(b+1))$ for Born power $b$. With $W_i=H_i^*+Pi_i K_i A$,
the all-multiplicity version of Eq. (54) is
#panel[
  $ sigma[O] = Pi_0 A cal(U)_0 [O] +
    ⟨ W_i cal(U)_i [O] + F_i cal(U)_i^F [O] ⟩ . $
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
  $ W_i+F_i = Pi_i [ R_i + d(L_i-1)m_i + K_i (A-B) ] . $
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
benchmark uses the smaller of that ceiling and the directed dipole limits.
The real records have already emitted once and use local recoil. An empty
record with coloured final legs retains the first global recoil. The
validation driver uses separate instances to enforce these choices.

Production uses one instance. For a coloured Born, Pythia identifies a
real record by its additional parton. For a colour singlet, global recoil
is disabled throughout, since the empty record has no final QCD radiator.
With per-event seeds the two drivers gave identical emission records for
Drell–Yan, Higgs, top and jet test files. These parton-level tests disable MPI,
hadronisation, primordial transverse momentum and QED radiation.

The ceiling applies to the shower's evolution transverse momentum. A
final-state Durham distance can differ from that variable at finite
energy sharing. The physical transverse momentum of the recoiling
system can also exceed the scale of any one emission.

#panel[*What was checked.* The audit compares each accepted hard-system
branching with the event ceiling. The folded samples had no violations.
For the jet sample a private generation replay also reproduced all 30,000
events. It checks the scale at selection, before the mass adjustment
used to write the file. This distinction matters when reconstructing
the evolution scale from the final momenta.]

#headingline[Read the shower's scales]
The #link("https://github.com/ValentinHirschi/pythia8/blob/64df91be2111ff89a096d13fa120dbdc669309e0/examples/README-DeltaRProfile.md")[Pythia interface]
#raw("deltaRProfile(pythia)") reads both initialized Simple showers without
drawing an event. The #link(data+"first_profile.txt")[13 TeV record] gives ISR
$p_(T 0)=2$ GeV and ISR/FSR minima 0.2/0.5 GeV. The optional profile
run imports $p_(T 0)$ and the FSR minimum. MG7 retains its own coupling
and PDFs. A scale query alone cannot reproduce the shower kernel.

#fine[#link(code + "write_event.f")[Event writer]  ·  #link(tests + "continuation/run.py")[Shower audit]  ·  #link(tests + "continuation/mass_replay.py")[Mass replay]   ·   #link(tests+"continuation/production/README.md")[Recoil comparison]]

#pagebreak()
#chapter("06", "Composition", [Where do the remaining negatives sit?],
[The radiative class has two parts. Keeping them separate here reveals how much of the apparent gain comes from a change of denominator.]) <signs>

#headingline[Every Δr record before showering]
#let detailrow(r) = {
  let col(k) = [#nm(r.at(k+"_neg")) / #nm(r.at(k+"_events"))]
  let lab = groups.find(p=>p.first()==r.process).last()
  let fld = if r.method == "DeltaR" {"1 × 1 × 1"} else {"2 × 2 × 1"}
  (lab, fld, col("S"), col("W"), col("F"), col("all"))
}
#let rr = front.filter(r => r.method.starts-with("DeltaR"))
#table(columns: (1.32fr,.93fr,1.08fr,1.25fr,1.06fr,1.20fr),
 align:(left,left,right,right,right,right), inset:(x:3pt,y:5pt),
  [Process], [Folding], [Empty $S_0$], [Combined $W$], [Other $F$], [All records],
  ..rr.map(detailrow).flatten())
#fine[Each cell gives negative events / total events. A count of 0 / 0 means there were
no events of that class. No residual file or additional correction stream is required.]

#headingline[Measure the transfer before taking absolute values]
#let diag = tabledata("diagnostics")
#let prop = tabledata("proposals")
#let movement(r) = {
  let d(k) = float(diag.find(x=>x.export==r.tag and x.quantity==k).value)
  let w = prop.find(x=>x.export==r.tag and x.cls=="W" and x.quantity=="neg_share")
  let label = groups.find(x=>x.first()==r.process).last()
  (label, fixed(d("transfer_over_born"),3), pct(100*d("hstar_neg_over_born")),
    pct(100*d("hstar_neg_surviving"), places: if r.process=="jet" {1} else {3}),
    pct(100*float(w.value),places: if r.process=="higgs" {6} else if r.process=="top" {4} else {3}))
}
#table(columns:(1.46fr,1fr,1.08fr,1.04fr,1.07fr),align:(left,right,right,right,right),
  inset:(x:3.6pt,y:3.1pt),
  [Folded sample], [$(W-H^*)$ / $B$], [$(H^*)^(-)$ / $B$], [On $H^*<0$], [$W^(-)$ / $J$],
  ..rr.filter(r=>r.method=="DeltaR_fold").map(movement).flatten())
#fine[The entries are ratios of integrals. A minus superscript denotes the positive magnitude
of the negative part. “On $H^*<0$” gives the negative mass of $W$ on those marks divided by
the original negative mass of $H^*$. The last column includes *all* negative $W$ relative to
the all-class absolute integral $J$.]

#headingline[An emission can inherit a negative Born correction]
On each list, the signed projected factor $A_l$ multiplies both the empty
probability and every first-emission probability. A negative fluctuation
of $A_l$ can therefore survive in $W$ even when the first-order
subtraction has cancelled. A real complement with a negative parton
density also counts with its sign.

In folded Drell–Yan + jet, $F$ accounts for 11,429 of 30,000 events.
All 1,518 negative radiative records come from $W$. Its own negative
fraction is 8.23%. Including $F$ lowers the radiative fraction to 5.08%.
The other 37 negative events have no resolved emission.

#panel[*Why the generation cut matters.* Close to the 30 GeV threshold,
a projected Born jet can pass while the two-parton state fails. The
corresponding real weight vanishes. The subtraction on the projected
Born can still be large. Folding averages radiation at fixed Born
kinematics and cannot make a negative conditional mean positive.
These results use the same jet selection for every method.]

#fine[#link(data+"first_benchmarks.csv")[Disjoint counts and fractions]   ·   #link(data+"first_diagnostics.csv")[Hard terms and transfer]   ·   #link(data+"first_proposals.csv")[Proposal weights]   ·   #link(<integrals>)[Absolute integrals]]

#pagebreak()
#chapter("07", "Unweighting", [Check the absolute integral],
[The pre-unweighting estimate uses every final weight. The event estimate uses only the signs in the generated sample.]) <integrals>

For signed integral $I$ and absolute integral $J$, the negative fraction
is $f_-=(J-I)/(2 J)$. For Δr, $J$ integrates $abs(w_0)+sum abs(w)+sum abs(F)$.
In particular $abs(H^*)$ never enters as a separate event. “Trials” uses
all recorded generation proposals, including rejections, divided by the
local bound. The errors are conditional on the grids and channel integrals.

#let sg = tabledata("signs")
#let srow(r) = {
  let title = groups.find(p=>p.first()==r.process).last()
  let name = ("MC@NLO","Δ","Δ folded","Δr","Δr folded").at(("MC@NLO","Delta","Delta_fold","DeltaR","DeltaR_fold").position(m=>m==r.method))
  let trial = sg.find(a=>a.export==r.tag)
  let all = if trial==none or trial.negfrac_step2_fixed=="" {[—]} else {
    let v = 100*float(trial.negfrac_step2_fixed)
    let err = 100*float(trial.dnegfrac_step2_fixed)
    if v > 0 and v < .0001 {
      [(#fixed(v*1e6,2) ± #fixed(err*1e6,2))×10⁻⁶]
    } else {
      let d = if v < .01 {5} else if v < 1 {4} else {3}
      [#fixed(v,d) ± #fixed(err,d)]
    }
  }
  let pb = if r.process=="higgs" {5} else {2}
  (if r.method=="MC@NLO" {text(weight:"bold",title)} else {[]},name,
   fixed(float(r.I_pb),pb),fixed(float(r.J_pb),pb),
   fixed(float(r.step1_rate_pct),if float(r.step1_rate_pct) < .001 {6} else if float(r.step1_rate_pct) < .01 {5} else {3}),
   all,fixed(float(r.all_rate_pct),3),fixed(float(r.corrected_rate_pct),3))
}
#{
 set text(size:8.65pt)
 show table.cell: set text(size:8.65pt)
 table(columns: (1.35fr,1.01fr,.95fr,.95fr,.94fr,1.69fr,.84fr,.84fr), align: (left,left,right,right,right,right,right,right),
   inset:(x:2.2pt,y:3.25pt),
   [Process], [Method], [$I$ (pb)], [$J$ (pb)], [Step 1 %], [Trials %], [Raw %], [Adj. %],
   ..front.map(srow).flatten())
}
#fine[Step 1 uses integrals before display rounding. For a proposal of weight $f$ and bound $U$, MINT
accepts with probability $min(1, abs(f)/U)$. “Adj.” reweights each hit by $max(1,abs(f)/U)$ to diagnose
clipping at fixed channel allocation. “Raw” counts the actual events on page one.]

#panel(warn:true)[*The jet cut matters.* In folded Δr, 202 of 30,000 hits exceeded their bound.
Clipping removes an estimated 0.64% of the absolute weight. The corrected fraction is
$5.44 plus.minus 0.14$% against 5.18% raw. Rare large weights near the 30 GeV cut
make the sampling errors uncertain. Use the integrals to estimate the gain.]

#headingline[Keeping the same loop treatment]
All rows sum virtual helicities and put the finite loop in the ordinary
Born weight. With a separate loop residual and sampled helicities, an
independent Drell–Yan control had 7,249 negatives for MC\@NLO and 5,388
for Δ in 100,000 events each. Only 4 and 6 events, respectively, came
from the separate stream. The small differences from the first page do
not isolate a significant loop effect.

#fine[#link(data+"first_benchmarks.csv")[Integrals and counts]   ·   #link(data+"first_signs.csv")[Proposal estimates]   ·   #link(tests+"signs.py")[Sign and bound analysis]]

#pagebreak()
#chapter("08", "Reproduction", [Run the local construction],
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
#raw("MCSubtractionAtFixedFlow"). For these runs #raw("MCExplicitKLSum") is off. See #link(<foldpilots>)[§58] for the summed setup.
Integrate ISR and FSR together with a single S copy, scalar event
generation and #raw("MCSumVirtualHelicities") enabled. The five samples per process
use a factor of two for the generation envelope. Each change to the
first-emission settings or folds requires new integration grids.

In #link(tests+"generate.py")[the validation driver], select
#raw("--mode 0 --standard") for MC\@NLO, #raw("--mode 0") for Δ or
#raw("--mode 3") for Δr. Set #raw("--folds 1") for $(1,1,1)$ and
#raw("--folds 2") for $(2,2,1)$. For the jet benchmark also require
a $k_T$ jet with radius 0.7 and $p_T$ above 30 GeV. The complete
generation settings and input event hashes accompany the tables.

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

#pagebreak()
#chapter("09", "Choices in the first step", [Separating physics from sampling],
[These settings are independent tests of the law on page one. All variations require fresh grids. For a direct Pythia setting, #link(tests+"ir_profile.py")[import the initialized shower profile] with #raw("--ir-profile") and ordering 1 or 2.]) <options>

#headingline[Ordering and infrared treatment]
The table gives the suffix after #raw("deltar_") and the value used for
the five-method comparison wherever Δr is active.

#table(columns:(.92fr,.48fr,3.20fr),inset:(x:4.3pt,y:3.8pt),
 [Suffix], [Value], [Change when varied],
 [#raw("ordering")], [0], [1 uses Pythia's evolution momentum. 2 also limits the ISR complement restart to the emitted parton's beam $k_T$, subject to the floor.],
 [#raw("dipoles")], [True], [False releases tighter directed limits. All active lines start at the same event ceiling.],
 [#raw("pdf")], [True], [False retains the real and Born PDF scales in the hazard. The coupling can still run.],
 [#raw("pt0")], [0 GeV], [Use $rho=q^2/(q^2+p_(T 0)^2)$ for ISR and evaluate the running coupling at $sqrt(q^2+p_(T 0)^2)$ subject to the low-scale freeze.],
 [#raw("project")], [False], [True leaves the unresolved part $(1-rho)R_i^s$ on the Born. False returns this part to the explicit real complement.],
 [#raw("isr_restore")], [False], [Restore the smooth tail at the real momenta using two survival factors. Requires positive #raw("pt0"), #raw("project") off and survival on the complement.],
 [#raw("hf_guard")], [False], [Exclude ordinary histories below heavy-flavour thresholds. Keep resolved reals in the complement.],
 [#raw("born_scales")], [False], [In the running factor evaluate the Born powers of the coupling and spectator PDFs at Born scales.],
 [#raw("fsr_ptmin")], [0 GeV], [With ordering 1 or 2, project massive quark radiation below the shower's gluon threshold.])

#headingline[Integration and subtraction]
#table(columns:(.92fr,.48fr,3.20fr),inset:(x:4.3pt,y:3.8pt),
 [Suffix], [Value], [Change when varied],
 [#raw("isr_cover")], [False], [True extends the asymmetric ISR angular range if the numerical floor would cut into resolved radiation.],
 [#raw("screen")], [1], [2 allows a summed site rate up to two. 0 removes the bound. Both allow negative survival factors.],
 [#raw("ordered")], [False], [True charges a complement at $q_F$ only to outcomes with $q <= q_F$, including the empty one. Requires the Sudakov remnant.],
 [#raw("shared")], [0], [A positive $c$ integrates a fraction $g/(g+c)$ of the projected real minus counterterm and raw complement on the opposite list. This changes the estimator.])

#panel(warn:true)[*Accuracy of the variations.* Projection changes the
resolved real density already at first order. Its suppression at large
$q$ is a power in $p_(T 0)/q$, independent of the coupling expansion.
A signed, unbounded estimator can have enormous variance. The nominal
results use neither projection nor negative survival factors.]

#fine[#link(branch+"Template/NLO/Cards/run_card.dat")[Card template]   ·   #link(code+"deltar_first.f90")[Rate and ordering]   ·   #link(code+"deltar_local.f")[Transfer between integrals]   ·   #link(tests+"grid18_check.py")[Grid compatibility]]

#pagebreak()
#chapter("10", "Local test", [Does the subtraction actually cancel?],
[These checks use the intermediate weights inside the generator. They can distinguish local cancellation from an improvement in the final sign count.]) <points>

#headingline[Record both terms at the same point]
A mark is one candidate sector and flavour at a proposed radiation point.
For four channels we saved the Born deposit, real and MC terms, scales,
list probabilities, both independent debits and every final weight. Switching
the recorder on left the generated events and both MINT audits byte-identical.
The folded test uses the kernel of #link(<law>)[section 03] and a fixed hard
difference. In each list, the first-order coefficients satisfy
$ g_p U_(l p i) & = Z_X E_(l p i) (R_i^s - m_i) + O(a^(b+2)), \
  g_p P_(l p i) A_l & = Z_X m_i + O(a^(b+2)) . $
Here $E_(l p i) = 1 + O(a)$ is the realized survival against other sites.
In the first-order coefficient $d=1$. The negative term in $U$ cancels
on the same mark before a sign is assigned.

#table(columns:(1.19fr,1.25fr,1.15fr,1fr,.81fr,.93fr),
  align:(left,right,right,right,right,right),
  [Born channel], [Resolved], [$U_1 != 0$], [$U_1 < 0$], [$w_1 < 0$], [$Y/X$],
  [$u overline(u) -> e^+ e^-$], [139,543], [128,265], [45,200], [0], [0.999],
  [$g g -> H$], [923,693], [869,465], [616,329], [0], [1.005],
  [$g g -> t overline(t)$], [828,494], [746,121], [341,811], [0], [0.986],
  [$g u -> u e^+ e^-$], [1,428,817], [1,226,763], [482,283], [0], [1.021])
#fine[The subscript 1 denotes the coefficient of $a^(b+1)$. The last column compares
integrals of the leading shared real density on Poisson sites and ordinary folds
in separate integration tests. The largest difference is 1.10 standard errors.]

#panel[
  *1,485,623 negative hard coefficients, zero negative combined coefficients.*
  Among 3,320,547 resolved marks, 2,970,614 had a nonzero hard coefficient.
  The local cancellation held to $5.5 times 10^(-16)$ in the explicit
  subtraction test. The full weight replay differed by at most $1.2 times 10^(-16)$
  in the audit normalization.
]

#headingline[What the check can establish]
Scaling the coupling at fixed coordinates and recomputing both lists gives
$w/lambda-w_1=O(lambda)$ after the Born power is divided out. Removing the
next coefficient as well leaves an $O(lambda^3)$ residual in $w$. This tests
the implemented arithmetic. A missing region common to both integrations
would escape it. The independent real-emission calculation addresses that risk.

The test counts candidate marks without cross-section weights. The small jet
test uses a private integration grid. Its sign rate has no role in the
#link(<start>)[benchmark table]. At physical coupling, 99.4% of its negative $W$
mass sits on rows with $A_l<0$. There is no general positivity theorem.

#headingline[Checks on the optional controls]
A #link(tests+"pointwise/README_v9.md")[second replay] changes sharing,
the ordered subtraction and the massive gluon threshold. All nine
configurations pass the local cancellation test on their resolved
support. Sharing can lower fluctuations in the jet process and increase
them in top pairs. Projecting a massive gluon changes which real points
are resolved.

#fine[#link(tests+"pointwise/README.md")[Audit and normalization]   ·   #link(tests+"pointwise/pointwise.py")[Independent replay]   ·   #link(tests+"pointwise/test_pointwise.py")[Numerical checks]]

#pagebreak()
#chapter("11", "Perturbative tests", [Testing the order of the change],
[The order of the transfer is a statement about the weight before unweighting. The accuracy of a measured distribution is a separate question.]) <accuracy>

#headingline[Expand at a fixed resolved point]
Write $a=alpha_s$, $B=a^b B_0$, $R_i=a^(b+1) R_(1 i)$,
$K_i=a k_(1 i)+O(a^2)$ and $A=B+a^(b+1) A_1+O(a^(b+2))$.
Let $T_i=a^(b+1) T_(1 i)+dots$. For the common survival law,
$ H_i^* &= a^(b+1) (T_(1 i) - B_0 k_(1 i))+O(a^(b+2)), \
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

#headingline[A direct measurement of the leading real term]
Set $alpha_s=0.118 lambda$ throughout the matrix elements and the
shower. Keep the hard PDF grids, disable the additional first-step
evolution factors and use independent samples at $lambda=2^(-k)$.
At $p_T>30$ GeV, fit a line to $sigma/lambda^(b+1)$. Its intercept
should equal the real-only cross section at $lambda=1$. All entries
are in pb. The last two columns use the same events.

#let limits = tabledata("weak_limits")
#let wc = (("dy",[Drell–Yan],0),("higgs",[Higgs],2),("top",[Top pair],2))
#let at30(c,st,mode:"3") = limits.find(r=>r.process==c and r.mode==mode and r.stage==st and r.cut_GeV=="30" and r.degree=="1")
#let central(r) = [#fixed(float(r.intercept_pb),2) ± #fixed(float(r.error_pb),2)]
#let wrow(c) = {
 let r = at30(c.first(),"PS")
 let d = if c.first()=="higgs" {3} else {2}
 (c.at(1), str(c.last()), [2–#(int(r.n)+1)],fixed(float(r.real_pb),d),central(at30(c.first(),"LHE")),central(r))
}
#table(columns:(1.2fr,.36fr,.55fr,.92fr,1.25fr,1.25fr),align:(left,right,right,right,right,right),
 [Process], [$b$], [$k$], [Real only], [Δr at LHE], [Δr showered],
 ..wc.map(wrow).flatten())
#fine[Higgs production includes the coupling in the effective vertex.
The hard scale is $max(2 "GeV",H_T/2)$ on the real kinematics. Below
and throughout, errors refer to integration or sample statistics.]

#panel[*Higgs channel definition.* Both benchmark exports contain
$g g -> H g$ and the crossed quark–gluon channels. The independent
calculation also includes a finite $q overline(q) -> H g$ contribution.
It raises the 30 GeV coefficient from 8.887 to 8.905 pb and the 200 GeV
coefficient by 1.0%. The table compares identical channel sets.]

#fine[#link(tests+"real_control/RESULTS.md")[Tree cross sections]   ·   #link(tests+"real_control/higgs/RESULTS.md")[Higgs cross-checks]   ·   #link(data+"first_weak_limits.csv")[All cuts and fits]   ·   #link(tests+"weak_limit.py")[Fit code]]

#pagebreak()
#chapter("12", "Validation   /   Weak-coupling limit", [Does the differential shape approach the real?],
[Fit each recoil interval independently of the expected cross section. A common normalization error and the fixed-size sample correlate the resulting intercepts.]) <weak>

#image("first_weak.svg", width:100%)
#fine[Above, the signed showered rate above 30 GeV divided by $lambda^(b+1)$
and by the corresponding real coefficient. Open points are free linear
intercepts. Below, a joint fit in four disjoint bins. The last bin has
no upper cut. The dashed line is the independent prediction.]

#let shape = tabledata("weak_shape_tests").filter(r=>r.start=="30" and r.highest=="0.25")
#let tested(c,m,st,d) = {
 let r = shape.find(r=>r.process==c and r.mode==m and r.stage==st and r.degree==d)
 if r==none {return [—]}
 [#fixed(float(r.test_chi2),2)]
}
#let sfit(c) = {
 let stat(m,st:"PS",d:"1")=tested(c.first(),m,st,d)
 (c.at(1),stat("3",st:"LHE"),stat("3"),stat("3",d:"2"),stat("0"))
}
#table(columns:(1.25fr,1fr,1fr,1.15fr,1fr),align:(left,right,right,right,right),inset:(x:4pt,y:4pt),
 [Test $chi^2$], [Δr LHE], [Δr shower], [Δr quadratic], [Δ shower],
 ..wc.map(sfit).flatten())
#fine[Each intercept test has four degrees of freedom. For Higgs Δr,
the linear fit gives $chi^2=21.0$ for twelve degrees of freedom.
The quadratic intercept is sensitive to the sample. See the
#link(<direct>)[direct integrand test] and #link(<replication>)[independent repeats].]

#headingline[The reference has a separate first-order test]
In the Δ sample the residual at first order contains
$B K_"PS"-M$ when the table tends to unity. For the scan we take positive
table weights to the power $lambda$ and preserve exact zeros. PDF
evolution in the shower is not scaled. A change in PDF set, PDF scale or
the first-emission map can then survive the extrapolation.

#panel(warn:true)[*A measurable exception.* Above 30 GeV the top-pair Δ
intercept is #central(at30("top","PS",mode:"0")) pb, versus 488.91 pb
for the real. The Δr intercept is consistent with the real. Calling
the entire Δr–Δ difference higher order would miss this offset.]

#fine[#link(data+"first_weak_shape_tests.csv")[Fit quality and lower cuts]   ·   #link(data+"first_weak_shape_bins.csv")[Bin tests]   ·   #link(data+"first_weak_shape_cov.csv")[Covariance]   ·   #link(tests+"WEAK_SHAPES.md")[Statistical method]]

#pagebreak()
#chapter("13", "Validation   /   Singular radiation", [Two tests of the Sudakov exponent],
[The soft-collinear coefficient can be tested far into the singular limit. The fraction actually exponentiated at a few GeV is a different measurement.]) <loglimit>

#headingline[Does the coefficient approach the QCD value?]
Use $X=-ln x$ and $Y=-ln sqrt(y)$ in the regulated radiation chart.
For offsets $u,v>0$ from a point in this plane, integrate the triangle
$u+v<3$. In the double limit the density per massless leg is
$2 alpha_s C_i / pi$. Divide the integral by $9 alpha_s sum_i C_i / pi$
at $alpha_s=0.118$. The entries are ratios. The window number increases
toward the singular limit.

#let llrows = tabledata("loglimit").filter(r=>r.emitter=="all" and r.profile=="both" and float(r.width)==3)
#let channels = (("dy",[Drell–Yan]),("higgs",[Higgs]),("top",[Top beams]),("jetq",[$g u -> u ell^+ ell^-$]),("jetg",[$u overline(u) -> g ell^+ ell^-$]))
#let llrow(c) = {
 let arr = llrows.filter(r=>r.channel==c.first())
 assert(arr.len()==4)
 let deep = arr.at(3)
 (c.last(),..arr.map(r=>fixed(float(r.capped),5)),fixed(float(deep.real),5),fixed(float(deep.native),5))
}
#table(columns:(1.49fr,1fr,1fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right,right,right), inset:(x:3pt,y:4.6pt),
  [Channel], [$K_1$], [$K_2$], [$K_3$], [$K_4$], [Real 4], [MC 4],
  ..channels.map(llrow).flatten())
#fine[240 sampled Born points per channel. $K_j$ is the bounded rate in
window $j$. The last two columns evaluate the real and native subtraction
separately. The diagnostic removes the floor. Window 4 lies below the
physical cutoff and tests the limiting coefficient only.]

#headingline[How much of the running rate does the bound remove?]
#image("first_screen.svg", width:100%)
#fine[Fraction of the rate above the flavour floor moved out of the
exponent, with one standard error. The same sites test both intensities.
The reference rate uses the running coupling and evolved PDF ratio.]

Two independent sets of 460 Born coordinates per channel probe the full
radiation cube. In the $g u$ channel the final quark loses
$6.02 plus.minus 0.37$% at 1–2 GeV, falling to $0.29 plus.minus 0.11$%
at twice the density. The charm beam loses $6.13 plus.minus 0.43$%
in the Drell–Yan bin ending at 2.5 GeV. The resolved real remains in
$W+F$. The exponent changes in these bins.

Across all resolved scales and legs the losses are 0.17% in Drell–Yan,
0.004% in Higgs production, 0.08% for top pairs and 0.99% and 0.31% for the
two jet channels in table order. These rates describe sampled Born
coordinates, with flavours weighted locally. They cannot establish
logarithmic accuracy of a showered cross section.

#fine[#link(tests+"log_limit/README.md")[Regions, weighting and seeds]   ·   #link(data+"first_loglimit.csv")[Limiting coefficients]   ·   #link(data+"first_physical.csv")[Rates by scale and emitter]]

#pagebreak()
#chapter("14", "Validation   /   Infrared boundary", [What happens at very small scales?],
[The reference matching factor, the generator's no-emission probability and the subsequent shower have distinct infrared boundaries.]) <smallq>

#headingline[The reference matching table for a single colour line]
#image("first_lines.svg",width:100%)
#fine[The vertical axis is the table value at $q$ divided by its value at
the starting scale. I and F denote initial and final ends. Dipole mass
and start in GeV are (91.188, 45) for II quarks, (125, 62.5) for II gluons,
(110, 55) for light FI and (450, 150) for top. The shaded bands mark the
zero and interpolation regions.]

The reference implementation already has an analytic continuation.
Write $D(q)$ for the ratio above. It is zero for $q<=0.5$ GeV and
uses the tabulated function above 1.01 GeV. Between them it uses
$ D(q) = D(1.01) u^4/(u^4+(1-u)^4), quad
  u=(q-0.5)/(1.01-0.5) $
with scales in GeV. The light II quark therefore has $D=0.0590$ at
0.755 GeV, $0.1181$ at 1.01 GeV and $0.3021$ at 2 GeV. A zero at the
upper join keeps the entire interpolation at zero. The eight scanned
lines are bounded and monotone. These individual curves omit the other
lines, phase-space constraints and luminosity factors of an event.

#headingline[The combined no-emission probability in Δr]
At a fixed Born state, $K$ has no support below its effective floor.
Consequently $Pi(t)=Pi(q_0)$ for $t<=q_0$. Its plateau is the probability
of handing an empty state to the shower. Continuing that state below
$q_0$ multiplies the plateau by a *conditional* shower survival, evaluated
for the same state and start scales. Only then can one average over Born
configurations.

#panel[*A continuation must conserve probability.* Setting the plateau to
zero while keeping the resolved density fixed would discard $Pi_0 A$.
An analytic change below the floor belongs to the conditional shower.
It cannot repair a discrepancy already present above that floor.]

#fine[#link(tests+"infrared/table.py")[Direct table probe]   ·   #link(data+"first_infrared.csv")[All scale points]   ·   #link(code+"montecarlocounter.f")[Reference boundary function]]

#pagebreak()
#chapter("15", "Absolute signed predictions", [Recoil after the shower],
[The two Δr runs differ in the technical floor. Each curve shows the signed cross section per GeV with its own absolute normalization.]) <recoil>

#image("first_recoil.svg", width: 100%)
#fine[Dotted lines mark the change from a linear to a logarithmic axis. The
unbounded last bin is omitted. The lower panels show the signed difference
and its error divided by the central Δ rate. Errors include independent event
samples and absolute normalizations. Adjacent bins are correlated.]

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
#chapter("16", "Validation   /   Differential cross sections", [Recoil of the complete Born system],
[Compare MC\@NLO and the two folded benchmark samples. Following the #link("https://arxiv.org/abs/2002.12716")[MC\@NLO–Δ study], each upper panel gives the signed cross section in equal intervals of $log p_T$.]) <dists>

#image("first_born_pt.svg", width:100%)

#fine[The lower panels divide MC\@NLO (open squares) and folded Δr (dots) by folded Δ.
The tests include the full spectrum. Errors include the reference. The jet sample
includes the leading jet in the recoil and requires $p_(T,1)>30$ GeV after showering.]

#headingline[The sign of the shift changes with scale]
In Drell–Yan the folded Δr rate jumps from about half the reference
just below 1 GeV to 1.22 times the reference just above it. Higgs
production recovers more slowly. For top pairs the excess at a few GeV
turns into a deficit near 100 GeV. The jet sample has a much flatter
ratio. A common correction to all four spectra would miss these differences.

#table(columns: (1.5fr,1fr,1fr,1fr,1fr), align:(left,right,right,right,right), inset:4pt,
  [Below 0.25 GeV], [Drell–Yan], [Higgs], [Top pair], [Pair + jet],
  [Δ (pb)], [112.09], [0.0331], [1.22], [0.63],
  [Δr (pb)], [30.94], [0.0029], [0.40], [0.27])
#fine[These folded rates include zero recoil. #link(data+"first_dist_bins.csv")[All bins and uncertainties]   ·   #link(data+"first_dist_runs.csv")[Run records]   ·   #link(tests+"DISTRIBUTIONS.md")[Analysis and cuts]]

#pagebreak()
#chapter("17", "Validation   /   Born observables", [Rapidity is less sensitive to the first emission],
[These projections have support already at Born level. Migration in transverse momentum leaves a smaller change in the longitudinal motion of the hard system.]) <rapidities>

#image("first_rapidity.svg", width:100%)

#fine[The symbols and lines follow #link(<dists>)[the recoil comparison]. The numbers above the
panels compare the full folded Δr and Δ spectra, including the high-rapidity tail
outside the plot. For the jet sample the lepton pair is inclusive in shower jets.]

#headingline[How the absolute comparison works]
Each event contributes $+J$ or $-J$ in its bin and zero elsewhere,
with $J$ the integral of the absolute weight. We average these vectors
over all generated events. For each sample we add the covariance of the
mean to the normalization term $(delta J / J)^2 mu mu^T$, where $mu$ is
the vector of bin estimates. The test uses the sum of the two sample
covariances. The denominator is its numerical rank. No rate is fitted.
The largest deviation here is 23.2 for 14 degrees of freedom for Drell–Yan + jet.

#fine[The ratios share a denominator.
#link(data+"first_dist_tests.csv")[All one-dimensional tests]   ·   #link(data+"first_dist_bins.csv")[Statistical errors]]

#pagebreak()
#chapter("18", "Validation   /   Hard kinematics", [Mass, decay angle and top momentum],
[These observables test the line shape, spin information and hard kinematics independently of the total transverse momentum of the pair.]) <hardobs>

#image("first_hard.svg", width:100%)

#fine[The ratio points show MC\@NLO (open) and folded Δr (solid) divided by folded Δ.
Each heading reports the full folded Δr versus Δ test. The Collins–Soper axis follows
the pair's longitudinal momentum, with the angle measured for the negative lepton.]

#headingline[What passes this check]
The largest absolute pulls are 1.6 for the dilepton mass, 2.6 for the
angular distribution, 2.1 for the top-pair mass and 1.9 for the top
momentum. Several projections reuse the same events. A fluctuation in
one bin is therefore a poor test of a change of matching prescription.

The top-pair mass gives $chi^2=12.5$ for 15 degrees of freedom.
The same events give $392.8$ for 19 in pair recoil. Preserving
the hard scale and the inclusive cross section leaves considerable
freedom in how the shower distributes transverse momentum.

#fine[#link(data+"first_dist_tests.csv")[Full comparisons and largest pulls]   ·   #link(branch+"tests/validation/deltar/shower.cc")[Parton definitions]]

#pagebreak()
#chapter("19", "Validation   /   Event classes", [Where the signed cross section comes from],
[Top pairs, with folding. The coloured curves separate the input records by sign. The dark curve shows their signed sum after the shower. All curves use the same physical normalization within a sample.]) <signplots>

#image("first_top_classes.svg", width:100%)

#fine[The left column uses Δ and the right column uses Δr. Negative contributions
are shown in magnitude. A gap denotes zero events. The upper panels are linear through
20 GeV and logarithmic above it. The first bin includes all Born-like records.]

#headingline[A bin where the hard part is negative]
In the 800–950 GeV mass interval, folded Δ has 373 positive and 481
negative H records. The S sample contributes 3,362 positive and five
negative records. For Δr the same interval has 3,385 positive and one
negative $W$, plus 323 positive $F$. The standalone hard-event sign is
a poor guide to the sign of the complete prediction.

#panel[Only three negative $W$ records remain in 100,000 folded Δr events.
One is in each recoil bin starting at 0, 20 and 50 GeV. There are no
negative $S_0$ or $F$ records in this sample. These counts constrain
the weight distribution. They cannot establish shower accuracy.]

#fine[#link(data+"first_dist_signs.csv")[All counts by class, sign and bin]   ·   #link(<points>)[Cancellation before the absolute value]]

#pagebreak()
#chapter("20","Validation   /   Event classes",[Which negatives reach the second jet?],
[The upper row measures dilepton recoil in inclusive Drell–Yan. In the lower row the Born process already contains a jet, so a second jet probes the real-emission density.]) <dyclasses>

#image("first_dy_classes.svg",width:100%)
#fine[Folded benchmark. The dark curve sums all signs after showering. Other
curves show the magnitudes in each class before the shower. The upper axis
is linear through 10 GeV. A Born record cannot populate the second-jet bins.
The table below also includes the high-momentum overflow.]

#headingline[Negative weight reaching each cut]
#table(columns:(1.65fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4pt,
 [Absolute mass (pb)], [Δ input], [Δ shower], [Δr input], [Δr shower],
 [$p_T (ell^+ ell^-) > 10$ GeV], [13.265],[21.585],[1.081],[1.210],
 [$p_T (j_2)>10$ GeV], [30.819],[33.827],[5.964],[5.143],
 [$p_T (j_2)>30$ GeV], [2.861],[2.773],[0.065],[0.091])

Most of the remaining negative jet weight lies outside these bins.
Of 1,555 negative Δr records, 458 have a second jet above 10 GeV before the
shower, and 395 do afterwards. Only seven pass the tighter 30 GeV selection.
The shower changes which records pass the cut while preserving their signs.

#fine[#link(data+"first_dist_signs.csv")[Both stages by class and sign]   ·   #link(<signplots>)[Top-pair comparison]   ·   #link(<integrals>)[Unweighting bounds]]

#pagebreak()
#chapter("21", "Validation   /   Drell–Yan plus jet", [Is the jet threshold driving the comparison?],
[Generate above 30 GeV or 20 GeV with $k_T$ jets of radius 0.7. After showering, reconstruct anti-$k_T$ jets of radius 0.4 with $abs(y)<5$. The ratios compare folded Δr with folded Δ at the same generation cut.]) <boundary>

#image("first_jet_boundary.svg", width:100%)

#fine[The two upper plots include all events with the indicated jet above 10 GeV.
The shaded interval is below the nominal generation cut. For the two lower plots require
$p_(T,1)>30$ GeV. Dots use the 30 GeV generation cut and open squares use 20 GeV.]

#table(columns:(1.32fr,1fr,1fr,1fr,1fr),inset:4pt,align:(left,right,right,right,right),
  [Cross section (pb)], [Δ, 30], [Δr, 30], [Δ, 20], [Δr, 20],
  [$p_(T,1)>30$], [297.6 ± 1.5], [299.9 ± 1.3], [315.0 ± 2.2], [312.0 ± 1.7],
  [$p_(T,1)>40$], [203.6 ± 1.3], [206.9 ± 1.2], [206.5 ± 1.8], [205.6 ± 1.4])

Lowering the generation cut admits events that migrate above 30 GeV.
The selected rate rises by 5.9% for Δ and 4.0% for Δr. Requiring 40 GeV
reduces both effects to within 1.3 standard deviations. The recoil
comparison moves from $chi^2=14.1$ to $29.1$ for 17 bins. In the
20 GeV run Δr is 21% lower in the 0–2 GeV bin. This region remains
sensitive to the event selection and the shower.

#fine[#link(data+"first_lower_bins.csv")[20 GeV generation]   ·   #link(data+"first_lower_tests.csv")[Tests at 20 GeV]   ·   #link(data+"first_dist_bins.csv")[30 GeV generation]]

#pagebreak()
#chapter("22", "Validation   /   Starting-scale variation", [The leading jet and the shower scale],
[Repeat the Δ calculation with #raw("shower_scale_factor") set to 0.5, 1 and 2. At each scale regenerate the matched events, including the change in the MC subtraction and shower starting conditions.]) <scale1>

#image("first_jet1.svg", width:100%)

#fine[The band spans the three absolute predictions. The lower panels divide by central Δ.
Thin bars give sampling errors for both variations. Dots show Δr with ratio errors.
All jets use anti-$k_T$, $R=0.4$, $abs(y)<5$. The dotted line marks the 30 GeV generation cut.]

#headingline[Where this variation is informative]
In top production the leading-jet deficit around 100 GeV is comparable
to a change of shower start. In Higgs production at 20–25 GeV, both
variations go down from 2.78 pb to about 2.62 pb. The Δr result
goes up to $2.94 plus.minus 0.03$ pb. The envelope misses this shift.

#panel[*Interpretation.* A scale variation tests sensitivity to finite matching
and resummation terms. It cannot establish the order of a difference.
The first-order control uses #link(<weak>)[the independent real cross section].]

#fine[#link(data+"first_start_bins.csv")[Scale variation bins]   ·   #link(data+"first_start_runs.csv")[Normalizations]   ·   #link(code+"scale_module.f90")[Scale definitions]]

#pagebreak()
#chapter("23", "Validation   /   Additional radiation", [The second jet tests the continuation],
[For inclusive Drell–Yan, Higgs and top pairs, two resolved jets require a second emission. In the jet benchmark the first jet is already present at Born level.]) <scale2>

#image("first_jet2.svg", width:100%)

#fine[Same definitions as #link(<scale1>)[the leading-jet analysis]. Each entry is inclusive
in other jets. The plotted range ends earlier for samples with sparse high-momentum bins.]

#headingline[The size of a formally higher-order effect]
At 50–60 GeV in top production the bin falls from $21.64 plus.minus 0.45$
to $17.25 plus.minus 0.34$ pb. The two Δ variations give 16.13 and 26.79 pb.
Varying the starting scale can produce an effect this large. The
second-jet spectrum is only shower-accurate here.

In Higgs production the first bin gives 5.49 pb for Δr versus 5.29 pb
for Δ. As for the leading jet, both scale variations lower the rate.
The pattern motivates a direct test of the ordering variable and
the ceiling on a resolved event.

#fine[#link(data+"first_dist_extra.csv")[Jet counts at five thresholds]   ·   #link(data+"first_start_tests.csv")[Scale comparisons]   ·   #link(data+"first_dist_bins.csv")[All jet spectra]]

#pagebreak()
#chapter("24", "Validation   /   Inclusive and exclusive rates", [Counting beyond the first extra jet],
[Let $n$ count jets above threshold in excess of the Born multiplicity. Count each such jet once, then subtract one entry for every event with at least one extra jet.]) <extra>

$ X = integral n thin "d"sigma - sigma(n>=1)
    = integral max(n-1, 0) thin "d"sigma . $

#image("first_extra.svg", width:100%)

#fine[The vertical axis gives $X$. Points are separated horizontally for clarity.
For Drell–Yan + jet require a leading jet above 30 GeV, then count any additional
jets above the indicated threshold. All four comparisons use the folded samples.]

#headingline[At a jet threshold of 30 GeV]
#table(columns:(1.2fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4pt,
 [Rates (pb)], [Δ, $n>=1$], [Δr, $n>=1$], [Δ, $X$], [Δr, $X$],
 [Drell–Yan], [222.3 ± 2.0], [225.2 ± 1.9], [43.2 ± 1.1], [41.4 ± 1.1],
 [Higgs], [9.87 ± 0.05], [9.82 ± 0.05], [3.80 ± 0.05], [3.51 ± 0.05],
 [Top pair], [362.1 ± 1.8], [330.2 ± 1.4], [257.0 ± 2.2], [216.6 ± 1.8],
 [Pair + jet], [68.3 ± 0.8], [68.5 ± 0.9], [21.8 ± 0.6], [21.1 ± 0.7])

For top pairs the two effects differ. The first extra jet is 8.8% less
frequent and $X$ falls by 15.7%. The cross section with at least two
extra jets falls from 158.9 to 133.6 pb. A third jet contributes a second
entry to $X$, which explains why $X$ exceeds the two-jet event rate.

#fine[This test adapts the two-endpoint toy model, v018, Eqs. (82)–(86).
#link(data+"first_dist_extra.csv")[Thresholds, errors and clipping corrections]]

#pagebreak()
#chapter("25", "Validation   /   Order of additional radiation", [Does the multi-jet difference lose a power?],
[At fixed cuts, a single real parton can produce at most one extra jet. A first-order contribution to $X$ would signal an inconsistency. Both methods can still differ in the coefficient of the second emission.]) <extraorder>

#image("first_extra_limit.svg", width:100%)

#fine[Jet threshold 10 GeV. Divide rates by $lambda^(b+1)$.
Above, $X$ for Δ (open squares) and Δr (dots). Below, Δr minus Δ for $sigma(n>=1)$
(orange squares) and $X$ (green dots). Lines are free linear fits.
Diamonds show their intercepts with statistical errors.]

#headingline[The first jet and the rest behave differently]
#let xf = tabledata("weak_extra_tests").filter(r=>r.mode=="3-0")
#let xint(p,kind,d:"1") = {
  let a=xf.find(r=>r.process==p and r.observable==kind and r.degree==d)
  if a==none {return [—]}
  [#if float(a.intercept_pb) < 0 { [−] }#fixed(float(a.intercept_pb),3) ± #fixed(float(a.error_pb),3)]
}
#table(columns:(1fr,1.23fr,1.13fr,1.14fr),inset:4pt,align:(left,right,right,right),
 [Intercept (pb)], [$n>=1$, linear], [$X$, linear], [$X$, quadratic],
 ..wc.map(c=>(c.at(1),xint(c.first(),"at_least_one"),xint(c.first(),"further"),xint(c.first(),"further",d:"2"))).flatten())

The linear and quadratic fits to the *difference* in $X$ are compatible
with zero at first order. Higgs production shows curvature in the
individual rates. The linear Δr fit gives $chi^2=14.0$ for three degrees of
freedom. For top pairs the one-jet difference has a clear nonzero
intercept. The reference shower and subtraction must be tested separately.

#fine[#link(data+"first_weak_extra.csv")[Coupling scan]   ·   #link(data+"first_weak_extra_tests.csv")[Extrapolations]   ·   #link(tests+"weak_extra.py")[Eventwise subtraction]]

#pagebreak()
#chapter("26","Validation   /   Paired Born showers", [The probability of no emission],
[Repeat the Pythia shower on the exact momenta and colours used by the two MG lists. An empty trial contributes to survival at every scale.]) <bornpair>

#image("first_paired.svg",width:100%)
#fine[Above, survival averaged over the indicated number of Born events. Below,
the damped result with continuation minus Pythia, in percentage points.
The horizontal scale is linear up to 1 GeV and logarithmic above it.]

#headingline[What is being compared?]
Unweight positive Born terms alone and keep the directed S starting
scales for the selected Born carrier. The two lists still run on each
draw. Their survival enters the analysis, never the selection. This
isolates the radiation law from the hard difference, the complement and
the virtual term. In a full Δ event the other S terms can affect which
sector supplies the starting scale.

The dashed curve orders the marks in evolution $p_T$ without ISR damping. For the dotted
curve, also multiply the ISR hazard by $t^2/(t^2+p_(T 0)^2)$ and evaluate
the running coupling at $sqrt(t^2+p_(T 0)^2)$, subject to the 2 GeV freeze.
Use $p_(T 0)=2$ GeV from the shower. Both curves are constant below the
Born-dependent cutoff. The green curve includes further showering of the
empty state. The optional massive-leg cut is off in MG. Pythia applies its own threshold.

#let psdata=tabledata("survival")
#let psrec(p,t,group:"all")=psdata.find(r=>r.process==p and r.subset==group and float(r.t_GeV)==t)
#let psval(r,k)=pct(100*float(r.at(k)))
#let psone(c) = {
  let r = psrec(c.first(),1)
  (c.at(1),..("q","t","damp","shower_damp","py_t").map(k=>psval(r,k)))
}
#table(columns:(1.1fr,1fr,1fr,1fr,1.1fr,1fr),align:(left,right,right,right,right,right),inset:4pt,
 [At 1 GeV], [MG, $q$], [MG, $t$], [Damped], [With shower], [Pythia, $t$],
 ..wc.map(psone).flatten())
#fine[Only the first column of probabilities uses the benchmark beam-$k_T$
or Durham variable $q$. It is a separate diagnostic. The four $t$ columns
use the same ordering. These probabilities do not predict the vector recoil directly.]

#v(4pt)
#fine[#link(data+"first_survival.csv")[All scales and flavours]   ·   #link(data+"first_survival_runs.csv")[Input checks]   ·   #link(tests+"sudakov/README.md")[Paired protocol]]

#pagebreak()
#chapter("27","Validation   /   Small-scale limit", [Would a different restart fix the deficit?],
[At each Born point, separate the probability of arriving at the infrared boundary from the conditional evolution after reaching it.]) <restart>

#let prs=tabledata("survival_runs")
#let pn(k)=int(prs.at(0).at(k))
Write $t_c$ for the effective cutoff on this row. Let $G(t)$ be the
damped MG survival, $P(t)$ the Pythia survival from the original Born
start and $C(t)$ the Pythia survival from the capped empty state.
For $z=max(t,t_c)$, $G(t)=G(z)$, and
$ G(t) C(t) - P(t)
   = underbrace((G(z)-P(z)) C(t), "rate above the boundary")
    + underbrace(P(z) C(t) - P(t), "restart") . $
The second term is identically zero above the cutoff. Below it, this
tests whether restarting a surviving Born event gives the same result
as evolving from its original scale. Form the products before averaging.

#image("first_restart.svg",width:100%)
#fine[The points use #pn("nref") independent Pythia showers from each Born
start and #pn("ncont") from each capped start. One Born event with all its
replicas is one independent observation. Offsets separate coincident points.]

#let psdiff(r,k) = {
 let x=100*float(r.at(k))
 let y=100*float(r.at(k+"_se"))
 [#if x < 0 {[−]} else {[#sym.plus]}#fixed(x,3) ± #fixed(y,3)]
}
#let pszero(c)={
 let r=psrec(c.first(),0)
 (c.at(1),psval(r,"py_t"),psval(r,"shower_damp"),psdiff(r,"rate_part"),psdiff(r,"restart_part"))
}
#table(columns:(1.02fr,.87fr,.91fr,1.26fr,1.26fr),align:(left,right,right,right,right),inset:4pt,
 [At zero], [Pythia], [MG + shower], [Rate (pp)], [Restart (pp)],
 ..wc.map(pszero).flatten())

#headingline[Which part is sensitive to the cutoff?]
Incoming charm and bottom raise $t_c$ to 2.12 and 6.79 GeV. For Drell–Yan
both heavy flavours have a nonzero MG plateau. After the forced backward
splitting, neither sample has an empty shower at 1 GeV. In the light-quark
sample the difference there is #psdiff(psrec("dy",1,group:"light"),"change_damp") pp.

#panel[*Above the cutoff.* At 50 GeV the top-pair survival difference is
#psdiff(psrec("top",50),"change_damp") pp. The generator emits less often
above this scale. A change restricted to the infrared continuation leaves
this difference intact. The test gives no reason to remove the plateau.]

#fine[#link(<smallq>)[Single-line interpolation]   ·   #link(tests+"sudakov/survival.py")[Eventwise decomposition]   ·   #link(data+"first_survival.csv")[Measurements and paired errors]]

#pagebreak()
#chapter("28","Validation   /   Infrared inputs",[How much does the shower tune matter?],
[Keep the Born event and its starting scales fixed. Change either the ISR regulator, the shower PDF, or the PDF together with the running coupling.]) <irinputs>

#image("first_ir_inputs.svg",width:100%)
#fine[Change in the probability of no first emission above $t$, relative to
the same nominal Pythia shower in both rows. Each of the three alternative
showers uses #pn("controls") independent replicas per Born event. Errors
are paired by Born event. Vertical scales differ by panel.]

#headingline[The infrared regulator changes a resolved rate]
Pythia multiplies the ISR rate by $t^2/(t^2+p_(T 0)^2)$ and evaluates
$alpha_s$ at $sqrt(t^2+p_(T 0)^2)$. Lowering $p_(T 0)$ from 2 to 0.5 GeV increases the rate,
so fewer events have an empty shower above 1 GeV. In Drell–Yan the
survival falls from #psval(psrec("dy",1),"py_t") to
#psval(psrec("dy",1),"p05"). MG without that damping gives
#psval(psrec("dy",1),"shower_t") after continuation.
This effect extends above the lower cutoff. Changing the curve below 1 GeV cannot reproduce it.

#let variantone(c) = {
 let r = psrec(c.first(),1)
 (c.at(1),..("py_t","pdf15","nlo","shower_damp").map(k=>psval(r,k)),psdiff(r,"damp_minus_nlo"))
}
#table(columns:(1.14fr,.93fr,.93fr,.93fr,1fr,1.5fr),align:(left,right,right,right,right,right),inset:4pt,
 [At 1 GeV], [Nominal], [NLO PDF], [Both], [MG + PS], [MG − both (pp)],
 ..wc.map(variantone).flatten())
#fine[Nominal uses Pythia set 13 and one-loop running with $alpha_s (m_Z)=0.118$.
The PDF control uses set 15. “Both” also uses two-loop running at 0.119.
All four columns keep $p_(T 0)=2$ GeV.]

#panel[*What survives the change?* The PDF alone increases Drell–Yan survival and
decreases Higgs survival. The top-pair discrepancy around 30 GeV is much larger
than any of the three shower changes. It needs a test of the radiation kernel at
those scales.]

#fine[#link(data+"first_survival.csv")[All variations and paired errors]   ·   #link(tests+"sudakov/py_first.cc")[Shower recorder]   ·   #link(<bornpair>)[Born experiment]]

#pagebreak()
#chapter("29","Validation   /   Higgs recoil", [A direct test of the extra power],
[Subtract the leading term inside each integration draw. The difference keeps its precision as the coupling shrinks.]) <direct>

#image("first_weighted.svg",width:100%)
#fine[Each point uses 200,000 new MINT draws. The dashed lines are proportional to
$lambda$ and pass through the smallest-coupling points. The right panel gives the
sum above 30 GeV. It remains finite as the coupling decreases.]

#headingline[What the integration measures]
Let $Y$ denote the leading real estimate on the two lists, formed from
the Born weight and the real part assigned to the first emission. Let
$F_0$ be the real complement on the ordinary folds before survival, and
$R_X$ the resolved real on those folds. All terms include the bin selection.
With fixed couplings and evolution factors set to one, form
$ C = (Y+F_0-R_X)/lambda^3, quad
  D = ((W-Y)+(F-F_0))/lambda^3 . $
The two integrations of the same real should give $⟨ C ⟩=0$.
The four-bin tests of this condition range from $chi^2=0.94$ to 5.66 for
four degrees of freedom. A first-order mismatch in the resolved sum
could leave a constant in $D$. The data instead give a stable $D/lambda$.

#let wdrows=tabledata("weighted_bins").filter(r=>r.spectrum=="cuts" and r.low=="30")
#let wcell(r,k,n)=[#fixed(float(r.at(k)),n) ± #fixed(float(r.at(k+"_se")),n)]
#table(columns:(.50fr,1fr,1fr,1fr), align:(left,right,right,right), inset:3.6pt,
 [$lambda$], [$R_X/lambda^3$], [$(Y+F_0)/lambda^3$], [$D/lambda$],
 ..wdrows.map(r=>([1/#calc.pow(2,int(r.level))],wcell(r,"rx",3),wcell(r,"first",3),wcell(r,"coef",3))).flatten())
#fine[All rates in pb above 30 GeV. The independent real coefficient is
8.88737 ± 0.00052 pb. At $lambda=1/64$, the two pieces in $D$ are
+0.04662 and −0.00059 pb. The covariance includes their common Born point,
folds and both radiation lists.]

#fine[#link(tests+"integrand/README.md")[MINT measurement]   ·   #link(data+"first_weighted_bins.csv")[Rates]   ·   #link(data+"first_weighted_cov.csv")[Covariance]   ·   #link(data+"first_weighted_tests.csv")[Independent tests]]

#pagebreak()
#chapter("30","Validation   /   Statistical stability",[Repeating the Higgs measurement],
[The first Higgs sample gave a poor quadratic extrapolation. New hard events and independent showers test whether the same discrepancy recurs.]) <replication>

#image("first_replica.svg",width:100%)
#fine[For each recoil bin, compare the signed event rate divided by
$lambda^3$ with $R_"independent"+⟨ D ⟩$. This prediction
uses separate integration draws at the same coupling. The vertical axis
is the difference in units of the combined statistical error. The pooled
point shares both inputs.]

#headingline[Separate a sampling fluctuation from a shift in the mean]
At $lambda=1/16,1/32,1/64$, the second runs contribute 260,000,
325,000 and 550,000 new events. The three comparisons of showered
shapes between seeds give a combined $chi^2=16.83$ for twelve degrees
of freedom. Pooling each pair by its number of generated events gives
$chi^2=20.63$ for twenty degrees of freedom against the finite-coupling
prediction *before* showering. This accounts for the same independent
tree integral appearing in all five predictions.

#let reread=tabledata("replica_fits").filter(r=>r.highest=="0.25")
#let retest(key,st,d) = {
 let r=reread.find(r=>r.sample==key and r.stage==st and r.degree==d)
 [#fixed(float(r.test_chi2),2)]
}
#let variants=(("first",[Initial]),("replacement",[New small-$lambda$ runs]),("both",[Pooled]))
#table(columns:(1.62fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4pt,
 [Input], [LHE linear], [LHE quad.], [PS linear], [PS quad.],
 ..variants.map(v=>(v.last(),retest(v.first(),"LHE","1"),retest(v.first(),"LHE","2"),retest(v.first(),"PS","1"),retest(v.first(),"PS","2"))).flatten())

#fine[Each entry tests four extrapolated bins against the real coefficient.
The two largest couplings are common. The three rows are correlated.
The pooled linear and quadratic shower fits themselves give
$chi^2=17.14\/12$ and $10.80\/8$.]

#panel[*Interpretation.* The large quadratic discrepancy does not recur.
The direct integration on the preceding page tests the power without
choosing a polynomial. These tests cover hard recoil. They leave
the small-recoil Sudakov behaviour as a separate question.]

#fine[#link(data+"first_replica_inputs.csv")[Repeat samples]   ·   #link(data+"first_replica_tests.csv")[Finite-coupling tests]   ·   #link(data+"first_replica_fits.csv")[Extrapolations]   ·   #link(tests+"integrand/repeats.py")[Pooling and fit code]]

#pagebreak()
#chapter("31","Validation   /   Shower coupling",[Isolating the effect of the continuation],
[Freeze the Δr hard events at $lambda=1/4$. Change only the coupling of the subsequent Pythia shower, setting $alpha_s^"PS"=0.118 beta$. Count crossings of the 30 GeV recoil cut in both directions.]) <betascan>

#image("first_shower_scan.svg",width:100%)
#fine[Upper panels use logarithmic axes. Each crossing counts with its absolute weight.
Lower panels use linear axes and the signed change. Each panel uses the corresponding
independent real coefficient $R$ above 30 GeV as its reference. The fits in blue allow a free intercept.]

#headingline[Shower fluctuations and hard-event statistics]
For each of 110,000 hard events per process, average ten showers in Drell–Yan and
Higgs production and eleven for top pairs. Reuse the seeds across $beta$.
With $d=bold(1)_(p_T^"PS">30)-bold(1)_(p_T^"LHE">30)$, measure
$sum abs(w d)$ and $sum w d$, divided by $lambda^(b+1)$.
The fit uses the covariance across all seven couplings, grouping by hard
event. Counting each shower as independent would underestimate the error.

#let bf=tabledata("replay_fixed").filter(r=> r.cut=="30")
#let bstat(p,m,d,k) = {
 let r=bf.find(r=>r.process==p and r.measure==m and r.degree==d)
 float(r.at(k))
}
#let brate(p) = {
 let c=(m,d)=>fixed(bstat(p.first(),m,d,"chi2"),1)
 let z=k=>bstat(p.first(),"net","1",k)
 let q=if p.first()=="higgs" {5} else {3}
 (p.at(1), c("absolute","1"), c("absolute","2"), c("net","1"),
   [#if z("intercept") < 0 {[−]}#fixed(calc.abs(z("intercept")),q) ± #fixed(z("se"),q)])
}
#table(columns:(1.18fr,1fr,1fr,1fr,1.57fr),inset:4pt,align:(left,right,right,right,right),
 [Fit $chi^2$], [All, linear], [All, quad.], [Net, linear], [Net intercept (pb)],
 ..wc.map(brate).flatten())
#fine[Five degrees of freedom for the linear fit and four for the quadratic.
At the smallest $beta$ the lower error bars for the two single-count bins
extend below the displayed logarithmic range.]

#panel[The net effect is consistent with a term linear in the shower coupling and
a zero intercept. The total amount crossing the cut shows curvature and retains
a small contribution at the weakest coupling. Its origin can be identified event by event.]

#fine[#link(data+"first_replay_rates.csv")[Rates]   ·   #link(data+"first_replay_cov.csv")[Covariance]   ·   #link(data+"first_replay_fixed.csv")[Fixed hard sample]   ·   #link(data+"first_replay_joint.csv")[Joint scan]   ·   #link(tests+"continuation/reco_statistics.py")[Fit code]]

#pagebreak()
#chapter("32","Validation   /   Heavy quarks",[What moves when the coupling is tiny?],
[At $beta=2^(-15)$ the shower still has to supply incoming charm and bottom quarks. The resulting recoil can move an event across a cut even when ordinary radiation is rare.]) <threshold>

#image("first_thresholds.svg",width:100%)
#fine[Only histories consisting entirely of forced conversions enter the plot.
The two transfer rates use signed event weights. The net change is their difference.
Rates use the normalization of the previous page with $R$ evaluated above each cut.
The four cuts share events. Errors are statistical.]

#headingline[Account for every crossing]
Repeat the same shower with the ISR and FSR branching counts recorded.
Every original bin, sign and shower classification is recovered. The sample
below requires at least one conversion and exactly as many ISR branchings as
conversions, with no other radiation.

#let thr=tabledata("threshold_motion").filter(r=>r.cut=="30")
#let ths=tabledata("threshold_starts")
#let throw(c) = {
 let r=thr.find(r=>r.process==c.first())
 let t=ths.find(r=>r.process==c.first())
 (c.at(1),[#r.only_threshold / #r.transitions],nfmt(int(t.pure_showers)),
   fixed(float(t.q50),2),fixed(float(t.q99),2),fixed(float(t.max_over_mass),3))
}
#table(columns:(1.13fr,1.2fr,1fr,.8fr,.8fr,1.27fr),align:(left,right,right,right,right,right),inset:4pt,
 [Process], [At 30 GeV], [Showers], [Median], [99th pct.], [Max. ratio],
 ..wc.map(throw).flatten())
#fine[Second column gives pure conversion crossings over all crossings.
The remaining columns cover every pure conversion history, including events that stay
in their bin. Quantiles refer to $abs(delta p_T)$ in GeV. The ratio divides that
shift by the sum of the converted quark masses in each shower.]

#headingline[Why the limit is different]
For a heavy quark $Q$, the backward evolution near threshold samples
$dif t^2/t^2$ over $m_Q^2 <= t^2 <= 2m_Q^2$. With a fixed coupling,
the branching probability conditional on supplying that quark has no
overall factor of $alpha_s$. In the global ISR recoil map the branch
transverse momentum satisfies
$ p_(T,"corr")^2=t^2-m_Q^2-z (Q^2 (Q^2+m_Q^2))/m_"dip"^2 <= m_Q^2 . $
Here $Q^2$ is the spacelike virtuality in magnitude. The last column tests
the observed hard-system displacement separately.

#panel[*Consequence.* These are mass-scale recoils. At 30 GeV they account for
nearly all crossings in the weakest shower. In Drell–Yan the net effect grows from
$-0.048 plus.minus 0.069$% of $R$ at 30 GeV to $+0.187 plus.minus 0.046$% at 10 GeV.]

#fine[#link(data+"first_threshold_motion.csv")[Signed transfers]   ·   #link(data+"first_threshold_starts.csv")[Recoil quantiles]   ·   #link(tests+"continuation/threshold_motion.py")[Event checks]   ·   #link("https://github.com/ValentinHirschi/pythia8/blob/64df91be2111ff89a096d13fa120dbdc669309e0/src/SimpleSpaceShower.cc#L1557")[Threshold implementation]]

#pagebreak()
#chapter("33","Validation   /   A first-order prediction for Δ", [Why the reference can miss the real],
[At fixed recoil above the cutoff, the reference contains the shower's first emission on the Born sample. Measure this term separately from the subtraction.]) <offset>

#headingline[Two measurements before the extrapolation]
Set $H_1$ to the Δ hard coefficient with the table replaced by one on
its nonzero support. Integrate $R$ and $M$ directly in the native
channels. The discarded zero-support term is negligible for these cuts.
Separately, take 400,000 Born events per process. Record and veto
each would-be Pythia emission, restoring the recoil state on every veto.
Integrating the first-emission rate over the measured S start distribution
gives $B K_"PS"$. The prediction in the fixed-PDF scan is
$ lim_(lambda -> 0) (sigma_Delta)/(lambda^(b+1)) = H_1 + B K_"PS",
  quad H_1 = R-M . $

#let resp=tabledata("response_cuts")
#let rc(p,cut:"30")=resp.find(r=>r.process==p and r.cut==cut)
#table(columns:(1.04fr,.72fr,.69fr,.72fr,1.18fr,1.18fr),align:(left,right,right,right,right,right),inset:3.6pt,
 [Above 30 GeV], [$R$], [$M$], [$H_1$], [$B K_"PS"$], [Predicted Δ],
 ..wc.map(v=>{
  let r=rc(v.first())
  let n=if v.first()=="higgs" {3} else {2}
  (v.at(1),fixed(float(r.tree),n),fixed(float(r.M),n),fixed(float(r.H),n),
    wcell(r,"p13",n),wcell(r,"ref",n))
 }).flatten())
#fine[Units of pb. The independent $R$ and the real component in $H_1$
have different Monte Carlo errors. Only the latter is used to construct $H_1$.]

#image("first_response.svg",width:100%)
#fine[Each point is a free intercept of the signed Δr minus Δ cross section
divided by $lambda^(b+1)$ in that interval. Orange bands predict the difference
from the measured coefficients, including the uncertainty on the S start law.]

#panel[*Top pairs.* For four bins the linear intercept of Δ relative to
the tree gives $chi^2=79.7$. Relative to $H_1+B K_"PS"$ it gives 6.2.
For the Δr minus Δ difference the test improves from 46.0 against zero
to 2.7 against the prediction. The quadratic fits have larger errors.]

#fine[#link(data+"first_response_bins.csv")[Bin coefficients]   ·   #link(data+"first_response_tests.csv")[Correlated tests]   ·   #link(tests+"hard_limit/README.md")[Hard measurement]   ·   #link(tests+"born_response/COMPARISON.md")[Born response]]

#pagebreak()
#chapter("34","Validation   /   Reference conventions", [Which choices survive the scan?],
[Holding a PDF grid fixed while shrinking the coupling decouples the PDF scale dependence from its usual perturbative counting. Test each convention in turn.]) <scaleoffset>

#image("first_conventions.svg",width:100%)
#fine[Successive controls for the first-order mismatch above each recoil cut.
All use the same Born kinematics. The curves share events. Bars are marginal
errors. The shaded strip spans half a percentage point either side of zero.]

#headingline[PDF set and scale]
#enum(
  [The reference shower uses PDF set 13. Change it to set 15, the NNPDF2.3
    NLO set used for the matrix element.],
  [Hold the shower PDF scale at the Born factorization scale. The
    subtraction still uses $H_T/2$ of the real configuration.],
  [Evaluate the subtraction luminosities at the same Born scale, retaining
    the real momentum fractions and flavours. This is a diagnostic variation.]
)
For top pairs above 30 GeV the mismatch falls from
$+6.90 plus.minus 0.24$% to $+0.01 plus.minus 0.24$%.
The same sequence in Higgs production leaves $+0.93 plus.minus 0.18$%.

#headingline[Starting-scale selection]
Each sector draws a damping variate. The S event chooses an owner with
a probability that depends on that sector's weight and hence on its
variate. Even as the coupling shrinks the *ratio* of selection weights
can change the distribution. Four Legendre moments describe the
observed tilt at $lambda=1\/256$. The last curve restores a uniform
variate in the Born measurement, as used for the subtraction integral.

#panel[Above 50 GeV the Higgs residual falls from $+1.16$% to
$+0.03 plus.minus 0.12$%. These changes identify mechanisms in the
coupling test. The physical runs and the signs on page one all retain their
stated settings.]

#fine[#link(data+"first_response_cuts.csv")[All scale choices]   ·   #link(data+"first_response_moments.csv")[Cross-cut covariance]   ·   #link(code+"fks_singular.f")[Scale owner]   ·   #link(tests+"born_response/measure.py")[Reconstruction]]

#pagebreak()
#chapter("35","Validation   /   Reference subtraction",[What remains at low recoil?],
[The subtraction interpolates between the shower approximation and the FKS limits. For a massive final state that interpolation affects even a 10 GeV recoil cut.]) <replacement>

#image("first_substitution.svg",width:100%)
#fine[Reference first-order gap as a percentage of the independent tree rate.
Each panel has its own vertical scale. The two points at a cut share the
same shower measurement. The Higgs axes extend past the support of both terms.]

#headingline[Separate the interpolation from the infrared damping]
Use the same luminosity convention on both sides, uniform start variates
and the shower PDF set matched to the hard process. In a fixed-coupling
recorder, a change from $p_(T 0)=2$ to $0.5$ GeV predicts an ISR rate
ratio $(t^2+4)/(t^2+0.25)$ with $t$ in GeV. Three independent repeats
per Born state at the lower scale allow the remaining factor to be
divided out. Both shower cutoffs stay in place.

In a separate integration, turn off the G interpolation in $M_B$.
This isolates what the interpolation contributes to the difference
between the subtraction and the first shower emission. Both terms are
measured directly.

#table(columns:(1.2fr,1fr,1fr,1.02fr),align:(left,right,right,right),inset:4.5pt,
 [Joint test], [Drell–Yan], [Higgs], [Top pair],
 [With G], [7.22 / 8], [1.69 / 6], [317.60 / 8],
 [Without G], [8.67 / 8], [4.28 / 6], [13.75 / 8])
#fine[Correlated $chi^2$ / rank for equality in pb across eight cumulative cuts.
Two Higgs thresholds have zero support. Disjoint groups of three and nine
top integration seeds agree at $chi^2=6.69$ for eight degrees of freedom.]

#panel[*Top pairs above 10 GeV.* The shower coefficient is
$1184.17 plus.minus 1.68$ pb. Removing G raises the subtraction from
$1156.61 plus.minus 1.41$ to $1185.77 plus.minus 1.72$ pb.
The gap falls from $+2.55 plus.minus 0.20$% to $-0.15 plus.minus 0.22$%.
At 20 GeV a $-0.48 plus.minus 0.22$% residual remains.]

This diagnostic identifies a first-order difference in the frozen test.
The interpolation controls singular limits in the generator. The physical
predictions retain it throughout.

#fine[#link(data+"first_response_nog.csv")[Rates]   ·   #link(data+"first_response_nog_tests.csv")[Covariance tests]   ·   #link(data+"first_response_regulator.csv")[ISR reweighting]   ·   #link(tests+"born_response/no_g.py")[Analysis]]

#pagebreak()
#chapter("36","Validation   /   Sudakov curvature",[Opening a long radiation interval],
[To see the double logarithm above the shower cutoff, raise the hard scale. A fixed coupling makes the expected coefficient independent of the tune.]) <large>

#image("first_open.svg",width:100%)
#fine[Same Born states in each comparison. The upper panels show the negative log of
the mean survival down to $t$. The lower panels give the paired differences. Open
squares show twice the exponent at half the coupling. The shading marks the fit.]

#headingline[Measure the coefficient where emissions are resolved]
Use $sqrt(s)=200$ TeV, $m_(ell ell)>20$ TeV for light Drell–Yan and a
25 TeV scalar to test gluon radiation. These masses serve only to separate scales.
Fix the PDFs at 100 GeV and $alpha_s=0.118 lambda$. Use the evolution scale $t$,
with no ISR damping. Each Born event supplies the two MG lists and 384 Pythia
showers. For $Q=sqrt(hat(s)_B)$ and $L=ln(Q/t)$, fit
$ -ln ⟨ Pi ⟩ = a_0+a_1 L + c (alpha_s/pi) (C_1+C_2) L^2 . $
#let cu = tabledata("curvature_fits").filter(r=>r.low=="3.0" and r.high=="7.5")
#let rowcu(k,name,l) = {
 let fact=s=>cu.find(r=>r.run==k and r.source==s)
 let cc=s=>{let f=fact(s); [#fixed(float(f.curvature),3) ± #fixed(float(f.se),3)]}
 (name,l,cc("intensity"),cc("MG"),cc("PY"))
}
#table(columns:(1fr,.55fr,1.23fr,1.23fr,1.23fr),align:(left,right,right,right,right),inset:4pt,
 [Process], [$lambda$], [MG intensity], [MG survival], [Pythia survival],
 ..rowcu("dy",[Light DY],[1/8]), ..rowcu("dy4",[Light DY],[1/16]),
 ..rowcu("higgs",[Gluon fusion],[1/8]), ..rowcu("higgs4",[Gluon fusion],[1/16]))
#fine[Coefficients $c$ for $3 <= L <= 7.5$, with the full covariance over thresholds.
The intensity column fits the mean integrated rate directly. The strict soft-collinear
prediction is one. The constants and single logarithms are free in every fit.]

#panel[The quadratic terms are close to one. The precision resolves departures at
the percent level. Two checks separate physical finite-energy effects from the loss
of angular phase space towards the right of the Drell–Yan plot.]

#fine[#link(data+"first_curvature_inputs.csv")[Run settings]   ·   #link(data+"first_curvature_fits.csv")[Fit windows]   ·   #link(data+"first_curvature_moments.csv")[Covariances]   ·   #link(tests+"log_limit/curvature.py")[Analysis]]

#pagebreak()
#chapter("37","Validation   /   Initial-state radiation",[How close should the curvature be to one?],
[Keep the full massless splitting functions and the backward PDF ratios. Their effect on the curvature is calculable even when the constant and the single logarithm are unknown.]) <endpoints>

#headingline[Differentiate the available phase space]
Let $x_j$ be a Born momentum fraction and $F_i (x)=x f_i (x,100 "GeV")$.
For a backward splitting from parent $i$ to daughter $j$, write
$t^2/Q^2=y(1-z)^2/z$, with $0<y<1$. The upper endpoint $z_+$ obeys
$ (1-z_+)^2=z_+ e^(-2L), quad (dif z_+)/(dif L)=(2 z_+ (1-z_+))/(1+z_+). $
At fixed Born kinematics the first derivative of the integrated intensity
$I$ integrates the splitting density up to that endpoint. A second derivative
leaves the integrand on the moving boundary,
$ I''(L)=alpha_s/pi (dif z_+)/(dif L) sum_(j,i) P_(j i) (z_+) (F_i (x_j/z_+))/(F_j (x_j)). $
The sum runs over both beams and all allowed parents. Set the PDF to zero
outside its support. The diagonal pole gives $2 C_j$ after multiplication
by the derivative. The other channels and the finite part of that pole
are important at the lower end of this interval.

#headingline[Compare at fixed Born kinematics]
This prediction concerns $⟨ -ln Pi ⟩$. For each Born state with
$n$ survivors in $m$ showers use $H_m-H_n$, where $H_k=sum_(i=1)^k 1/i$.
Its expectation is the first $m$ terms of the series for $-ln Pi$ in
$1-Pi$. Integrate the prediction twice. Fit the two free affine terms to
the residual, with the full covariance across thresholds. Doubling the
quadrature order changes the predicted $c$ by less than $3 times 10^(-8)$.

#let ez = tabledata("edge_fits").filter(r=>r.low=="3.0" and r.high=="7.5" and r.source=="conditional")
#let edgerow(k,lab,m) = {
 let r=ez.find(r=>r.run==k)
 let a=(s,n)=>fixed(float(r.at(s)),n)
 (lab,str(m), [#a("coef",4) ± #a("se",4)],a("expected",4),a("ll_chi2",1),a("finite_chi2",1))
}
#table(columns:(1.39fr,.7fr,1.6fr,.86fr,.86fr,.9fr),align:(left,right,right,right,right,right),inset:4.3pt,
 [Sample], [Showers], [Pythia $c$], [Model $c$], [$chi^2$ soft], [$chi^2$ full],
 ..edgerow("dy",[DY 1/8],384), ..edgerow("dy4",[DY 1/16],384),
 ..edgerow("higgs",[Gluons 1/8],384), ..edgerow("higgs_new",[Repeat],900),
 ..edgerow("higgs_both",[Pooled],1284), ..edgerow("higgs4",[Gluons 1/16],384))
#fine[Each test has eight degrees of freedom. The soft column fixes $c=1$. The full
column uses the endpoint integral. Both use $3 <= L <= 7.5$. Rows with zero external
shower PDF enter the preceding survival plot only. Repeat and pooled rows reuse
the same hard events. Showers are counted per Born state.]

#panel(warn:true)[The finite-$z$ calculation explains most of the change. The
pooled gluon sample at $lambda=1/8$ still resolves structure in the residual.
Its average curvature agrees much better than the ten-point shape. A single
quadratic fit would miss this distinction.]

#fine[#link(data+"first_edge_inputs.csv")[Survivors and input checks]   ·   #link(data+"first_edge_fits.csv")[All fits]   ·   #link(tests+"log_limit/endpoint.py")[Integration]   ·   #link(tests+"log_limit/edge_pdf.cc")[PDF evaluation]]

#pagebreak()
#chapter("38","Validation   /   Resolved phase space",[A missing strip of forward radiation],
[In light Drell–Yan the smallest threshold in the extended fit is 1.50 GeV. A loss of radiation here is above the 1 GeV restart and would survive any change confined to the shower below it.]) <angles>

#image("first_angular.svg",width:100%)
#fine[Change in the difference of the conditional exponents per unit $L$, using
intervals of width 0.5. The solid line predicts the radiation lost to the angular
cut. The dashed line keeps the same-flavour parent only. Lower panels subtract
the full prediction. Shading shows the extended fit.]

#headingline[An angular cutoff becomes a longitudinal boundary]
The asymmetric ISR map requires $y=(1-cos theta)/2 >= epsilon$, with
$epsilon=5 times 10^(-7)$. At fixed $t$, this excludes low $z$ even though
the emission is resolved. The missing integral obeys the same endpoint
equation as on the preceding page, evaluated at
$ z_- (L)=z_+ (L+1/2 ln epsilon). $
Use the measured Born fractions and the splitting functions for each beam.
No coefficient is adjusted to the observed deficit.

#table(columns:(.72fr,1.29fr,1.08fr,1.04fr,1.04fr),align:(left,right,right,right,right), inset:4.2pt,
 [$lambda$], [Gap in $c$], [Predicted], [$chi^2$ before], [$chi^2$ after],
 [1/8],[0.1891 ± 0.0104],[0.182],[472.4],[8.85],
 [1/16],[0.1803 ± 0.0095],[0.185],[510.3],[3.17],
 [1/8, fine],[0.0150 ± 0.0103],[$< 0.001$],[7.74],[7.74],
 [Adaptive],[−0.0022 ± 0.0091],[0],[9.85],[9.85])
#fine[Fit Pythia minus MG over $5 <= L <= 9.5$. The last two columns test for a
purely constant and linear difference before and after subtracting the predicted
integral, with eight degrees of freedom. Each fit uses its own covariance.]

#panel[*Two independent checks at $lambda=1\/8$.* A fixed $epsilon=5 times
10^(-10)$ raises the MG coefficient from $0.800 plus.minus 0.009$ to
$0.986 plus.minus 0.009$. With #raw("deltar_isr_cover") it is
$0.999 plus.minus 0.008$. The adaptive run retains 7,938 Born states.
At $3 <= L <= 7.5$ the residual is $-0.0165 plus.minus 0.0068$
($chi^2=21.1$ for eight degrees of freedom).]

#fine[#link(code+"genps_fks_radiation.f")[ISR map]   ·   #link(data+"first_angle_fit.csv")[Fit results]   ·   #link(data+"first_angle_slopes.csv")[Slopes and errors]   ·   #link(tests+"log_limit/angular.py")[Prediction]]

#pagebreak()
#chapter("39","Validation   /   Physical phase space",[The forward strip at 13 TeV],
[The angular boundary matters in the large-logarithm test. How much radiation can it remove at the energy and scales of the differential comparison?]) <physical_strip>

#headingline[Measure the missing rate on identical QCD points]
Generate positive Born states with the adaptive ISR map. On each list,
first keep every proposed point, then discard only the ISR marks at
$y < epsilon = 5 times 10^(-7)$. For beam fraction $x$ and Born mass $Q$,
$ t = Q (1-z) sqrt(y/z), quad z >= x
  space ==> space t_"strip" <= sqrt(epsilon) Q (1-x)/sqrt(x) . $
The global limit $sqrt(epsilon s)=9.19$ GeV follows from $Q^2=x_1 x_2 s$.
The adaptive boundary uses the smaller of $epsilon$ and
$x q_0^2/(Q^2 (1-x)^2)$. It retains the resolved strip. The paired difference
isolates the missing region at fixed proposal density on the overlap.

#image("first_strip.svg",width:100%)
#fine[Left, integrated rate in the strip above $t$. Right, increase in the
no-emission probability on removing it. Both plots use the positive native
MC kernel without the upper bound, evolution ordering and ISR damping.
Errors use independent Born draws after averaging the two lists.]

#table(columns:(1.3fr,.88fr,1fr,1.02fr,1.42fr),align:(left,right,right,right,right),inset:4.6pt,
[At 1 GeV],[Born draws],[Strip marks],[Full $Pi$],[$10^6 (Pi_"fixed"-Pi)$],
[Drell–Yan],[18,000],[18,705],[0.09555],[1.39 ± 0.06],
[Gluon fusion],[10,000],[78,473],[0.00093],[6.92 ± 0.44],
[Top pair],[12,000],[221,303],[0.00191],[1.82 ± 0.12])

#panel[*What this rules out.* The strip changes the mean survival probability
by less than seven parts per million in absolute terms at 1 GeV in these
samples. It cannot account for the large inclusive shifts in no-emission
probability. This test does not bound the effect on a bin selected for
extreme rapidity, or the recoil after several emissions.]

#fine[#link(data+"first_strip.csv")[All thresholds, both kernels and three choices of ordering and damping]   ·   #link(tests+"log_limit/strip.py")[Event-level subtraction]   ·   #link(tests+"log_limit/strip_probe.py")[Generator probe]]

#pagebreak()
#chapter("40","Validation   /   Competing emitters",[Which emission wins in top production?],
[The first branching competes against all the others. Reducing the probability for one leg raises the probability that a different leg wins. The total alone can hide both effects.]) <compete>

#image("first_competition.svg",width:100%)
#fine[Probability of a first branching above the threshold, in percentage points
relative to Pythia. The first three panels sum all emitting legs. The last separates
initial and final radiation for the two native-kernel choices. Curves share events.
This observable is conditional on a positive Born state.]

#headingline[Remove one bound at a time]
Order in the evolution variable $t$ and include the shower ISR regulator.
The bounded rate uses $m_i=min(M_i^+,1.5 R_i)$. The positive MC rate
uses $m_i=M_i^+$ on positive real support. Both retain the site bound,
the same real complement rule and the same PDF evolution.
Recompute the competition on the very same lists at 14 thresholds.

#table(columns:(1.64fr,1.14fr,1.14fr,1.14fr), align:(left,right,right,right), inset:4pt,
 [Top pair at 30 GeV], [ISR (pp)], [FSR (pp)], [Total (pp)],
 [Bounded minus shower],[−6.84 ± 0.14],[+1.21 ± 0.08],[−5.63 ± 0.15],
 [Remove upper bound],[+6.01 ± 0.04],[−0.64 ± 0.02],[+5.37 ± 0.04],
 [Positive minus shower],[−0.83 ± 0.15],[+0.57 ± 0.08],[−0.26 ± 0.15])

#headingline[Scale and luminosity control]
In blue, evaluate the Born powers of $alpha_s$ and spectator PDFs at
the underlying Born scales in MG. Use PDF set 15 and two-loop running at
0.119 in Pythia. The top residual at 30 GeV moves to $+0.84 plus.minus 0.15$
points. Removing the G replacements as well gives $+0.91 plus.minus 0.15$.
A smaller total can reflect compensation between effects.

#panel[At 30 GeV the same change of bound shifts the total by just 0.15
points in Drell–Yan and 0.54 in gluon fusion. The large response in top
production gives a specific test for the signed matched samples.]

#fine[#link(data+"first_competition_rates.csv")[All thresholds and variants]   ·   #link(data+"first_competition_inputs.csv")[Input checks]   ·   #link(tests+"sudakov/response_analysis.py")[Paired analysis]]

#pagebreak()
#chapter("41","Validation   /   Top pairs",[The upper bound changes the recoil],
[Infrared variation. Both Δr curves use evolution ordering, a common ceiling, ISR projection at 2 GeV and a massive FSR threshold of 0.5 GeV.]) <boundTop>

#image("first_bound_top.svg",width:100%)
#fine[Signed parton-level cross sections at 13 TeV, all with $2 times 2 times 1$ folding.
The horizontal recoil axis is linear below 10 GeV. Ratios include independent
sample errors. Tests compare each curve with Δ in 19, 6, 14 and 14 bins
respectively, including the overflow and any absent jet.]

#headingline[The change is visible after matching]
Change only the upper bound on the native MC rate. Both Δr samples
use the reduced ISR complement start. Both projections change the
real coefficient at fixed cutoff. With the bound,
the zero-jet rate is $17.5 plus.minus 1.5$% high. Removing it brings all six
multiplicity bins within 2% of Δ. The leading jet retains a deficit of
$5.1 plus.minus 2.0$% at 100–130 GeV.

#panel[*Cost in signs.* The negative share of the absolute integral rises from
$0.00207 plus.minus 0.00021$% to $0.00544 plus.minus 0.00025$%.
The two 120,000-event samples contain three and seven negative events.
The reference has 9,675 in 100,000.]

#fine[#link(data+"first_raw_bins.csv")[Signed bins]   ·   #link(data+"first_raw_tests.csv")[Fine-bin tests]   ·   #link(data+"first_bound_signs.csv")[Integrand signs]   ·   #link(data+"first_bound_inputs.csv")[Samples]]

#pagebreak()
#chapter("42","Validation   /   Colour singlets",[A different response in Drell–Yan and Higgs],
[Infrared variation. Use evolution ordering, a common ceiling and the 2 GeV ISR projection. Both curves have a different first-order target from the front-page benchmark.]) <boundSing>

#image("first_bound_singlet.svg",width:100%)
#fine[Same convention as the top-pair test. Recoil axes are linear up to 3 GeV
in Drell–Yan and 10 GeV in Higgs production. The recoil and leading-jet tests
use 19 and 14 bins, including the unplotted overflow and any absent jet.]

#headingline[How large is the residual?]
In Drell–Yan at 1–2 GeV the excess changes from $9.4 plus.minus 2.0$% to
$9.3 plus.minus 2.0$%. In gluon fusion below 2 GeV the corresponding
deficits are $21.1 plus.minus 2.9$% and $21.2 plus.minus 2.9$%.
The tests share the same Δ denominator. The upper bound has little
influence on these bins, and removing it worsens the Higgs recoil test.

#panel(warn:true)[*Small sign fractions coexist with significant shape shifts.*
Drell–Yan gives 141 and 170 negatives in 135,000 records per sample.
Higgs gives zero in each of 120,000. The corresponding pre-unweighting
estimates for Higgs are $0.000010$% and $0.000327$%.]

#fine[#link(data+"first_raw_signs.csv")[Signs by bin]   ·   #link(data+"first_raw_runs.csv")[Integrals and hashes]   ·   #link(data+"first_bound_comparisons.csv")[Coarser binning]   ·   #link(tests+"distributions.py")[Analysis]]

#pagebreak()
#chapter("43","Validation   /   Paired shower variations",[Why the low-recoil gap changes sign],
[Keep each hard event and its shower seed. Change Pythia’s PDF from set 13 to 15, then also change $alpha_s (m_Z)$ from 0.118 at one loop to 0.119 at two loops in ISR and FSR.]) <input_response>

#image("first_input_response.svg",width:100%)
#fine[The #link(<boundTop>)[infrared variation] has no upper bound on the positive MC term. The same
Pythia inputs enter both samples. The three tests of signed cross sections follow the legend
order and include overflow. Bars show one standard error. The curves are correlated.]

#headingline[Gluon fusion isolates the effect on the reference]
For $p_T (H) < 5$ GeV, the Δ rate changes from 2.292 to 1.951 to 1.825 pb.
Δr gives 2.008, 1.991 and 2.007 pb. Even in the single 2–4 GeV bin, changing
only the PDF raises the signed difference $sigma_(Delta r) - sigma_Delta$
by $0.198 plus.minus 0.029$ pb. The paired error includes migration of the
same events. Different methods use independent hard samples.

#panel[*Where the variation enters.* Pythia generates the first emission of
a Δ Born event. In Δr the hard file already encodes the first emission or its
absence. Varying only the subsequent shower leaves that decision fixed. These
tests quantify sensitivity to the shower inputs. They leave significant shape
differences and cannot establish their perturbative order.]

#fine[#link(data+"first_input_bins.csv")[Signed changes and ratios]   ·   #link(data+"first_input_tests.csv")[Covariance tests]   ·   #link(data+"first_input_samples.csv")[Run identifiers]   ·   #link(tests+"continuation/response_inputs.py")[Estimator]]

#pagebreak()
#chapter("44","Validation   /   First-order terms",[How much real radiation is projected?],
[Change only the infrared prescription on the same MINT points. The test measures the coefficient of the first resolved emission before further showering.]) <projection_cost>

#headingline[Keep three effects distinct]
The standard technical floor moves a real mark at $q <= q_0$ onto a
passing Born. For a higher mark, the massive FSR option can do the same
when the shower's gluon transverse momentum falls below 0.5 GeV.
In ISR the smooth projection removes
$ C_i=(1-rho_i) R_i^s, quad rho_i=q_i^2/(q_i^2+p_(T 0)^2),
   quad p_(T 0)=2 "GeV" . $
The rate stays in $N_X$. Its contribution to an observable changes by
$integral C_i (O_B-O_R)$. This is a power correction at hard recoil and
a change of the *leading real coefficient* at a fixed cut.

#image("first_projection.svg",width:100%)
#fine[Integrals above the plotted recoil cut, divided by the full real integral there.
The left panel excludes the technical floor. The right panel is linear near zero.
The observable is the pair or Higgs transverse momentum. It differs from the
evolution variable. The heavy-flavour floor can exceed 1 GeV.]

#table(columns:(1.38fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4.8pt,
 [Projected share], [2 GeV], [10 GeV], [30 GeV], [50 GeV],
 [Drell–Yan],[12.78%],[0.961%],[0.091%],[0.011%],
 [Gluon fusion],[13.07%],[0.969%],[0.126%],[0.036%],
 [Top pair],[12.56%],[0.808%],[0.109%],[0.042%])
#fine[Left-panel values. At 2 GeV the errors are 0.08, 0.12 and 0.12 percentage
points. Massive FSR accounts for 1.39 points in top production, falling to
$4.2 times 10^(-6)$ points at 30 GeV in this run. #link(<masscheck>)[§49 repeats the tail test.]]

#panel[*Direct check.* Switch off these two projections and keep the ISR
regulator in the hazard. On the native folds the leading contributions
from $W$ and $F$ now sum to the resolved $R$ above the floor. The largest
integrated absolute defect above 30 GeV is below $3 times 10^(-14)$ pb.
The loss in the left panel is independent of the upper bound on $m_i$.]

#fine[#link(data+"first_projection.csv")[Components and errors]  ·  #link(data+"first_projection_tests.csv")[Poisson versus fold estimates]  ·  #link(tests+"integrand/projection.inc")[Pointwise calculation]]

#pagebreak()
#chapter("45","Validation   /   Paired perturbative expansion",[What lifting the MC bound can change],
[Evaluate the two kernels at identical Born states, folds and radiation sites. At fixed kinematics they have the same leading real coefficient. The first difference has four measurable sources.]) <analytic>

#headingline[Differentiate the weights before unweighting]
Freeze the Born coupling powers. Scale $R,M,N_X-B_X$ by $lambda$ and
replace $L$ by $1+lambda(L-1)$. Recompute the rate screen and both
survival products at each $lambda$. The two choices are
$m_1=min(M^+,r R)$ and $m_2=M^+$. For $r>=1$,
$ min(R,r m_1)=min(R,r m_2) . $
Consequently the ISR projection and the hard complement have the same
first-order coefficients in both calculations. Where $K/g$ stays finite
the screen switches off at sufficiently small $lambda$.

For one list let $k$ be the first-order site probability coefficient,
$u$ the corresponding $W$ coefficient before the factor of one half and
$tau$ the sum of harder rates on *other* sites. Let $a$ be the coefficient
of $lambda$ in $A_l-B_X$, including debits from the opposite list.
For each complement with coefficient $f$, let $overline(tau)$ use all sites
of both lists, averaged. In one recoil bin the second-order coefficient is
#panel[
 $ c_2 = -sum_X overline(tau) f
   + 1/2 sum_(l,p,i) [-tau u + k a + B_X k (L-1)] . $
 The four terms distinguish survival of $F$, survival of $W$, the change
 of the S weight and the running factor. The empty outcome enters the
 separate signed sum check. The bin contains resolved radiation only.
]

#headingline[Above 30 GeV, in pb]
#table(columns:(1.29fr,.95fr,.95fr,.83fr,.91fr,.91fr),align:(left,right,right,right,right,right),inset:4.8pt,
[Kernel 2 − 1],[$F$ survival],[$W$ survival],[S weight],[Running],[Total],
[Drell–Yan\*],[−0.005],[−0.050],[+1.404],[+0.007],[+1.356],
[Gluon fusion],[−0.00004],[−0.01427],[+0.16918],[0],[+0.15487],
[Top pair],[−0.512],[−14.281],[+77.781],[+8.376],[+71.365])
#fine[\*Drell–Yan uses the #link(<uniform>)[heavy-flavour support control].
The integrations use 192,000, 24,000 and 120,000 points. The three total errors are 0.017, 0.00179 and 0.352 pb. The numbers are
coefficients at nominal input scales. They are specific to the projected,
evolution-ordered calculation with a global debit.]

#panel[*Physical interpretation.* For top pairs, a larger hazard increases
the part of the radiative weight proportional to $A_l-B_X$. Harder
competitors reduce the resulting increase. The surviving effect is large
even though the first derivative of the difference vanishes.]

#fine[#link(tests+"integrand/paired.inc")[Differentiated integrand]   ·   #link(data+"first_derivative.csv")[Original estimates]   ·   #link(data+"first_support.csv")[Threshold control]]

#pagebreak()
#chapter("46","Validation   /   Uniformity in the coupling",[A threshold can spoil the expansion],
[For a recoil cut at 30 GeV, divide the paired difference in the resolved rate by $lambda^2$. Call the result $D(lambda)$. Its limit should equal the difference of the two analytic coefficients.]) <uniform>

#headingline[The failure in bottom-initiated Drell–Yan]
The original derivative integral gave $5.42 times 10^(10)$ pb, while
$D(1/256)=1.361$ pb. Trace the channel with the largest contribution.
Each kernel has 2,778 marks with $k>10^5$. All have a $b overline(b)$
Born state and a Born factorization scale between 2 and 4.19 GeV.
The Born PDF is tiny there, even when its real counterpart at the real
scale is finite. The largest unscreened $k$ is $2.24 times 10^(15)$.
Expanding the probability before integration now probes scales far below
any of the finite coupling multipliers in the scan.

#panel[*Control.* Where a heavy incoming Born leg has
$mu_(F,B) <= sqrt(2) m_Q$, keep the resolved target in $F$ with no
ordinary first-emission hazard on that row. Keep the same infrared
projection and $N_X$. The analytic result becomes $1.356 plus.minus 0.017$
pb and $D(1/256)=1.353$ pb. At $lambda=1$ the change in the difference
is below 0.001 pb. This control uses the shower’s forced-flavour threshold.
It is a change to the first-emission law.]

#image("first_bound_derivative.svg",width:100%)
#fine[Drell–Yan with the support control, Higgs and top with the original
law. The left panel shows central values from the same draws. The right
panel tests the rate of approach after cancellation of the term linear
in $lambda$. Bars show the standard error of the numerator divided by the
central analytic value. The dashed line has slope two in log coordinates.]

#headingline[What the scan establishes]
At $lambda=1$, $D$ is $0.776 plus.minus 0.010$, $0.0432 plus.minus 0.0008$
and $19.15 plus.minus 0.09$ pb respectively. In the small-coupling region,
halving $lambda$ reduces the residual on the right by about four. Its
nonzero curvature is resolved statistically. This verifies the expansion
on these points. A finite sample cannot prove a uniform bound near every
Born zero. The scan holds the PDFs fixed and excludes later showering.

#fine[#link(data+"first_derivative_tests.csv")[Bin tests]   ·   #link(data+"first_support_tests.csv")[Tests with the control]   ·   #link(tests+"integrand/support.inc")[Heavy-flavour prescription]   ·   #link(tests+"integrand/paired_analysis.py")[Covariances]]

#pagebreak()
#chapter("47","Validation   /   Low-scale Sudakov",[How much can the rate cap change survival?],
[A rate above the proposal density $g$ is screened. How much can this raise the probability of no emission?]) <screening>

#headingline[Compare the same Born states at three proposal densities]
Write $k_i$ for the positive rate of mark $i$ before screening and
$s=sum_i k_i$ for the total at that site. Increasing the proposal to
$D g$ replaces $k_i$ by $k_i min(1,D g/s)$, with zero rate if $s=0$.
Apply the screen before testing the individual mark scales. The missing
exponent above $t$ is
$ delta_D (t) = integral dif z sum_(i:q_i>t) k_i (1-D g/s)_+ . $
At fixed Born state, $Pi_D=Pi_infinity exp(delta_D)$. Thus for $D>=1$,
$ 0 <= Pi_D-Pi_infinity=Pi_D (1-exp(-delta_D))<= Pi_1 delta_D . $
Estimate $Pi_1$ and $delta_D$ on opposite lists, swap the lists and
average. Multiplying estimates from the same list would bias the bound.

#image("first_density_limit.svg",width:100%)
#fine[Estimated bound at $D=1$ in percentage points, with one standard error.
The grey region lies below the 6.79 GeV bottom floor. An event's cutoff
also applies when the plotted minimum is smaller. The two samples overlap.]

#headingline[The bottom threshold dominates Drell–Yan]
#table(columns:(1.3fr,.66fr,.79fr,1.28fr,.96fr),align:(left,right,right,right,right),inset:4.5pt,
 [At 1 GeV], [States], [$⟨delta_1⟩$], [Bound, $D=1$ (pp)], [$D=2$ (pp)],
 [Drell–Yan], [15,000], [0.00332], [0.0329 ± 0.0058], [0.000015],
 [Bottom subset], [339], [0.147], [1.45 ± 0.24], [0.00066],
 [Gluon fusion], [8,000], [0 observed], [0 observed], [0 observed],
 [Top pair], [10,000], [0.00781], [0.00020 ± 0.00012], [0.000014])
#fine[Kernel 2 with evolution ordering, ISR damping at 2 GeV, hard inputs
and no massive projection. The last two columns vary $D$ at fixed
$t=1$ GeV. At $D=4$ no excess was observed. The estimate at $D=2$ in
Drell–Yan comes from a single independent Born draw.]

#panel[*Why the two measures differ.* In top production, a low-scale
emission rarely wins against a harder competitor. A visible change in the
exponent then has little effect on survival. Finite samples can miss rare
configurations. This bound applies before matching and shower continuation.]

#fine[#link(data+"first_density.csv")[Both kernels and all scales]   ·   #link(tests+"sudakov/density_probe.py")[Rate probe]   ·   #link(tests+"sudakov/density_analysis.py")[Two-list bound]]

#pagebreak()
#chapter("48","Validation   /   Shower inputs",[Which inputs set the first emission?],
[Hold the Pythia reference and the Born events fixed. Vary the inputs to MG radiation.]) <transport>

For ISR let $a,x_R$ denote the backward parent and $b,x_B$ the
underlying daughter. Use a single set $P$ for the evolution,
$ L_"PDF"^P (t)=
  (f_a^P (x_R,t))/(f_a^P (x_R,mu_(F,R)))
  (f_b^P (x_B,mu_(F,B)))/(f_b^P (x_B,t)) . $
This multiplies the native counterterm. The shower coupling uses the
profile's one-loop running at $sqrt(t^2+p_(T 0)^2)$ for ISR and $t$ for
FSR. Use $p_(T 0)=2$ GeV and kernel 2 throughout.

#align(center,image("first_transport_control.svg",width:96%))
#fine[No-emission probability in MG minus the Pythia trial frequency, in
percentage points. Each Born event imposes its own lower limit. Curves
share the same two lists and 120 shower trials per event. Bars give one
standard error at selected scales. No later evolution or massive projection.]

#headingline[Quark and gluon responses differ]
At 5 GeV, using the shower coupling and PDF evolution moves the gluon-fusion
gap from $-1.24$ to $-0.23 plus.minus 0.05$ points. In Drell–Yan it grows
from $+1.39$ to $+1.83 plus.minus 0.13$ points. The shower uses set 13. The hard sample keeps its NLO luminosity.

#panel(warn:true)[*Dashed diagnostic.* Use the full shower PDF ratio at $t$, with
spectator PDFs and Born couplings at the Born scales. This nearly closes
Drell–Yan at 5 GeV. A change of hard PDF set can shift the first real
coefficient in a fixed-PDF scan. We test only the probability here.]

#fine[#link(data+"first_transport.csv")[All variations and paired changes]   ·   #link(tests+"sudakov/transport.inc")[Evolution factors]   ·   #link(tests+"sudakov/transport_analysis.py")[Estimator]]

#pagebreak()
#chapter("49","Validation   /   Massive final states",[Which top emissions pass the shower cut?],
[The evolution variable can be large for a soft gluon radiated by a massive quark. We test how the shower’s extra gluon cutoff affects both the competing histories and the real recoil.]) <masscheck>

#headingline[There are two transverse momenta]
Write $s_(t g)=2p_t dot p_g$ and $t^2=z(1-z)s_(t g)$ for this branching.
The shower also tests $p_"orig"=t s_(t g)/(s_(t g)+m_t^2)>0.5$ GeV.
Since $s_(t g)>=4t^2$, a rejected gluon must satisfy
$4t^3 < (0.5 "GeV")(4t^2+m_t^2)$. For $m_t=173$ GeV the band ends at
$t=15.69$ GeV. A large boost can still give such a gluon appreciable
transverse momentum relative to the beam.

#image("first_top_gluon_threshold.svg",width:100%)
#fine[Left, use shower evolution inputs as in #link(<transport>)[the preceding test].
Repeat the same two lists on 10,000 Born events. Right, integrate the
massive contribution alone to the projected real term in #link(<projection_cost>)[§44],
with the hard calculation's running inputs. Bars show one standard error.
The two abscissae select different regions.]

#headingline[The competition redistributes weight]
At 1 GeV the cut reduces the chance of FSR winning by
$3.00 plus.minus 0.03$ percentage points. ISR gains $2.71 plus.minus 0.03$
points with its intensity held fixed. The remaining $0.297 plus.minus 0.009$
points go to no emission. This is comparable to the entire Pythia
no-emission probability there, $0.301 plus.minus 0.009$%.

#table(columns:(1.45fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4pt,
 [No emission],[1 GeV],[5 GeV],[10 GeV],[20 GeV],
 [Pythia trials],[0.301%],[2.18%],[6.95%],[20.2%],
 [MG without cut],[0.236%],[2.01%],[6.63%],[20.5%],
 [MG with cut],[0.533%],[2.93%],[7.72%],[20.5%])
#fine[Above 15.69 GeV the two MG probabilities agree exactly in this test.]

#panel(warn:true)[*Sparse tail.* Above 30 GeV of pair recoil the independent
repeat finds $0.00018 plus.minus 0.00006$ pb removed from about 321 pb.
The two integrals differ by more than a factor of ten. The test of
sampled versus integrated projection loss in disjoint bins there gives
$chi^2=12.51$ and $0.25$ for two degrees of freedom. The size of the
loss is poorly determined. Neither sample suggests a percent-level
change in this hard real coefficient.]

#fine[#link(data+"first_transport_mass.csv")[Paired histories]   ·   #link(data+"first_repeat_mass.csv")[Real integrals]   ·   #link(data+"first_repeat_mass_tests.csv")[Closure tests]   ·   #link(tests+"integrand/projection_repeat.py")[Independent repeat]]

#pagebreak()
#chapter("50","Validation   /   Restoring the resolved term",[Keep the real coefficient with smooth ISR],
[The shower regulator suppresses the emission rate where the transverse momentum is small. We can keep that regulator and still write the full first-order resolved real contribution at its original momenta.]) <restore>

#headingline[Use both independent no-emission factors]
Start with the smooth ISR projection of #link(<projection_cost>)[§44].
At a resolved integration point of scale $t$, set
$ C=(1-rho) R^s, quad rho=t^2/(t^2+p_(T 0)^2), quad
  R^s=min(R,r max(M,0)) . $
Here $R>0$, the Born passes its cuts and we use kernel 2. The split
precedes the proposal bound. Keep the same hazard and the same hard
difference. Add $C E_1 (t) E_2 (t)$ to $F$ at the *real* momenta, with
$E_l (t)$ the estimated survival against all strictly harder marks on
list $l$. On each list take the following amount from the weight that
multiplies its outcome probability, before the factor of one half.

#table(columns:(1.6fr,1fr,1fr),align:(left,center,center),inset:5pt,
 [Outcome on that list], [Debit on list 1], [Debit on list 2],
 [Harder than $t$], [0], [0],
 [At or below $t$, or empty], [$C E_2 (t)$], [$C E_1 (t)$])

The eligible outcomes on list 1 have total probability $E_1 (t)$, also
when a mark ties the real point. Both lists therefore pay precisely the
credit after averaging. Signed survival obeys the same identity.
There is no change in the sum of the signed weights on any draw.

#headingline[Why square the survival?]
Charging $C$ to every outcome can transfer infrared sensitivity into
the hard spectrum. Charging only softer outcomes the full $C$ avoids
that transfer but can give a large debit at the bottom of the shower.
The second list supplies an independent suppression for this debit.
This is a choice of higher orders in the resolved law.

#headingline[What changes above a cut?]
Fix the Born state. Relative to the projected law, the mean change in the
weight with first-emission scale above $v$ is
$ delta Sigma_(>v) =
  1/2 integral_(t>v) C(t) ⟨ E_1 (v) E_2 (t)+E_2 (v) E_1 (t) ⟩ d Phi_"rad"
  = Pi(v) integral_(t>v) C(t) Pi(t) d Phi_"rad" . $
A softer credit cannot change this cumulant. Independence gives the
second equality. The test concerns the first scale. Recoil after
showering can move across the cut in either direction.

#panel[*Power counting.* The real credit starts at $C$. Its debit
on another emission needs one more branching. Hence $W+F$ contains
$rho R^s+(R-R^s)+C=R$ at first order above the floor. The difference
between $C Pi^2$ and $C Pi$ starts one power later. For $t >> p_(T 0)$,
the affected fraction falls as $p_(T 0)^2/t^2$. This argument gives
no small numerical bound at $t$ of order $p_(T 0)$.]

#fine[*Generator replay.* #link(tests+"integrand/restoration_replay.json")[Eight comparisons] on four channels with the option on and off reproduce 2,400 events and 24,672 trials from the original instrument and its control. \
Select #raw("deltar_isr_restore") with positive #raw("deltar_pt0"), remnant survival on and
#raw("deltar_project") off. Keep #raw("deltar_fsr_ptmin") at zero to avoid removing a separate FSR term. \
#link(code+"deltar_first.f90")[Ordered payments]   ·   #link(tests+"integrand/test_recover.py")[Enumeration and cumulants]   ·   #link(tests+"integrand/restoration_replay.py")[Build comparison]]

#pagebreak()
#chapter("51","Validation   /   Recoil after showering",[Where does the restored weight go?],
[The same leading real coefficient can produce very different spectra near the shower cutoff. A fully showered comparison resolves the change across the 1 GeV matching floor.]) <restoreplots>

#image("first_restore_recoil.svg",width:100%)
#fine[Signed absolute rates after the parton shower. Points show the ratio to the same folded Δ sample, displaced inside each bin for visibility. Bars give one standard error including the integration uncertainty. The vertical ranges differ.]

#headingline[Three ways to keep the resolved real term]
All three use shower ordering, a common ceiling, the forward ISR extension,
kernel 2, the hard calculation's evolution inputs and $p_(T 0)=2$ GeV.
*Global* writes the complementary real with one survival and subtracts its
weight from the whole Born sample. *Ordered* charges only the outcomes
that it beats, including ties. *Restored* applies #link(<restore>)[§50] to
$C$ and the global prescription to the rest. The grey *projection* control
omits $C$, uses the shorter ISR proposal and imposes the additional
massive FSR cutoff. These last two changes also enter comparisons to grey.

#table(columns:(1.25fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4.3pt,
 [Recoil bin], [Projection], [Global], [Ordered], [Restored],
 [DY below 2],[+6.4 ± 1.2],[+22.1 ± 1.3],[−12.6 ± 1.1],[+1.8 ± 1.1],
 [Higgs below 5],[−12.4 ± 1.4],[−8.0 ± 1.4],[−15.1 ± 1.4],[−13.1 ± 1.4],
 [Top below 5],[+3.0 ± 2.5],[+7.2 ± 2.4],[−1.7 ± 2.3],[+2.4 ± 2.3],
 [DY above 30],[+0.2 ± 1.0],[−2.4 ± 1.0],[+0.2 ± 1.0],[+0.6 ± 1.0],
 [Higgs above 30],[+1.9 ± 0.6],[+0.5 ± 0.6],[+1.1 ± 0.6],[+0.9 ± 0.6],
 [Top above 30],[−0.3 ± 0.6],[−0.4 ± 0.5],[0.0 ± 0.5],[−0.9 ± 0.5])
#fine[Relative shifts from Δ in percent. Thresholds in GeV. The uncertainties on different columns share a reference. The samples use $2 times 2 times 1$ folding.]

#panel(warn:true)[*The integrated Drell–Yan result hides a change of shape.*
Restoration gives $-4.0 plus.minus 1.4$% below 1 GeV and
$+11.8 plus.minus 2.0$% from 1 to 2 GeV. The recoil test gives
$chi^2=78.2$ for 19 bins, down from 1134 and 1554 in the global and
ordered variants. The Higgs deficit remains. The top recoil test gives
$21.4$ for 19 bins, with two jets above 30 GeV down by $2.7 plus.minus 0.9$%.]

#fine[#link(data+"first_restore_bins.csv")[Spectra in pb]   ·   #link(data+"first_restore_tests.csv")[Covariance tests]   ·   #link(data+"first_restore_samples.json")[Samples and options]   ·   #link(tests+"continuation/scale_spectra.py")[Analysis]]

#pagebreak()
#chapter("52","Validation   /   Independent samples",[Which changes repeat with new events?],
[Repeat both sides with new hard and shower seeds. This checks whether a feature appears in the same bin when the reference also changes.]) <repeats>

Use the projection control with kernel 2. For Higgs production use the
shower coupling and PDF evolution of #link(<transport>)[§48]. For top pairs use
the hard inputs. The first Δ samples contain 100,000 events each and Δr
has 160,000 and 120,000. The repeats have 310,000 and 240,000 per method,
respectively. The codes differ in revision. The active settings agree.

#image("first_repeat_spectra.svg",width:100%)
#fine[Signed rates per bin divided by the corresponding Δ rate. The two pairs
are independent. The upper axes are linear to 10 GeV and logarithmic thereafter.
The lower plots omit events without a second jet. Tests include overflow.]

#headingline[Separate fluctuations from recurring shifts]
#table(columns:(1.5fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:4.4pt,
 [Recoil, 19 bins],[Δ repeat],[Δr repeat],[Shift repeat],[Pooled Δr vs Δ],
 [Higgs],[39.5],[12.8],[38.6],[67.7],
 [Top pair],[12.1],[13.8],[16.0],[61.4])
#fine[Each entry is a $chi^2$ with the full bin covariance. The third test compares
the two estimates of $d sigma_(Delta r)-d sigma_Delta$ in pb. The last combines
each method with weights proportional to its event counts, including independent
normalisation errors.]

In the 20–25 GeV Higgs bin, the excess drops from $6.1 plus.minus 1.4$%
to $1.8 plus.minus 0.9$%. Δ alone moves up $3.2 plus.minus 1.3$%.
For top pairs at 200–250 GeV the second deficit reaches $9.4 plus.minus 2.1$%.
Here Δ moves up $8.0 plus.minus 3.6$% and Δr changes by less than 0.1%.
Both bins were selected after inspecting the spectra.

#panel[*Second jets.* After pooling, two jets above 30 GeV are down by
$1.95 plus.minus 0.73$% for Higgs and $2.16 plus.minus 0.52$% for top.
Their leading term needs two branchings relative to the Born.
The corresponding recoil shifts above 30 GeV are $-1.04 plus.minus 0.32$%
and $-0.57 plus.minus 0.32$%. Recoil starts one order earlier.]

#fine[#link(data+"first_repeat_bins.csv")[All rate comparisons]   ·   #link(data+"first_repeat_tests.csv")[Tests]   ·   #link(data+"first_repeat_samples.json")[Events and seeds]   ·   #link(tests+"continuation/scale_repeat.py")[Estimator]]

#pagebreak()
#chapter("53","Validation   /   First-emission inputs",[Why a small inclusive shift can mislead],
[Compare the restored real term with the same Δ shower in each panel. Change the coupling and the incoming parton evolution in the Δr first step together.]) <inputmoves>

#image("first_input_shifts.svg",width:100%)
#fine[Absolute signed spectra divided by Δ. One standard error per bin. The two
series share the Δ denominator. Above, the axis is linear up to 10 GeV, then
logarithmic. Below, the final Drell–Yan and Higgs points include $abs(y)>=3.5$.
The top plots stop at $abs(y)=2.5$ because very few pairs reach larger rapidities.]

#headingline[Difference from Δ in the low-recoil selection]
#table(columns:(1.5fr,1fr,1fr,1fr),align:(left,right,right,right),inset:4.5pt,
 [Inputs for Δr],[Drell–Yan],[Higgs],[Top pair],
 [Hard calculation],[$+1.8 plus.minus 1.1$%],[$-13.1 plus.minus 1.4$%],[$+2.4 plus.minus 2.3$%],
 [Shower evolution],[$+4.4 plus.minus 1.1$%],[$-1.9 plus.minus 1.4$%],[$+8.5 plus.minus 2.4$%],
 [Recoil $chi^2$, hard],[78.2],[173.3],[21.4],
 [Recoil $chi^2$, shower],[75.7],[48.1],[45.5])
#fine[The $chi^2$ uses all 19 recoil bins with their covariance, including overflow.
The first two rows integrate the selections in the lower panels. Kernel 2,
#link(<restore>)[restoration], common shower ceiling, 2 × 2 × 1 folding.
The hard difference and hard luminosities are unchanged. Inputs follow #link(<transport>)[§48].]

*Drell–Yan.* Below 2 GeV, the hard-input result moves from $-13.9 plus.minus 2.8$%
at $abs(y)<0.5$ to $+28.6 plus.minus 4.0$% at $abs(y)>=3.5$. Changing the
evolution closes the central bin, leaving $+18.6 plus.minus 3.5$% forward.
At larger rapidity one incoming momentum fraction becomes small. The
relative gluon and sea-quark densities there enter backward evolution.
Changing the PDFs and coupling together fails to remove the full trend.

*Higgs and top.* The same change brings the Higgs spectrum closer to Δ
and moves top pairs further away. Above 30 GeV, the resulting differences
are $+0.14 plus.minus 0.55$% and $-1.39 plus.minus 0.52$%. Agreement in
that region places little constraint on the first few GeV.

#fine[#link(data+"first_transport_bins.csv")[Rates and errors]   ·   #link(data+"first_transport_tests.csv")[Tests]   ·   #link(data+"first_transport_samples.json")[Samples]   ·   #link(tests+"continuation/scale_spectra.py")[Analysis]]

#pagebreak()
#chapter("54","Validation   /   Shower interface",[Which part of the shower did we change?],
[MG generates the first emission. Pythia can now supply its coupling and incoming parton evolution independently. This tests how much of the recoil difference comes from those two inputs.]) <evoimpl>

#headingline[The four settings of #raw("deltar_evolution")]
A separate instance reads the nominal proton-beam shower settings at generation.
For option 3, the initial-state rate uses
$ L(t)= (alpha_s^"PS" (sqrt(t^2+p_(T 0)^2)))/(alpha_s^"hard" (mu_(R,R))) thin L_"PDF"^"PS" (t) . $
Both ends of each PDF ratio in #link(<transport>)[§48] use set 13.
This choice keeps the hard luminosities, the native subtraction and the
fixed-scale hard difference. Final-state radiation uses $alpha_s^"PS" (t)$
and no PDF factor. The shower runs at one loop with $alpha_s (m_Z)=0.118$.
If any of the four PDF values is nonpositive the evolution factor is
set to one. This convention needs special scrutiny at flavour thresholds.

#table(columns:(1fr,1.45fr,1.55fr,1.28fr,1.28fr,1fr),align:(left,left,left,right,right,right),inset:4pt,
 [Option],[Coupling],[PDF evolution],[$I$ (pb)],[$J$ (pb)],[Trials],
 [0],[Hard],[Hard],[23.24204],[23.34039],[1,222],
 [1],[Shower],[Hard],[23.24204],[23.36175],[1,202],
 [2],[Hard],[Shower],[23.24204],[23.31623],[1,236],
 [3],[Shower],[Shower],[23.24204],[23.33375],[1,236])
#fine[One $u overline(u)$ channel, 900 draws per iteration, two iterations and 200 events per run.
$I$ is the signed integral, $J$ the integral of absolute weights.
Digits show agreement at the same random points. The statistical error on $I$ is 0.47 pb.]

The signed sum is unchanged on each draw. The absolute integral and event
selection can move. At option 0 the event file and both audit files reproduce
the earlier binary byte for byte. On the same channel the grid reader refused
65 altered inputs and generated events with the original grid.

#headingline[Drell–Yan below 2 GeV with independent full samples]
#table(columns:(1fr,1.14fr,1.2fr,1.12fr,1.08fr),align:(left,right,right,right,right),inset:4pt,
 [Sample],[Events],[$sigma$ (pb)],[$abs(y)<0.5$],[$abs(y)>=3.5$],
 [Δ],[420,000],[$243.0 plus.minus 1.0$],[Reference],[Reference],
 [Δr, 0],[195,000],[$244.9 plus.minus 1.5$],[$-10.8 plus.minus 2.0$%],[$+20.8 plus.minus 2.5$%],
 [Δr, 3],[220,000],[$249.9 plus.minus 1.4$],[$-4.3 plus.minus 2.0$%],[$+17.4 plus.minus 2.3$%])
#fine[Last two columns give differences relative to Δ. Both Δr runs include the heavy-flavour guard, restored real term, kernel 2, shower ordering and a common ceiling. All three use 2 × 2 × 1 folding.]

With option 3, 472 of 220,000 events are negative (0.215%). There are
195 in $S_0$, 277 in $W$ and none in $F$. The #link(data+"first_live_dy_signed.csv")[bound audit]
finds 21 events above their unweighting limit, costing about 0.002% of the
absolute integral.

#panel(warn:true)[*The forward excess persists.* The eight-bin rapidity $chi^2$ drops
from 213 to 126. Above 30 GeV the rate changes relative to Δ by
$+0.3 plus.minus 0.7$% and $+0.2 plus.minus 0.6$%, respectively.
Agreement at high recoil leaves the first-emission kernel, its support
and the recoil map to be tested at small scales.]

#fine[#link("https://github.com/ValentinHirschi/pythia8/blob/8a2dd2c089eaedf77683eeaf5232cae76537ffc5/include/Pythia8Plugins/DeltaREvolution.h")[Shower inputs]   ·   #link(code+"deltar_shower.cc")[C interface]   ·   #link(data+"first_evolution_replay.json")[Channel replay]   ·   #link(data+"first_live_dy_events.csv")[Counts]   ·   #link(data+"first_live_dy_bins.csv")[Spectra]   ·   #link(data+"first_live_dy_tests.csv")[Tests]   ·   #link(data+"first_live_dy_samples.json")[Samples]]

#pagebreak()
#chapter("55","Validation   /   Rapidity and the Sudakov",[Why forward pairs radiate less],
[On 15,000 identical Drell–Yan Born states, the first-emission law alone predicts a forward excess of quiet events. It persists for light quarks.]) <ysud>

#image("first_rapid_sudakov.svg",width:100%)
#fine[Difference in no-emission probabilities. On the left the last bin includes $abs(y_B)>=3.5$.
On the right each event uses $max(t,q_0 (B))$. The grey strip lies below
1 GeV, where MG stops evolving. Errors use the paired difference per Born
state. Pythia supplies 120 showers per state for set 13 and 48 for set 15.]

#headingline[Separate the high-scale ratio from its evolution]
Write $r_P (t)=f_a^P (x_R,t) \/ f_b^P (x_B,t)$ and use the corresponding
real and Born factorization scales in $r_P (mu_F)$. Denote the hard set
by $H$ and the shower set by $P$. Apart from the spectator factor,
the two prescriptions for the relative luminosity are
$ underbrace(r_H (mu_F) (r_P (t))/(r_P (mu_F)), "evolution only")
   quad "and" quad underbrace(r_P (t), "full ratio") . $
The two agree if the sets give the same high-scale ratio. A forward pair probes a small momentum fraction on one side and a large one on the other.

#table(columns:(2fr,1fr,1fr,1.3fr),align:(left,right,right,right),inset:3.5pt,
 [Forward at 2 GeV],[Pythia],[MG],[Gap (pp)],
 [Set 13, evolution],[16.60%],[20.99%],[$+4.39 plus.minus 0.31$],
 [Set 13, full ratio],[16.60%],[17.30%],[$+0.70 plus.minus 0.30$],
 [Set 15, evolution],[23.51%],[23.91%],[$+0.40 plus.minus 0.35$])
#fine[1,466 forward Born events. All rows use one-loop shower running.
Set 15 is Pythia’s NLO set. Changing the reference changes the absolute
probability. The set-13 evolution gap is $+4.43 plus.minus 0.31$ pp on
1,460 light-flavour events and $+0.46 plus.minus 0.19$ pp for all central pairs.]

#panel(warn:true)[*Interpretation.* The set-13 evolution gap reaches 6.0 points at 5 GeV
and remains 5.1 points at 10 GeV. A continuation chosen below 1 GeV cannot
repair this gap. The full-ratio curve is a rate diagnostic. Changing the
hard PDF ratio only in the hazard can spoil the fixed-PDF cancellation.
Later emissions and signed matching terms also affect the final recoil.]

#fine[#link(data+"first_rapidity_survival.csv")[All flavours, scales and inputs]   ·   #link(<bornpair>)[Born sample]   ·   #link(<transport>)[Rate definitions]   ·   #link(tests+"sudakov/transport_analysis.py")[Paired estimator]]

#pagebreak()
#chapter("56","Folding   /   Integration at fixed Born kinematics",[Where do the 32 evaluations go?],
[Keep the Born point and the two radiation lists fixed. Change how the ordinary FKS integral samples the energy, angle and azimuth.]) <fold32>

#image("first_folding_points.svg",width:100%)
#fine[A single random shift before the importance map. Projecting out the polar angle leaves eight different pairs on the left and 32 on the right. The numbers count grid cells, each of which can have a different physical width.]

#headingline[One point in every marginal cell]
Number the radiation directions $d=1,2,3$ in the order $(xi,y,phi)$.
Let $f=(4,4,2)$, $g=(1,7,9)$ and $L=32$. MINT supplies a base cell
$n_d in {0, ..., L/f_d-1}$ and a uniform offset $u_d in [0,1)$.
With $s_d=f_d (n_d+u_d)$, evaluation $j=0,...,L-1$ visits
$ t_(j d) = (s_d + j g_d) mod L, quad
  i_(j d) = floor(t_(j d)), quad r_(j d)=t_(j d)-i_(j d). $
Since each $g_d$ is odd, $i_(j d)$ visits all 32 cells once. For cell edges
$x_(d i)$ write $h_(d i)=x_(d,i+1)-x_(d i)$. The physical integration
coordinate is $X_(j d)=x_(d,i_(j d))+r_(j d) h_(d,i_(j d))$. For an
integrand $H$ with the Born measure already factored out, MINT forms
$ hat(I)_X [H] = 1/L sum_(j=0)^(L-1) H(X_j)
  product_(d=1)^3 L h_(d,i_(j d)), quad
  op("E") hat(I)_X [H] = integral_([0,1]^3) H(X) dif^3 X. $

Each shifted point has the correct marginal law in the three-dimensional
cube. The independent variables before the importance map are the three components of a single shift. The evaluations are correlated. The rejection
envelope still uses $n_d$, whereas the Jacobian uses the visited cells.

#panel[*Can the folding increase?* The benchmark uses $4 times 4 times 2$,
one S copy and 32 cells. For nested extensions see #link(<nested>)[§64].
Cartesian factors are 1, 2, 4 or 8. Mode 3 also needs space for the two
radiation lists, excluding $8 times 8 times 8$.]

#fine[#link(code+"mint_module.f90")[MINT grid map]   ·   #link(code+"deltar_local.f")[Storage]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_folding.py")[Figure]   ·   #link(data+"first_mode3.mg7")[Run settings]   ·   #link(data+"first_mode3_fks.dat")[FKS card]   ·   #link(data+"first_mode3_grid.txt")[Grid marker]]

#pagebreak()
#chapter("57","Folding   /   Two more variance reductions",[Which fluctuations can we remove?],
[The sampled emitter, kinematics and flavours of a radiation site stay together when its list label changes. The second improvement works on the ordinary FKS integral.]) <foldcontrol>

#headingline[Integrate over the two possible list labels]
Given the union of two equal-intensity independent Poisson lists, each
site $p$ belongs independently to either list with probability $1/2$.
Let $k_(p a)$ be its probability for mark $a$ and $q_(p a)$ the ordering
scale. Define $b_p (t)=1-sum_(a:q_(p a)>t) k_(p a)$. With $V_l (t)$ the
product of $b_p (t)$ over list $l$, a complement row $X$ at threshold $t$
has conditional mean
$ op("E") lr([ F_X/2 (V_1+V_2) + C_X V_1 V_2 mid(|) "sites" ])
   = F_X product_p (1+b_p (t))/2 + C_X product_p b_p (t). $
Here $F_X$ multiplies the single-list survival and $C_X$ the product.
The code also averages the correlated weights of $S_0$ and $W$.
Enumerating the $2^n$ assignments $ell$ of $n$ sites gives the identity
$ overline(w)_e=2^(-n) sum_ell w_e (ell), quad
  sum_e abs(overline(w)_e) <= 2^(-n) sum_ell sum_e abs(w_e (ell)). $
Here $w_e (ell)$ is the signed weight of output row $e$ with assignment $ell$, including zeros for absent rows. The implementation
sweeps the ordered marks and evaluates the same average by products.

#headingline[Centre the collinear counterevent]
Set $a=1-y$, $a in [a_0,D]$, where $a_0$ is the covered ISR floor and
$D$ the FKS cone boundary. At fixed energy fraction $xi$ and azimuth,
let $r=hat(s)_R xi^2/(2 mu_F^2)$, with $hat(s)_R$ the real partonic
energy squared. The angular correction is
$ C_a (a) = r/(1+r a) - 1/(D-a_0) ln((1+r D)/(1+r a_0)),
    quad integral_(a_0)^D C_a (a) dif a = 0. $
A second term covers the union $U$ of angular intervals in which a recoil
can move a massless coloured Born leg across the jet cut. For
$a=a_0+(2-a_0)v^2$ and $v_D=sqrt((D-a_0)/(2-a_0))$, it is
$ C_U (a)=frac(bold(1)_U (a), a(1+r a)) -
  1/(2(2-a_0)v v_D) integral_U (dif z)/(z (1+r z)). $
Since $dif a = 2(2-a_0)v dif v$, the second summand of $C_U$ restores the integral of the first with opposite sign. Thus $integral_(a_0)^D C_U (a) dif a=0$. With
both controls enabled the code changes the finite collinear coefficient by
$-w_3 D(C_a+C_U)$, where $w_3$ multiplies the factorisation logarithm.
The massive bottom pair has no eligible massless final leg, so $U$ is empty.

#panel[*Where the controls enter.* Set #raw("deltar_isr_control") to 1
for the angular correction, 2 for the recoil correction with $r=0$, or
3 for both. The zero-integral identity uses the actual angular floor and
the union of intervals. It holds even if the linear recoil estimate is
poor. The correction applies to the ordinary projected weight. It leaves
the native MC subtraction histories untouched.]

#fine[#link(code+"deltar_first.f90")[Exact label sum]   ·   #link(code+"fks_singular.f")[Centred terms]   ·   #link(tests+"test_isr_control.py")[Integration tests]   ·   #link(tests+"test_label_average.py")[Enumeration tests]]

#pagebreak()
#chapter("58","Folding   /   Independent pilots",[Why the bottom pair improves so much],
[At the same 32 evaluations the lattice alone reduces the bottom-pair negative fraction by a factor of twelve. A further large gain comes from centring the initial-state contribution.]) <foldpilots>

#image("first_folding_pilots.svg",width:100%)
#fine[Independent runs of 30,000 and 50,000 events. Each row retains the changes above it, with a fresh grid and seed. The two panels have different logarithmic scales. Bars show one standard error from the generation proposals.]

#headingline[Separate the change of matching kernel]
The first five rows in the plot use the same matching law. In the sixth,
#raw("MCExplicitKLSum") sums the native subtraction histories at a common
real point, with their own projections, luminosities and Jacobians. The
outer FKS sector weights that sum. The resulting kernel enters both the
first emission and its subtraction. The signed real coefficient survives
at first order for unit leading evolution factor. Higher orders change.

#panel(warn:true)[*This law of the sum has been removed.* It moved rate
between Born configurations. #raw("MCExplicitKLSum") is off by default.
With mode 3 it now shares only the hard remainder among the histories.
All results with the history sum in this study use the earlier law.]

#let foldpil = tabledata("folding_pilots")
#let pilotrow(tag, label) = {
  let vals(k) = {
    let a = foldpil.find(r=>r.process==k and r.variant==tag)
    let v = float(a.pre_pct)
    let d = if k=="bb" {4} else {3}
    ([#fixed(v,d) ± #fixed(float(a.pre_se_pct),d)], fixed(float(a.seconds_per_effective),3))
  }
  (label,..vals("bb"),..vals("wpj"))
}
#table(columns:(1.75fr,1.24fr,.52fr,1.15fr,.52fr),align:(left,right,right,right,right),inset:3.5pt,
  [Lattice + list average],[$b overline(b)$ (%)],[s/eff.],[$W^+ j$ (%)],[s/eff.],
  ..pilotrow("latmean",[Neither addition]),
  ..pilotrow("kinematic",[ISR controls]),
  ..pilotrow("latboth",[History sum]),
  ..pilotrow("universal",[Both additions]))
#fine[Compare the last two rows to isolate the ISR controls at fixed history sum. Seconds per effective event include the grids, integration and generation, using $N_"eff"=N(1-2N_- / N)^2$ with the recorded count $N_-$.]

At fixed history sum, the bottom-pair $W$ contribution to the negative
fraction falls from 0.10975% to 0.01622%. One negative event survives in
30,000. All 323,394 proposals give $0.0180 plus.minus 0.0012$% before
the bound. A single observed count is a poor estimate at this precision.

#panel(warn:true)[*The history sum moves a spectrum.* At fixed ISR controls
the showered $W^+ j$ differential cross section in $0 <= d_2 < 10$ GeV rises by 5.19% (3.91
standard errors). The 16-bin absolute test gives a Holm-adjusted
$p=0.0113$. The production choice keeps the sum enabled.]

#fine[#link(data+"first_folding_pilots.csv")[Counts, errors and cost]   ·   #link(data+"first_folding_resolution.csv")[Jet resolution tests]   ·   #link(code+"montecarlocounter.f")[Native histories]   ·   #link(<fold32>)[Lattice]]


#pagebreak()
#chapter("59","Earlier survey   /   Original generation cuts",[How often is an event negative?],
[Each cell gives the percentage of negative hard events. Each row uses the same number $N$ of accepted records in every calculation.]) <campaign>

#let camp = tabledata("campaign")
#let campkeys = camp.filter(r=>r.method=="mc").map(r=>r.process)
#let campget(k,m) = camp.find(r=>r.process==k and r.method==m)
#let campnames = ("mc","d","df","r","rf","rb")
#let centneg(a) = {
 if a==none {return "—"}
 if int(a.all_neg)==0 {return "0"}
 let n = int(a.all_events)
 let p = calc.quo(200000*int(a.all_neg)+n,2*n)
 str(calc.quo(p,1000))+"."+str(1000+calc.rem(p,1000)).slice(1)
}
#let valrow(k) = {
 let a=campget(k,"mc")
 let cell(m) = {
   let r=campget(k,m)
   if m=="rb" {text(fill:teal,weight:"bold",centneg(r))} else {centneg(r)}
 }
 (text(weight:"semibold",a.label),nm(a.all_events),..campnames.map(m=>cell(m)))
}
#let ctable = (1.32fr,1.05fr,1fr,.88fr,.88fr,.88fr,.88fr,1.03fr)
#let hd2(a,b) = [#a \ #text(size:7.4pt,weight:"regular")[#b]]
#{
  set par(leading:2.2pt)
  table(columns:ctable, align:(left+horizon,)+(right+horizon,)*7,
    inset:(x:4pt,y:4.1pt),
    fill:(x,y)=>if y==0 {navy} else if x==7 {if calc.even(y) {tint} else {rgb("#f3faf8")}} else if calc.even(y) {rgb("#f3f6f8")},
    [Process],[$N$], hd2([MC\@NLO],[1 site]),hd2([Δ],[1 site]),hd2([Δ],[4 sites]),
    hd2([Δr],[1 site]),hd2([Δr],[4 sites]),hd2([Δr],[32 + KL]),
    ..campkeys.map(valrow).flatten())
}
#v(3pt)
#fine[Independent samples at 13 TeV with stable heavy particles. Here $j$ denotes a light jet in the hard process. Five-flavour $Z$ and $W^+j$ production differ from the dilepton calculations #link(<start>)[on the opening page]. A zero is an observed count. The one-sided 95% upper limit in the independent Bernoulli model is $1-0.05^(1/N)$.]

#headingline[Which comparison does each column make?]
The first three columns after $N$ use MC\@NLO and MC\@NLO–Δ, with
one radiation point or a $2 times 2 times 1$ average. The next two
use the local first-emission law at those same foldings. They share
the shower settings of the corresponding reference except for
the continuation scales and the recoil switch for colour-singlet Born states.

#panel[The last column uses #link(<fold32>)[32 shifted sites], conditional
averaging over the list labels and the two initial-state controls where
applicable. It also sums the compatible shower histories in the first
kernel. This last change can modify a distribution. The
#link(<foldpilots>)[two pilot samples] separate these effects.]

#fine[#link(data+"first_campaign.csv")[Individual counts and timing]   ·   #link(<campaigncost>)[Worker cost]   ·   #link(<campaignbound>)[Unweighting bounds]]

#pagebreak()
#chapter("60","Validation   /   Statistics and time",[What do the saved events cost?],
[The two panels use the same reference, folded MC\@NLO–Δ. Moving right reduces the negative fraction in the first panel and increases the cost in the second.]) <campaigncost>

#image("first_campaign.svg",width:100%)
#fine[The left panel uses the signed and absolute integrals $I$ and $J$ from integration, before the hit-or-miss step. The right panel uses the recorded signs. A factor of one denotes equal time. Both ratios and differences compare like processes.]

#headingline[Statistical gain and generation time]
For unit signs and an inclusive count let $f$ be the fraction of negative
records. A useful measure of statistical power is $N_"eff"=N(1-2f)^2$.
Let $T_0,T_1,T_2$ be the summed worker seconds spent adapting the grid,
integrating and generating records. The figure uses
$ f_-^"int" = 1/2 (1-I/J), quad
 t_"eff" = (T_0 + T_1 + T_2) / N_"eff", quad
 t_"gen" = T_2 / N_"eff". $

Relative to folded Δ, the median decrease across the 21 processes is
7.17 percentage points for four-site Δr and 12.21 for 32 sites with KL
from the integrals, or 8.09 and 11.96 from the files. The median
$t_"eff"$ ratios are 2.17 and 6.92. The timings span different machines.
Reusing grids makes $t_"gen"$ more relevant. Neither measure includes
queue time, showering or detector simulation.

#panel[For a downstream cost $t_d$ per record and two samples $a,b$,
compare $t_("eff",a)+t_d/(1-2f_a)^2$ and
$t_("eff",b)+t_d/(1-2f_b)^2$. A gain depends on the analysis cuts,
the sign balance in the selected bin and the experiment's workflow.]

#pagebreak()
#chapter("61","Validation   /   The unweighting bound",[Before and after the acceptance test],
[Each entry is the change in the expected negative fraction when the bound is enforced, in percentage points. Both estimates use exactly the same proposals.]) <campaignbound>

#let difbound(r) = {
  if r==none {return "—"}
  let x=float(r.clip_shift_pp)
  let e=float(r.clip_shift_se_pp)
  let sig=e > 0 and calc.abs(x)>3*e
  let sign=if x < 0 {"−"} else if x > 0 {"+"} else {""}
  let v=calc.max(calc.abs(x),e)
  let a=if v==0 {"0"} else if v < .001 {
    let power=calc.floor(calc.log(v,base:10))
    let scale=calc.pow(10.0,power)
    [(#sign#fixed(x/scale,1) ± #fixed(e/scale,1))#h(.8pt)$10^#power$]
  } else {
    let dec=if e > 0 and e < .0005 and v < 1 {4} else {3}
    let u=if e==0 {"0"} else if e < 0.5*calc.pow(10.0,-dec) {"<"+fixed(calc.pow(10.0,-dec),dec)} else {fixed(e,dec)}
    [#sign#fixed(x,dec) ± #u]
  }
  text(fill:if sig {rust} else {ink},size:8.65pt,weight:if sig {"semibold"} else {"regular"},a)
}
#table(columns:(1.05fr,1.54fr,1.54fr,1.54fr),align:(left,right,right,right),inset:(x:5.4pt,y:3.2pt),
  [Process],[Δr   ·   1 site],[Δr   ·   4 sites],[Δr   ·   32 + KL],
  ..campkeys.map(k=>(
   campget(k,"mc").label,..("r","rf","rb").map(m=>difbound(campget(k,m))))).flatten())
#fine[#text(fill:rust,weight:"semibold")[Coloured values] differ from zero by more than three paired standard errors before rounding. These flags are descriptive. A zero means no measured shift. Channels assigned no records contribute no proposals.]

#headingline[An audit on the same random draws]
At a proposed point write $A=sum_i frac(abs(w_i),U)$ and
$M=sum_i frac(max(-w_i,0),U)$, where $w_i$ runs over the signed candidate
records and $U$ is the trial bound. The acceptance is $min(1,A)$.
With $c=1/max(1,A)$, the within-channel difference is
$ delta f_- = (sum_p c_p M_p)/(sum_p c_p A_p)
              - (sum_p M_p)/(sum_p A_p). $

Here $p$ includes every rejected proposal. Average the two fractions
with the same channel allocations, retaining their covariance.
A negative value means the hit-or-miss stage suppresses the contribution
of negative weights to the accepted sample.

#panel(warn:true)[The shift exceeds three paired standard errors in 21 of the 42 original
Δr samples and 11 of the 21 samples with 32 sites and KL. It can have either
sign. Compare the #link(<campaigncost>)[integrated fractions] to distinguish
cancellation from selective losses in unweighting.]


#pagebreak()
#chapter("61b","Validation   /   Unweighting",[Do the showered differences survive?],
[Change the bound on both sides of the comparison, retaining the recorded events, the shower responses and the original five-method bin edges.]) <boundresponse>

#image("first_shifts.svg",width:100%)
#fine[Percentage of testable bins where the difference from four-site Δ moves by at least one original combined standard error. Each side needs 20 entries, the reference must exceed twice its error and the gap must have nonzero error. The panels use different scales. #link(data+"first_shifts_summary.csv")[Counts]  ·  #link(data+"first_shifts_selected.csv")[Selected bins]]

#headingline[Reweighting the hits in each channel]
Let $r=A$ of §61, evaluated with the nominal bound at factor 2. The hit
probability is $min(1,r)$. Increasing the factor to $L>=2$ changes the
acceptance probability by the ratio
$ min(1,2r/L)/min(1,r) = 2/L min(L/2,max(1,r)) equiv 2/L a . $
Average over the hits in generation channel $c$. Define
$b_i=a_i/overline(a)_c$, $q_i=b_i-1$ and $x_i$ as the signed number
of fills from event $i$. Write $m_c=overline(b x)_c$ and
$h_c=overline(q x)_c$. For $n_c$ hits, $N=sum_c n_c$ and integrated
absolute rate $J plus.minus delta J$, the shift and its linearised variance are
$ D=J/N sum_c n_c h_c , quad
  V(D)=(J/N)^2 sum_(c:n_c>1) n_c/(n_c-1)
   sum_(i in c) (q_i dot (x_i-m_c)-h_c)^2 + (D frac(delta J,J))^2 . $
The centred term includes the fitted denominator. A singleton has no
internal estimate of its dispersion. Empty channels cannot be recovered.
#link(data+"first_shifts_support.csv")[Channel coverage]

#headingline[How much can clipping explain?]
At $L=8$ the gap to folded Δ moves by at least one original error
in 28 of 18,358 bins for four-site Δr and 50 of 18,353 for 32 sites with KL.
Removing the cap gives 547 and 392. At $L=8$, all 244 and 187 gaps of
at least four errors retain their sign and at least half their size.
These overlapping bins measure sensitivity on the observed support.

#panel(warn:true)[In the uncapped limit the two-jet bin of $W^+ j j$
moves by $+148 plus.minus 127$ pb from $-298$ pb. It retains just 50.5%
of the gap. With a #link(data+"first_shifts_normalisation.csv")[single global normalisation]
it retains 42.5%. Neither estimate constrains an unobserved tail.]


#pagebreak()
#chapter("62","Validation   /   An independent perturbative reference",[Where one more parton is needed],
[When a Born event cannot enter a bin, the first nonzero perturbative coefficient comes entirely from the real tree amplitude.]) <resolvedtree>

#image("first_resolved.svg",width:100%)
#fine[Each point is a signed showered bin integral divided by the common tree result. Markers are displaced within bins. Bars include the independent integration error. The shaded band varies both tree scales together by factors of $1/2$ and 2. All methods share the same denominator.]

#let resrates=tabledata("resolved_tree")
#let resrow(k,h,label) = {
 let rows=resrates.filter(r=>r.process==k and r.region==h)
 let row=rows.first()
 let norm=fixed(float(row.tree_pb),1)+" ± "+fixed(float(row.tree_se_pb),1)
 let ratio(m) = {
  let x=rows.find(v=>v.method==m)
  if x==none {"—"} else {fixed(float(x.shower_ratio),3)+" ± "+fixed(float(x.shower_ratio_se),3)}
 }
 (label,norm,ratio("df"),ratio("rf"),ratio("rb"))
}
#table(columns:(1.35fr,1.2fr,1fr,1fr,1fr),align:(left,right,right,right,right),inset:(x:3.6pt,y:3.8pt),
 [Selection (GeV)],[Tree (pb)],[Δ, 4 sites],[Δr, 4 sites],[Δr, 32 + KL],
 ..resrow("z","10_56",[$p_T (Z)$ 10–56]),
 ..resrow("z","112_200",[$p_T (Z)$ 112–200]),
 ..resrow("wpj","20_50",[$d_2$ 20–50]),
 ..resrow("wpj","60_80",[$d_2$ 60–80]),
 ..resrow("wpj","jj30",[$N_j >= 2$, 30]),
 ..resrow("wpj","jj50",[$N_j >= 2$, 50]))
#fine[For $W^+j$ require a generation jet above 30 GeV in the $k_T$ algorithm with $R=0.7$. Here $d_2$ is the square root of the $k_T$ two-to-one distance for $R=1$. The last two rows count anti-$k_T$ jets with $R=0.4$ and $abs(eta)<4.5$ above the stated threshold.]

#headingline[Which channels belong in the comparison?]
For each tree point evaluate the higher-multiplicity Born routines with
the same hard PDFs, using $mu_R=mu_F=(m_(T,V)+sum_i p_(T,i))/2$ for
boson $V$ and partons $i$. The lower-multiplicity real channels cover all
30 ordered flavour assignments for $Z j$ and 102 of 114 for $W^+j j$.
The extra 12 contribute 1.02 pb to the inclusive two-jet row at 30 GeV
and are kept separate. Two phase-space maps each use 16 independently
scrambled Sobol nets of $2^16$ points.

#panel(warn:true)[*Scope.* At a physical coupling the shower contains
higher-order radiation. Even at large recoil the prescriptions need
not agree. At 112–200 GeV the two four-site $Z$ ratios are 1.10 and
1.20. This test gives a common leading coefficient in a resolved
region. It cannot establish accuracy at small recoil.]

#fine[#link(data+"first_resolved_tree.csv")[All 35 selections, variations and signed migrations]]

#pagebreak()
#chapter("62b","Validation   /   Inclusive top pairs",[Where do the differences arise?],
[We follow each stable $t overline(t)$ pair from its hard record to the end of showering. Each prescription supplies 65,000 independent events. These windows were chosen after examining the showered spectra.]) <pairmove>

#image("first_top.svg",width:100%)
#fine[Each point subtracts the four-site $Delta_r$ cross section from the 32-site result with the history sum. The change is the signed rate entering the bin less the rate leaving it, differenced between methods. The last row of the left panel overlaps the three above it. On the right the exact cut is $2.5 <= log_10 (p_T slash "GeV") < 2.7$.]

#headingline[Preserve the pairing]
For a given bin let $h_i$ and $t_i$ be its indicators before and after
the shower, $s_i$ the sign of event $i$, and $N$ the event count.
Use $v_i=h_i$, $t_i$ or $t_i-h_i$ in turn, and set $X=sum_i s_i v_i$.
For an integrated absolute rate $J ± delta J$ our estimate and variance are
$ hat(sigma)_v = J X/N, quad
  V_v = (J/N)^2 (N sum_i v_i^2-X^2)/(N-1) + (delta J X/N)^2 . $
The two methods have independent runs. The three stages of the
#link(data+"first_top.csv")[comparison] share events. For a charge
difference we also subtract the indicators within each event.

#headingline[Low mass and high transverse momentum]
Between 340 and 440 GeV the excess of $9.00 ± 2.01$ pb at the hard
stage changes by only $+0.20 ± 0.31$ pb during showering. The two
side bands outside 360–400 GeV contribute $+3.16 ± 1.59$ pb after
showering. In the high-$p_T$ selection, the average deficit is
$1.72 ± 0.49$ pb. The difference of the two charge shifts is
$-0.05 ± 0.55$ pb. The two charges cannot count as independent tests.

#panel(warn:true)[*Starting configurations matter.* Compare now with folded
$Delta$. For $Delta phi >= 19 pi/20$, requiring $p_T > 30$ GeV and
$abs(y)<2.5$ for each top, the hard difference of $-309.09 ± 2.68$ pb
becomes $+13.36 ± 2.24$ pb. Exactly back-to-back hard pairs carry
665.9 pb in folded $Delta$ and 1.2 pb in 32-site $Delta_r$ before
the cuts. The continuation acts on very different hard records.
This comparison cannot isolate a shower effect.]

#fine[#link(data+"first_top_cells.csv")[Signed paired counts] · #link(data+"first_top_sources.csv")[Run identities] · #link(branch+"dev/notes/amcatnlo_deltar/first_top.py")[Reproduce]]

#pagebreak()
#chapter("63","Validation   /   Bottom production",[Where the soft recoil goes],
[The same calculation that strongly reduces the number of negative events also changes the recoil spectrum. The first bin contains a point contribution at zero.]) <bottomrecoil>

#image("first_bottom.svg",width:100%)
#fine[The shaded interval covers the first 0.25 GeV. The markers are displaced within bins. The errors include the independent normalisation uncertainties. All ratios have the same denominator. The pair consists of the two outgoing heavy quarks before hadronisation.]

#let brates=tabledata("bottom_rates")
#let btab(r) = {
 let title=("df": "Δ, 4 sites", "rf": "Δr, 4 sites","rb": "Δr, 32 + KL")
 let micro(f) = fixed(float(r.at(f+"_pb"))*1e-6,2)+" ± "+fixed(float(r.at(f+"_se_pb"))*1e-6,2)
 let frac=if r.fraction=="" {"—"} else {
  fixed(100*float(r.fraction),1)+" ± "+fixed(100*float(r.fraction_se),1)+"%"
 }
 (title.at(r.method),nm(r.born),nm(r.zero_count),micro("zero"),micro("first"),micro("above"),frac)
}
#table(columns:(1.24fr,.84fr,.71fr,1.21fr,1.25fr,1.27fr,1.25fr),align:(left,right,right,right,right,right,right),inset:(x:3.3pt,y:4pt),
 [Sample],[Born],[Zero],[$sigma_0$],[$sigma_1$],[$sigma_2$],[Share],
 ..brates.map(r=>btab(r)).flatten())
#fine[Born and Zero are counts. The three signed rates in μb select $p_T < 10^(-9)$ GeV, the full first bin, and 0.25–1.75 GeV. The share is the change in $sigma_0$ divided by the change in $sigma_1$, each measured from folded Δ.]

#headingline[A signed rate and an event count answer different questions]
Each sample contains 30,000 events. In folded Δ, 724 of 17,805 Born
records remain unbranched and their signs sum to 590. Four-site Δr
has 316 such events with sign sum 240. With 32 sites and the history
sum, 241 of 434 Born records remain unbranched, all positive. Thus
the rate at zero is $241 J/30000$ in the last sample. Only one of
its 30,000 events is negative, outside the first bin.

#headingline[How the zero contribution was identified]
We replayed the reference shower with the original seed and passive
branch recording. The four analysis streams agree byte for byte with
their archived files. The three counts at zero are unchanged with a
1 MeV threshold. A real hard record can remain unbranched and still
carry recoil.

#panel[In the 32-site comparison, the point contribution accounts for
$90.7 plus.minus 2.5$% of the first-bin difference. The error keeps
the covariance of these nested selections. The remaining deficit in
that bin is $0.64 plus.minus 0.18$ μb. From 0.25 to 1.75 GeV, the
deficit is $13.86 plus.minus 1.23$ μb. The populations entering the
shower differ, so this alone cannot measure a survival probability.]

#fine[#link(data+"first_bottom_rates.csv")[Signed counts and rates]   ·   #link(data+"first_bottom_bins.csv")[Spectrum to 15 GeV]   ·   #link(<foldpilots>)[Origin of the sign reduction]]

#pagebreak()
#chapter("63b","Validation   /   Bottom production with a boson",[Jet resolution and recoil in bottom pairs with a Z],
[In $b overline(b) Z$ production, a sizeable difference between the two folded $Delta_r$ samples is already visible before showering. Following the 10,000 records of each prescription through its shower tells us how that difference changes.]) <bbzmove>

#image("first_bbz.svg",width:100%)
#fine[The last panel measures the intersection of the first two selections. The resolution $d_2$ is the $k_T$ transition from two jets to one, with radius 1 and no jet cuts. We use all final light and bottom quarks, antiquarks and gluons. Recoil uses the tagged bottom pair and the $Z$. The windows were selected after examining the spectra.]

#headingline[Before and after the shower for $d_2 < 10$ GeV]
#let bzr=tabledata("bbZ_rates")
#let bzcell(m,s)={
 let r=bzr.find(x=>x.method==m and x.window=="d10" and x.stage==s)
 let a=float(r.pb)
 (if a < 0 {"−"} else {""})+fixed(a,1)+" ± "+fixed(float(r.se_pb),1)
}
#table(columns:(1fr,1.3fr,1.3fr,1.3fr),align:(left,right,right,right),inset:(x:4pt,y:3pt),
[Prescription],[Hard (pb)],[Net change (pb)],[Showered (pb)],
..bzr.filter(r=>r.window=="d10" and r.stage=="hard").map(r=>(r.label,bzcell(r.method,"hard"),bzcell(r.method,"migration"),bzcell(r.method,"shower"))).flatten())
#fine[Use the #link(<pairmove>)[paired estimator] for each change. The net change equals the signed rate entering the window minus the signed rate leaving it. Errors on these changes include the correlation between the two stages.]

#headingline[A common excess in different windows]
For $d_2$ the 32-site sample with KL exceeds four-site $Delta_r$ by
$50.4 plus.minus 9.3$ pb before showering. It loses less weight to the
complement, increasing the gap by $24.6 plus.minus 6.1$ pb. For the
transverse recoil the gap instead falls by $12.1 plus.minus 7.1$ pb.
After showering the shared window accounts for $62.1 plus.minus 6.9$ pb
of the $75.0 plus.minus 8.2$ pb difference in the first panel.
Restoring excess weights by channel leaves 70.2 pb in that panel.
The inclusive hard rates differ by $-2.3 plus.minus 13.0$ pb.

#fine[#link(data+"first_bbZ_cells.csv")[Paired counts]  ·  #link(data+"first_bbZ_rates.csv")[Six prescriptions]  ·  #link(data+"first_bbZ_differences.csv")[Differences]  ·  #link(branch+"dev/notes/amcatnlo_deltar/first_bbz.py")[Reproduce]]


#pagebreak()
#chapter("63c","Validation   /   The history sum",[The history sum and folding in bb̄Z],
[The two samples in §63b differ both in their treatment of shower histories and in their numerical estimators. A third calculation uses the full KL sum with the original four-site Cartesian folding.]) <bbzkl>

#let bk-d=tabledata("bbZ_kl_contrasts")
#let bk-n=("rf":"4","rk":"4 + KL","rb":"32 + KL")
#let bk-num(x)={
  let a=float(x)
  (if a < 0 {"−"} else {"+"})+fixed(a,1)
}
#let bk-p(x)=if x=="" {"—"} else if float(x) < 0.001 {"< 0.001"} else {fixed(float(x),3)}
#let bk-line(r)=(
  [#bk-n.at(r.candidate) − (#bk-n.at(r.reference))],
  bk-num(r.hard_pb),bk-num(r.migration_pb),
  [#bk-num(r.diff_pb) ± #fixed(float(r.se_pb),1)],bk-num(r.channel_pb),bk-p(r.p_holm))
#headingline[Three independent samples with 10,000 events each]
#table(columns:(1.38fr,.62fr,.67fr,1.07fr,.72fr,.77fr),align:(left,right,right,right,right,right),inset:(x:3.2pt,y:3.2pt),
[Difference],[Hard],[Net move],[Showered],[Restored],[Adj. $p$],
..bk-d.map(bk-line).flatten())
#fine[Signed rates below $d_2=10$ GeV in pb. The adjusted probabilities use only the first two showered contrasts. The fourth number restores excess weights within each channel.]

#let bk-w=tabledata("bbZ_kl_workers")
#let bk-rate(k)=fixed(float(bk-w.find(r=>r.sample==k).pre_pct),2)+"%"
Most of the shift in $d_2$ appears with the history sum at four sites.
The negative fraction before clipping falls from #bk-rate("rf") to
#bk-rate("rk") at this step, then to #bk-rate("rb") with 32 sites, the shifted
lattice, label averaging and both ISR controls. The two changes share the
four-site KL sample with opposite signs (covariance $-43.72$ pb² after
showering). Independent grids, a source revision and finite bounds
limit attribution to a single change.

#headingline[Same proposals, different subtraction terms]
#image("first_bbz_kl.svg",width:100%)
#fine[Contributions from $g g -> b overline(b) Z g$ assigned to the incoming or outgoing outer splitting legs. The labels refer to the mapping, independently of the history that supplied each term. The two panels use different scales. Errors combine paired proposal and integration terms.]

Replay all 187,515 proposals, retaining every rejected trial. In a second
evaluation replace the history sum by the local MC and soft terms in the folded
points and in both radiation lists. Recompute all subsequent factors. Using
the original absolute mass in the denominator gives the change in a signed
component before event writing. Both calculations preserve the total signed
weight. The original event files and two audit streams agree byte for byte.

#panel[The second evaluation supplies no showered sample. The common bound
uses the production overshoot factor on both evaluations. The third check
omits the first proposal in each worker. Channels with no production events
account for 0.34 pb of the 1,191.51 pb absolute rate.]

#fine[#link(data+"first_bbZ_kl_cells.csv")[Paired cells] · #link(data+"first_bbZ_kl_contrasts.csv")[Three contrasts] · #link(data+"first_bbZ_kl_changes.csv")[Fixed-proposal shifts] · #link(branch+"dev/notes/amcatnlo_deltar/first_bbz_kl.py")[Reproduction]]

#pagebreak()
#chapter("64","Folding   /   Extending the shifted lattice",[What does each doubling buy?],
[The 21-process comparison fixes 32 sites. Three optional extensions of the same grid sample the FKS integrand more densely at fixed Born kinematics.]) <nested>

#image("first_nested.svg",width:100%)
#fine[Flat coordinates in units of one grid cell. At the same shift, even indices (green dots) recover the preceding rule and odd indices (rust crosses) give its translate. Reusing a seed need not give the same shift.]

#headingline[Translation precedes the nonuniform grid map]
Use the cell edges and widths of #link(<fold32>)[§56]. In the order
$(xi,y,phi)$ let $f=(f_1,f_2,f_3)$ and $N=f_1 f_2 f_3$. For zero-based
fold indices $0 <= k_d < f_d$ set $j=k_1+f_1 k_2+f_1 f_2 k_3$.
Write $s_d=f_d (n_d+u_d)$ for the shift in the 32-cell grid. At fixed
Born variables the integration measure makes the three $s_d$ independent
and uniform on $[0,32)$. The mapped rule is
$ t_(j d) &= (s_d+32 j g_(N d) / N) mod 32, quad i_(j d)=floor(t_(j d)), \
  X_(j d) &= x_(d,i_(j d))+(t_(j d)-i_(j d)) h_(d,i_(j d)), quad
  A_N (s) = 1/N sum_(j=0)^(N-1) H(X_j) product_(d=1)^3 32 h_(d,i_(j d)). $

#table(columns:(1fr,.6fr,1.4fr,1.3fr,1.5fr),align:(left,right,right,right,right),inset:(x:4pt,y:3.2pt),
 [Folding $f$],[$N$],[Generator $g_N$],[Visits per cell],[Slots for both lists],
 [4 × 4 × 2],[32],[(1, 7, 9)],[1],[480],
 [4 × 4 × 4],[64],[(1, 39, 9)],[2],[512],
 [8 × 4 × 4],[128],[(1, 39, 9)],[4],[512],
 [8 × 8 × 4],[256],[(1, 167, 137)],[8],[512])
#fine[Set #raw("deltar_lattice") true and keep one S copy. IDE 18 records the tuple and the flag. Rebuild the executable and retrain the grid and bounds after changing the rule. A full list causes no loss of marks. An extra mark stops the run.]

#headingline[The variance can stay unchanged]
For each doubling, $g_(2N) = g_N mod N$ component by component. For a fixed
integrand and grid, let $A=A_N (s)$ and $A'=A_N (s+16 g_(2N)/N)$, with
shifts taken modulo 32. Splitting the sum into even and odd indices gives
$ A_(2N)=(A+A')/2, quad op("Var")(A_(2N))=op("Var")(A)-1/4 op("E")[(A-A')^2]. $
The equality uses identical marginal laws and finite second moments. For
the flat grid, $H(X)=cos(2 pi (X_1-4 X_2+3 X_3))$ is constant along every
listed orbit. The integer mode $(1,-4,3)$ has dot product divisible by $N$
with every $g_N$. Its variance stays $1/2$ across shifts. Forcing the three
shift components equal would even bias its mean from zero to one.

#fine[#link(code+"mint_module.f90")[Grid map]   ·   #link(tests+"test_grid18.py")[Exact point and storage checks]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_nested.py")[Rebuild the figure]]

#pagebreak()
#chapter("65","Folding   /   Testing the coordinates",[Can a different generator improve the lattice?],
[We evaluate each rule on the same proposals, before deciding which hard events to keep. The two processes probe very different negative fractions.]) <screenfold>

#image("first_lattice_scan.svg",width:100%)
#fine[Negative fraction in percent before clipping. Green circles show the reference at each size. Squares show the five alternatives. Bars are one standard error at fixed channel integrals. The left panel uses a logarithmic scale. The dashed lines mark the 32-site reference. The 128-site reference here extends the 32-site rule directly. Its third component differs from that of the recursive rule in #link(<nested>)[§64].]

#headingline[How to reuse an older integration grid]
Take the independent pilot grids with the explicit history sum. Each of 52 and 59 generation splits contributes 108 draws, respectively. For a
draw $i$ from a density proportional to the old bound $U_i$, write
$w_(i a r)$ for record $a$ with rule $r$, including the Jacobians.
In each physical integration channel $c$ pool the draws of its generation
splits. Let $M_c$ be its archived absolute integral, and $r_0$ the rule
$(1,7,9)$ with 32 sites. The estimators are
$ j_(i r) &= sum_a abs(w_(i a r))/U_i, quad
  n_(i r) = sum_a max(0,-w_(i a r))/U_i, \
  hat(T)_r [x] &= sum_c M_c (sum_(i in c) x_(i r))/(sum_(i in c) j_(i r_0)), quad
  hat(f)_r = frac(hat(T)_r [n],hat(T)_r [j]). $
The unknown normalisation of the proposal cancels channel by channel.
The ratios can have finite-sample bias. We propagate the joint covariance
of the channel means, retaining their common denominator. The first
emission prescription stays fixed. A common random stream need not give
identical history choices on coincident sites.

#headingline[Why the smallest central value is inconclusive]
For each challenger subtract the same-size reference fraction, divide by
the 32-site fraction in that process and average the two changes with equal
weight. Require both changes to be negative and the average below zero by
more than 2.576 paired standard errors (five two-sided tests at family level 0.05).
Only the 64-site $(1,27,15)$ rule improves both central values. Its average
is $-5.41 plus.minus 5.53$ percent of the 32-site fraction.
One bottom-pair draw supplies 84% of the negative mass of the 64-site
reference. Increasing the number of sites from 32 to 64 costs about 1.5
times as much per proposal in both processes. These timings exclude
grid training and unweighting.

#fine[#link(data+"lattice_screen.csv")[Point estimates]   ·   #link(data+"lattice_test.csv")[Paired comparisons]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_lattice_scan.py")[Rebuild the figure]]


#pagebreak()
#chapter("66a","Folding   /   Independent confirmation",[Does finer folding repay its cost?],
[We double the rule at fixed Born kinematics. Each comparison keeps the same two lists of proposed emissions and uses a separate random stream for each point of the 256-site orbit.]) <holdout>

#image("first_holdout.svg",width:100%)
#fine[Negative fraction before clipping. Lines guide the eye. Bars run from the 2.5th to the 97.5th percentile of 1,999 paired resamples within channels. CPU is measured per proposal relative to 32 sites. Integration, event selection and the shower are excluded.]

#headingline[Two ways to compare a pair of rules]
Take the independent pilot grids of #link(<screenfold>)[§65], with 288 new
proposals per split. A draw includes the base shift, both radiation
lists and all extra random choices needed to evaluate the integrand.
Use $N$ and $2N$ with the #link(<nested>)[nested generators]. A direct
comparison subtracts the fraction $hat(f)_N$ from $hat(f)_(2N)$. A second
comparison for the gain from a single doubling pools the parent and
its translated copy before forming their fraction. With the notation
of #link(<screenfold>)[§65], define
$ overline(f)_N =
  (hat(T)_N [n]+hat(T)'_N [n])/(hat(T)_N [j]+hat(T)'_N [j]),
  quad G_N=overline(f)_N-hat(f)_(2N). $
Here a prime denotes the translated half of the same orbit. The two
parent estimates have the same marginal law. Keeping their covariance
with the child is essential for the error on $G_N$.

#headingline[What pointwise cancellation requires]
Let $a$ identify corresponding signed records. Missing records have
zero weight. If the phase-space map, discrete choices and shower
continuation agree on common points, and the weight is linear in the
folded inputs at fixed lists, then
$ w_(2N,a) = 1/2 (w_(N,a)+w'_(N,a)), quad
  sum_a abs(w_(2N,a)) <= 1/2 sum_a (abs(w_(N,a))+abs(w'_(N,a))). $
The inequality follows by the triangle inequality. It compares one
orbit to both halves together. A common seed alone can assign different
colour draws when the code visits the points in a different order.

#fine[#link(data+"lattice_holdout.csv")[Estimates, paired shifts and direct closure checks]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_holdout.py")[Rebuild the figure]]


#pagebreak()
#chapter("66b","Folding   /   Evidence at larger N",[How much cancellation remains?],
[Pairing each new rule with both of its halves removes much of the noise in a direct comparison. It also tests a stricter identity than equality of the integrated rates.]) <doublings>

#let lc=csv("data/lattice_holdout.csv", row-type: dictionary)
#let lrow(v) = {
 let k = v.process
 let n = int(v.sites)
 let places = if k=="wpj" {4} else {if n < 128 {6} else {7}}
 let gain = if n==32 {"—"} else {
  let p = if k=="wpj" {4} else {if n==256 {7} else {5}}
  fixed(float(v.gain_pp),p)+" ± "+fixed(float(v.gain_pp_se),p)
 }
 let weight = fixed(100*float(v.top1_share),1)+"%"
 let sign = if n==32 {"—"} else {
  let y = float(v.signed_change_pct)
  (if y < 0 {"−"} else {"+"})+fixed(y,3)+" ± "+fixed(float(v.signed_change_pct_se),3)
 }
 (if k=="bb" {[$b overline(b)$]} else {[$W^+ j$]},str(n),
  fixed(float(v.pre_pct),places),gain,weight,sign)
}
#table(columns:(.56fr,.45fr,.91fr,1.81fr,.87fr,1.46fr),align:(left,right,right,right,right,right),
 inset:(x:3.1pt,y:4pt),
 [Born],[Sites],[$hat(f)$ (%)],[$G_(N)$ (points)],[Peak],[$delta I$ (%)],
 ..lc.map(lrow).flatten())
#fine[Each gain compares the indicated child with two half-rules of size $N$. Peak is the share of negative mass in the largest contributing proposal. The final column is the relative change in the signed estimate from the 32-site rule with its paired standard error, conditional on the original channel masses.]

#headingline[Changing the requested loop precision on the first call]
Thirteen of the 14,976 bottom-pair draws miss the signed midpoint at
the first doubling by more than $10^(-8)$ of the larger absolute mass.
Five exceed the convexity bound. All occur on first calls. For each of
the 52 first draws MadLoop uses $10^(-6)$ for the pole check and
$10^(-3)$ thereafter. In 22 cases it rescues the first result at
quadruple precision and accepts the next in double precision, including
all discrepancies. Keeping $10^(-6)$ throughout in a separate
#link(data+"lattice_precision.csv")[replay] reduces the largest component
residual to $1.32 times 10^(-13)$. All original estimates stand.
Later doublings and all 16,992 $W^+ j$ proposals pass the original test.

Write $V$ for the projected finite virtual term and $a,b$ for the first
two evaluations at identical coordinates. Over both precision settings,
$ max abs((I_a - I_b) - (V_a - V_b)) / max(J_a,J_b) < 9.2 times 10^(-14). $
The virtual term accounts for the shift before the event weight is
partitioned among no emission, first emission and finite remnants.

#headingline[Why the small error on a gain is compatible with a noisy rate]
Define $I_N$ and $I'_N$ by summing signed weights over the two halves
with the same channel normalisation. If the midpoint identity holds,
the change from the original half is
$ I_(2N) - I_N = 1/2 (I'_N - I_N). $
Thus a large fluctuation common to the child and its two pooled parents
can cancel in $G_N$ while fluctuations between the halves remain in
the direct comparison. For bottom pairs, the
256-to-32 signed shift is $+0.488 plus.minus 0.289$%. The percentile
interval is $[0.020,1.152]$%, and omitting just one influential proposal
would reduce the shift to $+0.250$%. The evidence is sensitive to the
sampling of rare contributions. In $W^+ j$, going from 32 to 64 sites
costs 53% more per proposal for a pooled gain of 0.0705 point. The two
later gains are smaller still. The relevant production test needs new
grids, unweighted events and showered distributions.

#pagebreak()
#chapter("66c","Folding   /   Transfer between processes",[Can a Born configuration predict the gain?],
[We use the unmerged $W^+$ grids with zero, one and two jets. A rule chosen before drawing the radiation can spend more sites near a generation boundary without using the outcome of a trial.]) <score>

For a Born projection passing cuts, let $p$ be the transverse momentum of its
softest outgoing massless coloured leg and $c$ the jet threshold. Set
$ u=log(p/(p-c)) sqrt(alpha_s (C_1+C_2+C_s)/pi), quad h=1.18438843 . $
Here $log$ denotes the natural logarithm, the coupling is evaluated at the Born scale
and $C_1,C_2,C_s$ are the Casimirs of the two incoming legs and the softest leg.
With no eligible leg, threshold or projection, take $u=0$. At $u >= h$
join a second half to the 32-site rule. The exploratory extensions from
64 and 128 sites require $u>=sqrt(2) h$ and $u>=2h$, respectively.

#image("first_transfer.svg",width:100%)
#fine[Each point compares a pooled parent with its child on identical draws. The three gains use different parents. Bars show one conditional sampling error. The zero-jet state never triggers an upgrade. Doubling all its proposals gives $0.0000055 ± 0.0000033$ points at the first step.]

#let ta=tabledata("transfer")
#let tl=tabledata("transfer_levels")
#let take64(r)={
 let l=tl.find(x=>x.process==r.process and x.rule=="score64")
 let unit=x=>fixed(float(x),1)
 let multi=if r.process=="wp" {[$W^+$]} else if r.process=="wpj" {[$W^+ j$]} else {[$W^+ j j$]}
 (multi,[#r.doubled / #r.proposals],fixed(float(l.cpu_ratio),3),
 [#unit(r.mass_upgraded_pct)%],
 if r.capture_pct=="" {"—"} else {[#unit(r.capture_pct) ± #unit(r.capture_pct_se)%]},
 if int(r.doubled)==0 {"—"} else {unit(r.gain_neff)})
}
#table(columns:(.79fr,1.19fr,.86fr,1fr,1.42fr,.83fr),align:(left,right,right,right,right,right),inset:(x:4pt,y:3.4pt),
 [Born],[Upgraded],[CPU / 32],[Mass],[Retained],[Count],
 ..ta.filter(r=>r.rule=="score64").map(take64).flatten())
#fine[The first doubling only. Mass gives the upgraded fraction of the nominal absolute rate. Retained is the share of negative mass saved relative to doubling everywhere. We leave this blank when the full gain is within three errors of zero. Count is the squared sum of absolute gains divided by their sum of squares.]

The two-jet test covers 129 of 136 channels, or 99.985% of the absolute rate.
Only about seven draws effectively determine its selected gain. With the
envelope normalisation of #link(<directcheck>)[§75a] and fixed proposal counts,
the retained share becomes $52.5 ± 12.6$%. Timings cover the evaluation of
proposals. This test uses a complementary half, whereas the separate learned
rule can select 16 points and uses two independent shifts at 64. The study
measures neither unweighting throughput nor the effect of the merging veto.


#pagebreak()
#chapter("67","Validation   /   A conditional shower test",[Which branch changes the recoil?],
[The zero-recoil contribution in #link(<bottomrecoil>)[§63] suggests looking at the probability of no emission. To separate this question from cancellations between signed events, we give the two algorithms identical Born states.]) <survivalbb>

#image("first_bb_survival.svg",width:100%)
#fine[Left, differences in the probabilities for the first accepted branch at a scale above the indicated threshold, in percentage points. “None” includes a softer branch or an entirely empty shower. Right, correlated contributions to the last difference below. Errors use the 52 fixed split populations and keep every copy of a given state together.]

#headingline[Hold the incoming flavours, momenta and colour lines fixed]
We draw 200 states per split with probability proportional to the
positive Born weight. The 251,345 trials give 10,400 states with no
clipping. The equal split populations are a diagnostic design. We retain
the 32-site pilot's two lists and average their label assignments. For
each state, Pythia runs 32 times with the original starts, 16 times from
$q_0$, and 16 times from the minimum of $q_0$ and each directed start.
The latter two inputs agree on this sample. Here $q_0=1$ GeV, except for
18 charm-initiated states with $q_0=sqrt(2) times 1.5$ GeV.

#headingline[Average a product on each state]
Let $p$ and $U$ be the respective probabilities of no branch above
$q_0$ for Δr and Pythia. Write $C$ for the probability of an empty
continuation from $q_0$ and $R$ for that of an empty full shower. With
brackets for the average over states, the final difference is
$ ⟨ p C - R ⟩ =
  sum_(a in {"ISR","FSR"}) ⟨ (U_a-p_a) C ⟩
  + ⟨ U C - R ⟩ . $
Here $p_a$ and $U_a$ are the probabilities for branch type $a$ above
$q_0$. The no-branch difference at the cutoff is $3.144% - 8.171%$. After
continuation it is $1.811% - 4.030% = (-2.219 plus.minus 0.044)$ points.
Multiplying the separate means gives only $1.300%$ for the first term
$⟨ p C ⟩$. The final-state term dominates the deficit.
It does not by itself determine the signed first bin.

#headingline[Could the shower gluon threshold account for this difference?]
For the direct $b -> b g$ map with daughter four-momenta $p_b,p_g$,
write $w = 2 p_b dot p_g$ and let $z$ be the evolution fraction.
Since $q^2=z(1-z)w <= w/4$, the mass-reduced transverse momentum satisfies
$q w/(w+m_b^2) >= 4q^3/(4q^2+m_b^2)$. At $q >= 2$ GeV this exceeds
0.84 GeV for $m_b=4.7$ GeV. The 0.5 GeV cut therefore leaves the
$-6.96 plus.minus 0.12$ point gap at 2 GeV intact on these fixed lists.

#fine[All 665,600 showers completed. Pythia issued 210 ISR weight warnings and seven near-threshold messages. Changing every affected binary outcome moves the end comparison by at most 0.066 point directly. #link(data+"first_bb_survival.csv")[Paired values]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_bb_survival.py")[Rebuild the figure]]

#pagebreak()
#chapter("68","Validation   /   Computing cost",[What can the same budget buy?],
[An experiment pays for generation, showering, detector simulation and reconstruction of both signs. Spending more time on the hard event can save downstream work. We first measure what that saving costs.]) <budget>

#let costs = tabledata("budget")
#let costkeys = costs.filter(r=>r.method=="mc").map(r=>r.process)
#let costname(k) = (z:[$Z$],wpj:[$W^+ j$],tt:[$t overline(t)$]).at(k)
#let costtag(m) = (mc:[MC\@NLO],d:[Δ],df:[Δ, 4],r:[Δr],rf:[Δr, 4],rb:[Δr, 32 + KL],df8klbs:[Δ, 8 + KL + spread]).at(m)
#let costrow(r) = {
 let n=int(r.events)
 let z=int(r.negative)
 let efficiency=float(r.eta)
 let a=int(r.setup_s)
 let g=int(r.generate_s)
 let suffix=if r.method=="mc" {costname(r.process)} else if r.method=="df8klbs" {text(size:7.7pt,fill:muted)[#r.used/#r.tables]} else {[]}
 (suffix,costtag(r.method),nfmt(z),fixed(float(r.sign_pct),3),nfmt(a),nfmt(g),nfmt(int(calc.round(efficiency*n))),fixed(1000*float(r.s_per_effective),2))
}
#table(columns:(.55fr,1.86fr,.79fr,.78fr,.69fr,.81fr,1fr,.89fr),
 align:(left+horizon,left+horizon)+(right+horizon,)*6, inset:(x:3pt,y:3pt),
 fill:(x,y)=>if y==0 {navy} else if calc.rem(y,7)==0 {tint} else if calc.even(y) {rgb("#f1f5f6")},
 [Born],[Hard sample],[$N_-$],[$f_-$ (%)],[$A$ (s)],[$N g$ (s)],[$N_"eff"$],[ms / eff.],
 ..costs.map(costrow).flatten())
#fine[Numbers beside the methods are radiation multiplicities. The last column includes setup. The count on each shaded row gives the channels using a fitted spreading table over the total tested. Both setup $A$ and generation $N g$ sum worker seconds, with one production per setup on heterogeneous hardware. Queue time is excluded.]

#headingline[A stronger reference with eight radiation sites]
We supplement the six samples of #link(<campaign>)[§59] by ordinary Δ
with Cartesian $4 times 2 times 1$ folding, fixed-flow subtraction,
the explicit KL sum and the virtual contribution in the soft event.
We sum virtual helicities. Born spreading fits a normalised
$40 times 40$ table per sector, using 800,000 training calls followed
by 200,000 checks per channel. Reverting to a unit table when the
spreading fails its test still costs these calls. We charge them and
the subsequent grid preparation and integration to $A$.

#headingline[Equal event counts]
The number of effective unit weights for a signed inclusive rate is
$ N_"eff" = (sum_i w_i)^2 / (sum_i w_i^2) = N (1-2 f_-)^2, quad f_- = N_-/N. $
The last equality assumes equal magnitude. For $Z$ production the new
reference gains 279 effective events per 100,000 over four-site Δr
at the cost of 660 extra worker seconds. The 32-site Δr sample has
no observed negative event. With independent Bernoulli signs the
one-sided 95% upper limit is 0.0030%. Neither statement determines
the precision of a differential bin or includes the cost of obtaining
a missing scale or PDF variation.

#pagebreak()
#chapter("69","Validation   /   Computing cost",[When does extra folding pay?],
[Let $d$ denote an assumed downstream cost per generated event, independent of its sign. For a single setup and a total budget $T$ in worker seconds, linear extrapolation gives]) <price>

$ N_"eff" (T,d) = max(T-A,0)/(g+d) (1-2 f_-)^2. $

#image("first_budget.svg",width:100%)
#fine[Each yield is divided by the largest of the seven at the same $d$, with $T=86,400$ worker seconds. Curves assume a fixed generation rate. Closeness to 100% measures the cost of choosing that method in this model. The horizontal scale is logarithmic. Neither the clock nor the sign efficiency is known exactly.]

#let equalprices = tabledata("prices")
#let priceget(k,b,t) = equalprices.find(r=>r.process==k and r.budget==b and float(r.tolerance)==t)
#let pricetext(p) = if p=="" {"—"} else {
 let v=float(p)
 if v < 0.01 and v > 0 {"<0.01"} else {fixed(v,2)}
}
#let priceset(p) = if p.status=="bounded" {pricetext(p.lower_s)+"–"+pricetext(p.upper_s)} else if p.status=="unbounded" {"≥"+pricetext(p.lower_s)} else {"—"}
#let pricecell(k) = {
 let central=priceget(k,"24h",0)
 (costname(k),pricetext(priceget(k,"native",0).crossing_s),
 pricetext(priceget(k,"asymptotic",0).crossing_s),pricetext(central.crossing_s),
 priceset(central),priceset(priceget(k,"24h",.1)))
}
#headingline[Eight-site Δ with spreading versus 32-site Δr]
#table(columns:(.64fr,.86fr,.91fr,.86fr,1.36fr,1.5fr),align:(left,)+(right,)*5,
 inset:(x:3pt,y:4pt),[Born],[Batches],[Large $N$],[24 h],[Counts],[Counts ± time],
 ..costkeys.map(pricecell).flatten())
#fine[Downstream seconds per event giving equal yield for this pair. “Batches” repeats the full measured setup every $N$ events. “Large $N$” neglects setup. The final columns show where equal yield remains possible at 24 h, first varying just the counts and then allowing each clock to move independently by up to 10%. A dash denotes no positive-yield crossing.]

For repeated batches replace $g$ by $g+A/N$ and compare the rates per
unit budget. In the large-sample limit compare $(1-2f_-)^2/(g+d)$.
The #link(data+"first_prices.csv")[ranges] use two marginal 97.5%
Clopper–Pearson intervals to obtain at least 95% pair coverage under the
binomial model. The clock variation is a sensitivity test. It has no
assigned probability. At $Z$ the two methods cross at 3.51 seconds for
one setup and 24 h. Four-site Δr outperforms both near that crossing.
With $d=1$ second it gives about 84,892 effective events. At $d=10$
seconds the central 32-site projection leads with 8,576.

#headingline[Why the pairwise crossings do not identify a winner]
In $W^+ j$ the eight-site reference generates each event slightly faster
than four-site Δr (0.222 versus 0.227 seconds). Its larger negative
fraction more than offsets this advantage. At $d = 1$ second the
projected yields in 24 h are 40,240 and 56,248. The corresponding
32-site yield is 35,950. For both $W^+ j$ and $t overline(t)$, four-site
Δr gives a higher central yield than the eight-site reference at every
$d >= 0$ under all three budget conventions. The precision of the
worker timings is unknown.


#pagebreak()
#chapter("69b","Validation   /   Repeated timings",[How much does the worker matter?],
[Repeat a fixed generation task. For each Born process choose one integration channel and keep the generator, grid and seed fixed within each method. The three methods each produce the same requested number of events.]) <timing>

#image("first_timing.svg",width:100%)
#fine[Each block runs all three methods, then repeats them in reverse order on the same CPU. Subtract the mean log time for that method and process over twelve blocks. Lines join block indices to show common changes in speed. The hosts can recur and the indices do not denote a time series.]

#headingline[One measured ratio per block]
For method $m$ in block $b$ use $ell_(b m)=ln(t_(b m,1) t_(b m,2))/2$
for elapsed times $t$ in seconds. Compare Δr at 32 sites with four-site
Δ. Write $x_b$ and $y_b$ for their respective $ell$'s. The time ratio is
$exp(overline(x-y))$. For sample standard deviations $s$ compare
$ 100 s_(x-y) = 100 sqrt(s_x^2+s_y^2-2 op("cov")(x,y))
    quad "with" quad 100 sqrt(s_x^2+s_y^2) . $
#let tmdata = tabledata("timing").filter(r=>r.timer=="elapsed" and r.value=="rb_over_df")
#let tmrow(r) = (
 if r.process=="z" {[$q overline(q) -> Z$]} else if r.process=="wpj" {[$g q -> W^+ q'$]} else {[$g g -> t overline(t)$]},
 if r.process=="z" {[1,000]} else if r.process=="wpj" {[72]} else {[64]},
 r.hosts,fixed(float(r.geometric_mean),2),fixed(100*float(r.sd_log),2),fixed(100*float(r.independent_sd_log),2))
#table(columns:(1.32fr,.78fr,.72fr,.74fr,.84fr,1.28fr),align:(left,right,right,right,right,right),inset:(x:4pt,y:4pt),
 [Channel],[Events],[Hosts],[Ratio],[Paired],[No covariance],
 ..tmdata.map(tmrow).flatten())
#fine[Here $q$ is $u$ or $c$ and $q'$ is $d$ or $s$, respectively. The final two columns give the two dispersions above. The elapsed time includes generator startup and file access. #link(data+"first_timing_passes.csv")[Individual passes] · #link(data+"first_timing.csv")[Alternative clocks and ratios]]

Each of the six initial orders occurs twice. All 216 invocations on
12 hosts have the expected event count. For a given workload the output
events, random states, proposal counts and MINT hits agree in every
repetition. The two orders share the worker and each host can contribute
several blocks. Giving the distinct hosts equal weight changes each
time ratio by less than 0.15%. One fast host affects the $t overline(t)$
dispersion. Omitting each host in turn gives 4.78–23.80 without
covariance and 1.01–1.33 with pairing. The table retains every block.

The stability of a ratio measured in this way does not carry over to
the full campaign. Each row probes one short task, including startup.
The times exclude training, integration, staging, queueing and showering.
Changing the channel or random stream can change the amount of work.
The test isolates execution scatter and supplies no uncertainty on the
projections of §69.



#pagebreak()
#chapter("70","Validation   /   Shower inputs",[What reverses the recoil shift?],
[Hold the NLO calculation fixed. Vary the input to the first emission, the shower coupling and the shower PDFs. All eight combinations give the response to each switch at fixed values of the other two.]) <inputtest>

#let inrows = tabledata("input_effects").filter(r=>r.units=="pb")
#let inlabel(k,r) = if k=="z" {if r=="0_6" {[$Z$, 0–6]} else {[$Z$, 10–56]}} else if r=="0_10" {[$W^+ j$, $d_2 < 10$]} else {[$W^+ j$, $N_j >= 2$]}
#let inval(x) = {let z=float(x); (if z< -0.005 {"−"} else if z>=0.005 {"+"} else {""}) + fixed(z,2)}
#let inest(r,q) = [#inval(r.at(q)) ± #fixed(float(r.at(q+"_se")),2)]
#let inrow(r) = (inlabel(r.process,r.region),inest(r,"shift_000_pct"),inest(r,"shift_111_pct"),inest(r,"total_pp"))
#let interes(r) = (inlabel(r.process,r.region),..("H","A","P").map(v=>inest(r,"average_"+v+"_pp")))
#let incol = (1.18fr,1.16fr,1.14fr,1.16fr)
#let inalign = (left,right,right,right)
#table(columns:incol,align:inalign,inset:(x:5pt,y:3pt),
 [Region],[Nominal (%)],[Changed (%)],[Change (pp)],
 ..inrows.map(inrow).flatten())
#fine[Signed showered rates. Divide 32-site Δr with explicit KL by four-site Δ, subtract one and multiply by 100. Momenta are in GeV with the upper edge excluded. Independent hard samples for the two columns.]
#if inrows.len()>2 [#fine[The jet count requires $p_T>30$ GeV and $abs(eta)<4.5$. The resolution $d_2$ is in GeV.]]
#headingline[Three switches, denoted by $H$, $A$ and $P$]
*H* selects one of two independently generated samples. For Δr the second
uses the changed shower inputs also in the first emission. For Δ the
Sudakov tables stay fixed. Each hard sample is showered four ways.
Both hard calculations use NNPDF2.3 QCD+QED NLO throughout.

*A* changes $alpha_s (m_Z)$ in the shower from 0.118 at one loop to
0.119 at two loops, with at most five flavours and running thresholds
1.42, 4.70 and 171 GeV. Kinematic masses stay fixed. All sixteen
showers with $A=1$ raise the timelike cutoff to 0.553 GeV. *P* changes the shower PDF from
Pythia set 13 to 15, the LO and NLO fits of the same family. Their fitted values of
$alpha_s (m_Z)$ are 0.130 and 0.119. The shower coupling is set separately.

#headingline[Switch them one at a time, in all six orders]
#table(columns:incol,align:inalign,inset:(x:5pt,y:3pt),
 [Region],[$H$ (pp)],[$A$ (pp)],[$P$ (pp)],
 ..inrows.map(interes).flatten())
#fine[Mean increment when each input changes, in percentage points. Their sum equals the change in the first table. The errors are correlated. #link(data+"first_input_effects.csv")[Rates and fractions]]

Write $R(S)$ for the Δr to Δ ratio with the switches in $S$ set to one.
For $j in Q={H,A,P}$ the entry is
$ C_j = 100 sum_(S subset.eq Q without {j}) (abs(S)! (2-abs(S))!)/6
  [R(S union {j})-R(S)]. $
This convention shares interactions equally among the switches involved.
The study was designed after seeing the first two $Z$ comparisons.
It measures sensitivity to these choices. Interpolation, infrared
continuation and the Δ tables still differ.

#pagebreak()
#chapter("71","Validation   /   Paired showers",[The response at fixed generator input],
[Change only the PDF used in the shower and its random seed. Each pair below uses the identical signed hard events, in file order. The two digits in each row give $H$ and $A$, where zero means nominal.]) <pdfonly>

#image("first_inputs.svg",width:100%)
#fine[Points show the relative difference between methods for one shower PDF. Bars give one marginal statistical error. The #link(data+"first_inputs_pdf.csv")[paired differences] use the covariance of the two shower outcomes for each input. There are 100,000 events per hard sample for $Z$#if inrows.len()>2 [ and 50,000 for $W^+ j$].]

#headingline[Which rate moves?]
For $Z$ the central relative difference changes sign in both regions at
all four settings. Below 6 GeV the rate from folded Δ rises by 7.28–9.91%
when changing to set 15. Between 10 and 56 GeV it falls by 4.46–6.05%.
The largest central change in the Δr rate is 0.72% in magnitude. Thus a
shift of the ratio is compatible with a small change of its numerator.
For $W^+ j$ at $H=A=0$, changing the shower PDF moves the
$d_2<10$ GeV rate by $-6.00 ± 1.14$% in Δ and $+0.01 ± 0.60$% in Δr.
The size depends on the other inputs.

#headingline[Statistical errors for two showers of one hard file]
Write $s_i=plus.minus 1$ for the sign of input $i$ and $X_(i j)$ for
membership of the bin after shower $j$. For $N$ records let
$B_j=sum_i s_i X_(i j)$ and $M_(j k)=sum_i X_(i j) X_(i k)$.
The absolute integral $J$ is common to the file. The signed rate
$U_j = J B_j/N$ has estimated covariance
$ V_(j k) = J^2/(N (N-1)) (M_(j k) - B_j B_k/N)
  + (delta J)^2/N^2 B_j B_k . $
We use independent hard files, propagate this covariance through the
ratios and form every contrast with its full covariance.
The #link(data+"first_inputs_moments.csv")[counts] retain the common
memberships. Noise from the different shower seeds is included.



#pagebreak()
#chapter("72","Validation   /   Shower diagnostics",[Do the messages explain the change?],
[We logged warnings and errors for each input, after initialisation. Replaying the 32 showers with the original seeds reproduced all 144 files byte for byte.]) <messages>

#let ms-calls = tabledata("messages_calls")
#let ms-sets = ms-calls.map(r=>r.process).dedup()
#let ms-count(k,m,p) = ms-calls.filter(r=>r.process==k and r.method==m and r.HAP.ends-with(p)).map(r=>int(r.flagged)).sum()
#let ms-row(k) = (if k=="z" {[$Z$]} else {[$W^+ j$]},if k=="z" {[400,000]} else {[200,000]},..("df","rb").map(m=>("0","1").map(p=>str(ms-count(k,m,p)))).flatten())
#table(columns:(.83fr,.98fr,1fr,1fr,1fr,1fr),align:(left,right,right,right,right,right),inset:(x:4pt,y:3pt),
 [Process],[Calls],[$Delta$, 13],[$Delta$, 15],[Δr, 13],[Δr, 15],
 ..ms-sets.map(ms-row).flatten())
#fine[Flagged calls by shower PDF. Each column covers four runs on two hard files. All 2.4 million calls completed on the first attempt. Four $Z$ threshold errors concerned two inputs. #link(data+"first_messages_calls.csv")[Details]]

#headingline[Split the change on the recorded events]
For PDF sets $p=13,15$ let $U_p$ and $D_p$ be the two signed rates
of §71 for Δr and Δ, and $R_p=U_p/D_p$. Within each method, assign a
hard input to $F$ if either shower flags it, and to $C$ otherwise.
Write $U_(p,F)$ for the partial rate with the original normalisation
and use the same convention for $D$ and $C$. In percentage points,
$ 100(R_15 - R_13) = sum_(t in {F,C}) 100 / D_15
   [U_(15,t)-U_(13,t)-R_13 (D_(15,t)-D_(13,t))] . $
#image("first_messages.svg",width:100%)
#fine[The diamond is the signed $F$ term. The point and error bar use the paired covariance of §71. The broad line is a separate test, with no confidence level. #link(data+"first_messages.csv")[Contributions and limits]  ·  #link(data+"first_messages_cells.csv")[Joint counts]]

#headingline[What if a flagged call had a different outcome?]
Hold unflagged calls fixed. For each shower, put only flagged negatives
in the bin to minimise their contribution, only flagged positives to maximise
it. Divide the smallest rate by the largest reference rate and vice versa.
Subtract opposite extremes for the two PDFs.

All eight $Z$ changes keep their signs. For $W^+j$ the flagged terms
oppose all eight changes. Only the first $d_2$ bin at $H=A=0$ keeps
its sign throughout ($+0.43$ to $+11.57$ points). An actual change
to the shower could also affect unflagged calls.

#pagebreak()
#chapter("73","Validation   /   Heavy-quark emission",[Testing the bottom radiation threshold],
[Keep the same 10,400 positive Born states as in #link(<survivalbb>)[§67]. Repeat the calculation of the first branch with each of the original candidate lists. This check concerns the probability of an emission, before the signed event comparison.]) <supportbb>

#let bs-input=tabledata("bb_support")
#let bs-get(q,m)=bs-input.find(r=>r.quantity==q and r.mode==m)
#let bs-fmt(x)=if float(x) < 0 {"−"+fixed(float(x),3)} else {fixed(float(x),3)}
#let bs-val(q,m)={
 let r=bs-get(q,m)
 bs-fmt(r.delta_pp)+" ± "+fixed(float(r.se_pp),3)
}
#let bs-share(q)={
 let r=bs-get(q,"ptorig")
 fixed(float(r.share_pct),1)+" ± "+fixed(float(r.share_se_pct),1)
}
#assert(bs-input.len()==36)
#image("first_bb_support.svg",width:100%)
#fine[Each point gives a paired change from the unmodified Δr estimate, in percentage points. The dashed line marks the full Pythia shower. The two rows in rust impose the reduced momentum cut. The blue strip and error bars span one standard error.]

#headingline[Remove candidates with reduced momentum below 0.5 GeV]
At $m_b=4.7$ GeV the lower bound of §67 reaches 0.5 GeV at
$q=1.591$ GeV to three decimals. Suppressing those candidates changes
the first final-state probability by #bs-val("fsr","ptorig") points,
or (#bs-share("fsr"))% of the change to the full shower.
The probability of no branch at the end changes by
#bs-val("end","ptorig") points, or (#bs-share("end"))% of its gap.
Both ratios include covariance with the reference.

#headingline[Recompute the competition]
For one active final-state candidate at site $v$, let $M_v$ be the
signed sum of native terms including the soft and collinear
$G$ replacements. Write $K_v=min(1,max(0,c_v M_v))$, with $c_v$
the original positive conversion factor to a proposal probability.
Retain the indicated subset of histories in $M_v$ before applying
this screen. The winning probability is $K_v/2$ times survival down
to $v$ in decreasing $q$ order. The initial-state rates are unchanged.
We keep the original continuation from $q_0$ for every replay.

For 39,750 of the 44,402 active final-state candidates, incoming
histories supply more than half the signed sum. Keeping both outgoing
legs alone lowers the first final-state probability to 5.52%, below
the 10.30% shower result. The remaining terms still carry the outer
FKS partition. We vary only previously active candidates. A different prescription
could activate new sites and change the finite real remainder. None of
these tests removes histories from the production sample or predicts
the signed spectrum on its own.

#fine[#link(data+"first_bb_support.csv")[Contrasts]   ·   #link(data+"first_bb_support_blocks.csv")[Paired moments]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_bb_support.py")[Reconstruction]]

#pagebreak()
#chapter("74","Validation   /   Signed recoil",[Which records make the first bin?],
[We count signed events after showering. Split the first $p_T (b overline(b))$ bin at $10^(-9)$ GeV. In these samples every event below that boundary is a Born-like hard record with no subsequent branch.]) <bbthreshold>

#let bt-data=tabledata("bb_threshold")
#let bt-pairs=tabledata("bb_threshold_contrasts")
#let bt-samples=bt-data.filter(x=>x.window=="first")
#assert(bt-samples.len()==4)
#let bt-fmt(x)=(if float(x) < 0 {"−"} else {""})+fixed(float(x),3)
#let bt-tag(k)=("df":"Folded Δ","pilot":"32-site pilot","nominal":"32-site Δr","cut":"With cut").at(k)
#let bt-row(x)=(bt-tag(x.sample),x.hits,x.net,if x.sample=="df" {"—"} else {x.low},[#bt-fmt(x.rate) ± #bt-fmt(x.se)],bt-fmt(x.within))
#image("first_bb_threshold.svg",width:100%)
#fine[Independent samples of 30,000 events. Horizontal bars use separate scales. The errors combine event counting and the integration of the absolute rate.]

#headingline[Signed rates below 0.25 GeV]
#table(columns:(1.1fr,.56fr,.6fr,.6fr,1.31fr,.91fr),align:(left,right,right,right,right,right),inset:(x:4.25pt,y:3.15pt),
 [Sample],[Hits],[Net],[Low $W$],[Rate (μb)],[Restored],
 ..bt-samples.map(bt-row).flatten())
#fine[Net is the number of positive events minus the number of negative ones. The last column restores measured weight above the bound within each integration channel, in μb. Low $W$ is the signed count of matched records with an outer final-state gluon below the reduced-momentum threshold.]

#headingline[Follow the hard record]
The stored high-precision starting scale in each matched $W$ record identifies
its outer map. We test both beams and, for a gluon, both heavy quarks.
The 32-site pilot gives a unique match for all 16,953 records after undoing
the light-parton mass adjustment. The matching scale does not identify
the largest term in the history sum. Of 258 records below the proposed
0.5 GeV cut in the pilot, seven start in this recoil bin and nine end there.
Only one belongs to both sets.

#let threshold-diff(window)=bt-pairs.find(v=>v.candidate=="cut" and v.reference=="nominal" and v.window==window)
#let threshold-rate(w)={
  let d=threshold-diff(w)
  [#bt-fmt(d.diff) ± #bt-fmt(d.se) μb]
}
#let bt-x=threshold-diff("first")
#headingline[A fresh threshold variation]
With #raw("deltar_fsr_ptmin") set to 0.5 GeV, the first-bin rate rises by
(#bt-fmt(bt-x.diff) ± #bt-fmt(bt-x.event) ± #bt-fmt(bt-x.integration)) μb.
The errors separate counting and integration. Both 32-site calculations use the
full history sum, independent grids and independent seeds. Subtracting the two
predictions cancels the shared folded Δ reference.

#panel[The change at zero recoil is #threshold-rate("zero"). At nonzero
recoil in the same bin it is #threshold-rate("soft"). Changing the floor affects
the no-emission probability as well as the competing radiation weights.
Rejecting the few low-scale $W$ records after generation would miss this effect.]

#v(4pt)
#fine[#link(data+"first_bb_threshold_cells.csv")[Migrations]   ·   #link(data+"first_bb_threshold_contrasts.csv")[Rate differences]   ·   #link(branch+"dev/notes/amcatnlo_deltar/first_bb_threshold.py")[Reconstruction]]

#pagebreak()
#chapter("75","Validation   /   Independent grids",[One negative weight per bottom-pair run],
[Both $b overline(b)$ files contain one negative event in 30,000. Their generation proposals tell us how much weight is exposed to the sign choice, including in trials which do not produce a record.]) <gridrepeat>

#let st-rows=tabledata("stability")
#assert(st-rows.len()==4)
#let st-row(t)={
  let bottom=t.process=="bb"
  let digits=if bottom {5} else {3}
  let method=if t.sample=="pilot" {"Pilot"} else {"Production"}
  (if bottom [$b overline(b)$] else [$W^+j$], method, nfmt(t.trials),
   [#fixed(float(t.pre_pct),digits) ± #fixed(float(t.pre_se_pct),digits)], [#nfmt(t.all_neg) / #nfmt(t.events)])
}
#table(columns:(.68fr,1fr,.85fr,1.7fr,1.2fr),align:(left,left,right,right,right),inset:(x:5pt,y:3.2pt),
 [Process],[Run],[Proposals],[Before bound (%)],[File count],
 ..st-rows.map(st-row).flatten())
#fine[Both runs use a 32-site shifted lattice, the analytical average over list labels, the two centred corrections and the explicit history sum. The pilot used a separate build. The run seeds and the trained grids also differ.]

#headingline[How much comes from the channel allocation?]
In channel $c$, let $w_c$ be the fraction of events assigned to the channel and
$f_c$ the negative mass divided by the absolute mass over its generation proposals.
Write $Delta x = x_2 - x_1$ and $overline(x)=(x_1+x_2)/2$, with runs 1 and 2 in table order.
The two contributions to the change are then
$ Delta f_- = sum_c overline(w)_c Delta f_c + sum_c overline(f)_c Delta w_c . $

#image("first_stability.svg",width:100%)
#fine[Bottom pairs. Here $q$ sums over the four light flavours. Numbers label integration channels within a subprocess. The horizontal scales differ by three orders of magnitude. The bars in A show one sampling error with the trained grids and event allocations held fixed.]

The $b overline(b)$ fraction falls by $0.00709 ± 0.00143$ percentage points.
The change of allocation contributes $-0.0000112$ points. Channel 3 in gluon
fusion contributes $-0.00566$ points through its own change in $f_c$.
For $W^+j$ the total change is $+0.015 ± 0.063$ points.

#panel[These uncertainties are conditional on the two trained grids. They exclude the dispersion between independent adaptations. The large difference for bottom pairs motivates a test which changes only the radiation map at common Born points.]

#pagebreak()
#chapter("75a","Validation   /   Proposal law",[Rates from accepted and rejected trials],
[Generation gives a second estimate of both inclusive rates. The hard sample fixes the number of accepted events, so an ordinary average over the random number of trials would bias this check.]) <directcheck>

#let direct-data=tabledata("direct")
#let direct-full=direct-data.filter(r=>r.selection=="all")
#let direct-trials=direct-full.map(r=>int(r.proposals)).sum()
#let direct-mass=calc.min(..direct-full.map(r=>float(r.represented_pct)))
#let direct-move=calc.max(..direct-data.filter(r=>r.selection=="aligned").map(r=>{
 let s=direct-data.find(t=>t.selection=="drop-first" and t.process==r.process and t.method==r.method)
 calc.abs(float(s.pre_pct)-float(r.pre_pct))
}))
For a fixed ordinary channel, write $B_d$ for the number of base cells on axis $d$ and
$y_(d k)$ for their positive heights. A uniform offset inside cell $k_d$ gives
a density $U slash C$ in the base coordinates, with
$ U = 2 product_d y_(d k_d), quad C = 2 product_d (1/B_d sum_(k=1)^(B_d) y_(d k)) . $
Let $i,j$ denote the signed and absolute integrands, with the fold sums and
visited-cell Jacobians included. Average $C (i,j) slash U$ separately over hits and misses.
If $r >= 2$ hits take $T$ trials, combine these means with weights
$(r-1) slash (T-1)$ and $(T-r) slash (T-1)$. With independent trials of a common law
the first weight is unbiased for the hit probability by the negative-binomial
law. With no misses, use the hit mean alone.

#image("first_direct.svg",width:100%)
#fine[Generation minus integration, in units of the two standard errors added in quadrature. Both rates use identical channel support. Green bands cover one standard error. Grid learning, allocation choices and unresolved tails limit this diagnostic.]

Across #direct-full.len() comparisons, #nfmt(str(direct-trials)) trials enter the sums.
Coverage is at least #fixed(direct-mass,3)% of the integrated absolute rate.
For four-site $Z Z j$ the signed estimates are $4.9289 ± 0.0182$ and $4.8486 ± 0.0190$ pb.
Dropping the first trial per split shifts $50(1-I slash J)$ by at most
#fixed(direct-move,4) percentage points on common channels. A first virtual
evaluation can occur later. The sign fraction here uses summed rates and
can differ from the fixed event mixture in #link(<gridrepeat>)[§75].


#pagebreak()
#chapter("75b","Validation   /   Radiation grids",[How much do sampling grids matter?],
[The two bottom-pair runs in §75 used independent adaptations. We now hold the event allocation, Born sampling and matrix elements fixed while replacing only the maps of the three radiation coordinates.]) <radgrids>

#let grid-table=tabledata("grid_effect")
#let grid-pick(c,m:"all")=grid-table.find(r=>r.contrast==c and r.sample==m)
#let grid-d=grid-pick("pilot-minus-production")
#let grid-drop=grid-pick("pilot-minus-production",m:"drop-first")
#let grid-tail=tabledata("grid_influence").find(r=>r.sample=="all")
#let grid-pm(x,d)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),d)
#let grid-err(r,k,d:5)=grid-pm(r.at(k),d)+" ± "+fixed(float(r.at(k+"_se")),d)

For each of the 52 production splits we draw 2,400 new proposals at fixed
sample size. All evaluations use the current executable, the 32-site rule
and the history sum. Let $A$ be the subset of the energy, polar and azimuthal
maps taken from the pilot. At the same Born point, with common random inputs,
we record absolute and negative masses $J_(i a) (A)$ and $N_(i a) (A)$
in channel $a$, divided by the local proposal bound as in §75a.
For $n_a$ accepted events in the original file, form
$ f(A)=sum_a n_a/(sum_b n_b) (sum_i N_(i a) (A))/(sum_i J_(i a) (A)) . $
A separate estimate sums the channel means times the respective envelope
integrals before forming the ratio. Both propagate the full covariance of
the paired masses, conditional on the two adaptations.

#image("first_grid_effect.svg",width:100%)
#fine[At left, each row selects the named axes from the pilot. At right, each of the first three entries averages the change from replacing that axis over all six replacement orders. Their sum equals the joint change. The last two rows separately replace the production azimuth by a uniform map or smooth every interior node with weights $(1,2,1) slash 4$ on adjacent nodes, keeping the endpoints.]

The independent runs differed by $+0.00709 ± 0.00143$ percentage points
(pilot minus production). At fixed production allocation, substituting
the pilot maps changes $100 f$ by *#grid-err(grid-d,"pre")* points. Removing
the first proposal in each split gives #grid-err(grid-drop,"pre") points.
The estimates overlap. Ten draws account for #link(data+"first_grid_influence.csv")[#fixed(100*float(grid-tail.top_ten),1)% of the estimated variance]. Omitting the most influential draw gives #grid-pm(grid-tail.omit_top_one_pp,5) points. The standard error alone gives no reliable Gaussian significance.

With the explicit proposal normalisation the signed change is
#grid-pm(float(grid-d.direct_signed_delta_pb)*1e-6,3) ± #fixed(float(grid-d.direct_signed_delta_pb_se)*1e-6,3) μb.
#grid-d.Ydiff of #nfmt(grid-d.proposals) draws differ in the auxiliary-list
diagnostics. We kept every draw. A change of signed distributions would
need a separate test. This comparison cannot establish the variance over
freshly trained maps.


#pagebreak()
#chapter("75c","Validation   /   Generation cuts",[Which momenta must pass the jet cut?],
[An emitted configuration can pass the generation requirement and fail when we repeat it on the written event. The two tests act on different momenta.]) <cutcheck>

Let $C_R$ and $C_B$ be the binary jet decisions on the physical real point
and its projected counterevent, evaluated on an outer FKS map. For that
site and flavour let $w_W$ and $w_F$ be the matched and finite radiative
weights. In the implemented split both need a physical real contribution,
so an additional real-state partition gives
$ (1-C_R) (abs(w_W)+abs(w_F))=0, quad
  sum_(r in {W,F}) w_r D_r = sum_(r in {W,F}) C_R w_r D_r . $
Here $D_r$ is the shower response to the same record. This argument does
not apply to the signed integral feeding the empty outcome or to a change
of the competing first-emission rates.

We replayed two $Z j$ streams, one $W^+j$ and one $W^+j j$ stream with 32
sites and the full history sum. Among 13,768,533 nonzero radiative flavour
weights, all passed $C_R$. Requiring $C_B$ as well would have lost
1,311,552 finite contributions. Conversely, projected subtraction terms
on visits with $C_B=1$ and $C_R=0$ had a nonzero subtotal above $10^(-12)$
of the proposal's absolute weight in 5,266 of 14,176 draws. Visits share
kinematics. Their counts measure support only.

#image("first_generation_cuts.svg",width:100%)
#fine[Signed number returning to the selected region per 10,000 unweighted events. We require the Born jet multiplicity above 30 GeV with inclusive $k_T$ and $R=0.7$ after showering. The two panels use different horizontal scales. Bars show counting uncertainty. A zero count leaves the rare tail unmeasured.]

For a recorded event $i$, let $a_i$ equal one if it is radiative, fails
this same test in the event file and passes after the shower. Write
$h=sum_i a_i$, $t=sum_i a_i op("sgn")(w_i)$. A file-level veto would
discard the following signed rate, with no change of normalisation,
$ sigma_"return" = J t/N, quad
  V_"return" = (J/N)^2 (N h-t^2)/(N-1) + (delta J dot t/N)^2 . $
In $Z j$ with 32 sites, 54 radiative events fail after mass assignment.
Only two are negative. The veto would remove $+3.13 ± 0.81$ pb after
showering. For folded $Delta$ it would instead remove $-97.97 ± 5.42$ pb,
including subtraction events. All events are retained in the predictions.



#pagebreak()
#chapter("75d","Validation   /   Event kinematics",[What moves a jet through the threshold?],
[The hard calculation tests momenta before assigning the shower masses. We replayed every generation split that supplied a sub-threshold event in two of the 32-site samples, keeping the original random numbers.]) <jetwriter>

#image("first_writer.svg",width:100%)
#fine[Each point is one crossing. The axes measure the distance to 30 GeV on the two sides of the writer. The dashed line marks equal distances. Rings indicate changes in the grouping of partons into jets. Use inclusive $k_T$ with $R=0.7$ on both sides, before any shower emission.]

#table(columns:(1.2fr,.8fr,1.35fr,1fr,1.2fr,1.16fr),align:(left,right,right,right,right,right),inset:(x:3pt,y:3.8pt),
 [Process],[Splits],[Replayed],[Below],[Radiative],[Negative],
 [$Z j$],[43],[15,653],[64],[54],[2],
 [$W^+ j j$],[65],[4,317],[85],[81],[34])
#fine[Below counts all events below threshold in the file, including empty outcomes. The final column counts negatives in the radiative subset. These splits were selected by the presence of crossings. Their sizes are unsuitable denominators for a migration probability.]

#headingline[The same cut on two sets of momenta]
All 149 events passed before the writer put the partons on their shower
mass shells. In 144 the constituents of each jet were unchanged. In the
other five, a small deflection could change the clustering. For example,
two bottom partons in $Z j$ moved from a separation of 0.588 to 0.839
in rapidity and azimuth. Their 37.28 GeV jet split into two, leaving a
leading jet of 23.77 GeV. The event weight did not change.

In $W^+ j j$ the second jet in one event fell from 44.79 GeV to
0.026 GeV as two partons merged. It returned to 44.92 GeV after showering.
Across the 81 radiative crossings, ten positive and twelve negative events
passed again after showering, giving $-0.70 ± 1.65$ pb. This cancellation
is specific to the selection.

#panel[The printed event is too late to identify failures of the original
real-state cut. The replay reproduces the generation records and the
proposal and acceptance diagnostics byte for byte.]

#fine[#link(data+"first_writer.csv")[Individual crossings] · #link(data+"first_writer_splits.csv")[Replay counts and minimum transverse momenta]]

#pagebreak()
#chapter("75e","Validation   /   Conditional probabilities",[Which sign is written after acceptance?],
[The same accepted trial can yield a positive or a negative event. Holding the accepted configurations fixed separates this last random choice from the fluctuations in which trials passed.]) <choicecheck>

For accepted proposal $i$, let $A_(i c)$ be the sum of absolute row weights
in class $c in {S_0, W, F}$ and $T_(i c)$ their signed sum. The event writer
selects one row in proportion to its magnitude. With $A_i=sum_c A_(i c)>0$,
the probability for a class and a sign $s=plus.minus 1$ and the negative
probability irrespective of class are
$ p_(i c s)=(A_(i c)+s T_(i c))/(2 A_i), quad p_i=sum_c p_(i c -) . $
For independent continuous draws on these configurations the negative
count $K$ has generating function $G(z)$, conditional mean $mu$ and
conditional variance $V$,
$ G(z)=product_i (1-p_i+p_i z), quad mu=sum_i p_i, quad V=sum_i p_i (1-p_i) . $
We kept the coefficients through the observed count and an overflow
cell whenever $K<=32$. This gives both inclusive tails without a Gaussian
approximation. These probabilities refer to the ideal draw law. The generator
uses finite random numbers and cumulative sums in floating point.

#image("first_choices.svg",width:100%)
#fine[Left, the 32-site samples with at most 32 negatives. The squares use the clipped prediction from all trials, diamonds condition on the accepted trials, and rings mark the written counts. Right, each point is one process with $V>0$. Its vertical offset separates processes. The horizontal coordinate is $(K-mu) slash sqrt(V)$.]

#let sign-choices=tabledata("choices")
#let choice-n=sign-choices.map(r=>int(r.events)).sum()
#let choice-count=sign-choices.filter(r=>float(r.family_bound) < 0.05).len()
Across #sign-choices.len() samples we matched all #nfmt(str(choice-n)) records
to the accepted proposals before file merging. Each observed sign and class
had positive support. In $Z Z$, five negatives for $mu=1.966$ give
$op("Pr")(K>=5)=0.0439$. For $b overline(b)$, one with $mu=3.277$ gives
$op("Pr")(K<=1)=0.1324$. For $W^+ W^-$, $op("Pr")(K=0)=0.567$. The low counts make
the difference between a zero observation and a zero probability visible.

The check is retrospective. With $d=abs(K-mu)$ we bound the probability
of a deviation of either sign by $2 exp(-d^2 slash (2(V+d/3)))$ for $d>0$.
Multiplying by 63 and capping at one gives #choice-count flags below 0.05.
The bound is conservative. This test leaves open the accuracy of the weights
and the effect of clipping before the row choice.

#pagebreak()
#chapter("75f","Validation   /   Jet selection",[Which signs reach a harder analysis cut?],
[After the shower, require at least the Born number of jets above 50 GeV. This is a separate measurement on each of the original samples. We retain the original event weights.]) <selectjet>

For each of $N$ showered events, let $a_i$ be the indicator of this
selection and $s_i$ the recorded sign. Among $h=sum_i a_i$ selected
events, the number of negative signs is $b=(h-t)/2$ with $t=sum_i a_i s_i$.
The negative fraction $f_-^("sel")$ and the effective count
$N_"eff"^("sel")$ per generated event are
$ f_-^("sel")=b/h, quad
  N_"eff"^("sel")/N = t^2/(h N) = h/N (1-2 f_-^("sel"))^2 . $
Both expressions require $h>0$. The second separates the fraction of
events entering the analysis from the loss due to sign cancellation
within it. With signed unit weights it follows from the usual ratio
of squared sum to sum of squares. It measures neither the full variance
at fixed $N$ nor the time needed to generate an event.

#image("first_selected.svg",width:100%)
#fine[The left scale is logarithmic. The right panel includes the loss from selection. We use inclusive anti-$k_T$ jets with $R=0.4$ over all rapidities. The original generation cut uses $k_T$, $R=0.7$ and 30 GeV. The counts include the empty class. #link(data+"first_selected.csv")[Five analysis thresholds and all counts]]

#headingline[A small residual fraction can have little further impact]
Of 50,000 $Z j$ events with 32 sites, 1,058 have a negative sign.
Only 8 of those are among the 19,750 events passing this selection.
Eliminating the remaining sign loss at fixed $h$ would recover only
32 effective events. Likewise, 7 of 18,982 selected $W^+j$ events
and 23 of 4,364 selected $W^+j j$ events are negative.

A tighter analysis cut can produce a small negative fraction while
discarding many positive events. It cannot recover the work spent
on events already generated and showered. The few surviving negative
counts are subject to statistical fluctuations and to clipping. Comparisons
of sign efficiency also require a separate check of the selected rates.

#pagebreak()
#chapter("75g","Validation   /   Z plus one jet",[How far below the analysis cut?],
[We regenerate and shower four independent samples of 50,000 events each. Here both stages use inclusive anti-$k_T$ jets with $R=0.4$ and no rapidity restriction.]) <jetscan>

The generation cut $T_g$ is 20 or 30 GeV. We use 32 sites with the
explicit history sum. Set the lower resolution parameter $q_0$ of
the first emission to 1 or 2 GeV. This changes its support and the
ceiling for further radiation. Heavy-quark floors may take precedence.
All Pythia parameters stay fixed.

For the leading showered jet $j_1$, define the transverse recoil
$u=abs(bold(p)_(T,Z)+bold(p)_(T,j_1))$. At fixed $q_0$, let
$A_g (T,U)$ denote the signed cross section with $p_T (j_1)>T$ and
$u<U$ at generation cut $g$ in GeV. We compare
$ r(T,U)= frac(A_30 (T,U), A_20 (T,U))-1, quad U in {10 thin "GeV",infinity} . $
The two rates at different $U$ use the same events. The event count
for the intersection in the covariance of §71 is the smaller selection.

#image("first_jet_scan.svg",width:100%)
#fine[Change from raising the generation cut. Error bars give one standard error including the uncertainty in $J$. The shaded strip covers the four primary comparisons. All other thresholds are exploratory.]

#let jcdata=tabledata("jet_scan_summary").filter(t=>t.threshold=="50")
#let jcnum(x)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),2)
#let jcrow(x)=(
 if x.recoil=="0" [Any] else [$<10$],str(x.resolution),
 [#fixed(float(x.low),1) ± #fixed(float(x.low_error),1)],
 [#fixed(float(x.high),1) ± #fixed(float(x.high_error),1)],
 [#jcnum(x.ratio_pct) ± #fixed(float(x.ratio_error),2)],
 if float(x.holm) < 0.001 [$< 0.001$] else [#fixed(float(x.holm),3)])
#table(columns:(.79fr,.46fr,1.3fr,1.3fr,1.13fr,.77fr),align:(left,right,right,right,right,right),inset:(x:3pt,y:3pt),
 [Recoil],[$q_0$],[$A_20$ (pb)],[$A_30$ (pb)],[$100r$],[$p_"Holm"$],..jcdata.map(jcrow).flatten())
#fine[Fixed $T=50$ GeV. Recoil and resolution are in GeV. The four two-sided tests concern absolute signed differences. #link(data+"first_jet_scan_summary.csv")[Differences, ratios and shifts with restored weights]]

For $T=30$ GeV the rate with unrestricted recoil falls by about 9% at
either resolution. At $T=40$ GeV the loss is 2.3–2.4%. At 50 GeV the
two inclusive shifts are below 0.2% with 1% uncertainties. These are
correlated thresholds. The scan retains all classes, including empty
events. Removing failed real points from the emission law can change
its no-emission probability.


#pagebreak()
#chapter("76","Validation   /   First radiation",[How far does the rate screen move survival?],
[The cap on the emission probability at each site can remove substantial integrated rate. The probability of no emission responds differently. We isolate the two effects on the same Born states.]) <intensity>

Use the original four-site samples with one history. The two independent Poisson lists,
each of intensity $g$, have a union $U$ of intensity $2g$. For a site $z$, let
$k_i (z; g)$ be the screened probability for channel $i$, with hardness $t_i (z)$.
Define $a(z) = sum_(i:t_i>q) frac(k_i (z; g),2)$ and
$b(z) = sum_(i:t_i>q) k_i (z; 2g)$. Averaging over the original fair labels gives
$ P_1 (q) = product_(z in U) (1 - a(z)), quad
  P_2 (q) = product_(z in U) (1 - b(z)). $
The second product uses every site. For $0 <= a <= b <= 1$,
$0 <= P_1 - P_2 <= sum_(z in U) (b-a)$. Without saturation, $a=b$.

#image("first_intensity.svg",width:100%)
#fine[Positive-Born average of $100(P_1-P_2)$ on 1,029,132 proposals. The first point retains the physical flavour thresholds. We change the two radiation classes in both orders and average each class's marginal effect. Error bars use paired proposals with channel integrals held fixed. The vertical scales differ.]
#let intens=tabledata("intensity_totals")
#let ip(k,x)=fixed(float(k.at(x+"_pct")),2) + " ± " + fixed(float(k.at(x+"_se_pp")),2)
#let ir(k)=(("bb":[$b overline(b)$],"bbz":[$b overline(b) Z$],"hjj":[$H j j$]).at(k.process),
k.represented, if k.process=="bb" {[0.0158 ± 0.0008]} else {ip(k,"unscreened_removed")},
ip(k,"recovered"), if k.process=="bb" {[0.0094 ± 0.0009]} else {ip(k,"survival_relative")})
#table(columns:(.79fr,.82fr,1.34fr,1.12fr,1.55fr),align:(left,right,right,right,right),inset:(x:4pt,y:3.3pt),
[State],[Channels],[Removed (%)],[Restored (%)],[Relative drop (%)],..intens.map(ir).flatten())
#fine[At the physical resolution, the columns give represented channels, the fraction removed from the unscreened first moment, the share of that loss recovered at $2g$, and the relative drop in the mean survival probability.]

For $H j j$ the mean falls from 0.1701% to 0.1554%. At 5 GeV the loss is
$0.0947 ± 0.0037$ points, with a separate 0.0005 from channel normalisation.
The 48 unsampled channels carry 0.159% of $J$, with unknown survival.
In $b overline(b) Z$ one channel has just one proposal. We cannot estimate its
internal variance. None of these products includes the signed compensation
or the subsequent shower.


#pagebreak()
#chapter("76b","Validation   /   Fixed radiation law",[Switching the ISR controls at fixed KL],
[Both calculations use a 32-site shifted lattice, the history sum and exact averaging of the list labels. Only the two centred initial-state controls switch together. Each run trains its own grids.]) <controlscheck>

#let controls-data=tabledata("controls_summary")
#let controls-main=tabledata("controls_primary")
#let control-cohorts=controls-data.map(r=>r.cohort).dedup()
#let control-row(r)={
 let z=controls-main.find(t=>t.cohort==r.cohort and t.key==r.process)
 let w=r.process=="wpj"
 let scale=if w {1} else {100}
 let tail=if float(z.adjusted) < 0.0005 {"<0.001"} else {fixed(float(z.adjusted),3)}
 let point(x)=(if float(x) < 0 {"−"} else {""})+fixed(float(x),if w {3} else {4})
 let val(x)=(if float(x) < 0 {"−"} else {""})+fixed(scale*float(x),if w {1} else {2})
 let cohort=if r.cohort=="historical" {"Pilot"} else {"Repeat"}
 ([#cohort #h(1pt) #if w [$W^+j$] else [$b overline(b)$]],point(r.off),point(r.on),
 [#point(r.change) ± #point(r.change_se)],[#val(z.difference) ± #val(z.se)],tail)
}
We chose two checks before looking at the new samples. For $W^+j$ the
test variable is the change in the signed integral, with independent
integration errors. For $b overline(b)$ we use the difference $D$ of the two
net-bottom jet rapidities after showering. Write $L,R$ for signed counts
in $[-2,0)$ and $[0,2)$ respectively and $n_L,n_R$ for their unsigned counts.
For $n$ events the left fraction and its linearised sampling variance are
$ f_L = L/(L+R), quad hat(V)(f_L) = n/(n-1)
      (n_L (1-f_L)^2+n_R f_L^2)/(L+R)^2 . $
For exclusively positive window entries we use Fisher's two-sided exact
test. Otherwise we use the signed fractions with the variance above.
The two repeat tests form one Holm family at 5%. The earlier pilots were
already visible when we chose the tests.

#image("first_controls.svg",width:100%)
#table(columns:(1.05fr,.8fr,.8fr,1.42fr,1.3fr,.69fr),align:(left,right,right,right,right,right),inset:(x:3pt,y:4pt),
[Study],[Off (%)],[On (%)],[$Delta f_-$ (pp)],[Test quantity],[Adj. $p$],..controls-data.map(control-row).flatten())
#fine[Differences are on minus off. Negative fractions use all trial weights before clipping. The test quantities are the $W^+j$ integral shift in pb and the $b overline(b)$ left-fraction shift in percentage points. Pilot probabilities are descriptive. Bars show one standard error.]

#let control-total(field)=controls-data.map(r=>int(r.at(field))).sum()
As secondary checks we tested #control-total("tests") absolute distributions
and #control-total("shape_tests") shapes. Correcting within each process,
pair and family leaves #control-total("flags") absolute and #control-total("shape_flags")
shape flags at 5%. The two repeat samples give 90 left and 70 right
with controls off, 81 and 58 with controls on. Comparing the samples
cannot exclude a common imbalance or test the history sum.


#pagebreak()
#chapter("76c","Validation   /   Signed events with an active screen",[Doubling the intensity in $W^+ j j$],
[At a fixed Born point an increase in proposal intensity can relax the limit on the branching rate. We chose the following three observables before generating the second sample.]) <densitycheck>

#image("first_density.svg",width:100%)
#fine[Showered spectra and ratios. The resolutions $d_3$ and $d_4$ in GeV use $k_T$ clustering at $R=1$. The jet count uses anti-$k_T$ with $R=0.4$, $abs(eta)<4.5$ and $p_T>30$ GeV. For display each bin needs 20 entries in each run, a positive numerator and a denominator exceeding twice its error.]

#let dens=tabledata("density_rates")
#let djet=tabledata("density_focus")
#let dtest=tabledata("density_tests")
#let dsig(r)=calc.sqrt(calc.pow(float(r.integration_pb),2)+calc.pow(float(r.event_pb),2))
#let dline(key)={
 let r=dens.find(q=>q.sample==key)
 let f=djet.find(q=>q.sample==key)
 let signed(x)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),2)
 (if key=="nominal" [$g$] else [$2g$],nm(r.events),
  [#fixed(float(r.pre_pct),2) ± #fixed(float(r.pre_se_pct),2)], fixed(float(r.raw_pct),2),signed(r.clip_shift_pp),
  [#fixed(float(f.pb),1) ± #fixed(dsig(f),1)])
}
#table(columns:(0.8fr,0.9fr,1.35fr,1fr,1fr,1.35fr),align:(left,right,right,right,right,right),inset:(x:3.2pt,y:3.7pt),
 [Intensity],[Events],[Before (%)],[File (%)],[Clip (pp)],[$N_j>=3$ (pb)],..dline("nominal"),..dline("double"))
#fine[Before gives the negative fraction from all proposals. File gives the fraction after unweighting. Clip is the change predicted from the same proposals when imposing the bound. The last column includes overflow.]

#let dns=djet.find(q=>q.sample=="nominal")
#let dbs=djet.find(q=>q.sample=="double")
#let dsign(x)=(if x < 0 {"−"} else {"+"})+fixed(x,1)
#let dflags(q)={
 let seq=dtest.filter(r=>r.at(q)!="")
 str(seq.filter(r=>float(r.at(q)) < 0.05).len())+" of "+str(seq.len())
}
#headingline[Independent grids at the same number of folds]
Both samples use 32 folds, KL summation, label averaging and centred
ISR controls. Doubling $g$ moves the signed integral by $+11.3 plus.minus 36.9$ pb
and the inclusive three-jet rate by
#dsign(float(dbs.pb)-float(dns.pb)) ±
#fixed(calc.sqrt(calc.pow(dsig(dbs),2)+calc.pow(dsig(dns),2)),1) pb.
For signed count $s$ among $h$ passing records in a sample of $N$
with absolute integral $J$ and error $delta J$, each rate and variance are
$ sigma_(>=3) = J s/N, quad
  hat(V)(sigma_(>=3)) = (s/N)^2 (delta J)^2 + J^2 (N h - s^2)/(N^2 (N-1)). $
In each #link(data+"first_screen_ratio.csv")[sampled channel] $c$, let
$L_c$ and $Y_c$ sum the removed rate and absolute weight in units of the
generation bound over all trials. The shortfall
$(sum_c J_c L_c slash Y_c) slash (sum_c J_c)$ drops from 23.44% to 4.43%
before survival and compensation. Unsampled channels carry 0.015%
and 0.093% of $J$.

#panel(warn:true)[*Reading the tests.* After separate Holm adjustments,
#dflags("p_holm") absolute tests and #dflags("shape_p_holm") shape
tests fall below 0.05. All six adjusted probabilities for $d_3$, $d_4$
and the jet count are one. Both flags concern the second jet (§76d).]

#fine[#link(data+"first_density_tests.csv")[All tests] · #link(data+"first_density_bins.csv")[Displayed observables] · #link(data+"first_density_focus.csv")[Jet counts] · #link(data+"first_density_rates.csv")[Rates]]

#pagebreak()
#chapter("76d","Validation   /   Repeated showers",[A deficit in one second-jet bin],
[The same observable triggers both flags in §76c. The largest local change occurs at 110–120 GeV in the transverse momentum of the second jet. How much of it survives a change in shower seeds?]) <reshower>

#let rs-table=tabledata("reshower_summary")
#let rs-pair(k)=rs-table.find(z=>z.sample=="double_minus_nominal" and z.window==k)
#let rs-v(x)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),2)
#let rs-line(k,lab)={
  let z=rs-pair(k)
  let value(q)=rs-v(z.at(q+"_pb"))+" ± "+fixed(float(z.at(q+"_se")),2)
  (lab,value("original"),value("fresh"),value("shift"))
}
All 171 nominal and 43 doubled entries are positive. Neither sample has a
hit above the generation bound in this bin. The local difference is $-4.62$
standard errors. The absolute and shape tests of the 13-bin spectrum give
Holm-adjusted probabilities of 0.0498 and 0.0268. The logarithmic and
low-range versions of this distribution have no adjusted flag.

#image("first_reshower.svg",width:100%)
#fine[Left, the original showers and eight fresh showers of each hard file. Dashed lines show the fresh means. Right, differences of bin integrals. The last interval contains all three preceding bins. Vertical bars show one standard error.]

#headingline[The sampling unit is the hard event]
For each hard event $i$ let $s_i$ be its sign and $A_(i r)$ indicate the
selected bin after shower $r$, with $r=0$ for the original. Concatenate the
following pair over bins and use one hard file at a time,
$ X_i = s_i lr(( A_(i 0), 1/8 sum_(r=1)^8 A_(i r) )), quad
  hat(sigma) = J overline(X) , quad
  hat(V) = frac(J^2, N (N-1)) sum_i (X_i - overline(X)) (X_i - overline(X))^T
            + (delta J)^2 overline(X) overline(X)^T . $
Use the two samples independently. The off-diagonal block measures
the covariance between old and new showers of the same hard file.
#table(columns:(1.14fr,1fr,1fr,1fr),align:(left,right,right,right),inset:(x:3pt,y:3.7pt),
  [Selection],[Original],[Fresh mean],[Paired change],
  ..rs-line("110_120",[110–120 GeV]),
  ..rs-line("100_130",[100–130 GeV]),
  ..rs-line("nj30",[$N_j>=3$ at 30 GeV]))
#fine[All rates in pb. The first two columns give doubled minus nominal. The last gives fresh minus original for this difference. The fresh mean excludes the original shower.]

The isolated deficit shrinks under the 192,000 fresh continuations.
Keeping the original 13 bins gives $chi^2 = 19.73$ for 13 degrees of
freedom and 19.72 for 12 after normalisation. We chose this check
after inspecting the first comparison. The hard events, grids and
bounds are shared. Seven of the sixteen new streams logged eleven
above-unity ISR trial weights in Pythia. All events were retained with
their original signs. An independent test of the hard samples remains open.

#fine[#link(data+"first_reshower_streams.csv")[Shower counts] · #link(data+"first_reshower_clusters.csv")[Joint moments] · #link(data+"first_reshower_summary.csv")[Paired differences] · #link(data+"first_reshower_tests.csv")[Spectrum tests]]

#pagebreak()
#chapter("77","Validation   /   Matching choices",[Varying one input at a time in $Z$ production],
[How stable is the recoil spectrum when the splitting rule, the initial-state regulator, the proposal intensity or the scale passed to the shower changes?]) <varyinputs>

#image("first_variations.svg",width:100%)
#fine[The dashed line and band show the nominal prediction and its standard error. The denominator is the same showered four-site Δ rate throughout each panel. Each Δr sample has 100,000 events with 32 sites, the history sum and independent grids and streams.]

#let varrows=tabledata("variations_table")
#let varp(x)=if float(x) < 0.0005 {"<0.001"} else {fixed(float(x),3)}
#let varcell(r,k)={
 let y=float(r.at(k+"_relative_pct"))
 let err=float(r.at(k+"_relative_se_pct"))
 ([(#(if y < 0 {"−"} else {"+"})#fixed(y,2) ± #fixed(err,2))],varp(r.at(k+"_p_holm")))
}
#table(columns:(1.27fr,1.45fr,.69fr,1.45fr,.69fr,.79fr),align:(left,right,right,right,right,right),inset:(x:2.6pt,y:3.4pt),
 [Variation],[0–6 (%)],[$p_("adj")$],[10–56 (%)],[$p_("adj")$],[#text(size:8pt)[Negative]],
 ..varrows.map(r=>(r.name,..varcell(r,"0_6"),..varcell(r,"10_56"),nm(r.negative))).flatten())
#fine[The table uses nominal $Delta_r$ as denominator. Percentages give the change of the showered rate. The two-sided tests use absolute differences in pb with a Holm adjustment over all twelve comparisons. The last column counts negative events in the file.]

#headingline[Inputs held fixed and varied]
The cap changes $r=1.5$ in $min(R,r max(M,0))$, where $R$ and $M$
are the real and MC terms. The initial-state scale moves from 2 GeV
in the first emission and its coupling provider. The later shower
retains 2 GeV. Doubling the intensity recomputes the local screen.
The last run passes the minimum of each directed scale and the common
ceiling. It records a tighter input for
#nm(varrows.find(r=>r.arm=="dip").tighter) events.

Only the directed scales in 10–56 GeV pass the 12-test Holm threshold.
The shift is $+206$ pb before showering and $-400 plus.minus 125$ pb after
showering. The ratio to folded Δ moves from 0.969 to 0.953.

#fine[Shared denominators correlate shifts. The range has no coverage interpretation and omits PDF and hard-scale uncertainties. #link(data+"first_variations_rates.csv")[Rates] · #link(data+"first_variations_contrasts.csv")[Differences in pb] · #link(data+"first_variations_covariance.csv")[Covariances] · #link(data+"first_variations_starts.csv")[Starting scales]]

#pagebreak()
#chapter("78","Validation   /   Independent envelope check",[How much does clipping hide in $W^+j$?],
[Run again on the same grids with a fourfold increase of the acceptance bound, replacing multiplier 2 by 8. Keep the 32-site radiation rule and history sum fixed. Use independent seeds in all 107 generation splits.]) <freshbound>

#image("first_envelope.svg",width:100%)
#fine[Each point gives a channel's contribution to the change in the expected negative fraction, at fixed production quotas. The two integration channels of each subprocess are numbered 1 and 2. The labels give representative incident flavours. The two streams estimate the same difference with independent proposals.]

#let env=tabledata("envelope")
#let enrow(r)=(
 r.factor, nm(r.events),nm(r.over),fixed(float(r.raw),3),
 [#fixed(float(r.e2),3) ± #fixed(float(r.e2_se),3)],
 [#fixed(float(r.e8),3) ± #fixed(float(r.e8_se),3)],
 [#fixed(float(r.delta),3) ± #fixed(float(r.delta_se),3)])
#table(columns:(.69fr,.91fr,.76fr,.71fr,1.44fr,1.44fr,1.46fr),align:(left,right,right,right,right,right,right),inset:(x:2.6pt,y:3.5pt),
 [Factor],[Events],[Over],[File (%)],[$f_2$ (%)],[$f_8$ (%)],[Shift (pp)],..env.map(enrow).flatten())
#fine[Over counts proposals above the bound used for generation. File is the observed negative fraction. Both predictions $f_2$ and $f_8$ in a row use all trials from that stream, including rejections. The shift keeps their covariance.]

#headingline[Two bounds on the same proposed point]
Divide the absolute and negative weights by the factor-two bound,
giving $Y$ and $L$. Increasing that bound by a factor $b in {1,4}$
gives total and negative acceptance probabilities
$ A_b=min(Y slash b,1), quad D_b=L slash max(Y,b). $
For channel $c$ let $p_c$ be its fraction of the production quota.
Then $f_(2b)=sum_c p_c overline(D)_(b c) slash overline(A)_(b c)$.
We propagate the sample covariance of $(Y,L,A_1,D_1,A_4,D_4)$ through
these ratios at fixed quotas. This linearisation omits higher-order
effects of stopping each stream at a fixed number of acceptances.

#let ex=env.first()
#let ey=env.last()
#let ez=(float(ey.delta)-float(ex.delta))/calc.sqrt(calc.pow(float(ex.delta_se),2)+calc.pow(float(ey.delta_se),2))
#panel[The two shift estimates differ by #fixed(ez,2) combined
standard errors. At equal output the estimated number of trials rises
by factors of #fixed(float(ex.cost),3) and #fixed(float(ey.cost),3)
in the two streams. A larger bound tests the observed tails.
It cannot exclude an unobserved tail or establish differential agreement.]

#fine[#link(data+"first_envelope_moments.csv")[Six-variable moments] · #link(data+"first_envelope.csv")[Full rate and work estimates]]


#pagebreak()
#chapter("78b","Validation   /   Cross sections and shapes",[How many differences survive reweighting?],
[Repeat the showered comparisons on all 126 files. If we restore the weight of events above the bound, their statistical uncertainty changes too. Several bins may contain the same event.]) <covrestore>

#image("first_covariance.svg",width:100%)
#fine[Numbers of spectra below a Holm-adjusted probability of 0.05. Each family contains one comparison and test type across 21 processes. Subscripts give the number of sites. The shaded row uses the restored channel means with the original covariance to expose the effect of omitting the uncertainty in the correction.]

#headingline[Propagate the change in the denominator]
For event $i$ in channel $c$, let $x_i$ be its vector of signed bin fills
and $r_i$ the absolute proposal weight divided by the production bound.
Take $h_i = max(1,r_i)$ for full restoration, or cap $h_i$ at four
to model an increase from factor two to eight. Write
$ a_i=h_i slash overline(h)_c, quad
  u_c=overline(a x)_c, quad u=sum_c n_c u_c slash N,
  quad v_i=(u_c-u)+a_i (x_i-u_c). $
The bars denote averages within the channel. Of the $N$ recorded events,
$n_c$ are in $c$. Let $J$ be the absolute integral with standard error $delta J$. For the vector of bin rates $J u$, the
estimated covariance, allowing the channel fractions to fluctuate, is
$ V=J^2/(N (N-1)) sum_i v_i v_i^top + (delta J)^2 u u^top . $
The last term propagates the independent absolute integral. Pooling all
events in one channel gives the fourth row. Setting $a_i=1$ returns
the file covariance. For shapes we propagate the normalisation over the
eligible bins on each side, excluding cumulative spectra.

#panel[For $Delta r$ with 32 sites and KL against four-site $Delta r$,
20 absolute flags persist, seven disappear and one appears. Of the
resulting 21, 19 concern processes losing at least 1% of absolute
weight in either file. In $W^+ W^- b overline(b)$ the two four-site
methods give zero flags in 48 spectra, rising spuriously to 12 with
the covariance held fixed. Fewer flags can reflect poorer precision.]

#fine[These correlated tests condition on the observed tails, grids and bounds.
#link(data+"first_covariance.csv")[Counts, eligibility and flag transitions for all twelve comparisons]]

#pagebreak()
#chapter("79","Folding   /   Independent event samples",[Do extra folds pay for themselves?],
[Each calculation uses the explicit history sum and both centred ISR controls. It trains its own integration grids. The two 32-site samples distinguish between-run fluctuations from a change of rule.]) <freshfold>

#image("first_fresh.svg",width:100%)
#fine[The first two points of each group are probabilities inferred from the same trials, with one standard error. The third is the fraction actually written to the event file. Different panels use different scales. The 64-site lattice uses $(1,39,9)$.]

#let frsum=tabledata("fresh_summary")
#let frbud=tabledata("fresh_budgets").find(r=>r.stage=="2")
#let frline(r)={
 let sign(x)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),2)
 let name=if r.process=="bb" [$b overline(b)$] else [$W^+ j$]
 let label=if r.sample=="adaptive" {"Variable"} else {"64"}
 let flags(k)=r.at(k+"_flags")+"/"+r.at(k+"_count")
 let digs=if r.process=="bb" {4} else {3}
 let signed(x)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),digs)
 ([#name, #label], [#signed(r.gap) ± #fixed(float(r.se),digs)],sign(r.pull),
 fixed(float(r.gen),2),fixed(float(r.total),2),flags("absolute"),flags("shape"))
}
#table(columns:(1.28fr,1.77fr,.67fr,.71fr,.71fr,.78fr,.71fr),align:(left,right,right,right,right,right,right),
 inset:(x:2.7pt,y:3.7pt),
 [New rule],[Sign change (pp)],[$z_I$],[Gen.],[Total],[Rates],[Shapes],
 ..frsum.filter(r=>r.reference=="suite32").map(frline).flatten())
#fine[Subtract the production 32-site sample before clipping. The integral pull $z_I$ adds the two integration errors in quadrature. Times divide the worker seconds per effective event by the 32-site value for generation alone or for the whole run. The last columns count tests below 0.05 after Holm adjustment within each pair and family.]

#headingline[Choosing the number of sites before the radiation]
Use the frozen Born score $u$ and threshold $h$ of #link(<score>)[§66c].
For $0<u<=0.35$ take the 16 even sites of the shifted rule with the
appropriate weight. For $u>=h$ generate two independently shifted
32-site lattices on the same radiation grid. All remaining states get
32 sites. Both Poisson lists keep their original law. The two independent
shifts and the interleaving used in the fixed 64-site run give different
correlations among sites.

#let frratio(n)=fixed(100*float(frbud.at("calls_"+n))/float(frbud.allocations),1)+"%"
At generation, #nm(frbud.allocations) decisions give #frratio("16")
at 16 sites, #frratio("32") at 32 and #frratio("64") at 64. The mean
is #fixed(float(frbud.mean_sites_per_allocation),2) sites conditional on
an allocation. Early returns stay in the time measurement.

#panel[We retain 32 sites with the history sum for merging. At 64 sites
the bottom sample writes zero negatives instead of one and costs 58%
more per effective event. For $W^+j$ the variable rule lowers the mean
time by 8.1% but writes 1,084 negatives against 1,066. Its pre-clipping
gain is 1.5 standard errors. With one timing on different workers and no
merged implementation, this evidence is insufficient to switch.]

#fine[#link(data+"first_fresh_rates.csv")[Rates and timing] · #link(data+"first_fresh_tests.csv")[Spectrum tests] · #link(data+"first_fresh_focus.csv")[Selected bins and jet rates] · #link(data+"first_fresh_summary.csv")[All pairs]]

#pagebreak()
#chapter("79b","Folding   /   Independent variable-rule repeat",[Does the excursion recur with fresh grids?],
[The first variable-allocation sample had an excess in one leading-jet bin. We chose that interval after inspection, then fixed the selection, sample size and analysis before generating a second sample.]) <varrepeat>

#let va-all=tabledata("adaptive")
#let va(k)=va-all.find(r=>r.sample==k)
#let va-s(x)=(if float(x) < 0 {"−"} else {"+"})+fixed(float(x),1)
#let va-val(k)=va-s(va(k).post)+" ± "+fixed(float(va(k).post_se),1)
#let va-int(k)="["+va-s(va(k).lo)+", "+va-s(va(k).hi)+"]"
#let va-new=va("repeat-fixed")
#let va-line(k,label)={
 let r=va(k)
 ([#label], va-val(k),va-int(k),va-s(r.z))
}

Each $W^+ j$ file has 50,000 events. We use the leading anti-$k_T$ jet at
$R=0.4$, $p_T>20$ GeV and $abs(eta)<4.5$. We integrate from $10^(1.8)$ GeV
to 100 GeV. The reference $C$ is the arithmetic mean of three independent
estimates with 32, 32 and 64 sites. Its variance is the sum of their
variances divided by nine. The variable rule uses a frozen function of
the Born point to allocate 16, 32 or 64 sites. We keep the explicit
history sum and both initial-state controls throughout.

#image("first_adaptive.svg",width:100%)
#fine[Points show one standard error, including the uncertainty on the integrated absolute rate. The band shows $C$ with its own error. Net migration counts signed entries minus exits. The components in B are correlated.]

#table(columns:(1.38fr,1.03fr,1.25fr,.48fr), align:(left,right,right,right),inset:(x:3pt,y:3.7pt),
[Showered contrast],[Change (pb)],[95% interval (pb)],[$z$],
..va-line("adaptive-fixed",[Original $- C$]),
..va-line("repeat-fixed",[*Repeat $- C$*]),
..va-line("repeat-adaptive",[Repeat $-$ original]),
..va-line("combined-fixed",[Mean of both $- C$]),
)

We divide each difference by its standard error to obtain $z$.
The second row gives the planned two-sided test ($p=#fixed(float(va-new.p),3)$).
The interval includes zero and allows a positive shift of up to
#fixed(float(va-new.hi),1) pb at 95% confidence.
The first two differences share the variance of $C$. This term cancels
in their difference and enters once in the last row, which is descriptive.

The repeat averages #fixed(float(va("repeat").sites),2) sites per generation
allocation. With the display bins of each comparison, Holm tests of the full
spectra flag #va("repeat").absolute_flags of #va("repeat").absolute_count
in absolute rates and #va("repeat").shape_flags of #va("repeat").shape_count
in shape at 5%. A test of a spectrum asks a different question from the
single-bin check. We retain 32 fixed sites for the survey and merging.

#let va-dir=tabledata("adaptive_direct").filter(r=>r.id=="wpj-08-2")
#let va-prob(v,k)=fixed(float(va-dir.find(r=>r.pooling==v and r.kind==k).holm),3)
An exploratory #link(data+"first_adaptive_direct.csv")[direct comparison]
of the two variable samples flags the azimuthal separation of the $W^+$
and leading jet. For 5° bins the adjusted probabilities are
#va-prob("native","absolute") (absolute) and #va-prob("native","shape")
(shape). With 10° bins they become #va-prob("display","absolute") and
#va-prob("display","shape"). Neither sample flags this angle against $C$.

#let va-cost(k,label)={
 let r=va(k)
 ([#label],fixed(float(r.sites),2),fixed(float(r.pre_pct),3)+" ± "+fixed(float(r.pre_se_pct),3),fixed(float(r.raw_pct),3),fixed(float(r.seconds_per_effective),3))
}
#table(columns:(1fr,.64fr,1.55fr,1fr,1.17fr),align:(left,right,right,right,right),inset:(x:3pt,y:3.7pt),
[Variable run],[Sites],[Before clipping (%)],[In file (%)],[s / effective],
..va-cost("adaptive",[Original]),..va-cost("repeat",[Repeat]))
#fine[Mean site count in generation, negative fractions before clipping and in the file, and worker seconds per effective event. The last quantity includes training. A single timing per file cannot separate machine and algorithm effects.]

#pagebreak()
#chapter("80","FxFx   /   Hard weights",[Where the merging factors enter],
[Combine stable $W^+$ production with zero, one and two Born partons at 13 TeV. The number of resolved jets after showering may differ from this Born multiplicity.]) <fx-note>

#let fx-t=tabledata("fx_totals")
#let fx-s=tabledata("fx_spectra")
#let fx-r=tabledata("fx_ratios")
#let fx-m=("df","rb")
#let fx-name(m)=if m=="df" [Δ] else [Δr]
#let fx-a(m,n,q)=fx-t.find(r=>r.njets==str(n) and r.method==m and int(r.cut)==q)
#let fx-fold=fx-a("rb","all",30).fold.split(" ").join(" × ")
#let fx-num(x,p)=if x=="" {"—"} else {
  let y=float(x)
  (if y < 0 {"−"} else {""})+fixed(y,p)
}
#let fx-pm(x,s,p,f:1) = {
 let a=float(x)*f
 let u=float(s)*f
 let lim=calc.pow(10.,-p)
 fx-num(a,p)+" ± "+(if 0 < u and u < .5*lim {"<"+fixed(lim,p)} else {fixed(u,p)})
}
#let fx-cite(k,t)=link(data+"first_fx_"+k+".csv",t)
#assert(fx-t.len()==32)
Both use #raw("ickkw = 3"), #raw("fxfx_delta = T") and a 10 GeV jet cut.
The folds are $2 times 2 times 1$ for Δ and #fx-fold with the explicit history sum for Δr at every multiplicity.

#headingline[One projected flavour at a time]
Factor the projected and real merging weights $D_B,D_(H,x)$ out of
the hatted terms. At site $f$ of the list $X$, $x$ labels the outer leg, sector
$c$ and flavour. Write $hat(R)_x$ for the real term, $hat(M)_x^B,hat(M)_x^H$
for the two MC subtractions and $hat(T)_f,hat(T)_x$ for the remaining terms
without and with this label. For Δ with damping $Delta_c$, in addition to
$D_B hat(T)_f$ once per fold, the hard and projected contributions are
$ H_x &= Delta_c D_(H,x) (hat(R)_x-hat(M)_x^H) , \
  S_x &= D_B (hat(T)_x + Delta_c hat(M)_x^B) + (1-Delta_c) D_(H,x) hat(R)_x . $
Projection retains the real merging factor. Δr sets $Delta_c=1$
here and uses the following sum before generating a record.
$ N_X^"FxFx" = sum_(f in X) lr( D_B hat(T)_f + sum_(x in f)
  [D_B (hat(T)_x+hat(M)_x^B)+D_(H,x) (hat(R)_x-hat(M)_x^H)] ) . $
Only in the kernel do both the real term and the mapped history sum take
the same outer $D_(H,x)$. Adding the latter sum again to $N_X^"FxFx"$ would
change the cross section.

#headingline[The auxiliary volume]
Before channel enhancement let $b_f$ denote the raw Born prefactor,
$b_"flat">0$ its flat counterpart and $V_f$ the site volume. The implemented
Born weight $w_f$ and increment $z_f$ obey
$ (w_f,z_f) = cases(
 (0,0) & "if " b_f=0 " or " D_B=0",",
 (b_"flat" V_f D_B,V_f) & "for an initial-state reference," ,
 (b_f D_B,b_f/b_"flat") & "for a final-state reference." ) $
Here $D_B$ is common to the folds, hence $sum_f w_f=b_"flat" D_B sum_f z_f$.
All 41 subprocesses use the first beam as reference. Among the 304 integrated
sectors, 90 have a final-state sister.

#headingline[Competition on one leg]
Let $hat(B)$ be the Born density without $D_B$, and $A_x$ the positive
radiation numerator per unit volume before merging and screening,
including the shower ratios and infrared regulator. Set $A_x=0$ for
a forbidden history. For all marks on leg $ell$ at one site, the
implemented rate per mark is
$ T_ell = sum_(x' in ell) D_(H,x') A_(x'), quad
 K_x = frac(D_(H,x) A_x, D_B hat(B)) min lr((1, frac(D_B hat(B) g_ell, T_ell))) . $
Set $K_x=0$ if $T_ell$, $D_B hat(B)$ or the proposal density $g_ell$ is non-positive.
The ratio $D_(H,x) slash D_B$ can enhance or suppress a rate until $sum_(x in ell) K_x = g_ell$.
#v(3pt)
#fine[#link(code+"deltar_local.f")[Born deposit]  ·  #link(code+"deltar_first.f90")[Record weights]  ·  #fx-cite("cost","Hard inputs and times")]

#pagebreak()
#chapter("80b","FxFx   /   Phase space",[Which jets can set a lower bound?],
[The exclusive clustering decides which outgoing quarks count as QCD jets. Before that decision the generator cannot demand 10 GeV of transverse momentum for every light parton.]) <fx-support>

Let $Q_B$ be the Born invariant mass, $Q_R$ the real invariant mass and
$s$ the squared hadronic energy. For initial-state radiation with
energy fraction $xi$, $Q_B^2=(1-xi) Q_R^2$. An assumed minimum
$Q_R^2 >= s tau_min$ therefore imposes
$ xi_min = max lr({0,1-Q_B^2/(s tau_min)}) . $
The earlier bound used $sqrt(s tau_min)=m_W+n p_("T",min)$
for $n$ Born jets and $p_("T",min)=10$ GeV. In the joint mode we
count only external masses for these jet terms. Here
$sqrt(s tau_min)=m_W$, so $xi_min=0$ on the Born domain. The analogous
change also applies to final-state and resonance bounds. The physical
jet cut after clustering is unchanged.

#image("first_fx_support.svg",width:100%)
#fine[The shaded region was removed before the physical test. The markers illustrate a real point at one jet and a Born projection at two jets. Neither measures a cross section.]

#headingline[A real event whose projection fails]
For $u overline(u) -> W^+ d overline(u)$ in the partonic centre of mass,
choose $(E,p_x,p_y,p_z)$ in GeV,
$ p_d=(1,1,0,0), quad p_(overline(u))=(sqrt(49.01),0,7,-0.1). $
The on-shell $W$ balances the three-momentum. Clustering $W^+ d$ first
has score $sqrt(p_W dot p_d)/2 = 4.52$ GeV, below the 7 GeV beam
score. The $d$ is weak. The real test skips the first eligible QCD
branching and the central scale is 81.73 GeV. The projection has at
most 1.004 GeV of jet transverse momentum. The real term must survive
at $xi=0.15780$, below the old minimum 0.18897.

#headingline[Two weak jets and the no-emission weight]
At $Q_B=90.458$ GeV an actual projection with two weak quarks passed the
clustering test. The old 100.419 GeV floor excluded all 32 soft endpoints.
A nonzero no-emission weight then had no stored Born momenta. Holding
the Born coordinates fixed and changing just the radiation bound restored
all 32 endpoints. The signed sum closed to $1.13 times 10^(-15)$ of
the absolute weight. We retained the error check and trained new grids
for both prescriptions at all three multiplicities.
#v(3pt)
#fine[#link(code+"setcuts.f")[Sampling bounds]  ·  #link(code+"cuts.f")[Physical selection]  ·  #link(code+"mint_module.f90")[Joint grid format, version 3]]

#pagebreak()
#chapter("80c","FxFx   /   Numerical stability",[A soft quark at a finite angle],
[A quark assigned to a weak clustering can have arbitrarily low energy. In a massless soft integral its small scalar product with a beam need not imply a small opening angle.]) <fx-angle>

#headingline[The two logarithms]
For two future-directed massless four-momenta $p_i$ and $p_j$, let $E_i$
denote the energy and $bold(n)_i$ the unit spatial direction in the
partonic centre-of-mass frame, and likewise for $j$. For opening angle
$theta$, scalar product $D$ and angular variable $r$,
$ D = p_i dot p_j = (E_i E_j)/2 norm(bold(n)_i - bold(n)_j)^2 ,
  quad r = D/(2 E_i E_j) = sin^2 (theta/2) . $
The pole contains $ln(2D/Q_"ES"^2)$. With Ellis–Sexton scale $Q_"ES"$,
soft cutoff $xi_"cut"$ and squared partonic energy $hat(s)$, define
$L=ln(xi_"cut"^2 hat(s)/Q_"ES"^2)$. The finite eikonal in the code is
$ I_"reg" = cases(
 L^2/2-pi^2/6 & quad abs(1-r) <= 10^(-6),
 (L+ln r)^2/2-"Li"_2 (r)-ln(1-r)ln r & quad "otherwise".) $
Here $"Li"_2$ is the dilogarithm. The first line uses the back-to-back
limit in the finite term only.

#image("first_fx_angle.svg",width:100%)
#fine[Fixed energies and scales from the #link(data+"first_fx_null_pair.csv")[integration point] (green). The scalar-product routine returns zero in the shaded range. The curves use the angle identity, varying only $theta$ to illustrate the arithmetic.]

#headingline[An integration point in $d overline(d) -> W^+ d overline(u)$]
The incoming $overline(d)$ has energy 101.19 GeV. The outgoing $overline(u)$
clusters first with the $W^+$ and has energy 15.42 keV. At $theta=1.436°$
one finds $D=4.901 times 10^(-7)$ GeV² and $r=1.570 times 10^(-4)$.
For $Q_"ES"=48.709$ GeV and $xi_"cut"=1/2$, the two quantities above
are $-21.607$ and $26.620$ respectively.

The shared scalar-product routine sets $abs(D)<10^(-6)$ GeV² to zero.
Taking its logarithm also contaminated the zero coefficient at Born
order, causing a false multiple-order error. When the routine returns a
non-positive value, the two massless soft terms now use the direction
identity above. Missing directions and zero separation still stop the run.
The original seed completed 99,008 grid draws. This occurred at the
initial grid stage, before the radiation lattice is used.
#v(3pt)
#fine[#link(code+"fks_singular.f")[Integrated soft and pole terms] · Numerical check in #raw("first_fx_angle.py")]

#pagebreak()
#chapter("81","FxFx   /   Signed normalisation",[What survives the veto?],
[The same hard file feeds each of three showers. Rejection contributes exactly zero. We retain the original number of hard events in the denominator.])

Let $N_n$ and $J_n$ be the input count and integrated absolute rate at
Born multiplicity $n$. Write $s_(n a)=plus.minus 1$ for the sign of
record $a$. For a bin $B$, $A_(n a) (Q,B)$ is one for a record accepted at
scale $Q$ and filling that bin, zero otherwise. The merged bin integral is
$ hat(sigma)_B (Q)= sum_(n=0)^2 J_n/N_n sum_(a=1)^(N_n) s_(n a) A_(n a) (Q,B) . $
Before the veto set $A=1$ for every input. Replacing $s$ by one gives
the absolute rate $U$. The negative fraction is $(1-hat(sigma)/U)/2$.
Pooling event counts across multiplicities would give the wrong weights.

#let fx-rows=fx-m.map(m=>(0,1,2,"all").map(j=>{
 let u=fx-a(m,j,0)
 let v=fx-a(m,j,30)
 let name=if j=="all" [#fx-name(m) sum] else [#fx-name(m) · #j]
 (name,nm(u.entries),fx-num(float(u.signed_pb)/1000,3),fx-num(u.negative_pct,3),
  nm(v.entries),fx-pm(v.signed_pb,v.signed_se,3,f:.001),fx-pm(v.negative_pct,v.negative_se,3))
}).flatten()).flatten()
#{
 set par(leading:2pt)
 show table.cell: set text(size:8.6pt)
 table(columns:(.86fr,.86fr,.88fr,.84fr,.93fr,1.62fr,1.61fr),align:(left,)+(right,)*6,inset:(x:3.4pt,y:4.2pt),
 [Born $n$],[Inputs],[Pre, nb],[Pre, %],[Kept],[Post, nb],[Post, %],..fx-rows)
}
#fine[Rates in nb and negative fractions in percent at $Q=30$ GeV. “Pre” uses recorded signs and can differ from the signed MINT integral. Errors combine event and normalisation contributions. #fx-cite("totals","All scales")  ·  #fx-cite("rates","Signs and vetoes")]

#headingline[How many equal positive events?]
For the inclusive selection after the veto, write $K_n$ for the number
kept. The effective count is
$ N_"eff"=hat(sigma)^2 / sum_(n=0)^2 K_n (J_n/N_n)^2 . $
#table(columns:(1.3fr,1.05fr,1.05fr,1.2fr,1.5fr),align:(left,)+(right,)*4,inset:(x:4pt,y:4.2pt),
 [Prescription],[Pre $N_"eff"$],[Post $N_"eff"$],[Worker h],[s / post $N_"eff"$],
 ..fx-m.map(m=>{
  let r=fx-a(m,"all",30)
  let integer(a)=nfmt(int(calc.round(float(a.effective))))
  (fx-name(m),integer(fx-a(m,"all",0)),integer(r),fx-num(float(r.cpu)/3600,2),fx-num(r.per_eff,3))
 }).flatten())
#fine[Total MINT worker time for all three multiplicities, including grid preparation and integration. The showers are excluded. Each timing is one observation on a heterogeneous cluster. Effective counts concern the inclusive sum alone.]

#headingline[Survival by sign at 30 GeV]
#let fx-keep(m,n)={
 let old=fx-a(m,n,0)
 let now=fx-a(m,n,30)
 let k=int(now.negative)
 let h=int(old.negative)
 let rate(j,l)=if l==0 {"—"} else {fx-num(100*j/l,2)}
 let contrib=100*k*float(old.abs_pb)/int(old.entries)/float(fx-a(m,"all",30).abs_pb)
 (rate(int(now.entries)-k,int(old.entries)-h),rate(k,h),fx-num(contrib,4))
}
#{
 set par(leading:2pt)
 show table.cell: set text(size:8.6pt)
 table(columns:(.51fr,1fr,1fr,1.08fr,1fr,1fr,1.08fr),align:(left,)+(right,)*6,inset:(x:3pt,y:3.2pt),
  [Born $n$],[Δ plus (%)],[Δ minus (%)],[Δ share (pp)],[Δr plus (%)],[Δr minus (%)],[Δr share (pp)],
  ..(0,1,2).map(n=>(str(n),..fx-keep("df",n),..fx-keep("rb",n))).flatten())
}
#fine[Plus and minus give the acceptance among events of the indicated sign. Each share divides the accepted negative weight in that row, taken in absolute value, by the total accepted absolute weight in the same prescription. These contributions sum to the merged weight fraction in §81d, up to rounding.]

#pagebreak()
#chapter("81b","FxFx   /   Soft weak quarks",[Which soft quarks survive matching?],
[The low-mass region in §80b motivates a check on the events that reach Pythia. We select a common window in both prescriptions before applying the jet veto.]) <fx-weak>

Let $M$ be the invariant mass of the two incoming partons in the
written event, $m_W$ the mass of its $W$ and $p_w$ the smallest
transverse momentum of a final quark labelled as weak. If there is no
such quark take $p_w=infinity$. For a sample of Born multiplicity
$n=1,2$, set $T=10$ GeV and use the indicator
$ X_n (epsilon) = bold(1){M<m_W+n T-epsilon} thin
 bold(1){p_w<T-epsilon} . $
In a real event $n$ still counts the Born partons. The generation cut
acts after clustering. Neither a weak quark nor the real parton set
aside by the merging prescription must pass it as an individual jet.

#let fwdat=tabledata("fx_weak")
#assert(fwdat.len()==180)
#let fw(m,n,q,t:"selected",s:0)=fwdat.find(r=>r.method==m and int(r.njets)==n and r.window==t and int(r.q)==q and int(r.subtract)==s)
#let fw-sign(r)=nm(r.positive)+" / "+nm(r.negative)
#let fw-rate(r)=if r.se_pb=="" [—] else [#fx-pm(r.pb,r.se_pb,3)]
#let fw-rows(func)=fx-m.map(m=>(1,2).map(n=>func(m,n)).flatten()).flatten()
#headingline[From the hard file to the accepted rate]
#{
 set par(leading:2pt)
 show table.cell: set text(size:8.7pt)
 table(columns:(.74fr,1.13fr,1.42fr,1.13fr,1.42fr,1.13fr),align:(left,)+(right,)*5,inset:(x:3pt,y:4.4pt),
 [Born $n$],[Hard + / −],[Hard, pb],[Kept + / −],[Kept, pb],[Margin + / −],
 ..fw-rows((m,n)=>([#fx-name(m) · #n],fw-sign(fw(m,n,0)),fw-rate(fw(m,n,0)),
 fw-sign(fw(m,n,30)),fw-rate(fw(m,n,30)),fw-sign(fw(m,n,30,t:"margin")))))
}
#fine[Hard and kept columns use $epsilon=0$ before and after matching at 30 GeV. The last column requires $epsilon=10$ MeV after matching. Count pairs list positive and negative events separately. A dash indicates no observed contribution and no empirical error estimate.]

#headingline[Changing the merging scale]
Write $A_a (Q)$ for the binary acceptance of record $a$. In the window
the signed change relative to 30 GeV is
$ delta sigma_n (Q) = J_n/N_n sum_(a=1)^(N_n)
  s_(n a) X_(n a) (0) [ A_a (Q) - A_a (30 thin "GeV") ] . $
The two showers have independent seeds but use the same hard records.
With $K$ changes in either direction and $D$ the signed sum over accepted changes
including $s X$, the estimated variance is
$ J_n^2 (K-D^2/N_n)/(N_n dot (N_n-1)) + (delta J_n)^2 (D/N_n)^2 . $

#{
 set par(leading:2pt)
 show table.cell: set text(size:8.7pt)
 table(columns:(.72fr,1.32fr,1.32fr,1.32fr,1.32fr),align:(left,)+(right,)*4,inset:(x:3pt,y:4pt),
 [Born $n$],[$sigma_n (20)$],[$delta sigma_n (20)$],[$sigma_n (45)$],[$delta sigma_n (45)$],
 ..fw-rows((m,n)=>([#fx-name(m) · #n],fw-rate(fw(m,n,20)),fw-rate(fw(m,n,20,s:30)),
 fw-rate(fw(m,n,45)),fw-rate(fw(m,n,45,s:30)))))
}
#fine[Window contributions in pb. Scales in GeV. Each denominator includes the entire hard sample. #fx-cite("weak_cells","Joint outcomes")  ·  #fx-cite("weak","Signs and rates")]

We chose the window after diagnosing the phase-space problem and before
training the new grids. The written masses follow the final mass
assignment. The selected events need not have arisen from the map of
§80b. The table cannot quantify the change relative to the old bound.

#pagebreak()
#chapter("81c","FxFx   /   Generation bound",[What would a larger bound change?],
[The shower can accept positive and negative weights at different rates. Apply both weight choices to the same hard events and the same veto outcomes.]) <fx-bound>

#let fb=tabledata("fx_bound")
#let fh=tabledata("fx_bound_hard")
#assert(fb.len()==48 and fh.len()==6)
#let fget(m,q,k,level:"f8")=fb.find(t=>t.method==m and int(t.scale)==q and t.quantity==k and t.level==level)
#let fshift(r,p)=fx-pm(r.move,r.paired_se,p)
#let fcount(m,k)=fh.filter(r=>r.method==m).map(r=>int(r.at(k))).sum()
#let fbhead(m)=[#fx-name(m) has #nfmt(fcount(m,"above")) hits above the original bound and #nfmt(fcount(m,"above8")) above the enlarged one.]

For hit $i$ let $r_i$ be the absolute weight divided by its original
bound, which already includes a factor two. For a multiplier $F>=2$
the ratio of hit probabilities and its normalisation in the unsplit
generation channel $c$ are
$ (min(2r_i/F,1))/(min(r_i,1)) = 2/F u_i (F), quad
 u_i (F) = min(F/2,max(1,r_i)), quad
 b_i (F)=(N_c u_i (F))/(sum_(j in c) u_j (F)) . $
Here $N_c$ counts the recorded hits in $c$. #fbhead("df") #fbhead("rb")

#headingline[Compare the two methods after the veto]
Let $A_i (Q)$ be the acceptance indicator at merging scale $Q$, $s_i$
the hard sign and $X_i=(s_i A_i,A_i)$. Sum the three Born multiplicities,
each with its own absolute integral $J_n$ and count $N_n$.
$ (S_F,U_F) = sum_(n=0)^2 J_n/N_n sum_(i in n) b_i (F) X_i ,
 quad p_F = 50 (1-S_F/U_F) . $
Here $S_F$ and $U_F$ are the signed and absolute rates in pb and
$p_F$ is the negative fraction in percent. For $Y=S,p$ let
$delta Y=Y_8-Y_2$. The last two rows compare $delta Y$ in Δr and Δ.
The final row replaces 8 with infinity.

#let fbrow(m,name,l:"f8")=(name,
 fshift(fget(m,30,"signed_pb",level:l),2),
 fshift(fget(m,30,"negative_pct",level:l),4))
#table(columns:(1.38fr,1.04fr,1.18fr),align:(left,right,right),inset:(x:4pt,y:3.5pt),
 [At $Q=30$ GeV],[$delta S$ (pb)],[$delta p$ (points)],
 ..fbrow("df",[Folded Δ]),..fbrow("rb",[Δr with KL]),
 ..fbrow("difference",[Δr minus Δ]),..fbrow("difference",[Δr minus Δ, no cap],l:"uncapped"))
#fine[Errors condition on the recorded channel counts. The first two rows share all their hard and shower data with the central prediction in §81. #fx-cite("bound","All scales")  ·  #fx-cite("bound_cells","Hit moments")  ·  #fx-cite("bound_hard","Hard inputs")]

#headingline[Why the error on the change can be small]
For $F=2,8$ let $h_(c F)$ be the mean of $b_i (F) X_i$ over channel $c$.
Stack the two vectors $b_i (F) [X_i-h_(c F)]$ to obtain $v_i$.
For each multiplicity let $y_n$ be the mean of the corresponding
uncentred vectors over its $N_n$ hits. The covariance estimate for
$(S_2,U_2,S_8,U_8)$ conditional on the channel counts is
$ V = sum_(n=0)^2 [ (J_n/N_n)^2
 sum_(c in n, N_c>1) N_c/(N_c-1) sum_(i in c) v_i v_i^T
 + (delta J_n)^2 y_n y_n^T ] . $
With $g$ the gradient of $delta Y$, the paired variance is $g^T V g$.
The two prescriptions have independent errors. A singleton gives no
estimate of dispersion. No weight can recover an unseen channel or
a missing tail.

#pagebreak()
#chapter("81d","FxFx   /   Negative weights",[How many accepted events are negative?],
[The fraction of records with a minus sign depends on how many events were generated at each Born multiplicity. The fraction of absolute cross section with a minus sign weights the records by what they represent.]) <fx-counts>

Write $K_n^+$ and $K_n^-$ for the accepted counts of either sign at a
given merging scale. Let $K_n=K_n^+ + K_n^-$ and $w_n=J_n slash N_n$. The
two fractions after the veto are
$ f_"count" = frac(sum_n K_n^-,sum_n K_n), quad
  f_"weight" = frac(sum_n w_n K_n^-,sum_n w_n K_n). $
They coincide within a single hard sample. Across samples the first
weights the individual fractions by $K_n$, the second by $w_n K_n$.
Only the second enters the relation between the signed and absolute
rates in §81.

#let fxc-row(m,q)={
  let r=fx-a(m,"all",q)
  (fx-name(m),str(q),nm(r.negative),nm(r.entries),
   fx-pm(r.count_pct,r.count_se,3),fx-pm(r.negative_pct,r.negative_se,3),
   fx-pm(r.count_minus_mass,r.count_minus_mass_se,3))
}
#{
  set par(leading:2pt)
  show table.cell: set text(size:8.6pt)
  table(columns:(.52fr,.48fr,.67fr,.81fr,1.36fr,1.36fr,1.45fr),
    align:(left,)+(right,)*6,inset:(x:3.1pt,y:4.2pt),
    [Setup],[$Q$],[Minus],[Kept],[Count (%)],[Weight (%)],[Difference],
    ..(30,20,45).map(q=>fx-m.map(m=>fxc-row(m,q)).flatten()).flatten())
}
#fine[Each setup uses three independent hard samples, with 100,000, 50,000 and 16,000 events. $Q$ is in GeV. Differences are count minus weight in percentage points. Repeating the shower at a different $Q$ reuses all three hard files.]

#headingline[Correlated errors for the two fractions]
For generic coefficients $u_n=1$ or $u_n=w_n$ write $f_u$ for either
ratio, $D_u=sum_n u_n K_n$ and $bold(k)_n=(K_n^+,K_n^-)^T$. At fixed
$N_n$ the accepted sign counts have the estimated covariance
$ C_n = frac(N_n upright("diag")(bold(k)_n) - bold(k)_n bold(k)_n^T,N_n - 1). $
This includes the possibility that a generated record contributes to
neither sign because of the veto. The two derivatives with respect to
the counts and the derivative with respect to $J_n$ are
$ bold(g)_(u n)=u_n/D_u (-f_u,1-f_u)^T , quad
  h_(u n)=cases(0 & "count", (K_n^- - f_u K_n)/(N_n D_u) & "weight"). $
With independent errors $delta J_n$ on the integrations, linear
propagation gives
$ hat("Cov")(f_u,f_v) = sum_n (bold(g)_(u n)^T C_n bold(g)_(v n)
   + h_(u n) h_(v n) (delta J_n)^2). $
The variance of the difference subtracts twice this covariance from
the sum of the individual variances. For a single hard sample this variance
vanishes. In a mixture the integration term can survive even if the
central weight per event happens to agree across samples.

#fine[#fx-cite("totals","Both fractions and the covariance") · #fx-cite("rates","Counts by multiplicity") · #fx-cite("pairs","Shared decisions across scales")]

#pagebreak()
#chapter("82","FxFx   /   Scale dependence",[Three showers of each hard input],
[The merging-scale comparison is paired inside each hard file. The two matching prescriptions and the three hard multiplicities are statistically independent.])

#image("first_fx_accepted.svg",width:100%)
#fine[Left, inclusive rates with a small horizontal displacement for clarity. Right, exclusive counts at $Q=30$ GeV with an inclusive last bin. Jets use anti-$k_T$, $R=0.4$, $abs(eta)<4.5$ and $p_T>30$ GeV. The choice of jet threshold is independent of $Q$.]

#headingline[The same event may survive twice]
For one method, one multiplicity and one bin suppress $n$ and $B$.
Let $C_q=sum_a s_a A_a (q)$ and $H_(q r)=sum_a A_a (q) A_a (r)$,
where $q,r$ are merging scales. Shower seeds differ but the input
index is shared. The product has no sign since $s_a^2=1$. Taking the
reported integration error $delta J$ as independent of the event draw,
our covariance estimate is
$ V_(q r)=(J/N)^2 (N H_(q r)-C_q C_r)/(N-1)
     +(delta J/N)^2 C_q C_r . $
Sum $V$ over the three multiplicities. Subtracting the central result
at $r=30$ GeV gives variance $V_(q q)+V_(r r)-2 V_(q r)$.
#let fx-inc(m,q)=fx-s.find(r=>r.obs=="inclusive" and r.method==m and int(r.cut)==q)
#table(columns:(1fr,1.2fr,1.2fr,1.45fr),align:(left,right,right,right),inset:(x:4pt,y:4.4pt),
 [Scale (GeV)],[Δ change (pb)],[Δr change (pb)],[Δr / Δ],
 ..(20,30,45).map(q=>{
  let moves(m)={
   let a=fx-inc(m,q)
   if q==30 {"reference"} else {fx-pm(a.cut_move_pb,a.cut_se,1)}
  }
  let u=fx-r.find(r=>r.obs=="inclusive" and int(r.cut)==q)
  (str(q),moves("df"),moves("rb"),if u.ratio=="" {"—"} else {fx-pm(u.ratio,u.ratio_se,4)})
 }).flatten())
#fine[Inclusive shifts from the 30 GeV prediction within each method and the ratio at equal scales. Normalisation errors are common across showers of one file. #fx-cite("pairs","Overlap counts")  ·  #fx-cite("spectra","Paired shifts")]

#headingline[Reproducing a shower]
Use the #fx-cite("rates","recorded shower seed") for each file and scale.
The original seed depends on the digest of the compressed event file
and on $Q$. Recompressing the same events can change that digest.
In both zero-parton samples, the builds before and after the
angular correction in §80c produced identical decompressed event
records. The files had different digests and hence different shower
seeds. All results here use the corrected build.

#pagebreak()
#chapter("83","FxFx   /   Differential checks",[Recoil and the first jet],
[The $W^+$ transverse momentum measures the vector recoil. The last clustering step measures the hardness of the leading resolved structure.])

#image("first_fx_recoil.svg",width:100%)
#fine[Central curves and markers use $Q=30$ GeV. Bands span 20, 30 and 45 GeV point by point, comparing like scales in each ratio. They are scale variations with finite statistics. Bars are one combined standard error. Marker positions are offset within each bin.]

#headingline[Definitions shared by the two figures]
Cluster all final gluons and quarks or antiquarks through bottom,
without a jet cut, with the longitudinally invariant $k_T$ algorithm at
$R=1$. We label the square root of the distance from $j+1$ to $j$
jets by $sqrt(d_(j,j+1))$. Missing transitions are kept separate from
the first bin. Areas and errors are divided by the physical bin width.
The momentum and density axes use inverse hyperbolic sine scales
to retain the neighbourhood of zero.

The ratio $R=U/D$ compares the Δr and Δ signed densities $U,D$.
With independent samples its variance estimate is
$(V_U+R^2 V_D)/D^2$, where $V_U,V_D$ include integration errors.
We show points with at least 20 entries per method, $D>2 sqrt(V_D)$
and nonzero difference error. The band requires all three ratios.
#v(2pt)
#fine[#fx-cite("bins","Bin counts and flows")  ·  #fx-cite("ratios","Equal-scale ratios and differences")]

#pagebreak()
#chapter("84","FxFx   /   Multiplicity boundaries",[The second and third jets],
[Two Born partons can resolve the second jet. The third tests radiation beyond the highest Born multiplicity.])

#image("first_fx_multijet.svg",width:100%)
#fine[Both panels cluster all final partons, with the conventions and ratio selection of §83.]

#headingline[Which channels are present?]
All 12 one-jet Born flavour assignments occur in the zero-jet real
sample. Only 102 of the 114 two-jet Born assignments occur in the
one-jet real sample. We count the other 12 once in the two-jet
calculation. Coverage below the merging boundary remains open.

#let fbset=tabledata("fx_boundary")
#let fbcol(m,q)={
  let r=fbset.find(t=>t.method==m and int(t.cut)==q)
  if r.se_pb=="" {return ([0],[—])}
  (str(int(r.positive)+int(r.negative)),fx-pm(r.signed_pb,r.se_pb,3))
}
#table(columns:(.83fr,.61fr,1.35fr,.72fr,1.35fr),align:(left,)+(right,)*4,inset:(x:3pt,y:2.7pt),
 [Method],[Hits],[Before (pb)],[Kept],[After (pb)],
 ..fx-m.map(m=>(fx-name(m),..fbcol(m,0),..fbcol(m,30))).flatten())
#fine[The #fx-cite("boundary","twelve extra assignments") at 30 GeV, weighted with $J_2/N_2$ even after vetoes. A dash denotes no observations.]

#headingline[What the veto changes]
Opposite signs at a common projected point may shower differently.
With pre-veto negative fraction $f$ and absolute-weighted acceptances
$a_+$ and $a_-$ by sign, the post-veto fraction is
$ f' = (f a_-)/((1-f)a_+ + f a_-) . $
For $0<f<1$ and nonzero acceptance, $f'<f$ precisely when $a_- < a_+$.
The local hard sum rule does not constrain the merged rate to equal
the unmerged inclusive prediction.

#pagebreak()
#chapter("84b","FxFx   /   Rapidity and jet momenta",[The boson and the three hardest jets],
[All three Born multiplicities contribute. A missing jet gives a separate entry in the data, outside the momentum spectrum.]) <fx-momenta>

#image("first_fx_leading.svg",width:100%)
#image("first_fx_subleading.svg",width:100%)

#fine[The $W^+$ rapidity uses the positive beam direction as its axis. Order the anti-$k_T$ jets with $R=0.4$, $abs(eta)<4.5$ and $p_T >20$ GeV by decreasing $p_T$. The leading jet is $j_1$. In particular, selecting $j_3$ requires a third jet in the showered event, even though the highest Born multiplicity is two.]
#v(2pt)
#fine[Curves and errors use $Q=30$ GeV. Shading spans the 20, 30 and 45 GeV predictions or their equal-scale ratios. Momentum and density axes use the inverse hyperbolic sine where indicated by the ticks. Rapidity is linear. See §83 for the choice of ratio points.]
#v(2pt)
#fine[#fx-cite("spectra","Bin integrals, including absences and overflow")  ·  #fx-cite("ratios","Differences and ratios")]

#pagebreak()
#chapter("84c","FxFx   /   Analysis thresholds",[Jet counts after the merging veto],
[Vary the analysis threshold on the same accepted events. The resulting three multiplicity distributions are correlated. They test how rapidly the event rate falls as softer jets leave the analysis.]) <fx-jets>

#image("first_fx_counts.svg",width:100%)
#fine[The final bin includes all events with at least three jets. The jet algorithm and acceptance are as in §84b. Shading varies the merging scale $Q$. Each panel has a fixed jet threshold, independent of $Q$.]

#headingline[Events with three or more jets]
#let fx-n-jet=(
  ("nj","20"),("nj30","30"),("nj50","50"))
#let fx-3j-row(obs,cut,q)={
 let f(r)=r.obs==obs and r.flow=="overflow" and int(r.cut)==q
 let get(m)={
   let r=fx-s.find(t=>f(t) and t.method==m)
   fx-pm(r.rate_pb,r.se,2)
 }
 let r=fx-r.find(f)
 (cut,str(q),get("df"),get("rb"),fx-pm(r.delta,r.se,2))
}
#{
 set par(leading:1.8pt)
 show table.cell: set text(size:8.6pt)
 table(columns:(.71fr,.61fr,1.48fr,1.48fr,1.5fr),align:(left,)+(right,)*4,inset:(x:3pt,y:3.1pt),
    [Jet cut],[$Q$],[Folded Δ],[Δr + KL],[Δr + KL minus Δ],
    ..fx-n-jet.map(pair=>(30,20,45).map(q=>fx-3j-row(pair.at(0),pair.at(1),q)).flatten()).flatten())
}
#fine[Thresholds in GeV, rates in pb. Errors on the difference combine the independent generation and shower samples of each method, including the integration uncertainty. They do not describe a change between thresholds.]

#headingline[What is being varied?]
The generation cut is 10 GeV. Merging uses its own $k_T$ clustering and
labels. A 30 GeV jet in this analysis need not coincide with the jet used
by the matching hook, even at $Q=30$ GeV. The highest-multiplicity sample
admits additional radiation.

#pagebreak()
#chapter("84d","FxFx   /   Differential tests",[Which spectra distinguish the two samples?],
[The rate in each bin includes all three hard multiplicities after the veto. We test absolute rates at the same merging scale $Q$, retaining the covariance of the bins.]) <fx-tests>

#let fxt=tabledata("fx_tests")
#assert(fxt.len()==33)
#let fxt-cell(obs,q)={
 let t=fxt.find(r=>r.observable==obs and int(r.cut_GeV)==q)
 let pv=if t.holm=="" { [—] } else if float(t.holm)<.001 { "<0.001" } else { fixed(float(t.holm),3) }
 let mark=if t.holm!="" and float(t.holm)<=.05 { text(fill:rust,weight:"bold",pv) } else { pv }
 (if t.chi2=="" [—] else [#fixed(float(t.chi2),1)/#t.rank],mark)
}
#let fxtrow(obs,label)=(label,..(30,20,45).map(q=>fxt-cell(obs,q)).flatten())
#{
 set par(leading:1.9pt)
 show table.cell: set text(size:8.6pt)
 table(columns:(1.45fr,1fr,.77fr,1fr,.77fr,1fr,.77fr),align:(left,)+(right,)*6,inset:(x:2.7pt,y:3.65pt),
   [Observable],[30 GeV],[$p_"H"$],[20 GeV],[$p_"H"$],[45 GeV],[$p_"H"$],
   ..fxtrow("w_pt",[$p_T (W^+)$]),..fxtrow("w_y",[$y(W^+)$]),
   ..fxtrow("nj",[$N_j$ at 20 GeV]),..fxtrow("nj30",[$N_j$ at 30 GeV]),..fxtrow("nj50",[$N_j$ at 50 GeV]),
   ..fxtrow("j1_pt",[$p_T (j_1)$]),..fxtrow("j2_pt",[$p_T (j_2)$]),..fxtrow("j3_pt",[$p_T (j_3)$]),
   ..fxtrow("sqrt_d01",[$sqrt(d_(0,1))$]),..fxtrow("sqrt_d12",[$sqrt(d_(1,2))$]),..fxtrow("sqrt_d23",[$sqrt(d_(2,3))$]))
}
#fine[Entries give $chi^2$ / rank and the Holm-adjusted upper-tail probability $p_"H"$, with values at or below 0.05 in rust. A dash means the probability could not be estimated. #fx-cite("tests","All 33 tests and bin counts").]

#headingline[From event counts to a joint uncertainty]
At fixed multiplicity $n$, let $b_i$ be the number of accepted events in bin
$i$ and $d_i$ the positive count minus the negative count there. Using all
$N_n$ inputs and $w_n = J_n slash N_n$, the bin rate and its covariance are
$ y_i = w_n d_i, quad
 V_(i j) = frac(N_n w_n^2 b_i delta_(i j) - y_i y_j, N_n - 1)
 + (frac(delta J_n,J_n))^2 y_i y_j . $
Here $delta_(i j)$ is the Kronecker symbol and $delta J_n$ the integration
error. Each accepted event contributes to one bin or one flow cell.
We sum the covariances of all six independent hard files for the
difference between Δr and $Delta$.

#headingline[Which bins enter?]
Each method must have $(sum abs(w))^2 slash sum w^2 >= 20$ within a finite
bin, with $w$ the accepted event weight. We also require a positive
difference variance and a folded $Delta$ rate above twice its uncertainty.
This support criterion accounts for unequal event magnitudes in the merged
sample. The ratios in §83 instead use the raw bin counts. Flow cells
including $N_j >= 3$ enter only the inclusive closure check.

The components of $z$ are the signed bin differences divided by their standard errors. With their correlation matrix $R$, we use
$chi^2=z^T R^+ z$, keeping eigenvalues above
$max(10^(-10),10^(-9) lambda_"max")$. The Holm family contains all 33
tests, including different showers of the same hard input. Estimated
covariances and bin selection make these diagnostic probabilities.

#pagebreak()
#chapter("84e","FxFx   /   Interpretation",[Where did the negative events go?],
[After the nominal veto Δr has 55 negative events out of 102,984. All 55 come from a combined first-emission record. The two-jet input accounts for 48 of them.])

#let fx-kinds=tabledata("fx_support")
#let fx-keep-class(n,k,sign)={
 let s=fx-kinds.filter(r=>r.method=="rb" and int(r.cut_GeV)==30 and int(r.njets)==n and r.kind==k)
 let counts(rows)=rows.map(r=>int(r.at(sign))).sum(default:0)
 let kept=counts(s.filter(r=>r.outcome=="accepted"))
 let all=counts(s)
 if all==0 [—] else [#nm(kept) / #nm(all)]
}
#{
 set par(leading:2pt)
 show table.cell: set text(size:8.8pt)
 table(columns:(.51fr,1.09fr,1.26fr,1.22fr,1.18fr,1.13fr),align:(left,)+(right,)*5,inset:(x:3pt,y:4pt),
  [Born $n$],[$S_0$ minus],[$W$ minus],[$S_0$ plus],[$W$ plus],[$F$ plus],
  ..(0,1,2).map(n=>(str(n),fx-keep-class(n,"S0","negative"),fx-keep-class(n,"W","negative"),
  fx-keep-class(n,"S0","positive"),fx-keep-class(n,"W","positive"),fx-keep-class(n,"F","positive"))).flatten())
}
#fine[Accepted / written #fx-cite("support","Δr records") at 30 GeV. $S_0$ has no resolved first emission, $W$ combines the two descriptions of that emission and $F$ is the finite excess. No $F$ carried a minus sign. A dash denotes an empty input class.]

At one Born jet the veto removes all 134 negative $S_0$ events and
499 of 502 negative $W$ events. At two jets the corresponding numbers
are 56 of 56 and 1,100 of 1,148. Each accepted two-jet record carries
1.864 pb, compared with 1.026 and 1.003 pb for zero and one jet.
This explains why two jets supply 92.6% of the negative absolute weight.
The small merged fraction depends on the correlation between event
type, sign and acceptance.

#headingline[The comparison changes with the merging scale]
#let fxdiff(q)={
 let r=fx-r.find(x=>x.obs=="inclusive" and int(x.cut)==q)
 let a=fx-inc("rb",q)
 let b=fx-inc("df",q)
 let u=calc.sqrt(float(a.cut_se)*float(a.cut_se)+float(b.cut_se)*float(b.cut_se))
 let d=float(a.cut_move_pb)-float(b.cut_move_pb)
 (str(q),fx-pm(r.delta,r.se,1),if q==30 [—] else {fx-pm(d,u,1)},if q==30 [—] else {fx-num(d/u,2)})
}
#table(columns:(.63fr,1.15fr,1.3fr,.64fr),align:(left,right,right,right),inset:(x:4pt,y:4pt),
 [$Q$ (GeV)],[$D(Q)$ (pb)],[$D(Q)-D(30)$ (pb)],[Pull],
 ..(20,30,45).map(fxdiff).flatten())
#fine[$D(Q)$ is the #fx-cite("ratios","Δr minus folded Δ rate") at scale $Q$. The last columns use the #fx-cite("spectra","paired response") of §82. The pull divides this change by its standard error.]

The two rates are within 1.5 standard errors at each scale. Raising the
scale from 30 to 45 GeV lowers the Δr rate by 860 pb while the folded
Δ rate rises by 205 pb. The same hard records enter both scale choices,
making their opposite responses more visible in the paired comparison.


#headingline[Which distributions move?]
Of the 33 comparisons in §84d, 15 have an adjusted probability below
5%. These include the $W^+$ transverse momentum and all three jet
resolutions at every merging scale. At 30 GeV the $W^+$ rate in the
2–4 GeV transverse momentum interval is higher by $(5.7 plus.minus
1.4)%$ with Δr. At 45 GeV the first resolution $sqrt(d_(0,1))$ shows
a deficit of $(21.0 plus.minus 2.7)%$ between 40 and 45 GeV. Both
examples are local. Nearby bins, different observables and different
scales can share events.

#headingline[Precision and computing cost]
At 30 GeV, moving from folded Δ to Δr raises the effective inclusive
count from 74,787 to 100,578 for the same 166,000 hard inputs. MINT
worker time per effective event rises from 0.74 to 4.91 seconds in
these runs. Shower, detector and reconstruction costs are outside
this accounting. The effective count and its gain depend on the bin.

#pagebreak()
#chapter("84f","FxFx   /   Correlated checks",[Which hard input drives the scale response?],
[Each hard sample has three shower outcomes. Their intersections let us identify the contributions to the scale response and account for the common 30 GeV reference.])

#let scale-table=tabledata("fx_response")
#let paired-sum=scale-table.find(r=>r.njets=="all")
For each multiplicity $n$ define $D_n (Q)$ as in §84e, restricted to
that hard input. Let $X_n (q)=D_n (q)-D_n (30)$ with all scales in GeV.
With $V_(q,r)^n$ the sum of the two independent method covariances in
§82, the covariance of these changes is
$ C_(q,r)^n = V_(q,r)^n - V_(q,30)^n - V_(30,r)^n + V_(30,30)^n,
 quad q,r in {20,45} . $
#table(columns:(.56fr,1.32fr,1.32fr,.66fr),align:(left,right,right,right),inset:(x:4pt,y:4.8pt),
 [Born $n$],[$X_n (20)$ (pb)],[$X_n (45)$ (pb)],[Corr.],
 ..scale-table.map(r=>(if r.njets=="all" [Sum] else {r.njets},
 fx-pm(r.delta20_pb,r.se20_pb,1),fx-pm(r.delta45_pb,r.se45_pb,1),fx-num(r.correlation,3))).flatten())
#fine[The #fx-cite("response","paired contrasts") combine event statistics and the errors on the absolute integrals. The correlation is between the two columns of changes.]

At 45 GeV the zero-jet term accounts for nearly the entire change.
At 20 GeV it has the opposite sign to the other two contributions.
Writing $X=sum_n X_n$ and $C=sum_n C^n$, the joint diagnostic gives
$ X^T C^(-1) X = #fx-num(paired-sum.chi2,2) quad "for two degrees of freedom",
 quad p = #fx-num(paired-sum.p,6) . $
The two coordinates of $X$ are ordered by increasing scale. The
probability is the upper tail of a chi-square distribution with two
degrees of freedom. Different shower seeds enter the comparison.
The decomposition locates the shift without identifying its cause.

#headingline[How sensitive are the spectra to the generation bound?]
#let fx-clip=tabledata("fx_clipping")
#let fx-clrow(k,label)={
 let u=fx-clip.filter(r=>r.policy==k)
 let keep=u.filter(r=>int(r.raw_flag)==1 and int(r.changed_flag)==1).len()
 let extra=u.filter(r=>int(r.raw_flag)==0 and int(r.changed_flag)==1).len()
 let peak=calc.max(..u.map(r=>float(r.max_move_over_raw_error)))
 (label,str(keep),str(extra),fx-num(peak,3))
}
The nominal tests flag 15 spectra. For each variation keep the same
410 bins across the 33 tests. Recompute the rates, their covariance
and the Holm correction on the same events. In the last column we
divide each change of the Δr minus Δ difference by its original
standard error and take the largest absolute value.
#table(columns:(1.45fr,.64fr,.56fr,.92fr),align:(left,right,right,right),inset:(x:4pt,y:4.5pt),
 [Variation],[Retained],[New],[Max. shift / SE],
 ..fx-clrow("f8",[Bound factor 8]),
 ..fx-clrow("uncapped",[Full excess by channel]),
 ..fx-clrow("global",[Full excess by file]))
#fine[The #fx-cite("clipping","99 checks") use the bound changes of §81c. Retained and new refer to the flags at 5% with each variation of the nominal test family.]

This post hoc check cannot test unobserved configurations.
The factors $u_i$ of §81c are normalised to unit mean within the
unsplit channel for the first two rows and within the whole hard file
for the last. All means include vetoed records. Even when a flag persists, a tail bin may depend
heavily on a single large weight.
