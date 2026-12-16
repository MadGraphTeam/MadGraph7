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
#let updated = datetime(year: 2026, month: 12, day: 16, hour: 22, minute: 51, second: 0)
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

#heading(level: 1)[MC\@NLO–Δr   #text(fill: teal)[∕]   Negative weights] <start>
#v(2pt)
#text(font: sans, size: 10.4pt, fill: muted)[Unweighted events before showering  ·  $p p$ at 13 TeV  ·  Independent samples]
#v(5pt)
#let front = tabledata("benchmarks")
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
  (lines(pct(share), nfmt(nn)), lines(p, nfmt(neg) + " neg.", bold: true),
   text(size: 8.6pt, fill: muted, pct(100 * neg / all)))
}
#let frontblock(key, title, subtitle) = {
  let rs = front.filter(x => x.process == key)
  let rate(m) = {
    let r = rs.find(x => x.method == m)
    if r == none { return "" }
    r.all_vs_equally_folded_Delta_pp
  }
  let out = (table.cell(colspan: 9, align:left, inset:(x: 4.6pt, y: 4.9pt), fill: rgb("#dcebed"),
    [#text(size:9.45pt, weight:"bold", fill:navy)[#title] #h(3pt) #text(size:8.05pt, fill:muted)[·  #subtitle] #h(1fr) #text(size:8.2pt, fill:ink)[Δr − Δ (pp)   #h(3pt) unfolded #step(rate("DeltaR")) #h(4pt) folded #step(rate("DeltaR_fold"))]]),)
  for (i,method) in ("MC@NLO","Delta","Delta_fold","DeltaR","DeltaR_fold").enumerate() {
    let lab = ("MC@NLO","MC@NLO–Δ","Δ + folding","MC@NLO–Δr","Δr + folding").at(i)
    let r = rs.find(r => r.method == method)
    let col = lines(lab, if i == 2 or i == 4 { "2 × 2 × 1" } else { "1 × 1 × 1" }, bold: i >= 3)
    if i==3 { out += (table.hline(stroke: .6pt + rgb("#aac4c9")),) }
    if r == none {
      out += (col,table.cell(colspan: 8, align: center)[#fine[Awaiting a checked sample]])
    } else {
      let change = r.all_change_pp
      let label = ("","vs MC@NLO","vs Δ","vs Δ","vs Δr").at(i)
      let diff = if i == 0 { [—] } else {
        [#step(change) \ #text(size:7.2pt, fill:muted, label)]
      }
      out += (col,) + classcols(r, "H") + classcols(r, "S") + (
        lines(pct(r.all_rate_pct), nm(r.all_neg) + " / " + nm(r.all_events), bold:true), diff)
    }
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
   hd("Method","Folding"),hd("H share","H count"),hd("Neg. H","% of H"),hd("H− / N","% of all"),
   hd("S share","S count"),hd("Neg. S","% of S"),hd("S− / N","% of all"),hd("All negative","Count / N"),hd("Change","pp"),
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
  *Reading the rates.* H−/$N$ and S−/$N$ add to the total before rounding. In folded Δr for Drell–Yan + jet,
  37 of 122 S events are negative (30.3%), just 0.123% of $N$. A dash means no events or no comparison.
  Each change uses the named baseline. The bands compare Δr and Δ at equal folding in $(xi,y,phi)$.
  #v(3pt)
  *Raw counts.* #link(<integrals>)[Correcting for unweighting bounds] raises folded jet rates from 14.79% to 14.94% (Δ) and
  5.18% to 5.44% (Δr). All rows sum FKS sectors and loop helicities with Born spreading off.
  Zero of 100,000 gives a 95% upper limit of 0.003%. #link(<recoil>)[Shower discrepancies remain open.]
]
#v(3pt)
#fine[#link(data+"first_benchmarks.csv")[All counts and changes]   ·   #link(tests+"benchmark_signs.py")[Event audit]   ·   #link(<identity>)[Local cancellation]   ·   #link(<signs>)[$W$ and $F$ counts]   ·   #link(<integrals>)[Absolute integrals]]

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

#headingline[What is gained at the same folding?]
#let bench(key, method) = front.find(r => r.process == key and r.method == method)
#let gain(key, folded) = {
  let delta = bench(key, if folded {"Delta_fold"} else {"Delta"})
  let local = bench(key, if folded {"DeltaR_fold"} else {"DeltaR"})
  let f = row => float(row.all_rate_pct) / 100
  if delta == none or local == none {return [—]}
  pct(100*(1-((1-2*f(delta))/(1-2*f(local))) * ((1-2*f(delta))/(1-2*f(local)))), places:1)
}
#let groups = (("dy","Drell–Yan"),("higgs","Higgs"),("top","Top pair"),("jet","Drell–Yan + jet"))
#table(columns:(1.4fr,1fr,1.1fr,1.15fr,1.15fr), align:(left,right,right,right,right),
 [Cost of signs], [Δ unfolded], [Δr unfolded], [Saved unfolded], [Saved folded],
 ..groups.map(p => {
   let a = bench(p.first(), "Delta")
   let b = bench(p.first(), "DeltaR")
   (p.last(),if a==none {"—"} else {pct(a.all_rate_pct)}, if b==none {"—"} else {pct(b.all_rate_pct)},
     gain(p.first(),false), gain(p.first(),true))
 }).flatten())
#fine[The first two rates count all negative records. For equal absolute event weights,
the sign penalty is $1/(1-2f_-)^2$. The last columns estimate the fraction of events
saved relative to Δ at the same folding for an inclusive count. The estimate excludes
generation cost. Gains for individual analysis bins can differ.]

#panel(warn: true)[*Physics status.* Negative weights fall, but the first
recoil bin changes by −32% in Drell–Yan, −24% in Higgs production and
+16% in top production for the folded benchmark. The origin of these shifts
and the accuracy of the shower handoff require separate tests.]

#v(3pt)
#grid(columns: (1fr,1fr), gutter: 6pt,
 refbody("01–03", <identity>, [Derivation and QCD measure]),
 refbody("04–05", <sample>, [Sampling and shower interface]),
 refbody("06–07", <signs>, [Contributions and sign checks]),
 refbody("08", <recoil>, [Absolute showered spectra]))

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
#chapter("08", "Absolute signed predictions", [Recoil after the shower],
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
#chapter("09", "Perturbative tests", [Testing the order of the change],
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
For Drell–Yan with $alpha_s=0.118 lambda$ and fixed PDF grids,
fit the absolute cross section above a recoil cut divided by $lambda$.
The four independent folded samples use $lambda=1/4,1/8,1/16,1/32$.
The fitted intercept is compared to the tree-level real cross section
at $lambda=1$. Each entry is in pb.

#table(columns:(.9fr,1.22fr,1.16fr,1.14fr,1.12fr), align:(left,right,right,right,right),
 [Cut], [Real only], [LHE linear], [LHE quadratic], [Shower linear],
 [30 GeV], [238.72 ± 0.05], [241.9 ± 4.4], [235.7 ± 8.5], [243.7 ± 4.4],
 [50 GeV], [106.51 ± 0.02], [107.1 ± 2.9], [103.0 ± 5.7], [107.1 ± 2.9])
#fine[The two fits use the same samples. Showering uses the same events as the
LHE test. The quoted statistical errors therefore share fluctuations.
#link(tests+"real_control/RESULTS.md")[Tree-level setup]   ·   #link(data+"first_weak_limits.csv")[All cuts and fits]   ·   #link(tests+"weak_limit.py")[Fit code]]

#panel(warn:true)[*Logarithmic accuracy remains conditional.* A common
Sudakov exponentiates the chosen rate. The rate must also have the
correct singular coefficients. In particular, the bound $d$, the
$M_i/R_i$ limit, running and PDF evolution, and the ordering at the shower
handoff require scrutiny. A fixed-cut expansion alone cannot establish
leading-logarithmic accuracy.]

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

#fine[#link(tests+"pointwise/README.md")[Audit and normalization]   ·   #link(tests+"pointwise/pointwise.py")[Independent replay]   ·   #link(tests+"pointwise/test_pointwise.py")[Numerical checks]]

#pagebreak()
#chapter("11", "Reproduction", [Run the local construction],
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
