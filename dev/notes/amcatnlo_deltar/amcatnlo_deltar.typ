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
#let updated = datetime(year: 2026, month: 12, day: 17, hour: 0, minute: 0, second: 0)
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
#grid(columns: (1fr,1fr), gutter: 6pt,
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
 refbody("53–55", <inputmoves>, [Sensitivity to the shower inputs]))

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
$ L(t)= (alpha_s^"PS"(sqrt(t^2+p_(T 0)^2)))/(alpha_s^"hard"(mu_(R,R))) thin L_"PDF"^"PS"(t) . $
Both ends of each PDF ratio in #link(<transport>)[§48] use set 13.
This choice keeps the hard luminosities, the native subtraction and the
fixed-scale hard difference. Final-state radiation uses $alpha_s^"PS"(t)$
and no PDF factor. The shower runs at one loop with $alpha_s(m_Z)=0.118$.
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
On the right each event uses $max(t,q_0(B))$. The grey strip lies below
1 GeV, where MG stops evolving. Errors use the paired difference per Born
state. Pythia supplies 120 showers per state for set 13 and 48 for set 15.]

#headingline[Separate the high-scale ratio from its evolution]
Write $r_P(t)=f_a^P(x_R,t) \/ f_b^P(x_B,t)$ and use the corresponding
real and Born factorization scales in $r_P(mu_F)$. Denote the hard set
by $H$ and the shower set by $P$. Apart from the spectator factor,
the two prescriptions for the relative luminosity are
$ underbrace(r_H(mu_F) (r_P(t))/(r_P(mu_F)), "evolution only")
   quad "and" quad underbrace(r_P(t), "full ratio") . $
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
