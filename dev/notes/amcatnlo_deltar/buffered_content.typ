#let d = json("data/buffered_benchmark.json")
#let ink = rgb("#152f45")
#let teal = rgb("#006e63")
#let light = rgb("#e9f4f0")
#let dim = rgb("#4a6375")
#let rule = rgb("#cfdee4")
#let warm = rgb("#fff1e4")
#let orange = rgb("#8f461c")
#let small(body) = text(font:"Noto Sans",size:10pt,fill:dim,body)
#let lead(body) = text(font:"Noto Sans",size:12.3pt,fill:dim,body)
#let label(body) = text(font:"Noto Sans",weight:"bold",size:9pt,fill:teal,tracking:.6pt,body)
#let boxnote(body, warn:false) = block(width:100%, inset:(x:10pt,y:8pt), fill:if warn {warm} else {light},
  stroke:(left:2pt + if warn {orange} else {teal}), body)
#let sub(body) = block(above:16pt,below:8pt,text(font:"Noto Sans",weight:"bold",size:12.5pt,fill:teal,body))
#let tab(headers,rows,cols) = table(columns:cols,
  align:(x,y)=>if x==0 {left} else {right},
  ..headers,..rows.flatten())
#let sect(n,title) = {
  label([#n  /  CURRENT BENCHMARK])
  heading(level:1,numbering:none,title)
}
#let ctrl(n,title) = {
  label([#(int(n)+16)  /  IMPLEMENTATION AND CONTROLS])
  heading(level:1,numbering:none,title)
}
#set page(paper:"a4",margin:(top:20mm,bottom:19mm,x:18.5mm),
  header:[#link(<buffered>)[#label[MADGRAPH7]] #h(9pt) #small[NLO at 13 TeV] #h(1fr) #small[MC\@NLO–Δr and Δρ]
    #v(3pt)#line(length:100%,stroke:.6pt+rule)],
  footer:[#line(length:100%,stroke:.6pt+rule)#v(3pt)
    #small[Snapshot #d.revision  ·  #d.updated] #h(1fr) #small[#context counter(page).display("1")]])
#set text(font:"Libertinus Serif",size:13.1pt,fill:ink,lang:"en")
#set par(leading:.67em,spacing:.94em,justify:false)
#show heading.where(level:1): h => block(above:8pt,below:12pt,text(font:"Noto Sans",size:22pt,weight:"bold",fill:ink,h.body))
#show raw: set text(font:"DejaVu Sans Mono",size:.81em,fill:dim)
#show link: set text(fill:teal)
#set table(inset:(x:4pt,y:5.8pt),stroke:none,fill:(_,y)=>if y==0 {ink} else if calc.even(y) {rgb("#eff5f7")})
#show table.cell: set text(font:"Noto Sans",size:9.7pt)
#show table.cell.where(y:0):set text(fill:white,weight:"bold")

#let c = d.current
#let gap(body) = text(fill:orange,style:"italic",body)
#let show-cell(x) = if type(x) == str {if x in ("pending","withdrawn") {gap(x)} else {x}} else if x.kind in ("pending","withdrawn") {gap(x.kind)} else if x.kind == "shared" {text(fill:dim,"= Δr best")} else {x.text}
#let dense(headers,rows,cols,size:8pt) = {
  show table.cell: set text(size:size)
  table(columns:cols,inset:(x:3pt,y:5pt),align:(x,y)=>if x==0 {left} else {right},
    ..headers,..rows.flatten().map(x=>if type(x)==content {x} else {show-cell(x)}))
}
#let named(r) = [#r.label#if r.group=="frozen" [ †]]
#let signed-rates(rows) = dense(("Process","Unit","Fixed order","MC@NLO","Δ","Δ folded"),
    rows.map(r=>([#r.label],r.unit,r.fo,..r.rate.slice(0,3))),(.8fr,.42fr,1.25fr,1.25fr,1.25fr,1.25fr),size:8.6pt)
#let ratio-rates(rows) = dense(("Process","Unit","Δr","Δr folded","Δr best","Δρ"),
    rows.map(r=>([#r.label],r.unit,..r.rate.slice(3))),(.8fr,.42fr,1.25fr,1.25fr,1.25fr,1.25fr),size:8.6pt)
#let of(group) = c.rows.filter(r=>r.group==group)
#let methods = ("MC@NLO","Δ","Δ fold","Δr","Δr fold","Δr best","Δρ")

#label[01  /  CURRENT BENCHMARK]
= NLO matching benchmark at 13 TeV <buffered>
#lead[Release #c.seal.tag compares seven matched predictions with fixed-order NLO QCD for 22 processes. FxFx-merged W⁺ and tt̄ samples are reported separately.]

#if c.seal.state != "approved" [
  #boxnote(warn:true)[*Unsigned candidate.* The digests of this release were checked against pins supplied by hand. It carries no recorded approval.]
]
// The tables of a new release have no "withdrawn" entry.
#if "withdrawn" in d [
  #boxnote(warn:true)[*All Δr best and Δρ numbers are withdrawn.* #d.withdrawn]
]
#boxnote(warn:c.pending>0)[*#c.matched of #c.expected distinct matched samples and #c.fixed_order of 22 fixed-order predictions are available.* #if c.pending>0 [Pending for dijets: #c.dijet.pending.join(", "). Gaps are marked in every table.] The matched samples hold #c.events events.]

#dense(("Process","Events","Jet pₜ [GeV]","FO",..methods),
  c.rows.map(r=>(named(r),r.events,r.selection,"yes",..r.rate.map(x=>if x.kind=="yes" {"yes"} else {x}))),
  (.98fr,1fr,1.12fr,.4fr,.85fr,.5fr,.68fr,.62fr,.76fr,.95fr,.95fr),size:7.7pt)
#small[Events per method. Without a required light Born jet, Δρ is the same sample as Δr best and counts once. † The W⁺W⁻bb̄ results are frozen and have #link(<now-frozen>)[their own page].]

#small[#link(<now-inputs>)[Inputs]  ·  #link(<now-rates-inclusive>)[Rates]  ·  #link(<now-signs>)[Signs]  ·  #link(<now-cost>)[CPU]  ·  #link(<now-dijets>)[Dijets]  ·  #link(<now-fo-current>)[Fixed order]  ·  #link(<merged-proof>)[W⁺ FxFx]  ·  #link(<now-merged-top>)[tt̄ FxFx]  ·  #link(<now-limits>)[Limits]  ·  #link(<record-measure>)[Implementation]]

#pagebreak()
#sect("02",[Selections and inputs]) <now-inputs>
#lead[Every rate below is a signed cross section within the listed selection.]

#tab(("Set","Generation [GeV]","Selection after the shower"),
  (("No required light jet","none","Inclusive"),
   ("W⁺j, Zj, Hj, tt̄j, W⁺W⁻j, ZZj","5, Δρ 5 → 10","j₁ ≥ 20 GeV"),
   ("Zjj, W⁺jj, Hjj","5, Δρ 5 → 10","j₂ ≥ 20 GeV"),
   ("Dijets","40, Δρ 40 → 50","j₁ > 100 and j₂ > 75 GeV"),
   ("W⁺ and tt̄ FxFx","10, Δρ 5 → 10","Inclusive after the merging veto")),(1.6fr,1fr,1.5fr))
#small[Analysis jets use inclusive $k_T$ with R = 0.7 and no rapidity cut. The dijet cuts are strict. A pair “a → b” gives the internal cut and the outer cut on the combined hard record.]

#sub[Two shower input models]
The 21 unmerged processes other than dijets use NNPDF2.3 NLO with five flavours, or NNPDF4.0 NLO with four flavours, in the matrix elements. Their first emission and shower use separate PDF inputs. The dijet and FxFx samples use the PDF of the hard process in the shower as well.

#boxnote(warn:true)[*Differences between the two sets mix the matching prescription with the shower inputs.* A replacement of the 21 processes with common inputs is outside this release and none of its partial results enter here.]

#sub[Size of the input effect in a paired test]
#tab(("Process","MC@NLO [%]","Δ folded [%]","Δr best [%]"),c.recoil,(1fr,1fr,1fr,1fr))
#small[Relative change of the boson rate for $p_T < 2$ GeV when the same hard events are showered with the PDF of the hard process, a 2 GeV minimum PDF scale and higher trial rates. An explicit first emission stays unchanged. This control is separate from the predictions.]

#pagebreak()
#sect("03",[Signed rates without a required jet]) <now-rates-inclusive>
#lead[Each entry is $J (N_+ - N_-)\/N$ with one statistical standard error.]
#signed-rates(of("inclusive"))
#v(4pt)
#ratio-rates(of("inclusive"))
#small[$J$ is the integrated absolute weight and $N$ the number of written events. Errors combine event counting with the uncertainty of $J$. They exclude scale and PDF variations. Δρ is identical to Δr best here and adds no independent evidence.]

#pagebreak()
#sect("04",[Signed rates with a 20 GeV jet]) <now-rates-jets>
#lead[The leading jet, or the second jet for two Born jets, has $p_T >= 20$ GeV.]
#signed-rates(of("jet"))
#v(4pt)
#ratio-rates(of("jet"))
#small[Δρ is a separate sample for these processes. All methods share the selection of the fixed-order column.]

#boxnote[The matched rate can differ from fixed order through migration across the 20 GeV threshold during the shower. The #link(<wpj-case>)[W⁺j pages] follow this migration event by event.]

#pagebreak()
#sect("05",[Negative event fractions]) <now-signs>
#lead[Negative events divided by all events in the written file, in percent.]
#let current-rows = c.rows.filter(r=>r.group!="frozen")
#let sign-head = ("Process",..methods)
#let sign-cols = (.9fr,.95fr,.75fr,.85fr,.75fr,.85fr,.95fr,.95fr)
#dense(sign-head,current-rows.map(r=>([#r.label],..r.file)),sign-cols,size:7.7pt)
#pagebreak()
#sect("06",[Negative fractions after the selection])
#lead[The same count fraction among events that pass the jet selection, in percent.]
#dense(sign-head,current-rows.filter(r=>r.group!="inclusive").map(r=>([#r.label],..r.selected)),sign-cols,size:7.9pt)
#small[For the inclusive processes this equals the fraction of the written file. The per-process pages give exact 68.3% binomial intervals for the jet processes.]

#sub[Effect on precision]
At fixed count a negative fraction $f$ dilutes the signed yield by $1-2f$. The effective count is $(N_+ - N_-)^2\/(N_+ + N_-)$. A small $f$ says nothing about the cost of producing the events.

#pagebreak()
#sect("07",[CPU per method]) <now-cost>
#lead[Core-hours for grids, integration, generation and shower.]
#dense(sign-head,c.rows.map(r=>(named(r),..r.cpu)),sign-cols,size:7.7pt)
#small[† Frozen reference. The totals depend on the requested number of events and the integration accuracy.]
#pagebreak()
#sect("08",[CPU per effective selected event])
#lead[Core-seconds divided by the effective count after the selection.]
#dense(sign-head,c.rows.map(r=>(named(r),..r.cost)),sign-cols,size:7.7pt)
#small[† Frozen reference. Compare methods within a row. This measure covers the selected total rate only and an individual bin can behave differently.]

#pagebreak()
#sect("09",[Dijets at 100 and 75 GeV]) <now-dijets>
#lead[Two inclusive $k_T$ jets with $p_(T 1) > 100$ GeV and $p_(T 2) > 75$ GeV, five massless flavours.]
#if c.dijet.pending.len()>0 [#boxnote(warn:true)[*#c.dijet.ready of 7 methods available.* Pending: #c.dijet.pending.join(", ").]]
#dense(("Method","Cut [GeV]","Rate [μb]","Neg. / selected","Neg. [%] with 68.3% interval","H [%]"),c.dijet.rates,(.95fr,.85fr,1.15fr,1.15fr,1.9fr,.6fr),size:8.6pt)
#small[Each available method has #c.dijet.events events. H is the share of hard events in the written file.]

#sub[Rate by second-jet interval]
#dense(("[μb]","75 < pₜ₂ ≤ 100","pₜ₂ > 100","pₜ₂ > 75"),c.dijet.windows,(1fr,1.2fr,1.2fr,1.2fr),size:8.6pt)
#small[All columns also require $p_(T 1) > 100$ GeV. The third column is the sum of the first two.]

#boxnote(warn:true)[*The fixed-order split at 100 GeV is sensitive to soft radiation.* The two Born jets have equal $p_T$, so the lower interval starts at real emission. The scale range above 100 GeV reaches negative values. The Born term alone gives #c.dijet.born μb in the full selection.]

#small[Generation check with folded Δ: #c.dijet.control.at(0) μb at 40 GeV and #c.dijet.control.at(1) μb at 30 GeV. Fixed order: #c.dijet.fo_control.at(0) and #c.dijet.fo_control.at(1) μb.]

#pagebreak()
#sect("10",[W⁺W⁻bb̄ reference, frozen]) <now-frozen>
#lead[These results predate the current release. They are kept unchanged and take no part in its comparisons.]
#let ww = of("frozen").first()
#dense(("Prediction","Rate [pb]","File − [%]","CPU [h]","s / effective"),
  (([Fixed order],ww.fo,"—",ww.fo_cpu,"—"),
   ..c.method_names.enumerate().map(((i,n))=>(n,ww.rate.at(i),ww.file.at(i),ww.cpu.at(i),ww.cost.at(i)))),(1fr,1.2fr,1fr,1fr,1fr),size:9.4pt)
#small[Four flavours with massive bottom quarks in the complex-mass scheme, #ww.events events per method. The fixed-order scale range is #ww.scale pb.]
#boxnote(warn:true)[*Fixed order is dominated by a rare point.* #for r in d.fo_dominant [A single integration point contributes at least #r.lower pb in absolute value and #r.share% of the sum of squares.] The quoted error, and differences measured in its units, are sensitive to it.]

#pagebreak()
#sect("11",[Fixed-order reference]) <now-fo-current>
#lead[Fixed-order NLO QCD in the same fiducial regions.]
#dense(("Process","Unit","Rate","Scale range","CPU [h]"),c.rows.map(r=>(named(r),r.unit,r.fo,r.scale,r.fo_cpu)),(1fr,.5fr,1.5fr,1.6fr,.8fr),size:8.2pt)
#small[Statistical errors. The range spans seven choices of $mu_R$ and $mu_F$ and has no confidence level. The matched rates carry no such range.]
#pagebreak()
#sect("12",[Fixed-order caveats])
#lead[Conditions attached to individual reference predictions.]
#for (who,what) in d.fo_notes [
  #block(below:9pt)[#text(font:"Noto Sans",size:9.6pt)[*#who.* #what]]
]
#small[A jet beyond the Born multiplicity has LO accuracy at most. Bins bordering a Born-level constraint can be negative.]

#let merged-pages(n,anchor,name,m,intro,unit,note) = [
  #pagebreak()
  #sect(n,[#name with FxFx merging])
  #anchor
  #lead(intro)
  #if m.pending.len()>0 [#boxnote(warn:true)[*Pending: #m.pending.join(", ").*]]
  #dense(("Method","Q [GeV]","Rate ["+unit+"]","Weight − [%]","Count − [%]","H [%]","Effective"),m.rows,(.95fr,.65fr,1.15fr,1.15fr,1.2fr,.65fr,.8fr),size:8.5pt)
  #small[$Q$ is the merging scale. “Weight −” divides the accepted negative absolute weight by the accepted absolute weight. “Count −” divides accepted negative showers by all accepted showers. They differ because each multiplicity has its own weight per event. H is the count share of hard events.]
  #small(note)
  #pagebreak()
  #sect(n,[#name — contributions and contrasts])
  #lead[All tables on this page use Q = 30 GeV.]
  #sub[Signed rate by hard multiplicity [#unit]]
  #dense(("Method",..m.labels),m.parts,(1fr,..m.labels.map(x=>1.2fr)),size:8.8pt)
  #sub[Difference and ratio of total rates]
  #dense(("Comparison","Difference ["+unit+"]","Ratio","0-jet sample"),m.contrasts,(1.35fr,1.15fr,1.2fr,.9fr),size:8.8pt)
  #small[Δρ and Δr best share the zero-jet events. That part cancels in the difference and enters the ratio only through $1-R$. Ratio errors are first-order propagation. No correction for multiple comparisons is applied.]
  #sub[CPU [core-hours]]
  #dense(("Method","Grids","Integration","Generation","Shower","Total"),m.cpu,(1fr,.8fr,1fr,1fr,.8fr,.8fr),size:8.8pt)
  #small[Hard-event stages and the showers at this scale. Δρ and Δr best each include the shared zero-jet cost.]
  #sub[Hard events]
  #dense(("Method",..m.labels),m.events,(1fr,..m.labels.map(x=>1.2fr)),size:8.8pt)
]
#merged-pages("13",[#metadata("w") <merged-proof>],[W⁺ + jets],c.w,[Samples with zero, one and two Born jets, combined after the shower veto.],"nb",
  [The veto treats every light jet alike, including those labelled as weak in the hard event. Each hard event is showered four times. Errors treat the four showers of one event as correlated.])
#merged-pages("14",[#metadata("tt") <now-merged-top>],[tt̄ + jets],c.top,[Samples with zero and one Born jet, combined after the shower veto. The tops are stable.],"pb",
  [Light partons radiated by the tops enter the jet veto. Each hard event is showered four times.])

#pagebreak()
#sect("15",[Jet resolutions after merging]) <now-resolutions>
#lead[$sqrt(d_(01))$ and $sqrt(d_(12))$ at Q = 30 GeV, exclusive $k_T$ with R = 1 on final light partons.]
#image("buffered_spectra.svg",width:100%)
#small[Bins have equal width on the page and densities use the physical width. Bars give one statistical error, including the common normalization. The band is the error of folded Δ. Ratios are omitted where folded Δ is within three errors of zero. Open arrows mark ratios outside the panel. Events without the transition are absent.]

#pagebreak()
#sect("16",[Uncertainties and limits]) <now-limits>
#lead[What the quoted errors include, and what remains open.]
#sub[Uncertainties]
- Rate errors are statistical. They combine event counting with the error of the integrated absolute weight.
- Ratios and sign fractions are nonlinear in the signed sums. Their errors are first-order estimates and fail when a denominator is compatible with zero.
- The three merging scales reuse the same hard events. Their results are correlated.
- Scale and PDF variations are absent for the matched and merged samples.
#sub[Open points]
- #if c.dijet.pending.len()>0 [Dijet results for #c.dijet.pending.join(", ") are pending. ]The available matched dijet rates carry relative errors of #c.dijet.relative%.
- About half of the written dijet events are negative, because the signed integral at the 40 GeV generation cut nearly cancels.#if c.dijet.seed.len()>0 [ An independent folded Δ seed gives #c.dijet.seed.at(1)% against #c.dijet.seed.at(0)% in the nominal sample.]
#if "withdrawn" in d [- Δr best and Δρ have no numbers until their replacement.] else if c.top.pending.len()>0 [- tt̄ FxFx results for #c.top.pending.join(", ") are pending.] else [- For tt̄ FxFx, Δρ minus Δr best is #c.top.contrasts.last().at(1) pb at Q = 30 GeV. The difference sits in the one-jet sample. A single integration channel dominates its Δρ grid variance, and an independent check of this normalization is outstanding.]
- The 21 unmerged processes other than dijets use separate shower inputs. See #link(<now-inputs>)[the input table].
- Fixed-order rare points and omitted channels are listed under #link(<now-fo-current>)[the reference predictions].

#pagebreak()
#label[17  /  IMPLEMENTATION AND CONTROLS]
#heading(level:1,numbering:none,[Scope of the following pages]) <now-scope>
#lead[The remaining pages document the threshold implementation, the fixed-order corrections and the control samples behind the 21 unmerged processes.]
#boxnote[They start from the same samples as the tables above. They do not cover dijets or the merged samples.]
#boxnote(warn:true)[*Historical study.* In the full implementation note, everything after this report describes the earlier study of 19 December 2026 and before. Its cuts, sample sizes and rates are superseded as predictions and are kept as a record of the method. Runs with the explicit history sum use its earlier law, which has been removed.]
#small[Release #d.revision, #c.seal.state. File list #raw(c.seal.files.slice(0,16)), proof #raw(c.seal.proof.slice(0,16)), fixed-order manifest #raw(d.manifest.slice(0,16)) (SHA-256 prefixes). The full digests are in the companion JSON.]

#pagebreak()
#ctrl("02",[Where the two cuts act]) <record-measure>
#lead[For one or two light Born jets, require the first or second inclusive $k_T$ jet at $p_T >= 20$ GeV, with radius 0.7 and no rapidity cut.]

Apply this condition to the entire event before measuring recoil, masses or angles. Retain the observable’s own jet definitions inside that region. Two anti-$k_T$ jets of radius 0.4 separated by 0.5 at equal rapidity can merge into one $k_T$ jet of radius 0.7. Lowering a transverse threshold alone cannot fix that difference in angular support.

#sub[Generation and analysis are distinct]
#tab(("Sample","Inside matching","After combination","Analysis"),
  (("Original six methods","g = 5","All records","T = 20"),
   ("Δρ, sample 4","c = 5","Pass h = 10","T = 20"),
   ("Complement, sample 5","c = 5","Fail h = 10","T = 20")),
  (1.28fr,1fr,1.18fr,.65fr))
#small[Candidate thresholds in GeV. “Original six methods” means the newly integrated versions of MC\@NLO, Δ, folded Δ, Δr, folded Δr and Δr best.]

#sub[A signed measurement on completed records]
At fixed underlying Born phase space write $N_c$ for the folded sum and $a_(c i)$ for a combined emitted weight of class W or F. The empty weight is $S_(0c)=N_c-sum_i a_(c i)$. With hard pass indicators $h_B,h_(R i)$ and conditional shower responses $A_0,A_i$, sample 4 gives

$ sigma_4[A] = integral dif Phi_B thin bb(E) [ h_B N_c A_0 + sum_i a_(c i) (h_(R i) A_i - h_B A_0) ]. $

The hard measurement precedes unweighting and mass reassignment. A failing real record stays on its own kinematics. Substitute $1-h$ for $h$ to obtain sample 5. Their sum reproduces the inclusive measure at $c$ before clipping. For independent files, compare the sum with sample 0 using each file’s own normalization.

#boxnote[*Finite resolution.* With common expansion inputs, resolved W and F contributions reproduce the real term on nested support. An unresolved emission can instead land on the projected record. If real and projected cuts differ, this boundary term can enter already at first order. Check it separately from migration during the shower.]

#small[The partition uses the existing Δr best emission law. It implements a second measurement on combined records. It does not replace the competing radiation kernel.]

#pagebreak()
#ctrl("03",[Fixed-order measurement rules]) <fo-rule>
#lead[MadGraph7 integrates the NLO QCD coefficient in its fixed-order driver. Matching and showering are off. A signed sum over hard matched events would answer a different question.]

#sub[Phase space and subtraction]
For each contributing configuration $Phi$, the technical test $C$ must satisfy $C(Phi) A(Phi)=A(Phi)$. Apply this reasoning to real, Born and projected counterevents separately. A selected real configuration can have a failing Born projection. A common prefilter demanding both would remove physical support.

At fixed geometry, clustering precedes the jet threshold. The selected jet at 20 GeV also passes a 5 or 4 GeV generation cut. Check the phase-space lower bounds as well as the jet routine. With initial-state radiation the mapped Born system can lie below a real-state mass bound. The emission can supply the missing partonic energy.

#sub[Common inputs, pointwise cancellation]
Use the same masses, resonances and flavour scheme as the matched process. The five-flavour runs use internal NNPDF2.3 NLO with QED. Four-flavour runs use NNPDF4.0 NLO, set 334700. The central scales are half the sum of final transverse masses on the relevant real or projected configuration, with a 2 GeV floor. The Higgs calculation uses gluon fusion in the heavy-top effective theory.

Group Born, virtual, real, integrated and local subtraction terms by integration point before accumulating signed moments and bin covariances. Compare independent integrations. Normalize each scale variation by its own area for shape studies. The seven choices vary $mu_R$ and $mu_F$ by factors ½, 1 and 2, omitting the two opposite extremes. Their envelope carries no statistical confidence level.

#sub[Accuracy depends on the observable]
#tab(("W⁺j example","Perturbative interpretation"),
 (("First resolved jet","NLO where supported. Inspect the fiducial boundary."),
  ("Second resolved jet","Real emission only, hence LO."),
  ("Third resolved jet","Outside the NLO multiplicity."),
  ("Hard-record signs","No fixed-order event fraction exists.")),
  (1fr,2.16fr))

#boxnote(warn:true)[These rules describe the intended calculation. Use only the approved estimates on the #link(<fo-evidence>)[fixed-order evidence page]. Near a fiducial boundary a signed coefficient can be negative even when the calculation is valid.]

#pagebreak()
#ctrl("04",[W⁺j at the common jet threshold]) <wpj-case>
#lead[These four matched samples use a 5 GeV internal generation cut. Δρ also selects the combined hard records at 10 GeV. The measurement uses the leading inclusive $k_T$ jet at radius 0.7 after the shower.]

#tab(("Jet pₜ [GeV]","MC@NLO","Δ folded","Δr best","Δρ"),
 d.bins,(1fr,1fr,1fr,1fr,1fr))
#small[Signed cross sections in pb with one statistical standard error. The first five rows are half-open bins. The last four are overlapping cumulative selections. All entries come from the matched samples.]

#sub[Two distinct threshold tests]
For the historical comparison, hold the prescription and $k_T$ jet definition fixed. The earlier 30 GeV generation cut forbids a direct Born contribution to the 20–25 GeV bin. Radiation and shower migration can still populate it. The 30–35 GeV bin already admits Born configurations with the earlier cut. It can nevertheless lose events that would migrate up from below 30 GeV. In W⁺j and Zj the 5 GeV samples give higher signed rates in both bins for all four tested prescriptions, with Holm-adjusted $p < 0.05$. Neither test determines whether lowering the new 5 GeV cut further would matter.

#sub[Counting after selection]
MC\@NLO writes #d.negative negatives among #d.events records. After the selection #d.selected_neg of #d.selected remain negative. For absolute integral $J$ and written count $N$, the signed yield is $J (N_"sel"-2 N_"neg,sel")/N$. The selected count never replaces $N$ in this denominator.

The sample costs #d.cpu CPU seconds through showering. Its effective selected count is #d.effective, computed as $(N_"sel"-2N_"neg,sel")^2/N_"sel"$. Compare Δρ with buffered Δr best at the same selection, including the cost of rejected events.

#pagebreak()
#ctrl("05",[Precision at the first physical bins]) <cut-status>
#lead[An inclusive comparison can hide opposite shifts in adjacent bins. A small negative fraction can also coexist with lost signed yield.]

#sub[Internal threshold of Δρ]
Compare an internal generation cut of 5 GeV with 3 GeV at the same outer measurement of 10 GeV. Both use the same 20 GeV analysis cut.

#tab(("Process","Window [GeV]","Shift [%]","95% limits [%]","Decision"),d.internal,(.8fr,1.07fr,.79fr,1.38fr,1.15fr))
#small[Percent shifts use the 3 GeV result as the denominator. An inconclusive interval permits effects outside the target precision. It cannot establish cut independence.]

#sub[Matched controls with the measurement held fixed]
#tab(("Question","Vary [GeV]","Keep fixed"),
 (("Ordinary generation","g = 3, 5, 10","Prescription and analysis"),
  ("Internal dependence","c = 3, 5","h = 10"),
  ("Outer dependence","h = 7.5, 10, 15","c = 5"),
  ("Angular coverage","Radius 0.4 or 0.7","g = 5, analysis radius 0.7")),
 (1.25fr,1fr,1.45fr))
#small[See the separate control tables for released tests. Compare Δρ separately with unfiltered Δr best at 5 and 10 GeV. Check sample 5 for signed events entering the fiducial selection.]

#boxnote(warn:true)[A failure to reject equality leaves the possible effect size open. For the matched rate tests require a pointwise 95% interval inside ±1% for cumulative thresholds or ±3% for bins, together with no Holm flag.]

#pagebreak()
#ctrl("06",[Run cards and the separate FxFx study]) <cut-code>
#lead[The gap controls resolve to absolute thresholds before grid preparation. The unmerged samples were defined with the absolute interface.]

#sub[Unmerged Δρ in the NLO run card]
#grid(columns:(1fr,1fr),gutter:10pt,
  boxnote[```text
auto = ptj
auto = deltar_outer_ptj
   4 = deltar_outer_sample
  20 = deltar_reference_ptj
  10 = deltar_outer_buffer
   5 = deltar_inner_buffer
```],
  boxnote[```text
 5 = ptj
10 = deltar_outer_ptj
 4 = deltar_outer_sample
 0 = deltar_reference_ptj
 0 = deltar_outer_buffer
 0 = deltar_inner_buffer
```])
#small[Equivalent examples in GeV. Subtract the outer gap from the reference to get $h$, then the inner gap from $h$ to get $c$. A design reference does not enforce an analysis selection.]

The three new inputs default to zero. Use all three finite and positive for unmerged mode 3, sample 4 or 5, with $0<c<h<T_"ref"$. Explicit cuts must agree. Reset both to `auto` before changing gaps on a saved card. Compile and inspect the resolved cuts. Disable the partition by zeroing the three design inputs, outer cut and sample, with numeric `ptj` (parser default 10 GeV).

Δr best and Δρ share the 4 × 4 × 2 lattice, exact label averaging and both ISR controls. The folded Δ and Δr controls use 2 × 2 × 1. Leave `MCExplicitKLSum` off for all methods. Reintegrate after changing a cut or selected sample. Check IDE 18 and, for selected unmerged samples 4 and 5, IDE 20 version 2.

#sub[Joint W⁺ production]
Joint mode uses absolute thresholds with the three gaps off. Its outer test preserves the weak-leg mask and tests the retained scales and exclusive jet resolution of each original FxFx history. Use sample 0, 4 or 5. Selected runs add IDE 20 version 3. Weak labels affect the hard clustering, weights and starting scales. In the merged results above, the shower veto treats weak-labelled jets as ordinary light jets.

#boxnote[There is no fixed-order FxFx column. Inclusive multiplicities overlap. ]

#pagebreak()
#ctrl("07",[Reproducing this snapshot])
#lead[The code history, production inputs and numerical evidence have separate roles. A feature present in a later revision need not have been active in an earlier calculation.]

#sub[Implementation revisions in MadGraph7]
#tab(("Commit","Change"),(
 ("8ddb729945","Apply a second cut after combining signed records."),
 ("0604cb9da1","Handle isolated table zeros in mode-3 grid training."),
 ("dac2d81c94","Resolve optional positive gaps into both native cuts."),
 ("d1d1dced22","Retain original FxFx history decisions for the partition."),
 ("932e6c4c66","Handle ordered positive-over-zero Δ table intervals."),
 ("84c6488fe6","Align printed fixed-order scale and PDF sums with accepted iterations."),
 ("0dab4e7121","Visit the first MINT cell on every stratified sweep."),
 ("816ddab0b8","Skip absent collinear Born projections.")),
 (1fr,3.65fr))

The 19 tracked unmerged inputs match `0604cb9da1`. Its mode-3 grid proxy handles isolated table zeros. Physical mode 3 bypasses that proxy. Later source revisions do not imply that older runs used the new code.

For ordinary Δ, the revised driver assigns unit survival to a formerly fatal ordered interval with zero denominator and numerator above zero and at most one. A direct call without context still fails. Positive denominators and zero over zero are unchanged. The logged probability range fixes the line weights. It cannot bound a regenerated grid or cross section.

#sub[Printed sums and integration]
The print fix restores previous scale and PDF sums on rejection for fixed point counts. It leaves adaptive doubling and other integrator clients unchanged. Correcting those summaries cannot recover an omitted sampling cell. See the #link(<coverage>)[integration checks] and #link(<rare>)[W⁺jj tail test].

#sub[Reading and updating the tables]
`campaign_snapshot.py` compares every file of a release with recorded digests and stops at any difference. It also checks the fixed-order source corrections, the shared samples, the merged rates per multiplicity and the W⁺j sums over bins. A later release needs its own digests. It is accepted only if the 21 unmerged processes and the W⁺W⁻bb̄ reference are unchanged.

#boxnote(warn:true)[*Scope of the earlier survey.* The six-method survey of 19 December documents the earlier setup. Its nine light-jet processes used a higher generation cut and are superseded.]

#pagebreak()
#ctrl("08",[Two corrections to fixed order]) <coverage>
#lead[Every fixed-order result of the 21 processes includes both corrections. Earlier estimates without them are withdrawn.]

#sub[Stratification of the integration domain]
The MINT counter `nextlexi` wraps to the first cell after a complete sweep. The former `get_ran` advanced it again. In a three-cell example the intended sequence 1, 2, 3, 1, 2, 3 became 1, 2, 3, 2, 3, 2. A new seed changes points inside visited cells. It cannot restore omitted visits. Revision `0dab4e7121` advances once per point.

#sub[Absent collinear projections]
A failed FKS projection uses a negative-energy marker. Passing this marker to the Born amplitude provider could initialize an empty helicity mask for a sector. Later physical points could then lose a nonzero contribution. Revision `816ddab0b8` skips the absent projection and clears its output buffers on scalar and batched paths.

#tab(("Hj diagnostic replay","Earlier driver","Guarded driver"),
 (("Absent projections sent to the provider","809","0"),
  ("Physical requests returning zero","384 of 4,788","0 of 4,788"),
  ("Pole checks performed","251 of 258","258 of 258"),
  ("Discrepancies in checked points","3","0")),
 (2.15fr,1.08fr,1.08fr))

#small[Fixed prefix of a single Higgs plus jet diagnostic. The other 4,404 physical requests were unchanged. These counts test a failure mechanism. A rate shift depends on the signed weights and their cancellations.]

#boxnote(warn:true)[Recompilation cannot repair old integrals. We exclude physical estimates from both superseded campaigns, including their scale bands, ratios and stability verdicts. A retained adaptation grid is a sampling proposal only.]

#sub[Scope of the matched audit]
In the matched calculation stage 0 trains a proposal and stage 1 uses ordinary sampling. A separate audit checked grid transfer, positive support and event allocation in 6,402 channels from 126 earlier samples and 17 new samples or controls. Training can still affect efficiency, variance and unweighting bound violations.

#pagebreak()
#ctrl("09",[Fixed-order evidence and precision]) <fo-evidence>
#lead[All #d.fo_count processes below have a certificate covering both corrections. Dijets use a separate driver and record. A certificate establishes provenance and numerical consistency. Statistical precision needs its own tests.]

#if d.fo_count>0 [
  #tab(("Process","Replicas","Fiducial rate [pb]","Scale range [pb]"),
    d.fo_rows.slice(0,calc.min(d.fo_count,9)),(1fr,.8fr,1.72fr,1.93fr))
  #small[Signed rates with one integration standard error. The last column gives the extremes of seven scale choices. The jet requirement, where present, applies to the full measurement. ]
] else [
  #boxnote(warn:true)[No fixed-order tables are approved in this release. The matched entries elsewhere in the report have no fixed-order denominator.]
]

#sub[What enters a rate]
Sum the signed contributions on their respective kinematics at each common integration point. Accumulate covariance after grouping those contributions. Give accepted iterations equal weight within each channel. A rejected iteration belongs in a separate sensitivity check.

For independent estimates $X_a$ and $X_b$ of equal weight, use $(X_a+X_b)/2$ with covariance $(C_a+C_b)/4$. The same pairing applies to the central value and each scale choice. Recompute the envelope from the combined choices. Neither inverse-error weighting nor averaging the endpoints gives this construction.

#sub[Checks before inclusion]
Each estimate has distinct seeds, compiled source hashes and independent analysis and scale checks. The W⁺jj pair n and o consists of two independent blocks. In each block we average eight integrations for each of four channel groups with rare large weights. We use a single integration for each of the other 29 groups and add all 33 contributions. The stored central slot and nine reweightings are checked against the combined record. The report uses only processes admitted by the matching release manifest.

#small[The fixed-order manifest begins with #raw(d.manifest.slice(0,16))… (SHA-256). The companion JSON includes the certificate and aggregate digests for each admitted process.]

#let more = if d.fo_count>9 {1} else {0}
#if more==1 [
  #pagebreak()
  #ctrl("10",[Additional fixed-order results])
  #tab(("Process","Replicas","Fiducial rate [pb]","Scale range [pb]"),
     d.fo_rows.slice(9),(1fr,.8fr,1.72fr,1.93fr))
  #small[These entries use the same equal-weight estimator and seven scale choices as the preceding table. A process with two required light Born jets must pass the second-jet threshold.]

  #let warnings = d.at("fo_dominant",default:())
  #if warnings.len()>0 [
    #sub[Rare contributions to fiducial rates]
    #for rec in warnings [
      #small[*#rec.label.* A single integration point contributes at least #rec.lower pb in absolute value and at least #rec.share% of the sum of squared point weights.] #linebreak()
    ]
    #small[These points are retained. The statistical errors and the differences in units of these errors are sensitive to rare contributions.]
  ]
]

#let groups = d.concentration.chunks(12)
#for (index,group) in groups.enumerate() [
  #pagebreak()
  #ctrl(str(10+more+index),[How many draws support a bin?])
  #lead[One integration point may carry several signed terms. Group them before asking whether a single draw dominates a histogram bin.]
  #tab(("Process","Supported","Dominated","Few","Unresolved","Empty"),
    group,(1.05fr,1fr,1fr,.6fr,1.04fr,.75fr))
  #small[Counts cover supported finite bins. Rate entries are excluded. The same draw can enter several observables. A supported bin with no recorded contribution is empty. The remaining flags are mutually exclusive.]

  #sub[Reading the warnings]
  “Dominated” means a lower bound on the largest squared draw exceeds half of the sum of squared contributions. This fraction concerns raw squares, not the centred variance. Its point-scatter error can be unstable.

  “Few” means fewer than 20 effective points among the remaining populated bins. “Unresolved” marks the remaining bins with a signed integral within three standard errors of zero or a zero error estimate.

  #boxnote(warn:true)[Unflagged bins can still miss a rare tail. These checks neither discard points nor establish convergence. The released concentration tables identify the individual bins and the bounds.]
]
#let extra = more + groups.len()
#pagebreak()
#ctrl(str(10+extra),[Rare weights in W⁺jj]) <rare>
#lead[For W⁺jj the second jet defines the selection. Sparse contributions can dominate a signed coefficient even when total event counts are large.]

#sub[A sampled virtual correction]
At fixed kinematics let $A$ be the virtual approximation and $V_h$ a sampled helicity estimate. With an independent evaluation decision $I$ of probability $p$, the contribution is

$ A + I (V_h - A) / p. $

At the probability floor $p=0.005$ a selected residual receives a factor of 200. Its conditional mean is unchanged under unbiased sampling. Its second moment can be large. An earlier replay found such a contribution in the 20–25 GeV second-jet bin. That replay does not supply a current rate.

#sub[Independent check of the Born contribution]
A different tail test follows the gluon–up and up–gluon initial states. In a separate diagnostic, compare two high-statistics integrations with an independent integration of the same Born coefficient on physical phase space. The specified intervals for the second jet are 25–30 GeV and 35–40 GeV.

For an integration point with weight $w$ before division by the number $N$ of calls, define $Z=bb(E)[w mid "chart", Phi]/N$. The conditional average removes the auxiliary endpoint variables only. Classify points by $abs(Z)>10$ pb per iteration. Estimate their contribution with the original signed weights, keeping all points in the primary estimate.

#boxnote(warn:true)[Check expected and observed visits, the largest contribution and its share of the second moment. If a material part of the coefficient has only order-one expected visits, resolution is insufficient. A small Gaussian pull cannot establish convergence in that regime.]

#small[The Born test cannot assign an uncertainty to the complete NLO result. Treat the two arms, the two windows and their shared direct integration with their correlations. These are diagnostic rules. No tail-test verdict is inferred from acceptance of a rate.]

#pagebreak()
#ctrl(str(11+extra),[Migration and residual dependence])
#lead[The W⁺j MC\@NLO migration table follows each signed event from the written file through the shower. Passing means that the leading jet reaches 20 GeV.]

#tab(("Written → showered","Events","Negative","Signed rate [pb]"),d.migration,(1.35fr,1fr,1fr,1.3fr))
#small[All four rows share the written normalization. The written momenta can already include mass reshuffling, so their jet selection is a proxy for the generator decision.]

#sub[Δρ relative to unfiltered Δr best]
#tab(("Process","Window [GeV]","Shift [%]","95% limits [%]","Decision"),d.filters,(.8fr,1.07fr,.79fr,1.38fr,1.15fr))
#small[Relative to Δr best at 5 GeV. Δρ retains the same internal threshold and applies the outer 10 GeV cut. The limits are pointwise. A stable decision applies only to the specified window and precision target.]

#boxnote[The internal cut and the outer measurement have different roles. Vary each with the other held fixed. Agreement between two prescriptions can hide a common loss of support. The following pages count the available independent checks.]

#sub[Efficiency after selection]
The file sign fraction includes events that never enter the analysis. A lower file fraction may therefore have little effect on the selected fraction. The #link(<now-cost>)[CPU tables] use the selected events.

#pagebreak()
#ctrl(str(12+extra),[Signed contributions in W⁺j])
#lead[The MC\@NLO replay follows the first #d.replayed of #d.events events. The written-to-shower table uses the full sample. It distinguishes crossing the 5 GeV generation cut from crossing the 20 GeV analysis threshold.]

#tab(("Contribution","≥20 GeV [pb]","20–25 GeV [pb]"),d.ledger,(1.42fr,1.35fr,1.35fr))
#small[The anchor contains Born, integrated and virtual terms. S and H are the projected and emitted records. “Born only” and “real only” refer to the generation decisions for each signed term, including projected counterterms. A printed zero in this allocation can reflect no sampled contribution.]

#sub[Why the signs matter]
For a retained group with signed total $G$, allocate term $c$ as $op("sign")(G)c/G$ on the same showered event. The allocation sums back to the event sign. The full-file factor $J/N$ converts the sum to pb. Projected terms can cancel contributions in the emitted record. Summing their errors in quadrature would discard those correlations.

#boxnote[In the showered 20–25 GeV bin of #d.ledger.at(8).at(2) pb, the signed sum straddling the 5 GeV generation cut is #d.ledger.at(7).at(2) pb. The pre-reshuffle $k_T < 20$ GeV contribution is #d.ledger.at(9).at(2) pb, with S contributing #d.ledger.at(10).at(2) pb and H #d.ledger.at(11).at(2) pb. The two selections can overlap. Neither estimates the effect of changing the generation cut on its own.]

#small[The uncertainties include the common normalization. Independent weighted hard-only controls do not establish a post-shower result or a fixed-order coefficient.]

#let techpages = if d.technical.len()>0 {d.technical.chunks(2)} else {((),)}
#let precpages = if d.precision.len()>0 {d.precision.chunks(2)} else {((),)}
#let contrast(rows) = tab(("Jet [GeV]","Δ [pb]","Shift [%]","95% limits [%]","MDE [%]","Decision"),
  rows,(.74fr,1.35fr,.68fr,1.44fr,.68fr,1.06fr))
#for (i,group) in techpages.enumerate() [
  #pagebreak()
  #ctrl(str(13+extra+i),[Fixed-order technical controls])
  #lead[Do independent integrations agree when we lower the generation threshold or change the generation radius?]

  Available comparisons — #d.technical.len() of #d.control_plan.len() planned. Both arms measure the required jet with inclusive kT, R = 0.7. The first bin includes 20 GeV and excludes 25 GeV. Each difference subtracts the second setting from the first and uses the second as the percentage reference.
  #for item in group [
    #sub[#item.label  ·  #item.comparison]
    #small[Control #item.control against primary #item.primary. Holm flags across the family — #item.flagged of #item.planned planned windows.]
    #contrast(item.rows)
  ]
  #sub[Reading the precision test]
  The 95% limits apply simultaneously across each planned family. “Within” requires the entire interval inside ±2% for the fiducial rate or ±5% for the first bin. A wide interval can leave the test inconclusive even when no individual shift passes Holm correction.

  #small[Δ carries one standard error from independent runs. MDE gives the family-adjusted minimum detectable shift at 80% power.]
  #boxnote(warn:true)[These controls test integration and generation settings at fixed order. They cannot establish stability after showering or exclude unseen tails.]
]
#for (i,group) in precpages.enumerate() [
  #pagebreak()
  #ctrl(str(13+extra+techpages.len()+i),[Independent showered controls])
  #lead[Test the generation threshold with fresh matched events, then compare an independent repeat with the nominal sample at the same cut.]

  Threshold pairs available — #d.precision.filter(x=>x.kind=="precision").len(). Same-cut repeats — #d.precision.filter(x=>x.kind=="repeat").len(). Each arm uses its original event count for normalization. The first arm minus the second gives Δ, with one independent standard error. Percentages use the second arm as reference.
  #for item in group [
    #sub[#item.label  ·  #item.method  ·  #item.comparison]
    #small[#item.left_N control events versus #item.right_N #if item.kind=="precision" [independent control events.] else [nominal events.]]
    #contrast(item.rows)
  ]
  #sub[What the first bin resolves]
  The required inclusive kT jet at R = 0.7 lies in #raw("[20,25)") GeV for the first bin. A Holm flag gives “sensitive”. Otherwise “stable” requires pointwise 95% limits inside ±1% for the fiducial rate or ±3% for this bin. MDE is the detectable shift at 80% power.

  #boxnote(warn:true)[A repeat can reuse one control from a threshold pair. Keep these tests separate and leave the nominal prediction unchanged. An inconclusive interval provides no assurance of stability.]
]

#for (i,row) in d.details.enumerate() [
  #pagebreak()
  #ctrl(str(13+extra+techpages.len()+precpages.len()+i),[ #row.label  /  Available predictions ])
  #lead[#row.diagnosis]

  #sub[Common fiducial cross sections]
  #tab(("Method","Cuts [GeV]","Rate [pb]","File − [%]","Neg. / selected","Selected − [%]"),row.rates.map(r=>r.map(x=>text(size:8.8pt,x))),(.95fr,.8fr,1.35fr,.8fr,1.25fr,1.75fr))
  #small[The single cut is the technical generation threshold. A pair gives internal → outer. Negative fractions count events in the written file and after the selection. Brackets give the exact 68.3% binomial interval of the selected fraction.]

  #sub[Matched checks at 20 GeV]
  #small[#row.coverage]
  #if row.tests.len()==0 [
    No independent matched checks of the current generation thresholds are available in this snapshot.
  ] else [
    #tab(("Test","Windows","Sensitive","Stable","Inconclusive"),row.tests,(1.24fr,.85fr,.95fr,.85fr,1.1fr))
    #small[Each comparison contributes its ≥20 GeV rate and first 20–25 GeV bin when available. Rows count comparisons across the relevant methods. Filter and regulator contrasts compare different selections. Closure checks the sum of independently normalized samples.]
  ]
]
