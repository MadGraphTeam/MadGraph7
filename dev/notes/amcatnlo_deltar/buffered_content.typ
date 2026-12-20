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
  label([#n  /  REPLACEMENT STUDY])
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

#label[01  /  REPLACEMENT STUDY]
= Jet thresholds, Δρ and fixed-order NLO <buffered>
#lead[The original generation cut excluded configurations below 30 GeV that could enter the jet selection after showering. The new study measures this effect within each prescription before comparing prescriptions.]

#sub[What has been measured]
#boxnote[*#d.fo_count of 21* unmerged fixed-order predictions and *#d.jets of 63* distinct matched jet samples are in this snapshot. The twelve processes without required light Born jets retain 72 matched samples. Δρ reuses their Δr best events exactly.]

#tab(("Process","FO NLO","MC@NLO","Δ","Δ fold","Δr","Δr fold","Δr best","Δρ"),d.ready,
  (1.3fr,1fr,1.15fr,.6fr,.9fr,.65fr,.95fr,1fr,.6fr))
#small[“yes” indicates an available calculation. A dash means there is no verified result here. Availability alone says nothing about cut independence. The programme calls for 54 replacements and nine distinct Δρ predictions.]

#sub[What the W⁺j control can establish]
#d.diagnosis The earlier boundary was a benchmark setting. Ordinary MC\@NLO and Δ already allow a lower generation threshold through `ptj`. A regenerated sample must integrate the additional phase space and train fresh unweighting bounds.

#boxnote(warn:true)[*Validation target.* The primary measurement starts at 20 GeV. Read the individual checks for the leading or second jet before interpreting its first bin. The intervals below 20 GeV are exploratory.]

#small[#link(<record-measure>)[Signed records]  ·  #link(<fo-rule>)[Fixed order]  ·  #link(<wpj-case>)[W⁺j results]  ·  #link(<cut-status>)[Precision]  ·  #link(<cut-code>)[Code]  ·  #link(<merged-proof>)[FxFx]  ·  #link(<coverage>)[Rates]]

#pagebreak()
#sect("02",[Where the two cuts act]) <record-measure>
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
#sect("03",[What fixed order measures]) <fo-rule>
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

#boxnote[At fixed order W⁺ recoil in 20–22 GeV integrates to *#d.wp_recoil pb*. #if d.h_recoil!=none [Higgs recoil in 0–2 GeV gives *#d.h_recoil pb*.] Signed ratios at these boundaries are descriptive. Require $abs(D) > 2 sigma_D$ and for fixed order also positive variance, supported bins and minimum effective occupancy ≥ 20.]

#pagebreak()
#sect("04",[W⁺j at the common jet threshold]) <wpj-case>
#lead[Both calculations use a 5 GeV generation cut. The observable is the leading inclusive $k_T$ jet at radius 0.7. The cross sections are signed integrals in pb.]

#tab(("Jet pₜ [GeV]","Fixed-order NLO","Scale range","MC@NLO","Shift [%]"),
 d.bins,(1fr,1.33fr,1.37fr,1.28fr,.75fr))
#small[The first five rows give half-open bins. The last four give overlapping cumulative selections. The shift in percent is 100 × (MC\@NLO / fixed order − 1). The ± values are statistical standard errors. The scale range belongs to fixed order.]

#sub[MC\@NLO relative to fixed order]
#image(bytes(d.differences),format:"svg",width:100%,alt:"Five leading-jet bins. Differences change sign across the threshold region.")
#small[Bars combine independent statistical errors by first-order propagation of the ratio. They omit scale variation. The finite bins are correlated and the 20–25 GeV bin touches the selection edge.]

MC\@NLO writes #d.negative negatives among #d.events records. After the selection #d.selected_neg of #d.selected remain negative. For absolute integral $J$ and written count $N$, the signed yield is $J (N_"sel"-2 N_"neg,sel")/N$. The selected count never replaces $N$ in this denominator.

The sample costs #d.cpu CPU seconds through showering. Its effective selected count is #d.effective, computed as $(N_"sel"-2N_"neg,sel")^2/N_"sel"$. Compare Δρ with buffered Δr best at the same selection, including the cost of rejected events.

#pagebreak()
#sect("05",[Precision at the first physical bins]) <cut-status>
#lead[An inclusive comparison can hide opposite shifts in adjacent bins. A small negative fraction can also coexist with lost signed yield.]

#sub[Independent W⁺j fixed-order control]
#if d.checks.len()>0 [
  Compare the average of two high-statistics integrations at 4 GeV with two at 5 GeV. The measurement stays fixed. The second jet receives only real-emission contributions.

  #tab(("Measurement","Shift [%]","95% interval [%]","MDE [%]","Holm p"),d.checks,(1.26fr,.85fr,1.42fr,.74fr,.72fr))
  #small[Relative shift of the 4 GeV result from the 5 GeV reference. Pointwise Fieller limits and minimum detectable effect at 80% power. The last column adjusts for multiple tests.]

  These pooled intervals fit the ±2% rate and ±5% bin targets, as do the simultaneous intervals. The initial jet 2 shift of #d.holdout.at(0)% reversed to +#d.holdout.at(1)% on fresh inputs. The final independent check gave #d.holdout.at(2)% (two-sided p = #d.holdout.at(3)). The pooled result includes both follow-ups.
] else [
  No independent fixed-order cut study accompanies this snapshot. The control compares a new 4 GeV integration with two 5 GeV integrations.
]

#sub[Matched controls with the measurement held fixed]
#tab(("Question","Vary [GeV]","Keep fixed"),
 (("Ordinary generation","g = 3, 5, 10","Prescription and analysis"),
  ("Internal dependence","c = 3, 5","h = 10"),
  ("Outer dependence","h = 7.5, 10, 15","c = 5"),
  ("Angular coverage","Radius 0.4 or 0.7","g = 5, analysis radius 0.7")),
 (1.25fr,1fr,1.45fr))
#small[These are planned contrasts. Compare Δρ separately with unfiltered Δr best at 5 and 10 GeV. Check sample 5 for signed events entering the fiducial selection.]

#boxnote(warn:true)[A failure to reject equality leaves the possible effect size open. For the matched rate tests require a pointwise 95% interval inside ±1% for cumulative thresholds or ±3% for bins, together with no Holm flag. The independent fixed-order tests above use their own targets.]

#pagebreak()
#sect("06",[Run cards and the separate FxFx study]) <cut-code>
#lead[The new gap controls resolve to absolute thresholds before grid preparation. The unmerged candidates were defined using the absolute interface.]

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

Δr best and Δρ share the 4 × 4 × 2 lattice, exact label averaging, both ISR controls and `MCExplicitKLSum = True`. The folded Δ and Δr controls use 2 × 2 × 1 and leave the explicit history sum disabled. Reintegrate after changing a cut or selected sample. Check IDE 18 and, for selected unmerged samples 4 and 5, IDE 20 version 2.

#sub[Joint W⁺ production]
Joint mode uses absolute thresholds with the three gaps off. Its outer test preserves the weak-leg mask and tests the retained scales and exclusive jet resolution of each original FxFx history. Use sample 0, 4 or 5. Selected runs add IDE 20 version 3. Varying `deltar_fxfx_match_weak` changes the shower veto only and defaults to false. Compare every multiplicity before and after the veto at merging scales 20, 30 and 45 GeV. Preserve correlations of any shared zero-jet input.

#boxnote[There is no fixed-order FxFx column. Inclusive multiplicities overlap. The 45 GeV weak-label question is independent of the unmerged generation threshold.]

#pagebreak()
#sect("07",[Reproducing this snapshot])
#lead[The code history, production inputs and numerical evidence have separate roles. A feature present in a later revision need not have been active in an earlier calculation.]

#sub[Implementation revisions in MadGraph7]
#tab(("Commit","Change"),(
 ("8ddb729945","Apply a second cut after combining signed records."),
 ("0604cb9da1","Handle isolated table zeros in mode-3 grid training."),
 ("dac2d81c94","Resolve optional positive gaps into both native cuts."),
 ("d1d1dced22","Retain original FxFx history decisions for the partition."),
 ("932e6c4c66","Handle ordered positive-over-zero Δ table intervals."),
 ("84c6488fe6","Align printed fixed-order scale and PDF sums with accepted iterations.")),
 (1fr,3.65fr))

The 19 tracked unmerged inputs match `0604cb9da1`. Its mode-3 grid proxy handles isolated table zeros. Physical mode 3 bypasses that proxy. Later source revisions do not imply that older runs used the new code.

For ordinary Δ, the revised driver assigns unit survival to a formerly fatal ordered interval with zero denominator and numerator above zero and at most one. A direct call without context still fails. Positive denominators and zero over zero are unchanged. The logged probability range fixes the line weights. It cannot bound a regenerated grid or cross section.

#sub[Fixed-order provenance]
Archived exports use `f561722ced`, the applicable helicity fix and a measurement observer. Use accepted iterations for all variations. With fixed point counts, the later print fix restores previous scale and PDF sums on rejection. It leaves adaptive doubling and other integrator clients unchanged.

#sub[Reading and updating the tables]
`campaign_snapshot.py` verifies the release, frozen integrations and shared samples. It checks the W⁺j cumulative sums against finite-bin integrals before writing the companion JSON.

#boxnote(warn:true)[*Scope of the earlier survey.* The six-method survey of 19 December and its numerical figures document the earlier setup. In particular the nine hard light-jet processes in that study cannot establish the present low-jet predictions. Only the dated tables in this update describe the replacement samples.]

#pagebreak()
#sect("08",[W⁺ + jets with FxFx]) <merged-proof>
#lead[The merging scale $Q$ controls shower overlap. These rates use all accepted events, including those without a reconstructed jet. The unmerged 20 GeV requirement does not apply.]

#sub[Why the ordinary sample changed]
An outgoing quark can cluster with the W⁺ and escape a QCD jet requirement. A lower bound of $m_W + n times 10$ GeV on the partonic energy before clustering therefore excluded allowed states in the original ordinary W⁺j and W⁺jj generation. A shower or a change of histogram cuts cannot restore that phase space.

#if d.merged.ordinary [
  #boxnote[*Corrected support.* Both affected hard samples were regenerated with the weak-jet exemption. The ordinary zero-jet input is unchanged. The phase-space receipt starts with #raw(d.merged.receipts.phase_space.slice(0,16))… (SHA-256).]
] else [
  #boxnote(warn:true)[*Ordinary MC\@NLO pending.* Both affected hard samples require regeneration. Their earlier rates and comparisons are excluded. The two Δ calculations already sampled the full mass threshold.]
]

#sub[Native shower results]
#tab(("Method","Q [GeV]","Rate [nb]","Weight − [%]","Effective"),d.merged.rows,(1.10fr,.72fr,1.37fr,1.28fr,.86fr))
#small[An accepted event contributes $plus.minus J_n/N_n$ with the original written count. Vetoes give zero. The negative fraction uses accepted absolute weight. Effective entries divide the squared signed sum by the sum of squared weights. This ignores generation and shower cost.]

#if d.merged.joint [
  Δρ uses 5 → 10 GeV in the joint history. At fixed $Q$, the zero-jet contribution and both its errors cancel against Δr best. The other two samples are independent.
] else [
  The joint Δρ prediction is pending. The proposed 5 → 10 GeV selection shares the zero-jet hard and shower records with Δr best.
]

#small[The three scales reuse hard events. Use their paired moments for contrasts. The alternative weak-jet veto is a separate control. No fixed-order sum over multiplicities is defined.]

#pagebreak()
#sect("09",[Fixed-order rates and precision]) <coverage>
#lead[Independent integrations test numerical reproducibility. Only a comparison with the technical cut changed tests sensitivity to that cut.]

#tab(("Process","Rate [pb]","Repeat","Cut, rate","Cut, first bin"),d.fo_rows.slice(0,calc.min(d.fo_count,8)),
  (1fr,1.7fr,.8fr,.92fr,1.06fr))
#small[The rate uses two independent integrations. Repeat compares their fiducial rates. Cut compares 4 to 5 GeV for the rate and the required jet’s 20–25 GeV bin. A dash means no light Born jet is required. Pending means there is no such comparison here.]

#sub[Reading the decisions]
“Within” requires a pointwise 95% interval within the stated tolerance and no Holm flag. “Open” means inconclusive. A flagged difference warrants inspection even if small. Consult the simultaneous limits before making a statement across a family of windows.

#boxnote(warn:true)[#d.fo_warning]

#sub[Where the coefficient ends]
The W⁺j real contribution covers 102 of the 114 ordered flavour channels in the adjacent W⁺jj tree process. Inclusive H covers 21 of the 31 Hj tree channels. Omitted finite channels affect both matched and fixed-order comparisons. Their relative importance depends on the observable. Adding the next multiplicity would double count common channels.

#small[The fixed-order manifest starts with #raw(d.manifest.slice(0,16))… (SHA-256). The archived W⁺j production average uses replicas y and d. The 4 GeV check uses z and m.]

#let more = if d.fo_count>8 {1} else {0}
#if more==1 [
  #pagebreak()
  #sect("10",[Additional fixed-order results])
  #tab(("Process","Rate [pb]","Repeat","Cut, rate","Cut, first bin"),d.fo_rows.slice(8),
    (1fr,1.7fr,.8fr,.92fr,1.06fr))
  #small[The selection and precision criteria are the same as on the preceding page. For two light Born jets the first bin refers to the second jet. An open test is inconclusive.]
]
#pagebreak()
#sect(str(10+more),[Migration and residual dependence])
#lead[The W⁺j MC\@NLO migration table follows each signed event from the written file through the shower. Passing means that the leading jet reaches 20 GeV.]

#tab(("Written → showered","Events","Negative","Signed rate [pb]"),d.migration,(1.35fr,1fr,1fr,1.3fr))
#small[All four rows share the written normalization. The written momenta can already include mass reshuffling, so their jet selection is a proxy for the generator decision.]

#sub[Δρ relative to unfiltered Δr best]
#tab(("Process","Window [GeV]","Shift [%]","95% limits [%]","Decision"),d.filters,(.8fr,1.07fr,.79fr,1.38fr,1.15fr))
#small[Relative to Δr best at 5 GeV. Δρ retains the same internal threshold and applies the outer 10 GeV cut. The limits are pointwise. A stable decision applies only to the specified window and precision target.]

#boxnote[The internal cut and the outer measurement have different roles. Vary each with the other held fixed. Agreement between two prescriptions can hide a common loss of support. The following pages count the available independent checks.]

#sub[Efficiency after selection]
The file sign fraction includes events that never enter the analysis. A lower file fraction may therefore have little effect on the selected fraction. Use the cost per effective selected event, then inspect the actual error on the observable. That cost alone cannot determine the precision of a signed bin or a normalized shape.

#for (i,row) in d.details.enumerate() [
  #pagebreak()
  #sect(str(11+i+more),[ #row.label  /  Available predictions ])
  #lead[#row.diagnosis]

  #sub[Common fiducial cross sections]
  #tab(("Method","Cuts [GeV]","Rate [pb]","File − [%]","Sel. − [%]","s / eff."),row.rates,(1.05fr,.9fr,1.47fr,.9fr,.9fr,.78fr))
  #small[The single cut is the technical generation threshold. A pair gives internal → outer. Negative percentages use the written file and selected events respectively. Cost includes integration, hard generation and shower. Fixed-order subtraction terms have no event-count statistic.]

  #if row.audit!=none and row.audit.rows.len()>0 and row.rates.len()<=3 [
    #sub[Independent fixed-order checks]
    #tab(("Comparison","Shift [%]","95% limits [%]","MDE [%]","Holm p"),row.audit.rows,(1.11fr,.85fr,1.52fr,.77fr,.79fr))
    #small[Repeat compares the independent integrations. Cut compares 4 with 5 GeV. The rate starts at 20 GeV. The bin extends from 20 to 25 GeV. The intervals are pointwise and MDE gives 80% detection power.]
    #if row.audit.change!=none [
      #boxnote(warn:true)[Restoring the rejected contribution along the same integration trajectory would shift the pooled fiducial rate by #row.audit.change pb. This diagnostic reuses the same points. The nominal result includes accepted iterations only.]
    ]
  ]
  #sub[Matched checks at 20 GeV]
  #if row.tests.len()==0 [
    No independent matched checks of the current generation thresholds are available in this snapshot.
  ] else [
    #tab(("Test","Windows","Sensitive","Stable","Inconclusive"),row.tests,(1.24fr,.85fr,.95fr,.85fr,1.1fr))
    #small[Each comparison contributes its ≥20 GeV rate and first 20–25 GeV bin when available. Rows count comparisons across the relevant methods. Filter and regulator contrasts compare different selections. Closure checks the sum of independently normalized samples.]
  ]
  #boxnote[Use the companion benchmark distributions and bin tables for the individual contrasts and their precision. A verdict on the reference threshold requires the second jet to pass in a two-Born-jet process, even for a leading-jet plot.]
]
