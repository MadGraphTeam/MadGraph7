# S/H crossing check of the angular multiplier

Checks on an active angular export, such as `top_angle05` from the
[pilot](../README.md#generate-independent-samples). The questions are:

1. Is F_b on a type-12 S line of sector a the same number as F_b on the
   inner KL history `MC_HIST_OWN(a)` at the same real point, and does it
   equal an independent reference from the real momenta alone?
2. Why do a few S lines have no owner-H line at that point, and a few
   owner-H lines no S line?

## Run

The source export must hold trained step-1 grids and step-2 job
directories (`GF*_1`). The source is only read. `prepare` stores its
content manifest, and `verify` checks it afterwards.

```sh
D=tests/validation/deltar/soft_response/crossing
SRC="$R/top_angle05"           # any fresh angle05 export
W="$PWD/../crossing-check"     # new scratch directory outside both repositories
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -I "$D/crossing.py" prepare "$SRC" "$W" --jobs 2
python3 -I "$D/crossing.py" run "$W"
python3 -I "$D/analyse.py" "$W"
python3 -I "$D/crossing.py" verify "$SRC" "$W"
```

`prepare` copies the export to `$W/export` without `Events` and `HTML`.
It adds two passive loggers and rebuilds `madevent_mintMC` at nice 18.
`run` replays `P0_gg_ttx/GF{1,2,3}.0_1` (300 events each) and
`P0_u{ux,xu}_ttx/GF1.0_1` (500 events each) in imode 2. The replays use
the trained grids and seeds, in sibling `XC_*` directories. Use
`--events N CHANNEL...` to choose other replays. The whole run takes
a few minutes on one core.

* `xcross.dat`: one record per F evaluation, written after F and before
  it multiplies the lines. This logger is the earlier study's.
* `xgate.dat`: one record per native MC map, including maps without
  lines. It holds the context, sampled Born flow, colour partners, the
  dead-zone decision and its reason, qMC, the cap it is compared with,
  the drawn start scale, P(no emission) and the raw 12/13 sums.

Neither logger draws a random number or changes a weight. On the archived
top_angle05 the replay reproduced the earlier `xcross.dat` and
`events.lhe` of all five channels byte for byte.

## Output (`$W/out`)

`categories.csv` has one row per check with a pass/FAIL status, and
`analyse.py` exits nonzero on any FAIL. `missing.csv` lists every
unpaired line, and `summary.txt` adds the support table.

| category | check |
|---|---|
| `multiplier_vs_reference_{S,H}` | F against the independent reference for every gluon map, including every H history |
| `map_reference_{S,H}` | Born map, gluon direction, M_B, kT, flow weights and species against the reference |
| `pairs_S_vs_ownerH` | F and all its inputs for S(a) against H(own a) at one real point |
| `quark_emission` | F = 1 exactly |
| `only_S_line`, `only_H_line` | every unpaired line explained by the flow-dependent partner cap (below) |
| `same_flow_support` | at equal sampled flow, S and H never disagree on support, although the start-scale draws differ |
| `cap_determinism` | the cap is the same number for a given point, sector and partner in both contexts |
| `start_scale_rule` | FSR dipole start = min(drawn scale, mdip/2) |
| `same_flow_kernel` | at equal flow, line/(f_MC P) is the same kernel in S and H |

The reference uses the real momenta, the real-level x and the history's
(i_fks, j_fks). For ISR it uses the asymmetric map (`FKSISRMapping = 0`)
with its inverse light-cone recoil. For FSR it uses the emitter along
k_i + k_j in the real CM. For gg it uses the analytic leading-colour law
τ_b/τ_a. It does not use the code's `p_born`, `xbjrk_cnt`, `idup` or
`jamp2`.

## Why lines are missing

With `MCSubtractionAtFixedFlow = T` and `MCSumHistoryFlows = F`, the outer S
map and the inner H history each sample their own leading Born flow.
In gg → tt̄ the top's single colour partner is g₁ in one flow and g₂ in
the other. For PYTHIA8 global-recoil FSR, `get_dead_zone` caps qMC by
min(shower maximum, mdip/2, mdip_g/2). mdip depends on the partner, and
no random input enters the cap. When the flows differ and qMC lies
between the two partners' caps, one context has a line and the other
has none. The drawn start scale sets only the dipole start scale and
P(no emission). It does not decide support. ISR gluons and qq̄ (one flow)
cannot show this.

Because the flow weights agree to round-off in both contexts, each context
has the same flow law and the same support for each flow. The unpaired
lines are therefore fluctuations of one native flow-sampled estimator.
They are not an S/H inconsistency, and F does not cause them.

## Scope

F_b is a deterministic function of the real point and history b. It does
not depend on the sampled flow or scale. Therefore E[F_b M_b | point] =
F_b E[M_b | point] in both contexts. The multiplier preserves an S–H
cancellation that holds pointwise in the real phase space after averaging
over these draws. It does not preserve one that holds only after
integrating over regions where F varies. This check does not test the
native measure factors f_MC or the closure itself. The angular code is
limited to this 2 → 2 stable-top test with `MCSFoldCopies = 1`,
`MCHistoryScaleFolds = 1` and the asymmetric ISR map.
