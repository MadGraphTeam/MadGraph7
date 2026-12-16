# Soft-angular response of DY + jet proposals

DY + jet counterpart of the [stable-top study](../README.md). It asks how
the negative-weight fraction of the native MC@NLO counterterm would change
if each native PYTHIA8 MC kernel were multiplied by a soft-angular factor.
It is a diagnostic on recorded proposals. No run-card option exists, the
shower is not changed and no event is regenerated with the factor.

## Definition

**Map and history.** One native MC map b is one `compute_MC_subt_term`
call that creates type-12 (S) or type-13 (H) lines, i.e. one FKS
configuration at one S fold point or in one native H history. Each map is
evaluated with its own projected Born B_b (`p_born` of that call) and its
own real gluon k_b (`p(:,i_fks)`). Both are boosted along the beam into
the centre-of-mass frame of B_b. The written event's history and the
event-level kinematics are not used. The same factor f_b multiplies the
S lines and the H lines of the map:

    new row = rest + Σ_b f_b c_b

`rest` contains the real, Born, virtual, G replacements, Δ factors and
quark-emission maps. The identity is exact on every recorded proposal,
accepted or rejected.

**Angular ratio.** Massless legs, y = cos(k_b, leg) in the Born CM, strict
soft limit with g²B/ω² removed:

    F_a (incoming)    = C_a · 2/(1−y_a)
    F_q (final quark) = C_F · 2/(1−y_q)
    F_g (final gluon) = C_A · 2/(1−y_g) · (1+y_g)/(1+y_g+r(1−y_g)),  r = m_ll²/ŝ
    E_LCF = Σ over the two leading-colour dipoles (g, q) of C_end,g w_g + C_end,q w_q,
            w_i = 2 p_i·p_j / [(p_i·k̂)(p_i·k̂ + p_j·k̂)],  C_end = C_A/2 (gluon), C_F (quark)
    ρ = E_LCF / Σ_legs F

The final-gluon factor is PYTHIA8's global-recoil weight. A 3-parton Born
has one leading flow, so E_LCF is the exact colour pattern up to 0.5%.

**Factor of two.** ρ above is a ratio of per-leg formulae and needs no
multiplicity bookkeeping. If ρ is built from native kernel values instead,
as in `../soft_batch.py`, it must be sym·E_LCF/Σ_b M_b with sym = 1/2 for
the identical-gluon real uū → ℓℓgg. Otherwise ρ is off by a factor of two.
The native kernels carry the 1/2 like the real matrix element.

**Resolution and gate.** With the beam axis z of the Born CM,

    Q = pT of the Born jet of B_b (boost invariant along z, so also its lab pT)
    q = min( kT of k_b to the beam, Durham(k_b, Born jet) )
    Durham = min(|k_b|, |p_j|) · sqrt(2(1 − cos θ_kj))
    x = q/Q
    a = αs(Q) (C_1 + C_2)/π     one loop, nf = 5, αs(mZ) = 0.118, Casimirs of the incoming Born legs
    f = 1 − [1 − clip(ρ, 0, 1)] · x²/(x²+c²) · [1 − exp(−λ a ln² x)]

f = 1 for quark emission, an unsupported Born (not two quarks and one
gluon) and x ≥ 1. Q, the radiator colour and the scale of αs are choices
taken over from the top study. They are not derived for this process.

| variant | factor on the map's S and H lines | order |
|---|---|---|
| `native` | 1 | reference |
| `gate_c0.05`, `gate_c0.025` | f, λ = 1 | O(αs) relative change of an O(αs) counterterm |
| `powergate_c0.05` | f, λ = ∞ (radiator dropped) | first order, sensitivity only |
| `veto` | clip(ρ, 0, 1), ungated | first order, nonphysical |
| `lcf` | ρ, ungated | first order, nonphysical |

## First-order defect and gated change

The shower still emits with the native kernels. Any f ≠ 1 leaves
(1−f)·M_b between the counterterm and PYTHIA8's first emission.

- **Without the radiator** (`veto`, `lcf`, `powergate_c0.05`) 1−f is
  O(1) at fixed x < 1. This is an O(αs) change relative to the Born, i.e.
  the same order as the NLO correction. It breaks the matching. These
  variants only bound what the angular target could achieve.
- **With the radiator** (`gate_*`) 1 − f ≤ a ln²x · min(1, x²/c²). This
  adds one power of αs and the integral over x converges, so the change is
  formally beyond NLO. The coefficient is not small. At x = 0.03–0.3,
  where 72% of the |MC| on negative H rows lies, a ln²x is O(1). At
  ρ = 0.4, C = 8/3 and Q = 40 GeV the radiator keeps only 0.16–0.75 of
  the first-order change (`check_formula.py`).
- **Not known.** The size of the gated change after the shower is
  unknown: no event was showered with it. The argument assumes a single
  hard scale. DY + jet has Q = pT_j ≥ 30 GeV, m_ll ≈ mZ and √ŝ up to
  TeV. Logarithms of their ratios are neither resummed nor tested.

## Reproduce

Build MG7 and the environment as in the [main guide](../../README.md).
Make `$P/jet_symminspect`, its trace and `proposals_jet.csv` as in its
sections *Guarded profiles*, *Trace a selected event* and *All
proposals*. Use a fresh output directory outside either repository.

```sh
set -e
T=tests/validation/deltar
D="$T/soft_response/jet"
P="$PWD/../profile-runs"
A="$PWD/../jet-response"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$A"
python3 -I -B "$D/check_formula.py" > "$A/check_formula.txt"
python3 -I -B "$D/record.py" "$P/jet_symminspect" "$A/recorded" --jobs 2
python3 -I -B "$D/jet_response.py" --export "$P/jet_symminspect" --recorded "$A/recorded" \
    --trace "$P/traces/jet_symminspect/trace.npz" --work "$A/work" --out "$A/response" \
    --ideal "$P/results/proposals_jet.csv" --run symminspect --jobs 2
python3 -B -m pytest -q -p no:cacheprovider "$D/test_jet.py"
```

`record.py` copies the export without `Events/`, `HTML/` and tarballs,
inserts `jet_obs.f` at the anchors of `../replay_observer.py` and rebuilds
the copy. It regenerates every job with events. Each job must reproduce
the LHE records and the `mint_audit.dat`/`row_audit.dat` files byte for
byte. The export is fingerprinted before and after. The observer draws no
random numbers and writes no generator state. The recording needs about
1.5 GB and took 16 min on two cores. `jet_response.py` took 9 min.
`--reuse` reuses the per-job tables in `--work`.

`jet_response.py` reads only its arguments. It verifies again that the
replay equals the export and that the written rows equal the guard trace
(raw, w12, w13, the H real part, kind and stream). It also checks row
closure, Σ|rows| = MINT f(1), Born CM kinematics, the acceptance counts and
the signed H/S sum rule. With `--ideal`, the native fraction must equal
the archived `analyse_proposals.py` ideal row. `check_formula.py` compares
`jet_soft.py` with `strict_soft_points.csv`. That table holds 85
directions at each of four Born points (uū and ug, √ŝ = 300 and 1000 GeV)
from a separate probe of MG7's native kernels at ξ = 2·10⁻⁵, with an
independent evaluation of the same formula. `test_jet.py` checks the
block estimator against `analyse_proposals.estimates`.

## Statistics

Every variant uses the same proposals, so the shifts are paired. A
renewal block is a run of proposals that ends at a hit. Blocks are the
independent units. A stratum is a channel with the split suffix removed,
in one stream, as in `analyse_proposals.py`. The ratio of each stratum has
a delta-method covariance over its blocks. Two mixtures are given:

- `hits`: stratum weight = number of hits. This is the ideal (b → ∞)
  estimate of `analyse_proposals.py` and the primary result.
- `A`: stratum weight = frozen step-1 integral of the stream. Unsampled
  streams with A > 0 count as positive S, the same in every variant.

`error` adds a 100% guard for each single-block stratum and, for `A`, for
the negative mass of each unsampled stream. `stat_error` omits the guards.
Errors are conditional on the grids, bounds and step-1 normalisation.
They are not exact while strata are single or missing.

`rates.csv` has one row per mixture, channel (`all`, each P directory,
`qqbar`, `qg`), variant and quantity, with `value`, `error`,
`stat_error`, `shift` (paired, minus native) and `shift_error`. `f_neg`
is relative to the variant's own σ_abs. Masses are relative to the
native σ_abs. Mixture `written` reweights the 10 000 accepted events by
new/|raw| with the accepted law frozen. `results.md` summarises,
`checks.txt` lists the checks and `details.json` holds per-job
diagnostics.

## Results on the archived export

Archived `profile_study/runs/jet_symminspect` (mode 1, pre-Δr, scalar,
10 000 events, folding 2 2 1): 47 jobs with events, 171 197 proposals,
25.8 M rows and 9.1 M map calls. The private replay reproduced the event
fingerprint `a1b3215e…`, the audits and the guard trace. All 27 checks
pass. The one note is about the guards: 11 single-block strata hold 0.11%
of the hits, strata with < 5 blocks hold 0.29%, and 15 unsampled virtual
streams hold 0.033% of ΣA.

Mixture `hits`. f_neg is in % of the variant's σ_abs. Masses are in % of
the native σ_abs. Δ is paired.

| variant | f_neg % | Δf_neg pp | neg H with real | neg H cut-fail | neg S | events needed |
|---|---:|---:|---:|---:|---:|---:|
| native | 13.76 ± 0.19 | — | 3.77 | 4.01 | 5.98 | 1 |
| gate_c0.05 | 12.80 ± 0.20 | −0.96 ± 0.01 | 2.56 | 3.84 | 6.08 | 0.949 |
| gate_c0.025 | 12.68 ± 0.20 | −1.08 ± 0.01 | 2.40 | 3.83 | 6.09 | 0.943 |
| powergate_c0.05 | 11.32 ± 0.21 | −2.44 ± 0.03 | 0.91 | 3.35 | 6.35 | 0.878 |
| veto | 11.07 ± 0.22 | −2.69 ± 0.03 | 0.60 | 3.32 | 6.39 | 0.867 |
| lcf | 11.16 ± 0.21 | −2.59 ± 0.03 | 0.71 | 3.53 | 6.19 | 0.871 |

- **Native rate.** The native `hits` value, 0.137562078615 ± 0.0019443928,
  equals the archived `analyse_proposals.py` ideal row in every printed
  digit. So do the counts (attempts, strata, singletons, overshoots) and
  the H, S and virtual negative masses. The `A` mixture gives 13.60 ±
  0.19% for the same proposals. Its paired shifts differ by ≤ 0.01 pp
  (gate c = 0.05: −0.963 against −0.958 pp).
- **Where the change acts.** Almost all of it is in H rows with a real
  term. The gate (c = 0.05) moves 1.65% of σ_abs from H to S, and
  dH + dS = 0.009 ± 0.009%. Negative S rises by 0.09 pp and σ_abs falls
  by 2.6%.
- **Radiator, not c.** At c = 0.05, dropping the radiator recovers 91% of
  the ungated veto. Halving c gains only 0.12 pp.
- **Channels.** qq̄ Borns (native 18.4%): gate −1.02 pp, veto −4.16 pp.
  qg Borns (12.3%): gate −0.94 pp, veto −2.19 pp.
- **Written events.** Reweighting the 10 000 written events gives 13.69%
  → 12.56% (gate c = 0.05; Δ −1.13 ± 0.07 pp) and 10.55% (veto). This
  freezes the accepted law and is not a regenerated sample.

A fresh export from the same cards and seeds should reproduce the
fingerprint and these numbers. A different export gives statistically
different values. The `--ideal` check then needs that export's own
`analyse_proposals.py` row.

## Coverage and limitations

- **Diagnostic only.** Pre-Δr, mode 1, frozen grids and bounds. A
  regenerated sample would have new grids, bounds and an accepted law.
  Δr retention and transfer are not included. Shifts are not shower-level
  results.
- **One sample.** One 10k DY + jet export with folding 2 2 1, scalar MINT
  and a Born-jet cut of 30 GeV. f_neg is for the generated sample, not
  after the shower or analysis cuts.
- **Support.** Quark-emission maps keep f = 1. Maps with an unsupported
  Born keep f = 1. Every map has ξ ≥ 0.01, so ρ is applied well outside
  the strict soft limit in which it was validated (to O(ξ)).
- **Formula.** ρ uses the single leading flow and massless legs. The
  native-kernel comparison covers uū and ug only, at four Born points with
  x₁ = x₂. The FxFx/merging path and multiple recoil groups are untested.
- **Labels.** "Cut-fail H" is an H row without a type-1 line (the real
  fails the generation cut while the Born maps pass). It matches trace
  w1 = 0 on the written events. It is close to, but not the same as, the
  `cut_H` class of `analyse_proposals.py`. "S near cut" means the Born jet
  of the row's type-12 maps is below 35 GeV.
