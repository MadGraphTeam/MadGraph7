# Weak labels in the FxFx shower

The public switch is `deltar_fxfx_match_weak` in the NLO shower card. It
applies to all FxFx events (`ickkw = 3`), generated with or without
`fxfx_delta`. The shower interface locks the private command
`MG7:matchWeakJets` only if it is on. The driver registers that flag
before reading commands. The default command file and the hard
generation are unchanged.

## Samples of the paper

The switch was on for every merged sample of the paper: W⁺ + 0, 1, 2 jets
and tt̄ + 0, 1 jet, with MC@NLO, MC@NLO-Δ and MC@NLO-ρ. To repeat them,
set `deltar_fxfx_match_weak = T` for all multiplicities and methods.

For ordinary MC@NLO events the switch does two things in the driver
(`LightMatching` in `fxfx_delta.h`):

1. Every light parton of the hard process enters the jet matching at
   SCALUP, also those with a weak label.
2. Light partons radiated by the top quarks are clustered with the other
   light partons. The veto for heavy quarks of Pythia is not used.
   `fxfx_delta` events always follow this rule. It changes nothing in W⁺.

The published MC@NLO showers ran with separate drivers for W⁺ and tt̄ that
contain these rules. Two of them were repeated with the driver of this
branch, with the same events, settings and random numbers, at a merging
scale of 30 GeV:

| Sample | Events | Accepted | Weak label | Decisions, digest of the accepted events |
| --- | --- | --- | --- | --- |
| W⁺ + 2 jets, MC@NLO | 4,000 | 627 | 707 | identical |
| tt̄ + 1 jet, MC@NLO | 16,000 | 9,253 | 1 | identical |

The digest covers all particles of all accepted events. In the tt̄ sample
Pythia's own rule for heavy quarks would decide 128 events differently.

The file supplies one clustering label for each final leg. On a
light coloured leg a label lower than the serialized scale by
0.001 GeV identifies a weak jet, to an absolute tolerance of 1e-8
GeV. A lower label on the W does not count. Keep the original weak
count, validated scales and Born multiplicity for both settings.
Only the matching copy and consistency checks on its subsets use
the optional relabelling.

## One-emission check

At a common resolved massless one-parton point let \(k\) be the jet
resolution, \(Q\) the merging scale, \(L=\mathbf{1}_{k<Q}\), and
\(I\) the indicator for a weak history. The following gates describe
the simple 0-to-1 transition away from boundaries, before any
subsequent radiation.

| Matching choice | 0-jet real record | 1-jet Born record |
| --- | --- | --- |
| Native | \((1-I)L\) | \(1-(1-I)L\) |
| Ordinary | \(L\) | \(1-L\) |

These gates add to unity in each row. Using ordinary matching for
the 0-jet input only counts the weak region below the scale twice.
In Δr the generated first emission already carries the hard label.
For Δ the first shower emission off a Born-like W has no such label.
Even with equal first-order shower and counterterm densities, a
term \(I L B K_{\rm PS}\) can survive in the comparison, where
\(B\) is the W Born weight and \(K_{\rm PS}\) the differential
first-emission kernel. It can be first order relative to inclusive W.
This example tests coverage at one emission. It does not prove a
logarithmic accuracy or assign the whole measured shift to that term.
See the [MadGraph7 description, §4.5](https://arxiv.org/pdf/2612.27381#page=111)
and the [original FxFx partition](https://arxiv.org/pdf/1209.6215#page=12).

## Validation

The direct-driver tests in `tests/unit_tests/various/test_fxfx_delta_shower.py`
exercise the options and label checks. With the test observer enabled,
set `MG5_FXFX_CSV` and optionally `MG5_FXFX_WEAK_CSV` to fresh paths.
The second file records the two early veto decisions on the same native
history for weak-labelled inputs. The auxiliary evaluation restores the
process record before the physical veto. This measurement uses momenta
at the early veto for newly accepted events. It cannot replace a full
shower rerun. A change in the veto can desynchronise the sequence of
random numbers even at identical initial seeds.

For a paired study, group repetitions by original hard record and
average their signed contributions before estimating the statistical
error. Preserve correlations between merging scales within a hard file.
Compare the two hard methods using their independent samples.
