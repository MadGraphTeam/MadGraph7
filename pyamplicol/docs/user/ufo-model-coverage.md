---
title: UFO model coverage
parent: Reference
nav_order: 4
description: "What a UFO or JSON model may contain for pyAmpliCol: each feature as supported, conditional, experimental, rejected or ignored, with the diagnostic codes of model inspection."
---
<!-- SPDX-License-Identifier: 0BSD -->
# UFO model coverage
{: .no_toc }

This page lists what a UFO model, or a model serialized as JSON, may contain
for pyAmpliCol, and what happens to every feature it does not accept.

1. TOC
{:toc}

How to choose, restrict and compile a model is on [Models](models.md).
Refusals of one-loop requests, with their keys and remedies, are on
[Refusals and errors](../reference/refusals-and-errors.md). To see what
pyAmpliCol reports for your own model, inspect it:

```sh
pyamplicol model inspect loop_sm
```

The rows `supported` (`yes` or `no`) and `issues` (the diagnostic codes
below, or `none`) of its table say whether the model can generate.

A UFO directory is imported as Python code with your privileges. Load only
models you trust, and prefer the JSON form for automated pipelines.
{: .warning }

Each feature below carries one status:

| Status | Meaning |
| --- | --- |
| supported | accepted without further condition |
| conditional | accepted when the stated condition holds, otherwise the stated diagnostic |
| experimental | accepted, but not validated against a reference |
| rejected | refused with the stated diagnostic |
| ignored | loads without error, but never affects an amplitude |

## Summary

| Area | Supported | Rejected or restricted |
| --- | --- | --- |
| Input | UFO directories, serialized JSON, compiled models, prepared models | anything else |
| Fields | scalars, Dirac fermions, vectors, massless spin 2; massive spin 2 (experimental) | Majorana fermions, spin 3/2 and higher; ghosts and Goldstone bosons only as internal lines |
| Color | one SU(3) with $$N_c = 3$$: singlets, triplets, antitriplets, octets; colored external legs are triplet fermions or octet vectors | sextets, other groups, $$d^{abc}$$, $$\epsilon_{ijk}$$ and sextet tensors |
| Lorentz | `Identity`, `Gamma`, `Gamma5`, `ProjM`, `ProjP`, `Sigma`, `Metric`, `P`, `Epsilon`; `PSlash` in propagators | `C`, `IdentityL`, form factors, functions outside the registry |
| Three-point vertices | any spins, with color $$1$$, $$\delta$$, $$T^a$$ or $$f^{abc}$$ | $$d^{abc}$$; one- and two-point terms are ignored |
| Four-point vertices | color-singlet contacts; the $$ff$$ gauge contact; HEFT $$Hggg$$; one $$T^a$$ with a color-singlet leg | other colored contacts (four-fermion operators, $$\delta$$ couplings, $$d^{abc}$$) |
| Five points and more | color-singlet contacts of any valence; HEFT $$Hgggg$$ | every other colored contact |
| Propagators | standard scalar, Dirac, vector and spin-2 propagators with fixed widths; custom UFO propagators that lower exactly | complex masses at tree level; gauges other than Feynman (massless) and unitary (massive) |
| Parameters | external and internal, real or complex; the function registry; restriction cards; parameter cards at run time | custom function bodies; $$\epsilon$$-expanded values (the finite part is kept); counterterm vertices at tree level |
| Processes | $$2 \to n$$ and $$1 \to n$$ at tree level, LC, NLC and full color; one-loop and loop-induced requests on loop models | a tree-level request has no loop-induced channels |

## Preflight diagnostic codes

`pyamplicol model inspect` lists these codes for any model, even an
unsupported one. An error code makes the model unsupported: `model compile`,
`model processes` and generation refuse it. A warning does not.

| Code | Severity | Trigger |
| --- | --- | --- |
| `unsupported-spin` | error | a particle spin code other than $$-1$$, $$1$$, $$2$$, $$3$$, $$5$$ |
| `unsupported-color-representation` | error | a particle color code other than $$1$$, $$3$$, $$-3$$, $$8$$ |
| `majorana-fermion` | error | a spin-1/2 particle whose name equals its antiname |
| `form-factors` | error | the model declares a form factor |
| `function-arity` | error | a declared function with a registry name but another number of arguments |
| `unknown-functions` | error | a function outside the registry (and outside the UFO tensor names) in any parameter, coupling, propagator, Lorentz or color expression |
| `unsupported-contact-color-lowering` | error | a vertex with more than three legs whose color structure cannot be split into contact terms |
| `experimental-massive-spin-2` | warning | a spin-2 particle whose mass is not `ZERO` |

Some rejections happen when the model is compiled rather than at preflight.
They carry a `ValueError` message instead of a code; the tables below mark
them.

## Sources and loading

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Source kinds | supported | `built-in-sm`, `built-in-sm-heft`, a UFO directory with an `__init__.py`, a `.json` model in ufo-model-loader's schema, a compiled model `*.pyAmplicol-model.json`, or a prepared model `*.pyamplicol-model`. A directory without `__init__.py`, a missing path or unreadable JSON is a `ValueError`. |
| Built-in spelling | conditional | Write `built-in-sm`. The run-card reader also accepts `builtin_sm`; the Python model layer does not. |
| ufo-model-loader | conditional | External UFO and JSON models need the release of ufo-model-loader that is installed with pyAmpliCol; a development build of it is refused with a `RuntimeError`. Built-in models do not use it. |
| Required UFO attributes | conditional | `all_orders`, `all_parameters`, `all_particles`, `all_lorentz`, `all_couplings` and `all_vertices` must exist. `all_propagators`, `all_functions`, `all_form_factors` and `all_CTparameters` are optional. |
| JSON schema | conditional | The file ends in `.json` and provides `name`, `restriction`, `orders`, `parameters`, `particles`, `propagators`, `lorentz_structures`, `couplings` and `vertex_rules`. |
| Loader errors | conditional | Errors raised inside ufo-model-loader (a missing restriction file, an external parameter without a value, malformed JSON) reach you as the loader's own Python exception, not as a `ModelError`. |
| Restriction by name | supported | `default` applies `restrict_default.dat` (UFO) or `restrict_default.json` (JSON) when present, else the model's values without pruning; `none` applies no card; any other name `<name>` needs `restrict_<name>.dat` or `restrict_<name>.json`. |
| Restriction by path | conditional | The file must be `restrict_<name>.dat` inside the UFO directory or `restrict_<name>.json` beside the JSON model; anything else is a `ValueError`. A path to `restrict_full.*` or `restrict_none.*` means no restriction. Prefer selecting restrictions by name. |
| Conflicting card entries | rejected | A restriction card that gives one SLHA entry two different values is refused (`restriction-card-entries`) at `model compile`, the dry run and generation. Of the shipped cards, only `restrict_parallel_test.dat` of `loop_qcd_qed_sm_Gmu` is refused. |
| What a restriction changes | supported | A card sets values of external parameters: `.dat` cards are SLHA parameter cards, `.json` cards map names to `[re, im]`. With `simplify = true` (the default), parameters set to zero become constants, and the couplings and vertices that vanish exactly at the card's values are removed. |
| Parameters behind a removed coupling | conditional | If a removed coupling depends on a parameter that stays adjustable (a factor `MT - 173` at `MT = 173`), the artifact refuses any later value that changes that parameter: generate again at the new value. |
| Restriction of built-in and compiled models | rejected | `restriction` and `simplify = false` apply to UFO and JSON sources only. `built-in-sm-heft` accepts a `restriction` naming one of the packaged SM's `restrict_<name>.json` cards (a name, not a path). |
| Compiled-model cache | supported | Compiled models are cached, keyed by everything that can change the result; editing the model, its restriction or the options compiles again ([Models](models.md)). |
| Dry run | conditional | `generate --dry-run` never compiles a UFO or JSON model, shipped ones included. Compile or inspect the model first, else the dry run fails and says so. |
| Compiled and prepared models | conditional | Tied to the format numbers of the pyAmpliCol build that wrote them. A prepared model is checked member by member at every load; one with other format numbers is refused: run `pyamplicol model compile` again. |
| Parameter card | supported | `CompiledModel.write_parameter_card()` writes the adjustable external parameters as `{name: [re, im]}`. Parameters the restriction fixed to zero are absent and cannot be set. |
| Model commands | supported | `model inspect` loads even unsupported models and lists every issue; `model compile` and `model processes` refuse unsupported ones. |

## Particles

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Spin codes | supported | $$-1$$ (ghost), $$1$$ (scalar), $$2$$ (Dirac fermion), $$3$$ (vector), $$5$$ (spin 2); any other is `unsupported-spin`. |
| Spin 3/2 and higher | rejected | `unsupported-spin`. |
| Scalars | supported | propagator $$\tfrac{i}{p^2 - m^2 + i m \Gamma}$$. |
| Dirac fermions | supported | particle and antiparticle must be distinct; standard massive or massless Dirac propagator. |
| Massless fermions | conditional | Treated as two-component Weyl spinors when the mass is literally `ZERO`, or an internal parameter equal to zero, and the propagator is the loader's default. An external mass parameter that only defaults to zero keeps four-component currents. |
| Massive–massless fermion lines | conditional | A line that a vertex with a single chiral projector takes from a massive to a massless fermion (every SM $$W$$ vertex, $$Z \to \nu\bar\nu$$, a chiral Yukawa coupling) is served at tree level and at one loop. A vertex with both chiral projections between a massive and a massless fermion is refused at tree level when it reaches a massless external fermion (`dirac-weyl-closure`). |
| Majorana fermions | rejected | `majorana-fermion` when the name equals the antiname; fermion-number-violating flow is not implemented. |
| Vectors | supported | Massless vectors take helicities $$\pm 1$$ and Feynman gauge; massive ones $$-1, 0, +1$$ and unitary gauge, decided from the restricted mass at compile time. |
| Massless spin 2 | supported | helicities $$\pm 2$$, de Donder propagator. A model without its own spin-2 propagator must define the parameter `dim` that the loader's default uses. |
| Massive spin 2 | experimental | `experimental-massive-spin-2`. The Fierz–Pauli propagator and five helicities are implemented, but only the propagator is tested. The model must declare its own propagator. |
| Ghosts | ignored | A particle with a nonzero ghost number loads but is never external, enters no current and has no propagator. |
| Spin $$-1$$ without ghost number | rejected | Its propagator is undefined; preparing the model fails when it is needed. |
| Color codes | supported | $$1$$, $$3$$, $$-3$$, $$8$$, always SU(3) with $$N_c = 3$$; anything else is `unsupported-color-representation`. |
| Colored external states | conditional | A colored external leg must be a triplet or antitriplet fermion or an octet vector. A process that names a colored scalar, an octet fermion or a colored tensor is refused (`ValueError`). |
| Particles a process may name | supported | positive spin, zero ghost number, not a Goldstone boson, propagating, not an auxiliary. Names match exactly, then without case when the match is unique. |
| Particle identity | supported | The antiname must exist and be reciprocal; names and PDG codes are unique; a pair of distinct particles has opposite PDG codes; self-conjugate particles are neutral. |
| Mass | conditional | `ZERO` or a model parameter. Whether a particle is massless or massive (helicities, gauge, Weyl spinors) is fixed at compile time from the restricted value; a parameter card at run time cannot change it. |
| Complex masses and widths | rejected | Mass and width values are real. One-loop requests offer the complex-mass scheme with real inputs ([One-loop matrix elements](one-loop.md)). |
| Width | supported | `ZERO` or a parameter; it enters only the fixed-width denominator of massive propagators and can be changed at run time. |
| Goldstone bosons | conditional | Must be propagating scalars. Each is matched to the unique massive vector of equal color, quantum numbers and mass, and absorbed into its unitary-gauge propagator. An ambiguous match is an error; an unmatched Goldstone boson stays an internal scalar. |
| Non-propagating particles | supported | They cannot be external but are compiled normally. |
| Electric charge | supported | Recorded only; charge conservation is not checked with it. |
| Other attributes | ignored | `texname`, `antitexname`, `line`, `counterterm` (at tree level), `LeptonNumber` and `Y`. |
| Custom propagator | conditional | A particle whose propagator differs from the loader's default is used as written, and loses the Weyl spinors and the Goldstone absorption. |

## Parameters, couplings and functions

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Parameter nature | supported | `external` (an input) or `internal` (substituted symbolically); the frequent typo `interal` is corrected; anything else fails in the loader. |
| Parameter type | supported | `real` or `complex`. Complex external parameters are set as `[re, im]`; a real parameter never takes an imaginary part. |
| External values | conditional | Every external parameter needs a value in the model or in the selected restriction card. |
| Expression syntax | conditional | Standard UFO spellings only: `cmath.sqrt`, `cmath.pi` or `pi`, `cmath.sin`, `cmath.cos`, `cmath.asin`, `cmath.acos`, `complex(x, y)`, `complexconjugate`, `cond`, `Theta`, `reglog`, bare `exp`, `log`, `tan`, `atan`, and `**`. Other `cmath.` calls (`cmath.log`, `cmath.exp`, `cmath.tan`) fail to load. |
| Scientific notation | rejected | Inside an expression, `1.5e-3*x` fails in the loader and `15e-4*x` is a `ModelError` asking for rationals. Write `0.0015*x` or a fraction. |
| Rational exponents | supported | `x**0.5` is evaluated exactly as $$x^{1/2}$$. |
| Parameter dependencies | supported | Internal parameters may refer to each other in any order; cycles are rejected. |
| Function registry | conditional | One argument: `Theta`, `abs`, `acos`, `acosh`, `acsc`, `asec`, `asin`, `asinh`, `atan`, `atanh`, `complexconjugate`, `conj`, `cos`, `cosh`, `csc`, `exp`, `im`, `log`, `log10`, `re`, `reglog`, `reglogm`, `reglogp`, `sec`, `sin`, `sinh`, `sqrt`, `tan`, `tanh`. Two: `complex`, `pow`. Three: `cond`, `if`. For the counterterms of the QCD+QED loop models also `arg`, `regsqrt`, two-argument `recms`, `crecms` and three-argument `grreglog`. Anything else is `unknown-functions`. |
| Functions that pass preflight only | conditional | `log10` and `pow` pass preflight, but a parameter using them fails in the loader. `re`, `im`, `reglogp` and `reglogm` have no tree-level evaluator: a tree parameter using them fails when evaluated (one-loop counterterms evaluate them). |
| Declared functions | conditional | A declared `Function` must have a registry name and arity (`function-arity` otherwise); its body is ignored in favor of the built-in meaning. |
| Constants | conditional | `pi` stays exact until evaluation; `complex(0, 1)` is the exact imaginary unit; a bare `I` symbol is not supported. |
| $$\epsilon$$-expanded values | ignored at tree level | Dictionary-valued parameters and couplings keep only their $$\epsilon^0$$ entry, with one warning from the loader. |
| Counterterms and decays | ignored at tree level | Counterterm parameters are ordinary parameters, counterterm vertices are dropped, the decays block is never read. |
| Couplings | supported | Any expression in the parameters, any number of coupling-order names. |
| Coupling matrix of a vertex | supported | One row per color structure, one column per Lorentz structure; `None` entries are skipped; each cell is its own term. |
| Coupling orders | conditional | `hierarchy` weights the default `minimal` policy. An `expansion_order` below 99 caps that order per amplitude under that policy, as in MadGraph; an explicit `max_coupling_orders` entry overrides it. Undeclared order names have weight 1. |
| Coupling-order policies | supported | `minimal` (default) keeps the lowest weighted order; `explicit` applies only `--max-coupling-order NAME=N`, and does not detect a misspelled name. |
| Parameters at run time | supported | Flat JSON objects of finite real or `[re, im]` values, through `--model-parameters`, `Runtime.load(model_parameters=...)` or `set_model_parameters`; an invalid batch leaves the runtime unchanged ([Evaluating matrix elements](runtime-and-selectors.md)). |
| Which parameters can change | conditional | Only external parameters that survive the restriction; derived parameters and couplings are recomputed. In recurrence mode an external parameter the process never uses may be refused as unused. |
| Masses and widths at run time | conditional | They can change, but a particle cannot switch between massless and massive without generating again; setting a massive particle's mass to zero at run time is not guarded. |
| Precision | supported | Model constants are kept exact. Binary64 evaluations convert the values you pass; higher-precision, correlated and one-loop evaluations in Python take exact decimals. |

## Lorentz structures and vertices

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Tensor names | supported | `Identity(i, j)`, `Gamma(mu, i, j)`, `Gamma5(i, j)`, `ProjM(i, j)`, `ProjP(i, j)`, `Sigma(mu, nu, i, j)`, `Metric(mu, nu)`, `P(mu, k)` with the UFO conventions; `PSlash(i, j)` only in its two-argument propagator form. |
| Levi-Civita tensor | conditional | `Epsilon(mu, nu, rho, sigma)` becomes the four-index tensor with ALOHA's convention, $$\epsilon^{0123} = -1$$, in every model. Validated against MadLoop on the axial R2 vertices of `loop_sm`; on other tree vertices (a pseudoscalar coupling to two gluons) it is experimental. |
| Other tensor names | rejected | `EpsilonBar`, `C`, `IdentityL`, three-argument `PSlash`, and an accepted name with the wrong number of arguments fail compilation: `ValueError: ... contains unsupported UFO tensors`. |
| Form factors | rejected | `form-factors`. |
| `Sigma` | experimental | Expanded as $$\tfrac{i}{2}(\gamma^\mu\gamma^\nu - \gamma^\nu\gamma^\mu)$$; vertices using it are not validated against a reference. |
| Chiral structures | supported | `ProjM`, `ProjP` and `Gamma5`, validated with the packaged Standard Model. |
| Index conventions | conditional | One-based leg indices, the `1000*component + leg` notation of spin-2 fields and negative dummy indices are accepted; inconsistent indices are a `ValueError`. |
| Several structures per vertex | supported | Any number of color and Lorentz structures, through the coupling matrix. |
| Three-point vertices | supported | Any combination of scalars, Dirac fermions, vectors and spin-2 fields, with or without momenta, with color $$1$$, $$\delta$$, $$T^a$$ or $$f^{abc}$$. |
| One- and two-point terms | ignored | Tadpole and two-point mixing vertices are dropped without a warning. |
| Four-point color-singlet contacts | supported | With or without momenta. |
| Four-point gauge contacts | conditional | Accepted when written as a number times `f(a, b, x) * f(x, c, d)` with one shared adjoint index and no momenta; otherwise `unsupported-contact-color-lowering`. |
| One generator with a singlet leg | supported | A four-point contact whose color is one `T(a, i, j)` (times a number) and whose fourth leg is a color singlet; validated against MadLoop as the $$q\bar q g X_0$$ R2 counterterm of HC_NLO_X0. |
| Other colored four-point contacts | rejected | Four-fermion operators, $$\delta$$ couplings to singlets, $$d^{abc}$$, and single-$$f$$ shapes outside the HEFT family: `unsupported-contact-color-lowering`. |
| Higher-point color-singlet contacts | supported | Any valence, with or without momenta. |
| Scalar HEFT contacts | conditional | Four-point $$(8, 8, 8, 1)$$ with color exactly `f(i, j, k)`, and five-point $$(8, 8, 8, 8, 1)$$ with color exactly `f(...) * f(...)` sharing one index, without a number in the color string. Counterterm vertices may also pair the four adjoint legs as `Identity(a, b) * Identity(c, d)` (a rational factor allowed). |
| Other colored contacts with five legs or more | rejected | `unsupported-contact-color-lowering`. |
| Four-fermion contacts | experimental | Not refused at compile time but not validated: treat them as unsupported. |
| Counterterm and loop vertices | ignored at tree level | A tree-level request uses tree vertices only; one-loop requests read the counterterm vertices, their `type` and `loop_particles` ([One-loop requests](#one-loop-requests)). |
| Ghost vertices | ignored | Compiled, never used. |
| Custom propagator tensors | conditional | The vertex tensor names plus `PSlash(i, j)`, `P(1)` and `P(1)^2` for the momentum of the line. |

## Color structures and color accuracy

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Color group | rejected | One SU(3) with $$N_c = 3$$; a second group, or SU($$N$$) with $$N \neq 3$$, cannot be represented. |
| `1` | conditional | Accepted on a vertex whose legs are all color neutral; rejected on a vertex with colored legs. |
| `Identity(i, j)` | conditional | Both indices point at colored legs of dual (or equal adjoint) representations. |
| `T(a, i, j)` | supported | Index order: adjoint, fundamental, antifundamental. |
| `f(a, b, c)` | supported | Three adjoint legs or dummies; a product of two `f` is the four-point gauge structure. |
| `d(a, b, c)` | rejected | Recognized, then refused at compilation. |
| `Epsilon`, `EpsilonBar`, `K6`, `K6Bar`, `T6` | rejected | Pass the preflight name check, then fail compilation: `ValueError: color expression contains unsupported UFO tensors`. |
| Three-point color | conditional | Every three-point color structure must be proportional to $$1$$, $$\delta$$, $$T^a$$ or $$f^{abc}$$, with legs of matching representations; any constant factor. |
| Color accuracies | supported | LC, NLC and full color, and for trees strict LC and strict NLC, for every accepted model ([Color](color.md)). |
| NLC and full-color weights | supported | Exact for any number of quark lines and gluons. |
| Color-charge balance | conditional | After crossing, fundamental and antifundamental legs must balance; otherwise the process has no color plan. |
| Truncated color sectors | conditional | `process.max_color_sectors` gives a partial sum with direct contraction, which on-the-fly mode, the FFT contraction and correlations refuse. |
| Color-flow selection | conditional | LC artifacts only; NLC and full-color artifacts have one contracted color entry per helicity. |
| `all-flow-union` layout | conditional | LC only, with complete coverage. |
| FFT contraction | conditional | By default (`contraction = "auto"`) NLC and full color try the FFT in recurrence and on-the-fly modes and fall back to direct contraction where a plan does not admit it; forcing the FFT keeps the refusal. Details on [Color](color.md). |
| Shared-trace optimization | conditional | Applied only to pure gauge-boson processes whose Yang–Mills structure the model provably has; results are exact either way. |
| Correlations | conditional | Representations $$1$$, $$3$$, $$-3$$, $$8$$, from complete full-color plans in compiled execution ([Spin and color correlations](correlations.md)). |

## Propagators and gauge

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Default or custom | supported | A UFO propagator counts as custom only if it differs from the loader's default for that particle. |
| Massless vectors | supported | Feynman gauge, $$-i g^{\mu\nu}/p^2$$. |
| Massive vectors | supported | Unitary gauge with a fixed-width denominator; matched Goldstone bosons are absorbed. |
| Massive vectors in Feynman gauge | not available at tree level | No such propagator is built in; a custom massive-vector propagator in the UFO is used as written. One-loop requests take 't Hooft–Feynman gauge from the model ([One-loop requests](#one-loop-requests)). |
| Massless spin 2 | supported | de Donder propagator with the dimension parameter `dim` (default 4). |
| Massive spin 2 | experimental | Fierz–Pauli propagator, with `experimental-massive-spin-2`. |
| Widths | supported | Fixed-width Breit–Wigner denominators; zero widths are fine; complex masses are rejected at tree level. |
| Mass class | conditional | Fixed by the restriction at generation; parameter cards change values within it. |
| Custom propagators | conditional | Numerator and denominator are both defined, use only accepted tensors and registered functions, and lower exactly to the particle's number of components; no gauge conversion is applied. They switch off the Weyl spinors, the auxiliary currents of spin 2, and the Goldstone absorption of that particle. |
| Custom propagator coverage | conditional | Supported in every execution mode, but not tested end to end. |
| Ghost propagators | ignored | Ghosts never propagate in tree amplitudes. |
| Gauge choice | not available | No option selects a gauge; supply the propagator in the UFO for another choice. |
| Contact auxiliaries | supported | The auxiliary currents of split contact vertices have no propagator and no pole. |

## Process-level scope with a generic model

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Models at generation | supported | Any accepted source; restriction and simplification apply only when compiling from UFO or JSON. |
| Preflight gate | rejected | A model with an error code can neither generate nor list processes. |
| Process shape | supported | `a b > c d ...` (at least one outgoing particle) or the decay `a > b c ...` (at least two); several requests may share one line, separated by a vertical bar. |
| Processes without a tree-level diagram | conditional | Inside a multiparticle request such a channel is skipped with a warning. Alone, or when no member has a diagram, it is refused: `NoTreeDiagramError`, or `RequestFilterError` when the request's own limits remove every diagram. A one-loop request serves it as a loop-induced process. |
| Multiparticle labels | conditional | `all` always exists; `p` and `j` only when the model has massless triplet fermions or octet vectors; define your own labels otherwise. |
| Repeated particles | conditional | Write `3*g`; the built-in model's shorthands `3g` and `[d g]` are not understood with a generic model. |
| `flavor_scheme` | ignored | No effect on generic models; use multiparticle labels. |
| `max_quark_lines` | supported | Bounds the number of external quark–antiquark pairs per subprocess, in every mode, at tree level and one loop. With a UFO model the kept channels keep their process IDs; the built-in model numbers only what it keeps. A request it empties is refused with `RequestFilterError`. |
| Permutations | supported | One generated process serves every reordering within the incoming and within the outgoing particles ([Processes](processes.md)). |
| Basis reductions | conditional | Applied only to pure Yang–Mills gluon processes whose structure the model provably has; otherwise the full exact basis is used. |
| Execution modes | conditional | `compiled` works from a UFO or JSON model directly. `recurrence` (what `auto` chooses for a tree-level request), `on-the-fly` and `eager` need a prepared model: `pyamplicol model compile MODEL out.pyamplicol-model --backend jit` ([Execution modes and backends](generation-modes-and-evaluators.md)). |
| Settings fixed by a prepared model | conditional | A prepared model fixes the backend and the code-shaping settings; other run-card values are overridden with a warning. |
| Evaluator backends | supported | `jit`, `asm` and `cpp` for compiled mode; only JIT artifacts support arbitrary precision. |
| Precision | conditional | `precision=16` needs no Symbolica; higher precision needs Symbolica and a JIT recurrence, compiled or eager artifact, never on-the-fly. |
| Symbolica | supported | Generation from any model needs Symbolica; binary64 evaluation of a finished artifact does not, with a few exceptions ([Symbolica and licensing](symbolica-and-licensing.md)). |
| Helicity selection | supported | Any generated helicity, by its ID, at every accuracy and in every mode. |
| On-the-fly mode | conditional | Keeps every selector for run time; binary64 only; needs a one-point warm-up. |
| Correlations | conditional | Compiled generation over the complete color plan, at LC, NLC, full or strict color; spin vectors on vector legs only. |
| Numerical current reuse | conditional | Off by default; `--numerical-current-reuse` turns it on for compiled, eager and recurrence generation. |
| Decays | supported | A $$1 \to n$$ request is averaged over the helicities and colors of the decaying particle. One-loop decays are served too ([One-loop matrix elements](one-loop.md)). |

## One-loop requests

A one-loop request reads what a tree-level request ignores: the counterterm
vertices with their `type` and `loop_particles`, the R2 vertices, the loop
content of each coupling order, and the counterterm parameters. The model
needs a loop declaration, which the shipped loop models carry
([One-loop matrix elements](one-loop.md)). Every refusal below is listed with
its remedy on [Refusals and errors](../reference/refusals-and-errors.md#one-loop-requests-model-and-process).

| Feature | Status | Condition and consequence |
| --- | --- | --- |
| Loop declaration | conditional | `loop_sm`, `loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu` are recognized; any other model, or a modified copy, needs a loop declaration, a `[loop.model]` table in the run card (`loop-model-declaration`). A compiled model without its UFO source cannot serve one-loop requests (`tree-only-model`). |
| Python-2 UFO | rejected | `ufo-python2`; convert the model with MG5_aMC, or select the shipped copy by name. |
| Values written after their constructors | rejected | `ufo-value-writes`: module-level writes such as `X.value[k] += '...'`. The shipped `loop_qcd_qed_sm_Gmu` has them folded into the constructors. |
| Particle counterterm keys | conditional | A `particle.counterterm` key holds one power per coupling order, then the loop-group index; extra trailing zero powers are read by position, as MG5_aMC does. Fewer powers than orders, or nonzero powers past them: `ufo-counterterm-keys`. |
| Lorentz slots | conditional | A vertex that references a constant scalar tensor with fewer slots than particles (`loop_sm`'s `V_1001` with `SSS1`) is repaired to the model's unique tensor of the right slots and recorded; any other mismatch is `lorentz-slot-arity` when a request reaches the vertex. |
| Antiparticles | conditional | A particle and its antiparticle must agree in spin, mass, width, propagation, color, charges and PDG sign (`antiparticle-metadata`). The Goldstone flag that MG5_aMC's electroweak loop models lose on `G-` is repaired first. |
| Majorana fermions, multi-fermion contacts | rejected | `majorana-fermion`, `multi-fermion-contact`, when the model is prepared. |
| Fermion lines changing color | rejected | `fermion-line-representation`: a vertex joining a colored and a color-singlet fermion (a leptoquark) that the request can use. |
| Gauge | conditional | Loops without massive vectors keep the compiled gauge. When massive vectors can run in the loops, the model must declare gauge 1 ('t Hooft–Feynman), as MG5_aMC's loop models do, and be compiled from its source (`feynman-gauge`). |
| Helper functions | conditional | A helper in `function_library.py` must be one literal expression of numbers, parameters, arithmetic, conditional expressions and `cmath` or `math` functions (`model-helper`). |
| Widths | conditional | In the default real on-shell scheme, colored particles in tree currents need zero widths, and so does every particle of an electroweak request (`coloured-width`, `electroweak-width`). The complex-mass scheme takes real mass and width inputs and refuses models outside its assumptions (the keys starting with `cms-`). |
| Counterterms that change form | conditional | A `cond` or `reglog` in a counterterm is taken on its nonzero side; a card, a run-time value or a scale that makes it vanish is refused (`counterterm-parameter-branch`). |
| HC_NLO_X0 | conditional | QCD corrections at full color with `r2_strategy = "model"` and a `[loop.model]` declaration, validated against MadLoop. Give every external parameter explicitly: its restriction cards hold placeholder values. It declares unitary gauge only, so electroweak corrections are refused (`feynman-gauge`). |
| MG5_aMC process syntax | translated | `[QCD]`, `[virt=QCD]`, `[noborn=QCD]`, amplitude limits such as `QED=2`, `QCD^2==4` and `/ X` become run-card settings ([Processes](processes.md)); what is not served is `madloop-syntax`. |

## See also

- [Models](models.md): choosing, restricting, compiling and caching a model.
- [Refusals and errors](../reference/refusals-and-errors.md): every refusal key with its remedy.
- [One-loop matrix elements](one-loop.md): what a one-loop request needs and returns.
- [Run card](configuration.md): the settings named on this page.
