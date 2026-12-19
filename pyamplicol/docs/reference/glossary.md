---
title: Glossary
parent: Reference
nav_order: 7
description: "One-line definitions of the terms the pyAmpliCol documentation uses."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Glossary
{: .no_toc }

The terms the guides use, in alphabetical order, each with the page that
explains it.

1. TOC
{:toc}

## A to C

**alias**
: A second name for a stored process with its particles reordered within each side (`ProcessAlias`). [Processes](../user/processes.md)

**arbitrary precision**
: Evaluation with a chosen number of decimal digits (`arithmetic="arbitrary"`, `precision=`). [Numerical stability](../user/one-loop-stability.md)

**artifact**
: The directory `pyamplicol generate` writes and every interface loads: one model, one or more processes, ready to evaluate. [Process artifacts and portability](../user/artifacts-and-portability.md)

**best-effort value**
: The value of a one-loop point that no configured method accepted, from an evaluation without the backends' checks, returned with its refusal and an uncertainty under the status `"best-effort"`. [Numerical stability](../user/one-loop-stability.md#best-effort-values-of-refused-points)

**binary64**
: IEEE-754 double precision, the default arithmetic. [Evaluating matrix elements](../user/runtime-and-selectors.md#precision)

**Born-interfered**
: A one-loop process with a tree-level amplitude, whose result is the virtual correction; the contrast is a loop-induced process. [One-loop matrix elements](../user/one-loop.md)

**built-in models**
: The Standard Model and the scalar HEFT model written into pyAmpliCol (`built-in-sm`, `built-in-sm-heft`), shipped with prepared kernels. [Models](../user/models.md)

**Catani's operator**
: The universal prediction of the infrared poles of a one-loop QCD (and QED) amplitude; `check` compares the computed poles with it. [One-loop matrix elements](../user/one-loop.md)

**color accuracy**
: Which part of the color sum an artifact computes (`lc`, `nlc`, `full`, `strict-lc`, `strict-nlc`), fixed at generation. [Color](../user/color.md)

**color connection**
: An ordered list of `EmitGluon` and `SplitGluon` steps applied to an amplitude in a color correlation. [Correlation and color conventions](correlation-conventions.md#color-connections)

**color flow**
: One color ordering of a leading-color result, named by its word (`flow:2,4,3,1`); the flows sum to the LC total. [Color](../user/color.md)

**color sector**
: A numbered part of an artifact's leading-color plan, which generation can select (`selected_color_sector_ids`) or cap (`max_color_sectors`); a color flow is selected at evaluation instead. [Run card](../user/configuration.md#processes-and-multiparticles)

**compiled model**
: The normalized, machine-independent form of a model (`.pyAmplicol-model.json`), written by `pyamplicol model compile`. [Models](../user/models.md)

**complete coverage**
: An artifact that keeps every helicity and color flow of its process, so that any of them can be selected at evaluation; `inspect` shows it as `complete`. [Quick start: tree level](../user/quick-start.md)

**complex-mass scheme**
: Unstable particles propagate with complex masses $$\sqrt{m^2 - i m \Gamma}$$ and the couplings become complex; needed for resonances at one loop. [One-loop matrix elements](../user/one-loop.md#complex-mass-scheme)

**correlation**
: A matrix element with color charges inserted between the amplitude and its conjugate (color correlation) or with a polarization replaced by a chosen vector (spin correlation). [Spin and color correlations](../user/correlations.md)

**counterterm (UV, $$R_2$$)**
: The ultraviolet and rational counterterm vertices a one-loop UFO model provides. [One-loop matrix elements](../user/one-loop.md)

**coupling-order policy**
: `minimal` (the lowest orders, by the model's hierarchy) or `explicit` (every order within the limits). [Processes](../user/processes.md)

## D to K

**DDM basis**
: The Del Duca–Dixon–Maltoni basis of $$(n-2)!$$ gluon orderings that the FFT contraction uses for Yang–Mills trees. [Color](../user/color.md#fft-contraction)

**double-double**
: Arithmetic with two binary64 numbers per value, about 32 digits. [Numerical stability](../user/one-loop-stability.md#make-a-value-more-accurate)

**effective configuration**
: The settings a command really uses, after defaults, run card, options, `--set` overrides and adjustments (`pyamplicol config resolve`). [Run card](../user/configuration.md)

**evaluator backend**
: How the expressions of an artifact become machine code: JIT, C++ or assembly. [Execution modes and backends](../user/generation-modes-and-evaluators.md)

**execution mode**
: How an artifact organizes its work: recurrence, compiled, on-the-fly or eager (deprecated). [Execution modes and backends](../user/generation-modes-and-evaluators.md)

**FFT contraction**
: The exact color sum computed by a Fourier transform over permutations instead of the color matrix. [Color](../user/color.md#fft-contraction)

**fixed parameter**
: A model parameter made a constant of a one-loop artifact at generation (`[loop.preparation] fixed_parameters`). [One-loop matrix elements](../user/one-loop.md)

**flavor-blind generation**
: Generating one representative per class of subprocesses related by a flavor relabeling, and recording the others as members. [Process grouping](../user/process-grouping.md#flavor-blind-generation)

**graded output**
: A value split by power of $$N_c$$ (`evaluate_graded`): strict accuracies, or full color with `color.graded = true`. [Color](../user/color.md#graded-output)

**helicity ID**
: The name of one helicity configuration, one helicity per particle (`h:-1,+1,...`), or the runtime's short form (`h5`). [Evaluating matrix elements](../user/runtime-and-selectors.md)

**kinematics improvement**
: Moving an input point onto exact momentum conservation and exact mass shells before it is evaluated above binary64. [Numerical stability](../user/one-loop-stability.md#kinematics-improvement)

## L to O

**lane**
: One loop family and one Laurent coefficient of one point, the unit the reduction accepts or refuses. [Numerical stability](../user/one-loop-stability.md#lane-rescue)

**lane rescue**
: The reduction of a refused lane again in double-double, then at 500 digits. [Numerical stability](../user/one-loop-stability.md#lane-rescue)

**Laurent coefficients**
: The finite part, the single pole and the double pole of a one-loop value in the dimensional regulator $$\epsilon$$. [One-loop matrix elements](../user/one-loop.md#what-a-result-contains)

**LC flow layout**
: How a leading-color artifact stores its recursion: fast for one flow summed over helicities (`topology-replay`) or for all flows at one helicity (`all-flow-union`). [Color](../user/color.md#leading-color-flow-layouts)

**leading color (LC)**
: The color accuracy that keeps the terms of order $$N_c^P$$, $$N_c^P$$ the highest power of the color matrix; at tree level the amplitudes keep their values at $$N_c = 3$$. [Color](../user/color.md)

**loop-induced process**
: A process without a tree-level amplitude; its leading matrix element is $$\lvert \mathcal{M}^{(1)} \rvert^2$$ (`[noborn=QCD]`). [One-loop matrix elements](../user/one-loop.md)

**multiparticle**
: A named list of particles (`p`, `j`, `all`), as MadGraph's `define`. [Processes](../user/processes.md#multiparticles)

**next-to-leading color (NLC)**
: The color accuracy that keeps the powers of $$N_c$$ down to $$N_c^{P-2}$$; with quark lines, the exact coefficient of every color-matrix entry that reaches that order. [Color](../user/color.md)

**on-the-fly (OTF)**
: An execution mode that stores a compact description and builds the evaluation of a selection at its first use (the warm-up). [Execution modes and backends](../user/generation-modes-and-evaluators.md)

## P to R

**particle veto**
: Removing a particle from the Born, the loops and the counterterms of a one-loop request (MadGraph's `/ x`). [One-loop matrix elements](../user/one-loop.md#particle-vetoes-at-one-loop)

**pole selection**
: The poles a one-loop call returns (`poles=`): those of the renormalized virtual (`"all"`), none (`"none"`), the UV poles of the bare loops (`"uv"`) or the IR poles of the renormalized virtual (`"ir"`). [One-loop matrix elements](../user/one-loop.md#ultraviolet-and-infrared-poles)

**prepared model**
: A compiled model with compiled kernels for one evaluator backend (`.pyamplicol-model`), needed by the recurrence, on-the-fly and eager modes for a JSON or UFO model. [Models](../user/models.md#prepared-models)

**process group, member**
: Subprocesses whose matrix elements are equal up to a factor and a reordering of particles; one representative is generated, the members are evaluated through it. [Process grouping](../user/process-grouping.md)

**real on-shell scheme**
: The default one-loop mass scheme: real masses, no widths in the tree-level currents, counterterms renormalizing the real masses. [One-loop matrix elements](../user/one-loop.md#widths-and-the-mass-scheme)

**reduction backend**
: The library that reduces one-loop numerators to master integrals: NinjaRS or TIRust; `"auto"` chooses per process. [Numerical stability](../user/one-loop-stability.md#reduction-backend)

**refusal (key)**
: A typed error for a request pyAmpliCol does not serve correctly, named by a short key (`coloured-width`) and given with a remedy. [Refusals and errors](refusals-and-errors.md)

**representative**
: The generated subprocess of a process group, which serves its members. (A stored process also serves every channel that differs from it only by the order of the incoming or of the outgoing particles: [Processes](../user/processes.md).) [Process grouping](../user/process-grouping.md)

**rescue policy**
: A ladder of precision levels that evaluates again the points whose accuracy estimate misses a target (Python only, `VirtualRescuePolicy`). [Numerical stability](../user/one-loop-stability.md#rescue-policy)

**resolved evaluation**
: The values per helicity and color flow (or color component), whose sum is the total. [Evaluating matrix elements](../user/runtime-and-selectors.md)

**restricted mode**
: Symbolica without a valid license: one process, one thread. pyAmpliCol's own package key avoids it for pyAmpliCol's calls. [Symbolica and licensing](../user/symbolica-and-licensing.md)

**restriction card**
: MadGraph's `restrict_<name>.dat` (or `.json`), which fixes parameter values of a UFO model; couplings that vanish at those values are removed. [Models](../user/models.md)

**run card**
: The TOML file with the settings of a command; `pyamplicol CARD.toml` runs it. A card with only an `[evaluation]` table is a runtime-options file. [Run card](../user/configuration.md)

**runtime-options file**
: A run card with only an `[evaluation]` table, read by `Runtime.load(options=...)`, `evaluate --card` and the native interfaces. [Run card](../user/configuration.md#runtime-options)

**Rusticol**
: The native runtime of pyAmpliCol, written in Rust, which every interface uses to evaluate an artifact. [How pyAmpliCol works](../user/architecture-overview.md)

## S to Z

**specialization guard**
: A model parameter that an artifact holds at its generation value, because generation dropped a term there; changing it is refused. [Evaluating matrix elements](../user/runtime-and-selectors.md#parameter-changes-an-artifact-refuses)

**squared coupling order (sector)**
: The powers of each coupling in a term of the squared amplitude, e.g. $$\alpha_s^3 \alpha^2$$ (`QCD^6 QED^4` in the output); one-loop results are returned per sector, never summed. [Processes](../user/processes.md#squared-order-sector-selection)

**stability checks**
: Further evaluations of a point in a rotated frame, with the reduction reversed or rescaled; their deviation is the accuracy estimate. [Numerical stability](../user/one-loop-stability.md#ask-for-an-accuracy-estimate)

**stable ID**
: The fixed name of a stored process (`p_p_to_z_j_j_3`), in its stored particle order; helicities and color flows have IDs of their own (`h:...`, `flow:...`). [Processes](../user/processes.md#process-ids)

**strict LC, strict NLC**
: The leading degree, or three leading degrees, of the formal $$1/N_c$$ expansion of the whole squared amplitude (tree level). [Correlation and color conventions](correlation-conventions.md#strict-lc-and-nlc)

**SymJIT**
: The just-in-time compiler that turns the kernels of a JIT artifact into machine code when the artifact is loaded. [Execution modes and backends](../user/generation-modes-and-evaluators.md)

**tagged photon**
: An external photon that couples with $$\alpha(0)$$ (MadGraph's `!a!`). [One-loop matrix elements](../user/one-loop.md#external-photons-alpha0-per-leg)

**target (artifact)**
: The platforms an artifact's native code runs on; `portable-64le` loads on any supported 64-bit little-endian host. [Process artifacts and portability](../user/artifacts-and-portability.md)

**UMAMI**
: The shared-library interface of matrix elements that MadSpace loads; every tree-level artifact carries a provider. [UMAMI and MadSpace](../user/umami-api.md)

**uncertified**
: A one-loop value returned with the status `"success"` whose accuracy is not established, for example a point off its mass shells. [Numerical stability](../user/one-loop-stability.md#ask-for-an-accuracy-estimate)

**unchecked timing mode**
: One-loop evaluation without the backends' acceptance checks, for timing only (`reduction_unchecked=True`). [Numerical stability](../user/one-loop-stability.md#unchecked-timing-mode)

**virtual correction**
: The one-loop amplitude interfered with the tree-level one, $$2\,\mathrm{Re}\,\langle \mathcal{M}^{(0)} \vert \mathcal{M}^{(1)} \rangle$$, renormalized. [One-loop matrix elements](../user/one-loop.md)

**warm-up**
: The first evaluation, or an explicit one-point call, that builds what an on-the-fly artifact needs to evaluate a selection. [Execution modes and backends](../user/generation-modes-and-evaluators.md#explicit-otf-warm-up)
