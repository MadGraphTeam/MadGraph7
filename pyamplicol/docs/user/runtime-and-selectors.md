---
title: Evaluating matrix elements
parent: Guides
nav_order: 6
description: "Load a process of an artifact and evaluate it: momenta, what the returned value contains, model parameters, helicity and color-flow selection, the split by coupling order, and precision."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Evaluating matrix elements

To evaluate a process, load it from an artifact (the generated process
directory) as a `Runtime` and pass it a batch of phase-space points; you get
one value per point. This page covers what every evaluation has in common,
at tree level and at one loop: the momenta, what the value contains, model
parameters, the selection of helicities and color flows, the split by
coupling order and the precision. What is specific to one loop (the
renormalization scale, the Laurent coefficients, accuracy controls) is on
[One-loop matrix elements](one-loop.md).

## Inspect before loading

`pyamplicol inspect` lists what an artifact holds without loading it: its
processes with their stable IDs, the model, the color accuracy, the helicity
and color coverage, the execution mode and the LC flow layout. The examples
of this page use an artifact of `u u~ > g g`:

```sh
pyamplicol generate "u u~ > g g" artifacts/uu_gg --model built-in-sm
pyamplicol inspect artifacts/uu_gg
pyamplicol inspect artifacts/uu_gg --process 'u u~ > g g' --json
```

`--process` narrows the view to one process, given by its stable ID or its
expression exactly as listed; `--json` gives a machine-readable inventory.
`--full-physics` loads the runtime and lists every helicity and color flow;
it is also needed to inspect a permuted expression or a member of a process
group. At high multiplicity that list can be very large.

## Load a process from Python

`Runtime.load` loads one process of an artifact. Name it with `process=`:
its stable ID, its expression, or the expression with the particles of each
side in another order. Without `process=`, the artifact's default process
is loaded (marked `*` by `inspect`).

```python
from pyamplicol import ModelSource, ProcessRequest, ProcessSet, Runtime, generate

two = ProcessSet(requests=(ProcessRequest.parse("u u~ > g g", name="uu_gg"),
                           ProcessRequest.parse("u u~ > d d~", name="uu_dd")))
generate(two, "artifacts/two", model=ModelSource.built_in_sm(), mode="replace")
runtime = Runtime.load("artifacts/two", process="u~ u > g g")
print(runtime.physics.process, runtime.physics.process_id)
# u~ u > g g uu_gg
```

The loaded runtime takes momenta, and reports helicities and color flows, in
the order of the expression you named, here `u~` first. How names,
permutations, aliases and process groups are matched is explained on
[Processes](processes.md) and [Process grouping](process-grouping.md).

## Momenta

Momenta come as a batch: one entry per phase-space point, one
`[E, px, py, pz]` per particle, in GeV, incoming particles first, in the
order of the loaded process. The metric is $$(+,-,-,-)$$. Components may be
numbers or `Decimal` values; `Decimal` keeps digits beyond binary64 when you
evaluate in higher [precision](#precision).

Momenta are physical. Every evaluation, native or exact, refuses a point
with an energy that is not finite and positive: a massless quark source
fed a negated momentum is the crossed state rather than zero. For
`evaluate_assignments`, energies are negative exactly on the template
slots that the requested assignment moves across the initial/final split
(its `momentum_signs`, -1 there), and one point may not request
assignments of different crossings. A crossed assignment takes
`q[r] = momentum_signs[r] * p_member[permutation[r]]`; its helicity
axis stays the template's, and the member's helicity on leg
`permutation[r]` is `helicity_signs[r]` times the template's on slot `r`.
The binary64 kinematics improvement refuses crossed assignments.

The command line reads the same layout from a JSON file, here saved as
`points.json`:

```json
[[[500, 0, 0, 500], [500, 0, 0, -500], [500, 300, 0, 400], [500, -300, 0, -400]]]
```

```sh
pyamplicol evaluate artifacts/uu_gg --momenta points.json
```

```text
| point |         matrix element |
|     0 | +1.232055300241981e+01 |
```

Without `--momenta`, `evaluate` draws random phase-space points itself
([Command line](command-line-interface.md)).

## What a value contains

`evaluate` returns the squared matrix element summed over final-state
helicities and colors, averaged over initial-state helicities and colors,
with the symmetry factor of identical final-state particles and the
couplings of the model included. It is returned as a complex number whose
real part is the value. At LC it is the LC approximation
([Color](color.md)).

For `u u~ > g g` at full color this is

$$
\overline{\lvert \mathcal{M} \rvert^2} = \frac{g_s^4}{2}
  \left[ \frac{32}{27} \frac{t^2 + u^2}{t u} - \frac{8}{3} \frac{t^2 + u^2}{s^2} \right] ,
$$

with $$g_s^2 = 4 \pi \alpha_s$$ ($$\alpha_s = 0.118$$ in the built-in Standard
Model) and the factor $$\tfrac{1}{2}$$ for the two gluons:

```python
from math import pi
from pyamplicol import ColorConfig, ModelSource, RunConfig, Runtime, generate

full = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
generate("u u~ > g g", "artifacts/uu_gg_full", model=ModelSource.built_in_sm(),
         config=full, mode="replace")
point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
s, t, u = 1e6, -1e5, -9e5
gs4 = (4 * pi * 0.118) ** 2
formula = gs4 / 2 * (32 / 27 * (t**2 + u**2) / (t * u)
                     - 8 / 3 * (t**2 + u**2) / s**2)
print(Runtime.load("artifacts/uu_gg_full").evaluate([point])[0].real, formula)
# 9.46764566762281 9.467645667622808
```

## Total and resolved evaluation

`evaluate` returns the total. `evaluate_resolved` returns every component the
artifact keeps, with shape (point, helicity, color component); `total()` sums
them back:

```python
from pyamplicol import ModelSource, Runtime, generate

generate("u u~ > g g", "artifacts/uu_gg_lc", model=ModelSource.built_in_sm(),
         mode="replace")
lc = Runtime.load("artifacts/uu_gg_lc")
point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
resolved = lc.evaluate_resolved([point])
print(resolved.shape, resolved.color_ids)
# (1, 16, 2) ('flow:2,3,4,1', 'flow:2,4,3,1')
print(resolved.total()[0].real, lc.evaluate([point])[0].real)
# 12.320553002419809 12.320553002419807
```

The color components are the LC color flows at LC, one contracted component
at NLC and full color, and one component per power of $$N_c$$ for strict and
graded artifacts ([Color](color.md#what-each-accuracy-returns)). On the
command line, `--resolved` prints the same table. A one-loop artifact returns
its own resolved type, described on [One-loop matrix elements](one-loop.md).

## Batch-global selectors

`helicities=` and `color_flows=` restrict a call to a set of helicities or
color flows; the result is the sum over the selected ones, for every point of
the batch. Give stable IDs, or the typed entries of `runtime.physics`:

```python
# continues "Total and resolved evaluation"
for flow in lc.physics.color_flow_ids:
    print(flow, lc.evaluate([point], color_flows=[flow])[0].real)
# flow:2,3,4,1 0.15025064637097335
# flow:2,4,3,1 12.170302356048834
print(lc.evaluate([point], helicities=["h:-1,+1,-1,+1"])[0].real)
# 6.085151178024417
```

- `runtime.physics.helicity_ids` and `color_flow_ids` list the IDs;
  `helicities` and `color_flows` give the typed entries, with their values
  (a helicity entry also tells whether it is a structural zero).
- A helicity ID lists the helicities of the legs in the loaded order,
  `h:-1,+1,-1,+1`. A flow ID is a color word, `flow:2,4,3,1`.
- Selecting every entry of an axis is the same as selecting none: the sum.
- Color flows can be selected at LC only. NLC, full and strict accuracies,
  and loop-induced processes, accept helicity selection only.

On the command line, `--helicity ID` and `--color-flow ID` select, and can
be repeated; `--color-flow` also takes the one-based position of a flow in
the list of `inspect`:

```sh
pyamplicol evaluate artifacts/uu_gg --momenta points.json --color-flow 1
```

```text
|     0 | +1.502506463709734e-01 |
```

## Stay on the generated LC layout's optimized workload

An LC artifact is stored in one of two [flow layouts](color.md#leading-color-flow-layouts),
each fast for one pattern of selection. `inspect` shows the layout as
`LC flow layout`. Both answer every selection; use the pattern of the layout
when speed matters:

| Layout | Select | Leave out | Fast total per point |
|---|---|---|---|
| `topology-replay` (default) | one color flow | the helicity selector | the flow, summed over helicities |
| `all-flow-union` | one helicity | the color-flow selector | the helicity, summed over flows |

Selecting one flow and one helicity together also works on a complete
artifact; the recurrence and compiled modes then evaluate only what the pair
needs. The fast path is `evaluate` at the default precision;
`evaluate_resolved` and higher precisions are for diagnostics. An
on-the-fly artifact has no stored layout: it builds what the selection asks
for ([On-the-fly](generation-modes-and-evaluators.md#on-the-fly)). How
[`profile`](profiling-and-benchmarking.md) picks the selection it times is
explained there.

## One selector per point

`helicity_by_point=` and `color_flow_by_point=` give one selection per point
of the batch; points with the same selection are evaluated together and the
values come back in the order of the points:

```python
# continues "Total and resolved evaluation"
flows = lc.physics.color_flow_ids
mixed = lc.evaluate([point] * 3, color_flow_by_point=[flows[0], flows[1], flows[0]])
print([value.real for value in mixed])
# [0.15025064637097335, 12.170302356048834, 0.15025064637097335]
```

An axis takes either a batch-global or a per-point selector, not both.
Per-point selection applies to `evaluate`; `evaluate_resolved` and
`evaluate_orders` take batch-global selectors only.

## Split totals by squared coupling order

`evaluate_orders` returns the total split by squared coupling order,
interferences between amplitudes of different orders included. Recurrence,
compiled and on-the-fly artifacts serve it (eager artifacts raise
`CompatibilityError`); on the command line it is `--orders`.

```python
from pyamplicol import ColorConfig, ModelSource, RunConfig, Runtime, generate

full = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
generate("u u~ > d d~ QED<=2", "artifacts/uu_dd", model=ModelSource.built_in_sm(),
         config=full, mode="replace")
point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
split = Runtime.load("artifacts/uu_dd").evaluate_orders([point])
print(split.orders)
# ((('QCD', 2), ('QED', 2)), (('QCD', 4),), (('QED', 4),))
print([round(value.real, 6) for value in split.values[0]])
# [-2.139506, 0.801337, 3.374732]
print(split.for_order((("QCD", 4),))[0].real)
# 0.8013367806451906
```

The interference `QCD^2 QED^2` is negative here. `values` has one entry per
point and squared order, `total` is the unchanged total, and `sectors` lists for each squared order the pairs of amplitude
orders that contribute. Orders count the couplings and omit those at zeroth
power. `sum_orders()` adds the entries back. The batch-global selectors and
`precision` work as in `evaluate`. One-loop artifacts split their values by
squared order in every call ([One-loop matrix elements](one-loop.md)).

## Model parameters

The external parameters of the model stay adjustable in an artifact, except
where generation fixed them. `runtime.physics.model_parameters` lists them,
with their defaults and whether they can change. UFO and JSON models keep
their UFO names (`aS`, `MT`, `MZ`, ...); the built-in models name them by
role, such as `particle.6.mass` for the top-quark mass and
`normalization.alpha_s_me_check` for $$\alpha_s$$ (default 0.118):

```python
# continues "Total and resolved evaluation"
lc = Runtime.load("artifacts/uu_gg_lc",
                  model_parameters={"normalization.alpha_s_me_check": 0.13})
print(lc.evaluate([point])[0].real)
# 14.953845571739068
lc.set_model_parameters({"normalization.alpha_s_me_check": 0.118,
                         "particle.6.mass": 172.5})
print(lc.evaluate([point])[0].real)
# 12.320553002419807
```

- Parameters given to `Runtime.load` apply before the runtime is returned.
- `set_model_parameters` changes several at once, `set_model_parameter(name,
  value)` one. Derived parameters and couplings follow.
- An update is atomic: if a name is unknown or fixed, or a value invalid or
  not finite, nothing changes and an error is raised.
- On the command line, `--model-parameters FILE.json` reads a JSON object of
  names and values; a complex value is a pair `[real, imaginary]`.

```sh
pyamplicol evaluate artifacts/uu_gg --momenta points.json \
  --model-parameters parameters.json
```

with `parameters.json` holding `{"normalization.alpha_s_me_check": 0.13}`.

### Parameter changes an artifact refuses

Some artifacts hold for part of the parameter space only, and refuse a value
outside it, at load, in an update and in every native interface; a refused
update changes nothing.

- Where generation dropped a term because a coupling was zero, or a quantity
  real, at the generation values, the artifact keeps the parameters involved
  at those values. Changing one is refused with a message that starts with
  `specialisation-guard:` and names the parameter. Generate again with the
  new value.
- One-loop artifacts also refuse a parameter value at which a counterterm
  changes its form, such as a quark mass set to zero (key
  `counterterm-parameter-branch`). Fix such a parameter at generation
  ([One-loop matrix elements](one-loop.md)).

All refusal keys and their remedies are on
[Refusals and errors](../reference/refusals-and-errors.md).

## Precision

`precision` is the number of decimal digits of an evaluation. The default,
16, runs the native binary64 code, which needs no Symbolica. Any other value
evaluates a tree-level artifact with its exact evaluators in arbitrary
precision and returns `Decimal` values:

```python
# continues "Total and resolved evaluation"
from decimal import Decimal

lc = Runtime.load("artifacts/uu_gg_lc")
point = [[Decimal(x) for x in momentum] for momentum in
         [[500, 0, 0, 500], [500, 0, 0, -500],
          [500, 300, 0, 400], [500, -300, 0, -400]]]
print(format(lc.evaluate([point], precision=32)[0], ".25g"))
# 12.32055300241980766058363
```

- Model parameters, couplings and constants such as $$\pi$$ are evaluated
  again in that precision, and so are the color weights.
- Inputs given as binary64 numbers gain no information from a higher
  precision; give `Decimal` momenta to keep more digits.
- Above binary64, the point is first moved onto exact momentum conservation
  and onto the mass shells in the working precision
  ([Kinematics improvement](one-loop-stability.md#kinematics-improvement));
  `runtime.take_warnings()` returns the record of the last such call.
- The exact evaluators use Symbolica
  ([Symbolica and licensing](symbolica-and-licensing.md)).
- On-the-fly artifacts evaluate in binary64 only, and the C, C++, Fortran and
  Rust interfaces evaluate tree-level processes in binary64.

One-loop artifacts choose their arithmetic with `arithmetic=`, binary64,
double-double or arbitrary precision
([Numerical stability](one-loop-stability.md)).

## One-loop artifacts

A one-loop or loop-induced artifact loads with the same `Runtime.load` and
takes the same momenta, process names, parameters and, at LC, the same
selectors. Its `evaluate` also needs the squared renormalization scale
$$\mu_R^2$$ (`mu_r2=`) and returns Laurent coefficients per squared coupling
order. [One-loop matrix elements](one-loop.md) explains these results and
[Numerical stability](one-loop-stability.md) their accuracy.

## Limits

- Do not call one runtime from several threads at once: it keeps its
  parameters and warnings. Separate runtimes can run on separate threads.
- Color flows are selected at LC only; NLC, full and strict accuracies and
  loop-induced processes select helicities only.
- Per-point selection applies to `evaluate`; `evaluate_resolved` and
  `evaluate_orders` take batch-global selectors only, and eager artifacts do
  not split by order.
- Artifacts contain executable code: load only artifacts you generated or
  received through a trusted channel
  ([Process artifacts and portability](artifacts-and-portability.md)).

## See also

- [Color](color.md): the color accuracies and the LC flow layouts.
- [Execution modes and backends](generation-modes-and-evaluators.md): on-the-fly warm-up and caches.
- [Python](python-api.md): the rest of the Python interface.
- [C, C++, Fortran and Rust](native-apis.md): the same evaluation from native code.
- [Profiling](profiling-and-benchmarking.md): time an evaluation.
