---
title: "Models and Processes"
nav_order: 1
parent: "Configuration"
---
<!-- SPDX-License-Identifier: 0BSD -->
# Models and Processes

pyAmpliCol separates **model compilation** from **process generation**. A model
describes particles, parameters, interactions, propagators, Lorentz structures,
and color data. A process request selects external states and asks pyAmpliCol to
construct the supported tree amplitudes and executable runtime artifact.

## Model source choices

| Source | Typical use | Executes Python while loading? |
| --- | --- | --- |
| `built-in-sm` | Fast Standard Model compatibility workflows and prepared recurrence/eager/OTF kernels | No |
| `built-in-sm-heft` | Standard Model plus scalar Higgs-effective gluon interactions | No |
| Serialized JSON | Recommended portable external-model input | No |
| UFO directory | Trusted development input | **Yes** |
| Compiled model JSON | Reuse normalized model IR | No |
| `.pyamplicol-model` | Reuse model IR plus a prepared local-kernel backend | No |

## Built-in Standard Model

```toml
[model]
source = "built-in-sm"

[process]
entries = [{ expression = "u u~ > g g", name = "uubar_gg" }]
```

Direct CLI:

```console
pyamplicol generate 'u u~ > g g' artifacts/uubar_gg \
  --model built-in-sm
```

The built-in model selects the wheel-owned prepared JIT O2 bundle for default
recurrence or eager execution. It also retains compatibility aliases that an
arbitrary external model does not automatically inherit.

The built-in SM matches the UFO `sm` with its `no_masses` restriction at tree
level:

- Its global coupling factor takes its powers from the coupling orders of the
  Born amplitudes.
- The electroweak and Higgs interactions are complete: photon, Z and W
  exchange between quark lines when the coupling orders allow it
  (`u u~ > d d~` with `max_coupling_orders = { QCD = 0, QED = 2 }`), the
  neutrino exchange of `e+ e- > w+ w-`, the H H V V and four-Higgs
  contacts, and every Higgs propagator attached to a top-quark line
  (`t t~ > t t~`, `t w- > t w- d d~`). The top is the only Yukawa-coupled
  fermion of the built-in SM; its line ends on external tops or, through W
  vertices, on b quarks.
- Artifacts of earlier builds, whose values could differ, are refused at load:
  regenerate them
  ([Troubleshooting](troubleshooting.md#an-artifact-from-an-earlier-build-is-refused)).
- A request whose Born amplitudes carry several coupling orders (for example
  `u u~ > d d~` with `{ QCD = 2, QED = 2 }`, where gluon and electroweak
  exchange interfere) is served in every execution mode and at every colour
  accuracy, with the interference between the orders, as with the UFO `sm`.
  The global factor is then `(4 pi alpha_s)^N`, `N` the common total order of
  the Born amplitudes, and every QED order of an amplitude is weighted by
  `sqrt(8 pi alpha_ew / (4 pi alpha_s))` from the current
  `normalization.alpha_s_me_check` and `normalization.alpha_ew`: a run-time
  change of either rescales each squared coupling order by its own powers.
  The recurrence, compiled and on-the-fly modes split the result by squared
  coupling order (`evaluate_orders`, in Python and the native SDKs); the eager
  mode does not. Such an artifact
  requires the runtime capability `rusticol.normalization.qed-order-weights.v1`
  (older runtimes refuse it), and its electroweak coupling components
  (`coupling.<kind>.<particles>.component_<i>`) stay the local couplings: a
  binding of one is weighted the same way. It takes
  `normalization.alpha_s_me_check >= 2 normalization.alpha_ew * 2^-52`
  (about `1.5e-18` at the default `alpha_ew`). A smaller value, zero
  included, is refused with a typed error and leaves the runtime unchanged:
  the binary64 weights would overflow. For that limit, generate the purely
  electroweak orders (`QCD = 0`) instead. The leading-colour recurrence
  export (`export_recurrence`) embeds the weighted factors at the current
  inputs, so export again after changing either input. Its `alpha_s` entry
  names no single power, because the orders scale differently. The default
  minimal policy keeps one order (QCD only for `u u~ > d d~`).
- In the compiled mode at leading colour, a coupling component that one of
  the colour-flow runtimes does not use cannot be bound. The update is
  refused (`model-parameter override ... is not used by process ...`), for
  artifacts of one coupling order too, and leaves the runtime unchanged (the
  eager mode, which is being deprecated, binds it).
- Concrete charged-current requests such as `u d~ > c s~` are served;
  inclusive `p`/`j` requests keep a quark-flavour-changing jet subprocess only
  when the request implies a W.
- A massive top on a fermion line that ends in a massless b (single top,
  `b b~ > w+ w-`, `t~ > b~ w-`) is served in every tree mode: the W has a
  single chiral projector, so the b current that passed the top is a Weyl
  state again at its massless end.
- Four-quark processes at `QCD = 0` are served in every mode at both colour
  accuracies, including the recurrence mode at full colour, where the W
  exchange between the lines exists for some helicities only.

## Built-in scalar HEFT model

Select `built-in-sm-heft` for an independent model containing the packaged
Standard Model plus the scalar Hgg, Hggg, and Hgggg effective interactions:

```console
pyamplicol model inspect built-in-sm-heft
pyamplicol generate 'g g > H g g' artifacts/gg_hgg \
  --model built-in-sm-heft \
  --coupling-order-policy explicit --max-coupling-order HIG=1 \
  --color-accuracy full --execution-mode recurrence
pyamplicol inspect artifacts/gg_hgg
```

The equivalent packaged run card is `builtin_sm_heft.toml`:

```toml
[model]
source = "built-in-sm-heft"

[process]
entries = [{ expression = "g g > H g g", name = "gg_hgg" }]
coupling_order_policy = "explicit"
max_coupling_orders = { HIG = 1 }
```

The model inherits the packaged SM parameter defaults, including `MH = 125`
GeV, and has no runtime dependency on a UFO checkout. The effective coupling
`GH` depends on model parameters (`G`, `vev`, `MH`, and `MT`), not event
momenta; the momentum factors in the Hgg and Hggg Lorentz tensors are retained.
Update those external inputs through a runtime parameter card rather than
treating the derived `GH` as an independent input. The selector always
simplifies; it applies the packaged SM's `restrict_default.json` unless
`restriction` names another of its `restrict_<name>.json` cards (`no_b_mass`,
`no_masses`, `zeromass_ckm`, ...), for example a massless b quark for the
five-flavour scheme:

```toml
[model]
source = "built-in-sm-heft"
restriction = "no_b_mass"
```

or `ModelSource.built_in_sm_heft(restriction="no_b_mass")`, or
`--model built-in-sm-heft --restriction no_b_mass`. The restriction is part of
the compiled model's identity (source digest, cache key and the artifact's
`model.restriction`); `"default"` is the plain selector.

The wheel-owned portable JIT O2 pack makes `eager`, `recurrence`, and
`on-the-fly` execution available directly from this selector with the default
restriction. For another restriction those modes need an explicitly prepared
bundle (`ModelSource.built_in_sm_heft(restriction=...).compile(prepared_output=...,
evaluator=...)`); compiled mode compiles the restricted model directly. Compiled mode
supports the `jit`, `asm`, and `cpp` evaluator backends. Explicitly prepared
HEFT bundles can likewise use any of those backends. `builtin_sm_heft`,
`sm-heft`, and `sm_heft` are accepted as configuration aliases.

A Higgs between the effective gluon vertex and the rest of a tree:

- Gluons fusing into an internal Higgs that decays into colour singlets
  (`g g > z z`, `g g > h h`) are served in every execution mode.
- A colour singlet exchanged between a part of the tree that holds only
  gluons and the rest: its colour holds closed gluon traces, an open colour
  line times a closed trace (`delta_ij tr(T^a T^b)`: `g g > t t~` or
  `t g > t g g` with `HIG >= 1`, `u u~ > z g g`, `g g > h t t~`), or closed
  traces alone (`g g > g g` with `HIG = 2`, `tr(T^a T^b) tr(T^c T^d)`). These
  "lines-and-traces" colour sectors (flow IDs `flow:<open lines>|<trace>|...`,
  e.g. `flow:3,4|1,2`, `flow:|1,2|3,4`) are served at LC, NLC and full colour,
  equal to MadGraph's `heft` with its split orders:
  - by the recurrence and on-the-fly modes for every such tree (traces of any
    length, several traces beside open lines, several open lines);
  - by the compiled mode for closed traces of any length, any number of them
    beside any number of open lines or without an open line;
  - the eager mode, which is being deprecated, refuses a trace of three or more
    gluons, two or more traces beside an open line, a trace beside two or more
    open lines, three or more traces, a cap that leaves sectors out and any fixed
    selection of such a plan (`process.max_color_sectors`,
    `process.selected_color_sector_ids`), with a typed
    `SingletExchangeColourError` that names the modes that serve it.
  - `max_coupling_orders = { HIG = 0 }` serves these processes without the
    effective vertex. The default (minimal) coupling-order policy works
    within each order's UFO `expansion_order` (HIG at most 1 per amplitude),
    as MadGraph does, so a default `t g > t g g` is its QCD tree. `HIG` has
    hierarchy 2, as in MadGraph's `heft`: the effective vertex weighs as a
    QED coupling, so a default `t t~ > h g`, `b b~ > h g`, `t g > t h` or
    `g g > h t t~` keeps its Yukawa route beside the effective vertex.
  - Colour-correlated matrix elements (`correlators=`) of these processes are
    served wherever the compiled mode serves them, at LC, NLC and full colour
    ([Born Correlations](../correlators.md#served-processes)).
- A colour singlet that the effective vertex joins, through gluons of quark
  lines, to another quark line (`d d~ > t t~ g`, `s t~ > s t~ g` with
  `HIG >= 1`; also with no external gluon, two virtual gluons of two lines
  fusing into the Higgs that a top pair absorbs, `u u~ > d d~ t t~`,
  `u d > u d t t~`) is served by the recurrence and on-the-fly modes, equal to
  MadGraph's `heft` with its split orders, also after a run-time change of
  `ymt`, and by the compiled mode at LC, NLC and full colour (the singlet
  closes a cycle of complete colour lines of its own). The eager mode, which
  is being deprecated, and the Born of a loop request do not build these
  trees and refuse the request with a typed `SingletExchangeColourError`
  naming the modes that serve it.
- A colourless pair that the Higgs turns into gluons (`z z > g g`,
  `h h > g g g`, `ta+ ta- > g g`) is served in every mode.
- Processes whose effective vertex attaches to an external Higgs
  (`g g > H g g`), or through a gluon to a quark line (`u u~ > H g`,
  `u u~ > h g g`, `t t~ > h g`), equal MadGraph's `heft`, also after a run-time change of `MH` or `ymt`.

The canonical selector is also available through the typed API:

```python
from pyamplicol import Generator, ModelSource

model = ModelSource.built_in_sm_heft()
plan = Generator().plan("g g > H g g", model=model)
print(plan.concrete_processes)
```

### Trusted external HEFT UFOs

A trusted scalar-HEFT UFO directory can be supplied through the ordinary UFO
path described below. Inspect it before starting process generation:

```console
pyamplicol model inspect /path/to/trusted/ScalarHEFT_UFO
pyamplicol generate 'g g > H g g' artifacts/ufo_heft_hgg \
  --model /path/to/trusted/ScalarHEFT_UFO \
  --coupling-order-policy explicit --max-coupling-order HIG=1 \
  --color-accuracy full --execution-mode compiled --backend jit
```

UFO modules execute Python while loading. pyAmpliCol recognizes the supported
scalar one-/two-structure-constant contact families and rejects unsupported
Lorentz, colour, or form-factor structures during model preflight; arbitrary
HEFT UFOs are therefore not assumed compatible.
The separately downloaded FeynRules HEFT UFO used by developer acceptance is
not packaged, redistributed, or required at runtime. For portable user
workflows, prefer `built-in-sm-heft`.

## Serialized JSON model

Serialized JSON is the recommended portable external-model form:

```toml
[model]
source = "models/json/sm/sm.json"
restriction = "default"
```

Copy the packaged JSON/UFO examples into an editable workspace:

```console
pyamplicol examples copy ./pyamplicol-examples --force
cd pyamplicol-examples
pyamplicol model inspect models/json/sm/sm.json
```

The wheel includes serialized `sm`, `scalars`, and `scalar_gravity` examples.
They become ordinary filesystem paths under the copied workspace; no code needs
to know the package installation directory.

If only the packaged models are wanted, the copied
`python/copy_packaged_models.py` helper can populate a separate empty model
workspace:

```console
python python/copy_packaged_models.py ../pyamplicol-models
```

## Trusted UFO model

A UFO directory uses the same source field:

```toml
[model]
source = "/path/to/MyUFO"
restriction = "default"

[process]
entries = [{ expression = "u u~ > z g" }]

[generation]
output = "artifacts/my_ufo_process"

[evaluator]
execution_mode = "compiled"
backend = "jit"
```

> UFO modules are Python code and execute during loading. Only load a UFO model
> from a source you trust. Serialize it for portable or automated workflows.

The UFO models shipped with pyAmpliCol (`sm`, `scalars`, `scalar_gravity`,
MG5_aMC 3.7.0's one-loop model `loop_sm`, and the QCD+QED models
`loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu`, each with all its restrictions) are
selected by their bare name, `source = "loop_sm"`, when no file or directory of
that name exists next to the card (an existing path always wins). See
[One-loop QCD on loop_sm](loop-sm-and-madloop.md) and
[One-loop QCD+QED](electroweak-and-madloop.md) for one-loop requests on them.

In a TOML card, `restriction` is normally a loader name such as `default`,
`no_widths`, or `none`. With the typed Python API, an explicit restriction file
may be supplied. Relative typed-API restriction paths are resolved from the
model directory; card names select the conventional `restrict_<name>.json` or
`restrict_<name>.dat` file. A file given by path must be a
`restrict_<name>` file of the model's own directory; one named `restrict_full` or
`restrict_none` is read as no restriction.

### One-loop source preparation

For a loop-capable UFO, `[loop.preparation]` supplies explicit source preparation
inputs independently of the physics scheme in `[loop.model]`. The shipped
`loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu` need none (their Goldstone-flag
defect is repaired automatically; the one-loop engine takes no covariant
multiplets). For example, this fragment selects the existing compatibility
profile and covariant partners of the tested `loop_qcd_qed_sm_Gmu_py3` source
for the source-preparation tools:

```toml
[loop.preparation]
compatibility = "gmu_particle_anti"

[loop.preparation.covariant_multiplets]
"23" = [23, 250, 9000002, -9000002]
"24" = [24, 251, 9000003, -9000004]
"-24" = [-24, -251, 9000004, -9000003]

[loop.preparation.fixed_parameters]
epsUV = "1"
epsIR = "1"
GfRedefinitionChoice = "1"
```

This is a preparation fragment, not a complete generation card. The source
must also provide compatible UV/R2 rules, and its scheme, remaining restrictions
and correction orders must be declared. The complete real-mass control inputs
are recorded in `tools/loop_reference/real_mass_ew_quarks.json`. Compatibility
profiles validate the actual source declarations and retain repair diagnostics;
a model name does not select or certify one automatically. One structural
repair needs no profile: a vertex referencing a constant scalar tensor with
fewer slots than particles (loop_sm's four-G0 vertex with `SSS1`) is moved to
the model's unique same-valued tensor of the right slots, recorded as
`pyamplicol_source_repairs`.

Fixed values use decimal strings or `["real", "imaginary"]` string pairs, so
inputs are preserved exactly. They are structural model restrictions rather
than per-event parameters. A conflicting formal-colour parameter tie is an
error. The same base inputs survive an eligible full-colour `auto` fallback.

Omitting `[loop.preparation]` inherits any preparation record in the source
sidecar. An explicit empty table clears it. Any supplied record, including a
partial one, replaces the whole sidecar record. TOML and `--set` preserve this
distinction; for example, `--set 'loop.preparation={}'` clears it, while setting
only `loop.preparation.fixed_parameters.Gf` when the section is otherwise absent
supplies a replacement containing that fixed parameter and no inherited
compatibility profile or partner map. Ordinary card/CLI precedence still applies
within an explicitly configured record.

Loop preparation validates scalar expressions through the source frontend.
Unused normalized-tree function declarations can therefore retain tree
diagnostics without blocking this separate path. Active unsupported source
expressions and shared particle/tensor exclusions still fail. Tree generation
continues to enforce its own model compatibility checks.

## Model commands

Inspect model capabilities and diagnostics:

```console
pyamplicol model inspect models/json/sm/sm.json --restriction default
```

Compile portable normalized model IR:

```console
pyamplicol model compile \
  models/json/sm/sm.json models/sm.pyAmplicol-model.json \
  --restriction default
```

Enumerate concrete processes without generating a process artifact:

```console
pyamplicol model processes 'p p > Z j j' \
  --model models/sm.pyAmplicol-model.json \
  --multiparticle 'p=d,d~,g' \
  --multiparticle 'j=d,d~,g' \
  --flavor-scheme 2 --max-quark-lines 2
```

Unsupported model features are reported during model preflight, before an
expensive process build.

## Prepared kernel bundles

A file ending in `.pyamplicol-model` contains normalized model IR, exact
expressions, and one prepared local-kernel backend. It enables recurrence,
eager, or on-the-fly process generation without compiling each local kernel
again.

Create a JIT O2 prepared bundle:

```console
pyamplicol model compile \
  models/json/sm/sm.json models/ufo-sm-jit-o2.pyamplicol-model \
  --backend jit --jit-optimization-level 2
```

Use it for recurrence generation:

```console
pyamplicol generate 'd d~ > z g g g' artifacts/ddbar_z3g \
  --model models/ufo-sm-jit-o2.pyamplicol-model \
  --execution-mode recurrence
```

The three prepared-kernel lanes store different process-level structures:
eager writes compact invocation tables, recurrence writes compact current
schedules, and on-the-fly writes a compact process seed from which the selected
query-local recurrence family is built. Each completed process artifact carries
the referenced kernels and is standalone; the source prepared bundle is not
needed at runtime. A bundle prepared by an earlier build is refused at load and
by generation: run `pyamplicol model compile` again.

At native `f64`, OTF supports LC helicity/flow selection and the singleton
contracted color axis used by NLC and full colour. Contracted color rejects LC
flow selectors and is intended as a low-multiplicity correctness capability,
not a high-multiplicity practicality promise. OTF is binary64-only; eager and
recurrence can retain the Symbolica-backed exact path when their artifact does.

Prepared JIT state uses the exact-O2 portability contract across supported
64-bit little-endian macOS and Linux hosts. Process-local compiled JIT O1 and
O2 are also portable; C++/ASM and explicit O0/O3 JIT remain target-native. See
[Artifacts and Portability](artifacts-and-portability.md).
See [Generation Modes and Evaluators](generation-modes-and-evaluators.md) for
the generation and warm-state trade-offs.

## Typed model API

```python
from pyamplicol import ModelSource

json_source = ModelSource.from_path("models/json/sm/sm.json")
ufo_source = ModelSource.from_path(
    "/path/to/MyUFO",
    restriction="restrict_default.dat",
)

compiled = json_source.compile()
print(compiled.name)
print(compiled.capabilities.supported_color_accuracies)
print(compiled.supported)

compiled.write("models/sm.pyAmplicol-model.json")
compiled.write_parameter_card("data/sm_parameters.json")
```

`CompiledModel` is an immutable public handle. Stable metadata is available
through `compiled.info`; compiler-owned expression/tensor IR remains private.
Compiled models are content-addressed by their source, restriction,
compiler/schema versions, and normalization/tensor policies. A written compiled
model is read only by a pyAmpliCol of the same sources and dependency versions
("regenerate the model" otherwise).

See [Python API](python-api.md) for generation with a compiled handle.

## Parameter restrictions and runtime cards

Model compilation restrictions determine the model baked into the artifact.
Mutable external UFO parameters may then be updated at runtime.

A generated parameter card is a flat JSON mapping:

```json
{
  "aS": 0.118,
  "MZ": 91.1876,
  "complex_parameter": [1.0, 0.0]
}
```

Each value is a finite real number or `[real, imaginary]`. Apply it through the
runtime CLI:

```console
pyamplicol evaluate artifacts/pp_zjj \
  --process 'd d~ > g z g' \
  --model-parameters data/model_parameters.json \
  --momenta data/pp_zjj_momenta.json
```

The generated standalone API drivers also accept repeated
`--set-parameter NAME REAL IMAG` options; those overrides are applied after the
card and win over its values. The main `pyamplicol evaluate` command uses the
`--model-parameters` card, while Python callers can use
`Runtime.set_model_parameter()` or `Runtime.set_model_parameters()`. Updates
are atomic: unknown, immutable, invalid, or non-finite input rejects the whole
batch.

## Process expressions

A process has incoming and outgoing particles separated by `>`:

```text
d d~ > Z g g
```

Named requests provide stable IDs:

```toml
[process]
entries = [
  { expression = "u u~ > Z g", name = "uubar_Zg" },
  { expression = "u u~ > Z g g", name = "uubar_Zgg" },
]
```

Repetition syntax such as `3*scalar_0` is supported for particle names.

MG5_aMC's annotations (`[QCD]`, `QED=2`, `QCD^2<=4`, `/ z`) may follow the
expression; they are translated into run-card settings
([the table](command-line-interface.md#mg5_amc-process-syntax)).

A process has one incoming particle (a 1 -> n decay, n >= 2, MG5_aMC's
`t > b w+`) or two (a 2 -> n scattering). A tree-level decay is summed over
the final helicities and colours, averaged over the decaying particle's
helicities and colours only, and divided by the identical-particle factor
of the final state; its momenta are those of any frame (the decaying
particle at rest is the usual one). Multiparticle labels expand as for
scattering (`w+ > j j`). On UFO models tree-level decays equal MG5_aMC
standalone (`t > b w+`, `z > e- e+`, `h > b b~` with a massive b,
`t > b w+ g`, `w+ > u d~ g`, `z > u u~ g`: the same parameter card, to
rounding). Decay chains (`t > b w+, w+ > e+ ve`), `$` and `@N` are refused
(`madloop-syntax`): request each decay as its own process. One-loop decays
(`process.loop_coupling_orders`, QCD and electroweak) are served with the
same averaging, the decaying particle at its real mass with zero own width
and MadLoop's conventions for it (amputated loops, its field renormalisation
real on-shell from the model's counterterms); a loop-induced decay
(`h > g g`) is routed loop-induced (`process.loop_induced`). The built-in Standard Model serves tree-level
decays too (`z > e+ e-`, `w+ > e+ ve`).

## Multiparticles

```toml
[process]
entries = [{ expression = "p p > Z j j" }]
flavor_scheme = 2
max_quark_lines = 2

[process.multiparticles]
p = ["d", "d~", "g"]
j = ["d", "d~", "g"]
```

Every model supplies `all`, in declaration order, containing its valid
propagating physical external states. Ghosts, Goldstones, non-propagating
records, and auxiliary particles are excluded. User labels merge over defaults;
an explicit `all` overrides the generic one.

Example enumeration:

```console
pyamplicol model processes 'p p > all all' \
  --model built-in-sm --flavor-scheme 1 --max-quark-lines 0
```

`all` is intentionally broad and may produce a combinatorial expansion for a
large UFO model. Prefer a focused custom label when possible.

With a UFO or other compiled model (and in `model processes`), expansion
enumerates each side of `>` as a multiset of particles, so two candidates
never differ only by an ordering within a side. Process IDs count these
candidates: read them with `pyamplicol inspect`. The built-in SM catalogue keeps its own ordered enumeration.
When generating with a compiled model, candidates that violate an additive
charge conserved by every model vertex are dropped before the colour and
amplitude checks. The charges are derived from the vertex list itself: electric charge,
and quark or lepton numbers per generation whenever the vertices conserve
them (quark numbers reduce to baryon number with a non-diagonal CKM matrix).
With the shipped serialized Standard Model (`sm.json`, default
restriction) this leaves exactly the 385 tree-level subprocesses of
`p p > j j j j`. `max_quark_lines` bounds the external quark lines
of every concrete process on every model, at tree level and at one loop (and in
`model processes`); the built-in SM also keeps its catalogue prefilter
`flavor_scheme`. See
[Conserved charges in UFO expansion](process-grouping.md#conserved-charges-in-ufo-expansion).

`pyamplicol model processes` lists exactly what a generation of the same
request does, in its order and under its names. It runs the generator's own
planning for the request as given: its execution mode, colour accuracy,
selections, coupling-order limits and grouping, and every filter of the
expansion (the built-in SM's catalogue, conserved charges, `max_quark_lines`).
The listing has two parts:

- `entries` are the processes the generation stores (`n_stored`; `n_entries`
  is the same number). Each entry lists under `serves` the IDs served through
  it.
- `served` are the processes a generation with flavour grouping
  (`process.flavor_blind`) serves through a stored one (`n_served`). Each
  names its stored process under `served_by`.

Every listed name loads from the generated artifact (`n_addressable` =
`n_stored` + `n_served`).

For a tree-level request the listing leaves out the members without a
tree-level diagram, which generation skips. For a one-loop request
(`--loop-coupling-order`) it is the one-loop dry run's list, with the
Born-less members its `process.loop_induced` policy skips under `skipped`. A
request generation refuses (a colour selection it cannot serve, a missing
prepared kernel pack for the mode) is refused with the same error. For a tree-level request the listing
runs the stages of the requested execution mode's own generation that
decide what it stores, short of code generation and writing (compiled: each
process's DAG construction; recurrence: its compact recurrence construction
when the request fixes or caps colour sectors or fixes helicities), so a
selection the mode serves is listed and one it refuses is refused with that
mode's error. A model that is not compiled or cached yet is prepared on
demand, as generation prepares it (into the model cache, or in memory with
`model.cache = false`); `generate --dry-run` itself never compiles one.

## Permutation-equivalent processes

Multiprocess expansion stores one representative for candidates that differ
only by reordering within the incoming side and/or within the outgoing side.
At runtime, this is valid:

```console
pyamplicol inspect artifacts/pp_zjj --process 'd d~ > g z g' --full-physics
```

even when the representative is stored as `d d~ > Z g g`. `--full-physics` loads
the runtime; without it `inspect` takes a stable ID or the stored expression as
printed. `evaluate`, `profile` and the APIs take any order within each side.
Rusticol maps the
public particle order centrally across momenta, particle metadata, helicities,
LC flow words, selectors, reductions, and resolved values.

Rules:

- incoming particles may only permute with incoming particles;
- outgoing particles may only permute with outgoing particles;
- repeated identical particles use deterministic first-unused matching;
- ambiguous representative matches fail with candidate stable IDs;
- stable process and explicit alias IDs take precedence over inferred matching.

The current [Born Correlations](../correlators.md) API is an exception: it
requires the generated external-leg ordering and rejects nonidentity
permutations. Declare spin and colour legs using that process's one-based
labels; a declaration used for a process set must be valid for every generated
member. Ordinary runtime permutation support is unchanged.

## Flavour-blind generation

`--flavor-blind` (`process.flavor_blind`) generates one subprocess per flavour
class: subprocesses related by a relabelling of flavours with equal spin,
colour, mass and width and, unless `--no-consider-charge-conjugation`, by
charge conjugation. For the built-in SM, `p p > j j j j` at `flavor_scheme = 5`
has 486 subprocesses, 33 flavour classes and 23 classes with charge
conjugation.

Process IDs are assigned before the classes are formed, so a generated
representative has the same ID with or without the flag. The representative
is the canonical member: smaller `|PDG|` first and particles before
antiparticles, so `d d~ > g g` represents `u u~ > g g` and `d g > d g`
represents `u~ g > u~ g`. The other members are not generated; they are
recorded in `process-groups.json` with the leg permutation onto the
representative. A subprocess with an explicit `ProcessAlias` keeps its own
artifact entry.

The equality is assumed, not verified. A member gets a warning, logged and
stored with it, when its relation is not a symmetry of the model vertices
that the representative is generated with: those within
`max_coupling_orders` and, under the default `minimal` coupling-order policy,
within the representative's minimal coupling-order envelope. A relabelling
must map each such vertex onto one with the same structure and coupling;
charge conjugation also requires every such vertex to couple fermions
vector-like. Pure-QCD jet classes therefore pass, while `p p > z j` warns: the
photon and Z couplings distinguish `u` from `d`, and the chiral Z coupling
breaks charge conjugation. The check looks at vertices rather than diagrams
and can warn about a relation that holds for the subprocess at hand.
[Process Grouping](process-grouping.md) covers flavour classes, warnings and
the numerical analysis in detail.

## Tree-level support and omitted candidates

Multiparticle expansion may find a syntactically valid process with no
model-supported tree-level amplitude. pyAmpliCol reports and omits it rather
than creating a zero or broken artifact. In the primary SM example,
`g g > Z g g` is loop-induced and therefore omitted. A request none of whose
processes has a tree-level diagram is refused before any mode is built:
`NoTreeDiagramError` (no diagram at any coupling order) or `RequestFilterError`
(the request's own limits removed every one; the message says which).

This is distinct from an unsupported model feature: model preflight rejects
unsupported theory structures with an actionable diagnostic.

At a finite width of a coloured particle the tree amplitude is not gauge
invariant. pyAmpliCol always uses the complete triple-gluon vertex, as
MadGraph does, so its value agrees with MadGraph's at any width and does not
depend on the order of the legs.

## Current generic UFO support

The generic path covers the proven subset used by shipped tests and examples,
including:

- scalar, Dirac-like fermion, vector, and proven massless spin-2 paths;
- SU(3) singlet, fundamental, antifundamental, and adjoint particles;
- implemented identity, gamma/gamma5, projector, sigma, metric, and momentum
  Lorentz structures;
- trilinear kernels, color-singlet contact trees, and proof-gated colored
  contacts;
- LC flows and contracted NLC/full SU(3) calculations.

These general model capabilities do not imply LC/NLC or every execution mode
is available for correlations. The opt-in correlated Born path currently uses
full SU(3), with singlet, fundamental, antifundamental, and adjoint colour
representations, and generic compiled amplitudes. Spin replacements apply only
to four-component vector sources, not fermion or spin-2 sources. Supported
model preflight remains required; see [Born Correlations](../correlators.md)
for the narrower execution and API scope.

Preflight rejects Majorana/FNV fermions, spin 3/2, sextets, epsilon color
tensors, multiple/non-SU(3) color groups, unknown form-factor functions,
unsupported custom propagator tensors, and unproven general colored
higher-point contacts. Massive spin-2 is experimental; the packaged massless
`scalar_gravity` model is a tested path.

The exact, code-derived list of every condition, rejection and diagnostic
code is kept in [UFO Model Coverage](ufo-model-coverage.md). For the
validated release boundary, see [Release and Support](release-and-support.md).
