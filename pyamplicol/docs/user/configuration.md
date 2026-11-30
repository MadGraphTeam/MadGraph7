---
title: "Configuration"
nav_order: 3
has_children: true
---
<!-- SPDX-License-Identifier: 0BSD -->
# Configuration

pyAmpliCol uses one typed configuration schema for TOML run cards, direct CLI
options, and Python configuration classes. Unknown fields are rejected rather
than ignored, with a nearest-field suggestion when a likely spelling exists.

The complete field-by-field reference is the shipped
[`examples/all_options.toml`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/all_options.toml).
This page focuses on practical configurations.

## Minimal generation card

```toml
schema_version = 1
action = "generate"

[model]
source = "built-in-sm"

[process]
entries = [{ expression = "d d~ > Z g", name = "ddbar_Zg" }]

[color]
accuracy = "lc"

[generation]
output = "artifacts/ddbar_Zg"
```

Run it with:

```console
pyamplicol run.toml
```

Equivalent direct command:

```console
pyamplicol generate 'd d~ > Z g' artifacts/ddbar_Zg \
  --model built-in-sm --color-accuracy lc
```

## Configuration precedence

Values are resolved in this order:

1. schema defaults;
2. TOML card values;
3. dedicated command-line flags;
4. repeated `--set section.field=value` overrides, from left to right;
5. effective generation requirements and license/resource adjustments.

For example:

```console
pyamplicol generate_pp_zjj_from_ufo_sm.toml \
  --set generation.workers=2 \
  --set generation.mode=replace
```

Requested and effective configurations are retained separately in generated
artifact provenance. A restricted Symbolica environment may reduce effective
generation resources without rewriting the requested card.

Inspect resolution without running the action:

```console
pyamplicol config resolve generate_pp_zjj_from_ufo_sm.toml
pyamplicol config resolve generate_pp_zjj_from_ufo_sm.toml --json
```

Create a commented template:

```console
pyamplicol config template run.toml
```

## Paths

Paths in a TOML card are resolved relative to that card, including:

- model sources;
- artifact outputs and inputs;
- model-parameter cards;
- momenta files;
- cache paths.

This makes copied example workspaces movable. Direct CLI paths are resolved
from the current working directory.

Generation output policy is explicit:

| `generation.mode` | Behavior |
| --- | --- |
| `error` | Default; refuse an existing destination. |
| `replace` | Atomically replace the generated artifact. |
| `append` | Add to an existing compatible artifact. |

Use `replace` deliberately while iterating:

```console
pyamplicol generate --card run.toml --set generation.mode=replace
```

## External JSON or UFO model

The primary example uses serialized JSON, which does not execute Python while
loading:

```toml
[model]
source = "models/json/sm/sm.json"
restriction = "default"
simplify = true
cache = true
```

A trusted UFO directory uses the same field:

```toml
[model]
source = "/absolute/path/to/MyUFO"
restriction = "default"
```

UFO modules are Python code and execute during loading. See
[Models and Processes](models-and-processes.md) before using an external model.

### What restriction simplification specialises

`simplify = true` (the default for UFO and JSON sources) turns every external
parameter that is zero on the restriction card into the constant `ZERO` and
removes every coupling whose value is zero at the card's values, with the
vertices left without a coupling. The compile records what it removed.

- **Safe:** evaluating at the card's values, and at any runtime binding that
  leaves every removed coupling zero. A coupling that vanishes identically
  once the remaining parameters are written in the external ones is gone for
  every binding.
- **Refused at a binding:** a removed coupling that is zero only at the card's
  value of a runtime parameter (for example a factor `MT - 173` at `MT = 173`).
  The artifact refuses any binding that changes that parameter, including a
  `[loop.preparation] fixed_parameters` value.
- **Refused at admission:** a transform that changes parameter values without
  a binding. The complex-mass scheme sets `CMSParam = 1`, ties the Yukawa
  inputs to the masses and turns masses with a width into complex pole masses.
  Every removed coupling is decided again, exactly, under those substitutions.
  It stays removed only if it is provably zero for every value of the runtime
  parameters:
  - its expression is written in the runtime parameters through the
    transformed definitions;
  - every number is read both as its shortest decimal and as the exact
    binary64;
  - it must expand to exactly 0, with no floating-point arithmetic.

  Any other removed coupling makes generation and `--dry-run` refuse the
  request with `cms-revived-coupling`, naming the couplings. That covers a
  coupling that is non-zero after the transform, one that is zero only at the
  current values of runtime parameters, and one that is zero only in binary64
  or cannot be reduced (for example the square root of a non-square, or a
  model function the expansion cannot evaluate).
- **Scope:** the refusal covers the whole model in that scheme, including
  processes that never meet those couplings. On the shipped models this is only
  `loop_sm` with the card `test`, which zeroes the Yukawa inputs while the b and
  t masses are not zero: every complex-mass process on that card is refused,
  including `u u~ > e+ e-`, which meets none of the 8 revived couplings. With
  `simplify = false` it is served. No shipped default card is affected.
- **Remedy:** `simplify = false` for that model, or a restriction card under
  which the couplings vanish in that scheme too.
- **Compiled and prepared models of earlier builds** are refused: compile or
  prepare them again from their source. Artifacts of earlier builds are refused
  too
  ([Troubleshooting](troubleshooting.md#an-artifact-from-an-earlier-build-is-refused)).

## Model caches and the one-loop preparation cache

`[model] cache = true` (the default; `--no-model-cache` turns it off) reuses
compiled models keyed by the source's contents, the restriction file that is
read, the compile options, the toolchain and pyAmpliCol's own code (an upgrade
compiles every model once more). The cache root is `[model] cache_dir` when set, else
`$PYAMPLICOL_CACHE_DIR/models`, else the per-user cache's `models` directory
(`~/.cache/pyamplicol/models` on Linux, `~/Library/Caches/pyamplicol/models` on
macOS).

One-loop generation also *prepares the model of each request* before it
builds any tree or loop: it applies the restriction card, lowers every
parameter, counterterm parameter and coupling of the model to an exact
Laurent program (about 2,100 declarations on the full QCD+QED UFO
`loop_qcd_qed_sm_Gmu`), checks each for poles hidden in functions, and builds
the covariant structure and the counterterm model the request's coupling
orders admit. A generation forms each of these once and shares it between all
its consumers (the loop-order inference of a loop-induced process, every
process, the dry run, the generation-time probes): the lowered program once
per model, the rest once per distinct set of order bounds and fixed
parameters. The lowered program is moreover kept in a persistent cache, so a
later generation with the same model reads it instead of lowering it again:

```toml
[model]
loop_preparation_cache = true   # default
```

- **Where.** `<model cache root>/loop-preparations/`, one file
  `<sha256>.pyAmplicol-loop-preparation.json` per model and simplification
  (a JSON header line and the program in Symbolica's own binary
  serialization; about 35 kB for `loop_sm`, 0.7 MB for `loop_qcd_qed_sm_Gmu`).
- **Key.** A SHA-256 of the model *as the generation sees it* (its records
  and metadata: the restriction card's contents, the loop model declaration,
  `[loop.preparation]`, the mass scheme), `model.simplify`, the entry schema
  and the code identity: the pyAmpliCol version, a digest of its sources, the
  native build's input digest, the Python version, Symbolica
  (its distribution and module versions and its extension module's size and
  modification time) and ufo-model-loader. Editing the model, its card or
  pyAmpliCol therefore never reuses a stale entry: it writes a new one.
- **Switching it off.** The cache is used only when every switch allows it:
  `[model] cache` (no model cache means none), `[model]
  loop_preparation_cache` (CLI `--no-loop-preparation-cache`) and the
  environment variable `PYAMPLICOL_LOOP_PREPARATION_CACHE` (`0`, `false`,
  `no` or `off` turn it off; a true value changes nothing; any other value is
  refused). Off means no entry is read or written. Any switch that says off
  wins, so a benchmark or a test harness can disable it from the environment
  without editing its cards, and a card can disable it whatever the
  environment says.
- **Safety.** An entry is written to a unique temporary file in its directory,
  flushed to disk and renamed into place, so concurrent generations writing
  one entry both succeed and a reader never sees a partial file. Each entry
  carries its key, schema, code identity and the SHA-256 of its payload, all
  checked when it is read; a missing, truncated, corrupt, foreign or stale
  entry is ignored and rebuilt (never an error). A cache directory that cannot
  be read or written leaves the generation uncached with one warning. No file
  that runs code is involved.
- **Removal.** Nothing deletes an entry automatically. Deleting the
  `loop-preparations` directory (or any file in it) is always safe; the next
  generation of that model rebuilds what it needs.
- **What it changes.** Only time: the generated artifact is byte-identical
  with the cache off, empty or filled (the state is logged by the generation,
  never written into the artifact).

**Preparing ahead.** The first one-loop generation of a model fills the cache.
A dry run (`pyamplicol generate --dry-run`, `Generator.plan`) runs the same
preparations and fills it too, but only when the compiled model is already
cached, because a dry run never compiles a UFO or JSON model (compile it first,
e.g. by a first generation or `pyamplicol model inspect`).

## Processes and multiparticles

One card may contain one inclusive multiparticle request or multiple named
requests:

```toml
[process]
entries = [
  { expression = "p p > Z j j" },
  { expression = "u u~ > Z g", name = "uubar_Zg" },
]
flavor_scheme = 2
max_quark_lines = 2

[process.multiparticles]
p = ["d", "d~", "g"]
j = ["d", "d~", "g"]
```

Every model provides the generic `all` multiparticle for valid propagating
physical external particles. It excludes ghosts, Goldstones,
non-propagating records, and auxiliary states. An explicit `all` entry replaces
the default; other user labels are merged over model defaults.

Broad products such as `p p > all all` can expand combinatorially. Prefer a
narrow user-defined label for production scans.

A process expression may use MG5_aMC syntax (`u u~ > d d~ QCD^2<=4 [QCD QED]`,
`g g > h [noborn=QCD]`, `/ Z`, `QED=2`): it is translated into the settings
below (`process.loop_coupling_orders`, `process.loop_induced`,
`process.max_coupling_orders`, `process.squared_coupling_orders`,
`generation.particle_veto`); see
[MG5_aMC process syntax](command-line-interface.md#mg5_amc-process-syntax) for
the table, the conflict rule and what stays refused.

### Squared-order sector selection

`process.squared_coupling_orders` selects the squared-coupling-order sectors a
one-loop request serves, with MG5_aMC's constraints (`QCD^2<=4`, `QED^2==6`,
`QED^2>2`, also `<` and `>=`; written in the process as on an MG5_aMC line,
or in the card):

```toml
[process]
entries = [{ expression = "u u~ > d d~" }]
loop_coupling_orders = ["QCD", "QED"]
coupling_order_policy = "explicit"
squared_coupling_orders = ["QCD^2<=4", "QED^2<=6"]
```

A sector is served when its power of every named order passes (a missing
order has power 0; powers count the fundamental couplings, g_s and e, as
MG5_aMC's do). Only the virtual is computed, so the constraints read the
squared orders of the virtual's sectors, as MadLoop's `[virt=...]` reads
them: a Born-interfered sector is the Born x one-loop interference
2 Re(B* V) at the order Born + loop, a loop-induced sector the
loop x loop order l + l'. For the user example `u u~ > d d~ QCD^2<=4
QED^2<=6 [QCD QED]` the four interference sectors QCD^6, QCD^4 QED^2,
QCD^2 QED^4 and QED^6 become the last three (QCD^6, the QCD correction to the
QCD Born squared, is dropped). The served sectors are the only ones reported
and summed in the total, alike in Python (`sectors`, `values`,
`evaluate_orders` and its sums), in the CLI tables, in `--json` and in the
native SDK records (the artifact holds only them). The Born squared orders
are reported as before. Generation skips the loop amplitude orders that no
served sector pairs (a loop order every one of whose Born or loop partners
lands outside the selection); the Born and the loop orders some served sector
reads are generated as without the selection, so a served sector equals the
same sector of the unrestricted run. A selection keeping no sector of a
process is refused (`squared-order-selection`). Note: MG5_aMC's full NLO
mode (aMC@NLO, `[QCD]` with reals) applies squared-order constraints to the
Born-level orders; pyAmpliCol computes the virtual only and follows MadLoop's
reading above.

A process has one initial particle (a 1 -> n decay, `t > b w+`) or two. A
decay is averaged over the decaying particle's helicities and colours only;
its momenta are usually those of its rest frame. With
`process.loop_coupling_orders` the one-loop decay (1 -> 2, 1 -> 3, QCD and
electroweak) takes the decaying particle at its real mass with zero own
width: fix that width to zero in `[loop.preparation] fixed_parameters`
wherever the particle propagates (`WT = "0"` for `t > b w+ g`, as the
`coloured-width` guard asks; an electroweak request asks it of every
propagating width) and under the complex-mass scheme, which keeps external
states stable (`cms-external-width`). Its field
renormalisation is the model's, real on-shell (MadLoop's convention: the
absorptive part of its self-energy at its mass is dropped). Decay chains
(`t > b w+, w+ > e+ ve`) are refused (`madloop-syntax`).

A one-loop request (`process.loop_coupling_orders`) routes its concrete
processes without a Born amplitude within their coupling-order limits
(loop-induced: `g g > h`, `g g > z z`, `h > g g`, MG5_aMC's `[noborn=QCD]`;
the matrix element is the loop-squared |A_loop|^2) by `process.loop_induced`:

| Value | Served |
| --- | --- |
| `"auto"` (default) | a request none of whose processes has a Born is served loop-induced; in a mixed request (`p p > z z`) the Born members are served and the Born-less ones (`g g > z z`) skipped with a typed `loop-induced` record |
| `"skip"` | nothing loop-induced; a purely loop-induced request is refused (`loop-induced`) |
| `"only"` | only the Born-less processes, loop-induced; the Born members are skipped (`born-in-loop-induced-mode`, refused for a request without a Born-less member) |
| `"include"` | both kinds of a mixed request, each concrete process its own contribution, never summed: the Born members as Born-interfered virtuals (runtime `rusticol.loop-runtime.v4`), the Born-less ones loop-induced (`rusticol.loop-runtime.v5`); separate process entries get both kinds in one artifact under `"auto"` too |

A loop-induced process takes the lowest loop-amplitude orders its loops reach
(`coupling_order_policy = "minimal"`, by the model's coupling hierarchy; with
`"explicit"` every order within `process.max_coupling_orders`), full colour only
(`loop-induced-colour-accuracy`), and fixed widths in its tree propagators
(the complex-mass scheme, when on, applies everywhere and keeps external states
stable). A process every loop of which has a single coloured attachment
(`h > g a`, `z > g a`: Tr T^a = 0) is an exact colour zero and served as
such. A Born-less process that reaches no loop at all is refused, or skipped
in a multiparticle request (`no-loop-amplitude`). The dry run lists the kind,
the inferred loop orders and their loop x loop sectors, the loop orders that
are exact colour zeros (`colour_zero_loop_orders`, `exact_colour_zero`).
Generation stores |A_loop|^2 at full colour (artifact capability
`rusticol.loop-runtime.v5`); `Runtime.evaluate` returns a `VirtualEvaluation`
with `contribution = "loop-induced"`, empty Born fields and the poles
`"all"` or `"none"` (`"uv"` and `"ir"` are refused: the UV and IR parts of a
square are not additive). The computed poles vanish (a necessary-only
finiteness cross-check); with the stability checks each lane diagnostic also
carries the amplitude-level finiteness ratio (`finiteness`: the amplitude's
poles in the colour-metric norm against their pre-cancellation scale, of the
order of the unit roundoff). Zeros are never declared by a physics rule
(Landau-Yang, Furry, J_z). Two exact zeros are proven by the engine's own
exact algebra: an exact colour zero (every colour coefficient vanishes at
N_c = 3), and an exact fold zero (below). Every other vanishing
|A_loop|^2 is reported as zero within its absolute estimate, `|value| <=
E` with the estimate's `absolute` E and `magnitude` S (the size of what
cancelled).

Generation folds the loop chains of every loop-induced process (on by
default; switch it off with `[generation] loop_induced_folding = false`,
the CLI flag `--no-loop-induced-folding`, or
`GenerationConfig(loop_induced_folding=False)`). Within a loop family,
chains whose numerators are exactly proportional with a rational ratio,
such as a quark loop's two orientations with vector or scalar couplings or
the up- and down-type copies of a photon loop, are dressed once with their
combined colour weights. An exact test decides this per process, with no
physics rule: every input of the dressing is replaced by a random value and
each identity is checked in the prime field F_p, p = 2^61 - 1. Its stated
failure probability is `[generation] helicity_filter_failure_probability`
(default 1e-12; 0 folds nothing), the same setting as the helicity filter.
Chains whose orientations differ by an axial coupling, and ratios that are
complex or go through an irrational constant or a model parameter, fail the
test, and those chains stay unfolded. A group whose weights cancel exactly is dropped. A process
left with no chain and no counterterm is an exact fold zero (`g g > a a a`,
`g g > h a`): its value is exactly 0, and the result's detail, the runtime's
`inspect()` record (`exact_fold_zero`, `fold_certificate`) and the native
SDK's capabilities record (`fold_zero`) carry the certificate with its
failure bound. Folding changes values at the rounding level only. The
artifact records the fold per process in its generation filters
(`loop_induced_fold`): prime, seed, points, degree bound, identities
certified, failure probability and bound, and the counts of chains before
and after, groups, chains folded and zero groups. With folding off the
artifact is the unfolded one, and a vanishing |A_loop|^2 is again a
numerical zero within its estimate.

Generation can also probe every loop-induced process (off by default; enable
with `[generation] loop_induced_probes = true`, the CLI flag
`--loop-induced-probes`, or `GenerationConfig(loop_induced_probes=True)` in
the `RunConfig` given to `Generator`). The probes run at one point (the
validation point farthest from the tree poles, lifted to exact momentum
conservation), on the process's full tree kernels with every width fixed to
zero (the complex-mass scheme keeps its complex masses):

- **finiteness**: the amplitude's poles must vanish;
- **Ward**, for each external gluon and photon species: the amplitude with
  one polarisation replaced by its momentum must vanish;
- **Goldstone**, for an external massive vector of a 't Hooft-Feynman gauge
  request: the identity k.A(V) = eta M_V A(G) must hold.

Each is judged as `pyamplicol check` judges it, row by row and Laurent
coefficient by coefficient: a row passes iff its residue R < K P, P its
physical reference (the norm of its physical finite amplitude; for
Goldstone the larger side of the identity), K `check.tolerance`, by default
the requested relative accuracy (`evaluation.reduction_target`, default
1e-5); a known-zero reference (the poles on both sides of the Goldstone
identity) passes iff R < K T, T its term scale, labelled term-relative; a
reference that may be noise is settled by double-double at the same point;
a tolerance, not a certificate ([command-line guide](command-line-interface.md#check)).
A row with no term at all is vacuous (skipped); a probe every row of which
is vacuous has nothing to test (the amplitude vanishes identically): it is
recorded with a warning and does not refuse the process. Every probe runs in binary64 first. A probe binary64 does not
pass, or whose point the reduction backend refuses in binary64, runs again in
double-double on the same point, and the double-double run decides it. A
failure (R >= K S) refuses the process (`loop-induced-probe`);
`[generation] allow_failed_probes = true` (CLI `--allow-failed-probes`)
stores it anyway, with the failure recorded. A probe whose R or S cannot be
computed (a non-finite value, or a point every carrier refuses), or whose
only misses are helicity rows below numerical resolution (rule 6 of the
[command-line guide](command-line-interface.md#check); their count is
recorded as `below_resolution`), is recorded as inconclusive, never a pass,
and logged as a warning; generation continues. `allow_failed_probes` does nothing while the probes are off.

The outcome is recorded in the artifact's generation filters
(`loop_induced_probes`): K (`tolerance`), per probe the carrier that decided
it, its verdict and largest R / S (`worst`), the reason for a double-double
rerun and the time, plus the time of each stage and the inconclusive probes
(`inconclusive`). The probes reduce on NinjaRS (recorded). A `goldstone`
entry reads `status = "not-run"`, with the refusals, when no Goldstone side
of the request could be generated. With the probes off the record reads
`{"status": "off"}`: not run, never a pass. An exact colour zero records
`exact_colour_zero` either way.

What the probes guard is the model and the generation, not the artifact's
numbers. Nothing in the written artifact or at run time depends on them: the
stored plan and the evaluated values are bitwise the same with and without
them.

- The Ward probe checks the R2 completeness of the UFO. A missing or wrong R2
  vertex changes only the finite part, which the poles cannot show.
- The finiteness probe checks that no loop family is missing, that no
  family was wrongly dropped as scaleless, and that the master integrals
  are right.
- The Goldstone probe checks the Goldstone-side vertices and counterterms.

Enable them when you generate from a new or edited loop UFO. Their cost,
measured on the loop-induced 2->3 and 2->4 rows of loop_sm (one pinned core
of a loaded host): 3.3-13 s per 2->3 process against 2.5-14 s for the
engine's own generation (the probe slice, a second generation of the
process, is 3-5 s of it); 18 s and 29 s for g g > h h g g and g g > h g g g
(engine generation 5 s and 8 s); 93 s and 103 s for g g > a a g g and
g g > z z z z (engine generation 11 s and 9 s). No probe needed the
double-double rerun there. Running every probe in double-double instead, as
generation did before, took 5-195 s per 2->3 process, 7 and 13 minutes for
g g > h h g g and g g > h g g g, and 70 and 74 minutes for
g g > a a g g and g g > z z z z. On the electroweak UFOs the probe slice and
each Goldstone slice generate the process again, so the probes cost one
generation of the process or more (e+ e- > g g g: 43 s, of which 37 s is the
probe slice, against 43 s for the engine's generation).

The probes guard generation; `pyamplicol check` runs the same loop-induced
checks on demand, at several points, and the pole check against Catani's
operator and the Ward check for Born-interfered processes too, on a card's or
an artifact's request regenerated in memory
([command-line guide](command-line-interface.md#check)). Its card section:

```toml
action = "check"

[evaluation]
artifact = "artifacts/loop_gg_zgg"   # omit to check the card's own request

[check]
points = 3          # seeded phase-space points per process
seed = 12345        # default: generation.validation.seed
precision = "auto"  # binary64, then double-double where it fails; or one carrier
# tolerance = 1e-5  # K of the rule R < K P; default: evaluation.reduction_target
# model = "my_ufo"  # default: model.source (an artifact: the source it records)
# sqrt_s = 2000.0   # a scattering's energy; default: the validation convention
# arbitrary_digits = 50  # the auto ladder's arbitrary-precision rung; default: 64
```

Generation also drops the helicity rows of a loop-induced process that are
zero before the loop integration (every numerator vanishes identically),
tested exactly modulo the fixed prime 2^61 - 1 at random points. Over the
random points, the chance that it drops a row that is not zero is at most
`[generation] helicity_filter_failure_probability` (default `1e-12`; `0`
drops nothing and skips the test); the bound does not cover the rare case
where the prime itself divides a coefficient built from the model's
constants. Rows are
dropped only when the process has no counterterm contribution (no R2 or UV
counterterm vertex reaches it, e.g. g g > h a); otherwise every row stays
live and the test is not run. It never drops every row of a process. The
verdict is recorded in the artifact's generation filters
(`loop_induced_helicity_filter`).

`flavor_scheme`, `max_quark_lines`, and coupling-order settings constrain that
expansion. Coupling-order names come from the selected model: the generic
engine treats them as model-defined filtering and scheduling data and does not
assign arbitrary names fixed QCD or electroweak meanings.

### Process groups

Four `process` fields control which subprocesses are recorded as sharing one
matrix element in the artifact's `process-groups.json`:

```toml
[process]
flavor_blind = false                 # generate one subprocess per flavour class
consider_charge_conjugation = true   # also relate charge-conjugate subprocesses
only_unit_multiplier = false         # accept numerical relations only with factor 1
analyze_process_groups = "none"      # or "numerical", run after generation
```

`flavor_blind` is an assumption, not a check: members whose flavour relabelling
is not a symmetry of the model couplings are reported with a warning.
`consider_charge_conjugation` matters only with `flavor_blind` or numerical
analysis, and only for tree-level requests: one-loop flavour grouping
generates charge-conjugate subprocesses separately (the dry run and the
generation say so). See
[Group equivalent subprocesses](command-line-interface.md#group-equivalent-subprocesses)
for the CLI flags and the `group-processes` command, and
[Process Grouping](process-grouping.md) for the full description.

## Color accuracy and LC layout

```toml
[color]
accuracy = "lc"                 # lc, nlc, full, strict-lc or strict-nlc;
                                # unset: lc for tree requests, full for
                                # one-loop requests
contraction = "auto"            # auto, direct, or symmetric-group-fft
fft_basis = "adjoint"           # trace or adjoint; used by FFT contraction
lc_flow_layout = "topology-replay"
graded = false                  # split trees by power of N_c
adjoint_dense_max_gluons = 12   # tuning: automatic DDM basis up to this size
fused_selector_max_sectors = 128 # tuning: all-colour selector lane bound
```

The last two are tuning settings with no effect on capability: above
`adjoint_dense_max_gluons` adjoint labels the automatic tree basis prefers the
(equally exact) trace basis, and above `fused_selector_max_sectors` colour
sectors no auxiliary all-colour lane is built for runtime helicity selection
(topology replay then runs once per sector; omit the key's bound with
`--set color.fused_selector_max_sectors=null` to always build it).

| Accuracy | Resolved color output |
| --- | --- |
| `lc` | One entry per physical leading-color flow. |
| `nlc` | One contracted color entry per helicity. |
| `full` | One contracted color entry per helicity (one per N_c degree with `graded = true`). |
| `strict-lc` | One contracted color entry per helicity: the leading N_c degree. |
| `strict-nlc` | One contracted color entry per helicity and N_c degree (three degrees). |

For tree requests, `lc` and `nlc` are the *inherited* colour approximation:
the colour matrix is truncated in `N_c` while amplitude coefficients stay at
`N_c = 3`, including the `1/3` of the U(1)-subtraction (Fierz) pieces that join
quark lines. For one-loop requests, `lc` and `nlc` are the loop engine's
formal-N_c projection (every U(1)-subtraction piece graded, each squared
coupling-order sector truncated at its own leading degree; see the one-loop
section below), and `strict-lc`, `strict-nlc` and `graded` are refused.
One-loop `lc` and `nlc` are not implemented yet for QED or mixed QCD+QED
corrections (`lc-electroweak-corrections`; full colour serves them, see
[One-loop QCD+QED](electroweak-and-madloop.md)).
For trees, `strict-lc` and
`strict-nlc` are the formal 1/N_c expansion of the squared amplitude: every
U(1)-subtraction piece counts as a power `1/N_c`, LC keeps the leading degree
`P` and NLC the degrees `P`, `P-1` and `P-2`, and `N_c = 3` is inserted after
the truncation, so SU(N_c) identities such as colour conservation hold degree
by degree. For example the colour factor of `u d > u d` is `(N^2 - 1)/4`
exactly, `(N^2 + 1)/4` at inherited LC and `N^2/4` at strict LC; see
[Correlation Conventions](../correlator-conventions.md#strict-colour-the-formal-1n_c-expansion).
Since a tree request defaults to `lc`, compare a tree with a full-colour
reference (MadGraph standalone, an analytic formula, a loop-induced |A|^2)
at `accuracy = "full"`: at `lc` the gluon pair of `g g > h` (HEFT) carries
`N^2` instead of `N^2 - 1`, exactly 9/8 of the full-colour value.

Strict tree artifacts report their value split by N_c degree (graded output:
`Runtime.evaluate_graded`, the contracted colour axis of `evaluate_resolved`,
and `NativeRuntime::evaluate_graded_f64` and
`evaluate_graded_with_precision` in Rust). `graded = true` gives the same
split of full colour, every degree. Graded tree output is implemented in the
compiled lane (strict and graded requests select `execution_mode = "compiled"`
under `auto`; other explicit modes are refused) with the direct contraction
and the complete colour basis (no `process.max_color_sectors`,
`reference_color_order` or `selected_color_sector_ids`).

LC offers two complete-coverage layouts:

| Layout | Best suited to |
| --- | --- |
| `topology-replay` | Default: one selected flow with a helicity sum. |
| `all-flow-union` | All flows with one selected helicity. |

Both preserve all physical flows and helicities for runtime selection.
`all-flow-union` is LC-only and is incompatible with truncated color coverage and,
in compiled and eager modes, with generation-fixed color or helicity coverage.

For contracted NLC/full output, `symmetric-group-fft` evaluates the same exact
colour interference as `direct` while Fourier-transforming certified
permutation orbits and retaining all other terms as direct residuals. It is
available for `recurrence` and `on-the-fly`; compiled/eager execution and LC
flows deliberately reject explicitly forced FFT.

The default `contraction = "auto"` tries FFT for NLC/full recurrence and
on-the-fly execution, falling back to direct contraction when an FFT plan is
unsupported. LC, compiled/eager execution, and correlated generation use
direct contraction and the trace basis. The effective configuration can retain
`"auto"` until per-process selection.

The default `fft_basis = "adjoint"` enables adaptive exact-basis selection.
The requested option and the mathematical representation are
distinct: generation chooses a certified Del Duca–Dixon–Maltoni (DDM) reduction
where available, and otherwise keeps the exact representation appropriate to
the process.

| Process domain | Actual representation |
| --- | --- |
| Certified Yang–Mills trees | Two-anchor DDM half-ladders. |
| Certified single-insertion scalar HEFT, with gluons and one Higgs | DDM half-ladders; the two-gluon case is the single delta tensor. Use explicit `HIG = 1`. |
| One quark–antiquark line, with optional colour singlets | Fundamental chain, already fixing both quark endpoints. |
| Multiple quark lines | Exact products of fundamental chains and all endpoint routings; not a Melia/Johansson–Ochirov primitive decomposition. |
| Colour singlets only | The trivial singlet tensor. |
| Adjoint interactions without a DDM certificate | Original trace tensors, without assuming amplitude identities. |

For `n` external gluons, a certified DDM reduction retains `(n-2)!` ordered
amplitudes instead of `(n-1)!`. Count only the gluons, not a colourless Higgs.
This removes redundant orderings without changing colour accuracy. A quark
process need not become smaller or faster: retaining its existing fundamental
chains is a deliberate exact choice, not an adjoint reduction.

Generation records `fft_basis_selection`, with `requested`, `actual_basis`,
`name`, `reason`, `permutation_degree`, and `tensor_count`. For fundamental
chains, `actual_basis = "trace"` identifies the existing metric implementation,
while `name = "fundamental-chain"` or `"fundamental-chain-products"` identifies
the tensors. The tensor count excludes traversal aliases and is not a rank
claim at fixed `Nc`. Use these recorded fields when comparing artifacts.

Explicit `fft_basis = "trace"` keeps the original FFT representation.
`contraction = "direct"` opts out of FFT and ignores `fft_basis`. Explicit
`contraction = "symmetric-group-fft"` forces FFT and retains errors for
unsupported plans, LC, and compiled/eager execution. Forced adjoint FFT cannot
be combined with correlated generation; correlations retain their separate
direct contraction path.

This is an exact contraction algorithm, not an approximation. Its speedup is
process-dependent: a small certified symmetry subgroup or a residual-dominated
contraction can make the FFT and direct curves scale similarly. Keep the
direct result as the baseline when characterizing a new process family.
For the adjoint basis, single-helicity full-colour recurrence benchmarks of
`g g > (n-2) g` on one core showed it faster than trace for `n >= 6`: at
`n = 10` it evaluated 3.9x faster per sample (57.8 versus 227 ms), generated
4.2x faster and used 2.4x less memory during generation. Below `n = 6` the two
bases are comparable, so compare setup and warmed runtime for other workloads. See
[FullColor FFT Profiling](fullcolor-fft-profiling.md) for the resumable
comparison driver and published snapshots.

```toml
[color]
accuracy = "full"
contraction = "symmetric-group-fft"
fft_basis = "adjoint"  # for example, built-in-sm with g g > g g g

[evaluator]
execution_mode = "recurrence"
```

This example forces FFT. Omit `contraction` and `fft_basis` to use automatic
adjoint selection with direct fallback. Use `execution_mode = "on-the-fly"`
for the compact OTF lane. The matching forced-FFT CLI shorthand is
`--fft adjoint --color-accuracy full`; `--fft trace` forces the original trace
path. Both require an explicit NLC/full accuracy setting (on the command line
or in the card). Use `--color-contraction direct` to opt out.

## Execution mode and evaluator backend

The accuracy, contraction, and execution choices on this page describe
ordinary Born evaluation. [Born Correlations](../correlators.md) are a separate
opt-in declaration: pass `CorrelatorConfig` as `correlators=` in Python or use
`generate --correlators declaration.json`. There is no `[correlators]` TOML
section. `color.accuracy` selects LC, NLC or full colour for the correlated
matrix contraction; all three retain complete underlying amplitudes. The
path records direct contraction, compiled execution, and numerical current
reuse off. Conflicting requested settings
are retained in provenance with those explicit adjustments.

Correlated generation rejects partial colour/helicity coverage and append
mode. Numerical spin vectors are supplied later through the Python runtime,
not through the generation card or declaration file.

```toml
[evaluator]
execution_mode = "compiled"     # auto (default), recurrence, compiled, eager, on-the-fly
backend = "jit"                 # jit, asm, cpp
batch_size = 128

[evaluator.jit]
optimization_level = 2
compress = "auto"               # true for compiled JIT O2; false for other modes/levels
```

### Execution modes

| Mode | What is stored in the process artifact |
| --- | --- |
| `recurrence` | Compact current-recursion schedules over prepared local kernels. |
| `compiled` | Process-wide stage evaluators compiled during generation. |
| `eager` | Compact DAG invocation tables over prepared local kernels. This mode is being deprecated. |
| `on-the-fly` | A compact process seed; the selected LC query family, or contracted NLC/full family, is constructed on first use. |

`auto` is the default: it takes `recurrence` for a tree request, `compiled` for
strict or graded tree colour, and the one-loop engine (recorded as
`loop_recurrence`) for a one-loop request, which takes no other mode. Use
`compiled`, `recurrence` or `on-the-fly` in place of `eager`: what the eager mode
does not serve is refused with a typed error that names the modes that do.

Eager, recurrence, and on-the-fly require a compatible prepared `.pyamplicol-model` kernel pack; `built-in-sm` selects the
packaged JIT O2 pack automatically. Raw JSON/UFO model IR normally uses
`compiled` unless you first create a prepared bundle.

Ordinary recurrence, compiled, and eager generation may fix
`process.selected_color_sector_ids`, `process.selected_source_helicities`, or
both at generation time when a deliberately specialized artifact is useful.
Omit them to retain reusable runtime selectors. On-the-fly keeps selection at
runtime instead: its last warmed family is retained until another selector is
requested.

For reusable contracted recurrence artifacts, generation persists one shared
all-helicity physical-colour plan plus an exact per-helicity dispatch sidecar.
Cold selector binding copies only the dependency-closed active row groups;
warmed evaluation does not scan helicity-support masks. This companion belongs
to recurrence execution. On-the-fly instead constructs the requested family
from its compact process seed on first use and caches that family; compiled and
eager artifacts retain their own execution layouts.

On-the-fly is native binary64 only. LC retains physical flow and helicity
selection without materializing either LC layout. NLC and full colour expose
one contracted color component, accept helicity selection, and reject LC-flow
selectors. Their cold family is correctness-oriented and may become
impractical at high multiplicity. For on-the-fly generation,
`evaluator.optimization.cores` requests query-construction workers for the cold
warm-up; it does not make steady-state numerical evaluation use that many
threads. See [Generation Modes and Evaluators](generation-modes-and-evaluators.md)
for the distinct lifecycle of each mode.

### Backends

| Backend | Notes |
| --- | --- |
| `jit` | Default direct SymJIT application. Compiled O1/O2 artifacts are portable on supported 64-bit little-endian hosts; prepared packs use exact O2. |
| `asm` | Target-native Symbolica assembly evaluator. |
| `cpp` | Target-native generated C++ evaluator. |

Explicit JIT O0/O3 and ASM/C++ artifacts remain target-native. See
[Artifacts and Portability](artifacts-and-portability.md).

## Generation validation

```toml
[generation.validation]
enabled = true
samples = 2
seed = 12345
relative_tolerance = 1e-12
absolute_tolerance = 1e-300
post_build_validation = false
max_resolved_components = 1000000  # null: check every resolved component
```

Generation validation checks symbolic/numerical construction before
publication. Structural artifact checks always run. The optional
`post_build_validation` reopens the finished artifact and evaluates it again;
it is disabled by default because its cost can dominate large process builds.
For a one-loop request, it also keeps every generated subprocess in memory
until the artifact is validated (its reference executor), so the memory of a
multiprocess one-loop generation grows with the number of subprocesses when
post-build validation is on; without it, a written subprocess is released
before the next one is generated.
Enable it when you explicitly want that additional runtime smoke:

```console
pyamplicol generate --card run.toml \
  --set generation.validation.post_build_validation=true
```

The v2 engine's post-build validation compares the reopened artifact with
its reference executor in binary64 at `relative_tolerance` (Borns per
coupling order, virtual Laurent coefficients relative to their sector's
largest one). A validation point where the two binary64 values miss that
tolerance is checked again, alone, against the reference at 32 digits, in
both carriers: the artifact in double-double must agree to the same
`relative_tolerance`, its binary64 Borns to `relative_tolerance` and its
binary64 virtuals to the larger of `relative_tolerance` and their own
stability estimate (one exact rotation and the reduction-direction check),
an estimate that must exist and not exceed 1e-9. A binary64 virtual off by
more than the tolerance is thus accepted only where binary64 itself
estimates that it cannot resolve the tolerance (an ill-conditioned point),
and a defect of either carrier beyond that is refused. An accepted point is
reported as a warning of the `pyamplicol.generation` logger with its
deviations and estimates. This costs one double-double and one checked
binary64 evaluation of the artifact and one 32-digit reference evaluation
per re-checked point; the 32-digit reference dominates, about 9 to 11 times
the binary64 one (7.8 s against 0.7 s for d d~ > g g at NLC with five
colour outputs, 60 s against 6.9 s for u u~ > g g g at NLC with four). The
estimate cap is the larger of `relative_tolerance` and 1e-9: at high
multiplicity, where binary64 estimates can exceed 1e-9, validate with a
`relative_tolerance` that binary64 resolves.

## Numerical current reuse

Certified current-relation reuse is an opt-in optimization. It is off by
default because its high-precision probes are costly at generation time;
enable it to search for additional reuse. It prefers exact
structural proofs and may apply independently verified high-precision equal,
opposite, or zero relations. The artifact records the evidence, tolerances,
probe derivation, replay identity, and whether a structural proof was present.

This configurable discovery pass applies to ordinary recurrence, compiled,
and eager generation. On-the-fly uses its compact source projection instead
and does not run relation discovery. Correlated generation always disables
this pass to preserve arbitrary external vector-source dependence.

`diagnostic` records deterministic candidates and their exact replay without
changing the generated evaluator. `certified-reuse` may apply a relation only
after its independent verification pass succeeds; it emits one warning when
an applied relation has numerical evidence but no structural proof. Malformed,
non-finite, unstable, or stale evidence fails closed and is never reused.

Discovery and application are reported separately. For contracted NLC/full-colour
recurrence, independently verified equal and zero-current relations can be
applied even when the same pass also finds opposite-current relations. The
opposite relations remain recorded but are not applied in that layout; their
currents retain their original computation. Existing helicity/flow-selector
restrictions still apply. No relation search is deferred to the first evaluation.

Enable the search with:

```console
pyamplicol generate --card run.toml --numerical-current-reuse
```

Or in TOML:

```toml
[generation.relation_discovery]
mode = "certified-reuse"        # off (default), diagnostic, certified-reuse
```

`--no-numerical-current-reuse` restates the default and overrides a card that
enables the search.

The exhaustive probe, precision, seed, and tolerance fields are documented in
`all_options.toml`.

## Evaluation card

```toml
schema_version = 1
action = "evaluate"

[evaluation]
artifact = "artifacts/pp_zjj"
process = "d d~ > g z g"
precision = 16
resolved = true
model_parameters = "data/model_parameters.json"
momenta = "data/pp_zjj_momenta.json"

[output]
format = "human"                # programmatic/config provenance default
color = "auto"                  # auto, always, never
progress = "off"                # auto, tty, log, off
```

`helicity_ids` and `color_flow_ids` may be added under `[evaluation]`. Empty
lists mean complete retained coverage. `orders = true` (instead of `resolved`)
splits the totals by squared coupling order (recurrence, compiled and on-the-fly
tree artifacts, and one-loop artifacts; not with `correlated_requests`).

For a saved virtual artifact, use the same card with `resolved = false` and
explicit scale input. The optional arithmetic choice applies before model
parameter binding:

```toml
[evaluation]
artifact = "artifacts/virtual"
process = "gg"
momenta = "data/points.json"
arithmetic = "arbitrary"        # double, double-double, arbitrary
precision = 70
mu_r2 = "1000000"              # exact text, positive scale squared
# mu_r2_file = "data/scales.json"  # alternative: one exact value per point

[loop]
r2_strategy = "model"          # auto or an available complete artifact strategy
```

`mu_r2` and `mu_r2_file` are mutually exclusive. Quote scalar `mu_r2` in TOML
to preserve its decimal value exactly. The scale file accepts numeric or string
JSON entries. No `[process].loop_coupling_orders` declaration is needed to load
an existing virtual artifact. See [virtual CLI evaluation](command-line-interface.md#saved-virtual-artifacts)
for output shapes and currently available features.

Partial numerical returns use the same option as the Python runtime:

```toml
[evaluation]
artifact = "artifacts/virtual"
momenta = "data/points.json"
arithmetic = "double"
mu_r2 = "1000000"
on_failure = "return"         # default: "best-effort"
```

`on_failure` takes `"best-effort"` (the default, also when unset or null),
`"return"` or `"raise"`. With the default, a point that no configured
alternative accepts (the reduction backend's own acceptance checks, `auto`'s
per-point fallback) is returned with its best available value (the unchecked
reduction's), its refusal and an uncertainty, status `best-effort`; a point
with no value at all is an unavailable row; nothing is printed per point (the
result's `statuses` and `warnings` carry it). With `on_failure = "return"`,
numerical failures become unavailable whole-point rows with diagnostics
(`null` in JSON), without a best-effort evaluation; `"raise"` (the default
before 1.0.3) stops the call at the first such point with `EvaluationError`.
Valid zero values remain zero. Invalid
inputs and unsupported features still raise errors for the whole call; on v2
runtimes this includes a non-positive `mu_r2` (`ValueError`). A scale at which
a counterterm coupling is not finite in the lane's arithmetic (for example
`mu_r2 = "1e-400"` in binary64) is a numerical failure of the points at that
scale only: the others keep their values, and with `"raise"` the
`EvaluationError` names the first failed point. This setting applies only
to virtual `evaluate`, including resolved output, and is not silently used by
profiling or generation.

The precision-rescue policy `[evaluation.stability]` (`higher` carriers, the
two tolerances, `verify_successful`, and the CLI options `--stability-higher`,
`--stability-relative-tolerance`, `--stability-absolute-tolerance` and
`--verify-successful`) was removed with the legacy loop engine, the only one
that served it: any value other than the defaults is refused ("evaluation.stability
(the precision-rescue policy ...) was removed ..."). v2 evaluations return
stability estimates instead and leave escalating the arithmetic to the caller
(below); the built-in rescue is a Python API option only
(`evaluate(..., stability=VirtualRescuePolicy())`,
[Python API](python-api.md#stability-rescue-one-loop-virtuals)).

### Runtime options

The settings of a loaded one-loop runtime (its reduction backend, carrier,
pole selection, failure policy, stability checks, threads, ...) are supplied
the same way in every interface: as keywords or flags one by one, or together
in a short **runtime-options TOML**, a file with an `[evaluation]` table
(example: [`examples/data/runtime_options.toml`](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/data/runtime_options.toml)):

```toml
[evaluation]
reduction = "tirust"
lane_rescue = true
arithmetic = "double"
poles = "none"
on_failure = "return"
threads = 4

[evaluation.stability_checks]
rotation_count = 1
reduction_direction = true
rescaled = true
```

| Interface | The TOML | One setting |
| --- | --- | --- |
| CLI | `pyamplicol evaluate ARTIFACT --card options.toml` (the run card) | its flag (table below) |
| Python | `Runtime.load(artifact, options=...)`: a path, a TOML text or a parsed mapping (a one-line string is a path when it names an existing file, else TOML; neither: refused naming both) | its keyword |
| C SDK | `rusticol_virtual_set_options(handle, toml_text)`; `rusticol_virtual_open_with_options(path, process, parameters_json, r2_strategy, toml_text, &handle)` | its setter |
| C++ / Fortran / Rust SDK | `VirtualRuntime::set_options` / `set_options_file` / `with_options`; `runtime%set_options`, `runtime%load(..., options_toml=)`; `Runtime::set_options` / `set_options_file` / `open_with_options` | its setter |

The keys read, every one also settable on its own:

| Key (`[evaluation]`) | SDK setter (`rusticol_virtual_...`) | Python keyword | CLI flag (`evaluate`) |
| --- | --- | --- | --- |
| `reduction` | `set_reduction` | `Runtime.load` / `evaluate(reduction=)` | `--loop-reduction` |
| `reduction_target` | `set_reduction_target` | `Runtime.load` / `evaluate(reduction_target=)` | `--reduction-target` |
| `reduction_unchecked` | `set_reduction_unchecked` | `Runtime.load` / `evaluate(reduction_unchecked=)` | `--reduction-unchecked` |
| `lane_rescue` | `set_lane_rescue` | `Runtime.load` / `evaluate(lane_rescue=)` | `--lane-rescue` / `--no-lane-rescue` |
| `arithmetic` | `set_arithmetic` (its name) | `Runtime.load` / `evaluate(arithmetic=)` | `--arithmetic` |
| `precision` | `set_arithmetic` (its digits) | `Runtime.load` / `evaluate(precision=)` | `--precision` |
| `poles` | `set_poles` | `evaluate(poles=)` | `--poles` |
| `on_failure` | `set_on_failure` | `evaluate(on_failure=)` | `--on-failure` |
| `kinematics_improvement` | `set_kinematics_improvement` | `Runtime.load` / `evaluate(kinematics_improvement=)` | `--kinematics-improvement` |
| `kinematics_improvement_binary64` | `set_kinematics_improvement_binary64` | `Runtime.load` / `evaluate(kinematics_improvement_binary64=)` | `--kinematics-improvement-binary64` |
| `stability_checks.rotations` | `set_stability_checks` (`rotations`) | `evaluate(stability_checks=VirtualStabilityChecks(rotations))` | `--stability-rotation` |
| `stability_checks.rotation_count` | `set_stability_checks` (`rotation_count`) | `evaluate(stability_checks=VirtualStabilityChecks(count))` | `--stability-rotations` |
| `stability_checks.reduction_direction` | `set_stability_checks` (`reduction_direction`) | `evaluate(stability_checks=VirtualStabilityChecks(..., True))` | `--stability-reduction-direction` |
| `stability_checks.rescaled` | `set_stability_checks` (`rescaled`) | `evaluate(stability_checks=VirtualStabilityChecks(..., rescaled=True))` | `--stability-rescaled` |
| `stability_checks.floor_weight` | `set_stability_floor_weight` | `evaluate(stability_checks=VirtualStabilityChecks(..., floor_weight=))` | `--stability-floor-weight` |
| `threads` | `set_threads` | `Runtime.load(threads=)` | `--threads` |

The **floor weight** (`stability_checks.floor_weight`, a finite
non-negative number) weighs the first-order term of a loop-induced
estimate's rounding floor, w x 2^14 u (N S' + S N'), with N the size of the
computed amplitude and S the size of what cancelled in it, per side of
|A|^2. The floor stands for the roundings no stability check samples. With
w = 1 it has its calibrated coverage: on 95,857 binary64 reference points
of both backends, every point the previous floor covered stays within ten
times E and fewer than 1 in 10^4 exceed E. Unset, the default depends on
the highest-point loop the process reduces, in whole floor units (w x
2^14): 2^14 units (w = 1) up to pentagons, 2^8 (w = 2^-6) for hexagons, 4
(w = 2^-12) for heptagons and above, not extrapolated beyond. Box and
pentagon processes have misses below the calibrated count; the hexagon
value rests on a small sample (2,662 reference points), and the heptagon
value on projections of stored estimates (693 points), where the full floor
overestimates the error by about four digits and 4 units leave a typical
one-digit overestimate (g g > z z g g g). w = 0 leaves twice the checks
plus the second-order term (16 u)^2 S S', which keeps an exact zero "zero
within its estimate". A weight that is set applies to every process.

The weight has one precedence, resolved per call: a rescue level's own
`floor_weight` (`VirtualRescueLevel(..., floor_weight=)`), else the call's
checks' (`evaluate(stability_checks=VirtualStabilityChecks(...,
floor_weight=))`), else the runtime options' (`stability_checks.floor_weight`,
the CLI flag), else the process's default. A layer that names no weight keeps
the one below it (a call requesting one rotation without a weight keeps the
runtime options' weight). A weight given without any check runs no check: an
ordinary call forms no estimate, and the weight reaches the estimates the call
forms with checks of its own (the best-effort pass, the profile's default set,
the levels of a rescue policy). Empty checks per call
(`VirtualStabilityChecks()`, no check and no weight) still select a plain call
under a load-time rescue policy. In the SDKs the weight setter and the
runtime-options TOML set the same runtime setting (the last call wins; NaN
restores the default), which `rusticol_virtual_set_stability_checks` keeps. The weight changes no value
and no other estimate (the fallback guard keeps deciding with 16 u S), and
every estimate reports the weight it was formed with
(`VirtualStabilityEstimate.floor_weight`).

Rules, the same in every interface:

- Only `[evaluation]` is read: a full run card can be passed, its other
  tables are ignored. The run card's other `[evaluation]` keys (`artifact`,
  `process`, `momenta`, `mu_r2`, `mu_r2_file`, `model_parameters`,
  `resolved`, `orders`, `correlated_requests`, `helicity_ids`,
  `color_flow_ids`, `[evaluation.stability]`, `[evaluation.phase_space]`)
  are the inputs of a command-line run, not runtime settings: the SDK
  ignores them (accepted, not read, not checked); `Runtime.load(options=)`
  reads the table with the run card's rules, so it checks them as a run card
  always did (a bad value there is refused) and then uses only the runtime
  options. The model
  parameters keep their own route (the parameters JSON at open and
  `rusticol_virtual_update_parameters`; Python `model_parameters=` and
  `set_model_parameters`), the scale is an input of each call (`mu_r2`).
- A key that is no `[evaluation]` key at all is refused by name, with the run
  card's text ("unknown configuration field 'evaluation.redution'; did you
  mean 'evaluation.reduction'?"); a bad value is refused with the run card's
  text too ("evaluation.poles must be one of 'all', 'none', 'uv', 'ir'; got
  'x'"). Python's configuration and the native reader
  (`rusticol_loop_reduction::runtime_options`) are held equal key by key
  (`tests/unit/test_runtime_options.py`): the same keys, the same accepted
  values and defaults, and the same texts for an unknown key and for a bad
  value of a listed key. Both read TOML integers as signed 64-bit (an
  integer beyond that range, e.g. `threads = 1000000000000000000000`, is
  invalid TOML in both; a count within it but above the usable cores is
  clamped, below). They are two TOML parsers: a TOML syntax error is
  worded by each parser (Python's `tomllib`, the `toml` crate), a file with
  several errors lists them in file order in Python and in key order in the
  SDK, and the parsers' own limits differ (a UTF-8 byte-order mark is read by
  the SDK only; a C string ends at its first NUL byte; very deep nesting is
  refused by the `toml` crate).
- A key absent keeps its setting (the default, or what was set before).
  `[evaluation.stability_checks]` given replaces the checks as a whole (its
  absent keys at their defaults; an empty table: no check).
- The SDKs check every key first and then apply them together: on an error
  nothing changes (`rusticol_virtual_last_error_message` holds the refusal).
- Precedence: an explicit keyword, flag or setter > the TOML > the default.
  In Python, `Runtime.load` keywords override the TOML's values, a call's
  keyword overrides both; the TOML's `poles`, `on_failure` and stability
  checks are the defaults of every call that names none (the checks of a
  call that names no `stability=` policy either; refused together with a
  load-time `stability=` policy). In the SDKs, a setter called after
  `rusticol_virtual_set_options` overrides the key it sets.
- `arithmetic` and `precision` select the carrier as `Runtime.load` does: an
  arithmetic given is that carrier (`"arbitrary"` at the digits given, else
  the default 500), `"double"` and `"double-double"` take no digits; without
  an arithmetic, 16 digits are binary64 and other digits arbitrary precision.
- Out of scope by design: the built-in stability rescue
  (`evaluate(..., stability=VirtualRescuePolicy())`) is the Python API's
  alone; the SDKs return estimates and leave escalating to the caller.
  `rusticol_virtual_set_stability_checks`'s `cross_backend` check has no run
  card key (Python: `VirtualStabilityChecks(..., cross_backend=True)`).

The tree C API (`rusticol_runtime_set_options`, `rusticol.h`) reads the same
TOML; a tree runtime takes its two evaluation-time settings,
`kinematics_improvement` and `kinematics_improvement_binary64`, and refuses
every virtual runtime option it names, by name (so a virtual run card is not
accepted there). `Runtime.load(tree_artifact, options=)` does the same, at
load.

#### Threads

`threads` (CLI `--threads N`, Python `Runtime.load(..., threads=N)`, SDK
`rusticol_virtual_set_threads(handle, N)`) is the number of native threads a
one-loop runtime uses: every native pool of the runtime (the load's parallel
plan decode and every executor of its evaluations, in every carrier, the
lane rescue's and the extended carriers' reductions included) runs on at most
`N` workers. Unset (the default), it is rayon's rule: `RAYON_NUM_THREADS` when set, else every core the process may
use (its affinity mask and its cgroup CPU quota,
`std::thread::available_parallelism`). Precedence: `threads` >
`RAYON_NUM_THREADS` > every usable core.

- A count above the cores the process may use is **clamped**, never
  refused: the effective count is `min(threads, available)`, where
  `available` is what an unset `threads` uses on this machine without
  `RAYON_NUM_THREADS` (`std::thread::available_parallelism`: the affinity
  mask, e.g. `taskset`, and the cgroup CPU quota). A run card written on a
  large machine works on a small one, and no pool exceeds the usable cores.
  One native rule computes it (`rusticol_core::loop_artifact::
  effective_threads`) for the SDKs, the pools, the load and Python. The
  read-backs show the effective count (`threads`) and, when the clamp
  lowered it, the requested one (`threads_requested`; null otherwise):
  `rusticol_virtual_options_json` and `Runtime.inspect()["runtime_options"]`.
  0 and negative counts stay refused.

- Results do not depend on the count: every value, every lane diagnostic,
  every rescue and uncertified record, the statuses and the counts of the
  executor report (rescued, refined and refused lanes; master requests and
  evaluations, a failed master counted once per call) are bitwise the same at
  1, 2, 8 or every core, checked and unchecked, in every carrier, at every
  batch size, for both reductions. Work is cut from the call's own work in a
  fixed order (never from the count) and merged in that order, never in
  completion order. With one thread the serial code runs unchanged (no
  slicing, no shared tables, no locks). Only the report's seconds change: they
  are wall times (TIRust's own optional profile seconds are summed over the
  workers).
- What runs on the threads, in one call: the tree stage (the interaction
  programs over the accumulators of each step at every point, the closures,
  the interferences over points), the dressing of the families of a bucket
  chunk, the scatter of the numerators into reduction lanes (over
  numerators), and the reduction in both backends, in the reduction-direction
  check frames, NinjaRS's cancellation rescue and the lane rescue. NinjaRS in
  binary64: over slices of each (propagators, rank) bucket's lanes, each worker
  with a fast engine of its own and one master table shared by the call;
  NinjaRS in double-double and arbitrary precision (and their lane rescue):
  over buckets only, each bucket on the reducer's own built templates (none is
  built per worker), so these carriers run at about one-thread speed.
  TIRust, in every carrier: over slices of kinematic rows, each row's whole
  pipeline (gates, method choice, last resort, acceptance frame) in its
  slice, every TIRust workspace lane-independent (a lane starts from the
  plan's base variant whatever was reduced before it), the plans shared by
  the workers. The
  slices are about four per worker, the most expensive first. One 16-point
  call on 8 cores (binary64, unchecked) runs about 5.5 times faster than on
  one for `g g > g g g g` with either reduction, 3.5 for `g g > h g g` with
  NinjaRS (2.3 with TIRust), 3.3 for `g g > z z` and `g g > g g g`, 2.2 for
  `g g > t t~ g` and `u u~ > e+ e- g g`.
- Very small calls (a few milliseconds, such as one point of a 2 → 2 or
  2 → 3 process) do not gain from threads and can be up to about a third
  slower on several threads than on one: use `threads = 1` for them.
- Memory: pyAmpliCol's built templates, compiled evaluators and tables are
  built once and shared by the workers. A NinjaRS worker keeps only its
  settings and its master provider between calls (its buffers are released
  after every call): during a call it holds about 15 MB on
  `g g > g g g g`, and up to about 50 MB in a checked call that reaches
  arbitrary precision (the reduction-direction checks and the lane rescue:
  on 16 threads such a `g g > h g g` call peaks at about 3.3 GB). With TIRust a worker's own engine is small
  (its workspaces of the plans it meets, built when first needed: a few MB;
  the plans themselves are shared); most of a worker's memory is
  TIRust's own per-thread working state of its method choice (the
  small-Gram expansions of the pentagons and hexagons its gates refuse),
  built once per thread and per plan, not growing with the number of calls,
  and released with the runtime. Measured per worker beyond the first on a
  16-point call: about 120 MB for `g g > g g g g` in binary64 (about
  200 MB after its checked, double-double and arbitrary-precision calls as
  well), about 75 MB for `u u~ > e+ e- g g`, about 20 MB for
  `g g > t t~ g`, and almost nothing for `g g > h g g` and `g g > z z`.
  Size `threads` to the memory available where many runtimes share a
  process.
- What does not scale: NinjaRS in double-double and arbitrary precision
  (above), tree programs with exact evaluators (double-double, arbitrary
  precision, binary64 without the compiled kernels: one built evaluator, never
  copied per worker, so those steps run on one thread), the Python part of the
  result's assembly (labelling and summing every lane under the interpreter
  lock; on small processes up to a third of a call at 8 threads), the tree
  programs past a few threads (bound by the memory reads of the per-point
  states), the dressing of small processes (few families per bucket chunk)
  and, with TIRust, a row refused by its gates, whose method choice is one
  serial computation (a call with few rows, e.g. one point of a large process,
  scales less).
- Each runtime keeps its own count: two runtimes with different counts in one
  process each use theirs.
- The bound covers the work of one call at a time (a runtime's calls are
  sequential); the runtime's executors keep their idle pool workers between
  calls.
- The load is bounded too where the count is known before it: Python's
  `Runtime.load(threads=)` (or `options=` with `threads`), the CLI's
  `--threads`, the SDK's `rusticol_virtual_open_with_options` with a TOML
  that has `threads` (else the load takes rayon's rule, `RAYON_NUM_THREADS`
  else every core). A load starts only the threads its work uses, up to that
  count: a small plan loads on the calling thread alone, a large one derives
  its families and decodes its lists in parallel, starting workers as the
  work asks for them (with a count of 2 its families load on the calling
  thread, only the decode may use the second). At most the count work at once; while the load's
  decode pool grows, the threads of the pool it replaces exit
  asynchronously, so up to about twice the count may be alive for a moment.
  The loaded program is the same for every count.
  `rusticol_virtual_set_threads` and
  `rusticol_virtual_set_options` on an open handle bound its later
  evaluations (its pools are rebuilt at the new size). Back to the default
  (unset): the C, C++ and Fortran `set_threads(0)`, the Rust wrapper's
  `set_threads(None)`; a runtime-options TOML cannot express it (a TOML
  without `threads` keeps the handle's count, and TOML has no null). In
  Python the bound is the runtime's from its load: load it again without
  `threads` (or with `threads=None`); on the CLI, leave out `--threads`.
- `profile`: `--runtime-threads N` is this bound of the timed runtimes (their
  load and every timed call; default 1; above the usable cores, the affinity
  mask or the CPU quota, it is reduced with a notice), `--n_core` the number of worker
  processes of a stability run; `evaluation.threads` of a run card does not
  change a profile.

### The v2 loop engine

One-loop requests (`process.loop_coupling_orders`) generate virtual processes
with the shared-recursion one-loop engine v2 (no loop diagram is listed),
the only one-loop engine, and publish them as plan v4 processes (runtime
capability `rusticol.loop-runtime.v4`) for the Born-interfered virtuals and
plan v5 processes (`rusticol.loop-runtime.v5`, amplitude mode) for the
loop-induced ones. The per-diagram legacy engine was
removed: a card, override or command line naming `loop.engine` (or
`--loop-engine`) is refused ("configuration field 'loop.engine' was removed
..."), and an artifact of the legacy engine (`rusticol.loop-runtime.v3`) is
refused at load and inspection with the reason; regenerate it. The engine's UV
and R2 counterterms come from the same tree recursion as the Born, over the model's
counterterm vertices (no counterterm diagram is listed either): every
counterterm vertex of the model, two-point ones included, is an ordinary tree
vertex inserted exactly once per contribution, within the requested coupling
orders, and is not matched to the loops. A v2 evaluation can skip the poles
and return stability estimates:

```toml
[evaluation]
artifact = "artifacts/virtual-v2"
momenta = "data/points.json"
mu_r2 = "1000000"
poles = "none"                 # finite part only; poles are absent (null)

[evaluation.stability_checks]
rotation_count = 1             # that many default (generic-axis) rotations
# rotations = ["x:3/5:4/5"]    # alternative: exact "<x|y|z>:<cos>:<sin>" or "<ax>,<ay>,<az>:<radians>"
reduction_direction = true     # re-reduce every loop numerator, reversed frame
rescaled = true                # ... at rescaled inputs: master integrals evaluated again
```

This is the recommended configuration (Python `VirtualStabilityChecks(1, True,
rescaled=True)`). Avoid a rotation about the beam axis (`"z:..."` for beams
along z): it leaves both incoming momenta and every energy and p_z bitwise
unchanged, and has under-reported a binary64 double pole 23-fold
(`u u~ > u u~ e+ e-`); only the rescaled check sees the master integrals' own
rounding (`g g > b b~ h` with a massive b: up to 96-fold below the error
without it).

Each check re-evaluates or re-reduces every point; the result then carries one
`stability` estimate per point (relative accuracy of the whole virtual, of the
finite part and, with poles, of each pole, plus each check's own budget).
Without checks no estimate is returned. Escalating to `arithmetic = "arbitrary"`
is left to the caller (the `[evaluation.stability]` rescue policy was removed,
above). `poles` is a pole selection (`PoleSelection` in Python):
`"all"` (the default), `"none"`, `"uv"` or `"ir"`; the finite part is the same
under every selection, and `"none"` saves the pole work. The CLI spells these
`--poles {all,none,uv,ir}`,
`--stability-rotation SPEC` (repeatable), `--stability-rotations COUNT`,
`--stability-reduction-direction` and `--stability-rescaled`.

#### Accuracy of a binary64 evaluation

An evaluation without stability checks makes no statement about the accuracy of
its value: its status is `success` also where binary64 has lost digits. That
happens in extreme kinematics:

- forward or backward scattering, below about |t|/s = 1e-5 in the
  centre-of-mass frame. `g g > a g` (default reduction) is off by 2e-6 relative
  at |t|/s = 1e-5, 5e-4 at 1e-6 and 2e-2 at 1e-7;
- frames boosted by 200 or more relative to the centre of mass. The same process
  at |t|/s = 0.3 is off by 4e-6 at a boost (gamma) of 200 and 3e-4 at 1000.

(One point each, against 60 digits.) The stability checks above flag these
points: at each of them the estimate is larger than the error (much larger in
the boosted frames). What to do: ask for the checks, evaluate events in their centre-of-mass frame, and evaluate a flagged
point with `arithmetic = "double-double"`, which is right to 1e-15 at every point
quoted here. An estimate is an estimate, not a bound
([Python API](python-api.md), "Near-forward accuracy").

#### Reduction backend

Two backends reduce the loop numerators: NinjaRS (integrand reduction) and
TIRust (tensor-integral reduction: one set of tensor integrals per loop
family and point serves every helicity and colour amplitude, which suits
loop-induced processes, reduced per amplitude). Both serve both process
types. `loop.reduction` is the generation default recorded in the artifact
(the artifact itself does not depend on it), `evaluation.reduction` (CLI
`--loop-reduction` on `generate` and `evaluate`; Python `Runtime.load(...,
reduction=)` and `evaluate(..., reduction=)`) overrides it:

```toml
[loop]
reduction = "auto"             # generation default: auto, ninjars, tirust

[evaluation]
reduction = "ninjars"          # override for this evaluation (default: the artifact's)
reduction_target = 1e-5        # target accuracy of both reductions (relative, per point; default 1e-5)
reduction_unchecked = false    # true: no backend acceptance or refusal checks (default false)
lane_rescue = true             # false: a refused reduction lane fails its point (default true)
```

`"auto"` takes the per-type default, TIRust for a loop-induced and NinjaRS
for a Born-interfered process; where TIRust cannot serve the call (a native
extension built without it, a carrier it does not serve, or an output whose
executor does not run it: the summed virtual and the resolved, correlated
and selected outputs are checked separately) it falls back to NinjaRS and
records why. On TIRust, `"auto"` has a per-point NinjaRS fallback: a point
TIRust refuses or fails (also in the call's stability checks) is evaluated
again on NinjaRS from its original exact inputs in the call's arithmetic,
after the TIRust call, and that point's lane records NinjaRS with the reason
(a point NinjaRS fails too fails with both reasons). In double-double and
arbitrary precision every point the fallback serves is guarded: its value
runs a rotation re-test (the recommended checks' rotation of the evaluated
point) in the call's arithmetic
and fails typed when the check's relative estimate exceeds
`reduction_target`, never below 1e-5 (a binary64 fallback point is served
unguarded; the guard's estimate is an estimate, not a bound: strongly
suppressed helicity rows near exactly forward kinematics can be served
beyond their own 1e-5), recorded per point
(`VirtualReduction.guard_estimate`; [Python API](python-api.md): NinjaRS can
return badly wrong values as success at near-planar 2 -> 3 points of rank-n
pentagon families in every arithmetic, the "Near-planar NinjaRS hazard",
with the measured windows, which NinjaRS's conditioning bound now refuses
typed). An explicit `"ninjars"` or `"tirust"` has no fallback and no guard,
and neither has a
TIR-only artifact. An explicitly requested backend that cannot serve
the call is refused before any point is evaluated (`ReductionUnavailable`, a
`CompatibilityError` with key `reduction-unavailable`), never switched
silently. The choice is made once per call and carrier (each rescue level's
carrier in the Python rescue), and every lane diagnostic records it
(`VirtualLaneDiagnostic.reduction`: the requested and effective backend and
the reason; also in the CLI's JSON). TIRust is built into the native
extension by default (the cargo feature `tir`) and serves every arithmetic
(binary64, double-double and arbitrary precision, also on every level of a
rescue ladder) on every output of both process types when requested
(`"tirust"`), and `"auto"` takes it for loop-induced processes with the
per-point fallback above. Which loop families TIRust serves is TIRust's own capability
(the number of propagators, the rank, read from TIRust): a family outside it
is refused typed with TIRust's own reason before any point. TIRust reads the
same external invariants as NinjaRS (below), so a loop with an on-shell
massive leg next to a propagator of its mass, such as a top in its own gauge
loop, stays on its exact on-shell branch in every arithmetic. In every
arithmetic TIRust serves only the kinematic rows its conditioning gates
accept (in double-double and arbitrary precision the gate is binary64's taken
to the arithmetic's precision): a row they refuse fails its point with the
gates' reason (under `"auto"` the per-point fallback evaluates it on NinjaRS;
under an explicit `"tirust"` it stays a failed point and a rescue's next
level moves it). In binary64 the rows the gates refuse are tried once more
with TIRust's own method choice (small-Gram expansions or an alternative
reduction); a row the method choice cannot serve either is evaluated by plain
Passarino-Veltman reduction without the gates (the **verified last resort**:
the gates bound the worst case of a Gram system, not the error of the row,
and plain reduction is often accurate there). Each such value is kept only if
it agrees with the same row
evaluated again at rescaled inputs (a check that sees the wrong values a
rotated frame alone misses) within the calibrated acceptance of the
**target accuracy** `evaluation.reduction_target` (CLI `--reduction-target`,
Python `reduction_target=`, the SDKs' `set_reduction_target`; default 1e-5,
the relative accuracy of each point's result, every squared-order sector
against its own size): the target divided by 580, the largest measured ratio
of a true error to that frame deviation against consistent high-precision
truths; a value that fails this check fails its point the same way. The
target only admits values (a value served at one target is the same at
another) and governs only the values the method choice and the verified last
resort admit (the calibration was measured on method-choice values and is
carried over to the last resort, checked at the default target on a few
hundred points of five processes): rows that pass
the conditioning gates carry binary64's own reduction error (measured up to
about 1e-7 relative), so a target tighter than that can be missed; it is a
calibrated acceptance, not a certificate. In double-double and arbitrary
precision, where TIRust's method choice is off, it acts on nothing. On
NinjaRS's binary64 engine, in the checked reduction, it sets the target of
NinjaRS's cancellation rescue, `reduction_target / 64` per lane
([Python API](python-api.md), "NinjaRS's cancellation rescue"). A target that is not a finite positive
number is refused. `evaluation.reduction_unchecked = true` (CLI
`--reduction-unchecked`, Python `reduction_unchecked=True`, the SDKs'
`set_reduction_unchecked`; default false) reduces without the backends' own
acceptance and refusal checks: TIRust's gates and method choice select the
method, its method-choice values are not re-checked (the target then drives
nothing), and plain Passarino-Veltman at gate 0 serves what they refuse;
NinjaRS runs with zero stability thresholds. Only points without a finite
value in any scheme (an exactly singular pivot, a non-finite output, a
master failure, a NinjaRS lane whose tested quantity is exactly zero or NaN
or that its box mu-expansion's conditioning bound refuses, which no setting
turns off) still fail; `"auto"` keeps its choice of backend and its per-point fallback
acts only on those. pyAmpliCol's stability checks and rescue stack stay
their own settings and check the unchecked values when enabled; the lane
rescue (below) still serves the lanes the unchecked backend refuses. It is a
timing and benchmark mode with **no accuracy certificate**: a served value
can be off (measured per process up to 1.4e-2 on TIRust and 1e64 on NinjaRS
against a 256-bit truth; the table in [Python API](python-api.md),
"Unchecked reductions"). It is off by default: the default is the checked
target accuracy. TIRust's qualified domain is up to six
loop propagators at numerator rank six (reported, never enforced: beyond it
the achieved precision is measured, as everywhere). `loop.reduction` other
than `"auto"` needs a one-loop request (`process.loop_coupling_orders`).

`evaluation.lane_rescue` (CLI `--lane-rescue` / `--no-lane-rescue`,
Python `Runtime.load` / `evaluate(..., lane_rescue=)`; default true) is the
lane rescue: a reduction lane (one family and Laurent column of one point)
that the backend refuses is reduced again in double-double, then in
arbitrary precision, from its binary64 coefficients and its kinematics
rebuilt in that carrier, in the checked and the unchecked mode alike
([Python API](python-api.md), "Lane rescue of refused reduction lanes").
`false` leaves such a lane to fail its point: pure binary64 evaluations,
failures included (e.g. to time binary64 alone over
the points that survive it). The standalone SDKs rescue by default too, and
`rusticol_virtual_set_lane_rescue(handle, 0)` turns it off
([native APIs](native-apis.md)). Lanes a backend accepts are never rescued,
however inaccurate (the stability estimate reports them).

**Rank beyond N+2 (TIR-only artifacts; open, untested for correctness).**
NinjaRS reduces loop numerators of rank at most N+2 over N propagators;
TIRust has no such limit (its own capability query decides). A family beyond
N+2, which effective operators produce (in Feynman gauge each insertion of a
dimension-five or -six operator with both loop legs raises the rank by at
most one, so it takes three such insertions, e.g. `g g > x0 x0 x0` in
HC_NLO_X0), is generated when TIRust reduces it, and the artifact is then
*TIR-only*: it records `reductions = ["tirust"]`, `"auto"` takes TIRust for
both process types in every arithmetic and on every rescue level (the reason
says so), and an explicit `"ninjars"` (also as the cross-backend stability
check or a rescue level's backend) is refused typed (`ReductionUnavailable`),
as is a generation default `loop.reduction = "ninjars"`; a native extension
without TIRust refuses the artifact. **Such results carry no correctness
claim**: the rational terms (R2) and counterterms of rank > N+2 numerators
would need dimension-eight operators that no model provides, so the values are
neither validated against a reference nor gauge invariant in general. The
feature only runs (`tools/loop_v2_eft_execution.py`: the two backends agree on
the families NinjaRS reduces). Artifacts whose families stay within N+2 are
unchanged.

**Momenta and arithmetic.** Every arithmetic (`double`, `double-double`,
`arbitrary`) takes each external leg's invariant p² in the loop integrals to be
the leg's squared mass at the evaluation's model parameters (zero, or a mass
parameter such as `MT`), exactly, rather than the p² of the supplied momenta;
everything else (trees, wavefunctions, loop-momentum shifts, invariants of
several legs) uses the momenta as given, without projection or tolerance. This
is always on and changes no input: it is what an external state means. Momenta rounded to binary64 sit off
their mass shells by about 1e-16 relative, so a point copied from a binary64
evaluation gives the same finite part and poles in `double-double` and
`arbitrary` arithmetic, to the accuracy of the binary64 value (its stability
estimate); `double-double` and `arbitrary` agree with each other to
double-double accuracy. To go beyond binary64 accuracy, supply momenta that are
on shell and conserve momentum to the digits wanted (exact decimals or
rationals): a point off its shells by a relative δ moves the result at order δ.

**Light masses in binary64.** The fast binary64 reduction compares squared
masses and invariants with an absolute constant, 1e-9 in the model's units: it
would treat a smaller one as zero and an invariant that close to a squared mass
as on that shell. A `double` evaluation never applies these: a loop whose
squared masses or invariants at a point fall in that window (a keV-scale
internal mass in GeV, the electron mass in TeV) is reduced by the exact generic
binary64 engine instead, so these comparisons do not depend on the units;
only the cost of those loops changes.
The exact engine uses Symbolica in the native code, under pyAmpliCol's package
key, so a v2 binary64 evaluation with such a loop needs the key, which other v2
binary64 evaluations do not (see
[Symbolica and licensing](symbolica-and-licensing.md)).
The artifact's generation filters list the masses this light at the generation
parameters (`binary64_exact_engine`: the threshold and each squared mass; v2
artifacts); a parameter override is checked again at evaluation. Binary64
itself limits light loops far below the other scales: a box with three or four
light lines can lose several digits, and one beside a massive leg can fail with
a non-finite master integral (the point then fails rather than returning the
massless value). Such a loop is as accurate as binary64's master integrals at
its arguments, and the rotation and reduction-direction checks reuse those
masters, so they do not see that error (`u u~ > t t~` with a 1e-6 GeV top:
2.5e-6 off with estimates of 4e-15); only the rescaled reduction check, which
recomputes the masters (`rescaled = true`; Python
`VirtualStabilityChecks(..., reduction_direction=True, rescaled=True)`), does. Use that check for light loops, and `double-double`
where binary64 fails.

**Units and the beam axis in binary64.** The fast binary64 engine has no
absolute constant tied to the beam axis or to the units: its light-like
spinors are formed from the larger light-cone component, with no window
around the z axis (NinjaRS #10). With every momentum and dimensionful
parameter scaled from GeV by factors from 1e-6 to 3e7 (`g g > t t~`,
`u u~ > d d~ g`, beams along z or rotated off it), a `double` virtual keeps
its value and its stability estimate, and a final-state leg between 1e-8 and
1e-3 rad from the z axis loses no accuracy (the rotation and
reduction-direction checks agree to about 2e-14). Light internal masses are
the exception above.

**Native libraries and glibc.** On Linux, the native libraries built from a
checkout with `tools/developer/build_loop_native.py` (`_rusticol.so`,
`librusticol_loop_sdk.so`) need glibc 2.38 or newer; the manylinux 2.28 wheels
need glibc 2.28. On an older glibc, importing the extension fails at once with
`NativePlatformError` naming the missing versions and the running glibc. C,
C++ or Fortran programs fail to link against `librusticol_loop_sdk.so` with a
toolchain on an older glibc
(``undefined reference to `__isoc23_strtol@GLIBC_2.38'``), and a program built
on a newer glibc is stopped by the dynamic loader on an older one
(``version `GLIBC_2.38' not found``); see
[Native libraries and glibc](installation.md#native-libraries-and-glibc).

#### Kinematics improvement of the input points

Evaluating at more digits than binary64 only pays when the input point is
physical to those digits. A point given in binary64 (or as its decimal text)
misses its mass shells and energy-momentum conservation by binary64 rounding,
and near a degenerate configuration (forward, backward, a threshold) a loop
reduction can amplify that defect far beyond the extra digits. So before
anything is evaluated in a carrier above binary64 (double-double, and
arbitrary precision at any requested digit count, 16 included), each point is
first moved onto exact conservation and the exact external shells in that
carrier's arithmetic, MadLoop's `ImprovePSPoint`:

```toml
[evaluation]
kinematics_improvement = "z-shift"       # z-shift (default), rescaling, projection, off
kinematics_improvement_binary64 = false  # true: also improve binary64 evaluations
```

* `"z-shift"`, the default, is MadLoop's default (`ImprovePSPoint = 2`, the
  "original" method of `improve_ps.inc`): every final state keeps E, px, py
  and takes pz on its shell, and the two massless initial states, which must
  lie along the z axis, take the closed-form E / pz shifts that restore
  conservation. Where it refuses (beams off the z axis, massive or one
  initial state, a negative energy) MadLoop's own fallback runs
  `"rescaling"`. Where the point MadLoop's chain produces misses exactness
  (the rescaling's residual below, or a shell defect the z-shift keeps) or
  both variants refuse, the chain FINISHES with `"projection"`, continuing
  from MadLoop's point; only if
  the projection refuses too is the point evaluated as given (typed), or,
  after a produced point, used with the `kinematics-inexact` record. So the
  default is exact in every frame: on points whose beams are along z it is
  MadLoop's z-shift bit for bit, elsewhere the projection of MadLoop's
  point. A final state of small |pz| moves by about sqrt(2 E dE) rather than
  by the input's defect (up to about 1e-8 relative on values; MadLoop
  behaves so), and one whose given energy lies below its transverse mass
  keeps a shell defect of the input's order after the z-shift (MadLoop takes
  |E^2 - pT^2 - m^2|), which the finish removes.
* `"rescaling"` is MadLoop's `ImprovePSPoint = 1` (after PSMC; the fallback
  is `"z-shift"`, the finish `"projection"` as above): the last particle
  balances the 3-momentum, every 3-momentum is scaled (particle 1 by x^2, the
  others by x, x from Newton on the energy balance) and every energy is put
  on its shell. As MadLoop codes it, it leaves the 3-momentum conservation
  residual (x^2 - x) p1, of the input's own order, wherever x differs from
  1: its points are on their shells but not exactly conserving. In a frame
  whose beams are not along z the default's MadLoop step produces this
  point, and near forward, backward or a threshold NinjaRS amplifies its
  residual about as the inverse box Gram determinant, where no rotation or
  rescaling check can see it (a rotation keeps the residual): g g > z z at
  theta 1e-4, rotated and boosted, was returned 5.3 off at double-double,
  met at estimate 1.6e-7, before the finish. The finish removes it.
* `"projection"`: the frame-independent minimal-norm projection of the
  external momenta onto the shells and the four conservation equations
  (Gauss-Newton `x <- x - J^T (J J^T)^-1 c(x)`, Euclidean on the
  components), iterated in the carrier until the residual is at the
  carrier's rounding or stops decreasing (two to three steps from a binary64
  input). Exact in every frame. Selected, it runs alone from the given point
  (on its refusal the point is evaluated as given, typed); it is also the
  finish of both MadLoop selections.
* `"off"`: no improvement in any carrier (each result records `"off"`).
  Leave the improvement on above binary64: switched off there, a
  near-forward point given in binary64 can be served far off **without any
  flag** (g g > z z at theta = 1e-4, double-double, `"auto"`: a relative error
  of 5.25, no stability check or guard flagging it; correct with the default
  improvement), because the rotation
  checks and the fallback guard act on the same inexact point.

The shells are exactly the masses the evaluation binds for the external
states (a leg without a bound mass keeps its own p^2). The improvement runs
once per point and carrier from the caller's exact inputs, in the caller's
leg order (a permuted process expression is a different order), never on an
already improved point: every rescue level and the per-point NinjaRS
fallback start from the original inputs in their own carrier, and the
stability checks rotate the improved point. An input that is already exactly
physical (exact rationals on their shells and conserving) is evaluated
unchanged. MadLoop's input sanity test runs first for the two MadLoop
variants (`IS_PHYSICAL`: a conservation defect above 1e-6 of the summed
energies or a shell defect sqrt(|p^2 - m^2|) above 1e-2 of a leg's
|E| + |px| + |py| + |pz|; the defect's magnitude is tested, where MadLoop's
own test is signed): an input failing it is evaluated as given with the typed
warning (code 1), with no finish (the input is not a physical point to
MadLoop's bounds). Every variant refuses a move above 1e-2 of the summed
components (`IS_CLOSE`, code 999; the finish against the caller's input), so
`"projection"` projects a grossly inconsistent input only within that bound. These two bounds concern the
input, not the carrier, and are MadLoop's (1e-6, 1e-2 and 1e-2). They are
overridable at the improvement's own entry, not by an evaluation setting:
`pyamplicol.kinematics.improve(points, n_initial, masses2, arithmetic,
digits, variant, tolerances={"fourmom": ..., "onshell": ..., "close": ...})`
(Rust: `kinematics_improvement::Tolerances`) returns the improved exact
point, which an evaluation then takes with `kinematics_improvement = "off"`;
the runtimes and the SDKs run MadLoop's values. MadLoop's precision literals
(its Newton convergence, consistency and "beams along z" thresholds,
quadruple-precision values) are derived from the carrier's unit roundoff.

Every result records the improvement per point
(`VirtualLaneDiagnostic.kinematics`, a `VirtualKinematics`; the SDKs'
diagnostics `"kinematics"`): the requested setting, what became of the point
(`improved` by the variant that produced it, `exact`, `not-improved`, or
`off`), every step of the chain with its code (MadLoop's: 1 the input test,
100-999 the z-shift, 1000-9999 the rescaling, 999 the move bound; 10001 a
singular projection), and the produced point's exactness record: its largest
shell and conservation defects relative to the point's scale against the
carrier's rounding bounds. Two typed warnings are records, not failures (the
value is returned as computed, `on_failure` is unaffected and no rescue
escalates on them): `kinematics-not-improved` (no variant could; evaluated
as given) and `kinematics-inexact` (the produced point misses exactness:
the projection stopped at its rounding floor, or the finish refused after a
MadLoop point; the point is used).

**The shell-consistency screen.** A one-loop amplitude binds every invariant
that one external leg fixes to that leg's bound squared mass, never to the p^2
of the given momenta (its integrals see m^2, its numerators the momenta): at a
point off those shells the value is no amplitude of consistent kinematics, and
a stable reduction does not certify it. In the checked mode (the default;
`reduction_unchecked` measures nothing, bit for bit and at no cost) every
virtual evaluation (summed, correlated, resolved and selected outputs, every
carrier) screens each external leg of the point it evaluates (the caller's
momenta after the requested improvement) against the mass that call binds,
leg by leg: a massive leg passes when |p^2 - m^2| <= t m^2 + 8 u
(E^2 + |p|^2 + m^2), a massless one when |p^2| <= (t + 8 u)(E^2 + |p|^2),
with t the call's point target (`reduction_target`, default 1e-5) and u the
unit roundoff of the carrier each leg's components were supplied in, by
their input contract (binary64's 2^-53 for a Python float; 0 for an exact
spelling: an integer, a decimal text or `Decimal` at any number of digits;
nothing is inferred from a text's spelling), or the evaluating carrier's when
coarser; 8 u is the first-order rounding of a point whose energy is formed
on its shell in that carrier (its components, its mass and the on-shell
energy formed from them). A generator that boosts its momenta adds rounding
of its own: at targets near the carrier's rounding (t = 1e-25 in
double-double) a few of its points (20 of 2,000 native draws with three
massless final legs) are marked; the allowance is not widened for them. A leg beyond it marks the point: its ORIGINAL value is served, its lane
carries the typed reason in `VirtualLaneDiagnostic.uncertified` ("off the
bound mass shell: external leg k, p^2 = ..., bound m^2 = ..., relative defect
..., ... times the screen's allowance") and its accuracy is not established;
a leg that cannot be measured (a non-finite component) marks it too. The mark
accumulates with every other reason, never fails a lane, never raises, never
escalates a rescue level by itself, and never hides a failure of the
evaluation. Every lane records the per-leg relative defect
(`VirtualLaneDiagnostic.mass_shell`: |p^2 - m^2| / m^2, massless
|p^2| / (E^2 + |p|^2)). This is a shell-consistency screen, not an error
bound on the amplitude. Points on their shells are served unchanged, bit for
bit; a point supplied to 1e-10 is served at binary64 cost. The
native SDKs do not run the screen yet (their diagnostics carry no such mark).

What counts as a double-precision evaluation is the carrier: binary64
evaluations are improved only with `kinematics_improvement_binary64 = true`
(off by default, so binary64 results are bitwise unchanged); double-double
and every arbitrary-precision call follow `kinematics_improvement`. The
improvement moves double-double and arbitrary-precision values at the level
of the input's own defect (about 1e-16 relative at regular points; the
z-shift's slow-particle move above), the remedy for the near-forward
amplification. Surfaces: the run card above, the CLI (`--kinematics-
improvement`, `--[no-]kinematics-improvement-binary64` on `evaluate` and
`profile`), Python (`Runtime.load(..., kinematics_improvement=,
kinematics_improvement_binary64=)` and per evaluation), the native loop
SDKs (`rusticol_virtual_set_kinematics_improvement`,
`rusticol_virtual_set_kinematics_improvement_binary64` and their wrappers)
and the native tree SDK (`rusticol_runtime_set_kinematics_improvement`,
`rusticol_runtime_set_kinematics_improvement_binary64` and their wrappers;
its calls are binary64, so it acts only with the switch on).

Tree evaluations are values only: a tree runtime's record is the warnings
channel. The C ABI's `rusticol_runtime_take_warnings_json` and the Python
tree runtime's `Runtime.take_warnings()` return the record of the most recent
improved call (a summary line naming the carrier, the precision, the
requested setting and the count per producing variant or status, then every
typed warning with its point index), replaced by the next improved call and
not kept while the warnings are muted; in Python the typed warnings are also
issued as Python warnings. The tree higher-precision modes (Python
`precision` above 16 and the correlated calls' double-double / arbitrary
carriers, the default `"arbitrary"` at 16 digits included) improve toward
the exact executors' external masses at that precision; binary64 (the
switch) toward the binary64 masses of the native runtime's external
wavefunctions, the same code as the C ABI's.

##### Higher-accuracy input kinematics

A caller who has the point to more digits than binary64 (its own
phase-space generator in quadruple or arbitrary precision) can give it as
such, and every carrier then starts from it: the binary64 evaluation reads
its rounding (each input rounded once), the improvement above and the
rescues (the lane rescue, and the cancellation rescue of NinjaRS's fast
engine: [Python API](python-api.md), "NinjaRS's cancellation rescue") start
from the given point instead of its binary64 rounding (NinjaRS's generic
engine, whose cancellation ladder serves the double-double and
arbitrary-precision evaluations, projects its own lanes' inputs instead). A point physical to the carrier's
digits is moved by the improvement only at that carrier's rounding (it
re-solves pz and the initial energies from the shells), so it is in effect
used as given; a less accurate one is made exact in the carrier. How:

| Surface | How to give the point |
|---|---|
| Python API | `momenta` as `Decimal` or decimal strings (any digits), e.g. `"-1.2500000000000000000000000000000001e2"`; a `float` is read by its shortest decimal |
| CLI | `--momenta FILE`: JSON numbers with as many digits as wanted (read exactly, never through binary64) or decimal strings |
| Rust SDK | `Runtime::evaluate_decimal` (decimal literals), or `evaluate_refined` (below) |
| C, C++, Fortran, packaged Rust | `rusticol_virtual_evaluate_refined` ([Native APIs](native-apis.md)): the binary64 momenta plus binary64 correction words per component, refused unless the momenta are the binary64 roundings of the refined point |

The UMAMI provider's interface is binary64 by its standard and takes no
refinement.

How far the improvement moves a binary64 point: on 3000 profiling points each
of g g > g g, g g > g g g and g g > t t~ g, in units of sqrt(ŝ) times
binary64's unit roundoff, the double-double point lies a median 0.4 to 2
such units from the input, 99 % within 150, at most 5.3e3 (a final-state
leg nearly transverse to the beams, whose pz the default variant re-solves
from its shell); the projection variant stays within 1.5 units (invariants
within 4.7 units of ŝ). Either is at most 6e-13 relative.

#### Leading-colour helicity and colour-flow selection

At leading colour (`[color] accuracy = "lc"`) a v2 virtual offers the tree
engine's selectors, with the tree engine's identifiers and selector
conventions (per-flow values at a cross order of several Born orders follow
the loop's convention, below).
At evaluation, `Runtime.evaluate(..., helicities=[...], color_flows=[...])`
returns the sum of the selected Born helicity rows and colour flows (Born
included): helicities by tree ID (`h:-1,+1,...`, values in leg order) or the
runtime's `h<index>`, flows by tree ID (`flow:2,4,3,5,1`) or 1-based ordinal.
`runtime.physics.born_anchored_color_components` lists the flows the
artifact computes, numbered as the tree runtime with the same `[process]`
selectors numbers its flows: in the order of the tree engine's
leading-colour plan (after `reference_color_order` and `max_color_sectors`;
`reference_color_order` alone selects nothing and only orders), and under
a generation-time colour selection only the selected flows. The physics
helicity entries keep the runtime's `h<index>` IDs (the helicity axis of
`evaluate_resolved` at every colour accuracy); their tree ID is `h:`
followed by their `values`. A complete set of selections sums to the
inclusive value; a (helicity, flow) selection equals its `evaluate_resolved`
entry. `evaluate_resolved` takes the same selectors and returns the selected
helicity rows and the selected flows' Born basis elements, each entry as
without selectors. At generation, `process.selected_source_helicities` (leg label to
helicity) and `process.selected_color_sector_ids` (sectors of the tree
engine's leading-colour plan, after `reference_color_order` and
`max_color_sectors`) prune the recursion to the selection: fewer Born rows,
skeletons and tree currents. The artifact's `evaluate()` then returns the
selection, and its physics reports `helicity_coverage` and `color_coverage`
`"selected"`. A sector of a folded trace holds two flows, the sector's and
its reflection, as in the tree engine. As in the tree engine, declared
colour or spin correlations with any of these selectors are refused at
generation (`selected-correlators`): generate the correlations in an
inclusive artifact. An evaluation-time selection costs at most one inclusive
evaluation: it runs only the loop families its flows read, and only the
helicity rows its helicities reach in the loop dressing and the tree
currents. A generation-time selection is somewhat cheaper still (one
helicity and one flow, binary64: u u~ > g g g about 0.7 ms per point at
evaluation and 0.6 ms at generation, against 2.0 ms inclusive at leading
colour; u u~ > g g g g 4.0 ms and 2.9 ms, against 30 ms). The first call of
each distinct evaluation-time selection also forms and compiles its column
set once (u u~ > g g g g: about 1 s and 66 MB for a new (helicity, flow)
pair). The runtime keeps the 8 most recently used selections for later
calls; the environment variable `PYAMPLICOL_LOOP_SELECTION_CACHE` sets
another count (0 keeps none), and `Runtime.clear()` releases them. Sampling
many distinct selections one event at a time therefore pays that setup per
selection; the kept sets bound the memory, apart from about 1.5 MB that each
formation leaves in the native heap (as every rebuild of a native executor
does today, e.g. `Runtime.clear()` followed by an evaluation). A
generation-time selection has no such setup.

```toml
[process]
selected_color_sector_ids = [2]
selected_source_helicities = {"1" = -1, "5" = 1}
[color]
accuracy = "lc"
```

The loop's leading colour is the leading N_c power of the squared matrix
element. A tree flow below it, such as a flow of u u~ > d d~ g that joins
each quark to its own antiquark, has no leading-colour Born or virtual. Its
selection is zero at evaluation. At generation it contributes exact zeros
next to a leading flow (`max_color_sectors = 3` on u u~ > d d~ g keeps two
such flows and a leading one), and a selection without a leading flow is
refused (`subleading-colour-flows`). With several Born orders (QCD and
electroweak Born amplitudes, e.g. u u~ > d d~ with photon exchange) a flow
can interfere at the leading power with another flow between the two orders
(there QCD^2 QED^2): its evaluation-time selection keeps that term, and a
generation-time selection that would drop it is refused
(`interfering-colour-flows`); select the interfering flows together, or
select at evaluation. At such a cross order a flow's value is the selected
flow interfering with the whole Born of the other order (bra the flow, ket
every flow), not the tree engine's per-flow `evaluate_orders` value: it can
be nonzero where the inclusive leading-colour value vanishes (u u~ > d d~
at QCD^2 QED^2: the two flows give +-8.5e-3 and sum to 0), and complete
sets of flows sum to the inclusive value. Identical-flavour quark lines (u u~ >
u u~ g) take every selection. A member of an exact flavour group
(`process.flavor_blind`) lists no flows and takes no evaluation-time
selection (`CompatibilityError`): select on its representative process,
which evaluates the member. At next-to-leading and full colour the colour is
contracted: an evaluation-time selection there keeps Born helicity rows only
(`helicities=`, every colour component of their Born; colour flows are
refused), and these accuracies have no generation-time selection
(`selected_color_sector_ids` and `selected_source_helicities` need
`accuracy = "lc"`); their plans are unchanged.

#### External photons: alpha(0) per leg

With electroweak (QED) corrections, an on-shell external photon either couples
with alpha(0) (a *tagged* photon, MG5_aMC's `!a!`: an isolated photon) or keeps
the loops' coupling, alpha_Gmu on a G_mu model (an *untagged* photon: a photon
from a PDF or in a jet). `[loop] external_photons` chooses per leg:

```toml
[loop]
external_photons = "final"     # default: final-state photons tagged, initial ones untagged
# external_photons = "all"     # every photon tagged (MG5_aMC with every photon !a!, e.g. UPC/EPA)
# external_photons = "none"    # no photon tagged
# external_photons = [1, 3]    # exactly these 1-based legs (initial legs allowed)
```

The override is `--set loop.external_photons=none` (or `=[1,3]`), and Python
takes the same values (`LoopConfig(external_photons=...)`, the v2
`SliceRequest(external_photons=...)`). For n tagged photons the engine applies
MG5_aMC's formula (the G_mu branch of `export_fks.write_rescale_a0gmu_file`):
the Born and the virtual are multiplied by (alpha(0)/alpha_Gmu)^n, and the
virtual of the electromagnetic correction gains -2 n DGmua0 Born, with DGmua0 =
delta Z_e^Gmu - delta Z_e^alpha(0) the model's `eCoup_DGmua0_UV_EW`; their IR
poles carry no gamma_gamma. This needs a G_mu loop model with an adjustable
1/alpha(0): MG5_aMC's `loop_qcd_qed_sm_Gmu` under `restriction = "a0"`
(`aEW0M1`, a runtime parameter of the stored artifact). Untagged photons need no
model input and keep their -gamma_gamma/eps pole, which cancels against the
photon PDF's or the photon-to-fermion collinear counterterm. MadLoop standalone
converts no photon: its raw values are those of `external_photons = "none"`.

The default `"final"` follows the physics of the usual cases: an initial-state
photon is a PDF photon (its coupling and pole belong to the PDF's scheme), so
converting it would shift the result by about 3.3 % per photon
(alpha(0)/alpha_Gmu ~ 0.967) and give the wrong IR pole; a final-state photon
is an isolated photon, for which alpha(0) is the physical coupling. Choose
`"all"` or a list for photons from the photon flux of a charged beam (UPC/EPA).
Only requests with the electromagnetic correction convert photons (as in
MG5_aMC: QCD corrections leave every photon at the model's coupling).

The conversion counterterm and 1/alpha(0) are found by MG5_aMC's conventions
(`eCoup_DGmua0_UV_EW` and the unique adjustable SLHA `SMINPUTS 1` parameter); a
model that spells them otherwise names them:

```toml
[loop]
alpha0_conversion_parameter = "dZe_Gmu_a0"   # default "eCoup_DGmua0_UV_EW"
alpha0_inverse_parameter = "ainv0"            # default: the SMINPUTS 1 parameter
```

A named 1/alpha(0) whose inverse is the loops' alpha declares a model whose
loops already couple with alpha(0): tagged photons then take neither the
rescaling nor the conversion term (and no conversion counterterm is needed).
Both names are recorded in the artifact's request only when set.

Refusals (listed, typed): tagged photons on a model that cannot take the
convention, `external-photon-scheme`; also any on-shell external photon of an
electroweak request on a model with several photon candidates (massless,
neutral, colourless vectors: which one is the photon is ambiguous). MG5_aMC's `loop_qcd_qed_sm` declares no
conversion (MG5_aMC refuses tagged photons there too): use `external_photons =
"none"` or the G_mu model with `restriction = "a0"`; on the G_mu model's default
card 1/alpha(0) is fixed (zero): use `restriction = "a0"` or `"none"`. A listed
leg that is no on-shell external photon of the process: `external-photon-legs`.
The artifact records the tagged and untagged legs among the electroweak
conventions (`inspect`: `tagged_photon_legs`, `untagged_photon_legs`).

| MG5_aMC | pyAmpliCol |
| --- | --- |
| `generate a a > e+ e- [QED]` (no tags) | `external_photons = "none"` (the default leaves both initial photons untagged too) |
| `generate !a! !a! > e+ e- [QED]` | `external_photons = "all"` |
| `generate u u~ > !a! g [QCD QED]` | the default `"final"` |
| `generate a u > !a! u [QCD QED]` | the default `"final"` (or `[3]`) |

#### Ultraviolet and infrared poles

With `poles = "uv"` or `"ir"` every pole of the Born-virtual interference is
split by origin, `P/eps = P_UV/eps_UV + P_IR/eps_IR`; the double pole is
infrared. The finite part is always that of the renormalised virtual; the
returned poles are:

- `"uv"`: the ultraviolet poles of the bare (unrenormalised) one-loop
  amplitude interfered with the Born, i.e. the reduction's UV poles (the
  double pole is zero). The counterterms' UV poles are returned separately
  (below), so that their cancellation can be checked.
- `"ir"`: the infrared poles of the renormalised virtual, which Catani's
  operator predicts. Where the ultraviolet renormalisation is complete they
  equal the poles of `"all"`. They are the poles of the computed loops: a
  QCD request, like MadLoop's `[virt=QCD]`, has no loop with a W, Z or H
  line, so where the Born trees join quark lines in different ways through
  such lines (`u d > u d h` at `QCD=0`: a Z or a W between the lines; `u b >
  d t g`: the gluon on either line) the gluon exchanges across the lines are
  left out and the poles differ from the full Catani operator's. Such
  sectors carry no Catani prediction (`LoopSlice.unpredicted_sectors()`
  states why for each).

Both selections cost the same and both also return each origin's parts by
component, `VirtualEvaluation.pole_parts` (per point, `uv` and `ir`, each
component a Laurent triple per sector; `pole_part(origin, component)` reads one):
`virtual` (renormalised), `bare` (the bare loop), `r2`, `uv_local` (the model's
coupling and mass counterterms), `uv_external_fields` (the on-shell field
factors) and `uv` (`uv_local + uv_external_fields`). A model states its
external-field factors with one eps (a massless leg's vanishes), so their
ultraviolet part is fixed by the ultraviolet finiteness of the renormalised
virtual: the bare and counterterm UV poles then cancel by construction, and
the field factors' UV part is the quantity to compare with a field
renormalisation of your own (for loop_sm in Feynman gauge it equals the
textbook constants of the external legs). An incomplete ultraviolet
renormalisation shows in the `"ir"` (and `"all"`) poles, which then miss
Catani's operator. A model that writes its counterterms with pole regulators
(MadLoop's electroweak UFOs `loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu`:
`epsUV` and `epsIR` in block `TECHNICAL`, codes 1 and 2) states the origin
itself: as long as both stay adjustable (not in `fixed_parameters`; the
complex-mass scheme keeps them), every counterterm component's UV part is its
value at `epsIR = 0` (MadLoop's reading of that card setting) and its IR part
the rest, so for these models the bare and counterterm UV poles cancel as a
check, not by construction (UV finiteness then also needs consistent inputs,
e.g. the top Yukawa `ymt` at the top mass `MT`). An electroweak process
records which definition its `"uv"` and `"ir"` parts use in its conventions
(`Runtime.inspect()["conventions"]["pole_split"]`: `"regulators"`, or
`"remainder"` with a regulator fixed). This costs
one more pass of the tree program per point in `"uv"` and `"ir"`, also for
correlated and resolved outputs (g g > t t~ with QCD and QED corrections:
about 3.1 against 2.1 ms per point under `"all"`, binary64, one thread). In
Python:

```python
result = runtime.evaluate(points, mu_r2=scales, poles="uv")
bare_uv = result.values                           # [point][sector] (finite, 1/eps_UV, 0)
counterterms_uv = result.pole_part("uv", "uv")    # UV_local + field factors' UV part
local_uv = result.pole_part("uv", "uv_local")     # the model's coupling and mass CTs
```

The strong coupling of Catani's QCD operator is the model parameter named by
`[loop] alpha_s_parameter` (an adjustable external parameter), else the unique
adjustable SLHA `SMINPUTS 3` parameter; a model with neither (or with it fixed)
generates the same virtual without a QCD pole prediction, whatever the
correction set. Masses are the model's runtime values, a derived (internal)
mass included.

The selection is a runtime option: the same artifact serves all four (it stores
the companion plan of its certified-scaleless loop families, which only `"uv"`
and `"ir"` evaluate; they cost about 1 % (u u~ > e- e+ g g), 7 % (g g > g g g)
and 13–18 % (g g > g g g g) more than `"all"`).

Stability estimates follow the selection. With `"uv"`, request at least one
rotation check (`rotations` or `rotation_count`) to bracket the selected single
pole: it is the bare loop's UV residue, which does not depend on the reduction
frame, so `reduction_direction` alone (also rescaled) sees only its rounding
and not the error of the loop numerators (at a `u u~ > d d~ g` point in
double precision it underestimated that error about 8 times; a rotation
bracketed it). With `"all"`, `"ir"` and `"none"` either check works. The
`"uv"` double pole is exactly zero, and so is its estimate.

Correlated and resolved outputs
take every selection too; their `pole_parts` follow their own axes (resolved:
per sector, helicity and colour component).

A one-loop request without `color.accuracy` is full colour (MadLoop's
accuracy); LC and NLC are opt-in. MG5_aMC's loop_sm ships with pyAmpliCol
(`model.source = "loop_sm"`, with its `[loop.model]` declaration): see
[One-loop QCD on loop_sm](loop-sm-and-madloop.md).

Current v2 scope: model-supplied R2; full, NLC or LC colour (LC/NLC with the
model's formal-N_c colour declaration, shipped for loop_sm and its
restrictions; formal-N_c projections for any number of
quark lines, identical flavours such as `u u~ > u u~ g` included); double,
double-double and arbitrary
arithmetic; inclusive results per squared coupling order; colour and spin
correlations declared at generation (`correlators`); helicity-resolved output
(also per Born colour component at LC; one contracted component at NLC and full
colour); exact process mappings (`process.flavor_blind`: a member related by a
proved species substitution, a permutation within each side, or both, such as
`s s~ > g g` or `s~ s > g g` of `d d~ > g g`, is served by its representative;
`ProcessAlias` permutation aliases are published; correlations compose with
the mapping; see [Process grouping](process-grouping.md#one-loop-virtual-artifacts)). `poles`
and `[evaluation.stability_checks]` apply to correlated and resolved evaluations
too (resolved estimates are per helicity row and colour component).

Coupling orders. The loop orders follow the process's Born amplitude orders:
one loop amplitude per Born amplitude order (within the process's coupling-order
limits) and correction in `process.loop_coupling_orders`, so mixed Born orders
(e.g. `u u~ > d d~` with QCD and QED Born amplitudes) and several corrections are
generated together, each squared coupling order a separate partial result. A
correction the model does not expand perturbatively is refused. Coupling-order
names are case-insensitive: `process.loop_coupling_orders`,
`loop.model.loop_coupling_orders` and `process.max_coupling_orders` resolve
against the model's declared names (`qcd` names a declared `QCD`, `qe` a
declared `Qe`), and loop results carry the declared spelling; a name the model
does not declare is refused, and so is a model declaring two names that differ
only in case. Tree-level per-coupling-order partials still key orders by the
tree engine's upper-case spelling (`QE` for a declared `Qe`); every shipped
model declares upper-case names, where both spellings agree. The strong
correction is recognised structurally, as the coupling order of the gluon's
vertices (the massless adjoint vector's), whatever the model calls it; any
other correction, or a perturbative colour-singlet species, makes the request
electroweak. Electroweak requests take 't Hooft-Feynman gauge throughout
(Born, trees attached to the loops, loop lines and counterterms; a model
whose source declares no such gauge is refused) and need zero widths in
their trees (see Widths below). Catani's QCD pole prediction needs the
strong coupling parameter described above (`ir_poles` is absent otherwise;
`poles = "ir"` still selects the computed virtual's poles).

#### What a [QCD] request contains

A `[QCD]` request (`loop_coupling_orders = ["QCD"]`) serves the loops of the
model's QCD loop species (MadLoop's `[virt=QCD]` selection). Where the Born of a
squared-order sector joins its quark lines in more than one way (`u d > u d h`
at `QCD=0`: a Z or a W between the lines; `u s > d c g`: the gluon on either
line), this is not the complete order-alpha_s correction of that sector. The dry run, generation, `check`, `inspect` and `Runtime.inspect()` (`notices`) say
so. Completeness needs the electroweak particles in the loops as well: for the
Standard Model, the joint `["QCD", "QED"]` correction of `loop_qcd_qed_sm` at
full colour, selecting the squared order. That request has the admission
conditions of an electroweak request, which a `[QCD]` request may not meet:
zero widths in its trees (`electroweak-width`), no `particle_veto` of a species
with unlabelled counterterms (`veto-unlabelled-counterterms`), and an
external-photon convention it supports (`external-photon-scheme`; see
`loop.external_photons`). For the `QCD^2 QED^6` sector of `u d > u d h`:

```toml
action = "generate"

[model]
source = "loop_qcd_qed_sm"
restriction = "default"

[process]
entries = [{ expression = "u d > u d h", name = "vbf" }]
loop_coupling_orders = ["QCD", "QED"]
coupling_order_policy = "explicit"
max_coupling_orders = { QCD = 0, QED = 3 }
squared_coupling_orders = ["QCD^2==2", "QED^2==6"]

[loop.preparation]
fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }

[color]
accuracy = "full"

[generation]
output = "artifacts/vbf"
```

#### Parameters that select a counterterm's form

A UFO counterterm can have one expression where a parameter is zero and another
where it is not (`cond(MB, 0, ...)`, `reglog(MB**2/MU_R**2)`), and the massless
counterterm is not the limit of the massive one. A generated artifact holds the
nonzero form of every such expression in adjustable parameters. Where that
expression vanishes, the request is refused with the key
`counterterm-parameter-branch`, which names the parameters and their values:

- **At generation**, when the card in use makes it vanish. With
  `simplify = false`, `loop_sm` keeps `MB` and `MC` adjustable while its cards set
  them to zero (`MC` on the default card, both on `no_b_mass`), so `u u~ > d d~`
  with `["QCD"]` is refused. With `simplify = true` (the default) the card's zero
  masses are constants and the request is served.
- **At a binding**, in every runtime: `Runtime.load(..., model_parameters=...)`
  and `set_model_parameters` in Python, `rusticol_virtual_open` and
  `rusticol_virtual_update_parameters` in C (status 1), `open` and
  `update_parameters` in Rust. A refused update changes nothing.
- **At a point**, for an expression in the renormalisation scale, or one that the
  evaluation's precision cannot tell from zero (a higher precision serves it).
  The call succeeds and the other points are served; the refused point has no
  value, status `failed` and the reason in its diagnostics (with
  `on_failure = "raise"` the call raises).

The remedy is to fix the parameter at generation; the message holds the line to
paste:

```toml
[loop.preparation]
fixed_parameters = { MB = "0", MC = "0" }
```

(on the default card only `MC` is zero), or to keep it nonzero. To serve both a zero and a nonzero mass, generate two
artifacts.

#### What the engine does not admit

What the engine does not admit fails at generation with a typed error that
names the rule, for example:

- leading and next-to-leading colour over tree currents that are not exact
  in N_c (currents mixing U(1)-subtraction grades): "colour-accuracy-nc-exact:
  ... LC needs N_c-exact tree currents ...". Leading and next-to-leading
  colour split such currents by grade, so identical-flavour quark lines (from
  `u u~ > u u~ g` up: `u u~ > u u~ d d~`, `g g > u u~ u u~`, ...) are exact
  and generate, as distinct flavours do; the rule guards any request whose
  currents would still mix grades. The check runs right after the trees are
  built, and every export repeats it, so no artifact carries a projection that
  is not exact;
- a `particle_veto` that removes a species running in the loops of a
  requested correction, on a model some of whose counterterm terms of that
  correction declare no loop content (`loop_particles = []`):
  "veto-unlabelled-counterterms: ... particle_veto removes the species
  [23, 24, 25, 250, 251], perturbative in the corrections ['QED'], and the
  model's counterterm vertices V_UV... write terms of those corrections
  without loop content ...", in the model preparation, before any tree is
  built, so a dry run reports it too (photon-only QED corrections on
  MG5_aMC's `loop_qcd_qed_sm` and its G_mu variant; see the particle veto
  below). Request the complete corrections;
- a vertex joining a coloured and a colour-singlet fermion that the request
  can use (a leptoquark `u e lq` vertex: one fermion line changing colour
  representation): "fermion-line-representation: ... the vertex V (u~ e- lq)
  joins a coloured and a colour-singlet fermion ...", before any tree is
  built. Veto a particle of the vertex (`particle_veto`) or bound its
  coupling order so that the request cannot use it;
- a loop vertex that the request's restricted tree model does not hold while
  its couplings are not shown to vanish at the model's restriction:
  "loop-vertex-outside-tree-model: ... the loop vertex V (...) at the
  coupling orders {...} has no term in the request's tree model ...". A
  vertex whose couplings vanish identically at the restriction (decided from
  their values: e.g. the W vertices of the off-diagonal CKM elements at the
  diagonal-CKM default restriction of `loop_qcd_qed_sm_Gmu`) is simply no
  loop vertex. Choose a restriction under which the vertex's couplings vanish
  exactly or one that keeps it, or veto or bound it out of the loops;
- fermions outside the loop sign rule: vertices joining two or more fermion
  lines (four-fermion contact vertices: "a loop vertex joins more than one
  fermion line"), fermions in colour representations other than singlets and
  (anti)triplets ("a fermion of colour representation 8 has no sign rule"), and
  Majorana fermions (refused when the model is loaded). Any number of
  colour-singlet (lepton) fermion lines, mixed with any number of quark lines
  and running through the loop or not, is admitted: `e- e+ > m- m+` and
  `e- e+ > e- e+` with QED corrections, `u u~ > e- e+ m- m+` with QCD
  corrections.

A process whose programs cannot be stored natively is refused with the
feature's key (see the stored programs below), for example a program whose
binary64 SymJIT application disagrees with its exact evaluator at the
generation's check ("plane-mismatch", naming the output: a model coupling by
its UFO coupling and vertex, a counterterm coupling with its epsilon power, or
a kernel). Tagged on-shell external photons with electroweak corrections
couple with alpha(0) and are stored natively, with 1/alpha(0) (`aEW0M1` of
MG5_aMC's G_mu loop models under `restrict_a0`) a runtime parameter
([external photons](#external-photons-alpha0-per-leg)). The check compares
at complex points off the real axis and at the request's parameter values,
so it depends neither on the parameters' names nor on their order; it
refuses a branch cut taken on different sides at those values, or a branch
cut of a program's inputs that no real point certifies.

A `particle_veto` drops every counterterm whose declared loop particles include
a vetoed particle. MG5_aMC's `loop_qcd_qed_sm` declares some R2 couplings for
the photon and Z loops together (e.g. the `u u~ g` R2, `R2_GUU2Cp`, with loop
particles `u` and `Z`), and its electroweak UV counterterms carry nominal loop
particles (none on the vertices, one representative on the two-point ones),
so photon-only QED corrections (the Z, W, Higgs and Goldstones vetoed) would
drop the photon's part of the former and keep the W and Z loops of the latter:
with lepton lines (`e- e+ > m- m+`) the single pole misses the QED Catani
operator's, and the finite part is wrong. Such a veto is therefore refused at
generation ("veto-unlabelled-counterterms", above) on every model with a
counterterm term of a requested correction that declares no loop content.
Photon-only corrections are not expressible on this model; full electroweak
corrections are.

The model's UV and R2 counterterms are taken as declared (`uv_complete`,
`model_r2_complete`): the engine does not check them against the loops.

MG5_aMC's `loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu` (shipped, see
[One-loop QCD+QED on loop_qcd_qed_sm](electroweak-and-madloop.md)) need no
compatibility setting: their `G-` loses the Goldstone flag of `G+`, which
model preparation repairs by structure and records
(`compatibility = "gmu_particle_anti"` is still accepted);
`loop.preparation.covariant_multiplets` is not supported by v2 (refused,
`covariant-multiplets`). `color.contraction` selects the seed contraction of NLC and full-colour virtuals: `auto` (default) contracts
the certified symmetric-group orbit pairs of the external gluons with the FFT
and the rest directly, `direct` contracts everything directly, and
`symmetric-group-fft` requires a certified pair (a process with fewer than two
external gluons has none and is refused at generation with the listed
`forced-seed-fft-unserved`, as are declared correlations with a forced FFT,
since observable columns are contracted directly). The FFT and the direct
contraction are equal up to rounding in every arithmetic; each evaluation
reports the algorithm it ran. The orbits are those of the loop's own seed
tables (the external gluons' permutations, certified on the exact colour
weights): loop requests keep the default `color.fft_basis = "adjoint"`, and
`"trace"` is refused unless the contraction is `direct`. A dry run
(`generate --dry-run`) reports what the configuration, the model preparation
and the Born need (the veto refusal "veto-unlabelled-counterterms", the
external-photon convention and the widths of the Born currents of an
electroweak request included), each with its listed key; the rest of loop
admission is checked by the generation only, and the dry run lists every key
with its remedy (`estimated_coverage.loop_configuration_refusals`,
`loop_admission_refusals`, `loop_internal_refusals`) and what the native
export refuses (`native_export_refusals`).

Particle veto. `[generation] particle_veto = ["t"]` (CLI `--particle-veto t`,
repeatable; Python `GenerationConfig(particle_veto=("t",))`) removes the named
particles, with their antiparticles, from every tree vertex of the v2
generation: the Born, the trees attached to the loops, the loop vertices and
propagators, and the counterterm program; every counterterm term whose loop
content (the UFO `loop_particles`) holds a vetoed particle is dropped, and so is
its external-field renormalisation. With loop_sm, `particle_veto = ["t"]` gives
massless five-flavour QCD (no top loop, no top decoupling term), the convention
of NJet. A vetoed vector boson takes its Faddeev-Popov ghosts with it (the ghosts
of its colour, charge and mass: vetoing `W+` also vetoes `ghWp` and `ghWm`),
whose loops without the boson would break the gauge cancellations. A vetoed
particle cannot be external. The veto is stored with the artifact's generation
request and in its generation filters; it needs a one-loop request.

Anomalous vetoes. A veto can keep model counterterms from cancelling that
cancel with every flavour admitted: vetoing `d s b` (or `t`) in a request with
a Z and gluons leaves the axial Levi-Civita R2 of the Z with gluons
(`R2_GGZ`, `R2_GGGVa`), which cancels between the members of complete quark
doublets, uncancelled. Such a request is refused by default
(`AnomalousVetoError`, naming the counterterm and the override). `[generation]
allow_anomalous_veto = true` (CLI `--allow-anomalous-veto`; Python
`GenerationConfig(allow_anomalous_veto=True)`) lowers those counterterms as tree
vertices and records the choice: the artifact's request record and its
generation filters (`allow_anomalous_veto`, `counterterms_anomalous_veto`:
rule -> cells). It needs a `particle_veto`.

Widths. By default (`mass_scheme = "real-on-shell"`) v2 virtuals use real
on-shell masses: loop propagators carry no width and the model counterterms
renormalise the real mass. Real on-shell takes the real part of every on-shell
renormalisation constant (the UFO's `CMSParam = 0`, MadLoop's
`complex_mass_scheme False`, Recola's `set_on_shell_scheme_rcl`; Recola's own
default is the complex-mass scheme, so a Recola real on-shell reference must
select it); the complex-mass scheme's limit of vanishing widths keeps the
absorptive parts of those constants (the imaginary parts of the self-energies
at the masses, of the size of M W), so it is not real on-shell: from 2 -> 3 on
the two differ by a one-loop amount that can be of the order of an electroweak
finite part (up to 1.2 of it in `u u~ > d d~ e+ e-`). A coloured particle that a tree current propagates
(the top in `g g > t t~`) must therefore have a zero width, fixed in the card,
otherwise generation and the dry run refuse the request (`coloured-width`; an
electroweak request refuses any width in its trees, `electroweak-width`):

```toml
[loop.preparation]
fixed_parameters = {MB = "0", WT = "0"}
```

`[loop] external_widths = "zero"` fixes the width parameter of every external
particle of the request to zero (stable external states; the widths of
particles that only propagate are kept), unless `fixed_parameters` names it;
the generation log names the widths it fixed. It reads the model's particle
records and the requested legs, for any process: in the complex-mass scheme it
is the generic remedy of `cms-external-width`, in the real on-shell scheme of
the external particles' own `coloured-width` / `electroweak-width`. The
default `"model"` keeps the model's widths.

Fixed parameters also define the kinematics. The external masses an amplitude
binds are those of its own native binding (the tree program's, in the
evaluation's carrier) at the effective fixed parameters: `fixed_parameters`,
the widths `external_widths` fixes and the model preparation's constants, in
place of the model's own values, its restriction applied; a derived mass such
as loop_sm's W mass is the value that binding computes in binary64. Every
point pyAmpliCol generates for a loop artifact takes them: its validation point,
whose record states them (`processes/<id>/validation-momenta.json`,
`"masses"`), the points of `pyamplicol check` and of the generation's own
probes (check's starting momenta take the slice's exact evaluator of the
same parameters, and are put on the slice's shells by check itself), and the
flat phase-space points of `evaluate`, `profile` and the benchmark runner
without a momenta file, which take the masses the LOADED runtime's executor
binds (`evaluate --model-parameters` included: MT = 160 at evaluation
draws tops of 160 GeV; the thresholds and the cuts' massless legs follow) in
the requested leg order (a permuted selector or a process-group member);
`model/parameters.json` states the bound values. `profile` and the benchmark
runner evaluate at the artifact's own parameters and refuse
`evaluation.model_parameters`. A card fixing `MT = "173"` on a restriction
whose top mass is 174.3 thus gives points on the 173 shell. In the
complex-mass scheme an external state is stable and its shell is its real
mass parameter squared (the complex pole mass is only propagated). An
external mass that runs with the renormalisation scale (none in the shipped
models) has no shell before the point's scale is known: automatic point
generation is refused for it (give the momenta). Loading an artifact whose
stored validation point is off the masses it binds is refused by the Python
runtime (`Runtime.load`) with a request to regenerate it, and the standalone
flat-point drawer refuses a loop validation record without bound masses; the
native SDKs' open performs no such check.

#### Complex-mass scheme

A resonant particle needs the complex-mass scheme, MG5_aMC's `set
complex_mass_scheme True`:

```toml
[loop.model.scheme]
mass_scheme = "complex-mass"
```

Stated alone, `mass_scheme` selects the scheme over the model's own (source or
shipped) loop declaration. Generation then runs on MG5_aMC's transform of the
model: every particle with a nonzero width at the card propagates with its
complex pole mass `sqrt(M^2 - i M W)`, which the parameters, counterterms and
couplings read too (`CMSParam = 1`; internal widths take their real part; the
Yukawa couplings follow the masses). Masses and the nonzero widths stay real
inputs of the evaluation; a width that is zero at the card (fixed, or zero on
the restriction card) gives its particle no pole mass and stays zero. The
scheme refuses, with listed keys: an external
particle with a width (`cms-external-width`: external states are stable), a
width-carrying particle whose mass is not an external parameter
(`cms-internal-mass`, e.g. loop_sm's W), a fixed Yukawa input
(`cms-yukawa-input`), a coupling that restriction simplification removed and
the transform revives (`cms-revived-coupling`, see
[What restriction simplification specialises](#what-restriction-simplification-specialises)), a value
of `mass_scheme` other than `"real-on-shell"` and `"complex-mass"`
(`mass-scheme`), a complex fixed parameter in either scheme
(`complex-fixed-parameter`), a model binding a helper without a complex-mass
continuation that the request's own counterterms reach (`cms-model-helper`:
`B0F`), and, on the five-flavour electroweak models, counterterms of the
request that bind an electroweak counterterm parameter at a nonzero bottom
mass (`cms-five-flavour-massive-b`, decided at the dry run and generation, see
[One-loop QCD+QED](electroweak-and-madloop.md); an adjustable massless b is
then fixed to zero, and a run-time value other than zero is refused). Stored artifacts take the complex pole
masses in their native point inputs (the loop propagators read M^2 - i M W; the
binary64 fast-engine threshold reads |re| + |im| of it), so they keep native
point inputs and relocate as any other artifact. A width changed at run time
may be zero (the real-mass limit), which puts counterterm arguments on their
branch cuts: an argument that is real when the zeroed widths vanish reads its
real part there and every zero imaginary part of a cut argument is made
positive, so every precision takes the principal value (checked against
MadLoop CMS on `e- e+ > mu- mu+` with all, some and none of the widths zero;
where MadLoop's double and quadruple precision disagree, pyAmpliCol's
precisions agree with each other and with one of them). In double-double a width must
stay at least 1e-150 of its mass, or be zero (`complex-mass-master` otherwise,
a model-parameter error naming the plan mass).

#### Run-time parameters of a loop artifact

An evaluation
(the Python API and the native SDKs alike) refuses an empty parameter name, a
value that is not a finite decimal number (a number, or ASCII decimal text:
surrounding whitespace and underscores are ignored, fractions and non-ASCII
digits are refused), unknown parameter names, the renormalisation-scale
parameter (`mu_r2` sets it per point) and a value other than the one a parameter
was fixed to at generation (the card's `fixed_parameters` and those the model
preparation fixes, e.g. a colour declaration's external scheme constants, which
the refusal names as such: they are not run-time parameters); a parameter
update with one refused entry changes nothing, and every client checks the
entries by name, so a mapping with several refused entries gets the same
message everywhere. Other known parameters are accepted even where
the process does not use them (for example a width only loop propagators would
carry). The renormalisation-scale parameter is the
external parameter at UFO/SLHA code `LOOP 1`, or the only one in block `LOOP`.
Generation records which model-derived values depend on it: for the usual NLO
models only the counterterms do, and a batch of points at several scales is
evaluated at once; for a model whose Born couplings or masses run with the scale
(a running-coupling or MSbar-mass UFO) an ordinary evaluation (`evaluate`, every
SDK) is evaluated per scale, so every point equals its evaluation at that scale
alone. Colour- and spin-correlated and helicity-resolved evaluations of such a
model take one scale per call: a batch of several scales is refused with a
`ValueError` naming the scale-dependent couplings, constants or masses (call
them once per scale).

#### What a loop artifact stores

A v2 artifact stores its whole program: the loop plan and its per-point tree,
Born, counterterm and parameter programs (`point_inputs = "native-v2"`), the
latter as SymJIT IR recompiled for the loading CPU and as saved Symbolica states
for double-double and arbitrary precision, with the companion of the
certified-scaleless families that the `"uv"` and `"ir"` pole selections
evaluate and the colour- and spin-correlated and helicity-resolved columns. No
call of a loaded process regenerates anything: every pole selection, stability
check, arithmetic, model-parameter change, per-order partial, exact flavour
member, correlated, resolved and catalogue call reads the stored programs, and a
load takes a small fraction of the generation time. A process whose programs
cannot be stored natively is refused at generation with the reason, never stored
for a regeneration at load. The SymJIT IR of the kernels is compiled at -O2,
whatever `evaluator.jit.optimization_level` says (a program whose -O2 code fails
the generation's plane check is kept at level 0 instead: a SymJIT SIMD defect,
see the portability guide), and that of the parameter program at level 0. The
artifact holds no absolute path, user or host name of the generating host; a
copy moved to another directory, user or machine loads without regeneration and,
with the same pyAmpliCol build (Python package and native extension), gives
bitwise-identical binary64 results on CPUs of the same SymJIT class (x86-64 with
AVX and FMA3; AArch64 is expected to behave the same but is untested); other CPU
levels (checked under emulation) run the saved states and agree to rounding
([portability](artifacts-and-portability.md#cpu-requirements-of-symjit-kernels)).
Binary64 evaluation needs no Symbolica licence, at any model parameters, pole
selection and scale, except for loops routed to the exact engine at light
masses (above: they use pyAmpliCol's own Symbolica key, which expires on
2028-03-01, after which they need a personal licence); double-double and
arbitrary precision use pyAmpliCol's own Symbolica key as well, and so does
generation (tree and loop: the Python package and every native entry point), so
a user without a personal licence generates without Symbolica's restricted
mode until that date. The native SDKs
(C, C++, Fortran, Rust) open a v2 artifact through `rusticol_virtual_open` and
evaluate binary64 virtuals, bitwise equal to the Python API, without a licence
(with the same exception):
`rusticol_virtual_set_poles(handle, poles)` takes the same pole selections as
the Python API: `"all"` (the default) every pole, `"none"` the finite part alone
(its pole-only work skipped natively, the pole entries quiet NaNs), `"uv"` and
`"ir"` the split selections (the finite part is the same in all four);
model parameters (at open and through `rusticol_virtual_update_parameters`)
follow the Python API's rules above, with the same messages
(`RUSTICOL_VIRTUAL_INVALID_ARGUMENT`); the default R2 strategy `"auto"` selects
the artifact's model R2; `rusticol_virtual_set_arithmetic(handle, arithmetic,
digits)` selects binary64, double-double or arbitrary precision as the Python
API's `arithmetic=`/`precision=` (equal `Decimal` values, as decimal literals
through `rusticol_virtual_result_decimal_json`); helicity-resolved and colour-
and spin-correlated calls (`request.resolved = 1`,
`rusticol_virtual_evaluate_correlated[_with_sources]`) evaluate the process's
stored observable columns, bitwise equal to the Python API's `evaluate_resolved`
and `evaluate_correlated_many` in binary64;
`rusticol_virtual_set_stability_checks(handle, rotation_count, rotations,
reduction_direction, rescaled, cross_backend)` sets the Python API's
`stability_checks=` (off by default: no estimate, no extra cost), and each
successful point of a binary64 ordinary call then carries the Python API's
estimate in the result's diagnostics (`"stability"`). The stability rescue is
the Python API's alone. A
v2 artifact carries no API
bundle (a requested `emit_api_bundle` is dropped with a recorded configuration
adjustment).

To evaluate numerical colour/spin requests, set
`evaluation.correlated_requests = "data/requests.json"`. The file maps output
labels to the existing `color_correlation` and `spin_vectors` fields described
in [correlated CLI requests](command-line-interface.md#correlated-requests).
It works for tree and virtual artifacts and cannot combine with `resolved = true`
or nonempty `color_flow_ids`. Tree correlated arithmetic follows its existing
API default (arbitrary precision); virtual arithmetic and precision are bound at
load, before parameter evaluation. Request JSON preserves exact decimal
components and rejects duplicate fields or colliding integer leg keys.

The model-parameter card is a flat JSON object:

```json
{
  "aS": 0.117,
  "MZ": 91.1876,
  "complex_parameter": [1.0, -0.25]
}
```

Values must be finite real numbers or `[real, imaginary]` pairs. A one-loop
artifact takes real values only (a nonzero imaginary part is refused), as numbers
or as exact decimal strings. Direct parameter overrides are applied after the card and win atomically.

## Profiling card

Run cards retain `action = "benchmark"`; the preferred direct CLI spelling is
`pyamplicol profile`:

```toml
action = "benchmark"

[evaluation]
artifact = "artifacts/pp_zjj"
process = "d d~ > g z g"
momenta = "data/pp_zjj_momenta.json"

[benchmark]
target_runtime = 1.0
batch_size = 128
precision = 16
warmup_runs = 2
minimum_samples = 5
color_flow_ids = ["1"]
```

With both benchmark selector lists empty, LC profiling infers the stored
layout's deterministic hot workload. Explicit subsets and selected-axis lists
override that default; a complete summed-axis list is normalized to equivalent
omission. A valid shape outside the optimized layout emits at most one pre-loop
warning per loaded process.

A one-loop artifact is profiled on both reduction backends side by side
(`[evaluation] reduction` selects one): per stage (trees, dressing, scatter,
reduction, rest, from the native executor's stage report of the timed
calls, each on a new batch of `batch_size` distinct flat points;
`batch_size`, `warmup_runs`, `minimum_samples` and `target_runtime` apply;
timed on one core, one fully optimistic pass per point: the backend's
unchecked reduction alone, no checks, refused lanes rescued) and/or as
stable-digit statistics over flat points. `[evaluation] lane_rescue = false`
times and measures pure binary64 calls. `[benchmark] checked = true` times the checked mode instead;
`[evaluation] reduction_unchecked` also makes the stability run's binary64
calls unchecked (not with `checked`), and `mu_r2` sets the scale (default:
per point the squared invariant mass of its initial state). The loop settings of
`[benchmark]`:

```toml
[benchmark]
runtime = false          # --runtime: time per point and stage
stability = true         # --stability (neither set: the runtime only)
stability_points = 1000  # --stability-points: flat (RAMBO on diet) points (unset: what the budget affords)
n_core = 10              # --n_core / --n-core: worker processes of --stability only
ground_truth = "double-double"  # --ground-truth: dd, arb (500 digits), arb:DIGITS or none
checked = false          # --checked: time the checked mode, not the optimistic pass
runtime_threads = 1      # --runtime-threads: native threads of each runtime timing call
# all_backends = true    # --all-backends: every backend whatever the budget (unset: only the default one on an expensive process)

[evaluation.phase_space]
seed = 1                 # --seed: point i from seed + i
sqrt_s = 1000.0          # --sqrt-s (null: the generation's convention on the bound masses)
# pt_min = 25.0          # --pt-min: cuts on the massless partons, photons and
# delta_r_min = 0.7      # --delta-r-min: charged leptons (unset or 0: none)
# cut_attempts = 100000  # attempts per point before the cuts are refused (unset: 100000)
```

The flat points (the timed points without a momenta file, and the stability
points) are those of [`[evaluation.phase_space]`](command-line-interface.md#evaluate-without-a-momenta-file):
`profile --seed` and `--sqrt-s` set its seed and energy.

See the [command-line guide](command-line-interface.md#profile) for the
definitions of the tables.

See [Runtime and Selectors](runtime-and-selectors.md) for evaluation and profiling
semantics.

## Output and progress

```toml
[output]
format = "human"
color = "auto"
progress = "auto"
log_level = "warning"
```

- The `pyamplicol` CLI always produces aligned colored terminal tables unless
  the invocation includes `--json`. The run-card `format` field remains part
  of the typed configuration used by the Python API and recorded provenance;
  it does not silently switch CLI stdout to JSON.
- `pyamplicol ... --json` reserves standard output for stable, uncolored,
  machine-readable data.
- `auto` progress uses a TTY progress bar interactively and rate-limited log
  messages otherwise.
- `Ctrl-C` during profiling retains completed timing blocks and marks the result
  partial.

## Resolve configuration from Python

```python
from pathlib import Path

from pyamplicol.config import resolve_config

resolution = resolve_config(
    {
        "schema_version": 1,
        "action": "generate",
        "model": {"source": "models/json/sm/sm.json"},
        "process": {"entries": [{"expression": "d d~ > z g"}]},
        "generation": {"output": "artifacts/builtin_ddbar_to_zg"},
    },
    base_dir=Path("pyamplicol-examples"),
    overrides=("generation.workers=2",),
)
print(resolution.effective.generation.output)
```

For a mapping, relative paths use `base_dir`; without it they use the current
working directory. Values supplied through `--set` or `overrides=` use TOML
syntax, so quote strings containing spaces.

## Further reading

- [Generation Modes and Evaluators](generation-modes-and-evaluators.md)
- [LC workloads and execution modes](lc-workloads-and-execution-modes.md)
- [Models and Processes](models-and-processes.md)
- [Runtime and Selectors](runtime-and-selectors.md)
- [Exhaustive current schema](https://github.com/MadGraphTeam/pyamplicol/blob/main/examples/all_options.toml)
