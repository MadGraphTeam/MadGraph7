---
title: "UMAMI and MadSpace"
nav_order: 3
parent: "Python API"
---
<!-- SPDX-License-Identifier: 0BSD -->
# UMAMI and MadSpace

The generated `API/umami` SDK exports a matrix-element shared library implementing
the [Unified MAtrix eleMent Interface (UMAMI)](http://docs.madgraph.org/latest/madspace/umami-api.html).
It lets a C/C++ executable or MadSpace evaluate a pyAmpliCol artifact through the
same Rusticol runtime used by the other [native APIs](native-apis.md).
The library needs no Python interpreter at evaluation time.

The UMAMI exporter ships with the package. `pip install` (or `just
dev-install` in a checkout) updates the installed package, not `git pull`;
check which interpreter and exporter are imported with:

```console
python -c "import sys; import pyamplicol.artifacts.umami as umami; print(sys.executable); print(umami.__file__)"
```

## Generate and build

Ordinary generation includes the API bundle by default:

```console
pyamplicol generate 'g g > g g g' ./artifacts/gg_ggg \
  --model built-in-sm --color-accuracy full
make -C artifacts/gg_ggg/API/umami
make -C artifacts/gg_ggg/API/umami run
```

The generated directory contains `umami.h`, the adapter and provider tables, a
Makefile, `umami_driver.c`, `metadata.json`, and usage/licensing information.
The Makefile obtains headers and native link arguments from the active
pyAmpliCol environment:

```console
rusticol-config --cflags
rusticol-config --libs
```

If necessary, select the installation and build directory explicitly:

```console
make -C /absolute/artifact/API/umami \
  RUSTICOL_CONFIG=/absolute/venv/bin/rusticol-config \
  BUILD_DIR=/absolute/build/umami
/absolute/build/umami/umami_driver /absolute/artifact
```

The default build directory is the sibling
`.pyamplicol-api-build/<artifact-name>/umami`, outside the immutable artifact.
A single provider produces **`libumami.so`** and **`umami_driver`** on both Linux
and macOS; the `.so` suffix is retained on macOS. Rusticol is statically included
in the provider and its symbols are hidden. The standalone driver links only
the UMAMI library, not another copy of Rusticol. GMP, MPFR and MPC are
statically included as well (they are part of the Rusticol archive; see
[GMP, MPFR and MPC in the wheels](installation.md#gmp-mpfr-and-mpc-in-the-wheels)),
so the provider needs no file of the pyAmpliCol installation at run time and
can be moved with its driver to another machine.
The Rusticol archive itself ships xz-compressed in the wheels: the Makefile's
first `rusticol-config --library` unpacks it once into the per-user cache
(`$PYAMPLICOL_CACHE_DIR/sdk/`, otherwise `~/.cache/pyamplicol/sdk/` on Linux
and `~/Library/Caches/pyamplicol/sdk/` on macOS), and the provider links that
copy ([The SDK archive cache](native-apis.md#the-sdk-archive-cache)). It reads a saved validation
point and prints the matrix element as JSON. Optional arguments select a
zero-based channel and flavour:

```console
/absolute/build/umami/umami_driver /absolute/artifact 0 0
```

### Link your executable

Include the generated `umami.h` and link your executable to the generated
library. The generated Makefile and driver are complete examples. For a
single-provider library and paths without shell quoting requirements:

```sh
# Linux: place the executable beside libumami.so.
cc -I/absolute/artifact/API/umami my_driver.c \
  -L/absolute/build/umami -lumami -Wl,-rpath,'$ORIGIN' \
  -o /absolute/build/umami/my_driver

# macOS: the filename remains libumami.so.
cc -I/absolute/artifact/API/umami my_driver.c \
  /absolute/build/umami/libumami.so -Wl,-rpath,@loader_path \
  -o /absolute/build/umami/my_driver
```

Keep the executable and provider together when relocating them, and retain the
whole generated artifact and any native evaluator dependencies; a provider
built from a distribution wheel also needs its three runtime libraries next
to it or on its library path once moved away from that environment. `rusticol-config`
is needed to **build the provider**, not to add a second Rusticol library to its
consumer. Distribute the generated `UMAMI_LICENSE` notice with the provider;
the upstream public header retains its license, independently of the adapter's
0BSD license.

## Initialization, inputs and normalization

This adapter intentionally gives `param_card_path` a different meaning from the
usual UMAMI convention: pass the **absolute artifact-directory path**, not a
parameter-card file.

```c
#include "umami.h"

UmamiHandle handle = NULL;
UmamiStatus status = umami_initialize(&handle, "/absolute/artifact");
if (status != UMAMI_SUCCESS) {
    /* Report the error; do not evaluate this handle. */
}
/* Evaluate using umami_matrix_element, then release the handle. */
umami_free(handle);
```

Each handle starts from the saved model defaults and owns independent mutable
state. Use a separate handle per thread. The provider checks that the loaded
artifact matches the one used to generate its tables. Metadata is available before
initialization because it is compiled into the library.

Momenta have components `(E, px, py, pz)` and UMAMI's column-major layout:

```text
momenta[event + stride * (particle + particle_count * component)]
```

`count` events are evaluated beginning at `offset`, with
`offset + count <= stride`. Scalar input and output arrays use the same event
indices. Values outside the requested output slice are untouched. Inputs must
be finite and indices valid. Check every returned `UmamiStatus`.

| Input | Meaning |
| --- | --- |
| `UMAMI_IN_MOMENTA` | Required momenta in the physical external order from metadata. |
| `UMAMI_IN_CHANNEL_INDEX` | Zero-based index into `channels`; defaults to zero. |
| `UMAMI_IN_FLAVOR_INDEX` | Zero-based index into that channel's `processes`; defaults to zero. |
| `UMAMI_IN_ALPHA_S` | Optional per-event strong coupling, only when the model supplies an unambiguous declaration. |
| `UMAMI_IN_RANDOM_HELICITY` | A number in `[0,1)` selecting the returned helicity index with probability proportional to its contribution. |
| `UMAMI_IN_HELICITY_INDEX` | Evaluates only this exported helicity, an index into the metadata `helicities`. |

The matrix-element output sums the artifact's **available helicities**, unless
`UMAMI_IN_HELICITY_INDEX` selects one of them. A
generation restricted to one helicity is therefore not an unpolarized provider;
consult `runtime_processes[].coverage` and `runtime_processes[].helicity_ids`
(the available helicities) in the metadata.
The result already includes Rusticol's incoming spin/colour averaging and
identical-final-state normalization. Do not apply these factors again.

LC channels select additive physical colour contributions. NLC/full-colour
channels return the already contracted colour result, not a separately sampled
colour flow. In particular, the absence of an LHE colour-flow reference for a
contracted result is intentional. Metadata integration multiplicities are
**not** silently included in `UMAMI_OUT_MATRIX_ELEMENT`: the integrator applies
them once when assembling physical contributions.

The adapter reports supported and required inputs and supported outputs through
`umami_supported_inputs`, `umami_required_inputs` and
`umami_supported_outputs`. Besides matrix elements, it supplies informational
helicity indices, and colour indices for LC only. Exported helicity indices
refer to the metadata `helicities` table, with the values in the physical
external order of the momenta, and the sampled index follows the helicity
distribution of the contribution. Contracted-colour providers
do not advertise a colour-flow count or colour-index output. Random colour
selection,
diagram-resolved outputs and GPU execution are currently unsupported. Query
capabilities rather than assuming every UMAMI operation is implemented.

### Parameters

`umami_set_parameter` and `umami_get_parameter` use the model's parameter names.
Updates use Rusticol's validated setter and refresh dependent parameters;
immutable or invalid values are rejected. Event-wise αs overrides are temporary
and restore the persistent handle value after evaluation.

An αs input is advertised only for an explicit model mapping or a standard UFO
external `SMINPUTS[3]` declaration. It is not guessed from particle names or
coupling powers. The built-in demonstration model has no such declaration, so
its integration uses the saved coupling defaults; a suitable UFO model can
support the optional running-coupling workflow.

`UMAMI_META_MASSES` contains the **saved default** external masses and is not
handle-specific. An integrator using these fixed masses must not change mass
parameters without also updating its kinematics and checking the grouping
assumptions. Regenerating the provider at the desired masses is the simplest
consistent workflow.

## Providers and generated metadata

UMAMI metadata is fixed for a library, so one library cannot transparently
switch between incompatible external sizes or mass patterns. Compatible
processes share a provider; otherwise the SDK emits `libumami_p0.so`,
`libumami_p1.so`, and corresponding `umami_driver_p0`, etc. The root
`metadata.json` is then a provider index pointing to
`providers/p0/metadata.json`, etc. Select a matching library and metadata entry;
do not sum alternative providers without checking their process selections.

For example:

```console
make -C /absolute/artifact/API/umami run PROVIDER=p0
```

A provider's metadata contains:

- `provider`: fixed external size, incoming count, masses, colour accuracy and
  optional αs parameter.
- `channels[].processes`: the channel/flavour selectors consumed by UMAMI, with
  physical PDGs and integration weights referenced by `matrix_elements`.
- `channels[].phasespace_channels`: the colour-ordered phase-space channels
  of a channel, each a cyclic `phasespace_order` of the legs and the s-channel
  `resonances` (`pdg`, decay `legs`) it maps out. The first one is the
  channel's own, which samples it; the others only enter the weights. A
  selector lists its own and its partners' phase-space channels in
  `multichannels`, its own first; the partners differ in where its colour
  singlets attach to the colour lines (after the antiquark ends, in every
  order and distribution, as in AmpliCol), in the non-cyclic order of three or
  more lines, and in which compatible (nested or disjoint) set of
  colour-singlet resonances of the process they follow, with a non-resonant one
  always included. The candidates are every resonance whose mass and width are
  not zero in the model: drop those that cannot go on shell with the
  parameter-card values, without merging the channels that then agree. A
  contribution is exported once per partner, as a selector of that partner's
  channel with its final-state legs relabelled so that the channel is the
  canonical one of its pattern; the physical `members` are listed by the first
  copy only. Weight each copy by its own density over the densities of all its
  `multichannels`: the copies then add up to the contribution.
- `channels[].colored_resonances`: the coloured resonances (`pdg`, decay
  `legs`, `color`) of its selectors, which the phase-space channels do not
  follow; reject the parameters if one of them can go on shell.
- `pdg_ids`, `color_orders`, `color_flows` and `helicities`: shared physical
  configuration tables. Indices are zero-based and colour-flow references can
  be absent for contracted colour.
- `helicity_groups` and `helicity_mappings`: the helicity groups (lists of
  `helicities` indices) and helicity mappings of the `processes` entries,
  whose `helicities` and `helicity_mappings` are indices into them. A mapping
  has one list per field, an entry per helicity: `helicity` (a `helicities`
  index), `representative` (an index into the top-level `helicity_ids`),
  `coefficient` and `structural_zero`. Schema 4 and 5 documents have a list of
  `{helicity, representative_id, coefficient, structural_zero}` records
  instead.
- `helicity_ids` (top level, schema 6): the representative helicity ids of the
  helicity mappings only, each once. It is not the list of available
  helicities; that is `runtime_processes[].helicity_ids`.
- `helicity_exports`: the exported helicity of each runtime helicity, one list
  per distinct export. A `runtime` record's `helicity_export` is an index into
  it (schema 6); in schema 4 and 5 documents it is the list itself.
- `runtime` and `members`: the representative evaluator, certified momentum
  permutations and covered physical contributions. A runtime evaluates input
  leg `permutation[j]` as its leg `j`. A crossed flavour-union member
  (`process.flavor_union_crossing`) also carries `momentum_signs`: its
  runtime leg `j` gets `momentum_signs[j]` times that momentum (all four
  components), -1 where the two legs lie on different sides of the `>`. Its
  `helicity_export` and helicity tables already give the member's own
  helicities, and its colour tags are those of the member. Documents are
  written with `schema_version` 6. Older artifacts have 4, or 5 when they
  carry such records, and a reader refuses `momentum_signs` under 4. Reweight
  providers take such an artifact as their leading-colour reference (the
  flavour switch too) and as their target: a crossed target row reads
  `momentum_signs` times its momenta, and its helicity signs, read back from
  `helicity_export`, map the event helicities to the target's. The data file then
  has the optional sections `FTHS` and `STSG` with these signs.
- `grouping` and `runtime_processes`: the assumptions and available coverage
  needed to interpret those contributions correctly.

Physical incoming PDGs remain oriented for PDF evaluation. Aliases name the
same computation; they are not automatically extra integrable contributions.
The copies of a contribution must be weighted as above, since their naive sum
would count it once per partner.

### Per-event provider data

One call may mix events of every channel and flavour index. For an event with
channel index `c` and flavour index `f` the provider evaluates the one
contribution `channels[c].processes[f].runtime`, so the colour flow and the
union member are functions of `(c, f)`, not inputs of their own. It returns
`factor` times that runtime's value; internally it batches the events of one
runtime process, and the assignments of one flavour-union template in one
call.

| `runtime` field | Meaning |
| --- | --- |
| `process_index`, `process_id` | The `runtime_processes` row and stored process that run: the template for a union entry, possibly a structurally equal representative otherwise. |
| `color_id` | The LC flow of that process that runs, `null` for contracted colour. For a union entry always a template flow (the replay or identical-orbit representative); the member's own flow id is `members[].color_id`. |
| `color_axis` | Union entries: the index of `color_id` on the runtime's colour axis, the per-point flow selector. |
| `color_index` | Index into `color_flows`: the physical contribution's LHE colour tags, returned as `UMAMI_OUT_COLOR_INDEX`. |
| `permutation` | Runtime leg `j` reads input leg `permutation[j]`; it composes the channel's relabelling, the member relation, any kept replay and any relabelling of identical outgoing particles onto the orbit representative whose runtime the member shares. |
| `momentum_signs` | Crossed union members only: runtime leg `j` takes `momentum_signs[j]` times that momentum. |
| `factor` | `1.0` on union entries (the runtime applies the member factor to the assignment), the group factor of a flavour-blind member, otherwise `1.0`. |
| `assignment`, `assignment_key` | Union entries: the assignment id on the template runtime and its process id (the member's, or the template's own). |
| `helicity_export` | Runtime helicity index to exported helicity (`helicities`, input leg order, signed by `rho` for a crossed member), through `helicity_exports` in schema 6. |

A union member's pattern signs and pattern selection, its factor and its
charge conjugation are not in the metadata: read them from
`process-groups.json` or from the member entries of a
[recurrence export](../reference/recurrence-export.md#reached-through-umami),
which keys them by `assignment_key`. Only the signs and the factor of that
entry apply; the program is the runtime's `(process_id, color_id)`. The flavour weights in
`matrix_elements[].factor` (in MadGraph7 the flavour factor of a subprocess)
are applied by the integrator, MadSpace, not by the provider.

## Automatic symmetry grouping

UMAMI always applies proven computation reuse and integration grouping, including
equivalent contributions with different physical final-state flavours. There is
no grouping setting. Using the compact integration contributions assumes
**permutation-invariant, flavour-blind cuts and observables**, as recorded in
`grouping.assumptions`. The `grouping` object also reports physical and exported
contribution counts; it has no mode selector.

An exporter still accepting a `grouping` argument, or saved metadata containing
`grouping.mode`, belongs to the older contract. The example scripts reject such
metadata, and the orchestrator checks the installed exporter before optional
integration imports. After updating the Python code, regenerate into a new
`--output` directory without `--reuse` and build the matching shared library.
Old JSON and `.so` pairs cannot be repaired by editing metadata counts or
multiplicities: the provider tables are compiled into the library. The example
reports actual channel, representative and physical-member counts from its
metadata.

Integration contributions are quotiented by permutations of identical
final-state PDGs, using physical **oriented** colour topology and preserving
the available helicity coverage. There is no additional reflection quotient or
incoming-beam exchange. With complete LC coverage, `g g > g g g` therefore
exports four representatives for its 24 physical colour contributions, with
integration multiplicity six each. The full-colour result is already contracted:
it remains one contribution, with no extra factorial
multiplier. This integration multiplicity is distinct from Rusticol's existing
identical-final-state normalization.

Equivalence is derived from model expressions and generated computation, not
equal default parameters, particle categories or a hard-coded Standard Model
process list. Unproved relations remain separate, except for the explicit
`--flavor-blind` assumption described below. Grouping never assumes equal
PDFs, exchanges the two beams, or identifies unequal mass parameters.

A representative's weighted integral reproduces its orbit
**only under the recorded assumptions**, including cuts invariant under the
recorded permutations and blind to final-state flavour. Multiplicity times a
representative is not the pointwise sum at a given labelled momentum point.
Metadata retains all physical `members` and their momentum mappings for
pointwise reconstruction.
Arbitrary labelled-leg or species-sensitive cuts require expanding those members
and applying each cut to its physical contribution; they cannot be applied to
the compact weighted representatives. Physical incoming PDGs and their PDF
weights remain distinct. Grouping metadata does not change the native evaluator
build identity.

### Flavour-blind members

With `--flavor-blind`, generation keeps one representative per flavour class
and records the other processes as ungenerated members in
`process-groups.json`. The provider still exports every member, without a
`runtime_processes` row of its own: its selectors evaluate the representative's
runtime through the recorded momentum permutation, and its `members[].runtime`
names the representative. A member with the incoming PDGs of an existing
selector evaluated identically becomes one more `matrix_elements` row of that
selector, like other final-state flavours; otherwise it is a selector of its
own.

The permutation may exchange the incoming legs, as between `u g > u g` and
`g u > u g`. This relabels the member's momenta explicitly and is not a beam
exchange assumption: the selector keeps the member's physical incoming PDGs for
its PDF weights. Members related by charge conjugation, such as `u~ g > u~ g`,
use the representative's colour flows reversed, so their LHE colour tags and
helicity labels are those of the member.

The equality of these matrix elements is the user's `--flavor-blind`
assumption, not a proof. Every provider exporting such members records it as an
additional `grouping.assumptions` entry; `process-groups.json` keeps any
warning issued when a relabelling is not a symmetry of the model. A member
whose relabelling moves unequal masses, or maps a restricted helicity selection
onto a different set, is exported by a separate provider that loads the
representative's runtime. Processes grouped numerically were generated and keep
their ordinary export. [Process Grouping](process-grouping.md) defines the
flavour classes, the recorded relations and their warnings.

## MadSpace

MadSpace loads the generated `API/umami` library through its UMAMI
matrix-element loader with the `metadata.json` written beside it (see
[Generate and build](#generate-and-build) and
[Providers and generated metadata](#providers-and-generated-metadata)). The
library needs no Python interpreter; the generated `umami_driver.c` is a
minimal C caller of the same entry points. MadSpace, MadNIS and PDF sets are
not pyAmpliCol dependencies; install them separately. MadSpace's massless
two-beam scattering flux rejects massive incoming legs; the UMAMI provider
itself has no such restriction. The other native interfaces are described in
[Native APIs](native-apis.md).

## Versioned virtual extension (source delivery)

The loop development source also provides an explicitly versioned
[pyAmpliCol UMAMI virtual extension](../../rust/loop-reduction/sdk/umami/README.md).
It reuses UMAMI's column-major batch layout and offset/count/stride conventions
while returning all Born/virtual squared orders, all three Laurent coefficients
and mandatory point statuses. It makes one bulk call to the shared virtual SDK
and serves a plan v4 (v2 engine) process's helicity-resolved and colour- and
spin-correlated outputs from its stored observable columns, in the handle's
pole selection and arithmetic (`rusticol_virtual_set_arithmetic`: binary64,
double-double or arbitrary precision; the exact decimals of the extended
carriers come with the optional diagnostic result), bitwise equal to the Python
API in binary64; it has no verification policy (the stability rescue is the
Python API's alone). For a loop-induced process it also takes the tree
provider's `UMAMI_IN_HELICITY_INDEX` (per event the zero-based helicity row:
that row's |A(h)|²/avg, only that row evaluated) and, for resolved output, the
key `PYAMPLICOL_UMAMI_V1_IN_COLOR_RESOLUTION` (`"amplitude-basis"`: per
helicity row the amplitude-basis anchors, an explicitly basis-dependent split
summing to the row's value); a loop-induced process has no colour flows (full
colour only), and random helicity or colour selection is not offered.

This is a pyAmpliCol extension, not standard UMAMI virtual interoperability.
It adds separate versioned symbols and keys; the tree ABI described above is
unchanged. Signed virtual values are never sampled as probabilities, and the
extension does not replace `UMAMI_OUT_MATRIX_ELEMENT` with a finite-only value.
The current delivery is source-level; ordinary generated `API/umami` bundles do
not yet include it. Mapped-process channels remain unsupported in this
extension.
