---
title: UMAMI and MadSpace
parent: Interfaces
nav_order: 4
description: "Build a pyAmpliCol artifact into a UMAMI matrix-element library for MadSpace or your own program, and read its inputs, normalization and grouping."
---
<!-- SPDX-License-Identifier: 0BSD -->
# UMAMI and MadSpace

Every tree-level artifact (the generated process directory) contains the
sources of a shared library that implements the
[Unified MAtrix eleMent Interface (UMAMI)](https://docs.madgraph.org/latest/madspace/umami-api.html).
MadSpace loads it to integrate the process, and any C or C++ program can link
it. The library evaluates through the same native runtime as the
[C, C++, Fortran and Rust](native-apis.md) interfaces and needs neither Python
nor the pyAmpliCol installation at run time.

## The calls at a glance

| Step | Call |
|---|---|
| open the library's process | `umami_initialize` |
| what it reads, needs and returns | `umami_supported_inputs`, `umami_required_inputs`, `umami_supported_outputs`, `umami_get_meta` |
| change a model parameter | `umami_set_parameter`, `umami_get_parameter` |
| evaluate a batch of events | `umami_matrix_element` |
| close | `umami_free` |
| one-loop artifacts | `pyamplicol_umami_virtual_v1_evaluate` ([Versioned virtual extension](#versioned-virtual-extension)) |

Every call returns a `UmamiStatus`: check it, and stop on any value but
`UMAMI_SUCCESS`.

## Generate and build

Generation writes the UMAMI sources into `API/umami` by default; `make` builds
the library and a small driver, and `make run` evaluates the stored
validation point:

```sh
pyamplicol generate 'g g > g g g' ./artifacts/gg_ggg \
  --model built-in-sm --color-accuracy full
make -C artifacts/gg_ggg/API/umami
make -C artifacts/gg_ggg/API/umami run
```

```text
{"provider":"p0","channel":0,"flavour":0,"matrix_element":0.1449634342885866,
 "helicity_label":24}
```

The driver prints the provider that served the event
([Providers](#providers-and-generated-metadata)), the channel and flavor
indices it evaluated, the matrix element and the sampled helicity.

The build takes its headers and link arguments from `rusticol-config` of the
active pyAmpliCol environment, so activate it first
([What the wheel provides](native-apis.md#what-the-wheel-provides)). The
results go to `artifacts/.pyamplicol-api-build/gg_ggg/umami/`, outside the
artifact. To choose the installation and the build directory:

```sh
make -C /absolute/artifact/API/umami \
  RUSTICOL_CONFIG=/absolute/venv/bin/rusticol-config \
  BUILD_DIR=/absolute/build/umami
/absolute/build/umami/umami_driver /absolute/artifact 0 0
```

The two optional arguments of the driver are the zero-based channel and
flavor indices. The build produces `libumami.so` and `umami_driver`, on Linux
and on macOS alike (the suffix stays `.so`). The native runtime is linked into
the library with its symbols hidden, and so are GMP, MPFR and MPC; the driver
links only the library. The library and its driver can therefore move to
another machine, together with the artifact.

## Link your executable

Include the generated `umami.h` and link the library; `umami_driver.c` beside
it is a complete example. With paths that need no shell quoting:

```sh
# Linux: the executable beside libumami.so
cc -I/absolute/artifact/API/umami my_driver.c \
  -L/absolute/build/umami -lumami -Wl,-rpath,'$ORIGIN' \
  -o /absolute/build/umami/my_driver

# macOS: the file name stays libumami.so
cc -I/absolute/artifact/API/umami my_driver.c \
  /absolute/build/umami/libumami.so -Wl,-rpath,@loader_path \
  -o /absolute/build/umami/my_driver
```

Keep the executable and the library together, and keep the whole artifact. Your
executable needs no second copy of the native runtime, and `rusticol-config`
is needed only to build the library. Distribute the generated
`UMAMI_LICENSE` notice with the library: the UMAMI header keeps its own
license, independently of the 0BSD license of the adapter.

## Initialization, inputs and normalization

`umami_initialize` takes, in place of UMAMI's parameter-card path, the
absolute path of the artifact directory:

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

Each handle starts from the model's saved defaults and has its own state: use
one handle per thread. The library refuses an artifact other than the one its
tables were generated from, or one written by another pyAmpliCol build. Metadata (`umami_get_meta`) is available before
initialization, since it is compiled into the library.

Momenta are $$(E, p_x, p_y, p_z)$$ in GeV, in UMAMI's column-major layout:

```text
momenta[event + stride * (particle + particle_count * component)]
```

`umami_matrix_element(handle, count, stride, offset, ...)` evaluates `count`
events starting at `offset` in arrays of `stride` events, with
`offset + count <= stride`. Scalar inputs and outputs use the same event
index, and nothing outside that slice is written.
Inputs must be finite and indices valid; check every returned `UmamiStatus`.
The generated driver evaluates one event like this:

```c
UmamiInputKey input_keys[] = {UMAMI_IN_MOMENTA, UMAMI_IN_CHANNEL_INDEX,
                              UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_RANDOM_HELICITY};
void const *inputs[] = {momenta, &channel, &flavour, &random};
UmamiOutputKey output_keys[] = {UMAMI_OUT_MATRIX_ELEMENT,
                                UMAMI_OUT_HELICITY_INDEX};
void *outputs[] = {&value, &helicity};
/* count 1, stride 1, offset 0; 4 inputs, 2 outputs */
check(umami_matrix_element(handle, 1, 1, 0, 4, input_keys, inputs, 2, output_keys,
                           outputs), "evaluate");
```

The inputs the library accepts:

| Input | Meaning |
|---|---|
| `UMAMI_IN_MOMENTA` | required; the particles in the order of the metadata |
| `UMAMI_IN_CHANNEL_INDEX` | zero-based index into `channels`; default 0 |
| `UMAMI_IN_FLAVOR_INDEX` | zero-based index into that channel's `processes`; default 0 |
| `UMAMI_IN_ALPHA_S` | the strong coupling per event, only where the model declares it ([Parameters](#parameters)) |
| `UMAMI_IN_RANDOM_HELICITY` | a number in $$[0, 1)$$ that picks the returned helicity index with probability proportional to its contribution |
| `UMAMI_IN_HELICITY_INDEX` | evaluate only this helicity, an index into the metadata `helicities` |

The matrix element sums the helicities the artifact contains, or gives the
one `UMAMI_IN_HELICITY_INDEX` selects. An artifact generated for selected
helicities is therefore not an unpolarized provider: read
`runtime_processes[].coverage` and `helicity_ids` in the metadata. The value
already contains the average over initial-state spins and colors and the
symmetry factor of identical final-state particles; do not apply them again.

At leading color (LC) each channel is one additive color contribution. At
next-to-leading color (NLC) and full color the color is contracted: a channel
returns the full result, and there is no color flow to sample or to write
into an LHE file. The integration factors of the metadata are not
included in `UMAMI_OUT_MATRIX_ELEMENT`: the integrator applies them once.

Besides the matrix element, the library outputs the helicity index (an index
into the metadata `helicities`, sampled by the contribution of each helicity)
and, at LC only, the color index. `umami_supported_inputs`,
`umami_required_inputs` and `umami_supported_outputs` say what is available;
query them instead of assuming.

### Parameters

`umami_set_parameter` and `umami_get_parameter` take the model's parameter
names. An update goes through the same checks as in the other interfaces and
recomputes the dependent parameters; a fixed or invalid value is refused. A
strong coupling given per event (`UMAMI_IN_ALPHA_S`) applies to that call only.

The library accepts `UMAMI_IN_ALPHA_S` only when the model declares the
strong coupling: an explicit mapping, or the standard UFO external parameter
of block `SMINPUTS`, entry 3. It is never guessed from particle names or
coupling powers. The built-in models have no such declaration, so their
libraries refuse the input with `UMAMI_ERROR_UNSUPPORTED_INPUT` and use the
saved couplings; a suitable UFO model provides a running coupling. On the
built-in models, change the fixed coupling with
`umami_set_parameter("normalization.alpha_s_me_check", ...)`, their name for
$$\alpha_s$$, which rescales each coupling order and refuses a value outside
its range ([Models](models.md#limits)).

`UMAMI_META_MASSES` holds the saved default masses of the external particles,
the same for every handle. If you change a mass parameter, change your
kinematics with it and check the grouping assumptions below; regenerating at
the masses you want is simpler.

## Providers and generated metadata

The metadata of a library is fixed, so one library cannot serve processes of
different particle counts or mass patterns. Processes that fit together share
one provider; otherwise the build produces `libumami_p0.so`,
`libumami_p1.so`, ... with drivers `umami_driver_p0`, ..., and the
`metadata.json` beside them becomes an index of `providers/p0/metadata.json`,
... Pick a library and its metadata; do not add providers without checking
which processes each covers. To run one:

```sh
make -C /absolute/artifact/API/umami run PROVIDER=p0
```

The metadata of a provider holds:

| Field | Content |
|---|---|
| `provider` | the particle count, incoming count, masses, color accuracy and strong-coupling parameter, if any |
| `channels[].processes` | the channel and flavor selectors, with physical PDG codes and the integration factors of their `matrix_elements`; each entry also gives its `runtime` (the representative evaluated) and its `members` (the physical contributions it covers, with their momentum permutations) |
| `channels[].phasespace_channels` | the colour-ordered phase-space channels of a channel, each a cyclic `phasespace_order` of the legs and the s-channel `resonances` (`pdg`, decay `legs`) it maps out. The first one is the channel's own, which samples it; the others only enter the weights. A selector lists its own and its partners' phase-space channels in `multichannels`, its own first; the partners differ in where its colour singlets attach to the colour lines (after the antiquark ends, in every order and distribution, as in AmpliCol), in the non-cyclic order of three or more lines, and in which compatible (nested or disjoint) set of colour-singlet resonances of the process they follow, with a non-resonant one always included. The candidates are every resonance whose mass and width are not zero in the model: drop those that cannot go on shell with the parameter-card values, without merging the channels that then agree. A contribution is exported once per partner, as a selector of that partner's channel with its final-state legs relabelled so that the channel is the canonical one of its pattern; the physical `members` are listed by the first copy only. Weight each copy by its own density over the densities of all its `multichannels`: the copies then add up to the contribution. |
| `channels[].colored_resonances` | the coloured resonances (`pdg`, decay `legs`, `color`) of its selectors, which the phase-space channels do not follow; reject the parameters if one of them can go on shell |
| `pdg_ids`, `color_orders`, `color_flows`, `helicities` | shared tables, indexed from 0; color flows are absent for contracted color |
| `grouping`, `runtime_processes` | the assumptions of the grouping and the coverage of each runtime process |

Incoming PDG codes keep their orientation for the parton densities. Aliases
name the same computation and are not extra contributions. The copies of a
contribution must be weighted as above, since their naive sum would count it
once per partner.

## Automatic symmetry grouping

The library always merges contributions that are proven equal, also when
they differ in final-state flavor; there is no setting. Using the merged
contributions assumes observables and cuts that are invariant under
permutations of identical final-state particles and blind to final-state
flavor. `grouping.assumptions` records this, and `grouping` gives the numbers
of physical and exported contributions.

Contributions are merged under permutations of identical final-state
particles, with their oriented color topology and their helicity coverage.
There is no reflection and no exchange of the incoming beams. With every LC
color flow, `g g > g g g` exports 4 representatives for its 24 physical color
contributions, each with integration factor 6. At full color it stays one
contribution, without an extra factor. This factor is separate from the
symmetry factor of identical particles, which the matrix element already
contains.

Equality is derived from the model's expressions and the generated
computation, never from default parameter values or particle names; unequal
masses are never merged.

A representative times its factor reproduces the integral of its group only
under the recorded assumptions; it is not the sum of the members at one
labeled phase-space point. For cuts that depend on labeled legs or on the
species, expand the `members` of the metadata (each with its momentum
mapping) and apply the cut to each physical contribution. The grouping
metadata does not change the build identity of the native evaluator.

### Flavor-blind members

With `--flavor-blind`, generation keeps one representative per flavor class
and lists the other processes as members in `process-groups.json`
([Process grouping](process-grouping.md)). The library exports every member,
without a `runtime_processes` row of its own: its selectors evaluate the
representative through the recorded momentum permutation, and its
`members[].runtime` names the representative. A member with the incoming PDG
codes of an existing selector becomes one more entry of that selector's
`matrix_elements`; otherwise it gets a selector of its own.

- The permutation may exchange the incoming legs, as between `u g > u g` and
  `g u > u g`. This relabels the member's momenta; the selector keeps the
  member's incoming PDG codes for the parton densities.
- A charge-conjugated member, such as `u~ g > u~ g`, uses the
  representative's color flows reversed, so its LHE color tags and helicity
  labels are its own.
- The equality of these matrix elements is your `--flavor-blind` assumption,
  not a proof: every provider exporting members records it in
  `grouping.assumptions`, and `process-groups.json` keeps any warning about a
  relabeling that is not a symmetry of the model.
- A member whose relabeling moves unequal masses, or maps a helicity
  selection onto another one, gets a separate provider that loads the
  representative.
- Processes that a numerical grouping found equal were generated, and keep
  their ordinary export.

## MadSpace

MadSpace loads the library through its UMAMI matrix-element loader, with the
`metadata.json` written beside it. MadSpace, MadNIS and parton-density sets
are not dependencies of pyAmpliCol: install them separately. MadSpace's flux
for two massless beams refuses massive incoming particles; the library itself
does not.

## Versioned virtual extension

One-loop artifacts are served by a pyAmpliCol extension of UMAMI, shipped in
the SDK (`include/pyamplicol_umami_virtual_v1.h` and
`umami/pyamplicol_umami_virtual_v1.c`; generated `API/umami` folders do not
include it). It keeps UMAMI's batch layout (count, stride, offset) and
returns, per event, every Born and virtual squared coupling order, the three
Laurent coefficients (the finite part, the single pole and the double pole)
and a status that you must read, as well as the helicity-resolved and the
color- and spin-correlated outputs the artifact stores. One call evaluates a
batch.

- A handle serves one process of the artifact, named as in
  [C, C++, Fortran and Rust](native-apis.md#evaluate-from-your-program);
  the standard channel and flavor inputs are not supported.
- Values follow the handle's pole selection and arithmetic (binary64,
  double-double or arbitrary precision), equal to the Python interface's in
  binary64. Refused reduction lanes are rescued while the lane rescue is on
  (the default). There is no rescue policy; it exists in Python only.
- `UMAMI_IN_HELICITY_INDEX` selects one helicity row per event. For a
  loop-induced process, `PYAMPLICOL_UMAMI_V1_IN_COLOR_RESOLUTION` with
  `"amplitude-basis"` returns per helicity row the amplitude-basis components,
  a basis-dependent split that sums to the row's value.
- Helicities and colors are never sampled, since virtual values are signed,
  and `UMAMI_OUT_MATRIX_ELEMENT` is not replaced by the finite part.

A program opens the process with `rusticol_virtual_open` of the one-loop SDK
([C, C++, Fortran and Rust](native-apis.md#one-loop-matrix-elements)), then
calls `pyamplicol_umami_virtual_v1_evaluate(handle, count, stride, offset,
...)` with its input and output keys, and reads the status output of every
event before its values; `pyamplicol_umami_virtual_v1_last_error_message`
explains a failed call. Its functions, keys and array layouts are described
in the
[UMAMI virtual extension reference](https://github.com/MadGraphTeam/pyamplicol/blob/main/rust/loop-reduction/sdk/umami/README.md).

## Limits

- No random color selection, diagram-resolved outputs or GPU execution; the
  strong coupling per event needs a model that declares it.
- Merged contributions hold only for permutation-invariant, flavor-blind cuts
  and observables; otherwise expand the members.

## See also

- [C, C++, Fortran and Rust](native-apis.md): the SDK and the other native
  interfaces.
- [Process grouping](process-grouping.md): flavor classes and their warnings.
- [Process artifacts and portability](artifacts-and-portability.md): moving
  artifacts between machines.
- The [UMAMI specification](https://docs.madgraph.org/latest/madspace/umami-api.html).
