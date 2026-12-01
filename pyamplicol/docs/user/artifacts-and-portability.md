---
title: Process artifacts and portability
parent: Guides
nav_order: 8
description: "What a generated process directory contains, how to identify and check it, and how to move, copy and archive it between machines."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Process artifacts and portability

An artifact (the generated process directory) is what `pyamplicol generate`
writes and what `Runtime.load`, `pyamplicol evaluate` and the C, C++,
Fortran and Rust interfaces read. It holds everything a process needs at run
time, so it can be copied to another machine and evaluated there without the
model it came from. This page says what an artifact contains, how to
identify and check it, and when it can move.

## Three related but different objects

| Object | File | What it is |
|---|---|---|
| Compiled model | `.pyAmplicol-model.json` | the normalized model: particles, parameters, couplings, expressions; independent of the machine |
| Prepared model | `.pyamplicol-model` | a compiled model plus prepared kernels for the recurrence, eager and on-the-fly execution modes |
| Process artifact | a directory with `artifact.json` | the generated processes, their evaluators, the model parameters and, optionally, the source code of the native interfaces |

A JSON or UFO model feeds compiled and one-loop generation directly. The
recurrence mode (what `auto` chooses for an ordinary tree-level request),
the eager mode and the on-the-fly mode need a prepared model; the built-in
`built-in-sm` and `built-in-sm-heft` come with theirs.
[Models](models.md) explains how to make each one.

An on-the-fly cache file, written by `runtime.save(path)`, is a fourth and
different thing: it keeps the preparation that a loaded on-the-fly process
has completed, and is read back with `runtime.load_cache(path)` into a
runtime of the same artifact. It is not an artifact and cannot be loaded on
its own ([Saving an OTF warm cache](generation-modes-and-evaluators.md#saving-an-otf-warm-cache)).

## Process-artifact layout

A tree-level artifact of the built-in model looks like this:

```text
artifacts/gg_ggg/
  artifact.json
  process-groups.json
  evaluators.pacbin
  config/
  model/
  processes/
    g_g_to_g_g_g/
  recurrence/
  API/
    c/  cpp/  fortran/  python/  rust/  umami/
```

The files present depend on the execution mode, the evaluator backend, the
color accuracy, and whether a tree-level artifact gets the source code of
the native interfaces in `API/` (`--emit-api-bundle`, on by default). A
one-loop artifact keeps its programs
in `processes/<process>/loop-runtime.pacbin` instead. Do not rely on file
names: `artifact.json` lists every file that matters at run time and its
role.

`pyamplicol inspect` summarizes an artifact without running any of its
evaluators. For the artifact above:

```sh
pyamplicol generate "g g > g g g" artifacts/gg_ggg --model built-in-sm
pyamplicol inspect artifacts/gg_ggg
pyamplicol inspect artifacts/gg_ggg --json
```

It lists the processes with their identifiers and aliases, the target, the
execution mode, the helicity and color coverage, the number and size of the
evaluators, the generation time and peak memory, and the dependencies.

## Artifact identity

`runtime.artifact_id` is a SHA-256 digest of everything in the artifact that
can change a result:

```python
from pyamplicol import Runtime

runtime = Runtime.load("artifacts/gg_ggg")
print(runtime.artifact_id)
# 64 hexadecimal digits, for example 89fcdffb1dd9dbad...
```

It leaves out what cannot change a result: the requested and effective
settings as records, validation points, timings, the map of process groups
in `process-groups.json`, and other report-only data. Two artifacts with the
same identity evaluate the same way. A one-loop artifact includes its
leading-color selection settings (`reference_color_order`,
`max_color_sectors`, `selected_color_sector_ids`) in its identity, because
they number the color flows of processes served through a leg mapping.

The identity answers "is this the same artifact?". It does not say who wrote
it.

## Generation statistics

`artifact.json` records the wall time and peak memory of the generation that
wrote the artifact (the last one, after an append), under
`extensions.generation.statistics`: the total `wall_seconds`, the time of
each generation phase in `phases`, the unattributed rest, and the peak
resident memory of the process and of its child processes. `generate` and
`inspect` print them as the rows `generation time` and `peak RAM`. They are
report-only: they do not enter the identity, and `inspect` shows `-` for an
artifact without them.

## Fast loading versus an explicit checksum audit

Loading an artifact checks what is cheap and decisive: which pyAmpliCol
build wrote it and every format number, the structure of its records,
relative paths that stay inside the artifact, consistent capabilities,
the target and CPU, and the native runtime interface. Loading does not hash
every file again: for an artifact of several gigabytes that would cost more
than starting the evaluation.

To audit the files on disk once, for example after a transfer you do not
trust, recompute their sizes and hashes:

```python
from pyamplicol.artifacts import load_manifest, validate_payloads

validate_payloads(load_manifest("artifacts/gg_ggg"))
```

It returns nothing when every file matches and raises `ArtifactError` naming
the first file that does not, such as
`artifact payload size mismatch: processes/g_g_to_g_g_g/validation-momenta.json`.
It also checks executable bits, links and the target.

Generation always checks the records it writes. A separate post-build check,
off by default, reopens the written artifact and compares its optimized and
resolved evaluation on `generation.validation.samples` points:

```sh
pyamplicol generate "g g > g g g" artifacts/gg_ggg_checked --model built-in-sm \
  --post-build-validation
```

It changes nothing in the artifact and can be expensive for artifacts with
many helicities and color flows; turn it on when an immediate smoke test is
worth that.

## Portability matrix

An artifact whose target is `portable-64le` (shown by `inspect`) moves
between 64-bit little-endian machines, x86-64 and AArch64; its kernels are
compiled for the receiving CPU when it is loaded. Other artifacts run only on
a machine like the one that generated them.

| Artifact or model | Target | Moves to another machine |
|---|---|---|
| Compiled mode, JIT at optimization level 1 or 2 (the default) | `portable-64le` | yes |
| Recurrence, eager or on-the-fly mode with a prepared model of JIT kernels at level 2 | `portable-64le` | yes |
| One-loop artifact (virtual correction or loop-induced) | `portable-64le` | yes: it holds no native code |
| Prepared model of JIT kernels at level 2 | portable | yes |
| Compiled model (`.pyAmplicol-model.json`) | none | yes |
| Compiled mode, JIT at level 0 or 3 | the generating machine | no: generate again on the destination |
| C++ or assembly evaluators, as artifact or prepared model | the generating machine and its CPU features | no |

To get the most out of one machine with JIT level 3 or native C++ code,
generate on a machine of the same kind as the one that evaluates.
`portable-64le` says that the code runs elsewhere; timings do not transfer
between machines.

A one-loop artifact stores all its programs, the counterterm and parameter
programs among them, and its correlated and resolved columns. Loading it or
evaluating it never generates anything; a process whose programs cannot be
stored is refused at generation.

### CPU requirements of SymJIT kernels

JIT kernels are compiled when the artifact is loaded, by SymJIT. On x86-64
this needs a CPU with AVX and FMA3 (Intel Haswell, AMD Piledriver or newer).
On an older CPU, or a virtual machine that hides these features, loading a
JIT kernel is refused with a `CompatibilityError` naming the missing
feature: generate C++ evaluators on that machine instead. One-loop artifacts
are not refused: on such a CPU their binary64 evaluation runs without SymJIT,
and values may differ in the last bits from those of an AVX machine. SymJIT
also generates AArch64 code; the checks of this page are expected to hold
there but have not been tested on AArch64.

### C library of the receiving host

The receiving machine must load pyAmpliCol's native libraries, so its glibc
must be at least as recent as the installed package requires; otherwise the
import fails with a `NativePlatformError` naming the missing versions
([Native libraries and glibc](installation.md#native-libraries-and-glibc)).
The native libraries of C++ and assembly artifacts are checked by the
system's dynamic loader alone.

### Bitwise reproducibility

With the same pyAmpliCol build, a moved artifact gives bitwise identical
binary64 results on machines of the same SymJIT class: x86-64 with AVX and
FMA3 is one class (tested), AArch64 is expected to be another (untested).
Between classes, kernels can round differently in the last bits because of
fused multiply-add: compare with a relative tolerance there. One-loop
artifacts behave the same way.

### Checking portability

A source checkout contains a tool that checks an artifact for portability.
`scan` looks for absolute paths, user and host names in every file and
checks the target; `check` also evaluates the artifact and a moved copy in
fresh interpreters with other working, home and temporary directories, and
reports any generation that loading started:

```sh
python tools/loop_artifact_portability.py scan artifacts/gg_ttx_loop
python tools/loop_artifact_portability.py check artifacts/gg_ttx_loop \
  --process g_g_to_t_tbar --scratch scratch
```

To compare two machines, record values on one, copy the artifact and the
points, record them on the other, and compare the two records bitwise:

```sh
python tools/loop_artifact_portability.py points --legs 5 --count 2 \
  --out points.json
python tools/loop_artifact_portability.py evaluate artifacts/gg_ggg \
  --process g_g_to_g_g_g --points points.json --out here.json
# on the other machine, the same evaluate command with --out there.json
python tools/loop_artifact_portability.py compare here.json there.json
```

`evaluate` and `check` take `--arithmetic double-double`, or
`--arithmetic arbitrary --precision 32`, for one-loop processes.
`python tools/loop_artifact_portability.py --help` lists the other
subcommands, among them a check of the C interface of a tree-level artifact.

## Artifacts and prepared models of earlier builds

An artifact or a prepared model records the format numbers of the
pyAmpliCol build that wrote it. A reader accepts only its own numbers and
refuses anything else, older or newer; nothing is converted. For an
artifact, the package version, the runtime version and the format numbers of
the Python interface, the run card, the compiled model, the artifact, the
runtime physics and the C interface are compared. For a prepared model, the
runtime physics version, its format, the kernel interfaces and its compiled
model are compared.

An artifact is refused wherever it is opened: `Runtime.load`, `inspect`,
`evaluate`, `profile`, `check` and the native interfaces. A prepared model is
refused by `pyamplicol model inspect` and by generation, before anything is
written. The message names the build that wrote it, and starts with
`this artifact was written by pyAmpliCol` or
`this prepared-model bundle was written by pyAmpliCol`. In Python the
refusal of an artifact is a `CompatibilityError`; the C interfaces return
their run-time error status with the message as the last error.

| You have | Do |
|---|---|
| A process artifact (tree level, one loop or loop-induced) of another build | Generate it again. |
| A refused prepared model (`.pyamplicol-model`) | `pyamplicol model compile SOURCE MODEL.pyamplicol-model` |
| The built-in `built-in-sm` or `built-in-sm-heft` | Nothing: the package ships both prepared models, for x86-64 and AArch64. |
| A compiled-model file (`.pyAmplicol-model.json`) of another build | Compile the model again; the file is refused with "regenerate the model". |
| Cached compiled models, counterterm lowerings or one-loop preparations | Nothing: they are rebuilt when needed. |

The caches are keyed on the code that formed their entries, and on the
restriction card for the model cache. The key holds no path, host or
target, so a compiled model cached on Linux is read on macOS; an entry
formed by other code is not used ([Models](models.md)).

## Prepared models and standalone process artifacts

A prepared model is an input of generation, not a dependency of the
artifact: generation copies the kernels, tables and schedules the processes
need into the artifact. A machine that evaluates the artifact does not need
the prepared model. In a workspace made by `pyamplicol examples copy`:

```sh
pyamplicol model compile models/json/sm/sm.json models/sm-jit-o2.pyamplicol-model \
  --backend jit --jit-optimization-level 2
pyamplicol generate 'd d~ > z g g' artifacts/dd_zgg \
  --model models/sm-jit-o2.pyamplicol-model --execution-mode recurrence
```

The artifact `artifacts/dd_zgg` loads and evaluates with the prepared model removed.

## Replacing and updating an artifact

Generation writes an artifact completely or not at all. What happens when
the output directory exists is set by `--mode` (`mode=` in Python):

| Mode | Behavior |
|---|---|
| `error` | refuse an existing output (the default) |
| `append` | add processes to a compatible artifact |
| `replace` | build the new artifact, then put it in place of the old one in one step (also `--force`) |

Do not edit an artifact by hand: its recorded sizes and digests no longer
match, and loading or the audit refuses it. The one supported change in
place is `pyamplicol group-processes`, which rewrites `process-groups.json`
and leaves the identity unchanged; an append keeps the stored groups and
adds the new subprocesses ([Process grouping](process-grouping.md)). Use a
separate output directory for a different configuration.

## Copying and archiving

Copy the entire artifact directory, with file contents and executable bits,
never only `artifact.json` and some of the files:

```sh
rsync -a artifacts/gg_ggg/ remote:/srv/processes/gg_ggg/
```

After the transfer, load it as usual, or run the audit above once if the
channel warrants it; there is no need to audit at every load.

Artifacts are trusted executable inputs: their JIT kernels become native code
when loaded, and C++ and assembly artifacts contain native libraries.
Generate them yourself or receive them through a channel you trust.

Plan the memory of an evaluation job for the artifact's size: a loaded
`evaluators.pacbin` is copied into read-only memory for the lifetime of the
runtime, so it needs RAM or swap of about its size, and later changes to the
file on disk cannot affect the running evaluator. A loaded one-loop process
keeps its `loop-runtime.pacbin` open and reads from it when needed, each read
checked against its stored digest. Moving, deleting or replacing the artifact
after `Runtime.load` changes no result; rewriting the loaded file in place is
detected and refused (load the artifact again). The native libraries of C++
and assembly evaluators are snapshotted below `PYAMPLICOL_NATIVE_SNAPSHOT_ROOT`,
whose file system must allow executable mappings.

A profiling campaign keeps its artifacts with the rest of its state; move the
whole campaign directory ([Profiling campaigns](profiling-campaigns.md)).

## Common compatibility failures

| Message or symptom | Meaning | What to do |
|---|---|---|
| Target triple mismatch | A target-specific artifact was moved to another architecture or system. | Generate it there, or generate a portable artifact (JIT level 1 or 2). |
| Required CPU feature unavailable | The artifact was specialized for a newer CPU, or the CPU lacks AVX and FMA3. | Generate with settings the destination supports, for example C++ evaluators. |
| `this artifact was written by pyAmpliCol ...` | Another build wrote it. | Generate it again with the installed pyAmpliCol ([earlier builds](#artifacts-and-prepared-models-of-earlier-builds)). |
| `specialisation-guard: binding ...`, `counterterm-parameter-branch: ...` | A model parameter was changed that generation fixed in the artifact. | Keep the parameter at its generation value, or generate at the new one ([Evaluating matrix elements](runtime-and-selectors.md)). |
| Size or digest mismatch in the audit | Files changed or the transfer was incomplete. | Copy again from a trusted source, or generate again. |
| Loading uses a lot of memory | The evaluator container is held in memory while the runtime lives. | Size the job's memory for the artifact, or generate a smaller, specialized artifact. |

## See also

- [Evaluating matrix elements](runtime-and-selectors.md): load an artifact
  and evaluate it.
- [C, C++, Fortran and Rust](native-apis.md): the same artifact from compiled
  languages.
- [Models](models.md): compiled models, prepared models and their caches.
- [Troubleshooting](troubleshooting.md): problems by symptom.
- [Packaging contract](../development/PACKAGING_CONTRACT.md): the contract
  behind artifacts and wheels, for contributors.
