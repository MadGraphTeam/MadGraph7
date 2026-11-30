---
title: "Artifacts and Portability"
nav_order: 3
parent: "Python API"
---
<!-- SPDX-License-Identifier: 0BSD -->
# Artifacts and Portability

pyAmpliCol separates model inputs, prepared model bundles, and generated
process artifacts. Understanding that boundary makes deployment predictable:
you can move the right object, know when native code is rebuilt, and avoid
mistaking an internal digest for publisher authentication.

## Three related but different objects

| Object | Typical suffix/path | Purpose |
| --- | --- | --- |
| Compiled model IR | `.pyAmplicol-model.json` | Architecture-independent normalized model, expressions, particles, parameters, and capabilities. |
| Prepared model bundle | `.pyamplicol-model` | Compiled model plus one prepared local-kernel backend for recurrence/eager/OTF generation. |
| Process artifact | directory containing `artifact.json` | Standalone selected processes, physics metadata, evaluators/schedules, model-parameter state, and optional API bundle. |

A raw JSON or UFO model can feed process-local **compiled** and one-loop
generation. The **recurrence** (what the default `auto` takes for an ordinary tree
request), **eager**, and **on-the-fly** modes require a compatible prepared model bundle; the installed `built-in-sm` and `built-in-sm-heft`
models are exceptions because wheels already ship their portable JIT O2 packs.

See [Models and Processes](models-and-processes.md) and [Generation Modes and Evaluators](generation-modes-and-evaluators.md) for producing each
object.

An optional **OTF cache file**, written by `runtime.save(path)`, is different
from all three: it retains completed current-construction work for the loaded
process. Keep the original process directory, load it normally, then call
`runtime.load_cache(path)`. The cache contains no evaluated currents or model
parameter values and cannot be loaded as a standalone process output. Its
compatibility follows the matching process output and cache format, rather
than providing a separate portability guarantee. See the
[small save/restore example](runtime-and-selectors.md#saving-an-otf-warm-cache).

## Process-artifact layout

A generated root resembles:

```text
artifacts/pp_zjj/
  artifact.json
  process-groups.json
  evaluators.pacbin
  model/
  processes/
    p_p_to_z_j_j_1/
    p_p_to_z_j_j_2/
    ...
  API/
    python/
    c/
    cpp/
    fortran/
    rust/
```

The exact payload set depends on execution mode, backend, color accuracy,
coverage, and whether the API bundle is enabled. Do not infer the contract from
filenames; `artifact.json` declares all runtime-bearing payloads and their
roles.

Inspect without loading executable evaluator state:

```console
pyamplicol inspect artifacts/pp_zjj
pyamplicol inspect artifacts/pp_zjj --json
```

The inventory reports process IDs and aliases, target, execution mode,
capabilities, selector coverage, physical and logical evaluator counts,
payload sizes, and dependency metadata.

## Artifact identity

`runtime.artifact_id` is the lowercase SHA-256 identity of runtime-bearing
payload records under the current schema-v3 identity contract. It deliberately
excludes provenance that cannot change runtime behavior, such as requested and
effective configuration records, validation momenta, timing, the
`process-groups.json` map of subprocesses with equal matrix elements, and
report-only metadata.

A one-loop artifact records the leading-colour selectors of its card
(`reference_color_order`, `max_color_sectors`, `selected_color_sector_ids`,
when the card sets one) with each process's runtime-bearing request: they
decide how a process served through a leg mapping numbers its colour flows,
so two artifacts that differ only in them differ in identity.

```python
from pyamplicol import Runtime

runtime = Runtime.load("artifacts/pp_zjj", process="d d~ > g z g")
print(runtime.artifact_id)
```

This content label answers “is this the same declared runtime payload?” It does
**not** answer “who published this artifact?”

## Artifacts and prepared models of earlier builds

Process artifacts and prepared-model bundles carry the format numbers of the
build that wrote them, the runtime physics version among them (2 in this
build). A reader compares them by equality and refuses anything else, older or
newer:

- **a process artifact**: the package version and the runtime engine version (1.0.3),
  and the numbers of the Python API, TOML, compiled model, process artifact, runtime
  physics and C ABI. The recorded source revision is not compared when an artifact is
  read (appending to an artifact compares it);
- **a prepared-model bundle**: the runtime physics version, the bundle schema, the
  eager-kernel ABI, the ABIs of its kernel pack, and the schema and compiler version
  of its compiled model. Its package version is named in the message and is not
  compared.

An artifact is refused wherever it is opened (`Runtime.load`, `inspect`, `evaluate`, `profile`, `check`, the native
APIs). A bundle is refused by `model inspect` and by generation in every
execution mode, before anything is written. The message names the writer, for
example:

```text
this artifact was written by pyAmpliCol 1.0.3 (source revision 0123abc…) with
runtime physics version 1 (this pyAmpliCol reads version 2); this pyAmpliCol
1.0.3 does not read it: regenerate the artifact with pyAmpliCol 1.0.3

this prepared-model bundle was written by pyAmpliCol 1.0.3 (native build inputs
6aa6…) with runtime physics version none; this pyAmpliCol 1.0.3 does not read
it: regenerate the bundle with pyAmpliCol 1.0.3 (pyamplicol model compile)
```

The version string alone does not decide: earlier 1.0.3 development builds wrote
runtime physics version 1. In Python the refusal of an artifact is a
`CompatibilityError`; the C APIs return their runtime-error status with the
message in the last-error text.

Nothing is converted. What to do:

| You have | Do |
| --- | --- |
| A process artifact (tree, one-loop or loop-induced) of an earlier build | Generate it again. |
| A `.pyamplicol-model` bundle of an earlier build | `pyamplicol model compile SOURCE MODEL.pyamplicol-model` |
| The shipped `built-in-sm` or `built-in-sm-heft` | Nothing: the package ships both bundles for this build, for x86-64 and AArch64. |
| A saved compiled-model file (`.pyAmplicol-model.json`) of other code | Compile the model again: the file is refused with "regenerate the model". |
| Cached compiled models, counterterm lowerings or one-loop preparations | Nothing: they are rebuilt when needed. |

The three caches are keyed on the code that formed their entries: the package's
Python sources and the data they read, and the inputs of the native build. The
key contains no path, host or target, so a compiled model saved on Linux is read
on macOS; an entry formed by other code is a miss. The model cache's key also
holds the restriction card that is applied.

## Generation statistics

`artifact.json` records the wall time and the peak memory of the generation
that wrote the artifact (the last one, after an append) under
`extensions.generation.statistics`: `wall_seconds`, `phases` (the generation
phases in order, `{"phase", "seconds"}`), `unattributed_seconds` (the rest of
the wall time), `peak_rss_bytes` with `peak_rss_bound` and `peak_rss_method`,
`process_peak_rss_bytes`, `child_processes` and `child_peak_rss_bytes`, with
`schema_version` 1 (the [generate summary](command-line-interface.md#generate)
says what each one measures). They are report-only metadata outside the
runtime identity: recording them leaves `artifact_id` unchanged, and readers
that do not know them ignore them. `phase_timings_seconds` next to them keeps
the detailed timings known when the payloads were written (per-process
sub-steps included). `inspect` shows `-` for an artifact without them.

## Fast loading versus an explicit checksum audit

Normal loading validates the inexpensive authoritative boundary:

- the writer: its package version and every format number;
- JSON/schema and identity-contract shape;
- confined relative paths and references;
- process/runtime capability coherence;
- target and CPU compatibility;
- native runtime ABI.

It intentionally does not rehash every payload. Rehashing a multi-gigabyte
PACBIN file before every evaluation would duplicate work and can dominate
startup without changing the artifact.

When a full on-disk corruption audit is specifically wanted, request it once:

```python
from pyamplicol.artifacts import load_manifest, validate_payloads

manifest = load_manifest("artifacts/pp_zjj")
validate_payloads(manifest)
```

That explicit audit recomputes the manifest identity, sizes and SHA-256 hashes
of declared payloads, executable bits, symlink/path constraints, and target
compatibility.

Artifact writing always validates the structure and declared payload records
it creates. Optional post-build runtime validation is a different operation: it
reopens the completed artifact and compares optimized and resolved f64
evaluation. It is off by default because this second runtime pass does not
modify the artifact and can become disproportionately expensive for large
resolved axes. Enable it only when an immediate runtime smoke is valuable:

```console
pyamplicol generate --card run.toml --post-build-validation
```

The configured `generation.validation.samples` controls that optional reopened
runtime smoke. It is independent of high-precision numerical-current relation
certification performed during generation.

## Portability matrix

| Artifact/backend | Target metadata | Can move between supported x86-64 and arm64 hosts? |
| --- | --- | --- |
| Compiled all-JIT O1 or O2 process artifact | `portable-64le`, empty CPU-feature set | **Yes**, on supported 64-bit little-endian hosts. |
| Recurrence, eager or on-the-fly process artifact using a prepared JIT O2 pack | `portable-64le`, empty CPU-feature set | **Yes**, on supported 64-bit little-endian hosts. |
| Prepared JIT O2 model bundle | portable SymJIT storage-v4 | **Yes**, between supported x86-64 and arm64 hosts. |
| Compiled JIT O0 or O3 process artifact | concrete target, empty CPU-feature set | No; regenerate on the destination. |
| C++ or ASM process artifact | concrete target; CPU features when native specialization is enabled | No; requires exact compatible target/features. |
| C++ or ASM prepared bundle | target-native | No. |
| Compiled model IR (`.json`) | architecture-independent | Yes; it contains no executable prepared backend. |
| Virtual process artifact: one-loop (plan v4) or loop-induced (plan v5) | `portable-64le`, empty CPU-feature set | **Yes**: it holds no native code. The plan's kernels are exact term lists evaluated natively; the tree, Born, counterterm and parameter programs (`point_inputs = "native-v2"`) are stored as SymJIT storage-v4 IR, rebuilt for the receiving CPU at load and run in f64, and as saved Symbolica states, run in double-double and arbitrary precision. The tree and counterterm kernels' SymJIT applications are compiled at -O2, whatever `evaluator.jit.optimization_level` says, except one whose -O2 code fails the generation's plane check at a probe row: it is compiled at level 0 instead and kept if that passes (a SymJIT AVX/AVX-512 defect in complex products; the stored IR keeps its level, so both are portable). Until a fixed SymJIT is pinned that choice is made by the generating host's SIMD code: an artifact generated on a CPU whose code does not show the defect keeps its -O2 plane, which another CPU class could run with the defect. The parameter program (couplings, counterterm couplings and masses from the model parameters, run once per batch or scale) is always compiled at level 0, which has no optimisation pass and so does not depend on that defect on any CPU class. No load or call regenerates anything: the companion of the certified-scaleless families (`"uv"`/`"ir"`, Born-interfered processes only), the correlated and resolved columns and exact flavour members are stored too; a process whose programs cannot be stored natively is refused at generation. |

For a portable compiled all-JIT artifact, Rusticol verifies that every
executable leaf and nested selector path is O1 or O2 SymJIT. Eager,
recurrence and on-the-fly artifacts separately require a portable, exact-O2 prepared pack.
In every case, a target-specific capability prevents the portable marker.
Rusticol rebuilds executable code for the receiving CPU when the artifact is
loaded.

`portable-64le` is an executable portability claim, not a claim that benchmark
results transfer between hosts. Profiling measurements and campaign currents
remain host/profile-specific.

### CPU requirements of SymJIT kernels

pyAmpliCol compiles JIT kernels at load with SymJIT (2.28.5), and on x86-64 it
requires a CPU with **AVX and FMA3** for that (Intel Haswell, AMD Piledriver or
newer). SymJIT also generates AArch64 code, but pyAmpliCol has not tested the
relocation checks below on AArch64 (expected to hold, untested). On an older
x86-64 CPU (or a virtual machine whose CPU model masks AVX or FMA3) loading a
JIT kernel is refused with a `CompatibilityError` naming the missing feature.
Generate C++ evaluators on that host instead. Plan v4 virtual artifacts are not
refused: on such a CPU their f64 evaluation runs the saved Symbolica states
instead of the SymJIT applications (under pyAmpliCol's package key, without a
user licence; values may differ from an AVX host in the last bits).

### C library of the receiving host

Portable artifacts (the rows of the portability matrix that can move) hold no
native code, but the receiving host must load pyAmpliCol's native libraries,
so its glibc must define the symbol versions the installed libraries need. A
manylinux 2.28 wheel needs glibc 2.28; native libraries built from a checkout
with `tools/developer/build_loop_native.py` need the build host's glibc (2.38 with
the repository's toolchain). A glibc
that lacks a needed version is refused when the extension loads, with a
`NativePlatformError` naming the missing versions and the running glibc. See
[Native libraries and glibc](installation.md#native-libraries-and-glibc). The
target-native libraries of C++ and ASM artifacts are built on the producing
host and checked by the dynamic loader alone; regenerate such artifacts on the
destination.

### Bitwise reproducibility

With the same pyAmpliCol build, a relocated artifact gives bitwise-identical
binary64 results on hosts of the same SymJIT code-path class: x86-64 with AVX
and FMA3 (tested, on this class's hosts and under emulation). AArch64 hosts
are expected to form one class too, but that is untested. Across classes,
kernels may round differently in the
last bits (fused multiply-add), so compare with a tolerance there. This holds
for plan v4 virtual artifacts too: their f64 tree, Born and counterterm
programs are SymJIT applications.

### Checking portability

`tools/loop_artifact_portability.py` (source checkout) checks an artifact on
one host and records results to compare across hosts:

```console
python tools/loop_artifact_portability.py scan artifacts/gg_ggggg
python tools/loop_artifact_portability.py check artifacts/gg_ggggg --process gg5g --scratch /tmp/portability
python tools/loop_artifact_portability.py points --legs 7 --count 2 --out points.json
python tools/loop_artifact_portability.py evaluate artifacts/gg_ggggg --process gg5g --points points.json --out here.json
# copy the artifact, points.json and the script to the other host, run evaluate there, then:
python tools/loop_artifact_portability.py compare here.json there.json
```

`scan` looks for absolute paths, user and host names in every file and
PACBIN member and checks the target; `check` also evaluates the original and a
relocated copy in fresh interpreters with other working, home and temporary
directories, and reports any generation call made while loading. `evaluate`
and `check` take `--arithmetic double-double` or `--arithmetic arbitrary
--precision 32` for virtual processes.

For a tree artifact with its API bundle, `tree-capi` checks the C
distribution path: it compiles the artifact's own `API/c/check_standalone.c`
against the C API (`capi-build`, from a wheel's `rusticol-config` or a static
archive), runs it at the original and at a relocated copy, and compares every
resolved value bitwise with the bundle's Python example:

```console
python tools/loop_artifact_portability.py capi-build artifacts/pp_jjj --out build/check_standalone --rusticol-config .venv/bin/rusticol-config
python tools/loop_artifact_portability.py tree-capi artifacts/pp_jjj --client build/check_standalone --scratch /tmp/portability-c
```

By default it runs without `SYMBOLICA_LICENSE`, in two concurrent processes,
while a plain Symbolica process holds your restricted Symbolica thread (see
[Symbolica and Licensing](symbolica-and-licensing.md)): a run that touches
Symbolica then aborts at once. For those seconds any other unlicensed
Symbolica process of yours aborts too, so do not run it beside unlicensed
work (`--no-permit` turns the hold off). `sdk` and `check` take the same hold
with `--hold-permit`; `check --hold-permit` also runs `--instances` concurrent
Python evaluations of the relocated copy while the permit is held.

## Why some JIT artifacts are still target-specific

JIT O0/O3 may specialize code and metadata for the producing host. C++ and ASM
artifacts contain target-native libraries. Their manifest records a concrete
triple and required CPU features, and loading fails before executable state is
opened if the destination is incompatible.

For compiled mode, O1 and the default O2 are both portable choices. Prepared
eager/recurrence/on-the-fly packs use the exact-O2 portability contract. To maximize a
specific machine's process-local performance with explicit O3, plan to
generate and deploy on a matching target.

## PACBIN evaluator containers

JIT evaluator state is stored as indexed logical members in a single
`evaluators.pacbin` container. Inspection distinguishes:

- physical file count and on-disk size;
- indexed evaluator member count;
- logical unpacked evaluator size.

It does not extract one filesystem object per evaluator.

On Unix, runtime loading copies a PACBIN-backed artifact into anonymous memory,
removes write access from that mapping, and parses it there. Replacing,
truncating, or mutating the path afterward cannot change the running evaluator.
Plan for virtual memory and RAM or swap approximately equal to the loaded
PACBIN size for the handle's lifetime; no temporary filesystem space is
required.

A loaded one-loop (plan v4) virtual process keeps its `loop-runtime.pacbin`
open read-only for the runtime's lifetime (one file descriptor per loaded
process) and reads its plan and tree programs through that descriptor when an
evaluation first needs them, each read checked against the member's stored
SHA-256. Moving, renaming, deleting or replacing the artifact after
`Runtime.load` does not change any result (the descriptor keeps the loaded
file; regenerating an artifact publishes a new file). Rewriting the loaded
file in place is detected and refused (load the artifact again). Platforms
without positional reads read these members at load.

Target-native C++/ASM evaluator libraries use an analogous executable snapshot
root controlled by `PYAMPLICOL_NATIVE_SNAPSHOT_ROOT`. Its filesystem must
permit executable mappings.

## Prepared models and standalone process artifacts

A prepared bundle is a **generation input**, not a runtime dependency of the
resulting process artifact. Eager, recurrence, and OTF generation copy only the
needed kernels plus their compact tables, schedules, or process seed into the
process artifact. A machine that evaluates that artifact does not need the
original `.pyamplicol-model` bundle.

For example, in a workspace copied with `pyamplicol examples copy`:

```console
pyamplicol model compile models/json/sm/sm.json \
  models/ufo-sm-jit-o2.pyamplicol-model \
  --backend jit --jit-optimization-level 2

pyamplicol generate 'd d~ > z g g g' artifacts/ddbar_z3g \
  --model models/ufo-sm-jit-o2.pyamplicol-model \
  --execution-mode recurrence
```

The second artifact is self-contained for supported runtime APIs.

## Transactional writing and replacement

Generation writes artifacts transactionally. The output mode is explicit:

| Mode | Behavior |
| --- | --- |
| `error` | Refuse an existing output (default). |
| `append` | Extend only under the supported compatible multiprocess contract. |
| `replace` | Build a replacement and atomically install it. |

Use a separate output for materially different configuration during
experimentation. Avoid manually editing a sealed artifact: its declared size,
digest, and semantic links will no longer match.

The one supported in-place update is `pyamplicol group-processes`, which
rewrites `process-groups.json` (payload role `process-groups`) and its record
in `artifact.json` under the same lock that serializes generation. The artifact
ID does not change. An append keeps the stored groups and adds the new
subprocesses.

## Copying and archiving

Copy the **entire** artifact directory. Preserve ordinary file contents and
executable bits; do not copy only `artifact.json` and selected payloads.

```console
rsync -a artifacts/pp_zjj/ remote:/srv/processes/pp_zjj/
```

After transfer, either load it normally (fast schema/target boundary) or run
one explicit `validate_payloads()` audit when the transport channel warrants
it. Do not add a full checksum pass to every runtime invocation.

Process artifacts are trusted executable inputs. Direct SymJIT applications
are lowered to native code, and C++/ASM artifacts contain native libraries.
Generate them yourself or receive them through a channel you trust.

## Campaign artifacts are a separate state layer

A profiling campaign stores generated process artifacts, attempts, and current
pointers below its own visible `campaign_artifacts/` root. Move the entire
campaign directory to move that state. Do not transplant individual current
pointer files between campaigns. See [Profiling Campaigns](profiling-campaigns.md).

## Common compatibility failures

| Message or symptom | Meaning | Next step |
| --- | --- | --- |
| Target triple mismatch | Target-native artifact moved to a different architecture/OS. | Regenerate there or use a portable JIT artifact: compiled O1/O2, or recurrence/eager/on-the-fly with a prepared O2 pack. |
| Required CPU feature unavailable | Artifact was specialized beyond the destination CPU. | Regenerate with compatible settings. |
| "this artifact was written by pyAmpliCol ...", "this prepared-model bundle was written by pyAmpliCol ..." | Another build wrote it, with other format numbers or another package version. | Regenerate the artifact or the bundle with the installed pyAmpliCol; see [Artifacts and prepared models of earlier builds](#artifacts-and-prepared-models-of-earlier-builds). |
| `specialisation-guard: binding ...` or `counterterm-parameter-branch: ...` | A model parameter was changed that generation fixed in the artifact. | Keep the parameter at its generation value, or generate at the new one; see [Parameter changes an artifact refuses](runtime-and-selectors.md#parameter-changes-an-artifact-refuses). |
| Payload size/digest mismatch during explicit audit | Files changed or transfer was incomplete. | Restore from a trusted source or regenerate. |
| PACBIN load consumes substantial memory | Container is intentionally snapshotted into anonymous read-only memory. | Size deployment memory for the artifact or generate a smaller/specialized artifact. |

See [Troubleshooting](troubleshooting.md) for environment and API-driver failures.

## Related pages

- [Runtime and Selectors](runtime-and-selectors.md) — load, select, and evaluate a process.
- [Native APIs](native-apis.md) — consume the same artifact from five languages.
- [Models and Processes](models-and-processes.md) — compiled and prepared model inputs.
- [Release and Support](release-and-support.md) — validated wheel and source-distribution boundary.
- [Packaging contract](../development/PACKAGING_CONTRACT.md).
