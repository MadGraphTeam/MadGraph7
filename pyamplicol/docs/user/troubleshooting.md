---
title: "Troubleshooting"
nav_order: 4
parent: "Profiling and Benchmarking"
---
<!-- SPDX-License-Identifier: 0BSD -->
# Troubleshooting

This page starts with cheap, authoritative checks and then narrows common
generation, runtime, native-SDK, and profiling-campaign failures. Avoid broad
rebuilds until the failing boundary is known.

## First checks

Confirm which Python and installation are active:

```console
command -v python
command -v pyamplicol
python -c 'import pyamplicol; print(pyamplicol.__version__); print(pyamplicol.__file__)'
```

Inspect the installed environment and compiler tools:

```console
pyamplicol doctor
```

Run the packaged direct-runtime self-test:

```console
pyamplicol self-test
```

On a healthy 1.0.3 Linux x86-64 installation, the colored terminal tables report
checks equivalent to this compact transcription:

```text
python                       pass   3.11.15
model-assets                 pass   135 verified files
rusticol-python              pass   package 1.0.3, C ABI 1
native-sdk                   pass   x86_64-unknown-linux-gnu; ABI 1; librusticol_capi.a
physics-f64                  pass   d_dbar_to_z; shape (1, 12, 1); direct SymJIT
physics-virtual              pass   u u~ > e- e+ / Z [virt=QCD] = MadLoop (generated)
physics-virtual-prepared     pass   e- e+ > e- e+ [virt=QED] = MadLoop
physics-virtual-loop-induced pass   g g > h [sqrvirt=QCD] = MadLoop
```

The Python version, target, paths, and package version naturally vary. A failure
in one named check points to a much smaller subsystem than a full rebuild.

## `ModuleNotFoundError: No module named 'pyamplicol'`

The generated Python driver uses the interpreter that launches it. Activate
the installed environment or invoke that environment's Python explicitly:

```console
. /path/to/venv/bin/activate
python artifacts/pp_zjj/API/python/check_standalone.py \
  --process 'd d~ > g z g' --json
```

or:

```console
/path/to/venv/bin/python \
  artifacts/pp_zjj/API/python/check_standalone.py \
  --process 'd d~ > g z g' --json
```

In the canonical source workflow, a copied workspace below a checkout can find
the checkout's `.venv` created by `just dev-install`. A workspace elsewhere
must use an active or explicit environment.

## `rusticol-config: command not found`

C, C++, Fortran, and Rust consumers discover their SDK through the installed
environment:

```console
. /path/to/venv/bin/activate
rusticol-config --json
```

An explicit override is also supported:

```console
export RUSTICOL_CONFIG=/path/to/venv/bin/rusticol-config
make -C artifacts/pp_zjj/API/c run \
  ARGS='--process "d d~ > g z g" --json'
```

Do not manually guess include, archive, framework, or system-library paths.
If `rusticol.h`, `rusticol.hpp`, the Fortran module source, or
`RUSTICOL_RUST_SOURCE` is missing, first check:

```console
rusticol-config --include-dir
rusticol-config --library
rusticol-config --fortran-source
rusticol-config --rust-source
```

See [Native APIs](native-apis.md) for the complete environment contract.

## `installed candidate wheel is stale for this checkout`

Contributor imports bind the staged native extension to relevant checkout
sources. If Rust/native inputs or the source revision changed, refresh the
candidate once:

```console
just dev-install
```

Do not copy an extension from another worktree or disable this check. Published
wheels do not use the checkout-candidate gate.

## An example card cannot find its artifact

Copied evaluation and benchmark cards use paths relative to the copied
workspace. Generate their prerequisite first and run from that workspace:

```console
pyamplicol examples copy /tmp/pyamplicol-examples --force
cd /tmp/pyamplicol-examples

pyamplicol generate_pp_zjj_from_ufo_sm.toml
pyamplicol evaluate_total.toml
pyamplicol evaluate_resolved.toml
pyamplicol benchmark.toml
```

Generating `qq_z6g_compiled_jit_o3.toml` creates a different artifact and does
not satisfy `benchmark.toml`'s `artifacts/pp_zjj` prerequisite.

List the packaged names and their actions before running one:

```console
pyamplicol examples list
pyamplicol examples run --help
```

See [Examples Gallery](examples-gallery.md).

## “no model-supported tree-level amplitudes”, `NoTreeDiagramError`, `RequestFilterError`

A tree-level request keeps the processes that have a tree-level diagram at its
coupling orders. The primary `p p > Z j j`
expansion encounters `g g > Z g g`, which is loop-induced in the Standard
Model. It is reported and omitted while the supported tree-level channels are
retained:

```text
Skipped 1 concrete subprocess with no model-supported tree-level amplitudes:
p_p_to_z_j_j_8 (g g > Z g g)
```

That warning is expected for the inclusive example. A request none of whose
processes has a diagram is refused, in every execution mode alike:

- `NoTreeDiagramError` (key `no-tree-diagram`): no diagram at any coupling order.
  A loop-induced process is served as a one-loop request
  (`process.loop_coupling_orders` with `process.loop_induced`, or
  `[noborn=QCD]` in the expression); pyAmpliCol does not switch to a loop
  calculation by itself.
- `RequestFilterError` (key `request-filter`): the process has diagrams, but a
  setting of the request removes them all (`max_coupling_orders`,
  `max_quark_lines`, a coupling order's expansion order under the default
  policy). The message names the setting to relax.

## Recurrence, eager, or OTF says a prepared model is missing

Recurrence, eager, and OTF use prepared local kernels. A raw UFO directory,
serialized model JSON, or compiled model IR is not itself a prepared kernel
bundle.

Either compile a prepared bundle:

```console
pyamplicol model compile models/json/sm/sm.json \
  models/sm-jit-o2.pyamplicol-model \
  --backend jit --jit-optimization-level 2
```

and use it:

```console
pyamplicol generate 'd d~ > z g g' artifacts/builtin_ddbar_to_zgg \
  --model models/sm-jit-o2.pyamplicol-model \
  --execution-mode recurrence
```

or select process-local compiled mode explicitly for raw/compiled model input:

```console
pyamplicol generate --card run.toml --execution-mode compiled
```

The installed `built-in-sm` source automatically selects its packaged JIT O2
prepared bundle. There is no hidden recurrence-to-compiled fallback.

## A process expression does not resolve

Inspect the stored representatives:

```console
pyamplicol inspect artifacts/pp_zjj
```

The runtime permits a unique permutation within each side of `>`. `inspect`
takes the stored expression as printed or a stable ID; `--full-physics` (which
loads the runtime), `evaluate`, `profile` and the APIs take any order within each
side:

```console
pyamplicol inspect artifacts/pp_zjj --process 'd d~ > g z g' --full-physics
```

It does not move an incoming particle to the outgoing side. If several
representatives have the same incoming/outgoing multisets, inference is
ambiguous and the error lists their stable IDs. Select one of those IDs
explicitly.

## Wrong kinematic shape or ordering

Runtime arrays have shape `(point, external particle, [E, px, py, pz])`.
Standalone `--kinematics` files contain exactly one `[external][4]` point or a
singleton batch around it. Legs follow the expression passed in `--process`,
including inferred permutations.

Use `runtime.physics.external_particles` or:

```console
pyamplicol inspect artifacts/pp_zjj --process 'd d~ > g z g' --full-physics
```

to confirm public order. JSON booleans, non-finite values, multiple points, and
wrong ranks are rejected. Decimal strings are preserved by Python exact
evaluation, by the command line for one-loop and correlated evaluations, and by
the native one-loop SDKs (`evaluate_refined`, Rust `evaluate_decimal`); the native
tree APIs convert to f64.

## Color-flow selection is rejected

Physical color-flow selection is an LC capability. NLC and full color are
contracted and expose one output color slot per helicity, not a selectable LC
flow.

```python
print(runtime.physics.selector_capabilities)
print(runtime.physics.color_flow_ids)
```

Use only helicity selectors for NLC/full. See [Runtime and Selectors](runtime-and-selectors.md).

## Target or CPU-feature incompatibility

Inspect the target:

```console
pyamplicol inspect artifacts/my_process
rusticol-config --target
```

Compiled all-JIT O1/O2 process artifacts report `portable-64le` and can move
between supported x86-64 and arm64 little-endian hosts. Prepared eager and
recurrence artifacts use the exact-O2 portable pack contract. JIT O0/O3, C++,
and ASM artifacts are target-specific and may require particular CPU features.
Regenerate a target-specific artifact on the destination, or use a portable
JIT configuration. See [Artifacts and Portability](artifacts-and-portability.md).

## `ResourceExhaustedError`: memory maps exhausted in this process

```text
ResourceExhaustedError: memory maps exhausted in this process: it holds 65530
memory maps of its limit vm.max_map_count = 65530, so native code can no
longer be mapped. Start a new process ...
```

Code that is compiled at run time (SymJIT) needs executable memory mappings.
Loading artifacts does not accumulate them: pyAmpliCol compiles each distinct
kernel once per process, shares it between loads and frees compiled code when its
last owner is dropped. Generation does: the SymJIT inside the Symbolica Python
package does not release its code (about 24 mappings per compiled generation). A
process that generates very many artifacts can reach the operating system's limit
(`vm.max_map_count`, often 65,530; `sysctl vm.max_map_count`). From then on no
generation or load can succeed in that process: `generate` and `Runtime.load`
raise this error in place of the failure (chained as its cause), with
`resource == "memory maps"`, when the failure is an allocation failure and the
process holds its limit of maps; any other failure keeps its own error. Start a
new process, for example one per batch of artifacts, or raise the limit
(`sysctl -w vm.max_map_count=1048576`, as root). The same error with
`resource == "memory"` reports a native allocation failure (out of memory)
while maps remain.

## `NativePlatformError`: a native library needs a newer glibc

```text
NativePlatformError: Native library .../_rusticol.so needs the ELF version
GLIBC_2.38, which this process's glibc 2.36 does not define. ...
```

A native library needs a glibc symbol version that the running glibc does not
define: pyAmpliCol checks the versions `_rusticol.so` needs against the loaded
glibc before loading it (a C library that is not glibc is named as such), and
turns the dynamic loader's own missing-version refusal into the same error when
it loads `pyamplicol._rusticol` (a library it depends on included) and
Symbolica's extension at `import pyamplicol`. Other native code (numpy, the
target-native libraries of C++ or ASM artifacts) reports the loader's error
unchanged. The release native libraries built from a checkout with
`tools/developer/build_loop_native.py` need glibc 2.38 or newer; a manylinux
2.28 wheel needs glibc 2.28. Compare with `ldd --version`, then update glibc or
run on a system or container that defines the missing versions, or build the
native libraries from source on this host.

A C, C++ or Fortran client of `librusticol_loop_sdk.so` means the same floor
with the toolchain's or the loader's message: linking it with a toolchain on an
older glibc fails with
``librusticol_loop_sdk.so: undefined reference to `__isoc23_strtol@GLIBC_2.38'``,
and a client built on a newer glibc and run on an older one gets the dynamic
loader's ``version `GLIBC_2.38' not found``. See
[Native libraries and glibc](installation.md#native-libraries-and-glibc).

## Artifact loading or an explicit checksum audit fails

Treat a size/digest/path mismatch as a changed or incomplete artifact. Do not
edit `artifact.json` or payloads by hand. Restore the complete directory from a
trusted channel or regenerate it.

Normal runtime loading does not hash every payload. If you intentionally ran
the explicit full audit, remember it may read very large PACBIN files once:

```python
from pyamplicol.artifacts import load_manifest, validate_payloads

manifest = load_manifest("artifacts/my_process")
validate_payloads(manifest)
```

Do not put this full rehash in every evaluation loop.

## An artifact from an earlier build is refused

```text
this artifact was written by pyAmpliCol 1.0.3 (source revision 0123abc...) with
runtime physics version 1 (this pyAmpliCol reads version 2); this pyAmpliCol
1.0.3 does not read it: regenerate the artifact with pyAmpliCol 1.0.3
```

Regenerate the artifact with the installed pyAmpliCol: nothing is converted.
This covers tree, one-loop and loop-induced artifacts of every earlier version
and of earlier development builds that also called themselves 1.0.3. Every reader
(Python, C, C++, Fortran, Rust, UMAMI) refuses them alike, and an earlier build
refuses the artifacts of this one.

The same holds for models:

- a prepared `.pyamplicol-model` bundle of an earlier build is refused at load and
  by generation ("this prepared-model bundle was written by pyAmpliCol ..."): run
  `pyamplicol model compile SOURCE MODEL.pyamplicol-model` again;
- a saved compiled model (`.pyAmplicol-model.json`) of another build is refused
  with "regenerate the model": compile it again from its source;
- the model and loop-preparation caches rebuild their entries by themselves.

## `counterterm-parameter-branch`

```text
counterterm-parameter-branch: the counterterms of the model 'loop_sm' were lowered
with MC nonzero (the nonzero branch of a UFO cond or reglog), but the card in use
makes MC vanish (MC = 0): ...
```

A one-loop request holds the counterterms of a nonzero parameter (a quark mass,
most often) and the card, a run-time binding or a point's scale makes it zero.
Fix the parameter at generation, as the message says
(`[loop.preparation] fixed_parameters = { MC = "0" }`), or give it a nonzero
value ([Configuration](configuration.md#parameters-that-select-a-counterterms-form)).

## A complex-mass request is refused

| Key | What to do |
| --- | --- |
| `cms-five-flavour-massive-b` | use a massless b (`MB = "0"`), the strong correction alone, or the real on-shell scheme: the electroweak counterterms of `loop_qcd_qed_sm` and `loop_qcd_qed_sm_Gmu` are not valid with a massive b in this scheme ([details](electroweak-and-madloop.md)) |
| `cms-external-width` | `[loop] external_widths = "zero"`: external particles are stable |
| `cms-internal-mass` | fix that particle's width to zero (`WW = "0"` on `loop_sm`), or use a model whose mass is an input |
| `cms-yukawa-input` | fix the mass instead of the Yukawa input |
| `cms-revived-coupling` | `simplify = false`, or another restriction card |
| `cms-model-helper` | the real on-shell scheme with zero widths |

## A one-loop value is inaccurate although its status is `success`

Without stability checks an evaluation makes no statement about its accuracy. Binary64
loses digits in strongly forward or backward scattering (below about |t|/s = 1e-5) and
in frames boosted by 200 or more relative to the centre of mass. Ask for the
checks (`evaluation.stability_checks`, `--stability-rotations 1
--stability-reduction-direction --stability-rescaled`), evaluate events in their
centre-of-mass frame, and use `arithmetic = "double-double"` for a flagged point
([Configuration](configuration.md#accuracy-of-a-binary64-evaluation)).

## A notice that a `[QCD]` request is not the complete correction

It is a statement, not an error: the value is that of MadLoop's `[virt=QCD]`
selection. The notice names the request of the complete order-alpha_s correction
([Configuration](configuration.md#what-a-qcd-request-contains)).

## The eager mode refuses a request

The eager mode is being deprecated. What it does not serve (some colour-singlet
exchanges of effective models, fixed colour selections beyond the leading
sectors, results split by coupling order) is a typed error: use
`--execution-mode recurrence`, `compiled` or `on-the-fly`.

## Python-API results differ slightly between processes

One-loop evaluations of a stored artifact do not depend on what the process
did before: in every carrier and on both reduction backends, an evaluation
after an in-process generation or a Symbolica state import equals the same
evaluation in a fresh process bit for bit.

Other Python-API results computed through Symbolica can depend on what else
was generated earlier in the same Python process: normally about 1e-30
relative, but amplified at nearly degenerate 2 -> 2 kinematics (near forward
or at a threshold). Generate each artifact in a fresh process (for example
one `pyamplicol generate` per artifact) where that matters. Binary64 evaluations
of a stored artifact through the native SDKs do not use Symbolica, with the
exceptions listed in
[Symbolica and Licensing](symbolica-and-licensing.md#concurrent-processes-without-a-license).

## Generation appears to repeat expensive validation

Generation-time validation remains enabled and checks construction as it is
built. The separate **post-build** runtime reopen is off by default because it
does not change the completed artifact and can be expensive for large resolved
axes.

Check the resolved card:

```console
pyamplicol config resolve run.toml
```

`generation.validation.post_build_validation` should be `false` unless you
explicitly requested `--post-build-validation`. The sample count alone does not
enable the reopened pass.

## Symbolica license or restricted-mode messages

Run:

```console
pyamplicol doctor
```

Importing pyAmpliCol registers its own Symbolica package key, so model
compilation, generation and evaluation need no personal license. If the key is
expired or rejected, a personal license is used; without one, eligible users may
continue under Symbolica's current restricted terms, and pyAmpliCol clamps
generation to one worker and one Symbolica core.

Direct f64 evaluation performs no Symbolica operation, and neither do the native
tree APIs, which are f64-only. Python precision other than 16, Python
`evaluate_correlated` on a tree artifact, and one-loop double-double or
arbitrary-precision evaluations (Python and native) load retained Symbolica state
under the package key; a few one-loop f64 evaluations use Symbolica too. See
[Symbolica and Licensing](symbolica-and-licensing.md).

## A profiling campaign seems to have lost earlier results

Running without `--continue-across-revisions` does **not** delete old attempts.
It limits active planning to the current source cohort. To extend a campaign
across source changes:

```console
./steer_performance_campaign.py run \
  --continue-across-revisions \
  ...ordinary selectors...
```

Compatible historical currents can then remain while new work uses the active
revision. Numerical authorities required by new current-revision work are
replanned safely.

The command that resets state is:

```console
pyamplicol profiling-campaign copy DEST --force
```

It resets only managed state below that destination, and refuses while a
campaign is active. See [Profiling Campaigns](profiling-campaigns.md).

## The campaign reads the wrong directory after a rename

All state is local to `DEST/campaign_artifacts/`. If a directory was renamed
while the shell remained inside the old inode, the prompt may show a logical
name that no longer matches the physical directory.

```console
pwd
pwd -P
```

Start a new shell or `cd` through the campaign's current absolute path. Current
launchers reject a stale logical/physical mismatch before opening state.

Move the whole campaign directory; do not copy individual currents or
coordination files.

## A campaign reports `unverified`

`unverified` is intentional for a compiled/eager timing measured without an
independent successful recurrence or original-AmpliCol authority. It is not an
OK current, is excluded from best-mode ratios/summaries, and is automatically
retryable after authority becomes available.

By default, ordinary selection adds the available authority closure. If you
used `--no-dependencies-added`, rerun without it, or explicitly select the
authority and candidate. Replay exact IDs from:

```console
./steer_performance_campaign.py run \
  --cell-id-file campaign_summary_ids/unverified.txt
```

## A campaign is slow to render its PDF

`refresh-pdf` scans compact current records and displays a colored progress
bar. It does not need to hash or load every retained heavy attempt.

```console
./steer_performance_campaign.py refresh-pdf
```

Use `--quiet` only when progress and LaTeX output should be suppressed. If the
scan is unexpectedly dominated by old payloads, confirm you are using the
current copied controller and that state is below `campaign_artifacts/`, not a
legacy campaign layout.

## Memory use while loading a large JIT artifact

PACBIN-backed runtimes snapshot the container into anonymous read-only memory.
The handle therefore needs RAM or swap comparable to the PACBIN size for its
lifetime. This protects a running evaluator from later path replacement or
truncation.

If that footprint is unsuitable, generate a smaller process set or a more
specialized artifact. Do not assume the container will be lazily read from a
mutable file.

## Reporting a reproducible issue

Include only the smallest evidence that identifies the failing boundary:

```console
python -c 'import pyamplicol; print(pyamplicol.__version__)'
pyamplicol doctor --json
pyamplicol inspect PATH_TO_ARTIFACT --json
```

Also include:

- the exact command and run card;
- host OS/architecture and Python version;
- execution mode, backend, color accuracy, and target;
- the complete error, not only its final status code;
- for a campaign, the canonical cell ID and compact worker log/result path;
- whether the artifact is reproducible from a public example.

Do **not** upload proprietary UFO code, license keys, or an untrusted native
artifact publicly. Open issues through [Release and Support](release-and-support.md).
