---
title: C, C++, Fortran and Rust
parent: Interfaces
nav_order: 3
description: "Evaluate a generated artifact from C11, C++17, Fortran 2008 and Rust 2021 programs, tree level and one loop, without Python at run time."
---
<!-- SPDX-License-Identifier: 0BSD -->
# C, C++, Fortran and Rust

Every binary wheel of pyAmpliCol contains a native SDK: headers, a Fortran
module source, a Rust source file and a static library. With it, a program in
C11, C++17, Fortran 2008 or Rust 2021 loads an artifact (the generated process
directory) and evaluates it through the same native core as Python, with the
same values and without a Python interpreter. To load a process into
MadSpace or another program as a shared library, use
[UMAMI and MadSpace](umami-api.md).

## The calls at a glance

| Task | C | C++, Fortran (Rust: with `_f64`) |
|---|---|---|
| load a process | `rusticol_runtime_load` | `Runtime`, `load` (Rust `Runtime::load`) |
| total | `rusticol_runtime_evaluate_f64` | `evaluate` |
| per helicity and color | `rusticol_runtime_evaluate_resolved_f64` | `evaluate_resolved` |
| selected helicities, color flows | `rusticol_runtime_evaluate_selected_f64` | `evaluate_selected` |
| split by coupling order | `rusticol_runtime_evaluate_orders_f64` | `evaluate_orders` |
| correlations | `rusticol_runtime_evaluate_correlated_many_f64` | `evaluate_correlated_many` |
| one loop | `rusticol_virtual_open`, `rusticol_virtual_evaluate` | `rusticol_virtual.hpp`, `.f90` (Rust `virtual_amplitudes`) |

## What you need

- pyAmpliCol from a binary wheel ([Installation](installation.md)), its
  environment active when you build.
- The compiler of your language; for Rust, the release the wheel was built
  with ([Rust 2021](#rust-2021)).
- An artifact. The examples use the quick-start process `p p > Z j j`
  ([Quick start: tree level](quick-start.md)), generated in a copy of the
  shipped examples:

```sh
pyamplicol examples copy examples
cd examples
pyamplicol generate_pp_zjj_from_ufo_sm.toml
```

This writes `artifacts/pp_zjj`; its subprocess `p_p_to_z_j_j_3` is
`d d~ > Z g g`.

## What the wheel provides

The SDK is installed inside the package:

```text
pyamplicol/_sdk/
  include/  rusticol.h  rusticol.hpp                  (tree level)
            rusticol_virtual.h  rusticol_virtual.hpp  (one loop)
            umami.h  pyamplicol_umami_virtual_v1.h
  fortran/  rusticol.f90  rusticol_virtual.f90
  rust/     rusticol.rs
  umami/    pyamplicol_umami_virtual_v1.c  UMAMI_LICENSE
  lib/      librusticol_capi.a.xz
```

GMP, MPFR and MPC are linked into the library statically: your program does
not depend on the installation at run time. Ask `rusticol-config` (also
`python -m rusticol_config`) for paths and flags:

| Option | Prints |
|---|---|
| `--cflags`, `--libs` | the compiler flags; the library, system libraries and linker flags |
| `--fortran-source`, `--rust-source` | the path of `rusticol.f90` or `rusticol.rs` |
| `--rustflags`, `--cargo-rustflags` | the link arguments for `rustc`; the same for `CARGO_ENCODED_RUSTFLAGS` |
| `--include-dir`, `--library`, `--json` | the two paths alone; everything as typed JSON |
| `--abi-version`, `--version`, `--target` | the C interface version (`1`), pyAmpliCol's version, the target |
| `--prune-other-versions` | removes the unpacked libraries of other pyAmpliCol versions |

`--cflags`, `--libs` and `--rustflags` print shell-quoted arguments; the
last two drop unreferenced code in the whole link (`-Wl,--gc-sections`, on
macOS `-Wl,-dead_strip`): append `-Wl,--no-gc-sections` if your objects need
it.
`rusticol-config` only reads files and never starts pyAmpliCol or Symbolica.
If it is not on your `PATH`, activate the environment or set
`RUSTICOL_CONFIG` to its absolute path, which the generated Makefiles read.

### The SDK archive cache

The library ships compressed. The first query that names it (`--libs`,
`--library`, `--rustflags`, `--json`) unpacks it, in a second or two, to a few
hundred MB below `sdk/` of the per-user cache (`$PYAMPLICOL_CACHE_DIR`, else
`~/.cache/pyamplicol` on Linux, `~/Library/Caches/pyamplicol` on macOS); later
queries reuse it, and parallel builds are safe.

## Build your program

All four offer the same calls. The shipped programs in
[`examples/native`](https://github.com/MadGraphTeam/pyamplicol/tree/main/examples/native)
build with `make -C native` from the examples directory.

### C11

`rusticol.h` is the C interface: an opaque runtime handle, integer status
codes (`RUSTICOL_STATUS_OK` is 0) and the text of the last error from
`rusticol_last_error_message`. `eval` turns the quoted output of
`rusticol-config` into arguments, also for paths with spaces:

```sh
eval "set -- $(rusticol-config --cflags) $(rusticol-config --libs)"
cc -std=c11 my_runtime.c "$@" -o my_runtime
```

### C++17

`rusticol.hpp` is a header-only wrapper of the C interface: the destructor
closes the handle, and errors are thrown. From `examples/native/runtime.cpp`,
abridged:

```cpp
#include <rusticol.hpp>

rusticol::Runtime runtime(argv[1], argv[2]);   // artifact, process
runtime.set_model_parameter("aS", 0.117);
// The external-SM d d~ > Z g g subprocess p_p_to_z_j_j_3,
// flattened as [point][particle][E,px,py,pz].
const std::vector<double> momenta{
    500.0, 0.0, 0.0, 500.0,
    // ... four more particles
};
constexpr std::size_t point_count = 1;
const auto totals = runtime.evaluate(momenta, point_count);
const auto resolved = runtime.evaluate_resolved(momenta, point_count);
const auto checked_totals = resolved.total();
```

Compile as in C, with `c++ -std=c++17`. The shipped program, run on the
quick-start artifact with its parameter card:

```sh
make -C native
native/runtime_cpp artifacts/pp_zjj p_p_to_z_j_j_3 data/model_parameters.json
```

```text
process=p_p_to_z_j_j_3
color_accuracy=lc
total=0.018661336104900478
```

### Fortran 2008

The module ships as source, so it fits any Fortran compiler; compile it with
your program:

```sh
RUSTICOL_FORTRAN="$(rusticol-config --fortran-source)"
eval "set -- $(rusticol-config --libs)"
gfortran -std=f2008 "$RUSTICOL_FORTRAN" my_runtime.f90 "$@" -o my_runtime
```

`type(rusticol_runtime)` has `load`, `evaluate`, `evaluate_resolved`, `close`
and the other calls of this page as type-bound procedures. An error stops the
program unless you pass the optional argument `ierr=status`.
`examples/native/runtime.f90` prints the same total.

### Rust 2021

`rusticol.rs` is a safe wrapper without dependencies: no crate and no Cargo
are needed. Include it in a module and compile with `rustc`:

```rust
#[allow(dead_code)]
mod rusticol {
    include!(env!("RUSTICOL_RUST_SOURCE"));
}
```

```sh
RUSTICOL_RUST_SOURCE="$(rusticol-config --rust-source)"
eval "set -- $(rusticol-config --rustflags)"
RUSTICOL_RUST_SOURCE="$RUSTICOL_RUST_SOURCE" \
  rustc --edition=2021 my_runtime.rs -o my_runtime "$@"
```

The runtime frees its handle when dropped.

Compile Rust programs with the Rust release the wheel was built with (the
`channel` of the repository's `rust-toolchain.toml`). With another release the
link can fail with `multiple definition of rust_eh_personality`.
{: .warning }

## Evaluate from your program

Momenta are binary64, flattened as `[point][particle][E, px, py, pz]`, with
the particles in the order of the process you loaded. The value is the one
Python returns, with the same averages and symmetry factors
([Evaluating matrix elements](runtime-and-selectors.md)).

A process is named by its stable ID (`p_p_to_z_j_j_3`), an alias, or an expression with the
particles of each side in any order. The momenta, and the legs inside helicity
and color-flow IDs, then follow the order you wrote; per-point selector
indices and the order of resolved components stay those of the stored
process. An ambiguous expression fails with the candidate IDs.

Processes that a flavor-blind generation listed in `process-groups.json`
without generating them are named the same way
([Process grouping](process-grouping.md)): the stored representative is
evaluated and multiplied by the member's exact factor. The metadata reports
`process_group_member_of`, `process_group_factor` and `charge_conjugated`. In
C, `rusticol_runtime_process_group_relation(runtime, &numerator,
&denominator, &conjugated)` returns the factor and the conjugation flag
(`1/1` and `0` for any other process).

A handle must not be called from several threads at once; separate handles
may be used from separate threads, in every language. Before evaluation,
`rusticol_runtime_set_kinematics_improvement_binary64(handle, 1)` moves each
tree-level point onto exact momentum conservation and the mass shells, with
the variant of `rusticol_runtime_set_kinematics_improvement`, as Python's
`kinematics_improvement_binary64=True`; it is off by default.

Resolved values are stored as `(point, helicity, color)`, in Fortran as the
array `(color, helicity, point)`.

### Selector support

Helicities and color flows are selected for the whole batch by their IDs, or
per point by zero-based indices into the metadata lists; one axis takes one
kind. At leading color (LC) both can be selected; at next-to-leading color
(NLC) and full color only helicities. Resolved evaluation takes batch
selections only. In C, one color flow, summed over helicities:

```c
const char *one_flow[] = {flow_id};
int status = rusticol_runtime_evaluate_selected_f64(
    handle, momenta, momentum_count, point_count,
    NULL, 0, one_flow, 1,
    NULL, 0, NULL, 0,
    values, point_count);
```

The arguments are the helicity IDs, the color-flow IDs, then the per-point
helicity and color-flow indices; `NULL, 0` leaves an axis unselected. C++
takes empty vectors (`evaluate_selected(momenta, point_count, {}, {flow_id})`),
Fortran omits the optional `helicity_ids=` or `color_ids=`, and Rust passes
`&Selectors::all().with_colors([flow_id])` to `evaluate_selected_f64`, with
`None` for the per-point indices.

### Squared coupling-order partials

Recurrence, compiled and on-the-fly artifacts (not eager ones) split a total
by squared coupling order: `rusticol_runtime_coupling_orders_json` names the
axes (its `squared` entries), `rusticol_runtime_squared_order_count` sizes the
output, and `rusticol_runtime_evaluate_orders_f64` fills `totals[point]` and
`partials[point][order]` (Fortran `partials(order, point)`).

### Graded tree output

An artifact generated with `strict-lc`, `strict-nlc`, or `--color-graded`
([Color](color.md)) has, in the resolved call, one color component per power
$$d$$ of $$N_c$$, in decreasing order (`color:nc-degree:d`): the term of
$$N_c^{d}$$ at $$N_c = 3$$. They sum to the total.

## Model parameters

`set_model_parameter`, `set_model_parameters` and `set_model_parameters_json`
change external parameters and all that depends on them; a handle starts from
the artifact's defaults.

### Refused parameters and points

An update is checked as a whole. A refused one changes nothing and carries
Python's text ([Evaluating matrix elements](runtime-and-selectors.md)): status
1 in C (`RUSTICOL_STATUS_INVALID_ARGUMENT`, `RUSTICOL_VIRTUAL_INVALID_ARGUMENT`),
an exception in C++, `ierr` in Fortran, `RusticolErrorKind::ModelParameter`
in Rust.

Momenta must be physical: every native entry point refuses a point with an
energy that is not finite and positive, before writing any output (a massless
quark fed a negated momentum would be the crossed state, not zero). The
higher-precision entry points read the sign of each decimal energy at its own
precision.

## Spin and color correlations

An artifact generated with correlations serves them natively in binary64,
with the names and conventions of [Spin and color correlations](correlations.md).
This script, run in the examples directory, generates the input of the
shipped programs: `d d~ > d d~ g` with the color correlation
`"cascade-interference"` of two three-step color connections, and spin
vectors on leg 5:

```python
from pyamplicol import (ColorConfig, ColorCorrelator, CorrelatorConfig, EmitGluon,
                        ModelSource, ProcessSet, RunConfig, generate)

alpha = (EmitGluon(2, -3), EmitGluon(-3, -1), EmitGluon(-3, -2))
beta = (EmitGluon(1, -1), EmitGluon(3, -2), EmitGluon(4, -3))
declarations = CorrelatorConfig(
    color_correlations=(ColorCorrelator("cascade-interference", alpha, beta),),
    spin_correlations=((5,),),
)
config = RunConfig(action="generate", color=ColorConfig(accuracy="full"))
generate(ProcessSet.from_expressions(("d d~ > d d~ g",), names=("dd_ddg",)),
         "artifacts/native_correlated", model=ModelSource.built_in_sm(),
         config=config, correlators=declarations, mode="replace")
```

```sh
make -C native correlated
native/correlated_c artifacts/native_correlated dd_ddg
```

```text
VALUE 0 0 0.0010235224886914667 -1.2274205761195692e-21
...
VALUE 2 1 0.00015259656632912472 2.4452519289882041e-21
```

`correlated_cpp`, `correlated_fortran` and `correlated_rust` print the same
values. Each line gives the request, the point, and the real and imaginary
parts.

### Catalog, grouped requests and result indices

| Language | Catalog | Grouped evaluation | One value |
|---|---|---|---|
| C | `rusticol_runtime_color_correlation_count`, `_id`, `_catalogue_json` | `rusticol_runtime_evaluate_correlated_many_f64` | real, imaginary part at `2*(request*point_count + point)` |
| C++ | `color_correlation_ids()`, `color_correlation_catalogue_json()` | `evaluate_correlated_many` | `result(request, point)` |
| Fortran | the same | `evaluate_correlated_many` | `values(point, request)` |
| Rust | the same | `evaluate_correlated_many_f64` | `result.get(request, point)` |

The catalog lists the names, `"born"` included, in generation order; its
JSON adds the connections. Indices are zero-based except in Fortran. A
request names a correlation and, optionally, spin vectors. From
`examples/native/correlated.cpp`:

<!-- {% raw %} -->
```cpp
const std::vector<rusticol::SpinCorrelationVector> spins{
    {5, {{{0., 0., 0., 1.}}}}}, physical{};
const std::vector<rusticol::CorrelatedRequest> requests{
    {"born", physical}, {"cascade-interference", physical},
    {"cascade-interference", spins},
};
const auto result = runtime.evaluate_correlated_many(momenta, 2, requests);
runtime.set_spin_correlation_vectors(spins);
const auto inherited =
    runtime.evaluate_correlated(momenta, 2, "cascade-interference");
runtime.set_spin_correlation_vectors();
```
<!-- {% endraw %} -->

A spin vector names a leg, one-based in the order of the process, with one
complex four-vector for all points or one per point (in C as interleaved
real and imaginary doubles); the set of legs must be a declared class. A
request without vectors inherits those of `set_spin_correlation_vectors` (C
`use_default_spin_vectors = 1`, C++ `std::nullopt`, Rust `None`, Fortran an
unallocated `spin_vectors`); an empty list asks for physical polarizations.
The setter never changes `evaluate`.

## On-the-fly warm-up and caches

An on-the-fly (OTF) artifact builds the recursion of the selected helicity and
color family at its first evaluation. To build it when you choose, call
`rusticol_runtime_warm_up_f64_with_cores` (C), `warm_up` (C++, Fortran) or
`warm_up_f64` (Rust) with one point and, optionally, helicity and color IDs.
The core count bounds the construction only (0, `None` or no `n_cores`: the
default). An optional callback reports progress and memory; returning zero
or `false` cancels. A handle keeps its last family only; to start cold, load
again.

Save the completed cache of an OTF handle and restore it into a handle of the
same artifact, also in a later run: the restored handle evaluates new points
without rebuilding. In C, after an evaluation,
`rusticol_runtime_save(runtime, "gg.otf-cache")`; in a later program, after
`rusticol_runtime_load` of the same artifact,
`rusticol_runtime_load_cache(runtime, "gg.otf-cache")`. C++, Fortran and Rust have the same steps with the methods `save` and
`load_cache` (Fortran: `call runtime%save("gg.otf-cache")`). The file is the
same in every language and in Python. It holds the retained family as
structure, not values; the restored handle keeps its own model parameters.
Use the same selections after restoring. Handles of other execution modes
refuse both calls. The Python side is in
[Execution modes and backends](generation-modes-and-evaluators.md#saving-an-otf-warm-cache).

## One-loop matrix elements

One-loop artifacts open through `rusticol_virtual.h` and its wrappers (the
last row of [the map](#the-calls-at-a-glance)). A process is named as for
trees; an exact member of a flavor-blind one-loop artifact is accepted too,
and `rusticol_virtual_capabilities_json` reports the stored process and the
leg permutation. The calls return Python's values
([One-loop matrix elements](one-loop.md)): per point and squared order, the
Born, the finite part and the two poles.

A handle evaluates a batch of points, each with its $$\mu_R^2$$. For the
point of [Python](python-api.md#evaluate-a-one-loop-process), in an artifact
generated with
`pyamplicol generate "g g > t t~ [QCD]" artifacts/loop_ggtt --model loop_sm --restriction no_widths`,
with the recommended stability checks, in C:

```c
double momenta[16] = {500, 0, 0, 500, 500, 0, 0, -500,
                      500, 281.47035367867784, 0, 375.2938049049038,
                      500, -281.47035367867784, 0, -375.2938049049038};
double mu_r2 = 1e6;
rusticol_virtual_batch_request request = {momenta, 16, 1, NULL, &mu_r2, 1, 0, NULL};
rusticol_virtual_handle *handle = NULL;
rusticol_virtual_result *result = NULL;
rusticol_virtual_result_shape_info info;
double values[3]; /* per point and squared order: finite, 1/eps, 1/eps^2 */
uint32_t status;
check(rusticol_virtual_open("artifacts/loop_ggtt", "g g > t t~", NULL, NULL, &handle),
      "open");
check(rusticol_virtual_set_stability_checks(handle, 1, NULL, 1, 1, 0), "checks");
check(rusticol_virtual_evaluate(handle, &request, &result), "evaluate");
check(rusticol_virtual_result_shape(result, &info), "shape");
check(rusticol_virtual_result_copy_virtual(result, values, info.virtual_values),
      "values");
check(rusticol_virtual_result_copy_statuses(result, &status, 1), "statuses");
size_t size = 0;
check(rusticol_virtual_result_diagnostics_json(result, NULL, 0, &size), "size");
char *diagnostics = malloc(size);
check(rusticol_virtual_result_diagnostics_json(result, diagnostics, size, &size),
      "diagnostics");
/* "stability": {"estimates": [{"relative": 4.3e-14, ...}]}: read each point's
   estimate with your JSON parser; for a point above your target: */
check(rusticol_virtual_set_arithmetic(handle, "double-double", 0), "arithmetic");
rusticol_virtual_result_free(result);
check(rusticol_virtual_evaluate(handle, &request, &result), "evaluate again");
rusticol_virtual_result_free(result);
free(diagnostics);
rusticol_virtual_free(handle);
```

`check` is your handler of a status other than `RUSTICOL_VIRTUAL_OK`, with
`rusticol_virtual_last_error_message()`. `values[0]` is Python's finite part,
`0.7171999700929`, and `status` is 4 (accuracy not established), as in Python
under checks alone. The checks are: default rotations, your own rotations as
JSON (`NULL`: none), the reduction-direction check, its rescaled variant, the
cross-backend check. Estimates come one per successful point
(`rusticol_virtual_result_copy_successful_ids`); evaluate only the flagged
points again, as Python's [rescue policy](one-loop-stability.md#rescue-policy)
does. `examples/native/loop_client.c` (`make -C native loop`) shows the other
calls.

A handle's settings are the keywords of the Python `Runtime`
([Run card](configuration.md#runtime-options)) and apply to its later calls:
`rusticol_virtual_set_reduction` (`"auto"`, `"ninjars"`, `"tirust"`),
`_set_reduction_target`, `_set_stability_checks`,
`_set_stability_floor_weight`, `_set_on_failure` (`"best-effort"`,
`"return"`, `"raise"`), `_set_lane_rescue`, `_set_reduction_unchecked`,
`_set_kinematics_improvement`, `_set_poles`, `_set_arithmetic` (`"double"`,
`"double-double"`, `"arbitrary"` with its digits) and `_set_threads`, with
Python's defaults. The C++, Fortran and Rust wrappers name them without the
prefix `rusticol_virtual_`. A refused setting or parameter update returns
`RUSTICOL_VIRTUAL_INVALID_ARGUMENT` and changes nothing. All settings can also
come at once as the text of an `[evaluation]` table:
`rusticol_virtual_set_options(handle, toml_text)`, or
`rusticol_virtual_open_with_options`, whose thread count also bounds the
loading; `rusticol_virtual_options_json` returns the settings in force. A
tree runtime reads the same text (`rusticol_runtime_set_options`) for its
kinematics-improvement keys only.

- The rescue policy exists in Python only: the native interfaces return the
  estimate and leave a re-evaluation in higher precision to the caller, as
  above. Under `"auto"` a point TIRust refuses is evaluated again on NinjaRS.
- Under `"best-effort"` every call succeeds: read the point statuses
  (`RUSTICOL_VIRTUAL_FAILED` 3, `RUSTICOL_VIRTUAL_BEST_EFFORT` 5, ...), the
  relative uncertainty of a best-effort point
  (`rusticol_virtual_result_copy_uncertainties`) and the diagnostics JSON
  (estimates, backend used, failures, warnings). A point whose scale the
  artifact refuses is failed, with its reasons there; the other points are
  served.
- Above binary64 the SDK reads a binary64 input as its exact value, Python a
  float by its shortest decimal: to compare, give Python `str(Decimal(x))`.
- `rusticol_virtual_evaluate_selected` selects helicities,
  `rusticol_virtual_evaluate_correlated` serves the declared correlations,
  `rusticol_virtual_evaluate_refined` takes momenta beyond binary64: each
  binary64 component plus correction words (Rust: `evaluate_decimal`).

What each control does and costs is on
[Numerical stability](one-loop-stability.md); every function, argument and
record is in the
[one-loop SDK reference](https://github.com/MadGraphTeam/pyamplicol/blob/main/rust/loop-reduction/sdk/README.md).

## The generated API bundle

With `generation.emit_api_bundle = true` (the default), a tree-level artifact
has a folder `API/`: a driver `check_standalone` with a Makefile in each of
`python/`, `c/`, `cpp/`, `fortran/` and `rust/`, the UMAMI provider in
`umami/`, and `validation_points.dat`. A one-loop artifact has none. Each
driver evaluates every resolved component, compares their sum with the total,
and prints text or JSON, a quick test of an installation. The Makefiles build
in `artifacts/.pyamplicol-api-build/`, outside the artifact. These commands
evaluate `d d~ > g z g`, although the artifact stores the process as
`d d~ > Z g g`:

```sh
python artifacts/pp_zjj/API/python/check_standalone.py \
  --process 'd d~ > g z g' --set-parameter aS 0.117 0 --json
make -C artifacts/pp_zjj/API/c run \
  ARGS='--process "d d~ > g z g" --set-parameter aS 0.117 0 --json'
make -C artifacts/pp_zjj/API/cpp run \
  ARGS='--process "d d~ > g z g" --set-parameter aS 0.117 0 --json'
make -C artifacts/pp_zjj/API/fortran run \
  ARGS='--process "d d~ > g z g" --set-parameter aS 0.117 0 --json'
make -C artifacts/pp_zjj/API/rust run \
  ARGS='--process "d d~ > g z g" --set-parameter aS 0.117 0 \
        --precision 16 --json'
```

All five print the same total, `0.00041875068049872244`. The drivers take
`--process`, `--kinematics PATH` (one point of your own, as a JSON list of
`[E, px, py, pz]` per particle in the order of `--process`),
`--model-parameters PATH` (a flat JSON object such as the shipped
`data/model_parameters.json`, `{"aS": [0.117, 0.0], "MZ": [91.188, 0.0]}`),
`--set-parameter NAME REAL IMAG` (applied after the card), `--precision` and
`--json`; `--help` lists them. The compiled drivers evaluate in binary64; the
Python driver also at other precisions, keeping decimal strings exact.
`make -C` runs a driver in its own directory, so give file paths absolute:

```sh
make -C artifacts/pp_zjj/API/cpp run ARGS="--process 'd d~ > g z g' \
  --model-parameters $PWD/data/model_parameters.json \
  --set-parameter aS 0.1165 0 --json"
```

## Precision and licensing

Native calls need no Symbolica license of yours
([Symbolica and licensing](symbolica-and-licensing.md)). Tree-level calls and
binary64 one-loop calls use no Symbolica at all, except in three cases that
run under pyAmpliCol's own key: squared masses or invariants between 0 and
$$10^{-9}$$ in model units, a reduction the lane rescue evaluates again, and
an x86-64 CPU without AVX and FMA3. Double-double and arbitrary precision use
it too. On such a CPU, tree-level JIT artifacts are
refused with the reason.

## Limits

- Native tree-level calls and correlations are binary64; among the generated
  drivers only the Python one goes beyond. A Rust program built from source
  against the core crate `rusticol-core`, with its feature
  `symbolica-runtime`, also evaluates totals, graded and correlated values in
  double-double and arbitrary precision.
- An artifact is read only by the version that wrote it
  ([Process artifacts and portability](artifacts-and-portability.md)).
- Artifacts with C++ or assembly evaluators load only on a compatible target
  and CPU: regenerate on the destination, or use a JIT artifact (compiled O1
  or O2, or eager, recurrence and OTF from a prepared model of JIT O2 kernels), which is
  portable.

- A missing `rusticol-config` or header, a glibc that is too old and a Rust
  link error are answered in
  [Troubleshooting](troubleshooting.md#installation-and-import).

## See also

- [UMAMI and MadSpace](umami-api.md): the same runtime as a shared library.
- [Python](python-api.md): the same calls with Python objects.
- [Spin and color correlations](correlations.md): what the correlations mean.
- [Numerical stability](one-loop-stability.md): accuracy of one-loop values.
