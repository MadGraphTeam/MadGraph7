# TIRust in MadLoop

TIRust is the explicitly selected reduction backend **9**. Its Fortran adapter
uses oneloopmaster scalar integrals and supports double precision, genuine
quadruple-precision inputs, integral caching and separate UV/IR diagnostics.
Installation preserves MadLoop's automatic backend defaults.

## Install and select

Start `./bin/madgraph` from the MadGraph checkout and enter:

```text
install tirust --jobs=4
import model loop_sm
generate u u~ > z [virt=QCD]
output standalone tirust_z
```

The qualified development environment uses GNU Fortran 15.2 on Linux and Rust
1.97.1. macOS builds the same bridge as `libmadloop_tirust.dylib`; that build
is not yet qualified. The installer requires Cargo/Rust 1.96 or later, GNU
make, Git, patch and GNU Fortran supporting `REAL(16)`, and checks the
platform, compiler and Rust version before it builds anything. It fetches pinned dependencies, stages its own
source copies, builds the Fortran module and shared Rust library, and runs DP,
QP and pole-only smoke tests before publishing the installation and saving its
configuration. A failed build or configuration update preserves the previous
installation. Failure logs remain in the staging directory named by the error.

The Cargo target directory is `CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR` or
`build.target-dir` from a Cargo configuration if one is set, and otherwise
`.tirust-build-cache` under the prefix. Cargo intermediates follow Cargo's own
build-dir setting (`CARGO_BUILD_BUILD_DIR`, or `build.build-dir` in a Cargo
configuration), which the installer leaves unchanged; without one, they stay in
the target directory. Cargo builds in `.tirust-workspace` under the prefix, a
fixed path, so a build-dir keyed on the workspace path (`{workspace-path-hash}`)
is reused by later installations into that prefix. That build-dir stays in
Cargo's cache when the prefix is deleted; the installer reports where it is.
Where the filesystem supports file locks, a second installation into the same
prefix is refused while one is building there; otherwise the installer warns,
and installations into one prefix must not overlap. Earlier installers kept
intermediates in `.tirust-build-cache/build`, which the next installation with
the default target directory removes; with another target directory, delete its
`build` subdirectory by hand.

Optional installation forms are:

```text
install tirust --prefix=/path/to/HEPTools --jobs=4
install tirust --update --source=/path/to/TIRust --oneloop-source=/path/to/oneloopmaster
install tirust --update
```

`--update` rebuilds using the pins and patch shipped with the current MadGraph
checkout; it does not follow an upstream development branch. `--force` is an
alias. Local overrides are copied before patching; the TIRust files touched by
the patch must match its reviewed inputs. Rebuilding an existing installation
with source overrides requires `--update`. Installed metadata records source, lockfile, patch and
native-artifact hashes. See [the bridge contract](https://github.com/MadGraphTeam/MadGraph7/blob/main/vendor/tirust/README.md)
for ABI and dependency details.

In the exported process's `Cards/MadLoopParams.dat`, replace the value after
`#MLReductionLib` with:

```text
#MLReductionLib
9
```

Alternatively, `9|8|6|7|1` tries TIRust first with the named available rescue
backends. Backend numbers are CutTools 1, Ninja 6, COLLIER 7 and NinjaRS 8.
Install libraries before exporting a process so its interface and link rules
include them. Re-export an older process to add a newly installed backend.

MadLoop return codes (format 2, `HTU`) report TIRust with units digit `U=3`,
shared with IREGI, in both precisions; `T` records whether quadruple precision
was used. A stable DP result is `213` and a QP rescue `323`. The dedicated
`TIRust DP`/`TIRust QP` counters in MadEvent and aMC@NLO statistics separate
TIRust from IREGI, using `ML_GET_RET_CODE_LIBRARY()` (the `MLReductionLib`
value behind the last return code). Results produced before the
`madloop_ninjars` merge used format 1, where TIRust DP was `219`.

## Controls

Values appear on the line immediately following each `#Parameter` name.

| Parameter | Default | Meaning |
|---|---:|---|
| `LoopPoleMode` | `-1` | Legacy pole behavior; TIRust includes UV and IR. `0` explicitly includes both, `1` selects UV, `2` selects IR, and `3` omits poles. The finite term remains evaluated. |
| `TIRustComputeFinite` | `.TRUE.` | Complete tensor evaluation. `.FALSE.` is reserved for the separate partial-result diagnostic. |
| `UseQPIntegrandForTIRust` | `.TRUE.` | Recompute the numerator in QP when the reduction uses QP. Turning this off retains a DP numerator even though reduction arithmetic is QP. |
| `TIRustGlobalCache` | `-1` | Cache every supported topology. `0` disables caching; a positive value limits the number of propagators cached. |
| `TIRustCacheMaxBytes` | `268435456` | Numerical-cache budget per worker. Once full, caches stop inserting entries; numerical results are unchanged. Plans and workspaces are outside this budget. |

UV-only, IR-only and no-pole modes require every selected rescue backend to
support pole separation: use only 9, 8 and/or 7. These controls select residues
of the bare loop integral; counterterms and R2 contributions keep their existing
meaning. Explicit pole mode `0` includes both UV and IR poles; its profiling
filter policy is described below.

Numerical caches clear at MadLoop's phase-space boundary and reuse integrals
across helicities and split orders. Full and partial results and DP/QP stores
remain separate. Independent stability checks never read the primary pass's
cached results: they share sub-integrals only with each other. Exact repeats of
a tensor request within a point (one per helicity while MadLoop learns its
filters) return the stored tensor.
Numerical failures propagate to MadLoop's existing rescue logic.

## Profile a backend

After installing the comparison backends, use MadGraph's actual `check profile`
command. For an optimized GNU Fortran build, launch it from the checkout root
with the flags in the environment **before exporting or compiling**:

```bash
FFLAGS='-w -fPIC -O3' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B bin/madgraph
```

Generated `Source/make_opts` assigns its default `FFLAGS` only when that variable
is undefined. The environment therefore supplies `-O3` to generated MODEL,
DHELAS, process routines and profiling drivers, while makefile include and
fixed-line-length flags are still appended. Preserve the actual compiler
commands and verify those four groups used `-O3`; the polynomial routine's
separate `-O3` rule alone does not establish an optimized full build.

These examples generate fresh profiling outputs and use the standard learned
filters with legacy `LoopPoleMode=-1`:

```text
set nb_core 1
import model loop_sm
check profile 10 u u~ > z g g g [virt=QCD] --reduction=8 --loop_pole_mode=-1 --split_orders=-1 --energy=1000 --tirust_qp_integrand=true --tirust_cache=-1 --seed=20261112
check profile 10 u u~ > z g g g [virt=QCD] --reduction=9 --loop_pole_mode=-1 --split_orders=-1 --energy=1000 --tirust_qp_integrand=true --tirust_cache=-1 --seed=20261112
```

Run one command per timed backend; a reduction list times only its first backend,
while the separate stability analysis can compare the list. `set nb_core 1`
keeps compilation serial. Changing `FFLAGS` does not invalidate existing object
files: use a fresh output as above, or rebuild MODEL, DHELAS, every process object
and the driver before adding `-reuse`. Reusing an old output can otherwise keep
unoptimized objects even when the current environment says `-O3`.

Here `10` controls the separate stability sample, not the number of timing
points. Legacy mode retains `HelicityFilterLevel=2` and learns the normal
helicity and loop filters. Read the **full helicity-sum time**, which includes
the physical sum with learned zero/equivalent configurations skipped; the
single-helicity time is a separate quantity. `FULL−SKIP` estimates reduction
time by subtracting a separate numerator-only run; it is not a directly timed
reducer call. Reused-export initialization may be unavailable rather than zero.

`check profile` preserves COLLIER's default UV/IR pole flags, both true. The
separate `check timing` wrapper disables those flags by default unless supplied;
retain the effective cards rather than assuming the two wrappers agree.
Explicit `--loop_pole_mode=0` remains supported for including both poles, but it
disables learned filters and evaluates every helicity and loop group. Its
workload differs from the legacy filtered profile; a configured single helicity
can contribute zero and is labeled unverified. No timing result is implied by
this reproduction example.

The stock profiler uses fixed-DP MadLoop timing mode and a separate stability
probe. TIRust can still retry individual DP-input tensors internally at
106-bit DD, 256 or 512 bits. Accepted code `213` describes DP transport, not
entirely native-DP arithmetic. Genuine QP-input rescue remains distinct and
uses code `323`; a QP numerator also requires the effective
`UseQPIntegrandForTIRust` setting. Optional bridge route counters do not observe
Fortran coefficient-cache hits. The stock profile driver does not emit those
counters, so its timed internal routes remain unknown. Per-point routes are
classified by `tools/tirust_provenance.py`, and timed per-call cohorts by
`tools/tirust_benchmark_cohorts.py --backend 9`. MadLoop clears both caches at
every phase-space point, so a point's route deltas are complete.

The optional local validation checklist (`LOCAL_FINAL_VALIDATION_TODO.md` in
the [benchmark workspace](tirust_benchmarks.md)) describes paired warmed
measurements with natural stability/rescue behavior. It is not a merge
condition. The [benchmark report](tirust_benchmarks.md) keeps such
measurements separate from stock profile timings.

## Supported loops

TIRust serves ordinary undotted integrals with one through six propagators at
ranks zero through six, and seven propagators at ranks zero through seven.
MadLoop asks the installed bridge for this domain, so a loop outside it goes to
the next library in `MLReductionLib`. The partial pole diagnostics below stop at
six propagators and rank six.

A MadLoop binary built before `install tirust --update` keeps the domain of the
Fortran module it was linked with; recompile it to use seven propagators. A
process generated by an earlier MadGraph version has fixed limits of six
propagators and rank six, so recompiling is not enough: generate it again with
`output`.

## Partial pole diagnostics

The partial evaluator skips finite scalar kernels and tensor arithmetic while
retaining UV single, IR single and IR double poles, including scaleless
residues. Supported requests have one through six propagators, ranks zero
through six and no dotted propagators. Unsupported requests fail explicitly.

Use the standalone pole diagnostic (`POLES.md` in the
[benchmark workspace](tirust_benchmarks.md)) with
`TIRustComputeFinite=.FALSE.`, backend 9 and at least one pole selected. It
marks the finite coefficient as unevaluated (`NaN`). Ordinary amplitude and
Monte Carlo entrypoints reject partial requests; their outputs require a
complete finite coefficient. Skipping finite work does not imply a speedup
for every topology.

Generated subprocesses expose `<prefix>TIRUST_TENSOR_DIAGNOSTIC` and its
`MP_TIRUST_TENSOR_DIAGNOSTIC` counterpart. With `TIRustComputeFinite=.FALSE.`
they return the selected simple/double-pole tensor coefficients and report
success through `STABLE`. They perform no numerator contraction or
counterterm addition.

## Exports

Standalone and NLO exporters include the Fortran adapter and an isolated
TIRust shared library. `set output_dependencies internal` copies the
required artifacts into the generated output and uses relative runtime
library paths. Keep these artifacts together when moving an output.

The installation manifest records source revisions, patch and native-artifact
hashes, ABI version, precision capabilities, compiler and runtime link flags.
Its dependency pins intentionally remain separate from the existing NinjaRS
installation. Upstream dependency licensing requirements still apply.

## Qualification and reproduction

The benchmark workspace is distributed as a release bundle; see the
[benchmark report page](tirust_benchmarks.md) for the download, its checksum
and `tools/tirust_benchmark_bundle.py restore`. Its `README.md` provides the
pinned models, saved points, build commands and acceptance protocol. The
report distinguishes completed numerical checks, failed or unqualified stress
cases, and pending runtime measurements. `CURRENT_STATUS.md` names the current
campaign; the campaign's `summaries/` hold the 66-lane matrix, double-double
gate, per-point provenance, stress and stability results. A precise paired
timing can be run locally (see the campaign's
`timing-handoff-1/LOCAL_TIMING_TODO.md`); it is optional.

A new TIRust pin is requalified with one driver,
`tools/tirust_requalify.sh <campaign>`, in a checkout with the workspace
restored. It runs these phases in order:
- installation;
- campaign registration;
- exports;
- the 66 numerical lanes;
- bridge-call capture and replay of the double-double gate (`tools/tirust_capture`);
- physical and complex-mass stress points (`tools/tirust_stress.py`);
- Appendix-C stability (`tools/tirust_stability.py`);
- per-point provenance with cache-off and small-budget equivalence (`tools/tirust_provenance.py`).

`tools/tirust_pin/README.md` describes the pin bump itself.

The common benchmark uses `MLStabThres=1e-6` for every reducer and both revisions;
the production default remains `1e-3`. Independent numerical comparisons and QP
adjudication supplement each backend's own error estimate. TIRust QP transports
Fortran binary128 inputs without a DP conversion, evaluates at 256-bit MPFR
precision (a lane refused there on Gram conditioning is evaluated once more at
512 bits from the same inputs) and contracts with QP numerator coefficients
when enabled. Higher
working precision alone is not a guarantee of accuracy at singular kinematics.

## Known issues

- **Nearly collinear high-energy legs**
  ([huashengshao/TIRust#66](https://github.com/huashengshao/TIRust/issues/66)).
  Take a rank-2 or rank-3 triangle with two lightlike legs of energy W at a
  small angle, so the third leg's |Q²| is small against W². Its binary64
  evaluation then loses about u (W/Q)², where u is the unit roundoff. The Gram
  gate does not see this loss, because the loss depends on the frame and the
  gate's measures are Lorentz invariant. MadLoop's stability check doesn't see
  it either: the check pass uses the same frame, so it repeats the same error.

  Example, measured at TIRust pin `1c130a81` with `MLStabThres=1e-6`:
  `e+ e- > mu+ mu- a a [virt=QED]` with a photon pair of small invariant mass Q.
  At Q = 0.5 GeV, TIRust's DP result is accepted (`213`) while 2.1e-4 off,
  above the threshold. MadLoop's accuracy estimate is 20 to 500 times too small
  at these points: at Q = 3 GeV the result is 1.4e-7 off, which the threshold
  allows, but the estimate is still too small. At the default
  `MLStabThres=1e-3`, Q = 0.2 GeV is accepted 2.3e-2 off. In the same check,
  the gluon pair in `u u~ > z g g` and the forward jet in `g g > h g` showed no
  such underestimate.

  Workaround: set `NRotations_DP` to `1` in `MadLoopParams.dat`. The rotated
  recheck then flags these points and rescues them in QP. It costs about 1.7 to
  1.9 times TIRust's time per point (paired shared-host measurement; statuses
  unchanged on the frozen campaign points). A later TIRust pin is expected to
  remove the issue.

```{toctree}
:hidden:

tirust_benchmarks
```
