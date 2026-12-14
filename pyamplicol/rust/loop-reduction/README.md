# NinjaRS consumer boundary

This standalone Rust crate exercises the actual reducer and scalar master
provider before they are integrated into the application's shared core. It
does not generate physical amplitudes or implement a second reduction method.

`PolynomialReducer<T>` binds lane-major polynomial parameters and carries
`Complex<T>` through NinjaRS, Symbolica and the master provider. `T` can be
`f64`, `DoubleFloat`, or arbitrary-precision `Float`. Its fifth polynomial
variable is explicit μ², with weighted rank two. `FastReducer<N>` accepts
NinjaRS's tensor numerator or its generic polynomial adapter in binary64.
All numerical stages use the upstream batch interfaces; this does not claim
hardware SIMD for every stage or arithmetic mode.

Both adapters replace results on each call, retain caller lane IDs, and return
no numerical value for failed lanes. A structural error returns `Err` for the
whole call. Parameter rows must follow the supplied lane order, including
compacted retry batches. The adapters do not perform precision rescue or
convert inputs through binary64.

`Laurent` names the finite, single-pole and double-pole entries. Its epsilon
convolution combines the separately reduced numerator sectors N0 + εN1 + ε²N2
through finite order. All values retain Ninja/OneLOop normalization:
μ_R^(2ε)/(i π^(2−ε) rΓ). Model prefactors and the public interference
normalization have not been applied. In particular, the reducer's rational
diagnostic is already included in the finite coefficient.

## Dependency setup and checks

Dependencies use ordinary pinned Git revisions and Cargo's lockfile. No ignored
reference directory or `upstream` symlink is needed. The standalone workspace
aligns Symbolica with the application's shared core and uses:

- NinjaRS `d58aa96f9703ef5e6d6ad0eae107b22dc9d537cc` (main: `41e21234` + the fast engine's runtime
  SIMD tensor sweeps, bitwise the scalar ones, kinematics shared by consecutive lanes of
  bitwise identical kinematics, `FastGroupedInput` / `evaluate_grouped_tensor` on the
  borrowed `TensorView` with its `TensorScratch`, and the opt-in shared-monomial
  contraction of unchecked runs; `41e21234` = main after PR #25: its oneloopmaster pin moved to
  `a4b16f70`, the revision TIRust pins; on `1f3d9d0e` = PR #24, oneloopmaster
  `cdbc912`, on `e1d94412` = main after PR #23:
  the local cancellation rescue the checked reduction drives, and PR #22,
  on top of `a2546170`, main after PR #20:
  `f7f5e165` + `ninjars_symbolica::reserve`, the history-independent exact
  evaluators, called by `rusticol_core::symbol_order`; `f7f5e165` = PR #19:
  main `3116e5e6` = `ac66cf6c` + PR #16, the box-Gram
  conditioning bound of the generic engine, + the records of why a lane is
  refused, shown in the lane status texts; `ac66cf6c` = branch
  `symbolica-community-2`: main `b51b7465`'s crate sources, i.e. per-row evaluation
  without the batch evaluator on main `cf28d8e0` (its scoped Symbolica library
  licence, the box mu-expansion's conditioning bound, UV/IR pole selection
  through the master providers, the fast engine's UV residues
  `fast::tensor_uv`, threshold-free light-like spinors), pinned on the
  Symbolica, FeynKit and oneloopmaster revisions below).
- Symbolica, Numerica and Graphica `d0424f9e414d3007889f8a98b404a1b1a91b37a7`:
  symbolica-dev/symbolica `community` (main `238dc613`, the author's
  state-omitting evaluator saves, plus his community-only commits; see
  `dependencies/README.md`).
- TIRust main after PR #83 (its oneloopmaster pin moved to `a4b16f70`), on
  `c20d0be2` (main after PRs #76, a relation's constant denominator
  identity held to the inputs' rounding, and #77, exactly dependent triangles
  kept on their relation at a stability threshold of 0; on `6ba4b531` = PR #70,
  refusal texts that name the failed
  estimate, on `100e18b4` = PR #72: a triangle refused by its PV
  estimate or its fixed-precision floor goes to a higher precision instead of
  the affine-relation variants; on `8543f604` = PR #63, optional
  lane-independent direct workspaces, merged with main `177e1f0e`: PRs #44 to
  #59, #61 and #64, degenerate kinematics decided at the inputs' rounding,
  P-wave and flat onia, dependent triangles and boxes, rank-0 triangles at
  degenerate invariants left to MPFR, triangles near a vanishing Källén
  function gated by their PV error growth with a fixed-precision floor; on
  main `1c130a81` = main `a8dba684` + PR #43, MPFR rounded at the
  working precision in the direct engine; `a8dba684` = `2b9ba961` + PRs #41 and #42;
  `2b9ba961` = branch `symbolica-community-2`: main
  `a5d4afbf`, PR #35 and the move to Symbolica community, re-pinned; with per-row evaluation instead of the batch
  evaluator, on 49dc836e's direct-engine fix for plan variants at exactly
  degenerate kinematics and TIRust's scoped Symbolica library key), behind
  the cargo feature `tir` (below).
- FeynKit `ea3faaae063b1400570c15cf7e055f48312e9329` (ValentinHirschi/gammaloop
  `pyamplicol-community`: alphal00p/gammaloop `d1904bf2`, the owner's coherent
  dependency revision recorded by NinjaRS, plus Spenso's `conj` in Numerica
  3.1's numeric trait).
- oneloopmaster `a4b16f70f113202b491761a7c3da0b8f1e09ac60` (main after #25, a soft three-mass box at a
  vanishing channel that keeps its labelling, and #23, the small-momentum C0
  series at extreme mass ratios, on `cdbc912` = `07fc754f` + #21, a cancellation-free
  series of the native binary64 / double-double C0 at small external momenta;
  `07fc754f` = branch `symbolica-community-2`: `3b6f229f`'s sources, per-evaluator
  `PoleSelection`, TIRust's oneloop patches incl. #17/#18, the 0BSD relicence,
  #19's order-independent massless triangle (trif0) with a hand-written
  binary64/double-double kernel, and #20's exact bubble reduction of a C0 at a
  vanishing Källén function on the arbitrary-precision routes), with one
  feature set in every root build:
  `generated-evaluators` and `rust-codegen` (the latter only adds modules).

From this crate's directory, using the shared workspace environment:

```sh
export CARGO_TARGET_DIR="$PYLOOP_WORKSPACE/builds/loop-reduction"
export RUST_MIN_STACK=134217728
cargo test --locked --test anchors -- --test-threads=1
```

Supply a valid `SYMBOLICA_LICENSE` in the process environment when needed;
never persist it in this crate. Cargo's lockfile covers Git and registry
dependencies. Upstream sources remain read-only to this consumer. Generic
reduction accepts more than six propagators in every carrier. Source construction
delegates weighted-rank admission to the selected reducer, which supports n+2;
the profiling adapter forwards its rank-n+2 interfaces. This does not certify
every higher-rank physical model. Explicit-μ² polynomial containers do not
invoke the owner's optional graph-level FDH numerator transformation.

The owner revision adds native B1/B11/B111 and B1111 master families, along with
real-mass box relabelling and continuation repairs. Its report still records
conditioning and continuation limitations: ill-conditioned high-rank binary64
reductions, small-invariant rank-four bubbles, near-Gram boxes and a wide-complex-
mass box discrepancy requiring an independent reference. See the pinned owner's
`docs/rank-n2.md` and `docs/benchmark/sections.typ`. `success` therefore means
upstream computation completed, not that an accuracy target was established.
Cross-precision agreement and independent physical controls remain necessary;
removing a coordinator multiplicity limit is not universal master certification.

The AP80 zero-width box boundary is resolved on these pins: through Symbolica
e679e8c1 numerically equal sqrt-square and decimal-reparsed masses yielded
opposite finite imaginary signs, both with `success` status; Symbolica 9cdc2949
(and upstream since 3.0.2, `Float::unit_sign`) makes both take the reparsed branch (a `Float` product with an exact ±1 no
longer rounds the one extra bit of a square root away). No numerical snapping or
local master replacement is used.

The Rust anchors (`cargo test --locked --test anchors`) and the v2 reducer
tests (`runtime_v2_reduce`) are the consumer's checks on these pins. The former
Python `PolynomialPlan` binding, its rank-n+2 and any-n anchors
(`python/integration_*.py`) and the saved six-fermion plan checks belonged to
the removed legacy one-loop engine (MQ-LEGACY-REMOVE, 2026-10-29); the frozen
legacy family reductions are compared with `V2Reducer` by
`tests/unit/test_loop_v2_reduction.py`.

The analytic tests exercise A0 with real and complex squared masses, massless
B0, the divergent massless C0, μ² C0, and a four-dimensional q² numerator
whose nonzero rational term requires auxiliary μ² expansions,
all three arithmetic carriers, parameter rebinding, compact and empty batches,
retained input bits beyond binary64, replacement semantics, failed lanes,
and epsilon-sector ordering. They establish only these anchors, not the full
scalar-integral domain or process-level correctness.

`cargo test --locked --test diphoton_fixture` connects the independent Community
dimensional-algebra fixture in `tests/fixtures/diphoton_r2.json` to the
reducer. It preserves rational inputs and verifies the evanescent remainder in
all three arithmetic modes, including changing batch sizes and epsilon-sector
assembly. This internal fixture does not enable loop-induced production.

## TIRust (cargo feature `tir`)

TIRust (`https://github.com/huashengshao/TIRust`, crates `iregi-rust` and
`iregi-masters`), the tensor-integral reduction backend, is an optional
dependency pinned to a commit of its main and enabled by the cargo feature
`tir`, a default feature of this crate and of every crate that links it
(`rusticol-loop-python`, `rusticol-loop-sdk`, `rusticol-python`,
`rusticol-capi`): developer builds, tests, staged natives, CI, wheels and
releases have it. TIRust uses this workspace's Symbolica and oneloop sources
and feature sets, so the feature changes no NinjaRS value.
`--no-default-features` builds without it (`build_loop_native.py build
--no-tir`; the CI `tir` job checks that configuration and compares
`tests/tir_feature.rs`'s NinjaRS lanes bit for bit across the two).
`rusticol_loop_reduction::tir::available()` (Python:
`pyamplicol._rusticol._loop.tirust_available()`) reports whether a build links
it.

## Native Python bindings

The `python` member builds `_loop_reduction`, a developer-only PyO3 extension
whose classes are also registered in the ordinary pyAmpliCol extension
(`register`). It links the real shared core and reuses its production
`Evaluator.save()` decoder. With the legacy one-loop engine removed
(MQ-LEGACY-REMOVE, 2026-10-29) it holds the engine v2 bindings and the shared
numerical transport:

- `NativeBatch` / `ReductionBatch`: immutable typed lane-major complex values
  with explicit row IDs (`from_decimal`, `to_decimal`, `take_rows`,
  `take_columns`, `concat_columns`, `nonfinite_rows`) in `double` (53 bits),
  `double-double` (106-bit DoubleFloat) or `arbitrary` (MPFR Float; only it
  takes `precision` in decimal digits). Decimal strings are needed only at
  external ingress/egress. Failed lanes carry no value.
- `CoefficientEvaluator`: a saved exact evaluator mapped to the chosen carrier
  through Symbolica's evaluator, run row by row (GIL released).
- Engine v2 (`docs/development/loop_v2/DESIGN.md` §11-§12): `V2Reducer`,
  `V2Executor`, `V2Program`, `V2PlanModel`, `V2Dag`, `V2Generation`,
  `SeedBuilder`, `V2SeedFourier`, `NativeCellEngine`/`NativeCellTable`, the
  colour orbits (`NativeAdjointOrbits`, `NativeDipoleOrbits`) and the plan
  readers.

```sh
cargo build --locked -p rusticol-loop-python
mkdir -p "$PYLOOP_WORKSPACE/builds/loop-python-module"
cp "$CARGO_TARGET_DIR/debug/lib_loop_reduction.so" \
  "$PYLOOP_WORKSPACE/builds/loop-python-module/_loop_reduction.so.new"
mv "$PYLOOP_WORKSPACE/builds/loop-python-module/_loop_reduction.so.new" \
  "$PYLOOP_WORKSPACE/builds/loop-python-module/_loop_reduction.so"
PYTHONPATH="$PYLOOP_WORKSPACE/builds/loop-python-module" \
  python -m pytest python -q
```

`runtime::V2Reducer` (Python `V2Reducer`) is the loop engine v2 adapter
(`docs/development/loop_v2/DESIGN.md` §11.1–11.2). Each family group passes
dense four-dimensional tensor coefficients in NinjaRS's layout
(`v2_tensor_monomials(rank)`) with shifts, masses, scales and the exact
invariant matrix. Lanes of all groups are bucketed by (propagators, true
rank) and reduced by upstream `TensorNumerator`s, with masters behind a
canonicalising cache (`runtime::MasterCache`), or by the generic engine from
one exponent-array template per bucket in DoubleFloat/arbitrary precision.
`check=True` re-reduces every lane in a dihedrally relabelled frame (default:
loop direction reversed) with the same coefficients and cached masters and
returns both results; `poles="none"` returns the finite column only and
`poles="split"` adds each lane's UV residue (`"all"` is the default; the
binding refuses any other value, a bool included). Families
must be in loop-cycle order.
The main workspace excludes this experimental workspace and has no NinjaRS path
dependency, so its normal builds do not require the `upstream` symlink.

## Remaining gates

- Higher-multiplicity physical controls and complex-master accuracy still need
  process-level validation despite the generic coordinator's new any-n support.
- The selected NinjaRS constructor owns weighted-rank admission (the current
  revision supports its n+2 domain). Saved layouts retain every term and may not
  truncate to fit a backend; this does not certify arbitrary higher-rank
  physical models.
- The binary64 native master provider fixes its on-shell snapping threshold
  at 1e-9. The generic constructor requires an explicit threshold policy;
  `None` disables snapping. These policies can differ for small invariants.
- Broad B0/C0/D0 analytic continuation, threshold and complex-mass validation
  remain upstream readiness gates. Passing A0 and μ² C0 is insufficient.
  The AP80 real-mass box branch defect of Symbolica e679e8c1 is resolved by
  9cdc2949 and upstream 3.0.2 (see above). This consumer does not normalize precision metadata
  or substitute a scalar integral.
- Native batching is established by the called interfaces, but end-to-end
  throughput, SIMD coverage and the MadLoop/Recola/OpenLoops performance
  targets require physical process benchmarks after integration.
- Explicit μ² reduction is only a numerical prerequisite for direct R2.
  Correct regularized numerator generation, epsilon sectors, UV terms and
  scheme alignment are separate requirements.
- Dependency licensing and packaging, including oneloopmaster's unpublished
  development status, must be resolved before distributing this stack.

## Native carrier transport

`NativeBatch.convert_arithmetic(arithmetic, precision=...)` converts existing
values directly through Symbolica's numerical carriers and preserves lane IDs.
It does not recover lost input information: a higher-precision rescue must rerun
the original exact inputs. Promotion alone is never accuracy evidence. A value
outside the requested carrier's range becomes nonfinite and must be rejected by
the caller's ordinary finite-lane guard.

`NativeBatch.merge_rows(original_ids, batches)` combines disjoint successful
groups in the original ID order, retaining only present rows. Missing lanes
remain absent, with no zero or stale-value placeholder. Groups must already use
the same requested output carrier and column layout.

These primitives add no second precision pass to ordinary evaluations. The
stability rescue is the Python API's (`loops/v2/rescue.py`); the native
agreement check and the SDK verification policy of the removed legacy runtime
are gone (MF-CLEAN).

### Removed: the plan v3 runtime

The legacy engine's plan v3 runtime (the shared-core `LoopExecutor` with the
`PhysicalBackend`, schedules, dual Born weights and state batches, the
`VirtualRuntime` artifact handle and the Python `NativeLoopProgram`,
`PortableLoopPlan`, `NativeVirtualRuntime`, `CoefficientPlan` and
`PolynomialPlan` bindings) was removed with the legacy one-loop engine
(MQ-LEGACY-REMOVE, 2026-10-29). Plan v4 artifacts run through
`v2_runtime` / `V2Executor`; a plan v3 artifact is refused with a typed
compatibility error.
