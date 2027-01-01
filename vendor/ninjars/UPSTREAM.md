The bridge uses the pinned NinjaRS and Symbolica revisions in `Cargo.toml` and
`Cargo.lock`. Current NinjaRS is 0BSD; this bridge retains GPL-3.0-or-later,
including code adapted from the earlier GPL-licensed NinjaRS revision below.

The current library-key dependency cohort pins NinjaRS main
`d58aa96f9703ef5e6d6ad0eae107b22dc9d537cc`, oneloopmaster main
`a4b16f70f113202b491761a7c3da0b8f1e09ac60`, and the coupled
Symbolica/numerica/graphica revision
`d0424f9e414d3007889f8a98b404a1b1a91b37a7` of upstream
`symbolica-dev/symbolica`, branch `community`. The consuming bridge owns the
Symbolica patches because Cargo does not inherit dependency workspace patches.
NinjaRS's transitive gammaloop kinematics and Symbolica helpers are locked at
`ValentinHirschi/gammaloop` `ea3faaae063b1400570c15cf7e055f48312e9329`, the
revision NinjaRS itself pins. This is a gammaloop fork, not a Symbolica branch:
alphal00p/gammaloop `d1904bf2bd5bf4f26969a73b415095e941a55610`, the previous
lock, plus Spenso's `conj` moved into its `Numeric` implementation, as the
Numerica of this Symbolica revision requires.
Both native binary64 masters and generic higher-precision masters come from
this oneloopmaster revision. NinjaRS includes the matching generic soft-box
relabelling and precision-provider changes; a pin-only oneloopmaster update
against the earlier NinjaRS revision is not equivalent.
The benchmark report retains its original measured dependency cohort. The
earlier pole-selection update is qualified separately in `tests/poles`; those
historical records do not claim measurements for the new library-key cohort.

`ninjars_evaluate_dp_batch` reduces several numerators with the same number of
lines and rank in one call, each with its own kinematics, masses and scale: one
phase-space event per lane, for example. Every lane has the values and status
of a call of its own, bit for bit (`src/batch_tests.rs`), and an input that one
lane has wrong fails that lane only. NinjaRS evaluates the numerators of a batch in
vectors, with the instructions it finds at run time, so the installation needs
no `target-cpu`. The bridge caps the vectors at AVX2: NinjaRS would choose
AVX-512 where the CPU has it, which was 1.4 to 1.7 times slower on Xeon Silver
4116. A call with one numerator uses the scalar code. The C++ virtual
(`LoopVirtual.cc`) sends its reductions in batches; MadLoop's Fortran sends
them one at a time.

The bridge reduces a batch in vectors of four integrals (`src/lanes`): not only
the numerator but the whole reduction, except for the master integrals, runs on
four integrals at a time. The integrals of a vector have the same massless
lines. The engine is NinjaRS's `crates/ninjars/src/fast` for rank <= n+1
rewritten operation by operation, without fused multiply-add, so every integral
has the bits of NinjaRS's own engine. That engine keeps the calls with one
numerator, rank n+2, an integral left alone in its vector and those that a
vector does not finish, such as one that fails a stability test:
it alone decides that an integral is unstable. The vectors need AVX2, found at
run time; other CPUs use NinjaRS's engine for everything.

`src/lanes` depends on the internals of the pinned revision. When the pin
moves, `tools/generate_lanes.py <checkout>` rewrites `subs.rs` and `jets.rs`
from NinjaRS's sources (`--check` tells whether they changed), and a change in
`geometry.rs`, `tensor.rs` or `engine.rs` has to be carried over to
`engine.rs` by hand. `src/lanes/tests.rs` compares the bits of the two engines
on MadLoop's recorded calls and on random loops, so a change that was
forgotten shows there.

The double-precision calls keep the master integrals they get from oneloopmaster
in a cache by exact arguments (`src/cache.rs`): the loops of an event share
many. A value from the cache has the bits of its evaluation, so the cache needs
no reset between events. It holds a fixed number of values, about 1.6 MB per
context.

A batch can also say in which of the two directions of MadLoop's stability test
its loops are. The cache then finds a triangle or a box whichever of its
propagators the loop counts from, and either way round: it evaluates one of the
equivalent argument lists, chosen by their values, so that a value still depends
on the request alone. The two directions choose different lists: with common
masters the test would miss their rounding errors. The caller must give equal
invariants the same bits, as `LoopVirtual.cc` does (`shareInvariants`). Calls
without a direction, MadLoop's Fortran among them, evaluate what they are asked.

NinjaRS registers the Symbolica library key issued for the Rust crate
`ninjars`. Its persistent unlock handle stays private upstream. Scoped guards
cover NinjaRS operations, including oneloopmaster calls, and the bridge holds
a guard on its dedicated generic DP/MP worker before constructing any symbolic
state. That guard ends when the worker exits. While the issued key remains
valid, these operations need no personal `SYMBOLICA_LICENSE`, including when
several MadLoop processes run concurrently. The library key does not authorize
unrelated Symbolica use in a caller, and does not replace the caller's personal
license environment. If library authorization expires or is unavailable,
Symbolica's personal-license or restricted-mode behavior remains applicable.

Every new installation records its exact manifest and resolved lock hashes and
all transitive Git sources in `lib/ninjars-config.json`, alongside copies of
`Cargo.toml` and `Cargo.lock`. Explicit local overrides additionally record the
source revision and a digest of the copied source files, so a modified checkout
is distinguished from the same clean revision. Reference checkouts are copied
before building. The batch entry above requires bridge ABI 6; older
installations are rejected before export or linking. After updating the
MadGraph checkout with `git pull`, run
`install ninjars --update` to rebuild an older installation with that checkout's
current pins. This uses the committed dependency revisions and lockfile;
it does not select unpinned upstream `main` revisions. The installer validates
the replacement before publishing it and preserves the previous installation
if the build or numerical smoke test fails. `--force` remains an equivalent
backward-compatible alias.

When a usable NinjaRS installation is configured, ordinary optimized one-loop
standalone and NLO exports start with `MLReductionLib=8|6|7|1`. Without it,
the default remains `6|7|1`. Ordinary `check timing` and `check profile` select
NinjaRS by default, or Ninja when NinjaRS is unavailable. Explicit reduction
options such as `--reduction=6` and active parameter-card choices take
precedence. Loop-induced exports retain their existing `7|6|1` selection and
scalar-integral pole settings.

`LoopPoleMode` selects the poles of the bare loop contribution through a common
card option: `0` returns both origins, `1` UV poles, `2` IR poles,
and `3` no poles. Its default, `-1`, preserves the existing backend behavior,
including `COLLIERComputeUVpoles` and `COLLIERComputeIRpoles` for COLLIER.
Modes `1`, `2`, and `3` require a reduction/rescue list containing only NinjaRS
and/or COLLIER; other backends cannot provide the requested pole selection.
Finite coefficients and rational terms are unchanged; model counterterms are
outside this selection. MadLoop forwards the selection to the upstream
NinjaRS master providers, which use oneloopmaster's public pole-selection API
before contraction with the reduction coefficients. The bridge retains only
ABI mode validation, with no local numerical pole-projection formulas.
UV-only and IR-only modes use the generic NinjaRS
engine in both double precision and higher-precision rescue, retaining the
scaleless-bubble coefficients whose UV and IR residues cancel in the combined
result. Their compensated-DP entry uses the same generic DP path, without the
fast-engine compensated numerator callback; higher-precision rescue remains
available. Combined-pole and no-pole DP calculations retain the fast engine.
Diagnostic modes (`1`–`3`) bypass existing helicity/loop-filter decisions so
that cancelled combined-pole contributions remain available for separation.
Mode `0` uses the usual filtering/training policy, except when COLLIER is in
the reduction chain and a legacy pole switch is disabled: saved filters from
that convention cannot safely be reused for explicit combined poles.
Bypassed calls do not train or write filters, and retain the caller's filters
for subsequent ordinary evaluations. The committed
dependency revisions and lockfile include the upstream pole-selection APIs.
See [Selecting UV and IR poles in MadLoop](../../docs/source/loop_pole_selection.md)
for card examples, the Fortran setter, and the scope of the returned poles.

`src/guarded.rs` adapts the tensor indexing and transposed recurrence traversal
from NinjaRS commit `0d0d7e7a8033431b60a8580731084742e0655cda`,
`crates/ninjars/src/fast/{tensor.rs,tensor_layout.rs,tensor_jets.rs}`. Its added
FMA product residuals and compensated sums apply only to the explicitly
requested DP retry. This is not a universal correctly-rounded polynomial
guarantee. Unsupported layouts, exponent ranges and floating-point environments
use the original callback, and MadLoop retains independent stability checks and
genuine higher-precision rescue.

`tests/data/compensated` contains six generated MadLoop QCD3 tensor requests,
their actual Float256 callback references, and compensated full-reduction
results. They were captured during the retained point-67 diagnosis. Complete
commands, input provenance, independent Ninja comparisons and sealed hashes
are preserved in the [immutable measurement archive](https://github.com/MadGraphTeam/MadGraph7/tree/19d67c8605337c176680878a521b3a014176a7fb/docs/benchmarkfolder/experiments)
under `qcd3-point67-{dp,masters,t3}` and `t3-dp-retry`. These fixtures do not
require sibling reference clones. The final measured report and its offline
reproduction instructions are linked from [the benchmark release guide](../../docs/source/ninjars_benchmarks.md).

The `fenv-test-support` Cargo feature compiles test-only floating-point flag and
rounding mutators. Normal installation leaves this feature disabled and builds
only the environment observer. `make check` enables it for the serial test
suite.
