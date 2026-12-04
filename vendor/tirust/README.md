# MadLoop TIRust bridge

`install tirust` builds this package in an isolated installation directory and
applies the checked patch series to its own copy of TIRust. Reference checkouts
are never edited. The qualified build target is GNU Fortran on Linux, with Rust
1.97.1 and the exact Git dependencies in `Cargo.toml`/`Cargo.lock`. On macOS
the Makefile builds the same bridge as a Mach-O `libmadloop_tirust.dylib` with
the install name `@rpath/libmadloop_tirust.dylib`, using Apple's linker; that
build is not yet qualified. Below, `libmadloop_tirust.so` stands for the
platform's shared library.

The Fortran module `mtirust` owns the MadLoop-facing interface. Its small
`libtirust.a` contains only Fortran code; the Rust implementation is isolated in
`libmadloop_tirust.so`. This keeps the bridge's numerical dependencies and Rust
runtime separate from an existing NinjaRS static installation. `make exports`
checks that the shared library exposes only its prefixed C API. Applications
must link both libraries and supply a runtime search path for the shared library.

## Symbolica OEM activation

The signed TIRust revision activates its private Symbolica library key for the
Rust crate `iregi_rust` at the library's symbolic construction and evaluation
boundaries. Calls to its oneloopmaster dependencies made within those operations
share the scoped authorization. Worker operations establish their own guards;
the key does not globally license unrelated Symbolica use in the embedding
application or a separate NinjaRS installation. No personal
`SYMBOLICA_LICENSE` is required for these covered TIRust operations.

For an existing MadGraph installation, run `install tirust --update` to build
and select the signed dependency. Omitting `--update` reuses an already valid
installation, which may predate the OEM activation. Installation still copies
sources to an isolated stage and smoke-tests the resulting DP/QP and poles-only
interface before transactional publication. Its source, lock and artifact
provenance identify the actual build; historical unsigned benchmark artifacts
remain unchanged and do not qualify the new source automatically.

## Numerical contract

The bridge accepts one through seven propagators and cumulative tensor ranks
zero through seven in D=4-2 epsilon (raised powers through the `_powers`
entries, where TIRust's direct engine reduces them: since this version also
at seven propagators). The qualified first version accepted one through six
propagators and ranks zero through six.
Shifts are time-first, the metric is (+,-,-,-), and denominators are
`(q+p_i)^2-m_i^2`. Exact supplied invariants, squared masses with nonpositive
imaginary parts, and positive real mu squared are required.

Results have IREGI Cartesian ordering and four independent slots:
`[UV single, IR single, IR double, finite]`. `Convention::MadLoop` applies the
odd-rank sign once. The generated MadLoop adapter performs its coefficient
permutation, contraction and overall normalization. No multinomial weight is
included. Pole selection preserves the complete finite coefficient; the separate
`compute_finite=false` request uses the patched truncated evaluator and reports
an unsupported status when that feature has not been built.
The low-level ABI pads the unevaluated finite slot with zero in this mode; that
placeholder must be ignored. MadLoop marks it NaN in partial-result diagnostics.

Full finite-term DP requests use the embedded reduction with local tensor
precision tiers: 106-bit DD, then 256-bit and 512-bit MPFR when conditioning
requires them. The tiers lift the binary64 inputs exactly and return DP tensor
coefficients for contraction with the DP numerator. They preserve the existing
conditioning gates and MadLoop's independent stability checks. Refused tensor
groups can therefore recover before MadLoop constructs an entire QP numerator.
These local tiers do not provide a binary128-input amplitude. Select backend 9
explicitly through `MLReductionLib`; use `install tirust --update` to rebuild an
existing installation with this policy.

Genuine Fortran binary128 inputs use 64-byte, 40-significant-digit ASCII
records, parsed at 113 bits and then widened to 256-bit MPFR. Signed zero is kept.
A 256-bit QP workspace accepts conditioning down to 2^-136, which keeps its
rounding near 2^-120 of the result. A lane that this gate refuses on
conditioning (small Gram determinants: loop-induced g g > h h at small pT) is
evaluated once more from the same exact inputs at 512 bits, with gate 2^-392.
Exactly singular pivots and every other failure are not retried.
Fortran contracts the returned moments in binary128 before the final amplitude
is rounded to the existing MadLoop result type. Double-double is not called
quadruple precision. Numerical working precision does not by itself certify the
accuracy of an ill-conditioned result; MadLoop still performs its checks.

## Ownership and caches

The C interface uses opaque caller-owned contexts and caller-owned result
buffers. All buffers have explicit lengths, errors leave C output unchanged,
and Rust panics are contained at the boundary. The Fortran wrapper initializes
failed results to zero and returns a non-success status. The module owns one
serial context; separate concurrent callers must use separate C contexts.
If a panic poisons the context, subsequent calls report an error and cannot read
its caches. Call `tirust_finalize` before retrying; the next request creates a
fresh context. Full-DP primary and independent-check workspaces share one
immutable reduction plan per `(N,rank)`, while retaining separate structural
variants and scratch buffers. Check passes still recompute the numerical
results. A failed full-DP reduction clears its numerical stores and its
repeated-tensor cache. Ordinary numerical refusals retain warmed structural
workspaces; a Rust reduction error or invalid lane discards both directional
owners while retaining the immutable plan. Entries computed on any accepted
route (direct or a precision tier) stay in the store: every
entry is a pure function of its exact key (method, settings and input bits),
so TIRust returns the same bits with or without it, and a later integral or
retry receives exactly what it would compute itself.
The separate pole-only evaluator retains its existing failure cleanup.

DP precision tiers start a refused lane at the lowest tier whose own gate
admits its binary64 conditioning estimate (`tier_margin_bits = 0`): a lane
the double-double gate accepts is not sent to 256 bits on a pessimistic
margin. The double-double tier accepts conditioning down to 2^-80 (26 bits
of headroom, `double_double_headroom_bits`; its rounding amplified by at most
2^-26); the MPFR tiers keep 40 bits. On MadLoop's QCD Zggg the double-double
values of the lanes this admits round to the 256-bit binary64 values (all but
2 of 53,200 recorded tensors bit-identical, those within 3e-28).

Lanes the binary64 gates refuse go to the tiers, never to TIRust's a priori
method choice (`method_choice: false`). Its small-Gram expansions stop at a
relative change of 2^-30 and are unchecked, and MadLoop's loop-direction check
cannot see their error: the form factors depend only on the invariants, so
both directions repeat it. With the method choice, Zggg tensors were up to
7e-6 from the tiers' values (which agree with 512-bit evaluations within
4e-14), and forward e+e- > mu+mu- at a scattering angle of 5e-4 was 2.8e-5 off
while MadLoop reported 1e-15. On MadLoop's Zggg traces the tiers cost about
5% (check profile) to 22% (default card) more TIRust time per point.

The binary64 pass accepts a lane only if its conditioning, raised to the
recursion depth, is at least 1e-10 (`DP_GATE`, TIRust's
`EmbedderOptions::gate`). TIRust's default, 1e-12, admits rounding amplified
by up to about 1e12. The Gram systems are built from the supplied invariants,
which every frame and both loop directions share, so MadLoop's checks repeat a
binary64 error there rather than measure it. With 1e-12, a triangle of
g g > Upsilon g with a 10 MeV gluon (legs nearly back to back, conditioning
4.9e-12 at depth 2) was 6e-5 off, and tensors of Zggg's check-profile trace
were up to 6e-3 off, all returned as successful. With 1e-10 those lanes go to
the double-double tier, and the largest binary64 error left on the Zggg
traces is 6e-8. The tighter gate costs about 23% (check profile) to 35%
(default card) more TIRust time per point; 1e-8 would cost 48% to 64%.

MadLoop's binary64 check pass reads its invariants multiplied by 1 +- 2^-52,
which moves each by one or two units in its last place. The sign is a fixed
function of each value's bits, so equal invariants of different integrals stay
equal and still share subintegrals. Exact zeros and values within 2^-50 of a
lane mass squared (MadLoop's on-shell projections) are kept, and QP calls are
not shifted. The tiers evaluate the binary64 invariants exactly, so without
the shift both loop directions agree even where those invariants do not
determine the integral. At the e+e- > t t~ a threshold stress point,
sqrt(s) = 2 m_t (1 + 1e-7), s - 4 m_t^2 is 46 ulps of s: the Coulomb-enhanced
vertex moves by 2.4% under the shift, and the matrix element was 1.1% off while
MadLoop reported 6.5e-9. With the shift, MadLoop's check reports that
dependence and rebuilds the point in QP, where ImprovePSPoint restores the
kinematics. The check also sees binary64 rounding of form factors, which
depends only on the invariants and so was identical in both directions. The
check pass already recomputes every integral, so the shift adds no work.
MadLoop returns the midpoint of the two passes, which moves by half the
difference the check reports: at 646 ordinary points of seven processes no
status changed, and 4 values moved by more than 1e-9 (at most 2.7e-8).

Register each `(N,rank)` plan before reducing a point. Clear numerical caches at
the end of each phase-space point while retaining plans/workspaces. Full and
pole-only DP workspaces have separate subintegral stores. MadLoop requests each
loop group's tensor once per helicity while it learns its helicity filters;
an exact repeat of a primary full-DP request (identical input bits, `(N,rank)`
and pole selection) within the phase-space point returns the stored complete
tensor. QP calls have a bounded
cache of complete tensor results keyed by the exact input records, `(N,rank)`,
pole selection, finite-term mode, and input/working precision. Full and pole-only
QP results cannot share an entry. Failed evaluations are never retained.
MadLoop's independent direction check has a QP cache of its own: a check reads
only check results, so it still computes every tensor it compares, and its
repeated requests (one per helicity in loop-induced processes) reuse them. The
primary and check QP caches share one byte budget.

The default total numerical cache budget is 256 MiB. Half is reserved for QP
tensor results of both passes and a quarter for the primary full-DP subintegral
store. The last quarter is split between the pole-only DP store (half of it,
when poles are supported), the independent-check subintegral store and the
repeated-tensor cache.
Setting the same budget is a no-op; changing it clears numerical entries. A full
QP cache refuses further insertions without evicting existing entries. Accounted
QP bytes include retained payloads and estimated entry metadata, excluding
plans/workspaces; this counter does not measure process resident memory.

Independent stability passes never read entries of the primary pass: they
share subintegrals only with each other, in their own store (bit-identical to
unshared evaluation), never use the repeated-DP-tensor cache, and reuse QP
tensors only from the check-pass QP cache. Calls with
caching disabled bypass numerical caches completely. `tirust_cache_statistics`
returns nine aggregate counters over the primary and check stores; its final
five also include the complete-tensor hits, misses, entries, bytes and refused
insertions of the QP and repeated-DP-tensor caches. A repeated-tensor hit is not
a bridge execution and does not change the route counters. `tirust_qp_cache_statistics` exposes the six QP counters separately,
summed over the primary and check-pass QP caches:
`[hits, misses, entries, bytes, not_stored, bypassed]`. A bypass (caching
disabled) increments only the final QP counter, leaving cache hits and misses
unchanged. Hits and misses
count complete tensor requests, including misses that later fail evaluation.
The C header documents both interfaces. QP reuse is of complete tensors; upstream MPFR
subintegral caching is not implied.

## Validation

In an installer-prepared source stage, `make check` runs bridge tests, an export
audit and the Fortran smoke. Installed
validation runs `smoke --require-poles`, so a build missing the accelerated
feature cannot be published as a complete installation. Tests cover binary128's
last mantissa bit, directed rounding, split scaleless poles, rank-six tensor
ordering/signs, selection/cache changes and error recovery. Physics and timing
qualification is performed by the repository's benchmark campaign, separately
from these interface checks.

`python check_fixtures.py PATH/TO/libmadloop_tirust.so
PATH/TO/TIRust/crates/iregi-rust/tests/fixtures/method_choice_lanes.json --qp`
checks the actual C ABI against the pinned upstream NinjaRS reference values.
It accounts for the MadLoop odd-rank sign and contracts all tensor moments.
DP refusals are reported explicitly; every QP reference lane must succeed.
The `gate_passed_lanes.json` stress fixture uses its documented `--dp-limit 1e-5`.

## Optional reduction-route diagnostics

New installations advertise `dp_route_statistics: true` in their existing ABI-1
metadata. `tirust_dp_route_statistics(counts,status)` returns twenty cumulative
**bridge execution** counters, with a primary block followed by an independent
check block. Each block contains `[Direct, MethodChoice, Tier106, Tier256,
Tier512, Refused, unreported/reduction-error, attempted106, attempted256,
attempted512]`. This bridge never uses the method choice, so both MethodChoice
counters stay zero. Event-cache clearing preserves these counters. Fortran
coefficient cache hits bypass the bridge and are outside their scope. A nonzero
unreported bucket makes attempted-tier totals lower bounds.

Tier106 is DD. Tier256/512 process binary64 inputs with a DP numerator. None of
these routes is the genuine binary128-input QP interface (256 bits, with one
512-bit retry). The `TIRust DP` amplitude counter and return code `213`
(MadLoop return-code format 2: TIRust reports `U=3`, shared with IREGI, with
`T` for precision; format 1 used `219`) identify the DP-input interface; they
do not prove native-only tensor evaluation. Genuine QP keeps its own counter
and return code `323`.

The generated `GET_TIRUST_DP_ROUTE_STATISTICS` routine returns zero counters and
status `UNSUPPORTED` when an older ABI-1 installation lacks this optional
capability. Existing installations and exports remain supported; unavailable
route data must be reported as unavailable. Use `install tirust --update` to
obtain the new diagnostics. A statistics query does not initialize an unused
context or clear a prior local diagnostic.

## Optional raised propagator powers

New installations advertise `raised_powers: true` in their existing ABI-1
metadata (`tirust_install.supports_raised_powers(libdir)`). They add
`ml_tirust_supports_powers`, `ml_tirust_evaluate_dp_powers` and
`ml_tirust_evaluate_mp_powers`, and the Fortran `tirust_supports_powers(n,
rank, powers, compute_finite)` and generic `tirust_tensor_evaluate_powers(n,
rank, powers, shifts, ...)`. These take one power per propagator
(`powers(n)`, each 1 to 8), otherwise exactly the arguments of
`tirust_tensor_evaluate`. An older installation lacks these symbols, so
generated code must only reference them when the metadata advertises them.

- Unit powers give the original entry point's result bit for bit.
- A raised power needs `compute_finite=.true.`; the pole-only evaluation has
  unit powers only and returns `UNSUPPORTED`.
- The DP and QP paths, their precision ladders and refusals are those of the
  original entry points. A raised power evaluates without the shared
  subintegral stores, whose entries carry no powers; the whole-tensor DP and
  QP caches distinguish powers.
- `tirust_supports_powers` is a pure query: it also reports whether TIRust's
  direct engine reduces these powers.

One raised power is the derivative of the integrand in that propagator's
squared mass. P-wave quarkonium uses it at rank R+1 for the derivative in the
relative momentum.

### Low words of raised-power results

Installations that advertise `raised_power_low_words: true`
(`tirust_install.supports_raised_power_low_words(libdir)`) add
`ml_tirust_evaluate_dp_powers_dd` and the Fortran
`tirust_tensor_evaluate_powers_dd(n, rank, powers, shifts, invariants, masses,
mu2, coefs, coefs_lo, route, status, ...)`. They take the arguments of the
binary64 `tirust_tensor_evaluate_powers` and also return two things:
- `coefs_lo`, in the shape of `coefs`: per entry, the part of the value that
  binary64 cannot hold. `coefs + coefs_lo` carries the value of the precision
  tier that computed it to about 106 bits, for a host that contracts in more
  than binary64. `coefs` is bit for bit that of
  `tirust_tensor_evaluate_powers`.
- `route`: how the result was computed.
  - `TIRUST_ROUTE_BINARY64` (0): the binary64 pass. `coefs_lo` is zero, and the
    result is good to binary64 only.
  - `TIRUST_ROUTE_DOUBLE_DOUBLE` (2), `TIRUST_ROUTE_256` (3) and
    `TIRUST_ROUTE_512` (4): a precision tier.
  - `TIRUST_ROUTE_NONE` (5): no result.

Raised-power workspaces keep these low words (TIRust's
`EmbedderOptions::low_words`). The cost is one subtraction per entry of each
tier lane, and values and routes are unchanged. Unit powers keep none, so
their `coefs_lo` is zero.

The tier's value is that of the binary64 inputs as supplied, so
`coefs + coefs_lo` does not include their rounding. On onia_loop's u u~ >
chi_c0 g pentagons at 1 TeV (40 calls, both passes), every call went to the
double-double tier. Against 512 bits on the same inputs, `coefs` alone was
1.2e-17 to 6.8e-17 off (relative to the tensor's largest entry), and
`coefs + coefs_lo` was 2.8e-32 to 6.9e-23 off.

### Inputs as hi + lo words

Installations that advertise `raised_power_extended_inputs: true`
(`tirust_install.supports_raised_power_extended_inputs(libdir)`) add
`ml_tirust_evaluate_dp_powers_ext` and the Fortran
`tirust_tensor_evaluate_powers_ext(n, rank, powers, shifts, shifts_lo,
invariants, invariants_lo, input_bits, masses, mu2, coefs, coefs_lo, route,
status, ...)`. They take the inputs as hi + lo words:
- `shifts_lo` and `invariants_lo` are in the shapes of `shifts` and
  `invariants`;
- `input_bits` (54 to 106) is the precision that hi + lo carries: 64 for
  `real(10)` values split as `hi = dble(x)`, `lo = dble(x - hi)`, and 106 for
  such a split of binary128 values;
- masses and `mu2` stay binary64 parameters.

A call whose low words are not all zero is never served by the binary64 pass,
which reads the hi words and decides at binary64 rounding. The precision tiers
evaluate hi + lo from double-double up
(TIRust's `TensorWorkspace::reduce_batch_with_low_inputs`) and decide
relations, thresholds and on-shell conditions at the rounding of
`input_bits`. An offset that hi + lo resolves is therefore evaluated as such:
for example, a Coulomb triangle 2^-80 off threshold is at threshold for 64-bit
inputs, but is refused when declared at 106 bits.

`coefs + coefs_lo` is then the tier's value of the extended inputs, and
`coefs` its binary64 rounding. `route` is 2, 3 or 4, or 5 if every tier
refuses. The DP cache keys include the low words. Zero low words give the
result of `tirust_tensor_evaluate_powers_dd` bit for bit.

The check pass shifts hi + lo by 1 +- 2^-(input_bits - 1), the analogue for
the declared precision of the binary64 check pass's 2^-52: 2^-63 for 64-bit
inputs, 2^-105 for 106-bit ones. Its comparison then measures how far the
extended inputs determine the result. A shift of 2^-52 would be 2048 times the
rounding of 64-bit inputs: in MadLoop's 80-bit P-wave mode at 1 TeV, the
reversed pass of u u~ > chi_c0 g was then 3.2e-6 off QP at worst, against
2.2e-8 for the forward pass. Zero low words keep the binary64 shift with the
rest of `tirust_tensor_evaluate_powers_dd`'s result.
