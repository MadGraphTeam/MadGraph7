# Scalar pole kernels for MadLoop

This crate provides the scalar master part of TIRust's accelerated pole-only
execution. `ScalarPoleEvaluator<T>` returns exactly two coefficients,
`[epsilon^-1, epsilon^-2]`. It never computes a finite coefficient. UV and IR
origin separation belongs to TIRust's tensor executor; these scalar outputs are
the total poles, including the cancellation in a scaleless bubble.

The committed Rust kernels are generated from oneloopmaster revision
`cb60f3dd425710ff10729fe6f68c21620b7cbf55`, the revision TIRust `e4f03f1` uses,
with Symbolica community `d0424f9e414d3007889f8a98b404a1b1a91b37a7`. They are
byte-identical to the generations from `fb2e118b23bbd479bd2ac4fdda38df67b03ba162`
(TIRust `cfa617f`) and `870387c945f255b3b3536d8d6d753c1bdf53110e` (TIRust
`6f470e1`): alphal00p/oneloopmaster#34 and alphal00p/oneloopmaster#35 change
only binary64 evaluation next to thresholds and beside light lines, not the
poles. Against the generation from
`a4b16f70f113202b491761a7c3da0b8f1e09ac60` (TIRust `654045f`), only
the D0 kernel changes: the box charts at pseudo-thresholds of
alphal00p/oneloopmaster#27, alphal00p/oneloopmaster#30 and
alphal00p/oneloopmaster#31 add one branch (58 to 59). Against
`cdbc912ab7b8327a23fe5fc08ddb0c58b9d55a21` (TIRust `6ba4b53`), alphal00p/oneloopmaster#25
had added one, keeping a soft three-mass box's labelling in its series
(huashengshao/TIRust#81). The A0, B0 and C0 kernels and the constants are
byte-identical to those generations and to the earlier ones from
`07fc754f656c4744c9464f7c0f47d00b708b37e6` and
`bd703d09a78f7849a6b86a07096e6f222fc01193`. The generator requests only the Laurent
tags `[-1, -2]` through the public `OneLoopExpressions::evaluator` and
`RustEmitter` APIs. The kernels use oneloopmaster's public native numeric runtime.
No master formula, numerical primitive, or Symbolica source is copied or patched.
The generated manifest records graph sizes and confirms that there are no
finite roots. Generation rejects a graph containing a dilogarithm call.

`T` can be `f64`, Symbolica `DoubleFloat`, or Symbolica `Float`. The input order
is oneloopmaster's ordinary scalar order, with squared renormalization scale
last. Constructors reject unsupported families and invalid precision. Evaluation
validates shape, finite components, real invariants, nonpositive mass imaginary
parts, and a positive real scale before touching output. D0 uses the public
`regular_d0_labelling` operation to preserve soft poles under propagator
relabelling. Arbitrary-precision inputs are evaluated at the selected working
precision. Nonfinite residues are explicit errors for the caller's rescue path.
This includes a completely collapsed massless D0, for which the upstream exact
expressions divide by zero; this crate does not supply a new limiting formula.

From the MadGraph checkout, regenerate and test through the standalone
maintenance workspace:

```sh
source tools/tirust_env.sh
cargo run --locked --release --manifest-path vendor/tirust/pole-kernels/maintenance/Cargo.toml --bin generate-poles -- vendor/tirust/pole-kernels/src
cargo test --locked --manifest-path vendor/tirust/pole-kernels/maintenance/Cargo.toml --test scalar_poles
```

The maintenance workspace pins the same Symbolica revision as TIRust and
compiles the production source directly. Installed builds instead use the
embedding workspace's dependency patches. Generated source is committed so
installation does not run symbolic code generation. The
`benchmark_poles` example emits warm scalar-only timings in CSV; they do not
represent an end-to-end MadLoop benchmark.

Tests compare pole-only output with full oneloopmaster evaluation in binary64,
double-double, and 192-bit MPFR arithmetic, including scaleless integrals,
threshold and small-momentum bubbles, massless triangle permutations, soft and
collinear box permutations, and complex masses. Invalid inputs must leave the
caller's output unchanged.
