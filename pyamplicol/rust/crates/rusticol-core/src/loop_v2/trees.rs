// SPDX-License-Identifier: 0BSD

//! Native per-point inputs of the v2 executor (WP3.1 I3/I4,
//! `workspace/reports/engine-v2/wp31/PLAN.md`): the block rows of the
//! loop-request tree program and the Born amplitude components of its root
//! closure, without Python per point.
//!
//! **Trees.** The slice's tree program (`loops/v2/assemble.TreeRows`: the
//! blocks DAG and its runtime schema) runs on one complex state per point:
//! the external wavefunctions (the tree runtime's own source records and
//! formulas, `engine::SchemaSources`), the all-outgoing momenta of every
//! momentum slot and the model parameters fill the state. Then, per runtime
//! stage of the interaction program (`native_trees._interaction_program`),
//! every interaction adds its exact colour weight times its vertex kernel on
//! its two input rows to its result current, and each output slot copies the
//! sum or applies the current's propagator kernel; kernels are a few saved
//! exact Symbolica evaluators, one per vertex and propagator shape, run
//! batched over the interactions sharing them in the carrier. A block row is
//! a signed state slice (its Wick sign, `loops/v2/blocks.Block.wick_sign`).
//!
//! **Born.** The Born is the recursion's last step: every root-closure term
//! (`assemble._born_terms`) closes an ordinary vertex holding leg 1 on the
//! block rows of its attached blocks with a plan kernel, times its sign, its
//! coupling per N_c grade and the exact colour weights of its literal
//! tensors, accumulated per Born helicity row into the components
//! `A0[b, Born order, grade]`. The plan's Born components (the seeds' inputs)
//! are a subset. With a colour metric (exact weights per pair of Born
//! components), `|A0|²` per squared Born order is formed as well.
//!
//! **Counterterms and fields.** The counterterm closure's terms run like the
//! Born's into ket vectors, interfered with the Born per sector
//! (`super::interference`).
//!
//! **Loop-side sources** (the asymmetric Ward mode, `loops/v2/ward.py`): per
//! point a literal complex four-vector may replace a vector leg's
//! wavefunction on the loop side only (`TreeProgram::inputs_loop_side`). The
//! trees then run twice: the physical run gives the Born bra (the plan's Born
//! components, the seeds' input, and `|A0|²`), the loop-side run the block
//! rows, the counterterm kets (with the counterterm program's own state
//! overridden) and the Born ket of the external-field insertions; the Born
//! interference of the physical bra with the loop-side ket is formed per
//! squared Born order (`TreeInputs::loop_born`). With `v = c p_j` on a gluon
//! leg every output vanishes by gauge invariance.
//!
//! **Parameters.** Every parameter-dependent value derives from the external
//! model parameters through one saved exact evaluator of the program (its
//! last saved evaluator): the tree program's derived model parameters, the
//! Born couplings per N_c grade and the plan's kernel constants, in the
//! carrier; the masses (external spinors, loop propagators) are the exact
//! mass parameters, and the renormalisation scale's parameter is sqrt(mu_R²)
//! of each point. A batch therefore hands over only momenta, scales and the
//! external parameter values (`TreeProgram::bind`).
//!
//! Every value derives from the stored program and the external parameters:
//! no Python per batch or point.
//!
//! **Carriers.** Each kernel and the parameter program come as a saved exact
//! evaluator and, from the generation (`native_trees.py`), as a SymJIT
//! storage-v4 plane application (IR, recompiled for the loading CPU and
//! sealed, `evaluator::symjit_plane`; DESIGN §3.7): binary64 runs the plane
//! applications and touches no Symbolica state, so it needs no licence;
//! DoubleFloat and arbitrary precision decode the exact states in the
//! carrier, under pyAmpliCol's Symbolica library key (`crate::licence`), as
//! binary64 does on an x86-64 CPU without AVX and FMA3 (where SymJIT cannot
//! compile).

use super::dress::{Carrier, cast, parse_rational};
use super::interference::{Entry, Interference, InterferenceRuntime, Ket, MetricCells};
use super::plan::LoopProgramV4;
use crate::engine::{PlaneDescriptor, SchemaSources, SymjitPlaneKernel, SymjitPlaneLayout};
use crate::row_evaluator::RowEvaluator;
use crate::{RusticolError, RusticolResult};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use symbolica::domains::float::{Complex, DoubleFloat, Float, Real};
use symbolica::domains::rational::Rational;
use symbolica::evaluate::EvaluationDomain;

/// The tree-program schema this executor runs (4: the counterterm program's
/// slot table and per-slot reachability masks, WP3.1 I5).
pub const TREE_SCHEMA: u32 = 4;

/// Bytes of tree and counterterm-program state one tree fill holds at once
/// (`TreeProgram::fill_points`): a batch fills that many points at a time.
pub const TREE_FILL_BUDGET: usize = 4 << 30;

/// A saved exact evaluator with its coefficients cast to binary64, as
/// [`TreeProgram::runtime`] casts them (the evaluator binary64 would run
/// without a plane application). Call under the library key.
#[cfg(feature = "python-generation-bridge")]
fn binary64_evaluator(
    saved: &[u8],
) -> RusticolResult<symbolica::evaluate::ExpressionEvaluator<Complex<f64>>> {
    let zero = 0.0_f64;
    let complex = |re: &Rational, im: &Rational| Complex::new(cast(&zero, re), cast(&zero, im));
    Ok(
        crate::engine::decode_exact_evaluator_state(saved)?.map_coeff_with_prec(
            &|r| complex(&r.re, &r.im),
            symbolica::domains::float::FloatLike::get_precision(&zero),
        ),
    )
}

/// Generation: the binary64 SymJIT plane application of a saved exact
/// evaluator of a tree program (a kernel or the parameter program), with its
/// input and output counts. The evaluator is the one binary64 would run
/// without it (its coefficients, registered constants included, cast as
/// [`TreeProgram::runtime`] casts them), compiled at `opt_level` into
/// storage-v4 IR (`evaluator::symjit_plane`). `real_points` are rows of real
/// input values at which the program runs (the parameter program: the
/// request's parameter values), the plane check's real-axis rows
/// ([`verify_plane`]). An application that disagrees with its evaluator at a
/// probe row is compiled again at optimisation level 0 and kept if that one
/// passes the check: SymJIT's optimised AVX/AVX-512 code (2.27.3 through
/// v228 `c0ccfa4`) gave NaN where its scalar code and level 0 are right
/// (CM05's parameter program, M-SM MS-MASTERS; upstream report
/// `upstream/symjit-simd-complex-times-alias`). The plane
/// check's refusal is a value: `Ok(Err(mismatch))` when the plane
/// application disagrees with its exact evaluator at the check's probes at
/// both levels (the first level's mismatch), or when an output's real-axis
/// value cannot be certified without a real point (the generation refuses the
/// program, naming the output: `native_trees.NATIVE_EXPORT_REFUSALS` key
/// `plane-mismatch`); any other failure is an error.
#[cfg(feature = "python-generation-bridge")]
pub fn compile_plane_application_checked(
    saved: &[u8],
    opt_level: u8,
    compress: bool,
    real_points: &[Vec<f64>],
) -> RusticolResult<Result<(Vec<u8>, usize, usize), PlaneMismatch>> {
    let _unlock = crate::licence::unlock();
    let evaluator = binary64_evaluator(saved)?;
    let compile = |level: u8| {
        crate::engine::compile_symbolica_evaluator_to_plane_application_bytes(
            &evaluator, level, compress,
        )
    };
    let (plane, inputs, outputs) = compile(opt_level)?;
    if let Some(point) = real_points.iter().find(|point| point.len() != inputs) {
        return Err(invalid(format!(
            "plane check: a real point of {} values for a program of {inputs} inputs",
            point.len()
        )));
    }
    let sensitive = if real_points.is_empty() {
        crate::engine::real_axis_sensitive_outputs(&evaluator)?
    } else {
        Vec::new()
    };
    if let Some(&output) = sensitive.first() {
        return Ok(Err(PlaneMismatch {
            output,
            probe: PlaneProbe::NoRealPoint,
        }));
    }
    let mut batch = RowEvaluator::new(evaluator.clone());
    let shape = (inputs, outputs);
    Ok(level_zero_fallback(
        plane,
        opt_level,
        || Ok(compile(0)?.0),
        |plane| verify_plane(plane, &mut batch, shape, real_points),
    )?
    .map(|plane| (plane, inputs, outputs)))
}

/// [`compile_plane_application_checked`]'s choice: `plane` (compiled at
/// `opt_level`) when `verify` passes it; after a probe-row disagreement at
/// `opt_level > 0`, the level-0 compilation (`level0`) when `verify` passes
/// that one; otherwise the first disagreement. A program without a real
/// point to certify a branch side (`PlaneProbe::NoRealPoint`) is not
/// recompiled: no level certifies it.
#[cfg(any(test, feature = "python-generation-bridge"))]
fn level_zero_fallback<P>(
    plane: P,
    opt_level: u8,
    level0: impl FnOnce() -> RusticolResult<P>,
    mut verify: impl FnMut(&P) -> RusticolResult<Option<PlaneMismatch>>,
) -> RusticolResult<Result<P, PlaneMismatch>> {
    let Some(mismatch) = verify(&plane)? else {
        return Ok(Ok(plane));
    };
    if opt_level > 0 && matches!(mismatch.probe, PlaneProbe::Row { .. }) {
        let plane = level0()?;
        if verify(&plane)?.is_none() {
            return Ok(Ok(plane));
        }
    }
    Ok(Err(mismatch))
}

/// What the plane check refuses ([`compile_plane_application_checked`]): the
/// output and how.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneMismatch {
    pub output: usize,
    pub probe: PlaneProbe,
}

/// How a plane check refuses an output ([`PlaneMismatch`]).
#[derive(Clone, Debug, PartialEq)]
pub enum PlaneProbe {
    /// The plane application and its exact evaluator disagree at a probe row
    /// (off the real axis, or one of the caller's real points), in the real or
    /// imaginary part, with the two binary64 values.
    Row {
        row: usize,
        real_axis: bool,
        imaginary: bool,
        plane: f64,
        exact: f64,
    },
    /// The output's value at real inputs depends on a branch side or a
    /// discontinuity (`engine::real_axis_sensitive_outputs`) and the caller
    /// gave no real point to certify it at.
    NoRealPoint,
}

impl std::fmt::Display for PlaneMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.probe {
            PlaneProbe::Row {
                row,
                real_axis,
                imaginary,
                plane,
                exact,
            } => write!(
                f,
                "the SymJIT plane application disagrees with its exact evaluator at \
                 output {} ({} part, {} probe row {row}: {plane:e} against {exact:e})",
                self.output,
                if *imaginary { "imaginary" } else { "real" },
                if *real_axis { "real-axis" } else { "complex" },
            ),
            PlaneProbe::NoRealPoint => write!(
                f,
                "output {} reads a branch-cut or discontinuous function of the \
                 inputs, whose side at real inputs only a real point of the \
                 program can certify, and none was given",
                self.output
            ),
        }
    }
}

/// The plane check: the first disagreement of a plane application with its
/// evaluator, or `None`. A translation error (a constant or a function read
/// wrongly) changes an output at O(1), while the two evaluations' rounding
/// differs by orders of magnitude less.
///
/// Its rows: two complex rows off the real axis (real parts in (0.5, 1.5),
/// imaginary parts of either sign in 0.25..0.75 in magnitude, a deterministic
/// low-discrepancy sequence), where no input-dependent argument sits on a
/// branch cut, so the check certifies the translation whatever the inputs'
/// order, names and values; then `real_points`, the real inputs at which the
/// program runs, which certify the real-axis evaluation there (a signed
/// zero's side of a cut, a predicate's branch). The former real probes,
/// assigned by input index, put arguments on cuts at arbitrary points and
/// made the verdict depend on the parameters' declaration order; at real
/// inputs the plane takes exact arithmetic's side of a cut by construction
/// (`symjit_plane::canonical_cut_row`, M-SM MS-MASTERS: before it, SymJIT's
/// negated real had a -0 imaginary part where Symbolica's evaluator has +0,
/// `sqrt(-x)` at x > 0: -i sqrt(x) against +i sqrt(x)).
/// The rows run together, then each in a call of its own, as a batch of
/// equal rows runs them: a SIMD block of equal lanes (the padding copies
/// the last row) runs SymJIT's SIMD code, which a block whose lanes take
/// different branches replays in scalar code. CM05's parameter program gave
/// NaN in SIMD only (M-SM MS-MASTERS, DESIGN risk 13).
#[cfg(feature = "python-generation-bridge")]
fn verify_plane(
    plane: &[u8],
    evaluator: &mut RowEvaluator<Complex<f64>>,
    shape: (usize, usize),
    real_points: &[Vec<f64>],
) -> RusticolResult<Option<PlaneMismatch>> {
    const OFF_AXIS: usize = 2;
    let (inputs, outputs) = shape;
    let rows = OFF_AXIS + real_points.len();
    let mut values = off_axis_probes(inputs, OFF_AXIS);
    for point in real_points {
        values.extend(point.iter().map(|&x| Complex::new(x, 0.0)));
    }
    let mut expected = vec![Complex::new(0.0, 0.0); rows * outputs];
    evaluator
        .evaluate_batch(&values, &mut expected, rows)
        .map_err(|e| invalid(format!("plane check: {e}")))?;
    // One load (one compilation) for every call, as the runtime's kernel.
    let mut kernel = BinaryPlane::load(plane, shape)?;
    let mut got = vec![Complex::new(0.0, 0.0); rows * outputs];
    kernel.evaluate(&values, &mut got, rows)?;
    let mixed = first_mismatch(&expected, &got, outputs).map(|mut mismatch| {
        if let PlaneProbe::Row { row, real_axis, .. } = &mut mismatch.probe {
            if *row >= OFF_AXIS {
                *row -= OFF_AXIS;
                *real_axis = true;
            }
        }
        mismatch
    });
    if mixed.is_some() {
        return Ok(mixed);
    }
    let scales = output_scales(&expected, outputs);
    let mut got = vec![Complex::new(0.0, 0.0); outputs];
    for row in 0..rows {
        kernel.evaluate(&values[row * inputs..][..inputs], &mut got, 1)?;
        if let Some(mut mismatch) = first_mismatch_at(
            &expected[row * outputs..][..outputs],
            &got,
            outputs,
            &scales,
        ) {
            if let PlaneProbe::Row {
                row: probe,
                real_axis,
                ..
            } = &mut mismatch.probe
            {
                *real_axis = row >= OFF_AXIS;
                *probe = if row >= OFF_AXIS { row - OFF_AXIS } else { row };
            }
            return Ok(Some(mismatch));
        }
    }
    Ok(None)
}

/// `rows` rows of `inputs` complex probe values off the real axis: real parts
/// 0.5 + frac(k / phi) and imaginary parts 0.25 + 0.5 frac(k / rho) (phi the
/// golden ratio, rho the plastic number: a two-dimensional low-discrepancy
/// sequence, every value distinct), positive in even rows and negative in
/// odd rows (both half-planes).
#[cfg(any(test, feature = "python-generation-bridge"))]
fn off_axis_probes(inputs: usize, rows: usize) -> Vec<Complex<f64>> {
    (0..rows * inputs)
        .map(|k| {
            let n = (k + 1) as f64;
            let sign = if (k / inputs.max(1)) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            Complex::new(
                0.5 + (0.618_033_988_749_894_8 * n).fract(),
                sign * (0.25 + 0.5 * (0.754_877_666_246_692_7 * n).fract()),
            )
        })
        .collect()
}

/// The first value where `got` (the plane application's rows) and `expected`
/// (the evaluator's) disagree beyond rounding, row-major over `outputs`
/// complex outputs per row: a part agrees bitwise, both NaN, within 1e-6 of
/// itself, or within 1e-12 of its output's scale (the largest finite part of
/// that output over the rows: a part that cancels to rounding, e.g. the zero
/// imaginary part of a real coupling, against its output's size, and a small
/// output not against a large one's).
#[cfg(any(test, feature = "python-generation-bridge"))]
fn first_mismatch(
    expected: &[Complex<f64>],
    got: &[Complex<f64>],
    outputs: usize,
) -> Option<PlaneMismatch> {
    first_mismatch_at(expected, got, outputs, &output_scales(expected, outputs))
}

/// Per output the largest finite part of `expected` (row-major over
/// `outputs` complex outputs per row): [`first_mismatch`]'s scales.
#[cfg(any(test, feature = "python-generation-bridge"))]
fn output_scales(expected: &[Complex<f64>], outputs: usize) -> Vec<f64> {
    let width = outputs.max(1);
    let mut scales = vec![0.0_f64; width];
    for (index, z) in expected.iter().enumerate() {
        for x in [z.re, z.im] {
            if x.is_finite() {
                scales[index % width] = scales[index % width].max(x.abs());
            }
        }
    }
    scales
}

/// [`first_mismatch`] with given per-output `scales` (the plane check's
/// single-row SIMD calls take those of all its rows, so a part that cancels
/// to rounding in one row is measured against its output's size).
#[cfg(any(test, feature = "python-generation-bridge"))]
fn first_mismatch_at(
    expected: &[Complex<f64>],
    got: &[Complex<f64>],
    outputs: usize,
    scales: &[f64],
) -> Option<PlaneMismatch> {
    let parts = |values: &[Complex<f64>]| -> Vec<f64> {
        values.iter().flat_map(|z| [z.re, z.im]).collect()
    };
    let width = outputs.max(1);
    let (expected, got) = (parts(expected), parts(got));
    for (index, (&e, &g)) in expected.iter().zip(&got).enumerate() {
        let scale = scales[(index / 2) % width];
        let agree = e.to_bits() == g.to_bits()
            || (e.is_nan() && g.is_nan())
            || (e - g).abs() <= 1e-6 * e.abs()
            || (e - g).abs() <= 1e-12 * scale;
        if !agree {
            let value = index / 2;
            return Some(PlaneMismatch {
                output: value % outputs.max(1),
                probe: PlaneProbe::Row {
                    row: value / outputs.max(1),
                    real_axis: false,
                    imaginary: index % 2 == 1,
                    plane: g,
                    exact: e,
                },
            });
        }
    }
    None
}

/// The binary64 rows of a plane application (`compile_plane_application_checked`)
/// through the production loader, row-major: a cold-path check of an export
/// against its exact evaluator.
#[cfg(feature = "python-generation-bridge")]
pub fn evaluate_plane_application(
    plane: &[u8],
    shape: (usize, usize),
    inputs: &[Complex<f64>],
    rows: usize,
) -> RusticolResult<Vec<Complex<f64>>> {
    let mut kernel = BinaryPlane::load(plane, shape)?;
    let mut outputs = vec![Complex::new(0.0, 0.0); rows * shape.1];
    kernel.evaluate(inputs, &mut outputs, rows)?;
    Ok(outputs)
}

/// The binary64 rows of a saved exact evaluator (Symbolica's evaluation of
/// the state), row-major: the reference of `evaluate_plane_application`.
#[cfg(feature = "python-generation-bridge")]
pub fn evaluate_exact_state(
    saved: &[u8],
    inputs: &[Complex<f64>],
    rows: usize,
) -> RusticolResult<Vec<Complex<f64>>> {
    let mut kernel = exact_kernel(saved, &0.0_f64)?;
    let mut outputs = vec![Complex::new(0.0, 0.0); rows * kernel.output_len()];
    let _unlock = crate::licence::unlock();
    kernel
        .evaluate_batch(inputs, &mut outputs, rows)
        .map_err(invalid)?;
    Ok(outputs)
}

fn invalid(message: impl Into<String>) -> RusticolError {
    RusticolError::compatibility(format!("loop v2 trees: {}", message.into()))
}

/// [`TreeProgram::bind`]'s refusal of a batch in which a counterterm
/// coupling's diagnostic is not finite at some point's mu_R^2 in the carrier
/// (e.g. `mu_r2 = 1e-400` underflows in binary64). It depends on the scale,
/// so a caller may re-run the batch per scale ([`is_nonfinite_counterterm`];
/// the Python runtimes' `isolate_scale_failures`).
pub fn nonfinite_counterterm() -> RusticolError {
    invalid(
        "a counterterm coupling's diagnostic is not finite (a model helper \
         function was evaluated outside its domain)",
    )
}

/// Whether `error` is [`nonfinite_counterterm`]'s refusal (its kind and
/// text, built in that one place).
pub fn is_nonfinite_counterterm(error: &RusticolError) -> bool {
    *error == nonfinite_counterterm()
}

fn require(condition: bool, message: &str) -> RusticolResult<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

fn exact(value: &str) -> RusticolResult<Rational> {
    parse_rational(value).map_err(|error| invalid(error.message()))
}

/// The key of the complex-mass master refusal (M-SM MS-MASTERS).
pub const COMPLEX_MASS_MASTER: &str = "complex-mass-master";
/// The smallest |Im m²| / Re m² a complex pole mass may take at a batch's
/// parameters in a carrier that guards it
/// ([`TreeCarrier::COMPLEX_MASS_MASTER_GUARD`]).
pub const COMPLEX_MASS_MASTER_RATIO: f64 = 1e-150;

/// The complex-mass master guard (M-SM MS-MASTERS) on a pole mass's square
/// `re + i im` (plan mass `index`) at a batch's parameters: refused, as a
/// model-parameter error naming `complex-mass-master`, when
/// `0 < |im| < 1e-150 re`. Only double-double calls it
/// ([`TreeCarrier::COMPLEX_MASS_MASTER_GUARD`]): its C0 turned non-finite
/// there (CM01 at 1e-155, 1e-160 and 1e-300 of the masses, intermittently),
/// while binary64 and arbitrary precision equal the zero-width value. A
/// deliberate refusal of unphysical widths, with no upstream track (no CM
/// row reaches it). An exactly real pole mass (`im = 0`, a zero width) is
/// the real-mass limit and passes.
fn require_complex_mass_master(index: usize, re: &Rational, im: &Rational) -> RusticolResult<()> {
    if im.is_zero() || re.is_zero() {
        return Ok(());
    }
    let ratio = (im.abs() / re.abs()).to_f64();
    if ratio >= COMPLEX_MASS_MASTER_RATIO {
        return Ok(());
    }
    let (re64, im64) = (re.to_f64(), im.to_f64());
    Err(RusticolError::model_parameter(format!(
        "{COMPLEX_MASS_MASTER}: the complex pole mass m = {:.6} (m^2 = {re64:e} \
         {im64:+e} i; loop mass {index}) has |Im m^2| / Re m^2 = {ratio:e} at \
         these model parameters, below 1e-150: its width is below 1e-150 of \
         the mass, where the double-double complex-mass master integrals are \
         unreliable. Instead: evaluate in binary64 or arbitrary precision, give \
         that width at least 1e-150 of its mass, or zero",
        re64.abs().sqrt()
    )))
}

// ------------------------------------------------------------------ file form

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TreeFile {
    schema: u32,
    legs: usize,
    initial: Vec<bool>,
    state_size: usize,
    model_offset: usize,
    model_count: usize,
    /// (absolute component start, leg mask; bit i = label i + 1).
    momentum_slots: Vec<(usize, u64)>,
    source_fill: serde_json::Value,
    /// The interaction program: its kernels' saved evaluators follow in
    /// order, vertex kernels then propagator kernels. (This and the other
    /// defaulted parts are sections of a binary tree program, `binary`.)
    #[serde(default)]
    interactions: InteractionFile,
    /// (state component start, dimension, Wick sign) per plan block row.
    #[serde(default)]
    block_rows: Vec<(usize, usize, i32)>,
    /// Further (plan block row, state component start, Wick sign) terms of
    /// rows whose block current the tree engine splits into several trees
    /// (by flavour flow): each adds its current to the row, in order.
    #[serde(default)]
    block_row_terms: Vec<(usize, usize, i32)>,
    #[serde(default)]
    born: BornFile,
    parameters: ParameterFile,
    /// The counterterm and external-field components (none: Born and bare
    /// virtual only).
    counterterms: Option<CountertermFile>,
    /// The counterterm program of the tree recursion (WP2.2), a second
    /// interaction program on a state of its own; its kernels' saved
    /// evaluators follow the trees'. Closure blocks at or past `offset` (the
    /// trees' state size) read its state.
    #[serde(default)]
    counterterm_trees: Option<CountertermTreesFile>,
    /// Kernel input layouts of the closure terms: ("current", slot,
    /// component) or ("momentum", slot, mu).
    #[serde(default)]
    layouts: Vec<Vec<(String, usize, usize)>>,
    /// Colour weights of the closure terms: (re, im, sqrt(2) power p), the
    /// weight times 2^(-p/2).
    #[serde(default)]
    weights: Vec<(String, String, i32)>,
}

/// The parameter program: one saved exact evaluator (the program's last
/// saved evaluator) from the external parameters (real, in `names` order)
/// to complex outputs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ParameterFile {
    names: Vec<String>,
    /// Exact default value per external parameter (decimal or fraction).
    defaults: Vec<String>,
    outputs: usize,
    /// Per tree-program model parameter: ("input", external index, false)
    /// or ("output", output index, imaginary part).
    model: Vec<(String, usize, bool)>,
    /// The same per model parameter of the counterterm program.
    #[serde(default)]
    counterterm_model: Vec<(String, usize, bool)>,
    /// Output index per Born coupling slot.
    couplings: Vec<usize>,
    /// Output index per counterterm or field coupling slot (may depend on
    /// the renormalisation scale).
    counterterm_couplings: Vec<usize>,
    /// Outputs that must be finite (active diagnostics of the scalar
    /// library's helper functions).
    finite: Vec<usize>,
    /// Output index per plan kernel constant.
    constants: Vec<usize>,
    /// Outputs that must be real and positive (bases a fractional power
    /// was distributed over).
    positive: Vec<usize>,
    /// (PDG code, external index) of every massive external particle.
    masses: Vec<(i32, usize)>,
    /// (PDG code, output index) of every massive external particle whose
    /// mass is a derived model parameter (e.g. loop_sm's MW): a carrier
    /// value of the program, real and positive (also in `positive`). Its
    /// legs are bound like an exact mass's, to the square of the carrier
    /// value's exact rational (the value its sources take; DESIGN §11.1).
    #[serde(default)]
    derived_masses: Vec<(i32, usize)>,
    /// Per plan mass (squared): the external index of its mass parameter,
    /// `["output", o]` for a derived mass parameter (output `o`, real and
    /// positive, also in `positive`; bound as `derived_masses` are),
    /// `["complex", o]` for a complex one (a complex-mass scheme's pole mass:
    /// output `o`, bound to the square of its carrier value's exact complex
    /// rational, `BoundParameters::masses_imaginary`), or none (massless).
    plan_masses: Vec<Option<MassFile>>,
    /// The renormalisation scale's parameter, if the program reads it:
    /// sqrt(mu_R^2) of each point.
    scale: Option<usize>,
    /// Every output that depends on the scale's parameter, with its name
    /// (generation's structural analysis, `native_trees._scale_outputs`;
    /// empty without a scale input). Absent in an artifact written before
    /// the analysis: its batches are then checked per point.
    #[serde(default)]
    scale_outputs: Option<Vec<(usize, String)>>,
    /// The on-shell external photons of an electroweak request (WP3.2
    /// EWI-6b, the alpha(0) convention): the output index of
    /// alpha(0) / alpha (real and positive, also in `positive`) and the
    /// photons' 1-based leg labels. Every source of those legs, spin and
    /// loop-side sources included, takes sqrt(alpha(0) / alpha) in the
    /// trees and the counterterm program, so the Born, the loops, the
    /// counterterm kets and the field insertions carry (alpha(0) / alpha)^n
    /// and the average stays the slice's. Written only when present: an
    /// older native refuses the record (unknown field).
    #[serde(default)]
    photons: Option<(usize, Vec<usize>)>,
    /// The branch guards of the lowered counterterms the request reads
    /// (`guards`, refusal `counterterm-parameter-branch`): written only when
    /// present (an older native refuses the record, unknown field, instead
    /// of serving a point on the wrong branch).
    #[serde(default)]
    counterterm_guards: Option<guards::GuardsFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CountertermTreesFile {
    /// The trees' state size: closure block starts at or past it are in
    /// this program's state.
    offset: usize,
    state_size: usize,
    model_offset: usize,
    model_count: usize,
    momentum_slots: Vec<(usize, u64)>,
    source_fill: serde_json::Value,
    /// The slot table: (pseudo-order, component, epsilon power, N_c grade)
    /// per counterterm slot (`native_trees.counterterm_slots`).
    slots: Vec<(String, String, i32, i32)>,
    interactions: InteractionFile,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct InteractionFile {
    /// (inputs, outputs, model parameters) per vertex kernel: inputs
    /// `[left, right, p_left, p_right, model]`, `model` the listed model
    /// parameters (indices into the state's model block, increasing).
    kernels: Vec<(usize, usize, Vec<usize>)>,
    /// (inputs, outputs, model parameters) per propagator kernel: inputs
    /// `[value, p, model]`.
    propagators: Vec<(usize, usize, Vec<usize>)>,
    /// The steps (empty where a binary section holds them, `binary`).
    #[serde(default)]
    steps: Vec<StepFile>,
    /// A counterterm program's slot sets (indices into its slot table,
    /// `CountertermTreesFile::slots`); each step's `accumulator_masks` index
    /// them. Absent for the trees.
    #[serde(default)]
    masks: Vec<Vec<usize>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepFile {
    /// (kernel, left start, left dimension, right start, right dimension,
    /// left momentum start, right momentum start, accumulator, weight re,
    /// weight im).
    #[allow(clippy::type_complexity)]
    interactions: Vec<(
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        String,
        String,
    )>,
    /// Dimension of each accumulator (one per output current).
    accumulators: Vec<usize>,
    /// (accumulator, propagator or -1 to copy, momentum start, state start,
    /// dimension).
    outputs: Vec<(usize, i64, usize, usize, usize)>,
    /// Per accumulator the slot set (`InteractionFile::masks`) its result
    /// current reaches (a counterterm program; empty for the trees): an
    /// evaluation skips the interactions and outputs of the currents that
    /// reach no slot it computes (finite-only: no slot of epsilon power 0).
    #[serde(default)]
    accumulator_masks: Vec<usize>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct BornFile {
    rows: usize,
    components: usize,
    /// Per plan Born component its index in `components` (none: zero).
    plan_components: Vec<Option<usize>>,
    /// Per closure block, per Born row its state component start.
    blocks: Vec<Vec<Option<usize>>>,
    couplings: usize,
    /// (Empty where a binary section holds them, `binary`.)
    #[serde(default)]
    terms: Vec<TermFile>,
    /// Per amplitude (basis element, Born order): (component, exact factor).
    amplitudes: Vec<Vec<(usize, String)>>,
    /// Born orders per amplitude row: amplitude = basis * orders + order.
    orders: usize,
    /// Per squared Born order its (left, right) Born-order pairs.
    squared: Vec<Vec<(usize, usize)>>,
    /// Per squared Born order the metric over Born components, (squared
    /// order, component, component, re, im): the exact Gram cell times N_c
    /// to the components' powers at N_c = 3, the powers a leading or
    /// next-to-leading colour projection keeps (sparse; none: no |A0|²).
    metric: Option<Vec<MetricFileCell>>,
    average: String,
}

/// A Born metric cell as stored: (squared order, component, component, re,
/// im), the parts exact decimal strings.
type MetricFileCell = (usize, usize, usize, String, String);

/// A Born metric cell: (squared order, component, component, [re, im]).
type MetricCell = (usize, usize, usize, [Rational; 2]);

/// The counterterm closure and the interferences of the counterterm and
/// external-field components (`native_trees._counterterm_program`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CountertermFile {
    couplings: usize,
    /// Epsilon power of each coupling slot.
    coupling_powers: Vec<i32>,
    /// (ket tensor, vector, N_c power) per ket component.
    ket: Vec<(usize, usize, i32)>,
    vectors: usize,
    /// Ket tensors (the Born basis first).
    tensors: usize,
    /// (basis element, ket tensor, N_c power, re, im): exact overlaps
    /// (empty where a binary section holds them as a table, `binary`).
    #[serde(default)]
    cells: Vec<(usize, usize, i32, String, String)>,
    /// (basis element, Born order, N_c power) per Born component.
    born: Vec<(usize, usize, i32)>,
    /// Counterterm closure terms: contributions (coupling slot, ket
    /// component, weight re, weight im, sqrt(2) power).
    /// (Empty where a binary section holds them, `binary`.)
    #[serde(default)]
    terms: Vec<TermFile>,
    /// (kind "vector" or "born", bra Born order, vector or ket Born order,
    /// coupling slot, N_c grade, output, sector degree).
    #[allow(clippy::type_complexity)]
    entries: Vec<(String, usize, usize, Option<usize>, i32, usize, Option<i32>)>,
    /// Epsilon power per output.
    outputs: Vec<i32>,
    /// Kept N_c powers below the degree: none (full colour), 0 or 2.
    depth: Option<i32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TermFile {
    kernel: usize,
    /// The term's kernel input layout (`TreeFile::layouts`).
    layout: usize,
    /// Closure block of each slot.
    blocks: Vec<usize>,
    /// Leg mask of each slot.
    masks: Vec<u64>,
    sign: i32,
    /// (coupling, component, colour weight): the term adds coupling *
    /// weight * value to the component (`TreeFile::weights`).
    contributions: Vec<(usize, usize, usize)>,
}

// ------------------------------------------------------------ program form

#[derive(Clone, Copy, Debug)]
pub(super) enum TermInput {
    Current { slot: usize, component: usize },
    Momentum { slot: usize, mu: usize },
}

/// One interaction of the interaction program: state components and
/// accumulator offsets as `u32` (M-FINAL MF-8G-2 item 4: a counterterm
/// program has millions; the loader refuses a program whose state or
/// accumulator row does not fit).
pub(super) struct Edge {
    pub(super) left: u32,
    pub(super) left_dimension: u32,
    pub(super) right: u32,
    pub(super) right_dimension: u32,
    pub(super) left_momentum: u32,
    pub(super) right_momentum: u32,
    /// Offset of the result's accumulator in the step's accumulator row.
    pub(super) accumulator: u32,
    /// The exact weight: an index into the program's distinct weights
    /// (`Interactions::weights`; M-FINAL MF-8G-2 item 4).
    pub(super) weight: u32,
    /// Whether only epsilon-pole terms read its result.
    pub(super) pole: bool,
}

/// One runtime stage of the interaction program.
pub(super) struct Step {
    /// Per vertex kernel the interactions it evaluates.
    pub(super) groups: Vec<(usize, Vec<Edge>)>,
    /// Accumulator components per point.
    pub(super) width: usize,
    /// (accumulator offset, propagator, momentum start, state start,
    /// dimension, only epsilon-pole terms read it).
    pub(super) outputs: Vec<(usize, Option<usize>, usize, usize, usize, bool)>,
    /// Its interactions by accumulator (`parallel_step`), formed on first
    /// use (None: an interaction adds to no output's accumulator).
    index: std::sync::OnceLock<Option<StepIndex>>,
    /// Whether a propagator of its outputs reads a component one of its
    /// outputs writes (`propagators_read_outputs` on every output), formed on
    /// first use: false lets every subset of its outputs run their
    /// propagators before any output is written.
    own_reads: std::sync::OnceLock<bool>,
    /// Per kernel group, when two of its interactions make the same kernel
    /// call (`CallKey`), the call of each interaction ([`CallIds`]), formed
    /// on first use: the plane path then evaluates each distinct call once
    /// (`plane_interactions`); None when every call is distinct.
    calls: std::sync::OnceLock<Vec<Option<CallIds>>>,
}

/// The kernel calls of a kernel group's interactions: per interaction the
/// number of its call (`CallKey`, exactly equal keys only), numbered in
/// order of first occurrence, and the number of distinct calls.
pub(super) struct CallIds {
    ids: Vec<u32>,
    distinct: usize,
}

impl CallIds {
    /// The calls of `edges`, or None when every call is distinct.
    pub(super) fn of(edges: &[Edge]) -> Option<Self> {
        let mut seen: HashMap<CallKey, u32> = HashMap::with_capacity(edges.len());
        let ids: Vec<u32> = edges
            .iter()
            .map(|edge| {
                let next = u32::try_from(seen.len()).expect("a group's calls fit u32");
                *seen.entry(CallKey::of(edge)).or_insert(next)
            })
            .collect();
        (seen.len() < edges.len()).then(|| Self {
            ids,
            distinct: seen.len(),
        })
    }
}

impl Step {
    /// The calls of kernel group `g` when it repeats a kernel call
    /// (`Step::calls`).
    fn group_calls(&self, g: usize) -> Option<&CallIds> {
        self.calls.get_or_init(|| {
            self.groups
                .iter()
                .map(|(_, edges)| CallIds::of(edges))
                .collect()
        })[g]
            .as_ref()
    }
}

/// A step's interactions by the accumulator they add to (`parallel_step`):
/// per accumulator offset of its outputs (ascending) a unit holding that
/// offset's outputs and the (kernel group, interaction) pairs adding to it,
/// in the step's order.
struct StepIndex {
    units: Vec<Unit>,
    /// Per kernel group the narrowest span of the units it adds to.
    group_spans: Vec<usize>,
}

struct Unit {
    /// Accumulator components up to the next unit's (or the row's end).
    span: usize,
    outputs: Vec<usize>,
    edges: Vec<(u32, u32)>,
}

impl StepIndex {
    fn of(step: &Step) -> Option<Self> {
        let mut offsets: Vec<usize> = step.outputs.iter().map(|output| output.0).collect();
        offsets.sort_unstable();
        offsets.dedup();
        let mut units: Vec<Unit> = offsets
            .iter()
            .enumerate()
            .map(|(k, &accumulator)| Unit {
                span: offsets.get(k + 1).copied().unwrap_or(step.width) - accumulator,
                outputs: Vec::new(),
                edges: Vec::new(),
            })
            .collect();
        for (o, output) in step.outputs.iter().enumerate() {
            let unit = offsets.binary_search(&output.0).ok()?;
            units[unit].outputs.push(o);
        }
        let mut group_spans = vec![usize::MAX; step.groups.len()];
        for (g, (_, edges)) in step.groups.iter().enumerate() {
            for (e, edge) in edges.iter().enumerate() {
                let unit = offsets.binary_search(&(edge.accumulator as usize)).ok()?;
                units[unit].edges.push((g as u32, e as u32));
                group_spans[g] = group_spans[g].min(units[unit].span);
            }
        }
        Some(Self { units, group_spans })
    }
}

pub(super) struct Interactions {
    /// Saved exact evaluators: vertex kernels, then propagator kernels.
    pub(super) saved: Vec<Vec<u8>>,
    /// Per kernel (vertex kernels, then propagator kernels) the model
    /// parameters it reads: indices into the state's model block, so
    /// state components `model_offset + index` (tree schema 3). No kernel
    /// reads the whole block.
    pub(super) models: Vec<Vec<usize>>,
    /// Their binary64 plane applications, in the same order (none: binary64
    /// runs the exact states).
    pub(super) planes: Option<Vec<Vec<u8>>>,
    /// (inputs, outputs) of each kernel, in the same order.
    pub(super) shapes: Vec<(usize, usize)>,
    pub(super) steps: Vec<Step>,
    /// The distinct exact interaction weights the edges index (a program
    /// has a handful; each edge holds four bytes instead of two rationals).
    pub(super) weights: Vec<[Rational; 2]>,
}

/// The state of an interaction program: its size and model parameters.
#[derive(Clone, Copy)]
pub(super) struct StateLayout {
    pub(super) size: usize,
    /// The model block: state components `model_offset ..
    /// model_offset + model_block`, filled per point. Kernels read the
    /// subsets `Interactions::models` of it (schema 3; the field was
    /// `model_count` while every kernel read the whole block).
    pub(super) model_offset: usize,
    pub(super) model_block: usize,
}

/// The counterterm program (`CountertermTreesFile`).
pub(super) struct CountertermTrees {
    pub(super) layout: StateLayout,
    pub(super) momentum_slots: Vec<(usize, u64)>,
    pub(super) sources: SchemaSources,
    pub(super) interactions: Interactions,
}

pub(super) struct Term {
    pub(super) kernel: usize,
    pub(super) layout: usize,
    pub(super) blocks: Vec<usize>,
    /// Per slot its leg mask's index in the program's `masks`.
    pub(super) masks: Vec<usize>,
    pub(super) sign: i32,
    /// (coupling, component, colour weight).
    pub(super) contributions: Vec<(usize, usize, usize)>,
}

/// The shared tables of the closure terms.
struct Closures<'a> {
    /// Per layout its inputs and the number of slots it reads.
    layouts: &'a [(Vec<TermInput>, usize)],
    weights: usize,
    masks: &'a mut BTreeMap<u64, usize>,
}

/// Where a tree-program model parameter comes from.
#[derive(Clone, Copy, Debug)]
enum ModelSource {
    Input(usize),
    Output { index: usize, imaginary: bool },
}

/// A plan mass's source in the record (`ParameterFile::plan_masses`):
/// `["output", o]` or `["complex", o]` (the kind is checked on loading).
#[derive(Deserialize)]
#[serde(untagged)]
enum MassFile {
    Input(usize),
    Output(String, usize),
}

/// A plan mass's source: an external parameter (exact) or a parameter
/// program output (a derived mass, the exact value of its carrier: real and
/// positive, or complex).
#[derive(Clone, Copy)]
enum MassSource {
    Input(usize),
    Output(usize),
    Complex(usize),
}

struct Parameters {
    names: Vec<String>,
    defaults: Vec<Rational>,
    saved: Vec<u8>,
    /// The binary64 plane application of the program (none: binary64 runs
    /// the exact state).
    plane: Option<Vec<u8>>,
    outputs: usize,
    model: Vec<ModelSource>,
    counterterm_model: Vec<ModelSource>,
    couplings: Vec<usize>,
    counterterm_couplings: Vec<usize>,
    finite: Vec<usize>,
    constants: Vec<usize>,
    positive: Vec<usize>,
    masses: Vec<(i32, usize)>,
    derived_masses: Vec<(i32, usize)>,
    plan_masses: Vec<Option<MassSource>>,
    scale: Option<usize>,
    scale_outputs: Option<Vec<(usize, String)>>,
    /// `ParameterFile::photons`.
    photons: Option<(usize, Vec<usize>)>,
    /// `ParameterFile::counterterm_guards`.
    guards: Option<guards::Guards>,
}

impl Parameters {
    /// `TreeProgram::scale_dependent_shared`.
    fn scale_dependent_shared(&self) -> Option<Vec<&str>> {
        let program = self;
        let dependent = program.scale_outputs.as_ref()?;
        let shared: BTreeSet<usize> = program
            .couplings
            .iter()
            .chain(&program.constants)
            .chain(program.derived_masses.iter().map(|(_, o)| o))
            .chain(program.plan_masses.iter().filter_map(|mass| match mass {
                Some(MassSource::Output(o) | MassSource::Complex(o)) => Some(o),
                _ => None,
            }))
            .copied()
            .collect();
        Some(
            dependent
                .iter()
                .filter(|(o, _)| shared.contains(o))
                .map(|(_, name)| name.as_str())
                .collect(),
        )
    }
}

/// The counterterm closure of a program and its interferences.
pub(super) struct Counterterms {
    pub(super) couplings: usize,
    /// Per coupling slot: whether it is the epsilon^0 coefficient.
    pub(super) finite_slot: Vec<bool>,
    pub(super) components: usize,
    pub(super) terms: Vec<Term>,
    pub(super) interference: Interference,
    /// The interference layout observable columns share
    /// (`TreeProgram::set_columns`): Born components, ket components, ket
    /// vectors and tensors, Born orders, the projection depth.
    layout: InterferenceLayout,
    /// Deduplicated, factored-DAG closure plan built lazily on first use.
    closure_plan: std::sync::OnceLock<ClosurePlan>,
}

struct InterferenceLayout {
    born: Vec<(usize, usize, i32)>,
    ket: Vec<(usize, usize, i32)>,
    vectors: usize,
    tensors: usize,
    basis: usize,
    orders: usize,
    depth: Option<i32>,
}

/// One observable column of a process (`loops/v2/native_observables.py`):
/// its Born and counterterm/field interferences over the Born basis and the
/// ket tensors with its own metric (a colour history's operator) and
/// degrees, the swapped metric of a directed history, and the Born rows and
/// bra basis elements it keeps (helicity-resolved columns). Columns with the
/// same entries and metric share one interference (`Columns::programs`).
struct Column {
    direct: usize,
    swapped: Option<usize>,
    /// Outputs `0 .. born_outputs` are Born interferences (per squared Born
    /// order, the direct metric only); the others counterterm and field
    /// outputs (direct plus the conjugate swapped value, or twice the real
    /// part of the direct one without a swapped metric).
    born_outputs: usize,
    rows: Option<Vec<bool>>,
    basis: Option<Vec<bool>>,
}

/// The spin-source slots of one interaction program's state: per
/// (1-based) leg label its vector source slots with the source's crossing
/// phase (`correlated_exact._fill_correlated_sources`).
type SourceSlots = BTreeMap<usize, Vec<(usize, [Rational; 2])>>;

/// The observable columns of a process (`TreeProgram::set_columns`).
pub struct Columns {
    /// The distinct interferences (entries and metric) of the columns.
    programs: Vec<Interference>,
    columns: Vec<Column>,
    /// Spin-source slots of the trees' state and the counterterm program's.
    trees: SourceSlots,
    counterterms: SourceSlots,
}

/// The overlap cells of one colour metric: its distinct cells (per N_c
/// power, re, im) and, per ket tensor and Born basis element, the index of
/// its cell (`native_observables._Metrics`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CellsFile {
    values: Vec<Vec<(i32, String, String)>>,
    ids: Vec<Vec<u32>>,
}

/// One interference program of the columns: its entries (kind, bra Born
/// order, vector or Born order, coupling slot, N_c grade, output, degree),
/// the epsilon power of each output and the number of Born outputs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ColumnProgramFile {
    #[allow(clippy::type_complexity)]
    entries: Vec<(String, usize, usize, Option<usize>, i32, usize, Option<i32>)>,
    outputs: Vec<i32>,
    born_outputs: usize,
}

/// One column: its program, its direct and (directed histories) swapped
/// metric (indices into `ColumnsFile::cells`, whose None entry is the Born
/// metric of the counterterm interference itself), the Born rows and bra
/// basis elements it keeps (None: all).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ColumnFile {
    program: usize,
    cells: usize,
    swapped: Option<usize>,
    rows: Option<Vec<usize>>,
    basis: Option<Vec<usize>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ColumnsFile {
    cells: Vec<Option<CellsFile>>,
    programs: Vec<ColumnProgramFile>,
    columns: Vec<ColumnFile>,
    /// (leg label, state component start, phase re, phase im) per vector
    /// source slot of the trees' state and of the counterterm program's.
    trees: Vec<(usize, usize, String, String)>,
    counterterms: Vec<(usize, usize, String, String)>,
}

/// The spin sources of one point: per (1-based) leg label a literal complex
/// four-vector replacing the leg's wavefunction in the trees and the
/// counterterm program, the Born rows the point keeps (a source leg's fixed
/// helicity row, or an evaluation-time selection's rows; `None`: every row)
/// and the bra Born basis elements its observable columns keep (an
/// evaluation-time selection's flows, on top of each column's own; `None`:
/// every element; the ket is never masked).
pub struct PointSources<T> {
    pub vectors: Vec<(usize, [Complex<T>; 4])>,
    pub rows: Option<Vec<bool>>,
    pub basis: Option<Vec<bool>>,
}

/// The loop-side sources of one point (`TreeProgram::inputs_loop_side`):
/// per (1-based) vector leg label a literal complex four-vector replacing the
/// leg's wavefunction in the loop side's trees and counterterm program only
/// (empty: the point's loop side is its physical one).
pub type LoopSources<T> = Vec<(usize, [Complex<T>; 4])>;

/// A loaded tree program (one process, any carrier).
pub struct TreeProgram {
    pub(super) legs: usize,
    pub(super) initial: Vec<bool>,
    pub(super) state_size: usize,
    pub(super) model_offset: usize,
    pub(super) model_count: usize,
    pub(super) momentum_slots: Vec<(usize, u64)>,
    pub(super) sources: SchemaSources,
    pub(super) interactions: Interactions,
    pub(super) block_rows: Vec<(usize, usize, i32)>,
    /// `TreeFile::block_row_terms` and each block row's offset in a point's
    /// rows.
    pub(super) block_row_terms: Vec<(usize, usize, i32)>,
    block_row_offsets: Vec<usize>,
    pub(super) rows: usize,
    pub(super) components: usize,
    pub(super) plan_components: Vec<Option<usize>>,
    pub(super) blocks: Vec<Vec<Option<usize>>>,
    pub(super) couplings: usize,
    pub(super) terms: Vec<Term>,
    squared: Vec<Vec<(usize, usize)>>,
    pub(super) metric: Option<Vec<MetricCell>>,
    average: Rational,
    parameters: Parameters,
    pub(super) counterterms: Option<Counterterms>,
    pub(super) counterterm_trees: Option<CountertermTrees>,
    /// Observable columns (`set_columns`), formed per point when set.
    columns: Option<Columns>,
    /// The leg masks of the closure terms' slots.
    pub(super) masks: Vec<u64>,
    /// The closure terms' kernel input layouts.
    pub(super) layouts: Vec<Vec<TermInput>>,
    /// The closure terms' colour weights and their sqrt(2) powers.
    pub(super) weights: Vec<([Rational; 2], i32)>,
    /// The rows the plan's columns keep and the block rows its kept links
    /// read, when they restrict them (`rows::Restriction`): applied by
    /// `set_columns` (observable columns), or at load in amplitude mode.
    restriction: Option<rows::Restriction>,
    /// The Born rows the root closures evaluate (none: every row; set by
    /// the row restriction, `rows`).
    closure_rows: Option<Vec<bool>>,
    /// Deduplicated, factored-DAG Born closure plan built lazily on first use.
    closure_plan: std::sync::OnceLock<ClosurePlan>,
    /// The relabelling of the stored program's state components to the
    /// compacted states (`compact::SlotMap`; trees, counterterm program),
    /// for references that arrive later in the stored numbering
    /// (observable columns' spin-source slots). None: not compacted.
    slot_maps: Option<(compact::SlotMap, Option<compact::SlotMap>)>,
}

/// The parameter-only inputs of one batch.
pub struct TreeBatch<T> {
    /// Per point the model parameter values in the schema's order (real
    /// carrier values; the renormalisation scale may change per point).
    pub model: Vec<Vec<T>>,
    /// Exact masses of massive external particles by PDG code.
    pub masses: BTreeMap<i32, Rational>,
    /// Carrier masses of massive external particles whose mass is a derived
    /// model parameter, by PDG code (the parameter program's outputs).
    pub derived_masses: BTreeMap<i32, T>,
    /// Couplings per (name, N_c grade) slot.
    pub couplings: Vec<Complex<T>>,
    /// Per point the counterterm and field couplings per (name, epsilon
    /// power, N_c grade) slot.
    pub counterterm_couplings: Vec<Vec<Complex<T>>>,
    /// Per point the counterterm program's model parameter values.
    pub counterterm_model: Vec<Vec<T>>,
    /// Per point the source scale sqrt(alpha(0) / alpha) of the on-shell
    /// external photons (`ParameterFile::photons`; empty without them).
    pub photon_scales: Vec<T>,
}

impl<T: Clone> TreeBatch<T> {
    /// Whether every per-point vector holds `points` points (photon scales:
    /// or none), so that `select` can cut the batch.
    pub fn holds(&self, points: usize) -> bool {
        self.model.len() == points
            && self.counterterm_couplings.len() == points
            && self.counterterm_model.len() == points
            && (self.photon_scales.is_empty() || self.photon_scales.len() == points)
    }

    /// The inputs of the points `range` of a batch (`holds` its points).
    pub fn select(&self, range: std::ops::Range<usize>) -> Self {
        let photon_scales = if self.photon_scales.is_empty() {
            Vec::new()
        } else {
            self.photon_scales[range.clone()].to_vec()
        };
        Self {
            model: self.model[range.clone()].to_vec(),
            masses: self.masses.clone(),
            derived_masses: self.derived_masses.clone(),
            couplings: self.couplings.clone(),
            counterterm_couplings: self.counterterm_couplings[range.clone()].to_vec(),
            counterterm_model: self.counterterm_model[range].to_vec(),
            photon_scales,
        }
    }
}

/// The values a batch's external parameters bind (`TreeProgram::bind`).
pub struct BoundParameters<T> {
    /// The tree program's per-batch inputs.
    pub trees: TreeBatch<T>,
    /// The plan's kernel constants.
    pub constants: Vec<Complex<T>>,
    /// The plan's squared masses per mass id (their real parts).
    pub masses: Vec<Rational>,
    /// The imaginary parts of the plan's squared masses (a complex-mass
    /// scheme's pole masses, `["complex", o]` plan masses;
    /// `V2Batch::masses_imaginary`), or empty when the program has no
    /// complex plan mass.
    pub masses_imaginary: Vec<Rational>,
    /// The squared mass of each leg's external state (`V2Batch::leg_masses`),
    /// from the same exact mass parameters as the plan's and the sources'.
    pub leg_masses: Vec<Option<Rational>>,
}

/// Native inputs of a batch, per point.
pub struct TreeInputs<T> {
    /// The plan's block rows, flattened in plan order.
    pub block_rows: Vec<Vec<Complex<T>>>,
    /// The plan's Born components per Born row (`rows × plan components`).
    pub born: Vec<Vec<Complex<T>>>,
    /// Every Born component per Born row (`rows × components`).
    pub amplitudes: Vec<Vec<Complex<T>>>,
    /// `|A0|²` per squared Born order (with a colour metric).
    pub born_squared: Option<Vec<Vec<T>>>,
    /// With loop-side sources and a colour metric: `Re <A0|M|A0'>` per
    /// squared Born order, the physical Born bra `A0` against the loop-side
    /// Born ket `A0'` (`TreeProgram::inputs_loop_side`).
    pub loop_born: Option<Vec<Vec<T>>>,
    /// The counterterm and external-field outputs (component, sector,
    /// epsilon power), divided by the average (with counterterms).
    pub counterterms: Option<Vec<Vec<T>>>,
    /// Per point and observable column its outputs (`set_columns`: the Born
    /// interferences, then the counterterm and field ones, these divided by
    /// the average); none without columns.
    pub columns: Option<Vec<Vec<Vec<Complex<T>>>>>,
    /// Amplitude-mode plans (loop-induced, M-LIT LIT-AMP) with counterterms:
    /// per point the counterterm kets themselves, `rows × components` values
    /// in the counterterm program's ket layout ((ket tensor, vector, N_c
    /// power) per component, `native_trees._counterterm_program`), the loop
    /// amplitude's counterterm part before any squaring; none otherwise.
    pub kets: Option<Vec<Vec<Complex<T>>>>,
    /// Wall seconds per stage: the interaction programs (`"trees:
    /// programs"`, with the states), the Born and counterterm root closures
    /// (`"trees: closures"`) and the rest (`"trees: interferences"`: block
    /// rows, interferences, Born components and |A0|²).
    pub seconds: Vec<(&'static str, f64)>,
}

impl<T> TreeInputs<T> {
    /// Append the inputs of the batch's next points (`TreeProgram::
    /// inputs_chunked`); the stage seconds add up.
    pub fn append(&mut self, next: Self) {
        fn extend<V>(values: &mut Option<Vec<V>>, next: Option<Vec<V>>) {
            if let (Some(values), Some(next)) = (values, next) {
                values.extend(next);
            }
        }
        self.block_rows.extend(next.block_rows);
        self.born.extend(next.born);
        self.amplitudes.extend(next.amplitudes);
        extend(&mut self.kets, next.kets);
        extend(&mut self.born_squared, next.born_squared);
        extend(&mut self.loop_born, next.loop_born);
        extend(&mut self.counterterms, next.counterterms);
        extend(&mut self.columns, next.columns);
        for (stage, seconds) in next.seconds {
            match self.seconds.iter_mut().find(|(name, _)| *name == stage) {
                Some((_, total)) => *total += seconds,
                None => self.seconds.push((stage, seconds)),
            }
        }
    }
}

/// The carrier form of a program: its kernel evaluators and exact weights.
/// One point's tree-fill outputs (`TreeProgram::fill_chunk`'s per-point
/// stage), pushed into [`TreeInputs`] in point order.
struct PointInputs<T> {
    columns: Option<Vec<Vec<Complex<T>>>>,
    block_rows: Vec<Complex<T>>,
    counterterms: Option<Vec<T>>,
    born: Vec<Complex<T>>,
    kets: Option<Vec<Complex<T>>>,
    born_squared: Option<Vec<T>>,
    loop_born: Option<Vec<T>>,
    amplitudes: Vec<Complex<T>>,
}

/// Which optional outputs a fill forms (its [`TreeInputs`]' `Some` fields).
#[derive(Clone, Copy)]
struct Wanted {
    columns: bool,
    counterterms: bool,
    kets: bool,
    born_squared: bool,
    loop_born: bool,
}

/// The parts of a [`TreeRuntime`] the per-point stage reads (shared by the
/// points' workers; the kernels are not).
#[derive(Clone, Copy)]
struct SharedRuntime<'a, T> {
    columns: &'a [InterferenceRuntime<T>],
    interference: Option<&'a InterferenceRuntime<T>>,
    metric: Option<&'a SquaredMetric<T>>,
    average: &'a T,
}

impl<T> TreeInputs<T> {
    /// Append one point's outputs (a field the fill does not form stays
    /// `None`).
    fn push_point(&mut self, point: PointInputs<T>) {
        fn push<V>(values: &mut Option<Vec<V>>, value: Option<V>) {
            if let (Some(values), Some(value)) = (values, value) {
                values.push(value);
            }
        }
        push(&mut self.columns, point.columns);
        self.block_rows.push(point.block_rows);
        push(&mut self.counterterms, point.counterterms);
        self.born.push(point.born);
        push(&mut self.kets, point.kets);
        push(&mut self.born_squared, point.born_squared);
        push(&mut self.loop_born, point.loop_born);
        self.amplitudes.push(point.amplitudes);
    }
}

pub struct TreeRuntime<T> {
    /// The parameter program.
    parameters: Kernel<T>,
    /// The interaction program's kernels and its distinct interaction
    /// weights (`Interactions::weights`, which each interaction indexes).
    kernels: Vec<Kernel<T>>,
    edge_weights: Vec<Complex<T>>,
    /// The counterterm program's kernels and distinct interaction weights.
    counterterm_kernels: Vec<Kernel<T>>,
    counterterm_edge_weights: Vec<Complex<T>>,
    /// The closure terms' colour weights.
    weights: Vec<Complex<T>>,
    /// The Born colour metric in compact carrier form (`TreeProgram::squared_batch`).
    metric: Option<SquaredMetric<T>>,
    average: T,
    interference: Option<InterferenceRuntime<T>>,
    /// The metric runtime of each distinct column interference
    /// (`Columns::programs`).
    columns: Vec<InterferenceRuntime<T>>,
    /// The workers' copies of the interaction and counterterm programs'
    /// kernels (a fill on several threads; kept for later fills).
    forks: Forks<T>,
    counterterm_forks: Forks<T>,
    /// The parameter program's outputs of the latest binding
    /// (`TreeProgram::bind`), reused when it recurs.
    parameter_outputs: Option<ParameterOutputs<T>>,
    /// The exact external values, distinct scales and precision of the
    /// latest batch whose counterterm branch guards held (`TreeProgram::bind`).
    guards_passed: Option<(Vec<Rational>, Vec<Rational>, u32)>,
    /// The serial interaction steps' buffers, kept across fills.
    scratch: InteractionScratch<T>,
}

/// The parameter program's outputs at exact external values, per distinct
/// scale (first-seen order), in a carrier of `precision` bits.
struct ParameterOutputs<T> {
    values: Vec<Rational>,
    scales: Vec<Rational>,
    precision: u32,
    outputs: Vec<Complex<T>>,
}

/// Per worker of the pool a tree fill runs on, its own copies of one
/// interaction program's plane kernels ([`Kernel::fork`]: the compiled code
/// shared, planes of its own), each forked from the runtime's kernel on the
/// worker's first use and kept for later fills: a step whose kernels all
/// have copies then runs its kernel calls on several workers at once
/// ([`run_interactions`]). An exact kernel (double-double, MPFR, binary64
/// without SymJIT) owns its instructions and is never copied: the steps
/// using one run on the one built evaluator, serially. A worker only locks
/// its own copies (uncontended), and the runtime's kernels while it forks
/// one.
struct Forks<T> {
    workers: Vec<std::sync::Mutex<Vec<Option<Kernel<T>>>>>,
    /// Per kernel whether it has worker copies (decided on the first fill on
    /// several threads, which forks the first worker's).
    forkable: Option<Vec<bool>>,
}

impl<T> Default for Forks<T> {
    fn default() -> Self {
        Self {
            workers: Vec::new(),
            forkable: None,
        }
    }
}

impl<T> Forks<T>
where
    Complex<T>: Real + EvaluationDomain,
{
    /// One slot per kernel of `base` for each of `workers` workers (grown
    /// once, on the first fill on that many threads); whether a kernel has
    /// copies (the first call forks the first worker's plane kernels; an
    /// exact kernel gets none).
    fn prepare(&mut self, base: &[Kernel<T>], workers: usize) -> bool {
        if self.forkable.is_none() {
            let copies: Vec<Option<Kernel<T>>> = base.iter().map(Kernel::fork).collect();
            self.forkable = Some(copies.iter().map(Option::is_some).collect());
            if copies.iter().any(Option::is_some) {
                self.workers = vec![std::sync::Mutex::new(copies)];
            }
        }
        if !self.forkable.iter().flatten().any(|&k| k) {
            return false;
        }
        while self.workers.len() < workers {
            self.workers.push(std::sync::Mutex::new(Vec::new()));
        }
        for worker in &mut self.workers {
            let slots = worker
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slots.len() < base.len() {
                slots.resize_with(base.len(), || None);
            }
        }
        true
    }

    /// Whether kernel `kernel` has worker copies (a plane kernel).
    fn shares(&self, kernel: usize) -> bool {
        self.forkable
            .as_ref()
            .is_some_and(|forkable| forkable.get(kernel).copied().unwrap_or(false))
    }

    /// The worker copies held (all workers, all kernels).
    #[cfg(test)]
    fn copies(&mut self) -> usize {
        self.workers
            .iter_mut()
            .map(|worker| {
                worker
                    .get_mut()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .iter()
                    .flatten()
                    .count()
            })
            .sum()
    }

    /// `f` on the calling worker's copy of kernel `kernel` (forked from
    /// `base` on first use; a plane kernel, `shares`).
    fn with<R>(
        &self,
        base: &std::sync::Mutex<&mut [Kernel<T>]>,
        kernel: usize,
        f: impl FnOnce(&mut Kernel<T>) -> RusticolResult<R>,
    ) -> RusticolResult<R> {
        let worker = rayon::current_thread_index().unwrap_or(0) % self.workers.len().max(1);
        let mut slots = self.workers[worker]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let slot = &mut slots[kernel];
        if slot.is_none() {
            let base = base
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *slot = Some(
                base[kernel]
                    .fork()
                    .ok_or_else(|| invalid("a tree kernel without a worker copy"))?,
            );
        }
        f(slot.as_mut().expect("the worker's kernel copy"))
    }
}

/// A Born metric cell in a carrier: (squared order, component, component,
/// value).
type MetricValue<T> = (u32, u32, u32, Complex<T>);

/// One kernel (or the parameter program) in carrier `T`: its exact
/// evaluator in the carrier, or in binary64 its SymJIT plane application.
pub enum Kernel<T> {
    Exact(RowEvaluator<Complex<T>>),
    Plane(Box<dyn PlaneRows<T> + Send>),
}

impl<T> TreeRuntime<T> {
    /// Whether any program runs an exact Symbolica evaluator (DoubleFloat,
    /// arbitrary precision, or binary64 without SymJIT on this CPU): its
    /// evaluations hold pyAmpliCol's library key; plane applications need
    /// none.
    fn runs_exact_states(&self) -> bool {
        std::iter::once(&self.parameters)
            .chain(&self.kernels)
            .chain(&self.counterterm_kernels)
            .any(|kernel| matches!(kernel, Kernel::Exact(_)))
    }
}

/// A plane application (binary64 only): row-major batch evaluation, and its
/// split-complex planes for callers that fill them directly (the
/// interaction program, `run_interactions`).
pub trait PlaneRows<T> {
    /// `rows` evaluations: inputs and outputs row-major.
    fn evaluate(
        &mut self,
        inputs: &[Complex<T>],
        outputs: &mut [Complex<T>],
        rows: usize,
    ) -> RusticolResult<()>;
    fn input_len(&self) -> usize;
    fn output_len(&self) -> usize;
    /// The planes of a call of `rows` rows, `stride` values apart: input
    /// `k`'s real parts start at `2k * stride`, its imaginary parts at
    /// `(2k + 1) * stride`, the outputs' planes follow the inputs' in the
    /// same form. The caller fills the first `rows` values of every input
    /// plane, then calls [`Self::run`]; other contents are unspecified.
    fn planes(&mut self, rows: usize) -> (&mut [T], usize);
    /// Run the kernel on the `rows` rows filled after [`Self::planes`]:
    /// the planes, the outputs' first `rows` values written.
    fn run(&mut self, rows: usize) -> RusticolResult<&[T]>;
    /// A copy sharing this application's compiled code, with planes of its
    /// own: a worker's kernel ([`Forks`]). None: the application has no
    /// copy, and the tree fill runs its program on one thread.
    fn fork(&self) -> Option<Box<dyn PlaneRows<T> + Send>> {
        None
    }
}

impl<T> Kernel<T>
where
    Complex<T>: Real + EvaluationDomain,
{
    /// A copy of the kernel for another worker ([`Forks`]): a plane
    /// application sharing its compiled code with planes of its own (rows
    /// are independent, so a copy evaluates every row bitwise as the kernel
    /// does). None for an exact evaluator: it owns its instructions, and a
    /// built evaluator is never copied per worker; its steps run serially.
    fn fork(&self) -> Option<Self> {
        match self {
            Kernel::Exact(_) => None,
            Kernel::Plane(plane) => plane.fork().map(Kernel::Plane),
        }
    }

    /// `rows` evaluations: inputs and outputs row-major.
    fn evaluate_batch(
        &mut self,
        inputs: &[Complex<T>],
        outputs: &mut [Complex<T>],
        rows: usize,
    ) -> Result<(), String> {
        match self {
            Kernel::Exact(evaluator) => evaluator
                .evaluate_batch(inputs, outputs, rows)
                .map_err(|e| e.to_string()),
            Kernel::Plane(plane) => plane
                .evaluate(inputs, outputs, rows)
                .map_err(|e| e.message().to_owned()),
        }
    }

    fn input_len(&self) -> usize {
        match self {
            Kernel::Exact(evaluator) => evaluator.get_input_len(),
            Kernel::Plane(plane) => plane.input_len(),
        }
    }

    fn output_len(&self) -> usize {
        match self {
            Kernel::Exact(evaluator) => evaluator.get_output_len(),
            Kernel::Plane(plane) => plane.output_len(),
        }
    }
}

/// A saved exact evaluator in carrier `T`, under pyAmpliCol's library key
/// (decoding and mapping create Symbolica state).
fn exact_kernel<T: Carrier + Real>(saved: &[u8], zero: &T) -> RusticolResult<Kernel<T>>
where
    Complex<T>: Real + EvaluationDomain,
{
    let _unlock = crate::licence::unlock();
    let complex = |re: &Rational, im: &Rational| Complex::new(cast(zero, re), cast(zero, im));
    Ok(Kernel::Exact(RowEvaluator::map_coeff_with_prec(
        crate::engine::decode_exact_evaluator_state(saved)?,
        &|r| complex(&r.re, &r.im),
        zero.get_precision(),
    )))
}

/// A binary64 plane application on split-complex planes (inputs re, im,
/// then outputs), filled by the caller ([`PlaneRows::planes`]) or
/// transposed from row-major rows ([`PlaneRows::evaluate`]).
///
/// SymJIT's SIMD and scalar kernels of one application round differently in
/// the last bits, and a call runs its aligned blocks of `simd_lanes` rows in
/// SIMD and the rest in scalar code. Rows are therefore padded to whole SIMD
/// blocks (copies of the last row, discarded), so every row runs in SIMD and
/// a point's value does not depend on the batch it is evaluated in. (A block
/// whose lanes take different branches of a branching program is replayed
/// in scalar code by SymJIT; the programs branch on parameters only, which
/// the points of a batch share.)
///
/// The planes lie `stride` values apart, one cache line more than the padded
/// rows: with a power-of-two plane length (4096 rows) every plane's row maps
/// to the same cache set, and the kernel and the fill touch all planes at
/// one row together. The buffer only grows; nothing is zeroed per call.
struct BinaryPlane {
    /// Shared by the plane's forks ([`PlaneRows::fork`]): its execution
    /// reads the compiled code only.
    kernel: std::sync::Arc<SymjitPlaneKernel>,
    inputs: usize,
    outputs: usize,
    planes: Vec<f64>,
    /// The plane stride of the current call ([`PlaneRows::planes`]).
    stride: usize,
}

/// `f64` values per cache line.
const PLANE_LINE: usize = 8;

impl BinaryPlane {
    fn load(bytes: &[u8], (inputs, outputs): (usize, usize)) -> RusticolResult<Self> {
        let layout = SymjitPlaneLayout::complex(inputs, outputs);
        Ok(Self {
            kernel: std::sync::Arc::new(SymjitPlaneKernel::load_bytes(
                bytes,
                "<loop v2 tree kernel>",
                layout,
            )?),
            inputs,
            outputs,
            planes: Vec::new(),
            stride: 0,
        })
    }

    /// `rows` padded to whole SIMD blocks.
    fn padded(&self, rows: usize) -> usize {
        let lanes = self.kernel.simd_lanes();
        rows.div_ceil(lanes) * lanes
    }

    fn plane_count(&self) -> usize {
        2 * (self.inputs + self.outputs)
    }
}

impl PlaneRows<f64> for BinaryPlane {
    fn evaluate(
        &mut self,
        inputs: &[Complex<f64>],
        outputs: &mut [Complex<f64>],
        rows: usize,
    ) -> RusticolResult<()> {
        require(
            inputs.len() == rows * self.inputs && outputs.len() == rows * self.outputs,
            "plane kernel rows",
        )?;
        if rows == 0 {
            return Ok(());
        }
        let (width_in, width_out) = (self.inputs, self.outputs);
        let (planes, stride) = self.planes(rows);
        // One plane at a time: contiguous stores.
        for input in 0..width_in {
            let (re, im) = planes[2 * input * stride..][..2 * stride].split_at_mut(stride);
            for (row, values) in inputs.chunks_exact(width_in).enumerate() {
                re[row] = values[input].re;
                im[row] = values[input].im;
            }
        }
        let planes = self.run(rows)?;
        let base = 2 * width_in * stride;
        for output in 0..width_out {
            let re = &planes[base + 2 * output * stride..][..rows];
            let im = &planes[base + (2 * output + 1) * stride..][..rows];
            for (row, values) in outputs.chunks_exact_mut(width_out).enumerate() {
                values[output] = Complex::new(re[row], im[row]);
            }
        }
        Ok(())
    }

    fn input_len(&self) -> usize {
        self.inputs
    }

    fn output_len(&self) -> usize {
        self.outputs
    }

    fn planes(&mut self, rows: usize) -> (&mut [f64], usize) {
        let stride = self.padded(rows).div_ceil(PLANE_LINE) * PLANE_LINE + PLANE_LINE;
        let total = self.plane_count() * stride;
        if self.planes.len() < total {
            self.planes.resize(total, 0.0);
        }
        self.stride = stride;
        (&mut self.planes[..total], stride)
    }

    fn run(&mut self, rows: usize) -> RusticolResult<&[f64]> {
        let (stride, padded) = (self.stride, self.padded(rows));
        let total = self.plane_count() * stride;
        require(
            rows > 0 && padded < stride && self.planes.len() >= total,
            "plane kernel rows",
        )?;
        let planes = &mut self.planes[..total];
        // Whole SIMD blocks: padding rows repeat the last row.
        for plane in planes[..2 * self.inputs * stride].chunks_exact_mut(stride) {
            let last = plane[rows - 1];
            plane[rows..padded].fill(last);
        }
        let descriptors: Vec<PlaneDescriptor<'_>> = planes
            .chunks_exact_mut(stride)
            .map(|plane| PlaneDescriptor::from_slice(&mut plane[..padded]))
            .collect();
        // The planes are `chunks_exact_mut` of one buffer, each `padded <
        // stride` values long: one per kernel plane, of equal lengths and
        // pairwise disjoint (no input/output alias), which is the cold
        // validation's verdict (`validate_raw_descriptors`, rechecked in
        // debug builds) for every call: the SIMD kernel runs, as a validated
        // table of disjoint planes runs it.
        debug_assert_eq!(
            self.kernel.validate_raw_descriptors(&descriptors).ok(),
            Some(padded)
        );
        // SAFETY: every descriptor borrows its plane exclusively for this
        // call (`from_slice`), covers `0..padded`, and the planes are
        // pairwise disjoint (above).
        unsafe {
            self.kernel
                .execute_raw_descriptors_unchecked(&descriptors, 0, padded)?;
        }
        drop(descriptors);
        Ok(&self.planes[..total])
    }

    fn fork(&self) -> Option<Box<dyn PlaneRows<f64> + Send>> {
        Some(Box::new(Self {
            kernel: self.kernel.clone(),
            inputs: self.inputs,
            outputs: self.outputs,
            planes: Vec::new(),
            stride: 0,
        }))
    }
}

/// Per slot set of a counterterm program (`InteractionFile::masks`: slot
/// indices, increasing, into the slot table whose epsilon powers are
/// `powers`) whether it holds no slot of epsilon power 0: a current reaching
/// only such a set is pole-only work, skipped by finite-only evaluations.
fn pole_slot_sets(masks: &[Vec<usize>], powers: &[i32]) -> RusticolResult<Vec<bool>> {
    require(
        !masks.is_empty()
            && masks.iter().all(|mask| {
                !mask.is_empty()
                    && mask.windows(2).all(|pair| pair[0] < pair[1])
                    && mask.iter().all(|&slot| slot < powers.len())
            }),
        "counterterm slot masks",
    )?;
    Ok(masks
        .iter()
        .map(|mask| mask.iter().all(|&slot| powers[slot] != 0))
        .collect())
}

/// Validate and group an interaction program (`InteractionFile`); `saved`
/// holds its kernels' evaluators, vertex kernels first.
/// `slots` is a counterterm program's slot table (none for the trees): the
/// epsilon power of each slot. A step's interaction or output is a pole one
/// (finite-only evaluations skip it) when its accumulator's slot set holds
/// no slot of epsilon power 0.
fn load_interactions(
    program: InteractionFile,
    columns: Option<binary::StepColumns>,
    saved: &[Vec<u8>],
    planes: Option<&[Vec<u8>]>,
    state_size: usize,
    model_count: usize,
    slots: Option<&[i32]>,
) -> RusticolResult<Interactions> {
    // Per slot set whether it reaches no finite slot (the finite-only skip).
    let pole_masks: Vec<bool> = match slots {
        Some(powers) => pole_slot_sets(&program.masks, powers)?,
        None => {
            require(
                program.masks.is_empty(),
                "slot masks outside a counterterm program",
            )?;
            Vec::new()
        }
    };
    let kernels = program.kernels.len();
    require(
        saved.len() == kernels + program.propagators.len()
            && planes.is_none_or(|planes| planes.len() == saved.len()),
        "interaction kernel evaluator count",
    )?;
    // Without plane applications every carrier decodes the exact states:
    // validate them now. With them, a carrier that needs the exact states
    // decodes them when its runtime is built (binary64 never does).
    if planes.is_none() {
        for bytes in saved {
            drop(crate::engine::decode_exact_evaluator_state(bytes)?);
        }
    }
    let mut models = Vec::with_capacity(saved.len());
    let mut shapes = Vec::with_capacity(saved.len());
    for (inputs, outputs, model) in program.kernels.iter().chain(&program.propagators) {
        require(
            model.windows(2).all(|pair| pair[0] < pair[1])
                && model.last().is_none_or(|&last| last < model_count),
            "kernel model parameter indices",
        )?;
        models.push(model.clone());
        shapes.push((*inputs, *outputs));
    }
    let within = |start: usize, length: usize| start + length <= state_size;
    // One step from its accumulator dimensions, slot sets, rows (kernel,
    // left, left dimension, right, right dimension, left momentum, right
    // momentum, accumulator, exact weight) and outputs (accumulator,
    // propagator or -1, momentum, start, dimension), in either form.
    let load_step = |accumulators: &[usize],
                     accumulator_masks: &[usize],
                     rows: &mut dyn Iterator<Item = RusticolResult<StepRow>>,
                     step_outputs: &mut dyn Iterator<Item = (usize, i64, usize, usize, usize)>|
     -> RusticolResult<Step> {
        let mut offsets = Vec::with_capacity(accumulators.len());
        let mut width = 0;
        for &dimension in accumulators {
            offsets.push(width);
            width += dimension;
        }
        // Per accumulator whether only pole slots read its current.
        let pole: Vec<bool> = if slots.is_some() {
            require(
                accumulator_masks.len() == accumulators.len()
                    && accumulator_masks
                        .iter()
                        .all(|&mask| mask < pole_masks.len()),
                "accumulator slot masks",
            )?;
            accumulator_masks
                .iter()
                .map(|&mask| pole_masks[mask])
                .collect()
        } else {
            require(
                accumulator_masks.is_empty(),
                "slot masks outside a counterterm program",
            )?;
            vec![false; accumulators.len()]
        };
        let mut groups: BTreeMap<usize, Vec<Edge>> = BTreeMap::new();
        for row in rows {
            let (kernel, left, ld, right, rd, pl, pr, accumulator, weight) = row?;
            let (inputs, outputs, model) = program
                .kernels
                .get(kernel)
                .ok_or_else(|| invalid("interaction kernel index"))?;
            require(
                accumulator < accumulators.len()
                    && *outputs == accumulators[accumulator]
                    && *inputs == ld + rd + 8 + model.len()
                    && within(left, ld)
                    && within(right, rd)
                    && within(pl, 4)
                    && within(pr, 4),
                "interaction",
            )?;
            let narrow = |value: usize| u32::try_from(value).map_err(|_| invalid("interaction"));
            groups.entry(kernel).or_default().push(Edge {
                left: narrow(left)?,
                left_dimension: narrow(ld)?,
                right: narrow(right)?,
                right_dimension: narrow(rd)?,
                left_momentum: narrow(pl)?,
                right_momentum: narrow(pr)?,
                accumulator: narrow(offsets[accumulator])?,
                weight,
                pole: pole[accumulator],
            });
        }
        let mut outputs = Vec::new();
        for (accumulator, propagator, momentum, start, dimension) in step_outputs {
            require(
                accumulator < accumulators.len() && within(start, dimension),
                "interaction output",
            )?;
            let propagator = if propagator < 0 {
                require(
                    accumulators[accumulator] == dimension,
                    "an unpropagated output's dimension",
                )?;
                None
            } else {
                let index = usize::try_from(propagator).map_err(|_| invalid("propagator"))?;
                let (inputs, outputs, model) = program
                    .propagators
                    .get(index)
                    .ok_or_else(|| invalid("propagator index"))?;
                require(
                    *inputs == accumulators[accumulator] + 4 + model.len()
                        && *outputs == dimension
                        && within(momentum, 4),
                    "propagator output",
                )?;
                Some(kernels + index)
            };
            outputs.push((
                offsets[accumulator],
                propagator,
                momentum,
                start,
                dimension,
                pole[accumulator],
            ));
        }
        Ok(Step {
            groups: groups.into_iter().collect(),
            width,
            outputs,
            index: std::sync::OnceLock::new(),
            own_reads: std::sync::OnceLock::new(),
            calls: std::sync::OnceLock::new(),
        })
    };
    let mut steps = Vec::new();
    let mut weights: Vec<[Rational; 2]> = Vec::new();
    match columns {
        Some(columns) => {
            // A binary section (`binary::StepColumns`): each distinct weight
            // parsed once.
            require(program.steps.is_empty(), "steps in both forms")?;
            weights = columns.exact_weights()?;
            let distinct = u32::try_from(weights.len()).map_err(|_| invalid("weights"))?;
            let [o_acc, o_mom, o_start, o_dim] = &columns.output_columns;
            let r = &columns.row_columns;
            for range in columns.ranges() {
                let accumulators: Vec<usize> = (range.accumulators.0..range.accumulators.1)
                    .map(|k| columns.dimensions.at(k))
                    .collect();
                let masks: Vec<usize> = (range.masks.0..range.masks.1)
                    .map(|k| columns.masks.at(k))
                    .collect();
                let mut rows = (range.rows.0..range.rows.1).map(|k| {
                    let weight = u32::try_from(r[8].get(k))
                        .ok()
                        .filter(|&w| w < distinct)
                        .ok_or_else(|| invalid("interaction weight index"))?;
                    Ok((
                        r[0].at(k),
                        r[1].at(k),
                        r[2].at(k),
                        r[3].at(k),
                        r[4].at(k),
                        r[5].at(k),
                        r[6].at(k),
                        r[7].at(k),
                        weight,
                    ))
                });
                let mut outputs = (range.outputs.0..range.outputs.1).map(|k| {
                    (
                        o_acc.at(k),
                        columns.propagators.get(k),
                        o_mom.at(k),
                        o_start.at(k),
                        o_dim.at(k),
                    )
                });
                steps.push(load_step(&accumulators, &masks, &mut rows, &mut outputs)?);
            }
        }
        None => {
            // The JSON program (the oracle): each distinct weight interned.
            let mut index: HashMap<(String, String), u32> = HashMap::new();
            for step in program.steps {
                let mut rows = step.interactions.into_iter().map(
                    |(kernel, left, ld, right, rd, pl, pr, accumulator, re, im)| {
                        let weight = match index.get(&(re.clone(), im.clone())) {
                            Some(&found) => found,
                            None => {
                                let next = u32::try_from(weights.len())
                                    .map_err(|_| invalid("too many interaction weights"))?;
                                weights.push([exact(&re)?, exact(&im)?]);
                                index.insert((re, im), next);
                                next
                            }
                        };
                        Ok((kernel, left, ld, right, rd, pl, pr, accumulator, weight))
                    },
                );
                let mut outputs = step.outputs.into_iter();
                steps.push(load_step(
                    &step.accumulators,
                    &step.accumulator_masks,
                    &mut rows,
                    &mut outputs,
                )?);
            }
        }
    }
    Ok(Interactions {
        saved: saved.to_vec(),
        models,
        planes: planes.map(<[Vec<u8>]>::to_vec),
        shapes,
        steps,
        weights,
    })
}

/// One interaction of a step as `load_interactions` reads it.
type StepRow = (usize, usize, usize, usize, usize, usize, usize, usize, u32);

/// Validate a parameter program (`ParameterFile`) against the tree program
/// and the plan; `saved` is its exact evaluator.
#[allow(clippy::too_many_arguments)]
fn load_parameters(
    file: ParameterFile,
    saved: &[u8],
    plane: Option<&[u8]>,
    model_count: usize,
    counterterm_model_count: usize,
    couplings: usize,
    counterterm_couplings: usize,
    plan: &LoopProgramV4,
) -> RusticolResult<Parameters> {
    let inputs = file.names.len();
    require(
        file.defaults.len() == inputs,
        "a default per external parameter",
    )?;
    let counterterm_guards = file
        .counterterm_guards
        .map(|guards| guards::Guards::load(guards, inputs))
        .transpose()?;
    require(file.model.len() == model_count, "model parameter sources")?;
    require(
        file.counterterm_model.len() == counterterm_model_count,
        "counterterm program model parameter sources",
    )?;
    require(
        file.couplings.len() == couplings
            && file.counterterm_couplings.len() == counterterm_couplings,
        "parameter program couplings",
    )?;
    require(
        file.constants.len() == plan.constants,
        "parameter program kernel constants",
    )?;
    require(
        file.plan_masses.len() == plan.masses,
        "parameter program plan masses",
    )?;
    let output = |index: usize| index < file.outputs;
    let plan_masses = file
        .plan_masses
        .iter()
        .map(|mass| match mass {
            None => Ok(None),
            Some(MassFile::Input(i)) if *i < inputs && Some(*i) != file.scale => {
                Ok(Some(MassSource::Input(*i)))
            }
            Some(MassFile::Output(kind, o))
                if kind == "output" && output(*o) && file.positive.contains(o) =>
            {
                Ok(Some(MassSource::Output(*o)))
            }
            Some(MassFile::Output(kind, o)) if kind == "complex" && output(*o) => {
                Ok(Some(MassSource::Complex(*o)))
            }
            Some(_) => Err(invalid("parameter program plan mass source")),
        })
        .collect::<RusticolResult<Vec<_>>>()?;
    require(
        file.couplings
            .iter()
            .chain(&file.counterterm_couplings)
            .chain(&file.finite)
            .chain(&file.constants)
            .chain(&file.positive)
            .chain(file.derived_masses.iter().map(|(_, o)| o))
            .all(|&o| output(o))
            && file
                .derived_masses
                .iter()
                .all(|(_, o)| file.positive.contains(o))
            && file
                .derived_masses
                .iter()
                .all(|(pdg, _)| !file.masses.iter().any(|(exact, _)| exact == pdg))
            && file.masses.iter().all(|&(_, i)| i < inputs)
            && file.scale.is_none_or(|i| i < inputs)
            && file.masses.iter().all(|&(_, i)| Some(i) != file.scale)
            && file.scale_outputs.as_ref().is_none_or(|dependent| {
                dependent.iter().all(|(o, _)| output(*o))
                    && (file.scale.is_some() || dependent.is_empty())
            })
            && file.photons.as_ref().is_none_or(|(o, legs)| {
                output(*o) && file.positive.contains(o) && !legs.is_empty()
            }),
        "parameter program index",
    )?;
    let sources = |records: &[(String, usize, bool)]| {
        records
            .iter()
            .map(|(kind, index, imaginary)| match kind.as_str() {
                "input" if *index < inputs && !imaginary => Ok(ModelSource::Input(*index)),
                "output" if output(*index) => Ok(ModelSource::Output {
                    index: *index,
                    imaginary: *imaginary,
                }),
                _ => Err(invalid(format!("model parameter source {kind:?} {index}"))),
            })
            .collect::<RusticolResult<Vec<_>>>()
    };
    let model = sources(&file.model)?;
    let counterterm_model = sources(&file.counterterm_model)?;
    if plane.is_none() {
        // Validated when its runtime is built otherwise (`load_interactions`).
        drop(crate::engine::decode_exact_evaluator_state(saved)?);
    }
    Ok(Parameters {
        names: file.names,
        defaults: file
            .defaults
            .iter()
            .map(|value| exact(value))
            .collect::<RusticolResult<_>>()?,
        saved: saved.to_vec(),
        plane: plane.map(<[u8]>::to_vec),
        outputs: file.outputs,
        model,
        counterterm_model,
        couplings: file.couplings,
        counterterm_couplings: file.counterterm_couplings,
        finite: file.finite,
        constants: file.constants,
        positive: file.positive,
        masses: file.masses,
        derived_masses: file.derived_masses,
        plan_masses,
        scale: file.scale,
        scale_outputs: file.scale_outputs,
        photons: file.photons,
        guards: counterterm_guards,
    })
}

/// Validate one closure term (`TermFile`) over `blocks` closure blocks.
fn load_term(
    term: TermFile,
    plan: &LoopProgramV4,
    blocks: usize,
    couplings: usize,
    components: usize,
    legs: usize,
    closures: &mut Closures<'_>,
) -> RusticolResult<Term> {
    let kernel = plan
        .kernels
        .get(term.kernel)
        .ok_or_else(|| invalid("closure term kernel index"))?;
    let (inputs, slots) = closures
        .layouts
        .get(term.layout)
        .ok_or_else(|| invalid("closure term layout"))?;
    require(
        kernel.outputs.len() == 1 && kernel.inputs == inputs.len(),
        "a closure kernel has one output and the term's inputs",
    )?;
    require(
        term.blocks.len() == term.masks.len()
            && *slots <= term.blocks.len()
            && term.blocks.iter().all(|&block| block < blocks)
            && term.masks.iter().all(|&mask| mask >> legs == 0)
            && term.sign.abs() == 1,
        "closure term blocks",
    )?;
    require(
        term.contributions
            .iter()
            .all(|&(coupling, component, weight)| {
                coupling < couplings && component < components && weight < closures.weights
            }),
        "closure term contribution",
    )?;
    let masks = term
        .masks
        .iter()
        .map(|mask| {
            let next = closures.masks.len();
            *closures.masks.entry(*mask).or_insert(next)
        })
        .collect();
    Ok(Term {
        kernel: term.kernel,
        layout: term.layout,
        blocks: term.blocks,
        masks,
        sign: term.sign,
        contributions: term.contributions,
    })
}

/// Validate the closure terms' input layouts: per layout its inputs and
/// the number of slots it reads.
fn load_layouts(
    layouts: &[Vec<(String, usize, usize)>],
) -> RusticolResult<Vec<(Vec<TermInput>, usize)>> {
    layouts
        .iter()
        .map(|layout| {
            let inputs = layout
                .iter()
                .map(|(kind, slot, component)| match kind.as_str() {
                    "current" => Ok(TermInput::Current {
                        slot: *slot,
                        component: *component,
                    }),
                    "momentum" if *component < 4 => Ok(TermInput::Momentum {
                        slot: *slot,
                        mu: *component,
                    }),
                    _ => Err(invalid(format!("closure term input {kind:?}"))),
                })
                .collect::<RusticolResult<Vec<_>>>()?;
            let slots = layout
                .iter()
                .map(|&(_, slot, _)| slot + 1)
                .max()
                .unwrap_or(0);
            Ok((inputs, slots))
        })
        .collect()
}

/// Validate a counterterm program (`CountertermFile`).
#[allow(clippy::too_many_arguments)]
fn load_counterterms(
    file: CountertermFile,
    table: Option<MetricCells>,
    plan: &LoopProgramV4,
    blocks: usize,
    born_components: usize,
    basis: usize,
    orders: usize,
    legs: usize,
    closures: &mut Closures<'_>,
) -> RusticolResult<Counterterms> {
    require(
        file.coupling_powers.len() == file.couplings,
        "counterterm coupling powers",
    )?;
    require(
        file.born.len() == born_components,
        "a (basis element, Born order, N_c power) per Born component",
    )?;
    let components = file.ket.len();
    let terms = file
        .terms
        .into_iter()
        .map(|term| {
            load_term(
                term,
                plan,
                blocks,
                file.couplings,
                components,
                legs,
                closures,
            )
        })
        .collect::<RusticolResult<Vec<_>>>()?;
    // The overlaps of a binary section's table (`binary::CellTable`), else
    // the record's list.
    let cells = match table {
        Some(table) => {
            require(file.cells.is_empty(), "overlap cells in both forms")?;
            table
        }
        None => MetricCells::List(
            file.cells
                .iter()
                .map(|(b, t, power, re, im)| Ok((*b, *t, *power, [exact(re)?, exact(im)?])))
                .collect::<RusticolResult<Vec<_>>>()?,
        ),
    };
    let entries = file
        .entries
        .iter()
        .map(|(kind, bra, ket, coupling, grade, output, degree)| {
            let ket = match kind.as_str() {
                "vector" => Ket::Vector(*ket),
                "born" => Ket::Born(*ket),
                _ => return Err(invalid(format!("interference entry {kind:?}"))),
            };
            Ok(Entry {
                bra: *bra,
                ket,
                coupling: *coupling,
                grade: *grade,
                output: *output,
                degree: *degree,
            })
        })
        .collect::<RusticolResult<Vec<_>>>()?;
    require(
        file.depth.is_none_or(|depth| depth == 0 || depth == 2),
        "colour projection depth",
    )?;
    let interference = Interference::new(
        basis,
        orders,
        file.tensors,
        cells,
        &file.born,
        &file.ket,
        file.vectors,
        entries,
        file.outputs,
        file.couplings,
        file.depth,
    )?;
    Ok(Counterterms {
        couplings: file.couplings,
        finite_slot: file
            .coupling_powers
            .iter()
            .map(|&power| power == 0)
            .collect(),
        components,
        terms,
        interference,
        layout: InterferenceLayout {
            born: file.born,
            ket: file.ket,
            vectors: file.vectors,
            tensors: file.tensors,
            basis,
            orders,
            depth: file.depth,
        },
        closure_plan: std::sync::OnceLock::new(),
    })
}

/// Interference entries as stored: (kind, bra Born order, vector or Born
/// order, coupling slot, N_c grade, output, degree).
#[allow(clippy::type_complexity)]
fn load_entries(
    entries: &[(String, usize, usize, Option<usize>, i32, usize, Option<i32>)],
) -> RusticolResult<Vec<Entry>> {
    entries
        .iter()
        .map(|(kind, bra, ket, coupling, grade, output, degree)| {
            let ket = match kind.as_str() {
                "vector" => Ket::Vector(*ket),
                "born" => Ket::Born(*ket),
                _ => return Err(invalid(format!("interference entry {kind:?}"))),
            };
            Ok(Entry {
                bra: *bra,
                ket,
                coupling: *coupling,
                grade: *grade,
                output: *output,
                degree: *degree,
            })
        })
        .collect()
}

fn load_cells(cells: CellsFile) -> RusticolResult<MetricCells> {
    let values = cells
        .values
        .iter()
        .map(|cell| {
            cell.iter()
                .map(|(power, re, im)| Ok((*power, [exact(re)?, exact(im)?])))
                .collect()
        })
        .collect::<RusticolResult<_>>()?;
    Ok(MetricCells::Table {
        values,
        ids: cells.ids,
    })
}

impl TreeProgram {
    /// Load a program exported by `loops/v2/native_trees.py` for `plan`.
    /// `kernels` holds the interaction program's saved exact evaluators and,
    /// last, the parameter program's; `planes`, when given, their binary64
    /// SymJIT plane applications in the same order.
    pub fn load(
        json: &[u8],
        kernels: &[Vec<u8>],
        planes: Option<&[Vec<u8>]>,
        plan: &LoopProgramV4,
    ) -> RusticolResult<Self> {
        Self::load_with_components(json, kernels, planes, plan, None)
    }

    /// `load` for another plan of the same process (an observable column
    /// set's plan, `loops/v2/native_observables`): `plan_components` (per
    /// plan Born component its tree component, or none) replaces the
    /// program's own.
    pub fn load_with_components(
        json: &[u8],
        kernels: &[Vec<u8>],
        planes: Option<&[Vec<u8>]>,
        plan: &LoopProgramV4,
        plan_components: Option<Vec<Option<usize>>>,
    ) -> RusticolResult<Self> {
        // A binary tree program (`binary`) or the JSON one (the oracle).
        let (mut file, overrides) = if binary::is_container(json) {
            binary::tree_file(json)?
        } else {
            (
                serde_json::from_slice::<TreeFile>(json).map_err(|e| invalid(e.to_string()))?,
                binary::Overrides::default(),
            )
        };
        if let Some(components) = plan_components {
            file.born.plan_components = components;
        }
        require(
            file.schema == TREE_SCHEMA,
            "unsupported tree-program schema",
        )?;
        super::bounds::check_legs(file.legs).map_err(invalid)?;
        require(file.legs == plan.legs, "leg count")?;
        require(file.initial.len() == file.legs, "initial flags")?;
        require(
            file.model_offset + file.model_count <= file.state_size,
            "model parameters outside the state",
        )?;
        for &(start, _mask) in &file.momentum_slots {
            require(
                start + 4 <= file.state_size,
                "momentum slot outside the state",
            )?;
        }
        let (parameter_evaluator, kernels) = kernels
            .split_last()
            .ok_or_else(|| invalid("the parameter program's evaluator is missing"))?;
        require(
            planes.is_none_or(|planes| planes.len() == kernels.len() + 1),
            "a plane application per saved evaluator",
        )?;
        let (parameter_plane, planes) = match planes.and_then(<[Vec<u8>]>::split_last) {
            Some((parameter, planes)) => (Some(parameter.as_slice()), Some(planes)),
            None => (None, None),
        };
        let own = file.interactions.kernels.len() + file.interactions.propagators.len();
        require(kernels.len() >= own, "interaction kernel evaluator count")?;
        let (kernels, counterterm_kernels) = kernels.split_at(own);
        let (planes, counterterm_planes) = match planes {
            Some(planes) => {
                let (own, counterterm) = planes.split_at(own);
                (Some(own), Some(counterterm))
            }
            None => (None, None),
        };
        let interactions = load_interactions(
            file.interactions,
            overrides.tree_steps,
            kernels,
            planes,
            file.state_size,
            file.model_count,
            None,
        )?;
        let counterterm_trees = match file.counterterm_trees {
            Some(ct) => {
                require(
                    ct.offset == file.state_size
                        && ct.model_offset + ct.model_count <= ct.state_size,
                    "counterterm program state",
                )?;
                for &(start, _mask) in &ct.momentum_slots {
                    require(
                        start + 4 <= ct.state_size,
                        "counterterm program momentum slot outside its state",
                    )?;
                }
                require(
                    !ct.slots.is_empty()
                        && ct
                            .slots
                            .iter()
                            .map(|slot| &slot.0)
                            .collect::<std::collections::BTreeSet<_>>()
                            .len()
                            == ct.slots.len(),
                    "counterterm slot table",
                )?;
                let powers: Vec<i32> = ct.slots.iter().map(|slot| slot.2).collect();
                Some(CountertermTrees {
                    layout: StateLayout {
                        size: ct.state_size,
                        model_offset: ct.model_offset,
                        model_block: ct.model_count,
                    },
                    momentum_slots: ct.momentum_slots,
                    sources: SchemaSources::from_value(&ct.source_fill)?,
                    interactions: load_interactions(
                        ct.interactions,
                        overrides.counterterm_steps,
                        counterterm_kernels,
                        counterterm_planes,
                        ct.state_size,
                        ct.model_count,
                        Some(&powers),
                    )?,
                })
            }
            None => {
                require(
                    counterterm_kernels.is_empty() && overrides.counterterm_steps.is_none(),
                    "interaction kernel evaluator count",
                )?;
                None
            }
        };
        // Closure blocks index the trees' state, then the counterterm
        // program's.
        let closure_size =
            file.state_size + counterterm_trees.as_ref().map_or(0, |ct| ct.layout.size);
        let parameters = load_parameters(
            file.parameters,
            parameter_evaluator,
            parameter_plane,
            file.model_count,
            counterterm_trees
                .as_ref()
                .map_or(0, |ct| ct.layout.model_block),
            file.born.couplings,
            file.counterterms.as_ref().map_or(0, |ct| ct.couplings),
            plan,
        )?;
        let sources = SchemaSources::from_value(&file.source_fill)?;
        if let Some((_, legs)) = &parameters.photons {
            // Each photon a leg with sources in the trees and, with one, the
            // counterterm program.
            require(
                legs.iter().all(|&leg| {
                    (1..=file.legs).contains(&leg)
                        && !sources.leg_slots(leg).is_empty()
                        && counterterm_trees
                            .as_ref()
                            .is_none_or(|ct| !ct.sources.leg_slots(leg).is_empty())
                }),
                "a photon leg without sources",
            )?;
        }
        require(
            file.block_rows.len() == plan.block_rows.len(),
            "block rows differ from the plan's",
        )?;
        for (&(start, dimension, sign), &expected) in file.block_rows.iter().zip(&plan.block_rows) {
            require(
                start + dimension <= file.state_size && dimension == expected && sign.abs() == 1,
                "block row",
            )?;
        }
        for &(row, start, sign) in &file.block_row_terms {
            require(
                file.block_rows
                    .get(row)
                    .is_some_and(|&(_, dimension, _)| start + dimension <= file.state_size)
                    && sign.abs() == 1,
                "block row term",
            )?;
        }
        let block_row_offsets = file
            .block_rows
            .iter()
            .scan(0, |offset, &(_, dimension, _)| {
                let start = *offset;
                *offset += dimension;
                Some(start)
            })
            .collect();
        let born = file.born;
        require(born.rows == plan.rows, "Born rows differ from the plan's")?;
        require(
            born.plan_components.len() == plan.born_components
                && born
                    .plan_components
                    .iter()
                    .flatten()
                    .all(|&component| component < born.components),
            "plan Born components",
        )?;
        for block in &born.blocks {
            require(block.len() == born.rows, "closure block rows")?;
            require(
                block.iter().flatten().all(|&start| start < closure_size),
                "closure block row outside the state",
            )?;
        }
        let mut masks = BTreeMap::new();
        let layouts = load_layouts(&file.layouts)?;
        let weights = file
            .weights
            .iter()
            .map(|(re, im, power)| Ok(([exact(re)?, exact(im)?], *power)))
            .collect::<RusticolResult<Vec<_>>>()?;
        let mut closures = Closures {
            layouts: &layouts,
            weights: weights.len(),
            masks: &mut masks,
        };
        let blocks = born.blocks.len();
        let terms = born
            .terms
            .into_iter()
            .map(|term| {
                load_term(
                    term,
                    plan,
                    blocks,
                    born.couplings,
                    born.components,
                    file.legs,
                    &mut closures,
                )
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        // A loop-induced (amplitude-mode) program has no Born: no orders, no
        // components and no amplitudes (its rows' unit Born components are
        // the plan's, `TreeProgram::inputs`).
        require(
            born.orders > 0 || (plan.amplitude && born.components == 0),
            "Born orders",
        )?;
        let amplitudes = born
            .amplitudes
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(component, factor)| {
                        require(*component < born.components, "amplitude component")?;
                        Ok((*component, exact(factor)?))
                    })
                    .collect::<RusticolResult<Vec<_>>>()
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        require(
            amplitudes.len() % born.orders.max(1) == 0
                && (born.orders > 0 || amplitudes.is_empty()),
            "amplitude rows",
        )?;
        for pairs in &born.squared {
            require(
                pairs
                    .iter()
                    .all(|&(left, right)| left < born.orders && right < born.orders),
                "squared Born orders",
            )?;
        }
        let basis = amplitudes.len() / born.orders.max(1);
        let metric = born
            .metric
            .map(|entries| {
                entries
                    .iter()
                    .map(|(squared, left, right, re, im)| {
                        require(
                            *squared < born.squared.len()
                                && *left < born.components
                                && *right < born.components,
                            "component colour metric entry",
                        )?;
                        Ok((*squared, *left, *right, [exact(re)?, exact(im)?]))
                    })
                    .collect::<RusticolResult<Vec<_>>>()
            })
            .transpose()?;
        let cells = overrides.cells.map(|table| table.metric()).transpose()?;
        let counterterms = file
            .counterterms
            .map(|ct| {
                load_counterterms(
                    ct,
                    cells,
                    plan,
                    blocks,
                    born.components,
                    basis,
                    born.orders,
                    file.legs,
                    &mut closures,
                )
            })
            .transpose()?;
        let mut program = Self {
            legs: file.legs,
            initial: file.initial,
            state_size: file.state_size,
            model_offset: file.model_offset,
            model_count: file.model_count,
            momentum_slots: file.momentum_slots,
            sources,
            interactions,
            block_rows: file.block_rows,
            block_row_terms: file.block_row_terms,
            block_row_offsets,
            rows: born.rows,
            components: born.components,
            plan_components: born.plan_components,
            blocks: born.blocks,
            couplings: born.couplings,
            terms,
            squared: born.squared,
            metric,
            average: exact(&born.average)?,
            parameters,
            counterterms,
            counterterm_trees,
            columns: None,
            restriction: rows::Restriction::of(plan),
            closure_rows: None,
            closure_plan: std::sync::OnceLock::new(),
            slot_maps: None,
            layouts: layouts.into_iter().map(|(inputs, _)| inputs).collect(),
            weights,
            masks: {
                let mut table = vec![0; masks.len()];
                for (mask, index) in masks {
                    table[index] = mask;
                }
                table
            },
        };
        // Amplitude mode (loop-induced) has no observable columns: a plan
        // keeping some Born rows restricts the program at load (the
        // dropped rows' counterterm kets stay zero; lit-dress (H)).
        if plan.amplitude
            && let Some(restriction) = program.restriction.take()
        {
            program.restrict_rows(restriction);
        }
        // Drop the state components nothing references (`compact`).
        if COMPACT_STATES.with(std::cell::Cell::get) {
            program.compact_states();
        }
        Ok(program)
    }

    /// The state sizes (trees, counterterm program) a fill allocates per
    /// point.
    pub fn state_sizes(&self) -> (usize, Option<usize>) {
        (
            self.state_size,
            self.counterterm_trees.as_ref().map(|ct| ct.layout.size),
        )
    }

    /// The external parameters a batch supplies per point, in order.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameters.names
    }

    /// Refuse a binding of the external parameters (`values`, exact, in
    /// `parameter_names` order; the scale's entry is ignored) at which a
    /// branch guard of the lowered counterterms that does not read the scale
    /// vanishes, is singular or cannot be decided (`guards`, refusal
    /// `counterterm-parameter-branch`, a typed `ModelParameter` error). The
    /// guards that read the scale are decided at every point by `bind`.
    pub fn check_counterterm_binding(&self, values: &[Rational]) -> RusticolResult<()> {
        let program = &self.parameters;
        require(
            values.len() == program.names.len(),
            "external parameter count",
        )?;
        match &program.guards {
            Some(guards) => {
                guards.check_binding(&program.names, values, program.scale, "this binding")
            }
            None => Ok(()),
        }
    }

    /// Per point of a batch (`values`, exact, in `parameter_names` order, at
    /// each point's `scales`, mu_R²) evaluated in a carrier of `precision`
    /// bits, the refusal of its scale by the branch guards (none: they hold;
    /// the decision `bind` makes), each distinct scale decided once: a batch
    /// of mixed scales runs whole without the refused scales' points, which
    /// fail alone (`V2Runtime::partitioned`).
    pub fn counterterm_scale_refusals(
        &self,
        values: &[Rational],
        scales: &[Rational],
        precision: u32,
    ) -> Vec<Option<String>> {
        let program = &self.parameters;
        match &program.guards {
            Some(guards) if values.len() == program.names.len() => {
                guards.refused_scales(&program.names, values, scales, program.scale, precision)
            }
            _ => vec![None; scales.len()],
        }
    }

    /// Whether a branch guard of the lowered counterterms reads the
    /// renormalisation scale: `bind` then decides it per point, and a batch
    /// of mixed scales is decided per scale first, so a refused scale fails
    /// its points alone.
    pub fn counterterm_guards_read_scale(&self) -> bool {
        self.parameters
            .guards
            .as_ref()
            .is_some_and(|guards| guards.read_scale(self.parameters.scale))
    }

    /// Exact default value per external parameter.
    pub fn parameter_defaults(&self) -> &[Rational] {
        &self.parameters.defaults
    }

    /// The renormalisation scale's external parameter, if the program reads
    /// it (each point's sqrt(mu_R^2) binds it).
    pub fn scale_parameter(&self) -> Option<&str> {
        self.parameters
            .scale
            .map(|index| self.parameters.names[index].as_str())
    }

    /// The names of the batch-shared outputs (Born couplings, kernel
    /// constants, derived external and loop masses) that depend on the
    /// renormalisation scale, by generation's record (`None`: an artifact
    /// written before the record). Empty for the usual NLO models, whose
    /// scale enters the counterterm couplings only; a running-coupling or
    /// MSbar-mass model lists its Born couplings or masses here, and a batch
    /// of such a model takes one mu_R^2 (`V2Runtime` partitions by it).
    pub fn scale_dependent_shared(&self) -> Option<Vec<&str>> {
        self.parameters.scale_dependent_shared()
    }

    /// Whether any Born or counterterm tree-program interaction kernel actually
    /// reads a model parameter that depends on the renormalisation scale
    /// (directly via `ModelSource::Input(scale)` or through `scale_outputs`, or
    /// through `photons`; conservatively `true` when `scale` is present without
    /// a `scale_outputs` record).
    pub fn model_depends_on_scale(&self) -> bool {
        let (born_dep, ct_dep, photon_or_mass_dep) = self.scale_model_usage();
        born_dep || ct_dep || photon_or_mass_dep
    }

    /// [`Self::model_depends_on_scale`] without the counterterm program's
    /// kernels: the Born program's kernels, the photons' scale or a mass.
    pub fn born_model_depends_on_scale(&self) -> bool {
        let (born_dep, _, photon_or_mass_dep) = self.scale_model_usage();
        born_dep || photon_or_mass_dep
    }

    /// Whether a counterterm program kernel reads a model parameter that
    /// depends on the renormalisation scale ([`Self::model_depends_on_scale`]).
    pub fn counterterm_model_depends_on_scale(&self) -> bool {
        self.scale_model_usage().1
    }

    /// Per counterterm-program model entry, whether it depends on the
    /// renormalisation scale (the scale's input, or an output of the
    /// generation's `scale_outputs` record): every entry `false` without a
    /// scale parameter, None when the program reads the scale without the
    /// record.
    pub fn counterterm_model_scale_dependent(&self) -> Option<Vec<bool>> {
        let sources = &self.parameters.counterterm_model;
        let Some(scale) = self.parameters.scale else {
            return Some(vec![false; sources.len()]);
        };
        let dependent: BTreeSet<usize> = self
            .parameters
            .scale_outputs
            .as_ref()?
            .iter()
            .map(|&(o, _)| o)
            .collect();
        Some(
            sources
                .iter()
                .map(|source| match *source {
                    ModelSource::Input(i) => i == scale,
                    ModelSource::Output { index, .. } => dependent.contains(&index),
                })
                .collect(),
        )
    }

    /// Detailed breakdown `(born_kernel_reads_scale, ct_kernel_reads_scale, photon_or_mass_reads_scale)`.
    fn scale_model_usage(&self) -> (bool, bool, bool) {
        let Some(scale_idx) = self.parameters.scale else {
            return (false, false, false);
        };
        let Some(dependent) = self.parameters.scale_outputs.as_ref() else {
            return (true, true, true);
        };
        let dep_set: BTreeSet<usize> = dependent.iter().map(|&(o, _)| o).collect();
        let uses_scale = |src: &ModelSource| match *src {
            ModelSource::Input(i) => i == scale_idx,
            ModelSource::Output { index, .. } => dep_set.contains(&index),
        };
        let interactions_read_scale = |inter: &Interactions, sources: &[ModelSource]| -> bool {
            let mut used = vec![false; sources.len()];
            for step in &inter.steps {
                for &(kernel, _) in &step.groups {
                    let Some(indices) = inter.models.get(kernel) else {
                        return true;
                    };
                    for &idx in indices {
                        if idx >= used.len() {
                            return true;
                        }
                        used[idx] = true;
                    }
                }
                for &(_, prop, _, _, _, _) in &step.outputs {
                    if let Some(kernel) = prop {
                        let Some(indices) = inter.models.get(kernel) else {
                            return true;
                        };
                        for &idx in indices {
                            if idx >= used.len() {
                                return true;
                            }
                            used[idx] = true;
                        }
                    }
                }
            }
            used.iter()
                .enumerate()
                .any(|(i, &u)| u && uses_scale(&sources[i]))
        };
        let born_dep = interactions_read_scale(&self.interactions, &self.parameters.model);
        let ct_dep = self.counterterm_trees.as_ref().is_some_and(|ct| {
            interactions_read_scale(&ct.interactions, &self.parameters.counterterm_model)
        });
        let photon_dep = self
            .parameters
            .photons
            .as_ref()
            .is_some_and(|(o, _)| dep_set.contains(o));
        let mass_dep = self.parameters.masses.iter().any(|&(_, i)| i == scale_idx)
            || self
                .parameters
                .plan_masses
                .iter()
                .any(|m| matches!(m, Some(MassSource::Input(i)) if *i == scale_idx));
        (born_dep, ct_dep, photon_dep || mass_dep)
    }

    /// The names of the outputs `indices` in the generation record (by
    /// output index without one).
    fn output_names(&self, indices: &[usize]) -> Vec<String> {
        let named: BTreeMap<usize, &str> = self
            .parameters
            .scale_outputs
            .iter()
            .flatten()
            .map(|(o, name)| (*o, name.as_str()))
            .collect();
        indices
            .iter()
            .map(|o| {
                named
                    .get(o)
                    .map_or_else(|| format!("output {o}"), |n| (*n).to_owned())
            })
            .collect()
    }

    /// Bind a batch's external parameters (`values`, exact, in
    /// `parameter_names` order; the scale parameter's entry is ignored) at
    /// each point's `scales` (mu_R^2): the scale parameter is sqrt(mu_R^2)
    /// in the carrier. Returns the tree program's model parameters per
    /// point, and the Born couplings, kernel constants and masses, which
    /// must not depend on the scale (they are checked equal at every point).
    pub fn bind<T: TreeCarrier + Real>(
        &self,
        runtime: &mut TreeRuntime<T>,
        values: &[Rational],
        scales: &[Rational],
        zero: &T,
    ) -> RusticolResult<BoundParameters<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        self.bind_with(runtime, values, scales, zero, true)
    }

    /// `bind` for the bound masses alone (`BoundParameters::masses`,
    /// `leg_masses`: the kinematics improvement's targets and the shell
    /// screen's), which no branch guard of the lowered counterterms decides:
    /// its guards are not checked (an evaluation at the same values checks
    /// them).
    pub fn bind_masses<T: TreeCarrier + Real>(
        &self,
        runtime: &mut TreeRuntime<T>,
        values: &[Rational],
        scales: &[Rational],
        zero: &T,
    ) -> RusticolResult<BoundParameters<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        self.bind_with(runtime, values, scales, zero, false)
    }

    fn bind_with<T: TreeCarrier + Real>(
        &self,
        runtime: &mut TreeRuntime<T>,
        values: &[Rational],
        scales: &[Rational],
        zero: &T,
        guarded: bool,
    ) -> RusticolResult<BoundParameters<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        // Exact states under the key; plane applications touch no Symbolica
        // state.
        let _unlock = runtime
            .runs_exact_states()
            .then(crate::licence::unlock)
            .flatten();
        let program = &self.parameters;
        let points = scales.len();
        let width = program.names.len();
        require(points > 0, "a batch needs points")?;
        require(values.len() == width, "external parameter count")?;
        // A model whose shared values run with the scale takes one mu_R^2
        // per batch (`V2Runtime::evaluate` partitions by it).
        if let Some(dependent) = self.scale_dependent_shared()
            && !dependent.is_empty()
            && scales.iter().any(|scale| scale != &scales[0])
        {
            return Err(RusticolError::invalid_argument(format!(
                "loop v2 trees: {} depend on the renormalisation scale {}: \
                 a batch takes one mu_R^2 (evaluate one batch per scale)",
                dependent.join(", "),
                self.scale_parameter().unwrap_or("parameter"),
            )));
        }
        // The branch guards of the lowered counterterms, at every distinct
        // scale of the batch, from the exact inputs (`guards`): before any
        // value of the program is read, so a point on the other branch is
        // refused, not served (a batch of mixed scales whose guards read the
        // scale runs per scale, `counterterm_guards_read_scale`).
        if let Some(guards) = program.guards.as_ref().filter(|_| guarded) {
            for scale in scales {
                require(
                    !scale.is_zero() && !scale.is_negative(),
                    "mu_R^2 must be positive",
                )?;
            }
            // A check that passed at the same exact values, distinct scales
            // and precision passes again (the guards are exact functions of
            // them); a refusal is never cached.
            let precision = zero.get_precision();
            let passed = runtime
                .guards_passed
                .as_ref()
                .is_some_and(|(seen, seen_scales, bits)| {
                    *bits == precision
                        && seen.as_slice() == values
                        && scales.iter().all(|scale| seen_scales.contains(scale))
                });
            if !passed {
                guards.check_points(&program.names, values, scales, program.scale, precision)?;
                let mut distinct: Vec<Rational> = Vec::new();
                for scale in scales {
                    if !distinct.contains(scale) {
                        distinct.push(scale.clone());
                    }
                }
                runtime.guards_passed = Some((values.to_vec(), distinct, precision));
            }
        }
        let czero = Complex::new(zero.clone(), zero.clone());
        let shared: Vec<T> = values.iter().map(|value| cast(zero, value)).collect();
        // The parameter program runs once per distinct exact scale of the
        // batch (first-seen order; once without a scale parameter): its rows
        // are independent (a plane application pads every call to whole
        // SIMD blocks), so each point's outputs are bitwise those of a
        // per-point row. The outputs of the runtime's previous binding are
        // reused when its exact values, distinct scales and precision recur.
        let mut distinct: Vec<&Rational> = Vec::new();
        let mut of_point: Vec<usize> = Vec::with_capacity(points);
        for scale in scales {
            if program.scale.is_none() {
                if distinct.is_empty() {
                    distinct.push(scale);
                }
                of_point.push(0);
                continue;
            }
            require(
                !scale.is_zero() && !scale.is_negative(),
                "mu_R^2 must be positive",
            )?;
            let at = match distinct.iter().position(|seen| *seen == scale) {
                Some(at) => at,
                None => {
                    distinct.push(scale);
                    distinct.len() - 1
                }
            };
            of_point.push(at);
        }
        let distinct_rows_in: Vec<Vec<T>> = distinct
            .iter()
            .map(|scale| {
                let mut point = shared.clone();
                if let Some(index) = program.scale {
                    point[index] = cast(zero, scale).sqrt();
                }
                point
            })
            .collect();
        let precision = zero.get_precision();
        let cached = runtime.parameter_outputs.as_ref().is_some_and(|cache| {
            cache.precision == precision
                && cache.values.as_slice() == values
                && cache.scales.len() == distinct.len()
                && cache.scales.iter().zip(&distinct).all(|(a, b)| a == *b)
        });
        if !cached {
            let inputs: Vec<Complex<T>> = distinct_rows_in
                .iter()
                .flatten()
                .map(|value| Complex::new(value.clone(), zero.clone()))
                .collect();
            let mut outputs = vec![czero; distinct.len() * program.outputs];
            // A failed run leaves no cache behind.
            runtime.parameter_outputs = None;
            runtime
                .parameters
                .evaluate_batch(&inputs, &mut outputs, distinct.len())
                .map_err(|e| invalid(format!("parameter program: {e}")))?;
            runtime.parameter_outputs = Some(ParameterOutputs {
                values: values.to_vec(),
                scales: distinct.iter().map(|scale| (*scale).clone()).collect(),
                precision,
                outputs,
            });
        }
        let outputs = &runtime
            .parameter_outputs
            .as_ref()
            .expect("the binding's parameter outputs")
            .outputs;
        let rows_in: Vec<&Vec<T>> = of_point.iter().map(|&at| &distinct_rows_in[at]).collect();
        // (A program without outputs, e.g. an exact colour zero's tree
        // program with no coupling, has one empty row per point.)
        let rows: Vec<&[Complex<T>]> = if program.outputs == 0 {
            vec![&[]; points]
        } else {
            let distinct_rows: Vec<&[Complex<T>]> = outputs.chunks_exact(program.outputs).collect();
            of_point.iter().map(|&at| distinct_rows[at]).collect()
        };
        // Values a batch shares (Born couplings, kernel constants, masses):
        // equal at every point unless they depend on the scale, which a
        // batch of mixed scales of such a model was refused for above (or,
        // in an artifact written before the scale record, here, naming the
        // outputs that differ).
        let shared = |indices: &[usize], what: &str| -> RusticolResult<Vec<Complex<T>>> {
            let first: Vec<Complex<T>> = indices.iter().map(|&o| rows[0][o].clone()).collect();
            let differ: Vec<usize> = indices
                .iter()
                .zip(&first)
                .filter(|&(&o, value)| rows[1..].iter().any(|row| row[o] != *value))
                .map(|(&o, _)| o)
                .collect();
            if !differ.is_empty() {
                return Err(RusticolError::invalid_argument(format!(
                    "loop v2 trees: the points of one batch need equal {what}; {} \
                     differ between the batch's scales (they depend on the \
                     renormalisation scale: evaluate one batch per scale)",
                    self.output_names(&differ).join(", "),
                )));
            }
            Ok(first)
        };
        for row in &rows {
            if let Some((o, _)) = &program.photons {
                // Its square root scales the photons' sources (`scale_photons`).
                let value = &row[*o];
                require(
                    value.im == *zero && value.re > *zero && value.re.is_finite(),
                    "the on-shell external photons' alpha(0)/alpha is not real, \
                     finite and positive: set the model's 1/alpha(0) parameter \
                     (aEW0M1 of MG5_aMC's G_mu loop models, e.g. 137.035999)",
                )?;
            }
            for &o in &program.positive {
                let value = &row[o];
                require(
                    value.im == *zero && value.re > *zero,
                    "a base a fractional power was distributed over is not positive",
                )?;
            }
            for &o in &program.finite {
                let value = &row[o];
                if !(value.re.is_finite() && value.im.is_finite()) {
                    return Err(nonfinite_counterterm());
                }
            }
        }
        let counterterm_couplings = rows
            .iter()
            .map(|row| {
                program
                    .counterterm_couplings
                    .iter()
                    .map(|&o| row[o].clone())
                    .collect()
            })
            .collect();
        let couplings = shared(&program.couplings, "Born couplings")?;
        let constants = shared(&program.constants, "kernel constants")?;
        let values_of = |sources: &[ModelSource]| -> Vec<Vec<T>> {
            rows_in
                .iter()
                .zip(&rows)
                .map(|(point, row)| {
                    sources
                        .iter()
                        .map(|source| match *source {
                            ModelSource::Input(index) => point[index].clone(),
                            ModelSource::Output { index, imaginary } => {
                                if imaginary {
                                    row[index].im.clone()
                                } else {
                                    row[index].re.clone()
                                }
                            }
                        })
                        .collect()
                })
                .collect()
        };
        let model = values_of(&program.model);
        let counterterm_model = values_of(&program.counterterm_model);
        // Real and positive (`positive`, checked above).
        let photon_scales = program.photons.as_ref().map_or_else(Vec::new, |(o, _)| {
            rows.iter().map(|row| row[*o].re.clone().sqrt()).collect()
        });
        let masses: BTreeMap<i32, Rational> = program
            .masses
            .iter()
            .map(|&(pdg, index)| (pdg, values[index].clone()))
            .collect();
        let derived: Vec<usize> = program.derived_masses.iter().map(|&(_, o)| o).collect();
        let derived_masses: BTreeMap<i32, T> = program
            .derived_masses
            .iter()
            .zip(shared(&derived, "external masses")?)
            .map(|(&(pdg, _), value)| (pdg, value.re))
            .collect();
        // A derived mass is bound like an exact one: its carrier value's
        // exact rational, so its legs' invariants and its propagators take
        // the square of the value its sources take (DESIGN §11.1).
        let mut exact_masses = masses.clone();
        for (&pdg, value) in &derived_masses {
            exact_masses.insert(pdg, value.exact()?);
        }
        let outputs: Vec<usize> = program
            .plan_masses
            .iter()
            .filter_map(|mass| match mass {
                Some(MassSource::Output(o) | MassSource::Complex(o)) => Some(*o),
                _ => None,
            })
            .collect();
        let mut derived_plan = shared(&outputs, "loop masses")?.into_iter();
        let complex_masses = program
            .plan_masses
            .iter()
            .any(|mass| matches!(mass, Some(MassSource::Complex(_))));
        let mut plan_masses = Vec::with_capacity(program.plan_masses.len());
        let mut masses_imaginary = Vec::new();
        for (index, mass) in program.plan_masses.iter().enumerate() {
            let (re, im) = match mass {
                Some(MassSource::Input(index)) => {
                    (&values[*index] * &values[*index], Rational::from(0))
                }
                Some(MassSource::Output(_)) => {
                    let value = derived_plan
                        .next()
                        .expect("one value per output plan mass")
                        .re
                        .exact()?;
                    (&value * &value, Rational::from(0))
                }
                // A complex pole mass M: the square of its carrier value's
                // exact complex rational (as a real derived mass's, DESIGN
                // §11.1), the M² the tree propagators' carrier value squares.
                Some(MassSource::Complex(_)) => {
                    let value = derived_plan.next().expect("one value per output plan mass");
                    let (re, im) = (value.re.exact()?, value.im.exact()?);
                    let squared = (&re * &re - &im * &im, Rational::from(2) * &re * &im);
                    if T::COMPLEX_MASS_MASTER_GUARD {
                        require_complex_mass_master(index, &squared.0, &squared.1)?;
                    }
                    squared
                }
                None => (Rational::from(0), Rational::from(0)),
            };
            plan_masses.push(re);
            if complex_masses {
                masses_imaginary.push(im);
            }
        }
        Ok(BoundParameters {
            leg_masses: self
                .sources
                .leg_masses(self.legs, &exact_masses)?
                .into_iter()
                .map(Some)
                .collect(),
            trees: TreeBatch {
                model,
                masses,
                derived_masses,
                couplings,
                counterterm_couplings,
                counterterm_model,
                photon_scales,
            },
            constants,
            masses: plan_masses,
            masses_imaginary,
        })
    }

    /// Number of coupling slots a batch supplies.
    pub fn couplings(&self) -> usize {
        self.couplings
    }

    /// Number of model parameters a batch supplies.
    pub fn model_count(&self) -> usize {
        self.model_count
    }

    /// The program in carrier `T` (kernel evaluators and exact weights
    /// cast): binary64 loads the plane applications when the program has
    /// them, other carriers decode the exact states (`TreeCarrier::kernel`).
    pub fn runtime<T: TreeCarrier + Real>(&self, zero: &T) -> RusticolResult<TreeRuntime<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        let complex = |re: &Rational, im: &Rational| Complex::new(cast(zero, re), cast(zero, im));
        let two = cast(zero, &Rational::from(2));
        let root = two.sqrt();
        let program = &self.parameters;
        let parameters = T::kernel(
            &program.saved,
            program.plane.as_deref(),
            (program.names.len(), program.outputs),
            zero,
        )?;
        let kernels_of = |program: &Interactions| {
            program
                .saved
                .iter()
                .zip(&program.shapes)
                .enumerate()
                .map(|(k, (saved, &shape))| {
                    let plane = program.planes.as_ref().map(|planes| planes[k].as_slice());
                    T::kernel(saved, plane, shape, zero)
                })
                .collect::<RusticolResult<Vec<_>>>()
        };
        let weights_of = |program: &Interactions| -> Vec<Complex<T>> {
            program
                .weights
                .iter()
                .map(|[re, im]| complex(re, im))
                .collect()
        };
        let kernels = kernels_of(&self.interactions)?;
        let edge_weights = weights_of(&self.interactions);
        let (counterterm_kernels, counterterm_edge_weights) = match &self.counterterm_trees {
            Some(ct) => (kernels_of(&ct.interactions)?, weights_of(&ct.interactions)),
            None => (Vec::new(), Vec::new()),
        };
        let weights = self
            .weights
            .iter()
            .map(|([re, im], power)| {
                let mut scale = cast(zero, &Rational::from(1));
                for _ in 0..power.unsigned_abs() {
                    scale = if *power > 0 {
                        scale / root.clone()
                    } else {
                        scale * root.clone()
                    };
                }
                let w = complex(re, im);
                Complex::new(w.re * scale.clone(), w.im * scale)
            })
            .collect();
        let interference = self
            .counterterms
            .as_ref()
            .map(|ct| ct.interference.runtime(zero));
        let metric = self
            .metric
            .as_ref()
            .map(|entries| SquaredMetric::build(self.squared.len(), self.components, entries, zero))
            .transpose()?;
        let columns = self
            .columns
            .as_ref()
            .map(|columns| {
                columns
                    .programs
                    .iter()
                    .map(|program| program.runtime(zero))
                    .collect()
            })
            .unwrap_or_default();
        Ok(TreeRuntime {
            parameters,
            kernels,
            edge_weights,
            counterterm_kernels,
            counterterm_edge_weights,
            weights,
            metric,
            average: cast(zero, &self.average),
            interference,
            columns,
            forks: Forks::default(),
            counterterm_forks: Forks::default(),
            scratch: InteractionScratch::default(),
            parameter_outputs: None,
            guards_passed: None,
        })
    }

    /// Set the observable columns (`loops/v2/native_observables.py`; JSON
    /// `ColumnsFile`): each point then also forms every column's Born and
    /// counterterm/field interferences (`TreeInputs::columns`). Needs the
    /// counterterm components, whose interference layout the columns share.
    /// Build the runtime after setting them.
    pub fn set_columns(&mut self, json: &[u8]) -> RusticolResult<()> {
        let mut file: ColumnsFile =
            serde_json::from_slice(json).map_err(|e| invalid(format!("columns: {e}")))?;
        // Each metric is loaded once (the columns share them by index).
        let mut metrics: Vec<Option<MetricCells>> = Vec::with_capacity(file.cells.len());
        for cells in std::mem::take(&mut file.cells) {
            metrics.push(cells.map(load_cells).transpose()?);
        }
        // Columns need the counterterm interference layout; a program
        // without counterterms (the certified-scaleless companion's) takes
        // the spin sources only.
        let ct = self.counterterms.as_ref();
        require(
            ct.is_some() || file.columns.is_empty(),
            "observable columns need the counterterm components",
        )?;
        let basis = ct.map_or(0, |ct| ct.layout.basis);
        let flags = |kept: &Option<Vec<usize>>, count: usize, what: &str| {
            kept.as_ref()
                .map(|kept| {
                    let mut flags = vec![false; count];
                    for &k in kept {
                        if k >= count {
                            return Err(invalid(format!("a column's {what} index")));
                        }
                        flags[k] = true;
                    }
                    Ok(flags)
                })
                .transpose()
        };
        // One interference per distinct (program, metric) pair.
        let mut index: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut programs = Vec::new();
        let mut interference = |program: usize, cells: usize| -> RusticolResult<usize> {
            if let Some(&found) = index.get(&(program, cells)) {
                return Ok(found);
            }
            let ct = ct.expect("columns need counterterms");
            let layout = &ct.layout;
            let record = file
                .programs
                .get(program)
                .ok_or_else(|| invalid("a column's program index"))?;
            let metric = match metrics
                .get(cells)
                .ok_or_else(|| invalid("a column's metric index"))?
            {
                Some(metric) => metric.clone(),
                // The Born metric: the counterterm interference's own cells.
                None => ct.interference.cells().clone(),
            };
            programs.push(Interference::new(
                layout.basis,
                layout.orders,
                layout.tensors,
                metric,
                &layout.born,
                &layout.ket,
                layout.vectors,
                load_entries(&record.entries)?,
                record.outputs.clone(),
                ct.couplings,
                layout.depth,
            )?);
            index.insert((program, cells), programs.len() - 1);
            Ok(programs.len() - 1)
        };
        let mut columns = Vec::with_capacity(file.columns.len());
        for column in &file.columns {
            let record = file
                .programs
                .get(column.program)
                .ok_or_else(|| invalid("a column's program index"))?;
            require(
                record.born_outputs <= record.outputs.len(),
                "a column's Born outputs",
            )?;
            columns.push(Column {
                direct: interference(column.program, column.cells)?,
                swapped: column
                    .swapped
                    .map(|cells| interference(column.program, cells))
                    .transpose()?,
                born_outputs: record.born_outputs,
                rows: flags(&column.rows, self.rows, "row")?,
                basis: flags(&column.basis, basis, "basis element")?,
            });
        }
        // The records number the stored program's states: relabelled into
        // the compacted ones (`compact`).
        let slots =
            |records: &[(usize, usize, String, String)], size: usize, counterterms: bool| {
                let mut out: SourceSlots = BTreeMap::new();
                for (leg, start, re, im) in records {
                    let start = self
                        .relabelled_source_slot(*start, counterterms)
                        .ok_or_else(|| invalid("a spin-source slot"))?;
                    require(
                        *leg >= 1 && *leg <= self.legs && start + 4 <= size,
                        "a spin-source slot",
                    )?;
                    out.entry(*leg)
                        .or_default()
                        .push((start, [exact(re)?, exact(im)?]));
                }
                Ok::<_, RusticolError>(out)
            };
        let counterterm_size = self
            .counterterm_trees
            .as_ref()
            .map_or(0, |ct| ct.layout.size);
        let restricts = !columns.is_empty();
        self.columns = Some(Columns {
            programs,
            columns,
            trees: slots(&file.trees, self.state_size, false)?,
            counterterms: slots(&file.counterterms, counterterm_size, true)?,
        });
        // Observable columns of a plan that keeps some Born rows: the
        // program evaluates what their kept rows read (`rows`), on states
        // compacted again.
        if restricts && let Some(restriction) = self.restriction.take() {
            self.restrict_rows(restriction);
            if self.slot_maps.is_some() {
                self.compact_states();
            }
        }
        Ok(())
    }

    /// Whether the program forms the counterterm and external-field
    /// components.
    pub fn has_counterterms(&self) -> bool {
        self.counterterms.is_some()
    }

    /// Whether observable columns have been attached (`set_columns`).
    pub fn has_columns(&self) -> bool {
        self.columns.is_some()
    }

    /// Number of Born helicity rows in this tree program.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether the tree program was already row-restricted at load time.
    pub fn is_row_restricted(&self) -> bool {
        self.closure_rows.is_some()
    }

    /// The native inputs of a batch: `momenta` are the plan's all-incoming
    /// momenta per point (initial legs as given, final legs negated) and
    /// `constants` the plan's kernel constants. Without `poles` the
    /// counterterm outputs of a nonzero epsilon power stay zero and the
    /// pole-only coupling slots are not evaluated.
    #[allow(clippy::too_many_arguments)]
    pub fn inputs<T: TreeCarrier>(
        &self,
        runtime: &mut TreeRuntime<T>,
        plan: &LoopProgramV4,
        batch: &TreeBatch<T>,
        momenta: &[Vec<Rational>],
        constants: &[Complex<T>],
        poles: bool,
        zero: &T,
    ) -> RusticolResult<TreeInputs<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        self.inputs_with(runtime, plan, batch, momenta, constants, poles, None, zero)
    }

    /// `inputs` with per point spin sources (`sources`; the observable
    /// columns' spin-source slots, `set_columns`): each listed leg's
    /// wavefunction is the given vector times its source's crossing phase in
    /// the trees and the counterterm program, and the point's Born
    /// components vanish outside its kept rows.
    #[allow(clippy::too_many_arguments)]
    pub fn inputs_with<T: TreeCarrier>(
        &self,
        runtime: &mut TreeRuntime<T>,
        plan: &LoopProgramV4,
        batch: &TreeBatch<T>,
        momenta: &[Vec<Rational>],
        constants: &[Complex<T>],
        poles: bool,
        sources: Option<&[PointSources<T>]>,
        zero: &T,
    ) -> RusticolResult<TreeInputs<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        self.inputs_loop_side(
            runtime, plan, batch, momenta, constants, poles, sources, None, zero,
        )
    }

    /// `inputs_with` with per point loop-side sources (`loop_sources`, one
    /// `LoopSources` per point; the asymmetric Ward mode): each listed vector
    /// leg's wavefunction is the given vector times its source's crossing
    /// phase (every helicity source of the leg, as a spin source) in a second
    /// run of the trees and in the counterterm program, on top of the spin
    /// sources. The physical run gives the plan's Born components (the seeds'
    /// bra), every Born component (`amplitudes`) and `|A0|²`; the loop-side
    /// run gives the block rows, the counterterm kets and the external-field
    /// insertions' Born ket, and `loop_born` the Born interference of the
    /// physical bra with the loop-side ket. The vectors need the full tree
    /// kernels (the complete Yang-Mills vertex, the only one a model lowers:
    /// the currents they feed are not conserved). Observable columns are refused
    /// with loop-side sources (they run the inclusive outputs).
    ///
    /// The batch is filled `fill_points` points at a time
    /// ([`TREE_FILL_BUDGET`] of state, `inputs_chunked`).
    #[allow(clippy::too_many_arguments)]
    pub fn inputs_loop_side<T: TreeCarrier>(
        &self,
        runtime: &mut TreeRuntime<T>,
        plan: &LoopProgramV4,
        batch: &TreeBatch<T>,
        momenta: &[Vec<Rational>],
        constants: &[Complex<T>],
        poles: bool,
        sources: Option<&[PointSources<T>]>,
        loop_sources: Option<&[LoopSources<T>]>,
        zero: &T,
    ) -> RusticolResult<TreeInputs<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        let chunk = self.fill_points::<T>(momenta.len(), loop_sources.is_some(), TREE_FILL_BUDGET);
        self.inputs_chunked(
            runtime,
            plan,
            batch,
            momenta,
            constants,
            poles,
            sources,
            loop_sources,
            chunk,
            None,
            zero,
        )
    }

    /// Complex state values one point of a fill holds: the trees' state
    /// (twice with loop-side sources) and the counterterm program's.
    pub fn state_values(&self, loop_side: bool) -> usize {
        self.state_size * (1 + usize::from(loop_side))
            + self
                .counterterm_trees
                .as_ref()
                .map_or(0, |ct| ct.layout.size)
    }

    /// Complex values per point of the executor's batch inputs a fill forms:
    /// the block rows and the plan's Born components.
    pub fn row_values(&self) -> usize {
        self.block_rows
            .iter()
            .map(|&(_, dimension, _)| dimension)
            .sum::<usize>()
            + self.rows * self.plan_components.len()
    }

    /// Points per tree fill of a batch of `points` points whose states fit
    /// in `budget` bytes (at least one point; arbitrary-precision limbs
    /// excluded): a whole number of the root closures' 8-point lane runs
    /// when 8 points fit (`lane_runs`), the whole batch when it fits.
    pub fn fill_points<T>(&self, points: usize, loop_side: bool, budget: usize) -> usize {
        let point = self.state_values(loop_side).max(1) * std::mem::size_of::<Complex<T>>();
        let fit = (budget / point).max(1);
        if fit >= points {
            points.max(1)
        } else if fit >= 8 {
            fit / 8 * 8
        } else {
            fit
        }
    }

    /// `inputs_loop_side` filling `chunk` points at a time: the trees' and
    /// the counterterm program's states, root closures and interferences of
    /// one chunk, then the next. Kernel rows are independent and the root
    /// closures run one point per lane in its scalar order, so every
    /// point's outputs are bitwise those of a single fill of the batch
    /// (which a chunk of at least the batch, or per-point inputs of another
    /// length than the batch, run).
    #[allow(clippy::too_many_arguments)]
    pub fn inputs_chunked<T: TreeCarrier>(
        &self,
        runtime: &mut TreeRuntime<T>,
        plan: &LoopProgramV4,
        batch: &TreeBatch<T>,
        momenta: &[Vec<Rational>],
        constants: &[Complex<T>],
        poles: bool,
        sources: Option<&[PointSources<T>]>,
        loop_sources: Option<&[LoopSources<T>]>,
        chunk: usize,
        rows: Option<&TreeRows>,
        zero: &T,
    ) -> RusticolResult<TreeInputs<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        let points = momenta.len();
        let whole = chunk == 0
            || chunk >= points
            || !batch.holds(points)
            || sources.is_some_and(|sources| sources.len() != points)
            || loop_sources.is_some_and(|sources| sources.len() != points);
        if whole {
            return self.fill_chunk(
                runtime,
                plan,
                batch,
                momenta,
                constants,
                poles,
                sources,
                loop_sources,
                rows,
                zero,
            );
        }
        let mut out: Option<TreeInputs<T>> = None;
        for first in (0..points).step_by(chunk) {
            let range = first..(first + chunk).min(points);
            let part = self.fill_chunk(
                runtime,
                plan,
                &batch.select(range.clone()),
                &momenta[range.clone()],
                constants,
                poles,
                sources.map(|sources| &sources[range.clone()]),
                loop_sources.map(|sources| &sources[range.clone()]),
                rows,
                zero,
            )?;
            match &mut out {
                Some(out) => out.append(part),
                None => out = Some(part),
            }
        }
        Ok(out.expect("a chunked batch has points"))
    }

    /// One fill of `inputs_loop_side`: every point of `momenta` at once.
    #[allow(clippy::too_many_arguments)]
    fn fill_chunk<T: TreeCarrier>(
        &self,
        runtime: &mut TreeRuntime<T>,
        plan: &LoopProgramV4,
        batch: &TreeBatch<T>,
        momenta: &[Vec<Rational>],
        constants: &[Complex<T>],
        poles: bool,
        sources: Option<&[PointSources<T>]>,
        loop_sources: Option<&[LoopSources<T>]>,
        rows: Option<&TreeRows>,
        zero: &T,
    ) -> RusticolResult<TreeInputs<T>>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        if let Some(loop_sources) = loop_sources {
            require(
                loop_sources.len() == momenta.len(),
                "loop-side sources per point",
            )?;
            require(
                self.columns
                    .as_ref()
                    .is_none_or(|columns| columns.columns.is_empty()),
                "loop-side sources run the inclusive outputs, not observable columns",
            )?;
        }
        // A call's row liveness drops rows only its points' sources zero;
        // amplitude mode's Born components are the plan's units, so a
        // dropped row there only loses counterterm kets the call does not
        // read (`TreeProgram::live_rows`). Structural zero-Born liveness drops
        // only rows whose Born closure is identically zero.
        require(
            rows.is_none()
                || rows.is_some_and(|rows| rows.structural)
                || (loop_sources.is_none() && (sources.is_some() || plan.amplitude)),
            "a row liveness needs the selection's sources",
        )?;
        if let Some(sources) = sources {
            require(
                sources.len() == momenta.len() && self.columns.is_some(),
                "spin sources per point need the observable columns",
            )?;
            let basis = self.counterterms.as_ref().map_or(0, |ct| ct.layout.basis);
            for point in sources {
                require(
                    point
                        .rows
                        .as_ref()
                        .is_none_or(|rows| rows.len() == self.rows),
                    "a point's kept rows",
                )?;
                require(
                    point.basis.as_ref().is_none_or(|kept| kept.len() == basis),
                    "a point's kept basis elements",
                )?;
            }
        }
        // Exact states under the key; plane applications touch no Symbolica
        // state.
        let _unlock = runtime
            .runs_exact_states()
            .then(crate::licence::unlock)
            .flatten();
        let points = momenta.len();
        require(
            batch.model.len() == points
                && batch
                    .model
                    .iter()
                    .all(|model| model.len() == self.model_count),
            "model parameter count",
        )?;
        require(batch.couplings.len() == self.couplings, "coupling count")?;
        if let Some(ct) = &self.counterterms {
            require(
                batch.counterterm_couplings.len() == points
                    && batch
                        .counterterm_couplings
                        .iter()
                        .all(|couplings| couplings.len() == ct.couplings),
                "counterterm coupling count",
            )?;
        }
        if let Some(ct) = &self.counterterm_trees {
            require(
                batch.counterterm_model.len() == points
                    && batch
                        .counterterm_model
                        .iter()
                        .all(|model| model.len() == ct.layout.model_block),
                "counterterm program model parameter count",
            )?;
        }
        require(constants.len() == plan.constants, "kernel constant count")?;
        let czero = Complex::new(zero.clone(), zero.clone());
        // Incoming momenta per point and leg, in the carrier.
        let mut incoming = Vec::with_capacity(points);
        for point in momenta {
            require(point.len() == 4 * self.legs, "momentum components")?;
            incoming.push(
                point
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| p.each_ref().map(|x| cast(zero, x)))
                    .collect::<Vec<[T; 4]>>(),
            );
        }
        let masses: BTreeMap<i32, T> = batch
            .masses
            .iter()
            .map(|(&pdg, mass)| (pdg, cast(zero, mass)))
            .chain(
                batch
                    .derived_masses
                    .iter()
                    .map(|(&pdg, mass)| (pdg, mass.clone())),
            )
            .collect();
        // The tree state of every point.
        let layout = StateLayout {
            size: self.state_size,
            model_offset: self.model_offset,
            model_block: self.model_count,
        };
        let started = std::time::Instant::now();
        let mut states = Self::states(
            layout,
            &self.sources,
            &self.momentum_slots,
            &self.initial,
            &incoming,
            &masses,
            &batch.model,
            self.legs,
            zero,
        )?;
        if let (Some(sources), Some(columns)) = (sources, &self.columns) {
            Self::override_sources(&mut states, layout.size, &columns.trees, sources, zero)?;
        }
        // The loop side's states: the physical ones with each point's
        // loop-side vectors in their legs' vector source slots.
        let mut loop_states = match loop_sources {
            Some(loop_sources) => {
                let mut loop_states = states.clone();
                Self::override_loop_sources(
                    &mut loop_states,
                    layout.size,
                    &self.sources,
                    loop_sources,
                    zero,
                )?;
                Some(loop_states)
            }
            None => None,
        };
        for states in std::iter::once(&mut states).chain(loop_states.as_mut()) {
            self.scale_photons(states, layout.size, &self.sources, batch)?;
        }
        for states in std::iter::once(&mut states).chain(loop_states.as_mut()) {
            run_interactions_with(
                &self.interactions,
                layout,
                &mut runtime.kernels,
                Some(&mut runtime.forks),
                &runtime.edge_weights,
                states,
                points,
                true,
                rows.map(|rows| &rows.trees),
                &czero,
                &mut runtime.scratch,
            )?;
        }
        // The counterterm program's state of every point (empty without it).
        let counterterm_states = match &self.counterterm_trees {
            Some(ct) => {
                let mut ct_states = Self::states(
                    ct.layout,
                    &ct.sources,
                    &ct.momentum_slots,
                    &self.initial,
                    &incoming,
                    &masses,
                    &batch.counterterm_model,
                    self.legs,
                    zero,
                )?;
                if let (Some(sources), Some(columns)) = (sources, &self.columns) {
                    Self::override_sources(
                        &mut ct_states,
                        ct.layout.size,
                        &columns.counterterms,
                        sources,
                        zero,
                    )?;
                }
                // Counterterm currents are loop side only.
                if let Some(loop_sources) = loop_sources {
                    Self::override_loop_sources(
                        &mut ct_states,
                        ct.layout.size,
                        &ct.sources,
                        loop_sources,
                        zero,
                    )?;
                }
                self.scale_photons(&mut ct_states, ct.layout.size, &ct.sources, batch)?;
                run_interactions_with(
                    &ct.interactions,
                    ct.layout,
                    &mut runtime.counterterm_kernels,
                    Some(&mut runtime.counterterm_forks),
                    &runtime.counterterm_edge_weights,
                    &mut ct_states,
                    points,
                    poles,
                    rows.and_then(|rows| rows.counterterms.as_ref()),
                    &czero,
                    &mut runtime.scratch,
                )?;
                ct_states
            }
            None => Vec::new(),
        };
        let counterterm_size = self
            .counterterm_trees
            .as_ref()
            .map_or(0, |ct| ct.layout.size);
        let mut out = TreeInputs {
            block_rows: Vec::with_capacity(points),
            born: Vec::with_capacity(points),
            amplitudes: Vec::with_capacity(points),
            born_squared: runtime.metric.is_some().then(|| Vec::with_capacity(points)),
            loop_born: (runtime.metric.is_some() && loop_states.is_some())
                .then(|| Vec::with_capacity(points)),
            counterterms: self
                .counterterms
                .as_ref()
                .map(|_| Vec::with_capacity(points)),
            columns: self.columns.as_ref().map(|_| Vec::with_capacity(points)),
            kets: (plan.amplitude && self.counterterms.is_some())
                .then(|| Vec::with_capacity(points)),
            seconds: Vec::with_capacity(3),
        };
        out.seconds
            .push(("trees: programs", started.elapsed().as_secs_f64()));
        let started = std::time::Instant::now();
        // The root closures of every point, lanes of points at a time.
        let momenta_exact = momenta;
        let momenta: Vec<Vec<[T; 4]>> = incoming
            .iter()
            .map(|point| self.mask_momenta(point, zero))
            .collect();
        let states = (states.as_slice(), self.state_size);
        // The loop side's trees: the loop-side run, else the physical one.
        let loop_side = loop_states.as_ref().map_or(states, |loop_states| {
            (loop_states.as_slice(), self.state_size)
        });
        let counterterm_states = (counterterm_states.as_slice(), counterterm_size);
        let closure_rows = rows.map(|rows| rows.closure_rows.as_slice());
        let ct_closure_rows = rows.map(|rows| {
            rows.ct_closure_rows
                .as_deref()
                .unwrap_or(rows.closure_rows.as_slice())
        });
        let born_closure = |states| {
            self.close_planned(
                &self.closure_plan,
                &self.terms,
                None,
                &runtime.weights,
                &vec![batch.couplings.as_slice(); points],
                None,
                closure_rows,
                self.components,
                plan,
                &momenta,
                states,
                counterterm_states,
                constants,
                zero,
            )
        };
        let mut amplitudes = born_closure(states);
        // Certified Born partner reconstruction (`parity::BornPartners`):
        // the partners of the representatives the closures ran, by exact
        // component exchange and negation, before any masking, interference,
        // squaring or conversion. Only with the physical sources (spin or
        // loop-side sources need their own proofs) and finite values in the
        // trees' state and the amplitudes (a nonfinite current the skipped
        // partner closures would have read; certified Born closures read no
        // counterterm state): otherwise the fill replays without it.
        if let Some(rows) = rows
            && let Some(partners) = rows.born_partners.as_deref()
        {
            let fallback = rows
                .fallback
                .as_deref()
                .ok_or_else(|| invalid("a Born reconstruction without its fallback liveness"))?;
            let finite = |values: &[Complex<T>]| {
                values
                    .iter()
                    .all(|value| value.re.is_finite() && value.im.is_finite())
            };
            let replay = sources.is_some()
                || loop_sources.is_some()
                || !finite(states.0)
                || !amplitudes.iter().all(|point| finite(point));
            if replay {
                return self.fill_chunk(
                    runtime,
                    plan,
                    batch,
                    momenta_exact,
                    constants,
                    poles,
                    sources,
                    loop_sources,
                    Some(fallback),
                    zero,
                );
            }
            for point in &mut amplitudes {
                partners.reconstruct(point, self.components);
            }
        }
        // The loop side's Born amplitudes (the external-field insertions'
        // ket), with loop-side sources.
        let mut loop_amplitudes = loop_states.as_ref().map(|_| born_closure(loop_side));
        let kets = match (&self.counterterms, &runtime.interference) {
            (Some(ct), Some(_)) => self.close_planned(
                &ct.closure_plan,
                &ct.terms,
                Some(ct.finite_slot.as_slice()),
                &runtime.weights,
                &batch
                    .counterterm_couplings
                    .iter()
                    .map(Vec::as_slice)
                    .collect::<Vec<_>>(),
                (!poles).then_some(ct.finite_slot.as_slice()),
                ct_closure_rows,
                ct.components,
                plan,
                &momenta,
                loop_side,
                counterterm_states,
                constants,
                zero,
            ),
            _ => Vec::new(),
        };
        out.seconds
            .push(("trees: closures", started.elapsed().as_secs_f64()));
        let started = std::time::Instant::now();
        // Zero any per-point dropped rows on Born amplitudes up front so the
        // batched counterterm interference and Born squaring see masked amplitudes.
        if let Some(sources) = sources {
            for (index, src) in sources.iter().enumerate() {
                if let Some(kept) = src.rows.as_deref() {
                    for amps in std::iter::once(&mut amplitudes[index])
                        .chain(loop_amplitudes.as_mut().map(|l| &mut l[index]))
                    {
                        for (row, keep) in kept.iter().enumerate() {
                            if !keep {
                                for value in &mut amps[row * self.components..][..self.components] {
                                    *value = czero.clone();
                                }
                            }
                        }
                    }
                }
            }
        }
        // Per point its columns, block rows, counterterm interferences, Born
        // components, kets and |A0|² (`point_inputs`), then pushed in point
        // order: on several threads the points run in parallel (each point's
        // operations are its own, so the values do not depend on the count).
        let shared = SharedRuntime {
            columns: &runtime.columns,
            interference: runtime.interference.as_ref(),
            metric: runtime.metric.as_ref(),
            average: &runtime.average,
        };
        let wanted = Wanted {
            columns: out.columns.is_some(),
            counterterms: out.counterterms.is_some(),
            kets: out.kets.is_some(),
            born_squared: out.born_squared.is_some(),
            loop_born: out.loop_born.is_some(),
        };
        let ct_mask = rows.and_then(|r| r.ct_closure_rows.as_deref());
        let mut batch_counterterms: Option<Vec<Vec<T>>> =
            if let (Some(ct), Some(interference), true) =
                (&self.counterterms, shared.interference, wanted.counterterms)
            {
                let kept_rows_vec: Option<Vec<Option<&[bool]>>> = match (sources, ct_mask) {
                    (Some(srcs), _) => Some(srcs.iter().map(|s| s.rows.as_deref()).collect()),
                    (None, Some(mask)) => Some(vec![Some(mask); points]),
                    (None, None) => None,
                };
                let raw = ct.interference.evaluate_batch(
                    interference,
                    &amplitudes,
                    loop_amplitudes.as_deref(),
                    self.components,
                    &kets,
                    ct.components,
                    self.rows,
                    kept_rows_vec.as_deref(),
                    &batch.counterterm_couplings,
                    poles,
                    zero,
                );
                Some(
                    raw.into_iter()
                        .map(|values| {
                            values
                                .into_iter()
                                .map(|value| value / shared.average.clone())
                                .collect()
                        })
                        .collect(),
                )
            } else {
                None
            };
        // Born squaring keeps its own rows (a certified parity half), else
        // the counterterms'.
        let square_mask = rows.and_then(|r| {
            r.born_square_rows
                .as_deref()
                .or(r.ct_closure_rows.as_deref())
        });
        let mut batch_born_squared: Option<Vec<Vec<T>>> = wanted.born_squared.then(|| {
            let metric = shared.metric.expect("a runtime Born metric");
            self.squared_batch(
                shared.average,
                metric,
                &amplitudes,
                &amplitudes,
                square_mask,
                zero,
            )
        });
        let mut batch_loop_born: Option<Vec<Vec<T>>> = match (wanted.loop_born, &loop_amplitudes) {
            (true, Some(ket)) => {
                let metric = shared.metric.expect("a runtime Born metric");
                Some(self.squared_batch(
                    shared.average,
                    metric,
                    &amplitudes,
                    ket,
                    square_mask,
                    zero,
                ))
            }
            _ => None,
        };
        let kets = &kets;
        // The loop side's state value of component `c` at point `index`
        // (slot major).
        let loop_state = loop_side.0;
        let point_inputs = |index: usize,
                            amplitudes: Vec<Complex<T>>,
                            counterterms_out: Option<Vec<T>>,
                            born_squared: Option<Vec<T>>,
                            loop_born: Option<Vec<T>>|
         -> PointInputs<T> {
            let kept_rows = sources.and_then(|sources| sources[index].rows.as_deref());
            let kept_basis = sources.and_then(|sources| sources[index].basis.as_deref());
            let mut columns_out = None;
            if let (Some(columns), true) = (
                self.columns.as_ref().filter(|c| !c.columns.is_empty()),
                wanted.columns,
            ) {
                let ct = self
                    .counterterms
                    .as_ref()
                    .expect("columns need counterterms");
                let couplings = &batch.counterterm_couplings[index];
                let every = vec![true; self.rows];
                let mut values = Vec::with_capacity(columns.columns.len());
                for column in &columns.columns {
                    // The column's bra basis elements and the point's.
                    let basis: Option<std::borrow::Cow<'_, [bool]>> =
                        match (column.basis.as_deref(), kept_basis) {
                            (Some(own), Some(kept)) => Some(std::borrow::Cow::Owned(
                                own.iter().zip(kept).map(|(a, b)| *a && *b).collect(),
                            )),
                            (own, kept) => own.or(kept).map(std::borrow::Cow::Borrowed),
                        };
                    let keep: Vec<bool> = (0..self.rows)
                        .map(|row| {
                            column.rows.as_ref().is_none_or(|rows| rows[row])
                                && kept_rows.is_none_or(|kept| kept[row])
                        })
                        .collect();
                    let keep = if keep.iter().all(|k| *k) {
                        &every
                    } else {
                        &keep
                    };
                    let evaluate = |program: usize| {
                        columns.programs[program].evaluate_complex(
                            &shared.columns[program],
                            &amplitudes,
                            None,
                            self.components,
                            &kets[index],
                            ct.components,
                            keep,
                            basis.as_deref(),
                            couplings,
                            poles,
                            zero,
                        )
                    };
                    let mut column_values = evaluate(column.direct);
                    let other = column.swapped.map(evaluate);
                    for (k, value) in column_values.iter_mut().enumerate() {
                        if k < column.born_outputs {
                            // The Born: `observables._Assembly.result`
                            // divides it by the average.
                            continue;
                        }
                        // Python's `value + other.conjugate()`, divided by
                        // the average as `_Assembly._local` does.
                        let conjugate = match &other {
                            Some(other) => other[k].conj(),
                            None => value.conj(),
                        };
                        *value += conjugate;
                        *value = Complex::new(
                            value.re.clone() / shared.average.clone(),
                            value.im.clone() / shared.average.clone(),
                        );
                    }
                    values.push(column_values);
                }
                columns_out = Some(values);
            }
            let mut rows = Vec::new();
            let state = |c: usize| &loop_state[c * points + index];
            for &(start, dimension, sign) in &self.block_rows {
                for value in (start..start + dimension).map(state) {
                    rows.push(if sign < 0 {
                        -value.clone()
                    } else {
                        value.clone()
                    });
                }
            }
            for &(row, start, sign) in &self.block_row_terms {
                let dimension = self.block_rows[row].1;
                let offset = self.block_row_offsets[row];
                for (target, value) in rows[offset..offset + dimension]
                    .iter_mut()
                    .zip((start..start + dimension).map(state))
                {
                    *target += if sign < 0 {
                        -value.clone()
                    } else {
                        value.clone()
                    };
                }
            }
            let block_rows = rows;
            let mut born = Vec::with_capacity(self.rows * self.plan_components.len());
            if plan.amplitude {
                // Amplitude mode (R1): the plan's one unit Born component per
                // row, the seeds reading c_{c,t} directly.
                let one = Complex::new(zero.one(), zero.zero());
                born.resize(self.rows * plan.born_components, one);
            } else {
                for row in amplitudes.chunks_exact(self.components) {
                    for component in &self.plan_components {
                        born.push(component.map_or_else(|| czero.clone(), |j| row[j].clone()));
                    }
                }
            }
            let kets_out = wanted
                .kets
                .then(|| kets.get(index).cloned().unwrap_or_default());
            PointInputs {
                columns: columns_out,
                block_rows,
                counterterms: counterterms_out,
                born,
                kets: kets_out,
                born_squared,
                loop_born,
                amplitudes,
            }
        };
        let ct_vec: Vec<Option<Vec<T>>> = match batch_counterterms.take() {
            Some(v) => v.into_iter().map(Some).collect(),
            None => (0..points).map(|_| None).collect(),
        };
        let bs_vec: Vec<Option<Vec<T>>> = match batch_born_squared.take() {
            Some(v) => v.into_iter().map(Some).collect(),
            None => (0..points).map(|_| None).collect(),
        };
        let lb_vec: Vec<Option<Vec<T>>> = match batch_loop_born.take() {
            Some(v) => v.into_iter().map(Some).collect(),
            None => (0..points).map(|_| None).collect(),
        };
        if rayon::current_num_threads() > 1 && points > 1 && wanted.columns {
            let records: Vec<PointInputs<T>> = amplitudes
                .into_par_iter()
                .zip(ct_vec)
                .zip(bs_vec)
                .zip(lb_vec)
                .enumerate()
                .map(|(index, (((amplitudes, ct), bs), lb))| {
                    point_inputs(index, amplitudes, ct, bs, lb)
                })
                .collect();
            for record in records {
                out.push_point(record);
            }
        } else {
            for (index, (((amplitudes, ct), bs), lb)) in amplitudes
                .into_iter()
                .zip(ct_vec)
                .zip(bs_vec)
                .zip(lb_vec)
                .enumerate()
            {
                out.push_point(point_inputs(index, amplitudes, ct, bs, lb));
            }
        }
        out.seconds
            .push(("trees: interferences", started.elapsed().as_secs_f64()));
        Ok(out)
    }

    /// The states of a batch's points for one interaction program, slot
    /// major ([`StateLayout`]: component `c` of point `p` at `c * points +
    /// p`): the external wavefunctions, the all-outgoing momentum of every
    /// momentum slot and the model parameter values (`models`, per point).
    /// Each point's sources are filled into a row of the source slots'
    /// extent (`legs` legs) and copied into the state; the zero fill runs on
    /// the pool ([`zeroed`]).
    #[allow(clippy::too_many_arguments)]
    fn states<T: TreeCarrier>(
        layout: StateLayout,
        sources: &SchemaSources,
        momentum_slots: &[(usize, u64)],
        initial: &[bool],
        incoming: &[Vec<[T; 4]>],
        masses: &BTreeMap<i32, T>,
        models: &[Vec<T>],
        legs: usize,
        zero: &T,
    ) -> RusticolResult<Vec<Complex<T>>> {
        let czero = Complex::new(zero.clone(), zero.clone());
        let points = incoming.len();
        let mut states = zeroed(points * layout.size, &czero);
        // The source slots lie below `extent` (a source's slot outside the
        // state is refused, as the point-major fill refused it).
        let extent = (1..=legs)
            .flat_map(|leg| sources.leg_slots(leg))
            .map(|(_, stop)| stop)
            .max()
            .unwrap_or(0);
        require(extent <= layout.size, "a source slot outside the state")?;
        let mut row = vec![czero.clone(); extent];
        for (p, (point, model)) in incoming.iter().zip(models).enumerate() {
            let physical: Vec<[T; 4]> = point
                .iter()
                .zip(initial)
                .map(|(p, &initial)| {
                    if initial {
                        p.clone()
                    } else {
                        p.clone().map(|x| -x)
                    }
                })
                .collect();
            for value in &mut row {
                *value = czero.clone();
            }
            T::fill_sources(sources, masses, &physical, &mut row)?;
            for (c, value) in row.iter().enumerate() {
                states[c * points + p] = value.clone();
            }
            for &(start, mask) in momentum_slots {
                // All-outgoing momentum: minus the incoming sum.
                for mu in 0..4 {
                    let mut total = zero.clone();
                    for (leg, p) in point.iter().enumerate() {
                        if mask >> leg & 1 == 1 {
                            total -= p[mu].clone();
                        }
                    }
                    states[(start + mu) * points + p] = Complex::new(total, zero.clone());
                }
            }
            for (index, value) in model.iter().enumerate() {
                states[(layout.model_offset + index) * points + p] =
                    Complex::new(value.clone(), zero.clone());
            }
        }
        Ok(states)
    }

    /// Multiply every source of the on-shell external photons
    /// (`ParameterFile::photons`) by its point's sqrt(alpha(0) / alpha),
    /// after the spin and loop-side sources replaced theirs: one interaction
    /// program's states, `sources` its source fill. Every amplitude is
    /// linear in each leg's source, so each output takes
    /// (alpha(0) / alpha)^n, as the Python lane's scaled average
    /// (`assemble._PointEvaluation.average`) gives it.
    fn scale_photons<T: TreeCarrier>(
        &self,
        states: &mut [Complex<T>],
        size: usize,
        sources: &SchemaSources,
        batch: &TreeBatch<T>,
    ) -> RusticolResult<()> {
        let Some((_, legs)) = &self.parameters.photons else {
            return Ok(());
        };
        if size == 0 {
            return Ok(());
        }
        require(
            batch.photon_scales.len() * size == states.len(),
            "a photon source scale per point",
        )?;
        let slots: Vec<(usize, usize)> = legs
            .iter()
            .flat_map(|&leg| sources.leg_slots(leg))
            .collect();
        require(
            slots
                .iter()
                .all(|&(start, stop)| start <= stop && stop <= size),
            "a photon source slot outside the state",
        )?;
        // Slot major: component `c` of point `p` at `c * points + p`.
        let points = batch.photon_scales.len();
        for &(start, stop) in &slots {
            for values in states[start * points..stop * points].chunks_exact_mut(points) {
                for (value, scale) in values.iter_mut().zip(&batch.photon_scales) {
                    *value = Complex::new(
                        value.re.clone() * scale.clone(),
                        value.im.clone() * scale.clone(),
                    );
                }
            }
        }
        Ok(())
    }

    /// Write each point's spin-source vectors (times each slot's crossing
    /// phase) into the source slots of its legs.
    fn override_sources<T: TreeCarrier>(
        states: &mut [Complex<T>],
        size: usize,
        slots: &SourceSlots,
        sources: &[PointSources<T>],
        zero: &T,
    ) -> RusticolResult<()> {
        Self::write_vectors(
            states,
            size,
            slots,
            sources.iter().map(|point| point.vectors.as_slice()),
            zero,
        )
    }

    /// Write each point's loop-side vectors (times each slot's crossing
    /// phase) into the vector source slots of its legs in one interaction
    /// program's state; `sources` is that program's source fill, whose
    /// vector sources (`SchemaSources::vector_slots`) are the targets.
    fn override_loop_sources<T: TreeCarrier>(
        states: &mut [Complex<T>],
        size: usize,
        sources: &SchemaSources,
        loop_sources: &[LoopSources<T>],
        zero: &T,
    ) -> RusticolResult<()> {
        let mut slots: SourceSlots = BTreeMap::new();
        for (leg, start, [re, im]) in sources.vector_slots() {
            require(start + 4 <= size, "a vector source slot outside the state")?;
            // The phase as the Python lane reads it (`Decimal(str(x))`).
            let phase = [exact(&format!("{re:?}"))?, exact(&format!("{im:?}"))?];
            slots.entry(leg).or_default().push((start, phase));
        }
        Self::write_vectors(
            states,
            size,
            &slots,
            loop_sources.iter().map(Vec::as_slice),
            zero,
        )
    }

    /// Write per point its (leg, vector) pairs, times each slot's crossing
    /// phase, into the source slots of the legs (`slots`).
    fn write_vectors<'a, T: TreeCarrier + 'a>(
        states: &mut [Complex<T>],
        size: usize,
        slots: &SourceSlots,
        points: impl Iterator<Item = &'a [(usize, [Complex<T>; 4])]>,
        zero: &T,
    ) -> RusticolResult<()> {
        // Slot major: component `c` of point `p` at `c * count + p`.
        let count = states.len() / size.max(1);
        for (p, vectors) in points.enumerate().take(count) {
            for (leg, vector) in vectors {
                let found = slots
                    .get(leg)
                    .ok_or_else(|| invalid(format!("leg {leg} has no vector source slot")))?;
                for (start, [re, im]) in found {
                    require(start + 4 <= size, "a vector source slot outside the state")?;
                    let phase = Complex::new(cast(zero, re), cast(zero, im));
                    for (mu, component) in vector.iter().enumerate() {
                        states[(start + mu) * count + p] = component.clone() * phase.clone();
                    }
                }
            }
        }
        Ok(())
    }

    /// The incoming momentum sum of each closure slot's leg mask.
    fn mask_momenta<T: Carrier>(&self, incoming: &[[T; 4]], zero: &T) -> Vec<[T; 4]> {
        self.masks
            .iter()
            .map(|&mask| {
                [0, 1, 2, 3].map(|mu| {
                    let mut total = zero.clone();
                    for (leg, p) in incoming.iter().enumerate() {
                        if mask >> leg & 1 == 1 {
                            total += p[mu].clone();
                        }
                    }
                    total
                })
            })
            .collect()
    }

    /// The root closures of a batch's points: per point and Born row, every
    /// closure term's kernel on its blocks' rows (in the trees' or the
    /// counterterm program's state, each `(states, size)` with one state per
    /// point) and momenta (`momenta`: per point and leg mask), times its sign
    /// and per contribution its coupling (`couplings`: per point) and colour
    /// weight, accumulated into `width` components per row. `active`: the
    /// coupling slots to evaluate (none: all).
    ///
    /// The root closures of a batch's points via the deduplicated, factored-DAG
    /// [`ClosurePlan`] (built lazily once per Born/counterterm closure):
    /// - Identical `(kernel, layout, canonical_blocks, leg_masks)` terms are
    ///   merged into one kinematic group and sorted canonically, preserving
    ///   exact per-point and per-SIMD-width bitwise determinism across batches,
    ///   pole modes, thread counts, and pruned vs unpruned programs.
    /// - Each distinct `(kernel, layout)` polynomial is compiled into a
    ///   hash-consed factored DAG separating real momentum subexpressions
    ///   (hoisted once per group) from complex current subexpressions.
    /// - Batches with `points >= 4` vectorise across `L = 8` (tail `4/2/1`)
    ///   points per group; small batches (`points < 4`, including `b1`)
    ///   vectorise across `L = 8/4/2/1` live helicity rows per group with
    ///   broadcast scalar momenta and couplings.
    #[allow(clippy::too_many_arguments)]
    fn close_planned<T: Carrier>(
        &self,
        slot: &std::sync::OnceLock<ClosurePlan>,
        terms: &[Term],
        finite_slot: Option<&[bool]>,
        weights: &[Complex<T>],
        couplings: &[&[Complex<T>]],
        active: Option<&[bool]>,
        rows: Option<&[bool]>,
        width: usize,
        plan: &LoopProgramV4,
        momenta: &[Vec<[T; 4]>],
        states: (&[Complex<T>], usize),
        counterterm_states: (&[Complex<T>], usize),
        constants: &[Complex<T>],
        zero: &T,
    ) -> Vec<Vec<Complex<T>>> {
        let points = momenta.len();
        let czero = Complex::new(zero.clone(), zero.clone());
        let mut out = vec![vec![czero.clone(); self.rows * width]; points];
        if points == 0 || width == 0 || self.rows == 0 || terms.is_empty() {
            return out;
        }
        let kept_mask = RowSet::from_kept(self.rows, self.closure_rows.as_deref(), rows);
        if kept_mask.is_empty() {
            return out;
        }
        let cplan = slot.get_or_init(|| ClosurePlan::build(self, terms, finite_slot, plan));
        if cplan.groups.is_empty() {
            return out;
        }
        let ctx = ClosureCtx {
            program: self,
            cplan,
            weights,
            couplings,
            active,
            width,
            momenta,
            states,
            counterterm_states,
            constants,
        };
        if points >= 4 {
            // Each lane run writes its points' zeroed rows in place.
            for (first, count, lanes) in lane_runs(points) {
                let part = &mut out[first..first + count];
                match lanes {
                    8 => ctx.eval_points::<8>(first, part, &kept_mask, zero),
                    4 => ctx.eval_points::<4>(first, part, &kept_mask, zero),
                    2 => ctx.eval_points::<2>(first, part, &kept_mask, zero),
                    _ => ctx.eval_points::<1>(first, part, &kept_mask, zero),
                }
            }
        } else {
            for (p, target) in out.iter_mut().enumerate() {
                ctx.eval_single_point_rows(p, &kept_mask, target, zero);
            }
        }
        out
    }

    /// The Born root closure's execution order (its [`ClosurePlan`], the one
    /// the fills run): per group in order, a term of the group, the
    /// contributions (coupling, component, colour weight, sign) the group
    /// accumulates in order, and whether a row runs it, per row. Per row
    /// and component the fill accumulates exactly these contributions in
    /// this order (the parity proof of partner reconstruction compares the
    /// streams of two rows position by position).
    pub(super) fn born_closure_order(&self, plan: &LoopProgramV4) -> Vec<ClosureOrderGroup> {
        let cplan = self
            .closure_plan
            .get_or_init(|| ClosurePlan::build(self, &self.terms, None, plan));
        cplan
            .groups
            .iter()
            .map(|group| {
                let cs = group.contrib_start as usize;
                let ce = cs + group.contrib_len as usize;
                ClosureOrderGroup {
                    term: group.term as usize,
                    contributions: cplan.contribs[cs..ce]
                        .iter()
                        .map(|c| {
                            (
                                c.coupling as usize,
                                c.component as usize,
                                c.weight as usize,
                                c.sign,
                            )
                        })
                        .collect(),
                    rows: (0..self.rows)
                        .map(|row| group.row_mask.contains(row))
                        .collect(),
                }
            })
            .collect()
    }

    /// `Re <bra|M|ket>` per squared Born order across all points of a batch
    /// (divided by the average), streaming the compact colour metric across
    /// panels of live `(point, row)` pairs and skipping zero-Born rows.
    fn squared_batch<T: Carrier>(
        &self,
        average: &T,
        metric: &SquaredMetric<T>,
        bra: &[Vec<Complex<T>>],
        ket: &[Vec<Complex<T>>],
        kept_rows: Option<&[bool]>,
        zero: &T,
    ) -> Vec<Vec<T>> {
        let points = bra.len();
        let orders = self.squared.len();
        let mut out = vec![vec![zero.clone(); orders]; points];
        if points == 0 || orders == 0 || self.components == 0 {
            return out;
        }
        let same_bra_ket = std::ptr::eq(bra.as_ptr(), ket.as_ptr()) && bra.len() == ket.len();
        let comp = self.components;
        let mut live: Vec<(usize, usize)> = Vec::with_capacity(points * self.rows);
        for p in 0..points {
            let b_pt = &bra[p];
            let k_pt = &ket[p];
            for r in 0..self.rows {
                if kept_rows.is_some_and(|keep| !keep[r]) {
                    continue;
                }
                let b_row = &b_pt[r * comp..(r + 1) * comp];
                let b_nz = b_row.iter().any(|z| !z.re.is_zero() || !z.im.is_zero());
                if !b_nz {
                    continue;
                }
                if !same_bra_ket {
                    let k_row = &k_pt[r * comp..(r + 1) * comp];
                    if !k_row.iter().any(|z| !z.re.is_zero() || !z.im.is_zero()) {
                        continue;
                    }
                }
                live.push((p, r));
            }
        }
        if live.is_empty() {
            return out;
        }
        metric.accumulate_batch(bra, ket, same_bra_ket, comp, &live, &mut out, zero);
        for pt in &mut out {
            for val in pt.iter_mut() {
                *val = val.clone() / average.clone();
            }
        }
        out
    }
}

/// The runs (first point, points, lane width) a batch of `points` points
/// closes in: lanes of 8 points, then the remaining `points % 8` in one
/// chunk of the narrowest width that holds them (1, 2, 4 or 8; a chunk's
/// unused lanes repeat its run's last point and are dropped).
fn lane_runs(points: usize) -> Vec<(usize, usize, usize)> {
    let full = points / 8 * 8;
    let rest = points - full;
    let mut runs = Vec::with_capacity(2);
    if full > 0 {
        runs.push((0, full, 8));
    }
    if rest > 0 {
        runs.push((full, rest, rest.next_power_of_two()));
    }
    runs
}

// ------------------------------------------------------------------ closure DAG & plan

/// Compact bitset of Born helicity rows (inline for `rows <= 256`, covering up
/// to 8-parton full helicity tables without per-group heap allocations).
#[derive(Clone, Debug)]
enum RowSet {
    Bits256([u64; 4]),
    Words(Box<[u64]>),
}

/// Iterator of [`RowSet::intersection`].
struct RowIntersection<'a> {
    a: &'a [u64],
    b: &'a [u64],
    next_word: usize,
    words: usize,
    base: usize,
    bits: u64,
}

impl Iterator for RowIntersection<'_> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        while self.bits == 0 {
            if self.next_word >= self.words {
                return None;
            }
            self.bits = self.a[self.next_word] & self.b[self.next_word];
            self.base = self.next_word * 64;
            self.next_word += 1;
        }
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        Some(self.base + bit)
    }
}

impl RowSet {
    fn from_block(block: &[Option<usize>]) -> Self {
        let rows = block.len();
        if rows <= 256 {
            let mut words = [0u64; 4];
            for (r, slot) in block.iter().enumerate() {
                if slot.is_some() {
                    words[r / 64] |= 1u64 << (r % 64);
                }
            }
            Self::Bits256(words)
        } else {
            let mut words = vec![0u64; rows.div_ceil(64)];
            for (r, slot) in block.iter().enumerate() {
                if slot.is_some() {
                    words[r / 64] |= 1u64 << (r % 64);
                }
            }
            Self::Words(words.into_boxed_slice())
        }
    }

    fn from_kept(rows: usize, prog_kept: Option<&[bool]>, call_kept: Option<&[bool]>) -> Self {
        let kept = |r: usize| prog_kept.is_none_or(|k| k[r]) && call_kept.is_none_or(|k| k[r]);
        if rows <= 256 {
            let mut words = [0u64; 4];
            for r in 0..rows {
                if kept(r) {
                    words[r / 64] |= 1u64 << (r % 64);
                }
            }
            Self::Bits256(words)
        } else {
            let mut words = vec![0u64; rows.div_ceil(64)];
            for r in 0..rows {
                if kept(r) {
                    words[r / 64] |= 1u64 << (r % 64);
                }
            }
            Self::Words(words.into_boxed_slice())
        }
    }

    fn all(rows: usize) -> Self {
        if rows <= 256 {
            let mut words = [0u64; 4];
            for r in 0..rows {
                words[r / 64] |= 1u64 << (r % 64);
            }
            Self::Bits256(words)
        } else {
            let mut words = vec![0u64; rows.div_ceil(64)];
            for r in 0..rows {
                words[r / 64] |= 1u64 << (r % 64);
            }
            Self::Words(words.into_boxed_slice())
        }
    }

    fn from_indices(rows: usize, indices: &[usize]) -> Self {
        if rows <= 256 {
            let mut words = [0u64; 4];
            for &r in indices {
                words[r / 64] |= 1u64 << (r % 64);
            }
            Self::Bits256(words)
        } else {
            let mut words = vec![0u64; rows.div_ceil(64)];
            for &r in indices {
                words[r / 64] |= 1u64 << (r % 64);
            }
            Self::Words(words.into_boxed_slice())
        }
    }

    fn band(&self, start: usize, end: usize) -> Self {
        match self {
            Self::Bits256(w) => {
                let mut out = [0u64; 4];
                for (wi, &word) in w.iter().enumerate() {
                    let lo = wi * 64;
                    let hi = lo + 64;
                    if hi <= start || lo >= end || word == 0 {
                        continue;
                    }
                    let b0 = start.saturating_sub(lo);
                    let b1 = (end - lo).min(64);
                    let mask = if b1 - b0 == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << (b1 - b0)) - 1) << b0
                    };
                    out[wi] = word & mask;
                }
                Self::Bits256(out)
            }
            Self::Words(w) => {
                let mut out = vec![0u64; w.len()];
                for (wi, &word) in w.iter().enumerate() {
                    let lo = wi * 64;
                    let hi = lo + 64;
                    if hi <= start || lo >= end || word == 0 {
                        continue;
                    }
                    let b0 = start.saturating_sub(lo);
                    let b1 = (end - lo).min(64);
                    let mask = if b1 - b0 == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << (b1 - b0)) - 1) << b0
                    };
                    out[wi] = word & mask;
                }
                Self::Words(out.into_boxed_slice())
            }
        }
    }

    fn and_assign(&mut self, other: &Self) {
        match (self, other) {
            (Self::Bits256(a), Self::Bits256(b)) => {
                a[0] &= b[0];
                a[1] &= b[1];
                a[2] &= b[2];
                a[3] &= b[3];
            }
            (Self::Words(a), Self::Words(b)) => {
                for (x, &y) in a.iter_mut().zip(b.iter()) {
                    *x &= y;
                }
            }
            _ => unreachable!("RowSet variant mismatch"),
        }
    }

    /// Whether row `row` is in the set.
    fn contains(&self, row: usize) -> bool {
        let words: &[u64] = match self {
            Self::Bits256(b) => b,
            Self::Words(w) => w,
        };
        words
            .get(row / 64)
            .is_some_and(|word| (word >> (row % 64)) & 1 == 1)
    }

    fn is_empty(&self) -> bool {
        match self {
            Self::Bits256(w) => (w[0] | w[1] | w[2] | w[3]) == 0,
            Self::Words(w) => w.iter().all(|&x| x == 0),
        }
    }

    fn count_ones(&self) -> usize {
        match self {
            Self::Bits256(w) => {
                (w[0].count_ones() + w[1].count_ones() + w[2].count_ones() + w[3].count_ones())
                    as usize
            }
            Self::Words(w) => w.iter().map(|x| x.count_ones() as usize).sum(),
        }
    }

    #[inline(always)]
    fn intersects(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bits256(a), Self::Bits256(b)) => {
                ((a[0] & b[0]) | (a[1] & b[1]) | (a[2] & b[2]) | (a[3] & b[3])) != 0
            }
            (Self::Words(a), Self::Words(b)) => a.iter().zip(b.iter()).any(|(&x, &y)| (x & y) != 0),
            _ => unreachable!("RowSet variant mismatch"),
        }
    }

    #[inline(always)]
    fn for_each_intersection(&self, other: &Self, mut f: impl FnMut(usize)) {
        match (self, other) {
            (Self::Bits256(a), Self::Bits256(b)) => {
                for wi in 0..4 {
                    let mut m = a[wi] & b[wi];
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        f(wi * 64 + bit);
                        m &= m - 1;
                    }
                }
            }
            (Self::Words(a), Self::Words(b)) => {
                for (wi, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                    let mut m = x & y;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        f(wi * 64 + bit);
                        m &= m - 1;
                    }
                }
            }
            _ => unreachable!("RowSet variant mismatch"),
        }
    }

    /// The rows of [`Self::for_each_intersection`], in the same ascending
    /// order, as an iterator: a caller's loop body then stays in the caller
    /// and is compiled with the caller's target features, where a callback
    /// is a separate function compiled for the baseline.
    #[inline(always)]
    fn intersection<'a>(&'a self, other: &'a Self) -> RowIntersection<'a> {
        let (a, b): (&[u64], &[u64]) = match (self, other) {
            (Self::Bits256(a), Self::Bits256(b)) => (a, b),
            (Self::Words(a), Self::Words(b)) => (a, b),
            _ => unreachable!("RowSet variant mismatch"),
        };
        let words = a.len().min(b.len());
        RowIntersection {
            a,
            b,
            next_word: 0,
            words,
            base: 0,
            bits: 0,
        }
    }

    fn collect_intersection(&self, other: &Self, dst: &mut Vec<usize>) {
        dst.clear();
        self.for_each_intersection(other, |r| dst.push(r));
    }
}

/// Real-valued DAG operation (depends solely on momentum inputs, evaluated once
/// per closure group outside the helicity-row loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DagRealOp {
    AddRR(u32, u32),
    MulRR(u32, u32),
}

/// Complex-valued DAG operation evaluated per live helicity row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DagCplxOp {
    Const(u32),
    MulConstR(u32, u32),
    AddCC(u32, u32),
    MulRC(u32, u32),
    MulCC(u32, u32),
    MulConstC(u32, u32),
}

/// Factored, hash-consed DAG compiled once per distinct `(kernel, layout)`.
struct CompiledKernel {
    /// `(slot, mu)` per real momentum input (`real_regs[0..real_inputs.len()]`).
    real_inputs: Vec<(u32, u8)>,
    /// `(slot, component)` per complex current input (`cplx[0..cplx_inputs.len()]`).
    cplx_inputs: Vec<(u32, u32)>,
    /// Real operations written to `real_regs[real_inputs.len() + i]`.
    real_ops: Vec<DagRealOp>,
    /// Complex operations written to `cplx[cplx_inputs.len() + i]`.
    cplx_ops: Vec<DagCplxOp>,
    /// Output complex register index (`None` => identically zero).
    output: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
enum InputRef {
    Real(u32),
    Cplx(u32),
}

#[derive(Clone, Copy, Debug, Default)]
struct PolyVal {
    ones: u32,
    real: Option<u32>,
    cplx: Option<u32>,
}

struct DagBuilder {
    n_real_in: u32,
    n_cplx_in: u32,
    real_ops: Vec<DagRealOp>,
    cplx_ops: Vec<DagCplxOp>,
    real_cse: HashMap<DagRealOp, u32>,
    cplx_cse: HashMap<DagCplxOp, u32>,
    inputs: Vec<InputRef>,
}

impl DagBuilder {
    fn intern_real(&mut self, op: DagRealOp) -> u32 {
        let op = match op {
            DagRealOp::AddRR(a, b) => DagRealOp::AddRR(a.min(b), a.max(b)),
            DagRealOp::MulRR(a, b) => DagRealOp::MulRR(a.min(b), a.max(b)),
        };
        if let Some(&id) = self.real_cse.get(&op) {
            return id;
        }
        let id = u32::try_from(self.n_real_in as usize + self.real_ops.len())
            .expect("DAG real register index fits u32");
        self.real_ops.push(op);
        self.real_cse.insert(op, id);
        id
    }

    fn intern_cplx(&mut self, op: DagCplxOp) -> u32 {
        let op = match op {
            DagCplxOp::AddCC(a, b) => DagCplxOp::AddCC(a.min(b), a.max(b)),
            DagCplxOp::MulCC(a, b) => DagCplxOp::MulCC(a.min(b), a.max(b)),
            other => other,
        };
        if let Some(&id) = self.cplx_cse.get(&op) {
            return id;
        }
        let id = u32::try_from(self.n_cplx_in as usize + self.cplx_ops.len())
            .expect("DAG complex register index fits u32");
        self.cplx_ops.push(op);
        self.cplx_cse.insert(op, id);
        id
    }

    fn add_opt_rr(&mut self, a: Option<u32>, b: Option<u32>) -> Option<u32> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) => Some(self.intern_real(DagRealOp::AddRR(x, y))),
        }
    }

    fn add_opt_cc(&mut self, a: Option<u32>, b: Option<u32>) -> Option<u32> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) => Some(self.intern_cplx(DagCplxOp::AddCC(x, y))),
        }
    }

    fn add_pv(&mut self, a: PolyVal, b: PolyVal) -> PolyVal {
        PolyVal {
            ones: a.ones.checked_add(b.ones).expect("DAG unit count fits u32"),
            real: self.add_opt_rr(a.real, b.real),
            cplx: self.add_opt_cc(a.cplx, b.cplx),
        }
    }

    /// Compute `var^exp` (`exp >= 1`) iteratively via binary exponentiation
    /// so high exponents never recurse linearly.
    fn pow_input(&mut self, var: u32, mut exp: u32) -> InputRef {
        match self.inputs[var as usize] {
            InputRef::Real(mut base) => {
                let mut acc: Option<u32> = None;
                while exp > 0 {
                    if exp & 1 == 1 {
                        acc = Some(match acc {
                            None => base,
                            Some(prev) => self.intern_real(DagRealOp::MulRR(prev, base)),
                        });
                    }
                    exp >>= 1;
                    if exp > 0 {
                        base = self.intern_real(DagRealOp::MulRR(base, base));
                    }
                }
                InputRef::Real(acc.expect("positive exponent"))
            }
            InputRef::Cplx(mut base) => {
                let mut acc: Option<u32> = None;
                while exp > 0 {
                    if exp & 1 == 1 {
                        acc = Some(match acc {
                            None => base,
                            Some(prev) => self.intern_cplx(DagCplxOp::MulCC(prev, base)),
                        });
                    }
                    exp >>= 1;
                    if exp > 0 {
                        base = self.intern_cplx(DagCplxOp::MulCC(base, base));
                    }
                }
                InputRef::Cplx(acc.expect("positive exponent"))
            }
        }
    }

    fn mul_ref_pv(&mut self, factor: InputRef, sub: PolyVal) -> PolyVal {
        match factor {
            InputRef::Real(r) => {
                let mut real = sub.real.map(|x| self.intern_real(DagRealOp::MulRR(r, x)));
                for _ in 0..sub.ones {
                    real = self.add_opt_rr(real, Some(r));
                }
                let cplx = sub.cplx.map(|x| self.intern_cplx(DagCplxOp::MulRC(r, x)));
                PolyVal {
                    ones: 0,
                    real,
                    cplx,
                }
            }
            InputRef::Cplx(c) => {
                let mut cplx = sub.cplx.map(|x| self.intern_cplx(DagCplxOp::MulCC(c, x)));
                if let Some(r) = sub.real {
                    let rc = self.intern_cplx(DagCplxOp::MulRC(r, c));
                    cplx = self.add_opt_cc(cplx, Some(rc));
                }
                for _ in 0..sub.ones {
                    cplx = self.add_opt_cc(cplx, Some(c));
                }
                PolyVal {
                    ones: 0,
                    real: None,
                    cplx,
                }
            }
        }
    }

    fn build_monomial(&mut self, mono: &[(u32, u32)]) -> PolyVal {
        let mut real_acc: Option<u32> = None;
        let mut cplx_acc: Option<u32> = None;
        for &(var, exp) in mono {
            if exp == 0 {
                continue;
            }
            match self.pow_input(var, exp) {
                InputRef::Real(r) => {
                    real_acc = Some(match real_acc {
                        None => r,
                        Some(prev) => self.intern_real(DagRealOp::MulRR(prev, r)),
                    });
                }
                InputRef::Cplx(c) => {
                    cplx_acc = Some(match cplx_acc {
                        None => c,
                        Some(prev) => self.intern_cplx(DagCplxOp::MulCC(prev, c)),
                    });
                }
            }
        }
        match (real_acc, cplx_acc) {
            (None, None) => PolyVal {
                ones: 1,
                real: None,
                cplx: None,
            },
            (Some(r), None) => PolyVal {
                ones: 0,
                real: Some(r),
                cplx: None,
            },
            (None, Some(c)) => PolyVal {
                ones: 0,
                real: None,
                cplx: Some(c),
            },
            (Some(r), Some(c)) => PolyVal {
                ones: 0,
                real: None,
                cplx: Some(self.intern_cplx(DagCplxOp::MulRC(r, c))),
            },
        }
    }

    fn compile_unit(&mut self, monos: &[Vec<(u32, u32)>], depth: usize) -> PolyVal {
        if monos.is_empty() {
            return PolyVal::default();
        }
        if monos.len() == 1 {
            return self.build_monomial(&monos[0]);
        }
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        for m in monos {
            for &(var, _) in m {
                *counts.entry(var).or_insert(0) += 1;
            }
        }
        let best = counts
            .into_iter()
            .max_by(|&(v1, c1), &(v2, c2)| c1.cmp(&c2).then_with(|| v2.cmp(&v1)));
        let Some((best_var, best_count)) = best else {
            return PolyVal {
                ones: u32::try_from(monos.len()).expect("monomial count fits u32"),
                real: None,
                cplx: None,
            };
        };
        if best_count <= 1 || depth >= 32 {
            let mut acc = PolyVal::default();
            for m in monos {
                let v = self.build_monomial(m);
                acc = self.add_pv(acc, v);
            }
            return acc;
        }
        // Peel the full minimum shared exponent of `best_var` in one step so
        // at least one monomial eliminates `best_var` completely (bounding
        // recursion depth by distinct variable count, never by exponent size).
        let mut min_exp = u32::MAX;
        for m in monos {
            if let Ok(pos) = m.binary_search_by_key(&best_var, |&(v, _)| v) {
                min_exp = min_exp.min(m[pos].1);
            }
        }
        let mut with_x = Vec::with_capacity(best_count);
        let mut without_x = Vec::with_capacity(monos.len() - best_count);
        for m in monos {
            if let Ok(pos) = m.binary_search_by_key(&best_var, |&(v, _)| v) {
                let mut next = m.clone();
                if next[pos].1 > min_exp {
                    next[pos].1 -= min_exp;
                } else {
                    next.remove(pos);
                }
                with_x.push(next);
            } else {
                without_x.push(m.clone());
            }
        }
        let q = self.compile_unit(&with_x, depth + 1);
        let factor = self.pow_input(best_var, min_exp);
        let prod = self.mul_ref_pv(factor, q);
        let r = self.compile_unit(&without_x, depth + 1);
        self.add_pv(prod, r)
    }
}

impl CompiledKernel {
    fn build(kernel: &[super::plan::KernelTerm], layout: &[TermInput]) -> Self {
        let mut real_inputs = Vec::new();
        let mut cplx_inputs = Vec::new();
        let mut inputs = Vec::with_capacity(layout.len());
        for input in layout {
            match *input {
                TermInput::Momentum { slot, mu } => {
                    let id = u32::try_from(real_inputs.len()).expect("real input count fits u32");
                    let slot = u32::try_from(slot).expect("slot index fits u32");
                    let mu = u8::try_from(mu).expect("momentum component fits u8");
                    real_inputs.push((slot, mu));
                    inputs.push(InputRef::Real(id));
                }
                TermInput::Current { slot, component } => {
                    let id = u32::try_from(cplx_inputs.len()).expect("cplx input count fits u32");
                    let slot = u32::try_from(slot).expect("slot index fits u32");
                    let component = u32::try_from(component).expect("component index fits u32");
                    cplx_inputs.push((slot, component));
                    inputs.push(InputRef::Cplx(id));
                }
            }
        }
        // Group only contiguous runs sharing a constant ID so distinct
        // constants are never reordered across each other in floating point.
        let mut const_runs: Vec<(u32, Vec<Vec<(u32, u32)>>)> = Vec::new();
        for entry in kernel {
            let mut mono: Vec<(u32, u32)> = entry
                .monomial
                .iter()
                .filter(|&&(_, e)| e > 0)
                .map(|&(v, e)| (u32::try_from(v).expect("kernel input index fits u32"), e))
                .collect();
            mono.sort_unstable_by_key(|&(v, _)| v);
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(mono.len());
            for (v, e) in mono {
                if let Some(last) = merged.last_mut().filter(|last| last.0 == v) {
                    last.1 = last.1.checked_add(e).expect("monomial exponent fits u32");
                } else {
                    merged.push((v, e));
                }
            }
            let c_id = u32::try_from(entry.constant).expect("kernel constant index fits u32");
            if let Some((_, monos)) = const_runs.last_mut().filter(|(lc, _)| *lc == c_id) {
                monos.push(merged);
            } else {
                const_runs.push((c_id, vec![merged]));
            }
        }
        let mut builder = DagBuilder {
            n_real_in: u32::try_from(real_inputs.len()).expect("real input count fits u32"),
            n_cplx_in: u32::try_from(cplx_inputs.len()).expect("cplx input count fits u32"),
            real_ops: Vec::new(),
            cplx_ops: Vec::new(),
            real_cse: HashMap::new(),
            cplx_cse: HashMap::new(),
            inputs,
        };
        let mut total: Option<u32> = None;
        for (c, mut monos) in const_runs {
            monos.sort();
            let pv = builder.compile_unit(&monos, 0);
            for _ in 0..pv.ones {
                let cn = builder.intern_cplx(DagCplxOp::Const(c));
                total = builder.add_opt_cc(total, Some(cn));
            }
            if let Some(r) = pv.real {
                let cr = builder.intern_cplx(DagCplxOp::MulConstR(c, r));
                total = builder.add_opt_cc(total, Some(cr));
            }
            if let Some(x) = pv.cplx {
                let cx = builder.intern_cplx(DagCplxOp::MulConstC(c, x));
                total = builder.add_opt_cc(total, Some(cx));
            }
        }
        Self {
            real_inputs,
            cplx_inputs,
            real_ops: builder.real_ops,
            cplx_ops: builder.cplx_ops,
            output: total,
        }
    }
}

/// One group of a root closure's execution order
/// ([`TreeProgram::born_closure_order`]).
pub(super) struct ClosureOrderGroup {
    pub(super) term: usize,
    pub(super) contributions: Vec<(usize, usize, usize, i8)>,
    pub(super) rows: Vec<bool>,
}

#[derive(Clone, Copy)]
struct GroupContrib {
    coupling: u32,
    component: u32,
    weight: u32,
    sign: i8,
    /// Index of `(coupling, weight)` among the plan's distinct pairs.
    pair: u32,
}

struct ClosureGroup {
    /// The first term merged into the group (its kernel, layout, blocks
    /// and leg masks are the group's; the parity proof reads them).
    term: u32,
    compiled: u32,
    block_start: u32,
    block_len: u32,
    has_finite: bool,
    contrib_start: u32,
    contrib_len: u32,
    row_mask: RowSet,
}

/// Deduplicated, factored-DAG plan for a Born or counterterm root closure.
struct ClosurePlan {
    compiled: Vec<CompiledKernel>,
    groups: Vec<ClosureGroup>,
    block_pool: Vec<u32>,
    mask_pool: Vec<u32>,
    contribs: Vec<GroupContrib>,
    /// Number of distinct `(coupling, weight)` pairs of `contribs`.
    pairs: usize,
    max_real_regs: usize,
    max_cplx_regs: usize,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct GroupKey {
    kernel: u32,
    layout: u32,
    canon_blocks: Vec<u32>,
    raw_masks: Vec<u64>,
}

impl ClosurePlan {
    fn build(
        program: &TreeProgram,
        terms: &[Term],
        finite_slot: Option<&[bool]>,
        plan: &LoopProgramV4,
    ) -> Self {
        // Canonicalise identical block row-offset tables so structurally
        // identical blocks share one group.
        let mut canon_map: HashMap<&[Option<usize>], u32> =
            HashMap::with_capacity(program.blocks.len());
        let mut canon_of: Vec<u32> = Vec::with_capacity(program.blocks.len());
        let mut block_bits: Vec<Option<RowSet>> = vec![None; program.blocks.len()];
        for (b, table) in program.blocks.iter().enumerate() {
            let b_u32 = u32::try_from(b).expect("block index fits u32");
            let cid = *canon_map.entry(table.as_slice()).or_insert(b_u32);
            canon_of.push(cid);
            if cid as usize == b {
                block_bits[b] = Some(RowSet::from_block(table));
            }
        }
        struct RawGroup {
            term: u32,
            key: GroupKey,
            mask_ids: Vec<u32>,
            row_mask: RowSet,
            has_finite: bool,
            contribs: Vec<GroupContrib>,
        }
        let mut index: HashMap<GroupKey, usize> = HashMap::new();
        let mut raw_groups: Vec<RawGroup> = Vec::new();
        for (term_index, term) in terms.iter().enumerate() {
            if term.contributions.is_empty() {
                continue;
            }
            let canon_blocks: Vec<u32> = term.blocks.iter().map(|&b| canon_of[b]).collect();
            let row_mask = match canon_blocks.first() {
                Some(&first_b) => {
                    let mut mask = block_bits[first_b as usize]
                        .as_ref()
                        .expect("canonical block bits")
                        .clone();
                    for &b in &canon_blocks[1..] {
                        mask.and_assign(
                            block_bits[b as usize]
                                .as_ref()
                                .expect("canonical block bits"),
                        );
                        if mask.is_empty() {
                            break;
                        }
                    }
                    mask
                }
                // A constant closure term with no input blocks applies to every row.
                None => RowSet::all(program.rows),
            };
            if row_mask.is_empty() {
                continue;
            }
            let raw_masks: Vec<u64> = term.masks.iter().map(|&m| program.masks[m]).collect();
            let key = GroupKey {
                kernel: u32::try_from(term.kernel).expect("kernel index fits u32"),
                layout: u32::try_from(term.layout).expect("layout index fits u32"),
                canon_blocks,
                raw_masks,
            };
            let sign = i8::try_from(term.sign).expect("term sign fits i8");
            let gid = match index.get(&key) {
                Some(&id) => id,
                None => {
                    let id = raw_groups.len();
                    let mask_ids: Vec<u32> = term
                        .masks
                        .iter()
                        .map(|&m| u32::try_from(m).expect("mask index fits u32"))
                        .collect();
                    index.insert(key.clone(), id);
                    raw_groups.push(RawGroup {
                        term: u32::try_from(term_index).expect("term index fits u32"),
                        key,
                        mask_ids,
                        row_mask,
                        has_finite: false,
                        contribs: Vec::new(),
                    });
                    id
                }
            };
            let group = &mut raw_groups[gid];
            for &(coupling, component, weight) in &term.contributions {
                if finite_slot.is_none_or(|f| f[coupling]) {
                    group.has_finite = true;
                }
                group.contribs.push(GroupContrib {
                    coupling: u32::try_from(coupling).expect("coupling index fits u32"),
                    component: u32::try_from(component).expect("component index fits u32"),
                    weight: u32::try_from(weight).expect("weight index fits u32"),
                    sign,
                    pair: 0,
                });
            }
        }
        // Canonical sort by structural key guarantees identical accumulation
        // order across pruned/unpruned programs, pole modes, batch sizes, and threads.
        raw_groups.sort_by(|a, b| a.key.cmp(&b.key));
        let mut compiled_index: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut compiled: Vec<CompiledKernel> = Vec::new();
        let mut max_real_regs = 0usize;
        let mut max_cplx_regs = 0usize;
        let mut groups = Vec::with_capacity(raw_groups.len());
        let mut block_pool = Vec::new();
        let mut mask_pool = Vec::new();
        let mut contribs = Vec::new();
        for g in raw_groups {
            let ck_key = (g.key.kernel, g.key.layout);
            let compiled_id = *compiled_index.entry(ck_key).or_insert_with(|| {
                let id = u32::try_from(compiled.len()).expect("compiled kernel count fits u32");
                let ck = CompiledKernel::build(
                    &plan.kernels[g.key.kernel as usize].outputs[0],
                    &program.layouts[g.key.layout as usize],
                );
                max_real_regs = max_real_regs.max(ck.real_inputs.len() + ck.real_ops.len());
                max_cplx_regs = max_cplx_regs.max(ck.cplx_inputs.len() + ck.cplx_ops.len());
                compiled.push(ck);
                id
            });
            if compiled[compiled_id as usize].output.is_none() {
                continue;
            }
            let block_start = u32::try_from(block_pool.len()).expect("block pool fits u32");
            let block_len = u32::try_from(g.key.canon_blocks.len()).expect("block len fits u32");
            block_pool.extend_from_slice(&g.key.canon_blocks);
            mask_pool.extend_from_slice(&g.mask_ids);
            let contrib_start = u32::try_from(contribs.len()).expect("contrib pool fits u32");
            let contrib_len = u32::try_from(g.contribs.len()).expect("contrib len fits u32");
            contribs.extend_from_slice(&g.contribs);
            groups.push(ClosureGroup {
                term: g.term,
                compiled: compiled_id,
                block_start,
                block_len,
                has_finite: g.has_finite,
                contrib_start,
                contrib_len,
                row_mask: g.row_mask,
            });
        }
        let mut pair_index: HashMap<(u32, u32), u32> = HashMap::new();
        for contrib in &mut contribs {
            let next = u32::try_from(pair_index.len()).expect("pair count fits u32");
            contrib.pair = *pair_index
                .entry((contrib.coupling, contrib.weight))
                .or_insert(next);
        }
        Self {
            compiled,
            groups,
            block_pool,
            mask_pool,
            contribs,
            pairs: pair_index.len(),
            max_real_regs,
            max_cplx_regs,
        }
    }
}

#[inline(always)]
fn eval_dag_real<T: Carrier, const L: usize>(
    ops: &[DagRealOp],
    real_regs: &mut [[T; L]],
    base: usize,
) {
    for (idx, &op) in ops.iter().enumerate() {
        let dst = base + idx;
        let res: [T; L] = match op {
            DagRealOp::AddRR(a, b) => {
                let ra = &real_regs[a as usize];
                let rb = &real_regs[b as usize];
                std::array::from_fn(|l| ra[l].clone() + &rb[l])
            }
            DagRealOp::MulRR(a, b) => {
                let ra = &real_regs[a as usize];
                let rb = &real_regs[b as usize];
                std::array::from_fn(|l| ra[l].clone() * &rb[l])
            }
        };
        real_regs[dst] = res;
    }
}

#[inline(always)]
fn eval_dag_cplx<T: Carrier, const L: usize>(
    ops: &[DagCplxOp],
    constants: &[Complex<T>],
    real_regs: &[[T; L]],
    cplx_re: &mut [[T; L]],
    cplx_im: &mut [[T; L]],
    base: usize,
) {
    for (idx, &op) in ops.iter().enumerate() {
        let dst = base + idx;
        let (r_re, r_im): ([T; L], [T; L]) = match op {
            DagCplxOp::Const(c) => {
                let val = &constants[c as usize];
                let re = val.re.clone();
                let im = val.im.clone();
                (
                    std::array::from_fn(|_| re.clone()),
                    std::array::from_fn(|_| im.clone()),
                )
            }
            DagCplxOp::MulConstR(c, r) => {
                let val = &constants[c as usize];
                let c_re = val.re.clone();
                let c_im = val.im.clone();
                let rr = &real_regs[r as usize];
                (
                    std::array::from_fn(|l| c_re.clone() * &rr[l]),
                    std::array::from_fn(|l| c_im.clone() * &rr[l]),
                )
            }
            DagCplxOp::AddCC(a, b) => {
                let a_re = &cplx_re[a as usize];
                let a_im = &cplx_im[a as usize];
                let b_re = &cplx_re[b as usize];
                let b_im = &cplx_im[b as usize];
                (
                    std::array::from_fn(|l| a_re[l].clone() + &b_re[l]),
                    std::array::from_fn(|l| a_im[l].clone() + &b_im[l]),
                )
            }
            DagCplxOp::MulRC(r, a) => {
                let rr = &real_regs[r as usize];
                let a_re = &cplx_re[a as usize];
                let a_im = &cplx_im[a as usize];
                (
                    std::array::from_fn(|l| rr[l].clone() * &a_re[l]),
                    std::array::from_fn(|l| rr[l].clone() * &a_im[l]),
                )
            }
            DagCplxOp::MulCC(a, b) => {
                let a_re = &cplx_re[a as usize];
                let a_im = &cplx_im[a as usize];
                let b_re = &cplx_re[b as usize];
                let b_im = &cplx_im[b as usize];
                (
                    std::array::from_fn(|l| {
                        a_re[l].clone() * &b_re[l] - a_im[l].clone() * &b_im[l]
                    }),
                    std::array::from_fn(|l| {
                        a_re[l].clone() * &b_im[l] + a_im[l].clone() * &b_re[l]
                    }),
                )
            }
            DagCplxOp::MulConstC(c, a) => {
                let val = &constants[c as usize];
                let c_re = val.re.clone();
                let c_im = val.im.clone();
                let a_re = &cplx_re[a as usize];
                let a_im = &cplx_im[a as usize];
                (
                    std::array::from_fn(|l| c_re.clone() * &a_re[l] - c_im.clone() * &a_im[l]),
                    std::array::from_fn(|l| c_re.clone() * &a_im[l] + c_im.clone() * &a_re[l]),
                )
            }
        };
        cplx_re[dst] = r_re;
        cplx_im[dst] = r_im;
    }
}

#[inline(always)]
fn acc_contribs_lanes<T: Carrier, const L: usize>(
    target_re: &mut [[T; L]],
    target_im: &mut [[T; L]],
    val_re: &[T; L],
    val_im: &[T; L],
    facs: &[(usize, [T; L], [T; L])],
) {
    for (comp, f_re, f_im) in facs {
        let dst_re = &mut target_re[*comp];
        let dst_im = &mut target_im[*comp];
        for l in 0..L {
            dst_re[l] += f_re[l].clone() * &val_re[l] - f_im[l].clone() * &val_im[l];
            dst_im[l] += f_re[l].clone() * &val_im[l] + f_im[l].clone() * &val_re[l];
        }
    }
}

struct ClosureCtx<'a, T> {
    program: &'a TreeProgram,
    cplan: &'a ClosurePlan,
    weights: &'a [Complex<T>],
    couplings: &'a [&'a [Complex<T>]],
    active: Option<&'a [bool]>,
    width: usize,
    momenta: &'a [Vec<[T; 4]>],
    states: (&'a [Complex<T>], usize),
    counterterm_states: (&'a [Complex<T>], usize),
    constants: &'a [Complex<T>],
}

/// Dense tile of live helicity rows evaluated together in one cache-resident band.
struct LiveBand {
    rows: Vec<usize>,
    mask: RowSet,
    min_row: usize,
    row_to_slot: Vec<u32>,
}

/// A lane register on a 64-byte boundary ([`LaneRegs`]).
#[derive(Clone)]
#[repr(C, align(64))]
struct Line64<E>(E);

/// A lane register on a 32-byte boundary ([`LaneRegs`]).
#[derive(Clone)]
#[repr(C, align(32))]
struct Line32<E>(E);

/// Lane registers `[T; L]` that a wide row evaluation stores whole and
/// loads back at once. When a register fills whole 64-byte (or 32-byte)
/// lines, each one starts on such a boundary, so its AVX-512 (AVX2)
/// accesses never straddle two cache lines: an allocator's 16-byte
/// alignment would otherwise split them and defeat store-to-load
/// forwarding between the evaluator's steps, by the luck of the heap
/// layout of the process. Any other register size is stored packed.
enum LaneRegs<T, const L: usize> {
    Line64(Vec<Line64<[T; L]>>),
    Line32(Vec<Line32<[T; L]>>),
    Packed(Vec<[T; L]>),
}

impl<T: Clone, const L: usize> LaneRegs<T, L> {
    fn new(fill: &[T; L], len: usize) -> Self {
        let size = std::mem::size_of::<[T; L]>();
        if size > 0 && size % 64 == 0 {
            debug_assert_eq!(std::mem::size_of::<Line64<[T; L]>>(), size);
            Self::Line64(vec![Line64(fill.clone()); len])
        } else if size > 0 && size % 32 == 0 {
            debug_assert_eq!(std::mem::size_of::<Line32<[T; L]>>(), size);
            Self::Line32(vec![Line32(fill.clone()); len])
        } else {
            Self::Packed(vec![fill.clone(); len])
        }
    }
}

impl<T, const L: usize> std::ops::Deref for LaneRegs<T, L> {
    type Target = [[T; L]];

    #[inline(always)]
    fn deref(&self) -> &[[T; L]] {
        // SAFETY: `Line64`/`Line32` are `repr(C)` with the register as
        // their only field (offset 0), and they are formed only when the
        // register's size is a multiple of their alignment, so they have
        // the register's size: the vector is a contiguous array of
        // registers.
        match self {
            Self::Line64(v) => unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) },
            Self::Line32(v) => unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) },
            Self::Packed(v) => v,
        }
    }
}

impl<T, const L: usize> std::ops::DerefMut for LaneRegs<T, L> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [[T; L]] {
        // SAFETY: as in `deref`.
        match self {
            Self::Line64(v) => unsafe {
                std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len())
            },
            Self::Line32(v) => unsafe {
                std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), v.len())
            },
            Self::Packed(v) => v,
        }
    }
}

struct BandScratch<T, const L: usize> {
    b_re: LaneRegs<T, L>,
    b_im: LaneRegs<T, L>,
    real_regs: LaneRegs<T, L>,
    cplx_re: LaneRegs<T, L>,
    cplx_im: LaneRegs<T, L>,
    facs: Vec<(usize, [T; L], [T; L])>,
    starts: Vec<usize>,
    /// `coupling x weight` per [`ClosurePlan`] pair for the chunk whose
    /// first point `pair_chunk` holds (`usize::MAX`: none yet).
    pair_re: LaneRegs<T, L>,
    pair_im: LaneRegs<T, L>,
    pair_chunk: Vec<usize>,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_closure_points_band_body<T: Carrier, const L: usize>(
    ctx: &ClosureCtx<'_, T>,
    band: &LiveBand,
    pt0: usize,
    full_chunk: bool,
    lanes: &[usize; L],
    zero_lane: &[T; L],
    scratch: &mut BandScratch<T, L>,
) {
    let program = ctx.program;
    let cplan = ctx.cplan;
    let width = ctx.width;
    let (state, size) = ctx.states;
    let (ct_state, ct_size) = ctx.counterterm_states;
    let state_points = state.len() / size.max(1);
    let ct_points = ct_state.len() / ct_size.max(1);

    let band_len = band.rows.len() * width;
    for v in &mut scratch.b_re[..band_len] {
        *v = zero_lane.clone();
    }
    for v in &mut scratch.b_im[..band_len] {
        *v = zero_lane.clone();
    }
    let b_re = &mut scratch.b_re[..band_len];
    let b_im = &mut scratch.b_im[..band_len];
    let band_mask = &band.mask;
    let min_row = band.min_row;
    let row_to_slot = &band.row_to_slot;

    for group in &cplan.groups {
        if ctx.active.is_some() && !group.has_finite {
            continue;
        }
        if !group.row_mask.intersects(band_mask) {
            continue;
        }
        let cs = group.contrib_start as usize;
        let ce = cs + group.contrib_len as usize;
        scratch.facs.clear();
        for contrib in &cplan.contribs[cs..ce] {
            let c_idx = contrib.coupling as usize;
            if ctx.active.is_some_and(|act| !act[c_idx]) {
                continue;
            }
            // `coupling x weight` of this chunk's points, computed once per
            // chunk for every (coupling, weight) pair the groups and bands
            // share; the sign is applied to the same exact product.
            let pair = contrib.pair as usize;
            if scratch.pair_chunk[pair] != pt0 {
                let w = &ctx.weights[contrib.weight as usize];
                let (p_re, p_im) = (&mut scratch.pair_re[pair], &mut scratch.pair_im[pair]);
                for (l, &pt) in lanes.iter().enumerate() {
                    let prod = ctx.couplings[pt][c_idx].clone() * w;
                    p_re[l] = prod.re;
                    p_im[l] = prod.im;
                }
                scratch.pair_chunk[pair] = pt0;
            }
            let (p_re, p_im) = (&scratch.pair_re[pair], &scratch.pair_im[pair]);
            let (f_re, f_im): ([T; L], [T; L]) = if contrib.sign < 0 {
                (
                    std::array::from_fn(|l| -p_re[l].clone()),
                    std::array::from_fn(|l| -p_im[l].clone()),
                )
            } else {
                (p_re.clone(), p_im.clone())
            };
            scratch.facs.push((contrib.component as usize, f_re, f_im));
        }
        if scratch.facs.is_empty() {
            continue;
        }
        let ck = &cplan.compiled[group.compiled as usize];
        let out_reg = ck.output.expect("non-empty compiled kernel") as usize;
        let bs = group.block_start as usize;
        let be = bs + group.block_len as usize;
        let g_blocks = &cplan.block_pool[bs..be];
        let g_masks = &cplan.mask_pool[bs..be];

        // Hoist all real momentum inputs and real DAG ops ONCE per group.
        for (ri, &(slot, mu)) in ck.real_inputs.iter().enumerate() {
            let mask = g_masks[slot as usize] as usize;
            let mu = mu as usize;
            let dst = &mut scratch.real_regs[ri];
            for (l, &pt) in lanes.iter().enumerate() {
                dst[l] = ctx.momenta[pt][mask][mu].clone();
            }
        }
        if !ck.real_ops.is_empty() {
            eval_dag_real::<T, L>(&ck.real_ops, &mut scratch.real_regs, ck.real_inputs.len());
        }

        // Evaluate only live helicity rows of this group in this band. A
        // plain loop, not a row callback: the body must be compiled inside
        // the target-feature wrapper of `eval_closure_points_band`.
        for row in group.row_mask.intersection(band_mask) {
            scratch.starts.clear();
            for &b in g_blocks {
                scratch.starts.push(
                    program.blocks[b as usize][row].expect("row_mask guarantees block present"),
                );
            }
            for (ci, &(slot, component)) in ck.cplx_inputs.iter().enumerate() {
                let index = scratch.starts[slot as usize] + component as usize;
                let values = if index < size {
                    &state[index * state_points..(index + 1) * state_points]
                } else {
                    let idx = index - size;
                    &ct_state[idx * ct_points..(idx + 1) * ct_points]
                };
                let dst_re = &mut scratch.cplx_re[ci];
                let dst_im = &mut scratch.cplx_im[ci];
                if full_chunk {
                    let src = &values[pt0..pt0 + L];
                    for l in 0..L {
                        dst_re[l] = src[l].re.clone();
                        dst_im[l] = src[l].im.clone();
                    }
                } else {
                    for (l, &pt) in lanes.iter().enumerate() {
                        let v = &values[pt];
                        dst_re[l] = v.re.clone();
                        dst_im[l] = v.im.clone();
                    }
                }
            }
            eval_dag_cplx::<T, L>(
                &ck.cplx_ops,
                ctx.constants,
                &scratch.real_regs,
                &mut scratch.cplx_re,
                &mut scratch.cplx_im,
                ck.cplx_inputs.len(),
            );
            let row_off = row_to_slot[row - min_row] as usize * width;
            acc_contribs_lanes::<T, L>(
                &mut b_re[row_off..row_off + width],
                &mut b_im[row_off..row_off + width],
                &scratch.cplx_re[out_reg],
                &scratch.cplx_im[out_reg],
                &scratch.facs,
            );
        }
    }
}

super::kernels::dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn eval_closure_points_band<T: Carrier, const L: usize>(
        ctx: &ClosureCtx<'_, T>,
        band: &LiveBand,
        pt0: usize,
        full_chunk: bool,
        lanes: &[usize; L],
        zero_lane: &[T; L],
        scratch: &mut BandScratch<T, L>,
    ) => eval_closure_points_band_body;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_closure_single_point_band_body<T: Carrier>(
    ctx: &ClosureCtx<'_, T>,
    point: usize,
    start: usize,
    end: usize,
    band_mask: &RowSet,
    band_out: &mut [Complex<T>],
    zero: &T,
) {
    let program = ctx.program;
    let cplan = ctx.cplan;
    let width = ctx.width;
    let (state, size) = ctx.states;
    let (ct_state, ct_size) = ctx.counterterm_states;
    let state_points = state.len() / size.max(1);
    let ct_points = ct_state.len() / ct_size.max(1);

    let z1: [T; 1] = std::array::from_fn(|_| zero.clone());
    let z2: [T; 2] = std::array::from_fn(|_| zero.clone());
    let z4: [T; 4] = std::array::from_fn(|_| zero.clone());
    let z8: [T; 8] = std::array::from_fn(|_| zero.clone());
    let mut real_1 = vec![z1.clone(); cplan.max_real_regs];
    let mut real_2 = vec![z2.clone(); cplan.max_real_regs];
    let mut real_4 = vec![z4.clone(); cplan.max_real_regs];
    let mut real_8 = vec![z8.clone(); cplan.max_real_regs];
    let mut cplx_re_1 = vec![z1.clone(); cplan.max_cplx_regs];
    let mut cplx_im_1 = vec![z1; cplan.max_cplx_regs];
    let mut cplx_re_2 = vec![z2.clone(); cplan.max_cplx_regs];
    let mut cplx_im_2 = vec![z2; cplan.max_cplx_regs];
    let mut cplx_re_4 = vec![z4.clone(); cplan.max_cplx_regs];
    let mut cplx_im_4 = vec![z4; cplan.max_cplx_regs];
    let mut cplx_re_8 = vec![z8.clone(); cplan.max_cplx_regs];
    let mut cplx_im_8 = vec![z8; cplan.max_cplx_regs];
    let mut live_rows: Vec<usize> = Vec::with_capacity(end - start);
    let mut facs: Vec<(usize, T, T)> = Vec::new();
    let pt_momenta = &ctx.momenta[point];
    let pt_couplings = ctx.couplings[point];

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn run_row_chunk<T: Carrier, const L: usize>(
        chunk: &[usize],
        start: usize,
        width: usize,
        ck: &CompiledKernel,
        out_reg: usize,
        g_blocks: &[u32],
        program: &TreeProgram,
        state: &[Complex<T>],
        size: usize,
        state_points: usize,
        ct_state: &[Complex<T>],
        ct_points: usize,
        point: usize,
        constants: &[Complex<T>],
        real_lanes: &[[T; L]],
        cplx_re: &mut [[T; L]],
        cplx_im: &mut [[T; L]],
        facs: &[(usize, T, T)],
        band_out: &mut [Complex<T>],
    ) {
        let count = chunk.len();
        let row_lanes: [usize; L] = std::array::from_fn(|l| chunk[l.min(count - 1)]);
        for (ci, &(slot, component)) in ck.cplx_inputs.iter().enumerate() {
            let block_table = &program.blocks[g_blocks[slot as usize] as usize];
            let comp = component as usize;
            let dst_re = &mut cplx_re[ci];
            let dst_im = &mut cplx_im[ci];
            for l in 0..L {
                let idx =
                    block_table[row_lanes[l]].expect("row_mask guarantees block present") + comp;
                let v = if idx < size {
                    &state[idx * state_points + point]
                } else {
                    &ct_state[(idx - size) * ct_points + point]
                };
                dst_re[l] = v.re.clone();
                dst_im[l] = v.im.clone();
            }
        }
        eval_dag_cplx::<T, L>(
            &ck.cplx_ops,
            constants,
            real_lanes,
            cplx_re,
            cplx_im,
            ck.cplx_inputs.len(),
        );
        let val_re = &cplx_re[out_reg];
        let val_im = &cplx_im[out_reg];
        for (l, &row) in chunk.iter().enumerate() {
            let vr = &val_re[l];
            let vi = &val_im[l];
            let row_slice = &mut band_out[(row - start) * width..(row - start + 1) * width];
            for (comp, f_re, f_im) in facs {
                let dst = &mut row_slice[*comp];
                dst.re += f_re.clone() * vr - f_im.clone() * vi;
                dst.im += f_re.clone() * vi + f_im.clone() * vr;
            }
        }
    }

    for group in &cplan.groups {
        if ctx.active.is_some() && !group.has_finite {
            continue;
        }
        if !group.row_mask.intersects(band_mask) {
            continue;
        }
        let cs = group.contrib_start as usize;
        let ce = cs + group.contrib_len as usize;
        facs.clear();
        for contrib in &cplan.contribs[cs..ce] {
            let c_idx = contrib.coupling as usize;
            if ctx.active.is_some_and(|act| !act[c_idx]) {
                continue;
            }
            let prod = pt_couplings[c_idx].clone() * &ctx.weights[contrib.weight as usize];
            if contrib.sign < 0 {
                facs.push((contrib.component as usize, -prod.re, -prod.im));
            } else {
                facs.push((contrib.component as usize, prod.re, prod.im));
            }
        }
        if facs.is_empty() {
            continue;
        }
        group
            .row_mask
            .collect_intersection(band_mask, &mut live_rows);
        if live_rows.is_empty() {
            continue;
        }
        let ck = &cplan.compiled[group.compiled as usize];
        let out_reg = ck.output.expect("non-empty compiled kernel") as usize;
        let bs = group.block_start as usize;
        let be = bs + group.block_len as usize;
        let g_blocks = &cplan.block_pool[bs..be];
        let g_masks = &cplan.mask_pool[bs..be];
        let n_real_tot = ck.real_inputs.len() + ck.real_ops.len();

        // Evaluate scalar real momentum inputs and real DAG ops ONCE per group.
        for (ri, &(slot, mu)) in ck.real_inputs.iter().enumerate() {
            let mask = g_masks[slot as usize] as usize;
            real_1[ri][0] = pt_momenta[mask][mu as usize].clone();
        }
        if !ck.real_ops.is_empty() {
            eval_dag_real::<T, 1>(&ck.real_ops, &mut real_1, ck.real_inputs.len());
        }

        let mut pos = 0;
        if live_rows.len() >= 5 {
            for ri in 0..n_real_tot {
                let v = &real_1[ri][0];
                real_8[ri] = std::array::from_fn(|_| v.clone());
            }
            while pos + 8 <= live_rows.len() {
                run_row_chunk::<T, 8>(
                    &live_rows[pos..pos + 8],
                    start,
                    width,
                    ck,
                    out_reg,
                    g_blocks,
                    program,
                    state,
                    size,
                    state_points,
                    ct_state,
                    ct_points,
                    point,
                    ctx.constants,
                    &real_8,
                    &mut cplx_re_8,
                    &mut cplx_im_8,
                    &facs,
                    band_out,
                );
                pos += 8;
            }
        }
        let rem_rows = &live_rows[pos..];
        match rem_rows.len() {
            0 => {}
            1 => {
                run_row_chunk::<T, 1>(
                    rem_rows,
                    start,
                    width,
                    ck,
                    out_reg,
                    g_blocks,
                    program,
                    state,
                    size,
                    state_points,
                    ct_state,
                    ct_points,
                    point,
                    ctx.constants,
                    &real_1,
                    &mut cplx_re_1,
                    &mut cplx_im_1,
                    &facs,
                    band_out,
                );
            }
            2 => {
                for ri in 0..n_real_tot {
                    let v = &real_1[ri][0];
                    real_2[ri] = [v.clone(), v.clone()];
                }
                run_row_chunk::<T, 2>(
                    rem_rows,
                    start,
                    width,
                    ck,
                    out_reg,
                    g_blocks,
                    program,
                    state,
                    size,
                    state_points,
                    ct_state,
                    ct_points,
                    point,
                    ctx.constants,
                    &real_2,
                    &mut cplx_re_2,
                    &mut cplx_im_2,
                    &facs,
                    band_out,
                );
            }
            3 | 4 => {
                for ri in 0..n_real_tot {
                    let v = &real_1[ri][0];
                    real_4[ri] = std::array::from_fn(|_| v.clone());
                }
                run_row_chunk::<T, 4>(
                    rem_rows,
                    start,
                    width,
                    ck,
                    out_reg,
                    g_blocks,
                    program,
                    state,
                    size,
                    state_points,
                    ct_state,
                    ct_points,
                    point,
                    ctx.constants,
                    &real_4,
                    &mut cplx_re_4,
                    &mut cplx_im_4,
                    &facs,
                    band_out,
                );
            }
            _ => {
                if pos == 0 {
                    for ri in 0..n_real_tot {
                        let v = &real_1[ri][0];
                        real_8[ri] = std::array::from_fn(|_| v.clone());
                    }
                }
                run_row_chunk::<T, 8>(
                    rem_rows,
                    start,
                    width,
                    ck,
                    out_reg,
                    g_blocks,
                    program,
                    state,
                    size,
                    state_points,
                    ct_state,
                    ct_points,
                    point,
                    ctx.constants,
                    &real_8,
                    &mut cplx_re_8,
                    &mut cplx_im_8,
                    &facs,
                    band_out,
                );
            }
        }
    }
}

super::kernels::dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn eval_closure_single_point_band<T: Carrier>(
        ctx: &ClosureCtx<'_, T>,
        point: usize,
        start: usize,
        end: usize,
        band_mask: &RowSet,
        band_out: &mut [Complex<T>],
        zero: &T,
    ) => eval_closure_single_point_band_body;
}

impl<T: Carrier> ClosureCtx<'_, T> {
    /// Point-vectorized execution (`L` points per chunk), hoisting momenta,
    /// real DAG ops and pre-multiplied contribution factors once per group
    /// across densely packed live helicity rows in each L3-resident row band.
    /// `out`: the zeroed rows (`rows × width`) of the points `first..first +
    /// out.len()`, written in place.
    fn eval_points<const L: usize>(
        &self,
        first: usize,
        out: &mut [Vec<Complex<T>>],
        kept_mask: &RowSet,
        zero: &T,
    ) {
        let rows = self.program.rows;
        let cplan = self.cplan;
        let width = self.width;
        let points = out.len();
        debug_assert!(out.iter().all(|point| point.len() == rows * width));

        let mut all_live = Vec::with_capacity(kept_mask.count_ones());
        kept_mask.for_each_intersection(kept_mask, |r| all_live.push(r));
        if all_live.is_empty() {
            return;
        }

        let chunks = points.div_ceil(L);
        let threads = rayon::current_num_threads().max(1);
        let live_count = all_live.len();
        // Pack LIVE rows densely into L3-resident bands (<= 4 MiB for b_re +
        // b_im) even on 1 thread so large counterterm closures stay cache-
        // resident with zero dead-row padding when parity/helicity selection
        // interleaves live rows.
        let row_bytes = width.max(1) * 2 * L * std::mem::size_of::<T>();
        let cache_band = ((4usize << 20) / row_bytes.max(1)).max(4).min(live_count);
        let parallel_band = if threads <= chunks {
            live_count
        } else {
            live_count.div_ceil((threads / chunks).min(live_count).max(1))
        };
        let band_size = parallel_band.min(cache_band).max(1);
        let bands: Vec<LiveBand> = all_live
            .chunks(band_size)
            .map(|chunk_rows| {
                let min_row = chunk_rows[0];
                let max_row = *chunk_rows.last().expect("non-empty band");
                let mut row_to_slot = vec![0u32; max_row - min_row + 1];
                for (slot, &r) in chunk_rows.iter().enumerate() {
                    row_to_slot[r - min_row] = slot as u32;
                }
                LiveBand {
                    rows: chunk_rows.to_vec(),
                    mask: RowSet::from_indices(rows, chunk_rows),
                    min_row,
                    row_to_slot,
                }
            })
            .collect();
        let zero_lane: [T; L] = std::array::from_fn(|_| zero.clone());

        let make_scratch = || BandScratch {
            b_re: LaneRegs::new(&zero_lane, band_size * width),
            b_im: LaneRegs::new(&zero_lane, band_size * width),
            real_regs: LaneRegs::new(&zero_lane, cplan.max_real_regs),
            cplx_re: LaneRegs::new(&zero_lane, cplan.max_cplx_regs),
            cplx_im: LaneRegs::new(&zero_lane, cplan.max_cplx_regs),
            facs: Vec::new(),
            starts: Vec::new(),
            pair_re: LaneRegs::new(&zero_lane, cplan.pairs),
            pair_im: LaneRegs::new(&zero_lane, cplan.pairs),
            pair_chunk: vec![usize::MAX; cplan.pairs],
        };

        let eval_band = |chunk: usize, band: &LiveBand, scratch: &mut BandScratch<T, L>| {
            let pt0 = first + chunk * L;
            let full_chunk = chunk * L + L <= points;
            let lanes: [usize; L] =
                std::array::from_fn(|l| first + (chunk * L + l).min(points - 1));
            eval_closure_points_band::<T, L>(
                self, band, pt0, full_chunk, &lanes, &zero_lane, scratch,
            );
        };

        if threads == 1 || threads <= chunks {
            let run_chunk =
                |scratch: &mut BandScratch<T, L>,
                 (chunk, chunk_out): (usize, &mut [Vec<Complex<T>>])| {
                    let count = chunk_out.len();
                    for band in &bands {
                        eval_band(chunk, band, scratch);
                        for (slot, &row) in band.rows.iter().enumerate() {
                            let src_re = &scratch.b_re[slot * width..(slot + 1) * width];
                            let src_im = &scratch.b_im[slot * width..(slot + 1) * width];
                            let off = row * width;
                            for (l, dst_pt) in chunk_out.iter_mut().take(count).enumerate() {
                                let dst = &mut dst_pt[off..off + width];
                                for (item, (re, im)) in
                                    dst.iter_mut().zip(src_re.iter().zip(src_im))
                                {
                                    *item = Complex::new(re[l].clone(), im[l].clone());
                                }
                            }
                        }
                    }
                };
            if threads > 1 && chunks > 1 {
                out.par_chunks_mut(L)
                    .enumerate()
                    .for_each_init(make_scratch, run_chunk);
            } else {
                let mut scratch = make_scratch();
                for item in out.chunks_mut(L).enumerate() {
                    run_chunk(&mut scratch, item);
                }
            }
        } else {
            let tasks: Vec<(usize, usize)> = (0..chunks)
                .flat_map(|chunk| (0..bands.len()).map(move |b| (chunk, b)))
                .collect();
            let results: Vec<(usize, usize, Vec<Complex<T>>)> = tasks
                .into_par_iter()
                .map_init(make_scratch, |scratch, (chunk, band_idx)| {
                    let band = &bands[band_idx];
                    eval_band(chunk, band, scratch);
                    let count = L.min(points - chunk * L);
                    let band_len = band.rows.len() * width;
                    let mut packed = Vec::with_capacity(count * band_len);
                    for l in 0..count {
                        for (re, im) in scratch.b_re[..band_len]
                            .iter()
                            .zip(&scratch.b_im[..band_len])
                        {
                            packed.push(Complex::new(re[l].clone(), im[l].clone()));
                        }
                    }
                    (chunk, band_idx, packed)
                })
                .collect();
            for (chunk, band_idx, packed) in results {
                let count = L.min(points - chunk * L);
                let band = &bands[band_idx];
                let band_len = band.rows.len() * width;
                for l in 0..count {
                    let base = l * band_len;
                    for (slot, &row) in band.rows.iter().enumerate() {
                        let src = &packed[base + slot * width..base + (slot + 1) * width];
                        out[chunk * L + l][row * width..(row + 1) * width].clone_from_slice(src);
                    }
                }
            }
        }
    }

    /// Row-vectorized execution for small batches (`points < 4`, including `b1`):
    /// gathers up to 8 live helicity rows of each group into one AVX-512 DAG
    /// evaluation while hoisting scalar momenta and contribution factors once
    /// per group. Bitwise identical per `(point, row)` to [`Self::eval_points`].
    fn eval_single_point_rows(
        &self,
        point: usize,
        kept_mask: &RowSet,
        out: &mut [Complex<T>],
        zero: &T,
    ) {
        let rows = self.program.rows;
        let width = self.width;
        let threads = rayon::current_num_threads().max(1);
        let total_kept = kept_mask.count_ones();
        let bands = if threads <= 1 || total_kept <= 8 {
            1
        } else {
            threads.min(total_kept.div_ceil(8)).max(1)
        };
        let band_size = rows.div_ceil(bands);
        let mut tasks: Vec<(usize, usize, &mut [Complex<T>])> = Vec::with_capacity(bands);
        let mut rem = out;
        let mut r0 = 0;
        while r0 < rows {
            let r1 = (r0 + band_size).min(rows);
            let len = (r1 - r0) * width;
            let (slice, rest) = rem.split_at_mut(len);
            tasks.push((r0, r1, slice));
            rem = rest;
            r0 = r1;
        }

        let run_band = |(start, end, band_out): (usize, usize, &mut [Complex<T>])| {
            let band_mask = kept_mask.band(start, end);
            if band_mask.is_empty() {
                return;
            }
            eval_closure_single_point_band::<T>(
                self, point, start, end, &band_mask, band_out, zero,
            );
        };

        if tasks.len() > 1 && threads > 1 {
            tasks.into_par_iter().for_each(run_band);
        } else {
            for task in tasks {
                run_band(task);
            }
        }
    }
}

// ------------------------------------------------------------------ Born colour metric

struct RealSymDenseOrder<T> {
    diag: Vec<T>,
    upper: Vec<T>,
    row_offsets: Vec<usize>,
}

struct RealSymSparseOrder<T> {
    diag: Vec<(u32, T)>,
    row_offsets: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<T>,
}

/// Compact runtime representation of the Born colour metric.
enum SquaredMetric<T> {
    RealSymmetricDense { orders: Vec<RealSymDenseOrder<T>> },
    RealSymmetricSparse { orders: Vec<RealSymSparseOrder<T>> },
    General(Vec<MetricValue<T>>),
}

impl<T: Carrier> SquaredMetric<T> {
    fn build(
        num_orders: usize,
        comp: usize,
        entries: &[MetricCell],
        zero: &T,
    ) -> RusticolResult<Self> {
        let all_real = entries.iter().all(|(_, _, _, [_, im])| im.is_zero());
        if all_real && comp > 0 && num_orders > 0 {
            let mut per_order: Vec<BTreeMap<(usize, usize), Rational>> =
                vec![BTreeMap::new(); num_orders];
            for (s, l, r, [re, _]) in entries {
                if !re.is_zero() {
                    let slot = per_order[*s]
                        .entry((*l, *r))
                        .or_insert_with(|| Rational::from(0));
                    *slot = &*slot + re;
                }
            }
            let symmetric = per_order.iter().all(|map| {
                map.iter()
                    .all(|(&(l, r), v)| l == r || v.is_zero() || map.get(&(r, l)) == Some(v))
            });
            if symmetric {
                let tri = comp.saturating_mul(comp.saturating_sub(1)) / 2;
                let dense_bytes = num_orders
                    .saturating_mul(tri.saturating_add(comp))
                    .saturating_mul(std::mem::size_of::<T>());
                let nnz: usize = per_order.iter().map(BTreeMap::len).sum();
                let use_dense = comp >= 4
                    && tri > 0
                    && dense_bytes <= (256 << 20)
                    && nnz.saturating_mul(4)
                        >= num_orders.saturating_mul(comp).saturating_mul(comp);
                if use_dense {
                    let mut orders = Vec::with_capacity(num_orders);
                    for map in &per_order {
                        let mut diag = vec![zero.clone(); comp];
                        let mut upper = vec![zero.clone(); tri];
                        let mut row_offsets = Vec::with_capacity(comp + 1);
                        let mut off = 0usize;
                        for l in 0..comp {
                            row_offsets.push(off);
                            off += comp - 1 - l;
                        }
                        row_offsets.push(off);
                        for (&(l, r), v) in map {
                            if l == r {
                                diag[l] = cast(zero, v);
                            } else if l < r {
                                upper[row_offsets[l] + (r - l - 1)] = cast(zero, v);
                            }
                        }
                        orders.push(RealSymDenseOrder {
                            diag,
                            upper,
                            row_offsets,
                        });
                    }
                    return Ok(Self::RealSymmetricDense { orders });
                } else {
                    let mut orders = Vec::with_capacity(num_orders);
                    for map in &per_order {
                        let mut diag = Vec::new();
                        let mut by_row: Vec<Vec<(u32, T)>> = vec![Vec::new(); comp];
                        for (&(l, r), v) in map {
                            if v.is_zero() {
                                continue;
                            }
                            if l == r {
                                diag.push((l as u32, cast(zero, v)));
                            } else if l < r {
                                by_row[l].push((r as u32, cast(zero, v)));
                            }
                        }
                        let mut row_offsets = Vec::with_capacity(comp + 1);
                        let mut cols = Vec::new();
                        let mut vals = Vec::new();
                        for row in by_row {
                            row_offsets.push(cols.len());
                            for (c, v) in row {
                                cols.push(c);
                                vals.push(v);
                            }
                        }
                        row_offsets.push(cols.len());
                        orders.push(RealSymSparseOrder {
                            diag,
                            row_offsets,
                            cols,
                            vals,
                        });
                    }
                    return Ok(Self::RealSymmetricSparse { orders });
                }
            }
        }
        let index = |i: usize| crate::narrow::checked::<u32>(i, "Born metric index");
        let general = entries
            .iter()
            .map(|(s, l, r, [re, im])| {
                Ok((
                    index(*s)?,
                    index(*l)?,
                    index(*r)?,
                    Complex::new(cast(zero, re), cast(zero, im)),
                ))
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        Ok(Self::General(general))
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_batch(
        &self,
        bra: &[Vec<Complex<T>>],
        ket: &[Vec<Complex<T>>],
        same_bra_ket: bool,
        comp: usize,
        live: &[(usize, usize)],
        out: &mut [Vec<T>],
        zero: &T,
    ) {
        let wide = super::kernels::Simd::detect::<T>();
        match self {
            Self::RealSymmetricDense { orders } => {
                let n_orders = orders.len();
                let stripes: Vec<&[(usize, usize)]> = live.chunks(8).collect();
                let eval_stripe = |stripe: &&[(usize, usize)]| -> Vec<(usize, Vec<T>)> {
                    let count = stripe.len();
                    let w = count.next_power_of_two().min(8);
                    let mut res: Vec<(usize, Vec<T>)> = stripe
                        .iter()
                        .map(|&(p, _)| (p, vec![zero.clone(); n_orders]))
                        .collect();
                    macro_rules! run_w {
                        ($L:literal) => {{
                            let z: [T; $L] = std::array::from_fn(|_| zero.clone());
                            let mut a_re = vec![z.clone(); comp];
                            let mut a_im = vec![z.clone(); comp];
                            for (lane, &(p, r)) in stripe.iter().enumerate() {
                                let row = &bra[p][r * comp..(r + 1) * comp];
                                for c in 0..comp {
                                    a_re[c][lane] = row[c].re.clone();
                                    a_im[c][lane] = row[c].im.clone();
                                }
                            }
                            if same_bra_ket {
                                for (oi, order) in orders.iter().enumerate() {
                                    let acc = dispatch_sq_dense_sym::<T, $L>(
                                        wide,
                                        &order.diag,
                                        &order.upper,
                                        &order.row_offsets,
                                        &a_re,
                                        &a_im,
                                        zero,
                                    );
                                    for lane in 0..count {
                                        res[lane].1[oi] = acc[lane].clone();
                                    }
                                }
                            } else {
                                let mut b_re = vec![z.clone(); comp];
                                let mut b_im = vec![z; comp];
                                for (lane, &(p, r)) in stripe.iter().enumerate() {
                                    let row = &ket[p][r * comp..(r + 1) * comp];
                                    for c in 0..comp {
                                        b_re[c][lane] = row[c].re.clone();
                                        b_im[c][lane] = row[c].im.clone();
                                    }
                                }
                                for (oi, order) in orders.iter().enumerate() {
                                    let acc = dispatch_sq_dense_bilin::<T, $L>(
                                        wide,
                                        &order.diag,
                                        &order.upper,
                                        &order.row_offsets,
                                        &a_re,
                                        &a_im,
                                        &b_re,
                                        &b_im,
                                        zero,
                                    );
                                    for lane in 0..count {
                                        res[lane].1[oi] = acc[lane].clone();
                                    }
                                }
                            }
                        }};
                    }
                    match w {
                        8 => run_w!(8),
                        4 => run_w!(4),
                        2 => run_w!(2),
                        _ => run_w!(1),
                    }
                    res
                };
                let results: Vec<Vec<(usize, Vec<T>)>> =
                    if stripes.len() > 1 && rayon::current_num_threads() > 1 {
                        stripes.par_iter().map(eval_stripe).collect()
                    } else {
                        stripes.iter().map(eval_stripe).collect()
                    };
                for stripe_res in results {
                    for (p, vals) in stripe_res {
                        for (dst, v) in out[p].iter_mut().zip(vals) {
                            *dst += v;
                        }
                    }
                }
            }
            Self::RealSymmetricSparse { orders } => {
                let n_orders = orders.len();
                let stripes: Vec<&[(usize, usize)]> = live.chunks(8).collect();
                let eval_stripe = |stripe: &&[(usize, usize)]| -> Vec<(usize, Vec<T>)> {
                    let count = stripe.len();
                    let w = count.next_power_of_two().min(8);
                    let mut res: Vec<(usize, Vec<T>)> = stripe
                        .iter()
                        .map(|&(p, _)| (p, vec![zero.clone(); n_orders]))
                        .collect();
                    macro_rules! run_sp {
                        ($L:literal) => {{
                            let z: [T; $L] = std::array::from_fn(|_| zero.clone());
                            let mut a_re = vec![z.clone(); comp];
                            let mut a_im = vec![z.clone(); comp];
                            for (lane, &(p, r)) in stripe.iter().enumerate() {
                                let row = &bra[p][r * comp..(r + 1) * comp];
                                for c in 0..comp {
                                    a_re[c][lane] = row[c].re.clone();
                                    a_im[c][lane] = row[c].im.clone();
                                }
                            }
                            if same_bra_ket {
                                for (oi, order) in orders.iter().enumerate() {
                                    let acc = dispatch_sq_sparse_sym::<T, $L>(
                                        wide,
                                        &order.diag,
                                        &order.row_offsets,
                                        &order.cols,
                                        &order.vals,
                                        &a_re,
                                        &a_im,
                                        zero,
                                    );
                                    for lane in 0..count {
                                        res[lane].1[oi] = acc[lane].clone();
                                    }
                                }
                            } else {
                                let mut b_re = vec![z.clone(); comp];
                                let mut b_im = vec![z; comp];
                                for (lane, &(p, r)) in stripe.iter().enumerate() {
                                    let row = &ket[p][r * comp..(r + 1) * comp];
                                    for c in 0..comp {
                                        b_re[c][lane] = row[c].re.clone();
                                        b_im[c][lane] = row[c].im.clone();
                                    }
                                }
                                for (oi, order) in orders.iter().enumerate() {
                                    let acc = dispatch_sq_sparse_bilin::<T, $L>(
                                        wide,
                                        &order.diag,
                                        &order.row_offsets,
                                        &order.cols,
                                        &order.vals,
                                        &a_re,
                                        &a_im,
                                        &b_re,
                                        &b_im,
                                        zero,
                                    );
                                    for lane in 0..count {
                                        res[lane].1[oi] = acc[lane].clone();
                                    }
                                }
                            }
                        }};
                    }
                    match w {
                        8 => run_sp!(8),
                        4 => run_sp!(4),
                        2 => run_sp!(2),
                        _ => run_sp!(1),
                    }
                    res
                };
                let results: Vec<Vec<(usize, Vec<T>)>> =
                    if stripes.len() > 1 && rayon::current_num_threads() > 1 {
                        stripes.par_iter().map(eval_stripe).collect()
                    } else {
                        stripes.iter().map(eval_stripe).collect()
                    };
                for stripe_res in results {
                    for (p, vals) in stripe_res {
                        for (dst, v) in out[p].iter_mut().zip(vals) {
                            *dst += v;
                        }
                    }
                }
            }
            Self::General(entries) => {
                for &(p, r) in live {
                    let b_row = &bra[p][r * comp..(r + 1) * comp];
                    let k_row = &ket[p][r * comp..(r + 1) * comp];
                    for (squared, left, right, value) in entries {
                        out[p][*squared as usize] += (b_row[*left as usize].conj()
                            * value.clone()
                            * k_row[*right as usize].clone())
                        .re;
                    }
                }
            }
        }
    }
}

/// 4-row register-blocked upper-triangle real symmetric Born squaring kernel:
/// keeps 8 ZMM accumulators (`z0_re..z3_im`) live across `L <= 8` lanes so LLVM
/// emits pure ZMM `vmulpd`/`vaddpd` with zero spills and zero scalar `vmulsd`.
#[inline(always)]
fn sq_dense_sym<T: Carrier, const L: usize>(
    diag: &[T],
    upper: &[T],
    row_offsets: &[usize],
    a_re: &[[T; L]],
    a_im: &[[T; L]],
    zero: &T,
) -> [T; L] {
    let comp = diag.len();
    let mut acc: [T; L] = std::array::from_fn(|_| zero.clone());
    for l in 0..comp {
        let d = diag[l].clone();
        let ar = &a_re[l];
        let ai = &a_im[l];
        for i in 0..L {
            let dr = d.clone() * &ar[i];
            let di = d.clone() * &ai[i];
            acc[i] += ar[i].clone() * &dr + ai[i].clone() * &di;
        }
    }
    let mut l0 = 0usize;
    while l0 + 4 <= comp {
        let l1 = l0 + 1;
        let l2 = l0 + 2;
        let l3 = l0 + 3;
        let o0 = row_offsets[l0];
        let o1 = row_offsets[l1];
        let o2 = row_offsets[l2];
        let o3 = row_offsets[l3];
        let mut z0_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z0_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z1_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z1_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z2_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z2_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z3_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut z3_im: [T; L] = std::array::from_fn(|_| zero.clone());

        // 4x4 upper-triangle corner (6 entries).
        {
            let m01 = upper[o0].clone();
            let m02 = upper[o0 + 1].clone();
            let m03 = upper[o0 + 2].clone();
            let m12 = upper[o1].clone();
            let m13 = upper[o1 + 1].clone();
            let m23 = upper[o2].clone();
            let r1 = &a_re[l1];
            let i1 = &a_im[l1];
            let r2 = &a_re[l2];
            let i2 = &a_im[l2];
            let r3 = &a_re[l3];
            let i3 = &a_im[l3];
            for i in 0..L {
                z0_re[i] += m01.clone() * &r1[i];
                z0_im[i] += m01.clone() * &i1[i];
                z0_re[i] += m02.clone() * &r2[i];
                z0_im[i] += m02.clone() * &i2[i];
                z0_re[i] += m03.clone() * &r3[i];
                z0_im[i] += m03.clone() * &i3[i];
                z1_re[i] += m12.clone() * &r2[i];
                z1_im[i] += m12.clone() * &i2[i];
                z1_re[i] += m13.clone() * &r3[i];
                z1_im[i] += m13.clone() * &i3[i];
                z2_re[i] += m23.clone() * &r3[i];
                z2_im[i] += m23.clone() * &i3[i];
            }
        }
        // Main shared tail r = (l3 + 1)..comp.
        let n = comp - 1 - l3;
        let u0 = &upper[o0 + 3..o0 + 3 + n];
        let u1 = &upper[o1 + 2..o1 + 2 + n];
        let u2 = &upper[o2 + 1..o2 + 1 + n];
        let u3 = &upper[o3..o3 + n];
        for k in 0..n {
            let r = l3 + 1 + k;
            let m0 = u0[k].clone();
            let m1 = u1[k].clone();
            let m2 = u2[k].clone();
            let m3 = u3[k].clone();
            let br = &a_re[r];
            let bi = &a_im[r];
            for i in 0..L {
                z0_re[i] += m0.clone() * &br[i];
                z0_im[i] += m0.clone() * &bi[i];
                z1_re[i] += m1.clone() * &br[i];
                z1_im[i] += m1.clone() * &bi[i];
                z2_re[i] += m2.clone() * &br[i];
                z2_im[i] += m2.clone() * &bi[i];
                z3_re[i] += m3.clone() * &br[i];
                z3_im[i] += m3.clone() * &bi[i];
            }
        }
        for (l, (zr, zi)) in [
            (l0, (&z0_re, &z0_im)),
            (l1, (&z1_re, &z1_im)),
            (l2, (&z2_re, &z2_im)),
            (l3, (&z3_re, &z3_im)),
        ] {
            let ar = &a_re[l];
            let ai = &a_im[l];
            for i in 0..L {
                let dot = ar[i].clone() * &zr[i] + ai[i].clone() * &zi[i];
                acc[i] += dot.clone() + &dot;
            }
        }
        l0 += 4;
    }
    for l in l0..comp {
        let mut zr: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut zi: [T; L] = std::array::from_fn(|_| zero.clone());
        let row_u = &upper[row_offsets[l]..row_offsets[l + 1]];
        for (k, m_ref) in row_u.iter().enumerate() {
            let r = l + 1 + k;
            let m = m_ref.clone();
            let br = &a_re[r];
            let bi = &a_im[r];
            for i in 0..L {
                zr[i] += m.clone() * &br[i];
                zi[i] += m.clone() * &bi[i];
            }
        }
        let ar = &a_re[l];
        let ai = &a_im[l];
        for i in 0..L {
            let dot = ar[i].clone() * &zr[i] + ai[i].clone() * &zi[i];
            acc[i] += dot.clone() + &dot;
        }
    }
    acc
}

#[inline(always)]
fn sq_dense_bilin<T: Carrier, const L: usize>(
    diag: &[T],
    upper: &[T],
    row_offsets: &[usize],
    a_re: &[[T; L]],
    a_im: &[[T; L]],
    b_re: &[[T; L]],
    b_im: &[[T; L]],
    zero: &T,
) -> [T; L] {
    let comp = diag.len();
    let mut acc: [T; L] = std::array::from_fn(|_| zero.clone());
    for l in 0..comp {
        let d = diag[l].clone();
        let ar = &a_re[l];
        let ai = &a_im[l];
        let br = &b_re[l];
        let bi = &b_im[l];
        for i in 0..L {
            let dr = d.clone() * &br[i];
            let di = d.clone() * &bi[i];
            acc[i] += ar[i].clone() * &dr + ai[i].clone() * &di;
        }
    }
    for l in 0..comp {
        let mut zb_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut zb_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut za_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut za_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let row_u = &upper[row_offsets[l]..row_offsets[l + 1]];
        for (k, m_ref) in row_u.iter().enumerate() {
            let r = l + 1 + k;
            let m = m_ref.clone();
            let br = &b_re[r];
            let bi = &b_im[r];
            let ar = &a_re[r];
            let ai = &a_im[r];
            for i in 0..L {
                zb_re[i] += m.clone() * &br[i];
                zb_im[i] += m.clone() * &bi[i];
                za_re[i] += m.clone() * &ar[i];
                za_im[i] += m.clone() * &ai[i];
            }
        }
        let ar = &a_re[l];
        let ai = &a_im[l];
        let br = &b_re[l];
        let bi = &b_im[l];
        for i in 0..L {
            acc[i] += ar[i].clone() * &zb_re[i] + ai[i].clone() * &zb_im[i];
            acc[i] += br[i].clone() * &za_re[i] + bi[i].clone() * &za_im[i];
        }
    }
    acc
}

#[inline(always)]
fn sq_sparse_sym<T: Carrier, const L: usize>(
    diag: &[(u32, T)],
    row_offsets: &[usize],
    cols: &[u32],
    vals: &[T],
    a_re: &[[T; L]],
    a_im: &[[T; L]],
    zero: &T,
) -> [T; L] {
    let mut acc: [T; L] = std::array::from_fn(|_| zero.clone());
    for (l, d_ref) in diag {
        let d = d_ref.clone();
        let ar = &a_re[*l as usize];
        let ai = &a_im[*l as usize];
        for i in 0..L {
            let dr = d.clone() * &ar[i];
            let di = d.clone() * &ai[i];
            acc[i] += ar[i].clone() * &dr + ai[i].clone() * &di;
        }
    }
    for l in 0..row_offsets.len().saturating_sub(1) {
        let s = row_offsets[l];
        let e = row_offsets[l + 1];
        if s == e {
            continue;
        }
        let mut zr: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut zi: [T; L] = std::array::from_fn(|_| zero.clone());
        for idx in s..e {
            let r = cols[idx] as usize;
            let m = vals[idx].clone();
            let br = &a_re[r];
            let bi = &a_im[r];
            for i in 0..L {
                zr[i] += m.clone() * &br[i];
                zi[i] += m.clone() * &bi[i];
            }
        }
        let ar = &a_re[l];
        let ai = &a_im[l];
        for i in 0..L {
            let dot = ar[i].clone() * &zr[i] + ai[i].clone() * &zi[i];
            acc[i] += dot.clone() + &dot;
        }
    }
    acc
}

#[inline(always)]
fn sq_sparse_bilin<T: Carrier, const L: usize>(
    diag: &[(u32, T)],
    row_offsets: &[usize],
    cols: &[u32],
    vals: &[T],
    a_re: &[[T; L]],
    a_im: &[[T; L]],
    b_re: &[[T; L]],
    b_im: &[[T; L]],
    zero: &T,
) -> [T; L] {
    let mut acc: [T; L] = std::array::from_fn(|_| zero.clone());
    for (l, d_ref) in diag {
        let d = d_ref.clone();
        let ar = &a_re[*l as usize];
        let ai = &a_im[*l as usize];
        let br = &b_re[*l as usize];
        let bi = &b_im[*l as usize];
        for i in 0..L {
            let dr = d.clone() * &br[i];
            let di = d.clone() * &bi[i];
            acc[i] += ar[i].clone() * &dr + ai[i].clone() * &di;
        }
    }
    for l in 0..row_offsets.len().saturating_sub(1) {
        let s = row_offsets[l];
        let e = row_offsets[l + 1];
        if s == e {
            continue;
        }
        let mut zb_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut zb_im: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut za_re: [T; L] = std::array::from_fn(|_| zero.clone());
        let mut za_im: [T; L] = std::array::from_fn(|_| zero.clone());
        for idx in s..e {
            let r = cols[idx] as usize;
            let m = vals[idx].clone();
            let br = &b_re[r];
            let bi = &b_im[r];
            let ar = &a_re[r];
            let ai = &a_im[r];
            for i in 0..L {
                zb_re[i] += m.clone() * &br[i];
                zb_im[i] += m.clone() * &bi[i];
                za_re[i] += m.clone() * &ar[i];
                za_im[i] += m.clone() * &ai[i];
            }
        }
        let ar = &a_re[l];
        let ai = &a_im[l];
        let br = &b_re[l];
        let bi = &b_im[l];
        for i in 0..L {
            acc[i] += ar[i].clone() * &zb_re[i] + ai[i].clone() * &zb_im[i];
            acc[i] += br[i].clone() * &za_re[i] + bi[i].clone() * &za_im[i];
        }
    }
    acc
}

macro_rules! def_sq_dispatch {
    ($dispatch:ident, $avx512:ident, $avx2:ident, $fma:ident, $base:ident, ($($arg:ident : $ty:ty),*)) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        #[allow(clippy::too_many_arguments)]
        fn $avx512<T: Carrier, const L: usize>($($arg : $ty),*) -> [T; L] {
            $base::<T, L>($($arg),*)
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        fn $avx2<T: Carrier, const L: usize>($($arg : $ty),*) -> [T; L] {
            $base::<T, L>($($arg),*)
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn $fma<T: Carrier, const L: usize>($($arg : $ty),*) -> [T; L] {
            $base::<T, L>($($arg),*)
        }
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn $dispatch<T: Carrier, const L: usize>(wide: super::kernels::Simd, $($arg : $ty),*) -> [T; L] {
            match wide {
                #[cfg(target_arch = "x86_64")]
                super::kernels::Simd::Avx512 => unsafe { $avx512::<T, L>($($arg),*) },
                #[cfg(target_arch = "x86_64")]
                super::kernels::Simd::Avx2 => unsafe { $avx2::<T, L>($($arg),*) },
                #[cfg(target_arch = "x86_64")]
                super::kernels::Simd::Fma => unsafe { $fma::<T, L>($($arg),*) },
                super::kernels::Simd::Baseline => $base::<T, L>($($arg),*),
            }
        }
    };
}

def_sq_dispatch!(
    dispatch_sq_dense_sym,
    sq_dense_sym_avx512,
    sq_dense_sym_avx2,
    sq_dense_sym_fma,
    sq_dense_sym,
    (diag: &[T], upper: &[T], row_offsets: &[usize], a_re: &[[T; L]], a_im: &[[T; L]], zero: &T)
);
def_sq_dispatch!(
    dispatch_sq_dense_bilin,
    sq_dense_bilin_avx512,
    sq_dense_bilin_avx2,
    sq_dense_bilin_fma,
    sq_dense_bilin,
    (diag: &[T], upper: &[T], row_offsets: &[usize], a_re: &[[T; L]], a_im: &[[T; L]], b_re: &[[T; L]], b_im: &[[T; L]], zero: &T)
);
def_sq_dispatch!(
    dispatch_sq_sparse_sym,
    sq_sparse_sym_avx512,
    sq_sparse_sym_avx2,
    sq_sparse_sym_fma,
    sq_sparse_sym,
    (diag: &[(u32, T)], row_offsets: &[usize], cols: &[u32], vals: &[T], a_re: &[[T; L]], a_im: &[[T; L]], zero: &T)
);
def_sq_dispatch!(
    dispatch_sq_sparse_bilin,
    sq_sparse_bilin_avx512,
    sq_sparse_bilin_avx2,
    sq_sparse_bilin_fma,
    sq_sparse_bilin,
    (diag: &[(u32, T)], row_offsets: &[usize], cols: &[u32], vals: &[T], a_re: &[[T; L]], a_im: &[[T; L]], b_re: &[[T; L]], b_im: &[[T; L]], zero: &T)
);

/// The interaction program on the states of a batch: per step, each
/// vertex kernel runs batched over its interactions and the points,
/// weighted sums accumulate per output current, then each output slot
/// copies its sum or applies its propagator kernel.
///
/// `states` and the step sums are slot major ([`StateLayout`]): component
/// `c` of point `p` at `c * points + p`, so a kernel input of an interaction
/// at every point, an accumulator component and an output are contiguous
/// runs of `points` values.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn run_interactions<T: Carrier>(
    program: &Interactions,
    layout: StateLayout,
    kernels: &mut [Kernel<T>],
    forks: Option<&mut Forks<T>>,
    edge_weights: &[Complex<T>],
    states: &mut [Complex<T>],
    points: usize,
    poles: bool,
    live: Option<&rows::Liveness>,
    czero: &Complex<T>,
) -> RusticolResult<()>
where
    Complex<T>: Real + EvaluationDomain,
{
    run_interactions_with(
        program,
        layout,
        kernels,
        forks,
        edge_weights,
        states,
        points,
        poles,
        live,
        czero,
        &mut InteractionScratch::default(),
    )
}

/// The serial step's buffers of [`run_interactions_with`], kept by a
/// [`TreeRuntime`] across steps and fills (their contents are rewritten
/// before every use; only the capacity carries over).
pub(super) struct InteractionScratch<T> {
    sums: Vec<Complex<T>>,
    parameters: Vec<Complex<T>>,
    outputs: Vec<Complex<T>>,
    written: Vec<usize>,
    /// The active interactions' calls (`CallIds`) and the plane path's
    /// call rows (`plane_interactions`).
    calls: Vec<u32>,
    call_rows: Vec<u32>,
}

impl<T> Default for InteractionScratch<T> {
    fn default() -> Self {
        Self {
            sums: Vec::new(),
            parameters: Vec::new(),
            outputs: Vec::new(),
            written: Vec::new(),
            calls: Vec::new(),
            call_rows: Vec::new(),
        }
    }
}

/// [`run_interactions`] on a caller's [`InteractionScratch`].
#[allow(clippy::too_many_arguments)]
fn run_interactions_with<T: Carrier>(
    program: &Interactions,
    layout: StateLayout,
    kernels: &mut [Kernel<T>],
    forks: Option<&mut Forks<T>>,
    edge_weights: &[Complex<T>],
    states: &mut [Complex<T>],
    points: usize,
    poles: bool,
    live: Option<&rows::Liveness>,
    czero: &Complex<T>,
    scratch: &mut InteractionScratch<T>,
) -> RusticolResult<()>
where
    Complex<T>: Real + EvaluationDomain,
{
    // Rows (interaction x point) per kernel call. Without `poles` the
    // interactions and outputs of pole-only currents are skipped; no other
    // current reads them, and kernel rows are independent, so every other
    // value is bitwise unchanged. So are those a call's row liveness
    // (`live`, `rows::TreeRows`) drops: nothing it keeps reads them.
    let InteractionScratch {
        sums,
        parameters,
        outputs,
        written,
        calls,
        call_rows,
    } = scratch;
    let mut active: Vec<(&Edge, &Complex<T>)> = Vec::new();
    // The interactions index the program's distinct weights (a row
    // restriction, `rows`, keeps them).
    require(
        edge_weights.len() == program.weights.len(),
        "a tree runtime of another interaction program",
    )?;
    require(
        live.is_none_or(|live| live.steps.len() == program.steps.len()),
        "a row liveness of another interaction program",
    )?;
    require(
        states.len() == points * layout.size,
        "a state per point of the batch",
    )?;
    // On several threads a step large enough runs its kernel calls on the
    // workers' kernel copies (`parallel_step`): the same rows, accumulated
    // in the same order, so every value is bitwise the one-thread value.
    let workers = rayon::current_num_threads();
    let forks = match forks {
        Some(forks) if workers > 1 => forks.prepare(kernels, workers).then_some(&*forks),
        _ => None,
    };
    for (s, step) in program.steps.iter().enumerate() {
        let kept = live.map(|live| &live.steps[s]);
        if kept.is_some_and(|(groups, outputs)| {
            !outputs.iter().any(|&k| k) && !groups.iter().flatten().any(|&k| k)
        }) {
            continue;
        }
        if let Some(forks) = forks.filter(|_| parallel_worth(step, points))
            && parallel_step(
                program,
                layout,
                kernels,
                forks,
                edge_weights,
                (states, points),
                poles,
                kept,
                step,
                czero,
                workers,
            )?
        {
            continue;
        }
        sums.clear();
        sums.resize(points * step.width, czero.clone());
        for (g, (kernel, edges)) in step.groups.iter().enumerate() {
            active.clear();
            active.extend(
                edges
                    .iter()
                    .enumerate()
                    .filter(|(e, edge)| {
                        (poles || !edge.pole) && kept.is_none_or(|(groups, _)| groups[g][*e])
                    })
                    .map(|(_, edge)| (edge, &edge_weights[edge.weight as usize])),
            );
            if active.is_empty() {
                continue;
            }
            let models = &program.models[*kernel];
            let evaluator = &mut kernels[*kernel];
            if let Kernel::Plane(plane) = evaluator {
                // The active interactions' calls (the group's, formed once).
                let group_calls = step.group_calls(g).map(|ids| {
                    calls.clear();
                    calls.extend(
                        edges
                            .iter()
                            .enumerate()
                            .filter(|(e, edge)| {
                                (poles || !edge.pole)
                                    && kept.is_none_or(|(groups, _)| groups[g][*e])
                            })
                            .map(|(e, _)| ids.ids[e]),
                    );
                    (calls.as_slice(), ids.distinct)
                });
                plane_interactions(
                    plane.as_mut(),
                    layout,
                    models,
                    &active,
                    group_calls,
                    call_rows,
                    (states, points),
                    (sums.as_mut_slice(), step.width),
                )?;
                continue;
            }
            let width = evaluator.output_len();
            let per_call = (EXACT_ROWS / points.max(1)).max(1);
            for chunk in active.chunks(per_call) {
                let rows = chunk.len() * points;
                parameters.clear();
                exact_parameters(parameters, layout, models, chunk, states, points);
                outputs.clear();
                outputs.resize(rows * width, czero.clone());
                evaluator
                    .evaluate_batch(parameters, outputs, rows)
                    .map_err(|e| invalid(format!("interaction kernel: {e}")))?;
                for (e, &(edge, weight)) in chunk.iter().enumerate() {
                    let first = edge.accumulator as usize;
                    add_rows(
                        sums.as_mut_slice(),
                        points,
                        (first, width.min(step.width.saturating_sub(first))),
                        weight,
                        |c, p| outputs[(e * points + p) * width + c].clone(),
                    );
                }
            }
        }
        written.clear();
        written.extend(
            (0..step.outputs.len()).filter(|&o| {
                !((step.outputs[o].5 && !poles) || kept.is_some_and(|(_, out)| !out[o]))
            }),
        );
        let written: &[usize] = written;
        if !step_reads_outputs(program, layout, step, written) {
            // Every propagator reads the states as before the step: the
            // outputs sharing a kernel run in one call (`step_values`).
            let (at, flats) = step_values(
                program,
                layout,
                step,
                written,
                |o| (sums.as_slice(), step.outputs[o].0),
                |k, f| f(&mut kernels[k]),
                (states, points),
                czero,
            )?;
            for &(o, written) in &at {
                let (accumulator, _, _, start, dimension, _) = step.outputs[o];
                let values = match written {
                    Written::Sum => &sums[accumulator * points..(accumulator + dimension) * points],
                    Written::Propagated(flat, offset) => {
                        &flats[flat][offset..offset + dimension * points]
                    }
                };
                states[start * points..(start + dimension) * points].clone_from_slice(values);
            }
            continue;
        }
        for &o in written {
            let (accumulator, propagator, momentum, start, dimension, _) = step.outputs[o];
            let Some(kernel) = propagator else {
                states[start * points..(start + dimension) * points].clone_from_slice(
                    &sums[accumulator * points..(accumulator + dimension) * points],
                );
                continue;
            };
            let values = propagate(
                &mut kernels[kernel],
                &program.models[kernel],
                layout,
                &[(sums.as_slice(), accumulator, momentum, dimension)],
                states,
                points,
                czero,
            )?;
            states[start * points..(start + dimension) * points].clone_from_slice(&values);
        }
    }
    Ok(())
}

/// Rows (interaction x point) per plane-kernel call: a call's planes stay in
/// the core's L2 cache.
const PLANE_ROWS: usize = 1024;

/// Rows (interaction x point) per exact-kernel call (`run_interactions`).
const EXACT_ROWS: usize = 4096;

/// The fewest rows a parallel task of a step evaluates (a few SIMD blocks):
/// smaller tasks cost more in scheduling than they gain.
const TASK_ROWS: usize = 64;

/// Whether a step has rows enough for its kernel calls to run on several
/// workers (`parallel_step`): at least two tasks.
fn parallel_worth(step: &Step, points: usize) -> bool {
    let edges: usize = step.groups.iter().map(|(_, edges)| edges.len()).sum();
    (edges + step.outputs.len()) * points >= 2 * TASK_ROWS
}

/// One step of `run_interactions` on several workers, each on its own copies
/// of the kernels (`forks`), bitwise the serial step. A task owns a range of
/// the step's accumulators ([`StepIndex`]): per kernel group in order it
/// evaluates the interactions adding to them at every point (rows are
/// independent, and a plane application pads every call to whole SIMD
/// blocks, so a row's value does not depend on its call), adds each to its
/// accumulator in the serial order (kernel group, then interaction: an
/// accumulator only receives its own interactions), then runs its outputs'
/// propagators on the states as they were before the step (a propagator
/// reads its sum, a momentum and model parameters: no current the step
/// writes, `propagators_read_outputs`). The outputs are written in order
/// after every task. Returns false, having done nothing, for a step the
/// serial step must run (an interaction adding to no output's accumulator,
/// a kernel wider than its accumulator's span, or a propagator reading a
/// current the step writes).
#[allow(clippy::too_many_arguments)]
fn parallel_step<T: Carrier>(
    program: &Interactions,
    layout: StateLayout,
    kernels: &mut [Kernel<T>],
    forks: &Forks<T>,
    edge_weights: &[Complex<T>],
    (states, points): (&mut [Complex<T>], usize),
    poles: bool,
    kept: Option<&(Vec<Vec<bool>>, Vec<bool>)>,
    step: &Step,
    czero: &Complex<T>,
    workers: usize,
) -> RusticolResult<bool>
where
    Complex<T>: Real + EvaluationDomain,
{
    // Every kernel the step calls has worker copies (plane kernels); a step
    // calling an exact kernel runs serially on the built evaluator.
    let shared = step.groups.iter().all(|(kernel, _)| forks.shares(*kernel))
        && step
            .outputs
            .iter()
            .all(|output| output.1.is_none_or(|kernel| forks.shares(kernel)));
    if !shared {
        return Ok(false);
    }
    let Some(index) = step.index.get_or_init(|| StepIndex::of(step)) else {
        return Ok(false);
    };
    let writes = |o: usize| {
        let pole = step.outputs[o].5;
        !((pole && !poles) || kept.is_some_and(|(_, out)| !out[o]))
    };
    let written: Vec<usize> = (0..step.outputs.len()).filter(|&o| writes(o)).collect();
    if step_reads_outputs(program, layout, step, &written) {
        return Ok(false);
    }
    // Every kernel fits its accumulators' spans (as the serial step's sums
    // would hold its values within the accumulator).
    let fits = step
        .groups
        .iter()
        .zip(&index.group_spans)
        .all(|((kernel, _), &span)| kernels[*kernel].output_len() <= span)
        && index.units.iter().all(|unit| {
            unit.outputs.iter().all(|&o| match step.outputs[o].1 {
                Some(kernel) => {
                    let inputs = kernels[kernel].input_len();
                    inputs >= 4 + program.models[kernel].len()
                        && inputs - 4 - program.models[kernel].len() <= unit.span
                        && step.outputs[o].4 <= kernels[kernel].output_len()
                }
                None => step.outputs[o].4 <= unit.span,
            })
        });
    if !fits {
        return Ok(false);
    }
    // The units a call writes to, cut into tasks of about a share of the
    // step's rows per worker.
    let live: Vec<&Unit> = index
        .units
        .iter()
        .filter(|unit| unit.outputs.iter().any(|&o| writes(o)))
        .collect();
    let cost = |unit: &Unit| (unit.edges.len() + unit.outputs.len()) * points;
    let total: usize = live.iter().map(|unit| cost(unit)).sum();
    let share = total.div_ceil(4 * workers).max(TASK_ROWS);
    let mut tasks: Vec<&[&Unit]> = Vec::new();
    let (mut first, mut held) = (0, 0);
    for (k, unit) in live.iter().enumerate() {
        held += cost(unit);
        if held >= share || k + 1 == live.len() {
            tasks.push(&live[first..=k]);
            (first, held) = (k + 1, 0);
        }
    }
    let base = std::sync::Mutex::new(&mut *kernels);
    let shared: &[Complex<T>] = states;
    let run = |units: &[&Unit]| -> RusticolResult<Vec<(usize, Vec<Complex<T>>)>> {
        // Per unit its accumulators at every point (`span` components, slot
        // major).
        let mut sums: Vec<Vec<Complex<T>>> = units
            .iter()
            .map(|unit| vec![czero.clone(); points * unit.span])
            .collect();
        let mut edges: Vec<(&Edge, &Complex<T>)> = Vec::new();
        let mut owners: Vec<usize> = Vec::new();
        for (g, (kernel, group)) in step.groups.iter().enumerate() {
            edges.clear();
            owners.clear();
            for (u, unit) in units.iter().enumerate() {
                let from = unit.edges.partition_point(|&(h, _)| (h as usize) < g);
                for &(h, e) in &unit.edges[from..] {
                    if h as usize != g {
                        break;
                    }
                    let edge = &group[e as usize];
                    if (poles || !edge.pole) && kept.is_none_or(|(groups, _)| groups[g][e as usize])
                    {
                        edges.push((edge, &edge_weights[edge.weight as usize]));
                        owners.push(u);
                    }
                }
            }
            if edges.is_empty() {
                continue;
            }
            let models = &program.models[*kernel];
            forks.with(&base, *kernel, |evaluator| {
                let call = match evaluator {
                    Kernel::Plane(_) => PLANE_ROWS,
                    Kernel::Exact(_) => EXACT_ROWS,
                };
                let per_call = (call / points.max(1)).max(1);
                for (chunk, chunk_owners) in edges.chunks(per_call).zip(owners.chunks(per_call)) {
                    let mut sink = UnitSums {
                        sums: &mut sums,
                        owners: chunk_owners,
                        units,
                        chunk,
                        points,
                    };
                    vertex_rows(
                        evaluator,
                        models,
                        layout,
                        chunk,
                        (shared, points),
                        czero,
                        &mut sink,
                    )?;
                }
                Ok(())
            })?;
        }
        // The units' outputs: their propagators (the outputs sharing a
        // kernel in one call), or their sums (each `dimension` components,
        // slot major).
        let mut owner = Vec::new();
        let mut task_written = Vec::new();
        for (u, unit) in units.iter().enumerate() {
            for &o in &unit.outputs {
                if writes(o) {
                    task_written.push(o);
                    owner.push((o, u));
                }
            }
        }
        task_written.sort_unstable();
        owner.sort_unstable();
        let unit_of = |o: usize| owner[owner.partition_point(|&(p, _)| p < o)].1;
        let (at, flats) = step_values(
            program,
            layout,
            step,
            &task_written,
            |o| (sums[unit_of(o)].as_slice(), 0),
            |k, f| forks.with(&base, k, |evaluator| f(evaluator)),
            (shared, points),
            czero,
        )?;
        Ok(at
            .into_iter()
            .map(|(o, written)| {
                let dimension = step.outputs[o].4;
                let values = match written {
                    Written::Sum => &sums[unit_of(o)][..dimension * points],
                    Written::Propagated(flat, offset) => {
                        &flats[flat][offset..offset + dimension * points]
                    }
                };
                (o, values.to_vec())
            })
            .collect())
    };
    let done: Vec<Vec<(usize, Vec<Complex<T>>)>> = tasks
        .par_iter()
        .map(|units| run(units))
        .collect::<RusticolResult<_>>()?;
    let mut done: Vec<(usize, Vec<Complex<T>>)> = done.into_iter().flatten().collect();
    done.sort_unstable_by_key(|(o, _)| *o);
    // The outputs in order: each one contiguous run of the state.
    for (o, values) in &done {
        let (_, _, _, start, dimension, _) = step.outputs[*o];
        states[start * points..(start + dimension) * points].clone_from_slice(values);
    }
    Ok(true)
}

/// Whether a propagator of the outputs `written` of `step` reads a state
/// component one of them writes (its momentum or model parameters): then
/// the outputs could not run before any is written (`parallel_step`).
fn propagators_read_outputs(
    program: &Interactions,
    layout: StateLayout,
    step: &Step,
    written: &[usize],
) -> bool {
    let mut ranges: Vec<(usize, usize)> = written
        .iter()
        .map(|&o| {
            let (_, _, _, start, dimension, _) = step.outputs[o];
            (start, start + dimension)
        })
        .collect();
    ranges.sort_unstable();
    // Merge overlapping or nested intervals (e.g. `[814,818)` and `[815,816)`)
    // so binary search by start position cannot test only a shorter nested range.
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    let hit = |at: usize| {
        let k = merged.partition_point(|&(start, _)| start <= at);
        k > 0 && at < merged[k - 1].1
    };
    written.iter().any(|&o| {
        let (_, propagator, momentum, _, _, _) = step.outputs[o];
        propagator.is_some_and(|kernel| {
            (momentum..momentum + 4).any(hit)
                || program.models[kernel]
                    .iter()
                    .any(|&index| hit(layout.model_offset + index))
        })
    })
}

super::kernels::dispatched! {
    /// Accumulate `dst[p] += weight * Complex(src_re[p], src_im[p])` for every
    /// `p in 0..dst.len()` using exact non-FMA operations (bitwise equal to
    /// [`add_rows`]).
    fn add_plane_rows<T: Carrier>(
        dst: &mut [Complex<T>],
        src_re: &[T],
        src_im: &[T],
        weight: &Complex<T>,
    ) => add_plane_rows_body;
}

#[inline(always)]
fn add_plane_rows_body<T: Carrier>(
    dst: &mut [Complex<T>],
    src_re: &[T],
    src_im: &[T],
    weight: &Complex<T>,
) {
    let w_re = weight.re.clone();
    let w_im = weight.im.clone();
    let mut d_chunks = dst.chunks_exact_mut(8);
    let mut r_chunks = src_re.chunks_exact(8);
    let mut i_chunks = src_im.chunks_exact(8);
    for ((dc, rc), ic) in (&mut d_chunks).zip(&mut r_chunks).zip(&mut i_chunks) {
        let pr: [T; 8] = std::array::from_fn(|l| w_re.clone() * &rc[l] - w_im.clone() * &ic[l]);
        let pi: [T; 8] = std::array::from_fn(|l| w_re.clone() * &ic[l] + w_im.clone() * &rc[l]);
        for l in 0..8 {
            dc[l].re += &pr[l];
            dc[l].im += &pi[l];
        }
    }
    for ((d, r), i) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(r_chunks.remainder())
        .zip(i_chunks.remainder())
    {
        let pr = w_re.clone() * r - w_im.clone() * i;
        let pi = w_re.clone() * i + w_im.clone() * r;
        d.re += pr;
        d.im += pi;
    }
}

/// `sums[(first + c) * points + p] += weight * value(c, p)` for the
/// `components` components `c` of one interaction's kernel row at every
/// point `p` (slot-major sums): per sum the serial step's operation.
#[inline]
fn add_rows<T: Carrier>(
    sums: &mut [Complex<T>],
    points: usize,
    (first, components): (usize, usize),
    weight: &Complex<T>,
    value: impl Fn(usize, usize) -> Complex<T>,
) where
    Complex<T>: Real,
{
    for c in 0..components {
        let target = &mut sums[(first + c) * points..(first + c + 1) * points];
        for (p, sum) in target.iter_mut().enumerate() {
            *sum += weight.clone() * value(c, p);
        }
    }
}

/// Accumulate `components` plane outputs into slot-major `sums` at `first`,
/// bitwise identical to [`add_rows`]. Avoids SIMD dispatch overhead when
/// `points < 8` (including single-point evaluations).
#[inline]
fn add_plane_components<T: Carrier>(
    sums: &mut [Complex<T>],
    points: usize,
    (first, components): (usize, usize),
    weight: &Complex<T>,
    planes: &[T],
    base: usize,
    stride: usize,
    row: usize,
) {
    if points < 8 {
        let w_re = weight.re.clone();
        let w_im = weight.im.clone();
        for c in 0..components {
            let target = &mut sums[(first + c) * points..(first + c + 1) * points];
            let at = base + 2 * c * stride + row;
            let src_re = &planes[at..at + points];
            let src_im = &planes[at + stride..at + stride + points];
            for ((d, r), i) in target.iter_mut().zip(src_re).zip(src_im) {
                let pr = w_re.clone() * r - w_im.clone() * i;
                let pi = w_re.clone() * i + w_im.clone() * r;
                d.re += pr;
                d.im += pi;
            }
        }
        return;
    }
    for c in 0..components {
        let target = &mut sums[(first + c) * points..(first + c + 1) * points];
        let at = base + 2 * c * stride + row;
        add_plane_rows(
            target,
            &planes[at..at + points],
            &planes[at + stride..at + stride + points],
            weight,
        );
    }
}

super::kernels::dispatched! {
    /// Accumulate a whole chunk of plane interactions into `sums` under a
    /// single SIMD dispatch (zero per-edge dispatch overhead). Bitwise equal
    /// to [`add_rows`]. Interaction `e` reads plane row `rows[e]` (its
    /// distinct call, `plane_interactions`), else row `e`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_plane_chunk<T: Carrier>(
        chunk: &[(&Edge, &Complex<T>)],
        rows: Option<&[u32]>,
        sums: &mut [Complex<T>],
        sum_width: usize,
        width: usize,
        points: usize,
        planes: &[T],
        base: usize,
        stride: usize,
    ) => accumulate_plane_chunk_body;
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accumulate_plane_chunk_body<T: Carrier>(
    chunk: &[(&Edge, &Complex<T>)],
    rows: Option<&[u32]>,
    sums: &mut [Complex<T>],
    sum_width: usize,
    width: usize,
    points: usize,
    planes: &[T],
    base: usize,
    stride: usize,
) {
    let row_of = |e: usize| rows.map_or(e, |rows| rows[e] as usize);
    if points == 1 {
        for (e, &(edge, weight)) in chunk.iter().enumerate() {
            let first = edge.accumulator as usize;
            let components = width.min(sum_width.saturating_sub(first));
            let w_re = weight.re.clone();
            let w_im = weight.im.clone();
            let row = row_of(e);
            for c in 0..components {
                let at = base + 2 * c * stride + row;
                let r = &planes[at];
                let i = &planes[at + stride];
                let pr = w_re.clone() * r - w_im.clone() * i;
                let pi = w_re.clone() * i + w_im.clone() * r;
                let d = &mut sums[first + c];
                d.re += pr;
                d.im += pi;
            }
        }
        return;
    }
    for (e, &(edge, weight)) in chunk.iter().enumerate() {
        let row = row_of(e) * points;
        let first = edge.accumulator as usize;
        let components = width.min(sum_width.saturating_sub(first));
        for c in 0..components {
            let target = &mut sums[(first + c) * points..(first + c + 1) * points];
            let at = base + 2 * c * stride + row;
            add_plane_rows_body(
                target,
                &planes[at..at + points],
                &planes[at + stride..at + stride + points],
                weight,
            );
        }
    }
}

/// The row-major parameters of an exact vertex kernel on the interactions
/// `chunk` at every point of the slot-major `states` (row `e * points +
/// p`): left and right currents, their momenta, the kernel's model
/// parameters.
fn exact_parameters<T: Clone>(
    parameters: &mut Vec<Complex<T>>,
    layout: StateLayout,
    models: &[usize],
    chunk: &[(&Edge, &Complex<T>)],
    states: &[Complex<T>],
    points: usize,
) {
    for (edge, _) in chunk {
        let (left, right) = (edge.left as usize, edge.right as usize);
        let (pl, pr) = (edge.left_momentum as usize, edge.right_momentum as usize);
        let components = (left..left + edge.left_dimension as usize)
            .chain(right..right + edge.right_dimension as usize)
            .chain(pl..pl + 4)
            .chain(pr..pr + 4)
            .chain(models.iter().map(|&index| layout.model_offset + index));
        for p in 0..points {
            parameters.extend(components.clone().map(|at| states[at * points + p].clone()));
        }
    }
}

/// Where a parallel task's kernel rows go (`vertex_rows`): `add(e, width,
/// value)` per interaction `e` of the call, `value(c, p)` its output `c` at
/// point `p`.
trait RowSink<T> {
    fn add<V: Fn(usize, usize) -> Complex<T>>(&mut self, e: usize, width: usize, value: V);

    fn add_planes(&mut self, e: usize, width: usize, planes: &[T], base: usize, stride: usize);
}

/// A task's unit sums (`parallel_step`): interaction `e` of a call adds to
/// its owner unit's accumulator (offset 0, at most the unit's span).
struct UnitSums<'a, T> {
    sums: &'a mut [Vec<Complex<T>>],
    owners: &'a [usize],
    units: &'a [&'a Unit],
    chunk: &'a [(&'a Edge, &'a Complex<T>)],
    points: usize,
}

impl<T: Carrier> RowSink<T> for UnitSums<'_, T>
where
    Complex<T>: Real,
{
    fn add<V: Fn(usize, usize) -> Complex<T>>(&mut self, e: usize, width: usize, value: V) {
        let u = self.owners[e];
        let span = self.units[u].span;
        add_rows(
            &mut self.sums[u],
            self.points,
            (0, width.min(span)),
            self.chunk[e].1,
            value,
        );
    }

    fn add_planes(&mut self, e: usize, width: usize, planes: &[T], base: usize, stride: usize) {
        let u = self.owners[e];
        let span = self.units[u].span;
        add_plane_components(
            &mut self.sums[u],
            self.points,
            (0, width.min(span)),
            self.chunk[e].1,
            planes,
            base,
            stride,
            e * self.points,
        );
    }
}

/// A vertex kernel on the interactions `chunk` at every point of the
/// slot-major `states` (row `e * points + p`), as the serial step evaluates
/// them (`plane_interactions` on a plane application, the row-major
/// parameters otherwise), each interaction's rows handed to `sink`.
fn vertex_rows<T: Carrier>(
    kernel: &mut Kernel<T>,
    models: &[usize],
    layout: StateLayout,
    chunk: &[(&Edge, &Complex<T>)],
    (states, points): (&[Complex<T>], usize),
    czero: &Complex<T>,
    sink: &mut impl RowSink<T>,
) -> RusticolResult<()>
where
    Complex<T>: Real + EvaluationDomain,
{
    let rows = chunk.len() * points;
    if rows == 0 {
        return Ok(());
    }
    match kernel {
        Kernel::Plane(plane) => {
            let (inputs, width) = (plane.input_len(), plane.output_len());
            let (planes, stride) = plane.planes(rows);
            fill_planes(
                planes,
                stride,
                layout,
                models,
                chunk,
                (states, points),
                inputs,
            )?;
            let planes = plane
                .run(rows)
                .map_err(|e| invalid(format!("interaction kernel: {}", e.message())))?;
            let base = 2 * inputs * stride;
            for e in 0..chunk.len() {
                sink.add_planes(e, width, planes, base, stride);
            }
            Ok(())
        }
        Kernel::Exact(_) => {
            let width = kernel.output_len();
            let mut parameters = Vec::new();
            exact_parameters(&mut parameters, layout, models, chunk, states, points);
            let mut out = vec![czero.clone(); rows * width];
            kernel
                .evaluate_batch(&parameters, &mut out, rows)
                .map_err(|e| invalid(format!("interaction kernel: {e}")))?;
            for e in 0..chunk.len() {
                sink.add(e, width, |c, p| out[(e * points + p) * width + c].clone());
            }
            Ok(())
        }
    }
}

/// One propagated output of a step (`propagate`): its slot-major sums and
/// accumulator offset, its momentum's state component and its dimension.
type Propagation<'a, T> = (&'a [Complex<T>], usize, usize, usize);

/// A propagator kernel's first `dimension` outputs of each request at every
/// point, slot major (`c * points + p`), the requests' values one after the
/// other in one vector, from the request's slot-major sums
/// at its accumulator, the momentum at its `momentum` and the kernel's
/// model parameters of the slot-major `states`: the requests' rows
/// (request-major, then point) in calls of at most [`PLANE_ROWS`] rows on a
/// plane application (one call of the requests' rows otherwise). Rows are
/// independent, so each value is the one a call of its request alone gives.
#[allow(clippy::too_many_arguments)]
fn propagate<T: Carrier>(
    kernel: &mut Kernel<T>,
    models: &[usize],
    layout: StateLayout,
    requests: &[Propagation<'_, T>],
    states: &[Complex<T>],
    points: usize,
    czero: &Complex<T>,
) -> RusticolResult<Vec<Complex<T>>>
where
    Complex<T>: Real + EvaluationDomain,
{
    if points == 0 || requests.is_empty() {
        return Ok(Vec::new());
    }
    let inputs = kernel.input_len();
    let width = kernel.output_len();
    let value = inputs
        .checked_sub(4 + models.len())
        .ok_or_else(|| invalid("propagator kernel inputs"))?;
    require(
        requests
            .iter()
            .all(|&(_, _, _, dimension)| dimension <= width),
        "propagator kernel outputs",
    )?;
    // A request's `k`-th input at every point: its sum's components, then
    // the momentum and the model parameters (each a run of `points` values).
    fn input<'a, T>(
        &(sums, accumulator, momentum, _): &Propagation<'a, T>,
        k: usize,
        (value, models, model_offset): (usize, &[usize], usize),
        (states, points): (&'a [Complex<T>], usize),
    ) -> &'a [Complex<T>] {
        let at = if k < value {
            return &sums[(accumulator + k) * points..(accumulator + k + 1) * points];
        } else if k < value + 4 {
            momentum + k - value
        } else {
            model_offset + models[k - value - 4]
        };
        &states[at * points..(at + 1) * points]
    }
    let shape = (value, models, layout.model_offset);
    let total: usize = requests.iter().map(|request| request.3 * points).sum();
    let mut out = Vec::with_capacity(total);
    if let Kernel::Plane(plane) = kernel {
        for chunk in requests.chunks((PLANE_ROWS / points).max(1)) {
            let rows = chunk.len() * points;
            let (planes, stride) = plane.planes(rows);
            for k in 0..inputs {
                let (re, im) = planes[2 * k * stride..][..2 * stride].split_at_mut(stride);
                for (r, request) in chunk.iter().enumerate() {
                    for (p, x) in input(request, k, shape, (states, points))
                        .iter()
                        .enumerate()
                    {
                        re[r * points + p] = x.re.clone();
                        im[r * points + p] = x.im.clone();
                    }
                }
            }
            let planes = plane
                .run(rows)
                .map_err(|e| invalid(format!("propagator kernel: {}", e.message())))?;
            let base = 2 * inputs * stride;
            for (r, &(_, _, _, dimension)) in chunk.iter().enumerate() {
                for output in 0..dimension {
                    let at = base + 2 * output * stride + r * points;
                    out.extend(
                        planes[at..at + points]
                            .iter()
                            .zip(&planes[at + stride..at + stride + points])
                            .map(|(re, im)| Complex::new(re.clone(), im.clone())),
                    );
                }
            }
        }
        return Ok(out);
    }
    let rows = requests.len() * points;
    let mut parameters = vec![czero.clone(); rows * inputs];
    for (r, request) in requests.iter().enumerate() {
        for k in 0..inputs {
            for (p, x) in input(request, k, shape, (states, points))
                .iter()
                .enumerate()
            {
                parameters[(r * points + p) * inputs + k] = x.clone();
            }
        }
    }
    let mut values = vec![czero.clone(); rows * width];
    kernel
        .evaluate_batch(&parameters, &mut values, rows)
        .map_err(|e| invalid(format!("propagator kernel: {e}")))?;
    for (r, &(_, _, _, dimension)) in requests.iter().enumerate() {
        for output in 0..dimension {
            out.extend((0..points).map(|p| values[(r * points + p) * width + output].clone()));
        }
    }
    Ok(out)
}

/// Where a written output's values are (`step_values`): its sums (the
/// caller's slot-major sums at its accumulator), or `dimension * points`
/// values at an offset of one kernel's propagator values.
#[derive(Clone, Copy)]
enum Written {
    Sum,
    Propagated(usize, usize),
}

/// The values a step writes (`run_interactions`, `parallel_step`): per
/// written output `o` (ascending) where its `dimension` components at every
/// point are, slot major: its sum, or its propagator's outputs, the outputs
/// sharing a propagator kernel in one `propagate` (`sums(o)`: the output's
/// slot-major sums and accumulator offset; `kernel(k, f)` runs `f` on kernel
/// `k`), whose values are returned per kernel. Called only when no
/// propagator reads a component the step writes
/// (`propagators_read_outputs`), so every propagator reads the states as
/// they were before the step, as the serial step's outputs in turn do.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn step_values<'s, T: Carrier>(
    program: &Interactions,
    layout: StateLayout,
    step: &Step,
    written: &[usize],
    sums: impl Fn(usize) -> (&'s [Complex<T>], usize),
    mut kernel: impl FnMut(
        usize,
        &mut dyn FnMut(&mut Kernel<T>) -> RusticolResult<Vec<Complex<T>>>,
    ) -> RusticolResult<Vec<Complex<T>>>,
    (states, points): (&[Complex<T>], usize),
    czero: &Complex<T>,
) -> RusticolResult<(Vec<(usize, Written)>, Vec<Vec<Complex<T>>>)>
where
    Complex<T>: Real + EvaluationDomain + 's,
{
    let mut at: Vec<(usize, Written)> = Vec::with_capacity(written.len());
    // The propagated outputs by kernel, each kernel's in step order.
    let mut propagated: Vec<(usize, usize)> = Vec::new();
    for &o in written {
        match step.outputs[o].1 {
            Some(kernel) => propagated.push((kernel, o)),
            None => at.push((o, Written::Sum)),
        }
    }
    propagated.sort_by_key(|&(kernel, _)| kernel);
    let mut flats = Vec::new();
    let mut requests: Vec<Propagation<'_, T>> = Vec::new();
    for group in propagated.chunk_by(|a, b| a.0 == b.0) {
        let k = group[0].0;
        requests.clear();
        let mut offset = 0;
        for &(_, o) in group {
            let (_, _, momentum, _, dimension, _) = step.outputs[o];
            let (sums, accumulator) = sums(o);
            requests.push((sums, accumulator, momentum, dimension));
            at.push((o, Written::Propagated(flats.len(), offset)));
            offset += dimension * points;
        }
        let models = &program.models[k];
        flats.push(kernel(k, &mut |evaluator| {
            propagate(evaluator, models, layout, &requests, states, points, czero)
        })?);
    }
    at.sort_unstable_by_key(|&(o, _)| o);
    Ok((at, flats))
}

/// Whether a propagator of the outputs `written` of `step` reads a component
/// one of them writes: false at once when none of all its outputs' does
/// (`Step::own_reads`, formed on first use).
fn step_reads_outputs(
    program: &Interactions,
    layout: StateLayout,
    step: &Step,
    written: &[usize],
) -> bool {
    *step.own_reads.get_or_init(|| {
        let every: Vec<usize> = (0..step.outputs.len()).collect();
        propagators_read_outputs(program, layout, step, &every)
    }) && propagators_read_outputs(program, layout, step, written)
}

/// Fill the input planes of a vertex kernel call on the interactions `chunk`
/// at every point of the slot-major `states`: row `e * points + p` of input
/// `k` is the point's value of the interaction's `k`-th input (left current,
/// right current, their momenta, the kernel's model parameters), one plane
/// at a time; each interaction's input is one contiguous run of `points`
/// values.
fn fill_planes<T: Clone>(
    planes: &mut [T],
    stride: usize,
    layout: StateLayout,
    models: &[usize],
    chunk: &[(&Edge, &Complex<T>)],
    (states, points): (&[Complex<T>], usize),
    inputs: usize,
) -> RusticolResult<()> {
    let Some(&(first, _)) = chunk.first() else {
        return Ok(());
    };
    let (left, right) = (first.left_dimension, first.right_dimension);
    require(
        chunk
            .iter()
            .all(|(edge, _)| edge.left_dimension == left && edge.right_dimension == right),
        "interaction kernel inputs",
    )?;
    let (left, right) = (left as usize, right as usize);
    require(
        inputs == left + right + 8 + models.len(),
        "interaction kernel inputs",
    )?;
    // Inputs `first .. first + count` of the kernel: input `first + k` of
    // interaction `e` is state component `start(edge) + k`.
    #[allow(clippy::too_many_arguments)]
    fn segment<T: Clone>(
        planes: &mut [T],
        stride: usize,
        chunk: &[(&Edge, &Complex<T>)],
        (states, points): (&[Complex<T>], usize),
        first: usize,
        count: usize,
        start: impl Fn(&Edge) -> usize,
    ) {
        for k in 0..count {
            let (re, im) = planes[2 * (first + k) * stride..][..2 * stride].split_at_mut(stride);
            if points == 1 {
                for (e, (edge, _)) in chunk.iter().enumerate() {
                    let value = &states[start(edge) + k];
                    re[e] = value.re.clone();
                    im[e] = value.im.clone();
                }
                continue;
            }
            for (e, (edge, _)) in chunk.iter().enumerate() {
                let at = start(edge) + k;
                let run = &states[at * points..(at + 1) * points];
                let rows = e * points..(e + 1) * points;
                for ((re, im), value) in re[rows.clone()].iter_mut().zip(&mut im[rows]).zip(run) {
                    *re = value.re.clone();
                    *im = value.im.clone();
                }
            }
        }
    }
    let at = (states, points);
    segment(planes, stride, chunk, at, 0, left, |edge| {
        edge.left as usize
    });
    segment(planes, stride, chunk, at, left, right, |edge| {
        edge.right as usize
    });
    segment(planes, stride, chunk, at, left + right, 4, |edge| {
        edge.left_momentum as usize
    });
    segment(planes, stride, chunk, at, left + right + 4, 4, |edge| {
        edge.right_momentum as usize
    });
    for (k, &index) in models.iter().enumerate() {
        let model = layout.model_offset + index;
        segment(planes, stride, chunk, at, left + right + 8 + k, 1, |_| {
            model
        });
    }
    Ok(())
}

/// The inputs of one interaction's kernel call within a kernel group (whose
/// kernel and model inputs are shared): its currents and momenta.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct CallKey {
    left: u32,
    left_dimension: u32,
    right: u32,
    right_dimension: u32,
    left_momentum: u32,
    right_momentum: u32,
}

impl CallKey {
    fn of(edge: &Edge) -> Self {
        Self {
            left: edge.left,
            left_dimension: edge.left_dimension,
            right: edge.right,
            right_dimension: edge.right_dimension,
            left_momentum: edge.left_momentum,
            right_momentum: edge.right_momentum,
        }
    }
}

/// One kernel group of a step on a plane kernel (`run_interactions`): the
/// input planes filled from the slot-major states, without row-major rows
/// (the model inputs are the kernel's `models`, state components
/// `model_offset + index`); the outputs accumulated into the slot-major
/// step sums (`sums`, `width` components per point) in the row-major path's
/// order, so the sums are bitwise the same.
#[allow(clippy::too_many_arguments)]
fn plane_interactions<T: Carrier>(
    plane: &mut dyn PlaneRows<T>,
    layout: StateLayout,
    models: &[usize],
    active: &[(&Edge, &Complex<T>)],
    group_calls: Option<(&[u32], usize)>,
    call_rows: &mut Vec<u32>,
    (states, points): (&[Complex<T>], usize),
    (sums, sum_width): (&mut [Complex<T>], usize),
) -> RusticolResult<()>
where
    Complex<T>: Real + EvaluationDomain,
{
    if points == 0 || active.is_empty() {
        return Ok(());
    }
    let (inputs, width) = (plane.input_len(), plane.output_len());
    let mut distinct: Vec<(&Edge, &Complex<T>)> = Vec::new();
    let mut row_of: Vec<u32> = Vec::new();
    // Per call of the group its plane row in the current chunk (u32::MAX:
    // none yet); reset after each chunk on the chunk's own calls.
    if let Some((ids, count)) = group_calls {
        require(ids.len() == active.len(), "a call per active interaction")?;
        call_rows.clear();
        call_rows.resize(count, u32::MAX);
    }
    let per_chunk = (PLANE_ROWS / points).max(1);
    for (c, chunk) in active.chunks(per_chunk).enumerate() {
        // The chunk's distinct calls (the kernel and its models are the
        // group's: a call is its current and momentum inputs, `CallIds`),
        // each evaluated once, in order of first occurrence: a plane row's
        // value does not depend on its position, and every interaction adds
        // its call's row in the original order, so the sums are bitwise
        // those of a row per interaction.
        distinct.clear();
        row_of.clear();
        let ids = group_calls.map(|(ids, _)| &ids[c * per_chunk..][..chunk.len()]);
        if let Some(ids) = ids {
            for (&(edge, weight), &id) in chunk.iter().zip(ids) {
                let slot = &mut call_rows[id as usize];
                if *slot == u32::MAX {
                    *slot = u32::try_from(distinct.len()).expect("a chunk's calls fit u32");
                    distinct.push((edge, weight));
                }
                row_of.push(*slot);
            }
            for &id in ids {
                call_rows[id as usize] = u32::MAX;
            }
        }
        let (calls, rows_map) = if ids.is_none() || distinct.len() == chunk.len() {
            (chunk, None)
        } else {
            (distinct.as_slice(), Some(row_of.as_slice()))
        };
        let rows = calls.len() * points;
        let (planes, stride) = plane.planes(rows);
        fill_planes(
            planes,
            stride,
            layout,
            models,
            calls,
            (states, points),
            inputs,
        )?;
        let planes = plane
            .run(rows)
            .map_err(|e| invalid(format!("interaction kernel: {}", e.message())))?;
        let base = 2 * inputs * stride;
        accumulate_plane_chunk(
            chunk, rows_map, sums, sum_width, width, points, planes, base, stride,
        );
    }
    Ok(())
}

/// A state of `len` values, all `zero`: on a pool of several threads written
/// in slices of at least [`FILL_SLICE`] values on the workers, so that a
/// fresh block's first touch (its page faults) is spread over them; on one
/// thread `vec![zero; len]`.
fn zeroed<T: Clone + Send + Sync>(len: usize, zero: &T) -> Vec<T> {
    if rayon::current_num_threads() > 1 && len > FILL_SLICE {
        rayon::iter::repeat_n(zero.clone(), len)
            .with_min_len(FILL_SLICE)
            .collect()
    } else {
        vec![zero.clone(); len]
    }
}

/// The fewest state values a worker zeroes at once (`zeroed`): 1 MiB of
/// binary64 complex values, many pages.
const FILL_SLICE: usize = 1 << 16;

/// A carrier with source wavefunctions: binary64, DoubleFloat or MPFR (the
/// exact carrier has none, wavefunctions being irrational). The external
/// masses are carrier values (binary64 ones in binary64, as the tree
/// runtime's own source records).
pub trait TreeCarrier: Carrier + PartialOrd {
    /// Whether `TreeProgram::bind` refuses a complex pole mass with
    /// 0 < |Im m²| < 1e-150 Re m² (`require_complex_mass_master`): the
    /// carrier whose masters failed there (double-double).
    const COMPLEX_MASS_MASTER_GUARD: bool = false;

    /// The carrier value's exact rational (a finite value).
    fn exact(&self) -> RusticolResult<Rational>;

    fn fill_sources(
        sources: &SchemaSources,
        masses: &BTreeMap<i32, Self>,
        point: &[[Self; 4]],
        state: &mut [Complex<Self>],
    ) -> RusticolResult<()>;

    /// A kernel of `shape` (inputs, outputs) from its saved exact evaluator
    /// and, when stored, its binary64 plane application: binary64 runs the
    /// plane application, the other carriers the exact state.
    fn kernel(
        saved: &[u8],
        plane: Option<&[u8]>,
        shape: (usize, usize),
        zero: &Self,
    ) -> RusticolResult<Kernel<Self>>;
}

impl TreeCarrier for f64 {
    fn exact(&self) -> RusticolResult<Rational> {
        Rational::try_from(*self).map_err(|_| invalid("a carrier value is not finite"))
    }

    fn fill_sources(
        sources: &SchemaSources,
        masses: &BTreeMap<i32, Self>,
        point: &[[Self; 4]],
        state: &mut [Complex<Self>],
    ) -> RusticolResult<()> {
        sources.fill_f64(masses, point, state)
    }

    fn kernel(
        saved: &[u8],
        plane: Option<&[u8]>,
        shape: (usize, usize),
        zero: &Self,
    ) -> RusticolResult<Kernel<Self>> {
        match plane {
            // On an x86-64 CPU without AVX and FMA3, where SymJIT cannot
            // compile (`symjit_plane::require_symjit_host_cpu`), binary64
            // runs the exact states (under the library key, as the extended
            // carriers do).
            Some(bytes) if crate::engine::symjit_host_cpu_supported() => {
                Ok(Kernel::Plane(Box::new(BinaryPlane::load(bytes, shape)?)))
            }
            _ => exact_kernel(saved, zero),
        }
    }
}

impl TreeCarrier for DoubleFloat {
    const COMPLEX_MASS_MASTER_GUARD: bool = true;

    fn exact(&self) -> RusticolResult<Rational> {
        // The unevaluated sum of its two binary64 parts.
        let parts = self.into_inner();
        Ok(&parts.hi().exact()? + &parts.lo().exact()?)
    }

    fn fill_sources(
        sources: &SchemaSources,
        masses: &BTreeMap<i32, Self>,
        point: &[[Self; 4]],
        state: &mut [Complex<Self>],
    ) -> RusticolResult<()> {
        sources.fill_double_float(masses, point, state)
    }

    fn kernel(
        _saved: &[u8],
        _plane: Option<&[u8]>,
        _shape: (usize, usize),
        zero: &Self,
    ) -> RusticolResult<Kernel<Self>> {
        exact_kernel(_saved, zero)
    }
}

impl TreeCarrier for Float {
    fn exact(&self) -> RusticolResult<Rational> {
        if !self.is_finite() {
            return Err(invalid("a carrier value is not finite"));
        }
        Ok(self.to_rational())
    }

    fn fill_sources(
        sources: &SchemaSources,
        masses: &BTreeMap<i32, Self>,
        point: &[[Self; 4]],
        state: &mut [Complex<Self>],
    ) -> RusticolResult<()> {
        sources.fill_float(masses, point, state)
    }

    fn kernel(
        _saved: &[u8],
        _plane: Option<&[u8]>,
        _shape: (usize, usize),
        zero: &Self,
    ) -> RusticolResult<Kernel<Self>> {
        exact_kernel(_saved, zero)
    }
}

#[path = "trees_rows.rs"]
mod rows;

#[path = "trees_compact.rs"]
pub(crate) mod compact;

thread_local! {
    /// Whether `TreeProgram::load` compacts the states (tests load the
    /// stored numbering to compare against).
    static COMPACT_STATES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Run `f` with the state compaction of `TreeProgram::load` on this thread
/// off (tests: the stored numbering, for bitwise comparisons).
#[cfg(test)]
pub(crate) fn without_compaction<R>(f: impl FnOnce() -> R) -> R {
    let before = COMPACT_STATES.with(|flag| flag.replace(false));
    let out = f();
    COMPACT_STATES.with(|flag| flag.set(before));
    out
}
pub use rows::TreeRows;

/// The structurally live Born rows of a stored tree program (its binary
/// container or JSON bytes), read from its Born part only, without loading
/// it ([`TreeProgram::structurally_live_born_rows`]: `None` when every row
/// may have a Born amplitude): the helicity rows whose Born amplitude
/// vanishes at every point, binding and source are the others.
pub fn structurally_live_born_rows_of(bytes: &[u8]) -> RusticolResult<Option<Vec<bool>>> {
    let born = binary::born_file(bytes)?;
    Ok(rows::live_born_rows(
        born.rows,
        born.components,
        &born.blocks,
        born.terms
            .iter()
            .map(|term| (term.blocks.as_slice(), term.contributions.is_empty())),
    ))
}

#[path = "trees_binary.rs"]
pub mod binary;

#[path = "trees_guards.rs"]
pub mod guards;
pub use guards::is_counterterm_branch;

#[cfg(test)]
#[path = "trees_tests.rs"]
mod tests;
