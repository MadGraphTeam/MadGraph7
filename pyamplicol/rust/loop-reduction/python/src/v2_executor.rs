// SPDX-License-Identifier: 0BSD

//! Python ownership of the native v2 executor (`loops/v2/plan_export.py`).
//!
//! A `V2Executor` loads one plan v4 for one carrier: `double` (binary64,
//! NinjaRS fast engine), `double-double` and `arbitrary` (decimal digits;
//! the generic engine), or `exact` (rational numerators only). Batch inputs
//! are a dict of exact momenta, scales, squared masses (an `[re, im]` pair
//! for a complex-mass scheme's pole mass) and the legs' squared masses
//! (`leg_masses`; decimal or fraction strings) and carrier
//! values of kernel constants, block rows and Born components (float pairs in
//! binary64, string pairs otherwise).
//! With a tree program (`trees=`, WP3.1) the block rows and Born components
//! are formed natively instead: the batch then carries `parameters`, the
//! exact external parameter values of the program
//! (`TreeProgram::parameter_names`), from which the kernel constants, masses,
//! couplings and model parameters are bound natively (the scale parameter
//! from each point's mu_R²); it has no `constants`, `masses`, `leg_masses`,
//! `block_rows` or `born`.
use super::*;
use crate::v2_colour::NativeDipoleCorrelator;
use pyo3::IntoPyObject;
use pyo3::pyclass::CompareOp;
use pyo3::types::{PyBool, PyDict, PyIterator, PyList, PySlice};
use rusticol_core::loop_execution::v2::{
    Contraction, PointNumerators, PointResult, Report, Schedule, V2Executor as Executor, V2Options,
};
use rusticol_core::loop_v2::dipole_correlations::Correlator;
use rusticol_core::loop_v2::dress::{Carrier as V2Carrier, V2Batch, parse_rational};
use rusticol_core::loop_v2::plan::{FormPolicy, LoopProgramV4};
use rusticol_core::loop_v2::prime::Fp;
use rusticol_core::loop_v2::retest::ReductionCheck;
use rusticol_core::loop_v2::trees::{
    BoundParameters, TREE_FILL_BUDGET, TreeCarrier, TreeInputs, TreeProgram, TreeRuntime,
};
use rusticol_loop_reduction::runtime::{Reduction, TypedBatch, V2Backends, V2ReductionBackend};
use rusticol_loop_reduction::v2_runtime::template;
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use symbolica::domains::float::Real;

/// Complex values handed back to Python.
#[derive(IntoPyObject)]
enum Values {
    Float(Vec<[f64; 2]>),
    Text(Vec<[String; 2]>),
}

/// Real magnitudes (re-test budgets, term scales) handed back to Python:
/// binary64, or decimal texts for the arbitrary-precision carrier, whose
/// magnitudes lie beyond binary64's exponent range at high precision (500
/// digits: ~1e-500; Python reads them as `loops.v2.wide.Wide`).
#[derive(IntoPyObject)]
enum Reals {
    Float(Vec<f64>),
    Text(Vec<String>),
}

/// A native carrier with its Python value conversions.
trait Exchanged: V2Carrier {
    fn import(values: &Bound<'_, PyAny>, zero: &Self) -> PyResult<Vec<Complex<Self>>>;
    fn export(values: &[Complex<Self>], bits: u32) -> Values;
    /// Magnitudes as decimal texts (the arbitrary-precision carrier); None:
    /// binary64 reals (`reals`).
    fn magnitude_texts(_values: &[Self]) -> Option<Vec<String>> {
        None
    }
    /// An empty store of `total` exported lane values (`V2Lanes`).
    fn lane_values(total: usize) -> LaneValues {
        LaneValues::Text(Vec::with_capacity(total))
    }
    /// Appends `export(values, bits)` to `store` (of `lane_values`).
    fn export_into(values: &[Complex<Self>], bits: u32, store: &mut LaneValues) {
        match (Self::export(values, bits), store) {
            (Values::Float(v), LaneValues::Float(s)) => s.extend(v),
            (Values::Text(v), LaneValues::Text(s)) => s.extend(v),
            _ => unreachable!("a carrier exports one kind of value"),
        }
    }
}

/// A real's binary64 value (`Real::to_f64`).
fn binary64<T: Exchanged + Real>(x: &T) -> f64 {
    x.to_f64()
}

/// `values` as `Reals`: decimal texts where the carrier gives them, else
/// binary64 (`to_f64`, as before).
fn reals<T: Exchanged + Real>(values: &[T]) -> Reals {
    T::magnitude_texts(values)
        .map(Reals::Text)
        .unwrap_or_else(|| Reals::Float(values.iter().map(|x| x.to_f64()).collect()))
}

fn exact_pairs<T: V2Carrier>(values: &Bound<'_, PyAny>, zero: &T) -> PyResult<Vec<Complex<T>>> {
    values
        .extract::<Vec<[String; 2]>>()?
        .iter()
        .map(|[re, im]| {
            Ok(Complex::new(
                zero.from_rational(&parse_rational(re).map_err(error)?),
                zero.from_rational(&parse_rational(im).map_err(error)?),
            ))
        })
        .collect()
}

impl Exchanged for f64 {
    fn import(values: &Bound<'_, PyAny>, _zero: &Self) -> PyResult<Vec<Complex<Self>>> {
        Ok(values
            .extract::<Vec<[f64; 2]>>()?
            .into_iter()
            .map(|[re, im]| Complex::new(re, im))
            .collect())
    }
    fn export(values: &[Complex<Self>], _bits: u32) -> Values {
        Values::Float(values.iter().map(|z| [z.re, z.im]).collect())
    }
    fn lane_values(total: usize) -> LaneValues {
        LaneValues::Float(Vec::with_capacity(total))
    }
    fn export_into(values: &[Complex<Self>], _bits: u32, store: &mut LaneValues) {
        match store {
            LaneValues::Float(s) => s.extend(values.iter().map(|z| [z.re, z.im])),
            LaneValues::Text(_) => unreachable!("binary64 lanes are stored as binary64"),
        }
    }
}

impl Exchanged for DoubleFloat {
    fn import(values: &Bound<'_, PyAny>, zero: &Self) -> PyResult<Vec<Complex<Self>>> {
        exact_pairs(values, zero)
    }
    fn export(values: &[Complex<Self>], bits: u32) -> Values {
        Values::Text(
            values
                .iter()
                .cloned()
                .map(|z| decimal_complex(z, bits))
                .collect(),
        )
    }
}

impl Exchanged for Float {
    fn import(values: &Bound<'_, PyAny>, zero: &Self) -> PyResult<Vec<Complex<Self>>> {
        exact_pairs(values, zero)
    }
    fn export(values: &[Complex<Self>], bits: u32) -> Values {
        Values::Text(
            values
                .iter()
                .cloned()
                .map(|z| decimal_complex(z, bits))
                .collect(),
        )
    }
    fn magnitude_texts(values: &[Self]) -> Option<Vec<String>> {
        // Inside binary64's range the shortest round-trip text of `to_f64()`,
        // so that Python reads exactly that float (as before, no second
        // rounding); outside it (zero, subnormal, overflow) 21 significant
        // digits: a magnitude's size at any exponent.
        Some(
            values
                .iter()
                .map(|x| {
                    let f = binary64(x);
                    if f.is_normal() {
                        format!("{f:e}")
                    } else {
                        format!("{x:.20e}")
                    }
                })
                .collect(),
        )
    }
}

/// The prime-field carrier of the exact helicity-zero filter (M-LIT LIT-R2):
/// imported from exact rational texts (reduced modulo p), exported as the
/// residues' decimal texts.
impl Exchanged for Fp {
    fn import(values: &Bound<'_, PyAny>, zero: &Self) -> PyResult<Vec<Complex<Self>>> {
        exact_pairs(values, zero)
    }
    fn export(values: &[Complex<Self>], _bits: u32) -> Values {
        Values::Text(
            values
                .iter()
                .map(|z| [z.re.to_string(), z.im.to_string()])
                .collect(),
        )
    }
}

impl Exchanged for Rational {
    fn import(values: &Bound<'_, PyAny>, zero: &Self) -> PyResult<Vec<Complex<Self>>> {
        exact_pairs(values, zero)
    }
    fn export(values: &[Complex<Self>], _bits: u32) -> Values {
        Values::Text(
            values
                .iter()
                .map(|z| [z.re.to_string(), z.im.to_string()])
                .collect(),
        )
    }
}

fn item<'py>(inputs: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    inputs
        .get_item(key)?
        .ok_or_else(|| error(format!("batch input {key:?} is missing")))
}

fn rationals(values: Vec<String>) -> PyResult<Vec<Rational>> {
    values
        .iter()
        .map(|value| parse_rational(value).map_err(error))
        .collect()
}

/// A batch's squared plan masses (`inputs["masses"]`): per mass id an exact
/// text, or an `[re, im]` pair of them (a complex-mass scheme's pole mass);
/// returns the real parts and the imaginary parts (empty when every entry is
/// a text, `V2Batch::masses_imaginary`).
fn squared_masses(value: &Bound<'_, PyAny>) -> PyResult<(Vec<Rational>, Vec<Rational>)> {
    let mut real = Vec::new();
    let mut imaginary = Vec::new();
    let mut complex = false;
    for item in value.try_iter()? {
        let item = item?;
        if let Ok(text) = item.extract::<String>() {
            real.push(parse_rational(&text).map_err(error)?);
            imaginary.push(Rational::from(0));
        } else {
            let [re, im]: [String; 2] = item.extract()?;
            real.push(parse_rational(&re).map_err(error)?);
            imaginary.push(parse_rational(&im).map_err(error)?);
            complex = true;
        }
    }
    if !complex {
        imaginary.clear();
    }
    Ok((real, imaginary))
}

fn batch<T: Exchanged>(inputs: &Bound<'_, PyDict>, zero: &T) -> PyResult<V2Batch<T>> {
    let native = inputs.contains("parameters")?;
    // Bound natively from the external parameters (`Trees::fill`).
    let (masses, masses_imaginary) = if native {
        (Vec::new(), Vec::new())
    } else {
        squared_masses(&item(inputs, "masses")?)?
    };
    let per_point = |key: &str| -> PyResult<Vec<Vec<Complex<T>>>> {
        if native {
            return Ok(Vec::new());
        }
        item(inputs, key)?
            .try_iter()?
            .map(|values| T::import(&values?, zero))
            .collect()
    };
    Ok(V2Batch {
        momenta: item(inputs, "momenta")?
            .extract::<Vec<Vec<String>>>()?
            .into_iter()
            .map(rationals)
            .collect::<PyResult<_>>()?,
        scales: rationals(item(inputs, "scales")?.extract()?)?,
        masses,
        masses_imaginary,
        // The legs' squared masses, the on-shell invariants (DESIGN §11.1);
        // bound natively from the external parameters like `masses`. A
        // synthetic batch without external states (timing tools) may omit
        // them: its invariants then all come from the momenta.
        leg_masses: match inputs.get_item("leg_masses")? {
            Some(values) if !native => values
                .extract::<Vec<String>>()?
                .into_iter()
                .map(|text| parse_rational(&text).map(Some).map_err(error))
                .collect::<PyResult<_>>()?,
            _ => Vec::new(),
        },
        constants: if native {
            Vec::new()
        } else {
            T::import(&item(inputs, "constants")?, zero)?
        },
        block_rows: per_point("block_rows")?,
        born: per_point("born")?,
    })
}

/// The native tree program of an executor and its carrier form.
struct Trees {
    /// Shared by the executors `V2Executor::derive` makes.
    program: Arc<TreeProgram>,
    /// The program in the executor's carrier (a `TreeRuntime<T>`), built on
    /// first use; the executor is shared with Python threads, hence the lock
    /// (and executors of one carrier derived from each other share it).
    runtime: Arc<Mutex<Option<Box<dyn Any + Send>>>>,
    /// Cached tree liveness for structurally zero Born rows (built once per
    /// program for inclusive schedule-B evaluations without observable columns).
    structural_trees:
        Arc<std::sync::OnceLock<Option<Arc<rusticol_core::loop_v2::trees::TreeRows>>>>,
    /// The program's structurally live Born rows
    /// (`TreeProgram::structurally_live_born_rows`), formed on first use.
    structural_born: Arc<std::sync::OnceLock<Option<Vec<bool>>>>,
    /// Cached runtime parity (`h <-> -h`) certification per external parameter binding.
    parity_cache: Arc<rusticol_core::loop_v2::parity::ParityCache>,
}

/// What a batch's tree fills share (`Trees::prepare`): the bound
/// parameters of every point, its spin and loop-side sources, and whether
/// they hold one entry per point (else the batch fills at once, which
/// refuses them).
struct Filling<T> {
    values: Vec<Rational>,
    bound: BoundParameters<T>,
    sources: Option<Vec<rusticol_core::loop_v2::trees::PointSources<T>>>,
    loop_sources: Option<Vec<rusticol_core::loop_v2::trees::LoopSources<T>>>,
    points: usize,
    /// A selection's row liveness of the tree program (`evaluate_with`).
    rows: Option<Arc<rusticol_core::loop_v2::trees::TreeRows>>,
}

impl<T: Clone> Filling<T> {
    fn cuts(&self) -> bool {
        self.bound.trees.holds(self.points)
            && self.sources.as_ref().is_none_or(|s| s.len() == self.points)
            && self
                .loop_sources
                .as_ref()
                .is_none_or(|s| s.len() == self.points)
    }
}

/// Bytes of block rows and Born components of one streamed part of a batch
/// (`evaluate_with`): the batch fills, dresses and reduces that many points
/// (whole lane chunks) at a time.
const ROW_BUDGET: usize = 3 << 30;

/// Per-call memory bounds of an evaluation (`V2Executor.evaluate`): points
/// per streamed part (rounded up to whole lane chunks) and per tree fill;
/// None: from [`ROW_BUDGET`] and [`TREE_FILL_BUDGET`].
#[derive(Clone, Copy, Default)]
struct Bounds {
    part_points: Option<usize>,
    fill_points: Option<usize>,
    /// Whether an amplitude-mode call keeping every row may dress one row of
    /// each certified helicity pair (`parity::select_induced`).
    dress_halving: bool,
}

/// Build the carrier's tree runtime of `trees` now unless it is built
/// (`V2Executor.warm`; what [`Trees::bind`] builds on first use).
fn warm_trees<T: Exchanged + Real + TreeCarrier + Send + Sync>(
    py: Python<'_>,
    executor: &Executor,
    trees: &Trees,
    zero: &T,
) -> PyResult<()>
where
    Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
    TreeRuntime<T>: Send,
{
    let mut guard = trees
        .runtime
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !guard
        .as_ref()
        .is_some_and(|runtime| runtime.is::<TreeRuntime<T>>())
    {
        // On the executor's pool, as an evaluation builds it.
        let program = &trees.program;
        let built = py
            .detach(|| executor.install(|| program.runtime(zero)))
            .map_err(error)?;
        *guard = Some(Box::new(built));
    }
    Ok(())
}

impl Trees {
    /// The program's structurally live Born rows (None: every row may have
    /// a Born amplitude), formed once.
    fn structural_born(&self) -> Option<&[bool]> {
        self.structural_born
            .get_or_init(|| self.program.structurally_live_born_rows())
            .as_deref()
    }

    /// The batch's bound parameters (`TreeProgram::bind`) and the carrier's
    /// tree runtime, built on first use.
    fn bind<'a, T: Exchanged + Real + TreeCarrier>(
        program: &TreeProgram,
        guard: &'a mut Option<Box<dyn Any + Send>>,
        values: &[Rational],
        scales: &[Rational],
        zero: &T,
    ) -> PyResult<(&'a mut TreeRuntime<T>, BoundParameters<T>)>
    where
        Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
        TreeRuntime<T>: Send,
    {
        let fresh = !guard
            .as_ref()
            .is_some_and(|runtime| runtime.is::<TreeRuntime<T>>());
        if fresh {
            *guard = Some(Box::new(program.runtime(zero).map_err(error)?));
        }
        let runtime = guard
            .as_mut()
            .and_then(|runtime| runtime.downcast_mut::<TreeRuntime<T>>())
            .expect("a runtime of this carrier");
        let bound = program
            .bind(runtime, values, scales, zero)
            .map_err(|failure| {
                if rusticol_core::loop_v2::trees::is_nonfinite_counterterm(&failure) {
                    NonFiniteCountertermError::new_err(failure.to_string())
                } else if rusticol_core::loop_v2::trees::is_counterterm_branch(&failure) {
                    CountertermBranchError::new_err(failure.to_string())
                } else {
                    error(failure)
                }
            })?;
        Ok((runtime, bound))
    }

    /// The batch's exact external parameter values (`parameters`).
    fn values(inputs: &Bound<'_, PyDict>) -> PyResult<Vec<Rational>> {
        rationals(item(inputs, "parameters")?.extract::<Vec<String>>()?)
    }

    /// Native block rows and Born components of a batch (filled into
    /// `batch`); returns every other input for inspection. The binding and
    /// the tree and closure stages run on `executor`'s pool (its `threads`
    /// bound), not on the global one, as the SDK runtime's
    /// (`v2_runtime::V2Runtime`).
    fn fill<T: Exchanged + Real + TreeCarrier + Send + Sync>(
        &mut self,
        executor: &Executor,
        inputs: &Bound<'_, PyDict>,
        batch: &mut V2Batch<T>,
        poles: bool,
        zero: &T,
    ) -> PyResult<TreeInputs<T>>
    where
        Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
        TreeRuntime<T>: Send,
    {
        let filling = self.prepare(executor, inputs, &batch.scales, zero)?;
        let points = batch.momenta.len();
        self.fill_part(executor, &filling, 0..points, batch, poles, None, zero)
    }

    /// Bind a batch (`scales`: every point's) and read its sources.
    fn prepare<T: Exchanged + Real + TreeCarrier + Send + Sync>(
        &self,
        executor: &Executor,
        inputs: &Bound<'_, PyDict>,
        scales: &[Rational],
        zero: &T,
    ) -> PyResult<Filling<T>>
    where
        Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
        TreeRuntime<T>: Send,
    {
        let values = Self::values(inputs)?;
        let sources = match inputs.get_item("sources")? {
            Some(value) if !value.is_none() => Some(point_sources(&value, zero)?),
            _ => None,
        };
        let loop_sources = match inputs.get_item("loop_sources")? {
            Some(value) if !value.is_none() => Some(loop_sources(&value, zero)?),
            _ => None,
        };
        let mut guard = self
            .runtime
            .lock()
            .map_err(|_| error("a poisoned tree runtime"))?;
        let slot: &mut Option<Box<dyn Any + Send>> = &mut guard;
        let program = &*self.program;
        let bound = executor.install(|| -> PyResult<_> {
            Ok(Self::bind(program, slot, &values, scales, zero)?.1)
        })?;
        Ok(Filling {
            values,
            bound,
            sources,
            loop_sources,
            points: scales.len(),
            rows: None,
        })
    }

    /// The tree fill of the points `range` of a prepared batch into `batch`
    /// (a batch of those points: momenta and scales), `fill` points at a
    /// time (None: `TreeProgram::fill_points` within its budget). The block
    /// rows and Born components move into `batch`; the other inputs are
    /// returned.
    #[allow(clippy::too_many_arguments)]
    fn fill_part<T: Exchanged + Real + TreeCarrier + Send + Sync>(
        &self,
        executor: &Executor,
        filling: &Filling<T>,
        range: std::ops::Range<usize>,
        batch: &mut V2Batch<T>,
        poles: bool,
        fill: Option<usize>,
        zero: &T,
    ) -> PyResult<TreeInputs<T>>
    where
        Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
        TreeRuntime<T>: Send,
    {
        let whole = range.len() == filling.points;
        if !whole && !filling.cuts() {
            return Err(error(
                "a batch with per-point inputs of another length fills at once",
            ));
        }
        let mut guard = self
            .runtime
            .lock()
            .map_err(|_| error("a poisoned tree runtime"))?;
        let runtime = guard
            .as_mut()
            .and_then(|runtime| runtime.downcast_mut::<TreeRuntime<T>>())
            .ok_or_else(|| error("the tree runtime of another carrier"))?;
        let program = &*self.program;
        let selected;
        let trees = if whole {
            &filling.bound.trees
        } else {
            selected = filling.bound.trees.select(range.clone());
            &selected
        };
        let sources = filling
            .sources
            .as_deref()
            .map(|all| if whole { all } else { &all[range.clone()] });
        let loop_sources = filling
            .loop_sources
            .as_deref()
            .map(|all| if whole { all } else { &all[range.clone()] });
        let momenta = &batch.momenta;
        let constants = &filling.bound.constants;
        let mut out = executor.install(|| -> PyResult<_> {
            let chunk = fill.unwrap_or_else(|| {
                program.fill_points::<T>(momenta.len(), loop_sources.is_some(), TREE_FILL_BUDGET)
            });
            program
                .inputs_chunked(
                    runtime,
                    executor.plan(),
                    trees,
                    momenta,
                    constants,
                    poles,
                    sources,
                    loop_sources,
                    chunk,
                    filling.rows.as_deref(),
                    zero,
                )
                .map_err(error)
        })?;
        batch.constants = filling.bound.constants.clone();
        batch.masses = filling.bound.masses.clone();
        batch.masses_imaginary = filling.bound.masses_imaginary.clone();
        batch.leg_masses = filling.bound.leg_masses.clone();
        batch.block_rows = std::mem::take(&mut out.block_rows);
        batch.born = std::mem::take(&mut out.born);
        Ok(out)
    }

    /// Points per streamed part of a batch of `points` points on `lanes`
    /// lanes: whole lane chunks whose block rows and Born components fit in
    /// [`ROW_BUDGET`] (at least one chunk; the whole batch when it fits).
    fn part_points<T>(&self, points: usize, lanes: usize) -> usize {
        let point = self.program.row_values().max(1) * std::mem::size_of::<Complex<T>>();
        let fit = ROW_BUDGET / point / lanes.max(1) * lanes.max(1);
        if fit >= points {
            points.max(1)
        } else {
            fit.max(lanes.max(1))
        }
    }
}

/// The masks of one evaluation call (`V2Executor.evaluate`'s `rows`,
/// `basis`, `components` and `families`): an evaluation-time selection run
/// on the executor of a template column set, one program for every
/// selection (`loops/v2/native_observables.py`; DESIGN §8.5): the shared
/// `rusticol_loop_reduction::v2_runtime::template::CallMasks`, which the
/// native SDKs' selections apply the same way (lit-fc-hel (G5)).
type Selection = rusticol_loop_reduction::v2_runtime::template::CallMasks;

/// Per point spin sources (`inputs["sources"]`): per point `(vectors,
/// rows)`, `vectors` (1-based leg label, four `[re, im]` exact texts) and
/// `rows` a kept flag per Born row, or None (every row).
#[allow(clippy::type_complexity)]
fn point_sources<T: V2Carrier>(
    value: &Bound<'_, PyAny>,
    zero: &T,
) -> PyResult<Vec<rusticol_core::loop_v2::trees::PointSources<T>>> {
    let parsed: Vec<(Vec<(usize, Vec<[String; 2]>)>, Option<Vec<bool>>)> = value.extract()?;
    parsed
        .into_iter()
        .map(|(vectors, rows)| {
            let vectors = source_vectors(vectors, zero)?;
            Ok(rusticol_core::loop_v2::trees::PointSources {
                vectors,
                rows,
                basis: None,
            })
        })
        .collect()
}

/// Per point loop-side sources (`inputs["loop_sources"]`, the asymmetric
/// Ward mode, `loops/v2/ward.py`): per point its (1-based leg label, four
/// `[re, im]` exact texts) pairs (empty: the point's physical trees).
fn loop_sources<T: V2Carrier>(
    value: &Bound<'_, PyAny>,
    zero: &T,
) -> PyResult<Vec<rusticol_core::loop_v2::trees::LoopSources<T>>> {
    let parsed: Vec<Vec<(usize, Vec<[String; 2]>)>> = value.extract()?;
    parsed
        .into_iter()
        .map(|vectors| source_vectors(vectors, zero))
        .collect()
}

/// Literal complex four-vectors per leg from exact `[re, im]` texts.
#[allow(clippy::type_complexity)]
fn source_vectors<T: V2Carrier>(
    vectors: Vec<(usize, Vec<[String; 2]>)>,
    zero: &T,
) -> PyResult<Vec<(usize, [Complex<T>; 4])>> {
    vectors
        .into_iter()
        .map(|(leg, components)| {
            if components.len() != 4 {
                return Err(error("a spin source is a complex four-vector"));
            }
            let parsed = components
                .iter()
                .map(|[re, im]| {
                    Ok(Complex::new(
                        zero.from_rational(&parse_rational(re).map_err(error)?),
                        zero.from_rational(&parse_rational(im).map_err(error)?),
                    ))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let array: [Complex<T>; 4] = parsed
                .try_into()
                .map_err(|_| error("a spin source is a complex four-vector"))?;
            Ok((leg, array))
        })
        .collect()
}

type ExportedNumerators = Vec<Vec<(usize, usize, usize, Vec<Values>)>>;

fn export_numerators<T: Exchanged>(
    points: Vec<PointNumerators<T>>,
    bits: u32,
) -> ExportedNumerators {
    points
        .into_iter()
        .map(|families| {
            families
                .into_iter()
                .map(|(family, order, rank, columns)| {
                    (
                        family,
                        order,
                        rank,
                        columns.iter().map(|c| T::export(c, bits)).collect(),
                    )
                })
                .collect()
        })
        .collect()
}

/// The lane values of one point, in lane order: binary64 pairs, or decimal
/// text pairs (`Values`).
enum LaneValues {
    Float(Vec<[f64; 2]>),
    Text(Vec<[String; 2]>),
}

impl LaneValues {
    fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Text(v) => v.len(),
        }
    }

    /// Values `range` as the list of `[re, im]` pairs `Values` exports.
    fn pairs<'py>(
        &self,
        py: Python<'py>,
        range: std::ops::Range<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Self::Float(v) => v[range].into_pyobject(py)?.into_any(),
            Self::Text(v) => v[range].into_pyobject(py)?.into_any(),
        })
    }

    /// Value `index` as the `[re, im]` pair `Values` exports.
    fn pair<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self {
            Self::Float(v) => v[index].into_pyobject(py)?.into_any(),
            Self::Text(v) => v[index].clone().into_pyobject(py)?.into_any(),
        })
    }

    /// Python's `==` of the formed values (binary64 by `==`: a NaN never
    /// equals itself, -0.0 equals 0.0; empty float and text stores both form
    /// `[]` and therefore compare equal).
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Float(a), Self::Text(b)) => a.is_empty() && b.is_empty(),
            (Self::Text(a), Self::Float(b)) => a.is_empty() && b.is_empty(),
        }
    }
}

/// A position of a native sequence (`V2Lanes`, `V2Values`): `index` as
/// Python reads it (a negative one from the end), checked against `count`.
fn sequence_index(index: &Bound<'_, PyAny>, count: usize) -> PyResult<usize> {
    // Run Python's `__index__` protocol separately from `isize` narrowing so an
    // `OverflowError` raised by a custom `__index__` propagates as on Python
    // lists, while narrowing a huge `int` (`±2**100`) maps to `IndexError`.
    let int_owned;
    let int_obj = if index.is_instance_of::<pyo3::types::PyInt>() {
        index
    } else {
        int_owned = index
            .py()
            .import("operator")?
            .call_method1("index", (index,))?;
        &int_owned
    };
    let position: isize = match int_obj.extract::<isize>() {
        Ok(position) => position,
        Err(err) if err.is_instance_of::<pyo3::exceptions::PyOverflowError>(index.py()) => {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "sequence index out of range",
            ));
        }
        Err(err) => return Err(err),
    };
    let count = count as isize;
    let found = if position < 0 {
        position
            .checked_add(count)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("sequence index out of range"))?
    } else {
        position
    };
    if !(0..count).contains(&found) {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "sequence index out of range",
        ));
    }
    Ok(found as usize)
}

/// The items `slice` selects of a native sequence of `count` items, formed
/// by `item` (only the selected ones), as the list Python's slicing gives.
fn sequence_slice<'py>(
    py: Python<'py>,
    slice: &Bound<'py, PySlice>,
    count: usize,
    item: impl Fn(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let found = slice.indices(count as isize)?;
    let items = (0..found.slicelength)
        .map(|k| item((found.start + k as isize * found.step) as usize))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, items)?.into_any())
}

/// A point's exported complex values, owned natively (`Values`): its
/// amplitude slots (`runs`: per slot its `[re, im]` pairs, the sequence of
/// slots `Evaluation::amplitudes` exported before) or its counterterm kets
/// (no runs: the flat sequence of `[re, im]` pairs). Items are formed only
/// when read; [`induced_squares`] reads the binary64 values in place.
/// Equal to another sequence of the same items; copies and pickles are
/// plain lists of them.
#[pyclass(name = "V2Values", frozen, sequence)]
struct V2Values {
    /// Slot `i` is `values[offsets[i]..offsets[i + 1]]`; None: flat.
    offsets: Option<Vec<usize>>,
    values: LaneValues,
}

impl V2Values {
    /// The slots `slots`, one run each.
    fn slots<T: Exchanged>(slots: &[Vec<Complex<T>>], bits: u32) -> Self {
        let total = slots.iter().map(Vec::len).sum();
        let mut values = T::lane_values(total);
        let mut offsets = Vec::with_capacity(slots.len() + 1);
        offsets.push(0);
        for slot in slots {
            T::export_into(slot, bits, &mut values);
            offsets.push(values.len());
        }
        Self {
            offsets: Some(offsets),
            values,
        }
    }

    /// The flat values `values`.
    fn flat(values: Values) -> Self {
        Self {
            offsets: None,
            values: match values {
                Values::Float(v) => LaneValues::Float(v),
                Values::Text(v) => LaneValues::Text(v),
            },
        }
    }

    fn count(&self) -> usize {
        self.offsets
            .as_ref()
            .map_or(self.values.len(), |offsets| offsets.len() - 1)
    }

    fn item<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        match &self.offsets {
            Some(offsets) => self.values.pairs(py, offsets[index]..offsets[index + 1]),
            None => self.values.pair(py, index),
        }
    }

    fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = (0..self.count())
            .map(|index| self.item(py, index))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }

    /// The binary64 run `index` (a slot, or with no runs every value).
    fn floats(&self, index: Option<usize>) -> Option<&[[f64; 2]]> {
        let LaneValues::Float(values) = &self.values else {
            return None;
        };
        match (&self.offsets, index) {
            (Some(offsets), Some(i)) => Some(&values[offsets[i]..offsets[i + 1]]),
            (None, None) => Some(values),
            _ => None,
        }
    }
}

#[pymethods]
impl V2Values {
    fn __len__(&self) -> usize {
        let _unlock = pyamplicol::unlock();
        self.count()
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _unlock = pyamplicol::unlock();
        if let Ok(slice) = index.cast::<PySlice>() {
            return sequence_slice(py, slice, self.count(), |i| self.item(py, i));
        }
        self.item(py, sequence_index(index, self.count())?)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let _unlock = pyamplicol::unlock();
        self.list(py)?.as_any().try_iter()
    }

    fn __richcmp__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let _unlock = pyamplicol::unlock();
        let equal = match op {
            CompareOp::Eq | CompareOp::Ne => {
                if let Ok(other) = other.cast::<V2Values>() {
                    let other = other.get();
                    (self.count() == 0 && other.count() == 0)
                        || (self.offsets == other.offsets && self.values.same(&other.values))
                } else {
                    self.list(py)?.as_any().eq(other)?
                }
            }
            _ => return Ok(py.NotImplemented()),
        };
        Ok(PyBool::new(py, equal == matches!(op, CompareOp::Eq))
            .to_owned()
            .into_any()
            .unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let _unlock = pyamplicol::unlock();
        Ok(self.list(py)?.repr()?.to_string())
    }

    /// Copies and pickles are the plain list of the items.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let _unlock = pyamplicol::unlock();
        let list = self.list(py)?;
        (py.get_type::<PyList>(), (list,))
            .into_pyobject(py)
            .map(Bound::into_any)
    }

    fn __deepcopy__<'py>(
        &self,
        py: Python<'py>,
        _memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let _unlock = pyamplicol::unlock();
        self.list(py)
    }

    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let _unlock = pyamplicol::unlock();
        self.list(py)
    }
}

/// One point's reduction lanes, owned natively: per lane `((family, order,
/// column), values)` with `values` its `[re, im]` pairs, as a read-only
/// sequence of exactly the tuples the executor exported before (`Values`).
/// A lane's tuple is formed only when it is read (indexed or iterated):
/// assemblies that read the executor's lane sums (`Evaluation::lane_sums`)
/// never form one. Equal to another sequence of the same tuples; copies
/// and pickles are plain lists of them.
#[pyclass(name = "V2Lanes", frozen, sequence)]
struct V2Lanes {
    keys: Vec<(usize, usize, usize)>,
    /// Lane `i`'s values are `values[offsets[i]..offsets[i + 1]]`.
    offsets: Vec<usize>,
    values: LaneValues,
}

impl Default for V2Lanes {
    /// No lanes (a point without a re-test).
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            offsets: vec![0],
            values: LaneValues::Float(Vec::new()),
        }
    }
}

impl V2Lanes {
    fn new<T: Exchanged>(
        lanes: &[(rusticol_core::loop_execution::v2::LaneKey, Vec<Complex<T>>)],
        bits: u32,
    ) -> Self {
        let mut keys = Vec::with_capacity(lanes.len());
        let mut offsets = Vec::with_capacity(lanes.len() + 1);
        offsets.push(0);
        let total = lanes.iter().map(|(_, value)| value.len()).sum();
        let mut values = T::lane_values(total);
        for (key, value) in lanes {
            keys.push((key.family, key.order, key.column));
            T::export_into(value, bits, &mut values);
            offsets.push(values.len());
        }
        Self {
            keys,
            offsets,
            values,
        }
    }

    fn lane<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyAny>> {
        let values = self
            .values
            .pairs(py, self.offsets[index]..self.offsets[index + 1])?;
        Ok((self.keys[index], values).into_pyobject(py)?.into_any())
    }

    fn list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = (0..self.keys.len())
            .map(|index| self.lane(py, index))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }

    fn same(&self, other: &Self) -> bool {
        // Python's comparison of the formed tuples.
        self.keys == other.keys && self.offsets == other.offsets && self.values.same(&other.values)
    }
}

#[pymethods]
impl V2Lanes {
    fn __len__(&self) -> usize {
        let _unlock = pyamplicol::unlock();
        self.keys.len()
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        index: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _unlock = pyamplicol::unlock();
        if let Ok(slice) = index.cast::<PySlice>() {
            return sequence_slice(py, slice, self.keys.len(), |i| self.lane(py, i));
        }
        self.lane(py, sequence_index(index, self.keys.len())?)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let _unlock = pyamplicol::unlock();
        self.list(py)?.as_any().try_iter()
    }

    fn __richcmp__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let _unlock = pyamplicol::unlock();
        let equal = match op {
            CompareOp::Eq | CompareOp::Ne => {
                if let Ok(other) = other.cast::<V2Lanes>() {
                    self.same(other.get())
                } else {
                    self.list(py)?.as_any().eq(other)?
                }
            }
            _ => return Ok(py.NotImplemented()),
        };
        Ok(PyBool::new(py, equal == matches!(op, CompareOp::Eq))
            .to_owned()
            .into_any()
            .unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let _unlock = pyamplicol::unlock();
        Ok(self.list(py)?.repr()?.to_string())
    }

    /// Copies and pickles are the plain list of the lane tuples.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let _unlock = pyamplicol::unlock();
        let list = self.list(py)?;
        (py.get_type::<PyList>(), (list,))
            .into_pyobject(py)
            .map(Bound::into_any)
    }

    /// `__reduce__`'s list (fresh tuples), for `copy.deepcopy` too.
    fn __deepcopy__<'py>(
        &self,
        py: Python<'py>,
        _memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let _unlock = pyamplicol::unlock();
        self.list(py)
    }

    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let _unlock = pyamplicol::unlock();
        self.list(py)
    }
}

/// Python form of an evaluation.
#[derive(IntoPyObject)]
struct Evaluation {
    /// |A0|² per point and squared Born order (native trees with a colour
    /// metric), else None.
    born: Option<Vec<Values>>,
    /// With loop-side sources (`inputs["loop_sources"]`): per point and
    /// squared Born order the Born interference of the physical bra with the
    /// loop-side ket (`TreeInputs::loop_born`), else None.
    loop_born: Option<Vec<Values>>,
    /// The counterterm and external-field outputs per point (native trees
    /// with counterterms), else None.
    counterterms: Option<Vec<Values>>,
    /// Per point and observable column its complex outputs (native trees
    /// with observable columns), else None.
    columns: Option<Vec<Vec<Values>>>,
    /// With `dipoles` (native trees): per point the colour correlations of
    /// the Born vectors (`Correlator::evaluate`: per sandwich the `c × c`
    /// values, flattened), else None.
    dipoles: Option<Vec<Values>>,
    families: Vec<V2Lanes>,
    check: Option<Vec<V2Lanes>>,
    /// Per point and numerator column that has lanes, `(column, lanes,
    /// sums)`: the column's lane integrals summed per Laurent coefficient in
    /// lane order (`families`' order, from zero), the sums the Python
    /// assembly forms from `families` (`lane_sums`).
    lane_sums: Vec<Vec<(usize, usize, Values)>>,
    bare: Vec<Vec<Values>>,
    budget: Vec<Option<Vec<Reals>>>,
    /// Amplitude-mode plans (loop-induced): per point and (loop order,
    /// column) slot `order * columns + column` the bare loop amplitude per
    /// Laurent coefficient (`PointResult::amplitudes`), else None.
    amplitudes: Option<Vec<V2Values>>,
    /// Their re-test, when a check ran.
    amplitude_check: Option<Vec<Vec<Values>>>,
    /// Per point and slot `Σ_f |ΔΩ_f| / (16π²)` per coefficient (`Reals`),
    /// when a check ran.
    amplitude_budget: Option<Vec<Vec<Reals>>>,
    /// With `term_scale`, per point and slot the term scale
    /// `Σ_f Σ_α |N_α| |I_α| / (16π²)` per coefficient (`Reals`;
    /// `PointResult::amplitude_scale`), else None.
    amplitude_scale: Option<Vec<Vec<Reals>>>,
    /// Amplitude-mode plans with native trees and counterterms: per point
    /// the counterterm kets (`TreeInputs::kets`: rows × ket components in
    /// the counterterm program's layout), else None.
    counterterm_kets: Option<Vec<V2Values>>,
    /// An amplitude-mode row selection (`rows`): the plan rows, ascending,
    /// whose slots `amplitudes`, their re-test, budget and term scale and
    /// `counterterm_kets` carry (the layout of every row restricted to
    /// them: lit-dress (H), the unselected rows are not exported); else
    /// None (every row).
    amplitude_rows: Option<Vec<usize>>,
    failures: Vec<Vec<String>>,
    /// Per point the backend's measures of its refused lanes, `(kind,
    /// value)` (`PointResult::measures`; m-lit ux-polish item 4).
    refusal_measures: Vec<Vec<(&'static str, f64)>>,
    /// Per point the lanes the lane rescue served, `((family, order,
    /// column), carrier)` (`PointResult::rescued`; USER 2026-11-18).
    rescued: Vec<Vec<((usize, usize, usize), &'static str)>>,
    /// Per point the term-scale moments the lane rescue served, `((family,
    /// monomial), carrier)` (`PointResult::rescued_moments`, apart from the
    /// lanes).
    rescued_moments: Vec<Vec<((usize, usize), &'static str)>>,
    /// Per point the lanes the reduction backend rescued within its own
    /// reduction, `((family, order, column), carrier, estimate)`
    /// (`PointResult::local_rescued`: NinjaRS's cancellation rescue, with
    /// the re-reduction's relative error estimate).
    local_rescued: Vec<Vec<((usize, usize, usize), &'static str, f64)>>,
    /// Per point the lanes served without accuracy evidence, `((family,
    /// order, column), reason)` (`PointResult::uncertified`).
    uncertified: Vec<Vec<((usize, usize, usize), &'static str)>>,
    /// Per point the absolute bounds `((family, order, column), [finite,
    /// 1/eps, 1/eps^2])` of its uncertified lanes that have one, in the
    /// lane's own units (`PointResult::uncertified_bounds`); an uncertified
    /// lane absent here has no finite bound.
    uncertified_bounds: Vec<Vec<((usize, usize, usize), [f64; 3])>>,
    report: ReportObject,
}

#[derive(IntoPyObject)]
struct ReportObject {
    seconds: BTreeMap<&'static str, f64>,
    counts: BTreeMap<&'static str, u64>,
    reals_per_lane: BTreeMap<&'static str, u64>,
    real_bytes: usize,
    lanes: usize,
    threads: usize,
}

fn real_values<T: Exchanged + Real>(values: &[T], zero: &T, bits: u32) -> Values {
    T::export(
        &values
            .iter()
            .map(|x| Complex::new(x.clone(), zero.clone()))
            .collect::<Vec<_>>(),
        bits,
    )
}

/// Per numerator column that has lanes, `(column, lanes, sums)`: the
/// column's lane integrals summed per Laurent coefficient in the lanes'
/// order, each sum starting from zero, so that the sums are exactly those of
/// adding the exported lanes one after another (`Evaluation::lane_sums`);
/// columns in ascending order. A lane whose coefficient count differs from
/// its column's first lane adds its common coefficients only.
fn lane_sums<T: Exchanged + Real>(
    lanes: &[(rusticol_core::loop_execution::v2::LaneKey, Vec<Complex<T>>)],
    bits: u32,
) -> Vec<(usize, usize, Values)> {
    let mut columns: BTreeMap<usize, (usize, Vec<Complex<T>>)> = BTreeMap::new();
    for (key, value) in lanes {
        let (count, sums) = columns.entry(key.column).or_insert_with(|| {
            let sums = value
                .iter()
                .map(|z| Complex::new(z.re.zero(), z.re.zero()))
                .collect();
            (0, sums)
        });
        *count += 1;
        for (s, z) in sums.iter_mut().zip(value) {
            *s += z;
        }
    }
    columns
        .into_iter()
        .map(|(column, (count, sums))| (column, count, T::export(&sums, bits)))
        .collect()
}

fn export_evaluation<T: Exchanged + Real>(
    results: Vec<PointResult<T>>,
    report: Report,
    bits: u32,
    born: Option<Vec<Values>>,
    loop_born: Option<Vec<Values>>,
    counterterms: Option<Vec<Values>>,
    columns: Option<Vec<Vec<Values>>>,
) -> Evaluation {
    let lanes = |values: &[(rusticol_core::loop_execution::v2::LaneKey, Vec<Complex<T>>)]| {
        V2Lanes::new(values, bits)
    };
    let checked = results.iter().any(|r| r.check.is_some());
    let amplitude = results.iter().any(|r| !r.amplitudes.is_empty());
    let amplitude_checked = results.iter().any(|r| r.amplitude_check.is_some());
    let slots = |values: &[Vec<Complex<T>>]| {
        values
            .iter()
            .map(|slot| T::export(slot, bits))
            .collect::<Vec<_>>()
    };
    let amplitudes = amplitude.then(|| {
        results
            .iter()
            .map(|r| V2Values::slots(&r.amplitudes, bits))
            .collect()
    });
    let amplitude_check = amplitude_checked.then(|| {
        results
            .iter()
            .map(|r| r.amplitude_check.as_deref().map(slots).unwrap_or_default())
            .collect()
    });
    let amplitude_budget = amplitude_checked.then(|| {
        results
            .iter()
            .map(|r| {
                r.amplitude_budget
                    .as_ref()
                    .map(|budget| budget.iter().map(|slot| reals(slot)).collect())
                    .unwrap_or_default()
            })
            .collect()
    });
    let scaled = results.iter().any(|r| !r.amplitude_scale.is_empty());
    let amplitude_scale = scaled.then(|| {
        results
            .iter()
            .map(|r| r.amplitude_scale.iter().map(|slot| reals(slot)).collect())
            .collect()
    });
    Evaluation {
        amplitudes,
        amplitude_check,
        amplitude_budget,
        amplitude_scale,
        counterterm_kets: None,
        amplitude_rows: None,
        born,
        loop_born,
        counterterms,
        columns,
        dipoles: None,
        families: results.iter().map(|r| lanes(&r.families)).collect(),
        lane_sums: results
            .iter()
            .map(|r| lane_sums(&r.families, bits))
            .collect(),
        check: checked.then(|| {
            results
                .iter()
                .map(|r| r.check.as_deref().map(&lanes).unwrap_or_default())
                .collect()
        }),
        bare: results
            .iter()
            .map(|r| {
                r.bare
                    .iter()
                    .map(|column| {
                        let zero = column.first().map(|x| x.zero());
                        T::export(
                            &column
                                .iter()
                                .map(|x| Complex::new(x.clone(), zero.clone().expect("value")))
                                .collect::<Vec<_>>(),
                            bits,
                        )
                    })
                    .collect()
            })
            .collect(),
        budget: results
            .iter()
            .map(|r| {
                r.budget
                    .as_ref()
                    .map(|columns| columns.iter().map(|column| reals(column)).collect())
            })
            .collect(),
        refusal_measures: results
            .iter()
            .map(|r| {
                r.measures
                    .iter()
                    .map(|m| (m.kind.name(), m.value))
                    .collect()
            })
            .collect(),
        rescued: results
            .iter()
            .map(|r| {
                r.rescued
                    .iter()
                    .map(|(key, carrier)| ((key.family, key.order, key.column), carrier.name()))
                    .collect()
            })
            .collect(),
        rescued_moments: results
            .iter()
            .map(|r| {
                r.rescued_moments
                    .iter()
                    .map(|(family, monomial, carrier)| ((*family, *monomial), carrier.name()))
                    .collect()
            })
            .collect(),
        local_rescued: results
            .iter()
            .map(|r| {
                r.local_rescued
                    .iter()
                    .map(|(key, carrier, estimate)| {
                        (
                            (key.family, key.order, key.column),
                            carrier.name(),
                            *estimate,
                        )
                    })
                    .collect()
            })
            .collect(),
        uncertified: results
            .iter()
            .map(|r| {
                r.uncertified
                    .iter()
                    .map(|(key, reason)| ((key.family, key.order, key.column), *reason))
                    .collect()
            })
            .collect(),
        uncertified_bounds: results
            .iter()
            .map(|r| {
                r.uncertified_bounds
                    .iter()
                    .map(|(key, bound)| ((key.family, key.order, key.column), *bound))
                    .collect()
            })
            .collect(),
        failures: results.into_iter().map(|r| r.failures).collect(),
        report: ReportObject {
            seconds: report.seconds,
            counts: report.counts,
            reals_per_lane: report.reals_per_lane,
            real_bytes: report.real_bytes,
            lanes: report.lanes,
            threads: report.threads,
        },
    }
}

#[derive(Clone, Copy)]
enum Carriers {
    Double,
    DoubleDouble,
    Arbitrary(u32),
    Exact,
    /// The field F_p, p = 2^61 - 1 (numerators only; the exact
    /// helicity-zero filter, `rusticol_core::loop_v2::prime`).
    Prime,
}

/// The native v2 executor of one plan and carrier. `lanes` is the SIMD
/// lane count per chunk (default 16, gate G0); `threads` bounds the family
/// threads (default: all cores); `forms` picks the kernel form per step:
/// `rule` (gate G0's selection rule), `fused` or `split` (wherever a step
/// can split).
#[pyclass]
struct V2Executor {
    executor: Executor,
    carrier: Carriers,
    /// The binary64 reduction engine: `fast` (production) or `generic`
    /// (oracle and cost reference of selected master poles).
    engine: String,
    /// The reduction backends of the carrier, NinjaRS's then TIRust's, each
    /// built on first use (`backend_of`), shared with the executors derived
    /// with the same carrier and engine ([`SharedBackends`]).
    backends: SharedBackends,
    trees: Option<Trees>,
    /// Whether the plan is TIR-only (a family beyond NinjaRS's rank <= N + 2,
    /// m-lit lit-eft): NinjaRS then checks the dressed families per call.
    tir_only: bool,
    /// This executor's own TIRust options (`prepare_reduction`), enforced
    /// whenever checking out the shared TIRust backend so derived executors
    /// with different thread counts or explicit store/target settings never
    /// inherit another executor's TIRust policy.
    #[cfg(feature = "tir")]
    tir_options: Option<rusticol_loop_reduction::v2_tir::TirOptions>,
}

#[cfg(feature = "tir")]
fn ensure_tir_backend(
    slots: &mut [Option<V2Backends>; 2],
    carrier: Carriers,
    plan: &LoopProgramV4,
    options: rusticol_loop_reduction::v2_tir::TirOptions,
) -> PyResult<()> {
    if matches!(carrier, Carriers::Exact | Carriers::Prime) {
        return Err(error("the exact carrier dresses numerators only"));
    }
    let bits = carrier_bits(carrier)?;
    let slot = &mut slots[Reduction::TiRust as usize];
    let current = match slot {
        Some(V2Backends::TiRust(backend)) => Some(*backend.options()),
        _ => None,
    };
    let target_only = current.is_some_and(|current| {
        current != options
            && (rusticol_loop_reduction::v2_tir::TirOptions {
                acceptance: options.acceptance,
                unchecked: options.unchecked,
                ..current
            }) == options
    });
    if let (true, Some(backend)) = (target_only, slot.as_mut()) {
        // Another target or unchecked setting: the acceptance and the mode
        // only, the plans stay.
        backend.set_target_acceptance(options.acceptance);
        backend.set_unchecked(options.unchecked);
    } else if current != Some(options) {
        *slot = Some(
            V2Backends::tirust_with(runtime::plan_histogram(plan), bits, options).map_err(error)?,
        );
    }
    Ok(())
}

impl V2Executor {
    /// This executor's effective TIRust options for a call with `unchecked`:
    /// its own `prepare_reduction` options if configured, otherwise the
    /// default target options (store off).
    #[cfg(feature = "tir")]
    fn effective_tir_options(
        &self,
        unchecked: bool,
    ) -> rusticol_loop_reduction::v2_tir::TirOptions {
        let mut options = self.tir_options.unwrap_or_else(|| {
            rusticol_loop_reduction::v2_tir::TirOptions::for_target(
                rusticol_loop_reduction::reduction_policy::DEFAULT_TARGET,
            )
        });
        options.unchecked = unchecked;
        options
    }
}

/// The reduction backends of one carrier and binary64 engine, NinjaRS's
/// then TIRust's, shared by the executors derived from each other with that
/// carrier and engine (`V2Executor.derive`: one process's lane counts and
/// thread bounds), so that each backend (NinjaRS's generic reductions, built
/// per (propagators, rank) on first use, and TIRust's plans) is built once
/// for all of them. A backend holds no lane count and every call sets its
/// options (`backend_of`'s callers): a call takes the backends out for its
/// duration ([`Self::take`]) and puts them back; a concurrent call of
/// another of the executors finds the slot empty and builds its own, of
/// which the first one put back is kept. The lock is held only to move them,
/// never across a release of the GIL.
#[derive(Clone, Default)]
struct SharedBackends(Arc<Mutex<[Option<V2Backends>; 2]>>);

impl SharedBackends {
    fn take(&self) -> TakenBackends<'_> {
        let slots = std::mem::take(
            &mut *self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        TakenBackends { from: self, slots }
    }
}

/// The backends a call took ([`SharedBackends::take`]), put back on drop
/// into the slots left empty.
struct TakenBackends<'a> {
    from: &'a SharedBackends,
    slots: [Option<V2Backends>; 2],
}

impl Drop for TakenBackends<'_> {
    fn drop(&mut self) {
        let mut shared = self
            .from
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (slot, taken) in shared.iter_mut().zip(&mut self.slots) {
            if slot.is_none() {
                *slot = taken.take();
            }
        }
    }
}

/// The `reduction` backend of a carrier, built on first use. A free
/// function of the backend slots, so an evaluation can borrow the executor
/// alongside. `engine` is NinjaRS's binary64 reduction engine (the extended
/// carriers always reduce with its generic engine); TIRust's plans are built
/// from the `plan`'s (propagators, rank) histogram at the default target
/// accuracy (`V2Backends::tirust`; `V2Executor.prepare_reduction` sets a
/// call's target).
fn backend_of<'a>(
    slots: &'a mut [Option<V2Backends>; 2],
    carrier: Carriers,
    engine: &str,
    reduction: Reduction,
    plan: &LoopProgramV4,
) -> PyResult<&'a mut V2Backends> {
    if matches!(carrier, Carriers::Exact | Carriers::Prime) {
        return Err(error("the exact carrier dresses numerators only"));
    }
    let slot = &mut slots[reduction as usize];
    if slot.is_none() {
        *slot = Some(match reduction {
            Reduction::NinjaRs => {
                let reducer = match carrier {
                    Carriers::Double => runtime::V2Reducer::new("double", None, engine, true),
                    Carriers::DoubleDouble => {
                        runtime::V2Reducer::new("double-double", None, "generic", true)
                    }
                    Carriers::Arbitrary(digits) => {
                        runtime::V2Reducer::new("arbitrary", Some(digits), "generic", true)
                    }
                    Carriers::Exact | Carriers::Prime => unreachable!("refused above"),
                }
                .map_err(error)?;
                V2Backends::NinjaRs(V2ReductionBackend::new(
                    reducer,
                    v2::master_selection("both")?,
                ))
            }
            Reduction::TiRust => V2Backends::tirust(
                runtime::plan_histogram(plan),
                carrier_bits(carrier)?,
                rusticol_loop_reduction::reduction_policy::DEFAULT_TARGET,
            )
            .map_err(error)?,
        });
    }
    Ok(slot.as_mut().expect("backend"))
}

/// The bits of a numeric carrier (0 for the exact ones).
fn carrier_bits(carrier: Carriers) -> PyResult<u32> {
    Ok(match carrier {
        Carriers::Double => 53,
        Carriers::DoubleDouble => 106,
        Carriers::Arbitrary(digits) => {
            Float::decimal_digits_to_bits(f64::from(digits)).map_err(error)?
        }
        Carriers::Exact | Carriers::Prime => 0,
    })
}

impl V2Executor {
    fn bits(&self) -> PyResult<u32> {
        carrier_bits(self.carrier)
    }
}

/// Add a streamed part's report to the batch's: seconds and counts add up,
/// the peak reals per lane are the largest.
fn merge_report(total: &mut Option<Report>, part: Report) {
    let Some(total) = total else {
        *total = Some(part);
        return;
    };
    for (stage, seconds) in part.seconds {
        *total.seconds.entry(stage).or_default() += seconds;
    }
    for (name, count) in part.counts {
        *total.counts.entry(name).or_default() += count;
    }
    for (name, reals) in part.reals_per_lane {
        let entry = total.reals_per_lane.entry(name).or_default();
        *entry = (*entry).max(reals);
    }
}

/// The kept rows of an amplitude-mode row selection (`evaluate_with`):
/// what its export carries (lit-dress (H)). The executor's amplitude slots
/// are `order * columns + column` with column `row * size + t` (the layout
/// `induced.read_native` and the SDK read), the counterterm kets
/// `row * components + j`.
struct Kept {
    rows: Vec<usize>,
    plan_rows: usize,
    columns: usize,
}

impl Kept {
    fn new(rows: &[bool], plan: &rusticol_core::loop_v2::plan::LoopProgramV4) -> PyResult<Self> {
        if rows.len() != plan.rows || plan.rows == 0 || !plan.columns.is_multiple_of(plan.rows) {
            return Err(error(
                "an amplitude-mode row mask needs one flag per plan row and the \
                 plan's columns row by row",
            ));
        }
        Ok(Self {
            rows: (0..plan.rows).filter(|&row| rows[row]).collect(),
            plan_rows: plan.rows,
            columns: plan.columns,
        })
    }

    /// The kept rows' values of `values` (`plan_rows` equal rows of them).
    fn rows_of<V: Clone>(&self, values: &[V]) -> Vec<V> {
        let width = values.len() / self.plan_rows;
        self.rows
            .iter()
            .flat_map(|&row| values[row * width..][..width].iter().cloned())
            .collect()
    }

    /// The kept rows' slots of `values` (per loop order `columns` slots,
    /// in turn).
    fn slots<V: Clone>(&self, values: &mut Vec<V>) {
        if values.is_empty() {
            return;
        }
        let orders = values.len() / self.columns;
        *values = (0..orders)
            .flat_map(|order| self.rows_of(&values[order * self.columns..][..self.columns]))
            .collect();
    }

    /// Restrict a point's amplitude slots, their re-test, budget and term
    /// scale to the kept rows.
    fn restrict<T: Clone>(&self, result: &mut PointResult<T>) {
        self.slots(&mut result.amplitudes);
        if let Some(check) = &mut result.amplitude_check {
            self.slots(check);
        }
        if let Some(budget) = &mut result.amplitude_budget {
            self.slots(budget);
        }
        self.slots(&mut result.amplitude_scale);
    }
}

/// Per point whether every Born component vanishes exactly (`born`: per
/// point its rows' components), when some point's do (None otherwise).
fn vanishing_born<T: V2Carrier>(born: &[Vec<Complex<T>>]) -> Option<Vec<bool>> {
    let flags: Vec<bool> = born
        .iter()
        .map(|point| point.iter().all(|z| z.re.is_zero() && z.im.is_zero()))
        .collect();
    flags.iter().any(|&vanishes| vanishes).then_some(flags)
}

/// The points `points` of `batch` (its shared inputs cloned).
fn batch_points<T: Clone>(batch: &V2Batch<T>, points: &[usize]) -> V2Batch<T> {
    let pick = |values: &[Vec<Complex<T>>]| -> Vec<Vec<Complex<T>>> {
        points.iter().map(|&p| values[p].clone()).collect()
    };
    V2Batch {
        momenta: points.iter().map(|&p| batch.momenta[p].clone()).collect(),
        scales: points.iter().map(|&p| batch.scales[p].clone()).collect(),
        masses: batch.masses.clone(),
        masses_imaginary: batch.masses_imaginary.clone(),
        leg_masses: batch.leg_masses.clone(),
        constants: batch.constants.clone(),
        block_rows: pick(&batch.block_rows),
        born: pick(&batch.born),
    }
}

/// Evaluate a batch. With native trees it streams in parts of whole lane
/// chunks (`Bounds`; `Trees::part_points`): each part's tree fill, then its
/// dressing and reduction, so the batch's tree states, block rows and Born
/// components never live at once. The executor dresses lane chunks of the
/// same points in the same order, every lane alone, so each point's values
/// are bitwise those of the batch at once.
#[allow(clippy::too_many_arguments)]
fn evaluate_with<T: Exchanged + Real + TypedBatch + TreeCarrier + Send + Sync>(
    py: Python<'_>,
    executor: &Executor,
    trees: Option<&mut Trees>,
    backend: &mut V2Backends,
    inputs: &Bound<'_, PyDict>,
    zero: T,
    bits: u32,
    options: V2Options,
    bounds: Bounds,
    selection: &Selection,
    dipoles: Option<&Correlator>,
) -> PyResult<Evaluation>
where
    Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
    TreeRuntime<T>: Send,
{
    let batch = batch(inputs, &zero)?;
    if !inputs.contains("parameters")? {
        if dipoles.is_some() {
            return Err(error(
                "dipole correlations need the executor's tree program (native inputs)",
            ));
        }
        if !selection.is_empty() {
            return Err(error(
                "selection masks need the executor's tree program (native inputs)",
            ));
        }
        return py.detach(|| {
            let (results, report) = executor
                .evaluate(&batch, &zero, backend, options)
                .map_err(error)?;
            Ok(export_evaluation(
                results, report, bits, None, None, None, None,
            ))
        });
    }
    let trees = trees.ok_or_else(|| error("the executor has no tree program"))?;
    // A Born-interfered helicity selection keeps its structurally live rows
    // only (`TreeProgram::structurally_live_born_rows`: every other row's
    // Born amplitude vanishes at every point), so its liveness dresses
    // nothing for them; the values are unchanged.
    let born_interfered = !executor.plan().amplitude && !executor.plan().dressed;
    let intersected = match (&selection.rows, born_interfered) {
        (Some(rows), true) => trees.structural_born().and_then(|live| {
            let kept: Vec<bool> = rows.iter().zip(live).map(|(a, b)| *a && *b).collect();
            (kept != *rows).then(|| Selection {
                rows: Some(kept),
                ..selection.clone()
            })
        }),
        _ => None,
    };
    let selection = intersected.as_ref().unwrap_or(selection);
    // The counterterm pole outputs are formed unless finite-only (the
    // split modes read the same per-power outputs).
    let poles = !matches!(
        options.poles,
        rusticol_core::loop_execution::v2::Poles::None
    );
    let started_prepare = std::time::Instant::now();
    let mut filling = trees.prepare(executor, inputs, &batch.scales, &zero)?;
    // Amplitude mode: the kept rows restrict the dressing and the tree fill
    // (`live_rows`: the kept rows' trees and counterterm kets); its trees
    // have no observable columns whose sources read them per point.
    if !executor.plan().amplitude {
        filling.sources = selection.sources(filling.sources.take(), batch.momenta.len());
    }
    let mut tree_seconds = started_prepare.elapsed().as_secs_f64();
    // The kept rows' liveness (DESIGN §8.5): the dressed families pruned to
    // the rows they reach and the tree program to what those read (schedule
    // B only: `V2Executor::live_rows` forms none for schedules M and F).
    let started = std::time::Instant::now();
    let (live, tree_rows, liveness, parity) = match &selection.rows {
        Some(rows) => py
            .detach(|| {
                let families = selection.families.as_deref();
                let live = executor.live_rows(rows, families, options.schedule)?;
                let plan_seconds = started.elapsed().as_secs_f64();
                let tree_rows = live
                    .as_deref()
                    .and_then(|live| trees.program.live_rows_cached(executor.plan(), live));
                let seconds = live.as_ref().map(|_| {
                    let total = started.elapsed().as_secs_f64();
                    (total, total - plan_seconds)
                });
                Ok::<_, rusticol_core::RusticolError>((live, tree_rows, seconds, None))
            })
            .map_err(error)?,
        None => {
            let inclusive_no_sources = selection.is_empty()
                && filling.sources.is_none()
                && filling.loop_sources.is_none()
                && dipoles.is_none()
                && !executor.plan().amplitude
                && !executor.plan().dressed
                && !trees.program.has_columns();
            // Certify or look up the parity verdict BEFORE building structural
            // liveness so `executor.live` never thrashes between structural and
            // parity-halved pruned families, and so the verdict depends solely
            // on `(plan, trees, filling.values)` (never on batch momenta/scales);
            // the policy is the native runtime's (`parity::select_parity`).
            let mut chosen: Option<(
                Option<Arc<rusticol_core::loop_v2::plan::LiveRows>>,
                Option<Arc<rusticol_core::loop_v2::trees::TreeRows>>,
                Option<(f64, f64)>,
                Option<rusticol_core::loop_v2::parity::ParityExecution>,
            )> = None;
            if inclusive_no_sources
                && let Some(bound_f64) =
                    (&filling.bound as &dyn Any).downcast_ref::<BoundParameters<f64>>()
            {
                let selection = py
                    .detach(|| {
                        rusticol_core::loop_v2::parity::select_parity(
                            executor,
                            &trees.program,
                            &trees.parity_cache,
                            &filling.values,
                            bound_f64,
                            options.schedule,
                        )
                    })
                    .map_err(error)?;
                if let Some(selection) = selection {
                    chosen = Some((
                        Some(selection.live),
                        Some(selection.tree_rows),
                        None,
                        Some(selection.execution),
                    ));
                }
            }
            // An amplitude-mode call dressing every row: `DressHalving`
            // where the binding's dressed-row partner certificate holds (the
            // representative rows dressed, their partners reconstructed
            // after the dressing; the tree fill and the counterterm kets
            // keep every row). Binary64 only, the native runtime's policy.
            if chosen.is_none()
                && bounds.dress_halving
                && executor.plan().amplitude
                && selection.is_empty()
                && filling.sources.is_none()
                && filling.loop_sources.is_none()
                && dipoles.is_none()
                && let Some(bound_f64) =
                    (&filling.bound as &dyn Any).downcast_ref::<BoundParameters<f64>>()
            {
                let live = py
                    .detach(|| {
                        rusticol_core::loop_v2::parity::select_induced(
                            executor,
                            &trees.program,
                            &trees.parity_cache,
                            &filling.values,
                            bound_f64,
                            options.schedule,
                        )
                    })
                    .map_err(error)?;
                if live.is_some() {
                    chosen = Some((live, None, None, None));
                }
            }
            if let Some(hit) = chosen {
                hit
            } else if selection.families.is_none()
                && filling.loop_sources.is_none()
                && !executor.plan().amplitude
                && !executor.plan().dressed
                && !trees.program.has_columns()
            {
                if let Some(structural_born) = trees.program.structurally_live_born_rows() {
                    py.detach(|| {
                        let live = executor.live_rows_structural(
                            &structural_born,
                            None,
                            options.schedule,
                        )?;
                        let tree_rows = live.as_deref().and_then(|live| {
                            trees
                                .structural_trees
                                .get_or_init(|| {
                                    trees
                                        .program
                                        .live_rows_structural(executor.plan(), live)
                                        .map(Arc::new)
                                })
                                .clone()
                        });
                        Ok::<_, rusticol_core::RusticolError>((live, tree_rows, None, None))
                    })
                    .map_err(error)?
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            }
        }
    };
    filling.rows = tree_rows;
    let tree_counts = trees.program.row_counts(filling.rows.as_deref());
    // An amplitude-mode row selection exports its kept rows only (their
    // amplitude slots and counterterm kets; lit-dress (H)).
    let kept = match (&selection.rows, executor.plan().amplitude) {
        (Some(rows), true) => Some(Kept::new(rows, executor.plan())?),
        _ => None,
    };
    // The report's "trees" stage: the whole native input fill, then its
    // parts (`TreeInputs::seconds`).
    let mut tree_parts: Vec<(&'static str, f64)> = Vec::new();
    let points = batch.momenta.len();
    let lanes = executor.lanes().max(1);
    let part = match bounds.part_points {
        _ if !filling.cuts() => points,
        Some(part) => part.max(1).div_ceil(lanes) * lanes,
        None => trees.part_points::<T>(points, lanes),
    };
    let export = |points: Vec<Vec<T>>| -> Vec<Values> {
        points
            .iter()
            .map(|values| real_values(values, &zero, bits))
            .collect()
    };
    let extend = |total: &mut Option<Vec<Values>>, part: Option<Vec<Values>>| {
        if let Some(part) = part {
            total.get_or_insert_with(Vec::new).extend(part);
        }
    };
    let (mut born, mut loop_born, mut counterterms) = (None, None, None);
    let mut kets: Option<Vec<V2Values>> = None;
    let mut columns: Option<Vec<Vec<Values>>> = None;
    let mut correlations: Option<Vec<Values>> = None;
    let mut results = Vec::with_capacity(points);
    let mut report = None;
    for first in (0..points.max(1)).step_by(part.max(1)) {
        let range = first..(first + part).min(points);
        let mut sub = V2Batch {
            momenta: batch.momenta[range.clone()].to_vec(),
            scales: batch.scales[range.clone()].to_vec(),
            masses: Vec::new(),
            masses_imaginary: Vec::new(),
            leg_masses: Vec::new(),
            constants: Vec::new(),
            block_rows: Vec::new(),
            born: Vec::new(),
        };
        let started = std::time::Instant::now();
        let fill_points = bounds.fill_points;
        let mut native = py.detach(|| {
            trees.fill_part(
                executor,
                &filling,
                range,
                &mut sub,
                poles,
                fill_points,
                &zero,
            )
        })?;
        // Double each output that ran on a parity half, once
        // (`ParityExecution`; reconstructed Born rows are whole amplitudes).
        if let Some(parity) = parity {
            parity.double(&mut native.born_squared, &mut native.counterterms);
        }
        tree_seconds += started.elapsed().as_secs_f64();
        for (stage, seconds) in &native.seconds {
            match tree_parts.iter_mut().find(|(name, _)| name == stage) {
                Some((_, total)) => *total += seconds,
                None => tree_parts.push((stage, *seconds)),
            }
        }
        extend(&mut born, native.born_squared.map(export));
        extend(&mut loop_born, native.loop_born.map(export));
        extend(&mut counterterms, native.counterterms.map(export));
        if let Some(points) = native.kets {
            kets.get_or_insert_with(Vec::new)
                .extend(points.iter().map(|values| {
                    V2Values::flat(match &kept {
                        Some(kept) => T::export(&kept.rows_of(values), bits),
                        None => T::export(values, bits),
                    })
                }));
        }
        if let Some(correlator) = dipoles {
            // The Born vectors' colour correlations (M-FINAL MF-8G-3), in
            // the report's "trees: dipoles" stage.
            let started = std::time::Instant::now();
            let values = executor
                .install(|| correlator.evaluate(&native.amplitudes, &zero))
                .map_err(error)?;
            extend(
                &mut correlations,
                Some(
                    values
                        .into_iter()
                        .map(|sandwiches| sandwiches.concat())
                        .collect(),
                )
                .map(export),
            );
            let seconds = started.elapsed().as_secs_f64();
            tree_seconds += seconds;
            match tree_parts
                .iter_mut()
                .find(|(name, _)| *name == "trees: dipoles")
            {
                Some((_, total)) => *total += seconds,
                None => tree_parts.push(("trees: dipoles", seconds)),
            }
        }
        if let Some(part) = native.columns {
            columns
                .get_or_insert_with(Vec::new)
                .extend(part.iter().map(|columns| {
                    columns
                        .iter()
                        .map(|values| T::export(values, bits))
                        .collect::<Vec<_>>()
                }));
        }
        selection.mask_born(&mut sub.born, &zero).map_err(error)?;
        let families = selection.families.as_deref();
        // A Born-interfered helicity selection whose kept Born components
        // all vanish exactly at a point (a helicity whose Born amplitude is
        // zero there) has a vanishing virtual and counterterm interference
        // there (both read M0^*): such points dress no family (their lanes
        // are absent, their values exact zeros) and the others are dressed
        // as a batch of their own (every lane alone: bitwise their values in
        // the whole batch). An inclusive call never takes this path.
        let vanishing = match (&selection.rows, born_interfered) {
            (Some(_), true) => vanishing_born(&sub.born),
            _ => None,
        };
        let (part_results, part_report) = py
            .detach(|| match &vanishing {
                None => executor.evaluate_families(
                    &sub,
                    &zero,
                    backend,
                    options,
                    families,
                    live.as_deref(),
                ),
                Some(flags) => {
                    let (zeros, kept): (Vec<usize>, Vec<usize>) =
                        (0..flags.len()).partition(|&point| flags[point]);
                    let none = vec![false; executor.plan().families.len()];
                    let (zero_results, mut total) = executor.evaluate_families(
                        &batch_points(&sub, &zeros),
                        &zero,
                        backend,
                        options,
                        Some(&none),
                        None,
                    )?;
                    total
                        .counts
                        .insert("vanishing Born points", zeros.len() as u64);
                    let mut kept_results = Vec::new();
                    if !kept.is_empty() {
                        let (found, part) = executor.evaluate_families(
                            &batch_points(&sub, &kept),
                            &zero,
                            backend,
                            options,
                            families,
                            live.as_deref(),
                        )?;
                        kept_results = found;
                        let mut merged = Some(total);
                        merge_report(&mut merged, part);
                        total = merged.expect("a merged report");
                    }
                    let mut zero_results = zero_results.into_iter();
                    let mut kept_results = kept_results.into_iter();
                    let ordered = flags
                        .iter()
                        .map(|&vanishes| {
                            if vanishes {
                                zero_results.next()
                            } else {
                                kept_results.next()
                            }
                            .expect("a result per point")
                        })
                        .collect();
                    Ok((ordered, total))
                }
            })
            .map_err(error)?;
        results.extend(part_results);
        merge_report(&mut report, part_report);
    }
    let mut report = report.expect("a batch has a part");
    report.seconds.insert("trees", tree_seconds);
    if let Some((seconds, trees)) = liveness {
        report.seconds.insert("row liveness", seconds);
        report.seconds.insert("row liveness: trees", trees);
    }
    report.seconds.extend(tree_parts);
    // The tree fill's work: the Born rows whose closures (Born and
    // counterterm kets) run and the interactions of both programs.
    report
        .counts
        .insert("tree closure rows", tree_counts.0 as u64);
    report
        .counts
        .insert("tree interactions", tree_counts.1 as u64);
    // Certified Born partner reconstruction: the Born closure rows that ran
    // and those reconstructed from them (the count above keeps its meaning).
    if let Some(rows) = filling
        .rows
        .as_deref()
        .filter(|rows| rows.reconstructs_born())
    {
        let (executed, reconstructed) = rows.closure_work();
        report
            .counts
            .insert("tree born closure rows executed", executed as u64);
        report
            .counts
            .insert("tree born closure rows reconstructed", reconstructed as u64);
    }
    if let Some(kept) = &kept {
        for result in &mut results {
            kept.restrict(result);
        }
    }
    let mut evaluation = py.detach(|| {
        export_evaluation(
            results,
            report,
            bits,
            born,
            loop_born,
            counterterms,
            columns,
        )
    });
    evaluation.dipoles = correlations;
    evaluation.counterterm_kets = kets;
    evaluation.amplitude_rows = kept.map(|kept| kept.rows);
    Ok(evaluation)
}

#[allow(clippy::too_many_arguments)]
fn seed_values_with<T: Exchanged + Real + TreeCarrier + Send + Sync>(
    py: Python<'_>,
    executor: &Executor,
    trees: Option<&mut Trees>,
    inputs: &Bound<'_, PyDict>,
    zero: T,
    bits: u32,
    contraction: Contraction,
) -> PyResult<Vec<Vec<Values>>>
where
    Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
    TreeRuntime<T>: Send,
{
    let mut batch = batch(inputs, &zero)?;
    if inputs.contains("parameters")? {
        let trees = trees.ok_or_else(|| error("the executor has no tree program"))?;
        trees.fill(executor, inputs, &mut batch, false, &zero)?;
    }
    let values = py
        .detach(|| executor.seed_values(&batch, &zero, contraction))
        .map_err(error)?;
    Ok(values
        .iter()
        .map(|keys| keys.iter().map(|key| T::export(key, bits)).collect())
        .collect())
}

/// Native tree inputs of a batch: (block rows, plan Born components, every
/// Born component, |A0|² or None, counterterm outputs or None) per point.
type ExportedTreeInputs = (
    Vec<Values>,
    Vec<Values>,
    Vec<Values>,
    Option<Vec<Values>>,
    Option<Vec<Values>>,
);

fn tree_inputs_with<T: Exchanged + Real + TreeCarrier + Send + Sync>(
    executor: &Executor,
    trees: &mut Trees,
    inputs: &Bound<'_, PyDict>,
    zero: T,
    bits: u32,
) -> PyResult<ExportedTreeInputs>
where
    Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
    TreeRuntime<T>: Send,
{
    let mut batch = batch(inputs, &zero)?;
    let out = trees.fill(executor, inputs, &mut batch, true, &zero)?;
    let export = |points: &[Vec<Complex<T>>]| -> Vec<Values> {
        points
            .iter()
            .map(|values| T::export(values, bits))
            .collect()
    };
    let reals = |points: Vec<Vec<T>>| -> Vec<Values> {
        points
            .iter()
            .map(|values| real_values(values, &zero, bits))
            .collect()
    };
    Ok((
        export(&batch.block_rows),
        export(&batch.born),
        export(&out.amplitudes),
        out.born_squared.map(reals),
        out.counterterms.map(reals),
    ))
}

/// The observable columns' native interferences of a batch, per point and
/// column (`evaluate`'s `columns`, with poles), or None without columns.
type ExportedColumns = Option<Vec<Vec<Values>>>;

fn tree_columns_with<T: Exchanged + Real + TreeCarrier + Send + Sync>(
    executor: &Executor,
    trees: &mut Trees,
    inputs: &Bound<'_, PyDict>,
    zero: T,
    bits: u32,
    selection: &Selection,
) -> PyResult<ExportedColumns>
where
    Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
    TreeRuntime<T>: Send,
{
    let mut batch = batch(inputs, &zero)?;
    let points = batch.momenta.len();
    let mut filling = trees.prepare(executor, inputs, &batch.scales, &zero)?;
    filling.sources = selection.sources(filling.sources.take(), points);
    let out = trees.fill_part(executor, &filling, 0..points, &mut batch, true, None, &zero)?;
    Ok(out.columns.map(|points| {
        points
            .iter()
            .map(|columns| {
                columns
                    .iter()
                    .map(|values| T::export(values, bits))
                    .collect()
            })
            .collect()
    }))
}

/// Per plan mass and per leg, the bound squared masses (exact fractions),
/// and the imaginary parts of the plan's (empty: every plan mass real).
type BoundMasses = (Vec<String>, Vec<Option<String>>, Vec<String>);

fn bound_masses_with<T: Exchanged + Real + TreeCarrier>(
    trees: &Trees,
    inputs: &Bound<'_, PyDict>,
    scales: &[Rational],
    zero: &T,
) -> PyResult<BoundMasses>
where
    Complex<T>: Real + symbolica::evaluate::EvaluationDomain,
    TreeRuntime<T>: Send,
{
    let mut guard = trees
        .runtime
        .lock()
        .map_err(|_| error("a poisoned tree runtime"))?;
    let values = Trees::values(inputs)?;
    // The masses alone: no branch guard of the counterterms decides them
    // (`TreeProgram::bind_masses`; the evaluation checks the guards).
    if !guard
        .as_ref()
        .is_some_and(|runtime| runtime.is::<TreeRuntime<T>>())
    {
        *guard = Some(Box::new(trees.program.runtime(zero).map_err(error)?));
    }
    let runtime = guard
        .as_mut()
        .and_then(|runtime| runtime.downcast_mut::<TreeRuntime<T>>())
        .expect("a runtime of this carrier");
    let bound = trees
        .program
        .bind_masses(runtime, &values, scales, zero)
        .map_err(error)?;
    Ok((
        bound.masses.iter().map(ToString::to_string).collect(),
        bound
            .leg_masses
            .iter()
            .map(|mass| mass.as_ref().map(ToString::to_string))
            .collect(),
        bound
            .masses_imaginary
            .iter()
            .map(ToString::to_string)
            .collect(),
    ))
}

fn numerators_with<T: Exchanged>(
    py: Python<'_>,
    executor: &Executor,
    inputs: &Bound<'_, PyDict>,
    zero: T,
    bits: u32,
    schedule: Schedule,
) -> PyResult<ExportedNumerators> {
    let batch = batch(inputs, &zero)?;
    let numerators = py
        .detach(|| executor.numerators(&batch, &zero, schedule))
        .map_err(error)?;
    Ok(export_numerators(numerators, bits))
}

/// A program handed to the executor: its JSON text, its bytes (a binary tree
/// program or a binary plan member), or a stored member `(logical member,
/// zlib payload)` (`loops/v2/artifact.py` `StoredMember.native`: the
/// compressed member a loaded process holds in memory) that the executor
/// inflates itself, so a loaded process's Python view holds neither its plan
/// nor its tree program inflated (M-FINAL MF-8G-2 item 2). Text and bytes are
/// borrowed, not copied.
fn program_bytes<'a>(source: &'a Bound<'_, PyAny>) -> PyResult<std::borrow::Cow<'a, [u8]>> {
    use std::borrow::Cow;
    if let Ok(text) = source.cast::<pyo3::types::PyString>() {
        return Ok(Cow::Borrowed(text.to_str()?.as_bytes()));
    }
    if let Ok(bytes) = source.cast::<pyo3::types::PyBytes>() {
        return Ok(Cow::Borrowed(bytes.as_bytes()));
    }
    let (member, payload): (String, Bound<'_, pyo3::types::PyBytes>) =
        source.extract().map_err(|_| {
            error("a program is its JSON text, its bytes or a stored (member, zlib payload)")
        })?;
    let payload = payload.as_bytes();
    let out = source
        .py()
        .detach(|| rusticol_core::loop_artifact::inflate_loop_v2_member(&member, payload))
        .map_err(error)?;
    Ok(Cow::Owned(out))
}

/// The structurally live Born rows of a tree program (`program_bytes`: its
/// JSON, binary container or stored member), read from its Born part
/// without loading it (`trees::structurally_live_born_rows_of`; None: every
/// row may have a Born amplitude).
#[pyfunction]
fn structural_born_rows(py: Python<'_>, program: Bound<'_, PyAny>) -> PyResult<Option<Vec<bool>>> {
    let _unlock = pyamplicol::unlock();
    let bytes = program_bytes(&program)?;
    py.detach(|| rusticol_core::loop_v2::trees::structurally_live_born_rows_of(&bytes))
        .map_err(error)
}

/// Section `section` of a stored binary tree program `(member, zlib
/// payload)`, inflating no further than it (None: absent): the head a loaded
/// process's Python view reads (`artifact.StoredMember.section`).
#[pyfunction]
fn stored_tree_program_section<'py>(
    py: Python<'py>,
    member: &str,
    payload: &[u8],
    section: &str,
) -> PyResult<Option<Bound<'py, pyo3::types::PyBytes>>> {
    let _unlock = pyamplicol::unlock();
    let found = py
        .detach(|| rusticol_core::loop_artifact::inflate_loop_v2_section(member, payload, section))
        .map_err(error)?;
    Ok(found.map(|bytes| pyo3::types::PyBytes::new(py, &bytes)))
}

#[pymethods]
impl V2Executor {
    /// `plan` is the plan v4: its binary member (bytes, M-FINAL MF-8G-1 item
    /// 5), its JSON (text), a stored member of either (`program_bytes`) or
    /// the program an artifact's admission loaded (`V2AdmittedPlan`, with
    /// `forms="rule"` and no `overlay`: shared, not loaded again).
    /// `trees` is a tree program (`loops/v2/native_trees.py`): its JSON, its
    /// binary container or a stored member (`program_bytes`),
    /// the saved exact evaluator of each kernel and of the parameter program
    /// (last), and their binary64 SymJIT plane applications in the same order
    /// (or None: binary64 then runs the exact states).
    /// `columns` (JSON, `loops/v2/native_observables`) adds observable
    /// columns to the tree program and `plan_components` replaces its plan
    /// Born components (an observable column set's plan).
    #[new]
    #[pyo3(signature = (plan, arithmetic="double", precision=None, *, lanes=16, threads=None, forms="rule", engine="fast", trees=None, columns=None, plan_components=None, fourier=None, overlay=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: Bound<'_, PyAny>,
        arithmetic: &str,
        precision: Option<u32>,
        lanes: usize,
        threads: Option<usize>,
        forms: &str,
        engine: &str,
        trees: Option<(Bound<'_, PyAny>, Vec<Vec<u8>>, Option<Vec<Vec<u8>>>)>,
        columns: Option<String>,
        plan_components: Option<Vec<Option<usize>>>,
        fourier: Option<String>,
        overlay: Option<String>,
    ) -> PyResult<Self> {
        let _unlock = pyamplicol::unlock();
        if !matches!(engine, "fast" | "generic") {
            return Err(error("engine must be fast or generic"));
        }
        let policy = match forms {
            "rule" => FormPolicy::Rule,
            "fused" => FormPolicy::Fused,
            "split" => FormPolicy::Split,
            _ => return Err(error("forms must be rule, fused or split")),
        };
        let carrier = match (arithmetic, precision) {
            ("double", None) => Carriers::Double,
            ("double-double", None) => Carriers::DoubleDouble,
            ("arbitrary", Some(digits)) if digits > 0 => Carriers::Arbitrary(digits),
            ("exact", None) => Carriers::Exact,
            ("prime", None) => Carriers::Prime,
            _ => {
                return Err(error(
                    "arithmetic must be double, double-double, exact, prime, or arbitrary with digits",
                ));
            }
        };
        // The stored plan: its binary member as bytes (M-FINAL MF-8G-1 item
        // 5), a plan JSON as text, or a stored member of either
        // (`program_bytes`); `load_with` reads either form. With `overlay`
        // (a column set's seed records, `native_observables.with_overlay`)
        // the plan with them, without forming the merged plan JSON.
        // An admitted plan (`V2AdmittedPlan`) is the program itself, loaded
        // with the default kernel forms and no overlay.
        let plan = if let Ok(admitted) = plan.cast::<V2AdmittedPlan>() {
            if policy != FormPolicy::Rule || overlay.is_some() {
                return Err(error(
                    "an admitted plan is loaded with the rule kernel forms and no \
                     overlay; pass the stored plan for other forms or an overlay",
                ));
            }
            admitted.get().program.clone()
        } else {
            let data = program_bytes(&plan)?;
            // Within the executor's thread bound, the threads started as the
            // load's work uses them (`loop_artifact::on_load_threads`).
            Arc::new(
                rusticol_core::loop_artifact::on_load_threads(threads, || match &overlay {
                    Some(overlay) => {
                        LoopProgramV4::load_overlaid(&data, overlay.as_bytes(), policy)
                    }
                    None => LoopProgramV4::load_with(&data, policy),
                })
                .map_err(error)?,
            )
        };
        // The program's JSON text, a binary tree program (`loop_v2::trees::
        // binary`, M-FINAL MF-8G-1) or a stored member (`program_bytes`).
        let trees = trees
            .as_ref()
            .map(|(source, kernels, planes)| {
                Ok::<_, PyErr>((program_bytes(source)?, kernels, planes.as_ref()))
            })
            .transpose()?;
        let trees = trees
            .map(|(json, kernels, planes)| {
                let mut program = TreeProgram::load_with_components(
                    &json,
                    kernels,
                    planes.map(Vec::as_slice),
                    &plan,
                    plan_components.clone(),
                )?;
                if let Some(columns) = &columns {
                    program.set_columns(columns.as_bytes())?;
                }
                Ok::<_, rusticol_core::RusticolError>(Trees {
                    program: Arc::new(program),
                    runtime: Arc::new(Mutex::new(None)),
                    structural_trees: Arc::new(std::sync::OnceLock::new()),
                    structural_born: Arc::new(std::sync::OnceLock::new()),
                    parity_cache: Arc::new(rusticol_core::loop_v2::parity::ParityCache::default()),
                })
            })
            .transpose()
            .map_err(error)?;
        if trees.is_none() && (columns.is_some() || plan_components.is_some()) {
            return Err(error("observable columns need a tree program"));
        }
        let mut executor = Executor::new(plan, lanes, threads).map_err(error)?;
        if let Some(record) = fourier {
            // The seed FFT needs square roots: the exact carrier contracts
            // directly (`loop_v2::fourier`).
            if matches!(carrier, Carriers::Exact | Carriers::Prime) {
                return Err(error("the exact carrier contracts seeds directly"));
            }
            executor = executor.with_fourier(record.as_bytes()).map_err(error)?;
        }
        let tir_only =
            rusticol_core::loop_v2::bounds::tir_only(runtime::plan_histogram(executor.plan()));
        Ok(Self {
            executor,
            carrier,
            engine: engine.to_owned(),
            backends: SharedBackends::default(),
            trees,
            tir_only,
            #[cfg(feature = "tir")]
            tir_options: None,
        })
    }

    /// An executor of `arithmetic` (and `precision`, as for the
    /// constructor) on this one's loaded plan, tree program (with `trees`)
    /// and certified seed FFT (with `fourier`), shared instead of decoded
    /// again: the auxiliary carriers and lane counts of one process (double-
    /// double and arbitrary precision, the rescue levels) cost their own
    /// runtimes only. An executor of the same carrier also shares the tree
    /// runtime; the kernel forms are this one's.
    #[pyo3(signature = (arithmetic="double", precision=None, *, lanes=16, threads=None, engine="fast", trees=true, fourier=true))]
    #[allow(clippy::too_many_arguments)]
    fn derive(
        &self,
        arithmetic: &str,
        precision: Option<u32>,
        lanes: usize,
        threads: Option<usize>,
        engine: &str,
        trees: bool,
        fourier: bool,
    ) -> PyResult<Self> {
        let _unlock = pyamplicol::unlock();
        if !matches!(engine, "fast" | "generic") {
            return Err(error("engine must be fast or generic"));
        }
        let carrier = match (arithmetic, precision) {
            ("double", None) => Carriers::Double,
            ("double-double", None) => Carriers::DoubleDouble,
            ("arbitrary", Some(digits)) if digits > 0 => Carriers::Arbitrary(digits),
            ("exact", None) => Carriers::Exact,
            ("prime", None) => Carriers::Prime,
            _ => {
                return Err(error(
                    "arithmetic must be double, double-double, exact, prime, or arbitrary with digits",
                ));
            }
        };
        if trees && self.trees.is_none() {
            return Err(error("the executor has no tree program to share"));
        }
        if fourier && self.executor.fourier().is_none() {
            return Err(error("the executor has no seed Fourier record to share"));
        }
        if fourier && matches!(carrier, Carriers::Exact | Carriers::Prime) {
            return Err(error("the exact carrier contracts seeds directly"));
        }
        let same = std::mem::discriminant(&carrier) == std::mem::discriminant(&self.carrier)
            && match (carrier, self.carrier) {
                (Carriers::Arbitrary(a), Carriers::Arbitrary(b)) => a == b,
                _ => true,
            };
        let trees = match &self.trees {
            Some(shared) if trees => Some(Trees {
                program: shared.program.clone(),
                runtime: if same {
                    shared.runtime.clone()
                } else {
                    Arc::new(Mutex::new(None))
                },
                structural_trees: shared.structural_trees.clone(),
                structural_born: shared.structural_born.clone(),
                parity_cache: shared.parity_cache.clone(),
            }),
            _ => None,
        };
        // The same carrier and binary64 engine share the reduction backends
        // (`SharedBackends`).
        let backends = if same && engine == self.engine {
            self.backends.clone()
        } else {
            SharedBackends::default()
        };
        Ok(Self {
            executor: self
                .executor
                .derive(lanes, threads, fourier)
                .map_err(error)?,
            carrier,
            engine: engine.to_owned(),
            backends,
            trees,
            tir_only: self.tir_only,
            #[cfg(feature = "tir")]
            tir_options: None,
        })
    }

    /// Build the `reduction` backend of this executor's carrier now (TIRust:
    /// its plans from the plan's (propagators, rank) histogram, so that no
    /// evaluation builds them; TIRust's typed refusal of a family is raised
    /// here: the artifact runtime calls it once per call and carrier on
    /// TIRust). Returns the (propagators, rank) plans TIRust built (empty
    /// for NinjaRS). `target` is the call's target accuracy (the relative
    /// accuracy of each point's result; None: `reduction_policy::
    /// DEFAULT_TARGET`; a `ValueError` unless finite and positive): TIRust's
    /// method-choice acceptance follows it (`v2_tir::acceptance_of`), and its
    /// backend is rebuilt when it changes; NinjaRS has no setting it drives.
    /// For validation, TIRust's keywords `method_choice`,
    /// `alternative_first`, `acceptance` and `acceptance_frame` (those of
    /// `V2TirReducer`; omitted,
    /// the backend's defaults) set its settings: its backend is rebuilt when
    /// they differ from its current ones. `profile` (a measurement:
    /// `v2_tir::TirOptions::profile`, TIRust's own stage profile in the
    /// report's "reduction: TIR ..." seconds) and `store`
    /// (`v2_tir::TirOptions::store`, TIRust's tensor store shared between the
    /// families of a point chunk; values unchanged; it makes every call run
    /// on one worker; None: on, bounded, exactly on a one-thread executor,
    /// `TirOptions::serial_store`) and `masters_census`
    /// (with `store`: `v2_tir::TirOptions::masters_census`, the bound of a
    /// canonical masters provider; values unchanged) likewise. NinjaRS
    /// refuses them. `unchecked` is the call's unchecked setting (both
    /// backends; None: off, `reduction_policy::DEFAULT_UNCHECKED`; m-lit
    /// lit-unchecked): set on the built backend like the target (TIRust's
    /// plans stay); `evaluate`'s `unchecked` sets it per call as well.
    /// `verified_last_resort` (validation; None: on,
    /// `v2_tir::TirOptions::verified_last_resort`): False makes the rows
    /// the method choice refuses fail closed again instead of the verified
    /// gate-0 last resort (a TIRust setting, NinjaRS refuses it).
    #[pyo3(signature = (reduction="tirust", *, target=None, method_choice=None, alternative_first=super::v2::Limit::default_limit(), acceptance=None, acceptance_frame=None, profile=None, store=None, masters_census=None, unchecked=None, verified_last_resort=None))]
    #[allow(clippy::too_many_arguments)] // Python keyword arguments
    fn prepare_reduction(
        &mut self,
        reduction: &str,
        target: Option<f64>,
        method_choice: Option<bool>,
        alternative_first: Option<super::v2::Limit>,
        acceptance: Option<f64>,
        acceptance_frame: Option<String>,
        profile: Option<bool>,
        store: Option<bool>,
        masters_census: Option<bool>,
        unchecked: Option<bool>,
        verified_last_resort: Option<bool>,
    ) -> PyResult<Vec<(usize, usize)>> {
        let _unlock = pyamplicol::unlock();
        let reduction = Reduction::parse(reduction).map_err(error)?;
        let unchecked =
            unchecked.unwrap_or(rusticol_loop_reduction::reduction_policy::DEFAULT_UNCHECKED);
        super::v2::reduction_target(target)?;
        if reduction != Reduction::TiRust
            && (super::v2::tir_settings_given(
                method_choice,
                &alternative_first,
                acceptance,
                &acceptance_frame,
            ) || profile.is_some()
                || store.is_some()
                || masters_census.is_some()
                || verified_last_resort.is_some())
        {
            return Err(error(
                "method_choice, alternative_first, acceptance, acceptance_frame, profile, store, \
                 masters_census and verified_last_resort are TIRust's settings",
            ));
        }
        let mut taken = self.backends.take();
        #[cfg(feature = "tir")]
        if reduction == Reduction::TiRust
            && !matches!(self.carrier, Carriers::Exact | Carriers::Prime)
        {
            let options = rusticol_loop_reduction::v2_tir::TirOptions {
                profile: profile.unwrap_or(false),
                store: store.unwrap_or(false),
                masters_census: masters_census.unwrap_or(false),
                unchecked,
                verified_last_resort: verified_last_resort.unwrap_or(
                    rusticol_loop_reduction::v2_tir::TirOptions::default().verified_last_resort,
                ),
                ..super::v2::tir_options_at(
                    target,
                    method_choice,
                    &alternative_first,
                    acceptance,
                    &acceptance_frame,
                )?
            };
            // No store setting: the bounded store on a one-thread executor.
            let options = match store {
                Some(_) => options,
                None => options.serial_store(self.executor.threads()),
            };
            ensure_tir_backend(
                &mut taken.slots,
                self.carrier,
                self.executor.plan(),
                options,
            )?;
            self.tir_options = Some(options);
        }
        #[cfg(not(feature = "tir"))]
        let _ = (
            method_choice,
            alternative_first,
            acceptance,
            acceptance_frame,
            profile,
            store,
            masters_census,
            verified_last_resort,
        );
        let backend = backend_of(
            &mut taken.slots,
            self.carrier,
            &self.engine,
            reduction,
            self.executor.plan(),
        )?;
        backend.set_unchecked(unchecked);
        Ok(backend.plans())
    }

    /// Build now most of what this executor's first evaluation in its carrier
    /// would build lazily, without evaluating a point of the process (the warm
    /// entry: `plan_export.NativeExecutor.prepare`): the carrier's tree
    /// runtime (its kernels' evaluators, or their plane applications in
    /// binary64), the families' walk data (and dependent columns), the
    /// `reduction` backend as an evaluation builds it
    /// (TIRust: its plans at the default target, unless
    /// `prepare_reduction` set another) and, through one synthetic lane per
    /// (propagators, rank) class its lanes reach (`runtime::warm_classes`), what
    /// its first reductions build (NinjaRS: each class's engine, whose
    /// generic engine builds its cut expansions on its first evaluation in
    /// double-double and arbitrary precision; TIRust: its workspaces), in
    /// the `unchecked` mode (None: off; `evaluate` sets the mode per call)
    /// with every master pole kept, as `evaluate` reduces by default
    /// (`runtime::warm_backend`). What it builds is shared with the
    /// executors derived with the same carrier and engine
    /// (`SharedBackends`, the tree runtime) and kept for their lifetime.
    /// The values of every later evaluation are unchanged. Left to the first
    /// call that needs it: NinjaRS's lower class of a lane whose top
    /// coefficients vanish at its point, and the binary64 fast engine's exact
    /// fallback engine (lanes at its absolute thresholds).
    #[pyo3(signature = (reduction="ninjars", *, unchecked=None))]
    fn warm(&mut self, py: Python<'_>, reduction: &str, unchecked: Option<bool>) -> PyResult<()> {
        let _unlock = pyamplicol::unlock();
        let reduction = Reduction::parse(reduction).map_err(error)?;
        if matches!(self.carrier, Carriers::Exact | Carriers::Prime) {
            return Err(error("the exact carrier dresses numerators only"));
        }
        let unchecked =
            unchecked.unwrap_or(rusticol_loop_reduction::reduction_policy::DEFAULT_UNCHECKED);
        let bits = self.bits()?;
        if let Some(trees) = &self.trees {
            match self.carrier {
                Carriers::Double => warm_trees(py, &self.executor, trees, &0.0)?,
                Carriers::DoubleDouble => {
                    warm_trees(py, &self.executor, trees, &DoubleFloat::from(0.0))?
                }
                Carriers::Arbitrary(_) => {
                    warm_trees(py, &self.executor, trees, &Float::with_val(bits, 0))?
                }
                Carriers::Exact | Carriers::Prime => unreachable!("refused above"),
            }
        }
        // The families' walk data and (dressed rows) dependent columns, which
        // the first walk and reduction of each family derive (carrier-free:
        // shared by every executor of the plan).
        {
            let executor = &self.executor;
            let plan = executor.plan();
            py.detach(|| {
                executor.install(|| {
                    for family in &plan.families {
                        family.walk.get_or_init(|| plan.walk_of(family));
                        if plan.dressed {
                            family.dependents.get_or_init(|| plan.dependents_of(family));
                        }
                    }
                })
            });
        }
        let classes: Vec<(usize, usize)> = runtime::warm_classes(self.executor.plan(), reduction)
            .into_iter()
            .collect();
        let mut taken = self.backends.take();
        #[cfg(feature = "tir")]
        if reduction == Reduction::TiRust {
            ensure_tir_backend(
                &mut taken.slots,
                self.carrier,
                self.executor.plan(),
                self.effective_tir_options(unchecked),
            )?;
        }
        let backend = backend_of(
            &mut taken.slots,
            self.carrier,
            &self.engine,
            reduction,
            self.executor.plan(),
        )?;
        backend
            .set_masters(v2::master_selection("both")?)
            .map_err(error)?;
        backend.set_unchecked(unchecked);
        let carrier = self.carrier;
        let executor = &self.executor;
        py.detach(|| {
            executor.install(|| match carrier {
                Carriers::Double => runtime::warm_backend(backend, &classes, &0.0),
                Carriers::DoubleDouble => {
                    runtime::warm_backend(backend, &classes, &DoubleFloat::from(0.0))
                }
                Carriers::Arbitrary(_) => {
                    runtime::warm_backend(backend, &classes, &Float::with_val(bits, 0))
                }
                Carriers::Exact | Carriers::Prime => unreachable!("refused above"),
            })
        })
        .map_err(error)
    }

    /// Whether the executor has a tree program (native inputs).
    #[getter]
    fn has_trees(&self) -> bool {
        self.trees.is_some()
    }

    /// The tree program's structurally live Born rows (one flag per Born
    /// row; None: every row may have a Born amplitude, or no tree
    /// program): the others' Born amplitudes vanish at every point.
    fn structural_born_rows(&self) -> Option<Vec<bool>> {
        let _unlock = pyamplicol::unlock();
        self.trees
            .as_ref()
            .and_then(|trees| trees.structural_born().map(<[bool]>::to_vec))
    }

    /// The executor's row-liveness cache (`V2Executor::live_rows`): (kept,
    /// their heap in bytes, formed since the executor was built).
    fn liveness_cache(&self) -> (usize, usize, usize) {
        let _unlock = pyamplicol::unlock();
        self.executor.liveness_cache()
    }

    /// Form and keep a helicity selection's row liveness (`rows`, and the
    /// dressed `families`; as `evaluate`'s masks) and the tree program's
    /// part it reads, without evaluating a point: the first selected call
    /// then finds them in the executor's cache (`V2Executor::live_rows`).
    /// A Born-interfered selection keeps its structurally live rows only,
    /// as `evaluate` does. Whether a liveness was formed (None for a
    /// selection keeping every row and family).
    #[pyo3(signature = (rows, families=None))]
    fn warm_selection(
        &mut self,
        py: Python<'_>,
        rows: Vec<bool>,
        families: Option<Vec<bool>>,
    ) -> PyResult<bool> {
        let _unlock = pyamplicol::unlock();
        let executor = &self.executor;
        let plan = executor.plan();
        let mut rows = rows;
        if let Some(trees) = &self.trees {
            if !plan.amplitude && !plan.dressed {
                if let Some(live) = trees.structural_born() {
                    for (row, live) in rows.iter_mut().zip(live) {
                        *row &= *live;
                    }
                }
            }
        }
        let trees = self.trees.as_ref();
        py.detach(|| {
            let live = executor.live_rows(&rows, families.as_deref(), Schedule::B)?;
            if let (Some(live), Some(trees)) = (live.as_deref(), trees) {
                trees.program.live_rows_cached(plan, live);
            }
            Ok::<_, rusticol_core::RusticolError>(live.is_some())
        })
        .map_err(error)
    }

    /// Refuse a binding (`parameters`: the exact external values in the tree
    /// program's order, as an evaluation's ``inputs["parameters"]``) at
    /// which a branch guard of the lowered counterterms that does not read
    /// the scale breaks (`TreeProgram::check_counterterm_binding`, refusal
    /// `counterterm-parameter-branch`): `CountertermBranchError` with the
    /// refusal's text; nothing without a tree program or guards.
    fn check_counterterm_binding(&self, parameters: Vec<String>) -> PyResult<()> {
        let _unlock = pyamplicol::unlock();
        let Some(trees) = &self.trees else {
            return Ok(());
        };
        let values = rationals(parameters)?;
        trees
            .program
            .check_counterterm_binding(&values)
            .map_err(|failure| {
                if rusticol_core::loop_v2::trees::is_counterterm_branch(&failure) {
                    CountertermBranchError::new_err(failure.to_string())
                } else {
                    error(failure)
                }
            })
    }

    /// Whether a branch guard of the lowered counterterms reads the
    /// renormalisation scale (decided per point: a batch of mixed scales
    /// then runs per scale, `runtime.virtual.isolate_scale_failures`).
    #[getter]
    fn counterterm_guards_read_scale(&self) -> bool {
        self.trees
            .as_ref()
            .is_some_and(|trees| trees.program.counterterm_guards_read_scale())
    }

    /// The number of legs of the plan's highest-point loop (its families'
    /// largest propagator count; the floor weight's default,
    /// `v2_stability::default_floor_weight`).
    #[getter]
    fn largest_loop(&self) -> usize {
        self.executor
            .plan()
            .families
            .iter()
            .map(|family| family.propagators())
            .max()
            .unwrap_or(0)
    }

    /// The native tree inputs of a batch (needs a tree program): per point
    /// `(block_rows, born, amplitudes, born_squared, counterterms)`, see
    /// `TreeInputs` (counterterms with poles).
    fn tree_inputs(&mut self, inputs: &Bound<'_, PyDict>) -> PyResult<ExportedTreeInputs> {
        let _unlock = pyamplicol::unlock();
        let bits = self.bits()?;
        let executor = &self.executor;
        let trees = self
            .trees
            .as_mut()
            .ok_or_else(|| error("the executor has no tree program"))?;
        match self.carrier {
            Carriers::Double => tree_inputs_with(executor, trees, inputs, 0.0, bits),
            Carriers::DoubleDouble => {
                tree_inputs_with(executor, trees, inputs, DoubleFloat::from(0.0), bits)
            }
            Carriers::Arbitrary(_) => {
                tree_inputs_with(executor, trees, inputs, Float::with_val(bits, 0), bits)
            }
            Carriers::Exact | Carriers::Prime => {
                Err(error("the exact carrier has no native trees"))
            }
        }
    }

    /// The observable columns' native interferences of a batch (needs a
    /// tree program; `inputs` as for `tree_inputs`): per point and column
    /// what `evaluate` returns in `columns` (with poles), without dressing
    /// or reducing the loops; None when the program has no columns. The
    /// split selections of a model with pole regulators read them at the IR
    /// regulator 0 (`native_observables.StoredColumns`). `rows` and `basis`
    /// are `evaluate`'s selection masks.
    #[pyo3(signature = (inputs, *, rows=None, basis=None))]
    fn tree_columns(
        &mut self,
        inputs: &Bound<'_, PyDict>,
        rows: Option<Vec<bool>>,
        basis: Option<Vec<bool>>,
    ) -> PyResult<ExportedColumns> {
        let _unlock = pyamplicol::unlock();
        let bits = self.bits()?;
        let executor = &self.executor;
        let trees = self
            .trees
            .as_mut()
            .ok_or_else(|| error("the executor has no tree program"))?;
        let selection = Selection {
            rows,
            basis,
            ..Selection::default()
        };
        let selection = &selection;
        match self.carrier {
            Carriers::Double => tree_columns_with(executor, trees, inputs, 0.0, bits, selection),
            Carriers::DoubleDouble => tree_columns_with(
                executor,
                trees,
                inputs,
                DoubleFloat::from(0.0),
                bits,
                selection,
            ),
            Carriers::Arbitrary(_) => tree_columns_with(
                executor,
                trees,
                inputs,
                Float::with_val(bits, 0),
                bits,
                selection,
            ),
            Carriers::Exact | Carriers::Prime => {
                Err(error("the exact carrier has no native trees"))
            }
        }
    }

    /// The squared masses a batch's external parameters bind natively
    /// (needs a tree program; `inputs` as for `tree_inputs`): per plan mass
    /// and per leg (the on-shell invariants, DESIGN §11.1), exact fractions,
    /// and the plan masses' imaginary parts (empty: every plan mass real).
    fn bound_masses(&self, inputs: &Bound<'_, PyDict>) -> PyResult<BoundMasses> {
        let _unlock = pyamplicol::unlock();
        let trees = self
            .trees
            .as_ref()
            .ok_or_else(|| error("the executor has no tree program"))?;
        let scales = rationals(item(inputs, "scales")?.extract()?)?;
        match self.carrier {
            Carriers::Double => bound_masses_with(trees, inputs, &scales, &0.0),
            Carriers::DoubleDouble => {
                bound_masses_with(trees, inputs, &scales, &DoubleFloat::from(0.0))
            }
            Carriers::Arbitrary(_) => {
                bound_masses_with(trees, inputs, &scales, &Float::with_val(self.bits()?, 0))
            }
            Carriers::Exact | Carriers::Prime => {
                Err(error("the exact carrier has no native trees"))
            }
        }
    }

    #[getter]
    fn lanes(&self) -> usize {
        self.executor.lanes()
    }

    /// The certified seed FFT (`fourier=`): `{"jobs", "pairs", "covered",
    /// "group_order"}`, or None when every seed is contracted directly.
    #[getter]
    fn fourier(&self) -> Option<BTreeMap<&'static str, usize>> {
        self.executor.fourier().map(|fourier| {
            BTreeMap::from([
                ("jobs", fourier.jobs()),
                ("pairs", fourier.pairs()),
                ("covered", fourier.covered()),
                ("group_order", fourier.group_order()),
            ])
        })
    }

    #[getter]
    fn families(&self) -> usize {
        self.executor.plan().families.len()
    }

    /// Schedule-B steps per kernel form: `{"fused": n, "split": m}`.
    #[getter]
    fn forms(&self) -> BTreeMap<&'static str, usize> {
        let steps = self
            .executor
            .plan()
            .families
            .iter()
            .flat_map(|family| &family.steps);
        let mut out = BTreeMap::from([("fused", 0), ("split", 0)]);
        for step in steps {
            *out.entry(if step.split.is_some() {
                "split"
            } else {
                "fused"
            })
            .or_default() += 1;
        }
        out
    }

    /// Whether the plan has schedule M, and the families it dresses.
    #[getter]
    fn merged_families(&self) -> Option<Vec<usize>> {
        self.executor
            .plan()
            .merged
            .as_ref()
            .map(|merged| merged.families.clone())
    }

    /// The seeds `U0` per point and seed key (`rows × columns` complex
    /// values in object order), contracted as `evaluate` with `contraction`
    /// contracts them: the oracle of the certified seed FFT (DESIGN.md §7.3:
    /// FFT = direct to the contraction's own rounding). `inputs` as for
    /// `evaluate` (with `parameters`, the native trees fill the Born rows).
    #[pyo3(signature = (inputs, *, contraction="auto"))]
    fn seed_values(
        &mut self,
        py: Python<'_>,
        inputs: &Bound<'_, PyDict>,
        contraction: &str,
    ) -> PyResult<Vec<Vec<Values>>> {
        let _unlock = pyamplicol::unlock();
        let contraction = match contraction {
            "auto" => Contraction::Auto,
            "direct" => Contraction::Direct,
            "fft" => Contraction::Fft,
            _ => return Err(error("contraction must be auto, direct or fft")),
        };
        let bits = self.bits()?;
        let executor = &self.executor;
        let trees = self.trees.as_mut();
        match self.carrier {
            Carriers::Double => {
                seed_values_with(py, executor, trees, inputs, 0.0, bits, contraction)
            }
            Carriers::DoubleDouble => seed_values_with(
                py,
                executor,
                trees,
                inputs,
                DoubleFloat::from(0.0),
                bits,
                contraction,
            ),
            Carriers::Arbitrary(_) => seed_values_with(
                py,
                executor,
                trees,
                inputs,
                Float::with_val(bits, 0),
                bits,
                contraction,
            ),
            Carriers::Exact | Carriers::Prime => {
                Err(error("the exact carrier contracts seeds directly"))
            }
        }
    }

    /// Family numerators per point: `(family, order, rank, columns)` with
    /// one coefficient vector per observable column, schedule `B`, `F` or
    /// `M` (schedule M for its families, B for the others).
    #[pyo3(signature = (inputs, schedule="B"))]
    fn numerators(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyDict>,
        schedule: &str,
    ) -> PyResult<ExportedNumerators> {
        let _unlock = pyamplicol::unlock();
        let schedule = match schedule {
            "B" => Schedule::B,
            "F" => Schedule::F,
            "M" => Schedule::M,
            _ => return Err(error("schedule must be B, F or M")),
        };
        let bits = self.bits()?;
        let executor = &self.executor;
        match self.carrier {
            Carriers::Double => numerators_with(py, executor, inputs, 0.0, bits, schedule),
            Carriers::DoubleDouble => {
                numerators_with(py, executor, inputs, DoubleFloat::from(0.0), bits, schedule)
            }
            Carriers::Arbitrary(_) => numerators_with(
                py,
                executor,
                inputs,
                Float::with_val(bits, 0),
                bits,
                schedule,
            ),
            Carriers::Exact => {
                numerators_with(py, executor, inputs, Rational::from(0), bits, schedule)
            }
            Carriers::Prime => numerators_with(py, executor, inputs, Fp::new(0), bits, schedule),
        }
    }

    /// Dress, reduce and assemble the bare virtual of every point. Returns
    /// `families` (per point `((family, order, column), Laurent)`), `check`
    /// (the re-test integrals or None), `bare` (per point and column),
    /// `budget` (re-test error budgets), `failures` and `report`. `schedule`
    /// `M` dresses the plan's schedule-M families by M (streamed in parts of
    /// `part_chunks` chunks) and the others by B. `poles` is `"all"`, `"none"`
    /// or `"split"` (each lane's UV residue as a fourth column, DESIGN.md
    /// §12.4); `master_poles` selects the masters' residues (generic engine).
    /// Memory bounds (values bitwise unchanged): `part_points` points per
    /// streamed part of a batch with native trees (rounded up to whole lane
    /// chunks; None: block rows and Born components within 3 GiB),
    /// `fill_points` points per tree fill (None: tree states within 4 GiB)
    /// `input_budget` bytes of chunk inputs per lane chunk (None: 8 GiB) and
    /// `amplitude_budget` bytes of an amplitude-mode plan's family numerators
    /// and reduction lanes per bucket chunk (None: 1 GiB, or, with an
    /// `input_budget` given, counted against it with the chunk inputs).
    /// Selection masks (native trees only; None keeps every one; `Selection`):
    /// `rows` the kept Born helicity rows, `basis` the observable columns'
    /// kept bra Born basis elements, `components` the seeds' kept plan Born
    /// components, `families` the plan families dressed (the others' lanes
    /// are absent): one executor serves every evaluation-time selection.
    /// `dipoles` (a `NativeDipoleCorrelator`, native trees only) adds per
    /// point the Born vectors' colour correlations contracted over the
    /// stored dipole orbits (`"dipoles"`, the native Catani operator's
    /// input; report stage "trees: dipoles"). An amplitude-mode plan
    /// (schema 5, loop-induced) returns per point `amplitudes` (per (loop
    /// order, column) slot the bare loop amplitude `i/(16π²) Σ_f Ω_f`),
    /// with a check `amplitude_check` and `amplitude_budget`, with
    /// `term_scale` the slots' term scale `amplitude_scale` (one
    /// unit-numerator reduction per monomial, family and point); its raw
    /// lanes only with `raw_lanes`. `reduction` is the reduction backend,
    /// `"ninjars"` (the default) or `"tirust"` (every carrier; its check frame
    /// is the relabelling by `rotation`, TIRust's rotation copy, and with
    /// `rescale` the rotation with the origin shift at rescaled inputs:
    /// `reverse` and `shift` are NinjaRS's; `v2_tir::tir_frame`); the
    /// caller (`loops.v2.reduction.resolve`) has chosen it once per call.
    /// `unchecked` is the call's unchecked setting (m-lit lit-unchecked,
    /// default off): the backend reduces without its own acceptance and
    /// refusal checks (`V2Backends::set_unchecked`), fixed for the call.
    /// `best_effort`: the failure policy's best-effort pass
    /// (`V2Backends::set_best_effort_pass`: NinjaRS keeps its cancellation
    /// rescue and serves a lane whose rescue misses its target from its best
    /// value; default off). `kinematics_improvement`: the call's setting
    /// ("z-shift", "rescaling", "projection" or "off"; None: the
    /// default), which the rescues' improved points follow. `initial_states` (the process's initial states, first in leg order)
    /// lets the lane rescue rebuild a refused lane's kinematic inputs from
    /// the point improved in the rescue carrier (`RescueInputs::Improved`);
    /// without it they are the given point's exact inputs. `lane_rescue`
    /// false turns the lane rescue off (`evaluation.lane_rescue`).
    /// `dress_halving` false dresses every row of an amplitude-mode call
    /// (the reference of `DressHalving`, on by default where certified).
    #[pyo3(signature = (inputs, *, poles=None, check=false, reverse=true, rotation=1, shift=false, rescale=false, chunk_families=None, schedule="B", part_chunks=None, master_poles="both", contraction="auto", part_points=None, fill_points=None, input_budget=None, amplitude_budget=None, rows=None, basis=None, components=None, families=None, dipoles=None, raw_lanes=false, term_scale=false, reduction="ninjars", unchecked=false, initial_states=None, lane_rescue=true, dress_halving=true, target=None, best_effort=false, kinematics_improvement=None))]
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        py: Python<'_>,
        inputs: &Bound<'_, PyDict>,
        poles: Option<Bound<'_, PyAny>>,
        check: bool,
        reverse: bool,
        rotation: usize,
        shift: bool,
        rescale: bool,
        chunk_families: Option<usize>,
        schedule: &str,
        part_chunks: Option<usize>,
        master_poles: &str,
        contraction: &str,
        part_points: Option<usize>,
        fill_points: Option<usize>,
        input_budget: Option<usize>,
        amplitude_budget: Option<usize>,
        rows: Option<Vec<bool>>,
        basis: Option<Vec<bool>>,
        components: Option<Vec<bool>>,
        families: Option<Vec<bool>>,
        dipoles: Option<PyRef<'_, NativeDipoleCorrelator>>,
        raw_lanes: bool,
        term_scale: bool,
        reduction: &str,
        unchecked: bool,
        initial_states: Option<usize>,
        lane_rescue: bool,
        dress_halving: bool,
        target: Option<f64>,
        best_effort: bool,
        kinematics_improvement: Option<&str>,
    ) -> PyResult<Evaluation> {
        let _unlock = pyamplicol::unlock();
        let target = super::v2::reduction_target(target)?;
        let reduction = Reduction::parse(reduction).map_err(error)?;
        let poles = match poles {
            Some(value) => v2::poles_option(&value)?,
            None => V2Options::default().poles,
        };
        let masters = v2::master_selection(master_poles)?;
        let mut options = V2Options {
            poles,
            check: check.then_some(ReductionCheck {
                reverse,
                rotation,
                shift,
                rescale,
            }),
            schedule: match schedule {
                "B" => Schedule::B,
                "M" => Schedule::M,
                _ => return Err(error("an evaluation runs schedule B or M")),
            },
            contraction: match contraction {
                "auto" => Contraction::Auto,
                "direct" => Contraction::Direct,
                "fft" => Contraction::Fft,
                _ => return Err(error("contraction must be auto, direct or fft")),
            },
            raw_lanes,
            term_scale,
            ..V2Options::default()
        };
        // The lane rescue's inputs (`V2Options::rescue`): the point improved
        // in the rescue carrier, its `initial_states` initial states first;
        // its exact inputs without them.
        // The call's kinematics improvement (`kinematics_improvement`, its
        // setting's text; None: the default variant), as an evaluation in the
        // rescue carrier improves its points; "off": the given point.
        let variant = match kinematics_improvement {
            None => Some(rusticol_core::kinematics_improvement::DEFAULT_VARIANT),
            Some(text) => rusticol_core::kinematics_improvement::setting(text).map_err(error)?,
        };
        if let (Some(n_initial), Some(variant)) = (initial_states, variant) {
            options.rescue =
                rusticol_core::loop_execution::v2::RescueInputs::Improved { n_initial, variant };
        }
        // The refinement's inputs (`V2Options::refinement`): the same
        // improved point, read by NinjaRS's own cancellation rescue in the
        // checked mode (the backend names its carrier); unchecked: none, and
        // nothing is computed.
        if let (Some(n_initial), Some(variant), true) =
            (initial_states, variant, !unchecked || best_effort)
        {
            options.refinement =
                rusticol_core::loop_execution::v2::RescueInputs::Improved { n_initial, variant };
        }
        // `evaluation.lane_rescue` off: a refused lane fails its point.
        if !lane_rescue {
            options.rescue = rusticol_core::loop_execution::v2::RescueInputs::Off;
        }
        if let Some(chunk) = chunk_families {
            options.chunk_families = chunk;
        }
        if let Some(chunks) = part_chunks {
            options.part_chunks = chunks;
        }
        if let Some(budget) = input_budget {
            options.input_budget = budget;
            options.amplitude_budget = None;
        }
        if let Some(budget) = amplitude_budget {
            options.amplitude_budget = Some(budget);
        }
        let bounds = Bounds {
            part_points,
            fill_points,
            dress_halving,
        };
        let selection = Selection {
            rows,
            basis,
            components,
            families,
        };
        let plan = self.executor.plan();
        if selection
            .rows
            .as_ref()
            .is_some_and(|kept| kept.len() != plan.rows)
            || selection
                .components
                .as_ref()
                .is_some_and(|kept| kept.len() != plan.born_components)
        {
            return Err(error(
                "selection masks: one flag per plan Born row and per plan Born component",
            ));
        }
        // NinjaRS refuses a family beyond its rank <= N + 2 among the dressed
        // ones (a TIR-only plan's, m-lit lit-eft) typed, before dressing.
        if reduction == Reduction::NinjaRs && self.tir_only {
            let kept = |index: usize| {
                selection
                    .families
                    .as_ref()
                    .is_none_or(|kept| kept.get(index).copied().unwrap_or(false))
            };
            let dressed = plan
                .families
                .iter()
                .enumerate()
                .filter(|&(index, _)| kept(index))
                .map(|(_, family)| (family.propagators(), family.rank));
            if let Some(refusal) =
                rusticol_core::loop_v2::bounds::refused_families(Reduction::NinjaRs, dressed)
            {
                return Err(error(format!(
                    "reduction ninjars cannot serve this plan (TIR-only: it admits the reduction \
                     tirust only): {refusal}"
                )));
            }
        }
        let selection = &selection;
        let bits = self.bits()?;
        let carrier = self.carrier;
        // The generic reduction builds Symbolica expressions and the exact
        // tree kernels decode Symbolica states: pyAmpliCol's library key
        // (binary64 with the fast engine and plane kernels touches neither,
        // except lanes the fast engine routes to the generic one at its
        // absolute thresholds, which take the key themselves: `v2_reduce`
        // module docs).
        let _unlock = (reduction == Reduction::NinjaRs
            && (self.engine == "generic" || !matches!(carrier, Carriers::Double)))
        .then(pyamplicol::unlock)
        .flatten();
        let mut taken = self.backends.take();
        #[cfg(feature = "tir")]
        if reduction == Reduction::TiRust {
            ensure_tir_backend(
                &mut taken.slots,
                carrier,
                self.executor.plan(),
                self.effective_tir_options(unchecked),
            )?;
        }
        let backend = backend_of(
            &mut taken.slots,
            carrier,
            &self.engine,
            reduction,
            self.executor.plan(),
        )?;
        backend.set_masters(masters).map_err(error)?;
        backend.set_unchecked(unchecked);
        // The best-effort pass (`best_effort`, the failure policy's
        // re-evaluation): NinjaRS keeps its cancellation rescue and serves a
        // lane whose rescue misses the target from its best value.
        backend.set_best_effort_pass(best_effort);
        // The call's target drives NinjaRS's cancellation rescue (its
        // per-lane threshold); TIRust's acceptance is `prepare_reduction`'s.
        if reduction == Reduction::NinjaRs {
            backend.set_target(target);
        }
        let executor = &self.executor;
        let trees = self.trees.as_mut();
        let dipoles = dipoles.as_ref().map(|d| &*d.correlator);
        match carrier {
            Carriers::Double => evaluate_with(
                py, executor, trees, backend, inputs, 0.0, bits, options, bounds, selection,
                dipoles,
            ),
            Carriers::DoubleDouble => evaluate_with(
                py,
                executor,
                trees,
                backend,
                inputs,
                DoubleFloat::from(0.0),
                bits,
                options,
                bounds,
                selection,
                dipoles,
            ),
            Carriers::Arbitrary(_) => evaluate_with(
                py,
                executor,
                trees,
                backend,
                inputs,
                Float::with_val(bits, 0),
                bits,
                options,
                bounds,
                selection,
                dipoles,
            ),
            Carriers::Exact | Carriers::Prime => {
                unreachable!("backend_of refuses the exact carriers")
            }
        }
    }
}

/// Admit one plan v4 process of an artifact through the native loader
/// (`rusticol_core::loop_artifact::open_loop_v2_artifact`) and describe it as
/// JSON: identity, plan digest, families, reduction buckets, program shape,
/// the declared metadata, the generation request and the companion plan of
/// certified-scaleless families (digest and families, or null).
#[pyfunction]
#[pyo3(signature = (path, process=None, threads=None))]
fn admit_v2_artifact(
    py: Python<'_>,
    path: &str,
    process: Option<&str>,
    threads: Option<usize>,
) -> PyResult<String> {
    let _unlock = pyamplicol::unlock();
    // `threads` bounds the load's threads (None: rayon's default rule,
    // `loop_artifact::on_load_threads`).
    let loaded = py
        .detach(|| {
            let artifact = rusticol_core::VerifiedArtifact::open(path)?;
            rusticol_core::loop_artifact::load_loop_v2_artifact_threads(&artifact, process, threads)
        })
        .map_err(error)?;
    describe_admitted(&loaded)
}

/// A plan v4 program the native loader admitted and validated
/// ([`admit_v2_artifact_program`]): the loaded program, with its derived
/// tables (kernel forms by the default rule), that an executor takes as its
/// `plan` instead of loading the plan member again (`V2Executor(plan=...)`).
/// Immutable; executors built from it share it.
#[pyclass(frozen)]
struct V2AdmittedPlan {
    program: Arc<LoopProgramV4>,
    /// The stored plan's SHA-256 (the admission checked it).
    sha256: String,
}

#[pymethods]
impl V2AdmittedPlan {
    /// The SHA-256 of the stored plan member this program was loaded from.
    #[getter]
    fn sha256(&self) -> &str {
        &self.sha256
    }

    /// The plan's families.
    #[getter]
    fn families(&self) -> usize {
        self.program.families.len()
    }
}

/// [`admit_v2_artifact`], also returning the admitted programs (the plan's
/// and its certified-scaleless companion's, or None) as [`V2AdmittedPlan`]s:
/// the artifact runtime hands them to its executors, so a loaded process's
/// plan is read and derived once (`loops/v2/artifact.py`). `threads` bounds
/// the load's threads (None: rayon's default, `RAYON_NUM_THREADS` or the
/// cores of the affinity mask, as the runtime's executors), started only as
/// its work uses them (`loop_artifact::on_load_threads`): the programs are
/// the same for any count.
#[pyfunction]
#[pyo3(signature = (path, process=None, threads=None))]
fn admit_v2_artifact_program(
    py: Python<'_>,
    path: &str,
    process: Option<&str>,
    threads: Option<usize>,
) -> PyResult<(String, V2AdmittedPlan, Option<V2AdmittedPlan>)> {
    let _unlock = pyamplicol::unlock();
    let loaded = py
        .detach(|| {
            let artifact = rusticol_core::VerifiedArtifact::open(path)?;
            rusticol_core::loop_artifact::load_loop_v2_artifact_threads(&artifact, process, threads)
        })
        .map_err(error)?;
    let described = describe_admitted(&loaded)?;
    let scaleless = match (&loaded.scaleless_program, &loaded.scaleless_plan_sha256) {
        (Some(program), Some(sha256)) => Some(V2AdmittedPlan {
            program: program.clone(),
            sha256: sha256.clone(),
        }),
        _ => None,
    };
    Ok((
        described,
        V2AdmittedPlan {
            program: loaded.program.clone(),
            sha256: loaded.plan_sha256.clone(),
        },
        scaleless,
    ))
}

/// The JSON description of an admitted process ([`admit_v2_artifact`]).
fn describe_admitted(
    loaded: &rusticol_core::loop_artifact::LoadedLoopV2Artifact,
) -> PyResult<String> {
    use rusticol_core::loop_artifact::loop_v2_capability;

    // The admitted process's own runtime (v4 Born-interfered, v5
    // loop-induced): the loader checked it against its contribution.
    let runtime_capability = loop_v2_capability(&loaded.metadata.contribution_kind)
        .ok_or_else(|| error("unknown loop contribution kind"))?;
    let program = &loaded.program;
    let buckets: Vec<[usize; 3]> = program
        .buckets()
        .into_iter()
        .map(|((n, r), families)| [n, r, families.len()])
        .collect();
    serde_json::to_string(&serde_json::json!({
        "artifact_id": loaded.artifact_id,
        "process_id": loaded.selection.process.id,
        "runtime_capability": runtime_capability,
        "plan_sha256": loaded.plan_sha256,
        "plan_bytes": loaded.plan_json.len(),
        "families": program.families.len(),
        "buckets": buckets,
        "legs": program.legs,
        "rows": program.rows,
        "columns": program.columns,
        "metadata": loaded.metadata,
        "request": loaded.request,
        "scaleless_plan_sha256": loaded.scaleless_plan_sha256,
        "scaleless_families": loaded.scaleless_program.as_ref().map(|p| p.families.len()),
    }))
    .map_err(error)
}

pyo3::create_exception!(
    _loop_reduction,
    PlaneMismatchError,
    pyo3::exceptions::PyValueError,
    "A plane application that disagrees with its exact evaluator at the plane \
     check's probes, or whose real-axis value no real point certifies \
     (`compile_v2_plane`). Its arguments are the message, the output index, \
     the probe row (None without a real point), whether the imaginary part \
     disagrees (None without a real point) and whether the row is one of the \
     caller's real points."
);

pyo3::create_exception!(
    _loop_reduction,
    CountertermBranchError,
    pyo3::exceptions::PyValueError,
    "A binding or a batch refused because a branch guard of the lowered \
     counterterms vanishes, is singular or cannot be decided there \
     (`rusticol_core::loop_v2::trees::guards`, refusal \
     `counterterm-parameter-branch`): the counterterms were lowered on the \
     other side of a UFO cond or reglog. A guard that reads the scale is \
     decided per point, so the Python runtimes re-run a refused batch per \
     scale (`runtime.virtual.isolate_scale_failures`). A `ValueError`; its \
     argument is the refusal's text."
);

/// The refusal message of `place` (a binding, an evaluation, the card in
/// use) against the broken branch guards `broken` of the counterterms of
/// `model` (`rusticol_core::loop_v2::trees::guards::message`: its key, rule
/// and remedy are the listed refusal's): per guard its expression, the
/// external parameter it is (or None), the values it reads (name, text) and
/// its decision ("zero", "singular" or "undecided"). One text for the
/// generation's refusal and the runtimes'.
#[pyfunction]
fn counterterm_branch_message(
    model: &str,
    place: &str,
    broken: Vec<(String, Option<String>, Vec<(String, String)>, String)>,
) -> PyResult<String> {
    let _unlock = pyamplicol::unlock();
    use rusticol_core::loop_v2::trees::guards::{Decision, Violation, message};
    let broken = broken
        .into_iter()
        .map(|(expression, parameter, values, decision)| {
            let decision = match decision.as_str() {
                "zero" => Decision::Zero,
                "singular" => Decision::Singular,
                "undecided" => Decision::Undecided,
                other => return Err(error(format!("unknown guard decision {other:?}"))),
            };
            Ok(Violation {
                expression,
                parameter,
                values,
                decision,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(message(model, place, &broken))
}

/// The listed refusal's rule and remedy as the runtimes write them
/// (`rusticol_core::loop_v2::trees::guards::{RULE, REMEDY}`).
#[pyfunction]
fn counterterm_branch_rule() -> (&'static str, &'static str) {
    let _unlock = pyamplicol::unlock();
    use rusticol_core::loop_v2::trees::guards::{REMEDY, RULE};
    (RULE, REMEDY)
}

pyo3::create_exception!(
    _loop_reduction,
    NonFiniteCountertermError,
    pyo3::exceptions::PyValueError,
    "A batch the tree program's parameter binding refuses because a \
     counterterm coupling's diagnostic is not finite at some point's mu_R^2 \
     (`rusticol_core::loop_v2::trees::nonfinite_counterterm`; e.g. mu_r2 = \
     1e-400 in binary64): it depends on the scale, so the Python runtimes \
     re-run the batch per scale (`runtime.virtual.isolate_scale_failures`). \
     A `ValueError`; its argument is the message."
);

/// Generation: the binary64 SymJIT plane application of a saved exact
/// evaluator of a tree program (a kernel or the parameter program), checked
/// against the evaluator (`rusticol_core::loop_v2::trees::compile_plane_
/// application_checked`) off the real axis and at `real_points` (rows of real
/// input values at which the program runs): `(application, inputs,
/// outputs)`. A disagreement, or an output whose real-axis value needs a real
/// point when none is given, raises `PlaneMismatchError(message, output, row,
/// imaginary, real_axis)`, a `ValueError` (`native_trees._plane_applications`
/// refuses the program naming the output); any other failure a plain
/// `ValueError`.
#[pyfunction]
#[pyo3(signature = (state, optimization_level=2, compress=false, real_points=None))]
fn compile_v2_plane<'py>(
    py: Python<'py>,
    state: &[u8],
    optimization_level: u8,
    compress: bool,
    real_points: Option<Vec<Vec<f64>>>,
) -> PyResult<(Bound<'py, pyo3::types::PyBytes>, usize, usize)> {
    let _unlock = pyamplicol::unlock();
    let real_points = real_points.unwrap_or_default();
    let checked = py
        .detach(|| {
            rusticol_core::loop_v2::trees::compile_plane_application_checked(
                state,
                optimization_level,
                compress,
                &real_points,
            )
        })
        .map_err(error)?;
    match checked {
        Ok((plane, inputs, outputs)) => {
            Ok((pyo3::types::PyBytes::new(py, &plane), inputs, outputs))
        }
        Err(mismatch) => {
            use rusticol_core::loop_v2::trees::PlaneProbe;
            let (row, imaginary, real_axis) = match &mismatch.probe {
                PlaneProbe::Row {
                    row,
                    imaginary,
                    real_axis,
                    ..
                } => (Some(*row), Some(*imaginary), *real_axis),
                PlaneProbe::NoRealPoint => (None, None, true),
            };
            Err(PlaneMismatchError::new_err((
                format!("loop v2 trees: {mismatch}"),
                mismatch.output,
                row,
                imaginary,
                real_axis,
            )))
        }
    }
}

/// Whether pyAmpliCol's Symbolica library key unlocks the native code of
/// this process (crate `pyamplicol`).
#[pyfunction]
fn native_library_key_active() -> bool {
    let _unlock = pyamplicol::unlock();
    pyamplicol::is_active()
}

/// One point of [`evaluate_v2_artifact`]: (Born per declared Born order,
/// complete virtual per declared sector), or None with the failures.
type V2ArtifactPoint = (Option<(Vec<f64>, Vec<Vec<f64>>)>, Vec<String>);

/// Evaluate a plan v4 process with native point inputs through the Rust
/// runtime the SDKs use (`rusticol_loop_reduction::v2_runtime::V2Runtime`):
/// no Python generation or assembly, binary64. `momenta` are per point the
/// physical momenta of every leg (`4 × legs` exact decimal or fraction
/// strings, in the order of the selected `process`: a mapped process's
/// stored process is evaluated at the permuted momenta), `scales` mu_R² per point, `parameters` the caller's model
/// parameter values (exact strings), `poles` the pole selection ("all",
/// "none", "uv" or "ir"; True and False are "all" and "none"; a
/// loop-induced process serves "all" and "none"), `reduction` the backend
/// ("ninjars" or "tirust"; by default the one `V2Runtime::open` takes, the
/// binary64 choice of "auto" (`reduction_policy::resolve`: TIRust for a
/// loop-induced or TIR-only process where this library serves it, else
/// NinjaRS) WITHOUT "auto"'s per-point NinjaRS fallback, which the SDK
/// runtime and the Python API add: here a point TIRust refuses is a failed
/// point with its reason). A loop-induced process returns an empty Born and
/// |A_loop|² per declared sector. `unchecked` is the unchecked setting
/// (`V2Runtime::set_unchecked`; default off).
#[pyfunction]
#[pyo3(signature = (path, momenta, scales, *, process=None, parameters=None, poles=None, threads=None, reduction=None, unchecked=false))]
#[allow(clippy::too_many_arguments)]
fn evaluate_v2_artifact(
    py: Python<'_>,
    path: &str,
    momenta: Vec<Vec<String>>,
    scales: Vec<String>,
    process: Option<&str>,
    parameters: Option<BTreeMap<String, String>>,
    poles: Option<Bound<'_, PyAny>>,
    threads: Option<usize>,
    reduction: Option<&str>,
    unchecked: bool,
) -> PyResult<Vec<V2ArtifactPoint>> {
    let _unlock = pyamplicol::unlock();
    use rusticol_loop_reduction::v2_runtime::{V2Poles, V2Runtime};
    let reduction = reduction
        .map(rusticol_loop_reduction::runtime::Reduction::parse)
        .transpose()
        .map_err(error)?;

    let poles = match poles {
        None => V2Poles::All,
        Some(value) => match value.extract::<bool>() {
            Ok(true) => V2Poles::All,
            Ok(false) => V2Poles::None,
            Err(_) => match value.extract::<String>()?.as_str() {
                "all" => V2Poles::All,
                "none" => V2Poles::None,
                "uv" => V2Poles::Uv,
                "ir" => V2Poles::Ir,
                other => {
                    return Err(error(format!(
                        "poles must be \"all\", \"none\", \"uv\" or \"ir\", not {other:?}"
                    )));
                }
            },
        },
    };
    let momenta = momenta
        .into_iter()
        .map(rationals)
        .collect::<PyResult<Vec<_>>>()?;
    let scales = rationals(scales)?;
    let points = py
        .detach(|| {
            let mut runtime = V2Runtime::open(path, process, threads)?;
            if let Some(reduction) = reduction {
                runtime.set_reduction(reduction)?;
            }
            runtime.set_unchecked(unchecked);
            if let Some(values) = &parameters {
                runtime.set_parameters(values.iter().map(|(k, v)| (k.as_str(), v.as_str())))?;
            }
            // The caller's momenta are in the selected process's leg order;
            // a mapped process's stored process takes them permuted.
            let momenta: Vec<Vec<_>> = momenta
                .iter()
                .map(|point| {
                    let legs: Vec<&[_]> = point.chunks(4).collect();
                    runtime
                        .to_stored(&legs)
                        .into_iter()
                        .flat_map(|leg| leg.iter().cloned())
                        .collect()
                })
                .collect();
            runtime.evaluate(&momenta, &scales, poles)
        })
        .map_err(error)?;
    Ok(points
        .into_iter()
        .map(|point| match point {
            Ok(values) => (Some(values), Vec::new()),
            Err(failures) => (None, failures.reasons),
        })
        .collect())
}

/// |A|² of binary64 loop-induced amplitude vectors per sector and Laurent
/// coefficient in the canonical squaring order
/// (`rusticol_core::loop_v2::interference::square_amplitudes`, the native
/// binary64 square of RULED Q41; DD and arbitrary precision square the
/// exported vectors in Python's `Decimal`, `loops/v2/induced.square`).
/// `amplitudes` per (loop order, row, basis element) slot (`orders` loop
/// orders) its Laurent coefficients as `[re, im]` pairs; `metric` `G`
/// row-major; `sectors` per sector its `(l, l')` loop-order slot pairs.
#[pyfunction]
#[pyo3(signature = (amplitudes, orders, rows, basis, width, metric, sectors, average))]
#[allow(clippy::too_many_arguments)]
fn square_amplitudes(
    py: Python<'_>,
    amplitudes: Vec<Vec<[f64; 2]>>,
    orders: usize,
    rows: usize,
    basis: usize,
    width: usize,
    metric: Vec<[f64; 2]>,
    sectors: Vec<Vec<(usize, usize)>>,
    average: f64,
) -> PyResult<Vec<Vec<f64>>> {
    let _unlock = pyamplicol::unlock();
    let complex = |values: &[[f64; 2]]| {
        values
            .iter()
            .map(|[re, im]| Complex::new(*re, *im))
            .collect::<Vec<_>>()
    };
    let amplitudes: Vec<Vec<Complex<f64>>> = amplitudes.iter().map(|cell| complex(cell)).collect();
    let metric = complex(&metric);
    py.detach(|| {
        rusticol_core::loop_v2::interference::square_amplitudes(
            &amplitudes,
            orders,
            rows,
            basis,
            width,
            &metric,
            &sectors,
            &average,
        )
    })
    .map_err(error)
}

/// The counterterm kets of [`induced_squares`]: the loop orders of the
/// amplitude vectors (the executor's slots first), the ket components per
/// row and, per kept component in layout order, `(component, basis element,
/// Laurent index, loop order, 3^(N_c power))`.
type KetLayout = (usize, usize, Vec<(usize, usize, usize, usize, f64)>);

/// One loop-induced point of [`induced_squares`]: `(slots, kets, average)`:
/// its slot values, its counterterm kets (or None) and its average. The
/// slots and kets are the executor's native outputs (`V2Values`, read in
/// place) or plain sequences of `[re, im]` pairs.
type InducedPoint<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, f64);

/// Binary64 values of [`induced_squares`]: an executor output, read in
/// place, or values extracted from a Python sequence.
enum Floats<T> {
    Native(Py<V2Values>),
    Owned(T),
}

impl Floats<Vec<Vec<[f64; 2]>>> {
    fn slots(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        match values.cast::<V2Values>() {
            Ok(native) if native.get().offsets.is_some() => {
                native_floats(native)?;
                Ok(Self::Native(native.clone().unbind()))
            }
            _ => Ok(Self::Owned(values.extract()?)),
        }
    }

    fn count(&self) -> usize {
        match self {
            Self::Native(values) => values.get().count(),
            Self::Owned(values) => values.len(),
        }
    }

    fn cell(&self, index: usize) -> &[[f64; 2]] {
        match self {
            Self::Native(values) => values
                .get()
                .floats(Some(index))
                .expect("binary64 slots (checked when read)"),
            Self::Owned(values) => &values[index],
        }
    }
}

impl Floats<Vec<[f64; 2]>> {
    fn flat(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        match values.cast::<V2Values>() {
            Ok(native) if native.get().offsets.is_none() => {
                native_floats(native)?;
                Ok(Self::Native(native.clone().unbind()))
            }
            _ => Ok(Self::Owned(values.extract()?)),
        }
    }

    fn values(&self) -> &[[f64; 2]] {
        match self {
            Self::Native(values) => values
                .get()
                .floats(None)
                .expect("binary64 values (checked when read)"),
            Self::Owned(values) => values,
        }
    }
}

/// A native output of [`induced_squares`] must carry binary64 values.
fn native_floats(values: &Bound<'_, V2Values>) -> PyResult<()> {
    match values.get().values {
        LaneValues::Float(_) => Ok(()),
        LaneValues::Text(_) => Err(error("binary64 amplitude outputs")),
    }
}

/// |A|^2 of every binary64 point of a loop-induced batch from the
/// executor's own outputs (`V2Executor.evaluate`'s `amplitudes` and
/// `counterterm_kets`), in one call: per point `(slots, kets, average)`.
/// Per (loop order, row) the amplitude vector is `0 + a_bare`, plus the
/// counterterm ket `sum_j value_j * 3^nc_j` where the point has kets, each
/// product `(re p - im 0, re 0 + im p)` and every sum in the order and with
/// the zeros of the Python assembly (`loops.v2.induced`: `read_native`,
/// `native_kets`, `add_amplitudes`), then squared on the colour metric by
/// [`square_amplitudes`]'s routine over the squared loop orders `square`
/// (each the vector order it reads, or None: zero). Bitwise the Python
/// assembly's squares.
#[pyfunction]
#[pyo3(signature = (points, rows, basis, width, slots, kets, square, metric, sectors))]
#[allow(clippy::too_many_arguments)]
fn induced_squares(
    py: Python<'_>,
    points: Vec<InducedPoint<'_>>,
    rows: usize,
    basis: usize,
    width: usize,
    slots: usize,
    kets: KetLayout,
    square: Vec<Option<usize>>,
    metric: Vec<[f64; 2]>,
    sectors: Vec<Vec<(usize, usize)>>,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let _unlock = pyamplicol::unlock();
    let (orders, components, entries) = kets;
    let metric: Vec<Complex<f64>> = metric
        .iter()
        .map(|[re, im]| Complex::new(*re, *im))
        .collect();
    let points = points
        .iter()
        .map(|(cells, values, average)| {
            Ok((
                Floats::slots(cells)?,
                values.as_ref().map(Floats::flat).transpose()?,
                *average,
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        let zero = Complex::new(0.0, 0.0);
        points
            .iter()
            .map(|(cells, values, average)| {
                if cells.count() != slots * rows * basis {
                    return Err(error(
                        "amplitude slots per (loop order, row, basis element)",
                    ));
                }
                // Per (loop order, row): the vector `0 + a_bare` (the executor's
                // slots), then plus its counterterm ket.
                let mut total: Vec<Option<Vec<Vec<Complex<f64>>>>> = vec![None; orders * rows];
                for o in 0..slots {
                    for r in 0..rows {
                        let base = (o * rows + r) * basis;
                        total[o * rows + r] = Some(
                            (base..base + basis)
                                .map(|index| {
                                    let cell = cells.cell(index);
                                    let n = if width == 1 { 1 } else { width.min(cell.len()) };
                                    cell[..n]
                                        .iter()
                                        .map(|[re, im]| zero + Complex::new(*re, *im))
                                        .collect()
                                })
                                .collect(),
                        );
                    }
                }
                if let Some(values) = values {
                    let values = values.values();
                    if values.len() != rows * components {
                        return Err(error("counterterm kets per (row, ket component)"));
                    }
                    let mut ket: Vec<Option<Vec<Vec<Complex<f64>>>>> = vec![None; orders * rows];
                    for r in 0..rows {
                        for &(j, t, k, o, power) in &entries {
                            let [re, im] = values[r * components + j];
                            let vector = ket[o * rows + r]
                                .get_or_insert_with(|| vec![vec![zero; width]; basis]);
                            let product =
                                Complex::new(re * power - im * 0.0, re * 0.0 + im * power);
                            vector[t][k] += product;
                        }
                    }
                    for (slot, vector) in ket.into_iter().enumerate() {
                        let Some(vector) = vector else { continue };
                        let out = total[slot].get_or_insert_with(|| vec![vec![zero; width]; basis]);
                        for (entries, cell) in out.iter_mut().zip(&vector) {
                            let n = if width == 1 {
                                1
                            } else {
                                entries.len().min(cell.len())
                            };
                            entries.truncate(n);
                            for (a, b) in entries.iter_mut().zip(cell) {
                                *a += *b;
                            }
                        }
                    }
                }
                let mut amplitudes = Vec::with_capacity(square.len() * rows * basis);
                for &order in &square {
                    for r in 0..rows {
                        match order.and_then(|o| total[o * rows + r].as_ref()) {
                            Some(vector) => amplitudes.extend(
                                vector[..basis]
                                    .iter()
                                    .map(|cell| cell[..width.min(cell.len())].to_vec()),
                            ),
                            None => amplitudes.extend((0..basis).map(|_| vec![zero; width])),
                        }
                    }
                }
                rusticol_core::loop_v2::interference::square_amplitudes(
                    &amplitudes,
                    square.len(),
                    rows,
                    basis,
                    width,
                    &metric,
                    &sectors,
                    average,
                )
                .map_err(error)
            })
            .collect()
    })
}

/// The squares of one point's binary64 amplitude vectors on several
/// (rows, metric) forms in one call (`loops.v2.induced_observables`'s
/// resolved outputs): `amplitudes` per (squared loop order, row, basis
/// element) over every row of the point, and per job the rows it reads
/// (ascending indices) and its metric; each job is [`square_amplitudes`] of
/// the same vectors restricted to its rows, bitwise.
#[pyfunction]
#[pyo3(signature = (amplitudes, orders, rows, basis, width, metrics, jobs, sectors, average))]
#[allow(clippy::too_many_arguments)]
fn square_row_forms(
    py: Python<'_>,
    amplitudes: Vec<Vec<[f64; 2]>>,
    orders: usize,
    rows: usize,
    basis: usize,
    width: usize,
    metrics: Vec<Vec<[f64; 2]>>,
    jobs: Vec<(Vec<usize>, usize)>,
    sectors: Vec<Vec<(usize, usize)>>,
    average: f64,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let _unlock = pyamplicol::unlock();
    let complex = |values: &[[f64; 2]]| {
        values
            .iter()
            .map(|[re, im]| Complex::new(*re, *im))
            .collect::<Vec<_>>()
    };
    if amplitudes.len() != orders * rows * basis {
        return Err(error("amplitudes per (loop order, row, basis element)"));
    }
    let amplitudes: Vec<Vec<Complex<f64>>> = amplitudes.iter().map(|cell| complex(cell)).collect();
    let metrics: Vec<Vec<Complex<f64>>> = metrics.iter().map(|m| complex(m)).collect();
    py.detach(|| {
        jobs.iter()
            .map(|(kept, metric)| {
                let metric = metrics
                    .get(*metric)
                    .ok_or_else(|| error("a job's metric outside the metrics"))?;
                let mut restricted = Vec::with_capacity(orders * kept.len() * basis);
                for o in 0..orders {
                    for &r in kept {
                        if r >= rows {
                            return Err(error("a job's row outside the rows"));
                        }
                        let base = (o * rows + r) * basis;
                        restricted.extend(amplitudes[base..base + basis].iter().cloned());
                    }
                }
                rusticol_core::loop_v2::interference::square_amplitudes(
                    &restricted,
                    orders,
                    kept.len(),
                    basis,
                    width,
                    metric,
                    &sectors,
                    &average,
                )
                .map_err(error)
            })
            .collect()
    })
}

/// The stored records of a Born-interfered process's resolved set
/// (`native_observables.StoredObservables`) as the formation reads them.
fn resolved_records<'a>(
    record: &'a str,
    overlay: &'a str,
    companion_overlay: Option<&'a str>,
    columns: &'a str,
    plan: &'a str,
    companion_plan: Option<&'a str>,
) -> template::ResolvedRecords<'a> {
    template::ResolvedRecords {
        record: record.as_bytes(),
        overlay: overlay.as_bytes(),
        companion_overlay: companion_overlay.map(str::as_bytes),
        columns: columns.as_bytes(),
        plan: plan.as_bytes(),
        companion_plan: companion_plan.map(str::as_bytes),
    }
}

/// A formed set's outputs for Python: per output column its key (JSON),
/// rows and basis elements, and per (output, sector JSON) its lanes.
type FormedOutputs = (
    Vec<(String, Option<Vec<usize>>, Option<Vec<usize>>)>,
    Vec<(usize, String, usize, usize)>,
);

fn formed_outputs(set: &template::FormedColumns) -> FormedOutputs {
    (
        set.outputs
            .iter()
            .map(|column| {
                (
                    column.key.to_string(),
                    column.rows.clone(),
                    column.basis.clone(),
                )
            })
            .collect(),
        set.lanes
            .iter()
            .map(|(c, sector, direct, swapped)| (*c, sector.to_string(), *direct, *swapped))
            .collect(),
    )
}

/// The selection template of a stored Born-interfered process (lit-fc-hel
/// (G5): `rusticol_loop_reduction::v2_runtime::template`, the one formation
/// the native SDKs use): its seed records (`overlay`, `companion_overlay`),
/// interference programs (`columns`), output columns and lanes
/// (`outputs`), row classes, and the masks of a selection (`masks`).
#[pyclass(name = "SelectionTemplate", frozen)]
struct PySelectionTemplate {
    inner: template::SelectionTemplate,
}

#[pymethods]
impl PySelectionTemplate {
    #[getter]
    fn overlay(&self) -> &str {
        &self.inner.set.overlay
    }

    #[getter]
    fn companion_overlay(&self) -> Option<&str> {
        self.inner.set.companion_overlay.as_deref()
    }

    #[getter]
    fn columns(&self) -> &str {
        &self.inner.set.columns
    }

    #[getter]
    fn classes(&self) -> Vec<Vec<usize>> {
        self.inner.classes.clone()
    }

    #[getter]
    fn outputs(&self) -> FormedOutputs {
        formed_outputs(&self.inner.set)
    }

    /// The masks of a selection keeping the Born rows `rows` and the basis
    /// elements `basis` (indices; None keeps every one): (rows, basis, per
    /// plan the components and families, the wanted template columns).
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (rows=None, basis=None))]
    fn masks(
        &self,
        rows: Option<Vec<usize>>,
        basis: Option<Vec<usize>>,
    ) -> PyResult<(
        Option<Vec<bool>>,
        Option<Vec<bool>>,
        Vec<Option<Vec<bool>>>,
        Vec<Option<Vec<bool>>>,
        Vec<usize>,
    )> {
        let _unlock = pyamplicol::unlock();
        let rows: Option<std::collections::BTreeSet<usize>> = rows.map(|r| r.into_iter().collect());
        let basis: Option<std::collections::BTreeSet<usize>> =
            basis.map(|b| b.into_iter().collect());
        let masks = self
            .inner
            .masks(rows.as_ref(), basis.as_ref())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok((
            masks.rows,
            masks.basis,
            masks.components,
            masks.families,
            masks.wanted,
        ))
    }
}

/// Form the selection template of a stored process (`PySelectionTemplate`)
/// from its observables record (JSON), its resolved set's seed records and
/// interference programs, and its process (companion) plan JSON.
#[pyfunction]
#[pyo3(signature = (record, overlay, companion_overlay, columns, plan, companion_plan))]
fn selection_template(
    py: Python<'_>,
    record: &str,
    overlay: &str,
    companion_overlay: Option<&str>,
    columns: &str,
    plan: &str,
    companion_plan: Option<&str>,
) -> PyResult<PySelectionTemplate> {
    let _unlock = pyamplicol::unlock();
    let records = resolved_records(
        record,
        overlay,
        companion_overlay,
        columns,
        plan,
        companion_plan,
    );
    let inner = py
        .detach(|| template::SelectionTemplate::form(&records))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(PySelectionTemplate { inner })
}

/// The stored resolved columns of a resolved selection
/// (`template::resolved_subset`; the process (companion) plan supplies the
/// seed records a set does not store): (overlay, companion overlay,
/// columns, outputs, lanes).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (record, overlay, companion_overlay, columns, plan, companion_plan=None, rows=None, basis=None))]
fn resolved_subset(
    record: &str,
    overlay: &str,
    companion_overlay: Option<&str>,
    columns: &str,
    plan: &str,
    companion_plan: Option<&str>,
    rows: Option<Vec<usize>>,
    basis: Option<Vec<usize>>,
) -> PyResult<(
    String,
    Option<String>,
    String,
    Vec<(String, Option<Vec<usize>>, Option<Vec<usize>>)>,
    Vec<(usize, String, usize, usize)>,
)> {
    let _unlock = pyamplicol::unlock();
    let records = resolved_records(
        record,
        overlay,
        companion_overlay,
        columns,
        plan,
        companion_plan,
    );
    let rows: Option<std::collections::BTreeSet<usize>> = rows.map(|r| r.into_iter().collect());
    let basis: Option<std::collections::BTreeSet<usize>> = basis.map(|b| b.into_iter().collect());
    let set = template::resolved_subset(&records, rows.as_ref(), basis.as_ref())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (outputs, lanes) = formed_outputs(&set);
    Ok((
        set.overlay,
        set.companion_overlay,
        set.columns,
        outputs,
        lanes,
    ))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<V2Executor>()?;
    module.add_class::<V2Lanes>()?;
    module.add_class::<V2Values>()?;
    module.add_class::<PySelectionTemplate>()?;
    module.add_function(wrap_pyfunction!(selection_template, module)?)?;
    module.add_function(wrap_pyfunction!(resolved_subset, module)?)?;
    module.add_function(wrap_pyfunction!(square_amplitudes, module)?)?;
    module.add_function(wrap_pyfunction!(induced_squares, module)?)?;
    module.add_function(wrap_pyfunction!(square_row_forms, module)?)?;
    module.add_function(wrap_pyfunction!(compile_v2_plane, module)?)?;
    module.add(
        "PlaneMismatchError",
        module.py().get_type::<PlaneMismatchError>(),
    )?;
    module.add(
        "NonFiniteCountertermError",
        module.py().get_type::<NonFiniteCountertermError>(),
    )?;
    module.add(
        "CountertermBranchError",
        module.py().get_type::<CountertermBranchError>(),
    )?;
    module.add_function(wrap_pyfunction!(counterterm_branch_message, module)?)?;
    module.add_function(wrap_pyfunction!(counterterm_branch_rule, module)?)?;
    module.add_function(wrap_pyfunction!(native_library_key_active, module)?)?;
    module.add_function(wrap_pyfunction!(admit_v2_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(admit_v2_artifact_program, module)?)?;
    module.add_class::<V2AdmittedPlan>()?;
    module.add_function(wrap_pyfunction!(stored_tree_program_section, module)?)?;
    module.add_function(wrap_pyfunction!(structural_born_rows, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_v2_artifact, module)?)
}
