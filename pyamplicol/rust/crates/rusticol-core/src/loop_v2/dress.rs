// SPDX-License-Identifier: 0BSD

//! Batch inputs, fused factors and dressing steps of the v2 executor
//! (DESIGN.md §5.1–5.3).
//!
//! **Carriers.** Every value is a [`Carrier`]: `f64`, `DoubleFloat`, `Float`
//! (any precision) or exact `Rational`. Momenta, scales and masses enter as
//! exact rationals and are cast once per lane, so frame shifts, block momenta
//! and invariants are exact until cast (contracts K4, K6). Block-current
//! rows, Born components and kernel constants enter in the carrier.
//!
//! **Lanes.** A chunk of `L` points is evaluated in lockstep: a complex value
//! is a lane vector of `L` real parts followed by `L` imaginary parts
//! ([`super::kernels::lane_vector_len`]). A chunk with fewer points repeats
//! its last point; padded lanes are never returned.
//!
//! **Fused factors.** `X(J)` of a (content, frame shift) holds, per content
//! row, one lane vector per fused entry: the sum over the content's routing
//! terms and kernel bindings of each kernel output, a polynomial in the loop
//! shift, the slots' block momenta and block-current components with exact
//! catalogue terms and numbered model constants. The order of every sum and
//! product is that of the Python reference executor.

use super::kernels::{
    GatherSchedule, RowLink, SplitRowEntry, clear, dispatched, fused_edge, fused_edge_gathered,
    lane_vector_len,
};
use super::plan::{CompactInputs, Content, Family, KernelInput, LoopProgramV4, ReadRows};
use super::poly::MonomialProductTable;
use crate::{RusticolError, RusticolResult};
use std::collections::HashMap;
use symbolica::domains::float::{Complex, RealLike, SingleFloat};
use symbolica::domains::integer::Integer;
use symbolica::domains::rational::Rational;

/// A real number type of the executor.
pub trait Carrier: SingleFloat + RealLike + Send + Sync + 'static {}
impl<T: SingleFloat + RealLike + Send + Sync + 'static> Carrier for T {}

/// Parse an exact decimal (`-1.25e-3`) or fraction (`-3/7`) literal.
pub fn parse_rational(value: &str) -> RusticolResult<Rational> {
    let value = value.trim();
    if let Some((numerator, denominator)) = value.split_once('/') {
        let parse = |text: &str| {
            text.trim()
                .parse::<Integer>()
                .map_err(|e| RusticolError::invalid_argument(format!("{text:?}: {e}")))
        };
        let denominator = parse(denominator)?;
        if denominator.is_zero() {
            return Err(RusticolError::invalid_argument("zero denominator"));
        }
        return Ok(Rational::new(parse(numerator)?, denominator));
    }
    crate::source_scalar::decimal_rational(value).map_err(RusticolError::invalid_argument)
}

/// The carrier value nearest to `value`.
///
/// Every carrier rounds once: numerica's binary64 cast divides two rounded
/// integers, which double-rounds numerators or denominators beyond 2^53
/// (17-digit decimal momenta), so binary64 goes through one MPFR rounding
/// like Python's `float(Fraction)`.
pub fn cast<T: Carrier>(zero: &T, value: &Rational) -> T {
    if (zero as &dyn std::any::Any).is::<f64>() {
        const EXACT: i64 = 1 << f64::MANTISSA_DIGITS;
        let rounded = match (value.numerator_ref(), value.denominator_ref()) {
            // Both exact in binary64: one correctly rounded division.
            (Integer::Single(n), Integer::Single(d)) if n.abs() <= EXACT && *d <= EXACT => {
                *n as f64 / *d as f64
            }
            _ => value.to_multi_prec_float(f64::MANTISSA_DIGITS).to_f64(),
        };
        return (&rounded as &dyn std::any::Any)
            .downcast_ref::<T>()
            .expect("binary64 carrier")
            .clone();
    }
    zero.from_rational(value)
}

/// The leg whose mass shell fixes the invariant of `mask` among `legs`
/// legs: the leg of a single-leg subset or of a single-leg complement
/// (momentum conservation), else `None` (`families.onshell_leg`).
pub fn onshell_leg(mask: u64, legs: usize) -> Option<usize> {
    let full = super::bounds::full_mask(legs)?;
    [mask & full, full ^ (mask & full)]
        .into_iter()
        .find(|&subset| subset != 0 && subset & (subset - 1) == 0)
        .map(|subset| subset.trailing_zeros() as usize)
}

/// One batch of points: exact kinematics, carrier inputs.
#[derive(Clone)]
pub struct V2Batch<T> {
    /// Per point, `4 × legs` all-incoming momentum components.
    pub momenta: Vec<Vec<Rational>>,
    /// Per point, `mu_R²`.
    pub scales: Vec<Rational>,
    /// Squared mass per plan mass id (its real part).
    pub masses: Vec<Rational>,
    /// The imaginary part of each squared plan mass (complex-mass-scheme
    /// pole masses, `M² - i M Γ`), or empty: every plan mass real.
    pub masses_imaginary: Vec<Rational>,
    /// Squared mass of each leg's external state (in leg order): the value
    /// of every invariant a single leg fixes on its mass shell (a single-leg
    /// arc or its complement), never the `p²` of the given momenta, which
    /// rounding leaves off shell (DESIGN §11.1, on-shell external
    /// invariants). `None` leaves a leg's invariants to the momenta (a mass
    /// that is no model parameter); empty: every invariant from the momenta
    /// (callers without external states, e.g. synthetic benchmark batches).
    pub leg_masses: Vec<Option<Rational>>,
    /// Model constants of the kernel terms.
    pub constants: Vec<Complex<T>>,
    /// Per point, the components of every block row, in plan order.
    pub block_rows: Vec<Vec<Complex<T>>>,
    /// Per point, Born components per (helicity row, component).
    pub born: Vec<Vec<Complex<T>>>,
}

impl<T: Carrier> V2Batch<T> {
    pub fn points(&self) -> usize {
        self.momenta.len()
    }

    /// Check every shape against the plan.
    pub fn validate(&self, plan: &LoopProgramV4) -> RusticolResult<()> {
        let points = self.points();
        let block = plan.block_rows.iter().sum::<usize>();
        let bad = |message: &str| Err(RusticolError::invalid_argument(message.to_string()));
        if points == 0 {
            return bad("a batch needs at least one point");
        }
        if self.scales.len() != points
            || self.block_rows.len() != points
            || self.born.len() != points
        {
            return bad("batch inputs disagree in their number of points");
        }
        if self.momenta.iter().any(|p| p.len() != 4 * plan.legs) {
            return bad("momenta need four components per leg");
        }
        if self.masses.len() != plan.masses || self.constants.len() != plan.constants {
            return bad("masses or kernel constants do not match the plan");
        }
        if !self.masses_imaginary.is_empty() && self.masses_imaginary.len() != plan.masses {
            return bad("imaginary parts of the masses do not match the plan");
        }
        if !self.leg_masses.is_empty() && self.leg_masses.len() != plan.legs {
            return bad("leg masses need one squared mass per leg");
        }
        if self.block_rows.iter().any(|rows| rows.len() != block) {
            return bad("block rows do not match the plan");
        }
        if self
            .born
            .iter()
            .any(|born| born.len() != plan.rows * plan.born_components)
        {
            return bad("Born components do not match the plan");
        }
        Ok(())
    }
}

// --------------------------------------------------------------- lane algebra

/// `out = a * b` on complex lane vectors.
#[inline(always)]
pub(super) fn cmul_into<T: Carrier, const L: usize>(out: &mut [T], a: &[T], b: &[T]) {
    let (a_re, a_im) = a[..2 * L].split_at(L);
    let (b_re, b_im) = b[..2 * L].split_at(L);
    let (o_re, o_im) = out[..2 * L].split_at_mut(L);
    for l in 0..L {
        o_re[l] = a_re[l].clone() * &b_re[l] - a_im[l].clone() * &b_im[l];
        o_im[l] = a_re[l].clone() * &b_im[l] + a_im[l].clone() * &b_re[l];
    }
}

/// `acc += a` on complex lane vectors.
#[inline(always)]
pub(super) fn cadd<T: Carrier, const L: usize>(acc: &mut [T], a: &[T]) {
    let acc = &mut acc[..2 * L];
    let a = &a[..2 * L];
    for l in 0..2 * L {
        acc[l] += &a[l];
    }
}

/// `acc += a * b` on complex lane vectors (no FMA contraction; bitwise
/// identical to [`cmul_into`] followed by [`cadd`]).
#[inline(always)]
fn cmac_into<T: Carrier, const L: usize>(acc: &mut [T], a: &[T], b: &[T]) {
    let (a_re, a_im) = a[..2 * L].split_at(L);
    let (b_re, b_im) = b[..2 * L].split_at(L);
    let (o_re, o_im) = acc[..2 * L].split_at_mut(L);
    for l in 0..L {
        let re = a_re[l].clone() * &b_re[l] - a_im[l].clone() * &b_im[l];
        let im = a_re[l].clone() * &b_im[l] + a_im[l].clone() * &b_re[l];
        o_re[l] += &re;
        o_im[l] += &im;
    }
}

// ------------------------------------------------------------------ chunk data

/// Exact invariants of one chunk, per distinct point: the summed incoming
/// momentum `p(mask)` and the invariant `s[mask]` of each leg subset in use.
/// A subset's momentum is its lowest leg added to the cached momentum of
/// the rest, so every subset costs one exact addition per component, once
/// per chunk, however many factors, closures and reduction lanes read it.
/// `s[mask]` is `p(mask)²`, except that a subset that is a single leg, or
/// whose complement is, takes that leg's squared mass from `onshell`
/// ([`V2Batch::leg_masses`]; empty: none).
struct ExactInvariants {
    /// Per distinct point, `4 × legs` momentum components.
    legs: Vec<Vec<Rational>>,
    momenta: Vec<HashMap<u64, [Rational; 4]>>,
    squares: Vec<HashMap<u64, Rational>>,
    /// Squared mass of each leg's external state (empty: none).
    onshell: Vec<Option<Rational>>,
}

impl ExactInvariants {
    fn momentum(&mut self, point: usize, mask: u64) -> [Rational; 4] {
        if mask == 0 {
            return std::array::from_fn(|_| Rational::from(0));
        }
        if let Some(found) = self.momenta[point].get(&mask) {
            return found.clone();
        }
        let leg = mask.trailing_zeros() as usize;
        let rest = self.momentum(point, mask & (mask - 1));
        let legs = &self.legs[point];
        let value: [Rational; 4] = std::array::from_fn(|mu| rest[mu].clone() + &legs[4 * leg + mu]);
        self.momenta[point].insert(mask, value.clone());
        value
    }

    fn square(&mut self, point: usize, mask: u64) -> Rational {
        if let Some(found) = self.squares[point].get(&mask) {
            return found.clone();
        }
        if let Some(Some(mass)) =
            onshell_leg(mask, self.onshell.len()).map(|leg| &self.onshell[leg])
        {
            return mass.clone();
        }
        let p = self.momentum(point, mask);
        let value = p[0].clone() * &p[0]
            - p[1].clone() * &p[1]
            - p[2].clone() * &p[2]
            - p[3].clone() * &p[3];
        self.squares[point].insert(mask, value.clone());
        value
    }
}

/// The exact kinematics of one point's family lanes (the lane rescue of
/// the executor, `loop_execution::v2`): per propagator its exact shift
/// `p(mask)` and the exact invariant matrix `s[a ^ b]`, as [`LaneData`]
/// casts them (a single-leg subset or complement on its leg's shell,
/// [`V2Batch::leg_masses`]). `legs` are the point's `4 × legs` incoming
/// components.
pub fn exact_kinematics(
    legs: &[Rational],
    onshell: &[Option<Rational>],
    masks: &[u64],
) -> (Vec<[Rational; 4]>, Vec<Rational>) {
    let mut exact = ExactInvariants {
        legs: vec![legs.to_vec()],
        momenta: vec![HashMap::new()],
        squares: vec![HashMap::new()],
        onshell: onshell.to_vec(),
    };
    let shifts = masks.iter().map(|&mask| exact.momentum(0, mask)).collect();
    let squares = masks
        .iter()
        .flat_map(|&a| masks.iter().map(move |&b| a ^ b))
        .map(|mask| exact.square(0, mask))
        .collect();
    (shifts, squares)
}

/// The exact rational of a carrier value (binary64, double-double: the sum
/// of its two parts, MPFR), `None` when it is not finite.
pub fn exact_value<T: Carrier>(value: &T) -> Option<Rational> {
    use symbolica::domains::float::{DoubleFloat, Float};
    let any = value as &dyn std::any::Any;
    if let Some(x) = any.downcast_ref::<f64>() {
        return Rational::try_from(*x).ok();
    }
    if let Some(x) = any.downcast_ref::<DoubleFloat>() {
        let parts = (*x).into_inner();
        let hi = Rational::try_from(parts.hi()).ok()?;
        let lo = Rational::try_from(parts.lo()).ok()?;
        return Some(&hi + &lo);
    }
    if let Some(x) = any.downcast_ref::<Float>() {
        return x.is_finite().then(|| x.to_rational());
    }
    None
}

/// The inputs of one chunk of `L` lanes as lane vectors.
pub struct LaneData<T, const L: usize> {
    /// Batch point of each lane (padded lanes repeat the last point).
    pub points: [usize; L],
    /// Number of real (unpadded) lanes.
    pub active: usize,
    pub zero: T,
    /// Distinct point of each lane (padded lanes share the last one).
    distinct: [usize; L],
    exact: std::sync::Mutex<ExactInvariants>,
    /// Exact `mu_R²` per lane.
    pub scales: Vec<Rational>,
    momentum: std::sync::Mutex<HashMap<u64, std::sync::Arc<Vec<T>>>>,
    square: std::sync::Mutex<HashMap<u64, std::sync::Arc<Vec<T>>>>,
    constants: Vec<Complex<T>>,
    /// Per block row, its components as lane vectors.
    block_rows: Vec<Vec<T>>,
    /// Per (helicity row, component), the Born component as a lane vector.
    pub born: Vec<T>,
}

impl<T: Carrier, const L: usize> LaneData<T, L> {
    /// Gather the lanes `points` (at most `L`) of `batch`; `zero` fixes the
    /// carrier precision.
    pub fn new(
        plan: &LoopProgramV4,
        batch: &V2Batch<T>,
        points: &[usize],
        zero: &T,
    ) -> RusticolResult<Self> {
        if points.is_empty() || points.len() > L {
            return Err(RusticolError::invalid_argument(
                "a chunk holds 1..=L points",
            ));
        }
        let last = *points.last().expect("non-empty");
        let lanes: [usize; L] = std::array::from_fn(|l| points.get(l).copied().unwrap_or(last));
        let v = lane_vector_len(L);
        let zero = zero.zero();
        let mut block_offsets = Vec::with_capacity(plan.block_rows.len());
        let mut offset = 0;
        for &dimension in &plan.block_rows {
            block_offsets.push(offset);
            offset += dimension;
        }
        let block_rows = (0..plan.block_rows.len())
            .map(|row| {
                let dimension = plan.block_rows[row];
                let mut out = vec![zero.clone(); dimension * v];
                for k in 0..dimension {
                    for (l, &point) in lanes.iter().enumerate() {
                        let z = &batch.block_rows[point][block_offsets[row] + k];
                        out[k * v + l] = z.re.clone();
                        out[k * v + L + l] = z.im.clone();
                    }
                }
                out
            })
            .collect();
        let width = plan.rows * plan.born_components;
        let mut born = vec![zero.clone(); width * v];
        for slot in 0..width {
            for (l, &point) in lanes.iter().enumerate() {
                let z = &batch.born[point][slot];
                born[slot * v + l] = z.re.clone();
                born[slot * v + L + l] = z.im.clone();
            }
        }
        let distinct = std::array::from_fn(|l| l.min(points.len() - 1));
        let exact = ExactInvariants {
            legs: points.iter().map(|&p| batch.momenta[p].clone()).collect(),
            momenta: vec![HashMap::new(); points.len()],
            squares: vec![HashMap::new(); points.len()],
            onshell: batch.leg_masses.clone(),
        };
        Ok(Self {
            points: lanes,
            active: points.len(),
            distinct,
            exact: std::sync::Mutex::new(exact),
            scales: lanes.iter().map(|&p| batch.scales[p].clone()).collect(),
            momentum: std::sync::Mutex::new(HashMap::new()),
            square: std::sync::Mutex::new(HashMap::new()),
            constants: batch.constants.clone(),
            block_rows,
            born,
            zero,
        })
    }

    pub fn cast(&self, value: &Rational) -> T {
        cast(&self.zero, value)
    }

    /// Exact summed incoming momentum of the legs in `mask` at `lane`.
    pub fn exact_momentum(&self, lane: usize, mask: u64) -> [Rational; 4] {
        self.exact
            .lock()
            .expect("exact invariants")
            .momentum(self.distinct[lane], mask)
    }

    /// The exact invariant `s[mask]` at `lane`: `p(mask)²`, or the squared
    /// mass of the leg whose mass shell fixes it ([`V2Batch::leg_masses`]).
    pub fn exact_square(&self, lane: usize, mask: u64) -> Rational {
        self.exact
            .lock()
            .expect("exact invariants")
            .square(self.distinct[lane], mask)
    }

    /// The momentum of `mask` as four complex lane vectors `[mu][re | im]`
    /// (exact sums cast once per distinct point, zero imaginary parts).
    pub fn momentum(&self, mask: u64) -> std::sync::Arc<Vec<T>> {
        if let Some(found) = self.momentum.lock().expect("momentum cache").get(&mask) {
            return found.clone();
        }
        let v = lane_vector_len(L);
        let mut out = vec![self.zero.clone(); 4 * v];
        for l in 0..L {
            let source = self.distinct[l];
            if source != l {
                for mu in 0..4 {
                    out[mu * v + l] = out[mu * v + source].clone();
                }
                continue;
            }
            let p = self.exact_momentum(l, mask);
            for mu in 0..4 {
                out[mu * v + l] = self.cast(&p[mu]);
            }
        }
        let out = std::sync::Arc::new(out);
        self.momentum
            .lock()
            .expect("momentum cache")
            .insert(mask, out.clone());
        out
    }

    /// The invariant `s[mask]` ([`Self::exact_square`]) as a real lane
    /// vector (exact values cast once per distinct point).
    pub fn square(&self, mask: u64) -> std::sync::Arc<Vec<T>> {
        if let Some(found) = self.square.lock().expect("square cache").get(&mask) {
            return found.clone();
        }
        let mut out = vec![self.zero.clone(); L];
        for l in 0..L {
            let source = self.distinct[l];
            out[l] = if source == l {
                self.cast(&self.exact_square(l, mask))
            } else {
                out[source].clone()
            };
        }
        let out = std::sync::Arc::new(out);
        self.square
            .lock()
            .expect("square cache")
            .insert(mask, out.clone());
        out
    }

    pub fn constant(&self, index: usize) -> &Complex<T> {
        &self.constants[index]
    }

    /// Component `k` of block row `row` as a lane vector.
    pub fn block_component(&self, row: usize, k: usize) -> &[T] {
        let v = lane_vector_len(L);
        &self.block_rows[row][k * v..][..v]
    }

    /// All components of block row `row` as consecutive lane vectors.
    pub fn block_row(&self, row: usize) -> &[T] {
        &self.block_rows[row]
    }
}

// ----------------------------------------------------------- chunk inputs

/// Lane values of one chunk built on demand per id (fused factors, split
/// vertex tensors or split block currents).
pub struct LaneStore<T> {
    values: Vec<Option<Vec<T>>>,
}

impl<T: Carrier> LaneStore<T> {
    pub fn new(len: usize) -> Self {
        Self {
            values: (0..len).map(|_| None).collect(),
        }
    }

    /// Build every value of `ids` that is not built yet (in parallel).
    pub fn build(&mut self, ids: &[usize], build: impl Fn(usize) -> Vec<T> + Sync) {
        use rayon::prelude::*;
        let missing: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&id| self.values[id].is_none())
            .collect();
        let built: Vec<(usize, Vec<T>)> = missing.par_iter().map(|&id| (id, build(id))).collect();
        for (id, values) in built {
            self.values[id] = Some(values);
        }
    }

    pub fn get(&self, id: usize) -> &[T] {
        self.values[id]
            .as_deref()
            .expect("lane input built before use")
    }

    /// Drop the values not in `keep` (sorted ascending).
    pub fn retain(&mut self, keep: &[usize]) {
        for (id, value) in self.values.iter_mut().enumerate() {
            if value.is_some() && keep.binary_search(&id).is_err() {
                *value = None;
            }
        }
    }

    /// Reals held by built values.
    pub fn reals(&self) -> usize {
        self.values.iter().flatten().map(Vec::len).sum()
    }

    /// Drop the values whose id `keep` refuses.
    pub fn retain_if(&mut self, keep: impl Fn(usize) -> bool) {
        for (id, value) in self.values.iter_mut().enumerate() {
            if value.is_some() && !keep(id) {
                *value = None;
            }
        }
    }

    /// The built ids not in `keep` (sorted ascending).
    fn built_except<'a>(&'a self, keep: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        self.values
            .iter()
            .enumerate()
            .filter(move |(id, value)| value.is_some() && keep.binary_search(id).is_err())
            .map(|(id, _)| id)
    }

    /// The ids of `ids` not built yet.
    fn unbuilt<'a>(&'a self, ids: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        ids.iter().copied().filter(|&id| self.values[id].is_none())
    }

    /// Drop one value; returns the reals it held.
    fn take(&mut self, id: usize) -> usize {
        self.values[id].take().map_or(0, |values| values.len())
    }
}

/// Ids of the chunk inputs a set of families reads, each sorted ascending.
#[derive(Clone, Debug, Default)]
pub struct Reads {
    pub factors: Vec<usize>,
    pub vertices: Vec<usize>,
    pub currents: Vec<usize>,
}

impl Reads {
    /// Everything the schedule-B steps of `families` read.
    pub fn of(plan: &LoopProgramV4, families: &[usize]) -> Self {
        Self::of_families(families.iter().map(|&f| &plan.families[f]))
    }

    /// Everything the schedule-B steps of `families` (plan families or
    /// their per-call pruned copies, `plan::LiveRows`) read.
    pub fn of_families<'a>(families: impl Iterator<Item = &'a Family> + Clone) -> Self {
        let union = |ids: fn(&Family) -> &[usize]| {
            let mut out: Vec<usize> = families
                .clone()
                .flat_map(|family| ids(family).iter().copied())
                .collect();
            out.sort_unstable();
            out.dedup();
            out
        };
        Self {
            factors: union(|f| &f.factors),
            vertices: union(|f| &f.vertices),
            currents: union(|f| &f.currents),
        }
    }
}

/// The lane inputs of one chunk: fused factors `X(J)` per (content, shift),
/// split vertex tensors per (vertex, shift) and split block currents per
/// (content, term).
pub struct ChunkInputs<T> {
    pub factors: LaneStore<T>,
    pub vertices: LaneStore<T>,
    pub currents: LaneStore<T>,
    /// The factor and current rows an evaluation's row liveness reads
    /// (`plan::LiveRows`; none: the plan's own `read_rows`).
    rows: Option<std::sync::Arc<ReadRows>>,
    /// The inputs the liveness stores compactly (`plan::CompactInputs`:
    /// the read rows only, densely; none: every input in full).
    compact: Option<std::sync::Arc<CompactInputs>>,
}

impl<T: Carrier> ChunkInputs<T> {
    pub fn new(plan: &LoopProgramV4) -> Self {
        Self {
            factors: LaneStore::new(plan.factors.len()),
            vertices: LaneStore::new(plan.vertex_instances.len()),
            currents: LaneStore::new(plan.currents.len()),
            rows: None,
            compact: None,
        }
    }

    /// The chunk inputs of an evaluation's row liveness: its read rows
    /// ([`Self::with_rows`]) and the inputs it stores compactly, which its
    /// row-pruned copies' links address by local row (`plan::LiveRows`).
    pub fn with_live(self, live: Option<&super::plan::LiveRows>) -> Self {
        let compact = live
            .map(|live| std::sync::Arc::clone(&live.compact))
            .filter(|compact| !compact.is_empty());
        let mut out = self.with_rows(live.map(|live| std::sync::Arc::clone(&live.read)));
        out.compact = compact;
        out
    }

    /// Build the factor and current rows `rows` reads only (an evaluation's
    /// row liveness, `plan::LiveRows::read`; the others stay zero).
    pub fn with_rows(mut self, rows: Option<std::sync::Arc<ReadRows>>) -> Self {
        self.rows = rows;
        self
    }

    /// Keep the inputs in `live`, then build those in `needed`.
    pub fn prepare<const L: usize>(
        &mut self,
        plan: &LoopProgramV4,
        data: &LaneData<T, L>,
        needed: &Reads,
        live: &Reads,
    ) {
        self.factors.retain(&live.factors);
        self.vertices.retain(&live.vertices);
        self.currents.retain(&live.currents);
        self.build_needed(plan, data, needed);
    }

    /// Build the inputs of `needed` not built yet.
    fn build_needed<const L: usize>(
        &mut self,
        plan: &LoopProgramV4,
        data: &LaneData<T, L>,
        needed: &Reads,
    ) {
        let read = self.rows.as_deref().or(plan.read_rows.as_ref());
        let compact = self.compact.as_deref();
        self.factors.build(&needed.factors, |id| {
            build_factor_in::<T, L>(plan, id, data, read, compact)
        });
        self.vertices
            .build(&needed.vertices, |id| build_vertex::<T, L>(plan, id, data));
        self.currents.build(&needed.currents, |id| {
            build_current_in::<T, L>(plan, id, data, read, compact)
        });
    }

    pub fn reals(&self) -> usize {
        self.factors.reals() + self.vertices.reals() + self.currents.reals()
    }

    /// `prepare` holding at most `budget` reals where it can (stores 0, 1,
    /// 2 = factors, vertices, currents): the inputs not `live(store, id)`
    /// are dropped, then live ones `needed` does not read, the one read
    /// again latest first (`next(store, id)`: the bucket chunk reading it
    /// next), until the inputs held and those `needed` builds fit. A dropped
    /// input is rebuilt when a later chunk reads it, by the same function of
    /// the same lane data, so values are bitwise those of an unbounded run.
    /// Returns the inputs dropped early.
    pub fn prepare_within<const L: usize>(
        &mut self,
        plan: &LoopProgramV4,
        data: &LaneData<T, L>,
        needed: &Reads,
        budget: usize,
        live: impl Fn(usize, usize) -> bool,
        next: impl Fn(usize, usize) -> usize,
    ) -> usize {
        self.factors.retain_if(|id| live(0, id));
        self.vertices.retain_if(|id| live(1, id));
        self.currents.retain_if(|id| live(2, id));
        let held = self.reals();
        let missing = if held > 0 && budget < usize::MAX {
            self.missing(plan, needed, L)
        } else {
            0
        };
        let mut dropped = 0;
        if held > 0 && held.saturating_add(missing) > budget {
            let mut evictable: Vec<(usize, usize, usize)> = Vec::new();
            for (store, (values, keep)) in [
                (&self.factors, &needed.factors),
                (&self.vertices, &needed.vertices),
                (&self.currents, &needed.currents),
            ]
            .into_iter()
            .enumerate()
            {
                evictable.extend(
                    values
                        .built_except(keep)
                        .map(|id| (next(store, id), store, id)),
                );
            }
            // Latest next read first; ties in store and id order.
            evictable.sort_unstable_by(|a, b| b.0.cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            let mut total = held + missing;
            for (_, store, id) in evictable {
                if total <= budget {
                    break;
                }
                let values = match store {
                    0 => &mut self.factors,
                    1 => &mut self.vertices,
                    _ => &mut self.currents,
                };
                total -= values.take(id);
                dropped += 1;
            }
        }
        self.build_needed(plan, data, needed);
        dropped
    }

    /// Reals the inputs of `needed` that are not built yet take on `lanes`
    /// lanes (the lengths `build_factor`, `build_vertex` and `build_current`
    /// give them).
    fn missing(&self, plan: &LoopProgramV4, needed: &Reads, lanes: usize) -> usize {
        let compact = self.compact.as_deref();
        let vectors = |store: usize| move |id: usize| input_vectors_in(plan, compact, store, id);
        let factors = self.factors.unbuilt(&needed.factors).map(vectors(0));
        let vertices = self.vertices.unbuilt(&needed.vertices).map(vectors(1));
        let currents = self.currents.unbuilt(&needed.currents).map(vectors(2));
        factors
            .chain(vertices)
            .chain(currents)
            .fold(0usize, usize::saturating_add)
            .saturating_mul(lane_vector_len(lanes))
    }
}

/// Lane vectors of chunk input `id` of `store` (0, 1, 2: fused factor,
/// split vertex tensor, split current): the lengths `build_factor`,
/// `build_vertex` and `build_current` give it, per lane vector.
pub fn input_vectors(plan: &LoopProgramV4, store: usize, id: usize) -> usize {
    input_vectors_in(plan, None, store, id)
}

/// [`input_vectors`] in the layouts of `compact` (an evaluation's row
/// liveness, `plan::CompactInputs`: a compact input holds its read rows
/// only; none: every input in full).
pub fn input_vectors_in(
    plan: &LoopProgramV4,
    compact: Option<&CompactInputs>,
    store: usize,
    id: usize,
) -> usize {
    match store {
        0 => {
            let content = &plan.contents[plan.factors[id].0];
            let rows = compact
                .and_then(|compact| compact.factors[id])
                .map_or(content.rows, |rows| rows as usize);
            rows.saturating_mul(content.factor_row())
        }
        1 => plan.vertices[plan.vertex_instances[id].0].entries.len(),
        _ => {
            let (content, term) = plan.currents[id];
            let term = &plan.contents[content].terms[term];
            let rows = compact
                .and_then(|compact| compact.currents[id])
                .map_or(term.rows.len(), |rows| rows as usize);
            rows.saturating_mul(term.width())
        }
    }
}

/// Lane vector of one kernel input: loop momentum at the frame shift, a
/// slot's block momentum or block-current component, or `None` for a
/// parameter (folded into the kernel constants).
fn kernel_input<'a, T: Carrier, const L: usize>(
    input: KernelInput,
    loop_momentum: &'a [T],
    slot_momenta: &'a [std::sync::Arc<Vec<T>>],
    blocks: Option<&[u32]>,
    data: &'a LaneData<T, L>,
) -> Option<&'a [T]> {
    let v = lane_vector_len(L);
    match input {
        KernelInput::Loop(mu) => Some(&loop_momentum[mu * v..][..v]),
        KernelInput::Current { slot, component } => {
            Some(data.block_component(blocks.expect("block rows")[slot] as usize, component))
        }
        KernelInput::Momentum { slot, mu } => Some(&slot_momenta[slot][mu * v..][..v]),
        KernelInput::Parameter => None,
    }
}

#[inline(always)]
fn eval_vertex_bindings_body<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    vertex: &super::plan::Vertex,
    loop_momentum: &[T],
    slot_momenta: &[std::sync::Arc<Vec<T>>],
    data: &LaneData<T, L>,
    scratch: &mut Scratch<T>,
    out: &mut [T],
) {
    let v = lane_vector_len(L);
    let mut inputs: Vec<Option<&[T]>> = Vec::new();
    for binding in &vertex.bindings {
        let kernel = &plan.kernels[binding.kernel];
        inputs.clear();
        inputs.extend(
            binding
                .inputs
                .iter()
                .map(|&i| kernel_input(i, loop_momentum, slot_momenta, None, data)),
        );
        for (terms, &entry) in kernel.outputs.iter().zip(&binding.entries) {
            scratch.evaluate::<L>(terms, &inputs, data);
            cadd::<T, L>(&mut out[entry * v..][..v], &scratch.total);
        }
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn eval_vertex_bindings<T: Carrier, const L: usize>(
        plan: &LoopProgramV4,
        vertex: &super::plan::Vertex,
        loop_momentum: &[T],
        slot_momenta: &[std::sync::Arc<Vec<T>>],
        data: &LaneData<T, L>,
        scratch: &mut Scratch<T>,
        out: &mut [T],
    ) => eval_vertex_bindings_body;
}

/// `V` of vertex `vertex` at frame shift `shift`: one lane vector per vertex
/// entry, the sum of its kernels' outputs.
fn vertex_values<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    vertex: usize,
    shift: u64,
    data: &LaneData<T, L>,
    scratch: &mut Scratch<T>,
) -> Vec<T> {
    let vertex = &plan.vertices[vertex];
    let v = lane_vector_len(L);
    let loop_momentum = data.momentum(shift);
    let slot_momenta: Vec<_> = vertex
        .slots
        .iter()
        .map(|&mask| data.momentum(mask))
        .collect();
    let mut out = vec![data.zero.clone(); vertex.entries.len() * v];
    eval_vertex_bindings::<T, L>(
        plan,
        vertex,
        &loop_momentum,
        &slot_momenta,
        data,
        scratch,
        &mut out,
    );
    out
}

/// Vertex instance `id` of the plan (split form).
pub fn build_vertex<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    id: usize,
    data: &LaneData<T, L>,
) -> Vec<T> {
    let (vertex, shift) = plan.vertex_instances[id];
    let mut scratch = Scratch::<T>::new(&data.zero, lane_vector_len(L));
    vertex_values(plan, vertex, shift, data, &mut scratch)
}

#[inline(always)]
fn build_current_rows_body<T: Carrier, const L: usize>(
    term: &super::plan::ContentTerm,
    data: &LaneData<T, L>,
    read: Option<&[bool]>,
    local: Option<&[u32]>,
    out: &mut [T],
) {
    let v = lane_vector_len(L);
    let row_len = term.width() * v;
    let mut head = if term.dimensions.len() > 1 {
        vec![data.zero.clone(); v]
    } else {
        Vec::new()
    };
    for (k, (_row, blocks)) in term.rows.iter().enumerate() {
        if read.is_some_and(|read| !read[k]) {
            continue;
        }
        let at = local.map_or(k, |local| local[k] as usize);
        let target = &mut out[at * row_len..][..row_len];
        block_components_body::<T, L>(term, blocks, data, target, &mut head);
    }
}

dispatched! {
    fn build_current_rows<T: Carrier, const L: usize>(
        term: &super::plan::ContentTerm,
        data: &LaneData<T, L>,
        read: Option<&[bool]>,
        local: Option<&[u32]>,
        out: &mut [T],
    ) => build_current_rows_body;
}

/// Split current `id` of the plan: per term row, the `width` products `J[ν]`
/// of the slots' block components; the rows `read` reads only (the plan's
/// or a call's live rows; none: every row).
pub fn build_current<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    id: usize,
    data: &LaneData<T, L>,
    read: Option<&ReadRows>,
) -> Vec<T> {
    build_current_in::<T, L>(plan, id, data, read, None)
}

/// [`build_current`] in the layout of `compact`: a compact current holds the
/// term rows `read` flags only, densely in ascending order (the same
/// products per row).
pub fn build_current_in<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    id: usize,
    data: &LaneData<T, L>,
    read: Option<&ReadRows>,
    compact: Option<&CompactInputs>,
) -> Vec<T> {
    let (content, term) = plan.currents[id];
    let term = &plan.contents[content].terms[term];
    let v = lane_vector_len(L);
    let row_len = term.width() * v;
    // The rows schedule B reads (all without the live-row pruning).
    let read = read.map(|rows| rows.currents[id].as_slice());
    let local = compact_rows(
        read,
        compact.and_then(|compact| compact.currents[id]),
        compact.and_then(|compact| compact.current_rows.get(id)?.as_deref()),
    );
    let rows = local.as_ref().map_or(term.rows.len(), |(_, kept)| *kept);
    let mut out = vec![data.zero.clone(); slab_len(rows, row_len)];
    let local = local.as_ref().map(|(local, _)| &**local);
    build_current_rows::<T, L>(term, data, read, local, &mut out);
    out
}

/// The local row of each read row of a compact input (`kept` rows of the
/// `read` ones; `formed`: the [`CompactInputs`]' map of them, if formed)
/// and their count, or `None` for the full layout. A compact input is
/// always built on its read rows.
fn compact_rows<'a>(
    read: Option<&[bool]>,
    kept: Option<u32>,
    formed: Option<&'a [u32]>,
) -> Option<(std::borrow::Cow<'a, [u32]>, usize)> {
    let kept = kept? as usize;
    let read = read.expect("a compact input has its read rows");
    debug_assert_eq!(read.iter().filter(|&&r| r).count(), kept);
    let local = match formed {
        Some(local) => {
            debug_assert_eq!(local, CompactInputs::local_rows(read).as_slice());
            std::borrow::Cow::Borrowed(local)
        }
        None => std::borrow::Cow::Owned(CompactInputs::local_rows(read)),
    };
    Some((local, kept))
}

/// Reals of `rows` rows of `row_len` reals (checked).
fn slab_len(rows: usize, row_len: usize) -> usize {
    rows.checked_mul(row_len)
        .expect("a chunk input slab exceeds the address space")
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn contract_split_factor_term_body<T: Carrier, const L: usize>(
    term: &super::plan::ContentTerm,
    entries: &[super::plan::VertexEntry],
    fused: &[usize],
    values: &[T],
    data: &LaneData<T, L>,
    read: Option<&[bool]>,
    local: Option<&[u32]>,
    row_len: usize,
    out: &mut [T],
) {
    let v = lane_vector_len(L);
    let reads = |row: usize| read.is_none_or(|read| read[row]);
    let at = |row: usize| local.map_or(row, |local| local[row] as usize);
    if term.dimensions.len() == 1 {
        let width_len = term.dimensions[0] * v;
        for (row, blocks) in term.rows.iter().filter(|&(row, _)| reads(row)) {
            let comps = &data.block_row(blocks[0] as usize)[..width_len];
            let target = &mut out[at(row) * row_len..][..row_len];
            for (e, (&(_b, nu, _bp, _exponents), &f)) in entries.iter().zip(fused).enumerate() {
                cmac_into::<T, L>(
                    &mut target[f * v..][..v],
                    &values[e * v..][..v],
                    &comps[nu * v..][..v],
                );
            }
        }
        return;
    }
    let mut components = vec![data.zero.clone(); term.width() * v];
    let mut head = vec![data.zero.clone(); v];
    for (row, blocks) in term.rows.iter().filter(|&(row, _)| reads(row)) {
        block_components_body::<T, L>(term, blocks, data, &mut components, &mut head);
        let target = &mut out[at(row) * row_len..][..row_len];
        for (e, (&(_b, nu, _bp, _exponents), &f)) in entries.iter().zip(fused).enumerate() {
            cmac_into::<T, L>(
                &mut target[f * v..][..v],
                &values[e * v..][..v],
                &components[nu * v..][..v],
            );
        }
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn contract_split_factor_term<T: Carrier, const L: usize>(
        term: &super::plan::ContentTerm,
        entries: &[super::plan::VertexEntry],
        fused: &[usize],
        values: &[T],
        data: &LaneData<T, L>,
        read: Option<&[bool]>,
        local: Option<&[u32]>,
        row_len: usize,
        out: &mut [T],
    ) => contract_split_factor_term_body;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_fused_factor_term_body<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    term: &super::plan::ContentTerm,
    loop_momentum: &[T],
    slot_momenta: &[std::sync::Arc<Vec<T>>],
    data: &LaneData<T, L>,
    read: Option<&[bool]>,
    local: Option<&[u32]>,
    row_len: usize,
    scratch: &mut Scratch<T>,
    out: &mut [T],
) {
    let v = lane_vector_len(L);
    let reads = |row: usize| read.is_none_or(|read| read[row]);
    let mut inputs: Vec<Option<&[T]>> = Vec::new();
    for (row, blocks) in term.rows.iter().filter(|&(row, _)| reads(row)) {
        let at = local.map_or(row, |local| local[row] as usize);
        let target = &mut out[at * row_len..][..row_len];
        for binding in &term.bindings {
            let kernel = &plan.kernels[binding.kernel];
            inputs.clear();
            inputs.extend(
                binding
                    .inputs
                    .iter()
                    .map(|&i| kernel_input(i, loop_momentum, slot_momenta, Some(blocks), data)),
            );
            for (terms, &entry) in kernel.outputs.iter().zip(&binding.entries) {
                scratch.evaluate::<L>(terms, &inputs, data);
                cadd::<T, L>(&mut target[entry * v..][..v], &scratch.total);
            }
        }
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn eval_fused_factor_term<T: Carrier, const L: usize>(
        plan: &LoopProgramV4,
        term: &super::plan::ContentTerm,
        loop_momentum: &[T],
        slot_momenta: &[std::sync::Arc<Vec<T>>],
        data: &LaneData<T, L>,
        read: Option<&[bool]>,
        local: Option<&[u32]>,
        row_len: usize,
        scratch: &mut Scratch<T>,
        out: &mut [T],
    ) => eval_fused_factor_term_body;
}

/// `X(J)` of factor `id`: per content row, one lane vector per fused entry.
///
/// A routing term with a split vertex evaluates the vertex tensor `V[e]`
/// once (loop shift and block momenta only) and contracts it with each
/// row's block components, `X[row][fused(e)] += V[e] J[row][ν(e)]`; a term
/// without one evaluates its fused kernels per row. Both are the same
/// polynomial (the reference executor's fused and split forms agree
/// exactly).
pub fn build_factor<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    id: usize,
    data: &LaneData<T, L>,
    read: Option<&ReadRows>,
) -> Vec<T> {
    build_factor_in::<T, L>(plan, id, data, read, None)
}

/// [`build_factor`] in the layout of `compact`: a compact factor holds the
/// content rows `read` flags only, densely in ascending order, each formed
/// by the same terms in the same order (several terms may add into one
/// content row).
pub fn build_factor_in<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    id: usize,
    data: &LaneData<T, L>,
    read: Option<&ReadRows>,
    compact: Option<&CompactInputs>,
) -> Vec<T> {
    let (content_index, shift) = plan.factors[id];
    let read = read.map(|rows| rows.factors[id].as_slice());
    let local = compact_rows(
        read,
        compact.and_then(|compact| compact.factors[id]),
        compact.and_then(|compact| compact.factor_rows.get(id)?.as_deref()),
    );
    build_factor_of::<T, L>(plan, content_index, shift, data, read, local)
}

/// Build the fused factor `X(J)` for `(content_index, shift)` directly
/// (independent of whether `(content_index, shift)` appears in `plan.factors`
/// or only in a split step's `(part.content, group.shift)`).
fn build_factor_of<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    content_index: usize,
    shift: u64,
    data: &LaneData<T, L>,
    read: Option<&[bool]>,
    local: Option<(std::borrow::Cow<'_, [u32]>, usize)>,
) -> Vec<T> {
    let content = &plan.contents[content_index];
    let v = lane_vector_len(L);
    let row_len = content.factor_row() * v;
    let rows = local.as_ref().map_or(content.rows, |(_, kept)| *kept);
    let mut out = vec![data.zero.clone(); slab_len(rows, row_len)];
    let local = local.as_ref().map(|(local, _)| &**local);
    let loop_momentum = data.momentum(shift);
    let mut scratch = Scratch::<T>::new(&data.zero, v);
    // The content rows schedule B reads (all without the live-row pruning):
    // the others stay zero.
    let reads = |row: usize| read.is_none_or(|read| read[row]);
    for term in &content.terms {
        if let Some(split) = &term.vertex {
            if !term.rows.iter().any(|(row, _)| reads(row)) {
                continue;
            }
            let vertex = &plan.vertices[split.id];
            let values = vertex_values(plan, split.id, shift, data, &mut scratch);
            contract_split_factor_term::<T, L>(
                term,
                &vertex.entries,
                &split.fused,
                &values,
                data,
                read,
                local,
                row_len,
                &mut out,
            );
            continue;
        }
        if !term.rows.iter().any(|(row, _)| reads(row)) {
            continue;
        }
        let slot_momenta: Vec<_> = term.slots.iter().map(|&mask| data.momentum(mask)).collect();
        eval_fused_factor_term::<T, L>(
            plan,
            term,
            &loop_momentum,
            &slot_momenta,
            data,
            read,
            local,
            row_len,
            &mut scratch,
            &mut out,
        );
    }
    out
}

/// `J[nu]`: the products of the slots' block components of one row, flat
/// over the slots with the first slot slowest.
#[inline(always)]
fn block_components_body<T: Carrier, const L: usize>(
    term: &super::plan::ContentTerm,
    blocks: &[u32],
    data: &LaneData<T, L>,
    out: &mut [T],
    head: &mut [T],
) {
    let v = lane_vector_len(L);
    if term.dimensions.is_empty() {
        for x in &mut out[..L] {
            *x = data.zero.one();
        }
        for x in &mut out[L..v] {
            *x = data.zero.clone();
        }
        return;
    }
    let d0 = term.dimensions[0];
    let first_row = &data.block_row(blocks[0] as usize)[..d0 * v];
    out[..d0 * v].clone_from_slice(first_row);
    let mut filled = d0;
    for (slot, &dimension) in term.dimensions.iter().enumerate().skip(1) {
        let block_id = blocks[slot] as usize;
        // Expand in place from the back: nu = previous * dimension + k.
        for previous in (0..filled).rev() {
            head[..v].clone_from_slice(&out[previous * v..][..v]);
            for k in (0..dimension).rev() {
                let dst_off = (previous * dimension + k) * v;
                cmul_into::<T, L>(
                    &mut out[dst_off..dst_off + v],
                    &head[..v],
                    data.block_component(block_id, k),
                );
            }
        }
        filled *= dimension;
    }
}

/// Work vectors of the factor builder.
struct Scratch<T> {
    value: Vec<T>,
    product: Vec<T>,
    total: Vec<T>,
}

impl<T: Carrier> Scratch<T> {
    fn new(zero: &T, v: usize) -> Self {
        Self {
            value: vec![zero.clone(); v],
            product: vec![zero.clone(); v],
            total: vec![zero.clone(); v],
        }
    }

    #[inline(always)]
    fn total_clear(&mut self, zero: &T) {
        for x in &mut self.total {
            *x = zero.clone();
        }
    }

    #[inline(always)]
    fn value_set(&mut self, constant: &Complex<T>) {
        let half = self.value.len() / 2;
        for l in 0..half {
            self.value[l] = constant.re.clone();
            self.value[half + l] = constant.im.clone();
        }
    }

    #[inline(always)]
    fn value_mul<const L: usize>(&mut self, factor: &[T]) {
        cmul_into::<T, L>(&mut self.product, &self.value, factor);
        std::mem::swap(&mut self.value, &mut self.product);
    }

    #[inline(always)]
    fn total_add<const L: usize>(&mut self) {
        cadd::<T, L>(&mut self.total, &self.value);
    }

    /// `total = Σ_terms constant Π input^power` (the reference executor's
    /// `ExactKernel.evaluate` order).
    #[inline(always)]
    fn evaluate<const L: usize>(
        &mut self,
        terms: &[super::plan::KernelTerm],
        inputs: &[Option<&[T]>],
        data: &LaneData<T, L>,
    ) {
        self.total_clear(&data.zero);
        for term in terms {
            self.value_set(data.constant(term.constant));
            for &(position, power) in &term.monomial {
                let factor = inputs[position].expect("parameter in a monomial");
                for _ in 0..power {
                    self.value_mul::<L>(factor);
                }
            }
            self.total_add::<L>();
        }
    }
}

// ----------------------------------------------------------------------- pool

/// Reused object buffers of family walks, with the peak of live reals of the
/// current walk ([`Self::begin`]). A buffer is handed out zeroed; a pool kept
/// across family walks and chunks (one per worker thread of a call,
/// [`Workspaces`]; lit-dress lever E) hands out the buffers it holds again
/// instead of allocating and freeing them per walk, whose page faults (the
/// allocator returning freed memory to the system and faulting it in again)
/// made the dressing time of an executor depend on its allocator state.
pub struct Pool<T> {
    free: Vec<Vec<T>>,
    zero: T,
    live: usize,
    pub peak: usize,
}

impl<T: Carrier> Pool<T> {
    pub fn new(zero: &T) -> Self {
        Self {
            free: Vec::new(),
            zero: zero.zero(),
            live: 0,
            peak: 0,
        }
    }

    /// Start a family walk: its peak of live reals starts from what is live.
    pub fn begin(&mut self) {
        self.peak = self.live;
    }

    /// A zeroed buffer of `len` reals: the held buffer of the smallest
    /// capacity that fits (never reallocated), else a new one.
    pub fn take(&mut self, len: usize) -> Vec<T> {
        self.take_with(len, |held| clear(held))
    }

    /// A buffer of `len` reals, `row` reals per row, of which only the rows
    /// `written` flags are zeroed (the others hold any values: no link reads
    /// them, [`written_rows`]); a held buffer of the smallest capacity that
    /// fits, else a new (zero) one.
    pub fn take_rows(&mut self, len: usize, row: usize, written: &[bool]) -> Vec<T> {
        self.take_with(len, |held| {
            for (r, values) in held.chunks_mut(row.max(1)).enumerate() {
                if written.get(r).copied().unwrap_or(true) {
                    clear(values);
                }
            }
        })
    }

    /// A buffer of `len` reals without zeroing a reused held buffer: the
    /// caller overwrites every element that any later step reads.
    pub fn take_unzeroed(&mut self, len: usize) -> Vec<T> {
        self.take_with(len, |_| {})
    }

    /// A buffer of `len` reals: the held buffer of the smallest capacity
    /// that fits (never reallocated), its held values (up to `len`) given
    /// to `zero` and the rest zero, else a new zero one.
    fn take_with(&mut self, len: usize, zero: impl FnOnce(&mut [T])) -> Vec<T> {
        let held = self.checkout(len);
        Self::form(held, len, &self.zero, zero)
    }

    /// [`Self::take`] in two halves, for a pool shared between workers:
    /// under its lock, the held buffer of the smallest capacity that fits
    /// (`None`: none does), its values as they are, `len` reals counted
    /// live; then, with the lock released, [`Self::zeroed`] of it.
    pub fn checkout(&mut self, len: usize) -> Option<Vec<T>> {
        let fit = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.capacity() >= len)
            .min_by_key(|(_, buffer)| buffer.capacity())
            .map(|(index, _)| index);
        self.live += len;
        self.peak = self.peak.max(self.live);
        fit.map(|index| self.free.swap_remove(index))
    }

    /// The zero buffer of `len` reals [`Self::take`] hands out, formed from
    /// a [`Self::checkout`]'s `held` buffer (`zero`: the pool's
    /// [`Self::zero`]).
    pub fn zeroed(held: Option<Vec<T>>, len: usize, zero: &T) -> Vec<T> {
        Self::form(held, len, zero, |held| clear(held))
    }

    fn form(held: Option<Vec<T>>, len: usize, zero: &T, clear: impl FnOnce(&mut [T])) -> Vec<T> {
        match held {
            Some(mut buffer) => {
                buffer.truncate(len);
                clear(&mut buffer);
                buffer.resize(len, zero.clone());
                buffer
            }
            None => vec![zero.clone(); len],
        }
    }

    /// The zero of the pool's buffers.
    pub fn zero(&self) -> &T {
        &self.zero
    }

    pub fn give(&mut self, buffer: Vec<T>) {
        self.live -= buffer.len();
        self.free.push(buffer);
    }

    /// Reals of the buffers handed out and not given back.
    pub fn live(&self) -> usize {
        self.live
    }

    /// Drop held buffers, largest first, until those kept hold at most
    /// `reals` (bounded retention between walks; a later walk allocates
    /// what it needs again).
    pub fn trim(&mut self, reals: usize) {
        let mut held: usize = self.free.iter().map(Vec::capacity).sum();
        if held <= reals {
            return;
        }
        self.free.sort_unstable_by_key(Vec::capacity);
        while held > reals {
            let Some(buffer) = self.free.pop() else {
                break;
            };
            held -= buffer.capacity();
        }
    }

    /// Reals the held buffers can store.
    pub fn held(&self) -> usize {
        self.free.iter().map(Vec::capacity).sum()
    }
}

/// The reals a worker's object pool keeps between family walks (Wave B
/// §3.4: bounded retention): 2^27 reals, 1 GiB of binary64.
pub const RETAINED_POOL_REALS: usize = 1 << 27;

/// The bytes a worker's scratch vector keeps between walks; a larger one
/// (an exceptional walk) is released after use.
pub const RETAINED_SCRATCH_BYTES: usize = 8 << 20;

/// The owned scratch of one worker's family walks (Wave B §3.4): its
/// open-object [`Pool`] and the walk's index and accumulator buffers, kept
/// across the walks of an evaluation instead of allocated per walk.
/// Borrowed views (`FusedTerm`, `SeededSplitPart`, the evaluator slices)
/// stay walk-local. Every walk starts from the same logical state: empty
/// lists, `row_to_slot` all `u32::MAX` (a walk resets the entries it sets),
/// no step output held. A walk that fails gives every buffer it holds back
/// to the pool before it returns ([`Self::end_walk`] the step outputs still
/// held), so its live reals return to their value at the walk's start. A
/// walk that never ends (a panic) leaves the scratch dirty, and the next
/// walk resets it whole ([`Self::begin_walk`]): the buffers the panic
/// dropped are no longer counted live.
pub struct WorkerScratch<T> {
    pub objects: Pool<T>,
    pub(super) outputs: Vec<Option<Vec<T>>>,
    pub(super) weights: Vec<T>,
    pub(super) row_to_slot: Vec<u32>,
    pub(super) starts: Vec<u32>,
    pub(super) write_pos: Vec<u32>,
    pub(super) split_entries: Vec<SplitRowEntry>,
    pub(super) fused_rows: Vec<u32>,
    pub(super) fused_links: Vec<(u32, u32)>,
    pub(super) unpacked: Vec<RowLink>,
    pub(super) need_zero: Vec<bool>,
    pub(super) t_row: Vec<T>,
    pub(super) t_seeded: Vec<T>,
    pub(super) parts_by_group: Vec<Vec<(usize, usize)>>,
    /// A walk began and has not ended through [`Self::end_walk`].
    dirty: bool,
    /// The pool's live reals when the current walk began: every buffer a
    /// walk takes is given back or dropped by its end.
    base: usize,
    /// Walks begun on this scratch (diagnostics and tests).
    walks: usize,
}

impl<T: Carrier> WorkerScratch<T> {
    pub fn new(zero: &T) -> Self {
        Self {
            objects: Pool::new(zero),
            outputs: Vec::new(),
            weights: Vec::new(),
            row_to_slot: Vec::new(),
            starts: Vec::new(),
            write_pos: Vec::new(),
            split_entries: Vec::new(),
            fused_rows: Vec::new(),
            fused_links: Vec::new(),
            unpacked: Vec::new(),
            need_zero: Vec::new(),
            t_row: Vec::new(),
            t_seeded: Vec::new(),
            parts_by_group: Vec::new(),
            dirty: false,
            base: 0,
            walks: 0,
        }
    }

    /// Start a walk of `steps` steps: a scratch an earlier walk left dirty
    /// is reset whole first; the step outputs start empty.
    pub(super) fn begin_walk(&mut self, steps: usize) {
        if self.dirty {
            self.reset();
        }
        self.dirty = true;
        self.walks += 1;
        self.base = self.objects.live;
        self.objects.begin();
        self.outputs.clear();
        self.outputs.resize_with(steps, || None);
        self.weights.clear();
    }

    /// End a walk: the outputs still held go back to the pool, the
    /// row map is reset whole after a walk that failed (it may have stopped
    /// between setting and resetting entries), and buffers beyond the
    /// retention bounds are released. Every buffer the walk took is then
    /// back in the pool: its live reals are those at its start.
    pub(super) fn end_walk(&mut self, completed: bool) {
        for out in self.outputs.drain(..).flatten() {
            self.objects.give(out);
        }
        if !completed {
            self.row_to_slot.fill(u32::MAX);
        }
        debug_assert_eq!(
            self.objects.live, self.base,
            "a family walk gives back every buffer it takes"
        );
        self.release_oversized();
        self.dirty = false;
    }

    /// Back to the logical start state (after a walk that never ended):
    /// the step outputs still held go back to the pool, and the buffers the
    /// walk dropped (unwinding) are no longer counted live.
    fn reset(&mut self) {
        for out in self.outputs.drain(..).flatten() {
            self.objects.give(out);
        }
        self.objects.live = self.base;
        self.row_to_slot.fill(u32::MAX);
        self.starts.clear();
        self.write_pos.clear();
        self.split_entries.clear();
        self.fused_rows.clear();
        self.fused_links.clear();
        self.unpacked.clear();
        self.need_zero.clear();
        for parts in &mut self.parts_by_group {
            parts.clear();
        }
        self.dirty = false;
    }

    fn release_oversized(&mut self) {
        fn bounded<X>(values: &mut Vec<X>) {
            if values.capacity() * std::mem::size_of::<X>().max(1) > RETAINED_SCRATCH_BYTES {
                *values = Vec::new();
            }
        }
        bounded(&mut self.weights);
        bounded(&mut self.row_to_slot);
        bounded(&mut self.starts);
        bounded(&mut self.write_pos);
        bounded(&mut self.split_entries);
        bounded(&mut self.fused_rows);
        bounded(&mut self.fused_links);
        bounded(&mut self.unpacked);
        bounded(&mut self.need_zero);
        bounded(&mut self.t_row);
        bounded(&mut self.t_seeded);
        if self.parts_by_group.len() > 4096 {
            self.parts_by_group = Vec::new();
        }
        self.parts_by_group.iter_mut().for_each(bounded);
        self.objects.trim(RETAINED_POOL_REALS);
    }

    /// Walks begun on this scratch.
    pub fn walks(&self) -> usize {
        self.walks
    }

    /// Whether a walk began and did not end (an early exit).
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Per step of `family`, the object rows its fused links write, where every
/// link that reads the step's output reads one of them (`None`: the step's
/// whole output is zeroed). A row-pruned copy (`plan/live.rs`) writes and
/// reads the rows of the kept Born rows only, so a selection zeroes those
/// (lit-dress, the run-time helicity selection); the rows no link writes
/// are never read.
pub fn written_rows(family: &super::plan::Family, columns: usize) -> Vec<Option<Vec<bool>>> {
    let steps = &family.steps;
    let mut written: Vec<Option<Vec<bool>>> = steps
        .iter()
        .map(|step| {
            step.trace.is_none().then(|| {
                let mut rows = vec![false; step.object_rows(columns)];
                match &step.split {
                    None => {
                        for link in step.edges.iter().flat_map(|edge| &edge.links) {
                            if let Some(row) = rows.get_mut(link.output as usize) {
                                *row = true;
                            }
                        }
                    }
                    Some(split) => {
                        for &target in split.groups.iter().flat_map(|g| &g.targets) {
                            if let Some(row) = rows.get_mut(target as usize) {
                                *row = true;
                            }
                        }
                    }
                }
                rows
            })
        })
        .collect();
    // A consumer link reading a row no link writes keeps its source whole.
    let mut whole = vec![false; steps.len()];
    for step in steps {
        for (e, edge) in step.edges.iter().enumerate() {
            let super::plan::Source::Step(child) = edge.source else {
                continue;
            };
            let Some(rows) = &written[child] else {
                continue;
            };
            let reads_unwritten = |input: u32| !rows.get(input as usize).copied().unwrap_or(false);
            whole[child] |= match &step.split {
                None => edge.links.iter().any(|link| reads_unwritten(link.input)),
                Some(split) => split.parts[e]
                    .iter()
                    .flat_map(|part| part.links.iter())
                    .any(|link| reads_unwritten(link.input)),
            };
        }
    }
    for (rows, whole) in written.iter_mut().zip(whole) {
        if whole {
            *rows = None;
        }
    }
    written
}

/// The buffer pools of one evaluation (lit-dress lever E): per worker thread
/// of the executor's pool its [`WorkerScratch`] (open-object [`Pool`] and
/// walk buffers, Wave B §3.4), and one pool of family accumulator buffers,
/// kept across the family walks and chunks of the call (their sizes follow
/// the plan; freed with the call).
pub struct Workspaces<T> {
    objects: Vec<std::sync::Mutex<WorkerScratch<T>>>,
    pub numerators: std::sync::Mutex<Pool<T>>,
    zero: T,
}

impl<T: Carrier> Workspaces<T> {
    pub fn new(threads: usize, zero: &T) -> Self {
        Self {
            objects: (0..threads.max(1))
                .map(|_| std::sync::Mutex::new(WorkerScratch::new(zero)))
                .collect(),
            numerators: std::sync::Mutex::new(Pool::new(zero)),
            zero: zero.zero(),
        }
    }

    /// The scratch of the calling worker thread (the first one off the
    /// executor's pool), or a scratch of its own where that one is in use
    /// (nested Rayon execution: a walk never waits for another). A scratch
    /// whose last walk panicked (its mutex poisoned) is taken as it is: it
    /// is dirty, so the next walk resets it ([`WorkerScratch::begin_walk`]).
    pub fn objects(&self) -> Objects<'_, T> {
        let index = rayon::current_thread_index().unwrap_or(0) % self.objects.len();
        match self.objects[index].try_lock() {
            Ok(guard) => Objects::Shared(guard),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                Objects::Shared(poisoned.into_inner())
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                Objects::Own(Box::new(WorkerScratch::new(&self.zero)))
            }
        }
    }

    /// The walks begun on the shared worker scratches.
    pub fn walks(&self) -> usize {
        self.objects
            .iter()
            .map(|scratch| {
                scratch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .walks()
            })
            .sum()
    }
}

/// A family walk's worker scratch ([`Workspaces::objects`]).
pub enum Objects<'a, T> {
    Shared(std::sync::MutexGuard<'a, WorkerScratch<T>>),
    Own(Box<WorkerScratch<T>>),
}

impl<T> std::ops::Deref for Objects<'_, T> {
    type Target = WorkerScratch<T>;
    fn deref(&self) -> &WorkerScratch<T> {
        match self {
            Self::Shared(guard) => guard,
            Self::Own(scratch) => scratch,
        }
    }
}

impl<T> std::ops::DerefMut for Objects<'_, T> {
    fn deref_mut(&mut self) -> &mut WorkerScratch<T> {
        match self {
            Self::Shared(guard) => guard,
            Self::Own(scratch) => scratch,
        }
    }
}

// --------------------------------------------------------------------- steps

/// One dressing edge: `output += input · X(J)` over the edge's row links.
///
/// `seeded` inputs hold one lane vector per object row (a seed times
/// `δ_ab`) and use the content's seeded layout; open-loop inputs hold
/// `d_alpha × d_in × C(r+4,4)` lane vectors per row. `gather` is the
/// plan's schedule of this (content, products table, seeded)
/// ([`super::plan::LoopProgramV4::gather`]): the same values in the
/// output-stationary order.
#[allow(clippy::too_many_arguments)]
pub fn dress_edge<T: Carrier, const L: usize>(
    content: &Content,
    seeded: bool,
    d_alpha: usize,
    products: &MonomialProductTable,
    gather: Option<&GatherSchedule>,
    rank_out: usize,
    input: &[T],
    factor: &[T],
    links: &[RowLink],
    output: &mut [T],
) {
    let (segment, layout) = content.fused_segment(seeded, d_alpha, products, rank_out);
    match gather {
        Some(schedule) => {
            fused_edge_gathered::<T, L>(&segment, schedule, input, factor, links, output)
        }
        None => fused_edge::<T, L>(&segment, layout, input, factor, links, output),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rationals_parse_from_fractions_and_decimals() {
        assert_eq!(parse_rational("-3/7").unwrap(), Rational::from((-3, 7)));
        assert_eq!(parse_rational("1.25e-1").unwrap(), Rational::from((1, 8)));
        assert_eq!(parse_rational("42").unwrap(), Rational::from(42));
        assert!(parse_rational("1/0").is_err());
        assert!(parse_rational("x").is_err());
    }

    #[test]
    fn binary64_casts_round_once() {
        // 17-digit decimals have numerators beyond 2^53: numerica's direct
        // binary64 cast rounds numerator and quotient separately.
        for text in ["434.25236936308625", "-57.655920542748461", "0.1", "1e-300"] {
            let exact = parse_rational(text).unwrap();
            assert_eq!(cast(&0.0, &exact), text.parse::<f64>().unwrap(), "{text}");
        }
        let third = Rational::from((1, 3));
        assert_eq!(cast(&Rational::from(0), &third), third);
    }

    #[test]
    fn exact_invariants_equal_direct_sums() {
        let legs: Vec<Rational> = (0..12)
            .map(|k| Rational::from(((k * 7 % 11) as i64 - 5, (k % 4 + 1) as i64)))
            .collect();
        let mut table = ExactInvariants {
            legs: vec![legs.clone()],
            momenta: vec![HashMap::new()],
            squares: vec![HashMap::new()],
            onshell: Vec::new(),
        };
        for mask in [0b101u64, 0b111, 0b010, 0] {
            let direct: [Rational; 4] = std::array::from_fn(|mu| {
                (0..3)
                    .filter(|leg| mask >> leg & 1 == 1)
                    .fold(Rational::from(0), |total, leg| total + &legs[4 * leg + mu])
            });
            assert_eq!(table.momentum(0, mask), direct);
            let square = direct[0].clone() * &direct[0]
                - direct[1].clone() * &direct[1]
                - direct[2].clone() * &direct[2]
                - direct[3].clone() * &direct[3];
            assert_eq!(table.square(0, mask), square);
        }
    }

    #[test]
    fn exact_invariants_bind_single_legs_on_shell() {
        let legs: Vec<Rational> = (0..16)
            .map(|k| Rational::from(((k * 5 % 9) as i64 - 4, 1)))
            .collect();
        let table = |onshell| ExactInvariants {
            legs: vec![legs.clone()],
            momenta: vec![HashMap::new()],
            squares: vec![HashMap::new()],
            onshell,
        };
        let mut plain = table(Vec::new());
        let mut bound = table(vec![
            Some(Rational::from(2)),
            Some(Rational::from(7)),
            Some(Rational::from(0)),
            None,
        ]);
        assert_eq!(bound.square(0, 0b0010), Rational::from(7));
        // The complement of leg 1 (momentum conservation).
        assert_eq!(bound.square(0, 0b1101), Rational::from(7));
        assert_eq!(bound.square(0, 0b0100), Rational::from(0));
        // An unbound leg and a two-leg arc keep p(arc)^2; momenta are kept.
        for mask in [0b1000u64, 0b0011, 0b0110] {
            assert_eq!(bound.square(0, mask), plain.square(0, mask));
        }
        assert_eq!(bound.momentum(0, 0b0010), plain.momentum(0, 0b0010));
        assert_eq!(onshell_leg(0b0111, 4), Some(3));
        assert_eq!(onshell_leg(0, 4), None);
    }

    #[test]
    fn lane_products_match_complex_arithmetic() {
        const L: usize = 2;
        let a = [1.0, 2.0, 3.0, -1.0];
        let b = [0.5, -2.0, 4.0, 1.5];
        let mut out = [0.0; 4];
        cmul_into::<f64, L>(&mut out, &a, &b);
        // lane 0: (1 + 3i)(0.5 + 4i) = 0.5 - 12 + (4 + 1.5)i
        assert_eq!((out[0], out[2]), (0.5 - 12.0, 4.0 + 1.5));
        // lane 1: (2 - i)(-2 + 1.5i) = -4 + 1.5 + (3 + 2)i
        assert_eq!((out[1], out[3]), (-4.0 + 1.5, 3.0 + 2.0));
    }
}
