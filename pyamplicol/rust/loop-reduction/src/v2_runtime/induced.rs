// SPDX-License-Identifier: 0BSD

//! The loop-induced assembly of a stored process (m-lit LIT-SDK; the Python
//! API's native route, `loops/v2/induced.read_native`, `native_kets`,
//! `add_amplitudes` and `assemble`): per point the executor's bare loop
//! amplitude per (loop order, helicity row, amplitude basis element) and the
//! tree program's counterterm kets on the amplitude basis at N_c = 3 are
//! added into the amplitude vectors `a = a_bare + A^CT`, and |A|² per
//! sector is their square with the full-colour metric G in the canonical
//! order (DESIGN §7.10): in binary64 by the one native square of RULED Q41
//! (`rusticol_core::loop_v2::interference::square_amplitudes`, which the
//! Python API's `induced.native_square` calls through PyO3), in
//! double-double and arbitrary precision in Python's `Decimal` arithmetic
//! (`v2_decimal::square_amplitudes_python`, `induced.square`). Every
//! operation is the Python API's, in its order, so binary64 values are
//! bitwise and `Decimal` values value-identical.

use super::{Lift, Native, Orders, invalid};
use crate::Complex;
use crate::v2_decimal::{
    AmplitudeVector, Arith, Binary64, C, DecimalArith, cadd, square_amplitudes_python,
};
use rusticol_core::RusticolResult;
use rusticol_core::loop_v2::dress::parse_rational;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use symbolica::domains::rational::Rational;

/// A stored loop-induced process's amplitude record
/// (`induced.amplitude_record`, read by `induced.StoredAmplitude`).
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct AmplitudeRecord {
    /// The amplitude basis size T.
    pub(crate) size: usize,
    /// G_{tt'} at N_c = 3: exact rationals `[re, im]` per cell.
    pub(crate) metric: Vec<Vec<(String, String)>>,
    /// The basis elements the counterterm kets carry.
    pub(crate) counterterms: Vec<usize>,
    /// Per counterterm ket component of the tree program: its basis element
    /// t, Laurent index k, loop orders and N_c power (`induced.ket_map`).
    pub(crate) ket_map: Vec<(usize, usize, Orders, i64)>,
    /// The helicity rows of the amplitude-mode plan (per leg its helicity).
    pub(crate) rows: Vec<Vec<i32>>,
    /// The exact colour-zero loop orders (RULED Q13).
    pub(crate) colour_zero_orders: Vec<Orders>,
    /// Whether the whole request is an exact colour zero.
    pub(crate) colour_zero: bool,
    /// The declared observables (`induced_observables.correlators_record`):
    /// absent without a declaration.
    #[serde(default)]
    pub(crate) correlators: Option<CorrelatorsRecord>,
    /// The fold zero (M-LIT lit-fold, `induced.fold_zero_record`: an exact
    /// zero the exact fold test certifies, USER 2026-11-08 ~22:39): absent
    /// without one.
    #[serde(default)]
    pub(crate) fold_zero: Option<FoldZeroRecord>,
}

/// A loop-induced process's fold-zero record (`induced.fold_zero_record`):
/// whether the whole request is an exact fold zero, its exact fold-zero
/// loop orders and the exact test's certificate (prime, seed, points,
/// degree bound, identities, failure probability and bound).
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct FoldZeroRecord {
    pub(crate) exact_fold_zero: bool,
    pub(crate) fold_zero_loop_orders: Vec<Orders>,
    pub(crate) certificate: serde_json::Value,
}

/// A loop-induced process's declared observables
/// (`induced_observables.correlators_record`): the resolved
/// `CorrelatorConfig` (its colour histories in order, its spin classes) and
/// each history's matrix M_X on the amplitude basis at N_c = 3.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct CorrelatorsRecord {
    pub(crate) declaration: Declaration,
    pub(crate) matrices: Vec<MatrixRecord>,
}

/// The parts of a stored `CorrelatorConfig` the outputs read.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Declaration {
    #[serde(default)]
    pub(crate) color_correlations: Vec<HistoryRecord>,
    #[serde(default)]
    pub(crate) spin_correlations: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct HistoryRecord {
    pub(crate) id: String,
}

/// One history's matrix: exact rationals `[re, im]` per cell.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct MatrixRecord {
    pub(crate) id: String,
    pub(crate) matrix: Vec<Vec<(String, String)>>,
}

/// The carrier arithmetic of the loop-induced assembly: the Python API's
/// `numbers.real(Fraction)` and `numbers.real(3) ** nc`, and its squaring
/// (`native_square` in binary64, `square` in `Decimal`).
pub(crate) trait Squaring: Arith {
    /// `numbers.real(fraction)`: `float(Fraction)` (correctly rounded) or
    /// `Decimal(numerator) / Decimal(denominator)`.
    fn rational(&self, value: &Rational) -> RusticolResult<Self::N>;
    /// `numbers.real(3) ** power`: `3.0 ** power` (C `pow`) or
    /// `Decimal(3) ** power` (exact for `power >= 0`, correctly rounded
    /// otherwise).
    fn three_power(&self, power: i64) -> Self::N;
    /// |A|² per sector of the amplitude vectors (`vectors[(slot, row)]`,
    /// `None`: absent in the Python dict) in the canonical order.
    #[allow(clippy::too_many_arguments)]
    fn square(
        &self,
        vectors: &[Option<&AmplitudeVector<Self::N>>],
        slots: usize,
        rows: usize,
        size: usize,
        width: usize,
        metric: &[C<Self::N>],
        pairs: &[Vec<(usize, usize)>],
        average: i64,
    ) -> RusticolResult<Vec<Vec<Self::N>>>;
}

/// `float(Fraction(n, d))`: correctly rounded (exact operands below 2^53,
/// else a 256-bit quotient rounded once more, which only a quotient within
/// 2^-200 of a binary64 midpoint could round differently).
fn rational_f64(value: &Rational) -> f64 {
    let limit = Rational::from(1_i64 << 53);
    let numerator = Rational::from(value.numerator());
    let denominator = Rational::from(value.denominator());
    let small = |x: &Rational| {
        (if x.is_negative() {
            -x.clone()
        } else {
            x.clone()
        }) <= limit
    };
    if small(&numerator) && small(&denominator) {
        return numerator.to_f64() / denominator.to_f64();
    }
    symbolica::domains::float::RealLike::to_f64(&value.to_multi_prec_float(256))
}

impl Squaring for Binary64 {
    fn rational(&self, value: &Rational) -> RusticolResult<f64> {
        Ok(rational_f64(value))
    }
    fn three_power(&self, power: i64) -> f64 {
        3.0_f64.powf(power as f64)
    }
    fn square(
        &self,
        vectors: &[Option<&AmplitudeVector<f64>>],
        slots: usize,
        rows: usize,
        size: usize,
        width: usize,
        metric: &[C<f64>],
        pairs: &[Vec<(usize, usize)>],
        average: i64,
    ) -> RusticolResult<Vec<Vec<f64>>> {
        // `induced.native_square`: dense slots (loop order, row, t), zero
        // where absent, `[re, im]` per Laurent coefficient up to `width`,
        // in one flat buffer (`square_amplitudes_flat`, bitwise
        // `square_amplitudes`).
        let mut values = Vec::with_capacity(slots * rows * size * width);
        for vector in vectors {
            for t in 0..size {
                match vector {
                    None => values.extend(std::iter::repeat_n(Complex::new(0.0, 0.0), width)),
                    Some(vector) => {
                        values.extend(vector[t][..width].iter().map(|z| Complex::new(z.re, z.im)))
                    }
                }
            }
        }
        let metric: Vec<Complex<f64>> = metric.iter().map(|z| Complex::new(z.re, z.im)).collect();
        rusticol_core::loop_v2::interference::square_amplitudes_flat(
            &values,
            slots,
            rows,
            size,
            width,
            &metric,
            pairs,
            &(average as f64),
        )
    }
}

impl Squaring for DecimalArith {
    fn rational(&self, value: &Rational) -> RusticolResult<crate::v2_decimal::Decimal> {
        let read = |x: String| crate::v2_decimal::Decimal::parse(&x).map_err(invalid);
        Ok(self.div(
            &read(value.numerator().to_string())?,
            &read(value.denominator().to_string())?,
        ))
    }
    fn three_power(&self, power: i64) -> crate::v2_decimal::Decimal {
        let magnitude = symbolica::domains::integer::Integer::from(3).pow(power.unsigned_abs());
        let exact =
            crate::v2_decimal::Decimal::parse(&magnitude.to_string()).expect("an integer literal");
        if power >= 0 {
            self.context.plus(&exact)
        } else {
            self.div(&self.int(1), &exact)
        }
    }
    fn square(
        &self,
        vectors: &[Option<&AmplitudeVector<crate::v2_decimal::Decimal>>],
        _slots: usize,
        rows: usize,
        size: usize,
        width: usize,
        metric: &[C<crate::v2_decimal::Decimal>],
        pairs: &[Vec<(usize, usize)>],
        average: i64,
    ) -> RusticolResult<Vec<Vec<crate::v2_decimal::Decimal>>> {
        Ok(square_amplitudes_python(
            self, vectors, rows, size, width, metric, pairs, average,
        ))
    }
}

/// The loop-induced assembly of one stored process.
pub(crate) struct Induced {
    pub(crate) record: AmplitudeRecord,
    /// G_{tt'} as exact rationals (real, imaginary), row-major.
    metric: Vec<Exact>,
    /// The plan's loop orders in the executor's slot order (the native
    /// record's `orders`).
    plan_orders: Vec<Orders>,
    /// The sectors' loop orders, sorted: the squaring's slots
    /// (`induced.native_square`'s `orders`).
    slots: Vec<Orders>,
    /// Per record sector its loop-order slot pairs, sorted.
    pairs: Vec<Vec<(usize, usize)>>,
    /// The plan's helicity rows ([`Self::plan_rows`]), formed once.
    rows: Vec<Row>,
    /// The key layouts of [`Self::vectors_point`] per (kept rows, width,
    /// counterterm kets given), bounded to [`MAX_CACHED_LAYOUTS`] entries so
    /// varying helicity masks cannot grow memory without bound.
    layouts: std::sync::Mutex<LayoutCache>,
}

const MAX_CACHED_LAYOUTS: usize = 64;

#[derive(Default)]
struct LayoutCache {
    map: HashMap<LayoutKey, Arc<Layout>>,
    order: std::collections::VecDeque<LayoutKey>,
}

/// What a point's amplitude vectors' keys depend on: the kept rows, the
/// width and whether counterterm kets are given.
type LayoutKey = (Option<Vec<bool>>, usize, bool);

/// The keys of one point's amplitude vectors a = a_bare + A^CT in the
/// Python API's insertion order and where each part lands
/// ([`Induced::vectors_point`]): the same for every point of a call.
struct Layout {
    keys: Arc<Vec<(Orders, Row)>>,
    index: Arc<KeyIndex>,
    /// Per bare vector (plan order, kept row, in that order): its
    /// executor slot `(o, r)` and its vector.
    bare: Vec<(usize, usize, usize)>,
    /// Per counterterm ket vector (in the kets' insertion order) its
    /// vector.
    kets: Vec<usize>,
    /// Per counterterm ket component read (kept row, ket-map entry, in that
    /// order; Laurent index below the width) its ket vector.
    entries: Vec<(usize, usize, usize)>,
}

/// Vector positions by (loop order, row), looked up by reference.
type KeyIndex = BTreeMap<Orders, BTreeMap<Row, usize>>;

impl Induced {
    /// The assembly of a record with the plan's loop orders `plan_orders` and
    /// the record's sectors (per sector its (l, l') loop-order pairs).
    pub(crate) fn new(
        record: AmplitudeRecord,
        plan_orders: Vec<Orders>,
        sectors: &[(Orders, Vec<(Orders, Orders)>)],
        rows: usize,
    ) -> RusticolResult<Self> {
        if record.metric.len() != record.size
            || record.metric.iter().any(|row| row.len() != record.size)
        {
            return Err(invalid("the amplitude metric is basis x basis"));
        }
        if record.rows.len() != rows {
            return Err(invalid(
                "the amplitude record's rows differ from the plan's",
            ));
        }
        if record.ket_map.iter().any(|(t, ..)| *t >= record.size) {
            return Err(invalid("a counterterm ket outside the amplitude basis"));
        }
        let metric = record
            .metric
            .iter()
            .flatten()
            .map(|(re, im)| {
                Ok((
                    parse_rational(re).map_err(|e| invalid(e.message()))?,
                    parse_rational(im).map_err(|e| invalid(e.message()))?,
                ))
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let mut slots: Vec<Orders> = sectors
            .iter()
            .flat_map(|(_, pairs)| pairs.iter().flat_map(|(l, r)| [l.clone(), r.clone()]))
            .collect();
        slots.sort();
        slots.dedup();
        let slot = |order: &Orders| slots.iter().position(|o| o == order).expect("a slot");
        let pairs = sectors
            .iter()
            .map(|(_, pairs)| {
                let mut found: Vec<(usize, usize)> =
                    pairs.iter().map(|(l, r)| (slot(l), slot(r))).collect();
                found.sort();
                found
            })
            .collect();
        let plan_rows = record
            .rows
            .iter()
            .map(|row| row.iter().copied().enumerate().collect())
            .collect();
        Ok(Self {
            record,
            metric,
            plan_orders,
            slots,
            pairs,
            rows: plan_rows,
            layouts: std::sync::Mutex::new(LayoutCache::default()),
        })
    }

    /// The plan's helicity rows as the Python API's `rx.Row` (per leg, in
    /// order, its 0-based index and helicity): `induced.rows_of`.
    pub(crate) fn plan_rows(&self) -> Vec<Row> {
        self.rows.clone()
    }

    /// The amplitude basis size T.
    pub(crate) fn size(&self) -> usize {
        self.record.size
    }

    /// The colour metric G at N_c = 3, exact (row-major).
    pub(crate) fn metric(&self) -> &[Exact] {
        &self.metric
    }

    /// The amplitude vectors a = a_bare + A^CT of one point per (loop
    /// order, helicity row), in the Python API's insertion order
    /// (`read_native`'s bare vectors per (plan order, row), then the
    /// counterterm kets' new keys; `add_amplitudes`), from the executor's
    /// bare amplitude slots (`amplitudes[order * rows * T + row * T + t]`,
    /// Laurent coefficients) and the point's counterterm kets (`rows × ket
    /// components`; none without counterterms), in the carrier of `arith`
    /// (`bits`: the executor carrier's). A row selection (`rows`, one flag
    /// per plan row; `NativeExecutor.runs(rows=...)`) forms its kept rows'
    /// vectors only (lit-dress (H): the others are neither dressed nor
    /// given counterterm kets).
    pub(crate) fn vectors_point<T: Native, A: Lift<T> + Squaring>(
        &self,
        arith: &A,
        amplitudes: &[Vec<Complex<T>>],
        kets: Option<&[Complex<T>]>,
        width: usize,
        bits: u32,
        rows: Option<&[bool]>,
    ) -> RusticolResult<Vectors<A::N>>
    where
        Complex<T>: symbolica::domains::float::Real + symbolica::evaluate::EvaluationDomain,
        rusticol_core::loop_v2::trees::TreeRuntime<T>: Send,
    {
        let kept = rows;
        let size = self.record.size;
        let rows = &self.rows;
        let zero = C::new(arith.zero(), arith.zero());
        let columns = rows.len() * size;
        if size > 0 && amplitudes.len() != self.plan_orders.len() * columns {
            return Err(invalid(
                "the executor's amplitude slots differ from the plan's",
            ));
        }
        let layout = self.layout(kept, width, kets.is_some());
        // `read_native`'s bare vectors, each added to zero
        // (`add_amplitudes`): every Laurent coefficient lifted, the first
        // `width` kept.
        let mut vectors: Vec<AmplitudeVector<A::N>> = vec![Vec::new(); layout.keys.len()];
        for &(o, r, at) in &layout.bare {
            let mut vector = Vec::with_capacity(size);
            for t in 0..size {
                let slot = &amplitudes[o * columns + r * size + t];
                let lifted = slot
                    .iter()
                    .map(|z| arith.complex(z, bits))
                    .collect::<RusticolResult<Vec<_>>>()?;
                vector.push((0..width).map(|k| cadd(arith, &zero, &lifted[k])).collect());
            }
            vectors[at] = vector;
        }
        // `native_kets`, then added to the bare vectors (or to zero).
        if let Some(values) = kets {
            let components = self.record.ket_map.len();
            if values.len() != rows.len() * components {
                return Err(invalid("the counterterm kets differ from the ket map"));
            }
            let mut ket_cells: Vec<AmplitudeVector<A::N>> = (0..layout.kets.len())
                .map(|_| vec![vec![zero.clone(); width]; size])
                .collect();
            let mut powers: Vec<Option<A::N>> = vec![None; components];
            for &(r, j, ket) in &layout.entries {
                let (t, k, _, nc) = &self.record.ket_map[j];
                let value = arith.complex(&values[r * components + j], bits)?;
                let power = powers[j].get_or_insert_with(|| arith.three_power(*nc));
                let scaled = arith.times_real(&value, power);
                let cell = &mut ket_cells[ket][*t][*k];
                *cell = cadd(arith, cell, &scaled);
            }
            for (ket, &at) in ket_cells.iter().zip(&layout.kets) {
                let cells = &mut vectors[at];
                if cells.len() != size {
                    *cells = vec![vec![zero.clone(); width]; size];
                }
                for t in 0..size {
                    for k in 0..width {
                        cells[t][k] = cadd(arith, &cells[t][k], &ket[t][k]);
                    }
                }
            }
        } else if !self.record.counterterms.is_empty() {
            // Never a silent loss of the R2/UV part (`induced.assemble`).
            return Err(invalid(
                "a loop-induced native point needs the executor's counterterm \
                 kets (native trees with counterterms)",
            ));
        }
        Ok(Vectors {
            keys: layout.keys.clone(),
            index: layout.index.clone(),
            vectors,
        })
    }

    /// The key layout of [`Self::vectors_point`] for the `kept` rows, the
    /// width and whether counterterm kets are given: bare keys per (plan
    /// order, kept row), then each new counterterm key in (row, ket-map
    /// entry) order, as `add_amplitudes` inserts them.
    fn layout(&self, kept: Option<&[bool]>, width: usize, kets: bool) -> Arc<Layout> {
        let key: LayoutKey = (kept.map(<[bool]>::to_vec), width, kets);
        let mut layouts = self
            .layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) = layouts.map.get(&key) {
            return found.clone();
        }
        let keeps = |r: usize| kept.is_none_or(|kept| kept[r]);
        let mut keys: Vec<(Orders, Row)> = Vec::new();
        let mut index: KeyIndex = BTreeMap::new();
        let mut add = |order: &Orders, row: &Row| -> usize {
            let rows = index.entry(order.clone()).or_default();
            if let Some(&at) = rows.get(row) {
                return at;
            }
            rows.insert(row.clone(), keys.len());
            keys.push((order.clone(), row.clone()));
            keys.len() - 1
        };
        let mut bare = Vec::new();
        for (o, order) in self.plan_orders.iter().enumerate() {
            for (r, row) in self.rows.iter().enumerate().filter(|&(r, _)| keeps(r)) {
                bare.push((o, r, add(order, row)));
            }
        }
        let (mut ket_vectors, mut entries) = (Vec::new(), Vec::new());
        if kets {
            let mut ket_index: BTreeMap<(&Orders, &Row), usize> = BTreeMap::new();
            for (r, row) in self.rows.iter().enumerate().filter(|&(r, _)| keeps(r)) {
                for (j, (_, k, order, _)) in self.record.ket_map.iter().enumerate() {
                    if *k >= width {
                        continue;
                    }
                    let ket = *ket_index.entry((order, row)).or_insert_with(|| {
                        ket_vectors.push(add(order, row));
                        ket_vectors.len() - 1
                    });
                    entries.push((r, j, ket));
                }
            }
        }
        let layout = Arc::new(Layout {
            keys: Arc::new(keys),
            index: Arc::new(index),
            bare,
            kets: ket_vectors,
            entries,
        });
        if layouts.map.len() >= MAX_CACHED_LAYOUTS
            && let Some(evicted) = layouts.order.pop_front()
        {
            layouts.map.remove(&evicted);
        }
        layouts.order.push_back(key.clone());
        layouts.map.insert(key, layout.clone());
        layout
    }

    /// The sectors' loop orders, sorted (the squaring's slots).
    pub(crate) fn slots(&self) -> &[Orders] {
        &self.slots
    }

    /// Per record sector its loop-order slot pairs, sorted.
    pub(crate) fn pairs(&self) -> &[Vec<(usize, usize)>] {
        &self.pairs
    }

    /// The plan's loop orders in the executor's slot order.
    pub(crate) fn plan_orders(&self) -> &[Orders] {
        &self.plan_orders
    }

    /// [`Induced::vectors_point`] with its parts: the bare vectors
    /// (`bare_vectors`), the counterterm kets (`counterterm_vectors`) and
    /// their sum (`amplitude_vectors`), of the `kept` rows (None: every
    /// row).
    pub(crate) fn vector_parts<T: Native, A: Lift<T> + Squaring>(
        &self,
        arith: &A,
        amplitudes: &[Vec<Complex<T>>],
        kets: Option<&[Complex<T>]>,
        width: usize,
        bits: u32,
        kept: Option<&[bool]>,
    ) -> RusticolResult<VectorParts<A::N>>
    where
        Complex<T>: symbolica::domains::float::Real + symbolica::evaluate::EvaluationDomain,
        rusticol_core::loop_v2::trees::TreeRuntime<T>: Send,
    {
        let size = self.record.size;
        let rows = &self.rows;
        let zero = C::new(arith.zero(), arith.zero());
        let columns = rows.len() * size;
        // `read_native`'s bare vectors per (plan order, row): every slot's
        // Laurent coefficients (an empty basis has none).
        let mut bare: Vectors<A::N> = Vectors::default();
        if size > 0 && amplitudes.len() != self.plan_orders.len() * columns {
            return Err(invalid(
                "the executor's amplitude slots differ from the plan's",
            ));
        }
        let keeps = |r: usize| kept.is_none_or(|kept| kept[r]);
        for (o, order) in self.plan_orders.iter().enumerate() {
            for (r, row) in rows.iter().enumerate().filter(|&(r, _)| keeps(r)) {
                let mut vector = Vec::with_capacity(size);
                for t in 0..size {
                    let slot = &amplitudes[o * columns + r * size + t];
                    vector.push(
                        slot.iter()
                            .map(|z| arith.complex(z, bits))
                            .collect::<RusticolResult<Vec<_>>>()?,
                    );
                }
                bare.insert((order.clone(), row.clone()), vector);
            }
        }
        // `native_kets`: A^CT per (loop order, row) on the basis.
        let mut ket_vectors: Vectors<A::N> = Vectors::default();
        if let Some(values) = kets {
            let components = self.record.ket_map.len();
            if values.len() != rows.len() * components {
                return Err(invalid("the counterterm kets differ from the ket map"));
            }
            for (r, row) in rows.iter().enumerate().filter(|&(r, _)| keeps(r)) {
                for (j, (t, k, order, nc)) in self.record.ket_map.iter().enumerate() {
                    if *k >= width {
                        continue;
                    }
                    let value = arith.complex(&values[r * components + j], bits)?;
                    let ket = ket_vectors.entry((order.clone(), row.clone()), || {
                        vec![vec![zero.clone(); width]; size]
                    });
                    let scaled = arith.times_real(&value, &arith.three_power(*nc));
                    ket[*t][*k] = cadd(arith, &ket[*t][*k], &scaled);
                }
            }
        } else if !self.record.counterterms.is_empty() {
            // Never a silent loss of the R2/UV part (`induced.assemble`).
            return Err(invalid(
                "a loop-induced native point needs the executor's counterterm \
                 kets (native trees with counterterms)",
            ));
        }
        // `add_amplitudes(bare, kets)`: zero, plus every part's cells in
        // order.
        let mut total: Vectors<A::N> = Vectors::default();
        for part in [&bare, &ket_vectors] {
            for (key, vector) in part.iter() {
                let cells = total.entry(key.clone(), || vec![vec![zero.clone(); width]; size]);
                for t in 0..size {
                    for k in 0..width {
                        cells[t][k] = cadd(arith, &cells[t][k], &vector[t][k]);
                    }
                }
            }
        }
        Ok(VectorParts {
            bare,
            kets: ket_vectors,
            total,
        })
    }

    /// An exact matrix on the amplitude basis in the carrier ([`carrier`]).
    pub(crate) fn carrier<A: Squaring>(
        &self,
        arith: &A,
        cells: &[Exact],
    ) -> RusticolResult<Vec<C<A::N>>> {
        carrier(arith, cells)
    }

    /// The canonical square (`induced.native_square` / `induced.square`) of
    /// `vectors` with the carrier matrix `metric` over the helicity rows
    /// `rows` (in their order): per record sector its Laurent coefficients.
    pub(crate) fn square_vectors<A: Squaring>(
        &self,
        arith: &A,
        vectors: &Vectors<A::N>,
        rows: &[Row],
        metric: &[C<A::N>],
        width: usize,
        average: i64,
    ) -> RusticolResult<Vec<Vec<A::N>>> {
        let dense: Vec<Option<&AmplitudeVector<A::N>>> = self
            .slots
            .iter()
            .flat_map(|order| rows.iter().map(move |row| (order, row)))
            .map(|(order, row)| vectors.get_parts(order, row))
            .collect();
        arith.square(
            &dense,
            self.slots.len(),
            rows.len(),
            self.record.size,
            width,
            metric,
            &self.pairs,
            average,
        )
    }
}

/// An exact matrix on the amplitude basis in the carrier
/// (`numbers.colour(cell, 0)`: the cell times `2^0`, Python's `complex *
/// 1.0`, `Complex * Decimal(1)`).
pub(crate) fn carrier<A: Squaring>(arith: &A, cells: &[Exact]) -> RusticolResult<Vec<C<A::N>>> {
    let one = arith.int(1);
    cells
        .iter()
        .map(|(re, im)| {
            let cell = C::new(arith.rational(re)?, arith.rational(im)?);
            Ok(arith.times_real(&cell, &one))
        })
        .collect()
}

/// One point's amplitude vectors with their parts (`induced.assemble`).
pub(crate) struct VectorParts<N> {
    pub(crate) bare: Vectors<N>,
    pub(crate) kets: Vectors<N>,
    pub(crate) total: Vectors<N>,
}

/// A helicity row as the Python API's `rx.Row`: per leg its 0-based index
/// and helicity (a spin-correlated output's rows drop the spin legs).
pub type Row = Vec<(usize, i32)>;
/// An exact complex cell (real, imaginary).
pub type Exact = (Rational, Rational);

/// Amplitude vectors per (loop order, row) in insertion order, as the
/// Python API's dicts (`amplitude_vectors`): iteration in insertion order,
/// lookup by key (by reference, [`Self::get_parts`]). The keys of the
/// vectors of one call's points are shared ([`Induced::vectors_point`]).
#[derive(Clone, Debug)]
pub struct Vectors<N> {
    keys: Arc<Vec<(Orders, Row)>>,
    index: Arc<KeyIndex>,
    vectors: Vec<AmplitudeVector<N>>,
}

impl<N> Default for Vectors<N> {
    fn default() -> Self {
        Self {
            keys: Arc::new(Vec::new()),
            index: Arc::new(BTreeMap::new()),
            vectors: Vec::new(),
        }
    }
}

impl<N> Vectors<N> {
    /// The position of `(order, row)`.
    fn position(&self, order: &Orders, row: &Row) -> Option<usize> {
        self.index
            .get(order)
            .and_then(|rows| rows.get(row))
            .copied()
    }
    /// Append a new key.
    fn push(&mut self, key: (Orders, Row), vector: AmplitudeVector<N>) -> usize {
        let at = self.vectors.len();
        Arc::make_mut(&mut self.index)
            .entry(key.0.clone())
            .or_default()
            .insert(key.1.clone(), at);
        Arc::make_mut(&mut self.keys).push(key);
        self.vectors.push(vector);
        at
    }
    /// `out[key] = vector` (a new key appends, an old one keeps its place).
    pub fn insert(&mut self, key: (Orders, Row), vector: AmplitudeVector<N>) {
        match self.position(&key.0, &key.1) {
            Some(at) => self.vectors[at] = vector,
            None => {
                self.push(key, vector);
            }
        }
    }
    /// The vector of `key`, made by `make` when absent (`out.get(key)` or
    /// `out[key] = make()`).
    pub fn entry(
        &mut self,
        key: (Orders, Row),
        make: impl FnOnce() -> AmplitudeVector<N>,
    ) -> &mut AmplitudeVector<N> {
        let at = match self.position(&key.0, &key.1) {
            Some(at) => at,
            None => self.push(key, make()),
        };
        &mut self.vectors[at]
    }
    pub fn get(&self, key: &(Orders, Row)) -> Option<&AmplitudeVector<N>> {
        self.get_parts(&key.0, &key.1)
    }
    /// The vector of `(order, row)`.
    pub fn get_parts(&self, order: &Orders, row: &Row) -> Option<&AmplitudeVector<N>> {
        self.position(order, row).map(|at| &self.vectors[at])
    }
    /// (key, vector) in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&(Orders, Row), &AmplitudeVector<N>)> {
        self.keys.iter().zip(&self.vectors)
    }
    pub fn len(&self) -> usize {
        self.keys.len()
    }
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2_decimal::DecimalArith;

    fn orders(parts: &[(&str, i64)]) -> Orders {
        parts.iter().map(|&(n, p)| (n.to_string(), p)).collect()
    }

    /// Three basis elements, three rows, two plan orders and a
    /// counterterm-only order.
    fn induced() -> Induced {
        let (a, b, ct) = (
            orders(&[("QCD", 2)]),
            orders(&[("QCD", 2), ("QED", 1)]),
            orders(&[("QED", 2)]),
        );
        let one = || ("1".to_string(), "0".to_string());
        let record = AmplitudeRecord {
            size: 3,
            metric: (0..3).map(|_| (0..3).map(|_| one()).collect()).collect(),
            counterterms: vec![0, 1],
            ket_map: vec![
                (0, 0, a.clone(), 0),
                (1, 1, ct.clone(), -1),
                (2, 0, a.clone(), 1),
                (0, 2, ct.clone(), 0),
                (1, 1, ct.clone(), 2),
            ],
            rows: vec![vec![1, -1], vec![1, 1], vec![-1, 1]],
            colour_zero_orders: Vec::new(),
            colour_zero: false,
            correlators: None,
            fold_zero: None,
        };
        let sectors = [(a.clone(), vec![(a.clone(), a.clone())])];
        Induced::new(record, vec![a, b], &sectors, 3).unwrap()
    }

    fn sample(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = *seed >> 11;
        match r % 7 {
            0 => 0.0,
            1 => -0.0,
            _ => ((r >> 4) % 100_000) as f64 / 97.0 - 400.0,
        }
    }

    /// The point's vectors formed straight into their cells are the
    /// Python dicts `vector_parts` forms (keys in insertion order, values
    /// bit for bit in binary64 and digit for digit in `Decimal`), for every
    /// row selection, width and with and without counterterm kets; the
    /// refusals are the same.
    #[test]
    fn the_flat_vectors_are_the_python_dicts() {
        let induced = induced();
        let mut seed = 1;
        let amplitudes: Vec<Vec<Complex<f64>>> = (0..2 * 3 * 3)
            .map(|_| {
                (0..3)
                    .map(|_| Complex::new(sample(&mut seed), sample(&mut seed)))
                    .collect()
            })
            .collect();
        let kets: Vec<Complex<f64>> = (0..3 * 5)
            .map(|_| Complex::new(sample(&mut seed), sample(&mut seed)))
            .collect();
        let selection = [true, false, true];
        for kept in [None, Some(&selection[..])] {
            for width in [1, 2, 3] {
                let fast = induced
                    .vectors_point(&Binary64, &amplitudes, Some(&kets), width, 53, kept)
                    .unwrap();
                let slow = induced
                    .vector_parts(&Binary64, &amplitudes, Some(&kets), width, 53, kept)
                    .unwrap()
                    .total;
                let bits = |v: &Vectors<f64>| -> Vec<_> {
                    v.iter()
                        .map(|(key, vector)| {
                            let cells: Vec<_> = vector
                                .iter()
                                .flatten()
                                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                                .collect();
                            (key.clone(), cells)
                        })
                        .collect()
                };
                assert_eq!(bits(&fast), bits(&slow), "{kept:?} width {width}");
                assert!(fast.len() >= 2 * kept.map_or(3, |_| 2) + usize::from(width > 1));
                for (key, vector) in slow.iter() {
                    assert_eq!(
                        format!("{:?}", fast.get(key)),
                        format!("{:?}", Some(vector))
                    );
                }
                let arith = DecimalArith::new(32);
                let fast = induced
                    .vectors_point(&arith, &amplitudes, Some(&kets), width, 53, kept)
                    .unwrap();
                let slow = induced
                    .vector_parts(&arith, &amplitudes, Some(&kets), width, 53, kept)
                    .unwrap()
                    .total;
                assert_eq!(
                    format!("{:?}", fast.iter().collect::<Vec<_>>()),
                    format!("{:?}", slow.iter().collect::<Vec<_>>())
                );
            }
        }
        // Without counterterm kets a process with counterterms is refused,
        // and kets of the wrong size are refused.
        let refusal = |r: RusticolResult<Vectors<f64>>| r.err().map(|e| e.message().to_string());
        assert_eq!(
            refusal(induced.vectors_point(&Binary64, &amplitudes, None, 3, 53, None)),
            refusal(
                induced
                    .vector_parts(&Binary64, &amplitudes, None, 3, 53, None)
                    .map(|p| p.total)
            )
        );
        assert!(
            induced
                .vectors_point(&Binary64, &amplitudes, None, 3, 53, None)
                .is_err()
        );
        assert!(
            induced
                .vectors_point(&Binary64, &amplitudes, Some(&kets[1..]), 3, 53, None)
                .is_err()
        );
        // The square of the borrowed vectors is the square of clones.
        let vectors = induced
            .vectors_point(&Binary64, &amplitudes, Some(&kets), 3, 53, None)
            .unwrap();
        let gram = induced.carrier(&Binary64, induced.metric()).unwrap();
        let rows = induced.plan_rows();
        let squared = induced
            .square_vectors(&Binary64, &vectors, &rows, &gram, 3, 4)
            .unwrap();
        let dense: Vec<Option<AmplitudeVector<f64>>> = induced
            .slots()
            .iter()
            .flat_map(|order| rows.iter().map(move |row| (order, row)))
            .map(|(order, row)| vectors.get(&(order.clone(), row.clone())).cloned())
            .collect();
        let python = square_amplitudes_python(
            &Binary64,
            &dense,
            rows.len(),
            3,
            3,
            &gram,
            induced.pairs(),
            4,
        );
        let bits =
            |v: &[Vec<f64>]| -> Vec<u64> { v.iter().flatten().map(|x| x.to_bits()).collect() };
        assert_eq!(bits(&squared), bits(&python));

        // Layout cache stays bounded at `MAX_CACHED_LAYOUTS` even across many distinct masks.
        for mask in 0..(MAX_CACHED_LAYOUTS * 2) {
            let kept = vec![(mask & 1) != 0, (mask & 2) != 0, (mask & 4) != 0];
            let width = 1 + (mask >> 3);
            let _ = induced.layout(Some(&kept), width, (mask & 1) != 0);
        }
        let cache = induced.layouts.lock().unwrap();
        assert!(cache.map.len() <= MAX_CACHED_LAYOUTS);
        assert_eq!(cache.map.len(), cache.order.len());
    }
}
