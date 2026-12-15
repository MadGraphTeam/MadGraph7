// SPDX-License-Identifier: 0BSD

//! Colour interferences of the native counterterm and external-field
//! components (WP3.1 I5, `loops/v2/native_trees._counterterm_program`).
//!
//! An output (component, sector, epsilon power) sums, over the Born helicity
//! rows, entries `2 Re(c <A0(order)|M|ket>)`: the bra is the Born amplitude
//! of one Born order in its components `A0[b, order, p]` (basis element `b`,
//! N_c power `p`), the ket a counterterm vector in its components
//! `K[t, vector, q]` (ket tensor `t`) or the Born amplitude of another Born
//! order (an external-field insertion, coupling `c`, N_c grade `g`). `M` is
//! the exact overlap `<b|t>` per N_c power, each cell of power `n` kept at
//! exponent `e = n + p + q + g` as the request's projection keeps it below
//! the sector's degree `P` (full colour: always; LC: `e = P`; NLC:
//! `P - 2 <= e <= P`), and weighted `3^e` (`assemble._interfere`).
//!
//! Per row, `z[t] = sum_b conj(A0[b, order, p]) M_(P, p+q+g)[b, t]` is formed
//! once per (bra order, `p`, metric class) and dotted with each ket.

use super::dress::{Carrier, cast};
use super::kernels::dispatched;
use crate::{RusticolError, RusticolResult};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;
use symbolica::domains::float::{Complex, Real};
use symbolica::domains::rational::Rational;

fn invalid(message: impl Into<String>) -> RusticolError {
    RusticolError::compatibility(format!("loop v2 interference: {}", message.into()))
}

/// Components of one amplitude grouped by N_c power: (power, (basis or ket
/// tensor, component)).
type Groups = Vec<(i32, Vec<(usize, usize)>)>;

/// Where an entry's ket comes from.
#[derive(Clone, Copy, Debug)]
pub enum Ket {
    /// A counterterm vector.
    Vector(usize),
    /// The Born amplitude of a Born order (its components are the bra's).
    Born(usize),
}

/// One interference entry: `2 Re(c <A0(bra)|M|ket>)` into `output`.
#[derive(Clone, Debug)]
pub struct Entry {
    pub bra: usize,
    pub ket: Ket,
    pub coupling: Option<usize>,
    pub grade: i32,
    pub output: usize,
    pub degree: Option<i32>,
}

/// The exact overlap cells `<b|t>` of one colour metric.
#[derive(Clone, Debug)]
pub enum MetricCells {
    /// (basis element, ket tensor, N_c power, exact cell) per nonzero cell
    /// (the counterterm interference's own Born metric).
    List(Vec<(usize, usize, i32, [Rational; 2])>),
    /// The distinct cells, each a list of (N_c power, exact cell), and per
    /// ket tensor and basis element the index of its cell (an observable
    /// column's metric, `loops/v2/native_observables`: a few dozen distinct
    /// cells over every (b, t) pair).
    Table {
        values: Vec<Vec<(i32, [Rational; 2])>>,
        ids: Vec<Vec<u32>>,
    },
}

/// The interference program of a process.
pub struct Interference {
    basis: usize,
    /// Ket tensors (validated at construction; the per-row oracle of the
    /// tests sizes its `z` by it).
    #[cfg_attr(not(test), allow(dead_code))]
    tensors: usize,
    cells: MetricCells,
    /// Per Born order, its Born components by N_c power.
    bra: Vec<Groups>,
    /// Per counterterm vector, its ket components by N_c power.
    vectors: Vec<Groups>,
    entries: Vec<Entry>,
    /// Per entry, per (bra group, ket group) the metric class.
    classes: Vec<Vec<Vec<usize>>>,
    /// (degree, exponent shift) per metric class.
    class_keys: Vec<(Option<i32>, i32)>,
    depth: Option<i32>,
    /// Epsilon power per output.
    outputs: Vec<i32>,
    /// [`Interference::keys`] without and with poles, built on first use.
    keys: [OnceLock<Keys>; 2],
}

/// Lookup map `tensor -> active slot` in `0..active_tensors.len()`, using a
/// dense table when the largest active tensor index is compact and falling back
/// to a hash map when sparse ket tensors have huge indices (avoiding OOM on
/// large declared `tensors` with only a few active cells).
enum TensorSlotMap {
    Dense(Vec<usize>),
    Sparse(HashMap<usize, usize>),
}

impl TensorSlotMap {
    fn build(active_tensors: &[usize]) -> Self {
        let Some(&max_t) = active_tensors.last() else {
            return Self::Dense(Vec::new());
        };
        let dense_len = max_t.checked_add(1);
        let max_dense = active_tensors.len().saturating_mul(8).max(65_536);
        if let Some(len) = dense_len
            && len <= max_dense
        {
            let mut table = vec![usize::MAX; len];
            for (slot, &t) in active_tensors.iter().enumerate() {
                table[t] = slot;
            }
            Self::Dense(table)
        } else {
            let mut map = HashMap::with_capacity(active_tensors.len());
            for (slot, &t) in active_tensors.iter().enumerate() {
                map.insert(t, slot);
            }
            Self::Sparse(map)
        }
    }

    #[inline(always)]
    fn get(&self, t: usize) -> Option<usize> {
        match self {
            Self::Dense(table) => table.get(t).copied().filter(|&s| s != usize::MAX),
            Self::Sparse(map) => map.get(&t).copied(),
        }
    }
}

/// One deduplicated z-sum key of [`Interference::keys`]: its `(bra order, bra
/// group, metric class)`, the sorted ket tensors actually read by kets using
/// this key (never computing unreferenced ket tensors in `0..limit`), and the
/// slot map `tensor -> slot` in `0..active_tensors.len()`.
struct KeyInfo {
    bra: usize,
    group: usize,
    class: usize,
    active_tensors: Vec<usize>,
    tensor_slot: TensorSlotMap,
}

/// The z-sum keys of [`Interference::keys`]: per key its [`KeyInfo`], and per
/// entry, bra group and ket group the key's index.
type Keys = (Vec<KeyInfo>, Vec<Vec<Vec<usize>>>);

/// Transposed `[b * tensors + t]` cell-id table shared across all metric
/// classes of a [`MetricCells::Table`].
enum TableIds {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl TableIds {
    #[inline(always)]
    fn get(&self, index: usize) -> usize {
        match self {
            Self::U16(ids) => usize::from(ids[index]),
            Self::U32(ids) => ids[index] as usize,
        }
    }
}

/// One metric class in carrier `T`, stored compactly and specialised for real
/// colour metrics (`im == 0` on every nonzero cell).
enum MetricClass<T> {
    /// Table metric with purely real values (uses `InterferenceRuntime::table_ids`).
    RealTable { lut: Vec<T> },
    /// Table metric with complex values (uses `InterferenceRuntime::table_ids`).
    ComplexTable { lut: Vec<Option<Complex<T>>> },
    /// Dense real matrix row-major `[b * stride + t]` (`0` for absent cells).
    RealDense { values: Vec<T>, stride: usize },
    /// Sparse real rows `rows[b] = [(t, m_re), ...]`, ascending in `t`.
    RealSparse { rows: Vec<Vec<(usize, T)>> },
    /// General sparse complex rows `rows[b] = [(t, m), ...]`, ascending in `t`.
    ComplexSparse { rows: Vec<Vec<(usize, Complex<T>)>> },
}

/// The metric classes of an interference program in a carrier.
pub struct InterferenceRuntime<T> {
    #[allow(dead_code)]
    basis: usize,
    tensors: usize,
    table_ids: Option<TableIds>,
    metrics: Vec<MetricClass<T>>,
}

#[cfg(test)]
impl<T: Carrier> InterferenceRuntime<T> {
    /// Nonzero `(t, value)` entries of `(class, b)` in ascending `t` order
    /// (for the bitwise unit-test oracles).
    fn nonzero_row(&self, class: usize, b: usize) -> Vec<(usize, Complex<T>)> {
        match &self.metrics[class] {
            MetricClass::RealTable { lut } => {
                let ids = self.table_ids.as_ref().expect("table ids");
                let base = b * self.tensors;
                (0..self.tensors)
                    .filter_map(|t| {
                        let v = &lut[ids.get(base + t)];
                        (!v.is_zero()).then(|| (t, Complex::new(v.clone(), v.zero())))
                    })
                    .collect()
            }
            MetricClass::ComplexTable { lut } => {
                let ids = self.table_ids.as_ref().expect("table ids");
                let base = b * self.tensors;
                (0..self.tensors)
                    .filter_map(|t| lut[ids.get(base + t)].clone().map(|v| (t, v)))
                    .collect()
            }
            MetricClass::RealDense { values, stride } => {
                let row = &values[b * stride..(b + 1) * stride];
                row.iter()
                    .enumerate()
                    .filter_map(|(t, v)| {
                        (!v.is_zero()).then(|| (t, Complex::new(v.clone(), v.zero())))
                    })
                    .collect()
            }
            MetricClass::RealSparse { rows } => rows[b]
                .iter()
                .map(|(t, v)| (*t, Complex::new(v.clone(), v.zero())))
                .collect(),
            MetricClass::ComplexSparse { rows } => {
                rows[b].iter().map(|(t, v)| (*t, v.clone())).collect()
            }
        }
    }
}

fn kept(exponent: i32, degree: Option<i32>, depth: Option<i32>) -> bool {
    match depth {
        None => true,
        Some(depth) => {
            degree.is_some_and(|degree| degree - depth <= exponent && exponent <= degree)
        }
    }
}

fn nc_power(exponent: i32) -> Rational {
    let three = Rational::from(3);
    let mut value = Rational::from(1);
    for _ in 0..exponent.unsigned_abs() {
        value = if exponent > 0 {
            &value * &three
        } else {
            &value / &three
        };
    }
    value
}

/// Rows per SIMD stripe of the interference contraction: 8 lanes = 1 AVX-512
/// ZMM register per real/imag vector, so 4-tensor register blocking keeps all
/// 8 accumulators in 8 ZMM registers with zero stack spills.
const SIMD_LANES: usize = 8;
/// Lanes per cache-tiled panel in [`Interference::evaluate_batch`]: each L2
/// tile of 64 ket tensors (`basis × 64 × 8 B`) is reused across up to 16
/// stripes of 8 lanes (`PANEL_LANES = 128`).
const PANEL_LANES: usize = 128;
/// Ket tensors per L2 cache tile in [`compute_z_panel`].
const T_TILE: usize = 64;

/// One point's amplitudes as [`Interference::evaluate`] reads them.
struct Point<'a, T> {
    born: &'a [Complex<T>],
    born_ket: Option<&'a [Complex<T>]>,
    born_width: usize,
    ket: &'a [Complex<T>],
    ket_width: usize,
    couplings: &'a [Complex<T>],
}

/// Real-metric 4-tensor-blocked z sums on a dense row-major matrix
/// `values[b * stride + t]` over a tile of `active_tensors` for `R` lanes.
/// Uses 8 distinct `[T; R]` register accumulators so LLVM keeps every
/// accumulator in registers across the entire `bras` sum.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn z_sums_real_dense_body<T: Carrier, const R: usize>(
    bras: &[(usize, usize)],
    values: &[T],
    stride: usize,
    keep_bra: Option<&[bool]>,
    active_tensors: &[usize],
    x_re: &[T],
    x_im: &[T],
    z_re: &mut [T],
    z_im: &mut [T],
    zero: &T,
) {
    let mut slot = 0;
    let mut chunks = active_tensors.chunks_exact(4);
    for chunk in &mut chunks {
        let (t0, t1, t2, t3) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        let mut z0_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z0_im: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z1_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z1_im: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z2_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z2_im: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z3_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z3_im: [T; R] = std::array::from_fn(|_| zero.clone());
        for &(b, j) in bras {
            if keep_bra.is_some_and(|keep| !keep[b]) {
                continue;
            }
            let row = &values[b * stride..];
            let m0 = row[t0].clone();
            let m1 = row[t1].clone();
            let m2 = row[t2].clone();
            let m3 = row[t3].clone();
            let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
            let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
            for l in 0..R {
                z0_re[l] += xr[l].clone() * &m0;
                z0_im[l] += xi[l].clone() * &m0;
                z1_re[l] += xr[l].clone() * &m1;
                z1_im[l] += xi[l].clone() * &m1;
                z2_re[l] += xr[l].clone() * &m2;
                z2_im[l] += xi[l].clone() * &m2;
                z3_re[l] += xr[l].clone() * &m3;
                z3_im[l] += xi[l].clone() * &m3;
            }
        }
        z_re[slot * R..(slot + 1) * R].clone_from_slice(&z0_re);
        z_im[slot * R..(slot + 1) * R].clone_from_slice(&z0_im);
        z_re[(slot + 1) * R..(slot + 2) * R].clone_from_slice(&z1_re);
        z_im[(slot + 1) * R..(slot + 2) * R].clone_from_slice(&z1_im);
        z_re[(slot + 2) * R..(slot + 3) * R].clone_from_slice(&z2_re);
        z_im[(slot + 2) * R..(slot + 3) * R].clone_from_slice(&z2_im);
        z_re[(slot + 3) * R..(slot + 4) * R].clone_from_slice(&z3_re);
        z_im[(slot + 3) * R..(slot + 4) * R].clone_from_slice(&z3_im);
        slot += 4;
    }
    for &t in chunks.remainder() {
        let mut zr: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut zi: [T; R] = std::array::from_fn(|_| zero.clone());
        for &(b, j) in bras {
            if keep_bra.is_some_and(|keep| !keep[b]) {
                continue;
            }
            let m = values[b * stride + t].clone();
            let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
            let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
            for l in 0..R {
                zr[l] += xr[l].clone() * &m;
                zi[l] += xi[l].clone() * &m;
            }
        }
        z_re[slot * R..(slot + 1) * R].clone_from_slice(&zr);
        z_im[slot * R..(slot + 1) * R].clone_from_slice(&zi);
        slot += 1;
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn z_sums_real_dense<T: Carrier, const R: usize>(
        bras: &[(usize, usize)],
        values: &[T],
        stride: usize,
        keep_bra: Option<&[bool]>,
        active_tensors: &[usize],
        x_re: &[T],
        x_im: &[T],
        z_re: &mut [T],
        z_im: &mut [T],
        zero: &T,
    ) => z_sums_real_dense_body;
}

/// Real-metric 4-tensor-blocked z sums on a shared `u16`/`u32` cell-id table.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn z_sums_real_table_body<T: Carrier, const R: usize>(
    bras: &[(usize, usize)],
    table_ids: &TableIds,
    lut: &[T],
    stride: usize,
    keep_bra: Option<&[bool]>,
    active_tensors: &[usize],
    x_re: &[T],
    x_im: &[T],
    z_re: &mut [T],
    z_im: &mut [T],
    zero: &T,
) {
    let mut slot = 0;
    let mut chunks = active_tensors.chunks_exact(4);
    for chunk in &mut chunks {
        let (t0, t1, t2, t3) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        let mut z0_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z0_im: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z1_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z1_im: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z2_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z2_im: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z3_re: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut z3_im: [T; R] = std::array::from_fn(|_| zero.clone());
        for &(b, j) in bras {
            if keep_bra.is_some_and(|keep| !keep[b]) {
                continue;
            }
            let base = b * stride;
            let m0 = lut[table_ids.get(base + t0)].clone();
            let m1 = lut[table_ids.get(base + t1)].clone();
            let m2 = lut[table_ids.get(base + t2)].clone();
            let m3 = lut[table_ids.get(base + t3)].clone();
            let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
            let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
            for l in 0..R {
                z0_re[l] += xr[l].clone() * &m0;
                z0_im[l] += xi[l].clone() * &m0;
                z1_re[l] += xr[l].clone() * &m1;
                z1_im[l] += xi[l].clone() * &m1;
                z2_re[l] += xr[l].clone() * &m2;
                z2_im[l] += xi[l].clone() * &m2;
                z3_re[l] += xr[l].clone() * &m3;
                z3_im[l] += xi[l].clone() * &m3;
            }
        }
        z_re[slot * R..(slot + 1) * R].clone_from_slice(&z0_re);
        z_im[slot * R..(slot + 1) * R].clone_from_slice(&z0_im);
        z_re[(slot + 1) * R..(slot + 2) * R].clone_from_slice(&z1_re);
        z_im[(slot + 1) * R..(slot + 2) * R].clone_from_slice(&z1_im);
        z_re[(slot + 2) * R..(slot + 3) * R].clone_from_slice(&z2_re);
        z_im[(slot + 2) * R..(slot + 3) * R].clone_from_slice(&z2_im);
        z_re[(slot + 3) * R..(slot + 4) * R].clone_from_slice(&z3_re);
        z_im[(slot + 3) * R..(slot + 4) * R].clone_from_slice(&z3_im);
        slot += 4;
    }
    for &t in chunks.remainder() {
        let mut zr: [T; R] = std::array::from_fn(|_| zero.clone());
        let mut zi: [T; R] = std::array::from_fn(|_| zero.clone());
        for &(b, j) in bras {
            if keep_bra.is_some_and(|keep| !keep[b]) {
                continue;
            }
            let m = lut[table_ids.get(b * stride + t)].clone();
            let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
            let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
            for l in 0..R {
                zr[l] += xr[l].clone() * &m;
                zi[l] += xi[l].clone() * &m;
            }
        }
        z_re[slot * R..(slot + 1) * R].clone_from_slice(&zr);
        z_im[slot * R..(slot + 1) * R].clone_from_slice(&zi);
        slot += 1;
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn z_sums_real_table<T: Carrier, const R: usize>(
        bras: &[(usize, usize)],
        table_ids: &TableIds,
        lut: &[T],
        stride: usize,
        keep_bra: Option<&[bool]>,
        active_tensors: &[usize],
        x_re: &[T],
        x_im: &[T],
        z_re: &mut [T],
        z_im: &mut [T],
        zero: &T,
    ) => z_sums_real_table_body;
}

/// Real sparse z sums over `tensor_slot` (only active ket tensors computed).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn z_sums_real_sparse_body<T: Carrier, const R: usize>(
    bras: &[(usize, usize)],
    metric: &[Vec<(usize, T)>],
    keep_bra: Option<&[bool]>,
    tensor_slot: &TensorSlotMap,
    x_re: &[T],
    x_im: &[T],
    z_re: &mut [T],
    z_im: &mut [T],
) {
    match tensor_slot {
        TensorSlotMap::Dense(table) => {
            let limit = table.len();
            for &(b, j) in bras {
                if keep_bra.is_some_and(|keep| !keep[b]) {
                    continue;
                }
                let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
                let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
                for (t, m_ref) in &metric[b] {
                    let t = *t;
                    if t >= limit {
                        break;
                    }
                    let slot = table[t];
                    if slot == usize::MAX {
                        continue;
                    }
                    let m = m_ref.clone();
                    let zr: &mut [T; R] = (&mut z_re[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    let zi: &mut [T; R] = (&mut z_im[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    for lane in 0..R {
                        zr[lane] += xr[lane].clone() * &m;
                        zi[lane] += xi[lane].clone() * &m;
                    }
                }
            }
        }
        TensorSlotMap::Sparse(map) => {
            for &(b, j) in bras {
                if keep_bra.is_some_and(|keep| !keep[b]) {
                    continue;
                }
                let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
                let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
                for (t, m_ref) in &metric[b] {
                    let Some(&slot) = map.get(t) else {
                        continue;
                    };
                    let m = m_ref.clone();
                    let zr: &mut [T; R] = (&mut z_re[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    let zi: &mut [T; R] = (&mut z_im[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    for lane in 0..R {
                        zr[lane] += xr[lane].clone() * &m;
                        zi[lane] += xi[lane].clone() * &m;
                    }
                }
            }
        }
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn z_sums_real_sparse<T: Carrier, const R: usize>(
        bras: &[(usize, usize)],
        metric: &[Vec<(usize, T)>],
        keep_bra: Option<&[bool]>,
        tensor_slot: &TensorSlotMap,
        x_re: &[T],
        x_im: &[T],
        z_re: &mut [T],
        z_im: &mut [T],
    ) => z_sums_real_sparse_body;
}

/// Complex sparse z sums over `tensor_slot`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn z_sums_complex_sparse_body<T: Carrier, const R: usize>(
    bras: &[(usize, usize)],
    metric: &[Vec<(usize, Complex<T>)>],
    keep_bra: Option<&[bool]>,
    tensor_slot: &TensorSlotMap,
    x_re: &[T],
    x_im: &[T],
    z_re: &mut [T],
    z_im: &mut [T],
) {
    match tensor_slot {
        TensorSlotMap::Dense(table) => {
            let limit = table.len();
            for &(b, j) in bras {
                if keep_bra.is_some_and(|keep| !keep[b]) {
                    continue;
                }
                let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
                let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
                for (t, m) in &metric[b] {
                    let t = *t;
                    if t >= limit {
                        break;
                    }
                    let slot = table[t];
                    if slot == usize::MAX {
                        continue;
                    }
                    let mr = m.re.clone();
                    let mi = m.im.clone();
                    let zr: &mut [T; R] = (&mut z_re[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    let zi: &mut [T; R] = (&mut z_im[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    for lane in 0..R {
                        zr[lane] += xr[lane].clone() * &mr - xi[lane].clone() * &mi;
                        zi[lane] += xr[lane].clone() * &mi + xi[lane].clone() * &mr;
                    }
                }
            }
        }
        TensorSlotMap::Sparse(map) => {
            for &(b, j) in bras {
                if keep_bra.is_some_and(|keep| !keep[b]) {
                    continue;
                }
                let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
                let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
                for (t, m) in &metric[b] {
                    let Some(&slot) = map.get(t) else {
                        continue;
                    };
                    let mr = m.re.clone();
                    let mi = m.im.clone();
                    let zr: &mut [T; R] = (&mut z_re[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    let zi: &mut [T; R] = (&mut z_im[slot * R..][..R])
                        .try_into()
                        .expect("a lane block");
                    for lane in 0..R {
                        zr[lane] += xr[lane].clone() * &mr - xi[lane].clone() * &mi;
                        zi[lane] += xr[lane].clone() * &mi + xi[lane].clone() * &mr;
                    }
                }
            }
        }
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn z_sums_complex_sparse<T: Carrier, const R: usize>(
        bras: &[(usize, usize)],
        metric: &[Vec<(usize, Complex<T>)>],
        keep_bra: Option<&[bool]>,
        tensor_slot: &TensorSlotMap,
        x_re: &[T],
        x_im: &[T],
        z_re: &mut [T],
        z_im: &mut [T],
    ) => z_sums_complex_sparse_body;
}

/// Complex table z sums over `active_tensors`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn z_sums_complex_table_body<T: Carrier, const R: usize>(
    bras: &[(usize, usize)],
    table_ids: &TableIds,
    lut: &[Option<Complex<T>>],
    stride: usize,
    keep_bra: Option<&[bool]>,
    active_tensors: &[usize],
    x_re: &[T],
    x_im: &[T],
    z_re: &mut [T],
    z_im: &mut [T],
) {
    for &(b, j) in bras {
        if keep_bra.is_some_and(|keep| !keep[b]) {
            continue;
        }
        let base = b * stride;
        let xr: &[T; R] = x_re[j * R..][..R].try_into().expect("a lane block");
        let xi: &[T; R] = x_im[j * R..][..R].try_into().expect("a lane block");
        for (slot, &t) in active_tensors.iter().enumerate() {
            let Some(m) = &lut[table_ids.get(base + t)] else {
                continue;
            };
            let mr = m.re.clone();
            let mi = m.im.clone();
            let zr: &mut [T; R] = (&mut z_re[slot * R..][..R])
                .try_into()
                .expect("a lane block");
            let zi: &mut [T; R] = (&mut z_im[slot * R..][..R])
                .try_into()
                .expect("a lane block");
            for lane in 0..R {
                zr[lane] += xr[lane].clone() * &mr - xi[lane].clone() * &mi;
                zi[lane] += xr[lane].clone() * &mi + xi[lane].clone() * &mr;
            }
        }
    }
}

dispatched! {
    #[allow(clippy::too_many_arguments)]
    fn z_sums_complex_table<T: Carrier, const R: usize>(
        bras: &[(usize, usize)],
        table_ids: &TableIds,
        lut: &[Option<Complex<T>>],
        stride: usize,
        keep_bra: Option<&[bool]>,
        active_tensors: &[usize],
        x_re: &[T],
        x_im: &[T],
        z_re: &mut [T],
        z_im: &mut [T],
    ) => z_sums_complex_table_body;
}

/// Compute `z` for one key over a stripe of `R` lanes (`R` in {1, 2, 4, 8}).
#[allow(clippy::too_many_arguments)]
fn compute_z_stripe<T: Carrier, const R: usize>(
    bras: &[(usize, usize)],
    runtime: &InterferenceRuntime<T>,
    class: usize,
    keep_bra: Option<&[bool]>,
    active_tensors: &[usize],
    tensor_slot: &TensorSlotMap,
    x_re: &[T],
    x_im: &[T],
    z_re: &mut [T],
    z_im: &mut [T],
    zero: &T,
) {
    match &runtime.metrics[class] {
        MetricClass::RealDense { values, stride } => z_sums_real_dense::<T, R>(
            bras,
            values,
            *stride,
            keep_bra,
            active_tensors,
            x_re,
            x_im,
            z_re,
            z_im,
            zero,
        ),
        MetricClass::RealTable { lut } => z_sums_real_table::<T, R>(
            bras,
            runtime.table_ids.as_ref().expect("table ids"),
            lut,
            runtime.tensors,
            keep_bra,
            active_tensors,
            x_re,
            x_im,
            z_re,
            z_im,
            zero,
        ),
        MetricClass::RealSparse { rows } => {
            z_sums_real_sparse::<T, R>(bras, rows, keep_bra, tensor_slot, x_re, x_im, z_re, z_im)
        }
        MetricClass::ComplexSparse { rows } => {
            z_sums_complex_sparse::<T, R>(bras, rows, keep_bra, tensor_slot, x_re, x_im, z_re, z_im)
        }
        MetricClass::ComplexTable { lut } => z_sums_complex_table::<T, R>(
            bras,
            runtime.table_ids.as_ref().expect("table ids"),
            lut,
            runtime.tensors,
            keep_bra,
            active_tensors,
            x_re,
            x_im,
            z_re,
            z_im,
        ),
    }
}

/// Compute `z` for one key over `stripes` blocks of `SIMD_LANES` lanes,
/// tiling `active_tensors` in outer L2 chunks of [`T_TILE`] for dense/table
/// real metrics so each tile of `M` stays L2-resident across all stripes.
#[allow(clippy::too_many_arguments)]
fn compute_z_panel<T: Carrier>(
    bras: &[(usize, usize)],
    runtime: &InterferenceRuntime<T>,
    class: usize,
    keep_bra: Option<&[bool]>,
    key: &KeyInfo,
    x_stripes_re: &[Vec<T>],
    x_stripes_im: &[Vec<T>],
    stripe_widths: &[usize],
    zero: &T,
) -> Vec<(Vec<T>, Vec<T>)> {
    let n_active = key.active_tensors.len();
    let n_stripes = stripe_widths.len();
    let mut out: Vec<(Vec<T>, Vec<T>)> = stripe_widths
        .iter()
        .map(|&lanes| {
            (
                vec![zero.clone(); n_active * lanes],
                vec![zero.clone(); n_active * lanes],
            )
        })
        .collect();
    if n_active == 0 || bras.is_empty() {
        return out;
    }
    let tiled = matches!(
        runtime.metrics[class],
        MetricClass::RealDense { .. } | MetricClass::RealTable { .. }
    );
    if tiled && n_stripes > 1 {
        // Outer loop over L2 tiles of ket tensors, inner over all stripes in
        // the panel so the tile of `M` stays hot in L2 across every stripe.
        for tile_start in (0..n_active).step_by(T_TILE) {
            let tile_end = (tile_start + T_TILE).min(n_active);
            let tile = &key.active_tensors[tile_start..tile_end];
            for s in 0..n_stripes {
                let lanes = stripe_widths[s];
                let (ref mut z_re, ref mut z_im) = out[s];
                let zr = &mut z_re[tile_start * lanes..tile_end * lanes];
                let zi = &mut z_im[tile_start * lanes..tile_end * lanes];
                match lanes {
                    1 => compute_z_stripe::<T, 1>(
                        bras,
                        runtime,
                        class,
                        keep_bra,
                        tile,
                        &key.tensor_slot,
                        &x_stripes_re[s],
                        &x_stripes_im[s],
                        zr,
                        zi,
                        zero,
                    ),
                    2 => compute_z_stripe::<T, 2>(
                        bras,
                        runtime,
                        class,
                        keep_bra,
                        tile,
                        &key.tensor_slot,
                        &x_stripes_re[s],
                        &x_stripes_im[s],
                        zr,
                        zi,
                        zero,
                    ),
                    4 => compute_z_stripe::<T, 4>(
                        bras,
                        runtime,
                        class,
                        keep_bra,
                        tile,
                        &key.tensor_slot,
                        &x_stripes_re[s],
                        &x_stripes_im[s],
                        zr,
                        zi,
                        zero,
                    ),
                    _ => compute_z_stripe::<T, SIMD_LANES>(
                        bras,
                        runtime,
                        class,
                        keep_bra,
                        tile,
                        &key.tensor_slot,
                        &x_stripes_re[s],
                        &x_stripes_im[s],
                        zr,
                        zi,
                        zero,
                    ),
                }
            }
        }
        return out;
    }
    for s in 0..n_stripes {
        let lanes = stripe_widths[s];
        let (ref mut z_re, ref mut z_im) = out[s];
        match lanes {
            1 => compute_z_stripe::<T, 1>(
                bras,
                runtime,
                class,
                keep_bra,
                &key.active_tensors,
                &key.tensor_slot,
                &x_stripes_re[s],
                &x_stripes_im[s],
                z_re,
                z_im,
                zero,
            ),
            2 => compute_z_stripe::<T, 2>(
                bras,
                runtime,
                class,
                keep_bra,
                &key.active_tensors,
                &key.tensor_slot,
                &x_stripes_re[s],
                &x_stripes_im[s],
                z_re,
                z_im,
                zero,
            ),
            4 => compute_z_stripe::<T, 4>(
                bras,
                runtime,
                class,
                keep_bra,
                &key.active_tensors,
                &key.tensor_slot,
                &x_stripes_re[s],
                &x_stripes_im[s],
                z_re,
                z_im,
                zero,
            ),
            _ => compute_z_stripe::<T, SIMD_LANES>(
                bras,
                runtime,
                class,
                keep_bra,
                &key.active_tensors,
                &key.tensor_slot,
                &x_stripes_re[s],
                &x_stripes_im[s],
                z_re,
                z_im,
                zero,
            ),
        }
    }
    out
}

fn groups(
    components: impl Iterator<Item = (usize, usize, i32, usize)>,
    count: usize,
) -> Vec<Groups> {
    // (owner, tensor, power, component)
    let mut out: Vec<BTreeMap<i32, Vec<(usize, usize)>>> = vec![BTreeMap::new(); count];
    for (owner, tensor, power, component) in components {
        out[owner]
            .entry(power)
            .or_default()
            .push((tensor, component));
    }
    out.into_iter()
        .map(|groups| groups.into_iter().collect())
        .collect()
}

impl Interference {
    /// Validate and index an interference program. `born` is (basis
    /// element, Born order, N_c power) per Born component, `ket` (ket
    /// tensor, vector, N_c power) per ket component; `entries` are
    /// (kind, bra order, vector or Born order, coupling, grade, output,
    /// degree).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        basis: usize,
        orders: usize,
        tensors: usize,
        cells: MetricCells,
        born: &[(usize, usize, i32)],
        ket: &[(usize, usize, i32)],
        vectors: usize,
        entries: Vec<Entry>,
        outputs: Vec<i32>,
        couplings: usize,
        depth: Option<i32>,
    ) -> RusticolResult<Self> {
        if tensors < basis {
            return Err(invalid("the ket tensors start with the Born basis"));
        }
        match &cells {
            MetricCells::List(cells) => {
                if cells.iter().any(|&(b, t, _, _)| b >= basis || t >= tensors) {
                    return Err(invalid("overlap cell outside the basis or the ket tensors"));
                }
            }
            MetricCells::Table { values, ids } => {
                if ids.len() != tensors
                    || ids.iter().any(|row| {
                        row.len() != basis || row.iter().any(|&id| id as usize >= values.len())
                    })
                {
                    return Err(invalid(
                        "an overlap table needs one cell index per ket tensor and basis element",
                    ));
                }
            }
        }
        if born.iter().any(|&(b, o, _)| b >= basis || o >= orders) {
            return Err(invalid("Born component"));
        }
        if ket.iter().any(|&(t, v, _)| t >= tensors || v >= vectors) {
            return Err(invalid("ket component"));
        }
        let bra = groups(
            born.iter().enumerate().map(|(j, &(b, o, p))| (o, b, p, j)),
            orders,
        );
        let vector_groups = groups(
            ket.iter().enumerate().map(|(k, &(t, v, q))| (v, t, q, k)),
            vectors,
        );
        let mut class_index: BTreeMap<(Option<i32>, i32), usize> = BTreeMap::new();
        let mut classes = Vec::with_capacity(entries.len());
        for entry in &entries {
            let valid = entry.bra < orders
                && entry.output < outputs.len()
                && entry.coupling.is_none_or(|c| c < couplings)
                && match entry.ket {
                    Ket::Vector(v) => v < vectors && entry.coupling.is_none(),
                    Ket::Born(o) => o < orders,
                };
            if !valid {
                return Err(invalid("interference entry"));
            }
            let kets = match entry.ket {
                Ket::Vector(v) => &vector_groups[v],
                Ket::Born(o) => &bra[o],
            };
            let per_bra = bra[entry.bra]
                .iter()
                .map(|(p, _)| {
                    kets.iter()
                        .map(|(q, _)| {
                            let key = (entry.degree, p + q + entry.grade);
                            let next = class_index.len();
                            *class_index.entry(key).or_insert(next)
                        })
                        .collect()
                })
                .collect();
            classes.push(per_bra);
        }
        let mut class_keys = vec![(None, 0); class_index.len()];
        for (key, index) in class_index {
            class_keys[index] = key;
        }
        Ok(Self {
            basis,
            tensors,
            cells,
            bra,
            vectors: vector_groups,
            entries,
            classes,
            class_keys,
            depth,
            outputs,
            keys: Default::default(),
        })
    }

    /// Number of outputs.
    pub fn outputs(&self) -> &[i32] {
        &self.outputs
    }

    /// Whether every exact colour-metric cell in this interference program is
    /// strictly real (`im == 0`).
    pub(crate) fn is_real_metric(&self) -> bool {
        match &self.cells {
            MetricCells::List(cells) => cells.iter().all(|(_, _, _, v)| v[1].is_zero()),
            MetricCells::Table { values, .. } => values
                .iter()
                .all(|terms| terms.iter().all(|(_, v)| v[1].is_zero())),
        }
    }

    /// Coupling slots referenced by `Ket::Born` (external-field insertion)
    /// entries, along with whether any `Ket::Vector` entry carries an explicit
    /// coupling multiplier.
    pub(crate) fn coupling_entry_constraints(&self) -> (Vec<usize>, Vec<usize>) {
        let mut born_slots = Vec::new();
        let mut vector_slots = Vec::new();
        for entry in &self.entries {
            if let Some(slot) = entry.coupling {
                match entry.ket {
                    Ket::Born(_) => born_slots.push(slot),
                    Ket::Vector(_) => vector_slots.push(slot),
                }
            }
        }
        born_slots.sort_unstable();
        born_slots.dedup();
        vector_slots.sort_unstable();
        vector_slots.dedup();
        (born_slots, vector_slots)
    }

    /// Per ket component (`0..components`, the `ket` of [`Self::new`])
    /// whether an entry can read it: a vector entry of its vector, a Born
    /// component (basis element `b`, power `p`) of the entry's bra order and
    /// a nonzero overlap cell `<b|t>` of power `n` that the projection keeps
    /// at `n + p + q + grade` (`native_trees._live_ket`, the rule that
    /// prunes the other components). Any other component meets only zero
    /// metric cells. Conservative: cells that cancel in a class count as
    /// read.
    pub(crate) fn read_ket_components(&self, components: usize) -> Vec<bool> {
        // Per (ket tensor, basis element) the powers of its nonzero cells.
        let mut powers: BTreeMap<(usize, usize), BTreeSet<i32>> = BTreeMap::new();
        match &self.cells {
            MetricCells::List(cells) => {
                for (b, t, n, value) in cells {
                    if !(value[0].is_zero() && value[1].is_zero()) {
                        powers.entry((*t, *b)).or_default().insert(*n);
                    }
                }
            }
            MetricCells::Table { values, ids } => {
                for (t, row) in ids.iter().enumerate() {
                    for (b, &id) in row.iter().enumerate() {
                        for (n, value) in &values[id as usize] {
                            if !(value[0].is_zero() && value[1].is_zero()) {
                                powers.entry((t, b)).or_default().insert(*n);
                            }
                        }
                    }
                }
            }
        }
        let mut read = vec![false; components];
        for entry in &self.entries {
            let Ket::Vector(v) = entry.ket else {
                continue;
            };
            for (q, kets) in &self.vectors[v] {
                for &(t, k) in kets {
                    if read[k] {
                        continue;
                    }
                    read[k] = self.bra[entry.bra].iter().any(|(p, bras)| {
                        bras.iter().any(|&(b, _)| {
                            powers.get(&(t, b)).is_some_and(|ns| {
                                ns.iter().any(|n| {
                                    kept(n + p + q + entry.grade, entry.degree, self.depth)
                                })
                            })
                        })
                    });
                }
            }
        }
        read
    }

    /// The metric classes in carrier `T`: per class, the exact sum of each
    /// (b, t) cell's kept powers times `3^e`, cast once. Table metrics share
    /// one transposed `u16`/`u32` cell-id array across all classes (saving
    /// gigabytes on high-multiplicity full-colour processes) and store only a
    /// compact per-class LUT; real metrics use real-only layouts.
    pub fn runtime<T: Carrier>(&self, zero: &T) -> InterferenceRuntime<T> {
        let table_ids = match &self.cells {
            MetricCells::Table { values, ids } => {
                let total = self.basis * self.tensors;
                if values.len() <= u16::MAX as usize {
                    let mut bt = vec![0u16; total];
                    for (t, row) in ids.iter().enumerate() {
                        for (b, &id) in row.iter().enumerate() {
                            bt[b * self.tensors + t] = id as u16;
                        }
                    }
                    Some(TableIds::U16(bt))
                } else {
                    let mut bt = vec![0u32; total];
                    for (t, row) in ids.iter().enumerate() {
                        for (b, &id) in row.iter().enumerate() {
                            bt[b * self.tensors + t] = id;
                        }
                    }
                    Some(TableIds::U32(bt))
                }
            }
            MetricCells::List(_) => None,
        };
        let metrics = self
            .class_keys
            .iter()
            .map(|&(degree, shift)| {
                let sum = |cell: &[(i32, [Rational; 2])]| -> [Rational; 2] {
                    let mut out = [Rational::from(0), Rational::from(0)];
                    for (power, [re, im]) in cell {
                        let exponent = power + shift;
                        if !kept(exponent, degree, self.depth) {
                            continue;
                        }
                        let scale = nc_power(exponent);
                        out[0] = &out[0] + &(re * &scale);
                        out[1] = &out[1] + &(im * &scale);
                    }
                    out
                };
                match &self.cells {
                    MetricCells::List(cells) => {
                        let mut rows: Vec<BTreeMap<usize, [Rational; 2]>> =
                            vec![BTreeMap::new(); self.basis];
                        for (b, t, power, [re, im]) in cells {
                            let exponent = power + shift;
                            if !kept(exponent, degree, self.depth) {
                                continue;
                            }
                            let scale = nc_power(exponent);
                            let cell = rows[*b]
                                .entry(*t)
                                .or_insert_with(|| [Rational::from(0), Rational::from(0)]);
                            cell[0] = &cell[0] + &(re * &scale);
                            cell[1] = &cell[1] + &(im * &scale);
                        }
                        let mut all_real = true;
                        let mut nnz = 0usize;
                        for row in &rows {
                            for cell in row.values() {
                                if !cell[0].is_zero() || !cell[1].is_zero() {
                                    nnz += 1;
                                    if !cell[1].is_zero() {
                                        all_real = false;
                                    }
                                }
                            }
                        }
                        let dense_cells = self.basis.saturating_mul(self.tensors);
                        let dense_bytes = dense_cells.saturating_mul(std::mem::size_of::<T>());
                        if all_real && nnz * 2 >= dense_cells && dense_bytes <= 64 * 1024 * 1024 {
                            let mut values = vec![zero.clone(); dense_cells];
                            for (b, row) in rows.into_iter().enumerate() {
                                for (t, [re, _]) in row {
                                    if !re.is_zero() {
                                        values[b * self.tensors + t] = cast(zero, &re);
                                    }
                                }
                            }
                            MetricClass::RealDense {
                                values,
                                stride: self.tensors,
                            }
                        } else if all_real {
                            let sparse = rows
                                .into_iter()
                                .map(|row| {
                                    row.into_iter()
                                        .filter_map(|(t, [re, _])| {
                                            (!re.is_zero()).then(|| (t, cast(zero, &re)))
                                        })
                                        .collect()
                                })
                                .collect();
                            MetricClass::RealSparse { rows: sparse }
                        } else {
                            let sparse = rows
                                .into_iter()
                                .map(|row| {
                                    row.into_iter()
                                        .filter_map(|(t, [re, im])| {
                                            (!re.is_zero() || !im.is_zero()).then(|| {
                                                (t, Complex::new(cast(zero, &re), cast(zero, &im)))
                                            })
                                        })
                                        .collect()
                                })
                                .collect();
                            MetricClass::ComplexSparse { rows: sparse }
                        }
                    }
                    MetricCells::Table { values, .. } => {
                        let summed: Vec<[Rational; 2]> =
                            values.iter().map(|cell| sum(cell)).collect();
                        let all_real = summed.iter().all(|[_, im]| im.is_zero());
                        if all_real {
                            let lut = summed
                                .iter()
                                .map(|[re, _]| {
                                    if re.is_zero() {
                                        zero.clone()
                                    } else {
                                        cast(zero, re)
                                    }
                                })
                                .collect();
                            MetricClass::RealTable { lut }
                        } else {
                            let lut = summed
                                .iter()
                                .map(|[re, im]| {
                                    (!re.is_zero() || !im.is_zero())
                                        .then(|| Complex::new(cast(zero, re), cast(zero, im)))
                                })
                                .collect();
                            MetricClass::ComplexTable { lut }
                        }
                    }
                }
            })
            .collect();
        InterferenceRuntime {
            basis: self.basis,
            tensors: self.tensors,
            table_ids,
            metrics,
        }
    }

    /// The complex sums `sum_rows c <A0(bra)|M|ket>` of one point per output
    /// (an observable column's interferences, `loops/v2/native_observables`):
    /// `born` holds `rows x born components` (the bra; `born_ket`, when
    /// given, the external-field insertions' Born ket, else `born`), `ket`
    /// `rows x ket components`, `couplings` the point's coupling slots.
    /// `keep_rows` restricts the rows (helicity-resolved columns, a spin
    /// source's fixed row) and `keep_bra` the bra's basis elements
    /// (leading-colour resolved columns; the ket is never masked). Without `poles`, outputs of a
    /// nonzero epsilon power stay zero. Not divided by the average.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_complex<T: Carrier>(
        &self,
        runtime: &InterferenceRuntime<T>,
        born: &[Complex<T>],
        born_ket: Option<&[Complex<T>]>,
        born_width: usize,
        ket: &[Complex<T>],
        ket_width: usize,
        keep_rows: &[bool],
        keep_bra: Option<&[bool]>,
        couplings: &[Complex<T>],
        poles: bool,
        zero: &T,
    ) -> Vec<Complex<T>>
    where
        Complex<T>: Real,
    {
        let czero = Complex::new(zero.clone(), zero.clone());
        let rows: Vec<usize> = (0..keep_rows.len()).filter(|&row| keep_rows[row]).collect();
        let point = Point {
            born,
            born_ket,
            born_width,
            ket,
            ket_width,
            couplings,
        };
        let per_row = self.rows(
            runtime,
            &point,
            &rows,
            keep_bra,
            poles,
            zero,
            |out, entry, value| {
                out[entry.output] += value;
            },
            &czero,
        );
        let mut out = vec![czero; self.outputs.len()];
        for row in per_row {
            for (total, value) in out.iter_mut().zip(row) {
                *total += value;
            }
        }
        out
    }

    /// Number of basis elements of the bra.
    pub fn basis(&self) -> usize {
        self.basis
    }

    /// The overlap cells of the program's metric.
    pub fn cells(&self) -> &MetricCells {
        &self.cells
    }

    /// The outputs of one point: `born` holds `rows x born components` (the
    /// bra; `born_ket`, when given, the external-field insertions' Born ket,
    /// else `born`: the loop-side Born of `trees::TreeProgram::
    /// inputs_loop_side`), `ket` `rows x ket components`, `couplings` the
    /// point's coupling slots. Without `poles`, outputs of a nonzero epsilon power stay zero.
    /// Not divided by the average.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate<T: Carrier>(
        &self,
        runtime: &InterferenceRuntime<T>,
        born: &[Complex<T>],
        born_ket: Option<&[Complex<T>]>,
        born_width: usize,
        ket: &[Complex<T>],
        ket_width: usize,
        rows: usize,
        couplings: &[Complex<T>],
        poles: bool,
        zero: &T,
    ) -> Vec<T>
    where
        Complex<T>: Real,
    {
        let rows: Vec<usize> = (0..rows).collect();
        let point = Point {
            born,
            born_ket,
            born_width,
            ket,
            ket_width,
            couplings,
        };
        let per_row = self.rows(
            runtime,
            &point,
            &rows,
            None,
            poles,
            zero,
            |out, entry, value| {
                out[entry.output] += value.re.clone() + value.re;
            },
            zero,
        );
        let mut out = vec![zero.clone(); self.outputs.len()];
        for row in per_row {
            for (total, value) in out.iter_mut().zip(row) {
                *total += value;
            }
        }
        out
    }

    /// Evaluate [`Self::evaluate`] across a whole batch of points simultaneously,
    /// streaming each L2 metric tile once per panel of live `(point, row)` pairs
    /// across all points and skipping rows whose Born amplitude vanishes.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_batch<T: Carrier>(
        &self,
        runtime: &InterferenceRuntime<T>,
        born: &[Vec<Complex<T>>],
        born_ket: Option<&[Vec<Complex<T>>]>,
        born_width: usize,
        ket: &[Vec<Complex<T>>],
        ket_width: usize,
        rows: usize,
        kept_rows: Option<&[Option<&[bool]>]>,
        couplings: &[Vec<Complex<T>>],
        poles: bool,
        zero: &T,
    ) -> Vec<Vec<T>>
    where
        Complex<T>: Real,
    {
        let points = born.len();
        let mut results = vec![vec![zero.clone(); self.outputs.len()]; points];
        if points == 0 || rows == 0 || self.outputs.is_empty() {
            return results;
        }
        let (keys, per_entry) = self.keys(poles);
        let czero = Complex::new(zero.clone(), zero.clone());
        // Collect all live (point, row) pairs where row is kept and bra Born is
        // non-zero (dead zero-Born rows contribute exact zero).
        let mut live: Vec<(usize, usize)> = Vec::with_capacity(points * rows);
        for p in 0..points {
            let keep = kept_rows.and_then(|k| k[p]);
            let a_pt = &born[p];
            for r in 0..rows {
                if keep.is_some_and(|flags| !flags[r]) {
                    continue;
                }
                let slice = &a_pt[r * born_width..(r + 1) * born_width];
                if slice.iter().any(|z| !z.re.is_zero() || !z.im.is_zero()) {
                    live.push((p, r));
                }
            }
        }
        if live.is_empty() {
            return results;
        }
        let panels: Vec<&[(usize, usize)]> = live.chunks(PANEL_LANES).collect();
        let nested = if panels.len() < rayon::current_num_threads() {
            1
        } else {
            usize::MAX
        };
        let per_pair: Vec<Vec<(usize, Vec<T>)>> = panels
            .par_iter()
            .map(|panel| {
                let stripes: Vec<&[(usize, usize)]> = panel.chunks(SIMD_LANES).collect();
                let stripe_widths: Vec<usize> = stripes
                    .iter()
                    .map(|s| s.len().next_power_of_two().min(SIMD_LANES))
                    .collect();
                let mut x_stripes_re = Vec::with_capacity(stripes.len());
                let mut x_stripes_im = Vec::with_capacity(stripes.len());
                for (stripe, &lanes) in stripes.iter().zip(&stripe_widths) {
                    let mut x_re = vec![zero.clone(); born_width * lanes];
                    let mut x_im = vec![zero.clone(); born_width * lanes];
                    for (lane, &(p, row)) in stripe.iter().enumerate() {
                        let a = &born[p][row * born_width..][..born_width];
                        for (j, value) in a.iter().enumerate() {
                            let x = value.conj();
                            x_re[j * lanes + lane] = x.re;
                            x_im[j * lanes + lane] = x.im;
                        }
                    }
                    x_stripes_re.push(x_re);
                    x_stripes_im.push(x_im);
                }
                let zs: Vec<Vec<(Vec<T>, Vec<T>)>> = keys
                    .par_iter()
                    .with_min_len(nested)
                    .map(|key| {
                        compute_z_panel(
                            &self.bra[key.bra][key.group].1,
                            runtime,
                            key.class,
                            None,
                            key,
                            &x_stripes_re,
                            &x_stripes_im,
                            &stripe_widths,
                            zero,
                        )
                    })
                    .collect();
                let mut panel_out = Vec::with_capacity(panel.len());
                for (s, (stripe, &lanes)) in stripes.iter().zip(&stripe_widths).enumerate() {
                    for (lane, &(p, row)) in stripe.iter().enumerate() {
                        let a = &born[p][row * born_width..][..born_width];
                        let b = born_ket.map_or(a, |bk| &bk[p][row * born_width..][..born_width]);
                        let k = &ket[p][row * ket_width..][..ket_width];
                        let pt_couplings = &couplings[p];
                        let mut out = vec![zero.clone(); self.outputs.len()];
                        for (entry, groups) in self.entries.iter().zip(per_entry) {
                            if !poles && self.outputs[entry.output] != 0 {
                                continue;
                            }
                            let (kets, values) = match entry.ket {
                                Ket::Vector(v) => (&self.vectors[v], k),
                                Ket::Born(o) => (&self.bra[o], b),
                            };
                            let mut value = czero.clone();
                            for group_keys in groups {
                                for ((_q, components), &key_id) in kets.iter().zip(group_keys) {
                                    let (z_re, z_im) = &zs[key_id][s];
                                    let slots = &keys[key_id].tensor_slot;
                                    for &(t, c) in components {
                                        let slot = slots.get(t).expect("active ket tensor");
                                        let z = Complex::new(
                                            z_re[slot * lanes + lane].clone(),
                                            z_im[slot * lanes + lane].clone(),
                                        );
                                        value += z * values[c].clone();
                                    }
                                }
                            }
                            if let Some(c) = entry.coupling {
                                value = pt_couplings[c].clone() * value;
                            }
                            out[entry.output] += value.re.clone() + value.re;
                        }
                        panel_out.push((p, out));
                    }
                }
                panel_out
            })
            .collect();
        // Sum in original (point, row) order for bitwise determinism.
        for panel in per_pair {
            for (p, row_out) in panel {
                for (total, val) in results[p].iter_mut().zip(row_out) {
                    *total += val;
                }
            }
        }
        results
    }

    /// The z sums each kept entry reads: per key `(bra order, bra group,
    /// metric class)` the exact sorted ket tensors its kets read (never
    /// computing unreferenced ket tensors), and per entry, bra group and ket
    /// group the key's index.
    fn keys(&self, poles: bool) -> &Keys {
        self.keys[usize::from(poles)].get_or_init(|| self.build_keys(poles))
    }

    fn build_keys(&self, poles: bool) -> Keys {
        let mut index: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
        let mut used_tensors: Vec<BTreeSet<usize>> = Vec::new();
        let mut per_entry = Vec::with_capacity(self.entries.len());
        for (entry, classes) in self.entries.iter().zip(&self.classes) {
            if !poles && self.outputs[entry.output] != 0 {
                per_entry.push(Vec::new());
                continue;
            }
            let kets = match entry.ket {
                Ket::Vector(v) => &self.vectors[v],
                Ket::Born(o) => &self.bra[o],
            };
            let groups = classes
                .iter()
                .enumerate()
                .map(|(g, classes)| {
                    kets.iter()
                        .zip(classes)
                        .map(|((_q, components), &class)| {
                            let next = index.len();
                            let key = *index.entry((entry.bra, g, class)).or_insert(next);
                            if key == used_tensors.len() {
                                used_tensors.push(BTreeSet::new());
                            }
                            let set = &mut used_tensors[key];
                            for &(t, _) in components {
                                set.insert(t);
                            }
                            key
                        })
                        .collect()
                })
                .collect();
            per_entry.push(groups);
        }
        let mut keys: Vec<KeyInfo> = (0..index.len())
            .map(|_| KeyInfo {
                bra: 0,
                group: 0,
                class: 0,
                active_tensors: Vec::new(),
                tensor_slot: TensorSlotMap::Dense(Vec::new()),
            })
            .collect();
        for ((bra, group, class), at) in index {
            let active_tensors: Vec<usize> = used_tensors[at].iter().copied().collect();
            let tensor_slot = TensorSlotMap::build(&active_tensors);
            keys[at] = KeyInfo {
                bra,
                group,
                class,
                active_tensors,
                tensor_slot,
            };
        }
        (keys, per_entry)
    }

    /// Per kept row (in `rows` order) the outputs `combine` accumulates
    /// from each kept entry's `c <A0(bra)|M|ket>`, in cache-tiled panels of
    /// [`PANEL_LANES`] rows (stripes of [`SIMD_LANES`]) on the rayon pool.
    #[allow(clippy::too_many_arguments)]
    fn rows<T: Carrier, O: Clone + Send>(
        &self,
        runtime: &InterferenceRuntime<T>,
        point: &Point<'_, T>,
        rows: &[usize],
        keep_bra: Option<&[bool]>,
        poles: bool,
        zero: &T,
        combine: impl Fn(&mut [O], &Entry, Complex<T>) + Sync,
        out_zero: &O,
    ) -> Vec<Vec<O>>
    where
        Complex<T>: Real,
        O: Sync,
    {
        let (keys, per_entry) = self.keys(poles);
        let czero = Complex::new(zero.clone(), zero.clone());
        let panels: Vec<&[usize]> = rows.chunks(PANEL_LANES).collect();
        let nested = if panels.len() < rayon::current_num_threads() {
            1
        } else {
            usize::MAX
        };
        panels
            .par_iter()
            .map(|panel| {
                let stripes: Vec<&[usize]> = panel.chunks(SIMD_LANES).collect();
                let stripe_widths: Vec<usize> = stripes
                    .iter()
                    .map(|s| s.len().next_power_of_two().min(SIMD_LANES))
                    .collect();
                let mut x_stripes_re = Vec::with_capacity(stripes.len());
                let mut x_stripes_im = Vec::with_capacity(stripes.len());
                for (stripe, &lanes) in stripes.iter().zip(&stripe_widths) {
                    let mut x_re = vec![zero.clone(); point.born_width * lanes];
                    let mut x_im = vec![zero.clone(); point.born_width * lanes];
                    for (lane, &row) in stripe.iter().enumerate() {
                        let a = &point.born[row * point.born_width..][..point.born_width];
                        for (j, value) in a.iter().enumerate() {
                            let x = value.conj();
                            x_re[j * lanes + lane] = x.re;
                            x_im[j * lanes + lane] = x.im;
                        }
                    }
                    x_stripes_re.push(x_re);
                    x_stripes_im.push(x_im);
                }
                let zs: Vec<Vec<(Vec<T>, Vec<T>)>> = keys
                    .par_iter()
                    .with_min_len(nested)
                    .map(|key| {
                        compute_z_panel(
                            &self.bra[key.bra][key.group].1,
                            runtime,
                            key.class,
                            keep_bra,
                            key,
                            &x_stripes_re,
                            &x_stripes_im,
                            &stripe_widths,
                            zero,
                        )
                    })
                    .collect();
                let mut out_rows = Vec::with_capacity(panel.len());
                for (s, (stripe, &lanes)) in stripes.iter().zip(&stripe_widths).enumerate() {
                    let stripe_rows: Vec<Vec<O>> = stripe
                        .par_iter()
                        .with_min_len(nested)
                        .enumerate()
                        .map(|(lane, &row)| {
                            let a = &point.born[row * point.born_width..][..point.born_width];
                            let b = point.born_ket.map_or(a, |born| {
                                &born[row * point.born_width..][..point.born_width]
                            });
                            let k = &point.ket[row * point.ket_width..][..point.ket_width];
                            let mut out = vec![out_zero.clone(); self.outputs.len()];
                            for (entry, groups) in self.entries.iter().zip(per_entry) {
                                if !poles && self.outputs[entry.output] != 0 {
                                    continue;
                                }
                                let (kets, values) = match entry.ket {
                                    Ket::Vector(v) => (&self.vectors[v], k),
                                    Ket::Born(o) => (&self.bra[o], b),
                                };
                                let mut value = czero.clone();
                                for group_keys in groups {
                                    for ((_q, components), &key_id) in kets.iter().zip(group_keys) {
                                        let (z_re, z_im) = &zs[key_id][s];
                                        let slots = &keys[key_id].tensor_slot;
                                        for &(t, c) in components {
                                            let slot = slots.get(t).expect("active ket tensor");
                                            let z = Complex::new(
                                                z_re[slot * lanes + lane].clone(),
                                                z_im[slot * lanes + lane].clone(),
                                            );
                                            value += z * values[c].clone();
                                        }
                                    }
                                }
                                if let Some(c) = entry.coupling {
                                    value = point.couplings[c].clone() * value;
                                }
                                combine(&mut out, entry, value);
                            }
                            out
                        })
                        .collect();
                    out_rows.extend(stripe_rows);
                }
                out_rows
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect()
    }
}

/// The loop x loop sectors of a loop-induced |A|² (M-LIT LIT-AMP): per
/// squared-order sector its pairs `(l, l')` of loop-order slots, `l <= l'`,
/// sorted; weight 1 for `l == l'`, 2 (`2 Re`) otherwise.
pub type AmplitudeSectors = Vec<Vec<(usize, usize)>>;

/// |A|² of loop-induced amplitude vectors per sector and Laurent coefficient
/// in the canonical squaring order (DESIGN.md §7.10; the Python oracle
/// `loops/v2/induced.square` runs the same operations): per sector, per
/// pair `(l, l')` in order, per helicity row `h`, per coefficient `k`, the
/// convolution `Σ_{i+j=k} Σ_t conj(a_{l,h,t,i}) Σ_{t'} G_{tt'} a_{l',h,t',j}`
/// (rows, then `t`, then `t'`), its real part times the pair's weight added
/// to the sector's coefficient; each total divided by `average` at the end.
///
/// `amplitudes[(l * rows + h) * basis + t]` holds `width` Laurent
/// coefficients ([finite, 1/ε, 1/ε²]; finite only: one) for `orders` loop
/// orders; `metric` is `G_{tt'}` row-major (`basis²` values, full colour at
/// N_c = 3, real symmetric positive semidefinite). Full colour only: no
/// grade, no truncation (RULED Q8). An empty basis (an exact colour zero)
/// squares to 0.
#[allow(clippy::too_many_arguments)]
pub fn square_amplitudes<T: Real>(
    amplitudes: &[Vec<Complex<T>>],
    orders: usize,
    rows: usize,
    basis: usize,
    width: usize,
    metric: &[Complex<T>],
    sectors: &[Vec<(usize, usize)>],
    average: &T,
) -> RusticolResult<Vec<Vec<T>>> {
    check_square(
        amplitudes.len(),
        amplitudes.iter().all(|cell| cell.len() == width),
        orders,
        rows,
        basis,
        metric.len(),
        sectors,
    )?;
    let cells: Vec<&[Complex<T>]> = amplitudes.iter().map(Vec::as_slice).collect();
    Ok(square_cells(
        &cells, rows, basis, width, metric, sectors, average,
    ))
}

/// [`square_amplitudes`] in binary64 on flat cells (`values[cell * width +
/// k]`, cells in `square_amplitudes`'s order), bitwise the same totals.
/// With an exactly real, finite metric and finite amplitudes (the
/// loop-induced colour metric at N_c = 3), each `G b` is formed once per
/// (pair, row, coefficient) in real arithmetic, `Σ_u G_{tu} Re b_u` and
/// `Σ_u G_{tu} Im b_u` in the same order (vectorised across `t`, no fused
/// multiply-add): the complex products' parts differ from the real ones
/// at most by the sign of a zero, which a sum started at `+0` never keeps.
/// Rows are squared in parallel when the work outweighs a task, their
/// totals added in row order.
#[allow(clippy::too_many_arguments)]
pub fn square_amplitudes_flat(
    values: &[Complex<f64>],
    orders: usize,
    rows: usize,
    basis: usize,
    width: usize,
    metric: &[Complex<f64>],
    sectors: &[Vec<(usize, usize)>],
    average: &f64,
) -> RusticolResult<Vec<Vec<f64>>> {
    check_square(
        if width == 0 {
            if values.is_empty() {
                orders * rows * basis
            } else {
                usize::MAX
            }
        } else if values.len() % width == 0 {
            values.len() / width
        } else {
            usize::MAX
        },
        true,
        orders,
        rows,
        basis,
        metric.len(),
        sectors,
    )?;
    let cells: Vec<&[Complex<f64>]> = if width == 0 {
        vec![&[][..]; orders * rows * basis]
    } else {
        values.chunks_exact(width).collect()
    };
    let real = metric.iter().all(|g| g.im == 0.0 && g.re.is_finite())
        && values.iter().all(|z| z.re.is_finite() && z.im.is_finite());
    if !real || basis == 0 {
        return Ok(square_cells(
            &cells, rows, basis, width, metric, sectors, average,
        ));
    }
    // G transposed (`gt[u * basis + t] = G_{tu}`): a row of it scales one
    // `b_u` into every `t`.
    let mut gt = vec![0.0; basis * basis];
    for t in 0..basis {
        for u in 0..basis {
            gt[u * basis + t] = metric[t * basis + u].re;
        }
    }
    // Per (pair, row) its `width` totals `Re Σ_{i+j=k} Σ_t conj(a_{t,i})
    // (G b)_{t,j}`.
    let pair_row = |left: usize, right: usize, h: usize| -> Vec<f64> {
        let a = &cells[(left * rows + h) * basis..][..basis];
        let b = &cells[(right * rows + h) * basis..][..basis];
        let mut re = vec![0.0; width * basis];
        let mut im = vec![0.0; width * basis];
        metric_times(&gt, b, basis, width, &mut re, &mut im);
        (0..width)
            .map(|k| {
                let mut total = Complex::new(0.0, 0.0);
                for i in 0..=k {
                    let j = k - i;
                    for (t, left) in a.iter().enumerate() {
                        let inner = Complex::new(re[j * basis + t], im[j * basis + t]);
                        total += left[i].conj() * &inner;
                    }
                }
                total.re
            })
            .collect()
    };
    let parallel = rows > 1
        && rayon::current_num_threads() > 1
        && rows * basis * basis * width >= SQUARE_WORK_PER_TASK;
    let mut out = Vec::with_capacity(sectors.len());
    for pairs in sectors {
        let mut totals = vec![0.0; width];
        for &(left, right) in pairs {
            let weight = if left == right { 1.0 } else { 2.0 };
            let per_row: Vec<Vec<f64>> = if parallel {
                (0..rows)
                    .into_par_iter()
                    .map(|h| pair_row(left, right, h))
                    .collect()
            } else {
                (0..rows).map(|h| pair_row(left, right, h)).collect()
            };
            for row in per_row {
                for (slot, total) in totals.iter_mut().zip(row) {
                    *slot += weight * total;
                }
            }
        }
        out.push(totals.into_iter().map(|x| x / average).collect());
    }
    Ok(out)
}

/// Multiply-adds (`rows × basis² × width`) of one sector pair from which a
/// square runs its rows in parallel.
const SQUARE_WORK_PER_TASK: usize = 1 << 16;

/// `(G b)_{t,j}` for every `t` and Laurent coefficient `j` of one row's
/// amplitude vector `b` (`re[j * basis + t]`, `im[...]`): `Σ_u G_{tu} b_u`
/// in `u` order from `+0`, on the widest vector width the CPU reports.
fn metric_times(
    gt: &[f64],
    b: &[&[Complex<f64>]],
    basis: usize,
    width: usize,
    re: &mut [f64],
    im: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f")]
        fn avx512(
            gt: &[f64],
            b: &[&[Complex<f64>]],
            basis: usize,
            width: usize,
            re: &mut [f64],
            im: &mut [f64],
        ) {
            metric_times_body(gt, b, basis, width, re, im)
        }
        #[target_feature(enable = "avx2")]
        fn avx2(
            gt: &[f64],
            b: &[&[Complex<f64>]],
            basis: usize,
            width: usize,
            re: &mut [f64],
            im: &mut [f64],
        ) {
            metric_times_body(gt, b, basis, width, re, im)
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU reports AVX-512F.
            return unsafe { avx512(gt, b, basis, width, re, im) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU reports AVX2.
            return unsafe { avx2(gt, b, basis, width, re, im) };
        }
    }
    metric_times_body(gt, b, basis, width, re, im)
}

#[inline(always)]
fn metric_times_body(
    gt: &[f64],
    b: &[&[Complex<f64>]],
    basis: usize,
    width: usize,
    re: &mut [f64],
    im: &mut [f64],
) {
    for j in 0..width {
        let re = &mut re[j * basis..][..basis];
        let im = &mut im[j * basis..][..basis];
        re.fill(0.0);
        im.fill(0.0);
        for (u, cell) in b.iter().enumerate() {
            let (x, y) = (cell[j].re, cell[j].im);
            let g = &gt[u * basis..][..basis];
            for ((r, i), g) in re.iter_mut().zip(im.iter_mut()).zip(g) {
                *r += g * x;
                *i += g * y;
            }
        }
    }
}

/// The shape checks of a square (`cells` amplitude cells, `widths`: every
/// cell holds `width` coefficients).
fn check_square(
    cells: usize,
    widths: bool,
    orders: usize,
    rows: usize,
    basis: usize,
    metric: usize,
    sectors: &[Vec<(usize, usize)>],
) -> RusticolResult<()> {
    if metric != basis * basis {
        return Err(invalid("the amplitude metric is basis x basis"));
    }
    if cells != orders * rows * basis || !widths {
        return Err(invalid("amplitudes per (loop order, row, basis element)"));
    }
    if sectors.iter().flatten().any(|&(l, r)| l > r || r >= orders) {
        return Err(invalid("a sector pair outside the amplitude's loop orders"));
    }
    Ok(())
}

/// The canonical square of checked cells in the carrier's complex
/// arithmetic: each `G b` formed once per (pair, row, coefficient) (the
/// same sums the convolution reads for every `(k, i)`).
fn square_cells<T: Real>(
    cells: &[&[Complex<T>]],
    rows: usize,
    basis: usize,
    width: usize,
    metric: &[Complex<T>],
    sectors: &[Vec<(usize, usize)>],
    average: &T,
) -> Vec<Vec<T>> {
    let zero = average.zero();
    let complex_zero = Complex::new(zero.clone(), zero.clone());
    let mut out = Vec::with_capacity(sectors.len());
    let mut gb = vec![complex_zero.clone(); basis * width];
    for pairs in sectors {
        let mut totals = vec![zero.clone(); width];
        for &(left, right) in pairs {
            let weight = zero.from_usize(if left == right { 1 } else { 2 });
            for h in 0..rows {
                let a = &cells[(left * rows + h) * basis..][..basis];
                let b = &cells[(right * rows + h) * basis..][..basis];
                for t in 0..basis {
                    for j in 0..width {
                        let mut inner = complex_zero.clone();
                        for (u, right_cell) in b.iter().enumerate() {
                            inner += metric[t * basis + u].clone() * &right_cell[j];
                        }
                        gb[t * width + j] = inner;
                    }
                }
                for (k, slot) in totals.iter_mut().enumerate() {
                    let mut total = complex_zero.clone();
                    for i in 0..=k {
                        let j = k - i;
                        for (t, left_cell) in a.iter().enumerate() {
                            total += left_cell[i].conj() * &gb[t * width + j];
                        }
                    }
                    *slot += weight.clone() * &total.re;
                }
            }
        }
        out.push(totals.into_iter().map(|x| x / average).collect());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The canonical square: one row, two basis elements with metric
    /// [[2, 1], [1, 2]], one loop order, poles: [finite, 1/eps, 1/eps^2]
    /// convolve; a cross pair weighs 2.
    #[test]
    fn amplitude_square_is_the_metric_bilinear() {
        let c = |re: f64, im: f64| Complex::new(re, im);
        let metric = [c(2.0, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(2.0, 0.0)];
        // a = (1 + i, 2) finite, (0.5, 0) single pole, zero double pole.
        let a = vec![
            vec![c(1.0, 1.0), c(0.5, 0.0), c(0.0, 0.0)],
            vec![c(2.0, 0.0), c(0.0, 0.0), c(0.0, 0.0)],
        ];
        let squared = square_amplitudes(&a, 1, 1, 2, 3, &metric, &[vec![(0, 0)]], &4.0).unwrap();
        // a0^dag G a0 = 2|1+i|^2 + 2 Re((1-i) 2) + 2 * 4 = 4 + 4 + 8 = 16.
        assert_eq!(squared[0][0], 16.0 / 4.0);
        // 2 Re(a0^dag G a1): G a1 = (1, 0.5); conj(a0).(G a1) = (1-i) + 1.
        assert_eq!(squared[0][1], 2.0 * 2.0 / 4.0);
        // a1^dag G a1 = 2 * 0.25.
        assert_eq!(squared[0][2], 0.5 / 4.0);
        // Two loop orders: the cross pair is 2 Re(a^dag G b).
        let mut two = a.clone();
        two.extend(a.iter().cloned());
        let cross = square_amplitudes(&two, 2, 1, 2, 3, &metric, &[vec![(0, 1)]], &4.0).unwrap();
        assert_eq!(cross[0][0], 2.0 * 16.0 / 4.0);
        assert!(square_amplitudes(&a, 1, 1, 2, 3, &metric, &[vec![(0, 1)]], &4.0).is_err());
        // An empty basis (an exact colour zero) squares to 0.
        let empty = square_amplitudes::<f64>(&[], 1, 4, 0, 3, &[], &[vec![(0, 0)]], &4.0).unwrap();
        assert_eq!(empty, vec![vec![0.0; 3]]);
    }

    /// The square as it was first written (every `G b` formed again for
    /// each `(k, i)`): the reference of the cached and real-metric squares.
    #[allow(clippy::too_many_arguments)]
    fn square_reference(
        amplitudes: &[Vec<Complex<f64>>],
        rows: usize,
        basis: usize,
        width: usize,
        metric: &[Complex<f64>],
        sectors: &[Vec<(usize, usize)>],
        average: f64,
    ) -> Vec<Vec<f64>> {
        let zero = Complex::new(0.0, 0.0);
        let mut out = Vec::new();
        for pairs in sectors {
            let mut totals = vec![0.0; width];
            for &(left, right) in pairs {
                let weight = if left == right { 1.0 } else { 2.0 };
                for h in 0..rows {
                    let a = &amplitudes[(left * rows + h) * basis..][..basis];
                    let b = &amplitudes[(right * rows + h) * basis..][..basis];
                    for (k, slot) in totals.iter_mut().enumerate() {
                        let mut total = zero;
                        for i in 0..=k {
                            let j = k - i;
                            for (t, left_cell) in a.iter().enumerate() {
                                let mut inner = zero;
                                for (u, right_cell) in b.iter().enumerate() {
                                    inner += metric[t * basis + u] * &right_cell[j];
                                }
                                total += left_cell[i].conj() * &inner;
                            }
                        }
                        *slot += weight * total.re;
                    }
                }
            }
            out.push(totals.into_iter().map(|x| x / average).collect());
        }
        out
    }

    /// The cached complex square and the binary64 flat square (real
    /// metric, vectorised `G b`, rows in parallel) are bitwise the
    /// reference: a real and a complex metric, signed zeros, a non-finite
    /// amplitude (the flat square falls back to the complex arithmetic),
    /// two loop orders with a cross pair, on one and four threads.
    #[test]
    fn the_fast_squares_are_bitwise_the_reference() {
        let mut state = 17u64;
        let mut random = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = state >> 11;
            match r % 11 {
                0 => 0.0,
                1 => -0.0,
                _ => ((r >> 4) % 1_000_000) as f64 / 7919.0 - 60.0,
            }
        };
        let sectors = vec![vec![(0, 0), (0, 1), (1, 1)], vec![(1, 1)]];
        for (rows, basis, width) in [(1, 2, 3), (4, 6, 3), (64, 24, 3), (7, 5, 1)] {
            let cells: Vec<Vec<Complex<f64>>> = (0..2 * rows * basis)
                .map(|_| {
                    (0..width)
                        .map(|_| Complex::new(random(), random()))
                        .collect()
                })
                .collect();
            let mut real = vec![Complex::new(0.0, 0.0); basis * basis];
            for t in 0..basis {
                for u in t..basis {
                    let g = random();
                    real[t * basis + u] =
                        Complex::new(g, if (t + u) % 3 == 0 { -0.0 } else { 0.0 });
                    real[u * basis + t] = Complex::new(g, 0.0);
                }
            }
            let complex: Vec<_> = real
                .iter()
                .enumerate()
                .map(|(i, g)| Complex::new(g.re, if i % 4 == 1 { random() } else { 0.0 }))
                .collect();
            let mut infinite = cells.clone();
            infinite[basis.min(1)][0].im = f64::INFINITY;
            let bits =
                |v: &[Vec<f64>]| -> Vec<u64> { v.iter().flatten().map(|x| x.to_bits()).collect() };
            for (cells, metric) in [(&cells, &real), (&cells, &complex), (&infinite, &real)] {
                let expected = square_reference(cells, rows, basis, width, metric, &sectors, 4.0);
                let cached =
                    square_amplitudes(cells, 2, rows, basis, width, metric, &sectors, &4.0)
                        .unwrap();
                assert_eq!(bits(&cached), bits(&expected));
                let flat: Vec<Complex<f64>> = cells.iter().flatten().copied().collect();
                for threads in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let got = pool.install(|| {
                        square_amplitudes_flat(&flat, 2, rows, basis, width, metric, &sectors, &4.0)
                            .unwrap()
                    });
                    assert_eq!(
                        bits(&got),
                        bits(&expected),
                        "{rows} rows, {threads} threads"
                    );
                }
            }
        }
        assert!(
            square_amplitudes_flat(
                &[Complex::new(1.0, 0.0)],
                1,
                1,
                1,
                2,
                &[Complex::new(1.0, 0.0)],
                &[vec![(0, 0)]],
                &1.0
            )
            .is_err()
        );
    }

    fn r(n: i64) -> Rational {
        Rational::from(n)
    }

    fn program(cells: MetricCells, depth: Option<i32>) -> Interference {
        // Two basis elements, three ket tensors; the Born components carry
        // N_c powers 0 and 1, the ket's 0, 0 and -1.
        Interference::new(
            2,
            1,
            3,
            cells,
            &[(0, 0, 0), (1, 0, 1)],
            &[(0, 0, 0), (1, 0, 0), (2, 0, -1)],
            1,
            vec![Entry {
                bra: 0,
                ket: Ket::Vector(0),
                coupling: None,
                grade: 0,
                output: 0,
                degree: depth.map(|_| 1),
            }],
            vec![0],
            0,
            depth,
        )
        .unwrap()
    }

    #[test]
    fn read_ket_components_follow_the_projection() {
        // <b0|t0> at power 1 meets the bra's power 0: exponent 1. <b1|t1> at
        // power -2 meets power 1: exponent -1 (and the zero <b0|t1> cell
        // counts for nothing). <b1|t2> at power 1 meets power 1 and the
        // ket's -1: exponent 1. The leading-colour projection (depth 0,
        // degree 1) keeps exponent 1 only; full colour keeps every cell.
        let list = vec![
            (0, 0, 1, [r(1), r(0)]),
            (0, 1, 1, [r(0), r(0)]),
            (1, 1, -2, [r(2), r(0)]),
            (1, 2, 1, [r(0), r(3)]),
        ];
        let table = MetricCells::Table {
            values: vec![
                vec![],
                vec![(1, [r(1), r(0)])],
                vec![(1, [r(0), r(0)])],
                vec![(-2, [r(2), r(0)])],
                vec![(1, [r(0), r(3)])],
            ],
            ids: vec![vec![1, 0], vec![2, 3], vec![0, 4]],
        };
        for cells in [MetricCells::List(list), table] {
            assert_eq!(
                program(cells.clone(), Some(0)).read_ket_components(3),
                [true, false, true]
            );
            assert_eq!(
                program(cells, None).read_ket_components(3),
                [true, true, true]
            );
        }
    }

    #[test]
    fn a_table_metric_equals_its_list() {
        let list = vec![
            (0, 0, 0, [r(1), r(0)]),
            (0, 0, -2, [r(-1), r(0)]),
            (0, 2, 1, [r(2), r(1)]),
            (1, 1, 0, [r(3), r(0)]),
            (1, 2, 1, [r(2), r(1)]),
        ];
        // ids[t][b]: (0,0) -> cell 0, (1,0) -> the empty cell 1, (1,1) -> 3,
        // (2,0) and (2,1) -> 2.
        let table = MetricCells::Table {
            values: vec![
                vec![(0, [r(1), r(0)]), (-2, [r(-1), r(0)])],
                vec![],
                vec![(1, [r(2), r(1)])],
                vec![(0, [r(3), r(0)])],
            ],
            ids: vec![vec![0, 1], vec![1, 3], vec![2, 2]],
        };
        for depth in [None, Some(0), Some(2)] {
            let a = program(MetricCells::List(list.clone()), depth).runtime(&0.0_f64);
            let b = program(table.clone(), depth).runtime(&0.0_f64);
            assert_eq!(a.metrics.len(), b.metrics.len());
            for class in 0..a.metrics.len() {
                for basis in 0..a.basis {
                    let bits = |row: &[(usize, Complex<f64>)]| -> Vec<(usize, u64, u64)> {
                        row.iter()
                            .map(|(t, z)| (*t, z.re.to_bits(), z.im.to_bits()))
                            .collect()
                    };
                    assert_eq!(
                        bits(&a.nonzero_row(class, basis)),
                        bits(&b.nonzero_row(class, basis)),
                        "depth {depth:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_field_entry_reads_the_loop_side_born_ket() {
        // A Born-ket (external-field) entry over the Hermitian Born metric
        // M = [[1, 1 + i], [1 - i, 2]]: the bra is the physical Born, the
        // ket the loop side's when given (`trees::TreeProgram::
        // inputs_loop_side`), else the bra itself.
        let cells = MetricCells::List(vec![
            (0, 0, 0, [r(1), r(0)]),
            (0, 1, 0, [r(1), r(1)]),
            (1, 0, 0, [r(1), r(-1)]),
            (1, 1, 0, [r(2), r(0)]),
        ]);
        let program = Interference::new(
            2,
            1,
            2,
            cells,
            &[(0, 0, 0), (1, 0, 0)],
            &[],
            0,
            vec![Entry {
                bra: 0,
                ket: Ket::Born(0),
                coupling: None,
                grade: 0,
                output: 0,
                degree: None,
            }],
            vec![0],
            0,
            None,
        )
        .unwrap();
        let runtime = program.runtime(&0.0_f64);
        let c = Complex::new;
        let bra = [c(1.0, 2.0), c(-1.0, 1.0)];
        let ket = [c(3.0, -1.0), c(2.0, 2.0)];
        let real = |born_ket: Option<&[Complex<f64>]>| {
            program.evaluate(&runtime, &bra, born_ket, 2, &[], 0, 1, &[], true, &0.0)
        };
        let complex = |born_ket: Option<&[Complex<f64>]>| {
            let keep = [true];
            program.evaluate_complex(
                &runtime,
                &bra,
                born_ket,
                2,
                &[],
                0,
                &keep,
                None,
                &[],
                true,
                &0.0,
            )
        };
        // <bra|M|ket> = 3 - 9i; <bra|M|bra> = 5.
        assert_eq!(real(Some(&ket)), vec![6.0]);
        assert_eq!(complex(Some(&ket)), vec![c(3.0, -9.0)]);
        assert_eq!(real(None), vec![10.0]);
        assert_eq!(real(Some(&bra)), real(None));
        assert_eq!(complex(None), vec![c(5.0, 0.0)]);
    }

    /// The row-by-row evaluation the row blocks replaced (oracle): per row
    /// the z sums of the keys it reaches, cached per row, then the entries.
    #[allow(clippy::too_many_arguments)]
    fn row_by_row(
        program: &Interference,
        runtime: &InterferenceRuntime<f64>,
        born: &[Complex<f64>],
        born_ket: Option<&[Complex<f64>]>,
        born_width: usize,
        ket: &[Complex<f64>],
        ket_width: usize,
        keep_rows: &[bool],
        keep_bra: Option<&[bool]>,
        couplings: &[Complex<f64>],
        poles: bool,
    ) -> Vec<Vec<Complex<f64>>> {
        let czero = Complex::new(0.0, 0.0);
        (0..keep_rows.len())
            .filter(|&row| keep_rows[row])
            .map(|row| {
                let a = &born[row * born_width..][..born_width];
                let b = born_ket.map_or(a, |born| &born[row * born_width..][..born_width]);
                let k = &ket[row * ket_width..][..ket_width];
                let mut out = vec![czero; program.outputs.len()];
                let mut cache: BTreeMap<(usize, usize, usize), Vec<Complex<f64>>> = BTreeMap::new();
                for (entry, classes) in program.entries.iter().zip(&program.classes) {
                    if !poles && program.outputs[entry.output] != 0 {
                        continue;
                    }
                    let (kets, values) = match entry.ket {
                        Ket::Vector(v) => (&program.vectors[v], k),
                        Ket::Born(o) => (&program.bra[o], b),
                    };
                    let mut value = czero;
                    for (g, ((_p, bras), classes)) in
                        program.bra[entry.bra].iter().zip(classes).enumerate()
                    {
                        for ((_q, components), &class) in kets.iter().zip(classes) {
                            let z = cache.entry((entry.bra, g, class)).or_insert_with(|| {
                                let mut z = vec![czero; program.tensors];
                                for &(b, j) in bras {
                                    if keep_bra.is_some_and(|keep| !keep[b]) {
                                        continue;
                                    }
                                    let x = a[j].conj();
                                    for (t, m) in runtime.nonzero_row(class, b) {
                                        z[t] += x * m;
                                    }
                                }
                                z
                            });
                            for &(t, c) in components {
                                value += z[t] * values[c];
                            }
                        }
                    }
                    if let Some(c) = entry.coupling {
                        value = couplings[c] * value;
                    }
                    out[entry.output] += value;
                }
                out
            })
            .collect()
    }

    #[test]
    fn row_blocks_equal_the_row_by_row_evaluation_bitwise() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (basis, tensors, orders, vectors) = (5, 9, 2, 2);
        let mut cells = Vec::new();
        for b in 0..basis {
            for t in 0..tensors {
                for power in -1..=1 {
                    if next() % 3 != 0 {
                        let re = (next() % 11) as i64 - 5;
                        let im = (next() % 7) as i64 - 3;
                        cells.push((b, t, power, [Rational::from((re, 3)), Rational::from(im)]));
                    }
                }
            }
        }
        let born: Vec<(usize, usize, i32)> = (0..2 * basis)
            .map(|j| (j % basis, j / basis, (j % 3) as i32 - 1))
            .collect();
        let ket: Vec<(usize, usize, i32)> = (0..14)
            .map(|k| ((k * 5) % tensors, k % vectors, (k % 2) as i32 - 1))
            .collect();
        let mut entries = Vec::new();
        for output in 0..3 {
            for bra in 0..orders {
                entries.push(Entry {
                    bra,
                    ket: Ket::Vector((bra + output) % vectors),
                    coupling: None,
                    grade: output as i32 - 1,
                    output,
                    degree: Some(1),
                });
                entries.push(Entry {
                    bra,
                    ket: Ket::Born((bra + 1) % orders),
                    coupling: Some(output % 2),
                    grade: 0,
                    output,
                    degree: Some(0),
                });
            }
        }
        let c = |re: u64, im: u64| Complex::new(re as f64 / 7.0 - 3.1, im as f64 / 13.0 - 1.7);
        let rows = 37;
        let width = born.len();
        let amplitudes: Vec<Complex<f64>> = (0..rows * width)
            .map(|_| c(next() % 50, next() % 50))
            .collect();
        let loop_side: Vec<Complex<f64>> = (0..rows * width)
            .map(|_| c(next() % 50, next() % 50))
            .collect();
        let kets: Vec<Complex<f64>> = (0..rows * ket.len())
            .map(|_| c(next() % 50, next() % 50))
            .collect();
        let couplings = [c(3, 5), c(40, 2)];
        // 30 kept rows (blocks of 16 and 14), and one, two and three rows
        // (the lane counts 1, 2 and 4); the real form's 37 rows end in a
        // block of 5 (8 lanes).
        let pick =
            |kept: &[usize]| -> Vec<bool> { (0..rows).map(|row| kept.contains(&row)).collect() };
        let keep_sets: Vec<Vec<bool>> = vec![
            (0..rows).map(|row| row % 5 != 3).collect(),
            pick(&[7]),
            pick(&[2, 11]),
            pick(&[0, 5, 36]),
        ];
        let keep_bra: Vec<bool> = (0..basis).map(|b| b != 2).collect();
        let bits = |values: &[Complex<f64>]| -> Vec<(u64, u64)> {
            values
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect()
        };
        for depth in [None, Some(1)] {
            let program = Interference::new(
                basis,
                orders,
                tensors,
                MetricCells::List(cells.clone()),
                &born,
                &ket,
                vectors,
                entries.clone(),
                vec![0, -1, 0],
                2,
                depth,
            )
            .unwrap();
            let runtime = program.runtime(&0.0_f64);
            for poles in [true, false] {
                for born_ket in [None, Some(loop_side.as_slice())] {
                    for (keep, keep_rows) in [None, Some(keep_bra.as_slice())]
                        .into_iter()
                        .flat_map(|keep| keep_sets.iter().map(move |rows| (keep, rows)))
                    {
                        let expected = row_by_row(
                            &program,
                            &runtime,
                            &amplitudes,
                            born_ket,
                            width,
                            &kets,
                            ket.len(),
                            keep_rows,
                            keep,
                            &couplings,
                            poles,
                        );
                        let mut total = vec![Complex::new(0.0, 0.0); 3];
                        for row in &expected {
                            for (t, v) in total.iter_mut().zip(row) {
                                *t += v;
                            }
                        }
                        let got = program.evaluate_complex(
                            &runtime,
                            &amplitudes,
                            born_ket,
                            width,
                            &kets,
                            ket.len(),
                            keep_rows,
                            keep,
                            &couplings,
                            poles,
                            &0.0,
                        );
                        assert_eq!(bits(&got), bits(&total), "complex {depth:?} {poles}");
                    }
                    // The real form: every row, 2 Re per entry.
                    let got = program.evaluate(
                        &runtime,
                        &amplitudes,
                        born_ket,
                        width,
                        &kets,
                        ket.len(),
                        rows,
                        &couplings,
                        poles,
                        &0.0,
                    );
                    let mut reference = vec![0.0; 3];
                    for row in 0..rows {
                        let values = row_by_row_real(
                            &program,
                            &runtime,
                            &amplitudes,
                            born_ket,
                            width,
                            &kets,
                            ket.len(),
                            row,
                            &couplings,
                            poles,
                        );
                        for (t, v) in reference.iter_mut().zip(values) {
                            *t += v;
                        }
                    }
                    assert_eq!(
                        got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "real {depth:?} {poles}"
                    );
                }
            }
        }
    }

    /// One row of the row-by-row real evaluation (2 Re per entry).
    #[allow(clippy::too_many_arguments)]
    fn row_by_row_real(
        program: &Interference,
        runtime: &InterferenceRuntime<f64>,
        born: &[Complex<f64>],
        born_ket: Option<&[Complex<f64>]>,
        born_width: usize,
        ket: &[Complex<f64>],
        ket_width: usize,
        row: usize,
        couplings: &[Complex<f64>],
        poles: bool,
    ) -> Vec<f64> {
        let czero = Complex::new(0.0, 0.0);
        let a = &born[row * born_width..][..born_width];
        let b = born_ket.map_or(a, |born| &born[row * born_width..][..born_width]);
        let k = &ket[row * ket_width..][..ket_width];
        let mut out = vec![0.0; program.outputs.len()];
        let mut cache: BTreeMap<(usize, usize, usize), Vec<Complex<f64>>> = BTreeMap::new();
        for (entry, classes) in program.entries.iter().zip(&program.classes) {
            if !poles && program.outputs[entry.output] != 0 {
                continue;
            }
            let (kets, values) = match entry.ket {
                Ket::Vector(v) => (&program.vectors[v], k),
                Ket::Born(o) => (&program.bra[o], b),
            };
            let mut value = czero;
            for (g, ((_p, bras), classes)) in program.bra[entry.bra].iter().zip(classes).enumerate()
            {
                for ((_q, components), &class) in kets.iter().zip(classes) {
                    let z = cache.entry((entry.bra, g, class)).or_insert_with(|| {
                        let mut z = vec![czero; program.tensors];
                        for &(b, j) in bras {
                            let x = a[j].conj();
                            for (t, m) in runtime.nonzero_row(class, b) {
                                z[t] += x * m;
                            }
                        }
                        z
                    });
                    for &(t, c) in components {
                        value += z[t] * values[c];
                    }
                }
            }
            if let Some(c) = entry.coupling {
                value = couplings[c] * value;
            }
            out[entry.output] += value.re + value.re;
        }
        out
    }

    #[test]
    fn a_table_metric_is_validated() {
        let table = |ids: Vec<Vec<u32>>| MetricCells::Table {
            values: vec![vec![(0, [r(1), r(0)])]],
            ids,
        };
        let new = |cells| Interference::new(2, 1, 3, cells, &[], &[], 0, vec![], vec![], 0, None);
        assert!(new(table(vec![vec![0, 0]; 3])).is_ok());
        // One index per ket tensor and basis element, each a stored cell.
        assert!(new(table(vec![vec![0, 0]; 2])).is_err());
        assert!(new(table(vec![vec![0]; 3])).is_err());
        assert!(new(table(vec![vec![0, 1]; 3])).is_err());
    }

    #[test]
    fn sparse_metric_handles_huge_declared_tensors_without_truncation_or_oom() {
        // Large declared `tensors = usize::MAX` with only tensor 0 active must not OOM.
        let huge = Interference::new(
            1,
            1,
            usize::MAX,
            MetricCells::List(vec![(0, 0, 0, [r(3), r(0)])]),
            &[(0, 0, 0)],
            &[(0, 0, 0)],
            1,
            vec![Entry {
                bra: 0,
                ket: Ket::Vector(0),
                coupling: None,
                grade: 0,
                degree: None,
                output: 0,
            }],
            vec![0],
            0,
            None,
        )
        .unwrap();
        let rt = huge.runtime(&0.0);
        let born = [Complex::new(2.0, 0.0)];
        let ket = [Complex::new(5.0, 0.0)];
        let out = huge.evaluate(&rt, &born, None, 1, &ket, 1, 1, &[], true, &0.0);
        assert_eq!(out, vec![60.0]);

        // Tensor index `2^32` must not truncate to `0` on 64-bit targets.
        #[cfg(target_pointer_width = "64")]
        {
            let high_t: usize = 1usize << 32;
            let wide = Interference::new(
                1,
                1,
                high_t + 1,
                MetricCells::List(vec![(0, high_t, 0, [r(7), r(0)])]),
                &[(0, 0, 0)],
                &[(high_t, 0, 0)],
                1,
                vec![Entry {
                    bra: 0,
                    ket: Ket::Vector(0),
                    coupling: None,
                    grade: 0,
                    degree: None,
                    output: 0,
                }],
                vec![0],
                0,
                None,
            )
            .unwrap();
            let rt_w = wide.runtime(&0.0);
            let out_w = wide.evaluate(&rt_w, &born, None, 1, &ket, 1, 1, &[], true, &0.0);
            assert_eq!(out_w, vec![140.0]);
        }
    }
}
