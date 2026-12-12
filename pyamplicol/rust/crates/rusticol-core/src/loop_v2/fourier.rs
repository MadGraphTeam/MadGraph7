// SPDX-License-Identifier: 0BSD

//! The certified symmetric-group FFT of the seed contraction (DESIGN.md §7.3;
//! M-QCD package MQ-FFT).
//!
//! `S_m` acts on the external adjoint labels. On a certified pair of a Born
//! orbit `a` (basis elements `b_a(h)`, `h ∈ S_m` by lexicographic rank) and a
//! loop orbit `l` (seed classes `c_l(g)` with signs `s_l(g)`,
//! `g.κ_l = s_l(g) κ_{c_l(g)}`), the seed weights of one weight column are a
//! group function,
//!
//! ```text
//! K[c_l(g), b_a(h)] s_l(g) = k_al(h⁻¹ ∘ g),        (p ∘ q)[i] = p[q[i]],
//! ```
//!
//! so the covered part of `U0_c = Σ_b K[c, b] conj(A0_b)` is the group
//! convolution `w_l = Σ_a f_a ⋆ k_al` of `f_a(h) = conj(A0_{b_a(h)})`, read at
//! the first element `g` of each class: `U0_{c_l(g)} += s_l(g) w_l(g)`. It is
//! evaluated with the subgroup-tower Fourier transform of the tree engine's
//! `SymmetricGroupFftPlan` (Young's orthogonal form, `F_λ = Σ_g f(g) ρ_λ(g)`,
//! `F[f ⋆ k] = F[f] F[k]`), in the carrier itself: the plan supplies the tower
//! and the integer axial distances, and the Young factors `1/r` and
//! `sqrt(1 - 1/r²)` and the inverse weights `d_λ/m!` are formed in the
//! carrier, so binary64, double-double and MPFR contract at their own
//! precision. The exact carrier, whose arithmetic has no square roots,
//! contracts directly.
//!
//! The record ([`SeedFourier::load`]; `plan_export.fourier_record` writes it
//! from `loops.v2.colour.seed_fourier`, which detects and certifies the orbits
//! structurally on the exact Laurent cells) is structural only: per job (one
//! weight column, Born order, loop order and Born N_c grade) the plan's Born
//! component of every Born-orbit element, the plan's seed-class record and
//! sign of every loop-orbit element, and the certified orbit pairs. The
//! kernels are read from the plan's own exact weights, and loading certifies
//! every pair again on them: every weight of every covered (record, component)
//! entry must equal the group function exactly, else the record is refused.
//! The covered entries then leave the direct seed classes, so the FFT and the
//! direct contraction are equal before rounding.

use super::dress::{Carrier, LaneData, cast};
use super::kernels::{dispatched, lane_vector_len};
use super::plan::{LoopProgramV4, Seed};
use super::seeds::{Seeds, contract, contract_direct_classes, from_classes, live_born_rows};
use crate::recurrence::SymmetricGroupFftPlan;
use crate::recurrence::symmetric_group_fft::SymmetricGroupLevel;
use crate::{RusticolError, RusticolResult};
use rayon::prelude::*;
use serde::Deserialize;
use std::any::{Any, TypeId};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use symbolica::domains::float::Real;
use symbolica::domains::integer::Integer;
use symbolica::domains::rational::Rational;

/// The schema of the seed Fourier record.
pub const FOURIER_SCHEMA: u32 = 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FourierFile {
    schema: u32,
    degree: usize,
    jobs: Vec<JobFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JobFile {
    /// The weight column (an index into every `Seed::columns`).
    column: usize,
    /// Per Born orbit, per group element: the plan's Born component, or -1
    /// when the plan has none (no seed weight reads it: its amplitude is
    /// zero for the FFT).
    born: Vec<Vec<i64>>,
    /// Per loop orbit, per group element: (seed-class record or -1, sign).
    #[serde(rename = "loop")]
    loops: Vec<Vec<(i64, i8)>>,
    /// The certified (Born orbit, loop orbit) pairs.
    pairs: Vec<(usize, usize)>,
}

/// One certified orbit pair with its exact kernel `k(x)` per rank of `x`.
#[derive(Debug)]
struct Pair {
    born: usize,
    loop_orbit: usize,
    kernel: Vec<[Rational; 2]>,
}

#[derive(Debug)]
struct Job {
    column: usize,
    born: Vec<Vec<Option<usize>>>,
    /// Per loop orbit its outputs: (seed-class record, first group element
    /// of the record, negative sign).
    outputs: Vec<Vec<(usize, usize, bool)>>,
    pairs: Vec<Pair>,
    /// Per loop orbit the indices of its pairs, in pair order (one scan of
    /// the pairs, not one per loop orbit).
    by_loop: Vec<Vec<usize>>,
    /// The distinct Born orbits of the pairs, ascending (precomputed: the
    /// orbits whose transforms a task forms).
    born_used: Vec<usize>,
}

/// The certified seed FFT of one plan: its jobs and the plan's seed classes
/// without the entries the jobs cover.
#[derive(Debug)]
pub struct SeedFourier {
    fft: SymmetricGroupFftPlan,
    jobs: Vec<Job>,
    direct: Vec<Seed>,
    covered: usize,
    /// The record's carrier data prepared once per carrier and precision
    /// ([`PreparedFourier`]), shared by every executor holding the record.
    prepared: PreparedCache,
}

/// The most carriers (type and precision) a record keeps prepared
/// ([`PreparedFourier`]); the least recently used one goes first.
pub const PREPARED_CARRIERS: usize = 4;

/// The prepared carrier data of one record, keyed by (carrier type,
/// precision), most recently used last, at most [`PREPARED_CARRIERS`].
#[derive(Default)]
struct PreparedCache {
    entries: std::sync::Mutex<Vec<PreparedEntry>>,
    /// Preparations built (diagnostics and tests).
    builds: AtomicUsize,
}

type PreparedEntry = ((TypeId, u32), Arc<dyn Any + Send + Sync>);

impl std::fmt::Debug for PreparedCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PreparedCache")
    }
}

/// The carrier data of a seed Fourier record that no point changes (Wave B
/// §3.5): the Young factors and the forward transforms of every pair's
/// fixed kernel (width two: one complex value, independent of the lane
/// count), formed once per carrier and precision instead of once per lane
/// chunk. They are the exact values the per-chunk forms gave (the same
/// casts and transforms), so the seeds are bitwise unchanged.
struct PreparedFourier<T> {
    factors: Factors<T>,
    /// Per job and pair the transformed kernel: (re, im) per coefficient.
    kernels: Vec<Vec<Vec<T>>>,
}

fn invalid(message: impl Into<String>) -> RusticolError {
    RusticolError::compatibility(format!("loop v2 seed Fourier record: {}", message.into()))
}

fn require(condition: bool, message: &str) -> RusticolResult<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

/// The permutation of lexicographic rank `rank` in `S_degree`.
fn unrank(degree: usize, mut rank: usize) -> Vec<usize> {
    let mut available: Vec<usize> = (0..degree).collect();
    let mut out = Vec::with_capacity(degree);
    for position in 0..degree {
        let block: usize = (1..degree - position).product();
        out.push(available.remove(rank / block));
        rank %= block;
    }
    out
}

/// The lexicographic rank of a permutation of `0..len`.
fn rank(permutation: &[usize]) -> usize {
    let degree = permutation.len();
    let mut out = 0;
    for (position, &value) in permutation.iter().enumerate() {
        let smaller = permutation[position + 1..]
            .iter()
            .filter(|&&later| later < value)
            .count();
        out += smaller * (1..degree - position).product::<usize>();
    }
    out
}

/// `rank(h⁻¹ ∘ g)` for permutations given with `h`'s inverse.
fn relative(h_inverse: &[usize], g: &[usize], scratch: &mut [usize]) -> usize {
    for (slot, &x) in scratch.iter_mut().zip(g) {
        *slot = h_inverse[x];
    }
    rank(scratch)
}

impl SeedFourier {
    /// Load and certify a record against `program` (the plan it was exported
    /// with): indices in range, regular orbits of the record's degree, and
    /// every covered weight equal to its pair's group function exactly.
    pub fn load(json: &[u8], program: &LoopProgramV4) -> RusticolResult<Self> {
        let file: FourierFile =
            serde_json::from_slice(json).map_err(|e| invalid(format!("{e}")))?;
        require(file.schema == FOURIER_SCHEMA, "unsupported schema")?;
        require(file.degree >= 2, "the group degree must be at least 2")?;
        // The tower's own admission bounds the degree (its group order in usize).
        let fft = SymmetricGroupFftPlan::new(file.degree)?;
        let group = fft.order();
        let degree = file.degree;
        // Every element and its inverse, `degree` entries each, in two flat
        // tables (the record's orbits already hold `group` entries apiece).
        let table = group
            .checked_mul(degree)
            .ok_or_else(|| invalid("the permutation tables overflow usize"))?;
        let mut elements = Vec::with_capacity(table);
        let mut inverses = vec![0; table];
        for r in 0..group {
            let p = unrank(degree, r);
            for (i, &x) in p.iter().enumerate() {
                inverses[r * degree + x] = i;
            }
            elements.extend_from_slice(&p);
        }
        let element = |g: usize| &elements[g * degree..(g + 1) * degree];
        let inverse_of = |h: usize| &inverses[h * degree..(h + 1) * degree];
        let weight_columns = program.column_weights.iter().max().map_or(0, |w| w + 1);
        let classes = program.seed_classes.len();
        // Per (record, weight column): component -> exact weight (summed).
        let mut weights: HashMap<(usize, usize), HashMap<usize, [Rational; 2]>> = HashMap::new();
        let mut load_row = |record: usize, column: usize| {
            weights.entry((record, column)).or_insert_with(|| {
                let mut out: HashMap<usize, [Rational; 2]> = HashMap::new();
                for term in &program.seed_classes[record].columns[column] {
                    let entry = out
                        .entry(term.component as usize)
                        .or_insert_with(|| [Rational::zero(), Rational::zero()]);
                    let weight = &program.seed_weights[term.weight as usize];
                    entry[0] = &entry[0] + &weight[0];
                    entry[1] = &entry[1] + &weight[1];
                }
                out
            });
        };
        let mut rows_needed = Vec::new();
        for job in &file.jobs {
            for orbit in &job.loops {
                for &(record, _sign) in orbit {
                    if record >= 0 && (record as usize) < program.seed_classes.len() {
                        rows_needed.push((record as usize, job.column));
                    }
                }
            }
        }
        for (record, column) in rows_needed {
            if column < weight_columns {
                load_row(record, column);
            }
        }
        let weight_of = |record: usize, column: usize| -> &HashMap<usize, [Rational; 2]> {
            &weights[&(record, column)]
        };
        let zero = [Rational::zero(), Rational::zero()];
        let mut covered: BTreeMap<(usize, usize), BTreeSet<usize>> = BTreeMap::new();
        let mut jobs = Vec::with_capacity(file.jobs.len());
        let mut scratch = vec![0; degree];
        for job in &file.jobs {
            require(job.column < weight_columns, "weight column index")?;
            let born = job
                .born
                .iter()
                .map(|orbit| {
                    require(orbit.len() == group, "a Born orbit is not regular")?;
                    orbit
                        .iter()
                        .map(|&j| match j {
                            -1 => Ok(None),
                            j if j >= 0 && (j as usize) < program.born_components => {
                                Ok(Some(j as usize))
                            }
                            _ => Err(invalid("Born component index")),
                        })
                        .collect::<RusticolResult<Vec<_>>>()
                })
                .collect::<RusticolResult<Vec<_>>>()?;
            let loops = job
                .loops
                .iter()
                .map(|orbit| {
                    require(orbit.len() == group, "a loop orbit is not complete")?;
                    orbit
                        .iter()
                        .map(|&(record, sign)| {
                            require(sign == 1 || sign == -1, "a loop-orbit sign is not ±1")?;
                            match record {
                                -1 => Ok(None),
                                r if r >= 0 && (r as usize) < classes => {
                                    Ok(Some((r as usize, sign < 0)))
                                }
                                _ => Err(invalid("seed-class record index")),
                            }
                        })
                        .collect::<RusticolResult<Vec<_>>>()
                })
                .collect::<RusticolResult<Vec<_>>>()?;
            let mut seen = BTreeSet::new();
            let mut pairs = Vec::new();
            for &(a, l) in &job.pairs {
                require(a < born.len() && l < loops.len(), "orbit pair index")?;
                require(seen.insert((a, l)), "an orbit pair is given twice")?;
                let Some(g0) = loops[l].iter().position(Option::is_some) else {
                    // No class of the orbit is read by a seed key.
                    continue;
                };
                let (r0, negative0) = loops[l][g0].expect("record");
                // k(h⁻¹ ∘ g0) = s(g0) K[c(g0), b(h)].
                let mut kernel = vec![zero.clone(); group];
                {
                    let row = weight_of(r0, job.column);
                    for h in 0..group {
                        let x = relative(inverse_of(h), element(g0), &mut scratch);
                        if let Some(w) = born[a][h].and_then(|j| row.get(&j)) {
                            kernel[x] = if negative0 {
                                [-w[0].clone(), -w[1].clone()]
                            } else {
                                w.clone()
                            };
                        }
                    }
                }
                // Certify every record of the orbit on every Born element
                // (a record recurs at every element of its stabiliser coset).
                let mut records = BTreeSet::new();
                for (g, entry) in loops[l].iter().enumerate() {
                    let Some((r, negative)) = *entry else {
                        continue;
                    };
                    records.insert(r);
                    let row = weight_of(r, job.column);
                    for h in 0..group {
                        let x = relative(inverse_of(h), element(g), &mut scratch);
                        let w = born[a][h].and_then(|j| row.get(&j)).unwrap_or(&zero);
                        let k = &kernel[x];
                        let equal = if negative {
                            w[0] == -k[0].clone() && w[1] == -k[1].clone()
                        } else {
                            w[0] == k[0] && w[1] == k[1]
                        };
                        if !equal {
                            return Err(invalid(format!(
                                "the plan's weight of record {r} at component {:?} is not \
                                 the group function of orbit pair ({a}, {l})",
                                born[a][h]
                            )));
                        }
                    }
                }
                for r in records {
                    let entry = covered.entry((r, job.column)).or_default();
                    for j in born[a].iter().flatten() {
                        require(entry.insert(*j), "two pairs cover one seed weight")?;
                    }
                }
                pairs.push(Pair {
                    born: a,
                    loop_orbit: l,
                    kernel,
                });
            }
            let mut outputs = vec![Vec::new(); loops.len()];
            for pair in &pairs {
                let orbit = &mut outputs[pair.loop_orbit];
                if !orbit.is_empty() {
                    continue;
                }
                let mut first = BTreeSet::new();
                for (g, entry) in loops[pair.loop_orbit].iter().enumerate() {
                    if let Some((r, negative)) = *entry
                        && first.insert(r)
                    {
                        orbit.push((r, g, negative));
                    }
                }
            }
            if !pairs.is_empty() {
                let mut by_loop = vec![Vec::new(); loops.len()];
                for (index, pair) in pairs.iter().enumerate() {
                    by_loop[pair.loop_orbit].push(index);
                }
                let born_used = pairs
                    .iter()
                    .map(|pair| pair.born)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                jobs.push(Job {
                    column: job.column,
                    born,
                    outputs,
                    pairs,
                    by_loop,
                    born_used,
                });
            }
        }
        // A record's outputs come from one loop orbit per weight column and
        // loop order: two jobs may share a record only on disjoint components
        // (checked above), so each job adds its own convolution.
        let mut direct = program.seed_classes.clone();
        let mut removed = 0;
        for ((record, column), components) in &covered {
            let terms = &mut direct[*record].columns[*column];
            let before = terms.len();
            terms.retain(|term| !components.contains(&(term.component as usize)));
            removed += before - terms.len();
        }
        Ok(Self {
            fft,
            jobs,
            direct,
            covered: removed,
            prepared: PreparedCache::default(),
        })
    }

    /// The record's prepared data in the carrier of `zero` (its type and
    /// precision), formed on first use and kept ([`PreparedFourier`]).
    fn prepared<T: Carrier + Real>(&self, zero: &T) -> Arc<PreparedFourier<T>> {
        let key = (TypeId::of::<T>(), zero.get_precision());
        let mut entries = self
            .prepared
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(at) = entries.iter().position(|(k, _)| *k == key) {
            let entry = entries.remove(at);
            let prepared = Arc::clone(&entry.1)
                .downcast::<PreparedFourier<T>>()
                .expect("a prepared record of its key's carrier");
            entries.push(entry);
            return prepared;
        }
        let prepared = Arc::new(self.prepare(zero));
        self.prepared.builds.fetch_add(1, Ordering::Relaxed);
        if entries.len() >= PREPARED_CARRIERS {
            entries.remove(0);
        }
        entries.push((key, Arc::clone(&prepared) as Arc<dyn Any + Send + Sync>));
        prepared
    }

    /// Form the prepared data of the carrier of `zero`.
    fn prepare<T: Carrier + Real>(&self, zero: &T) -> PreparedFourier<T> {
        let factors = Factors::new(&self.fft, zero);
        let group = self.fft.order();
        let mut work = Workspace::new(group, 2, zero);
        let kernels = self
            .jobs
            .iter()
            .map(|job| {
                job.pairs
                    .iter()
                    .map(|pair| {
                        let values: Vec<T> = pair
                            .kernel
                            .iter()
                            .flat_map(|[re, im]| [cast(zero, re), cast(zero, im)])
                            .collect();
                        let mut out = vec![zero.clone(); 2 * group];
                        forward(&self.fft, &factors, 2, &values, &mut out, &mut work, zero);
                        out
                    })
                    .collect()
            })
            .collect();
        PreparedFourier { factors, kernels }
    }

    /// Carrier preparations built so far ([`PreparedFourier`]).
    pub fn preparations(&self) -> usize {
        self.prepared.builds.load(Ordering::Relaxed)
    }

    /// Jobs (weight column, Born order, loop order, Born grade) with a
    /// certified pair.
    pub fn jobs(&self) -> usize {
        self.jobs.len()
    }

    /// Certified orbit pairs over every job.
    pub fn pairs(&self) -> usize {
        self.jobs.iter().map(|job| job.pairs.len()).sum()
    }

    /// Plan seed weights the FFT contracts instead of the direct sum.
    pub fn covered(&self) -> usize {
        self.covered
    }

    /// The group order `m!`.
    pub fn group_order(&self) -> usize {
        self.fft.order()
    }
}

// ----------------------------------------------------------- the transform

/// Young factors of every tower level in one carrier: per level, irrep and
/// (generator, basis vector) its partner, `1/r` and `sqrt(1 - 1/r²)`; the
/// inverse weights `d_λ/m!` of the top level.
struct Factors<T> {
    levels: Vec<Vec<Vec<Action<T>>>>,
    weights: Vec<T>,
}

#[derive(Clone)]
struct Action<T> {
    partner: usize,
    /// `|r| = 1`: the basis vector is fixed, `±1` (`flip` for -1).
    fixed: bool,
    flip: bool,
    diagonal: T,
    mixing: T,
}

impl<T: Carrier + Real> Factors<T> {
    fn new(fft: &SymmetricGroupFftPlan, zero: &T) -> Self {
        let levels = fft
            .levels()
            .iter()
            .map(|level| {
                level
                    .irreps
                    .iter()
                    .map(|irrep| {
                        irrep
                            .generators
                            .iter()
                            .map(|action| {
                                let r = i64::from(action.axial);
                                let diagonal =
                                    cast(zero, &Rational::new(Integer::from(1), Integer::from(r)));
                                let mixing = if r.abs() == 1 {
                                    zero.clone()
                                } else {
                                    cast(
                                        zero,
                                        &Rational::new(
                                            Integer::from(r * r - 1),
                                            Integer::from(r * r),
                                        ),
                                    )
                                    .sqrt()
                                };
                                Action {
                                    partner: action.partner as usize,
                                    fixed: r.abs() == 1,
                                    flip: r == -1,
                                    diagonal,
                                    mixing,
                                }
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let order = fft.order() as i64;
        let weights = fft
            .blocks()
            .map(|block| {
                cast(
                    zero,
                    &Rational::new(
                        Integer::from(block.dimension() as i64),
                        Integer::from(order),
                    ),
                )
            })
            .collect();
        Self { levels, weights }
    }
}

/// Left multiplication of the `d × d` column-major block (`lanes` reals per
/// entry) by one Young generator.
#[inline(always)]
fn apply_generator_body<T: Carrier>(
    dimension: usize,
    actions: &[Action<T>],
    generator: usize,
    block: &mut [T],
    lanes: usize,
) {
    let actions = &actions[generator * dimension..(generator + 1) * dimension];
    for first in 0..dimension {
        let action = &actions[first];
        let other = action.partner;
        if other < first {
            continue;
        }
        if other == first {
            debug_assert!(action.fixed);
            if action.flip {
                for column in 0..dimension {
                    let base = (column * dimension + first) * lanes;
                    for value in &mut block[base..base + lanes] {
                        *value = -value.clone();
                    }
                }
            }
            continue;
        }
        let partner = &actions[other];
        let a_diag = &action.diagonal;
        let a_mix = &action.mixing;
        let p_mix = &partner.mixing;
        let p_diag = &partner.diagonal;
        for column in 0..dimension {
            let first_base = (column * dimension + first) * lanes;
            let other_base = (column * dimension + other) * lanes;
            let (first_slice, other_slice) = if first_base < other_base {
                let (lo, hi) = block.split_at_mut(other_base);
                (&mut lo[first_base..first_base + lanes], &mut hi[..lanes])
            } else {
                let (lo, hi) = block.split_at_mut(first_base);
                (&mut hi[..lanes], &mut lo[other_base..other_base + lanes])
            };
            for lane in 0..lanes {
                let a = first_slice[lane].clone();
                let b = other_slice[lane].clone();
                first_slice[lane] = a_diag.clone() * &a + a_mix.clone() * &b;
                other_slice[lane] = p_mix.clone() * &a + p_diag.clone() * &b;
            }
        }
    }
}

dispatched! {
    fn apply_generator<T: Carrier>(
        dimension: usize,
        actions: &[Action<T>],
        generator: usize,
        block: &mut [T],
        lanes: usize,
    ) => apply_generator_body;
}

#[allow(clippy::too_many_arguments)]
fn transform_level<T: Carrier>(
    level: &SymmetricGroupLevel,
    child: &SymmetricGroupLevel,
    actions: &[Vec<Action<T>>],
    input: &[T],
    output: &mut [T],
    block: &mut Vec<T>,
    lanes: usize,
    total: usize,
    zero: &T,
) {
    for group_start in (0..total).step_by(level.order) {
        output[group_start * lanes..(group_start + level.order) * lanes].fill(zero.clone());
        for coset in 0..level.degree {
            let child_start = group_start + coset * child.order;
            for (index, irrep) in level.irreps.iter().enumerate() {
                let d = irrep.dimension;
                block.clear();
                block.resize(d * d * lanes, zero.clone());
                for branch in irrep.branches.iter() {
                    let sub = &child.irreps[branch.child_irrep as usize];
                    let offset = branch.basis_offset as usize;
                    for column in 0..sub.dimension {
                        for row in 0..sub.dimension {
                            let source = (child_start
                                + sub.coefficient_offset
                                + column * sub.dimension
                                + row)
                                * lanes;
                            let target = ((offset + column) * d + offset + row) * lanes;
                            block[target..target + lanes]
                                .clone_from_slice(&input[source..source + lanes]);
                        }
                    }
                }
                // The coset representative is s_i s_(i+1) ... s_(m-1): its
                // rightmost factor acts first.
                for generator in (coset..level.degree - 1).rev() {
                    apply_generator(d, &actions[index], generator, block, lanes);
                }
                let offset = (group_start + irrep.coefficient_offset) * lanes;
                for (target, value) in output[offset..offset + d * d * lanes]
                    .iter_mut()
                    .zip(block.iter())
                {
                    *target += value;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn transpose_level<T: Carrier>(
    level: &SymmetricGroupLevel,
    child: &SymmetricGroupLevel,
    actions: &[Vec<Action<T>>],
    input: &[T],
    output: &mut [T],
    block: &mut Vec<T>,
    lanes: usize,
    total: usize,
    zero: &T,
) {
    for group_start in (0..total).step_by(level.order) {
        output[group_start * lanes..(group_start + level.order) * lanes].fill(zero.clone());
        for coset in 0..level.degree {
            let child_start = group_start + coset * child.order;
            for (index, irrep) in level.irreps.iter().enumerate() {
                let d = irrep.dimension;
                let start = (group_start + irrep.coefficient_offset) * lanes;
                block.clear();
                block.extend_from_slice(&input[start..start + d * d * lanes]);
                for generator in coset..level.degree - 1 {
                    apply_generator(d, &actions[index], generator, block, lanes);
                }
                for branch in irrep.branches.iter() {
                    let sub = &child.irreps[branch.child_irrep as usize];
                    let offset = branch.basis_offset as usize;
                    for column in 0..sub.dimension {
                        for row in 0..sub.dimension {
                            let source = ((offset + column) * d + offset + row) * lanes;
                            let target = (child_start
                                + sub.coefficient_offset
                                + column * sub.dimension
                                + row)
                                * lanes;
                            for lane in 0..lanes {
                                output[target + lane] += &block[source + lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Scratch of one transform.
struct Workspace<T> {
    buffer: Vec<T>,
    block: Vec<T>,
}

impl<T: Carrier> Workspace<T> {
    fn new(group: usize, lanes: usize, zero: &T) -> Self {
        Self {
            buffer: vec![zero.clone(); group * lanes],
            block: Vec::new(),
        }
    }
}

/// `F_λ = Σ_g f(g) ρ_λ(g)` of `lanes` real functions (lane innermost; values
/// at lexicographic ranks, coefficients packed as the plan's blocks).
fn forward<T: Carrier>(
    fft: &SymmetricGroupFftPlan,
    factors: &Factors<T>,
    lanes: usize,
    values: &[T],
    coefficients: &mut [T],
    work: &mut Workspace<T>,
    zero: &T,
) {
    let total = fft.order();
    let buffer = &mut work.buffer;
    fft.for_each_recursive_to_lexicographic(|recursive, lexicographic| {
        let source = lexicographic * lanes;
        buffer[recursive * lanes..(recursive + 1) * lanes]
            .clone_from_slice(&values[source..source + lanes]);
    });
    let levels = fft.levels();
    let mut in_buffer = true;
    for degree in 2..levels.len() {
        let (level, child, actions) = (
            &levels[degree],
            &levels[degree - 1],
            &factors.levels[degree],
        );
        if in_buffer {
            transform_level(
                level,
                child,
                actions,
                &work.buffer,
                coefficients,
                &mut work.block,
                lanes,
                total,
                zero,
            );
        } else {
            transform_level(
                level,
                child,
                actions,
                coefficients,
                &mut work.buffer,
                &mut work.block,
                lanes,
                total,
                zero,
            );
        }
        in_buffer = !in_buffer;
    }
    if in_buffer {
        coefficients.clone_from_slice(&work.buffer);
    }
}

/// The inverse of [`forward`]: `f(g) = Σ_λ (d_λ/m!) tr(ρ_λ(g)ᵀ F_λ)`.
fn inverse<T: Carrier>(
    fft: &SymmetricGroupFftPlan,
    factors: &Factors<T>,
    lanes: usize,
    coefficients: &[T],
    values: &mut [T],
    work: &mut Workspace<T>,
    zero: &T,
) {
    let total = fft.order();
    work.buffer.clone_from_slice(coefficients);
    for (block, weight) in fft.blocks().zip(&factors.weights) {
        let start = block.coefficient_offset() * lanes;
        for value in &mut work.buffer[start..start + block.coefficient_count() * lanes] {
            *value = value.clone() * weight;
        }
    }
    let levels = fft.levels();
    let mut in_buffer = true;
    for degree in (2..levels.len()).rev() {
        let (level, child, actions) = (
            &levels[degree],
            &levels[degree - 1],
            &factors.levels[degree],
        );
        if in_buffer {
            transpose_level(
                level,
                child,
                actions,
                &work.buffer,
                values,
                &mut work.block,
                lanes,
                total,
                zero,
            );
        } else {
            transpose_level(
                level,
                child,
                actions,
                values,
                &mut work.buffer,
                &mut work.block,
                lanes,
                total,
                zero,
            );
        }
        in_buffer = !in_buffer;
    }
    if !in_buffer {
        work.buffer.clone_from_slice(values);
    }
    let buffer = &work.buffer;
    fft.for_each_recursive_to_lexicographic(|recursive, lexicographic| {
        let target = lexicographic * lanes;
        values[target..target + lanes]
            .clone_from_slice(&buffer[recursive * lanes..(recursive + 1) * lanes]);
    });
}

// ------------------------------------------------------------- the seeds

/// Born rows per transform: the rows of a task are folded into the
/// transform's lane dimension (`rows × 2L` real lanes), which amortises the
/// tower walk over them and keeps every inner loop contiguous.
const ROWS_PER_TASK: usize = 16;

/// Flat FFT outputs of one (job, block of Born rows): one contiguous buffer
/// holding, per output record, `rows.len()` lane vectors (avoids allocating
/// a separate `Vec` per (row, record) and lets callers accumulate and drop
/// chunk by chunk).
struct TaskOutput<T> {
    records: Vec<usize>,
    data: Vec<T>,
}

/// Complex block matrix multiply `product += source * kernel` over `row_count`
/// Born rows of `L`-lane complex vectors, dispatched for widest SIMD.
#[inline(always)]
fn fourier_block_mul_body<T: Carrier, const L: usize>(
    fft: &SymmetricGroupFftPlan,
    source: &[T],
    kernel: &[T],
    row_count: usize,
    product: &mut [T],
) {
    let v = lane_vector_len(L);
    let n = row_count * v;
    for block in fft.blocks() {
        let d = block.dimension();
        let offset = block.coefficient_offset();
        for column in 0..d {
            for r in 0..d {
                let target = (offset + column * d + r) * n;
                for inner in 0..d {
                    let k = offset + column * d + inner;
                    let kr = kernel[2 * k].clone();
                    let ki = kernel[2 * k + 1].clone();
                    if kr.is_zero() && ki.is_zero() {
                        continue;
                    }
                    let s = (offset + inner * d + r) * n;
                    if ki.is_zero() {
                        for b in 0..row_count {
                            let (fr, fi) = source[s + b * v..][..v].split_at(L);
                            let (pr, pi) = product[target + b * v..][..v].split_at_mut(L);
                            for lane in 0..L {
                                pr[lane] += kr.clone() * &fr[lane];
                                pi[lane] += kr.clone() * &fi[lane];
                            }
                        }
                    } else {
                        for b in 0..row_count {
                            let (fr, fi) = source[s + b * v..][..v].split_at(L);
                            let (pr, pi) = product[target + b * v..][..v].split_at_mut(L);
                            for lane in 0..L {
                                pr[lane] += kr.clone() * &fr[lane] - ki.clone() * &fi[lane];
                                pi[lane] += kr.clone() * &fi[lane] + ki.clone() * &fr[lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

dispatched! {
    fn fourier_block_mul<T: Carrier, const L: usize>(
        fft: &SymmetricGroupFftPlan,
        source: &[T],
        kernel: &[T],
        row_count: usize,
        product: &mut [T],
    ) => fourier_block_mul_body;
}

/// The reused buffers of one worker's Fourier tasks (Wave B §3.5): the
/// transform scratch and the value, product and convolution vectors, sized
/// per task (`group × rows × lanes`).
struct TaskScratch<T> {
    work: Workspace<T>,
    values: Vec<T>,
    product: Vec<T>,
    convolution: Vec<T>,
}

impl<T: Carrier> TaskScratch<T> {
    fn new() -> Self {
        Self {
            work: Workspace {
                buffer: Vec::new(),
                block: Vec::new(),
            },
            values: Vec::new(),
            product: Vec::new(),
            convolution: Vec::new(),
        }
    }

    /// Size every vector to `len` reals (values zero, as freshly allocated).
    fn size(&mut self, len: usize, zero: &T) {
        for buffer in [
            &mut self.work.buffer,
            &mut self.values,
            &mut self.product,
            &mut self.convolution,
        ] {
            buffer.clear();
            buffer.resize(len, zero.clone());
        }
    }
}

/// The covered seeds of the Born rows `rows` for one job.
#[allow(clippy::too_many_arguments)]
fn job_rows<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    fourier: &SeedFourier,
    factors: &Factors<T>,
    job: &Job,
    kernels: &[Vec<T>],
    data: &LaneData<T, L>,
    rows: &[usize],
    scratch: &mut TaskScratch<T>,
) -> TaskOutput<T> {
    let v = lane_vector_len(L);
    let n = rows.len() * v;
    let group = fourier.fft.order();
    let zero = &data.zero;
    scratch.size(group * n, zero);
    let TaskScratch {
        work,
        values,
        product,
        convolution,
    } = scratch;
    let mut born: BTreeMap<usize, Vec<T>> = BTreeMap::new();
    for &a in &job.born_used {
        // f_a(h) = conj(A0_{b_a(h)}), per row a lane vector of the lane block.
        for (h, component) in job.born[a].iter().enumerate() {
            for (r, &row) in rows.iter().enumerate() {
                let target = &mut values[h * n + r * v..][..v];
                match component {
                    Some(j) => {
                        let source = &data.born[(row * plan.born_components + j) * v..][..v];
                        target[..L].clone_from_slice(&source[..L]);
                        for (t, s) in target[L..].iter_mut().zip(&source[L..]) {
                            *t = -s.clone();
                        }
                    }
                    None => target.fill(zero.clone()),
                }
            }
        }
        let mut transformed = vec![zero.clone(); group * n];
        forward(
            &fourier.fft,
            factors,
            n,
            values,
            &mut transformed,
            work,
            zero,
        );
        born.insert(a, transformed);
    }
    let total_records: usize = job.outputs.iter().map(Vec::len).sum();
    let mut records = Vec::with_capacity(total_records);
    let mut out_data = Vec::with_capacity(total_records * n);
    for (l, outputs) in job.outputs.iter().enumerate() {
        if outputs.is_empty() {
            continue;
        }
        product.fill(zero.clone());
        for &index in &job.by_loop[l] {
            let (pair, kernel) = (&job.pairs[index], &kernels[index]);
            let source = &born[&pair.born];
            // R(r, c) += F(r, i) K(i, c), complex, per block.
            fourier_block_mul::<T, L>(&fourier.fft, source, kernel, rows.len(), product);
        }
        inverse(
            &fourier.fft,
            factors,
            n,
            product,
            convolution,
            work,
            zero,
        );
        for &(record, g, negative) in outputs {
            records.push(record);
            let slice = &convolution[g * n..(g + 1) * n];
            if negative {
                out_data.extend(slice.iter().map(|x| -x.clone()));
            } else {
                out_data.extend_from_slice(slice);
            }
        }
    }
    TaskOutput {
        records,
        data: out_data,
    }
}

/// `U0` of every seed key ([`super::seeds::seeds`]) with the certified pairs
/// of `fourier` contracted by the symmetric-group FFT in the carrier and the
/// other weights directly.
pub fn seeds_fourier<T: Carrier + Real, const L: usize>(
    plan: &LoopProgramV4,
    fourier: &SeedFourier,
    data: &LaneData<T, L>,
) -> Seeds<T> {
    if plan.dressed {
        return contract(plan, &fourier.direct, None, data);
    }
    let zero = &data.zero;
    let v = lane_vector_len(L);
    let columns = plan.columns;
    let born_live = live_born_rows::<T, L>(plan, data);
    let mut classes = contract_direct_classes::<T, L>(plan, &fourier.direct, &born_live, data);
    // The Young factors and the transformed pair kernels: prepared once per
    // carrier and precision and kept by the record (Wave B §3.5).
    let prepared = fourier.prepared(zero);
    let (factors, kernels) = (&prepared.factors, &prepared.kernels);
    // Per job its live Born rows some column of its weight column keeps, in
    // blocks of `ROWS_PER_TASK`.
    let tasks: Vec<(usize, Vec<usize>)> = fourier
        .jobs
        .iter()
        .enumerate()
        .flat_map(|(k, job)| {
            let rows: Vec<usize> = (0..plan.rows)
                .filter(|&h| {
                    born_live[h]
                        && plan
                            .column_weights
                            .iter()
                            .enumerate()
                            .any(|(o, &w)| w == job.column && plan.column_rows.keeps(h, o))
                })
                .collect();
            rows.chunks(ROWS_PER_TASK)
                .map(|block| (k, block.to_vec()))
                .collect::<Vec<_>>()
        })
        .collect();
    // Process tasks in thread-sized batches so peak memory holds `classes`
    // plus at most one task buffer per worker thread instead of duplicating
    // every class across all rows simultaneously. The batch's task scratches
    // (one per task slot, each sized afresh by its task) are kept across the
    // batches; one worker runs its batches in order without tasks.
    let batch_size = rayon::current_num_threads().max(1);
    let mut scratches: Vec<TaskScratch<T>> = (0..batch_size.min(tasks.len()))
        .map(|_| TaskScratch::new())
        .collect();
    let run = |(k, rows): &(usize, Vec<usize>), scratch: &mut TaskScratch<T>| {
        job_rows(
            plan,
            fourier,
            factors,
            &fourier.jobs[*k],
            &kernels[*k],
            data,
            rows,
            scratch,
        )
    };
    for task_batch in tasks.chunks(batch_size) {
        let outputs: Vec<TaskOutput<T>> = if batch_size == 1 {
            task_batch
                .iter()
                .map(|task| run(task, &mut scratches[0]))
                .collect()
        } else {
            task_batch
                .par_iter()
                .zip(scratches.par_iter_mut())
                .map(|(task, scratch)| run(task, scratch))
                .collect()
        };
        for ((k, rows), output) in task_batch.iter().zip(outputs) {
            let w = fourier.jobs[*k].column;
            let row_count = rows.len();
            let stride = row_count * v;
            for (idx, &record) in output.records.iter().enumerate() {
                let record_data = &output.data[idx * stride..(idx + 1) * stride];
                let out = &mut classes[record];
                for (b, &h) in rows.iter().enumerate() {
                    let lanes = &record_data[b * v..(b + 1) * v];
                    for (o, &column) in plan.column_weights.iter().enumerate() {
                        if column != w || !plan.column_rows.keeps(h, o) {
                            continue;
                        }
                        let target = &mut out[(h * columns + o) * v..][..v];
                        for (t, x) in target.iter_mut().zip(lanes) {
                            *t += x;
                        }
                    }
                }
            }
        }
    }
    from_classes::<T, L>(plan, classes, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbolica::domains::float::{DoubleFloat, RealLike};

    fn sample(seed: usize) -> f64 {
        let x = (seed as f64 * 0.618_033_988_75).fract();
        x - 0.5
    }

    /// A synthetic plan on S_3: one regular Born orbit (components 0..6 at
    /// the ranks of h), one loop orbit of three classes with stabiliser
    /// {e, τ} (τ = (0 2 1), the classes are the cosets {g, g∘τ}, sign -1 on
    /// g∘τ: an adjoint ring's reflection), a fourth class outside the orbit
    /// and a seed key combining two classes. Weights K[c(g), b(h)] s(g) =
    /// k(h⁻¹ ∘ g) with k(x ∘ τ) = -k(x).
    fn synthetic(perturb: bool) -> (Vec<u8>, Vec<u8>) {
        let degree = 3;
        let group = 6;
        let tau = [0, 2, 1];
        let elements: Vec<Vec<usize>> = (0..group).map(|r| unrank(degree, r)).collect();
        let mut k = vec![(0i64, 0i64); group];
        for x in [0, 2, 4] {
            let xt: Vec<usize> = tau.iter().map(|&i| elements[x][i]).collect();
            let value = (3 * x as i64 + 1, 2 - x as i64);
            k[x] = value;
            k[rank(&xt)] = (-value.0, -value.1);
        }
        let mut scratch = vec![0; degree];
        let mut classes = Vec::new();
        for g in [0, 2, 4] {
            let mut terms = Vec::new();
            for h in 0..group {
                let mut inverse = vec![0; degree];
                for (i, &x) in elements[h].iter().enumerate() {
                    inverse[x] = i;
                }
                let (re, im) = k[relative(&inverse, &elements[g], &mut scratch)];
                let re = if perturb && g == 2 && h == 3 {
                    re + 1
                } else {
                    re
                };
                terms.push(format!("[{h},\"{re}/7\",\"{im}/5\"]"));
            }
            classes.push(format!("{{\"columns\":[[{}]]}}", terms.join(",")));
        }
        classes.push(r#"{"columns":[[[1,"2","-1"],[4,"1/3","0"]]]}"#.to_string());
        let plan = format!(
            r#"{{"schema":4,"legs":2,"rows":2,"helicities":[[0],[-1,1]],"columns":1,
            "average":1,"born_components":6,"constants":0,"masses":0,"block_rows":[],
            "kernels":[],"contents":[],"factors":[],"seed_classes":[{}],
            "seeds":[{{"classes":[[0,"1","0"]]}},{{"classes":[[1,"1","0"]]}},
                {{"classes":[[2,"-1/2","3"],[3,"1","0"]]}}],
            "families":[],"forward":null}}"#,
            classes.join(",")
        );
        let record = r#"{"schema":1,"degree":3,"jobs":[{"column":0,
            "born":[[0,1,2,3,4,5]],
            "loop":[[[0,1],[0,-1],[1,1],[1,-1],[2,1],[2,-1]]],
            "pairs":[[0,0]]}]}"#;
        (plan.into_bytes(), record.as_bytes().to_vec())
    }

    fn batch<T: Carrier>(zero: &T) -> super::super::dress::V2Batch<T> {
        use symbolica::domains::float::Complex;
        let value = |i: usize| {
            Complex::new(
                zero.from_rational(&Rational::new(
                    Integer::from((7 * i % 11) as i64 - 5),
                    Integer::from(3),
                )),
                zero.from_rational(&Rational::new(
                    Integer::from((5 * i % 13) as i64 - 6),
                    Integer::from(7),
                )),
            )
        };
        super::super::dress::V2Batch {
            momenta: vec![vec![Rational::zero(); 8]; 2],
            scales: vec![Rational::from(1); 2],
            masses: Vec::new(),
            masses_imaginary: Vec::new(),
            leg_masses: Vec::new(),
            constants: Vec::new(),
            block_rows: vec![Vec::new(); 2],
            born: (0..2)
                .map(|p| (0..12).map(|i| value(12 * p + i + 1)).collect())
                .collect(),
        }
    }

    fn assert_seeds_agree<T: Carrier + Real + RealLike>(zero: &T, tolerance: f64) {
        let (plan, record) = synthetic(false);
        let plan = LoopProgramV4::load(&plan).unwrap();
        let fourier = SeedFourier::load(&record, &plan).unwrap();
        assert_eq!(
            (fourier.jobs(), fourier.pairs(), fourier.covered()),
            (1, 1, 18)
        );
        let batch = batch(zero);
        let data = LaneData::<T, 2>::new(&plan, &batch, &[0, 1], zero).unwrap();
        let mut direct = super::super::seeds::seeds(&plan, &data);
        let mut fast = seeds_fourier(&plan, &fourier, &data);
        direct.materialise::<2>(zero);
        fast.materialise::<2>(zero);
        assert!(!direct.values().is_empty());
        assert_eq!(fast.values().len(), direct.values().len());
        for (a, b) in fast.values().iter().zip(direct.values()) {
            let scale = b.iter().map(|x| x.to_f64().abs()).fold(0.0, f64::max);
            assert!(scale > 0.0);
            for (x, y) in a.iter().zip(b) {
                let error = (x.clone() - y).to_f64().abs();
                assert!(error <= tolerance * scale, "{error} vs {scale}");
            }
        }
    }

    /// FFT seeds equal the direct seeds of the same plan (binary64 and
    /// double-double, stabilisers and signs included), and a plan whose
    /// weights break the group function refuses the record.
    #[test]
    fn certified_seeds_equal_the_direct_contraction() {
        assert_seeds_agree(&0.0, 1e-14);
        assert_seeds_agree(&DoubleFloat::from(0.0), 1e-30);
        let (plan, record) = synthetic(true);
        let plan = LoopProgramV4::load(&plan).unwrap();
        let error = SeedFourier::load(&record, &plan).unwrap_err().to_string();
        assert!(error.contains("not the group function"), "{error}");
        // An orbit of the wrong size is refused.
        let (plan, _) = synthetic(false);
        let plan = LoopProgramV4::load(&plan).unwrap();
        let short = br#"{"schema":1,"degree":3,"jobs":[{"column":0,"born":[[0,1,2]],
            "loop":[[[0,1],[0,-1],[1,1],[1,-1],[2,1],[2,-1]]],"pairs":[[0,0]]}]}"#;
        assert!(SeedFourier::load(short, &plan).is_err());
    }

    /// The seeds of the synthetic plan through `fourier` in the carrier of
    /// `zero`, materialised.
    fn fourier_seeds<T: Carrier + Real>(
        plan: &LoopProgramV4,
        fourier: &SeedFourier,
        zero: &T,
    ) -> Vec<Vec<T>> {
        let batch = batch(zero);
        let data = LaneData::<T, 2>::new(plan, &batch, &[0, 1], zero).unwrap();
        let mut seeds = seeds_fourier(plan, fourier, &data);
        seeds.materialise::<2>(zero);
        seeds.values().to_vec()
    }

    /// Wave B §3.5: a record prepares each carrier (type and precision)
    /// once and reuses it on later calls, bitwise the seeds a fresh record
    /// forms; precisions never share a preparation (each call's values keep
    /// its precision); at most `PREPARED_CARRIERS` are kept, the least
    /// recently used dropped and rebuilt when used again.
    #[test]
    fn prepared_carriers_are_reused_and_isolated() {
        use symbolica::domains::float::{Float, Numeric};
        let (plan, record) = synthetic(false);
        let plan = LoopProgramV4::load(&plan).unwrap();
        let fourier = SeedFourier::load(&record, &plan).unwrap();
        let fresh = || SeedFourier::load(&record, &plan).unwrap();
        let bits = |values: &[Vec<f64>]| -> Vec<Vec<u64>> {
            values.iter().map(|v| v.iter().map(|x| x.to_bits()).collect()).collect()
        };
        assert_eq!(fourier.preparations(), 0);
        let first = fourier_seeds(&plan, &fourier, &0.0);
        assert_eq!(fourier.preparations(), 1);
        let again = fourier_seeds(&plan, &fourier, &0.0);
        assert_eq!(fourier.preparations(), 1);
        assert_eq!(bits(&first), bits(&again));
        assert_eq!(bits(&first), bits(&fourier_seeds(&plan, &fresh(), &0.0)));
        let dd = fourier_seeds(&plan, &fourier, &DoubleFloat::from(0.0));
        assert_eq!(fourier.preparations(), 2);
        assert_eq!(dd, fourier_seeds(&plan, &fresh(), &DoubleFloat::from(0.0)));
        let low = fourier_seeds(&plan, &fourier, &Float::new(128));
        let high = fourier_seeds(&plan, &fourier, &Float::new(256));
        assert_eq!(fourier.preparations(), 4);
        let precisions = |values: &[Vec<Float>]| -> std::collections::BTreeSet<u32> {
            values.iter().flatten().map(|x| x.get_precision()).collect()
        };
        assert_eq!(high, fourier_seeds(&plan, &fresh(), &Float::new(256)));
        let (low, high) = (precisions(&low), precisions(&high));
        assert!(low.last() <= Some(&128) && high.first() > Some(&128), "{low:?} {high:?}");
        // binary64 is still kept (four carriers); a fifth drops the least
        // recently used (double-double), which is rebuilt on its next use.
        assert_eq!(bits(&fourier_seeds(&plan, &fourier, &0.0)), bits(&first));
        assert_eq!(fourier.preparations(), 4);
        fourier_seeds(&plan, &fourier, &Float::new(512));
        assert_eq!(fourier.preparations(), 5);
        assert_eq!(fourier.prepared.entries.lock().unwrap().len(), PREPARED_CARRIERS);
        assert_eq!(fourier_seeds(&plan, &fourier, &DoubleFloat::from(0.0)), dd);
        assert_eq!(fourier.preparations(), 6);
    }

    #[test]
    fn ranks_invert_unranks() {
        for degree in 1..=5 {
            let order: usize = (1..=degree).product();
            for r in 0..order {
                assert_eq!(rank(&unrank(degree, r)), r);
            }
        }
    }

    /// The carrier transforms equal the tree engine's binary64 transforms,
    /// and the inverse undoes the forward one (double-double to its rounding).
    #[test]
    fn carrier_transforms_match_the_tree_engine() {
        for degree in 2..=6 {
            let fft = SymmetricGroupFftPlan::new(degree).unwrap();
            let group = fft.order();
            let lanes = 3;
            let values: Vec<f64> = (0..group * lanes).map(|i| sample(7 * i + 1)).collect();
            let factors = Factors::new(&fft, &0.0);
            let mut work = Workspace::new(group, lanes, &0.0);
            let mut ours = vec![0.0; group * lanes];
            forward(&fft, &factors, lanes, &values, &mut ours, &mut work, &0.0);
            let pairs: Vec<(f64, f64)> = values.iter().map(|&x| (x, 0.0)).collect();
            let mut theirs = vec![(0.0, 0.0); group * lanes];
            let mut workspace = fft.workspace(lanes).unwrap();
            fft.forward_lanes(lanes, &pairs, &mut theirs, &mut workspace)
                .unwrap();
            for (a, b) in ours.iter().zip(&theirs) {
                assert!((a - b.0).abs() <= 1e-13, "degree {degree}: {a} {b:?}");
            }
            let mut back = vec![0.0; group * lanes];
            inverse(&fft, &factors, lanes, &ours, &mut back, &mut work, &0.0);
            for (a, b) in back.iter().zip(&values) {
                assert!((a - b).abs() <= 1e-13, "degree {degree}");
            }
            // Double-double: the round trip to its own rounding.
            let zero = DoubleFloat::from(0.0);
            let factors = Factors::new(&fft, &zero);
            let values: Vec<DoubleFloat> = values.iter().map(|&x| DoubleFloat::from(x)).collect();
            let mut work = Workspace::new(group, lanes, &zero);
            let mut coefficients = vec![zero; group * lanes];
            forward(
                &fft,
                &factors,
                lanes,
                &values,
                &mut coefficients,
                &mut work,
                &zero,
            );
            let mut back = vec![zero; group * lanes];
            inverse(
                &fft,
                &factors,
                lanes,
                &coefficients,
                &mut back,
                &mut work,
                &zero,
            );
            for (a, b) in back.iter().zip(&values) {
                let error = (a.clone() - b).to_f64().abs();
                assert!(error <= 1e-29, "degree {degree}: {error}");
            }
        }
    }

    /// `F[f ⋆ k] = F[f] F[k]` with `(f ⋆ k)(g) = Σ_h f(h) k(h⁻¹ ∘ g)` and the
    /// block product of [`job_rows`].
    #[test]
    fn block_products_are_group_convolutions() {
        for degree in 2..=5 {
            let fft = SymmetricGroupFftPlan::new(degree).unwrap();
            let group = fft.order();
            let factors = Factors::new(&fft, &0.0);
            let elements: Vec<Vec<usize>> = (0..group).map(|r| unrank(degree, r)).collect();
            let f: Vec<f64> = (0..group).map(|i| sample(3 * i + 2)).collect();
            let k: Vec<f64> = (0..group).map(|i| sample(11 * i + 5)).collect();
            let mut work = Workspace::new(group, 1, &0.0);
            let (mut fh, mut kh) = (vec![0.0; group], vec![0.0; group]);
            forward(&fft, &factors, 1, &f, &mut fh, &mut work, &0.0);
            forward(&fft, &factors, 1, &k, &mut kh, &mut work, &0.0);
            let mut product = vec![0.0; group];
            for block in fft.blocks() {
                let (d, offset) = (block.dimension(), block.coefficient_offset());
                for column in 0..d {
                    for r in 0..d {
                        for inner in 0..d {
                            product[offset + column * d + r] +=
                                fh[offset + inner * d + r] * kh[offset + column * d + inner];
                        }
                    }
                }
            }
            let mut convolution = vec![0.0; group];
            inverse(
                &fft,
                &factors,
                1,
                &product,
                &mut convolution,
                &mut work,
                &0.0,
            );
            let mut scratch = vec![0; degree];
            for g in 0..group {
                let mut direct = 0.0;
                for h in 0..group {
                    let mut inverse_h = vec![0; degree];
                    for (i, &x) in elements[h].iter().enumerate() {
                        inverse_h[x] = i;
                    }
                    direct += f[h] * k[relative(&inverse_h, &elements[g], &mut scratch)];
                }
                assert!(
                    (convolution[g] - direct).abs() <= 1e-12,
                    "degree {degree} g {g}"
                );
            }
        }
    }
}
