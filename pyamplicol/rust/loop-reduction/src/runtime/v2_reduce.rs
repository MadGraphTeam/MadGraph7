// SPDX-License-Identifier: 0BSD

//! NinjaRS adapter of the v2 loop engine (design §11.1–11.2, WP1.6).
//!
//! **Ingress.** A family numerator is the dense four-dimensional tensor
//! `N(q) = Σ_α c_α q^α` of a declared rank `R`, in NinjaRS's
//! [`tensor_layout`](ninjars::fast::tensor_layout) order (`binomial(R+4, 4)`
//! coefficients, no symmetry factors), lane-major beside the family's real
//! shifts, complex squared masses, scale and exact invariant matrix
//! `S[i,j] = (V_i - V_j)²`. The binary64 engine reads the coefficients
//! in place through an upstream [`TensorView`] (an owned
//! [`TensorNumerator`] only for the rare lane a frame lowers, see
//! [`FastEngine::reduce_converted`]), and hands NinjaRS one kinematic row
//! per run of consecutive lanes with bitwise identical kinematics
//! ([`FastGroupedInput`]); no expression is built per call.
//!
//! **Buckets.** Lanes are (family, point, sector, column) channels. Every lane
//! is reduced at its true rank: the highest degree with any coefficient that is
//! exactly non-zero (over-declared ranks cost accuracy; NinjaRS lowers a lane
//! itself only when declared at rank n+2, via `FastNumerator::lane_rank`, so
//! declaring the true rank is equivalent there). Lanes of all families with
//! equal (propagators, true rank) share one engine call.
//!
//! **Engines.** `fast` is NinjaRS's binary64 engine with oneloopmaster's
//! native masters behind a [`MasterCache`]. `generic` is NinjaRS's
//! precision-generic engine (f64, DoubleFloat, arbitrary precision), whose
//! numerator is one Symbolica template per (propagators, rank), built once
//! from the exponent arrays of the tensor layout with one parameter per
//! coefficient; its masters are evaluated uncached by `SymbolicaMasters`,
//! without an on-shell threshold.
//!
//! **Absolute thresholds of the fast engine (genericity audit 2, G2-M3).**
//! On the pinned NinjaRS (main b3a29c85) the fast path compares inputs with
//! absolute constants in the model's units: `OneLoopNativeMasters` sets
//! squared masses and invariants with `|re| + |im| < 1e-9` to zero and a
//! real invariant within `1e-9` of a real squared mass to that mass
//! ([`NATIVE_ONSHELL_THRESHOLD`]), and the engine itself skips the bubble of
//! two massless lines whose invariant is below `FastOptions::infrared_eps`
//! (`1e-9`) and builds its cut bases from momenta whose square is below it as
//! if they were light-like. A light mass (a keV mass in GeV, `m² = 1e-12`, or
//! the electron in TeV) or a tiny invariant thus changes the integral in
//! binary64 alone, by a unit-dependent amount. Every lane whose inputs reach
//! one of these thresholds ([`reaches_fast_threshold`]: a squared mass or an
//! off-diagonal invariant with `0 < |x| < 1e-9`, or an invariant within
//! `(0, 1e-9)` of a real squared mass of the lane; exact comparisons of the
//! given inputs, never relative to a scale) is reduced instead by the generic
//! binary64 engine, which has none; every other lane takes the fast engine
//! unchanged, so plans and points without such inputs keep its bits. The
//! check runs per frame, on the frame's own (rescaled) inputs.
//! [`V2Reducer::take_exact_lanes`] counts the routed lanes. The generic
//! engine builds and evaluates Symbolica expressions, so a routed lane is the
//! one binary64 reduction that touches Symbolica state: it takes pyAmpliCol's
//! library key on its thread (`pyamplicol::unlock`); every other binary64
//! lane touches none. Exactly zero
//! masses and invariants, and invariants exactly equal to a mass (the
//! executor's on-shell external invariants), never route. NinjaRS #9 (in the
//! pinned main) adds `OneLoopNativeMasters::with_onshell_threshold(None)`,
//! which would remove the masters' part (not adopted: the fast engine keeps
//! the default); the engine's `infrared_eps` part stays a routing rule.
//!
//! **Reduction-direction check.** [`ReductionFrame`] re-reduces the same
//! numerators in a dihedrally relabelled frame of the propagator cycle, by
//! default [`ReductionFrame::REVERSED`] (loop momentum reversed). Families
//! are given in loop-cycle order (oneloopmaster 09b2c74 misclassified some
//! soft boxes otherwise; 8ec256fc relabels D0 inside its numerical entry
//! points, the order is kept); a dihedral relabelling keeps that order, so every
//! master request of either frame keeps consecutive propagators adjacent.
//! Without `shift` the coefficients are reused exactly (odd-degree blocks
//! change sign under `q -> -q`), and box, triangle and tadpole masters are
//! cache hits; bubbles whose two masses swap order are evaluated anew.
//! With `rescale` every dimensionful input is scaled by the non-dyadic
//! [`RESCALING`](super::frames::RESCALING) factor `x` (shifts by `x`, squared masses, scale and
//! invariants by `x²`, degree-`d` coefficients by `x^-d`), so that every
//! master is evaluated anew at differently rounded arguments; the integral
//! scales exactly as `x^(4-2N)` (all Laurent orders, the scale moving with
//! it) and is scaled back. This also tests the masters, which no relabelling
//! of the same invariants (nor a rotation of the point) changes.
//!
//! **Finite-only mode.** [`Poles::None`] returns only the finite column; the
//! pole columns are absent, not zero, also in the check.
//! Nothing else is pole-only on this NinjaRS pin: the reduction coefficients
//! multiply every Laurent order of the masters, the fast engine contracts
//! all three orders internally (three multiply-adds per master), and
//! oneloopmaster returns `[finite, 1/ε, 1/ε²]` from one evaluation of each
//! master. Numerators are four-dimensional and ε-free here; pole-only ε
//! sectors, counterterm columns and the IR-pole check belong to their owners.
//!
//! **UV and IR poles (DESIGN.md §12.4).** [`Poles::Split`] appends each
//! lane's ultraviolet residue, `[finite, 1/ε, 1/ε², 1/ε_UV]`, computed exactly
//! from the lane's own inputs (NinjaRS's [`TensorUvResidues`], also in the check's frame);
//! the combined columns are those of [`Poles::All`] bit for bit, so the
//! finite part never depends on the selection. NinjaRS 41a4c00 also selects
//! UV or IR residues at the masters (`ReduceOptions::masters`, oneloopmaster's
//! `PoleSelection`): its generic engine retains the scaleless bubbles that
//! carry them, its fast engine refuses a selected provider, and so does this
//! adapter. The generic engine's selection is the oracle of the residue.

use super::frames::FrameMap;
pub use super::frames::{ReductionFrame, shift_coefficients};
use super::master_cache::{MasterCache, MasterStatistics, SharedMasters};
use super::reduction::{ReductionBatch, Reductions};
use super::*;
use crate::FourMomentum;
use crate::lane_slices::{self, EnginePool};
use ninjars::fast::TensorUvResidues;
use ninjars::fast::tensor_layout::{block_offset, monomials, ncoeff};
use ninjars::fast::{
    C64, FastAmplitude, FastGroupedInput, FastOptions, FastRefinementSource, FastResult,
    FastStatus, RMom, TensorNumerator, TensorScratch, TensorView,
};
use ninjars_symbolica::OneLoopNativeMasters;
pub use ninjars_symbolica::PoleSelection;
pub use rusticol_core::loop_execution::v2::Poles;
use rusticol_core::loop_execution::v2::{RescueCarrier, TrackedPrecision, TrackedSums};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use symbolica::{domains::float::Real, evaluate::EvaluationDomain};

/// `OneLoopNativeMasters`' absolute on-shell threshold on the pinned NinjaRS
/// 41a4c00 (original Ninja's `INFRARED_EPS`, the crate-private
/// `oneloop_native::ONSHELL_THRESHOLD`; a test pins the provider's behaviour
/// at it).
pub const NATIVE_ONSHELL_THRESHOLD: f64 = 1e-9;

/// The fast engine's routing threshold, in the model's units: the larger of
/// [`NATIVE_ONSHELL_THRESHOLD`] and `FastOptions::infrared_eps` (module
/// docs). The one value [`V2Reducer`]'s binary64 engine routes by, and the
/// one the generation record of light masses compares with
/// (`GeneratedProcess.binary64_exact_engine`).
pub fn fast_engine_threshold() -> f64 {
    NATIVE_ONSHELL_THRESHOLD.max(FastOptions::default().infrared_eps)
}

/// The fast engine's options: NinjaRS's defaults (original Ninja's), or in
/// the UNCHECKED mode (m-lit lit-unchecked, `reduction_policy::
/// DEFAULT_UNCHECKED` off; DECISIONS 2026-11-08 22:34 (1)) zero stability
/// thresholds, `FastOptions { stability_threshold: 0, relative_tolerance: 0
/// }`: Ninja's stability test `relative(x, s)` becomes `x >= 0 && x > 0`, so
/// a lane fails only where a tested quantity is exactly zero or NaN (a
/// Euclidean-plane cut basis, `FastStatus::Unstable`), by the box
/// mu-expansion's conditioning screen (kept), or as `NonFinite` /
/// `MasterFailed`; an `Unstable` lane's status text names the test and its
/// numbers (`super::lane_status`). `infrared_eps` keeps its meaning (a routing rule:
/// [`fast_engine_threshold`] reads the default).
pub fn fast_options(unchecked: bool) -> FastOptions {
    let defaults = FastOptions::default();
    if unchecked {
        // Reduction checks off: no cancellation trigger and no rescue
        // (`FastOptions::cancellation_rescue`), every value the binary64
        // reduction's bit for bit.
        FastOptions {
            stability_threshold: 0.0,
            relative_tolerance: 0.0,
            cancellation_rescue: false,
            ..defaults
        }
    } else {
        // Reduction checks on: the cancellation rescue on explicitly (NinjaRS
        // defaults it off for callers without a test of their own), at
        // NinjaRS's default target unless the caller sets one
        // ([`fast_options_at`]).
        FastOptions {
            cancellation_rescue: true,
            ..defaults
        }
    }
}

/// Whether pyAmpliCol's best-effort pass keeps NinjaRS's cancellation
/// rescue on ([`fast_options_best_effort`]). On: the best-effort pass is the
/// unchecked reduction (zero stability thresholds) with the rescue, so a
/// lane the checked rescue refused is served from its result slot
/// (`FastEngine::reduce_lanes`: NinjaRS keeps the better of the binary64
/// and the re-reduced values there), and the lanes the rescue meets the
/// target on with their re-reduced values; the generic engines' ladder does
/// the same with a refused lane's best value (`GenericEngine::set_best_effort`).
/// Off: the plain unchecked reduction (binary64 values).
pub const RESCUE_IN_BEST_EFFORT: bool = true;

/// The fast engine's options in pyAmpliCol's BEST-EFFORT pass
/// ([`V2Reducer::set_best_effort_pass`]): the unchecked mode's zero
/// stability thresholds (`fast_options(true)`), with the cancellation rescue
/// at `lane_target` when [`RESCUE_IN_BEST_EFFORT`] is on.
pub fn fast_options_best_effort(lane_target: f64) -> FastOptions {
    FastOptions {
        cancellation_rescue: RESCUE_IN_BEST_EFFORT,
        rescue_target: RESCUE_IN_BEST_EFFORT.then_some(lane_target),
        ..fast_options(true)
    }
}

/// [`fast_options`] with the cancellation rescue's per-lane target
/// `lane_target` (`FastOptions::rescue_target`;
/// `reduction_policy::rescue_lane_target` of the call's target). Unchecked: no rescue, the target unused.
pub fn fast_options_at(unchecked: bool, lane_target: f64) -> FastOptions {
    FastOptions {
        rescue_target: (!unchecked).then_some(lane_target),
        ..fast_options(unchecked)
    }
}

/// Whether one lane's binary64 inputs reach an absolute threshold of the fast
/// engine below `threshold` (module docs): a squared mass or an off-diagonal
/// invariant `x` with `0 < |re x| + |im x| < threshold`, or an off-diagonal
/// invariant `s` and a real squared mass `m²` of the lane with
/// `0 < |s - m²| < threshold`. `masses` holds the lane's `n` squared masses
/// and `s_matrix` its `n²` invariants. A superset of the rows the masters
/// move (a master row compares an invariant with its own masses only).
pub fn reaches_fast_threshold(
    n: usize,
    masses: &[Complex<f64>],
    s_matrix: &[Complex<f64>],
    threshold: f64,
) -> bool {
    squared_mass_reaches_fast_threshold(masses, threshold)
        || invariant_reaches_fast_threshold(n, masses, s_matrix, threshold)
}

/// The squared masses' clause of [`reaches_fast_threshold`]: a squared mass
/// `x` with `0 < |re x| + |im x| < threshold`.
pub(super) fn squared_mass_reaches_fast_threshold(masses: &[Complex<f64>], threshold: f64) -> bool {
    masses.iter().any(|m| {
        let size = m.re.abs() + m.im.abs();
        size > 0. && size < threshold
    })
}

/// The invariants' clause of [`reaches_fast_threshold`]: an off-diagonal
/// invariant `s` with `0 < |re s| + |im s| < threshold`, or within
/// `(0, threshold)` of a real squared mass of the lane.
fn invariant_reaches_fast_threshold(
    n: usize,
    masses: &[Complex<f64>],
    s_matrix: &[Complex<f64>],
    threshold: f64,
) -> bool {
    let inside = |size: f64| size > 0. && size < threshold;
    (0..n).any(|i| {
        (0..n).filter(|&j| j != i).any(|j| {
            let s = &s_matrix[i * n + j];
            inside(s.re.abs() + s.im.abs())
                || masses
                    .iter()
                    .any(|m| m.im == 0. && inside((s.re - m.re).abs()))
        })
    })
}

/// The tracked-precision test at `working` bits
/// (`rusticol_core::loop_execution::v2::TrackedPrecision`): NinjaRS's rule
/// for its master integrals ([`ninjars_symbolica::required_tracked_bits`]:
/// `max(53, working / 4)`, at most `working / 2`), so that a point keeps at
/// least the precision its masters must keep.
pub fn tracked_rule(working: u32) -> TrackedPrecision {
    TrackedPrecision {
        working,
        required: ninjars_symbolica::required_tracked_bits(working),
    }
}

/// The tracked-precision test of the lanes `lanes` (each its Laurent
/// coefficients) at `working` bits ([`tracked_rule`]): their point's
/// failure, or None.
pub fn tracked_refusal<'a>(
    lanes: impl IntoIterator<Item = &'a [Complex<Float>]>,
    working: u32,
) -> Option<String> {
    let mut sums = TrackedSums::default();
    for lane in lanes {
        sums.add(lane, working);
    }
    sums.refusal(tracked_rule(working))
}

/// Options of one [`V2Reducer::reduce`] call.
#[derive(Clone, Copy, Debug)]
pub struct ReduceOptions {
    /// The Laurent columns of every lane: finite only, combined, or combined
    /// plus the ultraviolet residue.
    pub poles: Poles,
    /// Also reduce every lane in this frame, for a stability estimate.
    pub check: Option<ReductionFrame>,
    /// Pole residues the masters keep (oneloopmaster's selection, applied
    /// before the reduction coefficients contract them). Only the generic
    /// engine accepts a selection other than `BOTH`.
    pub masters: PoleSelection,
}

impl Default for ReduceOptions {
    fn default() -> Self {
        Self {
            poles: Poles::All,
            check: None,
            masters: PoleSelection::BOTH,
        }
    }
}

/// One family's lanes as typed batches with equal row identities.
///
/// `shifts` has `4n` columns (`V_i` component-major per propagator),
/// `masses_squared` `n`, `scales_squared` one, `s_matrix` `n²` (row-major)
/// and `coefficients` `binomial(R+4, 4)` for the declared rank `R`.
pub struct FamilyGroup<'a> {
    pub propagators: usize,
    pub shifts: &'a Batch,
    pub masses_squared: &'a Batch,
    pub scales_squared: &'a Batch,
    pub s_matrix: &'a Batch,
    pub coefficients: &'a Batch,
}

/// The rescue-precision kinematics of a [`V2Reducer::reduce_refined`]
/// call's lanes, on demand (pyAmpliCol's
/// `rusticol_core::loop_execution::v2::RefinementSource`; NinjaRS's
/// `FastRefinementSource`): the low parts of lane `row` of group `group`
/// written into `shifts` (`n`), `s_matrix` (`n²`) and `masses_squared`
/// (`n`), zeroed on entry; `false`: none for this lane (NinjaRS's own
/// repair serves it). Asked by the fast engine's cancellation rescue for the
/// lanes it flags only (direct frame). Shared by the workers of a parallel
/// reduction (`crate::lane_slices`), hence `Sync`.
///
/// With several workers its requests can be concurrent (lanes of different
/// slices at once), speculative (asked by a slice whose result a failing call
/// discards) and repeated (a failing call makes its first failing step again
/// serially). The outcome equals the serial reduction's only when a lane's
/// answer, or its panic, is the same whenever it is asked; a caller that
/// needs its effects in the serial order can reduce on one worker.
pub trait GroupRefinementSource: Sync {
    fn lane(
        &self,
        group: usize,
        row: usize,
        shifts: &mut [RMom],
        s_matrix: &mut [f64],
        masses_squared: &mut [C64],
    ) -> bool;
}

/// Raw Laurent integrals `[finite, 1/ε, 1/ε²]` (finite only without poles),
/// one batch per input group, in the input row order.
pub struct V2Output {
    pub direct: Vec<ReductionBatch>,
    pub check: Option<Vec<ReductionBatch>>,
    /// The direct frame's lanes `(group, row)` the engine re-reduced in a
    /// higher carrier within its own reduction (the fast engine's
    /// cancellation rescue), with that carrier and the re-reduction's
    /// relative error estimate.
    pub rescued: Vec<(usize, usize, RescueCarrier, f64)>,
    /// The lanes `(group, row)` served without accuracy evidence, in either
    /// frame, with the reason ([`UNCERTIFIED_BELOW_RESOLUTION`],
    /// [`UNCERTIFIED_OUTSIDE_DOMAIN`]).
    pub uncertified: Vec<(usize, usize, &'static str)>,
    /// Of the lanes of [`Self::uncertified`], those whose served value comes
    /// with an absolute error bound per Laurent coefficient `[finite, 1/eps,
    /// 1/eps^2]` (the largest over the frames that served the lane
    /// uncertified): the fast engine's double-double re-reduction's own
    /// absolute estimate of a lane consistent with zero, and the generic
    /// engine's bound of a lane below the resolution of its own terms at
    /// the ladder's highest rung (`below_resolution_bound`), where credible
    /// (finite, normal and positive). An uncertified lane absent here has
    /// no bound a check may use: one outside NinjaRS's rescue domain keeps
    /// its binary64 value, a generic ladder lane whose rung resolution is
    /// not credible (formed in f64, an overflowing term modulus reads zero)
    /// gives none, nor does a lane served from its best value after a
    /// refusal. A check that reads such a lane's value tests its residue
    /// together with these bounds, and is inconclusive where one is missing.
    pub uncertified_bounds: Vec<(usize, usize, [f64; 3])>,
}

/// Declared rank whose dense tensor has `columns` coefficients.
pub fn tensor_rank(columns: usize) -> ExecutionResult<usize> {
    (0..)
        .take_while(|&rank| ncoeff(rank) <= columns)
        .find(|&rank| ncoeff(rank) == columns)
        .ok_or_else(|| error("coefficient columns are not binomial(rank + 4, 4)"))
}

/// Highest degree with an exactly non-zero coefficient (0 for a zero tensor).
pub fn true_rank<T: Carrier>(coefficients: &[Complex<T>], rank: usize) -> usize {
    (1..=rank)
        .rev()
        .find(|&degree| {
            coefficients[block_offset(degree)..ncoeff(degree)]
                .iter()
                .any(|c| !c.re.is_zero() || !c.im.is_zero())
        })
        .unwrap_or(0)
}

/// Typed lane-major view of one [`FamilyGroup`].
struct Lanes<'a, T> {
    n: usize,
    rank: usize,
    ids: &'a [u64],
    shifts: &'a [Complex<T>],
    masses: &'a [Complex<T>],
    scales: &'a [Complex<T>],
    s_matrix: &'a [Complex<T>],
    coefficients: &'a [Complex<T>],
}

/// Inputs of one engine call, lane-major in the bucket's lane order.
struct BucketInput<T> {
    n: usize,
    rank: usize,
    ids: Vec<u64>,
    shifts: Vec<Complex<T>>,
    masses: Vec<Complex<T>>,
    scales: Vec<Complex<T>>,
    s_matrix: Vec<Complex<T>>,
    coefficients: Vec<Complex<T>>,
    /// Each lane's `(group, row)` in the reduce call (empty in tests that
    /// build an input by hand): what a [`GroupRefinementSource`] is asked
    /// by.
    origins: Vec<(usize, usize)>,
}

impl<T: Carrier> BucketInput<T> {
    fn gather(
        groups: &[Lanes<'_, T>],
        n: usize,
        rank: usize,
        members: &[(usize, usize)],
        frame: Option<ReductionFrame>,
        prototype: &T,
    ) -> Self {
        let width = ncoeff(rank);
        let lanes = members.len();
        let mut input = Self {
            n,
            rank,
            ids: Vec::with_capacity(lanes),
            shifts: Vec::with_capacity(lanes * 4 * n),
            masses: Vec::with_capacity(lanes * n),
            scales: Vec::with_capacity(lanes),
            s_matrix: Vec::with_capacity(lanes * n * n),
            coefficients: Vec::with_capacity(lanes * width),
            origins: Vec::with_capacity(lanes),
        };
        let map = FrameMap::new(frame, n, prototype);
        for &(group, row) in members {
            let lanes = &groups[group];
            let origin = map.shifts(
                &lanes.shifts[row * 4 * n..(row + 1) * 4 * n],
                &mut input.shifts,
            );
            map.masses(&lanes.masses[row * n..(row + 1) * n], &mut input.masses);
            input.scales.push(map.squared(&lanes.scales[row]));
            map.s_matrix(
                &lanes.s_matrix[row * n * n..(row + 1) * n * n],
                &mut input.s_matrix,
            );
            let declared = ncoeff(lanes.rank);
            let source = &lanes.coefficients[row * declared..row * declared + width];
            map.coefficients(source, rank, &origin, &mut input.coefficients);
            input.ids.push(lanes.ids[row]);
            input.origins.push((group, row));
        }
        input
    }
}

impl<T: Carrier> BucketInput<T> {
    /// The lanes `keep` selects, in order.
    fn select(&self, keep: &[bool]) -> Self {
        let (n, width) = (self.n, ncoeff(self.rank));
        let lanes = keep.iter().filter(|&&k| k).count();
        let mut input = Self {
            n,
            rank: self.rank,
            ids: Vec::with_capacity(lanes),
            shifts: Vec::with_capacity(lanes * 4 * n),
            masses: Vec::with_capacity(lanes * n),
            scales: Vec::with_capacity(lanes),
            s_matrix: Vec::with_capacity(lanes * n * n),
            coefficients: Vec::with_capacity(lanes * width),
            origins: Vec::with_capacity(if self.origins.is_empty() { 0 } else { lanes }),
        };
        for lane in (0..self.ids.len()).filter(|&lane| keep[lane]) {
            if !self.origins.is_empty() {
                input.origins.push(self.origins[lane]);
            }
            input.ids.push(self.ids[lane]);
            input
                .shifts
                .extend_from_slice(&self.shifts[lane * 4 * n..(lane + 1) * 4 * n]);
            input
                .masses
                .extend_from_slice(&self.masses[lane * n..(lane + 1) * n]);
            input.scales.push(self.scales[lane].clone());
            input
                .s_matrix
                .extend_from_slice(&self.s_matrix[lane * n * n..(lane + 1) * n * n]);
            input
                .coefficients
                .extend_from_slice(&self.coefficients[lane * width..(lane + 1) * width]);
        }
        input
    }
}

/// Lanes `(group, row)` per (propagators, true rank), in a fixed order.
type Buckets = BTreeMap<(usize, usize), Vec<(usize, usize)>>;

/// Status and raw Laurent coefficients of one lane (and its UV residue in
/// [`Poles::Split`]).
struct Outcome<T> {
    status: String,
    value: Option<[Complex<T>; 3]>,
    uv: Option<Complex<T>>,
    /// The carrier the engine re-reduced the lane in within its own
    /// reduction (the fast engine's cancellation rescue), with the
    /// re-reduction's own relative error estimate, if it did.
    rescued: Option<(RescueCarrier, f64)>,
    /// Why the lane's value, though served, is no accuracy evidence
    /// ([`UNCERTIFIED_BELOW_RESOLUTION`], [`UNCERTIFIED_OUTSIDE_DOMAIN`]):
    /// its point's accuracy is not established.
    uncertified: Option<&'static str>,
    /// With `uncertified`, the absolute error bound of the served value per
    /// Laurent coefficient, where the engine states one
    /// ([`V2Output::uncertified_bounds`]).
    bound: Option<[f64; 3]>,
}

/// The reason of a lane the generic engine serves below the resolution of
/// its own terms (NinjaRS's `BelowResolution`): its value is returned, its
/// relative accuracy is not certified (a symmetry zero and a lane whose
/// terms cancel beyond every rung look alike).
pub const UNCERTIFIED_BELOW_RESOLUTION: &str =
    "a reduction lane vanishes within the resolution of its own terms (no symmetry proof)";
/// The reason of a lane NinjaRS's rescue measured above its target but
/// could not take without refined kinematics (an on-shell massive leg), its
/// binary64 value kept for a caller that supplies none.
pub const UNCERTIFIED_OUTSIDE_DOMAIN: &str =
    "a reduction lane is outside NinjaRS's rescue domain without refined kinematics";
/// The reasons of a lane refused by NinjaRS's rescue and by every carrier of
/// pyAmpliCol's lane rescue whose best value at the highest precision tried
/// is consistent with zero within its own absolute bound
/// ([`V2Reducer::set_vanishing`]): returned, its accuracy not established.
pub const UNCERTIFIED_VANISHING_DD: &str = "a reduction lane vanishes within the resolution of \
     its own terms at double-double; no symmetry proof";
pub const UNCERTIFIED_VANISHING_ARBITRARY: &str = "a reduction lane vanishes within the \
     resolution of its own terms at arbitrary precision; no symmetry proof";

/// An engine of [`reduce_groups`]: one per worker in a parallel reduction
/// ([`reduce_sliced`]), the reducer's own and copies of it ([`Self::fork`]).
trait BucketEngine<T>: Send + Sized {
    /// What a copy of the engine takes from it: every setting that can
    /// change a lane's outcome, no cache.
    type Settings: Sync;
    fn settings(&self) -> Self::Settings;
    /// A new engine with `settings` (made on a worker on first use).
    fn fork(settings: &Self::Settings) -> ExecutionResult<Self>;
    /// An engine made earlier brought to `settings` (at every parallel call).
    fn follow(&mut self, settings: &Self::Settings);
    /// The engine's copies, kept between calls ([`reduce_sliced`]).
    fn pool(&mut self) -> &mut EnginePool<Self>;
    /// The most lanes of one slice of a parallel reduction (the engine's
    /// own call size).
    fn slice_cap(&self) -> usize;
    /// The engine's built object of one bucket (propagators, rank) that a
    /// copy of the engine must not build again: a parallel reduction lends
    /// it to one worker at a time ([`reduce_lent`]). `()` for an engine
    /// whose copies hold working state only.
    type Template: Send;
    /// Whether a parallel reduction lends this engine's templates (one task
    /// per bucket, on the bucket's one template) instead of slicing its
    /// buckets over copies that would each build their own.
    fn lends(&self) -> bool;
    /// The template of bucket (`n`, `rank`), taken out of the engine (None:
    /// not built yet).
    fn take_template(&mut self, n: usize, rank: usize) -> Option<Self::Template>;
    /// Put the template of bucket (`n`, `rank`) (back) into the engine.
    fn put_template(&mut self, n: usize, rank: usize, template: Self::Template);
    /// Before a parallel region: share what the copies must not duplicate
    /// (the fast engine's exact engine); undone by [`Self::end_parallel`].
    fn begin_parallel(&mut self) {}
    fn end_parallel(&mut self) {}
    /// Fold a worker copy's counters into this engine (after every
    /// parallel call, [`retire_copies`]).
    fn absorb(&mut self, copy: &mut Self) {
        let _ = copy;
    }
    /// After a parallel call ([`retire_copies`]): drop the working state a
    /// copy grew during the call that it should not carry to the next one.
    /// What is cheap to keep and costly to build (the master provider, and
    /// for the fast engine its workspaces and local master rows while they
    /// stay below [`WORKER_RETAINED_BYTES`]) stays for the next call.
    fn release(&mut self) {}
    /// Drop every piece of working state a copy holds (a failed call, or
    /// memory asked back, [`V2Reducer::release_workspaces`]); the master
    /// provider stays.
    fn release_all(&mut self) {
        self.release();
    }
    /// `source`: the lanes' rescue-precision kinematics on demand (the
    /// fast engine's cancellation rescue; others ignore it).
    fn reduce(
        &mut self,
        input: &BucketInput<T>,
        source: Option<&dyn GroupRefinementSource>,
    ) -> ExecutionResult<Vec<Outcome<T>>>;
    /// The carrier's working precision in binary digits (the UV residue
    /// lifts its inputs to it).
    fn precision(&self) -> u32;
    /// A value of the carrier at its working precision (a rescaled frame's
    /// factor and undo, `FrameMap::new`).
    fn prototype(&self) -> T;
}

/// Reduce every lane of `groups` (optionally in `frame`); outcomes per group
/// in row order.
fn reduce_groups<T: Carrier, E: BucketEngine<T>>(
    engine: &mut E,
    groups: &[Lanes<'_, T>],
    buckets: &Buckets,
    frame: Option<ReductionFrame>,
    poles: Poles,
    source: Option<&dyn GroupRefinementSource>,
) -> ExecutionResult<Vec<Vec<Option<Outcome<T>>>>> {
    let mut outcomes: Vec<Vec<Option<Outcome<T>>>> = groups
        .iter()
        .map(|g| (0..g.ids.len()).map(|_| None).collect())
        .collect();
    for (&(n, rank), members) in buckets {
        let reduced = reduce_members(engine, groups, n, rank, members, frame, poles, source)?;
        for (&(group, row), outcome) in members.iter().zip(reduced) {
            outcomes[group][row] = Some(outcome);
        }
    }
    Ok(outcomes)
}

/// Reduce lanes `members` of bucket (`n`, `rank`) of `groups` in one engine
/// call (optionally in `frame`): their outcomes in `members` order, with
/// their UV residues and the rescaled frame undone.
#[allow(clippy::too_many_arguments)]
fn reduce_members<T: Carrier, E: BucketEngine<T>>(
    engine: &mut E,
    groups: &[Lanes<'_, T>],
    n: usize,
    rank: usize,
    members: &[(usize, usize)],
    frame: Option<ReductionFrame>,
    poles: Poles,
    source: Option<&dyn GroupRefinementSource>,
) -> ExecutionResult<Vec<Outcome<T>>> {
    let precision = engine.precision();
    let prototype = engine.prototype();
    let input = BucketInput::gather(groups, n, rank, members, frame, &prototype);
    // A rescaled frame's integrals are x^(4-2N) times the family's.
    let undo = FrameMap::new(frame, n, &prototype).undo();
    let width = ncoeff(rank);
    let residues = (poles == Poles::Split).then(|| TensorUvResidues::new(n, rank));
    let mut outcomes = engine.reduce(&input, source)?;
    for (lane, outcome) in outcomes.iter_mut().enumerate() {
        if let (Some(residues), true) = (&residues, outcome.value.is_some()) {
            outcome.uv = Some(residues.residue_at(
                &input.shifts[lane * 4 * n..(lane + 1) * 4 * n],
                &input.masses[lane * n..(lane + 1) * n],
                &input.coefficients[lane * width..(lane + 1) * width],
                precision,
            ));
        }
        if let Some(factor) = &undo {
            if let Some(value) = &mut outcome.value {
                for v in value.iter_mut() {
                    *v = v.clone() * factor;
                }
            }
            if let Some(uv) = &mut outcome.uv {
                *uv = uv.clone() * factor;
            }
        }
    }
    Ok(outcomes)
}

/// The outcomes of one frame: per group, per row.
type FrameOutcomes<T> = Vec<Vec<Option<Outcome<T>>>>;

/// One slice of a parallel reduction ([`reduce_sliced`]): lanes `members`
/// of bucket (`n`, `rank`) in frame `frame` (0 direct, 1 the check's), part
/// of the serial reduction's engine call number `unit` (frame by frame,
/// bucket by bucket).
struct Slice {
    frame: usize,
    unit: usize,
    n: usize,
    rank: usize,
    members: Vec<(usize, usize)>,
}

/// How an engine call of a parallel reduction failed: its error, or the
/// payload of its panic, caught on its worker and carried to the calling
/// thread, which returns the one the serial reduction would have met
/// ([`reduce_sliced`], [`reduce_lent`]).
enum Failure {
    Error(ExecutionError),
    Panic(Box<dyn std::any::Any + Send>),
}

impl Failure {
    /// `call` run with its panic caught.
    fn catch<R>(call: impl FnOnce() -> ExecutionResult<R>) -> Result<R, Failure> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => Err(Failure::Error(error)),
            Err(panic) => Err(Failure::Panic(panic)),
        }
    }

    /// The error returned, or the panic resumed.
    fn raise<R>(self) -> ExecutionResult<R> {
        match self {
            Failure::Error(error) => Err(error),
            Failure::Panic(panic) => std::panic::resume_unwind(panic),
        }
    }
}

/// `members` stably ordered by their point, with each one's point: a
/// stable comparison sort, O(n log n) in the lanes (fewer comparisons on the
/// sorted runs the executor's point-major groups form). A point is any
/// label: nothing is sized or scanned by its value.
fn by_point(members: &[(usize, usize)], points: &[&[usize]]) -> (Vec<(usize, usize)>, Vec<usize>) {
    let point = |&(group, row): &(usize, usize)| points[group][row];
    let mut ordered = members.to_vec();
    ordered.sort_by_key(point);
    let affinity = ordered.iter().map(point).collect();
    (ordered, affinity)
}

/// Every lane of `groups` in every frame of `frames` (the direct frame
/// first), in slices reduced in parallel on `workers` engines
/// (`crate::lane_slices`): the outcomes per frame as [`reduce_groups`]'s, bit
/// for bit (a lane's outcome does not depend on the other lanes of its call,
/// [`FAST_CHUNK_LANES`]). Each bucket's lanes are cut in the order of their
/// points (`points[group][row]`, stable; bucket order without), so that a
/// slice holds whole points where it can and the masters a point's
/// families share are requested by few slices. The slices are numbered
/// frame by frame and bucket by bucket as [`reduce_groups`] reduces them and
/// scheduled largest bucket first.
///
/// A failing call fails as the serial reduction does. The serial reduction
/// makes one engine call per frame and bucket, in that order, and stops at
/// the first that fails (an error or a panic); within one engine call the
/// fast engine validates a chunk's input before it evaluates it (masters,
/// cancellation rescue and its refinement callback), and reduces a bucket's
/// fast lanes before its routed ones. So here the first engine call in that
/// order with a failing slice decides (every slice of it and of the calls
/// before it has run; slices of later calls are skipped once it fails), and
/// that one engine call is made again serially on the reducer's engine: its
/// error or panic is the call's, whichever slice failed first here and
/// however the slices cut it; the failures of later engine calls never
/// surface. Only a failure that does not repeat (a callback that fails
/// once) can leave that serial engine call successful: the first failure
/// of its slices, in slice order, is then the call's.
#[allow(clippy::too_many_arguments)]
fn reduce_sliced<T: Carrier + Send + Sync, E: BucketEngine<T>>(
    engine: &mut E,
    groups: &[Lanes<'_, T>],
    buckets: &Buckets,
    frames: &[Option<ReductionFrame>],
    poles: Poles,
    source: Option<&dyn GroupRefinementSource>,
    points: Option<&[&[usize]]>,
    workers: usize,
) -> ExecutionResult<Vec<FrameOutcomes<T>>> {
    if engine.lends() {
        return reduce_lent(engine, groups, buckets, frames, poles, source);
    }
    let lanes: usize = buckets.values().map(Vec::len).sum::<usize>() * frames.len();
    let size = lane_slices::slice_size(lanes, workers, engine.slice_cap());
    let mut slices = Vec::new();
    let mut units = Vec::new();
    for frame in 0..frames.len() {
        for (&(n, rank), members) in buckets {
            let (ordered, affinity) = match points {
                Some(points) => by_point(members, points),
                None => (members.clone(), vec![0; members.len()]),
            };
            for range in lane_slices::cut(&affinity, size) {
                slices.push(Slice {
                    frame,
                    unit: units.len(),
                    n,
                    rank,
                    members: ordered[range].to_vec(),
                });
            }
            units.push((frame, n, rank));
        }
    }
    // Largest bucket (propagators, rank) first, then the larger slice.
    let mut schedule: Vec<usize> = (0..slices.len()).collect();
    schedule.sort_by_key(|&k| {
        let slice = &slices[k];
        std::cmp::Reverse((slice.n, slice.rank, slice.members.len()))
    });
    engine.begin_parallel();
    let settings = engine.settings();
    let mut pool = std::mem::take(engine.pool());
    // The first engine call (unit) with a failing slice so far: slices of
    // later ones are skipped (`None`), the others still run.
    let failed = std::sync::atomic::AtomicUsize::new(usize::MAX);
    let reduced = pool.run_ordered(
        engine,
        &slices,
        Some(&schedule),
        || E::fork(&settings),
        |copy| copy.follow(&settings),
        |engine, slice| {
            if slice.unit > failed.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(None);
            }
            let reduced = Failure::catch(|| {
                reduce_members(
                    engine,
                    groups,
                    slice.n,
                    slice.rank,
                    &slice.members,
                    frames[slice.frame],
                    poles,
                    if slice.frame == 0 { source } else { None },
                )
            });
            if reduced.is_err() {
                failed.fetch_min(slice.unit, std::sync::atomic::Ordering::Relaxed);
            }
            Ok::<_, ExecutionError>(Some(reduced))
        },
    );
    retire_copies(engine, pool);
    drop(settings);
    engine.end_parallel();
    let Ok(reduced) = reduced else {
        // A worker's engine could not be made: the serial reduction.
        return serial_frames(engine, groups, buckets, frames, poles, source);
    };
    let failed = failed.into_inner();
    if failed != usize::MAX {
        let first = slices
            .iter()
            .zip(reduced)
            .filter(|(slice, _)| slice.unit == failed)
            .find_map(|(_, reduced)| reduced.and_then(Result::err))
            .expect("a failing slice of the failed engine call");
        let (frame, n, rank) = units[failed];
        let serial = Failure::catch(|| {
            reduce_members(
                engine,
                groups,
                n,
                rank,
                &buckets[&(n, rank)],
                frames[frame],
                poles,
                if frame == 0 { source } else { None },
            )
        });
        return match serial {
            Err(failure) => failure.raise(),
            Ok(_) => first.raise(),
        };
    }
    let mut outcomes = empty_outcomes(groups, frames.len());
    for (slice, reduced) in slices.iter().zip(reduced) {
        let reduced = match reduced {
            Some(Ok(reduced)) => reduced,
            _ => unreachable!("every slice of a successful call is reduced"),
        };
        for (&(group, row), outcome) in slice.members.iter().zip(reduced) {
            outcomes[slice.frame][group][row] = Some(outcome);
        }
    }
    Ok(outcomes)
}

/// After a parallel call: fold the worker copies' counters into the
/// reducer's engine and release their working state, then keep them for the
/// next call (invariant 5: between calls a copy holds no template; a fast
/// engine's copy keeps its master provider, a few kB of evaluator constants
/// that are costly to rebuild, and its per-lane workspaces and local master
/// rows while their estimated size stays below [`WORKER_RETAINED_BYTES`]:
/// the bucket chunks of one chunk of points reuse them instead of growing
/// them again, and its master rows, keyed by their exact arguments, are
/// cleared with the reducer's at the next chunk of points,
/// [`V2Reducer::clear_masters`]; a failed call or
/// [`V2Reducer::release_workspaces`] drops all of it).
fn retire_copies<T, E: BucketEngine<T>>(engine: &mut E, mut pool: EnginePool<E>) {
    for copy in pool.engines_mut() {
        engine.absorb(copy);
        copy.release();
    }
    *engine.pool() = pool;
}

/// The serial reduction of a call's frames, in order (the direct frame,
/// then the check's): it stops at the first failure.
fn serial_frames<T: Carrier, E: BucketEngine<T>>(
    engine: &mut E,
    groups: &[Lanes<'_, T>],
    buckets: &Buckets,
    frames: &[Option<ReductionFrame>],
    poles: Poles,
    source: Option<&dyn GroupRefinementSource>,
) -> ExecutionResult<Vec<FrameOutcomes<T>>> {
    frames
        .iter()
        .enumerate()
        .map(|(f, &frame)| {
            let source = if f == 0 { source } else { None };
            reduce_groups(engine, groups, buckets, frame, poles, source)
        })
        .collect()
}

/// Empty outcome tables of `frames` frames.
fn empty_outcomes<T>(groups: &[Lanes<'_, T>], frames: usize) -> Vec<FrameOutcomes<T>> {
    (0..frames)
        .map(|_| {
            groups
                .iter()
                .map(|g| (0..g.ids.len()).map(|_| None).collect())
                .collect()
        })
        .collect()
}

/// [`reduce_sliced`] for an engine that lends its templates
/// ([`BucketEngine::lends`]: the generic engines, whose Symbolica template
/// reductions per (n, rank) evaluate through `&mut` and cannot be shared
/// between threads): one task per bucket, every frame's lanes of the bucket
/// in one engine call each (as [`reduce_groups`] makes them), on the one
/// template of the bucket, taken out of the reducer's engine for the call
/// and put back after it. So the copies of the engine build no template:
/// memory does not grow with the threads, and the buckets run in parallel
/// (largest first); a bucket's lanes run on one thread. Each engine call is
/// the serial reduction's (same lanes, same order), so a failing call fails
/// as the serial one: a task stops at its bucket's first failing frame (an
/// error or a caught panic), and the failure returned (or panic resumed) is
/// the first in the serial order, frame by frame, bucket by bucket; every
/// engine call before it in that order has run.
fn reduce_lent<T: Carrier + Send + Sync, E: BucketEngine<T>>(
    engine: &mut E,
    groups: &[Lanes<'_, T>],
    buckets: &Buckets,
    frames: &[Option<ReductionFrame>],
    poles: Poles,
    source: Option<&dyn GroupRefinementSource>,
) -> ExecutionResult<Vec<FrameOutcomes<T>>> {
    let keys: Vec<(usize, usize)> = buckets.keys().copied().collect();
    let lent: Vec<std::sync::Mutex<Option<E::Template>>> = keys
        .iter()
        .map(|&(n, rank)| std::sync::Mutex::new(engine.take_template(n, rank)))
        .collect();
    let tasks: Vec<usize> = (0..keys.len()).collect();
    let mut schedule = tasks.clone();
    schedule.sort_by_key(|&k| std::cmp::Reverse((keys[k].0, keys[k].1, buckets[&keys[k]].len())));
    let settings = engine.settings();
    let mut pool = std::mem::take(engine.pool());
    // A panic outside the engine calls is resumed once the templates are
    // back (`GenericEngine::discard_call` then sees them as after the serial
    // reduction's panic).
    let reduced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.run_ordered(
            engine,
            &tasks,
            Some(&schedule),
            || E::fork(&settings),
            |copy| copy.follow(&settings),
            |worker, &k| {
                let (n, rank) = keys[k];
                let mut slot = lent[k].lock().expect("a lent template");
                if let Some(template) = slot.take() {
                    worker.put_template(n, rank, template);
                }
                let mut parts = Vec::with_capacity(frames.len());
                for (f, &frame) in frames.iter().enumerate() {
                    let source = if f == 0 { source } else { None };
                    let part = Failure::catch(|| {
                        reduce_members(
                            worker,
                            groups,
                            n,
                            rank,
                            &buckets[&keys[k]],
                            frame,
                            poles,
                            source,
                        )
                    });
                    let failed = part.is_err();
                    parts.push(part);
                    if failed {
                        break;
                    }
                }
                // The template (built here if it was not) goes back to the
                // reducer's engine whatever the outcome, as in the serial
                // reduction.
                *slot = worker.take_template(n, rank);
                drop(slot);
                Ok::<_, ExecutionError>(parts)
            },
        )
    }));
    retire_copies(engine, pool);
    for (&(n, rank), slot) in keys.iter().zip(lent) {
        let slot = slot
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(template) = slot {
            engine.put_template(n, rank, template);
        }
    }
    let Ok(mut reduced) = reduced.unwrap_or_else(|panic| std::panic::resume_unwind(panic)) else {
        // A worker's engine could not be made: the serial reduction.
        return serial_frames(engine, groups, buckets, frames, poles, source);
    };
    let mut outcomes = empty_outcomes(groups, frames.len());
    for (f, table) in outcomes.iter_mut().enumerate() {
        for (k, parts) in reduced.iter_mut().enumerate() {
            // A task that stopped before frame `f` failed at an earlier
            // frame, returned above.
            let part = std::mem::replace(&mut parts[f], Ok(Vec::new()));
            match part {
                Ok(part) => {
                    for (&(group, row), outcome) in buckets[&keys[k]].iter().zip(part) {
                        table[group][row] = Some(outcome);
                    }
                }
                Err(failure) => return failure.raise(),
            }
        }
    }
    Ok(outcomes)
}

fn buckets<T: Carrier>(groups: &[Lanes<'_, T>]) -> ExecutionResult<Buckets> {
    let mut buckets = BTreeMap::<_, Vec<_>>::new();
    for (index, lanes) in groups.iter().enumerate() {
        let width = ncoeff(lanes.rank);
        for row in 0..lanes.ids.len() {
            let rank = true_rank(
                &lanes.coefficients[row * width..(row + 1) * width],
                lanes.rank,
            );
            if let Some(refusal) = rusticol_core::loop_v2::bounds::rank_refusal(
                rusticol_core::loop_v2::bounds::Reducer::NinjaRs,
                lanes.n,
                rank,
            ) {
                return Err(error(refusal));
            }
            buckets
                .entry((lanes.n, rank))
                .or_default()
                .push((index, row));
        }
    }
    Ok(buckets)
}

/// [`buckets`] with every group's true ranks found in parallel on the
/// current pool (a parallel reduction): the same buckets, and the refusal
/// (or panic) of the first failing lane in (group, row) order, as
/// [`buckets`] meets it.
fn buckets_in_parallel<T: Carrier + Sync>(groups: &[Lanes<'_, T>]) -> ExecutionResult<Buckets> {
    use rayon::prelude::*;
    let ranks: Vec<Result<Vec<usize>, Failure>> = groups
        .par_iter()
        .map(|lanes| {
            Failure::catch(|| {
                let width = ncoeff(lanes.rank);
                (0..lanes.ids.len())
                    .map(|row| {
                        let rank = true_rank(
                            &lanes.coefficients[row * width..(row + 1) * width],
                            lanes.rank,
                        );
                        match rusticol_core::loop_v2::bounds::rank_refusal(
                            rusticol_core::loop_v2::bounds::Reducer::NinjaRs,
                            lanes.n,
                            rank,
                        ) {
                            Some(refusal) => Err(error(refusal)),
                            None => Ok(rank),
                        }
                    })
                    .collect()
            })
        })
        .collect();
    let mut buckets = BTreeMap::<_, Vec<_>>::new();
    for (index, (lanes, ranks)) in groups.iter().zip(ranks).enumerate() {
        let ranks = match ranks {
            Ok(ranks) => ranks,
            Err(failure) => return failure.raise(),
        };
        for (row, rank) in ranks.into_iter().enumerate() {
            buckets
                .entry((lanes.n, rank))
                .or_default()
                .push((index, row));
        }
    }
    Ok(buckets)
}

/// [`output_batches`] of the frames' outcomes, the groups in parallel on
/// the current pool (a parallel reduction); a failure (an error or a panic)
/// is the first failing group's, as [`output_batches`] meets it.
fn output_batches_in_parallel<T: BatchCarrier + Send + Sync>(
    groups: &[Lanes<'_, T>],
    outcomes: Vec<Vec<Option<Outcome<T>>>>,
    poles: Poles,
    bits: u32,
) -> ExecutionResult<Vec<ReductionBatch>> {
    use rayon::prelude::*;
    let batches: Vec<Result<Vec<ReductionBatch>, Failure>> = groups
        .par_iter()
        .zip(outcomes.into_par_iter())
        .map(|(lanes, rows)| {
            Failure::catch(|| output_batches(std::slice::from_ref(lanes), vec![rows], poles, bits))
        })
        .collect();
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        match batch {
            Ok(batch) => out.extend(batch),
            Err(failure) => return failure.raise(),
        }
    }
    Ok(out)
}

fn output_batches<T: BatchCarrier>(
    groups: &[Lanes<'_, T>],
    outcomes: Vec<Vec<Option<Outcome<T>>>>,
    poles: Poles,
    bits: u32,
) -> ExecutionResult<Vec<ReductionBatch>> {
    let columns = poles.width();
    groups
        .iter()
        .zip(outcomes)
        .map(|(lanes, rows)| {
            let mut values = Vec::with_capacity(shape(rows.len(), columns)?);
            let mut ids = Vec::with_capacity(rows.len());
            let mut statuses = Vec::with_capacity(rows.len());
            for (&id, outcome) in lanes.ids.iter().zip(rows) {
                let outcome = outcome.ok_or_else(|| error("lane was not reduced"))?;
                if let Some(value) = outcome.value {
                    ids.push(id);
                    values.extend(value.into_iter().take(columns.min(3)));
                    if poles == Poles::Split {
                        values.push(
                            outcome
                                .uv
                                .ok_or_else(|| error("lane lacks its UV residue"))?,
                        );
                    }
                }
                statuses.push((id, outcome.status));
            }
            Ok(ReductionBatch {
                values: Batch::typed(values, ids, columns, bits)?,
                statuses,
            })
        })
        .collect()
}

/// Binary64 engine: per-(n, rank) `FastAmplitude`s, upstream tensor
/// numerators and cached native masters; lanes that reach one of their
/// absolute thresholds go to the generic binary64 engine (module docs).
struct FastEngine {
    /// Per (propagators, rank, unchecked, best-effort pass, lane target
    /// bits) the engine's amplitude: the options are part of the key, so a
    /// checked, an unchecked and a best-effort reduction, or two targets,
    /// never share one ([`fast_options_at`], [`fast_options_best_effort`]).
    amplitudes: HashMap<(usize, usize, bool, bool, u64), FastAmplitude>,
    /// The best-effort pass ([`V2Reducer::set_best_effort_pass`]).
    best_effort: bool,
    /// The unchecked mode of the following reductions ([`fast_options`]).
    unchecked: bool,
    /// The workspaces of the calls' [`TensorView`]s (allocations only: no
    /// setting passes from one call to the next).
    tensor_scratch: TensorScratch,
    masters: MasterCache<OneLoopNativeMasters>,
    results: Vec<FastResult>,
    statuses: Vec<FastStatus>,
    /// The largest absolute threshold of the fast path, in model units.
    threshold: f64,
    /// The exact engine of the lanes at or below `threshold`, built on first
    /// use.
    exact: Option<GenericEngine<f64>>,
    /// Lanes reduced by `exact` since the last [`V2Reducer::take_exact_lanes`].
    exact_lanes: u64,
    /// Lanes NinjaRS's cancellation rescue re-reduced since the last
    /// [`V2Reducer::take_rescued_lanes`].
    rescued_lanes: u64,
    /// Lanes per call ([`FAST_CHUNK_LANES`]).
    chunk_lanes: usize,
    /// The cancellation rescue's per-lane target ([`V2Reducer::set_target`]).
    lane_target: f64,
    /// The vanishing reason of the exact engine ([`V2Reducer::set_vanishing`]),
    /// kept here so that an exact engine built later takes it too.
    vanishing: Option<&'static str>,
    /// The engine's copies of a parallel reduction ([`reduce_sliced`]).
    workers: EnginePool<FastEngine>,
    /// Per amplitude (its key in `amplitudes`) the most lanes of one call
    /// since its workspaces were last dropped: the estimate of what a copy
    /// keeps between calls ([`WORKER_RETAINED_BYTES`]).
    amplitude_lanes: HashMap<(usize, usize, bool, bool, u64), usize>,
    /// The binary64 inputs of the last call, kept for the next one (no
    /// buffer per call).
    scratch: FastScratch,
    /// During a parallel reduction, the reducer's exact engine shared by
    /// every worker (one at a time: routed lanes are rare), so that no copy
    /// builds its own templates ([`BucketEngine::begin_parallel`]).
    shared_exact: Option<SharedExact>,
}

/// A fast engine's counters ([`FastEngine::counters`]).
struct FastCounters {
    masters: MasterStatistics,
    exact_lanes: u64,
    rescued_lanes: u64,
    /// Whether the exact engine existed (else a failed call drops the one it
    /// built).
    exact: bool,
}

/// The exact engine of a parallel fast reduction, lent to one worker at a
/// time.
type SharedExact = Arc<std::sync::Mutex<Option<GenericEngine<f64>>>>;

/// What a copy of the fast engine takes from it ([`BucketEngine::fork`]):
/// its options, its master caching and shared master tier, and its exact
/// engine's settings.
struct FastSettings {
    unchecked: bool,
    best_effort: bool,
    lane_target: f64,
    vanishing: Option<&'static str>,
    threshold: f64,
    chunk_lanes: usize,
    cache: bool,
    shared: Option<Arc<SharedMasters>>,
    exact: GenericSettings<f64>,
    shared_exact: Option<SharedExact>,
}

impl FastEngine {
    fn new(cache_masters: bool) -> ExecutionResult<Self> {
        Ok(Self {
            amplitudes: HashMap::new(),
            unchecked: crate::reduction_policy::DEFAULT_UNCHECKED,
            tensor_scratch: TensorScratch::default(),
            masters: MasterCache::new(OneLoopNativeMasters::new().map_err(error)?, cache_masters),
            results: Vec::new(),
            statuses: Vec::new(),
            threshold: fast_engine_threshold(),
            exact: None,
            exact_lanes: 0,
            rescued_lanes: 0,
            best_effort: false,
            chunk_lanes: FAST_CHUNK_LANES,
            lane_target: crate::reduction_policy::rescue_lane_target(
                crate::reduction_policy::DEFAULT_TARGET,
            ),
            vanishing: None,
            workers: EnginePool::new(),
            shared_exact: None,
            amplitude_lanes: HashMap::new(),
            scratch: FastScratch::default(),
        })
    }

    /// The settings of the exact engine: its own once built, else those it
    /// is built with ([`BucketEngine::reduce`]).
    fn exact_settings(&self) -> GenericSettings<f64> {
        match &self.exact {
            Some(exact) => exact.generic_settings(),
            None => self.new_exact_settings(),
        }
    }

    /// The settings an exact engine is built with: every setting of the
    /// reducer that reaches it ([`V2Reducer::set_unchecked`],
    /// [`V2Reducer::set_target`], [`V2Reducer::set_best_effort_pass`],
    /// [`V2Reducer::set_vanishing`]), whenever it is built.
    fn new_exact_settings(&self) -> GenericSettings<f64> {
        GenericSettings {
            prototype: 0.0,
            selection: PoleSelection::BOTH,
            checked: !self.unchecked,
            target: Some(self.lane_target),
            best_effort: self.best_effort,
            vanishing: self.vanishing,
        }
    }

    /// The shared master tier of the following reductions on `workers`
    /// workers (`master_cache` module docs): one, kept, when the reduction
    /// runs in parallel and caches its masters; none in the serial one.
    fn share_masters(&mut self, workers: usize) {
        if workers > 1 && self.masters.enabled() {
            if self.masters.shared().is_none() {
                self.masters
                    .share(Some(Arc::new(SharedMasters::new(workers))));
            }
        } else if self.masters.shared().is_some() {
            self.masters.share(None);
        }
    }

    /// The master statistics of this engine and its copies since the last
    /// call, summed.
    fn take_master_statistics(&mut self) -> MasterStatistics {
        let mut statistics = self.masters.take_statistics();
        for copy in self.workers.engines_mut() {
            statistics += copy.masters.take_statistics();
        }
        statistics
    }

    /// The lanes routed to the exact engine by this engine and its copies
    /// since the last call.
    fn take_exact_lanes(&mut self) -> u64 {
        let mut lanes = std::mem::take(&mut self.exact_lanes);
        for copy in self.workers.engines_mut() {
            lanes += std::mem::take(&mut copy.exact_lanes);
        }
        lanes
    }

    /// The lanes NinjaRS's cancellation rescue re-reduced on this engine and
    /// its copies since the last call.
    fn take_rescued_lanes(&mut self) -> u64 {
        let mut lanes = std::mem::take(&mut self.rescued_lanes);
        for copy in self.workers.engines_mut() {
            lanes += std::mem::take(&mut copy.rescued_lanes);
        }
        lanes
    }

    /// The start of a reduction call: the counters of this engine (its
    /// copies' are zero between calls, [`retire_copies`]) and whether its
    /// exact engine exists, and that engine's templates built so far kept
    /// apart from those the call builds ([`GenericEngine::begin_call`]).
    fn begin_call(&mut self) -> FastCounters {
        if let Some(exact) = &mut self.exact {
            exact.begin_call();
        }
        FastCounters {
            masters: self.masters.statistics(),
            exact_lanes: self.exact_lanes,
            rescued_lanes: self.rescued_lanes,
            exact: self.exact.is_some(),
        }
    }

    /// Discard what a failed call (an error or a panic) left behind,
    /// serially and in parallel alike: the exact engine handed back from its
    /// shared slot, then dropped if the call built it, else rid of the
    /// templates and ladder records the call left in it; every cached master
    /// and the call's failed keys, the copies' working state, and the
    /// counters restored to `before`. The next call then sees the engine as
    /// it was before the failed one, at every worker count (which lanes a
    /// failed call reached before its error depends on how it was sliced).
    fn discard_call(&mut self, before: FastCounters) {
        if let Some(shared) = self.shared_exact.take() {
            self.exact = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
        }
        if !before.exact {
            self.exact = None;
        }
        if let Some(exact) = &mut self.exact {
            exact.discard_call();
        }
        self.masters.discard_call(before.masters);
        self.exact_lanes = before.exact_lanes;
        self.rescued_lanes = before.rescued_lanes;
        for copy in self.workers.engines_mut() {
            let _ = copy.masters.take_statistics();
            copy.exact_lanes = 0;
            copy.rescued_lanes = 0;
            copy.release_all();
        }
    }

    /// The estimated bytes of this engine's per-lane workspaces (NinjaRS's
    /// `FastAmplitude` grows to the largest call it served, about
    /// [`fast_lane_bytes`] per lane) and its local master rows.
    fn retained_bytes(&self) -> usize {
        let workspaces: usize = self
            .amplitude_lanes
            .iter()
            .map(|(&(n, ..), &lanes)| lanes * fast_lane_bytes(n))
            .sum();
        workspaces + self.masters.len() * MASTER_ROW_BYTES
    }

    /// Drop every copy's working state (memory asked back).
    fn release_workspaces(&mut self) {
        for copy in self.workers.engines_mut() {
            copy.release_all();
        }
    }

    /// Distinct cached master rows: the shared tier's, else this engine's
    /// (a copy's local rows are copies of the tier's, which this engine
    /// takes over when it leaves the tier, `MasterCache::share`).
    fn cached_masters(&self) -> usize {
        self.masters.len()
    }

    /// Drop every cached master (a new chunk of points), the copies' too.
    fn clear_masters(&mut self) {
        self.masters.clear();
        for copy in self.workers.engines_mut() {
            copy.masters.clear();
        }
    }

    /// Whether each lane of `input` reaches the fast path's thresholds (a
    /// lane whose squared masses and invariants are bitwise those of the
    /// lane before it takes that lane's answer: the test reads nothing
    /// else).
    fn routed(&self, input: &BucketInput<f64>) -> Vec<bool> {
        let n = input.n;
        let masses = |lane: usize| &input.masses[lane * n..(lane + 1) * n];
        let s_matrix = |lane: usize| &input.s_matrix[lane * n * n..(lane + 1) * n * n];
        let mut routed: Vec<bool> = Vec::with_capacity(input.ids.len());
        for lane in 0..input.ids.len() {
            let reaches = match routed.last() {
                Some(&previous)
                    if same_bits(masses(lane - 1), masses(lane))
                        && same_bits(s_matrix(lane - 1), s_matrix(lane)) =>
                {
                    previous
                }
                _ => reaches_fast_threshold(n, masses(lane), s_matrix(lane), self.threshold),
            };
            routed.push(reaches);
        }
        routed
    }
}

/// Whether `a` and `b` hold bitwise the same values.
fn same_bits(a: &[Complex<f64>], b: &[Complex<f64>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
}

/// Whether lanes `a` and `b` of `input` have bitwise the same kinematics
/// (shifts, squared masses, squared scale and invariants): one kinematic
/// row of a [`FastGroupedInput`].
fn same_kinematics(input: &BucketInput<f64>, a: usize, b: usize) -> bool {
    let n = input.n;
    same_bits(&input.scales[a..a + 1], &input.scales[b..b + 1])
        && same_bits(
            &input.masses[a * n..(a + 1) * n],
            &input.masses[b * n..(b + 1) * n],
        )
        && same_bits(
            &input.shifts[a * 4 * n..(a + 1) * 4 * n],
            &input.shifts[b * 4 * n..(b + 1) * 4 * n],
        )
        && same_bits(
            &input.s_matrix[a * n * n..(a + 1) * n * n],
            &input.s_matrix[b * n * n..(b + 1) * n * n],
        )
}

/// The lanes of each fast-engine call of `input`, in order: at most `chunk`
/// lanes each ([`FAST_CHUNK_LANES`]), cut between two runs of consecutive
/// lanes with identical kinematics where the chunk holds the start of the
/// run it would cut (a run longer than the chunk is cut inside), so that
/// a point's lanes of one family reach NinjaRS together and share its
/// per-point work. Every lane's value is the same however the calls cut
/// the lanes.
fn fast_chunks(input: &BucketInput<f64>, chunk: usize) -> Vec<std::ops::Range<usize>> {
    let (lanes, chunk) = (input.ids.len(), chunk.max(1));
    let mut chunks = Vec::with_capacity(lanes.div_ceil(chunk));
    let mut start = 0;
    while start < lanes {
        let mut end = (start + chunk).min(lanes);
        if end < lanes {
            let mut cut = end;
            while cut > start && same_kinematics(input, cut - 1, cut) {
                cut -= 1;
            }
            if cut > start {
                end = cut;
            }
        }
        chunks.push(start..end);
        start = end;
    }
    chunks
}

fn real(value: &Complex<f64>, name: &str) -> ExecutionResult<f64> {
    if value.im != 0. {
        return Err(error(format!("fast engine requires real {name}")));
    }
    Ok(value.re)
}

impl BucketEngine<f64> for FastEngine {
    type Settings = FastSettings;

    fn settings(&self) -> FastSettings {
        FastSettings {
            unchecked: self.unchecked,
            best_effort: self.best_effort,
            lane_target: self.lane_target,
            vanishing: self.vanishing,
            threshold: self.threshold,
            chunk_lanes: self.chunk_lanes,
            cache: self.masters.enabled(),
            shared: self.masters.shared().cloned(),
            exact: self.exact_settings(),
            shared_exact: self.shared_exact.clone(),
        }
    }

    fn fork(settings: &FastSettings) -> ExecutionResult<Self> {
        let mut engine = Self::new(settings.cache)?;
        engine.follow(settings);
        Ok(engine)
    }

    fn follow(&mut self, settings: &FastSettings) {
        self.unchecked = settings.unchecked;
        self.best_effort = settings.best_effort;
        self.lane_target = settings.lane_target;
        self.vanishing = settings.vanishing;
        self.threshold = settings.threshold;
        self.chunk_lanes = settings.chunk_lanes;
        self.masters.share(settings.shared.clone());
        self.shared_exact = settings.shared_exact.clone();
        // A built exact engine takes the settings the reducer's has (or
        // would be built with); an unbuilt one is built on first use with
        // the settings above, as the reducer's is.
        if let Some(exact) = &mut self.exact {
            exact.take_settings(&settings.exact);
        }
    }

    fn pool(&mut self) -> &mut EnginePool<Self> {
        &mut self.workers
    }

    fn slice_cap(&self) -> usize {
        self.chunk_lanes.max(1)
    }

    type Template = ();

    fn lends(&self) -> bool {
        false
    }

    fn take_template(&mut self, _: usize, _: usize) -> Option<()> {
        None
    }

    fn put_template(&mut self, _: usize, _: usize, _: ()) {}

    fn begin_parallel(&mut self) {
        self.shared_exact = Some(Arc::new(std::sync::Mutex::new(self.exact.take())));
    }

    fn end_parallel(&mut self) {
        if let Some(shared) = self.shared_exact.take() {
            self.exact = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
        }
    }

    fn absorb(&mut self, copy: &mut Self) {
        self.masters.add_statistics(copy.masters.take_statistics());
        self.exact_lanes += std::mem::take(&mut copy.exact_lanes);
        self.rescued_lanes += std::mem::take(&mut copy.rescued_lanes);
    }

    fn release(&mut self) {
        // The shared exact engine belongs to the call. The workspaces and
        // the rows looked up in the shared tier stay for the next call while
        // their estimated size is below the bound (the same points' next
        // bucket chunk reuses them; every value is the same whether a
        // workspace is new or reused, and a master row is keyed by its exact
        // arguments), else everything goes.
        self.shared_exact = None;
        if self.retained_bytes() > WORKER_RETAINED_BYTES {
            self.release_all();
        }
    }

    fn release_all(&mut self) {
        // The amplitudes' per-lane workspaces, the tensor views' workspaces,
        // the result and input buffers and the rows looked up in the shared
        // master tier: rebuilt by the next call as it needs them.
        self.amplitudes = HashMap::new();
        self.amplitude_lanes = HashMap::new();
        self.tensor_scratch = TensorScratch::default();
        self.results = Vec::new();
        self.statuses = Vec::new();
        self.scratch = FastScratch::default();
        self.masters.release();
        self.shared_exact = None;
    }

    fn precision(&self) -> u32 {
        f64::MANTISSA_DIGITS
    }

    fn prototype(&self) -> f64 {
        0.0
    }

    fn reduce(
        &mut self,
        input: &BucketInput<f64>,
        source: Option<&dyn GroupRefinementSource>,
    ) -> ExecutionResult<Vec<Outcome<f64>>> {
        let routed = self.routed(input);
        if !routed.contains(&true) {
            return self.reduce_fast(input, source);
        }
        self.exact_lanes += routed.iter().filter(|&&r| r).count() as u64;
        let kept: Vec<bool> = routed.iter().map(|&r| !r).collect();
        let mut fast = if kept.contains(&true) {
            self.reduce_fast(&input.select(&kept), source)?
        } else {
            Vec::new()
        }
        .into_iter();
        // The generic engine parses and evaluates Symbolica expressions: it
        // runs under pyAmpliCol's library key on this thread (module docs,
        // 'Absolute thresholds'), whichever thread the executor reduces on.
        let settings = self.new_exact_settings();
        let build = || {
            let mut engine = GenericEngine::new(settings.prototype);
            engine.take_settings(&settings);
            engine
        };
        let mut exact = {
            let _unlock = pyamplicol::unlock();
            match &self.shared_exact {
                // A parallel reduction: the reducer's exact engine, one
                // worker at a time.
                Some(shared) => shared
                    .lock()
                    .expect("the shared exact engine")
                    .get_or_insert_with(build)
                    .reduce(&input.select(&routed), None)?,
                None => self
                    .exact
                    .get_or_insert_with(build)
                    .reduce(&input.select(&routed), None)?,
            }
        }
        .into_iter();
        routed
            .iter()
            .map(|&r| {
                if r { exact.next() } else { fast.next() }
                    .ok_or_else(|| error("a reduction engine lost a lane"))
            })
            .collect()
    }
}

/// Lanes per fast-engine call (M-FINAL MF-8G-2: the evaluation base). The
/// engine's per-lane workspace (cut data, rows, staged results; about 0.1 MB
/// per lane at seven propagators) grows to the largest call and stays with
/// the executor between evaluations: a bucket chunk of 512 families is
/// 8,192 lanes per point chunk, about 1 GiB kept. Buckets are reduced in
/// calls of at most this many lanes, cut between runs of lanes with
/// identical kinematics where possible ([`fast_chunks`]); lanes are
/// independent (the shared master cache returns a key's value whichever call
/// evaluated it, and NinjaRS shares a run's per-point work bitwise), so
/// chunking leaves every value unchanged.
pub(super) const FAST_CHUNK_LANES: usize = 1024;

/// The most a fast engine's copy keeps between the calls of a parallel
/// reduction (estimated: its per-lane workspaces and local master rows,
/// [`FastEngine::retained_bytes`]); beyond it a copy drops them after the
/// call, as every copy did before.
pub(super) const WORKER_RETAINED_BYTES: usize = 512 << 20;

/// About what one master row of a local cache takes (its key, value and
/// look-up entries).
const MASTER_ROW_BYTES: usize = 512;

/// The estimated per-lane workspace of a NinjaRS `FastAmplitude` of `n`
/// propagators (about 0.1 MB per lane at seven, growing with the cut count).
fn fast_lane_bytes(n: usize) -> usize {
    2048 * n.max(1) * n.max(1)
}

/// The binary64 inputs of one fast-engine call, kept between calls: one
/// kinematic row per run of consecutive lanes with bitwise identical
/// kinematics (a [`FastGroupedInput`]), and every lane's coefficients.
#[derive(Default)]
struct FastScratch {
    shifts: Vec<RMom>,
    masses: Vec<C64>,
    scales: Vec<f64>,
    s_matrix: Vec<f64>,
    /// Row `r`'s lanes are `row_lane_offsets[r]..row_lane_offsets[r + 1]`
    /// (from 0 to the call's lanes).
    row_lane_offsets: Vec<usize>,
    coefficients: Vec<C64>,
}

impl FastEngine {
    fn reduce_fast(
        &mut self,
        input: &BucketInput<f64>,
        source: Option<&dyn GroupRefinementSource>,
    ) -> ExecutionResult<Vec<Outcome<f64>>> {
        let (lanes, chunk) = (input.ids.len(), self.chunk_lanes.max(1));
        if lanes <= chunk {
            return self.reduce_lanes(input, 0..lanes, source);
        }
        let mut outcomes = Vec::with_capacity(lanes);
        for range in fast_chunks(input, chunk) {
            outcomes.extend(self.reduce_lanes(input, range, source)?);
        }
        Ok(outcomes)
    }

    /// The lanes `range` of `input` in one NinjaRS call (read in place: no
    /// copy of the range).
    fn reduce_lanes(
        &mut self,
        input: &BucketInput<f64>,
        range: std::ops::Range<usize>,
        source: Option<&dyn GroupRefinementSource>,
    ) -> ExecutionResult<Vec<Outcome<f64>>> {
        let (n, rank, lanes) = (input.n, input.rank, range.len());
        let (start, end) = (range.start, range.end);
        let width = ncoeff(rank);
        // The binary64 inputs in the engine's kept buffers (the same values
        // and refusals as when each call collected its own): one kinematic
        // row per run of lanes with bitwise identical kinematics, converted
        // from its first lane. The lanes of a run hold the same bits, so
        // their imaginary parts are refused exactly when the first lane's
        // are, in the same order (shifts, then scales, then invariants).
        let mut scratch = std::mem::take(&mut self.scratch);
        let converted = (|| -> ExecutionResult<()> {
            let offsets = &mut scratch.row_lane_offsets;
            offsets.clear();
            offsets.push(0);
            for lane in start + 1..end {
                if !same_kinematics(input, lane - 1, lane) {
                    offsets.push(lane - start);
                }
            }
            if lanes > 0 {
                offsets.push(lanes);
            }
            let heads = &scratch.row_lane_offsets[..scratch.row_lane_offsets.len() - 1];
            scratch.shifts.clear();
            for &head in heads {
                let lane = start + head;
                for v in input.shifts[lane * 4 * n..(lane + 1) * 4 * n].chunks_exact(4) {
                    scratch.shifts.push([
                        real(&v[0], "shifts")?,
                        real(&v[1], "shifts")?,
                        real(&v[2], "shifts")?,
                        real(&v[3], "shifts")?,
                    ]);
                }
            }
            scratch.masses.clear();
            for &head in heads {
                let lane = start + head;
                scratch.masses.extend(
                    input.masses[lane * n..(lane + 1) * n]
                        .iter()
                        .map(|z| C64::new(z.re, z.im)),
                );
            }
            scratch.scales.clear();
            for &head in heads {
                scratch
                    .scales
                    .push(real(&input.scales[start + head], "scales")?);
            }
            scratch.s_matrix.clear();
            for &head in heads {
                let lane = start + head;
                for z in &input.s_matrix[lane * n * n..(lane + 1) * n * n] {
                    scratch.s_matrix.push(real(z, "invariants")?);
                }
            }
            scratch.coefficients.clear();
            scratch.coefficients.extend(
                input.coefficients[start * width..end * width]
                    .iter()
                    .map(|z| C64::new(z.re, z.im)),
            );
            Ok(())
        })();
        if let Err(error) = converted {
            self.scratch = scratch;
            return Err(error);
        }
        let origins = if input.origins.is_empty() {
            &[][..]
        } else {
            &input.origins[start..end]
        };
        let outcome = self.reduce_converted(origins, source, n, rank, lanes, &scratch);
        self.scratch = scratch;
        outcome
    }

    /// [`Self::reduce_lanes`] on its inputs converted to binary64.
    fn reduce_converted(
        &mut self,
        origins: &[(usize, usize)],
        source: Option<&dyn GroupRefinementSource>,
        n: usize,
        rank: usize,
        lanes: usize,
        scratch: &FastScratch,
    ) -> ExecutionResult<Vec<Outcome<f64>>> {
        let FastScratch {
            shifts,
            masses,
            scales,
            s_matrix,
            row_lane_offsets,
            coefficients,
        } = scratch;
        let key = (
            n,
            rank,
            self.unchecked,
            self.best_effort,
            self.lane_target.to_bits(),
        );
        let options = if self.best_effort {
            fast_options_best_effort(self.lane_target)
        } else {
            fast_options_at(self.unchecked, self.lane_target)
        };
        let high = self.amplitude_lanes.entry(key).or_insert(0);
        *high = (*high).max(lanes);
        let amplitude = match self.amplitudes.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(FastAmplitude::new(n, rank, options).map_err(error)?)
            }
        };
        // The coefficients in place (`TensorView`), unless the call is at a
        // declared rank n+2 with a lane of a lower rank: NinjaRS reduces such
        // a lane at its own rank (`FastNumerator::lane_rank`), which only an
        // owned numerator reports. The buckets are by true rank, so this is a
        // lane whose top-degree coefficients a frame's map took to exact
        // zeros; it takes the owned numerator, as every lane did before.
        let lowered = rank == n + 2
            && coefficients
                .chunks_exact(ncoeff(rank))
                .any(|lane| lane[block_offset(rank)..].iter().all(|z| *z == C64::ZERO));
        let mut owned = None;
        if lowered {
            let mut numerator = TensorNumerator::new(rank, 0);
            numerator
                .set_coefficients(lanes, coefficients)
                .map_err(error)?;
            owned = Some(numerator);
        }
        let mut view;
        let numerator: &mut dyn ninjars::fast::FastNumerator = match &mut owned {
            Some(numerator) => numerator,
            None => {
                // Shared-monomial contraction stays off (its default): every
                // lane is swept on its own, bitwise as by an owned numerator,
                // whatever lanes share its call (a parallel reduction's
                // slices cut the calls by the thread count).
                view = TensorView::new(rank, lanes, coefficients, &mut self.tensor_scratch)
                    .map_err(error)?;
                &mut view
            }
        };
        self.results.clear();
        self.results.resize(lanes, FastResult::default());
        self.statuses.clear();
        self.statuses.resize(lanes, FastStatus::NotEvaluated);
        // The rescue-precision kinematics on demand (`FastRefinementSource`):
        // NinjaRS asks for the lanes it flags.
        let adapter = source
            .filter(|_| origins.len() == lanes)
            .map(|source| RefinementAdapter { origins, source });
        // One kinematic row per run of identical lanes: NinjaRS shares its cut
        // geometry, stability verdicts and masters between the run's lanes,
        // bitwise as on the per-lane layout.
        amplitude
            .evaluate_grouped(
                &FastGroupedInput {
                    shifts,
                    masses_squared: masses,
                    scales_squared: scales,
                    s_matrix: Some(s_matrix),
                    row_lane_offsets,
                },
                adapter.as_ref().map(|a| a as &dyn FastRefinementSource),
                numerator,
                &mut self.masters,
                &mut self.results,
                &mut self.statuses,
            )
            .map_err(error)?;
        // NinjaRS's record of its rescue: per re-reduced lane its precision,
        // and whether it met the target (a miss is the lane's `Unstable`
        // status, typed).
        let mut rescued = vec![None; lanes];
        // Per refused lane whose slot holds its re-reduced value, that
        // re-reduction's absolute error estimate (the vanishing rule below).
        let mut refused_bound = vec![None; lanes];
        for (lane, rescue) in ninjars::fast::take_rescues() {
            if rescue.served
                && let Some(slot) = rescued.get_mut(lane)
            {
                *slot = Some((rescue_carrier(rescue.precision_bits), rescue.estimate));
            } else if !rescue.served
                && rescue.outcome == ninjars::fast::RescueOutcome::Missed
                && rescue.held_bits == rescue.precision_bits
                && let Some(slot) = refused_bound.get_mut(lane)
            {
                *slot = Some(rescue.absolute);
            }
        }
        // NinjaRS's own count (lanes re-reduced, with or without a
        // refinement): the statistics.
        self.rescued_lanes += ninjars::fast::take_rescued_lanes();
        // Taken after a successful evaluation only, which suffices: NinjaRS's
        // `FastAmplitude::evaluate` forgets the thread's earlier records on
        // entry (`clear_instabilities`), so those of a failed evaluation
        // never reach the next one.
        let records = super::lane_status::fast_instabilities(lanes);
        let best_effort = self.best_effort;
        let refined = source.is_some();
        Ok(self
            .statuses
            .iter()
            .zip(&self.results)
            .zip(&records)
            .zip(&rescued)
            .zip(&refused_bound)
            .map(
                |((((&status, result), record), &rescued), &refused_bound)| {
                    // The best-effort pass serves a lane the rescue refused from
                    // its result slot: the value NinjaRS keeps there for a refused
                    // lane (`CancellationRescue`: the better of the binary64 and
                    // the re-reduced values; `RescueOutsideDomain`, a flagged lane
                    // the rescue cannot take: the binary64 value).
                    let missed = status == FastStatus::Unstable
                        && record.as_ref().is_some_and(|r| {
                            matches!(
                                r.test,
                                ninjars::fast::InstabilityTest::CancellationRescue
                                    | ninjars::fast::InstabilityTest::RescueOutsideDomain
                            )
                        })
                        && result.laurent.iter().all(|z| z.is_finite());
                    // A caller that supplies no refined kinematics (the Python
                    // reference executor, the slice evaluation, a call without
                    // initial states) cannot give NinjaRS's rescue the point it
                    // needs for a lane outside its domain (an on-shell massive
                    // leg): such a lane keeps its binary64 value and status, as
                    // before the rescue existed, instead of failing there.
                    let unrefined_outside = !refined
                        && status == FastStatus::Unstable
                        && record.as_ref().is_some_and(|r| {
                            matches!(r.test, ninjars::fast::InstabilityTest::RescueOutsideDomain)
                        })
                        && result.laurent.iter().all(|z| z.is_finite());
                    // A lane the rescue refused whose re-reduced (double-double)
                    // value, held in its slot, is consistent with zero within
                    // that re-reduction's own absolute error estimate in every
                    // Laurent coefficient (`vanishes_within`): served at that
                    // value, uncertified, without pyAmpliCol's lane rescue (whose
                    // higher carriers could only confirm a zero or, for a lane
                    // that loses more than about 100 bits and is in truth not
                    // zero, recover it; a rescue policy escalates such a point,
                    // its levels never met by an uncertified result).
                    let vanishing = !best_effort
                        && missed
                        && record.as_ref().is_some_and(|r| {
                            matches!(r.test, ninjars::fast::InstabilityTest::CancellationRescue)
                        })
                        && refused_bound
                            .is_some_and(|bound| vanishes_within(&result.laurent, bound));
                    if status == FastStatus::Success
                        || (best_effort && missed)
                        || unrefined_outside
                        || vanishing
                    {
                        Outcome {
                            status: "success".into(),
                            value: Some(result.laurent.map(|z| Complex::new(z.re, z.im))),
                            uv: None,
                            rescued,
                            uncertified: if vanishing {
                                Some(UNCERTIFIED_VANISHING_DD)
                            } else {
                                unrefined_outside.then_some(UNCERTIFIED_OUTSIDE_DOMAIN)
                            },
                            // NinjaRS states one absolute estimate, of the
                            // finite part's terms: taken for every coefficient,
                            // where credible (`credible_bound`).
                            bound: refused_bound
                                .filter(|&b| vanishing && credible_bound(b))
                                .map(|b| [b; 3]),
                        }
                    } else {
                        Outcome {
                            status: super::lane_status::fast_status(status, record.as_ref()),
                            value: None,
                            uv: None,
                            rescued: None,
                            uncertified: None,
                            bound: None,
                        }
                    }
                },
            )
            .collect())
    }
}

/// Whether an absolute bound is credible as a check budget: finite, and a
/// normal positive number (a bound that underflowed to zero or into the
/// subnormal range cannot be told from one whose terms are nonzero; an exact
/// zero is not proven to come from exactly zero terms here).
fn credible_bound(bound: f64) -> bool {
    bound.is_finite() && bound >= f64::MIN_POSITIVE
}

/// Whether a refused lane's re-reduced Laurent coefficients are all
/// consistent with zero within `bound`, that re-reduction's own absolute
/// error estimate (NinjaRS's `Rescue::absolute`: the moduli of its terms at
/// their carriers' units, at least the box-Gram and mu-expansion losses).
/// All three coefficients are tested, whatever the pole selection (the fast
/// engine computes all three): a finite bound and finite values only.
fn vanishes_within(laurent: &[C64; 3], bound: f64) -> bool {
    bound.is_finite()
        && laurent.iter().all(|z| {
            let modulus = z.re.hypot(z.im);
            modulus.is_finite() && modulus <= bound
        })
}

/// A [`GroupRefinementSource`] as NinjaRS's `FastRefinementSource` for one
/// fast-engine call: lane `i` of the call is `origins[i]`; the lanes asked
/// NinjaRS asks for the lanes it re-reduces only.
struct RefinementAdapter<'a> {
    origins: &'a [(usize, usize)],
    source: &'a dyn GroupRefinementSource,
}

/// The lane-rescue carrier of NinjaRS's rescue precision in bits
/// (`Rescue::precision_bits`: 106 is double-double, more is MPFR at those
/// bits' decimal digits).
fn rescue_carrier(bits: u32) -> RescueCarrier {
    if bits <= 106 {
        RescueCarrier::DoubleDouble
    } else {
        RescueCarrier::Arbitrary((f64::from(bits) * std::f64::consts::LOG10_2).floor() as u32)
    }
}

impl FastRefinementSource for RefinementAdapter<'_> {
    fn lane(
        &self,
        lane: usize,
        shifts: &mut [RMom],
        s_matrix: &mut [f64],
        masses_squared: &mut [C64],
    ) -> bool {
        let Some(&(group, row)) = self.origins.get(lane) else {
            return false;
        };
        self.source
            .lane(group, row, shifts, s_matrix, masses_squared)
    }
}

/// Precision-generic engine: one Symbolica template numerator per
/// (n, rank), `Σ_k c_k q^α_k` over the exponent arrays of the tensor layout.
struct GenericEngine<T: Carrier>
where
    Complex<T>: Real + EvaluationDomain,
{
    reductions: HashMap<(usize, usize), Reductions<T>>,
    prototype: T,
    /// The masters' pole selection of every reduction plan.
    selection: PoleSelection,
    /// NinjaRS's cancellation ladder on every plan (the checked mode; off in
    /// the UNCHECKED mode, [`V2Reducer::set_unchecked`]).
    checked: bool,
    /// The ladder's lane target ([`Self::set_cancellation_target`]).
    target: Option<f64>,
    /// pyAmpliCol's best-effort pass ([`Self::set_best_effort`]).
    best_effort: bool,
    /// The reason under which a lane the ladder refuses is returned when its
    /// best value is consistent with zero ([`V2Reducer::set_vanishing`]: the
    /// lane rescue's last carrier only); None: such lanes stay refused.
    vanishing: Option<&'static str>,
    /// The engine's copies of a parallel reduction ([`reduce_sliced`]).
    workers: EnginePool<GenericEngine<T>>,
    /// The (n, rank) of the templates built since [`Self::begin_call`]
    /// (here, or by a copy and handed back): a failed call drops them
    /// ([`Self::discard_call`]).
    built: Vec<(usize, usize)>,
}

/// What a copy of a generic engine takes from it ([`BucketEngine::fork`]):
/// its carrier and every setting of its plans.
struct GenericSettings<T> {
    prototype: T,
    selection: PoleSelection,
    checked: bool,
    target: Option<f64>,
    best_effort: bool,
    vanishing: Option<&'static str>,
}

impl<T: Carrier> GenericEngine<T>
where
    Complex<T>: Real + EvaluationDomain,
{
    fn new(prototype: T) -> Self {
        Self {
            reductions: HashMap::new(),
            prototype,
            selection: PoleSelection::BOTH,
            checked: !crate::reduction_policy::DEFAULT_UNCHECKED,
            // The same per-lane target as the fast engine's cancellation
            // rescue (`reduction_policy::rescue_lane_target` of the call's
            // target; [`V2Reducer::set_target`] moves both).
            target: Some(crate::reduction_policy::rescue_lane_target(
                crate::reduction_policy::DEFAULT_TARGET,
            )),
            best_effort: false,
            vanishing: None,
            workers: EnginePool::new(),
            built: Vec::new(),
        }
    }

    fn generic_settings(&self) -> GenericSettings<T> {
        GenericSettings {
            prototype: self.prototype.clone(),
            selection: self.selection,
            checked: self.checked,
            target: self.target,
            best_effort: self.best_effort,
            vanishing: self.vanishing,
        }
    }

    /// Take `settings` (a copy of an engine, [`BucketEngine::follow`]): the
    /// plans are rebuilt or updated as the setters do.
    fn take_settings(&mut self, settings: &GenericSettings<T>) {
        self.select(settings.selection);
        self.set_checked(settings.checked);
        self.set_best_effort(settings.best_effort);
        if self.target != settings.target {
            self.set_cancellation_target(settings.target);
        }
        self.vanishing = settings.vanishing;
    }

    /// The start of a reduction call: the templates built so far are kept
    /// by a failed call ([`Self::discard_call`]).
    fn begin_call(&mut self) {
        self.built.clear();
    }

    /// Discard what a failed call left in this engine: the templates it
    /// built (which of them a failed call reached depends on how it was
    /// sliced; the templates it found stay), the ladder records of the
    /// others (taken per engine call, so an interrupted one leaves them),
    /// and its copies' templates if any.
    fn discard_call(&mut self) {
        for key in self.built.drain(..) {
            self.reductions.remove(&key);
        }
        for reductions in self.reductions.values_mut() {
            let _ = reductions.take_ladder_records();
        }
        for copy in self.workers.engines_mut() {
            copy.reductions.clear();
            copy.built.clear();
        }
    }

    /// Whether the plans carry NinjaRS's cancellation ladder: the checked
    /// mode, and the best-effort pass (which serves a refused lane's best
    /// value, as the fast engine's best-effort pass does).
    fn ladder_on(&self) -> bool {
        self.checked || (self.best_effort && RESCUE_IN_BEST_EFFORT)
    }

    /// pyAmpliCol's best-effort pass ([`V2Reducer::set_best_effort_pass`]),
    /// following the fast engine's [`RESCUE_IN_BEST_EFFORT`]: when it is on,
    /// the ladder runs (also in the unchecked mode) and a lane it refuses
    /// (`Missed`, `Failed`) is served from its best available value (the
    /// ladder's `LaneRescue::best`: the smallest estimate among the base pass
    /// and its rungs); off (today), the pass is the unchecked reduction, as
    /// on the fast engine.
    fn set_best_effort(&mut self, on: bool) {
        if on != self.best_effort {
            let before = self.ladder_on();
            self.best_effort = on;
            if self.ladder_on() != before {
                self.reductions.clear();
            }
        }
    }

    /// The ladder's target relative accuracy per lane of every plan (`None`:
    /// NinjaRS's carrier default). Plans built later take it too.
    fn set_cancellation_target(&mut self, target: Option<f64>) {
        self.target = target;
        for reductions in self.reductions.values_mut() {
            reductions.set_cancellation_target(target);
        }
    }

    /// The checked mode of the following reductions: plans are rebuilt with
    /// or without NinjaRS's cancellation ladder (measurement included).
    fn set_checked(&mut self, checked: bool) {
        if checked != self.checked {
            let before = self.ladder_on();
            self.checked = checked;
            if self.ladder_on() != before {
                self.reductions.clear();
            }
        }
    }

    fn select(&mut self, selection: PoleSelection) {
        if selection != self.selection {
            self.selection = selection;
            for reductions in self.reductions.values_mut() {
                reductions.set_pole_selection(selection);
            }
        }
    }
}

/// The absolute error bound of the value served for a lane the generic
/// engine's ladder found below the resolution of its own terms at its
/// highest rung (`LadderOutcome::BelowResolution`), or None.
///
/// That rung's value `V'` is within its resolution `r` of the terms
/// (`|V'| <= 2^(m - p') M'`, the record's `absolute_bound`) and its own
/// error is within `r` as well (the growth of its rounding is below
/// `2^m`), so the lane's true value is within `2 r` of zero, and the served
/// value `b` (the record's best, of whichever rung or the base pass) within
/// `|b| + 2 r` of it. Taken as the largest over the Laurent coefficients,
/// for each. The resolution is formed in f64 from the term moduli: it is
/// used only where it is credible ([`credible_bound`]: finite, normal and
/// positive; an overflowing modulus reads zero or infinity), or where a
/// coefficient has no terms and a zero value; otherwise no bound.
fn below_resolution_bound<T: NativeFloat>(record: &crate::LadderLaneRecord<T>) -> Option<[f64; 3]>
where
    Complex<T>: Real + EvaluationDomain,
{
    let best = record.best.as_ref()?;
    let (resolution, moduli) = (record.absolute_bound?, record.term_moduli?);
    let mut largest = 0f64;
    for ((z, r), m) in best.iter().zip(resolution).zip(moduli) {
        let size = z.re.to_f64().abs() + z.im.to_f64().abs();
        if !size.is_finite() {
            return None;
        }
        if m == 0.0 && size == 0.0 {
            continue;
        }
        if !(credible_bound(r) && m.is_finite()) {
            return None;
        }
        largest = largest.max(size + 2.0 * r);
    }
    credible_bound(largest).then_some([largest; 3])
}

/// A ladder record's own absolute bound per Laurent coefficient (the
/// record's finite bound, else its estimate times its term moduli), or None
/// without either.
fn zero_bound<T: NativeFloat>(record: &crate::LadderLaneRecord<T>) -> Option<[f64; 3]>
where
    Complex<T>: Real + EvaluationDomain,
{
    let bound = match (record.absolute_bound, record.term_moduli) {
        (Some(bound), _) if bound.iter().all(|b| b.is_finite()) => bound,
        (_, Some(moduli)) if record.estimate.is_finite() => moduli.map(|m| m * record.estimate),
        _ => return None,
    };
    bound.iter().all(|b| b.is_finite()).then_some(bound)
}

/// The bound ([`zero_bound`]) of a refused ladder record whose best value is
/// consistent with zero within it in every Laurent coefficient; None when
/// the lane is not eligible (no best value, no finite bound, or a value
/// outside it).
fn consistent_with_zero<T: NativeFloat>(record: &crate::LadderLaneRecord<T>) -> Option<[f64; 3]>
where
    Complex<T>: Real + EvaluationDomain,
{
    let best = record.best.as_ref()?;
    let bound = zero_bound(record)?;
    best.iter()
        .zip(bound)
        .all(|(z, b)| {
            let modulus = z.re.to_f64().hypot(z.im.to_f64());
            modulus.is_finite() && modulus <= b
        })
        .then_some(bound)
}

fn template(rank: usize) -> (String, Vec<String>) {
    let parameters: Vec<_> = (0..ncoeff(rank)).map(|k| format!("c{k}")).collect();
    let terms: Vec<_> = monomials(rank)
        .iter()
        .zip(&parameters)
        .map(|(alpha, name)| {
            let mut factors = vec![name.clone()];
            for (variable, &power) in ["q0", "q1", "q2", "q3"].iter().zip(alpha) {
                if power > 0 {
                    factors.push(format!("{variable}^{power}"));
                }
            }
            factors.join("*")
        })
        .collect();
    (terms.join("+"), parameters)
}

/// Lanes per generic-engine call. The engine's workspace grows with the lanes
/// of one call (about 18 MB per lane of a 7-point process at 256 bits: 17 GB
/// for the 968 lanes of four uu~ -> e-e+dd~g points in one bucket stream), so
/// buckets are reduced in chunks of this many lanes; lanes are independent,
/// and chunking leaves every value unchanged.
pub(super) const GENERIC_CHUNK_LANES: usize = 16;

impl<T: Carrier> BucketEngine<T> for GenericEngine<T>
where
    Complex<T>: Real + EvaluationDomain,
    GenericEngine<T>: Send,
{
    type Settings = GenericSettings<T>;

    fn settings(&self) -> GenericSettings<T> {
        self.generic_settings()
    }

    fn fork(settings: &GenericSettings<T>) -> ExecutionResult<Self> {
        let mut engine = Self::new(settings.prototype.clone());
        engine.take_settings(settings);
        Ok(engine)
    }

    fn follow(&mut self, settings: &GenericSettings<T>) {
        self.take_settings(settings);
    }

    fn pool(&mut self) -> &mut EnginePool<Self> {
        &mut self.workers
    }

    fn slice_cap(&self) -> usize {
        FAST_CHUNK_LANES
    }

    type Template = Reductions<T>;

    fn lends(&self) -> bool {
        true
    }

    fn take_template(&mut self, n: usize, rank: usize) -> Option<Reductions<T>> {
        self.reductions.remove(&(n, rank))
    }

    fn put_template(&mut self, n: usize, rank: usize, template: Reductions<T>) {
        self.reductions.insert((n, rank), template);
    }

    /// The templates a copy built in the call are the call's
    /// ([`GenericEngine::discard_call`]).
    fn absorb(&mut self, copy: &mut Self) {
        self.built.append(&mut copy.built);
    }

    fn precision(&self) -> u32 {
        self.prototype.get_precision()
    }

    fn prototype(&self) -> T {
        self.prototype.clone()
    }

    fn reduce(
        &mut self,
        input: &BucketInput<T>,
        _source: Option<&dyn GroupRefinementSource>,
    ) -> ExecutionResult<Vec<Outcome<T>>> {
        let ladder = self.ladder_on();
        let serve_best = self.best_effort && RESCUE_IN_BEST_EFFORT;
        let vanishing = self.vanishing;
        let reductions = match self.reductions.entry((input.n, input.rank)) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let (numerator, parameters) = template(input.rank);
                let mut reductions = Reductions::new(
                    &[numerator, "0".into(), "0".into()],
                    &parameters,
                    input.n,
                    self.prototype.clone(),
                )?;
                reductions.set_pole_selection(self.selection);
                if ladder {
                    reductions.enable_cancellation_ladder()?;
                    reductions.set_cancellation_target(self.target);
                }
                self.built.push((input.n, input.rank));
                entry.insert(reductions)
            }
        };
        let shifts: Vec<_> = input
            .shifts
            .chunks_exact(4)
            .map(|v| FourMomentum::from([v[0].clone(), v[1].clone(), v[2].clone(), v[3].clone()]))
            .collect();
        let (n, width, lanes) = (input.n, ncoeff(input.rank), input.ids.len());
        let mut outcomes = Vec::with_capacity(lanes);
        for start in (0..lanes).step_by(GENERIC_CHUNK_LANES) {
            let end = (start + GENERIC_CHUNK_LANES).min(lanes);
            // Chunk-local lane ids (the position in the chunk): the bucket's
            // ids number each family's rows from zero, so two families of one
            // chunk share ids; the ladder's records are matched by these.
            let local: Vec<u64> = (0..(end - start) as u64).collect();
            let reduced = reductions.evaluate_native(
                &local,
                &shifts[start * n..end * n],
                &input.masses[start * n..end * n],
                &input.scales[start..end],
                &input.coefficients[start * width..end * width],
                Some(&input.s_matrix[start * n * n..end * n * n]),
            )?;
            // NinjaRS's cancellation ladder (checked mode, best-effort pass):
            // a lane it re-reduced and served is recorded with the carrier of
            // its last rung (the point records, as the fast engine's
            // rescue); in the best-effort pass a lane it refused is served
            // from its best value.
            let mut rescued: Vec<Option<(RescueCarrier, f64)>> = vec![None; end - start];
            let mut best: Vec<Option<[Complex<T>; 3]>> = vec![None; end - start];
            let mut rescued_vanishing: Vec<Option<(RescueCarrier, f64)>> = vec![None; end - start];
            let mut vanishing_bound: Vec<Option<[f64; 3]>> = vec![None; end - start];
            let mut zero_reason: Vec<Option<&'static str>> = vec![None; end - start];
            for record in reductions.take_ladder_records() {
                let Ok(row) = usize::try_from(record.id) else {
                    continue;
                };
                if row >= end - start {
                    continue;
                }
                if record.served && !record.rungs.is_empty() {
                    // One lane per epsilon sector: the highest carrier and the
                    // largest estimate of its sectors.
                    let carrier = rescue_carrier(record.precision_bits);
                    rescued[row] = Some(match rescued[row] {
                        Some((before, estimate)) => (
                            match (before, carrier) {
                                (RescueCarrier::Arbitrary(d), RescueCarrier::Arbitrary(e)) => {
                                    RescueCarrier::Arbitrary(d.max(e))
                                }
                                (RescueCarrier::Arbitrary(d), _) => RescueCarrier::Arbitrary(d),
                                _ => carrier,
                            },
                            estimate.max(record.estimate),
                        ),
                        None => (carrier, record.estimate),
                    });
                } else if !record.served
                    && record.sector == 0
                    && record.outcome == crate::LadderOutcome::BelowResolution
                {
                    // A vanishing lane (its value below the rung's resolution of
                    // its own terms: no relative accuracy can be stated, its
                    // absolute error is below the target times the base pass's
                    // rounding of its terms) is served at its rung value, not
                    // refused: a lane that cancels to zero by symmetry would
                    // otherwise fail at every carrier. Recorded as a rescue.
                    vanishing_bound[row] = below_resolution_bound(&record);
                    best[row] = record.best;
                    let carrier = rescue_carrier(record.precision_bits);
                    rescued_vanishing[row] = Some((carrier, record.estimate));
                } else if let Some(reason) = vanishing
                    && !record.served
                    && record.sector == 0
                    && consistent_with_zero(&record).is_some()
                {
                    // Refused by the fast rescue and every earlier carrier of
                    // the lane rescue, and here at the highest precision
                    // tried, with a best value within its own absolute bound
                    // of zero: returned, its accuracy not established.
                    best[row] = record.best;
                    zero_reason[row] = Some(reason);
                } else if !record.served && serve_best && record.sector == 0 {
                    // The engine's numerators live in epsilon sector 0 (the
                    // others are zero, `template`): its best value is the lane's.
                    best[row] = record.best;
                }
            }
            outcomes.extend(
                reduced
                    .into_iter()
                    .zip(rescued)
                    .zip(best)
                    .zip(rescued_vanishing.into_iter().zip(vanishing_bound))
                    .zip(zero_reason)
                    .map(
                        |((((lane, rescued), best), (vanishing, below)), zero)| match best {
                            Some(value) if lane.value.is_none() => Outcome {
                                status: "success".into(),
                                value: Some(value),
                                uv: None,
                                uncertified: vanishing
                                    .map(|_| UNCERTIFIED_BELOW_RESOLUTION)
                                    .or(zero),
                                // A lane below the resolution of its own terms at
                                // the ladder's highest rung carries that rung's
                                // bound where it is credible
                                // (`below_resolution_bound`); a lane served from
                                // its best value after a refusal carries none
                                // (`V2Output::uncertified_bounds`).
                                bound: vanishing.and(below),
                                rescued: vanishing,
                            },
                            _ => Outcome {
                                status: lane
                                    .status
                                    .strip_prefix("epsilon sector 0: ")
                                    .map_or(lane.status.clone(), str::to_owned),
                                value: lane.value.map(|v| [v.finite, v.single_pole, v.double_pole]),
                                uv: None,
                                rescued,
                                uncertified: None,
                                bound: None,
                            },
                        },
                    ),
            );
        }
        Ok(outcomes)
    }
}

enum Engines {
    Fast(Box<FastEngine>),
    Double(GenericEngine<f64>),
    DoubleDouble(GenericEngine<DoubleFloat>),
    Arbitrary(GenericEngine<Float>),
}

/// The v2 family reducer: true-rank buckets, cached masters and the
/// reduction-direction check. Master values are kept until
/// [`Self::clear_masters`]; call it once per batch of points.
pub struct V2Reducer {
    engines: Engines,
    precision_bits: u32,
    /// [`Self::set_unchecked`].
    unchecked: bool,
    /// [`Self::set_target`].
    target: f64,
    /// Seconds in the parallel region of a parallel reduction since the
    /// last [`Self::take_sliced_seconds`].
    sliced: f64,
}

impl V2Reducer {
    /// `engine` is `fast` (binary64 only) or `generic`. `cache_masters`
    /// applies to the fast engine; canonical master arguments are used
    /// either way.
    pub fn new(
        arithmetic: &str,
        precision: Option<u32>,
        engine: &str,
        cache_masters: bool,
    ) -> ExecutionResult<Self> {
        let (arithmetic, bits) = arithmetic_mode(arithmetic, precision)?;
        let engines = match (engine, arithmetic) {
            ("fast", Arithmetic::Double) => {
                Engines::Fast(Box::new(FastEngine::new(cache_masters)?))
            }
            ("fast", _) => return Err(error("fast engine supports only double arithmetic")),
            ("generic", Arithmetic::Double) => Engines::Double(GenericEngine::new(0_f64)),
            ("generic", Arithmetic::DoubleDouble) => {
                Engines::DoubleDouble(GenericEngine::new(DoubleFloat::from(0.0)))
            }
            ("generic", Arithmetic::Arbitrary) => {
                Engines::Arbitrary(GenericEngine::new(Float::with_val(bits, 0)))
            }
            _ => return Err(error("engine must be fast or generic")),
        };
        Ok(Self {
            engines,
            precision_bits: bits,
            unchecked: crate::reduction_policy::DEFAULT_UNCHECKED,
            target: crate::reduction_policy::DEFAULT_TARGET,
            sliced: 0.0,
        })
    }

    /// Wall seconds of the parallel regions of the parallel reductions since
    /// the last call (0 for serial reductions): the rest of a reduction
    /// call (bucketing, assembling its outputs) runs on one thread.
    pub fn take_sliced_seconds(&mut self) -> f64 {
        std::mem::take(&mut self.sliced)
    }

    /// The call's target accuracy (the user's `reduction_target`,
    /// `reduction_policy::DEFAULT_TARGET` by default): the fast engine's
    /// cancellation rescue re-reduces a lane whose measured error estimate
    /// exceeds `reduction_policy::rescue_lane_target(target)` (checked mode
    /// only; [`fast_options`]).
    pub fn set_target(&mut self, target: f64) {
        self.target = target;
        // One lane target for both engines: the fast engine's cancellation
        // rescue and the generic engines' cancellation ladder.
        let lane_target = crate::reduction_policy::rescue_lane_target(target);
        match &mut self.engines {
            Engines::Fast(engine) => {
                engine.lane_target = lane_target;
                if let Some(exact) = &mut engine.exact {
                    exact.set_cancellation_target(Some(lane_target));
                }
            }
            Engines::Double(engine) => engine.set_cancellation_target(Some(lane_target)),
            Engines::DoubleDouble(engine) => engine.set_cancellation_target(Some(lane_target)),
            Engines::Arbitrary(engine) => engine.set_cancellation_target(Some(lane_target)),
        }
    }

    /// The call's target accuracy ([`Self::set_target`]).
    pub fn target(&self) -> f64 {
        self.target
    }

    /// The reason under which the generic engines return a lane their
    /// ladder refuses but whose best value is consistent with zero within its
    /// own absolute bound (None: such lanes stay refused). pyAmpliCol's lane
    /// rescue sets it on its LAST carrier only, so that such a lane has been
    /// refused by the fast rescue and every earlier carrier first.
    pub fn set_vanishing(&mut self, reason: Option<&'static str>) {
        match &mut self.engines {
            Engines::Fast(engine) => {
                engine.vanishing = reason;
                if let Some(exact) = &mut engine.exact {
                    exact.vanishing = reason;
                }
            }
            Engines::Double(engine) => engine.vanishing = reason,
            Engines::DoubleDouble(engine) => engine.vanishing = reason,
            Engines::Arbitrary(engine) => engine.vanishing = reason,
        }
    }

    /// The generic engine's cancellation ladder: its lane target and whether
    /// its plans carry it (`None` for the fast engine). Tests.
    #[cfg(test)]
    pub(crate) fn ladder_state(&self) -> Option<(Option<f64>, bool)> {
        match &self.engines {
            Engines::Fast(_) => None,
            Engines::Double(e) => Some((e.target, e.ladder_on())),
            Engines::DoubleDouble(e) => Some((e.target, e.ladder_on())),
            Engines::Arbitrary(e) => Some((e.target, e.ladder_on())),
        }
    }

    /// pyAmpliCol's best-effort pass (a point no configured alternative
    /// accepted, evaluated again for its best value, `on_failure=
    /// "best-effort"`): the fast engine reduces unchecked, with its
    /// cancellation rescue only when [`RESCUE_IN_BEST_EFFORT`] is on (then a
    /// lane whose rescue misses the target is served from its result slot,
    /// [`fast_options_best_effort`]); the generic engines follow the same
    /// constant (`GenericEngine::set_best_effort`). Off (the default)
    /// everywhere else; the user's unchecked mode is unaffected.
    pub fn set_best_effort_pass(&mut self, on: bool) {
        match &mut self.engines {
            Engines::Fast(engine) => {
                engine.best_effort = on;
                if let Some(exact) = &mut engine.exact {
                    exact.set_best_effort(on);
                }
            }
            Engines::Double(engine) => engine.set_best_effort(on),
            Engines::DoubleDouble(engine) => engine.set_best_effort(on),
            Engines::Arbitrary(engine) => engine.set_best_effort(on),
        }
    }

    pub fn precision_bits(&self) -> u32 {
        self.precision_bits
    }

    /// The unchecked mode of the following reductions (m-lit lit-unchecked,
    /// off by default): the fast engine's zero stability thresholds
    /// ([`fast_options`]; its amplitudes are kept per mode) and no
    /// cancellation rescue. The generic engines (double-double, MPFR, and the
    /// binary64 lanes routed to them) run NinjaRS's cancellation ladder in
    /// the checked mode only (its stability test, measured cancellation and
    /// re-reduction in a higher precision, `GenericEngine::set_checked`); in
    /// the unchecked mode their plans carry neither, and their values are the
    /// generic reduction's bit for bit. Either way pyAmpliCol's stability
    /// checks, its rescue stack and the per-point fallback's guard check the
    /// values.
    pub fn set_unchecked(&mut self, unchecked: bool) {
        self.unchecked = unchecked;
        match &mut self.engines {
            Engines::Fast(engine) => {
                engine.unchecked = unchecked;
                if let Some(exact) = &mut engine.exact {
                    exact.set_checked(!unchecked);
                }
            }
            Engines::Double(engine) => engine.set_checked(!unchecked),
            Engines::DoubleDouble(engine) => engine.set_checked(!unchecked),
            Engines::Arbitrary(engine) => engine.set_checked(!unchecked),
        }
    }

    /// The unchecked mode of the following reductions.
    pub fn unchecked(&self) -> bool {
        self.unchecked
    }

    /// The point-level tracked-precision test of this reducer's lanes
    /// (`rusticol_core::loop_execution::v2::TrackedPrecision`): the
    /// arbitrary-precision generic engine's `Float` lanes carry the precision
    /// numerica tracked through the reduction, against NinjaRS's rule for
    /// its master integrals at the working precision
    /// ([`ninjars_symbolica::required_tracked_bits`]). `None` for binary64
    /// and double-double (fixed precision, nothing tracked) and in the
    /// unchecked mode (its values are served untested).
    pub fn tracked_precision(&self) -> Option<TrackedPrecision> {
        match &self.engines {
            Engines::Arbitrary(engine) if !self.unchecked => Some(tracked_rule(engine.precision())),
            _ => None,
        }
    }

    /// The tracked-precision test ([`Self::tracked_precision`]) of the
    /// direct outcomes of one point's [`Self::reduce`] (its successful
    /// lanes, every group): the point's failure, or None (also when the
    /// reducer takes no test). The Python reference path's per-point test;
    /// the executor sums its lanes itself.
    pub fn tracked_refusal<'a>(
        &self,
        batches: impl IntoIterator<Item = &'a ReductionBatch>,
    ) -> Option<String> {
        let rule = self.tracked_precision()?;
        let mut sums = TrackedSums::default();
        for batch in batches {
            let columns = batch.values.columns().max(1);
            let Data::Arbitrary(values) = batch.values.data() else {
                continue;
            };
            // The successful lanes only, as the executor sums them: a row
            // with a value whose status failed is not served.
            let succeeded: std::collections::HashSet<u64> = batch
                .statuses
                .iter()
                .filter(|(_, status)| status == "success")
                .map(|&(id, _)| id)
                .collect();
            for (id, lane) in batch.values.ids().iter().zip(values.chunks_exact(columns)) {
                if succeeded.contains(id) {
                    sums.add(lane, rule.working);
                }
            }
        }
        sums.refusal(rule)
    }

    /// Master requests of the fast engine since the last call; `None` for
    /// the generic engine.
    pub fn take_master_statistics(&mut self) -> Option<MasterStatistics> {
        match &mut self.engines {
            Engines::Fast(engine) => Some(engine.take_master_statistics()),
            _ => None,
        }
    }

    /// Lanes of the fast engine reduced by the generic binary64 engine since
    /// the last call because their inputs reach one of the fast path's
    /// absolute thresholds (module docs); 0 for the generic engines.
    pub fn take_exact_lanes(&mut self) -> u64 {
        match &mut self.engines {
            Engines::Fast(engine) => engine.take_exact_lanes(),
            _ => 0,
        }
    }

    /// Lanes the fast engine's cancellation rescue re-reduced since the
    /// last call (NinjaRS's `take_rescued_lanes`); 0 for the generic engines.
    pub fn take_rescued_lanes(&mut self) -> u64 {
        match &mut self.engines {
            Engines::Fast(engine) => engine.take_rescued_lanes(),
            _ => 0,
        }
    }

    /// The Symbolica template reductions per (propagators, rank) this
    /// reducer and its worker copies have built and keep (the generic
    /// engines', the fast engine's exact engine's): a parallel reduction
    /// lends the reducer's own to its workers, so this does not grow with
    /// the threads.
    pub fn built_templates(&self) -> usize {
        fn generic<T: Carrier>(engine: &GenericEngine<T>) -> usize
        where
            Complex<T>: Real + EvaluationDomain,
        {
            engine.reductions.len()
                + engine
                    .workers
                    .engines()
                    .map(|copy| copy.reductions.len())
                    .sum::<usize>()
        }
        match &self.engines {
            Engines::Fast(engine) => std::iter::once(engine.as_ref())
                .chain(engine.workers.engines())
                .filter_map(|e| e.exact.as_ref())
                .map(generic)
                .sum(),
            Engines::Double(engine) => generic(engine),
            Engines::DoubleDouble(engine) => generic(engine),
            Engines::Arbitrary(engine) => generic(engine),
        }
    }

    /// Number of distinct cached master rows.
    pub fn cached_masters(&self) -> usize {
        match &self.engines {
            Engines::Fast(engine) => engine.cached_masters(),
            _ => 0,
        }
    }

    pub fn clear_masters(&mut self) {
        if let Engines::Fast(engine) = &mut self.engines {
            engine.clear_masters();
        }
    }

    /// Drop the working state the copies of a parallel reduction keep
    /// between calls (their per-lane workspaces and local master rows,
    /// [`WORKER_RETAINED_BYTES`]); values are unchanged, the next call
    /// grows them again.
    pub fn release_workspaces(&mut self) {
        if let Engines::Fast(engine) = &mut self.engines {
            engine.release_workspaces();
        }
    }

    /// The carrier of the rescue-precision kinematics this reducer reads
    /// ([`Self::reduce_refined`]): the fast engine's cancellation rescue
    /// (NinjaRS `FastOptions::cancellation_rescue`), on in the checked mode
    /// only (`fast_options`), reads double-double, the lowest lane-rescue
    /// carrier above binary64
    /// (`rusticol_core::loop_execution::v2::rescue_carriers`); none in the
    /// unchecked mode and on the generic engines (their own rescue is not wired here).
    pub fn refinement_carrier(&self) -> Option<RescueCarrier> {
        match &self.engines {
            Engines::Fast(engine)
                if !self.unchecked || (engine.best_effort && RESCUE_IN_BEST_EFFORT) =>
            {
                super::v2_execution::rescue_carriers(self.precision_bits)
                    .first()
                    .copied()
            }
            _ => None,
        }
    }

    /// Reduce every lane of every group, then optionally every lane again in
    /// `options.check`'s frame with the same cached masters.
    pub fn reduce(
        &mut self,
        groups: &[FamilyGroup<'_>],
        options: ReduceOptions,
    ) -> ExecutionResult<V2Output> {
        self.reduce_refined(groups, None, options)
    }

    /// [`Self::reduce`] with the lanes' rescue-precision kinematics on
    /// demand ([`GroupRefinementSource`]): the fast engine's cancellation
    /// rescue asks for the lanes it flags (direct frame); every other value
    /// is [`Self::reduce`]'s bit for bit.
    pub fn reduce_refined(
        &mut self,
        groups: &[FamilyGroup<'_>],
        source: Option<&dyn GroupRefinementSource>,
        options: ReduceOptions,
    ) -> ExecutionResult<V2Output> {
        self.reduce_at(groups, None, source, options)
    }

    /// [`Self::reduce_refined`] with the point of every lane
    /// (`points[group][row]`), by which a parallel reduction cuts its
    /// slices (`crate::lane_slices`; the values do not depend on it). On a
    /// pool of more than one thread the lanes are reduced in parallel on
    /// that pool, on one engine per worker; on one thread, or called outside
    /// a pool, serially as always.
    pub fn reduce_at(
        &mut self,
        groups: &[FamilyGroup<'_>],
        points: Option<&[&[usize]]>,
        source: Option<&dyn GroupRefinementSource>,
        options: ReduceOptions,
    ) -> ExecutionResult<V2Output> {
        let rows: Vec<usize> = groups.iter().map(|g| g.coefficients.rows()).collect();
        let bits = self.precision_bits;
        self.dispatch(
            &rows,
            points,
            source,
            options,
            || {
                batch_lanes(groups, bits, |data| match data {
                    Data::Double(values) => Some(values.as_slice()),
                    _ => None,
                })
            },
            || {
                batch_lanes(groups, bits, |data| match data {
                    Data::DoubleDouble(values) => Some(values.as_slice()),
                    _ => None,
                })
            },
            || {
                batch_lanes(groups, bits, |data| match data {
                    Data::Arbitrary(values) => Some(values.as_slice()),
                    _ => None,
                })
            },
        )
    }

    /// [`Self::reduce_at`] on the lanes as typed slices ([`LaneViews`]):
    /// the same reduction without copying the lanes into batches first.
    pub fn reduce_views<T: ViewCarrier>(
        &mut self,
        groups: &[LaneViews<'_, T>],
        points: Option<&[&[usize]]>,
        source: Option<&dyn GroupRefinementSource>,
        options: ReduceOptions,
    ) -> ExecutionResult<V2Output> {
        let rows: Vec<usize> = groups.iter().map(|g| g.rows).collect();
        let ids: Vec<u64> = (0..rows.iter().copied().max().unwrap_or(0) as u64).collect();
        let ids = ids.as_slice();
        self.dispatch(
            &rows,
            points,
            source,
            options,
            || view_lanes(groups, ids, T::double),
            || view_lanes(groups, ids, T::double_double),
            || view_lanes(groups, ids, T::arbitrary),
        )
    }

    /// The reduction of a call's lanes on the reducer's engine, the lanes
    /// typed in its carrier by `double`, `double_double` or `arbitrary`
    /// (rows per group `rows`).
    #[allow(clippy::too_many_arguments)]
    fn dispatch<'a>(
        &mut self,
        rows: &[usize],
        points: Option<&[&[usize]]>,
        source: Option<&dyn GroupRefinementSource>,
        options: ReduceOptions,
        double: impl FnOnce() -> ExecutionResult<Vec<Lanes<'a, f64>>>,
        double_double: impl FnOnce() -> ExecutionResult<Vec<Lanes<'a, DoubleFloat>>>,
        arbitrary: impl FnOnce() -> ExecutionResult<Vec<Lanes<'a, Float>>>,
    ) -> ExecutionResult<V2Output> {
        if let Some(points) = points
            && (points.len() != rows.len() || rows.iter().zip(points).any(|(&r, p)| p.len() != r))
        {
            return Err(error("the lanes' points do not match the groups"));
        }
        let bits = self.precision_bits;
        match &mut self.engines {
            Engines::Fast(_) if options.masters != PoleSelection::BOTH => Err(error(
                "the fast engine keeps every master pole (it drops scaleless bubbles); \
                 select master poles with the generic engine",
            )),
            Engines::Fast(engine) => {
                engine.share_masters(lane_slices::workers());
                // A failed master row counts once per call (master_cache):
                // the call's engine calls and slices are one grouped call,
                // ended when `_call` is dropped.
                let _call = engine.masters.begin_call();
                let lanes = double()?;
                let before = engine.begin_call();
                let sliced = &mut self.sliced;
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(
                        engine.as_mut(),
                        &lanes,
                        options,
                        bits,
                        source,
                        points,
                        sliced,
                    )
                }));
                settle(outcome, || engine.discard_call(before))
            }
            Engines::Double(engine) => {
                engine.select(options.masters);
                engine.begin_call();
                let lanes = double()?;
                let sliced = &mut self.sliced;
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(engine, &lanes, options, bits, source, points, sliced)
                }));
                settle(outcome, || engine.discard_call())
            }
            Engines::DoubleDouble(engine) => {
                engine.select(options.masters);
                engine.begin_call();
                let lanes = double_double()?;
                let sliced = &mut self.sliced;
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(engine, &lanes, options, bits, source, points, sliced)
                }));
                settle(outcome, || engine.discard_call())
            }
            Engines::Arbitrary(engine) => {
                engine.select(options.masters);
                engine.begin_call();
                let lanes = arbitrary()?;
                let sliced = &mut self.sliced;
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run(engine, &lanes, options, bits, source, points, sliced)
                }));
                settle(outcome, || engine.discard_call())
            }
        }
    }
}

/// The end of a reduction call: its output, or, when it failed (an error
/// or a panic, resumed after), the call's state discarded first by
/// `discard` (review finding 3: what a failed call leaves behind is the
/// same at every worker count, and nothing of it reaches the next call).
fn settle(
    outcome: std::thread::Result<ExecutionResult<V2Output>>,
    discard: impl FnOnce(),
) -> ExecutionResult<V2Output> {
    match outcome {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(error)) => {
            discard();
            Err(error)
        }
        Err(panic) => {
            discard();
            std::panic::resume_unwind(panic)
        }
    }
}

/// One family's lanes as typed lane-major slices, as [`FamilyGroup`]'s
/// batches hold them (`shifts` `4n` per lane, `masses_squared` `n`,
/// `scales_squared` one, `s_matrix` `n²`, `coefficients`
/// `binomial(R+4, 4)`): what [`V2Reducer::reduce_views`] reduces without
/// copying (the executor's `FamilyLanes`).
pub struct LaneViews<'a, T> {
    pub propagators: usize,
    pub rows: usize,
    pub shifts: &'a [Complex<T>],
    pub masses_squared: &'a [Complex<T>],
    pub scales_squared: &'a [Complex<T>],
    pub s_matrix: &'a [Complex<T>],
    pub coefficients: &'a [Complex<T>],
}

/// A carrier of [`LaneViews`]: its slices as the reducer's carrier's, when
/// they are the same (else `None`: the call's carrier differs).
pub trait ViewCarrier: Sized {
    fn double(values: &[Complex<Self>]) -> Option<&[Complex<f64>]> {
        let _ = values;
        None
    }
    fn double_double(values: &[Complex<Self>]) -> Option<&[Complex<DoubleFloat>]> {
        let _ = values;
        None
    }
    fn arbitrary(values: &[Complex<Self>]) -> Option<&[Complex<Float>]> {
        let _ = values;
        None
    }
}

impl ViewCarrier for f64 {
    fn double(values: &[Complex<f64>]) -> Option<&[Complex<f64>]> {
        Some(values)
    }
}

impl ViewCarrier for DoubleFloat {
    fn double_double(values: &[Complex<DoubleFloat>]) -> Option<&[Complex<DoubleFloat>]> {
        Some(values)
    }
}

impl ViewCarrier for Float {
    fn arbitrary(values: &[Complex<Float>]) -> Option<&[Complex<Float>]> {
        Some(values)
    }
}

/// The typed lanes of `groups` in the carrier `cast` reads (the checks of
/// [`lanes`] on batches: one shape per group, the reducer's carrier).
fn view_lanes<'a, T, U>(
    groups: &[LaneViews<'a, T>],
    ids: &'a [u64],
    cast: impl Fn(&'a [Complex<T>]) -> Option<&'a [Complex<U>]>,
) -> ExecutionResult<Vec<Lanes<'a, U>>> {
    groups
        .iter()
        .map(|g| {
            let (n, rows) = (g.propagators, g.rows);
            if n == 0 {
                return Err(error("a family needs at least one propagator"));
            }
            let columns = g.coefficients.len() / rows.max(1);
            for (values, width) in [
                (g.shifts, 4 * n),
                (g.masses_squared, n),
                (g.scales_squared, 1),
                (g.s_matrix, n * n),
                (g.coefficients, columns),
            ] {
                if values.len() != shape(rows, width)? {
                    return Err(error("batch values do not match dimensions"));
                }
            }
            let typed =
                |values| cast(values).ok_or_else(|| error("batch arithmetic or precision differs"));
            Ok(Lanes {
                n,
                rank: tensor_rank(columns)?,
                ids: &ids[..rows],
                shifts: typed(g.shifts)?,
                masses: typed(g.masses_squared)?,
                scales: typed(g.scales_squared)?,
                s_matrix: typed(g.s_matrix)?,
                coefficients: typed(g.coefficients)?,
            })
        })
        .collect()
}

/// The typed lanes of batch groups (`values`: the batch's slice in the
/// reducer's carrier).
fn batch_lanes<'a, T>(
    groups: &[FamilyGroup<'a>],
    bits: u32,
    values: impl Fn(&'a Data) -> Option<&'a [Complex<T>]>,
) -> ExecutionResult<Vec<Lanes<'a, T>>> {
    groups
        .iter()
        .map(|g| lanes(g, bits, |b| values(b.data())))
        .collect()
}

fn run<T: BatchCarrier + Send + Sync, E: BucketEngine<T>>(
    engine: &mut E,
    groups: &[Lanes<'_, T>],
    options: ReduceOptions,
    bits: u32,
    source: Option<&dyn GroupRefinementSource>,
    points: Option<&[&[usize]]>,
    sliced: &mut f64,
) -> ExecutionResult<V2Output> {
    let workers = lane_slices::workers();
    let buckets = if workers > 1 {
        buckets_in_parallel(groups)?
    } else {
        buckets(groups)?
    };
    let lanes =
        buckets.values().map(Vec::len).sum::<usize>() * (1 + usize::from(options.check.is_some()));
    let (direct, check) = if workers > 1 && lanes > 1 {
        // The direct and the check's frames in one parallel region.
        let frames: Vec<Option<ReductionFrame>> = std::iter::once(None)
            .chain(options.check.map(Some))
            .collect();
        let start = std::time::Instant::now();
        let reduced = reduce_sliced(
            engine,
            groups,
            &buckets,
            &frames,
            options.poles,
            source,
            points,
            workers,
        );
        *sliced += start.elapsed().as_secs_f64();
        // A failed call's error or panic is the serial reduction's
        // (`reduce_sliced`); its state is discarded by the caller (`settle`).
        let mut reduced = reduced?.into_iter();
        let direct = reduced
            .next()
            .ok_or_else(|| error("the direct frame was not reduced"))?;
        (direct, reduced.next())
    } else {
        let direct = reduce_groups(engine, groups, &buckets, None, options.poles, source)?;
        let check = options
            .check
            .map(|frame| reduce_groups(engine, groups, &buckets, Some(frame), options.poles, None))
            .transpose()?;
        (direct, check)
    };
    let rescued = direct
        .iter()
        .enumerate()
        .flat_map(|(group, rows)| {
            rows.iter().enumerate().filter_map(move |(row, outcome)| {
                outcome
                    .as_ref()
                    .and_then(|o| o.rescued)
                    .map(|(carrier, estimate)| (group, row, carrier, estimate))
            })
        })
        .collect();
    let mut uncertified: Vec<(usize, usize, &'static str)> = Vec::new();
    // Per uncertified lane its bound, the largest over the frames; None once
    // a frame served it uncertified without one.
    let mut bounds: BTreeMap<(usize, usize), Option<[f64; 3]>> = BTreeMap::new();
    for frame in std::iter::once(&direct).chain(check.as_ref()) {
        for (group, rows) in frame.iter().enumerate() {
            for (row, outcome) in rows.iter().enumerate() {
                let Some(outcome) = outcome.as_ref() else {
                    continue;
                };
                let Some(reason) = outcome.uncertified else {
                    continue;
                };
                if !uncertified.iter().any(|&(g, r, _)| (g, r) == (group, row)) {
                    uncertified.push((group, row, reason));
                }
                let entry = bounds.entry((group, row)).or_insert(Some([0.0; 3]));
                *entry = match (*entry, outcome.bound) {
                    (Some(a), Some(b)) => Some([a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]),
                    _ => None,
                };
            }
        }
    }
    let uncertified_bounds = bounds
        .into_iter()
        .filter_map(|((group, row), bound)| bound.map(|b| (group, row, b)))
        .collect();
    let output = |outcomes| {
        if workers > 1 {
            output_batches_in_parallel(groups, outcomes, options.poles, bits)
        } else {
            output_batches(groups, outcomes, options.poles, bits)
        }
    };
    Ok(V2Output {
        direct: output(direct)?,
        check: check.map(output).transpose()?,
        rescued,
        uncertified,
        uncertified_bounds,
    })
}

fn lanes<'a, T>(
    group: &FamilyGroup<'a>,
    bits: u32,
    values: impl Fn(&'a Batch) -> Option<&'a [Complex<T>]>,
) -> ExecutionResult<Lanes<'a, T>> {
    let n = group.propagators;
    if n == 0 {
        return Err(error("a family needs at least one propagator"));
    }
    let batches = [
        group.shifts,
        group.masses_squared,
        group.scales_squared,
        group.s_matrix,
    ];
    for batch in batches {
        group.coefficients.same_rows(batch)?;
    }
    for (batch, columns) in batches.iter().zip([4 * n, n, 1, n * n]) {
        if batch.columns() != columns {
            return Err(error("family batch dimensions differ"));
        }
    }
    if group.coefficients.precision_bits() != bits {
        return Err(error("batch arithmetic or precision differs"));
    }
    let typed = |batch: &'a Batch| {
        values(batch).ok_or_else(|| error("batch arithmetic or precision differs"))
    };
    Ok(Lanes {
        n,
        rank: tensor_rank(group.coefficients.columns())?,
        ids: group.coefficients.ids(),
        shifts: typed(group.shifts)?,
        masses: typed(group.masses_squared)?,
        scales: typed(group.scales_squared)?,
        s_matrix: typed(group.s_matrix)?,
        coefficients: typed(group.coefficients)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The call's target and the checks switch reach NinjaRS's options: the
    /// checked mode rescues at `target / RESCUE_SAFETY`, the unchecked mode
    /// has no rescue, the best-effort pass rescues at the target with zero
    /// stability thresholds; the reducer's `set_target` and
    /// `set_best_effort_pass` reach its fast engine, and its refinement
    /// carrier follows the switch.
    #[test]
    fn the_target_and_the_switch_reach_the_fast_engine_options() {
        let lane = crate::reduction_policy::rescue_lane_target(1e-6);
        assert_eq!(lane, 1e-6 / crate::reduction_policy::RESCUE_SAFETY);
        let checked = fast_options_at(false, lane);
        assert!(checked.cancellation_rescue);
        assert_eq!(checked.rescue_target, Some(lane));
        let unchecked = fast_options_at(true, lane);
        assert!(!unchecked.cancellation_rescue);
        assert_eq!(unchecked.rescue_target, None);
        assert_eq!(unchecked.stability_threshold, 0.0);
        let best = fast_options_best_effort(lane);
        assert_eq!(best.cancellation_rescue, RESCUE_IN_BEST_EFFORT);
        assert_eq!(best.rescue_target, RESCUE_IN_BEST_EFFORT.then_some(lane));
        assert_eq!(
            (best.stability_threshold, best.relative_tolerance),
            (0.0, 0.0)
        );
        let mut reducer = V2Reducer::new("double", None, "fast", true).unwrap();
        reducer.set_target(1e-6);
        let Engines::Fast(engine) = &reducer.engines else {
            panic!("the fast engine");
        };
        assert_eq!(engine.lane_target, lane);
        assert_eq!(
            reducer.refinement_carrier(),
            Some(RescueCarrier::DoubleDouble)
        );
        reducer.set_unchecked(true);
        assert_eq!(reducer.refinement_carrier(), None);
        reducer.set_best_effort_pass(true);
        let Engines::Fast(engine) = &reducer.engines else {
            panic!("the fast engine");
        };
        assert!(engine.best_effort);
        assert_eq!(
            reducer.refinement_carrier(),
            RESCUE_IN_BEST_EFFORT.then_some(RescueCarrier::DoubleDouble)
        );
        let generic = V2Reducer::new("double-double", None, "generic", true).unwrap();
        assert_eq!(generic.refinement_carrier(), None);
    }

    /// Lanes ordered by point: stable, every label (any `usize`) is only
    /// compared, and the cost follows the lanes, not the labels' values
    /// (review finding 1). The timings of long batches are printed
    /// (`--nocapture`): about linear in the lanes.
    #[test]
    fn lanes_by_point_are_stable_for_any_label() {
        let labels: [&[usize]; 2] = [&[usize::MAX, 3, usize::MAX, 0], &[3, usize::MAX - 1]];
        let members = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (0, 3)];
        let (ordered, affinity) = by_point(&members, &labels);
        assert_eq!(ordered, [(0, 3), (0, 1), (1, 0), (1, 1), (0, 0), (0, 2)]);
        assert_eq!(affinity, [0, 3, 3, usize::MAX - 1, usize::MAX, usize::MAX]);
        // Long batches whose points start far from zero (the executor's
        // absolute positions), in point-major groups as the executor lays
        // them out.
        for lanes in [1usize << 16, 1 << 18, 1 << 20, 1 << 22] {
            let groups = 64;
            let per = lanes / groups;
            let points: Vec<Vec<usize>> = (0..groups)
                .map(|_| (0..per).map(|row| (1usize << 40) + row / 16).collect())
                .collect();
            let views: Vec<&[usize]> = points.iter().map(Vec::as_slice).collect();
            let members: Vec<(usize, usize)> = (0..groups)
                .flat_map(|g| (0..per).map(move |row| (g, row)))
                .collect();
            let start = std::time::Instant::now();
            let (ordered, affinity) = by_point(&members, &views);
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(ordered.len(), lanes);
            assert!(affinity.windows(2).all(|w| w[0] <= w[1]));
            eprintln!(
                "by_point: {lanes} lanes {:.2} ms ({:.1} ns per lane)",
                seconds * 1e3,
                seconds * 1e9 / lanes as f64
            );
        }
    }

    #[test]
    fn true_and_declared_ranks() {
        let rank = 3;
        let coefficients: Vec<_> = (0..ncoeff(rank))
            .map(|k| Complex::new(k as f64 - 7.0, 0.5 * k as f64))
            .collect();
        assert_eq!(true_rank(&coefficients, rank), 3);
        let mut lower = coefficients.clone();
        lower[block_offset(3)..].fill(Complex::new(0., 0.));
        assert_eq!(true_rank(&lower, rank), 2);
        assert_eq!(tensor_rank(ncoeff(4)).unwrap(), 4);
        assert!(tensor_rank(7).is_err());
    }

    /// A 256-bit generic engine of tadpole lanes `∫ c / (q² - m²)`.
    /// The generic engine builds and evaluates Symbolica expressions: like
    /// every production caller (the executor's worker threads, a routed
    /// binary64 lane), a test driving it directly holds pyAmpliCol's library
    /// key on its thread. Without it and without `SYMBOLICA_LICENSE`,
    /// Symbolica's restricted mode admits one thread per user, so two such
    /// tests on parallel test threads aborted the test binary (SIGABRT).
    fn tadpoles(masses: &[Float], scale: &Float) -> (GenericEngine<Float>, BucketInput<Float>) {
        let zero = Float::with_val(256, 0);
        let complex = |x: &Float| Complex::new(x.clone(), zero.clone());
        let lanes = masses.len();
        let engine = GenericEngine::new(zero.clone());
        let input = BucketInput {
            n: 1,
            rank: 0,
            ids: (0..lanes as u64).collect(),
            shifts: vec![complex(&zero); 4 * lanes],
            masses: masses.iter().map(complex).collect(),
            scales: vec![complex(scale); lanes],
            s_matrix: vec![complex(&zero); lanes],
            coefficients: vec![complex(&Float::with_val(256, 1)); lanes],
            origins: Vec::new(),
        };
        (engine, input)
    }

    /// Bubble lanes (`n = 2`) of rank `rank` in runs of consecutive lanes
    /// with identical kinematics (`runs[k]` lanes at point `k`), each lane
    /// with its own coefficients; with `lowered`, the top-degree
    /// coefficients of lane 1 are zero.
    fn bubble_runs(runs: &[usize], rank: usize, lowered: bool) -> BucketInput<f64> {
        let n = 2;
        let c = |x: f64| Complex::new(x, 0.0);
        let points: Vec<usize> = runs
            .iter()
            .enumerate()
            .flat_map(|(point, &lanes)| std::iter::repeat_n(point, lanes))
            .collect();
        let lanes = points.len();
        let width = ncoeff(rank);
        let mut coefficients: Vec<Complex<f64>> = (0..lanes * width)
            .map(|k| Complex::new(1.0 + (k % 7) as f64 * 0.25, -0.125 * (k % 3) as f64))
            .collect();
        if lowered {
            coefficients[width + block_offset(rank)..2 * width].fill(c(0.0));
        }
        BucketInput {
            n,
            rank,
            ids: (0..lanes as u64).collect(),
            shifts: points
                .iter()
                .flat_map(|&p| {
                    (0..n).flat_map(move |i| {
                        [0.0, 0.0, 0.0, 250.0 * i as f64 + 3.0 * p as f64]
                            .into_iter()
                            .map(c)
                    })
                })
                .collect(),
            masses: points
                .iter()
                .flat_map(|&p| (0..n).map(move |i| c(29929.0 + 7.0 * (2 * p + i) as f64)))
                .collect(),
            scales: vec![c(1.0e6); lanes],
            s_matrix: vec![c(0.0); lanes * n * n],
            coefficients,
            origins: Vec::new(),
        }
    }

    /// A fast engine's calls of a bucket: at most the chunk's lanes, cut
    /// between runs of identical kinematics unless one run fills the chunk.
    #[test]
    fn fast_chunks_cut_between_runs_of_identical_kinematics() {
        let input = bubble_runs(&[3, 3, 1, 6, 2], 1, false);
        assert_eq!(fast_chunks(&input, 5), [0..3, 3..7, 7..12, 12..15]);
        assert_eq!(
            fast_chunks(&input, 1),
            (0..15).map(|l| l..l + 1).collect::<Vec<_>>()
        );
        assert_eq!(fast_chunks(&input, 15), [0..15]);
        assert_eq!(fast_chunks(&input, 7), [0..7, 7..13, 13..15]);
        assert!(fast_chunks(&bubble_runs(&[], 1, false), 5).is_empty());
    }

    /// The fast engine's grouped call on coefficients read in place
    /// (`TensorView`, one kinematic row per run of identical lanes) gives
    /// bitwise the statuses and values of NinjaRS's per-lane call on an owned
    /// `TensorNumerator`, at a rank below n+2 and at the declared rank n+2,
    /// with and without a lane of a lower rank there, checked and unchecked,
    /// in one call and in run-cut chunks.
    #[test]
    fn grouped_view_matches_the_owned_numerator() {
        for (rank, lowered) in [(1, false), (3, false), (4, false), (4, true)] {
            for unchecked in [true, false] {
                let input = bubble_runs(&[3, 1, 5, 2], rank, lowered);
                let (n, lanes) = (input.n, input.ids.len());
                let target = crate::reduction_policy::rescue_lane_target(
                    crate::reduction_policy::DEFAULT_TARGET,
                );
                let mut amplitude =
                    FastAmplitude::new(n, rank, fast_options_at(unchecked, target)).unwrap();
                let mut numerator = TensorNumerator::new(rank, 0);
                let coefficients: Vec<C64> = input
                    .coefficients
                    .iter()
                    .map(|z| C64::new(z.re, z.im))
                    .collect();
                numerator.set_coefficients(lanes, &coefficients).unwrap();
                let shifts: Vec<RMom> = input
                    .shifts
                    .chunks_exact(4)
                    .map(|v| [v[0].re, v[1].re, v[2].re, v[3].re])
                    .collect();
                let masses: Vec<C64> = input.masses.iter().map(|z| C64::new(z.re, z.im)).collect();
                let scales: Vec<f64> = input.scales.iter().map(|z| z.re).collect();
                let s_matrix: Vec<f64> = input.s_matrix.iter().map(|z| z.re).collect();
                let mut masters = MasterCache::new(OneLoopNativeMasters::new().unwrap(), true);
                let mut results = vec![FastResult::default(); lanes];
                let mut statuses = vec![FastStatus::NotEvaluated; lanes];
                amplitude
                    .evaluate(
                        &ninjars::fast::FastInput {
                            lanes,
                            shifts: &shifts,
                            masses_squared: &masses,
                            scales_squared: &scales,
                            s_matrix: Some(&s_matrix),
                        },
                        &mut numerator,
                        &mut masters,
                        &mut results,
                        &mut statuses,
                    )
                    .unwrap();
                assert!(statuses.iter().all(|s| *s == FastStatus::Success));
                for chunk in [usize::MAX, 4] {
                    let mut engine = FastEngine::new(true).unwrap();
                    engine.unchecked = unchecked;
                    engine.chunk_lanes = chunk;
                    let outcomes = engine.reduce(&input, None).unwrap();
                    assert_eq!(engine.exact_lanes, 0);
                    assert_eq!(engine.amplitudes.len(), 1);
                    for lane in 0..lanes {
                        let at = format!(
                            "rank {rank} lowered {lowered} unchecked {unchecked} chunk {chunk} lane {lane}"
                        );
                        let expected = (statuses[lane] == FastStatus::Success)
                            .then(|| results[lane].laurent.map(|z| Complex::new(z.re, z.im)));
                        let value = outcomes[lane]
                            .value
                            .as_ref()
                            .map(|v| v.clone().map(|z| (z.re.to_bits(), z.im.to_bits())));
                        let expected =
                            expected.map(|v| v.map(|z| (z.re.to_bits(), z.im.to_bits())));
                        assert_eq!(value, expected, "{at}");
                    }
                }
            }
        }
    }

    /// A bucket reduced in calls of `FAST_CHUNK_LANES` lanes gives the values
    /// of one call bitwise: tadpoles and massive bubbles of distinct masses
    /// and shifts, lanes of different calls sharing their masters.
    #[test]
    fn fast_chunks_leave_values_unchanged() {
        for n in [1usize, 2] {
            let lanes = FAST_CHUNK_LANES + 3;
            let input = |masses: &[f64]| {
                let lanes = masses.len() / n;
                let c = |x: f64| Complex::new(x, 0.0);
                BucketInput {
                    n,
                    rank: 1,
                    ids: (0..lanes as u64).collect(),
                    shifts: (0..lanes)
                        .flat_map(|lane| {
                            (0..n).flat_map(move |i| {
                                [0.0, 0.0, 0.0, 250.0 * i as f64 + lane as f64]
                                    .into_iter()
                                    .map(c)
                            })
                        })
                        .collect(),
                    masses: masses.iter().map(|&m| c(m)).collect(),
                    scales: vec![c(1.0e6); lanes],
                    s_matrix: vec![c(0.0); lanes * n * n],
                    coefficients: vec![c(1.0); lanes * ncoeff(1)],
                    origins: Vec::new(),
                }
            };
            let masses: Vec<f64> = (0..lanes * n)
                .map(|k| 29929.0 + 7.0 * (k % 700) as f64)
                .collect();
            let mut engine = FastEngine::new(true).unwrap();
            let chunked = engine.reduce(&input(&masses), None).unwrap();
            let mut whole = FastEngine::new(true).unwrap();
            whole.chunk_lanes = usize::MAX;
            let one = whole.reduce(&input(&masses), None).unwrap();
            assert_eq!(chunked.len(), lanes);
            for lane in 0..lanes {
                assert_eq!(one[lane].status, chunked[lane].status, "n {n} lane {lane}");
                assert_eq!(one[lane].value, chunked[lane].value, "n {n} lane {lane}");
            }
        }
    }

    /// A copy's workspaces and local master rows kept between calls
    /// (`release`, below the bound) leave every outcome unchanged, in one
    /// call and in chunks reading the input in place; beyond the bound, or
    /// on `release_all`, everything goes.
    #[test]
    fn kept_workspaces_leave_values_unchanged() {
        let n = 2;
        let lanes = FAST_CHUNK_LANES + 5;
        let c = |x: f64| Complex::new(x, 0.0);
        let input = BucketInput {
            n,
            rank: 1,
            ids: (0..lanes as u64).collect(),
            shifts: (0..lanes)
                .flat_map(|lane| {
                    (0..n).flat_map(move |i| {
                        [0.0, 0.0, 0.0, 250.0 * i as f64 + lane as f64]
                            .into_iter()
                            .map(c)
                    })
                })
                .collect(),
            masses: (0..lanes * n)
                .map(|k| c(29929.0 + 7.0 * (k % 700) as f64))
                .collect(),
            scales: vec![c(1.0e6); lanes],
            s_matrix: vec![c(0.0); lanes * n * n],
            coefficients: (0..lanes * ncoeff(1))
                .map(|k| Complex::new(1.0 + (k % 5) as f64, -0.5 * (k % 3) as f64))
                .collect(),
            origins: Vec::new(),
        };
        let outcomes = |o: &[Outcome<f64>]| -> Vec<String> {
            o.iter()
                .map(|o| format!("{} {:?} {:?}", o.status, o.value, o.uv))
                .collect()
        };
        let mut fresh = FastEngine::new(true).unwrap();
        let expected = outcomes(&fresh.reduce(&input, None).unwrap());
        let mut engine = FastEngine::new(true).unwrap();
        let first = outcomes(&engine.reduce(&input, None).unwrap());
        engine.release();
        assert!(!engine.amplitudes.is_empty() && engine.masters.len() > 0);
        let again = outcomes(&engine.reduce(&input, None).unwrap());
        assert_eq!(first, expected);
        assert_eq!(again, expected);
        engine.release_all();
        assert!(engine.amplitudes.is_empty() && engine.masters.is_empty());
        assert!(engine.amplitude_lanes.is_empty() && engine.results.capacity() == 0);
        // Beyond the bound a release drops everything.
        engine.reduce(&input, None).unwrap();
        engine
            .amplitude_lanes
            .values_mut()
            .for_each(|l| *l = WORKER_RETAINED_BYTES);
        engine.release();
        assert!(engine.amplitudes.is_empty() && engine.masters.is_empty());
        assert_eq!(outcomes(&engine.reduce(&input, None).unwrap()), expected);
    }

    /// One lane target for both NinjaRS engines: the call's target reaches
    /// the fast engine's cancellation rescue and the generic engines'
    /// cancellation ladder as the same number (from construction on); the
    /// ladder runs in the checked mode and in the best-effort pass only.
    #[test]
    fn one_lane_target_and_one_switch_for_both_engines() {
        use crate::reduction_policy::{DEFAULT_TARGET, rescue_lane_target};
        // The switch is explicit: NinjaRS's own default of the rescue does
        // not decide pyAmpliCol's checked mode.
        assert!(
            fast_options(false).cancellation_rescue,
            "checked: rescue on"
        );
        assert!(
            !fast_options(true).cancellation_rescue,
            "unchecked: rescue off"
        );
        assert!(fast_options_at(false, 1e-8).cancellation_rescue);
        assert_eq!(fast_options_at(false, 1e-8).rescue_target, Some(1e-8));
        assert!(!fast_options_at(true, 1e-8).cancellation_rescue);
        assert!(crate::facade_options().cancellation_rescue, "legacy facade");
        let mut fast = V2Reducer::new("double", None, "fast", true).unwrap();
        let Engines::Fast(engine) = &fast.engines else {
            panic!("fast engine")
        };
        assert_eq!(engine.lane_target, rescue_lane_target(DEFAULT_TARGET));
        fast.set_target(1e-3);
        let Engines::Fast(engine) = &fast.engines else {
            panic!("fast engine")
        };
        assert_eq!(engine.lane_target, rescue_lane_target(1e-3));
        for (arithmetic, digits) in [
            ("double", None),
            ("double-double", None),
            ("arbitrary", Some(40)),
        ] {
            let mut reducer = V2Reducer::new(arithmetic, digits, "generic", true).unwrap();
            let state = |reducer: &V2Reducer| match &reducer.engines {
                Engines::Double(e) => (e.target, e.ladder_on()),
                Engines::DoubleDouble(e) => (e.target, e.ladder_on()),
                Engines::Arbitrary(e) => (e.target, e.ladder_on()),
                Engines::Fast(_) => panic!("generic engine"),
            };
            let default = Some(rescue_lane_target(DEFAULT_TARGET));
            assert_eq!(state(&reducer), (default, true), "{arithmetic}");
            reducer.set_target(1e-3);
            assert_eq!(
                state(&reducer),
                (Some(rescue_lane_target(1e-3)), true),
                "{arithmetic}"
            );
            reducer.set_unchecked(true);
            assert!(!state(&reducer).1, "{arithmetic}: no ladder unchecked");
            reducer.set_best_effort_pass(true);
            assert_eq!(
                state(&reducer).1,
                RESCUE_IN_BEST_EFFORT,
                "{arithmetic}: the best-effort pass follows the fast engine's"
            );
            reducer.set_best_effort_pass(false);
            assert!(!state(&reducer).1, "{arithmetic}");
        }
    }

    /// The best-effort pass serves each refused lane its OWN best value:
    /// two lanes of different families that share the row id 0 in one
    /// generic chunk (tadpoles of distinct masses), refused by the ladder at
    /// a target no rung meets, come back with their own values (those of
    /// the checked reduction at the default target, which serves them).
    #[test]
    fn best_effort_serves_each_lane_its_own_best_value() {
        let _unlock = pyamplicol::unlock(); // `tadpoles`
        let scale = Float::with_val(256, 1_000_000);
        let masses = [Float::with_val(256, 29929), Float::with_val(256, 8315)];
        let (mut checked, input) = tadpoles(&masses, &scale);
        let expected = checked.reduce(&input, None).unwrap();
        assert!(expected.iter().all(|o| o.status == "success"));
        let (mut engine, mut shared) = tadpoles(&masses, &scale);
        shared.ids = vec![0, 0];
        engine.set_checked(false);
        engine.set_best_effort(true);
        engine.set_cancellation_target(Some(1e-320));
        let served = engine.reduce(&shared, None).unwrap();
        use symbolica::domains::float::RealLike;
        let finite = |o: &Outcome<Float>| o.value.as_ref().expect("a value")[0].re.clone();
        let relative =
            |x: &Float, y: &Float| (x.clone() - y.clone()).to_f64().abs() / y.to_f64().abs();
        let (a, b) = (finite(&expected[0]), finite(&expected[1]));
        assert!(relative(&a, &b) > 1e-3, "distinct values");
        for (lane, want) in [(0, a), (1, b)] {
            if RESCUE_IN_BEST_EFFORT {
                assert_eq!(served[lane].status, "success", "lane {lane}");
                let got = finite(&served[lane]);
                assert!(
                    relative(&got, &want) <= 1e-60,
                    "lane {lane}: {got} vs its own {want}"
                );
            }
        }
    }

    /// One bubble lane through the reducer (shifts 0 and (1,0,0,0), squared
    /// masses 4, mu^2 = 1, poles none) with the rank-1 numerator
    /// `c0 + c1 q0`, in the reducer's carrier `T`: its status, whether it was
    /// served without accuracy evidence (`V2Output::uncertified`), the
    /// estimate of a rescue within the reduction, and its finite part.
    fn bubble<T: BatchCarrier>(
        reducer: &mut V2Reducer,
        zero: T,
        c0: Complex<T>,
        c1: T,
        finite: impl Fn(&super::super::batch::Data) -> Complex<f64>,
    ) -> (String, bool, Option<f64>, Option<Complex<f64>>)
    where
        T: From<f64> + Clone,
    {
        let _unlock = pyamplicol::unlock(); // generic engine
        let bits = reducer.precision_bits();
        let c = |x: f64| Complex::new(T::from(x), zero.clone());
        let batch = |values: Vec<Complex<T>>, columns| {
            Batch::typed(values, vec![0], columns, bits).unwrap()
        };
        let mut shifts = vec![c(0.0); 8];
        shifts[4] = c(1.0);
        let shifts = batch(shifts, 8);
        let masses = batch(vec![c(4.0), c(4.0)], 2);
        let scales = batch(vec![c(1.0)], 1);
        let s_matrix = batch(vec![c(0.0), c(1.0), c(1.0), c(0.0)], 4);
        let mut numerator = vec![c(0.0); ncoeff(1)];
        numerator[0] = c0;
        numerator[1] = Complex::new(c1, zero.clone());
        let coefficients = batch(numerator, ncoeff(1));
        let group = FamilyGroup {
            propagators: 2,
            shifts: &shifts,
            masses_squared: &masses,
            scales_squared: &scales,
            s_matrix: &s_matrix,
            coefficients: &coefficients,
        };
        let options = ReduceOptions {
            poles: Poles::None,
            ..ReduceOptions::default()
        };
        let output = reducer.reduce(&[group], options).unwrap();
        let status = output.direct[0].statuses()[0].1.clone();
        let uncertified = output.uncertified.iter().any(|&(g, r, _)| (g, r) == (0, 0));
        let estimate = output
            .rescued
            .iter()
            .find(|r| (r.0, r.1) == (0, 0))
            .map(|r| r.3);
        let value =
            (status == "success").then(|| finite(output.direct[0].values().unwrap().data()));
        (status, uncertified, estimate, value)
    }

    fn dd_finite(data: &super::super::batch::Data) -> Complex<f64> {
        use symbolica::domains::float::RealLike;
        match data {
            super::super::batch::Data::DoubleDouble(v) => {
                Complex::new(v[0].re.to_f64(), v[0].im.to_f64())
            }
            _ => panic!("a double-double batch"),
        }
    }

    /// The external review's lane: `N = 2^k (1 + 2 q0) + i` on the bubble
    /// above, whose 2^k part integrates to zero by symmetry (the integral is
    /// that of `N = i` for every k), its terms cancelling by 2^k. Never a
    /// certified success with a wrong value: either a success equal to the
    /// `N = i` lane's value (k = 360: the ladder climbs and meets the target),
    /// or served without accuracy evidence or refused (k = 800: below the
    /// resolution of every rung).
    #[test]
    fn a_lane_below_every_rung_is_never_a_certified_success() {
        let dd = |x: f64| DoubleFloat::from(x);
        let mut reducer = V2Reducer::new("double-double", None, "generic", true).unwrap();
        let (status, _, _, reference) = bubble(
            &mut reducer,
            dd(0.0),
            Complex::new(dd(0.0), dd(1.0)),
            dd(0.0),
            dd_finite,
        );
        assert_eq!(status, "success");
        let reference = reference.unwrap();
        for k in [360, 800] {
            let mut reducer = V2Reducer::new("double-double", None, "generic", true).unwrap();
            let big = dd(2f64.powi(k));
            let (status, uncertified, _, value) = bubble(
                &mut reducer,
                dd(0.0),
                Complex::new(big.clone(), dd(1.0)),
                big.clone() + big,
                dd_finite,
            );
            if status == "success" && !uncertified {
                let value = value.unwrap();
                let error =
                    ((value.re - reference.re).powi(2) + (value.im - reference.im).powi(2)).sqrt();
                let size = (reference.re.powi(2) + reference.im.powi(2)).sqrt();
                assert!(
                    error <= 1e-12 * size,
                    "k {k}: certified success {value:?} against {reference:?}"
                );
            }
        }
    }

    /// The vanishing rule of the lane rescue's last carrier
    /// (`V2Reducer::set_vanishing`): a lane zero by symmetry (`N = 1 + 2 q0`
    /// on the bubble above, whose integral is exactly 0), refused by the
    /// ladder, is returned with the uncertified reason when the rule is on,
    /// and never a certified success when it is off; a refused lane whose
    /// best value is NOT consistent with zero (`N = 1` at a lane target no
    /// rung meets) stays refused with the rule on.
    #[test]
    fn a_vanishing_lane_is_returned_uncertified_and_a_refused_one_stays_refused() {
        let dd = |x: f64| DoubleFloat::from(x);
        let mut off = V2Reducer::new("double-double", None, "generic", true).unwrap();
        let (status, uncertified, _, _) = bubble(
            &mut off,
            dd(0.0),
            Complex::new(dd(1.0), dd(0.0)),
            dd(2.0),
            dd_finite,
        );
        assert!(
            status != "success" || uncertified,
            "rule off: {status} certified"
        );
        let mut on = V2Reducer::new("double-double", None, "generic", true).unwrap();
        on.set_vanishing(Some(UNCERTIFIED_VANISHING_DD));
        let (status, uncertified, _, value) = bubble(
            &mut on,
            dd(0.0),
            Complex::new(dd(1.0), dd(0.0)),
            dd(2.0),
            dd_finite,
        );
        assert_eq!(status, "success");
        assert!(uncertified, "returned without its uncertified reason");
        let value = value.unwrap();
        assert!(value.re.hypot(value.im) < 1e-20, "{value:?}");
        let mut refused = V2Reducer::new("double-double", None, "generic", true).unwrap();
        refused.set_vanishing(Some(UNCERTIFIED_VANISHING_DD));
        refused.set_target(1e-40 * crate::reduction_policy::RESCUE_SAFETY);
        let (status, uncertified, _, _) = bubble(
            &mut refused,
            dd(0.0),
            Complex::new(dd(1.0), dd(0.0)),
            dd(0.0),
            dd_finite,
        );
        assert!(
            status != "success" && !uncertified,
            "a non-vanishing lane served: {status}"
        );
    }

    /// The ordinary scalar bubble (`N = 1`) in binary64 at a lane target of
    /// 1e-25, below what the fast engine's rescue can certify (its estimate
    /// keeps the binary64 coefficients' 2^-53): a typed refusal for the lane
    /// rescue, never a success claiming an estimate above the target.
    #[test]
    fn a_target_below_the_carrier_floor_is_refused_not_accepted() {
        let mut reducer = V2Reducer::new("double", None, "fast", true).unwrap();
        reducer.set_target(1e-25 * crate::reduction_policy::RESCUE_SAFETY);
        let f64_finite = |data: &super::super::batch::Data| match data {
            super::super::batch::Data::Double(v) => v[0],
            _ => panic!("a binary64 batch"),
        };
        let (status, uncertified, estimate, _) = bubble(
            &mut reducer,
            0.0_f64,
            Complex::new(1.0, 0.0),
            0.0,
            f64_finite,
        );
        assert!(
            status != "success" || (!uncertified && estimate.is_none_or(|e| e <= 1e-25)),
            "{status}, estimate {estimate:?}"
        );
    }

    /// The fast engine's vanishing rule (`vanishes_within`): in binary64 a
    /// lane zero by symmetry (`N = 1 + 2 q0` on the bubble above) that
    /// NinjaRS's rescue refuses is served at its re-reduced value,
    /// uncertified, by the reducer itself (no `set_vanishing`: the lane rescue
    /// is not involved). The reviewer's lane `N = 2^k (1 + 2 q0) + i`, in
    /// truth the `N = i` lane's value for every k, is never a certified
    /// success with a wrong value: certified and right (small k), served
    /// uncertified, or refused (large k: beyond double-double's resolution of
    /// its own terms, the case the rule gives up to an explicit rescue
    /// policy); and the double-double generic engine, the next level of
    /// such a policy, recovers it.
    #[test]
    fn the_fast_engine_serves_a_vanishing_lane_uncertified_and_never_certifies_a_wrong_one() {
        let f64_finite = |data: &super::super::batch::Data| match data {
            super::super::batch::Data::Double(v) => v[0],
            _ => panic!("a binary64 batch"),
        };
        let mut fast = V2Reducer::new("double", None, "fast", true).unwrap();
        let (status, uncertified, _, value) =
            bubble(&mut fast, 0.0_f64, Complex::new(1.0, 0.0), 2.0, f64_finite);
        assert_eq!(status, "success");
        assert!(
            uncertified,
            "a vanishing lane served as a certified success"
        );
        let value = value.unwrap();
        assert!(value.re.hypot(value.im) < 1e-14, "{value:?}");
        let mut fast = V2Reducer::new("double", None, "fast", true).unwrap();
        let (status, uncertified, _, reference) =
            bubble(&mut fast, 0.0_f64, Complex::new(0.0, 1.0), 0.0, f64_finite);
        assert_eq!(status, "success");
        assert!(!uncertified);
        let reference = reference.unwrap();
        let size = reference.re.hypot(reference.im);
        let mut outcomes = Vec::new();
        for k in [20, 60, 120, 400] {
            let big = 2f64.powi(k);
            let mut fast = V2Reducer::new("double", None, "fast", true).unwrap();
            let (status, uncertified, _, value) = bubble(
                &mut fast,
                0.0_f64,
                Complex::new(big, 1.0),
                2.0 * big,
                f64_finite,
            );
            if status == "success" && !uncertified {
                let value = value.unwrap();
                let error = (value.re - reference.re).hypot(value.im - reference.im);
                assert!(
                    error <= 1e-6 * size,
                    "k {k}: certified success {value:?} against {reference:?}"
                );
            }
            outcomes.push((k, status, uncertified));
        }
        // The next carrier recovers a lane the binary64 rule gives up: the
        // double-double generic engine, whose cancellation ladder climbs
        // (a policy's double-double level).
        let dd = |x: f64| DoubleFloat::from(x);
        let big = dd(2f64.powi(120));
        let mut generic = V2Reducer::new("double-double", None, "generic", true).unwrap();
        let (status, uncertified, _, value) = bubble(
            &mut generic,
            dd(0.0),
            Complex::new(big.clone(), dd(1.0)),
            big.clone() + big,
            dd_finite,
        );
        assert_eq!(status, "success", "{outcomes:?}");
        assert!(!uncertified, "{outcomes:?}");
        let value = value.unwrap();
        let error = (value.re - reference.re).hypot(value.im - reference.im);
        assert!(error <= 1e-12 * size, "{value:?} against {reference:?}");
        eprintln!("fast-engine outcomes of N = 2^k (1 + 2 q0) + i: {outcomes:?}");
    }

    /// The bound of a vanishing lane (`V2Output::uncertified_bounds`): the
    /// symmetry-zero bubble (`N = 1 + 2 q0`) carries one that covers its
    /// served value and is small next to its terms; the reviewer's lane
    /// `N = 2^400 (1 + 2 q0) + i`, served ~0 uncertified while its true
    /// value is the `N = i` lane's, carries one that covers that true
    /// value: a check that adds the bounds of the uncertified lanes to its
    /// residue cannot pass on two matching wrong zeros.
    #[test]
    fn a_vanishing_lane_carries_a_bound_that_covers_its_true_value() {
        let _unlock = pyamplicol::unlock();
        let run = |c0: Complex<f64>, c1: f64| {
            let mut fast = V2Reducer::new("double", None, "fast", true).unwrap();
            let batch = |values: Vec<Complex<f64>>, columns| {
                Batch::typed(values, vec![0], columns, 53).unwrap()
            };
            let c = |x: f64| Complex::new(x, 0.0);
            let mut shifts = vec![c(0.0); 8];
            shifts[4] = c(1.0);
            let shifts = batch(shifts, 8);
            let masses = batch(vec![c(4.0), c(4.0)], 2);
            let scales = batch(vec![c(1.0)], 1);
            let s_matrix = batch(vec![c(0.0), c(1.0), c(1.0), c(0.0)], 4);
            let mut numerator = vec![c(0.0); ncoeff(1)];
            numerator[0] = c0;
            numerator[1] = c(c1);
            let coefficients = batch(numerator, ncoeff(1));
            let group = FamilyGroup {
                propagators: 2,
                shifts: &shifts,
                masses_squared: &masses,
                scales_squared: &scales,
                s_matrix: &s_matrix,
                coefficients: &coefficients,
            };
            let options = ReduceOptions {
                poles: Poles::None,
                check: Some(ReductionFrame::REVERSED),
                ..ReduceOptions::default()
            };
            fast.reduce(&[group], options).unwrap()
        };
        let finite = |output: &V2Output| match output.direct[0].values().unwrap().data() {
            super::super::batch::Data::Double(v) => v[0],
            _ => panic!("a binary64 batch"),
        };
        let zero = run(Complex::new(1.0, 0.0), 2.0);
        assert_eq!(zero.uncertified.len(), 1);
        let &(_, _, bound) = zero.uncertified_bounds.first().expect("a bound");
        let value = finite(&zero);
        assert!(value.re.hypot(value.im) <= bound[0], "{value:?} {bound:?}");
        assert!(bound[0] < 1e-12, "{bound:?}");
        let truth = finite(&run(Complex::new(0.0, 1.0), 0.0));
        let big = 2f64.powi(400);
        let wrong = run(Complex::new(big, 1.0), 2.0 * big);
        if !wrong.uncertified.is_empty() {
            let value = finite(&wrong);
            let bound = wrong
                .uncertified_bounds
                .first()
                .map(|&(_, _, b)| b[0])
                .unwrap_or(f64::INFINITY);
            let error = (value.re - truth.re).hypot(value.im - truth.im);
            assert!(error <= bound, "error {error:e} above the bound {bound:e}");
        }
    }

    /// The external reviewer's generic double-double case: the bubble
    /// `N = 2^1018 (1 + 2 q0) + i` (true finite part -1.3435472012813139 i)
    /// comes back from the generic double-double engine at or near zero as
    /// an uncertified lane, its ladder having reached a rung where a single
    /// cut's term modulus (4.3e306) times 256 overflows in f64 and the
    /// record's bound reads zero. No bound is exported for it: a check that
    /// depends on the lane is inconclusive.
    #[test]
    fn a_generic_ladder_lane_exports_no_bound() {
        let _unlock = pyamplicol::unlock();
        let dd = |x: f64| DoubleFloat::from(x);
        let mut generic = V2Reducer::new("double-double", None, "generic", true).unwrap();
        let bits = generic.precision_bits();
        let c = |x: f64| Complex::new(dd(x), dd(0.0));
        let batch = |values: Vec<Complex<DoubleFloat>>, columns| {
            Batch::typed(values, vec![0], columns, bits).unwrap()
        };
        let mut shifts = vec![c(0.0); 8];
        shifts[4] = c(1.0);
        let shifts = batch(shifts, 8);
        let masses = batch(vec![c(4.0), c(4.0)], 2);
        let scales = batch(vec![c(1.0)], 1);
        let s_matrix = batch(vec![c(0.0), c(1.0), c(1.0), c(0.0)], 4);
        let big = 2f64.powi(1018);
        let mut numerator = vec![c(0.0); ncoeff(1)];
        numerator[0] = Complex::new(dd(big), dd(1.0));
        numerator[1] = c(2.0 * big);
        let coefficients = batch(numerator, ncoeff(1));
        let group = FamilyGroup {
            propagators: 2,
            shifts: &shifts,
            masses_squared: &masses,
            scales_squared: &scales,
            s_matrix: &s_matrix,
            coefficients: &coefficients,
        };
        let options = ReduceOptions {
            poles: Poles::None,
            ..ReduceOptions::default()
        };
        let output = generic.reduce(&[group], options).unwrap();
        let status = output.direct[0].statuses()[0].1.clone();
        let uncertified = output.uncertified.iter().any(|&(g, r, _)| (g, r) == (0, 0));
        // Whatever the ladder decides, this lane carries no check budget
        // (its rung's resolution is not credible: the overflowing term
        // modulus reads zero), and a served value is never a certified
        // success unless it is right.
        assert!(
            output.uncertified_bounds.is_empty(),
            "{:?}",
            output.uncertified_bounds
        );
        if status == "success" && !uncertified {
            let value = dd_finite(output.direct[0].values().unwrap().data());
            assert!(
                (value.im + 1.3435472012813139).abs() <= 1e-12 && value.re.abs() <= 1e-12,
                "a certified success {value:?}"
            );
        }
        assert!(credible_bound(1e-300) && !credible_bound(0.0));
        assert!(!credible_bound(f64::INFINITY) && !credible_bound(1e-310));
    }

    /// A symmetry zero in the generic double-double engine: the bubble
    /// `N = 1 + 2 q0` of equal masses vanishes exactly, so its ladder finds
    /// it below the resolution of its own terms at every rung. It is served
    /// uncertified with a bound (`below_resolution_bound`) that covers its
    /// served value and is small next to its terms, so a check that adds the
    /// bounds of its uncertified lanes to its residue can conclude; the lane
    /// `N = 1 + 2 q0 + 2^-60`, whose true value is not zero, carries none
    /// that excludes its true value.
    #[test]
    fn a_generic_symmetry_zero_carries_a_bound_that_covers_its_value() {
        let _unlock = pyamplicol::unlock();
        let dd = |x: f64| DoubleFloat::from(x);
        let run = |c0: DoubleFloat, c1: f64| {
            let mut generic = V2Reducer::new("double-double", None, "generic", true).unwrap();
            let bits = generic.precision_bits();
            let c = |x: f64| Complex::new(dd(x), dd(0.0));
            let batch = |values: Vec<Complex<DoubleFloat>>, columns| {
                Batch::typed(values, vec![0], columns, bits).unwrap()
            };
            let mut shifts = vec![c(0.0); 8];
            shifts[4] = c(1.0);
            let shifts = batch(shifts, 8);
            let masses = batch(vec![c(4.0), c(4.0)], 2);
            let scales = batch(vec![c(1.0)], 1);
            let s_matrix = batch(vec![c(0.0), c(1.0), c(1.0), c(0.0)], 4);
            let mut numerator = vec![c(0.0); ncoeff(1)];
            numerator[0] = Complex::new(c0, dd(0.0));
            numerator[1] = c(c1);
            let coefficients = batch(numerator, ncoeff(1));
            let group = FamilyGroup {
                propagators: 2,
                shifts: &shifts,
                masses_squared: &masses,
                scales_squared: &scales,
                s_matrix: &s_matrix,
                coefficients: &coefficients,
            };
            let options = ReduceOptions {
                poles: Poles::None,
                ..ReduceOptions::default()
            };
            generic.reduce(&[group], options).unwrap()
        };
        let zero = run(dd(1.0), 2.0);
        assert_eq!(zero.uncertified.len(), 1, "{:?}", zero.uncertified);
        assert_eq!(zero.uncertified[0].2, UNCERTIFIED_BELOW_RESOLUTION);
        let &(_, _, bound) = zero.uncertified_bounds.first().expect("a bound");
        let value = dd_finite(zero.direct[0].values().unwrap().data());
        assert!(value.re.hypot(value.im) <= bound[0], "{value:?} {bound:?}");
        assert!(credible_bound(bound[0]) && bound[0] < 1e-25, "{bound:?}");
        assert_eq!(bound, [bound[0]; 3]);
        // A lane that does not vanish: served certified, or uncertified with
        // a bound that covers its true value (the bubble's finite part is
        // linear in the constant coefficient, `2^-60` times that of `N = 1`).
        let shift = 2f64.powi(-60);
        let unit = dd_finite(run(dd(1.0), 0.0).direct[0].values().unwrap().data());
        let truth = Complex::new(unit.re * shift, unit.im * shift);
        let near = run(dd(1.0) + dd(shift), 2.0);
        let value = dd_finite(near.direct[0].values().unwrap().data());
        let error = (value.re - truth.re).hypot(value.im - truth.im);
        match near.uncertified_bounds.first() {
            Some(&(_, _, b)) => assert!(error <= b[0], "error {error:e} above {b:?}"),
            None => assert!(
                error <= 1e-12 * truth.re.hypot(truth.im),
                "{value:?} against {truth:?}"
            ),
        }
    }

    #[test]
    fn imprecise_float_masters_fail_their_lane() {
        let _unlock = pyamplicol::unlock(); // `tadpoles`
        // numerica tracks significant bits: a squared mass known to 53 bits
        // gives an A0 below `required_tracked_bits(256)` = 64 tracked bits,
        // which the master provider reports as `ImpreciseResult`; the lane
        // fails instead of returning a finite but unestablished value.
        let scale = Float::with_val(256, 1_000_000);
        let masses = [Float::with_val(256, 29929), Float::with_val(53, 29929)];
        let (mut engine, input) = tadpoles(&masses, &scale);
        let outcomes = engine.reduce(&input, None).unwrap();
        assert_eq!(outcomes[0].status, "success");
        assert!(outcomes[0].value.is_some());
        assert!(
            outcomes[1].status.contains("ImpreciseResult"),
            "{}",
            outcomes[1].status
        );
        assert!(outcomes[1].value.is_none());
    }

    /// The tracked-precision test of the reducer: NinjaRS's rule at the
    /// working bits of the arbitrary-precision engine only, off in the
    /// unchecked mode; on the generic engine's own lanes (a rank-1
    /// tadpole) a point whose shift is known to 20 bits (its lane keeps
    /// about them, its masters all 256) fails typed, the full-precision
    /// point passes.
    #[test]
    fn the_tracked_precision_test_reads_the_lanes_precision() {
        let _unlock = pyamplicol::unlock(); // generic engine
        for (arithmetic, digits, engine) in [
            ("double", None, "fast"),
            ("double", None, "generic"),
            ("double-double", None, "generic"),
        ] {
            let reducer = V2Reducer::new(arithmetic, digits, engine, true).unwrap();
            assert_eq!(reducer.tracked_precision(), None, "{arithmetic} {engine}");
        }
        // The working digits of pyAmpliCol's 40, 57, 60 and 80 digits
        // (20 guard digits).
        for (digits, working, required) in
            [(60, 200, 53), (77, 256, 64), (80, 266, 66), (100, 333, 83)]
        {
            let reducer = V2Reducer::new("arbitrary", Some(digits), "generic", true).unwrap();
            let rule = reducer.tracked_precision().unwrap();
            assert_eq!(
                (rule.working, rule.required),
                (working, required),
                "{digits}"
            );
        }
        let mut reducer = V2Reducer::new("arbitrary", Some(77), "generic", true).unwrap();
        let bits = reducer.precision_bits();
        let zero = Float::with_val(bits, 0);
        let c = |x: Float| Complex::new(x, zero.clone());
        // A rank-1 tadpole `q0 / ((q + p)^2 - m^2)` (integral `-p0 A0`):
        // the shift enters the reduction's arithmetic, the masters take the
        // exact squared mass and scale.
        let reduce = |reducer: &mut V2Reducer, shift: Float| {
            let batch = |values: Vec<Complex<Float>>, columns| {
                Batch::typed(values, vec![0], columns, bits).unwrap()
            };
            let shifts = batch(
                vec![c(shift), c(zero.clone()), c(zero.clone()), c(zero.clone())],
                4,
            );
            let masses = batch(vec![c(Float::with_val(bits, 29929))], 1);
            let scales = batch(vec![c(Float::with_val(bits, 1_000_000))], 1);
            let s_matrix = batch(vec![c(zero.clone())], 1);
            let mut numerator = vec![c(zero.clone()); ncoeff(1)];
            numerator[1] = c(Float::with_val(bits, 1));
            let coefficients = batch(numerator, ncoeff(1));
            let group = FamilyGroup {
                propagators: 1,
                shifts: &shifts,
                masses_squared: &masses,
                scales_squared: &scales,
                s_matrix: &s_matrix,
                coefficients: &coefficients,
            };
            let output = reducer.reduce(&[group], ReduceOptions::default()).unwrap();
            assert_eq!(output.direct[0].statuses()[0].1, "success");
            output.direct
        };
        let exact = reduce(&mut reducer, Float::with_val(bits, 3));
        assert_eq!(reducer.tracked_refusal(&exact), None);
        let coarse = reduce(&mut reducer, Float::with_val(20, 3));
        let refusal = reducer.tracked_refusal(&coarse).unwrap();
        assert!(
            refusal.starts_with("NinjaRS tracked precision: the point's lanes keep 2")
                && refusal.contains("64 required at 256 working bits; "),
            "{refusal}"
        );
        // Both points together: the coarse lane is as large as the exact one.
        assert!(
            reducer
                .tracked_refusal(exact.iter().chain(&coarse))
                .is_some()
        );
        // Only successful rows count: the coarse value under a failed status
        // is not summed (the executor sums successes only).
        let failed = ReductionBatch {
            values: coarse[0].values.clone(),
            statuses: vec![(0, "Unstable".into())],
        };
        assert_eq!(reducer.tracked_refusal(exact.iter().chain([&failed])), None);
        reducer.set_unchecked(true);
        assert_eq!(reducer.tracked_precision(), None);
        assert_eq!(reducer.tracked_refusal(&coarse), None);
    }

    #[test]
    fn generic_chunks_leave_values_unchanged() {
        let _unlock = pyamplicol::unlock(); // `tadpoles`
        let scale = Float::with_val(256, 1_000_000);
        let masses: Vec<_> = (0..GENERIC_CHUNK_LANES + 3)
            .map(|k| Float::with_val(256, 29929 + 7 * k as i64))
            .collect();
        let (mut engine, input) = tadpoles(&masses, &scale);
        let chunked = engine.reduce(&input, None).unwrap();
        for (k, mass) in masses.iter().enumerate() {
            let (mut single, one) = tadpoles(std::slice::from_ref(mass), &scale);
            let alone = single.reduce(&one, None).unwrap();
            assert_eq!(alone[0].status, "success");
            assert_eq!(chunked[k].value, alone[0].value, "lane {k}");
        }
    }
}
