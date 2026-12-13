// SPDX-License-Identifier: 0BSD

//! Loop execution of plan v4 (`v2`, the shared-recursion engine) and the
//! decimal point inputs of the SDK. The plan v3 executor of the removed legacy
//! one-loop engine was deleted with it (MQ-LEGACY-REMOVE, 2026-10-29).

use std::collections::BTreeMap;

/// Original decimal inputs remain available for exact family invariants. The
/// legacy model has one global real input row; source-owned states are separate.
#[derive(Clone)]
pub struct LoopInputs {
    pub momenta: Vec<String>,
    pub scales_squared: Vec<String>,
    pub model_values: Vec<String>,
    pub point_ids: Vec<u64>,
    /// Literal complex vector sources, keyed by one-based physical leg. Each
    /// value contains four components per physical point; no rounding precedes
    /// numerical ingress and subset replay keeps these original strings.
    pub spin_sources: BTreeMap<usize, Vec<[String; 2]>>,
}

pub mod v2 {
    use crate::loop_v2::closure::FamilyNumerator;
    use crate::loop_v2::dress::{
        Carrier, ChunkInputs, LaneData, RETAINED_POOL_REALS, Reads, V2Batch, Workspaces, cast,
        exact_kinematics, exact_value, input_vectors, input_vectors_in,
    };
    use crate::loop_v2::forward::{forward_factors, run_forward};
    pub use crate::loop_v2::fourier::SeedFourier;
    use crate::loop_v2::fourier::seeds_fourier;
    use crate::loop_v2::merged::{DEFAULT_PART_CHUNKS, MergedStats, parts, run_merged};
    pub use crate::loop_v2::plan::LiveRows;
    use crate::loop_v2::plan::{Family, LoopProgramV4, Merged};
    use crate::loop_v2::retest::{ReductionCheck, add_to_budget, deviation};
    use crate::loop_v2::seeds::seeds;
    use crate::loop_v2::trie::run_family_on;
    use crate::{RusticolError, RusticolResult};
    use rayon::prelude::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Instant;
    use symbolica::domains::float::{Complex, DoubleFloat, Float, Real};
    use symbolica::domains::rational::Rational;

    /// Default SIMD lanes per chunk (gate G0, DESIGN.md §5.4).
    pub const DEFAULT_LANES: usize = 16;
    /// Default families per streamed bucket chunk (bounds the live fused
    /// factors and family numerators).
    pub const DEFAULT_CHUNK_FAMILIES: usize = 512;
    /// Default bytes of chunk inputs (fused factors, split vertex tensors
    /// and currents) one lane chunk holds where it can
    /// ([`V2Options::input_budget`]).
    pub const DEFAULT_INPUT_BUDGET: usize = 8 << 30;
    /// Default bytes of family numerators and their reduction lanes one
    /// bucket chunk of an amplitude-mode plan holds where it can
    /// ([`V2Options::amplitude_budget`]).
    pub const DEFAULT_AMPLITUDE_BUDGET: usize = 1 << 30;
    /// Default bytes of lane inputs the lane rescue holds at once where it can
    /// ([`V2Options::rescue_budget`]).
    pub const DEFAULT_RESCUE_BUDGET: usize = 2 << 30;

    /// The dressing schedule.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Schedule {
        /// Per-family suffix tries (production).
        B,
        /// The forward prefix tree (oracle).
        F,
        /// The merged planar state graph for the plan's certified families,
        /// schedule B for the others (all of them when the plan's graph is
        /// empty: no certified family). Plans exported without a graph
        /// refuse it (WP2.8).
        M,
    }

    /// The Laurent columns of every reduction lane (DESIGN.md §12.4).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Poles {
        /// The finite part only (finite-only mode).
        None,
        /// `[finite, 1/ε, 1/ε²]` with `ε_UV = ε_IR`.
        #[default]
        All,
        /// `[finite, 1/ε, 1/ε², 1/ε_UV]`: the combined Laurent integrals and
        /// the ultraviolet part of the single pole (the double pole is
        /// infrared), for the `uv` and `ir` pole selections.
        Split,
    }

    impl Poles {
        /// Values per lane.
        pub fn width(self) -> usize {
            match self {
                Self::None => 1,
                Self::All => 3,
                Self::Split => 4,
            }
        }
    }

    /// Options of one evaluation.
    #[derive(Clone, Copy, Debug)]
    pub struct V2Options {
        /// The Laurent columns of every lane (finite-only, combined, split).
        pub poles: Poles,
        /// Reduce every lane a second time in this frame (stability estimate).
        pub check: Option<ReductionCheck>,
        pub chunk_families: usize,
        /// Schedule B, or M where the plan has it (F is an oracle of
        /// numerators only).
        pub schedule: Schedule,
        /// Schedule-M chunks per streamed part.
        pub part_chunks: usize,
        /// The seed contraction (DESIGN.md §7.3).
        pub contraction: Contraction,
        /// Bytes of chunk inputs a lane chunk holds where it can (schedule
        /// B): a live input the current bucket chunk does not read is
        /// dropped, the one read again latest first, and rebuilt bitwise
        /// when read again (`ChunkInputs::prepare_within`; heap limbs of
        /// arbitrary-precision reals excluded).
        pub input_budget: usize,
        /// Amplitude-mode plans (loop-induced): bytes of family numerators
        /// and their reduction lanes ([`numerator_vectors`]) one bucket
        /// chunk holds where it can, a budget of their own beside
        /// [`Self::input_budget`]'s chunk inputs; a family alone may take
        /// more. `None`: they count against `input_budget` with the chunk
        /// inputs (one budget for both, an explicitly given one's meaning).
        pub amplitude_budget: Option<usize>,
        /// Amplitude-mode plans (`LoopProgramV4::amplitude`): also return
        /// every raw reduction lane ([`PointResult::families`], and the
        /// re-test's), a diagnostic and oracle; by default a point returns
        /// only its amplitudes, their re-test and budget (O(rows x basis)
        /// values per loop order). Seeded plans always return their lanes.
        pub raw_lanes: bool,
        /// Amplitude-mode plans: also return each (loop order, column)
        /// slot's term scale `Σ_f Σ_α |N_{f,α}| |I_{f,α}| / (16π²)` per
        /// Laurent coefficient ([`PointResult::amplitude_scale`]), the size
        /// of the amplitude before the reduction's cancellations (the
        /// finiteness and stability scale of a loop-induced point, m-lit
        /// DECISIONS 2026-11-06 ~09:00 (1)). `I_{f,α}` is the integral of
        /// monomial `α` of family `f`: one unit-numerator reduction per
        /// monomial, family and point, so the option costs `C(R+4, 4)`
        /// lanes per family and point; refused for seeded plans.
        pub term_scale: bool,
        /// The lane rescue (USER 2026-11-18): a lane the backend refuses
        /// (either frame of the reduction-direction check) is reduced again
        /// in the backend's higher carriers ([`V2Backend::rescue_carriers`];
        /// the checked and the unchecked mode alike, the rescue reductions
        /// themselves checked), from its coefficients lifted exactly
        /// and its kinematic inputs formed as this says; its integrals,
        /// rounded to the evaluation's carrier, take its place. `Off`: a
        /// refused lane fails its point.
        pub rescue: RescueInputs,
        /// The rescue-precision kinematics a backend's own local rescue reads
        /// (NinjaRS's cancellation rescue, [`V2Backend::reduce_refined`]):
        /// with [`RescueInputs::Improved`] and a backend that names a carrier
        /// ([`V2Backend::refinement_carrier`]), every reduced lane carries the
        /// low parts of its inputs at the given point improved in that carrier
        /// ([`LaneRefinement`]), the same improved point the lane rescue
        /// reduces at. `Off` (the default) and `Exact` compute nothing. The
        /// call paths set it only in the checked mode.
        pub refinement: RescueInputs,
        /// Bytes of lane inputs the lane rescue holds at once where it can
        /// ([`rescue_lane_bytes`]: their exact rationals and their values in
        /// the rescue carrier, estimated): the lanes of one rescue carrier are
        /// reduced in parts of whole families within it ([`rescue_parts`]),
        /// in the order of a single call. Lanes that fit are reduced in one
        /// call.
        pub rescue_budget: usize,
    }

    impl Default for V2Options {
        fn default() -> Self {
            Self {
                poles: Poles::All,
                check: None,
                chunk_families: DEFAULT_CHUNK_FAMILIES,
                schedule: Schedule::B,
                part_chunks: DEFAULT_PART_CHUNKS,
                contraction: Contraction::Auto,
                input_budget: DEFAULT_INPUT_BUDGET,
                amplitude_budget: Some(DEFAULT_AMPLITUDE_BUDGET),
                raw_lanes: false,
                term_scale: false,
                rescue: RescueInputs::default(),
                refinement: RescueInputs::Off,
                rescue_budget: DEFAULT_RESCUE_BUDGET,
            }
        }
    }

    /// The place of one [`V2Backend::rescue`] call in its pass (the remaining
    /// lanes of one carrier, reduced in one or more calls): what the backend
    /// keeps over the lanes of a call it keeps over the calls of a pass, from
    /// the `first` to the `last` (both for a pass of one call).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RescuePart {
        pub first: bool,
        pub last: bool,
    }

    impl RescuePart {
        /// A pass of one call.
        pub const WHOLE: Self = Self {
            first: true,
            last: true,
        };
    }

    /// A carrier of the lane rescue ([`V2Backend::rescue`]), above the
    /// evaluation's.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum RescueCarrier {
        DoubleDouble,
        /// MPFR at these decimal working digits.
        Arbitrary(u32),
    }

    impl RescueCarrier {
        /// The carrier's name in the Python and SDK records.
        pub fn name(self) -> &'static str {
            match self {
                Self::DoubleDouble => "double-double",
                Self::Arbitrary(_) => "arbitrary",
            }
        }

        /// The carrier's bits.
        pub fn bits(self) -> u32 {
            match self {
                Self::DoubleDouble => 106,
                Self::Arbitrary(digits) => {
                    symbolica::domains::float::Float::decimal_digits_to_bits(f64::from(digits))
                        .unwrap_or(u32::MAX)
                }
            }
        }

        /// The carrier's label in a lane's status text.
        fn label(self) -> String {
            match self {
                Self::DoubleDouble => "double-double".to_string(),
                Self::Arbitrary(digits) => format!("arbitrary ({digits} working digits)"),
            }
        }
    }

    /// How a rescued lane's kinematic inputs (shifts, squared masses, scale,
    /// invariant matrix) are formed for its carrier ([`V2Options::rescue`]).
    /// Never the evaluation carrier's own inputs lifted: their rounding
    /// leaves the shifts and the invariants inconsistent at its unit
    /// roundoff, which the reduction of a nearly singular lane amplifies
    /// (lanerescue LOG, measured on NinjaRS).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum RescueInputs {
        /// No lane rescue.
        Off,
        /// The exact inputs of the given point, cast to the carrier (a
        /// caller that cannot say which legs are initial states).
        #[default]
        Exact,
        /// The given point improved in the carrier (exact conservation and
        /// external shells, `kinematics_improvement::improve_exact`, the
        /// call's `variant` with the public chain, as an evaluation in that
        /// carrier improves it; `n_initial` initial states first in leg
        /// order), then its exact inputs cast.
        Improved {
            n_initial: usize,
            variant: crate::kinematics_improvement::Variant,
        },
    }

    impl RescueInputs {
        /// [`RescueInputs::Improved`] with the default variant
        /// (`kinematics_improvement::DEFAULT_VARIANT`).
        pub fn improved(n_initial: usize) -> Self {
            Self::Improved {
                n_initial,
                variant: crate::kinematics_improvement::DEFAULT_VARIANT,
            }
        }
    }

    /// Refused lanes of one family for a reduction in a higher carrier (the
    /// lane rescue), lane-major as [`FamilyLanes`], every input an exact
    /// rational: `shifts` `4N` per lane, `masses` `N` (re, im), `scales`
    /// one, `s_matrix` `N²`, `coefficients` `C(R+4, 4)` (re, im: the
    /// evaluation carrier's values lifted exactly).
    pub struct ExactLanes {
        pub family: usize,
        pub propagators: usize,
        pub rank: usize,
        /// The batch point of each lane (lanes of one point consecutive).
        pub points: Vec<usize>,
        pub keys: Vec<LaneKey>,
        pub shifts: Vec<Rational>,
        pub masses: Vec<[Rational; 2]>,
        pub scales: Vec<Rational>,
        pub s_matrix: Vec<Rational>,
        pub coefficients: Vec<[Rational; 2]>,
    }

    /// What [`V2Backend::rescue`] returns: the outcomes, and, when the
    /// rescue carrier's reduction tracks its precision ([`TrackedPrecision`]:
    /// NinjaRS's arbitrary precision), per group and lane the tracked
    /// uncertainty of a served direct value per Laurent coefficient
    /// ([`tracked_uncertainty`], in binary64, in units of the evaluation
    /// carrier's unit roundoff 2^-p, scaled in the rescue carrier so that it
    /// never underflows; empty for a refused lane), taken before it is
    /// rounded to the evaluation's carrier.
    pub struct RescueOutput<T> {
        pub outcomes: Reduced<T>,
        pub tracked: Option<Vec<Vec<Vec<f64>>>>,
        /// The lanes `(group, row, reason)` served without accuracy
        /// evidence ([`V2Backend::take_uncertified`]).
        pub uncertified: Vec<(usize, usize, &'static str)>,
    }

    /// The reason text of a point whose rescued lanes the tracked-precision
    /// test refuses ([`rescue_lanes`]) starts with [`TRACKED_PRECISION`].
    /// Report count of the lanes it refused.
    pub const LANES_TRACKED_REFUSED: &str = "rescued lanes refused by their tracked precision";

    /// Report stage of the lane rescue, and its counts per carrier.
    pub const LANE_RESCUE: &str = "lane rescue";
    /// The lane rescue's reductions per carrier (sub-stages of
    /// [`LANE_RESCUE`], which also forms the lanes' exact inputs).
    pub const LANE_RESCUE_DD: &str = "lane rescue: double-double";
    pub const LANE_RESCUE_ARB: &str = "lane rescue: arbitrary";
    pub const LANES_RESCUED_DD: &str = "lanes rescued in double-double";
    pub const LANES_RESCUED_ARB: &str = "lanes rescued in arbitrary precision";
    pub const LANES_UNRESCUED: &str = "lanes refused at every rescue carrier";

    /// The seed contraction of an evaluation (DESIGN.md §7.3): `Auto`
    /// contracts the certified orbit pairs of the executor's seed Fourier
    /// record ([`V2Executor::with_fourier`]) with the symmetric-group FFT
    /// and everything else directly (all of it without a record); `Direct`
    /// contracts every weight directly; `Fft` requires a record.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Contraction {
        #[default]
        Auto,
        Direct,
        Fft,
    }

    /// Report count of the seed-FFT jobs an evaluation ran (one per job and
    /// lane chunk; absent when every seed was contracted directly).
    pub const FFT_SEED_JOBS: &str = "symmetric-group-fft seed jobs";
    /// Report stage of the seed contraction alone (direct or FFT), within
    /// the "seeds" stage, which also gathers each chunk's lane data.
    pub const SEED_CONTRACTION: &str = "seed contraction";

    /// A reduction lane of one point: (family, loop orders, observable column).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct LaneKey {
        pub family: usize,
        pub order: usize,
        pub column: usize,
    }

    /// The reduction lanes of one family, lane-major: `coefficients` has
    /// `C(R+4, 4)` values per lane at the family rank (the NinjaRS adapter's
    /// `FamilyGroup`). The kinematics are per kinematic row: `shifts` has
    /// `4N` values per row, `masses` `N`, `scales` one and `s_matrix` `N²`;
    /// with `kinematics` empty every lane is a row of its own (the per-lane
    /// layout), else lane `i` reads row `kinematics[i]` (the shared layout:
    /// one row per family point, [`FamilyLanes::lane_shifts`] and its
    /// siblings read either).
    pub struct FamilyLanes<T> {
        pub family: usize,
        pub propagators: usize,
        pub rank: usize,
        pub points: Vec<usize>,
        pub keys: Vec<LaneKey>,
        pub shifts: Vec<Complex<T>>,
        pub masses: Vec<Complex<T>>,
        pub scales: Vec<Complex<T>>,
        pub s_matrix: Vec<Complex<T>>,
        pub coefficients: Vec<Complex<T>>,
        /// Reconstructed partner lanes (`DressHalving`; empty otherwise):
        /// each lane `partner`'s coefficients are `phase · conj` of lane
        /// `representative`'s, bit for bit, at the same point. A backend may
        /// serve the partner from the representative's paired contraction
        /// (TIRust) after verifying that relation; every other path reduces
        /// it as an ordinary lane.
        pub partners: Vec<LanePartner>,
        /// Per lane its kinematic row in the shared layout; empty in the
        /// per-lane layout (lane `i` is row `i`).
        pub kinematics: Vec<u32>,
    }

    /// One reconstructed partner lane of a group ([`FamilyLanes::partners`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LanePartner {
        pub representative: u32,
        pub partner: u32,
        pub phase: crate::loop_v2::parity::PartnerPhase,
    }

    impl<T> FamilyLanes<T> {
        /// Whether the lanes read shared kinematic rows (`kinematics`).
        pub fn shares_kinematics(&self) -> bool {
            !self.kinematics.is_empty()
        }

        /// The kinematic row of lane `lane`.
        #[inline]
        pub fn kinematic_row(&self, lane: usize) -> usize {
            if self.kinematics.is_empty() {
                lane
            } else {
                self.kinematics[lane] as usize
            }
        }

        /// The `4N` shifts of lane `lane`.
        #[inline]
        pub fn lane_shifts(&self, lane: usize) -> &[Complex<T>] {
            let (n, row) = (self.propagators, self.kinematic_row(lane));
            &self.shifts[row * 4 * n..(row + 1) * 4 * n]
        }

        /// The `N` squared masses of lane `lane`.
        #[inline]
        pub fn lane_masses(&self, lane: usize) -> &[Complex<T>] {
            let (n, row) = (self.propagators, self.kinematic_row(lane));
            &self.masses[row * n..(row + 1) * n]
        }

        /// The squared scale of lane `lane`.
        #[inline]
        pub fn lane_scale(&self, lane: usize) -> &Complex<T> {
            &self.scales[self.kinematic_row(lane)]
        }

        /// The `N²` invariants of lane `lane`.
        #[inline]
        pub fn lane_s_matrix(&self, lane: usize) -> &[Complex<T>] {
            let (n, row) = (self.propagators, self.kinematic_row(lane));
            &self.s_matrix[row * n * n..(row + 1) * n * n]
        }
    }

    /// The kinematics of a group in the per-lane layout (`shifts`,
    /// `masses`, `scales`, `s_matrix`), borrowed when it has that layout.
    pub type LaneKinematics<'a, T> = (
        std::borrow::Cow<'a, [Complex<T>]>,
        std::borrow::Cow<'a, [Complex<T>]>,
        std::borrow::Cow<'a, [Complex<T>]>,
        std::borrow::Cow<'a, [Complex<T>]>,
    );

    impl<T: Clone> FamilyLanes<T> {
        /// The kinematics in the per-lane layout (each lane's row copied,
        /// value for value, for an interface that reads one row per lane).
        pub fn per_lane_kinematics(&self) -> LaneKinematics<'_, T> {
            use std::borrow::Cow;
            if !self.shares_kinematics() {
                return (
                    Cow::Borrowed(&self.shifts),
                    Cow::Borrowed(&self.masses),
                    Cow::Borrowed(&self.scales),
                    Cow::Borrowed(&self.s_matrix),
                );
            }
            let (n, lanes) = (self.propagators, self.keys.len());
            let mut shifts = Vec::with_capacity(lanes * 4 * n);
            let mut masses = Vec::with_capacity(lanes * n);
            let mut scales = Vec::with_capacity(lanes);
            let mut s_matrix = Vec::with_capacity(lanes * n * n);
            for lane in 0..lanes {
                shifts.extend_from_slice(self.lane_shifts(lane));
                masses.extend_from_slice(self.lane_masses(lane));
                scales.push(self.lane_scale(lane).clone());
                s_matrix.extend_from_slice(self.lane_s_matrix(lane));
            }
            (
                Cow::Owned(shifts),
                Cow::Owned(masses),
                Cow::Owned(scales),
                Cow::Owned(s_matrix),
            )
        }

        /// Keep the lanes of the points `keep` keeps (in order).
        fn retain_points(&mut self, keep: impl Fn(usize) -> bool) {
            let lanes = self.keys.len();
            if lanes == 0 {
                return;
            }
            let kept: Vec<bool> = self.points.iter().map(|&point| keep(point)).collect();
            // The partner pairs of kept lanes, renumbered.
            if !self.partners.is_empty() {
                let mut index = vec![u32::MAX; lanes];
                let mut next = 0u32;
                for (lane, &k) in kept.iter().enumerate() {
                    if k {
                        index[lane] = next;
                        next += 1;
                    }
                }
                self.partners.retain_mut(|pair| {
                    let (r, p) = (
                        index[pair.representative as usize],
                        index[pair.partner as usize],
                    );
                    (pair.representative, pair.partner) = (r, p);
                    r != u32::MAX && p != u32::MAX
                });
            }
            fn retain<V: Clone>(values: &mut Vec<V>, kept: &[bool]) {
                let stride = values.len() / kept.len();
                let mut at = 0;
                values.retain(|_| {
                    let keep = kept[at / stride.max(1)];
                    at += 1;
                    keep
                });
            }
            // The kinematic rows of kept lanes (a shared row's lanes are of
            // one point: kept or dropped together), renumbered.
            let rows = if self.kinematics.is_empty() {
                kept.clone()
            } else {
                let mut rows = vec![false; self.scales.len()];
                for (&row, &k) in self.kinematics.iter().zip(&kept) {
                    rows[row as usize] |= k;
                }
                let mut index = vec![u32::MAX; rows.len()];
                let mut next = 0u32;
                for (row, &k) in rows.iter().enumerate() {
                    if k {
                        index[row] = next;
                        next += 1;
                    }
                }
                for row in &mut self.kinematics {
                    *row = index[*row as usize];
                }
                retain(&mut self.kinematics, &kept);
                rows
            };
            retain(&mut self.points, &kept);
            retain(&mut self.keys, &kept);
            retain(&mut self.shifts, &rows);
            retain(&mut self.masses, &rows);
            retain(&mut self.scales, &rows);
            retain(&mut self.s_matrix, &rows);
            retain(&mut self.coefficients, &kept);
        }
    }

    /// One reduction lane: its raw Laurent integrals in the columns of
    /// [`Poles`], or the reducer status of a failed lane.
    pub type LaneOutcome<T> = Result<Vec<Complex<T>>, String>;

    /// Direct outcomes, and the re-test outcomes when a check was asked; one
    /// vector per group in its lane order.
    pub type Reduced<T> = (Vec<Vec<LaneOutcome<T>>>, Option<Vec<Vec<LaneOutcome<T>>>>);

    /// Development counters a [`V2Backend`] collects inside the executor's
    /// `reduction` stage: seconds of its sub-stages (e.g. the master
    /// integrals) and counts. They are added to the run's [`Report`].
    #[derive(Clone, Debug, Default)]
    pub struct BackendStatistics {
        pub seconds: Vec<(&'static str, f64)>,
        pub counts: Vec<(&'static str, u64)>,
    }

    /// The kind of a refused lane's measure ([`LaneMeasure`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum MeasureKind {
        /// A checked TIRust lane's deviation between its two frames relative
        /// to its term scale (what TIRust's acceptance bounds): a
        /// method-choice lane's, or a verified last-resort lane's.
        MethodChoiceDeviation,
        /// The reducer's conditioning estimate of a refused lane (TIRust's
        /// `last_conditions`: the Gram, Cayley or coordinate-system measure
        /// compared with its stability threshold; zero for an exactly
        /// singular pivot).
        GramConditioning,
    }

    impl MeasureKind {
        /// The kind's name in the Python and SDK records.
        pub fn name(self) -> &'static str {
            match self {
                Self::MethodChoiceDeviation => "method-choice-deviation",
                Self::GramConditioning => "gram-conditioning",
            }
        }
    }

    /// The backend's own accuracy measure of a refused lane, as data next
    /// to its reason text (m-lit ux-polish item 4).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct LaneMeasure {
        pub kind: MeasureKind,
        pub value: f64,
    }

    /// A refused lane's measure of the last [`V2Backend::reduce`]: lane
    /// `lane` of group `group`, of the re-test (`check`) or the direct
    /// outcome.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MeasuredLane {
        pub group: usize,
        pub lane: usize,
        pub check: bool,
        pub measure: LaneMeasure,
    }

    /// The reduction side of the v2 path: NinjaRS engines and caches.
    pub trait V2Backend<T> {
        /// Start a chunk of points (master caches hold one chunk's masters).
        fn begin(&mut self);
        fn reduce(
            &mut self,
            groups: &[FamilyLanes<T>],
            poles: Poles,
            check: Option<ReductionCheck>,
        ) -> RusticolResult<Reduced<T>>;
        /// Whether [`Self::reduce`] reads the shared kinematic layout of
        /// [`FamilyLanes`] (one kinematic row per family point,
        /// `FamilyLanes::kinematics`); by default it is handed the per-lane
        /// layout.
        fn shared_kinematics(&self) -> bool {
            false
        }
        /// The counters collected since the last call (none by default).
        fn take_statistics(&mut self) -> BackendStatistics {
            BackendStatistics::default()
        }
        /// The measures of the refused lanes of the last `reduce` that the
        /// backend states one for (none by default; TIRust's).
        fn take_lane_measures(&mut self) -> Vec<MeasuredLane> {
            Vec::new()
        }
        /// The carriers, lowest first, in which the backend reduces a lane
        /// it refused in the carrier of `zero` again (the lane rescue; none
        /// by default).
        fn rescue_carriers(&self, zero: &T) -> Vec<RescueCarrier> {
            let _ = zero;
            Vec::new()
        }
        /// Reduce `groups` in `carrier` (one of [`Self::rescue_carriers`]):
        /// the outcomes as [`Self::reduce`]'s, rounded to the carrier of
        /// `zero`, with their tracked uncertainty where the carrier's
        /// reduction tracks its precision ([`RescueOutput`]). A pass over a
        /// carrier's lanes may come in several calls (`part`): the state a
        /// call starts afresh is reset by its first, its statistics dropped
        /// by its last.
        fn rescue(
            &mut self,
            carrier: RescueCarrier,
            groups: &[ExactLanes],
            part: RescuePart,
            poles: Poles,
            check: Option<ReductionCheck>,
            zero: &T,
        ) -> RusticolResult<RescueOutput<T>> {
            let _ = (carrier, groups, part, poles, check, zero);
            Err(RusticolError::internal(
                "this reduction backend has no lane rescue",
            ))
        }
        /// The point-level tracked-precision test of this backend's lane
        /// values ([`TrackedPrecision`]), or `None` (the default): no test.
        fn tracked_precision(&self) -> Option<TrackedPrecision> {
            None
        }
        /// The carrier of the rescue-precision kinematics this backend's own
        /// local rescue reads in [`Self::reduce_refined`] when the evaluation
        /// runs in the carrier of `zero` ([`V2Options::refinement`]), or
        /// `None` (the default): it reads none, and nothing is computed.
        fn refinement_carrier(&self, zero: &T) -> Option<RescueCarrier> {
            let _ = zero;
            None
        }
        /// The lanes of the last `reduce` / `reduce_refined` (direct frame)
        /// that the backend re-reduced in a higher carrier within its own
        /// reduction (NinjaRS's cancellation rescue), or none (the default).
        fn take_local_rescues(&mut self) -> Vec<LocalRescue> {
            Vec::new()
        }
        /// The lanes `(group, lane, reason)` of the last reduction (either
        /// frame) the backend served without accuracy evidence (NinjaRS: a
        /// lane below the resolution of its own terms, a lane outside its
        /// rescue's domain without refined kinematics): their points'
        /// accuracy is not established ([`PointResult::uncertified`]). None
        /// by default.
        fn take_uncertified(&mut self) -> Vec<(usize, usize, &'static str)> {
            Vec::new()
        }
        /// Of the lanes of [`Self::take_uncertified`], those whose served
        /// value comes with an absolute error bound per Laurent coefficient
        /// (`[finite, 1/eps, 1/eps^2]`, the backend's own: NinjaRS's
        /// re-reduction of a lane consistent with zero); a lane absent here
        /// has none ([`PointResult::uncertified_bounds`]). None by default.
        fn take_uncertified_bounds(&mut self) -> Vec<(usize, usize, [f64; 3])> {
            Vec::new()
        }
        /// [`Self::reduce`] with a source of the rescue-precision low parts
        /// of every lane's inputs (`source.lane(g, row)` for lane `row` of
        /// `groups[g]`, [`LaneRefinement`]), asked for the lanes the
        /// backend's own local rescue re-reduces only (direct frame): the
        /// values a lane would have without them are unchanged. The default
        /// asks for none.
        fn reduce_refined(
            &mut self,
            groups: &[FamilyLanes<T>],
            source: &dyn RefinementSource<T>,
            poles: Poles,
            check: Option<ReductionCheck>,
        ) -> RusticolResult<Reduced<T>> {
            let _ = source;
            self.reduce(groups, poles, check)
        }
    }

    /// The rescue-precision kinematics of a reduction call's lanes, on
    /// demand ([`V2Backend::reduce_refined`]); shared by the workers of a
    /// parallel reduction, hence `Sync`.
    pub trait RefinementSource<T>: Sync {
        /// The rescue carrier of the low parts.
        fn carrier(&self) -> RescueCarrier;
        /// The low parts of lane `row` of group `group` (one lane:
        /// `4N` shifts, `N²` invariants, `N` squared masses or `None`).
        fn lane(&self, group: usize, row: usize) -> RusticolResult<LaneRefinement<T>>;
    }

    /// A lane a backend re-reduced in `carrier` within its own reduction
    /// ([`V2Backend::take_local_rescues`]): lane `lane` of group `group` of
    /// the last reduction.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct LocalRescue {
        pub group: usize,
        pub lane: usize,
        pub carrier: RescueCarrier,
        /// The re-reduction's own relative error estimate.
        pub estimate: f64,
    }

    /// The rescue-precision kinematics of one group's lanes
    /// ([`V2Backend::reduce_refined`], NinjaRS's `FastRefinement`): the low
    /// parts, in the evaluation's carrier, of the lanes' inputs at the point
    /// improved in `carrier`, lane-major in the group's layouts. The value of
    /// an input in the rescue carrier is the group's value (its `hi`) plus
    /// the low part here, exactly up to the rounding of the low part
    /// (~2^-p |lo| for p bits of the evaluation's carrier); the low parts are
    /// not normalised against `hi` (the improvement moves components by many
    /// units of `hi`'s last place, measured up to 7e-11 relative on binary64
    /// `g g > g g g` points). An on-shell invariant is the bound leg mass
    /// exactly (as in `hi`), so an exactly zero `hi` has a zero low part.
    #[derive(Clone)]
    pub struct LaneRefinement<T> {
        pub carrier: RescueCarrier,
        /// `4N` per lane, as [`FamilyLanes::shifts`] (real).
        pub shifts: Vec<Complex<T>>,
        /// `N²` per lane, as [`FamilyLanes::s_matrix`] (real).
        pub s_matrix: Vec<Complex<T>>,
        /// `N` per lane, as [`FamilyLanes::masses`]; `None` when every
        /// squared mass of the group is exact in the evaluation's carrier.
        pub masses: Option<Vec<Complex<T>>>,
    }

    /// The improved points of one call, per (point, carrier)
    /// ([`RescueInputs::Improved`]): computed once, on first use, and shared
    /// by the lane rescue and the refinement ([`V2Options::refinement`]).
    pub(crate) type Cures = std::sync::Mutex<BTreeMap<(usize, RescueCarrier), Vec<Rational>>>;

    mod refine;
    use refine::{GroupsSource, Lows};
    pub use refine::{lane_refinements, refinement_residuals};

    /// Report count of the lanes whose rescue-precision kinematics the
    /// backend asked for ([`V2Options::refinement`]).
    pub const LANES_REFINED: &str = "lanes refined";
    /// Report count of the lanes the backend rescued within its own
    /// reduction ([`V2Backend::take_local_rescues`]).
    pub const LANES_LOCALLY_RESCUED: &str = "lanes rescued by the reduction";

    /// The point-level tracked-precision test (NinjaRS #15, defence in
    /// depth). A backend whose lane values carry the precision their carrier
    /// tracked through the reduction (NinjaRS's generic engine on an
    /// arbitrary-precision `Float`, whose operators round a sum to the bits
    /// that survive its cancellation and a product to its less precise
    /// factor) states it: the executor then sums, per Laurent coefficient
    /// `k` over every reduced lane of a point and every dependent column
    /// formed from one (lit-fold F1d), the absolute uncertainty `U_k` the
    /// tracked precisions imply and the moduli `A_k`
    /// ([`TrackedSums`]), and fails the point when `max_k U_k > 2^-r max_k
    /// A_k` ([`TrackedSums::refusal`]). Summed over the point, lanes of
    /// families that vanish identically (rounding noise of a few tracked
    /// bits at a regular point) weigh by their size, which a per-lane test
    /// cannot do; the maximum over the coefficients keeps the identically
    /// vanishing poles of a loop-induced amplitude from failing it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TrackedPrecision {
        /// The carrier's working precision, in bits.
        pub working: u32,
        /// The tracked bits `r` a point keeps at least: NinjaRS's rule for
        /// its master integrals at `working` bits (`ninjars_symbolica::
        /// required_tracked_bits`: `max(53, working / 4)`, at most
        /// `working / 2`).
        pub required: u32,
    }

    /// The reason text of a point the tracked-precision test fails starts
    /// with this.
    pub const TRACKED_PRECISION: &str = "NinjaRS tracked precision";

    /// The absolute uncertainty `|x| 2^-p_x + |y| 2^-p_y` of `z = x + iy`
    /// that the tracked precisions `p_x`, `p_y` of its parts imply (an
    /// exactly zero part contributes nothing).
    pub fn tracked_uncertainty<T: Carrier + Real>(z: &Complex<T>) -> T {
        // Each part exactly (a power of two divides it), the sum at the
        // larger precision.
        let bits = z.re.get_precision().max(z.im.get_precision());
        let part = |x: &T| {
            let mut u = if x.is_fully_zero() {
                x.zero()
            } else {
                x.norm() / x.from_i64(2).pow(u64::from(x.get_precision()))
            };
            u.set_precision(bits);
            u
        };
        part(&z.re) + &part(&z.im)
    }

    /// Per Laurent coefficient, the sums of [`TrackedPrecision`] over the
    /// lanes of one point: `U_k = Σ u(Ω_k)` ([`tracked_uncertainty`]) and
    /// `A_k = Σ (|re Ω_k| + |im Ω_k|)`. Each term enters at the working
    /// precision (lifted exactly): summed with the operators' own tracking,
    /// a term of few tracked bits would round the sum to its own precision.
    #[derive(Clone, Debug)]
    pub struct TrackedSums<T> {
        uncertainty: Vec<T>,
        moduli: Vec<T>,
    }

    impl<T> Default for TrackedSums<T> {
        fn default() -> Self {
            Self {
                uncertainty: Vec::new(),
                moduli: Vec::new(),
            }
        }
    }

    impl<T: Carrier + Real> TrackedSums<T> {
        /// Add one lane's Laurent coefficients, at `working` bits.
        pub fn add(&mut self, value: &[Complex<T>], working: u32) {
            let lifted = |mut x: T| {
                x.set_precision(working);
                x
            };
            for (k, z) in value.iter().enumerate() {
                if k == self.moduli.len() {
                    self.uncertainty.push(lifted(z.re.zero()));
                    self.moduli.push(lifted(z.re.zero()));
                }
                let part = |x: &T| lifted(x.norm());
                self.uncertainty[k] += &lifted(tracked_uncertainty(z));
                self.moduli[k] += &(part(&z.re) + &part(&z.im));
            }
        }

        /// The largest of `values` (None for none).
        fn largest(values: &[T]) -> Option<&T> {
            values.iter().reduce(|a, b| match b.real_cmp(a) {
                Some(std::cmp::Ordering::Greater) => b,
                _ => a,
            })
        }

        /// `log2(max_k A_k / max_k U_k)`, the tracked bits the point keeps;
        /// None without a nonzero uncertainty (no lane, or exact values).
        pub fn kept_bits(&self) -> Option<f64> {
            let uncertainty = Self::largest(&self.uncertainty)?;
            if uncertainty.is_fully_zero() {
                return None;
            }
            let moduli = Self::largest(&self.moduli)?;
            Some((moduli.clone() / uncertainty).to_f64().log2())
        }

        /// The point's failure when it keeps fewer tracked bits than `rule`
        /// requires (`max_k U_k > 2^-r max_k A_k`), else None.
        pub fn refusal(&self, rule: TrackedPrecision) -> Option<String> {
            let kept = self.kept_bits()?;
            (kept < f64::from(rule.required)).then(|| {
                format!(
                    "{TRACKED_PRECISION}: the point's lanes keep {kept:.1} tracked bits (their \
                     summed uncertainty against their summed moduli, largest Laurent coefficient), \
                     {} required at {} working bits; an amplitude that vanishes numerically (an \
                     integrated zero) is evaluated on the default route, with the rescue stack's \
                     \"scale\" metric or with reduction_unchecked=True",
                    rule.required, rule.working
                )
            })
        }
    }

    /// Modelled kernel work of the chosen forms of `steps` (complex
    /// multiply-adds per lane, as the `loop_v2_schedules` bench counts it).
    fn modelled_work<'a>(steps: impl Iterator<Item = &'a crate::loop_v2::plan::Step>) -> u64 {
        steps
            .map(|step| match (step.split.is_some(), step.costs) {
                (true, (_, Some(split))) => split.work,
                (_, (fused, _)) => fused.work,
            })
            .sum()
    }

    /// The dispatch order of a bucket chunk's families (Wave B §3.4): their
    /// positions by descending modelled work `costs`, ties in position
    /// order (deterministic).
    fn cost_order(costs: impl Iterator<Item = u64>) -> Vec<usize> {
        let mut order: Vec<(u64, usize)> = costs.enumerate().map(|(k, c)| (c, k)).collect();
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        order.into_iter().map(|(_, k)| k).collect()
    }

    /// Report stage and count of the term scale's unit-numerator reductions
    /// ([`V2Options::term_scale`]).
    pub const TERM_SCALE: &str = "term scale";
    pub const TERM_SCALE_LANES: &str = "term-scale lanes";
    /// Report count of the modelled dressing work (complex MAC per lane).
    const DRESSING_WORK: &str = "dressing work (modelled complex MAC per lane)";
    /// Report stage and count of `DressHalving`'s partner reconstruction
    /// (the family numerators whose partner columns were reconstructed).
    pub const PARTNER_RECONSTRUCTION: &str = "partner reconstruction";
    pub const PARTNER_FAMILIES: &str = "partner-reconstructed family numerators";
    /// Report count of the reduction lanes TIRust served by a paired
    /// contraction (a reconstructed partner's conjugate sums).
    pub const PAIRED_LANES: &str = "paired partner lanes";
    /// Report count of the chunk inputs dropped while still live (rebuilt
    /// when read again, `V2Options::input_budget`).
    pub const INPUTS_DROPPED: &str = "chunk inputs dropped early";
    /// Report count of the object rows a row liveness's compact step
    /// layouts do not store (Wave B §3.1).
    pub const COMPACT_OBJECT_ROWS: &str = "compact layout dropped object rows";
    /// Report count of the lane vectors (per lane) a row liveness's compact
    /// factor and current slabs do not store (Wave B §3.2).
    pub const COMPACT_INPUT_VECTORS: &str = "compact layout dropped input vectors";

    /// One point's family numerators: (family, loop orders, rank, per
    /// column the coefficients in the family's trie frame).
    pub type PointNumerators<T> = Vec<(usize, usize, usize, Vec<Vec<Complex<T>>>)>;

    /// One point of an evaluation.
    #[derive(Clone)]
    pub struct PointResult<T> {
        /// Raw Laurent integrals of every reduced lane (amplitude-mode
        /// plans: only with [`V2Options::raw_lanes`]).
        pub families: Vec<(LaneKey, Vec<Complex<T>>)>,
        /// The re-test integrals, when a check was asked (amplitude-mode
        /// plans: only with [`V2Options::raw_lanes`]).
        pub check: Option<Vec<(LaneKey, Vec<Complex<T>>)>>,
        /// Per observable column, the bare virtual `2 Re(i/(16π² avg) ΣΩ)`
        /// per Laurent coefficient (empty for amplitude-mode plans).
        pub bare: Vec<Vec<T>>,
        /// Per observable column, the re-test error budget (seeded plans).
        pub budget: Option<Vec<Vec<T>>>,
        /// Amplitude-mode plans (loop-induced, M-LIT LIT-AMP): per loop
        /// order and column, at `order * columns + column`, the bare loop
        /// amplitude `a = i/(16π²) Σ_f Ω_f` per Laurent coefficient, the
        /// families summed in lane order (family, then column); empty for
        /// seeded plans.
        pub amplitudes: Vec<Vec<Complex<T>>>,
        /// The re-test's amplitudes, when a check was asked.
        pub amplitude_check: Option<Vec<Vec<Complex<T>>>>,
        /// Per loop order and column `Σ_f |Ω_f − Ω'_f| / (16π²)` per
        /// coefficient: the amplitude's re-test budget in which no two
        /// families cancel (the caller forms the quadratic budget of |A|²
        /// with the counterterm kets and the colour metric).
        pub amplitude_budget: Option<Vec<Vec<T>>>,
        /// With [`V2Options::term_scale`], per loop order and column the
        /// term scale `Σ_f Σ_α |N_{f,α}| |I_{f,α}| / (16π²)` per
        /// coefficient: the amplitude's size before the reduction's own
        /// cancellations (the caller forms the per-row term floor with the
        /// counterterm kets and the colour metric); else empty.
        pub amplitude_scale: Vec<Vec<T>>,
        /// Numerical failures; a failed point has no values.
        pub failures: Vec<String>,
        /// The backend's measures of the point's refused lanes, where it
        /// states one ([`V2Backend::take_lane_measures`]); empty otherwise.
        pub measures: Vec<LaneMeasure>,
        /// The lanes of the point the lane rescue served ([`V2Options::
        /// rescue`]): the backend refused them in the evaluation's carrier
        /// and reduced them in this carrier; empty otherwise.
        pub rescued: Vec<(LaneKey, RescueCarrier)>,
        /// The lanes of the point the backend re-reduced in a higher carrier
        /// within its own reduction ([`V2Backend::take_local_rescues`]:
        /// NinjaRS's cancellation rescue, checked mode); their values are
        /// the backend's served values. Empty otherwise.
        pub local_rescued: Vec<(LaneKey, RescueCarrier, f64)>,
        /// The lanes of the point served without accuracy evidence, with the
        /// reason ([`V2Backend::take_uncertified`], also through the lane
        /// rescue): the point's value is returned, its accuracy is not
        /// established. Empty otherwise.
        pub uncertified: Vec<(LaneKey, &'static str)>,
        /// Of the lanes of `uncertified`, those whose served value comes with
        /// an absolute error bound per Laurent coefficient, in the lane's own
        /// units ([`V2Backend::take_uncertified_bounds`]); an uncertified lane
        /// absent here has no finite bound (one the lane rescue served, one
        /// outside NinjaRS's rescue domain). A check reading the point tests
        /// its residue together with these bounds.
        pub uncertified_bounds: Vec<(LaneKey, [f64; 3])>,
        /// The term scale's moments of the point the lane rescue served
        /// (`(family, monomial, carrier)`; review m3: apart from the lanes,
        /// whose keys they would share); empty otherwise.
        pub rescued_moments: Vec<(usize, usize, RescueCarrier)>,
    }

    /// Development measurements of one run: seconds per stage, work counts
    /// and the peak reals held per lane (chunk inputs: fused factors, split
    /// vertex tensors and currents; live open-loop objects of one family
    /// walk; numerators of one bucket chunk). Bytes per lane are the reals
    /// times `real_bytes` (heap limbs of arbitrary-precision reals excluded).
    #[derive(Clone, Debug, Default)]
    pub struct Report {
        pub seconds: BTreeMap<&'static str, f64>,
        pub counts: BTreeMap<&'static str, u64>,
        pub reals_per_lane: BTreeMap<&'static str, u64>,
        pub real_bytes: usize,
        pub lanes: usize,
        pub threads: usize,
    }

    impl Report {
        fn time(&mut self, stage: &'static str, start: Instant) {
            *self.seconds.entry(stage).or_default() += start.elapsed().as_secs_f64();
        }
        fn count(&mut self, name: &'static str, value: u64) {
            *self.counts.entry(name).or_default() += value;
        }
        fn peak(&mut self, name: &'static str, reals: usize, lanes: usize) {
            let value = (reals / lanes) as u64;
            let entry = self.reals_per_lane.entry(name).or_default();
            *entry = (*entry).max(value);
        }
    }

    /// A loaded plan with its lane count, thread pool and, optionally, the
    /// certified seed FFT of its seeds ([`SeedFourier`]).
    pub struct V2Executor {
        plan: Arc<LoopProgramV4>,
        lanes: usize,
        pool: rayon::ThreadPool,
        fourier: Option<Arc<SeedFourier>>,
        /// The latest row liveness formed ([`Self::live_rows`]): calls
        /// repeating its rows and families reuse it (one is kept).
        live: std::sync::Mutex<Option<Arc<LiveRows>>>,
    }

    macro_rules! with_lanes {
        ($lanes:expr, $f:ident :: <$t:ty>($($arg:expr),*)) => {
            match $lanes {
                1 => $f::<$t, 1>($($arg),*),
                2 => $f::<$t, 2>($($arg),*),
                4 => $f::<$t, 4>($($arg),*),
                8 => $f::<$t, 8>($($arg),*),
                16 => $f::<$t, 16>($($arg),*),
                32 => $f::<$t, 32>($($arg),*),
                other => Err(RusticolError::invalid_argument(format!(
                    "unsupported SIMD lane count {other} (1, 2, 4, 8, 16 or 32)"
                ))),
            }
        };
    }

    /// An executor's thread pool: `threads` workers (None: rayon's default,
    /// `RAYON_NUM_THREADS` else every core). The DoubleFloat and
    /// arbitrary-precision reduction builds Symbolica expressions on these
    /// workers: pyAmpliCol's library key unlocks them for their lifetime
    /// (`crate::licence`).
    /// An executor's thread pool (built by [`V2Executor::pool_for`]).
    pub type ExecutorPool = rayon::ThreadPool;

    fn executor_pool(threads: Option<usize>) -> RusticolResult<rayon::ThreadPool> {
        let mut builder =
            rayon::ThreadPoolBuilder::new().start_handler(|_| crate::licence::unlock_thread());
        if let Some(threads) = threads {
            // The bound, clamped to the threads the process may use.
            builder = builder.num_threads(crate::loop_artifact::effective_threads(threads));
        }
        builder
            .build()
            .map_err(|e| RusticolError::internal(e.to_string()))
    }

    impl V2Executor {
        /// `threads = None` uses the machine's parallelism.
        pub fn new(
            plan: Arc<LoopProgramV4>,
            lanes: usize,
            threads: Option<usize>,
        ) -> RusticolResult<Self> {
            if ![1, 2, 4, 8, 16, 32].contains(&lanes) {
                return Err(RusticolError::invalid_argument(format!(
                    "unsupported SIMD lane count {lanes} (1, 2, 4, 8, 16 or 32)"
                )));
            }
            Ok(Self {
                plan,
                lanes,
                pool: executor_pool(threads)?,
                fourier: None,
                live: std::sync::Mutex::new(None),
            })
        }

        /// An executor of the same loaded plan (and, with `fourier`, the same
        /// certified seed FFT), shared rather than decoded again, with its own
        /// lane count and thread pool.
        pub fn derive(
            &self,
            lanes: usize,
            threads: Option<usize>,
            fourier: bool,
        ) -> RusticolResult<Self> {
            let mut out = Self::new(self.plan.clone(), lanes, threads)?;
            if fourier {
                out.fourier = self.fourier.clone();
            }
            Ok(out)
        }

        /// Attach the plan's seed Fourier record (`plan_export.fourier_record`),
        /// certified on the plan's weights at load ([`SeedFourier::load`]).
        pub fn with_fourier(mut self, record: &[u8]) -> RusticolResult<Self> {
            self.fourier = Some(Arc::new(SeedFourier::load(record, &self.plan)?));
            Ok(self)
        }

        /// The certified seed FFT, if the executor has one.
        pub fn fourier(&self) -> Option<&SeedFourier> {
            self.fourier.as_deref()
        }

        pub fn plan(&self) -> &LoopProgramV4 {
            &self.plan
        }

        pub fn lanes(&self) -> usize {
            self.lanes
        }

        /// Bound this executor's later work to `threads` threads (None: rayon's
        /// default, `RAYON_NUM_THREADS` else every core): its pool is built
        /// again at that size (a pool of the same size is kept). The values
        /// do not depend on the count.
        pub fn set_threads(&mut self, threads: Option<usize>) -> RusticolResult<()> {
            if let Some(pool) = self.pool_for(threads)? {
                self.pool = pool;
            }
            Ok(())
        }

        /// The pool [`Self::set_threads`] would install for `threads` (None:
        /// this executor's pool already has that size), built and not
        /// installed: a caller rebuilding several executors builds every
        /// pool first and installs them only when all are built
        /// ([`Self::set_pool`]).
        pub fn pool_for(
            &self,
            threads: Option<usize>,
        ) -> RusticolResult<Option<rayon::ThreadPool>> {
            let wanted = threads.map(crate::loop_artifact::effective_threads);
            if wanted == Some(self.pool.current_num_threads()) {
                return Ok(None);
            }
            executor_pool(threads).map(Some)
        }

        /// Install a pool built by [`Self::pool_for`].
        pub fn set_pool(&mut self, pool: rayon::ThreadPool) {
            self.pool = pool;
        }

        /// The threads of this executor's pool.
        pub fn threads(&self) -> usize {
            self.pool.current_num_threads()
        }

        /// Run `op` on this executor's thread pool (its `threads` bound):
        /// parallel work inside it (the tree program's stages, its
        /// interferences) stays on these workers instead of the global pool.
        pub fn install<R: Send>(&self, op: impl FnOnce() -> R + Send) -> R {
            self.pool.install(op)
        }

        /// Every family numerator of every point (oracles O2, O4 and the
        /// comparison with the Python reference executor).
        pub fn numerators<T: Carrier>(
            &self,
            batch: &V2Batch<T>,
            zero: &T,
            schedule: Schedule,
        ) -> RusticolResult<Vec<PointNumerators<T>>> {
            batch.validate(&self.plan)?;
            self.pool.install(|| {
                with_lanes!(
                    self.lanes,
                    numerators_lanes::<T>(&self.plan, batch, zero, schedule)
                )
            })
        }

        /// The certified seed FFT an evaluation with `contraction` runs.
        fn contraction(&self, contraction: Contraction) -> RusticolResult<Option<&SeedFourier>> {
            Ok(match contraction {
                Contraction::Direct => None,
                Contraction::Auto => self.fourier.as_deref(),
                Contraction::Fft => Some(self.fourier.as_deref().ok_or_else(|| {
                    RusticolError::invalid_argument(
                        "the seed contraction 'fft' needs the plan's certified seed \
                         Fourier record (the plan has no certified orbit pair)",
                    )
                })?),
            })
        }

        /// The seeds `U0` of every point (the oracle of the seed
        /// contraction, DESIGN.md §7.3): per point, per seed key, its
        /// `rows × columns` values in object order, contracted as an
        /// evaluation with `contraction` contracts them.
        pub fn seed_values<T: Carrier + Real>(
            &self,
            batch: &V2Batch<T>,
            zero: &T,
            contraction: Contraction,
        ) -> RusticolResult<Vec<Vec<Vec<Complex<T>>>>> {
            batch.validate(&self.plan)?;
            let fourier = self.contraction(contraction)?;
            self.pool.install(|| {
                with_lanes!(
                    self.lanes,
                    seed_values_lanes::<T>(&self.plan, fourier, batch, zero)
                )
            })
        }

        /// Dress, reduce and assemble the bare virtual of every point.
        pub fn evaluate<T: Carrier + Real, B: V2Backend<T> + Send>(
            &self,
            batch: &V2Batch<T>,
            zero: &T,
            backend: &mut B,
            options: V2Options,
        ) -> RusticolResult<(Vec<PointResult<T>>, Report)> {
            self.evaluate_families(batch, zero, backend, options, None, None)
        }

        /// The per-call row liveness of an evaluation by `schedule` keeping
        /// the Born rows `rows` (one flag per plan row) and dressing the
        /// families `families` keeps (None: every family): the families
        /// pruned to the rows the kept rows reach and the input rows they
        /// read (`LiveRows`, DESIGN.md §8.5), or None when `rows` drops no
        /// seeded row or the schedule is not B (schedules M and F dress
        /// their own programs whole). [`Self::evaluate_families`] and the
        /// tree fill (`TreeProgram::live_rows`) take it. The latest one is
        /// kept and returned again for the same rows and families (and
        /// dropped before another one is formed).
        pub fn live_rows(
            &self,
            rows: &[bool],
            families: Option<&[bool]>,
            schedule: Schedule,
        ) -> RusticolResult<Option<Arc<LiveRows>>> {
            self.live_rows_inner(rows, families, schedule, false)
        }

        /// Internal row liveness for structurally zero Born rows (same cache
        /// and pruning as [`Self::live_rows`], without selection report counts).
        pub fn live_rows_structural(
            &self,
            rows: &[bool],
            families: Option<&[bool]>,
            schedule: Schedule,
        ) -> RusticolResult<Option<Arc<LiveRows>>> {
            self.live_rows_inner(rows, families, schedule, true)
        }

        /// Internal per-family optimal parity halving: caches a `LiveRows`
        /// pruned per family to that family's last-dressed eligible leg, with
        /// `structural: true` and `parity_fold: true`.
        pub fn live_rows_parity_scheme(
            &self,
            scheme: &crate::loop_v2::parity::ParityScheme,
            schedule: Schedule,
        ) -> RusticolResult<Option<Arc<LiveRows>>> {
            if schedule != Schedule::B || !scheme.is_certified() {
                return Ok(None);
            }
            let listed = b_families(&self.plan, None);
            let latest = self.live.lock().ok().and_then(|mut latest| {
                let hit = latest
                    .as_ref()
                    .filter(|live| {
                        live.rows == scheme.born_rows()
                            && live.listed() == listed
                            && live.structural()
                            && live.parity_fold()
                            && live.parity_matches(scheme.leg_masks(), scheme.family_legs())
                    })
                    .cloned();
                if hit.is_none() {
                    *latest = None;
                }
                hit
            });
            if latest.is_some() {
                return Ok(latest);
            }
            let live = self
                .plan
                .live_rows_parity_families(
                    scheme.born_rows(),
                    scheme.leg_masks(),
                    scheme.family_legs(),
                    &listed,
                )?
                .map(Arc::new);
            if let (Some(live), Ok(mut latest)) = (&live, self.live.lock()) {
                *latest = Some(live.clone());
            }
            Ok(live)
        }

        /// The row liveness of certified dressed-row partners
        /// (`DressHalving`, [`crate::loop_v2::parity::select_induced`]): every
        /// family pruned to the representative rows, its partner columns
        /// reconstructed by exact sign/swap after the dressing. Cached as
        /// [`Self::live_rows`] (one liveness kept).
        pub fn live_rows_induced(
            &self,
            partners: &Arc<crate::loop_v2::parity::InducedPartners>,
            schedule: Schedule,
        ) -> RusticolResult<Option<Arc<LiveRows>>> {
            if schedule != Schedule::B {
                return Ok(None);
            }
            let listed = b_families(&self.plan, None);
            let latest = self.live.lock().ok().and_then(|mut latest| {
                let hit = latest
                    .as_ref()
                    .filter(|live| {
                        live.listed() == listed
                            && live.induced().is_some_and(|cached| {
                                Arc::ptr_eq(cached, partners) || **cached == **partners
                            })
                    })
                    .cloned();
                if hit.is_none() {
                    *latest = None;
                }
                hit
            });
            if latest.is_some() {
                return Ok(latest);
            }
            let live = self
                .plan
                .live_rows_induced(partners, &listed)?
                .map(Arc::new);
            if let (Some(live), Ok(mut latest)) = (&live, self.live.lock()) {
                *latest = Some(live.clone());
            }
            Ok(live)
        }

        fn live_rows_inner(
            &self,
            rows: &[bool],
            families: Option<&[bool]>,
            schedule: Schedule,
            structural: bool,
        ) -> RusticolResult<Option<Arc<LiveRows>>> {
            if families.is_some_and(|kept| kept.len() != self.plan.families.len()) {
                return Err(RusticolError::invalid_argument(
                    "one family flag per plan family",
                ));
            }
            if schedule != Schedule::B {
                return Ok(None);
            }
            let mut listed = b_families(&self.plan, None);
            if let Some(kept) = families {
                listed.retain(|&f| kept[f]);
            }
            // A hit returns the latest; a miss drops it first, so one call
            // never holds two (the pruned copies are the bulk of one).
            let latest = self.live.lock().ok().and_then(|mut latest| {
                let hit = latest
                    .as_ref()
                    .filter(|live| {
                        live.rows == rows
                            && live.listed() == listed
                            && live.structural() == structural
                            && !live.parity_fold()
                            && live.induced().is_none()
                    })
                    .cloned();
                if hit.is_none() {
                    *latest = None;
                }
                hit
            });
            if latest.is_some() {
                return Ok(latest);
            }
            let live = if structural {
                self.plan.live_rows_structural(rows, &listed)?
            } else {
                self.plan.live_rows(rows, &listed)?
            }
            .map(Arc::new);
            if let (Some(live), Ok(mut latest)) = (&live, self.live.lock()) {
                *latest = Some(live.clone());
            }
            Ok(live)
        }

        /// [`Self::evaluate`] dressing only the families `families` keeps
        /// (one flag per plan family; None: every family): an evaluation
        /// whose seeds vanish on the other families (an evaluation-time
        /// selection's masks, `V2Executor.evaluate`) skips them, and their
        /// lanes are absent, as a plan without them has none. With `live`
        /// (`Self::live_rows` of the batch's kept Born rows and the same
        /// family mask; every other row's Born components vanish) each
        /// family runs its steps pruned to the live rows and the factors and
        /// currents are built on the rows those read; families left without
        /// a step are skipped too.
        pub fn evaluate_families<T: Carrier + Real, B: V2Backend<T> + Send>(
            &self,
            batch: &V2Batch<T>,
            zero: &T,
            backend: &mut B,
            options: V2Options,
            families: Option<&[bool]>,
            live: Option<&LiveRows>,
        ) -> RusticolResult<(Vec<PointResult<T>>, Report)> {
            batch.validate(&self.plan)?;
            if families.is_some_and(|kept| kept.len() != self.plan.families.len()) {
                return Err(RusticolError::invalid_argument(
                    "one family flag per plan family",
                ));
            }
            let threads = self.pool.current_num_threads();
            let fourier = self.contraction(options.contraction)?;
            self.pool.install(|| {
                let (results, mut report) = evaluate_lanes::<T>(
                    &self.plan, fourier, batch, zero, backend, options, families, live, self.lanes,
                )?;
                report.threads = threads;
                Ok((results, report))
            })
        }
    }

    fn seed_values_lanes<T: Carrier + Real, const L: usize>(
        plan: &LoopProgramV4,
        fourier: Option<&SeedFourier>,
        batch: &V2Batch<T>,
        zero: &T,
    ) -> RusticolResult<Vec<Vec<Vec<Complex<T>>>>> {
        let v = crate::loop_v2::kernels::lane_vector_len(L);
        let mut out = vec![Vec::new(); batch.points()];
        for chunk in chunks(batch.points(), L) {
            let data = LaneData::<T, L>::new(plan, batch, &chunk, zero)?;
            let mut seeds = match fourier {
                Some(fourier) => seeds_fourier(plan, fourier, &data),
                None => seeds(plan, &data),
            };
            seeds.materialise::<L>(zero);
            for (lane, &point) in chunk.iter().enumerate() {
                out[point] = seeds
                    .values()
                    .iter()
                    .map(|key| {
                        key.chunks(v)
                            .map(|vector| {
                                Complex::new(vector[lane].clone(), vector[L + lane].clone())
                            })
                            .collect()
                    })
                    .collect();
            }
        }
        Ok(out)
    }

    fn chunks(points: usize, lanes: usize) -> Vec<Vec<usize>> {
        (0..points)
            .collect::<Vec<_>>()
            .chunks(lanes)
            .map(<[usize]>::to_vec)
            .collect()
    }

    /// A bucket chunk: its families and the inputs they read.
    struct BucketChunk {
        families: Vec<usize>,
        reads: Reads,
    }

    /// Per chunk-input store (factors, vertex tensors, currents) and id, the
    /// bucket chunks reading it, ascending (compressed rows): whether a held
    /// input is still live and which chunk reads it next
    /// (`ChunkInputs::prepare_within`).
    struct ReadChunks([(Vec<u32>, Vec<u32>); 3]);

    impl ReadChunks {
        fn of(plan: &LoopProgramV4, chunks: &[BucketChunk]) -> Self {
            let lens = [
                plan.factors.len(),
                plan.vertex_instances.len(),
                plan.currents.len(),
            ];
            fn ids(chunk: &BucketChunk, store: usize) -> &[usize] {
                match store {
                    0 => &chunk.reads.factors,
                    1 => &chunk.reads.vertices,
                    _ => &chunk.reads.currents,
                }
            }
            Self(std::array::from_fn(|store| {
                let mut offsets = vec![0u32; lens[store] + 1];
                for chunk in chunks {
                    for &id in ids(chunk, store) {
                        offsets[id + 1] += 1;
                    }
                }
                for id in 0..lens[store] {
                    offsets[id + 1] += offsets[id];
                }
                let mut fill = offsets.clone();
                let mut reads = vec![0u32; offsets[lens[store]] as usize];
                for (k, chunk) in chunks.iter().enumerate() {
                    for &id in ids(chunk, store) {
                        reads[fill[id] as usize] = k as u32;
                        fill[id] += 1;
                    }
                }
                (offsets, reads)
            }))
        }

        fn reads(&self, store: usize, id: usize) -> &[u32] {
            let (offsets, reads) = &self.0[store];
            &reads[offsets[id] as usize..offsets[id + 1] as usize]
        }

        /// Whether input `id` of `store` is read by chunk `k` or a later one.
        fn live(&self, store: usize, id: usize, k: usize) -> bool {
            self.reads(store, id)
                .last()
                .is_some_and(|&j| j as usize >= k)
        }

        /// The first chunk after `k` reading input `id` of `store`
        /// (`usize::MAX`: none).
        fn next(&self, store: usize, id: usize, k: usize) -> usize {
            let reads = self.reads(store, id);
            let at = reads.partition_point(|&j| j as usize <= k);
            reads.get(at).map_or(usize::MAX, |&j| j as usize)
        }
    }

    /// The schedule-M graph an evaluation runs: the plan's under schedule M
    /// (possibly empty: no certified family), none otherwise.
    fn merged_of(plan: &LoopProgramV4, schedule: Schedule) -> RusticolResult<Option<&Merged>> {
        match schedule {
            Schedule::M => plan.merged.as_ref().map(Some).ok_or_else(|| {
                RusticolError::invalid_argument(
                    "the plan has no schedule M (it was exported without a merged graph)",
                )
            }),
            _ => Ok(None),
        }
    }

    /// The families schedule B dresses: all, or those schedule M leaves.
    fn b_families(plan: &LoopProgramV4, merged: Option<&Merged>) -> Vec<usize> {
        (0..plan.families.len())
            .filter(|f| merged.is_none_or(|m| m.families.binary_search(f).is_err()))
            .collect()
    }

    /// The lane vectors an amplitude-mode family's numerator and its
    /// reduction lanes take in one bucket chunk: per (loop order, column)
    /// its coefficients twice (the numerator, and the lanes' copy) and the
    /// lanes' kinematics (`4N` shifts, `N` masses, the scale and the `N²`
    /// invariants; `lanes_of`), one lane vector each (m-lit PLAN §2.b.3:
    /// byte-bounded numerator chunks for loop-induced, within
    /// [`V2Options::input_budget`]).
    fn numerator_vectors(plan: &LoopProgramV4, family: &Family) -> usize {
        let n = family.propagators();
        let per_column = 2 * ninjars::fast::tensor_layout::ncoeff(family.rank) + 5 * n + 1 + n * n;
        // The stored columns: a dressed-row family's (or row-pruned copy's)
        // support, else every observable column (`FamilyNumerator`).
        let stored = family
            .support
            .as_ref()
            .map_or(plan.columns, |support| support.columns.len());
        family
            .orders
            .len()
            .saturating_mul(stored)
            .saturating_mul(per_column)
    }

    /// Bucket chunks of `families` (ascending) in bucket order: runs of at
    /// most `size` families of one bucket whose chunk inputs take at most
    /// `vectors` lane vectors (a family alone may take more; `usize::MAX`:
    /// runs of `size`). In an amplitude-mode plan (loop-induced; decided
    /// once per plan) a family's numerator and reduction lanes count too
    /// ([`numerator_vectors`]): its many columns (rows × colour components)
    /// make them the largest objects of a chunk. `numerators`: their own
    /// budget in lane vectors (`Some(usize::MAX)`: none), or `None` to
    /// count them against `vectors` with the chunk inputs. Seeded plans
    /// keep their chunks.
    fn bucket_chunks(
        plan: &LoopProgramV4,
        size: usize,
        families: &[usize],
        vectors: usize,
        numerators: Option<usize>,
        live: Option<&LiveRows>,
    ) -> Vec<BucketChunk> {
        let bounded = vectors < usize::MAX;
        let counted = plan.amplitude && numerators.map_or(bounded, |cap| cap < usize::MAX);
        let lens = [
            plan.factors.len(),
            plan.vertex_instances.len(),
            plan.currents.len(),
        ];
        let mut seen: [Vec<u32>; 3] = if bounded {
            lens.map(|len| vec![0; len])
        } else {
            Default::default()
        };
        let mut stamp = 0u32;
        let mut parts: Vec<Vec<usize>> = Vec::new();
        for members in plan.buckets().values() {
            let mut current: Vec<usize> = Vec::new();
            // Lane vectors of the chunk inputs and of the numerators.
            let mut held = 0usize;
            let mut held_numerators = 0usize;
            stamp += 1;
            for &f in members {
                if families.binary_search(&f).is_err() {
                    continue;
                }
                let family = family_of(plan, live, f);
                let ids = [&family.factors, &family.vertices, &family.currents];
                // The lane vectors `f` adds to a chunk holding the `stamp`ed ids.
                let new = |seen: &[Vec<u32>; 3], stamp: u32| -> usize {
                    if !bounded {
                        return 0;
                    }
                    let compact = live.map(|live| &*live.compact);
                    let mut total = 0usize;
                    for (store, ids) in ids.iter().enumerate() {
                        for &id in ids.iter() {
                            if seen[store][id] != stamp {
                                total = total
                                    .saturating_add(input_vectors_in(plan, compact, store, id));
                            }
                        }
                    }
                    total
                };
                let numerator = if counted {
                    numerator_vectors(plan, family)
                } else {
                    0
                };
                let over = |add: usize| match numerators {
                    None => held
                        .saturating_add(held_numerators)
                        .saturating_add(add)
                        .saturating_add(numerator)
                        > vectors,
                    Some(cap) => {
                        held.saturating_add(add) > vectors
                            || held_numerators.saturating_add(numerator) > cap
                    }
                };
                let mut add = new(&seen, stamp);
                if !current.is_empty() && (current.len() >= size.max(1) || over(add)) {
                    parts.push(std::mem::take(&mut current));
                    stamp += 1;
                    held = 0;
                    held_numerators = 0;
                    add = new(&seen, stamp);
                }
                if bounded {
                    for (store, ids) in ids.iter().enumerate() {
                        for &id in ids.iter() {
                            seen[store][id] = stamp;
                        }
                    }
                }
                held = held.saturating_add(add);
                held_numerators = held_numerators.saturating_add(numerator);
                current.push(f);
            }
            if !current.is_empty() {
                parts.push(current);
            }
        }
        parts
            .into_iter()
            .map(|families| BucketChunk {
                reads: Reads::of_families(families.iter().map(|&f| family_of(plan, live, f))),
                families,
            })
            .collect()
    }

    /// Plan family `f`, or its copy pruned to an evaluation's live rows.
    fn family_of<'a>(plan: &'a LoopProgramV4, live: Option<&'a LiveRows>, f: usize) -> &'a Family {
        live.and_then(|live| live.family(f))
            .unwrap_or(&plan.families[f])
    }

    /// Dress every family of `chunk` on one chunk of lanes (schedule B);
    /// `bound`: the chunk's index, the bucket chunks' reads and the reals
    /// the chunk inputs hold where they can (none: unbounded).
    #[allow(clippy::too_many_arguments)]
    fn dress_families<T: Carrier, const L: usize>(
        plan: &LoopProgramV4,
        chunk: &BucketChunk,
        inputs: &mut ChunkInputs<T>,
        seeds: &crate::loop_v2::seeds::Seeds<T>,
        data: &LaneData<T, L>,
        report: &mut Report,
        bound: Option<(usize, &ReadChunks, usize)>,
        live: Option<&LiveRows>,
        workspaces: &Workspaces<T>,
        evaluation: bool,
    ) -> RusticolResult<Vec<FamilyNumerator<T>>> {
        let families = &chunk.families;
        let start = Instant::now();
        match bound {
            Some((k, reads, budget)) => {
                let dropped = inputs.prepare_within(
                    plan,
                    data,
                    &chunk.reads,
                    budget,
                    |store, id| reads.live(store, id, k),
                    |store, id| reads.next(store, id, k),
                );
                if dropped > 0 {
                    report.count(INPUTS_DROPPED, dropped as u64);
                }
            }
            // One chunk: every input it reads is live.
            None => inputs.prepare(plan, data, &chunk.reads, &chunk.reads),
        }
        report.time("factors", start);
        report.peak(
            "chunk inputs (factors, vertex tensors, currents)",
            inputs.reals(),
            L,
        );
        report.count("factors", chunk.reads.factors.len() as u64);
        report.count("vertex tensors", chunk.reads.vertices.len() as u64);
        let start = Instant::now();
        let inputs = &*inputs;
        // Cost-balanced dispatch (Wave B §3.4): the chunk's families run
        // most expensive first (their modelled work, recounted for a
        // row-pruned copy), one task each, so a long walk starts before the
        // short ones fill the workers; the runs are put back in family
        // order before anything reads them (scatter, the first error,
        // reduction, report and every sum), so the outputs are those of
        // the plain family order. The bucket chunk itself is unchanged.
        // Certified dressed-row partners (`DressHalving`): a family whose
        // dependent columns are not closed under the partner map closes
        // every column (its partners are reconstructed from them).
        let induced = live.and_then(LiveRows::induced);
        let run = |k: usize| {
            let f = families[k];
            run_family_on::<T, L>(
                plan,
                f,
                family_of(plan, live, f),
                inputs,
                seeds,
                data,
                workspaces,
                // An evaluation does not close its dependent columns
                // (formed after the reduction); every numerator is
                // complete otherwise (`numerators`).
                evaluation
                    .then(|| family_dependents(plan, &plan.families[f]))
                    .flatten()
                    .filter(|_| induced.is_none_or(|partners| !partners.closes_all(f))),
            )
        };
        // One worker (or one family): the families in their own order on
        // the calling thread, no cost order, tasks or re-sorting.
        let runs: Vec<RusticolResult<_>> =
            if families.len() <= 1 || rayon::current_num_threads() <= 1 {
                (0..families.len()).map(&run).collect()
            } else {
                let order = cost_order(families.iter().map(|&f| {
                    modelled_work(family_of(plan, live, f).steps.iter())
                }));
                let mut runs: Vec<(usize, RusticolResult<_>)> = order
                    .par_iter()
                    .with_max_len(1)
                    .map(|&k| (k, run(k)))
                    .collect();
                runs.sort_unstable_by_key(|&(k, _)| k);
                runs.into_iter().map(|(_, run)| run).collect()
            };
        let runs = runs.into_iter().collect::<RusticolResult<Vec<_>>>()?;
        report.time("dressing", start);
        let peak = runs.iter().map(|run| run.peak_reals).max().unwrap_or(0);
        report.peak("open objects (one family walk)", peak, L);
        report.count(
            "closure columns",
            runs.iter().map(|run| run.closures as u64).sum(),
        );
        report.count("families", families.len() as u64);
        let steps = || {
            families
                .iter()
                .flat_map(|&f| &family_of(plan, live, f).steps)
        };
        report.count("steps", steps().count() as u64);
        report.count(
            "split steps",
            steps().filter(|s| s.split.is_some()).count() as u64,
        );
        report.count(DRESSING_WORK, modelled_work(steps()));
        let mut numerators: Vec<_> = runs.into_iter().map(|run| run.numerator).collect();
        if live.is_some_and(LiveRows::parity_fold) {
            for numerator in &mut numerators {
                numerator.parity_fold_imag_double::<L>(&data.zero);
            }
        }
        // `DressHalving`: the partner columns of every family numerator,
        // reconstructed by exact sign/swap from the representative columns
        // before anything reads them (scatter, reduction, checks, rescue).
        if let Some(partners) = induced {
            let start = Instant::now();
            numerators = numerators
                .into_par_iter()
                .map(|numerator| {
                    let template = &plan.families[numerator.family];
                    numerator.with_partners::<L>(template, partners, &workspaces.numerators)
                })
                .collect();
            report.time(PARTNER_RECONSTRUCTION, start);
            report.count(PARTNER_FAMILIES, numerators.len() as u64);
        }
        report.peak(
            "family numerators (one bucket chunk)",
            numerators.iter().map(FamilyNumerator::reals).sum(),
            L,
        );
        Ok(numerators)
    }

    fn numerators_lanes<T: Carrier, const L: usize>(
        plan: &LoopProgramV4,
        batch: &V2Batch<T>,
        zero: &T,
        schedule: Schedule,
    ) -> RusticolResult<Vec<PointNumerators<T>>> {
        let mut out: Vec<PointNumerators<T>> = vec![Vec::new(); batch.points()];
        let mut report = Report::default();
        let merged = merged_of(plan, schedule)?;
        let workspaces = Workspaces::new(rayon::current_num_threads(), zero);
        for points in chunks(batch.points(), L) {
            let data = LaneData::<T, L>::new(plan, batch, &points, zero)?;
            let mut seeds = seeds(plan, &data);
            if schedule != Schedule::B || merged.is_some() {
                seeds.materialise::<L>(zero);
            }
            let mut inputs = ChunkInputs::new(plan);
            let numerators = match schedule {
                Schedule::B | Schedule::M => {
                    let families = b_families(plan, merged);
                    let reads = Reads::of(plan, &families);
                    let chunk = BucketChunk { families, reads };
                    let mut numerators = dress_families(
                        plan,
                        &chunk,
                        &mut inputs,
                        &seeds,
                        &data,
                        &mut report,
                        None,
                        None,
                        &workspaces,
                        false,
                    )?;
                    if let Some(merged) = merged {
                        let parts = parts(merged, DEFAULT_PART_CHUNKS, plan);
                        run_merged(plan, &parts, &mut inputs, &seeds, &data, |done| {
                            numerators.extend(done);
                            Ok(())
                        })?;
                    }
                    numerators
                }
                Schedule::F => {
                    let needed = Reads {
                        factors: forward_factors(plan),
                        ..Reads::default()
                    };
                    inputs.prepare(plan, &data, &needed, &needed);
                    run_forward(plan, &inputs.factors, &seeds, &data)?.0
                }
            };
            for (lane, &point) in points.iter().enumerate() {
                for numerator in &numerators {
                    let family = &plan.families[numerator.family];
                    for (k, &order) in family.orders.iter().enumerate() {
                        let columns = (0..plan.columns)
                            .map(|o| numerator.lane::<L>(k, o, lane))
                            .collect();
                        out[point].push((numerator.family, order, family.rank, columns));
                    }
                }
            }
        }
        Ok(out)
    }

    /// The reduction lanes of one family numerator on a chunk of lanes,
    /// skipping points that failed already (a non-finite numerator fails its
    /// point here). Shifts `p(mask)` and invariants `s[mask]` (`p(mask)²`, or
    /// the squared mass of the leg whose mass shell fixes it) are the chunk's
    /// exact invariants cast once per mask ([`LaneData`]); an on-shell
    /// invariant thus equals the cast squared mass of its propagators bit for
    /// bit, as the masters' exact on-shell tests require.
    fn lanes_of<T: Carrier, const L: usize>(
        plan: &LoopProgramV4,
        masses: &[Complex<T>],
        scales: &[Complex<T>],
        numerator: &FamilyNumerator<T>,
        data: &LaneData<T, L>,
        shared: bool,
        failures: &mut [Vec<String>],
    ) -> FamilyLanes<T> {
        lanes_with(
            plan,
            masses,
            scales,
            numerator,
            data,
            shared,
            failures,
            |failures, point| !failures[point].is_empty(),
            |failures, point, failure| failures[point].push(failure),
        )
    }

    /// [`lanes_of`] with the failures read and recorded through `state`:
    /// `failed(state, point)` skips a point, `fail(state, point, failure)`
    /// records a non-finite numerator.
    ///
    /// The lanes are emitted lane by lane (then loop orders, then stored
    /// columns), the accumulators read in their own order: one pass over
    /// each stored block finds the lanes it is non-zero on, a second
    /// transposes it into those lanes' coefficient slabs, each slab value
    /// written exactly once (no zero fill: every block has exactly the
    /// family's monomials). Every output vector is sized exactly before it
    /// is filled, and a lane's kinematics (`4N` shifts, `N²` invariants) and
    /// the family's masses are cast once: with `shared` stored once per
    /// lane with lanes as one kinematic row (`FamilyLanes::kinematics`),
    /// else copied into each of its lanes.
    #[allow(clippy::too_many_arguments)]
    fn lanes_with<T: Carrier, S: ?Sized, const L: usize>(
        plan: &LoopProgramV4,
        masses: &[Complex<T>],
        scales: &[Complex<T>],
        numerator: &FamilyNumerator<T>,
        data: &LaneData<T, L>,
        shared: bool,
        state: &mut S,
        failed: impl Fn(&S, usize) -> bool,
        mut fail: impl FnMut(&mut S, usize, String),
    ) -> FamilyLanes<T> {
        let family = &plan.families[numerator.family];
        let n = family.propagators();
        let v = 2 * L;
        let mut lanes = FamilyLanes {
            family: numerator.family,
            propagators: n,
            rank: family.rank,
            points: Vec::new(),
            keys: Vec::new(),
            shifts: Vec::new(),
            masses: Vec::new(),
            scales: Vec::new(),
            s_matrix: Vec::new(),
            coefficients: Vec::new(),
            partners: Vec::new(),
            kinematics: Vec::new(),
        };
        // The lanes that take part, with the failures recorded in lane
        // order (a non-finite numerator fails its point here).
        let finite = numerator.finite_lanes::<L>();
        let mut live = [false; L];
        for lane in 0..data.active {
            let point = data.points[lane];
            if failed(state, point) {
                continue;
            }
            if !finite[lane] {
                fail(
                    state,
                    point,
                    format!("family {}: non-finite numerator", numerator.family),
                );
                continue;
            }
            live[lane] = true;
        }
        if !live.contains(&true) {
            return lanes;
        }
        // The stored columns (a dressed-row family's support, lit-dress
        // lever D) are those that can be non-zero; an all-zero column has no
        // lane. A dependent column (lit-fold F1d, `plan::Dependents`) has no
        // lane: it is formed from its representative's after the reduction.
        // Per (loop orders, stored column) entry, in emission order, the
        // lanes its block is non-zero on (one pass over the block).
        let dependents = family_dependents(plan, family);
        let wanted = live.iter().filter(|&&l| l).count();
        let mut entries: Vec<(usize, usize, usize, usize, [bool; L])> = Vec::new();
        let mut counts = [0usize; L];
        for (k, &order) in family.orders.iter().enumerate() {
            let skip = dependents.map(|d| d.dependent[k].as_slice());
            for (slot, column) in numerator.stored() {
                if skip.is_some_and(|skip| skip[column]) {
                    continue;
                }
                let block = numerator.block::<L>(k, slot);
                let mut nonzero = [false; L];
                let mut found = 0;
                for z in block.chunks_exact(v) {
                    for l in 0..L {
                        if live[l]
                            && !nonzero[l]
                            && !(z[l].is_fully_zero() && z[L + l].is_fully_zero())
                        {
                            nonzero[l] = true;
                            found += 1;
                        }
                    }
                    if found == wanted {
                        break;
                    }
                }
                if found == 0 {
                    continue;
                }
                for l in 0..L {
                    counts[l] += usize::from(nonzero[l]);
                }
                entries.push((k, order, slot, column, nonzero));
            }
        }
        let total: usize = counts.iter().sum();
        if total == 0 {
            return lanes;
        }
        // `DressHalving`: per entry its representative entry and phase when
        // it is a reconstructed partner column.
        let pairing: Vec<Option<(usize, crate::loop_v2::parity::PartnerPhase)>> =
            match &numerator.partners {
                Some(partners) => {
                    let at: BTreeMap<(usize, usize), usize> = entries
                        .iter()
                        .enumerate()
                        .map(|(e, &(k, _, _, column, _))| ((k, column), e))
                        .collect();
                    entries
                        .iter()
                        .map(|&(k, order, _, column, _)| {
                            let (source, phase) = partners.source(order, column)?;
                            at.get(&(k, source)).map(|&e| (e, phase))
                        })
                        .collect()
                }
                None => Vec::new(),
            };
        let mut emitted = vec![u32::MAX; if pairing.is_empty() { 0 } else { entries.len() }];
        let monomials = ninjars::fast::tensor_layout::ncoeff(family.rank);
        // One kinematic row per lane with lanes (shared), else per lane.
        let rows = if shared {
            counts.iter().filter(|&&c| c > 0).count()
        } else {
            total
        };
        lanes.points.reserve_exact(total);
        lanes.keys.reserve_exact(total);
        if shared {
            lanes.kinematics.reserve_exact(total);
        }
        lanes.shifts.reserve_exact(rows * 4 * n);
        lanes.masses.reserve_exact(rows * n);
        lanes.scales.reserve_exact(rows);
        lanes.s_matrix.reserve_exact(rows * n * n);
        // The kinematics, cast once: the family's masses, and per lane with
        // lanes its shifts and invariants.
        let real = |x: &T| Complex::new(x.clone(), data.zero.clone());
        let masks = family.shift_masks();
        let shifts: Vec<_> = masks.iter().map(|&mask| data.momentum(mask)).collect();
        let squares: Vec<_> = masks
            .iter()
            .flat_map(|&a| masks.iter().map(move |&b| a ^ b))
            .map(|mask| data.square(mask))
            .collect();
        let family_masses: Vec<Complex<T>> = family
            .sequence
            .iter()
            .map(|&(_, mass)| masses[mass].clone())
            .collect();
        let mut lane_shifts: Vec<Complex<T>> = Vec::with_capacity(4 * n);
        let mut lane_squares: Vec<Complex<T>> = Vec::with_capacity(n * n);
        // Each lane's first coefficient (lane-major: lane, entry, monomial).
        let mut next = [0usize; L];
        let mut at = 0;
        for lane in 0..L {
            next[lane] = at;
            at += counts[lane] * monomials;
            if counts[lane] == 0 {
                continue;
            }
            let point = data.points[lane];
            lane_shifts.clear();
            for shift in &shifts {
                lane_shifts.extend((0..4).map(|mu| real(&shift[mu * v + lane])));
            }
            lane_squares.clear();
            lane_squares.extend(squares.iter().map(|square| real(&square[lane])));
            emitted.fill(u32::MAX);
            let row = u32::try_from(lanes.scales.len()).expect("kinematic rows exceed u32");
            if shared {
                lanes.shifts.extend_from_slice(&lane_shifts);
                lanes.masses.extend_from_slice(&family_masses);
                lanes.scales.push(scales[lane].clone());
                lanes.s_matrix.extend_from_slice(&lane_squares);
            }
            for (e, &(_, order, _, column, nonzero)) in entries.iter().enumerate() {
                if !nonzero[lane] {
                    continue;
                }
                if !emitted.is_empty() {
                    emitted[e] = u32::try_from(lanes.keys.len()).expect("lanes exceed u32");
                }
                lanes.points.push(point);
                lanes.keys.push(LaneKey {
                    family: numerator.family,
                    order,
                    column,
                });
                if shared {
                    lanes.kinematics.push(row);
                } else {
                    lanes.shifts.extend_from_slice(&lane_shifts);
                    lanes.masses.extend_from_slice(&family_masses);
                    lanes.scales.push(scales[lane].clone());
                    lanes.s_matrix.extend_from_slice(&lane_squares);
                }
            }
            for (e, pair) in pairing.iter().enumerate() {
                if let Some((r, phase)) = *pair
                    && emitted[e] != u32::MAX
                    && emitted[r] != u32::MAX
                {
                    lanes.partners.push(LanePartner {
                        representative: emitted[r],
                        partner: emitted[e],
                        phase,
                    });
                }
            }
        }
        // The coefficients: each block read once, in its own order, into the
        // slabs of the lanes it is non-zero on. Lane `l`'s slab is
        // `[next[l], next[l] + counts[l] * monomials)` (disjoint, covering
        // `0..total * monomials` in lane order), and each of its `counts[l]`
        // entries writes the next `monomials` values of it: every value is
        // written exactly once.
        let mut coefficients: Vec<Complex<T>> = Vec::with_capacity(total * monomials);
        {
            let out = &mut coefficients.spare_capacity_mut()[..total * monomials];
            for &(k, _, slot, _, nonzero) in &entries {
                let block = numerator.block::<L>(k, slot);
                assert_eq!(
                    block.len(),
                    monomials * v,
                    "a stored block has the family's monomials"
                );
                for (a, z) in block.chunks_exact(v).enumerate() {
                    for l in 0..L {
                        if nonzero[l] {
                            out[next[l] + a].write(Complex::new(z[l].clone(), z[L + l].clone()));
                        }
                    }
                }
                for l in 0..L {
                    if nonzero[l] {
                        next[l] += monomials;
                    }
                }
            }
        }
        // SAFETY: the `total * monomials` values were each written above
        // (see the slab layout); a panic before this point leaks the written
        // values, never exposes an unwritten one.
        unsafe { coefficients.set_len(total * monomials) };
        lanes.coefficients = coefficients;
        lanes
    }

    /// The lane-outer scatter [`lanes_with`] replaced (each lane scanning
    /// every block): the reference its output is compared with bit for bit.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn lanes_with_reference<T: Carrier, S: ?Sized, const L: usize>(
        plan: &LoopProgramV4,
        masses: &[Complex<T>],
        scales: &[Complex<T>],
        numerator: &FamilyNumerator<T>,
        data: &LaneData<T, L>,
        state: &mut S,
        failed: impl Fn(&S, usize) -> bool,
        mut fail: impl FnMut(&mut S, usize, String),
    ) -> FamilyLanes<T> {
        let family = &plan.families[numerator.family];
        let n = family.propagators();
        let masks = family.shift_masks();
        let v = 2 * L;
        let real = |x: &T| Complex::new(x.clone(), data.zero.clone());
        let shifts: Vec<_> = masks.iter().map(|&mask| data.momentum(mask)).collect();
        let squares: Vec<_> = masks
            .iter()
            .flat_map(|&a| masks.iter().map(move |&b| a ^ b))
            .map(|mask| data.square(mask))
            .collect();
        let mut lanes = FamilyLanes {
            family: numerator.family,
            propagators: n,
            rank: family.rank,
            points: Vec::new(),
            keys: Vec::new(),
            shifts: Vec::new(),
            masses: Vec::new(),
            scales: Vec::new(),
            s_matrix: Vec::new(),
            coefficients: Vec::new(),
            partners: Vec::new(),
            kinematics: Vec::new(),
        };
        // One pass over the accumulators gives every lane's finiteness; the
        // stored columns (a dressed-row family's support, lit-dress lever D)
        // are those that can be non-zero, read in column order straight into
        // the lanes (an all-zero column has no lane, as before). A dependent
        // column (lit-fold F1d, `plan::Dependents`) has no lane: it is formed
        // from its representative's after the reduction.
        let finite = numerator.finite_lanes::<L>();
        let dependents = family_dependents(plan, family);
        for lane in 0..data.active {
            let point = data.points[lane];
            if failed(state, point) {
                continue;
            }
            if !finite[lane] {
                fail(
                    state,
                    point,
                    format!("family {}: non-finite numerator", numerator.family),
                );
                continue;
            }
            for (k, &order) in family.orders.iter().enumerate() {
                let skip = dependents.map(|d| d.dependent[k].as_slice());
                for (slot, column) in numerator.stored() {
                    if skip.is_some_and(|skip| skip[column]) {
                        continue;
                    }
                    let block = numerator.block::<L>(k, slot);
                    if block
                        .chunks_exact(v)
                        .all(|z| z[lane].is_fully_zero() && z[L + lane].is_fully_zero())
                    {
                        continue;
                    }
                    let coefficients = block
                        .chunks_exact(v)
                        .map(|z| Complex::new(z[lane].clone(), z[L + lane].clone()));
                    lanes.points.push(point);
                    lanes.keys.push(LaneKey {
                        family: numerator.family,
                        order,
                        column,
                    });
                    for shift in &shifts {
                        lanes
                            .shifts
                            .extend((0..4).map(|mu| real(&shift[mu * v + lane])));
                    }
                    lanes.masses.extend(
                        family
                            .sequence
                            .iter()
                            .map(|&(_, mass)| masses[mass].clone()),
                    );
                    lanes.scales.push(scales[lane].clone());
                    lanes
                        .s_matrix
                        .extend(squares.iter().map(|square| real(&square[lane])));
                    lanes.coefficients.extend(coefficients);
                }
            }
        }
        lanes
    }

    /// The reduction lanes of a bucket chunk's family numerators (the
    /// groups with lanes, in numerator order): [`lanes_of`] of each in turn,
    /// a point failed by one numerator skipped by the later ones. On several
    /// threads the numerators scatter in parallel, each against the
    /// failures at entry, and are merged in numerator order: a point a
    /// numerator fails loses the later numerators' lanes and failures, as
    /// in turn, so the groups and failures do not depend on the count.
    /// `shared`: the lanes read shared kinematic rows
    /// ([`V2Backend::shared_kinematics`]).
    fn scatter_lanes<T: Carrier, const L: usize>(
        plan: &LoopProgramV4,
        masses: &[Complex<T>],
        scales: &[Complex<T>],
        numerators: &[FamilyNumerator<T>],
        data: &LaneData<T, L>,
        shared: bool,
        failures: &mut [Vec<String>],
    ) -> Vec<FamilyLanes<T>> {
        if numerators.len() < 2 || rayon::current_num_threads() < 2 {
            return numerators
                .iter()
                .map(|numerator| {
                    lanes_of(plan, masses, scales, numerator, data, shared, failures)
                })
                .filter(|group| !group.keys.is_empty())
                .collect();
        }
        let entry: &[Vec<String>] = failures;
        // Per numerator its lanes and the failures it found (point, why).
        type Scattered<T> = (FamilyLanes<T>, Vec<(usize, String)>);
        let scattered: Vec<Scattered<T>> = numerators
            .par_iter()
            .map(|numerator| {
                let mut new = Vec::new();
                let group = lanes_with(
                    plan,
                    masses,
                    scales,
                    numerator,
                    data,
                    shared,
                    &mut new,
                    |_, point| !entry[point].is_empty(),
                    |new: &mut Vec<(usize, String)>, point, failure| new.push((point, failure)),
                );
                (group, new)
            })
            .collect();
        // Points failed within this chunk, by the numerators merged so far.
        let mut failed_here: Vec<usize> = Vec::new();
        let mut groups = Vec::with_capacity(scattered.len());
        for (mut group, new) in scattered {
            if !failed_here.is_empty() {
                group.retain_points(|point| !failed_here.contains(&point));
            }
            for (point, failure) in new {
                if !failed_here.contains(&point) {
                    failures[point].push(failure);
                    failed_here.push(point);
                }
            }
            if !group.keys.is_empty() {
                groups.push(group);
            }
        }
        groups
    }

    /// The dependent columns of a dressed-row family (lit-fold F1d,
    /// [`crate::loop_v2::plan::Dependents`], derived by its first
    /// reduction), or `None` when every stored column is reduced (seeded
    /// plans, families without one).
    fn family_dependents<'a>(
        plan: &LoopProgramV4,
        family: &'a Family,
    ) -> Option<&'a crate::loop_v2::plan::Dependents> {
        if !plan.dressed {
            return None;
        }
        let dependents = family.dependents.get_or_init(|| plan.dependents_of(family));
        (!dependents.is_empty()).then_some(dependents)
    }

    /// The dependent columns of one family as a reduction forms them
    /// (lit-fold F1d): the family's [`crate::loop_v2::plan::Dependents`]
    /// with each exact `c` cast to the carrier once.
    struct Formed<'a, T> {
        family: &'a Family,
        dependents: &'a crate::loop_v2::plan::Dependents,
        /// Per accumulator, per entry of `dependents.columns[k]`: `c`
        /// (re, and im unless it is exactly zero) and `|c|`.
        factors: Vec<Vec<(T, Option<T>, T)>>,
    }

    impl<'a, T: Carrier + Real> Formed<'a, T> {
        fn of<const L: usize>(
            plan: &'a LoopProgramV4,
            family: usize,
            data: &LaneData<T, L>,
        ) -> Option<Self> {
            Self::with(plan, family, &data.zero)
        }

        /// [`Self::of`] in the carrier of `zero`.
        fn with(plan: &'a LoopProgramV4, family: usize, zero: &T) -> Option<Self> {
            let family = &plan.families[family];
            let dependents = family_dependents(plan, family)?;
            let factors = dependents
                .columns
                .iter()
                .map(|list| {
                    list.iter()
                        .map(|(_, _, [re, im])| {
                            let (x, y) = (cast(zero, re), cast(zero, im));
                            let size = Complex::new(x.clone(), y.clone()).norm().re;
                            (x, (!im.is_zero()).then_some(y), size)
                        })
                        .collect()
                })
                .collect();
            Some(Self {
                family,
                dependents,
                factors,
            })
        }

        /// The accumulator of `key`'s loop orders.
        fn accumulator(&self, key: &LaneKey) -> usize {
            self.family
                .orders
                .iter()
                .position(|&order| order == key.order)
                .expect("a lane of the family's loop orders")
        }

        /// Push the dependents of `key`'s column: `c value` (a real `c`
        /// scales both parts) under their own keys.
        fn push(&self, key: &LaneKey, value: &[Complex<T>], out: &mut LaneValues<T>) {
            let k = self.accumulator(key);
            for e in self.dependents.of(k, key.column) {
                let (_, column, _) = &self.dependents.columns[k][e];
                let (re, im, _) = &self.factors[k][e];
                let key = LaneKey {
                    column: *column as usize,
                    ..*key
                };
                match im {
                    None => out.push_from(
                        key,
                        value
                            .iter()
                            .map(|z| Complex::new(re.clone() * &z.re, re.clone() * &z.im)),
                    ),
                    Some(im) => {
                        let factor = Complex::new(re.clone(), im.clone());
                        out.push_from(key, value.iter().map(|z| factor.clone() * z));
                    }
                }
            }
        }

        /// The dependents of `key`'s column with `|c|`.
        fn sizes(&self, key: &LaneKey) -> Vec<(usize, T)> {
            let k = self.accumulator(key);
            self.dependents
                .of(k, key.column)
                .map(|e| {
                    (
                        self.dependents.columns[k][e].1 as usize,
                        self.factors[k][e].2.clone(),
                    )
                })
                .collect()
        }
    }

    /// The reduced lanes of one point, flat: per lane its key and its
    /// Laurent values, the values of every lane in one buffer (no buffer
    /// per lane), in the order they were added.
    struct LaneValues<T> {
        keys: Vec<LaneKey>,
        /// Per lane the end of its values in `values`.
        ends: Vec<usize>,
        values: Vec<Complex<T>>,
    }

    impl<T> Default for LaneValues<T> {
        fn default() -> Self {
            Self {
                keys: Vec::new(),
                ends: Vec::new(),
                values: Vec::new(),
            }
        }
    }

    impl<T: Clone> LaneValues<T> {
        fn len(&self) -> usize {
            self.keys.len()
        }

        /// Append a lane.
        fn push(&mut self, key: LaneKey, value: &[Complex<T>]) {
            self.values.extend_from_slice(value);
            self.keys.push(key);
            self.ends.push(self.values.len());
        }

        /// Append a lane whose values `value` yields.
        fn push_from(&mut self, key: LaneKey, value: impl IntoIterator<Item = Complex<T>>) {
            self.values.extend(value);
            self.keys.push(key);
            self.ends.push(self.values.len());
        }

        /// The values of lane `lane`.
        fn value(&self, lane: usize) -> &[Complex<T>] {
            let start = if lane == 0 { 0 } else { self.ends[lane - 1] };
            &self.values[start..self.ends[lane]]
        }

        /// (key, values) of every lane from `first` on, in order.
        fn iter_from(&self, first: usize) -> impl Iterator<Item = (&LaneKey, &[Complex<T>])> {
            (first..self.len()).map(move |lane| (&self.keys[lane], self.value(lane)))
        }

        /// The lanes in key order: a stable sort (lanes of equal keys keep
        /// the order they were added in, as `sort_by_key` keeps them).
        fn sorted(&self) -> Vec<usize> {
            let mut order: Vec<usize> = (0..self.len()).collect();
            order.sort_by_key(|&lane| self.keys[lane]);
            order
        }

        /// The lanes `order` lists as (key, values) pairs, one per key: the
        /// lanes of one key (adjacent in key order; a rank-r dependent
        /// column's entries, one per pivot, `plan::Dependents`) summed in
        /// order.
        fn pairs(&self, order: &[usize]) -> Vec<(LaneKey, Vec<Complex<T>>)>
        where
            T: Real,
        {
            let mut out: Vec<(LaneKey, Vec<Complex<T>>)> = Vec::with_capacity(order.len());
            for &lane in order {
                match out.last_mut() {
                    Some((key, sum)) if *key == self.keys[lane] => {
                        for (s, z) in sum.iter_mut().zip(self.value(lane)) {
                            *s += z;
                        }
                    }
                    _ => out.push((self.keys[lane], self.value(lane).to_vec())),
                }
            }
            out
        }

        #[cfg(test)]
        fn from_pairs(pairs: Vec<(LaneKey, Vec<Complex<T>>)>) -> Self {
            let mut out = Self::default();
            for (key, value) in pairs {
                out.push(key, &value);
            }
            out
        }
    }

    /// What the reductions of one evaluation collect per point.
    struct Lanes<T> {
        failures: Vec<Vec<String>>,
        /// Per point the backend's measures of its refused lanes.
        measures: Vec<Vec<LaneMeasure>>,
        families: Vec<LaneValues<T>>,
        checks: Vec<LaneValues<T>>,
        /// [`V2Options::term_scale`]: per point and (loop order, column)
        /// slot `Σ_f Σ_α |N_{f,α}| |I_{f,α}|` per coefficient (without the
        /// loop factor); empty until a point's first lane is reduced.
        terms: Vec<Vec<Vec<T>>>,
        /// The backend's tracked-precision test ([`V2Backend::
        /// tracked_precision`]) and per point the sums over its reduced
        /// lanes and the dependent columns formed from them (direct values
        /// only: not the re-test's, not the term scale's unit lanes).
        tracked: Option<TrackedPrecision>,
        tracked_sums: Vec<TrackedSums<T>>,
        /// The refused lanes the lane rescue reduces again after the last
        /// chunk ([`V2Options::rescue`]), in the order they were refused.
        pending: Vec<Pending<T>>,
        /// Per point the lanes the lane rescue served.
        rescued: Vec<Vec<(LaneKey, RescueCarrier)>>,
        /// Per point the lanes the backend rescued within its own reduction
        /// (`PointResult::local_rescued`).
        local: Vec<Vec<(LaneKey, RescueCarrier, f64)>>,
        /// Per point its lanes served without accuracy evidence
        /// (`PointResult::uncertified`).
        uncertified: Vec<Vec<(LaneKey, &'static str)>>,
        /// Per point the bounds of its uncertified lanes
        /// (`PointResult::uncertified_bounds`).
        uncertified_bounds: Vec<Vec<(LaneKey, [f64; 3])>>,
        /// Per point the term-scale moments the lane rescue served
        /// (`PointResult::rescued_moments`).
        rescued_moments: Vec<Vec<(usize, usize, RescueCarrier)>>,
        /// The term scale's refused moments the lane rescue reduces again,
        /// per (point, family, monomial): its unit-numerator lane (key column
        /// = the monomial) and the (slot, weight) pairs its moduli add to
        /// (`|N_α|`, and `|c| |N_α|` for a dependent column).
        moments: BTreeMap<(usize, usize, usize), (Pending<T>, Vec<(usize, T)>)>,
    }

    /// A lane the backend refused (direct, re-test or both), held for the
    /// lane rescue: its coefficients and the statuses of its refusal.
    struct Pending<T> {
        point: usize,
        key: LaneKey,
        direct: Option<String>,
        check: Option<String>,
        coefficients: Vec<Complex<T>>,
        /// The backend's measures of the refusal (review m4: kept with the
        /// held lane, the point's only when it stays refused).
        measures: Vec<LaneMeasure>,
    }

    /// The unit-numerator lanes of a family group: per point of the group
    /// (its lanes are point-major, `lanes_of`) one lane per monomial `α` of
    /// the family's coefficient layout with numerator `q^α`, at that point's
    /// kinematics (key column = `α`). Their integrals are the family's
    /// tensor moments `I_{f,α}` ([`V2Options::term_scale`]).
    fn unit_lanes<T: Carrier>(group: &FamilyLanes<T>, zero: &T) -> FamilyLanes<T> {
        let lanes = group.keys.len();
        let monomials = group.coefficients.len() / lanes.max(1);
        let n = group.propagators;
        let one = Complex::new(zero.one(), zero.clone());
        let nil = Complex::new(zero.clone(), zero.clone());
        let mut units = FamilyLanes {
            family: group.family,
            propagators: n,
            rank: group.rank,
            points: Vec::new(),
            keys: Vec::new(),
            shifts: Vec::new(),
            masses: Vec::new(),
            scales: Vec::new(),
            s_matrix: Vec::new(),
            coefficients: Vec::new(),
            partners: Vec::new(),
            kinematics: Vec::new(),
        };
        for lane in 0..lanes {
            let point = group.points[lane];
            if lane > 0 && group.points[lane - 1] == point {
                continue;
            }
            for alpha in 0..monomials {
                units.points.push(point);
                units.keys.push(LaneKey {
                    family: group.family,
                    order: 0,
                    column: alpha,
                });
                units.shifts.extend_from_slice(group.lane_shifts(lane));
                units.masses.extend_from_slice(group.lane_masses(lane));
                units.scales.push(group.lane_scale(lane).clone());
                units.s_matrix.extend_from_slice(group.lane_s_matrix(lane));
                units.coefficients.extend(
                    (0..monomials).map(|m| if m == alpha { one.clone() } else { nil.clone() }),
                );
            }
        }
        units
    }

    /// The reduction side of one chunk of lanes: scatters family numerators
    /// into NinjaRS lanes (skipping failed points), reduces them and records
    /// each lane's outcome.
    struct Reduction<'a, T, B, const L: usize> {
        plan: &'a LoopProgramV4,
        masses: &'a [Complex<T>],
        /// `mu_R²` per lane.
        scales: &'a [Complex<T>],
        data: &'a LaneData<T, L>,
        backend: &'a mut B,
        options: V2Options,
        sink: &'a mut Lanes<T>,
        /// Whether a refused lane waits for the lane rescue (the backend
        /// has rescue carriers and the options ask for it).
        rescuing: bool,
        /// The refinement's carrier and initial states
        /// ([`V2Options::refinement`]), its caches.
        refinement: Option<(RescueCarrier, usize, crate::kinematics_improvement::Variant)>,
        batch: &'a V2Batch<T>,
        cures: &'a Cures,
        lows: Lows,
    }

    impl<T: Carrier + Real, B: V2Backend<T>, const L: usize> Reduction<'_, T, B, L> {
        fn reduce(
            &mut self,
            numerators: &[FamilyNumerator<T>],
            report: &mut Report,
        ) -> RusticolResult<()> {
            let start = Instant::now();
            let groups = scatter_lanes(
                self.plan,
                self.masses,
                self.scales,
                numerators,
                self.data,
                self.backend.shared_kinematics(),
                &mut self.sink.failures,
            );
            report.time("scatter", start);
            report.count(
                "reduction lanes",
                groups.iter().map(|g| g.keys.len() as u64).sum(),
            );
            if groups.is_empty() {
                return Ok(());
            }
            let start = Instant::now();
            let (direct, check) = match self.refinement {
                // The lazy source: the backend asks for the lanes its own
                // rescue re-reduces (their low parts formed then, from the
                // call's improved points).
                Some((carrier, n_initial, variant)) => {
                    let source = GroupsSource {
                        plan: self.plan,
                        batch: self.batch,
                        groups: &groups,
                        carrier,
                        n_initial,
                        variant,
                        cures: self.cures,
                        lows: std::sync::Mutex::new(&mut self.lows),
                        zero: self.data.zero.clone(),
                        asked: Default::default(),
                    };
                    let reduced = self.backend.reduce_refined(
                        &groups,
                        &source,
                        self.options.poles,
                        self.options.check,
                    )?;
                    let asked = source.asked.into_inner();
                    if asked > 0 {
                        report.count(LANES_REFINED, asked);
                    }
                    reduced
                }
                None => self
                    .backend
                    .reduce(&groups, self.options.poles, self.options.check)?,
            };
            report.time("reduction", start);
            let statistics = self.backend.take_statistics();
            for (stage, seconds) in statistics.seconds {
                *report.seconds.entry(stage).or_default() += seconds;
            }
            for (name, value) in statistics.counts {
                report.count(name, value);
            }
            // The lanes the backend rescued within its own reduction.
            for rescue in self.backend.take_local_rescues() {
                if let Some(group) = groups.get(rescue.group)
                    && let (Some(&point), Some(&key)) =
                        (group.points.get(rescue.lane), group.keys.get(rescue.lane))
                {
                    self.sink.local[point].push((key, rescue.carrier, rescue.estimate));
                    report.count(LANES_LOCALLY_RESCUED, 1);
                }
            }
            // The lanes served without accuracy evidence: their points.
            for (g, lane, reason) in self.backend.take_uncertified() {
                if let Some(group) = groups.get(g)
                    && let (Some(&point), Some(&key)) =
                        (group.points.get(lane), group.keys.get(lane))
                {
                    self.sink.uncertified[point].push((key, reason));
                }
            }
            for (g, lane, bound) in self.backend.take_uncertified_bounds() {
                if let Some(group) = groups.get(g)
                    && let (Some(&point), Some(&key)) =
                        (group.points.get(lane), group.keys.get(lane))
                {
                    self.sink.uncertified_bounds[point].push((key, bound));
                }
            }
            let sink = &mut *self.sink;
            // With the lane rescue, a refused lane's measures go with it
            // (`Pending::measures`); otherwise to its point at once.
            let mut by_lane: BTreeMap<(usize, usize), Vec<LaneMeasure>> = BTreeMap::new();
            for measured in self.backend.take_lane_measures() {
                if let Some(&point) = groups
                    .get(measured.group)
                    .and_then(|group| group.points.get(measured.lane))
                {
                    if self.rescuing {
                        by_lane
                            .entry((measured.group, measured.lane))
                            .or_default()
                            .push(measured.measure);
                    } else {
                        sink.measures[point].push(measured.measure);
                    }
                }
            }
            sink.tracked = self.backend.tracked_precision();
            for (index, group) in groups.iter().enumerate() {
                // A family's dependent columns (lit-fold F1d): `c` times
                // their representative's integrals, direct and re-test.
                let dependents = Formed::of(self.plan, group.family, self.data);
                let monomials = group.coefficients.len() / group.keys.len().max(1);
                for (row, (&point, &key)) in group.points.iter().zip(&group.keys).enumerate() {
                    let refused =
                        |outcomes: &[LaneOutcome<T>]| outcomes[row].as_ref().err().cloned();
                    let held = (
                        refused(&direct[index]),
                        check.as_ref().and_then(|c| refused(&c[index])),
                    );
                    let measures = by_lane.remove(&(index, row)).unwrap_or_default();
                    if self.rescuing && (held.0.is_some() || held.1.is_some()) {
                        sink.pending.push(Pending {
                            point,
                            key,
                            direct: held.0,
                            check: held.1,
                            coefficients: group.coefficients
                                [row * monomials..(row + 1) * monomials]
                                .to_vec(),
                            measures,
                        });
                        continue;
                    }
                    sink.measures[point].extend(measures);
                    match &direct[index][row] {
                        Ok(value) => {
                            let first = sink.families[point].len();
                            if let Some(formed) = &dependents {
                                formed.push(&key, value, &mut sink.families[point]);
                            }
                            sink.families[point].push(key, value);
                            // The lane and the dependent columns formed from
                            // it (`c` times its value, at its precision).
                            if let Some(rule) = sink.tracked {
                                for (_, lane) in sink.families[point].iter_from(first) {
                                    sink.tracked_sums[point].add(lane, rule.working);
                                }
                            }
                        }
                        Err(status) => sink.failures[point]
                            .push(format!("family {} lane {key:?}: {status}", group.family)),
                    }
                    if let Some(check) = &check {
                        match &check[index][row] {
                            Ok(value) => {
                                if let Some(formed) = &dependents {
                                    formed.push(&key, value, &mut sink.checks[point]);
                                }
                                sink.checks[point].push(key, value);
                            }
                            Err(status) => sink.failures[point].push(format!(
                                "re-test of family {} lane {key:?}: {status}",
                                group.family
                            )),
                        }
                    }
                }
            }
            if self.options.term_scale {
                self.term_scale(&groups, report)?;
            }
            Ok(())
        }

        /// [`V2Options::term_scale`]: reduce every group's unit-numerator
        /// lanes ([`unit_lanes`], no re-test) and add, per lane,
        /// `Σ_α |N_α| |I_α|` per Laurent coefficient to its point's (loop
        /// order, column) slot.
        fn term_scale(
            &mut self,
            groups: &[FamilyLanes<T>],
            report: &mut Report,
        ) -> RusticolResult<()> {
            let start = Instant::now();
            let zero = &self.data.zero;
            let units: Vec<FamilyLanes<T>> =
                groups.iter().map(|group| unit_lanes(group, zero)).collect();
            report.count(
                TERM_SCALE_LANES,
                units.iter().map(|g| g.keys.len() as u64).sum(),
            );
            let (moments, _) = self.backend.reduce(&units, self.options.poles, None)?;
            let width = self.options.poles.width();
            let slots = self.plan.order_count * self.plan.columns;
            let sink = &mut *self.sink;
            // With the lane rescue, a refused moment's measures go with its
            // held moment (`hold`); the others to their point.
            let mut by_unit: BTreeMap<(usize, usize), Vec<LaneMeasure>> = BTreeMap::new();
            for measured in self.backend.take_lane_measures() {
                if let Some(&point) = units
                    .get(measured.group)
                    .and_then(|unit| unit.points.get(measured.lane))
                {
                    if self.rescuing {
                        by_unit
                            .entry((measured.group, measured.lane))
                            .or_default()
                            .push(measured.measure);
                    } else {
                        sink.measures[point].push(measured.measure);
                    }
                }
            }
            for (index, ((group, unit), moments)) in
                groups.iter().zip(&units).zip(&moments).enumerate()
            {
                let monomials = group.coefficients.len() / group.keys.len().max(1);
                let formed = Formed::of(self.plan, group.family, self.data);
                let mut first = 0;
                // Refused moments held for the lane rescue (`hold`).
                let mut held = Vec::new();
                for (lane, (&point, &key)) in group.points.iter().zip(&group.keys).enumerate() {
                    if lane > 0 && group.points[lane - 1] != point {
                        first += monomials;
                    }
                    debug_assert_eq!(unit.points[first], point);
                    let terms = &mut sink.terms[point];
                    if terms.is_empty() {
                        *terms = vec![vec![zero.clone(); width]; slots];
                    }
                    let slot = &mut terms[key.order * self.plan.columns + key.column];
                    let numerator = &group.coefficients[lane * monomials..(lane + 1) * monomials];
                    for (alpha, n) in numerator.iter().enumerate() {
                        if n.re.is_fully_zero() && n.im.is_fully_zero() {
                            continue;
                        }
                        match &moments[first + alpha] {
                            Ok(moment) => {
                                let size = n.clone().norm().re;
                                for (s, z) in slot.iter_mut().zip(moment) {
                                    *s += size.clone() * &z.clone().norm().re;
                                }
                            }
                            Err(status) if self.rescuing => {
                                let slot = key.order * self.plan.columns + key.column;
                                let weight = n.clone().norm().re;
                                held.push((
                                    point,
                                    alpha,
                                    first + alpha,
                                    status.clone(),
                                    slot,
                                    weight,
                                ));
                            }
                            Err(status) => sink.failures[point].push(format!(
                                "term scale of family {} monomial {alpha}: {status}",
                                group.family
                            )),
                        }
                    }
                    // Dependent columns (lit-fold F1d): |c| times the term
                    // scale of their representative, in the same terms.
                    if let Some(formed) = &formed {
                        for (column, size) in formed.sizes(&key) {
                            let slot = &mut terms[key.order * self.plan.columns + column];
                            for (alpha, n) in numerator.iter().enumerate() {
                                if n.re.is_fully_zero() && n.im.is_fully_zero() {
                                    continue;
                                }
                                match &moments[first + alpha] {
                                    Ok(moment) => {
                                        let n = size.clone() * &n.clone().norm().re;
                                        for (s, z) in slot.iter_mut().zip(moment) {
                                            *s += n.clone() * &z.clone().norm().re;
                                        }
                                    }
                                    Err(status) if self.rescuing => {
                                        let slot = key.order * self.plan.columns + column;
                                        let weight = size.clone() * &n.clone().norm().re;
                                        held.push((
                                            point,
                                            alpha,
                                            first + alpha,
                                            status.clone(),
                                            slot,
                                            weight,
                                        ));
                                    }
                                    Err(_) => {}
                                }
                            }
                        }
                    }
                }
                for (point, alpha, lane, status, slot, weight) in held {
                    let measures = by_unit.remove(&(index, lane)).unwrap_or_default();
                    hold(
                        sink, point, group, alpha, monomials, &status, slot, weight, measures,
                    );
                }
                // A refused moment not held (no numerator uses it): its
                // measures are its point's, as without the rescue.
                let rest: Vec<(usize, usize)> = by_unit
                    .range((index, 0)..(index + 1, 0))
                    .map(|(k, _)| *k)
                    .collect();
                for key in rest {
                    if let (Some(measures), Some(&point)) =
                        (by_unit.remove(&key), unit.points.get(key.1))
                    {
                        sink.measures[point].extend(measures);
                    }
                }
            }
            report.time(TERM_SCALE, start);
            Ok(())
        }
    }

    /// Hold a refused term-scale moment for the lane rescue
    /// ([`Lanes::moments`]): the unit-numerator lane of monomial `alpha` of
    /// `group`'s family at `point` (once), and the moduli's `weight` in
    /// `slot`.
    #[allow(clippy::too_many_arguments)]
    fn hold<T: Carrier>(
        sink: &mut Lanes<T>,
        point: usize,
        group: &FamilyLanes<T>,
        alpha: usize,
        monomials: usize,
        status: &str,
        slot: usize,
        weight: T,
        measures: Vec<LaneMeasure>,
    ) {
        let zero = weight.zero();
        let entry = sink
            .moments
            .entry((point, group.family, alpha))
            .or_insert_with(|| {
                let one = Complex::new(zero.one(), zero.clone());
                let nil = Complex::new(zero.clone(), zero.clone());
                (
                    Pending {
                        point,
                        key: LaneKey {
                            family: group.family,
                            order: 0,
                            column: alpha,
                        },
                        direct: Some(status.to_string()),
                        check: None,
                        coefficients: (0..monomials)
                            .map(|m| if m == alpha { one.clone() } else { nil.clone() })
                            .collect(),
                        measures: Vec::new(),
                    },
                    Vec::new(),
                )
            });
        entry.0.measures.extend(measures);
        entry.1.push((slot, weight));
    }

    /// Record a schedule-M run in the report (reals per lane).
    fn merged_report(report: &mut Report, stats: &MergedStats, lanes: usize) {
        *report.seconds.entry("factors").or_default() += stats.seconds_inputs;
        *report.seconds.entry("dressing").or_default() += stats.seconds_dressing;
        report.count("merged states", stats.states);
        report.count("merged split states", stats.split_states);
        report.count("merged chunks", stats.chunks);
        report.peak(
            "chunk inputs (factors, vertex tensors, currents)",
            stats.peak_inputs,
            lanes,
        );
        report.peak("open objects (one merged chunk)", stats.peak_objects, lanes);
        report.peak("merged family accumulators", stats.peak_accumulators, lanes);
    }

    /// The chunks a call of `points` points on `lanes` lanes runs in, as
    /// (points, chunk width): chunks of `lanes` points, then the rest. With
    /// `simd` (binary64, whose kernels run the CPU's vector width,
    /// `loop_v2::kernels::Simd`: a chunk costs about its instruction count,
    /// so the fewest chunks) the rest in one chunk of the narrowest width
    /// that holds it, whose unused lanes repeat its last point
    /// ([`LaneData::new`]), as the tree closures run theirs
    /// (`loop_v2::trees::lane_runs`); otherwise (double-double and MPFR,
    /// whose lanes are scalar loops: a padded lane costs as much as a filled
    /// one) the rest in full chunks of the widths of its binary digits, so
    /// no lane is padded. Lanes are independent: the chunking leaves every
    /// value unchanged.
    fn lane_chunks(points: usize, lanes: usize, simd: bool) -> Vec<(Vec<usize>, usize)> {
        let lanes = lanes.max(1);
        let full = points / lanes * lanes;
        let mut out: Vec<(Vec<usize>, usize)> = (0..full)
            .step_by(lanes)
            .map(|first| ((first..first + lanes).collect(), lanes))
            .collect();
        let (mut first, mut rest) = (full, points - full);
        if simd && rest > 0 {
            out.push(((first..points).collect(), rest.next_power_of_two()));
            rest = 0;
        }
        while rest > 0 {
            let width = 1 << rest.ilog2();
            out.push(((first..first + width).collect(), width));
            first += width;
            rest -= width;
        }
        out
    }

    /// What every chunk of one evaluation shares ([`evaluate_lanes`]).
    struct ChunkCall<'a, T> {
        plan: &'a LoopProgramV4,
        fourier: Option<&'a SeedFourier>,
        batch: &'a V2Batch<T>,
        zero: &'a T,
        options: V2Options,
        live: Option<&'a LiveRows>,
        buckets: &'a [BucketChunk],
        read_chunks: &'a ReadChunks,
        input_budget: usize,
        merged: Option<&'a Merged>,
        merged_parts: &'a [crate::loop_v2::merged::Part],
        workspaces: &'a Workspaces<T>,
        rescuing: bool,
        refinement: Option<(RescueCarrier, usize, crate::kinematics_improvement::Variant)>,
        cures: &'a Cures,
    }

    impl<T: Carrier + Real> ChunkCall<'_, T> {
        /// Dress and reduce the chunk of `points` (at most `W`) on `W`
        /// lanes, its lanes and failures into `sink`.
        fn run<const W: usize, B: V2Backend<T>>(
            &self,
            points: &[usize],
            backend: &mut B,
            sink: &mut Lanes<T>,
            report: &mut Report,
        ) -> RusticolResult<()> {
            let &Self {
                plan,
                fourier,
                batch,
                zero,
                options,
                live,
                buckets,
                read_chunks,
                input_budget,
                merged,
                merged_parts,
                workspaces,
                rescuing,
                refinement,
                cures,
            } = self;
            backend.begin();
            let start = Instant::now();
            let data = LaneData::<T, W>::new(plan, batch, points, zero)?;
            let contraction = Instant::now();
            let mut seeds = match fourier {
                Some(fourier) => {
                    report.count(FFT_SEED_JOBS, fourier.jobs() as u64);
                    seeds_fourier(plan, fourier, &data)
                }
                None => seeds(plan, &data),
            };
            // Schedule B forms each key where a leaf reads it; schedule M
            // reads them all.
            if !merged_parts.is_empty() {
                seeds.materialise::<W>(zero);
            }
            // The contraction alone ("seeds" also gathers the lane data).
            report.time(SEED_CONTRACTION, contraction);
            report.time("seeds", start);
            let mut inputs = ChunkInputs::new(plan).with_live(live);
            let masses: Vec<Complex<T>> = batch
                .masses
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let im = batch
                        .masses_imaginary
                        .get(i)
                        .map_or_else(|| data.zero.clone(), |im| data.cast(im));
                    Complex::new(data.cast(m), im)
                })
                .collect();
            let scales: Vec<Complex<T>> = data
                .scales
                .iter()
                .map(|scale| Complex::new(data.cast(scale), data.zero.clone()))
                .collect();
            let mut reduction = Reduction {
                plan,
                masses: &masses,
                scales: &scales,
                data: &data,
                backend,
                options,
                sink,
                rescuing,
                refinement,
                batch,
                cures,
                lows: Lows::default(),
            };
            for (k, part) in buckets.iter().enumerate() {
                let numerators = dress_families(
                    plan,
                    part,
                    &mut inputs,
                    &seeds,
                    &data,
                    report,
                    Some((k, read_chunks, input_budget)),
                    live,
                    workspaces,
                    true,
                )?;
                reduction.reduce(&numerators, report)?;
                let mut pool = workspaces
                    .numerators
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for numerator in numerators {
                    numerator.recycle(&mut pool);
                }
                // Bounded retention between bucket chunks: an exceptional
                // chunk's buffers beyond it are released, not held for the
                // rest of the evaluation.
                pool.trim(RETAINED_POOL_REALS);
            }
            if !merged_parts.is_empty() {
                let stats = run_merged(plan, merged_parts, &mut inputs, &seeds, &data, |done| {
                    reduction.reduce(&done, report)
                })?;
                merged_report(report, &stats, W);
                if let Some(merged) = merged {
                    report.count(
                        DRESSING_WORK,
                        modelled_work(merged.states.iter().map(|state| &state.step)),
                    );
                }
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_lanes<T: Carrier + Real>(
        plan: &LoopProgramV4,
        fourier: Option<&SeedFourier>,
        batch: &V2Batch<T>,
        zero: &T,
        backend: &mut (impl V2Backend<T> + Send),
        options: V2Options,
        families: Option<&[bool]>,
        live: Option<&LiveRows>,
        lanes: usize,
    ) -> RusticolResult<(Vec<PointResult<T>>, Report)> {
        let points = batch.points();
        let width = options.poles.width();
        let mut report = Report {
            lanes,
            real_bytes: std::mem::size_of::<T>(),
            ..Report::default()
        };
        if options.schedule == Schedule::F {
            return Err(RusticolError::invalid_argument(
                "schedule F is an oracle of family numerators only",
            ));
        }
        let merged = merged_of(plan, options.schedule)?;
        let mut b_families = b_families(plan, merged);
        if let Some(kept) = families {
            if merged.is_some() {
                return Err(RusticolError::invalid_argument(
                    "a family mask runs schedule B (schedule M dresses its merged families together)",
                ));
            }
            b_families.retain(|&f| kept[f]);
        }
        // The row liveness: the listed families' pruned steps, or their own
        // where a copy would keep most links (those left without a step
        // have a zero numerator and are not dressed).
        if let Some(live) = live {
            if merged.is_some() || live.listed() != b_families.as_slice() {
                return Err(RusticolError::invalid_argument(
                    "a row liveness of the family mask's schedule-B families",
                ));
            }
            b_families = live.families().to_vec();
            if live.reports_counts() {
                report.count("live-row links", live.links() as u64);
                report.count("row-pruned families", live.pruned() as u64);
                report.count("row-pruned family bytes", live.bytes() as u64);
                report.count("row-liveness dressed bytes", live.dressed_bytes() as u64);
            }
            // The compact execution layouts (Wave B §3.1–§3.2): object rows
            // the copies' steps do not store, and the lane vectors per lane
            // the compact chunk inputs do not store.
            if live.compact_object_rows() > 0 {
                report.count(COMPACT_OBJECT_ROWS, live.compact_object_rows() as u64);
            }
            let saved: usize = [(0, &live.compact.factors), (2, &live.compact.currents)]
                .into_iter()
                .flat_map(|(store, ids)| {
                    ids.iter()
                        .enumerate()
                        .filter(|(_, rows)| rows.is_some())
                        .map(move |(id, _)| (store, id))
                })
                .map(|(store, id)| {
                    input_vectors(plan, store, id)
                        - input_vectors_in(plan, Some(&live.compact), store, id)
                })
                .sum();
            if saved > 0 {
                report.count(COMPACT_INPUT_VECTORS, saved as u64);
            }
        }
        // The chunk-input budget in reals, and in lane vectors for the
        // bucket chunks' own inputs.
        let input_budget = options.input_budget / std::mem::size_of::<T>().max(1);
        let vectors = if options.input_budget == usize::MAX {
            usize::MAX
        } else {
            input_budget / crate::loop_v2::kernels::lane_vector_len(lanes)
        };
        // The amplitude-mode numerators' own budget, in lane vectors.
        let numerators = options.amplitude_budget.map(|bytes| {
            if bytes == usize::MAX {
                usize::MAX
            } else {
                bytes / std::mem::size_of::<T>().max(1)
                    / crate::loop_v2::kernels::lane_vector_len(lanes)
            }
        });
        let chunks_of_buckets = bucket_chunks(
            plan,
            options.chunk_families,
            &b_families,
            vectors,
            numerators,
            live,
        );
        let read_chunks = ReadChunks::of(plan, &chunks_of_buckets);
        let merged_parts = merged
            .map(|merged| parts(merged, options.part_chunks, plan))
            .unwrap_or_default();
        if options.term_scale && !plan.amplitude {
            return Err(RusticolError::invalid_argument(
                "the term scale is a diagnostic of amplitude-mode plans (loop-induced)",
            ));
        }
        let mut sink = Lanes {
            failures: vec![Vec::new(); points],
            measures: vec![Vec::new(); points],
            families: (0..points).map(|_| LaneValues::default()).collect(),
            checks: (0..points).map(|_| LaneValues::default()).collect(),
            terms: vec![Vec::new(); points],
            tracked: None,
            tracked_sums: (0..points).map(|_| TrackedSums::default()).collect(),
            pending: Vec::new(),
            rescued: vec![Vec::new(); points],
            rescued_moments: vec![Vec::new(); points],
            local: vec![Vec::new(); points],
            uncertified: vec![Vec::new(); points],
            uncertified_bounds: vec![Vec::new(); points],
            moments: BTreeMap::new(),
        };
        let carriers = match options.rescue {
            RescueInputs::Off => Vec::new(),
            _ => backend.rescue_carriers(zero),
        };
        // The refinement (`V2Options::refinement`): only when asked, with the
        // initial states known, and when the backend reads it.
        let refinement = match options.refinement {
            RescueInputs::Improved { n_initial, variant }
                if n_initial > 0 && n_initial < plan.legs =>
            {
                backend
                    .refinement_carrier(zero)
                    .map(|carrier| (carrier, n_initial, variant))
            }
            _ => None,
        };
        // The call's improved points, shared by the refinement and the lane
        // rescue (one improvement per point and carrier).
        let cures = Cures::default();
        // The call's buffer pools, kept across its family walks and chunks
        // (lit-dress lever E).
        let workspaces = Workspaces::new(rayon::current_num_threads(), zero);
        let chunk = ChunkCall {
            plan,
            fourier,
            batch,
            zero,
            options,
            live,
            buckets: &chunks_of_buckets,
            read_chunks: &read_chunks,
            input_budget,
            merged,
            merged_parts: &merged_parts,
            workspaces: &workspaces,
            rescuing: !carriers.is_empty(),
            refinement,
            cures: &cures,
        };
        let simd = (zero as &dyn std::any::Any).is::<f64>();
        for (points, width) in lane_chunks(points, lanes, simd) {
            match width {
                1 => chunk.run::<1, _>(&points, backend, &mut sink, &mut report),
                2 => chunk.run::<2, _>(&points, backend, &mut sink, &mut report),
                4 => chunk.run::<4, _>(&points, backend, &mut sink, &mut report),
                8 => chunk.run::<8, _>(&points, backend, &mut sink, &mut report),
                16 => chunk.run::<16, _>(&points, backend, &mut sink, &mut report),
                32 => chunk.run::<32, _>(&points, backend, &mut sink, &mut report),
                other => Err(RusticolError::internal(format!(
                    "unsupported chunk width {other}"
                ))),
            }?;
        }
        if !sink.pending.is_empty() || !sink.moments.is_empty() {
            let start = Instant::now();
            rescue_lanes(
                plan,
                batch,
                zero,
                backend,
                options,
                &carriers,
                &cures,
                &mut sink,
                &mut report,
            )?;
            report.time(LANE_RESCUE, start);
        }
        let Lanes {
            mut failures,
            mut measures,
            mut families,
            mut checks,
            mut terms,
            mut rescued,
            mut rescued_moments,
            mut local,
            mut uncertified,
            mut uncertified_bounds,
            tracked,
            tracked_sums,
            ..
        } = sink;
        // The tracked-precision test fails a point no lane failed.
        if let Some(rule) = tracked {
            for (failures, sums) in failures.iter_mut().zip(&tracked_sums) {
                if failures.is_empty() {
                    failures.extend(sums.refusal(rule));
                }
            }
        }
        let zero = zero.zero();
        let pi = zero.pi();
        let factor = Complex::new(
            zero.clone(),
            zero.one() / (zero.from_usize(16) * &pi * &pi * zero.from_usize(plan.average as usize)),
        );
        let started = Instant::now();
        let lanes_total: usize = families.iter().map(LaneValues::len).sum::<usize>()
            + checks.iter().map(LaneValues::len).sum::<usize>();
        let assembly = Assembly {
            plan,
            zero: &zero,
            factor: &factor,
            width,
            check: options.check.is_some(),
            term_scale: options.term_scale,
            raw_lanes: options.raw_lanes,
        };
        let take = |point: usize| PointParts {
            failures: std::mem::take(&mut failures[point]),
            measures: std::mem::take(&mut measures[point]),
            lanes: std::mem::take(&mut families[point]),
            tests: std::mem::take(&mut checks[point]),
            terms: std::mem::take(&mut terms[point]),
            rescued: std::mem::take(&mut rescued[point]),
            local_rescued: std::mem::take(&mut local[point]),
            uncertified: std::mem::take(&mut uncertified[point]),
            uncertified_bounds: std::mem::take(&mut uncertified_bounds[point]),
            rescued_moments: std::mem::take(&mut rescued_moments[point]),
        };
        let results = assembly.points(points, lanes_total, ASSEMBLY_LANES_PER_TASK, take);
        report.time(ASSEMBLY, started);
        report.count("points", points as u64);
        Ok((results, report))
    }

    /// The lane rescue of one evaluation ([`V2Options::rescue`]): the lanes
    /// refused in its carrier ([`Lanes::pending`]) and the term scale's
    /// refused moments ([`Lanes::moments`]) are reduced again in each
    /// carrier of `carriers` in turn ([`ladder`]); a lane served in both
    /// frames (the direct one and, with a check, the re-test) takes its
    /// integrals (and forms its dependent columns) as a lane of the
    /// evaluation, a served moment adds its weighted moduli to its slots; a
    /// lane or moment refused at every carrier fails its point with the
    /// status of its first refusal followed by each carrier's. A point failed
    /// otherwise is not rescued.
    #[allow(clippy::too_many_arguments)]
    fn rescue_lanes<T: Carrier + Real>(
        plan: &LoopProgramV4,
        batch: &V2Batch<T>,
        zero: &T,
        backend: &mut impl V2Backend<T>,
        options: V2Options,
        carriers: &[RescueCarrier],
        cures: &Cures,
        sink: &mut Lanes<T>,
        report: &mut Report,
    ) -> RusticolResult<()> {
        let pending = std::mem::take(&mut sink.pending);
        let moments: Vec<(Pending<T>, Vec<(usize, T)>)> =
            std::mem::take(&mut sink.moments).into_values().collect();
        // Per lane (and moment) its refusal statuses at the rescue carriers
        // when it stays refused (empty: its point failed otherwise), None
        // when it is served.
        let live: Vec<usize> = (0..pending.len())
            .filter(|&i| sink.failures[pending[i].point].is_empty())
            .collect();
        let live_units: Vec<usize> = (0..moments.len())
            .filter(|&i| sink.failures[moments[i].0.point].is_empty())
            .collect();
        let mut refused: Vec<Option<Vec<String>>> = vec![Some(Vec::new()); pending.len()];
        let mut refused_units: Vec<Option<Vec<String>>> = vec![Some(Vec::new()); moments.len()];
        let improved = cures;
        let lanes: Vec<&Pending<T>> = live.iter().map(|&i| &pending[i]).collect();
        let (served, attempts, uncertain_lanes) = ladder(
            plan,
            batch,
            zero,
            backend,
            options,
            options.check,
            carriers,
            &lanes,
            improved,
            report,
        )?;
        // Per point the tracked uncertainty of its lanes rescued in a
        // carrier that tracks it (with their dependent columns), per Laurent
        // coefficient, and that carrier.
        let mut uncertain: BTreeMap<usize, (RescueCarrier, Vec<f64>)> = BTreeMap::new();
        for (((&i, outcome), attempts), reason) in
            live.iter().zip(served).zip(attempts).zip(uncertain_lanes)
        {
            let Some((value, test, carrier, uncertainty)) = outcome else {
                refused[i] = Some(attempts);
                continue;
            };
            refused[i] = None;
            let (point, key) = (pending[i].point, pending[i].key);
            if let Some(reason) = reason {
                sink.uncertified[point].push((key, reason));
            }
            let formed = Formed::with(plan, key.family, zero);
            if let Some(u) = uncertainty {
                let entry = uncertain
                    .entry(point)
                    .or_insert_with(|| (carrier, vec![0.0; u.len()]));
                let mut add = |factor: f64| {
                    for (s, x) in entry.1.iter_mut().zip(&u) {
                        *s += factor * x;
                    }
                };
                add(1.0);
                for (_, size) in formed.as_ref().map(|f| f.sizes(&key)).unwrap_or_default() {
                    add(size.to_f64());
                }
            }
            if let Some(formed) = &formed {
                formed.push(&key, &value, &mut sink.families[point]);
            }
            sink.families[point].push(key, &value);
            if let Some(test) = test {
                if let Some(formed) = &formed {
                    formed.push(&key, &test, &mut sink.checks[point]);
                }
                sink.checks[point].push(key, &test);
            }
            sink.rescued[point].push((key, carrier));
        }
        // The tracked-precision test of the rescued lanes (the point-level
        // test of an arbitrary-precision call's own lanes, ptcheck,
        // `TrackedSums`, carried to a lower-precision point): their summed
        // tracked uncertainty must stay below the evaluation carrier's unit
        // roundoff of the point's summed lane sizes (largest Laurent
        // coefficient each); else those lanes count as refused at that
        // carrier, the last of the ladder, and the point fails. The
        // uncertainties are in units of 2^-bits (`RescueOutput::tracked`).
        let bits = zero.get_precision();
        for (point, (carrier, u)) in uncertain {
            let mut sizes = vec![0.0; u.len()];
            for (_, value) in sink.families[point].iter_from(0) {
                for (s, z) in sizes.iter_mut().zip(value) {
                    *s += z.re.to_f64().abs() + z.im.to_f64().abs();
                }
            }
            let largest = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
            let (u, a) = (largest(&u), largest(&sizes));
            if u > 0.0 && u > a {
                let lanes = sink.rescued[point]
                    .iter()
                    .filter(|(_, c)| *c == carrier)
                    .count();
                report.count(LANES_TRACKED_REFUSED, lanes as u64);
                sink.failures[point].push(format!(
                    "{TRACKED_PRECISION}: the {lanes} lanes rescued in {} keep {:.1} tracked bits \
                     of the point's summed lane sizes (largest Laurent coefficient), {bits} \
                     required (the evaluation carrier's precision)",
                    carrier.label(),
                    if a > 0.0 {
                        (a / u).log2() + f64::from(bits)
                    } else {
                        0.0
                    },
                ));
            }
        }
        let units: Vec<&Pending<T>> = live_units.iter().map(|&i| &moments[i].0).collect();
        let (served, attempts, _) = ladder(
            plan, batch, zero, backend, options, None, carriers, &units, improved, report,
        )?;
        let width = options.poles.width();
        let slots = plan.order_count * plan.columns;
        for ((&i, outcome), attempts) in live_units.iter().zip(served).zip(attempts) {
            let Some((moment, _, carrier, _)) = outcome else {
                refused_units[i] = Some(attempts);
                continue;
            };
            refused_units[i] = None;
            let (unit, weights) = &moments[i];
            let terms = &mut sink.terms[unit.point];
            if terms.is_empty() {
                *terms = vec![vec![zero.clone(); width]; slots];
            }
            for (slot, weight) in weights {
                for (s, z) in terms[*slot].iter_mut().zip(&moment) {
                    *s += weight.clone() * &z.clone().norm().re;
                }
            }
            sink.rescued_moments[unit.point].push((unit.key.family, unit.key.column, carrier));
        }
        let suffix = |attempts: &[String]| {
            if attempts.is_empty() {
                String::new()
            } else {
                format!(" (lane rescue: {})", attempts.join("; "))
            }
        };
        for (lane, attempts) in pending.iter().zip(&refused) {
            let Some(attempts) = attempts else {
                continue;
            };
            // Refused at every carrier: its measures are its point's.
            sink.measures[lane.point].extend(lane.measures.iter().copied());
            let (family, key) = (lane.key.family, lane.key);
            if let Some(status) = &lane.direct {
                sink.failures[lane.point].push(format!(
                    "family {family} lane {key:?}: {status}{}",
                    suffix(attempts)
                ));
            }
            if let Some(status) = &lane.check {
                let tail = if lane.direct.is_some() {
                    String::new()
                } else {
                    suffix(attempts)
                };
                sink.failures[lane.point].push(format!(
                    "re-test of family {family} lane {key:?}: {status}{tail}"
                ));
            }
        }
        for ((unit, _), attempts) in moments.iter().zip(&refused_units) {
            let Some(attempts) = attempts else {
                continue;
            };
            sink.measures[unit.point].extend(unit.measures.iter().copied());
            sink.failures[unit.point].push(format!(
                "term scale of family {} monomial {}: {}{}",
                unit.key.family,
                unit.key.column,
                unit.direct.as_deref().unwrap_or("refused"),
                suffix(attempts)
            ));
        }
        Ok(())
    }

    /// One rescue outcome per lane of [`ladder`]: the direct integrals, the
    /// re-test's (with a check) and the carrier that served them, or None.
    /// (direct, re-test, carrier, tracked uncertainty of the direct value
    /// per Laurent coefficient where the carrier tracks it).
    type Rescued<T> = Option<(
        Vec<Complex<T>>,
        Option<Vec<Complex<T>>>,
        RescueCarrier,
        Option<Vec<f64>>,
    )>;

    /// The estimated bytes of the inputs of one lane with `coefficients`
    /// coefficients of a family of `n` propagators while its part of the
    /// rescue runs: the complex numbers [`exact_lanes`] writes for it
    /// (coefficients, shifts, masses, scale and invariants) as exact
    /// rationals and in `carrier` (with MPFR's limbs), and the integers of the
    /// rational shifts (a carrier's bits each) and invariants (twice those)
    /// of a point improved in the carrier.
    fn rescue_lane_bytes(coefficients: usize, n: usize, carrier: RescueCarrier) -> usize {
        let limbs = 8 * (carrier.bits() as usize).div_ceil(64);
        let real = match carrier {
            RescueCarrier::DoubleDouble => std::mem::size_of::<DoubleFloat>(),
            // MPFR's number, its limbs, its size word and the allocator's
            // header.
            RescueCarrier::Arbitrary(_) => std::mem::size_of::<Float>() + limbs + 24,
        };
        let numbers = coefficients + 5 * n + 1 + n * n;
        numbers * 2 * (std::mem::size_of::<Rational>() + real) + 2 * limbs * (4 * n + 2 * n * n)
    }

    /// The parts of one carrier's rescue pass over the lanes `by_family` (per
    /// family its lanes, those of a point consecutive): the (family, lanes)
    /// groups of each part, in the order of a single call. A part takes
    /// whole families while their estimated bytes ([`rescue_lane_bytes`])
    /// stay within `budget`; a family larger than the budget is cut between
    /// its points. The lanes of one point of a family are never cut (a
    /// backend shares their kinematics and takes its rank from all of them):
    /// where they alone exceed the budget they are a part of their own.
    fn rescue_parts<T>(
        plan: &LoopProgramV4,
        by_family: BTreeMap<usize, Vec<usize>>,
        lanes: &[&Pending<T>],
        carrier: RescueCarrier,
        budget: usize,
    ) -> Vec<Vec<(usize, Vec<usize>)>> {
        let mut parts: Vec<Vec<(usize, Vec<usize>)>> = Vec::new();
        let mut part: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut held = 0usize;
        for (family, members) in by_family {
            let n = plan.families[family].propagators();
            let bytes = |members: &[usize]| -> usize {
                members
                    .iter()
                    .map(|&i| rescue_lane_bytes(lanes[i].coefficients.len(), n, carrier))
                    .sum()
            };
            let whole = bytes(&members) <= budget;
            let pieces: Vec<&[usize]> = match whole {
                true => vec![&members],
                false => members
                    .chunk_by(|&i, &j| lanes[i].point == lanes[j].point)
                    .collect(),
            };
            for (k, piece) in pieces.into_iter().enumerate() {
                let bytes = bytes(piece);
                let full = held.saturating_add(bytes) > budget || (!whole && k == 0);
                if full && !part.is_empty() {
                    parts.push(std::mem::take(&mut part));
                    held = 0;
                }
                held = held.saturating_add(bytes);
                match part.last_mut() {
                    Some((last, group)) if *last == family => group.extend_from_slice(piece),
                    _ => part.push((family, piece.to_vec())),
                }
            }
        }
        if !part.is_empty() {
            parts.push(part);
        }
        parts
    }

    /// The lane rescue's ladder: `lanes` reduced in each carrier of
    /// `carriers` in turn, every carrier's remaining lanes grouped by family
    /// (lanes of a point consecutive) in one backend call, or in several
    /// ([`rescue_parts`]) where their inputs exceed the budget
    /// ([`V2Options::rescue_budget`]), each dropped before the next are
    /// formed; a lane is served by the first carrier that serves it in both
    /// frames (`check`). Per lane its outcome and each refusing carrier's
    /// status; the report counts the served lanes per carrier and the lanes
    /// left.
    #[allow(clippy::too_many_arguments)]
    fn ladder<T: Carrier + Real>(
        plan: &LoopProgramV4,
        batch: &V2Batch<T>,
        zero: &T,
        backend: &mut impl V2Backend<T>,
        options: V2Options,
        check: Option<ReductionCheck>,
        carriers: &[RescueCarrier],
        lanes: &[&Pending<T>],
        improved: &Cures,
        report: &mut Report,
    ) -> RusticolResult<(Vec<Rescued<T>>, Vec<Vec<String>>, Vec<Option<&'static str>>)> {
        let mut out: Vec<Rescued<T>> = (0..lanes.len()).map(|_| None).collect();
        let mut uncertain: Vec<Option<&'static str>> = vec![None; lanes.len()];
        let mut attempts: Vec<Vec<String>> = vec![Vec::new(); lanes.len()];
        let mut left: Vec<usize> = (0..lanes.len()).collect();
        for &carrier in carriers {
            if left.is_empty() {
                break;
            }
            let mut by_family: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for &i in &left {
                by_family.entry(lanes[i].key.family).or_default().push(i);
            }
            // Lanes of one point consecutive (a backend shares their
            // kinematics), in refusal order otherwise.
            for members in by_family.values_mut() {
                members.sort_by_key(|&i| lanes[i].point);
            }
            let parts = rescue_parts(plan, by_family, lanes, carrier, options.rescue_budget);
            let last = parts.len().saturating_sub(1);
            let mut next = Vec::new();
            let mut served = 0u64;
            for (k, members) in parts.iter().enumerate() {
                let part = RescuePart {
                    first: k == 0,
                    last: k == last,
                };
                let mut groups = Vec::with_capacity(members.len());
                for (family, members) in members {
                    groups.push(exact_lanes(
                        plan,
                        batch,
                        options.rescue,
                        carrier,
                        *family,
                        members.iter().map(|&i| lanes[i]),
                        improved,
                    )?);
                }
                let start = Instant::now();
                let RescueOutput {
                    outcomes: (direct, retest),
                    tracked,
                    uncertified,
                } = backend.rescue(carrier, &groups, part, options.poles, check, zero)?;
                report.time(
                    match carrier {
                        RescueCarrier::DoubleDouble => LANE_RESCUE_DD,
                        RescueCarrier::Arbitrary(_) => LANE_RESCUE_ARB,
                    },
                    start,
                );
                drop(groups);
                for (g, (_, members)) in members.iter().enumerate() {
                    for (row, &i) in members.iter().enumerate() {
                        let test = retest.as_ref().map(|c| &c[g][row]);
                        let uncertainty = tracked
                            .as_ref()
                            .and_then(|t| t.get(g)?.get(row).cloned())
                            .filter(|u| !u.is_empty());
                        let reason = uncertified
                            .iter()
                            .find(|&&(ug, ur, _)| (ug, ur) == (g, row))
                            .map(|&(_, _, reason)| reason);
                        match (&direct[g][row], test) {
                            (Ok(value), None) => {
                                out[i] = Some((value.clone(), None, carrier, uncertainty));
                                uncertain[i] = reason;
                                served += 1;
                            }
                            (Ok(value), Some(Ok(test))) => {
                                out[i] =
                                    Some((value.clone(), Some(test.clone()), carrier, uncertainty));
                                uncertain[i] = reason;
                                served += 1;
                            }
                            (Err(status), _) | (_, Some(Err(status))) => {
                                let frame = if direct[g][row].is_ok() {
                                    "re-test "
                                } else {
                                    ""
                                };
                                attempts[i].push(format!("{}: {frame}{status}", carrier.label()));
                                next.push(i);
                            }
                        }
                    }
                }
            }
            report.count(
                match carrier {
                    RescueCarrier::DoubleDouble => LANES_RESCUED_DD,
                    RescueCarrier::Arbitrary(_) => LANES_RESCUED_ARB,
                },
                served,
            );
            left = next;
        }
        report.count(LANES_UNRESCUED, left.len() as u64);
        for i in 0..lanes.len() {
            if out[i].is_some() {
                attempts[i].clear();
            }
        }
        Ok((out, attempts, uncertain))
    }

    /// The exact inputs of the pending lanes `lanes` of `family` in
    /// `carrier` ([`RescueInputs`]); `improved` caches each point's improved
    /// legs per carrier.
    #[allow(clippy::too_many_arguments)]
    fn exact_lanes<'p, T: Carrier + 'p>(
        plan: &LoopProgramV4,
        batch: &V2Batch<T>,
        inputs: RescueInputs,
        carrier: RescueCarrier,
        family: usize,
        lanes: impl Iterator<Item = &'p Pending<T>>,
        improved: &Cures,
    ) -> RusticolResult<ExactLanes> {
        let plan_family = &plan.families[family];
        let n = plan_family.propagators();
        let masks = plan_family.shift_masks();
        let lift = |value: &T| {
            exact_value(value).ok_or_else(|| {
                RusticolError::evaluation("the lane rescue lifts a non-finite value")
            })
        };
        let mut out = ExactLanes {
            family,
            propagators: n,
            rank: plan_family.rank,
            points: Vec::new(),
            keys: Vec::new(),
            shifts: Vec::new(),
            masses: Vec::new(),
            scales: Vec::new(),
            s_matrix: Vec::new(),
            coefficients: Vec::new(),
        };
        for lane in lanes {
            let point = lane.point;
            let legs = match inputs {
                RescueInputs::Improved { n_initial, variant } => {
                    cured_legs(improved, batch, point, n_initial, variant, carrier)
                }
                _ => batch.momenta[point].clone(),
            };
            let (shifts, squares) = exact_kinematics(&legs, &batch.leg_masses, &masks);
            out.points.push(point);
            out.keys.push(lane.key);
            for shift in shifts {
                for component in shift {
                    out.shifts.push(component);
                }
            }
            for &(_, mass) in &plan_family.sequence {
                let im = batch
                    .masses_imaginary
                    .get(mass)
                    .cloned()
                    .unwrap_or_else(|| Rational::from(0));
                out.masses.push([batch.masses[mass].clone(), im]);
            }
            out.scales.push(batch.scales[point].clone());
            out.s_matrix.extend(squares);
            for c in &lane.coefficients {
                out.coefficients.push([lift(&c.re)?, lift(&c.im)?]);
            }
        }
        Ok(out)
    }

    /// The incoming legs of `point` improved in `carrier` ([`improve_legs`]),
    /// from the call's cache `cures` (computed once per point and carrier,
    /// shared by the lane rescue and the refinement).
    pub(crate) fn cured_legs<T>(
        cures: &Cures,
        batch: &V2Batch<T>,
        point: usize,
        n_initial: usize,
        variant: crate::kinematics_improvement::Variant,
        carrier: RescueCarrier,
    ) -> Vec<Rational> {
        if let Some(found) = cures.lock().expect("the cure cache").get(&(point, carrier)) {
            return found.clone();
        }
        // Computed outside the lock (a point is cured once per carrier in
        // practice: the executor's chunks partition the points).
        let legs = improve_legs(batch, point, n_initial, variant, carrier);
        cures
            .lock()
            .expect("the cure cache")
            .entry((point, carrier))
            .or_insert(legs)
            .clone()
    }

    /// The incoming legs of `point` improved in `carrier`
    /// ([`RescueInputs::Improved`]): physical momenta (the `n_initial`
    /// initial states first, the final states' negated), MadLoop's default
    /// chain toward the bound leg masses, back to incoming; the given legs
    /// where the improvement leaves the point as given.
    fn improve_legs<T>(
        batch: &V2Batch<T>,
        point: usize,
        n_initial: usize,
        variant: crate::kinematics_improvement::Variant,
        carrier: RescueCarrier,
    ) -> Vec<Rational> {
        use crate::kinematics_improvement::{Arithmetic, Tolerances, improve_exact};
        let given = &batch.momenta[point];
        let count = given.len() / 4;
        if n_initial == 0 || n_initial >= count {
            return given.clone();
        }
        let sign = |k: usize, x: &Rational| if k < n_initial { x.clone() } else { -x.clone() };
        let legs: Vec<[Rational; 4]> = (0..count)
            .map(|k| std::array::from_fn(|mu| sign(k, &given[4 * k + mu])))
            .collect();
        let masses: Vec<Option<Rational>> = if batch.leg_masses.len() == count {
            batch.leg_masses.clone()
        } else {
            vec![None; count]
        };
        let arithmetic = match carrier {
            RescueCarrier::DoubleDouble => Arithmetic::DoubleDouble,
            RescueCarrier::Arbitrary(_) => Arithmetic::Arbitrary(carrier.bits()),
        };
        let (out, _) = improve_exact(
            &legs,
            n_initial,
            &masses,
            arithmetic,
            variant,
            true,
            &Tolerances::default(),
        );
        out.iter()
            .enumerate()
            .flat_map(|(k, leg)| (0..4).map(move |mu| sign(k, &leg[mu])))
            .collect()
    }

    /// The loop amplitude of an amplitude-mode point (M-LIT LIT-AMP, the
    /// native amplitude sum): per (loop order, column) `i/(16π²) Σ_f Ω_f`
    /// over the point's lanes sorted by key (families in plan order), the
    /// re-test's amplitude and the budget `Σ_f |ΔΩ_f| / (16π²)` when a
    /// check ran, the term scale `Σ_f Σ_α |N_α| |I_α| / (16π²)` when asked
    /// (`terms`, [`V2Options::term_scale`]); the raw lanes kept only when
    /// asked (`raw_lanes`).
    /// The stage of the per-point assembly at the end of an evaluation
    /// (the lanes sorted, summed and budgeted into each point's result).
    const ASSEMBLY: &str = "assembly";

    /// Lanes (direct and re-test) whose per-point assembly outweighs one
    /// parallel task on the executor's pool: below twice this many in a
    /// call, its points are assembled one after another. Measured on the
    /// production build (binary64, 8 threads): a lane costs about 20 ns to
    /// sort, sum and budget, a fan-out over the pool about 20 us, so a task
    /// pays from about a thousand lanes.
    const ASSEMBLY_LANES_PER_TASK: usize = 1024;

    /// One point's inputs to its result (`Assembly::point`), taken from the
    /// call's per-point sinks.
    struct PointParts<T> {
        failures: Vec<String>,
        measures: Vec<LaneMeasure>,
        lanes: LaneValues<T>,
        tests: LaneValues<T>,
        terms: Vec<Vec<T>>,
        rescued: Vec<(LaneKey, RescueCarrier)>,
        local_rescued: Vec<(LaneKey, RescueCarrier, f64)>,
        uncertified: Vec<(LaneKey, &'static str)>,
        uncertified_bounds: Vec<(LaneKey, [f64; 3])>,
        rescued_moments: Vec<(usize, usize, RescueCarrier)>,
    }

    /// The per-call settings of the per-point assembly at the end of
    /// `evaluate_lanes`: a point's result depends on its own inputs only.
    struct Assembly<'a, T> {
        plan: &'a LoopProgramV4,
        zero: &'a T,
        factor: &'a Complex<T>,
        width: usize,
        check: bool,
        term_scale: bool,
        raw_lanes: bool,
    }

    impl<T: Real + Send + Sync> Assembly<'_, T> {
        /// Every point's result, in point order, from `take(point)`. Points
        /// are independent: on a pool of more than one thread, a call with
        /// at least `2 * lanes_per_task` lanes (direct and re-test) assembles
        /// them in parallel, about `lanes_per_task` lanes per task; else one
        /// after another, as on one thread.
        fn points(
            &self,
            points: usize,
            lanes: usize,
            lanes_per_task: usize,
            mut take: impl FnMut(usize) -> PointParts<T>,
        ) -> Vec<PointResult<T>> {
            let lanes_per_task = lanes_per_task.max(1);
            if points > 1 && rayon::current_num_threads() > 1 && lanes >= 2 * lanes_per_task {
                let parts: Vec<PointParts<T>> = (0..points).map(take).collect();
                let tasks = lanes / lanes_per_task;
                return parts
                    .into_par_iter()
                    .with_min_len(points.div_ceil(tasks).max(1))
                    .map(|part| self.point(part))
                    .collect();
            }
            let mut results = Vec::with_capacity(points);
            for point in 0..points {
                results.push(self.point(take(point)));
            }
            results
        }

        /// One point's result: its failures, else (amplitude-mode plans) the
        /// native amplitude sum per (loop order, column), else its lanes in
        /// key order, the bare virtual per column and the re-test budget.
        fn point(&self, part: PointParts<T>) -> PointResult<T> {
            let PointParts {
                failures,
                measures,
                lanes,
                tests,
                terms,
                rescued,
                local_rescued,
                uncertified,
                uncertified_bounds,
                rescued_moments,
            } = part;
            let (plan, zero, width) = (self.plan, self.zero, self.width);
            if !failures.is_empty() {
                return PointResult {
                    families: Vec::new(),
                    check: None,
                    bare: Vec::new(),
                    budget: None,
                    amplitudes: Vec::new(),
                    amplitude_check: None,
                    amplitude_budget: None,
                    amplitude_scale: Vec::new(),
                    failures,
                    measures,
                    rescued: Vec::new(),
                    rescued_moments: Vec::new(),
                    local_rescued: Vec::new(),
                    uncertified: Vec::new(),
                    uncertified_bounds: Vec::new(),
                };
            }
            // The lanes (and the re-test's) in key order.
            let order = lanes.sorted();
            let tests = self.check.then(|| {
                let order = tests.sorted();
                (tests, order)
            });
            if plan.amplitude {
                // Amplitude-mode plans: the native amplitude sum per (loop
                // order, column).
                let terms = self.term_scale.then_some(terms);
                let mut result = amplitude_result(
                    plan,
                    zero,
                    width,
                    (&lanes, &order),
                    tests.as_ref().map(|(t, o)| (t, o.as_slice())),
                    terms,
                    self.raw_lanes,
                );
                result.rescued = rescued;
                result.local_rescued = local_rescued;
                result.uncertified = uncertified;
                result.uncertified_bounds = uncertified_bounds;
                result.rescued_moments = rescued_moments;
                return result;
            }
            let mut sums =
                vec![vec![Complex::new(zero.clone(), zero.clone()); width]; plan.columns];
            for &lane in &order {
                for (s, z) in sums[lanes.keys[lane].column]
                    .iter_mut()
                    .zip(lanes.value(lane))
                {
                    *s += z;
                }
            }
            let two = zero.from_usize(2);
            let bare = sums
                .iter()
                .map(|column| {
                    column
                        .iter()
                        .map(|z| two.clone() * (self.factor.clone() * z).re)
                        .collect()
                })
                .collect();
            let (check, budget) = match tests {
                Some((tests, tests_order)) => {
                    let mut budget = vec![vec![zero.clone(); width]; plan.columns];
                    for (&lane, &test) in order.iter().zip(&tests_order) {
                        let key = &lanes.keys[lane];
                        debug_assert_eq!(key, &tests.keys[test]);
                        add_to_budget(
                            &mut budget[key.column],
                            &deviation(lanes.value(lane), tests.value(test)),
                            plan.average,
                        );
                    }
                    (Some(tests.pairs(&tests_order)), Some(budget))
                }
                None => (None, None),
            };
            PointResult {
                families: lanes.pairs(&order),
                check,
                bare,
                budget,
                amplitudes: Vec::new(),
                amplitude_check: None,
                amplitude_budget: None,
                amplitude_scale: Vec::new(),
                failures: Vec::new(),
                measures: Vec::new(),
                rescued,
                rescued_moments,
                local_rescued,
                uncertified,
                uncertified_bounds,
            }
        }
    }

    /// `lanes` and `tests`: a point's lanes and the order that sorts them
    /// by key.
    fn amplitude_result<T: Real>(
        plan: &LoopProgramV4,
        zero: &T,
        width: usize,
        lanes: (&LaneValues<T>, &[usize]),
        tests: Option<(&LaneValues<T>, &[usize])>,
        terms: Option<Vec<Vec<T>>>,
        raw_lanes: bool,
    ) -> PointResult<T> {
        let pi = zero.pi();
        let scale = zero.one() / (zero.from_usize(16) * &pi * &pi);
        let factor = Complex::new(zero.clone(), scale.clone());
        let slots = plan.order_count * plan.columns;
        let slot = |key: &LaneKey| key.order * plan.columns + key.column;
        let sum = |(lanes, order): (&LaneValues<T>, &[usize])| {
            let mut out = vec![vec![Complex::new(zero.clone(), zero.clone()); width]; slots];
            for &lane in order {
                for (s, z) in out[slot(&lanes.keys[lane])]
                    .iter_mut()
                    .zip(lanes.value(lane))
                {
                    *s += z;
                }
            }
            for amplitude in &mut out {
                for z in amplitude.iter_mut() {
                    *z = factor.clone() * &*z;
                }
            }
            out
        };
        let amplitudes = sum(lanes);
        // A point none of whose lanes was reduced has no term (all zero).
        let amplitude_scale = match terms {
            Some(terms) if terms.is_empty() => vec![vec![zero.clone(); width]; slots],
            Some(mut terms) => {
                for z in terms.iter_mut().flatten() {
                    *z = scale.clone() * &*z;
                }
                terms
            }
            None => Vec::new(),
        };
        let (amplitude_check, amplitude_budget) = match tests {
            Some((test_lanes, test_order)) => {
                let mut budget = vec![vec![zero.clone(); width]; slots];
                for (&lane, &test) in lanes.1.iter().zip(test_order) {
                    let key = &lanes.0.keys[lane];
                    debug_assert_eq!(key, &test_lanes.keys[test]);
                    let d = deviation(lanes.0.value(lane), test_lanes.value(test));
                    for (b, d) in budget[slot(key)].iter_mut().zip(d) {
                        *b += scale.clone() * &d;
                    }
                }
                (Some(sum((test_lanes, test_order))), Some(budget))
            }
            None => (None, None),
        };
        PointResult {
            families: if raw_lanes {
                lanes.0.pairs(lanes.1)
            } else {
                Vec::new()
            },
            check: tests
                .filter(|_| raw_lanes)
                .map(|(test_lanes, test_order)| test_lanes.pairs(test_order)),
            bare: Vec::new(),
            budget: None,
            amplitudes,
            amplitude_check,
            amplitude_budget,
            amplitude_scale,
            failures: Vec::new(),
            measures: Vec::new(),
            rescued: Vec::new(),
            rescued_moments: Vec::new(),
            local_rescued: Vec::new(),
            uncertified: Vec::new(),
            uncertified_bounds: Vec::new(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::loop_v2::dress::V2Batch;
        use symbolica::domains::float::{Float, Numeric as _, RealScalar as _};
        use symbolica::domains::rational::Rational;

        /// Two scalar bubble families of a two-leg "process": one seeded
        /// trace step each, the factor a constant, so each family numerator
        /// is `2 conj(A0)` at rank 0.
        const PLAN: &[u8] =
            br#"{"schema":4,"legs":2,"rows":1,"helicities":[[0],[0]],"columns":1,"average":1,
            "born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[],"outputs":[[[0,[]]]]}],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":1,"mask":0,"row_helicities":[[]],
                "fused":[[0,0,0,0,0,0]],
                "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                    "bindings":[{"kernel":0,"inputs":[],"entries":[0]}]}]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],"seeds":[{"classes":[[0,"1","0"]]}],
            "families":[FAMILY,FAMILY],"forward":null}"#;
        const FAMILY: &str = r#"{"sequence":[[1,0],[2,0]],"rank":0,"orders":[0],
            "leaves":[{"seed":0,"weight":"1"}],
            "steps":[{"seeded":true,"trace":0,"out":0,"rows":1,"d_alpha":1,"d_out":1,"degree":0,
                "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0,"links":[0,0,0]}]}]}"#;

        /// Fails every lane of point 0 in its first reduction and records the
        /// points each call receives.
        #[derive(Default)]
        struct Failing {
            calls: Vec<Vec<usize>>,
        }

        impl V2Backend<f64> for Failing {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                poles: Poles,
                check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                assert!(poles == Poles::All && check.is_none());
                let first = self.calls.is_empty();
                self.calls
                    .push(groups.iter().flat_map(|g| g.points.clone()).collect());
                let direct = groups
                    .iter()
                    .map(|group| {
                        group
                            .points
                            .iter()
                            .zip(group.coefficients.iter())
                            .map(|(&point, c)| -> LaneOutcome<f64> {
                                if first && point == 0 {
                                    Err("ImpreciseResult".into())
                                } else {
                                    let zero = Complex::new(0.0, 0.0);
                                    Ok(vec![*c, zero, zero])
                                }
                            })
                            .collect()
                    })
                    .collect();
                Ok((direct, None))
            }
        }

        /// A rank-2 triangle family with two loop orders: the scatter's
        /// fixture.
        const SCATTER_FAMILY: &str = r#"{"sequence":[[1,0],[2,0],[4,0]],"rank":2,"orders":[0,1],
            "leaves":[{"seed":0,"weight":"1"}],
            "steps":[{"seeded":true,"trace":0,"out":0,"rows":1,"d_alpha":1,"d_out":1,"degree":0,
                "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0,"links":[0,0,0]}]}]}"#;

        /// The bits of every vector of a group.
        fn group_bits(group: &FamilyLanes<f64>) -> (Vec<usize>, Vec<LaneKey>, Vec<Vec<u64>>) {
            let bits = |values: &[Complex<f64>]| {
                values
                    .iter()
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                    .collect::<Vec<_>>()
            };
            // Either kinematic layout, read per lane.
            let (shifts, masses, scales, s_matrix) = group.per_lane_kinematics();
            (
                group.points.clone(),
                group.keys.clone(),
                [&shifts, &masses, &scales, &s_matrix, &group.coefficients[..]]
                    .map(|v| bits(v))
                    .to_vec(),
            )
        }

        /// The cache-linear scatter against the lane-outer reference on
        /// one chunk of `L` lanes: several columns and loop orders, sparse
        /// and all-zero blocks, signed zeros, a non-finite lane and a point
        /// failed before the scatter; bit for bit, with the same failures.
        fn scatter_matches_reference<const L: usize>(points: usize, seed: u64) {
            let text = std::str::from_utf8(PLAN)
                .unwrap()
                .replace("FAMILY,FAMILY", SCATTER_FAMILY)
                .replace(r#""legs":2"#, r#""legs":3"#)
                .replace(r#""helicities":[[0],[0]]"#, r#""helicities":[[0],[0],[0]]"#);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e + 3, 1, -e, e + 1, e + 2, -1, e, -e - 1, 2 * e, 3, e - 2, 5]
                    .map(Rational::from)
                    .to_vec()
            };
            let batch = V2Batch {
                momenta: (1..=points as i64).map(momentum).collect(),
                scales: (1..=points as i64).map(Rational::from).collect(),
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); points],
                born: vec![vec![Complex::new(1.0, 1.0)]; points],
            };
            let chunk: Vec<usize> = (0..points.min(L)).collect();
            let data = LaneData::<f64, L>::new(&plan, &batch, &chunk, &0.0).unwrap();
            let columns = 5;
            let mut numerator =
                FamilyNumerator::zeros::<L>(0, &plan.families[0], columns, &0.0);
            let mut state = seed;
            let mut random = move || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                state >> 11
            };
            let v = 2 * L;
            for accumulator in &mut numerator.accumulators {
                let width = accumulator.len() / columns;
                for (slot, block) in accumulator.chunks_exact_mut(width).enumerate() {
                    // Column 1 stays zero; column 3 holds signed zeros only.
                    if slot == 1 {
                        continue;
                    }
                    for z in block.chunks_exact_mut(v) {
                        for x in z.iter_mut() {
                            let r = random();
                            *x = match (slot, r % 7) {
                                (3, 0) => -0.0,
                                (3, _) => 0.0,
                                (_, 0 | 1) => 0.0,
                                (_, 2) => -0.0,
                                _ => (r % 1000) as f64 / 37.0 - 13.0,
                            };
                        }
                    }
                    // Column 4 is zero on every other lane.
                    if slot == 4 {
                        for z in block.chunks_exact_mut(v) {
                            for l in (0..L).step_by(2) {
                                z[l] = 0.0;
                                z[L + l] = 0.0;
                            }
                        }
                    }
                }
            }
            // A non-finite lane (the last real one when there are three).
            if chunk.len() >= 3 {
                let lane = chunk.len() - 1;
                numerator.accumulators[1][2 * v + L + lane] = f64::NAN;
            }
            let scales: Vec<Complex<f64>> = (0..L)
                .map(|l| Complex::new(1.5 + l as f64, 0.0))
                .collect();
            let masses = vec![Complex::new(0.75, -0.25)];
            // None: the reference; else `lanes_with` with `shared`.
            let run = |mode: Option<bool>| {
                let mut failures: Vec<Vec<String>> = vec![Vec::new(); points];
                // Point 1 failed before the scatter.
                if points > 1 {
                    failures[1].push("earlier".into());
                }
                let failed = |f: &Vec<Vec<String>>, point: usize| !f[point].is_empty();
                let fail = |f: &mut Vec<Vec<String>>, point: usize, why: String| f[point].push(why);
                let group = match mode {
                    None => lanes_with_reference(
                        &plan, &masses, &scales, &numerator, &data, &mut failures, failed, fail,
                    ),
                    Some(shared) => lanes_with(
                        &plan,
                        &masses,
                        &scales,
                        &numerator,
                        &data,
                        shared,
                        &mut failures,
                        failed,
                        fail,
                    ),
                };
                (group, failures)
            };
            let bits = |(group, failures): (FamilyLanes<f64>, Vec<Vec<String>>)| {
                (group_bits(&group), failures)
            };
            let (new, reference) = (bits(run(Some(false))), bits(run(None)));
            assert!(!new.0.1.is_empty() || chunk.len() <= 1 && points > 1);
            assert_eq!(new, reference, "L = {L}, {points} points");
            // The shared layout: one kinematic row per point with lanes,
            // read per lane bit for bit as the per-lane one.
            let (mut shared, failures) = run(Some(true));
            let mut rows = shared.points.clone();
            rows.dedup();
            assert_eq!(shared.scales.len(), rows.len());
            assert!(shared.shares_kinematics() || shared.keys.is_empty());
            assert_eq!((group_bits(&shared), failures), reference, "shared, L = {L}");
            // Dropping a point keeps the other rows and renumbers them.
            if let Some(&dropped) = rows.first() {
                let (mut plain, _) = run(Some(false));
                plain.retain_points(|point| point != dropped);
                shared.retain_points(|point| point != dropped);
                assert_eq!(shared.scales.len(), rows.len() - 1);
                assert_eq!(group_bits(&shared), group_bits(&plain), "retained, L = {L}");
            }
        }

        #[test]
        fn the_cache_linear_scatter_is_bitwise_the_lane_outer_one() {
            for seed in [1, 7, 42] {
                scatter_matches_reference::<1>(1, seed);
                scatter_matches_reference::<4>(4, seed);
                scatter_matches_reference::<4>(3, seed);
                scatter_matches_reference::<8>(8, seed);
                scatter_matches_reference::<8>(5, seed);
                scatter_matches_reference::<16>(16, seed);
                scatter_matches_reference::<16>(11, seed);
            }
        }

        #[test]
        fn failed_points_are_compacted_out_of_later_buckets() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 1.0)], vec![Complex::new(3.0, 0.0)]],
            };
            let options = V2Options {
                chunk_families: 1,
                ..V2Options::default()
            };
            let mut backend = Failing::default();
            let (results, report) = executor
                .evaluate(&batch, &0.0, &mut backend, options)
                .unwrap();
            // One bucket chunk per family; point 0 fails in the first and is
            // not reduced again.
            assert_eq!(backend.calls, [vec![0, 1], vec![1]]);
            assert_eq!(results[0].failures.len(), 1);
            assert!(results[0].failures[0].contains("ImpreciseResult"));
            assert!(results[0].bare.is_empty());
            let lanes = &results[1].families;
            assert!(results[1].failures.is_empty() && lanes.len() == 2);
            for (_key, value) in lanes {
                assert_eq!(value[0], Complex::new(6.0, 0.0));
            }
            assert_eq!(report.counts["reduction lanes"], 3);
        }

        /// A received group: its family, points, keys and the bits of every
        /// lane input.
        type Received = (usize, Vec<usize>, Vec<LaneKey>, Vec<u64>);

        /// Records every group it receives (points, keys and the bits of
        /// every lane input) and serves each lane its first coefficient.
        #[derive(Default)]
        struct Recording {
            groups: Vec<Received>,
        }

        impl V2Backend<f64> for Recording {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                _poles: Poles,
                _check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                let bits = |values: &[Complex<f64>]| {
                    values
                        .iter()
                        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                        .collect::<Vec<_>>()
                };
                let direct = groups
                    .iter()
                    .map(|group| {
                        let mut inputs = bits(&group.coefficients);
                        for values in [&group.shifts, &group.masses, &group.scales, &group.s_matrix]
                        {
                            inputs.extend(bits(values));
                        }
                        self.groups.push((
                            group.family,
                            group.points.clone(),
                            group.keys.clone(),
                            inputs,
                        ));
                        let monomials = group.coefficients.len() / group.keys.len().max(1);
                        (0..group.keys.len())
                            .map(|lane| -> LaneOutcome<f64> {
                                let zero = Complex::new(0.0, 0.0);
                                Ok(vec![group.coefficients[lane * monomials], zero, zero])
                            })
                            .collect()
                    })
                    .collect();
                Ok((direct, None))
            }
        }

        /// Six families in one bucket chunk (the scatter runs its numerators
        /// in parallel on several threads), four points of which point 1 has
        /// a non-finite Born (every numerator fails it; the first records
        /// it): the backend's groups and the results are bitwise those of one
        /// thread at 2, 4 and 8 threads.
        #[test]
        fn the_scatter_on_several_threads_is_bitwise_the_serial_one() {
            let families = [FAMILY; 6].join(",");
            let text = std::str::from_utf8(PLAN)
                .unwrap()
                .replace("FAMILY,FAMILY", &families);
            let plan = Arc::new(LoopProgramV4::load(text.as_bytes()).unwrap());
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: (1..=4).map(momentum).collect(),
                scales: vec![Rational::from(1); 4],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 4],
                born: vec![
                    vec![Complex::new(1.0, 1.0)],
                    vec![Complex::new(f64::NAN, 0.0)],
                    vec![Complex::new(3.0, -0.5)],
                    vec![Complex::new(0.25, 2.0)],
                ],
            };
            let run = |threads: usize| {
                let executor = V2Executor::new(plan.clone(), DEFAULT_LANES, Some(threads)).unwrap();
                let mut backend = Recording::default();
                let (results, report) = executor
                    .evaluate(&batch, &0.0, &mut backend, V2Options::default())
                    .unwrap();
                let results: Vec<_> = results
                    .iter()
                    .map(|result| {
                        let lanes: Vec<_> = result
                            .families
                            .iter()
                            .map(|(key, value)| {
                                (
                                    *key,
                                    value
                                        .iter()
                                        .map(|z| (z.re.to_bits(), z.im.to_bits()))
                                        .collect::<Vec<_>>(),
                                )
                            })
                            .collect();
                        (lanes, result.failures.clone())
                    })
                    .collect();
                (backend.groups, results, report.counts["reduction lanes"])
            };
            let expected = run(1);
            assert_eq!(expected.0.len(), 6, "one group per family");
            assert!(
                expected
                    .0
                    .iter()
                    .all(|(_, points, ..)| !points.contains(&1))
            );
            assert_eq!(
                expected.1[1].1.len(),
                1,
                "the first numerator fails point 1"
            );
            assert!(expected.1[1].1[0].contains("non-finite numerator"));
            assert_eq!(expected.2, 18);
            for threads in [2, 4, 8] {
                assert_eq!(run(threads), expected, "{threads} threads");
            }
        }

        /// The per-point assembly at the end of an evaluation (lanes sorted,
        /// summed per column, re-test budget; amplitude sums in amplitude
        /// mode) on several threads, one task per few lanes, is bitwise the
        /// serial one: seven points of shuffled lanes over three columns
        /// with values of very different sizes (the sums depend on their
        /// order), a re-test in its own order, a failed point.
        #[test]
        fn the_point_assembly_on_several_threads_is_bitwise_the_serial_one() {
            let mut seed = 0x2545_f491_4f6c_dd1d_u64;
            let mut next = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let value = |r: u64| {
                let size = 10f64.powi((r % 31) as i32 - 15);
                let x = ((r >> 8) % 1_000_003) as f64 / 7.0 - 70_000.0;
                Complex::new(x * size, (x - 3.25) * size / 3.0)
            };
            let points = 7;
            let mut inputs = Vec::new();
            for point in 0..points {
                let count = 40 + (next() % 60) as usize;
                let mut lanes = Vec::new();
                for i in 0..count {
                    let key = LaneKey {
                        family: i / 3,
                        order: (i / 2) % 2,
                        column: i % 3,
                    };
                    lanes.push((key, (0..3).map(|_| value(next())).collect::<Vec<_>>()));
                }
                let mut tests = lanes.clone();
                for (_, values) in &mut tests {
                    for z in values.iter_mut() {
                        *z += value(next()) * Complex::new(1e-9, 0.0);
                    }
                }
                // Shuffled: the assembly sorts both by key.
                for k in (1..lanes.len()).rev() {
                    lanes.swap(k, (next() % (k as u64 + 1)) as usize);
                    let j = (next() % (k as u64 + 1)) as usize;
                    tests.swap(k, j);
                }
                let failures = if point == 4 {
                    vec!["a failed point".to_string()]
                } else {
                    Vec::new()
                };
                inputs.push((failures, lanes, tests));
            }
            let bits = |z: &Complex<f64>| (z.re.to_bits(), z.im.to_bits());
            let run = |threads: usize, amplitude: bool| {
                let text = std::str::from_utf8(PLAN)
                    .unwrap()
                    .replace("FAMILY,FAMILY", &[FAMILY; 2].join(","));
                let mut plan = LoopProgramV4::load(text.as_bytes()).unwrap();
                plan.columns = 3;
                plan.average = 6;
                plan.amplitude = amplitude;
                plan.order_count = 2;
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let zero = 0.0;
                let pi = zero.pi();
                let factor = Complex::new(0.0, 1.0 / (16.0 * pi * pi * plan.average as f64));
                let assembly = Assembly {
                    plan: &plan,
                    zero: &zero,
                    factor: &factor,
                    width: 3,
                    check: true,
                    term_scale: false,
                    raw_lanes: true,
                };
                let lanes: usize = inputs.iter().map(|(_, l, t)| l.len() + t.len()).sum();
                let results = pool.install(|| {
                    assembly.points(points, lanes, 1, |point| {
                        let (failures, lanes, tests) = inputs[point].clone();
                        PointParts {
                            failures,
                            measures: Vec::new(),
                            lanes: LaneValues::from_pairs(lanes),
                            tests: LaneValues::from_pairs(tests),
                            terms: Vec::new(),
                            rescued: Vec::new(),
                            local_rescued: Vec::new(),
                            uncertified: Vec::new(),
                            uncertified_bounds: Vec::new(),
                            rescued_moments: Vec::new(),
                        }
                    })
                });
                results
                    .iter()
                    .map(|r| {
                        let lanes = |lanes: &[(LaneKey, Vec<Complex<f64>>)]| {
                            lanes
                                .iter()
                                .map(|(key, v)| (*key, v.iter().map(bits).collect::<Vec<_>>()))
                                .collect::<Vec<_>>()
                        };
                        let reals = |rows: &[Vec<f64>]| {
                            rows.iter()
                                .map(|row| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                                .collect::<Vec<_>>()
                        };
                        let slots = |rows: &[Vec<Complex<f64>>]| {
                            rows.iter()
                                .map(|row| row.iter().map(bits).collect::<Vec<_>>())
                                .collect::<Vec<_>>()
                        };
                        (
                            lanes(&r.families),
                            r.check.as_deref().map(lanes),
                            reals(&r.bare),
                            r.budget.as_deref().map(reals),
                            slots(&r.amplitudes),
                            r.amplitude_check.as_deref().map(slots),
                            r.amplitude_budget.as_deref().map(reals),
                            r.failures.clone(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            // The reference: each point's (key, values) pairs sorted by key
            // and summed in that order, as before the flat lane storage.
            let pi = 0.0f64.pi();
            let sorted = |lanes: &[(LaneKey, Vec<Complex<f64>>)]| {
                let mut lanes = lanes.to_vec();
                lanes.sort_by_key(|(key, _)| *key);
                lanes
            };
            for amplitude in [false, true] {
                let expected = run(1, amplitude);
                for (point, (failures, lanes, _)) in inputs.iter().enumerate() {
                    if !failures.is_empty() {
                        continue;
                    }
                    let lanes = sorted(lanes);
                    let pairs: Vec<_> = lanes
                        .iter()
                        .map(|(key, v)| (*key, v.iter().map(bits).collect::<Vec<_>>()))
                        .collect();
                    assert_eq!(expected[point].0, pairs);
                    let slots = if amplitude { 2 * 3 } else { 3 };
                    let mut sums = vec![vec![Complex::new(0.0, 0.0); 3]; slots];
                    for (key, value) in &lanes {
                        let slot = if amplitude { key.order * 3 + key.column } else { key.column };
                        for (s, z) in sums[slot].iter_mut().zip(value) {
                            *s += z;
                        }
                    }
                    if amplitude {
                        let factor = Complex::new(0.0, 1.0 / (16.0 * pi * pi));
                        let amplitudes: Vec<Vec<_>> = sums
                            .iter()
                            .map(|slot| slot.iter().map(|z| bits(&(factor * z))).collect())
                            .collect();
                        assert_eq!(expected[point].4, amplitudes);
                    } else {
                        let factor = Complex::new(0.0, 1.0 / (16.0 * pi * pi * 6.0));
                        let bare: Vec<Vec<_>> = sums
                            .iter()
                            .map(|column| {
                                column
                                    .iter()
                                    .map(|z| (2.0 * (factor * z).re).to_bits())
                                    .collect()
                            })
                            .collect();
                        assert_eq!(expected[point].2, bare);
                    }
                }
                assert_eq!(expected.len(), points);
                assert_eq!(expected[4].7, ["a failed point"]);
                assert!(expected[4].0.is_empty() && expected[0].0.len() >= 40);
                assert_eq!(expected[0].2.len(), if amplitude { 0 } else { 3 });
                for threads in [2, 4, 8] {
                    assert_eq!(run(threads, amplitude), expected, "{threads} threads");
                }
            }
        }

        /// `retain_points` keeps the lanes of the kept points with all their
        /// inputs.
        #[test]
        fn retained_lanes_keep_their_inputs() {
            let c = |x: f64| Complex::new(x, -x);
            let mut lanes = FamilyLanes {
                family: 0,
                propagators: 1,
                rank: 0,
                points: vec![0, 1, 1, 2],
                keys: (0..4)
                    .map(|column| LaneKey {
                        family: 0,
                        order: 0,
                        column,
                    })
                    .collect(),
                shifts: (0..16).map(|k| c(k as f64)).collect(),
                masses: (0..4).map(|k| c(10.0 + k as f64)).collect(),
                scales: (0..4).map(|k| c(20.0 + k as f64)).collect(),
                s_matrix: (0..4).map(|k| c(30.0 + k as f64)).collect(),
                coefficients: (0..8).map(|k| c(40.0 + k as f64)).collect(),
                partners: Vec::new(),
                kinematics: Vec::new(),
            };
            lanes.retain_points(|point| point != 1);
            assert_eq!(lanes.points, [0, 2]);
            assert_eq!(
                lanes.keys.iter().map(|k| k.column).collect::<Vec<_>>(),
                [0, 3]
            );
            assert_eq!(
                lanes.shifts,
                [0.0, 1.0, 2.0, 3.0, 12.0, 13.0, 14.0, 15.0].map(c)
            );
            assert_eq!(lanes.masses, [10.0, 13.0].map(c));
            assert_eq!(lanes.scales, [20.0, 23.0].map(c));
            assert_eq!(lanes.s_matrix, [30.0, 33.0].map(c));
            assert_eq!(lanes.coefficients, [40.0, 41.0, 46.0, 47.0].map(c));
        }

        /// `retain_points` renumbers the partner pairs of the kept lanes and
        /// drops those of a removed point (a partner-only refusal removes its
        /// point's representative too: pairs never span points).
        #[test]
        fn retained_lanes_renumber_their_partner_pairs() {
            use crate::loop_v2::parity::PartnerPhase;
            let c = |x: f64| Complex::new(x, -x);
            let pair = |representative, partner, phase| LanePartner {
                representative,
                partner,
                phase,
            };
            let mut lanes = FamilyLanes {
                family: 0,
                propagators: 1,
                rank: 0,
                points: vec![0, 0, 1, 1, 2, 2],
                keys: (0..6)
                    .map(|column| LaneKey {
                        family: 0,
                        order: 0,
                        column,
                    })
                    .collect(),
                shifts: (0..24).map(|k| c(k as f64)).collect(),
                masses: (0..6).map(|k| c(k as f64)).collect(),
                scales: (0..6).map(|k| c(k as f64)).collect(),
                s_matrix: (0..6).map(|k| c(k as f64)).collect(),
                coefficients: (0..6).map(|k| c(k as f64)).collect(),
                partners: vec![
                    pair(0, 1, PartnerPhase::PosI),
                    pair(2, 3, PartnerPhase::NegOne),
                    pair(5, 4, PartnerPhase::NegI),
                ],
                kinematics: Vec::new(),
            };
            lanes.retain_points(|point| point != 1);
            assert_eq!(lanes.points, [0, 0, 2, 2]);
            assert_eq!(
                lanes.partners,
                [
                    pair(0, 1, PartnerPhase::PosI),
                    pair(3, 2, PartnerPhase::NegI)
                ]
            );
            lanes.retain_points(|point| point != 0);
            assert_eq!(lanes.partners, [pair(1, 0, PartnerPhase::NegI)]);
            assert_eq!(lanes.coefficients, [4.0, 5.0].map(c));
        }

        /// Refuses every lane of point 0 in binary64; its lane rescue
        /// refuses in double-double when `refuse_dd`, and serves in
        /// arbitrary precision unless `refuse_all`, each lane's value its
        /// exact coefficient (as binary64 serves the other points).
        #[derive(Default)]
        struct Rescuing {
            calls: Vec<Vec<usize>>,
            rescues: Vec<(RescueCarrier, Vec<(usize, Vec<usize>, Vec<[Rational; 2]>)>)>,
            refuse_dd: bool,
            refuse_all: bool,
            /// The tracked uncertainty per Laurent coefficient each lane
            /// rescued in arbitrary precision states (`RescueOutput`).
            tracked: Option<f64>,
            /// The shifts of every rescue group received (review m8).
            shifts: Vec<Vec<Rational>>,
            /// Whether the binary64 refusals state a measure (review m-c).
            measures: bool,
            /// The measures of the last `reduce`'s refused lanes.
            last: Vec<MeasuredLane>,
        }

        impl V2Backend<f64> for Rescuing {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                _poles: Poles,
                _check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                self.calls
                    .push(groups.iter().flat_map(|g| g.points.clone()).collect());
                if self.measures {
                    self.last = groups
                        .iter()
                        .enumerate()
                        .flat_map(|(group, g)| {
                            g.points.iter().enumerate().filter(|(_, p)| **p == 0).map(
                                move |(lane, _)| MeasuredLane {
                                    group,
                                    lane,
                                    check: false,
                                    measure: LaneMeasure {
                                        kind: MeasureKind::MethodChoiceDeviation,
                                        value: 0.5,
                                    },
                                },
                            )
                        })
                        .collect();
                }
                let direct = groups
                    .iter()
                    .map(|group| {
                        group
                            .points
                            .iter()
                            .zip(group.coefficients.iter())
                            .map(|(&point, c)| -> LaneOutcome<f64> {
                                if point == 0 {
                                    Err("Unstable".into())
                                } else {
                                    let zero = Complex::new(0.0, 0.0);
                                    Ok(vec![*c, zero, zero])
                                }
                            })
                            .collect()
                    })
                    .collect();
                Ok((direct, None))
            }

            fn rescue_carriers(&self, _zero: &f64) -> Vec<RescueCarrier> {
                vec![RescueCarrier::DoubleDouble, RescueCarrier::Arbitrary(77)]
            }

            fn take_lane_measures(&mut self) -> Vec<MeasuredLane> {
                std::mem::take(&mut self.last)
            }

            fn rescue(
                &mut self,
                carrier: RescueCarrier,
                groups: &[ExactLanes],
                _part: RescuePart,
                _poles: Poles,
                _check: Option<ReductionCheck>,
                zero: &f64,
            ) -> RusticolResult<RescueOutput<f64>> {
                self.rescues.push((
                    carrier,
                    groups
                        .iter()
                        .map(|g| (g.family, g.points.clone(), g.coefficients.clone()))
                        .collect(),
                ));
                self.shifts.extend(groups.iter().map(|g| g.shifts.clone()));
                let refused =
                    self.refuse_all || (self.refuse_dd && carrier == RescueCarrier::DoubleDouble);
                let direct = groups
                    .iter()
                    .map(|g| {
                        g.coefficients
                            .iter()
                            .map(|[re, im]| -> LaneOutcome<f64> {
                                if refused {
                                    return Err(format!("{} refused", carrier.name()));
                                }
                                let z = Complex::new(cast(zero, re), cast(zero, im));
                                Ok(vec![z, Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)])
                            })
                            .collect()
                    })
                    .collect();
                let tracked = match (carrier, self.tracked) {
                    (RescueCarrier::Arbitrary(_), Some(u)) => Some(
                        groups
                            .iter()
                            .map(|g| g.keys.iter().map(|_| vec![u, 0.0, 0.0]).collect())
                            .collect(),
                    ),
                    _ => None,
                };
                Ok(RescueOutput {
                    outcomes: (direct, None),
                    tracked,
                    uncertified: Vec::new(),
                })
            }
        }

        /// Review m-c (m4): a refused lane's measure reaches its point only
        /// when the lane stays refused at every rescue carrier (a rescued
        /// lane's measure would feed a later best-effort record).
        #[test]
        fn a_rescued_lanes_measure_does_not_reach_its_point() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 1.0)], vec![Complex::new(3.0, 0.0)]],
            };
            let run = |backend: &mut Rescuing, rescue: RescueInputs| {
                let options = V2Options {
                    chunk_families: 1,
                    rescue,
                    ..V2Options::default()
                };
                executor.evaluate(&batch, &0.0, backend, options).unwrap()
            };
            // Rescued (in double-double): no measure on the point.
            let mut backend = Rescuing {
                measures: true,
                ..Rescuing::default()
            };
            let (results, _) = run(&mut backend, RescueInputs::Exact);
            assert!(results[0].failures.is_empty() && !results[0].rescued.is_empty());
            assert!(results[0].measures.is_empty(), "{:?}", results[0].measures);
            // Refused at every carrier: both lanes' measures.
            let mut backend = Rescuing {
                measures: true,
                refuse_all: true,
                ..Rescuing::default()
            };
            let (results, _) = run(&mut backend, RescueInputs::Exact);
            assert!(!results[0].failures.is_empty());
            assert_eq!(results[0].measures.len(), 2);
            // Without the rescue: at once, as before (the point fails in its
            // first bucket chunk and is compacted out of the second).
            let mut backend = Rescuing {
                measures: true,
                ..Rescuing::default()
            };
            let (results, _) = run(&mut backend, RescueInputs::Off);
            assert_eq!(results[0].measures.len(), 1);
        }

        /// A rescue call: its carrier, its part and its (family, points) groups.
        type RescueCall = (RescueCarrier, RescuePart, Vec<(usize, Vec<usize>)>);

        /// Refuses every lane in both frames in binary64 and records the
        /// rescue calls. A lane rescued in double-double is refused when its
        /// point is odd (its re-test alone at point 3), in arbitrary
        /// precision when its point is 5; the lanes of even points are
        /// served uncertified.
        #[derive(Default)]
        struct Splitting {
            rescues: Vec<RescueCall>,
            /// The exact inputs of every lane, per carrier in call order.
            inputs: Vec<(RescueCarrier, Vec<Rational>)>,
        }

        impl V2Backend<f64> for Splitting {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                _poles: Poles,
                _check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                let refused = || {
                    groups
                        .iter()
                        .map(|g| g.keys.iter().map(|_| Err("Unstable".into())).collect())
                        .collect()
                };
                Ok((refused(), Some(refused())))
            }

            fn rescue_carriers(&self, _zero: &f64) -> Vec<RescueCarrier> {
                vec![RescueCarrier::DoubleDouble, RescueCarrier::Arbitrary(77)]
            }

            fn rescue(
                &mut self,
                carrier: RescueCarrier,
                groups: &[ExactLanes],
                part: RescuePart,
                _poles: Poles,
                check: Option<ReductionCheck>,
                zero: &f64,
            ) -> RusticolResult<RescueOutput<f64>> {
                assert!(check.is_some());
                let dd = carrier == RescueCarrier::DoubleDouble;
                self.rescues.push((
                    carrier,
                    part,
                    groups
                        .iter()
                        .map(|g| (g.family, g.points.clone()))
                        .collect(),
                ));
                let mut uncertified = Vec::new();
                let (mut direct, mut retest) = (Vec::new(), Vec::new());
                for (g, group) in groups.iter().enumerate() {
                    let (mut values, mut tests) = (Vec::new(), Vec::new());
                    for (row, &point) in group.points.iter().enumerate() {
                        let mut exact = group.coefficients[row].to_vec();
                        exact.extend(group.shifts[8 * row..8 * row + 8].iter().cloned());
                        exact.push(group.scales[row].clone());
                        self.inputs.push((carrier, exact));
                        let refused = if dd { point % 2 == 1 } else { point == 5 };
                        let value = |factor: f64| -> LaneOutcome<f64> {
                            let [re, im] = &group.coefficients[row];
                            let z: Complex<f64> = Complex::new(cast(zero, re), cast(zero, im));
                            let nil = Complex::new(0.0, 0.0);
                            Ok(vec![Complex::new(z.re * factor, z.im), nil, nil])
                        };
                        let status = || Err(format!("{} refused", carrier.name()));
                        values.push(match refused && point != 3 {
                            true => status(),
                            false => value(1.0),
                        });
                        tests.push(if refused { status() } else { value(1.25) });
                        if point % 2 == 0 {
                            uncertified.push((g, row, "zero within its bound"));
                        }
                    }
                    direct.push(values);
                    retest.push(tests);
                }
                let tracked = (!dd).then(|| {
                    let lane = |&p: &usize| vec![1e-30 * (p + 1) as f64, 0.0, 0.0];
                    groups
                        .iter()
                        .map(|g| g.points.iter().map(lane).collect())
                        .collect()
                });
                Ok(RescueOutput {
                    outcomes: (direct, Some(retest)),
                    tracked,
                    uncertified,
                })
            }
        }

        /// A rescue whose lanes exceed the budget is reduced in parts: every
        /// result, status, record and count is the single call's, the backend
        /// receives every lane once, with the same inputs in the same order,
        /// and each carrier's pass has one first and one last part.
        #[test]
        fn a_rescue_in_parts_gives_the_single_calls_results() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let points = 6usize;
            let momentum = |e: usize| -> Vec<Rational> {
                let e = e as i64 + 1;
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: (0..points).map(momentum).collect(),
                scales: (0..points).map(|p| Rational::from(p as i64 + 1)).collect(),
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); points],
                born: (0..points)
                    .map(|p| vec![Complex::new(p as f64 + 0.5, 1.0)])
                    .collect(),
            };
            let run = |rescue_budget: usize| {
                let mut backend = Splitting::default();
                let options = V2Options {
                    check: Some(ReductionCheck::RESCALED),
                    rescue: RescueInputs::Exact,
                    rescue_budget,
                    ..V2Options::default()
                };
                let (results, report) = executor
                    .evaluate(&batch, &0.0, &mut backend, options)
                    .unwrap();
                let points: Vec<String> = results
                    .iter()
                    .map(|r| {
                        format!(
                            "{:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                            r.families,
                            r.check,
                            r.bare,
                            r.budget,
                            r.failures,
                            r.rescued,
                            r.uncertified
                        )
                    })
                    .collect();
                (backend, points, report.counts)
            };
            let (whole, results, counts) = run(V2Options::default().rescue_budget);
            // One call per carrier over every remaining lane.
            let (dd, arb) = (RescueCarrier::DoubleDouble, RescueCarrier::Arbitrary(77));
            let all: Vec<usize> = (0..points).collect();
            let odd = vec![1, 3, 5];
            let single = |points: &[usize]| vec![(0, points.to_vec()), (1, points.to_vec())];
            assert_eq!(
                whole.rescues,
                [
                    (dd, RescuePart::WHOLE, single(&all)),
                    (arb, RescuePart::WHOLE, single(&odd)),
                ]
            );
            assert!(results[5].contains("re-test") && results[5].contains("arbitrary"));
            assert!(results[0].contains("zero within its bound"));
            assert_eq!(counts[LANES_RESCUED_DD], 6);
            assert_eq!(counts[LANES_RESCUED_ARB], 4);
            assert_eq!(counts[LANES_UNRESCUED], 2);
            let lane = |carrier| rescue_lane_bytes(1, 2, carrier);
            for budget in [0, 1, lane(dd), 4 * lane(dd), 5 * lane(dd), 2 * lane(arb)] {
                let (split, again, recounts) = run(budget);
                assert_eq!(again, results, "budget {budget}");
                assert_eq!(recounts, counts, "budget {budget}");
                assert_eq!(split.inputs, whole.inputs, "budget {budget}");
                assert!(split.rescues.len() > whole.rescues.len(), "budget {budget}");
                for carrier in [dd, arb] {
                    let parts: Vec<_> = split.rescues.iter().filter(|r| r.0 == carrier).collect();
                    let last = parts.len() - 1;
                    for (k, (_, part, groups)) in parts.iter().enumerate() {
                        assert_eq!((part.first, part.last), (k == 0, k == last));
                        let lanes: usize = groups.iter().map(|g| g.1.len()).sum();
                        assert!(
                            lanes == 1 || lanes * lane(carrier) <= budget,
                            "budget {budget}: a part of {lanes} lanes"
                        );
                    }
                }
            }
        }

        /// The parts are cut between families, or between the points of a
        /// family larger than the budget, and hold the lanes of a single call
        /// in its order.
        #[test]
        fn rescue_parts_never_cut_a_points_lanes() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let pending: Vec<Pending<f64>> = [
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (1, 1),
                (1, 2),
            ]
            .iter()
            .enumerate()
            .map(|(column, &(family, point))| Pending {
                point,
                key: LaneKey {
                    family,
                    order: 0,
                    column,
                },
                direct: None,
                check: None,
                coefficients: vec![Complex::new(1.0, 0.0)],
                measures: Vec::new(),
            })
            .collect();
            let lanes: Vec<&Pending<f64>> = pending.iter().collect();
            let by_family: BTreeMap<usize, Vec<usize>> =
                BTreeMap::from([(0, vec![0, 1, 2, 3]), (1, vec![4, 5, 6, 7])]);
            let carrier = RescueCarrier::DoubleDouble;
            let cut = |budget| rescue_parts(&plan, by_family.clone(), &lanes, carrier, budget);
            let lane = rescue_lane_bytes(1, 2, carrier);
            let whole = vec![vec![(0, vec![0, 1, 2, 3]), (1, vec![4, 5, 6, 7])]];
            assert_eq!(cut(8 * lane), whole);
            assert_eq!(cut(usize::MAX), whole);
            // Families stay whole where each fits.
            let families = [vec![(0, vec![0, 1, 2, 3])], vec![(1, vec![4, 5, 6, 7])]];
            assert_eq!(cut(8 * lane - 1), families);
            assert_eq!(cut(4 * lane), families);
            // A family larger than the budget is cut between its points, a
            // point's lanes beyond it are a part of their own.
            assert_eq!(
                cut(3 * lane),
                [
                    vec![(0, vec![0, 1, 2])],
                    vec![(0, vec![3])],
                    vec![(1, vec![4, 5, 6])],
                    vec![(1, vec![7])],
                ]
            );
            let runs = [
                vec![(0, vec![0, 1, 2])],
                vec![(0, vec![3])],
                vec![(1, vec![4])],
                vec![(1, vec![5, 6])],
                vec![(1, vec![7])],
            ];
            assert_eq!(cut(2 * lane), runs);
            assert_eq!(cut(0), runs);
            assert!(rescue_parts(&plan, BTreeMap::new(), &lanes, carrier, 0).is_empty());
        }

        /// Review m8: the rescue reduces at the point improved in the rescue
        /// carrier (`RescueInputs::Improved`), not at the given one
        /// (`Exact`): for a 1 -> 1 point whose outgoing leg is off its shell,
        /// the improved point conserves momentum exactly, so the lanes'
        /// shifts differ.
        #[test]
        fn the_rescue_reduces_at_the_improved_point() {
            // A 2 -> 2 variant of the test plan whose second propagator
            // carries the last leg (all momenta incoming, as the batch).
            let text = std::str::from_utf8(PLAN)
                .unwrap()
                .replace(r#""legs":2"#, r#""legs":4"#)
                .replace(
                    r#""helicities":[[0],[0]]"#,
                    r#""helicities":[[0],[0],[0],[0]]"#,
                )
                .replace("FAMILY", &FAMILY.replace("[[1,0],[2,0]]", "[[1,0],[14,0]]"));
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            // p1 + p2 -> p3 + p4 massless, the last leg's z off by 1e-9 (off
            // its shell, momentum not conserved).
            let q = |n: i64| Rational::from(n);
            let point = vec![
                q(1),
                q(0),
                q(0),
                q(1),
                q(1),
                q(0),
                q(0),
                q(-1),
                q(-1),
                q(-1),
                q(0),
                q(0),
                q(-1),
                q(1),
                q(0),
                Rational::from((1, 1_000_000_000)),
            ];
            let batch = V2Batch {
                momenta: vec![point],
                scales: vec![Rational::from(1)],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new()],
                born: vec![vec![Complex::new(1.0, 1.0)]],
            };
            let shifts = |rescue: RescueInputs| {
                let mut backend = Rescuing::default();
                let options = V2Options {
                    chunk_families: 1,
                    rescue,
                    ..V2Options::default()
                };
                let (results, _) = executor
                    .evaluate(&batch, &0.0, &mut backend, options)
                    .unwrap();
                assert!(results[0].failures.is_empty(), "{:?}", results[0].failures);
                backend.shifts
            };
            let exact = shifts(RescueInputs::Exact);
            let improved = shifts(RescueInputs::improved(2));
            assert!(!exact.is_empty() && exact.len() == improved.len());
            assert_ne!(exact, improved, "the improved point's shifts");
        }

        /// The refinement's backend: names `carrier` (none: reads no
        /// refinement), records every group and refinement it receives, and
        /// otherwise behaves as [`Rescuing`] (point 0 refused in binary64
        /// when `refuse`).
        #[derive(Default)]
        struct Refining {
            carrier: Option<RescueCarrier>,
            refuse: bool,
            refined: Vec<(
                Vec<Complex<f64>>,
                Vec<Complex<f64>>,
                LaneRefinement<f64>,
                usize,
            )>,
            plain_calls: usize,
            local: Vec<LocalRescue>,
            inner: Rescuing,
        }

        impl V2Backend<f64> for Refining {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                poles: Poles,
                check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                self.plain_calls += 1;
                if self.refuse {
                    return self.inner.reduce(groups, poles, check);
                }
                let direct = groups
                    .iter()
                    .map(|g| {
                        g.coefficients
                            .iter()
                            .map(|c| -> LaneOutcome<f64> {
                                let zero = Complex::new(0.0, 0.0);
                                Ok(vec![*c, zero, zero])
                            })
                            .collect()
                    })
                    .collect();
                Ok((direct, None))
            }

            fn refinement_carrier(&self, _zero: &f64) -> Option<RescueCarrier> {
                self.carrier
            }

            fn reduce_refined(
                &mut self,
                groups: &[FamilyLanes<f64>],
                source: &dyn RefinementSource<f64>,
                poles: Poles,
                check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                // Asks for every lane (one at a time, as NinjaRS does), and
                // reports the first lane of every group rescued.
                for (g, group) in groups.iter().enumerate() {
                    for row in 0..group.keys.len() {
                        let n = group.propagators;
                        let lane = source.lane(g, row)?;
                        assert_eq!(source.carrier(), lane.carrier);
                        self.refined.push((
                            group.shifts[row * 4 * n..(row + 1) * 4 * n].to_vec(),
                            group.s_matrix[row * n * n..(row + 1) * n * n].to_vec(),
                            lane,
                            1,
                        ));
                    }
                    self.local.push(LocalRescue {
                        group: g,
                        lane: 0,
                        carrier: source.carrier(),
                        estimate: 1e-12,
                    });
                }
                let out = self.reduce(groups, poles, check);
                self.plain_calls -= 1;
                out
            }

            fn take_local_rescues(&mut self) -> Vec<LocalRescue> {
                std::mem::take(&mut self.local)
            }

            fn rescue_carriers(&self, zero: &f64) -> Vec<RescueCarrier> {
                self.inner.rescue_carriers(zero)
            }

            fn rescue(
                &mut self,
                carrier: RescueCarrier,
                groups: &[ExactLanes],
                part: RescuePart,
                poles: Poles,
                check: Option<ReductionCheck>,
                zero: &f64,
            ) -> RusticolResult<RescueOutput<f64>> {
                self.inner.rescue(carrier, groups, part, poles, check, zero)
            }
        }

        /// The refinement (`V2Options::refinement`, NinjaRS's `FastRefinement`)
        /// of a 2 -> 2 massless point whose last leg is off its shell by
        /// 1e-18 relative: its lanes' binary64 inputs (`hi`) disagree there
        /// (the invariant of the last leg is its mass, 0, against
        /// `(V_1 - V_2)^2 = p_4^2`), `hi + lo` agree to the rescue carrier's
        /// rounding (double-double and MPFR at 77 digits); the values are
        /// unchanged; a backend that names no carrier gets the plain call
        /// and nothing is computed; the lane rescue reduces at the same
        /// improved point.
        #[test]
        fn the_refinement_carries_the_improved_point_in_the_rescue_carrier() {
            let text = std::str::from_utf8(PLAN)
                .unwrap()
                .replace(r#""legs":2"#, r#""legs":4"#)
                .replace(
                    r#""helicities":[[0],[0]]"#,
                    r#""helicities":[[0],[0],[0],[0]]"#,
                )
                .replace("FAMILY", &FAMILY.replace("[[1,0],[2,0]]", "[[7,0],[8,0]]"));
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            // All incoming: p1 + p2 + p3 + p4 = 0 up to p4's z, 1e-9 (its
            // shell then off by 1e-18), the binary64 values exact.
            let x = |v: f64| Rational::try_from(v).unwrap();
            let point: Vec<Rational> = [
                3.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0, -3.0, -3.0, -1.8, -2.4, 0.0, -3.0, 1.8, 2.4,
                1e-9,
            ]
            .map(x)
            .to_vec();
            let batch = V2Batch {
                momenta: vec![point.clone(), point],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: vec![Some(Rational::from(0)); 4],
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 1.0)]; 2],
            };
            let run = |backend: &mut Refining, refinement: RescueInputs| {
                let options = V2Options {
                    chunk_families: 1,
                    rescue: RescueInputs::improved(2),
                    refinement,
                    ..V2Options::default()
                };
                executor.evaluate(&batch, &0.0, backend, options).unwrap()
            };
            let plain = run(&mut Refining::default(), RescueInputs::Off).0;
            // One low word in the evaluation's carrier carries at most about
            // twice its precision (`hi + lo`, lo rounded to 2^-53 |lo|): a
            // higher rescue carrier (MPFR) receives double-double-level
            // kinematics, not its own.
            for (carrier, bits, bound) in [
                (RescueCarrier::DoubleDouble, 256, 1e-29),
                (RescueCarrier::Arbitrary(77), 512, 1e-29),
            ] {
                let mut backend = Refining {
                    carrier: Some(carrier),
                    ..Refining::default()
                };
                let (results, report) = run(&mut backend, RescueInputs::improved(2));
                assert_eq!(backend.plain_calls, 0);
                assert!(!backend.refined.is_empty());
                assert_eq!(
                    report.counts[LANES_REFINED],
                    report.counts["reduction lanes"]
                );
                for (a, b) in results.iter().zip(&plain) {
                    assert_eq!(a.families, b.families, "values unchanged");
                }
                // The backend's own rescues reach their points.
                let local: usize = results.iter().map(|r| r.local_rescued.len()).sum();
                assert_eq!(local as u64, report.counts[LANES_LOCALLY_RESCUED]);
                assert!(local > 0);
                assert!(
                    results
                        .iter()
                        .flat_map(|r| &r.local_rescued)
                        .all(|(_, c, e)| *c == carrier && *e == 1e-12)
                );
                assert!(plain.iter().all(|r| r.local_rescued.is_empty()));
                for (shifts, s_matrix, refinement, lanes) in &backend.refined {
                    assert_eq!(refinement.carrier, carrier);
                    assert!(refinement.masses.is_none(), "massless: exact masses");
                    let group = FamilyLanes {
                        family: 0,
                        propagators: 2,
                        rank: 0,
                        points: vec![0; *lanes],
                        keys: Vec::new(),
                        shifts: shifts.clone(),
                        masses: Vec::new(),
                        scales: Vec::new(),
                        s_matrix: s_matrix.clone(),
                        coefficients: Vec::new(),
                        partners: Vec::new(),
                        kinematics: Vec::new(),
                    };
                    let zero = LaneRefinement {
                        carrier,
                        shifts: vec![Complex::new(0.0, 0.0); shifts.len()],
                        s_matrix: vec![Complex::new(0.0, 0.0); s_matrix.len()],
                        masses: None,
                    };
                    for row in 0..*lanes {
                        let (given, scale) = refinement_residuals(&group, &zero, row, bits);
                        let (refined, _) = refinement_residuals(&group, refinement, row, bits);
                        assert!(scale > 1.0);
                        assert!(given > 1e-20, "the binary64 inputs disagree: {given:e}");
                        assert!(
                            refined < bound,
                            "{carrier:?}: {refined:e} (given {given:e})"
                        );
                        // An exactly zero invariant keeps a zero low part.
                        for (hi, lo) in s_matrix.iter().zip(&refinement.s_matrix) {
                            if hi.re == 0.0 {
                                assert_eq!(lo.re, 0.0);
                            }
                        }
                    }
                }
            }
            // A backend that reads none: the plain call, nothing computed.
            let mut backend = Refining::default();
            let (_, report) = run(&mut backend, RescueInputs::improved(2));
            assert!(backend.plain_calls > 0 && backend.refined.is_empty());
            assert!(!report.counts.contains_key(LANES_REFINED));
            // The lane rescue (point 0 refused) reduces at the improved point
            // the refinement carries: its exact shifts are hi + lo.
            let mut backend = Refining {
                carrier: Some(RescueCarrier::DoubleDouble),
                refuse: true,
                ..Refining::default()
            };
            let (results, _) = run(&mut backend, RescueInputs::improved(2));
            assert!(results[0].failures.is_empty() && !results[0].rescued.is_empty());
            let rescued = &backend.inner.shifts[0];
            let (shifts, _, refinement, _) = &backend.refined[0];
            for (k, exact) in rescued.iter().enumerate() {
                let refined = &x(shifts[k].re) + &x(refinement.shifts[k].re);
                let gap = cast(&0f64, &(exact - &refined)).abs();
                // `lo` carries the move to 2^-53 |lo| (here up to 1e-9: a
                // binary64 point moves by ~1e-13 of its energy).
                let bound = 2f64.powi(-52) * refinement.shifts[k].re.abs() + 1e-30;
                assert!(gap <= bound, "shift {k}: {gap:e} > {bound:e}");
            }
        }

        /// Review m8: a refused term-scale moment is rescued with the lanes
        /// (recorded apart, `PointResult::rescued_moments`, review m3), and
        /// refused at every carrier it fails its point (never dropped).
        #[test]
        fn a_refused_term_scale_moment_is_rescued_or_fails_its_point() {
            // The amplitude-mode variant of the test plan (the term scale is a
            // diagnostic of amplitude-mode plans).
            let text = std::str::from_utf8(PLAN)
                .unwrap()
                .replace(r#""schema":4"#, r#""schema":5"#)
                .replace(r#""columns":1,"#, r#""columns":1,"column_rows":[[0]],"#)
                .replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 1.0)], vec![Complex::new(3.0, 0.0)]],
            };
            let run = |backend: &mut Rescuing| {
                let options = V2Options {
                    chunk_families: 1,
                    term_scale: true,
                    rescue: RescueInputs::Exact,
                    ..V2Options::default()
                };
                executor.evaluate(&batch, &0.0, backend, options).unwrap()
            };
            let mut backend = Rescuing {
                refuse_dd: true,
                ..Rescuing::default()
            };
            let (results, _) = run(&mut backend);
            assert!(results[0].failures.is_empty(), "{:?}", results[0].failures);
            assert_eq!(results[0].rescued.len(), 2, "the two lanes");
            assert!(!results[0].rescued_moments.is_empty(), "the moments, apart");
            assert!(
                results[0]
                    .rescued_moments
                    .iter()
                    .all(|m| m.2 == RescueCarrier::Arbitrary(77))
            );
            assert!(results[1].rescued_moments.is_empty());
            let mut backend = Rescuing {
                refuse_all: true,
                ..Rescuing::default()
            };
            let (results, _) = run(&mut backend);
            assert!(
                results[0]
                    .failures
                    .iter()
                    .any(|f| f.starts_with("term scale of family")),
                "{:?}",
                results[0].failures
            );
        }

        /// A lane rescued in arbitrary precision whose tracked uncertainty
        /// exceeds the evaluation carrier's unit roundoff of the point's
        /// summed lane sizes is refused (the point fails with the rule's
        /// reason); within it the lane is served.
        #[test]
        fn a_lane_rescued_in_arbitrary_precision_keeps_its_tracked_precision() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 1.0)], vec![Complex::new(3.0, 0.0)]],
            };
            let options = V2Options {
                chunk_families: 1,
                ..V2Options::default()
            };
            // The point's two rescued lanes have size |2 - 2i|_1 = 4 each: the
            // bound is 8 x 2^-53, i.e. 8 in the units of the rescue's tracked
            // uncertainties (2^-53, `RescueOutput::tracked`).
            let bound = 8.0;
            for (u, refused) in [(bound / 4.0, false), (bound, true)] {
                let mut backend = Rescuing {
                    refuse_dd: true,
                    tracked: Some(u),
                    ..Rescuing::default()
                };
                let (results, report) = executor
                    .evaluate(&batch, &0.0, &mut backend, options)
                    .unwrap();
                assert_eq!(!results[0].failures.is_empty(), refused, "{u}");
                assert!(results[1].failures.is_empty());
                if refused {
                    let reason = &results[0].failures[0];
                    assert!(reason.starts_with(TRACKED_PRECISION), "{reason}");
                    assert!(reason.contains("53 required"), "{reason}");
                    assert_eq!(report.counts[LANES_TRACKED_REFUSED], 2);
                } else {
                    assert_eq!(results[0].rescued.len(), 2);
                }
            }
        }

        /// The lane rescue: a refused lane waits (its point stays in the
        /// later bucket chunks), is reduced again in the backend's carriers
        /// in turn, all of one carrier's lanes in one call, and takes the
        /// rescued value; the other points are untouched; without the rescue
        /// (or refused at every carrier) the point fails as before.
        #[test]
        fn a_refused_lane_is_rescued_in_a_higher_carrier() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let batch = V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 1.0)], vec![Complex::new(3.0, 0.0)]],
            };
            let run = |backend: &mut Rescuing, rescue: RescueInputs| {
                let options = V2Options {
                    chunk_families: 1,
                    rescue,
                    ..V2Options::default()
                };
                executor.evaluate(&batch, &0.0, backend, options).unwrap()
            };
            let mut backend = Rescuing {
                refuse_dd: true,
                ..Rescuing::default()
            };
            let (results, report) = run(&mut backend, RescueInputs::Exact);
            // Point 0 is held, not compacted out of the second bucket chunk.
            assert_eq!(backend.calls, [vec![0, 1], vec![0, 1]]);
            // One call per carrier, both families' lanes in it.
            let carriers: Vec<RescueCarrier> = backend.rescues.iter().map(|r| r.0).collect();
            assert_eq!(
                carriers,
                [RescueCarrier::DoubleDouble, RescueCarrier::Arbitrary(77)]
            );
            for (_, groups) in &backend.rescues {
                assert_eq!(groups.len(), 2);
                for (_, points, coefficients) in groups {
                    assert_eq!(points, &[0]);
                    // 2 conj(A0) of the Born 1 + i, lifted exactly.
                    assert_eq!(coefficients, &[[Rational::from(2), Rational::from(-2)]]);
                }
            }
            assert!(results[0].failures.is_empty(), "{:?}", results[0].failures);
            assert_eq!(results[0].families.len(), 2);
            for (_, value) in &results[0].families {
                assert_eq!(value[0], Complex::new(2.0, -2.0));
            }
            let rescued: Vec<RescueCarrier> = results[0].rescued.iter().map(|r| r.1).collect();
            assert_eq!(rescued, [RescueCarrier::Arbitrary(77); 2]);
            assert!(results[1].rescued.is_empty() && results[1].failures.is_empty());
            for (_, value) in &results[1].families {
                assert_eq!(value[0], Complex::new(6.0, 0.0));
            }
            assert_eq!(report.counts[LANES_RESCUED_ARB], 2);
            assert_eq!(report.counts[LANES_RESCUED_DD], 0);
            assert_eq!(report.counts[LANES_UNRESCUED], 0);

            // Refused at every carrier: the point fails with its statuses.
            let mut backend = Rescuing {
                refuse_all: true,
                ..Rescuing::default()
            };
            let (results, report) = run(&mut backend, RescueInputs::improved(1));
            assert_eq!(results[0].failures.len(), 2);
            assert!(results[0].failures[0].ends_with(
                ": Unstable (lane rescue: double-double: double-double refused; \
                 arbitrary (77 working digits): arbitrary refused)"
            ));
            assert!(results[0].bare.is_empty() && results[0].rescued.is_empty());
            assert_eq!(report.counts[LANES_UNRESCUED], 2);

            // Off: today's behaviour, the point compacted out.
            let mut backend = Rescuing::default();
            let (results, _) = run(&mut backend, RescueInputs::Off);
            assert_eq!(backend.calls, [vec![0, 1], vec![1]]);
            assert!(backend.rescues.is_empty());
            assert_eq!(results[0].failures.len(), 1);
            assert!(
                results[0].failures[0]
                    .ends_with("lane LaneKey { family: 0, order: 0, column: 0 }: Unstable")
            );
        }

        const BITS: u32 = 256;
        const RULE: TrackedPrecision = TrackedPrecision {
            working: BITS,
            required: 64,
        };

        /// `x` at `bits` bits, as the real part of a lane coefficient.
        fn lane(x: f64, bits: u32) -> Complex<Float> {
            Complex::new(Float::with_val(bits, x), Float::with_val(BITS, 0))
        }

        fn sums(lanes: &[Vec<Complex<Float>>]) -> TrackedSums<Float> {
            let mut sums = TrackedSums::default();
            for lane in lanes {
                sums.add(lane, BITS);
            }
            sums
        }

        /// `u(x + iy) = |x| 2^-p_x + |y| 2^-p_y`, an exactly zero part
        /// contributing nothing.
        #[test]
        fn tracked_uncertainty_is_the_parts_magnitudes_at_their_precision() {
            let z = Complex::new(Float::with_val(8, -0.75), Float::with_val(4, 2.0));
            let u = tracked_uncertainty(&z);
            assert_eq!(u.to_f64(), 0.75 / 256.0 + 2.0 / 16.0);
            assert!(tracked_uncertainty(&lane(0.0, BITS)).is_fully_zero());
        }

        /// Full-precision lanes pass; a lane that kept 4 of its 256 bits
        /// fails the point, at a size comparable to the others; the
        /// threshold is the rule's: 66 tracked bits pass, 62 fail.
        #[test]
        fn a_point_fails_when_its_lanes_keep_fewer_tracked_bits_than_required() {
            let zero = lane(0.0, BITS);
            let regular = vec![lane(1.5, BITS), lane(-0.25, BITS), zero.clone()];
            assert_eq!(
                sums(&[regular.clone(), regular.clone()]).refusal(RULE),
                None
            );
            let ruined = vec![lane(3.0, 4), zero.clone(), zero.clone()];
            let refusal = sums(&[regular.clone(), ruined]).refusal(RULE).unwrap();
            assert!(refusal.starts_with("NinjaRS tracked precision: the point's lanes keep "));
            assert!(
                refusal.contains("64 required at 256 working bits; ")
                    && refusal.ends_with("or with reduction_unchecked=True"),
                "{refusal}"
            );
            for (bits, refused) in [(66, false), (62, true)] {
                let lanes = [
                    regular.clone(),
                    vec![lane(1.0, bits), zero.clone(), zero.clone()],
                ];
                assert_eq!(sums(&lanes).refusal(RULE).is_some(), refused, "{bits}");
            }
            // A lost imaginary part counts as well.
            let imaginary = Complex::new(Float::with_val(BITS, 1.0), Float::with_val(30, 0.5));
            let lanes = [regular, vec![imaginary, zero.clone(), zero]];
            assert!(sums(&lanes).refusal(RULE).is_some());
        }

        /// The sums weigh each lane by its size: an identically vanishing
        /// family (rounding noise of 4 tracked bits, about 1e-59 at a
        /// regular point, as `g g > h h`'s) beside regular lanes passes, and
        /// so do identically vanishing poles (every lane's pole
        /// coefficients noise: the largest coefficient decides). A point of
        /// noise alone fails (no lane establishes a size).
        #[test]
        fn vanishing_families_and_poles_weigh_by_their_size() {
            let zero = lane(0.0, BITS);
            let noise = |x: f64| lane(x * 1e-59, 4);
            let regular = vec![lane(2.0e-3, BITS), noise(1.0), noise(-3.0)];
            let vanishing = vec![noise(5.0), noise(2.0), zero.clone()];
            let lanes = [regular.clone(), vanishing.clone(), regular];
            assert_eq!(sums(&lanes).refusal(RULE), None);
            assert!(sums(&lanes).kept_bits().unwrap() > 180.0);
            assert!(sums(&[vanishing]).refusal(RULE).is_some());
            // Nothing to test: no lane, or exact zeros.
            assert_eq!(sums(&[]).kept_bits(), None);
            assert_eq!(
                sums(&[vec![zero.clone(), zero.clone(), zero]]).kept_bits(),
                None
            );
        }

        /// Returns every lane's numerator coefficient (finite part; zero
        /// poles) in arbitrary precision, stating the tracked-precision test
        /// `rule`; point 0's lanes of family 1 are `ruined` (their
        /// coefficient at that many bits) or, with `noise`, rounding noise.
        struct Tracked {
            rule: Option<TrackedPrecision>,
            ruined: Option<u32>,
            noise: bool,
        }

        impl V2Backend<Float> for Tracked {
            fn begin(&mut self) {}

            fn tracked_precision(&self) -> Option<TrackedPrecision> {
                self.rule
            }

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<Float>],
                _poles: Poles,
                _check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<Float>> {
                let direct = groups
                    .iter()
                    .map(|group| {
                        group
                            .points
                            .iter()
                            .zip(group.coefficients.iter())
                            .map(|(&point, c)| -> LaneOutcome<Float> {
                                let zero = lane(0.0, BITS);
                                let mut value = c.clone();
                                if point == 0 && group.family == 1 {
                                    if let Some(bits) = self.ruined {
                                        value.re.set_precision(bits);
                                        value.im.set_precision(bits);
                                    }
                                    if self.noise {
                                        value = lane(1e-59, 4);
                                    }
                                }
                                Ok(vec![value, zero.clone(), zero])
                            })
                            .collect()
                    })
                    .collect();
                Ok((direct, None))
            }
        }

        /// The executor sums a point's lanes over its bucket chunks (one per
        /// family) and fails a point that keeps too few tracked bits typed,
        /// with the rule's reason; every other point keeps its values
        /// bitwise, and a backend stating no test refuses nothing.
        #[test]
        fn the_executor_fails_a_point_whose_lanes_lost_their_tracked_precision() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let value = |x: f64| lane(x, BITS);
            let batch = V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![value(2.0)],
                block_rows: vec![Vec::new(); 2],
                born: vec![
                    vec![Complex::new(value(1.0).re, value(1.0).re)],
                    vec![value(3.0)],
                ],
            };
            let options = V2Options {
                chunk_families: 1,
                ..V2Options::default()
            };
            let zero = Float::with_val(BITS, 0);
            let run = |rule: Option<TrackedPrecision>, ruined: Option<u32>, noise: bool| {
                let mut backend = Tracked {
                    rule,
                    ruined,
                    noise,
                };
                executor
                    .evaluate(&batch, &zero, &mut backend, options)
                    .unwrap()
                    .0
            };
            for (ruined, noise, refused) in [
                (None, false, false),
                (Some(4), false, true),
                (Some(62), false, true),
                (Some(66), false, false),
                (None, true, false),
            ] {
                let plain = run(None, ruined, noise);
                assert!(plain.iter().all(|r| r.failures.is_empty()));
                let results = run(Some(RULE), ruined, noise);
                assert_eq!(
                    !results[0].failures.is_empty(),
                    refused,
                    "{ruined:?} {noise}"
                );
                if refused {
                    let reason = &results[0].failures[0];
                    assert!(reason.starts_with(TRACKED_PRECISION), "{reason}");
                    assert!(results[0].bare.is_empty());
                } else {
                    assert_eq!(results[0].bare, plain[0].bare);
                }
                assert!(results[1].failures.is_empty());
                assert_eq!(results[1].bare, plain[1].bare);
                assert_eq!(
                    format!("{:?}", results[1].families),
                    format!("{:?}", plain[1].families)
                );
            }
        }

        /// A dressed-row (amplitude-mode) plan of two bubble families over a
        /// leg of two helicity rows and three basis elements (as `loop_v2::
        /// plan`'s tests): family `f` closes one seed key of class weights
        /// `weights[f]` into accumulator 0, so a family whose key weights
        /// two columns in one exact ratio has dependent columns (lit-fold
        /// F1d).
        fn dressed(weights: [[i64; 3]; 2]) -> LoopProgramV4 {
            use serde_json::json;
            let term = |row: usize, kernel: usize| {
                json!({"slots": [], "dimensions": [], "vertex": -1, "split": [],
                       "rows": [[row, []]],
                       "bindings": [{"kernel": kernel, "inputs": [], "entries": [0]}]})
            };
            let family = |key: usize| {
                json!({"sequence": [[1, 0], [2, 0]], "rank": 0, "orders": [0],
                       "leaves": [{"seed": key, "weight": "3"}],
                       "steps": [
                           {"seeded": true, "trace": -1, "out": 2, "d_alpha": 1, "d_out": 1,
                            "degree": 0, "rank_in": 0,
                            "edges": [{"leaf": 0, "child": -1, "factor": 0}]},
                           {"seeded": false, "trace": 0, "out": 0, "d_alpha": 1, "d_out": 1,
                            "degree": 0, "rank_in": 0,
                            "edges": [{"leaf": -1, "child": 0, "factor": 1}]}]})
            };
            let classes: Vec<_> = weights
                .iter()
                .map(|w| json!({"columns": w.map(|x| json!([[0, x.to_string(), "0"]]))}))
                .collect();
            let plan = json!({
                "schema": 5, "legs": 2, "rows": 2, "helicities": [[0, 1], [0]], "columns": 6,
                "average": 1, "born_components": 1, "constants": 2, "masses": 1,
                "block_rows": [],
                "kernels": [{"inputs": [], "outputs": [[[0, []]]]},
                            {"inputs": [], "outputs": [[[1, []]]]}],
                "contents": [
                    {"d_in": 1, "d_out": 1, "degree": 0, "rows": 2, "mask": 1,
                     "row_helicities": [[0], [1]], "fused": [[0, 0, 0, 0, 0, 0]],
                     "terms": [term(0, 0), term(1, 1)]},
                    {"d_in": 1, "d_out": 1, "degree": 0, "rows": 1, "mask": 2,
                     "row_helicities": [[0]], "fused": [[0, 0, 0, 0, 0, 0]],
                     "terms": [term(0, 1)]}],
                "factors": [[0, 0], [1, 1]],
                "seed_classes": classes,
                "seeds": [{"classes": [[0, "1", "0"]]}, {"classes": [[1, "1", "0"]]}],
                "families": [family(0), family(1)],
                "forward": null, "merged": null,
                "column_rows": [[0], [0], [0], [1], [1], [1]],
                "column_weights": [0, 1, 2, 0, 1, 2], "dressed": true,
            });
            LoopProgramV4::load(&serde_json::to_vec(&plan).unwrap()).unwrap()
        }

        /// Returns `small` (at `bits` bits) for every reduced lane of family
        /// 0 and `large` (at full precision) for family 1's, stating the
        /// tracked-precision test.
        struct Sized {
            small: f64,
            bits: u32,
            large: f64,
            reduced: Vec<(usize, usize)>,
        }

        impl V2Backend<Float> for Sized {
            fn begin(&mut self) {}

            fn tracked_precision(&self) -> Option<TrackedPrecision> {
                Some(RULE)
            }

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<Float>],
                _poles: Poles,
                _check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<Float>> {
                let direct = groups
                    .iter()
                    .map(|group| {
                        group
                            .keys
                            .iter()
                            .map(|key| -> LaneOutcome<Float> {
                                self.reduced.push((group.family, key.column));
                                let zero = lane(0.0, BITS);
                                let value = if group.family == 0 {
                                    lane(self.small, self.bits)
                                } else {
                                    lane(self.large, BITS)
                                };
                                Ok(vec![value, zero.clone(), zero])
                            })
                            .collect()
                    })
                    .collect();
                Ok((direct, None))
            }
        }

        /// lit-fold F1d: the dependent columns formed from a representative
        /// (`c` times its value, here `c = 1000`) count in the point's sums
        /// at their own size. Family 0's representatives are small and keep
        /// 60 tracked bits, family 1's lanes are large and exact: by the
        /// representatives' size alone the point keeps about 70 bits (above
        /// the 64 required), with their dependents about 61 (refused).
        /// Without the dependent the same representatives pass.
        #[test]
        fn dependent_columns_count_in_the_tracked_sums() {
            let point = |plan: LoopProgramV4| {
                let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
                let momentum: Vec<Rational> =
                    [1, 0, 0, 1, 1, 0, 0, -1].map(Rational::from).to_vec();
                let one = lane(1.0, BITS);
                let batch = V2Batch {
                    momenta: vec![momentum],
                    scales: vec![Rational::from(1)],
                    masses: vec![Rational::from(0)],
                    masses_imaginary: Vec::new(),
                    leg_masses: Vec::new(),
                    constants: vec![one.clone(), one.clone()],
                    block_rows: vec![Vec::new()],
                    born: vec![vec![one.clone(), one]],
                };
                let mut backend = Sized {
                    small: 1e-3,
                    bits: 60,
                    large: 1.0,
                    reduced: Vec::new(),
                };
                let zero = Float::with_val(BITS, 0);
                let (results, _) = executor
                    .evaluate(&batch, &zero, &mut backend, V2Options::default())
                    .unwrap();
                (results.into_iter().next().unwrap(), backend.reduced)
            };
            // Family 0: column 1 is 1000 times column 0 (and 4 of 3).
            let (folded, reduced) = point(dressed([[1, 1000, 0], [0, 7, 0]]));
            assert!(
                !reduced.contains(&(0, 1)) && reduced.contains(&(0, 0)),
                "{reduced:?}"
            );
            assert_eq!(folded.failures.len(), 1, "{:?}", folded.failures);
            assert!(folded.failures[0].starts_with(TRACKED_PRECISION));
            // Family 0 weighting column 0 alone: the same representatives
            // without a dependent pass.
            let (plain, reduced) = point(dressed([[1, 0, 0], [0, 7, 0]]));
            assert_eq!(reduced, [(0, 0), (0, 3), (1, 1), (1, 4)]);
            assert!(plain.failures.is_empty(), "{:?}", plain.failures);
        }

        /// A dressed-row plan like [`dressed`] of one family whose trace
        /// steps close into one accumulator with one seed key per entry of
        /// `weights` (each its own seeded leaf and trace step).
        fn dressed_keys(weights: &[[i64; 3]]) -> LoopProgramV4 {
            use serde_json::json;
            let term = |row: usize, kernel: usize| {
                json!({"slots": [], "dimensions": [], "vertex": -1, "split": [],
                       "rows": [[row, []]],
                       "bindings": [{"kernel": kernel, "inputs": [], "entries": [0]}]})
            };
            let mut steps = Vec::new();
            let mut leaves = Vec::new();
            for key in 0..weights.len() {
                leaves.push(json!({"seed": key, "weight": "3"}));
                steps.push(json!({"seeded": true, "trace": -1, "out": 2, "d_alpha": 1,
                    "d_out": 1, "degree": 0, "rank_in": 0,
                    "edges": [{"leaf": key, "child": -1, "factor": 0}]}));
                steps.push(json!({"seeded": false, "trace": 0, "out": 0, "d_alpha": 1,
                    "d_out": 1, "degree": 0, "rank_in": 0,
                    "edges": [{"leaf": -1, "child": 2 * key, "factor": 1}]}));
            }
            let classes: Vec<_> = weights
                .iter()
                .map(|w| json!({"columns": w.map(|x| json!([[0, x.to_string(), "0"]]))}))
                .collect();
            let seeds: Vec<_> = (0..weights.len())
                .map(|c| json!({"classes": [[c, "1", "0"]]}))
                .collect();
            let plan = json!({
                "schema": 5, "legs": 2, "rows": 2, "helicities": [[0, 1], [0]], "columns": 6,
                "average": 1, "born_components": 1, "constants": 2, "masses": 1,
                "block_rows": [],
                "kernels": [{"inputs": [], "outputs": [[[0, []]]]},
                            {"inputs": [], "outputs": [[[1, []]]]}],
                "contents": [
                    {"d_in": 1, "d_out": 1, "degree": 0, "rows": 2, "mask": 1,
                     "row_helicities": [[0], [1]], "fused": [[0, 0, 0, 0, 0, 0]],
                     "terms": [term(0, 0), term(1, 1)]},
                    {"d_in": 1, "d_out": 1, "degree": 0, "rows": 1, "mask": 2,
                     "row_helicities": [[0]], "fused": [[0, 0, 0, 0, 0, 0]],
                     "terms": [term(0, 1)]}],
                "factors": [[0, 0], [1, 1]],
                "seed_classes": classes, "seeds": seeds,
                "families": [{"sequence": [[1, 0], [2, 0]], "rank": 0, "orders": [0],
                              "leaves": leaves, "steps": steps}],
                "forward": null, "merged": null,
                "column_rows": [[0], [0], [0], [1], [1], [1]],
                "column_weights": [0, 1, 2, 0, 1, 2], "dressed": true,
            });
            LoopProgramV4::load(&serde_json::to_vec(&plan).unwrap()).unwrap()
        }

        /// Rank r (exact column-space compression): a column whose key
        /// vector is a combination of two others' (`v2 = v0 + 2 v1`, two
        /// keys into one accumulator) is neither closed nor reduced; its
        /// lane is formed from its pivots' (one lane per column in the
        /// results, the pivots' summed in order) and is its numerator's
        /// integral, while the numerators still give every column.
        #[test]
        fn combination_columns_are_formed_from_their_pivots() {
            let plan = Arc::new(dressed_keys(&[[1, 0, 1], [0, 1, 2]]));
            let c = Complex::new;
            let batch = V2Batch {
                momenta: vec![[1, 0, 0, 1, 1, 0, 0, -1].map(Rational::from).to_vec()],
                scales: vec![Rational::from(1)],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![c(1.5, 0.25), c(-0.5, 2.0)],
                block_rows: vec![Vec::new()],
                born: vec![vec![c(1.0, 0.5), c(0.75, -1.0)]],
            };
            let executor = V2Executor::new(plan, DEFAULT_LANES, Some(1)).unwrap();
            let mut backend = Recording::default();
            // Amplitude-mode or not, the raw lanes are the results'.
            let options = V2Options {
                raw_lanes: true,
                ..V2Options::default()
            };
            let (results, _) = executor
                .evaluate(&batch, &0.0, &mut backend, options)
                .unwrap();
            let reduced: Vec<usize> = backend
                .groups
                .iter()
                .flat_map(|group| group.2.iter().map(|key| key.column))
                .collect();
            let numerators = executor.numerators(&batch, &0.0, Schedule::B).unwrap();
            let numerator = &numerators[0][0].3;
            let nonzero = |column: usize| numerator[column][0] != c(0.0, 0.0);
            let pivots: Vec<usize> = [0, 1, 3, 4].into_iter().filter(|&o| nonzero(o)).collect();
            assert!(pivots.len() >= 2, "{numerator:?}");
            assert_eq!(reduced, pivots);
            let result = &results[0];
            assert!(result.failures.is_empty(), "{:?}", result.failures);
            let lanes: BTreeMap<usize, Complex<f64>> = result
                .families
                .iter()
                .map(|(key, value)| (key.column, value[0]))
                .collect();
            assert_eq!(lanes.len(), result.families.len(), "one lane per column");
            for (row, (a, b, formed)) in [(0, 1, 2), (3, 4, 5)].into_iter().enumerate() {
                let lane = |o: usize| lanes.get(&o).copied().unwrap_or(c(0.0, 0.0));
                if !nonzero(a) && !nonzero(b) {
                    continue;
                }
                // The served values are the first coefficients (Recording).
                assert_eq!(lane(a), numerator[a][0], "row {row}");
                assert_eq!(lane(b), numerator[b][0], "row {row}");
                let two = c(2.0, 0.0);
                let sum = match (nonzero(a), nonzero(b)) {
                    (true, true) => lane(a) + two * lane(b),
                    (true, false) => lane(a),
                    _ => two * lane(b),
                };
                assert_eq!(lane(formed), sum, "row {row}");
                let exact = numerator[formed][0];
                assert!((lane(formed) - exact).norm().re <= 1e-14 * exact.norm().re, "row {row}");
            }
        }

        /// Serves each lane its first coefficient, and its re-test that
        /// times `1 + 2^-20`.
        struct Perturbed;

        impl V2Backend<f64> for Perturbed {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                _poles: Poles,
                check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                let serve = |factor: f64| -> Vec<Vec<LaneOutcome<f64>>> {
                    groups
                        .iter()
                        .map(|group| {
                            let monomials = group.coefficients.len() / group.keys.len().max(1);
                            (0..group.keys.len())
                                .map(|lane| -> LaneOutcome<f64> {
                                    let zero = Complex::new(0.0, 0.0);
                                    let z = group.coefficients[lane * monomials];
                                    Ok(vec![Complex::new(factor, 0.0) * z, zero, zero])
                                })
                                .collect()
                        })
                        .collect()
                };
                Ok((serve(1.0), check.map(|_| serve(1.0 + 2f64.powi(-20)))))
            }
        }

        /// Rank r with the re-test: a combination column's re-test is formed
        /// as its value (`v2 = v0 + 2 v1`) and its error budget is the sum of
        /// its pivots' times `|α|` (`|Δ0| + 2 |Δ1|`), at least its own
        /// deviation (conservative).
        #[test]
        fn combination_columns_carry_a_conservative_retest_budget() {
            let plan = Arc::new(dressed_keys(&[[1, 0, 1], [0, 1, 2]]));
            let amplitude = plan.amplitude;
            let c = Complex::new;
            let batch = V2Batch {
                momenta: vec![[1, 0, 0, 1, 1, 0, 0, -1].map(Rational::from).to_vec()],
                scales: vec![Rational::from(1)],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![c(1.5, 0.25), c(-0.5, 2.0)],
                block_rows: vec![Vec::new()],
                born: vec![vec![c(1.0, 0.5), c(0.75, -1.0)]],
            };
            let executor = V2Executor::new(plan, DEFAULT_LANES, Some(1)).unwrap();
            let options = V2Options {
                raw_lanes: true,
                check: Some(ReductionCheck::default()),
                ..V2Options::default()
            };
            let (results, _) = executor
                .evaluate(&batch, &0.0, &mut Perturbed, options)
                .unwrap();
            let result = &results[0];
            assert!(result.failures.is_empty(), "{:?}", result.failures);
            let lanes: BTreeMap<usize, Complex<f64>> = result
                .families
                .iter()
                .map(|(key, value)| (key.column, value[0]))
                .collect();
            let checks: BTreeMap<usize, Complex<f64>> = result
                .check
                .as_ref()
                .unwrap()
                .iter()
                .map(|(key, value)| (key.column, value[0]))
                .collect();
            assert_eq!(checks.len(), result.check.as_ref().unwrap().len());
            assert_eq!(
                lanes.keys().collect::<Vec<_>>(),
                checks.keys().collect::<Vec<_>>()
            );
            let budget = if amplitude {
                result.amplitude_budget.clone().unwrap()
            } else {
                result.budget.clone().unwrap()
            };
            let mut seen = 0;
            for (a, b, formed) in [(0, 1, 2), (3, 4, 5)] {
                let (Some(&x), Some(&y)) = (lanes.get(&a), lanes.get(&b)) else {
                    continue;
                };
                seen += 1;
                let two = c(2.0, 0.0);
                assert_eq!(lanes[&formed], x + two * y);
                assert_eq!(checks[&formed], checks[&a] + two * checks[&b]);
                let sum = budget[a][0] + 2.0 * budget[b][0];
                assert!((budget[formed][0] - sum).abs() <= 1e-12 * sum, "{budget:?}");
                // At least its own deviation (in the budget's units).
                let unit = budget[a][0] / (x - checks[&a]).norm().re;
                let own = unit * (lanes[&formed] - checks[&formed]).norm().re;
                assert!(budget[formed][0] >= own * (1.0 - 1e-12), "{budget:?}");
                assert!(budget[formed][0] > 0.0);
            }
            assert!(seen > 0);
        }

        /// The chunks of a call: full chunks of the executor's lanes, then
        /// binary64's rest in one chunk of the narrowest width holding it,
        /// the scalar carriers' in filled chunks of its binary digits.
        #[test]
        fn partial_chunks_pay_for_no_padded_lanes() {
            let widths = |points, lanes, simd| -> Vec<(usize, usize)> {
                lane_chunks(points, lanes, simd)
                    .into_iter()
                    .map(|(points, width)| (points.len(), width))
                    .collect()
            };
            assert_eq!(widths(1, 16, true), [(1, 1)]);
            assert_eq!(widths(9, 16, true), [(9, 16)]);
            assert_eq!(widths(37, 16, true), [(16, 16), (16, 16), (5, 8)]);
            assert_eq!(widths(32, 16, true), [(16, 16), (16, 16)]);
            assert_eq!(widths(9, 16, false), [(8, 8), (1, 1)]);
            assert_eq!(
                widths(31, 16, false),
                [(16, 16), (8, 8), (4, 4), (2, 2), (1, 1)]
            );
            assert_eq!(widths(16, 16, false), [(16, 16)]);
            for (points, lanes, simd) in [(37, 16, true), (45, 8, false), (3, 1, true)] {
                let chunks = lane_chunks(points, lanes, simd);
                let order: Vec<usize> = chunks.iter().flat_map(|(p, _)| p.clone()).collect();
                assert_eq!(order, (0..points).collect::<Vec<_>>());
                assert!(chunks.iter().all(|(p, w)| p.len() <= *w && *w <= lanes));
            }
        }

        /// A batch's last partial chunk runs narrower and its values are
        /// those of the same points on one lane each.
        #[test]
        fn a_partial_chunk_keeps_the_values() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = Arc::new(LoopProgramV4::load(text.as_bytes()).unwrap());
            let momentum = |e: i64| -> Vec<Rational> {
                [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec()
            };
            let points = 5;
            let batch = V2Batch {
                momenta: (1..=points as i64).map(momentum).collect(),
                scales: vec![Rational::from(1); points],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new(); points],
                born: (0..points)
                    .map(|k| vec![Complex::new(1.0 + k as f64, 0.5)])
                    .collect(),
            };
            let run = |lanes| {
                let executor = V2Executor::new(plan.clone(), lanes, Some(1)).unwrap();
                let mut backend = Failing {
                    calls: vec![Vec::new()],
                };
                let (results, report) = executor
                    .evaluate(&batch, &0.0, &mut backend, V2Options::default())
                    .unwrap();
                (results, backend.calls, report.lanes)
            };
            let (chunked, calls, lanes) = run(4);
            assert_eq!(lanes, 4);
            // Two families per point: one reduction call per chunk.
            let sorted: Vec<Vec<usize>> = calls[1..]
                .iter()
                .map(|call| {
                    let mut call = call.clone();
                    call.sort_unstable();
                    call
                })
                .collect();
            assert_eq!(sorted, [vec![0, 0, 1, 1, 2, 2, 3, 3], vec![4, 4]]);
            let (single, _, _) = run(1);
            for (a, b) in chunked.iter().zip(&single) {
                assert_eq!(a.families, b.families);
                assert_eq!(a.bare, b.bare);
            }
        }

        /// A family mask (an evaluation-time selection, `V2Executor.
        /// evaluate`'s `families`) dresses and reduces the kept families
        /// only: the dropped family's lanes are absent, the kept one's are
        /// bitwise those of the whole evaluation; a mask of the wrong length
        /// is refused.
        #[test]
        fn a_family_mask_dresses_the_kept_families_only() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let executor = V2Executor::new(Arc::new(plan), DEFAULT_LANES, Some(1)).unwrap();
            let batch = V2Batch {
                momenta: vec![[1, 0, 0, 1, 1, 0, 0, -1].map(Rational::from).to_vec()],
                scales: vec![Rational::from(1)],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new()],
                born: vec![vec![Complex::new(1.0, 1.0)]],
            };
            let run = |families: Option<&[bool]>| {
                let mut backend = Failing {
                    calls: vec![Vec::new()],
                };
                executor
                    .evaluate_families(
                        &batch,
                        &0.0,
                        &mut backend,
                        V2Options::default(),
                        families,
                        None,
                    )
                    .map(|(results, report)| {
                        let lanes = report.counts.get("reduction lanes").copied();
                        (results, lanes.unwrap_or(0))
                    })
            };
            let (every, lanes) = run(None).unwrap();
            assert_eq!(lanes, 2);
            let (kept, lanes) = run(Some(&[false, true])).unwrap();
            assert_eq!(lanes, 1);
            assert_eq!(kept[0].families.len(), 1);
            assert_eq!(kept[0].families[0], every[0].families[1]);
            let (none, lanes) = run(Some(&[false, false])).unwrap();
            assert_eq!(lanes, 0);
            assert!(none[0].families.is_empty() && none[0].failures.is_empty());
            assert!(run(Some(&[true])).is_err());
        }

        /// In amplitude mode a family's numerator and reduction lanes
        /// ([`numerator_vectors`]) count against the bucket chunks' lane-
        /// vector budget: the two families of [`PLAN`] share their one
        /// factor, so their chunk inputs alone fit one chunk at the first
        /// family's inputs, and a seeded plan keeps that one chunk; an
        /// amplitude-mode plan (the flag the chunker reads) splits them where
        /// the second family's numerator would exceed the budget, and keeps
        /// them together where both fit or without a budget.
        #[test]
        fn amplitude_numerators_count_against_the_chunk_budget() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let mut plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let families = [0usize, 1];
            let chunks = |plan: &LoopProgramV4, vectors: usize| -> Vec<Vec<usize>> {
                bucket_chunks(plan, usize::MAX, &families, vectors, None, None)
                    .into_iter()
                    .map(|chunk| chunk.families)
                    .collect()
            };
            let first = &plan.families[0];
            let inputs: usize = [&first.factors, &first.vertices, &first.currents]
                .iter()
                .enumerate()
                .map(|(store, ids)| {
                    ids.iter()
                        .map(|&id| input_vectors(&plan, store, id))
                        .sum::<usize>()
                })
                .sum();
            assert!(inputs > 0);
            assert!(!plan.amplitude);
            assert_eq!(chunks(&plan, inputs), [vec![0, 1]]);
            assert_eq!(chunks(&plan, usize::MAX), [vec![0, 1]]);
            plan.amplitude = true;
            let numerator = numerator_vectors(&plan, &plan.families[0]);
            // Rank 0, two propagators, one order and one column: the
            // coefficient twice and 4N + N + 1 + N² kinematics.
            let coefficients = ninjars::fast::tensor_layout::ncoeff(0);
            assert_eq!(numerator, 2 * coefficients + 5 * 2 + 1 + 2 * 2);
            assert_eq!(numerator, numerator_vectors(&plan, &plan.families[1]));
            assert_eq!(chunks(&plan, inputs), [vec![0], vec![1]]);
            assert_eq!(chunks(&plan, inputs + numerator), [vec![0], vec![1]]);
            assert_eq!(chunks(&plan, inputs + 2 * numerator), [vec![0, 1]]);
            assert_eq!(chunks(&plan, usize::MAX), [vec![0, 1]]);
        }

        /// With a budget of their own ([`V2Options::amplitude_budget`]) an
        /// amplitude-mode plan's numerators bound its bucket chunks apart
        /// from the chunk inputs: the two families of [`PLAN`] (their chunk
        /// inputs fitting one chunk) split where both numerators exceed it,
        /// whatever the input budget, a family alone over it still forms
        /// its chunk, no budget keeps them together, and a seeded plan
        /// ignores it.
        #[test]
        fn amplitude_numerators_take_their_own_chunk_budget() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let mut plan = LoopProgramV4::load(text.as_bytes()).unwrap();
            let families = [0usize, 1];
            let chunks = |plan: &LoopProgramV4, vectors: usize, own: usize| -> Vec<Vec<usize>> {
                bucket_chunks(plan, usize::MAX, &families, vectors, Some(own), None)
                    .into_iter()
                    .map(|chunk| chunk.families)
                    .collect()
            };
            let first = &plan.families[0];
            let inputs: usize = [&first.factors, &first.vertices, &first.currents]
                .iter()
                .enumerate()
                .map(|(store, ids)| {
                    ids.iter()
                        .map(|&id| input_vectors(&plan, store, id))
                        .sum::<usize>()
                })
                .sum();
            assert!(!plan.amplitude);
            assert_eq!(chunks(&plan, usize::MAX, 0), [vec![0, 1]]);
            assert_eq!(chunks(&plan, inputs, 0), [vec![0, 1]]);
            plan.amplitude = true;
            let numerator = numerator_vectors(&plan, &plan.families[0]);
            for vectors in [inputs, usize::MAX] {
                assert_eq!(chunks(&plan, vectors, 2 * numerator), [vec![0, 1]]);
                assert_eq!(chunks(&plan, vectors, 2 * numerator - 1), [vec![0], vec![1]]);
                assert_eq!(chunks(&plan, vectors, 0), [vec![0], vec![1]]);
                assert_eq!(chunks(&plan, vectors, usize::MAX), [vec![0, 1]]);
            }
            // The chunk inputs keep their own bound.
            assert_eq!(chunks(&plan, 0, usize::MAX), [vec![0], vec![1]]);
        }

        /// The next bucket chunk reading an input follows the chunks'
        /// ascending reads; none after the last.
        #[test]
        fn next_reads_follow_the_bucket_chunks() {
            let reads = ReadChunks([
                (vec![0, 3, 3], vec![0, 2, 5]),
                (vec![0], Vec::new()),
                (vec![0, 1], vec![1]),
            ]);
            assert!(reads.live(0, 0, 5) && !reads.live(0, 0, 6) && !reads.live(0, 1, 0));
            assert_eq!(reads.next(0, 0, 0), 2);
            assert_eq!(reads.next(0, 0, 1), 2);
            assert_eq!(reads.next(0, 0, 2), 5);
            assert_eq!(reads.next(0, 0, 5), usize::MAX);
            assert_eq!(reads.next(0, 1, 0), usize::MAX);
            assert_eq!(reads.next(2, 0, 0), 1);
        }

        /// Schedule M needs a plan exported with a merged graph; an empty
        /// graph (no certified family) runs every family on schedule B.
        #[test]
        fn schedule_m_falls_back_to_b_without_certified_families() {
            let text = std::str::from_utf8(PLAN).unwrap().replace("FAMILY", FAMILY);
            let batch = V2Batch {
                momenta: vec![[1, 0, 0, 1, 1, 0, 0, -1].map(Rational::from).to_vec()],
                scales: vec![Rational::from(1)],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![Complex::new(2.0, 0.0)],
                block_rows: vec![Vec::new()],
                born: vec![vec![Complex::new(1.0, 1.0)]],
            };
            let executor = |text: &str| {
                let plan = LoopProgramV4::load(text.as_bytes()).unwrap();
                V2Executor::new(Arc::new(plan), 2, Some(1)).unwrap()
            };
            let without = executor(&text);
            let error = without
                .numerators(&batch, &0.0, Schedule::M)
                .expect_err("schedule M without a merged graph");
            assert!(error.message().contains("no schedule M"), "{error}");
            let options = V2Options {
                schedule: Schedule::M,
                ..V2Options::default()
            };
            assert!(
                without
                    .evaluate(&batch, &0.0, &mut Failing::default(), options)
                    .is_err()
            );
            let empty = text.replace(
                r#""forward":null}"#,
                r#""forward":null,"merged":{"families":[],"entries":[],"states":[],"chunks":[]}}"#,
            );
            let with = executor(&empty);
            assert_eq!(with.plan().merged.as_ref().unwrap().families.len(), 0);
            let b = with.numerators(&batch, &0.0, Schedule::B).unwrap();
            let m = with.numerators(&batch, &0.0, Schedule::M).unwrap();
            assert_eq!(m.len(), 1);
            assert_eq!(m[0].len(), 2);
            for (mine, theirs) in m[0].iter().zip(&b[0]) {
                assert_eq!((mine.0, mine.1, mine.2), (theirs.0, theirs.1, theirs.2));
                assert_eq!(mine.3, theirs.3);
            }
        }

        /// The certified partners of [`dressed`]'s two Born rows (row 0
        /// dressed, row 1 its partner at phase `phase` at loop order 0).
        fn induced(phase: crate::loop_v2::parity::PartnerPhase) -> Arc<InducedPartners> {
            Arc::new(InducedPartners::for_tests(
                2,
                3,
                1,
                vec![true, false],
                vec![1, 0],
                vec![Some(phase), None],
            ))
        }

        /// Two points of [`dressed`] with the content constants `c0` (leg
        /// 0's helicity row 0 and the leaf content's) and `c1`.
        fn induced_batch(c0: Complex<f64>, c1: Complex<f64>) -> V2Batch<f64> {
            let momentum = |e: i64| [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec();
            V2Batch {
                momenta: vec![momentum(1), momentum(2)],
                scales: vec![Rational::from(1); 2],
                masses: vec![Rational::from(0)],
                masses_imaginary: Vec::new(),
                leg_masses: Vec::new(),
                constants: vec![c0, c1],
                block_rows: vec![Vec::new(); 2],
                born: vec![vec![Complex::new(1.0, 0.5), Complex::new(0.75, -1.0)]; 2],
            }
        }

        use crate::loop_v2::parity::{InducedPartners, PartnerPhase};

        /// A received group: its keys, coefficients and partner pairs.
        type Paired = (Vec<LaneKey>, Vec<Complex<f64>>, Vec<LanePartner>);

        /// `DressHalving` at the executor: serves each lane its first
        /// coefficient and, with a check, the same; a reconstructed partner
        /// lane alone (`FamilyLanes::partners`) has its check times `1 +
        /// 2^-20` (`skew`) or is refused in binary64 (`refuse`, as TIRust's
        /// acceptance refuses one lane), its lane rescue in double-double
        /// serving its exact coefficient.
        #[derive(Default)]
        struct Partnered {
            refuse: bool,
            skew: bool,
            groups: Vec<Paired>,
            rescues: Vec<(RescueCarrier, Vec<(LaneKey, [Rational; 2])>)>,
        }

        impl V2Backend<f64> for Partnered {
            fn begin(&mut self) {}

            fn reduce(
                &mut self,
                groups: &[FamilyLanes<f64>],
                _poles: Poles,
                check: Option<ReductionCheck>,
            ) -> RusticolResult<Reduced<f64>> {
                let (refuse, skew) = (self.refuse, self.skew);
                let zero = Complex::new(0.0, 0.0);
                let serve = |checked: bool| -> Vec<Vec<LaneOutcome<f64>>> {
                    groups
                        .iter()
                        .map(|group| {
                            let monomials = group.coefficients.len() / group.keys.len().max(1);
                            let partner = |lane: usize| {
                                group.partners.iter().any(|p| p.partner as usize == lane)
                            };
                            (0..group.keys.len())
                                .map(|lane| -> LaneOutcome<f64> {
                                    let z = group.coefficients[lane * monomials];
                                    match (checked, partner(lane)) {
                                        (false, true) if refuse => {
                                            Err("TIRust lane refused by its check".into())
                                        }
                                        (true, true) if skew => {
                                            let f = 1.0 + 2f64.powi(-20);
                                            Ok(vec![Complex::new(f, 0.0) * z, zero, zero])
                                        }
                                        _ => Ok(vec![z, zero, zero]),
                                    }
                                })
                                .collect()
                        })
                        .collect()
                };
                let outcomes = (serve(false), check.map(|_| serve(true)));
                self.groups.extend(groups.iter().map(|group| {
                    (
                        group.keys.clone(),
                        group.coefficients.clone(),
                        group.partners.clone(),
                    )
                }));
                Ok(outcomes)
            }

            fn rescue_carriers(&self, _zero: &f64) -> Vec<RescueCarrier> {
                vec![RescueCarrier::DoubleDouble]
            }

            fn rescue(
                &mut self,
                carrier: RescueCarrier,
                groups: &[ExactLanes],
                _part: RescuePart,
                _poles: Poles,
                _check: Option<ReductionCheck>,
                zero: &f64,
            ) -> RusticolResult<RescueOutput<f64>> {
                self.rescues.push((
                    carrier,
                    groups
                        .iter()
                        .flat_map(|g| g.keys.iter().copied().zip(g.coefficients.iter().cloned()))
                        .collect(),
                ));
                let direct = groups
                    .iter()
                    .map(|g| {
                        g.coefficients
                            .iter()
                            .map(|[re, im]| -> LaneOutcome<f64> {
                                let z = Complex::new(cast(zero, re), cast(zero, im));
                                Ok(vec![z, Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)])
                            })
                            .collect()
                    })
                    .collect();
                Ok(RescueOutput {
                    outcomes: (direct, None),
                    tracked: None,
                    uncertified: Vec::new(),
                })
            }
        }

        /// The induced run of [`dressed`] on `batch` with `partners`.
        fn run_induced(
            batch: &V2Batch<f64>,
            partners: &Arc<InducedPartners>,
            backend: &mut Partnered,
            options: V2Options,
        ) -> Vec<PointResult<f64>> {
            let executor = V2Executor::new(
                Arc::new(dressed([[1, 2, 3], [4, -5, 6]])),
                DEFAULT_LANES,
                Some(1),
            )
            .unwrap();
            let live = executor
                .live_rows_induced(partners, Schedule::B)
                .unwrap()
                .expect("an induced liveness");
            assert!(live.induced().is_some());
            executor
                .evaluate_families(batch, &0.0, backend, options, None, Some(&live))
                .unwrap()
                .0
        }

        /// Wave B §2.4 (explicit negative-phase counterterm contribution
        /// interfering with a bare loop amplitude): the partner's amplitude
        /// carries `i / (16 π²)` once, so `A(h̄) = -η conj(A(h))` per basis
        /// element (not `η conj(A(h))`) for `η = -1` and `η = i`; where row 1
        /// is the dressing's own partner (constants `1 + i`), the induced
        /// amplitudes are those of every row dressed. A counterterm ket of
        /// the physical phase `κ(h̄) = -η conj(κ(h))` then interferes alike
        /// on both rows: the ket `κ(h) = -A(h)` cancels the bare amplitude
        /// exactly on the partner too, which the opposite sign would double.
        #[test]
        fn a_negative_partner_phase_meets_its_counterterm_once() {
            let c = Complex::new;
            let options = || V2Options {
                raw_lanes: true,
                ..V2Options::default()
            };
            let batch = induced_batch(c(1.5, 0.25), c(-0.5, 2.0));
            for (phase, minus_eta) in [
                (PartnerPhase::NegOne, c(1.0, 0.0)),
                (PartnerPhase::PosI, c(0.0, -1.0)),
            ] {
                let mut backend = Partnered::default();
                let results = run_induced(&batch, &induced(phase), &mut backend, options());
                // Every partner lane is phase · conj of its representative,
                // bit for bit, and declared to the backend.
                let mut pairs = 0;
                for (keys, coefficients, partners) in &backend.groups {
                    for pair in partners {
                        let (r, p) = (pair.representative as usize, pair.partner as usize);
                        assert_eq!(pair.phase, phase);
                        assert_eq!(
                            (keys[r].column + 3, keys[r].family),
                            (keys[p].column, keys[p].family)
                        );
                        let z = coefficients[r];
                        let (re, im) = phase.conj_times(&z.re, &z.im);
                        assert_eq!(
                            (coefficients[p].re.to_bits(), coefficients[p].im.to_bits()),
                            (re.to_bits(), im.to_bits())
                        );
                        pairs += 1;
                    }
                }
                // Two points and two families, each family's pivot column
                // (its other basis columns are exact multiples, formed from
                // it after the reduction).
                assert_eq!(pairs, 2 * 2);
                for result in &results {
                    assert!(result.failures.is_empty(), "{:?}", result.failures);
                    for a in 0..3 {
                        let (here, there) = (&result.amplitudes[a], &result.amplitudes[3 + a]);
                        assert_ne!(here[0], c(0.0, 0.0));
                        for (z, zb) in here.iter().zip(there) {
                            assert_eq!(*zb, minus_eta * z.conj(), "{phase:?} basis {a}");
                        }
                        // The opposite convention differs.
                        assert_ne!(there[0], -(minus_eta * here[0].conj()));
                        // A counterterm of the physical ket phase cancelling
                        // the bare amplitude of row h cancels row h̄'s.
                        let ket = -here[0];
                        let ket_partner = minus_eta * ket.conj();
                        assert_eq!(here[0] + ket, c(0.0, 0.0));
                        assert_eq!(there[0] + ket_partner, c(0.0, 0.0));
                        assert_ne!(-(minus_eta * here[0].conj()) + ket_partner, c(0.0, 0.0));
                        // Any other ket: both rows' totals keep the relation.
                        let ket = c(0.375, -1.25) * here[0];
                        let total = here[0] + ket;
                        let total_partner = there[0] + minus_eta * ket.conj();
                        assert_eq!(total_partner, minus_eta * total.conj());
                    }
                }
            }
            // Row 1 the dressing's own partner at η = -1: c0 = c1 = 1 + i,
            // so N(1, a) = 3 c1² k_a = -conj(3 c0 c1 k_a).
            let batch = induced_batch(c(1.0, 1.0), c(1.0, 1.0));
            let mut backend = Partnered::default();
            let halved = run_induced(
                &batch,
                &induced(PartnerPhase::NegOne),
                &mut backend,
                options(),
            );
            let executor = V2Executor::new(
                Arc::new(dressed([[1, 2, 3], [4, -5, 6]])),
                DEFAULT_LANES,
                Some(1),
            )
            .unwrap();
            let (full, _) = executor
                .evaluate(&batch, &0.0, &mut Partnered::default(), options())
                .unwrap();
            for (halved, full) in halved.iter().zip(&full) {
                assert!(full.failures.is_empty(), "{:?}", full.failures);
                assert_eq!(halved.amplitudes, full.amplitudes);
            }
        }

        /// Wave B §2.4 (partner-only non-finite value, acceptance failure
        /// and double-double rescue): a reconstructed partner lane the
        /// backend refuses on its own (its acceptance) reaches the ordinary
        /// lane rescue alone, with its own exact coefficients (`phase ·
        /// conj` of the representative's, materialized), while its
        /// representative is served in binary64; the rescued amplitudes are
        /// those of a run that refused nothing. A partner whose
        /// reconstructed coefficients are non-finite (its representative's
        /// numerator) fails its point as the representative's does.
        #[test]
        fn a_refused_partner_lane_is_rescued_alone_with_its_own_coefficients() {
            let c = Complex::new;
            let batch = induced_batch(c(1.5, 0.25), c(-0.5, 2.0));
            let partners = induced(PartnerPhase::NegI);
            let options = || V2Options {
                raw_lanes: true,
                rescue: RescueInputs::Exact,
                ..V2Options::default()
            };
            let mut plain = Partnered::default();
            let served = run_induced(&batch, &partners, &mut plain, options());
            assert!(plain.rescues.is_empty());
            let mut backend = Partnered {
                refuse: true,
                ..Partnered::default()
            };
            let rescued = run_induced(&batch, &partners, &mut backend, options());
            // The representatives' binary64 coefficients, by (family, column).
            let mut representative = BTreeMap::new();
            for (keys, coefficients, partners) in &backend.groups {
                for pair in partners {
                    let key = keys[pair.representative as usize];
                    representative.insert(
                        (key.family, key.column),
                        coefficients[pair.representative as usize],
                    );
                }
            }
            assert_eq!(backend.rescues.len(), 1);
            let (carrier, lanes) = &backend.rescues[0];
            assert_eq!(*carrier, RescueCarrier::DoubleDouble);
            assert_eq!(lanes.len(), 2 * 2, "the partner pivot lanes only");
            for (key, [re, im]) in lanes {
                assert!(key.column >= 3, "{key:?}");
                let z = representative[&(key.family, key.column - 3)];
                let (x, y) = PartnerPhase::NegI.conj_times(&z.re, &z.im);
                assert_eq!((cast(&0.0, re), cast(&0.0, im)), (x, y), "{key:?}");
            }
            for (point, (rescued, served)) in rescued.iter().zip(&served).enumerate() {
                assert!(rescued.failures.is_empty(), "{:?}", rescued.failures);
                assert_eq!(rescued.rescued.len(), 2, "point {point}");
                assert!(rescued.rescued.iter().all(|(key, carrier)| {
                    key.column >= 3 && *carrier == RescueCarrier::DoubleDouble
                }));
                assert_eq!(rescued.amplitudes, served.amplitudes, "point {point}");
                assert_eq!(rescued.families, served.families, "point {point}");
            }
            // Without the rescue the refusal fails the point, partner alone.
            let mut backend = Partnered {
                refuse: true,
                ..Partnered::default()
            };
            let failed = run_induced(
                &batch,
                &partners,
                &mut backend,
                V2Options {
                    rescue: RescueInputs::Off,
                    ..options()
                },
            );
            for result in &failed {
                assert!(!result.failures.is_empty());
                assert!(
                    result
                        .failures
                        .iter()
                        .all(|f| f.contains("refused by its check"))
                );
            }
            // A non-finite representative numerator: its reconstructed
            // partner is non-finite as well, and the point fails before any
            // reduction.
            let infinite = induced_batch(c(f64::INFINITY, 0.25), c(-0.5, 2.0));
            let mut backend = Partnered::default();
            let failed = run_induced(&infinite, &partners, &mut backend, options());
            for result in &failed {
                assert!(
                    result
                        .failures
                        .iter()
                        .any(|f| f.contains("non-finite numerator")),
                    "{:?}",
                    result.failures
                );
            }
        }

        /// Wave B §2.4 (direct/check frame disagreement limited to the
        /// omitted partner): a check that disagrees on the reconstructed
        /// partner lanes alone leaves the representative columns' check
        /// equal to their amplitudes and their budget zero; the partner
        /// columns carry their own deviation (acceptance and budget are
        /// per physical lane, never inferred from the representative).
        #[test]
        fn a_check_disagreeing_on_the_partner_stays_on_its_columns() {
            let c = Complex::new;
            let batch = induced_batch(c(1.5, 0.25), c(-0.5, 2.0));
            let mut backend = Partnered {
                skew: true,
                ..Partnered::default()
            };
            let options = V2Options {
                raw_lanes: true,
                check: Some(ReductionCheck::default()),
                ..V2Options::default()
            };
            let results = run_induced(
                &batch,
                &induced(PartnerPhase::PosOne),
                &mut backend,
                options,
            );
            for result in &results {
                assert!(result.failures.is_empty(), "{:?}", result.failures);
                let check = result.amplitude_check.as_ref().unwrap();
                let budget = result.amplitude_budget.as_ref().unwrap();
                for a in 0..3 {
                    assert_eq!(check[a], result.amplitudes[a], "basis {a}");
                    assert_eq!(budget[a][0], 0.0, "basis {a}");
                    assert_ne!(check[3 + a][0], result.amplitudes[3 + a][0], "basis {a}");
                    assert!(budget[3 + a][0] > 0.0, "basis {a}");
                }
                let lanes: BTreeMap<LaneKey, Complex<f64>> =
                    result.families.iter().map(|(k, v)| (*k, v[0])).collect();
                for (key, value) in result.check.as_ref().unwrap() {
                    let factor = if key.column >= 3 {
                        1.0 + 2f64.powi(-20)
                    } else {
                        1.0
                    };
                    assert_eq!(value[0], c(factor, 0.0) * lanes[key], "{key:?}");
                }
            }
        }
    }
}
