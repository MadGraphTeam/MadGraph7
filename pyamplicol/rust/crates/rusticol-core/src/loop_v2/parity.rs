// SPDX-License-Identifier: 0BSD

//! Exact algebraic kernel-level helicity-conjugation (parity) halving for
//! inclusive schedule-B binary64 evaluations.
//!
//! For any parity-conserving process whose external wavefunctions, tree and
//! counterterm interaction/propagator kernels, Born and counterterm root
//! closures, colour metrics, loop kernels, and rational seeds satisfy exact
//! algebraic conjugation symmetry (with real external momenta and zero pole
//! widths), every Born helicity row `h` and its antipodal partner
//! `h̄ = rows - 1 - h` obey:
//! - `A_0(h̄) = η_h conj(A_0(h))` with exact Gaussian unit `η_h ∈ {±1, ±i}`,
//! - `|A_0(h̄)|² = |A_0(h)|²` identically per squared Born order,
//! - `CT(h̄) = CT(h)` identically per counterterm output for every scale `μ_R`
//!   whose counterterm couplings match their algebraically proven `CtSlotPhase`,
//! - `N_f(q; h̄) = -conj(N_f(q; h))` identically for every one-loop family `f`
//!   and every loop momentum `q`.
//!
//! Therefore, for any antipodal half-helicity partition `H_1 ⊔ H_2`,
//! `N_f(q; H_1) + N_f(q; H_2) = 2i Im(N_f(q; H_1))` holds family by family.
//! Choosing for each family `f` the eligible leg `k*(f)` dressed *last* in `f`
//! keeps `k*(f)` undressed through every step of `f`, cutting 100% of every
//! family's dressing work by 2×, while counterterm trees/closures/interferences
//! and Born squaring evaluate a single optimal non-root leg `k_tree` and double.
//!
//! **Zero-probe exact algebraic certification:**
//! Certification uses NO numerical phase-space probes and NO floating-point
//! tolerances:
//! 1. **Structural & scale guards (`parity_eligible_scheme`):** inclusive
//!    schedule B, no observable columns, no `amplitude`/`dressed`/`merged`/
//!    `forward`, no complex pole masses (`masses_imaginary`), no scale-dependent
//!    counterterm branch guards, no scale-dependent shared Born/kernel/mass
//!    outputs, no scale-dependent Born/CT tree model inputs or photon scales
//!    (so `μ_R` enters strictly linearly via `counterterm_couplings`),
//!    anti-diagonal palindromic helicities, complete `Content::flip_row`
//!    involutions, unique row indices per content term, real colour metrics,
//!    and exact rational seed conjugation purity.
//! 2. **External wavefunctions (`certify_sources`):** exact closed-form
//!    unitary conjugation `(U_i ∈ {I_1, U_W, I_4, U_F}, χ_i(h) ∈ {±1, ±i})`
//!    verified from `SchemaSources` metadata and `wavefunctions.rs`.
//! 3. **Tree & counterterm interaction kernels (`certify_interactions`):**
//!    every used `kernel-k.state` is decoded via `decode_exact_evaluator_state`
//!    into Symbolica's exact instruction graph (strictly algebraic `Add`, `Mul`,
//!    `Pow(i64)`, `Assign` only; branching/transcendental instructions rejected)
//!    and proven symbolically in exact rational-function algebra `Q[i](L, R, p)`
//!    step-by-step across both `TreeProgram::interactions` and
//!    `CountertermTrees::interactions`. The decoding needs pyAmpliCol's
//!    Symbolica library key (`pyamplicol::is_active`): without it this
//!    stage refuses, so an unlicensed binary64 process never takes the
//!    user's restricted Symbolica permit.
//! 4. **Born & counterterm root closures (`certify_closures_and_blocks`):**
//!    every `TreeProgram::block_rows`, `TreeProgram::terms`, and
//!    `Counterterms::terms` polynomial is verified symbolically in exact
//!    `Q[i][√2]` multivariate polynomial algebra, proving `A_0(h̄) = η_h conj(A_0(h))`
//!    and classifying every counterterm coupling slot's exact phase requirement
//!    (`Zero | Real | Imag | Any`), guarded per runtime batch with literal
//!    zero-imaginary / zero-real checks (`ct_couplings_match_phases`).
//! 5. **Loop contents & 100% of families (`certify_loop_contents` +
//!    `certify_all_families`):** every used `Content` polynomial `X_c(q, P, J)`
//!    (covering all real routing shifts `q → q + P_shift` simultaneously) is
//!    proven symbolically in exact `Q[i]` multivariate polynomial algebra entry
//!    by entry, then every family `0..plan.families.len()` is verified per trace
//!    sub-tree (bounded depth and visit budget) in exact `GaussUnit` algebra.

use super::plan::{Content, KernelInput, LoopProgramV4, Source};
use super::trees::{
    BoundParameters, Counterterms, Edge, Interactions, StateLayout, Term, TermInput, TreeProgram,
    TreeRows,
};
use crate::RusticolResult;
use crate::engine::{
    SchemaSources, SourceParityInfo, SourceWaveKind, SymjitPlaneLayout,
    decode_exact_evaluator_state, decode_plane_application_mir,
};
use rayon::prelude::*;
// Probe-only tables keyed by small integers and slot lists: the deterministic
// word hasher instead of SipHash (no proof result depends on map order).
use super::plan::hash::WordMap as HashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use symbolica::domains::float::{Complex, FloatLike};
use symbolica::domains::integer::Integer;
use symbolica::domains::rational::Rational;
use symbolica::evaluate::{ExportedInstructions, Instruction as SymInstr, Slot as SymSlot};
use symjit::backend::{Loc as SymjitLoc, MirInstruction as SymjitMirInstr, Reg as SymjitReg};

#[path = "parity_induced.rs"]
mod induced;
pub use induced::{InducedPartners, PartnerPhase, certify_induced};

/// Maximum polynomial terms allowed in one exact symbolic expression (guards
/// against adversarial blow-up; exceeding falls back to unpruned evaluation).
const MAX_POLY_TERMS: usize = 8192;
/// Maximum total polynomial degree allowed in one exact symbolic expression.
const MAX_POLY_DEGREE: u32 = 16;
/// Maximum bit-length of any rational numerator or denominator in exact
/// symbolic arithmetic (prevents exponential bit growth on repeated powers).
const MAX_COEFF_BITS: u64 = 4096;
/// Maximum bit-length of numerator/denominator accepted by exact constant `sqrt`.
const MAX_SQRT_BITS: u64 = 512;
/// Maximum absolute `sqrt(2)` exponent accepted in closure weights.
const MAX_WEIGHT_POWER: u32 = 128;
/// Maximum symbolic arithmetic operations per single kernel evaluation.
const MAX_KERNEL_EVAL_OPS: usize = 65_536;
/// Maximum steps in one trace sub-tree accepted by the recursive propagator
/// basis solver (bounds stack depth).
const MAX_SUBTREE_STEPS: usize = 64;
/// Maximum recursive visits per trace sub-tree and cut basis (bounds search).
const MAX_BACKTRACK_VISITS: usize = 256;

// ------------------------------------------------------------------ public API

/// Structural per-family parity halving layout for one `(LoopProgramV4, TreeProgram)`.
#[derive(Clone)]
pub struct ParityScheme {
    /// Structurally live Born rows (`TreeProgram::structurally_live_born_rows`,
    /// or all `true` when every row is structurally live).
    live_born_rows: Vec<bool>,
    /// Kept Born rows for Born trees/closures (union of kept rows across all
    /// families and `ct_half_rows`, masked by structurally live Born rows).
    born_rows: Vec<bool>,
    /// Optimal single-leg half mask for counterterm trees, counterterm closures,
    /// counterterm interferences, and Born squaring (uses the highest-index
    /// eligible leg so the tree recursion root leg 0 is avoided).
    ct_half_rows: Vec<bool>,
    /// Distinct antipodal half-helicity masks used by the families, masked by
    /// structurally live Born rows.
    leg_masks: Vec<Vec<bool>>,
    /// For each plan family `f`, the index into `leg_masks` corresponding to
    /// the eligible leg dressed last in `f`.
    family_legs: Vec<usize>,
    /// Exact rational conjugation sign (`+1` real, `-1` purely imaginary, `0`
    /// zero) for every `(seed_key, column)` pair.
    seed_signs: Vec<i8>,
    /// Set `true` exclusively by `certify_capabilities` after the loop and Born
    /// proof stages pass.
    certified: bool,
}

impl ParityScheme {
    /// The structurally live Born rows.
    pub fn live_born_rows(&self) -> &[bool] {
        &self.live_born_rows
    }

    pub fn born_rows(&self) -> &[bool] {
        &self.born_rows
    }

    pub fn ct_half_rows(&self) -> &[bool] {
        &self.ct_half_rows
    }

    pub fn leg_masks(&self) -> &[Vec<bool>] {
        &self.leg_masks
    }

    pub fn family_legs(&self) -> &[usize] {
        &self.family_legs
    }

    pub fn is_certified(&self) -> bool {
        self.certified
    }
}

/// Algebraically required complex phase of one counterterm coupling slot at
/// runtime (`μ_R` enters counterterms strictly linearly through these slots):
/// - `Zero`: coupling must be identically `0 + 0i` (asymmetric CT closure).
/// - `Real`: coupling must be strictly real (`im == 0.0`).
/// - `Imag`: coupling must be strictly imaginary (`re == 0.0`).
/// - `Any`: slot contributes identically zero to every CT closure and field
///   insertion (any finite complex value is safe).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtSlotPhase {
    Zero,
    Real,
    Imag,
    Any,
}

/// Verify that every point's counterterm couplings in a runtime batch satisfy
/// the algebraically proven per-slot phase constraints with exact zero checks.
pub fn ct_couplings_match_phases(
    ct_couplings: &[Vec<Complex<f64>>],
    phases: &[CtSlotPhase],
) -> bool {
    for pt in ct_couplings {
        if pt.len() != phases.len() {
            return false;
        }
        for (c, &phase) in pt.iter().zip(phases) {
            if !c.re.is_finite() || !c.im.is_finite() {
                return false;
            }
            match phase {
                CtSlotPhase::Zero => {
                    if c.re != 0.0 || c.im != 0.0 {
                        return false;
                    }
                }
                CtSlotPhase::Real => {
                    if c.im != 0.0 {
                        return false;
                    }
                }
                CtSlotPhase::Imag => {
                    if c.re != 0.0 {
                        return false;
                    }
                }
                CtSlotPhase::Any => {}
            }
        }
    }
    true
}

/// Exact snapshot of every proof-relevant non-counterterm bound parameter value
/// verified by [`certify_capabilities`]. Checked bit-for-bit on every point of
/// every runtime batch (including cache hits and mixed-scale batches) so
/// omitted or malformed `scale_outputs` metadata can never leak an uncertified
/// model change. Of the tree program's per-point model values it pins those
/// the Born kernels read ([`model_reads`], the only ones the proofs read):
/// the others (the scale itself, running counterterm couplings) differ
/// between points of one binding without touching the certificate, so a
/// point's verdict never depends on the scales of the points beside it. The
/// counterterm program's model values are a separate snapshot
/// ([`CtHalving::Certified`]): they only gate counterterm halving.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedBoundSnapshot {
    constants: Vec<(u64, u64)>,
    couplings: Vec<(u64, u64)>,
    model: PinnedModel,
    masses: BTreeMap<i32, Rational>,
    derived_masses: Vec<(i32, u64)>,
    plan_masses: Vec<Rational>,
    /// The complex-mass scheme's imaginary parts: empty, or every one
    /// exactly zero (a real binding of a complex-mass program).
    masses_imaginary: Vec<Rational>,
    leg_masses: Vec<Option<Rational>>,
    photon_scale: Option<u64>,
}

/// The model values a proof read as exact constants: per pinned entry its
/// index and bit pattern, and the row width. Every point's row must have
/// that width and those bits; the other entries are free.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedModel {
    width: usize,
    entries: Vec<(usize, u64)>,
}

impl PinnedModel {
    /// The entries `pinned` of `row` (finite values only).
    fn of(row: &[f64], pinned: &[usize]) -> Option<Self> {
        let entries = pinned
            .iter()
            .map(|&i| {
                let v = *row.get(i)?;
                v.is_finite().then(|| (i, v.to_bits()))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            width: row.len(),
            entries,
        })
    }

    /// Whether every per-point row carries the pinned values.
    fn matches(&self, rows: &[Vec<f64>]) -> bool {
        rows.iter().all(|row| {
            row.len() == self.width && self.entries.iter().all(|&(i, b)| row[i].to_bits() == b)
        })
    }
}

/// The bit patterns of the entries `pinned` shared by every row of `rows`
/// (None: an entry missing, or differing between two rows).
fn shared_bits(rows: &[Vec<f64>], pinned: &[usize], out: &mut Vec<u64>) -> Option<()> {
    let first = rows.first();
    for &i in pinned {
        let bits = first?.get(i)?.to_bits();
        if rows[1..]
            .iter()
            .any(|row| row.get(i).map(|v| v.to_bits()) != Some(bits))
        {
            return None;
        }
        out.push(bits);
    }
    Some(())
}

/// Whether a binding's complex-mass imaginary parts are absent or exactly
/// zero (exact rationals: a rounded binary64 zero never stands in for one).
fn masses_imaginary_real(bound: &BoundParameters<f64>) -> bool {
    bound.masses_imaginary.iter().all(Rational::is_zero)
}

impl CertifiedBoundSnapshot {
    /// The snapshot of `bound`, pinning the tree model entries `reads`
    /// ([`model_reads`] of the Born interactions).
    fn from_bound(bound: &BoundParameters<f64>, reads: &[usize]) -> Option<Self> {
        if !masses_imaginary_real(bound) || bound.trees.model.is_empty() {
            return None;
        }
        let encode_cplx = |slice: &[Complex<f64>]| -> Option<Vec<(u64, u64)>> {
            slice
                .iter()
                .map(|z| {
                    if z.re.is_finite() && z.im.is_finite() {
                        Some((z.re.to_bits(), z.im.to_bits()))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let constants = encode_cplx(&bound.constants)?;
        let couplings = encode_cplx(&bound.trees.couplings)?;
        let model = PinnedModel::of(&bound.trees.model[0], reads)?;
        let derived_masses = bound
            .trees
            .derived_masses
            .iter()
            .map(|(&pdg, &m)| {
                if m.is_finite() {
                    Some((pdg, m.to_bits()))
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let photon_scale = match bound.trees.photon_scales.first() {
            Some(&s) => {
                if s.is_finite() && s > 0.0 {
                    Some(s.to_bits())
                } else {
                    return None;
                }
            }
            None => None,
        };
        let snap = Self {
            constants,
            couplings,
            model,
            masses: bound.trees.masses.clone(),
            derived_masses,
            plan_masses: bound.masses.clone(),
            masses_imaginary: bound.masses_imaginary.clone(),
            leg_masses: bound.leg_masses.clone(),
            photon_scale,
        };
        if snap.matches_non_ct(bound) {
            Some(snap)
        } else {
            None
        }
    }

    fn matches_non_ct(&self, bound: &BoundParameters<f64>) -> bool {
        if !masses_imaginary_real(bound) || bound.trees.model.is_empty() {
            return false;
        }
        let cplx_eq = |slice: &[Complex<f64>], expected: &[(u64, u64)]| {
            slice.len() == expected.len()
                && slice
                    .iter()
                    .zip(expected)
                    .all(|(z, &(rb, ib))| z.re.to_bits() == rb && z.im.to_bits() == ib)
        };
        if !cplx_eq(&bound.constants, &self.constants)
            || !cplx_eq(&bound.trees.couplings, &self.couplings)
            || bound.trees.masses != self.masses
            || bound.masses != self.plan_masses
            || bound.masses_imaginary != self.masses_imaginary
            || bound.leg_masses != self.leg_masses
        {
            return false;
        }
        if bound.trees.derived_masses.len() != self.derived_masses.len()
            || !bound
                .trees
                .derived_masses
                .iter()
                .zip(&self.derived_masses)
                .all(|((&pdg, &m), &(epdg, eb))| pdg == epdg && m.to_bits() == eb)
        {
            return false;
        }
        if !self.model.matches(&bound.trees.model) {
            return false;
        }
        match self.photon_scale {
            None => {
                if !bound.trees.photon_scales.is_empty() {
                    return false;
                }
            }
            Some(bits) => {
                if bound.trees.photon_scales.is_empty()
                    || !bound
                        .trees
                        .photon_scales
                        .iter()
                        .all(|&s| s.to_bits() == bits)
                {
                    return false;
                }
            }
        }
        true
    }
}

/// Verify that every point's non-counterterm bound parameters match the
/// certified snapshot bit-for-bit (the loop folding and Born-square halving
/// it certifies then hold for the batch).
pub fn bound_matches_certificate(
    bound: &BoundParameters<f64>,
    snapshot: &CertifiedBoundSnapshot,
) -> bool {
    snapshot.matches_non_ct(bound)
}

/// Whether counterterm halving was proven for a binding
/// ([`certify_capabilities`]), independently of the loop and Born proofs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CtHalving {
    /// The program has no counterterm closure (nothing to halve).
    Absent,
    /// Proven: the per-slot coupling phases every point's counterterm
    /// couplings must satisfy and the counterterm program's model values
    /// the proof read as constants (its scale-dependent entries are free
    /// variables of the proof; no entry without a counterterm tree program)
    /// every point must take.
    Certified {
        phases: Vec<CtSlotPhase>,
        model: PinnedModel,
    },
    /// Not proven (a failed or exhausted proof, a non-real interference
    /// metric, scale-reading branch guards): counterterms run on every row.
    Uncertified,
}

impl CtHalving {
    /// Whether a batch's counterterm values satisfy the proof: its couplings
    /// the slot phases and its counterterm model values the snapshot, at
    /// every point.
    pub fn holds_for(&self, bound: &BoundParameters<f64>) -> bool {
        match self {
            CtHalving::Certified { phases, model } => {
                ct_couplings_match_phases(&bound.trees.counterterm_couplings, phases)
                    && model.matches(&bound.trees.counterterm_model)
            }
            // Nothing to halve: the counterterm outputs are absent.
            CtHalving::Absent => true,
            CtHalving::Uncertified => false,
        }
    }
}

/// The independently proven parity capabilities of one binding
/// ([`certify_capabilities`]): the loop folding and Born-square halving of a
/// certified scheme, and counterterm halving when separately proven (an
/// uncertified or scale-dependent counterterm never withdraws the others).
pub struct ParityCapabilities {
    /// The certified scheme: families folded to their leg halves, the Born
    /// law and the Born squares on `ct_half_rows`.
    pub scheme: ParityScheme,
    /// The shared (non-counterterm) values the proofs read.
    pub snapshot: CertifiedBoundSnapshot,
    pub counterterms: CtHalving,
    /// Born partner reconstruction, when its ordered proof holds
    /// ([`certify_born_partners`]): the Born closures run one row per pair.
    pub born_partners: Option<BornPartners>,
}

/// Cached outcome of parity certification for one external parameter binding.
#[derive(Clone)]
pub enum ParityVerdict {
    /// Algebraically certified parity-symmetric loop families and Born law
    /// ([`ParityCertified`]).
    Certified(Arc<ParityCertified>),
    /// Certified dressed-row partners of an amplitude-mode (loop-induced)
    /// plan ([`InducedCertified`]: `DressHalving`).
    Induced(Arc<InducedCertified>),
    /// Not parity-symmetric (or structurally ineligible) for this binding.
    NotSymmetric,
}

/// A certified binding's proofs and the liveness each execution mode runs:
/// prune each family `f` to `scheme.leg_masks[scheme.family_legs[f]]`, fold
/// numerators to `2i * Im(N_f(q; H_1(f)))`, square the Born amplitudes on
/// `scheme.ct_half_rows` (doubled) and, where [`CtHalving::holds_for`] the
/// batch, run the counterterms there too (doubled), else on every row.
pub struct ParityCertified {
    pub scheme: Arc<ParityScheme>,
    pub snapshot: CertifiedBoundSnapshot,
    pub counterterms: CtHalving,
    /// Born partner reconstruction (the tree liveness below runs it).
    pub born_partners: Option<Arc<BornPartners>>,
    /// The tree liveness with halved counterterms (when certified).
    ct_halved: Option<Arc<TreeRows>>,
    /// The tree liveness with counterterms on every row, formed on first use.
    ct_whole: std::sync::OnceLock<Option<Arc<TreeRows>>>,
}

/// What one call's certified parity execution ran on a parity half
/// ([`select_parity`]): each output halved is doubled once
/// ([`ParityExecution::double`]); reconstructed Born rows are complete
/// amplitudes and are never doubled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParityExecution {
    /// `|A0|²` ran on the parity half.
    pub born_square_halved: bool,
    /// The counterterm outputs ran on the parity half.
    pub counterterms_halved: bool,
    /// The Born root closures ran one row per pair, the partners
    /// reconstructed (`BornPartners`).
    pub born_reconstructed: bool,
}

impl ParityExecution {
    /// Double what ran on the parity half (each once).
    pub fn double<T: FloatLike>(
        &self,
        born_squared: &mut Option<Vec<Vec<T>>>,
        counterterms: &mut Option<Vec<Vec<T>>>,
    ) {
        if self.born_square_halved {
            double_real_table(born_squared);
        }
        if self.counterterms_halved {
            double_real_table(counterterms);
        }
    }
}

/// One call's certified parity execution ([`select_parity`]).
pub struct ParitySelection {
    /// The families pruned to their parity halves (numerators folded).
    pub live: Arc<super::plan::LiveRows>,
    /// The tree liveness: Born closures on what the families and the
    /// counterterms read (one row per pair with Born reconstruction),
    /// `|A0|²` on the parity half.
    pub tree_rows: Arc<TreeRows>,
    /// What ran halved or reconstructed.
    pub execution: ParityExecution,
}

impl ParitySelection {
    /// [`ParityExecution::double`] of this call.
    pub fn double<T: FloatLike>(
        &self,
        born_squared: &mut Option<Vec<Vec<T>>>,
        counterterms: &mut Option<Vec<Vec<T>>>,
    ) {
        self.execution.double(born_squared, counterterms);
    }
}

/// The certified parity execution of an inclusive schedule-B call on binary64
/// bound parameters `bound` of the external values `values` (the one policy of
/// the native and Python runtimes): the cached verdict of the binding
/// signature ([`ParityCache::signature`]: a point's verdict is the one it
/// gets alone; else certified now, on the executor's pool, and cached), then
/// the batch's checks
/// (every point's shared values against the proofs' snapshot; counterterm
/// halving where its own proof holds for the batch). None: run the call
/// without parity halving.
pub fn select_parity(
    executor: &crate::loop_execution::v2::V2Executor,
    trees: &TreeProgram,
    cache: &ParityCache,
    values: &[Rational],
    bound: &BoundParameters<f64>,
    schedule: crate::loop_execution::v2::Schedule,
) -> RusticolResult<Option<ParitySelection>> {
    if schedule != crate::loop_execution::v2::Schedule::B {
        return Ok(None);
    }
    let Some(signature) = cache.signature(trees, bound) else {
        return Ok(None);
    };
    let verdict = match cache.get(values, &signature) {
        Some(verdict) => verdict,
        None => {
            let verdict = executor.install(|| certify_verdict(executor, trees, bound, schedule))?;
            cache.set(values.to_vec(), signature, verdict.clone());
            verdict
        }
    };
    let ParityVerdict::Certified(certified) = verdict else {
        return Ok(None);
    };
    if !bound_matches_certificate(bound, &certified.snapshot) {
        return Ok(None);
    }
    let Some(live) = executor.live_rows_parity_scheme(&certified.scheme, schedule)? else {
        return Ok(None);
    };
    let halved = certified.counterterms.holds_for(bound);
    let tree_rows = match (&certified.ct_halved, halved) {
        (Some(rows), true) => Some(rows.clone()),
        _ => certified
            .ct_whole
            .get_or_init(|| {
                trees
                    .live_rows_parity_split(
                        executor.plan(),
                        &live,
                        &certified.scheme,
                        false,
                        certified.born_partners.as_ref(),
                    )
                    .map(Arc::new)
            })
            .clone(),
    };
    Ok(tree_rows.map(|tree_rows| {
        let execution = ParityExecution {
            born_square_halved: true,
            counterterms_halved: halved && certified.ct_halved.is_some(),
            born_reconstructed: tree_rows.reconstructs_born(),
        };
        ParitySelection {
            live,
            tree_rows,
            execution,
        }
    }))
}

/// A loop-induced binding's dressed-row partner certificate
/// ([`certify_induced`]) and the shared values its proofs read.
pub struct InducedCertified {
    pub partners: Arc<InducedPartners>,
    pub snapshot: CertifiedBoundSnapshot,
}

/// The certified `DressHalving` execution of a loop-induced call on binary64
/// bound parameters `bound` of the external values `values` (the one policy
/// of the native and Python runtimes): the cached verdict of the binding
/// signature ([`ParityCache::signature`]: a point's verdict is the one it
/// gets alone; else certified now, on the executor's pool, and cached), then
/// the batch's check of every point's shared values against the proofs'
/// snapshot, and the executor's liveness dressing the representative rows
/// only ([`LiveRows::induced`](super::plan::LiveRows::induced): the partner
/// columns are reconstructed exactly before the reduction). None: run the
/// call on every row (another schedule, an uncertified binding, or a batch
/// outside the proof). Counterterm kets always run on every row.
pub fn select_induced(
    executor: &crate::loop_execution::v2::V2Executor,
    trees: &TreeProgram,
    cache: &ParityCache,
    values: &[Rational],
    bound: &BoundParameters<f64>,
    schedule: crate::loop_execution::v2::Schedule,
) -> RusticolResult<Option<Arc<super::plan::LiveRows>>> {
    if schedule != crate::loop_execution::v2::Schedule::B || !executor.plan().amplitude {
        return Ok(None);
    }
    let Some(signature) = cache.signature(trees, bound) else {
        return Ok(None);
    };
    let verdict = match cache.get(values, &signature) {
        Some(verdict) => verdict,
        None => {
            let certified = executor.install(|| certify_induced(executor.plan(), trees, bound))?;
            let verdict = match certified {
                Some((partners, snapshot)) => ParityVerdict::Induced(Arc::new(InducedCertified {
                    partners: Arc::new(partners),
                    snapshot,
                })),
                None => ParityVerdict::NotSymmetric,
            };
            cache.set(values.to_vec(), signature, verdict.clone());
            verdict
        }
    };
    let ParityVerdict::Induced(certified) = verdict else {
        return Ok(None);
    };
    if !bound_matches_certificate(bound, &certified.snapshot) {
        return Ok(None);
    }
    executor.live_rows_induced(&certified.partners, schedule)
}

/// Certify a binding ([`certify_capabilities`]) and form its liveness.
fn certify_verdict(
    executor: &crate::loop_execution::v2::V2Executor,
    trees: &TreeProgram,
    bound: &BoundParameters<f64>,
    schedule: crate::loop_execution::v2::Schedule,
) -> RusticolResult<ParityVerdict> {
    let Some(caps) = certify_capabilities(executor.plan(), trees, bound)? else {
        return Ok(ParityVerdict::NotSymmetric);
    };
    let scheme = Arc::new(caps.scheme);
    let born_partners = caps.born_partners.map(Arc::new);
    let Some(live) = executor.live_rows_parity_scheme(&scheme, schedule)? else {
        return Ok(ParityVerdict::NotSymmetric);
    };
    let ct_halved = match caps.counterterms {
        CtHalving::Certified { .. } | CtHalving::Absent => trees
            .live_rows_parity_split(
                executor.plan(),
                &live,
                &scheme,
                true,
                born_partners.as_ref(),
            )
            .map(Arc::new),
        CtHalving::Uncertified => None,
    };
    let ct_whole = std::sync::OnceLock::new();
    if ct_halved.is_none() {
        // The liveness every batch of this binding runs: refuse the verdict
        // now when it cannot be formed.
        let whole = trees
            .live_rows_parity_split(
                executor.plan(),
                &live,
                &scheme,
                false,
                born_partners.as_ref(),
            )
            .map(Arc::new);
        if whole.is_none() {
            return Ok(ParityVerdict::NotSymmetric);
        }
        let _ = ct_whole.set(whole);
    }
    Ok(ParityVerdict::Certified(Arc::new(ParityCertified {
        scheme,
        snapshot: caps.snapshot,
        counterterms: caps.counterterms,
        born_partners,
        ct_halved,
        ct_whole,
    })))
}

/// The model entries a binding's certificates read as exact constants, per
/// point: the Born kernels' (tree model rows) and the counterterm kernels'
/// that do not depend on the scale (counterterm model rows).
struct PinnedReads {
    born: Vec<usize>,
    counterterms: Vec<usize>,
}

/// Thread-safe cache of the parity verdict of the latest binding signature:
/// the external parameter values and the bit patterns of the model entries
/// the certificates pin ([`ParityCache::signature`]). A verdict is a
/// function of that key only, so every point of a binding gets the verdict
/// it gets alone, whatever the call order or the other points of its batch.
#[derive(Default)]
pub struct ParityCache {
    /// The pinned entries of the cache's tree program (formed once).
    reads: std::sync::OnceLock<Option<PinnedReads>>,
    state: Mutex<Option<(Vec<Rational>, Vec<u64>, ParityVerdict)>>,
}

impl ParityCache {
    /// The binding signature of a batch of `trees` bound in `bound`: the
    /// bit patterns of the pinned model entries, which every point must
    /// share (they do not depend on the scale). None when two points differ
    /// in one (the batch then runs without parity halving) or the program
    /// is not one a certificate reads.
    pub fn signature(&self, trees: &TreeProgram, bound: &BoundParameters<f64>) -> Option<Vec<u64>> {
        let reads = self
            .reads
            .get_or_init(|| {
                Some(PinnedReads {
                    born: model_reads(&trees.interactions)?,
                    counterterms: counterterm_model_terms(trees)
                        .map(|(_, pinned)| pinned)
                        .unwrap_or_default(),
                })
            })
            .as_ref()?;
        let mut bits = Vec::with_capacity(reads.born.len() + reads.counterterms.len());
        shared_bits(&bound.trees.model, &reads.born, &mut bits)?;
        if !reads.counterterms.is_empty() {
            shared_bits(
                &bound.trees.counterterm_model,
                &reads.counterterms,
                &mut bits,
            )?;
        }
        Some(bits)
    }

    pub fn get(&self, values: &[Rational], signature: &[u64]) -> Option<ParityVerdict> {
        self.state.lock().ok().and_then(|guard| {
            guard
                .as_ref()
                .filter(|(cached, bits, _)| cached.as_slice() == values && bits == signature)
                .map(|(_, _, verdict)| verdict.clone())
        })
    }

    pub fn set(&self, values: Vec<Rational>, signature: Vec<u64>, verdict: ParityVerdict) {
        if let Ok(mut guard) = self.state.lock() {
            *guard = Some((values, signature, verdict));
        }
    }
}

// ------------------------------------------------------------ exact arithmetic

/// Exact Gaussian unit `g ∈ {+1, -1, +i, -i}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum GaussUnit {
    PosOne,
    NegOne,
    PosI,
    NegI,
}

impl GaussUnit {
    const ALL: [Self; 4] = [Self::PosOne, Self::NegOne, Self::PosI, Self::NegI];

    #[inline]
    fn from_sign(s: i8) -> Self {
        if s < 0 { Self::NegOne } else { Self::PosOne }
    }

    #[inline]
    fn from_exact_phase(p: [f64; 2]) -> Option<Self> {
        match (p[0], p[1]) {
            (1.0, 0.0) => Some(Self::PosOne),
            (-1.0, 0.0) => Some(Self::NegOne),
            (0.0, 1.0) => Some(Self::PosI),
            (0.0, -1.0) => Some(Self::NegI),
            _ => None,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        use GaussUnit::*;
        match (self, rhs) {
            (PosOne, x) | (x, PosOne) => x,
            (NegOne, NegOne) => PosOne,
            (NegOne, PosI) | (PosI, NegOne) => NegI,
            (NegOne, NegI) | (NegI, NegOne) => PosI,
            (PosI, PosI) | (NegI, NegI) => NegOne,
            (PosI, NegI) | (NegI, PosI) => PosOne,
        }
    }

    #[inline]
    fn conj(self) -> Self {
        match self {
            Self::PosOne => Self::PosOne,
            Self::NegOne => Self::NegOne,
            Self::PosI => Self::NegI,
            Self::NegI => Self::PosI,
        }
    }

    #[inline]
    fn scale_cplx(self, z: &[Rational; 2]) -> [Rational; 2] {
        match self {
            Self::PosOne => [z[0].clone(), z[1].clone()],
            Self::NegOne => [-z[0].clone(), -z[1].clone()],
            Self::PosI => [-z[1].clone(), z[0].clone()],
            Self::NegI => [z[1].clone(), -z[0].clone()],
        }
    }
}

/// Allocation-free `g.scale_cplx(z) == w`.
#[inline]
fn gauss_scaled_eq(g: GaussUnit, z: &[Rational; 2], w: &[Rational; 2]) -> bool {
    let neg_eq = |a: &Rational, b: &Rational| -> bool { -a.clone() == *b };
    match g {
        GaussUnit::PosOne => z[0] == w[0] && z[1] == w[1],
        GaussUnit::NegOne => neg_eq(&z[0], &w[0]) && neg_eq(&z[1], &w[1]),
        GaussUnit::PosI => neg_eq(&z[1], &w[0]) && z[0] == w[1],
        GaussUnit::NegI => z[1] == w[0] && neg_eq(&z[0], &w[1]),
    }
}

#[inline]
fn check_rat(r: &Rational) -> Option<()> {
    if r.numerator().significant_bits() <= MAX_COEFF_BITS
        && r.denominator().significant_bits() <= MAX_COEFF_BITS
    {
        Some(())
    } else {
        None
    }
}

#[inline]
fn check_cr(z: &[Rational; 2]) -> Option<()> {
    check_rat(&z[0])?;
    check_rat(&z[1])
}

#[inline]
fn cr_is_zero(z: &[Rational; 2]) -> bool {
    z[0].is_zero() && z[1].is_zero()
}

#[inline]
fn cr_conj(z: &[Rational; 2]) -> [Rational; 2] {
    [z[0].clone(), -z[1].clone()]
}

#[inline]
fn cr_add_checked(a: &[Rational; 2], b: &[Rational; 2]) -> Option<[Rational; 2]> {
    let out = [&a[0] + &b[0], &a[1] + &b[1]];
    check_cr(&out)?;
    Some(out)
}

#[inline]
fn cr_mul_checked(a: &[Rational; 2], b: &[Rational; 2]) -> Option<[Rational; 2]> {
    let out = [
        &(&a[0] * &b[0]) - &(&a[1] * &b[1]),
        &(&a[0] * &b[1]) + &(&a[1] * &b[0]),
    ];
    check_cr(&out)?;
    Some(out)
}

/// Exact rational L1 magnitude `|re| + |im|` (for cancellation checks).
#[inline]
fn cr_l1(z: &[Rational; 2]) -> Rational {
    &z[0].abs() + &z[1].abs()
}

/// Bounded exact integer square root (`r >= 0` with `r * r == n`), returning
/// `None` if `n < 0`, `n` is not a perfect square, or `n` exceeds `MAX_SQRT_BITS`.
fn exact_int_sqrt(n: &Integer) -> Option<Integer> {
    if n.is_negative() || n.significant_bits() > MAX_SQRT_BITS {
        return None;
    }
    if n.is_zero() {
        return Some(Integer::from(0));
    }
    if n.is_one() {
        return Some(Integer::from(1));
    }
    let two = Integer::from(2);
    let hi_bits = n.significant_bits().div_ceil(2);
    let mut lo = Integer::from(1);
    let mut hi = two.pow(hi_bits);
    while lo <= hi {
        let (mid, _) = (&lo + &hi).quot_rem(&two);
        let sq = &mid * &mid;
        if sq == *n {
            return Some(mid);
        }
        if sq < *n {
            lo = &mid + &Integer::from(1);
        } else {
            hi = &mid - &Integer::from(1);
        }
    }
    None
}

/// Conjugation sign `s ∈ {+1, -1}` if `z` is strictly pure real (`+1`) or
/// strictly pure imaginary (`-1`), `Some(0)` if zero, `None` if mixed.
#[inline]
fn cr_conj_sign(z: &[Rational; 2]) -> Option<i8> {
    match (z[0].is_zero(), z[1].is_zero()) {
        (true, true) => Some(0),
        (false, true) => Some(1),
        (true, false) => Some(-1),
        (false, false) => None,
    }
}

/// Convert a finite binary64 complex constant into an exact `Q[i]` value.
fn exact_cplx_from_f64(z: &Complex<f64>) -> Option<[Rational; 2]> {
    if !z.re.is_finite() || !z.im.is_finite() {
        return None;
    }
    let out = [
        Rational::try_from(z.re).ok()?,
        Rational::try_from(z.im).ok()?,
    ];
    check_cr(&out)?;
    Some(out)
}

/// Exact Gaussian-unit ratio `b / conj(a)` for non-zero exact rational complex
/// numbers `a, b` with equal magnitude and pure phase ratio (`∈ {±1, ±i}`).
fn exact_conj_unit_ratio(a: &[Rational; 2], b: &[Rational; 2]) -> Option<GaussUnit> {
    if cr_is_zero(a) || cr_is_zero(b) {
        return None;
    }
    let ac = cr_conj(a);
    GaussUnit::ALL
        .into_iter()
        .find(|&g| g.scale_cplx(&ac) == *b)
}

/// Typed, collision-free symbolic indeterminate ID with explicit disjoint
/// 3-bit namespace tags (payload in the lower 29 bits; every constructor checks
/// exact bounds before encoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SymVar(u32);

const SYM_TAG_SHIFT: u32 = 29;
const SYM_TAG_MASK: u32 = 0b111 << SYM_TAG_SHIFT;
const SYM_PAYLOAD_MASK: u32 = (1u32 << SYM_TAG_SHIFT) - 1;
const SYM_TAG_LOOP_Q: u32 = 0 << SYM_TAG_SHIFT;
const SYM_TAG_SHIFT_P: u32 = 1 << SYM_TAG_SHIFT;
const SYM_TAG_SQRT_PRIME: u32 = 2 << SYM_TAG_SHIFT;
const SYM_TAG_EXT_MOM: u32 = 3 << SYM_TAG_SHIFT;
const SYM_TAG_SLOT: u32 = 4 << SYM_TAG_SHIFT;
const SYM_TAG_KERNEL_ARG: u32 = 5 << SYM_TAG_SHIFT;
/// A model entry a proof keeps symbolic: a free real variable (its value
/// depends on the renormalisation scale, so the proof must hold for every
/// real value).
const SYM_TAG_MODEL: u32 = 6 << SYM_TAG_SHIFT;

/// Small primes whose square roots are represented canonically in
/// `Q[i][√2, √3, √5, √7]` (Besicovitch's theorem guarantees unique canonical
/// representation once every `v_p^2` is reduced to `p` in [`ExactPoly::mul`]).
const SQRT_PRIMES: [i64; 4] = [2, 3, 5, 7];

impl SymVar {
    #[inline]
    fn loop_q(mu: usize) -> Option<Self> {
        (mu < 4).then_some(Self(SYM_TAG_LOOP_Q | mu as u32))
    }

    #[inline]
    fn shift_p(mu: usize) -> Option<Self> {
        (mu < 4).then_some(Self(SYM_TAG_SHIFT_P | mu as u32))
    }

    #[inline]
    fn sqrt_prime(idx: usize) -> Option<Self> {
        (idx < SQRT_PRIMES.len()).then_some(Self(SYM_TAG_SQRT_PRIME | idx as u32))
    }

    #[inline]
    fn ext_mom(mask_id: usize, mu: usize) -> Option<Self> {
        if mu >= 4 || mask_id >= (1usize << 27) {
            return None;
        }
        Some(Self(
            SYM_TAG_EXT_MOM | ((mask_id as u32) << 2) | (mu as u32),
        ))
    }

    #[inline]
    fn slot(slot_id: usize, comp: usize) -> Option<Self> {
        if comp >= 16 || slot_id >= (1usize << 25) {
            return None;
        }
        Some(Self(SYM_TAG_SLOT | ((slot_id as u32) << 4) | (comp as u32)))
    }

    #[inline]
    fn model(idx: usize) -> Option<Self> {
        if idx >= (1usize << 29) {
            return None;
        }
        Some(Self(SYM_TAG_MODEL | (idx as u32)))
    }

    #[inline]
    fn kernel_arg(idx: usize) -> Option<Self> {
        if idx >= (1usize << 29) {
            return None;
        }
        Some(Self(SYM_TAG_KERNEL_ARG | (idx as u32)))
    }

    #[inline]
    fn sqrt_prime_val(self) -> Option<i64> {
        if (self.0 & SYM_TAG_MASK) == SYM_TAG_SQRT_PRIME {
            SQRT_PRIMES
                .get((self.0 & SYM_PAYLOAD_MASK) as usize)
                .copied()
        } else {
            None
        }
    }
}

/// Sparse exact multivariate polynomial over `Q[i][√2, √3, √5, √7]`, with
/// sorted `(SymVar, exp)` monomials, canonical zero elimination, and strict
/// term, degree, and coefficient bit-length budgets.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExactPoly {
    terms: BTreeMap<Vec<(SymVar, u16)>, [Rational; 2]>,
}

impl ExactPoly {
    fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    fn one() -> Self {
        Self::from_const([Rational::from(1), Rational::from(0)])
    }

    fn from_const(c: [Rational; 2]) -> Self {
        let mut terms = BTreeMap::new();
        if !cr_is_zero(&c) {
            terms.insert(Vec::new(), c);
        }
        Self { terms }
    }

    fn from_const_checked(c: [Rational; 2]) -> Option<Self> {
        check_cr(&c)?;
        Some(Self::from_const(c))
    }

    fn var(v: SymVar) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(vec![(v, 1)], [Rational::from(1), Rational::from(0)]);
        Self { terms }
    }

    fn signed_var(v: SymVar, sign: i8) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(
            vec![(v, 1)],
            [Rational::from(i64::from(sign)), Rational::from(0)],
        );
        Self { terms }
    }

    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    #[cfg(test)]
    fn conj_coeffs(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(m, c)| (m.clone(), cr_conj(c)))
                .collect(),
        }
    }

    fn scale_gauss(&self, g: GaussUnit) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(m, c)| (m.clone(), g.scale_cplx(c)))
                .collect(),
        }
    }

    fn scale_const_checked(&self, c: &[Rational; 2]) -> Option<Self> {
        check_cr(c)?;
        if cr_is_zero(c) {
            return Some(Self::zero());
        }
        let mut terms = BTreeMap::new();
        for (m, v) in &self.terms {
            let p = cr_mul_checked(v, c)?;
            if !cr_is_zero(&p) {
                terms.insert(m.clone(), p);
            }
        }
        Some(Self { terms })
    }

    fn add_assign_term(&mut self, mono: Vec<(SymVar, u16)>, coeff: [Rational; 2]) -> Option<()> {
        check_cr(&coeff)?;
        if cr_is_zero(&coeff) {
            return Some(());
        }
        if let Some(slot) = self.terms.get_mut(&mono) {
            let next = cr_add_checked(slot, &coeff)?;
            if cr_is_zero(&next) {
                self.terms.remove(&mono);
            } else {
                *slot = next;
            }
            return Some(());
        }
        if self.terms.len() >= MAX_POLY_TERMS {
            return None;
        }
        self.terms.insert(mono, coeff);
        Some(())
    }

    fn add(&self, other: &Self) -> Option<Self> {
        let mut out = self.clone();
        out.add_assign(other)?;
        Some(out)
    }

    /// In-place `self += other`, term by term in `other`'s order: the same
    /// canonical result and the same budget refusals as [`Self::add`], without
    /// cloning `self`. On refusal `self` is left partially updated, so callers
    /// must propagate the refusal.
    fn add_assign(&mut self, other: &Self) -> Option<()> {
        for (m, c) in &other.terms {
            self.add_assign_term(m.clone(), c.clone())?;
        }
        Some(())
    }

    /// Allocation-free `self.scale_gauss(g) == *other`.
    fn equals_scaled(&self, g: GaussUnit, other: &Self) -> bool {
        self.terms.len() == other.terms.len()
            && self
                .terms
                .iter()
                .zip(&other.terms)
                .all(|((m1, c1), (m2, c2))| m1 == m2 && gauss_scaled_eq(g, c1, c2))
    }

    #[cfg(test)]
    fn sub(&self, other: &Self) -> Option<Self> {
        let mut out = self.clone();
        for (m, c) in &other.terms {
            out.add_assign_term(m.clone(), [-c[0].clone(), -c[1].clone()])?;
        }
        Some(out)
    }

    fn mul(&self, other: &Self) -> Option<Self> {
        if self.is_zero() || other.is_zero() {
            return Some(Self::zero());
        }
        if self.terms.len().checked_mul(other.terms.len())? > MAX_KERNEL_EVAL_OPS {
            return None;
        }
        let mut out = Self::zero();
        for (m1, c1) in &self.terms {
            for (m2, c2) in &other.terms {
                let mut merged = Vec::with_capacity(m1.len() + m2.len());
                let mut coeff = cr_mul_checked(c1, c2)?;
                let (mut i, mut j) = (0, 0);
                let mut deg = 0u32;
                let mut push_factor =
                    |v: SymVar, e: u16, deg: &mut u32, coeff: &mut [Rational; 2]| -> Option<()> {
                        if let Some(p) = v.sqrt_prime_val() {
                            let pairs = e / 2;
                            if pairs > 0 {
                                let scale = Rational::from(p).pow(u64::from(pairs));
                                check_rat(&scale)?;
                                coeff[0] = &coeff[0] * &scale;
                                coeff[1] = &coeff[1] * &scale;
                                check_cr(coeff)?;
                            }
                            if e % 2 == 1 {
                                merged.push((v, 1));
                            }
                            return Some(());
                        }
                        *deg = deg.checked_add(u32::from(e))?;
                        if *deg > MAX_POLY_DEGREE {
                            return None;
                        }
                        merged.push((v, e));
                        Some(())
                    };
                while i < m1.len() && j < m2.len() {
                    if m1[i].0 < m2[j].0 {
                        push_factor(m1[i].0, m1[i].1, &mut deg, &mut coeff)?;
                        i += 1;
                    } else if m2[j].0 < m1[i].0 {
                        push_factor(m2[j].0, m2[j].1, &mut deg, &mut coeff)?;
                        j += 1;
                    } else {
                        let e = m1[i].1.checked_add(m2[j].1)?;
                        push_factor(m1[i].0, e, &mut deg, &mut coeff)?;
                        i += 1;
                        j += 1;
                    }
                }
                for &(v, e) in &m1[i..] {
                    push_factor(v, e, &mut deg, &mut coeff)?;
                }
                for &(v, e) in &m2[j..] {
                    push_factor(v, e, &mut deg, &mut coeff)?;
                }
                out.add_assign_term(merged, coeff)?;
            }
        }
        Some(out)
    }

    fn pow(&self, mut exp: u32) -> Option<Self> {
        if exp == 0 {
            return Some(Self::one());
        }
        if exp > MAX_POLY_DEGREE && self.terms.keys().any(|m| !m.is_empty()) {
            return None;
        }
        if exp > MAX_WEIGHT_POWER {
            return None;
        }
        let mut base = self.clone();
        let mut acc = Self::one();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base)?;
            }
        }
        Some(acc)
    }
}

/// Maximum cumulative exact monomial operations permitted during one symbolic
/// kernel evaluation (prevents repeated high-term squaring DoS).
const MAX_KERNEL_MONO_PRODUCTS: usize = 262_144;

/// Cumulative operation budget threaded through one symbolic kernel evaluation.
#[derive(Clone, Copy, Default)]
struct ExactBudget {
    ops: usize,
}

impl ExactBudget {
    fn charge(&mut self, n: usize) -> Option<()> {
        self.ops = self.ops.checked_add(n.max(1))?;
        (self.ops <= MAX_KERNEL_MONO_PRODUCTS).then_some(())
    }
}

/// Reject catastrophic per-monomial cancellation or absorption (`>= 16x` loss
/// or `>= 65536x` dynamic-range absorption on the same monomial) when adding
/// two nonzero polynomials `a + b`.
fn check_poly_add_no_cancel(a: &ExactPoly, b: &ExactPoly) -> bool {
    let cancel_limit = Rational::from(16);
    let absorb_limit = Rational::from(65_536);
    let (small, large) = if a.terms.len() <= b.terms.len() {
        (a, b)
    } else {
        (b, a)
    };
    for (m, c1) in &small.terms {
        let Some(c2) = large.terms.get(m) else {
            continue;
        };
        let l1 = cr_l1(c1);
        let l2 = cr_l1(c2);
        let Some(sum) = cr_add_checked(c1, c2) else {
            return false;
        };
        let ln = cr_l1(&sum);
        if ln.is_zero() {
            return false;
        }
        let l_sum = &l1 + &l2;
        if check_rat(&l_sum).is_none() || l_sum > &cancel_limit * &ln {
            return false;
        }
        if l1 > &absorb_limit * &l2 || l2 > &absorb_limit * &l1 {
            return false;
        }
    }
    true
}

/// Normalize a non-constant denominator polynomial by its first-term
/// coefficient so `2*x`, `-x`, and `i*x` map to the same canonical divisor `x`,
/// returning `Some(None)` for nonzero constants and `None` on zero/overflow.
fn canonical_nonconst_divisor(p: &ExactPoly) -> Option<Option<ExactPoly>> {
    if p.is_zero() {
        return None;
    }
    if p.terms.len() == 1 && p.terms.contains_key(&Vec::new()) {
        return Some(None);
    }
    let (_, lead) = p.terms.iter().next()?;
    let norm = &(&lead[0] * &lead[0]) + &(&lead[1] * &lead[1]);
    check_rat(&norm)?;
    if norm.is_zero() {
        return None;
    }
    let inv = [&lead[0] / &norm, -(&lead[1] / &norm)];
    check_cr(&inv)?;
    Some(Some(p.scale_const_checked(&inv)?))
}

impl ExactPoly {
    fn add_budget(&self, other: &Self, budget: &mut ExactBudget) -> Option<Self> {
        budget.charge(self.terms.len().saturating_add(other.terms.len()))?;
        self.add(other)
    }

    fn mul_budget(&self, other: &Self, budget: &mut ExactBudget) -> Option<Self> {
        if self.is_zero() || other.is_zero() {
            budget.charge(1)?;
            return Some(Self::zero());
        }
        budget.charge(self.terms.len().checked_mul(other.terms.len())?)?;
        self.mul(other)
    }

    fn pow_budget(&self, mut exp: u32, budget: &mut ExactBudget) -> Option<Self> {
        if exp == 0 {
            budget.charge(1)?;
            return Some(Self::one());
        }
        if exp > MAX_POLY_DEGREE {
            return None;
        }
        let mut base = self.clone();
        let mut acc = Self::one();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_budget(&base, budget)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul_budget(&base, budget)?;
            }
        }
        Some(acc)
    }
}

/// Exact rational function `num / den` over `Q[i][√2, √3, √5, √7]`.
#[derive(Clone, Debug)]
struct ExactFrac {
    num: ExactPoly,
    den: ExactPoly,
}

impl ExactFrac {
    fn zero() -> Self {
        Self {
            num: ExactPoly::zero(),
            den: ExactPoly::one(),
        }
    }

    fn from_poly(num: ExactPoly) -> Self {
        Self {
            num,
            den: ExactPoly::one(),
        }
    }

    fn from_const(c: [Rational; 2]) -> Option<Self> {
        Some(Self::from_poly(ExactPoly::from_const_checked(c)?))
    }

    fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    fn scale_const(&self, c: &[Rational; 2]) -> Option<Self> {
        check_cr(c)?;
        if cr_is_zero(c) {
            Some(Self::zero())
        } else {
            Some(Self {
                num: self.num.scale_const_checked(c)?,
                den: self.den.clone(),
            })
        }
    }

    fn scale_gauss(&self, g: GaussUnit) -> Self {
        Self {
            num: self.num.scale_gauss(g),
            den: self.den.clone(),
        }
    }

    /// If `self.den` is a single non-zero monomial containing only constant
    /// square-root variables (`SYM_TAG_SQRT_PRIME`), rationalize it into
    /// `self.num` so `self.den` remains `1` throughout polynomial + `√p` kernels.
    fn normalize_const_den(mut self) -> Option<Self> {
        if self.is_zero() || self.den.terms.len() != 1 {
            return Some(self);
        }
        let (mono, dc) = self.den.terms.iter().next()?;
        if !mono.iter().all(|&(v, _)| v.sqrt_prime_val().is_some()) {
            return Some(self);
        }
        let den_norm = &(&dc[0] * &dc[0]) + &(&dc[1] * &dc[1]);
        check_rat(&den_norm)?;
        if den_norm.is_zero() {
            return None;
        }
        // `1 / (dc * prod(√p_i)) = (conj(dc) / (|dc|^2 * prod(p_i))) * prod(√p_i)`.
        let mut p_prod = Rational::from(1);
        let mut sqrt_poly = ExactPoly::one();
        for &(v, e) in mono {
            let p = v.sqrt_prime_val()?;
            if e % 2 == 1 {
                p_prod = &p_prod * &Rational::from(p).pow(u64::from(e / 2 + 1));
                sqrt_poly = sqrt_poly.mul(&ExactPoly::var(v))?;
            } else {
                p_prod = &p_prod * &Rational::from(p).pow(u64::from(e / 2));
            }
            check_rat(&p_prod)?;
        }
        let denom = &den_norm * &p_prod;
        check_rat(&denom)?;
        let inv_c = [&dc[0] / &denom, -(&dc[1] / &denom)];
        check_cr(&inv_c)?;
        let num = self.num.mul(&sqrt_poly)?.scale_const_checked(&inv_c)?;
        self.num = num;
        self.den = ExactPoly::one();
        Some(self)
    }

    fn add_checked_budget(
        &self,
        other: &Self,
        budget: &mut ExactBudget,
        had_cancel: &mut bool,
    ) -> Option<Self> {
        if self.is_zero() {
            budget.charge(1)?;
            return Some(other.clone());
        }
        if other.is_zero() {
            budget.charge(1)?;
            return Some(self.clone());
        }
        if self.den == other.den {
            if !check_poly_add_no_cancel(&self.num, &other.num) {
                *had_cancel = true;
            }
            let num = self.num.add_budget(&other.num, budget)?;
            return if num.is_zero() {
                Some(Self::zero())
            } else {
                Self {
                    num,
                    den: self.den.clone(),
                }
                .normalize_const_den()
            };
        }
        let lhs = self.num.mul_budget(&other.den, budget)?;
        let rhs = other.num.mul_budget(&self.den, budget)?;
        if !check_poly_add_no_cancel(&lhs, &rhs) {
            *had_cancel = true;
        }
        let num = lhs.add_budget(&rhs, budget)?;
        if num.is_zero() {
            return Some(Self::zero());
        }
        let den = self.den.mul_budget(&other.den, budget)?;
        Self { num, den }.normalize_const_den()
    }

    fn sub_checked_budget(
        &self,
        other: &Self,
        budget: &mut ExactBudget,
        had_cancel: &mut bool,
    ) -> Option<Self> {
        self.add_checked_budget(&other.scale_gauss(GaussUnit::NegOne), budget, had_cancel)
    }

    fn mul_budget(&self, other: &Self, budget: &mut ExactBudget) -> Option<Self> {
        if self.is_zero() || other.is_zero() {
            budget.charge(1)?;
            return Some(Self::zero());
        }
        let num = self.num.mul_budget(&other.num, budget)?;
        let den = self.den.mul_budget(&other.den, budget)?;
        Self { num, den }.normalize_const_den()
    }

    fn div_budget(
        &self,
        other: &Self,
        budget: &mut ExactBudget,
        divisors: &mut BTreeSet<ExactPoly>,
    ) -> Option<Self> {
        if other.is_zero() {
            return None;
        }
        if let Some(d) = canonical_nonconst_divisor(&other.num)? {
            divisors.insert(d);
        }
        if self.is_zero() {
            budget.charge(1)?;
            return Some(Self::zero());
        }
        let num = self.num.mul_budget(&other.den, budget)?;
        let den = self.den.mul_budget(&other.num, budget)?;
        Self { num, den }.normalize_const_den()
    }

    fn pow_budget(
        &self,
        exp: i64,
        budget: &mut ExactBudget,
        divisors: &mut BTreeSet<ExactPoly>,
    ) -> Option<Self> {
        if exp == 0 {
            budget.charge(1)?;
            return Some(Self::from_poly(ExactPoly::one()));
        }
        let mag = exp.unsigned_abs();
        if mag > u64::from(MAX_POLY_DEGREE) {
            return None;
        }
        let mag = mag as u32;
        if exp > 0 {
            if self.is_zero() {
                budget.charge(1)?;
                return Some(Self::zero());
            }
            Self {
                num: self.num.pow_budget(mag, budget)?,
                den: self.den.pow_budget(mag, budget)?,
            }
            .normalize_const_den()
        } else {
            if self.is_zero() {
                return None;
            }
            if let Some(d) = canonical_nonconst_divisor(&self.num)? {
                divisors.insert(d);
            }
            Self {
                num: self.den.pow_budget(mag, budget)?,
                den: self.num.pow_budget(mag, budget)?,
            }
            .normalize_const_den()
        }
    }

    fn add(&self, other: &Self) -> Option<Self> {
        if self.is_zero() {
            return Some(other.clone());
        }
        if other.is_zero() {
            return Some(self.clone());
        }
        if self.den == other.den {
            let num = self.num.add(&other.num)?;
            return if num.is_zero() {
                Some(Self::zero())
            } else {
                Self {
                    num,
                    den: self.den.clone(),
                }
                .normalize_const_den()
            };
        }
        let num = self.num.mul(&other.den)?.add(&other.num.mul(&self.den)?)?;
        if num.is_zero() {
            return Some(Self::zero());
        }
        let den = self.den.mul(&other.den)?;
        Self { num, den }.normalize_const_den()
    }

    #[cfg(test)]
    fn mul(&self, other: &Self) -> Option<Self> {
        if self.is_zero() || other.is_zero() {
            return Some(Self::zero());
        }
        let num = self.num.mul(&other.num)?;
        let den = self.den.mul(&other.den)?;
        Self { num, den }.normalize_const_den()
    }

    #[cfg(test)]
    fn pow(&self, exp: i64) -> Option<Self> {
        if exp == 0 {
            return Some(Self::from_poly(ExactPoly::one()));
        }
        let mag = exp.unsigned_abs();
        if mag > u64::from(MAX_POLY_DEGREE) {
            return None;
        }
        let mag = mag as u32;
        if exp > 0 {
            if self.is_zero() {
                return Some(Self::zero());
            }
            Self {
                num: self.num.pow(mag)?,
                den: self.den.pow(mag)?,
            }
            .normalize_const_den()
        } else {
            if self.is_zero() {
                return None;
            }
            Self {
                num: self.den.pow(mag)?,
                den: self.num.pow(mag)?,
            }
            .normalize_const_den()
        }
    }

    /// Extract the purely real rational constant value if `self` is a degree-0
    /// real rational constant (no indeterminates, no radicals, zero imaginary part).
    fn as_real_rational_const(&self) -> Option<Rational> {
        if self.is_zero() {
            return Some(Rational::from(0));
        }
        if self.num.terms.len() != 1 || self.den.terms.len() != 1 {
            return None;
        }
        let nc = self.num.terms.get(&Vec::new())?;
        let dc = self.den.terms.get(&Vec::new())?;
        let den_norm = &(&dc[0] * &dc[0]) + &(&dc[1] * &dc[1]);
        check_rat(&den_norm)?;
        if den_norm.is_zero() {
            return None;
        }
        let re = (&(&nc[0] * &dc[0]) + &(&nc[1] * &dc[1])) / &den_norm;
        let im = (&(&nc[1] * &dc[0]) - &(&nc[0] * &dc[1])) / &den_norm;
        check_rat(&re)?;
        check_rat(&im)?;
        if !im.is_zero() {
            return None;
        }
        Some(re)
    }

    /// Exact square root of a purely real rational constant `r ∈ Q` in
    /// `Q[i][√2, √3, √5, √7]`, conjugating `√(-|r|) = ±i √|r|` when
    /// `conjugate == true`. Uses bounded prime extraction (`2, 3, 5, 7`) plus
    /// exact integer square root — ZERO unrestricted factorization.
    fn sqrt_const(&self, conjugate: bool) -> Option<Self> {
        let re = self.as_real_rational_const()?;
        if re.is_zero() {
            return Some(Self::zero());
        }
        let neg = re.is_negative();
        let abs_r = if neg { -re } else { re };
        let mut num = abs_r.numerator();
        let mut den = abs_r.denominator();
        if num.significant_bits() > MAX_SQRT_BITS || den.significant_bits() > MAX_SQRT_BITS {
            return None;
        }
        let mut prime_exps = [0i64; 4];
        for (idx, &p) in SQRT_PRIMES.iter().enumerate() {
            let p_int = Integer::from(p);
            loop {
                let (q, r) = num.quot_rem(&p_int);
                if !r.is_zero() {
                    break;
                }
                num = q;
                prime_exps[idx] += 1;
            }
            loop {
                let (q, r) = den.quot_rem(&p_int);
                if !r.is_zero() {
                    break;
                }
                den = q;
                prime_exps[idx] -= 1;
            }
        }
        let sq_num = exact_int_sqrt(&num)?;
        let sq_den = exact_int_sqrt(&den)?;
        let mut rat_scale = Rational::from((sq_num, sq_den));
        check_rat(&rat_scale)?;
        let mut poly = ExactPoly::one();
        for (idx, (&p, &exp)) in SQRT_PRIMES.iter().zip(&prime_exps).enumerate() {
            let q = exp.div_euclid(2);
            let r = exp.rem_euclid(2);
            let p_rat = Rational::from(p);
            if q > 0 {
                rat_scale = &rat_scale * &p_rat.pow(u64::try_from(q).ok()?);
            } else if q < 0 {
                rat_scale = &rat_scale / &p_rat.pow(u64::try_from(-q).ok()?);
            }
            check_rat(&rat_scale)?;
            if r != 0 {
                poly = poly.mul(&ExactPoly::var(SymVar::sqrt_prime(idx)?))?;
            }
        }
        let coeff = if !neg {
            [rat_scale, Rational::from(0)]
        } else if conjugate {
            [Rational::from(0), -rat_scale]
        } else {
            [Rational::from(0), rat_scale]
        };
        Some(Self::from_poly(poly.scale_const_checked(&coeff)?))
    }

    /// Exact algebraic identity check `lhs == sigma * rhs`.
    fn equals_scaled(&self, rhs: &Self, sigma: GaussUnit) -> Option<bool> {
        if self.is_zero() && rhs.is_zero() {
            return Some(true);
        }
        if self.is_zero() != rhs.is_zero() {
            return Some(false);
        }
        let a = self.num.mul(&rhs.den)?;
        let b = rhs.num.mul(&self.den)?.scale_gauss(sigma);
        Some(a == b)
    }

    /// Normalize a fraction with a constant denominator into an `ExactPoly`.
    /// Returns `None` if the denominator depends on any symbolic indeterminate.
    fn as_const_den_poly(&self) -> Option<ExactPoly> {
        if self.is_zero() {
            return Some(ExactPoly::zero());
        }
        if self.den.terms.len() != 1 {
            return None;
        }
        let dc = self.den.terms.get(&Vec::new())?;
        let den_norm = &(&dc[0] * &dc[0]) + &(&dc[1] * &dc[1]);
        check_rat(&den_norm)?;
        if den_norm.is_zero() {
            return None;
        }
        let inv = [&dc[0] / &den_norm, &(-dc[1].clone()) / &den_norm];
        check_cr(&inv)?;
        self.num.scale_const_checked(&inv)
    }
}

/// Reject catastrophic inter-edge monomial cancellation across a multi-edge
/// interaction sum so `[+2^54 K1 + K1, -2^54 K1 + K2]` cannot match an
/// uncancelled partner in exact algebra while losing `K1` in binary64.
fn check_no_edge_cancellation(edges: &[Vec<ExactFrac>], dim: usize) -> bool {
    if edges.len() <= 1 {
        return true;
    }
    for i in 0..dim {
        let nonzero_count = edges.iter().filter(|e| !e[i].is_zero()).count();
        if nonzero_count <= 1 {
            continue;
        }
        let mut l1: BTreeMap<Vec<(SymVar, u16)>, Rational> = BTreeMap::new();
        let mut net: BTreeMap<Vec<(SymVar, u16)>, [Rational; 2]> = BTreeMap::new();
        for e in edges {
            if e[i].is_zero() {
                continue;
            }
            let Some(poly) = e[i].as_const_den_poly() else {
                return false;
            };
            for (mono, c) in poly.terms {
                let mag = c[0].abs() + c[1].abs();
                let entry_l1 = l1.entry(mono.clone()).or_insert_with(|| Rational::from(0));
                *entry_l1 = &*entry_l1 + &mag;
                if check_rat(entry_l1).is_none() {
                    return false;
                }
                let entry_net = net
                    .entry(mono)
                    .or_insert_with(|| [Rational::from(0), Rational::from(0)]);
                entry_net[0] = &entry_net[0] + &c[0];
                entry_net[1] = &entry_net[1] + &c[1];
                if check_cr(entry_net).is_none() {
                    return false;
                }
            }
        }
        let limit = Rational::from(16);
        for (mono, l1_val) in l1 {
            if l1_val.is_zero() {
                continue;
            }
            let Some(nc) = net.get(&mono) else {
                return false;
            };
            let net_mag = nc[0].abs() + nc[1].abs();
            if net_mag.is_zero() || l1_val > &net_mag * &limit {
                return false;
            }
        }
    }
    true
}

/// Exact polynomial over `Q[i][√2]` (`even + √2 * odd`), representing root
/// closure weights `([re, im], sqrt2_power)` with zero floating-point rounding.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sqrt2Poly {
    even: ExactPoly,
    odd: ExactPoly,
}

impl Sqrt2Poly {
    fn zero() -> Self {
        Self {
            even: ExactPoly::zero(),
            odd: ExactPoly::zero(),
        }
    }

    fn is_zero(&self) -> bool {
        self.even.is_zero() && self.odd.is_zero()
    }

    /// Add `poly * c * 2^{-power / 2}` exactly.
    fn add_scaled_sqrt2(&mut self, poly: &ExactPoly, c: &[Rational; 2], power: i32) -> Option<()> {
        if poly.is_zero() || cr_is_zero(c) {
            return Some(());
        }
        if power.unsigned_abs() > MAX_WEIGHT_POWER {
            return None;
        }
        // `2^{-power / 2} = 2^q * (sqrt(2))^r` with `p = -power = 2*q + r`, `r ∈ {0, 1}`.
        let p = i64::from(power).checked_neg()?;
        let q = p.div_euclid(2);
        let r = p.rem_euclid(2);
        let two = Rational::from(2);
        let scale_2 = if q >= 0 {
            two.pow(u64::try_from(q).ok()?)
        } else {
            Rational::from(1) / two.pow(u64::try_from(-q).ok()?)
        };
        let coeff = [&c[0] * &scale_2, &c[1] * &scale_2];
        check_cr(&coeff)?;
        let scaled = poly.scale_const_checked(&coeff)?;
        if r == 0 {
            self.even.add_assign(&scaled)?;
        } else {
            self.odd.add_assign(&scaled)?;
        }
        Some(())
    }
}

// ------------------------------------------------------------ exact seed signs

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExactSign {
    Zero,
    Pos,
    Neg,
    Mixed,
}

impl ExactSign {
    fn of_complex(z: &[Rational; 2]) -> Self {
        let re_z = z[0].is_zero();
        let im_z = z[1].is_zero();
        match (re_z, im_z) {
            (true, true) => Self::Zero,
            (false, true) => Self::Pos,
            (true, false) => Self::Neg,
            (false, false) => Self::Mixed,
        }
    }

    fn mul(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, _) | (_, Self::Zero) => Self::Zero,
            (Self::Mixed, _) | (_, Self::Mixed) => Self::Mixed,
            (Self::Pos, Self::Pos) | (Self::Neg, Self::Neg) => Self::Pos,
            (Self::Pos, Self::Neg) | (Self::Neg, Self::Pos) => Self::Neg,
        }
    }

    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Zero, x) | (x, Self::Zero) => x,
            (a, b) if a == b => a,
            _ => Self::Mixed,
        }
    }

    fn to_i8(self) -> Option<i8> {
        match self {
            Self::Zero => Some(0),
            Self::Pos => Some(1),
            Self::Neg => Some(-1),
            Self::Mixed => None,
        }
    }
}

/// Exact rational conjugation sign of every `(seed_key, column)` used by any
/// family leaf: `conj(W) = s * W` with `s ∈ {+1, -1}` (or `0` when identically
/// zero). Returns `None` if any used seed mixes real and imaginary exact weights.
fn analyze_seed_signs(plan: &LoopProgramV4) -> Option<Vec<i8>> {
    let cols = plan.columns;
    let mut class_signs: Vec<Vec<ExactSign>> = Vec::with_capacity(plan.seed_classes.len());
    for sc in &plan.seed_classes {
        let mut signs = Vec::with_capacity(sc.columns.len());
        for terms in &sc.columns {
            let mut acc = ExactSign::Zero;
            for term in terms {
                let w = &plan.seed_weights[term.weight as usize];
                acc = acc.add(ExactSign::of_complex(w));
                if acc == ExactSign::Mixed {
                    break;
                }
            }
            signs.push(acc);
        }
        class_signs.push(signs);
    }

    let mut used_seeds = vec![false; plan.seeds.len()];
    for family in &plan.families {
        for leaf in &family.leaves {
            if !plan.leaf_weights[leaf.weight as usize].is_zero() {
                used_seeds[leaf.seed as usize] = true;
            }
        }
    }

    let mut out = vec![0i8; plan.seeds.len() * cols];
    for (k, key) in plan.seeds.iter().enumerate() {
        if !used_seeds[k] {
            continue;
        }
        for col in 0..cols {
            let wc = plan.column_weights[col];
            let mut acc = ExactSign::Zero;
            for &(class_id, ref coeff) in &key.classes {
                let cs = class_signs.get(class_id)?.get(wc).copied()?;
                acc = acc.add(ExactSign::of_complex(coeff).mul(cs));
                if acc == ExactSign::Mixed {
                    return None;
                }
            }
            out[k * cols + col] = acc.to_i8()?;
        }
    }
    Some(out)
}

// --------------------------------------------------------- unitary basis `U`

/// Unitary real-orthogonal conjugation matrix `U` for a current or loop line:
/// - `Id(d)`: scalar, Lorentz vector (`d = 4`), or real Lorentz auxiliary
///   tensor (`U = I_d`, `U^2 = +I_d`).
/// - `Weyl2`: massless 2-component chiral Weyl spinor
///   `U_W = [[0, 1], [-1, 0]]` (`U_W^2 = -I_2`, `U_W conj(σ^μ) U_W^† = σ̄^μ`).
/// - `Dirac4`: 4-component Dirac spinor in Weyl representation
///   `U_F = [[0,0,0,1],[0,0,-1,0],[0,1,0,0],[-1,0,0,0]]` (`U_F^2 = -I_4`,
///   preserving `q_slash + m` and `γ^μ` while flipping `γ_5` and swapping
///   `P_L ↔ P_R`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum BasisU {
    Id(usize),
    Weyl2,
    Dirac4,
}

impl BasisU {
    fn dim(self) -> usize {
        match self {
            Self::Id(d) => d,
            Self::Weyl2 => 2,
            Self::Dirac4 => 4,
        }
    }

    fn tree_candidates(dim: usize) -> Vec<Self> {
        match dim {
            0 => Vec::new(),
            1 => vec![Self::Id(1)],
            2 => vec![Self::Weyl2, Self::Id(2)],
            4 => vec![Self::Id(4), Self::Dirac4],
            d => vec![Self::Id(d)],
        }
    }

    fn loop_candidates(dim: usize) -> &'static [Self] {
        match dim {
            1 => &[Self::Id(1)],
            4 => &[Self::Id(4), Self::Dirac4],
            _ => &[],
        }
    }

    fn loop_slot(self) -> usize {
        match self {
            Self::Id(1) | Self::Id(4) => 0,
            Self::Dirac4 => 1,
            _ => unreachable!("loop lines have d in {{1, 4}}"),
        }
    }

    /// Forward signed-permutation action `(U v)[i] = s * v[p]`, returning
    /// `None` if `i >= self.dim()`.
    #[inline]
    fn checked_map(self, i: usize) -> Option<(usize, i8)> {
        if i >= self.dim() {
            return None;
        }
        match self {
            Self::Id(_) => Some((i, 1)),
            Self::Weyl2 => Some(([1, 0][i], [1, -1][i])),
            Self::Dirac4 => Some(([3, 2, 1, 0][i], [1, -1, 1, -1][i])),
        }
    }

    /// Inverse (transpose) signed-permutation action `(U^T w)[i] = s * w[p]`,
    /// used to express `conj(J_s) = conj(χ_s) * U_s^T * J_{flip(s)}` in partner
    /// coordinates. Returns `None` if `i >= self.dim()`.
    #[inline]
    fn inv_map(self, i: usize) -> Option<(usize, i8)> {
        let (p, s) = self.checked_map(i)?;
        let inv_s = match self.sq_sign() {
            GaussUnit::PosOne => s,
            GaussUnit::NegOne => -s,
            _ => unreachable!(),
        };
        Some((p, inv_s))
    }

    /// Sign `s` in `U^2 = s * I` (`+1` for `Id(d)`, `-1` for `Weyl2`/`Dirac4`).
    #[inline]
    fn sq_sign(self) -> GaussUnit {
        match self {
            Self::Id(_) => GaussUnit::PosOne,
            Self::Weyl2 | Self::Dirac4 => GaussUnit::NegOne,
        }
    }
}

// ------------------------------------------------------ structural eligibility

/// Structural & scale-safety eligibility check plus optimal per-family and
/// tree leg selection for parity halving. Returns `None` when ineligible.
pub(crate) fn parity_eligible_scheme(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
) -> Option<ParityScheme> {
    if plan.amplitude
        || plan.dressed
        || plan.merged.is_some()
        || plan.forward.is_some()
        || plan.column_rows.restricts()
        || trees.has_columns()
        || trees.is_row_restricted()
    {
        return None;
    }
    // Scale-safety guards: reject scale-dependent shared Born/kernel/mass
    // outputs and scale-dependent Born tree interaction model inputs or photon
    // scales. The counterterm program's own scale dependence (its branch
    // guards and kernel model inputs) only withholds counterterm halving
    // (`certify_capabilities`): the loop and Born proofs never read it.
    if trees.born_model_depends_on_scale() {
        return None;
    }
    if trees.scale_parameter().is_some()
        && !trees
            .scale_dependent_shared()
            .is_some_and(|dep| dep.is_empty())
    {
        return None;
    }
    // Colour metrics must be strictly real.
    if let Some(metric) = &trees.metric
        && metric.iter().any(|(_, _, _, cell)| !cell[1].is_zero())
    {
        return None;
    }
    let rows = plan.rows;
    // Three or more legs (a two-row process is valid): the split leg's
    // Cartesian product and involution are checked below.
    if plan.legs < 3 || rows < 2 || !rows.is_multiple_of(2) || trees.rows != rows {
        return None;
    }
    if plan.helicities.len() != plan.legs || plan.columns == 0 {
        return None;
    }
    let mut product = 1usize;
    let mut eligible_legs: Vec<usize> = Vec::new();
    for (leg, leg_hels) in plan.helicities.iter().enumerate() {
        if leg_hels.is_empty() {
            return None;
        }
        let n = leg_hels.len();
        for k in 0..n {
            if leg_hels[n - 1 - k].checked_neg() != Some(leg_hels[k]) {
                return None;
            }
        }
        if n.is_multiple_of(2) && !leg_hels.contains(&0) {
            eligible_legs.push(leg);
        }
        product = product.checked_mul(n)?;
    }
    if product != rows || eligible_legs.is_empty() {
        return None;
    }
    let live = trees
        .structurally_live_born_rows()
        .unwrap_or_else(|| vec![true; rows]);
    if live.len() != rows {
        return None;
    }
    let half = rows / 2;
    for r in 0..half {
        if live[r] != live[rows - 1 - r] {
            return None;
        }
    }
    if !live.iter().any(|&k| k) {
        return None;
    }

    // Exact rational seed purity check over all used seeds.
    let seed_signs = analyze_seed_signs(plan)?;

    // Verify every content used by any family has valid loop dimensions, a
    // complete `flip_row` involution, and unique row indices per content term.
    for family in &plan.families {
        for step in &family.steps {
            if step.d_alpha != 1 && step.d_alpha != 4 {
                return None;
            }
            if step.d_out != 1 && step.d_out != 4 {
                return None;
            }
            let check_content = |c_idx: usize| -> bool {
                let Some(c) = plan.contents.get(c_idx) else {
                    return false;
                };
                if (c.d_in != 1 && c.d_in != 4) || (c.d_out != 1 && c.d_out != 4) {
                    return false;
                }
                if c.flip_row.len() != c.rows {
                    return false;
                }
                for r in 0..c.rows {
                    let rb = c.flip_row[r] as usize;
                    if rb >= c.rows || c.flip_row[rb] as usize != r {
                        return false;
                    }
                }
                let mut seen = vec![false; c.rows];
                for term in &c.terms {
                    seen.fill(false);
                    for (row, _) in term.rows.iter() {
                        if row >= c.rows || seen[row] {
                            return false;
                        }
                        seen[row] = true;
                    }
                }
                true
            };
            match &step.split {
                None => {
                    for edge in &step.edges {
                        if !check_content(edge.content) {
                            return None;
                        }
                    }
                }
                Some(split) => {
                    for part in split.parts.iter().flatten() {
                        if !check_content(part.content) {
                            return None;
                        }
                    }
                }
            }
        }
    }

    // Cartesian-product stride per leg (last leg fastest).
    let mut strides = vec![1usize; plan.legs];
    for leg in (0..plan.legs - 1).rev() {
        strides[leg] = strides[leg + 1] * plan.helicities[leg + 1].len();
    }
    let leg_half_mask = |leg: usize| -> Vec<bool> {
        let n = plan.helicities[leg].len();
        let half_n = n / 2;
        let stride = strides[leg];
        (0..rows)
            .map(|r| live[r] && ((r / stride) % n) < half_n)
            .collect()
    };

    // Counterterms & Born squaring prefer the highest-index eligible leg
    // (avoiding leg 0, which roots the tree recursion).
    let k_tree = *eligible_legs.last().expect("non-empty eligible legs");
    let ct_half_rows = leg_half_mask(k_tree);
    if !ct_half_rows.iter().any(|&k| k) {
        return None;
    }

    let eligible_mask: u64 = eligible_legs
        .iter()
        .fold(0u64, |acc, &leg| acc | (1u64 << leg));

    // For each family, pick the eligible leg dressed LAST so it stays undressed
    // through every preceding step, cutting all high-rank dressing work by 2×.
    let mut used_legs: Vec<usize> = Vec::new();
    let mut leg_to_slot = vec![usize::MAX; plan.legs];
    let mut intern_leg = |leg: usize| -> usize {
        if leg_to_slot[leg] == usize::MAX {
            leg_to_slot[leg] = used_legs.len();
            used_legs.push(leg);
        }
        leg_to_slot[leg]
    };
    let mut family_legs = Vec::with_capacity(plan.families.len());
    for family in &plan.families {
        let mut chosen = k_tree;
        for step in family.steps.iter().rev() {
            let mut step_mask = 0u64;
            match &step.split {
                None => {
                    for edge in &step.edges {
                        step_mask |= plan.contents[edge.content].mask;
                    }
                }
                Some(split) => {
                    for part in split.parts.iter().flatten() {
                        step_mask |= plan.contents[part.content].mask;
                    }
                }
            }
            let hit = step_mask & eligible_mask;
            if hit != 0 {
                chosen = if (hit & (1u64 << k_tree)) != 0 {
                    k_tree
                } else {
                    (63 - hit.leading_zeros()) as usize
                };
                break;
            }
        }
        family_legs.push(intern_leg(chosen));
    }
    drop(intern_leg);
    if used_legs.is_empty() {
        used_legs.push(k_tree);
    }
    let leg_masks: Vec<Vec<bool>> = used_legs.iter().map(|&leg| leg_half_mask(leg)).collect();
    let mut born_rows = ct_half_rows.clone();
    for mask in &leg_masks {
        for (dst, &kept) in born_rows.iter_mut().zip(mask) {
            *dst |= kept;
        }
    }
    Some(ParityScheme {
        live_born_rows: live,
        born_rows,
        ct_half_rows,
        leg_masks,
        family_legs,
        seed_signs,
        certified: false,
    })
}

// ----------------------------------------- Stage 1: exact source certification

/// Proven algebraic conjugation law of one state slot `start..start+dim` in a
/// tree or counterterm state array:
/// `state[flip_start .. flip_start + dim] == phase * U * conj(state[start .. start + dim])`
/// identically for all real on-shell momenta and real masses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotCert {
    Live {
        flip_start: usize,
        dim: usize,
        u: BasisU,
        phase: GaussUnit,
    },
    Zero {
        dim: usize,
    },
}

/// Exact raw wavefunction conjugation law `w_raw(-h) == s_raw * U * conj(w_raw(h))`
/// from `wavefunctions.rs`, valid identically for all real on-shell momenta.
fn raw_source_conjugation(info: &SourceParityInfo) -> Option<(BasisU, GaussUnit)> {
    match info.kind {
        SourceWaveKind::Scalar => Some((BasisU::Id(1), GaussUnit::PosOne)),
        SourceWaveKind::MasslessVector => {
            if info.state_helicity == 1 || info.state_helicity == -1 {
                Some((BasisU::Id(4), GaussUnit::NegOne))
            } else {
                None
            }
        }
        SourceWaveKind::MassiveVector => match info.state_helicity {
            0 => Some((BasisU::Id(4), GaussUnit::PosOne)),
            1 | -1 => Some((BasisU::Id(4), GaussUnit::NegOne)),
            _ => None,
        },
        SourceWaveKind::Weyl { antiparticle } => {
            if info.chirality != 1 && info.chirality != -1 {
                return None;
            }
            if info.state_helicity != 1 && info.state_helicity != -1 {
                return None;
            }
            // In `wavefunctions.rs`: E > 0 has `h == c`, E < 0 has `h == -c`.
            let valid = (info.state_helicity == info.chirality) != info.negate_momentum;
            if !valid {
                return None;
            }
            // Quark: `w(-h, -c) = (-c) * U_W * conj(w(h, c))`.
            // Antiquark: `w(-h, -c) = (+c) * U_W * conj(w(h, c))`.
            let sign = if antiparticle {
                if info.chirality > 0 {
                    GaussUnit::PosOne
                } else {
                    GaussUnit::NegOne
                }
            } else if info.chirality > 0 {
                GaussUnit::NegOne
            } else {
                GaussUnit::PosOne
            };
            Some((BasisU::Weyl2, sign))
        }
        SourceWaveKind::Dirac {
            antiparticle,
            massive: _,
        } => {
            if info.state_helicity != 1 && info.state_helicity != -1 {
                return None;
            }
            let energy_pos = !info.negate_momentum;
            let nsf = if antiparticle {
                if energy_pos { -1 } else { 1 }
            } else if energy_pos {
                1
            } else {
                -1
            };
            let nh = nsf * info.state_helicity;
            // All 8 Dirac cases obey `w(-h) = (-nh) * U_F * conj(w(h))`.
            let sign = if nh > 0 {
                GaussUnit::NegOne
            } else {
                GaussUnit::PosOne
            };
            Some((BasisU::Dirac4, sign))
        }
    }
}

/// Build exact `SlotCert` table for every source slot of `sources` (and return
/// per-leg helicity phases `leg_chi[leg][k]` aligned with `plan_helicities`).
/// Verifies every source range `[start, stop)` lies in bounds, matches `u.dim()`,
/// and is strictly disjoint from every other source slot at cell granularity.
fn certify_sources(
    sources: &SchemaSources,
    legs: usize,
    plan_helicities: &[Vec<i32>],
    masses: &BTreeMap<i32, Rational>,
    layout: StateLayout,
) -> Option<(Vec<Option<SlotCert>>, Vec<Vec<GaussUnit>>)> {
    let infos = sources.parity_sources(legs, masses)?;
    let mut certs: Vec<Option<SlotCert>> = vec![None; layout.size];
    let mut occupied = vec![false; layout.size];
    let mut by_leg: Vec<Vec<&SourceParityInfo>> = vec![Vec::new(); legs];
    for info in &infos {
        if info.start >= info.stop || info.stop > layout.size {
            return None;
        }
        for cell in &mut occupied[info.start..info.stop] {
            if *cell {
                return None;
            }
            *cell = true;
        }
        by_leg.get_mut(info.leg)?.push(info);
    }

    let mut leg_chi: Vec<Vec<GaussUnit>> = Vec::with_capacity(legs);
    for (leg, list) in by_leg.iter().enumerate() {
        let mut phase_by_src_hel: BTreeMap<i32, GaussUnit> = BTreeMap::new();
        for &src in list {
            let (u, s_raw) = raw_source_conjugation(src)?;
            let dim = src.stop - src.start;
            if dim != u.dim() {
                return None;
            }
            let p_src = GaussUnit::from_exact_phase(src.crossing_phase)?;
            let neg_src_hel = src.source_helicity.checked_neg()?;
            let neg_state_hel = src.state_helicity.checked_neg()?;
            let target_chi = match src.kind {
                SourceWaveKind::Weyl { .. } => src.chirality.checked_neg()?,
                _ => src.chirality,
            };
            let mut partners = list.iter().copied().filter(|other| {
                other.source_helicity == neg_src_hel
                    && other.state_helicity == neg_state_hel
                    && other.chirality == target_chi
                    && other.kind == src.kind
                    && other.mass == src.mass
                    && other.negate_momentum == src.negate_momentum
                    && other.stop - other.start == dim
            });
            let partner = partners.next()?;
            if partners.next().is_some() {
                return None;
            }
            let p_partner = GaussUnit::from_exact_phase(partner.crossing_phase)?;
            // `w(h) = p_src * w_raw(h)`, `w(-h) = p_partner * s_raw * U conj(w_raw(h))`.
            // Since `|p_src| = 1`, `conj(w_raw(h)) = p_src * conj(w(h))`, hence
            // `w(-h) = (p_partner * p_src * s_raw) * U conj(w(h))`.
            let phase = p_partner.mul(p_src).mul(s_raw);
            if partner.start == src.start && u.sq_sign() != GaussUnit::PosOne {
                return None;
            }
            if certs[src.start].is_some() {
                return None;
            }
            certs[src.start] = Some(SlotCert::Live {
                flip_start: partner.start,
                dim,
                u,
                phase,
            });
            if let Some(&prev) = phase_by_src_hel.get(&src.source_helicity) {
                if prev != phase {
                    return None;
                }
            } else {
                phase_by_src_hel.insert(src.source_helicity, phase);
            }
        }
        let mut chis = Vec::with_capacity(plan_helicities[leg].len());
        for &h in &plan_helicities[leg] {
            let &ph = phase_by_src_hel.get(&h)?;
            chis.push(ph);
        }
        leg_chi.push(chis);
    }
    Some((certs, leg_chi))
}

// ------------------------------------ Stage 2: exact interaction certification

/// Inlined, strictly algebraic instruction list of a Symbolica kernel
/// (`Add`, `Mul`, `Pow(i64)`, `Assign` only; branching and transcendental calls
/// are rejected).
struct ExactKernelCode {
    input_count: usize,
    output_count: usize,
    temp_count: usize,
    constants: Vec<[Rational; 2]>,
    instructions: Vec<AlgInstr>,
}

enum AlgInstr {
    Add(SymSlot, Vec<SymSlot>),
    Mul(SymSlot, Vec<SymSlot>),
    Pow(SymSlot, SymSlot, i64),
    Sqrt(SymSlot, SymSlot),
    Assign(SymSlot, SymSlot),
}

/// Check that every pair `(lhs, rhs)` in `pairs` obeys `lhs == g * rhs` for a
/// single common `g ∈ {±1, ±i}` (used to certify bit-exact IEEE-754 lockstep
/// covariance across cancelling additions in identical kernels).
fn same_phase_pairs(pairs: &[(&ExactFrac, &ExactFrac)]) -> bool {
    let mut common: Option<GaussUnit> = None;
    for &(lhs, rhs) in pairs {
        if lhs.is_zero() && rhs.is_zero() {
            continue;
        }
        if lhs.is_zero() != rhs.is_zero() {
            return false;
        }
        let mut found = None;
        for g in GaussUnit::ALL {
            if lhs.equals_scaled(rhs, g) == Some(true) {
                found = Some(g);
                break;
            }
        }
        let Some(g) = found else {
            return false;
        };
        match common {
            None => common = Some(g),
            Some(prev) if prev == g => {}
            Some(_) => return false,
        }
    }
    true
}

impl ExactKernelCode {
    fn decode(saved: &[u8]) -> Option<Self> {
        // Decoding a saved evaluator reaches Symbolica state, which binary64
        // evaluation of stored SymJIT applications otherwise never touches.
        // Only pyAmpliCol's library key keeps that off the user's single
        // restricted permit, so without the key the kernels stay uncertified
        // and the process evaluates every helicity, as without halving.
        if !pyamplicol::is_active() {
            return None;
        }
        let evaluator = decode_exact_evaluator_state(saved).ok()?;
        let exported = evaluator.export_instructions();
        let mut constants: Vec<[Rational; 2]> = exported
            .constants
            .iter()
            .map(|z| [z.re.clone(), z.im.clone()])
            .collect();
        let mut instructions = Vec::new();
        let mut temp_count = exported.temporary_count;
        inline_exported(
            &exported,
            None,
            &mut constants,
            &mut temp_count,
            &mut instructions,
            0,
        )?;
        Some(Self {
            input_count: exported.input_count,
            output_count: exported.output_count,
            temp_count,
            constants,
            instructions,
        })
    }

    /// Execute symbolically over `ExactFrac`, using either original exact
    /// constants (`conjugate == false`) or conjugated exact constants
    /// (`conjugate == true`).
    fn eval_symbolic(
        &self,
        inputs: &[ExactFrac],
        conjugate: bool,
    ) -> Option<(Vec<ExactFrac>, BTreeSet<ExactPoly>, bool)> {
        if inputs.len() != self.input_count {
            return None;
        }
        let mut ops = 0usize;
        let mut budget = ExactBudget::default();
        let mut divisors: BTreeSet<ExactPoly> = BTreeSet::new();
        let mut had_cancel = false;
        let mut temps = vec![ExactFrac::zero(); self.temp_count];
        let mut outs = vec![ExactFrac::zero(); self.output_count];
        let read = |slot: SymSlot, temps: &[ExactFrac], outs: &[ExactFrac]| -> Option<ExactFrac> {
            match slot {
                SymSlot::Param(i) => inputs.get(i).cloned(),
                SymSlot::Const(i) => {
                    let c = self.constants.get(i)?;
                    ExactFrac::from_const(if conjugate { cr_conj(c) } else { c.clone() })
                }
                SymSlot::Temp(i) => temps.get(i).cloned(),
                SymSlot::Out(i) => outs.get(i).cloned(),
            }
        };
        let write = |slot: SymSlot,
                     val: ExactFrac,
                     temps: &mut [ExactFrac],
                     outs: &mut [ExactFrac]|
         -> Option<()> {
            match slot {
                SymSlot::Temp(i) => {
                    *temps.get_mut(i)? = val;
                    Some(())
                }
                SymSlot::Out(i) => {
                    *outs.get_mut(i)? = val;
                    Some(())
                }
                SymSlot::Param(_) | SymSlot::Const(_) => None,
            }
        };
        for instr in &self.instructions {
            ops += 1;
            if ops > MAX_KERNEL_EVAL_OPS {
                return None;
            }
            match instr {
                AlgInstr::Assign(dst, src) => {
                    budget.charge(1)?;
                    let v = read(*src, &temps, &outs)?;
                    write(*dst, v, &mut temps, &mut outs)?;
                }
                AlgInstr::Add(dst, args) => {
                    budget.charge(args.len().max(1))?;
                    let mut acc = ExactFrac::zero();
                    for &arg in args {
                        let v = read(arg, &temps, &outs)?;
                        acc = acc.add_checked_budget(&v, &mut budget, &mut had_cancel)?;
                    }
                    write(*dst, acc, &mut temps, &mut outs)?;
                }
                AlgInstr::Mul(dst, args) => {
                    budget.charge(args.len().max(1))?;
                    let mut acc = ExactFrac::from_poly(ExactPoly::one());
                    for &arg in args {
                        let v = read(arg, &temps, &outs)?;
                        acc = acc.mul_budget(&v, &mut budget)?;
                    }
                    write(*dst, acc, &mut temps, &mut outs)?;
                }
                AlgInstr::Pow(dst, base, exp) => {
                    let v =
                        read(*base, &temps, &outs)?.pow_budget(*exp, &mut budget, &mut divisors)?;
                    write(*dst, v, &mut temps, &mut outs)?;
                }
                AlgInstr::Sqrt(dst, arg) => {
                    budget.charge(1)?;
                    let v = read(*arg, &temps, &outs)?.sqrt_const(conjugate)?;
                    write(*dst, v, &mut temps, &mut outs)?;
                }
            }
        }
        Some((outs, divisors, had_cancel))
    }

    /// Lockstep instruction-by-instruction covariance check for identical
    /// kernels (`k_a == k_b`, `!swapped`): verifies every `Add` operand pair
    /// `(val_b, val_a)` shares a single `GaussUnit` phase `g ∈ {±1, ±i}` so
    /// even intermediate cancellations execute bit-identically in IEEE 754.
    fn check_lockstep_covariant(&self, in_a: &[ExactFrac], in_b: &[ExactFrac]) -> bool {
        if in_a.len() != self.input_count || in_b.len() != self.input_count {
            return false;
        }
        let mut budget_a = ExactBudget::default();
        let mut budget_b = ExactBudget::default();
        let mut divs_a = BTreeSet::new();
        let mut divs_b = BTreeSet::new();
        let mut dummy_a = false;
        let mut dummy_b = false;
        let mut temps_a = vec![ExactFrac::zero(); self.temp_count];
        let mut temps_b = vec![ExactFrac::zero(); self.temp_count];
        let mut outs_a = vec![ExactFrac::zero(); self.output_count];
        let mut outs_b = vec![ExactFrac::zero(); self.output_count];
        let read = |slot: SymSlot,
                    inputs: &[ExactFrac],
                    conjugate: bool,
                    temps: &[ExactFrac],
                    outs: &[ExactFrac]|
         -> Option<ExactFrac> {
            match slot {
                SymSlot::Param(i) => inputs.get(i).cloned(),
                SymSlot::Const(i) => {
                    let c = self.constants.get(i)?;
                    ExactFrac::from_const(if conjugate { cr_conj(c) } else { c.clone() })
                }
                SymSlot::Temp(i) => temps.get(i).cloned(),
                SymSlot::Out(i) => outs.get(i).cloned(),
            }
        };
        let write = |slot: SymSlot,
                     val: ExactFrac,
                     temps: &mut [ExactFrac],
                     outs: &mut [ExactFrac]|
         -> Option<()> {
            match slot {
                SymSlot::Temp(i) => {
                    *temps.get_mut(i)? = val;
                    Some(())
                }
                SymSlot::Out(i) => {
                    *outs.get_mut(i)? = val;
                    Some(())
                }
                SymSlot::Param(_) | SymSlot::Const(_) => None,
            }
        };
        (|| -> Option<()> {
            for (ops, instr) in self.instructions.iter().enumerate() {
                if ops >= MAX_KERNEL_EVAL_OPS {
                    return None;
                }
                match instr {
                    AlgInstr::Assign(dst, src) => {
                        budget_a.charge(1)?;
                        budget_b.charge(1)?;
                        let va = read(*src, in_a, true, &temps_a, &outs_a)?;
                        let vb = read(*src, in_b, false, &temps_b, &outs_b)?;
                        write(*dst, va, &mut temps_a, &mut outs_a)?;
                        write(*dst, vb, &mut temps_b, &mut outs_b)?;
                    }
                    AlgInstr::Add(dst, args) => {
                        budget_a.charge(args.len().max(1))?;
                        budget_b.charge(args.len().max(1))?;
                        let mut acc_a = ExactFrac::zero();
                        let mut acc_b = ExactFrac::zero();
                        let mut pairs = Vec::with_capacity(args.len());
                        for &arg in args {
                            let va = read(arg, in_a, true, &temps_a, &outs_a)?;
                            let vb = read(arg, in_b, false, &temps_b, &outs_b)?;
                            pairs.push((vb, va));
                        }
                        let refs: Vec<(&ExactFrac, &ExactFrac)> =
                            pairs.iter().map(|(vb, va)| (vb, va)).collect();
                        if !same_phase_pairs(&refs) {
                            return None;
                        }
                        for (vb, va) in pairs {
                            acc_a = acc_a.add_checked_budget(&va, &mut budget_a, &mut dummy_a)?;
                            acc_b = acc_b.add_checked_budget(&vb, &mut budget_b, &mut dummy_b)?;
                        }
                        write(*dst, acc_a, &mut temps_a, &mut outs_a)?;
                        write(*dst, acc_b, &mut temps_b, &mut outs_b)?;
                    }
                    AlgInstr::Mul(dst, args) => {
                        budget_a.charge(args.len().max(1))?;
                        budget_b.charge(args.len().max(1))?;
                        let mut acc_a = ExactFrac::from_poly(ExactPoly::one());
                        let mut acc_b = ExactFrac::from_poly(ExactPoly::one());
                        for &arg in args {
                            let va = read(arg, in_a, true, &temps_a, &outs_a)?;
                            let vb = read(arg, in_b, false, &temps_b, &outs_b)?;
                            acc_a = acc_a.mul_budget(&va, &mut budget_a)?;
                            acc_b = acc_b.mul_budget(&vb, &mut budget_b)?;
                        }
                        write(*dst, acc_a, &mut temps_a, &mut outs_a)?;
                        write(*dst, acc_b, &mut temps_b, &mut outs_b)?;
                    }
                    AlgInstr::Pow(dst, base, exp) => {
                        let va = read(*base, in_a, true, &temps_a, &outs_a)?.pow_budget(
                            *exp,
                            &mut budget_a,
                            &mut divs_a,
                        )?;
                        let vb = read(*base, in_b, false, &temps_b, &outs_b)?.pow_budget(
                            *exp,
                            &mut budget_b,
                            &mut divs_b,
                        )?;
                        write(*dst, va, &mut temps_a, &mut outs_a)?;
                        write(*dst, vb, &mut temps_b, &mut outs_b)?;
                    }
                    AlgInstr::Sqrt(dst, arg) => {
                        budget_a.charge(1)?;
                        budget_b.charge(1)?;
                        let va = read(*arg, in_a, true, &temps_a, &outs_a)?.sqrt_const(true)?;
                        let vb = read(*arg, in_b, false, &temps_b, &outs_b)?.sqrt_const(false)?;
                        write(*dst, va, &mut temps_a, &mut outs_a)?;
                        write(*dst, vb, &mut temps_b, &mut outs_b)?;
                    }
                }
            }
            Some(())
        })()
        .is_some()
    }
}

/// Decoded pre-complexifier SymJIT MIR of a binary64 `BinaryPlane` kernel,
/// evaluated symbolically over exact dyadic rationals (`Rational::try_from(f64)`)
/// so certification proves the EXACT executed binary64 plane kernel alongside
/// the saved Symbolica exact evaluator.
struct PlaneKernelCode {
    input_count: usize,
    output_count: usize,
    consts: Vec<Rational>,
    instructions: Vec<PlaneInstr>,
}

#[derive(Clone, Copy)]
enum PlaneUni {
    Neg,
    Root,
    RealRoot,
    Recip,
    Half,
    TimesI,
    TimesNegI,
}

#[derive(Clone, Copy)]
enum PlaneBin {
    Plus,
    Minus,
    Times,
    Divide,
    Complex,
}

#[derive(Clone, Copy)]
enum PlaneFused {
    MulAdd,
    MulSub,
    NegMulAdd,
    NegMulSub,
}

#[derive(Clone, Copy)]
enum PlaneLoc {
    Mem(usize),
    Stack(u32),
}

#[derive(Clone, Copy)]
enum PlaneInstr {
    Mov(usize, usize),
    LoadConst(usize, usize),
    Load(usize, PlaneLoc),
    Save(usize, PlaneLoc),
    Uni(PlaneUni, usize, usize),
    Bin(PlaneBin, usize, usize, usize),
    Fused(PlaneFused, usize, usize, usize, usize),
    LoadMath(PlaneBin, usize, usize, PlaneLoc),
    LoadConstMath(PlaneBin, usize, usize, usize),
}

impl PlaneKernelCode {
    fn map_reg(r: SymjitReg) -> Option<usize> {
        let idx = match r {
            SymjitReg::Ret | SymjitReg::Left => 0,
            SymjitReg::Temp | SymjitReg::Right => 1,
            SymjitReg::Gen(g) => g as usize + 2,
            SymjitReg::Static(_) => return None,
        };
        // SymJIT `Complexifier::real_regs` is `[bool; 32]`.
        (idx < 32).then_some(idx)
    }

    fn map_loc(loc: SymjitLoc, mem_len: usize) -> Option<PlaneLoc> {
        match loc {
            SymjitLoc::Mem(idx) => {
                if !idx.is_multiple_of(2) {
                    return None;
                }
                let slot = (idx / 2) as usize;
                (slot < mem_len).then_some(PlaneLoc::Mem(slot))
            }
            SymjitLoc::Stack(idx) => Some(PlaneLoc::Stack(idx)),
            SymjitLoc::Param(_) => None,
        }
    }

    fn decode(bytes: &[u8], shape: (usize, usize)) -> Option<Self> {
        let layout = SymjitPlaneLayout::complex(shape.0, shape.1);
        let (_prog, _reals, mir) = decode_plane_application_mir(bytes, layout).ok()?;
        let mem_len = shape.0.checked_add(shape.1)?;
        let mut consts = Vec::with_capacity(mir.consts.len());
        for &c in &mir.consts {
            if !c.is_finite() {
                return None;
            }
            let r = Rational::try_from(c).ok()?;
            check_rat(&r)?;
            consts.push(r);
        }
        let mut instructions = Vec::new();
        let mut ended = false;
        for ins in mir.code.iter() {
            if instructions.len() >= MAX_KERNEL_EVAL_OPS {
                return None;
            }
            match ins {
                SymjitMirInstr::Nop => continue,
                SymjitMirInstr::End => {
                    ended = true;
                    continue;
                }
                _ if ended => return None,
                SymjitMirInstr::Mov { dst, s1 } => {
                    instructions.push(PlaneInstr::Mov(Self::map_reg(dst)?, Self::map_reg(s1)?));
                }
                SymjitMirInstr::LoadConst { dst, idx } => {
                    let c_idx = idx as usize;
                    if c_idx >= consts.len() {
                        return None;
                    }
                    instructions.push(PlaneInstr::LoadConst(Self::map_reg(dst)?, c_idx));
                }
                SymjitMirInstr::Load { dst, loc } => {
                    instructions.push(PlaneInstr::Load(
                        Self::map_reg(dst)?,
                        Self::map_loc(loc, mem_len)?,
                    ));
                }
                SymjitMirInstr::Save { src, loc } => {
                    instructions.push(PlaneInstr::Save(
                        Self::map_reg(src)?,
                        Self::map_loc(loc, mem_len)?,
                    ));
                }
                SymjitMirInstr::Uni { op, dst, s1 } => {
                    let u = match (op as u8, format!("{op:?}").as_str()) {
                        (0, "Neg") => PlaneUni::Neg,
                        (3, "Root") => PlaneUni::Root,
                        (4, "RealRoot") => PlaneUni::RealRoot,
                        (5, "Recip") => PlaneUni::Recip,
                        (13, "Half") => PlaneUni::Half,
                        (18, "TimesI") => PlaneUni::TimesI,
                        (19, "TimesNegI") => PlaneUni::TimesNegI,
                        _ => return None,
                    };
                    instructions.push(PlaneInstr::Uni(u, Self::map_reg(dst)?, Self::map_reg(s1)?));
                }
                SymjitMirInstr::Bi { op, dst, s1, s2 } => {
                    let b = match (op as u8, format!("{op:?}").as_str()) {
                        (0, "Plus") => PlaneBin::Plus,
                        (1, "Minus") => PlaneBin::Minus,
                        (2, "Times") => PlaneBin::Times,
                        (3, "Divide") => PlaneBin::Divide,
                        (14, "Complex") => PlaneBin::Complex,
                        _ => return None,
                    };
                    instructions.push(PlaneInstr::Bin(
                        b,
                        Self::map_reg(dst)?,
                        Self::map_reg(s1)?,
                        Self::map_reg(s2)?,
                    ));
                }
                SymjitMirInstr::Fused { op, dst, a, b, c } => {
                    let f = match (op as u8, format!("{op:?}").as_str()) {
                        (0, "MulAdd") => PlaneFused::MulAdd,
                        (1, "MulSub") => PlaneFused::MulSub,
                        (2, "NegMulAdd") => PlaneFused::NegMulAdd,
                        (3, "NegMulSub") => PlaneFused::NegMulSub,
                        _ => return None,
                    };
                    instructions.push(PlaneInstr::Fused(
                        f,
                        Self::map_reg(dst)?,
                        Self::map_reg(a)?,
                        Self::map_reg(b)?,
                        Self::map_reg(c)?,
                    ));
                }
                SymjitMirInstr::LoadMath { op, dst, s1, loc } => {
                    let s1_idx = Self::map_reg(s1)?;
                    if s1_idx == 1 {
                        return None;
                    }
                    let b = match (op as u8, format!("{op:?}").as_str()) {
                        (0, "Plus") => PlaneBin::Plus,
                        (1, "Minus") => PlaneBin::Minus,
                        (2, "Times") => PlaneBin::Times,
                        (3, "Divide") => PlaneBin::Divide,
                        _ => return None,
                    };
                    instructions.push(PlaneInstr::LoadMath(
                        b,
                        Self::map_reg(dst)?,
                        s1_idx,
                        Self::map_loc(loc, mem_len)?,
                    ));
                }
                SymjitMirInstr::LoadConstMath { op, dst, s1, idx } => {
                    let s1_idx = Self::map_reg(s1)?;
                    let c_idx = idx as usize;
                    if s1_idx == 1 || c_idx >= consts.len() {
                        return None;
                    }
                    let b = match (op as u8, format!("{op:?}").as_str()) {
                        (0, "Plus") => PlaneBin::Plus,
                        (1, "Minus") => PlaneBin::Minus,
                        (2, "Times") => PlaneBin::Times,
                        (3, "Divide") => PlaneBin::Divide,
                        _ => return None,
                    };
                    instructions.push(PlaneInstr::LoadConstMath(
                        b,
                        Self::map_reg(dst)?,
                        s1_idx,
                        c_idx,
                    ));
                }
                SymjitMirInstr::Call { .. }
                | SymjitMirInstr::Branch { .. }
                | SymjitMirInstr::BranchIf { .. }
                | SymjitMirInstr::IfElse { .. }
                | SymjitMirInstr::Label { .. }
                | SymjitMirInstr::LoadArgs { .. }
                | SymjitMirInstr::SaveArgs { .. }
                | SymjitMirInstr::LoadComplex { .. }
                | SymjitMirInstr::SaveComplex { .. }
                | SymjitMirInstr::ComplexBi { .. } => return None,
            }
        }
        Some(Self {
            input_count: shape.0,
            output_count: shape.1,
            consts,
            instructions,
        })
    }

    fn eval_symbolic(
        &self,
        inputs: &[ExactFrac],
        conjugate: bool,
    ) -> Option<(Vec<ExactFrac>, BTreeSet<ExactPoly>, bool)> {
        let mut dummy_trace = None;
        self.eval_symbolic_inner(inputs, conjugate, &mut dummy_trace)
    }

    /// Lockstep instruction-by-instruction covariance check on a `BinaryPlane`
    /// MIR: executes side A (`conjugate = true`) capturing every additive
    /// operand pair, then executes side B (`conjugate = false`) asserting
    /// `same_phase_pairs` at EVERY `Plus`, `Minus`, `Fused`, `LoadMath`,
    /// `LoadConstMath`, and `Complex` instruction.
    fn check_lockstep_covariant(&self, in_a: &[ExactFrac], in_b: &[ExactFrac]) -> bool {
        let mut trace_a: Vec<(ExactFrac, ExactFrac, bool)> = Vec::new();
        let mut cap = Some((&mut trace_a, true));
        if self.eval_symbolic_inner(in_a, true, &mut cap).is_none() {
            return false;
        }
        let mut trace_b: Vec<(ExactFrac, ExactFrac, bool)> = Vec::new();
        let mut cap_b = Some((&mut trace_b, true));
        if self.eval_symbolic_inner(in_b, false, &mut cap_b).is_none() {
            return false;
        }
        if trace_a.len() != trace_b.len() {
            return false;
        }
        for ((a1, a2, is_cplx_a), (b1, b2, is_cplx_b)) in trace_a.iter().zip(&trace_b) {
            if is_cplx_a != is_cplx_b {
                return false;
            }
            if *is_cplx_a {
                // `Complex(re, im)` with `conj(re + i im) = re - i im`:
                // requires `b1 == s * a1` and `b2 == (-s) * a2` for `s ∈ {±1}`.
                let neg_a2 = a2.scale_gauss(GaussUnit::NegOne);
                if !same_phase_pairs(&[(b1, a1), (b2, &neg_a2)]) {
                    return false;
                }
            } else if !same_phase_pairs(&[(b1, a1), (b2, a2)]) {
                return false;
            }
        }
        true
    }

    fn eval_symbolic_inner(
        &self,
        inputs: &[ExactFrac],
        conjugate: bool,
        add_trace: &mut Option<(&mut Vec<(ExactFrac, ExactFrac, bool)>, bool)>,
    ) -> Option<(Vec<ExactFrac>, BTreeSet<ExactPoly>, bool)> {
        if inputs.len() != self.input_count {
            return None;
        }
        let mut budget = ExactBudget::default();
        let mut divisors: BTreeSet<ExactPoly> = BTreeSet::new();
        let mut had_cancel = false;
        // Track `(value, is_real_reg)` identically to SymJIT `Complexifier`.
        let mut regs: Vec<Option<(ExactFrac, bool)>> = vec![None; 32];
        let mut mem: Vec<Option<ExactFrac>> =
            Vec::with_capacity(self.input_count + self.output_count);
        for v in inputs {
            mem.push(Some(v.clone()));
        }
        mem.resize(self.input_count + self.output_count, None);
        // `Complexifier::save_stack` writes `(re, im)` to `(idx, idx + 1)` and
        // marks the saved stack slot complex. Adjacent overlapping indices are
        // invalidated on every write so `Stack(8)` / `Stack(9)` aliasing cannot pass.
        let mut stack: HashMap<u32, ExactFrac> = HashMap::default();

        let exact_f64_sqrt = |v: &ExactFrac, require_nonneg: bool| -> Option<(ExactFrac, bool)> {
            let re = v.as_real_rational_const()?;
            let f = re.to_f64();
            if !f.is_finite() || Rational::try_from(f).ok().as_ref() != Some(&re) {
                return None;
            }
            if f < 0.0 && require_nonneg {
                return None;
            }
            let s = f.abs().sqrt();
            if !s.is_finite() {
                return None;
            }
            let sr = Rational::try_from(s).ok()?;
            check_rat(&sr)?;
            let coeff = if f >= 0.0 {
                [sr, Rational::from(0)]
            } else if conjugate {
                [Rational::from(0), -sr]
            } else {
                [Rational::from(0), sr]
            };
            Some((ExactFrac::from_const(coeff)?, f >= 0.0))
        };

        let apply_bin = |op: PlaneBin,
                         (v1, r1): &(ExactFrac, bool),
                         (v2, r2): &(ExactFrac, bool),
                         budget: &mut ExactBudget,
                         divisors: &mut BTreeSet<ExactPoly>,
                         had_cancel: &mut bool,
                         add_trace: &mut Option<(&mut Vec<(ExactFrac, ExactFrac, bool)>, bool)>|
         -> Option<(ExactFrac, bool)> {
            match op {
                PlaneBin::Plus => {
                    if let Some((tr, _)) = add_trace.as_mut() {
                        tr.push((v1.clone(), v2.clone(), false));
                    }
                    Some((v1.add_checked_budget(v2, budget, had_cancel)?, *r1 && *r2))
                }
                PlaneBin::Minus => {
                    if let Some((tr, _)) = add_trace.as_mut() {
                        tr.push((v1.clone(), v2.clone(), false));
                    }
                    Some((v1.sub_checked_budget(v2, budget, had_cancel)?, *r1 && *r2))
                }
                PlaneBin::Times => Some((v1.mul_budget(v2, budget)?, *r1 && *r2)),
                PlaneBin::Divide => Some((v1.div_budget(v2, budget, divisors)?, *r1 && *r2)),
                PlaneBin::Complex => {
                    if !*r1 || !*r2 {
                        return None;
                    }
                    if let Some((tr, _)) = add_trace.as_mut() {
                        tr.push((v1.clone(), v2.clone(), true));
                    }
                    let g = if conjugate {
                        GaussUnit::NegI
                    } else {
                        GaussUnit::PosI
                    };
                    Some((
                        v1.add_checked_budget(&v2.scale_gauss(g), budget, had_cancel)?,
                        false,
                    ))
                }
            }
        };

        for &ins in &self.instructions {
            budget.charge(1)?;
            match ins {
                PlaneInstr::Mov(dst, s1) => {
                    regs[dst] = Some(regs[s1].clone()?);
                }
                PlaneInstr::LoadConst(dst, c_idx) => {
                    let v = ExactFrac::from_const([self.consts[c_idx].clone(), Rational::from(0)])?;
                    regs[dst] = Some((v, true));
                }
                PlaneInstr::Load(dst, loc) => {
                    let v = match loc {
                        PlaneLoc::Mem(slot) => (mem[slot].clone()?, false),
                        PlaneLoc::Stack(idx) => (stack.get(&idx)?.clone(), false),
                    };
                    regs[dst] = Some(v);
                }
                PlaneInstr::Save(src, loc) => {
                    let (v, _r) = regs[src].clone()?;
                    // Both `Complexifier::save_mem` and `save_stack` call
                    // `ensure_complex(src)`, marking `src` complex in `real_regs`.
                    if let Some((_, is_real)) = regs[src].as_mut() {
                        *is_real = false;
                    }
                    match loc {
                        PlaneLoc::Mem(slot) => mem[slot] = Some(v),
                        PlaneLoc::Stack(idx) => {
                            if idx == u32::MAX {
                                return None;
                            }
                            if idx > 0 {
                                stack.remove(&(idx - 1));
                            }
                            stack.remove(&(idx + 1));
                            if !stack.contains_key(&idx) && stack.len() >= 4096 {
                                return None;
                            }
                            stack.insert(idx, v);
                        }
                    }
                }
                PlaneInstr::Uni(op, dst, s1) => {
                    let (v, r) = regs[s1].clone()?;
                    match op {
                        PlaneUni::Neg => {
                            regs[dst] = Some((v.scale_gauss(GaussUnit::NegOne), r));
                        }
                        PlaneUni::Half => {
                            // `Complexifier::half` halves both `re` and `im` without
                            // zeroing `im(s1)` or updating `real_regs[dst]`.
                            let dst_is_real = matches!(regs[dst], Some((_, true)));
                            if r || dst_is_real {
                                return None;
                            }
                            let half = [Rational::from((1, 2)), Rational::from(0)];
                            regs[dst] = Some((v.scale_const(&half)?, false));
                        }
                        PlaneUni::Recip => {
                            if !r {
                                if s1 == 1 {
                                    return None;
                                }
                                regs[1] = None;
                            }
                            let out = ExactFrac::from_poly(ExactPoly::one()).div_budget(
                                &v,
                                &mut budget,
                                &mut divisors,
                            )?;
                            regs[dst] = Some((out, r));
                        }
                        PlaneUni::TimesI => {
                            let g = if conjugate {
                                GaussUnit::NegI
                            } else {
                                GaussUnit::PosI
                            };
                            regs[dst] = Some((v.scale_gauss(g), false));
                        }
                        PlaneUni::TimesNegI => {
                            let g = if conjugate {
                                GaussUnit::PosI
                            } else {
                                GaussUnit::NegI
                            };
                            regs[dst] = Some((v.scale_gauss(g), false));
                        }
                        PlaneUni::RealRoot if r => {
                            let (out, _) = exact_f64_sqrt(&v, true)?;
                            regs[dst] = Some((out, true));
                        }
                        PlaneUni::Root | PlaneUni::RealRoot => {
                            // `Complexifier::root` calls `ensure_complex(s1)` and runs
                            // `@complex_root`, clobbering `Reg::Ret` (`0`), `Reg::Temp` (`1`),
                            // and scalar `Loc::Stack(2)` (which overlaps complex `Stack(1)`/`Stack(2)`).
                            let (out, _) = exact_f64_sqrt(&v, false)?;
                            if let Some((_, is_real)) = regs[s1].as_mut() {
                                *is_real = false;
                            }
                            regs[1] = None;
                            stack.remove(&1);
                            stack.remove(&2);
                            regs[0] = Some((out.clone(), false));
                            regs[dst] = Some((out, false));
                        }
                    }
                }
                PlaneInstr::Bin(op, dst, s1, s2) => {
                    let a = regs[s1].clone()?;
                    let b = regs[s2].clone()?;
                    let res = apply_bin(
                        op,
                        &a,
                        &b,
                        &mut budget,
                        &mut divisors,
                        &mut had_cancel,
                        add_trace,
                    )?;
                    if matches!(op, PlaneBin::Divide) && !b.1 {
                        // `Complexifier::divide` (`Types::RC` / `stable_divide`) uses `Reg::Temp` (`1`).
                        if s1 == 1 || s2 == 1 {
                            return None;
                        }
                        regs[1] = None;
                    }
                    regs[dst] = Some(res);
                }
                PlaneInstr::Fused(op, dst, ia, ib, ic) => {
                    // `Complexifier::fused_*` asserts `s3 != Reg::Ret` and writes
                    // `s1 * s2` into `Reg::Ret` (`regs[0]`) before combining with `s3`.
                    if ic == 0 {
                        return None;
                    }
                    let (a, ra) = regs[ia].clone()?;
                    let (b, rb) = regs[ib].clone()?;
                    let (c, rc) = regs[ic].clone()?;
                    let ab = a.mul_budget(&b, &mut budget)?;
                    regs[0] = Some((ab.clone(), ra && rb));
                    if let Some((tr, _)) = add_trace.as_mut() {
                        tr.push((ab.clone(), c.clone(), false));
                    }
                    let val = match op {
                        PlaneFused::MulAdd => {
                            ab.add_checked_budget(&c, &mut budget, &mut had_cancel)?
                        }
                        PlaneFused::MulSub => {
                            ab.sub_checked_budget(&c, &mut budget, &mut had_cancel)?
                        }
                        PlaneFused::NegMulAdd => {
                            c.sub_checked_budget(&ab, &mut budget, &mut had_cancel)?
                        }
                        PlaneFused::NegMulSub => ab
                            .scale_gauss(GaussUnit::NegOne)
                            .sub_checked_budget(&c, &mut budget, &mut had_cancel)?,
                    };
                    regs[dst] = Some((val, ra && rb && rc));
                }
                PlaneInstr::LoadMath(op, dst, s1, loc) => {
                    let y = match loc {
                        PlaneLoc::Mem(slot) => (mem[slot].clone()?, false),
                        PlaneLoc::Stack(idx) => (stack.get(&idx)?.clone(), false),
                    };
                    // `Mir::rerun` loads into `Reg::Temp` (`1`), then applies `op(dst, s1, 1)`.
                    // `decode` already rejected `s1 == 1`; also reject `Divide` on complex `y`
                    // since `Complexifier::divide` uses `Reg::Temp` (`1`) as scratch.
                    if matches!(op, PlaneBin::Divide) {
                        return None;
                    }
                    regs[1] = Some(y.clone());
                    let a = regs[s1].clone()?;
                    regs[dst] = Some(apply_bin(
                        op,
                        &a,
                        &y,
                        &mut budget,
                        &mut divisors,
                        &mut had_cancel,
                        add_trace,
                    )?);
                }
                PlaneInstr::LoadConstMath(op, dst, s1, c_idx) => {
                    let y = (
                        ExactFrac::from_const([self.consts[c_idx].clone(), Rational::from(0)])?,
                        true,
                    );
                    regs[1] = Some(y.clone());
                    let a = regs[s1].clone()?;
                    regs[dst] = Some(apply_bin(
                        op,
                        &a,
                        &y,
                        &mut budget,
                        &mut divisors,
                        &mut had_cancel,
                        add_trace,
                    )?);
                }
            }
        }
        let mut outs = Vec::with_capacity(self.output_count);
        for slot in &mem[self.input_count..self.input_count + self.output_count] {
            outs.push(slot.clone()?);
        }
        Some((outs, divisors, had_cancel))
    }
}

struct InlineSub<'a> {
    args: &'a [SymSlot],
    temp_base: usize,
    const_base: usize,
    out_temp: usize,
}

fn inline_exported(
    code: &ExportedInstructions<Complex<Rational>>,
    sub: Option<&InlineSub<'_>>,
    constants: &mut Vec<[Rational; 2]>,
    temp_count: &mut usize,
    out: &mut Vec<AlgInstr>,
    depth: usize,
) -> Option<()> {
    if depth > 16 || out.len() > 16_384 || !code.constant_functions.is_empty() {
        return None;
    }
    let map_slot = |slot: SymSlot| -> Option<SymSlot> {
        match (sub, slot) {
            (None, s) => Some(s),
            (Some(s), SymSlot::Param(i)) => s.args.get(i).copied(),
            (Some(s), SymSlot::Const(i)) => Some(SymSlot::Const(s.const_base + i)),
            (Some(s), SymSlot::Temp(i)) => Some(SymSlot::Temp(s.temp_base + i)),
            (Some(s), SymSlot::Out(0)) => Some(SymSlot::Temp(s.out_temp)),
            (Some(_), SymSlot::Out(_)) => None,
        }
    };
    for instr in &code.instructions {
        match instr {
            SymInstr::Add(dst, args, _) => {
                let d = map_slot(*dst)?;
                let mut mapped = Vec::with_capacity(args.len());
                for &a in args {
                    mapped.push(map_slot(a)?);
                }
                out.push(AlgInstr::Add(d, mapped));
            }
            SymInstr::Mul(dst, args, _) => {
                let d = map_slot(*dst)?;
                let mut mapped = Vec::with_capacity(args.len());
                for &a in args {
                    mapped.push(map_slot(a)?);
                }
                out.push(AlgInstr::Mul(d, mapped));
            }
            SymInstr::Pow(dst, base, exp, _) => {
                out.push(AlgInstr::Pow(map_slot(*dst)?, map_slot(*base)?, *exp));
            }
            SymInstr::Assign(dst, src) => {
                out.push(AlgInstr::Assign(map_slot(*dst)?, map_slot(*src)?));
            }
            SymInstr::Fun(dst, call, _) => {
                let (sym, tags, args) = &**call;
                let is_builtin_sqrt = tags.is_empty()
                    && args.len() == 1
                    && ((sym.get_namespace() == "symbolica" && sym.get_stripped_name() == "sqrt")
                        || sym.get_name() == "sqrt");
                if is_builtin_sqrt {
                    out.push(AlgInstr::Sqrt(map_slot(*dst)?, map_slot(args[0])?));
                    continue;
                }
                let body = code
                    .sub_evaluators
                    .iter()
                    .find(|se| se.symbol == *sym && se.tags == *tags)?;
                if body.instructions.output_count != 1
                    || body.instructions.input_count != args.len()
                {
                    return None;
                }
                let mut mapped_args = Vec::with_capacity(args.len());
                for &a in args {
                    mapped_args.push(map_slot(a)?);
                }
                let const_base = constants.len();
                for c in &body.instructions.constants {
                    constants.push([c.re.clone(), c.im.clone()]);
                }
                let temp_base = *temp_count;
                let out_temp = temp_base + body.instructions.temporary_count;
                *temp_count = out_temp + 1;
                let next_sub = InlineSub {
                    args: &mapped_args,
                    temp_base,
                    const_base,
                    out_temp,
                };
                inline_exported(
                    &body.instructions,
                    Some(&next_sub),
                    constants,
                    temp_count,
                    out,
                    depth + 1,
                )?;
                out.push(AlgInstr::Assign(map_slot(*dst)?, SymSlot::Temp(out_temp)));
            }
            // Reject transcendental, non-integer powers, and branching kernels.
            SymInstr::Powf(..)
            | SymInstr::IfElse(..)
            | SymInstr::Goto(_)
            | SymInstr::Label(_)
            | SymInstr::Join(..) => return None,
        }
    }
    Some(())
}

/// Apply unitary real-orthogonal signed permutation `U` to a symbolic vector
/// (component `i` becomes `s_i * vec[p_i]`).
fn apply_u_frac(u: BasisU, vec: &[ExactFrac]) -> Option<Vec<ExactFrac>> {
    let d = u.dim();
    if vec.len() < d {
        return None;
    }
    let mut out = Vec::with_capacity(d);
    for i in 0..d {
        let (pi, si) = u.checked_map(i)?;
        if si < 0 {
            out.push(vec[pi].scale_gauss(GaussUnit::NegOne));
        } else {
            out.push(vec[pi].clone());
        }
    }
    Some(out)
}

/// Build the symbolic input vector for a vertex kernel:
/// `[left_current(0..dl), right_current(dl..dl+dr), pL(4), pR(4), model(...)]`.
/// When `u_left` / `u_right` is `Some((u, chi))`, substitutes the COMPLETE
/// partner current `chi * U * X` (including `chi`) directly into the kernel
/// inputs without assuming kernel homogeneity.
fn vertex_symbolic_inputs(
    dl: usize,
    dr: usize,
    u_left: Option<(BasisU, GaussUnit)>,
    u_right: Option<(BasisU, GaussUnit)>,
    swapped: bool,
    model_indices: &[usize],
    model_values: &[Option<ExactFrac>],
) -> Option<Vec<ExactFrac>> {
    let base_l = 0usize;
    let base_r = dl;
    let base_pl = dl.checked_add(dr)?;
    let base_pr = base_pl.checked_add(4)?;
    let mut out = Vec::with_capacity(dl + dr + 8 + model_indices.len());
    let push_cur = |out: &mut Vec<ExactFrac>,
                    base: usize,
                    d: usize,
                    u_opt: Option<(BasisU, GaussUnit)>|
     -> Option<()> {
        for i in 0..d {
            let (pi, si, chi) = match u_opt {
                Some((u, ch)) => {
                    let (p, s) = u.checked_map(i)?;
                    (p, s, ch)
                }
                None => (i, 1, GaussUnit::PosOne),
            };
            let var = SymVar::kernel_arg(base.checked_add(pi)?)?;
            out.push(ExactFrac::from_poly(
                ExactPoly::signed_var(var, si).scale_gauss(chi),
            ));
        }
        Some(())
    };
    if !swapped {
        push_cur(&mut out, base_l, dl, u_left)?;
        push_cur(&mut out, base_r, dr, u_right)?;
        for mu in 0..4usize {
            out.push(ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(
                base_pl + mu,
            )?)));
        }
        for mu in 0..4usize {
            out.push(ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(
                base_pr + mu,
            )?)));
        }
    } else {
        push_cur(&mut out, base_r, dr, u_right)?;
        push_cur(&mut out, base_l, dl, u_left)?;
        for mu in 0..4usize {
            out.push(ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(
                base_pr + mu,
            )?)));
        }
        for mu in 0..4usize {
            out.push(ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(
                base_pl + mu,
            )?)));
        }
    }
    for &m_idx in model_indices {
        out.push(model_values.get(m_idx)?.as_ref()?.clone());
    }
    Some(out)
}

/// Find the unique `sigma ∈ GaussUnit` such that `lhs[i] == sigma * rhs[i]`
/// identically for all `i in 0..dim`. Returns `Some(None)` if both vectors are
/// identically zero, `Some(Some(sigma))` if unique match, `None` on mismatch.
fn match_frac_vectors(lhs: &[ExactFrac], rhs: &[ExactFrac]) -> Option<Option<GaussUnit>> {
    if lhs.len() != rhs.len() {
        return None;
    }
    if lhs.iter().all(ExactFrac::is_zero) && rhs.iter().all(ExactFrac::is_zero) {
        return Some(None);
    }
    for sigma in GaussUnit::ALL {
        let mut all_eq = true;
        for (a, b) in lhs.iter().zip(rhs) {
            if !a.equals_scaled(b, sigma)? {
                all_eq = false;
                break;
            }
        }
        if all_eq {
            return Some(Some(sigma));
        }
    }
    None
}

/// Remove a certified slot and clear its full cell range, invalidating its
/// partner slot as well if distinct.
fn invalidate_slot_range(
    certs: &mut [Option<SlotCert>],
    cell_owner: &mut [Option<usize>],
    start: usize,
    dim: usize,
) -> Option<()> {
    let stop = start.checked_add(dim)?;
    if stop > certs.len() {
        return None;
    }
    for idx in start..stop {
        let Some(owner) = cell_owner[idx] else {
            continue;
        };
        let Some(old) = certs[owner].take() else {
            cell_owner[idx] = None;
            continue;
        };
        let (old_dim, partner) = match old {
            SlotCert::Live {
                flip_start, dim, ..
            } => (dim, (flip_start != owner).then_some(flip_start)),
            SlotCert::Zero { dim } => (dim, None),
        };
        for c in &mut cell_owner[owner..owner + old_dim] {
            *c = None;
        }
        if let Some(p_start) = partner
            && let Some(p_old) = certs[p_start].take()
        {
            let p_dim = match p_old {
                SlotCert::Live { dim, .. } | SlotCert::Zero { dim } => dim,
            };
            for c in &mut cell_owner[p_start..p_start + p_dim] {
                *c = None;
            }
        }
    }
    Some(())
}

/// The kernels of `interactions` some step runs (a group with edges, or a
/// propagator output): the kernels [`certify_interactions`] proves.
fn used_kernels(interactions: &Interactions) -> Option<Vec<bool>> {
    let mut used = vec![false; interactions.saved.len()];
    for step in &interactions.steps {
        for &(k, ref edges) in &step.groups {
            if !edges.is_empty() {
                *used.get_mut(k)? = true;
            }
        }
        for &(_, prop, _, _, _, _) in &step.outputs {
            if let Some(k) = prop {
                *used.get_mut(k)? = true;
            }
        }
    }
    Some(used)
}

/// The model entries the used kernels of `interactions` read, ascending:
/// the only model values a proof of them can depend on.
fn model_reads(interactions: &Interactions) -> Option<Vec<usize>> {
    let used = used_kernels(interactions)?;
    let mut reads = BTreeSet::new();
    for (k, &on) in used.iter().enumerate() {
        if on {
            reads.extend(interactions.models.get(k)?.iter().copied());
        }
    }
    Some(reads.into_iter().collect())
}

/// Exact algebraic certification of every step and state slot of one
/// `Interactions` program (`TreeProgram::interactions` or
/// `CountertermTrees::interactions`), proving BOTH the saved exact evaluator
/// AND (whenever present) the executed binary64 `BinaryPlane` MIR in lockstep.
/// A model entry flagged in `free` is a free real variable of the proof
/// (which then holds for every real value of it); every other entry read
/// is its exact value in `model`.
///
/// An output whose conjugation law is not proven (no partner output, an
/// input slot without a live certificate, a zero-weight edge, an edge
/// reading an identically zero slot, a propagator nonzero at zero) leaves
/// its slot range without a certificate instead of refusing the program:
/// every reader of a slot (an interaction edge, a block row, a closure term)
/// refuses one without a certificate, so the verdict depends only on the
/// currents something reads, and a program and its pruned form
/// (`native_trees.prune_program`, which drops the currents nothing reads)
/// get the same verdict.
fn certify_interactions(
    interactions: &Interactions,
    layout: StateLayout,
    momentum_slots: &[(usize, u64)],
    initial_certs: Vec<Option<SlotCert>>,
    model: &[f64],
    free: &[bool],
    include_poles: bool,
) -> Option<Vec<Option<SlotCert>>> {
    if model.len() != layout.model_block {
        return None;
    }

    // Decode all kernels referenced by any step.
    let used_kernels = used_kernels(interactions)?;
    // Convert ONLY model slots actually read by used interaction kernels.
    let mut model_values: Vec<Option<ExactFrac>> = vec![None; model.len()];
    for (k, &used) in used_kernels.iter().enumerate() {
        if !used {
            continue;
        }
        for &m_idx in interactions.models.get(k)? {
            if model_values.get(m_idx)?.is_some() {
                continue;
            }
            model_values[m_idx] = Some(if free.get(m_idx).copied().unwrap_or(false) {
                ExactFrac::from_poly(ExactPoly::var(SymVar::model(m_idx)?))
            } else {
                let v = *model.get(m_idx)?;
                if !v.is_finite() {
                    return None;
                }
                let r = Rational::try_from(v).ok()?;
                check_rat(&r)?;
                ExactFrac::from_const([r, Rational::from(0)])?
            });
        }
    }
    // Verify that ALL declared momentum slots, ALL momentum slots read by
    // interactions, and the entire model block are strictly disjoint from every
    // source slot and every step output (matching `trees.rs::states` where every
    // declared momentum slot and model entry is written after `fill_sources`).
    let mut is_real_input = vec![false; layout.size];
    let model_stop = layout.model_offset.checked_add(layout.model_block)?;
    if model_stop > layout.size {
        return None;
    }
    for slot in &mut is_real_input[layout.model_offset..model_stop] {
        *slot = true;
    }
    for &(m_start, _mask) in momentum_slots {
        let m_stop = m_start.checked_add(4)?;
        if m_stop > layout.size {
            return None;
        }
        for slot in &mut is_real_input[m_start..m_stop] {
            *slot = true;
        }
    }
    for step in &interactions.steps {
        for &(_, ref edges) in &step.groups {
            for e in edges {
                for m in [e.left_momentum as usize, e.right_momentum as usize] {
                    let m_stop = m.checked_add(4)?;
                    if m_stop > layout.size {
                        return None;
                    }
                    for slot in &mut is_real_input[m..m_stop] {
                        *slot = true;
                    }
                }
            }
        }
        for &(_, prop, mom, _, _, _) in &step.outputs {
            if prop.is_some() {
                let m_stop = mom.checked_add(4)?;
                if m_stop > layout.size {
                    return None;
                }
                for slot in &mut is_real_input[mom..m_stop] {
                    *slot = true;
                }
            }
        }
    }
    let mut cell_owner: Vec<Option<usize>> = vec![None; layout.size];
    for (start, cert) in initial_certs.iter().enumerate() {
        if let Some(c) = cert {
            let dim = match *c {
                SlotCert::Live { dim, .. } | SlotCert::Zero { dim } => dim,
            };
            let stop = start.checked_add(dim)?;
            if stop > layout.size || is_real_input[start..stop].iter().any(|&b| b) {
                return None;
            }
            for cell in &mut cell_owner[start..stop] {
                if cell.is_some() {
                    return None;
                }
                *cell = Some(start);
            }
        }
    }
    for step in &interactions.steps {
        for &(_, _, _, start, dim, _) in &step.outputs {
            let stop = start.checked_add(dim)?;
            if stop > layout.size || is_real_input[start..stop].iter().any(|&b| b) {
                return None;
            }
        }
    }

    let mut decoded_saved: Vec<Option<ExactKernelCode>> =
        Vec::with_capacity(interactions.saved.len());
    for (k, saved) in interactions.saved.iter().enumerate() {
        if used_kernels[k] {
            let code = ExactKernelCode::decode(saved)?;
            if (code.input_count, code.output_count) != interactions.shapes[k] {
                return None;
            }
            decoded_saved.push(Some(code));
        } else {
            decoded_saved.push(None);
        }
    }
    let decoded_planes: Option<Vec<Option<PlaneKernelCode>>> = match interactions.planes.as_ref() {
        Some(planes) => {
            if planes.len() != interactions.saved.len() {
                return None;
            }
            let mut list = Vec::with_capacity(planes.len());
            for (k, bytes) in planes.iter().enumerate() {
                if used_kernels[k] {
                    let code = PlaneKernelCode::decode(bytes, interactions.shapes[k])?;
                    list.push(Some(code));
                } else {
                    list.push(None);
                }
            }
            Some(list)
        }
        None => None,
    };

    let mut certs = initial_certs;
    // Caches for exact algebraic kernel evaluations and pair checks (all keying
    // full `(BasisU, GaussUnit)` input transforms so homogeneity is never assumed).
    type VertexEvalKey = (
        usize,
        usize,
        usize,
        Option<(BasisU, GaussUnit)>,
        Option<(BasisU, GaussUnit)>,
        bool,
        bool,
    );
    type EvalWithDivs = (Vec<ExactFrac>, BTreeSet<ExactPoly>, bool);
    type DualEval = (EvalWithDivs, Option<EvalWithDivs>);
    let mut vertex_eval_cache: HashMap<VertexEvalKey, Option<DualEval>> = HashMap::default();
    type VertexKey = (
        usize,
        usize,
        bool,
        BasisU,
        GaussUnit,
        BasisU,
        GaussUnit,
        BasisU,
    );
    let mut vertex_cache: HashMap<VertexKey, Option<Option<GaussUnit>>> = HashMap::default();
    type MultiEdgeKey = (
        Vec<(usize, bool, u32)>,
        Vec<(usize, bool, u32)>,
        usize,
        usize,
        BasisU,
        GaussUnit,
        BasisU,
        GaussUnit,
        BasisU,
    );
    let mut multi_edge_cache: HashMap<MultiEdgeKey, Option<Option<GaussUnit>>> = HashMap::default();
    type PropKey = (usize, usize, BasisU, GaussUnit, BasisU);
    let mut prop_cache: HashMap<PropKey, Option<Option<GaussUnit>>> = HashMap::default();

    let eval_vertex_cached = |cache: &mut HashMap<VertexEvalKey, Option<DualEval>>,
                              k: usize,
                              dl: usize,
                              dr: usize,
                              u_l: Option<(BasisU, GaussUnit)>,
                              u_r: Option<(BasisU, GaussUnit)>,
                              swapped: bool,
                              conjugate: bool|
     -> Option<DualEval> {
        let key = (k, dl, dr, u_l, u_r, swapped, conjugate);
        if let Some(found) = cache.get(&key) {
            return found.clone();
        }
        let val = (|| {
            let code_s = decoded_saved[k].as_ref()?;
            let ins = vertex_symbolic_inputs(
                dl,
                dr,
                u_l,
                u_r,
                swapped,
                &interactions.models[k],
                &model_values,
            )?;
            let out_s = code_s.eval_symbolic(&ins, conjugate)?;
            let out_p = match &decoded_planes {
                Some(planes) => Some(planes[k].as_ref()?.eval_symbolic(&ins, conjugate)?),
                None => None,
            };
            Some((out_s, out_p))
        })();
        cache.insert(key, val.clone());
        val
    };

    let mut check_vertex_pair = |eval_cache: &mut HashMap<VertexEvalKey, Option<DualEval>>,
                                 k_a: usize,
                                 k_b: usize,
                                 swapped: bool,
                                 u_l: BasisU,
                                 chi_l: GaussUnit,
                                 u_r: BasisU,
                                 chi_r: GaussUnit,
                                 u_acc: BasisU|
     -> Option<Option<GaussUnit>> {
        let key = (k_a, k_b, swapped, u_l, chi_l, u_r, chi_r, u_acc);
        if let Some(&res) = vertex_cache.get(&key) {
            return res;
        }
        let res = (|| {
            let dl = u_l.dim();
            let dr = u_r.dim();
            let d_out = u_acc.dim();
            let ((rhs_s, rhs_div_s, rhs_cancel_s), rhs_p) =
                eval_vertex_cached(eval_cache, k_a, dl, dr, None, None, false, true)?;
            let ((lhs_s, lhs_div_s, lhs_cancel_s), lhs_p) = eval_vertex_cached(
                eval_cache,
                k_b,
                dl,
                dr,
                Some((u_l, chi_l)),
                Some((u_r, chi_r)),
                swapped,
                false,
            )?;
            if rhs_s.len() < d_out || lhs_s.len() < d_out || lhs_div_s != rhs_div_s {
                return None;
            }
            let plane_cancel = match (&lhs_p, &rhs_p) {
                (Some((_, _, lc)), Some((_, _, rc))) => *lc || *rc,
                _ => false,
            };
            if rhs_cancel_s || lhs_cancel_s || plane_cancel {
                // Any in-kernel additive cancellation is admitted ONLY when both
                // sides run the identical kernel in identical input order AND
                // satisfy instruction-by-instruction lockstep phase covariance
                // (proving bit-exact IEEE-754 cancellation covariance).
                if k_a != k_b || swapped {
                    return None;
                }
                let in_a = vertex_symbolic_inputs(
                    dl,
                    dr,
                    None,
                    None,
                    false,
                    &interactions.models[k_a],
                    &model_values,
                )?;
                let in_b = vertex_symbolic_inputs(
                    dl,
                    dr,
                    Some((u_l, chi_l)),
                    Some((u_r, chi_r)),
                    false,
                    &interactions.models[k_b],
                    &model_values,
                )?;
                if !decoded_saved[k_a]
                    .as_ref()?
                    .check_lockstep_covariant(&in_a, &in_b)
                {
                    return None;
                }
                if let Some(planes) = &decoded_planes
                    && !planes[k_a].as_ref()?.check_lockstep_covariant(&in_a, &in_b)
                {
                    return None;
                }
            }
            let rhs_u_s = apply_u_frac(u_acc, &rhs_s[..d_out])?;
            let sig_s = match_frac_vectors(&lhs_s[..d_out], &rhs_u_s)?;
            if let (Some((lp, lp_div, _)), Some((rp, rp_div, _))) = (lhs_p, rhs_p) {
                if rp.len() < d_out || lp.len() < d_out || lp_div != rp_div || lp_div != lhs_div_s {
                    return None;
                }
                let rhs_u_p = apply_u_frac(u_acc, &rp[..d_out])?;
                let sig_p = match_frac_vectors(&lp[..d_out], &rhs_u_p)?;
                if sig_p != sig_s {
                    return None;
                }
            }
            Some(sig_s)
        })();
        vertex_cache.insert(key, res);
        res
    };

    let build_prop_inputs = |d: usize,
                             u_opt: Option<(BasisU, GaussUnit)>,
                             models: &[usize]|
     -> Option<Vec<ExactFrac>> {
        let mut out = Vec::with_capacity(d + 4 + models.len());
        for i in 0..d {
            let (pi, si, chi) = match u_opt {
                Some((u, ch)) => {
                    let (p, s) = u.checked_map(i)?;
                    (p, s, ch)
                }
                None => (i, 1, GaussUnit::PosOne),
            };
            out.push(ExactFrac::from_poly(
                ExactPoly::signed_var(SymVar::kernel_arg(pi)?, si).scale_gauss(chi),
            ));
        }
        for mu in 0..4usize {
            out.push(ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(
                d + mu,
            )?)));
        }
        for &m_idx in models {
            out.push(model_values.get(m_idx)?.as_ref()?.clone());
        }
        Some(out)
    };

    let build_prop_zero_inputs = |d: usize, models: &[usize]| -> Option<Vec<ExactFrac>> {
        let mut out = Vec::with_capacity(d + 4 + models.len());
        for _ in 0..d {
            out.push(ExactFrac::zero());
        }
        for mu in 0..4usize {
            out.push(ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(
                mu,
            )?)));
        }
        for &m_idx in models {
            out.push(model_values.get(m_idx)?.as_ref()?.clone());
        }
        Some(out)
    };

    let mut check_prop_pair = |p_a: usize,
                               p_b: usize,
                               u_in: BasisU,
                               chi_in: GaussUnit,
                               u_out: BasisU|
     -> Option<Option<GaussUnit>> {
        let key = (p_a, p_b, u_in, chi_in, u_out);
        if let Some(&res) = prop_cache.get(&key) {
            return res;
        }
        let res = (|| {
            let code_a_s = decoded_saved[p_a].as_ref()?;
            let code_b_s = decoded_saved[p_b].as_ref()?;
            let d = u_in.dim();
            if d != u_out.dim() {
                return None;
            }
            let in_a = build_prop_inputs(d, None, &interactions.models[p_a])?;
            let in_b = build_prop_inputs(d, Some((u_in, chi_in)), &interactions.models[p_b])?;
            let (rhs_raw_s, rhs_div_s, rhs_cancel_s) = code_a_s.eval_symbolic(&in_a, true)?;
            let (lhs_s, lhs_div_s, lhs_cancel_s) = code_b_s.eval_symbolic(&in_b, false)?;
            if rhs_raw_s.len() < d || lhs_s.len() < d || lhs_div_s != rhs_div_s {
                return None;
            }
            let mut need_lockstep = rhs_cancel_s || lhs_cancel_s;
            let rhs_s = apply_u_frac(u_out, &rhs_raw_s[..d])?;
            let sig_s = match_frac_vectors(&lhs_s[..d], &rhs_s)?;
            if let Some(planes) = &decoded_planes {
                let (rhs_raw_p, rhs_div_p, rhs_cancel_p) =
                    planes[p_a].as_ref()?.eval_symbolic(&in_a, true)?;
                let (lhs_p, lhs_div_p, lhs_cancel_p) =
                    planes[p_b].as_ref()?.eval_symbolic(&in_b, false)?;
                if rhs_raw_p.len() < d
                    || lhs_p.len() < d
                    || lhs_div_p != rhs_div_p
                    || lhs_div_p != lhs_div_s
                {
                    return None;
                }
                need_lockstep |= rhs_cancel_p || lhs_cancel_p;
                let rhs_p = apply_u_frac(u_out, &rhs_raw_p[..d])?;
                let sig_p = match_frac_vectors(&lhs_p[..d], &rhs_p)?;
                if sig_p != sig_s {
                    return None;
                }
            }
            if need_lockstep {
                if p_a != p_b || !code_a_s.check_lockstep_covariant(&in_a, &in_b) {
                    return None;
                }
                if let Some(planes) = &decoded_planes
                    && !planes[p_a].as_ref()?.check_lockstep_covariant(&in_a, &in_b)
                {
                    return None;
                }
            }
            Some(sig_s)
        })();
        prop_cache.insert(key, res);
        res
    };

    let eval_prop_at_zero = |p_k: usize, d: usize, conjugate: bool| -> Option<DualEval> {
        let ins = build_prop_zero_inputs(d, &interactions.models[p_k])?;
        let (out_s, div_s, cancel_s) = decoded_saved[p_k]
            .as_ref()?
            .eval_symbolic(&ins, conjugate)?;
        if out_s.len() < d || cancel_s {
            return None;
        }
        let out_p = match &decoded_planes {
            Some(planes) => {
                let (op, div_p, cancel_p) = planes[p_k].as_ref()?.eval_symbolic(&ins, conjugate)?;
                if op.len() < d || div_p != div_s || cancel_p {
                    return None;
                }
                Some((op, div_p, cancel_p))
            }
            None => None,
        };
        Some(((out_s, div_s, cancel_s), out_p))
    };

    // Walk steps in execution order.
    for step in &interactions.steps {
        // Group edges by accumulator; conservatively leave the outputs of an
        // accumulator with a zero-weight or zero-input edge uncertified
        // rather than assuming homogeneity or 0 * NaN safety.
        let mut by_acc: HashMap<usize, Vec<(usize, &Edge)>> = HashMap::default();
        let mut refused: BTreeSet<usize> = BTreeSet::new();
        for &(k, ref edges) in &step.groups {
            for e in edges {
                let lc = certs.get(e.left as usize).and_then(|c| *c);
                let rc = certs.get(e.right as usize).and_then(|c| *c);
                if cr_is_zero(&interactions.weights[e.weight as usize])
                    || matches!(lc, Some(SlotCert::Zero { .. }))
                    || matches!(rc, Some(SlotCert::Zero { .. }))
                {
                    refused.insert(e.accumulator as usize);
                    continue;
                }
                by_acc
                    .entry(e.accumulator as usize)
                    .or_default()
                    .push((k, e));
            }
        }
        for acc in &refused {
            by_acc.remove(acc);
        }

        // Index outputs by `(unordered_input_pair, mom, dim, pole)` for O(1) lookup.
        type EdgeSlotPair = ((usize, u32), (usize, u32));
        let canon_pair = |a: (usize, u32), b: (usize, u32)| -> EdgeSlotPair {
            if a <= b { (a, b) } else { (b, a) }
        };
        let mut outputs_by_key: HashMap<(EdgeSlotPair, usize, usize, bool), Vec<usize>> =
            HashMap::default();
        for (o_idx, &(acc, _prop, mom, _start, dim, pole)) in step.outputs.iter().enumerate() {
            if pole && !include_poles {
                continue;
            }
            if let Some(list) = by_acc.get(&acc) {
                for &(_, e) in list {
                    let pair = canon_pair(
                        (e.left as usize, e.left_momentum),
                        (e.right as usize, e.right_momentum),
                    );
                    outputs_by_key
                        .entry((pair, mom, dim, pole))
                        .or_default()
                        .push(o_idx);
                }
            }
        }

        let mut paired = vec![false; step.outputs.len()];
        // `(start, dim, certificate)`; None leaves the range uncertified.
        let mut next_writes: Vec<(usize, usize, Option<SlotCert>)> =
            Vec::with_capacity(step.outputs.len());

        for (o_idx, &(acc, prop, mom, start, dim, pole)) in step.outputs.iter().enumerate() {
            if paired[o_idx] || (pole && !include_poles) {
                continue;
            }
            // An output whose law is not proven (`unproven!`): its range left
            // uncertified, and no later output's partner.
            macro_rules! unproven {
                () => {{
                    paired[o_idx] = true;
                    next_writes.push((start, dim, None));
                    continue;
                }};
            }
            if refused.contains(&acc) {
                unproven!();
            }
            let Some(edges_a) = by_acc.get(&acc) else {
                // Output accumulator receives zero edges: verify propagator on 0
                // across BOTH saved and plane representations.
                let zero = match prop {
                    None => true,
                    Some(p_k) => {
                        eval_prop_at_zero(p_k, dim, false).is_some_and(|((out_s, _, _), out_p)| {
                            out_s[..dim].iter().all(ExactFrac::is_zero)
                                && out_p.is_none_or(|(op, _, _)| {
                                    op[..dim].iter().all(ExactFrac::is_zero)
                                })
                        })
                    }
                };
                if zero {
                    paired[o_idx] = true;
                    next_writes.push((start, dim, Some(SlotCert::Zero { dim })));
                    continue;
                }
                unproven!();
            };

            // Group `edges_a` by canonical unordered input pair.
            let mut groups_a: BTreeMap<EdgeSlotPair, Vec<(usize, &Edge)>> = BTreeMap::new();
            for &(k, e) in edges_a {
                let pair = canon_pair(
                    (e.left as usize, e.left_momentum),
                    (e.right as usize, e.right_momentum),
                );
                groups_a.entry(pair).or_default().push((k, e));
            }
            let (&first_pair, _) = groups_a.iter().next()?;
            let (
                Some(SlotCert::Live {
                    flip_start: fl0, ..
                }),
                Some(SlotCert::Live {
                    flip_start: fl1, ..
                }),
            ) = (
                certs.get(first_pair.0.0).copied().flatten(),
                certs.get(first_pair.1.0).copied().flatten(),
            )
            else {
                unproven!();
            };
            let flipped_first = canon_pair((fl0, first_pair.0.1), (fl1, first_pair.1.1));
            let Some(candidates) = outputs_by_key.get(&(flipped_first, mom, dim, pole)) else {
                unproven!();
            };

            // `matched`: `(o_b, Some((u_out, chi_out)))` for Live, `(o_b, None)` for Zero.
            let mut matched: Option<(usize, Option<(BasisU, GaussUnit)>)> = None;
            for &o_b in candidates {
                if paired[o_b] {
                    continue;
                }
                let (acc_b, prop_b, mom_b, start_b, dim_b, pole_b) = step.outputs[o_b];
                if mom_b != mom || dim_b != dim || pole_b != pole {
                    continue;
                }
                if prop.is_some() != prop_b.is_some() {
                    continue;
                }
                let Some(edges_b) = by_acc.get(&acc_b) else {
                    continue;
                };
                if edges_b.len() != edges_a.len() {
                    continue;
                }
                let mut groups_b: BTreeMap<EdgeSlotPair, Vec<(usize, &Edge)>> = BTreeMap::new();
                for &(k, e) in edges_b {
                    let pair = canon_pair(
                        (e.left as usize, e.left_momentum),
                        (e.right as usize, e.right_momentum),
                    );
                    groups_b.entry(pair).or_default().push((k, e));
                }
                if groups_a.len() != groups_b.len() {
                    continue;
                }
                // Verify every group in `groups_a` maps 1-to-1 to a same-size group in `groups_b`.
                let mut group_pairs = Vec::with_capacity(groups_a.len());
                let mut bijection_ok = true;
                for (&pair_a, list_a) in &groups_a {
                    let (
                        Some(SlotCert::Live { flip_start: f0, .. }),
                        Some(SlotCert::Live { flip_start: f1, .. }),
                    ) = (
                        certs.get(pair_a.0.0).copied().flatten(),
                        certs.get(pair_a.1.0).copied().flatten(),
                    )
                    else {
                        bijection_ok = false;
                        break;
                    };
                    let pair_b = canon_pair((f0, pair_a.0.1), (f1, pair_a.1.1));
                    let Some(list_b) = groups_b.get(&pair_b) else {
                        bijection_ok = false;
                        break;
                    };
                    if list_a.len() != list_b.len() {
                        bijection_ok = false;
                        break;
                    }
                    group_pairs.push((list_a, list_b));
                }
                if !bijection_ok {
                    continue;
                }

                // Try candidate accumulator & output bases `(u_acc, u_out)`.
                for u_acc in BasisU::tree_candidates(dim) {
                    let mut chi_acc: Option<GaussUnit> = None;
                    let mut all_groups_ok = true;
                    for (list_a, list_b) in &group_pairs {
                        let group_phase: Option<Option<GaussUnit>> = if list_a.len() == 1 {
                            let (k_a, e_a) = list_a[0];
                            let (k_b, e_b) = list_b[0];
                            let (
                                Some(SlotCert::Live {
                                    flip_start: fl,
                                    dim: dl,
                                    u: u_l,
                                    phase: chi_l,
                                }),
                                Some(SlotCert::Live {
                                    flip_start: fr,
                                    dim: dr,
                                    u: u_r,
                                    phase: chi_r,
                                }),
                            ) = (
                                certs.get(e_a.left as usize).copied().flatten(),
                                certs.get(e_a.right as usize).copied().flatten(),
                            )
                            else {
                                all_groups_ok = false;
                                break;
                            };
                            if dl != e_a.left_dimension as usize
                                || dr != e_a.right_dimension as usize
                            {
                                all_groups_ok = false;
                                break;
                            }
                            let swapped = if e_b.left as usize == fl
                                && e_b.right as usize == fr
                                && e_b.left_momentum == e_a.left_momentum
                                && e_b.right_momentum == e_a.right_momentum
                            {
                                false
                            } else if e_b.left as usize == fr
                                && e_b.right as usize == fl
                                && e_b.left_momentum == e_a.right_momentum
                                && e_b.right_momentum == e_a.left_momentum
                            {
                                true
                            } else {
                                all_groups_ok = false;
                                break;
                            };
                            let (exp_dl, exp_dr) = if swapped { (dr, dl) } else { (dl, dr) };
                            if e_b.left_dimension as usize != exp_dl
                                || e_b.right_dimension as usize != exp_dr
                            {
                                all_groups_ok = false;
                                break;
                            }
                            let Some(w_ratio) = exact_conj_unit_ratio(
                                &interactions.weights[e_a.weight as usize],
                                &interactions.weights[e_b.weight as usize],
                            ) else {
                                all_groups_ok = false;
                                break;
                            };
                            // `check_vertex_pair` already substitutes `chi_l` and `chi_r`
                            // directly into `K_b`'s symbolic inputs; only the scalar
                            // edge weight ratio multiplies the output outside.
                            match check_vertex_pair(
                                &mut vertex_eval_cache,
                                k_a,
                                k_b,
                                swapped,
                                u_l,
                                chi_l,
                                u_r,
                                chi_r,
                                u_acc,
                            ) {
                                Some(Some(sigma_k)) => Some(Some(w_ratio.mul(sigma_k))),
                                Some(None) => Some(None),
                                None => None,
                            }
                        } else {
                            // Multi-edge sum on the same unordered slot pair:
                            // combine symbolically in exact `ExactFrac` across BOTH
                            // saved and plane kernels with full `(chi_l, chi_r)` inside.
                            let (_, e0) = list_a[0];
                            let (
                                Some(SlotCert::Live {
                                    flip_start: fl,
                                    dim: dl,
                                    u: u_l,
                                    phase: chi_l,
                                }),
                                Some(SlotCert::Live {
                                    flip_start: fr,
                                    dim: dr,
                                    u: u_r,
                                    phase: chi_r,
                                }),
                            ) = (
                                certs.get(e0.left as usize).copied().flatten(),
                                certs.get(e0.right as usize).copied().flatten(),
                            )
                            else {
                                all_groups_ok = false;
                                break;
                            };
                            (|| {
                                let mut a_sig = Vec::with_capacity(list_a.len());
                                for &(k_a, e_a) in *list_a {
                                    let swap_a = e_a.left as usize == e0.right as usize
                                        && e_a.right as usize == e0.left as usize
                                        && e_a.left_momentum == e0.right_momentum
                                        && e_a.right_momentum == e0.left_momentum
                                        && !(e_a.left as usize == e0.left as usize
                                            && e_a.right as usize == e0.right as usize
                                            && e_a.left_momentum == e0.left_momentum
                                            && e_a.right_momentum == e0.right_momentum);
                                    let (exp_dl, exp_dr) = if swap_a { (dr, dl) } else { (dl, dr) };
                                    if e_a.left_dimension as usize != exp_dl
                                        || e_a.right_dimension as usize != exp_dr
                                    {
                                        return None;
                                    }
                                    a_sig.push((k_a, swap_a, e_a.weight));
                                }
                                let mut b_sig = Vec::with_capacity(list_b.len());
                                for &(k_b, e_b) in *list_b {
                                    let swap_b = if e_b.left as usize == fl
                                        && e_b.right as usize == fr
                                        && e_b.left_momentum == e0.left_momentum
                                        && e_b.right_momentum == e0.right_momentum
                                    {
                                        false
                                    } else if e_b.left as usize == fr
                                        && e_b.right as usize == fl
                                        && e_b.left_momentum == e0.right_momentum
                                        && e_b.right_momentum == e0.left_momentum
                                    {
                                        true
                                    } else {
                                        return None;
                                    };
                                    let (exp_dl, exp_dr) = if swap_b { (dr, dl) } else { (dl, dr) };
                                    if e_b.left_dimension as usize != exp_dl
                                        || e_b.right_dimension as usize != exp_dr
                                    {
                                        return None;
                                    }
                                    b_sig.push((k_b, swap_b, e_b.weight));
                                }
                                // Require 1-to-1 matching weight magnitudes (validated
                                // against MAX_COEFF_BITS before squaring) so a
                                // cancelling edge triple `[2^54, 1, -2^54]` cannot
                                // match unrelated magnitudes on the partner.
                                let mut a_mags: Vec<Rational> = Vec::with_capacity(a_sig.len());
                                for &(_, _, wi) in &a_sig {
                                    let w = &interactions.weights[wi as usize];
                                    check_cr(w)?;
                                    let mag = &(&w[0] * &w[0]) + &(&w[1] * &w[1]);
                                    check_rat(&mag)?;
                                    a_mags.push(mag);
                                }
                                let mut b_mags: Vec<Rational> = Vec::with_capacity(b_sig.len());
                                for &(_, _, wi) in &b_sig {
                                    let w = &interactions.weights[wi as usize];
                                    check_cr(w)?;
                                    let mag = &(&w[0] * &w[0]) + &(&w[1] * &w[1]);
                                    check_rat(&mag)?;
                                    b_mags.push(mag);
                                }
                                a_mags.sort();
                                b_mags.sort();
                                if a_mags != b_mags {
                                    return None;
                                }
                                // Preserve exact `step.groups` execution order (no sorting!)
                                // so exact-order edge-by-edge covariance checks the true
                                // IEEE-754 accumulation order.
                                let mkey = (
                                    a_sig.clone(),
                                    b_sig.clone(),
                                    dl,
                                    dr,
                                    u_l,
                                    chi_l,
                                    u_r,
                                    chi_r,
                                    u_acc,
                                );
                                if let Some(&cached) = multi_edge_cache.get(&mkey) {
                                    return cached;
                                }
                                let computed = (|| {
                                    let mut rhs_sum_s = vec![ExactFrac::zero(); dim];
                                    let mut rhs_sum_p = decoded_planes
                                        .as_ref()
                                        .map(|_| vec![ExactFrac::zero(); dim]);
                                    let mut rhs_edges_s = Vec::with_capacity(a_sig.len());
                                    let mut rhs_edges_p = decoded_planes
                                        .as_ref()
                                        .map(|_| Vec::with_capacity(a_sig.len()));
                                    let mut rhs_edge_divs_s: Vec<BTreeSet<ExactPoly>> =
                                        Vec::with_capacity(a_sig.len());
                                    let mut rhs_edge_divs_p: Vec<BTreeSet<ExactPoly>> =
                                        Vec::with_capacity(a_sig.len());
                                    let mut rhs_divs_s: BTreeSet<ExactPoly> = BTreeSet::new();
                                    let mut rhs_divs_p: BTreeSet<ExactPoly> = BTreeSet::new();
                                    let mut rhs_cancel_keys: Vec<(usize, bool)> = Vec::new();
                                    for &(k_a, swap_a, w_idx) in &a_sig {
                                        let ((vals_s, divs_s, cancel_s), vals_p) =
                                            eval_vertex_cached(
                                                &mut vertex_eval_cache,
                                                k_a,
                                                dl,
                                                dr,
                                                None,
                                                None,
                                                swap_a,
                                                true,
                                            )?;
                                        if vals_s.len() < dim {
                                            return None;
                                        }
                                        let mut edge_cancel = cancel_s;
                                        rhs_divs_s.extend(divs_s.iter().cloned());
                                        rhs_edge_divs_s.push(divs_s);
                                        let wc = cr_conj(&interactions.weights[w_idx as usize]);
                                        let mut edge_s = Vec::with_capacity(dim);
                                        for i in 0..dim {
                                            let scaled = vals_s[i].scale_const(&wc)?;
                                            rhs_sum_s[i] = rhs_sum_s[i].add(&scaled)?;
                                            edge_s.push(scaled);
                                        }
                                        rhs_edges_s.push(edge_s);
                                        if let (
                                            Some(rp_acc),
                                            Some(rp_edges),
                                            Some((vp, divs_p, cancel_p)),
                                        ) = (rhs_sum_p.as_mut(), rhs_edges_p.as_mut(), vals_p)
                                        {
                                            if vp.len() < dim {
                                                return None;
                                            }
                                            edge_cancel |= cancel_p;
                                            rhs_divs_p.extend(divs_p.iter().cloned());
                                            rhs_edge_divs_p.push(divs_p);
                                            let mut edge_p = Vec::with_capacity(dim);
                                            for i in 0..dim {
                                                let scaled = vp[i].scale_const(&wc)?;
                                                rp_acc[i] = rp_acc[i].add(&scaled)?;
                                                edge_p.push(scaled);
                                            }
                                            rp_edges.push(edge_p);
                                        }
                                        if edge_cancel {
                                            rhs_cancel_keys.push((k_a, swap_a));
                                        }
                                    }
                                    let mut lhs_sum_s = vec![ExactFrac::zero(); dim];
                                    let mut lhs_sum_p = decoded_planes
                                        .as_ref()
                                        .map(|_| vec![ExactFrac::zero(); dim]);
                                    let mut lhs_edges_s = Vec::with_capacity(b_sig.len());
                                    let mut lhs_edges_p = decoded_planes
                                        .as_ref()
                                        .map(|_| Vec::with_capacity(b_sig.len()));
                                    let mut lhs_edge_divs_s: Vec<BTreeSet<ExactPoly>> =
                                        Vec::with_capacity(b_sig.len());
                                    let mut lhs_edge_divs_p: Vec<BTreeSet<ExactPoly>> =
                                        Vec::with_capacity(b_sig.len());
                                    let mut lhs_divs_s: BTreeSet<ExactPoly> = BTreeSet::new();
                                    let mut lhs_divs_p: BTreeSet<ExactPoly> = BTreeSet::new();
                                    let mut lhs_cancel_keys: Vec<(usize, bool)> = Vec::new();
                                    for &(k_b, swap_b, w_idx) in &b_sig {
                                        let ((vals_s, divs_s, cancel_s), vals_p) =
                                            eval_vertex_cached(
                                                &mut vertex_eval_cache,
                                                k_b,
                                                dl,
                                                dr,
                                                Some((u_l, chi_l)),
                                                Some((u_r, chi_r)),
                                                swap_b,
                                                false,
                                            )?;
                                        if vals_s.len() < dim {
                                            return None;
                                        }
                                        let mut edge_cancel = cancel_s;
                                        lhs_divs_s.extend(divs_s.iter().cloned());
                                        lhs_edge_divs_s.push(divs_s);
                                        let w = &interactions.weights[w_idx as usize];
                                        let mut edge_s = Vec::with_capacity(dim);
                                        for i in 0..dim {
                                            let scaled = vals_s[i].scale_const(w)?;
                                            lhs_sum_s[i] = lhs_sum_s[i].add(&scaled)?;
                                            edge_s.push(scaled);
                                        }
                                        lhs_edges_s.push(edge_s);
                                        if let (
                                            Some(lp_acc),
                                            Some(lp_edges),
                                            Some((vp, divs_p, cancel_p)),
                                        ) = (lhs_sum_p.as_mut(), lhs_edges_p.as_mut(), vals_p)
                                        {
                                            if vp.len() < dim {
                                                return None;
                                            }
                                            edge_cancel |= cancel_p;
                                            lhs_divs_p.extend(divs_p.iter().cloned());
                                            lhs_edge_divs_p.push(divs_p);
                                            let mut edge_p = Vec::with_capacity(dim);
                                            for i in 0..dim {
                                                let scaled = vp[i].scale_const(w)?;
                                                lp_acc[i] = lp_acc[i].add(&scaled)?;
                                                edge_p.push(scaled);
                                            }
                                            lp_edges.push(edge_p);
                                        }
                                        if edge_cancel {
                                            lhs_cancel_keys.push((k_b, swap_b));
                                        }
                                    }
                                    if !rhs_cancel_keys.is_empty() || !lhs_cancel_keys.is_empty() {
                                        rhs_cancel_keys.sort_unstable();
                                        lhs_cancel_keys.sort_unstable();
                                        if rhs_cancel_keys != lhs_cancel_keys {
                                            return None;
                                        }
                                        rhs_cancel_keys.dedup();
                                        for &(k_c, swap_c) in &rhs_cancel_keys {
                                            let in_a = vertex_symbolic_inputs(
                                                dl,
                                                dr,
                                                None,
                                                None,
                                                swap_c,
                                                &interactions.models[k_c],
                                                &model_values,
                                            )?;
                                            let in_b = vertex_symbolic_inputs(
                                                dl,
                                                dr,
                                                Some((u_l, chi_l)),
                                                Some((u_r, chi_r)),
                                                swap_c,
                                                &interactions.models[k_c],
                                                &model_values,
                                            )?;
                                            if !decoded_saved[k_c]
                                                .as_ref()?
                                                .check_lockstep_covariant(&in_a, &in_b)
                                            {
                                                return None;
                                            }
                                            if let Some(planes) = &decoded_planes
                                                && !planes[k_c]
                                                    .as_ref()?
                                                    .check_lockstep_covariant(&in_a, &in_b)
                                            {
                                                return None;
                                            }
                                        }
                                    }
                                    // Exact-order edge-by-edge covariance: when both sides run
                                    // identical `(kernel, orientation)` edges in identical
                                    // execution order with one common `GaussUnit` phase per
                                    // edge, every IEEE-754 accumulator add is bit-exact
                                    // covariant even if terms cancel across edges.
                                    if a_sig.len() == b_sig.len()
                                        && a_sig
                                            .iter()
                                            .zip(&b_sig)
                                            .all(|(a, b)| a.0 == b.0 && a.1 == b.1)
                                    {
                                        let mut common_sig: Option<GaussUnit> = None;
                                        let mut lockstep_ok = true;
                                        for idx in 0..a_sig.len() {
                                            if lhs_edge_divs_s[idx] != rhs_edge_divs_s[idx] {
                                                lockstep_ok = false;
                                                break;
                                            }
                                            let Some(rhs_u_e) =
                                                apply_u_frac(u_acc, &rhs_edges_s[idx])
                                            else {
                                                lockstep_ok = false;
                                                break;
                                            };
                                            let Some(sig_e) =
                                                match_frac_vectors(&lhs_edges_s[idx], &rhs_u_e)
                                            else {
                                                lockstep_ok = false;
                                                break;
                                            };
                                            if let (Some(lp_es), Some(rp_es)) =
                                                (&lhs_edges_p, &rhs_edges_p)
                                            {
                                                if lhs_edge_divs_p[idx] != rhs_edge_divs_p[idx]
                                                    || lhs_edge_divs_p[idx] != lhs_edge_divs_s[idx]
                                                {
                                                    lockstep_ok = false;
                                                    break;
                                                }
                                                let Some(rhs_u_ep) =
                                                    apply_u_frac(u_acc, &rp_es[idx])
                                                else {
                                                    lockstep_ok = false;
                                                    break;
                                                };
                                                if match_frac_vectors(&lp_es[idx], &rhs_u_ep)
                                                    != Some(sig_e)
                                                {
                                                    lockstep_ok = false;
                                                    break;
                                                }
                                            }
                                            if let Some(s) = sig_e {
                                                match common_sig {
                                                    None => common_sig = Some(s),
                                                    Some(prev) if prev == s => {}
                                                    Some(_) => {
                                                        lockstep_ok = false;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if lockstep_ok {
                                            let sum_zero = lhs_sum_s.iter().all(ExactFrac::is_zero);
                                            if sum_zero {
                                                if !rhs_sum_s.iter().all(ExactFrac::is_zero) {
                                                    return None;
                                                }
                                                if let (Some(lp), Some(rp)) =
                                                    (&lhs_sum_p, &rhs_sum_p)
                                                    && (!lp.iter().all(ExactFrac::is_zero)
                                                        || !rp.iter().all(ExactFrac::is_zero))
                                                {
                                                    return None;
                                                }
                                                return Some(None);
                                            }
                                            return Some(common_sig);
                                        }
                                    }
                                    if lhs_divs_s != rhs_divs_s
                                        || !check_no_edge_cancellation(&rhs_edges_s, dim)
                                        || !check_no_edge_cancellation(&lhs_edges_s, dim)
                                    {
                                        return None;
                                    }
                                    let rhs_s = apply_u_frac(u_acc, &rhs_sum_s)?;
                                    let sig_s = match_frac_vectors(&lhs_sum_s, &rhs_s)?;
                                    if let (
                                        Some(lp),
                                        Some(rp_sum),
                                        Some(lp_edges),
                                        Some(rp_edges),
                                    ) = (lhs_sum_p, rhs_sum_p, lhs_edges_p, rhs_edges_p)
                                    {
                                        if lhs_divs_p != rhs_divs_p
                                            || lhs_divs_p != lhs_divs_s
                                            || !check_no_edge_cancellation(&rp_edges, dim)
                                            || !check_no_edge_cancellation(&lp_edges, dim)
                                        {
                                            return None;
                                        }
                                        let rhs_p = apply_u_frac(u_acc, &rp_sum)?;
                                        let sig_p = match_frac_vectors(&lp, &rhs_p)?;
                                        if sig_p != sig_s {
                                            return None;
                                        }
                                    }
                                    Some(sig_s)
                                })();
                                multi_edge_cache.insert(mkey, computed);
                                computed
                            })()
                        };
                        match group_phase {
                            Some(Some(ph)) => match chi_acc {
                                None => chi_acc = Some(ph),
                                Some(prev) if prev == ph => {}
                                Some(_) => {
                                    all_groups_ok = false;
                                    break;
                                }
                            },
                            Some(None) => {}
                            None => {
                                all_groups_ok = false;
                                break;
                            }
                        }
                    }
                    if !all_groups_ok {
                        continue;
                    }
                    let Some(chi_acc) = chi_acc else {
                        // All edge groups cancelled identically to 0: STILL
                        // verify optional propagator `(prop, prop_b)` at 0!
                        match (prop, prop_b) {
                            (None, None) => {
                                matched = Some((o_b, None));
                                break;
                            }
                            (Some(p_a), Some(p_b)) => {
                                let Some(((rhs0_s, rhs0_div_s, _), rhs0_p)) =
                                    eval_prop_at_zero(p_a, dim, true)
                                else {
                                    continue;
                                };
                                let Some(((lhs0_s, lhs0_div_s, _), lhs0_p)) =
                                    eval_prop_at_zero(p_b, dim, false)
                                else {
                                    continue;
                                };
                                if rhs0_div_s != lhs0_div_s {
                                    continue;
                                }
                                let zero_s = rhs0_s[..dim].iter().all(ExactFrac::is_zero)
                                    && lhs0_s[..dim].iter().all(ExactFrac::is_zero);
                                let zero_p = match (&rhs0_p, &lhs0_p) {
                                    (Some((rp, _, _)), Some((lp, _, _))) => {
                                        rp[..dim].iter().all(ExactFrac::is_zero)
                                            && lp[..dim].iter().all(ExactFrac::is_zero)
                                    }
                                    _ => zero_s,
                                };
                                if zero_s && zero_p {
                                    matched = Some((o_b, None));
                                    break;
                                }
                                for u_out in BasisU::tree_candidates(dim) {
                                    if start_b == start && u_out.sq_sign() != GaussUnit::PosOne {
                                        continue;
                                    }
                                    let Some(rhs_u_s) = apply_u_frac(u_out, &rhs0_s[..dim]) else {
                                        continue;
                                    };
                                    let Some(Some(sig_s)) =
                                        match_frac_vectors(&lhs0_s[..dim], &rhs_u_s)
                                    else {
                                        continue;
                                    };
                                    if let (Some((lp, _, _)), Some((rp, _, _))) = (&lhs0_p, &rhs0_p)
                                    {
                                        let Some(rhs_u_p) = apply_u_frac(u_out, &rp[..dim]) else {
                                            continue;
                                        };
                                        if match_frac_vectors(&lp[..dim], &rhs_u_p)
                                            != Some(Some(sig_s))
                                        {
                                            continue;
                                        }
                                    }
                                    matched = Some((o_b, Some((u_out, sig_s))));
                                    break;
                                }
                                if matched.is_some() {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        continue;
                    };
                    // Propagate through optional propagator `(prop, prop_b)` with
                    // `chi_acc` substituted directly inside `P_b`'s symbolic input.
                    match (prop, prop_b) {
                        (None, None) => {
                            if start_b == start && u_acc.sq_sign() != GaussUnit::PosOne {
                                continue;
                            }
                            matched = Some((o_b, Some((u_acc, chi_acc))));
                            break;
                        }
                        (Some(p_a), Some(p_b)) => {
                            for u_out in BasisU::tree_candidates(dim) {
                                if start_b == start && u_out.sq_sign() != GaussUnit::PosOne {
                                    continue;
                                }
                                match check_prop_pair(p_a, p_b, u_acc, chi_acc, u_out) {
                                    Some(Some(chi_out)) => {
                                        matched = Some((o_b, Some((u_out, chi_out))));
                                        break;
                                    }
                                    Some(None) => {
                                        matched = Some((o_b, None));
                                        break;
                                    }
                                    None => {}
                                }
                            }
                            if matched.is_some() {
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if matched.is_some() {
                    break;
                }
            }

            let Some((o_b, live_opt)) = matched else {
                unproven!();
            };
            let start_b = step.outputs[o_b].3;
            paired[o_idx] = true;
            paired[o_b] = true;
            match live_opt {
                Some((u_out, chi_out)) => {
                    next_writes.push((
                        start,
                        dim,
                        Some(SlotCert::Live {
                            flip_start: start_b,
                            dim,
                            u: u_out,
                            phase: chi_out,
                        }),
                    ));
                    if o_b != o_idx {
                        next_writes.push((
                            start_b,
                            dim,
                            Some(SlotCert::Live {
                                flip_start: start,
                                dim,
                                u: u_out,
                                phase: u_out.sq_sign().mul(chi_out),
                            }),
                        ));
                    }
                }
                None => {
                    next_writes.push((start, dim, Some(SlotCert::Zero { dim })));
                    if o_b != o_idx {
                        next_writes.push((start_b, dim, Some(SlotCert::Zero { dim })));
                    }
                }
            }
        }
        // Reject overlapping output writes within the same step, and apply
        // writes via cell-range invalidation so any partial overwrite clears
        // both the overwritten certificate and its partner (an unproven
        // output's range is left without one).
        let mut step_written = vec![false; layout.size];
        for &(start, dim, _) in &next_writes {
            let stop = start.checked_add(dim)?;
            if stop > layout.size {
                return None;
            }
            for cell in &mut step_written[start..stop] {
                if *cell {
                    return None;
                }
                *cell = true;
            }
        }
        for (start, dim, cert) in next_writes {
            invalidate_slot_range(&mut certs, &mut cell_owner, start, dim)?;
            if let Some(cert) = cert {
                certs[start] = Some(cert);
                for cell in &mut cell_owner[start..start + dim] {
                    *cell = Some(start);
                }
            }
        }
    }
    Some(certs)
}

// ------------------------------------ Stage 3: closures, blocks & CT slot laws

#[derive(Clone, Copy, Debug)]
enum BlockCert {
    Live {
        flip_block: usize,
        dim: usize,
        u: BasisU,
        phase: GaussUnit,
    },
    Zero {
        dim: usize,
    },
}

/// Prove exact conjugation certificates for every `TreeProgram::block_rows`
/// entry (including any summed `block_row_terms`).
fn certify_block_rows(
    trees: &TreeProgram,
    born_certs: &[Option<SlotCert>],
) -> Option<Vec<BlockCert>> {
    let n_blocks = trees.block_rows.len();
    let mut terms_of: Vec<Vec<(usize, i32)>> = Vec::with_capacity(n_blocks);
    for &(start, _dim, sign) in &trees.block_rows {
        terms_of.push(vec![(start, sign)]);
    }
    for &(row, start, sign) in &trees.block_row_terms {
        terms_of.get_mut(row)?.push((start, sign));
    }
    // Index block rows by their first state slot for O(1) partner lookup.
    let mut by_first_slot: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    for (b, list) in terms_of.iter().enumerate() {
        let dim = trees.block_rows[b].1;
        if let Some(&(first_start, _)) = list.first() {
            by_first_slot.entry((first_start, dim)).or_default().push(b);
        }
    }

    let mut out: Vec<Option<BlockCert>> = vec![None; n_blocks];
    for b in 0..n_blocks {
        if out[b].is_some() {
            continue;
        }
        let dim = trees.block_rows[b].1;
        let list_a = &terms_of[b];
        if list_a.is_empty() {
            return None;
        }
        // Reject duplicate slots BEFORE checking all-zero so repeated terms or
        // undersized zero slots can never bypass validation.
        let mut seen_a: BTreeSet<usize> = BTreeSet::new();
        for &(s, _) in list_a {
            if !seen_a.insert(s) || s.checked_add(dim)? > trees.state_size {
                return None;
            }
        }
        if list_a.iter().all(|&(s, _)| {
            matches!(
                born_certs.get(s).copied().flatten(),
                Some(SlotCert::Zero { dim: d }) if d == dim
            )
        }) {
            out[b] = Some(BlockCert::Zero { dim });
            continue;
        }
        let mut flipped_slots: Vec<(usize, BasisU, GaussUnit)> = Vec::with_capacity(list_a.len());
        for &(s, sign) in list_a {
            let Some(SlotCert::Live {
                flip_start,
                dim: d,
                u,
                phase,
            }) = born_certs.get(s).copied().flatten()
            else {
                return None;
            };
            if d != dim {
                return None;
            }
            flipped_slots.push((flip_start, u, phase.mul(GaussUnit::from_sign(sign as i8))));
        }
        let u_common = flipped_slots[0].1;
        if flipped_slots.iter().any(|&(_, u, _)| u != u_common) {
            return None;
        }
        let first_flip = flipped_slots[0].0;
        let Some(cands) = by_first_slot.get(&(first_flip, dim)) else {
            return None;
        };
        let mut found: Option<(usize, GaussUnit)> = None;
        for &b2 in cands {
            if out[b2].is_some() && b2 != b {
                continue;
            }
            let list_b = &terms_of[b2];
            if list_b.len() != list_a.len() {
                continue;
            }
            // Require identical summation order (and unique partner slots) so
            // multi-term block rows accumulate bit-identically in binary64.
            let mut seen_b: BTreeSet<usize> = BTreeSet::new();
            let mut block_phase: Option<GaussUnit> = None;
            let mut ok = true;
            for (&(flip_s, _, ph_a), &(s_b, sign_b)) in flipped_slots.iter().zip(list_b) {
                if s_b != flip_s
                    || !seen_b.insert(s_b)
                    || s_b
                        .checked_add(dim)
                        .is_none_or(|stop| stop > trees.state_size)
                {
                    ok = false;
                    break;
                }
                let ph = ph_a.mul(GaussUnit::from_sign(sign_b as i8));
                match block_phase {
                    None => block_phase = Some(ph),
                    Some(prev) if prev == ph => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && let Some(ph) = block_phase {
                if b2 == b && u_common.sq_sign() != GaussUnit::PosOne {
                    continue;
                }
                found = Some((b2, ph));
                break;
            }
        }
        let (b2, ph) = found?;
        out[b] = Some(BlockCert::Live {
            flip_block: b2,
            dim,
            u: u_common,
            phase: ph,
        });
        if b2 != b {
            out[b2] = Some(BlockCert::Live {
                flip_block: b,
                dim,
                u: u_common,
                phase: u_common.sq_sign().mul(ph),
            });
        }
    }
    out.into_iter().collect()
}

/// Evaluate one `plan.kernels[kernel_idx].outputs[0]` symbolically as an
/// `ExactPoly` over oriented partner coordinates `(target_slot_ids, mask_ids)`.
///
/// When `conjugate_consts == true` (evaluating `conj(A)` on row `h`), each
/// certified current `J_s[c]` with law `J_{flip(s)} = χ_s U_s conj(J_s)` is
/// substituted via the exact INVERSE law:
/// `conj(J_s[c]) = conj(χ_s) * (U_s^T J_{flip(s)})[c]`
/// into oriented partner variable `SymVar::slot(target_slot_ids[slot], comp')`.
/// Components are strictly validated against each slot's certified dimension.
#[allow(clippy::too_many_arguments)]
fn eval_closure_kernel_poly(
    kernel: &[super::plan::KernelTerm],
    layout: &[TermInput],
    slot_var_ids: &[usize],
    slot_dims: &[usize],
    slot_transform: &[Option<(BasisU, GaussUnit)>],
    mask_ids: &[usize],
    constants: &[[Rational; 2]],
    conjugate_consts: bool,
) -> Option<ExactPoly> {
    let mut input_polys: Vec<(ExactPoly, GaussUnit)> = Vec::with_capacity(layout.len());
    for inp in layout {
        match *inp {
            TermInput::Momentum { slot, mu } => {
                let var = SymVar::ext_mom(*mask_ids.get(slot)?, mu)?;
                input_polys.push((ExactPoly::var(var), GaussUnit::PosOne));
            }
            TermInput::Current { slot, component } => {
                let dim = *slot_dims.get(slot)?;
                if component >= dim {
                    return None;
                }
                let var_slot = *slot_var_ids.get(slot)?;
                let (comp_mapped, sign, phase) = match *slot_transform.get(slot)? {
                    Some((u, ph)) => {
                        if u.dim() != dim {
                            return None;
                        }
                        let (pi, si) = u.inv_map(component)?;
                        (pi, si, ph.conj())
                    }
                    None => (component, 1, GaussUnit::PosOne),
                };
                let var = SymVar::slot(var_slot, comp_mapped)?;
                input_polys.push((ExactPoly::signed_var(var, sign), phase));
            }
        }
    }
    let mut total = ExactPoly::zero();
    let mut l1_by_mono: BTreeMap<Vec<(SymVar, u16)>, (usize, Rational)> = BTreeMap::new();
    for entry in kernel {
        let c = constants.get(entry.constant)?;
        let c_val = if conjugate_consts {
            cr_conj(c)
        } else {
            c.clone()
        };
        // Validate every monomial input index even if its exponent is 0 or constant is 0.
        for &(pos, _) in &entry.monomial {
            if pos >= input_polys.len() {
                return None;
            }
        }
        if cr_is_zero(&c_val) {
            continue;
        }
        let mut prod = ExactPoly::from_const_checked(c_val)?;
        let mut ph_acc = GaussUnit::PosOne;
        for &(pos, exp) in &entry.monomial {
            let (ref p, ph) = input_polys[pos];
            if exp == 0 {
                continue;
            }
            prod = prod.mul(&p.pow(exp)?)?;
            for _ in 0..(exp % 4) {
                ph_acc = ph_acc.mul(ph);
            }
        }
        if ph_acc != GaussUnit::PosOne {
            prod = prod.scale_gauss(ph_acc);
        }
        for (m, coeff) in &prod.terms {
            let entry_l1 = cr_l1(coeff);
            match l1_by_mono.get_mut(m) {
                Some((cnt, acc)) => {
                    *cnt += 1;
                    *acc = &*acc + &entry_l1;
                    check_rat(acc)?;
                }
                None => {
                    l1_by_mono.insert(m.clone(), (1, entry_l1));
                }
            }
        }
        total.add_assign(&prod)?;
    }
    // Reject catastrophic constant cancellation inside a single closure kernel.
    let cancel_bound = Rational::from(16);
    for (m, (cnt, l1)) in &l1_by_mono {
        if *cnt > 1 {
            let Some(net) = total.terms.get(m) else {
                return None;
            };
            if *l1 > &cancel_bound * &cr_l1(net) {
                return None;
            }
        }
    }
    Some(total)
}

/// Lookup `SlotCert` for a combined Born+CT closure state index (`< state_size`
/// reads `born_certs`, `>= state_size` reads `ct_certs`).
fn lookup_combined_slot(
    idx: usize,
    born_size: usize,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
) -> Option<(usize, SlotCert)> {
    if idx < born_size {
        let cert = born_certs.get(idx).copied().flatten()?;
        let flip = match cert {
            SlotCert::Live { flip_start, .. } => flip_start,
            SlotCert::Zero { .. } => idx,
        };
        Some((flip, cert))
    } else {
        let ct_idx = idx - born_size;
        let cert = ct_certs.get(ct_idx).copied().flatten()?;
        let flip = match cert {
            SlotCert::Live { flip_start, .. } => born_size + flip_start,
            SlotCert::Zero { .. } => idx,
        };
        Some((flip, cert))
    }
}

/// Exact oriented signature of a closure term on one Born row in partner
/// coordinates:
/// - When `transform == true` (row `h`, evaluating `conj(A)`): every state slot
///   `s` maps to its oriented partner `flip(s)`.
/// - When `transform == false` (row `h̄`, evaluating `B`): every state slot `t`
///   remains `t` untransformed.
/// Distinct antipodal currents `s` and `flip(s)` therefore NEVER collapse into
/// the same signature or variable, even across distinct terms.
#[allow(clippy::type_complexity)]
fn closure_term_oriented_key(
    term: &Term,
    row: usize,
    trees: &TreeProgram,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    transform: bool,
) -> Option<
    Option<(
        Vec<(usize, u64)>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<u64>,
    )>,
> {
    let mut orig_slots = Vec::with_capacity(term.blocks.len());
    let mut target_slots = Vec::with_capacity(term.blocks.len());
    let mut slot_dims = Vec::with_capacity(term.blocks.len());
    let mut raw_masks = Vec::with_capacity(term.masks.len());
    let mut sig = Vec::with_capacity(term.blocks.len());
    for (&b_idx, &m_idx) in term.blocks.iter().zip(&term.masks) {
        let Some(state_start) = trees.blocks[b_idx][row] else {
            return Some(None);
        };
        let (flip, cert) =
            lookup_combined_slot(state_start, trees.state_size, born_certs, ct_certs)?;
        let SlotCert::Live { dim, .. } = cert else {
            return None;
        };
        let target = if transform { flip } else { state_start };
        let raw_mask = trees.masks[m_idx];
        orig_slots.push(state_start);
        target_slots.push(target);
        slot_dims.push(dim);
        raw_masks.push(raw_mask);
        sig.push((target, raw_mask));
    }
    sig.sort_unstable();
    Some(Some((sig, orig_slots, target_slots, slot_dims, raw_masks)))
}

/// Exact scalar in `Q[i][√2]` (`even + √2 * odd`), representing one individual
/// closure contribution weight `c * 2^{-power / 2}` without collapsing sums.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sqrt2Coeff {
    even: [Rational; 2],
    odd: [Rational; 2],
}

impl Sqrt2Coeff {
    fn zero() -> Self {
        Self {
            even: [Rational::from(0), Rational::from(0)],
            odd: [Rational::from(0), Rational::from(0)],
        }
    }

    fn is_zero(&self) -> bool {
        cr_is_zero(&self.even) && cr_is_zero(&self.odd)
    }

    fn scale_gauss(&self, g: GaussUnit) -> Self {
        Self {
            even: g.scale_cplx(&self.even),
            odd: g.scale_cplx(&self.odd),
        }
    }

    fn exact_unit_ratio(&self, other: &Self) -> Option<GaussUnit> {
        if self.is_zero() || other.is_zero() {
            return None;
        }
        GaussUnit::ALL
            .into_iter()
            .find(|&g| self.scale_gauss(g) == *other)
    }

    fn from_scaled_sqrt2(c: &[Rational; 2], power: i32) -> Option<Self> {
        let mut out = Self::zero();
        out.add_scaled_sqrt2(c, power)?;
        Some(out)
    }

    fn add_scaled_sqrt2(&mut self, c: &[Rational; 2], power: i32) -> Option<()> {
        if cr_is_zero(c) {
            return Some(());
        }
        if power.unsigned_abs() > MAX_WEIGHT_POWER {
            return None;
        }
        let p = i64::from(power).checked_neg()?;
        let q = p.div_euclid(2);
        let r = p.rem_euclid(2);
        let two = Rational::from(2);
        let scale_2 = if q >= 0 {
            two.pow(u64::try_from(q).ok()?)
        } else {
            Rational::from(1) / two.pow(u64::try_from(-q).ok()?)
        };
        let coeff = [&c[0] * &scale_2, &c[1] * &scale_2];
        check_cr(&coeff)?;
        if r == 0 {
            self.even = cr_add_checked(&self.even, &coeff)?;
        } else {
            self.odd = cr_add_checked(&self.odd, &coeff)?;
        }
        Some(())
    }
}

type ClosureKernelKey = (
    usize,
    usize,
    Vec<usize>,
    Vec<usize>,
    Vec<Option<(BasisU, GaussUnit)>>,
    Vec<usize>,
    bool,
);

#[derive(Default)]
struct ClosurePolyPool {
    by_key: HashMap<ClosureKernelKey, usize>,
    polys: Vec<ExactPoly>,
    rel_cache: HashMap<(usize, usize), Option<GaussUnit>>,
}

impl ClosurePolyPool {
    /// Cached check whether `polys[k1].scale_gauss(g) == polys[k2]` for a unique
    /// `g ∈ GaussUnit`.
    fn poly_ratio(&mut self, k1: usize, k2: usize) -> Option<GaussUnit> {
        if let Some(&cached) = self.rel_cache.get(&(k1, k2)) {
            return cached;
        }
        let p1 = &self.polys[k1];
        let p2 = &self.polys[k2];
        let res = if p1.is_zero() || p2.is_zero() {
            None
        } else {
            GaussUnit::ALL
                .into_iter()
                .find(|&g| p1.equals_scaled(g, p2))
        };
        self.rel_cache.insert((k1, k2), res);
        res
    }

    /// Compare two ordered sequences of individual non-zero contributions
    /// `[(k1_i, c1_i)]` and `[(k2_j, c2_j)]` in exact `Q[i][√2]` algebra while
    /// preserving binary64 numerical correspondence:
    /// - Rejects unequal contribution counts (`[1]` vs `[2^54, 1, -2^54]`).
    /// - Accepts exact order-preserving elementwise conjugate matches (bit-exact
    ///   IEEE 754 correspondence even if individual weights cancel identically).
    /// - Accepts bounded reordered 1-to-1 bijections ONLY when there is no
    ///   catastrophic cancellation (`L1 <= 16 * |net|` on every monomial, and
    ///   non-zero net sum), rejecting reordered `[2^54, 1, -2^54]` vs `[2^54, -2^54, 1]`.
    fn compare_combos(
        &mut self,
        v1: &[(usize, Sqrt2Coeff)],
        v2: &[(usize, Sqrt2Coeff)],
    ) -> Option<Option<GaussUnit>> {
        if v1.is_empty() && v2.is_empty() {
            return Some(None);
        }
        if v1.len() != v2.len() {
            return None;
        }
        let n = v1.len();
        // Case A: exact order-preserving 1-to-1 match.
        let mut order_g: Option<GaussUnit> = None;
        let mut order_ok = true;
        for i in 0..n {
            let (k1, ref c1) = v1[i];
            let (k2, ref c2) = v2[i];
            let (Some(sk), Some(sc)) = (self.poly_ratio(k1, k2), c1.exact_unit_ratio(c2)) else {
                order_ok = false;
                break;
            };
            let g = sk.mul(sc);
            match order_g {
                None => order_g = Some(g),
                Some(prev) if prev == g => {}
                Some(_) => {
                    order_ok = false;
                    break;
                }
            }
        }
        if order_ok && let Some(g) = order_g {
            return Some(Some(g));
        }
        // Case B: bounded reordered 1-to-1 bijection with strict no-cancellation guard.
        if n > 16 {
            return None;
        }
        let mut matched_g: Option<GaussUnit> = None;
        for g in GaussUnit::ALL {
            let mut used = [false; 16];
            let mut all_ok = true;
            for &(k1, ref c1) in v1 {
                let mut found = false;
                for (j, &(k2, ref c2)) in v2.iter().enumerate() {
                    if used[j] {
                        continue;
                    }
                    if let (Some(sk), Some(sc)) = (self.poly_ratio(k1, k2), c1.exact_unit_ratio(c2))
                        && sk.mul(sc) == g
                    {
                        used[j] = true;
                        found = true;
                        break;
                    }
                }
                if !found {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                matched_g = Some(g);
                break;
            }
        }
        let g = matched_g?;
        // Verify no catastrophic cancellation across the reordered sum on `v1`
        // (and by 1-to-1 magnitude equality, identically on `v2`).
        let mut net = Sqrt2Poly::zero();
        let mut l1_even: BTreeMap<Vec<(SymVar, u16)>, Rational> = BTreeMap::new();
        let mut l1_odd: BTreeMap<Vec<(SymVar, u16)>, Rational> = BTreeMap::new();
        for &(k, ref c) in v1 {
            let poly = &self.polys[k];
            if !cr_is_zero(&c.even) {
                net.add_scaled_sqrt2(poly, &c.even, 0)?;
                let c_l1 = cr_l1(&c.even);
                for (m, pc) in &poly.terms {
                    let term_l1 = &c_l1 * &cr_l1(pc);
                    check_rat(&term_l1)?;
                    let entry = l1_even
                        .entry(m.clone())
                        .or_insert_with(|| Rational::from(0));
                    *entry = &*entry + &term_l1;
                    check_rat(entry)?;
                }
            }
            if !cr_is_zero(&c.odd) {
                net.add_scaled_sqrt2(poly, &c.odd, -1)?;
                let c_l1 = cr_l1(&c.odd);
                for (m, pc) in &poly.terms {
                    let term_l1 = &c_l1 * &cr_l1(pc);
                    check_rat(&term_l1)?;
                    let entry = l1_odd.entry(m.clone()).or_insert_with(|| Rational::from(0));
                    *entry = &*entry + &term_l1;
                    check_rat(entry)?;
                }
            }
        }
        if net.is_zero() {
            return None;
        }
        let bound = Rational::from(16);
        for (m, l1) in &l1_even {
            let net_c = net.even.terms.get(m)?;
            if *l1 > &bound * &cr_l1(net_c) {
                return None;
            }
        }
        for (m, l1) in &l1_odd {
            let net_c = net.odd.terms.get(m)?;
            if *l1 > &bound * &cr_l1(net_c) {
                return None;
            }
        }
        Some(Some(g))
    }
}

fn push_combo_entry(
    list: &mut Vec<(usize, Sqrt2Coeff)>,
    k_id: usize,
    wc: &[Rational; 2],
    w_pow: i32,
) -> Option<()> {
    let c = Sqrt2Coeff::from_scaled_sqrt2(wc, w_pow)?;
    if !c.is_zero() {
        list.push((k_id, c));
    }
    Some(())
}

/// Build the exact runtime term execution order of `trees.rs::compile_closures`
/// (grouped in ascending `(term.kernel, term.layout)` order, preserving source
/// index order within each group).
fn closure_exec_order(terms: &[Term]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_by_key(|&t| (terms[t].kernel, terms[t].layout, t));
    order
}

/// Group all active terms on one row by oriented partner `(target_slot, raw_mask)`
/// signature in exact runtime execution order (`exec_order`), interning each
/// symbolic closure kernel polynomial once per worker into `pool`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn group_closure_terms_for_row(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    terms: &[Term],
    exec_order: &[usize],
    row: usize,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    constants: &[[Rational; 2]],
    transform: bool,
    pool: &mut ClosurePolyPool,
) -> Option<HashMap<Vec<(usize, u64)>, Vec<(usize, usize)>>> {
    let mut by_sig: HashMap<Vec<(usize, u64)>, Vec<(usize, usize)>> = HashMap::default();
    for &t_idx in exec_order {
        let term = &terms[t_idx];
        if term.contributions.is_empty() {
            continue;
        }
        let Some((sig, orig_slots, target_slots, slot_dims, raw_masks)) =
            closure_term_oriented_key(term, row, trees, born_certs, ct_certs, transform)?
        else {
            continue;
        };
        let (slot_ids, mask_ids) = intern_sig_vars(&sig, &target_slots, &raw_masks)?;
        let transforms: Vec<Option<(BasisU, GaussUnit)>> = if transform {
            let mut tr = Vec::with_capacity(orig_slots.len());
            for &s in &orig_slots {
                let (_, SlotCert::Live { u, phase, .. }) =
                    lookup_combined_slot(s, trees.state_size, born_certs, ct_certs)?
                else {
                    return None;
                };
                tr.push(Some((u, phase)));
            }
            tr
        } else {
            vec![None; orig_slots.len()]
        };
        let key = (
            term.kernel,
            term.layout,
            slot_ids,
            slot_dims,
            transforms,
            mask_ids,
            transform,
        );
        let k_id = if let Some(&id) = pool.by_key.get(&key) {
            id
        } else {
            let computed = eval_closure_kernel_poly(
                &plan.kernels[key.0].outputs[0],
                &trees.layouts[key.1],
                &key.2,
                &key.3,
                &key.4,
                &key.5,
                constants,
                transform,
            )?;
            let id = pool.polys.len();
            pool.polys.push(computed);
            pool.by_key.insert(key, id);
            id
        };
        if !pool.polys[k_id].is_zero() {
            by_sig.entry(sig).or_default().push((t_idx, k_id));
        }
    }
    Some(by_sig)
}

/// Prove exact algebraic conjugation of Born root closure `trees.terms` on all
/// antipodal row pairs `(h, h2)` and derive `eta_full[h]` for every
/// structurally live row `h`.
#[allow(clippy::too_many_arguments)]
fn certify_born_closure(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    scheme: &ParityScheme,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    leg_chi: &[Vec<GaussUnit>],
    constants: &[[Rational; 2]],
    couplings: &[[Rational; 2]],
) -> Option<Vec<Option<GaussUnit>>> {
    // The Born parity proof must be independent of counterterm state,
    // counterterm model rows, and counterterm pole-mode overwrites.
    if trees
        .terms
        .iter()
        .flat_map(|term| &term.blocks)
        .any(|&block| {
            trees.blocks[block]
                .iter()
                .flatten()
                .any(|&s| s >= trees.state_size)
        })
    {
        return None;
    }
    let rows = plan.rows;
    let half = rows / 2;
    let mut strides = vec![1usize; plan.legs];
    for leg in (0..plan.legs - 1).rev() {
        strides[leg] = strides[leg + 1] * plan.helicities[leg + 1].len();
    }
    let mut prod_chi = Vec::with_capacity(rows);
    for h in 0..rows {
        let mut p = GaussUnit::PosOne;
        for leg in 0..plan.legs {
            let k = (h / strides[leg]) % plan.helicities[leg].len();
            p = p.mul(leg_chi[leg][k]);
        }
        prod_chi.push(p);
    }

    let mut born_contrib_intern: HashMap<&[(usize, usize, usize)], usize> = HashMap::default();
    let mut born_contrib_id: Vec<usize> = Vec::with_capacity(trees.terms.len());
    for term in &trees.terms {
        let next = born_contrib_intern.len();
        let id = *born_contrib_intern
            .entry(term.contributions.as_slice())
            .or_insert(next);
        born_contrib_id.push(id);
    }
    let born_term_sign: Vec<Option<i8>> = trees
        .terms
        .iter()
        .map(|term| {
            let mut acc: i8 = 0;
            for &(c_slot, _comp, w_idx) in &term.contributions {
                let wc = cr_mul_checked(&couplings[c_slot], &trees.weights[w_idx].0)?;
                let s = cr_conj_sign(&wc)?;
                if s == 0 {
                    continue;
                }
                if acc == 0 {
                    acc = s;
                } else if acc != s {
                    return None;
                }
            }
            Some(acc)
        })
        .collect();

    let born_exec_order = closure_exec_order(&trees.terms);
    let live_halves: Vec<usize> = (0..half).filter(|&h| scheme.live_born_rows[h]).collect();
    let per_row: Option<Vec<Option<GaussUnit>>> = live_halves
        .par_iter()
        .map_init(ClosurePolyPool::default, |pool, &h| {
            let h2 = rows - 1 - h;
            let by_sig_h = group_closure_terms_for_row(
                plan,
                trees,
                &trees.terms,
                &born_exec_order,
                h,
                born_certs,
                ct_certs,
                constants,
                true,
                pool,
            )?;
            let by_sig_h2 = group_closure_terms_for_row(
                plan,
                trees,
                &trees.terms,
                &born_exec_order,
                h2,
                born_certs,
                ct_certs,
                constants,
                false,
                pool,
            )?;
            let all_sigs: BTreeSet<&Vec<(usize, u64)>> =
                by_sig_h.keys().chain(by_sig_h2.keys()).collect();
            let mut row_eta_h: Option<GaussUnit> = None;
            let record_eta = |row_eta_h: &mut Option<GaussUnit>, g: GaussUnit| -> Option<()> {
                match *row_eta_h {
                    None => {
                        *row_eta_h = Some(g);
                        Some(())
                    }
                    Some(prev) if prev == g => Some(()),
                    Some(_) => None,
                }
            };

            let mut c1: HashMap<usize, Vec<(usize, Sqrt2Coeff)>> = HashMap::default();
            let mut c2: HashMap<usize, Vec<(usize, Sqrt2Coeff)>> = HashMap::default();
            for sig in all_sigs {
                let l1 = by_sig_h.get(sig).map(Vec::as_slice).unwrap_or(&[]);
                let l2 = by_sig_h2.get(sig).map(Vec::as_slice).unwrap_or(&[]);
                // Exact order-preserving fast path: identical `contributions` slices
                // in identical execution order certify bit-exact IEEE 754 parity
                // in O(l1.len()) without expanding per-component colour weights.
                if l1.len() == l2.len() && !l1.is_empty() {
                    let mut fast_eta: Option<GaussUnit> = None;
                    let mut fast_ok = true;
                    for (&(t1, k1_id), &(t2, k2_id)) in l1.iter().zip(l2) {
                        if born_contrib_id[t1] != born_contrib_id[t2] {
                            fast_ok = false;
                            break;
                        }
                        let Some(s_t) = born_term_sign[t1] else {
                            fast_ok = false;
                            break;
                        };
                        if s_t == 0 {
                            continue;
                        }
                        let Some(sigma_k) = pool.poly_ratio(k1_id, k2_id) else {
                            fast_ok = false;
                            break;
                        };
                        let rel_sign = if (trees.terms[t1].sign < 0) == (trees.terms[t2].sign < 0) {
                            s_t
                        } else {
                            -s_t
                        };
                        let g = GaussUnit::from_sign(rel_sign).mul(sigma_k);
                        if fast_eta.is_none_or(|prev| prev == g)
                            && row_eta_h.is_none_or(|prev| prev == g)
                        {
                            fast_eta = Some(g);
                        } else {
                            fast_ok = false;
                            break;
                        }
                    }
                    if fast_ok && fast_eta.is_none_or(|g| row_eta_h.is_none_or(|prev| prev == g)) {
                        if let Some(g) = fast_eta {
                            record_eta(&mut row_eta_h, g)?;
                        }
                        continue;
                    }
                }
                c1.clear();
                c2.clear();
                for &(t1, k1_id) in l1 {
                    let term1 = &trees.terms[t1];
                    for &(c_slot, comp, w_idx) in &term1.contributions {
                        let c_val = cr_conj(&couplings[c_slot]);
                        let (ref w_val, w_pow) = trees.weights[w_idx];
                        let wc = cr_mul_checked(&c_val, &cr_conj(w_val))?;
                        let wc = if term1.sign < 0 {
                            [-wc[0].clone(), -wc[1].clone()]
                        } else {
                            wc
                        };
                        push_combo_entry(c1.entry(comp).or_default(), k1_id, &wc, w_pow)?;
                    }
                }
                for &(t2, k2_id) in l2 {
                    let term2 = &trees.terms[t2];
                    for &(c_slot, comp, w_idx) in &term2.contributions {
                        let c_val = &couplings[c_slot];
                        let (ref w_val, w_pow) = trees.weights[w_idx];
                        let wc = cr_mul_checked(c_val, w_val)?;
                        let wc = if term2.sign < 0 {
                            [-wc[0].clone(), -wc[1].clone()]
                        } else {
                            wc
                        };
                        push_combo_entry(c2.entry(comp).or_default(), k2_id, &wc, w_pow)?;
                    }
                }
                let comps: BTreeSet<usize> = c1.keys().chain(c2.keys()).copied().collect();
                for comp in comps {
                    let v1 = c1.get(&comp).map(Vec::as_slice).unwrap_or(&[]);
                    let v2 = c2.get(&comp).map(Vec::as_slice).unwrap_or(&[]);
                    if let Some(eta_h) = pool.compare_combos(v1, v2)? {
                        record_eta(&mut row_eta_h, eta_h)?;
                    }
                }
            }
            Some(row_eta_h.map(|eh| eh.mul(prod_chi[h].conj())))
        })
        .collect();

    let per_row = per_row?;
    let mut eta_0: Option<GaussUnit> = None;
    for e0 in per_row.into_iter().flatten() {
        match eta_0 {
            None => eta_0 = Some(e0),
            Some(prev) if prev == e0 => {}
            Some(_) => return None,
        }
    }
    let eta_0 = eta_0?;
    let mut eta_full = vec![None; rows];
    for h in 0..rows {
        if scheme.live_born_rows[h] {
            eta_full[h] = Some(eta_0.mul(prod_chi[h]));
        }
    }
    Some(eta_full)
}

/// The certified Born partner reconstruction of a binding
/// ([`certify_born_partners`]; only that proof constructs one): the Born
/// root closures run on `representatives` (one row of each structurally
/// live antipodal pair), and each pair's other row takes
/// `A_0(partner) = eta * conj(A_0(representative))` component by component.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BornPartners {
    representatives: Vec<bool>,
    /// (representative, partner, eta) per live pair, in the order of the
    /// pair's lower row.
    pairs: Vec<(u32, u32, GaussUnit)>,
}

impl BornPartners {
    /// The rows whose Born root closures run.
    pub fn representatives(&self) -> &[bool] {
        &self.representatives
    }

    /// The rows reconstructed (the partners of the representatives).
    pub fn partners(&self) -> impl Iterator<Item = usize> + '_ {
        self.pairs.iter().map(|&(_, partner, _)| partner as usize)
    }

    /// Fill each partner row of one point's Born amplitudes (`rows x
    /// components`, row major) from its representative's, by exact
    /// component exchange and negation (no multiplication: no rounding, and
    /// an infinity stays an infinity): for `z = x + iy`, `+1: (x, -y)`,
    /// `-1: (-x, y)`, `+i: (y, x)`, `-i: (-y, -x)`.
    pub fn reconstruct<T: Clone + std::ops::Neg<Output = T>>(
        &self,
        amplitudes: &mut [Complex<T>],
        components: usize,
    ) {
        for &(representative, partner, eta) in &self.pairs {
            let (representative, partner) = (representative as usize, partner as usize);
            for c in 0..components {
                let z = &amplitudes[representative * components + c];
                let (x, y) = (z.re.clone(), z.im.clone());
                amplitudes[partner * components + c] = match eta {
                    GaussUnit::PosOne => Complex::new(x, -y),
                    GaussUnit::NegOne => Complex::new(-x, y),
                    GaussUnit::PosI => Complex::new(y, x),
                    GaussUnit::NegI => Complex::new(-y, -x),
                };
            }
        }
    }
}

#[cfg(test)]
impl BornPartners {
    /// A reconstruction record without a proof (tests of the fill's
    /// plumbing): `pairs` of (representative, partner, unit index into
    /// `+1, -1, +i, -i`).
    pub(crate) fn for_tests(rows: usize, pairs: &[(usize, usize, usize)]) -> Self {
        Self {
            representatives: (0..rows)
                .map(|row| pairs.iter().any(|&(rep, _, _)| rep == row))
                .collect(),
            pairs: pairs
                .iter()
                .map(|&(rep, partner, unit)| (rep as u32, partner as u32, GaussUnit::ALL[unit]))
                .collect(),
        }
    }
}

/// One contribution of a row's ordered Born closure stream for one output
/// component: the interned kernel polynomial (none: a constant-free kernel
/// that is exactly zero), the oriented slot signature it is expressed in, and
/// its exact coefficient (sign, coupling and colour weight).
type StreamEntry = (Option<usize>, Vec<(usize, u64)>, Sqrt2Coeff);

/// The ordered stream of every component of one Born row: per group of the
/// execution order ([`TreeProgram::born_closure_order`]) that runs on `row`,
/// its contributions in order, routed to their components. `transform`:
/// the row evaluated conjugated in its partner's slots (see
/// [`closure_term_oriented_key`]), its coefficients conjugated.
#[allow(clippy::too_many_arguments)]
fn born_row_stream(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    order: &[super::trees::ClosureOrderGroup],
    row: usize,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    constants: &[[Rational; 2]],
    couplings: &[[Rational; 2]],
    transform: bool,
    pool: &mut ClosurePolyPool,
) -> Option<BTreeMap<usize, Vec<StreamEntry>>> {
    let mut streams: BTreeMap<usize, Vec<StreamEntry>> = BTreeMap::new();
    for group in order {
        if !*group.rows.get(row)? {
            continue;
        }
        let term = trees.terms.get(group.term)?;
        // The group runs on `row`, so every block of its term is present.
        let (sig, orig_slots, target_slots, slot_dims, raw_masks) =
            closure_term_oriented_key(term, row, trees, born_certs, ct_certs, transform)??;
        let (slot_ids, mask_ids) = intern_sig_vars(&sig, &target_slots, &raw_masks)?;
        let transforms: Vec<Option<(BasisU, GaussUnit)>> = if transform {
            orig_slots
                .iter()
                .map(
                    |&s| match lookup_combined_slot(s, trees.state_size, born_certs, ct_certs)? {
                        (_, SlotCert::Live { u, phase, .. }) => Some(Some((u, phase))),
                        _ => None,
                    },
                )
                .collect::<Option<Vec<_>>>()?
        } else {
            vec![None; orig_slots.len()]
        };
        let key = (
            term.kernel,
            term.layout,
            slot_ids,
            slot_dims,
            transforms,
            mask_ids,
            transform,
        );
        let k_id = match pool.by_key.get(&key) {
            Some(&id) => id,
            None => {
                let computed = eval_closure_kernel_poly(
                    &plan.kernels.get(key.0)?.outputs[0],
                    trees.layouts.get(key.1)?,
                    &key.2,
                    &key.3,
                    &key.4,
                    &key.5,
                    constants,
                    transform,
                )?;
                let id = pool.polys.len();
                pool.polys.push(computed);
                pool.by_key.insert(key, id);
                id
            }
        };
        let kernel = (!pool.polys[k_id].is_zero()).then_some(k_id);
        for &(c_slot, comp, w_idx, sign) in &group.contributions {
            let coupling = couplings.get(c_slot)?;
            let (ref w_val, w_pow) = *trees.weights.get(w_idx)?;
            let wc = if transform {
                cr_mul_checked(&cr_conj(coupling), &cr_conj(w_val))?
            } else {
                cr_mul_checked(coupling, w_val)?
            };
            let wc = if sign < 0 {
                [-wc[0].clone(), -wc[1].clone()]
            } else {
                wc
            };
            let coeff = Sqrt2Coeff::from_scaled_sqrt2(&wc, w_pow)?;
            streams
                .entry(comp)
                .or_default()
                .push((kernel, sig.clone(), coeff));
        }
    }
    Some(streams)
}

/// The phase `eta` with `stream(partner) == eta * conj(stream(representative))`
/// position by position (`rep` is the representative's transformed stream):
/// the same contributions in the same order per component, each with the
/// same oriented slot signature, kernel polynomials and coefficients related
/// by Gaussian units whose product is `eta` at every position. A position
/// whose coefficients are both exactly zero adds an exact zero on both
/// sides (no constraint); any other zero (a kernel polynomial or one
/// coefficient) refuses. `Some(None)`: no position constrains the phase
/// (every contribution is an exact zero). None: no ordered proof (a
/// reordered or regrouped stream is refused even when algebraically equal).
fn ordered_stream_phase(
    pool: &mut ClosurePolyPool,
    rep: &BTreeMap<usize, Vec<StreamEntry>>,
    partner: &BTreeMap<usize, Vec<StreamEntry>>,
) -> Option<Option<GaussUnit>> {
    if rep.len() != partner.len() {
        return None;
    }
    let mut eta: Option<GaussUnit> = None;
    for ((comp_a, a), (comp_b, b)) in rep.iter().zip(partner) {
        if comp_a != comp_b || a.len() != b.len() {
            return None;
        }
        for ((k_a, sig_a, c_a), (k_b, sig_b, c_b)) in a.iter().zip(b) {
            if sig_a != sig_b {
                return None;
            }
            match (c_a.is_zero(), c_b.is_zero()) {
                (true, true) => continue,
                (false, false) => {}
                _ => return None,
            }
            let (Some(k_a), Some(k_b)) = (*k_a, *k_b) else {
                return None;
            };
            let sigma = pool.poly_ratio(k_a, k_b)?;
            let g = sigma.mul(c_a.exact_unit_ratio(c_b)?);
            match eta {
                None => eta = Some(g),
                Some(prev) if prev == g => {}
                Some(_) => return None,
            }
        }
    }
    Some(eta)
}

/// Certify Born partner reconstruction (`BornPartners`) on the representative
/// half `representatives` (one row of each structurally live antipodal
/// pair): per pair, the ordered contribution streams of the actual closure
/// execution order ([`TreeProgram::born_closure_order`]) of the two rows
/// match position by position under the oriented slot transformation
/// ([`ordered_stream_phase`]; algebraic equality of reordered sums does not
/// suffice), with a phase that agrees with the algebraic Born certificate
/// `eta_full` on both rows of the pair (`eta[partner] * conj(eta[rep]) == 1`).
/// None: no reconstruction (the Born closures then run every needed row).
#[allow(clippy::too_many_arguments)]
fn certify_born_partners(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    representatives: &[bool],
    live: &[bool],
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    constants: &[[Rational; 2]],
    couplings: &[[Rational; 2]],
    eta_full: &[Option<GaussUnit>],
) -> Option<BornPartners> {
    let rows = trees.rows;
    if rows < 2
        || !rows.is_multiple_of(2)
        || representatives.len() != rows
        || live.len() != rows
        || eta_full.len() != rows
        || trees.components == 0
        || u32::try_from(rows).is_err()
    {
        return None;
    }
    // The Born closure reads the trees' state only (a counterterm-program
    // slot's pole-mode overwrites are not part of this proof).
    if trees
        .terms
        .iter()
        .flat_map(|term| &term.blocks)
        .any(|&block| {
            trees.blocks[block]
                .iter()
                .flatten()
                .any(|&s| s >= trees.state_size)
        })
    {
        return None;
    }
    let half = rows / 2;
    // One representative per live pair, none of a dead pair.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for h in 0..half {
        let h2 = rows - 1 - h;
        if live[h] != live[h2] {
            return None;
        }
        match (representatives[h], representatives[h2], live[h]) {
            (true, false, true) => pairs.push((h, h2)),
            (false, true, true) => pairs.push((h2, h)),
            (false, false, false) => {}
            _ => return None,
        }
    }
    if pairs.is_empty() {
        return None;
    }
    let order = trees.born_closure_order(plan);
    let phases: Option<Vec<GaussUnit>> = pairs
        .par_iter()
        .map_init(ClosurePolyPool::default, |pool, &(rep, partner)| {
            let a = born_row_stream(
                plan, trees, &order, rep, born_certs, ct_certs, constants, couplings, true, pool,
            )?;
            let b = born_row_stream(
                plan, trees, &order, partner, born_certs, ct_certs, constants, couplings, false,
                pool,
            )?;
            let proven = ordered_stream_phase(pool, &a, &b)?;
            // The algebraic certificate's phase of the pair, on both rows.
            let (eta_rep, eta_partner) = (eta_full[rep]?, eta_full[partner]?);
            if eta_partner.mul(eta_rep.conj()) != GaussUnit::PosOne {
                return None;
            }
            match proven {
                Some(eta) if eta != eta_rep => None,
                _ => Some(eta_rep),
            }
        })
        .collect();
    let phases = phases?;
    Some(BornPartners {
        representatives: (0..rows)
            .map(|row| pairs.iter().any(|&(rep, _)| rep == row))
            .collect(),
        pairs: pairs
            .iter()
            .zip(phases)
            .map(|(&(rep, partner), eta)| (rep as u32, partner as u32, eta))
            .collect(),
    })
}

/// Map each oriented target slot and mask in a closure term to deterministic
/// local indices derived solely from the oriented signature `sig`.
fn intern_sig_vars(
    sig: &[(usize, u64)],
    target_slots: &[usize],
    raw_masks: &[u64],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut uniq_targets: Vec<usize> = sig.iter().map(|&(t, _)| t).collect();
    uniq_targets.sort_unstable();
    uniq_targets.dedup();
    let mut uniq_masks: Vec<u64> = sig.iter().map(|&(_, m)| m).collect();
    uniq_masks.sort_unstable();
    uniq_masks.dedup();

    let mut slot_ids = Vec::with_capacity(target_slots.len());
    for &t in target_slots {
        let pos = uniq_targets.binary_search(&t).ok()?;
        slot_ids.push(pos);
    }
    let mut mask_ids = Vec::with_capacity(raw_masks.len());
    for &m in raw_masks {
        let pos = uniq_masks.binary_search(&m).ok()?;
        mask_ids.push(pos);
    }
    Some((slot_ids, mask_ids))
}

/// Prove exact algebraic conjugation of every counterterm coupling slot
/// `0..ct.couplings` across `ct.terms` and `ct.interference`, returning the
/// exact per-slot runtime phase constraint (`Zero | Real | Imag | Any`).
///
/// Only the contributions to ket components an interference entry reads
/// ([`Interference::read_ket_components`](super::interference::Interference::read_ket_components))
/// enter the proof: any other component meets only zero metric cells, and a
/// term without such a contribution reads no current the proof needs. A
/// closure and its pruned form (`native_trees.prune_program`, which drops
/// those contributions and terms) therefore get the same phases.
#[allow(clippy::too_many_arguments)]
fn certify_counterterm_slots(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    ct: &Counterterms,
    scheme: &ParityScheme,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    eta_full: &[Option<GaussUnit>],
    constants: &[[Rational; 2]],
    only_finite: bool,
) -> Option<Vec<CtSlotPhase>> {
    let rows = plan.rows;
    let half = rows / 2;
    let n_slots = ct.couplings;
    let live_halves: Vec<usize> = (0..half).filter(|&h| scheme.live_born_rows[h]).collect();
    // The terms with their read contributions only (term indices kept).
    let read = ct.interference.read_ket_components(ct.components);
    let terms: Vec<Term> = ct
        .terms
        .iter()
        .map(|term| Term {
            kernel: term.kernel,
            layout: term.layout,
            blocks: term.blocks.clone(),
            masks: term.masks.clone(),
            sign: term.sign,
            contributions: term
                .contributions
                .iter()
                .copied()
                .filter(|&(_, component, _)| read.get(component).copied().unwrap_or(true))
                .collect(),
        })
        .collect();
    let ct_exec_order: Vec<usize> = closure_exec_order(&terms)
        .into_iter()
        .filter(|&t_idx| {
            !only_finite
                || terms[t_idx]
                    .contributions
                    .iter()
                    .any(|&(c_slot, _, _)| ct.finite_slot[c_slot])
        })
        .collect();

    let mut ct_contrib_intern: HashMap<&[(usize, usize, usize)], usize> = HashMap::default();
    let mut ct_contrib_id: Vec<usize> = Vec::with_capacity(terms.len());
    for term in &terms {
        let next = ct_contrib_intern.len();
        let id = *ct_contrib_intern
            .entry(term.contributions.as_slice())
            .or_insert(next);
        ct_contrib_id.push(id);
    }
    let ct_term_slot_signs: Vec<Option<Vec<(usize, i8)>>> = terms
        .iter()
        .map(|term| {
            let mut by_slot: BTreeMap<usize, i8> = BTreeMap::new();
            for &(c_slot, _comp, w_idx) in &term.contributions {
                if only_finite && !ct.finite_slot[c_slot] {
                    continue;
                }
                let s = cr_conj_sign(&trees.weights[w_idx].0)?;
                if s == 0 {
                    continue;
                }
                match by_slot.get(&c_slot).copied() {
                    None => {
                        by_slot.insert(c_slot, s);
                    }
                    Some(prev) if prev == s => {}
                    Some(_) => return None,
                }
            }
            Some(by_slot.into_iter().collect())
        })
        .collect();

    let per_row: Option<Vec<Vec<CtSlotPhase>>> = live_halves
        .par_iter()
        .map_init(ClosurePolyPool::default, |pool, &h| {
            let h2 = rows - 1 - h;
            let eta_h = eta_full[h]?;
            let neg_eta_h = eta_h.mul(GaussUnit::NegOne);
            let mut row_phase = vec![CtSlotPhase::Any; n_slots];
            let merge_phase = |slot: &mut CtSlotPhase, req: CtSlotPhase| {
                *slot = match (*slot, req) {
                    (CtSlotPhase::Any, x) => x,
                    (a, b) if a == b => a,
                    _ => CtSlotPhase::Zero,
                };
            };

            let by_sig_h = group_closure_terms_for_row(
                plan,
                trees,
                &terms,
                &ct_exec_order,
                h,
                born_certs,
                ct_certs,
                constants,
                true,
                pool,
            )?;
            let by_sig_h2 = group_closure_terms_for_row(
                plan,
                trees,
                &terms,
                &ct_exec_order,
                h2,
                born_certs,
                ct_certs,
                constants,
                false,
                pool,
            )?;
            let all_sigs: BTreeSet<&Vec<(usize, u64)>> =
                by_sig_h.keys().chain(by_sig_h2.keys()).collect();

            let mut c1: HashMap<(usize, usize), Vec<(usize, Sqrt2Coeff)>> = HashMap::default();
            let mut c2: HashMap<(usize, usize), Vec<(usize, Sqrt2Coeff)>> = HashMap::default();
            let mut fast_reqs: Vec<(usize, CtSlotPhase)> = Vec::new();
            for sig in all_sigs {
                let l1 = by_sig_h.get(sig).map(Vec::as_slice).unwrap_or(&[]);
                let l2 = by_sig_h2.get(sig).map(Vec::as_slice).unwrap_or(&[]);
                // Exact order-preserving fast path on identical `contributions` slices.
                if l1.len() == l2.len() && !l1.is_empty() {
                    fast_reqs.clear();
                    let mut fast_ok = true;
                    for (&(t1, k1_id), &(t2, k2_id)) in l1.iter().zip(l2) {
                        if ct_contrib_id[t1] != ct_contrib_id[t2] {
                            fast_ok = false;
                            break;
                        }
                        let Some(slot_list) = ct_term_slot_signs[t1].as_deref() else {
                            fast_ok = false;
                            break;
                        };
                        if slot_list.is_empty() {
                            continue;
                        }
                        let Some(sigma_k) = pool.poly_ratio(k1_id, k2_id) else {
                            fast_ok = false;
                            break;
                        };
                        let same_sign = (terms[t1].sign < 0) == (terms[t2].sign < 0);
                        for &(c_slot, s_w) in slot_list {
                            if row_phase[c_slot] == CtSlotPhase::Zero {
                                continue;
                            }
                            let rel_sign = if same_sign { s_w } else { -s_w };
                            let g = GaussUnit::from_sign(rel_sign).mul(sigma_k);
                            let req = if g == eta_h {
                                CtSlotPhase::Real
                            } else if g == neg_eta_h {
                                CtSlotPhase::Imag
                            } else {
                                fast_ok = false;
                                break;
                            };
                            if let Some((_, prev)) = fast_reqs.iter().find(|&&(sl, _)| sl == c_slot)
                            {
                                if *prev != req {
                                    fast_ok = false;
                                    break;
                                }
                            } else {
                                fast_reqs.push((c_slot, req));
                            }
                        }
                        if !fast_ok {
                            break;
                        }
                    }
                    if fast_ok {
                        for &(c_slot, req) in &fast_reqs {
                            merge_phase(&mut row_phase[c_slot], req);
                        }
                        continue;
                    }
                }
                c1.clear();
                c2.clear();
                for &(t1, k1_id) in l1 {
                    let term1 = &terms[t1];
                    for &(c_slot, comp, w_idx) in &term1.contributions {
                        if (only_finite && !ct.finite_slot[c_slot])
                            || row_phase[c_slot] == CtSlotPhase::Zero
                        {
                            continue;
                        }
                        let (ref w_val, w_pow) = trees.weights[w_idx];
                        let wc = cr_conj(w_val);
                        let wc = if term1.sign < 0 {
                            [-wc[0].clone(), -wc[1].clone()]
                        } else {
                            wc
                        };
                        push_combo_entry(c1.entry((c_slot, comp)).or_default(), k1_id, &wc, w_pow)?;
                    }
                }
                for &(t2, k2_id) in l2 {
                    let term2 = &terms[t2];
                    for &(c_slot, comp, w_idx) in &term2.contributions {
                        if (only_finite && !ct.finite_slot[c_slot])
                            || row_phase[c_slot] == CtSlotPhase::Zero
                        {
                            continue;
                        }
                        let (ref w_val, w_pow) = trees.weights[w_idx];
                        let wc = if term2.sign < 0 {
                            [-w_val[0].clone(), -w_val[1].clone()]
                        } else {
                            w_val.clone()
                        };
                        push_combo_entry(c2.entry((c_slot, comp)).or_default(), k2_id, &wc, w_pow)?;
                    }
                }
                let keys: BTreeSet<(usize, usize)> = c1.keys().chain(c2.keys()).copied().collect();
                for key in keys {
                    let c_slot = key.0;
                    if row_phase[c_slot] == CtSlotPhase::Zero {
                        continue;
                    }
                    let v1 = c1.get(&key).map(Vec::as_slice).unwrap_or(&[]);
                    let v2 = c2.get(&key).map(Vec::as_slice).unwrap_or(&[]);
                    match pool.compare_combos(v1, v2) {
                        Some(None) => {}
                        Some(Some(g)) => {
                            let req = if g == eta_h {
                                CtSlotPhase::Real
                            } else if g == neg_eta_h {
                                CtSlotPhase::Imag
                            } else {
                                CtSlotPhase::Zero
                            };
                            merge_phase(&mut row_phase[c_slot], req);
                        }
                        None => {
                            row_phase[c_slot] = CtSlotPhase::Zero;
                        }
                    }
                }
            }
            Some(row_phase)
        })
        .collect();

    let per_row = per_row?;
    let mut slot_phase = vec![CtSlotPhase::Any; n_slots];
    for rp in per_row {
        for (slot, req) in slot_phase.iter_mut().zip(rp) {
            *slot = match (*slot, req) {
                (CtSlotPhase::Any, x) => x,
                (x, CtSlotPhase::Any) => x,
                (a, b) if a == b => a,
                _ => CtSlotPhase::Zero,
            };
        }
    }

    // Intersect with interference `Ket::Born` external-field insertion slots
    // (where `2 Re(c <A0(h̄)|M|A0(h̄)>) == 2 Re(c conj(<A0(h)|M|A0(h)>))`
    // holds for all real `c`) and any `Ket::Vector` explicit coupling slots.
    let (born_slots, vector_slots) = ct.interference.coupling_entry_constraints();
    for slot in born_slots {
        if slot >= n_slots {
            return None;
        }
        slot_phase[slot] = match slot_phase[slot] {
            CtSlotPhase::Any | CtSlotPhase::Real => CtSlotPhase::Real,
            CtSlotPhase::Imag | CtSlotPhase::Zero => CtSlotPhase::Zero,
        };
    }
    for slot in vector_slots {
        if slot >= n_slots {
            return None;
        }
        // Conservative: an extra coupling on a vector ket requires strictly
        // real coupling (if not already constrained otherwise).
        slot_phase[slot] = match slot_phase[slot] {
            CtSlotPhase::Any | CtSlotPhase::Real => CtSlotPhase::Real,
            CtSlotPhase::Imag | CtSlotPhase::Zero => CtSlotPhase::Zero,
        };
    }

    Some(slot_phase)
}

// ------------------------------- Stage 4: exact loop content & family proof

/// Exact symbolic conjugation certificate for one `Content`, indexed by
/// `u_in.loop_slot() * 2 + u_out.loop_slot()`.
/// `Some(phases)` holds the exact `GaussUnit` phase `φ_c(r)` for every content
/// row whose symbolic polynomial `X_c(q, P, J; r)` is non-zero, and `None` ONLY
/// when BOTH `X_c(q, P, J; r)` AND `X_c(q, P, J; flip(r))` are identically zero
/// as symbolic polynomials over ALL `(q, P, J)`!
#[derive(Clone, Default)]
struct ContentCert {
    pairs: [Option<Vec<Option<GaussUnit>>>; 4],
}

impl ContentCert {
    fn is_empty(&self) -> bool {
        self.pairs.iter().all(Option::is_none)
    }

    fn get(&self, u_in: BasisU, u_out: BasisU) -> Option<&[Option<GaussUnit>]> {
        self.pairs[u_in.loop_slot() * 2 + u_out.loop_slot()].as_deref()
    }
}

/// Precomputed vertex entries `(v_orig, v_conj)` for one `ContentTerm` with
/// `term.vertex.is_some()`, already multiplied by `q^fe.exponents`, so each
/// content row only contracts `J[nu]` instead of re-evaluating the vertex.
struct PrecomputedVertexTerm {
    orig: Vec<ExactPoly>,
    conj: Vec<ExactPoly>,
}

fn precompute_content_vertices(
    plan: &LoopProgramV4,
    content: &Content,
    constants: &[[Rational; 2]],
    mask_id_map: &HashMap<u64, usize>,
) -> Option<Vec<Option<PrecomputedVertexTerm>>> {
    let fused_entries = content.open.entries();
    let eval_vertex = |tv: &super::plan::TermVertex, conj: bool| -> Option<Vec<ExactPoly>> {
        let vertex = &plan.vertices[tv.id];
        let mut v_polys = vec![ExactPoly::zero(); vertex.entries.len()];
        let mut v_l1: Vec<BTreeMap<Vec<(SymVar, u16)>, (usize, Rational)>> =
            vec![BTreeMap::new(); vertex.entries.len()];
        for binding in &vertex.bindings {
            let mut in_polys = Vec::with_capacity(binding.inputs.len());
            for &inp in &binding.inputs {
                match inp {
                    KernelInput::Parameter => in_polys.push(None),
                    KernelInput::Loop(mu) if mu < 4 => {
                        in_polys.push(Some(ExactPoly::var(SymVar::shift_p(mu)?)));
                    }
                    KernelInput::Momentum { slot, mu } if mu < 4 => {
                        let mid = *mask_id_map.get(vertex.slots.get(slot)?)?;
                        let var = SymVar::ext_mom(mid, mu)?;
                        in_polys.push(Some(ExactPoly::var(var)));
                    }
                    _ => return None,
                }
            }
            let k = &plan.kernels[binding.kernel];
            for (out_terms, &e_idx) in k.outputs.iter().zip(&binding.entries) {
                let mut acc = ExactPoly::zero();
                let mut l1_by_mono: BTreeMap<Vec<(SymVar, u16)>, (usize, Rational)> =
                    BTreeMap::new();
                for kt in out_terms {
                    let c = constants.get(kt.constant)?;
                    // Match `dress.rs:1197`: validate every monomial input position
                    // (rejecting `Parameter` even when exponent == 0 or constant == 0).
                    for &(pos, _) in &kt.monomial {
                        let _ = in_polys.get(pos)?.as_ref()?;
                    }
                    let c_val = if conj { cr_conj(c) } else { c.clone() };
                    if cr_is_zero(&c_val) {
                        continue;
                    }
                    let mut prod = ExactPoly::from_const_checked(c_val)?;
                    for &(pos, exp) in &kt.monomial {
                        let p = in_polys.get(pos)?.as_ref()?;
                        if exp == 0 {
                            continue;
                        }
                        prod = prod.mul(&p.pow(exp)?)?;
                    }
                    for (m, coeff) in &prod.terms {
                        let entry_l1 = cr_l1(coeff);
                        match l1_by_mono.get_mut(m) {
                            Some((cnt, a)) => {
                                *cnt += 1;
                                *a = &*a + &entry_l1;
                                check_rat(a)?;
                            }
                            None => {
                                l1_by_mono.insert(m.clone(), (1, entry_l1));
                            }
                        }
                    }
                    acc.add_assign(&prod)?;
                }
                let bound = Rational::from(16);
                for (m, (cnt, l1)) in &l1_by_mono {
                    if *cnt > 1 {
                        let Some(net) = acc.terms.get(m) else {
                            return None;
                        };
                        if *l1 > &bound * &cr_l1(net) {
                            return None;
                        }
                    }
                }
                for (m, coeff) in &acc.terms {
                    let entry_l1 = cr_l1(coeff);
                    match v_l1[e_idx].get_mut(m) {
                        Some((cnt, a)) => {
                            *cnt += 1;
                            *a = &*a + &entry_l1;
                            check_rat(a)?;
                        }
                        None => {
                            v_l1[e_idx].insert(m.clone(), (1, entry_l1));
                        }
                    }
                }
                v_polys[e_idx].add_assign(&acc)?;
            }
        }
        // Also reject cancellation across repeated split bindings writing the same entry.
        let bound = Rational::from(16);
        for (e_idx, map) in v_l1.iter().enumerate() {
            for (m, (cnt, l1)) in map {
                if *cnt > 1 {
                    let Some(net) = v_polys[e_idx].terms.get(m) else {
                        return None;
                    };
                    if *l1 > &bound * &cr_l1(net) {
                        return None;
                    }
                }
            }
        }
        // Pre-multiply each non-zero entry by `q^fe.exponents`.
        for (e, &f_idx) in tv.fused.iter().enumerate() {
            if v_polys[e].is_zero() {
                continue;
            }
            let fe = &fused_entries[f_idx];
            for (mu, &exp) in fe.exponents.iter().enumerate() {
                if exp > 0 {
                    v_polys[e] = v_polys[e].mul(&ExactPoly::var(SymVar::loop_q(mu)?).pow(exp)?)?;
                }
            }
        }
        Some(v_polys)
    };
    let mut out = Vec::with_capacity(content.terms.len());
    for term in &content.terms {
        if let Some(tv) = &term.vertex {
            out.push(Some(PrecomputedVertexTerm {
                orig: eval_vertex(tv, false)?,
                conj: eval_vertex(tv, true)?,
            }));
        } else {
            out.push(None);
        }
    }
    Some(out)
}

/// Build the exact symbolic matrix polynomial `M[li][lo](q, P_shift, P_slot, J)`
/// for one content row `row` in oriented partner coordinates, matching
/// `dress.rs::build_factor_of` (`term.vertex` when `Some`, else `term.bindings`).
///
/// When `transform == true` (evaluating `conj(X(r))`), applies `conj` to
/// constants and maps every block current `b` via the exact INVERSE law:
/// `conj(J_b) = conj(χ_b) * U_b^T * J_{flip(b)}`
/// into oriented variable `SymVar::slot(block_id_map[flip(b)], comp')`.
/// When `transform == false` (evaluating `X(r̄)`), every block `b'` keeps its
/// own oriented variable `SymVar::slot(block_id_map[b'], comp)` untransformed.
#[allow(clippy::too_many_arguments)]
fn build_content_row_symbolic(
    plan: &LoopProgramV4,
    content: &Content,
    row: usize,
    term_row_pos: &[Vec<Option<usize>>],
    precomputed: &[Option<PrecomputedVertexTerm>],
    block_certs: &[BlockCert],
    constants: &[[Rational; 2]],
    block_id_map: &HashMap<usize, usize>,
    mask_id_map: &HashMap<u64, usize>,
    transform: bool,
) -> Option<([[ExactPoly; 4]; 4], usize)> {
    let mut mat: [[ExactPoly; 4]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| ExactPoly::zero()));
    let mut entry_l1: [[BTreeMap<Vec<(SymVar, u16)>, (usize, Rational)>; 4]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| BTreeMap::new()));
    let mut active_terms = 0usize;
    let fused_entries = content.open.entries();

    for (t_idx, term) in content.terms.iter().enumerate() {
        let Some(pos) = term_row_pos[t_idx][row] else {
            continue;
        };
        let (_, blocks) = term.rows.get(pos);
        if blocks.len() != term.slots.len() || blocks.len() != term.dimensions.len() {
            return None;
        }
        let mut slot_target_ids: Vec<usize> = Vec::with_capacity(blocks.len());
        let mut slot_dims: Vec<usize> = Vec::with_capacity(blocks.len());
        let mut slot_u: Vec<Option<(BasisU, GaussUnit)>> = Vec::with_capacity(blocks.len());
        let mut any_zero_block = false;
        for (sl, &b_raw) in blocks.iter().enumerate() {
            let b = b_raw as usize;
            match *block_certs.get(b)? {
                BlockCert::Zero { dim } => {
                    if dim != term.dimensions[sl] {
                        return None;
                    }
                    any_zero_block = true;
                    break;
                }
                BlockCert::Live {
                    flip_block,
                    dim,
                    u,
                    phase,
                } => {
                    if dim != term.dimensions[sl] || u.dim() != dim {
                        return None;
                    }
                    let target_b = if transform { flip_block } else { b };
                    let bid = *block_id_map.get(&target_b)?;
                    slot_target_ids.push(bid);
                    slot_dims.push(dim);
                    slot_u.push(if transform { Some((u, phase)) } else { None });
                }
            }
        }
        if any_zero_block {
            if term.vertex.is_some() {
                continue;
            }
            return None;
        }
        active_terms += 1;

        let eval_kernel_input =
            |inp: KernelInput, slots_masks: &[u64]| -> Option<(ExactPoly, GaussUnit)> {
                match inp {
                    KernelInput::Loop(mu) if mu < 4 => {
                        Some((ExactPoly::var(SymVar::shift_p(mu)?), GaussUnit::PosOne))
                    }
                    KernelInput::Momentum { slot, mu } if mu < 4 => {
                        let mid = *mask_id_map.get(slots_masks.get(slot)?)?;
                        Some((ExactPoly::var(SymVar::ext_mom(mid, mu)?), GaussUnit::PosOne))
                    }
                    KernelInput::Current { slot, component } => {
                        let dim = *slot_dims.get(slot)?;
                        if component >= dim {
                            return None;
                        }
                        let bid = *slot_target_ids.get(slot)?;
                        let (comp_mapped, sign, phase) = match *slot_u.get(slot)? {
                            Some((u, ph)) => {
                                let (pi, si) = u.inv_map(component)?;
                                (pi, si, ph.conj())
                            }
                            None => (component, 1, GaussUnit::PosOne),
                        };
                        let var = SymVar::slot(bid, comp_mapped)?;
                        Some((ExactPoly::signed_var(var, sign), phase))
                    }
                    _ => None,
                }
            };

        let eval_kernel_terms = |terms: &[super::plan::KernelTerm],
                                 inputs: &[Option<(ExactPoly, GaussUnit)>]|
         -> Option<ExactPoly> {
            let mut acc = ExactPoly::zero();
            let mut l1_by_mono: BTreeMap<Vec<(SymVar, u16)>, (usize, Rational)> = BTreeMap::new();
            for kt in terms {
                let c = constants.get(kt.constant)?;
                // Match `dress.rs:1197`: validate every monomial input before
                // skipping zero exponents or zero constants.
                for &(pos, _) in &kt.monomial {
                    let _ = inputs.get(pos)?.as_ref()?;
                }
                let c_val = if transform { cr_conj(c) } else { c.clone() };
                if cr_is_zero(&c_val) {
                    continue;
                }
                let mut prod = ExactPoly::from_const_checked(c_val)?;
                let mut ph_acc = GaussUnit::PosOne;
                for &(pos, exp) in &kt.monomial {
                    let (p, ph) = inputs.get(pos)?.as_ref()?;
                    if exp == 0 {
                        continue;
                    }
                    prod = prod.mul(&p.pow(exp)?)?;
                    for _ in 0..(exp % 4) {
                        ph_acc = ph_acc.mul(*ph);
                    }
                }
                if ph_acc != GaussUnit::PosOne {
                    prod = prod.scale_gauss(ph_acc);
                }
                for (m, coeff) in &prod.terms {
                    let e_l1 = cr_l1(coeff);
                    match l1_by_mono.get_mut(m) {
                        Some((cnt, a)) => {
                            *cnt += 1;
                            *a = &*a + &e_l1;
                            check_rat(a)?;
                        }
                        None => {
                            l1_by_mono.insert(m.clone(), (1, e_l1));
                        }
                    }
                }
                acc.add_assign(&prod)?;
            }
            let bound = Rational::from(16);
            for (m, (cnt, l1)) in &l1_by_mono {
                if *cnt > 1 {
                    let Some(net) = acc.terms.get(m) else {
                        return None;
                    };
                    if *l1 > &bound * &cr_l1(net) {
                        return None;
                    }
                }
            }
            Some(acc)
        };

        let mut add_into_entry = |li: usize, lo: usize, term_p: &ExactPoly| -> Option<()> {
            for (m, coeff) in &term_p.terms {
                let e_l1 = cr_l1(coeff);
                match entry_l1[li][lo].get_mut(m) {
                    Some((cnt, a)) => {
                        *cnt += 1;
                        *a = &*a + &e_l1;
                        check_rat(a)?;
                    }
                    None => {
                        entry_l1[li][lo].insert(m.clone(), (1, e_l1));
                    }
                }
            }
            mat[li][lo].add_assign(term_p)?;
            Some(())
        };

        if let Some(tv) = &term.vertex {
            let vertex = &plan.vertices[tv.id];
            let pv = precomputed[t_idx].as_ref()?;
            let v_polys = if transform { &pv.conj } else { &pv.orig };
            let mut j_polys: Vec<(ExactPoly, GaussUnit)> =
                vec![(ExactPoly::one(), GaussUnit::PosOne)];
            for (sl, &dim) in term.dimensions.iter().enumerate() {
                let mut next = Vec::with_capacity(j_polys.len() * dim);
                for (prefix, ph_pre) in &j_polys {
                    for comp in 0..dim {
                        let (jp, jph) = eval_kernel_input(
                            KernelInput::Current {
                                slot: sl,
                                component: comp,
                            },
                            &term.slots,
                        )?;
                        next.push((prefix.mul(&jp)?, ph_pre.mul(jph)));
                    }
                }
                j_polys = next;
            }
            for (e, (&(_b, nu, _bp, _v_exp), &f_idx)) in
                vertex.entries.iter().zip(&tv.fused).enumerate()
            {
                if v_polys[e].is_zero() {
                    continue;
                }
                let fe = &fused_entries[f_idx];
                let (ref jp, jph) = j_polys[nu];
                let mut term_p = v_polys[e].mul(jp)?;
                if jph != GaussUnit::PosOne {
                    term_p = term_p.scale_gauss(jph);
                }
                add_into_entry(fe.loop_in, fe.out, &term_p)?;
            }
        } else {
            for binding in &term.bindings {
                let mut in_polys = Vec::with_capacity(binding.inputs.len());
                for &inp in &binding.inputs {
                    if matches!(inp, KernelInput::Parameter) {
                        in_polys.push(None);
                    } else {
                        in_polys.push(Some(eval_kernel_input(inp, &term.slots)?));
                    }
                }
                let k = &plan.kernels[binding.kernel];
                for (out_terms, &f_idx) in k.outputs.iter().zip(&binding.entries) {
                    let mut p = eval_kernel_terms(out_terms, &in_polys)?;
                    if p.is_zero() {
                        continue;
                    }
                    let fe = &fused_entries[f_idx];
                    for (mu, &exp) in fe.exponents.iter().enumerate() {
                        if exp > 0 {
                            p = p.mul(&ExactPoly::var(SymVar::loop_q(mu)?).pow(exp)?)?;
                        }
                    }
                    add_into_entry(fe.loop_in, fe.out, &p)?;
                }
            }
        }
    }
    // Reject catastrophic AND exact-zero constant cancellation (`[2^54, 1, -2^54, -1]`)
    // across terms of a content row.
    let cancel_bound = Rational::from(65_536);
    for li in 0..content.d_in {
        for lo in 0..content.d_out {
            for (m, (cnt, l1)) in &entry_l1[li][lo] {
                if *cnt > 1 {
                    let Some(net) = mat[li][lo].terms.get(m) else {
                        return None;
                    };
                    if *l1 > &cancel_bound * &cr_l1(net) {
                        return None;
                    }
                }
            }
        }
    }
    Some((mat, active_terms))
}

/// Exact structural key of everything [`certify_single_content`] reads: the
/// content's dimensions, flip rows and fused entries, every term and split
/// vertex with masks and blocks renumbered in the same sorted order the proof
/// uses for its symbolic variables, and the referenced block certificates.
/// Two contents with equal keys run the identical exact computation (same
/// variables, same operation order, same budgets), so they share one result.
fn content_cert_key(
    plan: &LoopProgramV4,
    content: &Content,
    block_certs: &[BlockCert],
) -> Vec<u64> {
    let mut block_ids: BTreeSet<usize> = BTreeSet::new();
    let mut masks: BTreeSet<u64> = BTreeSet::new();
    for term in &content.terms {
        masks.extend(term.slots.iter().copied());
        if let Some(tv) = &term.vertex {
            if let Some(vertex) = plan.vertices.get(tv.id) {
                masks.extend(vertex.slots.iter().copied());
            }
        }
        for (_, blocks) in term.rows.iter() {
            for &b_raw in blocks {
                let b = b_raw as usize;
                if let Some(BlockCert::Live { flip_block, .. }) = block_certs.get(b) {
                    block_ids.insert(b);
                    block_ids.insert(*flip_block);
                }
            }
        }
    }
    let block_id = |b: usize| -> u64 {
        block_ids
            .iter()
            .position(|&x| x == b)
            .map_or(u64::MAX, |i| i as u64)
    };
    let mask_id = |m: u64| -> u64 { masks.range(..m).count() as u64 };
    let basis = |u: BasisU| -> [u64; 2] {
        match u {
            BasisU::Id(d) => [0, d as u64],
            BasisU::Weyl2 => [1, 0],
            BasisU::Dirac4 => [2, 0],
        }
    };
    let input = |key: &mut Vec<u64>, inp: &KernelInput| match *inp {
        KernelInput::Loop(mu) => key.extend([0, mu as u64, 0]),
        KernelInput::Current { slot, component } => key.extend([1, slot as u64, component as u64]),
        KernelInput::Momentum { slot, mu } => key.extend([2, slot as u64, mu as u64]),
        KernelInput::Parameter => key.extend([3, 0, 0]),
    };
    let bindings = |key: &mut Vec<u64>, list: &[super::plan::Binding]| {
        key.push(list.len() as u64);
        for binding in list {
            key.push(binding.kernel as u64);
            key.push(binding.inputs.len() as u64);
            for inp in &binding.inputs {
                input(key, inp);
            }
            key.push(binding.entries.len() as u64);
            key.extend(binding.entries.iter().map(|&e| e as u64));
        }
    };
    let mut key = vec![
        content.d_in as u64,
        content.d_out as u64,
        content.rows as u64,
    ];
    key.push(content.flip_row.len() as u64);
    key.extend(content.flip_row.iter().map(|&r| u64::from(r)));
    let entries = content.open.entries();
    key.push(entries.len() as u64);
    for fe in entries {
        key.extend([fe.loop_in as u64, fe.out as u64]);
        key.extend(fe.exponents.iter().map(|&e| u64::from(e)));
    }
    key.push(content.terms.len() as u64);
    for term in &content.terms {
        key.push(term.slots.len() as u64);
        key.extend(term.slots.iter().map(|&m| mask_id(m)));
        key.push(term.dimensions.len() as u64);
        key.extend(term.dimensions.iter().map(|&d| d as u64));
        bindings(&mut key, &term.bindings);
        match &term.vertex {
            None => key.push(0),
            Some(tv) => match plan.vertices.get(tv.id) {
                None => key.push(1),
                Some(vertex) => {
                    key.extend([
                        2,
                        vertex.width as u64,
                        vertex.d_in as u64,
                        vertex.d_out as u64,
                    ]);
                    key.push(vertex.slots.len() as u64);
                    key.extend(vertex.slots.iter().map(|&m| mask_id(m)));
                    bindings(&mut key, &vertex.bindings);
                    key.push(vertex.entries.len() as u64);
                    for &(b, nu, bp, exps) in &vertex.entries {
                        key.extend([b as u64, nu as u64, bp as u64]);
                        key.extend(exps.iter().map(|&e| u64::from(e)));
                    }
                    key.push(tv.fused.len() as u64);
                    key.extend(tv.fused.iter().map(|&f| f as u64));
                }
            },
        }
        key.push(term.rows.len() as u64);
        for (r, blocks) in term.rows.iter() {
            key.push(r as u64);
            key.push(blocks.len() as u64);
            for &b_raw in blocks {
                let b = b_raw as usize;
                match block_certs.get(b) {
                    None => key.push(0),
                    Some(BlockCert::Zero { dim }) => key.extend([1, *dim as u64]),
                    Some(BlockCert::Live {
                        flip_block,
                        dim,
                        u,
                        phase,
                    }) => {
                        key.extend([2, block_id(b), block_id(*flip_block), *dim as u64]);
                        key.extend(basis(*u));
                        key.push(*phase as u64);
                    }
                }
            }
        }
    }
    key
}

/// Exact algebraic conjugation proof for one `Content` across all rows and all
/// candidate `(u_in, u_out)` bases. Proves `X_c(flip(r)) == phi(r) * U_in *
/// conj(X_c(r)) * U_out^†` identically over all `(q, P_shift, P_slot, J)`.
fn certify_single_content(
    plan: &LoopProgramV4,
    content: &Content,
    block_certs: &[BlockCert],
    constants: &[[Rational; 2]],
) -> Option<ContentCert> {
    let d_in = content.d_in;
    let d_out = content.d_out;
    let mut term_row_pos: Vec<Vec<Option<usize>>> = Vec::with_capacity(content.terms.len());
    // Oriented variable tables: EVERY distinct live block `b` AND its partner
    // `flip_block` gets its own distinct variable ID (never collapsed to `min`).
    let mut block_ids: BTreeSet<usize> = BTreeSet::new();
    let mut masks: BTreeSet<u64> = BTreeSet::new();
    for term in &content.terms {
        for &m in &term.slots {
            masks.insert(m);
        }
        if let Some(tv) = &term.vertex {
            for &m in &plan.vertices[tv.id].slots {
                masks.insert(m);
            }
        }
        let mut row_pos = vec![None; content.rows];
        for (pos, (r, blocks)) in term.rows.iter().enumerate() {
            if r >= content.rows || row_pos[r].is_some() {
                return None;
            }
            row_pos[r] = Some(pos);
            for &b_raw in blocks {
                let b = b_raw as usize;
                if let Some(BlockCert::Live { flip_block, .. }) = block_certs.get(b) {
                    block_ids.insert(b);
                    block_ids.insert(*flip_block);
                }
            }
        }
        term_row_pos.push(row_pos);
    }
    let block_id_map: HashMap<usize, usize> = block_ids
        .into_iter()
        .enumerate()
        .map(|(i, b)| (b, i))
        .collect();
    let mask_id_map: HashMap<u64, usize> =
        masks.into_iter().enumerate().map(|(i, m)| (m, i)).collect();

    let precomputed = precompute_content_vertices(plan, content, constants, &mask_id_map)?;

    let mut row_pairs: Vec<(usize, usize, [[ExactPoly; 4]; 4], [[ExactPoly; 4]; 4])> = Vec::new();
    for r in 0..content.rows {
        let rb = content.flip_row[r] as usize;
        if rb < r {
            continue;
        }
        let (mat_r_conj, terms_r) = build_content_row_symbolic(
            plan,
            content,
            r,
            &term_row_pos,
            &precomputed,
            block_certs,
            constants,
            &block_id_map,
            &mask_id_map,
            true,
        )?;
        let (mat_rb, terms_rb) = build_content_row_symbolic(
            plan,
            content,
            rb,
            &term_row_pos,
            &precomputed,
            block_certs,
            constants,
            &block_id_map,
            &mask_id_map,
            false,
        )?;
        if terms_r != terms_rb {
            return None;
        }
        row_pairs.push((r, rb, mat_r_conj, mat_rb));
    }

    let mut cert = ContentCert::default();
    for &u_in in BasisU::loop_candidates(d_in) {
        for &u_out in BasisU::loop_candidates(d_out) {
            let mut phases: Vec<Option<GaussUnit>> = vec![None; content.rows];
            let mut ok = true;
            let s_sq = u_in.sq_sign().mul(u_out.sq_sign());
            for &(r, rb, ref mat_r_conj, ref mat_rb) in &row_pairs {
                let mut all_z_r = true;
                let mut all_z_rb = true;
                for i in 0..d_in {
                    for j in 0..d_out {
                        if !mat_r_conj[i][j].is_zero() {
                            all_z_r = false;
                        }
                        if !mat_rb[i][j].is_zero() {
                            all_z_rb = false;
                        }
                    }
                }
                if all_z_r && all_z_rb {
                    continue;
                }
                if all_z_r != all_z_rb {
                    ok = false;
                    break;
                }
                let mut matched_phi: Option<GaussUnit> = None;
                for phi in GaussUnit::ALL {
                    let mut entry_ok = true;
                    for i in 0..d_in {
                        let Some((pi, si)) = u_in.checked_map(i) else {
                            entry_ok = false;
                            break;
                        };
                        for j in 0..d_out {
                            let Some((pj, sj)) = u_out.checked_map(j) else {
                                entry_ok = false;
                                break;
                            };
                            let g = phi.mul(GaussUnit::from_sign(si * sj));
                            if !mat_r_conj[pi][pj].equals_scaled(g, &mat_rb[i][j]) {
                                entry_ok = false;
                                break;
                            }
                        }
                        if !entry_ok {
                            break;
                        }
                    }
                    if entry_ok {
                        matched_phi = Some(phi);
                        break;
                    }
                }
                let Some(phi) = matched_phi else {
                    ok = false;
                    break;
                };
                if rb == r && s_sq != GaussUnit::PosOne {
                    ok = false;
                    break;
                }
                phases[r] = Some(phi);
                if rb != r {
                    phases[rb] = Some(s_sq.mul(phi));
                }
            }
            if ok {
                cert.pairs[u_in.loop_slot() * 2 + u_out.loop_slot()] = Some(phases);
            }
        }
    }
    if cert.is_empty() { None } else { Some(cert) }
}

/// Compositional proof over 100% of `plan.families` in exact `GaussUnit`
/// algebra: verifies every trace sub-tree of every family admits a consistent
/// propagator conjugation basis `U_step ∈ {I_1, I_4, U_F}` closing cyclically
/// (`U_out(trace) == U_cut`) and propagating exact row phases to `-1` on every
/// non-identically-zero live link.
fn certify_all_families(
    plan: &LoopProgramV4,
    scheme: &ParityScheme,
    eta_born: &[Option<GaussUnit>],
    certs: &[Option<ContentCert>],
) -> bool {
    let cols = plan.columns;
    (0..plan.families.len())
        .into_par_iter()
        .all(|f| verify_single_family(plan, f, scheme, cols, eta_born, certs))
}

fn verify_single_family(
    plan: &LoopProgramV4,
    family_idx: usize,
    scheme: &ParityScheme,
    cols: usize,
    eta_born: &[Option<GaussUnit>],
    certs: &[Option<ContentCert>],
) -> bool {
    let family = &plan.families[family_idx];
    let n_steps = family.steps.len();
    if n_steps == 0 {
        return true;
    }

    let mut root_of = vec![usize::MAX; n_steps];
    let mut roots = Vec::new();
    for s in (0..n_steps).rev() {
        let step = &family.steps[s];
        if step.trace.is_some() {
            root_of[s] = s;
            roots.push(s);
        }
        let r = root_of[s];
        if r == usize::MAX {
            continue;
        }
        for edge in &step.edges {
            if let Source::Step(child) = edge.source {
                if root_of[child] != usize::MAX && root_of[child] != r {
                    return false;
                }
                root_of[child] = r;
            }
        }
    }

    for root in roots {
        let sub_steps: Vec<usize> = (0..=root).filter(|&s| root_of[s] == root).collect();
        if sub_steps.len() > MAX_SUBTREE_STEPS {
            return false;
        }
        let d_cut = family.steps[root].d_alpha;
        let mut root_ok = false;
        for &u_cut in BasisU::loop_candidates(d_cut) {
            let mut u_step = vec![None; n_steps];
            let mut psi: Vec<Vec<Option<GaussUnit>>> = vec![Vec::new(); n_steps];
            let mut budget = MAX_BACKTRACK_VISITS;
            if solve_subtree(
                plan,
                family,
                &sub_steps,
                0,
                root,
                u_cut,
                scheme,
                cols,
                eta_born,
                certs,
                &mut u_step,
                &mut psi,
                &mut budget,
            ) {
                root_ok = true;
                break;
            }
        }
        if !root_ok {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn solve_subtree(
    plan: &LoopProgramV4,
    family: &super::plan::Family,
    sub_steps: &[usize],
    pos: usize,
    root: usize,
    u_cut: BasisU,
    scheme: &ParityScheme,
    cols: usize,
    eta_born: &[Option<GaussUnit>],
    certs: &[Option<ContentCert>],
    u_step: &mut [Option<BasisU>],
    psi: &mut [Vec<Option<GaussUnit>>],
    budget: &mut usize,
) -> bool {
    if pos == sub_steps.len() {
        return true;
    }
    if *budget == 0 {
        return false;
    }
    *budget -= 1;

    let s = sub_steps[pos];
    let step = &family.steps[s];
    let is_trace = s == root;
    let out_candidates: &[BasisU] = if is_trace {
        std::slice::from_ref(&u_cut)
    } else {
        BasisU::loop_candidates(step.d_out)
    };

    for &u_out in out_candidates {
        let mut step_psi = if is_trace {
            Vec::new()
        } else {
            vec![None; step.rows * cols]
        };
        let mut ok = true;

        let mut apply_link = |source: Source,
                              content_row: usize,
                              input: usize,
                              output: usize,
                              phases: &[Option<GaussUnit>]|
         -> bool {
            let psi_in = match source {
                Source::Leaf(leaf_idx) => {
                    let leaf = &family.leaves[leaf_idx];
                    if plan.leaf_weights[leaf.weight as usize].is_zero() {
                        return true;
                    }
                    let h = input / cols;
                    let col = input % cols;
                    let s_seed = scheme.seed_signs[leaf.seed as usize * cols + col];
                    if s_seed == 0 || !scheme.live_born_rows[h] {
                        return true;
                    }
                    let Some(eta_h) = eta_born[h] else {
                        return false;
                    };
                    eta_h.conj().mul(GaussUnit::from_sign(s_seed))
                }
                Source::Step(child) => match psi[child].get(input).copied().flatten() {
                    Some(p) => p,
                    // Child output was identically zero across all kinematics.
                    None => return true,
                },
            };
            // `phases[content_row] == None` ONLY when `X_c(q, P, J; row)` is
            // identically zero as an exact symbolic polynomial for ALL kinematics!
            let Some(phi) = phases[content_row] else {
                return true;
            };
            let psi_out = psi_in.mul(phi);
            if is_trace {
                psi_out == GaussUnit::NegOne
            } else {
                let Some(slot) = step_psi.get_mut(output) else {
                    return false;
                };
                match *slot {
                    None => {
                        *slot = Some(psi_out);
                        true
                    }
                    Some(existing) => psi_out == existing,
                }
            }
        };

        match &step.split {
            None => {
                for edge in &step.edges {
                    let u_in = match edge.source {
                        Source::Leaf(_) => u_cut,
                        Source::Step(child) => match u_step[child] {
                            Some(u) => u,
                            None => {
                                ok = false;
                                break;
                            }
                        },
                    };
                    let Some(cert) = certs[edge.content].as_ref() else {
                        ok = false;
                        break;
                    };
                    let Some(phases) = cert.get(u_in, u_out) else {
                        ok = false;
                        break;
                    };
                    for link in &edge.links {
                        if !apply_link(
                            edge.source,
                            link.block as usize,
                            link.input as usize,
                            link.output as usize,
                            phases,
                        ) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
            }
            Some(split) => {
                if split.parts.len() != step.edges.len() {
                    ok = false;
                }
                for (edge, parts) in step.edges.iter().zip(&split.parts) {
                    if !ok || parts.len() != plan.contents[edge.content].terms.len() {
                        ok = false;
                        break;
                    }
                    let u_in = match edge.source {
                        Source::Leaf(_) => u_cut,
                        Source::Step(child) => match u_step[child] {
                            Some(u) => u,
                            None => {
                                ok = false;
                                break;
                            }
                        },
                    };
                    for (t_idx, part) in parts.iter().enumerate() {
                        if part.content != edge.content || part.term != t_idx {
                            ok = false;
                            break;
                        }
                        let Some(cert) = certs[part.content].as_ref() else {
                            ok = false;
                            break;
                        };
                        let Some(phases) = cert.get(u_in, u_out) else {
                            ok = false;
                            break;
                        };
                        let term_rows = &plan.contents[part.content].terms[part.term].rows;
                        for link in part.links.iter() {
                            let content_row = term_rows.get(link.block as usize).0;
                            if !apply_link(
                                edge.source,
                                content_row,
                                link.input as usize,
                                link.output as usize,
                                phases,
                            ) {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
            }
        }

        if ok {
            u_step[s] = Some(u_out);
            psi[s] = step_psi;
            if solve_subtree(
                plan,
                family,
                sub_steps,
                pos + 1,
                root,
                u_cut,
                scheme,
                cols,
                eta_born,
                certs,
                u_step,
                psi,
                budget,
            ) {
                return true;
            }
            u_step[s] = None;
            psi[s].clear();
        }
    }
    false
}

// ------------------------------------------------------------- public entry

/// Exact algebraic kernel-level parity certification for one external parameter
/// binding (zero phase-space probes, zero floating-point tolerances,
/// 100% independent of batch momenta and call order).
///
/// Returns the independently proven capabilities when the loop families and
/// the Born law are certified (counterterm halving separately:
/// [`ParityCapabilities::counterterms`]), `Ok(None)` otherwise.
pub fn certify_capabilities(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    bound: &BoundParameters<f64>,
) -> RusticolResult<Option<ParityCapabilities>> {
    let Some(mut scheme) = parity_eligible_scheme(plan, trees) else {
        return Ok(None);
    };
    // Capture and validate the exact bit-level snapshot of every proof-relevant
    // non-counterterm bound value across ALL points of the batch (so crafted
    // or omitted `scale_outputs` metadata cannot leak scale variation).
    let Some(snapshot) = model_reads(&trees.interactions)
        .and_then(|reads| CertifiedBoundSnapshot::from_bound(bound, &reads))
    else {
        return Ok(None);
    };

    // Exact external-leg masses (exact + derived) for source classification.
    let mut exact_masses = bound.trees.masses.clone();
    for (&pdg, &m) in &bound.trees.derived_masses {
        if !m.is_finite() {
            return Ok(None);
        }
        let Ok(r) = Rational::try_from(m) else {
            return Ok(None);
        };
        if check_rat(&r).is_none() {
            return Ok(None);
        }
        exact_masses.insert(pdg, r);
    }

    // Convert scale-independent Born constants and couplings into exact Q[i].
    let Some(constants) = bound
        .constants
        .iter()
        .map(exact_cplx_from_f64)
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let Some(couplings) = bound
        .trees
        .couplings
        .iter()
        .map(exact_cplx_from_f64)
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };

    // Stage 1 + Stage 2 (Born tree interactions).
    if trees
        .interactions
        .steps
        .iter()
        .any(|s| s.outputs.iter().any(|o| o.5))
    {
        return Ok(None);
    }
    let born_layout = StateLayout {
        size: trees.state_size,
        model_offset: trees.model_offset,
        model_block: trees.model_count,
    };
    let Some((born_source_certs, leg_chi)) = certify_sources(
        &trees.sources,
        trees.legs,
        &plan.helicities,
        &exact_masses,
        born_layout,
    ) else {
        return Ok(None);
    };
    let Some(born_certs) = certify_interactions(
        &trees.interactions,
        born_layout,
        &trees.momentum_slots,
        born_source_certs,
        &bound.trees.model[0],
        &[],
        true,
    ) else {
        return Ok(None);
    };

    // Stage 1 + Stage 2 (Counterterm tree interactions, if present): only
    // counterterm halving reads them, so a failure here leaves the loop and
    // Born proofs (which then see no counterterm slot laws) in force. When
    // any CT step output is marked `pole`, certify BOTH `poles = true` and
    // `poles = false` so finite-only runs cannot observe uncertified
    // pre-overwrite state slots.
    let ct_trees_certs = certify_counterterm_trees(plan, trees, bound, &exact_masses);
    let (ct_certs, ct_certs_finite) = match &ct_trees_certs {
        Some((certs, finite)) => (certs.as_slice(), finite.as_deref()),
        None => (&[][..], None),
    };

    // Stage 3: exact algebraic block rows, Born closure, and CT slot laws.
    let Some(block_certs) = certify_block_rows(trees, &born_certs) else {
        return Ok(None);
    };
    // Born parity and Born partner proofs must never rely on counterterm-state
    // certificates (whose validity depends on the counterterm model row and
    // pole mode, neither of which is part of the Born snapshot).
    let Some(eta_full) = certify_born_closure(
        plan,
        trees,
        &scheme,
        &born_certs,
        &[],
        &leg_chi,
        &constants,
        &couplings,
    ) else {
        return Ok(None);
    };
    // Born partner reconstruction on the counterterms' single-leg half (a
    // non-root leg: it also prunes the tree currents only partners read).
    let born_partners = certify_born_partners(
        plan,
        trees,
        &scheme.ct_half_rows,
        &scheme.live_born_rows,
        &born_certs,
        &[],
        &constants,
        &couplings,
        &eta_full,
    );
    let counterterms = match &trees.counterterms {
        None => CtHalving::Absent,
        Some(ct) => {
            // Branch guards reading the scale need no exclusion: every batch
            // checks its own counterterm couplings' phases and counterterm
            // model values against the proof (`CtHalving::holds_for`), and
            // `bind` keeps refusing a point on another branch.
            let eligible = ct_trees_certs.is_some() && ct.interference.is_real_metric();
            // The values the proof read as constants (its scale-dependent
            // entries are free variables: `counterterm_model_terms`).
            let model = counterterm_model_terms(trees).and_then(|(_, pinned)| {
                match bound.trees.counterterm_model.first() {
                    Some(row) => PinnedModel::of(row, &pinned),
                    None => pinned.is_empty().then(|| PinnedModel {
                        width: 0,
                        entries: Vec::new(),
                    }),
                }
            });
            match (eligible, model) {
                (true, Some(model)) => certify_counterterm_phases(
                    plan,
                    trees,
                    ct,
                    &scheme,
                    &born_certs,
                    ct_certs,
                    ct_certs_finite,
                    &eta_full,
                    &constants,
                )
                .map_or(CtHalving::Uncertified, |phases| CtHalving::Certified {
                    phases,
                    model,
                }),
                _ => CtHalving::Uncertified,
            }
        }
    };

    // Stage 4: exact symbolic conjugation over 100% of used loop contents
    // (automatically valid for every real shift `q -> q + P_shift`) and 100%
    // of families.
    let Some(certs_by_content) = induced::certify_used_contents(plan, &block_certs, &constants)
    else {
        return Ok(None);
    };

    if !certify_all_families(plan, &scheme, &eta_full, &certs_by_content) {
        return Ok(None);
    }
    scheme.certified = true;
    Ok(Some(ParityCapabilities {
        scheme,
        snapshot,
        counterterms,
        born_partners,
    }))
}

/// The counterterm program's model entries that depend on the
/// renormalisation scale (the free real variables of its proof, which then
/// holds at every scale) and the entries its proof reads as exact constants
/// (pinned: every point must take the certified values). Empty without a
/// counterterm tree program; None when the program reads the scale without
/// the generation's record of what depends on it.
fn counterterm_model_terms(trees: &TreeProgram) -> Option<(Vec<bool>, Vec<usize>)> {
    let Some(ct_trees) = &trees.counterterm_trees else {
        return Some((Vec::new(), Vec::new()));
    };
    let free = trees.counterterm_model_scale_dependent()?;
    let pinned = model_reads(&ct_trees.interactions)?
        .into_iter()
        .filter(|&i| !free.get(i).copied().unwrap_or(false))
        .collect();
    Some((free, pinned))
}

/// Stage 1 + 2 of the counterterm tree program (sources and interactions,
/// for both pole modes when a step output is pole-only): its slot laws, or
/// None when the program is absent from the batch or a proof fails.
#[allow(clippy::type_complexity)]
fn certify_counterterm_trees(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    bound: &BoundParameters<f64>,
    exact_masses: &BTreeMap<i32, Rational>,
) -> Option<(Vec<Option<SlotCert>>, Option<Vec<Option<SlotCert>>>)> {
    let Some(ct_trees) = &trees.counterterm_trees else {
        return Some((Vec::new(), None));
    };
    let model = bound.trees.counterterm_model.first()?;
    let (free, _) = counterterm_model_terms(trees)?;
    let free = free.as_slice();
    let (ct_source_certs, _) = certify_sources(
        &ct_trees.sources,
        trees.legs,
        &plan.helicities,
        exact_masses,
        ct_trees.layout,
    )?;
    let has_pole_outputs = ct_trees
        .interactions
        .steps
        .iter()
        .any(|s| s.outputs.iter().any(|o| o.5));
    let ct_source_finite = has_pole_outputs.then(|| ct_source_certs.clone());
    // The pole-inclusive and finite-only proofs are independent: run them
    // side by side.
    let (certs, finite) = rayon::join(
        || {
            certify_interactions(
                &ct_trees.interactions,
                ct_trees.layout,
                &ct_trees.momentum_slots,
                ct_source_certs,
                model,
                free,
                true,
            )
        },
        || {
            ct_source_finite.map(|source| {
                certify_interactions(
                    &ct_trees.interactions,
                    ct_trees.layout,
                    &ct_trees.momentum_slots,
                    source,
                    model,
                    free,
                    false,
                )
            })
        },
    );
    let finite = match finite {
        Some(f) => Some(f?),
        None => None,
    };
    Some((certs?, finite))
}

/// The counterterm slot phases of both pole modes (`certify_counterterm_slots`
/// on the pole-inclusive laws, then the finite-only ones where they differ),
/// or None when a proof fails.
#[allow(clippy::too_many_arguments)]
fn certify_counterterm_phases(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    ct: &Counterterms,
    scheme: &ParityScheme,
    born_certs: &[Option<SlotCert>],
    ct_certs: &[Option<SlotCert>],
    ct_certs_finite: Option<&[Option<SlotCert>]>,
    eta_full: &[Option<GaussUnit>],
    constants: &[[Rational; 2]],
) -> Option<Vec<CtSlotPhase>> {
    let (phases, finite_phases) = rayon::join(
        || {
            certify_counterterm_slots(
                plan, trees, ct, scheme, born_certs, ct_certs, eta_full, constants, false,
            )
        },
        || {
            ct_certs_finite.map(|cf| {
                certify_counterterm_slots(
                    plan, trees, ct, scheme, born_certs, cf, eta_full, constants, true,
                )
            })
        },
    );
    let mut phases = phases?;
    if let Some(finite_phases) = finite_phases {
        let finite_phases = finite_phases?;
        for (slot, (p, fp)) in phases.iter_mut().zip(finite_phases).enumerate() {
            if ct.finite_slot[slot] {
                *p = match (*p, fp) {
                    (CtSlotPhase::Any, x) | (x, CtSlotPhase::Any) => x,
                    (a, b) if a == b => a,
                    _ => CtSlotPhase::Zero,
                };
            }
        }
    }
    Some(phases)
}

/// Double every real value in a nested per-point output table (`born_squared`
/// or `counterterms`) in place when parity halving ran only `ct_half_rows`.
pub fn double_real_table<T: FloatLike>(table: &mut Option<Vec<Vec<T>>>) {
    if let Some(points) = table {
        for point in points {
            for val in point {
                let doubled = val.clone() + &*val;
                *val = doubled;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_v2::closure::FamilyNumerator;
    use crate::loop_v2::plan::LoopProgramV4;

    #[test]
    fn born_partners_reconstruct_by_exchange_and_negation_for_every_unit() {
        // Rows 0..4: representatives 0 and 3 (both directions), units by
        // index; components 3 per row.
        let values = [
            Complex::new(1.5_f64, -2.25),
            Complex::new(-0.0, 0.0),
            Complex::new(f64::INFINITY, 1.0),
        ];
        let bits = |z: &Complex<f64>| (z.re.to_bits(), z.im.to_bits());
        for unit in 0..4 {
            let partners = BornPartners::for_tests(4, &[(0, 3, unit), (2, 1, unit)]);
            assert_eq!(partners.representatives(), &[true, false, true, false]);
            assert_eq!(partners.partners().collect::<Vec<_>>(), vec![3, 1]);
            let mut amplitudes = vec![Complex::new(f64::NAN, f64::NAN); 12];
            amplitudes[..3].clone_from_slice(&values);
            amplitudes[6..9].clone_from_slice(&values);
            partners.reconstruct(&mut amplitudes, 3);
            for (c, z) in values.iter().enumerate() {
                let (x, y) = (z.re, z.im);
                let expected = match unit {
                    0 => Complex::new(x, -y),
                    1 => Complex::new(-x, y),
                    2 => Complex::new(y, x),
                    _ => Complex::new(-y, -x),
                };
                assert_eq!(bits(&amplitudes[9 + c]), bits(&expected), "unit {unit}");
                assert_eq!(bits(&amplitudes[3 + c]), bits(&expected), "unit {unit}");
                // Representatives untouched.
                assert_eq!(bits(&amplitudes[c]), bits(z));
                // Finite values agree with eta * conj(z) exactly.
                if x.is_finite() && y.is_finite() {
                    let eta = [
                        Complex::new(1.0, 0.0),
                        Complex::new(-1.0, 0.0),
                        Complex::new(0.0, 1.0),
                        Complex::new(0.0, -1.0),
                    ][unit];
                    let product = eta * z.conj();
                    assert_eq!(product.re, expected.re);
                    assert_eq!(product.im, expected.im);
                }
            }
            // An infinity stays an infinity (a general product gives NaN).
            let infinite = &amplitudes[9 + 2];
            assert!(!infinite.re.is_nan() && !infinite.im.is_nan());
            assert!(infinite.re.is_infinite() || infinite.im.is_infinite());
        }
    }

    /// Streams of single-slot linear kernels `coefficient * J_0`.
    fn stream_entry(
        pool: &mut ClosurePolyPool,
        kernel: Option<[i64; 2]>,
        sig: u64,
        coefficient: [i64; 2],
    ) -> StreamEntry {
        let kernel = kernel.map(|[re, im]| {
            let constant =
                ExactPoly::from_const_checked([Rational::from(re), Rational::from(im)]).unwrap();
            let poly = constant
                .mul(&ExactPoly::var(SymVar::slot(0, 0).unwrap()))
                .unwrap();
            pool.polys.push(poly);
            pool.polys.len() - 1
        });
        let coefficient = Sqrt2Coeff::from_scaled_sqrt2(
            &[
                Rational::from(coefficient[0]),
                Rational::from(coefficient[1]),
            ],
            0,
        )
        .unwrap();
        (kernel, vec![(0, sig)], coefficient)
    }

    fn streams(entries: Vec<(usize, StreamEntry)>) -> BTreeMap<usize, Vec<StreamEntry>> {
        let mut out: BTreeMap<usize, Vec<StreamEntry>> = BTreeMap::new();
        for (component, entry) in entries {
            out.entry(component).or_default().push(entry);
        }
        out
    }

    #[test]
    fn ordered_streams_prove_a_phase_only_position_by_position() {
        let mut pool = ClosurePolyPool::default();
        // Representative (transformed) side: [2^54, 1, -2^54] in order;
        // the partner multiplies each by i.
        let big = 1i64 << 54;
        let rep = streams(vec![
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [big, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [1, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [-big, 0])),
            (1, stream_entry(&mut pool, Some([0, 1]), 7, [3, 0])),
        ]);
        let same_order = streams(vec![
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [big, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [0, 1])),
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [-big, 0])),
            (1, stream_entry(&mut pool, Some([-1, 0]), 7, [3, 0])),
        ]);
        assert_eq!(
            ordered_stream_phase(&mut pool, &rep, &same_order),
            Some(Some(GaussUnit::PosI))
        );
        // The same contributions reordered (an equal exact sum, another
        // rounding): refused.
        let reordered = streams(vec![
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [big, 0])),
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [-big, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [0, 1])),
            (1, stream_entry(&mut pool, Some([-1, 0]), 7, [3, 0])),
        ]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &reordered), None);
        // A conflicting phase on another component: refused.
        let conflicting = streams(vec![
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [big, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [0, 1])),
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [-big, 0])),
            (1, stream_entry(&mut pool, Some([1, 0]), 7, [3, 0])),
        ]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &conflicting), None);
        // Another oriented slot signature at a position: refused.
        let other_sig = streams(vec![
            (0, stream_entry(&mut pool, Some([0, 1]), 8, [big, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [0, 1])),
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [-big, 0])),
            (1, stream_entry(&mut pool, Some([-1, 0]), 7, [3, 0])),
        ]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &other_sig), None);
        // A missing contribution or component: refused.
        let shorter = streams(vec![
            (0, stream_entry(&mut pool, Some([0, 1]), 7, [big, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 7, [0, 1])),
            (1, stream_entry(&mut pool, Some([-1, 0]), 7, [3, 0])),
        ]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &shorter), None);
        let fewer = streams(vec![(1, stream_entry(&mut pool, Some([-1, 0]), 7, [3, 0]))]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &fewer), None);
    }

    #[test]
    fn ordered_streams_skip_only_exact_zero_pairs() {
        let mut pool = ClosurePolyPool::default();
        let rep = streams(vec![
            (0, stream_entry(&mut pool, Some([1, 0]), 1, [0, 0])),
            (0, stream_entry(&mut pool, Some([1, 0]), 1, [2, 0])),
        ]);
        // Both coefficients exactly zero at the first position: no constraint.
        let partner = streams(vec![
            (0, stream_entry(&mut pool, Some([5, 0]), 1, [0, 0])),
            (0, stream_entry(&mut pool, Some([-1, 0]), 1, [2, 0])),
        ]);
        assert_eq!(
            ordered_stream_phase(&mut pool, &rep, &partner),
            Some(Some(GaussUnit::NegOne))
        );
        // One zero coefficient against a nonzero one: refused.
        let asymmetric = streams(vec![
            (0, stream_entry(&mut pool, Some([1, 0]), 1, [1, 0])),
            (0, stream_entry(&mut pool, Some([-1, 0]), 1, [2, 0])),
        ]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &asymmetric), None);
        // An exactly zero kernel with a nonzero coefficient (its rounding
        // residue is not covered): refused.
        let zero_kernel = streams(vec![
            (0, stream_entry(&mut pool, Some([5, 0]), 1, [0, 0])),
            (0, stream_entry(&mut pool, None, 1, [2, 0])),
        ]);
        assert_eq!(ordered_stream_phase(&mut pool, &rep, &zero_kernel), None);
        // Every contribution an exact zero: no phase constraint.
        let all_zero = streams(vec![(0, stream_entry(&mut pool, Some([1, 0]), 1, [0, 0]))]);
        assert_eq!(
            ordered_stream_phase(&mut pool, &all_zero, &all_zero.clone()),
            Some(None)
        );
    }

    #[test]
    fn exact_wavefunction_conjugation_laws_match_wavefunctions_rs() {
        use crate::engine::{
            ext_antiquark_dirac_massive, ext_antiquark_weyl_array, ext_gluon, ext_massive_vector,
            ext_quark_dirac_massive, ext_quark_weyl_array,
        };
        let test_momenta = [
            // Generic off-axis, near -z axis, and exact -z/+z axes (both E > 0 and E < 0).
            [17.3_f64, 4.1, -6.7, 9.2],
            [10.0, 0.2, -0.3, -9.9],
            [10.0, 0.0, 0.0, -10.0],
            [10.0, 0.0, 0.0, 10.0],
        ];
        let check =
            |w1: &[Complex<f64>], w2: &[Complex<f64>], u: BasisU, s: GaussUnit, msg: &str| {
                let d = u.dim();
                for i in 0..d {
                    let (pi, si) = u.checked_map(i).unwrap();
                    let g = s.mul(GaussUnit::from_sign(si));
                    let z = &w1[pi];
                    let (re, im) = match g {
                        GaussUnit::PosOne => (z.re, -z.im),
                        GaussUnit::NegOne => (-z.re, z.im),
                        GaussUnit::PosI => (z.im, z.re),
                        GaussUnit::NegI => (-z.im, -z.re),
                    };
                    let err = (w2[i].re - re).abs().max((w2[i].im - im).abs());
                    assert!(err < 1e-12, "{msg} comp {i}: err={err:.3e}");
                }
            };

        for &base_p in &test_momenta {
            for &negate_momentum in &[false, true] {
                let sgn = if negate_momentum { -1.0 } else { 1.0 };
                // Massless on-shell momentum:
                let p_abs =
                    (base_p[1] * base_p[1] + base_p[2] * base_p[2] + base_p[3] * base_p[3]).sqrt();
                let p0 = [
                    sgn * p_abs,
                    sgn * base_p[1],
                    sgn * base_p[2],
                    sgn * base_p[3],
                ];
                // Massive on-shell momentum (m = 12.5):
                let m = 12.5_f64;
                let e_m = (p_abs * p_abs + m * m).sqrt();
                let pm = [sgn * e_m, sgn * base_p[1], sgn * base_p[2], sgn * base_p[3]];

                // Massless vector
                for h in [-1, 1] {
                    let info = SourceParityInfo {
                        leg: 0,
                        source_helicity: h,
                        state_helicity: h,
                        chirality: 0,
                        start: 0,
                        stop: 4,
                        kind: SourceWaveKind::MasslessVector,
                        mass: Rational::from(0),
                        negate_momentum,
                        crossing_phase: [1.0, 0.0],
                    };
                    let (u, s) = raw_source_conjugation(&info).unwrap();
                    check(&ext_gluon(p0, h), &ext_gluon(p0, -h), u, s, "massless_vec");
                }
                // Massive vector
                for h in [-1, 0, 1] {
                    let info = SourceParityInfo {
                        leg: 0,
                        source_helicity: h,
                        state_helicity: h,
                        chirality: 0,
                        start: 0,
                        stop: 4,
                        kind: SourceWaveKind::MassiveVector,
                        mass: Rational::from((25, 2)),
                        negate_momentum,
                        crossing_phase: [1.0, 0.0],
                    };
                    let (u, s) = raw_source_conjugation(&info).unwrap();
                    check(
                        &ext_massive_vector(pm, h, m),
                        &ext_massive_vector(pm, -h, m),
                        u,
                        s,
                        "massive_vec",
                    );
                }
                // Massless Weyl (quark & antiquark)
                for antiparticle in [false, true] {
                    for h in [-1, 1] {
                        let c = if negate_momentum { -h } else { h };
                        let info = SourceParityInfo {
                            leg: 0,
                            source_helicity: h,
                            state_helicity: h,
                            chirality: c,
                            start: 0,
                            stop: 2,
                            kind: SourceWaveKind::Weyl { antiparticle },
                            mass: Rational::from(0),
                            negate_momentum,
                            crossing_phase: [1.0, 0.0],
                        };
                        let (u, s) = raw_source_conjugation(&info).unwrap();
                        let (w1, w2) = if antiparticle {
                            (
                                ext_antiquark_weyl_array(p0, h, c),
                                ext_antiquark_weyl_array(p0, -h, -c),
                            )
                        } else {
                            (
                                ext_quark_weyl_array(p0, h, c),
                                ext_quark_weyl_array(p0, -h, -c),
                            )
                        };
                        check(&w1, &w2, u, s, "weyl");
                    }
                }
                // Massless & massive Dirac (quark & antiquark)
                for antiparticle in [false, true] {
                    for &(mass, p_use) in &[(0.0_f64, p0), (m, pm)] {
                        for h in [-1, 1] {
                            let info = SourceParityInfo {
                                leg: 0,
                                source_helicity: h,
                                state_helicity: h,
                                chirality: 0,
                                start: 0,
                                stop: 4,
                                kind: SourceWaveKind::Dirac {
                                    antiparticle,
                                    massive: mass > 0.0,
                                },
                                mass: Rational::try_from(mass).unwrap(),
                                negate_momentum,
                                crossing_phase: [1.0, 0.0],
                            };
                            let (u, s) = raw_source_conjugation(&info).unwrap();
                            let (w1, w2) = if antiparticle {
                                (
                                    ext_antiquark_dirac_massive(p_use, h, mass),
                                    ext_antiquark_dirac_massive(p_use, -h, mass),
                                )
                            } else {
                                (
                                    ext_quark_dirac_massive(p_use, h, mass),
                                    ext_quark_dirac_massive(p_use, -h, mass),
                                )
                            };
                            check(&w1, &w2, u, s, "dirac");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn symbolic_content_rejects_momentum_polynomial_and_entry_masking_counterexamples() {
        // Counterexample 1: X = i + (P_0^2 - 1)(P_0^2 - 2) on
        // identical flipped rows -> mixes imaginary constant `i` with real
        // momentum polynomial -> MUST fail exact symbolic conjugation!
        let plan_poly_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":2,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[["loop",0,0]],"outputs":[[[0,[]],[1,[[0,4]]]]]}],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
                         "row_helicities":[[-1],[1]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],
                                   "rows":[[0,[]],[1,[]]],
                                   "bindings":[{"kernel":0,"inputs":[["loop",0,0]],"entries":[0]}]}]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let plan_poly = LoopProgramV4::load(plan_poly_json).unwrap();
        let consts_mixed = vec![
            [Rational::from(0), Rational::from(1)], // i
            [Rational::from(1), Rational::from(0)], // 1
        ];
        assert!(
            certify_single_content(&plan_poly, &plan_poly.contents[0], &[], &consts_mixed)
                .is_none(),
            "i + P_0^4 mixes real and imaginary conjugation signs and must be rejected"
        );
        // Pure imaginary `i + i * P_0^4` passes symbolically with phi = -1.
        let consts_pure = vec![
            [Rational::from(0), Rational::from(1)],
            [Rational::from(0), Rational::from(1)],
        ];
        let ok = certify_single_content(&plan_poly, &plan_poly.contents[0], &[], &consts_pure)
            .expect("pure imaginary polynomial passes symbolically");
        assert_eq!(
            ok.get(BasisU::Id(1), BasisU::Id(1)).unwrap(),
            &[Some(GaussUnit::NegOne), Some(GaussUnit::NegOne)]
        );

        // Counterexample 2: diag(1e12 i, 1, 0, 0) on identical
        // flipped rows -> entry (0, 0) has phase -1, entry (1, 1) has phase +1
        // -> MUST fail exact symbolic entry-by-entry check!
        let plan_mat_json =
            br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":2,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[],"outputs":[[[0,[]]],[[1,[]]]]}],
            "contents":[{"d_in":4,"d_out":4,"degree":0,"rows":2,"mask":1,
                         "row_helicities":[[-1],[1]],
                         "fused":[[0,0,0,0,0,0],[1,1,0,0,0,0]],
                         "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],
                                   "rows":[[0,[]],[1,[]]],
                                   "bindings":[{"kernel":0,"inputs":[],"entries":[0,1]}]}]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":4,"d_out":4,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let plan_mat = LoopProgramV4::load(plan_mat_json).unwrap();
        let consts_diag = vec![
            [Rational::from(0), Rational::from(1_000_000_000_000i64)], // 1e12 i
            [Rational::from(1), Rational::from(0)],                    // 1
        ];
        assert!(
            certify_single_content(&plan_mat, &plan_mat.contents[0], &[], &consts_diag).is_none(),
            "diag(1e12 i, 1, 0, 0) must be rejected entry-by-entry"
        );
    }

    #[test]
    fn ct_slot_phase_guard_enforces_exact_zero_real_imag() {
        let phases = [
            CtSlotPhase::Zero,
            CtSlotPhase::Real,
            CtSlotPhase::Imag,
            CtSlotPhase::Any,
        ];
        let good = vec![vec![
            Complex::new(0.0, 0.0),
            Complex::new(-3.5, 0.0),
            Complex::new(0.0, 2.25),
            Complex::new(1.0, 2.0),
        ]];
        assert!(ct_couplings_match_phases(&good, &phases));
        // Even a 1e-300 imaginary part on a Real slot is rejected.
        let tiny_imag = vec![vec![
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1e-300),
            Complex::new(0.0, 1.0),
            Complex::new(0.0, 0.0),
        ]];
        assert!(!ct_couplings_match_phases(&tiny_imag, &phases));
        let tiny_zero = vec![vec![
            Complex::new(1e-300, 0.0),
            Complex::new(1.0, 0.0),
            Complex::new(0.0, 1.0),
            Complex::new(0.0, 0.0),
        ]];
        assert!(!ct_couplings_match_phases(&tiny_zero, &phases));
    }

    #[test]
    fn solve_subtree_bounds_exponential_backtracking_and_depth() {
        let n_children = 24usize;
        let mut steps_json = Vec::new();
        steps_json.push(
            r#"{"seeded":true,"trace":-1,"out":0,"d_alpha":4,"d_out":4,"degree":0,"rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}"#.to_string(),
        );
        for s in 1..n_children {
            steps_json.push(format!(
                r#"{{"seeded":false,"trace":-1,"out":0,"d_alpha":4,"d_out":4,"degree":0,"rank_in":0,"edges":[{{"leaf":-1,"child":{},"factor":0}}]}}"#,
                s - 1
            ));
        }
        steps_json.push(format!(
            r#"{{"seeded":false,"trace":0,"out":0,"d_alpha":4,"d_out":4,"degree":0,"rank_in":0,"edges":[{{"leaf":-1,"child":{},"factor":1}}]}}"#,
            n_children - 1
        ));
        let plan_json = format!(
            r#"{{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{{"inputs":[],"outputs":[[[0,[]]]]}}],
            "contents":[
                {{"d_in":4,"d_out":4,"degree":0,"rows":1,"mask":0,"row_helicities":[[]],
                  "fused":[[0,0,0,0,0,0]],
                  "terms":[{{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                             "bindings":[{{"kernel":0,"inputs":[],"entries":[0]}}]}}]}},
                {{"d_in":4,"d_out":4,"degree":0,"rows":1,"mask":0,"row_helicities":[[]],
                  "fused":[[0,0,0,0,0,0]],
                  "terms":[{{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                             "bindings":[{{"kernel":0,"inputs":[],"entries":[0]}}]}}]}}
            ],
            "factors":[[0,0],[1,0]],
            "seed_classes":[{{"columns":[[[0,"1","0"]]]}}],
            "seeds":[{{"classes":[[0,"1","0"]]}}],
            "families":[{{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{{"seed":0,"weight":"1"}}],
                         "steps":[{}]}}],
            "forward":null,"merged":null,"column_rows":null}}"#,
            steps_json.join(",")
        );
        let plan = LoopProgramV4::load(plan_json.as_bytes()).unwrap();
        let scheme = ParityScheme {
            live_born_rows: vec![true, true],
            born_rows: vec![true, false],
            ct_half_rows: vec![true, false],
            leg_masks: vec![vec![true, false]],
            family_legs: vec![0],
            seed_signs: vec![1],
            certified: true,
        };
        let eta = vec![Some(GaussUnit::PosOne), Some(GaussUnit::PosOne)];
        let mut cert0 = ContentCert::default();
        for slot in 0..4 {
            cert0.pairs[slot] = Some(vec![Some(GaussUnit::PosOne)]);
        }
        let certs = vec![Some(cert0.clone()), Some(cert0)];
        let t0 = std::time::Instant::now();
        assert!(!certify_all_families(&plan, &scheme, &eta, &certs));
        assert!(
            t0.elapsed().as_secs_f64() < 1.0,
            "bounded backtracking must terminate rapidly"
        );
    }

    #[test]
    fn dirac_basis_preserves_propagator_and_rejects_chiral_projector() {
        // Verify U_F preserves (q_slash + m) in Weyl representation symbolically
        // while rejecting chiral P_L * q_slash.
        let (e, px, py, pz, m) = (
            ExactPoly::var(SymVar::kernel_arg(0).unwrap()),
            ExactPoly::var(SymVar::kernel_arg(1).unwrap()),
            ExactPoly::var(SymVar::kernel_arg(2).unwrap()),
            ExactPoly::var(SymVar::kernel_arg(3).unwrap()),
            ExactPoly::var(SymVar::kernel_arg(4).unwrap()),
        );
        let i_py = py.scale_gauss(GaussUnit::PosI);
        let neg_px = px.scale_gauss(GaussUnit::NegOne);
        let z = ExactPoly::zero();
        let mat = [
            [
                m.clone(),
                z.clone(),
                e.add(&pz).unwrap(),
                px.add(&i_py).unwrap(),
            ],
            [
                z.clone(),
                m.clone(),
                px.sub(&i_py).unwrap(),
                e.sub(&pz).unwrap(),
            ],
            [
                e.sub(&pz).unwrap(),
                neg_px.sub(&i_py).unwrap(),
                m.clone(),
                z.clone(),
            ],
            [
                neg_px.add(&i_py).unwrap(),
                e.add(&pz).unwrap(),
                z.clone(),
                m.clone(),
            ],
        ];
        for i in 0..4 {
            let (pi, si) = BasisU::Dirac4.checked_map(i).unwrap();
            for j in 0..4 {
                let (pj, sj) = BasisU::Dirac4.checked_map(j).unwrap();
                let t = mat[pi][pj]
                    .conj_coeffs()
                    .scale_gauss(GaussUnit::from_sign(si * sj));
                assert_eq!(mat[i][j], t, "symbolic mismatch at ({i}, {j})");
            }
        }
        // Chiral P_L kills lower-left block -> fails U_F symbolically.
        let mut chiral = mat;
        chiral[2][0] = ExactPoly::zero();
        let (p2, s2) = BasisU::Dirac4.checked_map(2).unwrap();
        let (p0, s0) = BasisU::Dirac4.checked_map(0).unwrap();
        let t20 = chiral[p2][p0]
            .conj_coeffs()
            .scale_gauss(GaussUnit::from_sign(s2 * s0));
        assert_ne!(chiral[2][0], t20);
    }

    #[test]
    fn parity_fold_doubles_imag_and_propagates_nonfinite_real() {
        let plan_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[],"outputs":[[[0,[]]]]}],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":1,"mask":0,"row_helicities":[[]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                                   "bindings":[{"kernel":0,"inputs":[],"entries":[0]}]}]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let plan = LoopProgramV4::load(plan_json).unwrap();
        let mut num = FamilyNumerator::<f64>::zeros::<2>(0, &plan.families[0], 1, &0.0);
        num.accumulators[0] = vec![3.5, f64::NAN, -2.25, 1.0];
        num.parity_fold_imag_double::<2>(&0.0);
        assert_eq!(num.lane::<2>(0, 0, 0), vec![Complex::new(0.0, -4.5)]);
        assert_eq!(num.finite_lanes::<2>(), [true, false]);
    }

    #[test]
    fn exact_sqrt_ring_reduces_radicals_and_conjugates_negative_radicands() {
        let two = ExactFrac::from_const([Rational::from(2), Rational::from(0)]).unwrap();
        let s2 = two.sqrt_const(false).unwrap();
        let inv_s2 = s2.pow(-1).unwrap();
        let half_s2 = s2
            .scale_const(&[Rational::from((1, 2)), Rational::from(0)])
            .unwrap();
        assert!(inv_s2.equals_scaled(&half_s2, GaussUnit::PosOne).unwrap());
        assert!(
            s2.mul(&s2)
                .unwrap()
                .equals_scaled(&two, GaussUnit::PosOne)
                .unwrap()
        );
        // `sqrt(-2) = +i sqrt(2)` and `conj(sqrt(-2)) = -i sqrt(2)` -> ratio `-1`.
        let neg_two = ExactFrac::from_const([Rational::from(-2), Rational::from(0)]).unwrap();
        let pos_i_s2 = neg_two.sqrt_const(false).unwrap();
        let neg_i_s2 = neg_two.sqrt_const(true).unwrap();
        assert!(
            pos_i_s2
                .equals_scaled(&neg_i_s2, GaussUnit::NegOne)
                .unwrap()
        );
    }

    #[test]
    fn loader_rejects_duplicate_overflowing_kernel_exponents_and_certifier_rejects_duplicate_term_rows()
     {
        // Overflowing duplicate input exponents in `KernelTerm::monomial` must
        // return an Err on load rather than panicking during closure DAG build.
        let overflow_json = format!(
            r#"{{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{{"inputs":[["loop",0,0]],"outputs":[[[0,[[0,{}],[0,1]]]]]}}],
            "contents":[{{"d_in":1,"d_out":1,"degree":0,"rows":1,"mask":0,"row_helicities":[[]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[{{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                                   "bindings":[{{"kernel":0,"inputs":[["loop",0,0]],"entries":[0]}}]}}]}}],
            "factors":[[0,0]],
            "seed_classes":[{{"columns":[[[0,"1","0"]]]}}],
            "seeds":[{{"classes":[[0,"1","0"]]}}],
            "families":[{{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{{"seed":0,"weight":"1"}}],
                         "steps":[{{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{{"leaf":0,"child":-1,"factor":0}}]}}]}}],
            "forward":null,"merged":null,"column_rows":null}}"#,
            u32::MAX
        );
        assert!(LoopProgramV4::load(overflow_json.as_bytes()).is_err());

        // Duplicate row indices inside `ContentTerm::rows` must be rejected by
        // `certify_single_content` so fused and split paths cannot diverge.
        let dup_row_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[],"outputs":[[[0,[]]]]}],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
                         "row_helicities":[[-1],[1]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],
                                   "rows":[[0,[]],[0,[]],[1,[]]],
                                   "bindings":[{"kernel":0,"inputs":[],"entries":[0]}]}]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let dup_plan = LoopProgramV4::load(dup_row_json).unwrap();
        let consts = vec![[Rational::from(1), Rational::from(0)]];
        assert!(certify_single_content(&dup_plan, &dup_plan.contents[0], &[], &consts).is_none());
    }

    #[test]
    fn oriented_slots_and_inverse_conjugation_reject_false_positives() {
        // distinct antipodal currents `b=0` and `b=1` (`flip(0)=1`)
        // in separate terms `+J_0 - J_1` on row 0 vs `0` on row 1 must NOT collapse
        // to the same symbolic variable and cancel.
        let plan_f1_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":2,"masses":1,"block_rows":[1,1],
            "kernels":[
                {"inputs":[["current",0,0]],"outputs":[[[0,[[0,1]]]]]},
                {"inputs":[["current",0,0]],"outputs":[[[1,[[0,1]]]]]}
            ],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
                         "row_helicities":[[-1],[1]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[
                           {"slots":[1],"dimensions":[1],"vertex":-1,"split":[],
                            "rows":[[0,[0]]],
                            "bindings":[{"kernel":0,"inputs":[["current",0,0]],"entries":[0]}]},
                           {"slots":[1],"dimensions":[1],"vertex":-1,"split":[],
                            "rows":[[0,[1]]],
                            "bindings":[{"kernel":1,"inputs":[["current",0,0]],"entries":[0]}]}
                         ]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let plan_f1 = LoopProgramV4::load(plan_f1_json).unwrap();
        let blocks_f1 = vec![
            BlockCert::Live {
                flip_block: 1,
                dim: 1,
                u: BasisU::Id(1),
                phase: GaussUnit::PosOne,
            },
            BlockCert::Live {
                flip_block: 0,
                dim: 1,
                u: BasisU::Id(1),
                phase: GaussUnit::PosOne,
            },
        ];
        let consts_f1 = vec![
            [Rational::from(1), Rational::from(0)],
            [Rational::from(-1), Rational::from(0)],
        ];
        assert!(
            certify_single_content(&plan_f1, &plan_f1.contents[0], &blocks_f1, &consts_f1)
                .is_none(),
            "distinct antipodal currents +J_0 - J_1 must not cancel across terms"
        );

        // self-paired scalar `J` with `χ = +i, U = I` obeys
        // `J = i conj(J) => conj(J) = -i J`. Thus `A = 1 + J` has `conj(A) = 1 - i J`.
        // Pairing with `B = 1 + i J` MUST be rejected, while `B = 1 - i J` MUST pass.
        let plan_f2_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":3,"masses":1,"block_rows":[1],
            "kernels":[
                {"inputs":[["current",0,0]],"outputs":[[[0,[]],[0,[[0,1]]]]]},
                {"inputs":[["current",0,0]],"outputs":[[[0,[]],[1,[[0,1]]]]]},
                {"inputs":[["current",0,0]],"outputs":[[[0,[]],[2,[[0,1]]]]]}
            ],
            "contents":[
              {"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
               "row_helicities":[[-1],[1]],
               "fused":[[0,0,0,0,0,0]],
               "terms":[
                 {"slots":[1],"dimensions":[1],"vertex":-1,"split":[],
                  "rows":[[0,[0]]],
                  "bindings":[{"kernel":0,"inputs":[["current",0,0]],"entries":[0]}]},
                 {"slots":[1],"dimensions":[1],"vertex":-1,"split":[],
                  "rows":[[1,[0]]],
                  "bindings":[{"kernel":1,"inputs":[["current",0,0]],"entries":[0]}]}
               ]},
              {"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
               "row_helicities":[[-1],[1]],
               "fused":[[0,0,0,0,0,0]],
               "terms":[
                 {"slots":[1],"dimensions":[1],"vertex":-1,"split":[],
                  "rows":[[0,[0]]],
                  "bindings":[{"kernel":0,"inputs":[["current",0,0]],"entries":[0]}]},
                 {"slots":[1],"dimensions":[1],"vertex":-1,"split":[],
                  "rows":[[1,[0]]],
                  "bindings":[{"kernel":2,"inputs":[["current",0,0]],"entries":[0]}]}
               ]}
            ],
            "factors":[[0,0],[1,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let plan_f2 = LoopProgramV4::load(plan_f2_json).unwrap();
        let blocks_f2 = vec![BlockCert::Live {
            flip_block: 0,
            dim: 1,
            u: BasisU::Id(1),
            phase: GaussUnit::PosI,
        }];
        let consts_f2 = vec![
            [Rational::from(1), Rational::from(0)],  // 1
            [Rational::from(0), Rational::from(1)],  // +i
            [Rational::from(0), Rational::from(-1)], // -i
        ];
        assert!(
            certify_single_content(&plan_f2, &plan_f2.contents[0], &blocks_f2, &consts_f2)
                .is_none(),
            "A=1+J vs B=1+iJ with χ=i must be rejected (conj(A)=1-iJ)"
        );
        assert!(
            certify_single_content(&plan_f2, &plan_f2.contents[1], &blocks_f2, &consts_f2)
                .is_some(),
            "A=1+J vs B=1-iJ with χ=i must certify"
        );
        // The certificate cache key: the rejected and the certified content
        // differ (their constants), equal inputs give equal keys, and a block
        // certificate with another phase is another key.
        let key = |c: usize, blocks: &[BlockCert]| {
            content_cert_key(&plan_f2, &plan_f2.contents[c], blocks)
        };
        assert_eq!(key(1, &blocks_f2), key(1, &blocks_f2));
        assert_ne!(key(0, &blocks_f2), key(1, &blocks_f2));
        let other_phase = vec![BlockCert::Live {
            flip_block: 0,
            dim: 1,
            u: BasisU::Id(1),
            phase: GaussUnit::NegI,
        }];
        assert_ne!(key(1, &blocks_f2), key(1, &other_phase));
        assert_ne!(key(1, &blocks_f2), key(1, &[BlockCert::Zero { dim: 1 }]));

        // Weyl2 has `U_W^2 = -I`, so `U_W^T = -U_W`:
        // `(U_W^T J')_0 = -J'_1`, while `(U_W J')_0 = +J'_1`.
        let (p0, s0) = BasisU::Weyl2.inv_map(0).unwrap();
        let (p1, s1) = BasisU::Weyl2.inv_map(1).unwrap();
        assert_eq!((p0, s0), (1, -1));
        assert_eq!((p1, s1), (0, 1));
    }

    #[test]
    fn plane_kernel_decoder_and_non_homogeneous_inputs() {
        // decode real SymJIT storage-v4 plane kernels via
        // `PlaneKernelCode`:
        // 1. `K(L, R) = R * (1 + L)` (non-homogeneous) with `chi_L = -1, chi_R = +1`
        //    must fail exact match when `chi_L` is substituted inside the inputs.
        // 2. Branching SymJIT plane must be rejected by `PlaneKernelCode::decode`.
        const NON_HOMOG: &str = "
([('add', ('temp', 0), [('const', 0), ('param', 0)], 0),
  ('mul', ('out', 0), [('param', 1), ('temp', 0)], 0)],
 1,
 [1])
";
        let plane_bytes = crate::engine::compile_symbolica_program_to_plane_application_bytes(
            NON_HOMOG, 2, 1, 2, false,
        )
        .unwrap();
        let decoded = PlaneKernelCode::decode(&plane_bytes, (2, 1)).expect("decode SymJIT MIR");
        let x_l = ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(0).unwrap()));
        let x_r = ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(1).unwrap()));
        // Original: `R * (1 + L)`. Partner with `chi_L = -1, chi_R = +1`: `R * (1 - L)`.
        let (rhs, _, _) = decoded
            .eval_symbolic(&[x_l.clone(), x_r.clone()], true)
            .unwrap();
        let (lhs, _, _) = decoded
            .eval_symbolic(&[x_l.scale_gauss(GaussUnit::NegOne), x_r.clone()], false)
            .unwrap();
        assert!(
            match_frac_vectors(&lhs, &rhs).is_none(),
            "non-homogeneous K(L, R) = R*(1 + L) with chi_L=-1 must fail exact match"
        );
        // Symmetric bilinear `K(L, R) = i * L * R`: with `chi_L = -1, chi_R = +1`,
        // `conj(K) = -i * L * R`, `K(-L, R) = -i * L * R` -> exact match `sigma = +1`.
        const BILINEAR_I: &str = "
([('mul', ('temp', 0), [('param', 0), ('param', 1)], 0),
  ('mul', ('out', 0), [('const', 0), ('temp', 0)], 0)],
 1,
 [1\u{1d456}])
";
        let plane_bi = crate::engine::compile_symbolica_program_to_plane_application_bytes(
            BILINEAR_I, 2, 1, 2, false,
        )
        .unwrap();
        let decoded_bi = PlaneKernelCode::decode(&plane_bi, (2, 1)).expect("decode bilinear MIR");
        let (rhs_bi, _, _) = decoded_bi
            .eval_symbolic(&[x_l.clone(), x_r.clone()], true)
            .unwrap();
        let (lhs_bi, _, _) = decoded_bi
            .eval_symbolic(&[x_l.scale_gauss(GaussUnit::NegOne), x_r], false)
            .unwrap();
        assert_eq!(
            match_frac_vectors(&lhs_bi, &rhs_bi),
            Some(Some(GaussUnit::PosOne))
        );
        // Branching plane must be rejected outright.
        const BRANCHING: &str = "
([('if_else', ('param', 0), 2),
  ('goto', 3),
  ('label', 2),
  ('label', 3),
  ('join', ('out', 0), ('param', 0), ('param', 1), ('param', 0))],
 2,
 [])
";
        let branch_bytes = crate::engine::compile_symbolica_program_to_plane_application_bytes(
            BRANCHING, 2, 1, 2, false,
        )
        .unwrap();
        assert!(
            PlaneKernelCode::decode(&branch_bytes, (2, 1)).is_none(),
            "branching SymJIT plane must be rejected"
        );
    }

    #[test]
    fn capabilities_snapshot_and_counterterm_halving_are_independent() {
        let mk_bound =
            |imag: Vec<Rational>, ct: Vec<Vec<Complex<f64>>>, ct_model: Vec<Vec<f64>>| {
                BoundParameters {
                    trees: super::super::trees::TreeBatch {
                        model: vec![vec![1.0]; ct.len()],
                        masses: BTreeMap::new(),
                        derived_masses: BTreeMap::new(),
                        couplings: vec![Complex::new(1.0, 0.0)],
                        counterterm_couplings: ct,
                        counterterm_model: ct_model,
                        photon_scales: vec![],
                    },
                    constants: vec![Complex::new(1.0, 0.0)],
                    masses: vec![Rational::from(4), Rational::from(9)],
                    masses_imaginary: imag,
                    leg_masses: vec![],
                }
            };
        let real = |re: f64| Complex::new(re, 0.0);
        // A complex-mass binding whose imaginary parts are exactly zero is
        // real; one exact nonzero imaginary part is not (and never matches a
        // real snapshot).
        let zero_imag = vec![Rational::from(0), Rational::from(0)];
        let cms = mk_bound(zero_imag.clone(), vec![vec![real(1.0)]], vec![vec![2.0]]);
        let snap =
            CertifiedBoundSnapshot::from_bound(&cms, &[0]).expect("all-zero CMS widths are real");
        assert!(bound_matches_certificate(&cms, &snap));
        let width = vec![Rational::from(0), Rational::new(-1, 3)];
        let complex = mk_bound(width, vec![vec![real(1.0)]], vec![vec![2.0]]);
        assert!(CertifiedBoundSnapshot::from_bound(&complex, &[0]).is_none());
        assert!(!bound_matches_certificate(&complex, &snap));
        // The real (non-CMS) binding of the same values is another snapshot.
        let plain = mk_bound(vec![], vec![vec![real(1.0)]], vec![vec![2.0]]);
        assert!(!bound_matches_certificate(&plain, &snap));

        // Counterterm halving checks its own coupling phases and model values
        // per point; neither touches the shared snapshot.
        let ct = CtHalving::Certified {
            phases: vec![CtSlotPhase::Real],
            model: PinnedModel {
                width: 1,
                entries: vec![(0, 2.0_f64.to_bits())],
            },
        };
        assert!(ct.holds_for(&cms));
        let imag_coupling = mk_bound(
            zero_imag.clone(),
            vec![vec![real(1.0)], vec![Complex::new(1.0, 1e-300)]],
            vec![vec![2.0], vec![2.0]],
        );
        assert!(!ct.holds_for(&imag_coupling));
        let other_scale = mk_bound(
            zero_imag.clone(),
            vec![vec![real(1.0)], vec![real(3.0)]],
            vec![vec![2.0], vec![2.5]],
        );
        assert!(!ct.holds_for(&other_scale));
        assert!(bound_matches_certificate(&other_scale, &snap));
        assert!(!CtHalving::Uncertified.holds_for(&cms));
        assert!(CtHalving::Absent.holds_for(&cms));
    }

    #[test]
    fn bounds_overflow_cancellation_and_snapshot_guards() {
        // `CertifiedBoundSnapshot` rejects mixed-scale model rows and
        // model drift on cache hits.
        let mk_bound = |models: Vec<Vec<f64>>| BoundParameters {
            trees: super::super::trees::TreeBatch {
                model: models,
                masses: BTreeMap::new(),
                derived_masses: BTreeMap::new(),
                couplings: vec![Complex::new(1.0, 0.0)],
                counterterm_couplings: vec![vec![Complex::new(1.0, 0.0)]],
                counterterm_model: vec![],
                photon_scales: vec![],
            },
            constants: vec![Complex::new(1.0, 0.0)],
            masses: vec![],
            masses_imaginary: vec![],
            leg_masses: vec![],
        };
        assert!(
            CertifiedBoundSnapshot::from_bound(&mk_bound(vec![vec![1.0], vec![2.0]]), &[0])
                .is_none()
        );
        let b1 = mk_bound(vec![vec![1.0]]);
        let b2 = mk_bound(vec![vec![2.0]]);
        let snap = CertifiedBoundSnapshot::from_bound(&b1, &[0]).unwrap();
        assert!(bound_matches_certificate(&b1, &snap));
        assert!(!bound_matches_certificate(&b2, &snap));
        // An entry no kernel reads (the scale, a running counterterm
        // coupling) is not pinned: points of one binding at other scales
        // share the snapshot, and a batch mixing them matches it, so a
        // point's verdict never depends on the scales beside it.
        let at = |scale: f64| vec![1.0, scale];
        let alone = mk_bound(vec![at(10.0)]);
        let snap = CertifiedBoundSnapshot::from_bound(&alone, &[0]).unwrap();
        let mixed = mk_bound(vec![at(10.0), at(20.0), at(30.0)]);
        assert_eq!(
            CertifiedBoundSnapshot::from_bound(&mixed, &[0]).as_ref(),
            Some(&snap)
        );
        assert!(bound_matches_certificate(&mixed, &snap));
        assert!(bound_matches_certificate(&mk_bound(vec![at(20.0)]), &snap));
        // A pinned entry varying with the scale refuses the batch; a row of
        // another width matches no snapshot.
        assert!(CertifiedBoundSnapshot::from_bound(&mixed, &[0, 1]).is_none());
        assert!(!bound_matches_certificate(
            &mk_bound(vec![vec![1.0]]),
            &snap
        ));
        // The binding signature: the pinned entries every row shares.
        let mut bits = Vec::new();
        assert!(shared_bits(&mixed.trees.model, &[0], &mut bits).is_some());
        assert_eq!(bits, vec![1.0_f64.to_bits()]);
        assert!(shared_bits(&mixed.trees.model, &[1], &mut Vec::new()).is_none());
        assert!(shared_bits(&mixed.trees.model, &[2], &mut Vec::new()).is_none());

        // partial overwrite of a 4-component live slot invalidates
        // BOTH the slot and its partner.
        let mut certs = vec![None; 8];
        let mut owners = vec![None; 8];
        certs[0] = Some(SlotCert::Live {
            flip_start: 4,
            dim: 4,
            u: BasisU::Id(4),
            phase: GaussUnit::PosOne,
        });
        certs[4] = Some(SlotCert::Live {
            flip_start: 0,
            dim: 4,
            u: BasisU::Id(4),
            phase: GaussUnit::PosOne,
        });
        for idx in 0..4 {
            owners[idx] = Some(0);
            owners[4 + idx] = Some(4);
        }
        invalidate_slot_range(&mut certs, &mut owners, 1, 1).unwrap();
        assert!(certs[0].is_none() && certs[4].is_none());
        assert!(owners.iter().all(Option::is_none));

        // `SymVar` disjoint namespaces never collide at 4096 or 8192.
        assert_ne!(
            SymVar::ext_mom(0, 0).unwrap(),
            SymVar::ext_mom(8192, 0).unwrap()
        );
        assert_ne!(SymVar::slot(0, 0).unwrap(), SymVar::slot(4096, 0).unwrap());
        assert!(SymVar::ext_mom(1 << 27, 0).is_none());
        assert!(SymVar::slot(1 << 25, 0).is_none());

        // out-of-range component indexing returns `None` without panicking.
        assert!(BasisU::Id(1).checked_map(1).is_none());
        assert!(BasisU::Weyl2.inv_map(2).is_none());
        assert!(BasisU::Dirac4.checked_map(4).is_none());

        // `[1]` vs `[2^54, 1, -2^54]` and reordered `[2^54, 1, -2^54]`
        // vs `[2^54, -2^54, 1]` are rejected; identical-order `[2^54, 1, -2^54]` passes.
        let mut pool = ClosurePolyPool::default();
        pool.polys.push(ExactPoly::one());
        let big = Rational::from(1i64 << 54);
        let neg_big = -big.clone();
        let one = Rational::from(1);
        let c_big = Sqrt2Coeff::from_scaled_sqrt2(&[big, Rational::from(0)], 0).unwrap();
        let c_neg = Sqrt2Coeff::from_scaled_sqrt2(&[neg_big, Rational::from(0)], 0).unwrap();
        let c_one = Sqrt2Coeff::from_scaled_sqrt2(&[one, Rational::from(0)], 0).unwrap();
        let v_single = vec![(0, c_one.clone())];
        let v_cancel_a = vec![(0, c_big.clone()), (0, c_one.clone()), (0, c_neg.clone())];
        let v_cancel_b = vec![(0, c_big), (0, c_neg), (0, c_one)];
        assert!(pool.compare_combos(&v_single, &v_cancel_a).is_none());
        assert!(pool.compare_combos(&v_cancel_a, &v_cancel_b).is_none());
        assert_eq!(
            pool.compare_combos(&v_cancel_a, &v_cancel_a),
            Some(Some(GaussUnit::PosOne))
        );

        // `i32::MIN` helicity & weight power do not panic.
        let mut sc = Sqrt2Coeff::zero();
        assert!(
            sc.add_scaled_sqrt2(&[Rational::from(1), Rational::from(0)], i32::MIN)
                .is_none()
        );
        let min_hel_json = format!(
            r#"{{"schema":4,"legs":2,"rows":2,"helicities":[[{},1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{{"inputs":[],"outputs":[[[0,[]]]]}}],
            "contents":[{{"d_in":1,"d_out":1,"degree":0,"rows":1,"mask":1,"row_helicities":[[{}]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[{{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                                   "bindings":[{{"kernel":0,"inputs":[],"entries":[0]}}]}}]}}],
            "factors":[[0,0]],
            "seed_classes":[{{"columns":[[[0,"1","0"]]]}}],
            "seeds":[{{"classes":[[0,"1","0"]]}}],
            "families":[{{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{{"seed":0,"weight":"1"}}],
                         "steps":[{{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{{"leaf":0,"child":-1,"factor":0}}]}}]}}],
            "forward":null,"merged":null,"column_rows":null}}"#,
            i32::MIN,
            i32::MIN
        );
        let min_plan = LoopProgramV4::load(min_hel_json.as_bytes()).unwrap();
        assert_eq!(min_plan.contents[0].flip_row[0], u32::MAX);

        // repeated powers of 16 on constant 2 hit `MAX_COEFF_BITS` cleanly.
        let mut x = ExactFrac::from_const([Rational::from(2), Rational::from(0)]).unwrap();
        let mut hit_budget = false;
        for _ in 0..8 {
            match x.pow(16) {
                Some(next) => x = next,
                None => {
                    hit_budget = true;
                    break;
                }
            }
        }
        assert!(
            hit_budget,
            "8 successive 16th powers must hit MAX_COEFF_BITS"
        );

        // zero-power `KernelInput::Parameter` in a monomial is rejected.
        let param_zero_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[["parameter",0,0]],"outputs":[[[0,[[0,0]]]]]}],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
                         "row_helicities":[[-1],[1]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],
                                   "rows":[[0,[]],[1,[]]],
                                   "bindings":[{"kernel":0,"inputs":[["parameter",0,0]],"entries":[0]}]}]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let param_plan = LoopProgramV4::load(param_zero_json).unwrap();
        let consts = vec![[Rational::from(1), Rational::from(0)]];
        assert!(
            certify_single_content(&param_plan, &param_plan.contents[0], &[], &consts).is_none(),
            "zero-power parameter monomial must be rejected to match dress.rs"
        );
    }

    #[test]
    fn plane_sqrt_clobbers_and_multi_edge_cancellation() {
        // IEEE-754 `sqrt(2)^2` in a BinaryPlane differs from `2` by `4.44e-16`,
        // so `sqrt(2)^2` does not equal `2` AND `sqrt(2)^2 - 2` trips the
        // in-kernel cancellation guard.
        let plane_sqrt_sq = PlaneKernelCode {
            input_count: 0,
            output_count: 1,
            consts: vec![Rational::from(2)],
            instructions: vec![
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::Uni(PlaneUni::RealRoot, 3, 2),
                PlaneInstr::Bin(PlaneBin::Times, 3, 3, 3),
                PlaneInstr::Save(3, PlaneLoc::Mem(0)),
            ],
        };
        let (sq_outs, _, sq_cancel) = plane_sqrt_sq.eval_symbolic(&[], false).unwrap();
        assert!(!sq_cancel);
        assert_ne!(
            sq_outs[0].as_real_rational_const(),
            Some(Rational::from(2)),
            "binary64 sqrt(2)^2 must not equal exact 2 in PlaneKernelCode"
        );
        let plane_sqrt_diff = PlaneKernelCode {
            input_count: 0,
            output_count: 1,
            consts: vec![Rational::from(2)],
            instructions: vec![
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::Uni(PlaneUni::RealRoot, 3, 2),
                PlaneInstr::Bin(PlaneBin::Times, 3, 3, 3),
                PlaneInstr::Bin(PlaneBin::Minus, 3, 3, 2),
                PlaneInstr::Save(3, PlaneLoc::Mem(0)),
            ],
        };
        let (diff_outs, _, diff_cancel) = plane_sqrt_diff.eval_symbolic(&[], false).unwrap();
        assert!(
            !diff_outs[0].is_zero() && diff_cancel,
            "binary64 sqrt(2)^2 - 2 must remain nonzero and set had_cancel"
        );

        // `RealRoot` on a negative real constant yields NaN at runtime and is rejected.
        let plane_neg_real_root = PlaneKernelCode {
            input_count: 0,
            output_count: 1,
            consts: vec![Rational::from(-2)],
            instructions: vec![
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::Uni(PlaneUni::RealRoot, 3, 2),
                PlaneInstr::Save(3, PlaneLoc::Mem(0)),
            ],
        };
        assert!(plane_neg_real_root.eval_symbolic(&[], false).is_none());

        // `Fused` rejects `ic == 0` (`Reg::Ret`) and clobbers `regs[0]` with `a * b`.
        let plane_fused_bad_ic = PlaneKernelCode {
            input_count: 1,
            output_count: 1,
            consts: vec![Rational::from(3)],
            instructions: vec![
                PlaneInstr::Load(0, PlaneLoc::Mem(0)),
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::Fused(PlaneFused::MulAdd, 3, 2, 2, 0),
                PlaneInstr::Save(3, PlaneLoc::Mem(0)),
            ],
        };
        let x = ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(0).unwrap()));
        assert!(
            plane_fused_bad_ic
                .eval_symbolic(&[x.clone()], false)
                .is_none()
        );

        let plane_fused_clobber = PlaneKernelCode {
            input_count: 1,
            output_count: 1,
            consts: vec![Rational::from(2), Rational::from(5)],
            instructions: vec![
                PlaneInstr::Load(0, PlaneLoc::Mem(0)),
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::LoadConst(3, 1),
                PlaneInstr::Fused(PlaneFused::MulAdd, 4, 2, 2, 3),
                // Reading `Reg::Ret` (`0`) after `Fused` reads `2 * 2 = 4`, not `x`.
                PlaneInstr::Save(0, PlaneLoc::Mem(1)),
            ],
        };
        let (clobbered, _, _) = plane_fused_clobber
            .eval_symbolic(&[x.clone()], false)
            .unwrap();
        assert_eq!(
            clobbered[0].as_real_rational_const(),
            Some(Rational::from(4))
        );

        // Multi-edge cancellation guard rejects `[+2^54 x + x, -2^54 x]` and accepts `[x, x]`.
        let big_plus_1 =
            ExactFrac::from_const([Rational::from((1i64 << 54) + 1), Rational::from(0)])
                .unwrap()
                .mul(&x)
                .unwrap();
        let neg_big = ExactFrac::from_const([Rational::from(-(1i64 << 54)), Rational::from(0)])
            .unwrap()
            .mul(&x)
            .unwrap();
        assert!(!check_no_edge_cancellation(
            &[vec![big_plus_1], vec![neg_big]],
            1
        ));
        assert!(check_no_edge_cancellation(
            &[vec![x.clone()], vec![x.clone()]],
            1
        ));
    }

    #[test]
    fn adversarial_regression_cases() {
        let x = ExactFrac::from_poly(ExactPoly::var(SymVar::kernel_arg(0).unwrap()));

        // R5 #2a: overlapping scalar stack slots `Stack(8)` and `Stack(9)` must be rejected.
        let plane_stack_alias = PlaneKernelCode {
            input_count: 0,
            output_count: 1,
            consts: vec![Rational::from(1), Rational::from(2)],
            instructions: vec![
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::Save(2, PlaneLoc::Stack(8)),
                PlaneInstr::LoadConst(3, 1),
                PlaneInstr::Save(3, PlaneLoc::Stack(9)),
                PlaneInstr::Load(4, PlaneLoc::Stack(8)),
                PlaneInstr::Save(4, PlaneLoc::Mem(0)),
            ],
        };
        assert!(
            plane_stack_alias.eval_symbolic(&[], false).is_none(),
            "overlapping Stack(8)/Stack(9) write must invalidate Stack(8)"
        );

        // R5 #2b: `Save` marks its source register complex (`ensure_complex`), so a
        // subsequent `RealRoot` executes `@complex_root` and overwrites `Reg::Ret` (`0`).
        let plane_save_complex_root = PlaneKernelCode {
            input_count: 0,
            output_count: 1,
            consts: vec![Rational::from(4), Rational::from(1)],
            instructions: vec![
                PlaneInstr::LoadConst(2, 0),               // Gen0 = 4 (real)
                PlaneInstr::Save(2, PlaneLoc::Stack(8)),   // ensure_complex(Gen0)!
                PlaneInstr::LoadConst(0, 1),               // Ret = 1
                PlaneInstr::Uni(PlaneUni::RealRoot, 3, 2), // complex root -> Ret = 2!
                PlaneInstr::Save(0, PlaneLoc::Mem(0)),
            ],
        };
        let (outs, _, _) = plane_save_complex_root.eval_symbolic(&[], false).unwrap();
        assert_eq!(outs[0].as_real_rational_const(), Some(Rational::from(2)));

        // R5 #3a: single-edge in-kernel cancellation `(2^54 + x) - 2^54` flags
        // `had_cancel` (blocking unequal kernels `K1 != K2`) AND fails lockstep
        // phase covariance under `chi = +i` (`+1 != +i`).
        let plane_cancel = PlaneKernelCode {
            input_count: 1,
            output_count: 1,
            consts: vec![Rational::from(1i64 << 54)],
            instructions: vec![
                PlaneInstr::Load(2, PlaneLoc::Mem(0)),
                PlaneInstr::LoadConst(3, 0),
                PlaneInstr::Bin(PlaneBin::Plus, 4, 3, 2),
                PlaneInstr::Bin(PlaneBin::Minus, 4, 4, 3),
                PlaneInstr::Save(4, PlaneLoc::Mem(1)),
            ],
        };
        let (_, _, cancel_flag) = plane_cancel.eval_symbolic(&[x.clone()], false).unwrap();
        assert!(cancel_flag, "(2^54 + x) - 2^54 must set had_cancel");
        assert!(
            !plane_cancel.check_lockstep_covariant(&[x.clone()], &[x.scale_gauss(GaussUnit::PosI)]),
            "(2^54 + x) - 2^54 with chi = +i must fail lockstep covariance"
        );

        // R5 #3b: `x / x` records non-constant divisor `x`, distinguishing it from `1`.
        let plane_x_over_x = PlaneKernelCode {
            input_count: 1,
            output_count: 1,
            consts: vec![],
            instructions: vec![
                PlaneInstr::Load(2, PlaneLoc::Mem(0)),
                PlaneInstr::Bin(PlaneBin::Divide, 3, 2, 2),
                PlaneInstr::Save(3, PlaneLoc::Mem(1)),
            ],
        };
        let plane_one = PlaneKernelCode {
            input_count: 1,
            output_count: 1,
            consts: vec![Rational::from(1)],
            instructions: vec![
                PlaneInstr::LoadConst(2, 0),
                PlaneInstr::Save(2, PlaneLoc::Mem(1)),
            ],
        };
        let (_, divs_x, _) = plane_x_over_x.eval_symbolic(&[x.clone()], false).unwrap();
        let (_, divs_1, _) = plane_one.eval_symbolic(&[x], false).unwrap();
        assert_ne!(divs_x, divs_1, "x/x must carry divisor x unlike constant 1");

        // R5 #5: exact-zero content cancellation `[2^54, 1, -2^54, -1]` is rejected.
        let cancel_content_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":4,"masses":1,"block_rows":[],
            "kernels":[
                {"inputs":[],"outputs":[[[0,[]]]]},
                {"inputs":[],"outputs":[[[1,[]]]]},
                {"inputs":[],"outputs":[[[2,[]]]]},
                {"inputs":[],"outputs":[[[3,[]]]]}
            ],
            "contents":[{"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,
                         "row_helicities":[[-1],[1]],
                         "fused":[[0,0,0,0,0,0]],
                         "terms":[
                             {"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]],[1,[]]],
                              "bindings":[{"kernel":0,"inputs":[],"entries":[0]}]},
                             {"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]],[1,[]]],
                              "bindings":[{"kernel":1,"inputs":[],"entries":[0]}]},
                             {"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]],[1,[]]],
                              "bindings":[{"kernel":2,"inputs":[],"entries":[0]}]},
                             {"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]],[1,[]]],
                              "bindings":[{"kernel":3,"inputs":[],"entries":[0]}]}
                         ]}],
            "factors":[[0,0]],
            "seed_classes":[{"columns":[[[0,"1","0"]]]}],
            "seeds":[{"classes":[[0,"1","0"]]}],
            "families":[{"sequence":[[3,0]],"rank":0,"orders":[0],
                         "leaves":[{"seed":0,"weight":"1"}],
                         "steps":[{"seeded":true,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                                   "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":0}]}]}],
            "forward":null,"merged":null,"column_rows":null}"#;
        let cancel_plan = LoopProgramV4::load(cancel_content_json).unwrap();
        let big = Rational::from(1i64 << 54);
        let consts_cancel = vec![
            [big.clone(), Rational::from(0)],
            [Rational::from(1), Rational::from(0)],
            [-big, Rational::from(0)],
            [Rational::from(-1), Rational::from(0)],
        ];
        assert!(
            certify_single_content(&cancel_plan, &cancel_plan.contents[0], &[], &consts_cancel)
                .is_none(),
            "exact-zero content cancellation [2^54, 1, -2^54, -1] must be rejected"
        );

        // R5 #11: cumulative arithmetic budget aborts repeated 256-term squaring quickly.
        let mut p = ExactPoly::one();
        for i in 0..8usize {
            let term = ExactPoly::one()
                .add(&ExactPoly::var(SymVar::kernel_arg(i).unwrap()))
                .unwrap();
            p = p.mul(&term).unwrap();
        }
        assert_eq!(p.terms.len(), 256);
        let mut budget = ExactBudget::default();
        let mut aborted = false;
        for _ in 0..10 {
            if p.mul_budget(&p, &mut budget).is_none() {
                aborted = true;
                break;
            }
        }
        assert!(aborted, "repeated 256-term squaring must trip ExactBudget");

        // R5 #13: `live_rows_parity_families` rejects all-true masks.
        assert!(
            cancel_plan
                .live_rows_parity_families(None, &[true, true], &[vec![true, true]], &[0], &[0])
                .is_err(),
            "all-true parity mask must be rejected"
        );
    }

    #[test]
    fn in_place_sums_and_scaled_comparisons_match_the_allocating_forms() {
        let q = |i: usize| ExactPoly::var(SymVar::loop_q(i).unwrap());
        let c = |re: i64, im: i64| [Rational::from(re), Rational::from(im)];
        let a = q(0)
            .mul(&q(1))
            .unwrap()
            .scale_const_checked(&c(3, -2))
            .unwrap()
            .add(&ExactPoly::from_const(c(-1, 5)))
            .unwrap();
        let b = q(1)
            .scale_const_checked(&c(0, 7))
            .unwrap()
            .add(&a.scale_const_checked(&c(-1, 0)).unwrap())
            .unwrap();
        let mut in_place = a.clone();
        in_place.add_assign(&b).unwrap();
        assert_eq!(in_place, a.add(&b).unwrap());
        // `a + (-a)` cancels to the canonical zero in place too.
        let mut zero = a.clone();
        zero.add_assign(&a.scale_gauss(GaussUnit::NegOne)).unwrap();
        assert!(zero.is_zero());
        for g in GaussUnit::ALL {
            let scaled = a.scale_gauss(g);
            for h in GaussUnit::ALL {
                assert_eq!(
                    a.equals_scaled(h, &scaled),
                    a.scale_gauss(h) == scaled,
                    "{g:?} {h:?}"
                );
            }
            assert!(!a.equals_scaled(g, &b));
        }
        assert!(ExactPoly::zero().equals_scaled(GaussUnit::PosI, &ExactPoly::zero()));
        assert!(!a.equals_scaled(GaussUnit::PosOne, &ExactPoly::zero()));
    }

    /// Born parity certification must refuse any Born closure term reading
    /// counterterm-program state (`s >= trees.state_size`), so Born parity
    /// cannot retain a proof that depends on counterterm model values.
    #[test]
    fn born_parity_rejects_born_closure_reading_counterterm_state() {
        use crate::loop_v2::trees::compact::tests::{selftest, stored};
        use crate::loop_v2::trees::{Term, TermInput};
        let plan_json = br#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":1,
            "average":1,"born_components":1,"constants":1,"masses":1,"block_rows":[],
            "kernels":[{"inputs":[["current",0,0]],"outputs":[[[0,[[0,1]]]]]}],
            "contents":[],
            "factors":[],
            "seed_classes":[],
            "seeds":[],
            "families":[],
            "forward":null,"merged":null,"column_rows":null}"#;
        let plan = LoopProgramV4::load(plan_json).unwrap();
        let mut trees = stored(&selftest("ew")).trees(false);
        trees.rows = 2;
        trees.legs = 2;
        trees.components = 1;
        trees.masks = vec![1];
        trees.weights = vec![([Rational::from(1), Rational::from(0)], 0)];
        trees.layouts = vec![vec![TermInput::Current {
            slot: 0,
            component: 0,
        }]];
        trees.terms = vec![Term {
            kernel: 0,
            layout: 0,
            blocks: vec![0],
            masks: vec![0],
            sign: 1,
            contributions: vec![(0, 0, 0)],
        }];
        let scheme = ParityScheme {
            live_born_rows: vec![true, true],
            born_rows: vec![true, false],
            ct_half_rows: vec![true, false],
            leg_masks: vec![vec![true, false]],
            family_legs: Vec::new(),
            seed_signs: Vec::new(),
            certified: false,
        };
        let leg_chi = vec![
            vec![GaussUnit::PosOne, GaussUnit::PosOne],
            vec![GaussUnit::PosOne],
        ];
        let constants = vec![[Rational::from(1), Rational::from(0)]];
        let couplings = vec![[Rational::from(1), Rational::from(0)]];

        // Case 1: Born closure reads pure tree slots (0, 1 < state_size) -> certifies.
        trees.blocks = vec![vec![Some(0), Some(1)]];
        let mut born_certs = vec![None; trees.state_size];
        born_certs[0] = Some(SlotCert::Live {
            flip_start: 1,
            dim: 1,
            u: BasisU::Id(1),
            phase: GaussUnit::PosOne,
        });
        born_certs[1] = Some(SlotCert::Live {
            flip_start: 0,
            dim: 1,
            u: BasisU::Id(1),
            phase: GaussUnit::PosOne,
        });
        let ok = certify_born_closure(
            &plan,
            &trees,
            &scheme,
            &born_certs,
            &[],
            &leg_chi,
            &constants,
            &couplings,
        );
        assert!(ok.is_some(), "pure tree-state Born closure must certify");

        // Case 2: Move the exact same pair into CT state (>= state_size) with
        // valid CT slot certificates -> must STILL be rejected so Born parity
        // can never retain a CT-model-dependent proof.
        let ct0 = trees.state_size;
        let ct1 = trees.state_size + 1;
        trees.blocks = vec![vec![Some(ct0), Some(ct1)]];
        let ct_certs = vec![
            Some(SlotCert::Live {
                flip_start: ct1,
                dim: 1,
                u: BasisU::Id(1),
                phase: GaussUnit::PosOne,
            }),
            Some(SlotCert::Live {
                flip_start: ct0,
                dim: 1,
                u: BasisU::Id(1),
                phase: GaussUnit::PosOne,
            }),
        ];
        let rejected = certify_born_closure(
            &plan,
            &trees,
            &scheme,
            &born_certs,
            &ct_certs,
            &leg_chi,
            &constants,
            &couplings,
        );
        assert!(
            rejected.is_none(),
            "Born parity must reject any Born term referencing CT state >= trees.state_size"
        );
    }
}
