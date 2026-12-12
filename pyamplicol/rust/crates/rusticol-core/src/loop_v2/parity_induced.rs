// SPDX-License-Identifier: 0BSD

//! Exact dressed-row partner certification of loop-induced (amplitude-mode)
//! plans: `DressHalving` (Wave B §2.2–§2.3).
//!
//! A dressed-row plan seeds every family with one unit leaf (its real
//! rational leaf weight included), grows the object rows through the
//! dressing, and closes each trace step's rows into the physical columns
//! `o = h B + a` (Born helicity row `h`, amplitude basis element `a`) through
//! [`RowTrace`] and the exact seed-key amplitude vectors. For the helicity
//! flip `h -> h̄` (every leg's helicity negated) this module proves, for every
//! family `f`, accumulator `k` with loop order `ℓ = f.orders[k]` and column
//! `o`,
//!
//! ```text
//! N_{f,ℓ,o(h̄, a)}(q) = η_ℓ(h) conj(N_{f,ℓ,o(h, a)}(q))
//! ```
//!
//! coefficient by coefficient in real loop-momentum variables with real
//! routing shifts, with one exact Gaussian unit `η_ℓ(h)` per loop order and
//! Born row (the same for every family, trace step and basis element).
//!
//! The proof follows the dressing link by link:
//!
//! 1. A nonzero leaf object `w δ_{αβ}` has phase `+1` (`w` real rational;
//!    no Born conjugation factor).
//! 2. Every object row's partner is derived from the actual links: a link
//!    `(source row s, content row b) -> target t` must have its flipped
//!    link `(π(s), flip(b)) -> t'` in the same edge (same factor and shift;
//!    for a split step, the same routing term), and then `π(t) = t'`.
//!    Numeric object rows are first-seen indices and are never assumed to
//!    reverse; the map must be a consistent involution.
//! 3. The content law `X_c(flip(b)) = φ(b) U_in conj(X_c(b)) U_out^†` (the
//!    exact `ContentCert`) gives `O[π(t)] = ψ(t) U_cut conj(O[t]) U_out^†`,
//!    every contribution to `t` agreeing in phase `ψ(t) = ψ(s) φ(b)`.
//! 4. At a trace step `U_out = U_cut` (the cut basis closes), so
//!    `tr O[π(r)] = ψ(r) conj(tr O[r])`, and the trace's Born rows must be
//!    exact partners: `rows[π(r)] = flip(rows[r])`.
//! 5. Each closed column `(o, w)` of row `h` (`key_columns`, `key_vectors`)
//!    meets the column `(ō, w̄)` of `h̄` with the same basis element, and the
//!    key weights must satisfy `u[w̄] = ρ conj(u[w])` with an exact Gaussian
//!    unit `ρ` (real `+1`, imaginary `-1`, mixed by exact ratio; an
//!    asymmetric zero fails).
//! 6. `ψ(r) ρ` must agree for every family, trace step, row and basis
//!    element of one `(ℓ, h)`.
//!
//! The amplitude-mode `column_rows` are validated as the exact physical
//! mapping `o = h B + a` with a symmetric structural filter. Dependent
//! columns ([`Dependents`]) stay eliminated only for a family whose
//! dependents are closed under the partner map; any other family closes
//! every column on the paired path.
//!
//! The certificate is the immutable [`InducedPartners`] record: the
//! executor dresses the representative rows of one antipodal split leg only
//! (the leg whose pruned dressing is cheapest), and reconstructs each
//! partner column's polynomial coefficients by exact sign/swap before the
//! reduction lanes are formed. The master integrals are never conjugated:
//! each physical partner is an ordinary reduction lane (TIRust contracts a
//! verified pair's conjugate with the representative's moments). Counterterm
//! kets are evaluated on every row.

use super::*;
use crate::loop_v2::plan::{Content, Dependents, Family, LoopProgramV4, RowTrace, Source};
use crate::loop_v2::trees::{BoundParameters, StateLayout, TreeProgram};

/// Exact Gaussian unit of a partner reconstruction: the partner value is
/// `phase · conj(z)` of the representative's `z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartnerPhase {
    PosOne,
    NegOne,
    PosI,
    NegI,
}

impl PartnerPhase {
    /// `phase · conj(re + i im)` by sign and component exchange only (no
    /// multiplication: no rounding, and an infinity never meets a zero).
    #[inline]
    pub fn conj_times<T: Clone + std::ops::Neg<Output = T>>(self, re: &T, im: &T) -> (T, T) {
        match self {
            Self::PosOne => (re.clone(), -im.clone()),
            Self::NegOne => (-re.clone(), im.clone()),
            Self::PosI => (im.clone(), re.clone()),
            Self::NegI => (-im.clone(), -re.clone()),
        }
    }

    /// `phase · (re + i im)` by sign and component exchange only.
    #[inline]
    pub fn times<T: Clone + std::ops::Neg<Output = T>>(self, re: &T, im: &T) -> (T, T) {
        match self {
            Self::PosOne => (re.clone(), im.clone()),
            Self::NegOne => (-re.clone(), -im.clone()),
            Self::PosI => (-im.clone(), re.clone()),
            Self::NegI => (im.clone(), -re.clone()),
        }
    }

    /// The phase as `[re, im]` in `{±1, ±i}`.
    pub fn components(self) -> [i8; 2] {
        match self {
            Self::PosOne => [1, 0],
            Self::NegOne => [-1, 0],
            Self::PosI => [0, 1],
            Self::NegI => [0, -1],
        }
    }

    fn of(unit: GaussUnit) -> Self {
        match unit {
            GaussUnit::PosOne => Self::PosOne,
            GaussUnit::NegOne => Self::NegOne,
            GaussUnit::PosI => Self::PosI,
            GaussUnit::NegI => Self::NegI,
        }
    }
}

/// The certified dressed-row partners of an amplitude-mode plan
/// ([`certify_induced`], the only constructor): the representative Born rows
/// the executor dresses (one antipodal half of the split leg), the Born row
/// involution, and per `(loop order, representative row)` the exact phase
/// `η_ℓ(h)` with `N_ℓ(h̄) = η_ℓ(h) conj(N_ℓ(h))`.
#[derive(Debug, PartialEq, Eq)]
pub struct InducedPartners {
    rows: usize,
    basis: usize,
    orders: usize,
    leg: usize,
    representatives: Vec<bool>,
    partner: Vec<u32>,
    /// `[order * rows + h]` for representative `h` (and its partner): the
    /// phase; `None` where no family closes the row at that order.
    phases: Vec<Option<PartnerPhase>>,
    /// Per plan family: its dependent columns are not closed under the
    /// partner map, so the paired path closes every column of it.
    close_all: Vec<bool>,
}

impl InducedPartners {
    /// The Born rows dressed (one per antipodal pair of the split leg).
    pub fn representatives(&self) -> &[bool] {
        &self.representatives
    }

    /// The split leg of the representative half.
    pub fn leg(&self) -> usize {
        self.leg
    }

    /// The amplitude basis size `B` (columns `o = h B + a`).
    pub fn basis(&self) -> usize {
        self.basis
    }

    /// The partner (helicity flip) of Born row `h`.
    pub fn partner_row(&self, h: usize) -> usize {
        self.partner[h] as usize
    }

    /// The certified phase of loop order `order` at Born row `h` (either
    /// member of its pair), or `None` where no family closes the row.
    pub fn phase(&self, order: usize, h: usize) -> Option<PartnerPhase> {
        if order >= self.orders || h >= self.rows {
            return None;
        }
        let rep = if self.representatives[h] {
            h
        } else {
            self.partner[h] as usize
        };
        self.phases[order * self.rows + rep]
    }

    /// The source of a reconstructed column: for column `column` of a
    /// partner (non-representative) row at loop order `order`, the
    /// representative column `o` and phase with `N(column) = phase ·
    /// conj(N(o))`; `None` for a representative column, or a column no
    /// family closes (an exact zero).
    pub fn source(&self, order: usize, column: usize) -> Option<(usize, PartnerPhase)> {
        if self.basis == 0 {
            return None;
        }
        let (h, a) = (column / self.basis, column % self.basis);
        if h >= self.rows || self.representatives[h] {
            return None;
        }
        let rep = self.partner[h] as usize;
        let phase = self
            .phases
            .get(order * self.rows + rep)
            .copied()
            .flatten()?;
        Some((rep * self.basis + a, phase))
    }

    /// Whether column `column` belongs to a representative row.
    pub fn is_representative_column(&self, column: usize) -> bool {
        self.basis > 0
            && self
                .representatives
                .get(column / self.basis)
                .copied()
                .unwrap_or(false)
    }

    /// Whether family `f` closes every column on the paired path (its
    /// dependents are not closed under the partner map).
    pub fn closes_all(&self, f: usize) -> bool {
        self.close_all.get(f).copied().unwrap_or(true)
    }
}

/// The key-weight phase `ρ` of a pair of amplitude-vector weights `(w,
/// w')` of partner columns: `Some(Some(ρ))` with `w' = ρ conj(w)` exactly,
/// `Some(None)` when both are zero (the pair closes nothing), and `None`
/// (refused) for an asymmetric zero or a ratio outside `{±1, ±i}`.
fn key_weight_phase(w: &[Rational; 2], wb: &[Rational; 2]) -> Option<Option<GaussUnit>> {
    match (cr_is_zero(w), cr_is_zero(wb)) {
        (true, true) => Some(None),
        (false, false) => exact_conj_unit_ratio(w, wb).map(Some),
        _ => None,
    }
}

/// The Born row involution `h -> h̄` (every leg's helicity negated) of a
/// plan's product rows, or `None` when a leg's sorted helicities are not
/// symmetric about zero or the rows are not their product.
fn born_flip(plan: &LoopProgramV4) -> Option<Vec<u32>> {
    let legs = plan.legs;
    if plan.helicities.len() != legs || legs == 0 {
        return None;
    }
    let mut stride = vec![1usize; legs];
    let mut size = 1usize;
    for leg in (0..legs).rev() {
        let n = plan.helicities[leg].len();
        if n == 0 {
            return None;
        }
        let hels = &plan.helicities[leg];
        if (0..n).any(|k| hels[n - 1 - k].checked_neg() != Some(hels[k])) {
            return None;
        }
        stride[leg] = size;
        size = size.checked_mul(n)?;
    }
    if size != plan.rows {
        return None;
    }
    (0..plan.rows)
        .map(|h| {
            let mut out = 0usize;
            for leg in 0..legs {
                let n = plan.helicities[leg].len();
                let digit = h / stride[leg] % n;
                out += (n - 1 - digit) * stride[leg];
            }
            u32::try_from(out).ok()
        })
        .collect()
}

/// The antipodal split legs of a plan: an even helicity count without a
/// zero helicity (each half of the leg's helicities is a representative
/// half). Odd legs (longitudinal or scalar states) never split.
fn split_legs(plan: &LoopProgramV4) -> Vec<usize> {
    plan.helicities
        .iter()
        .enumerate()
        .filter(|(_, hels)| hels.len().is_multiple_of(2) && !hels.contains(&0))
        .map(|(leg, _)| leg)
        .collect()
}

/// The representative half of split leg `leg`: rows whose `leg` helicity
/// lies in the leg's lower half.
fn leg_half(plan: &LoopProgramV4, leg: usize) -> Vec<bool> {
    let mut stride = 1usize;
    for hels in plan.helicities[leg + 1..].iter() {
        stride *= hels.len();
    }
    let n = plan.helicities[leg].len();
    (0..plan.rows).map(|h| h / stride % n < n / 2).collect()
}

/// The exact physical column mapping of an amplitude-mode dressed plan:
/// `o = h B + a`, each column seeding its own row only, the structural
/// filter symmetric under `flip`, and per row its `(o, w)` in basis order.
/// Returns `B`.
fn column_mapping(plan: &LoopProgramV4, flip: &[u32]) -> Option<usize> {
    let rows = plan.rows;
    if rows == 0 || plan.columns == 0 || !plan.columns.is_multiple_of(rows) {
        return None;
    }
    let basis = plan.columns / rows;
    if plan.column_weights.len() != plan.columns || plan.row_columns.len() != rows {
        return None;
    }
    for o in 0..plan.columns {
        let own = o / basis;
        for h in 0..rows {
            if plan.column_rows.keeps(h, o) && h != own {
                return None;
            }
        }
        // A structurally dropped column is dropped for its partner too.
        let a = o % basis;
        let partner = flip[own] as usize * basis + a;
        if plan.column_rows.keeps(own, o) != plan.column_rows.keeps(flip[own] as usize, partner) {
            return None;
        }
    }
    for (h, columns) in plan.row_columns.iter().enumerate() {
        let mut seen = vec![false; basis];
        for &(o, w) in columns {
            if o / basis != h || w >= plan.key_vectors.first().map_or(0, Vec::len) {
                return None;
            }
            if std::mem::replace(&mut seen[o % basis], true) {
                return None;
            }
            if plan.column_weights[o] != w {
                return None;
            }
        }
    }
    Some(basis)
}

/// The `(o, w)` of row `h` with basis element `a`, if the row seeds it.
fn row_column(plan: &LoopProgramV4, basis: usize, h: usize, a: usize) -> Option<(usize, usize)> {
    plan.row_columns[h]
        .iter()
        .copied()
        .find(|&(o, _)| o % basis == a)
}

/// The proven state of one step's output during the dressed proof: its
/// basis, and per object row its partner (`u32::MAX`: none) and phase
/// (`None`: identically zero).
#[derive(Clone, Default)]
struct DressedRows {
    partner: Vec<u32>,
    phase: Vec<Option<GaussUnit>>,
}

/// One trace contribution proven: (accumulator, seed key, Born row, its
/// partner's Born row, phase of `tr O`).
type TraceLaw = (usize, u32, u32, u32, GaussUnit);

/// The link `(source row, content row) -> target` index of one edge (or one
/// split part), refusing a repeated key (an ambiguous multiplicity).
fn link_index(links: impl Iterator<Item = (u32, u32, u32)>) -> Option<HashMap<(u32, u32), u32>> {
    let mut out: HashMap<(u32, u32), u32> = HashMap::default();
    for (input, row, output) in links {
        if out.insert((input, row), output).is_some() {
            return None;
        }
    }
    Some(out)
}

/// The partner rows and phases of step `s`'s output on basis `u_out`
/// (proof steps 2–3), from its sources' proven rows; `None` when a link has
/// no flipped partner in its edge, the phases or partners disagree, or the
/// partner map is no involution.
#[allow(clippy::too_many_arguments)]
fn dressed_step(
    plan: &LoopProgramV4,
    family: &Family,
    s: usize,
    u_cut: BasisU,
    u_out: BasisU,
    u_step: &[Option<BasisU>],
    proven: &[DressedRows],
    certs: &[Option<ContentCert>],
) -> Option<DressedRows> {
    let step = &family.steps[s];
    let rows = step.rows * plan.object_columns();
    let mut out = DressedRows {
        partner: vec![u32::MAX; rows],
        phase: vec![None; rows],
    };
    let leaf_rows = DressedRows {
        partner: vec![0],
        phase: vec![Some(GaussUnit::PosOne)],
    };
    let zero_leaf = DressedRows {
        partner: vec![0],
        phase: vec![None],
    };
    let source_of = |source: Source| -> Option<(&DressedRows, BasisU)> {
        match source {
            Source::Leaf(l) => {
                let leaf = family.leaves.get(l)?;
                let weight = plan.leaf_weights.get(leaf.weight as usize)?;
                Some((
                    if weight.is_zero() {
                        &zero_leaf
                    } else {
                        &leaf_rows
                    },
                    u_cut,
                ))
            }
            Source::Step(child) => {
                Some((proven.get(child)?, u_step.get(child).copied().flatten()?))
            }
        }
    };
    // One proven contribution `t` with partner `t2` and phase `value`.
    let assign = |out: &mut DressedRows, t: u32, t2: u32, value: GaussUnit| -> Option<()> {
        let t = t as usize;
        if t >= rows || t2 as usize >= rows {
            return None;
        }
        match out.partner[t] {
            u32::MAX => out.partner[t] = t2,
            p if p == t2 => {}
            _ => return None,
        }
        match out.phase[t] {
            None => out.phase[t] = Some(value),
            Some(p) if p == value => {}
            Some(_) => return None,
        }
        Some(())
    };
    // One link `(input, content row) -> output` of an edge whose links are
    // indexed by `index`.
    let link = |out: &mut DressedRows,
                src: &DressedRows,
                content: &Content,
                phases: &[Option<GaussUnit>],
                index: &HashMap<(u32, u32), u32>,
                (input, row, output): (u32, u32, u32)|
     -> Option<()> {
        let row_phase = *phases.get(row as usize)?;
        // `X_c(row)` and `X_c(flip(row))` both identically zero.
        let Some(phi) = row_phase else {
            return Some(());
        };
        // An identically zero source row (and, proven, its partner).
        let Some(psi) = *src.phase.get(input as usize)? else {
            return Some(());
        };
        let partner_input = *src.partner.get(input as usize)?;
        if partner_input == u32::MAX {
            return None;
        }
        let flipped = *content.flip_row.get(row as usize)?;
        let &target = index.get(&(partner_input, flipped))?;
        assign(out, output, target, psi.mul(phi))
    };
    match &step.split {
        None => {
            for edge in &step.edges {
                let (src, u_in) = source_of(edge.source)?;
                let content = plan.contents.get(edge.content)?;
                let phases = certs.get(edge.content)?.as_ref()?.get(u_in, u_out)?;
                let triples = || edge.links.iter().map(|l| (l.input, l.block, l.output));
                let index = link_index(triples())?;
                for triple in triples() {
                    link(&mut out, src, content, phases, &index, triple)?;
                }
            }
        }
        Some(split) => {
            if split.parts.len() != step.edges.len() {
                return None;
            }
            for (edge, parts) in step.edges.iter().zip(&split.parts) {
                let content = plan.contents.get(edge.content)?;
                if parts.len() != content.terms.len() {
                    return None;
                }
                let (src, u_in) = source_of(edge.source)?;
                let phases = certs.get(edge.content)?.as_ref()?.get(u_in, u_out)?;
                for (t, part) in parts.iter().enumerate() {
                    if part.content != edge.content || part.term != t {
                        return None;
                    }
                    let term_rows = &content.terms[t].rows;
                    let triples = || {
                        part.links.iter().map(|l| {
                            let row = term_rows.get(l.block as usize).0;
                            (l.input, row as u32, l.output)
                        })
                    };
                    if part
                        .links
                        .iter()
                        .any(|l| l.block as usize >= term_rows.len())
                    {
                        return None;
                    }
                    let index = link_index(triples())?;
                    for triple in triples() {
                        link(&mut out, src, content, phases, &index, triple)?;
                    }
                }
            }
        }
    }
    // The partner map is an involution on the nonzero rows, consistent with
    // the law applied twice: `ψ(π t) = ψ(t) s_cut s_out`.
    let twice = u_cut.sq_sign().mul(u_out.sq_sign());
    for t in 0..rows {
        let Some(psi) = out.phase[t] else {
            if out.partner[t] != u32::MAX {
                return None;
            }
            continue;
        };
        let p = out.partner[t] as usize;
        if p >= rows || out.partner[p] as usize != t || out.phase[p] != Some(psi.mul(twice)) {
            return None;
        }
        if p == t && twice != GaussUnit::PosOne {
            return None;
        }
    }
    Some(out)
}

/// Backtracking over the bases of one trace sub-tree's steps (children
/// first, as `solve_subtree`), collecting the trace laws of its root.
#[allow(clippy::too_many_arguments)]
fn solve_dressed(
    plan: &LoopProgramV4,
    family: &Family,
    sub_steps: &[usize],
    pos: usize,
    root: usize,
    u_cut: BasisU,
    certs: &[Option<ContentCert>],
    u_step: &mut [Option<BasisU>],
    proven: &mut [DressedRows],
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
    let candidates: &[BasisU] = if s == root {
        std::slice::from_ref(&u_cut)
    } else {
        BasisU::loop_candidates(step.d_out)
    };
    for &u_out in candidates {
        let Some(rows) = dressed_step(plan, family, s, u_cut, u_out, u_step, proven, certs) else {
            continue;
        };
        u_step[s] = Some(u_out);
        proven[s] = rows;
        if solve_dressed(
            plan,
            family,
            sub_steps,
            pos + 1,
            root,
            u_cut,
            certs,
            u_step,
            proven,
            budget,
        ) {
            return true;
        }
        u_step[s] = None;
        proven[s] = DressedRows::default();
    }
    false
}

/// The trace laws of every trace step of family `f` (proof steps 1–4), or
/// `None` when a sub-tree admits no consistent basis assignment.
fn dressed_family_laws(
    plan: &LoopProgramV4,
    f: usize,
    flip: &[u32],
    certs: &[Option<ContentCert>],
) -> Option<Vec<TraceLaw>> {
    let family = &plan.families[f];
    let n_steps = family.steps.len();
    if family.row_traces.len() != n_steps {
        return None;
    }
    let mut root_of = vec![usize::MAX; n_steps];
    let mut roots = Vec::new();
    for s in (0..n_steps).rev() {
        let step = &family.steps[s];
        if step.trace.is_some() {
            if family.row_traces[s].is_none() {
                return None;
            }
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
                    return None;
                }
                root_of[child] = r;
            }
        }
    }
    let mut laws = Vec::new();
    for root in roots {
        let sub_steps: Vec<usize> = (0..=root).filter(|&s| root_of[s] == root).collect();
        if sub_steps.len() > MAX_SUBTREE_STEPS {
            return None;
        }
        let step = &family.steps[root];
        if !matches!(step.d_alpha, 1 | 4) {
            return None;
        }
        let trace: &RowTrace = family.row_traces[root].as_ref()?;
        let k = step.trace?;
        if k >= family.orders.len() || trace.rows.len() != step.rows {
            return None;
        }
        let mut found = None;
        for &u_cut in BasisU::loop_candidates(step.d_alpha) {
            let mut u_step = vec![None; n_steps];
            let mut proven = vec![DressedRows::default(); n_steps];
            let mut budget = MAX_BACKTRACK_VISITS;
            if solve_dressed(
                plan,
                family,
                &sub_steps,
                0,
                root,
                u_cut,
                certs,
                &mut u_step,
                &mut proven,
                &mut budget,
            ) {
                found = Some(std::mem::take(&mut proven[root]));
                break;
            }
        }
        let rows = found?;
        for (r, phase) in rows.phase.iter().enumerate() {
            let Some(psi) = *phase else {
                continue;
            };
            let (h, hb) = (trace.rows[r], trace.rows[rows.partner[r] as usize]);
            // The trace's Born rows are exact helicity partners.
            if flip.get(h as usize).copied() != Some(hb) {
                return None;
            }
            laws.push((k, trace.key, h, hb, psi));
        }
    }
    Some(laws)
}

/// Whether the dependent columns of `dependents` are closed under the
/// column partner map `o(h, a) -> o(h̄, a)`.
fn dependents_closed(dependents: &Dependents, flip: &[u32], basis: usize) -> bool {
    dependents.dependent.iter().all(|dependent| {
        dependent.iter().enumerate().all(|(o, &d)| {
            let partner = flip[o / basis] as usize * basis + o % basis;
            dependent.get(partner).copied() == Some(d)
        })
    })
}

/// The content certificates of every content the families read (contents
/// with equal structural keys share one proof), or `None` when one fails.
pub(super) fn certify_used_contents(
    plan: &LoopProgramV4,
    block_certs: &[BlockCert],
    constants: &[[Rational; 2]],
) -> Option<Vec<Option<ContentCert>>> {
    let mut used_contents: BTreeSet<usize> = BTreeSet::new();
    for family in &plan.families {
        for step in &family.steps {
            match &step.split {
                None => {
                    for edge in &step.edges {
                        used_contents.insert(edge.content);
                    }
                }
                Some(split) => {
                    for part in split.parts.iter().flatten() {
                        used_contents.insert(part.content);
                    }
                }
            }
        }
    }
    let used_vec: Vec<usize> = used_contents.into_iter().collect();
    let keys: Vec<Vec<u64>> = used_vec
        .par_iter()
        .map(|&c_idx| content_cert_key(plan, &plan.contents[c_idx], block_certs))
        .collect();
    let mut class_of_key: HashMap<&[u64], usize> = HashMap::default();
    let mut representatives: Vec<usize> = Vec::new();
    let classes: Vec<usize> = used_vec
        .iter()
        .zip(&keys)
        .map(|(&c_idx, key)| {
            *class_of_key.entry(key.as_slice()).or_insert_with(|| {
                representatives.push(c_idx);
                representatives.len() - 1
            })
        })
        .collect();
    let class_certs: Vec<Option<ContentCert>> = representatives
        .par_iter()
        .map(|&c_idx| certify_single_content(plan, &plan.contents[c_idx], block_certs, constants))
        .collect();
    let mut certs_by_content: Vec<Option<ContentCert>> = vec![None; plan.contents.len()];
    for (&c_idx, &class) in used_vec.iter().zip(&classes) {
        certs_by_content[c_idx] = Some(class_certs[class].clone()?);
    }
    Some(certs_by_content)
}

/// Structural checks of the contents the families read: loop dimensions in
/// `{1, 4}`, a complete `flip_row` involution and unique rows per term.
fn contents_eligible(plan: &LoopProgramV4) -> bool {
    let check_content = |c_idx: usize| -> bool {
        let Some(c) = plan.contents.get(c_idx) else {
            return false;
        };
        if !matches!(c.d_in, 1 | 4) || !matches!(c.d_out, 1 | 4) || c.flip_row.len() != c.rows {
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
                if row >= c.rows || std::mem::replace(&mut seen[row], true) {
                    return false;
                }
            }
        }
        true
    };
    plan.families.iter().flat_map(|f| &f.steps).all(|step| {
        matches!(step.d_alpha, 1 | 4)
            && matches!(step.d_out, 1 | 4)
            && match &step.split {
                None => step.edges.iter().all(|e| check_content(e.content)),
                Some(split) => split
                    .parts
                    .iter()
                    .flatten()
                    .all(|p| check_content(p.content)),
            }
    })
}

/// The modelled dressing work of a liveness's families (their chosen
/// forms), the measure the representative leg minimises.
fn dressing_work(plan: &LoopProgramV4, live: &crate::loop_v2::plan::LiveRows) -> u64 {
    live.listed()
        .iter()
        .map(|&f| {
            let family = live.family(f).unwrap_or(&plan.families[f]);
            family
                .steps
                .iter()
                .map(|step| match (step.split.is_some(), step.costs) {
                    (true, (_, Some(split))) => split.work,
                    (_, (fused, _)) => fused.work,
                })
                .sum::<u64>()
        })
        .sum()
}

/// The exact dressed-row partner certificate of an amplitude-mode plan and
/// binding ([`InducedPartners`]) with the shared values its proofs read, or
/// `Ok(None)` when a guard or proof fails (the plan then runs every row).
///
/// Guards: an amplitude-mode dressed plan of three or more legs (two rows
/// suffice), product rows of symmetric helicities, an antipodal split leg,
/// the exact column mapping, no observable columns or row restriction in
/// the tree program, scale-independent Born model values, real binding
/// (complex-mass imaginary parts absent or exactly zero), and certified
/// sources, tree interactions, block rows and contents.
pub fn certify_induced(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    bound: &BoundParameters<f64>,
) -> RusticolResult<Option<(InducedPartners, CertifiedBoundSnapshot)>> {
    Ok(certify_induced_inner(plan, trees, bound))
}

fn certify_induced_inner(
    plan: &LoopProgramV4,
    trees: &TreeProgram,
    bound: &BoundParameters<f64>,
) -> Option<(InducedPartners, CertifiedBoundSnapshot)> {
    if !plan.amplitude
        || !plan.dressed
        || plan.merged.is_some()
        || plan.forward.is_some()
        || trees.has_columns()
        || trees.is_row_restricted()
        || plan.legs < 3
        || plan.rows < 2
        || trees.rows != plan.rows
        || plan.families.is_empty()
    {
        return None;
    }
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
    let flip = born_flip(plan)?;
    let legs = split_legs(plan);
    if legs.is_empty() {
        return None;
    }
    let basis = column_mapping(plan, &flip)?;
    if !contents_eligible(plan) {
        return None;
    }
    let snapshot = CertifiedBoundSnapshot::from_bound(bound)?;

    // Exact external masses, constants and couplings.
    let mut exact_masses = bound.trees.masses.clone();
    for (&pdg, &m) in &bound.trees.derived_masses {
        let r = Rational::try_from(m).ok().filter(|_| m.is_finite())?;
        check_rat(&r)?;
        exact_masses.insert(pdg, r);
    }
    let constants = bound
        .constants
        .iter()
        .map(exact_cplx_from_f64)
        .collect::<Option<Vec<_>>>()?;

    // Sources, tree interactions and block rows (the block currents the
    // contents read); pole-only tree outputs are refused.
    if trees
        .interactions
        .steps
        .iter()
        .any(|s| s.outputs.iter().any(|o| o.5))
    {
        return None;
    }
    let layout = StateLayout {
        size: trees.state_size,
        model_offset: trees.model_offset,
        model_block: trees.model_count,
    };
    let (source_certs, _) = certify_sources(
        &trees.sources,
        trees.legs,
        &plan.helicities,
        &exact_masses,
        layout,
    )?;
    let model = bound.trees.model.first()?;
    let tree_certs = certify_interactions(
        &trees.interactions,
        layout,
        &trees.momentum_slots,
        source_certs,
        model,
        true,
    )?;
    let block_certs = certify_block_rows(trees, &tree_certs)?;
    let certs = certify_used_contents(plan, &block_certs, &constants)?;

    // Every family's trace laws (proof steps 1–4).
    let laws: Vec<Vec<TraceLaw>> = (0..plan.families.len())
        .into_par_iter()
        .map(|f| dressed_family_laws(plan, f, &flip, &certs))
        .collect::<Option<Vec<_>>>()?;

    // Key weights and the per-(order, row) phases (steps 5–6).
    let rows = plan.rows;
    let orders = plan.order_count;
    let mut phases: Vec<Option<GaussUnit>> = vec![None; orders * rows];
    for (f, family_laws) in laws.iter().enumerate() {
        let family = &plan.families[f];
        for &(k, key, h, hb, psi) in family_laws {
            let order = *family.orders.get(k)?;
            if order >= orders {
                return None;
            }
            let vector = plan.key_vectors.get(key as usize)?;
            let (h, hb) = (h as usize, hb as usize);
            for a in 0..basis {
                let here = row_column(plan, basis, h, a);
                let there = row_column(plan, basis, hb, a);
                let (w, wb) = match (here, there) {
                    (None, None) => continue,
                    (Some((_, w)), Some((_, wb))) => (w, wb),
                    _ => return None,
                };
                let Some(rho) = key_weight_phase(vector.get(w)?, vector.get(wb)?)? else {
                    continue;
                };
                let eta = psi.mul(rho);
                for row in [h, hb] {
                    let slot = &mut phases[order * rows + row];
                    match *slot {
                        None => *slot = Some(eta),
                        Some(p) if p == eta => {}
                        Some(_) => return None,
                    }
                }
            }
        }
    }

    // Dependent columns stay eliminated where closed under the partner map.
    let close_all: Vec<bool> = plan
        .families
        .iter()
        .map(|family| {
            let dependents = family.dependents.get_or_init(|| plan.dependents_of(family));
            !dependents.is_empty() && !dependents_closed(dependents, &flip, basis)
        })
        .collect();

    // The split leg whose representative half dresses least.
    let listed: Vec<usize> = (0..plan.families.len()).collect();
    let mut best: Option<(u64, usize)> = None;
    for &leg in &legs {
        let half = leg_half(plan, leg);
        let work = match plan.live_rows_structural(&half, &listed) {
            Ok(Some(live)) => dressing_work(plan, &live),
            _ => continue,
        };
        if best.is_none_or(|(w, _)| work < w) {
            best = Some((work, leg));
        }
    }
    let (_, leg) = best?;
    let representatives = leg_half(plan, leg);
    Some((
        InducedPartners {
            rows,
            basis,
            orders,
            leg,
            representatives,
            partner: flip,
            phases: phases
                .into_iter()
                .map(|p| p.map(PartnerPhase::of))
                .collect(),
            close_all,
        },
        snapshot,
    ))
}

#[cfg(test)]
impl InducedPartners {
    /// A partner record from its parts (tests).
    pub(crate) fn for_tests(
        rows: usize,
        basis: usize,
        orders: usize,
        representatives: Vec<bool>,
        partner: Vec<u32>,
        phases: Vec<Option<PartnerPhase>>,
    ) -> Self {
        Self {
            rows,
            basis,
            orders,
            leg: 0,
            representatives,
            partner,
            phases,
            close_all: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `conj_times` is `phase · conj(z)` and `times` is `phase · z`, by
    /// exchange and sign only; `conj_times` is an involution for every unit
    /// (`p conj(p conj(z)) = |p|^2 z`).
    #[test]
    fn partner_phases_are_exact_unit_maps() {
        let values = [
            (1.5_f64, -2.25_f64),
            (-0.0, 3.0),
            (f64::INFINITY, -1.0),
            (7.0, 0.0),
        ];
        for phase in [
            PartnerPhase::PosOne,
            PartnerPhase::NegOne,
            PartnerPhase::PosI,
            PartnerPhase::NegI,
        ] {
            let [pr, pi] = phase.components();
            let (pr, pi) = (f64::from(pr), f64::from(pi));
            for &(x, y) in &values {
                let (re, im) = phase.conj_times(&x, &y);
                if x.is_finite() && y.is_finite() {
                    // (pr + i pi)(x - i y)
                    assert_eq!((re, im), (pr * x + pi * y, pi * x - pr * y));
                    let (re2, im2) = phase.times(&x, &y);
                    assert_eq!((re2, im2), (pr * x - pi * y, pr * y + pi * x));
                }
                let (x2, y2) = phase.conj_times(&re, &im);
                assert_eq!((x2.to_bits(), y2.to_bits()), (x.to_bits(), y.to_bits()));
            }
        }
    }

    /// Key weights: `w' = ρ conj(w)` gives `ρ`; a pair of zeros closes
    /// nothing; an asymmetric zero or a non-unit ratio refuses the proof.
    #[test]
    fn key_weight_phases_refuse_asymmetric_zeros_and_non_units() {
        let r = |n: i64, d: i64| Rational::from((n, d));
        let w = [r(3, 2), r(-1, 3)];
        // conj(w) = (3/2, 1/3); i conj(w) = (-1/3, 3/2); -conj(w) = (-3/2, -1/3).
        assert_eq!(
            key_weight_phase(&w, &[r(3, 2), r(1, 3)]),
            Some(Some(GaussUnit::PosOne))
        );
        assert_eq!(
            key_weight_phase(&w, &[r(-1, 3), r(3, 2)]),
            Some(Some(GaussUnit::PosI))
        );
        assert_eq!(
            key_weight_phase(&w, &[r(-3, 2), r(-1, 3)]),
            Some(Some(GaussUnit::NegOne))
        );
        let zero = [r(0, 1), r(0, 1)];
        assert_eq!(key_weight_phase(&zero, &zero), Some(None));
        assert_eq!(key_weight_phase(&w, &zero), None);
        assert_eq!(key_weight_phase(&zero, &w), None);
        // w' = w (not a unit times conj(w)) and a scaled conjugate.
        assert_eq!(key_weight_phase(&w, &w), None);
        assert_eq!(key_weight_phase(&w, &[r(3, 1), r(2, 3)]), None);
    }
}
