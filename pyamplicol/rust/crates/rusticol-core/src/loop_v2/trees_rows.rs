// SPDX-License-Identifier: 0BSD

//! The rows a tree program evaluates for a plan whose observable columns
//! keep some Born helicity rows only (MQ-SELECT, DESIGN.md §8.5).
//!
//! The plan's loader keeps the schedule-B row links that a kept Born row
//! reaches and builds its fused factors and split currents on the rows
//! those links read (`plan/live.rs`, [`LoopProgramV4::read_rows`]). A tree
//! program with observable columns (`TreeProgram::set_columns`, whose
//! outputs the columns, the block rows and the seeds' Born components are)
//! then evaluates only what those read: the plan block rows of the read
//! factor and current rows (each with its further terms, `block_row_terms`,
//! where the tree engine splits the block current into several trees by
//! flavour flow), and the root closures (Born and counterterm) of the kept
//! Born rows. The interactions and output slots of both interaction
//! programs follow by backward liveness over their states
//! (an output is kept when a later read or a closure reads its slot, an
//! interaction when an output reads its accumulator); the closures skip the
//! other rows, whose Born and counterterm components stay zero, as a spin
//! source's dropped rows do. The kept interactions run in their order on
//! the same values and every kernel row is independent, so every value read
//! is bitwise the full program's. An amplitude-mode plan (loop-induced, no
//! observable columns) restricts the same way, at load and per call: its
//! Born components are the plan's units, so a dropped row's closures only
//! form its counterterm kets, which stay zero (lit-dress (H)). A seeded
//! plan without columns, or columns keeping every row, runs the program
//! whole.
//!
//! **Per call** (MF-MASKS-ROWS): an evaluation-time selection's kept Born
//! rows on a template program (`plan::LiveRows`: the dressed families
//! pruned per call and the factor and current rows they read) give the same
//! restriction for one call ([`TreeRows`], `TreeProgram::live_rows`): the
//! interactions and outputs it keeps are flags over the program's own
//! (the program and its runtime stay whole), run by `run_interactions` in
//! their order, and the closures skip the other rows, whose Born components
//! the call's sources zero anyway.

use super::{Interactions, Term, TermInput, TreeProgram};
use crate::loop_v2::plan::{LiveRows, LoopProgramV4, ReadRows};

/// The Born rows a plan's columns keep and the plan block rows its kept
/// links read.
pub(super) struct Restriction {
    rows: Vec<bool>,
    blocks: Vec<bool>,
}

impl Restriction {
    /// The restriction of `plan`, when its columns leave some Born row
    /// unseeded and its loader restricted the rows its inputs are built on
    /// (`LoopProgramV4::read_rows`).
    pub(super) fn of(plan: &LoopProgramV4) -> Option<Self> {
        if !plan.column_rows.restricts() {
            return None;
        }
        let read = plan.read_rows.as_ref()?;
        let rows: Vec<bool> = (0..plan.rows)
            .map(|row| (0..plan.columns).any(|column| plan.column_rows.keeps(row, column)))
            .collect();
        if rows.iter().all(|&kept| kept) {
            return None;
        }
        Some(Self::reading(plan, rows, read))
    }

    /// The Born rows `rows` and the plan block rows `read`'s factor and
    /// current rows read.
    fn reading(plan: &LoopProgramV4, rows: Vec<bool>, read: &ReadRows) -> Self {
        let mut blocks = vec![false; plan.block_rows.len()];
        let mut mark = |ids: &[u32]| ids.iter().for_each(|&id| blocks[id as usize] = true);
        for (factor, &(content, _shift)) in plan.factors.iter().enumerate() {
            for term in &plan.contents[content].terms {
                for (row, ids) in term.rows.iter() {
                    if read.factors[factor][row] {
                        mark(ids);
                    }
                }
            }
        }
        for (current, &(content, term)) in plan.currents.iter().enumerate() {
            let rows = &plan.contents[content].terms[term].rows;
            for ((_row, ids), &read) in rows.iter().zip(&read.currents[current]) {
                if read {
                    mark(ids);
                }
            }
        }
        Self { rows, blocks }
    }
}

/// The interactions and outputs of an interaction program one call keeps:
/// per step, per kernel group a flag per interaction, and a flag per output
/// (`liveness`, whose flags `prune` keeps).
pub(super) struct Liveness {
    pub(super) steps: Vec<(Vec<Vec<bool>>, Vec<bool>)>,
}

/// The row liveness of one evaluation's tree fill (module docs): the Born
/// rows the root closures evaluate and the interactions and outputs of both
/// interaction programs it keeps.
pub struct TreeRows {
    pub(super) closure_rows: Vec<bool>,
    /// Optional separate kept rows for counterterm closures, counterterm
    /// interferences, and Born squaring (used by split per-family parity
    /// halving: Born trees keep `closure_rows` for per-family leg masks while
    /// counterterms and `|A0|^2` run only on the single optimal parity half).
    pub(super) ct_closure_rows: Option<Vec<bool>>,
    /// Optional separate kept rows for Born squaring (`|A0|^2` on a certified
    /// parity half, doubled after fill), independent of the counterterms'.
    pub(super) born_square_rows: Option<Vec<bool>>,
    pub(super) trees: Liveness,
    pub(super) counterterms: Option<Liveness>,
    /// True when derived from structurally zero Born rows rather than a
    /// caller-requested helicity selection.
    pub(super) structural: bool,
    /// Certified Born partner reconstruction: `closure_rows` holds one row
    /// per live antipodal pair, and the fill reconstructs the partners right
    /// after the Born closures (`TreeProgram::fill_chunk`).
    pub(super) born_partners: Option<std::sync::Arc<crate::loop_v2::parity::BornPartners>>,
    /// The same liveness without reconstruction (Born closures on every row
    /// the families and counterterms read): what a fill replays when a
    /// reconstructed point meets a nonfinite value.
    pub(super) fallback: Option<Box<TreeRows>>,
}

impl TreeRows {
    /// Whether the fill reconstructs Born partner rows.
    pub fn reconstructs_born(&self) -> bool {
        self.born_partners.is_some()
    }

    /// The Born rows whose root closures run (`closure_rows`) and the rows
    /// reconstructed from them (none without reconstruction).
    pub fn closure_work(&self) -> (usize, usize) {
        let executed = self.closure_rows.iter().filter(|&&k| k).count();
        let reconstructed = self
            .born_partners
            .as_ref()
            .map_or(0, |partners| partners.partners().count());
        (executed, reconstructed)
    }
}

impl TreeProgram {
    /// Evaluate only what `restriction` reads (module docs): the kept rows'
    /// closures and the interactions and outputs they and the read block
    /// rows need. Before the program's runtimes are built (their weights
    /// follow its interactions).
    pub(super) fn restrict_rows(&mut self, restriction: Restriction) {
        let (mut trees, mut counterterms) = self.needed(&restriction);
        prune(&mut self.interactions, self.model_offset, &mut trees);
        if let Some(ct) = &mut self.counterterm_trees {
            prune(
                &mut ct.interactions,
                ct.layout.model_offset,
                &mut counterterms,
            );
        }
        self.closure_rows = Some(restriction.rows);
    }

    /// The row liveness of one evaluation whose schedule-B liveness is
    /// `live` (`Executor::live_rows`, on `plan`; module docs): None for a
    /// seeded plan without observable columns (no per-point sources zero
    /// the dropped rows' Born components) or when it keeps every row the
    /// program evaluates. An amplitude-mode plan (loop-induced) restricts
    /// without columns: its Born components are the plan's units, so the
    /// dropped rows' closures only form their counterterm kets, which the
    /// call does not read (lit-dress (H): a helicity selection forms the
    /// kept rows' trees and counterterm kets only). Formed once per
    /// liveness and kept on it ([`LiveRows::tree_rows`]): a call repeating a
    /// cached liveness reuses it.
    pub fn live_rows_cached(
        &self,
        plan: &LoopProgramV4,
        live: &LiveRows,
    ) -> Option<std::sync::Arc<TreeRows>> {
        live.tree_rows(self as *const Self as usize, || self.live_rows(plan, live))
    }

    /// The tree liveness [`Self::live_rows_cached`] keeps, formed anew.
    pub fn live_rows(&self, plan: &LoopProgramV4, live: &LiveRows) -> Option<TreeRows> {
        if self.columns.is_none() && !plan.amplitude {
            return None;
        }
        let rows: Vec<bool> = (0..self.rows)
            .map(|row| {
                live.rows.get(row).copied().unwrap_or(true)
                    && self.closure_rows.as_ref().is_none_or(|kept| kept[row])
            })
            .collect();
        if self
            .closure_rows
            .as_ref()
            .map_or(rows.iter().all(|&k| k), |kept| &rows == kept)
        {
            return None;
        }
        let restriction = Restriction::reading(plan, rows, &live.read);
        let (mut trees, mut counterterms) = self.needed(&restriction);
        Some(TreeRows {
            trees: liveness(&self.interactions, self.model_offset, &mut trees),
            counterterms: self
                .counterterm_trees
                .as_ref()
                .map(|ct| liveness(&ct.interactions, ct.layout.model_offset, &mut counterterms)),
            closure_rows: restriction.rows,
            ct_closure_rows: None,
            born_square_rows: None,
            structural: false,
            born_partners: None,
            fallback: None,
        })
    }

    /// Born helicity rows where at least one Born closure term has every block
    /// present: any other row's Born amplitude is structurally zero for every
    /// phase-space point, parameter binding, and vector source. Returns `None`
    /// when every row has a Born term or the program has no Born closure.
    pub fn structurally_live_born_rows(&self) -> Option<Vec<bool>> {
        live_born_rows(
            self.rows,
            self.components,
            &self.blocks,
            self.terms
                .iter()
                .map(|term| (term.blocks.as_slice(), term.contributions.is_empty())),
        )
    }

    /// Tree-program liveness for structurally zero Born rows (`live` from
    /// `LoopProgramV4::live_rows_structural`): works without observable columns
    /// because every dropped row's Born amplitude is identically zero.
    pub fn live_rows_structural(&self, plan: &LoopProgramV4, live: &LiveRows) -> Option<TreeRows> {
        if plan.amplitude || plan.dressed {
            return None;
        }
        let rows: Vec<bool> = (0..self.rows)
            .map(|row| {
                live.rows.get(row).copied().unwrap_or(true)
                    && self.closure_rows.as_ref().is_none_or(|kept| kept[row])
            })
            .collect();
        if self
            .closure_rows
            .as_ref()
            .map_or(rows.iter().all(|&k| k), |kept| &rows == kept)
        {
            return None;
        }
        let restriction = Restriction::reading(plan, rows, &live.read);
        let (mut trees, mut counterterms) = self.needed(&restriction);
        Some(TreeRows {
            trees: liveness(&self.interactions, self.model_offset, &mut trees),
            counterterms: self
                .counterterm_trees
                .as_ref()
                .map(|ct| liveness(&ct.interactions, ct.layout.model_offset, &mut counterterms)),
            closure_rows: restriction.rows,
            ct_closure_rows: None,
            born_square_rows: None,
            structural: true,
            born_partners: None,
            fallback: None,
        })
    }

    /// Tree-program liveness for certified per-family parity halving: Born
    /// trees and Born root closures keep the families' leg halves
    /// (`scheme.born_rows`, plus block rows read by `live.read`) and the rows
    /// the counterterms read; Born squaring runs only on `ct_half_rows`
    /// (doubled after fill). With `ct_halved` (counterterm halving certified,
    /// or no counterterms) the counterterm trees, root closures and
    /// interferences run on `ct_half_rows` too (doubled), else on every
    /// structurally live row (and the Born closures with them).
    ///
    /// With `partners` (certified Born partner reconstruction), when that
    /// runs fewer Born closures, the closures run on its representatives alone
    /// and the fill reconstructs every partner row: the tree liveness is
    /// then what the read block rows, the representatives' Born closures
    /// and the counterterm closures read (`needed_split`), and the liveness
    /// without reconstruction is kept as its fallback.
    pub fn live_rows_parity_split(
        &self,
        plan: &LoopProgramV4,
        live: &LiveRows,
        scheme: &super::super::parity::ParityScheme,
        ct_halved: bool,
        partners: Option<&std::sync::Arc<crate::loop_v2::parity::BornPartners>>,
    ) -> Option<TreeRows> {
        let whole = self.live_rows_parity_whole(plan, live, scheme, ct_halved)?;
        let Some(partners) = partners else {
            return Some(whole);
        };
        let representatives = partners.representatives();
        // Reconstruction pays only when it runs fewer Born closures than the
        // fill without it (the families' seeds may already be a half).
        let count = |rows: &[bool]| rows.iter().filter(|&&k| k).count();
        let saves = count(representatives) < count(&whole.closure_rows);
        if representatives.len() != self.rows || !saves {
            return Some(whole);
        }
        let ct_rows = whole
            .ct_closure_rows
            .clone()
            .unwrap_or_else(|| scheme.live_born_rows().to_vec());
        let restriction = Restriction::reading(plan, representatives.to_vec(), &live.read);
        let (mut trees, mut counterterms) =
            self.needed_split(representatives, &ct_rows, &restriction.blocks);
        Some(TreeRows {
            trees: liveness(&self.interactions, self.model_offset, &mut trees),
            counterterms: self
                .counterterm_trees
                .as_ref()
                .map(|ct| liveness(&ct.interactions, ct.layout.model_offset, &mut counterterms)),
            closure_rows: representatives.to_vec(),
            ct_closure_rows: Some(ct_rows),
            born_square_rows: whole.born_square_rows.clone(),
            structural: true,
            born_partners: Some(partners.clone()),
            fallback: Some(Box::new(whole)),
        })
    }

    /// [`Self::live_rows_parity_split`] without reconstruction.
    fn live_rows_parity_whole(
        &self,
        plan: &LoopProgramV4,
        live: &LiveRows,
        scheme: &super::super::parity::ParityScheme,
        ct_halved: bool,
    ) -> Option<TreeRows> {
        if plan.amplitude
            || plan.dressed
            || self.closure_rows.is_some()
            || !live.parity_fold()
            || !scheme.is_certified()
        {
            return None;
        }
        let ct_half_rows = scheme.ct_half_rows();
        let live_born_rows = scheme.live_born_rows();
        if scheme.born_rows().len() != self.rows
            || ct_half_rows.len() != self.rows
            || live_born_rows.len() != self.rows
        {
            return None;
        }
        let whole = !ct_halved && self.counterterms.is_some();
        let ct_rows = if whole { live_born_rows } else { ct_half_rows };
        let born_rows: Vec<bool> = scheme
            .born_rows()
            .iter()
            .zip(ct_rows)
            .map(|(&born, &ct)| born || ct)
            .collect();
        let restriction = Restriction::reading(plan, born_rows.clone(), &live.read);
        let (mut trees, mut counterterms) =
            self.needed_split(&born_rows, ct_rows, &restriction.blocks);
        Some(TreeRows {
            trees: liveness(&self.interactions, self.model_offset, &mut trees),
            counterterms: self
                .counterterm_trees
                .as_ref()
                .map(|ct| liveness(&ct.interactions, ct.layout.model_offset, &mut counterterms)),
            closure_rows: born_rows,
            ct_closure_rows: (!whole).then(|| ct_half_rows.to_vec()),
            born_square_rows: Some(ct_half_rows.to_vec()),
            structural: true,
            born_partners: None,
            fallback: None,
        })
    }

    /// The work of one evaluation's tree fill with the row liveness `rows`
    /// (None: the program as loaded): the Born rows whose root closures
    /// run and the interactions of both interaction programs it runs (the
    /// report's `tree closure rows` and `tree interactions`; a call's
    /// liveness and a plan restricting the same rows at load run the same
    /// ones).
    pub fn row_counts(&self, rows: Option<&TreeRows>) -> (usize, usize) {
        // Internal structural/parity pruning preserves the unselected full
        // `tree closure rows` report count expected by caller-selection tests,
        // while `tree interactions` reflects the actual executed interactions.
        let closure_rows = match (rows, &self.closure_rows) {
            (Some(rows), _) if !rows.structural => rows.closure_rows.iter().filter(|&&k| k).count(),
            (_, Some(kept)) => kept.iter().filter(|&&k| k).count(),
            (_, None) => self.rows,
        };
        let all = |interactions: &Interactions| -> usize {
            interactions
                .steps
                .iter()
                .flat_map(|step| &step.groups)
                .map(|(_kernel, edges)| edges.len())
                .sum()
        };
        let kept = |liveness: &Liveness| -> usize {
            liveness
                .steps
                .iter()
                .flat_map(|(groups, _outputs)| groups)
                .flatten()
                .filter(|&&k| k)
                .count()
        };
        let interactions = match rows {
            Some(rows) => kept(&rows.trees) + rows.counterterms.as_ref().map_or(0, kept),
            None => {
                all(&self.interactions)
                    + self
                        .counterterm_trees
                        .as_ref()
                        .map_or(0, |ct| all(&ct.interactions))
            }
        };
        (closure_rows, interactions)
    }

    /// The tree and counterterm state components `restriction` reads: the
    /// read block rows' slots and the closure terms' inputs on the kept rows.
    fn needed(&self, restriction: &Restriction) -> (Vec<bool>, Vec<bool>) {
        self.needed_split(&restriction.rows, &restriction.rows, &restriction.blocks)
    }

    /// Variant of [`Self::needed`] allowing Born closures (`born_rows`) and
    /// counterterm closures (`ct_rows`) to keep different helicity row subsets.
    pub(super) fn needed_split(
        &self,
        born_rows: &[bool],
        ct_rows: &[bool],
        blocks: &[bool],
    ) -> (Vec<bool>, Vec<bool>) {
        let size = self.state_size;
        let counterterm_size = self
            .counterterm_trees
            .as_ref()
            .map_or(0, |ct| ct.layout.size);
        let mut trees = block_slots(&self.block_rows, &self.block_row_terms, blocks, size);
        let mut counterterms = vec![false; counterterm_size];
        let mut closures = |terms: &[Term], rows: &[bool]| {
            for term in terms {
                for row in (0..rows.len()).filter(|&row| rows[row]) {
                    let starts: Option<Vec<usize>> = term
                        .blocks
                        .iter()
                        .map(|&block| self.blocks[block][row])
                        .collect();
                    let Some(starts) = starts else {
                        continue;
                    };
                    for input in &self.layouts[term.layout] {
                        if let TermInput::Current { slot, component } = *input {
                            let index = starts[slot] + component;
                            if index < size {
                                trees[index] = true;
                            } else {
                                counterterms[index - size] = true;
                            }
                        }
                    }
                }
            }
        };
        closures(&self.terms, born_rows);
        if let Some(ct) = &self.counterterms {
            closures(&ct.terms, ct_rows);
        }
        (trees, counterterms)
    }
}

/// The tree state components the read plan block rows `read` take: each
/// read row's slot (`block_rows`: start, dimension, Wick sign) and the slots
/// of its further terms (`block_row_terms`: row, start, Wick sign; a block
/// current the tree engine splits into several trees by flavour flow), on a
/// state of `size` components.
fn block_slots(
    block_rows: &[(usize, usize, i32)],
    block_row_terms: &[(usize, usize, i32)],
    read: &[bool],
    size: usize,
) -> Vec<bool> {
    let mut slots = vec![false; size];
    for (&(start, dimension, _sign), &read) in block_rows.iter().zip(read) {
        if read {
            slots[start..start + dimension].fill(true);
        }
    }
    for &(row, start, _sign) in block_row_terms {
        if read[row] {
            slots[start..start + block_rows[row].1].fill(true);
        }
    }
    slots
}

/// The interactions and outputs of `interactions` that the state components
/// `needed` (after the program) depend on, as flags over the program's own
/// (the program left whole): backward over the steps and in reverse output
/// order within each step, an output is kept when it writes a needed component
/// (which a non-pole output then defines, before marking its own propagator
/// momentum/model reads if an earlier output or step writes them), and an
/// interaction is kept when a kept output reads its accumulator (its current
/// inputs — plus any momentum or model slots written by an earlier step — are
/// then needed). `needed` is left as what the kept program reads from outside.
pub(super) fn liveness(
    interactions: &Interactions,
    model_offset: usize,
    needed: &mut [bool],
) -> Liveness {
    // Reference count of how many outputs before the current point in the
    // reverse walk write each state component. Decrementing each output as we
    // step backward lets both intra-step output dependencies and earlier-step
    // dependencies keep their exact producer without polluting `needed` with
    // external read-only momentum/model slots.
    let mut written_count = vec![0u32; needed.len()];
    for step in &interactions.steps {
        for &(_acc, _prop, _mom, start, dimension, _pole) in &step.outputs {
            let end = start.saturating_add(dimension).min(written_count.len());
            if start < end {
                for count in &mut written_count[start..end] {
                    *count += 1;
                }
            }
        }
    }
    let mark_written_range = |needed: &mut [bool], written: &[u32], start: usize, len: usize| {
        let end = start.saturating_add(len).min(needed.len());
        for idx in start..end {
            if written[idx] > 0 {
                needed[idx] = true;
            }
        }
    };
    let mark_written_models = |needed: &mut [bool], written: &[u32], kernel: usize| {
        if let Some(models) = interactions.models.get(kernel) {
            for &m in models {
                if let Some(idx) = model_offset.checked_add(m)
                    && idx < needed.len()
                    && written[idx] > 0
                {
                    needed[idx] = true;
                }
            }
        }
    };

    let mut steps = Vec::with_capacity(interactions.steps.len());
    for step in interactions.steps.iter().rev() {
        let mut read = vec![false; step.width];
        let mut outputs = vec![false; step.outputs.len()];
        // Outputs execute sequentially in forward order, so walk them in
        // reverse order: an output's propagator reads slots written by earlier
        // outputs of this same step as well as earlier steps.
        for (out_idx, &(accumulator, propagator, momentum, start, dimension, pole)) in
            step.outputs.iter().enumerate().rev()
        {
            let end = start.saturating_add(dimension).min(needed.len());
            if start < end {
                for count in &mut written_count[start..end] {
                    *count -= 1;
                }
            }
            let kept = start < end && needed[start..end].iter().any(|&n| n);
            outputs[out_idx] = kept;
            if kept {
                read[accumulator] = true;
                // A pole-only output is skipped by a finite-only fill (one
                // liveness serves both pole modes): it does not define its
                // components there, so their earlier producer stays live.
                if !pole && start < end {
                    needed[start..end].fill(false);
                }
                // Propagator reads happen before writing `[start..end]`, so
                // mark them after clearing `[start..end]` to preserve any
                // earlier producer of an overlapped momentum/model slot.
                if let Some(prop_k) = propagator {
                    mark_written_range(needed, &written_count, momentum, 4);
                    mark_written_models(needed, &written_count, prop_k);
                }
            }
        }
        let groups = step
            .groups
            .iter()
            .map(|(kernel, edges)| {
                edges
                    .iter()
                    .map(|edge| {
                        let kept = read[edge.accumulator as usize];
                        if kept {
                            let (left, right) = (edge.left as usize, edge.right as usize);
                            needed[left..left + edge.left_dimension as usize].fill(true);
                            needed[right..right + edge.right_dimension as usize].fill(true);
                            mark_written_range(
                                needed,
                                &written_count,
                                edge.left_momentum as usize,
                                4,
                            );
                            mark_written_range(
                                needed,
                                &written_count,
                                edge.right_momentum as usize,
                                4,
                            );
                            mark_written_models(needed, &written_count, *kernel);
                        }
                        kept
                    })
                    .collect()
            })
            .collect();
        steps.push((groups, outputs));
    }
    steps.reverse();
    Liveness { steps }
}

/// Keep the interactions and outputs of `interactions` that the state
/// components `needed` depend on ([`liveness`]'s flags), and drop the
/// kernel groups left without one.
fn prune(interactions: &mut Interactions, model_offset: usize, needed: &mut [bool]) {
    let live = liveness(interactions, model_offset, needed);
    for (step, (groups, outputs)) in interactions.steps.iter_mut().zip(live.steps) {
        let mut kept = outputs.iter();
        step.outputs
            .retain(|_| *kept.next().expect("one flag per output"));
        for ((_kernel, edges), flags) in step.groups.iter_mut().zip(&groups) {
            let mut kept = flags.iter();
            edges.retain(|_| *kept.next().expect("one flag per interaction"));
        }
        step.groups.retain(|(_kernel, edges)| !edges.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Edge, Interactions, Step};
    use super::{block_slots, liveness, prune};
    use symbolica::domains::rational::Rational;

    fn edge(left: u32, right: u32, accumulator: u32) -> Edge {
        Edge {
            left,
            left_dimension: 1,
            right,
            right_dimension: 1,
            left_momentum: 10,
            right_momentum: 10,
            accumulator,
            weight: 0,
            pole: false,
        }
    }

    /// Two steps on a state of 14 components: step 0 forms slot 5 from
    /// slots 0 and 1 (kernel 0) and slot 6 from 2 and 3 (kernel 1); step 1
    /// forms slot 8 from 5 and 0, and slot 9 from 6 and 4 (kernel 0).
    fn program() -> Interactions {
        let output = |accumulator, start| (accumulator, None, 10, start, 1, false);
        Interactions {
            saved: Vec::new(),
            models: Vec::new(),
            planes: None,
            shapes: Vec::new(),
            steps: vec![
                Step {
                    groups: vec![(0, vec![edge(0, 1, 0)]), (1, vec![edge(2, 3, 1)])],
                    width: 2,
                    outputs: vec![output(0, 5), output(1, 6)],
                    index: std::sync::OnceLock::new(),
                    own_reads: std::sync::OnceLock::new(),
                    calls: std::sync::OnceLock::new(),
                },
                Step {
                    groups: vec![(0, vec![edge(5, 0, 0), edge(6, 4, 1)])],
                    width: 2,
                    outputs: vec![output(0, 8), output(1, 9)],
                    index: std::sync::OnceLock::new(),
                    own_reads: std::sync::OnceLock::new(),
                    calls: std::sync::OnceLock::new(),
                },
            ],
            weights: vec![[Rational::from(1), Rational::from(0)]],
        }
    }

    /// Per step, per kept interaction (kernel, left), and the kept output
    /// slots.
    fn kept(program: &Interactions) -> Vec<(Vec<(usize, usize)>, Vec<usize>)> {
        program
            .steps
            .iter()
            .map(|step| {
                let edges = step
                    .groups
                    .iter()
                    .flat_map(|(kernel, edges)| {
                        edges.iter().map(move |e| (*kernel, e.left as usize))
                    })
                    .collect();
                let outputs = step.outputs.iter().map(|output| output.3).collect();
                (edges, outputs)
            })
            .collect()
    }

    /// A read block row takes its slot and its further terms' slots (a
    /// split block current); an unread row takes none of them.
    #[test]
    fn a_read_block_row_takes_its_further_terms_slots() {
        // Rows 0 (slot 0..2) and 1 (slot 2..4); row 0 adds slots 6..8,
        // row 1 adds 8..10 and 10..12.
        let rows = [(0, 2, 1), (2, 2, -1)];
        let terms = [(0, 6, 1), (1, 8, -1), (1, 10, 1)];
        let taken = |read: &[bool]| -> Vec<usize> {
            block_slots(&rows, &terms, read, 14)
                .iter()
                .enumerate()
                .filter_map(|(slot, &taken)| taken.then_some(slot))
                .collect()
        };
        assert_eq!(taken(&[true, false]), [0, 1, 6, 7]);
        assert_eq!(taken(&[false, true]), [2, 3, 8, 9, 10, 11]);
        assert_eq!(taken(&[false, false]), Vec::<usize>::new());
    }

    #[test]
    fn interactions_keep_what_the_needed_slots_depend_on() {
        let needed_of = |slots: &[usize]| {
            let mut needed = vec![false; 14];
            slots.iter().for_each(|&slot| needed[slot] = true);
            needed
        };
        // Slot 8 reads slot 5 (step 0's kernel-0 interaction) and slot 0.
        let mut one = program();
        let mut needed = needed_of(&[8]);
        prune(&mut one, 14, &mut needed);
        assert_eq!(
            kept(&one),
            [(vec![(0, 0)], vec![5]), (vec![(0, 5)], vec![8])]
        );
        // What the program reads from outside: slots 0 and 1.
        assert_eq!(needed, needed_of(&[0, 1]));
        // Slots 9 and 1: slot 1 is an input, slot 9 reads 6 (kernel 1).
        let mut other = program();
        let mut needed = needed_of(&[9, 1]);
        prune(&mut other, 14, &mut needed);
        assert_eq!(
            kept(&other),
            [(vec![(1, 2)], vec![6]), (vec![(0, 6)], vec![9])]
        );
        assert_eq!(needed, needed_of(&[1, 2, 3, 4]));
        // Every output read: the program is whole.
        let mut whole = program();
        prune(&mut whole, 14, &mut needed_of(&[8, 9]));
        assert_eq!(kept(&whole), kept(&program()));
        // Nothing read: no interaction is left.
        let mut none = program();
        prune(&mut none, 14, &mut needed_of(&[]));
        assert!(
            kept(&none)
                .iter()
                .all(|(e, o)| e.is_empty() && o.is_empty())
        );
    }

    /// A call's liveness flags keep what `prune` keeps (the program left
    /// whole) and leave `needed` as `prune` does.
    #[test]
    fn liveness_flags_keep_what_prune_keeps() {
        for slots in [vec![8], vec![9, 1], vec![8, 9], vec![], vec![5, 9]] {
            let needed_of = || {
                let mut needed = vec![false; 14];
                slots.iter().for_each(|&slot| needed[slot] = true);
                needed
            };
            let mut pruned = program();
            let mut after_prune = needed_of();
            prune(&mut pruned, 14, &mut after_prune);
            let whole = program();
            let mut after_flags = needed_of();
            let flags = liveness(&whole, 14, &mut after_flags);
            assert_eq!(after_flags, after_prune, "{slots:?}");
            let flagged: Vec<(Vec<(usize, usize)>, Vec<usize>)> = whole
                .steps
                .iter()
                .zip(&flags.steps)
                .map(|(step, (groups, outputs))| {
                    let edges = step
                        .groups
                        .iter()
                        .zip(groups)
                        .flat_map(|((kernel, edges), kept)| {
                            edges
                                .iter()
                                .zip(kept)
                                .filter(|(_, k)| **k)
                                .map(move |(e, _)| (*kernel, e.left as usize))
                        })
                        .collect();
                    let outputs = step
                        .outputs
                        .iter()
                        .zip(outputs)
                        .filter(|(_, k)| **k)
                        .map(|(output, _)| output.3)
                        .collect();
                    (edges, outputs)
                })
                .collect();
            assert_eq!(flagged, kept(&pruned), "{slots:?}");
        }
    }

    /// An earlier step writing a slot read via `left_momentum` by a kept later
    /// step must not be pruned by backward liveness.
    #[test]
    fn liveness_keeps_producer_read_as_momentum() {
        let mut p = program();
        // Step 0 writes slot 10 (the momentum slot read by step 1's edges).
        p.steps[0].outputs.push((1, None, 10, 10, 1, false));
        let mut needed = vec![false; 14];
        needed[8] = true;
        prune(&mut p, 14, &mut needed);
        // Output writing slot 10 in step 0 must survive because step 1 reads
        // `left_momentum = 10` for kept slot 8.
        let step0_outs: Vec<usize> = p.steps[0].outputs.iter().map(|o| o.3).collect();
        assert!(step0_outs.contains(&10), "producer of slot 10 must be kept");
    }

    /// An earlier output of the SAME step writing a momentum/model slot read by
    /// a later kept output's propagator must not be pruned by backward liveness.
    #[test]
    fn liveness_keeps_same_step_output_producer_for_propagator_read() {
        let mut p = program();
        // Step 0 output 0 writes slot 11 (momentum slot); output 1 applies a
        // propagator (kernel 0) reading momentum slot 11 and writes needed slot 8.
        p.steps[0].outputs = vec![(0, None, 10, 11, 1, false), (1, Some(0), 11, 8, 1, false)];
        p.steps.truncate(1);
        let mut needed = vec![false; 14];
        needed[8] = true;
        let flags = liveness(&p, 14, &mut needed);
        assert_eq!(flags.steps[0].1, vec![true, true]);
        // Same-step output dependency via model slot written before propagator read.
        let mut p_model = program();
        p_model.models = vec![vec![0]];
        p_model.steps[0].outputs = vec![(0, None, 10, 12, 1, false), (1, Some(0), 10, 8, 1, false)];
        p_model.steps.truncate(1);
        let mut needed_model = vec![false; 14];
        needed_model[8] = true;
        let flags_model = liveness(&p_model, 12, &mut needed_model);
        assert_eq!(flags_model.steps[0].1, vec![true, true]);
    }

    /// A Born row is structurally live when a contributing closure term has
    /// every block on it; a term contributing nothing makes none live, and
    /// a constant term, or every row live, leaves no structural zero.
    #[test]
    fn born_rows_without_a_complete_term_are_structurally_zero() {
        use super::live_born_rows;
        let blocks = vec![
            vec![Some(0), Some(1), Some(2), None],
            vec![None, Some(0), Some(1), Some(2)],
        ];
        let rows =
            |terms: &[(&[usize], bool)]| live_born_rows(4, 1, &blocks, terms.iter().copied());
        assert_eq!(
            rows(&[(&[0, 1], false), (&[1], true)]),
            Some(vec![false, true, true, false])
        );
        assert_eq!(
            rows(&[(&[0, 1], false), (&[1], false)]),
            Some(vec![false, true, true, true])
        );
        assert_eq!(rows(&[(&[0], false), (&[1], false)]), None);
        assert_eq!(rows(&[(&[0, 1], false), (&[], false)]), None);
        assert_eq!(rows(&[]), None);
        assert_eq!(
            live_born_rows(4, 0, &blocks, [(&[0][..], false)].into_iter()),
            None
        );
    }
}

/// The structurally live Born rows ([`TreeProgram::structurally_live_born_rows`])
/// of `rows` Born rows and `components` components from the closure blocks
/// (per block, per row its state start or none) and each closure term's
/// (blocks, whether it contributes nothing).
pub(super) fn live_born_rows<'a>(
    rows: usize,
    components: usize,
    blocks: &[Vec<Option<usize>>],
    terms: impl Iterator<Item = (&'a [usize], bool)>,
) -> Option<Vec<bool>> {
    let mut terms = terms.peekable();
    if components == 0 || rows == 0 || terms.peek().is_none() {
        return None;
    }
    let mut live = vec![false; rows];
    for (term_blocks, empty) in terms {
        if empty {
            continue;
        }
        // A constant Born closure term with no blocks is active on every row.
        if term_blocks.is_empty() {
            return None;
        }
        for (row, flag) in live.iter_mut().enumerate() {
            if !*flag
                && term_blocks.iter().all(|&b| {
                    blocks
                        .get(b)
                        .is_some_and(|block| block.get(row).copied().flatten().is_some())
                })
            {
                *flag = true;
            }
        }
    }
    if live.iter().all(|&k| k) {
        None
    } else {
        Some(live)
    }
}
