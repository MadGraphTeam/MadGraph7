// SPDX-License-Identifier: 0BSD

//! Live object rows of the schedule-B steps (MQ-SELECT, DESIGN.md §8.5).
//!
//! A plan whose observable columns keep some Born helicity rows only
//! (`column_rows`: helicity-resolved columns and leading-colour helicity
//! selections) seeds zeros on every other row ([`super::super::seeds`]).
//! Every object row of a step is a sum over row links of a source row times
//! a block row, so the rows no kept seed row reaches hold exact zeros, and
//! the rows no trace reads are never used. The loader drops the row links
//! of both (forward: a link whose source row is dead; backward: a link
//! whose output row no later link or trace reads), the split groups' target
//! rows no kept part link writes, the parts, groups, edges and steps left
//! without one, and recounts each step's modelled work and each family's
//! inputs (fused factors, vertex tensors, split currents): the cost of a
//! step follows its kept rows. The fused factors and split currents are
//! built on the rows the kept links read only ([`super::ReadRows`]; not
//! with a schedule-F or schedule-M program, which reads them too).
//!
//! A split part's link writes a target row of its group, so a row is live in
//! a split step when a part link from a live row writes it, and a part link
//! is kept when its source row is live and its output row is read; a target
//! row is kept when a kept part link of its group writes it.
//!
//! The kept links run in the same order on the same values, so every kept
//! sum is the one the full plan forms less additions of exact zeros: the
//! numerators are equal bitwise up to the sign of a zero (and a non-finite
//! block value on a dropped row no longer reaches a kept one). A plan whose
//! columns keep every row is left as it is. Schedules F and M keep their own
//! programs.
//!
//! **Dressed rows** (route R2, [`LoopProgramV4::dressed`]): the leaves seed
//! one constant row, so nothing dies forward; a trace step closes each
//! object row into the columns of its Born row ([`super::RowTrace`]), so the
//! backward pass keeps a trace step's object rows whose Born row is kept and
//! read by a column (`row_columns`): at load the rows no column reads (the
//! exact helicity-zero filter's drops), per call also the rows a helicity
//! mask drops (a loop-induced single-helicity selection). The pruned copy
//! keeps its trace steps' row closures.

use super::super::kernels::RowLink;
use super::{
    CompactInputs, Content, Edge, Family, LinkInterner, LoopProgramV4, PackedLinks, ReadRows,
    RowLayout, Source, SplitGroup, SplitPart, SplitStep, Step, StepCost, Vertex, fused_cost,
    step_shape,
};
use crate::RusticolResult;
use std::cell::Cell;
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

thread_local! {
    /// Whether a row liveness formed on this thread stores its execution
    /// copies in compact layouts ([`with_compact_layouts`]).
    static COMPACT_LAYOUTS: Cell<bool> = const { Cell::new(true) };
}

/// Run `f` with the compact execution layouts of a row liveness
/// ([`RowLayout::Compact`] object rows and [`CompactInputs`]
/// slabs) switched on or off on the calling thread, where the liveness is
/// formed. A comparison seam for tests and measurements: production keeps
/// them on, and both settings give bitwise the same numerators.
#[doc(hidden)]
pub fn with_compact_layouts<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            COMPACT_LAYOUTS.with(|flag| flag.set(self.0));
        }
    }
    let _restore = Restore(COMPACT_LAYOUTS.with(|flag| flag.replace(enabled)));
    f()
}

fn compact_layouts() -> bool {
    COMPACT_LAYOUTS.with(Cell::get)
}

thread_local! {
    /// The listed family count from which a row liveness formed on this
    /// thread prunes its families in parallel (`with_parallel_prune` in tests).
    static PARALLEL_PRUNE: Cell<usize> = const { Cell::new(PARALLEL_PRUNE_FAMILIES) };
}

/// Run `f` with the listed family count from which a row liveness formed on
/// the calling thread prunes its families on the executor's pool set to
/// `families` (default [`PARALLEL_PRUNE_FAMILIES`]). A comparison seam for
/// tests and measurements: both paths give the same copies, lists and
/// bytes.
#[cfg(test)]
pub(crate) fn with_parallel_prune<R>(families: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            PARALLEL_PRUNE.with(|count| count.set(self.0));
        }
    }
    let _restore = Restore(PARALLEL_PRUNE.with(|count| count.replace(families)));
    f()
}

impl LoopProgramV4 {
    /// Drop the schedule-B row links, edges and steps that only carry the
    /// zeros of the Born rows no column keeps (module docs); the split
    /// parts' shortened link lists are interned in `links`.
    pub(super) fn prune_dead_rows(&mut self, links: &mut LinkInterner) {
        let (seeded, columns, traced) = if self.dressed {
            let Some(traced) = self.traced_rows(None) else {
                return;
            };
            (vec![true], self.object_columns(), Some(traced))
        } else {
            if !self.column_rows.restricts() {
                return;
            }
            let columns = self.columns;
            let seeded: Vec<bool> = (0..self.rows * columns)
                .map(|row| self.column_rows.keeps(row / columns, row % columns))
                .collect();
            (seeded, columns, None)
        };
        for family in &mut self.families {
            (*family, _) = prune_family(
                family,
                &seeded,
                columns,
                &self.contents,
                &self.vertices,
                links,
                traced.as_deref(),
            );
        }
        // The factor and current rows the kept links read (schedules F and
        // M read the plan's chunk inputs too, with links of their own).
        if self.forward.is_none() && self.merged.is_none() {
            self.read_rows = Some(self.rows_read());
        }
    }

    /// The Born rows a dressed-row plan's trace steps close: those read by
    /// a column (`row_columns`) and kept by `mask` (one flag per Born row;
    /// None keeps all); `None` when that is every row a column reads
    /// (nothing to prune).
    fn traced_rows(&self, mask: Option<&[bool]>) -> Option<Vec<bool>> {
        let read = |h: usize| !self.row_columns[h].is_empty();
        let traced: Vec<bool> = (0..self.rows)
            .map(|h| read(h) && mask.is_none_or(|kept| kept[h]))
            .collect();
        if traced.iter().all(|&kept| kept) {
            return None;
        }
        Some(traced)
    }

    /// The content rows of each fused factor and the term rows of each
    /// split current that the kept links of schedule B read.
    fn rows_read(&self) -> ReadRows {
        self.rows_read_by(self.families.iter())
    }

    /// [`Self::rows_read`] by the steps of `families` only.
    fn rows_read_by<'a>(&self, families: impl Iterator<Item = &'a Family>) -> ReadRows {
        let mut factors: Vec<Vec<bool>> = self
            .factors
            .iter()
            .map(|&(content, _)| vec![false; self.contents[content].rows])
            .collect();
        let mut currents: Vec<Vec<bool>> = self
            .currents
            .iter()
            .map(|&(content, term)| vec![false; self.contents[content].terms[term].rows.len()])
            .collect();
        for step in families.flat_map(|family| &family.steps) {
            match &step.split {
                None => {
                    for edge in &step.edges {
                        for link in &edge.links {
                            factors[edge.factor][link.block as usize] = true;
                        }
                    }
                }
                Some(split) => {
                    for part in split.parts.iter().flatten() {
                        for link in part.links.iter() {
                            currents[part.current][link.block as usize] = true;
                        }
                    }
                }
            }
        }
        ReadRows { factors, currents }
    }
}

/// Per-call row liveness of schedule B (MF-MASKS-ROWS, DESIGN.md §8.5).
///
/// An evaluation that keeps some Born rows only (an evaluation-time
/// selection's `rows` mask on the template plan of a stored process, whose
/// columns keep every row) seeds zeros on the other rows, as a plan whose
/// columns keep those rows only does. Per call, each family it dresses is
/// pruned as the loader prunes such a plan ([`prune_family`]: the same
/// forward and backward link liveness, the edges, groups and steps left
/// without a link dropped, the work and the family's inputs recounted), and
/// the fused factor and split current rows the dressed links read are
/// recorded ([`Self::read`]), so the call builds, dresses and (its tree
/// program, `trees_rows.rs`) evaluates what that plan would: the same kept
/// sums in the same order, less additions of exact zeros, equal bitwise up
/// to the sign of a zero. A family left without a step has a zero numerator
/// and is not dressed (its lanes are absent, as under a family mask).
///
/// Memory: a pruned copy is built fresh at the lengths it keeps (a split
/// part's list keeping every link stays shared with the template, a shorter
/// one is packed and interned). A helicity selection ([`Self::live_rows`],
/// the selection path of seeded and dressed-row plans alike: lit-dress (H)
/// for loop-induced, lit-fc-hel (G4) for Born-interfered selections) keeps
/// a copy whenever it drops a link, so the call dresses, closes, scatters
/// and reduces exactly the restriction of its kept rows (USER 2026-11-08
/// ~22:34: a selection evaluates only its rows; a copy is a subset of its
/// template, the memory a call adds); a family whose every link is reached
/// runs its template. Each copy keeps a subset of its template's steps,
/// edges and links, so the copies add at most the sum of the listed
/// families' own heaps (the report's "row-pruned family bytes" against
/// "row-liveness dressed bytes"; the call's peak is measured). A copy
/// derives its walk data (`plan::Walk`: written rows, closed trace rows) on
/// its first walk, as a loaded family does. A family left without a step is
/// never dressed. [`Self::live_rows_keeping`] keeps the earlier
/// seeded-plan rule as an explicit option (no production call takes it): a
/// copy is kept only when it runs at most a given share of its family's row
/// links ([`KEPT_SHARE`] before lit-fc-hel), a family keeping more runs
/// whole on the masked seeds, and if the kept copies together would hold
/// more heap than the dressed families themselves (their own lists, steps,
/// edges, fused links, split groups and parts, and the part lists they
/// read, each once), every family runs whole. The families are pruned on
/// the calling thread with one link interner, or, given a pool of several
/// threads ([`LoopProgramV4::live_rows_on`]), in parallel on that pool,
/// each family with its own interner, its shortened lists then merged in
/// family order into one interner: the copies share equal lists and count
/// their bytes exactly as the serial prune does (the workers' allocator
/// arenas hold the transient lists: some tens of MB more peak on
/// u u~ > g g g g g at eight threads). The executor keeps the recently used
/// livenesses within a byte budget (`V2Executor::live_rows`), and each one
/// forms its tree program's liveness once ([`Self::tree_rows`]).
pub struct LiveRows {
    /// The kept Born rows, one flag per plan row.
    pub rows: Vec<bool>,
    /// The families the call dresses (ascending) and their pruned copies
    /// (`None`: the family runs whole).
    listed: Vec<usize>,
    pruned: Vec<Option<Family>>,
    /// The listed families with a step left (ascending).
    live: Vec<usize>,
    /// Row links the listed families run (pruned or whole).
    links: usize,
    /// The heap of the pruned copies (their own lists, `steps_bytes` and
    /// shortened part lists), and of the listed template families (the
    /// same, with the part lists they read, each once).
    bytes: usize,
    dressed: usize,
    /// The factor and current rows the dressed links read (in the original
    /// row numbering: the tree liveness and the proofs read it).
    pub read: Arc<ReadRows>,
    /// The chunk inputs stored in compact layouts ([`CompactInputs`]; the
    /// copies' links address them by local row).
    pub compact: Arc<CompactInputs>,
    /// Object rows the copies' compact layouts do not store, summed over
    /// their steps (`step.rows × columns` less the rows kept).
    compact_rows: usize,
    /// True when constructed internally from structurally zero Born rows rather
    /// than a caller-requested helicity selection (omits selection report counts).
    structural: bool,
    /// True when this liveness keeps only a certified antipodal parity half
    /// per family; family numerators must be folded to `2i * Im(N(q; H_1))`
    /// before scatter/reduction.
    parity_fold: bool,
    /// Exact `(leg_masks, family_legs)` assignment when built by
    /// [`LoopProgramV4::live_rows_parity_families`], preventing cache aliasing
    /// between distinct parity schemes that share the same union `rows`.
    parity_key: Option<(Vec<Vec<bool>>, Vec<usize>)>,
    /// Certified dressed-row partners (`DressHalving`, built by
    /// [`LoopProgramV4::live_rows_induced`]): the copies dress the
    /// representative rows only, and every family numerator's partner
    /// columns are reconstructed by exact sign/swap before scatter.
    induced: Option<Arc<crate::loop_v2::parity::InducedPartners>>,
    /// The tree program's liveness of these rows
    /// (`TreeProgram::live_rows`), formed on first use by the tree program
    /// whose address is the key ([`Self::tree_rows`]).
    tree_rows: std::sync::OnceLock<(usize, Option<Arc<crate::loop_v2::trees::TreeRows>>)>,
}

/// Families a pool of several threads prunes in parallel at least
/// ([`LoopProgramV4::live_rows_on`]); fewer are pruned on the calling
/// thread.
const PARALLEL_PRUNE_FAMILIES: usize = 16;

/// The share (numerator, denominator) of its family's row links a kept
/// pruned copy of a seeded plan ran at most before lit-fc-hel (G4)
/// ([`LoopProgramV4::live_rows_keeping`]; the selection path keeps every
/// copy that drops a link, [`LoopProgramV4::live_rows`]).
pub const KEPT_SHARE: (usize, usize) = (1, 2);

/// Which pruned copies a row liveness keeps ([`LiveRows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    /// Every copy that drops a link: the row restriction of the kept rows
    /// (a helicity selection).
    Restriction,
    /// A seeded plan's copy only when it runs at most this share
    /// (numerator, denominator) of its family's links, and none when the
    /// copies would hold more heap than their families.
    Share(usize, usize),
}

/// The heap of a family's own short lists: sequence, orders, leaves and
/// inputs.
fn own_bytes(family: &Family) -> usize {
    use std::mem::size_of;
    family.sequence.len() * size_of::<(u64, usize)>()
        + family.orders.len() * size_of::<usize>()
        + family.leaves.len() * size_of::<super::Leaf>()
        + (family.factors.len() + family.vertices.len() + family.currents.len())
            * size_of::<usize>()
        + family.support.as_ref().map_or(0, |support| {
            (support.columns.len() + support.slots.len()) * size_of::<u32>()
        })
}

/// The heap of a family's steps that a pruned copy allocates anew: steps,
/// edges, fused links, split groups (with their targets), part lists and
/// parts (the parts' link lists are packed and shared, `plan/packed.rs`).
fn steps_bytes(family: &Family) -> usize {
    use std::mem::size_of;
    family
        .steps
        .iter()
        .map(|step| {
            let edges: usize = step
                .edges
                .iter()
                .map(|edge| size_of::<Edge>() + edge.links.len() * size_of::<RowLink>())
                .sum();
            let split = step.split.as_ref().map_or(0, |split| {
                let groups: usize = split
                    .groups
                    .iter()
                    .map(|group| size_of::<SplitGroup>() + group.targets.len() * size_of::<u32>())
                    .sum();
                let parts: usize = split
                    .parts
                    .iter()
                    .map(|parts| size_of::<Vec<SplitPart>>() + parts.len() * size_of::<SplitPart>())
                    .sum();
                groups + parts
            });
            size_of::<Step>() + edges + split
        })
        .sum::<usize>()
}

/// The heap of the distinct split-part lists of `family` not yet in
/// `seen` (which then holds them).
fn list_bytes(family: &Family, seen: &mut HashSet<*const PackedLinks>) -> usize {
    family
        .steps
        .iter()
        .filter_map(|step| step.split.as_ref())
        .flat_map(|split| split.parts.iter().flatten())
        .filter(|part| seen.insert(Arc::as_ptr(&part.links)))
        .map(|part| part.links.shared_bytes())
        .sum()
}

/// Row links of a family's steps (fused edges and split parts).
fn family_links(family: &Family) -> usize {
    family
        .steps
        .iter()
        .map(|step| -> usize {
            match &step.split {
                None => step.edges.iter().map(|edge| edge.links.len()).sum(),
                Some(split) => split.parts.iter().flatten().map(|p| p.links.len()).sum(),
            }
        })
        .sum()
}

impl LiveRows {
    /// The families the liveness was formed for.
    pub fn listed(&self) -> &[usize] {
        &self.listed
    }

    /// The listed families with a step left.
    pub fn families(&self) -> &[usize] {
        &self.live
    }

    /// Family `f`'s pruned copy (`None`: not listed, or it runs whole).
    pub fn family(&self, f: usize) -> Option<&Family> {
        self.listed
            .binary_search(&f)
            .ok()
            .and_then(|index| self.pruned[index].as_ref())
    }

    /// Row links the listed families run (pruned copies or whole families).
    pub fn links(&self) -> usize {
        self.links
    }

    /// The heap of the pruned copies in bytes (their steps, edges, fused
    /// links, groups, parts and shortened part lists).
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The heap of the listed template families in bytes (with the part
    /// lists they read, each once): what the copies may hold at most.
    pub fn dressed_bytes(&self) -> usize {
        self.dressed
    }

    /// The listed families that run a pruned copy.
    pub fn pruned(&self) -> usize {
        self.pruned.iter().flatten().count()
    }

    /// Object rows the copies' compact step layouts drop, summed over the
    /// copies' steps ([`RowLayout::Compact`]).
    pub fn compact_object_rows(&self) -> usize {
        self.compact_rows
    }

    /// Whether this liveness came from internal structural zero-Born pruning.
    pub fn structural(&self) -> bool {
        self.structural
    }

    /// Whether this liveness keeps only a certified antipodal parity half and
    /// requires folding family numerators to `2i * Im(N(q; H_1))`.
    pub fn parity_fold(&self) -> bool {
        self.parity_fold
    }

    /// Whether this liveness matches the exact per-family parity assignment
    /// `(leg_masks, family_legs)`.
    pub fn parity_matches(&self, leg_masks: &[Vec<bool>], family_legs: &[usize]) -> bool {
        self.parity_key.as_ref().is_some_and(|(masks, legs)| {
            masks.as_slice() == leg_masks && legs.as_slice() == family_legs
        })
    }

    /// Whether selection-specific report counters (`live-row links`, etc.)
    /// should be emitted for this liveness.
    pub fn reports_counts(&self) -> bool {
        !self.structural
    }

    /// The certified dressed-row partners whose representative rows this
    /// liveness dresses (`DressHalving`), when it is one.
    pub fn induced(&self) -> Option<&Arc<crate::loop_v2::parity::InducedPartners>> {
        self.induced.as_ref()
    }

    /// The tree program liveness of these rows formed by `form` for the
    /// tree program keyed `owner` (its address): formed once and kept, so a
    /// call repeating a cached liveness (`V2Executor::live_rows`) does not
    /// form it again. Another program's is formed by `form` and not kept.
    pub fn tree_rows(
        &self,
        owner: usize,
        form: impl FnOnce() -> Option<crate::loop_v2::trees::TreeRows>,
    ) -> Option<Arc<crate::loop_v2::trees::TreeRows>> {
        if let Some((key, rows)) = self.tree_rows.get() {
            return if *key == owner {
                rows.clone()
            } else {
                form().map(Arc::new)
            };
        }
        let formed = form().map(Arc::new);
        // A concurrent first use keeps the first one set (equal values).
        let _ = self.tree_rows.set((owner, formed.clone()));
        formed
    }

    /// The heap this liveness holds in bytes, approximately: its pruned
    /// copies ([`Self::bytes`]), its read and compact row maps and its
    /// flags (the executor's liveness cache budget).
    pub fn held_bytes(&self) -> usize {
        use std::mem::size_of;
        let flags: usize = self
            .read
            .factors
            .iter()
            .chain(&self.read.currents)
            .map(Vec::len)
            .sum();
        let maps: usize = self
            .compact
            .factor_rows
            .iter()
            .chain(&self.compact.current_rows)
            .flatten()
            .map(|rows| rows.len() * size_of::<u32>())
            .sum();
        self.bytes
            + flags
            + maps
            + self.rows.len()
            + (self.listed.len() + self.live.len()) * size_of::<usize>()
            + self.pruned.len() * size_of::<Option<Family>>()
    }
}

impl LoopProgramV4 {
    /// The row liveness of a helicity selection keeping the Born rows
    /// `rows` (one flag per plan row) and dressing `families` (ascending) by
    /// schedule B ([`LiveRows`]): seeded and dressed-row plans alike keep
    /// every family's pruned copy that drops a link, so the call forms
    /// exactly the restriction of its kept rows (lit-fc-hel (G4); a family
    /// whose every link is reached runs its template). `None` when `rows`
    /// drops no row a column seeds (nothing to prune). The families are
    /// pruned on the calling thread.
    pub fn live_rows(&self, rows: &[bool], families: &[usize]) -> RusticolResult<Option<LiveRows>> {
        self.live_rows_with(None, rows, families, Keep::Restriction, false, false)
    }

    /// [`Self::live_rows`] with the families pruned in parallel on `pool`
    /// when it has several threads ([`LiveRows`]: the same copies, lists
    /// and counts as the serial prune).
    pub fn live_rows_on(
        &self,
        pool: &rayon::ThreadPool,
        rows: &[bool],
        families: &[usize],
    ) -> RusticolResult<Option<LiveRows>> {
        self.live_rows_with(Some(pool), rows, families, Keep::Restriction, false, false)
    }

    /// [`Self::live_rows_structural`] pruned on `pool` ([`Self::live_rows_on`]).
    pub fn live_rows_structural_on(
        &self,
        pool: &rayon::ThreadPool,
        rows: &[bool],
        families: &[usize],
    ) -> RusticolResult<Option<LiveRows>> {
        self.live_rows_with(Some(pool), rows, families, Keep::Restriction, true, false)
    }

    /// Internal row liveness from structurally zero Born rows: identical
    /// pruning to [`Self::live_rows`] without emitting caller-selection report
    /// counters (`LiveRows::reports_counts() == false`).
    pub fn live_rows_structural(
        &self,
        rows: &[bool],
        families: &[usize],
    ) -> RusticolResult<Option<LiveRows>> {
        self.live_rows_with(None, rows, families, Keep::Restriction, true, false)
    }

    /// Internal per-family optimal parity halving: each family `f` is pruned to
    /// its own antipodal half-helicity mask `leg_masks[family_legs[f]]` (fixing
    /// the leg dressed LAST in family `f` so every step of the family is cut by
    /// an exact factor of 2). `born_rows` records the union of kept Born rows
    /// across families. Marks `structural: true` and `parity_fold: true`.
    /// Restricted to `pub(crate)` so external callers cannot enable folding
    /// without a certified `ParityScheme`.
    pub(crate) fn live_rows_parity_families(
        &self,
        pool: Option<&rayon::ThreadPool>,
        born_rows: &[bool],
        leg_masks: &[Vec<bool>],
        family_legs: &[usize],
        families: &[usize],
    ) -> RusticolResult<Option<LiveRows>> {
        if self.dressed || self.amplitude || leg_masks.is_empty() || !self.rows.is_multiple_of(2) {
            return Ok(None);
        }
        super::require(born_rows.len() == self.rows, "one kept flag per Born row")?;
        super::require(
            family_legs.len() == self.families.len(),
            "one parity leg index per plan family",
        )?;
        super::require(
            family_legs.iter().all(|&idx| idx < leg_masks.len()),
            "parity leg index out of range",
        )?;
        super::require(
            families.windows(2).all(|pair| pair[0] < pair[1])
                && families.last().is_none_or(|&f| f < self.families.len()),
            "ascending plan families",
        )?;
        let half = self.rows / 2;
        for mask in leg_masks {
            super::require(mask.len() == self.rows, "one kept flag per Born row")?;
            super::require(
                (0..half).all(|h| !(mask[h] && mask[self.rows - 1 - h])),
                "parity leg mask may not keep both antipodal rows",
            )?;
        }
        let columns = self.columns;
        let keeps = |row: usize| self.column_rows.keeps(row / columns, row % columns);
        let seeded_per_leg: Vec<Vec<bool>> = leg_masks
            .iter()
            .map(|mask| {
                super::require(mask.len() == self.rows, "one kept flag per Born row")?;
                Ok((0..self.rows * columns)
                    .map(|row| mask[row / columns] && keeps(row))
                    .collect())
            })
            .collect::<RusticolResult<_>>()?;
        let mut interner = LinkInterner::default();
        let raw = self.prune_listed(
            pool,
            families,
            |f| seeded_per_leg[family_legs[f]].as_slice(),
            columns,
            None,
            &mut interner,
        );
        let mut pruned: Vec<(Option<Family>, usize, usize)> = families
            .iter()
            .zip(raw)
            .map(|(&f, (mut copy, lists))| {
                let template = &self.families[f];
                copy.support = self.support_of(&copy);
                let (links, whole) = (family_links(&copy), family_links(template));
                if copy.steps.is_empty() || links < whole {
                    let bytes = own_bytes(&copy) + steps_bytes(&copy) + lists;
                    (Some(copy), links, bytes)
                } else {
                    (None, whole, 0)
                }
            })
            .collect();
        let mut seen = HashSet::new();
        let dressed: usize = families
            .iter()
            .map(|&f| {
                let family = &self.families[f];
                own_bytes(family) + steps_bytes(family) + list_bytes(family, &mut seen)
            })
            .sum();
        fn dressed_family<'a>(
            template: &'a [Family],
            (&f, (copy, ..)): (&usize, &'a (Option<Family>, usize, usize)),
        ) -> &'a Family {
            copy.as_ref().unwrap_or(&template[f])
        }
        let live = families
            .iter()
            .zip(&pruned)
            .filter(|&pair| !dressed_family(&self.families, pair).steps.is_empty())
            .map(|(&f, _)| f)
            .collect();
        let read = Arc::new(
            self.rows_read_by(
                families
                    .iter()
                    .zip(&pruned)
                    .map(|pair| dressed_family(&self.families, pair)),
            ),
        );
        let links = pruned.iter().map(|&(_, links, _)| links).sum();
        let (compact, compact_rows) =
            self.compact_copies(families, &mut pruned, &read, columns, &mut interner);
        let bytes = pruned.iter().map(|&(.., bytes)| bytes).sum();
        Ok(Some(LiveRows {
            rows: born_rows.to_vec(),
            listed: families.to_vec(),
            pruned: pruned.into_iter().map(|(copy, ..)| copy).collect(),
            live,
            links,
            bytes,
            dressed,
            read,
            compact,
            compact_rows,
            structural: true,
            parity_fold: true,
            parity_key: Some((leg_masks.to_vec(), family_legs.to_vec())),
            induced: None,
            tree_rows: std::sync::OnceLock::new(),
        }))
    }

    /// The row liveness of certified dressed-row partners (`DressHalving`):
    /// the families pruned to the representative rows
    /// ([`InducedPartners::representatives`](crate::loop_v2::parity::InducedPartners::representatives),
    /// as a helicity selection of them), marked to reconstruct the partner
    /// columns. Restricted to the crate so that only a certificate enables
    /// the reconstruction.
    pub(crate) fn live_rows_induced(
        &self,
        partners: &Arc<crate::loop_v2::parity::InducedPartners>,
        families: &[usize],
    ) -> RusticolResult<Option<LiveRows>> {
        if !self.dressed || !self.amplitude {
            return Ok(None);
        }
        Ok(self
            .live_rows_with(
                None,
                partners.representatives(),
                families,
                Keep::Restriction,
                true,
                false,
            )?
            .map(|mut live| {
                // The copies store their template's columns (their own
                // closures write the representative rows' columns only), so
                // the partner columns are reconstructed in place.
                for (&f, copy) in live.listed.iter().zip(&mut live.pruned) {
                    if let Some(copy) = copy {
                        copy.support.clone_from(&self.families[f].support);
                    }
                }
                live.induced = Some(Arc::clone(partners));
                live
            }))
    }

    /// [`Self::live_rows`] keeping a seeded plan's pruned copy only when it
    /// runs at most `share` (numerator, denominator) of its family's row
    /// links, and no copy when the copies would hold more heap than their
    /// families (the seeded-plan rule before lit-fc-hel, [`KEPT_SHARE`]); a
    /// dressed-row plan keeps its copies whenever they drop a link.
    pub fn live_rows_keeping(
        &self,
        rows: &[bool],
        families: &[usize],
        share: (usize, usize),
    ) -> RusticolResult<Option<LiveRows>> {
        let keep = if self.dressed {
            Keep::Restriction
        } else {
            Keep::Share(share.0, share.1)
        };
        self.live_rows_with(None, rows, families, keep, false, false)
    }

    /// Prune each listed family ([`prune_family`]; `seeded`: its seeded
    /// rows): on the calling thread with `interner`, or with `pool` of
    /// several threads and enough families in parallel, each family with
    /// its own interner, then its shortened lists merged into `interner` in
    /// family order ([`adopt_lists`]): the same copies (equal lists shared),
    /// and per family the bytes of the lists it adds, as the serial prune.
    fn prune_listed<'a>(
        &self,
        pool: Option<&rayon::ThreadPool>,
        families: &[usize],
        seeded: impl Fn(usize) -> &'a [bool] + Sync,
        columns: usize,
        traced: Option<&[bool]>,
        interner: &mut LinkInterner,
    ) -> Vec<(Family, usize)> {
        use rayon::prelude::*;
        let prune = |f: usize, interner: &mut LinkInterner| {
            prune_family(
                &self.families[f],
                seeded(f),
                columns,
                &self.contents,
                &self.vertices,
                interner,
                traced,
            )
        };
        match pool {
            Some(pool)
                if pool.current_num_threads() > 1
                    && families.len() >= PARALLEL_PRUNE.with(Cell::get) =>
            {
                let copies: Vec<Family> = pool.install(|| {
                    families
                        .par_iter()
                        .map(|&f| prune(f, &mut LinkInterner::default()).0)
                        .collect()
                });
                copies
                    .into_iter()
                    .zip(families)
                    .map(|(mut copy, &f)| {
                        let lists = adopt_lists(&mut copy, &self.families[f], interner);
                        (copy, lists)
                    })
                    .collect()
            }
            _ => families.iter().map(|&f| prune(f, interner)).collect(),
        }
    }

    fn live_rows_with(
        &self,
        pool: Option<&rayon::ThreadPool>,
        rows: &[bool],
        families: &[usize],
        keep: Keep,
        structural: bool,
        parity_fold: bool,
    ) -> RusticolResult<Option<LiveRows>> {
        super::require(rows.len() == self.rows, "one kept flag per Born row")?;
        super::require(
            families.windows(2).all(|pair| pair[0] < pair[1])
                && families.last().is_none_or(|&f| f < self.families.len()),
            "ascending plan families",
        )?;
        let (seeded, columns, traced) = if self.dressed {
            // Dressed rows: the trace steps close the kept Born rows a
            // column reads (`traced_rows`; the load already dropped the
            // rows no column reads).
            let traced = self.traced_rows(Some(rows));
            let unchanged = match &traced {
                None => true,
                Some(traced) => {
                    (0..self.rows).all(|h| traced[h] == !self.row_columns[h].is_empty())
                }
            };
            if unchanged {
                return Ok(None);
            }
            (vec![true], self.object_columns(), traced)
        } else {
            let columns = self.columns;
            let keeps = |row: usize| self.column_rows.keeps(row / columns, row % columns);
            let seeded: Vec<bool> = (0..self.rows * columns)
                .map(|row| rows[row / columns] && keeps(row))
                .collect();
            if seeded
                .iter()
                .enumerate()
                .all(|(row, &seed)| seed == keeps(row))
            {
                return Ok(None);
            }
            (seeded, columns, None)
        };
        // One link interner: the parts' shortened lists are shared across
        // the families (a list keeping every link stays the template's).
        // Per listed family: the copy (None: it runs whole), the links it
        // runs, and the heap the copy adds.
        let mut interner = LinkInterner::default();
        let raw = self.prune_listed(
            pool,
            families,
            |_| seeded.as_slice(),
            columns,
            traced.as_deref(),
            &mut interner,
        );
        let mut pruned: Vec<(Option<Family>, usize, usize)> = families
            .iter()
            .zip(raw)
            .map(|(&f, (copy, lists))| {
                let template = &self.families[f];
                let mut copy = copy;
                copy.support = self.support_of(&copy);
                let (links, whole) = (family_links(&copy), family_links(template));
                // A helicity selection evaluates exactly the restriction of
                // its kept rows, so a family dressing a link outside it runs
                // its copy; one whose every link is reached runs its template
                // (the same links). The share rule keeps a copy up to its
                // share of the family's links (the masked seeds' zeros run
                // otherwise).
                let kept = match keep {
                    Keep::Restriction => links < whole,
                    Keep::Share(num, den) => links * den <= whole * num,
                };
                if copy.steps.is_empty() || kept {
                    let bytes = own_bytes(&copy) + steps_bytes(&copy) + lists;
                    (Some(copy), links, bytes)
                } else {
                    (None, whole, 0)
                }
            })
            .collect();
        // The share rule: the copies of the call together hold no more than
        // the families they replace, else every family with a step runs
        // whole. A selection keeps its copies (each a subset of its
        // template: the selection's restriction is the requirement).
        let mut seen = HashSet::new();
        let dressed: usize = families
            .iter()
            .map(|&f| {
                let family = &self.families[f];
                own_bytes(family) + steps_bytes(family) + list_bytes(family, &mut seen)
            })
            .sum();
        let copies: usize = pruned.iter().map(|&(.., bytes)| bytes).sum();
        if matches!(keep, Keep::Share(..)) && copies > dressed {
            for (&f, entry) in families.iter().zip(&mut pruned) {
                if entry.0.as_ref().is_some_and(|copy| !copy.steps.is_empty()) {
                    *entry = (None, family_links(&self.families[f]), 0);
                }
            }
        }
        fn dressed_family<'a>(
            template: &'a [Family],
            (&f, (copy, ..)): (&usize, &'a (Option<Family>, usize, usize)),
        ) -> &'a Family {
            copy.as_ref().unwrap_or(&template[f])
        }
        let live = families
            .iter()
            .zip(&pruned)
            .filter(|&pair| !dressed_family(&self.families, pair).steps.is_empty())
            .map(|(&f, _)| f)
            .collect();
        let read = Arc::new(
            self.rows_read_by(
                families
                    .iter()
                    .zip(&pruned)
                    .map(|pair| dressed_family(&self.families, pair)),
            ),
        );
        let links = pruned.iter().map(|&(_, links, _)| links).sum();
        let (compact, compact_rows) =
            self.compact_copies(families, &mut pruned, &read, columns, &mut interner);
        let bytes = pruned.iter().map(|&(.., bytes)| bytes).sum();
        Ok(Some(LiveRows {
            rows: rows.to_vec(),
            listed: families.to_vec(),
            pruned: pruned.into_iter().map(|(copy, ..)| copy).collect(),
            live,
            links,
            bytes,
            dressed,
            read,
            compact,
            compact_rows,
            structural,
            parity_fold,
            parity_key: None,
            induced: None,
            tree_rows: std::sync::OnceLock::new(),
        }))
    }
}

impl LoopProgramV4 {
    /// Store the execution copies of a row liveness in compact layouts
    /// (off under [`with_compact_layouts`]`(false)`):
    /// each copy's object rows ([`compact_object_rows`]), then the fused
    /// factors and split currents only copies read ([`CompactInputs`], from
    /// `read`, the union of the dressed links' reads) with the copies'
    /// `link.block` rewritten into their local rows. The loaded plan and
    /// `read` stay as they are. Adds each copy's layout metadata to its
    /// bytes; returns the compact inputs and the object rows dropped.
    fn compact_copies(
        &self,
        families: &[usize],
        pruned: &mut [(Option<Family>, usize, usize)],
        read: &ReadRows,
        columns: usize,
        interner: &mut LinkInterner,
    ) -> (Arc<CompactInputs>, usize) {
        let mut inputs = CompactInputs {
            factors: vec![None; self.factors.len()],
            currents: vec![None; self.currents.len()],
            ..CompactInputs::default()
        };
        if !compact_layouts() {
            return (Arc::new(inputs), 0);
        }
        let mut dropped = 0usize;
        for (copy, _, bytes) in pruned.iter_mut() {
            if let Some(copy) = copy
                && let Some((rows, metadata)) = compact_object_rows(copy, columns, interner)
            {
                dropped += rows;
                *bytes += metadata;
            }
        }
        // An input a whole (template) family reads keeps the full layout:
        // its links address the original rows.
        let mut whole_factors = vec![false; self.factors.len()];
        let mut whole_currents = vec![false; self.currents.len()];
        for (&f, (copy, ..)) in families.iter().zip(pruned.iter()) {
            if copy.is_none() {
                let family = &self.families[f];
                family
                    .factors
                    .iter()
                    .for_each(|&id| whole_factors[id] = true);
                family
                    .currents
                    .iter()
                    .for_each(|&id| whole_currents[id] = true);
            }
        }
        let compact = |rows: &[bool], whole: bool| -> Option<u32> {
            let kept = rows.iter().filter(|&&r| r).count();
            (!whole && kept > 0 && kept < rows.len())
                .then(|| u32::try_from(kept).ok())
                .flatten()
        };
        for (id, rows) in read.factors.iter().enumerate() {
            inputs.factors[id] = compact(rows, whole_factors[id]);
        }
        for (id, rows) in read.currents.iter().enumerate() {
            inputs.currents[id] = compact(rows, whole_currents[id]);
        }
        if inputs.is_empty() {
            return (Arc::new(inputs), dropped);
        }
        // The local row of every read row of each compact input.
        let local = |compact: &[Option<u32>], rows: &[Vec<bool>]| -> Vec<Option<Vec<u32>>> {
            compact
                .iter()
                .zip(rows)
                .map(|(c, rows)| c.map(|_| CompactInputs::local_rows(rows)))
                .collect()
        };
        let factor_rows = local(&inputs.factors, &read.factors);
        let current_rows = local(&inputs.currents, &read.currents);
        for copy in pruned.iter_mut().filter_map(|(copy, ..)| copy.as_mut()) {
            remap_blocks(copy, &factor_rows, &current_rows, interner);
        }
        inputs.factor_rows = factor_rows;
        inputs.current_rows = current_rows;
        (Arc::new(inputs), dropped)
    }
}

/// Rewrite the `block` of every link of `family` (an execution copy) that
/// reads a compact input into its local row (`factors`, `currents`: per
/// input id the local row of each original row, `None`: full layout). Every
/// row a copy's link reads is flagged in the liveness's read rows, so the
/// local row exists.
fn remap_blocks(
    family: &mut Family,
    factors: &[Option<Vec<u32>>],
    currents: &[Option<Vec<u32>>],
    interner: &mut LinkInterner,
) {
    let local = |map: &[u32], block: u32| -> u32 {
        let row = map[block as usize];
        assert!(
            row != u32::MAX,
            "a compact input row read by a link is kept"
        );
        row
    };
    for step in &mut family.steps {
        match &mut step.split {
            None => {
                for edge in &mut step.edges {
                    if let Some(map) = &factors[edge.factor] {
                        for link in &mut edge.links {
                            link.block = local(map, link.block);
                        }
                    }
                }
            }
            Some(split) => {
                for part in split.parts.iter_mut().flatten() {
                    if let Some(map) = &currents[part.current] {
                        let packed = PackedLinks::collect(|| {
                            part.links.iter().map(|link| RowLink {
                                block: local(map, link.block),
                                ..link
                            })
                        });
                        part.links = interner.intern(packed);
                    }
                }
            }
        }
    }
}

/// Store the object rows of `family`'s steps (a row-pruned execution copy)
/// densely ([`RowLayout::Compact`]): per step the rows some
/// kept link or split target writes, ascending; the step's link outputs,
/// split targets and, for a dressed trace step, its [`RowTrace::rows`]
/// (gathered) are rewritten into the local rows, and every consumer link's
/// `input` through its child's map (leaf inputs keep the seed numbering).
/// A seeded plan's trace step keeps its small identity layout (its rows are
/// the observable columns its closure reads). The numbering is monotone, so
/// every list keeps its order; the walk data ([`super::Walk`]) is derived
/// from the copy on its first walk. Returns the object rows dropped and the
/// bytes of the layout metadata, or `None` (the family left as it is) when
/// no step drops a row or a consumer reads a row its child does not write
/// (which a pruned copy never does).
fn compact_object_rows(
    family: &mut Family,
    columns: usize,
    interner: &mut LinkInterner,
) -> Option<(usize, usize)> {
    // Per step: (original -> local, local -> original), `None`: identity.
    type Map = (Vec<u32>, Box<[u32]>);
    let mut maps: Vec<Option<Map>> = Vec::with_capacity(family.steps.len());
    for (s, step) in family.steps.iter().enumerate() {
        let dressed_trace = family.row_traces.get(s).is_some_and(Option::is_some);
        if step.trace.is_some() && !dressed_trace {
            maps.push(None);
            continue;
        }
        let total = step.rows.checked_mul(columns)?;
        u32::try_from(total).ok()?;
        let mut retained = vec![false; total];
        let mut inside = true;
        let mut mark = |output: u32| match retained.get_mut(output as usize) {
            Some(flag) => *flag = true,
            None => inside = false,
        };
        match &step.split {
            None => step
                .edges
                .iter()
                .flat_map(|edge| &edge.links)
                .for_each(|link| mark(link.output)),
            Some(split) => {
                split
                    .groups
                    .iter()
                    .flat_map(|group| &group.targets)
                    .for_each(|&target| mark(target));
                for part in split.parts.iter().flatten() {
                    part.links.for_each_output(&mut mark);
                }
            }
        }
        if !inside {
            return None;
        }
        let local_to_original: Vec<u32> = (0..total)
            .filter(|&row| retained[row])
            .map(|row| row as u32)
            .collect();
        if local_to_original.len() == total {
            maps.push(None);
            continue;
        }
        let mut original_to_local = vec![u32::MAX; total];
        for (local, &original) in local_to_original.iter().enumerate() {
            original_to_local[original as usize] = local as u32;
        }
        maps.push(Some((
            original_to_local,
            local_to_original.into_boxed_slice(),
        )));
    }
    if maps.iter().all(Option::is_none) {
        return None;
    }
    let child_map = |edge: &Edge| -> Option<&[u32]> {
        match edge.source {
            Source::Step(child) => maps[child].as_ref().map(|(map, _)| map.as_slice()),
            Source::Leaf(_) => None,
        }
    };
    let kept = |map: Option<&[u32]>, row: u32| {
        map.is_none_or(|map| map.get(row as usize).is_some_and(|&l| l != u32::MAX))
    };
    // Every consumer reads rows its child writes.
    for step in &family.steps {
        for (e, edge) in step.edges.iter().enumerate() {
            let map = child_map(edge);
            if map.is_none() {
                continue;
            }
            let reads_kept = match &step.split {
                None => edge.links.iter().all(|link| kept(map, link.input)),
                Some(split) => split.parts[e]
                    .iter()
                    .all(|part| part.links.iter().all(|link| kept(map, link.input))),
            };
            if !reads_kept {
                return None;
            }
        }
    }
    let remap = |map: Option<&[u32]>, row: u32| map.map_or(row, |map| map[row as usize]);
    let mut dropped = 0usize;
    let mut metadata = 0usize;
    for (s, step) in family.steps.iter_mut().enumerate() {
        let out_map = maps[s].as_ref().map(|(map, _)| map.as_slice());
        let in_maps: Vec<Option<&[u32]>> = step.edges.iter().map(|edge| child_map(edge)).collect();
        match &mut step.split {
            None => {
                for (edge, &in_map) in step.edges.iter_mut().zip(&in_maps) {
                    if out_map.is_none() && in_map.is_none() {
                        continue;
                    }
                    for link in &mut edge.links {
                        link.output = remap(out_map, link.output);
                        link.input = remap(in_map, link.input);
                    }
                }
            }
            Some(split) => {
                for target in split.groups.iter_mut().flat_map(|group| &mut group.targets) {
                    *target = remap(out_map, *target);
                }
                for (parts, &in_map) in split.parts.iter_mut().zip(&in_maps) {
                    if out_map.is_none() && in_map.is_none() {
                        continue;
                    }
                    for part in parts {
                        let packed = PackedLinks::collect(|| {
                            part.links.iter().map(|link| RowLink {
                                output: remap(out_map, link.output),
                                input: remap(in_map, link.input),
                                block: link.block,
                            })
                        });
                        part.links = interner.intern(packed);
                    }
                }
            }
        }
        if let Some((_, local_to_original)) = &maps[s] {
            if let Some(Some(trace)) = family.row_traces.get_mut(s) {
                trace.rows = local_to_original
                    .iter()
                    .map(|&original| trace.rows[original as usize])
                    .collect();
            }
            dropped += step.rows * columns - local_to_original.len();
            metadata += local_to_original.len() * std::mem::size_of::<u32>();
            step.layout = RowLayout::Compact {
                local_to_original: local_to_original.clone(),
            };
        }
    }
    Some((dropped, metadata))
}

/// The live rows of each edge's source: the kept seed rows of a leaf, or
/// the live output rows of a child step.
fn sources<'a>(step: &Step, seeded: &'a [bool], live: &'a [Vec<bool>]) -> Vec<&'a [bool]> {
    step.edges
        .iter()
        .map(|edge| match edge.source {
            Source::Leaf(_) => seeded,
            Source::Step(child) => live[child].as_slice(),
        })
        .collect()
}

/// `family` pruned to the object rows `seeded` reaches and the traces read
/// (module docs), built fresh: every list of the result is allocated at the
/// length it keeps, so a pruned family holds its kept links only (a split
/// part's list that keeps every link stays shared with `family`; a shorter
/// one is interned in `interner`). The template is read only. Also returns
/// the heap of the shortened part lists it added to `interner`.
/// Merge the shortened part lists of `copy` (a [`prune_family`] copy of
/// `template` formed with its own interner) into `interner`: a list equal
/// to one already there is replaced by it, a list the template holds stays
/// shared with it. Returns the bytes of the lists added, as the serial
/// prune counts them.
fn adopt_lists(copy: &mut Family, template: &Family, interner: &mut LinkInterner) -> usize {
    let held: HashSet<*const PackedLinks> = template
        .steps
        .iter()
        .filter_map(|step| step.split.as_ref())
        .flat_map(|split| split.parts.iter().flatten())
        .map(|part| Arc::as_ptr(&part.links))
        .collect();
    let mut lists = 0;
    for split in copy.steps.iter_mut().filter_map(|step| step.split.as_mut()) {
        for part in split.parts.iter_mut().flatten() {
            if !held.contains(&Arc::as_ptr(&part.links)) && interner.adopt(&mut part.links) {
                lists += part.links.shared_bytes();
            }
        }
    }
    lists
}

fn prune_family(
    family: &Family,
    seeded: &[bool],
    columns: usize,
    contents: &[Content],
    vertices: &[Vertex],
    interner: &mut LinkInterner,
    traced: Option<&[bool]>,
) -> (Family, usize) {
    let mut lists = 0;
    let steps = &family.steps;
    // Forward: the object rows a kept seed row reaches.
    let mut live: Vec<Vec<bool>> = Vec::with_capacity(steps.len());
    for step in steps {
        let inputs = sources(step, seeded, &live);
        let mut out = vec![false; step.rows * columns];
        let mut mark = |links: &mut dyn Iterator<Item = RowLink>, input: &[bool]| {
            for link in links {
                if input[link.input as usize] {
                    out[link.output as usize] = true;
                }
            }
        };
        match &step.split {
            None => {
                for (edge, input) in step.edges.iter().zip(&inputs) {
                    mark(&mut edge.links.iter().copied(), input);
                }
            }
            Some(split) => {
                for (parts, input) in split.parts.iter().zip(&inputs) {
                    for part in parts {
                        mark(&mut part.links.iter(), input);
                    }
                }
            }
        }
        live.push(out);
    }
    // Backward: keep the links from a live row into a row that is read.
    // Every open object feeds exactly one edge, of a later step, so a step's
    // read rows are complete when the reverse walk reaches it. Each step is
    // built with its kept edges, parts and groups (sources still in the
    // template's numbering), or dropped without an edge left.
    let mut read: Vec<Vec<bool>> = steps
        .iter()
        .map(|step| vec![false; step.rows * columns])
        .collect();
    let mut kept: Vec<Option<Step>> = Vec::with_capacity(steps.len());
    kept.resize_with(steps.len(), || None);
    for s in (0..steps.len()).rev() {
        let step = &steps[s];
        let wanted = match (step.trace, traced, family.row_traces.get(s)) {
            // A dressed trace step closes the object rows of its traced
            // Born rows only.
            (Some(_), Some(traced), Some(Some(trace))) => live[s]
                .iter()
                .zip(&trace.rows)
                .map(|(&live, &row)| live && traced[row as usize])
                .collect(),
            (Some(_), ..) => live[s].clone(),
            (None, ..) => std::mem::take(&mut read[s]),
        };
        let inputs = sources(step, seeded, &live);
        let keep = |link: &RowLink, input: &[bool]| {
            input[link.input as usize] && wanted[link.output as usize]
        };
        let edge_with = |edge: &Edge, links: Vec<RowLink>| Edge {
            source: edge.source,
            factor: edge.factor,
            content: edge.content,
            source_rank: edge.source_rank,
            products: edge.products,
            links,
        };
        let mut edges = Vec::new();
        let split = match &step.split {
            None => {
                for (edge, input) in step.edges.iter().zip(&inputs) {
                    let links = exact(edge.links.iter().copied().filter(|l| keep(l, input)));
                    if links.is_empty() {
                        continue;
                    }
                    if let Source::Step(child) = edge.source {
                        for link in &links {
                            read[child][link.input as usize] = true;
                        }
                    }
                    edges.push(edge_with(edge, links));
                }
                None
            }
            Some(split) => {
                let mut parts = Vec::new();
                for ((edge, edge_parts), input) in step.edges.iter().zip(&split.parts).zip(&inputs)
                {
                    let mut kept_parts = Vec::new();
                    for part in edge_parts {
                        let mut links = Arc::clone(&part.links);
                        let interned = interner.len();
                        interner.retain(&mut links, |link| keep(link, input));
                        if interner.len() > interned {
                            lists += links.shared_bytes();
                        }
                        if links.is_empty() {
                            continue;
                        }
                        if let Source::Step(child) = edge.source {
                            for link in links.iter() {
                                read[child][link.input as usize] = true;
                            }
                        }
                        kept_parts.push(SplitPart {
                            content: part.content,
                            term: part.term,
                            current: part.current,
                            group: part.group,
                            links,
                        });
                    }
                    if !kept_parts.is_empty() {
                        kept_parts.shrink_to_fit();
                        edges.push(edge_with(edge, Vec::new()));
                        parts.push(kept_parts);
                    }
                }
                // A group's target rows are those its kept part links write;
                // a group without one goes, the parts' groups renumbered.
                let mut members: Vec<Vec<(usize, usize)>> = vec![Vec::new(); split.groups.len()];
                for (e, edge_parts) in parts.iter().enumerate() {
                    for (p, part) in edge_parts.iter().enumerate() {
                        members[part.group].push((e, p));
                    }
                }
                let mut written = vec![false; step.rows * columns];
                let mut renumbered: Vec<Option<usize>> = vec![None; split.groups.len()];
                let mut groups = Vec::new();
                for (g, (group, members)) in split.groups.iter().zip(&members).enumerate() {
                    // Output rows only: the packed output columns.
                    let mark = |written: &mut [bool], value: bool| {
                        for &(e, p) in members {
                            parts[e][p]
                                .links
                                .for_each_output(|output| written[output as usize] = value);
                        }
                    };
                    mark(&mut written, true);
                    let targets = exact(
                        group
                            .targets
                            .iter()
                            .copied()
                            .filter(|&t| written[t as usize]),
                    );
                    mark(&mut written, false);
                    if !targets.is_empty() {
                        renumbered[g] = Some(groups.len());
                        groups.push(SplitGroup {
                            vertex: group.vertex,
                            shift: group.shift,
                            instance: group.instance,
                            products: group.products,
                            targets,
                        });
                    }
                }
                for part in parts.iter_mut().flatten() {
                    part.group = renumbered[part.group].expect("a kept part's group has a target");
                }
                groups.shrink_to_fit();
                parts.shrink_to_fit();
                Some(SplitStep { groups, parts })
            }
        };
        if edges.is_empty() {
            continue;
        }
        edges.shrink_to_fit();
        kept[s] = Some(Step {
            seeded: step.seeded,
            trace: step.trace,
            rows: step.rows,
            d_alpha: step.d_alpha,
            d_out: step.d_out,
            degree: step.degree,
            rank_in: step.rank_in,
            rank_out: step.rank_out,
            edges,
            split,
            costs: step.costs,
            layout: RowLayout::Identity,
        });
    }
    drop(live);
    // Renumber the kept steps' sources and recount the modelled work and
    // the family's inputs. An edge with a link reads its child step, which
    // then has a link left too (every open object feeds one edge).
    let mut index: Vec<Option<usize>> = vec![None; steps.len()];
    let mut pruned: Vec<Step> = Vec::with_capacity(kept.iter().flatten().count());
    // A dressed-row family's row closures, by kept step (empty for seeded
    // plans).
    let mut row_traces = Vec::new();
    for (s, step) in kept.into_iter().enumerate() {
        let Some(mut step) = step else {
            continue;
        };
        if !family.row_traces.is_empty() {
            row_traces.push(family.row_traces[s].clone());
        }
        for edge in &mut step.edges {
            if let Source::Step(child) = edge.source {
                let child = index[child].expect("the child of a kept edge is kept");
                edge.source = Source::Step(child);
            }
        }
        step.costs = costs(&step, contents, vertices);
        index[s] = Some(pruned.len());
        pruned.push(step);
    }
    let mut factors = BTreeSet::new();
    let mut instances = BTreeSet::new();
    let mut currents = BTreeSet::new();
    for step in &pruned {
        match &step.split {
            None => factors.extend(step.edges.iter().map(|edge| edge.factor)),
            Some(split) => {
                instances.extend(split.groups.iter().map(|group| group.instance));
                currents.extend(split.parts.iter().flatten().map(|part| part.current));
            }
        }
    }
    let family = Family {
        sequence: family.sequence.clone(),
        rank: family.rank,
        orders: family.orders.clone(),
        leaves: family.leaves.clone(),
        steps: pruned,
        factors: factors.into_iter().collect(),
        vertices: instances.into_iter().collect(),
        currents: currents.into_iter().collect(),
        row_traces,
        support: None,
        walk: Default::default(),
        dependents: super::DependentsCache::default(),
    };
    (family, lists)
}

/// The items of `items` in a list of their own length.
fn exact<T>(items: impl Iterator<Item = T>) -> Vec<T> {
    let mut list: Vec<T> = items.collect();
    list.shrink_to_fit();
    list
}

/// The modelled work of a pruned step (as the loader counts it,
/// `fused_cost` and `split_candidate`): the fused form's of a fused step,
/// and the split form's of a step that runs split (a fused step's split
/// alternative is not recounted, nor a split step's fused one: its edges
/// keep no links, `release_split_links`).
fn costs(step: &Step, contents: &[Content], vertices: &[Vertex]) -> (StepCost, Option<StepCost>) {
    let Some(split) = &step.split else {
        return (
            fused_cost(step.seeded, step.d_alpha, &step.edges, contents),
            None,
        );
    };
    let fused = step.costs.0;
    let rank_in = if step.seeded { 0 } else { step.rank_in };
    let (cut, m_in) = step_shape(step.seeded, step.d_alpha, rank_in);
    let mut iterations = 0;
    for part in split.parts.iter().flatten() {
        let incoming = if step.seeded {
            1
        } else {
            contents[part.content].d_in
        };
        let width = vertices[split.groups[part.group].vertex].width;
        iterations += part.links.len() * cut * incoming * width;
    }
    for group in &split.groups {
        iterations += group.targets.len() * cut * vertices[group.vertex].entries.len();
    }
    let split_cost = StepCost {
        work: (iterations * m_in) as u64,
        iterations: iterations as u64,
    };
    (fused, Some(split_cost))
}

#[cfg(test)]
mod tests {
    use super::KEPT_SHARE;
    use crate::loop_v2::dress::{ChunkInputs, LaneData, Reads, V2Batch, Workspaces};
    use crate::loop_v2::plan::LiveRows;
    use crate::loop_v2::plan::{LoopProgramV4, Source};
    use crate::loop_v2::seeds::seeds;
    use crate::loop_v2::trie::{run_family, run_family_on};
    use symbolica::domains::float::Complex;
    use symbolica::domains::rational::Rational;

    /// Two scalar bubble families of a two-leg "process" whose leg 0 has two
    /// helicities (Born rows 0 and 1), each a seeded step on leg 0 and a
    /// trace step on leg 1. Family 0's leg-0 content has both helicity rows
    /// (factor 2 on row 0, the content's constant times 5 on row 1: one
    /// kernel per row); family 1's has helicity +1 only (row 1).
    const PLAN: &str = r#"{"schema":4,"legs":2,"rows":2,"helicities":[[-1,1],[0]],"columns":COLUMNS,
        "average":1,"born_components":1,"constants":3,"masses":1,"block_rows":[],
        "kernels":[{"inputs":[],"outputs":[[[0,[]]]]},{"inputs":[],"outputs":[[[1,[]]]]},
                   {"inputs":[],"outputs":[[[2,[]]]]}],
        "contents":[
            {"d_in":1,"d_out":1,"degree":0,"rows":2,"mask":1,"row_helicities":[[-1],[1]],
             "fused":[[0,0,0,0,0,0]],
             "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                       "bindings":[{"kernel":0,"inputs":[],"entries":[0]}]},
                      {"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[1,[]]],
                       "bindings":[{"kernel":2,"inputs":[],"entries":[0]}]}]},
            {"d_in":1,"d_out":1,"degree":0,"rows":1,"mask":2,"row_helicities":[[0]],
             "fused":[[0,0,0,0,0,0]],
             "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                       "bindings":[{"kernel":1,"inputs":[],"entries":[0]}]}]},
            {"d_in":1,"d_out":1,"degree":0,"rows":1,"mask":1,"row_helicities":[[1]],
             "fused":[[0,0,0,0,0,0]],
             "terms":[{"slots":[],"dimensions":[],"vertex":-1,"split":[],"rows":[[0,[]]],
                       "bindings":[{"kernel":2,"inputs":[],"entries":[0]}]}]}],
        "factors":[[0,0],[1,1],[2,0]],
        "seed_classes":[{"columns":[WEIGHTS]}],"seeds":[{"classes":[[0,"1","0"]]}],
        "families":[FAMILY0,FAMILY1],"forward":null,"merged":null,"column_rows":ROWS}"#;
    const FAMILY: &str = r#"{"sequence":[[1,0],[2,0]],"rank":0,"orders":[0],
        "leaves":[{"seed":0,"weight":"3"}],
        "steps":[{"seeded":true,"trace":-1,"out":2,"d_alpha":1,"d_out":1,"degree":0,
                  "rank_in":0,"edges":[{"leaf":0,"child":-1,"factor":FACTOR}]},
                 {"seeded":false,"trace":0,"out":0,"d_alpha":1,"d_out":1,"degree":0,
                  "rank_in":0,"edges":[{"leaf":-1,"child":0,"factor":1}]}]}"#;

    /// The plan with `column_rows` = `rows` (JSON) over `columns` columns
    /// (one seed-weight list each).
    fn plan(rows: &str, columns: usize) -> LoopProgramV4 {
        let weights = vec![r#"[[0,"1","0"]]"#; columns].join(",");
        let text = PLAN
            .replace("COLUMNS", &columns.to_string())
            .replace("WEIGHTS", &weights)
            .replace("ROWS", rows)
            .replace("FAMILY0", &FAMILY.replace("FACTOR", "0"))
            .replace("FAMILY1", &FAMILY.replace("FACTOR", "2"));
        LoopProgramV4::load(text.as_bytes()).unwrap()
    }

    /// Two points; Born row 1 of both is zero when `kept_row_only`.
    fn batch(kept_row_only: bool) -> V2Batch<Rational> {
        let momentum =
            |e: i64| -> Vec<Rational> { [e, 0, 0, e, e, 0, 0, -e].map(Rational::from).to_vec() };
        let complex = |re: i64, im: i64| Complex::new(Rational::from(re), Rational::from(im));
        let other = |re, im| {
            if kept_row_only {
                complex(0, 0)
            } else {
                complex(re, im)
            }
        };
        V2Batch {
            momenta: vec![momentum(1), momentum(2)],
            scales: vec![Rational::from(1); 2],
            masses: vec![Rational::from(0)],
            masses_imaginary: Vec::new(),
            leg_masses: Vec::new(),
            constants: vec![complex(2, 0), complex(0, 3), complex(5, 0)],
            block_rows: vec![Vec::new(); 2],
            born: vec![
                vec![complex(1, 1), other(7, -1)],
                vec![complex(3, -2), other(-2, 4)],
            ],
        }
    }

    /// Per family, the accumulators of schedule B on both points.
    fn numerators(plan: &LoopProgramV4, batch: &V2Batch<Rational>) -> Vec<Vec<Vec<Rational>>> {
        const L: usize = 2;
        let zero = Rational::from(0);
        let data = LaneData::<Rational, L>::new(plan, batch, &[0, 1], &zero).unwrap();
        let seeds = seeds(plan, &data);
        let mut inputs = ChunkInputs::new(plan);
        let all: Vec<usize> = (0..plan.families.len()).collect();
        let reads = Reads::of(plan, &all);
        inputs.prepare(plan, &data, &reads, &reads);
        all.iter()
            .map(|&f| {
                run_family::<Rational, L>(plan, f, &inputs, &seeds, &data)
                    .unwrap()
                    .numerator
                    .accumulators
            })
            .collect()
    }

    #[test]
    fn plans_keeping_every_row_are_left_as_they_are() {
        for rows in ["null", "[null]"] {
            let plan = plan(rows, 1);
            assert!(plan.read_rows.is_none());
            let links: Vec<usize> = plan.families[0]
                .steps
                .iter()
                .map(|step| step.edges[0].links.len())
                .collect();
            assert_eq!(links, [2, 1]);
            assert_eq!(plan.families[1].steps.len(), 2);
        }
    }

    /// Keeping Born row 0 drops family 0's link from row 1, the factor row
    /// it read, and family 1 (whose leg-0 content has row 1 only) entirely;
    /// the numerators equal the full plan's on Born components that vanish
    /// on row 1, and differ from them where row 1 is not zero.
    #[test]
    fn steps_keep_the_rows_their_kept_born_rows_reach() {
        let pruned = plan("[[0]]", 1);
        let full = plan("null", 1);
        let step = &pruned.families[0].steps[0];
        let links: Vec<_> = step.edges[0]
            .links
            .iter()
            .map(|l| (l.output, l.input, l.block))
            .collect();
        assert_eq!(links, [(0, 0, 0)]);
        assert_eq!(step.costs.0.iterations, 1);
        assert_eq!(full.families[0].steps[0].costs.0.iterations, 2);
        assert!(pruned.families[1].steps.is_empty());
        assert!(pruned.families[1].factors.is_empty());
        assert_eq!(pruned.families[0].factors, [0, 1]);
        let read = pruned.read_rows.as_ref().unwrap();
        assert_eq!(read.factors, [vec![true, false], vec![true], vec![false]]);
        assert_eq!(
            numerators(&pruned, &batch(false)),
            numerators(&full, &batch(true))
        );
        assert_ne!(
            numerators(&pruned, &batch(false)),
            numerators(&full, &batch(false))
        );
        // 3 (leaf) x 2 x 3i x conj(1 + i) at lane 0 of family 0.
        let value = &numerators(&pruned, &batch(false))[0][0];
        assert_eq!(
            (&value[0], &value[2]),
            (&Rational::from(18), &Rational::from(18))
        );
    }

    /// Per column: a column keeping every row keeps every link of its own,
    /// and the other column's dead row only; the children are renumbered.
    #[test]
    fn rows_are_kept_per_observable_column() {
        let pruned = plan("[null,[0]]", 2);
        let step = &pruned.families[0].steps[0];
        let links: Vec<_> = step.edges[0]
            .links
            .iter()
            .map(|l| (l.output, l.input))
            .collect();
        // Object rows `row x 2 + column`: column 1 of Born row 1 is dropped.
        assert_eq!(links, [(0, 0), (1, 1), (0, 2)]);
        // Family 1 reads Born row 1, which column 0 keeps.
        assert_eq!(pruned.families[1].steps.len(), 2);
        let trace = &pruned.families[1].steps[1];
        assert_eq!(trace.edges[0].source, Source::Step(0));
        assert_eq!(trace.edges[0].links.len(), 1);
        let read = pruned.read_rows.as_ref().unwrap();
        assert_eq!(read.factors, [vec![true, true], vec![true], vec![true]]);
    }

    /// The links of every step's first edge, per family.
    fn links_of(families: &[&crate::loop_v2::plan::Family]) -> Vec<Vec<Vec<(u32, u32, u32)>>> {
        families
            .iter()
            .map(|family| {
                family
                    .steps
                    .iter()
                    .map(|step| {
                        step.edges[0]
                            .links
                            .iter()
                            .map(|l| (l.output, l.input, l.block))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    /// A call's row liveness on a plan whose columns keep every row (an
    /// evaluation-time selection on the template) prunes the families as
    /// the loader prunes a plan whose columns keep those rows: the same
    /// links, factor rows and costs; the family without a step left is not
    /// live; its numerators equal the row-restricted plan's bitwise; a mask
    /// keeping every row prunes nothing.
    #[test]
    fn a_call_keeping_some_rows_prunes_as_the_row_restricted_plan() {
        let template = plan("null", 1);
        let restricted = plan("[[0]]", 1);
        assert!(
            template
                .live_rows(&[true, true], &[0, 1])
                .unwrap()
                .is_none()
        );
        assert!(template.live_rows(&[true], &[0, 1]).is_err());
        assert!(template.live_rows(&[true, false], &[1, 0]).is_err());
        let live = template
            .live_rows_keeping(&[true, false], &[0, 1], (1, 1))
            .unwrap()
            .unwrap();
        assert_eq!(live.listed(), [0, 1]);
        assert_eq!(live.families(), [0]);
        let pruned: Vec<_> = (0..2).map(|f| live.family(f).unwrap()).collect();
        let reference: Vec<_> = restricted.families.iter().collect();
        assert_eq!(links_of(&pruned), links_of(&reference));
        for (a, b) in pruned.iter().zip(&reference) {
            assert_eq!(a.factors, b.factors);
            let costs = |f: &crate::loop_v2::plan::Family| -> Vec<u64> {
                f.steps.iter().map(|s| s.costs.0.iterations).collect()
            };
            assert_eq!(costs(a), costs(b));
        }
        let read = restricted.read_rows.as_ref().unwrap();
        assert_eq!(live.read.factors, read.factors);
        assert_eq!(live.read.currents, read.currents);
        assert_eq!(live.links(), 2);
        // Family 0's numerators on the call's liveness (Born row 1 zero, as
        // the call's sources make it) = the restricted plan's.
        const L: usize = 2;
        let zero = Rational::from(0);
        let batch = batch(true);
        let data = LaneData::<Rational, L>::new(&template, &batch, &[0, 1], &zero).unwrap();
        let seeds = seeds(&template, &data);
        let mut inputs = ChunkInputs::new(&template).with_rows(Some(live.read.clone()));
        let reads = Reads::of_families(std::iter::once(live.family(0).unwrap()));
        inputs.prepare(&template, &data, &reads, &reads);
        let run = run_family_on::<Rational, L>(
            &template,
            0,
            live.family(0).unwrap(),
            &inputs,
            &seeds,
            &data,
            &Workspaces::new(1, &zero),
            None,
        )
        .unwrap();
        assert_eq!(
            run.numerator.accumulators,
            numerators(&restricted, &batch)[0]
        );
        assert_eq!(run.numerator.accumulators, numerators(&template, &batch)[0]);
        // Per column: column 1 keeps row 0 only and the call row 1 only, so
        // only object row 2 (row 1, column 0) is seeded.
        // (The original object numbering: the compact layout renumbers the
        // kept rows, `compact_layouts_are_bitwise_the_identity_layouts`.)
        let per_column = plan("[null,[0]]", 2);
        let live = super::with_compact_layouts(false, || {
            per_column
                .live_rows_keeping(&[false, true], &[0, 1], (1, 1))
                .unwrap()
                .unwrap()
        });
        let pairs = |links: &[crate::loop_v2::kernels::RowLink]| -> Vec<(u32, u32)> {
            links.iter().map(|l| (l.output, l.input)).collect()
        };
        let full = &per_column.families[0].steps[0].edges[0].links;
        let expected: Vec<_> = pairs(full)
            .into_iter()
            .filter(|&(_, input)| input == 2)
            .collect();
        assert_eq!(expected.len(), 1);
        assert_eq!(
            pairs(&live.family(0).unwrap().steps[0].edges[0].links),
            expected
        );
        // The copies are allocated at the lengths they keep.
        let copy = live.family(0).unwrap();
        assert_eq!(copy.steps.capacity(), copy.steps.len());
        for step in &copy.steps {
            assert_eq!(step.edges.capacity(), step.edges.len());
            for edge in &step.edges {
                assert_eq!(edge.links.capacity(), edge.links.len());
            }
        }
    }

    /// A helicity selection on a seeded plan (lit-fc-hel (G4)) runs every
    /// family's pruned copy that drops a link, even one keeping most of its
    /// links (family 0: 2 of 3), so it dresses exactly the row restriction;
    /// its numerators equal the row-restricted plan's bitwise.
    #[test]
    fn a_selection_runs_every_copy_that_drops_a_link() {
        let template = plan("null", 1);
        let restricted = plan("[[0]]", 1);
        let live = template
            .live_rows(&[true, false], &[0, 1])
            .unwrap()
            .unwrap();
        let copy = live.family(0).expect("family 0 drops a link");
        assert!(live.family(1).unwrap().steps.is_empty());
        assert_eq!(
            (live.families(), live.links(), live.pruned()),
            (&[0][..], 2, 2)
        );
        let reference: Vec<_> = restricted.families.iter().collect();
        assert_eq!(links_of(&[copy]), links_of(&reference[..1]));
        const L: usize = 2;
        let zero = Rational::from(0);
        let batch = batch(true);
        let data = LaneData::<Rational, L>::new(&template, &batch, &[0, 1], &zero).unwrap();
        let seeds = seeds(&template, &data);
        let mut inputs = ChunkInputs::new(&template).with_rows(Some(live.read.clone()));
        let reads = Reads::of_families(std::iter::once(copy));
        inputs.prepare(&template, &data, &reads, &reads);
        let run = run_family_on::<Rational, L>(
            &template,
            0,
            copy,
            &inputs,
            &seeds,
            &data,
            &Workspaces::new(1, &zero),
            None,
        )
        .unwrap();
        assert_eq!(
            run.numerator.accumulators,
            numerators(&restricted, &batch)[0]
        );
    }

    /// The share rule ([`LoopProgramV4::live_rows_keeping`] with
    /// [`KEPT_SHARE`], the seeded-plan rule before lit-fc-hel): a family
    /// whose pruned copy would keep more than the share of its row links
    /// runs whole on the masked seeds: no copy, its links and the rows they
    /// read counted; values bitwise the row-restricted plan's.
    #[test]
    fn a_family_keeping_most_of_its_links_runs_whole() {
        let template = plan("null", 1);
        let restricted = plan("[[0]]", 1);
        // Family 0 keeps both steps and 2 of its 3 links (whole); family 1
        // nothing (pruned to no step, not live).
        let live = template
            .live_rows_keeping(&[true, false], &[0, 1], KEPT_SHARE)
            .unwrap()
            .unwrap();
        assert!(live.family(0).is_none());
        assert!(live.family(1).unwrap().steps.is_empty());
        assert_eq!(
            (live.families(), live.links(), live.pruned()),
            (&[0][..], 3, 1)
        );
        assert_eq!(
            live.read.factors,
            [vec![true, true], vec![true], vec![false]]
        );
        const L: usize = 2;
        let zero = Rational::from(0);
        let batch = batch(true);
        let data = LaneData::<Rational, L>::new(&template, &batch, &[0, 1], &zero).unwrap();
        let seeds = seeds(&template, &data);
        let mut inputs = ChunkInputs::new(&template).with_rows(Some(live.read.clone()));
        let family = &template.families[0];
        let reads = Reads::of_families(std::iter::once(family));
        inputs.prepare(&template, &data, &reads, &reads);
        let run = run_family_on::<Rational, L>(
            &template,
            0,
            family,
            &inputs,
            &seeds,
            &data,
            &Workspaces::new(1, &zero),
            None,
        )
        .unwrap();
        assert_eq!(
            run.numerator.accumulators,
            numerators(&restricted, &batch)[0]
        );
    }

    /// The executor keeps its row livenesses, most recently used last, and
    /// returns a kept one again for the same rows and family mask (an
    /// alternating selection forms each once); other rows or masks form a
    /// new one, and a mask of the wrong length is refused.
    #[test]
    fn the_executor_reuses_its_row_livenesses() {
        use crate::loop_execution::v2::{Schedule, V2Executor};
        use std::sync::Arc;
        let executor = V2Executor::new(Arc::new(plan("null", 1)), 2, Some(1)).unwrap();
        let first = executor
            .live_rows(&[true, false], None, Schedule::B)
            .unwrap()
            .unwrap();
        let again = executor
            .live_rows(&[true, false], None, Schedule::B)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        // `first`, `again` and the executor's one.
        assert_eq!(Arc::strong_count(&first), 3);
        let masked = executor
            .live_rows(&[true, false], Some(&[true, false]), Schedule::B)
            .unwrap()
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &masked));
        // A miss keeps the earlier one.
        assert_eq!(Arc::strong_count(&first), 3);
        assert_eq!(masked.listed(), [0]);
        let other = executor
            .live_rows(&[false, true], None, Schedule::B)
            .unwrap()
            .unwrap();
        assert_eq!(other.families(), [0, 1]);
        for _ in 0..2 {
            for kept in [&first, &other] {
                let rows: Vec<bool> = kept.rows.clone();
                let found = executor
                    .live_rows(&rows, None, Schedule::B)
                    .unwrap()
                    .unwrap();
                assert!(Arc::ptr_eq(kept, &found));
            }
        }
        let (kept, held, formed) = executor.liveness_cache();
        assert_eq!((kept, formed), (3, 3));
        assert_eq!(
            held,
            first.held_bytes() + masked.held_bytes() + other.held_bytes()
        );
        assert!(
            executor
                .live_rows(&[true, true], None, Schedule::B)
                .unwrap()
                .is_none()
        );
        assert!(
            executor
                .live_rows(&[true, false], Some(&[true]), Schedule::B)
                .is_err()
        );
    }

    /// The liveness cache keeps the most recently used livenesses within
    /// its count and heap bounds, dropping the least recently used first,
    /// and always keeps the latest one.
    #[test]
    fn the_liveness_cache_drops_the_least_recently_used() {
        use crate::loop_execution::v2::LiveCache;
        use std::sync::Arc;
        let template = plan("null", 1);
        let live = |rows: &[bool], families: &[usize]| {
            Arc::new(template.live_rows(rows, families).unwrap().unwrap())
        };
        let a = live(&[true, false], &[0, 1]);
        let b = live(&[false, true], &[0, 1]);
        let c = live(&[true, false], &[0]);
        let is = |x: &Arc<LiveRows>| {
            let x = Arc::clone(x);
            move |l: &LiveRows| std::ptr::eq(l, &*x)
        };
        let mut cache = LiveCache::with_bounds(usize::MAX, 2);
        cache.keep(&a);
        cache.keep(&b);
        assert!(Arc::ptr_eq(&cache.find(is(&a)).unwrap(), &a));
        cache.keep(&c);
        assert_eq!((cache.len(), cache.formed()), (2, 3));
        assert!(cache.find(is(&b)).is_none());
        assert!(cache.find(is(&a)).is_some() && cache.find(is(&c)).is_some());
        assert_eq!(cache.held_bytes(), a.held_bytes() + c.held_bytes());
        let mut cache = LiveCache::with_bounds(a.held_bytes(), usize::MAX);
        cache.keep(&a);
        cache.keep(&b);
        assert_eq!(cache.len(), 1);
        assert!(cache.find(is(&b)).is_some());
        assert_eq!(cache.held_bytes(), b.held_bytes());
        let mut cache = LiveCache::with_bounds(0, usize::MAX);
        cache.keep(&a);
        assert_eq!(cache.len(), 1);
        assert!(a.held_bytes() > 0);
    }

    /// Pruning the listed families on several workers forms the serial
    /// liveness: the same copies, shared lists, read rows and bytes.
    #[test]
    fn the_parallel_prune_is_the_serial_one() {
        let template = plan("null", 1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for rows in [[true, false], [false, true]] {
            let serial = template.live_rows(&rows, &[0, 1]).unwrap().unwrap();
            let parallel =
                super::with_parallel_prune(1, || template.live_rows_on(&pool, &rows, &[0, 1]))
                    .unwrap()
                    .unwrap();
            assert_eq!(serial.listed(), parallel.listed());
            assert_eq!(serial.families(), parallel.families());
            fn copies(live: &LiveRows) -> Vec<&crate::loop_v2::plan::Family> {
                (0..2).filter_map(|f| live.family(f)).collect()
            }
            assert_eq!(links_of(&copies(&serial)), links_of(&copies(&parallel)));
            assert_eq!(serial.links(), parallel.links());
            assert_eq!(serial.read.factors, parallel.read.factors);
            assert_eq!(serial.read.currents, parallel.read.currents);
            assert_eq!(serial.held_bytes(), parallel.held_bytes());
        }
    }

    /// Only schedule B takes a row liveness: schedules M and F dress their
    /// own programs whole, so a rows mask with them forms none (a liveness
    /// passed to them is refused); the mask itself still holds.
    #[test]
    fn only_schedule_b_forms_a_row_liveness() {
        use crate::loop_execution::v2::{Schedule, V2Executor};
        use std::sync::Arc;
        let executor = V2Executor::new(Arc::new(plan("null", 1)), 2, Some(1)).unwrap();
        for schedule in [Schedule::M, Schedule::F] {
            let live = executor.live_rows(&[true, false], None, schedule).unwrap();
            assert!(live.is_none(), "{schedule:?}");
        }
        let live = executor
            .live_rows(&[true, false], None, Schedule::B)
            .unwrap();
        assert_eq!(live.unwrap().families(), [0]);
        assert!(
            executor
                .live_rows(&[true, false], Some(&[true]), Schedule::M)
                .is_err()
        );
    }

    /// The numerators of every live family of `live` on `batch` (schedule B
    /// on the liveness's copies, its chunk inputs in its layouts), and the
    /// largest open-object peak of a walk.
    fn live_numerators<T: crate::loop_v2::dress::Carrier, const L: usize>(
        plan: &LoopProgramV4,
        live: &super::LiveRows,
        batch: &V2Batch<T>,
        zero: &T,
    ) -> (Vec<Vec<Vec<T>>>, usize) {
        let points: Vec<usize> = (0..batch.points().min(L)).collect();
        let data = LaneData::<T, L>::new(plan, batch, &points, zero).unwrap();
        let seeds = seeds(plan, &data);
        let mut inputs = ChunkInputs::new(plan).with_live(Some(live));
        let family = |f: usize| live.family(f).unwrap_or(&plan.families[f]);
        let reads = Reads::of_families(live.families().iter().map(|&f| family(f)));
        inputs.prepare(plan, &data, &reads, &reads);
        let workspaces = Workspaces::new(1, zero);
        let mut peak = 0;
        let out = live
            .families()
            .iter()
            .map(|&f| {
                let run = run_family_on::<T, L>(
                    plan,
                    f,
                    family(f),
                    &inputs,
                    &seeds,
                    &data,
                    &workspaces,
                    None,
                )
                .unwrap();
                peak = peak.max(run.peak_reals);
                run.numerator.accumulators
            })
            .collect();
        (out, peak)
    }

    /// The compact execution layouts of a selection on
    /// two observable columns with non-contiguous kept object rows: the
    /// copies store only the rows their links write (not whole Born rows:
    /// `object_rows` is no multiple of the columns), the factor slabs only
    /// the rows the copies read, the loaded plan and the original read rows
    /// are untouched, and the numerators are bitwise those of the identity
    /// layouts (exact and binary64 carriers).
    #[test]
    fn compact_layouts_are_bitwise_the_identity_layouts() {
        use crate::loop_v2::plan::RowLayout;
        let template = plan("[null,[0]]", 2);
        let digest = crate::loop_v2::plan::binary::program_digest(&template);
        let rows = [false, true];
        let compact = super::with_compact_layouts(true, || {
            template.live_rows(&rows, &[0, 1]).unwrap().unwrap()
        });
        let identity = super::with_compact_layouts(false, || {
            template.live_rows(&rows, &[0, 1]).unwrap().unwrap()
        });
        assert_eq!(compact.read.factors, identity.read.factors);
        assert_eq!(compact.families(), identity.families());
        // The copies' steps store only the rows their links write: fewer
        // than `rows x columns`, and their links are the identity layout's
        // through `local_to_original` (outputs, and inputs of child steps).
        let expand = |layout: &RowLayout, row: u32| match layout {
            RowLayout::Identity => row,
            RowLayout::Compact { local_to_original } => local_to_original[row as usize],
        };
        let mut compacted = 0;
        for &f in compact.families() {
            let whole = &template.families[f];
            let (a, b) = (
                compact.family(f).unwrap_or(whole),
                identity.family(f).unwrap_or(whole),
            );
            assert_eq!(a.steps.len(), b.steps.len());
            for (step, reference) in a.steps.iter().zip(&b.steps) {
                assert_eq!(reference.layout, RowLayout::Identity);
                if let RowLayout::Compact { local_to_original } = &step.layout {
                    compacted += 1;
                    assert!(local_to_original.len() < step.rows * template.columns);
                    assert!(local_to_original.windows(2).all(|w| w[0] < w[1]));
                    assert_eq!(step.object_rows(template.columns), local_to_original.len());
                }
                for (edge, other) in step.edges.iter().zip(&reference.edges) {
                    let child = match edge.source {
                        Source::Step(child) => Some(&a.steps[child].layout),
                        Source::Leaf(_) => None,
                    };
                    let links: Vec<_> = edge
                        .links
                        .iter()
                        .map(|l| {
                            let input = child.map_or(l.input, |c| expand(c, l.input));
                            (expand(&step.layout, l.output), input)
                        })
                        .collect();
                    let expected: Vec<_> =
                        other.links.iter().map(|l| (l.output, l.input)).collect();
                    assert_eq!(links, expected);
                }
            }
        }
        assert!(compacted > 0);
        assert!(compact.compact_object_rows() > 0);
        // Factor 0 (content rows 0 and 1) is read on one row only: one
        // stored row, the copy's links address it as row 0.
        assert_eq!(compact.compact.factors[0], Some(1));
        let first = &compact.family(0).unwrap().steps[0].edges[0];
        assert!(first.links.iter().all(|l| l.block == 0));
        let original = &identity.family(0).unwrap().steps[0].edges[0];
        assert!(
            original
                .links
                .iter()
                .all(|l| compact.read.factors[0][l.block as usize])
        );
        assert!(identity.compact.is_empty());
        let zero = Rational::from(0);
        let (exact, _) = live_numerators::<Rational, 2>(&template, &compact, &batch(false), &zero);
        let (expected, _) =
            live_numerators::<Rational, 2>(&template, &identity, &batch(false), &zero);
        assert_eq!(exact, expected);
        let float = |b: &V2Batch<Rational>| V2Batch::<f64> {
            momenta: b.momenta.clone(),
            scales: b.scales.clone(),
            masses: b.masses.clone(),
            masses_imaginary: Vec::new(),
            leg_masses: Vec::new(),
            constants: b
                .constants
                .iter()
                .map(|c| Complex::new(c.re.to_f64(), c.im.to_f64() + 0.25))
                .collect(),
            block_rows: b
                .block_rows
                .clone()
                .into_iter()
                .map(|_| Vec::new())
                .collect(),
            born: b
                .born
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|c| Complex::new(c.re.to_f64() / 3.0, c.im.to_f64()))
                        .collect()
                })
                .collect(),
        };
        let bits = |values: Vec<Vec<Vec<f64>>>| -> Vec<Vec<Vec<u64>>> {
            values
                .into_iter()
                .map(|f| {
                    f.into_iter()
                        .map(|a| a.into_iter().map(f64::to_bits).collect())
                        .collect()
                })
                .collect()
        };
        let floats = float(&batch(false));
        let (on, peak_on) = live_numerators::<f64, 2>(&template, &compact, &floats, &0.0);
        let (off, peak_off) = live_numerators::<f64, 2>(&template, &identity, &floats, &0.0);
        assert_eq!(bits(on), bits(off));
        assert!(peak_on <= peak_off, "{peak_on} <= {peak_off}");
        // The loaded plan is immutable.
        assert_eq!(
            crate::loop_v2::plan::binary::program_digest(&template),
            digest
        );
        assert!(
            template
                .families
                .iter()
                .flat_map(|f| &f.steps)
                .all(|s| s.layout == RowLayout::Identity)
        );
    }

    /// A factor that a whole family (no copy: every link reached) also
    /// reads keeps its full layout, and its copy's links keep the original
    /// rows; a liveness keeping every row of an input keeps it whole.
    #[test]
    fn inputs_a_whole_family_reads_keep_the_full_layout() {
        let template = plan("null", 1);
        // Family 1 reads factor 2 (content 2, one row) and runs whole
        // under the share rule; family 0's copy reads factor 1 (one row).
        let live = template
            .live_rows_keeping(&[true, false], &[0, 1], (1, 1))
            .unwrap()
            .unwrap();
        // Factor 1 has one content row: read whole, full layout.
        assert_eq!(live.compact.factors[1], None);
        assert_eq!(live.compact.factors[0], Some(1));
        let shared = template
            .live_rows_keeping(&[true, false], &[0, 1], KEPT_SHARE)
            .unwrap()
            .unwrap();
        // Family 0 runs whole: its factor 0 keeps the full layout.
        assert!(shared.family(0).is_none());
        assert_eq!(shared.compact.factors[0], None);
        let zero = Rational::from(0);
        let (a, _) = live_numerators::<Rational, 2>(&template, &live, &batch(true), &zero);
        let (b, _) = live_numerators::<Rational, 2>(&template, &shared, &batch(true), &zero);
        assert_eq!(a, b);
    }

    /// A worker scratch reused across walks (alternating
    /// families), after a walk that failed and after one that never ended
    /// (a panic: the scratch left dirty, its row map poisoned and a step
    /// output held) gives bitwise the numerators of a fresh workspace.
    #[test]
    fn reused_worker_scratch_is_bitwise_a_fresh_one() {
        const L: usize = 2;
        let zero = Rational::from(0);
        let plan = plan("[null,[0]]", 2);
        let batch = batch(false);
        let data = LaneData::<Rational, L>::new(&plan, &batch, &[0, 1], &zero).unwrap();
        let seeds = seeds(&plan, &data);
        let mut inputs = ChunkInputs::new(&plan);
        let reads = Reads::of(&plan, &[0, 1]);
        inputs.prepare(&plan, &data, &reads, &reads);
        let run = |f: usize, workspaces: &Workspaces<Rational>| {
            run_family_on::<Rational, L>(
                &plan,
                f,
                &plan.families[f],
                &inputs,
                &seeds,
                &data,
                workspaces,
                None,
            )
            .unwrap()
            .numerator
            .accumulators
        };
        let fresh = |f: usize| run(f, &Workspaces::new(1, &zero));
        let shared = Workspaces::new(1, &zero);
        for f in [0, 1, 0, 1, 1, 0] {
            assert_eq!(run(f, &shared), fresh(f));
        }
        // A failed walk: family 0's trace step reading its child twice.
        let mut broken = plan.families[0].clone();
        let edge = broken.steps[1].edges[0].clone();
        broken.steps[1].edges.push(edge);
        broken.walk = Default::default();
        let failed =
            run_family_on::<Rational, L>(&plan, 0, &broken, &inputs, &seeds, &data, &shared, None);
        assert!(failed.is_err());
        assert!(!shared.objects().is_dirty());
        for f in [1, 0] {
            assert_eq!(run(f, &shared), fresh(f));
        }
        // A walk that never ended.
        {
            let mut guard = shared.objects();
            guard.begin_walk(3);
            guard.row_to_slot.clear();
            guard.row_to_slot.resize(64, 0);
            let held = guard.objects.take(5);
            guard.outputs[1] = Some(held);
            guard.starts.push(9);
        }
        assert!(shared.objects().is_dirty());
        for f in [0, 1] {
            assert_eq!(run(f, &shared), fresh(f));
        }
        assert!(!shared.objects().is_dirty());
        assert!(shared.walks() >= 11);
    }

    /// A failed walk gives every buffer it took back to the
    /// worker's pool (none is counted live after it, and the pool holds
    /// them for reuse), so the next walk's peak is a fresh workspace's; a
    /// walk that never ended (a panic dropping a buffer it took) is no
    /// longer counted live once the next walk resets the scratch.
    #[test]
    fn a_failed_walk_gives_every_buffer_back() {
        const L: usize = 2;
        let zero = Rational::from(0);
        let plan = plan("[null,[0]]", 2);
        let batch = batch(false);
        let data = LaneData::<Rational, L>::new(&plan, &batch, &[0, 1], &zero).unwrap();
        let seeds = seeds(&plan, &data);
        let mut inputs = ChunkInputs::new(&plan);
        let reads = Reads::of(&plan, &[0, 1]);
        inputs.prepare(&plan, &data, &reads, &reads);
        let run = |family: &crate::loop_v2::plan::Family, workspaces: &Workspaces<Rational>| {
            run_family_on::<Rational, L>(&plan, 0, family, &inputs, &seeds, &data, workspaces, None)
        };
        let live = |workspaces: &Workspaces<Rational>| workspaces.objects().objects.live();
        let fresh = run(&plan.families[0], &Workspaces::new(1, &zero)).unwrap();
        // Every step of family 0 failing in turn: a step reading its child
        // twice (the second read fails after the step took its output and
        // its first source).
        for s in 1..plan.families[0].steps.len() {
            let mut broken = plan.families[0].clone();
            let edge = broken.steps[s].edges[0].clone();
            broken.steps[s].edges.push(edge);
            broken.walk = Default::default();
            let shared = Workspaces::new(1, &zero);
            assert!(run(&broken, &shared).is_err(), "step {s}");
            assert!(!shared.objects().is_dirty());
            assert_eq!(live(&shared), 0, "step {s}");
            assert!(shared.objects().objects.held() > 0, "step {s}");
            let again = run(&plan.families[0], &shared).unwrap();
            assert_eq!(again.peak_reals, fresh.peak_reals, "step {s}");
            assert_eq!(again.numerator.accumulators, fresh.numerator.accumulators);
            assert_eq!(live(&shared), 0);
        }
        // A walk that never ended, a buffer it took dropped by the unwind.
        let shared = Workspaces::new(1, &zero);
        {
            let mut guard = shared.objects();
            guard.begin_walk(3);
            drop(guard.objects.take(7));
            let held = guard.objects.take(5);
            guard.outputs[1] = Some(held);
        }
        assert_eq!(live(&shared), 12);
        let again = run(&plan.families[0], &shared).unwrap();
        assert_eq!(again.peak_reals, fresh.peak_reals);
        assert_eq!(live(&shared), 0);
    }

    /// An executor's numerators (schedule B, cost-ordered
    /// dispatch) are bitwise the same on one and on several workers, and
    /// alternating calls on one executor repeat them.
    #[test]
    fn numerators_are_the_same_on_any_number_of_workers() {
        use crate::loop_execution::v2::{Schedule, V2Executor};
        use std::sync::Arc;
        let plan = Arc::new(plan("[null,[0]]", 2));
        let batch = batch(false);
        let zero = Rational::from(0);
        let one = V2Executor::new(plan.clone(), 2, Some(1)).unwrap();
        let four = V2Executor::new(plan, 2, Some(4)).unwrap();
        let reference = one.numerators(&batch, &zero, Schedule::B).unwrap();
        for _ in 0..3 {
            assert_eq!(
                four.numerators(&batch, &zero, Schedule::B).unwrap(),
                reference
            );
            assert_eq!(
                one.numerators(&batch, &zero, Schedule::B).unwrap(),
                reference
            );
        }
    }
}
