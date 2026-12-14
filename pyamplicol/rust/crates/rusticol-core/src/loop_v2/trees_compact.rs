// SPDX-License-Identifier: 0BSD

//! Load-time compaction of the interaction programs' states.
//!
//! A generated interaction program (the trees' or the counterterm
//! program's) numbers its state components densely before its generator
//! prunes the currents no closure reads: the pruned currents leave holes,
//! components that no source fills, no momentum slot or model parameter
//! occupies, no interaction or output reads or writes and no closure term
//! or block row reads. A fill still allocates and zeroes them per point
//! (a seven-gluon counterterm program: four fifths of its state).
//!
//! [`SlotMap`] relabels the components a program references, keeping every
//! referenced range contiguous: every range read or written (a source's
//! value slot, a momentum slot, the model block, an interaction's left and
//! right currents and momenta, an output's current and propagator
//! momentum, a block row and its further terms, a closure block's slot as
//! far as any closure term reads it, an observable column's spin-source
//! slot) is an interval; overlapping (and touching) intervals merge into
//! segments, and the segments are packed from zero in their order, each
//! moved as a whole. The relabelling is monotone and maps each range onto
//! a range of the same length, so every program reads and writes the same
//! values in the same order: the compacted program runs bitwise the
//! original's arithmetic on a smaller state. Any reference the map cannot
//! carry (a range outside the state or across two segments, which the
//! construction excludes) leaves the program as loaded.

use super::{Interactions, TermInput, TreeProgram};

/// A monotone relabelling of a state's referenced components (module docs):
/// sorted, disjoint segments `(old start, length, new start)` packed from
/// zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SlotMap {
    segments: Vec<(usize, usize, usize)>,
    old_size: usize,
    new_size: usize,
}

impl SlotMap {
    /// The map packing the components `intervals` (half-open `[lo, hi)`)
    /// cover in a state of `size` components. None: an interval outside the
    /// state.
    pub(super) fn packing(
        size: usize,
        intervals: impl IntoIterator<Item = (usize, usize)>,
    ) -> Option<Self> {
        let mut intervals: Vec<(usize, usize)> =
            intervals.into_iter().filter(|&(lo, hi)| lo < hi).collect();
        if intervals.iter().any(|&(_, hi)| hi > size) {
            return None;
        }
        intervals.sort_unstable();
        let mut segments: Vec<(usize, usize, usize)> = Vec::new();
        let mut next = 0;
        let mut current: Option<(usize, usize)> = None;
        for (lo, hi) in intervals {
            match &mut current {
                Some((_, end)) if lo <= *end => *end = (*end).max(hi),
                _ => {
                    if let Some((start, end)) = current.replace((lo, hi)) {
                        segments.push((start, end - start, next));
                        next += end - start;
                    }
                }
            }
        }
        if let Some((start, end)) = current {
            segments.push((start, end - start, next));
            next += end - start;
        }
        Some(Self {
            segments,
            old_size: size,
            new_size: next,
        })
    }

    /// The identity on a state of `size` components.
    pub(super) fn identity(size: usize) -> Self {
        Self {
            segments: if size == 0 {
                Vec::new()
            } else {
                vec![(0, size, 0)]
            },
            old_size: size,
            new_size: size,
        }
    }

    pub(super) fn new_size(&self) -> usize {
        self.new_size
    }

    /// Whether the map moves nothing.
    pub(super) fn is_identity(&self) -> bool {
        self.old_size == self.new_size && self.segments.iter().all(|&(old, _, new)| old == new)
    }

    /// The new start of the range `[start, start + length)`: the range lies
    /// in one segment. An empty range maps to the new position of the first
    /// segment at or after `start` (the state's end after the last one).
    pub(super) fn range(&self, start: usize, length: usize) -> Option<usize> {
        let end = start.checked_add(length)?;
        if end > self.old_size {
            return None;
        }
        // The last segment starting at or before `start`.
        let k = self.segments.partition_point(|&(old, _, _)| old <= start);
        if length == 0 {
            // Inside a segment: its relative position; in a hole: the next
            // segment's start.
            if k > 0 {
                let (old, len, new) = self.segments[k - 1];
                if start < old + len {
                    return Some(new + (start - old));
                }
            }
            return Some(
                self.segments
                    .get(k)
                    .map_or(self.new_size, |&(_, _, new)| new),
            );
        }
        let (old, len, new) = *self.segments.get(k.checked_sub(1)?)?;
        (end <= old + len).then_some(new + (start - old))
    }

    /// `self` then `then` (`then` relabels the state `self` packs): the
    /// components both keep. None: `then` is a map of another state.
    pub(super) fn then(&self, then: &SlotMap) -> Option<Self> {
        if then.old_size != self.new_size {
            return None;
        }
        let mut segments = Vec::new();
        for &(old, len, mid) in &self.segments {
            // `then`'s segments meeting [mid, mid + len).
            let first = then
                .segments
                .partition_point(|&(start, length, _)| start + length <= mid);
            for &(start, length, new) in &then.segments[first..] {
                if start >= mid + len {
                    break;
                }
                let lo = start.max(mid);
                let hi = (start + length).min(mid + len);
                segments.push((old + (lo - mid), hi - lo, new + (lo - start)));
            }
        }
        Some(Self {
            segments,
            old_size: self.old_size,
            new_size: then.new_size,
        })
    }
}

/// The intervals one interaction program references itself: its interactions'
/// inputs and outputs, momentum slots, model block and sources.
fn program_intervals(
    interactions: &Interactions,
    model_offset: usize,
    model_block: usize,
    momentum_slots: &[(usize, u64)],
    sources: &[(usize, usize)],
    out: &mut Vec<(usize, usize)>,
) {
    out.extend(sources.iter().copied());
    out.extend(momentum_slots.iter().map(|&(start, _)| (start, start + 4)));
    out.push((model_offset, model_offset + model_block));
    for step in &interactions.steps {
        for (_kernel, edges) in &step.groups {
            for edge in edges {
                let (left, right) = (edge.left as usize, edge.right as usize);
                out.push((left, left + edge.left_dimension as usize));
                out.push((right, right + edge.right_dimension as usize));
                out.push((edge.left_momentum as usize, edge.left_momentum as usize + 4));
                out.push((
                    edge.right_momentum as usize,
                    edge.right_momentum as usize + 4,
                ));
            }
        }
        for &(_accumulator, propagator, momentum, start, dimension, _pole) in &step.outputs {
            out.push((start, start + dimension));
            if propagator.is_some() {
                out.push((momentum, momentum + 4));
            }
        }
    }
}

/// Relabel one interaction program's own references by `map` (all checked
/// first: None leaves it as it was).
fn relabel_interactions(interactions: &mut Interactions, map: &SlotMap) -> Option<()> {
    let narrow = |value: usize| u32::try_from(value).ok();
    // Check every reference before changing any.
    for step in &interactions.steps {
        for (_kernel, edges) in &step.groups {
            for edge in edges {
                map.range(edge.left as usize, edge.left_dimension as usize)?;
                map.range(edge.right as usize, edge.right_dimension as usize)?;
                map.range(edge.left_momentum as usize, 4)?;
                map.range(edge.right_momentum as usize, 4)?;
            }
        }
        for &(_accumulator, propagator, momentum, start, dimension, _pole) in &step.outputs {
            map.range(start, dimension)?;
            if propagator.is_some() {
                map.range(momentum, 4)?;
            }
        }
    }
    for step in &mut interactions.steps {
        for (_kernel, edges) in &mut step.groups {
            for edge in edges {
                edge.left = narrow(map.range(edge.left as usize, edge.left_dimension as usize)?)?;
                edge.right =
                    narrow(map.range(edge.right as usize, edge.right_dimension as usize)?)?;
                edge.left_momentum = narrow(map.range(edge.left_momentum as usize, 4)?)?;
                edge.right_momentum = narrow(map.range(edge.right_momentum as usize, 4)?)?;
            }
        }
        for output in &mut step.outputs {
            let (_accumulator, propagator, momentum, start, dimension, _pole) = *output;
            output.3 = map.range(start, dimension)?;
            if propagator.is_some() {
                output.2 = map.range(momentum, 4)?;
            }
        }
        // Lazily formed per-step metadata (offsets of the step's own
        // accumulator row only, but formed afresh after any change).
        step.index = std::sync::OnceLock::new();
        step.own_reads = std::sync::OnceLock::new();
        step.calls = std::sync::OnceLock::new();
    }
    Some(())
}

impl TreeProgram {
    /// The extent each closure block's slot is read to: per block the
    /// largest component any Born or counterterm closure term reads through
    /// it, plus one (at least one: a block no term reads keeps its slot's
    /// first component, conservatively).
    fn closure_block_extents(&self) -> Vec<usize> {
        let mut extents = vec![1usize; self.blocks.len()];
        let terms = self
            .terms
            .iter()
            .chain(self.counterterms.iter().flat_map(|ct| &ct.terms));
        for term in terms {
            for input in &self.layouts[term.layout] {
                if let TermInput::Current { slot, component } = *input
                    && let Some(&block) = term.blocks.get(slot)
                    && let Some(extent) = extents.get_mut(block)
                {
                    *extent = (*extent).max(component + 1);
                }
            }
        }
        extents
    }

    /// Compact both interaction programs' states (module docs), relabelling
    /// every reference into them. A program whose references cannot all be
    /// carried is left as it was (and so is everything referencing it).
    pub(super) fn compact_states(&mut self) {
        let tree_size = self.state_size;
        let extents = self.closure_block_extents();
        // Closure reads, split by state.
        let mut tree_reads: Vec<(usize, usize)> = Vec::new();
        let mut ct_reads: Vec<(usize, usize)> = Vec::new();
        for (block, &extent) in self.blocks.iter().zip(&extents) {
            for &start in block.iter().flatten() {
                if start < tree_size {
                    if start.saturating_add(extent) > tree_size {
                        // A closure read that crosses from tree state into
                        // counterterm state cannot safely compact either state
                        // independently; preserve both states uncompacted.
                        return;
                    }
                    tree_reads.push((start, start + extent));
                } else {
                    ct_reads.push((start - tree_size, start - tree_size + extent));
                }
            }
        }
        // The trees' state.
        let mut intervals = tree_reads;
        program_intervals(
            &self.interactions,
            self.model_offset,
            self.model_count,
            &self.momentum_slots,
            &self.sources.value_slots(),
            &mut intervals,
        );
        intervals.extend(
            self.block_rows
                .iter()
                .map(|&(start, dimension, _)| (start, start + dimension)),
        );
        for &(row, start, _) in &self.block_row_terms {
            intervals.push((start, start + self.block_rows[row].1));
        }
        if let Some(columns) = &self.columns {
            for slots in columns.trees.values() {
                intervals.extend(slots.iter().map(|&(start, _)| (start, start + 4)));
            }
        }
        let tree_map = SlotMap::packing(tree_size, intervals)
            .filter(|map| self.relabel_trees(map).is_some())
            .unwrap_or_else(|| SlotMap::identity(tree_size));
        // The counterterm program's state.
        let ct_map = match &self.counterterm_trees {
            Some(ct) => {
                let size = ct.layout.size;
                let mut intervals = ct_reads;
                program_intervals(
                    &ct.interactions,
                    ct.layout.model_offset,
                    ct.layout.model_block,
                    &ct.momentum_slots,
                    &ct.sources.value_slots(),
                    &mut intervals,
                );
                if let Some(columns) = &self.columns {
                    for slots in columns.counterterms.values() {
                        intervals.extend(slots.iter().map(|&(start, _)| (start, start + 4)));
                    }
                }
                Some(
                    SlotMap::packing(size, intervals)
                        .filter(|map| self.relabel_counterterms(map, tree_size).is_some())
                        .unwrap_or_else(|| SlotMap::identity(size)),
                )
            }
            None => None,
        };
        // Closure blocks index the trees' state, then the counterterm
        // program's: only compacted states need `range()` relabelling (when a
        // state falls back to identity, e.g. an inactive block whose
        // conservative extent exceeds the state size, its indices stay as-is
        // relative to its state base).
        let new_tree_size = tree_map.new_size();
        for (block, &extent) in self.blocks.iter_mut().zip(&extents) {
            for start in block.iter_mut().flatten() {
                *start = if *start < tree_size {
                    if tree_map.is_identity() {
                        *start
                    } else {
                        tree_map
                            .range(*start, extent)
                            .expect("a checked tree block")
                    }
                } else {
                    let offset = *start - tree_size;
                    match ct_map.as_ref() {
                        Some(map) if !map.is_identity() => {
                            new_tree_size
                                + map
                                    .range(offset, extent)
                                    .expect("a checked counterterm block")
                        }
                        _ => new_tree_size + offset,
                    }
                };
            }
        }
        // The closure plans read the block starts: formed afresh.
        self.closure_plan = std::sync::OnceLock::new();
        if let Some(ct) = &mut self.counterterms {
            ct.closure_plan = std::sync::OnceLock::new();
        }
        // Compose with an earlier compaction (observable columns' spin-source
        // slots arrive in the stored program's numbering).
        let compose = |earlier: Option<&SlotMap>, map: SlotMap| match earlier {
            Some(earlier) => earlier.then(&map).expect("composable slot maps"),
            None => map,
        };
        let trees = compose(self.slot_maps.as_ref().map(|maps| &maps.0), tree_map);
        let counterterms = match ct_map {
            Some(map) => Some(compose(
                self.slot_maps.as_ref().and_then(|maps| maps.1.as_ref()),
                map,
            )),
            None => None,
        };
        self.slot_maps = Some((trees, counterterms));
    }

    /// Relabel everything in the trees' state by `map`, when every reference
    /// carries (checked first; None changes nothing).
    fn relabel_trees(&mut self, map: &SlotMap) -> Option<()> {
        if map.is_identity() {
            return Some(());
        }
        let tree_size = self.state_size;
        let extents = self.closure_block_extents();
        // Check the references outside the interactions.
        map.range(self.model_offset, self.model_count)?;
        for &(start, _) in &self.momentum_slots {
            map.range(start, 4)?;
        }
        for (start, stop) in self.sources.value_slots() {
            map.range(start, stop.checked_sub(start)?)?;
        }
        for &(start, dimension, _) in &self.block_rows {
            map.range(start, dimension)?;
        }
        for &(row, start, _) in &self.block_row_terms {
            map.range(start, self.block_rows.get(row)?.1)?;
        }
        for (block, &extent) in self.blocks.iter().zip(&extents) {
            for &start in block.iter().flatten() {
                if start < tree_size {
                    map.range(start, extent)?;
                }
            }
        }
        if let Some(columns) = &self.columns {
            for slots in columns.trees.values() {
                for &(start, _) in slots {
                    map.range(start, 4)?;
                }
            }
        }
        relabel_interactions(&mut self.interactions, map)?;
        self.sources
            .relabel_value_slots(|start, stop| map.range(start, stop - start))
            .expect("checked source slots");
        self.model_offset = map.range(self.model_offset, self.model_count)?;
        for slot in &mut self.momentum_slots {
            slot.0 = map.range(slot.0, 4)?;
        }
        for row in &mut self.block_rows {
            row.0 = map.range(row.0, row.1)?;
        }
        for k in 0..self.block_row_terms.len() {
            let (row, start, _) = self.block_row_terms[k];
            self.block_row_terms[k].1 = map.range(start, self.block_rows[row].1)?;
        }
        if let Some(columns) = &mut self.columns {
            for slots in columns.trees.values_mut() {
                for slot in slots {
                    slot.0 = map.range(slot.0, 4)?;
                }
            }
        }
        self.state_size = map.new_size();
        Some(())
    }

    /// Relabel everything in the counterterm program's state by `map`, when
    /// every reference carries (checked first; None changes nothing).
    /// `tree_size`: the trees' state size the closure blocks still index.
    fn relabel_counterterms(&mut self, map: &SlotMap, tree_size: usize) -> Option<()> {
        if map.is_identity() {
            return Some(());
        }
        let extents = self.closure_block_extents();
        for (block, &extent) in self.blocks.iter().zip(&extents) {
            for &start in block.iter().flatten() {
                if start >= tree_size {
                    map.range(start - tree_size, extent)?;
                }
            }
        }
        if let Some(columns) = &self.columns {
            for slots in columns.counterterms.values() {
                for &(start, _) in slots {
                    map.range(start, 4)?;
                }
            }
        }
        let ct = self.counterterm_trees.as_mut()?;
        map.range(ct.layout.model_offset, ct.layout.model_block)?;
        for &(start, _) in &ct.momentum_slots {
            map.range(start, 4)?;
        }
        for (start, stop) in ct.sources.value_slots() {
            map.range(start, stop.checked_sub(start)?)?;
        }
        relabel_interactions(&mut ct.interactions, map)?;
        ct.sources
            .relabel_value_slots(|start, stop| map.range(start, stop - start))
            .expect("checked source slots");
        ct.layout.model_offset = map.range(ct.layout.model_offset, ct.layout.model_block)?;
        for slot in &mut ct.momentum_slots {
            slot.0 = map.range(slot.0, 4)?;
        }
        ct.layout.size = map.new_size();
        if let Some(columns) = &mut self.columns {
            for slots in columns.counterterms.values_mut() {
                for slot in slots {
                    slot.0 = map.range(slot.0, 4)?;
                }
            }
        }
        Some(())
    }

    /// A spin-source slot start of the stored program's numbering in the
    /// trees' (`counterterms` false) or the counterterm program's current
    /// state (`TreeProgram::set_columns`).
    pub(super) fn relabelled_source_slot(&self, start: usize, counterterms: bool) -> Option<usize> {
        match &self.slot_maps {
            None => Some(start),
            Some((trees, ct)) => {
                let map = if counterterms { ct.as_ref()? } else { trees };
                map.range(start, 4)
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::{TreeInputs, TreeProgram};
    use super::SlotMap;
    use crate::loop_v2::plan::LoopProgramV4;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use symbolica::domains::rational::Rational;

    /// A stored process of a loop artifact: its plan, native inputs and
    /// validation momenta (all incoming: final legs negated by the caller).
    pub(crate) struct Stored {
        pub(crate) plan: Arc<LoopProgramV4>,
        pub(crate) native: crate::loop_artifact::LoopV2NativeInputs,
        /// Physical momenta per point (`4 * legs` values).
        pub(crate) momenta: Vec<Vec<Rational>>,
    }

    pub(crate) fn stored(root: &Path) -> Stored {
        let verified = crate::VerifiedArtifact::open(root).expect("artifact");
        let loaded =
            crate::loop_artifact::load_loop_v2_artifact(&verified, None).expect("loop artifact");
        let native = crate::loop_artifact::read_loop_v2_native_inputs(&verified, &loaded)
            .expect("native inputs")
            .expect("a native process");
        let process = root
            .join(&loaded.execution_path)
            .parent()
            .expect("the process directory")
            .to_path_buf();
        let text = std::fs::read(process.join("validation-momenta.json")).expect("momenta");
        let record: serde_json::Value = serde_json::from_slice(&text).expect("momenta JSON");
        let momenta = record["points"]
            .as_array()
            .expect("points")
            .iter()
            .map(|point| {
                point
                    .as_array()
                    .expect("legs")
                    .iter()
                    .flat_map(|leg| {
                        leg["momentum"]
                            .as_array()
                            .expect("a momentum")
                            .iter()
                            .map(|x| {
                                crate::loop_v2::dress::parse_rational(x.as_str().expect("text"))
                                    .expect("a rational")
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect()
            })
            .collect();
        Stored {
            plan: loaded.program.clone(),
            native,
            momenta,
        }
    }

    impl Stored {
        pub(crate) fn trees(&self, compact: bool) -> TreeProgram {
            let load = || {
                TreeProgram::load(
                    &self.native.trees_json,
                    &self.native.evaluators,
                    Some(&self.native.planes),
                    &self.plan,
                )
                .expect("tree program")
            };
            if compact {
                load()
            } else {
                super::super::without_compaction(load)
            }
        }

        /// The plan's all-incoming momenta of the validation points.
        pub(crate) fn incoming(&self, trees: &TreeProgram) -> Vec<Vec<Rational>> {
            self.momenta
                .iter()
                .map(|point| {
                    point
                        .chunks(4)
                        .zip(&trees.initial)
                        .flat_map(|(p, &initial)| {
                            p.iter()
                                .map(move |x| if initial { x.clone() } else { -x.clone() })
                        })
                        .collect()
                })
                .collect()
        }
    }

    /// The repository's self-test virtual artifacts.
    pub(crate) fn selftest(kind: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../src/pyamplicol/assets/selftest_virtual")
            .join(kind)
            .join("artifact")
    }

    /// Every value of a fill's outputs, as bits.
    pub(crate) fn fill_bits(inputs: &TreeInputs<f64>) -> Vec<u64> {
        let mut out = Vec::new();
        let complex =
            |out: &mut Vec<u64>, rows: &[Vec<symbolica::domains::float::Complex<f64>>]| {
                for row in rows {
                    out.push(row.len() as u64);
                    for z in row {
                        out.push(z.re.to_bits());
                        out.push(z.im.to_bits());
                    }
                }
            };
        let real = |out: &mut Vec<u64>, rows: &Option<Vec<Vec<f64>>>| {
            for row in rows.iter().flatten() {
                out.push(row.len() as u64);
                out.extend(row.iter().map(|x| x.to_bits()));
            }
        };
        complex(&mut out, &inputs.block_rows);
        complex(&mut out, &inputs.born);
        complex(&mut out, &inputs.amplitudes);
        if let Some(kets) = &inputs.kets {
            complex(&mut out, kets);
        }
        real(&mut out, &inputs.born_squared);
        real(&mut out, &inputs.counterterms);
        out
    }

    /// One fill of the validation points (repeated `copies` times) at the
    /// default parameters and the given scale.
    pub(crate) fn fill(
        stored: &Stored,
        trees: &TreeProgram,
        copies: usize,
        poles: bool,
    ) -> TreeInputs<f64> {
        let mut runtime = trees.runtime::<f64>(&0.0).expect("runtime");
        let mut momenta = Vec::new();
        for _ in 0..copies {
            momenta.extend(stored.incoming(trees));
        }
        let scales = vec![Rational::from(8315); momenta.len()];
        let values = trees.parameter_defaults().to_vec();
        let bound = trees
            .bind(&mut runtime, &values, &scales, &0.0)
            .expect("binding");
        trees
            .inputs(
                &mut runtime,
                &stored.plan,
                &bound.trees,
                &momenta,
                &bound.constants,
                poles,
                &0.0,
            )
            .expect("fill")
    }

    #[test]
    fn compacted_states_fill_bitwise_the_stored_numbering() {
        for kind in ["li", "ew"] {
            let stored = stored(&selftest(kind));
            let whole = stored.trees(false);
            let compact = stored.trees(true);
            let (before, after) = (whole.state_sizes(), compact.state_sizes());
            assert!(after.0 <= before.0);
            assert_eq!(after.1.is_some(), before.1.is_some());
            assert!(after.1.unwrap_or(0) <= before.1.unwrap_or(0));
            for (copies, poles) in [(1, true), (3, false), (9, true)] {
                assert_eq!(
                    fill_bits(&fill(&stored, &whole, copies, poles)),
                    fill_bits(&fill(&stored, &compact, copies, poles)),
                    "{kind}: {copies} copies, poles {poles}"
                );
            }
        }
    }

    #[test]
    fn packing_merges_overlaps_and_keeps_ranges_whole() {
        // [2,6) and [4,8) merge; [8,9) touches and merges; [12,14) separate.
        let map = SlotMap::packing(20, [(2, 6), (4, 8), (8, 9), (12, 14), (5, 5)]).unwrap();
        assert_eq!(map.new_size(), 9);
        assert_eq!(map.range(2, 4), Some(0));
        assert_eq!(map.range(4, 4), Some(2));
        assert_eq!(map.range(8, 1), Some(6));
        assert_eq!(map.range(12, 2), Some(7));
        // Across a hole or outside every segment: refused.
        assert_eq!(map.range(8, 5), None);
        assert_eq!(map.range(0, 1), None);
        assert_eq!(map.range(19, 2), None);
        // Empty ranges: inside a segment, in a hole, after the last one.
        assert_eq!(map.range(3, 0), Some(1));
        assert_eq!(map.range(10, 0), Some(7));
        assert_eq!(map.range(16, 0), Some(9));
        assert!(SlotMap::packing(5, [(3, 6)]).is_none());
        assert!(SlotMap::identity(7).is_identity());
        assert!(!map.is_identity());
    }

    #[test]
    fn composition_keeps_what_both_keep() {
        let first = SlotMap::packing(20, [(2, 6), (10, 14)]).unwrap(); // -> 8
        let second = SlotMap::packing(8, [(1, 3), (4, 8)]).unwrap(); // -> 6
        let both = first.then(&second).unwrap();
        assert_eq!(both.new_size(), 6);
        assert_eq!(both.range(3, 2), Some(0));
        assert_eq!(both.range(10, 4), Some(2));
        assert_eq!(both.range(2, 1), None);
        // Composition with the identity is the map itself.
        assert_eq!(first.then(&SlotMap::identity(8)).unwrap(), first);
        assert_eq!(SlotMap::identity(20).then(&first).unwrap(), first);
    }

    /// An inactive closure block whose conservative extent exceeds `state_size`
    /// causes tree compaction to fall back to identity without panicking.
    #[test]
    fn compaction_identity_fallback_with_out_of_range_inactive_block_does_not_panic() {
        let stored = stored(&selftest("ew"));
        let mut trees = stored.trees(false);
        let orig_size = trees.state_size;
        assert!(orig_size >= 4);
        // Add an inactive block pair whose row 0 has `Some(orig_size - 1)` paired
        // with `None` in a second block, and a term reading component 1 of the
        // first block (conservative extent 2 -> `(orig_size - 1) + 2 > orig_size`).
        let b0 = trees.blocks.len();
        let b1 = b0 + 1;
        let mut row_b0 = vec![None; trees.rows];
        let mut row_b1 = vec![None; trees.rows];
        row_b0[0] = Some(orig_size - 1);
        if trees.rows > 1 {
            row_b0[1] = Some(1);
            row_b1[1] = Some(2);
        }
        trees.blocks.push(row_b0);
        trees.blocks.push(row_b1);
        let layout_idx = trees.layouts.len();
        trees.layouts.push(vec![
            super::super::TermInput::Current {
                slot: 0,
                component: 1,
            },
            super::super::TermInput::Current {
                slot: 1,
                component: 0,
            },
        ]);
        trees.terms.push(super::super::Term {
            kernel: 0,
            layout: layout_idx,
            blocks: vec![b0, b1],
            masks: Vec::new(),
            sign: 1,
            contributions: Vec::new(),
        });
        trees.compact_states();
        assert_eq!(trees.state_size, orig_size);
        assert_eq!(trees.blocks[b0][0], Some(orig_size - 1));
    }
}
