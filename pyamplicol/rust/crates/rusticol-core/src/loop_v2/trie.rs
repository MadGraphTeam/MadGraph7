// SPDX-License-Identifier: 0BSD

//! Schedule B: the per-family suffix-trie executor (DESIGN.md §2.2, §5.1).
//!
//! Steps run in plan order, children before parents. A seeded step dresses
//! leaf objects `w_s U0` (one lane vector per row, the seeded layout); every
//! other step dresses the output of its child steps, which is freed (back to
//! the family's buffer pool) as soon as it is consumed, so only the open
//! objects of the current trie paths are live. Trace steps close the cut into
//! the family accumulator of their loop orders. Families are independent:
//! [`run_family`] owns its workspace, so families run on separate threads.
//!
//! Each step runs in the kernel form the plan chose for it (gate G0's rule,
//! DESIGN.md §5.4): fused, `O' += O · X(J)` per edge; or split, `T += O ⊗ J`
//! per edge and routing term into one accumulator per vertex tensor, then
//! `O' += T · V` once per group and target row.

use super::closure::{FamilyNumerator, close_column, close_row, trace_into, trace_rows_into};
use super::dress::{Carrier, ChunkInputs, LaneData, Pool, WorkerScratch, Workspaces, dress_edge};
use super::kernels::{
    FusedTerm, OpenSplitPart, SeededSplitPart, Segment, SplitRowEntry, TraceTerm, clear,
    fused_row_gathered, lane_vector_len, split_open_row, split_seeded_edge, split_seeded_row,
    split_vertex, split_vertex_row_gathered, trace_row,
};
use super::plan::{
    Dependents, DiagonalLinks, Edge, Family, LoopProgramV4, RowTrace, Source, SplitStep, Step, Walk,
};
use super::seeds::Seeds;
use crate::{RusticolError, RusticolResult};
use ninjars::fast::tensor_layout::ncoeff;

/// A family's numerators and the peak of its live open-loop objects (reals).
pub struct FamilyRun<T> {
    pub numerator: FamilyNumerator<T>,
    pub peak_reals: usize,
    /// The (traced object row, observable column) closures of the walk: the
    /// closure's counted work (report count "closure columns").
    pub closures: usize,
}

/// Run schedule B for family `index` of `plan` on one chunk of lanes.
pub fn run_family<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    index: usize,
    inputs: &ChunkInputs<T>,
    seeds: &Seeds<T>,
    data: &LaneData<T, L>,
) -> RusticolResult<FamilyRun<T>> {
    let workspaces = Workspaces::new(1, &data.zero);
    run_family_on(
        plan,
        index,
        &plan.families[index],
        inputs,
        seeds,
        data,
        &workspaces,
        None,
    )
}

/// The source object of an edge: a weighted leaf seed, or a child's output
/// (taken: the caller frees it once consumed).
#[allow(clippy::too_many_arguments)]
fn source<T: Carrier, const L: usize>(
    edge: &Edge,
    family: &Family,
    seeds: &Seeds<T>,
    weights: &[T],
    outputs: &mut [Option<Vec<T>>],
    pool: &mut Pool<T>,
) -> RusticolResult<Vec<T>> {
    match edge.source {
        Source::Leaf(leaf) => {
            let mut input = pool.take(seeds.len());
            seeds.leaf_into::<L>(
                family.leaves[leaf].seed as usize,
                &weights[leaf],
                &mut input,
            );
            Ok(input)
        }
        Source::Step(child) => outputs[child]
            .take()
            .ok_or_else(|| RusticolError::internal("a trie object is consumed twice")),
    }
}

/// The source objects of `edges` ([`source`]). On a failure the objects
/// already taken go back to `pool` before it returns: a failed walk holds
/// no buffer the pool counts live.
fn sources_of<T: Carrier, const L: usize>(
    edges: &[Edge],
    family: &Family,
    seeds: &Seeds<T>,
    weights: &[T],
    outputs: &mut [Option<Vec<T>>],
    pool: &mut Pool<T>,
) -> RusticolResult<Vec<Vec<T>>> {
    let mut sources = Vec::with_capacity(edges.len());
    for edge in edges {
        match source::<T, L>(edge, family, seeds, weights, outputs, pool) {
            Ok(input) => sources.push(input),
            Err(error) => {
                for input in sources {
                    pool.give(input);
                }
                return Err(error);
            }
        }
    }
    Ok(sources)
}

/// The child objects of a non-seeded step's `edges` (taken; `leaf` is the
/// refusal of a leaf edge). On a failure the objects already taken go back
/// to `pool` before it returns.
fn children_of<T: Carrier>(
    edges: &[Edge],
    outputs: &mut [Option<Vec<T>>],
    pool: &mut Pool<T>,
    leaf: &'static str,
) -> RusticolResult<Vec<Vec<T>>> {
    let mut sources = Vec::with_capacity(edges.len());
    for edge in edges {
        let taken = match edge.source {
            Source::Step(child) => outputs[child]
                .take()
                .ok_or_else(|| RusticolError::internal("a trie object is consumed twice")),
            Source::Leaf(_) => Err(RusticolError::internal(leaf)),
        };
        match taken {
            Ok(input) => sources.push(input),
            Err(error) => {
                for input in sources {
                    pool.give(input);
                }
                return Err(error);
            }
        }
    }
    Ok(sources)
}

/// [`run_family`] on `family`: plan family `index` or its copy pruned to an
/// evaluation's live rows (`plan::LiveRows`).
/// The walk takes its buffers from the calling thread's pool of
/// `workspaces` and its accumulators from their numerator pool (lit-dress
/// lever E), and gives the open objects back when it ends.
pub fn run_family_on<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    index: usize,
    family: &Family,
    inputs: &ChunkInputs<T>,
    seeds: &Seeds<T>,
    data: &LaneData<T, L>,
    workspaces: &Workspaces<T>,
    dependents: Option<&Dependents>,
) -> RusticolResult<FamilyRun<T>> {
    // An evaluation's dependent columns (`dependents`, of the plan family:
    // they hold for its row-pruned copies) are formed after the reduction
    // from their pivots' integrals: their accumulators are not closed into
    // (slot `u32::MAX`, [`close_row`]), per accumulator.
    let masked: Option<Vec<Vec<u32>>> = dependents
        .zip(family.support.as_deref())
        .map(|(dependents, support)| {
            dependents
                .dependent
                .iter()
                .map(|dependent| {
                    support
                        .slots
                        .iter()
                        .zip(dependent)
                        .map(|(&slot, &skip)| if skip { u32::MAX } else { slot })
                        .collect()
                })
                .collect()
        });
    let slots_of = |accumulator: usize| -> &[u32] {
        masked
            .as_ref()
            .map_or(slots(family), |masked| masked[accumulator].as_slice())
    };
    // Objects carry `object_columns` columns per row (one with dressed
    // rows); the accumulators every observable column.
    let mut numerator = {
        let mut numerators = workspaces
            .numerators
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        FamilyNumerator::zeros_in::<L>(
            index,
            family,
            plan.columns,
            family.support.clone(),
            &mut numerators,
        )
    };
    // The walk's owned buffers come from the worker's scratch (Wave B
    // §3.4), kept across the evaluation's walks; a failed walk gives every
    // buffer back, and one that never ends (a panic) leaves the scratch
    // dirty for the next walk to reset.
    let mut guard = workspaces.objects();
    let scratch = &mut *guard;
    scratch.begin_walk(family.steps.len());
    let walked = walk::<T, L>(
        plan,
        family,
        inputs,
        seeds,
        data,
        &mut numerator,
        &slots_of,
        scratch,
    );
    scratch.end_walk(walked.is_ok());
    let closures = walked?;
    Ok(FamilyRun {
        numerator,
        peak_reals: scratch.objects.peak,
        closures,
    })
}

/// The steps of one family walk ([`run_family_on`]) on the worker scratch
/// `scratch` (begun): the closures it counts.
#[allow(clippy::too_many_arguments)]
fn walk<'s, T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    family: &Family,
    inputs: &ChunkInputs<T>,
    seeds: &Seeds<T>,
    data: &LaneData<T, L>,
    numerator: &mut FamilyNumerator<T>,
    slots_of: &dyn Fn(usize) -> &'s [u32],
    scratch: &mut WorkerScratch<T>,
) -> RusticolResult<usize> {
    let columns = plan.object_columns();
    let v = lane_vector_len(L);
    let zero = &data.zero;
    let WorkerScratch {
        objects: pool,
        outputs,
        weights,
        row_to_slot,
        starts,
        write_pos,
        split_entries,
        fused_rows,
        fused_links,
        unpacked: unpacked_links,
        need_zero,
        t_row,
        t_seeded: t_seeded_buf,
        parts_by_group,
        ..
    } = scratch;
    weights.extend(
        family
            .leaves
            .iter()
            .map(|leaf| data.cast(&plan.leaf_weights[leaf.weight as usize])),
    );
    let weights: &[T] = weights;
    let mut seeded_parts: Vec<SeededSplitPart<'_, T>> = Vec::new();
    let mut edge_meta: Vec<(usize, usize, usize, &[T], &super::kernels::GatherSchedule)> =
        Vec::new();
    // The family's walk data (`plan::Walk`, derived by its first walk):
    // the rows each step writes (and its consumer reads; only those
    // are zeroed, a row-pruned copy writes the kept rows only) and the rows
    // each trace step closes.
    let walk: &Walk = family.walk.get_or_init(|| plan.walk_of(family));
    let mut closures = 0;
    for (s, step) in family.steps.iter().enumerate() {
        let traced = walk.traces[s].as_ref();
        // A fused trace step forms only the diagonal its trace reads
        // (lit-dress lever A; decided per step from the plan).
        if let (Some(accumulator), Some(trace_rows)) = (step.trace, traced)
            && let Some(diagonal) = &trace_rows.diagonal
        {
            let sources = sources_of::<T, L>(&step.edges, family, seeds, weights, outputs, pool)?;
            let mut trace = pool.take(ncoeff(step.rank_out) * v);
            let row_trace = family.row_traces.get(s).and_then(Option::as_ref);
            closures += close_diagonal::<T, L>(
                plan,
                step,
                &trace_rows.closed,
                diagonal,
                &sources,
                inputs,
                row_trace,
                &mut numerator.accumulators[accumulator],
                slots_of(accumulator),
                family.rank,
                &mut trace,
                data,
            );
            pool.give(trace);
            for input in sources {
                pool.give(input);
            }
            continue;
        }
        // Physical object rows: the identity layout's `rows × columns`, or a
        // row-pruned copy's compact rows (`plan::RowLayout`).
        let total_rows = step.object_rows(columns);
        let out_row_reals = step.out_row() * v;
        if row_to_slot.len() < total_rows {
            row_to_slot.resize(total_rows, u32::MAX);
        }
        let out = match &step.split {
            None => {
                let can_row_fuse = !step.seeded
                    && !step.edges.is_empty()
                    && step
                        .edges
                        .iter()
                        .all(|e| plan.gather(e.content, e.products, false).is_some());
                if can_row_fuse {
                    let mut out = if walk.written[s].is_some() {
                        pool.take_unzeroed(total_rows * out_row_reals)
                    } else {
                        pool.take(total_rows * out_row_reals)
                    };
                    let step_sources = match children_of(
                        &step.edges,
                        outputs,
                        pool,
                        "leaf edge in non-seeded fused step",
                    ) {
                        Ok(sources) => sources,
                        Err(error) => {
                            pool.give(out);
                            return Err(error);
                        }
                    };
                    fused_rows.clear();
                    starts.clear();
                    starts.push(0);
                    for edge in &step.edges {
                        for link in &edge.links {
                            let r = link.output as usize;
                            let mut slot = row_to_slot[r];
                            if slot == u32::MAX {
                                slot = fused_rows.len() as u32;
                                row_to_slot[r] = slot;
                                fused_rows.push(link.output);
                                starts.push(0);
                            }
                            starts[slot as usize + 1] += 1;
                        }
                    }
                    for i in 0..fused_rows.len() {
                        starts[i + 1] += starts[i];
                    }
                    write_pos.clear();
                    write_pos.extend_from_slice(&starts[..fused_rows.len()]);
                    let total_links = starts[fused_rows.len()] as usize;
                    fused_links.resize(total_links, (0, 0));
                    for (e, edge) in step.edges.iter().enumerate() {
                        let e_u32 = e as u32;
                        for (l, link) in edge.links.iter().enumerate() {
                            let slot = row_to_slot[link.output as usize] as usize;
                            let pos = write_pos[slot] as usize;
                            fused_links[pos] = (e_u32, l as u32);
                            write_pos[slot] += 1;
                        }
                    }
                    for &r in fused_rows.iter() {
                        row_to_slot[r as usize] = u32::MAX;
                    }
                    edge_meta.clear();
                    for edge in &step.edges {
                        let content = &plan.contents[edge.content];
                        let products = &plan.products[edge.products];
                        let m_in = ncoeff(products.left_rank());
                        let cut_in = content.d_in * m_in * v;
                        let input_row = step.d_alpha * cut_in;
                        let factor_row = content.factor_row() * v;
                        let schedule = plan
                            .gather(edge.content, edge.products, false)
                            .expect("checked gather schedule");
                        edge_meta.push((
                            input_row,
                            factor_row,
                            cut_in,
                            inputs.factors.get(edge.factor),
                            schedule,
                        ));
                    }
                    let m_out = ncoeff(step.rank_out);
                    let mut contributions: Vec<FusedTerm<'_, T>> = Vec::new();
                    for (slot, &row) in fused_rows.iter().enumerate() {
                        contributions.clear();
                        let range = starts[slot] as usize..starts[slot + 1] as usize;
                        for &(e, l) in &fused_links[range] {
                            let e_idx = e as usize;
                            let link = step.edges[e_idx].links[l as usize];
                            let (input_row, factor_row, cut_in, factor, schedule) =
                                edge_meta[e_idx];
                            contributions.push(FusedTerm {
                                input: &step_sources[e_idx][link.input as usize * input_row..]
                                    [..input_row],
                                factor: &factor[link.block as usize * factor_row..][..factor_row],
                                schedule,
                                cut_in,
                            });
                        }
                        fused_row_gathered::<T, L>(
                            step.d_alpha,
                            step.d_out,
                            m_out,
                            &contributions,
                            &mut out[row as usize * out_row_reals..][..out_row_reals],
                            zero,
                        );
                    }
                    for input in step_sources {
                        pool.give(input);
                    }
                    out
                } else {
                    let mut out = match &walk.written[s] {
                        Some(rows) => {
                            pool.take_rows(total_rows * out_row_reals, out_row_reals, rows)
                        }
                        None => pool.take(total_rows * out_row_reals),
                    };
                    for edge in &step.edges {
                        let input =
                            match source::<T, L>(edge, family, seeds, weights, outputs, pool) {
                                Ok(input) => input,
                                Err(error) => {
                                    pool.give(out);
                                    return Err(error);
                                }
                            };
                        dress_edge::<T, L>(
                            &plan.contents[edge.content],
                            step.seeded,
                            step.d_alpha,
                            &plan.products[edge.products],
                            plan.gather(edge.content, edge.products, step.seeded),
                            step.rank_out,
                            &input,
                            inputs.factors.get(edge.factor),
                            &edge.links,
                            &mut out,
                        );
                        pool.give(input);
                    }
                    out
                }
            }
            Some(split) => {
                let g0_has_gather = split.groups.first().is_some_and(|g0| {
                    plan.vertex_gather(g0.vertex, g0.products, step.seeded)
                        .is_some()
                });
                let overwrite_g0 = g0_has_gather && walk.written[s].is_some();
                let mut out = match &walk.written[s] {
                    Some(written) if g0_has_gather && split.groups.len() == 1 => {
                        pool.take_unzeroed(total_rows * out_row_reals)
                    }
                    Some(written) if g0_has_gather => {
                        need_zero.clear();
                        need_zero.extend_from_slice(written);
                        for &r in &split.groups[0].targets {
                            if let Some(flag) = need_zero.get_mut(r as usize) {
                                *flag = false;
                            }
                        }
                        pool.take_rows(total_rows * out_row_reals, out_row_reals, &need_zero)
                    }
                    Some(written) => {
                        pool.take_rows(total_rows * out_row_reals, out_row_reals, written)
                    }
                    None => pool.take(total_rows * out_row_reals),
                };
                let step_sources: Vec<Vec<T>> = if step.seeded {
                    Vec::new()
                } else {
                    match children_of(
                        &step.edges,
                        outputs,
                        pool,
                        "leaf edge in non-seeded split step",
                    ) {
                        Ok(sources) => sources,
                        Err(error) => {
                            pool.give(out);
                            return Err(error);
                        }
                    }
                };
                if parts_by_group.len() < split.groups.len() {
                    parts_by_group.resize_with(split.groups.len(), Vec::new);
                }
                for group_parts in &mut parts_by_group[..split.groups.len()] {
                    group_parts.clear();
                }
                for (e, parts) in split.parts.iter().enumerate() {
                    for (p, part) in parts.iter().enumerate() {
                        parts_by_group[part.group].push((e, p));
                    }
                }
                for (g, group) in split.groups.iter().enumerate() {
                    let targets = &group.targets;
                    if targets.is_empty() {
                        continue;
                    }
                    let overwrite = g == 0 && overwrite_g0;
                    let g_parts = &parts_by_group[g];
                    let vertex = &plan.vertices[group.vertex];
                    let segment = split_segment(plan, step, group.vertex, group.products);
                    let v_values = inputs.vertices.get(group.instance);
                    let v_gather = plan.vertex_gather(group.vertex, group.products, step.seeded);
                    let v_layout = if step.seeded {
                        &vertex.seeded
                    } else {
                        &vertex.open
                    };
                    let acc_len = segment.accumulator_row_len() * v;
                    if step.seeded {
                        // Seeded split steps: if the full group's `T` buffer fits
                        // comfortably in L2 cache (e.g. 64 rows * 4 * 256 B = 64 KB
                        // at L=16), run edge-outer direct-seed `split_seeded_edge`
                        // so each edge's seed class(es) stream sequentially without
                        // L3 cache thrashing or CSR bucketing; fall back to
                        // row-stationary `split_seeded_row` when `T` is large
                        // (e.g. many helicity-resolved columns) or at L <= 2.
                        let full_t_len = total_rows * acc_len;
                        if L >= 4 && full_t_len <= 65_536 {
                            if t_seeded_buf.len() < full_t_len {
                                t_seeded_buf.resize(full_t_len, zero.clone());
                            }
                            let t_buf = &mut t_seeded_buf[..full_t_len];
                            for &r in targets {
                                clear(&mut t_buf[r as usize * acc_len..][..acc_len]);
                            }
                            for &(e, p) in g_parts {
                                let Source::Leaf(leaf) = step.edges[e].source else {
                                    unreachable!("seeded step has leaf edges only");
                                };
                                let part = &split.parts[e][p];
                                split_seeded_edge::<T, L>(
                                    vertex.width,
                                    seeds.source(family.leaves[leaf].seed as usize),
                                    &weights[leaf],
                                    inputs.currents.get(part.current),
                                    part.links.unpack_into(&mut *unpacked_links),
                                    t_buf,
                                    zero,
                                );
                            }
                            for &row in targets {
                                let row = row as usize;
                                let t_slice = &t_buf[row * acc_len..][..acc_len];
                                let target_out = &mut out[row * out_row_reals..][..out_row_reals];
                                match v_gather {
                                    Some(schedule) => split_vertex_row_gathered::<T, L>(
                                        &segment, schedule, v_values, t_slice, target_out,
                                        overwrite, zero,
                                    ),
                                    None => split_vertex::<T, L>(
                                        &segment, v_layout, v_values, 1, t_slice, target_out,
                                    ),
                                }
                            }
                            continue;
                        }
                    }
                    for (slot, &r) in targets.iter().enumerate() {
                        row_to_slot[r as usize] = slot as u32;
                    }
                    starts.clear();
                    starts.resize(targets.len() + 1, 0);
                    for &(e, p) in g_parts {
                        split.parts[e][p].links.for_each_output(|output| {
                            let slot = row_to_slot[output as usize];
                            if slot != u32::MAX {
                                starts[slot as usize + 1] += 1;
                            }
                        });
                    }
                    for i in 0..targets.len() {
                        starts[i + 1] += starts[i];
                    }
                    write_pos.clear();
                    write_pos.extend_from_slice(&starts[..targets.len()]);
                    let total_links = starts[targets.len()] as usize;
                    split_entries.resize(
                        total_links,
                        SplitRowEntry {
                            part_id: 0,
                            input: 0,
                            block: 0,
                        },
                    );
                    for (part_id, &(e, p)) in g_parts.iter().enumerate() {
                        let pid = part_id as u32;
                        split.parts[e][p].links.for_each(|link| {
                            let slot = row_to_slot[link.output as usize];
                            if slot != u32::MAX {
                                let pos = write_pos[slot as usize] as usize;
                                split_entries[pos] = SplitRowEntry {
                                    part_id: pid,
                                    input: link.input,
                                    block: link.block,
                                };
                                write_pos[slot as usize] += 1;
                            }
                        });
                    }
                    for &r in targets {
                        row_to_slot[r as usize] = u32::MAX;
                    }
                    if t_row.len() < acc_len {
                        t_row.resize(acc_len, zero.clone());
                    }
                    let t_slice = &mut t_row[..acc_len];
                    if step.seeded {
                        seeded_parts.clear();
                        for &(e, p) in g_parts {
                            let Source::Leaf(leaf) = step.edges[e].source else {
                                unreachable!("seeded step has leaf edges only");
                            };
                            let part = &split.parts[e][p];
                            seeded_parts.push(SeededSplitPart {
                                seed: seeds.source(family.leaves[leaf].seed as usize),
                                weight: &weights[leaf],
                                current: inputs.currents.get(part.current),
                            });
                        }
                        for (slot, &row) in targets.iter().enumerate() {
                            let row_entries =
                                &split_entries[starts[slot] as usize..starts[slot + 1] as usize];
                            let target_out =
                                &mut out[row as usize * out_row_reals..][..out_row_reals];
                            if row_entries.is_empty() {
                                if overwrite {
                                    clear(target_out);
                                }
                                continue;
                            }
                            split_seeded_row::<T, L>(
                                vertex.width,
                                &seeded_parts,
                                row_entries,
                                t_slice,
                                zero,
                            );
                            match v_gather {
                                Some(schedule) => split_vertex_row_gathered::<T, L>(
                                    &segment, schedule, v_values, t_slice, target_out, overwrite,
                                    zero,
                                ),
                                None => split_vertex::<T, L>(
                                    &segment, v_layout, v_values, 1, t_slice, target_out,
                                ),
                            }
                        }
                    } else {
                        let open_parts: Vec<OpenSplitPart<'_, T>> = g_parts
                            .iter()
                            .map(|&(e, p)| {
                                let part = &split.parts[e][p];
                                OpenSplitPart {
                                    input: &step_sources[e],
                                    current: inputs.currents.get(part.current),
                                }
                            })
                            .collect();
                        let cut_in = segment.cut() * segment.incoming();
                        let m_in = ncoeff(segment.rank());
                        for (slot, &row) in targets.iter().enumerate() {
                            let row_entries =
                                &split_entries[starts[slot] as usize..starts[slot + 1] as usize];
                            let target_out =
                                &mut out[row as usize * out_row_reals..][..out_row_reals];
                            if row_entries.is_empty() {
                                if overwrite {
                                    clear(target_out);
                                }
                                continue;
                            }
                            split_open_row::<T, L>(
                                cut_in,
                                vertex.width,
                                m_in,
                                &open_parts,
                                row_entries,
                                t_slice,
                                zero,
                            );
                            match v_gather {
                                Some(schedule) => split_vertex_row_gathered::<T, L>(
                                    &segment, schedule, v_values, t_slice, target_out, overwrite,
                                    zero,
                                ),
                                None => split_vertex::<T, L>(
                                    &segment, v_layout, v_values, 1, t_slice, target_out,
                                ),
                            }
                        }
                    }
                }
                for input in step_sources {
                    pool.give(input);
                }
                out
            }
        };
        match (step.trace, family.row_traces.get(s), traced) {
            (Some(accumulator), Some(Some(row_trace)), Some(trace_rows)) => {
                // Dressed rows: the per-row closure with the amplitude
                // vector of the step's seed key (decided per step), of the
                // rows some link writes (`plan::TraceRows`).
                let vector = key_vector(plan, row_trace, data);
                let keys = &plan.key_columns[row_trace.key as usize];
                closures += trace_rows
                    .closed
                    .iter()
                    .map(|&r| keys.row(row_trace.rows[r as usize] as usize).len())
                    .sum::<usize>();
                trace_rows_into::<T, L>(
                    step,
                    &out,
                    &mut numerator.accumulators[accumulator],
                    &row_trace.rows,
                    &trace_rows.closed,
                    &plan.key_columns[row_trace.key as usize],
                    slots_of(accumulator),
                    &vector,
                    family.rank,
                    zero,
                );
                pool.give(out);
            }
            (Some(accumulator), ..) => {
                closures += columns;
                trace_into::<T, L>(
                    step,
                    &out,
                    &mut numerator.accumulators[accumulator],
                    columns,
                    family.rank,
                    zero,
                );
                pool.give(out);
            }
            (None, ..) => outputs[s] = Some(out),
        }
    }
    Ok(closures)
}

/// The accumulator slot of each observable column of `family` (empty: every
/// column stored in order; [`super::plan::Support`]).
fn slots(family: &Family) -> &[u32] {
    family
        .support
        .as_deref()
        .map_or(&[], |support| support.slots.as_slice())
}

/// The amplitude vector of a dressed trace step's seed key in the carrier.
fn key_vector<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    row_trace: &RowTrace,
    data: &LaneData<T, L>,
) -> Vec<(T, T)> {
    plan.key_vectors[row_trace.key as usize]
        .iter()
        .map(|[re, im]| (data.cast(re), data.cast(im)))
        .collect()
}

/// Close a fused trace step from the diagonal of its output (lit-dress
/// lever A): per closed row (`closed`: the traced rows some link writes,
/// ascending), its trace ([`trace_row`]: the diagonal coefficients
/// accumulated over the row's links in edge and link order, each from
/// zero, then summed over the cut index in order) and its closure into the
/// accumulator (dressed rows: [`close_row`] with the row's Born columns;
/// seeded: [`close_column`]), the operations [`dress_edge`] into a zeroed
/// output followed by [`trace_rows_into`] or [`trace_into`] perform on what
/// the closure reads, so the accumulator is bitwise theirs. The traced rows
/// are the row closure's rows (dressed rows) or the object columns (seeded
/// plans, as `trace_into`); a link into another row is not formed (no
/// closure reads it), nor is a row no link reaches closed (it would add
/// exact zeros). The row and link order are derived once per family
/// ([`DiagonalLinks`]).
#[allow(clippy::too_many_arguments)]
fn close_diagonal<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    step: &Step,
    closed: &[u32],
    diagonal: &DiagonalLinks,
    sources: &[Vec<T>],
    inputs: &ChunkInputs<T>,
    row_trace: Option<&RowTrace>,
    accumulator: &mut [T],
    slots: &[u32],
    rank: usize,
    trace: &mut [T],
    data: &LaneData<T, L>,
) -> usize {
    let v = lane_vector_len(L);
    let mut closures = 0;
    let vector = row_trace.map(|r| key_vector(plan, r, data));
    let mut term = vec![data.zero.clone(); v];
    let mut contributions: Vec<TraceTerm<'_, T>> = Vec::new();
    for (i, &r) in closed.iter().enumerate() {
        let links = &diagonal.links[diagonal.starts[i] as usize..diagonal.starts[i + 1] as usize];
        contributions.clear();
        for &(e, l) in links {
            let edge = &step.edges[e as usize];
            let link = edge.links[l as usize];
            let (input_row, factor_row) = diagonal.shapes[e as usize];
            let (input_row, factor_row) = (input_row * v, factor_row * v);
            contributions.push(TraceTerm {
                input: &sources[e as usize][link.input as usize * input_row..][..input_row],
                factor: &inputs.factors.get(edge.factor)[link.block as usize * factor_row..]
                    [..factor_row],
                schedule: plan.diagonal_schedule(diagonal.schedules[e as usize]),
            });
        }
        trace_row::<T, L>(&contributions, trace);
        match (row_trace, &vector) {
            (Some(row_trace), Some(vector)) => {
                let columns = plan.key_columns[row_trace.key as usize]
                    .row(row_trace.rows[r as usize] as usize);
                closures += columns.len();
                close_row::<T, L>(trace, accumulator, columns, slots, vector, rank, &mut term)
            }
            _ => {
                closures += 1;
                close_column::<T, L>(trace, accumulator, r as usize, rank)
            }
        }
    }
    closures
}

/// The split-form segment of `step` for `vertex`, with products table
/// `products`: a seeded step reads `δ_αβ` seeds (cut and open end of
/// dimension 1, output end `α × β'`).
pub(super) fn split_segment<'a>(
    plan: &'a LoopProgramV4,
    step: &Step,
    vertex: usize,
    products: usize,
) -> Segment<'a> {
    let vertex = &plan.vertices[vertex];
    let products = &plan.products[products];
    if step.seeded {
        Segment::new(
            1,
            1,
            vertex.width,
            vertex.d_in * vertex.d_out,
            products,
            step.rank_out,
        )
    } else {
        Segment::new(
            step.d_alpha,
            vertex.d_in,
            vertex.width,
            step.d_out,
            products,
            step.rank_out,
        )
    }
}

/// `O' += T · V` for every vertex group of a split step, once per target row.
pub(super) fn apply_vertices<T: Carrier, const L: usize>(
    plan: &LoopProgramV4,
    step: &Step,
    split: &SplitStep,
    inputs: &ChunkInputs<T>,
    accumulators: &[Vec<T>],
    out: &mut [T],
) {
    let Some(zero) = out.first().map(|x| x.zero()) else {
        return;
    };
    let v = lane_vector_len(L);
    for (group, accumulator) in split.groups.iter().zip(accumulators) {
        let vertex = &plan.vertices[group.vertex];
        let segment = split_segment(plan, step, group.vertex, group.products);
        let layout = if step.seeded {
            &vertex.seeded
        } else {
            &vertex.open
        };
        let gather = plan.vertex_gather(group.vertex, group.products, step.seeded);
        let values = inputs.vertices.get(group.instance);
        let (from, to) = (
            segment.accumulator_row_len() * v,
            segment.output_row_len() * v,
        );
        for &row in &group.targets {
            let row = row as usize;
            match gather {
                Some(schedule) => split_vertex_row_gathered::<T, L>(
                    &segment,
                    schedule,
                    values,
                    &accumulator[row * from..][..from],
                    &mut out[row * to..][..to],
                    false,
                    &zero,
                ),
                None => split_vertex::<T, L>(
                    &segment,
                    layout,
                    values,
                    1,
                    &accumulator[row * from..][..from],
                    &mut out[row * to..][..to],
                ),
            }
        }
    }
}
