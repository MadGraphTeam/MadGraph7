// SPDX-License-Identifier: 0BSD

//! Native adapter from public runtime inputs to Direct-Arena recurrence.

use super::recurrence_backend::{
    NativeOnTheFlyPreparedExecutorResolver, NativeRecurrenceDirectExecutorOwners,
};
use super::recurrence_orders::{
    AmplitudeOrderCatalog, QedClosureFactorWeights, RecurrenceOrderState, order_component,
};
use super::*;
use crate::direct_arena::DirectArenaTrafficCounters;
use crate::recurrence::direct_backend::{
    DirectExecutionCounters, DirectExecutionRoleTimings, DirectExecutorCatalog,
};
use crate::recurrence::direct_runtime::{
    DirectAmplitudeOrderSplit, DirectRecurrenceAmplitudeView, DirectRecurrenceExecutionRuntime,
    DirectRecurrenceTileOutput, DirectReplaySelectorPlan, DirectRuntimeActivityCounters,
    DirectRuntimePhaseTimings, DirectUnionHelicitySelectorPlan,
};
use crate::recurrence::on_the_fly::{
    PersistedHelicityAmplitudeTileV1, PersistedHelicityFamilyCacheCensusV1,
    PersistedHelicityFamilyExecutionReportV1, PersistedHelicityFamilyExecutorV1,
    PersistedHelicityFamilyInspectionCensusV1,
};
use crate::recurrence::{
    DIRECT_NONE_U32, DirectAmplitudeDestinationDescriptor, DirectHelicityDispatch,
    DirectRecurrencePlan, RecurrenceColorContraction, RecurrenceColorStorage, RecurrenceStrategy,
    RuntimeColorContractionEntry, RuntimeColorContractionReducer,
    RuntimeSymmetricGroupColorWorkspace,
};
use std::collections::BTreeMap;
use std::sync::Arc;

#[path = "recurrence_companion_lanes.rs"]
mod companion_lanes;
#[path = "companion_lc.rs"]
mod companion_lc;
#[path = "recurrence_selector_lane.rs"]
mod selector_only;
use companion_lanes::{
    CompanionBatchStats, CompanionLaneScratch, CompanionRoute, UniformProfile,
    run_companion_points_into, run_companion_uniform_whole_plan,
};
use companion_lc::owner_sum_tile;
pub(super) use companion_lc::{CompanionLc, CompanionLcForm, companion_lc_form};
#[cfg(test)]
pub(super) use selector_only::COMPANION_TILE_LANES_FOR_TEST;
pub(super) use selector_only::{RecurrenceSelectorOnlyRuntime, selector_only_unsupported};

#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedParameterProjectionEntry {
    pub(super) runtime_slot: usize,
    pub(super) prepared_slot: usize,
    pub(super) component: u8,
}

/// One process-local Direct-Arena runtime.
///
/// `_backend_owner` keeps every immutable source/SymJIT context addressed by
/// the scheduler's lightweight function handles alive. All point-dependent
/// storage belongs to `scheduler` or the fixed-size external-momentum scratch.
pub(super) struct RecurrenceNativeRuntime {
    pub(super) scheduler: DirectRecurrenceExecutionRuntime,
    _backend_owner: NativeRecurrenceDirectExecutorOwners,
    backend_name: String,
    pub(super) selectors: RecurrenceNativeSelectors,
    parameter_defaults: Vec<crate::EagerComplex64>,
    parameter_projection: Vec<PreparedParameterProjectionEntry>,
    external_source_count: usize,
    effective_point_tile_size: usize,
    external_momenta: Vec<f64>,
    contracted_replay_re: Vec<f64>,
    contracted_replay_im: Vec<f64>,
    color_transform_re: Vec<f64>,
    color_transform_im: Vec<f64>,
    symmetric_group_color_workspace: Option<RuntimeSymmetricGroupColorWorkspace>,
    replay_color_index_scratch: Vec<usize>,
    selected_replay_cache:
        BTreeMap<ReplayRestriction, BTreeMap<usize, Arc<DirectReplaySelectorPlan>>>,
    selected_replay_programs: BTreeMap<(u32, Vec<u32>), Arc<DirectReplaySelectorPlan>>,
    // Restricted plans built so far (diagnostics: cache hits build none).
    selected_replay_builds: usize,
    helicity_selector_companion: Option<RecurrencePersistedHelicitySelectorRuntime>,
    order_catalog: AmplitudeOrderCatalog,
    order_state: Option<RecurrenceOrderState>,
    pattern_selection: Option<PatternSelection>,
    /// Per external slot, whether a flavour-union crossing may negate it (set at load).
    pub(super) external_slot_crossings: Box<[super::NativeSlotCrossing]>,
    /// Closure weights of a QED-order-weighted normalization, derived from
    /// the plan at the first evaluation that needs them.
    qed_closure_weights: Option<QedClosureFactorWeights>,
}

/// Signed pattern subset of a pattern-resolved (flavour-union) template.
///
/// Amplitudes of one sector and helicity are summed over the selected
/// patterns before squaring; the template alone selects every pattern with +1.
pub(super) struct PatternSelection {
    destination_patterns: Box<[u32]>,
    /// Consecutive (sector, helicity) group of each destination: the contracted
    /// colour domain of a pattern-resolved contracted template.
    group_by_destination: Box<[u32]>,
    group_count: usize,
    signs: Box<[f64]>,
    combined_re: Vec<f64>,
    combined_im: Vec<f64>,
}

impl PatternSelection {
    fn for_plan(plan: &DirectRecurrencePlan) -> RusticolResult<Option<Self>> {
        let patterns = plan.destination_patterns();
        if !patterns.is_pattern_resolved() {
            return Ok(None);
        }
        let mut group_by_destination = Vec::with_capacity(plan.amplitude_destinations().len());
        let mut seen = BTreeSet::new();
        let mut previous = None;
        for destination in plan.amplitude_destinations() {
            let key = (
                destination.target_sector_id,
                destination.target_helicity_id_or_sentinel,
            );
            if previous != Some(key) {
                if !seen.insert(key) {
                    return Err(RusticolError::integrity(
                        "pattern-resolved destinations of one sector and helicity are not consecutive",
                    ));
                }
                previous = Some(key);
            }
            group_by_destination.push(u32::try_from(seen.len() - 1).map_err(|_| {
                RusticolError::artifact("pattern-resolved destination group exceeds u32")
            })?);
        }
        Ok(Some(Self {
            destination_patterns: patterns.destination_patterns.clone().into_boxed_slice(),
            group_by_destination: group_by_destination.into_boxed_slice(),
            group_count: seen.len(),
            signs: vec![1.0; patterns.pattern_count as usize].into_boxed_slice(),
            combined_re: Vec::new(),
            combined_im: Vec::new(),
        }))
    }

    fn select(&mut self, patterns: &[u32], signs: &[i32]) -> RusticolResult<()> {
        if patterns.is_empty() || patterns.len() != signs.len() {
            return Err(RusticolError::artifact(
                "flavour-union member requires one sign per selected pattern",
            ));
        }
        let mut selected = vec![0.0; self.signs.len()];
        for (pattern, sign) in patterns.iter().zip(signs) {
            let slot = selected.get_mut(*pattern as usize).ok_or_else(|| {
                RusticolError::artifact(format!(
                    "flavour-union member pattern {pattern} is outside the template catalog"
                ))
            })?;
            if *slot != 0.0 || !matches!(sign, -1 | 1) {
                return Err(RusticolError::artifact(
                    "flavour-union member patterns must be distinct with signs +1 or -1",
                ));
            }
            *slot = f64::from(*sign);
        }
        self.signs = selected.into_boxed_slice();
        Ok(())
    }

    /// Visit each (sector, helicity) group once with the signed pattern sum;
    /// `pattern_map` relabels representative patterns for a replayed flow.
    fn visit<'a>(
        &mut self,
        pattern_map: Option<&[u32]>,
        amplitudes: impl Iterator<Item = RusticolResult<DirectRecurrenceAmplitudeView<'a>>>,
        point_count: usize,
        visit: impl FnMut(&DirectAmplitudeDestinationDescriptor, &[f64], &[f64]) -> RusticolResult<()>,
    ) -> RusticolResult<()> {
        visit_pattern_groups(
            &self.destination_patterns,
            pattern_map,
            &self.signs,
            &mut self.combined_re,
            &mut self.combined_im,
            amplitudes,
            point_count,
            None,
            visit,
        )
    }

    /// Patterns with a nonzero sign as a bit mask; `None` beyond 64 patterns
    /// (then the full program runs).
    fn mask(&self) -> Option<u64> {
        signs_mask(&self.signs)
    }

    pub(super) fn pattern_count(&self) -> usize {
        self.signs.len()
    }

    /// Selected sign per template pattern (0 for unselected patterns).
    pub(super) fn signs(&self) -> &[f64] {
        &self.signs
    }
}

/// Restricted replay program key: a pattern mask and a helicity subset.
type ReplayRestriction = (Option<u64>, Option<BTreeSet<String>>);

/// Bound on cached restricted replay restrictions per physical helicity (plus one),
/// so per-point singletons of every helicity stay resident for up to 64 masks.
const SELECTED_REPLAY_CACHE_LIMIT: usize = 64;

/// Sum the selected patterns of each consecutive (sector, helicity) group.
/// `points` (ascending, distinct) restricts the sums to those tile points; the
/// others are left stale. Each point's sum is the same arithmetic either way.
#[allow(clippy::too_many_arguments)]
/// Pattern-resolved all-flow plans are helicity-selector companions only: the
/// main all-flow lane never combines destination patterns.
fn refuse_main_lane_pattern_resolved_all_flow(
    strategy: RecurrenceStrategy,
    pattern_resolved: bool,
) -> RusticolResult<()> {
    if pattern_resolved && strategy == RecurrenceStrategy::AllFlowUnion {
        return Err(RusticolError::integrity(
            "a main all-flow-union recurrence plan cannot carry destination patterns",
        ));
    }
    Ok(())
}

fn visit_pattern_groups<'a>(
    destination_patterns: &[u32],
    pattern_map: Option<&[u32]>,
    signs: &[f64],
    combined_re: &mut Vec<f64>,
    combined_im: &mut Vec<f64>,
    amplitudes: impl Iterator<Item = RusticolResult<DirectRecurrenceAmplitudeView<'a>>>,
    point_count: usize,
    points: Option<&[u32]>,
    mut visit: impl FnMut(&DirectAmplitudeDestinationDescriptor, &[f64], &[f64]) -> RusticolResult<()>,
) -> RusticolResult<()> {
    combined_re.resize(point_count, 0.0);
    combined_im.resize(point_count, 0.0);
    let (re, im) = (
        &mut combined_re[..point_count],
        &mut combined_im[..point_count],
    );
    let mut group = None::<&DirectAmplitudeDestinationDescriptor>;
    let mut active = false;
    for amplitude in amplitudes {
        let amplitude = amplitude?;
        let destination = amplitude.destination;
        if group.is_some_and(|first| {
            (first.target_sector_id, first.target_helicity_id_or_sentinel)
                != (
                    destination.target_sector_id,
                    destination.target_helicity_id_or_sentinel,
                )
        }) {
            if active {
                visit(group.expect("active group"), re, im)?;
            }
            active = false;
            group = None;
        }
        group.get_or_insert(destination);
        let pattern = mapped_destination_pattern(destination_patterns, pattern_map, destination.id)
            .ok_or_else(|| RusticolError::integrity("destination has no pattern"))?;
        let sign = signs.get(pattern as usize).copied().unwrap_or(0.0);
        if sign == 0.0 {
            continue;
        }
        let (real, imaginary) = (
            &amplitude.real[..point_count],
            &amplitude.imaginary[..point_count],
        );
        match (active, points) {
            (true, None) => {
                for point in 0..point_count {
                    re[point] = sign.mul_add(real[point], re[point]);
                    im[point] = sign.mul_add(imaginary[point], im[point]);
                }
            }
            (false, None) => {
                for point in 0..point_count {
                    re[point] = sign * real[point];
                    im[point] = sign * imaginary[point];
                }
            }
            (true, Some(points)) => {
                for point in points.iter().map(|point| *point as usize) {
                    re[point] = sign.mul_add(real[point], re[point]);
                    im[point] = sign.mul_add(imaginary[point], im[point]);
                }
            }
            (false, Some(points)) => {
                for point in points.iter().map(|point| *point as usize) {
                    re[point] = sign * real[point];
                    im[point] = sign * imaginary[point];
                }
            }
        }
        active = true;
    }
    if active {
        visit(group.expect("active group"), re, im)?;
    }
    Ok(())
}

/// Pattern of a representative destination in a flow replayed with `pattern_map`.
#[inline(always)]
fn mapped_destination_pattern(
    destination_patterns: &[u32],
    pattern_map: Option<&[u32]>,
    destination: u32,
) -> Option<u32> {
    let pattern = *destination_patterns.get(destination as usize)?;
    match pattern_map {
        Some(map) => map.get(pattern as usize).copied(),
        None => Some(pattern),
    }
}

/// Visit LC amplitudes per destination, or per pattern-combined group.
#[inline(always)]
fn visit_lc_amplitudes<'a>(
    patterns: Option<&mut PatternSelection>,
    pattern_map: Option<&[u32]>,
    amplitudes: impl Iterator<Item = RusticolResult<DirectRecurrenceAmplitudeView<'a>>>,
    point_count: usize,
    mut visit: impl FnMut(&DirectAmplitudeDestinationDescriptor, &[f64], &[f64]) -> RusticolResult<()>,
) -> RusticolResult<()> {
    if let Some(patterns) = patterns {
        return patterns.visit(pattern_map, amplitudes, point_count, visit);
    }
    for amplitude in amplitudes {
        let amplitude = amplitude?;
        visit(amplitude.destination, amplitude.real, amplitude.imaginary)?;
    }
    Ok(())
}

pub(super) struct RecurrencePersistedHelicitySelectorRuntime {
    plan: DirectRecurrencePlan,
    dispatch: DirectHelicityDispatch,
    executor: PersistedHelicityFamilyExecutorV1<NativeOnTheFlyPreparedExecutorResolver>,
    resolved_helicity_by_physics: Box<[u32]>,
    primary_color_view: Option<PrimaryLocalColorViewV1>,
    /// Pattern-resolved (flavour-union) companion: per-owner pattern groups, the
    /// member-load signs and the combine scratch.
    patterns: Option<PatternSelection>,
    /// Pairing-catalogue digest from the manifest, checked against the member tables.
    pairing_catalog_sha256: Option<String>,
    /// Per external slot, whether this plan's sources may cross (set at load).
    pub(super) slot_crossings: Option<Box<[super::NativeSlotCrossing]>>,
    /// Resolved helicities of runnable physics helicities (lazy, from physics).
    live_resolved: Option<Box<[bool]>>,
    /// Point cap of whole-plan tiles: the companion's own cache tile.
    whole_plan_tile_cap: usize,
    lanes: CompanionLaneScratch,
    stats: Option<Box<CompanionBatchStats>>,
    qed_closure_weights: Option<QedClosureFactorWeights>,
}

/// Pattern signs of a companion run: the companion's selected member (template:
/// every pattern +1), or one sign row per point (assignments).
#[derive(Clone, Copy)]
pub(super) enum CompanionSigns<'a> {
    Selected,
    PerPoint(&'a [&'a [f64]]),
}

struct PrimaryLocalColorViewV1 {
    auxiliary_destination_by_local_group: Box<[u32]>,
    local_group_by_primary_destination: Box<[u32]>,
    /// A sparse view (expanded primary storage with several helicity
    /// components, whose per-sector blocks need not be complete): the local
    /// colour matrix over the active owner sectors, the union of the primary's
    /// per-component entries, on auxiliary destinations.
    sparse_entries: Option<Box<[RuntimeColorContractionEntry]>>,
}

impl RecurrencePersistedHelicitySelectorRuntime {
    pub(super) fn new(
        plan: DirectRecurrencePlan,
        dispatch: DirectHelicityDispatch,
        resolver: NativeOnTheFlyPreparedExecutorResolver,
        direct_helicity_to_physics: Vec<usize>,
        physics_helicity_count: usize,
    ) -> RusticolResult<Self> {
        if plan.strategy() != RecurrenceStrategy::AllFlowUnion {
            return Err(RusticolError::integrity(
                "persisted recurrence helicity selector is not all-flow-union",
            ));
        }
        dispatch.validate_for_plan(&plan)?;
        if direct_helicity_to_physics.len() != plan.resolved_helicities().len() {
            return Err(RusticolError::integrity(
                "persisted selector helicity mapping does not cover its auxiliary plan",
            ));
        }
        let mut resolved_helicity_by_physics = vec![DIRECT_NONE_U32; physics_helicity_count];
        for (resolved_helicity_id, physics_helicity_id) in
            direct_helicity_to_physics.into_iter().enumerate()
        {
            let slot = resolved_helicity_by_physics
                .get_mut(physics_helicity_id)
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "persisted selector helicity maps outside the public physics axis",
                    )
                })?;
            if *slot != DIRECT_NONE_U32 {
                return Err(RusticolError::integrity(
                    "persisted selector helicity mapping repeats a public helicity",
                ));
            }
            *slot = u32::try_from(resolved_helicity_id).map_err(|_| {
                RusticolError::artifact("persisted selector resolved helicity exceeds u32")
            })?;
        }
        if resolved_helicity_by_physics.contains(&DIRECT_NONE_U32) {
            return Err(RusticolError::integrity(
                "persisted selector does not cover the complete public helicity axis",
            ));
        }
        let patterns = PatternSelection::for_plan(&plan)?;
        if let Some(patterns) = &patterns {
            // One group per owner sector, each pattern at most once in it.
            let mut seen = BTreeSet::new();
            for (destination, (&group, &pattern)) in plan.amplitude_destinations().iter().zip(
                patterns
                    .group_by_destination
                    .iter()
                    .zip(&patterns.destination_patterns),
            ) {
                if destination.target_helicity_id_or_sentinel != DIRECT_NONE_U32
                    || !seen.insert((group, pattern))
                {
                    return Err(RusticolError::integrity(
                        "pattern-resolved companion destinations must be distinct patterns per owner sector",
                    ));
                }
            }
        }
        let mut executor = PersistedHelicityFamilyExecutorV1::new(resolver);
        // Read per runtime load so one process can A/B both modes.
        executor.set_whole_plan_enabled(
            std::env::var_os("RUSTICOL_COMPANION_HELICITY_BATCH").is_none_or(|value| value != "0"),
        );
        let whole_plan_tile_cap = selector_only::companion_point_tile_size(&plan)?;
        let stats = CompanionBatchStats::from_env(plan.runtime_layout_digest().to_string());
        Ok(Self {
            plan,
            dispatch,
            executor,
            resolved_helicity_by_physics: resolved_helicity_by_physics.into_boxed_slice(),
            primary_color_view: None,
            patterns,
            pairing_catalog_sha256: None,
            slot_crossings: None,
            live_resolved: None,
            whole_plan_tile_cap,
            lanes: CompanionLaneScratch::default(),
            stats,
            qed_closure_weights: None,
        })
    }

    pub(super) const fn is_pattern_resolved(&self) -> bool {
        self.patterns.is_some()
    }

    pub(super) fn pattern_count(&self) -> Option<usize> {
        self.patterns.as_ref().map(PatternSelection::pattern_count)
    }

    pub(super) fn pairing_catalog_sha256(&self) -> Option<&str> {
        self.pairing_catalog_sha256.as_deref()
    }

    /// Bind the manifest's pattern resolution: present exactly for a
    /// pattern-resolved plan, with its pattern count.
    pub(super) fn attach_pattern_resolution(
        &mut self,
        resolution: Option<(u32, &str)>,
    ) -> RusticolResult<()> {
        match (self.pattern_count(), resolution) {
            (None, None) => Ok(()),
            (Some(count), Some((expected, digest))) if count == expected as usize => {
                self.pairing_catalog_sha256 = Some(digest.to_owned());
                Ok(())
            }
            _ => Err(RusticolError::integrity(
                "helicity-selector companion pattern resolution disagrees with its plan",
            )),
        }
    }

    /// Restrict a pattern-resolved companion to one flavour-union member.
    pub(super) fn select_flavour_union_patterns(
        &mut self,
        patterns: &[u32],
        signs: &[i32],
    ) -> RusticolResult<()> {
        self.patterns
            .as_mut()
            .ok_or_else(|| {
                RusticolError::compatibility(
                    "flavour-union members need a pattern-resolved helicity-selector companion",
                )
            })?
            .select(patterns, signs)
    }

    /// `selector_local`: the selector-only lane's own contraction, which keeps
    /// certified zero colour flows as owners (their amplitudes are zero).
    fn bind_primary_color_view(
        &mut self,
        contraction: &RecurrenceColorContraction,
        selector_local: bool,
    ) -> RusticolResult<()> {
        if self.primary_color_view.is_some() {
            return Err(RusticolError::internal(
                "persisted selector primary color view was bound twice",
            ));
        }
        self.primary_color_view = Some(local_color_destination_map(
            contraction,
            self.plan.amplitude_destinations(),
            self.patterns
                .as_ref()
                .map(|patterns| (&*patterns.group_by_destination, patterns.group_count)),
            !selector_local,
        )?);
        Ok(())
    }

    #[inline(always)]
    fn resolved_helicity_id(&self, physics_helicity_id: usize) -> RusticolResult<u32> {
        self.resolved_helicity_by_physics
            .get(physics_helicity_id)
            .copied()
            .ok_or_else(|| {
                RusticolError::integrity(
                    "persisted selector public helicity is outside its resolved map",
                )
            })
    }

    fn clear(&mut self) -> RusticolResult<()> {
        self.executor.clear_families()
    }

    fn cache_census(&self) -> PersistedHelicityFamilyCacheCensusV1 {
        self.executor.cache_census()
    }

    fn active_family_inspection_census(&self) -> Option<PersistedHelicityFamilyInspectionCensusV1> {
        self.executor.active_family_inspection_census()
    }
}

/// Primary view of [`local_color_destination_map`]: zero flows have no group.
#[cfg(test)]
fn primary_local_color_destination_map(
    contraction: &RecurrenceColorContraction,
    auxiliary_destinations: &[DirectAmplitudeDestinationDescriptor],
    pattern_groups: Option<(&[u32], usize)>,
) -> RusticolResult<PrimaryLocalColorViewV1> {
    local_color_destination_map(contraction, auxiliary_destinations, pattern_groups, true)
}

/// Local colour group -> companion destination, or -> combined pattern group
/// when `pattern_groups` (group per destination, group count) is given.
/// `zero_flows_have_no_group` is false for a selector-local view.
fn local_color_destination_map(
    contraction: &RecurrenceColorContraction,
    auxiliary_destinations: &[DirectAmplitudeDestinationDescriptor],
    pattern_groups: Option<(&[u32], usize)>,
    zero_flows_have_no_group: bool,
) -> RusticolResult<PrimaryLocalColorViewV1> {
    let has_rows = |destination: &DirectAmplitudeDestinationDescriptor| {
        !zero_flows_have_no_group || destination.closure_row_count != 0
    };
    // Expanded storage with several helicity components keeps only the
    // (sector, helicity) groups with diagrams: its view is sparse.
    let sparse = contraction.storage() == RecurrenceColorStorage::Expanded
        && contraction.component_count() > 1;
    let component_count = contraction.component_count() as usize;
    let local_group_count = match contraction.storage() {
        RecurrenceColorStorage::Expanded if sparse => contraction.active_sector_count(),
        RecurrenceColorStorage::Expanded => contraction.group_count() as usize,
        RecurrenceColorStorage::Repeated | RecurrenceColorStorage::ConvolutionKernels => {
            contraction.local_group_count() as usize
        }
    };
    // A certified zero colour flow keeps a selector destination without closure
    // rows and has no primary local group; patterns of one owner share its group.
    let nonzero_auxiliary_count = match pattern_groups {
        None => auxiliary_destinations
            .iter()
            .filter(|destination| has_rows(destination))
            .count(),
        Some((groups, _)) => groups
            .iter()
            .zip(auxiliary_destinations)
            .filter(|(_, destination)| has_rows(destination))
            .map(|(group, _)| *group)
            .collect::<BTreeSet<_>>()
            .len(),
    };
    if local_group_count == 0
        || component_count == 0
        || nonzero_auxiliary_count != local_group_count
        || pattern_groups.is_some_and(|(groups, _)| groups.len() != auxiliary_destinations.len())
    {
        return Err(RusticolError::integrity(
            "persisted selector physical destinations disagree with the primary local color domain",
        ));
    }

    let active_owner_sectors = contraction
        .owner_by_sector()
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(sector, owner)| (owner as usize == sector).then_some(sector))
        .collect::<Vec<_>>();
    if active_owner_sectors.len() != local_group_count {
        return Err(RusticolError::integrity(
            "primary local color groups do not match its canonical active owners",
        ));
    }
    let mut dense_rank_by_sector = vec![DIRECT_NONE_U32; contraction.owner_by_sector().len()];
    for (rank, sector) in active_owner_sectors.into_iter().enumerate() {
        dense_rank_by_sector[sector] = u32::try_from(rank)
            .map_err(|_| RusticolError::artifact("primary color owner rank exceeds u32"))?;
    }

    // Every physical owner sector has exactly one selector destination (or pattern
    // group); sectors with closure rows, ascending, take the primary's dense ranks.
    let sector_count = pattern_groups.map_or(auxiliary_destinations.len(), |(_, count)| count);
    let mut auxiliary_destination_by_sector: Vec<Option<(u32, bool)>> = vec![None; sector_count];
    for (index, destination) in auxiliary_destinations.iter().enumerate() {
        if destination.target_helicity_id_or_sentinel != DIRECT_NONE_U32 {
            return Err(RusticolError::integrity(
                "persisted selector auxiliary destination fixes a numerical helicity",
            ));
        }
        let slot = auxiliary_destination_by_sector
            .get_mut(destination.target_sector_id as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "persisted selector auxiliary destination has a non-dense physical sector",
                )
            })?;
        // Patterns of one owner share its (consecutive) combined group.
        let value = pattern_groups.map_or(destination.id, |(groups, _)| groups[index]);
        if slot.is_some_and(|(existing, _)| pattern_groups.is_none() || existing != value) {
            return Err(RusticolError::integrity(
                "persisted selector repeats an auxiliary physical sector",
            ));
        }
        // A pattern group has closure rows when any of its patterns has.
        let rows = has_rows(destination) || slot.is_some_and(|(_, rows)| rows);
        *slot = Some((value, rows));
    }
    if auxiliary_destination_by_sector.contains(&None) {
        return Err(RusticolError::integrity(
            "persisted selector does not cover every dense auxiliary physical sector",
        ));
    }
    let auxiliary_destination_by_rank = auxiliary_destination_by_sector
        .into_iter()
        .flatten()
        .filter(|&(_, rows)| rows)
        .map(|(value, _)| value)
        .collect::<Vec<_>>();

    if sparse {
        return sparse_primary_local_color_view(
            contraction,
            &dense_rank_by_sector,
            auxiliary_destination_by_rank,
        );
    }

    let ordered_groups = contraction.ordered_group_ids();
    let sectors = contraction.sector_by_group();
    let components = contraction.component_by_group();
    let destinations = contraction.destination_by_group();
    let mut auxiliary_destination_by_local_group = Vec::with_capacity(local_group_count);
    let mut local_group_by_primary_destination =
        vec![DIRECT_NONE_U32; contraction.destination_count() as usize];
    for local_group in 0..local_group_count {
        let mut owner_sector = None;
        for component in 0..component_count {
            let ordered_index = local_group
                .checked_mul(component_count)
                .and_then(|base| base.checked_add(component))
                .ok_or_else(|| RusticolError::artifact("primary local color index overflows"))?;
            let group_id = *ordered_groups
                .get(ordered_index)
                .ok_or_else(|| RusticolError::integrity("primary ordered color group is absent"))?
                as usize;
            let sector = *sectors.get(group_id).ok_or_else(|| {
                RusticolError::integrity("primary color group has no physical sector")
            })? as usize;
            if !components
                .get(group_id)
                .is_some_and(|&id| crate::narrow::is_index(id, component))
                || !contraction
                    .owner_by_sector()
                    .get(sector)
                    .is_some_and(|&id| crate::narrow::is_index(id, sector))
                || owner_sector.is_some_and(|expected| expected != sector)
            {
                return Err(RusticolError::integrity(
                    "primary local color block mixes components or non-owner sectors",
                ));
            }
            owner_sector = Some(sector);
            let primary_destination = *destinations.get(group_id).ok_or_else(|| {
                RusticolError::integrity("primary color group has no amplitude destination")
            })? as usize;
            let slot = local_group_by_primary_destination
                .get_mut(primary_destination)
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "primary color destination is outside its authenticated domain",
                    )
                })?;
            let local_group_u32 = u32::try_from(local_group)
                .map_err(|_| RusticolError::artifact("primary local color group exceeds u32"))?;
            if *slot != DIRECT_NONE_U32 && *slot != local_group_u32 {
                return Err(RusticolError::integrity(
                    "primary color destination maps to multiple local groups",
                ));
            }
            *slot = local_group_u32;
        }
        let owner_sector = owner_sector.expect("positive component count was validated");
        let dense_rank = *dense_rank_by_sector.get(owner_sector).ok_or_else(|| {
            RusticolError::integrity("primary color owner has no dense canonical rank")
        })?;
        if dense_rank == DIRECT_NONE_U32 {
            return Err(RusticolError::integrity(
                "primary color local group references an inactive owner",
            ));
        }
        auxiliary_destination_by_local_group
            .push(auxiliary_destination_by_rank[dense_rank as usize]);
    }
    Ok(PrimaryLocalColorViewV1 {
        auxiliary_destination_by_local_group: auxiliary_destination_by_local_group
            .into_boxed_slice(),
        local_group_by_primary_destination: local_group_by_primary_destination.into_boxed_slice(),
        sparse_entries: None,
    })
}

/// The local-colour view of an expanded primary reducer with several helicity
/// components whose per-sector blocks need not be complete (a colour flow that
/// vanishes for some helicities). Every group belongs to an active owner
/// sector, whose dense rank is its local group; every active owner has at
/// least one group. The colour matrix does not depend on the helicity, so the
/// local matrix is the union of the per-component entries keyed by sector pair
/// (orientation normalised, conjugated when swapped); entries for the same
/// pair in different components must agree exactly. The companion computes
/// every sector's amplitude at its runtime helicity itself.
fn sparse_primary_local_color_view(
    contraction: &RecurrenceColorContraction,
    dense_rank_by_sector: &[u32],
    auxiliary_destination_by_rank: Vec<u32>,
) -> RusticolResult<PrimaryLocalColorViewV1> {
    let sectors = contraction.sector_by_group();
    let components = contraction.component_by_group();
    let destinations = contraction.destination_by_group();
    let group_count = contraction.group_count() as usize;
    if sectors.len() != group_count
        || components.len() != group_count
        || destinations.len() != group_count
    {
        return Err(RusticolError::integrity(
            "sparse primary color view has inconsistent group tables",
        ));
    }
    let mut local_group_by_group = Vec::with_capacity(group_count);
    let mut covered = vec![false; auxiliary_destination_by_rank.len()];
    let mut local_group_by_primary_destination =
        vec![DIRECT_NONE_U32; contraction.destination_count() as usize];
    for group in 0..group_count {
        let sector = sectors[group] as usize;
        let rank = dense_rank_by_sector
            .get(sector)
            .copied()
            .filter(|&rank| rank != DIRECT_NONE_U32)
            .ok_or_else(|| {
                RusticolError::integrity("sparse primary color group belongs to no active owner")
            })?;
        if components[group] >= contraction.component_count() {
            return Err(RusticolError::integrity(
                "sparse primary color group has an out-of-range helicity component",
            ));
        }
        let slot = local_group_by_primary_destination
            .get_mut(destinations[group] as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "primary color destination is outside its authenticated domain",
                )
            })?;
        if *slot != DIRECT_NONE_U32 && *slot != rank {
            return Err(RusticolError::integrity(
                "primary color destination maps to multiple local groups",
            ));
        }
        *slot = rank;
        covered[rank as usize] = true;
        local_group_by_group.push(rank);
    }
    if covered.contains(&false) {
        return Err(RusticolError::integrity(
            "sparse primary color view has an active owner without a group",
        ));
    }
    let mut local_entries: BTreeMap<(u32, u32), (u64, u64)> = BTreeMap::new();
    for raw in contraction.entries() {
        let (left_group, right_group) = (raw.left_group_id as usize, raw.right_group_id as usize);
        if left_group >= group_count || right_group >= group_count {
            return Err(RusticolError::integrity(
                "sparse primary color entry references an absent group",
            ));
        }
        if components[left_group] != components[right_group] {
            return Err(RusticolError::integrity(
                "sparse primary color entry joins two helicity components",
            ));
        }
        let mut left = local_group_by_group[left_group];
        let mut right = local_group_by_group[right_group];
        let mut coefficient_re = raw.weight_re * raw.symmetry_factor;
        let mut coefficient_im = raw.weight_im * raw.symmetry_factor;
        if left > right {
            std::mem::swap(&mut left, &mut right);
            coefficient_im = -coefficient_im;
        }
        // Normalise signed zeros so that equal coefficients compare equal.
        coefficient_re += 0.0;
        coefficient_im += 0.0;
        let bits = (coefficient_re.to_bits(), coefficient_im.to_bits());
        match local_entries.insert((left, right), bits) {
            Some(previous) if previous != bits => {
                return Err(RusticolError::integrity(
                    "sparse primary color matrix differs between helicity components",
                ));
            }
            _ => {}
        }
    }
    let sparse_entries = local_entries
        .into_iter()
        .map(|((left, right), (re, im))| RuntimeColorContractionEntry {
            left_destination_id: auxiliary_destination_by_rank[left as usize],
            right_destination_id: auxiliary_destination_by_rank[right as usize],
            coefficient_re: f64::from_bits(re),
            coefficient_im: f64::from_bits(im),
        })
        .collect::<Vec<_>>();
    Ok(PrimaryLocalColorViewV1 {
        auxiliary_destination_by_local_group: auxiliary_destination_by_rank.into_boxed_slice(),
        local_group_by_primary_destination: local_group_by_primary_destination.into_boxed_slice(),
        sparse_entries: Some(sparse_entries.into_boxed_slice()),
    })
}

pub(super) struct ContractedReplayRoute {
    selector: DirectReplaySelectorPlan,
    destination_copies: Vec<(u32, u32)>,
}

// Boxing the contracted-color payload would add an indirection to every
// contracted recurrence tile; this enum is instantiated only once per runtime.
#[allow(clippy::large_enum_variant)]
pub(super) enum RecurrenceNativeSelectors {
    TopologyReplay {
        replay_selectors: Vec<DirectReplaySelectorPlan>,
        direct_helicity_to_physics: Vec<usize>,
    },
    AllFlowUnion {
        helicity_selectors_by_physics: Vec<Option<DirectUnionHelicitySelectorPlan>>,
        destination_by_public_flow: Vec<u32>,
    },
    ContractedColorUnion {
        contraction: RecurrenceColorContraction,
        destination_physics_helicity: Vec<usize>,
        replay_routes: Vec<ContractedReplayRoute>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CompanionSingletonSelection {
    StructuralZero,
    Runnable {
        physics_helicity_id: usize,
        resolved_helicity_id: u32,
    },
}

/// Borrowed LC selector and reduction state shared by topology replay and the
/// future compact on-the-fly lane.
///
/// Constructing this view is allocation-free. It deliberately exposes only
/// the public axes and orbit weights needed after an amplitude is computed;
/// an on-the-fly runtime can therefore provide the same backing slices/maps
/// without materializing a dense [`ProcessPhysicsV1`].
#[derive(Clone, Copy)]
pub(super) struct LcSelectorReductionView<'a> {
    helicities: &'a [crate::Helicity],
    color_components: &'a [crate::ColorComponent],
    helicity_index_by_id: &'a BTreeMap<String, usize>,
    color_index_by_id: &'a BTreeMap<String, usize>,
    helicity_members_by_representative: &'a [Vec<usize>],
}

impl<'a> LcSelectorReductionView<'a> {
    pub(super) const fn from_parts(
        helicities: &'a [crate::Helicity],
        color_components: &'a [crate::ColorComponent],
        helicity_index_by_id: &'a BTreeMap<String, usize>,
        color_index_by_id: &'a BTreeMap<String, usize>,
        helicity_members_by_representative: &'a [Vec<usize>],
    ) -> Self {
        Self {
            helicities,
            color_components,
            helicity_index_by_id,
            color_index_by_id,
            helicity_members_by_representative,
        }
    }

    fn validate_selector_ids(
        self,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<()> {
        if let Some(id) = selected_helicities.and_then(|ids| {
            ids.iter()
                .find(|id| !self.helicity_index_by_id.contains_key(*id))
        }) {
            return Err(RusticolError::selector(format!(
                "unknown resolved helicity id {id:?}"
            )));
        }
        if let Some(id) = selected_colors.and_then(|ids| {
            ids.iter()
                .find(|id| !self.color_index_by_id.contains_key(*id))
        }) {
            return Err(RusticolError::selector(format!(
                "unknown resolved color component id {id:?}"
            )));
        }
        Ok(())
    }

    fn selected_indices(
        available: &BTreeMap<String, usize>,
        ids: Option<&BTreeSet<String>>,
        kind: &str,
    ) -> RusticolResult<Vec<usize>> {
        let mut indices = if let Some(ids) = ids {
            ids.iter()
                .map(|id| {
                    available.get(id).copied().ok_or_else(|| {
                        RusticolError::selector(format!("unknown resolved {kind} id {id:?}"))
                    })
                })
                .collect::<RusticolResult<Vec<_>>>()?
        } else {
            (0..available.len()).collect()
        };
        indices.sort_unstable();
        Ok(indices)
    }

    fn selected_helicity_indices(
        self,
        ids: Option<&BTreeSet<String>>,
    ) -> RusticolResult<Vec<usize>> {
        Self::selected_indices(self.helicity_index_by_id, ids, "helicity")
    }

    fn selected_color_indices(self, ids: Option<&BTreeSet<String>>) -> RusticolResult<Vec<usize>> {
        Self::selected_indices(self.color_index_by_id, ids, "color component")
    }

    fn retain_selected_color_indices(
        self,
        ids: &BTreeSet<String>,
        indices: &mut Vec<usize>,
    ) -> RusticolResult<()> {
        indices.clear();
        indices.reserve(ids.len());
        for id in ids {
            indices.push(*self.color_index_by_id.get(id).ok_or_else(|| {
                RusticolError::selector(format!("unknown resolved color component id {id:?}"))
            })?);
        }
        indices.sort_unstable();
        Ok(())
    }

    #[inline(always)]
    fn helicity(self, index: usize) -> &'a crate::Helicity {
        &self.helicities[index]
    }

    #[inline(always)]
    fn color(self, index: usize) -> &'a crate::ColorComponent {
        &self.color_components[index]
    }

    #[inline(always)]
    fn color_is_computed(self, index: usize) -> bool {
        match self.color(index) {
            crate::ColorComponent::LcFlow(flow) => flow.computed,
            crate::ColorComponent::ContractedColor(_) => true,
        }
    }

    #[inline(always)]
    fn helicity_orbit_members(self, representative: usize) -> &'a [usize] {
        self.helicity_members_by_representative
            .get(representative)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    #[inline(always)]
    fn helicity_is_selected(self, selected: Option<&BTreeSet<String>>, index: usize) -> bool {
        selected.is_none_or(|ids| ids.contains(&self.helicity(index).id))
    }

    #[inline(always)]
    fn helicity_orbit_weight(
        self,
        selected: Option<&BTreeSet<String>>,
        representative_index: usize,
    ) -> f64 {
        self.helicity_orbit_members(representative_index)
            .iter()
            .copied()
            .filter(|index| self.helicity_is_selected(selected, *index))
            .map(|index| self.helicity(index).coefficient)
            .sum()
    }

    #[cfg(test)]
    #[inline(always)]
    fn color_is_selected(self, selected: Option<&BTreeSet<String>>, index: usize) -> bool {
        selected.is_none_or(|ids| ids.contains(self.color(index).id()))
    }
}

#[inline(always)]
fn visit_replay_color_indices(
    color_count: usize,
    selected: Option<&[usize]>,
    mut visit: impl FnMut(usize) -> RusticolResult<()>,
) -> RusticolResult<()> {
    if let Some(selected) = selected {
        for &color_index in selected {
            visit(color_index)?;
        }
    } else {
        for color_index in 0..color_count {
            visit(color_index)?;
        }
    }
    Ok(())
}

impl PhysicsRuntime {
    pub(super) fn lc_selector_reduction_view(&self) -> LcSelectorReductionView<'_> {
        LcSelectorReductionView::from_parts(
            &self.manifest.helicities,
            &self.manifest.color_components,
            &self.helicity_index_by_id,
            &self.color_index_by_id,
            &self.helicity_members_by_representative,
        )
    }
}

/// Apply the established LC diagonal reduction to one complex amplitude
/// stream. Both topology replay's split real/imaginary planes and the future
/// on-the-fly query-major output can provide their native storage through the
/// inlined accessor without copying or changing the reduction formula.
#[inline(always)]
pub(super) fn accumulate_lc_diagonal_amplitude(
    point_count: usize,
    weight: f64,
    mut value: impl FnMut(usize) -> (f64, f64),
    mut accumulate: impl FnMut(usize, f64),
) {
    for point in 0..point_count {
        let (real, imaginary) = value(point);
        accumulate(point, weight * real.mul_add(real, imaginary * imaginary));
    }
}

/// Initialize prepared complex parameters from authenticated defaults and the
/// mutable runtime projection shared by recurrence and on-the-fly execution.
/// Every fallible shape/index check completes before either destination plane
/// is modified.
pub(super) fn initialize_prepared_parameter_planes(
    defaults: &[crate::EagerComplex64],
    projection: &[PreparedParameterProjectionEntry],
    runtime_values: &[f64],
    destination_re: &mut [f64],
    destination_im: &mut [f64],
) -> RusticolResult<()> {
    if destination_re.len() != defaults.len() || destination_im.len() != defaults.len() {
        return Err(RusticolError::integrity(
            "prepared parameter workspace has the wrong size",
        ));
    }
    for entry in projection {
        if entry.prepared_slot >= defaults.len()
            || entry.runtime_slot >= runtime_values.len()
            || entry.component > 1
        {
            return Err(RusticolError::integrity(
                "runtime parameter projection is outside its prepared layout",
            ));
        }
    }
    for ((real, imaginary), default) in destination_re
        .iter_mut()
        .zip(destination_im.iter_mut())
        .zip(defaults)
    {
        *real = default.re;
        *imaginary = default.im;
    }
    for entry in projection {
        let value = runtime_values[entry.runtime_slot];
        if entry.component == 0 {
            destination_re[entry.prepared_slot] = value;
        } else {
            destination_im[entry.prepared_slot] = value;
        }
    }
    Ok(())
}

pub(super) fn projected_prepared_parameter_values(
    defaults: &[crate::EagerComplex64],
    projection: &[PreparedParameterProjectionEntry],
    runtime_values: &[f64],
) -> RusticolResult<Vec<(f64, f64)>> {
    let mut real = vec![0.0; defaults.len()];
    let mut imaginary = vec![0.0; defaults.len()];
    initialize_prepared_parameter_planes(
        defaults,
        projection,
        runtime_values,
        &mut real,
        &mut imaginary,
    )?;
    Ok(real.into_iter().zip(imaginary).collect())
}

/// Existing point-major resolved-output placement shared by recurrence and
/// on-the-fly LC execution. The selected axis order remains
/// `[point][helicity][color]` without requiring a persisted dense flow table.
#[derive(Clone, Copy, Debug)]
pub(super) struct LcResolvedOutputLayout {
    point_count: usize,
    helicity_count: usize,
    color_count: usize,
}

impl LcResolvedOutputLayout {
    pub(super) fn new(
        point_count: usize,
        helicity_count: usize,
        color_count: usize,
    ) -> RusticolResult<Self> {
        if point_count == 0 || helicity_count == 0 || color_count == 0 {
            return Err(RusticolError::invalid_argument(
                "resolved LC output shape is empty",
            ));
        }
        let layout = Self {
            point_count,
            helicity_count,
            color_count,
        };
        layout.output_len()?;
        Ok(layout)
    }

    pub(super) fn output_len(self) -> RusticolResult<usize> {
        self.point_count
            .checked_mul(self.helicity_count)
            .and_then(|count| count.checked_mul(self.color_count))
            .ok_or_else(|| RusticolError::invalid_argument("resolved LC output shape overflows"))
    }

    #[inline(always)]
    pub(super) fn index(
        self,
        point: usize,
        helicity: usize,
        color: usize,
    ) -> RusticolResult<usize> {
        if point >= self.point_count || helicity >= self.helicity_count || color >= self.color_count
        {
            return Err(RusticolError::integrity(
                "resolved LC output coordinate is outside its selected axes",
            ));
        }
        point
            .checked_mul(self.helicity_count)
            .and_then(|base| base.checked_add(helicity))
            .and_then(|base| base.checked_mul(self.color_count))
            .and_then(|base| base.checked_add(color))
            .ok_or_else(|| RusticolError::invalid_argument("resolved LC output index overflows"))
    }
}

impl RecurrenceNativeRuntime {
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(target_vendor = "apple", unsafe(link_section = crate::rcl_load_section!()))]
    #[cfg_attr(target_vendor = "apple", inline(never))]
    pub(super) fn new(
        plan: DirectRecurrencePlan,
        executors: DirectExecutorCatalog,
        backend_owner: NativeRecurrenceDirectExecutorOwners,
        parameter_defaults: Vec<crate::EagerComplex64>,
        parameter_projection: Vec<PreparedParameterProjectionEntry>,
        public_flow_ids: Vec<u32>,
        direct_helicity_to_physics: Vec<usize>,
        color_contraction: Option<RecurrenceColorContraction>,
        mut helicity_selector_companion: Option<RecurrencePersistedHelicitySelectorRuntime>,
    ) -> RusticolResult<Self> {
        let parameter_count = usize::try_from(plan.parameter_value_count())
            .map_err(|_| RusticolError::artifact("recurrence parameter count exceeds usize"))?;
        if parameter_defaults.len() != parameter_count {
            return Err(RusticolError::integrity(format!(
                "recurrence prepared defaults have length {}, expected {parameter_count}",
                parameter_defaults.len()
            )));
        }
        for entry in &parameter_projection {
            if entry.prepared_slot >= parameter_count || entry.component > 1 {
                return Err(RusticolError::artifact(
                    "recurrence parameter projection is outside the prepared layout",
                ));
            }
        }
        if direct_helicity_to_physics.len() != plan.resolved_helicities().len() {
            return Err(RusticolError::integrity(
                "recurrence resolved-helicity mapping does not cover the direct plan",
            ));
        }
        let backend_name = backend_owner.summary().backend.clone();
        let strategy = plan.strategy();
        let pattern_selection = PatternSelection::for_plan(&plan)?;
        refuse_main_lane_pattern_resolved_all_flow(strategy, pattern_selection.is_some())?;
        let order_catalog = AmplitudeOrderCatalog::from_plan(plan.amplitude_orders())?;
        let has_color_contraction = color_contraction.is_some();
        if public_flow_ids.is_empty() && strategy != RecurrenceStrategy::ContractedColorUnion {
            return Err(RusticolError::integrity(
                "recurrence public color-flow mapping is empty",
            ));
        }
        let scheduler = match strategy {
            RecurrenceStrategy::TopologyReplay | RecurrenceStrategy::ContractedColorUnion => {
                DirectRecurrenceExecutionRuntime::new(plan, executors, 4)?
            }
            RecurrenceStrategy::AllFlowUnion => {
                let dispatch = backend_owner.union_source_dispatch()?;
                DirectRecurrenceExecutionRuntime::new_with_union_source_dispatch(
                    plan, executors, 4, dispatch,
                )?
            }
        };
        let point_tile_capacity = scheduler.point_tile_size() as usize;
        let mut effective_point_tile_size = point_tile_capacity;
        let mut color_transform_scratch_len = 0usize;
        let mut symmetric_group_color_workspace = None;
        if let Some(contraction) = color_contraction.as_ref() {
            match contraction.runtime_reducer() {
                Some(RuntimeColorContractionReducer::Walsh(_)) => {
                    color_transform_scratch_len = usize::try_from(contraction.local_group_count())
                        .ok()
                        .and_then(|groups| groups.checked_mul(point_tile_capacity))
                        .ok_or_else(|| {
                            RusticolError::artifact(
                                "recurrence factorized color workspace overflows usize",
                            )
                        })?;
                }
                Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
                    (effective_point_tile_size, symmetric_group_color_workspace) =
                        lazy_symmetric_group_workspace_for_point_tile(
                            reducer,
                            point_tile_capacity,
                        )?;
                }
                None => {}
            }
        }
        let selectors = match strategy {
            RecurrenceStrategy::TopologyReplay => {
                let replay_selectors = public_flow_ids
                    .into_iter()
                    .map(|public_flow_id| scheduler.prepare_replay_selector(public_flow_id))
                    .collect::<RusticolResult<Vec<_>>>()?;
                validate_replay_destination_helicity_mappings(
                    scheduler.plan(),
                    &replay_selectors,
                    &direct_helicity_to_physics,
                )?;
                RecurrenceNativeSelectors::TopologyReplay {
                    replay_selectors,
                    direct_helicity_to_physics,
                }
            }
            RecurrenceStrategy::AllFlowUnion => {
                let physics_helicity_count = direct_helicity_to_physics
                    .iter()
                    .copied()
                    .max()
                    .and_then(|value| value.checked_add(1))
                    .ok_or_else(|| {
                        RusticolError::integrity(
                            "all-flow-union recurrence has no public helicities",
                        )
                    })?;
                let mut helicity_selectors_by_physics = vec![None; physics_helicity_count];
                for (direct_id, physics_id) in
                    direct_helicity_to_physics.iter().copied().enumerate()
                {
                    let selector = scheduler.prepare_union_helicity_selector(
                        u32::try_from(direct_id).map_err(|_| {
                            RusticolError::artifact("recurrence direct helicity ID exceeds u32")
                        })?,
                    )?;
                    if helicity_selectors_by_physics[physics_id]
                        .replace(selector)
                        .is_some()
                    {
                        return Err(RusticolError::integrity(
                            "all-flow-union recurrence repeats a public helicity",
                        ));
                    }
                }
                if helicity_selectors_by_physics.iter().any(Option::is_none) {
                    return Err(RusticolError::integrity(
                        "all-flow-union recurrence does not cover the public helicity axis",
                    ));
                }
                let destination_by_public_flow =
                    union_destination_ids(scheduler.plan(), &public_flow_ids)?;
                RecurrenceNativeSelectors::AllFlowUnion {
                    helicity_selectors_by_physics,
                    destination_by_public_flow,
                }
            }
            RecurrenceStrategy::ContractedColorUnion => {
                if !public_flow_ids.is_empty() {
                    return Err(RusticolError::integrity(
                        "contracted recurrence unexpectedly exposes public color flows",
                    ));
                }
                let contraction = color_contraction.ok_or_else(|| {
                    RusticolError::integrity(
                        "contracted recurrence has no color-contraction payload",
                    )
                })?;
                let destination_physics_helicity =
                    contracted_destination_helicity_map(&contraction, &direct_helicity_to_physics)?;
                let replay_routes = contracted_replay_routes(
                    &scheduler,
                    &contraction,
                    pattern_selection
                        .as_ref()
                        .map(|patterns| patterns.group_count),
                )?;
                RecurrenceNativeSelectors::ContractedColorUnion {
                    contraction,
                    destination_physics_helicity,
                    replay_routes,
                }
            }
        };
        if strategy != RecurrenceStrategy::ContractedColorUnion && has_color_contraction {
            return Err(RusticolError::integrity(
                "LC recurrence unexpectedly carries a color-contraction payload",
            ));
        }
        if helicity_selector_companion.is_some()
            && strategy != RecurrenceStrategy::ContractedColorUnion
        {
            return Err(RusticolError::integrity(
                "recurrence helicity-selector companion requires contracted-color-union",
            ));
        }
        if let Some(companion) = &mut helicity_selector_companion {
            if companion.plan.parameter_value_count() != scheduler.plan().parameter_value_count()
                || companion.plan.prepared_pack_digest() != scheduler.plan().prepared_pack_digest()
                || companion.plan.direct_template_catalog_digest()
                    != scheduler.plan().direct_template_catalog_digest()
            {
                return Err(RusticolError::integrity(
                    "persisted selector prepared-parameter layout disagrees with the primary recurrence plan",
                ));
            }
            let RecurrenceNativeSelectors::ContractedColorUnion { contraction, .. } = &selectors
            else {
                return Err(RusticolError::integrity(
                    "recurrence helicity-selector companion has no primary color contraction",
                ));
            };
            // A pattern-resolved companion shares the template's pairing catalogue.
            if companion.pattern_count()
                != pattern_selection
                    .as_ref()
                    .map(PatternSelection::pattern_count)
                && companion.is_pattern_resolved()
            {
                return Err(RusticolError::integrity(
                    "pattern-resolved companion disagrees with its template's pattern catalogue",
                ));
            }
            companion.bind_primary_color_view(contraction, false)?;
        }
        let external_source_count = usize::try_from(scheduler.plan().external_source_count())
            .map_err(|_| RusticolError::artifact("recurrence source count exceeds usize"))?;
        scheduler
            .point_tile_size()
            .try_into()
            .ok()
            .and_then(|points: usize| points.checked_mul(external_source_count))
            .and_then(|values| values.checked_mul(4))
            .ok_or_else(|| {
                RusticolError::artifact("recurrence external-momentum workspace overflows usize")
            })?;
        let mut external_momenta = Vec::new();
        ensure_external_momentum_workspace_capacity(
            &mut external_momenta,
            1,
            external_source_count,
            effective_point_tile_size,
        )?;
        // Replay routes and pattern sums both assemble the contracted domain in scratch.
        let contracted_replay_len = match &selectors {
            RecurrenceNativeSelectors::ContractedColorUnion {
                contraction,
                replay_routes,
                ..
            } if !replay_routes.is_empty() || pattern_selection.is_some() => {
                usize::try_from(contraction.destination_count())
                    .ok()
                    .and_then(|destinations| {
                        usize::try_from(scheduler.point_tile_size())
                            .ok()
                            .and_then(|points| destinations.checked_mul(points))
                    })
                    .ok_or_else(|| {
                        RusticolError::artifact(
                            "contracted replay amplitude workspace overflows usize",
                        )
                    })?
            }
            _ => 0,
        };

        Ok(Self {
            scheduler,
            _backend_owner: backend_owner,
            backend_name,
            selectors,
            parameter_defaults,
            parameter_projection,
            external_source_count,
            effective_point_tile_size,
            external_momenta,
            contracted_replay_re: vec![0.0; contracted_replay_len],
            contracted_replay_im: vec![0.0; contracted_replay_len],
            color_transform_re: vec![0.0; color_transform_scratch_len],
            color_transform_im: vec![0.0; color_transform_scratch_len],
            symmetric_group_color_workspace,
            replay_color_index_scratch: Vec::new(),
            selected_replay_cache: BTreeMap::new(),
            selected_replay_programs: BTreeMap::new(),
            selected_replay_builds: 0,
            helicity_selector_companion,
            order_catalog,
            order_state: None,
            pattern_selection,
            external_slot_crossings: Box::default(),
            qed_closure_weights: None,
        })
    }

    pub(super) fn external_slot_crossings(&self) -> &[super::NativeSlotCrossing] {
        &self.external_slot_crossings
    }

    pub(super) const fn is_pattern_resolved(&self) -> bool {
        self.pattern_selection.is_some()
    }

    /// Cached restricted replay restrictions (bounded by `SELECTED_REPLAY_CACHE_LIMIT`).
    pub(super) fn selected_replay_cache_len(&self) -> usize {
        self.selected_replay_cache.len()
    }

    /// Restricted replay plans built since loading.
    pub(super) const fn selected_replay_builds(&self) -> usize {
        self.selected_replay_builds
    }

    /// Selected sign per pattern of a pattern-resolved template.
    pub(super) fn pattern_signs(&self) -> Option<&[f64]> {
        self.pattern_selection.as_ref().map(PatternSelection::signs)
    }

    pub(super) fn pattern_count(&self) -> Option<usize> {
        self.pattern_selection
            .as_ref()
            .map(PatternSelection::pattern_count)
    }

    /// Evaluate signed pattern selections of a pattern-resolved template on
    /// one batch. `pattern_mask` restricts the program (it must cover every
    /// selection). Point `p` evaluates only its distinct selections
    /// `slots[offsets[p]..offsets[p + 1]]` (`point_selections`), each into its own
    /// entry of `output` (the CSR position): a total, or resolved values
    /// `[helicity][flow]` over the complete physical axes, accumulated exactly as
    /// a loaded member does. A value does not depend on the other points' selections.
    /// `compact_color` (resolved only): the one selected flow's manifest index; each
    /// entry then holds `[helicity]` of that flow, with the same bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_pattern_assignments_into(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
        pattern_mask: Option<u64>,
        signs: &[&[f64]],
        point_selections: (&[usize], &[usize]),
        resolved: bool,
        compact_color: Option<usize>,
        output: &mut [f64],
    ) -> RusticolResult<()> {
        if self.pattern_selection.is_none() {
            return Err(RusticolError::compatibility(
                "pattern assignments require a pattern-resolved template",
            ));
        }
        if batch.external_count() != self.external_source_count {
            return Err(RusticolError::invalid_argument(
                "recurrence input has the wrong external momentum count",
            ));
        }
        let (offsets, slots) = point_selections;
        if offsets.len() != batch.point_count() + 1
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&slots.len())
            || offsets.windows(2).any(|pair| pair[1] < pair[0])
            || slots.iter().any(|slot| *slot >= signs.len())
            || offsets.windows(2).any(|pair| {
                let own = &slots[pair[0]..pair[1]];
                own.iter()
                    .enumerate()
                    .any(|(index, slot)| own[..index].contains(slot))
            })
        {
            return Err(RusticolError::internal(
                "pattern assignments need one list of distinct selections per point",
            ));
        }
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        self.validate_global_selectors(&physics, selected_helicities, selected_colors)?;
        let reduction = physics.lc_selector_reduction_view();
        let helicity_count = reduction.helicities.len();
        let color_count = reduction.color_components.len();
        let compact = compact_color.filter(|_| resolved);
        let (block, helicity_stride) = match (resolved, compact) {
            (false, _) => (1, 0),
            (true, Some(_)) => (helicity_count, 1),
            (true, None) => (helicity_count * color_count, color_count),
        };
        if output.len() != slots.len() * block {
            return Err(RusticolError::internal(
                "pattern assignment output has the wrong length",
            ));
        }
        output.fill(0.0);
        if selected_helicities.is_some_and(BTreeSet::is_empty) {
            return Ok(());
        }
        self.prepare_parameters(common)?;
        let normalization_factor = common.normalization_factor;
        let mut color_indices = Vec::new();
        if let Some(selected) = selected_colors {
            reduction.retain_selected_color_indices(selected, &mut color_indices)?;
        } else {
            color_indices.extend(0..color_count);
        }
        if let Some(manifest) = compact
            && color_indices != [manifest]
        {
            return Err(RusticolError::internal(format!(
                "compact assignment block expects flow {manifest}, the lane selected {color_indices:?}"
            )));
        }
        // Per selection, the tile points requesting it and their output entries.
        let mut member_offsets = vec![0_usize; signs.len() + 1];
        let mut member_cursor = vec![0_usize; signs.len()];
        let mut member_points = Vec::<u32>::new();
        let mut member_entries = Vec::<usize>::new();
        for color_index in color_indices {
            if !reduction.color_is_computed(color_index) {
                continue;
            }
            let color_weight = reduction.color(color_index).coefficient();
            let selected_replay = self.selected_replay_color_plan(
                reduction,
                selected_helicities,
                pattern_mask,
                color_index,
            )?;
            let mut tile_start = 0usize;
            while tile_start < batch.point_count() {
                let tile_stop =
                    (tile_start + self.effective_point_tile_size()).min(batch.point_count());
                let point_count =
                    self.flatten_external_tile_view::<true>(batch.subview(tile_start, tile_stop)?)?;
                let input_len = self.external_tile_input_len(point_count)?;
                member_offsets.fill(0);
                for slot in &slots[offsets[tile_start]..offsets[tile_stop]] {
                    member_offsets[slot + 1] += 1;
                }
                for selection in 0..signs.len() {
                    member_offsets[selection + 1] += member_offsets[selection];
                    member_cursor[selection] = member_offsets[selection];
                }
                member_points.resize(offsets[tile_stop] - offsets[tile_start], 0);
                member_entries.resize(member_points.len(), 0);
                for point in tile_start..tile_stop {
                    for entry in offsets[point]..offsets[point + 1] {
                        let cursor = &mut member_cursor[slots[entry]];
                        member_points[*cursor] =
                            u32::try_from(point - tile_start).expect("tile points fit u32");
                        member_entries[*cursor] = entry;
                        *cursor += 1;
                    }
                }
                let RecurrenceNativeSelectors::TopologyReplay {
                    replay_selectors,
                    direct_helicity_to_physics,
                } = &self.selectors
                else {
                    return Err(RusticolError::internal(
                        "pattern assignments require topology replay",
                    ));
                };
                let replay_selector = replay_selectors.get(color_index).ok_or_else(|| {
                    RusticolError::integrity(
                        "recurrence replay selector is outside the public color axis",
                    )
                })?;
                let replay_selector = selected_replay.as_deref().unwrap_or(replay_selector);
                // Same executor flavour as the member path: unprofiled totals,
                // profiled resolved values.
                let direct_output = if resolved {
                    self.scheduler
                        .execute_replay_tile_from_external_planes::<true>(
                            replay_selector,
                            direct_point_count(point_count)?,
                            &self.external_momenta[..input_len],
                        )?
                } else {
                    self.scheduler
                        .execute_replay_tile_from_external_planes::<false>(
                            replay_selector,
                            direct_point_count(point_count)?,
                            &self.external_momenta[..input_len],
                        )?
                };
                let PatternSelection {
                    destination_patterns,
                    combined_re,
                    combined_im,
                    ..
                } = self
                    .pattern_selection
                    .as_mut()
                    .expect("pattern selection checked above");
                for (selection, signs) in signs.iter().enumerate() {
                    let members = member_offsets[selection]..member_offsets[selection + 1];
                    if members.is_empty() {
                        continue;
                    }
                    let points = &member_points[members.clone()];
                    let entries = &member_entries[members];
                    visit_pattern_groups(
                        destination_patterns,
                        replay_selector.pattern_map(),
                        signs,
                        combined_re,
                        combined_im,
                        direct_output.selected_amplitudes(),
                        point_count,
                        (points.len() != point_count).then_some(points),
                        |destination, real, imaginary| {
                            let helicity_index = replay_destination_physics_helicity(
                                replay_selector.helicity_map(),
                                direct_helicity_to_physics,
                                destination.target_helicity_id_or_sentinel,
                            )?;
                            let helicity = reduction.helicity(helicity_index);
                            if !helicity.computed
                                || helicity.structural_zero
                                || helicity.coefficient == 0.0
                            {
                                return Ok(());
                            }
                            let value = |member: usize| {
                                let point = points[member] as usize;
                                (real[point], imaginary[point])
                            };
                            if resolved {
                                for physical in reduction.helicity_orbit_members(helicity_index) {
                                    if !reduction
                                        .helicity_is_selected(selected_helicities, *physical)
                                    {
                                        continue;
                                    }
                                    let weight = reduction.helicity(*physical).coefficient
                                        * color_weight
                                        * normalization_factor;
                                    // Compact blocks drop the flow axis (stride 1, no offset).
                                    let column = physical * helicity_stride
                                        + if compact.is_some() { 0 } else { color_index };
                                    accumulate_lc_diagonal_amplitude(
                                        points.len(),
                                        weight,
                                        value,
                                        |member, value| {
                                            output[entries[member] * block + column] += value;
                                        },
                                    );
                                }
                            } else {
                                let helicity_weight = reduction
                                    .helicity_orbit_weight(selected_helicities, helicity_index);
                                if helicity_weight == 0.0 {
                                    return Ok(());
                                }
                                let weight = helicity_weight * color_weight * normalization_factor;
                                accumulate_lc_diagonal_amplitude(
                                    points.len(),
                                    weight,
                                    value,
                                    |member, value| output[entries[member]] += value,
                                );
                            }
                            Ok(())
                        },
                    )?;
                }
                tile_start = tile_stop;
            }
        }
        Ok(())
    }

    /// Whether pattern assignments contract colour (one program run serves every
    /// helicity, so callers need not split points by helicity).
    pub(super) fn is_contracted(&self) -> bool {
        matches!(
            self.selectors,
            RecurrenceNativeSelectors::ContractedColorUnion { .. }
        )
    }

    /// Contracted-colour form of [`Self::run_pattern_assignments_into`]: every tile runs
    /// the template once; each selection sums its patterns before the contraction.
    /// `helicity_by_point` (physical indices) keeps only each point's own helicity;
    /// `point_selections` (CSR offsets, selection indices) restricts each point's selections.
    pub(super) fn run_contracted_pattern_assignments_into(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: F64MomentumBatchView<'_>,
        helicity_by_point: Option<&[u32]>,
        point_selections: Option<(&[usize], &[usize])>,
        signs: &[&[f64]],
        resolved: bool,
        outputs: &mut [&mut [f64]],
    ) -> RusticolResult<()> {
        if self.pattern_selection.is_none() || !self.is_contracted() {
            return Err(RusticolError::compatibility(
                "contracted pattern assignments require a pattern-resolved contracted template",
            ));
        }
        if signs.len() != outputs.len() {
            return Err(RusticolError::internal(
                "pattern assignments need one output per selection",
            ));
        }
        if batch.external_count() != self.external_source_count {
            return Err(RusticolError::invalid_argument(
                "recurrence input has the wrong external momentum count",
            ));
        }
        if point_selections.is_some_and(|(offsets, slots)| {
            offsets.len() != batch.point_count() + 1
                || offsets.last() != Some(&slots.len())
                || slots.iter().any(|slot| *slot >= signs.len())
        }) {
            return Err(RusticolError::internal(
                "contracted pattern assignments need one selection list per point",
            ));
        }
        if helicity_by_point.is_some_and(|values| values.len() != batch.point_count()) {
            return Err(RusticolError::internal(
                "contracted pattern assignments need one helicity per point",
            ));
        }
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        let helicity_count = physics.manifest.helicities.len();
        let block = if resolved { helicity_count } else { 1 };
        for output in outputs.iter_mut() {
            if output.len() != batch.point_count() * block {
                return Err(RusticolError::internal(
                    "pattern assignment output has the wrong length",
                ));
            }
            output.fill(0.0);
        }
        self.prepare_parameters(common)?;
        let normalization_factor = common.normalization_factor;
        let mut tile_start = 0usize;
        while tile_start < batch.point_count() {
            let tile_stop =
                (tile_start + self.effective_point_tile_size()).min(batch.point_count());
            let point_count =
                self.flatten_external_tile_view::<true>(batch.subview(tile_start, tile_stop)?)?;
            let input_len = self.external_tile_input_len(point_count)?;
            self.ensure_primary_symmetric_group_color_workspace_for_capacity(point_count)?;
            let Self {
                scheduler,
                selectors:
                    RecurrenceNativeSelectors::ContractedColorUnion {
                        contraction,
                        destination_physics_helicity,
                        ..
                    },
                external_momenta,
                contracted_replay_re,
                contracted_replay_im,
                color_transform_re,
                color_transform_im,
                symmetric_group_color_workspace,
                pattern_selection: Some(patterns),
                ..
            } = self
            else {
                unreachable!("contracted pattern template checked above");
            };
            let point_stride = scheduler.point_tile_size() as usize;
            let direct_output = scheduler.execute_contracted_tile_from_external_planes::<false>(
                direct_point_count(point_count)?,
                &external_momenta[..input_len],
            )?;
            let requests = |point: usize| {
                point_selections.map(|(offsets, slots)| &slots[offsets[point]..offsets[point + 1]])
            };
            for (selection, (output, signs)) in outputs.iter_mut().zip(signs).enumerate() {
                // Only selections some point of this tile requested.
                if point_selections.is_some()
                    && !(tile_start..tile_stop)
                        .any(|point| requests(point).is_some_and(|own| own.contains(&selection)))
                {
                    continue;
                }
                let tile = combine_contracted_patterns(
                    &direct_output,
                    patterns,
                    signs,
                    point_stride,
                    contracted_replay_re,
                    contracted_replay_im,
                )?;
                contract_color_tile(
                    &tile,
                    contraction,
                    destination_physics_helicity,
                    &physics,
                    None,
                    normalization_factor,
                    color_transform_re,
                    color_transform_im,
                    symmetric_group_color_workspace.as_mut(),
                    |point, helicity, value| {
                        let global = tile_start + point;
                        if helicity_by_point
                            .is_some_and(|values| values[global] as usize != helicity)
                            || requests(global).is_some_and(|own| !own.contains(&selection))
                        {
                            return;
                        }
                        let index = if resolved {
                            global * helicity_count + helicity
                        } else {
                            global
                        };
                        output[index] += value;
                    },
                )?;
            }
            tile_start = tile_stop;
        }
        Ok(())
    }

    /// Restrict a pattern-resolved template (and its companion) to one member.
    pub(super) fn select_flavour_union_patterns(
        &mut self,
        patterns: &[u32],
        signs: &[i32],
    ) -> RusticolResult<()> {
        self.pattern_selection
            .as_mut()
            .ok_or_else(|| {
                RusticolError::artifact(
                    "flavour-union member patterns require a pattern-resolved recurrence template",
                )
            })?
            .select(patterns, signs)?;
        if let Some(companion) = self
            .helicity_selector_companion
            .as_mut()
            .filter(|companion| companion.is_pattern_resolved())
        {
            companion.select_flavour_union_patterns(patterns, signs)?;
        }
        Ok(())
    }

    pub(super) fn amplitude_order_catalog(&self) -> &AmplitudeOrderCatalog {
        &self.order_catalog
    }

    /// Totals and squared coupling-order partials from one recurrence pass.
    ///
    /// `partials` is point-major with one column per squared order of
    /// [`Self::amplitude_order_catalog`]. Totals are bitwise those of
    /// [`Self::run_f64_view_into_unprofiled`]: a single amplitude component
    /// delegates to it, and otherwise its tile paths run unchanged while the
    /// mixed-order closures are replayed into separate order slots.
    pub(super) fn run_order_partials_f64_view_into(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
        totals: &mut [f64],
        partials: &mut [f64],
    ) -> RusticolResult<()> {
        let squared_count = self.order_catalog.squared_orders().len();
        if totals.len() != batch.point_count()
            || Some(partials.len()) != batch.point_count().checked_mul(squared_count)
        {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence order output has lengths {} and {}, expected {} totals with {squared_count} squared orders each",
                totals.len(),
                partials.len(),
                batch.point_count(),
            )));
        }
        if self.order_catalog.is_single() {
            self.run_f64_view_into_unprofiled(
                common,
                batch,
                selected_helicities,
                selected_colors,
                totals,
            )?;
            partials.copy_from_slice(totals);
            return Ok(());
        }
        if batch.external_count() != self.external_source_count {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence input has {} external momenta, expected {}",
                batch.external_count(),
                self.external_source_count
            )));
        }
        let physics = common.physics.as_ref().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        self.validate_global_selectors(physics, selected_helicities, selected_colors)?;
        totals.fill(0.0);
        partials.fill(0.0);
        if selected_helicities.is_some_and(BTreeSet::is_empty) {
            return Ok(());
        }
        let companion =
            self.companion_singleton_selection(physics, selected_helicities, selected_colors)?;
        if companion == Some(CompanionSingletonSelection::StructuralZero) {
            return Ok(());
        }
        self.prepare_parameters(common)?;
        self.ensure_order_state()?;
        let physics = common.physics.as_ref().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        match &self.selectors {
            RecurrenceNativeSelectors::TopologyReplay { .. } => self
                .run_replay_view_into_unprofiled(
                    physics.lc_selector_reduction_view(),
                    common.normalization_factor,
                    batch,
                    selected_helicities,
                    selected_colors,
                    totals,
                    Some(partials),
                ),
            RecurrenceNativeSelectors::AllFlowUnion { .. } => self.run_union_view_into_unprofiled(
                physics,
                common.normalization_factor,
                batch,
                selected_helicities,
                selected_colors,
                totals,
                Some(partials),
            ),
            RecurrenceNativeSelectors::ContractedColorUnion { .. } => self
                .run_contracted_view_into_unprofiled(
                    physics,
                    common.normalization_factor,
                    batch,
                    selected_helicities,
                    selected_colors,
                    totals,
                    Some(partials),
                ),
        }?;
        if companion.is_some() {
            // The persisted single-helicity companion owns the totals path.
            self.run_f64_view_into_unprofiled(
                common,
                batch,
                selected_helicities,
                selected_colors,
                totals,
            )?;
        }
        Ok(())
    }

    fn ensure_order_state(&mut self) -> RusticolResult<()> {
        if self.order_state.is_some() {
            return Ok(());
        }
        let point_stride = self.scheduler.point_tile_size() as usize;
        let mut state =
            RecurrenceOrderState::new(DirectAmplitudeOrderSplit::new(self.scheduler.plan())?);
        if let RecurrenceNativeSelectors::ContractedColorUnion { contraction, .. } = &self.selectors
        {
            let parts = self.order_catalog.components().len();
            let plane_len = (contraction.destination_count() as usize)
                .checked_mul(point_stride)
                .and_then(|value| value.checked_mul(parts))
                .ok_or_else(|| {
                    RusticolError::artifact("order-resolved colour workspace overflows usize")
                })?;
            let transform_len = (contraction.local_group_count() as usize)
                .checked_mul(point_stride)
                .and_then(|value| value.checked_mul(parts))
                .ok_or_else(|| {
                    RusticolError::artifact("order-resolved colour workspace overflows usize")
                })?;
            state.components_re = vec![0.0; plane_len];
            state.components_im = vec![0.0; plane_len];
            state.transform_re = vec![0.0; transform_len];
            state.transform_im = vec![0.0; transform_len];
            if let Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) =
                contraction.runtime_reducer()
            {
                state.symmetric_pairs = Some(reducer.pair_workspace(
                    parts,
                    self.order_catalog.squared_orders().len(),
                    point_stride,
                )?);
            }
        }
        self.order_state = Some(state);
        Ok(())
    }

    pub(super) fn backend_name(&self) -> &str {
        &self.backend_name
    }

    pub(super) fn effective_point_tile_size(&self) -> usize {
        self.effective_point_tile_size
    }

    /// Test hook: helicity batching of the companion; false without one.
    #[cfg(test)]
    pub(super) fn set_companion_helicity_batching(
        &mut self,
        enabled: bool,
    ) -> RusticolResult<bool> {
        match &mut self.helicity_selector_companion {
            Some(companion) => companion.set_helicity_batching(enabled).map(|()| true),
            None => Ok(false),
        }
    }

    pub(super) fn clear_helicity_selector_companion(&mut self) -> RusticolResult<()> {
        if let Some(companion) = &mut self.helicity_selector_companion {
            companion.clear()?;
        }
        Ok(())
    }

    pub(super) fn helicity_selector_companion_state_census(
        &self,
        process_id: &str,
    ) -> RusticolResult<Option<serde_json::Value>> {
        let Some(companion) = &self.helicity_selector_companion else {
            return Ok(None);
        };
        let mut census = Self::persisted_helicity_selector_state_census(
            process_id,
            companion.cache_census(),
            companion.active_family_inspection_census(),
        );
        census["helicity_batching"] = companion.batching_census();
        Ok(Some(census))
    }

    fn persisted_helicity_selector_state_census(
        process_id: &str,
        cache: PersistedHelicityFamilyCacheCensusV1,
        active: Option<PersistedHelicityFamilyInspectionCensusV1>,
    ) -> serde_json::Value {
        let active_family_union_census = active.map(|census| {
            serde_json::json!({
                "basis": "shared-query-family-union-v1",
                "scope": "active-family-union",
                "query_count": census.query_count,
                "union_unique_current_count": census.union_unique_current_count,
                "union_unique_current_component_count": (
                    census.union_unique_current_component_count
                ),
                "union_source_rows": census.union_source_rows,
                "union_contribution_rows": census.union_contribution_rows,
                "union_finalization_rows": census.union_finalization_rows,
                "union_closure_rows": census.union_closure_rows,
                "union_amplitude_destination_count": (
                    census.union_amplitude_destination_count
                ),
                "union_source_executor_call_groups": (
                    census.union_source_executor_call_groups
                ),
                "union_contribution_executor_call_groups": (
                    census.union_contribution_executor_call_groups
                ),
                "union_finalization_executor_call_groups": (
                    census.union_finalization_executor_call_groups
                ),
                "union_closure_executor_call_groups": (
                    census.union_closure_executor_call_groups
                ),
            })
        });
        let retained_request_count = active.map_or(0, |census| census.query_count);
        let retained_amplitude_destination_count =
            active.map_or(0, |census| census.union_amplitude_destination_count);
        let retained_executor_handle_count = cache.retained_family_count;
        let semantic_executor_binding_count =
            active.map_or(0, |census| census.semantic_executor_binding_count);
        serde_json::json!({
            "kind": "rusticol-on-the-fly-runtime-state-census-v1",
            "process_id": process_id,
            "family_cache_policy": "last-family-only",
            "family_cache_limit": 1,
            "process_preparation_count": cache.retained_family_count,
            "retained_family_count": cache.retained_family_count,
            "pending_family_count": 0,
            "retained_selection_count": cache.retained_family_count,
            "retained_request_count": retained_request_count,
            "retained_amplitude_destination_count": retained_amplitude_destination_count,
            "retained_executor_handle_count": retained_executor_handle_count,
            "retained_query_local_trace_count": 0,
            "retained_embedded_lookup_key_count": 0,
            "semantic_executor_binding_count": semantic_executor_binding_count,
            "active_family_union_census": active_family_union_census,
        })
    }

    pub(super) fn validate_global_selectors(
        &self,
        physics: &PhysicsRuntime,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<()> {
        self.validate_public_axis_lengths(physics)?;
        if matches!(
            &self.selectors,
            RecurrenceNativeSelectors::TopologyReplay { .. }
        ) {
            physics
                .lc_selector_reduction_view()
                .validate_selector_ids(selected_helicities, selected_colors)?;
        } else {
            validate_recurrence_selector_ids(physics, selected_helicities, selected_colors)?;
        }
        if matches!(
            &self.selectors,
            RecurrenceNativeSelectors::ContractedColorUnion { .. }
        ) {
            reject_contracted_color_selector(selected_colors)?;
        }
        Ok(())
    }

    /// Classify the exact singleton selector served by the complete compact
    /// companion. `Some(false)` is an authenticated structural zero and must
    /// return without preparing either execution lane.
    fn companion_singleton_selection(
        &self,
        physics: &PhysicsRuntime,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<Option<CompanionSingletonSelection>> {
        // Only a pattern-resolved companion serves a pattern-resolved template
        // (with the member's signs); any other would sum every pattern.
        if self.helicity_selector_companion.is_none()
            || (self.pattern_selection.is_some() && !self.has_pattern_resolved_companion())
            || !matches!(
                &self.selectors,
                RecurrenceNativeSelectors::ContractedColorUnion { .. }
            )
            || selected_colors.is_some()
        {
            return Ok(None);
        }
        let Some(selected_helicities) = selected_helicities else {
            return Ok(None);
        };
        if selected_helicities.len() != 1 {
            return Ok(None);
        }
        let selected_id = selected_helicities
            .first()
            .expect("singleton helicity selector disappeared");
        let helicity_index = physics
            .helicity_index_by_id
            .get(selected_id)
            .copied()
            .ok_or_else(|| {
                RusticolError::selector(format!("unknown resolved helicity id {selected_id:?}"))
            })?;
        let helicity = &physics.manifest.helicities[helicity_index];
        if helicity.structural_zero || helicity.coefficient == 0.0 {
            return Ok(Some(CompanionSingletonSelection::StructuralZero));
        }
        let resolved_helicity_id = self
            .helicity_selector_companion
            .as_ref()
            .expect("classified recurrence companion disappeared")
            .resolved_helicity_id(helicity_index)?;
        Ok(Some(CompanionSingletonSelection::Runnable {
            physics_helicity_id: helicity_index,
            resolved_helicity_id,
        }))
    }

    fn prepare_persisted_companion_parameters(
        &mut self,
        common: &ExecutionRuntime,
    ) -> RusticolResult<()> {
        self.prepare_parameters(common)?;
        let companion = self
            .helicity_selector_companion
            .as_mut()
            .ok_or_else(|| RusticolError::internal("persisted helicity companion disappeared"))?;
        let (parameters_re, parameters_im) = self.scheduler.parameters_mut();
        companion
            .executor
            .set_parameter_planes(parameters_re, parameters_im)?;
        if let Some(rho) = common.qed_order_weight()? {
            if companion.qed_closure_weights.is_none() {
                companion.qed_closure_weights =
                    Some(QedClosureFactorWeights::for_plan(&companion.plan)?);
            }
            let weights = companion
                .qed_closure_weights
                .as_ref()
                .ok_or_else(|| RusticolError::internal("QED closure weights disappeared"))?;
            companion
                .executor
                .set_factor_overrides(weights.weighted_factors(rho))?;
        }
        Ok(())
    }

    fn companion_tile_parts(
        &mut self,
    ) -> RusticolResult<(
        &mut RecurrencePersistedHelicitySelectorRuntime,
        &RecurrenceColorContraction,
        CompanionTileScratch<'_>,
    )> {
        let Self {
            selectors: RecurrenceNativeSelectors::ContractedColorUnion { contraction, .. },
            external_source_count,
            effective_point_tile_size,
            external_momenta,
            color_transform_re,
            color_transform_im,
            symmetric_group_color_workspace,
            helicity_selector_companion: Some(companion),
            ..
        } = self
        else {
            return Err(RusticolError::internal(
                "persisted helicity companion lost its contracted recurrence lane",
            ));
        };
        Ok((
            companion,
            contraction,
            CompanionTileScratch {
                external_source_count: *external_source_count,
                point_tile_size: *effective_point_tile_size,
                external_momenta,
                color_transform_re,
                color_transform_im,
                symmetric_group_color_workspace,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_persisted_companion_view_into_unprofiled(
        &mut self,
        physics: &PhysicsRuntime,
        normalization_factor: f64,
        batch: F64MomentumBatchView<'_>,
        physics_helicity_id: usize,
        resolved_helicity_id: u32,
        output: &mut [f64],
    ) -> RusticolResult<()> {
        let (companion, contraction, scratch) = self.companion_tile_parts()?;
        run_companion_tiles_unprofiled(
            companion,
            contraction,
            scratch,
            physics,
            normalization_factor,
            batch,
            physics_helicity_id,
            resolved_helicity_id,
            CompanionSigns::Selected,
            output,
            None,
        )
    }

    /// Whether union assignments and member loads can run on the companion.
    pub(super) fn has_pattern_resolved_companion(&self) -> bool {
        self.helicity_selector_companion
            .as_ref()
            .is_some_and(RecurrencePersistedHelicitySelectorRuntime::is_pattern_resolved)
    }

    pub(super) fn companion_pairing_catalog_sha256(&self) -> Option<&str> {
        self.helicity_selector_companion
            .as_ref()
            .and_then(RecurrencePersistedHelicitySelectorRuntime::pairing_catalog_sha256)
    }

    /// Union assignment entries on the pattern-resolved companion, see
    /// [`run_companion_entries_into`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_companion_assignments_into(
        &mut self,
        common: &ExecutionRuntime,
        momenta: &[f64],
        points: &[usize],
        helicities: &[u32],
        signs: &[&[f64]],
        output: &mut [f64],
    ) -> RusticolResult<()> {
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        self.validate_public_axis_lengths(&physics)?;
        self.prepare_persisted_companion_parameters(common)?;
        let (companion, contraction, scratch) = self.companion_tile_parts()?;
        run_companion_entries_into(
            companion,
            contraction,
            scratch,
            &physics,
            common.normalization_factor,
            momenta,
            points,
            helicities,
            signs,
            output,
            None,
        )
    }

    /// Whether per-point helicities may run on the companion: the guard of
    /// [`Self::companion_singleton_selection`] without its selector.
    pub(super) fn companion_points_eligible(&self) -> bool {
        self.helicity_selector_companion.is_some()
            && (self.pattern_selection.is_none() || self.has_pattern_resolved_companion())
            && matches!(
                &self.selectors,
                RecurrenceNativeSelectors::ContractedColorUnion { .. }
            )
    }

    /// Totals of one physics helicity per point on the companion, one tile
    /// pass in point order (the per-point partitions' values and errors).
    pub(super) fn run_companion_points_view_into(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: F64MomentumBatchView<'_>,
        helicity_by_point: &[u32],
        output: &mut [f64],
    ) -> RusticolResult<()> {
        if output.len() != batch.point_count() || helicity_by_point.len() != batch.point_count() {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence output has length {}, expected {}",
                output.len(),
                batch.point_count()
            )));
        }
        if batch.external_count() != self.external_source_count {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence input has {} external momenta, expected {}",
                batch.external_count(),
                self.external_source_count
            )));
        }
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        self.validate_global_selectors(&physics, None, None)?;
        self.prepare_persisted_companion_parameters(common)?;
        let normalization_factor = common.normalization_factor;
        let (companion, contraction, scratch) = self.companion_tile_parts()?;
        run_companion_points_into(
            companion,
            contraction,
            scratch,
            &physics,
            normalization_factor,
            batch,
            None,
            helicity_by_point,
            CompanionSigns::Selected,
            CompanionRoute::Points,
            output,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_persisted_companion_profiled(
        &mut self,
        common: &ExecutionRuntime,
        physics: &PhysicsRuntime,
        batch: &[Vec<[f64; 4]>],
        physics_helicity_id: usize,
        resolved_helicity_id: u32,
        accumulate: impl FnMut(usize, f64),
    ) -> RusticolResult<RuntimeProfile> {
        let total_started = Instant::now();
        let parameter_started = Instant::now();
        self.prepare_persisted_companion_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let (companion, contraction, scratch) = self.companion_tile_parts()?;
        run_companion_tiles_profiled(
            companion,
            contraction,
            scratch,
            physics,
            common.normalization_factor,
            batch,
            physics_helicity_id,
            resolved_helicity_id,
            CompanionSigns::Selected,
            total_started,
            parameter_setup,
            accumulate,
            None,
        )
    }

    pub(super) fn run_f64(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
    ) -> RusticolResult<(Vec<f64>, RuntimeProfile)> {
        self.run_f64_with_global_selectors(common, batch, None, None)
    }

    /// Clock-free totals path used by the native f64 ABI.
    ///
    /// Momentum input and result storage remain borrowed throughout this
    /// call. Selector membership is tested against the authenticated public
    /// axes directly so a warmed evaluation does not allocate temporary
    /// index vectors.
    pub(super) fn run_f64_view_into_unprofiled(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
        output: &mut [f64],
    ) -> RusticolResult<()> {
        if output.len() != batch.point_count() {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence output has length {}, expected {}",
                output.len(),
                batch.point_count()
            )));
        }
        if batch.external_count() != self.external_source_count {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence input has {} external momenta, expected {}",
                batch.external_count(),
                self.external_source_count
            )));
        }
        let physics = common.physics.as_ref().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        self.validate_global_selectors(physics, selected_helicities, selected_colors)?;
        output.fill(0.0);
        if selected_helicities.is_some_and(BTreeSet::is_empty) {
            return Ok(());
        }
        if let Some(selection) =
            self.companion_singleton_selection(physics, selected_helicities, selected_colors)?
        {
            match selection {
                CompanionSingletonSelection::StructuralZero => return Ok(()),
                CompanionSingletonSelection::Runnable {
                    physics_helicity_id,
                    resolved_helicity_id,
                } => {
                    self.prepare_persisted_companion_parameters(common)?;
                    return self.run_persisted_companion_view_into_unprofiled(
                        physics,
                        common.normalization_factor,
                        batch,
                        physics_helicity_id,
                        resolved_helicity_id,
                        output,
                    );
                }
            }
        }
        self.prepare_parameters(common)?;

        match &self.selectors {
            RecurrenceNativeSelectors::TopologyReplay { .. } => self
                .run_replay_view_into_unprofiled(
                    physics.lc_selector_reduction_view(),
                    common.normalization_factor,
                    batch,
                    selected_helicities,
                    selected_colors,
                    output,
                    None,
                ),
            RecurrenceNativeSelectors::AllFlowUnion { .. } => self.run_union_view_into_unprofiled(
                physics,
                common.normalization_factor,
                batch,
                selected_helicities,
                selected_colors,
                output,
                None,
            ),
            RecurrenceNativeSelectors::ContractedColorUnion { .. } => self
                .run_contracted_view_into_unprofiled(
                    physics,
                    common.normalization_factor,
                    batch,
                    selected_helicities,
                    selected_colors,
                    output,
                    None,
                ),
        }
    }

    // The optional partials hook keeps one authenticated selector/reduction
    // path for totals and squared-order partials.
    #[allow(clippy::too_many_arguments)]
    fn run_replay_view_into_unprofiled(
        &mut self,
        reduction: LcSelectorReductionView<'_>,
        normalization_factor: f64,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
        output: &mut [f64],
        mut partials: Option<&mut [f64]>,
    ) -> RusticolResult<()> {
        let Some(selected_colors) = selected_colors else {
            return visit_replay_color_indices(
                reduction.color_components.len(),
                None,
                |color_index| {
                    self.run_replay_color_view_into_unprofiled(
                        reduction,
                        normalization_factor,
                        batch,
                        selected_helicities,
                        output,
                        partials.as_deref_mut(),
                        color_index,
                    )
                },
            );
        };

        let mut color_indices = std::mem::take(&mut self.replay_color_index_scratch);
        let result = (|| {
            reduction.retain_selected_color_indices(selected_colors, &mut color_indices)?;
            visit_replay_color_indices(
                reduction.color_components.len(),
                Some(&color_indices),
                |color_index| {
                    self.run_replay_color_view_into_unprofiled(
                        reduction,
                        normalization_factor,
                        batch,
                        selected_helicities,
                        output,
                        partials.as_deref_mut(),
                        color_index,
                    )
                },
            )
        })();
        self.replay_color_index_scratch = color_indices;
        result
    }

    /// Restrict work only when the caller restricts the physical helicity
    /// axis. The original helicity-summed selectors remain untouched. Plans
    /// are prepared once per requested subset/flow, outside the point loop,
    /// and retained across selector changes and intervening summed calls.
    fn selected_replay_color_plan(
        &mut self,
        reduction: LcSelectorReductionView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        pattern_mask: Option<u64>,
        color_index: usize,
    ) -> RusticolResult<Option<Arc<DirectReplaySelectorPlan>>> {
        // Selector IDs were validated at the public boundary. Spelling out the
        // complete axis is the same work as omitting it.
        let selected_helicities = selected_helicities
            .filter(|selected| selected.len() != reduction.helicity_index_by_id.len());
        if selected_helicities.is_none() && pattern_mask.is_none() {
            return Ok(None);
        }
        let restriction = (pattern_mask, selected_helicities.cloned());
        if let Some(plan) = self
            .selected_replay_cache
            .get(&restriction)
            .and_then(|plans| plans.get(&color_index))
        {
            return Ok(Some(Arc::clone(plan)));
        }
        let limit = SELECTED_REPLAY_CACHE_LIMIT
            .saturating_mul(reduction.helicity_index_by_id.len().saturating_add(1));
        if self.selected_replay_cache.len() >= limit
            && !self.selected_replay_cache.contains_key(&restriction)
        {
            // Bounded: restart rather than retain every requested restriction.
            self.selected_replay_cache.clear();
        }
        let RecurrenceNativeSelectors::TopologyReplay {
            replay_selectors,
            direct_helicity_to_physics,
        } = &self.selectors
        else {
            return Err(RusticolError::internal(
                "selected replay plan requires topology replay",
            ));
        };
        let selector = replay_selectors.get(color_index).ok_or_else(|| {
            RusticolError::integrity("recurrence replay selector is outside the public color axis")
        })?;
        let mut destinations = selected_replay_destination_ids(
            self.scheduler.plan().amplitude_destinations(),
            selector.representative_flow_id(),
            selector.helicity_map(),
            direct_helicity_to_physics,
            reduction,
            selected_helicities,
        )?;
        if let Some(mask) = pattern_mask {
            let patterns = &self
                .pattern_selection
                .as_ref()
                .ok_or_else(|| {
                    RusticolError::internal("pattern-restricted replay requires a template")
                })?
                .destination_patterns;
            let pattern_map = selector.pattern_map();
            destinations.retain(|id| {
                mapped_destination_pattern(patterns, pattern_map, *id)
                    .is_some_and(|pattern| pattern < 64 && mask & (1 << pattern) != 0)
            });
        }
        let program_key = (selector.representative_flow_id(), destinations);
        let program_limit = limit.saturating_mul(replay_selectors.len().max(1));
        if self.selected_replay_programs.len() >= program_limit
            && !self.selected_replay_programs.contains_key(&program_key)
        {
            self.selected_replay_programs.clear();
        }
        self.selected_replay_builds += 1;
        // Different public flows and physical aliases can select the same
        // representative currents. Share their dependency program instead
        // of retaining another copy for every flow/permutation.
        let selected = if let Some(program) = self.selected_replay_programs.get(&program_key) {
            Arc::new(
                self.scheduler
                    .prepare_replay_selector_with_destination_program(selector, program)?,
            )
        } else {
            let selected = Arc::new(
                self.scheduler
                    .prepare_replay_selector_for_destinations(selector, &program_key.1)?,
            );
            self.selected_replay_programs
                .insert(program_key, Arc::clone(&selected));
            selected
        };
        self.selected_replay_cache
            .entry(restriction)
            .or_default()
            .insert(color_index, Arc::clone(&selected));
        Ok(Some(selected))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn run_replay_color_view_into_unprofiled(
        &mut self,
        reduction: LcSelectorReductionView<'_>,
        normalization_factor: f64,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        output: &mut [f64],
        mut partials: Option<&mut [f64]>,
        color_index: usize,
    ) -> RusticolResult<()> {
        if !reduction.color_is_computed(color_index) {
            return Ok(());
        }
        if partials.is_some() && self.pattern_selection.is_some() {
            return Err(RusticolError::compatibility(
                "coupling-order partials are unavailable for pattern-resolved recurrence templates",
            ));
        }
        let color_weight = reduction.color(color_index).coefficient();
        let selected_replay = self.selected_replay_color_plan(
            reduction,
            selected_helicities,
            self.pattern_selection
                .as_ref()
                .and_then(PatternSelection::mask),
            color_index,
        )?;

        let mut tile_start = 0usize;
        while tile_start < batch.point_count() {
            let tile_stop =
                (tile_start + self.effective_point_tile_size()).min(batch.point_count());
            let point_count =
                self.flatten_external_tile_view::<true>(batch.subview(tile_start, tile_stop)?)?;
            let input_len = self.external_tile_input_len(point_count)?;
            let (replay_selector, direct_helicity_to_physics) = match &self.selectors {
                RecurrenceNativeSelectors::TopologyReplay {
                    replay_selectors,
                    direct_helicity_to_physics,
                } => (
                    replay_selectors.get(color_index).ok_or_else(|| {
                        RusticolError::integrity(
                            "recurrence replay selector is outside the public color axis",
                        )
                    })?,
                    direct_helicity_to_physics,
                ),
                RecurrenceNativeSelectors::AllFlowUnion { .. } => unreachable!(),
                RecurrenceNativeSelectors::ContractedColorUnion { .. } => unreachable!(),
            };
            let replay_selector = selected_replay.as_deref().unwrap_or(replay_selector);
            let direct_output = self
                .scheduler
                .execute_replay_tile_from_external_planes::<false>(
                    replay_selector,
                    direct_point_count(point_count)?,
                    &self.external_momenta[..input_len],
                )?;
            let mut order_weights = partials
                .is_some()
                .then(|| self.order_state.as_mut().map(|state| &mut state.lc_weights))
                .flatten();
            if let Some(weights) = order_weights.as_deref_mut() {
                weights.clear();
            }

            visit_lc_amplitudes(
                self.pattern_selection.as_mut(),
                replay_selector.pattern_map(),
                direct_output.selected_amplitudes(),
                point_count,
                |destination, real, imaginary| {
                    let helicity_index = replay_destination_physics_helicity(
                        replay_selector.helicity_map(),
                        direct_helicity_to_physics,
                        destination.target_helicity_id_or_sentinel,
                    )?;
                    let helicity = reduction.helicity(helicity_index);
                    if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0
                    {
                        return Ok(());
                    }
                    let helicity_weight =
                        reduction.helicity_orbit_weight(selected_helicities, helicity_index);
                    if helicity_weight == 0.0 {
                        return Ok(());
                    }
                    let weight = helicity_weight * color_weight * normalization_factor;
                    accumulate_lc_diagonal_amplitude(
                        point_count,
                        weight,
                        |point| (real[point], imaginary[point]),
                        |point, value| output[tile_start + point] += value,
                    );
                    if let Some(weights) = order_weights.as_deref_mut() {
                        weights.push((destination.id, weight));
                    }
                    Ok(())
                },
            )?;
            if let Some(partials) = partials.as_deref_mut() {
                let squared_count = self.order_catalog.squared_orders().len();
                accumulate_lc_order_partials(
                    &mut self.scheduler,
                    self.order_state.as_mut(),
                    &self.order_catalog,
                    Some(replay_selector),
                    point_count,
                    &mut partials[tile_start * squared_count..tile_stop * squared_count],
                )?;
            }
            tile_start = tile_stop;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_union_view_into_unprofiled(
        &mut self,
        physics: &PhysicsRuntime,
        normalization_factor: f64,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
        output: &mut [f64],
        mut partials: Option<&mut [f64]>,
    ) -> RusticolResult<()> {
        for helicity_index in 0..physics.manifest.helicities.len() {
            if !recurrence_helicity_is_selected(physics, selected_helicities, helicity_index) {
                continue;
            }
            let helicity = &physics.manifest.helicities[helicity_index];
            if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0 {
                continue;
            }
            let selector = self.union_helicity_selector(helicity_index)?;
            let mut tile_start = 0usize;
            while tile_start < batch.point_count() {
                let tile_stop =
                    (tile_start + self.effective_point_tile_size()).min(batch.point_count());
                let point_count =
                    self.flatten_external_tile_view::<true>(batch.subview(tile_start, tile_stop)?)?;
                let input_len = self.external_tile_input_len(point_count)?;
                let destination_by_public_flow = match &self.selectors {
                    RecurrenceNativeSelectors::AllFlowUnion {
                        destination_by_public_flow,
                        ..
                    } => destination_by_public_flow,
                    RecurrenceNativeSelectors::TopologyReplay { .. } => unreachable!(),
                    RecurrenceNativeSelectors::ContractedColorUnion { .. } => unreachable!(),
                };
                let direct_output = self
                    .scheduler
                    .execute_union_tile_from_external_planes::<false>(
                        &selector,
                        direct_point_count(point_count)?,
                        &self.external_momenta[..input_len],
                    )?;
                let mut order_weights = partials
                    .is_some()
                    .then(|| self.order_state.as_mut().map(|state| &mut state.lc_weights))
                    .flatten();
                if let Some(weights) = order_weights.as_deref_mut() {
                    weights.clear();
                }

                for color_index in 0..physics.manifest.color_components.len() {
                    if !physics.color_is_computed(color_index)
                        || !recurrence_color_is_selected(physics, selected_colors, color_index)
                    {
                        continue;
                    }
                    let destination_id =
                        *destination_by_public_flow.get(color_index).ok_or_else(|| {
                            RusticolError::integrity(
                                "all-flow-union color is outside retained public coverage",
                            )
                        })?;
                    let values_re =
                        direct_output
                            .destination_re(destination_id)
                            .ok_or_else(|| {
                                RusticolError::integrity(
                                    "all-flow-union amplitude destination is absent",
                                )
                            })?;
                    let values_im =
                        direct_output
                            .destination_im(destination_id)
                            .ok_or_else(|| {
                                RusticolError::integrity(
                                    "all-flow-union amplitude destination is absent",
                                )
                            })?;
                    let color_weight = physics.manifest.color_components[color_index].coefficient();
                    let weight = helicity.coefficient * color_weight * normalization_factor;
                    for point in 0..point_count {
                        output[tile_start + point] += weight
                            * values_re[point]
                                .mul_add(values_re[point], values_im[point] * values_im[point]);
                    }
                    if let Some(weights) = order_weights.as_deref_mut() {
                        weights.push((destination_id, weight));
                    }
                }
                if let Some(partials) = partials.as_deref_mut() {
                    let squared_count = self.order_catalog.squared_orders().len();
                    accumulate_lc_order_partials(
                        &mut self.scheduler,
                        self.order_state.as_mut(),
                        &self.order_catalog,
                        None,
                        point_count,
                        &mut partials[tile_start * squared_count..tile_stop * squared_count],
                    )?;
                }
                tile_start = tile_stop;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_contracted_view_into_unprofiled(
        &mut self,
        physics: &PhysicsRuntime,
        normalization_factor: f64,
        batch: F64MomentumBatchView<'_>,
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
        output: &mut [f64],
        mut partials: Option<&mut [f64]>,
    ) -> RusticolResult<()> {
        reject_contracted_color_selector(selected_colors)?;
        let mut tile_start = 0usize;
        while tile_start < batch.point_count() {
            let tile_stop =
                (tile_start + self.effective_point_tile_size()).min(batch.point_count());
            let point_count =
                self.flatten_external_tile_view::<true>(batch.subview(tile_start, tile_stop)?)?;
            let input_len = self.external_tile_input_len(point_count)?;
            let squared_count = self.order_catalog.squared_orders().len();
            self.execute_and_contract_contracted_tile(
                point_count,
                input_len,
                physics,
                selected_helicities,
                normalization_factor,
                false,
                partials.as_deref_mut().map(|partials| {
                    &mut partials[tile_start * squared_count..tile_stop * squared_count]
                }),
                |point, _helicity, value| output[tile_start + point] += value,
            )?;
            tile_start = tile_stop;
        }
        Ok(())
    }

    pub(super) fn run_f64_with_global_selectors(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<(Vec<f64>, RuntimeProfile)> {
        match &self.selectors {
            RecurrenceNativeSelectors::AllFlowUnion { .. } => {
                return self.run_union_f64_with_global_selectors(
                    common,
                    batch,
                    selected_helicities,
                    selected_colors,
                );
            }
            RecurrenceNativeSelectors::ContractedColorUnion { .. } => {
                return self.run_contracted_f64_with_global_selectors(
                    common,
                    batch,
                    selected_helicities,
                    selected_colors,
                );
            }
            RecurrenceNativeSelectors::TopologyReplay { .. } => {}
        }
        if batch.is_empty() {
            return Err(RusticolError::invalid_argument(
                "recurrence evaluation requires at least one point",
            ));
        }
        let total_started = Instant::now();
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        let reduction_view = physics.lc_selector_reduction_view();
        let helicity_indices = reduction_view.selected_helicity_indices(selected_helicities)?;
        let color_indices = reduction_view.selected_color_indices(selected_colors)?;
        self.validate_public_axes(&physics, &helicity_indices, &color_indices)?;

        let mut values = vec![0.0; batch.len()];
        let profile_before = DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner);
        let parameter_started = Instant::now();
        self.prepare_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let mut external_momentum_flatten = Duration::ZERO;
        let mut reduction = Duration::ZERO;

        for color_index in color_indices {
            if !reduction_view.color_is_computed(color_index) {
                continue;
            }
            let color_weight = reduction_view.color(color_index).coefficient();
            let selected_replay = self.selected_replay_color_plan(
                reduction_view,
                selected_helicities,
                self.pattern_selection
                    .as_ref()
                    .and_then(PatternSelection::mask),
                color_index,
            )?;
            let mut tile_start = 0usize;
            while tile_start < batch.len() {
                let tile_stop = (tile_start + self.effective_point_tile_size()).min(batch.len());
                let flatten_started = Instant::now();
                let point_count =
                    self.flatten_external_tile::<true>(&batch[tile_start..tile_stop])?;
                external_momentum_flatten += flatten_started.elapsed();
                let input_len = point_count
                    .checked_mul(self.external_source_count)
                    .and_then(|values| values.checked_mul(4))
                    .ok_or_else(|| {
                        RusticolError::invalid_argument(
                            "recurrence external-momentum tile length overflows",
                        )
                    })?;
                let (replay_selector, direct_helicity_to_physics) = match &self.selectors {
                    RecurrenceNativeSelectors::TopologyReplay {
                        replay_selectors,
                        direct_helicity_to_physics,
                    } => (
                        replay_selectors.get(color_index).ok_or_else(|| {
                            RusticolError::integrity(
                                "recurrence replay selector is outside the public color axis",
                            )
                        })?,
                        direct_helicity_to_physics,
                    ),
                    RecurrenceNativeSelectors::AllFlowUnion { .. } => unreachable!(),
                    RecurrenceNativeSelectors::ContractedColorUnion { .. } => unreachable!(),
                };
                let replay_selector = selected_replay.as_deref().unwrap_or(replay_selector);
                let output = self
                    .scheduler
                    .execute_replay_tile_from_external_planes::<true>(
                        replay_selector,
                        u32::try_from(point_count).map_err(|_| {
                            RusticolError::invalid_argument(
                                "recurrence point tile exceeds the native u32 ABI",
                            )
                        })?,
                        &self.external_momenta[..input_len],
                    )?;

                let reduction_started = Instant::now();
                visit_lc_amplitudes(
                    self.pattern_selection.as_mut(),
                    replay_selector.pattern_map(),
                    output.selected_amplitudes(),
                    point_count,
                    |destination, real, imaginary| {
                        let helicity_index = replay_destination_physics_helicity(
                            replay_selector.helicity_map(),
                            direct_helicity_to_physics,
                            destination.target_helicity_id_or_sentinel,
                        )?;
                        let helicity = reduction_view.helicity(helicity_index);
                        if !helicity.computed
                            || helicity.structural_zero
                            || helicity.coefficient == 0.0
                        {
                            return Ok(());
                        }
                        let helicity_weight = reduction_view
                            .helicity_orbit_weight(selected_helicities, helicity_index);
                        if helicity_weight == 0.0 {
                            return Ok(());
                        }
                        let weight = helicity_weight * color_weight * common.normalization_factor;
                        accumulate_lc_diagonal_amplitude(
                            point_count,
                            weight,
                            |point| (real[point], imaginary[point]),
                            |point, value| values[tile_start + point] += value,
                        );
                        Ok(())
                    },
                )?;
                reduction += reduction_started.elapsed();
                tile_start = tile_stop;
            }
        }

        Ok((
            values,
            direct_profile(
                total_started.elapsed(),
                parameter_setup,
                external_momentum_flatten,
                reduction,
                profile_before,
                DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner),
            ),
        ))
    }

    pub(super) fn run_resolved_f64(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<(ResolvedValues<f64>, RuntimeProfile)> {
        match &self.selectors {
            RecurrenceNativeSelectors::AllFlowUnion { .. } => {
                return self.run_union_resolved_f64(
                    common,
                    batch,
                    selected_helicities,
                    selected_colors,
                );
            }
            RecurrenceNativeSelectors::ContractedColorUnion { .. } => {
                return self.run_contracted_resolved_f64(
                    common,
                    batch,
                    selected_helicities,
                    selected_colors,
                );
            }
            RecurrenceNativeSelectors::TopologyReplay { .. } => {}
        }
        if batch.is_empty() {
            return Err(RusticolError::invalid_argument(
                "resolved recurrence evaluation requires at least one point",
            ));
        }
        let total_started = Instant::now();
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("resolved recurrence execution requires physics metadata")
        })?;
        let reduction_view = physics.lc_selector_reduction_view();
        let helicity_indices = reduction_view.selected_helicity_indices(selected_helicities)?;
        let color_indices = reduction_view.selected_color_indices(selected_colors)?;
        self.validate_public_axes(&physics, &helicity_indices, &color_indices)?;
        let output_layout =
            LcResolvedOutputLayout::new(batch.len(), helicity_indices.len(), color_indices.len())?;
        let mut values = vec![0.0; output_layout.output_len()?];
        let mut helicity_position = vec![None; reduction_view.helicities.len()];
        for (position, index) in helicity_indices.iter().copied().enumerate() {
            helicity_position[index] = Some(position);
        }

        let profile_before = DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner);
        let parameter_started = Instant::now();
        self.prepare_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let mut external_momentum_flatten = Duration::ZERO;
        let mut reduction = Duration::ZERO;

        for (color_position, color_index) in color_indices.iter().copied().enumerate() {
            if !reduction_view.color_is_computed(color_index) {
                continue;
            }
            let color_weight = reduction_view.color(color_index).coefficient();
            let selected_replay = self.selected_replay_color_plan(
                reduction_view,
                selected_helicities,
                self.pattern_selection
                    .as_ref()
                    .and_then(PatternSelection::mask),
                color_index,
            )?;
            let mut tile_start = 0usize;
            while tile_start < batch.len() {
                let tile_stop = (tile_start + self.effective_point_tile_size()).min(batch.len());
                let flatten_started = Instant::now();
                let point_count =
                    self.flatten_external_tile::<true>(&batch[tile_start..tile_stop])?;
                external_momentum_flatten += flatten_started.elapsed();
                let input_len = point_count
                    .checked_mul(self.external_source_count)
                    .and_then(|count| count.checked_mul(4))
                    .ok_or_else(|| {
                        RusticolError::invalid_argument(
                            "recurrence external-momentum tile length overflows",
                        )
                    })?;
                let (replay_selector, direct_helicity_to_physics) = match &self.selectors {
                    RecurrenceNativeSelectors::TopologyReplay {
                        replay_selectors,
                        direct_helicity_to_physics,
                    } => (
                        replay_selectors.get(color_index).ok_or_else(|| {
                            RusticolError::integrity(
                                "recurrence replay selector is outside the public color axis",
                            )
                        })?,
                        direct_helicity_to_physics,
                    ),
                    RecurrenceNativeSelectors::AllFlowUnion { .. } => unreachable!(),
                    RecurrenceNativeSelectors::ContractedColorUnion { .. } => unreachable!(),
                };
                let replay_selector = selected_replay.as_deref().unwrap_or(replay_selector);
                let output = self
                    .scheduler
                    .execute_replay_tile_from_external_planes::<true>(
                        replay_selector,
                        u32::try_from(point_count).map_err(|_| {
                            RusticolError::invalid_argument(
                                "recurrence point tile exceeds the native u32 ABI",
                            )
                        })?,
                        &self.external_momenta[..input_len],
                    )?;

                let reduction_started = Instant::now();
                visit_lc_amplitudes(
                    self.pattern_selection.as_mut(),
                    replay_selector.pattern_map(),
                    output.selected_amplitudes(),
                    point_count,
                    |destination, real, imaginary| {
                        let helicity_index = replay_destination_physics_helicity(
                            replay_selector.helicity_map(),
                            direct_helicity_to_physics,
                            destination.target_helicity_id_or_sentinel,
                        )?;
                        let helicity = reduction_view.helicity(helicity_index);
                        if !helicity.computed
                            || helicity.structural_zero
                            || helicity.coefficient == 0.0
                        {
                            return Ok(());
                        }
                        for physical_helicity in
                            reduction_view.helicity_orbit_members(helicity_index)
                        {
                            let Some(helicity_position) = helicity_position[*physical_helicity]
                            else {
                                continue;
                            };
                            let weight = reduction_view.helicity(*physical_helicity).coefficient
                                * color_weight
                                * common.normalization_factor;
                            accumulate_lc_diagonal_amplitude(
                                point_count,
                                weight,
                                |point| (real[point], imaginary[point]),
                                |point, value| {
                                    let target = output_layout
                                        .index(
                                            tile_start + point,
                                            helicity_position,
                                            color_position,
                                        )
                                        .expect("validated resolved LC coordinate");
                                    values[target] += value;
                                },
                            );
                        }
                        Ok(())
                    },
                )?;
                reduction += reduction_started.elapsed();
                tile_start = tile_stop;
            }
        }

        Ok((
            ResolvedValues {
                values,
                point_count: batch.len(),
                helicity_indices,
                color_indices,
            },
            direct_profile(
                total_started.elapsed(),
                parameter_setup,
                external_momentum_flatten,
                reduction,
                profile_before,
                DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner),
            ),
        ))
    }

    fn run_contracted_f64_with_global_selectors(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<(Vec<f64>, RuntimeProfile)> {
        if batch.is_empty() {
            return Err(RusticolError::invalid_argument(
                "recurrence evaluation requires at least one point",
            ));
        }
        reject_contracted_color_selector(selected_colors)?;
        let total_started = Instant::now();
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        let helicity_indices = physics.selected_helicity_indices(selected_helicities)?;
        self.validate_public_axes(&physics, &helicity_indices, &[0])?;
        let mut values = vec![0.0; batch.len()];
        if selected_helicities.is_some_and(BTreeSet::is_empty) {
            return Ok((values, RuntimeProfile::default()));
        }
        if let Some(selection) =
            self.companion_singleton_selection(&physics, selected_helicities, selected_colors)?
        {
            return match selection {
                CompanionSingletonSelection::StructuralZero => {
                    Ok((values, RuntimeProfile::default()))
                }
                CompanionSingletonSelection::Runnable {
                    physics_helicity_id,
                    resolved_helicity_id,
                } => {
                    let profile = self.run_persisted_companion_profiled(
                        common,
                        &physics,
                        batch,
                        physics_helicity_id,
                        resolved_helicity_id,
                        |point, value| values[point] += value,
                    )?;
                    Ok((values, profile))
                }
            };
        }
        let profile_before = DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner);
        let parameter_started = Instant::now();
        self.prepare_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let mut external_momentum_flatten = Duration::ZERO;
        let mut reduction = Duration::ZERO;

        let mut tile_start = 0usize;
        while tile_start < batch.len() {
            let tile_stop = (tile_start + self.effective_point_tile_size()).min(batch.len());
            let flatten_started = Instant::now();
            let point_count = self.flatten_external_tile::<true>(&batch[tile_start..tile_stop])?;
            external_momentum_flatten += flatten_started.elapsed();
            let input_len = self.external_tile_input_len(point_count)?;
            reduction += self.execute_and_contract_contracted_tile(
                point_count,
                input_len,
                &physics,
                selected_helicities,
                common.normalization_factor,
                true,
                None,
                |point, _helicity, value| values[tile_start + point] += value,
            )?;
            tile_start = tile_stop;
        }

        Ok((
            values,
            direct_profile(
                total_started.elapsed(),
                parameter_setup,
                external_momentum_flatten,
                reduction,
                profile_before,
                DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner),
            ),
        ))
    }

    fn run_contracted_resolved_f64(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<(ResolvedValues<f64>, RuntimeProfile)> {
        if batch.is_empty() {
            return Err(RusticolError::invalid_argument(
                "resolved recurrence evaluation requires at least one point",
            ));
        }
        reject_contracted_color_selector(selected_colors)?;
        let total_started = Instant::now();
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("resolved recurrence execution requires physics metadata")
        })?;
        let helicity_indices = physics.selected_helicity_indices(selected_helicities)?;
        self.validate_public_axes(&physics, &helicity_indices, &[0])?;
        let mut helicity_position = vec![None; physics.manifest.helicities.len()];
        for (position, index) in helicity_indices.iter().copied().enumerate() {
            helicity_position[index] = Some(position);
        }
        let component_count = helicity_indices.len();
        let mut values = vec![
            0.0;
            batch.len().checked_mul(component_count).ok_or_else(|| {
                RusticolError::invalid_argument("recurrence resolved output overflows")
            })?
        ];
        if selected_helicities.is_some_and(BTreeSet::is_empty) {
            return Ok((
                ResolvedValues {
                    values,
                    point_count: batch.len(),
                    helicity_indices,
                    color_indices: vec![0],
                },
                RuntimeProfile::default(),
            ));
        }
        if let Some(selection) =
            self.companion_singleton_selection(&physics, selected_helicities, selected_colors)?
        {
            let profile = match selection {
                CompanionSingletonSelection::StructuralZero => RuntimeProfile::default(),
                CompanionSingletonSelection::Runnable {
                    physics_helicity_id,
                    resolved_helicity_id,
                } => {
                    let position = helicity_position[physics_helicity_id]
                        .expect("singleton persisted helicity has no resolved output position");
                    self.run_persisted_companion_profiled(
                        common,
                        &physics,
                        batch,
                        physics_helicity_id,
                        resolved_helicity_id,
                        |point, value| {
                            values[point * component_count + position] += value;
                        },
                    )?
                }
            };
            return Ok((
                ResolvedValues {
                    values,
                    point_count: batch.len(),
                    helicity_indices,
                    color_indices: vec![0],
                },
                profile,
            ));
        }
        let profile_before = DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner);
        let parameter_started = Instant::now();
        self.prepare_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let mut external_momentum_flatten = Duration::ZERO;
        let mut reduction = Duration::ZERO;

        let mut tile_start = 0usize;
        while tile_start < batch.len() {
            let tile_stop = (tile_start + self.effective_point_tile_size()).min(batch.len());
            let flatten_started = Instant::now();
            let point_count = self.flatten_external_tile::<true>(&batch[tile_start..tile_stop])?;
            external_momentum_flatten += flatten_started.elapsed();
            let input_len = self.external_tile_input_len(point_count)?;
            reduction += self.execute_and_contract_contracted_tile(
                point_count,
                input_len,
                &physics,
                selected_helicities,
                common.normalization_factor,
                true,
                None,
                |point, helicity, value| {
                    let position = helicity_position[helicity]
                        .expect("selected contracted helicity has a result position");
                    values[(tile_start + point) * component_count + position] += value;
                },
            )?;
            tile_start = tile_stop;
        }

        Ok((
            ResolvedValues {
                values,
                point_count: batch.len(),
                helicity_indices,
                color_indices: vec![0],
            },
            direct_profile(
                total_started.elapsed(),
                parameter_setup,
                external_momentum_flatten,
                reduction,
                profile_before,
                DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner),
            ),
        ))
    }

    fn run_union_f64_with_global_selectors(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<(Vec<f64>, RuntimeProfile)> {
        if batch.is_empty() {
            return Err(RusticolError::invalid_argument(
                "recurrence evaluation requires at least one point",
            ));
        }
        let total_started = Instant::now();
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("recurrence execution requires physics metadata")
        })?;
        let helicity_indices = physics.selected_helicity_indices(selected_helicities)?;
        let color_indices = physics.selected_color_indices(selected_colors)?;
        self.validate_public_axes(&physics, &helicity_indices, &color_indices)?;
        let color_destinations = color_indices
            .iter()
            .copied()
            .map(|color_index| Ok((color_index, self.union_destination_id(color_index)?)))
            .collect::<RusticolResult<Vec<_>>>()?;

        let mut values = vec![0.0; batch.len()];
        let profile_before = DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner);
        let parameter_started = Instant::now();
        self.prepare_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let mut external_momentum_flatten = Duration::ZERO;
        let mut reduction = Duration::ZERO;

        for helicity_index in helicity_indices {
            let helicity = &physics.manifest.helicities[helicity_index];
            if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0 {
                continue;
            }
            let selector = self.union_helicity_selector(helicity_index)?;
            let mut tile_start = 0usize;
            while tile_start < batch.len() {
                let tile_stop = (tile_start + self.effective_point_tile_size()).min(batch.len());
                let flatten_started = Instant::now();
                let point_count =
                    self.flatten_external_tile::<true>(&batch[tile_start..tile_stop])?;
                external_momentum_flatten += flatten_started.elapsed();
                let input_len = point_count
                    .checked_mul(self.external_source_count)
                    .and_then(|count| count.checked_mul(4))
                    .ok_or_else(|| {
                        RusticolError::invalid_argument(
                            "recurrence external-momentum tile length overflows",
                        )
                    })?;
                let output = self
                    .scheduler
                    .execute_union_tile_from_external_planes::<true>(
                        &selector,
                        u32::try_from(point_count).map_err(|_| {
                            RusticolError::invalid_argument(
                                "recurrence point tile exceeds the native u32 ABI",
                            )
                        })?,
                        &self.external_momenta[..input_len],
                    )?;

                let reduction_started = Instant::now();
                for (color_index, destination_id) in color_destinations.iter().copied() {
                    if !physics.color_is_computed(color_index) {
                        continue;
                    }
                    let values_re = output.destination_re(destination_id).ok_or_else(|| {
                        RusticolError::integrity("all-flow-union amplitude destination is absent")
                    })?;
                    let values_im = output.destination_im(destination_id).ok_or_else(|| {
                        RusticolError::integrity("all-flow-union amplitude destination is absent")
                    })?;
                    let color_weight = physics.manifest.color_components[color_index].coefficient();
                    let weight = helicity.coefficient * color_weight * common.normalization_factor;
                    for point in 0..point_count {
                        values[tile_start + point] += weight
                            * values_re[point]
                                .mul_add(values_re[point], values_im[point] * values_im[point]);
                    }
                }
                reduction += reduction_started.elapsed();
                tile_start = tile_stop;
            }
        }

        Ok((
            values,
            direct_profile(
                total_started.elapsed(),
                parameter_setup,
                external_momentum_flatten,
                reduction,
                profile_before,
                DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner),
            ),
        ))
    }

    fn run_union_resolved_f64(
        &mut self,
        common: &mut ExecutionRuntime,
        batch: &[Vec<[f64; 4]>],
        selected_helicities: Option<&BTreeSet<String>>,
        selected_colors: Option<&BTreeSet<String>>,
    ) -> RusticolResult<(ResolvedValues<f64>, RuntimeProfile)> {
        if batch.is_empty() {
            return Err(RusticolError::invalid_argument(
                "resolved recurrence evaluation requires at least one point",
            ));
        }
        let total_started = Instant::now();
        let physics = common.physics.clone().ok_or_else(|| {
            RusticolError::artifact("resolved recurrence execution requires physics metadata")
        })?;
        let helicity_indices = physics.selected_helicity_indices(selected_helicities)?;
        let color_indices = physics.selected_color_indices(selected_colors)?;
        self.validate_public_axes(&physics, &helicity_indices, &color_indices)?;
        let color_destinations = color_indices
            .iter()
            .copied()
            .enumerate()
            .map(|(color_position, color_index)| {
                Ok((
                    color_position,
                    color_index,
                    self.union_destination_id(color_index)?,
                ))
            })
            .collect::<RusticolResult<Vec<_>>>()?;
        let component_count = helicity_indices
            .len()
            .checked_mul(color_indices.len())
            .ok_or_else(|| {
                RusticolError::invalid_argument("recurrence resolved shape overflows")
            })?;
        let mut values = vec![
            0.0;
            batch.len().checked_mul(component_count).ok_or_else(|| {
                RusticolError::invalid_argument("recurrence resolved output overflows")
            })?
        ];

        let profile_before = DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner);
        let parameter_started = Instant::now();
        self.prepare_parameters(common)?;
        let parameter_setup = parameter_started.elapsed();
        let mut external_momentum_flatten = Duration::ZERO;
        let mut reduction = Duration::ZERO;

        for (helicity_position, helicity_index) in helicity_indices.iter().copied().enumerate() {
            let helicity = &physics.manifest.helicities[helicity_index];
            if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0 {
                continue;
            }
            let selector = self.union_helicity_selector(helicity_index)?;
            let mut tile_start = 0usize;
            while tile_start < batch.len() {
                let tile_stop = (tile_start + self.effective_point_tile_size()).min(batch.len());
                let flatten_started = Instant::now();
                let point_count =
                    self.flatten_external_tile::<true>(&batch[tile_start..tile_stop])?;
                external_momentum_flatten += flatten_started.elapsed();
                let input_len = point_count
                    .checked_mul(self.external_source_count)
                    .and_then(|count| count.checked_mul(4))
                    .ok_or_else(|| {
                        RusticolError::invalid_argument(
                            "recurrence external-momentum tile length overflows",
                        )
                    })?;
                let output = self
                    .scheduler
                    .execute_union_tile_from_external_planes::<true>(
                        &selector,
                        u32::try_from(point_count).map_err(|_| {
                            RusticolError::invalid_argument(
                                "recurrence point tile exceeds the native u32 ABI",
                            )
                        })?,
                        &self.external_momenta[..input_len],
                    )?;

                let reduction_started = Instant::now();
                for (color_position, color_index, destination_id) in
                    color_destinations.iter().copied()
                {
                    if !physics.color_is_computed(color_index) {
                        continue;
                    }
                    let values_re = output.destination_re(destination_id).ok_or_else(|| {
                        RusticolError::integrity("all-flow-union amplitude destination is absent")
                    })?;
                    let values_im = output.destination_im(destination_id).ok_or_else(|| {
                        RusticolError::integrity("all-flow-union amplitude destination is absent")
                    })?;
                    let color_weight = physics.manifest.color_components[color_index].coefficient();
                    let weight = helicity.coefficient * color_weight * common.normalization_factor;
                    for point in 0..point_count {
                        let target = (tile_start + point) * component_count
                            + helicity_position * color_indices.len()
                            + color_position;
                        values[target] += weight
                            * values_re[point]
                                .mul_add(values_re[point], values_im[point] * values_im[point]);
                    }
                }
                reduction += reduction_started.elapsed();
                tile_start = tile_stop;
            }
        }

        Ok((
            ResolvedValues {
                values,
                point_count: batch.len(),
                helicity_indices,
                color_indices,
            },
            direct_profile(
                total_started.elapsed(),
                parameter_setup,
                external_momentum_flatten,
                reduction,
                profile_before,
                DirectProfileSnapshot::capture(&self.scheduler, &self._backend_owner),
            ),
        ))
    }

    fn union_helicity_selector(
        &self,
        physics_helicity_index: usize,
    ) -> RusticolResult<DirectUnionHelicitySelectorPlan> {
        match &self.selectors {
            RecurrenceNativeSelectors::AllFlowUnion {
                helicity_selectors_by_physics,
                ..
            } => helicity_selectors_by_physics
                .get(physics_helicity_index)
                .copied()
                .flatten()
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "all-flow-union helicity is outside retained public coverage",
                    )
                }),
            RecurrenceNativeSelectors::TopologyReplay { .. } => Err(RusticolError::integrity(
                "union selector requested from topology replay",
            )),
            RecurrenceNativeSelectors::ContractedColorUnion { .. } => {
                Err(RusticolError::integrity(
                    "union selector requested from contracted-color recurrence",
                ))
            }
        }
    }

    fn union_destination_id(&self, color_index: usize) -> RusticolResult<u32> {
        match &self.selectors {
            RecurrenceNativeSelectors::AllFlowUnion {
                destination_by_public_flow,
                ..
            } => destination_by_public_flow
                .get(color_index)
                .copied()
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "all-flow-union color is outside retained public coverage",
                    )
                }),
            RecurrenceNativeSelectors::TopologyReplay { .. } => Err(RusticolError::integrity(
                "union destination requested from topology replay",
            )),
            RecurrenceNativeSelectors::ContractedColorUnion { .. } => {
                Err(RusticolError::integrity(
                    "union destination requested from contracted-color recurrence",
                ))
            }
        }
    }

    pub(super) fn prepare_parameters(&mut self, common: &ExecutionRuntime) -> RusticolResult<()> {
        let (parameters_re, parameters_im) = self.scheduler.parameters_mut();
        initialize_prepared_parameter_planes(
            &self.parameter_defaults,
            &self.parameter_projection,
            &common.model_parameter_values_f64,
            parameters_re,
            parameters_im,
        )?;
        // A QED-order-weighted normalization: every closure of QED order e
        // carries rho^e at the current alpha_s and alpha_ew.
        if let Some(rho) = common.qed_order_weight()? {
            if self.qed_closure_weights.is_none() {
                self.qed_closure_weights =
                    Some(QedClosureFactorWeights::for_plan(self.scheduler.plan())?);
            }
            let weights = self
                .qed_closure_weights
                .as_ref()
                .ok_or_else(|| RusticolError::internal("QED closure weights disappeared"))?;
            let (factors_re, factors_im) = self.scheduler.factors_mut();
            weights.apply(rho, factors_re, factors_im)?;
        }
        Ok(())
    }

    // The ordinary direct scheduler consumes contiguous source/component
    // planes. Persisted-helicity companion entrypoints retain their existing
    // point-major contract by requesting SOURCE_MAJOR=false. Both layouts use
    // the same preallocated workspace and the same single input-copy pass.
    fn flatten_external_tile<const SOURCE_MAJOR: bool>(
        &mut self,
        batch: &[Vec<[f64; 4]>],
    ) -> RusticolResult<usize> {
        flatten_external_tile_into::<SOURCE_MAJOR>(
            &mut self.external_momenta,
            self.external_source_count,
            self.effective_point_tile_size,
            batch,
        )
    }

    fn flatten_external_tile_view<const SOURCE_MAJOR: bool>(
        &mut self,
        batch: F64MomentumBatchView<'_>,
    ) -> RusticolResult<usize> {
        flatten_external_tile_view_into::<SOURCE_MAJOR>(
            &mut self.external_momenta,
            self.external_source_count,
            self.effective_point_tile_size,
            batch,
        )
    }

    fn external_tile_input_len(&self, point_count: usize) -> RusticolResult<usize> {
        external_momentum_scalar_len(point_count, self.external_source_count)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_and_contract_contracted_tile(
        &mut self,
        point_count: usize,
        input_len: usize,
        physics: &PhysicsRuntime,
        selected_helicities: Option<&BTreeSet<String>>,
        normalization_factor: f64,
        profiled: bool,
        partials: Option<&mut [f64]>,
        accumulate: impl FnMut(usize, usize, f64),
    ) -> RusticolResult<Duration> {
        {
            let RecurrenceNativeSelectors::ContractedColorUnion {
                destination_physics_helicity,
                ..
            } = &self.selectors
            else {
                return Err(RusticolError::integrity(
                    "contracted execution requested from a non-contracted recurrence",
                ));
            };
            if let Some(selected_helicities) = selected_helicities
                && !contracted_selection_has_computed_destination(
                    destination_physics_helicity,
                    physics,
                    selected_helicities,
                )?
            {
                // The selected public orbit is structural-zero or has no computed
                // representative. The caller zeroed its output before entering
                // this tile, so no recurrence, color work, or lazy FFT workspace
                // is required. An absent selector deliberately still means full
                // execution.
                return Ok(Duration::ZERO);
            }
        }
        self.ensure_primary_symmetric_group_color_workspace_for_capacity(point_count)?;
        let Self {
            scheduler,
            selectors:
                RecurrenceNativeSelectors::ContractedColorUnion {
                    contraction,
                    destination_physics_helicity,
                    replay_routes,
                },
            external_momenta,
            contracted_replay_re,
            contracted_replay_im,
            color_transform_re,
            color_transform_im,
            symmetric_group_color_workspace,
            order_catalog,
            order_state,
            pattern_selection,
            ..
        } = self
        else {
            return Err(RusticolError::integrity(
                "contracted execution requested from a non-contracted recurrence",
            ));
        };
        let input = &external_momenta[..input_len];
        let point_count_u32 = direct_point_count(point_count)?;
        if let Some(patterns) = pattern_selection.as_ref() {
            if partials.is_some() {
                return Err(RusticolError::compatibility(
                    "coupling-order partials are unavailable for pattern-resolved recurrence templates",
                ));
            }
            let point_stride = scheduler.point_tile_size() as usize;
            let direct_output = if profiled {
                scheduler
                    .execute_contracted_tile_from_external_planes::<true>(point_count_u32, input)?
            } else {
                scheduler
                    .execute_contracted_tile_from_external_planes::<false>(point_count_u32, input)?
            };
            let reduction_started = profiled.then(Instant::now);
            let tile = combine_contracted_patterns(
                &direct_output,
                patterns,
                &patterns.signs,
                point_stride,
                contracted_replay_re,
                contracted_replay_im,
            )?;
            contract_color_tile(
                &tile,
                contraction,
                destination_physics_helicity,
                physics,
                selected_helicities,
                normalization_factor,
                color_transform_re,
                color_transform_im,
                symmetric_group_color_workspace.as_mut(),
                accumulate,
            )?;
            return Ok(reduction_started.map_or(Duration::ZERO, |started| started.elapsed()));
        }
        let mut orders = match partials {
            Some(partials) => Some((
                partials,
                order_state.as_mut().ok_or_else(|| {
                    RusticolError::integrity("order-resolved recurrence state is absent")
                })?,
            )),
            None => None,
        };

        if replay_routes.is_empty() {
            let direct_output = if profiled {
                scheduler
                    .execute_contracted_tile_from_external_planes::<true>(point_count_u32, input)?
            } else {
                scheduler
                    .execute_contracted_tile_from_external_planes::<false>(point_count_u32, input)?
            };
            let reduction_started = profiled.then(Instant::now);
            contract_color_tile(
                &direct_output,
                contraction,
                destination_physics_helicity,
                physics,
                selected_helicities,
                normalization_factor,
                color_transform_re,
                color_transform_im,
                symmetric_group_color_workspace.as_mut(),
                accumulate,
            )?;
            if let Some((partials, state)) = orders.as_mut() {
                state.ensure_slot_capacity(scheduler.point_stride() as usize)?;
                scheduler.execute_amplitude_order_split(
                    &state.split,
                    None,
                    point_count_u32,
                    &mut state.slots_re,
                    &mut state.slots_im,
                    &mut state.rows,
                )?;
                let identity = (0..contraction.destination_count()).map(|id| (id, id));
                copy_order_components(state, scheduler, identity, contraction, point_count)?;
                contract_color_tile_orders(
                    state,
                    order_catalog,
                    contraction,
                    destination_physics_helicity,
                    physics,
                    selected_helicities,
                    normalization_factor,
                    point_count,
                    scheduler.point_tile_size() as usize,
                    partials,
                )?;
            }
            return Ok(reduction_started.map_or(Duration::ZERO, |started| started.elapsed()));
        }

        let point_stride = scheduler.point_tile_size() as usize;
        let destination_count = contraction.destination_count() as usize;
        let required = destination_count.checked_mul(point_stride).ok_or_else(|| {
            RusticolError::integrity("contracted replay amplitude workspace overflows usize")
        })?;
        if contracted_replay_re.len() < required || contracted_replay_im.len() < required {
            return Err(RusticolError::integrity(
                "contracted replay amplitude workspace is too small",
            ));
        }
        let mut replay_output_copy = Duration::ZERO;
        for route in replay_routes {
            let direct_output = if profiled {
                scheduler.execute_replay_tile_from_external_planes::<true>(
                    &route.selector,
                    point_count_u32,
                    input,
                )?
            } else {
                scheduler.execute_replay_tile_from_external_planes::<false>(
                    &route.selector,
                    point_count_u32,
                    input,
                )?
            };
            // The scheduler profiles momentum fill, schedule execution, and
            // replay scaling independently.  Start this clock only after it
            // returns: including the scheduler call here would attribute the
            // complete recurrence execution a second time as reduction.
            let replay_output_copy_started = profiled.then(Instant::now);
            for &(source_destination, physical_destination) in &route.destination_copies {
                let source_re = direct_output
                    .destination_re(source_destination)
                    .ok_or_else(|| {
                        RusticolError::integrity(
                            "contracted replay source amplitude destination is absent",
                        )
                    })?;
                let source_im = direct_output
                    .destination_im(source_destination)
                    .ok_or_else(|| {
                        RusticolError::integrity(
                            "contracted replay source amplitude destination is absent",
                        )
                    })?;
                let start = physical_destination as usize * point_stride;
                contracted_replay_re[start..start + point_count].copy_from_slice(source_re);
                contracted_replay_im[start..start + point_count].copy_from_slice(source_im);
            }
            if let Some(started) = replay_output_copy_started {
                replay_output_copy += started.elapsed();
            }
            if let Some((_, state)) = orders.as_mut() {
                state.ensure_slot_capacity(scheduler.point_stride() as usize)?;
                scheduler.execute_amplitude_order_split(
                    &state.split,
                    Some(&route.selector),
                    point_count_u32,
                    &mut state.slots_re,
                    &mut state.slots_im,
                    &mut state.rows,
                )?;
                copy_order_components(
                    state,
                    scheduler,
                    route.destination_copies.iter().copied(),
                    contraction,
                    point_count,
                )?;
            }
        }
        let tile = ContractedReplayTile {
            values_re: contracted_replay_re,
            values_im: contracted_replay_im,
            point_count,
            point_stride,
            destination_count,
        };
        let reduction_started = profiled.then(Instant::now);
        contract_color_tile(
            &tile,
            contraction,
            destination_physics_helicity,
            physics,
            selected_helicities,
            normalization_factor,
            color_transform_re,
            color_transform_im,
            symmetric_group_color_workspace.as_mut(),
            accumulate,
        )?;
        if let Some((partials, state)) = orders {
            contract_color_tile_orders(
                state,
                order_catalog,
                contraction,
                destination_physics_helicity,
                physics,
                selected_helicities,
                normalization_factor,
                point_count,
                point_stride,
                partials,
            )?;
        }
        Ok(replay_output_copy
            + reduction_started.map_or(Duration::ZERO, |started| started.elapsed()))
    }

    fn ensure_primary_symmetric_group_color_workspace_for_capacity(
        &mut self,
        point_capacity: usize,
    ) -> RusticolResult<()> {
        let Self {
            selectors,
            symmetric_group_color_workspace,
            ..
        } = self;
        let RecurrenceNativeSelectors::ContractedColorUnion { contraction, .. } = selectors else {
            return Ok(());
        };
        let Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) =
            contraction.runtime_reducer()
        else {
            return Ok(());
        };
        ensure_symmetric_group_color_workspace_capacity(
            symmetric_group_color_workspace,
            reducer,
            point_capacity,
        )
    }

    fn validate_public_axis_lengths(&self, physics: &PhysicsRuntime) -> RusticolResult<()> {
        let (color_count, helicity_count) = match &self.selectors {
            RecurrenceNativeSelectors::TopologyReplay {
                replay_selectors, ..
            } => (replay_selectors.len(), physics.manifest.helicities.len()),
            RecurrenceNativeSelectors::AllFlowUnion {
                helicity_selectors_by_physics,
                destination_by_public_flow,
            } => (
                destination_by_public_flow.len(),
                helicity_selectors_by_physics.len(),
            ),
            RecurrenceNativeSelectors::ContractedColorUnion {
                destination_physics_helicity,
                ..
            } => {
                if destination_physics_helicity
                    .iter()
                    .any(|index| *index >= physics.manifest.helicities.len())
                {
                    return Err(RusticolError::integrity(
                        "contracted recurrence maps a destination outside the public helicity axis",
                    ));
                }
                (1, physics.manifest.helicities.len())
            }
        };
        if color_count != physics.manifest.color_components.len()
            || helicity_count != physics.manifest.helicities.len()
        {
            return Err(RusticolError::integrity(
                "recurrence selectors do not cover the public physics axes",
            ));
        }
        Ok(())
    }

    fn validate_public_axes(
        &self,
        physics: &PhysicsRuntime,
        helicity_indices: &[usize],
        color_indices: &[usize],
    ) -> RusticolResult<()> {
        self.validate_public_axis_lengths(physics)?;
        let color_count = physics.manifest.color_components.len();
        let helicity_count = physics.manifest.helicities.len();
        if color_indices.iter().any(|index| *index >= color_count)
            || helicity_indices
                .iter()
                .any(|index| *index >= helicity_count)
        {
            return Err(RusticolError::integrity(
                "recurrence selector mapping is outside the public physics axes",
            ));
        }
        Ok(())
    }
}

fn lazy_symmetric_group_workspace_for_point_tile(
    reducer: &crate::recurrence::RuntimeSymmetricGroupColorContraction,
    requested_point_tile_size: usize,
) -> RusticolResult<(usize, Option<RuntimeSymmetricGroupColorWorkspace>)> {
    Ok((
        reducer.bounded_lane_capacity(requested_point_tile_size)?,
        None,
    ))
}

/// Point-tile scratch of one helicity-selector companion run, owned by the
/// contracted lane or by the selector-only lane.
pub(super) struct CompanionTileScratch<'a> {
    pub(super) external_source_count: usize,
    pub(super) point_tile_size: usize,
    pub(super) external_momenta: &'a mut Vec<f64>,
    pub(super) color_transform_re: &'a mut [f64],
    pub(super) color_transform_im: &'a mut [f64],
    pub(super) symmetric_group_color_workspace: &'a mut Option<RuntimeSymmetricGroupColorWorkspace>,
}

impl CompanionTileScratch<'_> {
    pub(super) fn reborrow(&mut self) -> CompanionTileScratch<'_> {
        CompanionTileScratch {
            external_source_count: self.external_source_count,
            point_tile_size: self.point_tile_size,
            external_momenta: self.external_momenta,
            color_transform_re: self.color_transform_re,
            color_transform_im: self.color_transform_im,
            symmetric_group_color_workspace: self.symmetric_group_color_workspace,
        }
    }
}

/// Execute one prepared companion tile into `accumulate`: pattern-resolved
/// companions combine their member signs per point before the contraction.
#[allow(clippy::too_many_arguments)]
fn contract_companion_tile(
    tile: PersistedHelicityAmplitudeTileV1<'_>,
    patterns: Option<&mut PatternSelection>,
    signs: CompanionSigns<'_>,
    tile_points: std::ops::Range<usize>,
    contraction: &RecurrenceColorContraction,
    color_view: &PrimaryLocalColorViewV1,
    scale: LaneScale<'_>,
    color_transform_re: &mut [f64],
    color_transform_im: &mut [f64],
    symmetric_group_workspace: Option<&mut RuntimeSymmetricGroupColorWorkspace>,
    lc: Option<CompanionLc<'_>>,
    accumulate: impl FnMut(usize, f64),
) -> RusticolResult<()> {
    let Some(patterns) = patterns else {
        if matches!(signs, CompanionSigns::PerPoint(_)) {
            return Err(RusticolError::internal(
                "per-point pattern signs reached a companion without patterns",
            ));
        }
        return contract_primary_local_color_tile(
            &tile,
            contraction,
            color_view,
            scale,
            color_transform_re,
            color_transform_im,
            symmetric_group_workspace,
            lc,
            accumulate,
        );
    };
    let PatternSelection {
        destination_patterns,
        group_by_destination,
        group_count,
        signs: selected,
        combined_re,
        combined_im,
    } = patterns;
    let uniform = [&selected[..]];
    let rows: &[&[f64]] = match signs {
        CompanionSigns::Selected => &uniform,
        CompanionSigns::PerPoint(rows) => rows.get(tile_points).ok_or_else(|| {
            RusticolError::internal("pattern-resolved companion lost its per-point signs")
        })?,
    };
    let combined = combine_companion_patterns(
        &tile,
        destination_patterns,
        group_by_destination,
        *group_count,
        rows,
        combined_re,
        combined_im,
    )?;
    contract_primary_local_color_tile(
        &combined,
        contraction,
        color_view,
        scale,
        color_transform_re,
        color_transform_im,
        symmetric_group_workspace,
        lc,
        accumulate,
    )
}

fn ensure_contraction_symmetric_group_workspace(
    contraction: &RecurrenceColorContraction,
    workspace: &mut Option<RuntimeSymmetricGroupColorWorkspace>,
    point_capacity: usize,
) -> RusticolResult<()> {
    let Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) =
        contraction.runtime_reducer()
    else {
        return Ok(());
    };
    ensure_symmetric_group_color_workspace_capacity(workspace, reducer, point_capacity)
}

/// Run one physics helicity of the companion over `batch`, tile by tile,
/// accumulating the contracted totals into `output`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_companion_tiles_unprofiled(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    physics: &PhysicsRuntime,
    normalization_factor: f64,
    batch: F64MomentumBatchView<'_>,
    physics_helicity_id: usize,
    resolved_helicity_id: u32,
    signs: CompanionSigns<'_>,
    output: &mut [f64],
    mut lc: Option<CompanionLc<'_>>,
) -> RusticolResult<()> {
    let mut scratch = scratch;
    let scale = companion_helicity_scale(physics, physics_helicity_id, normalization_factor)?;
    if lc
        .as_ref()
        .is_some_and(|lc| lc.values.len() != batch.point_count())
    {
        return Err(RusticolError::internal(
            "companion LC output does not match its batch",
        ));
    }
    if run_companion_uniform_whole_plan(
        companion,
        contraction,
        scratch.reborrow(),
        physics,
        scale,
        batch.point_count(),
        resolved_helicity_id,
        signs,
        CompanionRoute::Uniform,
        |external, source_count, tile_capacity, start, stop| {
            flatten_external_tile_view_into::<false>(
                external,
                source_count,
                tile_capacity,
                batch.subview(start, stop)?,
            )
        },
        |point, value| output[point] += value,
        None,
        lc.as_mut().map(CompanionLc::reborrow),
    )? {
        return Ok(());
    }
    let CompanionTileScratch {
        external_source_count,
        point_tile_size,
        external_momenta,
        color_transform_re,
        color_transform_im,
        symmetric_group_color_workspace,
    } = scratch;
    if let CompanionSigns::PerPoint(rows) = signs
        && rows.len() != batch.point_count()
    {
        return Err(RusticolError::internal(
            "pattern-resolved companion needs one sign row per point",
        ));
    }
    let mut tile_start = 0usize;
    while tile_start < batch.point_count() {
        let tile_stop = (tile_start + point_tile_size).min(batch.point_count());
        let point_count = flatten_external_tile_view_into::<false>(
            external_momenta,
            external_source_count,
            point_tile_size,
            batch.subview(tile_start, tile_stop)?,
        )?;
        ensure_contraction_symmetric_group_workspace(
            contraction,
            symmetric_group_color_workspace,
            point_count,
        )?;
        let input_len = external_momentum_scalar_len(point_count, external_source_count)?;
        let point_count_u32 = direct_point_count(point_count)?;
        let RecurrencePersistedHelicitySelectorRuntime {
            plan,
            dispatch,
            executor,
            primary_color_view: Some(color_view),
            patterns,
            ..
        } = &mut *companion
        else {
            return Err(RusticolError::integrity(
                "persisted helicity companion has no primary local-color view",
            ));
        };
        executor.prepare(plan, dispatch, resolved_helicity_id, 4, point_count_u32)?;
        let tile =
            executor.execute_tile_unprofiled(&external_momenta[..input_len], point_count_u32)?;
        contract_companion_tile(
            tile,
            patterns.as_mut(),
            signs,
            tile_start..tile_stop,
            contraction,
            color_view,
            LaneScale::Uniform(scale),
            color_transform_re,
            color_transform_im,
            symmetric_group_color_workspace.as_mut(),
            lc.as_mut()
                .map(|lc| lc.slice(tile_start..tile_stop))
                .transpose()?,
            |point, value| output[tile_start + point] += value,
        )?;
        tile_start = tile_stop;
    }
    Ok(())
}

/// Union assignment entries on a pattern-resolved companion: entry `e` is point
/// `points[e]` of the point-major `momenta` at physics helicity `helicities[e]`
/// with pattern signs `signs[e]`. Entries run in input order, one tile pass
/// (helicity as data, see [`run_companion_points_into`]); structural-zero
/// helicities give 0. Member factors are the caller's.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_companion_entries_into(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    physics: &PhysicsRuntime,
    normalization_factor: f64,
    momenta: &[f64],
    points: &[usize],
    helicities: &[u32],
    signs: &[&[f64]],
    output: &mut [f64],
    lc: Option<CompanionLc<'_>>,
) -> RusticolResult<()> {
    if !companion.is_pattern_resolved() {
        return Err(RusticolError::compatibility(
            "flavour-union assignments need a pattern-resolved helicity-selector companion",
        ));
    }
    let external_values = scratch.external_source_count * 4;
    if external_values == 0
        || !momenta.len().is_multiple_of(external_values)
        || points.len() != helicities.len()
        || points.len() != signs.len()
        || points.len() != output.len()
        || points
            .iter()
            .any(|point| (point + 1) * external_values > momenta.len())
    {
        return Err(RusticolError::internal(
            "companion assignment entries have inconsistent lengths",
        ));
    }
    let batch = F64MomentumBatchView::from_contiguous_prevalidated(
        momenta,
        momenta.len() / external_values,
        scratch.external_source_count,
        None,
    )?;
    run_companion_points_into(
        companion,
        contraction,
        scratch,
        physics,
        normalization_factor,
        batch,
        Some(points),
        helicities,
        CompanionSigns::PerPoint(signs),
        CompanionRoute::Entries,
        output,
        lc,
    )
}

/// Profiled twin of [`run_companion_tiles_unprofiled`]; parameter setup is
/// timed by the caller.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_companion_tiles_profiled(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    physics: &PhysicsRuntime,
    normalization_factor: f64,
    batch: &[Vec<[f64; 4]>],
    physics_helicity_id: usize,
    resolved_helicity_id: u32,
    signs: CompanionSigns<'_>,
    total_started: Instant,
    parameter_setup: Duration,
    mut accumulate: impl FnMut(usize, f64),
    mut lc: Option<CompanionLc<'_>>,
) -> RusticolResult<RuntimeProfile> {
    let mut scratch = scratch;
    if lc.as_ref().is_some_and(|lc| lc.values.len() != batch.len()) {
        return Err(RusticolError::internal(
            "companion LC output does not match its batch",
        ));
    }
    let scale = companion_helicity_scale(physics, physics_helicity_id, normalization_factor)?;
    let mut uniform = UniformProfile {
        input_setup: Duration::ZERO,
        execution: Duration::ZERO,
        reduction: Duration::ZERO,
        report: persisted_execution_report_aggregate(),
        momentum_scalar_values: 0,
    };
    if run_companion_uniform_whole_plan(
        companion,
        contraction,
        scratch.reborrow(),
        physics,
        scale,
        batch.len(),
        resolved_helicity_id,
        signs,
        CompanionRoute::UniformProfiled,
        |external, source_count, tile_capacity, start, stop| {
            flatten_external_tile_into::<false>(
                external,
                source_count,
                tile_capacity,
                &batch[start..stop],
            )
        },
        &mut accumulate,
        Some(&mut uniform),
        lc.as_mut().map(CompanionLc::reborrow),
    )? {
        return Ok(persisted_companion_profile(
            total_started.elapsed(),
            parameter_setup,
            uniform.input_setup,
            uniform.execution,
            uniform.reduction,
            uniform.momentum_scalar_values,
            uniform.report,
        ));
    }
    let CompanionTileScratch {
        external_source_count,
        point_tile_size,
        external_momenta,
        color_transform_re,
        color_transform_im,
        symmetric_group_color_workspace,
    } = scratch;
    let mut input_setup = Duration::ZERO;
    let mut execution = Duration::ZERO;
    let mut reduction = Duration::ZERO;
    let mut report = persisted_execution_report_aggregate();
    let mut momentum_scalar_values = 0_u64;
    let mut tile_start = 0usize;
    while tile_start < batch.len() {
        let tile_stop = (tile_start + point_tile_size).min(batch.len());
        let input_started = Instant::now();
        let point_count = flatten_external_tile_into::<false>(
            external_momenta,
            external_source_count,
            point_tile_size,
            &batch[tile_start..tile_stop],
        )?;
        input_setup += input_started.elapsed();
        ensure_contraction_symmetric_group_workspace(
            contraction,
            symmetric_group_color_workspace,
            point_count,
        )?;
        let input_len = external_momentum_scalar_len(point_count, external_source_count)?;
        let point_count_u32 = direct_point_count(point_count)?;
        let RecurrencePersistedHelicitySelectorRuntime {
            plan,
            dispatch,
            executor,
            primary_color_view: Some(color_view),
            patterns,
            ..
        } = &mut *companion
        else {
            return Err(RusticolError::integrity(
                "persisted helicity companion has no primary local-color view",
            ));
        };
        let execution_started = Instant::now();
        executor.prepare(plan, dispatch, resolved_helicity_id, 4, point_count_u32)?;
        let (tile, tile_report) =
            executor.execute_tile_profiled(&external_momenta[..input_len], point_count_u32)?;
        execution += execution_started.elapsed();
        add_persisted_execution_report(&mut report, tile_report);
        momentum_scalar_values = momentum_scalar_values.saturating_add(
            (plan.momentum_forms().len() as u64)
                .saturating_mul(4)
                .saturating_mul(point_count as u64),
        );
        let reduction_started = Instant::now();
        contract_companion_tile(
            tile,
            patterns.as_mut(),
            signs,
            tile_start..tile_stop,
            contraction,
            color_view,
            LaneScale::Uniform(scale),
            color_transform_re,
            color_transform_im,
            symmetric_group_color_workspace.as_mut(),
            lc.as_mut()
                .map(|lc| lc.slice(tile_start..tile_stop))
                .transpose()?,
            |point, value| accumulate(tile_start + point, value),
        )?;
        reduction += reduction_started.elapsed();
        tile_start = tile_stop;
    }
    Ok(persisted_companion_profile(
        total_started.elapsed(),
        parameter_setup,
        input_setup,
        execution,
        reduction,
        momentum_scalar_values,
        report,
    ))
}

// The ordinary direct scheduler consumes contiguous source/component planes;
// companion runs request the point-major layout (SOURCE_MAJOR=false).
fn flatten_external_tile_into<const SOURCE_MAJOR: bool>(
    external_momenta: &mut Vec<f64>,
    external_source_count: usize,
    point_tile_size: usize,
    batch: &[Vec<[f64; 4]>],
) -> RusticolResult<usize> {
    let point_count = batch.len();
    for point in batch {
        if point.len() != external_source_count {
            return Err(RusticolError::invalid_argument(format!(
                "recurrence point has {} external momenta, expected {}",
                point.len(),
                external_source_count
            )));
        }
    }
    ensure_external_momentum_workspace_capacity(
        external_momenta,
        point_count,
        external_source_count,
        point_tile_size,
    )?;
    for (point_index, point) in batch.iter().enumerate() {
        for (source_slot, momentum) in point.iter().enumerate() {
            write_external_momentum::<SOURCE_MAJOR>(
                external_momenta,
                point_count,
                external_source_count,
                point_index,
                source_slot,
                momentum,
            );
        }
    }
    Ok(point_count)
}

fn flatten_external_tile_view_into<const SOURCE_MAJOR: bool>(
    external_momenta: &mut Vec<f64>,
    external_source_count: usize,
    point_tile_size: usize,
    batch: F64MomentumBatchView<'_>,
) -> RusticolResult<usize> {
    let point_count = batch.point_count();
    if batch.external_count() != external_source_count {
        return Err(RusticolError::invalid_argument(format!(
            "recurrence input has {} external momenta, expected {}",
            batch.external_count(),
            external_source_count
        )));
    }
    ensure_external_momentum_workspace_capacity(
        external_momenta,
        point_count,
        external_source_count,
        point_tile_size,
    )?;
    for point_index in 0..point_count {
        let point = batch.point(point_index);
        for source_slot in 0..external_source_count {
            let momentum = point.momentum(source_slot).ok_or_else(|| {
                RusticolError::integrity(
                    "validated recurrence momentum view is missing an external leg",
                )
            })?;
            write_external_momentum::<SOURCE_MAJOR>(
                external_momenta,
                point_count,
                external_source_count,
                point_index,
                source_slot,
                &momentum,
            );
        }
    }
    Ok(point_count)
}

fn ensure_symmetric_group_color_workspace_capacity(
    workspace: &mut Option<RuntimeSymmetricGroupColorWorkspace>,
    reducer: &crate::recurrence::RuntimeSymmetricGroupColorContraction,
    point_capacity: usize,
) -> RusticolResult<()> {
    if let Some(workspace) = workspace.as_mut() {
        return workspace.ensure_lane_capacity(reducer, point_capacity);
    }
    *workspace = Some(reducer.workspace(point_capacity)?);
    Ok(())
}

fn external_momentum_scalar_len(
    point_count: usize,
    external_source_count: usize,
) -> RusticolResult<usize> {
    point_count
        .checked_mul(external_source_count)
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| {
            RusticolError::invalid_argument("recurrence external-momentum tile length overflows")
        })
}

#[inline]
fn write_external_momentum<const SOURCE_MAJOR: bool>(
    output: &mut [f64],
    point_count: usize,
    source_count: usize,
    point: usize,
    source: usize,
    momentum: &[f64; 4],
) {
    if SOURCE_MAJOR {
        for (component, &value) in momentum.iter().enumerate() {
            output[(source * 4 + component) * point_count + point] = value;
        }
    } else {
        let start = (point * source_count + source) * 4;
        output[start..start + 4].copy_from_slice(momentum);
    }
}

fn ensure_external_momentum_workspace_capacity(
    workspace: &mut Vec<f64>,
    point_count: usize,
    external_source_count: usize,
    maximum_point_count: usize,
) -> RusticolResult<usize> {
    if point_count > maximum_point_count {
        return Err(RusticolError::invalid_argument(
            "recurrence point tile exceeds its persistent workspace",
        ));
    }
    let required = external_momentum_scalar_len(point_count, external_source_count)?;
    if workspace.len() < required {
        workspace
            .try_reserve_exact(required - workspace.len())
            .map_err(|error| {
                RusticolError::internal(format!(
                    "recurrence external-momentum workspace allocation failed: {error}"
                ))
            })?;
        workspace.resize(required, 0.0);
    }
    Ok(required)
}

fn validate_recurrence_selector_ids(
    physics: &PhysicsRuntime,
    selected_helicities: Option<&BTreeSet<String>>,
    selected_colors: Option<&BTreeSet<String>>,
) -> RusticolResult<()> {
    if let Some(ids) = selected_helicities
        && let Some(id) = ids
            .iter()
            .find(|id| !physics.helicity_index_by_id.contains_key(*id))
    {
        return Err(RusticolError::selector(format!(
            "unknown resolved helicity id {id:?}"
        )));
    }
    if let Some(ids) = selected_colors
        && let Some(id) = ids
            .iter()
            .find(|id| !physics.color_index_by_id.contains_key(*id))
    {
        return Err(RusticolError::selector(format!(
            "unknown resolved color component id {id:?}"
        )));
    }
    Ok(())
}

#[inline(always)]
fn recurrence_helicity_is_selected(
    physics: &PhysicsRuntime,
    selected: Option<&BTreeSet<String>>,
    index: usize,
) -> bool {
    selected.is_none_or(|ids| ids.contains(&physics.manifest.helicities[index].id))
}

#[inline(always)]
fn recurrence_helicity_orbit_weight(
    physics: &PhysicsRuntime,
    selected: Option<&BTreeSet<String>>,
    representative_index: usize,
) -> f64 {
    physics
        .helicity_orbit_members(representative_index)
        .iter()
        .copied()
        .filter(|index| recurrence_helicity_is_selected(physics, selected, *index))
        .map(|index| physics.manifest.helicities[index].coefficient)
        .sum()
}

#[inline(always)]
fn recurrence_color_is_selected(
    physics: &PhysicsRuntime,
    selected: Option<&BTreeSet<String>>,
    index: usize,
) -> bool {
    selected.is_none_or(|ids| ids.contains(physics.manifest.color_components[index].id()))
}

fn direct_point_count(point_count: usize) -> RusticolResult<u32> {
    u32::try_from(point_count).map_err(|_| {
        RusticolError::invalid_argument("recurrence point tile exceeds the native u32 ABI")
    })
}

fn reject_contracted_color_selector(
    selected_colors: Option<&BTreeSet<String>>,
) -> RusticolResult<()> {
    if selected_colors.is_some() {
        return Err(RusticolError::selector(
            "contracted NLC/full recurrence does not expose a color-flow selector",
        ));
    }
    Ok(())
}

fn contracted_destination_helicity_map(
    contraction: &RecurrenceColorContraction,
    direct_helicity_to_physics: &[usize],
) -> RusticolResult<Vec<usize>> {
    let destination_count = contraction.destination_count() as usize;
    let group_count = contraction.group_count() as usize;
    let symmetric_group = matches!(
        contraction.runtime_reducer(),
        Some(RuntimeColorContractionReducer::SymmetricGroupFourier(_))
    );
    if contraction.component_count() as usize != direct_helicity_to_physics.len()
        || contraction.destination_by_group().len() != group_count
        || contraction.sector_by_group().len() != group_count
        || contraction.component_by_group().len() != group_count
        || (!symmetric_group && group_count != destination_count)
    {
        return Err(RusticolError::integrity(
            "contracted color dimensions disagree with the public helicity map",
        ));
    }

    let mut destination_physics_helicity = vec![usize::MAX; destination_count];
    for (group_id, destination_id) in contraction
        .destination_by_group()
        .iter()
        .copied()
        .enumerate()
    {
        let expected_direct_helicity = contraction.component_by_group()[group_id] as usize;
        let physics_helicity = *direct_helicity_to_physics
            .get(expected_direct_helicity)
            .ok_or_else(|| {
                RusticolError::integrity("contracted destination has no public helicity mapping")
            })?;
        let slot = destination_physics_helicity
            .get_mut(destination_id as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "contracted destination mapping exceeds its authenticated range",
                )
            })?;
        if *slot != usize::MAX {
            return Err(RusticolError::integrity(
                "contracted color map repeats an amplitude destination",
            ));
        }
        *slot = physics_helicity;
    }
    if !symmetric_group && destination_physics_helicity.contains(&usize::MAX) {
        return Err(RusticolError::integrity(
            "contracted color map does not cover every amplitude destination",
        ));
    }
    if !symmetric_group {
        for entry in contraction.canonical_logical_entries() {
            if contraction.component_by_group()[entry.left_group_id as usize]
                != contraction.component_by_group()[entry.right_group_id as usize]
            {
                return Err(RusticolError::integrity(
                    "contracted color entry mixes different helicity components",
                ));
            }
        }
    }
    Ok(destination_physics_helicity)
}

fn contracted_selection_has_computed_destination(
    destination_physics_helicity: &[usize],
    physics: &PhysicsRuntime,
    selected_helicities: &BTreeSet<String>,
) -> RusticolResult<bool> {
    for &helicity_index in destination_physics_helicity {
        // Symmetric-group payloads may reserve authenticated amplitude slots
        // that are absent from the active local-group table.
        if helicity_index == usize::MAX {
            continue;
        }
        let helicity = physics
            .manifest
            .helicities
            .get(helicity_index)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "contracted destination selector references an absent public helicity",
                )
            })?;
        if !helicity.computed
            || helicity.structural_zero
            || helicity.coefficient == 0.0
            || recurrence_helicity_orbit_weight(physics, Some(selected_helicities), helicity_index)
                == 0.0
        {
            continue;
        }
        return Ok(true);
    }
    Ok(false)
}

fn contracted_replay_routes(
    scheduler: &DirectRecurrenceExecutionRuntime,
    contraction: &RecurrenceColorContraction,
    pattern_group_count: Option<usize>,
) -> RusticolResult<Vec<ContractedReplayRoute>> {
    let plan = scheduler.plan();
    if plan.strategy() != RecurrenceStrategy::ContractedColorUnion {
        return Err(RusticolError::integrity(
            "contracted replay routes require a contracted-color plan",
        ));
    }
    if plan.replay_targets().is_empty() {
        // A pattern-resolved template contracts its (sector, helicity) pattern sums.
        let domain = pattern_group_count.unwrap_or(plan.amplitude_destinations().len());
        if contraction.destination_count() as usize != domain {
            return Err(RusticolError::integrity(
                "non-replayed contracted color destinations disagree with the Direct plan",
            ));
        }
        return Ok(Vec::new());
    }
    if pattern_group_count.is_some() {
        return Err(RusticolError::integrity(
            "pattern-resolved contracted recurrence cannot replay",
        ));
    }
    if contraction.sector_count() != plan.physical_sector_count()
        || contraction.component_count() as usize != plan.resolved_helicities().len()
    {
        return Err(RusticolError::integrity(
            "contracted replay domain disagrees with the Direct plan",
        ));
    }

    let destination_count = contraction.destination_count() as usize;
    let component_count = contraction.component_count() as usize;
    let symmetric_group = matches!(
        contraction.runtime_reducer(),
        Some(RuntimeColorContractionReducer::SymmetricGroupFourier(_))
    );
    let mut covered = vec![false; destination_count];
    let mut routes = Vec::with_capacity(plan.replay_targets().len());
    for target in plan.replay_targets() {
        let selector = scheduler.prepare_replay_selector(target.public_flow_id)?;
        let target_sector = selector.public_flow_id() as usize;
        let mut destination_copies = Vec::with_capacity(component_count);
        for destination in plan
            .amplitude_destinations()
            .iter()
            .filter(|destination| destination.target_sector_id == selector.representative_flow_id())
        {
            let direct_helicity = destination.target_helicity_id_or_sentinel;
            if direct_helicity == DIRECT_NONE_U32 {
                return Err(RusticolError::integrity(
                    "contracted replay destination lacks a resolved helicity",
                ));
            }
            let mapped_helicity = selector
                .helicity_map()
                .get(direct_helicity as usize)
                .copied()
                .ok_or_else(|| {
                    RusticolError::integrity("contracted replay destination helicity is not mapped")
                })? as usize;
            let physical_destination = target_sector
                .checked_mul(component_count)
                .and_then(|offset| offset.checked_add(mapped_helicity))
                .ok_or_else(|| {
                    RusticolError::artifact(
                        "contracted replay physical destination overflows usize",
                    )
                })?;
            if physical_destination >= destination_count || covered[physical_destination] {
                return Err(RusticolError::integrity(
                    "contracted replay route is not a dense physical color/helicity bijection",
                ));
            }
            if !symmetric_group
                && (contraction.sector_by_group()[physical_destination] as usize != target_sector
                    || contraction.component_by_group()[physical_destination] as usize
                        != mapped_helicity
                    || contraction.destination_by_group()[physical_destination] as usize
                        != physical_destination)
            {
                return Err(RusticolError::integrity(
                    "contracted replay route disagrees with the direct color projection",
                ));
            }
            covered[physical_destination] = true;
            destination_copies.push((
                destination.id,
                u32::try_from(physical_destination).map_err(|_| {
                    RusticolError::artifact("contracted replay physical destination exceeds u32")
                })?,
            ));
        }
        if destination_copies.len() != component_count {
            return Err(RusticolError::integrity(
                "contracted replay representative lacks complete helicity coverage",
            ));
        }
        routes.push(ContractedReplayRoute {
            selector,
            destination_copies,
        });
    }
    if covered.contains(&false) {
        return Err(RusticolError::integrity(
            "contracted replay routes do not cover every physical color/helicity destination",
        ));
    }
    Ok(routes)
}

/// Helicity scale `coefficient * normalization` of a companion tile: one for
/// every point, or one per lane (helicity as data).
#[derive(Clone, Copy)]
pub(super) enum LaneScale<'a> {
    Uniform(f64),
    PerLane(&'a [f64]),
}

/// The contraction scale of a runnable physics helicity; structural zeros
/// never reach the contraction.
fn companion_helicity_scale(
    physics: &PhysicsRuntime,
    physics_helicity_id: usize,
    normalization_factor: f64,
) -> RusticolResult<f64> {
    let helicity = physics
        .manifest
        .helicities
        .get(physics_helicity_id)
        .ok_or_else(|| {
            RusticolError::integrity("persisted selector references an absent public helicity")
        })?;
    if helicity.structural_zero || helicity.coefficient == 0.0 {
        return Err(RusticolError::internal(
            "structural-zero helicity reached persisted color contraction",
        ));
    }
    Ok(helicity.coefficient * normalization_factor)
}

#[allow(clippy::too_many_arguments)]
fn contract_primary_local_color_tile<T: ContractedAmplitudeTile>(
    output: &T,
    contraction: &RecurrenceColorContraction,
    view: &PrimaryLocalColorViewV1,
    scale: LaneScale<'_>,
    color_transform_re: &mut [f64],
    color_transform_im: &mut [f64],
    symmetric_group_workspace: Option<&mut RuntimeSymmetricGroupColorWorkspace>,
    lc: Option<CompanionLc<'_>>,
    accumulate: impl FnMut(usize, f64),
) -> RusticolResult<()> {
    // Monomorphize the reducers per scale kind; the uniform product is today's.
    match scale {
        LaneScale::Uniform(scale) => contract_primary_local_color_tile_scaled(
            output,
            contraction,
            view,
            |_| scale,
            color_transform_re,
            color_transform_im,
            symmetric_group_workspace,
            lc,
            accumulate,
        ),
        LaneScale::PerLane(scales) => {
            if scales.len() != output.point_count() {
                return Err(RusticolError::internal(
                    "per-lane companion scales do not cover the tile",
                ));
            }
            contract_primary_local_color_tile_scaled(
                output,
                contraction,
                view,
                |point| scales[point],
                color_transform_re,
                color_transform_im,
                symmetric_group_workspace,
                lc,
                accumulate,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn contract_primary_local_color_tile_scaled<T: ContractedAmplitudeTile>(
    output: &T,
    contraction: &RecurrenceColorContraction,
    view: &PrimaryLocalColorViewV1,
    scale: impl Fn(usize) -> f64,
    color_transform_re: &mut [f64],
    color_transform_im: &mut [f64],
    symmetric_group_workspace: Option<&mut RuntimeSymmetricGroupColorWorkspace>,
    lc: Option<CompanionLc<'_>>,
    mut accumulate: impl FnMut(usize, f64),
) -> RusticolResult<()> {
    // The owner norm reads the same planes before any reducer; FC is untouched.
    let kernel_lc = match lc {
        Some(CompanionLc {
            form: CompanionLcForm::OwnerSum { color_factor },
            values,
        }) => {
            owner_sum_tile(
                output,
                &view.auxiliary_destination_by_local_group,
                &scale,
                color_factor,
                values,
            )?;
            None
        }
        Some(CompanionLc {
            form: CompanionLcForm::ColorKernel,
            values,
        }) => Some(values),
        None => None,
    };
    if kernel_lc.is_some()
        && !matches!(
            contraction.runtime_reducer(),
            Some(RuntimeColorContractionReducer::SymmetricGroupFourier(_))
        )
    {
        return Err(RusticolError::internal(
            "companion LC colour kernel needs the symmetric-group reducer",
        ));
    }
    match contraction.runtime_reducer() {
        Some(RuntimeColorContractionReducer::Walsh(factorization)) => {
            contract_primary_local_walsh_tile(
                output,
                factorization,
                &view.auxiliary_destination_by_local_group,
                &scale,
                color_transform_re,
                color_transform_im,
                &mut accumulate,
            )
        }
        Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
            let workspace = symmetric_group_workspace.ok_or_else(|| {
                RusticolError::integrity("symmetric-group recurrence color workspace is absent")
            })?;
            contract_primary_local_symmetric_group_tile(
                output,
                reducer,
                workspace,
                &view.auxiliary_destination_by_local_group,
                &scale,
                &mut accumulate,
                kernel_lc,
            )
        }
        None => {
            contract_primary_local_direct_tile(output, contraction, view, &scale, &mut accumulate)
        }
    }
}

/// Destination plane of a primary-local tile; absent is an integrity error.
#[inline(always)]
fn primary_local_plane(plane: Option<&[f64]>) -> RusticolResult<&[f64]> {
    plane.ok_or_else(|| RusticolError::integrity("primary local-color destination is absent"))
}

fn contract_primary_local_direct_tile<T: ContractedAmplitudeTile>(
    output: &T,
    contraction: &RecurrenceColorContraction,
    view: &PrimaryLocalColorViewV1,
    scale: &impl Fn(usize) -> f64,
    accumulate: &mut impl FnMut(usize, f64),
) -> RusticolResult<()> {
    if let Some(entries) = view.sparse_entries.as_deref() {
        for entry in entries {
            let left_re = primary_local_plane(output.destination_re(entry.left_destination_id))?;
            let left_im = primary_local_plane(output.destination_im(entry.left_destination_id))?;
            let right_re = primary_local_plane(output.destination_re(entry.right_destination_id))?;
            let right_im = primary_local_plane(output.destination_im(entry.right_destination_id))?;
            for point in 0..output.point_count() {
                accumulate(
                    point,
                    scale(point)
                        * entry.contract_real_bilinear(
                            left_re[point],
                            left_im[point],
                            right_re[point],
                            right_im[point],
                        ),
                );
            }
        }
        return Ok(());
    }
    for raw in contraction.entries() {
        let local_group = |stored_group_id: u32| -> RusticolResult<usize> {
            match contraction.storage() {
                RecurrenceColorStorage::Repeated => {
                    let local = stored_group_id as usize;
                    if local >= view.auxiliary_destination_by_local_group.len() {
                        return Err(RusticolError::integrity(
                            "repeated primary color entry is outside its local group domain",
                        ));
                    }
                    Ok(local)
                }
                RecurrenceColorStorage::Expanded => {
                    let primary_destination = contraction
                        .destination_by_group()
                        .get(stored_group_id as usize)
                        .copied()
                        .ok_or_else(|| {
                            RusticolError::integrity(
                                "expanded primary color entry references an absent group",
                            )
                        })?;
                    let local = view
                        .local_group_by_primary_destination
                        .get(primary_destination as usize)
                        .copied()
                        .ok_or_else(|| {
                            RusticolError::integrity(
                                "expanded primary color destination is out of bounds",
                            )
                        })?;
                    if local == DIRECT_NONE_U32 {
                        return Err(RusticolError::integrity(
                            "expanded primary color destination has no local owner",
                        ));
                    }
                    Ok(local as usize)
                }
                RecurrenceColorStorage::ConvolutionKernels => Err(RusticolError::internal(
                    "factorized primary color reached the direct reducer",
                )),
            }
        };
        let left_local = local_group(raw.left_group_id)?;
        let right_local = local_group(raw.right_group_id)?;
        let entry = RuntimeColorContractionEntry {
            left_destination_id: view.auxiliary_destination_by_local_group[left_local],
            right_destination_id: view.auxiliary_destination_by_local_group[right_local],
            coefficient_re: raw.weight_re * raw.symmetry_factor,
            coefficient_im: raw.weight_im * raw.symmetry_factor,
        };
        let left_re = primary_local_plane(output.destination_re(entry.left_destination_id))?;
        let left_im = primary_local_plane(output.destination_im(entry.left_destination_id))?;
        let right_re = primary_local_plane(output.destination_re(entry.right_destination_id))?;
        let right_im = primary_local_plane(output.destination_im(entry.right_destination_id))?;
        for point in 0..output.point_count() {
            accumulate(
                point,
                scale(point)
                    * entry.contract_real_bilinear(
                        left_re[point],
                        left_im[point],
                        right_re[point],
                        right_im[point],
                    ),
            );
        }
    }
    Ok(())
}

fn contract_primary_local_symmetric_group_tile<T: ContractedAmplitudeTile>(
    output: &T,
    reducer: &crate::recurrence::RuntimeSymmetricGroupColorContraction,
    workspace: &mut RuntimeSymmetricGroupColorWorkspace,
    auxiliary_destination_by_local_group: &[u32],
    scale: &impl Fn(usize) -> f64,
    accumulate: &mut impl FnMut(usize, f64),
    lc: Option<&mut [f64]>,
) -> RusticolResult<()> {
    if reducer.local_group_count() != auxiliary_destination_by_local_group.len() {
        return Err(RusticolError::integrity(
            "symmetric-group primary local-color view has the wrong domain",
        ));
    }
    let point_count = output.point_count();
    reducer.reduce_lanes(workspace, point_count, |local_group, point| {
        let destination = auxiliary_destination_by_local_group[local_group];
        let real = primary_local_plane(output.destination_re(destination))?;
        let imaginary = primary_local_plane(output.destination_im(destination))?;
        Ok((real[point], imaginary[point]))
    })?;
    for (point, contracted) in workspace.reduced(point_count)?.iter().copied().enumerate() {
        accumulate(point, scale(point) * contracted);
    }
    // LC kernel on the lanes FC just gathered and transformed.
    if let Some(lc) = lc {
        if lc.len() != point_count {
            return Err(RusticolError::internal(
                "companion LC destination does not match its tile",
            ));
        }
        let reduced = reducer.reduce_prepared_lc_lanes(workspace, point_count)?;
        for (point, (value, contracted)) in lc.iter_mut().zip(reduced).enumerate() {
            *value = scale(point) * contracted;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn contract_primary_local_walsh_tile<T: ContractedAmplitudeTile>(
    output: &T,
    factorization: &crate::recurrence::RuntimeFactorizedColorContraction,
    auxiliary_destination_by_local_group: &[u32],
    scale: &impl Fn(usize) -> f64,
    color_transform_re: &mut [f64],
    color_transform_im: &mut [f64],
    accumulate: &mut impl FnMut(usize, f64),
) -> RusticolResult<()> {
    let point_count = output.point_count();
    let local_group_count = auxiliary_destination_by_local_group.len();
    let scratch_len = local_group_count.checked_mul(point_count).ok_or_else(|| {
        RusticolError::integrity("factorized primary local-color scratch length overflows")
    })?;
    if color_transform_re.len() < scratch_len || color_transform_im.len() < scratch_len {
        return Err(RusticolError::integrity(
            "factorized primary local-color workspace has the wrong shape",
        ));
    }
    let transform_re = &mut color_transform_re[..scratch_len];
    let transform_im = &mut color_transform_im[..scratch_len];
    for (local_group, destination) in auxiliary_destination_by_local_group
        .iter()
        .copied()
        .enumerate()
    {
        let source_re = primary_local_plane(output.destination_re(destination))?;
        let source_im = primary_local_plane(output.destination_im(destination))?;
        let start = local_group * point_count;
        transform_re[start..start + point_count].copy_from_slice(source_re);
        transform_im[start..start + point_count].copy_from_slice(source_im);
    }

    if factorization.subgroup_order() == 4 {
        let amplitude_scale = factorization.amplitude_scale();
        for coset in factorization.cosets() {
            let [g0, g1, g2, g3] = <[u32; 4]>::try_from(coset.as_slice()).map_err(|_| {
                RusticolError::integrity("rank-two color factorization has a malformed coset")
            })?;
            let starts = [g0, g1, g2, g3].map(|group| group as usize * point_count);
            for point in 0..point_count {
                let re0 = transform_re[starts[0] + point];
                let re1 = transform_re[starts[1] + point];
                let re2 = transform_re[starts[2] + point];
                let re3 = transform_re[starts[3] + point];
                let im0 = transform_im[starts[0] + point];
                let im1 = transform_im[starts[1] + point];
                let im2 = transform_im[starts[2] + point];
                let im3 = transform_im[starts[3] + point];
                let re01 = re0 + re1;
                let re23 = re2 + re3;
                let re01_difference = re0 - re1;
                let re23_difference = re2 - re3;
                let im01 = im0 + im1;
                let im23 = im2 + im3;
                let im01_difference = im0 - im1;
                let im23_difference = im2 - im3;
                transform_re[starts[0] + point] = (re01 + re23) * amplitude_scale;
                transform_re[starts[1] + point] =
                    (re01_difference + re23_difference) * amplitude_scale;
                transform_re[starts[2] + point] = (re01 - re23) * amplitude_scale;
                transform_re[starts[3] + point] =
                    (re01_difference - re23_difference) * amplitude_scale;
                transform_im[starts[0] + point] = (im01 + im23) * amplitude_scale;
                transform_im[starts[1] + point] =
                    (im01_difference + im23_difference) * amplitude_scale;
                transform_im[starts[2] + point] = (im01 - im23) * amplitude_scale;
                transform_im[starts[3] + point] =
                    (im01_difference - im23_difference) * amplitude_scale;
            }
        }
    } else {
        for coset in factorization.cosets() {
            let mut stride = 1usize;
            while stride < factorization.subgroup_order() {
                for start in (0..factorization.subgroup_order()).step_by(stride * 2) {
                    for offset in 0..stride {
                        let left_start = coset[start + offset] as usize * point_count;
                        let right_start = coset[start + stride + offset] as usize * point_count;
                        for point in 0..point_count {
                            let left_re = transform_re[left_start + point];
                            let right_re = transform_re[right_start + point];
                            let left_im = transform_im[left_start + point];
                            let right_im = transform_im[right_start + point];
                            transform_re[left_start + point] = left_re + right_re;
                            transform_re[right_start + point] = left_re - right_re;
                            transform_im[left_start + point] = left_im + right_im;
                            transform_im[right_start + point] = left_im - right_im;
                        }
                    }
                }
                stride *= 2;
            }
        }
    }

    for entry in factorization.entries() {
        let left_start = entry.left_group_index as usize * point_count;
        let right_start = entry.right_group_index as usize * point_count;
        for point in 0..point_count {
            let product_re = transform_re[left_start + point].mul_add(
                transform_re[right_start + point],
                transform_im[left_start + point] * transform_im[right_start + point],
            );
            let product_im = transform_im[left_start + point].mul_add(
                transform_re[right_start + point],
                -transform_re[left_start + point] * transform_im[right_start + point],
            );
            let contracted = entry
                .coefficient_re
                .mul_add(product_re, -entry.coefficient_im * product_im);
            accumulate(point, scale(point) * contracted);
        }
    }
    Ok(())
}

trait ContractedAmplitudeTile {
    fn point_count(&self) -> usize;
    fn destination_re(&self, destination_id: u32) -> Option<&[f64]>;
    fn destination_im(&self, destination_id: u32) -> Option<&[f64]>;
}

impl ContractedAmplitudeTile for PersistedHelicityAmplitudeTileV1<'_> {
    fn point_count(&self) -> usize {
        PersistedHelicityAmplitudeTileV1::point_count(*self) as usize
    }

    fn destination_re(&self, destination_id: u32) -> Option<&[f64]> {
        PersistedHelicityAmplitudeTileV1::destination_re(*self, destination_id).ok()
    }

    fn destination_im(&self, destination_id: u32) -> Option<&[f64]> {
        PersistedHelicityAmplitudeTileV1::destination_im(*self, destination_id).ok()
    }
}

/// Per-point signed pattern sums of a pattern-resolved companion tile, one
/// `[group][point]` plane per owner group (zero where no selected pattern lands).
/// A zero sign is skipped, never multiplied; one sign row means every point.
fn combine_companion_patterns<'a, T: ContractedAmplitudeTile>(
    output: &T,
    destination_patterns: &[u32],
    group_by_destination: &[u32],
    group_count: usize,
    signs: &[&[f64]],
    values_re: &'a mut Vec<f64>,
    values_im: &'a mut Vec<f64>,
) -> RusticolResult<ContractedReplayTile<'a>> {
    let point_count = output.point_count();
    if signs.len() != 1 && signs.len() != point_count {
        return Err(RusticolError::internal(
            "pattern-resolved companion needs one sign row or one per point",
        ));
    }
    let len = group_count
        .checked_mul(point_count)
        .ok_or_else(|| RusticolError::artifact("companion pattern workspace overflows usize"))?;
    if values_re.len() < len {
        values_re.resize(len, 0.0);
        values_im.resize(len, 0.0);
    }
    let mut previous = None;
    for (destination, (&group, &pattern)) in group_by_destination
        .iter()
        .zip(destination_patterns)
        .enumerate()
    {
        let start = group as usize * point_count;
        let re = &mut values_re[start..start + point_count];
        let im = &mut values_im[start..start + point_count];
        if previous != Some(group) {
            re.fill(0.0);
            im.fill(0.0);
            previous = Some(group);
        }
        let destination = u32::try_from(destination)
            .map_err(|_| RusticolError::artifact("amplitude destination exceeds u32"))?;
        let (Some(source_re), Some(source_im)) = (
            output.destination_re(destination),
            output.destination_im(destination),
        ) else {
            return Err(RusticolError::integrity(
                "pattern-resolved companion destination is absent",
            ));
        };
        let pattern = pattern as usize;
        if let [uniform] = signs {
            let sign = uniform.get(pattern).copied().unwrap_or(0.0);
            if sign == 0.0 {
                continue;
            }
            for point in 0..point_count {
                re[point] = sign.mul_add(source_re[point], re[point]);
                im[point] = sign.mul_add(source_im[point], im[point]);
            }
        } else {
            for point in 0..point_count {
                let sign = signs[point].get(pattern).copied().unwrap_or(0.0);
                if sign != 0.0 {
                    re[point] = sign.mul_add(source_re[point], re[point]);
                    im[point] = sign.mul_add(source_im[point], im[point]);
                }
            }
        }
    }
    Ok(ContractedReplayTile {
        values_re: &values_re[..len],
        values_im: &values_im[..len],
        point_count,
        point_stride: point_count,
        destination_count: group_count,
    })
}

impl ContractedAmplitudeTile for DirectRecurrenceTileOutput<'_> {
    fn point_count(&self) -> usize {
        DirectRecurrenceTileOutput::point_count(self) as usize
    }

    fn destination_re(&self, destination_id: u32) -> Option<&[f64]> {
        DirectRecurrenceTileOutput::destination_re(self, destination_id)
    }

    fn destination_im(&self, destination_id: u32) -> Option<&[f64]> {
        DirectRecurrenceTileOutput::destination_im(self, destination_id)
    }
}

/// Signed pattern sums of each (sector, helicity) group of a pattern-resolved
/// contracted template, as the `[group][point]` tile its contraction reads.
fn combine_contracted_patterns<'a, T: ContractedAmplitudeTile>(
    output: &T,
    patterns: &PatternSelection,
    signs: &[f64],
    point_stride: usize,
    values_re: &'a mut [f64],
    values_im: &'a mut [f64],
) -> RusticolResult<ContractedReplayTile<'a>> {
    let point_count = output.point_count();
    let required = patterns.group_count.checked_mul(point_stride);
    if required.is_none_or(|len| values_re.len() < len || values_im.len() < len)
        || point_count > point_stride
    {
        return Err(RusticolError::integrity(
            "contracted pattern workspace is too small",
        ));
    }
    let mut previous = None;
    for (destination, (&group, &pattern)) in patterns
        .group_by_destination
        .iter()
        .zip(&patterns.destination_patterns)
        .enumerate()
    {
        let start = group as usize * point_stride;
        let re = &mut values_re[start..start + point_count];
        let im = &mut values_im[start..start + point_count];
        if previous != Some(group) {
            re.fill(0.0);
            im.fill(0.0);
            previous = Some(group);
        }
        let sign = signs.get(pattern as usize).copied().unwrap_or(0.0);
        if sign == 0.0 {
            continue;
        }
        let destination = u32::try_from(destination)
            .map_err(|_| RusticolError::artifact("amplitude destination exceeds u32"))?;
        let (Some(source_re), Some(source_im)) = (
            output.destination_re(destination),
            output.destination_im(destination),
        ) else {
            return Err(RusticolError::integrity(
                "pattern-resolved amplitude destination is absent",
            ));
        };
        for point in 0..point_count {
            re[point] = sign.mul_add(source_re[point], re[point]);
            im[point] = sign.mul_add(source_im[point], im[point]);
        }
    }
    Ok(ContractedReplayTile {
        values_re,
        values_im,
        point_count,
        point_stride,
        destination_count: patterns.group_count,
    })
}

struct ContractedReplayTile<'a> {
    values_re: &'a [f64],
    values_im: &'a [f64],
    point_count: usize,
    point_stride: usize,
    destination_count: usize,
}

impl ContractedAmplitudeTile for ContractedReplayTile<'_> {
    fn point_count(&self) -> usize {
        self.point_count
    }

    fn destination_re(&self, destination_id: u32) -> Option<&[f64]> {
        self.destination(self.values_re, destination_id)
    }

    fn destination_im(&self, destination_id: u32) -> Option<&[f64]> {
        self.destination(self.values_im, destination_id)
    }
}

impl ContractedReplayTile<'_> {
    fn destination<'a>(&self, values: &'a [f64], destination_id: u32) -> Option<&'a [f64]> {
        let destination = destination_id as usize;
        if destination >= self.destination_count {
            return None;
        }
        let start = destination.checked_mul(self.point_stride)?;
        values.get(start..start + self.point_count)
    }
}

// These arguments are the authenticated tile views and selector/reduction
// contract; grouping them would obscure ownership without reducing call state.
#[allow(clippy::too_many_arguments)]
fn contract_color_tile<T: ContractedAmplitudeTile>(
    output: &T,
    contraction: &RecurrenceColorContraction,
    destination_physics_helicity: &[usize],
    physics: &PhysicsRuntime,
    selected_helicities: Option<&BTreeSet<String>>,
    normalization_factor: f64,
    color_transform_re: &mut [f64],
    color_transform_im: &mut [f64],
    symmetric_group_workspace: Option<&mut RuntimeSymmetricGroupColorWorkspace>,
    mut accumulate: impl FnMut(usize, usize, f64),
) -> RusticolResult<()> {
    let point_count = output.point_count();
    match contraction.runtime_reducer() {
        Some(RuntimeColorContractionReducer::Walsh(factorization)) => {
            return contract_factorized_color_tile(
                output,
                contraction,
                factorization,
                destination_physics_helicity,
                physics,
                selected_helicities,
                normalization_factor,
                color_transform_re,
                color_transform_im,
                &mut accumulate,
            );
        }
        Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
            let workspace = symmetric_group_workspace.ok_or_else(|| {
                RusticolError::integrity("symmetric-group recurrence color workspace is absent")
            })?;
            return contract_symmetric_group_color_tile(
                output,
                contraction,
                reducer,
                workspace,
                destination_physics_helicity,
                physics,
                selected_helicities,
                normalization_factor,
                &mut accumulate,
            );
        }
        None => {}
    }
    for entry in contraction.runtime_entries() {
        let left_helicity = *destination_physics_helicity
            .get(entry.left_destination_id as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "contracted left destination has no public helicity mapping",
                )
            })?;
        let right_helicity = *destination_physics_helicity
            .get(entry.right_destination_id as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "contracted right destination has no public helicity mapping",
                )
            })?;
        if left_helicity != right_helicity {
            return Err(RusticolError::integrity(
                "contracted color entry mixes public helicities",
            ));
        }
        let helicity = physics
            .manifest
            .helicities
            .get(left_helicity)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "contracted color entry references an absent public helicity",
                )
            })?;
        if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0 {
            continue;
        }
        if recurrence_helicity_orbit_weight(physics, selected_helicities, left_helicity) == 0.0 {
            continue;
        }
        let left_re = output
            .destination_re(entry.left_destination_id)
            .ok_or_else(|| {
                RusticolError::integrity("contracted left amplitude destination is absent")
            })?;
        let left_im = output
            .destination_im(entry.left_destination_id)
            .ok_or_else(|| {
                RusticolError::integrity("contracted left amplitude destination is absent")
            })?;
        let right_re = output
            .destination_re(entry.right_destination_id)
            .ok_or_else(|| {
                RusticolError::integrity("contracted right amplitude destination is absent")
            })?;
        let right_im = output
            .destination_im(entry.right_destination_id)
            .ok_or_else(|| {
                RusticolError::integrity("contracted right amplitude destination is absent")
            })?;
        for point in 0..point_count {
            let contracted = entry.contract_real_bilinear(
                left_re[point],
                left_im[point],
                right_re[point],
                right_im[point],
            );
            for physical_helicity in physics.helicity_orbit_members(left_helicity) {
                if !recurrence_helicity_is_selected(
                    physics,
                    selected_helicities,
                    *physical_helicity,
                ) {
                    continue;
                }
                let scale = physics.manifest.helicities[*physical_helicity].coefficient
                    * normalization_factor;
                accumulate(point, *physical_helicity, scale * contracted);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn contract_symmetric_group_color_tile<T: ContractedAmplitudeTile>(
    output: &T,
    contraction: &RecurrenceColorContraction,
    reducer: &crate::recurrence::RuntimeSymmetricGroupColorContraction,
    workspace: &mut RuntimeSymmetricGroupColorWorkspace,
    destination_physics_helicity: &[usize],
    physics: &PhysicsRuntime,
    selected_helicities: Option<&BTreeSet<String>>,
    normalization_factor: f64,
    accumulate: &mut impl FnMut(usize, usize, f64),
) -> RusticolResult<()> {
    let point_count = output.point_count();
    let component_count = contraction.component_count() as usize;
    if reducer.local_group_count() != contraction.local_group_count() as usize {
        return Err(RusticolError::integrity(
            "symmetric-group recurrence reducer has the wrong local-group domain",
        ));
    }

    for component_index in 0..component_count {
        let representative_destination = contraction
            .ordered_destination_id(0, component_index)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "symmetric-group recurrence component has no amplitude destination",
                )
            })?;
        let helicity_index = *destination_physics_helicity
            .get(representative_destination as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "symmetric-group recurrence destination has no public helicity mapping",
                )
            })?;
        let helicity = physics
            .manifest
            .helicities
            .get(helicity_index)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "symmetric-group recurrence component references an absent helicity",
                )
            })?;
        if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0 {
            continue;
        }
        if recurrence_helicity_orbit_weight(physics, selected_helicities, helicity_index) == 0.0 {
            continue;
        }

        for local_group_index in 0..reducer.local_group_count() {
            let destination_id = contraction
                .ordered_destination_id(local_group_index, component_index)
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "symmetric-group recurrence local group has no amplitude destination",
                    )
                })?;
            if destination_physics_helicity
                .get(destination_id as usize)
                .copied()
                != Some(helicity_index)
                || output.destination_re(destination_id).is_none()
                || output.destination_im(destination_id).is_none()
            {
                return Err(RusticolError::integrity(
                    "symmetric-group recurrence local groups mix helicities or lack amplitudes",
                ));
            }
        }

        reducer.reduce_lanes(workspace, point_count, |local_group_index, point| {
            let destination_id = contraction
                .ordered_destination_id(local_group_index, component_index)
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "symmetric-group recurrence local group has no amplitude destination",
                    )
                })?;
            let real = output.destination_re(destination_id).ok_or_else(|| {
                RusticolError::integrity(
                    "symmetric-group recurrence real amplitude destination is absent",
                )
            })?;
            let imaginary = output.destination_im(destination_id).ok_or_else(|| {
                RusticolError::integrity(
                    "symmetric-group recurrence imaginary amplitude destination is absent",
                )
            })?;
            Ok((
                *real.get(point).ok_or_else(|| {
                    RusticolError::integrity(
                        "symmetric-group recurrence real amplitude tile is too short",
                    )
                })?,
                *imaginary.get(point).ok_or_else(|| {
                    RusticolError::integrity(
                        "symmetric-group recurrence imaginary amplitude tile is too short",
                    )
                })?,
            ))
        })?;

        for (point, contracted) in workspace.reduced(point_count)?.iter().copied().enumerate() {
            for physical_helicity in physics.helicity_orbit_members(helicity_index) {
                if !recurrence_helicity_is_selected(
                    physics,
                    selected_helicities,
                    *physical_helicity,
                ) {
                    continue;
                }
                let scale = physics.manifest.helicities[*physical_helicity].coefficient
                    * normalization_factor;
                accumulate(point, *physical_helicity, scale * contracted);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn contract_factorized_color_tile<T: ContractedAmplitudeTile>(
    output: &T,
    contraction: &RecurrenceColorContraction,
    factorization: &crate::recurrence::RuntimeFactorizedColorContraction,
    destination_physics_helicity: &[usize],
    physics: &PhysicsRuntime,
    selected_helicities: Option<&BTreeSet<String>>,
    normalization_factor: f64,
    color_transform_re: &mut [f64],
    color_transform_im: &mut [f64],
    accumulate: &mut impl FnMut(usize, usize, f64),
) -> RusticolResult<()> {
    let point_count = output.point_count();
    let local_group_count = contraction.local_group_count() as usize;
    let scratch_len = local_group_count.checked_mul(point_count).ok_or_else(|| {
        RusticolError::integrity("factorized recurrence color scratch length overflows")
    })?;
    if color_transform_re.len() < scratch_len || color_transform_im.len() < scratch_len {
        return Err(RusticolError::integrity(
            "factorized recurrence color workspace is smaller than the point tile",
        ));
    }
    let transform_re = &mut color_transform_re[..scratch_len];
    let transform_im = &mut color_transform_im[..scratch_len];
    let component_count = contraction.component_count() as usize;

    for component_index in 0..component_count {
        let representative_destination = contraction
            .ordered_destination_id(0, component_index)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "factorized recurrence component has no amplitude destination",
                )
            })?;
        let helicity_index = *destination_physics_helicity
            .get(representative_destination as usize)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "factorized recurrence destination has no public helicity mapping",
                )
            })?;
        let helicity = physics
            .manifest
            .helicities
            .get(helicity_index)
            .ok_or_else(|| {
                RusticolError::integrity(
                    "factorized recurrence color component references an absent helicity",
                )
            })?;
        if !helicity.computed || helicity.structural_zero || helicity.coefficient == 0.0 {
            continue;
        }
        if recurrence_helicity_orbit_weight(physics, selected_helicities, helicity_index) == 0.0 {
            continue;
        }

        for local_group_index in 0..local_group_count {
            let destination_id = contraction
                .ordered_destination_id(local_group_index, component_index)
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "factorized recurrence local group has no amplitude destination",
                    )
                })?;
            if destination_physics_helicity
                .get(destination_id as usize)
                .copied()
                != Some(helicity_index)
            {
                return Err(RusticolError::integrity(
                    "factorized recurrence local groups mix public helicities",
                ));
            }
            let source_re = output.destination_re(destination_id).ok_or_else(|| {
                RusticolError::integrity(
                    "factorized recurrence real amplitude destination is absent",
                )
            })?;
            let source_im = output.destination_im(destination_id).ok_or_else(|| {
                RusticolError::integrity(
                    "factorized recurrence imaginary amplitude destination is absent",
                )
            })?;
            let start = local_group_index * point_count;
            transform_re[start..start + point_count].copy_from_slice(source_re);
            transform_im[start..start + point_count].copy_from_slice(source_im);
        }

        walsh_transform_in_place(factorization, transform_re, transform_im, point_count)?;

        for entry in factorization.entries() {
            let left_start = entry.left_group_index as usize * point_count;
            let right_start = entry.right_group_index as usize * point_count;
            for point in 0..point_count {
                let product_re = transform_re[left_start + point].mul_add(
                    transform_re[right_start + point],
                    transform_im[left_start + point] * transform_im[right_start + point],
                );
                let product_im = transform_im[left_start + point].mul_add(
                    transform_re[right_start + point],
                    -transform_re[left_start + point] * transform_im[right_start + point],
                );
                let contracted = entry
                    .coefficient_re
                    .mul_add(product_re, -entry.coefficient_im * product_im);
                for physical_helicity in physics.helicity_orbit_members(helicity_index) {
                    if !recurrence_helicity_is_selected(
                        physics,
                        selected_helicities,
                        *physical_helicity,
                    ) {
                        continue;
                    }
                    let scale = physics.manifest.helicities[*physical_helicity].coefficient
                        * normalization_factor;
                    accumulate(point, *physical_helicity, scale * contracted);
                }
            }
        }
    }
    Ok(())
}

/// Apply the factorized colour basis' Walsh transform to local-group planes.
fn walsh_transform_in_place(
    factorization: &crate::recurrence::RuntimeFactorizedColorContraction,
    transform_re: &mut [f64],
    transform_im: &mut [f64],
    point_count: usize,
) -> RusticolResult<()> {
    if factorization.subgroup_order() == 4 {
        let amplitude_scale = factorization.amplitude_scale();
        for coset in factorization.cosets() {
            let [g0, g1, g2, g3] = <[u32; 4]>::try_from(coset.as_slice()).map_err(|_| {
                RusticolError::integrity(
                    "rank-two recurrence color factorization has a malformed coset",
                )
            })?;
            let starts = [
                g0 as usize * point_count,
                g1 as usize * point_count,
                g2 as usize * point_count,
                g3 as usize * point_count,
            ];
            for point in 0..point_count {
                let re0 = transform_re[starts[0] + point];
                let re1 = transform_re[starts[1] + point];
                let re2 = transform_re[starts[2] + point];
                let re3 = transform_re[starts[3] + point];
                let im0 = transform_im[starts[0] + point];
                let im1 = transform_im[starts[1] + point];
                let im2 = transform_im[starts[2] + point];
                let im3 = transform_im[starts[3] + point];
                let re01 = re0 + re1;
                let re23 = re2 + re3;
                let re01_difference = re0 - re1;
                let re23_difference = re2 - re3;
                let im01 = im0 + im1;
                let im23 = im2 + im3;
                let im01_difference = im0 - im1;
                let im23_difference = im2 - im3;
                transform_re[starts[0] + point] = (re01 + re23) * amplitude_scale;
                transform_re[starts[1] + point] =
                    (re01_difference + re23_difference) * amplitude_scale;
                transform_re[starts[2] + point] = (re01 - re23) * amplitude_scale;
                transform_re[starts[3] + point] =
                    (re01_difference - re23_difference) * amplitude_scale;
                transform_im[starts[0] + point] = (im01 + im23) * amplitude_scale;
                transform_im[starts[1] + point] =
                    (im01_difference + im23_difference) * amplitude_scale;
                transform_im[starts[2] + point] = (im01 - im23) * amplitude_scale;
                transform_im[starts[3] + point] =
                    (im01_difference - im23_difference) * amplitude_scale;
            }
        }
    } else {
        for coset in factorization.cosets() {
            let mut stride = 1usize;
            while stride < factorization.subgroup_order() {
                for start in (0..factorization.subgroup_order()).step_by(stride * 2) {
                    for offset in 0..stride {
                        let left_group = coset[start + offset] as usize;
                        let right_group = coset[start + stride + offset] as usize;
                        let left_start = left_group * point_count;
                        let right_start = right_group * point_count;
                        for point in 0..point_count {
                            let left_re = transform_re[left_start + point];
                            let right_re = transform_re[right_start + point];
                            let left_im = transform_im[left_start + point];
                            let right_im = transform_im[right_start + point];
                            transform_re[left_start + point] = left_re + right_re;
                            transform_re[right_start + point] = left_re - right_re;
                            transform_im[left_start + point] = left_im + right_im;
                            transform_im[right_start + point] = left_im - right_im;
                        }
                    }
                }
                stride *= 2;
            }
        }
    }
    Ok(())
}

/// Replay the latest tile's mixed-order closures and accumulate the LC
/// squared-order partials of the destinations recorded with their weights.
fn accumulate_lc_order_partials(
    scheduler: &mut DirectRecurrenceExecutionRuntime,
    state: Option<&mut RecurrenceOrderState>,
    catalog: &AmplitudeOrderCatalog,
    selector: Option<&DirectReplaySelectorPlan>,
    point_count: usize,
    partials: &mut [f64],
) -> RusticolResult<()> {
    let state = state
        .ok_or_else(|| RusticolError::integrity("order-resolved recurrence state is absent"))?;
    state.ensure_slot_capacity(scheduler.point_stride() as usize)?;
    scheduler.execute_amplitude_order_split(
        &state.split,
        selector,
        direct_point_count(point_count)?,
        &mut state.slots_re,
        &mut state.slots_im,
        &mut state.rows,
    )?;
    let output = scheduler
        .outputs()
        .ok_or_else(|| RusticolError::integrity("order-resolved recurrence tile is absent"))?;
    let point_stride = output.point_stride() as usize;
    for &(destination_id, weight) in &state.lc_weights {
        state.accumulate_lc_destination(
            catalog,
            output.storage_re(),
            output.storage_im(),
            destination_id,
            weight,
            point_stride,
            point_count,
            partials,
        )?;
    }
    Ok(())
}

/// Copy every amplitude component of the latest tile's `(source, physical)`
/// destinations into the dense contracted component planes, whose point
/// pitch is the scheduler's tile size whatever the tile's active layout.
fn copy_order_components(
    state: &mut RecurrenceOrderState,
    scheduler: &DirectRecurrenceExecutionRuntime,
    copies: impl Iterator<Item = (u32, u32)>,
    contraction: &RecurrenceColorContraction,
    point_count: usize,
) -> RusticolResult<()> {
    let output = scheduler
        .outputs()
        .ok_or_else(|| RusticolError::integrity("order-resolved recurrence tile is absent"))?;
    let point_stride = output.point_stride() as usize;
    let plane_stride = scheduler.point_tile_size() as usize;
    let component_stride = contraction.destination_count() as usize * plane_stride;
    let RecurrenceOrderState {
        split,
        slots_re,
        slots_im,
        components_re,
        components_im,
        ..
    } = state;
    for (source, physical) in copies {
        for component in 0..split.component_count() {
            let start = component as usize * component_stride + physical as usize * plane_stride;
            let (target_re, target_im) = (
                components_re
                    .get_mut(start..start + point_count)
                    .ok_or_else(|| RusticolError::integrity("order component plane is absent"))?,
                components_im
                    .get_mut(start..start + point_count)
                    .ok_or_else(|| RusticolError::integrity("order component plane is absent"))?,
            );
            match order_component(
                split,
                (slots_re, slots_im),
                (output.storage_re(), output.storage_im()),
                source,
                component,
                point_stride,
                point_count,
            )? {
                Some((real, imaginary)) => {
                    target_re.copy_from_slice(real);
                    target_im.copy_from_slice(imaginary);
                }
                None => {
                    target_re.fill(0.0);
                    target_im.fill(0.0);
                }
            }
        }
    }
    Ok(())
}

/// Helicity weight of one contracted colour component, or `None` when the
/// total path skips it.
fn contracted_helicity_scale(
    physics: &PhysicsRuntime,
    selected_helicities: Option<&BTreeSet<String>>,
    helicity_index: usize,
    normalization_factor: f64,
) -> RusticolResult<Option<f64>> {
    let helicity = physics
        .manifest
        .helicities
        .get(helicity_index)
        .ok_or_else(|| {
            RusticolError::integrity("contracted color entry references an absent public helicity")
        })?;
    if !helicity.computed
        || helicity.structural_zero
        || helicity.coefficient == 0.0
        || recurrence_helicity_orbit_weight(physics, selected_helicities, helicity_index) == 0.0
    {
        return Ok(None);
    }
    Ok(Some(
        physics
            .helicity_orbit_members(helicity_index)
            .iter()
            .filter(|member| {
                recurrence_helicity_is_selected(physics, selected_helicities, **member)
            })
            .map(|member| physics.manifest.helicities[*member].coefficient * normalization_factor)
            .sum(),
    ))
}

/// Squared coupling-order partials of one contracted tile from its dense
/// component planes, using each colour reducer's real-bilinear form on the
/// ordered amplitude-component pairs of every squared order.
#[allow(clippy::too_many_arguments)]
fn contract_color_tile_orders(
    state: &mut RecurrenceOrderState,
    catalog: &AmplitudeOrderCatalog,
    contraction: &RecurrenceColorContraction,
    destination_physics_helicity: &[usize],
    physics: &PhysicsRuntime,
    selected_helicities: Option<&BTreeSet<String>>,
    normalization_factor: f64,
    point_count: usize,
    point_stride: usize,
    partials: &mut [f64],
) -> RusticolResult<()> {
    let squared = catalog.squared_orders();
    let squared_count = squared.len();
    let destination_count = contraction.destination_count() as usize;
    let component_stride = destination_count * point_stride;
    let RecurrenceOrderState {
        components_re,
        components_im,
        transform_re,
        transform_im,
        symmetric_pairs,
        ..
    } = state;
    let parts = (0..catalog.components().len())
        .map(|part| ContractedReplayTile {
            values_re: &components_re[part * component_stride..(part + 1) * component_stride],
            values_im: &components_im[part * component_stride..(part + 1) * component_stride],
            point_count,
            point_stride,
            destination_count,
        })
        .collect::<Vec<_>>();
    let plane = |part: u32, destination_id: u32| {
        let tile = &parts[part as usize];
        tile.destination_re(destination_id)
            .zip(tile.destination_im(destination_id))
            .ok_or_else(|| RusticolError::integrity("order component destination is absent"))
    };
    let helicity_of = |destination_id: u32| {
        destination_physics_helicity
            .get(destination_id as usize)
            .copied()
            .ok_or_else(|| {
                RusticolError::integrity("contracted destination has no public helicity mapping")
            })
    };
    match contraction.runtime_reducer() {
        None => {
            for entry in contraction.runtime_entries() {
                let helicity_index = helicity_of(entry.left_destination_id)?;
                if helicity_of(entry.right_destination_id)? != helicity_index {
                    return Err(RusticolError::integrity(
                        "contracted color entry mixes public helicities",
                    ));
                }
                let Some(scale) = contracted_helicity_scale(
                    physics,
                    selected_helicities,
                    helicity_index,
                    normalization_factor,
                )?
                else {
                    continue;
                };
                for (squared_index, order) in squared.iter().enumerate() {
                    for &(left, right) in order.pairs() {
                        let (left_re, left_im) = plane(left, entry.left_destination_id)?;
                        let (right_re, right_im) = plane(right, entry.right_destination_id)?;
                        for point in 0..point_count {
                            partials[point * squared_count + squared_index] += scale
                                * entry.contract_real_bilinear(
                                    left_re[point],
                                    left_im[point],
                                    right_re[point],
                                    right_im[point],
                                );
                        }
                    }
                }
            }
        }
        Some(RuntimeColorContractionReducer::Walsh(factorization)) => {
            let local_group_count = contraction.local_group_count() as usize;
            let part_stride = local_group_count * point_count;
            for component_index in 0..contraction.component_count() as usize {
                let representative = contraction
                    .ordered_destination_id(0, component_index)
                    .ok_or_else(|| {
                        RusticolError::integrity(
                            "factorized recurrence component has no amplitude destination",
                        )
                    })?;
                let Some(scale) = contracted_helicity_scale(
                    physics,
                    selected_helicities,
                    helicity_of(representative)?,
                    normalization_factor,
                )?
                else {
                    continue;
                };
                for part in 0..parts.len() {
                    let region = part * part_stride..(part + 1) * part_stride;
                    let (region_re, region_im) =
                        (&mut transform_re[region.clone()], &mut transform_im[region]);
                    for local_group in 0..local_group_count {
                        let destination_id = contraction
                            .ordered_destination_id(local_group, component_index)
                            .ok_or_else(|| {
                                RusticolError::integrity(
                                    "factorized recurrence local group has no amplitude destination",
                                )
                            })?;
                        let (source_re, source_im) = plane(part as u32, destination_id)?;
                        let start = local_group * point_count;
                        region_re[start..start + point_count].copy_from_slice(source_re);
                        region_im[start..start + point_count].copy_from_slice(source_im);
                    }
                    walsh_transform_in_place(factorization, region_re, region_im, point_count)?;
                }
                for entry in factorization.entries() {
                    for (squared_index, order) in squared.iter().enumerate() {
                        for &(left, right) in order.pairs() {
                            let left_start = left as usize * part_stride
                                + entry.left_group_index as usize * point_count;
                            let right_start = right as usize * part_stride
                                + entry.right_group_index as usize * point_count;
                            for point in 0..point_count {
                                let (left_re, left_im) = (
                                    transform_re[left_start + point],
                                    transform_im[left_start + point],
                                );
                                let (right_re, right_im) = (
                                    transform_re[right_start + point],
                                    transform_im[right_start + point],
                                );
                                let product_re = left_re.mul_add(right_re, left_im * right_im);
                                let product_im = left_im.mul_add(right_re, -left_re * right_im);
                                partials[point * squared_count + squared_index] += scale
                                    * entry
                                        .coefficient_re
                                        .mul_add(product_re, -entry.coefficient_im * product_im);
                            }
                        }
                    }
                }
            }
        }
        Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
            let workspace = symmetric_pairs.as_mut().ok_or_else(|| {
                RusticolError::integrity("symmetric-group order workspace is absent")
            })?;
            let pairs = squared
                .iter()
                .map(|order| order.pairs())
                .collect::<Vec<_>>();
            for component_index in 0..contraction.component_count() as usize {
                let representative = contraction
                    .ordered_destination_id(0, component_index)
                    .ok_or_else(|| {
                        RusticolError::integrity(
                            "symmetric-group recurrence component has no amplitude destination",
                        )
                    })?;
                let Some(scale) = contracted_helicity_scale(
                    physics,
                    selected_helicities,
                    helicity_of(representative)?,
                    normalization_factor,
                )?
                else {
                    continue;
                };
                reducer.reduce_lane_pairs(workspace, point_count, &pairs, |part, group, lane| {
                    let destination_id = contraction
                        .ordered_destination_id(group, component_index)
                        .ok_or_else(|| {
                            RusticolError::integrity(
                                "symmetric-group recurrence local group has no amplitude destination",
                            )
                        })?;
                    let (real, imaginary) = plane(part as u32, destination_id)?;
                    Ok((real[lane], imaginary[lane]))
                })?;
                for squared_index in 0..squared_count {
                    for (point, value) in workspace
                        .reduced(squared_index, point_count)?
                        .iter()
                        .enumerate()
                    {
                        partials[point * squared_count + squared_index] += scale * value;
                    }
                }
            }
        }
    }
    Ok(())
}

fn union_destination_ids(
    plan: &DirectRecurrencePlan,
    public_flow_ids: &[u32],
) -> RusticolResult<Vec<u32>> {
    if plan.strategy() != RecurrenceStrategy::AllFlowUnion {
        return Err(RusticolError::integrity(
            "union destination mapping requires an all-flow-union plan",
        ));
    }
    let mut destination_by_sector = BTreeMap::new();
    for destination in plan.amplitude_destinations() {
        if destination.target_helicity_id_or_sentinel != DIRECT_NONE_U32 {
            return Err(RusticolError::integrity(
                "all-flow-union amplitude destination fixes a numerical helicity",
            ));
        }
        if destination_by_sector
            .insert(destination.target_sector_id, destination.id)
            .is_some()
        {
            return Err(RusticolError::integrity(
                "all-flow-union repeats a physical-flow destination",
            ));
        }
    }
    let result = public_flow_ids
        .iter()
        .map(|sector_id| {
            destination_by_sector
                .get(sector_id)
                .copied()
                .ok_or_else(|| {
                    RusticolError::integrity(
                        "all-flow-union public flow has no amplitude destination",
                    )
                })
        })
        .collect::<RusticolResult<Vec<_>>>()?;
    if result.iter().copied().collect::<BTreeSet<_>>()
        != destination_by_sector
            .values()
            .copied()
            .collect::<BTreeSet<_>>()
    {
        return Err(RusticolError::integrity(
            "all-flow-union amplitude destinations do not match the public flow axis",
        ));
    }
    Ok(result)
}

fn validate_replay_destination_helicity_mappings(
    plan: &DirectRecurrencePlan,
    replay_selectors: &[DirectReplaySelectorPlan],
    direct_helicity_to_physics: &[usize],
) -> RusticolResult<()> {
    for destination in plan.amplitude_destinations() {
        replay_target_helicity_index(
            destination.target_helicity_id_or_sentinel,
            plan.resolved_helicities().len(),
        )?;
    }

    for selector in replay_selectors {
        if selector.helicity_map().len() != plan.resolved_helicities().len() {
            return Err(RusticolError::integrity(format!(
                "recurrence replay flow {} has incomplete helicity coverage",
                selector.public_flow_id()
            )));
        }
        for mapped_direct_id in selector.helicity_map() {
            replay_mapped_direct_physics_helicity(direct_helicity_to_physics, *mapped_direct_id)?;
        }
    }
    Ok(())
}

/// Resolve selection in the physical helicity domain, after the requested
/// flow's relabelling. A parity/numerical alias requests its computed
/// representative's destination; a structural zero requests no work.
fn selected_replay_destination_ids(
    destinations: &[DirectAmplitudeDestinationDescriptor],
    representative_flow_id: u32,
    replay_helicity_map: &[u32],
    direct_helicity_to_physics: &[usize],
    reduction: LcSelectorReductionView<'_>,
    selected_helicities: Option<&BTreeSet<String>>,
) -> RusticolResult<Vec<u32>> {
    let mut selected = Vec::new();
    for destination in destinations {
        if destination.target_sector_id != representative_flow_id {
            continue;
        }
        let physics_helicity = replay_destination_physics_helicity(
            replay_helicity_map,
            direct_helicity_to_physics,
            destination.target_helicity_id_or_sentinel,
        )?;
        let helicity = reduction.helicity(physics_helicity);
        if helicity.computed
            && !helicity.structural_zero
            && helicity.coefficient != 0.0
            && reduction.helicity_orbit_weight(selected_helicities, physics_helicity) != 0.0
        {
            selected.push(destination.id);
        }
    }
    Ok(selected)
}

fn replay_destination_physics_helicity(
    replay_helicity_map: &[u32],
    direct_helicity_to_physics: &[usize],
    target_helicity_id_or_sentinel: u32,
) -> RusticolResult<usize> {
    let target_helicity_index =
        replay_target_helicity_index(target_helicity_id_or_sentinel, replay_helicity_map.len())?;
    let mapped_direct_id = replay_helicity_map[target_helicity_index];
    replay_mapped_direct_physics_helicity(direct_helicity_to_physics, mapped_direct_id)
}

fn replay_target_helicity_index(
    target_helicity_id_or_sentinel: u32,
    helicity_count: usize,
) -> RusticolResult<usize> {
    if target_helicity_id_or_sentinel == DIRECT_NONE_U32 {
        return Err(RusticolError::integrity(
            "topology-replay amplitude destination lacks a resolved helicity",
        ));
    }
    let target_helicity_index = target_helicity_id_or_sentinel as usize;
    if target_helicity_index >= helicity_count {
        return Err(RusticolError::integrity(
            "recurrence amplitude destination helicity is not replay-mapped",
        ));
    }
    Ok(target_helicity_index)
}

fn replay_mapped_direct_physics_helicity(
    direct_helicity_to_physics: &[usize],
    mapped_direct_id: u32,
) -> RusticolResult<usize> {
    direct_helicity_to_physics
        .get(mapped_direct_id as usize)
        .copied()
        .ok_or_else(|| {
            RusticolError::integrity("recurrence replay helicity has no public physics mapping")
        })
}

#[cfg(test)]
mod replay_destination_helicity_tests {
    use super::*;

    #[test]
    fn main_lane_refuses_pattern_resolved_all_flow_plans() {
        assert!(
            refuse_main_lane_pattern_resolved_all_flow(RecurrenceStrategy::AllFlowUnion, true)
                .is_err()
        );
        for strategy in [
            RecurrenceStrategy::TopologyReplay,
            RecurrenceStrategy::ContractedColorUnion,
        ] {
            refuse_main_lane_pattern_resolved_all_flow(strategy, true).unwrap();
        }
        refuse_main_lane_pattern_resolved_all_flow(RecurrenceStrategy::AllFlowUnion, false)
            .unwrap();
    }

    #[test]
    fn pattern_selection_sums_selected_patterns_per_sector_helicity_before_squaring() {
        let destinations = [(0, 0), (0, 0), (0, 1), (1, 1)]
            .into_iter()
            .enumerate()
            .map(
                |(id, (sector, helicity))| DirectAmplitudeDestinationDescriptor {
                    closure_row_start: 0,
                    id: id as u32,
                    target_sector_id: sector,
                    target_helicity_id_or_sentinel: helicity,
                    closure_row_count: 1,
                    selector_domain_id: 0,
                },
            )
            .collect::<Vec<_>>();
        let real = [[1.0, 2.0], [10.0, 20.0], [3.0, 4.0], [5.0, 6.0]];
        let imaginary = [[0.5, 0.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0]];
        let amplitudes = || {
            destinations.iter().map(|destination| {
                Ok(DirectRecurrenceAmplitudeView {
                    destination,
                    real: &real[destination.id as usize],
                    imaginary: &imaginary[destination.id as usize],
                })
            })
        };
        let mut selection = PatternSelection {
            destination_patterns: vec![0, 1, 1, 0].into_boxed_slice(),
            group_by_destination: vec![0, 0, 1, 1].into_boxed_slice(),
            group_count: 2,
            signs: vec![1.0, 1.0].into_boxed_slice(),
            combined_re: Vec::new(),
            combined_im: Vec::new(),
        };
        let run = |selection: &mut PatternSelection| {
            let mut visited = Vec::new();
            selection
                .visit(None, amplitudes(), 2, |destination, re, im| {
                    visited.push((destination.id, re.to_vec(), im.to_vec()));
                    Ok(())
                })
                .unwrap();
            visited
        };
        assert_eq!(
            run(&mut selection),
            [
                (0, vec![11.0, 22.0], vec![0.5, 1.0]),
                (2, vec![3.0, 4.0], vec![0.0, 0.0]),
                (3, vec![5.0, 6.0], vec![1.0, 1.0]),
            ]
        );
        selection.select(&[1], &[-1]).unwrap();
        assert_eq!(
            run(&mut selection),
            [
                (0, vec![-10.0, -20.0], vec![-0.0, -1.0]),
                (2, vec![-3.0, -4.0], vec![-0.0, -0.0]),
            ]
        );
        // A replayed flow relabels the representative's patterns 0 <-> 1.
        let mut mapped = Vec::new();
        selection
            .visit(Some(&[1, 0]), amplitudes(), 2, |destination, re, _| {
                mapped.push((destination.id, re.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(mapped, [(0, vec![-1.0, -2.0]), (3, vec![-5.0, -6.0])]);
        assert!(selection.select(&[2], &[1]).is_err());
        assert!(selection.select(&[0, 0], &[1, 1]).is_err());
    }

    #[test]
    fn pattern_groups_restricted_to_points_equal_the_full_sums_there() {
        let destinations = [(0, 0), (0, 0), (0, 0), (1, 1), (1, 1)]
            .into_iter()
            .enumerate()
            .map(
                |(id, (sector, helicity))| DirectAmplitudeDestinationDescriptor {
                    closure_row_start: 0,
                    id: id as u32,
                    target_sector_id: sector,
                    target_helicity_id_or_sentinel: helicity,
                    closure_row_count: 1,
                    selector_domain_id: 0,
                },
            )
            .collect::<Vec<_>>();
        // Inexact values, so a different operation order would show bitwise.
        let plane = |seed: f64| {
            (0..7)
                .map(|p| (seed + p as f64).sin() / 3.0)
                .collect::<Vec<_>>()
        };
        let real = (0..5).map(|d| plane(d as f64)).collect::<Vec<_>>();
        let imaginary = (0..5).map(|d| plane(10.0 + d as f64)).collect::<Vec<_>>();
        let amplitudes = || {
            destinations.iter().map(|destination| {
                Ok(DirectRecurrenceAmplitudeView {
                    destination,
                    real: &real[destination.id as usize],
                    imaginary: &imaginary[destination.id as usize],
                })
            })
        };
        let patterns = [0, 1, 2, 0, 2];
        let signs = [1.0, -1.0, 1.0];
        let run = |points: Option<&[u32]>, re: &mut Vec<f64>, im: &mut Vec<f64>| {
            let mut visited = Vec::new();
            visit_pattern_groups(
                &patterns,
                None,
                &signs,
                re,
                im,
                amplitudes(),
                7,
                points,
                |d, r, i| {
                    visited.push((d.id, r.to_vec(), i.to_vec()));
                    Ok(())
                },
            )
            .unwrap();
            visited
        };
        let full = run(None, &mut Vec::new(), &mut Vec::new());
        // Stale workspace from an earlier selection must not leak into listed points.
        let (mut re, mut im) = (vec![f64::NAN; 7], vec![f64::NAN; 7]);
        let points = [1_u32, 4, 6];
        let restricted = run(Some(&points), &mut re, &mut im);
        assert_eq!(full.len(), restricted.len());
        for ((id, full_re, full_im), (restricted_id, re, im)) in full.iter().zip(&restricted) {
            assert_eq!(id, restricted_id);
            for point in points.map(|point| point as usize) {
                assert_eq!(full_re[point].to_bits(), re[point].to_bits());
                assert_eq!(full_im[point].to_bits(), im[point].to_bits());
            }
        }
    }

    fn auxiliary_physical_destinations(count: u32) -> Vec<DirectAmplitudeDestinationDescriptor> {
        (0..count)
            .map(|id| DirectAmplitudeDestinationDescriptor {
                closure_row_start: 0,
                id,
                target_sector_id: id,
                target_helicity_id_or_sentinel: DIRECT_NONE_U32,
                // A destination without closure rows is a zero colour flow.
                closure_row_count: 1,
                selector_domain_id: 0,
            })
            .collect()
    }

    #[test]
    fn primary_local_color_view_uses_dense_owner_ranks_and_supports_expanded_one_component() {
        let contraction =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13)
                .with_sparse_sector_domain_for_runtime_test();
        let mut auxiliary = auxiliary_physical_destinations(13);
        for destination in &mut auxiliary {
            destination.id = 12 - destination.id;
        }
        auxiliary.reverse();
        let view = primary_local_color_destination_map(&contraction, &auxiliary, None).unwrap();
        assert_eq!(
            view.auxiliary_destination_by_local_group.as_ref(),
            &[12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
        );

        let expanded = RecurrenceColorContraction::expanded_identity_for_runtime_test();
        let expanded_view = primary_local_color_destination_map(
            &expanded,
            &auxiliary_physical_destinations(1),
            None,
        )
        .unwrap();
        assert_eq!(
            expanded_view.auxiliary_destination_by_local_group.as_ref(),
            &[0]
        );
        assert_eq!(
            expanded_view.local_group_by_primary_destination.as_ref(),
            &[0]
        );
    }

    #[test]
    fn sparse_primary_local_color_view_takes_the_union_of_the_helicity_blocks() {
        let contraction =
            RecurrenceColorContraction::expanded_incomplete_helicity_blocks_for_runtime_test(false);
        let mut auxiliary = auxiliary_physical_destinations(2);
        auxiliary[0].id = 7;
        auxiliary[1].id = 3;
        let view = primary_local_color_destination_map(&contraction, &auxiliary, None).unwrap();
        assert_eq!(view.auxiliary_destination_by_local_group.as_ref(), &[7, 3]);
        assert_eq!(
            view.local_group_by_primary_destination.as_ref(),
            &[0, 0, 0, 0, 1]
        );
        let entries = view.sparse_entries.as_deref().unwrap();
        // One diagonal entry per sector, one cross entry, oriented sector 0 ->
        // sector 1 and so conjugated.
        assert_eq!(entries.len(), 3);
        assert_eq!(
            (
                entries[0].left_destination_id,
                entries[0].right_destination_id
            ),
            (7, 7)
        );
        assert_eq!(
            (
                entries[1].left_destination_id,
                entries[1].right_destination_id,
                entries[1].coefficient_re,
                entries[1].coefficient_im
            ),
            (7, 3, 6.0, -1.0)
        );
        assert_eq!(
            (
                entries[2].left_destination_id,
                entries[2].right_destination_id
            ),
            (3, 3)
        );
        // A sector without any group, or a colour matrix that differs between
        // helicity components, fails closed.
        assert!(
            primary_local_color_destination_map(
                &contraction,
                &auxiliary_physical_destinations(3),
                None
            )
            .is_err()
        );
        let conflicting =
            RecurrenceColorContraction::expanded_incomplete_helicity_blocks_for_runtime_test(true);
        let error = match primary_local_color_destination_map(&conflicting, &auxiliary, None) {
            Ok(_) => panic!("a helicity-dependent colour matrix must fail closed"),
            Err(error) => error,
        };
        assert!(
            error
                .message()
                .contains("differs between helicity components")
        );
    }

    #[test]
    fn primary_local_color_view_skips_zero_colour_flow_destinations() {
        // Sector 5 of 14 is a certified zero colour flow: its selector
        // destination owns no closure rows and has no primary local group.
        let contraction =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13)
                .with_sparse_sector_domain_for_runtime_test();
        let mut auxiliary = auxiliary_physical_destinations(14);
        auxiliary[5].closure_row_count = 0;
        let view = primary_local_color_destination_map(&contraction, &auxiliary, None).unwrap();
        assert_eq!(
            view.auxiliary_destination_by_local_group.as_ref(),
            &[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13]
        );
        // Without the zero flow, one destination too many; a zero flow must
        // still keep its destination (dense owner sectors).
        auxiliary[5].closure_row_count = 1;
        assert!(primary_local_color_destination_map(&contraction, &auxiliary, None).is_err());
        let mut without = auxiliary_physical_destinations(14);
        without[5].closure_row_count = 0;
        without.remove(13);
        assert!(primary_local_color_destination_map(&contraction, &without, None).is_err());
    }

    #[test]
    fn selector_local_color_view_keeps_zero_colour_flow_owners() {
        // The selector-only contraction covers every owner sector, zero flows too.
        let contraction =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13)
                .with_sparse_sector_domain_for_runtime_test();
        let mut auxiliary = auxiliary_physical_destinations(13);
        auxiliary[5].closure_row_count = 0;
        let view = local_color_destination_map(&contraction, &auxiliary, None, false).unwrap();
        assert_eq!(
            view.auxiliary_destination_by_local_group.as_ref(),
            (0..13).collect::<Vec<u32>>().as_slice()
        );
        assert!(primary_local_color_destination_map(&contraction, &auxiliary, None).is_err());
    }

    #[test]
    fn primary_local_color_view_rejects_reordered_auxiliary_sector_identity() {
        let contraction =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13)
                .with_sparse_sector_domain_for_runtime_test();
        let mut auxiliary = auxiliary_physical_destinations(13);
        auxiliary[0].target_sector_id = 1;
        let error = match primary_local_color_destination_map(&contraction, &auxiliary, None) {
            Ok(_) => panic!("duplicate/missing dense auxiliary owner must fail closed"),
            Err(error) => error,
        };
        assert!(
            error
                .message()
                .contains("repeats an auxiliary physical sector")
        );
    }

    #[test]
    fn primary_local_color_view_maps_owners_to_pattern_groups() {
        let contraction =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13)
                .with_sparse_sector_domain_for_runtime_test();
        // Even owners carry two patterns, odd owners one; one group per owner.
        let mut auxiliary = Vec::new();
        let mut groups = Vec::new();
        for sector in 0..13_u32 {
            for _ in 0..(2 - sector % 2) {
                auxiliary.push(DirectAmplitudeDestinationDescriptor {
                    closure_row_start: 0,
                    id: auxiliary.len() as u32,
                    target_sector_id: sector,
                    target_helicity_id_or_sentinel: DIRECT_NONE_U32,
                    closure_row_count: 1,
                    selector_domain_id: 0,
                });
                groups.push(sector);
            }
        }
        let view =
            primary_local_color_destination_map(&contraction, &auxiliary, Some((&groups, 13)))
                .unwrap();
        assert_eq!(
            view.auxiliary_destination_by_local_group.as_ref(),
            (0..13).collect::<Vec<u32>>().as_slice()
        );
        // Without pattern groups the repeated owners are refused, as before.
        assert!(primary_local_color_destination_map(&contraction, &auxiliary, None).is_err());
        // An owner split over two groups is a repeated sector.
        let mut split = groups.clone();
        split[1] = 1;
        let error =
            match primary_local_color_destination_map(&contraction, &auxiliary, Some((&split, 13)))
            {
                Ok(_) => panic!("an owner in two pattern groups must fail closed"),
                Err(error) => error,
            };
        assert!(
            error
                .message()
                .contains("repeats an auxiliary physical sector")
        );
    }

    struct PlaneTile {
        planes: Vec<(Vec<f64>, Vec<f64>)>,
        points: usize,
    }

    impl ContractedAmplitudeTile for PlaneTile {
        fn point_count(&self) -> usize {
            self.points
        }
        fn destination_re(&self, destination_id: u32) -> Option<&[f64]> {
            self.planes
                .get(destination_id as usize)
                .map(|plane| &plane.0[..])
        }
        fn destination_im(&self, destination_id: u32) -> Option<&[f64]> {
            self.planes
                .get(destination_id as usize)
                .map(|plane| &plane.1[..])
        }
    }

    #[test]
    fn companion_pattern_combine_uses_each_points_signs_and_skips_zero_signs() {
        // Destinations (group, pattern): (0, 0), (0, 1), (1, 1); pattern 1 of point 1
        // is non-finite and must never be multiplied by its zero sign.
        let tile = PlaneTile {
            planes: vec![
                (vec![1.0, 2.0, 3.0], vec![0.5, 0.5, 0.5]),
                (vec![10.0, f64::INFINITY, 30.0], vec![1.0, f64::NAN, 3.0]),
                (vec![7.0, 8.0, 9.0], vec![0.0, 0.0, 0.0]),
            ],
            points: 3,
        };
        let (a, b, c) = ([1.0, -1.0], [1.0, 0.0], [0.0, 1.0]);
        let rows: [&[f64]; 3] = [&a, &b, &c];
        let (mut re, mut im) = (vec![f64::NAN; 2], vec![f64::NAN; 2]);
        let combined =
            combine_companion_patterns(&tile, &[0, 1, 1], &[0, 0, 1], 2, &rows, &mut re, &mut im)
                .unwrap();
        assert_eq!(combined.destination_re(0).unwrap(), &[-9.0, 2.0, 30.0]);
        assert_eq!(combined.destination_im(0).unwrap(), &[-0.5, 0.5, 3.0]);
        assert_eq!(combined.destination_re(1).unwrap(), &[-7.0, 0.0, 9.0]);
        assert_eq!(combined.destination_im(1).unwrap(), &[0.0, 0.0, 0.0]);
        // One sign row serves every point; a group without selected patterns is zero.
        let uniform: [&[f64]; 1] = [&b];
        let combined = combine_companion_patterns(
            &tile,
            &[0, 1, 1],
            &[0, 0, 1],
            2,
            &uniform,
            &mut re,
            &mut im,
        )
        .unwrap();
        assert_eq!(combined.destination_re(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(combined.destination_re(1).unwrap(), &[0.0, 0.0, 0.0]);
        let wrong: [&[f64]; 2] = [&a, &b];
        assert!(
            combine_companion_patterns(&tile, &[0, 1, 1], &[0, 0, 1], 2, &wrong, &mut re, &mut im)
                .is_err()
        );
    }

    /// Per-lane scales equal uniform scales bitwise in every reducer: the same
    /// product per point, only read from a slice.
    #[test]
    fn per_lane_scale_equals_uniform_scale_bitwise() {
        let contractions = [
            RecurrenceColorContraction::expanded_identity_for_runtime_test(),
            crate::recurrence::klein_four_walsh_color_contraction_fixture(),
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13),
        ];
        let points = 5;
        let scales = [0.75, -1.25, 3.0e-3, 2.5, -0.5];
        for contraction in contractions {
            let groups = contraction.local_group_count() as usize;
            let destinations = (contraction.destination_count() as usize).max(groups);
            let view = PrimaryLocalColorViewV1 {
                auxiliary_destination_by_local_group: (0..groups as u32).collect(),
                local_group_by_primary_destination: (0..destinations as u32)
                    .map(|destination| {
                        if (destination as usize) < groups {
                            destination
                        } else {
                            DIRECT_NONE_U32
                        }
                    })
                    .collect(),
                sparse_entries: None,
            };
            let tile = PlaneTile {
                planes: (0..destinations)
                    .map(|destination| {
                        (
                            (0..points)
                                .map(|point| {
                                    ((destination * 7 + point * 3) % 11) as f64 / 3.0 - 1.5
                                })
                                .collect(),
                            (0..points)
                                .map(|point| ((destination * 5 + point) % 13) as f64 / 7.0 - 0.5)
                                .collect(),
                        )
                    })
                    .collect(),
                points,
            };
            let run = |scale: LaneScale<'_>| {
                let mut transform_re = vec![0.0; groups * points];
                let mut transform_im = vec![0.0; groups * points];
                let mut workspace = match contraction.runtime_reducer() {
                    Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
                        Some(reducer.workspace(points).unwrap())
                    }
                    _ => None,
                };
                let mut values = vec![0.0; points];
                contract_primary_local_color_tile(
                    &tile,
                    &contraction,
                    &view,
                    scale,
                    &mut transform_re,
                    &mut transform_im,
                    workspace.as_mut(),
                    None,
                    |point, value| values[point] += value,
                )
                .unwrap();
                values
            };
            let per_lane = run(LaneScale::PerLane(&scales));
            for (point, scale) in scales.iter().enumerate() {
                let uniform = run(LaneScale::Uniform(*scale));
                assert_eq!(per_lane[point].to_bits(), uniform[point].to_bits());
            }
        }
    }

    #[test]
    fn persisted_companion_census_keeps_legacy_outer_contract() {
        let cold = RecurrenceNativeRuntime::persisted_helicity_selector_state_census(
            "gg_to_gg",
            PersistedHelicityFamilyCacheCensusV1::default(),
            None,
        );
        assert_eq!(cold["kind"], "rusticol-on-the-fly-runtime-state-census-v1");
        assert_eq!(cold["family_cache_policy"], "last-family-only");
        assert_eq!(cold["family_cache_limit"], 1);
        assert_eq!(cold["retained_family_count"], 0);
        assert_eq!(cold["retained_executor_handle_count"], 0);
        assert!(cold["active_family_union_census"].is_null());

        let warm = RecurrenceNativeRuntime::persisted_helicity_selector_state_census(
            "gg_to_gg",
            PersistedHelicityFamilyCacheCensusV1 {
                resolved_helicity_count: 4,
                retained_family_count: 1,
                retained_row_count: 17,
                active_resolved_helicity_id: Some(2),
            },
            Some(PersistedHelicityFamilyInspectionCensusV1 {
                query_count: 3,
                union_unique_current_count: 5,
                union_unique_current_component_count: 9,
                union_source_rows: 2,
                union_contribution_rows: 7,
                union_finalization_rows: 2,
                union_closure_rows: 3,
                union_amplitude_destination_count: 3,
                union_source_executor_call_groups: 1,
                union_contribution_executor_call_groups: 2,
                union_finalization_executor_call_groups: 1,
                union_closure_executor_call_groups: 1,
                semantic_executor_binding_count: 4,
            }),
        );
        assert_eq!(warm["process_preparation_count"], 1);
        assert_eq!(warm["retained_family_count"], 1);
        assert_eq!(warm["retained_selection_count"], 1);
        assert_eq!(warm["retained_request_count"], 3);
        assert_eq!(warm["retained_amplitude_destination_count"], 3);
        assert_eq!(warm["retained_executor_handle_count"], 1);
        assert_eq!(warm["semantic_executor_binding_count"], 4);
        assert_eq!(
            warm["active_family_union_census"]["union_unique_current_count"],
            5
        );
        assert_eq!(warm["active_family_union_census"]["union_closure_rows"], 3);
        let fields = warm
            .as_object()
            .expect("persisted census must be an object")
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            fields,
            BTreeSet::from([
                "kind",
                "process_id",
                "family_cache_policy",
                "family_cache_limit",
                "process_preparation_count",
                "retained_family_count",
                "pending_family_count",
                "retained_selection_count",
                "retained_request_count",
                "retained_amplitude_destination_count",
                "retained_executor_handle_count",
                "retained_query_local_trace_count",
                "retained_embedded_lookup_key_count",
                "semantic_executor_binding_count",
                "active_family_union_census",
            ])
        );
    }

    #[test]
    fn prepared_parameter_projection_validates_before_modifying_planes() {
        let defaults = [
            crate::EagerComplex64::new(1.0, -1.0),
            crate::EagerComplex64::new(2.0, -2.0),
        ];
        let runtime_values = [11.0, 22.0];
        let mut real = [91.0, 92.0];
        let mut imaginary = [-91.0, -92.0];
        let invalid = [PreparedParameterProjectionEntry {
            runtime_slot: 2,
            prepared_slot: 0,
            component: 0,
        }];

        initialize_prepared_parameter_planes(
            &defaults,
            &invalid,
            &runtime_values,
            &mut real,
            &mut imaginary,
        )
        .expect_err("invalid projection must fail closed");
        assert_eq!(real, [91.0, 92.0]);
        assert_eq!(imaginary, [-91.0, -92.0]);

        let projection = [
            PreparedParameterProjectionEntry {
                runtime_slot: 1,
                prepared_slot: 0,
                component: 0,
            },
            PreparedParameterProjectionEntry {
                runtime_slot: 0,
                prepared_slot: 1,
                component: 1,
            },
        ];
        initialize_prepared_parameter_planes(
            &defaults,
            &projection,
            &runtime_values,
            &mut real,
            &mut imaginary,
        )
        .unwrap();
        assert_eq!(real, [22.0, 2.0]);
        assert_eq!(imaginary, [-1.0, 11.0]);
    }

    #[test]
    fn resolved_lc_output_layout_is_point_helicity_color_major() {
        let layout = LcResolvedOutputLayout::new(2, 3, 4).unwrap();
        assert_eq!(layout.output_len().unwrap(), 24);
        assert_eq!(layout.index(0, 0, 0).unwrap(), 0);
        assert_eq!(layout.index(0, 1, 0).unwrap(), 4);
        assert_eq!(layout.index(1, 0, 0).unwrap(), 12);
        assert_eq!(layout.index(1, 2, 3).unwrap(), 23);
        assert!(layout.index(2, 0, 0).is_err());
        assert!(LcResolvedOutputLayout::new(1, 0, 1).is_err());
    }

    #[test]
    fn compact_lc_selector_reduction_view_matches_topology_replay_semantics() {
        let helicities = vec![
            crate::Helicity {
                id: "h0".into(),
                index: 0,
                values: vec![1, -1],
                computed: true,
                structural_zero: false,
                representative_id: "h0".into(),
                coefficient: 0.25,
            },
            crate::Helicity {
                id: "h1".into(),
                index: 1,
                values: vec![-1, 1],
                computed: false,
                structural_zero: false,
                representative_id: "h0".into(),
                coefficient: 0.75,
            },
        ];
        let colors = vec![
            crate::ColorComponent::LcFlow(crate::LcColorFlow {
                id: "c0".into(),
                index: 0,
                word: vec![0, 1],
                computed: true,
                representative_id: "c0".into(),
                coefficient: 2.0,
            }),
            crate::ColorComponent::LcFlow(crate::LcColorFlow {
                id: "c1".into(),
                index: 1,
                word: vec![1, 0],
                computed: false,
                representative_id: "c0".into(),
                coefficient: 3.0,
            }),
        ];
        let helicity_ids = BTreeMap::from([("h0".into(), 0), ("h1".into(), 1)]);
        let color_ids = BTreeMap::from([("c0".into(), 0), ("c1".into(), 1)]);
        let orbits = vec![vec![0, 1], Vec::new()];
        let view = LcSelectorReductionView::from_parts(
            &helicities,
            &colors,
            &helicity_ids,
            &color_ids,
            &orbits,
        );
        let selected_helicities = BTreeSet::from(["h1".to_string()]);
        let selected_colors = BTreeSet::from(["c0".to_string()]);

        view.validate_selector_ids(Some(&selected_helicities), Some(&selected_colors))
            .unwrap();
        assert_eq!(
            view.selected_helicity_indices(Some(&selected_helicities))
                .unwrap(),
            [1]
        );
        assert_eq!(
            view.selected_color_indices(Some(&selected_colors)).unwrap(),
            [0]
        );
        assert_eq!(view.helicity_orbit_weight(None, 0), 1.0);
        assert_eq!(
            view.helicity_orbit_weight(Some(&selected_helicities), 0),
            0.75
        );
        assert!(view.color_is_computed(0));
        assert!(!view.color_is_computed(1));
        assert!(view.color_is_selected(Some(&selected_colors), 0));
        assert!(
            view.validate_selector_ids(Some(&BTreeSet::from(["missing".into()])), None)
                .is_err()
        );
    }

    #[test]
    fn selected_replay_destinations_follow_flow_permutation_and_physical_orbits() {
        let helicities = (0..5)
            .map(|index| crate::Helicity {
                id: format!("h{index}"),
                index,
                values: Vec::new(),
                computed: !matches!(index, 1 | 3),
                structural_zero: index == 3,
                representative_id: format!("h{}", if index == 1 { 0 } else { index }),
                coefficient: if index == 4 { 0.0 } else { 1.0 },
            })
            .collect::<Vec<_>>();
        let helicity_ids = helicities
            .iter()
            .enumerate()
            .map(|(index, helicity)| (helicity.id.clone(), index))
            .collect::<BTreeMap<_, _>>();
        let colors = BTreeMap::new();
        let orbits = vec![vec![0, 1], vec![], vec![2], vec![], vec![4]];
        let reduction =
            LcSelectorReductionView::from_parts(&helicities, &[], &helicity_ids, &colors, &orbits);
        let mut destinations = (0..4)
            .map(|id| DirectAmplitudeDestinationDescriptor {
                id,
                target_sector_id: 7,
                target_helicity_id_or_sentinel: id,
                closure_row_start: 0,
                closure_row_count: 0,
                selector_domain_id: 0,
            })
            .collect::<Vec<_>>();
        destinations.push(DirectAmplitudeDestinationDescriptor {
            id: 4,
            target_sector_id: 8,
            target_helicity_id_or_sentinel: 0,
            closure_row_start: 0,
            closure_row_count: 0,
            selector_domain_id: 0,
        });
        let selected = |ids: &[&str]| {
            selected_replay_destination_ids(
                &destinations,
                7,
                &[1, 0, 2, 3],
                &[0, 2, 3, 4],
                reduction,
                Some(&ids.iter().map(|id| (*id).to_string()).collect()),
            )
            .unwrap()
        };

        // Selecting an uncomputed physical alias must retain the current of
        // its computed representative, after the non-identity flow map.
        assert_eq!(selected(&["h1"]), [1]);
        assert_eq!(selected(&["h0"]), [1]);
        assert_eq!(selected(&["h2"]), [0]);
        assert_eq!(selected(&["h1", "h2"]), [0, 1]);
        assert_eq!(selected(&["h0", "h1"]), [1]);
        assert!(selected(&["h3"]).is_empty());
        assert!(selected(&["h4"]).is_empty());
        assert!(selected(&[]).is_empty());
        let invalid = BTreeSet::from(["not-a-helicity".to_string()]);
        assert!(
            reduction
                .validate_selector_ids(Some(&invalid), None)
                .is_err()
        );
    }

    #[test]
    fn unprofiled_replay_selected_colors_are_sorted_by_public_index() {
        let helicity_ids = BTreeMap::new();
        let color_ids = BTreeMap::from([
            ("alpha".to_string(), 4),
            ("middle".to_string(), 0),
            ("zeta".to_string(), 2),
        ]);
        let view = LcSelectorReductionView::from_parts(&[], &[], &helicity_ids, &color_ids, &[]);
        let selected = BTreeSet::from([
            "alpha".to_string(),
            "middle".to_string(),
            "zeta".to_string(),
        ]);
        let mut scratch = vec![usize::MAX];

        view.retain_selected_color_indices(&selected, &mut scratch)
            .unwrap();

        assert_eq!(scratch, [0, 2, 4]);
        let mut visited = Vec::new();
        visit_replay_color_indices(5, Some(&scratch), |color_index| {
            visited.push(color_index);
            Ok(())
        })
        .unwrap();
        assert_eq!(visited, scratch);
    }

    #[test]
    fn unprofiled_replay_all_colors_keep_public_axis_order() {
        let mut visited = Vec::new();
        visit_replay_color_indices(4, None, |color_index| {
            visited.push(color_index);
            Ok(())
        })
        .unwrap();
        assert_eq!(visited, [0, 1, 2, 3]);
    }

    #[test]
    fn unprofiled_replay_color_scratch_retains_allocation() {
        let helicity_ids = BTreeMap::new();
        let color_ids = BTreeMap::from([
            ("c0".to_string(), 0),
            ("c1".to_string(), 1),
            ("c2".to_string(), 2),
            ("c3".to_string(), 3),
        ]);
        let view = LcSelectorReductionView::from_parts(&[], &[], &helicity_ids, &color_ids, &[]);
        let all = BTreeSet::from([
            "c0".to_string(),
            "c1".to_string(),
            "c2".to_string(),
            "c3".to_string(),
        ]);
        let subset = BTreeSet::from(["c1".to_string(), "c3".to_string()]);
        let mut scratch = Vec::new();

        view.retain_selected_color_indices(&all, &mut scratch)
            .unwrap();
        let capacity = scratch.capacity();
        let allocation = scratch.as_ptr();
        view.retain_selected_color_indices(&subset, &mut scratch)
            .unwrap();

        assert_eq!(scratch, [1, 3]);
        assert_eq!(scratch.capacity(), capacity);
        assert_eq!(scratch.as_ptr(), allocation);
    }

    #[test]
    fn composes_distinct_replay_flow_permutations_without_destination_tables() {
        let direct_helicity_to_physics = [2, 0, 1];
        let flow_zero = [0, 1, 2];
        let flow_one = [2, 0, 1];

        for (replay_helicity_map, expected) in
            [(&flow_zero[..], [2, 0, 1]), (&flow_one[..], [1, 2, 0])]
        {
            let actual = (0..3)
                .map(|target_helicity_id| {
                    replay_destination_physics_helicity(
                        replay_helicity_map,
                        &direct_helicity_to_physics,
                        target_helicity_id,
                    )
                    .expect("compose authenticated replay and physics mappings")
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn rejects_absent_or_out_of_range_replay_helicity_mappings() {
        let missing = replay_destination_physics_helicity(&[0], &[0], DIRECT_NONE_U32)
            .expect_err("sentinel destination helicity must fail closed");
        assert_eq!(
            missing.message(),
            "topology-replay amplitude destination lacks a resolved helicity"
        );

        let incomplete = replay_destination_physics_helicity(&[0], &[0], 1)
            .expect_err("incomplete replay permutation must fail closed");
        assert_eq!(
            incomplete.message(),
            "recurrence amplitude destination helicity is not replay-mapped"
        );

        let out_of_range = replay_destination_physics_helicity(&[1], &[0], 0)
            .expect_err("out-of-range direct helicity must fail closed");
        assert_eq!(
            out_of_range.message(),
            "recurrence replay helicity has no public physics mapping"
        );
    }

    #[test]
    fn symmetric_group_recurrence_workspace_is_lazy_and_first_allocation_is_bounded() {
        let contraction =
            RecurrenceColorContraction::symmetric_group_s3_for_runtime_test((0..13).collect(), 13);
        let RuntimeColorContractionReducer::SymmetricGroupFourier(reducer) =
            contraction.runtime_reducer().unwrap()
        else {
            panic!("expected symmetric-group runtime reducer")
        };
        let (effective_point_tile_size, workspace) =
            lazy_symmetric_group_workspace_for_point_tile(reducer, 5).unwrap();
        assert_eq!(effective_point_tile_size, 5);
        assert!(workspace.is_none());

        let mut workspace = None;
        ensure_symmetric_group_color_workspace_capacity(&mut workspace, reducer, 1).unwrap();
        assert_eq!(workspace.as_ref().unwrap().lane_capacity(), 1);

        ensure_symmetric_group_color_workspace_capacity(&mut workspace, reducer, 1).unwrap();
        assert_eq!(workspace.as_ref().unwrap().lane_capacity(), 1);

        ensure_symmetric_group_color_workspace_capacity(&mut workspace, reducer, 3).unwrap();
        assert_eq!(workspace.as_ref().unwrap().lane_capacity(), 3);

        ensure_symmetric_group_color_workspace_capacity(&mut workspace, reducer, 2).unwrap();
        assert_eq!(workspace.as_ref().unwrap().lane_capacity(), 3);
    }

    #[test]
    fn recurrence_external_planes_match_nested_contiguous_and_crossed_views() {
        let source_count = 3;
        let values = (0..7 * source_count * 4)
            .map(|index| {
                if index % 9 == 0 {
                    -0.0
                } else {
                    index as f64 + 0.5
                }
            })
            .collect::<Vec<_>>();
        let crossing = [
            InputCrossingMapEntry {
                target_index: 0,
                source_index: 2,
                sign: -1.0,
            },
            InputCrossingMapEntry {
                target_index: 1,
                source_index: 0,
                sign: 1.0,
            },
            InputCrossingMapEntry {
                target_index: 2,
                source_index: 1,
                sign: -1.0,
            },
        ];
        for lookup in [None, Some(crossing.as_slice())] {
            let contiguous = F64MomentumBatchView::from_contiguous_prevalidated(
                &values,
                7,
                source_count,
                lookup,
            )
            .unwrap();
            let nested = contiguous.materialize_nested();
            let nested_view = F64MomentumBatchView::from_nested(&nested, source_count).unwrap();
            for (start, stop) in [(0, 7), (2, 6), (6, 7)] {
                let count = stop - start;
                let mut expected = vec![0.0_f64; source_count * 4 * count];
                for source in 0..source_count {
                    for component in 0..4 {
                        for point in 0..count {
                            expected[(source * 4 + component) * count + point] =
                                nested[start + point][source][component];
                        }
                    }
                }
                for view in [contiguous, nested_view] {
                    let view = view.subview(start, stop).unwrap();
                    let mut source_major = vec![17.0; expected.len() + 8];
                    let mut point_major = vec![17.0; expected.len() + 8];
                    for point in 0..count {
                        for source in 0..source_count {
                            let momentum = view.point(point).momentum(source).unwrap();
                            write_external_momentum::<true>(
                                &mut source_major,
                                count,
                                source_count,
                                point,
                                source,
                                &momentum,
                            );
                            write_external_momentum::<false>(
                                &mut point_major,
                                count,
                                source_count,
                                point,
                                source,
                                &momentum,
                            );
                            assert_eq!(
                                point_major[(point * source_count + source) * 4
                                    ..(point * source_count + source + 1) * 4],
                                momentum
                            );
                        }
                    }
                    assert_eq!(
                        source_major[..expected.len()]
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    assert!(
                        source_major[expected.len()..]
                            .iter()
                            .all(|&value| value == 17.0)
                    );
                    assert!(
                        point_major[expected.len()..]
                            .iter()
                            .all(|&value| value == 17.0)
                    );
                }
            }
        }
    }

    #[test]
    fn recurrence_external_momentum_workspace_starts_singleton_and_grows_without_shrinking() {
        let external_source_count = 4;
        let maximum_point_count = 5;
        let mut workspace = Vec::new();

        let singleton_len = ensure_external_momentum_workspace_capacity(
            &mut workspace,
            1,
            external_source_count,
            maximum_point_count,
        )
        .unwrap();
        assert_eq!(singleton_len, external_source_count * 4);
        assert_eq!(workspace.len(), singleton_len);
        workspace[0] = 17.0;

        let singleton_ptr = workspace.as_ptr();
        let singleton_capacity = workspace.capacity();
        ensure_external_momentum_workspace_capacity(
            &mut workspace,
            1,
            external_source_count,
            maximum_point_count,
        )
        .unwrap();
        assert_eq!(workspace.as_ptr(), singleton_ptr);
        assert_eq!(workspace.capacity(), singleton_capacity);

        let grown_len = ensure_external_momentum_workspace_capacity(
            &mut workspace,
            3,
            external_source_count,
            maximum_point_count,
        )
        .unwrap();
        assert_eq!(grown_len, 3 * external_source_count * 4);
        assert_eq!(workspace.len(), grown_len);
        assert_eq!(workspace[0], 17.0);
        assert!(workspace[singleton_len..].iter().all(|value| *value == 0.0));

        let grown_ptr = workspace.as_ptr();
        let grown_capacity = workspace.capacity();
        ensure_external_momentum_workspace_capacity(
            &mut workspace,
            2,
            external_source_count,
            maximum_point_count,
        )
        .unwrap();
        assert_eq!(workspace.len(), grown_len);
        assert_eq!(workspace.as_ptr(), grown_ptr);
        assert_eq!(workspace.capacity(), grown_capacity);

        let error = ensure_external_momentum_workspace_capacity(
            &mut workspace,
            maximum_point_count + 1,
            external_source_count,
            maximum_point_count,
        )
        .expect_err("workspace growth past the persistent tile limit must fail");
        assert_eq!(
            error.message(),
            "recurrence point tile exceeds its persistent workspace"
        );
        assert_eq!(workspace.len(), grown_len);
    }

    #[test]
    fn symmetric_group_recurrence_dispatch_handles_sparse_owner_destinations_and_partial_tiles() {
        let contraction = RecurrenceColorContraction::symmetric_group_s3_for_runtime_test(
            (0..13).map(|group| group + 2).collect(),
            20,
        );
        let destination_physics_helicity =
            contracted_destination_helicity_map(&contraction, &[0]).unwrap();
        assert_eq!(destination_physics_helicity.len(), 20);
        assert_eq!(destination_physics_helicity[..2], [usize::MAX; 2]);
        assert!(
            destination_physics_helicity[2..15]
                .iter()
                .all(|helicity| *helicity == 0)
        );
        assert!(
            destination_physics_helicity[15..]
                .iter()
                .all(|helicity| *helicity == usize::MAX)
        );

        let mut physics = PhysicsRuntime {
            binding_id: 0,
            manifest: ProcessPhysicsV1 {
                schema_version: crate::RUNTIME_PHYSICS_SCHEMA_VERSION,
                kind: "pyamplicol-resolved-physics".to_string(),
                process_id: "fft-runtime-test".to_string(),
                process: "g g > g g".to_string(),
                color_accuracy: crate::ColorAccuracy::Full,
                coverage: crate::Coverage {
                    helicities: "complete".to_string(),
                    color: "contracted".to_string(),
                    color_kind: "contracted-color".to_string(),
                    structural_zero_helicity_count: 0,
                },
                external_particles: Vec::new(),
                helicities: vec![crate::Helicity {
                    id: "h0".to_string(),
                    index: 0,
                    values: Vec::new(),
                    representative_id: "h0".to_string(),
                    computed: true,
                    structural_zero: false,
                    coefficient: 1.0,
                }],
                color_components: vec![crate::ColorComponent::ContractedColor(
                    crate::ContractedColor {
                        id: "contracted".to_string(),
                        index: 0,
                        description: "contracted color".to_string(),
                        nc_degree: None,
                    },
                )],
                reduction: crate::Reduction {
                    kind: crate::ReductionKind::ContractedColor,
                    groups: Vec::new(),
                },
                model_parameters: Vec::new(),
                selectors: crate::SelectorCapabilities {
                    helicity: true,
                    color_flow: false,
                    contracted_color: false,
                },
                extensions: BTreeMap::new(),
            },
            helicity_index_by_id: BTreeMap::from([("h0".to_string(), 0)]),
            helicity_members_by_representative: vec![vec![0]],
            color_index_by_id: BTreeMap::from([("contracted".to_string(), 0)]),
            reduction_by_group_id: BTreeMap::new(),
            numeric_reduction_by_group_id: BTreeMap::new(),
        };
        let point_count = 3;
        let point_stride = point_count;
        let mut values_re = vec![0.0; 20 * point_stride];
        let mut values_im = vec![0.0; 20 * point_stride];
        let mut local_values = vec![(0.0, 0.0); 13 * point_count];
        for group in 0..13 {
            for point in 0..point_count {
                let value = (
                    (group * 7 + point * 3) as f64 / 11.0 - 1.0,
                    (group * 5 + point) as f64 / 13.0 - 0.4,
                );
                local_values[group * point_count + point] = value;
                values_re[(group + 2) * point_stride + point] = value.0;
                values_im[(group + 2) * point_stride + point] = value.1;
            }
        }
        let tile = ContractedReplayTile {
            values_re: &values_re,
            values_im: &values_im,
            point_count,
            point_stride,
            destination_count: 20,
        };
        let RuntimeColorContractionReducer::SymmetricGroupFourier(reducer) =
            contraction.runtime_reducer().unwrap()
        else {
            panic!("expected symmetric-group runtime reducer")
        };
        let covered_group_count = reducer.channel_count() * reducer.group_order();
        assert!(reducer.channel_count() > 0);
        assert!(reducer.local_group_count() > covered_group_count);
        assert!(reducer.residual_entries().iter().any(|entry| {
            entry.left_group_index < covered_group_count as u32
                && entry.right_group_index >= covered_group_count as u32
        }));
        let expected = RecurrenceColorContraction::symmetric_group_s3_dense_for_runtime_test(
            &local_values,
            point_count,
        );

        let mut workspace = reducer.workspace(1).unwrap();
        let mut actual = vec![0.0; point_count];
        contract_color_tile(
            &tile,
            &contraction,
            &destination_physics_helicity,
            &physics,
            None,
            1.0,
            &mut [],
            &mut [],
            Some(&mut workspace),
            |point, helicity, value| {
                assert_eq!(helicity, 0);
                actual[point] += value;
            },
        )
        .unwrap();
        assert_eq!(workspace.lane_capacity(), point_count);
        for (actual, expected) in actual.into_iter().zip(expected) {
            let scale = expected.abs().max(1.0);
            assert!((actual - expected).abs() <= 2.0e-11 * scale);
        }

        physics.manifest.helicities[0].computed = false;
        physics.manifest.helicities[0].structural_zero = true;
        let selected = BTreeSet::from(["h0".to_string()]);
        assert!(
            !contracted_selection_has_computed_destination(
                &destination_physics_helicity,
                &physics,
                &selected,
            )
            .unwrap()
        );
    }
}

#[derive(Clone, Copy)]
struct DirectProfileSnapshot {
    phases: DirectRuntimePhaseTimings,
    roles: DirectExecutionRoleTimings,
    execution: DirectExecutionCounters,
    traffic: DirectArenaTrafficCounters,
    activity: DirectRuntimeActivityCounters,
    internal_scratch_bytes: u64,
    internal_broadcast_bytes: u64,
}

impl DirectProfileSnapshot {
    fn capture(
        runtime: &DirectRecurrenceExecutionRuntime,
        owners: &NativeRecurrenceDirectExecutorOwners,
    ) -> Self {
        let (internal_scratch_bytes, internal_broadcast_bytes) = owners.internal_traffic_bytes();
        Self {
            phases: runtime.phase_timings(),
            roles: runtime.role_timings(),
            execution: runtime.counters(),
            traffic: runtime.traffic_counters(),
            activity: runtime.activity_counters(),
            internal_scratch_bytes,
            internal_broadcast_bytes,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct DirectProfileDelta {
    pub(super) momentum_fill: Duration,
    pub(super) union_source_fill: Duration,
    pub(super) direct_execution: Duration,
    pub(super) replay_output_mapping: Duration,
    pub(super) source_kernel: Duration,
    pub(super) contribution_kernel: Duration,
    pub(super) finalization: Duration,
    pub(super) closure: Duration,
    pub(super) execution: DirectExecutionCounters,
    pub(super) traffic: DirectArenaTrafficCounters,
    pub(super) activity: DirectRuntimeActivityCounters,
    pub(super) internal_scratch_bytes: u64,
    pub(super) internal_broadcast_bytes: u64,
}

fn add_persisted_execution_report(
    target: &mut PersistedHelicityFamilyExecutionReportV1,
    source: PersistedHelicityFamilyExecutionReportV1,
) {
    target.cache_hit &= source.cache_hit;
    target.source_calls = target.source_calls.saturating_add(source.source_calls);
    target.source_rows = target.source_rows.saturating_add(source.source_rows);
    target.contribution_calls = target
        .contribution_calls
        .saturating_add(source.contribution_calls);
    target.contribution_rows = target
        .contribution_rows
        .saturating_add(source.contribution_rows);
    target.finalization_calls = target
        .finalization_calls
        .saturating_add(source.finalization_calls);
    target.finalization_rows = target
        .finalization_rows
        .saturating_add(source.finalization_rows);
    target.closure_calls = target.closure_calls.saturating_add(source.closure_calls);
    target.closure_rows = target.closure_rows.saturating_add(source.closure_rows);
}

fn persisted_execution_report_aggregate() -> PersistedHelicityFamilyExecutionReportV1 {
    PersistedHelicityFamilyExecutionReportV1 {
        // Conjunction uses true as its identity, so an all-hit tile sequence
        // remains a hit while any cold tile turns the aggregate into a miss.
        cache_hit: true,
        ..PersistedHelicityFamilyExecutionReportV1::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn persisted_companion_profile(
    total: Duration,
    parameter_setup: Duration,
    input_setup: Duration,
    execution: Duration,
    reduction: Duration,
    momentum_scalar_values: u64,
    report: PersistedHelicityFamilyExecutionReportV1,
) -> RuntimeProfile {
    let calls = u64::from(report.source_calls)
        + u64::from(report.contribution_calls)
        + u64::from(report.finalization_calls)
        + u64::from(report.closure_calls);
    let rows = u64::from(report.source_rows)
        + u64::from(report.contribution_rows)
        + u64::from(report.finalization_rows)
        + u64::from(report.closure_rows);
    let schedule_executions = u64::from(report.source_calls);
    direct_profile_from_delta(
        total,
        parameter_setup,
        input_setup,
        reduction,
        DirectProfileDelta {
            direct_execution: execution,
            execution: DirectExecutionCounters {
                source_calls: u64::from(report.source_calls),
                source_rows: u64::from(report.source_rows),
                contribution_calls: u64::from(report.contribution_calls),
                contribution_rows: u64::from(report.contribution_rows),
                finalization_calls: u64::from(report.finalization_calls),
                finalization_rows: u64::from(report.finalization_rows),
                closure_calls: u64::from(report.closure_calls),
                closure_rows: u64::from(report.closure_rows),
                ..DirectExecutionCounters::default()
            },
            traffic: DirectArenaTrafficCounters {
                calls,
                rows,
                ..DirectArenaTrafficCounters::default()
            },
            activity: DirectRuntimeActivityCounters {
                momentum_fill_calls: schedule_executions,
                momentum_scalar_values_filled: momentum_scalar_values,
                schedule_executions,
                union_source_dispatch_calls: u64::from(report.source_calls),
                union_source_rows: u64::from(report.source_rows),
                union_schedule_executions: schedule_executions,
                ..DirectRuntimeActivityCounters::default()
            },
            ..DirectProfileDelta::default()
        },
    )
}

fn direct_profile(
    total: Duration,
    parameter_setup: Duration,
    external_momentum_flatten: Duration,
    reduction: Duration,
    before: DirectProfileSnapshot,
    after: DirectProfileSnapshot,
) -> RuntimeProfile {
    let momentum_fill = after
        .phases
        .momentum_fill
        .saturating_sub(before.phases.momentum_fill);
    let union_source_fill = after
        .phases
        .union_source_fill
        .saturating_sub(before.phases.union_source_fill);
    let direct_execution = after
        .phases
        .direct_execution
        .saturating_sub(before.phases.direct_execution);
    let replay_output_mapping = after
        .phases
        .replay_output_mapping
        .saturating_sub(before.phases.replay_output_mapping);
    let source_kernel = after.roles.source.saturating_sub(before.roles.source);
    let contribution_kernel = after
        .roles
        .contribution
        .saturating_sub(before.roles.contribution);
    let finalization = after
        .roles
        .finalization
        .saturating_sub(before.roles.finalization);
    let closure = after.roles.closure.saturating_sub(before.roles.closure);
    let execution = DirectExecutionCounters {
        source_calls: after
            .execution
            .source_calls
            .saturating_sub(before.execution.source_calls),
        source_rows: after
            .execution
            .source_rows
            .saturating_sub(before.execution.source_rows),
        contribution_calls: after
            .execution
            .contribution_calls
            .saturating_sub(before.execution.contribution_calls),
        contribution_rows: after
            .execution
            .contribution_rows
            .saturating_sub(before.execution.contribution_rows),
        finalization_calls: after
            .execution
            .finalization_calls
            .saturating_sub(before.execution.finalization_calls),
        finalization_rows: after
            .execution
            .finalization_rows
            .saturating_sub(before.execution.finalization_rows),
        closure_calls: after
            .execution
            .closure_calls
            .saturating_sub(before.execution.closure_calls),
        closure_rows: after
            .execution
            .closure_rows
            .saturating_sub(before.execution.closure_rows),
        packed_input_bytes: after
            .execution
            .packed_input_bytes
            .saturating_sub(before.execution.packed_input_bytes),
        packed_output_bytes: after
            .execution
            .packed_output_bytes
            .saturating_sub(before.execution.packed_output_bytes),
        scatter_bytes: after
            .execution
            .scatter_bytes
            .saturating_sub(before.execution.scatter_bytes),
    };
    let traffic = DirectArenaTrafficCounters {
        calls: after.traffic.calls.saturating_sub(before.traffic.calls),
        rows: after.traffic.rows.saturating_sub(before.traffic.rows),
        points: after.traffic.points.saturating_sub(before.traffic.points),
        packet_input_bytes: after
            .traffic
            .packet_input_bytes
            .saturating_sub(before.traffic.packet_input_bytes),
        packet_output_bytes: after
            .traffic
            .packet_output_bytes
            .saturating_sub(before.traffic.packet_output_bytes),
        gather_bytes: after
            .traffic
            .gather_bytes
            .saturating_sub(before.traffic.gather_bytes),
        scatter_bytes: after
            .traffic
            .scatter_bytes
            .saturating_sub(before.traffic.scatter_bytes),
        remap_bytes: after
            .traffic
            .remap_bytes
            .saturating_sub(before.traffic.remap_bytes),
    };
    let internal_scratch_bytes = after
        .internal_scratch_bytes
        .saturating_sub(before.internal_scratch_bytes);
    let internal_broadcast_bytes = after
        .internal_broadcast_bytes
        .saturating_sub(before.internal_broadcast_bytes);
    let activity = DirectRuntimeActivityCounters {
        momentum_fill_calls: after
            .activity
            .momentum_fill_calls
            .saturating_sub(before.activity.momentum_fill_calls),
        momentum_forms_filled: after
            .activity
            .momentum_forms_filled
            .saturating_sub(before.activity.momentum_forms_filled),
        momentum_terms_filled: after
            .activity
            .momentum_terms_filled
            .saturating_sub(before.activity.momentum_terms_filled),
        momentum_scalar_values_filled: after
            .activity
            .momentum_scalar_values_filled
            .saturating_sub(before.activity.momentum_scalar_values_filled),
        schedule_executions: after
            .activity
            .schedule_executions
            .saturating_sub(before.activity.schedule_executions),
        replay_schedule_executions: after
            .activity
            .replay_schedule_executions
            .saturating_sub(before.activity.replay_schedule_executions),
        replay_output_values_scaled: after
            .activity
            .replay_output_values_scaled
            .saturating_sub(before.activity.replay_output_values_scaled),
        union_source_dispatch_calls: after
            .activity
            .union_source_dispatch_calls
            .saturating_sub(before.activity.union_source_dispatch_calls),
        union_source_rows: after
            .activity
            .union_source_rows
            .saturating_sub(before.activity.union_source_rows),
        union_schedule_executions: after
            .activity
            .union_schedule_executions
            .saturating_sub(before.activity.union_schedule_executions),
    };
    direct_profile_from_delta(
        total,
        parameter_setup,
        external_momentum_flatten,
        reduction,
        DirectProfileDelta {
            momentum_fill,
            union_source_fill,
            direct_execution,
            replay_output_mapping,
            source_kernel,
            contribution_kernel,
            finalization,
            closure,
            execution,
            traffic,
            activity,
            internal_scratch_bytes,
            internal_broadcast_bytes,
        },
    )
}

pub(super) fn direct_profile_from_delta(
    total: Duration,
    parameter_setup: Duration,
    external_momentum_flatten: Duration,
    reduction: Duration,
    delta: DirectProfileDelta,
) -> RuntimeProfile {
    RuntimeProfile {
        momentum_setup_s: profile_duration_seconds(external_momentum_flatten + delta.momentum_fill),
        momentum_input_setup_s: profile_duration_seconds(external_momentum_flatten),
        model_parameter_setup_s: profile_duration_seconds(parameter_setup),
        stage_evaluator_call_s: profile_duration_seconds(delta.direct_execution),
        stage_evaluator_s: profile_duration_seconds(delta.direct_execution),
        recurrence_momentum_fill_s: profile_duration_seconds(delta.momentum_fill),
        recurrence_union_source_fill_s: profile_duration_seconds(delta.union_source_fill),
        recurrence_schedule_s: profile_duration_seconds(delta.direct_execution),
        recurrence_source_kernel_s: profile_duration_seconds(delta.source_kernel),
        recurrence_contribution_kernel_s: profile_duration_seconds(delta.contribution_kernel),
        recurrence_finalization_s: profile_duration_seconds(delta.finalization),
        recurrence_closure_s: profile_duration_seconds(delta.closure),
        recurrence_replay_output_mapping_s: profile_duration_seconds(delta.replay_output_mapping),
        recurrence_momentum_scalar_value_count: delta.activity.momentum_scalar_values_filled,
        recurrence_schedule_execution_count: delta.activity.schedule_executions,
        recurrence_replay_schedule_execution_count: delta.activity.replay_schedule_executions,
        recurrence_union_schedule_execution_count: delta.activity.union_schedule_executions,
        recurrence_union_source_row_count: delta.activity.union_source_rows,
        recurrence_replay_output_value_count: delta.activity.replay_output_values_scaled,
        recurrence_source_call_count: delta.execution.source_calls,
        recurrence_source_row_count: delta.execution.source_rows,
        recurrence_contribution_call_count: delta.execution.contribution_calls,
        recurrence_contribution_row_count: delta.execution.contribution_rows,
        recurrence_finalization_call_count: delta.execution.finalization_calls,
        recurrence_finalization_row_count: delta.execution.finalization_rows,
        recurrence_closure_call_count: delta.execution.closure_calls,
        recurrence_closure_row_count: delta.execution.closure_rows,
        recurrence_direct_packed_input_bytes: delta.execution.packed_input_bytes,
        recurrence_direct_packed_output_bytes: delta.execution.packed_output_bytes,
        // Fanout broadcasts stay within the persistent Direct-Arena current
        // workspace. They are not the retired evaluator-boundary scatter.
        recurrence_direct_scatter_bytes: 0,
        recurrence_direct_packet_input_bytes: delta.traffic.packet_input_bytes,
        recurrence_direct_packet_output_bytes: delta.traffic.packet_output_bytes,
        recurrence_direct_gather_bytes: delta.traffic.gather_bytes,
        recurrence_direct_traffic_scatter_bytes: delta.traffic.scatter_bytes,
        recurrence_direct_remap_bytes: delta.traffic.remap_bytes,
        recurrence_internal_scratch_bytes: delta.internal_scratch_bytes,
        recurrence_internal_broadcast_bytes: delta
            .internal_broadcast_bytes
            .saturating_add(delta.execution.scatter_bytes),
        reduction_s: profile_duration_seconds(reduction),
        total_s: profile_duration_seconds(total),
        ..RuntimeProfile::default()
    }
}

#[cfg(test)]
mod order_partial_tests {
    use super::*;
    use crate::recurrence::{
        DirectAmplitudeOrders, klein_four_walsh_color_contraction_fixture,
        valid_direct_plan_fixture,
    };

    fn contracted_physics(helicity_count: usize) -> PhysicsRuntime {
        let helicities = (0..helicity_count)
            .map(|index| crate::Helicity {
                id: format!("h{index}"),
                index,
                values: Vec::new(),
                representative_id: format!("h{index}"),
                computed: true,
                structural_zero: false,
                coefficient: 0.5 + index as f64,
            })
            .collect();
        PhysicsRuntime {
            binding_id: 0,
            manifest: ProcessPhysicsV1 {
                schema_version: crate::RUNTIME_PHYSICS_SCHEMA_VERSION,
                kind: "pyamplicol-resolved-physics".to_string(),
                process_id: "order-partials".to_string(),
                process: "u u~ > d d~".to_string(),
                color_accuracy: crate::ColorAccuracy::Full,
                coverage: crate::Coverage {
                    helicities: "complete".to_string(),
                    color: "contracted".to_string(),
                    color_kind: "contracted-color".to_string(),
                    structural_zero_helicity_count: 0,
                },
                external_particles: Vec::new(),
                helicities,
                color_components: vec![crate::ColorComponent::ContractedColor(
                    crate::ContractedColor {
                        id: "contracted".to_string(),
                        index: 0,
                        description: "contracted color".to_string(),
                        nc_degree: None,
                    },
                )],
                reduction: crate::Reduction {
                    kind: crate::ReductionKind::ContractedColor,
                    groups: Vec::new(),
                },
                model_parameters: Vec::new(),
                selectors: crate::SelectorCapabilities {
                    helicity: true,
                    color_flow: false,
                    contracted_color: false,
                },
                extensions: BTreeMap::new(),
            },
            helicity_index_by_id: (0..helicity_count)
                .map(|index| (format!("h{index}"), index))
                .collect(),
            helicity_members_by_representative: (0..helicity_count)
                .map(|index| vec![index])
                .collect(),
            color_index_by_id: BTreeMap::from([("contracted".to_string(), 0)]),
            reduction_by_group_id: BTreeMap::new(),
            numeric_reduction_by_group_id: BTreeMap::new(),
        }
    }

    /// Partials of two amplitude parts reproduce the diagonal contractions
    /// of each part and sum to the contraction of their sum, for the dense,
    /// Walsh and symmetric-group reducers.
    #[test]
    fn order_partials_polarize_every_color_reducer() {
        let catalog = AmplitudeOrderCatalog::from_plan(&DirectAmplitudeOrders {
            names: vec!["QCD".into(), "QED".into()],
            component_count: 2,
            powers: vec![0, 2, 2, 0],
            closure_components: vec![0, 1],
        })
        .unwrap();
        let contractions = [
            (
                RecurrenceColorContraction::expanded_identity_for_runtime_test(),
                1,
            ),
            (klein_four_walsh_color_contraction_fixture(), 2),
            (
                RecurrenceColorContraction::symmetric_group_s3_for_runtime_test(
                    (0..13).map(|group| group + 2).collect(),
                    20,
                ),
                1,
            ),
        ];
        for (contraction, helicity_count) in contractions {
            let helicities = (0..helicity_count).collect::<Vec<_>>();
            let destination_physics_helicity =
                contracted_destination_helicity_map(&contraction, &helicities).unwrap();
            let physics = contracted_physics(helicity_count);
            let point_count = 3;
            let point_stride = 4;
            let destinations = contraction.destination_count() as usize;
            let mut state = RecurrenceOrderState::new(
                DirectAmplitudeOrderSplit::new(&valid_direct_plan_fixture()).unwrap(),
            );
            let plane_len = 2 * destinations * point_stride;
            state.components_re = (0..plane_len)
                .map(|index| ((index * 7 + 3) % 17) as f64 / 8.0 - 1.0)
                .collect();
            state.components_im = (0..plane_len)
                .map(|index| ((index * 5 + 1) % 13) as f64 / 6.0 - 1.0)
                .collect();
            let transform_len = 2 * contraction.local_group_count() as usize * point_stride;
            state.transform_re = vec![0.0; transform_len];
            state.transform_im = vec![0.0; transform_len];
            if let Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) =
                contraction.runtime_reducer()
            {
                state.symmetric_pairs = Some(reducer.pair_workspace(2, 3, point_stride).unwrap());
            }
            let mut partials = vec![0.0; point_count * 3];
            contract_color_tile_orders(
                &mut state,
                &catalog,
                &contraction,
                &destination_physics_helicity,
                &physics,
                None,
                1.0,
                point_count,
                point_stride,
                &mut partials,
            )
            .unwrap();

            let component_len = destinations * point_stride;
            let summed_re = (0..component_len)
                .map(|index| {
                    state.components_re[index] + state.components_re[component_len + index]
                })
                .collect::<Vec<_>>();
            let summed_im = (0..component_len)
                .map(|index| {
                    state.components_im[index] + state.components_im[component_len + index]
                })
                .collect::<Vec<_>>();
            let contract = |values_re: &[f64], values_im: &[f64]| {
                let tile = ContractedReplayTile {
                    values_re,
                    values_im,
                    point_count,
                    point_stride,
                    destination_count: destinations,
                };
                let mut workspace = match contraction.runtime_reducer() {
                    Some(RuntimeColorContractionReducer::SymmetricGroupFourier(reducer)) => {
                        Some(reducer.workspace(point_count).unwrap())
                    }
                    _ => None,
                };
                let mut transform_re = vec![0.0; transform_len];
                let mut transform_im = vec![0.0; transform_len];
                let mut values = vec![0.0; point_count];
                contract_color_tile(
                    &tile,
                    &contraction,
                    &destination_physics_helicity,
                    &physics,
                    None,
                    1.0,
                    &mut transform_re,
                    &mut transform_im,
                    workspace.as_mut(),
                    |point, _, value| values[point] += value,
                )
                .unwrap();
                values
            };
            let first = contract(
                &state.components_re[..component_len],
                &state.components_im[..component_len],
            );
            let second = contract(
                &state.components_re[component_len..],
                &state.components_im[component_len..],
            );
            let total = contract(&summed_re, &summed_im);
            // Canonical squared orders: QCD^2 QED^2, QCD^4 (component 1), QED^4
            // (component 0).
            for point in 0..point_count {
                let row = &partials[point * 3..point * 3 + 3];
                let scale = row.iter().map(|value| value.abs()).sum::<f64>().max(1.0);
                assert!((row[2] - first[point]).abs() <= 1e-13 * scale);
                assert!((row[1] - second[point]).abs() <= 1e-13 * scale);
                assert!((row.iter().sum::<f64>() - total[point]).abs() <= 1e-13 * scale);
                assert!(row[0] != 0.0);
            }
        }
    }
}

#[cfg(test)]
mod direct_profile_tests {
    use super::*;

    #[test]
    fn persisted_cache_hit_aggregation_is_true_only_when_every_tile_hits() {
        let mut all_hits = persisted_execution_report_aggregate();
        add_persisted_execution_report(
            &mut all_hits,
            PersistedHelicityFamilyExecutionReportV1 {
                cache_hit: true,
                ..PersistedHelicityFamilyExecutionReportV1::default()
            },
        );
        add_persisted_execution_report(
            &mut all_hits,
            PersistedHelicityFamilyExecutionReportV1 {
                cache_hit: true,
                ..PersistedHelicityFamilyExecutionReportV1::default()
            },
        );
        assert!(all_hits.cache_hit);

        add_persisted_execution_report(
            &mut all_hits,
            PersistedHelicityFamilyExecutionReportV1::default(),
        );
        assert!(!all_hits.cache_hit);
    }

    #[test]
    fn fanout_scatter_is_reported_as_internal_broadcast_traffic() {
        let profile = direct_profile_from_delta(
            Duration::ZERO,
            Duration::ZERO,
            Duration::ZERO,
            Duration::ZERO,
            DirectProfileDelta {
                execution: DirectExecutionCounters {
                    scatter_bytes: 96,
                    ..DirectExecutionCounters::default()
                },
                internal_broadcast_bytes: 32,
                ..DirectProfileDelta::default()
            },
        );

        assert_eq!(profile.recurrence_direct_scatter_bytes, 0);
        assert_eq!(profile.recurrence_internal_broadcast_bytes, 128);
        profile
            .validate_recurrence_direct_boundary_traffic()
            .unwrap();
    }
}
