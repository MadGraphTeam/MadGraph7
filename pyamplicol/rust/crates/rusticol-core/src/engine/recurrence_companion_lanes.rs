// SPDX-License-Identifier: 0BSD

//! Helicity as data on the persisted companion (S3): one whole-plan family
//! runs every live helicity, each point with its own source variant, scale and
//! pattern-sign row, in input order. Plans whose helicity dispatch is not
//! trivial, or `RUSTICOL_COMPANION_HELICITY_BATCH=0`, keep per-helicity
//! families. `RUSTICOL_BATCH_STATS=<path>` writes per-plan counters to
//! `<path>.<pid>` (JSON lines).

use super::*;
use std::sync::Mutex;
use std::time::Instant;

/// Per-call lane scratch retained by one companion runtime.
#[derive(Default)]
pub(super) struct CompanionLaneScratch {
    lane_entry: Vec<u32>,
    lane_point: Vec<u32>,
    lane_helicity: Vec<u32>,
    lane_physics: Vec<u32>,
    lane_scale: Vec<f64>,
    values: Vec<f64>,
    /// LC per lane, and per `order` position on per-helicity families.
    lc_values: Vec<f64>,
    lc_sorted: Vec<f64>,
    order: Vec<u32>,
    seen: Vec<u64>,
    members: Vec<usize>,
}

/// Which entry point ran a companion call (counter key).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CompanionRoute {
    Uniform,
    UniformProfiled,
    Points,
    Entries,
}

const LANE_BUCKETS: usize = 6;

/// Companion batching counters of one plan (summed over its runtimes).
#[derive(Clone, Copy, Debug, Default)]
struct CompanionBatchCounters {
    calls_uniform: u64,
    calls_uniform_profiled: u64,
    calls_points: u64,
    calls_entries: u64,
    entries: u64,
    lanes: u64,
    zero_entries: u64,
    distinct_points: u64,
    distinct_helicities_per_call_sum: u64,
    distinct_helicities_per_call_max: u64,
    tiles: u64,
    whole_plan_tiles: u64,
    fallback_tiles: u64,
    lanes_per_tile_sum: u64,
    lanes_per_tile_sum2: u64,
    lanes_per_tile_max: u64,
    lanes_per_tile_buckets: [u64; LANE_BUCKETS],
    distinct_helicities_per_tile_sum: u64,
    distinct_helicities_per_tile_max: u64,
    distinct_members_per_tile_sum: u64,
    fallback_override: u64,
    fallback_t1: u64,
    fallback_t2: u64,
    fallback_t3: u64,
    fallback_t4: u64,
    cold_whole_plan: u64,
    cold_per_helicity: u64,
    warm_hits: u64,
    resizes: u64,
    parameter_refreshes: u64,
    workspace_bytes_max: u64,
}

impl CompanionBatchCounters {
    fn merge(&mut self, other: &Self) {
        macro_rules! add {
            ($($field:ident),*) => { $(self.$field += other.$field;)* };
        }
        macro_rules! max {
            ($($field:ident),*) => { $(self.$field = self.$field.max(other.$field);)* };
        }
        add!(
            calls_uniform,
            calls_uniform_profiled,
            calls_points,
            calls_entries,
            entries,
            lanes,
            zero_entries,
            distinct_points,
            distinct_helicities_per_call_sum,
            tiles,
            whole_plan_tiles,
            fallback_tiles,
            lanes_per_tile_sum,
            lanes_per_tile_sum2,
            distinct_helicities_per_tile_sum,
            distinct_members_per_tile_sum,
            fallback_override,
            fallback_t1,
            fallback_t2,
            fallback_t3,
            fallback_t4,
            cold_whole_plan,
            cold_per_helicity,
            warm_hits,
            resizes,
            parameter_refreshes
        );
        max!(
            distinct_helicities_per_call_max,
            lanes_per_tile_max,
            distinct_helicities_per_tile_max,
            workspace_bytes_max
        );
        for (bucket, value) in self
            .lanes_per_tile_buckets
            .iter_mut()
            .zip(other.lanes_per_tile_buckets)
        {
            *bucket += value;
        }
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "calls": {
                "uniform": self.calls_uniform,
                "uniform_profiled": self.calls_uniform_profiled,
                "points_selected": self.calls_points,
                "points_entries": self.calls_entries,
            },
            "entries": self.entries,
            "lanes": self.lanes,
            "structural_zero_entries": self.zero_entries,
            "distinct_points": self.distinct_points,
            "distinct_helicities_per_call": {
                "sum": self.distinct_helicities_per_call_sum,
                "max": self.distinct_helicities_per_call_max,
            },
            "tiles": self.tiles,
            "whole_plan_tiles": self.whole_plan_tiles,
            "fallback_tiles": self.fallback_tiles,
            "lanes_per_tile": {
                "sum": self.lanes_per_tile_sum,
                "sum2": self.lanes_per_tile_sum2,
                "max": self.lanes_per_tile_max,
                "buckets_1_2-3_4-7_8-15_16-31_32+": self.lanes_per_tile_buckets,
            },
            "distinct_helicities_per_tile": {
                "sum": self.distinct_helicities_per_tile_sum,
                "max": self.distinct_helicities_per_tile_max,
            },
            "distinct_members_per_tile_sum": self.distinct_members_per_tile_sum,
            "fallback_reasons": {
                "override": self.fallback_override,
                "T1": self.fallback_t1,
                "T2": self.fallback_t2,
                "T3": self.fallback_t3,
                "T4": self.fallback_t4,
            },
            "binds": {
                "cold_whole_plan": self.cold_whole_plan,
                "cold_per_helicity": self.cold_per_helicity,
                "warm_hits": self.warm_hits,
                "resizes": self.resizes,
                "parameter_refreshes": self.parameter_refreshes,
            },
            "workspace_bytes_max": self.workspace_bytes_max,
        })
    }
}

/// Process-global counters by plan digest; only this map is written out, so
/// no thread reads another thread's runtime.
struct BatchStatsRegistry {
    path: Option<std::path::PathBuf>,
    by_plan: BTreeMap<String, CompanionBatchCounters>,
    last_write: Option<Instant>,
}

static BATCH_STATS: Mutex<BatchStatsRegistry> = Mutex::new(BatchStatsRegistry {
    path: None,
    by_plan: BTreeMap::new(),
    last_write: None,
});
static BATCH_STATS_EXIT_HOOK: std::sync::Once = std::sync::Once::new();

impl BatchStatsRegistry {
    fn write(&mut self) {
        let Some(path) = &self.path else {
            return;
        };
        let mut text = String::new();
        for (plan, counters) in &self.by_plan {
            let mut line = counters.json();
            line["pid"] = serde_json::json!(std::process::id());
            line["plan_digest"] = serde_json::json!(plan);
            text.push_str(&line.to_string());
            text.push('\n');
        }
        let target = std::path::PathBuf::from(format!("{}.{}", path.display(), std::process::id()));
        let temporary = target.with_extension("tmp");
        if std::fs::write(&temporary, text).is_ok() {
            let _ = std::fs::rename(&temporary, &target);
        }
        self.last_write = Some(Instant::now());
    }
}

extern "C" fn write_batch_stats_at_exit() {
    if let Ok(mut registry) = BATCH_STATS.try_lock() {
        registry.write();
    }
}

/// Runtime-local counters, merged into the registry after every call (diagnostic
/// only: runtimes alive at exit or under the C ABI are then still counted).
pub(super) struct CompanionBatchStats {
    plan_digest: String,
    local: CompanionBatchCounters,
    /// Everything merged so far by this runtime (census).
    merged: CompanionBatchCounters,
    last_binds: crate::recurrence::on_the_fly::PersistedBindCountersV1,
}

impl CompanionBatchStats {
    /// `RUSTICOL_BATCH_STATS`, read per runtime load.
    pub(super) fn from_env(plan_digest: String) -> Option<Box<Self>> {
        let path = std::env::var_os("RUSTICOL_BATCH_STATS").filter(|path| !path.is_empty())?;
        if let Ok(mut registry) = BATCH_STATS.lock() {
            registry.path = Some(std::path::PathBuf::from(path));
        }
        BATCH_STATS_EXIT_HOOK.call_once(|| unsafe {
            libc::atexit(write_batch_stats_at_exit);
        });
        Some(Box::new(Self {
            plan_digest,
            local: CompanionBatchCounters::default(),
            merged: CompanionBatchCounters::default(),
            last_binds: Default::default(),
        }))
    }

    pub(super) fn json(&self) -> serde_json::Value {
        let mut counters = self.merged;
        counters.merge(&self.local);
        counters.json()
    }

    fn merge(&mut self, force_write: bool) {
        if let Ok(mut registry) = BATCH_STATS.lock() {
            registry
                .by_plan
                .entry(self.plan_digest.clone())
                .or_default()
                .merge(&self.local);
            if force_write
                || registry
                    .last_write
                    .is_none_or(|last| last.elapsed().as_secs_f64() > 1.0)
            {
                registry.write();
            }
        }
        self.merged.merge(&self.local);
        self.local = CompanionBatchCounters::default();
    }

    fn finish_call(
        &mut self,
        binds: crate::recurrence::on_the_fly::PersistedBindCountersV1,
        workspace_bytes: u64,
    ) {
        let last = self.last_binds;
        self.local.cold_whole_plan += binds.cold_whole_plan - last.cold_whole_plan;
        self.local.cold_per_helicity += binds.cold_per_helicity - last.cold_per_helicity;
        self.local.warm_hits += binds.warm_hits - last.warm_hits;
        self.local.resizes += binds.resizes - last.resizes;
        self.local.parameter_refreshes += binds.parameter_refreshes - last.parameter_refreshes;
        self.local.workspace_bytes_max = self.local.workspace_bytes_max.max(workspace_bytes);
        self.last_binds = binds;
        self.merge(false);
    }

    fn record_call(&mut self, route: CompanionRoute, entries: usize, lanes: usize, zero: usize) {
        match route {
            CompanionRoute::Uniform => self.local.calls_uniform += 1,
            CompanionRoute::UniformProfiled => self.local.calls_uniform_profiled += 1,
            CompanionRoute::Points => self.local.calls_points += 1,
            CompanionRoute::Entries => self.local.calls_entries += 1,
        }
        self.local.entries += entries as u64;
        self.local.lanes += lanes as u64;
        self.local.zero_entries += zero as u64;
    }

    fn record_tile(&mut self, lanes: usize, helicities: u64, members: u64, whole_plan: bool) {
        let lanes = lanes as u64;
        let local = &mut self.local;
        local.tiles += 1;
        if whole_plan {
            local.whole_plan_tiles += 1;
        } else {
            local.fallback_tiles += 1;
        }
        local.lanes_per_tile_sum += lanes;
        local.lanes_per_tile_sum2 += lanes * lanes;
        local.lanes_per_tile_max = local.lanes_per_tile_max.max(lanes);
        let bucket = match lanes {
            0 | 1 => 0,
            2..=3 => 1,
            4..=7 => 2,
            8..=15 => 3,
            16..=31 => 4,
            _ => 5,
        };
        local.lanes_per_tile_buckets[bucket] += 1;
        local.distinct_helicities_per_tile_sum += helicities;
        local.distinct_helicities_per_tile_max =
            local.distinct_helicities_per_tile_max.max(helicities);
        local.distinct_members_per_tile_sum += members;
    }

    fn record_fallback(&mut self, reason: Option<&'static str>) {
        match reason {
            Some("override") => self.local.fallback_override += 1,
            Some("T1") => self.local.fallback_t1 += 1,
            Some("T2") => self.local.fallback_t2 += 1,
            Some("T3") => self.local.fallback_t3 += 1,
            Some("T4") => self.local.fallback_t4 += 1,
            _ => {}
        }
    }
}

impl Drop for CompanionBatchStats {
    fn drop(&mut self) {
        self.merge(true);
    }
}

/// Distinct values among `ids` (resolved helicities), via a reused bitset.
fn distinct_ids(seen: &mut Vec<u64>, ids: &[u32]) -> u64 {
    let Some(max) = ids.iter().max() else {
        return 0;
    };
    let words = *max as usize / 64 + 1;
    seen.clear();
    seen.resize(words, 0);
    let mut count = 0;
    for id in ids {
        let (word, bit) = (*id as usize / 64, *id % 64);
        if seen[word] >> bit & 1 == 0 {
            seen[word] |= 1 << bit;
            count += 1;
        }
    }
    count
}

/// Distinct sign rows (pointer identity) among one tile's lanes.
fn distinct_members(members: &mut Vec<usize>, rows: &[&[f64]]) -> u64 {
    members.clear();
    members.extend(rows.iter().map(|row| row.as_ptr().addr()));
    members.sort_unstable();
    members.dedup();
    members.len() as u64
}

impl RecurrencePersistedHelicitySelectorRuntime {
    /// Resolved helicities reachable from a runnable physics helicity.
    fn ensure_live_resolved(&mut self, physics: &PhysicsRuntime) -> RusticolResult<()> {
        if self
            .live_resolved
            .as_ref()
            .is_some_and(|live| live.len() == self.plan.resolved_helicities().len())
        {
            return Ok(());
        }
        let mut live = vec![false; self.plan.resolved_helicities().len()];
        for (physics_id, resolved) in self.resolved_helicity_by_physics.iter().enumerate() {
            let record = physics.manifest.helicities.get(physics_id).ok_or_else(|| {
                RusticolError::integrity("persisted selector helicity map exceeds the physics axis")
            })?;
            let slot = live.get_mut(*resolved as usize).ok_or_else(|| {
                RusticolError::integrity("persisted selector resolved helicity is out of bounds")
            })?;
            *slot = !(record.structural_zero || record.coefficient == 0.0);
        }
        self.live_resolved = Some(live.into_boxed_slice());
        Ok(())
    }

    /// Whether the companion batches helicities on its whole-plan family.
    fn whole_plan_eligible(&mut self, physics: &PhysicsRuntime) -> RusticolResult<bool> {
        if !self.executor.whole_plan_enabled() {
            return Ok(false);
        }
        self.ensure_live_resolved(physics)?;
        let live = self
            .live_resolved
            .as_deref()
            .expect("live mask was just set");
        Ok(self
            .executor
            .ensure_whole_plan_eligibility(&self.plan, &self.dispatch, 4, live)?
            .is_some())
    }

    /// A live resolved helicity with empty rows (exact zero), when eligible.
    fn whole_plan_zero(&self, resolved_helicity_id: u32) -> bool {
        self.executor
            .whole_plan_zero_helicities()
            .and_then(|zero| zero.get(resolved_helicity_id as usize).copied())
            .unwrap_or(false)
    }

    /// Lane tile of the whole-plan family: the lane's tile capped by the
    /// companion's own arena-budget tile (`companion_point_tile_size`).
    fn whole_plan_tile(&self, lane_tile: usize) -> usize {
        let tile = lane_tile.min(self.whole_plan_tile_cap).max(1);
        if tile > 1 { tile & !1 } else { tile }
    }

    /// Batching state for the census.
    pub(super) fn batching_census(&self) -> serde_json::Value {
        serde_json::json!({
            "helicity_batching": if self.executor.whole_plan_enabled() {
                "whole-plan"
            } else {
                "per-helicity"
            },
            "whole_plan_ineligible_reason": self.executor.whole_plan_ineligible_reason(),
            "workspace_bytes": self.executor.workspace_bytes(),
            "binds": {
                "cold_whole_plan": self.executor.bind_counters().cold_whole_plan,
                "cold_per_helicity": self.executor.bind_counters().cold_per_helicity,
                "warm_hits": self.executor.bind_counters().warm_hits,
                "resizes": self.executor.bind_counters().resizes,
                "parameter_refreshes": self.executor.bind_counters().parameter_refreshes,
            },
            "batch_stats": self.stats.as_ref().map(|stats| stats.json()),
        })
    }

    /// Test hook: switch helicity batching and drop the bound family.
    #[cfg(test)]
    pub(super) fn set_helicity_batching(&mut self, enabled: bool) -> RusticolResult<()> {
        self.executor.clear_families()?;
        self.executor.set_whole_plan_enabled(enabled);
        Ok(())
    }

    fn finish_stats_call(&mut self) {
        if let Some(stats) = self.stats.as_mut() {
            stats.finish_call(
                self.executor.bind_counters(),
                self.executor.workspace_bytes(),
            );
        }
    }
}

/// Copy the momenta of `lane_point` (points of `batch`) point-major into `external`.
fn gather_lane_tile(
    external: &mut Vec<f64>,
    external_source_count: usize,
    point_tile_size: usize,
    batch: F64MomentumBatchView<'_>,
    lane_point: &[u32],
) -> RusticolResult<usize> {
    let point_count = lane_point.len();
    ensure_external_momentum_workspace_capacity(
        external,
        point_count,
        external_source_count,
        point_tile_size,
    )?;
    for (lane, point) in lane_point.iter().enumerate() {
        let point = batch.point(*point as usize);
        for source_slot in 0..external_source_count {
            let momentum = point.momentum(source_slot).ok_or_else(|| {
                RusticolError::integrity("validated companion momentum view is missing a leg")
            })?;
            write_external_momentum::<false>(
                external,
                point_count,
                external_source_count,
                lane,
                source_slot,
                &momentum,
            );
        }
    }
    Ok(point_count)
}

/// Companion values of per-entry helicities: entry `e` is point
/// `entry_points[e]` (or `e`) of `batch` at physics helicity `helicities[e]`
/// with pattern signs `signs` (per entry when `PerPoint`). Entries run in input
/// order in one tile pass over the whole-plan family; structural-zero entries
/// give 0. Without whole-plan eligibility entries run grouped by helicity on
/// per-helicity families (the pre-S3 path).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_companion_points_into(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    physics: &PhysicsRuntime,
    normalization_factor: f64,
    batch: F64MomentumBatchView<'_>,
    entry_points: Option<&[usize]>,
    helicities: &[u32],
    signs: CompanionSigns<'_>,
    route: CompanionRoute,
    output: &mut [f64],
    lc: Option<CompanionLc<'_>>,
) -> RusticolResult<()> {
    let entry_count = helicities.len();
    if output.len() != entry_count
        || lc.as_ref().is_some_and(|lc| lc.values.len() != entry_count)
        || entry_points.is_some_and(|points| {
            points.len() != entry_count || points.iter().any(|point| *point >= batch.point_count())
        })
        || entry_points.is_none() && batch.point_count() != entry_count
        || matches!(signs, CompanionSigns::PerPoint(rows) if rows.len() != entry_count)
        || batch.external_count() != scratch.external_source_count
    {
        return Err(RusticolError::internal(
            "companion point entries have inconsistent lengths",
        ));
    }
    output.fill(0.0);
    let lc_form = lc.as_ref().map(|lc| lc.form);
    let mut lc_output = lc.map(|lc| lc.values);
    if let Some(lc_output) = lc_output.as_deref_mut() {
        lc_output.fill(0.0);
    }
    let mut scratch = scratch;
    let eligible = companion.whole_plan_eligible(physics)?;
    let mut lanes = std::mem::take(&mut companion.lanes);
    lanes.lane_entry.clear();
    lanes.lane_point.clear();
    lanes.lane_helicity.clear();
    lanes.lane_physics.clear();
    lanes.lane_scale.clear();
    let mut structural_zero = 0usize;
    let result = (|| {
        for (entry, helicity) in helicities.iter().enumerate() {
            let physics_helicity_id = *helicity as usize;
            let record = physics
                .manifest
                .helicities
                .get(physics_helicity_id)
                .ok_or_else(|| {
                    RusticolError::selector("helicity selector is outside the physical axis")
                })?;
            if record.structural_zero || record.coefficient == 0.0 {
                structural_zero += 1;
                continue;
            }
            let resolved = companion.resolved_helicity_id(physics_helicity_id)?;
            // Empty rows: the per-helicity family gives an exact dense zero.
            if eligible && companion.whole_plan_zero(resolved) {
                continue;
            }
            lanes.lane_entry.push(entry as u32);
            lanes
                .lane_point
                .push(entry_points.map_or(entry, |points| points[entry]) as u32);
            lanes.lane_helicity.push(resolved);
            lanes.lane_physics.push(*helicity);
            lanes
                .lane_scale
                .push(record.coefficient * normalization_factor);
        }
        let lane_count = lanes.lane_entry.len();
        lanes.values.clear();
        lanes.values.resize(lane_count, 0.0);
        lanes.lc_values.clear();
        if lc_form.is_some() {
            lanes.lc_values.resize(lane_count, 0.0);
        }
        if let Some(stats) = companion.stats.as_mut() {
            stats.record_call(route, entry_count, lane_count, structural_zero);
            let distinct = match entry_points {
                Some(points) => {
                    1 + points.windows(2).filter(|pair| pair[0] != pair[1]).count() as u64
                }
                None => entry_count as u64,
            };
            stats.local.distinct_points += distinct.min(entry_count as u64);
            let helicities = distinct_ids(&mut lanes.seen, &lanes.lane_helicity);
            stats.local.distinct_helicities_per_call_sum += helicities;
            stats.local.distinct_helicities_per_call_max =
                stats.local.distinct_helicities_per_call_max.max(helicities);
        }
        if lane_count == 0 {
            return Ok(());
        }
        // Per-lane sign rows: the entries' rows, re-indexed only when lanes skip entries.
        let lane_rows: Option<Vec<&[f64]>> = match signs {
            CompanionSigns::PerPoint(rows) if lane_count != entry_count => Some(
                lanes
                    .lane_entry
                    .iter()
                    .map(|entry| rows[*entry as usize])
                    .collect(),
            ),
            _ => None,
        };
        let lane_signs = match (&lane_rows, signs) {
            (Some(rows), _) => CompanionSigns::PerPoint(rows),
            (None, signs) => signs,
        };
        let ran = if eligible {
            run_whole_plan_lanes(
                companion,
                contraction,
                scratch.reborrow(),
                batch,
                &mut lanes,
                lane_signs,
                lc_form,
            )?
        } else {
            false
        };
        if !ran {
            run_per_helicity_lanes(
                companion,
                contraction,
                scratch.reborrow(),
                physics,
                normalization_factor,
                batch,
                &mut lanes,
                lane_signs,
                lc_form,
            )?;
        }
        for (entry, value) in lanes.lane_entry.iter().zip(&lanes.values) {
            output[*entry as usize] = *value;
        }
        if let Some(lc_output) = lc_output.as_deref_mut() {
            for (entry, value) in lanes.lane_entry.iter().zip(&lanes.lc_values) {
                lc_output[*entry as usize] = *value;
            }
        }
        Ok(())
    })();
    companion.lanes = lanes;
    companion.finish_stats_call();
    result
}

/// Lanes on the whole-plan family, tile by tile in lane order. False when the
/// first bind finds the resolver unable to bind lane sources (T4).
fn run_whole_plan_lanes(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    batch: F64MomentumBatchView<'_>,
    lanes: &mut CompanionLaneScratch,
    signs: CompanionSigns<'_>,
    lc_form: Option<CompanionLcForm>,
) -> RusticolResult<bool> {
    let CompanionTileScratch {
        external_source_count,
        point_tile_size,
        external_momenta,
        color_transform_re,
        color_transform_im,
        symmetric_group_color_workspace,
    } = scratch;
    let tile_size = companion.whole_plan_tile(point_tile_size);
    let lane_count = lanes.lane_entry.len();
    let CompanionLaneScratch {
        lane_point,
        lane_helicity,
        lane_scale,
        values,
        lc_values,
        seen,
        members,
        ..
    } = lanes;
    let mut tile_start = 0usize;
    while tile_start < lane_count {
        let tile_stop = (tile_start + tile_size).min(lane_count);
        let point_count = gather_lane_tile(
            external_momenta,
            external_source_count,
            point_tile_size,
            batch,
            &lane_point[tile_start..tile_stop],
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
            live_resolved: Some(live),
            stats,
            ..
        } = &mut *companion
        else {
            return Err(RusticolError::integrity(
                "persisted helicity companion has no primary local-color view",
            ));
        };
        if executor
            .prepare_whole_plan(
                plan,
                dispatch,
                4,
                live,
                point_count_u32,
                direct_point_count(tile_size)?,
            )?
            .is_none()
        {
            if tile_start == 0 {
                return Ok(false);
            }
            return Err(RusticolError::internal(
                "whole-plan companion family became ineligible mid-call",
            ));
        }
        if let Some(stats) = stats.as_mut() {
            let tile_members = match signs {
                CompanionSigns::PerPoint(rows) => {
                    distinct_members(members, &rows[tile_start..tile_stop])
                }
                CompanionSigns::Selected => 1,
            };
            stats.record_tile(
                point_count,
                distinct_ids(seen, &lane_helicity[tile_start..tile_stop]),
                tile_members,
                true,
            );
        }
        let tile = executor.execute_tile_lanes_unprofiled(
            &external_momenta[..input_len],
            &lane_helicity[tile_start..tile_stop],
            point_count_u32,
        )?;
        contract_companion_tile(
            tile,
            patterns.as_mut(),
            signs,
            tile_start..tile_stop,
            contraction,
            color_view,
            LaneScale::PerLane(&lane_scale[tile_start..tile_stop]),
            color_transform_re,
            color_transform_im,
            symmetric_group_color_workspace.as_mut(),
            lc_form.map(|form| CompanionLc {
                form,
                values: &mut lc_values[tile_start..tile_stop],
            }),
            |point, value| values[tile_start + point] += value,
        )?;
        tile_start = tile_stop;
    }
    Ok(true)
}

/// Lanes grouped by physics helicity (ascending, stable) on per-helicity
/// families, tiled at the lane's tile size: the pre-S3 companion path.
#[allow(clippy::too_many_arguments)]
fn run_per_helicity_lanes(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    physics: &PhysicsRuntime,
    normalization_factor: f64,
    batch: F64MomentumBatchView<'_>,
    lanes: &mut CompanionLaneScratch,
    signs: CompanionSigns<'_>,
    lc_form: Option<CompanionLcForm>,
) -> RusticolResult<()> {
    let reason = companion.executor.whole_plan_ineligible_reason();
    let CompanionTileScratch {
        external_source_count,
        point_tile_size,
        external_momenta,
        color_transform_re,
        color_transform_im,
        symmetric_group_color_workspace,
    } = scratch;
    let CompanionLaneScratch {
        lane_point,
        lane_helicity,
        lane_physics,
        values,
        lc_values,
        lc_sorted,
        order,
        members,
        ..
    } = lanes;
    order.clear();
    order.extend(0..lane_point.len() as u32);
    order.sort_by_key(|lane| lane_physics[*lane as usize]);
    // Tiles are contiguous in `order`, so LC lands there and is scattered at the end.
    lc_sorted.clear();
    if lc_form.is_some() {
        lc_sorted.resize(order.len(), 0.0);
    }
    let mut group_points = Vec::new();
    let mut group_rows = Vec::new();
    let mut group_start = 0usize;
    while group_start < order.len() {
        let physics_helicity_id = lane_physics[order[group_start] as usize];
        let group_stop = group_start
            + order[group_start..]
                .iter()
                .take_while(|lane| lane_physics[**lane as usize] == physics_helicity_id)
                .count();
        let group = &order[group_start..group_stop];
        let resolved_helicity_id = lane_helicity[group[0] as usize];
        let scale =
            companion_helicity_scale(physics, physics_helicity_id as usize, normalization_factor)?;
        group_points.clear();
        group_points.extend(group.iter().map(|lane| lane_point[*lane as usize]));
        group_rows.clear();
        if let CompanionSigns::PerPoint(rows) = signs {
            group_rows.extend(group.iter().map(|lane| rows[*lane as usize]));
        }
        let group_signs = match signs {
            CompanionSigns::PerPoint(_) => CompanionSigns::PerPoint(&group_rows),
            CompanionSigns::Selected => CompanionSigns::Selected,
        };
        let mut tile_start = 0usize;
        while tile_start < group.len() {
            let tile_stop = (tile_start + point_tile_size).min(group.len());
            let point_count = gather_lane_tile(
                external_momenta,
                external_source_count,
                point_tile_size,
                batch,
                &group_points[tile_start..tile_stop],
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
                stats,
                ..
            } = &mut *companion
            else {
                return Err(RusticolError::integrity(
                    "persisted helicity companion has no primary local-color view",
                ));
            };
            if let Some(stats) = stats.as_mut() {
                let tile_members = match group_signs {
                    CompanionSigns::PerPoint(rows) => {
                        distinct_members(members, &rows[tile_start..tile_stop])
                    }
                    CompanionSigns::Selected => 1,
                };
                stats.record_tile(point_count, 1, tile_members, false);
                stats.record_fallback(reason);
            }
            executor.prepare(plan, dispatch, resolved_helicity_id, 4, point_count_u32)?;
            let tile = executor
                .execute_tile_unprofiled(&external_momenta[..input_len], point_count_u32)?;
            contract_companion_tile(
                tile,
                patterns.as_mut(),
                group_signs,
                tile_start..tile_stop,
                contraction,
                color_view,
                LaneScale::Uniform(scale),
                color_transform_re,
                color_transform_im,
                symmetric_group_color_workspace.as_mut(),
                lc_form.map(|form| CompanionLc {
                    form,
                    values: &mut lc_sorted[group_start + tile_start..group_start + tile_stop],
                }),
                |point, value| values[group[tile_start + point] as usize] += value,
            )?;
            tile_start = tile_stop;
        }
        group_start = group_stop;
    }
    if lc_form.is_some() {
        for (position, lane) in order.iter().enumerate() {
            lc_values[*lane as usize] = lc_sorted[position];
        }
    }
    Ok(())
}

/// One runnable physics helicity over `batch` on the whole-plan family, tiled
/// as [`run_companion_points_into`]. `Ok(false)`: not eligible, the caller runs
/// the per-helicity family. Values accumulate through `accumulate`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_companion_uniform_whole_plan(
    companion: &mut RecurrencePersistedHelicitySelectorRuntime,
    contraction: &RecurrenceColorContraction,
    scratch: CompanionTileScratch<'_>,
    physics: &PhysicsRuntime,
    scale: f64,
    point_count_total: usize,
    resolved_helicity_id: u32,
    signs: CompanionSigns<'_>,
    route: CompanionRoute,
    mut flatten: impl FnMut(&mut Vec<f64>, usize, usize, usize, usize) -> RusticolResult<usize>,
    mut accumulate: impl FnMut(usize, f64),
    mut profile: Option<&mut UniformProfile>,
    mut lc: Option<CompanionLc<'_>>,
) -> RusticolResult<bool> {
    if !companion.whole_plan_eligible(physics)? {
        return Ok(false);
    }
    if matches!(signs, CompanionSigns::PerPoint(rows) if rows.len() != point_count_total) {
        return Err(RusticolError::internal(
            "pattern-resolved companion needs one sign row per point",
        ));
    }
    if let Some(stats) = companion.stats.as_mut() {
        stats.record_call(route, point_count_total, point_count_total, 0);
        stats.local.distinct_points += point_count_total as u64;
        stats.local.distinct_helicities_per_call_sum += 1;
        stats.local.distinct_helicities_per_call_max =
            stats.local.distinct_helicities_per_call_max.max(1);
    }
    if companion.whole_plan_zero(resolved_helicity_id) {
        companion.finish_stats_call();
        return Ok(true);
    }
    let CompanionTileScratch {
        external_source_count,
        point_tile_size,
        external_momenta,
        color_transform_re,
        color_transform_im,
        symmetric_group_color_workspace,
    } = scratch;
    let tile_size = companion.whole_plan_tile(point_tile_size);
    let mut lanes = std::mem::take(&mut companion.lanes);
    lanes.lane_helicity.clear();
    lanes
        .lane_helicity
        .resize(tile_size.min(point_count_total), resolved_helicity_id);
    let result = (|| {
        let mut tile_start = 0usize;
        while tile_start < point_count_total {
            let tile_stop = (tile_start + tile_size).min(point_count_total);
            let input_started = Instant::now();
            let point_count = flatten(
                external_momenta,
                external_source_count,
                point_tile_size,
                tile_start,
                tile_stop,
            )?;
            if let Some(profile) = profile.as_deref_mut() {
                profile.input_setup += input_started.elapsed();
            }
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
                live_resolved: Some(live),
                stats,
                ..
            } = &mut *companion
            else {
                return Err(RusticolError::integrity(
                    "persisted helicity companion has no primary local-color view",
                ));
            };
            let execution_started = Instant::now();
            if executor
                .prepare_whole_plan(
                    plan,
                    dispatch,
                    4,
                    live,
                    point_count_u32,
                    direct_point_count(tile_size)?,
                )?
                .is_none()
            {
                if tile_start == 0 {
                    return Ok(false);
                }
                return Err(RusticolError::internal(
                    "whole-plan companion family became ineligible mid-call",
                ));
            }
            if let Some(stats) = stats.as_mut() {
                stats.record_tile(point_count, 1, 1, true);
            }
            let lane_helicity = &lanes.lane_helicity[..point_count];
            let tile = if let Some(profile) = profile.as_deref_mut() {
                let (tile, report) = executor.execute_tile_lanes_profiled(
                    &external_momenta[..input_len],
                    lane_helicity,
                    point_count_u32,
                )?;
                profile.execution += execution_started.elapsed();
                add_persisted_execution_report(&mut profile.report, report);
                profile.momentum_scalar_values = profile.momentum_scalar_values.saturating_add(
                    (plan.momentum_forms().len() as u64)
                        .saturating_mul(4)
                        .saturating_mul(point_count as u64),
                );
                tile
            } else {
                executor.execute_tile_lanes_unprofiled(
                    &external_momenta[..input_len],
                    lane_helicity,
                    point_count_u32,
                )?
            };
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
            if let Some(profile) = profile.as_deref_mut() {
                profile.reduction += reduction_started.elapsed();
            }
            tile_start = tile_stop;
        }
        Ok(true)
    })();
    companion.lanes = lanes;
    companion.finish_stats_call();
    result
}

/// Timings of a profiled uniform whole-plan run.
pub(super) struct UniformProfile {
    pub(super) input_setup: Duration,
    pub(super) execution: Duration,
    pub(super) reduction: Duration,
    pub(super) report: PersistedHelicityFamilyExecutionReportV1,
    pub(super) momentum_scalar_values: u64,
}
