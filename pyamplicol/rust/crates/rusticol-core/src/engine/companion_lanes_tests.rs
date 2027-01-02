// SPDX-License-Identifier: 0BSD

//! S3 (helicity as data) and J2 (companion crossing) checks on generated FC
//! artifacts. `RUSTICOL_S3_ARTIFACTS`: artifact roots (path list), e.g. the
//! S7 3j/4j selector-only and default outputs. Every process with a companion
//! must run whole-plan; values must equal the per-helicity families bitwise.

use super::union_crossing_prototype_tests::{massless_point, push_test_assignment};
use super::*;

const POINTS: usize = 48;

fn set_batching(runtime: &mut NativeRuntime, enabled: bool) -> bool {
    match &mut runtime.execution_lane {
        NativeExecutionLane::Recurrence(lane) => {
            lane.set_companion_helicity_batching(enabled).unwrap()
        }
        NativeExecutionLane::RecurrenceSelector(lane) => {
            lane.set_companion_helicity_batching(enabled).unwrap()
        }
        _ => false,
    }
}

fn batching_census(runtime: &NativeRuntime) -> Option<Value> {
    let census: Value =
        serde_json::from_str(&runtime.on_the_fly_runtime_state_census_json().ok()??).ok()?;
    Some(census.get("helicity_batching")?.clone())
}

fn differing(left: &[f64], right: &[f64]) -> usize {
    left.iter()
        .zip(right)
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Within 1e-12 relative, or of the batch scale for vanishing helicity amplitudes.
fn close(left: f64, right: f64, scale: f64) -> bool {
    (left - right).abs() <= 1e-12 * left.abs().max(right.abs()).max(1e-6 * scale)
}

fn scale(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0, |max: f64, value| max.max(value.abs()))
}

/// Runnable physics helicities and a pseudo-random per-point choice among them.
fn mixed_helicities(runtime: &NativeRuntime, points: usize, salt: usize) -> Vec<u32> {
    let physics = runtime.runtime.physics.as_ref().unwrap();
    let runnable = physics
        .manifest
        .helicities
        .iter()
        .enumerate()
        .filter(|(_, helicity)| !helicity.structural_zero && helicity.coefficient != 0.0)
        .map(|(index, _)| index as u32)
        .collect::<Vec<_>>();
    // One structural-zero entry when the axis has one: it must give 0.
    let zero = physics
        .manifest
        .helicities
        .iter()
        .position(|helicity| helicity.structural_zero || helicity.coefficient == 0.0);
    (0..points)
        .map(|point| match zero {
            Some(zero) if point == 5 => zero as u32,
            _ => runnable[(point * 7 + salt * 3 + point / 3) % runnable.len()],
        })
        .collect()
}

fn template_momenta(n: usize, points: usize, seed: u64) -> Vec<f64> {
    (0..points)
        .flat_map(|point| massless_point(n, seed + point as u64).into_iter().flatten())
        .collect()
}

fn evaluate_points(runtime: &mut NativeRuntime, momenta: &[f64], helicities: &[u32]) -> Vec<f64> {
    let mut output = vec![f64::NAN; helicities.len()];
    runtime
        .evaluate_f64_into_with_selectors(
            momenta,
            helicities.len(),
            None,
            None,
            Some(helicities),
            None,
            &mut output,
        )
        .unwrap();
    output
}

fn evaluate_entries(
    runtime: &mut NativeRuntime,
    momenta: &[f64],
    ids: &[u32],
    helicities: &[u32],
) -> RusticolResult<Vec<f64>> {
    let offsets = (0..=ids.len()).collect::<Vec<_>>();
    let mut output = vec![f64::NAN; ids.len()];
    runtime.evaluate_assignments_f64_into(
        momenta,
        ids.len(),
        &offsets,
        ids,
        Some(helicities),
        None,
        AssignmentOutputMode::Total,
        &mut output,
    )?;
    Ok(output)
}

/// S3 vs per-helicity families (bitwise) and vs singleton calls (1e-12, bitwise
/// recorded), for per-point helicities, a uniform batch and union members.
#[test]
fn whole_plan_companion_equals_per_helicity_families_when_artifacts_are_supplied() {
    let Some(roots) = std::env::var_os("RUSTICOL_S3_ARTIFACTS") else {
        return;
    };
    let (mut checked, mut singleton_differ, mut singleton_total) = (0, 0, 0);
    let (mut mixed_differ, mut mixed_total, mut reference_differ) = (0, 0, 0);
    for root in std::env::split_paths(&roots) {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(root.join("artifact.json")).unwrap()).unwrap();
        for process in manifest["processes"].as_array().unwrap() {
            let id = process["id"].as_str().unwrap();
            let mut runtime = NativeRuntime::load(root.to_str().unwrap(), Some(id), None)
                .unwrap_or_else(|error| panic!("{id}: {error}"));
            if !set_batching(&mut runtime, true) {
                continue;
            }
            let n = runtime.runtime.external_count;
            let momenta = template_momenta(n, POINTS, 11);
            let helicities = mixed_helicities(&runtime, POINTS, checked);
            let batched = evaluate_points(&mut runtime, &momenta, &helicities);
            let census = batching_census(&runtime).unwrap();
            assert_eq!(census["helicity_batching"], "whole-plan", "{id}: {census}");
            assert!(
                census["whole_plan_ineligible_reason"].is_null(),
                "{id}: T1-T4 must hold on generated FC companions: {census}"
            );
            assert_eq!(census["binds"]["cold_whole_plan"], 1, "{id}: {census}");
            assert_eq!(census["binds"]["cold_per_helicity"], 0, "{id}: {census}");
            // A second call stays bound.
            let again = evaluate_points(&mut runtime, &momenta, &helicities);
            assert_eq!(bits(&again), bits(&batched), "{id}");
            let census = batching_census(&runtime).unwrap();
            assert_eq!(census["binds"]["cold_whole_plan"], 1, "{id}: {census}");
            // Uniform batch on the same family.
            let uniform = vec![helicities[0]; POINTS];
            let uniform_batched = evaluate_points(&mut runtime, &momenta, &uniform);
            assert_eq!(
                batching_census(&runtime).unwrap()["binds"]["cold_whole_plan"],
                1,
                "{id}"
            );
            // Singletons.
            for point in 0..POINTS {
                let single = evaluate_points(
                    &mut runtime,
                    &momenta[point * 4 * n..(point + 1) * 4 * n],
                    &helicities[point..=point],
                );
                assert!(
                    close(single[0], batched[point], scale(&batched)),
                    "{id} point {point} h{}: single {} batched {}",
                    helicities[point],
                    single[0],
                    batched[point]
                );
                singleton_total += 1;
                singleton_differ += usize::from(single[0].to_bits() != batched[point].to_bits());
            }
            // Per-helicity families (the pre-S3 path) at the same batch.
            set_batching(&mut runtime, false);
            let per_helicity = evaluate_points(&mut runtime, &momenta, &helicities);
            let uniform_per_helicity = evaluate_points(&mut runtime, &momenta, &uniform);
            // Reference: the pre-S3 path's own singleton vs uniform-batch spread.
            for point in 0..POINTS {
                let single = evaluate_points(
                    &mut runtime,
                    &momenta[point * 4 * n..(point + 1) * 4 * n],
                    &uniform[point..=point],
                );
                reference_differ +=
                    usize::from(single[0].to_bits() != uniform_per_helicity[point].to_bits());
            }
            let census = batching_census(&runtime).unwrap();
            assert_eq!(census["helicity_batching"], "per-helicity", "{id}");
            assert_eq!(
                census["binds"]["cold_whole_plan"], 1,
                "{id}: no whole-plan bind"
            );
            for (point, (left, right)) in batched.iter().zip(&per_helicity).enumerate() {
                assert!(
                    close(*left, *right, scale(&batched)),
                    "{id}: batched {point}"
                );
            }
            mixed_differ += differing(&batched, &per_helicity);
            mixed_total += POINTS;
            assert_eq!(
                bits(&uniform_batched),
                bits(&uniform_per_helicity),
                "{id}: uniform"
            );
            if let Some(zero) = helicities.get(5)
                && runtime
                    .runtime
                    .physics
                    .as_ref()
                    .unwrap()
                    .manifest
                    .helicities[*zero as usize]
                    .structural_zero
            {
                assert_eq!(batched[5].to_bits(), 0.0f64.to_bits(), "{id}");
            }
            // Union members: mixed members and helicities in one call.
            if runtime.flavour_union_pattern_resolved() {
                let count = runtime.flavour_union_assignments().unwrap().len();
                let ids = (0..POINTS)
                    .map(|point| ((point * 5) % count) as u32)
                    .collect::<Vec<_>>();
                if !runtime.flavour_union_assignments_crossed(&ids) {
                    set_batching(&mut runtime, true);
                    let entries =
                        evaluate_entries(&mut runtime, &momenta, &ids, &helicities).unwrap();
                    for point in 0..POINTS {
                        let single = evaluate_entries(
                            &mut runtime,
                            &momenta[point * 4 * n..(point + 1) * 4 * n],
                            &ids[point..=point],
                            &helicities[point..=point],
                        )
                        .unwrap();
                        assert!(
                            close(single[0], entries[point], scale(&entries)),
                            "{id} entry {point}"
                        );
                        singleton_total += 1;
                        singleton_differ +=
                            usize::from(single[0].to_bits() != entries[point].to_bits());
                    }
                    set_batching(&mut runtime, false);
                    let per_helicity =
                        evaluate_entries(&mut runtime, &momenta, &ids, &helicities).unwrap();
                    for (point, (left, right)) in entries.iter().zip(&per_helicity).enumerate() {
                        assert!(
                            close(*left, *right, scale(&entries)),
                            "{id}: entries {point}"
                        );
                    }
                    mixed_differ += differing(&entries, &per_helicity);
                    mixed_total += POINTS;
                }
            }
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "no companion process in the supplied artifacts"
    );
    eprintln!(
        "S3 companions checked {checked}; whole-plan vs per-helicity (mixed) differ bitwise at \
         {mixed_differ}/{mixed_total}, uniform bitwise; singleton vs batched differ bitwise at \
         {singleton_differ}/{singleton_total} (all within 1e-12); pre-S3 singleton vs uniform \
         batch differ bitwise at {reference_differ}/{}",
        checked * POINTS
    );
}

/// J2: a crossed member on a pattern-resolved companion runs at its signed
/// momenta. On a default lane it equals the main contracted route's matching
/// helicity column (another plan) within 1e-12; crossed and uncrossed entries
/// mixed in one whole-plan tile equal their singletons.
#[test]
fn crossed_companion_entries_match_the_main_route_when_artifacts_are_supplied() {
    let Some(roots) = std::env::var_os("RUSTICOL_S3_ARTIFACTS") else {
        return;
    };
    let (mut checked, mut differ) = (0, 0);
    for root in std::env::split_paths(&roots) {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(root.join("artifact.json")).unwrap()).unwrap();
        for process in manifest["processes"].as_array().unwrap() {
            let id = process["id"].as_str().unwrap();
            let mut runtime = NativeRuntime::load(root.to_str().unwrap(), Some(id), None).unwrap();
            if !runtime.flavour_union_pattern_resolved() || !set_batching(&mut runtime, true) {
                continue;
            }
            let selector_only = matches!(
                runtime.execution_lane,
                NativeExecutionLane::RecurrenceSelector(_)
            );
            let slots = runtime
                .flavour_union_relabelling
                .as_ref()
                .unwrap()
                .slot_crossings
                .clone();
            let n = slots.len();
            let crossable = |slot: usize| slots[slot] != NativeSlotCrossing::Refused;
            if slots
                .iter()
                .all(|slot| *slot == NativeSlotCrossing::MasslessVector)
            {
                continue;
            }
            let Some((initial, final_slot)) = (0..2)
                .flat_map(|initial| (2..n).map(move |final_slot| (initial, final_slot)))
                .find(|(initial, final_slot)| crossable(*initial) && crossable(*final_slot))
            else {
                continue;
            };
            let mut permutation = (0..n).collect::<Vec<_>>();
            permutation.swap(initial, final_slot);
            let template = runtime.flavour_union_assignments().unwrap()[0].clone();
            let crossed = push_test_assignment(
                &mut runtime,
                template.pdgs.clone(),
                permutation,
                template.patterns.clone(),
                template.pattern_signs.clone(),
            );
            // Even points crossed: q[initial] = -k[final], q[final] = -k[initial]
            // (conserved, crossed energies negative); odd points the template.
            let ids = (0..POINTS)
                .map(|point| if point % 2 == 0 { crossed } else { 0 })
                .collect::<Vec<_>>();
            let momenta = (0..POINTS)
                .flat_map(|point| {
                    let mut legs = massless_point(n, 101 + point as u64);
                    if point % 2 == 0 {
                        let (a, b) = (legs[initial], legs[final_slot]);
                        legs[initial] = b.map(|value| -value);
                        legs[final_slot] = a.map(|value| -value);
                    }
                    legs.into_iter().flatten()
                })
                .collect::<Vec<_>>();
            let helicities = mixed_helicities(&runtime, POINTS, 1);
            let companion = evaluate_entries(&mut runtime, &momenta, &ids, &helicities)
                .unwrap_or_else(|error| panic!("{id}: crossed companion entries: {error}"));
            assert!(companion.iter().all(|value| value.is_finite()), "{id}");
            for point in 0..POINTS {
                let single = evaluate_entries(
                    &mut runtime,
                    &momenta[point * 4 * n..(point + 1) * 4 * n],
                    &ids[point..=point],
                    &helicities[point..=point],
                )
                .unwrap();
                assert!(
                    close(single[0], companion[point], scale(&companion)),
                    "{id} entry {point}"
                );
            }
            set_batching(&mut runtime, false);
            let per_helicity = evaluate_entries(&mut runtime, &momenta, &ids, &helicities).unwrap();
            for (point, (left, right)) in companion.iter().zip(&per_helicity).enumerate() {
                assert!(
                    close(*left, *right, scale(&companion)),
                    "{id}: companion {point}"
                );
            }
            differ += differing(&companion, &per_helicity);
            set_batching(&mut runtime, true);
            if !selector_only {
                let width = runtime.helicity_ids().unwrap().len();
                let offsets = (0..=POINTS).collect::<Vec<_>>();
                let mut resolved = vec![f64::NAN; POINTS * width];
                runtime
                    .evaluate_assignments_f64_into(
                        &momenta,
                        POINTS,
                        &offsets,
                        &ids,
                        None,
                        None,
                        AssignmentOutputMode::PerHelicity,
                        &mut resolved,
                    )
                    .unwrap_or_else(|error| panic!("{id}: crossed main route: {error}"));
                for point in 0..POINTS {
                    let main = resolved[point * width + helicities[point] as usize];
                    assert!(
                        close(companion[point], main, scale(&companion)),
                        "{id} point {point}: companion {} main {main}",
                        companion[point]
                    );
                }
            }
            checked += 1;
        }
    }
    eprintln!(
        "J2 crossed companion templates checked {checked}; whole-plan vs per-helicity differ \
         bitwise at {differ}/{} entries (all within 1e-12)",
        checked * POINTS
    );
}

/// Mixed, uniform and union-entry values plus workspace bytes at one tile.
type TileReference = (Vec<f64>, Vec<f64>, Option<Vec<f64>>, u64);

/// Companion tile cap: results do not depend on the lane tile. Each process loads
/// at tiles 8, the default cap and 512 (pre-cap rule); uniform batches must be
/// bitwise, mixed batches and union entries within 1e-12 (bitwise recorded).
#[test]
fn companion_values_are_independent_of_the_tile_cap_when_artifacts_are_supplied() {
    use super::COMPANION_TILE_LANES_FOR_TEST as OVERRIDE;
    const LARGE: usize = 300;
    let Some(roots) = std::env::var_os("RUSTICOL_S3_ARTIFACTS") else {
        return;
    };
    let (mut checked, mut mixed_differ, mut mixed_total, mut smaller_workspace) = (0, 0, 0, 0);
    for root in std::env::split_paths(&roots) {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(root.join("artifact.json")).unwrap()).unwrap();
        for process in manifest["processes"].as_array().unwrap() {
            let id = process["id"].as_str().unwrap();
            let mut reference: Option<TileReference> = None;
            for tile in [Some(8), None, Some(512)] {
                OVERRIDE.with(|cell| cell.set(tile));
                let loaded = NativeRuntime::load(root.to_str().unwrap(), Some(id), None);
                OVERRIDE.with(|cell| cell.set(None));
                let mut runtime = loaded.unwrap_or_else(|error| panic!("{id}: {error}"));
                if !set_batching(&mut runtime, true) {
                    break;
                }
                let n = runtime.runtime.external_count;
                let momenta = template_momenta(n, LARGE, 23);
                let helicities = mixed_helicities(&runtime, LARGE, checked);
                let mixed = evaluate_points(&mut runtime, &momenta, &helicities);
                let uniform = evaluate_points(&mut runtime, &momenta, &vec![helicities[0]; LARGE]);
                let entries = runtime
                    .flavour_union_pattern_resolved()
                    .then(|| {
                        let count = runtime.flavour_union_assignments().unwrap().len();
                        (0..LARGE)
                            .map(|point| ((point * 5) % count) as u32)
                            .collect::<Vec<_>>()
                    })
                    .filter(|ids| !runtime.flavour_union_assignments_crossed(ids))
                    .map(|ids| {
                        evaluate_entries(&mut runtime, &momenta, &ids, &helicities).unwrap()
                    });
                let census = batching_census(&runtime).unwrap();
                assert_eq!(census["helicity_batching"], "whole-plan", "{id}: {census}");
                let workspace = census["workspace_bytes"].as_u64().unwrap_or(0);
                let Some((ref_mixed, ref_uniform, ref_entries, ref_workspace)) = &reference else {
                    reference = Some((mixed, uniform, entries, workspace));
                    continue;
                };
                assert_eq!(
                    bits(&uniform),
                    bits(ref_uniform),
                    "{id} tile {tile:?}: uniform"
                );
                for (point, (left, right)) in mixed.iter().zip(ref_mixed).enumerate() {
                    assert!(
                        close(*left, *right, scale(ref_mixed)),
                        "{id} tile {tile:?} point {point}: {left} vs {right}"
                    );
                }
                mixed_differ += differing(&mixed, ref_mixed);
                mixed_total += LARGE;
                if let (Some(entries), Some(ref_entries)) = (&entries, ref_entries) {
                    for (point, (left, right)) in entries.iter().zip(ref_entries).enumerate() {
                        assert!(
                            close(*left, *right, scale(ref_entries)),
                            "{id} tile {tile:?} entry {point}"
                        );
                    }
                    mixed_differ += differing(entries, ref_entries);
                    mixed_total += LARGE;
                }
                smaller_workspace += usize::from(tile.is_none() && *ref_workspace < workspace);
            }
            checked += usize::from(reference.is_some());
        }
    }
    assert!(
        checked > 0,
        "no companion process in the supplied artifacts"
    );
    eprintln!(
        "tile cap: {checked} companions at tiles 8/default/512; uniform bitwise; mixed differ \
         bitwise at {mixed_differ}/{mixed_total} (all within 1e-12); default workspace above \
         tile-8 workspace in {smaller_workspace}"
    );
}

/// J2 on generated artifacts: the loader accepts the companion-crossing
/// capability, and every crossed member runs at `q[r] = sigma_r p[pi_r]`; on a
/// default lane it equals the main contracted route's helicity column (1e-12).
#[test]
fn generated_crossed_members_match_the_main_route_when_artifacts_are_supplied() {
    let Some(roots) = std::env::var_os("RUSTICOL_S3_ARTIFACTS") else {
        return;
    };
    let (mut members, mut compared) = (0, 0);
    for root in std::env::split_paths(&roots) {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(root.join("artifact.json")).unwrap()).unwrap();
        for process in manifest["processes"].as_array().unwrap() {
            let id = process["id"].as_str().unwrap();
            let mut runtime = NativeRuntime::load(root.to_str().unwrap(), Some(id), None).unwrap();
            let Some(assignments) = runtime.flavour_union_assignments().map(<[_]>::to_vec) else {
                continue;
            };
            let selector_only = matches!(
                runtime.execution_lane,
                NativeExecutionLane::RecurrenceSelector(_)
            );
            for (index, assignment) in assignments.iter().enumerate() {
                let sigma = runtime.flavour_union_crossing(index).unwrap().momentum_signs.clone();
                if sigma.iter().all(|sign| *sign > 0) {
                    continue;
                }
                let n = sigma.len();
                let momenta = (0..POINTS)
                    .flat_map(|point| {
                        let legs = massless_point(n, 301 + point as u64);
                        (0..n)
                            .flat_map(|r| {
                                legs[assignment.permutation[r]].map(|x| f64::from(sigma[r]) * x)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let ids = vec![index as u32; POINTS];
                let helicities = mixed_helicities(&runtime, POINTS, index);
                let companion = evaluate_entries(&mut runtime, &momenta, &ids, &helicities)
                    .unwrap_or_else(|error| panic!("{id} member {index}: {error}"));
                assert!(companion.iter().all(|value| value.is_finite()), "{id}");
                assert!(companion.iter().any(|value| *value != 0.0), "{id} member {index}");
                members += 1;
                if selector_only {
                    continue;
                }
                let width = runtime.helicity_ids().unwrap().len();
                let offsets = (0..=POINTS).collect::<Vec<_>>();
                let mut resolved = vec![f64::NAN; POINTS * width];
                runtime
                    .evaluate_assignments_f64_into(
                        &momenta,
                        POINTS,
                        &offsets,
                        &ids,
                        None,
                        None,
                        AssignmentOutputMode::PerHelicity,
                        &mut resolved,
                    )
                    .unwrap_or_else(|error| panic!("{id} member {index}: main route: {error}"));
                for point in 0..POINTS {
                    let main = resolved[point * width + helicities[point] as usize];
                    assert!(
                        close(companion[point], main, scale(&companion)),
                        "{id} member {index} point {point}: companion {} main {main}",
                        companion[point]
                    );
                }
                compared += 1;
            }
        }
    }
    eprintln!(
        "J2 generated crossed members: {members} evaluated on the companion, {compared} \
         compared with the main contracted route"
    );
}
