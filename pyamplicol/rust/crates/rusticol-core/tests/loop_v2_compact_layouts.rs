// SPDX-License-Identifier: 0BSD

//! The compact execution layouts of a row liveness (Wave B §3.1–§3.2) on
//! stored processes: for each `loop-runtime.pacbin` listed (colon-separated)
//! in `LOOP_COMPACT_PACBIN`, a set of non-contiguous Born-row selections is
//! formed with and without the compact layouts, every live family is
//! dressed by schedule B in binary64 at several lane counts, and the
//! numerators must agree bit for bit. Prints one JSON record per selection
//! with the object rows, chunk-input lane vectors and open-object peak the
//! compact layouts save. Ignored by default (it needs stored processes).

#![cfg(feature = "loop-v2")]

use rusticol_core::loop_runtime::read_loop_program_v4_json;
use rusticol_core::loop_v2::dress::{
    ChunkInputs, LaneData, Reads, V2Batch, Workspaces, input_vectors, input_vectors_in,
};
use rusticol_core::loop_v2::plan::{FormPolicy, LiveRows, LoopProgramV4, with_compact_layouts};
use rusticol_core::loop_v2::seeds::seeds;
use rusticol_core::loop_v2::trie::run_family_on;
use rusticol_core::pacbin::PacbinReader;
use serde_json::json;
use symbolica::domains::float::Complex;
use symbolica::domains::rational::Rational;

/// xorshift64*: reproducible inputs without a dependency.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    fn complex(&mut self) -> Complex<f64> {
        Complex::new(self.next(), self.next())
    }

    fn rational(&mut self) -> Rational {
        Rational::from(((self.next() * 1000.0).round() as i64, 7))
    }
}

fn batch(plan: &LoopProgramV4, points: usize) -> V2Batch<f64> {
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let block: usize = plan.block_rows.iter().sum();
    V2Batch {
        momenta: (0..points)
            .map(|_| (0..4 * plan.legs).map(|_| random.rational()).collect())
            .collect(),
        scales: vec![Rational::from(1); points],
        masses: (0..plan.masses).map(|_| Rational::from(0)).collect(),
        masses_imaginary: Vec::new(),
        leg_masses: Vec::new(),
        constants: (0..plan.constants).map(|_| random.complex()).collect(),
        block_rows: (0..points)
            .map(|_| (0..block).map(|_| random.complex()).collect())
            .collect(),
        born: (0..points)
            .map(|_| {
                (0..plan.rows * plan.born_components)
                    .map(|_| random.complex())
                    .collect()
            })
            .collect(),
    }
}

/// Per live family its accumulators' bits, and the largest open-object
/// peak (reals) of a walk.
fn dress<const L: usize>(
    plan: &LoopProgramV4,
    live: &LiveRows,
    batch: &V2Batch<f64>,
) -> (Vec<Vec<Vec<u64>>>, usize) {
    let points: Vec<usize> = (0..batch.points().min(L)).collect();
    let data = LaneData::<f64, L>::new(plan, batch, &points, &0.0).unwrap();
    let seeds = seeds(plan, &data);
    let mut inputs = ChunkInputs::new(plan).with_live(Some(live));
    let family = |f: usize| live.family(f).unwrap_or(&plan.families[f]);
    let reads = Reads::of_families(live.families().iter().map(|&f| family(f)));
    inputs.prepare(plan, &data, &reads, &reads);
    let workspaces = Workspaces::new(1, &0.0);
    let mut peak = 0;
    let out = live
        .families()
        .iter()
        .map(|&f| {
            let run = run_family_on::<f64, L>(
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
            run.numerator
                .accumulators
                .iter()
                .map(|a| a.iter().map(|x| x.to_bits()).collect())
                .collect()
        })
        .collect();
    (out, peak)
}

/// The Born-row selections of a plan: every other row, a sparse
/// pseudo-random subset and the rows but the first and last.
fn selections(rows: usize) -> Vec<(&'static str, Vec<bool>)> {
    let mut random = Random(0x0123_4567_89ab_cdef);
    vec![
        ("alternate", (0..rows).map(|h| h % 2 == 1).collect()),
        ("sparse", (0..rows).map(|_| random.next() > 0.4).collect()),
        (
            "inner",
            (0..rows).map(|h| h > 0 && h + 1 < rows).collect(),
        ),
    ]
}

fn compare(path: &str) {
    let reader = PacbinReader::open(path).expect("PACBIN");
    let json = read_loop_program_v4_json(&reader).expect("plan member");
    let plan = LoopProgramV4::load_with(&json, FormPolicy::Rule).expect("plan");
    let families: Vec<usize> = (0..plan.families.len()).collect();
    let batch = batch(&plan, 8);
    let split_steps = plan
        .families
        .iter()
        .flat_map(|f| &f.steps)
        .filter(|s| s.split.is_some())
        .count();
    for (name, rows) in selections(plan.rows) {
        let Some(compact) = with_compact_layouts(true, || plan.live_rows(&rows, &families).unwrap())
        else {
            continue;
        };
        let identity = with_compact_layouts(false, || plan.live_rows(&rows, &families).unwrap())
            .expect("the same liveness");
        assert_eq!(compact.families(), identity.families());
        assert_eq!(compact.read.factors, identity.read.factors);
        assert_eq!(compact.read.currents, identity.read.currents);
        let (a1, _) = dress::<1>(&plan, &compact, &batch);
        let (b1, _) = dress::<1>(&plan, &identity, &batch);
        assert_eq!(a1, b1, "{path} {name}: L = 1");
        let (a4, _) = dress::<4>(&plan, &compact, &batch);
        let (b4, _) = dress::<4>(&plan, &identity, &batch);
        assert_eq!(a4, b4, "{path} {name}: L = 4");
        let (a8, peak_compact) = dress::<8>(&plan, &compact, &batch);
        let (b8, peak_identity) = dress::<8>(&plan, &identity, &batch);
        assert_eq!(a8, b8, "{path} {name}: L = 8");
        let compact_vectors = |live: Option<&LiveRows>| -> usize {
            let reads = Reads::of_families(
                live.unwrap()
                    .families()
                    .iter()
                    .map(|&f| live.unwrap().family(f).unwrap_or(&plan.families[f])),
            );
            let compact = live.map(|live| &*live.compact);
            [(0, &reads.factors), (2, &reads.currents)]
                .into_iter()
                .flat_map(|(store, ids)| ids.iter().map(move |&id| (store, id)))
                .map(|(store, id)| input_vectors_in(&plan, compact, store, id))
                .sum()
        };
        let full_inputs: usize = {
            let reads = Reads::of_families(
                identity
                    .families()
                    .iter()
                    .map(|&f| identity.family(f).unwrap_or(&plan.families[f])),
            );
            [(0, &reads.factors), (2, &reads.currents)]
                .into_iter()
                .flat_map(|(store, ids)| ids.iter().map(move |&id| (store, id)))
                .map(|(store, id)| input_vectors(&plan, store, id))
                .sum()
        };
        println!(
            "{}",
            json!({
                "path": path,
                "selection": name,
                "kept_rows": rows.iter().filter(|&&r| r).count(),
                "rows": plan.rows,
                "columns": plan.columns,
                "dressed": plan.dressed,
                "split_steps": split_steps,
                "live_families": compact.families().len(),
                "compact_object_rows_dropped": compact.compact_object_rows(),
                "compact_factors": compact.compact.factors.iter().flatten().count(),
                "compact_currents": compact.compact.currents.iter().flatten().count(),
                "input_vectors_identity": full_inputs,
                "input_vectors_compact": compact_vectors(Some(&compact)),
                "open_object_peak_reals_identity_l8": peak_identity,
                "open_object_peak_reals_compact_l8": peak_compact,
                "bitwise_equal_l1_l4_l8": true,
            })
        );
    }
}

#[test]
#[ignore = "needs stored processes: set LOOP_COMPACT_PACBIN"]
fn compact_layouts_are_bitwise_the_identity_layouts_on_stored_processes() {
    let paths = std::env::var("LOOP_COMPACT_PACBIN").expect("LOOP_COMPACT_PACBIN");
    for path in paths.split(':').filter(|p| !p.is_empty()) {
        compare(path);
    }
}
