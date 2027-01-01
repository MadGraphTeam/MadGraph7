//! Time of a batch against single calls, on MadLoop's recorded integrals.
//! Usage: cargo run --release --example batch_timing
//! The integrals of a case have few different kinematics, so the master
//! integrals come from the cache: this times the reduction alone.
use madloop_ninjars::*;
use ninjars::fast::C64;
use serde_json::Value;
use std::time::Instant;

fn numbers(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(numbers).collect(),
        x => vec![x.as_f64().unwrap()],
    }
}
fn complex(v: &Value) -> Vec<C64> {
    numbers(v).chunks(2).map(|z| C64::new(z[0], z[1])).collect()
}

fn main() {
    let mut context = std::ptr::null_mut();
    assert_eq!(unsafe { ninjars_context_create(ninjars_abi_version(), &mut context) }, 0);
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/cases");
    let mut cases: Vec<_> = std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().path()).collect();
    cases.sort();
    println!("microseconds per integral, for calls with 1, 4, 8 and 32 integrals");
    for path in cases {
        let case: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let (n, rank) = (case["n"].as_i64().unwrap() as i32, case["rank"].as_i64().unwrap() as i32);
        let recorded = case["lanes"].as_array().unwrap();
        print!("n {n} rank {rank}");
        for size in [1, 4, 8, 32] {
            let (mut c, mut s, mut p, mut m, mut mu2) = (vec![], vec![], vec![], vec![], vec![]);
            for lane in recorded.iter().cycle().take(size) {
                c.extend(complex(&lane["tensor"]));
                s.extend(numbers(&lane["s_matrix"]));
                p.extend(numbers(&lane["shifts"]));
                m.extend(complex(&lane["masses_squared"]));
                mu2.push(lane["mu_squared"].as_f64().unwrap());
            }
            let (mut l, mut r) = (vec![C64::ZERO; 3 * size], vec![C64::ZERO; size]);
            let mut status = vec![0; size];
            let mut call = || {
                let ok = unsafe {
                    ninjars_evaluate_dp_batch(
                        context, n, rank, size, c.len(), c.as_ptr(), s.as_ptr(), s.len(), p.as_ptr(), p.len(),
                        m.as_ptr(), m.len(), mu2.as_ptr(), l.as_mut_ptr(), l.len(), r.as_mut_ptr(), r.len(),
                        status.as_mut_ptr(), 0, 0,
                    )
                };
                assert!(ok == 0 && status.iter().all(|x| *x == 0));
            };
            let calls = 40_000 / size;
            let times = (0..7).map(|_| {
                let start = Instant::now();
                (0..calls).for_each(|_| call());
                start.elapsed().as_secs_f64() * 1e6 / (calls * size) as f64
            });
            print!("  {:6.3}", times.fold(f64::MAX, f64::min));
        }
        println!("  {}", path.file_stem().unwrap().to_string_lossy());
    }
    unsafe { ninjars_context_destroy(context) };
}
