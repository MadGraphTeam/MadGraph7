//! The vectors against NinjaRS's scalar engine, bit for bit.
use super::*;
use crate::batch_tests::{Lanes, batch, bits as batch_bits, cases, load, singly, with_context};
use crate::cache::CachedMasters;
use crate::{SUCCESS, UNSTABLE};
use ninjars::fast::{FastAmplitude, FastInput, FastOptions, TensorNumerator};
use ninjars_symbolica::OneLoopNativeMasters;

fn masters() -> CachedMasters<OneLoopNativeMasters> {
    CachedMasters::new(OneLoopNativeMasters::new().unwrap())
}

fn scalar(x: &Lanes, l: usize) -> (FastStatus, FastResult) {
    let (n, nc) = (x.n, x.coeff.len() / x.mu2.len());
    let mut amplitude = FastAmplitude::new(n, x.rank, FastOptions::default()).unwrap();
    let mut tensor = TensorNumerator::new(x.rank, 1);
    tensor.set_coefficients(1, &x.coeff[l * nc..(l + 1) * nc]).unwrap();
    let input = FastInput {
        lanes: 1,
        shifts: x.p[l * n * 4..(l + 1) * n * 4].as_chunks::<4>().0,
        masses_squared: &x.m[l * n..(l + 1) * n],
        scales_squared: &x.mu2[l..l + 1],
        s_matrix: Some(&x.s[l * n * n..(l + 1) * n * n]),
    };
    let (mut r, mut s) = ([FastResult::default()], [FastStatus::NotEvaluated]);
    amplitude.evaluate(&input, &mut tensor, &mut masters(), &mut r, &mut s).unwrap();
    (s[0], r[0])
}

fn bits(r: &FastResult) -> [u64; 10] {
    let z = [r.laurent[0], r.laurent[1], r.laurent[2], r.cut_constructible, r.rational];
    std::array::from_fn(|k| if k % 2 == 0 { z[k / 2].re } else { z[k / 2].im }.to_bits())
}

/// The lanes that the vectors finish, each checked against the scalar engine.
fn compare(x: &Lanes, what: &str) -> u32 {
    let mut wide = LaneEngine::new(x.n, x.rank).unwrap();
    let all = Batch { coeff: &x.coeff, s: &x.s, p: &x.p, m: &x.m, mu2: &x.mu2 };
    let (done, r) = wide.evaluate(&all, &std::array::from_fn(|l| l), &mut masters()).unwrap();
    for l in 0..LANES {
        let (status, value) = scalar(x, l);
        if done >> l & 1 == 1 {
            assert_eq!(status, FastStatus::Success, "{what} lane {l}");
            assert_eq!(bits(&r[l]), bits(&value), "{what} lane {l}");
        }
    }
    done
}

/// A small generator of numbers in (-1, 1), the same in every run.
struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        ((self.0 >> 11) as f64) * 2f64.powi(-52) - 1.
    }
}

/// Loops of n lines with light-like or massive legs that conserve momentum.
/// `massless` lines have no mass; `width` gives the others an imaginary part.
fn random(n: usize, rank: usize, massless: usize, width: bool, seed: u64) -> Lanes {
    let mut g = Random(seed * 2 + 1);
    let mut x = Lanes { n, rank, coeff: vec![], s: vec![], p: vec![], m: vec![], mu2: vec![] };
    for _ in 0..LANES {
        let mut v = vec![[0f64; 4]];
        for i in 1..n {
            let k: [f64; 3] = std::array::from_fn(|_| 200. * g.next());
            let square = k.iter().map(|x| x * x).sum::<f64>() + if i % 2 == 0 { 0. } else { 1e4 };
            let sign = if i % 3 == 0 { -1. } else { 1. };
            let last = v[i - 1];
            v.push([last[0] + sign * square.sqrt(), last[1] + k[0], last[2] + k[1], last[3] + k[2]]);
        }
        for a in &v {
            for b in &v {
                let d: [f64; 4] = std::array::from_fn(|k| a[k] - b[k]);
                x.s.push(d[0] * d[0] - d[1] * d[1] - d[2] * d[2] - d[3] * d[3]);
            }
        }
        x.p.extend(v.iter().flatten());
        for i in 0..n {
            let mass = 100. * (1.5 + g.next());
            let im = if width { -mass } else { 0. };
            x.m.push(if i < massless { C64::ZERO } else { C64::new(mass * mass, im) });
        }
        let count = ninjars::fast::tensor_layout::ncoeff(rank);
        x.coeff.extend((0..count).map(|_| C64::new(g.next(), g.next())));
        x.mu2.push(1e4 * (2. + g.next()));
    }
    x
}

#[test]
fn recorded_loops_have_the_bits_of_the_scalar_engine() {
    for case in cases() {
        let x = load(&case, LANES);
        if x.rank <= x.n + 1 {
            assert_eq!(compare(&x, &format!("{case:?}")), 0b1111, "{case:?}");
        }
    }
}

#[test]
fn random_loops_have_the_bits_of_the_scalar_engine() {
    let (mut done, mut all) = (0, 0);
    for n in 1..=6 {
        for rank in 0..=(n + 1).min(6) {
            for seed in 0..12 {
                let x = random(n, rank, seed as usize % (n + 1), seed % 4 == 3, seed);
                done += compare(&x, &format!("n {n} rank {rank} seed {seed}")).count_ones();
                all += LANES as u32;
            }
        }
    }
    // the others are for the scalar engine, which may refuse them too
    assert!(done * 10 >= all * 9, "{done} of {all}");
}

#[test]
fn a_bad_lane_leaves_the_others_alone() {
    for case in cases() {
        let good = load(&case, LANES);
        if good.rank > good.n + 1 {
            continue;
        }
        let (n, nc) = (good.n, good.coeff.len() / LANES);
        for (bad, l) in [("nan", 1), ("degenerate", 2), ("infinite", 3)] {
            let mut x = load(&case, LANES);
            match bad {
                "nan" => x.coeff[l * nc] = C64::real(f64::NAN),
                "degenerate" => x.p[l * 4 * n..(l + 1) * 4 * n].fill(0.),
                _ => x.p[l * 4 * n + 4 * (n - 1)] = f64::INFINITY,
            }
            if bad == "infinite" && n == 1 {
                continue; // a tadpole does not depend on its momentum
            }
            let done = compare(&x, bad);
            assert_eq!(done | 1 << l, 0b1111, "{case:?} {bad}");
        }
    }
}

/// The integrals of several `random` calls, one of each in turn.
fn mix(parts: &[Lanes]) -> Lanes {
    let (n, rank) = (parts[0].n, parts[0].rank);
    let mut x = Lanes { n, rank, coeff: vec![], s: vec![], p: vec![], m: vec![], mu2: vec![] };
    for l in 0..LANES {
        for y in parts {
            let nc = y.coeff.len() / LANES;
            x.coeff.extend(&y.coeff[l * nc..(l + 1) * nc]);
            x.s.extend(&y.s[l * n * n..(l + 1) * n * n]);
            x.p.extend(&y.p[l * n * 4..(l + 1) * n * 4]);
            x.m.extend(&y.m[l * n..(l + 1) * n]);
            x.mu2.push(y.mu2[l]);
        }
    }
    x
}

/// Which integrals of a batch go in a vector, by the answer of `reduce`.
fn left(x: &Lanes) -> Vec<usize> {
    let all = Batch { coeff: &x.coeff, s: &x.s, p: &x.p, m: &x.m, mu2: &x.mu2 };
    let mut r = vec![FastResult::default(); x.mu2.len()];
    let mut s = vec![FastStatus::NotEvaluated; x.mu2.len()];
    let mut left = LaneEngine::new(x.n, x.rank).unwrap().reduce(&all, &mut masters(), &mut r, &mut s).unwrap();
    left.sort();
    for l in 0..s.len() {
        assert_eq!(s[l] == FastStatus::Success, !left.contains(&l));
    }
    left
}

#[test]
fn a_batch_of_several_kinds_has_the_bits_of_single_calls() {
    for (n, rank) in [(1, 1), (2, 2), (3, 3), (4, 4), (4, 5), (5, 5), (6, 6)] {
        // 4, 8 and 12 integrals with 0, 1 and 2 massless lines; then a massless line at another place
        let kinds = [0, 1, 1, 2, 2, 2].map(|k: usize| k.min(n));
        let mut parts: Vec<Lanes> = (0..).zip(kinds).map(|(seed, k)| random(n, rank, k, false, 40 + seed)).collect();
        if n > 1 {
            for l in 0..LANES {
                parts[1].m.swap(l * n, l * n + n - 1);
            }
        }
        let x = mix(&parts);
        assert!(left(&x).len() * 4 < x.mu2.len(), "n {n} rank {rank}");
        with_context(|context| {
            let (status, values) = batch(context, &x, 0);
            assert_eq!(status, SUCCESS);
            assert_eq!(batch_bits(&values), batch_bits(&singly(context, &x, 0)), "n {n} rank {rank}");
        });
    }
}

#[test]
fn single_or_unfinished_integrals_are_left_to_the_scalar_engine() {
    let mut x = mix(&[random(3, 3, 0, false, 1), random(3, 3, 1, false, 2)]);
    assert!(left(&x).is_empty());
    // the odd places have one massless line: three of them lose it, which makes seven of one kind and one of the other
    for l in [1, 3, 5] {
        x.m[3 * l] = C64::real(1e4);
    }
    assert_eq!(left(&x), [7]);
    // degenerate momenta, in the vector of the first four
    x.p[2 * 12..3 * 12].fill(0.);
    x.s[2 * 9..3 * 9].fill(0.);
    assert_eq!(left(&x), [2, 7]);
    with_context(|context| {
        let (status, values) = batch(context, &x, 0);
        assert_eq!((status, values[2].0), (SUCCESS, UNSTABLE));
        assert_eq!(batch_bits(&values), batch_bits(&singly(context, &x, 0)));
    });
}
