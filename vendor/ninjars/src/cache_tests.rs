use super::*;
use crate::batch_tests::{Lanes, cases, load};
use ninjars::fast::{
    FastAmplitude, FastInput, FastOptions, FastResult, FastStatus, TensorNumerator,
};
use ninjars_symbolica::OneLoopNativeMasters;

type Row = (bool, Vec<[u64; 6]>);

fn rows(ok: &[bool], out: &[[C64; 3]]) -> Vec<Row> {
    let width = out.len() / ok.len();
    let bits = |t: &[C64; 3]| std::array::from_fn(|k| if k % 2 == 0 { t[k / 2].re } else { t[k / 2].im }.to_bits());
    // the values of a failed row are unspecified
    let row = |(ok, out): (&bool, &[[C64; 3]])| (*ok, if *ok { out.iter().map(bits).collect() } else { vec![] });
    ok.iter().zip(out.chunks_exact(width)).map(row).collect()
}

/// The provider, counting the rows it evaluates for the families with a
/// table; `stop` makes it fail.
struct Counted {
    masters: OneLoopNativeMasters,
    rows: usize,
    /// The arguments of the last evaluation.
    last: Vec<C64>,
    stop: bool,
}
impl FastMasters for Counted {
    fn evaluate(&mut self, family: FastMaster, args: &[C64], out: &mut [[C64; 3]], ok: &mut [bool]) -> Result<()> {
        if self.stop {
            return Err(ninjars::Error::Unsupported("stopped".into()));
        }
        if invariants(family).is_some() {
            self.rows += ok.len();
            self.last = args.to_vec();
        }
        self.masters.evaluate(family, args, out, ok)
    }
}
fn counted() -> Counted {
    Counted { masters: OneLoopNativeMasters::new().unwrap(), rows: 0, last: vec![], stop: false }
}

/// Answers from the cache, each compared with the provider's.
struct Compared {
    cached: CachedMasters<Counted>,
    direct: Counted,
}
impl FastMasters for Compared {
    fn evaluate(&mut self, family: FastMaster, args: &[C64], out: &mut [[C64; 3]], ok: &mut [bool]) -> Result<()> {
        let (mut expected, mut fine) = (out.to_vec(), ok.to_vec());
        self.direct.evaluate(family, args, &mut expected, &mut fine)?;
        self.cached.evaluate(family, args, out, ok)?;
        assert_eq!(rows(ok, out), rows(&fine, &expected), "{family:?}");
        Ok(())
    }
}

fn reduce(x: &Lanes, masters: &mut impl FastMasters) {
    let lanes = x.mu2.len();
    let mut amplitude = FastAmplitude::new(x.n, x.rank, FastOptions::default()).unwrap();
    let mut tensor = TensorNumerator::new(x.rank, lanes);
    tensor.set_coefficients(lanes, &x.coeff).unwrap();
    let mut results = vec![FastResult::default(); lanes];
    let mut statuses = vec![FastStatus::NotEvaluated; lanes];
    let input = FastInput {
        lanes,
        shifts: x.p.as_chunks::<4>().0,
        masses_squared: &x.m,
        scales_squared: &x.mu2,
        s_matrix: Some(&x.s),
    };
    amplitude.evaluate(&input, &mut tensor, masters, &mut results, &mut statuses).unwrap();
    assert!(statuses.iter().all(|s| *s == FastStatus::Success));
}

#[test]
fn reductions_get_the_bits_of_the_provider() {
    // enough slots, then so few that values are always being replaced
    for slots in [SLOTS, 4, 1] {
        let mut masters = Compared { cached: CachedMasters::with_slots(counted(), slots), direct: counted() };
        for _ in 0..2 {
            for case in cases() {
                for lanes in [1, 3, 8] {
                    reduce(&load(&case, lanes), &mut masters);
                }
            }
        }
        let (evaluated, asked) = (masters.cached.provider.rows, masters.direct.rows);
        assert!(evaluated < asked, "{evaluated} of {asked} with {slots} slots");
        if slots == SLOTS {
            assert!(6 * evaluated < asked, "{evaluated} of {asked}: eight lanes ask for each master");
        }
    }
}

fn bubbles(points: &[[f64; 4]]) -> Vec<C64> {
    points.iter().flatten().map(|&x| C64::real(x)).collect()
}

fn ask(cached: &mut CachedMasters<Counted>, args: &[C64]) -> Result<Vec<Row>> {
    let n = args.len() / 4;
    let (mut out, mut ok) = (vec![[C64::ZERO; 3]; 3 * n], vec![false; n]);
    cached.evaluate(FastMaster::BubbleRank2, args, &mut out, &mut ok)?;
    Ok(rows(&ok, &out))
}

/// A triangle or a box from each of its propagators, both ways round.
fn equivalent(family: FastMaster, point: &[C64]) -> Vec<Vec<C64>> {
    let list = |places: &[usize]| places.iter().map(|&i| point[i]).collect();
    if family == FastMaster::C0 { TRIANGLES.iter().map(|l| list(l)).collect() } else { BOXES.iter().map(|l| list(l)).collect() }
}

#[test]
fn a_direction_evaluates_a_triangle_or_a_box_once() {
    let point = |x: &[f64]| x.iter().map(|&x| C64::real(x)).collect::<Vec<_>>();
    // q² of the sides and diagonals, m² and mu²
    let triangle = point(&[29929., 1200., 250000., 0., 29929., 8100., 40000.]);
    let square = point(&[29929., 1200., 300., 40000., 250000., -60000., 0., 29929., 8100., 400., 40000.]);
    for (family, point) in [(FastMaster::C0, &triangle), (FastMaster::D0, &square)] {
        let all = equivalent(family, point);
        assert!(all.iter().enumerate().all(|(i, a)| all[..i].iter().all(|b| a != b)), "{family:?}");
        assert_eq!(&all[0], point);
        let ask = |cached: &mut CachedMasters<Counted>, args: &[C64]| {
            let n = args.len() / point.len();
            let (mut out, mut ok) = (vec![[C64::ZERO; 3]; n], vec![false; n]);
            cached.evaluate(family, args, &mut out, &mut ok).unwrap();
            assert!(ok.iter().all(|ok| *ok));
            out
        };
        // the same function, up to rounding
        let mut cached = CachedMasters::new(counted());
        let asked = ask(&mut cached, &all.concat());
        assert_eq!(cached.provider.rows, all.len());
        for value in &asked {
            for (a, b) in value.iter().zip(&asked[0]) {
                assert!((a.re - b.re).abs() + (a.im - b.im).abs() < 1e-10 * asked[0][0].abs(), "{asked:?}");
            }
        }
        // one evaluation per direction, one of those above, whatever is asked first
        let mut chosen = vec![];
        for (k, order) in [Order::Smallest, Order::Largest].into_iter().enumerate() {
            cached.order = order;
            for one_by_one in [true, false] {
                let mut fresh = CachedMasters::new(counted());
                fresh.order = order;
                let out = if one_by_one {
                    all.iter().rev().flat_map(|args| ask(&mut fresh, args)).collect()
                } else {
                    ask(&mut fresh, &all.concat())
                };
                assert_eq!(fresh.provider.rows, 1, "{family:?} {order:?}");
                let ok = vec![true; out.len()];
                assert!(rows(&ok, &out).iter().all(|row| *row == rows(&ok, &out)[0]));
                assert_eq!(rows(&ok, &out), rows(&ok, &ask(&mut cached, &all.concat())));
                chosen.push(fresh.provider.last[..].to_vec());
            }
            assert_eq!(chosen[2 * k], chosen[2 * k + 1]);
            assert!(all.contains(&chosen[2 * k]));
        }
        assert_ne!(chosen[0], chosen[2], "the two directions share {family:?}");
        assert_eq!(cached.provider.rows, all.len());
    }
}

#[test]
fn repeated_and_failed_rows_of_one_call() {
    let (a, b) = ([500., 9., 4., 100.], [300., 9., 4., 100.]);
    let refused = [500., 9., 4., -1.]; // a negative scale
    for slots in [SLOTS, 1] {
        let mut cached = CachedMasters::with_slots(counted(), slots);
        let first = ask(&mut cached, &bubbles(&[a, a, refused, b, a, refused])).unwrap();
        assert_eq!(first[0], first[1]);
        assert_eq!(first[0], first[4]);
        assert_ne!(first[0], first[3]);
        assert_eq!(first.iter().map(|r| r.0).collect::<Vec<_>>(), [true, true, false, true, true, false]);
        if slots == SLOTS {
            assert_eq!(cached.provider.rows, 3);
        }
        assert_eq!(ask(&mut cached, &bubbles(&[b, a, refused])).unwrap()[..2], [first[3].clone(), first[0].clone()]);
        if slots == SLOTS {
            // only the refused row is asked again
            assert_eq!(cached.provider.rows, 4);
        }
        // a complex invariant is refused as by the provider, and not mistaken for the real one
        let mut complex = bubbles(&[a]);
        complex[0].im = 1.;
        assert!(!ask(&mut cached, &complex).unwrap()[0].0);
    }
}

#[test]
fn an_error_empties_the_cache() {
    let (a, b) = ([500., 9., 4., 100.], [300., 9., 4., 100.]);
    let mut cached = CachedMasters::new(counted());
    let expected = ask(&mut cached, &bubbles(&[a, b])).unwrap();
    let mut cached = CachedMasters::new(counted());
    ask(&mut cached, &bubbles(&[a])).unwrap();
    cached.provider.stop = true;
    assert!(ask(&mut cached, &bubbles(&[b])).is_err());
    cached.provider.stop = false;
    assert_eq!(ask(&mut cached, &bubbles(&[a, b])).unwrap(), expected);
}
