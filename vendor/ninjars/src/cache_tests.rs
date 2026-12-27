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
    stop: bool,
}
impl FastMasters for Counted {
    fn evaluate(&mut self, family: FastMaster, args: &[C64], out: &mut [[C64; 3]], ok: &mut [bool]) -> Result<()> {
        if self.stop {
            return Err(ninjars::Error::Unsupported("stopped".into()));
        }
        if invariants(family).is_some() {
            self.rows += ok.len();
        }
        self.masters.evaluate(family, args, out, ok)
    }
}
fn counted() -> Counted {
    Counted { masters: OneLoopNativeMasters::new().unwrap(), rows: 0, stop: false }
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
