//! The batch entry against one call per numerator, on MadLoop's recorded calls.
use super::*;
use serde_json::Value;

pub(crate) struct Lanes {
    pub(crate) n: usize,
    pub(crate) rank: usize,
    pub(crate) coeff: Vec<C64>,
    pub(crate) s: Vec<f64>,
    pub(crate) p: Vec<f64>,
    pub(crate) m: Vec<C64>,
    pub(crate) mu2: Vec<f64>,
}

fn complex(v: &Value) -> C64 {
    C64::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}

/// `lanes` calls made of the three of a case in turn, with other coefficients.
pub(crate) fn load(path: &std::path::Path, lanes: usize) -> Lanes {
    let case: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let recorded = case["lanes"].as_array().unwrap();
    let mut out = Lanes {
        n: case["n"].as_u64().unwrap() as usize,
        rank: case["rank"].as_u64().unwrap() as usize,
        coeff: vec![],
        s: vec![],
        p: vec![],
        m: vec![],
        mu2: vec![],
    };
    let rows = |v: &Value| -> Vec<f64> {
        let rows = v.as_array().unwrap().iter();
        rows.flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    for l in 0..lanes {
        let lane = &recorded[l % recorded.len()];
        let factor = C64::real(1. + l as f64 / 7.);
        let tensor = lane["tensor"].as_array().unwrap().iter();
        out.coeff.extend(tensor.map(|z| complex(z) * factor));
        out.s.extend(rows(&lane["s_matrix"]));
        out.p.extend(rows(&lane["shifts"]));
        let masses = lane["masses_squared"].as_array().unwrap().iter();
        out.m.extend(masses.map(complex));
        out.mu2.push(lane["mu_squared"].as_f64().unwrap());
    }
    out
}

const MARK: C64 = C64 { re: 991., im: 992. };

/// Status, Laurent coefficients and rational term of each lane.
pub(crate) type Values = Vec<(i32, [C64; 3], C64)>;

pub(crate) fn batch(context: *mut Context, x: &Lanes, pole_mode: i32) -> (i32, Values) {
    batch_in_direction(context, x, pole_mode, 0)
}

fn batch_in_direction(context: *mut Context, x: &Lanes, pole_mode: i32, direction: i32) -> (i32, Values) {
    let lanes = x.mu2.len();
    let (mut laurent, mut rational) = (vec![MARK; 3 * lanes], vec![MARK; lanes]);
    let mut statuses = vec![-1; lanes];
    let status = unsafe {
        ninjars_evaluate_dp_batch(
            context,
            x.n as i32,
            x.rank as i32,
            lanes,
            x.coeff.len(),
            x.coeff.as_ptr(),
            x.s.as_ptr(),
            x.s.len(),
            x.p.as_ptr(),
            x.p.len(),
            x.m.as_ptr(),
            x.m.len(),
            x.mu2.as_ptr(),
            laurent.as_mut_ptr(),
            laurent.len(),
            rational.as_mut_ptr(),
            rational.len(),
            statuses.as_mut_ptr(),
            pole_mode,
            direction,
        )
    };
    let lane = |l: usize| {
        let values = std::array::from_fn(|k| laurent[3 * l + k]);
        (statuses[l], values, rational[l])
    };
    (status, (0..lanes).map(lane).collect())
}

pub(crate) fn singly(context: *mut Context, x: &Lanes, pole_mode: i32) -> Values {
    let (n, lanes) = (x.n, x.mu2.len());
    let nc = x.coeff.len() / lanes;
    let one = |l: usize| {
        let (mut laurent, mut rational) = ([MARK; 3], MARK);
        let status = unsafe {
            ninjars_evaluate_dp_with_poles(
                context,
                n as i32,
                x.rank as i32,
                nc,
                x.coeff[l * nc..].as_ptr(),
                x.s[l * n * n..].as_ptr(),
                n * n,
                x.p[l * n * 4..].as_ptr(),
                n * 4,
                x.m[l * n..].as_ptr(),
                n,
                x.mu2[l],
                laurent.as_mut_ptr(),
                3,
                &mut rational,
                1,
                pole_mode,
            )
        };
        (status, laurent, rational)
    };
    (0..lanes).map(one).collect()
}

pub(crate) fn bits(values: &Values) -> Vec<(i32, [u64; 8])> {
    let bits = |(status, l, r): &(i32, [C64; 3], C64)| {
        let all = [l[0], l[1], l[2], *r];
        let part = |k: usize| if k % 2 == 0 { all[k / 2].re } else { all[k / 2].im };
        (*status, std::array::from_fn(|k| part(k).to_bits()))
    };
    values.iter().map(bits).collect()
}

pub(crate) fn with_context(body: impl FnOnce(*mut Context)) {
    let mut context = std::ptr::null_mut();
    assert_eq!(unsafe { ninjars_context_create(ABI_VERSION, &mut context) }, SUCCESS);
    body(context);
    assert_eq!(unsafe { ninjars_context_destroy(context) }, SUCCESS);
}

pub(crate) fn cases() -> Vec<std::path::PathBuf> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/cases");
    let cases = std::fs::read_dir(folder).unwrap();
    cases.map(|f| f.unwrap().path()).collect()
}

#[test]
fn every_lane_has_the_bits_of_its_own_call() {
    with_context(|context| {
        let cases = cases();
        assert!(cases.len() >= 7);
        for case in cases {
            for (lanes, pole_mode) in [(1, 0), (2, 0), (5, 0), (8, 3), (33, 0)] {
                let x = load(&case, lanes);
                let (status, values) = batch(context, &x, pole_mode);
                assert_eq!(status, SUCCESS);
                assert!(values.iter().all(|v| v.0 == SUCCESS), "{case:?}");
                assert_eq!(bits(&values), bits(&singly(context, &x, pole_mode)), "{case:?}");
            }
        }
    });
}

/// Lane l of x.
fn lane(x: &Lanes, l: usize) -> Lanes {
    let (n, nc) = (x.n, x.coeff.len() / x.mu2.len());
    Lanes {
        n,
        rank: x.rank,
        coeff: x.coeff[l * nc..(l + 1) * nc].to_vec(),
        s: x.s[l * n * n..(l + 1) * n * n].to_vec(),
        p: x.p[l * n * 4..(l + 1) * n * 4].to_vec(),
        m: x.m[l * n..(l + 1) * n].to_vec(),
        mu2: vec![x.mu2[l]],
    }
}

#[test]
fn in_a_direction_every_lane_has_the_bits_of_its_own_batch() {
    for case in cases() {
        let x = load(&case, 7);
        let (mut asked, mut apart) = (vec![], [vec![], vec![]]);
        with_context(|context| asked = batch(context, &x, 0).1);
        // each lane in a context that has seen nothing
        for l in 0..7 {
            for direction in [1, 2] {
                with_context(|context| {
                    let (status, values) = batch_in_direction(context, &lane(&x, l), 0, direction);
                    assert_eq!(status, SUCCESS);
                    apart[direction as usize - 1].extend(values);
                });
            }
        }
        with_context(|context| {
            for direction in [2, 1, 2, 0, 1] {
                let (status, values) = batch_in_direction(context, &x, 0, direction);
                assert_eq!(status, SUCCESS);
                let expected = if direction == 0 { &asked } else { &apart[direction as usize - 1] };
                assert_eq!(bits(&values), bits(expected), "{case:?} {direction}");
                for (value, asked) in values.iter().zip(&asked) {
                    let size = asked.1.iter().map(|z| z.abs()).fold(0., f64::max);
                    assert!((0..3).all(|k| (value.1[k] - asked.1[k]).abs() < 1e-8 * size), "{case:?} {value:?} {asked:?}");
                }
            }
        });
    }
}

#[test]
fn a_lane_that_fails_leaves_the_others_alone() {
    with_context(|context| {
        let case = &cases()[0];
        let good = singly(context, &load(case, 6), 0);
        // a refused input, then degenerate kinematics
        for unstable in [false, true] {
            let mut x = load(case, 6);
            if unstable {
                x.p[2 * 4 * x.n..3 * 4 * x.n].fill(0.);
                x.s[2 * x.n * x.n..3 * x.n * x.n].fill(0.);
            } else {
                let nc = x.coeff.len() / 6;
                x.coeff[2 * nc] = C64::real(f64::NAN);
            }
            let (status, values) = batch(context, &x, 0);
            assert_eq!(status, SUCCESS);
            assert_eq!(bits(&values), bits(&singly(context, &x, 0)));
            assert_eq!(values[2], (if unstable { UNSTABLE } else { ERROR }, [MARK; 3], MARK));
            for l in [0, 1, 3, 4, 5] {
                assert_eq!(bits(&vec![values[l]]), bits(&vec![good[l]]));
            }
        }
    });
}

#[test]
fn an_invalid_batch_writes_nothing() {
    with_context(|context| {
        let x = load(&cases()[0], 3);
        let untouched = vec![(-1, [MARK; 3], MARK); 3];
        for pole_mode in [1, 2, 7] {
            assert_eq!(batch(context, &x, pole_mode), (ERROR, untouched.clone()));
        }
        for direction in [-1, 3] {
            assert_eq!(batch_in_direction(context, &x, 0, direction), (ERROR, untouched.clone()));
        }
        let mut short = load(&cases()[0], 3);
        short.s.pop();
        assert_eq!(batch(context, &short, 0), (ERROR, untouched.clone()));
        let mut short = load(&cases()[0], 3);
        short.coeff.pop();
        assert_eq!(batch(context, &short, 0), (ERROR, untouched));
        let empty = load(&cases()[0], 0);
        assert_eq!(batch(context, &empty, 0).0, ERROR);
    });
}
