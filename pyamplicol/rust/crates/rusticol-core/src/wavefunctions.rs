// SPDX-License-Identifier: 0BSD

use super::*;

pub(super) fn c64(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

pub(super) fn negate(momentum: [f64; 4]) -> [f64; 4] {
    [-momentum[0], -momentum[1], -momentum[2], -momentum[3]]
}

pub(super) fn fortran_sign(value: f64, sign_source: f64) -> f64 {
    value.abs().copysign(sign_source)
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn complex_zero<T>() -> Complex<T>
where
    T: Real + Clone,
{
    Complex::new(T::new_zero(), T::new_zero())
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn c_generic<T>(re: T, im: T) -> Complex<T> {
    Complex::new(re, im)
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn negate_generic<T>(momentum: &[T; 4]) -> [T; 4]
where
    T: Real + Clone,
{
    [
        -momentum[0].clone(),
        -momentum[1].clone(),
        -momentum[2].clone(),
        -momentum[3].clone(),
    ]
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn is_zero<T: RealLike>(value: &T) -> bool {
    value.is_zero()
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn t_min<T>(left: &T, right: &T) -> T
where
    T: RealLike + PartialOrd + Clone,
{
    if left <= right {
        left.clone()
    } else {
        right.clone()
    }
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn t_max<T>(left: &T, right: &T) -> T
where
    T: RealLike + PartialOrd + Clone,
{
    if left >= right {
        left.clone()
    } else {
        right.clone()
    }
}

/// `|p| + pz` of a three-momentum with `|p|² = pt2 + pz²` (`pp` = `|p|`,
/// rounded), without the cancellation near the -z axis: for `pz < 0` the
/// identity `|p| + pz = pt2 / (|p| - pz)` (the exact runtime's
/// `_light_cone_sum`).
#[cfg(feature = "symbolica-runtime")]
pub(super) fn light_cone_sum_generic<T>(pp: &T, signed_pz: &T, pt2: T) -> T
where
    T: Real + RealLike + PartialOrd + Clone + From<f64>,
{
    if *signed_pz >= T::new_zero() {
        pp.clone() + signed_pz.clone()
    } else if on_the_axis_generic(&pt2, pp) {
        T::new_zero()
    } else {
        pt2 / (pp.clone() - signed_pz.clone())
    }
}

/// Whether a leg is on the axis: `pT <= LIGHT_CONE_AXIS_TILT * scale` (as
/// `pT² <= 2^-1000 scale²`), the same decision as the binary64 sources and
/// the exact runtime's `_on_the_axis`, so that every carrier takes the
/// on-axis branch at the same momenta.
#[cfg(feature = "symbolica-runtime")]
pub(super) fn on_the_axis_generic<T>(pt2: &T, scale: &T) -> bool
where
    T: Real + RealLike + PartialOrd + Clone + From<f64>,
{
    let tilt2 = T::from(LIGHT_CONE_AXIS_TILT * LIGHT_CONE_AXIS_TILT);
    *pt2 <= scale.clone() * scale.clone() * tilt2
}

/// `E + pz` of a massless momentum without the cancellation near the -z
/// axis (`E` and `pz` of opposite signs): there the on-shell identity
/// `E + pz = pT² / (E - pz)`. The direct sum depends on the point's residual
/// `p²` (zero only to the carrier's precision, also after the kinematics
/// improvement) amplified by `E² / pT²` (the exact runtime's
/// `_massless_light_cone`).
#[cfg(feature = "symbolica-runtime")]
pub(super) fn massless_light_cone_generic<T>(energy: &T, px: &T, py: &T, pz: &T) -> T
where
    T: Real + RealLike + PartialOrd + Clone + From<f64>,
{
    if energy.clone() * pz.clone() >= T::new_zero() {
        return energy.clone() + pz.clone();
    }
    let pt2 = px.clone() * px.clone() + py.clone() * py.clone();
    if on_the_axis_generic(&pt2, &energy.norm()) {
        T::new_zero()
    } else {
        pt2 / (energy.clone() - pz.clone())
    }
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn fortran_sign_generic<T>(value: &T, sign_source: &T) -> T
where
    T: Real + RealLike + Clone,
{
    let magnitude = value.norm();
    if sign_source.to_f64().is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// A leg whose transverse momentum is at most this fraction (2^-500) of its
/// scale (`|p|` of a massive, `|E|` of a massless leg) is on the axis: the
/// fermion sources take their on-axis branch, the same decision in every
/// carrier (binary64, double-double, MPFR and the exact runtime's
/// `_on_the_axis`). Above it `pT` and `pT²` stay in the normal binary64
/// range for any physical scale, so no reciprocal overflows (a tilt of
/// 1e-156 made the binary64 Weyl root's reciprocal infinite); below it the
/// previous release's sources found the cancelling sum exactly zero.
pub(super) const LIGHT_CONE_AXIS_TILT: f64 =
    3.054_936_363_499_604_682_051_979_393_213_617_699_789_402_740_572_326_663_893e-151;

/// Where the binary64 fermion sources leave the direct light-cone sum
/// (`|p| + pz` of a massive, `E + pz` of a massless leg, main's code): when
/// it has fallen below this fraction of the leg's scale (`|p|`, `|E|`),
/// i.e. within arccos(7/8) = 28.96 degrees of the axis direction along which
/// it cancels (the physical momentum along -z, incoming legs included).
/// Above it the direct sum loses at most 3 bits and the sources are main's,
/// bit for bit; below it they take [`massive_chi_near_axis`] or
/// [`massless_chi_near_axis`]. The switch is one compare, rarely taken
/// (about 6 % of the directions), and the forms without cancellation are
/// out of line: inlined, their square roots and divisions were evaluated
/// speculatively on every call (Zen 4's single divider) and cost up to 20 %
/// of a small process's compiled-lane evaluation.
const LIGHT_CONE_CANCELLATION: f64 = 0.125;

/// The helicity spinor chi of a massive Dirac state near the -z axis of its
/// signed three-momentum (`pp` = `|p|`, `pp + signed_pz < pp / 8`), without
/// the cancellation of `|p| + pz`: from `pT = hypot(px, py)`, the bounded
/// direction `(px, py) / pT` and `q = |p| - pz` (`|p| + pz = pT² / q`,
/// [`light_cone_sum_generic`] in binary64), so that nothing overflows; on
/// the axis (`pT <= LIGHT_CONE_AXIS_TILT * |p|`) the on-axis spinor
/// chi = (0, -nh). `imag_sign` is the sign of chi2's imaginary part (-1 for
/// a particle, +1 for an antiparticle).
#[cold]
#[inline(never)]
pub(super) fn massive_chi_near_axis(
    pp: f64,
    nh: i32,
    signed_px: f64,
    signed_py: f64,
    signed_pz: f64,
    imag_sign: f64,
) -> [Complex<f64>; 2] {
    let pt = signed_px.hypot(signed_py);
    if pt <= LIGHT_CONE_AXIS_TILT * pp {
        return [c64(0.0, 0.0), c64(-(nh as f64), 0.0)];
    }
    let q = pp - signed_pz;
    let chi1 = c64(pt / (2.0 * pp * q).sqrt(), 0.0);
    let scale = (q / (2.0 * pp)).sqrt();
    let chi2 = c64(
        (nh as f64) * (signed_px / pt) * scale,
        imag_sign * (signed_py / pt) * scale,
    );
    [chi1, chi2]
}

/// The two Weyl components (chi1, chi2) of a massless state whose light-cone
/// sum (`E + pz`, or `-(E + pz)` for a crossed leg) has cancelled below
/// `|E| / 8`: from the on-shell identity `|E + pz| = pT² / q` with
/// `q = |E - pz|` ([`massless_light_cone_generic`] in binary64), as
/// `chi1 = root_sign * pT / sqrt(q)` and `chi2 = (a, b) / chi1` with the
/// reciprocal `sqrt(q) / pT` (a and b are at most pT: nothing overflows).
/// The direct sum depends on the point's residual `p²` amplified by
/// `E² / pT²`. On the axis (`pT <= LIGHT_CONE_AXIS_TILT * |E|`) the
/// on-axis value (0, -helicity sqrt(2|E|)).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn massless_chi_near_axis(
    energy: f64,
    px: f64,
    py: f64,
    pz: f64,
    root_sign: f64,
    a: f64,
    b: f64,
    helicity: i32,
) -> (Complex<f64>, Complex<f64>) {
    let pt = px.hypot(py);
    if pt <= LIGHT_CONE_AXIS_TILT * energy.abs() {
        return (
            c64(0.0, 0.0),
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
        );
    }
    let root_q = (energy - pz).abs().sqrt();
    let reciprocal = root_sign * (root_q / pt);
    (
        c64(root_sign * (pt / root_q), 0.0),
        c64(a * reciprocal, b * reciprocal),
    )
}

pub(super) fn ext_quark_dirac(momentum: [f64; 4], helicity: i32) -> [Complex<f64>; 4] {
    let [energy, px, py, pz] = momentum;
    if energy > 0.0 {
        let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz < 0.0 {
            (
                c64(0.0, 0.0),
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0),
            )
        } else if energy + pz >= LIGHT_CONE_CANCELLATION * energy.abs() {
            let sqp0p3 = (energy + pz).max(0.0).sqrt();
            let chi1 = c64(sqp0p3, 0.0);
            let chi2 = if sqp0p3 == 0.0 {
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0)
            } else {
                c64(helicity as f64 * px / sqp0p3, -py / sqp0p3)
            };
            (chi1, chi2)
        } else {
            massless_chi_near_axis(energy, px, py, pz, 1.0, helicity as f64 * px, -py, helicity)
        };
        if helicity == 1 {
            return [chi1, chi2, c64(0.0, 0.0), c64(0.0, 0.0)];
        }
        return [c64(0.0, 0.0), c64(0.0, 0.0), chi2, chi1];
    }
    let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz > 0.0 {
        (
            c64(0.0, 0.0),
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
        )
    } else if -(energy + pz) >= LIGHT_CONE_CANCELLATION * energy.abs() {
        let sqp0p3 = -(-(energy + pz)).max(0.0).sqrt();
        let chi1 = c64(sqp0p3, 0.0);
        let chi2 = if sqp0p3 == 0.0 {
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0)
        } else {
            c64(-(helicity as f64) * (-px) / sqp0p3, py / sqp0p3)
        };
        (chi1, chi2)
    } else {
        massless_chi_near_axis(
            energy,
            px,
            py,
            pz,
            -1.0,
            -(helicity as f64) * (-px),
            py,
            helicity,
        )
    };
    if -helicity == 1 {
        [chi1, chi2, c64(0.0, 0.0), c64(0.0, 0.0)]
    } else {
        [c64(0.0, 0.0), c64(0.0, 0.0), chi2, chi1]
    }
}

pub(super) fn ext_antiquark_dirac(momentum: [f64; 4], helicity: i32) -> [Complex<f64>; 4] {
    let [energy, px, py, pz] = momentum;
    if energy > 0.0 {
        let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz < 0.0 {
            (
                c64(0.0, 0.0),
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0),
            )
        } else if energy + pz >= LIGHT_CONE_CANCELLATION * energy.abs() {
            let sqp0p3 = -(energy + pz).max(0.0).sqrt();
            let chi1 = c64(sqp0p3, 0.0);
            let chi2 = if sqp0p3 == 0.0 {
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0)
            } else {
                c64(-(helicity as f64) * px / sqp0p3, py / sqp0p3)
            };
            (chi1, chi2)
        } else {
            massless_chi_near_axis(
                energy,
                px,
                py,
                pz,
                -1.0,
                -(helicity as f64) * px,
                py,
                helicity,
            )
        };
        if -helicity == 1 {
            return [c64(0.0, 0.0), c64(0.0, 0.0), chi1, chi2];
        }
        return [chi2, chi1, c64(0.0, 0.0), c64(0.0, 0.0)];
    }
    let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz > 0.0 {
        (
            c64(0.0, 0.0),
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
        )
    } else if -(energy + pz) >= LIGHT_CONE_CANCELLATION * energy.abs() {
        let sqp0p3 = (-(energy + pz)).max(0.0).sqrt();
        let chi1 = c64(sqp0p3, 0.0);
        let chi2 = if sqp0p3 == 0.0 {
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0)
        } else {
            c64(helicity as f64 * (-px) / sqp0p3, -py / sqp0p3)
        };
        (chi1, chi2)
    } else {
        massless_chi_near_axis(
            energy,
            px,
            py,
            pz,
            1.0,
            helicity as f64 * (-px),
            -py,
            helicity,
        )
    };
    if helicity == 1 {
        [c64(0.0, 0.0), c64(0.0, 0.0), chi1, chi2]
    } else {
        [chi2, chi1, c64(0.0, 0.0), c64(0.0, 0.0)]
    }
}

pub(super) fn ext_quark_dirac_massive(
    momentum: [f64; 4],
    helicity: i32,
    mass: f64,
) -> [Complex<f64>; 4] {
    if mass.abs() < 1.0e-8 {
        return ext_quark_dirac(momentum, helicity);
    }
    let [energy, px, py, pz] = momentum;
    let nsf = if energy > 0.0 { 1 } else { -1 };
    let nh = nsf * helicity;
    let pp = (px * px + py * py + pz * pz).sqrt().abs();
    let omega1 = (energy.abs() + pp).sqrt();
    let omega2 = mass / omega1;
    let omega = [omega1, omega2];
    let sf1 = (1 + nsf + (1 - nsf) * nh) as f64 * 0.5;
    let sf2 = (1 + nsf - (1 - nsf) * nh) as f64 * 0.5;
    let ip = ((3 + nh) / 2 - 1) as usize;
    let im = ((3 - nh) / 2 - 1) as usize;
    let sfomeg = [sf1 * omega[ip], sf2 * omega[im]];
    let (signed_px, signed_py, signed_pz) = if energy > 0.0 {
        (px, py, pz)
    } else {
        (-px, -py, -pz)
    };
    let pp3 = (pp + signed_pz).max(0.0);
    let [chi1, chi2] = if pp != 0.0 && pp3 < LIGHT_CONE_CANCELLATION * pp {
        massive_chi_near_axis(pp, nh, signed_px, signed_py, signed_pz, -1.0)
    } else {
        let chi1 = if pp == 0.0 {
            c64(1.0, 0.0)
        } else {
            c64((pp3 * 0.5 / pp).sqrt(), 0.0)
        };
        // At rest (pp = 0) the helicity axis is +z, the limit of the general
        // branch along +z (HELAS ixxxxx/oxxxxx's rest spinor): chi = (1, 0).
        let chi2 = if pp == 0.0 {
            c64(0.0, 0.0)
        } else if pp3 == 0.0 {
            c64(-(nh as f64), 0.0)
        } else {
            let denom = (2.0 * pp * pp3).sqrt();
            c64((nh as f64) * signed_px / denom, -signed_py / denom)
        };
        [chi1, chi2]
    };
    let chi = [chi1, chi2];
    [
        chi[im] * sfomeg[1],
        chi[ip] * sfomeg[1],
        chi[im] * sfomeg[0],
        chi[ip] * sfomeg[0],
    ]
}

pub(super) fn ext_antiquark_dirac_massive(
    momentum: [f64; 4],
    helicity: i32,
    mass: f64,
) -> [Complex<f64>; 4] {
    if mass.abs() < 1.0e-8 {
        return ext_antiquark_dirac(momentum, helicity);
    }
    let [energy, px, py, pz] = momentum;
    let nsf = if energy > 0.0 { -1 } else { 1 };
    let nh = nsf * helicity;
    let pp = (px * px + py * py + pz * pz).sqrt().abs();
    let omega1 = (energy.abs() + pp).sqrt();
    let omega2 = mass / omega1;
    let omega = [omega1, omega2];
    let sf1 = (1 + nsf + (1 - nsf) * nh) as f64 * 0.5;
    let sf2 = (1 + nsf - (1 - nsf) * nh) as f64 * 0.5;
    let ip = ((3 + nh) / 2 - 1) as usize;
    let im = ((3 - nh) / 2 - 1) as usize;
    let sfomeg = [sf1 * omega[ip], sf2 * omega[im]];
    let (signed_px, signed_py, signed_pz) = if energy > 0.0 {
        (px, py, pz)
    } else {
        (-px, -py, -pz)
    };
    let pp3 = (pp + signed_pz).max(0.0);
    let [chi1, chi2] = if pp != 0.0 && pp3 < LIGHT_CONE_CANCELLATION * pp {
        massive_chi_near_axis(pp, nh, signed_px, signed_py, signed_pz, 1.0)
    } else {
        let chi1 = if pp == 0.0 {
            c64(1.0, 0.0)
        } else {
            c64((pp3 * 0.5 / pp).sqrt(), 0.0)
        };
        // At rest (pp = 0) the helicity axis is +z, the limit of the general
        // branch along +z (HELAS ixxxxx/oxxxxx's rest spinor): chi = (1, 0).
        let chi2 = if pp == 0.0 {
            c64(0.0, 0.0)
        } else if pp3 == 0.0 {
            c64(-(nh as f64), 0.0)
        } else {
            let denom = (2.0 * pp * pp3).sqrt();
            c64((nh as f64) * signed_px / denom, signed_py / denom)
        };
        [chi1, chi2]
    };
    let chi = [chi1, chi2];
    [
        chi[im] * sfomeg[0],
        chi[ip] * sfomeg[0],
        chi[im] * sfomeg[1],
        chi[ip] * sfomeg[1],
    ]
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_quark_dirac_generic<T>(momentum: &[T; 4], helicity: i32) -> [Complex<T>; 4]
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    let energy = momentum[0].clone();
    let px = momentum[1].clone();
    let py = momentum[2].clone();
    let pz = momentum[3].clone();
    if energy > T::new_zero() {
        let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz < T::new_zero() {
            T::new_zero()
        } else {
            t_max(
                &massless_light_cone_generic(&energy, &px, &py, &pz),
                &T::new_zero(),
            )
            .sqrt()
        };
        let chi1 = c_generic(sqp0p3.clone(), T::new_zero());
        let chi2 = if is_zero(&sqp0p3) {
            c_generic(
                -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.clone()).sqrt(),
                T::new_zero(),
            )
        } else {
            c_generic(
                energy.from_i64(helicity as i64) * px.clone() / sqp0p3.clone(),
                -py.clone() / sqp0p3.clone(),
            )
        };
        if helicity == 1 {
            return [chi1, chi2, complex_zero(), complex_zero()];
        }
        return [complex_zero(), complex_zero(), chi2, chi1];
    }
    let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz > T::new_zero() {
        T::new_zero()
    } else {
        -t_max(
            &(-massless_light_cone_generic(&energy, &px, &py, &pz)),
            &T::new_zero(),
        )
        .sqrt()
    };
    let chi1 = c_generic(sqp0p3.clone(), T::new_zero());
    let chi2 = if is_zero(&sqp0p3) {
        c_generic(
            -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.norm()).sqrt(),
            T::new_zero(),
        )
    } else {
        c_generic(
            -energy.from_i64(helicity as i64) * (-px.clone()) / sqp0p3.clone(),
            py.clone() / sqp0p3.clone(),
        )
    };
    if -helicity == 1 {
        [chi1, chi2, complex_zero(), complex_zero()]
    } else {
        [complex_zero(), complex_zero(), chi2, chi1]
    }
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_antiquark_dirac_generic<T>(momentum: &[T; 4], helicity: i32) -> [Complex<T>; 4]
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    let energy = momentum[0].clone();
    let px = momentum[1].clone();
    let py = momentum[2].clone();
    let pz = momentum[3].clone();
    if energy > T::new_zero() {
        let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz < T::new_zero() {
            T::new_zero()
        } else {
            -t_max(
                &massless_light_cone_generic(&energy, &px, &py, &pz),
                &T::new_zero(),
            )
            .sqrt()
        };
        let chi1 = c_generic(sqp0p3.clone(), T::new_zero());
        let chi2 = if is_zero(&sqp0p3) {
            c_generic(
                -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.clone()).sqrt(),
                T::new_zero(),
            )
        } else {
            c_generic(
                -energy.from_i64(helicity as i64) * px.clone() / sqp0p3.clone(),
                py.clone() / sqp0p3.clone(),
            )
        };
        if -helicity == 1 {
            return [complex_zero(), complex_zero(), chi1, chi2];
        }
        return [chi2, chi1, complex_zero(), complex_zero()];
    }
    let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz > T::new_zero() {
        T::new_zero()
    } else {
        t_max(
            &(-massless_light_cone_generic(&energy, &px, &py, &pz)),
            &T::new_zero(),
        )
        .sqrt()
    };
    let chi1 = c_generic(sqp0p3.clone(), T::new_zero());
    let chi2 = if is_zero(&sqp0p3) {
        c_generic(
            -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.norm()).sqrt(),
            T::new_zero(),
        )
    } else {
        c_generic(
            energy.from_i64(helicity as i64) * (-px.clone()) / sqp0p3.clone(),
            -py.clone() / sqp0p3.clone(),
        )
    };
    if helicity == 1 {
        [complex_zero(), complex_zero(), chi1, chi2]
    } else {
        [chi2, chi1, complex_zero(), complex_zero()]
    }
}

/// Massive Dirac spinor u (or v for an antiparticle) in any carrier: the
/// binary64 `ext_quark_dirac_massive` / `ext_antiquark_dirac_massive` (HELAS
/// ixxxxx/oxxxxx conventions) with the mass in the carrier, as the exact
/// runtime's `_massive_dirac`.
#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_dirac_massive_generic<T>(
    momentum: &[T; 4],
    helicity: i32,
    mass: T,
    antiparticle: bool,
) -> RusticolResult<[Complex<T>; 4]>
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    let zero = T::new_zero();
    let energy = momentum[0].clone();
    let positive = energy > zero;
    let nsf: i64 = match (antiparticle, positive) {
        (false, true) | (true, false) => 1,
        (false, false) | (true, true) => -1,
    };
    let nh = nsf * i64::from(helicity);
    let integer = |value: i64| energy.from_i64(value);
    let [px, py, pz] = [1, 2, 3].map(|mu| momentum[mu].clone());
    // Along the z axis |p| is |pz| exactly. DoubleFloat's square root is not
    // correctly rounded, so sqrt(pz²) can miss |pz| by an ulp: for p along
    // -z, |p| + pz below was then a rounding residue instead of zero, which
    // took the general branch and made the spinor vanish (binary64 and MPFR
    // keep sqrt(pz²) = |pz|; their values are unchanged).
    let pp = if is_zero(&px) && is_zero(&py) {
        pz.norm()
    } else {
        (px.clone() * px.clone() + py.clone() * py.clone() + pz.clone() * pz.clone())
            .sqrt()
            .norm()
    };
    let omega1 = (energy.norm() + pp.clone()).sqrt();
    if is_zero(&omega1) {
        return Err(RusticolError::invalid_argument(
            "massive fermion source has zero normalization",
        ));
    }
    let omega = [omega1.clone(), mass / omega1];
    // (1 + nsf ± (1 - nsf) nh) is even: the factors are exactly ±1 or 0.
    let sf1 = integer((1 + nsf + (1 - nsf) * nh) / 2);
    let sf2 = integer((1 + nsf - (1 - nsf) * nh) / 2);
    let ip = ((3 + nh) / 2 - 1) as usize;
    let im = ((3 - nh) / 2 - 1) as usize;
    let sfomeg = [sf1 * omega[ip].clone(), sf2 * omega[im].clone()];
    let (signed_px, signed_py, signed_pz) = if positive {
        (px, py, pz)
    } else {
        (-px, -py, -pz)
    };
    // Near the -z axis |p| + pz cancels against the rounded |p|: a beam
    // whose transverse momentum is a rounding residue (the kinematics
    // improvement's projection of a massive initial state) got a wrong
    // spinor; pT² / (|p| - pz) is the same value without the cancellation.
    let pt2 = signed_px.clone() * signed_px.clone() + signed_py.clone() * signed_py.clone();
    let pp3 = t_max(&light_cone_sum_generic(&pp, &signed_pz, pt2), &zero);
    let two = integer(2);
    let chi1 = if is_zero(&pp) {
        c_generic(energy.one(), zero.clone())
    } else {
        c_generic(
            (pp3.clone() / (two.clone() * pp.clone())).sqrt(),
            zero.clone(),
        )
    };
    // At rest the helicity axis is +z (as the binary64 branch): chi = (1, 0).
    let chi2 = if is_zero(&pp) {
        c_generic(zero.clone(), zero.clone())
    } else if is_zero(&pp3) {
        c_generic(-integer(nh), zero.clone())
    } else {
        let denominator = (two * pp * pp3).sqrt();
        let y = signed_py / denominator.clone();
        c_generic(
            integer(nh) * signed_px / denominator,
            if antiparticle { y } else { -y },
        )
    };
    let chi = [chi1, chi2];
    let scaled = |c: &Complex<T>, factor: &T| {
        c_generic(c.re.clone() * factor.clone(), c.im.clone() * factor.clone())
    };
    let (upper, lower) = if antiparticle {
        (&sfomeg[0], &sfomeg[1])
    } else {
        (&sfomeg[1], &sfomeg[0])
    };
    Ok([
        scaled(&chi[im], upper),
        scaled(&chi[ip], upper),
        scaled(&chi[im], lower),
        scaled(&chi[ip], lower),
    ])
}

pub(super) fn ext_massive_vector(
    momentum: [f64; 4],
    helicity: i32,
    mass: f64,
) -> [Complex<f64>; 4] {
    let [energy, px, py, pz] = momentum;
    if energy < 0.0 {
        return ext_massive_vector(negate(momentum), -helicity, mass);
    }
    let sqh = 0.5f64.sqrt();
    let hel = helicity as f64;
    let nsvahl = helicity.abs() as f64;
    let pt2 = px * px + py * py;
    let pp = energy.min((pt2 + pz * pz).sqrt());
    let pt = pp.min(pt2.sqrt());
    let hel0 = 1.0 - hel.abs();
    if pp == 0.0 {
        return [
            c64(0.0, 0.0),
            c64(-hel * sqh, 0.0),
            c64(0.0, nsvahl * sqh),
            c64(hel0, 0.0),
        ];
    }
    let emp = energy / (mass * pp);
    let wf0 = c64(hel0 * pp / mass, 0.0);
    let wf3 = c64(hel0 * pz * emp + hel * pt / pp * sqh, 0.0);
    let (wf1, wf2) = if pt != 0.0 {
        let pzpt = pz / (pp * pt) * sqh * hel;
        (
            c64(hel0 * px * emp - px * pzpt, -nsvahl * py / pt * sqh),
            c64(hel0 * py * emp - py * pzpt, nsvahl * px / pt * sqh),
        )
    } else {
        (
            c64(-hel * sqh, 0.0),
            c64(0.0, nsvahl * fortran_sign(sqh, pz)),
        )
    };
    [wf0, wf1, wf2, wf3]
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_massive_vector_generic<T>(
    momentum: &[T; 4],
    helicity: i32,
    mass: T,
) -> [Complex<T>; 4]
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    let energy = momentum[0].clone();
    if energy < T::new_zero() {
        return ext_massive_vector_generic(&negate_generic(momentum), -helicity, mass);
    }
    let px = momentum[1].clone();
    let py = momentum[2].clone();
    let pz = momentum[3].clone();
    let sqh = (energy.one() / energy.from_i64(2)).sqrt();
    let hel = energy.from_i64(helicity as i64);
    let nsvahl = energy.from_i64(helicity.abs() as i64);
    let pt2 = px.clone() * px.clone() + py.clone() * py.clone();
    let pp = t_min(&energy, &(pt2.clone() + pz.clone() * pz.clone()).sqrt());
    let pt = t_min(&pp, &pt2.sqrt());
    let hel0 = if helicity == 0 {
        energy.one()
    } else {
        T::new_zero()
    };
    if is_zero(&pp) {
        return [
            complex_zero(),
            c_generic(-hel.clone() * sqh.clone(), T::new_zero()),
            c_generic(T::new_zero(), nsvahl.clone() * sqh.clone()),
            c_generic(hel0, T::new_zero()),
        ];
    }
    let emp = energy.clone() / (mass.clone() * pp.clone());
    let wf0 = c_generic(hel0.clone() * pp.clone() / mass, T::new_zero());
    let wf3 = c_generic(
        hel0.clone() * pz.clone() * emp.clone()
            + hel.clone() * pt.clone() / pp.clone() * sqh.clone(),
        T::new_zero(),
    );
    let (wf1, wf2) = if !is_zero(&pt) {
        let pzpt = pz.clone() / (pp.clone() * pt.clone()) * sqh.clone() * hel.clone();
        (
            c_generic(
                hel0.clone() * px.clone() * emp.clone() - px.clone() * pzpt.clone(),
                -nsvahl.clone() * py.clone() / pt.clone() * sqh.clone(),
            ),
            c_generic(
                hel0 * py.clone() * emp - py.clone() * pzpt,
                nsvahl * px.clone() / pt * sqh,
            ),
        )
    } else {
        (
            c_generic(-hel * sqh.clone(), T::new_zero()),
            c_generic(T::new_zero(), nsvahl * fortran_sign_generic(&sqh, &pz)),
        )
    };
    [wf0, wf1, wf2, wf3]
}

pub(super) fn spin2_outer(
    left: &[Complex<f64>; 4],
    right: &[Complex<f64>; 4],
) -> [Complex<f64>; 16] {
    std::array::from_fn(|index| left[index / 4] * right[index % 4])
}

pub(super) fn ext_spin2(
    momentum: [f64; 4],
    helicity: i32,
    mass: f64,
) -> RusticolResult<[Complex<f64>; 16]> {
    if mass == 0.0 {
        if ![-2, 2].contains(&helicity) {
            return Err(RusticolError::invalid_argument(
                "massless spin-2 sources only support helicities -2 and 2",
            ));
        }
        let vector = ext_gluon(momentum, helicity / 2);
        return Ok(spin2_outer(&vector, &vector));
    }
    if ![-2, -1, 0, 1, 2].contains(&helicity) {
        return Err(RusticolError::invalid_argument(format!(
            "unsupported massive spin-2 helicity {helicity}"
        )));
    }
    let plus = ext_massive_vector(momentum, 1, mass);
    let minus = ext_massive_vector(momentum, -1, mass);
    let longitudinal = ext_massive_vector(momentum, 0, mass);
    let plus_plus = spin2_outer(&plus, &plus);
    let minus_minus = spin2_outer(&minus, &minus);
    if helicity == 2 {
        return Ok(plus_plus);
    }
    if helicity == -2 {
        return Ok(minus_minus);
    }
    let inverse_sqrt_two = 1.0 / 2.0f64.sqrt();
    if helicity == 1 {
        let first = spin2_outer(&plus, &longitudinal);
        let second = spin2_outer(&longitudinal, &plus);
        return Ok(std::array::from_fn(|index| {
            (first[index] + second[index]) * inverse_sqrt_two
        }));
    }
    if helicity == -1 {
        let first = spin2_outer(&minus, &longitudinal);
        let second = spin2_outer(&longitudinal, &minus);
        return Ok(std::array::from_fn(|index| {
            (first[index] + second[index]) * inverse_sqrt_two
        }));
    }
    let plus_minus = spin2_outer(&plus, &minus);
    let minus_plus = spin2_outer(&minus, &plus);
    let zero_zero = spin2_outer(&longitudinal, &longitudinal);
    let inverse_sqrt_six = 1.0 / 6.0f64.sqrt();
    Ok(std::array::from_fn(|index| {
        (plus_minus[index] + minus_plus[index] + c64(2.0, 0.0) * zero_zero[index])
            * inverse_sqrt_six
    }))
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn spin2_outer_generic<T>(
    left: &[Complex<T>; 4],
    right: &[Complex<T>; 4],
) -> [Complex<T>; 16]
where
    T: Real + RealLike + From<f64> + Clone,
{
    std::array::from_fn(|index| left[index / 4].clone() * right[index % 4].clone())
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_spin2_generic<T>(
    momentum: &[T; 4],
    helicity: i32,
    mass: T,
) -> RusticolResult<[Complex<T>; 16]>
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    if is_zero(&mass) {
        if ![-2, 2].contains(&helicity) {
            return Err(RusticolError::invalid_argument(
                "massless spin-2 sources only support helicities -2 and 2",
            ));
        }
        let vector = ext_gluon_generic(momentum, helicity / 2);
        return Ok(spin2_outer_generic(&vector, &vector));
    }
    if ![-2, -1, 0, 1, 2].contains(&helicity) {
        return Err(RusticolError::invalid_argument(format!(
            "unsupported massive spin-2 helicity {helicity}"
        )));
    }
    let plus = ext_massive_vector_generic(momentum, 1, mass.clone());
    let minus = ext_massive_vector_generic(momentum, -1, mass.clone());
    let longitudinal = ext_massive_vector_generic(momentum, 0, mass.clone());
    if helicity == 2 {
        return Ok(spin2_outer_generic(&plus, &plus));
    }
    if helicity == -2 {
        return Ok(spin2_outer_generic(&minus, &minus));
    }
    let inverse_sqrt_two = mass.one() / mass.from_i64(2).sqrt();
    let weight_two = c_generic(inverse_sqrt_two, T::new_zero());
    if helicity == 1 {
        let first = spin2_outer_generic(&plus, &longitudinal);
        let second = spin2_outer_generic(&longitudinal, &plus);
        return Ok(std::array::from_fn(|index| {
            (first[index].clone() + second[index].clone()) * weight_two.clone()
        }));
    }
    if helicity == -1 {
        let first = spin2_outer_generic(&minus, &longitudinal);
        let second = spin2_outer_generic(&longitudinal, &minus);
        return Ok(std::array::from_fn(|index| {
            (first[index].clone() + second[index].clone()) * weight_two.clone()
        }));
    }
    let plus_minus = spin2_outer_generic(&plus, &minus);
    let minus_plus = spin2_outer_generic(&minus, &plus);
    let zero_zero = spin2_outer_generic(&longitudinal, &longitudinal);
    let two = c_generic(mass.from_i64(2), T::new_zero());
    let inverse_sqrt_six = c_generic(mass.one() / mass.from_i64(6).sqrt(), T::new_zero());
    Ok(std::array::from_fn(|index| {
        (plus_minus[index].clone()
            + minus_plus[index].clone()
            + two.clone() * zero_zero[index].clone())
            * inverse_sqrt_six.clone()
    }))
}

pub(super) fn ext_gluon(momentum: [f64; 4], helicity: i32) -> [Complex<f64>; 4] {
    let [energy, px, py, pz] = momentum;
    let sqh = 0.5f64.sqrt();
    if energy > 0.0 {
        let hel = helicity as f64;
        let pp = energy;
        let pt = (px * px + py * py).sqrt();
        let wf3 = c64(hel * pt / pp * sqh, 0.0);
        let (wf1, wf2) = if pt != 0.0 {
            let pzpt = pz / (pp * pt) * sqh * hel;
            (
                c64(-px * pzpt, -py / pt * sqh),
                c64(-py * pzpt, px / pt * sqh),
            )
        } else {
            (c64(-hel * sqh, 0.0), c64(0.0, fortran_sign(sqh, pz)))
        };
        return [c64(0.0, 0.0), wf1, wf2, wf3];
    }
    let hel = -helicity as f64;
    let pp = -energy;
    let pt = (px * px + py * py).sqrt();
    let wf3 = c64(hel * pt / pp * sqh, 0.0);
    let (wf1, wf2) = if pt != 0.0 {
        let pzpt = -pz / (pp * pt) * sqh * hel;
        (
            c64(px * pzpt, py / pt * sqh),
            c64(py * pzpt, -px / pt * sqh),
        )
    } else {
        (c64(-hel * sqh, 0.0), c64(0.0, -fortran_sign(sqh, pz)))
    };
    [c64(0.0, 0.0), wf1, wf2, wf3]
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_gluon_generic<T>(momentum: &[T; 4], helicity: i32) -> [Complex<T>; 4]
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    let energy = momentum[0].clone();
    let px = momentum[1].clone();
    let py = momentum[2].clone();
    let pz = momentum[3].clone();
    let sqh = (energy.one() / energy.from_i64(2)).sqrt();
    if energy > T::new_zero() {
        let hel = energy.from_i64(helicity as i64);
        let pp = energy;
        let pt = (px.clone() * px.clone() + py.clone() * py.clone()).sqrt();
        let wf3 = c_generic(
            hel.clone() * pt.clone() / pp.clone() * sqh.clone(),
            T::new_zero(),
        );
        let (wf1, wf2) = if !is_zero(&pt) {
            let pzpt = pz.clone() / (pp.clone() * pt.clone()) * sqh.clone() * hel.clone();
            (
                c_generic(
                    -px.clone() * pzpt.clone(),
                    -py.clone() / pt.clone() * sqh.clone(),
                ),
                c_generic(-py.clone() * pzpt, px.clone() / pt * sqh),
            )
        } else {
            (
                c_generic(-hel * sqh.clone(), T::new_zero()),
                c_generic(T::new_zero(), fortran_sign_generic(&sqh, &pz)),
            )
        };
        return [complex_zero(), wf1, wf2, wf3];
    }
    let hel = energy.from_i64(-(helicity as i64));
    let pp = -energy;
    let pt = (px.clone() * px.clone() + py.clone() * py.clone()).sqrt();
    let wf3 = c_generic(
        hel.clone() * pt.clone() / pp.clone() * sqh.clone(),
        T::new_zero(),
    );
    let (wf1, wf2) = if !is_zero(&pt) {
        let pzpt = -pz.clone() / (pp.clone() * pt.clone()) * sqh.clone() * hel.clone();
        (
            c_generic(
                px.clone() * pzpt.clone(),
                py.clone() / pt.clone() * sqh.clone(),
            ),
            c_generic(py.clone() * pzpt, -px.clone() / pt * sqh),
        )
    } else {
        (
            c_generic(-hel * sqh.clone(), T::new_zero()),
            c_generic(T::new_zero(), -fortran_sign_generic(&sqh, &pz)),
        )
    };
    [complex_zero(), wf1, wf2, wf3]
}

pub(super) fn ext_quark_weyl_array(
    momentum: [f64; 4],
    _helicity: i32,
    chirality: i32,
) -> [Complex<f64>; 2] {
    // A massless Weyl state's helicity is chirality * sgn(E); the passed helicity is informational.
    debug_assert!(chirality == 1 || chirality == -1);
    let [energy, px, py, pz] = momentum;
    let helicity = if energy > 0.0 { chirality } else { -chirality };
    let (chi1, chi2) = if energy > 0.0 {
        if px == 0.0 && py == 0.0 && pz < 0.0 {
            (
                c64(0.0, 0.0),
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0),
            )
        } else if energy + pz >= LIGHT_CONE_CANCELLATION * energy.abs() {
            let sqp0p3 = (energy + pz).max(0.0).sqrt();
            let chi2 = if sqp0p3 == 0.0 {
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0)
            } else {
                c64(helicity as f64 * px / sqp0p3, -py / sqp0p3)
            };
            (c64(sqp0p3, 0.0), chi2)
        } else {
            massless_chi_near_axis(energy, px, py, pz, 1.0, helicity as f64 * px, -py, helicity)
        }
    } else if px == 0.0 && py == 0.0 && pz > 0.0 {
        (
            c64(0.0, 0.0),
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
        )
    } else if -(energy + pz) >= LIGHT_CONE_CANCELLATION * energy.abs() {
        let sqp0p3 = -(-(energy + pz)).max(0.0).sqrt();
        let chi2 = if sqp0p3 == 0.0 {
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0)
        } else {
            c64(-(helicity as f64) * (-px) / sqp0p3, py / sqp0p3)
        };
        (c64(sqp0p3, 0.0), chi2)
    } else {
        massless_chi_near_axis(
            energy,
            px,
            py,
            pz,
            -1.0,
            -(helicity as f64) * (-px),
            py,
            helicity,
        )
    };
    if chirality == 1 {
        [chi1, chi2]
    } else {
        [chi2, chi1]
    }
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_quark_weyl_generic<T>(
    momentum: &[T; 4],
    _helicity: i32,
    chirality: i32,
) -> Vec<Complex<T>>
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    // Helicity = chirality * sgn(E), as ext_quark_weyl_array.
    debug_assert!(chirality == 1 || chirality == -1);
    let energy = momentum[0].clone();
    let px = momentum[1].clone();
    let py = momentum[2].clone();
    let pz = momentum[3].clone();
    let positive = energy > T::new_zero();
    let helicity = if positive { chirality } else { -chirality };
    let (chi1, chi2) = if positive {
        let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz < T::new_zero() {
            T::new_zero()
        } else {
            t_max(
                &massless_light_cone_generic(&energy, &px, &py, &pz),
                &T::new_zero(),
            )
            .sqrt()
        };
        let chi2 = if is_zero(&sqp0p3) {
            c_generic(
                -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.clone()).sqrt(),
                T::new_zero(),
            )
        } else {
            c_generic(
                energy.from_i64(helicity as i64) * px.clone() / sqp0p3.clone(),
                -py.clone() / sqp0p3.clone(),
            )
        };
        (c_generic(sqp0p3, T::new_zero()), chi2)
    } else {
        let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz > T::new_zero() {
            T::new_zero()
        } else {
            -t_max(
                &(-massless_light_cone_generic(&energy, &px, &py, &pz)),
                &T::new_zero(),
            )
            .sqrt()
        };
        let chi2 = if is_zero(&sqp0p3) {
            c_generic(
                -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.norm()).sqrt(),
                T::new_zero(),
            )
        } else {
            c_generic(
                -energy.from_i64(helicity as i64) * (-px.clone()) / sqp0p3.clone(),
                py.clone() / sqp0p3.clone(),
            )
        };
        (c_generic(sqp0p3, T::new_zero()), chi2)
    };
    if chirality == 1 {
        vec![chi1, chi2]
    } else {
        vec![chi2, chi1]
    }
}

pub(super) fn ext_antiquark_weyl_array(
    momentum: [f64; 4],
    _helicity: i32,
    chirality: i32,
) -> [Complex<f64>; 2] {
    // Helicity = chirality * sgn(E), as ext_quark_weyl_array.
    debug_assert!(chirality == 1 || chirality == -1);
    let [energy, px, py, pz] = momentum;
    let helicity = if energy > 0.0 { chirality } else { -chirality };
    let (chi1, chi2) = if energy > 0.0 {
        if px == 0.0 && py == 0.0 && pz < 0.0 {
            (
                c64(0.0, 0.0),
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0),
            )
        } else if energy + pz >= LIGHT_CONE_CANCELLATION * energy.abs() {
            let sqp0p3 = -(energy + pz).max(0.0).sqrt();
            let chi2 = if sqp0p3 == 0.0 {
                c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0)
            } else {
                c64(-(helicity as f64) * px / sqp0p3, py / sqp0p3)
            };
            (c64(sqp0p3, 0.0), chi2)
        } else {
            massless_chi_near_axis(
                energy,
                px,
                py,
                pz,
                -1.0,
                -(helicity as f64) * px,
                py,
                helicity,
            )
        }
    } else if px == 0.0 && py == 0.0 && pz > 0.0 {
        (
            c64(0.0, 0.0),
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
        )
    } else if -(energy + pz) >= LIGHT_CONE_CANCELLATION * energy.abs() {
        let sqp0p3 = (-(energy + pz)).max(0.0).sqrt();
        let chi2 = if sqp0p3 == 0.0 {
            c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0)
        } else {
            c64(helicity as f64 * (-px) / sqp0p3, -py / sqp0p3)
        };
        (c64(sqp0p3, 0.0), chi2)
    } else {
        massless_chi_near_axis(
            energy,
            px,
            py,
            pz,
            1.0,
            helicity as f64 * (-px),
            -py,
            helicity,
        )
    };
    if chirality == 1 {
        [chi2, chi1]
    } else {
        [chi1, chi2]
    }
}

#[cfg(feature = "symbolica-runtime")]
pub(super) fn ext_antiquark_weyl_generic<T>(
    momentum: &[T; 4],
    _helicity: i32,
    chirality: i32,
) -> Vec<Complex<T>>
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    // Helicity = chirality * sgn(E), as ext_quark_weyl_array.
    debug_assert!(chirality == 1 || chirality == -1);
    let energy = momentum[0].clone();
    let px = momentum[1].clone();
    let py = momentum[2].clone();
    let pz = momentum[3].clone();
    let positive = energy > T::new_zero();
    let helicity = if positive { chirality } else { -chirality };
    let (chi1, chi2) = if positive {
        let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz < T::new_zero() {
            T::new_zero()
        } else {
            -t_max(
                &massless_light_cone_generic(&energy, &px, &py, &pz),
                &T::new_zero(),
            )
            .sqrt()
        };
        let chi2 = if is_zero(&sqp0p3) {
            c_generic(
                -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.clone()).sqrt(),
                T::new_zero(),
            )
        } else {
            c_generic(
                -energy.from_i64(helicity as i64) * px.clone() / sqp0p3.clone(),
                py.clone() / sqp0p3.clone(),
            )
        };
        (c_generic(sqp0p3, T::new_zero()), chi2)
    } else {
        let sqp0p3 = if is_zero(&px) && is_zero(&py) && pz > T::new_zero() {
            T::new_zero()
        } else {
            t_max(
                &(-massless_light_cone_generic(&energy, &px, &py, &pz)),
                &T::new_zero(),
            )
            .sqrt()
        };
        let chi2 = if is_zero(&sqp0p3) {
            c_generic(
                -energy.from_i64(helicity as i64) * (energy.from_i64(2) * energy.norm()).sqrt(),
                T::new_zero(),
            )
        } else {
            c_generic(
                energy.from_i64(helicity as i64) * (-px.clone()) / sqp0p3.clone(),
                -py.clone() / sqp0p3.clone(),
            )
        };
        (c_generic(sqp0p3, T::new_zero()), chi2)
    };
    if chirality == 1 {
        vec![chi2, chi1]
    } else {
        vec![chi1, chi2]
    }
}

#[cfg(test)]
mod tests {
    use super::{Complex, ext_massive_vector, negate};

    /// A tilt far below the binary64 range of pT² (1e-156 made the Weyl
    /// root's reciprocal infinite and a tree value NaN) and down to the
    /// smallest subnormal and exactly zero: every source is finite with norm
    /// 2|E|, takes the on-axis branch at or below LIGHT_CONE_AXIS_TILT and
    /// the general one above it, like the double-double sources at the same
    /// momenta, and is continuous across the switch up to its phase (the
    /// projector u u^dagger, phase-free, agrees on both sides).
    #[cfg(feature = "symbolica-runtime")]
    #[test]
    fn extreme_tilts_take_the_axis_branch_in_every_carrier() {
        use super::{
            LIGHT_CONE_AXIS_TILT, ext_antiquark_dirac, ext_antiquark_dirac_generic,
            ext_antiquark_dirac_massive, ext_dirac_massive_generic, ext_quark_dirac,
            ext_quark_dirac_generic, ext_quark_dirac_massive,
        };
        use symbolica::domains::float::{DoubleFloat, RealLike};

        assert_eq!(LIGHT_CONE_AXIS_TILT, 2f64.powi(-500));
        let narrow_waves = |p: [f64; 4], h: i32, m: f64| -> Vec<[Complex<f64>; 4]> {
            if m == 0.0 {
                vec![ext_quark_dirac(p, h), ext_antiquark_dirac(p, h)]
            } else {
                vec![
                    ext_quark_dirac_massive(p, h, m),
                    ext_antiquark_dirac_massive(p, h, m),
                ]
            }
        };
        let wide_waves = |p: [f64; 4], h: i32, m: f64| -> Vec<[Complex<f64>; 4]> {
            let w = p.map(DoubleFloat::from);
            let waves = if m == 0.0 {
                vec![
                    ext_quark_dirac_generic(&w, h),
                    ext_antiquark_dirac_generic(&w, h),
                ]
            } else {
                let dm = DoubleFloat::from(m);
                vec![
                    ext_dirac_massive_generic(&w, h, dm, false).unwrap(),
                    ext_dirac_massive_generic(&w, h, dm, true).unwrap(),
                ]
            };
            waves
                .into_iter()
                .map(|wave| wave.map(|z| Complex::new(z.re.to_f64(), z.im.to_f64())))
                .collect()
        };
        let projector = |u: &[Complex<f64>; 4]| {
            let mut out = [[Complex::new(0.0, 0.0); 4]; 4];
            for (i, row) in out.iter_mut().enumerate() {
                for (j, entry) in row.iter_mut().enumerate() {
                    *entry = Complex::new(
                        u[i].re * u[j].re + u[i].im * u[j].im,
                        u[i].im * u[j].re - u[i].re * u[j].im,
                    );
                }
            }
            out
        };
        let tau = LIGHT_CONE_AXIS_TILT;
        let tilts = [
            1.0e-140,
            tau * (1.0 + 1.0e-6),
            tau * (1.0 - 1.0e-6),
            1.0e-155,
            1.0e-156,
            1.0e-160,
            1.0e-300,
            0.0,
        ];
        for (mass, q) in [(0.0, 485.0), (4.7, 485.0), (173.0, 485.0), (173.0, 1.0e-3)] {
            for axis in [1.0, -1.0] {
                for sign in [1.0, -1.0] {
                    let point = |tilt: f64, smallest: bool| {
                        let (px, py) = if smallest {
                            (f64::from_bits(1), 0.0)
                        } else {
                            (q * tilt * 0.6, q * tilt * 0.8)
                        };
                        let energy = (q * q + mass * mass).sqrt();
                        [sign * energy, sign * px, sign * py, sign * axis * q]
                    };
                    let mut cases: Vec<(f64, [f64; 4])> =
                        tilts.iter().map(|&t| (t, point(t, false))).collect();
                    cases.push((0.0, point(0.0, true)));
                    for helicity in [-1, 1] {
                        for (tilt, p) in &cases {
                            let energy = p[0].abs();
                            let narrow = narrow_waves(*p, helicity, mass);
                            let wide = wide_waves(*p, helicity, mass);
                            for (u, v) in narrow.iter().zip(&wide) {
                                assert!(
                                    u.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
                                    "tilt {tilt:e} mass {mass} axis {axis} sign {sign}: {u:?}"
                                );
                                let norm: f64 = u.iter().map(|z| z.re * z.re + z.im * z.im).sum();
                                assert!(
                                    (norm / (2.0 * energy) - 1.0).abs() < 1.0e-14,
                                    "tilt {tilt:e} mass {mass} axis {axis} sign {sign}: norm {norm}"
                                );
                                let scale = (2.0 * energy).sqrt();
                                for (a, b) in u.iter().zip(v) {
                                    assert!(
                                        (a.re - b.re).hypot(a.im - b.im) <= 1.0e-15 * scale,
                                        "tilt {tilt:e} mass {mass} axis {axis} sign {sign}: \
                                         binary64 {u:?} double-double {v:?}"
                                    );
                                }
                            }
                        }
                        // Across the switch the projector is continuous.
                        let above =
                            narrow_waves(point(tau * (1.0 + 1.0e-6), false), helicity, mass);
                        let below =
                            narrow_waves(point(tau * (1.0 - 1.0e-6), false), helicity, mass);
                        let energy = (q * q + mass * mass).sqrt();
                        for (u, v) in above.iter().zip(&below) {
                            let (pu, pv) = (projector(u), projector(v));
                            for i in 0..4 {
                                for j in 0..4 {
                                    assert!(
                                        (pu[i][j].re - pv[i][j].re)
                                            .hypot(pu[i][j].im - pv[i][j].im)
                                            <= 1.0e-14 * 2.0 * energy,
                                        "mass {mass} axis {axis} sign {sign}: {u:?} / {v:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn assert_complex_close(left: Complex<f64>, right: Complex<f64>) {
        assert!((left.re - right.re).abs() < 1.0e-13);
        assert!((left.im - right.im).abs() < 1.0e-13);
    }

    /// A massive Dirac spinor at rest (a decaying fermion in its rest frame,
    /// e.g. t > b w+) is the +z limit of the moving one (HELAS's rest
    /// spinor): its norm is 2E = 2m. The rest branch had chi = (1, -nh), the
    /// +z and -z limits at once, and twice the norm (|M|^2 of t > b w+ at
    /// rest twice its boosted value).
    #[test]
    fn massive_dirac_spinor_at_rest_is_the_limit_along_plus_z() {
        use super::{ext_antiquark_dirac_massive, ext_quark_dirac_massive};

        let mass: f64 = 173.0;
        for energy_sign in [1.0, -1.0] {
            let rest = [energy_sign * mass, 0.0, 0.0, 0.0];
            let pz: f64 = 1.0e-9;
            let moving = [
                energy_sign * (mass * mass + pz * pz).sqrt(),
                0.0,
                0.0,
                energy_sign * pz,
            ];
            for helicity in [-1, 1] {
                for spinor in [ext_quark_dirac_massive, ext_antiquark_dirac_massive] {
                    let at_rest = spinor(rest, helicity, mass);
                    let norm: f64 = at_rest.iter().map(|z| z.re * z.re + z.im * z.im).sum();
                    assert!((norm - 2.0 * mass).abs() <= 1.0e-12 * mass, "{norm}");
                    for (left, right) in at_rest.into_iter().zip(spinor(moving, helicity, mass)) {
                        assert!((left.re - right.re).abs() <= 1.0e-9, "{left} {right}");
                        assert!((left.im - right.im).abs() <= 1.0e-9, "{left} {right}");
                    }
                }
            }
        }
    }

    #[test]
    fn massive_vector_negative_energy_obeys_crossing_convention() {
        let momentum = [13.0, 4.0, 8.0, 8.0];
        for helicity in [-1, 0, 1] {
            let outgoing = ext_massive_vector(momentum, helicity, 5.0);
            let incoming = ext_massive_vector(negate(momentum), -helicity, 5.0);
            for (left, right) in incoming.into_iter().zip(outgoing) {
                assert_complex_close(left, right);
            }
        }
    }

    /// A massive spinor along -z in DoubleFloat equals binary64's: before the
    /// exact |p| = |pz| on the axis it vanished (|p| + pz a rounding residue)
    /// at the b b~ > t t~ reproducer's b (|pz| = 499.97790951201034 GeV, the
    /// binary64 sqrt(500² - 4.7·4.7), m = 4.7 GeV), cast from its exact
    /// decimal as the native trees do; whether DoubleFloat's sqrt(pz²) misses
    /// |pz| from above depends on the value (499.97790951189532 kept it).
    #[cfg(feature = "loop-v2")]
    #[test]
    fn massive_dirac_spinor_along_the_axis_survives_double_float() {
        use super::ext_dirac_massive_generic;
        use crate::loop_v2::dress::{cast, parse_rational};
        use symbolica::domains::float::{DoubleFloat, RealLike};

        let zero = DoubleFloat::from(0.0);
        let exact = |text: &str| cast(&zero, &parse_rational(text).unwrap());
        let mass = exact("4.7");
        for pz in [
            "499.97790951201034",
            "-499.97790951201034",
            "499.97790951189532",
            "-499.97790951189532",
        ] {
            let wide = [exact("500"), zero.clone(), zero.clone(), exact(pz)];
            let momentum = wide.clone().map(|x| x.to_f64());
            for antiparticle in [false, true] {
                for helicity in [-1, 1] {
                    let narrow =
                        ext_dirac_massive_generic(&momentum, helicity, mass.to_f64(), antiparticle)
                            .unwrap();
                    let double =
                        ext_dirac_massive_generic(&wide, helicity, mass.clone(), antiparticle)
                            .unwrap();
                    let size: f64 = narrow.iter().map(|z| z.re.abs() + z.im.abs()).sum();
                    assert!(size > 1.0, "{narrow:?}");
                    for (a, b) in narrow.iter().zip(&double) {
                        assert_complex_close(*a, Complex::new(b.re.to_f64(), b.im.to_f64()));
                    }
                }
            }
        }
    }

    #[test]
    fn massive_vector_is_transverse_for_both_energy_signs() {
        let momentum = [13.0, 4.0, 8.0, 8.0];
        for helicity in [-1, 0, 1] {
            for (candidate, source_helicity) in
                [(momentum, helicity), (negate(momentum), -helicity)]
            {
                let wave = ext_massive_vector(candidate, source_helicity, 5.0);
                let contraction_re = candidate[0] * wave[0].re
                    - candidate[1] * wave[1].re
                    - candidate[2] * wave[2].re
                    - candidate[3] * wave[3].re;
                let contraction_im = candidate[0] * wave[0].im
                    - candidate[1] * wave[1].im
                    - candidate[2] * wave[2].im
                    - candidate[3] * wave[3].im;
                assert!(
                    contraction_re.hypot(contraction_im) < 1.0e-12,
                    "({contraction_re}, {contraction_im})"
                );
            }
        }
    }

    /// Near the -z axis the light-cone component (|p| + pz of a massive,
    /// E + pz of a massless fermion) is tiny: a beam whose transverse
    /// momentum is a rounding residue (the kinematics improvement's
    /// projection of a massive initial state moves every leg). Formed as a
    /// sum it kept only the digits of the rounded |p| (massive) or the
    /// point's residual p² amplified by E²/pT² (massless); in double-double
    /// the spinors' norm 2|E| was then off by 1e-4 and 1e-12. Both
    /// orientations of the axis and both energy signs (crossed legs).
    #[cfg(feature = "symbolica-runtime")]
    #[test]
    fn spinors_near_the_minus_z_axis_keep_their_norm_in_double_float() {
        use super::{
            ext_antiquark_dirac_generic, ext_dirac_massive_generic, ext_quark_dirac_generic,
        };
        use symbolica::domains::float::{DoubleFloat, Real, RealLike};

        let dd = DoubleFloat::from;
        let norm = |wave: &[Complex<DoubleFloat>]| {
            wave.iter()
                .fold(dd(0.0), |sum, z| sum + z.re * z.re + z.im * z.im)
        };
        let relative = |value: DoubleFloat, reference: DoubleFloat| {
            ((value - reference) / reference).to_f64().abs()
        };
        for (mass, pt) in [(173.0, 6.9e-12), (0.0, 4.85e-8)] {
            let (px, py, pz) = (dd(0.6 * pt), dd(0.8 * pt), dd(485.0));
            let energy = (px * px + py * py + pz * pz + dd(mass) * dd(mass)).sqrt();
            for axis in [-1.0, 1.0] {
                for energy_sign in [-1.0, 1.0] {
                    let sign = dd(energy_sign);
                    let momentum = [sign * energy, sign * px, sign * py, sign * dd(axis) * pz];
                    for helicity in [-1, 1] {
                        let waves = if mass == 0.0 {
                            vec![
                                ext_quark_dirac_generic(&momentum, helicity).to_vec(),
                                ext_antiquark_dirac_generic(&momentum, helicity).to_vec(),
                            ]
                        } else {
                            [false, true]
                                .map(|antiparticle| {
                                    ext_dirac_massive_generic(
                                        &momentum,
                                        helicity,
                                        dd(mass),
                                        antiparticle,
                                    )
                                    .unwrap()
                                    .to_vec()
                                })
                                .to_vec()
                        };
                        for wave in waves {
                            let error = relative(norm(&wave), dd(2.0) * energy);
                            assert!(
                                error < 1.0e-28,
                                "mass {mass} axis {axis} energy sign {energy_sign} \
                                 helicity {helicity}: norm off by {error:e}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The binary64 fermion sources against the double-double ones (the
    /// same conventions, robust near the axis, no switch) at binary64 momenta
    /// from perpendicular to the axis down to a small angle off either axis
    /// direction, both energy signs (crossed legs), and exactly on the axis,
    /// across the 1/8 switch of the binary64 sources: their light-cone component cancelled
    /// as in the wider carriers, by (p/pT)² roundoffs (3e-2 at
    /// 1 - cos(theta) = 1e-16; 1.8 for a slow massive fermion).
    #[cfg(feature = "symbolica-runtime")]
    #[test]
    fn binary64_fermion_sources_near_the_axis_match_double_float() {
        use super::{
            ext_antiquark_dirac, ext_antiquark_dirac_generic, ext_antiquark_dirac_massive,
            ext_antiquark_weyl_array, ext_antiquark_weyl_generic, ext_dirac_massive_generic,
            ext_quark_dirac, ext_quark_dirac_generic, ext_quark_dirac_massive,
            ext_quark_weyl_array, ext_quark_weyl_generic,
        };
        use symbolica::domains::float::{DoubleFloat, RealLike};

        let wide = |p: [f64; 4]| p.map(DoubleFloat::from);
        let error = |narrow: &[Complex<f64>], double: &[Complex<DoubleFloat>]| {
            let scale = double
                .iter()
                .map(|z| z.re.to_f64().hypot(z.im.to_f64()))
                .fold(0.0, f64::max);
            narrow
                .iter()
                .zip(double)
                .map(|(a, b)| {
                    let re = (DoubleFloat::from(a.re) - b.re).to_f64();
                    let im = (DoubleFloat::from(a.im) - b.im).to_f64();
                    re.hypot(im) / scale
                })
                .fold(0.0, f64::max)
        };
        for (mass, q) in [(0.0, 485.0), (4.7, 485.0), (173.0, 485.0), (173.0, 1.0e-3)] {
            // 1 - cos(alpha) about the axis, from 1 (perpendicular) down to 1e-16
            // and exactly on the axis, with the direct-sum switch (1/8) bracketed
            // tightly: the double-double sources have no switch, so agreement on
            // both sides is continuity there.
            let grid: [Option<f64>; 15] = [
                Some(1.0),
                Some(0.5),
                Some(0.2),
                Some(0.13),
                Some(0.125 * (1.0 + 1.0e-12)),
                Some(0.125 * (1.0 - 1.0e-12)),
                Some(0.12),
                Some(0.1),
                Some(1.0e-2),
                Some(1.0e-4),
                Some(1.0e-8),
                Some(1.0e-12),
                Some(1.0e-14),
                Some(1.0e-16),
                None,
            ];
            for k in grid {
                for axis in [1.0, -1.0] {
                    let (sin, cos) = match k {
                        Some(x) => {
                            let cos = axis * (1.0 - x);
                            ((1.0 - cos * cos).sqrt(), cos)
                        }
                        None => (0.0, axis),
                    };
                    let (px, py, pz) = (q * sin * 0.6, q * sin * 0.8, q * cos);
                    let energy = (px * px + py * py + pz * pz + mass * mass).sqrt();
                    for sign in [1.0, -1.0] {
                        let p = [sign * energy, sign * px, sign * py, sign * pz];
                        for helicity in [-1, 1] {
                            let mut errors = Vec::new();
                            if mass == 0.0 {
                                errors.push(error(
                                    &ext_quark_dirac(p, helicity),
                                    &ext_quark_dirac_generic(&wide(p), helicity),
                                ));
                                errors.push(error(
                                    &ext_antiquark_dirac(p, helicity),
                                    &ext_antiquark_dirac_generic(&wide(p), helicity),
                                ));
                                for chirality in [-1, 1] {
                                    errors.push(error(
                                        &ext_quark_weyl_array(p, helicity, chirality),
                                        &ext_quark_weyl_generic(&wide(p), helicity, chirality),
                                    ));
                                    errors.push(error(
                                        &ext_antiquark_weyl_array(p, helicity, chirality),
                                        &ext_antiquark_weyl_generic(&wide(p), helicity, chirality),
                                    ));
                                }
                            } else {
                                let m = DoubleFloat::from(mass);
                                errors.push(error(
                                    &ext_quark_dirac_massive(p, helicity, mass),
                                    &ext_dirac_massive_generic(&wide(p), helicity, m, false)
                                        .unwrap(),
                                ));
                                errors.push(error(
                                    &ext_antiquark_dirac_massive(p, helicity, mass),
                                    &ext_dirac_massive_generic(&wide(p), helicity, m, true)
                                        .unwrap(),
                                ));
                            }
                            for e in errors {
                                assert!(
                                    e < 1.0e-15,
                                    "mass {mass} |p| {q} k {k:?} axis {axis} sign {sign} \
                                     helicity {helicity}: {e:e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Evaluate existing tree massless Dirac states in one native batch.
/// Positive-energy quark rows are u_bar; antiquark rows are v, in the
/// chiral representation. The caller may form u/v_bar by the Dirac adjoint.
#[cfg(feature = "symbolica-runtime")]
pub(crate) fn massless_dirac_batch<T>(
    momenta: &[[T; 4]],
    helicities: &[i32],
    antiquarks: &[bool],
) -> RusticolResult<Vec<[Complex<T>; 4]>>
where
    T: Real + RealLike + From<f64> + PartialOrd + Clone,
{
    if momenta.len() != helicities.len() || momenta.len() != antiquarks.len() {
        return Err(RusticolError::invalid_argument(
            "massless state batch dimensions differ",
        ));
    }
    momenta
        .iter()
        .zip(helicities)
        .zip(antiquarks)
        .map(|((p, h), anti)| {
            if !matches!(h, -1 | 1) {
                return Err(RusticolError::invalid_argument(
                    "massless fermion helicity must be -1 or 1",
                ));
            }
            Ok(if *anti {
                ext_antiquark_dirac_generic(p, *h)
            } else {
                ext_quark_dirac_generic(p, *h)
            })
        })
        .collect()
}

#[cfg(test)]
mod weyl_covariance_tests {
    //! WP-A: the Weyl kernels derive helicity = chirality * sgn(E). Every state the
    //! old kernels did not zero is bitwise unchanged; the zeroed ones become the crossed state.
    use super::{
        Complex, LIGHT_CONE_CANCELLATION, c64, ext_antiquark_weyl_array, ext_quark_weyl_array,
        massless_chi_near_axis, negate,
    };

    // Upstream's kernels before WP-A, near-axis forms included (zero for h != c*sgn(E)).
    fn old_quark(momentum: [f64; 4], helicity: i32, chirality: i32) -> [Complex<f64>; 2] {
        let [energy, px, py, pz] = momentum;
        let zero = [c64(0.0, 0.0), c64(0.0, 0.0)];
        if energy > 0.0 {
            let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz < 0.0 {
                (
                    c64(0.0, 0.0),
                    c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0),
                )
            } else if energy + pz >= LIGHT_CONE_CANCELLATION * energy.abs() {
                let sq = (energy + pz).max(0.0).sqrt();
                let chi2 = if sq == 0.0 {
                    c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0)
                } else {
                    c64(helicity as f64 * px / sq, -py / sq)
                };
                (c64(sq, 0.0), chi2)
            } else {
                massless_chi_near_axis(energy, px, py, pz, 1.0, helicity as f64 * px, -py, helicity)
            };
            return match (helicity, chirality) {
                (1, 1) => [chi1, chi2],
                (-1, -1) => [chi2, chi1],
                _ => zero,
            };
        }
        let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz > 0.0 {
            (
                c64(0.0, 0.0),
                c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
            )
        } else if -(energy + pz) >= LIGHT_CONE_CANCELLATION * energy.abs() {
            let sq = -(-(energy + pz)).max(0.0).sqrt();
            let chi2 = if sq == 0.0 {
                c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0)
            } else {
                c64(-(helicity as f64) * (-px) / sq, py / sq)
            };
            (c64(sq, 0.0), chi2)
        } else {
            massless_chi_near_axis(
                energy,
                px,
                py,
                pz,
                -1.0,
                -(helicity as f64) * (-px),
                py,
                helicity,
            )
        };
        match (helicity, chirality) {
            (-1, 1) => [chi1, chi2],
            (1, -1) => [chi2, chi1],
            _ => zero,
        }
    }

    fn old_antiquark(momentum: [f64; 4], helicity: i32, chirality: i32) -> [Complex<f64>; 2] {
        let [energy, px, py, pz] = momentum;
        let zero = [c64(0.0, 0.0), c64(0.0, 0.0)];
        if energy > 0.0 {
            let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz < 0.0 {
                (
                    c64(0.0, 0.0),
                    c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0),
                )
            } else if energy + pz >= LIGHT_CONE_CANCELLATION * energy.abs() {
                let sq = -(energy + pz).max(0.0).sqrt();
                let chi2 = if sq == 0.0 {
                    c64(-(helicity as f64) * (2.0 * energy).sqrt(), 0.0)
                } else {
                    c64(-(helicity as f64) * px / sq, py / sq)
                };
                (c64(sq, 0.0), chi2)
            } else {
                massless_chi_near_axis(
                    energy,
                    px,
                    py,
                    pz,
                    -1.0,
                    -(helicity as f64) * px,
                    py,
                    helicity,
                )
            };
            return match (helicity, chirality) {
                (1, 1) => [chi2, chi1],
                (-1, -1) => [chi1, chi2],
                _ => zero,
            };
        }
        let (chi1, chi2) = if px == 0.0 && py == 0.0 && pz > 0.0 {
            (
                c64(0.0, 0.0),
                c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0),
            )
        } else if -(energy + pz) >= LIGHT_CONE_CANCELLATION * energy.abs() {
            let sq = (-(energy + pz)).max(0.0).sqrt();
            let chi2 = if sq == 0.0 {
                c64(-(helicity as f64) * (2.0 * energy.abs()).sqrt(), 0.0)
            } else {
                c64(helicity as f64 * (-px) / sq, -py / sq)
            };
            (c64(sq, 0.0), chi2)
        } else {
            massless_chi_near_axis(
                energy,
                px,
                py,
                pz,
                1.0,
                helicity as f64 * (-px),
                -py,
                helicity,
            )
        };
        match (helicity, chirality) {
            (-1, 1) => [chi2, chi1],
            (1, -1) => [chi1, chi2],
            _ => zero,
        }
    }

    /// Random massless momenta (E > 0) plus the beam-axis special cases.
    fn momenta() -> Vec<[f64; 4]> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut out = vec![
            [7.0, 0.0, 0.0, 7.0],
            [7.0, 0.0, 0.0, -7.0],
            [3.5, 0.0, 0.0, 3.5],
            [0.25, 0.0, 0.0, -0.25],
        ];
        for _ in 0..200 {
            let energy = 0.1 + 500.0 * uniform();
            let cos = 2.0 * uniform() - 1.0;
            let phi = std::f64::consts::TAU * uniform();
            let sin = (1.0 - cos * cos).max(0.0).sqrt();
            out.push([
                energy,
                energy * sin * phi.cos(),
                energy * sin * phi.sin(),
                energy * cos,
            ]);
        }
        out
    }

    type Kernel = fn([f64; 4], i32, i32) -> [Complex<f64>; 2];

    #[test]
    fn weyl_kernels_derive_helicity_from_chirality_and_energy_sign() {
        let pairs: [(Kernel, Kernel); 2] = [
            (ext_quark_weyl_array, old_quark),
            (ext_antiquark_weyl_array, old_antiquark),
        ];
        let bits = |wave: [Complex<f64>; 2]| wave.map(|z| (z.re.to_bits(), z.im.to_bits()));
        for (new, old) in pairs {
            for momentum in momenta() {
                for chirality in [-1, 1] {
                    let expected = old(momentum, chirality, chirality);
                    let crossed = old(negate(momentum), -chirality, chirality);
                    assert!(expected.iter().any(|z| *z != c64(0.0, 0.0)));
                    assert!(crossed.iter().any(|z| *z != c64(0.0, 0.0)));
                    for helicity in [-1, 0, 1] {
                        assert_eq!(bits(new(momentum, helicity, chirality)), bits(expected));
                        assert_eq!(
                            bits(new(negate(momentum), helicity, chirality)),
                            bits(crossed)
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "symbolica-runtime")]
    #[test]
    fn generic_weyl_kernels_equal_the_binary64_ones() {
        use super::{ext_antiquark_weyl_generic, ext_quark_weyl_generic};
        use symbolica::domains::float::{DoubleFloat, RealLike};

        let close = |left: &[Complex<DoubleFloat>], right: [Complex<f64>; 2]| {
            for (l, r) in left.iter().zip(right) {
                let scale = 1.0 + r.re.abs() + r.im.abs();
                assert!(
                    (l.re.to_f64() - r.re).abs() <= 1.0e-14 * scale,
                    "{l:?} {r:?}"
                );
                assert!(
                    (l.im.to_f64() - r.im).abs() <= 1.0e-14 * scale,
                    "{l:?} {r:?}"
                );
            }
        };
        for momentum in momenta() {
            for sign in [1.0, -1.0] {
                let p = momentum.map(|x| sign * x);
                let wide = p.map(DoubleFloat::from);
                for chirality in [-1, 1] {
                    for helicity in [-1, 1] {
                        close(
                            &ext_quark_weyl_generic(&wide, helicity, chirality),
                            ext_quark_weyl_array(p, helicity, chirality),
                        );
                        close(
                            &ext_antiquark_weyl_generic(&wide, helicity, chirality),
                            ext_antiquark_weyl_array(p, helicity, chirality),
                        );
                    }
                }
            }
        }
    }
}
