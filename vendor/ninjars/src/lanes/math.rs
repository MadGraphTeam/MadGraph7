//! Real and complex numbers with one integral per lane.
//!
//! The operations are those of `ninjars::fast::complex`, in the same order and
//! without fused multiply-add, so every lane has the bits of the scalar code.
//! The functions here are always inlined into callers compiled for AVX2 (see
//! `mod.rs`).
use std::ops::*;

/// `std::array::from_fn`, always inlined: std's is compiled without the vector
/// instructions, and calls every operation of its closure as a function.
#[inline(always)]
pub fn array_of<T, const N: usize>(f: impl Fn(usize) -> T) -> [T; N] {
    let mut x = [const { std::mem::MaybeUninit::<T>::uninit() }; N];
    let mut i = 0;
    while i < N {
        x[i].write(f(i));
        i += 1;
    }
    // SAFETY: all N elements were written; the two types have the same layout
    unsafe { std::mem::transmute_copy(&x) }
}

pub const W: usize = 4;

mod arch {
    //! SAFETY of every block: only reached after `mod.rs` has found AVX2.
    use std::arch::x86_64::*;
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F(__m256d);
    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct M(__m256d);
    impl F {
        #[inline(always)]
        pub fn s(x: f64) -> F {
            unsafe { F(_mm256_set1_pd(x)) }
        }
        #[inline(always)]
        pub fn load(x: [f64; 4]) -> F {
            unsafe { F(_mm256_loadu_pd(x.as_ptr())) }
        }
        #[inline(always)]
        pub fn lanes(self) -> [f64; 4] {
            let mut x = [0.; 4];
            unsafe { _mm256_storeu_pd(x.as_mut_ptr(), self.0) }
            x
        }
        #[inline(always)]
        pub fn add_(self, o: F) -> F {
            unsafe { F(_mm256_add_pd(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn sub_(self, o: F) -> F {
            unsafe { F(_mm256_sub_pd(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn mul_(self, o: F) -> F {
            unsafe { F(_mm256_mul_pd(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn div_(self, o: F) -> F {
            unsafe { F(_mm256_div_pd(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn neg_(self) -> F {
            unsafe { F(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.))) }
        }
        #[inline(always)]
        pub fn abs(self) -> F {
            unsafe { F(_mm256_andnot_pd(_mm256_set1_pd(-0.), self.0)) }
        }
        #[inline(always)]
        pub fn sqrt(self) -> F {
            unsafe { F(_mm256_sqrt_pd(self.0)) }
        }
        /// The magnitude of `self` (not negative) with the sign of `o`.
        #[inline(always)]
        pub fn signed_as(self, o: F) -> F {
            unsafe { F(_mm256_or_pd(self.0, _mm256_and_pd(_mm256_set1_pd(-0.), o.0))) }
        }
        /// `f64::max` for an accumulator `self` that is not NaN.
        #[inline(always)]
        pub fn max(self, o: F) -> F {
            unsafe { F(_mm256_max_pd(o.0, self.0)) }
        }
        #[inline(always)]
        pub fn lt(self, o: F) -> M {
            unsafe { M(_mm256_cmp_pd::<_CMP_LT_OQ>(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn le(self, o: F) -> M {
            unsafe { M(_mm256_cmp_pd::<_CMP_LE_OQ>(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn eq0(self) -> M {
            unsafe { M(_mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, _mm256_setzero_pd())) }
        }
        #[inline(always)]
        pub fn sel(m: M, a: F, b: F) -> F {
            unsafe { F(_mm256_blendv_pd(b.0, a.0, m.0)) }
        }
    }
    impl M {
        #[inline(always)]
        pub fn splat(x: bool) -> M {
            M::load([x; 4])
        }
        #[inline(always)]
        pub fn load(x: [bool; 4]) -> M {
            let x = x.map(|b| f64::from_bits(if b { u64::MAX } else { 0 }));
            unsafe { M(_mm256_loadu_pd(x.as_ptr())) }
        }
        /// Bit l is lane l.
        #[inline(always)]
        pub fn bits(self) -> u32 {
            unsafe { _mm256_movemask_pd(self.0) as u32 }
        }
        #[inline(always)]
        pub fn and_(self, o: M) -> M {
            unsafe { M(_mm256_and_pd(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn or_(self, o: M) -> M {
            unsafe { M(_mm256_or_pd(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn not_(self) -> M {
            unsafe { M(_mm256_xor_pd(self.0, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))) }
        }
    }
}

pub use arch::{F, M};

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct C { pub re: F, pub im: F }
pub type RV = [F; 4];
pub type CV = [C; 4];

impl Default for F { #[inline(always)] fn default() -> F { F::s(0.) } }
impl F {
    #[inline(always)] pub fn gt(self, o: F) -> M { o.lt(self) }
    #[inline(always)] pub fn ge(self, o: F) -> M { o.le(self) }
}
impl M {
    #[inline(always)] pub fn all(self) -> bool { self.bits() == (1 << W) - 1 }
    #[inline(always)] pub fn any(self) -> bool { self.bits() != 0 }
}
impl BitAnd for M { type Output = M; #[inline(always)] fn bitand(self, o: M) -> M { self.and_(o) } }
impl BitOr for M { type Output = M; #[inline(always)] fn bitor(self, o: M) -> M { self.or_(o) } }
impl Not for M { type Output = M; #[inline(always)] fn not(self) -> M { self.not_() } }
impl BitAndAssign for M { #[inline(always)] fn bitand_assign(&mut self, o: M) { *self = *self & o; } }
impl BitOrAssign for M { #[inline(always)] fn bitor_assign(&mut self, o: M) { *self = *self | o; } }
macro_rules! f_ops { ($($t:ident $m:ident $n:ident;)*) => {$(
    impl $t for F { type Output = F; #[inline(always)] fn $m(self, o: F) -> F { self.$n(o) } }
    impl $t<f64> for F { type Output = F; #[inline(always)] fn $m(self, o: f64) -> F { self.$n(F::s(o)) } }
    impl $t<F> for f64 { type Output = F; #[inline(always)] fn $m(self, o: F) -> F { F::s(self).$n(o) } }
)*} }
f_ops! { Add add add_; Sub sub sub_; Mul mul mul_; Div div div_; }
impl Neg for F { type Output = F; #[inline(always)] fn neg(self) -> F { self.neg_() } }
impl AddAssign for F { #[inline(always)] fn add_assign(&mut self, o: F) { *self = *self + o; } }

impl C {
    #[inline(always)] pub fn zero() -> C { C::real(F::s(0.)) }
    #[inline(always)] pub fn one() -> C { C::real(F::s(1.)) }
    #[inline(always)] pub fn new(re: F, im: F) -> C { C { re, im } }
    #[inline(always)] pub fn real(re: F) -> C { C { re, im: F::s(0.) } }
    #[inline(always)] pub fn norm_sqr(self) -> F { self.re * self.re + self.im * self.im }
    #[inline(always)] pub fn taxicab(self) -> F { self.re.abs() + self.im.abs() }
    #[inline(always)] pub fn inv(self) -> C { let n = 1. / self.norm_sqr(); C::new(self.re * n, -self.im * n) }
    #[inline(always)] pub fn sel(m: M, a: C, b: C) -> C { C::new(F::sel(m, a.re, b.re), F::sel(m, a.im, b.im)) }
    #[inline(always)] pub fn is0(self) -> M { self.re.eq0() & self.im.eq0() }
    /// `|z|`: the C library's hypot lane by lane, as in the scalar code.
    #[inline(always)] pub fn abs(self) -> F {
        let (a, b) = (self.re.lanes(), self.im.lanes());
        F::load(array_of(|l| a[l].hypot(b[l])))
    }
    /// The branches of the scalar principal square root, all formed and selected per lane.
    #[inline(always)] pub fn sqrt(self) -> C {
        let real = self.im.eq0();
        let pos = F::s(0.).le(self.re);
        let sre = self.re.abs().sqrt();
        let onaxis = C::new(F::sel(pos, sre, F::s(0.)), F::sel(pos, self.im, sre.signed_as(self.im)));
        if real.all() { return onaxis; }
        let t = ((self.abs() + self.re.abs()) * 0.5).sqrt();
        let (it, at) = (1. * t, self.im.abs() / (2.0 * t));
        let off = C::new(F::sel(pos, it, at), F::sel(pos, self.im / (2.0 * t), it.signed_as(self.im)));
        C::sel(real, onaxis, off)
    }
}
impl Add for C { type Output = C; #[inline(always)] fn add(self, o: C) -> C { C::new(self.re + o.re, self.im + o.im) } }
impl Sub for C { type Output = C; #[inline(always)] fn sub(self, o: C) -> C { C::new(self.re - o.re, self.im - o.im) } }
impl Mul for C { type Output = C; #[inline(always)] fn mul(self, o: C) -> C { C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re) } }
impl Div for C { type Output = C; #[inline(always)] fn div(self, o: C) -> C { let n = 1.0 / o.norm_sqr();
    C::new((self.re * o.re + self.im * o.im) * n, (self.im * o.re - self.re * o.im) * n) } }
impl Neg for C { type Output = C; #[inline(always)] fn neg(self) -> C { C::new(-self.re, -self.im) } }
macro_rules! c_real { ($($r:ty),*) => {$(
    impl Add<$r> for C { type Output = C; #[inline(always)] fn add(self, o: $r) -> C { C::new(self.re + o, self.im) } }
    impl Sub<$r> for C { type Output = C; #[inline(always)] fn sub(self, o: $r) -> C { C::new(self.re - o, self.im) } }
    impl Mul<$r> for C { type Output = C; #[inline(always)] fn mul(self, o: $r) -> C { C::new(self.re * o, self.im * o) } }
    impl Div<$r> for C { type Output = C; #[inline(always)] fn div(self, o: $r) -> C { let r = 1.0 / o; C::new(self.re * r, self.im * r) } }
    impl Add<C> for $r { type Output = C; #[inline(always)] fn add(self, o: C) -> C { C::new(self + o.re, o.im) } }
    impl Sub<C> for $r { type Output = C; #[inline(always)] fn sub(self, o: C) -> C { C::new(self - o.re, -o.im) } }
    impl Mul<C> for $r { type Output = C; #[inline(always)] fn mul(self, o: C) -> C { C::new(self * o.re, self * o.im) } }
    impl MulAssign<$r> for C { #[inline(always)] fn mul_assign(&mut self, o: $r) { *self = *self * o; } }
)*} }
c_real!(F, f64);
impl AddAssign for C { #[inline(always)] fn add_assign(&mut self, o: C) { *self = *self + o; } }
impl SubAssign for C { #[inline(always)] fn sub_assign(&mut self, o: C) { *self = *self - o; } }
impl MulAssign for C { #[inline(always)] fn mul_assign(&mut self, o: C) { *self = *self * o; } }
impl DivAssign for C { #[inline(always)] fn div_assign(&mut self, o: C) { *self = *self / o; } }

#[inline(always)] pub fn mp_rr(a: &RV, b: &RV) -> F { a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3] }
#[inline(always)] pub fn mp_cr(a: &CV, b: &RV) -> C { a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3] }
#[inline(always)] pub fn mp_cc(a: &CV, b: &CV) -> C { a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3] }
#[inline(always)] pub fn sub(a: &RV, b: &RV) -> RV { [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]] }
#[inline(always)] pub fn radd(a: &RV, b: &RV) -> RV { [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]] }
#[inline(always)] pub fn scale(a: &RV, s: F) -> RV { [a[0] * s, a[1] * s, a[2] * s, a[3] * s] }
#[inline(always)] pub fn mp2(a: &RV) -> F { mp_rr(a, a) }
#[inline(always)] pub fn sub_cr(a: &CV, b: &RV) -> CV { [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]] }
#[inline(always)] pub fn scale_c(a: &CV, s: F) -> CV { [a[0] * s, a[1] * s, a[2] * s, a[3] * s] }
#[inline(always)] pub fn selr(m: M, a: &RV, b: &RV) -> RV { array_of(|i| F::sel(m, a[i], b[i])) }
#[inline(always)] pub fn cmom(a: &RV) -> CV { [C::real(a[0]), C::real(a[1]), C::real(a[2]), C::real(a[3])] }
#[inline(always)] pub fn comb2(x1: C, e1: &RV, x2: C, e2: &RV) -> CV { array_of(|i| x1 * e1[i] + x2 * e2[i]) }
