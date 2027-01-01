//! NinjaRS's reduction of rank <= n+1 with one integral per lane.
//!
//! The scalar engine (crates/ninjars/src/fast/{geometry,tensor,engine}.rs of
//! NinjaRS, 0BSD licence) with its default options, rewritten for the vector
//! types of `math.rs`: the same operations in the same order, so a lane that
//! succeeds has the bits of the scalar engine. Branches on the values of an
//! event are masks. The lanes share n, the rank and which masses vanish. A
//! lane that fails a stability test, that the conditioning screen of the
//! boxes flags or that has a master without value is not `ok`: the caller
//! gives it to the scalar engine, which decides its status.
use super::jets::{self, Jet};
use super::math::*;
use super::subs;
use ninjars::Result;
use ninjars::fast::tensor_layout::{block_offset, ncoeff, ncoeff_homogeneous};
use ninjars::fast::{C64, FastMaster, FastMasters, FastResult, t2_len, t3_len};

const EPS: f64 = 1.0e-9;
const THRESHOLD: f64 = 1.0e20 * f64::MIN_POSITIVE;
const TOL: f64 = 1024. * f64::EPSILON;

#[inline(always)] fn absolute(x: F) -> M { x.ge(F::s(THRESHOLD)) }
#[inline(always)] fn relative(x: F, scale: F) -> M { absolute(x) & x.gt(TOL * scale) }
#[inline(always)] fn within(x: F, bound: F, alive: M, scale: impl FnOnce() -> F) -> M {
    let a = absolute(x); let ok = a & x.gt(TOL * bound);
    if (ok | !alive).all() { ok } else { a & (x.gt(TOL * bound) | x.gt(TOL * scale())) }
}
#[inline(always)] fn sumf(it: impl Iterator<Item = F>) -> F { let mut t = F::s(-0.); for x in it { t = t + x; } t }
#[inline(always)] fn difference_scale(a: &CV, b: &RV, c: &RV) -> F { 2. * sumf((0..4).map(|m| a[m].taxicab() * (b[m].abs() + c[m].abs()))) }
#[inline(always)] fn den_scale(q: &CV, v: &RV, m2: C) -> F { m2.taxicab() + sumf((0..4).map(|m| { let t = q[m].taxicab() + v[m].abs(); t * t })) }
#[inline(always)] fn gram_scale(a: &RV, b: &RV) -> F { let e = |k: &RV| sumf(k.iter().map(|x| *x * *x)); 2. * e(a) * e(b) }
#[inline(always)] fn taxi(a: &CV) -> F { sumf(a.iter().map(|z| z.taxicab())) }
#[inline(always)] fn dot_scale(a: &CV, k: &RV) -> F { sumf((0..4).map(|m| a[m].taxicab() * k[m].abs())) }
#[inline(always)] fn den(q: &CV, v: &RV, m2: C) -> C { let s = [q[0] + v[0], q[1] + v[1], q[2] + v[2], q[3] + v[3]]; mp_cc(&s, &s) - m2 }
#[inline(always)] fn gram_det(a: &RV, b: &RV) -> F { let k = mp_rr(a, b); mp2(a) * mp2(b) - k * k }

// ------------------------------------------------------------------ geometry.rs
#[derive(Clone, Copy)] struct Spinor { ap: C, ame: C, bp: C, bme: C }
impl Spinor {
    #[inline(always)] fn new(p: &RV) -> Self {
        let z = F::s(0.);
        let (plus, minus) = (p[0] + p[3], p[0] - p[3]);
        let big = plus.abs().ge(minus.abs());
        let x = F::sel(big, plus, minus);
        let neg = x.lt(z);
        let s = x.abs().sqrt();
        let inv = 1. / s;
        // (first, second, third): the root, and the two transverse entries of the scalar's four cases
        let root = C::new(F::sel(neg, z, s), F::sel(neg, s, z));
        let a = C::new(F::sel(neg, p[2] * inv, p[1] * inv), F::sel(neg, -p[1] * inv, p[2] * inv));
        let b = C::new(F::sel(neg, -p[2] * inv, p[1] * inv), F::sel(neg, -p[1] * inv, -p[2] * inv));
        let mut r = Self { ap: C::sel(big, root, b), ame: C::sel(big, a, root), bp: C::sel(big, root, a), bme: C::sel(big, b, root) };
        let axis = (p[1].eq0() & p[2].eq0()) | (plus.eq0() & minus.eq0());
        if axis.any() {
            let e = 2. * p[0]; let n = e.lt(z); let s = e.abs().sqrt();
            let v = C::new(F::sel(n, z, s), F::sel(n, s, z));
            let (hi, lo) = (C::sel(big, v, C::zero()), C::sel(big, C::zero(), v));
            r = Self { ap: C::sel(axis, hi, r.ap), ame: C::sel(axis, lo, r.ame), bp: C::sel(axis, hi, r.bp), bme: C::sel(axis, lo, r.bme) };
        }
        r
    }
}
#[inline(always)] fn mom(i: &Spinor, j: &Spinor) -> CV {
    let x = i.ap * j.bme - i.ame * j.bp;
    [(i.ame * j.bme + i.ap * j.bp) * 0.5, (i.ap * j.bme + i.ame * j.bp) * 0.5, C::new(-x.im, x.re) * 0.5, (i.ap * j.bp - i.ame * j.bme) * 0.5]
}
#[derive(Clone, Copy, Default)] pub struct Basis { e1: RV, e2: RV, e3: CV, e4: CV, r1: F, r2: F, mp12: F }
impl Basis {
    #[inline(always)] fn mp34(&self) -> F { -self.mp12 }
    #[inline(always)] fn complete(e1: RV, e2: RV, r1: F, r2: F, mp12: F) -> Self {
        let (s1, s2) = (Spinor::new(&e1), Spinor::new(&e2));
        Self { e1, e2, e3: mom(&s1, &s2), e4: mom(&s2, &s1), r1, r2, mp12 }
    }
    #[inline(always)] fn from_pair(k1: &RV, k2: &RV) -> Self {
        let (k1q, k2q, k12) = (mp2(k1), mp2(k2), mp_rr(k1, k2));
        let (n1, n2) = (k1q.abs().lt(F::s(EPS)), k2q.abs().lt(F::s(EPS)));
        let z = F::s(0.);
        let (mut e1, mut e2, mut r1, mut r2, mut mp12) = (*k1, *k2, z, z, k12);
        let only1 = n1 & !n2;
        if only1.any() { let r = 0.5 * k2q / k12; r2 = F::sel(only1, r, r2); e2 = selr(only1, &sub(&e2, &scale(k1, r)), &e2); }
        let only2 = n2 & !n1;
        if only2.any() { let r = 0.5 * k1q / k12; r1 = F::sel(only2, r, r1); e1 = selr(only2, &sub(&e1, &scale(k2, r)), &e1); }
        let gen_ = !n1 & !n2;
        if gen_.any() {
            let sg = F::sel(k12.lt(z), F::s(-1.), F::s(1.));
            let gamma = k12 + sg * (k12 * k12 - k1q * k2q).sqrt();
            let ig = 1. / gamma;
            let (g1, g2) = (k1q * ig, k2q * ig);
            let id = 1. / (1. - g1 * g2);
            let (f1, f2) = (scale(&sub(k1, &scale(k2, g1)), id), scale(&sub(k2, &scale(k1, g2)), id));
            let op = 1. + g1 * g2;
            let m = F::sel(op.abs().lt(F::s(1. / 1024.)), 0.5 * gamma, k12 / op);
            e1 = selr(gen_, &f1, &e1); e2 = selr(gen_, &f2, &e2); r1 = F::sel(gen_, g1, r1); r2 = F::sel(gen_, g2, r2); mp12 = F::sel(gen_, m, mp12);
        }
        Self::complete(e1, e2, r1, r2, mp12)
    }
    #[inline(always)] fn from_single(k: &RV) -> Self {
        const I3: f64 = 0.577_350_269_189_625_8;
        let z = F::s(0.);
        let sg = |x: f64, s: F| F::sel(s.lt(z), F::s(-x), F::s(x));
        let k2 = [sg(1., k[0]), -sg(I3, k[1]), -sg(I3, k[2]), -sg(I3, k[3])];
        let (kq, k12) = (mp2(k), mp_rr(k, &k2));
        let big = kq.abs().ge(F::s(EPS));
        let r = 0.5 * kq / k12;
        Self::complete(selr(big, &sub(k, &scale(&k2, r)), k), k2, F::sel(big, r, z), z, k12)
    }
}
fn tadpole_candidates() -> [Basis; 3] {
    let (sqrt2, sqrt3) = (2_f64.sqrt(), 3_f64.sqrt());
    let (i2, i3) = (0.5 * sqrt2, 1. / 3_f64.sqrt());
    let refs = [([2., i3, -i3, i3], [sqrt3, i3, -i2, i2]),
        ([2., 0.5 * (1. + i3), 0.5 * (1. - i3), i3], [sqrt3, 0.5 * (sqrt3 * i2 + i3), 0.5 * (1. - i2), i2]),
        ([2., 0.5 * (1. - i3), -0.5 * (1. + i3), i3], [sqrt3, 0.5 * (1. - i2), -0.5 * (sqrt3 * i2 + i3), i2])];
    refs.map(|(a, b): ([f64; 4], [f64; 4])| Basis::from_pair(&a.map(F::s), &b.map(F::s)))
}
#[inline(always)] fn reference_ok(v: &[RV], cut: usize, e1: &RV, e2: &RV) -> M {
    let mut ok = M::splat(true);
    for (i, x) in v.iter().enumerate() {
        if i == cut { continue; }
        let d = sub(x, &v[cut]);
        let norm = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
        let (a, b) = (mp_rr(&d, e1), mp_rr(&d, e2));
        ok &= !((a * a / norm).lt(F::s(EPS)) | (b * b / norm).lt(F::s(EPS)));
    }
    ok
}
#[inline(always)] fn cut_solution(k1: &RV, k2: &RV, e: &Basis, m1: C, m2: C, m3: C) -> (C, C) {
    let beta = 1. / (1. - e.r1 * e.r2);
    let h = 0.5 / e.mp12;
    let a1 = (m1 - m3 + mp2(k1)) * h;
    let a2 = (m2 - m1 - mp2(k2)) * h;
    ((a2 - a1 * e.r2) * beta, (a1 - a2 * e.r1) * beta)
}
#[inline(always)] fn box_solutions(k1: &RV, k2: &RV, k3: &RV, e: &Basis, m1: C, m2: C, m3: C, m4: C) -> [CV; 2] {
    let (x1, x2) = cut_solution(k1, k2, e, m1, m2, m4);
    let k23 = radd(k2, k3);
    let k33 = mp2(&k23);
    let (me31, me32) = (mp_rr(&k23, &e.e1), mp_rr(&k23, &e.e2));
    let (me33, me34) = (mp_cr(&e.e3, &k23), mp_cr(&e.e4, &k23));
    let i33 = me33.inv();
    let a3 = (m3 - m1 - k33 - x1 * (2. * me31) - x2 * (2. * me32)) * i33 * 0.5;
    let a4 = -(me34 * i33);
    let (b1, b2) = (a3 * (-2. * e.mp12), a4 * (-2. * e.mp12));
    let b0 = x1 * x2 * (2. * e.mp12) - m1;
    let rt = (b1 * b1 - b0 * b2 * 4.).sqrt();
    let hb = b2.inv() * 0.5;
    let (x41, x42) = ((-b1 + rt) * hb, (-b1 - rt) * hb);
    let (x31, x32) = (x41 * a4 + a3, x42 * a4 + a3);
    let base = comb2(x1, &e.e1, x2, &e.e2);
    [array_of(|m| base[m] + x31 * e.e3[m] + x41 * e.e4[m]), array_of(|m| base[m] + x32 * e.e3[m] + x42 * e.e4[m])]
}

// ------------------------------------------------------------------ tensor.rs
pub struct Tensor { pub rank: usize, pub c: Vec<C>, work: Vec<C> }
#[inline(always)] fn splits(d: usize) -> (usize, usize) { (d, d * (d + 1) / 2) }
#[inline(always)] fn horner(c: &[C], rank: usize, q: &CV, all: bool, work: &mut [C]) -> C {
    if rank == 0 { return c[0]; }
    let level = ncoeff_homogeneous(rank - 1);
    let (a, b) = work.split_at_mut(level);
    let (mut cur, mut nxt) = (a, &mut b[..level]);
    let mut d = rank;
    loop {
        let (r1, r2) = splits(d); let r3 = ncoeff_homogeneous(d - 1);
        let next = &mut nxt[..r3];
        let g: &[C] = if d == rank { let o = block_offset(d); &c[o..o + ncoeff_homogeneous(d)] } else { &cur[..ncoeff_homogeneous(d)] };
        for i in 0..r3 { next[i] = g[1 + r1 + r2 + i] * q[3]; }
        for i in 0..r2 { next[i] += g[1 + r1 + i] * q[2]; }
        for i in 0..r1 { next[i] += g[1 + i] * q[1]; }
        next[0] += g[0] * q[0];
        if all { let low = &c[block_offset(d - 1)..block_offset(d - 1) + r3]; for i in 0..r3 { next[i] += low[i]; } }
        std::mem::swap(&mut cur, &mut nxt);
        if d == 1 { return cur[0]; }
        d -= 1;
    }
}
#[inline(always)] fn jet<P: Jet<L>, const L: usize>(c: &[C], rank: usize, xv: &[CV; 4], work: &mut [C]) -> [C; L] {
    let mut res = [C::zero(); L];
    if rank == 0 { res[0] = c[0]; return res; }
    let xs: [[C; 4]; 4] = array_of(|m| [xv[0][m], xv[1][m], xv[2][m], xv[3][m]]);
    let level = ncoeff_homogeneous(rank - 1);
    let (a, b) = work.split_at_mut(level * L);
    let (mut cur, _) = a.as_chunks_mut::<L>();
    let (mut nxt, _) = b[..level * L].as_chunks_mut::<L>();
    {
        let off = block_offset(rank); let (r1, r2) = splits(rank); let r3 = level;
        let g = &c[off..off + ncoeff_homogeneous(rank)];
        let (g1, g2, g3) = (&g[1..1 + r1], &g[1 + r1..1 + r1 + r2], &g[1 + r1 + r2..]);
        let out = &mut cur[..r3];
        for i in 0..r3 {
            P::first_set(&mut out[i], g3[i], &xs[3]);
            if i < r2 { P::first_acc(&mut out[i], g2[i], &xs[2]); if i < r1 { P::first_acc(&mut out[i], g1[i], &xs[1]); } }
        }
        P::first_acc(&mut out[0], g[0], &xs[0]);
        if let Some(p) = P::PURE[1] { let low = &c[block_offset(rank - 1)..block_offset(rank - 1) + r3]; for i in 0..r3 { out[i][p] += low[i]; } }
    }
    let mut len = level;
    let mut d = rank - 1;
    while d >= 1 {
        let (r1, r2) = splits(d); let r3 = ncoeff_homogeneous(d - 1);
        let g = &cur[..len];
        let (g1, g2, g3) = (&g[1..1 + r1], &g[1 + r1..1 + r1 + r2], &g[1 + r1 + r2..]);
        let out = &mut nxt[..r3];
        for i in 0..r3 {
            P::mul_set(&mut out[i], &g3[i], &xs[3]);
            if i < r2 { P::mul_acc(&mut out[i], &g2[i], &xs[2]); if i < r1 { P::mul_acc(&mut out[i], &g1[i], &xs[1]); } }
        }
        P::mul_acc(&mut out[0], &g[0], &xs[0]);
        if let Some(p) = P::PURE.get(rank - d + 1).copied().flatten() { let low = &c[block_offset(d - 1)..block_offset(d - 1) + r3]; for i in 0..r3 { out[i][p] += low[i]; } }
        len = r3;
        std::mem::swap(&mut cur, &mut nxt);
        d -= 1;
    }
    res.copy_from_slice(&cur[0]);
    res
}
#[inline(always)] fn t3o(i: usize) -> usize { [0, 1, 2, 4, 6][i] }
#[inline(always)] fn t2o(i: usize) -> usize { [0, 1, 3, 7][i] }
impl Tensor {
    pub fn new(rank: usize) -> Self {
        let level = if rank == 0 { 1 } else { ncoeff_homogeneous(rank - 1) };
        Self { rank, c: vec![C::zero(); ncoeff(rank)], work: vec![C::zero(); 26 * level] }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn eval(&mut self, q: &CV, all: bool) -> C {
        horner(&self.c, self.rank, q, all, &mut self.work)
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn mu2(&mut self, v0: &CV, v1: &CV) -> [C; 2] {
        jet::<jets::Mu, 2>(&self.c, self.rank, &[*v0, *v1, [C::zero(); 4], [C::zero(); 4]], &mut self.work)
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn t3k<P: Jet<L>, const L: usize>(&mut self, k: usize, xv: &[CV; 4], param: C, out: &mut [C]) {
        let j = jet::<P, L>(&self.c, self.rank, xv, &mut self.work);
        for i in 0..=k {
            let o = t3o(i);
            match i / 2 {
                0 => out[o] = j[o],
                1 => { out[o] = j[o] + param * j[o + 1]; out[o + 1] = j[o + 1]; }
                _ => { out[o] = j[o] + param * j[o + 1] + param * param * j[o + 2]; out[o + 1] = j[o + 1] + param * j[o + 2] * 2.; out[o + 2] = j[o + 2]; }
            }
        }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn t3(&mut self, a: &CV, e3: &CV, e4: &CV, param: C, k: usize, out: &mut [C]) {
        let xv = [*e3, *a, *e4, [C::zero(); 4]];
        match k {
            0 => self.t3k::<jets::T3K0, 1>(0, &xv, param, out), 1 => self.t3k::<jets::T3K1, 2>(1, &xv, param, out),
            2 => self.t3k::<jets::T3K2, 4>(2, &xv, param, out), 3 => self.t3k::<jets::T3K3, 6>(3, &xv, param, out),
            _ => self.t3k::<jets::T3K4, 9>(4, &xv, param, out),
        }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn t2k<P: Jet<L>, const L: usize>(&mut self, k: usize, xv: &[CV; 4], p: &[C; 3], out: &mut [C]) {
        let j = jet::<P, L>(&self.c, self.rank, xv, &mut self.work);
        for i in 0..=k {
            let o = t2o(i);
            match i {
                0 => out[o] = j[o],
                1 => { out[o] = j[o]; out[o + 1] = j[o + 1]; }
                2 => { let (c1, cx, cx2, cs) = (j[o], j[o + 1], j[o + 2], j[o + 3]);
                    out[o] = c1 + p[0] * cs; out[o + 1] = cs; out[o + 2] = cx + p[1] * cs; out[o + 3] = cx2 + p[2] * cs; }
                _ => { let (c1, cx, cx2, cx3, cs, cxs) = (j[o], j[o + 1], j[o + 2], j[o + 3], j[o + 4], j[o + 5]);
                    out[o] = c1 + p[0] * cs; out[o + 1] = cs; out[o + 2] = cx + p[1] * cs + p[0] * cxs; out[o + 3] = cxs;
                    out[o + 4] = cx2 + p[2] * cs + p[1] * cxs; out[o + 5] = cx3 + p[2] * cxs; }
            }
        }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn t2(&mut self, a0: &CV, a1: &CV, e3: &CV, e4: &CV, p: &[C; 3], k: usize, out: &mut [C]) {
        let xv = [*e3, *a0, *a1, *e4];
        match k {
            0 => self.t2k::<jets::T2K0, 1>(0, &xv, p, out), 1 => self.t2k::<jets::T2K1, 3>(1, &xv, p, out),
            2 => self.t2k::<jets::T2K2, 7>(2, &xv, p, out), _ => self.t2k::<jets::T2K3, 13>(3, &xv, p, out),
        }
    }
}

// ------------------------------------------------------------------ engine.rs: Laurent divisions
#[inline(always)] fn div_t3<const NT: usize>(num: &mut [C], d0: C, d1: C, d2: [C; 2]) {
    const OFF: [usize; 6] = [0, 1, 2, 4, 6, 9];
    let num = &mut num[..OFF[NT]];
    for i in 0..NT {
        let (size, o) = (1 + i / 2, OFF[i]);
        for j in 0..size { num[o + j] *= d0; }
        if i + 1 < NT {
            for j in 0..size { let v = num[o + j]; num[OFF[i + 1] + j] -= d1 * v; }
            if i + 2 < NT { let o2 = OFF[i + 2]; for j in 0..size { let v = num[o + j]; num[o2 + j] -= d2[0] * v; num[o2 + j + 1] -= d2[1] * v; } }
        }
    }
}
#[inline(always)] fn divide_t3(num: &mut [C], nt: usize, d0: C, d1: C, d2: [C; 2]) {
    match nt { 1 => div_t3::<1>(num, d0, d1, d2), 2 => div_t3::<2>(num, d0, d1, d2), 3 => div_t3::<3>(num, d0, d1, d2), 4 => div_t3::<4>(num, d0, d1, d2), _ => div_t3::<5>(num, d0, d1, d2) }
}
#[inline(always)] fn div_t2<const NT: usize>(num: &mut [C], d0: C, d1: [C; 2], d2: [C; 4]) {
    const OFF: [usize; 5] = [0, 1, 3, 7, 13];
    let num = &mut num[..OFF[NT]];
    for i in 0..NT {
        let (size, o) = (1 + i + i / 2 + i / 3, OFF[i]);
        for j in 0..size { num[o + j] *= d0; }
        if i + 1 < NT {
            let n1 = OFF[i + 1]; let v0 = num[o];
            num[n1] -= d1[0] * v0;
            match i + 1 {
                1 => num[n1 + 1] -= d1[1] * v0,
                2 => { let v1 = num[o + 1]; num[n1 + 2] -= d1[0] * v1; num[n1 + 2] -= d1[1] * v0; num[n1 + 3] -= d1[1] * v1; }
                _ => { let (v1, v2, v3) = (num[o + 1], num[o + 2], num[o + 3]);
                    num[n1 + 1] -= d1[0] * v1; num[n1 + 2] -= d1[0] * v2; num[n1 + 4] -= d1[0] * v3;
                    num[n1 + 2] -= d1[1] * v0; num[n1 + 3] -= d1[1] * v1; num[n1 + 4] -= d1[1] * v2; num[n1 + 5] -= d1[1] * v3; }
            }
            if i + 2 < NT {
                let n2 = OFF[i + 2];
                num[n2] -= d2[0] * v0;
                if i == 0 { num[n2 + 1] -= d2[1] * v0; num[n2 + 2] -= d2[2] * v0; num[n2 + 3] -= d2[3] * v0; }
                else { let v1 = num[o + 1];
                    num[n2 + 1] -= d2[1] * v0; num[n2 + 2] -= d2[2] * v0; num[n2 + 4] -= d2[3] * v0;
                    num[n2 + 2] -= d2[0] * v1; num[n2 + 3] -= d2[1] * v1; num[n2 + 4] -= d2[2] * v1; num[n2 + 5] -= d2[3] * v1; }
            }
        }
    }
}
#[inline(always)] fn divide_t2(num: &mut [C], nt: usize, d0: C, d1: [C; 2], d2: [C; 4]) {
    match nt { 1 => div_t2::<1>(num, d0, d1, d2), 2 => div_t2::<2>(num, d0, d1, d2), 3 => div_t2::<3>(num, d0, d1, d2), _ => div_t2::<4>(num, d0, d1, d2) }
}

// ------------------------------------------------------------------ engine.rs: stages
#[derive(Clone, Copy, Default)] struct Tri { e3: CV, e4: CV, c: [C; 15] }
#[derive(Clone, Copy, Default)] struct Bub { e2: RV, e3: CV, e4: CV, c: [C; 20] }
#[derive(Clone, Copy, Default)] struct Tad { c0: C, c14: C, c15: C, e34: F }
#[derive(Clone, Copy, Default)] struct Uncut { e3k: C, ie3k: C, e4k: C, e1k: C, e2k: F, d1: C, f: C }
#[derive(Default)] struct Batch { args: Vec<C64>, out: Vec<[C64; 3]>, ok: Vec<bool> }

pub struct Engine {
    pub n: usize, pub rank: usize, boxes: Vec<[usize; 4]>, tris: Vec<[usize; 3]>, bubs: Vec<[usize; 2]>, tads: [Basis; 3],
    box_c: Vec<[C; 2]>, tri: Vec<Tri>, bub: Vec<Bub>, tad: Vec<Tad>, vsq: Vec<F>, unc: Vec<Uncut>, m: [Batch; 5],
    /// The master row of every cut and lane, the lanes of each bubble without scale and with rank 3, and scalar copies.
    rows: Vec<[u32; W]>, kinds: Vec<(u32, u32)>, lane_m: Vec<[C64; W]>, lane_s: Vec<[f64; W]>,
}
pub struct Input<'a> { pub v: &'a [RV], pub m: &'a [C], pub mu2: F, pub s: &'a [F] }
const NONE: u32 = u32::MAX;
const FAMILIES: [FastMaster; 5] = [FastMaster::D0, FastMaster::C0, FastMaster::BubbleRank2, FastMaster::BubbleRank3, FastMaster::A0];

impl Engine {
    pub fn new(n: usize, rank: usize) -> Self {
        assert!(rank <= n + 1);
        let (mut b, mut t, mut u) = (vec![], vec![], vec![]);
        for i in 0..n { for j in i + 1..n { u.push([i, j]); for k in j + 1..n { t.push([i, j, k]); for l in k + 1..n { b.push([i, j, k, l]); } } } }
        Self { n, rank, box_c: vec![Default::default(); b.len()], tri: vec![Default::default(); t.len()], bub: vec![Default::default(); u.len()],
            tad: vec![Default::default(); n], boxes: b, tris: t, bubs: u, tads: tadpole_candidates(), vsq: vec![Default::default(); n],
            unc: vec![Default::default(); n], m: Default::default(), rows: vec![], kinds: vec![], lane_m: vec![], lane_s: vec![] }
    }
    fn rmn(&self) -> isize { self.rank as isize - self.n as isize }

    /// Bit l of the answer: lane l succeeded and `results[l]` is its value.
    #[target_feature(enable = "avx2")]
    pub fn evaluate<X: FastMasters + ?Sized>(&mut self, inp: &Input, num: &mut Tensor, masters: &mut X, results: &mut [FastResult; W]) -> Result<u32> {
        let (n, rmn) = (self.n, self.rmn());
        let mut alive = M::splat(true);
        let mut flagged = M::splat(false);
        for i in 0..n { self.vsq[i] = mp2(&inp.v[i]); }
        let (mut vmax, mut mmax) = (F::s(0.), F::s(0.));
        if n >= 4 { for x in inp.v.iter().flatten() { vmax = vmax.max(x.abs()); } for x in inp.m { mmax = mmax.max(x.taxicab()); } }
        let has_tri = n >= 3 && rmn + 3 >= 0;
        if n >= 4 { self.stage_boxes(inp, num, &mut alive, &mut flagged, vmax, mmax); alive &= !flagged; }
        if has_tri && alive.any() { self.stage_triangles(inp, num, &mut alive, vmax); }
        if n >= 2 && rmn + 2 >= 0 && alive.any() { self.stage_bubbles(inp, num, &mut alive, has_tri); }
        if rmn + 1 >= 0 && alive.any() { self.stage_tadpoles(inp, num, &mut alive, has_tri); }
        self.integrate(inp, masters, alive, results)
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn stage_boxes(&mut self, inp: &Input, num: &mut Tensor, alive: &mut M, fallback: &mut M, vmax: F, mmax: F) {
        let (n, v, m) = (self.n, inp.v, inp.m);
        let x1 = self.rank == n + 1;
        for b in 0..self.boxes.len() {
            let p = self.boxes[b]; let [c1, c2, c3, c4] = p;
            let (k0, k1, k3) = (sub(&v[c2], &v[c1]), sub(&v[c3], &v[c2]), sub(&v[c1], &v[c4]));
            *alive &= relative(gram_det(&k3, &k0).abs(), gram_scale(&k3, &k0));
            let e = Basis::from_pair(&k3, &k0);
            let (p4, p3) = (mp_cr(&e.e4, &k1), mp_cr(&e.e3, &k1));
            let vort: CV = array_of(|i| p4 * e.e3[i] - p3 * e.e4[i]);
            let vort2 = mp_cc(&vort, &vort);
            *alive &= absolute(vort2.taxicab()) & relative(p3.taxicab(), dot_scale(&e.e3, &k1)) & relative(p4.taxicab(), dot_scale(&e.e4, &k1));
            let l = box_solutions(&k3, &k0, &k1, &e, m[c1], m[c2], m[c3], m[c4]);
            let q = [sub_cr(&l[0], &v[c1]), sub_cr(&l[1], &v[c1])];
            let mut val = [num.eval(&q[0], true), num.eval(&q[1], true)];
            for s in 0..2 {
                let mut d = C::one();
                let mut bound = F::s(-0.); for z in &q[s] { let t = z.taxicab() + vmax; bound = bound + t * t; }
                let bound = mmax + bound;
                for j in (0..n).filter(|j| !p.contains(j)) {
                    let f = den(&q[s], &v[j], m[j]);
                    *alive &= within(f.taxicab(), bound, *alive, || den_scale(&q[s], &v[j], m[j]));
                    d *= f;
                }
                *alive &= absolute(d.taxicab());
                val[s] = val[s] / d;
            }
            self.box_c[b] = [(val[0] + val[1]) * 0.5, C::zero()];
            if self.rank < n { continue; }
            let bound = 4. * vmax * taxi(&vort);
            let (mut prod, mut sum) = (F::s(1.), F::s(0.));
            if !x1 {
                let o = num.eval(&vort, false);
                let mut d = C::one();
                for j in (0..n).filter(|j| !p.contains(j)) {
                    let f = mp_cr(&vort, &sub(&v[j], &v[c1])) * 2.;
                    *alive &= within(f.taxicab(), bound, *alive, || difference_scale(&vort, &v[j], &v[c1]));
                    let r = 3. * bound / f.taxicab(); prod = prod * r; sum = sum + r;
                    d *= f;
                }
                *alive &= absolute(d.taxicab());
                *fallback |= *alive & !(prod * (1. * sum + 1.)).le(F::s(2f64.powi(53 - 14)));
                self.box_c[b][1] = o / d / (vort2 * vort2);
            } else {
                let mid: CV = array_of(|i| (l[0][i] + l[1][i]) * 0.5 - v[c1][i]);
                let mut o = num.mu2(&vort, &mid);
                let en = |a: &CV| sumf(a.iter().map(|z| z.norm_sqr())).sqrt();
                let vnorm = en(&vort);
                let t = en(&array_of(|i| q[0][i] - mid[i])) / vnorm;
                let mut ex = F::s(0.);
                for j in (0..n).filter(|j| !p.contains(j)) {
                    let kk = sub(&v[j], &v[c1]);
                    let d0 = mp_cr(&vort, &kk) * 2.;
                    *alive &= within(d0.taxicab(), bound, *alive, || difference_scale(&vort, &v[j], &v[c1]));
                    let len = sumf(kk.iter().map(|x| *x * *x)).sqrt();
                    let r = 2. * vnorm * len / d0.abs(); prod = prod * r; sum = sum + r;
                    let d1 = C::real(self.vsq[j] - self.vsq[c1]) - m[j] + m[c1] + mp_cr(&mid, &kk) * 2.;
                    ex = ex + d1.abs() / (d0.abs() * t);
                    o[0] = o[0] / d0; o[1] = o[1] - d1 * o[0]; o[1] = o[1] / d0;
                }
                *fallback |= *alive & !(prod * ex.max(F::s(1.)) * (1. * sum + 1.)).le(F::s(2f64.powi(53 - 14)));
                self.box_c[b][1] = o[1] / (vort2 * vort2);
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn stage_triangles(&mut self, inp: &Input, num: &mut Tensor, alive: &mut M, vmax: F) {
        let (n, v, m, rmn) = (self.n, inp.v, inp.m, self.rmn());
        let x1 = self.rank == n + 1;
        let k = (rmn + 3) as usize; let w = t3_len(k); let nt = k + 1;
        let (lin, quad, cub) = (rmn >= -2, rmn >= -1, rmn >= 0);
        for t in 0..self.tris.len() {
            let p = self.tris[t]; let [c1, c2, c3] = p;
            let (k0, k2) = (sub(&v[c2], &v[c1]), sub(&v[c1], &v[c3]));
            *alive &= relative(gram_det(&k2, &k0).abs(), gram_scale(&k2, &k0));
            let e = Basis::from_pair(&k2, &k0);
            let (y1, y2) = cut_solution(&k2, &k0, &e, m[c1], m[c2], m[c3]);
            let param = m[c1] - y1 * y2 * (2. * e.mp12);
            let amu = sub_cr(&comb2(y1, &e.e1, y2, &e.e2), &v[c1]);
            let e34 = e.mp34();
            let h = 0.5 / e34;
            let (mut a, mut b) = ([C::zero(); 9], [C::zero(); 9]);
            num.t3(&amu, &e.e3, &scale_c(&e.e4, h), param, k, &mut a[..w]);
            num.t3(&amu, &e.e4, &scale_c(&e.e3, h), param, k, &mut b[..w]);
            let inv34 = 1. / e34;
            let vm4 = 4. * vmax;
            let (b3, b4) = (vm4 * taxi(&e.e3), vm4 * taxi(&e.e4));
            for j in (0..n).filter(|j| !p.contains(j)) {
                let pd = sub(&v[j], &v[c1]);
                let (e3p, e4p) = (mp_cr(&e.e3, &pd), mp_cr(&e.e4, &pd));
                let (d0a, d0b) = (e3p * 2., e4p * 2.);
                *alive &= within(d0a.taxicab(), b3, *alive, || difference_scale(&e.e3, &v[j], &v[c1]));
                *alive &= within(d0b.taxicab(), b4, *alive, || difference_scale(&e.e4, &v[j], &v[c1]));
                let d1 = if nt > 1 { mp_cr(&amu, &pd) * 2. + (self.vsq[j] - self.vsq[c1]) - m[j] + m[c1] } else { C::zero() };
                let (d2a, d2b) = if nt > 2 { let (x, y) = (e4p * inv34, e3p * inv34); ([param * x, x], [param * y, y]) } else { ([C::zero(); 2], [C::zero(); 2]) };
                divide_t3(&mut a, nt, d0a.inv(), d1, d2a);
                divide_t3(&mut b, nt, d0b.inv(), d1, d2b);
            }
            let mut c = [C::zero(); 15];
            let (i2, i3) = (inv34 * inv34, inv34 * inv34 * inv34);
            if !x1 {
                let j0 = (rmn + 3) as usize + usize::from(cub); let j0m = if cub { 5 } else { 3 };
                c[0] = (a[j0] + b[j0]) * 0.5;
                if lin { let j = (rmn + 2) as usize; c[4] = a[j] * inv34; c[1] = b[j] * inv34; }
                if quad { let j = (rmn + 1) as usize; c[5] = a[j] * i2; c[2] = b[j] * i2; c[7] = (a[j0m] + b[j0m]) * 0.5; }
                if cub { c[6] = a[0] * i3; c[3] = b[0] * i3; c[9] = a[3] * inv34; c[8] = b[3] * inv34; }
            } else {
                let i4 = i2 * i2;
                c[0] = (a[6] + b[6]) * 0.5; c[4] = a[4] * inv34; c[1] = b[4] * inv34; c[5] = a[2] * i2; c[2] = b[2] * i2;
                c[7] = (a[7] + b[7]) * 0.5; c[6] = a[1] * i3; c[3] = b[1] * i3; c[9] = a[5] * inv34; c[8] = b[5] * inv34;
                c[13] = a[0] * i4; c[12] = b[0] * i4; c[11] = a[3] * i2; c[10] = b[3] * i2; c[14] = (a[8] + b[8]) * 0.5;
            }
            self.tri[t] = Tri { e3: e.e3, e4: e.e4, c };
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn stage_bubbles(&mut self, inp: &Input, num: &mut Tensor, alive: &mut M, has_tri: bool) {
        let (n, v, m, rmn) = (self.n, inp.v, inp.m, self.rmn());
        let x1 = self.rank == n + 1;
        let k = (rmn + 2) as usize; let w = t2_len(k); let nt = k + 1;
        let (lin, quad) = (rmn >= -1, rmn >= 0);
        for b in 0..self.bubs.len() {
            let p = self.bubs[b]; let [c1, c2] = p;
            self.bub[b] = Bub::default();
            let massless = m[c1].is0().all() && m[c2].is0().all();
            let skip = if massless { inp.s[c2 * n + c1].abs().lt(F::s(EPS)) } else { M::splat(false) };
            if skip.all() { continue; }
            let kv = sub(&v[c1], &v[c2]);
            let e = Basis::from_single(&kv);
            let e12 = 2. * e.mp12;
            let (e1k, e2k) = (2. * mp_rr(&e.e1, &kv), 2. * mp_rr(&e.e2, &kv));
            let ie = 1. / e2k;
            let b0 = (-m[c2] + m[c1] + mp2(&kv)) * ie;
            let b1 = -e1k * ie;
            let param = [m[c1], -(b0 * e12), C::real(-b1 * e12)];
            let e1eff: CV = array_of(|i| b0 * e.e2[i] - v[c1][i]);
            let e2eff = cmom(&array_of(|i| e.e1[i] + b1 * e.e2[i]));
            let mut nx = [C::zero(); 13];
            num.t2(&e1eff, &e2eff, &e.e3, &scale_c(&e.e4, 0.5 / e.mp34()), &param, k, &mut nx[..w]);
            let inv34 = 1. / e.mp34(); let es = 0.5 * inv34; let inv12 = 1. / e.mp12;
            let mut pairs = [[C::zero(); 4]; 16];
            let mut c = [C::zero(); 20];
            for orient in 0..2 {
                let (ea, eb, nt) = if orient == 0 { (e.e3, e.e4, nt) } else { (e.e4, e.e3, nt - 1) };
                for j in (0..n).filter(|j| !p.contains(j)) {
                    let pd = sub(&v[j], &v[c1]);
                    let ek = mp_cr(&ea, &pd);
                    *alive &= absolute(ek.taxicab() * 2.) | skip;
                    let e2p = mp_rr(&e.e2, &pd);
                    let e1k = b0 * e2p;
                    let u = Uncut { e3k: ek, ie3k: ek.inv(), e4k: mp_cr(&eb, &pd), e1k, e2k: mp_rr(&e.e1, &pd) + b1 * e2p,
                        d1: (e1k - mp_rr(&v[c1], &pd)) * 2. + (self.vsq[j] - self.vsq[c1]) + (-m[j] + m[c1]), f: mp2(&pd) + (m[c1] - m[j]) };
                    self.unc[j] = u;
                    let d2 = u.e4k * inv34;
                    divide_t2(&mut nx, nt, u.ie3k * 0.5, [u.d1, C::real(2. * u.e2k)], [param[0] * d2, d2, param[1] * d2, param[2] * d2]);
                }
                if has_tri {
                    let ebeff = scale_c(&eb, es);
                    let mut pi = 0;
                    for (t, q) in self.tris.iter().enumerate() {
                        if !(q.contains(&c1) && q.contains(&c2)) { continue; }
                        let unc = q[0] + q[1] + q[2] - c1 - c2;
                        let tr = &self.tri[t]; let u = &self.unc[unc];
                        if orient == 0 {
                            let (x3, x4) = (mp_cr(&tr.e3, &e.e2), mp_cr(&tr.e4, &e.e2));
                            pairs[pi] = [b0 * x3, b0 * x4, mp_cr(&tr.e3, &e.e1) + x3 * b1, mp_cr(&tr.e4, &e.e1) + x4 * b1];
                        }
                        macro_rules! subtract { ($f:ident) => {
                            subs::$f(&mut nx, &tr.e3, &tr.e4, &tr.c, &ea, &ebeff, &param, u.e1k, u.e2k, u.e3k, u.ie3k, u.e4k * es, &pairs[pi], u.f) } }
                        match (rmn, orient) {
                            (-2, 0) => subtract!(bubble_from_triangle_rm2_all), (-1, 0) => subtract!(bubble_from_triangle_rm1_all), (-1, _) => subtract!(bubble_from_triangle_rm1_spurious),
                            (0, 0) => subtract!(bubble_from_triangle_r0_all), (0, _) => subtract!(bubble_from_triangle_r0_spurious),
                            (_, 0) => subtract!(bubble_from_triangle_x1_all), _ => subtract!(bubble_from_triangle_x1_spurious),
                        }
                        pi += 1;
                    }
                }
                if orient == 0 {
                    if !x1 {
                        let j0 = (rmn + 2) as usize + usize::from(quad);
                        c[0] = nx[j0];
                        if lin { c[1] = nx[if quad { 5 } else { 2 }] * inv12; c[5] = nx[(rmn + 1) as usize] * inv34; }
                        if quad { c[9] = nx[4]; c[2] = nx[6] * (inv12 * inv12); c[6] = nx[0] * (inv34 * inv34); c[8] = nx[2] * (inv12 * inv34); }
                    } else {
                        c[0] = nx[7]; c[1] = nx[9] * inv12; c[5] = nx[3] * inv34; c[9] = nx[8]; c[2] = nx[11] * (inv12 * inv12); c[6] = nx[1] * (inv34 * inv34);
                        c[8] = nx[5] * (inv12 * inv34); c[10] = nx[10] * inv12; c[12] = nx[4] * inv34; c[13] = nx[12] * (inv12 * inv12 * inv12);
                        c[15] = nx[0] * (inv34 * inv34 * inv34); c[17] = nx[6] * (inv34 * inv12 * inv12); c[19] = nx[2] * (inv34 * inv34 * inv12);
                    }
                    if !lin || massless { break; }
                    let w2 = t2_len(k - 1);
                    nx = [C::zero(); 13];
                    num.t2(&e1eff, &e2eff, &e.e4, &scale_c(&e.e3, 0.5 / e.mp34()), &param, k - 1, &mut nx[..w2]);
                } else if !x1 {
                    c[3] = nx[(rmn + 1) as usize] * inv34;
                    if quad { c[4] = nx[0] * (inv34 * inv34); c[7] = nx[2] * (inv12 * inv34); }
                } else {
                    c[3] = nx[3] * inv34; c[4] = nx[1] * (inv34 * inv34); c[7] = nx[5] * (inv12 * inv34); c[11] = nx[4] * inv34;
                    c[14] = nx[0] * (inv34 * inv34 * inv34); c[16] = nx[6] * (inv34 * inv12 * inv12); c[18] = nx[2] * (inv34 * inv34 * inv12);
                }
            }
            if skip.any() { for x in &mut c { *x = C::sel(skip, C::zero(), *x); } }
            self.bub[b] = Bub { e2: e.e2, e3: e.e3, e4: e.e4, c };
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn stage_tadpoles(&mut self, inp: &Input, num: &mut Tensor, alive: &mut M, has_tri: bool) {
        let (n, v, m, rmn) = (self.n, inp.v, inp.m, self.rmn());
        let x1 = self.rank == n + 1;
        let k = (rmn + 1) as usize; let w = t3_len(k); let nt = k + 1;
        for a in 0..n {
            if m[a].is0().all() { continue; }
            let ok0 = reference_ok(v, a, &self.tads[0].e1, &self.tads[0].e2);
            let mut e = self.tads[0];
            if !ok0.all() {
                let ok1 = reference_ok(v, a, &self.tads[1].e1, &self.tads[1].e2);
                let pick = |x: F, y: F, z: F| F::sel(ok0, x, F::sel(ok1, y, z));
                let [x, y, z] = self.tads;
                let pc = |x: C, y: C, z: C| C::new(pick(x.re, y.re, z.re), pick(x.im, y.im, z.im));
                e = Basis { e1: array_of(|i| pick(x.e1[i], y.e1[i], z.e1[i])), e2: array_of(|i| pick(x.e2[i], y.e2[i], z.e2[i])),
                    e3: array_of(|i| pc(x.e3[i], y.e3[i], z.e3[i])), e4: array_of(|i| pc(x.e4[i], y.e4[i], z.e4[i])),
                    r1: pick(x.r1, y.r1, z.r1), r2: pick(x.r2, y.r2, z.r2), mp12: pick(x.mp12, y.mp12, z.mp12) };
            }
            let param = m[a];
            let amu: RV = array_of(|i| -v[a][i]);
            let mut data = Tad { e34: -mp_rr(&e.e1, &e.e2), ..Tad::default() };
            for orient in 0..if x1 { 2 } else { 1 } {
                let (ev3, ev4) = if x1 && orient == 0 { (cmom(&e.e1), cmom(&scale(&e.e2, 0.5 / e.mp12))) } else { (e.e3, scale_c(&e.e4, 0.5 / e.mp34())) };
                let mut nx = [C::zero(); 9];
                num.t3(&cmom(&amu), &ev3, &ev4, param, k, &mut nx[..w]);
                for j in (0..n).filter(|&j| j != a) {
                    let pd = sub(&v[j], &v[a]);
                    let ek = mp_cr(&ev3, &pd);
                    *alive &= absolute(ek.taxicab() * 2.);
                    let u = Uncut { e3k: ek, ie3k: ek.inv(), e4k: mp_cr(&ev4, &pd), e1k: C::zero(), e2k: F::s(0.),
                        d1: C::real(2. * mp_rr(&amu, &pd) + (self.vsq[j] - self.vsq[a])) - m[j] + m[a], f: mp2(&pd) + (m[a] - m[j]) };
                    self.unc[j] = u;
                    let d2 = u.e4k * 2.;
                    divide_t3(&mut nx, nt, u.ie3k * 0.5, u.d1, [param * d2, d2]);
                }
                if has_tri { for (t, q) in self.tris.iter().enumerate() {
                    if !q.contains(&a) { continue; }
                    let mut o = q.iter().filter(|&&i| i != a); let (u0, u1) = (*o.next().unwrap(), *o.next().unwrap());
                    let tr = &self.tri[t]; let (k0, k1) = (&self.unc[u0], &self.unc[u1]);
                    if x1 { subs::tadpole_from_triangle_x1(&mut nx, &tr.e3, &tr.e4, &tr.c, &ev3, &ev4, param, k0.e3k, k0.ie3k, k0.e4k, k0.f, k1.e3k, k1.ie3k, k1.e4k, k1.f); }
                    else { tad_tri(&mut nx, tr, &ev3, k0, k1, rmn); }
                } }
                for (b, q) in self.bubs.iter().enumerate() {
                    if !q.contains(&a) { continue; }
                    let u = &self.unc[q[0] + q[1] - a]; let bb = &self.bub[b]; let kbol = sub(&v[q[0]], &v[a]);
                    if x1 { subs::tadpole_from_bubble_x1(&mut nx, &bb.e2, &bb.e3, &bb.e4, &kbol, &bb.c, &ev3, &ev4, param, u.e3k, u.ie3k, u.e4k, u.f); }
                    else { tad_bub(&mut nx, bb, &kbol, &ev3, u, rmn); }
                }
                if !x1 { data.c0 = nx[(1 + rmn) as usize]; }
                else if orient == 0 { data.c0 = nx[2]; data.c14 = nx[3]; }
                else { data.c15 = (nx[3] - data.c14) * (2. / e.mp34()); }
            }
            self.tad[a] = data;
        }
    }

    /// The masters, lane after lane as the scalar engine asks for them, then
    /// their sum with the coefficients. Bit l of the answer: lane l has a value.
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn integrate<X: FastMasters + ?Sized>(&mut self, inp: &Input, masters: &mut X, alive: M, results: &mut [FastResult; W]) -> Result<u32> {
        let (n, v, m, s, rmn) = (self.n, inp.v, inp.m, inp.s, self.rmn());
        let x1 = self.rank == n + 1;
        let live = alive.bits();
        let (nb, nt, nu, na) = (if n >= 4 { self.boxes.len() } else { 0 }, if n >= 3 && rmn + 3 >= 0 { self.tris.len() } else { 0 },
            if n >= 2 && rmn + 2 >= 0 { self.bubs.len() } else { 0 }, if rmn + 1 >= 0 { n } else { 0 });
        // the bubbles that need the integral of rank 3, and those without scale
        let ke = |b: usize, bub: &Bub| { let [i1, i2] = self.bubs[b]; mp_rr(&sub(&v[i2], &v[i1]), &bub.e2) };
        for x in &mut self.m { x.args.clear(); }
        self.rows.clear(); self.rows.resize(nb + nt + nu + na, [NONE; W]);
        self.lane_m.clear(); self.lane_m.extend(m.iter().map(|z| up(*z)));
        self.lane_s.clear(); self.lane_s.extend(s.iter().map(|x| x.lanes()));
        self.kinds.clear();
        for b in 0..nu {
            let [i, j] = self.bubs[b]; let k = ke(b, &self.bub[b]);
            let none = if m[i].is0().all() && m[j].is0().all() { s[j * n + i].abs().lt(F::s(EPS)).bits() } else { 0 };
            let rank3 = if x1 { !(self.bub[b].c[13] * k * k * k).is0().bits() } else { 0 };
            self.kinds.push((none, rank3));
        }
        let mu2 = inp.mu2.lanes();
        for l in (0..W).filter(|l| live >> l & 1 == 1) {
            let sm = |i: usize, j: usize| C64::real(self.lane_s[i * n + j][l]);
            let mm = |i: usize| self.lane_m[i][l];
            let mu = C64::real(mu2[l]);
            let mut row = |item: usize, f: usize, args: &[C64]| {
                self.rows[item][l] = (self.m[f].args.len() / args.len()) as u32;
                self.m[f].args.extend_from_slice(args);
            };
            for (b, &[i, j, k, q]) in self.boxes[..nb].iter().enumerate() { row(b, 0, &[sm(j, i), sm(k, j), sm(q, k), sm(i, q), sm(k, i), sm(q, j), mm(i), mm(j), mm(k), mm(q), mu]); }
            for (t, &[i, j, k]) in self.tris[..nt].iter().enumerate() { row(nb + t, 1, &[sm(j, i), sm(k, j), sm(i, k), mm(i), mm(j), mm(k), mu]); }
            for (b, &[i, j]) in self.bubs[..nu].iter().enumerate() {
                let (none, rank3) = self.kinds[b];
                if none >> l & 1 == 0 { row(nb + nt + b, if rank3 >> l & 1 == 1 { 3 } else { 2 }, &[sm(j, i), mm(i), mm(j), mu]); }
            }
            for i in 0..na { if !mm(i).is_zero() { row(nb + nt + nu + i, 4, &[mm(i), mu]); } }
        }
        for (b, f) in self.m.iter_mut().zip(FAMILIES) {
            let rows = b.args.len() / f.arity();
            b.out.clear(); b.out.resize(rows * f.outputs(), [C64::ZERO; 3]); b.ok.clear(); b.ok.resize(rows, false);
            if rows > 0 { masters.evaluate(f, &b.args, &mut b.out, &mut b.ok)?; }
        }
        // from here on as the scalar engine contracts them
        let mut failed = 0;
        let mut take = |item: usize, batch: &Batch, width: usize, q: usize, lanes: u32| -> [C; 3] {
            let mut g = [[[0.; W]; 2]; 3];
            for l in (0..W).filter(|l| lanes >> l & 1 == 1) {
                let r = self.rows[item][l] as usize;
                if !batch.ok[r] { failed |= 1 << l; }
                for (g, z) in g.iter_mut().zip(&batch.out[r * width + q]) { g[0][l] = z.re; g[1][l] = z.im; }
            }
            g.map(|z| C::new(F::load(z[0]), F::load(z[1])))
        };
        let mut res = [C::zero(); 3]; let mut rat = C::zero();
        for b in 0..nb { let g = take(b, &self.m[0], 1, 0, live); let [c0, c4] = self.box_c[b]; for k in 0..3 { res[k] += c0 * g[k]; } rat += -c4 / 6.; }
        for (t, &[i1, i2, i3]) in self.tris[..nt].iter().enumerate() {
            let g = take(nb + t, &self.m[1], 1, 0, live); let c = &self.tri[t].c;
            for k in 0..3 { res[k] += c[0] * g[k]; }
            if x1 { let (a, b, d) = (s[i2 * n + i1], s[i3 * n + i2], s[i1 * n + i3]); rat += c[7] * 0.5 + c[14] * (C::real(0.25 * (b + a + d)) - m[i1] - m[i2] - m[i3]) / 6.; }
            else { rat += c[7] * 0.5; }
        }
        for (b, &[i1, i2]) in self.bubs[..nu].iter().enumerate() {
            let (none, rank3) = self.kinds[b]; let (on, r3) = (live & !none, live & !none & rank3);
            if on == 0 { continue; }
            let k = s[i2 * n + i1]; let d = &self.bub[b]; let c = &d.c; let ke = ke(b, d); let item = nb + nt + b;
            let mut g = |q: usize| { let mut g = take(item, &self.m[2], 3, q, on & !r3);
                if r3 != 0 { let h = take(item, &self.m[3], 4, q, r3); let r3 = mask(r3); for k in 0..3 { g[k] = C::sel(r3, h[k], g[k]); } } g };
            let (g0, g1, g2) = (g(0), g(1), g(2));
            let g3 = if r3 != 0 { take(item, &self.m[3], 4, 3, r3) } else { [C::zero(); 3] };
            let b06 = -(C::real(k) - (m[i1] + m[i2]) * 3.) / 6.;
            let (c1, c2) = (c[1] * ke, c[2] * ke * ke);
            for j in 0..3 {
                let x = c[0] * g0[j] + c1 * g1[j] + c2 * g2[j];
                let x = if r3 != 0 { C::sel(mask(r3), x + c[13] * ke * ke * ke * g3[j], x) } else { x };
                res[j] = C::sel(mask(on), res[j] + x, res[j]);
            }
            let y = if x1 { b06 * c[9] + (C::real(k) - m[i1] * 2. - m[i2] * 4.) * ke * c[10] / 12. } else { b06 * c[9] };
            rat = C::sel(mask(on), rat + y, rat);
        }
        for i in 0..na { if m[i].is0().all() { continue; }
            let g = take(nb + nt + nu + i, &self.m[4], 1, 0, live); let d = &self.tad[i];
            if x1 { let c0 = d.c0 + m[i] * (d.e34 * 0.25) * d.c15; for k in 0..3 { res[k] += c0 * g[k]; } rat += (d.c14 + d.c15 * (d.e34 * 0.25)) * m[i] * m[i] * 0.5; }
            else { for k in 0..3 { res[k] += d.c0 * g[k]; } }
        }
        let laurent = [res[0] + rat, res[1], res[2]].map(up);
        let (cut, rational) = (up(res[0]), up(rat));
        for l in 0..W {
            results[l] = FastResult { laurent: array_of(|k| laurent[k][l]), cut_constructible: cut[l], rational: rational[l] };
            if !(results[l].laurent.iter().all(|z| z.is_finite()) && rational[l].is_finite()) { failed |= 1 << l; }
        }
        Ok(live & !failed)
    }
}
#[inline(always)] fn up(z: C) -> [C64; W] { let (re, im) = (z.re.lanes(), z.im.lanes()); array_of(|l| C64::new(re[l], im[l])) }
#[inline(always)] fn mask(bits: u32) -> M { M::load(array_of(|l| bits >> l & 1 == 1)) }
#[inline(always)] fn tad_tri(nx: &mut [C], t: &Tri, e3: &CV, k0: &Uncut, k1: &Uncut, rmn: isize) {
    let c = &t.c; let (a, b) = (k0.e3k, k1.e3k);
    let (x3, x4) = (mp_cc(e3, &t.e3), mp_cc(e3, &t.e4)); let (q3, q4) = (x3 * x3, x4 * x4);
    let mut z = c[2] * 2. * a * b * q3 + c[5] * 2. * a * b * q4;
    if rmn >= 0 { let (u3, u4) = (q3 * x3, q4 * x4); z -= (c[3] * u3 + c[6] * u4) * (b * k0.f + a * k1.f); }
    let inv = k0.ie3k * k0.ie3k * (k1.ie3k * k1.ie3k);
    nx[(rmn + 1) as usize] -= z * 0.125 * inv;
}
#[inline(always)] fn tad_bub(nx: &mut [C], t: &Bub, kbol: &RV, e3: &CV, k: &Uncut, rmn: isize) {
    let b = &t.c; let (x2, x3, x4) = (mp_cr(e3, &t.e2), mp_cc(e3, &t.e3), mp_cc(e3, &t.e4)); let e3k = k.e3k;
    let val = if rmn >= 0 {
        let kb = mp_rr(&t.e2, kbol);
        let g = b[2] * x2 * x2 + b[7] * x2 * x3 + b[4] * x3 * x3 + b[8] * x2 * x4 + b[6] * x4 * x4;
        -(g * k.f) + e3k * 2. * (b[1] * x2 + b[3] * x3 + b[5] * x4 + b[2] * 2. * x2 * kb + b[7] * x3 * kb + b[8] * x4 * kb)
    } else { e3k * 2. * (b[1] * x2 + b[3] * x3 + b[5] * x4) };
    nx[(rmn + 1) as usize] -= val * 0.25 * (k.ie3k * k.ie3k);
}
