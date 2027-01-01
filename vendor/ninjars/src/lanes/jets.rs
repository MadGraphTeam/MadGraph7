//! The truncated jets of the numerator, one integral per lane: NinjaRS's
//! crates/ninjars/src/fast/tensor_jets.rs with vector types.
//! Written by tools/generate_lanes.py; do not edit by hand.
#![allow(clippy::all)]
use super::math::C;

/// Truncated jet algebra of one expansion kind (see `tensor.rs`).
pub trait Jet<const L: usize> {
    /// Component of the pure power `u^k`, if kept.
    const PURE: [Option<usize>; 5];
    /// `out = c x` for a scalar (`u^0`) input.
    fn first_set(out: &mut [C; L], c: C, x: &[C; 4]);
    /// `out += c x` for a scalar (`u^0`) input.
    fn first_acc(out: &mut [C; L], c: C, x: &[C; 4]);
    /// `out = g x` (truncated).
    fn mul_set(out: &mut [C; L], g: &[C; L], x: &[C; 4]);
    /// `out += g x` (truncated).
    fn mul_acc(out: &mut [C; L], g: &[C; L], x: &[C; 4]);
}

pub struct T3K0;

impl Jet<1> for T3K0 {
    const PURE: [Option<usize>; 5] = [Some(0), None, None, None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 1], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 1], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 1], g: &[C; 1], x: &[C; 4]) {
        out[0] = g[0] * x[0];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 1], g: &[C; 1], x: &[C; 4]) {
        out[0] += g[0] * x[0];
    }
}

pub struct T3K1;

impl Jet<2> for T3K1 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), None, None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 2], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 2], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 2], g: &[C; 2], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 2], g: &[C; 2], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
    }
}

pub struct T3K2;

impl Jet<4> for T3K2 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), Some(2), None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 4], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
        out[3] = c * x[2];
        out[2] = C::zero();
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 4], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
        out[3] += c * x[2];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 4], g: &[C; 4], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] = g[2] * x[0];
        out[2] += g[1] * x[1];
        out[3] = g[3] * x[0];
        out[3] += g[0] * x[2];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 4], g: &[C; 4], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] += g[2] * x[0];
        out[2] += g[1] * x[1];
        out[3] += g[3] * x[0];
        out[3] += g[0] * x[2];
    }
}

pub struct T3K3;

impl Jet<6> for T3K3 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), Some(2), Some(4), None];

    #[inline(always)]
    fn first_set(out: &mut [C; 6], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
        out[3] = c * x[2];
        out[2] = C::zero();
        out[4] = C::zero();
        out[5] = C::zero();
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 6], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
        out[3] += c * x[2];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 6], g: &[C; 6], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] = g[2] * x[0];
        out[2] += g[1] * x[1];
        out[3] = g[3] * x[0];
        out[3] += g[0] * x[2];
        out[4] = g[4] * x[0];
        out[4] += g[2] * x[1];
        out[5] = g[5] * x[0];
        out[5] += g[3] * x[1];
        out[5] += g[1] * x[2];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 6], g: &[C; 6], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] += g[2] * x[0];
        out[2] += g[1] * x[1];
        out[3] += g[3] * x[0];
        out[3] += g[0] * x[2];
        out[4] += g[4] * x[0];
        out[4] += g[2] * x[1];
        out[5] += g[5] * x[0];
        out[5] += g[3] * x[1];
        out[5] += g[1] * x[2];
    }
}

pub struct T3K4;

impl Jet<9> for T3K4 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), Some(2), Some(4), Some(6)];

    #[inline(always)]
    fn first_set(out: &mut [C; 9], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
        out[3] = c * x[2];
        out[2] = C::zero();
        out[4] = C::zero();
        out[5] = C::zero();
        out[6] = C::zero();
        out[7] = C::zero();
        out[8] = C::zero();
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 9], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
        out[3] += c * x[2];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 9], g: &[C; 9], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] = g[2] * x[0];
        out[2] += g[1] * x[1];
        out[3] = g[3] * x[0];
        out[3] += g[0] * x[2];
        out[4] = g[4] * x[0];
        out[4] += g[2] * x[1];
        out[5] = g[5] * x[0];
        out[5] += g[3] * x[1];
        out[5] += g[1] * x[2];
        out[6] = g[6] * x[0];
        out[6] += g[4] * x[1];
        out[7] = g[7] * x[0];
        out[7] += g[5] * x[1];
        out[7] += g[2] * x[2];
        out[8] = g[8] * x[0];
        out[8] += g[3] * x[2];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 9], g: &[C; 9], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] += g[2] * x[0];
        out[2] += g[1] * x[1];
        out[3] += g[3] * x[0];
        out[3] += g[0] * x[2];
        out[4] += g[4] * x[0];
        out[4] += g[2] * x[1];
        out[5] += g[5] * x[0];
        out[5] += g[3] * x[1];
        out[5] += g[1] * x[2];
        out[6] += g[6] * x[0];
        out[6] += g[4] * x[1];
        out[7] += g[7] * x[0];
        out[7] += g[5] * x[1];
        out[7] += g[2] * x[2];
        out[8] += g[8] * x[0];
        out[8] += g[3] * x[2];
    }
}

pub struct T2K0;

impl Jet<1> for T2K0 {
    const PURE: [Option<usize>; 5] = [Some(0), None, None, None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 1], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 1], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 1], g: &[C; 1], x: &[C; 4]) {
        out[0] = g[0] * x[0];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 1], g: &[C; 1], x: &[C; 4]) {
        out[0] += g[0] * x[0];
    }
}

pub struct T2K1;

impl Jet<3> for T2K1 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), None, None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 3], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
        out[2] = c * x[2];
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 3], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
        out[2] += c * x[2];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 3], g: &[C; 3], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] = g[2] * x[0];
        out[2] += g[0] * x[2];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 3], g: &[C; 3], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] += g[2] * x[0];
        out[2] += g[0] * x[2];
    }
}

pub struct T2K2;

impl Jet<7> for T2K2 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), Some(3), None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 7], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
        out[2] = c * x[2];
        out[6] = c * x[3];
        out[3] = C::zero();
        out[4] = C::zero();
        out[5] = C::zero();
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 7], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
        out[2] += c * x[2];
        out[6] += c * x[3];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 7], g: &[C; 7], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] = g[2] * x[0];
        out[2] += g[0] * x[2];
        out[3] = g[3] * x[0];
        out[3] += g[1] * x[1];
        out[4] = g[4] * x[0];
        out[4] += g[2] * x[1];
        out[4] += g[1] * x[2];
        out[5] = g[5] * x[0];
        out[5] += g[2] * x[2];
        out[6] = g[6] * x[0];
        out[6] += g[0] * x[3];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 7], g: &[C; 7], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] += g[2] * x[0];
        out[2] += g[0] * x[2];
        out[3] += g[3] * x[0];
        out[3] += g[1] * x[1];
        out[4] += g[4] * x[0];
        out[4] += g[2] * x[1];
        out[4] += g[1] * x[2];
        out[5] += g[5] * x[0];
        out[5] += g[2] * x[2];
        out[6] += g[6] * x[0];
        out[6] += g[0] * x[3];
    }
}

pub struct T2K3;

impl Jet<13> for T2K3 {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), Some(3), Some(7), None];

    #[inline(always)]
    fn first_set(out: &mut [C; 13], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
        out[2] = c * x[2];
        out[6] = c * x[3];
        out[3] = C::zero();
        out[4] = C::zero();
        out[5] = C::zero();
        out[7] = C::zero();
        out[8] = C::zero();
        out[9] = C::zero();
        out[10] = C::zero();
        out[11] = C::zero();
        out[12] = C::zero();
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 13], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
        out[2] += c * x[2];
        out[6] += c * x[3];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 13], g: &[C; 13], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] = g[2] * x[0];
        out[2] += g[0] * x[2];
        out[3] = g[3] * x[0];
        out[3] += g[1] * x[1];
        out[4] = g[4] * x[0];
        out[4] += g[2] * x[1];
        out[4] += g[1] * x[2];
        out[5] = g[5] * x[0];
        out[5] += g[2] * x[2];
        out[6] = g[6] * x[0];
        out[6] += g[0] * x[3];
        out[7] = g[7] * x[0];
        out[7] += g[3] * x[1];
        out[8] = g[8] * x[0];
        out[8] += g[4] * x[1];
        out[8] += g[3] * x[2];
        out[9] = g[9] * x[0];
        out[9] += g[5] * x[1];
        out[9] += g[4] * x[2];
        out[10] = g[10] * x[0];
        out[10] += g[5] * x[2];
        out[11] = g[11] * x[0];
        out[11] += g[6] * x[1];
        out[11] += g[1] * x[3];
        out[12] = g[12] * x[0];
        out[12] += g[6] * x[2];
        out[12] += g[2] * x[3];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 13], g: &[C; 13], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
        out[2] += g[2] * x[0];
        out[2] += g[0] * x[2];
        out[3] += g[3] * x[0];
        out[3] += g[1] * x[1];
        out[4] += g[4] * x[0];
        out[4] += g[2] * x[1];
        out[4] += g[1] * x[2];
        out[5] += g[5] * x[0];
        out[5] += g[2] * x[2];
        out[6] += g[6] * x[0];
        out[6] += g[0] * x[3];
        out[7] += g[7] * x[0];
        out[7] += g[3] * x[1];
        out[8] += g[8] * x[0];
        out[8] += g[4] * x[1];
        out[8] += g[3] * x[2];
        out[9] += g[9] * x[0];
        out[9] += g[5] * x[1];
        out[9] += g[4] * x[2];
        out[10] += g[10] * x[0];
        out[10] += g[5] * x[2];
        out[11] += g[11] * x[0];
        out[11] += g[6] * x[1];
        out[11] += g[1] * x[3];
        out[12] += g[12] * x[0];
        out[12] += g[6] * x[2];
        out[12] += g[2] * x[3];
    }
}

pub struct Mu;

impl Jet<2> for Mu {
    const PURE: [Option<usize>; 5] = [Some(0), Some(1), None, None, None];

    #[inline(always)]
    fn first_set(out: &mut [C; 2], c: C, x: &[C; 4]) {
        out[0] = c * x[0];
        out[1] = c * x[1];
    }

    #[inline(always)]
    fn first_acc(out: &mut [C; 2], c: C, x: &[C; 4]) {
        out[0] += c * x[0];
        out[1] += c * x[1];
    }

    #[inline(always)]
    fn mul_set(out: &mut [C; 2], g: &[C; 2], x: &[C; 4]) {
        out[0] = g[0] * x[0];
        out[1] = g[1] * x[0];
        out[1] += g[0] * x[1];
    }

    #[inline(always)]
    fn mul_acc(out: &mut [C; 2], g: &[C; 2], x: &[C; 4]) {
        out[0] += g[0] * x[0];
        out[1] += g[1] * x[0];
        out[1] += g[0] * x[1];
    }
}
