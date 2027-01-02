//! Reductions with one integral per vector lane.
//!
//! NinjaRS reduces the numerators of a batch one after the other, in scalar
//! code except for the numerator's tensor. `LaneEngine` runs the whole
//! reduction, but for the master integrals, on four integrals at a time, with
//! the bits of the scalar code. It needs AVX2, found at run time; elsewhere, and
//! for the integrals it does not finish, the caller keeps NinjaRS's own engine.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[rustfmt::skip]
mod engine;
#[rustfmt::skip]
mod jets;
#[rustfmt::skip]
mod math;
#[rustfmt::skip]
mod subs;
#[cfg(test)]
mod tests;

use engine::{Engine, Input, Tensor};
use math::{C, F, RV, array_of};
use ninjars::Result;
use ninjars::fast::{C64, FastMasters, FastResult, FastStatus};

pub const LANES: usize = math::W;

/// Integrals of n lines and one rank; every buffer is integral after integral.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    pub coeff: &'a [C64],
    pub s: &'a [f64],
    pub p: &'a [f64],
    pub m: &'a [C64],
    pub mu2: &'a [f64],
}

pub struct LaneEngine {
    engine: Engine,
    tensor: Tensor,
    shifts: Vec<RV>,
    masses: Vec<C>,
    s: Vec<F>,
}

/// Lane l of a value is element l of `at`.
#[inline(always)]
fn wide(at: impl Fn(usize) -> f64) -> F {
    F::load(array_of(at))
}
#[inline(always)]
fn wide_c(at: impl Fn(usize) -> C64) -> C {
    C::new(wide(|l| at(l).re), wide(|l| at(l).im))
}

/// The massless lines of an integral: the integrals of a vector have the same.
fn massless(m: &[C64]) -> u32 {
    m.iter().enumerate().fold(0, |k, (i, z)| k | (z.is_zero() as u32) << i)
}

impl LaneEngine {
    /// None without the vector instructions, beyond rank n+1 or 32 lines.
    pub fn new(n: usize, rank: usize) -> Option<Self> {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return None;
        }
        // SAFETY: AVX2 was found
        (rank <= n + 1 && n <= 32).then(|| unsafe { Self::build(n, rank) })
    }

    #[target_feature(enable = "avx2")]
    unsafe fn build(n: usize, rank: usize) -> Self {
        Self {
            engine: Engine::new(n, rank),
            tensor: Tensor::new(rank),
            shifts: vec![Default::default(); n],
            masses: vec![Default::default(); n],
            s: vec![Default::default(); n * n],
        }
    }

    /// Reduce a batch in vectors of integrals with the same massless lines.
    /// The answer lists the integrals left to the scalar engine: alone in
    /// their vector, or not finished by it, for instance because a stability
    /// test failed. The others have their value and status.
    pub fn reduce<X: FastMasters + ?Sized>(
        &mut self,
        batch: &Batch,
        masters: &mut X,
        results: &mut [FastResult],
        statuses: &mut [FastStatus],
    ) -> Result<Vec<usize>> {
        let n = self.shifts.len();
        let kinds = batch.m.chunks_exact(n).map(massless);
        let mut order: Vec<(u32, usize)> = kinds.zip(0..).collect();
        order.sort_unstable();
        let mut left = vec![];
        for same in order.chunk_by(|a, b| a.0 == b.0) {
            for group in same.chunks(LANES) {
                if group.len() == 1 {
                    left.push(group[0].1);
                    continue;
                }
                // the last integral fills the lanes left over
                let at = std::array::from_fn(|l| group[l.min(group.len() - 1)].1);
                let (done, values) = self.evaluate(batch, &at, masters)?;
                for l in 0..group.len() {
                    if done >> l & 1 == 1 {
                        results[at[l]] = values[l];
                        statuses[at[l]] = FastStatus::Success;
                    } else {
                        left.push(at[l]);
                    }
                }
            }
        }
        Ok(left)
    }

    /// Reduce the integrals `at` of a batch, which have the same massless
    /// lines. Bit l of the answer is set if lane l has its value.
    fn evaluate<X: FastMasters + ?Sized>(
        &mut self,
        batch: &Batch,
        at: &[usize; LANES],
        masters: &mut X,
    ) -> Result<(u32, [FastResult; LANES])> {
        // SAFETY: `new` found AVX2
        unsafe { self.run(batch, at, masters) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn run<X: FastMasters + ?Sized>(
        &mut self,
        batch: &Batch,
        at: &[usize; LANES],
        masters: &mut X,
    ) -> Result<(u32, [FastResult; LANES])> {
        let (n, count) = (self.shifts.len(), self.tensor.c.len());
        for (i, z) in self.tensor.c.iter_mut().enumerate() {
            *z = wide_c(|l| batch.coeff[at[l] * count + i]);
        }
        for i in 0..n {
            self.shifts[i] = array_of(|k| wide(|l| batch.p[(at[l] * n + i) * 4 + k]));
            self.masses[i] = wide_c(|l| batch.m[at[l] * n + i]);
        }
        for (i, x) in self.s.iter_mut().enumerate() {
            *x = wide(|l| batch.s[at[l] * n * n + i]);
        }
        let mu2 = wide(|l| batch.mu2[at[l]]);
        let input = Input { v: &self.shifts, m: &self.masses, mu2, s: &self.s };
        let mut values = [FastResult::default(); LANES];
        let done = self.engine.evaluate(&input, &mut self.tensor, masters, &mut values)?;
        Ok((done, values))
    }
}
