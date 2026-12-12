// SPDX-License-Identifier: 0BSD

//! The contraction of tensor moments with numerator lanes (the TIR
//! backend's `Σ_α c_α M_α`), shared by the lanes of one kinematic row.
//!
//! Each lane's sums are those of the one-lane loop, bit for bit: its
//! monomials in order, a zero coefficient skipped, `c M` formed as one
//! complex product (`(a x - b y) + i (a y + b x)`, the carrier's) and added
//! slot by slot. The moments are read once per block of lanes. In binary64
//! the products of a block run in the widest vector width the CPU reports
//! (AVX-512F or AVX2, detected at run time, with a portable fallback); no
//! fused multiply-add is used, which would round differently.

use symbolica::domains::float::{Complex, SingleFloat};

/// Laurent slots of one moment.
pub const SLOTS: usize = 4;

/// Lanes a contraction kernel holds in registers at once.
const BLOCK: usize = 8;

/// `Σ_α c_α M_α` in the first `width` slots (at most [`SLOTS`]) of `lanes`
/// lanes sharing `moments`, lane `l`'s coefficients at
/// `coefficients[l * stride..]` (the first `min(moments.len(), stride)` of
/// them are read).
pub fn contract_lanes<T: SingleFloat + 'static>(
    moments: &[[Complex<T>; SLOTS]],
    coefficients: &[Complex<T>],
    stride: usize,
    lanes: usize,
    width: usize,
) -> Vec<Vec<Complex<T>>> {
    assert!(width <= SLOTS, "a contraction of at most {SLOTS} slots");
    let n = moments.len().min(stride);
    assert!(
        lanes == 0 || coefficients.len() >= (lanes - 1) * stride + n,
        "a contraction's coefficients cover its lanes"
    );
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64` (equal type ids): the slices are the same
        // type, reinterpreted with their own lengths.
        let moments = unsafe {
            std::slice::from_raw_parts(moments.as_ptr().cast::<[Complex<f64>; SLOTS]>(), moments.len())
        };
        let coefficients = unsafe {
            std::slice::from_raw_parts(coefficients.as_ptr().cast::<Complex<f64>>(), coefficients.len())
        };
        let sums = contract_f64(moments, coefficients, stride, n, lanes);
        return sums
            .into_iter()
            .map(|sum| {
                sum[..width]
                    .iter()
                    .map(|z| {
                        // `T` is `f64`: a clone through `Any`.
                        let any: &dyn std::any::Any = z;
                        any.downcast_ref::<Complex<T>>()
                            .expect("a binary64 carrier")
                            .clone()
                    })
                    .collect()
            })
            .collect();
    }
    let zero = coefficients
        .first()
        .or(moments.first().map(|m| &m[0]))
        .map(|c| c.re.zero());
    let Some(zero) = zero else {
        return (0..lanes).map(|_| Vec::new()).collect();
    };
    let mut out: Vec<Vec<Complex<T>>> = (0..lanes)
        .map(|_| vec![Complex::new(zero.clone(), zero.clone()); width])
        .collect();
    for block in (0..lanes).step_by(BLOCK) {
        let end = (block + BLOCK).min(lanes);
        for (alpha, m) in moments[..n].iter().enumerate() {
            for (lane, values) in out[block..end].iter_mut().enumerate() {
                let c = &coefficients[(block + lane) * stride + alpha];
                if c.re.is_zero() && c.im.is_zero() {
                    continue;
                }
                for (slot, value) in values.iter_mut().enumerate() {
                    *value += c.clone() * &m[slot];
                }
            }
        }
    }
    out
}

/// Every slot of every lane in binary64, on the widest kernel the CPU
/// reports.
fn contract_f64(
    moments: &[[Complex<f64>; SLOTS]],
    coefficients: &[Complex<f64>],
    stride: usize,
    n: usize,
    lanes: usize,
) -> Vec<[Complex<f64>; SLOTS]> {
    let mut sums = vec![[Complex::new(0.0, 0.0); SLOTS]; lanes];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU reports AVX-512F.
            unsafe { contract_avx512(moments, coefficients, stride, n, &mut sums) };
            return sums;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU reports AVX2.
            unsafe { contract_avx2(moments, coefficients, stride, n, &mut sums) };
            return sums;
        }
    }
    contract_scalar(moments, coefficients, stride, n, &mut sums);
    sums
}

/// The portable binary64 kernel.
fn contract_scalar(
    moments: &[[Complex<f64>; SLOTS]],
    coefficients: &[Complex<f64>],
    stride: usize,
    n: usize,
    sums: &mut [[Complex<f64>; SLOTS]],
) {
    for block in (0..sums.len()).step_by(BLOCK) {
        let end = (block + BLOCK).min(sums.len());
        for (alpha, m) in moments[..n].iter().enumerate() {
            for (lane, values) in sums[block..end].iter_mut().enumerate() {
                let c = coefficients[(block + lane) * stride + alpha];
                if c.re == 0.0 && c.im == 0.0 {
                    continue;
                }
                for (value, m) in values.iter_mut().zip(m) {
                    value.re += c.re * m.re - c.im * m.im;
                    value.im += c.re * m.im + c.im * m.re;
                }
            }
        }
    }
}

/// The AVX2 kernel: two slots per register (`[re, im, re, im]`, `Complex`
/// being `repr(C)`), `c M` as `addsub(a M, b swap(M))` (even: `a x - b y`,
/// odd: `a y + b x`), four lanes' sums in registers per moment load.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn contract_avx2(
    moments: &[[Complex<f64>; SLOTS]],
    coefficients: &[Complex<f64>],
    stride: usize,
    n: usize,
    sums: &mut [[Complex<f64>; SLOTS]],
) {
    use std::arch::x86_64::*;
    const B: usize = 4;
    for block in (0..sums.len()).step_by(B) {
        let width = (sums.len() - block).min(B);
        let mut low = [_mm256_setzero_pd(); B];
        let mut high = [_mm256_setzero_pd(); B];
        for (alpha, m) in moments[..n].iter().enumerate() {
            let pointer = m.as_ptr().cast::<f64>();
            // SAFETY: `m` holds four `repr(C)` complex values, eight f64.
            let (m01, m23) = unsafe { (_mm256_loadu_pd(pointer), _mm256_loadu_pd(pointer.add(4))) };
            let (s01, s23) = (_mm256_permute_pd(m01, 0b0101), _mm256_permute_pd(m23, 0b0101));
            for lane in 0..width {
                let c = coefficients[(block + lane) * stride + alpha];
                if c.re == 0.0 && c.im == 0.0 {
                    continue;
                }
                let (a, b) = (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im));
                let p01 = _mm256_addsub_pd(_mm256_mul_pd(a, m01), _mm256_mul_pd(b, s01));
                let p23 = _mm256_addsub_pd(_mm256_mul_pd(a, m23), _mm256_mul_pd(b, s23));
                low[lane] = _mm256_add_pd(low[lane], p01);
                high[lane] = _mm256_add_pd(high[lane], p23);
            }
        }
        for lane in 0..width {
            let out = sums[block + lane].as_mut_ptr().cast::<f64>();
            // SAFETY: four `repr(C)` complex values, eight f64.
            unsafe {
                _mm256_storeu_pd(out, low[lane]);
                _mm256_storeu_pd(out.add(4), high[lane]);
            }
        }
    }
}

/// The AVX-512 kernel: a moment's four slots in one register, `c M` as
/// `a M ∓ b swap(M)` (even elements subtract, odd ones add), eight lanes'
/// sums in registers per moment load.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn contract_avx512(
    moments: &[[Complex<f64>; SLOTS]],
    coefficients: &[Complex<f64>],
    stride: usize,
    n: usize,
    sums: &mut [[Complex<f64>; SLOTS]],
) {
    use std::arch::x86_64::*;
    for block in (0..sums.len()).step_by(BLOCK) {
        let width = (sums.len() - block).min(BLOCK);
        let mut acc = [_mm512_setzero_pd(); BLOCK];
        for (alpha, m) in moments[..n].iter().enumerate() {
            // SAFETY: `m` holds four `repr(C)` complex values, eight f64.
            let m = unsafe { _mm512_loadu_pd(m.as_ptr().cast::<f64>()) };
            let swapped = _mm512_permute_pd(m, 0b0101_0101);
            for lane in 0..width {
                let c = coefficients[(block + lane) * stride + alpha];
                if c.re == 0.0 && c.im == 0.0 {
                    continue;
                }
                let p = _mm512_mul_pd(_mm512_set1_pd(c.re), m);
                let q = _mm512_mul_pd(_mm512_set1_pd(c.im), swapped);
                let product = _mm512_mask_add_pd(_mm512_sub_pd(p, q), 0b1010_1010, p, q);
                acc[lane] = _mm512_add_pd(acc[lane], product);
            }
        }
        for lane in 0..width {
            // SAFETY: four `repr(C)` complex values, eight f64.
            unsafe { _mm512_storeu_pd(sums[block + lane].as_mut_ptr().cast::<f64>(), acc[lane]) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbolica::domains::float::DoubleFloat;

    /// The one-lane loop the kernels must reproduce bit for bit.
    fn reference<T: SingleFloat>(
        moments: &[[Complex<T>; SLOTS]],
        c: &[Complex<T>],
        width: usize,
        zero: &T,
    ) -> Vec<Complex<T>> {
        let mut out = vec![Complex::new(zero.clone(), zero.clone()); width];
        for (m, c) in moments.iter().zip(c) {
            if c.re.is_zero() && c.im.is_zero() {
                continue;
            }
            for (slot, value) in out.iter_mut().enumerate() {
                *value += c.clone() * &m[slot];
            }
        }
        out
    }

    fn sample(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = *seed >> 11;
        match r % 9 {
            0 => 0.0,
            1 => -0.0,
            _ => ((r >> 4) % 100_000) as f64 / 777.0 - 64.0,
        }
    }

    fn bits(values: &[Vec<Complex<f64>>]) -> Vec<u64> {
        values
            .iter()
            .flatten()
            .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
            .collect()
    }

    /// Every kernel (AVX-512, AVX2 where the CPU has them, the portable
    /// one) gives the one-lane loop's bits, at every lane count and width,
    /// with zero, signed-zero, real and non-finite coefficients and moments.
    #[test]
    fn binary64_kernels_are_bitwise_the_one_lane_loop() {
        let mut seed = 3;
        for (n, stride, lanes) in [(1, 1, 1), (15, 15, 3), (35, 70, 9), (70, 70, 17), (5, 8, 0)] {
            let mut moments: Vec<[Complex<f64>; SLOTS]> = (0..n)
                .map(|_| std::array::from_fn(|_| Complex::new(sample(&mut seed), sample(&mut seed))))
                .collect();
            let mut coefficients: Vec<Complex<f64>> = (0..lanes.max(1) * stride)
                .map(|_| Complex::new(sample(&mut seed), sample(&mut seed)))
                .collect();
            if n > 3 {
                moments[2][1].im = f64::INFINITY;
                moments[3][0].re = f64::NAN;
                coefficients[3] = Complex::new(0.0, -0.0);
                coefficients[2] = Complex::new(1.5, 0.0);
            }
            for width in 1..=SLOTS {
                let expected: Vec<Vec<Complex<f64>>> = (0..lanes)
                    .map(|l| {
                        let c = &coefficients[l * stride..l * stride + n.min(stride)];
                        reference(&moments, c, width, &0.0)
                    })
                    .collect();
                let got = contract_lanes(&moments, &coefficients, stride, lanes, width);
                assert_eq!(bits(&got), bits(&expected), "n {n} lanes {lanes} width {width}");
                let mut sums = vec![[Complex::new(0.0, 0.0); SLOTS]; lanes];
                contract_scalar(&moments, &coefficients, stride, n.min(stride), &mut sums);
                let scalar: Vec<Vec<Complex<f64>>> =
                    sums.iter().map(|s| s[..width].to_vec()).collect();
                assert_eq!(bits(&scalar), bits(&expected));
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") {
                        let mut sums = vec![[Complex::new(0.0, 0.0); SLOTS]; lanes];
                        // SAFETY: the CPU reports AVX2.
                        unsafe {
                            contract_avx2(&moments, &coefficients, stride, n.min(stride), &mut sums)
                        };
                        let got: Vec<Vec<Complex<f64>>> =
                            sums.iter().map(|s| s[..width].to_vec()).collect();
                        assert_eq!(bits(&got), bits(&expected), "AVX2");
                    }
                    if std::arch::is_x86_feature_detected!("avx512f") {
                        let mut sums = vec![[Complex::new(0.0, 0.0); SLOTS]; lanes];
                        // SAFETY: the CPU reports AVX-512F.
                        unsafe {
                            contract_avx512(&moments, &coefficients, stride, n.min(stride), &mut sums)
                        };
                        let got: Vec<Vec<Complex<f64>>> =
                            sums.iter().map(|s| s[..width].to_vec()).collect();
                        assert_eq!(bits(&got), bits(&expected), "AVX-512");
                    }
                }
            }
        }
    }

    /// The generic (double-double) path is the one-lane loop's values.
    #[test]
    fn extended_carriers_are_the_one_lane_loop() {
        let mut seed = 11;
        let d = |x: f64| DoubleFloat::from(x);
        let (n, lanes) = (10, 5);
        let moments: Vec<[Complex<DoubleFloat>; SLOTS]> = (0..n)
            .map(|_| std::array::from_fn(|_| Complex::new(d(sample(&mut seed)), d(sample(&mut seed)))))
            .collect();
        let coefficients: Vec<Complex<DoubleFloat>> = (0..lanes * n)
            .map(|_| Complex::new(d(sample(&mut seed)), d(sample(&mut seed))))
            .collect();
        let got = contract_lanes(&moments, &coefficients, n, lanes, 3);
        for (l, got) in got.iter().enumerate() {
            let expected = reference(&moments, &coefficients[l * n..(l + 1) * n], 3, &d(0.0));
            assert_eq!(format!("{got:?}"), format!("{expected:?}"));
        }
    }
}
