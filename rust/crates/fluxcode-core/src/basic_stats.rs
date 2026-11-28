// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Basic numerical and summary-statistics kernels used by the encoder and escape routines.
//!
//! Uses `f64::algebraic_add` / `f64::algebraic_mul` on floating-point reductions matching the
//! Numba `fastmath` kernels in `fluxcode/_basic_stats.py` so LLVM auto-vectorizes them while
//! preserving `NaN`/`Inf` propagation for finiteness checks.

use crate::extreme_magnitudes::mean_by_division;

/// Number of interleaved histogram chains used to avoid store-to-load stalls.
pub const NUM_HIST_CHAINS: usize = 4;

/// Bit-length classes (`0..=16`) for zigzag-encoded `u16` residuals.
pub const NUM_BIT_LENGTH_BINS: usize = 17;

/// Bitmask for 16-bit unsigned integers (`65535`).
pub const UINT16_MASK: i32 = 0xFFFF;

/// Computes the minimum and maximum of a non-empty slice of finite float64 values.
///
/// Precondition: `!samples.is_empty()` and every element is finite.
#[inline]
pub fn min_max(samples: &[f64]) -> (f64, f64) {
    // Unroll across four independent chains to expose instruction-level parallelism.
    let first = samples[0];
    let (mut min0, mut min1, mut min2, mut min3) = (first, first, first, first);
    let (mut max0, mut max1, mut max2, mut max3) = (first, first, first, first);

    let (chunks, remainder) = samples.as_chunks::<4>();
    for chunk in chunks {
        min0 = min0.min(chunk[0]);
        min1 = min1.min(chunk[1]);
        min2 = min2.min(chunk[2]);
        min3 = min3.min(chunk[3]);
        max0 = max0.max(chunk[0]);
        max1 = max1.max(chunk[1]);
        max2 = max2.max(chunk[2]);
        max3 = max3.max(chunk[3]);
    }
    for &val in remainder {
        min0 = min0.min(val);
        max0 = max0.max(val);
    }
    let final_min = min0.min(min1).min(min2.min(min3));
    let final_max = max0.max(max1).max(max2.max(max3));
    (final_min, final_max)
}

/// Computes the sum of `samples` with algebraic reassociation enabled for SIMD reduction.
///
/// Preserves `NaN`/`±inf` propagation so `!sum(samples).is_finite()` reliably detects either a
/// non-finite sample or float64 overflow.
#[inline]
pub fn sum(samples: &[f64]) -> f64 {
    let mut accum = 0.0f64;
    for &sample in samples {
        accum = accum.algebraic_add(sample);
    }
    accum
}

/// Computes block minimum, maximum, mean, and detects any non-finite sample.
///
/// Returns `(min_val, max_val, mean_val, bad_index)` where `bad_index` is `None` if all samples
/// are finite, or `Some(idx)` for the index of the first non-finite sample (with zeros for the
/// stats).
///
/// Precondition: `!samples.is_empty()`.
pub fn block_stats(samples: &[f64]) -> (f64, f64, f64, Option<usize>) {
    // Use the sum as a fast finite check: if the sum is finite, all samples are finite;
    // otherwise scan for a non-finite sample and fall back to overflow-safe division.
    let num_samples = samples.len();
    let total_sum = sum(samples);
    if !total_sum.is_finite() {
        for (sample_idx, &sample) in samples.iter().enumerate() {
            if !sample.is_finite() {
                return (0.0, 0.0, 0.0, Some(sample_idx));
            }
        }
        let (min_val, max_val) = min_max(samples);
        return (
            min_val,
            max_val,
            mean_by_division(samples, num_samples),
            None,
        );
    }
    let (min_val, max_val) = min_max(samples);
    (min_val, max_val, total_sum / (num_samples as f64), None)
}

/// Computes the sum of squared deviations `(samples[i] - mean)^2` over all samples.
///
/// Uses algebraic floating-point operations so LLVM vectorizes the clean-block variance check.
#[inline]
pub fn sum_squares(samples: &[f64], mean: f64) -> f64 {
    let mut total = 0.0f64;
    for &sample in samples {
        let dev = sample.algebraic_sub(mean);
        total = total.algebraic_add(dev.algebraic_mul(dev));
    }
    total
}

/// Estimates compressed bits per sample from residual bit-length class entropy.
///
/// Histograms zigzag-encoded `u16` residual bit lengths (`0..=16`) across `NUM_HIST_CHAINS`
/// interleaved tables to avoid store-to-load forwarding stalls on runs of equal bit lengths.
pub fn estimate_residual_bits(residuals: &[i16]) -> f64 {
    let num_samples = residuals.len();
    if num_samples == 0 {
        return 0.0;
    }
    let mut hist = [[0u64; NUM_BIT_LENGTH_BINS]; NUM_HIST_CHAINS];
    for (sample_idx, &residual) in residuals.iter().enumerate() {
        let r = i32::from(residual);
        let zigzag = (((r << 1) ^ (r >> 15)) & UINT16_MASK) as u32;
        let bit_length = (32 - zigzag.leading_zeros()) as usize;
        hist[sample_idx & (NUM_HIST_CHAINS - 1)][bit_length] += 1;
    }
    let inv_n = 1.0 / (num_samples as f64);
    let mut total_entropy_bits = 0.0;
    for (length_bin, ((&c0, &c1), (&c2, &c3))) in hist[0]
        .iter()
        .zip(hist[1].iter())
        .zip(hist[2].iter().zip(hist[3].iter()))
        .enumerate()
    {
        let bin_count = c0 + c1 + c2 + c3;
        if bin_count > 0 {
            let prob = (bin_count as f64) * inv_n;
            let payload_bits = length_bin.saturating_sub(1) as f64;
            total_entropy_bits += prob * (payload_bits - prob.log2());
        }
    }
    total_entropy_bits
}

/// Computes the fraction of residuals equal to zero in `[0.0, 1.0]`.
#[inline]
pub fn zero_residual_fraction(residuals: &[i16]) -> f64 {
    let zeros = residuals.iter().filter(|&&r| r == 0).count();
    (zeros as f64) / (residuals.len().max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_stats_handles_finite_nonfinite_and_overflow() {
        let (lo, hi, mean, bad) = block_stats(&[1.0, 3.0, 2.0, 4.0, 5.0]);
        assert_eq!((lo, hi, mean, bad), (1.0, 5.0, 3.0, None));

        let (_, _, _, bad) = block_stats(&[1.0, f64::NAN, 3.0]);
        assert_eq!(bad, Some(1));

        let big = [f64::MAX * 0.75; 4];
        let (lo, hi, mean, bad) = block_stats(&big);
        assert_eq!(bad, None);
        assert_eq!(lo, f64::MAX * 0.75);
        assert_eq!(hi, f64::MAX * 0.75);
        assert!(mean.is_finite());
    }

    #[test]
    fn residual_bits_and_zero_fraction() {
        assert_eq!(estimate_residual_bits(&[0, 0, 0, 0]), 0.0);
        assert_eq!(zero_residual_fraction(&[0, 1, 0, -1]), 0.5);
        assert_eq!(zero_residual_fraction(&[]), 0.0);
        let bits = estimate_residual_bits(&[0, 1, -1, 2, -2, 3, -3, 4]);
        assert!(bits > 0.0 && bits < 16.0);
    }
}
