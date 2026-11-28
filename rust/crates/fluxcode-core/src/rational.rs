// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Scaled quantization grids: index GCD reduction and rational step search.
//!
//! A scaled block reconstructs values as `(K0 + N * q) * B^p / D` with base `B` in `{2, 10}`.
//! The encoder discovers `N` and `D` independently per block via two mechanisms:
//!
//! - **Index GCD** (`index_gcd`, `divide_indices_in_place`): divides out any common factor `N > 1`
//!   already present in a block's binary or decimal grid indices (`D = 1`).
//! - **Rational step search** (`fit_rational_step`, `detect_rational_grid`): estimates a coarser
//!   step `S` via approximate Euclidean GCD on sample differences, refines `S` by least squares,
//!   finds the simplest rational `N / D` within `S`'s uncertainty via continued fractions, and
//!   verifies every sample against the candidate grid.
//!
//! All floating-point operations in this module use strict IEEE-754 arithmetic to match the
//! Python reference exactly.

use crate::extreme_magnitudes::pow2_exact;
use crate::format::{
    scale_valid, INDEX_LIMIT, P_MIN, SCALED_E_MAX, SCALED_E_MIN, SCALED_P_MAX, SCALE_MASK,
};

/// Leading sample count used for GCD fast-path checks, step seeding, and spot-check windows.
pub const PREFIX_LEN: usize = 64;

/// Maximum divisor tried when splitting the prefix seed step (handles shared prefix factors).
pub const MAX_SPLIT: usize = 16;

/// Largest positive decimal exponent `p` folded into `N` (`10^5 > 65535`).
pub const MAX_DECIMAL_FOLD: i16 = 4;

/// Maximum unsigned 16-bit grid offset `q` representable in a block.
pub const MAX_Q: i64 = 0xFFFF;

/// Result of a successful rational grid detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RationalGrid {
    /// `true` for base 10 (`grid_exp <= 0`), `false` for base 2.
    pub decimal: bool,
    /// Decimal exponent `p` or binary exponent `e`.
    pub grid_exp: i16,
    /// Numerator `N` in `1..=65535`.
    pub scale_num: u32,
    /// Denominator `D` in `1..=65535`.
    pub scale_den: u32,
    /// Integer fine-grid anchor index `K0` with `|K0| < INDEX_LIMIT`.
    pub anchor_index: i64,
}

/// Computes the greatest common divisor of two non-negative `i64` values via Euclid's algorithm.
#[inline(always)]
fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes the greatest common divisor of a block's non-negative grid indices.
///
/// Returns `0` if every entry is `0`.
pub fn index_gcd(quantized: &[i32]) -> i64 {
    // Scan indices and exit as soon as the running GCD reaches 1. If the GCD after PREFIX_LEN
    // samples is a power of two, verify the remainder with a branch-free bitwise OR so LLVM
    // vectorizes the common case (exact power-of-two data) without per-element modulo.
    let mut gcd = 0i64;
    for (sample_idx, &q) in quantized.iter().enumerate() {
        if sample_idx == PREFIX_LEN && (gcd & (gcd - 1)) == 0 {
            let mut bits = 0i64;
            for &rest in &quantized[PREFIX_LEN..] {
                bits |= i64::from(rest);
            }
            if (bits & (gcd - 1)) == 0 {
                return gcd;
            }
        }
        let index = i64::from(q);
        if gcd != 0 && index % gcd == 0 {
            continue;
        }
        gcd = if gcd != 0 { gcd_i64(gcd, index) } else { index };
        if gcd == 1 {
            return 1;
        }
    }
    gcd
}

/// Divides every grid index in `quantized` by an exact positive `divisor` in place.
pub fn divide_indices_in_place(quantized: &mut [i32], divisor: i64) {
    // Use a right shift when divisor is a power of two so the loop vectorizes cleanly.
    if (divisor & (divisor - 1)) == 0 {
        let shift = divisor.trailing_zeros();
        for q in quantized.iter_mut() {
            *q >>= shift;
        }
        return;
    }
    let div32 = divisor as i32;
    for q in quantized.iter_mut() {
        *q /= div32;
    }
}

/// Finds the rational number with the smallest denominator in `[lower, upper]`.
///
/// Returns `Some((scale_num, scale_den))` in lowest terms with `scale_den <= max_den`, or `None`
/// if no fraction in the interval has denominator at most `max_den`.
pub fn simplest_fraction_between(
    mut lower: f64,
    mut upper: f64,
    max_den: u32,
) -> Option<(u32, u32)> {
    // Standard continued-fraction interval narrowing: if an integer falls in [lower, upper], pick
    // the smallest such integer as the final partial quotient; otherwise strip the shared integer
    // part and invert the remaining fractional interval.
    let max_den_i64 = i64::from(max_den);
    let (mut num_prev, mut den_prev, mut scale_num, mut scale_den) = (0i64, 1i64, 1i64, 0i64);
    for _ in 0..64 {
        let whole = lower.floor();
        if whole == lower || whole + 1.0 <= upper {
            let last = if whole == lower {
                whole as i64
            } else {
                (whole as i64) + 1
            };
            let result_num = last * scale_num + num_prev;
            let result_den = last * scale_den + den_prev;
            if result_den > max_den_i64 {
                return None;
            }
            return Some((result_num as u32, result_den as u32));
        }
        let w = whole as i64;
        let next_num = w * scale_num + num_prev;
        let next_den = w * scale_den + den_prev;
        num_prev = scale_num;
        den_prev = scale_den;
        scale_num = next_num;
        scale_den = next_den;
        if scale_den > max_den_i64 {
            return None;
        }
        let next_lower = 1.0 / (upper - whole);
        let next_upper = 1.0 / (lower - whole);
        lower = next_lower;
        upper = next_upper;
    }
    None
}

/// Attempts to quantize `samples` onto the scaled grid `(scale_num / scale_den) * B^grid_exp`.
///
/// Returns `Some(anchor_index)` if every sample lies within `tolerance` of a valid grid point
/// with `q` in `[0, MAX_Q]` and `|K0| < INDEX_LIMIT`, writing `q` into `out_quantized`.
#[allow(clippy::too_many_arguments)]
pub fn try_rational_grid(
    samples: &[f64],
    lower_bound: f64,
    decimal: bool,
    grid_exp: i16,
    scale_num: u32,
    scale_den: u32,
    tolerance: f64,
    out_quantized: &mut [i32],
) -> Option<i64> {
    // Map each sample to its fine-grid index k = round(x * D / B^grid_exp). For decimal grids,
    // D * 10^-p is exact (guaranteed by scale_valid); for binary grids, multiply by 2^-e first
    // because D * 2^-e can overflow float64 when the fine indices themselves stay small.
    let (first, second) = if decimal {
        (
            f64::from(scale_den) * 10.0f64.powi(-i32::from(grid_exp)),
            1.0,
        )
    } else {
        (pow2_exact(-i32::from(grid_exp)), f64::from(scale_den))
    };
    let scaled_tolerance = tolerance * first * second;
    let base_scaled = lower_bound * first * second;
    let index_limit_f = INDEX_LIMIT as f64;
    // Guard in float64 before i64 conversion so infinite or huge indices cannot overflow.
    if !(base_scaled.abs() < index_limit_f) {
        return None;
    }
    let anchor_index = (base_scaled + 0.5).floor() as i64;
    let scale_num_i64 = i64::from(scale_num);
    for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
        let scaled = sample * first * second;
        if !(scaled.abs() < index_limit_f) {
            return None;
        }
        let index = (scaled + 0.5).floor();
        if (scaled - index).abs() > scaled_tolerance {
            return None;
        }
        let offset = (index as i64) - anchor_index;
        if offset % scale_num_i64 != 0 {
            return None;
        }
        let quantized = offset / scale_num_i64;
        if quantized > MAX_Q {
            return None;
        }
        *out = quantized as i32;
    }
    Some(anchor_index)
}

/// Sufficient statistics collected by [`track`] for ordinary least-squares step refinement.
struct TrackStats {
    sum_k: f64,
    sum_kk: f64,
    sum_u: f64,
    sum_ku: f64,
    largest_abs_k: f64,
}

/// Tracks cumulative integer step counts from consecutive differences over `samples[first..stop]`.
///
/// Returns `None` if any consecutive difference deviates by more than `error` from a multiple of
/// `step`.
#[inline(always)]
fn track(
    samples: &[f64],
    first: usize,
    stop: usize,
    step: f64,
    error: f64,
    out_index: &mut [f64],
) -> Option<TrackStats> {
    // Track integer steps incrementally from adjacent differences so small step errors do not
    // accumulate into a wrong rounded index before least-squares refinement.
    let inv_step = 1.0 / step;
    let mut index = 0.0;
    let mut sum_k = 0.0;
    let mut sum_kk = 0.0;
    let mut sum_u = 0.0;
    let mut sum_ku = 0.0;
    let mut largest = 0.0f64;
    out_index[first] = 0.0;
    let base = samples[first];
    for sample_idx in (first + 1)..stop {
        let diff = samples[sample_idx] - samples[sample_idx - 1];
        let steps = (diff * inv_step + 0.5).floor();
        if (diff - steps * step).abs() > error {
            return None;
        }
        index += steps;
        largest = largest.max(index.abs());
        let offset = samples[sample_idx] - base;
        out_index[sample_idx] = index;
        sum_k += index;
        sum_kk += index * index;
        sum_u += offset;
        sum_ku += index * offset;
    }
    Some(TrackStats {
        sum_k,
        sum_kk,
        sum_u,
        sum_ku,
        largest_abs_k: largest,
    })
}

/// Computes the maximum absolute grid residual over `samples[first..stop]` with early exit.
///
/// Returns `f64::INFINITY` as soon as any sample exceeds `limit`.
#[inline(always)]
fn largest_residual(
    samples: &[f64],
    first: usize,
    stop: usize,
    index: &[f64],
    intercept: f64,
    step: f64,
    limit: f64,
) -> f64 {
    let base = samples[first];
    let mut largest = 0.0f64;
    for sample_idx in first..stop {
        let residual = (samples[sample_idx] - base - intercept - index[sample_idx] * step).abs();
        if residual > limit {
            return f64::INFINITY;
        }
        largest = largest.max(residual);
    }
    largest
}

/// Computes an approximate Euclidean GCD of two positive floats down to `error`.
///
/// Aborts and returns `0.0` if any remainder falls in `(error, floor_step]` or fails the float64
/// rounding guard above `2^53`.
#[inline(always)]
fn approx_gcd(mut larger: f64, mut smaller: f64, error: f64, floor_step: f64) -> f64 {
    if smaller > larger {
        core::mem::swap(&mut larger, &mut smaller);
    }
    while smaller > error {
        if !(smaller > floor_step) {
            return 0.0;
        }
        let remainder = (larger - (larger / smaller + 0.5).floor() * smaller).abs();
        // Guard against float64 rounding above 2^53 where remainder could exceed 0.5 * smaller
        // and cycle.
        if !(remainder <= 0.5 * smaller) {
            return 0.0;
        }
        larger = smaller;
        smaller = remainder;
    }
    larger
}

/// Finds the coarsest step `S > pow2_step` fitting all samples within `pow2_step / 4` of
/// `a + k * S`.
///
/// Returns `(fitted_step, largest_residual, largest_abs_index)`, or `(0.0, 0.0, 0.0)` if no
/// coarser step fits the block.
pub fn fit_rational_step(
    samples: &[f64],
    pow2_step: f64,
    scratch_index: &mut [f64],
) -> (f64, f64, f64) {
    // 1. Seed S via approximate GCD of consecutive differences over the prefix (or whole block if
    //    the prefix is constant), aborting immediately if S drops to pow2_step.
    // 2. Refine the seed on the prefix by least squares through x[0]; drift here rules out any
    //    grid.
    // 3. Try splits seed / 1..=MAX_SPLIT (in case the prefix differences shared a common factor),
    //    spot-checking end and middle windows before fitting the full block by least squares.
    let num_samples = samples.len();
    let tolerance = pow2_step / 4.0;
    // Two samples within tol of the grid differ by at most 2 * tol from a multiple of S.
    let error = 2.0 * tolerance;
    let mut seed = 0.0;
    let mut inv_seed = 0.0;
    for sample_idx in 1..num_samples {
        let diff = (samples[sample_idx] - samples[sample_idx - 1]).abs();
        // Skip differences that are already multiples of the current seed.
        if diff > error && (diff - (diff * inv_seed + 0.5).floor() * seed).abs() > error {
            seed = if seed == 0.0 {
                diff
            } else {
                approx_gcd(seed, diff, error, pow2_step)
            };
            if !(seed > pow2_step) {
                return (0.0, 0.0, 0.0);
            }
            inv_seed = 1.0 / seed;
        }
        if sample_idx >= PREFIX_LEN - 1 && seed > 0.0 {
            break;
        }
    }
    if seed == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    // Refine the seed on the prefix and reject drifting blocks early.
    let prefix = PREFIX_LEN.min(num_samples);
    let Some(prefix_stats) = track(samples, 0, prefix, seed, error, scratch_index) else {
        return (0.0, 0.0, 0.0);
    };
    if prefix_stats.sum_kk > 0.0 {
        seed = prefix_stats.sum_ku / prefix_stats.sum_kk;
    }
    if largest_residual(samples, 0, prefix, scratch_index, 0.0, seed, error) == f64::INFINITY {
        return (0.0, 0.0, 0.0);
    }
    // Test candidate splits against tail and middle windows before a full-block least-squares fit.
    let windows = [num_samples.saturating_sub(PREFIX_LEN), num_samples / 2];
    let n_f64 = num_samples as f64;
    for split in 1..=MAX_SPLIT {
        let step = seed / (split as f64);
        if !(step > pow2_step) {
            break;
        }
        let mut off_grid = false;
        for &first in &windows {
            let stop = (first + PREFIX_LEN).min(num_samples);
            if track(samples, first, stop, step, error, scratch_index).is_none() {
                off_grid = true;
                break;
            }
            if largest_residual(samples, first, stop, scratch_index, 0.0, step, error)
                == f64::INFINITY
            {
                return (0.0, 0.0, 0.0);
            }
        }
        if off_grid {
            continue;
        }
        let Some(full) = track(samples, 0, num_samples, step, error, scratch_index) else {
            continue;
        };
        let det = n_f64 * full.sum_kk - full.sum_k * full.sum_k;
        if !(det > 0.0) {
            continue;
        }
        let fitted = (n_f64 * full.sum_ku - full.sum_k * full.sum_u) / det;
        let intercept = (full.sum_u - fitted * full.sum_k) / n_f64;
        let largest = largest_residual(
            samples,
            0,
            num_samples,
            scratch_index,
            intercept,
            fitted,
            tolerance,
        );
        if largest < f64::INFINITY && fitted > pow2_step {
            return (fitted, largest, full.largest_abs_k);
        }
    }
    (0.0, 0.0, 0.0)
}

/// Searches for a scaled rational grid `(N / D) * B^p` coarser than `pow2_step`.
///
/// On success, populates `out_quantized` with grid offsets `q` and returns `Some(RationalGrid)`.
pub fn detect_rational_grid(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    pow2_step: f64,
    out_quantized: &mut [i32],
    scratch_index: &mut [f64],
) -> Option<RationalGrid> {
    // Fit an unconstrained step S and bound its uncertainty from the largest residual and float64
    // ULP. Try base 10 first, then base 2: find the simplest fraction N / D inside S's uncertainty
    // interval, fold small positive decimal powers into N, and verify every sample on the grid.
    let (step, largest_res, largest_index) = fit_rational_step(samples, pow2_step, scratch_index);
    if step == 0.0 {
        return None;
    }
    let ulp = lower_bound.abs().max(upper_bound.abs()) * pow2_exact(-52);
    let uncertainty = 2.0 * (largest_res + ulp) / largest_index.max(1.0);
    for base in [10i32, 2i32] {
        let decimal = base == 10;
        let base_f = f64::from(base);
        let mut grid_exp = (step.ln() / base_f.ln()).floor() as i32;
        let min_exp = i32::from(if decimal { P_MIN } else { SCALED_E_MIN });
        let max_exp = i32::from(if decimal {
            MAX_DECIMAL_FOLD
        } else {
            SCALED_E_MAX
        });
        if grid_exp < min_exp || grid_exp > max_exp {
            continue;
        }
        let mut unit = if decimal {
            10.0f64.powi(grid_exp)
        } else {
            pow2_exact(grid_exp)
        };
        // Correct log rounding when step sits just below an exact power of base.
        if unit > step {
            grid_exp -= 1;
            unit = if decimal {
                10.0f64.powi(grid_exp)
            } else {
                pow2_exact(grid_exp)
            };
        }
        let Some((mut scale_num, scale_den)) = simplest_fraction_between(
            (step - uncertainty) / unit,
            (step + uncertainty) / unit,
            SCALE_MASK,
        ) else {
            continue;
        };
        // Scaled decimal grids require grid_exp <= 0; fold p in 1..=MAX_DECIMAL_FOLD into
        // scale_num.
        let mut grid_exp_i16 = grid_exp as i16;
        if decimal && grid_exp_i16 > SCALED_P_MAX {
            let fold = 10u32.pow(grid_exp_i16 as u32);
            scale_num = scale_num.saturating_mul(fold);
            grid_exp_i16 = SCALED_P_MAX;
        }
        if !scale_valid(decimal, grid_exp_i16, scale_num, scale_den) {
            continue;
        }
        if let Some(anchor_index) = try_rational_grid(
            samples,
            lower_bound,
            decimal,
            grid_exp_i16,
            scale_num,
            scale_den,
            pow2_step / 4.0,
            out_quantized,
        ) {
            return Some(RationalGrid {
                decimal,
                grid_exp: grid_exp_i16,
                scale_num,
                scale_den,
                anchor_index,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gcd_and_divide_in_place() {
        let mut q = [0, 6, 12, 18, 24];
        assert_eq!(index_gcd(&q), 6);
        divide_indices_in_place(&mut q, 6);
        assert_eq!(q, [0, 1, 2, 3, 4]);

        let mut pow2_q = vec![0i32; 80];
        for (i, v) in pow2_q.iter_mut().enumerate() {
            *v = (i as i32) * 8;
        }
        assert_eq!(index_gcd(&pow2_q), 8);
        divide_indices_in_place(&mut pow2_q, 8);
        assert_eq!(pow2_q[5], 5);
    }

    #[test]
    fn detects_third_step_rational_grid() {
        let samples: Vec<f64> = (0..100).map(|i| 10.0 + (i as f64) / 3.0).collect();
        let mut out_q = vec![0i32; samples.len()];
        let mut scratch = vec![0.0f64; samples.len()];
        let grid = detect_rational_grid(
            &samples,
            samples[0],
            *samples.last().unwrap(),
            pow2_exact(-6),
            &mut out_q,
            &mut scratch,
        )
        .expect("should detect 1/3 step");
        assert_eq!(grid.scale_den, 3);
        assert_eq!(out_q[0], 0);
        assert_eq!(out_q[99], 99);
    }

    #[test]
    fn simplest_fraction_between_matches_brute_force() {
        fn brute_force(lo: f64, hi: f64, max_den: u32) -> Option<(u32, u32)> {
            for den in 1..=max_den {
                let d = f64::from(den);
                let num_lo = (lo * d).ceil() as i64;
                let num_hi = (hi * d).floor() as i64;
                if num_lo <= num_hi {
                    return Some((num_lo as u32, den));
                }
            }
            None
        }

        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f64 = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };

        for max_den in [16u32, 64] {
            for _ in 0..300 {
                let center = 0.05 + next_f64() * 9.5;
                let half = 10.0f64.powf(-1.0 - next_f64() * 3.5);
                let lo = (center - half).max(1e-6);
                let hi = center + half;
                let got = simplest_fraction_between(lo, hi, max_den);
                let want = brute_force(lo, hi, max_den);
                assert_eq!(got, want, "interval [{lo}, {hi}] max_den={max_den}");
            }
        }

        // Exact integer endpoints and exact fractions.
        assert_eq!(simplest_fraction_between(2.0, 2.5, 10), Some((2, 1)));
        assert_eq!(simplest_fraction_between(0.33, 0.34, 10), Some((1, 3)));
        assert_eq!(simplest_fraction_between(0.3333, 0.3334, 2), None);
    }

    #[test]
    fn detects_adc_rational_step_and_rejects_continuous() {
        // 12-bit ADC: 10 / 4095 = 2 / 819 step.
        let samples: Vec<f64> = (0..128)
            .map(|i| -5.0 + ((i * 7) % 300) as f64 * (10.0 / 4095.0))
            .collect();
        let lo = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut out_q = vec![0i32; samples.len()];
        let mut scratch = vec![0.0f64; samples.len()];
        let grid =
            detect_rational_grid(&samples, lo, hi, pow2_exact(-14), &mut out_q, &mut scratch)
                .expect("should detect 10/4095 step");
        assert_eq!(grid.scale_den, 819);

        // Smooth irrational sine wave must not match a rational grid.
        let sine: Vec<f64> = (0..256).map(|i| (i as f64 * 0.13).sin()).collect();
        let slo = sine.iter().copied().fold(f64::INFINITY, f64::min);
        let shi = sine.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut q2 = vec![0i32; sine.len()];
        let mut sc2 = vec![0.0f64; sine.len()];
        assert!(
            detect_rational_grid(&sine, slo, shi, pow2_exact(-15), &mut q2, &mut sc2).is_none()
        );
    }
}
