// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Quantization grids, anchor snapping, and step planning for float64 block encoding.
//!
//! Provides power-of-two exponent sizing, snapped and relative quantization, decimal grid
//! detection, noise-floor and absolute-tolerance step planning, and anchor centering shared by
//! `encoder` and `escapes`.
//!
//! All floating-point operations in this module use strict IEEE-754 arithmetic to match the
//! Python reference (`fluxcode/_grids.py`) bit-for-bit.

use crate::extreme_magnitudes::{
    frexp, half_range, ldexp, pow2_exact, quantize_huge_exponent, E_HUGE, E_TINY, WIDE_RANGE,
};
use crate::format::{
    BLOCK_FLAG_DECIMAL, BLOCK_FLAG_SCALED, E_MAX, E_MIN, INDEX_LIMIT, P_MAX, P_MIN, SCALED_E_MAX,
    SCALED_E_MIN, SCALE_MASK, SCALE_SHIFT,
};
use crate::noise::NOISE_GATE;

/// Sentinel exponent indicating that no decimal grid coarser than the baseline step matched.
pub const NO_DECIMAL: i16 = 99;

/// Grid mode `"binary"`: power-of-two grids only.
pub const GRIDS_BINARY: u8 = 0;

/// Grid mode `"decimal"`: power-of-two and decimal (`10^p`) grids.
pub const GRIDS_DECIMAL: u8 = 1;

/// Grid mode `"rational"`: power-of-two, decimal, and scaled rational grids.
pub const GRIDS_RATIONAL: u8 = 2;

/// Sentinel exponent representing an inactive noise or tolerance floor (finer than any valid step).
pub const NO_FLOOR_EXP: i16 = E_MIN - 64;

/// Hysteresis ratio past a power of two within which a block already on the finer grid keeps it.
pub const FLOOR_MARGIN: f64 = 1.02;

/// Subdivision bits for tolerance scaled steps: `N * 2^(e - 4)` with `N` in `[17, 31]`.
pub const TOLERANCE_STEP_BITS: i16 = 4;

/// Magnitude bound below which float64 spacing is at most `0.5`, keeping integer rounding exact.
pub const FLOAT64_EXACT_INT_LIMIT: f64 = pow2_exact(52);

/// Subsampling stride used when estimating the trimmed mean anchor for order-0 blocks.
pub const TRIM_STRIDE: usize = 4;

/// Inlier cutoff in mean absolute deviations around the mean for order-0 anchor centering.
pub const TRIM_DEVIATIONS: f64 = 3.0;

/// Maximum signed 16-bit quantized grid index.
pub const INT16_MAX: i64 = 32767;

/// Minimum signed 16-bit quantized grid index.
pub const INT16_MIN: i64 = -32768;

/// Computes the coarsest power-of-two exponent whose half-step does not exceed `abs_tol`.
///
/// Returns `floor(log2(abs_tol)) + 1` clamped at `E_MAX`, or `NO_FLOOR_EXP` when `abs_tol <= 0`.
pub fn tolerance_exponent(abs_tol: f64) -> i16 {
    if !(abs_tol > 0.0) {
        return NO_FLOOR_EXP;
    }
    let exp = (abs_tol.log2().floor() as i32) + 1;
    exp.min(i32::from(E_MAX)) as i16
}

/// Computes the maximum step `2 * abs_tol` allowed by an absolute error bound.
///
/// Returns `0.0` when `abs_tol <= 0` or `2 * abs_tol` overflows float64.
pub fn tolerance_step(abs_tol: f64) -> f64 {
    if !(abs_tol > 0.0) {
        return 0.0;
    }
    let step = 2.0 * abs_tol;
    if step.is_finite() {
        step
    } else {
        0.0
    }
}

/// Computes the finest power-of-two exponent whose step fits `range_span` in `bits` bits.
///
/// Guarantees `round(range_span * 2^-exponent) < 2^bits` for any positive `range_span`, or returns
/// `0` for a non-positive span.
pub fn min_exponent_for_span(range_span: f64, bits: u8) -> i32 {
    if !(range_span > 0.0) {
        return 0;
    }
    // Decompose span = mantissa * 2^scale_exp with mantissa in [0.5, 1.0); scale_exp - bits puts
    // the scaled span in [2^(bits - 1), 2^bits), bumping by 1 if rounding reaches 2^bits.
    let (_, scale_exp) = frexp(range_span);
    let mut target_exp = scale_exp - i32::from(bits);
    if (ldexp(range_span, -target_exp) + 0.5).floor() >= ((1u32 << bits) as f64) {
        target_exp += 1;
    }
    target_exp
}

/// Computes the finest unsnapped exponent fitting `[lower_bound, upper_bound]` in `bits` bits,
/// clamped to `[E_MIN, E_MAX]`.
fn unsnapped_exponent_for_range(lower_bound: f64, upper_bound: f64, bits: u8) -> i16 {
    // Compute the span directly for normal ranges; halve endpoints when subtraction could overflow.
    let range_span = upper_bound - lower_bound;
    if range_span < WIDE_RANGE {
        min_exponent_for_span(range_span, bits).max(i32::from(E_MIN)) as i16
    } else {
        (min_exponent_for_span(half_range(lower_bound, upper_bound), bits) + 1)
            .min(i32::from(E_MAX)) as i16
    }
}

/// Maps a float64 value to its nearest integer index on the absolute grid `k * 2^quant_exp`
/// using round-to-nearest-even (`round_ties_even`, matching `np.rint`).
#[inline(always)]
pub fn grid_index(value: f64, quant_exp: i16) -> f64 {
    if quant_exp >= E_TINY {
        (value * pow2_exact(-i32::from(quant_exp))).round_ties_even()
    } else {
        // When quant_exp < E_TINY, 2^-quant_exp overflows float64; apply two exact power-of-two
        // factors.
        (value
            * pow2_exact(-i32::from(E_TINY))
            * pow2_exact(i32::from(E_TINY) - i32::from(quant_exp)))
        .round_ties_even()
    }
}

/// Computes the finest exponent whose absolute power-of-two grid fits `[lower_bound, upper_bound]`
/// in `bits` bits (`1..=16`).
///
/// The snapped grid fits when `grid_index(upper_bound, e) - grid_index(lower_bound, e) <= L`,
/// where `L = 2^bits` for `bits < 16` and `65535` for `bits == 16`. Returns `0` for a constant
/// block.
pub fn snapped_exponent_for_range(lower_bound: f64, upper_bound: f64, bits: u8) -> i16 {
    // Snapping both endpoints to an absolute grid can widen the span by up to one step. Start one
    // level coarser than the unsnapped exponent (guaranteed to fit) and step finer while the
    // snapped index span stays within the bit budget.
    if !(upper_bound > lower_bound) {
        return 0;
    }
    let max_index = if bits < 16 {
        (1u32 << bits) as f64
    } else {
        ((1u32 << 16) - 1) as f64
    };
    let mut quant_exp =
        (unsnapped_exponent_for_range(lower_bound, upper_bound, bits) + 1).min(E_MAX);
    while quant_exp > E_MIN
        && grid_index(upper_bound, quant_exp - 1) - grid_index(lower_bound, quant_exp - 1)
            <= max_index
    {
        quant_exp -= 1;
    }
    quant_exp
}

/// Computes the snapped grid anchor nearest `lower_bound` for a power-of-two block.
///
/// Returns `(anchor, anchor_index)` where `anchor = anchor_index * 2^quant_exp`. For constant
/// blocks or when the snapped anchor overflows float64, returns `(lower_bound, f64::NAN)` to
/// signal relative quantization.
pub fn snap_anchor(lower_bound: f64, upper_bound: f64, quant_exp: i16) -> (f64, f64) {
    if !(upper_bound > lower_bound) {
        return (lower_bound, f64::NAN);
    }
    let anchor_index = grid_index(lower_bound, quant_exp);
    let anchor = ldexp(anchor_index, i32::from(quant_exp));
    if !anchor.is_finite() {
        return (lower_bound, f64::NAN);
    }
    // Normalize -0.0 to +0.0 so the stored anchor matches canonical zero.
    (anchor + 0.0, anchor_index)
}

/// Computes the binary scale exponent `k` such that `upper_bound - lower_bound` lies in
/// `[2^(k-1), 2^k)`.
///
/// Precondition: `upper_bound > lower_bound`.
pub fn span_binary_exponent(lower_bound: f64, upper_bound: f64) -> i32 {
    // Use half_range when direct subtraction could overflow float64 near ±DBL_MAX.
    let range_span = upper_bound - lower_bound;
    if range_span < WIDE_RANGE {
        frexp(range_span).1
    } else {
        frexp(half_range(lower_bound, upper_bound)).1 + 1
    }
}

/// Computes the noise-floor quantization exponent when the whiteness gate passes.
///
/// Returns `floor(log2(noise_factor * noise_sigma))` when the noise floor is active and
/// `noise_rho > NOISE_GATE`, else `NO_FLOOR_EXP`.
pub fn floor_exponent(noise_factor: f64, noise_sigma: f64, noise_rho: f64) -> i16 {
    if noise_factor > 0.0 && noise_rho > NOISE_GATE && noise_sigma > 0.0 {
        (noise_factor * noise_sigma).log2().floor() as i16
    } else {
        NO_FLOOR_EXP
    }
}

/// Applies boundary hysteresis so already-quantized blocks stay a fixed point on re-encoding.
///
/// Returns `planned_exp - 1` if `floor_step` lies within `FLOOR_MARGIN` above `2^planned_exp` and
/// every sample is already an exact multiple of `2^(planned_exp - 1)`; otherwise `planned_exp`.
pub fn preserve_finer_grid(
    samples: &[f64],
    planned_exp: i16,
    floor_step: f64,
    noise_factor: f64,
) -> i16 {
    // Quantizing onto a grid raises noise sigma slightly (~0.26%), which can push a marginal floor
    // just over a power-of-two boundary on re-encode. Keep the finer exponent when the block is
    // already exact on it and the floor only barely crossed the boundary.
    if !(floor_step > 0.0) || (floor_step.log2().floor() as i32) != i32::from(planned_exp) {
        return planned_exp;
    }
    if std::env::var_os("FX_TRACE").is_some() {
        eprintln!("floor: ratio {:.6} planned {planned_exp}", floor_step / ldexp(1.0, i32::from(planned_exp)));
    }
    // Quantizing with step s <= f*sigma adds s^2/12 of variance: sigma rises by up to
    // sqrt(1 + f^2/12), which FLOOR_MARGIN covers at f = 1/4; scale it for larger f.
    let base = std::env::var("FX_MARGIN").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(FLOOR_MARGIN);
    let margin = base
        * ((1.0 + noise_factor * noise_factor / 12.0) / (1.0 + 1.0 / 192.0))
            .sqrt()
            .max(1.0);
    if floor_step >= ldexp(1.0, i32::from(planned_exp)) * margin {
        return planned_exp;
    }
    let inv_step = ldexp(1.0, 1 - i32::from(planned_exp));
    for &sample in samples {
        let scaled = sample * inv_step;
        if scaled != scaled.floor() || !scaled.is_finite() {
            return planned_exp;
        }
    }
    planned_exp - 1
}

/// Plans a block's power-of-two quantization exponent from bit bounds and noise floor.
///
/// Returns `0` for a constant block.
pub fn plan_base_exponent(
    lower_bound: f64,
    upper_bound: f64,
    noise_sigma: f64,
    noise_rho: f64,
    noise_factor: f64,
    min_bits: u8,
    max_bits: u8,
) -> i16 {
    // Start at the finest exponent allowed by max_bits, coarsen to the noise floor if the
    // whiteness gate passes, and clamp to the coarsest exponent allowed by min_bits.
    if !(upper_bound > lower_bound) {
        return 0;
    }
    let mut planned_exp = snapped_exponent_for_range(lower_bound, upper_bound, max_bits);
    planned_exp = planned_exp.max(floor_exponent(noise_factor, noise_sigma, noise_rho));
    planned_exp.min(snapped_exponent_for_range(
        lower_bound,
        upper_bound,
        min_bits,
    ))
}

/// Plans a block's base quantization exponent and optional absolute-tolerance step.
///
/// Returns `(planned_exp, block_tol_step)` where `block_tol_step` is non-zero only when
/// `tolerance_exp` actively coarsened the step beyond the base plan.
#[allow(clippy::too_many_arguments)]
pub fn plan_block_step(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    noise_sigma: f64,
    noise_rho: f64,
    noise_factor: f64,
    min_bits: u8,
    max_bits: u8,
    tolerance_exp: i16,
    tol_step: f64,
) -> (i16, f64) {
    // Compute the base exponent from bit bounds and noise floor. If absolute_tolerance is coarser,
    // override even min_bits; otherwise apply floor hysteresis when the noise floor set the step.
    let mut planned_exp = plan_base_exponent(
        lower_bound,
        upper_bound,
        noise_sigma,
        noise_rho,
        noise_factor,
        min_bits,
        max_bits,
    );
    let mut block_tol_step = 0.0;
    if upper_bound > lower_bound && tolerance_exp > planned_exp {
        planned_exp = tolerance_exp.min(E_MAX);
        block_tol_step = tol_step;
    }
    if noise_rho > NOISE_GATE && upper_bound > lower_bound && planned_exp > tolerance_exp {
        planned_exp = preserve_finer_grid(
            samples,
            planned_exp,
            noise_factor * noise_sigma,
            noise_factor,
        )
        .max(snapped_exponent_for_range(
            lower_bound,
            upper_bound,
            max_bits,
        ));
    }
    (planned_exp, block_tol_step)
}

/// Computes a scaled binary grid closely matching an absolute-tolerance step `tol_step`.
///
/// Represented as `N * 2^(quant_exp - TOLERANCE_STEP_BITS)` with `N` in `[17, 31]`, anchored on
/// multiples of the step so decoded blocks re-encode identically.
///
/// Returns `(scale_num, fine_exp, anchor_index)`, or `(0, fine_exp, 0.0)` if not applicable.
pub fn tolerance_scaled_grid(lower_bound: f64, quant_exp: i16, tol_step: f64) -> (i64, i16, f64) {
    // Only engage when tol_step lies strictly between 2^quant_exp and 2^(quant_exp + 1) and the
    // subdivided fine exponent fits within the scaled binary exponent bounds.
    let fine_exp = quant_exp - TOLERANCE_STEP_BITS;
    if !(tol_step > 0.0 && i32::from(quant_exp) == (tol_step.log2().floor() as i32)) {
        return (0, fine_exp, 0.0);
    }
    if !(SCALED_E_MIN..=SCALED_E_MAX).contains(&fine_exp) {
        return (0, fine_exp, 0.0);
    }
    let fine_step = pow2_exact(i32::from(fine_exp));
    let scale_num = (tol_step / fine_step) as i64;
    if scale_num <= (1i64 << TOLERANCE_STEP_BITS) {
        return (0, fine_exp, 0.0);
    }
    // Anchor on the largest multiple of step <= lower_bound so reconstructed points are
    // grid-aligned.
    let step = (scale_num as f64) * fine_step;
    let anchor_index = (lower_bound / step).floor() * (scale_num as f64);
    if !(anchor_index.is_finite() && anchor_index.abs() < (INDEX_LIMIT as f64)) {
        return (0, fine_exp, 0.0);
    }
    (scale_num, fine_exp, anchor_index)
}

/// Checks whether every sample is an exact multiple of `scale_num * 2^fine_exp`.
pub fn on_tolerance_grid(samples: &[f64], scale_num: i64, fine_exp: i16) -> bool {
    for &sample in samples {
        let scaled = ldexp(sample, -i32::from(fine_exp));
        if scaled != scaled.floor()
            || !scaled.is_finite()
            || scaled.abs() >= 2.0 * FLOAT64_EXACT_INT_LIMIT
        {
            return false;
        }
        if (scaled as i64) % scale_num != 0 {
            return false;
        }
    }
    true
}

/// Checks whether every sample is an exact multiple of `2^quant_exp`.
pub fn on_binary_grid(samples: &[f64], quant_exp: i16) -> bool {
    for &sample in samples {
        let scaled = ldexp(sample, -i32::from(quant_exp));
        if scaled != scaled.floor() || !scaled.is_finite() {
            return false;
        }
    }
    true
}

/// Checks whether a detected decimal grid would perturb samples already exact on a tolerance grid.
pub fn moved_off_tolerance_grid(
    samples: &[f64],
    scale_num: i64,
    fine_exp: i16,
    decimal_exp: i16,
    anchor_index: i64,
    quantized: &[i32],
) -> bool {
    if !on_tolerance_grid(samples, scale_num, fine_exp) {
        return false;
    }
    let divide = decimal_exp < 0;
    let power = 10.0f64.powi(i32::from(decimal_exp.abs()));
    let mut moved = false;
    for (&sample, &q) in samples.iter().zip(quantized.iter()) {
        let index = (anchor_index + i64::from(q)) as f64;
        let reconstructed = if divide { index / power } else { index * power };
        moved |= reconstructed != sample;
    }
    moved
}

/// Finds the coarsest decimal step `10^p > pow2_step` fitting all samples within `pow2_step / 4`.
///
/// Returns `(decimal_exp, anchor_index)` with `decimal_exp` in `[P_MIN, P_MAX]`, or
/// `(NO_DECIMAL, 0)` if no qualifying decimal grid matches.
pub fn find_decimal_grid(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    pow2_step: f64,
    out_quantized: &mut [i32],
) -> (i16, i64) {
    // Search downward from the coarsest decimal exponent that can span the range (with 2*tol slack
    // for float rounding) down to the finest 10^p strictly coarser than pow2_step. Stop early if
    // scaled magnitudes reach 2^52, where float64 spacing exceeds 0.5.
    let tolerance = 0.25 * pow2_step;
    let max_abs_val = lower_bound.abs().max(upper_bound.abs());
    let range_span = upper_bound - lower_bound;
    let mut decimal_exp =
        ((range_span + 2.0 * tolerance).log10().floor() as i32).min(i32::from(P_MAX)) as i16;
    while decimal_exp >= P_MIN && 10.0f64.powi(i32::from(decimal_exp)) > pow2_step {
        let inv_decimal_step = 10.0f64.powi(-i32::from(decimal_exp));
        if !(max_abs_val * inv_decimal_step < FLOAT64_EXACT_INT_LIMIT) {
            break;
        }
        let scaled_tolerance = tolerance * inv_decimal_step;
        let anchor_index = (lower_bound * inv_decimal_step + 0.5).floor() as i64;
        let mut grid_matches = true;
        for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
            let scaled_sample = sample * inv_decimal_step;
            let rounded_grid_point = (scaled_sample + 0.5).floor();
            // Abort on the first off-grid sample; ordinary binary data fails immediately.
            if (scaled_sample - rounded_grid_point).abs() > scaled_tolerance {
                grid_matches = false;
                break;
            }
            *out = ((rounded_grid_point as i64) - anchor_index) as i32;
        }
        if grid_matches {
            return (decimal_exp, anchor_index);
        }
        decimal_exp -= 1;
    }
    (NO_DECIMAL, 0)
}

/// Finds the coarsest exact power-of-two grid holding `samples` if coarser than `decimal_step`.
///
/// Precondition: `samples` is non-constant.
pub fn coarse_binary_exponent(samples: &[f64], quant_exp: i16, decimal_step: f64) -> i16 {
    // Values on a coarse binary grid (e.g. 0.25) also match finer decimal grids (0.01), which
    // introduces an unnecessary odd factor (x25). Check if all samples are exact multiples of the
    // smallest power of two above decimal_step, then fold any shared trailing zero bits.
    let mut coarse_exp = quant_exp + 1;
    while ldexp(1.0, i32::from(coarse_exp)) <= decimal_step {
        coarse_exp += 1;
    }
    let inv_step = ldexp(1.0, -i32::from(coarse_exp));
    let mut index_bits = 0i64;
    for &sample in samples {
        let scaled = sample * inv_step;
        if scaled != scaled.floor() {
            return quant_exp;
        }
        index_bits |= scaled as i64;
    }
    // Non-constant blocks have at least one non-zero scaled index, so trailing_zeros is finite.
    coarse_exp + (index_bits.trailing_zeros() as i16)
}

/// Checks whether `samples` are exact on `2^binary_exp` and the decimal grid would perturb them.
pub fn moved_off_binary_grid(
    samples: &[f64],
    binary_exp: i16,
    decimal_exp: i16,
    anchor_index: i64,
    quantized: &[i32],
) -> bool {
    let inv_step = ldexp(1.0, -i32::from(binary_exp));
    let divide = decimal_exp < 0;
    let power = 10.0f64.powi(i32::from(decimal_exp.abs()));
    let mut moved = false;
    for (&sample, &q) in samples.iter().zip(quantized.iter()) {
        let scaled = sample * inv_step;
        // Stop at the first non-binary sample (typically sample 0 for decimal data).
        if scaled != scaled.floor() {
            return false;
        }
        let index = (anchor_index + i64::from(q)) as f64;
        let reconstructed = if divide { index / power } else { index * power };
        moved |= reconstructed != sample;
    }
    moved
}

/// Selects a decimal grid when appropriate, or returns a binary grid exponent.
///
/// Prefers an exact power-of-two grid coarser than the detected decimal grid, and rejects a
/// decimal grid that would perturb samples already exact on `2^quant_exp` (preserving fixed points
/// on re-encoding).
///
/// Returns `(decimal_exp, anchor_index, binary_exp)`. When a decimal grid is selected,
/// `decimal_exp != NO_DECIMAL` and `out_quantized` holds its offsets.
pub fn choose_decimal_or_binary_grid(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    quant_exp: i16,
    out_quantized: &mut [i32],
) -> (i16, i64, i16) {
    // Detect the coarsest matching decimal grid, then guard against two binary-grid cases:
    // (1) samples already lie on an even coarser binary grid, or
    // (2) samples are exact on 2^quant_exp and the decimal grid's quarter-step slack would move
    //     them.
    let (decimal_exp, anchor_index) = find_decimal_grid(
        samples,
        lower_bound,
        upper_bound,
        ldexp(1.0, i32::from(quant_exp)),
        out_quantized,
    );
    if decimal_exp == NO_DECIMAL {
        return (NO_DECIMAL, 0, quant_exp);
    }
    let binary_exp =
        coarse_binary_exponent(samples, quant_exp, 10.0f64.powi(i32::from(decimal_exp)));
    // When decimal_exp >= 0 and quant_exp <= decimal_exp + 1, any multiple of 2^quant_exp within
    // 2^quant_exp / 4 of a multiple of 10^decimal_exp must already equal that multiple.
    let could_move = decimal_exp < 0 || quant_exp > decimal_exp + 1;
    if binary_exp != quant_exp
        || (could_move
            && moved_off_binary_grid(samples, quant_exp, decimal_exp, anchor_index, out_quantized))
    {
        return (NO_DECIMAL, 0, binary_exp);
    }
    (decimal_exp, anchor_index, quant_exp)
}

/// Quantizes samples onto a power-of-two grid anchored directly at `lower_bound`.
///
/// Used for blocks where `snap_anchor` returns a NaN anchor index (constant blocks and blocks near
/// `±DBL_MAX`).
pub fn quantize_relative(
    samples: &[f64],
    lower_bound: f64,
    quant_exp: i16,
    out_quantized: &mut [i32],
) {
    // Use half-scale subtraction for huge exponents where sample - lower_bound can overflow.
    if quant_exp >= E_HUGE {
        quantize_huge_exponent(samples, lower_bound, quant_exp, out_quantized);
    } else {
        let step_inv = ldexp(1.0, -i32::from(quant_exp));
        for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
            let diff = sample - lower_bound;
            *out = (diff * step_inv + 0.5).floor() as i32;
        }
    }
}

/// Quantizes samples onto the absolute power-of-two grid offset from `anchor_index`.
pub fn quantize_snapped(
    samples: &[f64],
    quant_exp: i16,
    anchor_index: f64,
    out_quantized: &mut [i32],
) {
    // Hoist the single-step reciprocal for normal exponents; fall back to two-stage scaling via
    // `grid_index` for subnormal steps below E_TINY.
    if quant_exp >= E_TINY {
        let step_inv = pow2_exact(-i32::from(quant_exp));
        for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
            *out = ((sample * step_inv).round_ties_even() - anchor_index) as i32;
        }
    } else {
        for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
            *out = (grid_index(sample, quant_exp) - anchor_index) as i32;
        }
    }
}

/// Quantizes a block onto its power-of-two grid and returns the block's float64 anchor.
///
/// Uses an absolute snapped grid when `snap_anchor` succeeds, otherwise quantizes relative to
/// `lower_bound`.
pub fn quantize_power_of_two(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    quant_exp: i16,
    out_quantized: &mut [i32],
) -> f64 {
    let (anchor, anchor_index) = snap_anchor(lower_bound, upper_bound, quant_exp);
    if anchor_index.is_nan() {
        quantize_relative(samples, lower_bound, quant_exp, out_quantized);
    } else {
        quantize_snapped(samples, quant_exp, anchor_index, out_quantized);
    }
    anchor
}

/// Counts trailing zero bits shared by `gcd` (positive) and `anchor_index`.
#[inline(always)]
pub fn common_trailing_zeros(gcd: i64, anchor_index: i64) -> i16 {
    let bits = if anchor_index != 0 {
        gcd | anchor_index
    } else {
        gcd
    };
    bits.trailing_zeros() as i16
}

/// Computes the effective quantization step of an encoded block (`2^e`, `10^p`, or `(N / D)` times
/// either).
#[inline(always)]
pub fn block_grid_step(flags: u8, grid_exp: i16, grid_scale: i64) -> f64 {
    let mut step = if (flags & BLOCK_FLAG_DECIMAL) != 0 {
        10.0f64.powi(i32::from(grid_exp))
    } else {
        ldexp(1.0, i32::from(grid_exp))
    };
    if (flags & BLOCK_FLAG_SCALED) != 0 {
        let num = (grid_scale & i64::from(SCALE_MASK)) as f64;
        let den = (grid_scale >> SCALE_SHIFT) as f64;
        step *= num / den;
    }
    step
}

/// Expresses `step` as an integer multiple of `2^planned_exp` when possible.
///
/// Returns integer multiple `M` in `[1, 65536]` if `step == M * 2^planned_exp` exactly, otherwise
/// `0`.
#[inline(always)]
pub fn step_multiple_of_planned(step: f64, planned_exp: i16) -> i32 {
    let ratio = ldexp(step, -i32::from(planned_exp));
    if ratio == ratio.floor() && ratio >= 1.0 && ratio <= f64::from(SCALE_MASK + 1) {
        ratio as i32
    } else {
        0
    }
}

/// Shifts a block's anchor to its reference index and centers `quantized` into signed `i16`.
///
/// For order 0, targets the trimmed mean index so residuals center around `0`; for orders 1–3,
/// targets `quantized[0]` so the first residual is `0`. Clamps the shift so every shifted index
/// lies in `[-32768, 32767]` and the updated anchor stays exact.
///
/// Returns `(new_anchor_index, new_anchor)`.
pub fn center_anchor(
    quantized: &mut [i32],
    order: u8,
    flags: u8,
    grid_exp: i16,
    mut anchor_index: i64,
    mut anchor: f64,
    grid_scale: i64,
) -> (i64, f64) {
    // 1. Scan max index and halved sum in 32K chunks (stays in i32 for SIMD vectorization).
    // 2. Pick the target shift: trimmed mean on a strided subsample for order 0, else q[0],
    //    clamped to [max_q - 32767, min(max_q, 32768)].
    // 3. Advance the integer or float64 anchor while preserving exactness, then subtract shift.
    let num_samples = quantized.len();
    if num_samples == 0 {
        return (anchor_index, anchor);
    }
    let mut max_q = 0i32;
    let mut total = 0i64;
    // Sum halved indices in 2^15-sample chunks so the inner accumulator stays in i32.
    for chunk in quantized.chunks(1 << 15) {
        let mut chunk_total = 0i32;
        let mut chunk_max = 0i32;
        for &q in chunk {
            chunk_max = chunk_max.max(q);
            chunk_total += q >> 1;
        }
        max_q = max_q.max(chunk_max);
        total += i64::from(chunk_total);
    }
    let max_index = i64::from(max_q);
    let low = (max_index - INT16_MAX).max(0);
    let high = max_index.min(-INT16_MIN);
    let n_i64 = num_samples as i64;
    let mut wanted = if order == 0 {
        (2 * total + n_i64 / 2) / n_i64
    } else {
        i64::from(quantized[0])
    };
    if order == 0 {
        // Refine with a trimmed mean over every TRIM_STRIDE-th sample so spikes do not pull the
        // center.
        let mean = wanted as i32;
        let sub_len = num_samples.div_ceil(TRIM_STRIDE);
        let mut abs_dev = 0i64;
        for &q in quantized.iter().step_by(TRIM_STRIDE) {
            abs_dev += i64::from((q - mean).abs());
        }
        let limit = TRIM_DEVIATIONS * (abs_dev as f64) / (sub_len as f64);
        let mut kept_sum = 0i64;
        let mut kept = 0i64;
        for &q in quantized.iter().step_by(TRIM_STRIDE) {
            if f64::from((q - mean).abs()) <= limit {
                kept_sum += i64::from(q);
                kept += 1;
            }
        }
        if kept > 0 {
            wanted = (2 * kept_sum + kept) / (2 * kept);
        }
    }
    let mut shift = wanted.clamp(low, high);
    if (flags & (BLOCK_FLAG_DECIMAL | BLOCK_FLAG_SCALED)) != 0 {
        let scale_num = if (flags & BLOCK_FLAG_SCALED) != 0 {
            grid_scale & i64::from(SCALE_MASK)
        } else {
            1
        };
        // Keep the integer anchor strictly below INDEX_LIMIT (2^52) so reconstruction stays exact.
        if (anchor_index + scale_num * shift).abs() >= INDEX_LIMIT {
            shift = low;
        }
        anchor_index += scale_num * shift;
    } else {
        let raw_anchor_index = ldexp(anchor, -i32::from(grid_exp));
        if raw_anchor_index == raw_anchor_index.floor()
            && raw_anchor_index.abs() < FLOAT64_EXACT_INT_LIMIT
        {
            let candidate = ldexp(raw_anchor_index + (shift as f64), i32::from(grid_exp)) + 0.0;
            if candidate.is_finite() {
                anchor = candidate;
            } else {
                // Near ±DBL_MAX, shifting to q[0] or the mean can overflow float64; fall back to
                // the minimum shift `low` required for i16 fit.
                shift = low;
                if shift != 0 {
                    anchor = ldexp(raw_anchor_index + (shift as f64), i32::from(grid_exp)) + 0.0;
                }
            }
        } else {
            // Unsnapped or huge-index anchor: shift only by the minimum required for i16 fit.
            shift = low;
            if shift != 0 {
                anchor =
                    2.0 * (0.5 * anchor + (shift as f64) * ldexp(1.0, i32::from(grid_exp) - 1));
            }
        }
    }
    if shift != 0 {
        let shift32 = shift as i32;
        for q in quantized.iter_mut() {
            *q -= shift32;
        }
    }
    (anchor_index, anchor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapped_exponent_and_decimal_detection() {
        let samples: Vec<f64> = (0..100).map(|i| (i as f64) * 0.1).collect();
        let exp = snapped_exponent_for_range(0.0, 9.9, 16);
        let mut out_q = vec![0i32; samples.len()];
        let (dec_exp, anchor_idx, _) =
            choose_decimal_or_binary_grid(&samples, 0.0, 9.9, exp, &mut out_q);
        assert_eq!(dec_exp, -1);
        assert_eq!(anchor_idx, 0);
        assert_eq!(out_q[99], 99);
    }

    #[test]
    fn tolerance_helpers() {
        assert_eq!(tolerance_exponent(0.0), NO_FLOOR_EXP);
        assert_eq!(tolerance_step(0.0), 0.0);
        assert_eq!(tolerance_exponent(0.5), 0);
        assert_eq!(tolerance_step(0.5), 1.0);
    }

    #[test]
    fn min_exponent_for_span_all_bits() {
        let spans = [
            1e-9,
            0.3,
            1.0,
            1.0 - 2.0f64.powi(-20),
            1000.0,
            65_535.0,
            65_535.6,
            7.0e12,
        ];
        for bits in 1u8..=16 {
            let limit = (1u32 << bits) as f64;
            for &span in &spans {
                let e = min_exponent_for_span(span, bits);
                assert!((ldexp(span, -e) + 0.5).floor() < limit);
                assert!((ldexp(span, -(e - 1)) + 0.5).floor() >= limit);
            }
        }
    }

    #[test]
    fn snapped_exponent_never_coarser_than_unsnapped() {
        let mut state = 0xCAFE_BABE_1234_5678u64;
        let mut next_u = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
        };

        for bits in [1u8, 2, 6, 12, 15, 16] {
            let limit = if bits < 16 {
                (1u32 << bits) as f64
            } else {
                ((1u32 << 16) - 1) as f64
            };
            for _ in 0..1000 {
                let exp1 = (next_u() * 10.0) as i32 - 5;
                let exp2 = (next_u() * 10.0) as i32 - 5;
                let lo = (next_u() * 2.0 - 1.0) * 10.0f64.powi(exp1);
                let hi = lo + (next_u().max(1e-9)) * 10.0f64.powi(exp2);
                let old = unsnapped_exponent_for_range(lo, hi, bits);
                let new = snapped_exponent_for_range(lo, hi, bits);
                assert!(
                    old - i16::from(bits < 16) <= new && new <= old + i16::from(bits == 16),
                    "bits={bits} old={old} new={new} lo={lo} hi={hi}"
                );
                assert!(grid_index(hi, new) - grid_index(lo, new) <= limit);
                assert!(grid_index(hi, new - 1) - grid_index(lo, new - 1) > limit);
            }
        }
    }

    #[test]
    fn fencepost_and_storage_edge_at_16_bits() {
        assert_eq!(snapped_exponent_for_range(1.0, 2.0, 12), -12);
        assert_eq!(snapped_exponent_for_range(1.0, 2.0, 16), -15);
        assert_eq!(snapped_exponent_for_range(0.0, 1.0, 12), -12);

        let step = pow2_exact(-10);
        let lo = 0.4 * step;
        let hi = 65_535.6 * step;
        assert_eq!(min_exponent_for_span(hi - lo, 16), -10);
        assert_eq!(snapped_exponent_for_range(lo, hi, 16), -9);

        let mut q = [0i32; 2];
        let e = snapped_exponent_for_range(lo, hi, 16);
        let anchor = quantize_power_of_two(&[lo, hi], lo, hi, e, &mut q);
        assert_eq!(anchor, grid_index(lo, e) * pow2_exact(i32::from(e)));
        assert_eq!(q[0], 0);
        assert!(q[1] <= 65_535);
    }

    #[test]
    fn minimum_halfway_between_grid_points_gets_zero_index() {
        for e in [-20i16, -10, -3, 0, 5] {
            let step = pow2_exact(i32::from(e));
            for base in [-7i32, -6, 0, 3, 4] {
                let lo = (f64::from(base) + 0.5) * step;
                let samples = [lo, lo + 100.0 * step, lo + 40_000.0 * step];
                let mut q = [0i32; 3];
                let base_idx = grid_index(lo, e);
                quantize_snapped(&samples, e, base_idx, &mut q);
                assert_eq!(q[0], 0);
                assert!(q.iter().all(|&v| v >= 0));
            }
        }
    }

    #[test]
    fn plan_base_exponent_precedence() {
        let lo = -40.0;
        let hi = 60.0;
        let fine = snapped_exponent_for_range(lo, hi, 16);
        let coarse = snapped_exponent_for_range(lo, hi, 6);
        assert_eq!(plan_base_exponent(lo, hi, 0.0, 0.0, 0.0, 6, 16), fine);
        // floor(log2(0.25 * 1.0)) = -2
        assert_eq!(plan_base_exponent(lo, hi, 1.0, 0.95, 0.25, 6, 16), -2);
        // Below noise gate: stays fine
        assert_eq!(plan_base_exponent(lo, hi, 1.0, 0.5, 0.25, 6, 16), fine);
        // min_bits caps the noise floor
        assert_eq!(plan_base_exponent(lo, hi, 1e6, 0.95, 0.25, 6, 16), coarse);
        // Constant block
        assert_eq!(plan_base_exponent(5.0, 5.0, 1.0, 0.95, 0.25, 6, 16), 0);
    }

    #[test]
    fn find_decimal_grid_exact_and_rejects_continuous() {
        for p in [-3i16, -1, 0, 2] {
            let ks: Vec<i64> = (0..200).map(|i| 5000 + (i % 40) - 20).collect();
            let k_min = *ks.iter().min().unwrap();
            let scale = 10.0f64.powi(i32::from(p));
            let x: Vec<f64> = ks
                .iter()
                .map(|&k| {
                    if p >= 0 {
                        (k as f64) * scale
                    } else {
                        (k as f64) / 10.0f64.powi(-i32::from(p))
                    }
                })
                .collect();
            let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let pow2_step = pow2_exact(min_exponent_for_span(hi - lo, 16));
            let mut q = vec![0i32; x.len()];
            let (got_p, base) = find_decimal_grid(&x, lo, hi, pow2_step, &mut q);
            assert_eq!(got_p, p);
            assert_eq!(base, k_min);
            for (i, &k) in ks.iter().enumerate() {
                assert_eq!(q[i], (k - k_min) as i32);
            }
        }

        // Continuous irrational signal rejected.
        let cont: Vec<f64> = (0..200).map(|i| (i as f64 * 0.17).sin()).collect();
        let lo = cont.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = cont.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pow2_step = pow2_exact(min_exponent_for_span(hi - lo, 16));
        let mut q = vec![0i32; cont.len()];
        assert_eq!(
            find_decimal_grid(&cont, lo, hi, pow2_step, &mut q).0,
            NO_DECIMAL
        );
    }
}
