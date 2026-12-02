// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Per-block and per-group value encoding kernels for float64 time-series compression.
//!
//! Combines block summary statistics, non-finite/outlier escaping, white-noise floor planning,
//! grid selection (binary, decimal, GCD-scaled, rational, and tolerance-scaled), predictor order
//! selection, modular 16-bit differencing, and soft per-group bit-budget reallocation in
//! [`encode_value_columns`].

use crate::basic_stats::{
    block_stats, estimate_residual_bits, zero_residual_fraction, UINT16_MASK,
};
use crate::compress::{self, ResidualLayout};
use crate::escapes::{
    collect_escaped_values, escape_outliers, hold_exception_samples, replace_nonfinite,
    ESCAPE_MAX_SHARE, ESCAPE_MIN_LEN,
};
use crate::extreme_magnitudes::{ldexp, pow2_exact, WIDE_RANGE};
use crate::format::{
    BlockColumns, BLOCK_FLAG_DECIMAL, BLOCK_FLAG_IRREGULAR_TIME, BLOCK_FLAG_ORDER,
    BLOCK_FLAG_SAMPLE_CODES, BLOCK_FLAG_SCALED, CODE_ESCAPE, CODE_ON_GRID, E_MAX, INDEX_LIMIT,
    MAX_BLOCKS, MAX_BLOCK_LEN, MAX_GROUP_SAMPLES, SCALED_E_MAX, SCALED_E_MIN, SCALED_P_MAX,
    SCALE_MASK, SCALE_SHIFT, SHORT_BLOCK_LEN,
};
use crate::grids::{
    block_grid_step, center_anchor, choose_decimal_or_binary_grid, common_trailing_zeros,
    floor_exponent, moved_off_tolerance_grid, on_binary_grid, plan_block_step,
    quantize_power_of_two, snap_anchor, snapped_exponent_for_range, span_binary_exponent,
    step_multiple_of_planned, tolerance_scaled_grid, GRIDS_DECIMAL, GRIDS_RATIONAL, NO_DECIMAL,
};
use crate::noise::estimate_block_noise;
use crate::rational::{
    detect_rational_grid, divide_indices_in_place, index_gcd, try_rational_grid, MAX_DECIMAL_FOLD,
};

/// Minimum regular block length eligible for noise-floor estimation.
pub const NOISE_MIN_LEN: usize = 128;

/// Maximum block length evaluated on every sample when selecting predictor order.
pub const PICK_LEN: usize = 256;

/// Number of evenly spread windows evaluated for predictor order on longer blocks.
pub const PICK_WINDOWS: usize = 8;

/// Samples per predictor-order evaluation window on longer blocks.
pub const PICK_WINDOW_LEN: usize = 32;

/// Half-range offset (`2^15`) used for symmetric modular wrapping into signed `i16`.
pub const INT16_WRAP_OFFSET: i32 = 32768;

/// Scalar configuration parameters for the value encoder.
#[derive(Debug, Clone, Copy)]
pub struct EncodeParams {
    /// Hard minimum quantization precision in bits (`1..=16`).
    pub min_bits: u8,
    /// Hard maximum quantization precision in bits (`min_bits..=16`).
    pub max_bits: u8,
    /// Bitmask of allowed predictor difference orders (bits 0–3 for orders 0–3).
    pub orders_mask: u8,
    /// White-noise floor multiplier (`0.0` disables the noise floor).
    pub noise_factor: f64,
    /// Soft per-group bit target per sample (`0.0` disables target reallocation).
    pub target_bits: f64,
    /// Active grid mode (`GRIDS_BINARY`, `GRIDS_DECIMAL`, or `GRIDS_RATIONAL`).
    pub grids: u8,
    /// Power-of-two exponent from `tolerance_exponent` (or `NO_FLOOR_EXP`).
    pub tolerance_exp: i16,
    /// Maximum step `2 * abs_tol` from `tolerance_step` (or `0.0`).
    pub tol_step: f64,
}

/// Per-block finite summary statistics computed during encoding.
#[derive(Debug, Clone)]
pub struct BlockStats {
    /// Minimum finite sample per block (`NaN` if empty or no finite samples).
    pub block_min: Vec<f64>,
    /// Maximum finite sample per block (`NaN` if empty or no finite samples).
    pub block_max: Vec<f64>,
    /// Mean finite sample per block (`NaN` if empty or no finite samples).
    pub block_mean: Vec<f64>,
}

/// Complete output of [`encode_value_columns`]: encoded block columns plus summary statistics.
#[derive(Debug, Clone)]
pub struct EncodedValueColumns {
    /// Per-block flags (value flags OR'd with any caller-supplied `time_flags`).
    pub block_flags: Vec<u8>,
    /// Per-block sample counts (`i64`, matching wire-format `BlockColumns`).
    pub block_sizes: Vec<i64>,
    /// Per-block grid exponents (`i64`, storing `i16` values).
    pub grid_exponents: Vec<i64>,
    /// Per-block packed `N | (D << 16)` grid scales (`0` if unscaled).
    pub grid_scales: Vec<i64>,
    /// Per-block anchors: integer `K0` for decimal/scaled grids, or IEEE-754 `f64` bits for
    /// unscaled power-of-two grids.
    pub block_anchors: Vec<i64>,
    /// Flattened per-sample modular 16-bit difference residuals.
    pub residuals: Vec<i16>,
    /// Flattened per-sample 2-bit exception codes (meaningful for flagged blocks).
    pub sample_codes: Vec<u8>,
    /// Escaped IEEE-754 float64 values in block/sample order (repeats collapsed).
    pub escaped_values: Vec<f64>,
    /// Per-block finite summary statistics.
    pub stats: BlockStats,
}

/// Reusable per-group scratch buffers avoiding per-block heap allocations.
struct EncoderScratch {
    quantized: Vec<i32>,
    rational: Vec<i32>,
    rational_index: Vec<f64>,
    held: Vec<f64>,
    noise_diffs: Vec<f64>,
    noise_weights: Vec<f64>,
    budget_residuals: Vec<i16>,
    /// `hold_block`'s held samples and codes (empty unless an upsert offers priors).
    hold_held: Vec<f64>,
    hold_codes: Vec<u8>,
}

impl EncoderScratch {
    /// Allocates scratch buffers sized for the longest block in the group.
    fn new(max_len: usize, use_target: bool, holding: bool) -> Self {
        let hold_len = if holding { max_len } else { 0 };
        Self {
            quantized: vec![0i32; max_len],
            rational: vec![0i32; max_len],
            rational_index: vec![0.0f64; max_len],
            held: vec![0.0f64; max_len],
            noise_diffs: vec![0.0f64; max_len],
            noise_weights: vec![0.0f64; max_len],
            budget_residuals: vec![0i16; if use_target { max_len } else { 0 }],
            hold_held: vec![0.0f64; hold_len],
            hold_codes: vec![0u8; hold_len],
        }
    }
}

/// Result of encoding a single block's grid parameters (before storing into group columns).
struct BlockEncoding {
    flags: u8,
    grid_exp: i16,
    anchor_index: i64,
    anchor: f64,
    grid_scale: i64,
}

/// A stored block's grid decision, offered to the encoder when an upsert re-encodes the block
/// with new samples (ENCODER.md §6): the grid kind (`BLOCK_FLAG_DECIMAL | BLOCK_FLAG_SCALED`
/// bits), exponent and scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockPrior {
    /// `flags & (BLOCK_FLAG_DECIMAL | BLOCK_FLAG_SCALED)` of the stored block.
    pub grid_kind: u8,
    /// The stored grid exponent.
    pub grid_exp: i16,
    /// The stored grid scale (`N | D << SCALE_SHIFT`, `0` when unscaled).
    pub grid_scale: i64,
}

/// Where a sample of a re-encoded block comes from: new, or kept from a stored block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleOrigin {
    /// A new sample: escaped or not by the usual outlier test.
    New,
    /// Kept from its stored block, on that block's grid.
    Kept,
    /// Kept from its stored block, where it was escaped.
    KeptEscaped,
}

/// Stored decisions to hold while re-encoding: one optional [`BlockPrior`] per block, and each
/// sample's [`SampleOrigin`] (both empty when no block has a prior).
#[derive(Clone, Copy, Debug, Default)]
pub struct Priors<'a> {
    /// Per block: the decision to hold, or `None` to decide afresh.
    pub blocks: &'a [Option<BlockPrior>],
    /// Per sample: new, or kept (escaped or not) from a stored block.
    pub origins: &'a [SampleOrigin],
}

// ======================================================================================
// Predictor order selection & modular differencing
// ======================================================================================

/// Computes exact sum and sum-of-squares for difference orders `0..=3` on `segment`
/// (`segment.len() >= 4`).
#[inline(always)]
fn order_sums(segment: &[i32]) -> [i64; 8] {
    let num_samples = segment.len();
    let mut sum_q = 0i64;
    let mut sum_sq_q = 0i64;
    let mut sum_sq_diff1 = 0i64;
    let mut sum_sq_diff2 = 0i64;
    let mut sum_sq_diff3 = 0i64;

    for &val32 in &segment[..3] {
        let val = i64::from(val32);
        sum_q += val;
        sum_sq_q += val * val;
    }
    for sample_idx in 1..3 {
        let diff = i64::from(segment[sample_idx]) - i64::from(segment[sample_idx - 1]);
        sum_sq_diff1 += diff * diff;
    }
    let diff_order2 = i64::from(segment[2]) - 2 * i64::from(segment[1]) + i64::from(segment[0]);
    sum_sq_diff2 += diff_order2 * diff_order2;

    // Zero-based offset slices avoid bounds checks so LLVM vectorizes the loop cleanly.
    let slice_0 = &segment[3..num_samples];
    let slice_1 = &segment[2..num_samples - 1];
    let slice_2 = &segment[1..num_samples - 2];
    let slice_3 = &segment[..num_samples - 3];
    for idx in 0..(num_samples - 3) {
        let a = slice_0[idx];
        let b = slice_1[idx];
        let c = slice_2[idx];
        let d = slice_3[idx];
        // Differences stay within i32 (|d3| < 2^19) before widening to i64.
        let diff1 = a - b;
        let diff2 = a - 2 * b + c;
        let diff3 = a - 3 * b + 3 * c - d;
        let a64 = i64::from(a);
        let d1 = i64::from(diff1);
        let d2 = i64::from(diff2);
        let d3 = i64::from(diff3);
        sum_q += a64;
        sum_sq_q += a64 * a64;
        sum_sq_diff1 += d1 * d1;
        sum_sq_diff2 += d2 * d2;
        sum_sq_diff3 += d3 * d3;
    }

    // Telescoping boundary identities give exact sums of orders 1–3 in O(1).
    let last = num_samples - 1;
    let sum_diff1 = i64::from(segment[last]) - i64::from(segment[0]);
    let sum_diff2 = (i64::from(segment[last]) - i64::from(segment[last - 1]))
        - (i64::from(segment[1]) - i64::from(segment[0]));
    let sum_diff3 = (i64::from(segment[last]) - 2 * i64::from(segment[last - 1])
        + i64::from(segment[last - 2]))
        - (i64::from(segment[2]) - 2 * i64::from(segment[1]) + i64::from(segment[0]));

    [
        sum_q,
        sum_sq_q,
        sum_diff1,
        sum_sq_diff1,
        sum_diff2,
        sum_sq_diff2,
        sum_diff3,
        sum_sq_diff3,
    ]
}

/// Selects the allowed predictor difference order (`0..=3`) minimizing residual variance.
pub fn select_predictor_order(quantized_samples: &[i32], orders_mask: u8) -> u8 {
    let num_samples = quantized_samples.len();
    let (num_windows, window_len) = if num_samples > PICK_LEN {
        (PICK_WINDOWS, PICK_WINDOW_LEN)
    } else {
        (1, num_samples)
    };
    let mut sums = [0i64; 8];
    for window_idx in 0..num_windows {
        let window_start = window_idx * (num_samples - window_len) / (num_windows - 1).max(1);
        let window_sums = order_sums(&quantized_samples[window_start..window_start + window_len]);
        for (dst, src) in sums.iter_mut().zip(window_sums.iter()) {
            *dst += *src;
        }
    }
    let mut best_order = 0u8;
    let mut min_variance = 1e300f64;
    for order_idx in 0..4usize {
        if ((orders_mask >> order_idx) & 1) == 0 {
            continue;
        }
        let valid_count = (num_windows * (window_len - order_idx)) as f64;
        let sum_diff_val = sums[2 * order_idx] as f64;
        let sum_sq_diff_val = sums[2 * order_idx + 1] as f64;
        let variance = (valid_count * sum_sq_diff_val - sum_diff_val * sum_diff_val)
            / (valid_count * valid_count);
        if variance < min_variance {
            best_order = order_idx as u8;
            min_variance = variance;
        }
    }
    best_order
}

/// Wraps an integer difference modularly into signed `i16` (`[-32768, 32767]`).
#[inline(always)]
fn wrap16(diff_val: i32) -> i16 {
    (((diff_val + INT16_WRAP_OFFSET) & UINT16_MASK) - INT16_WRAP_OFFSET) as i16
}

/// Computes `order`-th differences mod `2^16` of `quantized_samples` into `out_residuals`.
///
/// Precondition: `!quantized_samples.is_empty()` and `out_residuals.len() == quantized_samples.len()`.
pub fn compute_residuals(quantized_samples: &[i32], order: u8, out_residuals: &mut [i16]) {
    let num_samples = quantized_samples.len();
    out_residuals[0] = wrap16(quantized_samples[0]);
    match order {
        0 => {
            for (&q, out) in quantized_samples.iter().zip(out_residuals.iter_mut()) {
                *out = wrap16(q);
            }
        }
        1 => {
            for ((&curr, &prev), out) in quantized_samples[1..]
                .iter()
                .zip(quantized_samples[..num_samples - 1].iter())
                .zip(out_residuals[1..].iter_mut())
            {
                *out = wrap16(curr - prev);
            }
        }
        2 => {
            out_residuals[1] = wrap16(quantized_samples[1] - 2 * quantized_samples[0]);
            for (((&curr, &prev1), &prev2), out) in quantized_samples[2..]
                .iter()
                .zip(quantized_samples[1..num_samples - 1].iter())
                .zip(quantized_samples[..num_samples - 2].iter())
                .zip(out_residuals[2..].iter_mut())
            {
                *out = wrap16(curr - 2 * prev1 + prev2);
            }
        }
        _ => {
            out_residuals[1] = wrap16(quantized_samples[1] - 3 * quantized_samples[0]);
            out_residuals[2] =
                wrap16(quantized_samples[2] - 3 * quantized_samples[1] + 3 * quantized_samples[0]);
            for ((((&curr, &prev1), &prev2), &prev3), out) in quantized_samples[3..]
                .iter()
                .zip(quantized_samples[2..num_samples - 1].iter())
                .zip(quantized_samples[1..num_samples - 2].iter())
                .zip(quantized_samples[..num_samples - 3].iter())
                .zip(out_residuals[3..].iter_mut())
            {
                *out = wrap16(curr - 3 * prev1 + 3 * prev2 - prev3);
            }
        }
    }
}

// ======================================================================================
// Single-block grid selection & encoding
// ======================================================================================

/// Divides out a common integer factor from decimal grid indices when possible.
#[inline(always)]
fn try_scale_decimal_grid(
    quantized: &mut [i32],
    grid_exp: i16,
    anchor_index: i64,
) -> (u8, i16, i64, i64) {
    let gcd = index_gcd(quantized);
    if gcd > 1 && grid_exp <= SCALED_P_MAX + MAX_DECIMAL_FOLD {
        let fold = 10i64.pow((grid_exp - SCALED_P_MAX).max(0) as u32);
        if gcd * fold <= i64::from(SCALE_MASK) && (anchor_index * fold).abs() < INDEX_LIMIT {
            divide_indices_in_place(quantized, gcd);
            let scale = (gcd * fold) | (1i64 << SCALE_SHIFT);
            return (
                BLOCK_FLAG_SCALED,
                grid_exp.min(SCALED_P_MAX),
                anchor_index * fold,
                scale,
            );
        }
    }
    (0, grid_exp, anchor_index, 0)
}

/// Quantizes `samples` onto an absolute-tolerance scaled binary grid.
#[inline(always)]
fn quantize_tolerance_grid(
    samples: &[f64],
    tol_num: i64,
    tol_fine_exp: i16,
    tol_base: f64,
    out_quantized: &mut [i32],
) -> (u8, i16, i64, i64) {
    let fine_step = ldexp(1.0, i32::from(tol_fine_exp));
    let inv_step = 1.0 / ((tol_num as f64) * fine_step);
    let origin = tol_base * fine_step;
    for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
        *out = ((sample - origin) * inv_step + 0.5).floor() as i32;
    }
    (
        BLOCK_FLAG_SCALED,
        tol_fine_exp,
        tol_base as i64,
        tol_num | (1i64 << SCALE_SHIFT),
    )
}

/// Attempts GCD reduction, rational step search, or tolerance scaling on a binary grid.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn try_scale_binary_grid(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    mut quant_exp: i16,
    mut base_int: i64,
    tol_step: f64,
    scratch_quantized: &mut [i32],
    scratch_rational: &mut [i32],
    scratch_index: &mut [f64],
) -> (u8, i16, i64, i64) {
    let range_span = upper_bound - lower_bound;
    let mut gcd = index_gcd(scratch_quantized);
    // A common factor scales the grid only when the samples are exact on 2^quant_exp; indices of
    // rounded samples sharing one by chance (short blocks) go to the rational search instead.
    if gcd > 1 && on_binary_grid(samples, quant_exp) {
        let twos = common_trailing_zeros(gcd, base_int).min(E_MAX - quant_exp);
        if twos > 0 {
            divide_indices_in_place(scratch_quantized, 1i64 << twos);
            gcd >>= twos;
            base_int >>= twos;
            quant_exp += twos;
        }
        if gcd > 1
            && (SCALED_E_MIN..=SCALED_E_MAX).contains(&quant_exp)
            && base_int.abs() < INDEX_LIMIT
        {
            divide_indices_in_place(scratch_quantized, gcd);
            return (
                BLOCK_FLAG_SCALED,
                quant_exp,
                base_int,
                gcd | (1i64 << SCALE_SHIFT),
            );
        }
        return (0, quant_exp, 0, 0);
    }
    if gcd >= 1 && range_span < WIDE_RANGE && quant_exp >= SCALED_E_MIN {
        let mut found = detect_rational_grid(
            samples,
            lower_bound,
            upper_bound,
            ldexp(1.0, i32::from(quant_exp)),
            scratch_rational,
            scratch_index,
        );
        let (tol_num, tol_fine_exp, tol_base) =
            tolerance_scaled_grid(lower_bound, quant_exp, tol_step);
        if let Some(grid) = found {
            if tol_num != 0 {
                let unit = if grid.decimal {
                    10.0f64.powi(i32::from(grid.grid_exp))
                } else {
                    ldexp(1.0, i32::from(grid.grid_exp))
                };
                let found_step = f64::from(grid.scale_num) / f64::from(grid.scale_den) * unit;
                let tol_threshold = (tol_num as f64)
                    * ldexp(1.0, i32::from(tol_fine_exp))
                    * (1.0 + pow2_exact(-40));
                if !(found_step > tol_threshold) {
                    found = None;
                }
            }
        }
        if let Some(grid) = found {
            scratch_quantized.copy_from_slice(scratch_rational);
            let extra_flags = BLOCK_FLAG_SCALED | if grid.decimal { BLOCK_FLAG_DECIMAL } else { 0 };
            let scale = i64::from(grid.scale_num) | (i64::from(grid.scale_den) << SCALE_SHIFT);
            return (extra_flags, grid.grid_exp, grid.anchor_index, scale);
        }
        // Data already exact on 2^quant_exp (within tolerance by construction) keeps it, so
        // decoded data stays a fixed point rather than moving onto the coarser tolerance grid.
        if tol_num != 0 && !on_binary_grid(samples, quant_exp) {
            return quantize_tolerance_grid(
                samples,
                tol_num,
                tol_fine_exp,
                tol_base,
                scratch_quantized,
            );
        }
    }
    (0, quant_exp, 0, 0)
}

/// Encodes a single block: selects grid, quantizes, picks predictor order, centers anchor, and
/// computes modular 16-bit residuals.
#[allow(clippy::too_many_arguments)]
fn encode_block(
    samples: &[f64],
    lower_bound: f64,
    upper_bound: f64,
    mut quant_exp: i16,
    grids: u8,
    orders_mask: u8,
    scratch_quantized: &mut [i32],
    scratch_rational: &mut [i32],
    scratch_index: &mut [f64],
    out_residuals: &mut [i16],
    tol_step: f64,
) -> BlockEncoding {
    let mut flags = 0u8;
    let mut anchor = lower_bound;
    let mut grid_exp = quant_exp;
    let mut anchor_index = 0i64;
    let mut grid_scale = 0i64;
    let mut decimal_detected = false;
    let non_constant = upper_bound > lower_bound;
    let range_span = upper_bound - lower_bound;

    if grids >= GRIDS_DECIMAL && non_constant && range_span < WIDE_RANGE {
        let (mut decimal_exp, mut dec_anchor_index, next_quant_exp) = choose_decimal_or_binary_grid(
            samples,
            lower_bound,
            upper_bound,
            quant_exp,
            scratch_quantized,
        );
        quant_exp = next_quant_exp;
        if decimal_exp != NO_DECIMAL && tol_step > 0.0 && grids >= GRIDS_RATIONAL {
            let (tol_num, tol_fine_exp, _) =
                tolerance_scaled_grid(lower_bound, quant_exp, tol_step);
            if tol_num != 0
                && moved_off_tolerance_grid(
                    samples,
                    tol_num,
                    tol_fine_exp,
                    decimal_exp,
                    dec_anchor_index,
                    scratch_quantized,
                )
            {
                decimal_exp = NO_DECIMAL;
                dec_anchor_index = 0;
            }
        }
        anchor_index = dec_anchor_index;
        grid_exp = quant_exp;
        if decimal_exp != NO_DECIMAL {
            decimal_detected = true;
            grid_exp = decimal_exp;
            flags |= BLOCK_FLAG_DECIMAL;
        }
    }

    if decimal_detected {
        if grids >= GRIDS_RATIONAL {
            let (extra_flags, new_exp, new_anchor_index, new_scale) =
                try_scale_decimal_grid(scratch_quantized, grid_exp, anchor_index);
            flags |= extra_flags;
            grid_exp = new_exp;
            anchor_index = new_anchor_index;
            grid_scale = new_scale;
        }
    } else {
        anchor = quantize_power_of_two(
            samples,
            lower_bound,
            upper_bound,
            quant_exp,
            scratch_quantized,
        );
        let (_, base_index) = snap_anchor(lower_bound, upper_bound, quant_exp);
        // The base index must fit int64 exactly (NaN fails too): near-constant blocks plan steps
        // far below an ulp (|lower_bound| / 2^quant_exp past 2^63), and a saturating cast to
        // i64::MIN has 63 trailing zeros, which the common-factor fold would shift into a bogus
        // in-range anchor (-1000 +- 3 ulps decoded as -64).
        if grids >= GRIDS_RATIONAL && non_constant && base_index.abs() < pow2_exact(63) {
            let (extra_flags, new_exp, new_anchor_index, new_scale) = try_scale_binary_grid(
                samples,
                lower_bound,
                upper_bound,
                quant_exp,
                base_index as i64,
                tol_step,
                scratch_quantized,
                scratch_rational,
                scratch_index,
            );
            flags |= extra_flags;
            grid_exp = new_exp;
            anchor_index = new_anchor_index;
            grid_scale = new_scale;
        }
    }

    finish_block(
        scratch_quantized,
        orders_mask,
        flags,
        grid_exp,
        anchor_index,
        anchor,
        grid_scale,
        out_residuals,
    )
}

/// Picks the predictor order, centers the anchor, and computes residuals for a quantized block.
#[allow(clippy::too_many_arguments)]
fn finish_block(
    quantized: &mut [i32],
    orders_mask: u8,
    flags: u8,
    grid_exp: i16,
    anchor_index: i64,
    anchor: f64,
    grid_scale: i64,
    out_residuals: &mut [i16],
) -> BlockEncoding {
    // Predictor variance is invariant to constant shifts, so select order first.
    let selected_order = select_predictor_order(quantized, orders_mask);
    let (final_anchor_index, final_anchor) = center_anchor(
        quantized,
        selected_order,
        flags,
        grid_exp,
        anchor_index,
        anchor,
        grid_scale,
    );
    compute_residuals(quantized, selected_order, out_residuals);
    BlockEncoding {
        flags: flags | selected_order,
        grid_exp,
        anchor_index: final_anchor_index,
        anchor: final_anchor,
        grid_scale,
    }
}

/// Re-encodes a block on its stored decision ([`BlockPrior`] and the kept samples' stored
/// escapes; new samples alone get the usual outlier test), if that decision is admissible for
/// the block's current samples; `None` leaves it to the fresh path.
///
/// Admissible means the decision keeps every guarantee for the merged block:
/// - escapes within `1 / ESCAPE_MAX_SHARE`, and the bulk's index span within the `max_bits`
///   budget;
/// - a power-of-two step no coarser than the guarantee allows: the `min_bits` bound when a noise
///   floor could apply (`noise_factor > 0` and at least `NOISE_MIN_LEN` samples), else the
///   `max_bits` one, or the absolute tolerance's;
/// - on a decimal or scaled lattice, every sample within a quarter of the finer of its step and
///   the `max_bits` step, or (scaled lattices only) within half a step when that is inside the
///   absolute tolerance. Stored samples are on it exactly, so its step itself doesn't matter.
///
/// Constant bulks and bulks near float64's range limit (`WIDE_RANGE`) always take the fresh
/// path. The noise estimate, escape search and grid detection are skipped: those are the
/// decisions being held.
///
/// `samples` has non-finite samples held already; `codes` holds their codes and receives the
/// stored escapes on success (unchanged on `None`). `held` and `new_codes` are scratch.
#[allow(clippy::too_many_arguments)]
fn hold_block(
    samples: &[f64],
    codes: &mut [u8],
    has_codes: bool,
    stats: (f64, f64, f64),
    origins: &[SampleOrigin],
    prior: &BlockPrior,
    params: &EncodeParams,
    held: &mut [f64],
    new_codes: &mut [u8],
    quantized: &mut [i32],
    out_residuals: &mut [i16],
) -> Option<(BlockEncoding, bool, f64, f64)> {
    let n = samples.len();
    // New samples are escaped as a fresh encode would escape them (the stored floor isn't
    // known, so only the tolerance gates the gain); kept samples keep their stored status.
    new_codes.copy_from_slice(codes);
    if origins.contains(&SampleOrigin::New) && n >= ESCAPE_MIN_LEN {
        let (block_min, block_max, block_mean) = stats;
        let escaped = escape_outliers(
            samples,
            held,
            new_codes,
            has_codes,
            block_mean,
            block_min,
            block_max,
            params.tolerance_exp,
            params.max_bits,
            params.grids,
            quantized,
        )
        .0;
        if escaped {
            for (code, (&origin, &stored)) in
                new_codes.iter_mut().zip(origins.iter().zip(codes.iter()))
            {
                if origin != SampleOrigin::New {
                    *code = stored;
                }
            }
        }
    }
    let mut escapes = 0usize;
    for ((code, &origin), &value) in new_codes.iter_mut().zip(origins).zip(samples) {
        if origin == SampleOrigin::KeptEscaped && *code == CODE_ON_GRID && value.is_finite() {
            *code = CODE_ESCAPE;
        }
        escapes += usize::from(*code == CODE_ESCAPE && value.is_finite());
    }
    if escapes * ESCAPE_MAX_SHARE > n {
        return None;
    }
    let has_codes = new_codes.iter().any(|&c| c != CODE_ON_GRID);
    hold_exception_samples(samples, new_codes, held);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&value, &code) in held.iter().zip(new_codes.iter()) {
        if code == CODE_ON_GRID {
            lo = lo.min(value);
            hi = hi.max(value);
        }
    }
    let (lo, hi) = (lo + 0.0, hi + 0.0);
    if !(hi > lo) || !(hi - lo < WIDE_RANGE) {
        return None; // constant or extreme bulks take the fresh path
    }
    let fine_exp = snapped_exponent_for_range(lo, hi, params.max_bits);
    let floor_possible = params.noise_factor > 0.0 && n >= NOISE_MIN_LEN;
    let mut coarsest = if floor_possible {
        snapped_exponent_for_range(lo, hi, params.min_bits)
    } else {
        fine_exp
    };
    if params.tol_step > 0.0 {
        coarsest = coarsest.max(params.tolerance_exp);
    }
    let budget = if params.max_bits < 16 {
        1i64 << params.max_bits
    } else {
        i64::from(u16::MAX)
    };

    let (flags, grid_exp, anchor_index, anchor) = if prior.grid_kind == 0 {
        let exp = prior.grid_exp;
        if exp < fine_exp || exp > coarsest {
            return None;
        }
        let (_, base_index) = snap_anchor(lo, hi, exp);
        if !(base_index.abs() < pow2_exact(63)) {
            return None;
        }
        let anchor = quantize_power_of_two(held, lo, hi, exp, quantized);
        (0u8, exp, 0i64, anchor)
    } else {
        let decimal = (prior.grid_kind & BLOCK_FLAG_DECIMAL) != 0;
        let scaled = (prior.grid_kind & BLOCK_FLAG_SCALED) != 0;
        let (num, den) = if scaled {
            (
                (prior.grid_scale & i64::from(SCALE_MASK)) as u32,
                (prior.grid_scale >> SCALE_SHIFT) as u32,
            )
        } else {
            (1, 1)
        };
        let step = block_grid_step(prior.grid_kind, prior.grid_exp, prior.grid_scale);
        if !(step > 0.0) {
            return None;
        }
        // Kept samples are exact on the lattice whatever its step; new samples must come within
        // a quarter of the finer of its step and the max_bits step (as grid detection asks).
        // On a scaled lattice (guaranteed within half a step) inside the absolute tolerance,
        // any sample may round to it, as on the tolerance grid; an unscaled decimal grid keeps
        // its quarter-step guarantee.
        let mut tolerance = 0.25 * step.min(ldexp(1.0, i32::from(fine_exp)));
        if scaled && params.tol_step > 0.0 && step <= params.tol_step {
            tolerance = tolerance.max(0.5 * step);
        }
        let anchor_index = try_rational_grid(
            held,
            lo,
            decimal,
            prior.grid_exp,
            num,
            den,
            tolerance,
            quantized,
        )?;
        (prior.grid_kind, prior.grid_exp, anchor_index, lo)
    };
    let span = quantized
        .iter()
        .fold((i32::MAX, i32::MIN), |(a, b), &q| (a.min(q), b.max(q)));
    if i64::from(span.1) - i64::from(span.0) > budget {
        return None;
    }
    let enc = finish_block(
        quantized,
        params.orders_mask,
        flags,
        grid_exp,
        anchor_index,
        anchor,
        if flags & BLOCK_FLAG_SCALED != 0 {
            prior.grid_scale
        } else {
            0
        },
        out_residuals,
    );
    codes.copy_from_slice(new_codes);
    Some((enc, has_codes, lo, hi))
}

/// Encodes a block's anchor into the `i64` column as either an integer index or IEEE-754 `f64`
/// bits.
#[inline(always)]
fn encode_anchor_bits(flags: u8, anchor: f64, anchor_index: i64) -> i64 {
    if (flags & (BLOCK_FLAG_DECIMAL | BLOCK_FLAG_SCALED)) != 0 {
        anchor_index
    } else {
        anchor.to_bits() as i64
    }
}

/// Encodes a short block (`<= SHORT_BLOCK_LEN`) at order 0.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_short_block(
    block_samples: &[f64],
    block_min: f64,
    block_max: f64,
    max_bits: u8,
    grids: u8,
    tolerance_exp: i16,
    has_sample_codes: bool,
    block_quantized: &mut [i32],
    block_residuals: &mut [i16],
) -> (u8, i16, i64, f64) {
    let mut fine_exp = snapped_exponent_for_range(block_min, block_max, max_bits);
    if block_max > block_min && tolerance_exp > fine_exp {
        fine_exp = tolerance_exp.min(E_MAX);
    }
    let mut decimal_exp = NO_DECIMAL;
    let mut anchor_index = 0i64;
    if grids >= GRIDS_DECIMAL && block_max > block_min && block_max - block_min < WIDE_RANGE {
        let (dec_exp, dec_anchor_index, next_fine_exp) = choose_decimal_or_binary_grid(
            block_samples,
            block_min,
            block_max,
            fine_exp,
            block_quantized,
        );
        decimal_exp = dec_exp;
        anchor_index = dec_anchor_index;
        fine_exp = next_fine_exp;
    }
    let (mut flags, grid_exp, final_anchor_index, final_anchor) = if decimal_exp != NO_DECIMAL {
        let (idx, anch) = center_anchor(
            block_quantized,
            0,
            BLOCK_FLAG_DECIMAL,
            decimal_exp,
            anchor_index,
            0.0,
            0,
        );
        (BLOCK_FLAG_DECIMAL, decimal_exp, idx, anch)
    } else {
        let anch = quantize_power_of_two(
            block_samples,
            block_min,
            block_max,
            fine_exp,
            block_quantized,
        );
        let (idx, anch) = center_anchor(block_quantized, 0, 0, fine_exp, 0, anch, 0);
        (0u8, fine_exp, idx, anch)
    };
    compute_residuals(block_quantized, 0, block_residuals);
    if has_sample_codes {
        flags |= BLOCK_FLAG_SAMPLE_CODES;
    }
    (flags, grid_exp, final_anchor_index, final_anchor)
}

// ======================================================================================
// Soft bit-target budget allocation
// ======================================================================================

/// Allocates per-block bit coarsening increments to meet a soft group bit target.
///
/// Returns `true` if at least one block received a positive coarsening increment.
pub fn allocate_bit_reductions(
    estimated_bits: &[f64],
    current_exponents: &[i16],
    coarsest_exponents: &[i16],
    block_weights: &[i64],
    target_bits: f64,
    out_bit_reductions: &mut [i16],
) -> bool {
    let num_blocks = estimated_bits.len();
    let mut total_bits = 0.0;
    let mut total_weight = 0i64;
    for block_idx in 0..num_blocks {
        let weight = block_weights[block_idx];
        let headroom = coarsest_exponents[block_idx] - current_exponents[block_idx];
        let max_give = ((estimated_bits[block_idx] - 1.0).max(0.0) + 0.5).floor() as i16;
        out_bit_reductions[block_idx] = if weight > 0 {
            max_give.min(headroom)
        } else {
            0
        };
        total_bits += estimated_bits[block_idx] * (weight as f64);
        total_weight += weight;
    }
    let excess_bits = total_bits - target_bits * (total_weight as f64);
    if excess_bits <= 0.0 {
        return false;
    }
    let mut uniform_cap = 1i16;
    while uniform_cap < 16 {
        let mut saved_bits = 0i64;
        for block_idx in 0..num_blocks {
            saved_bits += i64::from(uniform_cap.min(out_bit_reductions[block_idx]))
                * block_weights[block_idx];
        }
        if (saved_bits as f64) >= excess_bits {
            break;
        }
        uniform_cap += 1;
    }
    let mut any_coarsened = false;
    for red in out_bit_reductions.iter_mut() {
        *red = uniform_cap.min(*red);
        any_coarsened |= *red > 0;
    }
    any_coarsened
}

/// Computes a block's budget bit-rate expressed at its planned power-of-two step.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn budget_bits_at_planned_step(
    flags: u8,
    grid_exp: i16,
    grid_scale: i64,
    planned_exp: i16,
    block_quantized: &[i32],
    block_residuals: &[i16],
    estimated_bits: f64,
    scratch_quantized: &mut [i32],
    scratch_residuals: &mut [i16],
) -> f64 {
    let step = block_grid_step(flags, grid_exp, grid_scale);
    let multiple = step_multiple_of_planned(step, planned_exp);
    if multiple == 1 {
        return estimated_bits;
    }
    if multiple > 1 {
        for (&q, dst) in block_quantized.iter().zip(scratch_quantized.iter_mut()) {
            *dst = q * multiple;
        }
        compute_residuals(
            scratch_quantized,
            flags & BLOCK_FLAG_ORDER,
            scratch_residuals,
        );
        return estimate_residual_bits(scratch_residuals);
    }
    estimated_bits
        + (step.log2() - f64::from(planned_exp)).max(0.0)
            * (1.0 - zero_residual_fraction(block_residuals))
}

/// Re-encodes blocks selected by [`allocate_bit_reductions`], rolling back any block whose
/// estimated residual bit rate did not strictly decrease.
#[allow(clippy::too_many_arguments)]
fn reencode_with_bit_reductions(
    samples: &[f64],
    sample_offsets: &[usize],
    bit_reductions: &[i16],
    block_exponents: &[i16],
    base_lower_bounds: &[f64],
    base_upper_bounds: &[f64],
    estimated_bits_per_block: &[f64],
    grids: u8,
    orders_mask: u8,
    scratch: &mut EncoderScratch,
    block_flags: &mut [u8],
    grid_exponents: &mut [i64],
    grid_scales: &mut [i64],
    block_anchors: &mut [i64],
    residuals: &mut [i16],
    sample_codes: &[u8],
) {
    let num_blocks = sample_offsets.len() - 1;
    for block_idx in 0..num_blocks {
        if bit_reductions[block_idx] <= 0 {
            continue;
        }
        let first_sample = sample_offsets[block_idx];
        let end_sample = sample_offsets[block_idx + 1];
        let block_len = end_sample - first_sample;
        let block_residuals = &mut residuals[first_sample..end_sample];
        let prev_flags = block_flags[block_idx];
        let prev_exp = grid_exponents[block_idx];
        let prev_scale = grid_scales[block_idx];
        let prev_anchor = block_anchors[block_idx];

        let backup_residuals = &mut scratch.budget_residuals[..block_len];
        backup_residuals.copy_from_slice(block_residuals);

        let has_sample_codes = (prev_flags & BLOCK_FLAG_SAMPLE_CODES) != 0;
        let block_samples: &[f64] = if has_sample_codes {
            // Re-replace exception samples identically to the first pass.
            hold_exception_samples(
                &samples[first_sample..end_sample],
                &sample_codes[first_sample..end_sample],
                &mut scratch.held[..block_len],
            );
            &scratch.held[..block_len]
        } else {
            &samples[first_sample..end_sample]
        };

        let target_exp = block_exponents[block_idx]
            .saturating_add(bit_reductions[block_idx])
            .min(E_MAX);
        let enc = encode_block(
            block_samples,
            base_lower_bounds[block_idx],
            base_upper_bounds[block_idx],
            target_exp,
            grids,
            orders_mask,
            &mut scratch.quantized[..block_len],
            &mut scratch.rational[..block_len],
            &mut scratch.rational_index[..block_len],
            block_residuals,
            0.0,
        );
        let new_flags = enc.flags
            | if has_sample_codes {
                BLOCK_FLAG_SAMPLE_CODES
            } else {
                0
            };
        if estimate_residual_bits(block_residuals) >= estimated_bits_per_block[block_idx] {
            block_flags[block_idx] = prev_flags;
            grid_exponents[block_idx] = prev_exp;
            grid_scales[block_idx] = prev_scale;
            block_anchors[block_idx] = prev_anchor;
            block_residuals.copy_from_slice(backup_residuals);
        } else {
            block_flags[block_idx] = new_flags;
            grid_exponents[block_idx] = i64::from(enc.grid_exp);
            grid_scales[block_idx] = enc.grid_scale;
            block_anchors[block_idx] = encode_anchor_bits(new_flags, enc.anchor, enc.anchor_index);
        }
    }
}

// ======================================================================================
// Block-group value encoding driver
// ======================================================================================

/// Validates `block_sizes` and returns cumulative `sample_offsets` of length `num_blocks + 1`
/// along with `max_block_len`.
fn validate_block_sizes(
    num_samples: usize,
    block_sizes: &[i64],
) -> Result<(Vec<usize>, usize), String> {
    let num_blocks = block_sizes.len();
    if num_blocks > MAX_BLOCKS {
        return Err(format!("too many blocks ({num_blocks} > {MAX_BLOCKS})"));
    }
    if num_samples > MAX_GROUP_SAMPLES {
        return Err(format!(
            "too many samples ({num_samples} > {MAX_GROUP_SAMPLES})"
        ));
    }
    let mut offsets = Vec::with_capacity(num_blocks + 1);
    offsets.push(0);
    let mut total = 0usize;
    let mut max_len = 0usize;
    for &size in block_sizes {
        if size < 0 || (size as usize) > MAX_BLOCK_LEN {
            return Err(format!(
                "block size {size} out of range 0..={MAX_BLOCK_LEN}"
            ));
        }
        let len = size as usize;
        total += len;
        max_len = max_len.max(len);
        offsets.push(total);
    }
    if total != num_samples {
        return Err(format!(
            "block sizes sum to {total}, expected {num_samples}"
        ));
    }
    Ok((offsets, max_len))
}

/// Encodes all blocks of a block group into columnar arrays, escaped values, and per-block
/// summary statistics.
///
/// For untimed groups, pass empty `ticks` and `time_flags`. For timed groups, pass `ticks` of
/// length `samples.len()` and `time_flags` of length `block_sizes.len()` (as produced by
/// `time::encode_times`); `time_flags` are OR'd into the returned `block_flags`.
pub fn encode_value_columns(
    samples: &[f64],
    block_sizes: &[i64],
    ticks: &[i64],
    time_flags: &[u8],
    params: &EncodeParams,
) -> Result<EncodedValueColumns, String> {
    encode_value_columns_holding(
        samples,
        block_sizes,
        ticks,
        time_flags,
        params,
        Priors::default(),
    )
}

/// [`encode_value_columns`], holding stored decisions where `priors` offers them and they're
/// admissible ([`hold_block`]); blocks under a bit target are always decided afresh.
pub fn encode_value_columns_holding(
    samples: &[f64],
    block_sizes: &[i64],
    ticks: &[i64],
    time_flags: &[u8],
    params: &EncodeParams,
    priors: Priors<'_>,
) -> Result<EncodedValueColumns, String> {
    if !priors.blocks.is_empty()
        && (priors.blocks.len() != block_sizes.len() || priors.origins.len() != samples.len())
    {
        return Err("priors don't match the blocks and samples".to_string());
    }
    let num_blocks = block_sizes.len();
    let num_samples = samples.len();
    let (sample_offsets, max_len) = validate_block_sizes(num_samples, block_sizes)?;
    let timed = !ticks.is_empty();
    if timed && ticks.len() != num_samples {
        return Err(format!(
            "ticks length {} does not match samples length {num_samples}",
            ticks.len()
        ));
    }
    if !time_flags.is_empty() && time_flags.len() != num_blocks {
        return Err(format!(
            "time_flags length {} does not match num_blocks {num_blocks}",
            time_flags.len()
        ));
    }

    let use_target = params.target_bits > 0.0;
    let mut scratch = EncoderScratch::new(max_len, use_target, !priors.blocks.is_empty());

    let mut out_block_flags = vec![0u8; num_blocks];
    let mut out_grid_exponents = vec![0i64; num_blocks];
    let mut out_grid_scales = vec![0i64; num_blocks];
    let mut out_block_anchors = vec![0i64; num_blocks];
    let mut out_residuals = vec![0i16; num_samples];
    let mut out_sample_codes = vec![0u8; num_samples];
    let mut out_block_minima = vec![0.0f64; num_blocks];
    let mut out_block_maxima = vec![0.0f64; num_blocks];
    let mut out_block_means = vec![0.0f64; num_blocks];

    // Kept escapes of held blocks, stored without re-rounding.
    let mut keep_exact = vec![
        false;
        if priors.blocks.is_empty() {
            0
        } else {
            num_samples
        }
    ];
    let mut block_exponents = vec![0i16; num_blocks];
    let mut coarsest_exponents = vec![0i16; num_blocks];
    let mut block_weights = vec![0i64; num_blocks];
    let mut base_lower_bounds = vec![0.0f64; num_blocks];
    let mut base_upper_bounds = vec![0.0f64; num_blocks];
    let mut estimated_bits_per_block = vec![0.0f64; num_blocks];
    let mut budget_bits = vec![0.0f64; num_blocks];

    for block_idx in 0..num_blocks {
        let first_sample = sample_offsets[block_idx];
        let end_sample = sample_offsets[block_idx + 1];
        let block_len = end_sample - first_sample;
        if block_len == 0 {
            out_block_minima[block_idx] = f64::NAN;
            out_block_maxima[block_idx] = f64::NAN;
            out_block_means[block_idx] = f64::NAN;
            continue;
        }

        let raw_block = &samples[first_sample..end_sample];
        let block_codes = &mut out_sample_codes[first_sample..end_sample];
        let block_residuals = &mut out_residuals[first_sample..end_sample];
        let block_quantized = &mut scratch.quantized[..block_len];

        let (mut block_min, mut block_max, mut block_mean, bad_sample_idx) = block_stats(raw_block);
        let mut has_sample_codes = bad_sample_idx.is_some();
        let mut finite_count = block_len;
        let mut use_held = false;
        if has_sample_codes {
            let (lo, hi, mean, count) =
                replace_nonfinite(raw_block, &mut scratch.held[..block_len], block_codes);
            block_min = lo;
            block_max = hi;
            block_mean = mean;
            finite_count = count;
            use_held = true;
        }
        // Canonicalize -0.0 to +0.0 so summary stats match decoder output.
        block_min += 0.0;
        block_max += 0.0;
        block_mean += 0.0;
        out_block_minima[block_idx] = block_min;
        out_block_maxima[block_idx] = block_max;
        out_block_means[block_idx] = block_mean;
        if has_sample_codes && finite_count == 0 {
            block_min = 0.0;
            block_max = 0.0;
        }

        if block_len <= SHORT_BLOCK_LEN {
            let block_samples = if use_held {
                &scratch.held[..block_len]
            } else {
                raw_block
            };
            let (flags, grid_exp, anchor_index, anchor) = encode_short_block(
                block_samples,
                block_min,
                block_max,
                params.max_bits,
                params.grids,
                params.tolerance_exp,
                has_sample_codes,
                block_quantized,
                block_residuals,
            );
            out_block_flags[block_idx] = flags;
            out_grid_exponents[block_idx] = i64::from(grid_exp);
            out_block_anchors[block_idx] = encode_anchor_bits(flags, anchor, anchor_index);
            continue;
        }

        if let Some(prior) = priors.blocks.get(block_idx).copied().flatten() {
            if !use_target && finite_count > 0 {
                let block_samples = if use_held {
                    &scratch.held[..block_len]
                } else {
                    raw_block
                };
                if let Some((enc, has_codes, _, _)) = hold_block(
                    block_samples,
                    block_codes,
                    has_sample_codes,
                    (block_min, block_max, block_mean),
                    &priors.origins[first_sample..end_sample],
                    &prior,
                    params,
                    &mut scratch.hold_held[..block_len],
                    &mut scratch.hold_codes[..block_len],
                    block_quantized,
                    block_residuals,
                ) {
                    let flags = enc.flags
                        | if has_codes {
                            BLOCK_FLAG_SAMPLE_CODES
                        } else {
                            0
                        };
                    out_block_flags[block_idx] = flags;
                    out_grid_exponents[block_idx] = i64::from(enc.grid_exp);
                    out_grid_scales[block_idx] = enc.grid_scale;
                    out_block_anchors[block_idx] =
                        encode_anchor_bits(flags, enc.anchor, enc.anchor_index);
                    for (keep, &origin) in keep_exact[first_sample..end_sample]
                        .iter_mut()
                        .zip(&priors.origins[first_sample..end_sample])
                    {
                        *keep = origin == SampleOrigin::KeptEscaped;
                    }
                    continue;
                }
            }
        }

        base_lower_bounds[block_idx] = block_min;
        base_upper_bounds[block_idx] = block_max;
        let mut noise_sigma = 0.0;
        let mut noise_rho = 0.0;
        let irregular = timed
            && !time_flags.is_empty()
            && (time_flags[block_idx] & BLOCK_FLAG_IRREGULAR_TIME) != 0;
        let block_ticks: &[i64] = if irregular {
            &ticks[first_sample..end_sample]
        } else {
            &[]
        };

        if params.noise_factor > 0.0 && block_max > block_min && block_len >= NOISE_MIN_LEN {
            let block_samples = if use_held {
                &scratch.held[..block_len]
            } else {
                raw_block
            };
            let min_sigma = ldexp(
                1.0,
                i32::from(snapped_exponent_for_range(
                    block_min,
                    block_max,
                    params.max_bits,
                )),
            ) / params.noise_factor;
            (noise_sigma, noise_rho) = estimate_block_noise(
                block_samples,
                if has_sample_codes { block_codes } else { &[] },
                block_ticks,
                span_binary_exponent(block_min, block_max),
                &mut scratch.noise_diffs[..block_len],
                &mut scratch.noise_weights[..block_len],
                min_sigma,
            );
        }

        if finite_count > 0 && block_len >= ESCAPE_MIN_LEN {
            let block_samples = if use_held {
                &scratch.held[..block_len]
            } else {
                raw_block
            };
            let (escaped, bulk_min, bulk_max) = escape_outliers(
                block_samples,
                &mut scratch.rational_index[..block_len],
                block_codes,
                has_sample_codes,
                block_mean,
                block_min,
                block_max,
                floor_exponent(params.noise_factor, noise_sigma, noise_rho)
                    .max(params.tolerance_exp),
                params.max_bits,
                params.grids,
                block_quantized,
            );
            if escaped {
                scratch.held[..block_len].copy_from_slice(&scratch.rational_index[..block_len]);
                use_held = true;
                block_min = bulk_min + 0.0;
                block_max = bulk_max + 0.0;
                base_lower_bounds[block_idx] = block_min;
                base_upper_bounds[block_idx] = block_max;
                has_sample_codes = true;
                if params.noise_factor > 0.0 && block_len >= NOISE_MIN_LEN && block_max > block_min
                {
                    let min_sigma = ldexp(
                        1.0,
                        i32::from(snapped_exponent_for_range(
                            block_min,
                            block_max,
                            params.max_bits,
                        )),
                    ) / params.noise_factor;
                    (noise_sigma, noise_rho) = estimate_block_noise(
                        &scratch.held[..block_len],
                        block_codes,
                        block_ticks,
                        span_binary_exponent(block_min, block_max),
                        &mut scratch.noise_diffs[..block_len],
                        &mut scratch.noise_weights[..block_len],
                        min_sigma,
                    );
                }
            }
        }

        let block_samples = if use_held {
            &scratch.held[..block_len]
        } else {
            raw_block
        };
        let (planned_exp, block_tol_step) = plan_block_step(
            block_samples,
            block_min,
            block_max,
            noise_sigma,
            noise_rho,
            params.noise_factor,
            params.min_bits,
            params.max_bits,
            params.tolerance_exp,
            params.tol_step,
        );
        block_exponents[block_idx] = planned_exp;

        let enc = encode_block(
            block_samples,
            block_min,
            block_max,
            planned_exp,
            params.grids,
            params.orders_mask,
            block_quantized,
            &mut scratch.rational[..block_len],
            &mut scratch.rational_index[..block_len],
            block_residuals,
            block_tol_step,
        );
        let flags = enc.flags
            | if has_sample_codes {
                BLOCK_FLAG_SAMPLE_CODES
            } else {
                0
            };
        out_block_flags[block_idx] = flags;
        out_grid_exponents[block_idx] = i64::from(enc.grid_exp);
        out_grid_scales[block_idx] = enc.grid_scale;
        out_block_anchors[block_idx] = encode_anchor_bits(flags, enc.anchor, enc.anchor_index);

        if use_target {
            coarsest_exponents[block_idx] =
                snapped_exponent_for_range(block_min, block_max, params.min_bits).max(planned_exp);
            estimated_bits_per_block[block_idx] = estimate_residual_bits(block_residuals);
            budget_bits[block_idx] = budget_bits_at_planned_step(
                flags,
                enc.grid_exp,
                enc.grid_scale,
                planned_exp,
                block_quantized,
                block_residuals,
                estimated_bits_per_block[block_idx],
                &mut scratch.rational[..block_len],
                &mut scratch.budget_residuals[..block_len],
            );
            block_weights[block_idx] = block_len as i64;
        }
    }

    if use_target {
        let mut bit_reductions = vec![0i16; num_blocks];
        if allocate_bit_reductions(
            &budget_bits,
            &block_exponents,
            &coarsest_exponents,
            &block_weights,
            params.target_bits,
            &mut bit_reductions,
        ) {
            reencode_with_bit_reductions(
                samples,
                &sample_offsets,
                &bit_reductions,
                &block_exponents,
                &base_lower_bounds,
                &base_upper_bounds,
                &estimated_bits_per_block,
                params.grids,
                params.orders_mask,
                &mut scratch,
                &mut out_block_flags,
                &mut out_grid_exponents,
                &mut out_grid_scales,
                &mut out_block_anchors,
                &mut out_residuals,
                &out_sample_codes,
            );
        }
    }

    if !time_flags.is_empty() {
        for (dst, &tf) in out_block_flags.iter_mut().zip(time_flags.iter()) {
            *dst |= tf;
        }
    }

    let escaped_values = collect_escaped_values(
        samples,
        &sample_offsets,
        &out_block_flags,
        &mut out_sample_codes,
        &out_block_minima,
        &out_block_maxima,
        params.max_bits,
        &keep_exact,
    );

    Ok(EncodedValueColumns {
        block_flags: out_block_flags,
        block_sizes: block_sizes.to_vec(),
        grid_exponents: out_grid_exponents,
        grid_scales: out_grid_scales,
        block_anchors: out_block_anchors,
        residuals: out_residuals,
        sample_codes: out_sample_codes,
        escaped_values,
        stats: BlockStats {
            block_min: out_block_minima,
            block_max: out_block_maxima,
            block_mean: out_block_means,
        },
    })
}

/// Encodes and zstd-compresses an untimed block group in a single pure-Rust pass.
///
/// Returns `(payload, block_stats)` where `payload` is the complete 8-byte header + zstd frame.
pub fn encode_untimed_group(
    samples: &[f64],
    block_sizes: &[i64],
    params: &EncodeParams,
    layout: ResidualLayout,
    flush: bool,
    zstd_levels: &[i32],
) -> Result<(Vec<u8>, BlockStats), String> {
    let encoded = encode_value_columns(samples, block_sizes, &[], &[], params)?;
    let columns = BlockColumns::new(
        &encoded.block_flags,
        &encoded.block_sizes,
        &encoded.grid_exponents,
        &encoded.grid_scales,
        &encoded.block_anchors,
        &encoded.residuals,
        &encoded.sample_codes,
        &encoded.escaped_values,
    )?;
    let payload = compress::compress_group(&columns, layout, flush, zstd_levels)?;
    Ok((payload, encoded.stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_group;
    use crate::grids::{GRIDS_RATIONAL, NO_FLOOR_EXP};

    #[test]
    fn encode_and_decode_roundtrip_untimed() {
        let samples: Vec<f64> = (0..1000).map(|i| 10.0 + (i as f64 * 0.02).sin()).collect();
        let params = EncodeParams {
            min_bits: 12,
            max_bits: 16,
            orders_mask: 0b1111,
            noise_factor: 0.25,
            target_bits: 0.0,
            grids: GRIDS_RATIONAL,
            tolerance_exp: NO_FLOOR_EXP,
            tol_step: 0.0,
        };
        let (payload, stats) = encode_untimed_group(
            &samples,
            &[500, 500],
            &params,
            ResidualLayout::Best,
            false,
            &[3],
        )
        .expect("encode should succeed");
        let decoded = decode_group(&payload).expect("decode should succeed");
        assert_eq!(decoded.values.len(), samples.len());
        assert_eq!(decoded.block_sizes, vec![500, 500]);
        assert!(stats.block_min[0] < stats.block_max[0]);
        for (&orig, &dec) in samples.iter().zip(decoded.values.iter()) {
            assert!((orig - dec).abs() < 1e-3);
        }
    }

    #[test]
    fn select_predictor_order_picks_expected_order() {
        // Constant has 0 variance at order 0; linear ramp has 0 variance at order 1 (ties go to
        // lowest order); quadratic has 0 variance at order 2; cubic has 0 variance at order 3.
        let constant = vec![42i32; 256];
        assert_eq!(select_predictor_order(&constant, 0b1111), 0);
        assert_eq!(select_predictor_order(&constant, 0b1010), 1);

        let linear: Vec<i32> = (0..1000).map(|i| i * 3 - 500).collect();
        assert_eq!(select_predictor_order(&linear, 0b1111), 1);
        assert_eq!(select_predictor_order(&linear, 0b1100), 2);

        let quad: Vec<i32> = (0..100).map(|i| i * i).collect();
        assert_eq!(select_predictor_order(&quad, 0b1111), 2);
        assert_eq!(select_predictor_order(&quad, 0b1011), 3);

        let cubic: Vec<i32> = (0..40).map(|i| i * i * i).collect();
        assert_eq!(select_predictor_order(&cubic, 0b1111), 3);

        // Very short slice (4 samples) still respects orders_mask.
        let short = [10i32, 20, 30, 40];
        assert_eq!(select_predictor_order(&short, 0b0110), 1);
        assert_eq!(select_predictor_order(&short, 0b1001), 3);
    }

    #[test]
    fn compute_residuals_and_integrate_mod_2_16() {
        use crate::decoder::integrate_residuals;

        let mut state = 0xDEAD_BEEF_1234_5678u64;
        let q: Vec<i32> = (0..1000)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) as i16) as i32
            })
            .collect();

        for order in 0u8..=3 {
            let mut resid = vec![0i16; q.len()];
            compute_residuals(&q, order, &mut resid);
            let mut reconstructed: Vec<i32> = resid.iter().map(|&r| i32::from(r)).collect();
            integrate_residuals(&mut reconstructed, order);
            assert_eq!(reconstructed, q, "order {order} roundtrip mismatch");
        }
    }

    #[test]
    fn allocate_bit_reductions_weighted_and_clamped() {
        let h = [10.0, 10.0, 0.5, 6.0, 1.2];
        let e = [0i16; 5];
        let ec = [8i16; 5];
        let w = [1i64; 5];
        let mut k = [0i16; 5];

        // Budget 5 * 5 = 25 of 27.7: k = 1 saves 3 >= 2.7.
        assert!(allocate_bit_reductions(&h, &e, &ec, &w, 5.0, &mut k));
        assert_eq!(k, [1, 1, 0, 1, 0]);

        // Excess 12.7: k = 5 saves 13, k = 4 saves 12.
        assert!(allocate_bit_reductions(&h, &e, &ec, &w, 3.0, &mut k));
        assert_eq!(k, [5, 5, 0, 5, 0]);

        // Under budget: returns false.
        assert!(!allocate_bit_reductions(&h, &e, &ec, &w, 6.0, &mut k));

        // Block 0 has headroom of only 1 bit: k = 7 saves 1 + 7 + 5 = 13 >= 12.7.
        let ec_capped = [1i16, 8, 8, 8, 8];
        assert!(allocate_bit_reductions(&h, &e, &ec_capped, &w, 3.0, &mut k));
        assert_eq!(k, [1, 7, 0, 5, 0]);

        // Weighted by block size: block 1 has weight 3, block 3 excluded (weight 0).
        let w_weighted = [1i64, 3, 1, 0, 1];
        assert!(allocate_bit_reductions(
            &h,
            &e,
            &ec,
            &w_weighted,
            5.0,
            &mut k
        ));
        assert_eq!(k, [3, 3, 0, 0, 0]);
    }

    #[test]
    fn target_bits_coarsens_and_ignores_short_blocks() {
        // Quarter-step random walk with ~11 bits/sample, capped to 6 bits/sample.
        let mut state = 42u64;
        let mut acc = 0.0f64;
        let mut walk = Vec::with_capacity(1000);
        for _ in 0..1000 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
            acc += u * 400.0;
            walk.push((acc * 4.0).round() / 4.0);
        }

        let exact_params = EncodeParams {
            min_bits: 1,
            max_bits: 16,
            orders_mask: 0b1111,
            noise_factor: 0.0,
            target_bits: 0.0,
            grids: GRIDS_RATIONAL,
            tolerance_exp: NO_FLOOR_EXP,
            tol_step: 0.0,
        };
        let capped_params = EncodeParams {
            target_bits: 6.0,
            ..exact_params
        };
        let exact = encode_value_columns(&walk, &[1000], &[], &[], &exact_params).unwrap();
        let capped = encode_value_columns(&walk, &[1000], &[], &[], &capped_params).unwrap();
        assert_eq!(exact.grid_exponents[0], -2);
        assert!(capped.grid_exponents[0] > exact.grid_exponents[0]);

        // Adding short and empty blocks must not change the analyzed block's target allocation.
        let mut padded = walk.clone();
        padded.extend_from_slice(&[0.0; 5]);
        let mixed = encode_value_columns(&padded, &[1000, 5, 0], &[], &[], &capped_params).unwrap();
        assert_eq!(mixed.residuals[..1000], capped.residuals);
        assert_eq!(mixed.grid_exponents[0], capped.grid_exponents[0]);
    }
}
