// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Unified 2-bit sample exception codes and escaped float64 value decoding.
//!
//! Every block flagged with `BLOCK_FLAG_SAMPLE_CODES` carries two bit planes assigning each sample
//! one of four 2-bit codes:
//! - `00` (`CODE_ON_GRID`): quantized on the block's grid;
//! - `01` (`CODE_NAN`): canonical quiet NaN;
//! - `10` (`CODE_ESCAPE`): next float64 in the group's byte-planed `escaped_values` trailer;
//! - `11` (`CODE_REPEAT_ESCAPE`): repeats the block's previous escaped float64 value.

use crate::basic_stats::sum_squares;
use crate::bitpacking::unpack_sample_code;
use crate::extreme_magnitudes::{ldexp, mean_by_division, WIDE_RANGE};
use crate::format::{
    sample_code_planes_start, BodyLayout, BLOCK_FLAG_SAMPLE_CODES, BYTES_PER_ESCAPED_VALUE,
    CODE_ESCAPE, CODE_NAN, CODE_ON_GRID, CODE_REPEAT_ESCAPE, SAMPLES_PER_PLANE_BYTE,
};
use crate::grids::{
    choose_decimal_or_binary_grid, snapped_exponent_for_range, GRIDS_DECIMAL, NO_DECIMAL,
};
use crate::noise::MAD_TO_SD;

/// Minimum block length eligible for finite-outlier escaping.
pub const ESCAPE_MIN_LEN: usize = 16;

/// Mean proximity to either range endpoint (as a fraction of span) that triggers outlier
/// inspection.
pub const ESCAPE_TRIGGER: f64 = 0.05;

/// Range-to-standard-deviation ratio that also triggers outlier inspection (two-sided outliers).
pub const ESCAPE_RANGE_SPREAD: f64 = 16.0;

/// Cutoff in robust standard deviations from the trimmed center beyond which samples are outliers.
pub const ESCAPE_DEVIATIONS: f64 = 16.0;

/// Maximum fraction denominator: at most `1 / ESCAPE_MAX_SHARE` of a block may be escaped.
pub const ESCAPE_MAX_SHARE: usize = 16;

/// Minimum bit-precision gain (`2^ESCAPE_MIN_GAIN` finer bulk step) required to escape outliers.
pub const ESCAPE_MIN_GAIN: i16 = 2;

/// Classifies non-finite samples and replaces them via sample-and-hold.
///
/// Each non-finite sample is substituted in `out_held_samples` by the preceding finite sample
/// (or the block's first finite sample for leading runs; `0.0` if none are finite).
///
/// Returns `(min_val, max_val, mean_val, finite_count)` computed over finite samples only (all
/// `NaN` with count `0` when no sample is finite).
pub fn replace_nonfinite(
    samples: &[f64],
    out_held_samples: &mut [f64],
    out_codes: &mut [u8],
) -> (f64, f64, f64, usize) {
    // Find the first finite sample to seed leading non-finite runs, then make one pass to classify
    // codes, hold values, and accumulate finite summary statistics.
    let mut prev_finite_val = samples
        .iter()
        .copied()
        .find(|v| v.is_finite())
        .unwrap_or(0.0);
    let mut min_val = prev_finite_val;
    let mut max_val = prev_finite_val;
    let mut accum_sum = 0.0;
    let mut finite_count = 0usize;

    for ((&val, held), code) in samples
        .iter()
        .zip(out_held_samples.iter_mut())
        .zip(out_codes.iter_mut())
    {
        if val.is_finite() {
            prev_finite_val = val;
            min_val = min_val.min(val);
            max_val = max_val.max(val);
            accum_sum += val;
            finite_count += 1;
            *code = CODE_ON_GRID;
        } else {
            *code = if val.is_nan() { CODE_NAN } else { CODE_ESCAPE };
        }
        *held = prev_finite_val;
    }

    if finite_count == 0 {
        return (f64::NAN, f64::NAN, f64::NAN, 0);
    }
    let mut mean_val = accum_sum / (finite_count as f64);
    if !mean_val.is_finite() {
        mean_val = mean_by_division(samples, finite_count);
    }
    (min_val, max_val, mean_val, finite_count)
}

/// Replaces every non-on-grid sample with the nearest preceding on-grid sample.
///
/// Leading exception runs take the block's first on-grid sample (or `0.0` if none exist).
pub fn hold_exception_samples(samples: &[f64], codes: &[u8], out_held: &mut [f64]) {
    let mut previous = samples
        .iter()
        .zip(codes.iter())
        .find_map(|(&val, &code)| (code == CODE_ON_GRID).then_some(val))
        .unwrap_or(0.0);
    for ((&val, &code), dst) in samples.iter().zip(codes.iter()).zip(out_held.iter_mut()) {
        if code == CODE_ON_GRID {
            previous = val;
        }
        *dst = previous;
    }
}

/// Checks whether every on-grid sample equals the float64 nearest `k * 10^decimal_exp`.
#[inline(always)]
fn on_decimal_grid(samples: &[f64], codes: &[u8], has_codes: bool, decimal_exp: i16) -> bool {
    if decimal_exp < 0 {
        let divisor = 10.0f64.powi(-i32::from(decimal_exp));
        for (idx, &value) in samples.iter().enumerate() {
            if has_codes && codes[idx] != CODE_ON_GRID {
                continue;
            }
            if (value * divisor).round_ties_even() / divisor != value {
                return false;
            }
        }
    } else {
        let multiplier = 10.0f64.powi(i32::from(decimal_exp));
        for (idx, &value) in samples.iter().enumerate() {
            if has_codes && codes[idx] != CODE_ON_GRID {
                continue;
            }
            if (value / multiplier).round_ties_even() * multiplier != value {
                return false;
            }
        }
    }
    true
}

/// Checks whether every on-grid sample is an exact multiple of `2^quant_exp`.
#[inline(always)]
fn on_binary_grid_masked(samples: &[f64], codes: &[u8], has_codes: bool, quant_exp: i16) -> bool {
    let neg_exp = -i32::from(quant_exp);
    for (idx, &sample) in samples.iter().enumerate() {
        if has_codes && codes[idx] != CODE_ON_GRID {
            continue;
        }
        let scaled = ldexp(sample, neg_exp);
        if scaled != scaled.floor() {
            return false;
        }
    }
    true
}

/// Checks whether a block's mean skew or range-to-SD ratio warrants full outlier inspection.
#[inline(always)]
fn triggers_outlier_check(
    samples: &[f64],
    codes: &[u8],
    has_codes: bool,
    mean: f64,
    lower_bound: f64,
    upper_bound: f64,
    span: f64,
) -> bool {
    // Fast O(1) trigger: one-sided outliers pull the mean within ESCAPE_TRIGGER of one end.
    let trigger = std::env::var("FX_TRIGGER").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(ESCAPE_TRIGGER);
    if mean - lower_bound < trigger * span || upper_bound - mean < trigger * span {
        return true;
    }
    // Secondary trigger for symmetric/two-sided outliers: range exceeds ESCAPE_RANGE_SPREAD * SD.
    let (squares, count) = if has_codes {
        let mut sq = 0.0;
        let mut cnt = 0usize;
        for (&val, &code) in samples.iter().zip(codes.iter()) {
            if code == CODE_ON_GRID {
                let dev = val - mean;
                sq += dev * dev;
                cnt += 1;
            }
        }
        (sq, cnt)
    } else {
        (sum_squares(samples, mean), samples.len())
    };
    span * span > ESCAPE_RANGE_SPREAD * ESCAPE_RANGE_SPREAD * squares / (count.max(1) as f64)
}

/// Estimates a robust center and MAD of on-grid samples via three iterative trimming passes.
///
/// Returns `Some((center, mad))` or `None` if no on-grid samples remain.
#[inline(always)]
fn trimmed_center_and_mad(
    samples: &[f64],
    codes: &[u8],
    has_codes: bool,
    initial_center: f64,
) -> Option<(f64, f64)> {
    let mut center_val = initial_center;
    let mut deviation = 0.0;
    for _ in 0..3 {
        let mut total = 0.0;
        let mut count = 0usize;
        for (idx, &val) in samples.iter().enumerate() {
            if !has_codes || codes[idx] == CODE_ON_GRID {
                total += (val - center_val).abs();
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let limit = 4.0 * MAD_TO_SD * total / (count as f64);
        let mut kept_sum = 0.0;
        let mut kept = 0usize;
        deviation = 0.0;
        for (idx, &val) in samples.iter().enumerate() {
            if !has_codes || codes[idx] == CODE_ON_GRID {
                let dev = (val - center_val).abs();
                if dev <= limit {
                    kept_sum += val;
                    deviation += dev;
                    kept += 1;
                }
            }
        }
        if kept == 0 {
            return None;
        }
        center_val = kept_sum / (kept as f64);
        deviation /= kept as f64;
    }
    Some((center_val, deviation))
}

/// Escapes finite outliers in a block when doing so meaningfully refines the bulk step.
///
/// Escaped samples are tagged `CODE_ESCAPE` in `codes` and sample-and-held into `held` so the
/// block can be quantized over the narrower bulk range `[bulk_min, bulk_max]`.
///
/// Returns `(escaped, bulk_min, bulk_max)`. When `escaped` is `false`, returns
/// `(false, lower_bound, upper_bound)` and leaves `codes` and `held` unchanged.
#[allow(clippy::too_many_arguments)]
pub fn escape_outliers(
    samples: &[f64],
    held: &mut [f64],
    codes: &mut [u8],
    has_codes: bool,
    mean: f64,
    lower_bound: f64,
    upper_bound: f64,
    floor_exp: i16,
    max_bits: u8,
    grids: u8,
    scratch_quantized: &mut [i32],
) -> (bool, f64, f64) {
    // 1. Check cheap prerequisites (length, finite positive span, floor headroom, skew/spread
    //    trigger).
    // 2. Estimate trimmed center and MAD, count samples beyond ESCAPE_DEVIATIONS robust sigmas,
    //    and verify both outlier share <= 1 / ESCAPE_MAX_SHARE and >= ESCAPE_MIN_GAIN bit
    //    refinement.
    // 3. Skip blocks already exact on their full-range binary or decimal grid; otherwise mark
    //    outliers as CODE_ESCAPE and re-hold all coded samples strictly inside the bulk range.
    let num_samples = samples.len();
    let span = upper_bound - lower_bound;
    if num_samples < ESCAPE_MIN_LEN || !(span > 0.0) || !span.is_finite() {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }
    let old_exp = snapped_exponent_for_range(lower_bound, upper_bound, max_bits);
    if old_exp - floor_exp < ESCAPE_MIN_GAIN {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }
    if !triggers_outlier_check(
        samples,
        codes,
        has_codes,
        mean,
        lower_bound,
        upper_bound,
        span,
    ) {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }
    let Some((center_val, deviation)) = trimmed_center_and_mad(samples, codes, has_codes, mean)
    else {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    };
    let threshold = ESCAPE_DEVIATIONS * MAD_TO_SD * deviation;
    if !threshold.is_finite() || threshold < 0.0 {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }

    // Measure outlier count and bulk bounds without mutating codes yet.
    let mut num_escaped = 0usize;
    let mut bulk_min = f64::INFINITY;
    let mut bulk_max = f64::NEG_INFINITY;
    for (idx, &value) in samples.iter().enumerate() {
        if has_codes && codes[idx] != CODE_ON_GRID {
            continue;
        }
        if (value - center_val).abs() > threshold {
            num_escaped += 1;
        } else {
            bulk_min = bulk_min.min(value);
            bulk_max = bulk_max.max(value);
        }
    }
    if num_escaped == 0 || num_escaped * ESCAPE_MAX_SHARE > num_samples || !(bulk_max >= bulk_min) {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }
    let new_exp = if bulk_max > bulk_min {
        snapped_exponent_for_range(bulk_min, bulk_max, max_bits)
    } else {
        old_exp - ESCAPE_MIN_GAIN
    };
    if old_exp - new_exp.max(floor_exp) < ESCAPE_MIN_GAIN {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }

    // Do not escape samples when the full-range grid already represents the entire block exactly.
    if on_binary_grid_masked(samples, codes, has_codes, old_exp) {
        { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
    }
    if grids >= GRIDS_DECIMAL && span < WIDE_RANGE {
        let (decimal_exp, _, _) = choose_decimal_or_binary_grid(
            samples,
            lower_bound,
            upper_bound,
            old_exp,
            scratch_quantized,
        );
        if decimal_exp != NO_DECIMAL && on_decimal_grid(samples, codes, has_codes, decimal_exp) {
            { if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: exit at line {}", line!()); } return (false, lower_bound, upper_bound); }
        }
    }

    // Commit outlier codes and re-hold every exception sample from the bulk so leading outliers
    // and non-finite runs after an outlier stay within [bulk_min, bulk_max].
    if !has_codes {
        codes.fill(CODE_ON_GRID);
    }
    for (&val, code) in samples.iter().zip(codes.iter_mut()) {
        if *code == CODE_ON_GRID && (val - center_val).abs() > threshold {
            *code = CODE_ESCAPE;
        }
    }
    hold_exception_samples(samples, codes, held);
    if std::env::var_os("FX_TRACE").is_some() { eprintln!("escape: escaped, old_exp {old_exp} new_exp {new_exp} floor {floor_exp}"); }
    (true, bulk_min, bulk_max)
}

/// Collects escaped float64 values in block/sample order and collapses consecutive repeats.
///
/// Values exact in float32 (such as `±inf` and common sentinel codes) are stored verbatim; other
/// finite values are rounded to the block's full-range `max_bits` step. Consecutive identical
/// escaped values within the same block are rewritten to `CODE_REPEAT_ESCAPE` in `in_out_codes`.
pub fn collect_escaped_values(
    samples: &[f64],
    sample_offsets: &[usize],
    block_flags: &[u8],
    in_out_codes: &mut [u8],
    block_min: &[f64],
    block_max: &[f64],
    max_bits: u8,
) -> Vec<f64> {
    if !block_flags
        .iter()
        .any(|&f| (f & BLOCK_FLAG_SAMPLE_CODES) != 0)
    {
        return Vec::new();
    }
    let mut values = Vec::new();
    let num_blocks = block_flags.len();
    for block_idx in 0..num_blocks {
        if (block_flags[block_idx] & BLOCK_FLAG_SAMPLE_CODES) == 0 {
            continue;
        }
        let first = sample_offsets[block_idx];
        let end = sample_offsets[block_idx + 1];
        let mut exp_cached: Option<i16> = None;
        let mut previous_value: Option<f64> = None;
        for pos in first..end {
            if in_out_codes[pos] != CODE_ESCAPE {
                continue;
            }
            let mut value = samples[pos];
            // Round non-float32 finite outliers to the full-range max_bits grid so low mantissa
            // bytes zero out.
            if value.is_finite() && f64::from(value as f32) != value {
                let exp = *exp_cached.get_or_insert_with(|| {
                    snapped_exponent_for_range(block_min[block_idx], block_max[block_idx], max_bits)
                });
                let rounded = ldexp(
                    ldexp(value, -i32::from(exp)).round_ties_even(),
                    i32::from(exp),
                );
                if rounded.is_finite() {
                    value = rounded;
                }
            }
            if previous_value.is_some_and(|prev| value == prev) {
                in_out_codes[pos] = CODE_REPEAT_ESCAPE;
                continue;
            }
            values.push(value);
            previous_value = Some(value);
        }
    }
    values
}

/// Merges carried-over old block escapes with newly encoded block escapes in final block order.
///
/// `indices` is a strictly increasing list of replaced/appended block indices whose encoded data
/// lives in `new_flags`, `new_codes`, `new_escapes`, and `new_sample_offsets`.
#[allow(clippy::too_many_arguments)]
pub fn splice_escaped_values(
    old_escapes: &[f64],
    old_escape_offsets: &[usize],
    num_old_blocks: usize,
    num_blocks: usize,
    indices: &[usize],
    new_flags: &[u8],
    new_codes: &[u8],
    new_escapes: &[f64],
    new_sample_offsets: &[usize],
) -> Vec<f64> {
    if old_escapes.is_empty() && new_escapes.is_empty() {
        return Vec::new();
    }
    let mut new_esc_offsets = Vec::with_capacity(indices.len() + 1);
    new_esc_offsets.push(0usize);
    let mut total = 0usize;
    for rank in 0..indices.len() {
        if (new_flags[rank] & BLOCK_FLAG_SAMPLE_CODES) != 0 {
            let first = new_sample_offsets[rank];
            let end = new_sample_offsets[rank + 1];
            total += new_codes[first..end]
                .iter()
                .filter(|&&c| c == CODE_ESCAPE)
                .count();
        }
        new_esc_offsets.push(total);
    }

    let mut rank_of = vec![None; num_blocks];
    for (rank, &block_idx) in indices.iter().enumerate() {
        rank_of[block_idx] = Some(rank);
    }

    let mut merged = Vec::with_capacity(old_escapes.len() + new_escapes.len());
    for (block_idx, rank_opt) in rank_of.iter().enumerate() {
        if let Some(rank) = *rank_opt {
            merged
                .extend_from_slice(&new_escapes[new_esc_offsets[rank]..new_esc_offsets[rank + 1]]);
        } else if block_idx < num_old_blocks {
            merged.extend_from_slice(
                &old_escapes[old_escape_offsets[block_idx]..old_escape_offsets[block_idx + 1]],
            );
        }
    }
    merged
}

/// Computes each block's starting offset in the `escaped_values` trailer and validates that no
/// block uses `CODE_REPEAT_ESCAPE` before its first `CODE_ESCAPE`.
///
/// Returns `Some(escape_offsets)` of length `num_blocks + 1` on success, or `None` if any block
/// repeats an escape before its first escape.
pub fn count_block_escapes(body: &[u8], layout: &BodyLayout, has_time: bool) -> Option<Vec<usize>> {
    let num_blocks = layout.sample_offsets.len() - 1;
    let total_plane_bytes = layout.total_plane_bytes();
    let total_code_plane_bytes = layout.total_code_plane_bytes();
    let code_start = sample_code_planes_start(num_blocks, total_plane_bytes, has_time);
    let plane0 = &body[code_start..code_start + total_code_plane_bytes];
    let plane1 =
        &body[code_start + total_code_plane_bytes..code_start + 2 * total_code_plane_bytes];

    let mut offsets = Vec::with_capacity(num_blocks + 1);
    offsets.push(0);
    let mut total_escapes = 0usize;

    for block_idx in 0..num_blocks {
        let code_start_col = layout.code_plane_offsets[block_idx];
        let code_end_col = layout.code_plane_offsets[block_idx + 1];
        if code_end_col > code_start_col {
            let block_len = layout.sample_offsets[block_idx + 1] - layout.sample_offsets[block_idx];
            let mut seen = false;
            for byte_idx in 0..(code_end_col - code_start_col) {
                let p0 = plane0[code_start_col + byte_idx];
                let p1 = plane1[code_start_col + byte_idx];
                // Skip 8-sample groups whose codes are all CODE_ON_GRID (00b).
                if (p0 | p1) == 0 {
                    continue;
                }
                let limit =
                    SAMPLES_PER_PLANE_BYTE.min(block_len - SAMPLES_PER_PLANE_BYTE * byte_idx);
                for bit_idx in 0..limit {
                    let code = unpack_sample_code(p0, p1, bit_idx);
                    if code == CODE_ESCAPE {
                        total_escapes += 1;
                        seen = true;
                    } else if code == CODE_REPEAT_ESCAPE && !seen {
                        return None;
                    }
                }
            }
        }
        offsets.push(total_escapes);
    }

    Some(offsets)
}

/// Deserializes `num_escapes` byte-planed IEEE-754 float64 values starting at byte offset `start`
/// in `body`.
///
/// Precondition: `body.len() >= start + BYTES_PER_ESCAPED_VALUE * num_escapes`.
pub fn unpack_escaped_values(body: &[u8], start: usize, num_escapes: usize) -> Vec<f64> {
    if num_escapes == 0 {
        return Vec::new();
    }
    let slice = &body[start..start + BYTES_PER_ESCAPED_VALUE * num_escapes];
    let mut values = Vec::with_capacity(num_escapes);
    for idx in 0..num_escapes {
        let mut bytes = [0u8; BYTES_PER_ESCAPED_VALUE];
        for (byte_idx, dst) in bytes.iter_mut().enumerate() {
            *dst = slice[byte_idx * num_escapes + idx];
        }
        values.push(f64::from_le_bytes(bytes));
    }
    values
}

/// Overwrites a flagged block's decoded samples with quiet NaNs and escaped float64 values.
///
/// `plane0` and `plane1` are the two sample-code bit planes for the entire group; this function
/// reads starting at `plane_byte_offset`. `escaped_values` is the slice of escaped values
/// belonging to this block (validated beforehand by `count_block_escapes`).
pub fn restore_exception_samples(
    plane0: &[u8],
    plane1: &[u8],
    plane_byte_offset: usize,
    escaped_values: &[f64],
    in_out_samples: &mut [f64],
) {
    let num_samples = in_out_samples.len();
    let num_groups = num_samples.div_ceil(SAMPLES_PER_PLANE_BYTE);
    let mut next_escape = 0usize;

    for byte_idx in 0..num_groups {
        let p0 = plane0[plane_byte_offset + byte_idx];
        let p1 = plane1[plane_byte_offset + byte_idx];
        // Skip 8-sample groups with no exception codes.
        if (p0 | p1) == 0 {
            continue;
        }
        let base = SAMPLES_PER_PLANE_BYTE * byte_idx;
        let limit = SAMPLES_PER_PLANE_BYTE.min(num_samples - base);
        for bit_idx in 0..limit {
            let code = unpack_sample_code(p0, p1, bit_idx);
            if code == CODE_NAN {
                in_out_samples[base + bit_idx] = f64::NAN;
            } else if code == CODE_ESCAPE {
                in_out_samples[base + bit_idx] = escaped_values[next_escape];
                next_escape += 1;
            } else if code == CODE_REPEAT_ESCAPE {
                in_out_samples[base + bit_idx] = escaped_values[next_escape - 1];
            }
        }
    }
}
