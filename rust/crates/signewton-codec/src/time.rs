// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Exact timestamp encoding/decoding, cadence detection, and time-column body deserialization.
//!
//! Timestamps are `i64` ticks in a block group's time unit (seconds through nanoseconds), naive
//! (no time zone), and non-decreasing within and across blocks. Each block stores:
//! - `time_start`: first timestamp in the block (`0` if empty).
//! - `time_step`: GCD of consecutive within-block timestamp deltas (`0` if all equal or `< 2`
//!   samples).
//! - `time_ref_quotient`: reference quotient `(time[i] - time[i - 1]) / time_step`.
//! - `time_residuals` (irregular blocks only): per-sample zigzagged
//!   `(quotient - time_ref_quotient) mod 2^64`, with `0` at sample `0`.

use crate::bitpacking::unshuffle_time_residuals;
use crate::format::{
    get_int64, get_uint64, plane_byte_count, time_high_planes_start, time_low_planes_start,
    time_ref_quotients_start, time_starts_start, time_steps_start, BodyLayout,
    BLOCK_FLAG_IRREGULAR_TIME, BLOCK_FLAG_WIDE_TIME, SAMPLES_PER_PLANE_BYTE, TIME_LOW_PLANES,
};

/// Largest valid `i64` timestamp tick.
pub const INT64_MAX: i64 = i64::MAX;

/// Smallest `i64` value, reserved by NumPy `datetime64` as `NaT` (never a valid tick).
pub const INT64_MIN: i64 = i64::MIN;

/// Number of evenly spaced intervals whose median estimates a block's scan interval.
pub const CADENCE_SAMPLES: usize = 15;

/// Minimum fraction of one-scan intervals required to classify a block as having a regular cadence.
pub const CADENCE_SHARE: f64 = 0.9;

/// Error returned when encoding timestamps fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeEncodeError {
    /// A timestamp at the given flat sample index is strictly smaller than its predecessor.
    Decreasing(usize),
}

/// Error returned when expanding encoded time columns into ticks fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeDecodeError {
    /// A block's `time_step` is negative, or zero on an irregular block.
    BadStep(usize),
    /// An irregular block's sample-0 time residual is non-zero.
    BadFirstResidual(usize),
    /// A reconstructed timestamp exceeds `INT64_MAX`.
    Overflow(usize),
}

impl TimeDecodeError {
    /// Formats the error message matching the Python reference decoder.
    pub fn message(&self) -> String {
        match *self {
            TimeDecodeError::BadStep(block_idx) => {
                format!("block {block_idx}: time step out of range (corrupt block group)")
            }
            TimeDecodeError::BadFirstResidual(block_idx) => {
                format!("block {block_idx}: first time residual is not 0 (corrupt block group)")
            }
            TimeDecodeError::Overflow(block_idx) => {
                format!("block {block_idx}: times overflow int64 (corrupt block group)")
            }
        }
    }
}

/// Error returned when reading and validating time columns from an uncompressed body fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeFieldsError {
    /// A block start time is `INT64_MIN` (`NaT`) or overflows `i64` when accumulated.
    BadStart(usize),
    /// A wide-time block has all-zero upper planes 32–63.
    BadWide(usize),
    /// An empty block has a non-zero `time_start`, `time_step`, or `time_ref_quotient`.
    BadEmpty(usize),
    /// A single-sample block has a non-zero `time_step` or `time_ref_quotient`, or is irregular.
    BadSingle(usize),
}

impl TimeFieldsError {
    /// Formats the error message matching `signewton/codec/_body.py::check_time_fields_status`.
    pub fn message(&self) -> String {
        match *self {
            TimeFieldsError::BadStart(block_idx) => {
                format!("block {block_idx}: start time out of range (corrupt block group)")
            }
            TimeFieldsError::BadWide(block_idx) => format!(
                "block {block_idx}: wide time residuals fit in 32 bits (corrupt block group)"
            ),
            TimeFieldsError::BadEmpty(block_idx) => format!(
                "block {block_idx}: empty block with nonzero time columns (corrupt block group)"
            ),
            TimeFieldsError::BadSingle(block_idx) => format!(
                "block {block_idx}: a single sample with a nonzero time step or reference, or irregular (corrupt block group)"
            ),
        }
    }
}

/// Computes the greatest common divisor of two `u64` values (`gcd(0, b) == b`).
#[inline(always)]
fn gcd(mut first: u64, mut second: u64) -> u64 {
    while second != 0 {
        let r = first % second;
        first = second;
        second = r;
    }
    first
}

/// Computes the multiplicative inverse of an odd `u64` modulo `2^64`.
#[inline(always)]
fn odd_inverse(odd: u64) -> u64 {
    // Newton's method mod 2^64: odd * odd == 1 (mod 8) gives 3 correct bits initially,
    // and 5 iterations double precision to 64 bits (3 -> 6 -> 12 -> 24 -> 48 -> 64).
    let mut inverse = odd;
    for _ in 0..5 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
    }
    inverse
}

/// Computes the GCD of the first `num_deltas` consecutive timestamp deltas.
#[inline(always)]
fn deltas_gcd(times: &[i64], num_deltas: usize) -> u64 {
    let mut step_gcd = 0u64;
    for sample_idx in 1..=num_deltas {
        let delta = (times[sample_idx] as u64).wrapping_sub(times[sample_idx - 1] as u64);
        // Fast path: skip Euclidean division when delta is already divisible by step_gcd.
        if step_gcd != 0 && delta.is_multiple_of(step_gcd) {
            continue;
        }
        step_gcd = gcd(step_gcd, delta);
        if step_gcd == 1 {
            break;
        }
    }
    step_gcd
}

/// Divides every consecutive timestamp delta by `step` and checks exact divisibility.
///
/// Returns `(divisible, minimum, total)` where `minimum` and `total` are meaningful only when
/// `divisible` is `true`.
#[inline(always)]
fn divide_deltas(times: &[i64], step: u64, out_quotients: &mut [u64]) -> (bool, u64, u64) {
    // Factor step = odd * 2^shift and replace 64-bit hardware division with a right shift and
    // multiplication by the modular inverse of odd; exact divisibility holds iff all shifted-out
    // low bits are zero and every quotient stays within floor((2^64 - 1) / odd).
    let mut minimum = u64::MAX;
    let mut total = 0u64;
    if step == 1 {
        // Common nanosecond case: quotients equal raw deltas directly.
        for sample_idx in 1..times.len() {
            let quotient = (times[sample_idx] as u64).wrapping_sub(times[sample_idx - 1] as u64);
            out_quotients[sample_idx] = quotient;
            minimum = minimum.min(quotient);
            total = total.wrapping_add(quotient);
        }
        return (true, minimum, total);
    }
    let shift = step.trailing_zeros();
    let odd = step >> shift;
    let inverse = odd_inverse(odd);
    let multiple_limit = u64::MAX / odd;
    let low_mask = (1u64 << shift) - 1;
    let mut low_bits = 0u64;
    let mut largest = 0u64;
    for sample_idx in 1..times.len() {
        let delta = (times[sample_idx] as u64).wrapping_sub(times[sample_idx - 1] as u64);
        let quotient = (delta >> shift).wrapping_mul(inverse);
        low_bits |= delta & low_mask;
        largest = largest.max(quotient);
        out_quotients[sample_idx] = quotient;
        minimum = minimum.min(quotient);
        total = total.wrapping_add(quotient);
    }
    (low_bits == 0 && largest <= multiple_limit, minimum, total)
}

/// Selects the reference quotient used to center an irregular block's time residuals.
///
/// Uses four fixed-order float64 accumulator lanes to match the Python reference bit-for-bit.
#[inline(always)]
fn reference_quotient(quotients: &[u64], minimum: u64, total: u64) -> u64 {
    let num_quotients = quotients.len() - 1;
    let first = quotients[1] as f64;
    let (mut sum0, mut sum1, mut sum2, mut sum3) = (0.0, 0.0, 0.0, 0.0);
    let (mut squares0, mut squares1, mut squares2, mut squares3) = (0.0, 0.0, 0.0, 0.0);
    let mut sample_idx = 1;
    while sample_idx + 4 <= quotients.len() {
        let shifted0 = quotients[sample_idx] as f64 - first;
        let shifted1 = quotients[sample_idx + 1] as f64 - first;
        let shifted2 = quotients[sample_idx + 2] as f64 - first;
        let shifted3 = quotients[sample_idx + 3] as f64 - first;
        sum0 += shifted0;
        sum1 += shifted1;
        sum2 += shifted2;
        sum3 += shifted3;
        squares0 += shifted0 * shifted0;
        squares1 += shifted1 * shifted1;
        squares2 += shifted2 * shifted2;
        squares3 += shifted3 * shifted3;
        sample_idx += 4;
    }
    while sample_idx < quotients.len() {
        let shifted0 = quotients[sample_idx] as f64 - first;
        sum0 += shifted0;
        squares0 += shifted0 * shifted0;
        sample_idx += 1;
    }
    let shifted_sum = (sum0 + sum1) + (sum2 + sum3);
    let shifted_squares = (squares0 + squares1) + (squares2 + squares3);
    let shifted_mean = shifted_sum / (num_quotients as f64);
    let variance = shifted_squares / (num_quotients as f64) - shifted_mean * shifted_mean;
    let mean_above_minimum = shifted_mean - (minimum as f64 - first);
    if 3.0 * variance < mean_above_minimum * mean_above_minimum {
        // Compute rounded mean without overflowing total + num_quotients / 2.
        let count = num_quotients as u64;
        total / count + u64::from(2 * (total % count) >= count)
    } else {
        minimum
    }
}

/// Encodes each block's timestamps into start, step, reference quotient, and optional residuals.
///
/// Clears and updates `BLOCK_FLAG_IRREGULAR_TIME` and `BLOCK_FLAG_WIDE_TIME` in `out_block_flags`
/// while preserving all other flag bits. Verifies monotonic non-decreasing order within and across
/// all non-empty blocks.
pub fn encode_times(
    ticks: &[i64],
    sample_offsets: &[usize],
    out_block_flags: &mut [u8],
    out_time_starts: &mut [i64],
    out_time_steps: &mut [i64],
    out_time_refs: &mut [u64],
    out_time_residuals: &mut [u64],
) -> Result<(), TimeEncodeError> {
    let num_blocks = sample_offsets.len() - 1;
    let int64_max = INT64_MAX as u64;
    let mut previous_last: Option<usize> = None;

    for block_idx in 0..num_blocks {
        let first_sample = sample_offsets[block_idx];
        let block_len = sample_offsets[block_idx + 1] - first_sample;
        out_block_flags[block_idx] &= !(BLOCK_FLAG_IRREGULAR_TIME | BLOCK_FLAG_WIDE_TIME);

        if block_len != 0 {
            if let Some(prev) = previous_last {
                if ticks[first_sample] < ticks[prev] {
                    return Err(TimeEncodeError::Decreasing(first_sample));
                }
            }
            previous_last = Some(first_sample + block_len - 1);
        }

        if block_len < 2 {
            out_time_starts[block_idx] = if block_len != 0 {
                ticks[first_sample]
            } else {
                0
            };
            out_time_steps[block_idx] = 0;
            out_time_refs[block_idx] = 0;
            continue;
        }

        let times = &ticks[first_sample..first_sample + block_len];
        out_time_starts[block_idx] = times[0];

        // Branch-free regularity and monotonicity scan; locate any decrease in a cold loop.
        let first_delta = (times[1] as u64).wrapping_sub(times[0] as u64);
        let mut differing_bits = 0u64;
        let mut decreased = false;
        for sample_idx in 1..block_len {
            differing_bits |= ((times[sample_idx] as u64)
                .wrapping_sub(times[sample_idx - 1] as u64))
                ^ first_delta;
            decreased |= times[sample_idx] < times[sample_idx - 1];
        }
        if decreased {
            for sample_idx in 1..block_len {
                if times[sample_idx] < times[sample_idx - 1] {
                    return Err(TimeEncodeError::Decreasing(first_sample + sample_idx));
                }
            }
        }
        if differing_bits == 0 {
            // Regular block: all deltas equal. A single delta exceeding INT64_MAX is encoded as
            // ref = delta over step = 1 so step always fits in signed i64.
            if first_delta > int64_max {
                out_time_steps[block_idx] = 1;
                out_time_refs[block_idx] = first_delta;
            } else {
                out_time_steps[block_idx] = first_delta as i64;
                out_time_refs[block_idx] = u64::from(first_delta != 0);
            }
            continue;
        }

        let quotients = &mut out_time_residuals[first_sample..first_sample + block_len];
        quotients[0] = 0;
        // Optimistically test the GCD of the first 8 deltas while dividing all deltas in one pass.
        let mut step_gcd = deltas_gcd(times, 8.min(block_len - 1));
        let (mut divisible, mut minimum, mut total) = (false, 0u64, 0u64);
        if step_gcd > 0 && step_gcd <= int64_max {
            (divisible, minimum, total) = divide_deltas(times, step_gcd, quotients);
        }
        if !divisible {
            step_gcd = deltas_gcd(times, block_len - 1);
            if step_gcd > int64_max {
                step_gcd = 1;
            }
            (_, minimum, total) = divide_deltas(times, step_gcd, quotients);
        }
        let reference = reference_quotient(quotients, minimum, total);

        // Zigzag-encode residuals mod 2^64 in place and track whether any residual exceeds 32 bits.
        let mut all_bits = 0u64;
        for q in &mut quotients[1..] {
            let residual = q.wrapping_sub(reference) as i64;
            let encoded = ((residual << 1) ^ (residual >> 63)) as u64;
            *q = encoded;
            all_bits |= encoded;
        }
        out_time_steps[block_idx] = step_gcd as i64;
        out_time_refs[block_idx] = reference;
        out_block_flags[block_idx] |= BLOCK_FLAG_IRREGULAR_TIME;
        if (all_bits >> 32) != 0 {
            out_block_flags[block_idx] |= BLOCK_FLAG_WIDE_TIME;
        }
    }
    Ok(())
}

/// Reconstructs timestamp ticks for all blocks listed in `block_ids` from their encoded time
/// columns.
#[allow(clippy::too_many_arguments)]
pub fn expand_times(
    block_flags: &[u8],
    sample_offsets: &[usize],
    time_starts: &[i64],
    time_steps: &[i64],
    time_refs: &[u64],
    time_residuals: &[u64],
    block_ids: &[usize],
    out_times: &mut [i64],
) -> Result<(), TimeDecodeError> {
    let int64_max = INT64_MAX as u64;
    for &block_idx in block_ids {
        let first_sample = sample_offsets[block_idx];
        let block_len = sample_offsets[block_idx + 1] - first_sample;
        if block_len == 0 {
            continue;
        }
        let start = time_starts[block_idx] as u64;
        let step = time_steps[block_idx];
        let reference = time_refs[block_idx];
        let irregular = (block_flags[block_idx] & BLOCK_FLAG_IRREGULAR_TIME) != 0;
        if step < 0 || (irregular && step == 0) {
            return Err(TimeDecodeError::BadStep(block_idx));
        }
        let times = &mut out_times[first_sample..first_sample + block_len];
        if step == 0 {
            times.fill(time_starts[block_idx]);
            continue;
        }
        let step_unsigned = step as u64;
        // start + step * quotient_sum <= INT64_MAX iff
        // quotient_sum <= (INT64_MAX - start) / step (using unsigned modular distance).
        let quotient_limit = int64_max.wrapping_sub(start) / step_unsigned;
        times[0] = time_starts[block_idx];
        if block_len == 1 {
            continue;
        }
        if !irregular {
            if reference > quotient_limit / ((block_len - 1) as u64) {
                return Err(TimeDecodeError::Overflow(block_idx));
            }
            let increment = reference.wrapping_mul(step_unsigned);
            for (sample_idx, out) in times.iter_mut().enumerate().skip(1) {
                *out = start.wrapping_add((sample_idx as u64).wrapping_mul(increment)) as i64;
            }
            continue;
        }
        let residuals = &time_residuals[first_sample..first_sample + block_len];
        if residuals[0] != 0 {
            return Err(TimeDecodeError::BadFirstResidual(block_idx));
        }
        let mut quotient_sum = 0u64;
        for sample_idx in 1..block_len {
            let zigzagged = residuals[sample_idx];
            let diff = (zigzagged >> 1) ^ (zigzagged & 1).wrapping_neg();
            let quotient = reference.wrapping_add(diff);
            if quotient > quotient_limit - quotient_sum {
                return Err(TimeDecodeError::Overflow(block_idx));
            }
            quotient_sum += quotient;
            times[sample_idx] = start.wrapping_add(quotient_sum.wrapping_mul(step_unsigned)) as i64;
        }
    }
    Ok(())
}

/// Checks whether a wide-time block's upper bit planes (32–63) are all zero on valid samples
/// (ignoring trailing padding bits past `num_samples`).
fn high_time_planes_zero(
    time_high_planes: &[u8],
    time_high_stride: usize,
    time_high_offset: usize,
    num_samples: usize,
) -> bool {
    let num_plane_bytes = plane_byte_count(num_samples);
    let remainder = num_samples % SAMPLES_PER_PLANE_BYTE;
    let tail_mask = if remainder != 0 {
        ((1u16 << remainder) - 1) as u8
    } else {
        0xFF
    };
    for plane_idx in 0..TIME_LOW_PLANES {
        let row = plane_idx * time_high_stride + time_high_offset;
        if time_high_planes[row..row + num_plane_bytes - 1]
            .iter()
            .any(|&b| b != 0)
        {
            return false;
        }
        if (time_high_planes[row + num_plane_bytes - 1] & tail_mask) != 0 {
            return false;
        }
    }
    true
}

/// Deserializes and validates `time_starts`, `time_steps`, and `time_ref_quotients` from `body`.
///
/// Reconstructs absolute block start times by accumulating unsigned start increases, enforcing
/// no `i64` overflow, zero columns on empty blocks, canonical single-sample blocks, and non-zero
/// upper planes on wide-time blocks.
pub fn read_time_columns(
    body: &[u8],
    layout: &BodyLayout,
    out_time_starts: &mut [i64],
    out_time_steps: &mut [i64],
    out_time_refs: &mut [u64],
) -> Result<(), TimeFieldsError> {
    let num_blocks = out_time_starts.len();
    let total_plane_bytes = layout.total_plane_bytes();
    let total_code_plane_bytes = layout.total_code_plane_bytes();
    let total_time_low = layout.total_time_low_bytes();
    let total_time_high = layout.total_time_high_bytes();

    let high_start = time_high_planes_start(
        num_blocks,
        total_plane_bytes,
        total_code_plane_bytes,
        total_time_low,
    );
    let time_high_planes = &body[high_start..high_start + TIME_LOW_PLANES * total_time_high];

    let starts_col = time_starts_start(num_blocks);
    let steps_col = time_steps_start(num_blocks);
    let refs_col = time_ref_quotients_start(num_blocks);

    let int64_max = INT64_MAX as u64;
    let mut seen_nonempty = false;
    let mut previous_start = 0i64;

    for block_idx in 0..num_blocks {
        if layout.restarts_chain(block_idx) {
            seen_nonempty = false;
        }
        let stored_start = get_int64(body, starts_col, num_blocks, block_idx);
        out_time_steps[block_idx] = get_int64(body, steps_col, num_blocks, block_idx);
        out_time_refs[block_idx] = get_uint64(body, refs_col, num_blocks, block_idx);

        let block_len = layout.sample_offsets[block_idx + 1] - layout.sample_offsets[block_idx];
        if block_len == 0 {
            if stored_start != 0 || out_time_steps[block_idx] != 0 || out_time_refs[block_idx] != 0
            {
                return Err(TimeFieldsError::BadEmpty(block_idx));
            }
            out_time_starts[block_idx] = 0;
            continue;
        }
        if !seen_nonempty {
            if stored_start == INT64_MIN {
                return Err(TimeFieldsError::BadStart(block_idx));
            }
            out_time_starts[block_idx] = stored_start;
        } else {
            let headroom = int64_max.wrapping_sub(previous_start as u64);
            if (stored_start as u64) > headroom {
                return Err(TimeFieldsError::BadStart(block_idx));
            }
            out_time_starts[block_idx] =
                (previous_start as u64).wrapping_add(stored_start as u64) as i64;
        }
        previous_start = out_time_starts[block_idx];
        seen_nonempty = true;

        let flags = body[block_idx];
        if block_len == 1
            && (out_time_steps[block_idx] != 0
                || out_time_refs[block_idx] != 0
                || (flags & BLOCK_FLAG_IRREGULAR_TIME) != 0)
        {
            return Err(TimeFieldsError::BadSingle(block_idx));
        }
        if (flags & BLOCK_FLAG_WIDE_TIME) != 0
            && high_time_planes_zero(
                time_high_planes,
                total_time_high,
                layout.time_high_offsets[block_idx],
                block_len,
            )
        {
            return Err(TimeFieldsError::BadWide(block_idx));
        }
    }
    Ok(())
}

/// Unpacks the zigzagged `u64` time residuals of irregular blocks in `block_ids` from `body`.
pub fn read_time_residuals(
    body: &[u8],
    layout: &BodyLayout,
    block_ids: &[usize],
    out_time_residuals: &mut [u64],
) {
    let num_blocks = layout.sample_offsets.len() - 1;
    let total_plane_bytes = layout.total_plane_bytes();
    let total_code_plane_bytes = layout.total_code_plane_bytes();
    let total_time_low = layout.total_time_low_bytes();
    let total_time_high = layout.total_time_high_bytes();

    let low_start = time_low_planes_start(num_blocks, total_plane_bytes, total_code_plane_bytes);
    let high_start = low_start + TIME_LOW_PLANES * total_time_low;
    let time_low_planes = &body[low_start..high_start];
    let time_high_planes = &body[high_start..high_start + TIME_LOW_PLANES * total_time_high];

    for &block_idx in block_ids {
        let flags = body[block_idx];
        if (flags & BLOCK_FLAG_IRREGULAR_TIME) != 0 {
            let high_offset = if (flags & BLOCK_FLAG_WIDE_TIME) != 0 {
                Some(layout.time_high_offsets[block_idx])
            } else {
                None
            };
            let first = layout.sample_offsets[block_idx];
            let end = layout.sample_offsets[block_idx + 1];
            unshuffle_time_residuals(
                time_low_planes,
                total_time_low,
                layout.time_low_offsets[block_idx],
                time_high_planes,
                total_time_high,
                high_offset,
                &mut out_time_residuals[first..end],
            );
        }
    }
}

/// Samples `CADENCE_SAMPLES` evenly spaced consecutive intervals from `ticks` and returns them
/// sorted in ascending order.
///
/// Precondition: `ticks.len() >= 2`.
pub fn sampled_intervals(ticks: &[i64]) -> [i64; CADENCE_SAMPLES] {
    let num_intervals = ticks.len() - 1;
    let mut pivots = [0i64; CADENCE_SAMPLES];
    for pivot_idx in 0..CADENCE_SAMPLES {
        let interval_idx = pivot_idx * (num_intervals - 1) / (CADENCE_SAMPLES - 1);
        let pivot = ticks[interval_idx + 1].saturating_sub(ticks[interval_idx]);
        let mut insert_idx = pivot_idx;
        while insert_idx > 0 && pivots[insert_idx - 1] > pivot {
            pivots[insert_idx] = pivots[insert_idx - 1];
            insert_idx -= 1;
        }
        pivots[insert_idx] = pivot;
    }
    pivots
}

/// Estimates a block's median interval from `CADENCE_SAMPLES` evenly spaced intervals.
///
/// Precondition: `ticks.len() >= 2`.
pub fn median_interval(ticks: &[i64]) -> i64 {
    sampled_intervals(ticks)[CADENCE_SAMPLES / 2]
}

/// Detects a block's dominant single-scan interval and counts how many intervals match it.
///
/// Returns `(scan, lower, upper, num_one_scan)` where an interval `d` is one scan iff
/// `lower < d < upper`. Returns `(0, 0, 0, 0)` if `scan` is not in `(0, 2^62)`.
pub fn detect_scan_interval(ticks: &[i64]) -> (i64, i64, i64, usize) {
    let scan = median_interval(ticks);
    if scan <= 0 || scan >= (1i64 << 62) {
        return (0, 0, 0, 0);
    }
    let lower = scan / 2;
    let upper = scan + (scan + 1) / 2;
    let mut num_one_scan = 0usize;
    for pair in ticks.windows(2) {
        let interval = pair[1].saturating_sub(pair[0]);
        if interval > lower && interval < upper {
            num_one_scan += 1;
        }
    }
    (scan, lower, upper, num_one_scan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_and_expand_regular_and_irregular_blocks() {
        let ticks = vec![
            100, 110, 120, 130, 140, // regular block 0
            200, 205, 220, 221, 250, 250, // irregular block 1
            500, // single-sample block 2
        ];
        let sample_offsets = vec![0, 5, 11, 12, 12]; // block 3 is empty
        let mut flags = vec![0u8; 4];
        let mut starts = vec![0i64; 4];
        let mut steps = vec![0i64; 4];
        let mut refs = vec![0u64; 4];
        let mut residuals = vec![0u64; ticks.len()];

        encode_times(
            &ticks,
            &sample_offsets,
            &mut flags,
            &mut starts,
            &mut steps,
            &mut refs,
            &mut residuals,
        )
        .unwrap();

        assert_eq!(flags[0] & BLOCK_FLAG_IRREGULAR_TIME, 0);
        assert_ne!(flags[1] & BLOCK_FLAG_IRREGULAR_TIME, 0);
        assert_eq!(flags[2] & BLOCK_FLAG_IRREGULAR_TIME, 0);
        assert_eq!(flags[3] & BLOCK_FLAG_IRREGULAR_TIME, 0);

        let mut decoded = vec![0i64; ticks.len()];
        expand_times(
            &flags,
            &sample_offsets,
            &starts,
            &steps,
            &refs,
            &residuals,
            &[0, 1, 2, 3],
            &mut decoded,
        )
        .unwrap();
        assert_eq!(decoded, ticks);
    }
}
